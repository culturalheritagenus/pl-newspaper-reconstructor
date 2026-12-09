import json
import os
import random
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import typer
from dotenv import load_dotenv

load_dotenv()

from newspaper_reconstructor.agreement import (
    AgreementError,
    calculate_agreement,
    copy_agreed_pages,
    format_summary,
    load_annotations,
    write_agreement_reports,
)
from newspaper_reconstructor.baseline import (
    DEFAULT_GAP_K,
    DEFAULT_NCD_MIN_CHARS,
    DEFAULT_NCD_THRESHOLD,
    DEFAULT_X_OVERLAP,
    VARIANTS,
    baseline_items,
)
from newspaper_reconstructor.evaluate import (
    evaluate_classification_page,
    evaluate_reconstruction_page,
    load_ground_truth_dir,
    log_evaluation_experiment,
)
from newspaper_reconstructor.ingest import load_baseline_ocr_file, load_fragments_file
from newspaper_reconstructor.llm import CompletionClient, make_client
from newspaper_reconstructor.module import items_to_module_output, output_to_items
from newspaper_reconstructor.prompts import load_prompt
from newspaper_reconstructor.reconstruct import (
    LLM_AND_IO_ERRORS,
    ReconstructionResult,
    alto_to_json,
    classify_fragments,
    postprocess_reconstruction,
    reconstruct_articles,
)
from newspaper_reconstructor.suggest import generate_suggestions

app = typer.Typer(
    help="Reconstruct articles from newspaper text fragments using LLM pipelines.",
    no_args_is_help=True,
)


def _build_model_kwargs(
    model_kwargs: str | None,
    max_tokens: int | None,
    frequency_penalty: float | None,
) -> dict:
    parsed: dict = {}
    if model_kwargs:
        try:
            parsed = json.loads(model_kwargs)
        except json.JSONDecodeError as e:
            typer.echo(f"Error parsing --model-kwargs as JSON: {e}", err=True)
            raise typer.Exit(1)
    if max_tokens is not None:
        parsed["max_tokens"] = max_tokens
    if frequency_penalty is not None:
        parsed["frequency_penalty"] = frequency_penalty
    return parsed


@dataclass
class StageContext:
    """Shared context passed to a per-file stage processor."""

    client: CompletionClient
    sys_prompt: str
    user_prompt: str
    input_folder: str
    output_folder: str
    save_prompts: bool
    save_raw: bool = False
    module_format: bool = False
    fallback_pages: dict[str, dict] = field(default_factory=dict)
    advertisement_splits: dict[str, list[list[str]]] = field(default_factory=dict)


def _run_batch(
    files: list[str],
    process_fn: "Callable[[str, threading.Lock, StageContext], bool]",
    max_workers: int,
    ctx: StageContext,
) -> int:
    lock = threading.Lock()
    success = 0

    def _wrapped(fname: str) -> bool:
        return process_fn(fname, lock, ctx)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_wrapped, fname): fname for fname in files}
        for future in as_completed(futures):
            try:
                if future.result():
                    success += 1
            except LLM_AND_IO_ERRORS as e:
                fname = futures[future]
                typer.echo(f"Error processing {fname}: {e}", err=True)
    return success


def _iter_input_files(input_folder: str, page_id: str | None, ext: str) -> list[str]:
    """List files in input_folder matching ext, optionally filtered by page_id."""
    files = [f for f in sorted(os.listdir(input_folder)) if f.endswith(ext)]
    if page_id:
        files = [f for f in files if f.startswith(page_id)]
    return files


def _list_stage_files(
    input_folder: str,
    page_id: str | None,
    sample_size: int | None,
    seed: int,
) -> list[str]:
    """List JSON fragments for an LLM stage, optionally sampled."""
    files = [
        f
        for f in _iter_input_files(input_folder, page_id, ".json")
        if not f.startswith("_")
    ]
    if sample_size and sample_size < len(files):
        random.seed(seed)
        files = random.sample(files, sample_size)
    return files


def _save_stage_metadata(
    output_folder: str,
    model: str,
    prompt_file: str,
    sample_size: int | None,
    provider: str | None,
    tag: str | None,
    parsed_model_kwargs: dict,
    execution_time_seconds: float,
    fallback_pages: dict[str, dict] | None = None,
    advertisement_splits: dict[str, list[list[str]]] | None = None,
) -> None:
    prompt_name = os.path.splitext(os.path.basename(prompt_file))[0]
    metadata = {
        "execution_time_seconds": execution_time_seconds,
        "model": model,
        "prompt_name": prompt_name,
        "sample_size": sample_size,
        "provider": provider,
        "tag": tag,
        "model_kwargs": parsed_model_kwargs,
    }
    if fallback_pages is not None:
        metadata["fallback_pages"] = fallback_pages
    if advertisement_splits is not None:
        metadata["advertisement_splits"] = advertisement_splits
    _write_json_atomic(Path(output_folder) / "_metadata.json", metadata)


def _prompt_out_path(output_folder: str, fname: str) -> str:
    return os.path.join(
        output_folder, "prompts", f"{os.path.splitext(fname)[0]}.prompt.txt"
    )


def _raw_out_path(output_folder: str, fname: str) -> str:
    return os.path.join(output_folder, f"{os.path.splitext(fname)[0]}.raw.json")


def _pending_result_path(output_folder: str, fname: str) -> Path:
    return Path(output_folder) / "_pending" / fname


def _write_json_atomic(path: Path, data: object, *, indent: int | None = 2) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as output:
            json.dump(data, output, indent=indent, ensure_ascii=False)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _run_llm_stage(
    *,
    input_folder: str,
    output_folder: str,
    prompt_file: str,
    model: str,
    base_url: str | None,
    api_key: str | None,
    provider: str | None,
    backend: str | None,
    timeout: float,
    sample_size: int | None,
    seed: int,
    page_id: str | None,
    save_prompts: bool,
    save_raw: bool,
    tag: str | None,
    model_kwargs: str | None,
    max_workers: int,
    max_tokens: int | None,
    frequency_penalty: float | None,
    process_fn: "Callable[[str, threading.Lock, StageContext], bool]",
    action_past: str,
    module_format: bool = False,
    postprocess_fn: (
        Callable[[list[str], StageContext], tuple[int, list[Path]]] | None
    ) = None,
) -> None:
    """Shared runner for classify/cluster: client, batching, and metadata."""
    os.makedirs(output_folder, exist_ok=True)

    parsed_model_kwargs = _build_model_kwargs(
        model_kwargs, max_tokens, frequency_penalty
    )
    try:
        client = make_client(
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            provider=provider,
            model_kwargs=parsed_model_kwargs,
            backend=backend,
        )
    except ValueError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

    sys_prompt, user_prompt = load_prompt(prompt_file)
    files = _list_stage_files(input_folder, page_id, sample_size, seed)
    fallback_pages = {}
    advertisement_splits = {}
    metadata_path = os.path.join(output_folder, "_metadata.json")
    if os.path.exists(metadata_path):
        with open(metadata_path, encoding="utf-8") as f:
            previous_metadata = json.load(f)
        fallback_pages = {
            fname: details
            for fname, details in previous_metadata.get("fallback_pages", {}).items()
            if os.path.exists(os.path.join(output_folder, fname))
        }
        advertisement_splits = {
            fname: groups
            for fname, groups in previous_metadata.get(
                "advertisement_splits", {}
            ).items()
            if os.path.exists(os.path.join(output_folder, fname))
        }

    ctx = StageContext(
        client=client,
        sys_prompt=sys_prompt,
        user_prompt=user_prompt,
        input_folder=input_folder,
        output_folder=output_folder,
        save_prompts=save_prompts,
        save_raw=save_raw,
        module_format=module_format,
        fallback_pages=fallback_pages,
        advertisement_splits=advertisement_splits,
    )

    start_time = time.time()
    success = _run_batch(files, process_fn, max_workers, ctx)
    completed_checkpoints = []
    if postprocess_fn is not None:
        typer.echo("Applying deterministic reconstruction fixes...")
        failed, completed_checkpoints = postprocess_fn(files, ctx)
        success -= failed
    execution_time_seconds = time.time() - start_time

    _save_stage_metadata(
        output_folder,
        model,
        prompt_file,
        sample_size,
        provider,
        tag,
        parsed_model_kwargs,
        execution_time_seconds,
        fallback_pages=ctx.fallback_pages,
        advertisement_splits=ctx.advertisement_splits,
    )
    for checkpoint in completed_checkpoints:
        checkpoint.unlink()

    fallback_count = sum(fname in ctx.fallback_pages for fname in files)
    typer.echo(
        f"{action_past} {success}/{len(files)} files to {output_folder} in {execution_time_seconds:.1f}s"
    )
    if fallback_count:
        typer.echo(f"  {fallback_count} pages with miscellaneous fallbacks.")


def _classify_process(fname: str, lock: threading.Lock, ctx: StageContext) -> bool:
    in_path = os.path.join(ctx.input_folder, fname)
    out_path = os.path.join(ctx.output_folder, fname)

    if os.path.exists(out_path):
        with lock:
            typer.echo(f"Skipping {fname}, already classified.")
        return True

    with open(in_path, encoding="utf-8") as f:
        fragments = json.load(f)

    prompt_out_path = (
        _prompt_out_path(ctx.output_folder, fname) if ctx.save_prompts else None
    )
    raw_out_path = _raw_out_path(ctx.output_folder, fname) if ctx.save_raw else None

    with lock:
        typer.echo(f"Classifying {fname}...")

    classes = classify_fragments(
        fragments,
        ctx.client,
        ctx.sys_prompt,
        ctx.user_prompt,
        prompt_out_path=prompt_out_path,
        raw_out_path=raw_out_path,
    )

    if classes:
        for frag in fragments:
            if frag["id"] in classes:
                frag["predicted_class"] = classes[frag["id"]]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(fragments, f, indent=2, ensure_ascii=False)
        return True

    with lock:
        typer.echo(f"Failed to classify {fname}", err=True)
    return False


def _cluster_process(fname: str, lock: threading.Lock, ctx: StageContext) -> bool:
    in_path = os.path.join(ctx.input_folder, fname)
    out_path = os.path.join(ctx.output_folder, fname)

    if os.path.exists(out_path):
        with lock:
            typer.echo(f"Skipping {fname}, already clustered.")
        return True

    pending_path = _pending_result_path(ctx.output_folder, fname)
    if pending_path.exists():
        with lock:
            typer.echo(f"Skipping LLM for {fname}, awaiting post-processing.")
        return True

    with open(in_path, encoding="utf-8") as f:
        fragments = json.load(f)

    prompt_out_path = (
        _prompt_out_path(ctx.output_folder, fname) if ctx.save_prompts else None
    )
    raw_out_path = _raw_out_path(ctx.output_folder, fname) if ctx.save_raw else None

    with lock:
        typer.echo(f"Clustering {fname}...")

    result = reconstruct_articles(
        fragments,
        ctx.client,
        ctx.sys_prompt,
        ctx.user_prompt,
        prompt_out_path=prompt_out_path,
        raw_out_path=raw_out_path,
    )
    _write_json_atomic(pending_path, vars(result), indent=None)
    return True


def _postprocess_cluster_batch(
    files: list[str], ctx: StageContext
) -> tuple[int, list[Path]]:
    failed = 0
    completed_checkpoints = []
    for fname in files:
        pending_path = _pending_result_path(ctx.output_folder, fname)
        if not pending_path.exists():
            continue
        try:
            with pending_path.open(encoding="utf-8") as source:
                result = ReconstructionResult(**json.load(source))
            metadata = {}
            articles = postprocess_reconstruction(result, metadata=metadata)
            if ctx.module_format:
                articles = items_to_module_output(articles)
            _write_json_atomic(Path(ctx.output_folder) / fname, articles)
        except (OSError, ValueError, TypeError, KeyError) as error:
            typer.echo(f"Error post-processing {fname}: {error}", err=True)
            failed += 1
            continue

        splits = metadata.pop("advertisement_splits", None)
        if splits:
            ctx.advertisement_splits[fname] = splits
        else:
            ctx.advertisement_splits.pop(fname, None)
        if metadata:
            ctx.fallback_pages[fname] = metadata
            typer.echo(
                f"Warning: {fname}: preserved {metadata['fragment_count']} fragments "
                f"as miscellaneous ({metadata['reason']}, "
                f"{metadata['attempts']} attempts).",
                err=True,
            )
        else:
            ctx.fallback_pages.pop(fname, None)
        completed_checkpoints.append(pending_path)
    return failed, completed_checkpoints


@app.command()
def parse(
    input_folder: str = typer.Option(
        ..., "--input-folder", "-i", help="Directory of ALTO XML files"
    ),
    output_folder: str = typer.Option(
        ..., "--output-folder", "-o", help="Directory to save JSON fragments"
    ),
    page_id: str | None = typer.Option(None, help="Process a single page ID"),
):
    """Parse ALTO XML files into JSON fragment lists."""
    os.makedirs(output_folder, exist_ok=True)
    count = 0
    for fname in _iter_input_files(input_folder, page_id, ".xml"):
        in_path = os.path.join(input_folder, fname)
        out_path = os.path.join(output_folder, f"{os.path.splitext(fname)[0]}.json")

        fragments = alto_to_json(in_path)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(fragments, f, indent=2, ensure_ascii=False)
        count += 1
    typer.echo(f"Parsed {count} files to {output_folder}")


@app.command()
def etl(
    input_folder: str = typer.Option(
        ..., "--input-folder", "-i", help="Directory of article JSON files"
    ),
    output_folder: str = typer.Option(
        ..., "--output-folder", "-o", help="Directory to save fragment lists"
    ),
    page_id: str | None = typer.Option(None, help="Process a single page ID"),
    slim: bool = typer.Option(
        False, "--slim", help="Keep only 'id' and 'text' per fragment"
    ),
):
    """Convert article JSON or module-format OCR JSON into fragment lists."""
    os.makedirs(output_folder, exist_ok=True)
    count = 0
    for fname in _iter_input_files(input_folder, page_id, ".json"):
        in_path = os.path.join(input_folder, fname)
        out_path = os.path.join(output_folder, fname)

        fragments = load_fragments_file(in_path, slim=slim)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(fragments, f, indent=2, ensure_ascii=False)
        count += 1
    typer.echo(f"Converted {count} files to {output_folder}")


@app.command()
def classify(
    input_folder: str = typer.Option(
        ..., "--input-folder", "-i", help="Directory of JSON fragments"
    ),
    prompt_file: str = typer.Option(
        ..., "--prompt-file", "-p", help="Classification prompt file (.md or .json)"
    ),
    output_folder: str = typer.Option(
        ..., "--output-folder", "-o", help="Directory to save classified JSON fragments"
    ),
    model: str = typer.Option(..., envvar="LLM_MODEL", help="LLM model name"),
    base_url: str | None = typer.Option(
        None, envvar="LLM_BASE_URL", help="API base URL"
    ),
    api_key: str | None = typer.Option(None, envvar="LLM_API_KEY", help="API key"),
    provider: str | None = typer.Option(
        None, envvar="LLM_PROVIDER", help="Provider name (e.g. create, openrouter)"
    ),
    timeout: float = typer.Option(300.0, help="API timeout in seconds"),
    sample_size: int | None = typer.Option(None, help="Randomly sample N pages"),
    seed: int = typer.Option(42, help="Random seed for sampling"),
    page_id: str | None = typer.Option(None, help="Process a single page ID"),
    save_prompts: bool = typer.Option(
        False, "--save-prompts", help="Save individual prompts sent to the LLM"
    ),
    save_raw: bool = typer.Option(
        False,
        "--save-raw",
        help="Save raw LLM responses for pages whose output fails to parse",
    ),
    tag: str | None = typer.Option(
        None, "--tag", help="Optional tag for this run (e.g., think_high)"
    ),
    model_kwargs: str | None = typer.Option(
        None, "--model-kwargs", help="JSON string for extra model arguments"
    ),
    max_workers: int = typer.Option(
        1, "--max-workers", "-w", help="Max concurrent workers for batch processing"
    ),
    max_tokens: int | None = typer.Option(
        None,
        "--max-tokens",
        help="Maximum tokens to generate (prevents infinite loops)",
    ),
    frequency_penalty: float | None = typer.Option(
        None, "--frequency-penalty", help="Frequency penalty to reduce repetition"
    ),
    backend: str | None = typer.Option(
        None, envvar="LLM_BACKEND", help="LLM backend ('api' or 'local')"
    ),
):
    """Classify fragments using an LLM. Output is fragments enriched with 'predicted_class'."""
    _run_llm_stage(
        input_folder=input_folder,
        output_folder=output_folder,
        prompt_file=prompt_file,
        model=model,
        base_url=base_url,
        api_key=api_key,
        provider=provider,
        backend=backend,
        timeout=timeout,
        sample_size=sample_size,
        seed=seed,
        page_id=page_id,
        save_prompts=save_prompts,
        save_raw=save_raw,
        tag=tag,
        model_kwargs=model_kwargs,
        max_workers=max_workers,
        max_tokens=max_tokens,
        frequency_penalty=frequency_penalty,
        process_fn=_classify_process,
        action_past="Classified",
    )


@app.command()
def cluster(
    input_folder: str = typer.Option(
        ...,
        "--input-folder",
        "-i",
        help="Directory of JSON fragments (optionally classified)",
    ),
    prompt_file: str = typer.Option(
        ..., "--prompt-file", "-p", help="Clustering prompt file (.md or .json)"
    ),
    output_folder: str = typer.Option(
        ..., "--output-folder", "-o", help="Directory to save predicted articles"
    ),
    model: str = typer.Option(..., envvar="LLM_MODEL", help="LLM model name"),
    base_url: str | None = typer.Option(
        None, envvar="LLM_BASE_URL", help="API base URL"
    ),
    api_key: str | None = typer.Option(None, envvar="LLM_API_KEY", help="API key"),
    provider: str | None = typer.Option(
        None, envvar="LLM_PROVIDER", help="Provider name (e.g. create, openrouter)"
    ),
    timeout: float = typer.Option(300.0, help="API timeout in seconds"),
    sample_size: int | None = typer.Option(None, help="Randomly sample N pages"),
    seed: int = typer.Option(42, help="Random seed for sampling"),
    page_id: str | None = typer.Option(None, help="Process a single page ID"),
    save_prompts: bool = typer.Option(
        False, "--save-prompts", help="Save individual prompts sent to the LLM"
    ),
    save_raw: bool = typer.Option(
        False,
        "--save-raw",
        help="Save raw LLM responses for pages whose output fails to parse",
    ),
    tag: str | None = typer.Option(
        None, "--tag", help="Optional tag for this run (e.g., think_high)"
    ),
    model_kwargs: str | None = typer.Option(
        None, "--model-kwargs", help="JSON string for extra model arguments"
    ),
    max_workers: int = typer.Option(
        1, "--max-workers", "-w", help="Max concurrent workers for batch processing"
    ),
    max_tokens: int | None = typer.Option(
        None,
        "--max-tokens",
        help="Maximum tokens to generate (prevents infinite loops)",
    ),
    frequency_penalty: float | None = typer.Option(
        None, "--frequency-penalty", help="Frequency penalty to reduce repetition"
    ),
    backend: str | None = typer.Option(
        None, envvar="LLM_BACKEND", help="LLM backend ('api' or 'local')"
    ),
    module_format: bool = typer.Option(
        False,
        "--module-format",
        help="Write outputs as ArticleReconstructionOutput JSON ({articles: ...})",
    ),
):
    """Cluster fragments into articles using an LLM."""
    (Path(output_folder) / "_pending").mkdir(parents=True, exist_ok=True)
    _run_llm_stage(
        input_folder=input_folder,
        output_folder=output_folder,
        prompt_file=prompt_file,
        model=model,
        base_url=base_url,
        api_key=api_key,
        provider=provider,
        backend=backend,
        timeout=timeout,
        sample_size=sample_size,
        seed=seed,
        page_id=page_id,
        save_prompts=save_prompts,
        save_raw=save_raw,
        tag=tag,
        model_kwargs=model_kwargs,
        max_workers=max_workers,
        max_tokens=max_tokens,
        frequency_penalty=frequency_penalty,
        process_fn=_cluster_process,
        action_past="Clustered",
        module_format=module_format,
        postprocess_fn=_postprocess_cluster_batch,
    )


@app.command()
def baseline(
    input_folder: str = typer.Option(
        ...,
        "--input-folder",
        "-i",
        help="Directory of module-format OCR JSON files",
    ),
    output_folder: str = typer.Option(
        ...,
        "--output-folder",
        "-o",
        help="Directory to save predicted items",
    ),
    variant: str = typer.Option(
        "geometry", help=f"Baseline variant: {', '.join(VARIANTS)}"
    ),
    gap_k: float = typer.Option(
        DEFAULT_GAP_K,
        help="Max vertical gap as a multiple of the page's median fragment height",
    ),
    x_overlap_threshold: float = typer.Option(
        DEFAULT_X_OVERLAP, help="Minimum horizontal overlap fraction"
    ),
    ncd_threshold: float = typer.Option(
        DEFAULT_NCD_THRESHOLD, help="Max NCD for a merge (geometry-ncd)"
    ),
    ncd_min_chars: int = typer.Option(
        DEFAULT_NCD_MIN_CHARS,
        help="Fragments below this length skip the NCD veto (geometry-ncd)",
    ),
    sample_size: int | None = typer.Option(None, help="Randomly sample N pages"),
    seed: int = typer.Option(42, help="Random seed for sampling"),
    page_id: str | None = typer.Option(None, help="Process a single page ID"),
):
    """Cluster fragments into articles using a deterministic baseline.

    Requires raw module-format OCR so images and empty-text regions can inform
    page segmentation without appearing in predicted articles.
    """
    if variant not in VARIANTS:
        typer.echo(f"Error: unknown variant {variant!r}", err=True)
        raise typer.Exit(1)
    os.makedirs(output_folder, exist_ok=True)
    files = _list_stage_files(input_folder, page_id, sample_size, seed)
    start = time.time()
    for fname in files:
        try:
            fragments, layout_regions = load_baseline_ocr_file(
                os.path.join(input_folder, fname)
            )
            items = baseline_items(
                fragments,
                variant=variant,
                layout_regions=layout_regions,
                gap_k=gap_k,
                x_overlap_threshold=x_overlap_threshold,
                ncd_threshold=ncd_threshold,
                ncd_min_chars=ncd_min_chars,
            )
        except (TypeError, ValueError) as e:
            typer.echo(f"Error: {fname}: {e}", err=True)
            raise typer.Exit(1)
        with open(os.path.join(output_folder, fname), "w", encoding="utf-8") as f:
            json.dump(items, f, indent=2, ensure_ascii=False)
    execution_time = time.time() - start
    _save_stage_metadata(
        output_folder,
        model=f"baseline-{variant}",
        prompt_file=variant,
        sample_size=sample_size,
        provider="baseline",
        tag=None,
        parsed_model_kwargs={
            "gap_k": gap_k,
            "x_overlap_threshold": x_overlap_threshold,
            "ncd_threshold": ncd_threshold,
            "ncd_min_chars": ncd_min_chars,
        },
        execution_time_seconds=execution_time,
    )
    typer.echo(
        f"Clustered {len(files)} files with baseline-{variant} to {output_folder}"
    )


@app.command()
def evaluate(
    input_folder: str = typer.Option(
        ..., "--input-folder", "-i", help="Directory of predicted articles JSON"
    ),
    ground_truth_folder: str = typer.Option(
        ..., "--ground-truth-folder", "-g", help="Directory of ground truth XML"
    ),
    eval_dir: str = typer.Option(
        "reports/evaluations", help="Directory for evaluation logs"
    ),
    experiment_id: str = typer.Option(
        None, help="Identifier for this evaluation run (e.g., model_v1_sample16)"
    ),
    page_id: str | None = typer.Option(None, help="Process a single page ID"),
    task: str = typer.Option(
        ..., help="Task to evaluate ('classification' or 'reconstruction')"
    ),
):
    """Evaluate predicted results against ground truth XML."""
    if task not in ("classification", "reconstruction"):
        typer.echo(
            "Error: --task must be 'classification' or 'reconstruction'", err=True
        )
        raise typer.Exit(1)

    os.makedirs(eval_dir, exist_ok=True)

    if experiment_id is None:
        experiment_id = f"eval_{int(time.time())}"

    gt_data = load_ground_truth_dir(ground_truth_folder)

    files = [
        f
        for f in sorted(os.listdir(input_folder))
        if f.endswith(".json") and not f.startswith("_")
    ]
    if page_id:
        files = [f for f in files if f.startswith(page_id)]

    results = []
    for fname in files:
        page_id_match = os.path.splitext(fname)[0]
        if page_id_match not in gt_data:
            typer.echo(f"Warning: No ground truth for {page_id_match}", err=True)
            continue

        with open(os.path.join(input_folder, fname), encoding="utf-8") as f:
            predicted_items = json.load(f)

        if (
            task == "reconstruction"
            and isinstance(predicted_items, dict)
            and "articles" in predicted_items
        ):
            predicted_items = output_to_items(predicted_items)

        if task == "classification":
            page_metrics = evaluate_classification_page(
                predicted_items, gt_data[page_id_match]
            )
        else:
            page_metrics = evaluate_reconstruction_page(
                predicted_items, gt_data[page_id_match]
            )

        results.append(
            {
                "page_id": page_id_match,
                "metrics": page_metrics,
                "predicted_items": predicted_items,
                "ground_truth_items": gt_data[page_id_match],
            }
        )

    if not results:
        typer.echo("No matching pages found for evaluation.", err=True)
        raise typer.Exit(1)

    # Mock config for log since we decoupled it
    config = {
        "experiment_id": experiment_id,
        "task": task,
        "input_folder": input_folder,
        "ground_truth_folder": ground_truth_folder,
    }

    metadata_path = os.path.join(input_folder, "_metadata.json")
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, encoding="utf-8") as f:
                meta = json.load(f)
                config.update(meta)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            typer.echo(f"Warning: Failed to read metadata.json: {e}", err=True)

    log_path = log_evaluation_experiment(results, config, eval_dir, experiment_id)
    typer.echo(f"Evaluation complete. Logs saved to {log_path}")


@app.command()
def suggest(
    experiment_id: str = typer.Option(
        ..., help="Experiment ID of the evaluation to analyze"
    ),
    model: str = typer.Option(..., envvar="LLM_MODEL", help="LLM model name"),
    base_url: str | None = typer.Option(
        None, envvar="LLM_BASE_URL", help="API base URL"
    ),
    api_key: str | None = typer.Option(None, envvar="LLM_API_KEY", help="API key"),
    provider: str | None = typer.Option(
        None, envvar="LLM_PROVIDER", help="Provider name (e.g. create, openrouter)"
    ),
    timeout: float = typer.Option(300.0, help="API timeout in seconds"),
    focus: str = typer.Option(
        "clustering", help="Focus of the analysis: clustering, classification, or both"
    ),
    tag: str | None = typer.Option(
        None, "--tag", help="Optional tag for this run (e.g., think_high)"
    ),
    model_kwargs: str | None = typer.Option(
        None, "--model-kwargs", help="JSON string for extra model arguments"
    ),
    backend: str | None = typer.Option(
        None, envvar="LLM_BACKEND", help="LLM backend ('api' or 'local')"
    ),
):
    """Analyze evaluation logs and suggest improvements using LLM judge."""
    parsed_model_kwargs = None
    if model_kwargs:
        try:
            parsed_model_kwargs = json.loads(model_kwargs)
        except json.JSONDecodeError as e:
            typer.echo(f"Error parsing --model-kwargs as JSON: {e}", err=True)
            raise typer.Exit(1)

    eval_dir = os.path.join("reports", "evaluations")
    try:
        client = make_client(
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            provider=provider,
            model_kwargs=parsed_model_kwargs,
            backend=backend,
        )
    except ValueError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

    sys.exit(generate_suggestions(experiment_id, eval_dir, client, model, focus))


@app.command()
def plan(
    input_folder: str = typer.Option(
        ..., "-i", "--input", help="Folder containing input fragment JSONs"
    ),
):
    """Estimate hardware requirements and token usage based on raw input fragments."""
    input_path = Path(input_folder)
    if not input_path.exists() or not input_path.is_dir():
        typer.echo(
            f"Error: Input folder {input_folder} does not exist or is not a directory.",
            err=True,
        )
        raise typer.Exit(1)

    total_pages = 0
    total_fragments = 0
    total_chars = 0

    for file_path in input_path.glob("*.json"):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    total_pages += 1
                    total_fragments += len(data)
                    for item in data:
                        total_chars += len(item.get("text", ""))
        except (OSError, json.JSONDecodeError) as e:
            typer.echo(f"Warning: Failed to process {file_path.name}: {e}", err=True)

    if total_pages == 0:
        typer.echo("No valid fragment JSONs found in the input folder.")
        raise typer.Exit(1)

    avg_fragments = total_fragments / total_pages
    avg_chars = total_chars / total_pages
    avg_tokens = avg_chars / 2.5

    typer.echo(f"Analyzed {total_pages} pages in '{input_folder}'.")
    typer.echo(f"Average fragments per page: {avg_fragments:.1f}")
    typer.echo(f"Average characters per page: {avg_chars:.1f}")
    typer.echo(
        f"Estimated input tokens per page: {avg_tokens:,.0f} (assuming ~2.5 chars/token)"
    )
    typer.echo("")
    typer.echo(
        "To estimate precise VRAM requirements for a 16K output budget, visit: https://vramcalculator.com/"
    )


@app.command()
def agree(
    annotator_a: str = typer.Option(
        ..., "--annotator-a", help="First annotator's article XML directory"
    ),
    annotator_b: str = typer.Option(
        ..., "--annotator-b", help="Second annotator's article XML directory"
    ),
    name_a: str = typer.Option(
        None, "--name-a", help="Label for the first annotator (default: dir basename)"
    ),
    name_b: str = typer.Option(
        None, "--name-b", help="Label for the second annotator (default: dir basename)"
    ),
    match_threshold: float = typer.Option(
        1.0,
        "--match-threshold",
        help="Jaccard cutoff for matching articles; 1.0 = identical region sets",
    ),
    output: str = typer.Option(
        "reports/agreement", help="Directory for agreement reports"
    ),
    agreement_threshold: float = typer.Option(
        1.0,
        "--agreement-threshold",
        help="B-cubed F1 cutoff for a page to count as agreed",
    ),
    copy_agreed: str = typer.Option(
        None,
        "--copy-agreed",
        help=(
            "Copy both annotators' XML files for pages meeting the agreement "
            "threshold into PATH/<annotator name>/ (originals stay in place)"
        ),
    ),
):
    """Compare two annotators' article XML on region agreement."""
    for label, path in (("--annotator-a", annotator_a), ("--annotator-b", annotator_b)):
        if not os.path.isdir(path):
            typer.echo(f"Error: {label} directory {path} does not exist.", err=True)
            raise typer.Exit(1)

    for flag, value in (
        ("--match-threshold", match_threshold),
        ("--agreement-threshold", agreement_threshold),
    ):
        if not 0 < value <= 1:
            typer.echo(f"Error: {flag} must be in (0, 1]", err=True)
            raise typer.Exit(1)

    if name_a is None:
        name_a = os.path.basename(os.path.normpath(annotator_a))
    if name_b is None:
        name_b = os.path.basename(os.path.normpath(annotator_b))

    try:
        ann_a = load_annotations(annotator_a)
        ann_b = load_annotations(annotator_b)
        for ann, path in ((ann_a, annotator_a), (ann_b, annotator_b)):
            if not ann:
                typer.echo(f"Error: no .xml files in {path}", err=True)
                raise typer.Exit(1)
        result = calculate_agreement(
            ann_a,
            ann_b,
            name_a=name_a,
            name_b=name_b,
            threshold=match_threshold,
            agreement_threshold=agreement_threshold,
        )
    except AgreementError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

    json_path, md_path = write_agreement_reports(result, output)

    if copy_agreed is not None:
        copied = copy_agreed_pages(result, annotator_a, annotator_b, copy_agreed)
        if copied:
            n = len(result["aggregate"]["agreed_pages"])
            plural = "" if n == 1 else "s"
            typer.echo(f"Copied {n} agreed page{plural} to {copy_agreed}/")
        else:
            typer.echo("No pages met the agreement threshold; nothing to copy.")

    typer.echo(format_summary(result))
    typer.echo("")
    typer.echo(f"Reports saved to:\n  {json_path}\n  {md_path}")


if __name__ == "__main__":
    app()
