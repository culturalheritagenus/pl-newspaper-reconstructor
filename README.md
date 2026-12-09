# Article Reconstruction from OCR Fragments using LLM Pipelines

Reconstructs newspaper articles from OCR text fragments with LLM and deterministic geometry baselines through a pipelined architecture (ETL/Parse → Classify → Cluster/Baseline → Evaluate). Supports pre-extracted JSON articles, module-format OCR, and legacy ALTO XML. Includes evaluation against ground truth article XML using pairwise clustering F1, B-Cubed F1, Adjusted Rand Index (ARI), class accuracy, and coverage metrics, plus an inter-annotator agreement checker that compares two annotators' article XML on region membership.

Developed for Jawi (Arabic script) Malay newspapers from the Utusan Melayu 1956 collection.

## Workflow

```mermaid
flowchart LR
    ARTJSON["Article JSON\ndata/0_external/&lt;ds&gt;/articles/"] -->|article-reconstruction etl| PARSED
    ALTO["ALTO XML\ndata/0_external/&lt;ds&gt;/alto/"] -->|article-reconstruction parse| PARSED["Parsed Fragments\ndata/1_interim/fragments/"]
    PARSED -->|article-reconstruction classify| CLASSIFIED["Classified Fragments\ndata/1_interim/classified/"]
    CLASSIFIED -->|article-reconstruction cluster| RECON["Reconstructed Articles\ndata/1_interim/reconstructions/"]
    ARTJSON -->|article-reconstruction cluster\n--skip-classification| RECON
    MODULEJSON["Module OCR JSON\npage + full region layout"] -->|article-reconstruction baseline| RECON
    GT["Ground Truth XML\ndata/0_external/&lt;ds&gt;/regions/"] -->|ground truth| EVAL["article-reconstruction evaluate\n--task reconstruction"]
    RECON -->|predicted items| EVAL
    EVAL -->|clustering F1, ARI\nB³ F1, coverage| LOG["Eval log JSON\nreports/evaluations/"]
    LOG -->|scripts/generate_network| NET["nodes/edges CSV\nreports/networks/"]
```

## Project Structure

```
newspaper-reconstructor/
├── dashboard.html          # Standalone Alpine.js evaluation dashboard
├── providers.json          # Named provider definitions (base_url, default_headers)
├── experiments/            # Batch grid-search evaluation scripts
├── scripts/                # Utilities for pipeline orchestration, baseline sweeps, reports, and debugging
├── src/
│   └── newspaper_reconstructor/
│       ├── cli.py            # Typer CLI entry point: etl, parse, classify, cluster, baseline, evaluate, suggest, plan, agree
│       ├── module.py         # jawi-pipeline ArticleReconstructionModule (pl-article-reconstruction)
│       ├── ingest.py         # Load article, fragment-list, and module OCR JSON
│       ├── baseline.py       # Geometry, geometry-NCD, XY-cut, XY-Cut++, and trivial baselines
│       ├── prompts.py        # Shared prompt file loading (.md / .json / plain text)
│       ├── reconstruct.py    # Data parsing and LLM API mapping
│       ├── llm.py            # LLM client wrapper (OpenAI-compatible)
│       ├── fragment_stats.py # Fragment corpus statistics and script (Jawi/ASCII) detection
│       ├── evaluate.py       # Ground truth parsing, evaluation metrics
│       ├── agreement.py      # Inter-annotator region agreement (loader, matcher, metrics, reports)
│       └── suggest.py        # LLM judge for offline analysis
├── tests/                  # Unit tests + end-to-end tests
├── prompts/                # Prompt files (e.g. classify_v01.md, v00.md)
├── reports/
│   ├── evaluations/        # Evaluation logs (JSON)
│   ├── agreement/          # Inter-annotator agreement reports (JSON + Markdown)
│   ├── networks/           # Exported nodes/edges CSV
│   └── suggestions/        # Output from the LLM judge
└── data/
    ├── 0_external/           # Raw external datasets (may be git submodules)
    │   ├── <dataset_name>/   # New format (e.g. ds-articlereconstruction-20260821)
    │   │   ├── articles/     # Pre-extracted JSON: {region_id: ocr_text}
    │   │   └── regions/      # Ground truth article XML files
    │   └── <dataset_name>/   # Verified format (e.g. ds-filteredUM1956alto)
    │       ├── alto/         # ALTO XML files (OCR text fragments)
    │       ├── article_xml/  # Ground truth article XML files
    │       └── json/         # Module-format OCR with full region geometry
    └── 1_interim/            # Interim pipeline I/O
        └── <dataset_name>/
            ├── fragments/        # Parsed JSON fragments [{id, text}]
            ├── classified/       # JSON fragments enriched with 'predicted_class'
            └── reconstructions/  # LLM clustered articles (by experiment_id)
```

## Installation

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

The project depends on the [jawi-pipeline](../pipeline) framework via a local path source (`[tool.uv.sources]` in `pyproject.toml`); the sibling checkout must exist next to this repo.

## Configuration

Set environment variables for the LLM API, or pass them as CLI options. Works with any OpenAI-compatible endpoint (OpenAI, Ollama, vLLM, LM Studio, etc.).

| Variable         | Description                       | Default                                               |
| ---------------- | --------------------------------- | ----------------------------------------------------- |
| `LLM_API_KEY`    | API key for the LLM provider      | `"none"`                                              |
| `LLM_MODEL`      | Model name                        | Required                                              |
| `LLM_BASE_URL`   | Custom OpenAI-compatible endpoint | None                                                  |
| `LLM_PROVIDER`   | Provider name in providers.json   | None                                                  |
| `LLM_BACKEND`    | LLM backend: `api` (default) or `local` | None                                                  |
| `IMAGE_BASE_URL` | Base URL for page scan images     | `https://jawi.sgp1.digitaloceanspaces.com/page_scans` |

Named providers with custom `base_url` and `default_headers` can be defined in `providers.json` at the project root. When `LLM_PROVIDER` (or `--provider`) is passed, the CLI resolves the endpoint configuration from this file.

### Local models (transformers)

Instead of an API, the LLM can run in-process through the `transformers` package on the local torch device (MPS on Apple Silicon, CUDA, or CPU). The dependencies are opt-in (~2 GB):

```bash
uv sync --group local
```

Select the backend with `--backend local` (or `LLM_BACKEND=local`); `--model` / `LLM_MODEL` is then an HF hub id (e.g. `Qwen/Qwen2.5-0.5B-Instruct`) or a local model path. Provider, base URL, API key, and timeout do not apply to this backend.

```bash
uv run --group local article-reconstruction cluster \
  -i data/1_interim/<dataset>/fragments \
  -p prompts/v01.md \
  -o data/1_interim/<dataset>/reconstructions/local_run \
  --backend local \
  --model Qwen/Qwen2.5-0.5B-Instruct
```

Generation is greedy (`do_sample=False`, parity with `temperature=0`); `--max-tokens` caps generated tokens (remapped to `max_new_tokens`) and `--model-kwargs` passes extra `generate` arguments. One model instance is shared and calls are serialized, so `--max-workers` gives no speedup for the local backend; a failing page raises `LLMError`, which batch runs contain per file.

For quantized models on Apple Silicon prefer GGUF runtimes (Ollama, LM Studio): they expose OpenAI-compatible endpoints that the default `api` backend already supports via `LLM_BASE_URL` — in-process quantization (bitsandbytes, GPTQ, AWQ) is CUDA-centric and not dependable on MPS. The local backend is covered end-to-end by an opt-in test: `LLM_LOCAL_E2E_MODEL=Qwen/Qwen2.5-0.5B-Instruct uv run --group local pytest tests/test_e2e.py::TestE2ELocalModel`.

## Usage

The CLI is built with `typer` and uses subcommands to execute discrete pipeline steps.

### 0. Hardware Planning — Estimate tokens and VRAM

Estimate context length requirements before running experiments. Point this at your raw input fragments to calculate the average number of fragments and characters per page, and estimate the input tokens required (using a ~2.5 Jawi chars/token ratio).

```bash
uv run article-reconstruction plan \
  -i data/1_interim/ds-articlereconstruction-20260821/fragments
```

### 1a. ETL — JSON articles to fragments (new format)

Converts pre-extracted `{region_id: ocr_text}` JSON files into fragment lists.

```bash
uv run article-reconstruction etl \
  -i data/0_external/ds-articlereconstruction-20260821/articles \
  -o data/1_interim/ds-articlereconstruction-20260821/fragments
```

### 1b. Parse — ALTO XML to fragments (legacy format)

Converts raw ALTO XML to JSON fragment lists (no LLM required).

```bash
uv run article-reconstruction parse \
  -i data/0_external/ds-filteredUM1956alto/alto \
  -o data/1_interim/ds-filteredUM1956alto/fragments
```

### 2. Classify Fragments

Uses an LLM to assign classes (article, advertisement, obituary, miscellaneous) to each fragment.

```bash
uv run article-reconstruction classify \
  -i data/1_interim/<dataset>/fragments \
  -p prompts/classify_v01.md \
  -o data/1_interim/<dataset>/classified \
  --provider openrouter
```

| Option | Description |
|---|---|
| `-i` | Input directory of JSON fragment files |
| `-p` | Prompt file (`.md` or `.json`) |
| `-o` | Output directory |
| `--model` / `LLM_MODEL` | LLM model name (required) |
| `--provider` / `LLM_PROVIDER` | Named provider from `providers.json` |
| `--base-url` / `LLM_BASE_URL` | Custom API endpoint |
| `--api-key` / `LLM_API_KEY` | API key (default: `"none"`) |
| `--backend` / `LLM_BACKEND` | LLM backend: `api` (default) or `local` (in-process transformers) |
| `--sample-size` | Randomly sample N pages |
| `--seed` | Random seed for sampling (default: 42) |
| `--page-id` | Process a single page |
| `--max-workers` `-w` | Concurrent workers (default: 1) |
| `--tag` | Label for this run (e.g. `think_high`) |
| `--model-kwargs` | JSON string of extra model arguments |
| `--max-tokens` | Cap generated tokens |
| `--frequency-penalty` | Reduce repetition |
| `--timeout` | API timeout in seconds (default: 300) |
| `--save-prompts` | Save individual prompts sent to the LLM |
| `--save-raw` | Save raw LLM responses for pages whose output fails to parse (`<output>/raw/`) |

### 3. Cluster Fragments into Articles

Uses an LLM to group fragments into complete articles. Accepts raw or classified fragments as input.

```bash
uv run article-reconstruction cluster \
  -i data/1_interim/<dataset>/classified \
  -p prompts/v00.md \
  -o data/1_interim/<dataset>/reconstructions/my_run \
  --provider openrouter
```

Accepts the same options as `classify` (see table above).

Clustering runs in two phases: all selected pages finish their LLM calls and
retries first, then a separate pass applies deterministic fixes and writes the
final page outputs. During this pass, multi-region `advertisement` groups are split into one
advertisement per region, preserving region order, titles, and other metadata.
Single-region advertisements and groups with other classes are unchanged.
`_metadata.json` records the original valid region-ID groups under
`advertisement_splits`, keyed by filename.

Unassigned text fragments are preserved as separate `miscellaneous` articles with
no generated titles. If all LLM attempts fail or return no valid assignments,
every input fragment receives the same fallback. Valid non-advertisement groups are left
unchanged. `_metadata.json` records affected filenames under `fallback_pages`,
including the reason, attempt count, and fallback fragment IDs/count; these
records and advertisement splits are retained when existing outputs are skipped
on a resumed run.

The request phase checkpoints compact results under `<output>/_pending/`, without
copying the input OCR text. Resuming reuses these results instead of repeating
completed LLM calls. Post-processing reads one checkpoint at a time, and checkpoints
are removed only after both the final page outputs and `_metadata.json` are saved.
Writes are atomic, so interrupted writes are not mistaken for completed pages.

### 3b. Run a Deterministic Baseline

Runs geometry, geometry-NCD, XY-cut, XY-Cut++, or a trivial baseline without an LLM. Input must be raw module-format OCR so images and empty-text regions can inform page segmentation without appearing in predicted articles.

```bash
uv run article-reconstruction baseline \
  -i data/0_external/<dataset>/json \
  -o data/1_interim/<dataset>/reconstructions/baseline-geometry \
  --variant geometry
```

Use `scripts/baseline_sweep.py` to compare parameter cells against ground truth.

### 3c. Train a Continuation Classifier

Build balanced text-pair data and fine-tune a binary BERT classifier to predict
whether OCR region B immediately continues region A. Whole pages are assigned
to train, validation, or test so the same OCR text cannot appear across splits.
Each split contains one page-local negative for every positive continuation.

```bash
experiments/continuation_classifier.sh prepare --dataset <dataset>
experiments/continuation_classifier.sh train --dataset <dataset>
experiments/continuation_classifier.sh val --dataset <dataset>
experiments/continuation_classifier.sh test --dataset <dataset>
```

The `prepare` step builds the balanced dataset. The `train` step fine-tunes the
model using the prepared train and validation files, retaining the checkpoint
with the best validation F1. The `val` and `test` steps score that saved model
separately and write `validation-metrics.json` and
`test-metrics.json`. Use `--dry-run` to inspect commands and artifact paths.
Article reconstruction from classifier scores is a separate future step.

### 3d. Validate Reconstruction

Use [pl-validator-articles](https://github.com/culturalheritagenus/pl-validator-articles)
to check reconstruction outputs against their OCR inputs without ground truth.
Run it from any directory using uv and GitHub SSH access:

```bash
uvx --python 3.13 \
  --from git+ssh://git@github.com/culturalheritagenus/pl-validator-articles \
  pl-validator-articles \
  --reconstructions-dir /absolute/path/to/reconstructions \
  --input-dir /absolute/path/to/inputs > reconstruction-report.md
```

The Markdown report includes findings, the unmatched-title percentage, and
fallback/ad-split diagnostics from `_metadata.json`. Inputs can be fragment
lists, `{id: text}` mappings, or module OCR JSON.

For pipeline runs, follow the validator's
[pipeline integration instructions](https://github.com/culturalheritagenus/pl-validator-articles#pipeline-integration).
Findings are report-only warnings and do not modify outputs.

### 4. Evaluate

Evaluates predicted results against ground truth XML. `--task` is required.

```bash
# Evaluate reconstruction
uv run article-reconstruction evaluate \
  -i data/1_interim/<dataset>/reconstructions/my_run \
  -g data/0_external/<dataset>/regions \
  --task reconstruction \
  --experiment-id "my_run_v00"

# Evaluate classification
uv run article-reconstruction evaluate \
  -i data/1_interim/<dataset>/classified \
  -g data/0_external/<dataset>/regions \
  --task classification \
  --experiment-id "my_run_classify"
```

| Option | Description |
|---|---|
| `-i` | Directory of predicted JSON files |
| `-g` | Directory of ground truth XML files |
| `--task` | `reconstruction` or `classification` (required) |
| `--experiment-id` | Identifier for this evaluation run |
| `--eval-dir` | Output directory for logs (default: `reports/evaluations`) |
| `--page-id` | Evaluate a single page |

### 5. Generate Suggestions (LLM Judge)

Analyzes the worst-performing pages of an evaluation run and suggests improvements.

```bash
uv run article-reconstruction suggest \
  --experiment-id "my_run_v00" \
  --focus clustering \
  --provider openrouter
```

| Option | Description |
|---|---|
| `--experiment-id` | Evaluation run to analyze (required) |
| `--focus` | `clustering`, `classification`, or `both` (default: `clustering`) |
| `--model` / `LLM_MODEL` | LLM model name (required) |
| `--provider` | Named provider from `providers.json` |
| `--tag` | Label for this run |
| `--model-kwargs` | JSON string of extra model arguments |
| `--backend` / `LLM_BACKEND` | LLM backend: `api` (default) or `local` (in-process transformers) |

### 6. Annotation Agreement (inter-annotator)

Compares two annotators' article XML directories purely on region membership — which regions belong to the same article. Topics, classes, and notes are out of scope. Articles are matched one-to-one by Jaccard similarity of their region-ref sets (`--match-threshold 1.0` = identical region sets); clustering metrics (pairwise F1, B³ F1) are computed on the full page partitions, and every disagreement (partial overlap, one-sided articles, empty-region articles) is listed in the report.

```bash
uv run article-reconstruction agree \
  --annotator-a data/0_external/ds_article_20260902/article_xml_frial \
  --annotator-b data/0_external/ds_article_20260902/article_xml_syafiq \
  --name-a frial --name-b syafiq
```

Writes a JSON log and a Markdown report to `--output` (default `reports/agreement/`) and prints a console summary. Pages meeting the agreement threshold (B³ F1 ≥ `--agreement-threshold`, default 1.0; article order and uuids never matter) are listed in a dedicated report section; `--copy-agreed PATH` copies both annotators' XML files for those pages into `PATH/<annotator name>/` (originals stay in place, e.g. for adjudication workflows). Exits 1 on mismatched file sets, duplicate region refs within a page, or unparseable XML.

| Option | Description |
|---|---|
| `--annotator-a` / `--annotator-b` | Annotator article XML directories (required) |
| `--name-a` / `--name-b` | Labels for the report (default: directory basenames) |
| `--match-threshold` | Jaccard cutoff for matching; `1.0` = identical region sets (default) |
| `--agreement-threshold` | B³ F1 cutoff for a page to count as agreed (default: 1.0) |
| `--copy-agreed` | Copy agreed pages' XML files into `PATH/<annotator name>/` (originals stay in place) |
| `--output` | Report directory (default: `reports/agreement`) |

### 7. jawi-pipeline integration

This repo also ships as a plug-in module for the [jawi-pipeline](../pipeline) framework, implementing `Module[ArticleReconstructionInput, ArticleReconstructionOutput]`: page OCR output (`OcrOutput`: page + regions with per-line OCR) in, article grouping (`{articles: dict[ArticleId, list[RegionId]]}`) out.

```bash
# single page file
uv run pl-article-reconstruction process \
  --input page.json --output out.json \
  --config '{"model": "gpt-5", "provider": "openrouter"}'

# directory of pages, chunked with checkpoint/resume
uv run pl-article-reconstruction bulk-process \
  --input pages_dir --output out_dir \
  --config '@config.json'
```

`--config` is inline JSON or `@path/to/config.json` (curl-style). Module settings:

| Setting | Description | Default |
|---|---|---|
| `model` / `base_url` / `api_key` / `provider` / `timeout` | LLM settings; fall back to `LLM_*` env vars | `None` (env) |
| `backend` | LLM backend: `api` (default) or `local` (in-process transformers) | `None` (env) |
| `prompt_file` | Clustering prompt (`.md`/`.json`/plain) | `prompts/v01.01.02.md` |
| `max_retries` | LLM call retries per page | `3` |
| `max_workers` | Concurrent pages in `bulk-process` | `1` |
| `article_id_prefix` | Prefix for generated `ArticleId`s | `article_` |

Text regions are converted to fragments (joined line OCR text + bbox geometry); image and empty-text regions are skipped. Unassigned text regions become separate `miscellaneous` articles. If LLM retries are exhausted, all text fragments receive this fallback and a warning identifies the page; other processing failures still raise in `process` and yield `None` in `bulk-process`. Each article maps to an `Article` carrying its `region_ids` plus the LLM's `title` and `item_class` (and `title_en` when the prompt provides it); fallback titles are unset and article IDs are sequential per page (`article_1`, …).

`bulk-process` waits for every LLM request in a framework chunk before applying
deterministic fixes or yielding outputs. The framework controls chunk boundaries
(`--chunk-size`, default 20 files); use `article-reconstruction cluster` for a
single final pass over the entire selected directory run. Single-page `process`
still returns a fully finalized page.

### 8. Fragment statistics and prompt debugging

`scripts/fragment_stats_report.py` profiles a fragments directory (or individual files): corpus
summary, per-page table, script mix (Jawi vs ASCII), OCR-garbage fragments, and an
optional group-vs-rest comparison (e.g. failing pages against the rest).

```bash
uv run python scripts/fragment_stats_report.py data/1_interim/<dataset>/fragments
uv run python scripts/fragment_stats_report.py <dir> --group failing_pages.txt --csv pages.csv
uv run python scripts/fragment_stats_report.py page.json --ascii-threshold 0.3
```

| Flag | Description |
|---|---|
| `--ascii-threshold` | `ascii_ratio` at or above which a page is flagged ASCII-dominant (default: 0.5) |
| `--group` | File of page ids (one per line) to compare against the remaining pages |
| `--sort-by` | Field for the per-page table (default: `chars`) |
| `--top` | Rows in the per-page tables (default: 20) |
| `--csv` | Write per-page rows to CSV |

Pages whose text is mostly ASCII rather than Jawi are listed separately — usually English
pages or OCR output that failed to recognise the Jawi script.

`scripts/dump_prompt.py` renders the exact prompt for one page (and an OpenAI-compatible
request body with `--payload`) so a response can be replayed and inspected outside the
pipeline:

```bash
uv run python scripts/dump_prompt.py --dataset <dataset> --page-id UM-1956-02-11-6 \
  --prompt prompts/v01.01.02.md --payload
```

## scripts/pipeline.sh

`scripts/pipeline.sh` orchestrates a full ETL → Classify → Cluster → Evaluate run in one command. It auto-detects dataset format (`articles/` → `etl`, `alto/` → `parse`) and skips steps that have already completed.

```bash
./scripts/pipeline.sh \
  --dataset ds-articlereconstruction-20260821 \
  --model Qwen/Qwen3-8B \
  --cluster-prompt prompts/v00.md \
  --classify-prompt prompts/classify_v01.md \
  --provider openrouter \
  --sample-size 20
```

| Flag | Description |
|---|---|
| `--dataset` | Dataset name under `data/0_external/` (required) |
| `--model` | LLM model name (required) |
| `--cluster-prompt` | Clustering prompt file (required) |
| `--classify-prompt` | Classification prompt file |
| `--skip-classification` | Skip classify step; cluster from raw fragments |
| `--sample-size` | Randomly sample N pages |
| `--seed` | Random seed (default: 42) |
| `--page-id` | Process a single page |
| `--provider` | Named provider from `providers.json` |
| `--tag` | Run label |
| `--model-kwargs` | JSON string of extra model arguments |
| `--max-workers` | Concurrent workers |
| `--max-tokens` | Cap generated tokens |
| `--frequency-penalty` | Reduce repetition |
| `--timeout` | API timeout in seconds (default: 300) |
| `--save-prompts` | Save individual prompts sent to the LLM |
| `--save-raw` | Save raw LLM responses for pages whose output fails to parse (`<output>/raw/`) |

## scripts/agree.sh

`scripts/agree.sh` wraps the `agree` command with the same flag names, pre-validating the input directories:

```bash
./scripts/agree.sh \
  --annotator-a data/0_external/ds_article_20260902/article_xml_frial \
  --annotator-b data/0_external/ds_article_20260902/article_xml_syafiq \
  --name-a frial --name-b syafiq \
  --output reports/agreement
```

## Prompt Files

Prompt files can be JSON (with `system_prompt` and optional `user_prompt_template` keys) or Markdown (with `# System Prompt` and `# User Prompt Template` heading sections).

## Evaluation Metrics

- **Pairwise clustering F1** — For every pair of fragments, checks whether they are co-grouped in the prediction vs. ground truth. Reports precision, recall, and F1.
- **Adjusted Rand Index (ARI)** — Similarity between predicted and ground truth clusterings across all fragment pairs, adjusted for chance.
- **B-Cubed F1** — Element-level metric. For each fragment, computes precision and recall based on how its cluster overlaps with the ground truth cluster, then averages across all fragments.
- **Class accuracy** — On items where the predicted fragment set exactly matches a ground truth item, checks whether the class label matches. Reported as a fraction (or `null` if no exact matches).
- **Coverage** — Fraction of ground truth fragments that appear in any predicted item. Below 1.0 means some fragments were missed entirely.

Evaluation logs are saved as JSON in `--eval-dir`. They contain per-page metrics, aggregate summaries (including execution time), and run configuration.

Open `dashboard.html` in your browser and select the project folder (or host it with a local server) to visualize these metrics.

### Export for Network Visualization

Export an evaluation log to nodes/edges CSV files for the [article-network-visualizer](https://github.com/nus/Jawi-Newspapers/article-network-visualizer):

```bash
uv run python scripts/generate_network.py --eval-log reports/evaluations/<file>.json
```

**Options:**
- `--output-dir`: Base output directory (default: `reports/networks`, env: `OUTPUT_DIR`)
- `--image-base-url`: Base URL for page scan images (default: `https://jawi.sgp1.digitaloceanspaces.com/page_scans`, env: `IMAGE_BASE_URL`)
- `--interim-dir`: Directory for cached fragments (default: `data/1_interim`)
- `--eval-name`: Override the auto-generated evaluation subdirectory name

This creates one CSV per page in `reports/networks/{eval_name}/nodes/` and `reports/networks/{eval_name}/edges/`. Nodes carry per-fragment coordinates, OCR text, and segment assignments. Edges connect fragments within the same predicted item, with `edge_weight` of `1.0` when the grouping agrees with ground truth and `-1.0` when it does not. Page-level metrics (`clustering_f1`, `bcubed_f1`, `coverage`, `class_accuracy`, `tp`, `fp`, `fn`) are appended as constant columns on every edge row.

## Testing

```bash
uv run pytest          # run all tests
uv run ruff check .    # lint
uv run ruff format .   # format
```

## Data Format

### Article JSON (new format input)

Each file is a `{region_id: ocr_text}` dict. Region IDs must match `<Region ref="...">` in the ground truth XML. Files live in `data/0_external/<dataset>/articles/`; ground truth XML in `data/0_external/<dataset>/regions/`.

### ALTO XML (legacy input)

Each `TextBlock` with text content becomes a fragment with an ID, OCR text, bounding box, and type. `Illustration` elements and empty text blocks are skipped.

### Article XML (ground truth)

Each `Article` element has a UUID, class (`article`, `advertisement`, `obituary`, `letter`, `caption`), topics, and region references matching fragment IDs. The classes `letter` and `caption` are folded into `miscellaneous` during evaluation.
