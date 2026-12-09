"""Article reconstruction from ALTO XML text fragments using LLM prompting.

Workflow:
    1. Parse ALTO XML → fragment list (alto_to_json / load_fragments)
    2. Send fragments to LLM → reconstructed items (reconstruct_articles)
    3. Evaluate against ground truth (evaluate.py)
"""

import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from openai import APIError, APITimeoutError

from .llm import CompletionClient, LLMError

LLM_AND_IO_ERRORS = (
    APIError,
    APITimeoutError,
    LLMError,
    OSError,
    json.JSONDecodeError,
    ValueError,
)

ALTO_NS = "http://www.loc.gov/standards/alto/ns-v4#"


def alto_to_json(alto_path: str) -> list[dict]:
    """Parse an ALTO XML file, returning one entry per TextBlock with text.

    Skips Illustration elements and empty text blocks.
    """
    tree = ET.parse(alto_path)
    root = tree.getroot()
    ns = {"alto": ALTO_NS}

    result = []
    for tb in root.findall(".//alto:TextBlock", ns):
        strings = tb.findall(".//alto:String", ns)
        text = " ".join(s.get("CONTENT", "") for s in strings)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue

        entry = {
            "id": tb.get("ID"),
            "text": text,
            "type": tb.get("TYPE"),
            "hpos": int(tb.get("HPOS", 0)),
            "vpos": int(tb.get("VPOS", 0)),
            "width": int(tb.get("WIDTH", 0)),
            "height": int(tb.get("HEIGHT", 0)),
        }
        result.append(entry)
    return result


def classify_fragments(
    fragments: list[dict],
    client: CompletionClient,
    system_prompt: str,
    user_prompt_template: str,
    max_retries: int = 3,
    prompt_out_path: str | None = None,
    raw_out_path: str | None = None,
) -> dict[str, str] | None:
    """Send fragments to LLM for classification.

    Returns a dict mapping fragment ID to predicted class (e.g., {"fid1": "headline"}).
    Returns None if the LLM call fails.
    """
    frag_text = json.dumps(fragments, ensure_ascii=False, indent=2)
    user_prompt = user_prompt_template.format(fragments=frag_text)

    if prompt_out_path:
        os.makedirs(os.path.dirname(prompt_out_path), exist_ok=True)
        with open(prompt_out_path, "w", encoding="utf-8") as f:
            f.write(f"# System Prompt\n{system_prompt}\n\n# User Prompt\n{user_prompt}")

    truncated = False
    for attempt in range(max_retries):
        meta: dict = {}
        response: dict = {}
        try:
            raw = client.complete(
                system_prompt, user_prompt, meta=meta, raw_response=response
            )
        except (APITimeoutError, APIError) as e:
            if _handle_llm_error(e, attempt, max_retries):
                continue
            return None

        if raw_out_path:
            _save_raw_response(raw, raw_out_path, response or None)

        parsed = _parse_classification_response(raw)
        if parsed is not None:
            return _validate_classification(parsed, fragments)

        truncated = truncated or meta.get("finish_reason") == "length"
        _log_unparseable_response(raw, meta, attempt, max_retries)

        if attempt < max_retries - 1:
            continue

    print(
        f"  Failed to parse LLM response as JSON dict after {max_retries} attempts",
        file=sys.stderr,
    )
    if truncated:
        print(
            "  Response hit the token limit (finish_reason=length); raise --max-tokens",
            file=sys.stderr,
        )
    return None


@dataclass
class ReconstructionResult:
    items: list[dict]
    fragment_ids: list[str]
    attempts: int
    failure_reason: str | None = None


def reconstruct_articles(
    fragments: list[dict],
    client: CompletionClient,
    system_prompt: str,
    user_prompt_template: str,
    max_retries: int = 3,
    prompt_out_path: str | None = None,
    raw_out_path: str | None = None,
) -> ReconstructionResult:
    """Acquire a usable reconstruction proposal from the LLM."""
    fragment_ids = [fragment["id"] for fragment in fragments]
    if not fragments:
        return ReconstructionResult([], fragment_ids, 0)

    frag_text = json.dumps(fragments, ensure_ascii=False, indent=2)
    user_prompt = user_prompt_template.format(fragments=frag_text)

    if prompt_out_path:
        os.makedirs(os.path.dirname(prompt_out_path), exist_ok=True)
        with open(prompt_out_path, "w", encoding="utf-8") as f:
            f.write(f"# System Prompt\n{system_prompt}\n\n# User Prompt\n{user_prompt}")

    truncated = False
    failure_reason = "invalid_response"
    attempts = 0
    valid_ids = set(fragment_ids)
    for attempt in range(max_retries):
        attempts = attempt + 1
        response_meta: dict = {}
        response: dict = {}
        try:
            raw = client.complete(
                system_prompt, user_prompt, meta=response_meta, raw_response=response
            )
        except (APIError, LLMError) as e:
            if isinstance(e, APITimeoutError):
                failure_reason = "timeout"
            elif isinstance(e, LLMError):
                failure_reason = "llm_error"
            else:
                failure_reason = "api_error"
            if _handle_llm_error(e, attempt, max_retries):
                continue
            break

        if raw_out_path:
            _save_raw_response(raw, raw_out_path, response or None)

        parsed = _parse_json_response(raw)
        if parsed is not None and any(
            isinstance(fid, str) and fid in valid_ids
            for item in parsed
            if isinstance(item, dict) and isinstance(item.get("fragment_ids"), list)
            for fid in item["fragment_ids"]
        ):
            return ReconstructionResult(parsed, fragment_ids, attempts)

        failure_reason = "invalid_response"
        truncated = truncated or response_meta.get("finish_reason") == "length"
        _log_unparseable_response(raw, response_meta, attempt, max_retries)

    if failure_reason == "invalid_response":
        print(
            f"  Failed to obtain usable LLM reconstruction after {attempts} attempts",
            file=sys.stderr,
        )
        if truncated:
            print(
                "  Response hit the token limit (finish_reason=length); raise --max-tokens",
                file=sys.stderr,
            )
    return ReconstructionResult([], fragment_ids, attempts, failure_reason)


def postprocess_reconstruction(
    result: ReconstructionResult, *, metadata: dict | None = None
) -> list[dict]:
    """Filter a proposal, split advertisements, and assign every input fragment."""
    items = _validate_items(result.items, result.fragment_ids, metadata=metadata)
    return _complete_fragment_coverage(
        items,
        result.fragment_ids,
        metadata=metadata,
        reason=result.failure_reason or "unassigned_fragments",
        attempts=result.attempts,
    )


def _save_raw_response(
    raw: str, raw_out_path: str, response: dict | None = None
) -> None:
    """Save the full response payload when available, else the raw text."""
    os.makedirs(os.path.dirname(raw_out_path) or ".", exist_ok=True)
    with open(raw_out_path, "w", encoding="utf-8") as f:
        if response:
            json.dump(response, f, indent=2, ensure_ascii=False, default=str)
        else:
            f.write(raw)


def _log_unparseable_response(
    raw: str,
    meta: dict,
    attempt: int,
    max_retries: int,
) -> None:
    """Log why a response could not be parsed."""
    finish_reason = meta.get("finish_reason", "unknown")
    tail = raw[-300:].replace("\n", "\\n")
    print(
        f"  Unparseable response (attempt {attempt + 1}/{max_retries}, "
        f"finish_reason={finish_reason}): ...{tail}",
        file=sys.stderr,
    )


def _handle_llm_error(e: Exception, attempt: int, max_retries: int) -> bool:
    """Handle upstream LLM exceptions and return True if should retry."""
    source = "LLM" if isinstance(e, LLMError) else "API"
    if attempt < max_retries - 1:
        wait = 5 * (2**attempt)
        print(f"  {source} error: {e}. Retrying in {wait}s...", file=sys.stderr)
        time.sleep(wait)
        return True

    print(f"  {source} error after {max_retries} attempts: {e}", file=sys.stderr)
    return False


def _parse_classification_response(raw: str) -> dict | None:
    """Extract and parse a JSON dict mapping IDs to classes."""
    text = raw.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()

    # Extract from markdown fences if present
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if fence_match:
        try:
            result = json.loads(fence_match.group(1).strip())
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

    # Search backwards to find the last valid JSON dict
    end = text.rfind("}")
    if end != -1:
        for start in range(end, -1, -1):
            if text[start] == "{":
                try:
                    result = json.loads(text[start : end + 1])
                    if isinstance(result, dict):
                        return result
                except json.JSONDecodeError:
                    continue

    return None


def _validate_classification(classes: dict, fragments: list[dict]) -> dict:
    """Filter classification dict to only include valid fragment IDs."""
    valid_ids = {f["id"] for f in fragments}
    return {k: v for k, v in classes.items() if k in valid_ids and isinstance(v, str)}


def _parse_json_response(raw: str) -> list[dict] | None:
    """Extract and parse a JSON array from an LLM response.

    Handles markdown fences and surrounding text, ignoring <think> blocks.
    """
    text = raw.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()

    # Try extracting from markdown fences
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if fence_match:
        try:
            result = json.loads(fence_match.group(1).strip())
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

    # Search backwards to find the last valid JSON array
    end = text.rfind("]")
    if end != -1:
        for start in range(end, -1, -1):
            if text[start] == "[":
                try:
                    result = json.loads(text[start : end + 1])
                    if isinstance(result, list):
                        return result
                except json.JSONDecodeError:
                    continue

    return None


def _validate_items(
    items: list[dict], fragment_ids: list[str], *, metadata: dict | None = None
) -> list[dict]:
    """Filter proposed items and split multi-region advertisements."""
    valid_ids = set(fragment_ids)
    result = []
    for item in items:
        if not isinstance(item, dict):
            continue
        original_fids = item.get("fragment_ids")
        if not isinstance(original_fids, list) or not original_fids:
            continue
        fids = [
            fid for fid in original_fids if isinstance(fid, str) and fid in valid_ids
        ]
        if not fids:
            continue
        if item.get("class") == "advertisement" and len(fids) > 1:
            result.extend({**item, "fragment_ids": [fid]} for fid in fids)
            if metadata is not None:
                metadata.setdefault("advertisement_splits", []).append(fids)
        else:
            result.append(
                item if fids == original_fids else {**item, "fragment_ids": fids}
            )
    return result


def _complete_fragment_coverage(
    items: list[dict],
    fragment_ids: list[str],
    *,
    metadata: dict | None,
    reason: str,
    attempts: int,
) -> list[dict]:
    assigned_ids = {fid for item in items for fid in item["fragment_ids"]}
    missing_ids = [fid for fid in fragment_ids if fid not in assigned_ids]
    items.extend(
        {"fragment_ids": [fid], "title": None, "class": "miscellaneous"}
        for fid in missing_ids
    )
    if missing_ids and metadata is not None:
        metadata.update(
            reason=reason,
            attempts=attempts,
            fragment_ids=missing_ids,
            fragment_count=len(missing_ids),
        )
    return items
