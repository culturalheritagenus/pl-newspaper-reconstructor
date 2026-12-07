# scripts/

Runnable utilities and orchestration for the reconstruction project. All are invoked
from the repo root (paths inside assume the current working directory is the project
root). Scripts run with `uv run python scripts/<name>.py …`; shell scripts with
`bash scripts/<name>.sh …`.

## Orchestration

- `pipeline.sh` — Single end-to-end run: ETL/Parse → Classify → Cluster → Evaluate.
  Auto-detects dataset format and resumes finished steps.
- `agree.sh` — Wrapper around the `agree` command with shared flag names and
  input-directory pre-validation.

## Utility scripts

- `generate_network.py` — Export an evaluation log (`reports/evaluations/`) to
  nodes/edges CSV for the network visualizer.
  `uv run python scripts/generate_network.py --eval-log reports/evaluations/<file>.json`
- `dump_prompt.py` — Render the exact prompt (and, with `--payload`, an
  OpenAI-compatible request body) for one page, for offline debugging.
  `uv run python scripts/dump_prompt.py --dataset <ds> --page-id <id> --prompt prompts/v01.01.02.md --payload`
- `baseline_sweep.py` — Sweep geometry, geometry-NCD, XY-cut, and XY-Cut++
  parameters against ground truth and write `reports/baselines/sweep.{csv,md}`.
  Raw module OCR is required so every page region remains available as layout context.
  `uv run python scripts/baseline_sweep.py --ocr-dir <dataset>/json --gt-dir <dataset>/article_xml`
- `fragment_stats_report.py` — CLI wrapper over
  `newspaper_reconstructor.fragment_stats`: corpus stats and script mix for a
  fragments dir/file set (`--csv`, `--group`, `--ascii-threshold`).
  `uv run python scripts/fragment_stats_report.py data/1_interim/<ds>/fragments`
- `validate_reconstruction.py` — Print a validator-style Markdown report with a
  generation timestamp, script SHA-256, validated/failed page counts, reconstructed
  region totals, and findings by code (count and mean per validated page).
  `empty-reconstruction` flags pages with no regions; `few-reconstructed-regions`
  flags pages with 1–4 unique IDs; `only-miscellaneous-articles` flags nonempty
  pages containing only `miscellaneous` articles; `unknown-region-id` counts
  distinct IDs absent from that page's input. `title-not-in-fragments` counts
  `article` items whose nonempty original `title` is not found within any single
  assigned OCR fragment. Fragment order does not matter, and text is never joined
  across fragments. Unicode (NFKC) and whitespace are normalized, but wording,
  punctuation, and case must match.
  Missing, null, or blank titles, translated titles (`title_ms`, `title_en`), and
  non-article classes are skipped. A title-validation section shows the number
  checked and each unmatched title with its article and region IDs; legacy item
  lists use 1-based article positions. Findings are warnings to review, not proof
  of errors: older prompts allow generated topic descriptions rather than
  extracted titles.
  Every validated page is listed, highest finding counts first; load/validation
  failures are listed separately. Matches page JSON files by filename; `_` files
  are not validated as pages. A separate informational processing section reads
  `fallback_pages` and `advertisement_splits` from `_metadata.json`, showing
  reasons, attempt counts, fragment IDs/counts, and original ad groups/resulting
  ad counts. Only records matching reconstructed filenames are shown. Missing
  metadata is marked unavailable; malformed metadata produces diagnostic
  warnings without affecting page validation or finding totals.
  Inputs can be fragment lists, `{id: text}` mappings, or module OCR;
  outputs can be cluster item lists or module reconstruction JSON. No ground
  truth required.
  `uv run python scripts/validate_reconstruction.py --reconstructions-dir <reconstructions> --input-dir <inputs> > report.md`
- `build_continuation_dataset.py` — Build balanced, page-disjoint JSONL data for
  binary continuation classification.
  `uv run python scripts/build_continuation_dataset.py --articles-dir <dataset>/articles --regions-dir <dataset>/regions --output-dir <output>`
- `train_continuation_classifier.py` — Fine-tune or evaluate a BERT text-pair
  classifier. Requires the local transformers dependency group. Normally run
  through `experiments/continuation_classifier.sh`.
  `uv run --group local python scripts/train_continuation_classifier.py train --data-dir <data> --output-dir <model>`
- `token_lookup.py` — Look up the string form of a tokenizer token id. Requires the
  local transformers dependency group: `uv run --group local python scripts/token_lookup.py <model> <token_id>`
- `migrate_experiment_ids.py` — Backfill dataset name into `experiment_id` fields of
  existing evaluation logs.
