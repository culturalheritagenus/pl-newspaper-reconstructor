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

## Reconstruction validation

Reconstruction output validation is maintained in
[pl-validator-articles](https://github.com/culturalheritagenus/pl-validator-articles).
Use the [`uvx` command](../README.md#3d-validate-reconstruction) to run it from any
directory, or follow its
[pipeline integration instructions](https://github.com/culturalheritagenus/pl-validator-articles#pipeline-integration).
