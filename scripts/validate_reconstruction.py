"""Report reconstruction findings and recorded fallback and advertisement diagnostics."""

import argparse
import json
from collections import Counter
from datetime import datetime
from hashlib import sha256
from html import escape
from pathlib import Path


def _input_ids(data: list[dict] | dict) -> set[str]:
    if isinstance(data, list):
        ids = {fragment["id"] for fragment in data}
    elif isinstance(data, dict):
        if "page" in data and "regions" in data:
            if not isinstance(data["regions"], list):
                raise TypeError("Input regions must be a list")
            ids = {region["id"] for region in data["regions"]}
        else:
            ids = set(data)
    else:
        raise TypeError("Input must be a fragment list, article mapping, or module OCR")
    if any(not isinstance(region_id, str) for region_id in ids):
        raise TypeError("Input region IDs must be strings")
    return ids


def _reconstructed_ids(data: list[dict] | dict) -> set[str]:
    if isinstance(data, dict):
        if not isinstance(data["articles"], dict):
            raise TypeError("Reconstructed articles must be a mapping")
        groups = (article["region_ids"] for article in data["articles"].values())
    elif isinstance(data, list):
        groups = (item["fragment_ids"] for item in data)
    else:
        raise TypeError("Reconstruction must be an item list or module output")
    ids = set()
    for group in groups:
        if not isinstance(group, list) or any(
            not isinstance(region_id, str) for region_id in group
        ):
            raise TypeError("Reconstructed region IDs must be lists of strings")
        ids.update(group)
    return ids


def _only_miscellaneous_articles(data: list[dict] | dict) -> bool:
    if isinstance(data, dict):
        articles = data["articles"].values()
        class_key = "item_class"
    else:
        articles = data
        class_key = "class"
    return all(article.get(class_key) == "miscellaneous" for article in articles)


def _diagnostic_text(value: object) -> str:
    return (
        escape(str(value), quote=False)
        .replace("\\", "\\\\")
        .replace("|", r"\|")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def _processing_diagnostics(directory: Path, paths: list[Path]) -> list[str]:
    lines = [
        "",
        "## Processing diagnostics",
        "",
        (
            "Informational records from `_metadata.json`. Fallback handling and ad "
            "splitting are intentional and do not contribute to validation findings."
        ),
    ]
    try:
        metadata = json.loads(
            (directory / "_metadata.json").read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        lines.extend(["", "Metadata unavailable: `_metadata.json` was not found."])
        return lines
    except (OSError, ValueError) as error:
        lines.extend(
            [
                "",
                (
                    "Metadata warning: unable to read `_metadata.json`: "
                    f"{_diagnostic_text(error)}"
                ),
            ]
        )
        return lines
    if not isinstance(metadata, dict):
        lines.extend(["", "Metadata warning: `_metadata.json` must contain an object."])
        return lines

    filenames = {path.name for path in paths}
    for key, title, header, separator in (
        (
            "fallback_pages",
            "Fallback pages",
            "| Page | Reason | Attempts | Fragments | Fragment IDs |",
            "| --- | --- | ---: | ---: | --- |",
        ),
        (
            "advertisement_splits",
            "Advertisement splits",
            "| Page | Original group | Resulting ads | Region IDs |",
            "| --- | ---: | ---: | --- |",
        ),
    ):
        lines.extend(["", f"### {title}", ""])
        if key not in metadata:
            lines.append(f"Unavailable: `{key}` was not recorded.")
            continue
        records = metadata[key]
        if not isinstance(records, dict):
            lines.append(
                f"Metadata warning: `{key}` must be an object keyed by page filename."
            )
            continue
        rows = []
        warnings = []
        for filename in sorted(name for name in records if name in filenames):
            record = records[filename]
            if key == "fallback_pages":
                if (
                    not isinstance(record, dict)
                    or not isinstance(record.get("reason"), str)
                    or type(record.get("attempts")) is not int
                    or record["attempts"] < 0
                    or type(record.get("fragment_count")) is not int
                    or record["fragment_count"] < 0
                    or not isinstance(record.get("fragment_ids"), list)
                    or any(
                        not isinstance(region_id, str)
                        for region_id in record["fragment_ids"]
                    )
                ):
                    warnings.append(
                        f"Metadata warning: invalid `{key}` record for "
                        f"{_diagnostic_text(filename)}."
                    )
                    continue
                rows.append(
                    f"| {_diagnostic_text(filename)} | "
                    f"{_diagnostic_text(record['reason'])} | {record['attempts']} | "
                    f"{record['fragment_count']} | "
                    f"{_diagnostic_text(', '.join(record['fragment_ids']) or '—')} |"
                )
            else:
                if not isinstance(record, list):
                    warnings.append(
                        f"Metadata warning: invalid `{key}` record for "
                        f"{_diagnostic_text(filename)}."
                    )
                    continue
                for index, group in enumerate(record, start=1):
                    if (
                        not isinstance(group, list)
                        or len(group) < 2
                        or any(not isinstance(region_id, str) for region_id in group)
                    ):
                        warnings.append(
                            f"Metadata warning: invalid `{key}` group {index} for "
                            f"{_diagnostic_text(filename)}."
                        )
                        continue
                    rows.append(
                        f"| {_diagnostic_text(filename)} | {index} | {len(group)} | "
                        f"{_diagnostic_text(', '.join(group))} |"
                    )
        if rows:
            lines.extend([header, separator])
            lines.extend(rows)
        elif warnings:
            lines.append("No usable records for these pages.")
        else:
            lines.append("None recorded for these pages.")
        if warnings:
            lines.append("")
            lines.extend(warnings)
    return lines


def build_report(reconstructions_dir: Path, input_dir: Path) -> str:
    paths = sorted(
        path
        for path in reconstructions_dir.glob("*.json")
        if not path.name.startswith("_")
    )
    if not paths:
        raise ValueError(f"No reconstruction JSON files found in {reconstructions_dir}")

    findings_by_code = Counter(
        {
            "empty-reconstruction": 0,
            "few-reconstructed-regions": 0,
            "only-miscellaneous-articles": 0,
            "unknown-region-id": 0,
        }
    )
    pages_with_findings = 0
    total_regions = 0
    results = []
    failures = []
    for path in paths:
        try:
            reconstruction = json.loads(path.read_text(encoding="utf-8"))
            reconstructed = _reconstructed_ids(reconstruction)
            original = _input_ids(
                json.loads((input_dir / path.name).read_text(encoding="utf-8"))
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            failures.append((path.stem, str(error)))
            continue
        unknown = sorted(reconstructed - original)
        page_findings = {}
        if not reconstructed:
            page_findings["empty-reconstruction"] = 1
        elif len(reconstructed) < 5:
            page_findings["few-reconstructed-regions"] = 1
        if reconstructed and _only_miscellaneous_articles(reconstruction):
            page_findings["only-miscellaneous-articles"] = 1
        if unknown:
            page_findings["unknown-region-id"] = len(unknown)
        findings_by_code.update(page_findings)
        pages_with_findings += bool(page_findings)
        total_regions += len(reconstructed)
        results.append(
            (
                sum(page_findings.values()),
                path.stem,
                len(reconstructed),
                ", ".join(page_findings),
                ", ".join(unknown) or "—",
            )
        )

    validated = len(results)
    source_hash = sha256(Path(__file__).read_bytes()).hexdigest()
    generated = datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")
    lines = [
        "# Validator report: reconstruction",
        "",
        f"Validator: scripts.validate_reconstruction:build_report @ sha256:{source_hash}  ",
        f"Generated: {generated}  ",
        f"Pages: {validated:,} validated, {len(failures):,} failed to load/validate  ",
        f"Pages with findings: {pages_with_findings:,}  ",
        f"Regions: {total_regions:,} reconstructed  ",
        f"Findings: {findings_by_code.total():,}",
        "",
        (
            "Findings are report-only warnings: they flag outputs to review, they do not "
            "prove errors, and an empty report does not establish quality."
        ),
        "",
        "## Findings by code",
        "",
        "| Code | Count | Per page (mean) |",
        "| --- | ---: | ---: |",
    ]
    for code, count in findings_by_code.items():
        mean = count / validated if validated else 0.0
        lines.append(f"| {code} | {count:,} | {mean:.2f} |")
    lines.extend(
        [
            "",
            "## Pages with the most findings",
            "",
            "All validated pages are listed, highest finding counts first.",
            "",
            "| Page | Regions | Findings | Codes | Unknown IDs |",
            "| --- | ---: | ---: | --- | --- |",
        ]
    )
    for count, page, regions, codes, unknown_text in sorted(
        results, key=lambda result: (-result[0], result[1])
    ):
        status = f"**{codes}**" if count else "OK"
        lines.append(f"| {page} | {regions} | {count} | {status} | {unknown_text} |")
    if failures:
        lines.extend(
            [
                "",
                "## Pages failed to load/validate",
                "",
                "| Page | Error |",
                "| --- | --- |",
            ]
        )
        for page, error in failures:
            lines.append(f"| {page} | {error} |")
    lines.extend(_processing_diagnostics(reconstructions_dir, paths))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reconstructions-dir", required=True, type=Path)
    parser.add_argument("--input-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = build_report(args.reconstructions_dir, args.input_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(report)


if __name__ == "__main__":
    main()
