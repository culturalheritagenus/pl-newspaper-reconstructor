import json

import pytest

from scripts.validate_reconstruction import build_report, main


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _reconstruction_output(items, module_output):
    if not module_output:
        return items
    keys = {"fragment_ids": "region_ids", "class": "item_class"}
    return {
        "articles": {
            f"article_{index}": {
                keys.get(key, key): value for key, value in item.items()
            }
            for index, item in enumerate(items, start=1)
        }
    }


@pytest.mark.parametrize("module_output", [False, True])
@pytest.mark.parametrize(
    ("groups", "count", "findings", "status"),
    [
        ([], 0, 1, "**empty-reconstruction**"),
        ([[]], 0, 1, "**empty-reconstruction**"),
        ([["a"]], 1, 1, "**few-reconstructed-regions**"),
        ([["a", "b", "c", "d"]], 4, 1, "**few-reconstructed-regions**"),
        ([["a", "b", "c", "d", "e"]], 5, 0, "OK"),
        (
            [["a", "b", "c", "d"], ["a", "a"]],
            4,
            1,
            "**few-reconstructed-regions**",
        ),
    ],
)
def test_counts_unique_regions(
    tmp_path, module_output, groups, count, findings, status
):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    _write_json(inputs / "page.json", dict.fromkeys("abcde", "text"))
    if module_output:
        output = {
            "articles": {
                str(index): {"region_ids": ids} for index, ids in enumerate(groups)
            }
        }
    else:
        output = [{"fragment_ids": ids} for ids in groups]
    _write_json(reconstructions / "page.json", output)

    report = build_report(reconstructions, inputs)

    assert f"| page | {count} | {findings} | {status} | — |" in report
    assert f"Regions: {count} reconstructed" in report


@pytest.mark.parametrize("module_output", [False, True])
@pytest.mark.parametrize(
    ("classes", "regions_per_article", "findings", "status"),
    [
        (["miscellaneous"], 5, 1, "**only-miscellaneous-articles**"),
        (["miscellaneous", "miscellaneous"], 3, 1, "**only-miscellaneous-articles**"),
        (
            ["miscellaneous"],
            1,
            2,
            "**few-reconstructed-regions, only-miscellaneous-articles**",
        ),
        (["miscellaneous", "article"], 3, 0, "OK"),
        (["article", "miscellaneous"], 3, 0, "OK"),
        (["miscellaneous", None], 3, 0, "OK"),
        ([], 0, 1, "**empty-reconstruction**"),
        (["miscellaneous"], 0, 1, "**empty-reconstruction**"),
    ],
)
def test_miscellaneous_only_pages(
    tmp_path, module_output, classes, regions_per_article, findings, status
):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    groups = [
        [f"r{article}_{region}" for region in range(regions_per_article)]
        for article in range(len(classes))
    ]
    ids = [region_id for group in groups for region_id in group]
    _write_json(inputs / "page.json", dict.fromkeys(ids, "text"))
    region_key, class_key = (
        ("region_ids", "item_class") if module_output else ("fragment_ids", "class")
    )
    items = [
        {region_key: group, class_key: item_class}
        for group, item_class in zip(groups, classes, strict=True)
    ]
    output = (
        {"articles": {str(index): item for index, item in enumerate(items)}}
        if module_output
        else items
    )
    _write_json(reconstructions / "page.json", output)

    report = build_report(reconstructions, inputs)

    assert f"| page | {len(ids)} | {findings} | {status} | — |" in report
    miscellaneous_count = int("only-miscellaneous-articles" in status)
    assert (
        f"| only-miscellaneous-articles | {miscellaneous_count} | {miscellaneous_count:.2f} |"
        in report
    )
    assert f"Findings: {findings}" in report


def test_unknown_ids_are_checked_against_matching_page(tmp_path):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    _write_json(inputs / "page.json", {"a": "text"})
    _write_json(inputs / "other_page.json", {"wrong_b": "text"})
    _write_json(
        reconstructions / "page.json",
        [{"fragment_ids": ["a", "wrong_b", "wrong_a"]}],
    )

    report = build_report(reconstructions, inputs)

    assert (
        "| page | 3 | 3 | **few-reconstructed-regions, unknown-region-id** | wrong_a, wrong_b |"
        in report
    )
    assert "Pages: 1 validated, 0 failed to load/validate" in report
    assert "Pages with findings: 1" in report
    assert "Findings: 3" in report
    assert "| empty-reconstruction | 0 | 0.00 |" in report
    assert "| few-reconstructed-regions | 1 | 1.00 |" in report
    assert "| unknown-region-id | 2 | 2.00 |" in report


def test_report_checks_every_reconstructed_page_and_skips_metadata(tmp_path):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    _write_json(inputs / "a.json", dict.fromkeys("abcde", "text"))
    _write_json(inputs / "b.json", {"a": "text"})
    _write_json(inputs / "input_only.json", {"a": "text"})
    _write_json(reconstructions / "b.json", [])
    _write_json(reconstructions / "a.json", [{"fragment_ids": list("abcde")}])
    _write_json(inputs / "c.json", {"a": "text"})
    _write_json(inputs / "d.json", {"a": "text"})
    _write_json(reconstructions / "c.json", [{"fragment_ids": ["a", "invented"]}])
    _write_json(reconstructions / "d.json", [{"fragment_ids": ["a"]}])
    (reconstructions / "_metadata.json").write_text("not page JSON", encoding="utf-8")

    report = build_report(reconstructions, inputs)

    summary, _ = report.split("## Pages with the most findings", 1)
    assert "Pages: 4 validated, 0 failed to load/validate" in summary
    assert "Pages with findings: 3" in summary
    assert "Regions: 8 reconstructed" in summary
    assert "Findings: 4" in summary
    assert "| empty-reconstruction | 1 | 0.25 |" in summary
    assert "| few-reconstructed-regions | 2 | 0.50 |" in summary
    assert "| unknown-region-id | 1 | 0.25 |" in summary
    assert "| a | 5 | 0 | OK | — |" in report
    assert "| b | 0 | 1 | **empty-reconstruction** | — |" in report
    assert report.index("| c |") < report.index("| b |")
    assert report.index("| b |") < report.index("| d |") < report.index("| a |")
    assert "input_only" not in report
    assert "## Processing diagnostics" in report
    assert "Metadata warning: unable to read `_metadata.json`" in report


@pytest.mark.parametrize(
    "data",
    [
        {"a": "text"},
        [{"id": "a", "text": "text"}],
        {"page": {"id": "page"}, "regions": [{"id": "a", "line_ocr": []}]},
    ],
)
def test_cli_accepts_existing_input_formats(tmp_path, monkeypatch, capsys, data):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    _write_json(inputs / "page.json", data)
    _write_json(
        reconstructions / "page.json",
        {"articles": {"one": {"region_ids": ["a"], "item_class": "miscellaneous"}}},
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "validate_reconstruction.py",
            "--reconstructions-dir",
            str(reconstructions),
            "--input-dir",
            str(inputs),
        ],
    )

    main()

    assert (
        "| page | 1 | 2 | **few-reconstructed-regions, only-miscellaneous-articles** | — |"
        in capsys.readouterr().out
    )


def test_missing_input_is_reported_as_a_load_failure(tmp_path):
    _write_json(tmp_path / "reconstructions" / "page.json", [])

    report = build_report(tmp_path / "reconstructions", tmp_path / "inputs")

    assert "Pages: 0 validated, 1 failed to load/validate" in report
    assert "Pages with findings: 0" in report
    assert "Findings: 0" in report
    assert "| empty-reconstruction | 0 | 0.00 |" in report
    assert "## Pages failed to load/validate" in report
    assert "page.json" in report


def test_no_reconstructed_pages_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="No reconstruction JSON files found"):
        build_report(tmp_path / "reconstructions", tmp_path / "inputs")


def test_unknown_ids_are_findings_even_with_five_or_more_regions(tmp_path):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    _write_json(inputs / "page.json", dict.fromkeys("abcd", "text"))
    _write_json(
        reconstructions / "page.json",
        [{"fragment_ids": list("abcdef") + ["f"]}],
    )

    report = build_report(reconstructions, inputs)

    assert "| few-reconstructed-regions | 0 | 0.00 |" in report
    assert "| unknown-region-id | 2 | 2.00 |" in report
    assert "| page | 6 | 2 | **unknown-region-id** | e, f |" in report


@pytest.mark.parametrize("malformed_input", [False, True])
def test_bad_json_is_reported_without_skipping_other_pages(tmp_path, malformed_input):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    for page in ("bad", "good"):
        _write_json(inputs / f"{page}.json", dict.fromkeys("abcde", "text"))
        _write_json(reconstructions / f"{page}.json", [{"fragment_ids": list("abcde")}])
    bad_dir = inputs if malformed_input else reconstructions
    (bad_dir / "bad.json").write_text("{", encoding="utf-8")

    report = build_report(reconstructions, inputs)

    assert "Pages: 1 validated, 1 failed to load/validate" in report
    assert "Pages with findings: 0" in report
    assert "Regions: 5 reconstructed" in report
    assert "Findings: 0" in report
    assert "| good | 5 | 0 | OK | — |" in report
    assert "| bad |" in report.split("## Pages failed to load/validate", 1)[1]


@pytest.mark.parametrize(
    ("input_data", "output_data"),
    [
        ({"a": "text"}, {"articles": []}),
        ({"a": "text"}, [{"fragment_ids": "abcde"}]),
        ({"a": "text"}, [{"fragment_ids": [1]}]),
        ({"a": "text"}, None),
        ({"a": None}, []),
        ([{"id": "a", "text": 7}], []),
        (
            {"page": {}, "regions": [{"id": "a", "line_ocr": [{"text": None}]}]},
            [],
        ),
        ({"page": {}, "regions": {}}, []),
        ([{"id": 1}], []),
        (None, []),
    ],
)
def test_invalid_region_data_is_not_treated_as_an_empty_page(
    tmp_path, input_data, output_data
):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    _write_json(inputs / "page.json", input_data)
    _write_json(reconstructions / "page.json", output_data)

    report = build_report(reconstructions, inputs)

    assert "Pages: 0 validated, 1 failed to load/validate" in report
    assert "Findings: 0" in report
    assert "| empty-reconstruction | 0 | 0.00 |" in report


@pytest.mark.parametrize("module_output", [False, True])
def test_processing_diagnostics_are_informational(tmp_path, module_output):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    _write_json(inputs / "page.json", dict.fromkeys("abcdefgh", "text"))
    items = [
        {"fragment_ids": ["a", "b"], "class": "article"},
        *(
            {"fragment_ids": [region_id], "class": "advertisement"}
            for region_id in "dchgf"
        ),
        {"fragment_ids": ["e"], "class": "miscellaneous"},
    ]
    output = (
        {
            "articles": {
                str(index): {
                    "region_ids": item["fragment_ids"],
                    "item_class": item["class"],
                }
                for index, item in enumerate(items)
            }
        }
        if module_output
        else items
    )
    _write_json(reconstructions / "page.json", output)
    _write_json(
        reconstructions / "_metadata.json",
        {
            "fallback_pages": {
                "page.json": {
                    "reason": "unassigned_fragments",
                    "attempts": 2,
                    "fragment_count": 1,
                    "fragment_ids": ["e"],
                },
                "absent.json": {
                    "reason": "orphan",
                    "attempts": 3,
                    "fragment_count": 2,
                    "fragment_ids": ["orphan_a", "orphan_b"],
                },
            },
            "advertisement_splits": {
                "page.json": [["d", "c"], ["h", "g"]],
                "absent.json": [["orphan_a", "orphan_b"]],
            },
            "unrelated": "not-surfaced",
        },
    )

    report = build_report(reconstructions, inputs)

    assert "Pages: 1 validated, 0 failed to load/validate" in report
    assert "Pages with findings: 0" in report
    assert "Findings: 0" in report
    assert "| page | 8 | 0 | OK | — |" in report
    assert "## Processing diagnostics" in report
    assert "### Fallback pages" in report
    assert "| page.json | unassigned_fragments | 2 | 1 | e |" in report
    assert "### Advertisement splits" in report
    assert "| page.json | 1 | 2 | d, c |" in report
    assert "| page.json | 2 | 2 | h, g |" in report
    assert "Metadata warning:" not in report
    assert "absent.json" not in report
    assert "orphan" not in report
    assert "not-surfaced" not in report


@pytest.mark.parametrize(
    ("metadata_json", "expected_message"),
    [
        (None, "Metadata unavailable: `_metadata.json` was not found."),
        ("{}", "Unavailable: `fallback_pages` was not recorded."),
        (
            '{"fallback_pages": {}, "advertisement_splits": {}}',
            "None recorded for these pages.",
        ),
        ("[]", "Metadata warning: `_metadata.json` must contain an object."),
        ("null", "Metadata warning: `_metadata.json` must contain an object."),
    ],
)
def test_processing_metadata_availability(tmp_path, metadata_json, expected_message):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    _write_json(inputs / "page.json", dict.fromkeys("abcde", "text"))
    _write_json(
        reconstructions / "page.json",
        [{"fragment_ids": list("abcde"), "class": "article"}],
    )
    if metadata_json is not None:
        (reconstructions / "_metadata.json").write_text(metadata_json, encoding="utf-8")

    report = build_report(reconstructions, inputs)

    assert expected_message in report
    assert ("Metadata warning:" in report) == ("Metadata warning:" in expected_message)
    assert "Pages: 1 validated, 0 failed to load/validate" in report
    assert "Findings: 0" in report
    assert "| page | 5 | 0 | OK | — |" in report


@pytest.mark.parametrize(
    ("key", "invalid_value", "expected_row"),
    [
        ("fallback_pages", [], "| page.json | 1 | 2 | b, a |"),
        ("fallback_pages", {"page.json": None}, "| page.json | 1 | 2 | b, a |"),
        ("fallback_pages", {"page.json": {}}, "| page.json | 1 | 2 | b, a |"),
        (
            "fallback_pages",
            {
                "page.json": {
                    "reason": "api_error",
                    "attempts": True,
                    "fragment_count": 1,
                    "fragment_ids": ["e"],
                }
            },
            "| page.json | 1 | 2 | b, a |",
        ),
        (
            "fallback_pages",
            {
                "page.json": {
                    "reason": "api_error",
                    "attempts": 3,
                    "fragment_count": 1,
                    "fragment_ids": [7],
                }
            },
            "| page.json | 1 | 2 | b, a |",
        ),
        ("advertisement_splits", [], "| page.json | api_error | 3 | 1 | e |"),
        (
            "advertisement_splits",
            {"page.json": "invalid"},
            "| page.json | api_error | 3 | 1 | e |",
        ),
        (
            "advertisement_splits",
            {"page.json": [["a"], "invalid", ["b", None], ["d", "c"]]},
            "| page.json | 4 | 2 | d, c |",
        ),
    ],
)
def test_invalid_metadata_preserves_page_validation_and_valid_diagnostics(
    tmp_path, key, invalid_value, expected_row
):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    _write_json(inputs / "page.json", dict.fromkeys("abcde", "text"))
    _write_json(
        reconstructions / "page.json",
        [{"fragment_ids": list("abcde"), "class": "article"}],
    )
    metadata = {
        "fallback_pages": {
            "page.json": {
                "reason": "api_error",
                "attempts": 3,
                "fragment_count": 1,
                "fragment_ids": ["e"],
            }
        },
        "advertisement_splits": {"page.json": [["b", "a"]]},
    }
    metadata[key] = invalid_value
    _write_json(reconstructions / "_metadata.json", metadata)

    report = build_report(reconstructions, inputs)

    assert "Metadata warning:" in report
    assert expected_row in report
    assert "Pages: 1 validated, 0 failed to load/validate" in report
    assert "Findings: 0" in report
    assert "| page | 5 | 0 | OK | — |" in report


def test_processing_diagnostic_cells_are_escaped(tmp_path):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    _write_json(
        inputs / "page.json", dict.fromkeys(["r|one", "b", "c", "d", "e"], "text")
    )
    _write_json(
        reconstructions / "page.json",
        [
            {"fragment_ids": ["b", "c"], "class": "article"},
            {"fragment_ids": ["e"], "class": "advertisement"},
            {"fragment_ids": ["d"], "class": "advertisement"},
            {"fragment_ids": ["r|one"], "class": "miscellaneous"},
        ],
    )
    _write_json(
        reconstructions / "_metadata.json",
        {
            "fallback_pages": {
                "page.json": {
                    "reason": "upstream | unavailable\n<retry>",
                    "attempts": 3,
                    "fragment_count": 1,
                    "fragment_ids": ["r|one"],
                }
            },
            "advertisement_splits": {"page.json": [["e", "d"]]},
        },
    )

    report = build_report(reconstructions, inputs)

    assert (
        r"| page.json | upstream \| unavailable &lt;retry&gt; | 3 | 1 | r\|one |"
        in report
    )
    assert "<retry>" not in report
    assert "Metadata warning:" not in report
    assert "Findings: 0" in report


@pytest.mark.parametrize("module_output", [False, True])
@pytest.mark.parametrize("input_format", ["mapping", "fragments", "module"])
@pytest.mark.parametrize("region_ids", [list("abcde"), list("edcba")])
@pytest.mark.parametrize(
    ("first", "second", "title", "matches"),
    [
        ("body", "prefix عنوان الخبر suffix", "عنوان الخبر", True),
        ("خبر \n\t اليوم", "body", " \tخبر\u00a0اليوم\n", True),
        ("ﻻ خبر", "body", "لا خبر", True),
        ("Cafe\u0301 report", "body", "Café report", True),
        ("الطويل", "العنوان", "العنوان الطويل", False),
        ("الطويل", "العنوان", "الطويل العنوان", False),
        ("آخر خبر", "عنوان نص", "عنوان خبر", False),
        ("عنوان؟", "body", "عنوان!", False),
        ("ک", "body", "ك", False),
    ],
)
def test_article_title_matches_assigned_ocr(
    tmp_path, module_output, input_format, region_ids, first, second, title, matches
):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    texts = {"a": first, "b": second, **dict.fromkeys("cde", "body")}
    if input_format == "mapping":
        source = texts
    elif input_format == "fragments":
        source = [{"id": region_id, "text": text} for region_id, text in texts.items()]
    else:
        source = {
            "page": {"id": "page"},
            "regions": [
                {
                    "id": region_id,
                    "line_ocr": [{"text": line} for line in text.splitlines()],
                }
                for region_id, text in texts.items()
            ],
        }
    _write_json(inputs / "page.json", source)
    _write_json(
        reconstructions / "page.json",
        _reconstruction_output(
            [{"fragment_ids": region_ids, "class": "article", "title": title}],
            module_output,
        ),
    )

    report = build_report(reconstructions, inputs)

    count = int(not matches)
    assert "Pages: 1 validated, 0 failed to load/validate" in report
    assert "Titles checked: 1" in report
    assert f"| title-not-in-fragments | {count} | {count:.2f} |" in report
    assert f"Findings: {count}" in report
    if matches:
        assert "| page | 5 | 0 | OK | — |" in report
        assert "No unmatched titles." in report
    else:
        article_id = "article_1" if module_output else "1"
        assert "| page | 5 | 1 | **title-not-in-fragments** | — |" in report
        assert f"| page | {article_id} | {title} | {', '.join(region_ids)} |" in report


@pytest.mark.parametrize("module_output", [False, True])
@pytest.mark.parametrize("location", ["unassigned", "other-article", "other-page"])
def test_article_title_does_not_match_unrelated_text(tmp_path, module_output, location):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    texts = dict.fromkeys("abcde", "body")
    if location == "unassigned":
        texts["unassigned"] = "Unrelated headline"
    elif location == "other-article":
        texts["c"] = "Unrelated headline"
    else:
        _write_json(inputs / "other.json", {"a": "Unrelated headline"})
    _write_json(inputs / "page.json", texts)
    _write_json(
        reconstructions / "page.json",
        _reconstruction_output(
            [
                {
                    "fragment_ids": ["a", "b"],
                    "class": "article",
                    "title": "Unrelated headline",
                },
                {"fragment_ids": list("cde"), "class": "miscellaneous"},
            ],
            module_output,
        ),
    )

    report = build_report(reconstructions, inputs)

    article_id = "article_1" if module_output else "1"
    assert "Titles checked: 1" in report
    assert "| title-not-in-fragments | 1 | 1.00 |" in report
    assert f"| page | {article_id} | Unrelated headline | a, b |" in report
    assert "Findings: 1" in report


@pytest.mark.parametrize("module_output", [False, True])
def test_only_nonempty_original_article_titles_are_checked(tmp_path, module_output):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    _write_json(
        inputs / "page.json",
        {**dict.fromkeys("abcdefg", "body"), "h": "Visible headline"},
    )
    items = [
        {"fragment_ids": ["a"], "class": "article"},
        {"fragment_ids": ["b"], "class": "article", "title": None},
        {"fragment_ids": ["c"], "class": "article", "title": ""},
        {"fragment_ids": ["d"], "class": "article", "title": " \t\n"},
        {"fragment_ids": ["e"], "class": "advertisement", "title": "Ad description"},
        {"fragment_ids": ["f"], "class": "miscellaneous", "title": "Other description"},
        {"fragment_ids": ["g"], "title": "Unclassified description"},
        {
            "fragment_ids": ["h"],
            "class": "article",
            "title": "Visible headline",
            "title_ms": "Translated title",
            "title_en": "Another translation",
        },
    ]
    _write_json(
        reconstructions / "page.json", _reconstruction_output(items, module_output)
    )

    report = build_report(reconstructions, inputs)

    assert "Titles checked: 1" in report
    assert "Findings: 0" in report
    assert "| page | 8 | 0 | OK | — |" in report
    assert "No unmatched titles." in report


@pytest.mark.parametrize("module_output", [False, True])
def test_title_findings_count_articles_and_rank_pages(tmp_path, module_output):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    for page in ("clean", "unmatched"):
        _write_json(inputs / f"{page}.json", dict.fromkeys("abcde", "Actual headline"))
        items = [
            {
                "fragment_ids": ["a", "b"],
                "class": "article",
                "title": "Actual headline",
            },
            {
                "fragment_ids": list("cde"),
                "class": "article",
                "title": "Actual headline",
            },
        ]
        if page == "unmatched":
            items[0]["title"] = "First invented headline"
            items[1]["title"] = "Second invented headline"
        _write_json(
            reconstructions / f"{page}.json",
            _reconstruction_output(items, module_output),
        )

    report = build_report(reconstructions, inputs)

    assert "Titles checked: 4" in report
    assert "| title-not-in-fragments | 2 | 1.00 |" in report
    assert "Pages with findings: 1" in report
    assert "Findings: 2" in report
    assert "| unmatched | 5 | 2 | **title-not-in-fragments** | — |" in report
    assert report.index("| unmatched |") < report.index("| clean |")
    assert "First invented headline" in report
    assert "Second invented headline" in report


@pytest.mark.parametrize("module_output", [False, True])
@pytest.mark.parametrize("title", [7, True, [], {}])
def test_invalid_title_is_a_page_validation_failure(tmp_path, module_output, title):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    for page, page_title in (("bad", title), ("good", "Actual headline")):
        _write_json(inputs / f"{page}.json", dict.fromkeys("abcde", "Actual headline"))
        _write_json(
            reconstructions / f"{page}.json",
            _reconstruction_output(
                [
                    {
                        "fragment_ids": list("abcde"),
                        "class": "article",
                        "title": page_title,
                    }
                ],
                module_output,
            ),
        )

    report = build_report(reconstructions, inputs)

    assert "Pages: 1 validated, 1 failed to load/validate" in report
    assert "Titles checked: 1" in report
    assert "Findings: 0" in report
    assert "| good | 5 | 0 | OK | — |" in report
    assert "| bad | Article titles must be strings or null |" in report


@pytest.mark.parametrize("module_output", [False, True])
def test_unmatched_title_details_are_escaped(tmp_path, module_output):
    inputs = tmp_path / "inputs"
    reconstructions = tmp_path / "reconstructions"
    region_ids = ["r|one", "b", "c", "d", "e"]
    _write_json(inputs / "page.json", dict.fromkeys(region_ids, "body"))
    _write_json(
        reconstructions / "page.json",
        _reconstruction_output(
            [
                {
                    "fragment_ids": region_ids,
                    "class": "article",
                    "title": "Invented | <headline>\nnext",
                }
            ],
            module_output,
        ),
    )

    report = build_report(reconstructions, inputs)

    article_id = "article_1" if module_output else "1"
    assert (
        f"| page | {article_id} | Invented \\| &lt;headline&gt; next | "
        r"r\|one, b, c, d, e |"
    ) in report
    assert "<headline>" not in report
    assert "| title-not-in-fragments | 1 | 1.00 |" in report
