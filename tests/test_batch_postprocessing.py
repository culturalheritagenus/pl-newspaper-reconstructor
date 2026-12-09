import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from newspaper_reconstructor.cli import app
from newspaper_reconstructor.llm import LLMError

runner = CliRunner()


def _prepare(tmp_path, pages, *, module_format=False, max_workers=1):
    inputs = tmp_path / "fragments"
    inputs.mkdir()
    for page in pages:
        fragments = [
            {"id": f"{page}-{suffix}", "text": f"{page} OCR text {suffix}"}
            for suffix in ("1", "2", "missing")
        ]
        (inputs / f"{page}.json").write_text(json.dumps(fragments), encoding="utf-8")
    prompt = tmp_path / "prompt.md"
    prompt.write_text(
        "# System Prompt\nReconstruct articles.\n\n"
        "# User Prompt Template\n{fragments}\n",
        encoding="utf-8",
    )
    output = tmp_path / "output"
    args = [
        "cluster",
        "-i",
        str(inputs),
        "-o",
        str(output),
        "-p",
        str(prompt),
        "--model",
        "test-model",
        "--max-workers",
        str(max_workers),
    ]
    if module_format:
        args.append("--module-format")
    return inputs, output, args


def _advertisement(fragments):
    return json.dumps(
        [
            {
                "fragment_ids": [fragments[1]["id"], fragments[0]["id"]],
                "class": "advertisement",
                "title": "Advertisement",
            }
        ]
    )


@pytest.mark.parametrize("module_format", [False, True])
@pytest.mark.parametrize("max_workers", [1, 3])
def test_all_requests_and_retries_finish_before_any_final_page(
    tmp_path, module_format, max_workers
):
    _, output, args = _prepare(
        tmp_path,
        ("ad", "failed", "news"),
        module_format=module_format,
        max_workers=max_workers,
    )
    client = MagicMock()

    def complete(system, user, meta=None, raw_response=None):
        assert not list(output.glob("*.json"))
        fragments = json.loads(user)
        if fragments[0]["id"].startswith("failed-"):
            raise LLMError("upstream unavailable")
        if fragments[0]["id"].startswith("news-"):
            return json.dumps(
                [
                    {
                        "fragment_ids": [fragment["id"] for fragment in fragments],
                        "class": "article",
                        "title": "News",
                    }
                ]
            )
        return _advertisement(fragments)

    client.complete.side_effect = complete
    with (
        patch("newspaper_reconstructor.cli.make_client", return_value=client),
        patch("newspaper_reconstructor.reconstruct.time.sleep"),
    ):
        result = runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    assert client.complete.call_count == 5
    region_key, class_key = (
        ("region_ids", "item_class") if module_format else ("fragment_ids", "class")
    )
    ad_output = json.loads((output / "ad.json").read_text(encoding="utf-8"))
    failed_output = json.loads((output / "failed.json").read_text(encoding="utf-8"))
    if module_format:
        ad_items = list(ad_output["articles"].values())
        failed_items = list(failed_output["articles"].values())
    else:
        ad_items, failed_items = ad_output, failed_output
    assert [item[region_key] for item in ad_items] == [
        ["ad-2"],
        ["ad-1"],
        ["ad-missing"],
    ]
    assert [item[class_key] for item in ad_items] == [
        "advertisement",
        "advertisement",
        "miscellaneous",
    ]
    assert [item[region_key] for item in failed_items] == [
        ["failed-1"],
        ["failed-2"],
        ["failed-missing"],
    ]
    assert all(item[class_key] == "miscellaneous" for item in failed_items)
    metadata = json.loads((output / "_metadata.json").read_text(encoding="utf-8"))
    assert metadata["advertisement_splits"] == {"ad.json": [["ad-2", "ad-1"]]}
    assert metadata["fallback_pages"] == {
        "ad.json": {
            "reason": "unassigned_fragments",
            "attempts": 1,
            "fragment_ids": ["ad-missing"],
            "fragment_count": 1,
        },
        "failed.json": {
            "reason": "llm_error",
            "attempts": 3,
            "fragment_ids": ["failed-1", "failed-2", "failed-missing"],
            "fragment_count": 3,
        },
    }
    assert not list((output / "_pending").glob("*.json"))
    assert not list(output.rglob("*.tmp"))


def test_interrupted_request_phase_reuses_compact_proposals_on_resume(tmp_path):
    inputs, output, args = _prepare(tmp_path, ("a", "b"))
    first_client = MagicMock()

    def interrupted(system, user, meta=None, raw_response=None):
        fragments = json.loads(user)
        if fragments[0]["id"] == "b-1":
            raise KeyboardInterrupt
        return _advertisement(fragments)

    first_client.complete.side_effect = interrupted
    with patch("newspaper_reconstructor.cli.make_client", return_value=first_client):
        first = runner.invoke(app, args)

    assert first.exit_code != 0
    assert not list(output.glob("*.json"))
    checkpoint_path = output / "_pending" / "a.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    assert checkpoint == {
        "items": [
            {
                "fragment_ids": ["a-2", "a-1"],
                "class": "advertisement",
                "title": "Advertisement",
            }
        ],
        "fragment_ids": ["a-1", "a-2", "a-missing"],
        "attempts": 1,
        "failure_reason": None,
    }
    (inputs / "a.json").write_text("no longer readable OCR JSON", encoding="utf-8")
    second_client = MagicMock()

    def resumed_request(system, user, meta=None, raw_response=None):
        assert not list(output.glob("*.json"))
        fragments = json.loads(user)
        assert fragments[0]["id"] == "b-1"
        return _advertisement(fragments)

    second_client.complete.side_effect = resumed_request
    with patch("newspaper_reconstructor.cli.make_client", return_value=second_client):
        resumed = runner.invoke(app, args)

    assert resumed.exit_code == 0, resumed.output
    assert second_client.complete.call_count == 1
    assert [
        item["fragment_ids"]
        for item in json.loads((output / "a.json").read_text(encoding="utf-8"))
    ] == [["a-2"], ["a-1"], ["a-missing"]]
    metadata = json.loads((output / "_metadata.json").read_text(encoding="utf-8"))
    assert metadata["advertisement_splits"]["a.json"] == [["a-2", "a-1"]]
    assert metadata["fallback_pages"]["a.json"]["fragment_ids"] == ["a-missing"]
    assert not list((output / "_pending").glob("*.json"))


def test_metadata_commit_failure_keeps_proposals_for_replay(tmp_path):
    _, output, args = _prepare(tmp_path, ("a",))
    client = MagicMock()
    client.complete.side_effect = lambda system, user, **kwargs: _advertisement(
        json.loads(user)
    )
    with (
        patch("newspaper_reconstructor.cli.make_client", return_value=client),
        patch(
            "newspaper_reconstructor.cli._save_stage_metadata",
            side_effect=OSError("metadata disk full"),
        ),
    ):
        first = runner.invoke(app, args)

    assert first.exit_code != 0
    original_output = (output / "a.json").read_bytes()
    assert (output / "_pending" / "a.json").exists()
    resumed_client = MagicMock()
    resumed_client.complete.side_effect = AssertionError(
        "must reuse the saved proposal"
    )
    with patch("newspaper_reconstructor.cli.make_client", return_value=resumed_client):
        resumed = runner.invoke(app, args)

    assert resumed.exit_code == 0, resumed.output
    resumed_client.complete.assert_not_called()
    assert (output / "a.json").read_bytes() == original_output
    metadata = json.loads((output / "_metadata.json").read_text(encoding="utf-8"))
    assert metadata["advertisement_splits"] == {"a.json": [["a-2", "a-1"]]}
    assert metadata["fallback_pages"] == {
        "a.json": {
            "reason": "unassigned_fragments",
            "attempts": 1,
            "fragment_ids": ["a-missing"],
            "fragment_count": 1,
        }
    }
    assert not list((output / "_pending").glob("*.json"))


def test_interrupted_final_write_does_not_hide_or_lose_a_page(tmp_path):
    _, output, args = _prepare(tmp_path, ("a", "b"))
    client = MagicMock()
    client.complete.side_effect = lambda system, user, **kwargs: _advertisement(
        json.loads(user)
    )
    original_dump = json.dump

    def failing_dump(value, stream, *args, **kwargs):
        if Path(stream.name) == output / "a.json.tmp":
            stream.write("{")
            raise OSError("output disk full")
        return original_dump(value, stream, *args, **kwargs)

    with (
        patch("newspaper_reconstructor.cli.make_client", return_value=client),
        patch("newspaper_reconstructor.cli.json.dump", side_effect=failing_dump),
    ):
        first = runner.invoke(app, args)

    assert first.exit_code == 0, first.output
    assert "Clustered 1/2 files" in first.output
    assert "Error post-processing a.json" in first.output
    assert not (output / "a.json").exists()
    assert not (output / "a.json.tmp").exists()
    assert (output / "_pending" / "a.json").exists()
    completed_output = (output / "b.json").read_bytes()
    resumed_client = MagicMock()
    resumed_client.complete.side_effect = AssertionError(
        "must reuse the saved proposal"
    )
    with patch("newspaper_reconstructor.cli.make_client", return_value=resumed_client):
        resumed = runner.invoke(app, args)

    assert resumed.exit_code == 0, resumed.output
    assert "Clustered 2/2 files" in resumed.output
    resumed_client.complete.assert_not_called()
    assert (output / "b.json").read_bytes() == completed_output
    assert [
        item["fragment_ids"]
        for item in json.loads((output / "a.json").read_text(encoding="utf-8"))
    ] == [["a-2"], ["a-1"], ["a-missing"]]
    metadata = json.loads((output / "_metadata.json").read_text(encoding="utf-8"))
    assert metadata["advertisement_splits"] == {
        "a.json": [["a-2", "a-1"]],
        "b.json": [["b-2", "b-1"]],
    }
    assert not list((output / "_pending").glob("*.json"))
