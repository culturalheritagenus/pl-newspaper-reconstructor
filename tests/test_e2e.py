"""End-to-end tests exercising the full Typer pipeline with a mocked LLM.

Mock is injected at newspaper_reconstructor.cli.make_client so everything below runs through real code.
"""

import json
import os
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from newspaper_reconstructor.cli import app

runner = CliRunner()

DEFAULT_PROMPT_MD = """# System Prompt

You are given text fragments from a newspaper.

# User Prompt Template

Fragments:

{fragments}

Return ONLY a JSON array.
"""


def _make_prompt_file(tmp_path) -> str:
    """Create a minimal prompt file in tmp_path and return its path."""
    p = tmp_path / "prompt.md"
    p.write_text(DEFAULT_PROMPT_MD, encoding="utf-8")
    return str(p)


ALTO_XML = """<?xml version='1.0' encoding='utf-8'?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout>
    <Page ID="test_page" WIDTH="1000" HEIGHT="2000">
      <PrintSpace HPOS="0" VPOS="0" WIDTH="1000" HEIGHT="2000">
        <TextBlock ID="r_1" HPOS="20" VPOS="30" WIDTH="200" HEIGHT="400" TYPE="text">
          <TextLine ID="l1" HPOS="20" VPOS="30" WIDTH="200" HEIGHT="50">
            <String ID="s1" CONTENT="Article text part 1" HPOS="20" VPOS="30" WIDTH="100" HEIGHT="50" />
          </TextLine>
        </TextBlock>
        <TextBlock ID="r_2" HPOS="300" VPOS="30" WIDTH="200" HEIGHT="400" TYPE="text">
          <TextLine ID="l2" HPOS="300" VPOS="30" WIDTH="200" HEIGHT="50">
            <String ID="s2" CONTENT="Article text part 2" HPOS="300" VPOS="30" WIDTH="100" HEIGHT="50" />
          </TextLine>
        </TextBlock>
        <TextBlock ID="r_3" HPOS="20" VPOS="500" WIDTH="200" HEIGHT="100" TYPE="text">
          <TextLine ID="l3" HPOS="20" VPOS="500" WIDTH="200" HEIGHT="50">
            <String ID="s3" CONTENT="Advertisement text" HPOS="20" VPOS="500" WIDTH="100" HEIGHT="50" />
          </TextLine>
        </TextBlock>
      </PrintSpace>
    </Page>
  </Layout>
</alto>"""

ARTICLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Articles pageId="test_page" modified="2026-01-01T00:00:00">
  <Article uuid="aaa-111" class="article">
    <Topics><Topic>news</Topic></Topics>
    <Notes></Notes>
    <Regions>
      <Region ref="r_1" seq="1"/>
      <Region ref="r_2" seq="2"/>
    </Regions>
  </Article>
  <Article uuid="bbb-222" class="advertisement">
    <Topics/>
    <Notes></Notes>
    <Regions>
      <Region ref="r_3" seq="1"/>
    </Regions>
  </Article>
</Articles>"""

MOCK_LLM_RESPONSE = json.dumps(
    [
        {"fragment_ids": ["r_1", "r_2"], "title": "News article", "class": "article"},
        {"fragment_ids": ["r_3"], "title": "Ad", "class": "advertisement"},
    ]
)


def _mock_client():
    client = MagicMock()
    client.complete.return_value = MOCK_LLM_RESPONSE
    return client


# ─── Parse ────────────────────────────────────────────────────────────


class TestE2EParse:
    def test_parse_directory(self, tmp_path):
        d = tmp_path / "alto"
        d.mkdir()
        (d / "page1.xml").write_text(ALTO_XML, encoding="utf-8")
        out_dir = tmp_path / "fragments"

        result = runner.invoke(
            app,
            [
                "parse",
                "-i",
                str(d),
                "-o",
                str(out_dir),
            ],
        )
        assert result.exit_code == 0

        files = sorted(out_dir.glob("*.json"))
        assert len(files) == 1
        assert files[0].name == "page1.json"
        data = json.loads(files[0].read_text())
        assert len(data) == 3


# ─── ETL (JSON articles) ──────────────────────────────────────────────


ARTICLE_JSON = {
    "r_1": "Article text part 1",
    "r_2": "Article text part 2",
    "r_3": "Advertisement text",
}


class TestE2EEtl:
    def test_etl_directory(self, tmp_path):
        d = tmp_path / "articles"
        d.mkdir()
        (d / "page1.json").write_text(json.dumps(ARTICLE_JSON), encoding="utf-8")
        out_dir = tmp_path / "fragments"

        result = runner.invoke(
            app,
            [
                "etl",
                "-i",
                str(d),
                "-o",
                str(out_dir),
            ],
        )
        assert result.exit_code == 0

        files = sorted(out_dir.glob("*.json"))
        assert len(files) == 1
        assert files[0].name == "page1.json"
        data = json.loads(files[0].read_text())
        assert len(data) == 3
        assert all("id" in f and "text" in f for f in data)

    def test_etl_module_format_directory(self, tmp_path):
        from conftest import make_ocr_output_dict

        d = tmp_path / "ocr"
        d.mkdir()
        (d / "page1.json").write_text(
            json.dumps(make_ocr_output_dict()), encoding="utf-8"
        )
        out_dir = tmp_path / "fragments"

        result = runner.invoke(
            app,
            ["etl", "-i", str(d), "-o", str(out_dir)],
        )
        assert result.exit_code == 0

        files = sorted(out_dir.glob("*.json"))
        assert len(files) == 1
        data = json.loads(files[0].read_text())
        assert len(data) == 1
        fragment = data[0]
        assert fragment["id"] == "r_1"
        assert fragment["text"] == "Hello world"
        assert fragment["type"] == "text"
        assert {"hpos", "vpos", "width", "height"} <= set(fragment)

    def test_etl_slim(self, tmp_path):
        from conftest import make_ocr_output_dict

        d = tmp_path / "ocr"
        d.mkdir()
        (d / "page1.json").write_text(
            json.dumps(make_ocr_output_dict()), encoding="utf-8"
        )
        out_dir = tmp_path / "fragments"

        result = runner.invoke(
            app,
            ["etl", "-i", str(d), "-o", str(out_dir), "--slim"],
        )
        assert result.exit_code == 0

        data = json.loads((out_dir / "page1.json").read_text())
        assert len(data) == 1
        assert set(data[0].keys()) == {"id", "text"}

    def test_etl_page_filter(self, tmp_path):
        d = tmp_path / "articles"
        d.mkdir()
        (d / "page1.json").write_text(json.dumps(ARTICLE_JSON), encoding="utf-8")
        (d / "page2.json").write_text(json.dumps({"r_4": "Other"}), encoding="utf-8")
        out_dir = tmp_path / "fragments"

        result = runner.invoke(
            app,
            ["etl", "-i", str(d), "-o", str(out_dir), "--page-id", "page1"],
        )
        assert result.exit_code == 0

        files = sorted(out_dir.glob("*.json"))
        assert len(files) == 1
        assert files[0].name == "page1.json"

    def test_etl_then_cluster(self, tmp_path):
        d = tmp_path / "articles"
        d.mkdir()
        (d / "page1.json").write_text(json.dumps(ARTICLE_JSON), encoding="utf-8")
        frag_dir = tmp_path / "fragments"
        out_dir = tmp_path / "reconstructions"
        prompt_file = _make_prompt_file(tmp_path)

        result = runner.invoke(app, ["etl", "-i", str(d), "-o", str(frag_dir)])
        assert result.exit_code == 0

        with patch(
            "newspaper_reconstructor.cli.make_client", return_value=_mock_client()
        ):
            result = runner.invoke(
                app,
                [
                    "cluster",
                    "-i",
                    str(frag_dir),
                    "-o",
                    str(out_dir),
                    "--model",
                    "test-model",
                    "-p",
                    prompt_file,
                ],
            )
        assert result.exit_code == 0
        files = [
            f for f in sorted(out_dir.glob("*.json")) if f.name != "_metadata.json"
        ]
        assert len(files) == 1


# ─── Cluster (mocked LLM) ─────────────────────────────────────────────


class TestE2ECluster:
    @pytest.mark.parametrize("module_format", [False, True])
    def test_cluster_splits_ads_in_both_formats(self, tmp_path, module_format):
        d = tmp_path / "fragments"
        d.mkdir()
        (d / "page1.json").write_text(
            json.dumps(
                [
                    {"id": "r_1", "text": "Hello"},
                    {"id": "r_2", "text": "World"},
                    {"id": "r_3", "text": "Ad"},
                    {"id": "r_4", "text": "Another ad"},
                    {"id": "r_missing", "text": "Unassigned"},
                ]
            ),
            encoding="utf-8",
        )
        out_dir = tmp_path / "reconstructions"
        prompt_file = _make_prompt_file(tmp_path)
        client = _mock_client()
        client.complete.return_value = json.dumps(
            [
                {
                    "fragment_ids": ["r_1", "r_2"],
                    "title": "News article",
                    "class": "article",
                },
                {
                    "fragment_ids": ["r_4", "r_3"],
                    "title": "Ad",
                    "class": "advertisement",
                },
            ]
        )

        with patch("newspaper_reconstructor.cli.make_client", return_value=client):
            result = runner.invoke(
                app,
                [
                    "cluster",
                    "-i",
                    str(d),
                    "-o",
                    str(out_dir),
                    "--model",
                    "test-model",
                    "-p",
                    prompt_file,
                    *(["--module-format"] if module_format else []),
                ],
            )
        assert result.exit_code == 0

        data = json.loads((out_dir / "page1.json").read_text())
        if module_format:
            assert set(data) == {"articles"}
            articles = data["articles"]
            assert list(articles) == [
                "article_1",
                "article_2",
                "article_3",
                "article_4",
            ]
            assert articles["article_1"]["region_ids"] == ["r_1", "r_2"]
            assert articles["article_1"]["item_class"] == "article"
            assert articles["article_1"]["title"] == "News article"
            assert articles["article_2"]["region_ids"] == ["r_4"]
            assert articles["article_3"]["region_ids"] == ["r_3"]
            for aid in ("article_2", "article_3"):
                assert articles[aid]["item_class"] == "advertisement"
                assert articles[aid]["title"] == "Ad"
            assert articles["article_4"]["region_ids"] == ["r_missing"]
            assert articles["article_4"]["item_class"] == "miscellaneous"
        else:
            assert data == [
                {
                    "fragment_ids": ["r_1", "r_2"],
                    "title": "News article",
                    "class": "article",
                },
                {
                    "fragment_ids": ["r_4"],
                    "title": "Ad",
                    "class": "advertisement",
                },
                {
                    "fragment_ids": ["r_3"],
                    "title": "Ad",
                    "class": "advertisement",
                },
                {
                    "fragment_ids": ["r_missing"],
                    "title": None,
                    "class": "miscellaneous",
                },
            ]
        metadata = json.loads((out_dir / "_metadata.json").read_text())
        assert metadata["fallback_pages"] == {
            "page1.json": {
                "reason": "unassigned_fragments",
                "attempts": 1,
                "fragment_ids": ["r_missing"],
                "fragment_count": 1,
            }
        }
        assert metadata["advertisement_splits"] == {"page1.json": [["r_4", "r_3"]]}

    def test_cluster_dir(self, tmp_path):
        d = tmp_path / "fragments"
        d.mkdir()
        data = [{"id": "r_1", "text": "hello"}]
        (d / "page1.json").write_text(json.dumps(data), encoding="utf-8")
        (d / "page2.json").write_text(json.dumps(data), encoding="utf-8")
        out_dir = tmp_path / "reconstructions"
        prompt_file = _make_prompt_file(tmp_path)

        with patch(
            "newspaper_reconstructor.cli.make_client", return_value=_mock_client()
        ):
            result = runner.invoke(
                app,
                [
                    "cluster",
                    "-i",
                    str(d),
                    "-o",
                    str(out_dir),
                    "--model",
                    "test-model",
                    "-p",
                    prompt_file,
                ],
            )
        assert result.exit_code == 0

        files = sorted(out_dir.glob("*.json"))
        assert len(files) == 3  # 2 json files + _metadata.json
        with open(out_dir / "page1.json") as f:
            data1 = json.load(f)
            assert len(data1) == 1

    def test_save_raw_dumps_unparseable_response(self, tmp_path):
        d = tmp_path / "fragments"
        d.mkdir()
        (d / "page1.json").write_text(
            json.dumps([{"id": "r_1", "text": "hello"}]), encoding="utf-8"
        )
        out_dir = tmp_path / "reconstructions"
        prompt_file = _make_prompt_file(tmp_path)

        raw = "thinking " * 20 + "TRUNCATED-TAIL"
        client = MagicMock()

        def complete(system, user, meta=None, raw_response=None):
            if meta is not None:
                meta["finish_reason"] = "length"
            return raw

        client.complete.side_effect = complete

        with patch("newspaper_reconstructor.cli.make_client", return_value=client):
            result = runner.invoke(
                app,
                [
                    "cluster",
                    "-i",
                    str(d),
                    "-o",
                    str(out_dir),
                    "--model",
                    "test-model",
                    "-p",
                    prompt_file,
                    "--save-raw",
                ],
            )
        assert result.exit_code == 0

        raw_file = out_dir / "page1.raw.json"
        assert raw_file.read_text(encoding="utf-8") == raw
        assert "finish_reason=length" in result.output
        assert json.loads((out_dir / "page1.json").read_text()) == [
            {"fragment_ids": ["r_1"], "title": None, "class": "miscellaneous"}
        ]
        assert json.loads((out_dir / "_metadata.json").read_text())[
            "fallback_pages"
        ] == {
            "page1.json": {
                "reason": "invalid_response",
                "attempts": 3,
                "fragment_ids": ["r_1"],
                "fragment_count": 1,
            }
        }

    @pytest.mark.parametrize("module_format", [False, True])
    def test_unassigned_fragments_preserved_in_both_formats(
        self, tmp_path, module_format
    ):
        input_dir = tmp_path / "fragments"
        input_dir.mkdir()
        (input_dir / "page1.json").write_text(
            json.dumps(
                [
                    {"id": "r_1", "text": "Unassigned"},
                    {"id": "r_2", "text": "News"},
                    {"id": "r_3", "text": "Continuation"},
                ]
            ),
            encoding="utf-8",
        )
        output_dir = tmp_path / "out"
        client = MagicMock()
        article = {
            "fragment_ids": ["r_2", "r_3"],
            "title": "Kept",
            "class": "article",
        }
        client.complete.return_value = json.dumps([article])
        args = [
            "cluster",
            "-i",
            str(input_dir),
            "-o",
            str(output_dir),
            "--model",
            "test-model",
            "-p",
            _make_prompt_file(tmp_path),
        ]
        if module_format:
            args.append("--module-format")
        with patch("newspaper_reconstructor.cli.make_client", return_value=client):
            result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
        output = json.loads((output_dir / "page1.json").read_text())
        if module_format:
            assert output["articles"]["article_1"]["region_ids"] == ["r_2", "r_3"]
            assert output["articles"]["article_1"]["title"] == "Kept"
            assert output["articles"]["article_1"]["item_class"] == "article"
            assert output["articles"]["article_2"] == {
                "region_ids": ["r_1"],
                "title": None,
                "title_ms": None,
                "title_en": None,
                "item_class": "miscellaneous",
            }
        else:
            assert output == [
                article,
                {"fragment_ids": ["r_1"], "title": None, "class": "miscellaneous"},
            ]
        metadata = json.loads((output_dir / "_metadata.json").read_text())
        assert metadata["fallback_pages"] == {
            "page1.json": {
                "reason": "unassigned_fragments",
                "attempts": 1,
                "fragment_ids": ["r_1"],
                "fragment_count": 1,
            }
        }
        assert "1 pages with miscellaneous fallbacks" in result.output

    def test_parallel_metadata_survives_resume_and_clears_on_recovery(self, tmp_path):
        from openai import APIError

        input_dir = tmp_path / "fragments"
        input_dir.mkdir()
        for name, ids in (
            ("failed", ["r_fail", "r_missing"]),
            ("ok", ["r_ok", "r_ok2", "r_ok3", "r_ok4"]),
        ):
            (input_dir / f"{name}.json").write_text(
                json.dumps([{"id": fid, "text": fid} for fid in ids]),
                encoding="utf-8",
            )
        output_dir = tmp_path / "out"
        client = MagicMock()
        advertisements = [
            {
                "fragment_ids": ["r_ok2", "r_ok"],
                "title": "Ad one",
                "class": "advertisement",
            },
            {
                "fragment_ids": ["r_ok4", "r_ok3"],
                "title": "Ad two",
                "class": "advertisement",
            },
        ]

        def complete(system, user, meta=None, raw_response=None):
            if '"r_fail"' in user:
                raise APIError("upstream unavailable", request=None, body=None)
            return json.dumps(advertisements)

        client.complete.side_effect = complete
        args = [
            "cluster",
            "-i",
            str(input_dir),
            "-o",
            str(output_dir),
            "--model",
            "test-model",
            "-p",
            _make_prompt_file(tmp_path),
            "--max-workers",
            "2",
        ]
        with (
            patch("newspaper_reconstructor.cli.make_client", return_value=client),
            patch("newspaper_reconstructor.reconstruct.time.sleep"),
        ):
            result = runner.invoke(app, args)
            assert result.exit_code == 0, result.output
            ad_items = json.loads((output_dir / "ok.json").read_text())
            assert [item["fragment_ids"] for item in ad_items] == [
                ["r_ok2"],
                ["r_ok"],
                ["r_ok4"],
                ["r_ok3"],
            ]
            assert all(item["class"] == "advertisement" for item in ad_items)
            assert json.loads((output_dir / "failed.json").read_text()) == [
                {"fragment_ids": ["r_fail"], "title": None, "class": "miscellaneous"},
                {
                    "fragment_ids": ["r_missing"],
                    "title": None,
                    "class": "miscellaneous",
                },
            ]
            expected_fallbacks = {
                "failed.json": {
                    "reason": "api_error",
                    "attempts": 3,
                    "fragment_ids": ["r_fail", "r_missing"],
                    "fragment_count": 2,
                }
            }
            expected_splits = {"ok.json": [["r_ok2", "r_ok"], ["r_ok4", "r_ok3"]]}
            assert (
                json.loads((output_dir / "_metadata.json").read_text())[
                    "fallback_pages"
                ]
                == expected_fallbacks
            )
            assert (
                json.loads((output_dir / "_metadata.json").read_text())[
                    "advertisement_splits"
                ]
                == expected_splits
            )
            assert "1 pages with miscellaneous fallbacks" in result.output

            resumed = runner.invoke(app, args)
            assert resumed.exit_code == 0, resumed.output
            assert client.complete.call_count == 4
            assert (
                json.loads((output_dir / "_metadata.json").read_text())[
                    "fallback_pages"
                ]
                == expected_fallbacks
            )
            assert (
                json.loads((output_dir / "_metadata.json").read_text())[
                    "advertisement_splits"
                ]
                == expected_splits
            )

            (output_dir / "failed.json").unlink()
            client.complete.side_effect = None
            recovered_article = {
                "fragment_ids": ["r_fail", "r_missing"],
                "title": "Recovered",
                "class": "article",
            }
            client.complete.return_value = json.dumps([recovered_article])
            recovered = runner.invoke(app, args)
            assert recovered.exit_code == 0, recovered.output
            assert json.loads((output_dir / "failed.json").read_text()) == [
                recovered_article
            ]
            assert (
                json.loads((output_dir / "_metadata.json").read_text())[
                    "fallback_pages"
                ]
                == {}
            )
            assert (
                json.loads((output_dir / "_metadata.json").read_text())[
                    "advertisement_splits"
                ]
                == expected_splits
            )

            (output_dir / "ok.json").unlink()
            recovered_ads = {
                "fragment_ids": ["r_ok", "r_ok2", "r_ok3", "r_ok4"],
                "title": "No longer classified as ads",
                "class": "article",
            }
            client.complete.return_value = json.dumps([recovered_ads])
            reprocessed = runner.invoke(app, args)
            assert reprocessed.exit_code == 0, reprocessed.output
            assert json.loads((output_dir / "ok.json").read_text()) == [recovered_ads]
            assert (
                json.loads((output_dir / "_metadata.json").read_text())[
                    "advertisement_splits"
                ]
                == {}
            )

    def test_cluster_parallel(self, tmp_path):
        d = tmp_path / "fragments"
        d.mkdir()
        data = [{"id": "r_1", "text": "hello"}]
        for i in range(4):
            (d / f"page{i}.json").write_text(json.dumps(data), encoding="utf-8")
        out_dir = tmp_path / "reconstructions"
        prompt_file = _make_prompt_file(tmp_path)

        with patch(
            "newspaper_reconstructor.cli.make_client", return_value=_mock_client()
        ):
            result = runner.invoke(
                app,
                [
                    "cluster",
                    "-i",
                    str(d),
                    "-o",
                    str(out_dir),
                    "--model",
                    "test-model",
                    "-p",
                    prompt_file,
                    "--max-workers",
                    "4",
                ],
            )
        assert result.exit_code == 0

        output_files = [
            f for f in sorted(out_dir.glob("*.json")) if f.name != "_metadata.json"
        ]
        assert len(output_files) == 4
        for f in output_files:
            assert len(json.loads(f.read_text())) == 1

    def test_classify_parallel(self, tmp_path):
        d = tmp_path / "fragments"
        d.mkdir()
        data = [{"id": "r_1", "text": "hello"}]
        for i in range(4):
            (d / f"page{i}.json").write_text(json.dumps(data), encoding="utf-8")
        out_dir = tmp_path / "classified"
        prompt_file = _make_prompt_file(tmp_path)

        mock_classify_response = json.dumps({"r_1": "article"})
        mock_client = MagicMock()
        mock_client.complete.return_value = mock_classify_response

        with patch("newspaper_reconstructor.cli.make_client", return_value=mock_client):
            result = runner.invoke(
                app,
                [
                    "classify",
                    "-i",
                    str(d),
                    "-o",
                    str(out_dir),
                    "--model",
                    "test-model",
                    "-p",
                    prompt_file,
                    "--max-workers",
                    "4",
                ],
            )
        assert result.exit_code == 0

        output_files = [
            f for f in sorted(out_dir.glob("*.json")) if f.name != "_metadata.json"
        ]
        assert len(output_files) == 4
        for f in output_files:
            frags = json.loads(f.read_text())
            assert frags[0]["predicted_class"] == "article"

    def test_classify_unknown_provider_clean_error(self, tmp_path):
        d = tmp_path / "fragments"
        d.mkdir()
        (d / "page1.json").write_text(
            json.dumps([{"id": "r_1", "text": "hello"}]), encoding="utf-8"
        )
        prompt_file = _make_prompt_file(tmp_path)

        result = runner.invoke(
            app,
            [
                "classify",
                "-i",
                str(d),
                "-o",
                str(tmp_path / "classified"),
                "--model",
                "test-model",
                "-p",
                prompt_file,
                "--provider",
                "no-such-provider",
            ],
        )
        assert result.exit_code == 1
        assert "Unknown provider" in result.output
        assert not isinstance(result.exception, ValueError)


class TestE2EClusterUnknownProvider:
    def test_cluster_unknown_provider_clean_error(self, tmp_path):
        d = tmp_path / "fragments"
        d.mkdir()
        (d / "page1.json").write_text(
            json.dumps([{"id": "r_1", "text": "hello"}]), encoding="utf-8"
        )
        prompt_file = _make_prompt_file(tmp_path)

        result = runner.invoke(
            app,
            [
                "cluster",
                "-i",
                str(d),
                "-o",
                str(tmp_path / "reconstructions"),
                "--model",
                "test-model",
                "-p",
                prompt_file,
                "--provider",
                "no-such-provider",
            ],
        )
        assert result.exit_code == 1
        assert "Unknown provider" in result.output
        assert not isinstance(result.exception, ValueError)


# ─── Evaluate single page ────────────────────────────────────────────────────


class TestE2EEvaluate:
    def test_evaluate_perfect_match(self, tmp_path):
        recon_dir = tmp_path / "reconstructions"
        recon_dir.mkdir()
        article_dir = tmp_path / "article_xml"
        article_dir.mkdir()

        recon_data = json.loads(MOCK_LLM_RESPONSE)
        (recon_dir / "test_page.json").write_text(
            json.dumps(recon_data), encoding="utf-8"
        )
        (article_dir / "test_page.xml").write_text(ARTICLE_XML, encoding="utf-8")

        eval_dir = str(tmp_path / "evaluations")

        result = runner.invoke(
            app,
            [
                "evaluate",
                "-i",
                str(recon_dir),
                "-g",
                str(article_dir),
                "--eval-dir",
                eval_dir,
                "--task",
                "reconstruction",
            ],
        )
        assert result.exit_code == 0

        eval_files = [f for f in os.listdir(eval_dir) if f.endswith(".json")]
        assert len(eval_files) == 1
        with open(os.path.join(eval_dir, eval_files[0])) as f:
            log = json.load(f)
            assert log["pages"][0]["page_id"] == "test_page"
            assert log["aggregate"]["mean_clustering_f1"] == 1.0

    def test_evaluate_accepts_module_output_format(self, tmp_path):
        outputs_dir = tmp_path / "module_outputs"
        outputs_dir.mkdir()
        article_dir = tmp_path / "article_xml"
        article_dir.mkdir()

        module_output = {
            "articles": {
                "article_1": {
                    "region_ids": ["r_1", "r_2"],
                    "title": "News article",
                    "title_en": None,
                    "item_class": "article",
                },
                "article_2": {
                    "region_ids": ["r_3"],
                    "title": "Ad",
                    "title_en": None,
                    "item_class": "advertisement",
                },
            }
        }
        (outputs_dir / "test_page.json").write_text(
            json.dumps(module_output), encoding="utf-8"
        )
        (article_dir / "test_page.xml").write_text(ARTICLE_XML, encoding="utf-8")

        eval_dir = str(tmp_path / "evaluations")

        result = runner.invoke(
            app,
            [
                "evaluate",
                "-i",
                str(outputs_dir),
                "-g",
                str(article_dir),
                "--eval-dir",
                eval_dir,
                "--task",
                "reconstruction",
            ],
        )
        assert result.exit_code == 0, result.output

        eval_files = [f for f in os.listdir(eval_dir) if f.endswith(".json")]
        assert len(eval_files) == 1
        with open(os.path.join(eval_dir, eval_files[0])) as f:
            log = json.load(f)
            assert log["aggregate"]["mean_clustering_f1"] == 1.0
            assert log["pages"][0]["predicted_items"] == json.loads(MOCK_LLM_RESPONSE)


# ─── Plan ────────────────────────────────────────────────────────────────────


class TestE2EPlan:
    def test_plan_reports_stats(self, tmp_path):
        d = tmp_path / "fragments"
        d.mkdir()
        (d / "page1.json").write_text(
            json.dumps(
                [
                    {"id": "r_1", "text": "hello world"},
                    {"id": "r_2", "text": "foo"},
                ]
            ),
            encoding="utf-8",
        )

        result = runner.invoke(app, ["plan", "-i", str(d)])
        assert result.exit_code == 0
        assert "Analyzed 1 pages" in result.output
        assert "Average fragments per page: 2.0" in result.output

    def test_plan_skips_invalid_json(self, tmp_path):
        d = tmp_path / "fragments"
        d.mkdir()
        (d / "good.json").write_text(
            json.dumps([{"id": "r_1", "text": "hello"}]), encoding="utf-8"
        )
        (d / "bad.json").write_text("{not json", encoding="utf-8")

        result = runner.invoke(app, ["plan", "-i", str(d)])
        assert result.exit_code == 0
        assert "Analyzed 1 pages" in result.output
        assert "Warning: Failed to process bad.json" in result.output

    def test_plan_missing_folder(self, tmp_path):
        result = runner.invoke(app, ["plan", "-i", str(tmp_path / "nope")])
        assert result.exit_code == 1
        assert "does not exist or is not a directory" in result.output

    def test_plan_empty_folder(self, tmp_path):
        d = tmp_path / "fragments"
        d.mkdir()
        result = runner.invoke(app, ["plan", "-i", str(d)])
        assert result.exit_code == 1


# ─── Suggest (mocked LLM judge) ──────────────────────────────────────────────


class TestE2ESuggest:
    def _write_eval_log(self, tmp_path):
        """Create an eval log plus the fragments dir it points at."""
        eval_dir = tmp_path / "reports" / "evaluations"
        eval_dir.mkdir(parents=True, exist_ok=True)
        fragments_dir = tmp_path / "data" / "1_interim" / "ds" / "fragments"
        fragments_dir.mkdir(parents=True, exist_ok=True)
        (fragments_dir / "page1.json").write_text(
            json.dumps([{"id": "r_1", "text": "hello"}]), encoding="utf-8"
        )

        log = {
            "config": {
                "input_folder": "data/1_interim/ds/reconstructions/exp1",
                "system_prompt": "sys prompt",
                "user_prompt_template": "user prompt {fragments}",
            },
            "pages": [
                {
                    "page_id": "page1",
                    "metrics": {"clustering_f1": 0.5},
                    "predicted_items": [{"fragment_ids": ["r_1"], "class": "article"}],
                    "ground_truth_items": [
                        {
                            "fragment_ids": ["r_1"],
                            "class": "article",
                            "uuid": "u1",
                        }
                    ],
                }
            ],
        }
        (eval_dir / "exp1.json").write_text(json.dumps(log), encoding="utf-8")

    def test_suggest_writes_prompt_and_suggestions(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        self._write_eval_log(tmp_path)

        mock_client = MagicMock()
        mock_client.complete.return_value = "## Suggestions\nUse better prompts."

        with patch("newspaper_reconstructor.cli.make_client", return_value=mock_client):
            result = runner.invoke(
                app,
                ["suggest", "--experiment-id", "exp1", "--model", "test-model"],
            )

        assert result.exit_code == 0
        out_dir = tmp_path / "reports" / "suggestions"
        suggestions = (out_dir / "exp1_suggestions.md").read_text()
        assert "## Suggestions" in suggestions
        assert "Use better prompts." in suggestions

        judge_prompt = (out_dir / "exp1_prompt.md").read_text()
        assert "sys prompt" in judge_prompt
        assert "hello" in judge_prompt  # fragment text included

    def test_suggest_missing_log(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "reports" / "evaluations").mkdir(parents=True)

        result = runner.invoke(
            app,
            ["suggest", "--experiment-id", "missing", "--model", "test-model"],
        )
        assert result.exit_code == 1
        assert "Evaluation log not found" in result.output

    def test_suggest_unknown_provider_clean_error(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(
            app,
            [
                "suggest",
                "--experiment-id",
                "exp1",
                "--model",
                "test-model",
                "--provider",
                "no-such-provider",
            ],
        )
        assert result.exit_code == 1
        assert "Unknown provider" in result.output
        assert not isinstance(result.exception, ValueError)


# ─── Real data smoke tests ───────────────────────────────────────────────────

REAL_DATA = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data/0_external",
)


@pytest.mark.skipif(
    not os.path.isdir(os.path.join(REAL_DATA, "alto")),
    reason="data/0_external/alto not available",
)
class TestE2ERealData:
    def test_parse_real_alto(self, tmp_path):
        alto = os.path.join(REAL_DATA, "alto")
        out_dir = tmp_path / "fragments"

        result = runner.invoke(
            app,
            ["parse", "-i", alto, "-o", str(out_dir), "--page-id", "UM-1956-01-09-6"],
        )
        assert result.exit_code == 0
        assert (out_dir / "UM-1956-01-09-6.json").exists()


NEW_DATASET = os.path.join(REAL_DATA, "ds-articlereconstruction-20260821")


@pytest.mark.skipif(
    not os.path.isdir(os.path.join(NEW_DATASET, "articles")),
    reason="ds-articlereconstruction-20260821 dataset not available",
)
class TestE2ERealDataNewFormat:
    def test_etl_real_json(self, tmp_path):
        articles = os.path.join(NEW_DATASET, "articles")
        out_dir = tmp_path / "fragments"

        result = runner.invoke(
            app,
            ["etl", "-i", articles, "-o", str(out_dir), "--page-id", "UM-1956-01-09-6"],
        )
        assert result.exit_code == 0
        assert (out_dir / "UM-1956-01-09-6.json").exists()

        data = json.loads((out_dir / "UM-1956-01-09-6.json").read_text())
        assert len(data) > 0
        assert all("id" in f and "text" in f for f in data)


class TestBackendOption:
    def test_classify_forwards_backend(self, tmp_path):
        d = tmp_path / "fragments"
        d.mkdir()
        prompt_file = _make_prompt_file(tmp_path)

        with patch("newspaper_reconstructor.cli.make_client") as mock_make:
            result = runner.invoke(
                app,
                [
                    "classify",
                    "-i",
                    str(d),
                    "-o",
                    str(tmp_path / "out"),
                    "--model",
                    "test-model",
                    "-p",
                    prompt_file,
                    "--backend",
                    "local",
                ],
            )

        assert result.exit_code == 0
        mock_make.assert_called_once()
        assert mock_make.call_args.kwargs["backend"] == "local"

    def test_cluster_forwards_backend(self, tmp_path):
        d = tmp_path / "fragments"
        d.mkdir()
        prompt_file = _make_prompt_file(tmp_path)

        with patch("newspaper_reconstructor.cli.make_client") as mock_make:
            result = runner.invoke(
                app,
                [
                    "cluster",
                    "-i",
                    str(d),
                    "-o",
                    str(tmp_path / "out"),
                    "--model",
                    "test-model",
                    "-p",
                    prompt_file,
                    "--backend",
                    "local",
                ],
            )

        assert result.exit_code == 0
        mock_make.assert_called_once()
        assert mock_make.call_args.kwargs["backend"] == "local"

    def test_suggest_forwards_backend(self):
        with patch("newspaper_reconstructor.cli.make_client") as mock_make:
            result = runner.invoke(
                app,
                [
                    "suggest",
                    "--experiment-id",
                    "no-such-run",
                    "--model",
                    "test-model",
                    "--backend",
                    "local",
                ],
            )

        mock_make.assert_called_once()
        assert mock_make.call_args.kwargs["backend"] == "local"
        assert result.exit_code == 1


class TestE2ELocalModel:
    def test_cluster_with_local_model(self, tmp_path):
        pytest.importorskip("transformers")
        model = os.environ.get("LLM_LOCAL_E2E_MODEL")
        if not model:
            pytest.skip("LLM_LOCAL_E2E_MODEL not set")

        d = tmp_path / "fragments"
        d.mkdir()
        (d / "page1.json").write_text(
            json.dumps([{"id": "r_1", "text": "hello"}]), encoding="utf-8"
        )
        prompt = tmp_path / "p.md"
        prompt.write_text(
            "# System Prompt\n\n"
            "You output only JSON arrays.\n\n"
            "# User Prompt Template\n\n"
            "Fragments:\n\n{fragments}\n\n"
            'Return ONLY a JSON array like [{{"fragment_ids": ["r_1"]}}].\n',
            encoding="utf-8",
        )
        out_dir = tmp_path / "out"

        result = runner.invoke(
            app,
            [
                "cluster",
                "-i",
                str(d),
                "-o",
                str(out_dir),
                "--model",
                model,
                "-p",
                str(prompt),
                "--backend",
                "local",
                "--max-tokens",
                "256",
            ],
        )

        assert result.exit_code == 0
        data = json.loads((out_dir / "page1.json").read_text())
        assert isinstance(data, list)
