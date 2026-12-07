"""Tests for reconstruct.py — ALTO parsing, LLM client, article reconstruction."""

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from newspaper_reconstructor.llm import LLMError, make_client
from newspaper_reconstructor.reconstruct import (
    _save_raw_response,
    alto_to_json,
    reconstruct_articles,
)

TEST_SYSTEM_PROMPT = "You are an expert at reconstructing articles from text fragments."
TEST_USER_PROMPT_TEMPLATE = "Fragments:\n\n{fragments}\n\nReturn ONLY a JSON array."

# ─── alto_to_json ───────────────────────────────────────────────────────────

ALTO_SAMPLE = """<?xml version='1.0' encoding='utf-8'?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout>
    <Page ID="test_page" WIDTH="1000" HEIGHT="2000">
      <PrintSpace HPOS="0" VPOS="0" WIDTH="1000" HEIGHT="2000">
        <Illustration ID="r_ill1" HPOS="10" VPOS="10" WIDTH="100" HEIGHT="100" TYPE="image" />
        <TextBlock ID="r_text1" HPOS="20" VPOS="30" WIDTH="200" HEIGHT="400" TYPE="text">
          <TextLine ID="line1_0" HPOS="20" VPOS="30" WIDTH="200" HEIGHT="50">
            <String ID="s1" CONTENT="Hello" HPOS="20" VPOS="30" WIDTH="100" HEIGHT="50" />
          </TextLine>
          <TextLine ID="line1_1" HPOS="20" VPOS="80" WIDTH="200" HEIGHT="50">
            <String ID="s2" CONTENT="World" HPOS="20" VPOS="80" WIDTH="100" HEIGHT="50" />
          </TextLine>
        </TextBlock>
        <TextBlock ID="r_text2" HPOS="300" VPOS="30" WIDTH="200" HEIGHT="100" TYPE="text">
          <TextLine ID="line2_0" HPOS="300" VPOS="30" WIDTH="200" HEIGHT="100">
            <String ID="s3" CONTENT="Solo" HPOS="300" VPOS="30" WIDTH="100" HEIGHT="100" />
          </TextLine>
        </TextBlock>
        <TextBlock ID="r_empty" HPOS="500" VPOS="30" WIDTH="200" HEIGHT="100" TYPE="text">
          <TextLine ID="line3_0" HPOS="500" VPOS="30" WIDTH="200" HEIGHT="100">
            <String ID="s4" CONTENT="" HPOS="500" VPOS="30" WIDTH="100" HEIGHT="100" />
          </TextLine>
        </TextBlock>
      </PrintSpace>
    </Page>
  </Layout>
</alto>"""


class TestAltoJson:
    def test_parses_text_blocks(self, tmp_path):
        p = tmp_path / "test.xml"
        p.write_text(ALTO_SAMPLE, encoding="utf-8")
        result = alto_to_json(str(p))
        assert len(result) == 2  # ill skipped, empty filtered

    def test_extracts_id_and_text(self, tmp_path):
        p = tmp_path / "test.xml"
        p.write_text(ALTO_SAMPLE, encoding="utf-8")
        result = alto_to_json(str(p))
        first = next(r for r in result if r["id"] == "r_text1")
        assert first["text"] == "Hello World"

    def test_extracts_bounding_box(self, tmp_path):
        p = tmp_path / "test.xml"
        p.write_text(ALTO_SAMPLE, encoding="utf-8")
        result = alto_to_json(str(p))
        first = next(r for r in result if r["id"] == "r_text1")
        assert first["hpos"] == 20
        assert first["vpos"] == 30
        assert first["width"] == 200
        assert first["height"] == 400

    def test_extracts_type(self, tmp_path):
        p = tmp_path / "test.xml"
        p.write_text(ALTO_SAMPLE, encoding="utf-8")
        result = alto_to_json(str(p))
        first = next(r for r in result if r["id"] == "r_text1")
        assert first["type"] == "text"

    def test_skips_illustration(self, tmp_path):
        p = tmp_path / "test.xml"
        p.write_text(ALTO_SAMPLE, encoding="utf-8")
        result = alto_to_json(str(p))
        assert all(r["id"] != "r_ill1" for r in result)

    def test_filters_empty_text(self, tmp_path):
        p = tmp_path / "test.xml"
        p.write_text(ALTO_SAMPLE, encoding="utf-8")
        result = alto_to_json(str(p))
        assert all(r["id"] != "r_empty" for r in result)

    def test_handles_missing_type(self, tmp_path):
        alto_no_type = """<?xml version='1.0' encoding='utf-8'?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout><Page ID="p" WIDTH="100" HEIGHT="100">
    <PrintSpace HPOS="0" VPOS="0" WIDTH="100" HEIGHT="100">
      <TextBlock ID="r_no_type" HPOS="0" VPOS="0" WIDTH="50" HEIGHT="50">
        <TextLine ID="l1" HPOS="0" VPOS="0" WIDTH="50" HEIGHT="50">
          <String ID="s1" CONTENT="Text" HPOS="0" VPOS="0" WIDTH="50" HEIGHT="50" />
        </TextLine>
      </TextBlock>
    </PrintSpace>
  </Page></Layout>
</alto>"""
        p = tmp_path / "test.xml"
        p.write_text(alto_no_type, encoding="utf-8")
        result = alto_to_json(str(p))
        assert len(result) == 1
        assert result[0]["id"] == "r_no_type"
        assert result[0]["type"] is None


# ─── make_client ─────────────────────────────────────────────────────────────


class TestMakeClient:
    def test_returns_client_with_env_vars(self):
        with patch.dict(
            os.environ, {"LLM_API_KEY": "test-key", "LLM_MODEL": "test-model"}
        ):
            client = make_client()
            assert client is not None
            assert client.model == "test-model"

    def test_raises_without_model(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            pytest.raises(ValueError, match="Model not set"),
        ):
            make_client()

    def test_api_key_defaults_to_none(self):
        with patch.dict(os.environ, {"LLM_MODEL": "test-model"}, clear=True):
            client = make_client()
            assert client is not None
            assert client.model == "test-model"

    def test_accepts_explicit_args(self):
        client = make_client(
            api_key="explicit", model="my-model", base_url="http://localhost:8080"
        )
        assert client is not None
        assert client.model == "my-model"
        assert client.base_url == "http://localhost:8080"


# ─── reconstruct_articles ─────────────────────────────────────────────────────

VALID_RESPONSE = json.dumps(
    [
        {"fragment_ids": ["r_text1"], "title": "Greeting", "class": "article"},
        {"fragment_ids": ["r_text2"], "title": "Solo ad", "class": "advertisement"},
    ]
)

FENCED_RESPONSE = """Here are the results:
```json
[{"fragment_ids": ["r_text1"], "title": "Greeting", "class": "article"}]
```
Hope this helps!"""

INVALID_RESPONSE = "I cannot help with that."


class TestReconstructArticles:
    def test_parses_valid_json(self):
        client = MagicMock()
        client.complete.return_value = VALID_RESPONSE
        fragments = [
            {"id": "r_text1", "text": "Hello World"},
            {"id": "r_text2", "text": "Solo"},
        ]
        result = reconstruct_articles(
            fragments, client, TEST_SYSTEM_PROMPT, TEST_USER_PROMPT_TEMPLATE
        )
        assert len(result) == 2
        assert result[0]["fragment_ids"] == ["r_text1"]
        assert result[1]["class"] == "advertisement"

    def test_retries_llm_errors_then_preserves_fragments(self):
        client = MagicMock()
        client.complete.side_effect = LLMError("mps out of memory")
        fragments = [
            {"id": "r_text1", "text": "Hello World"},
            {"id": "r_text2", "text": "Solo"},
        ]
        metadata = {}
        with patch("newspaper_reconstructor.reconstruct.time.sleep"):
            result = reconstruct_articles(
                fragments,
                client,
                TEST_SYSTEM_PROMPT,
                TEST_USER_PROMPT_TEMPLATE,
                max_retries=3,
                metadata=metadata,
            )
        assert result == [
            {"fragment_ids": ["r_text1"], "title": None, "class": "miscellaneous"},
            {"fragment_ids": ["r_text2"], "title": None, "class": "miscellaneous"},
        ]
        assert metadata == {
            "reason": "llm_error",
            "attempts": 3,
            "fragment_ids": ["r_text1", "r_text2"],
            "fragment_count": 2,
        }
        assert client.complete.call_count == 3

    def test_parses_json_with_think_block(self):
        client = MagicMock()
        client.complete.return_value = """<think>
        Hmm, this is an article.
        [
          {"fake": "data"}
        ]
        </think>
        [{"fragment_ids": ["r_text1"], "title": "Greeting", "class": "article"}]"""
        fragments = [{"id": "r_text1", "text": "Hello World"}]
        result = reconstruct_articles(
            fragments, client, TEST_SYSTEM_PROMPT, TEST_USER_PROMPT_TEMPLATE
        )
        assert len(result) == 1
        assert result[0]["title"] == "Greeting"

    def test_parses_fenced_json(self):
        client = MagicMock()
        client.complete.return_value = FENCED_RESPONSE
        fragments = [{"id": "r_text1", "text": "Hello World"}]
        result = reconstruct_articles(
            fragments, client, TEST_SYSTEM_PROMPT, TEST_USER_PROMPT_TEMPLATE
        )
        assert len(result) == 1
        assert result[0]["title"] == "Greeting"

    def test_preserves_fragments_on_invalid_json(self):
        client = MagicMock()
        client.complete.return_value = INVALID_RESPONSE
        fragments = [{"id": "r_text1", "text": "Hello"}]
        metadata = {}
        result = reconstruct_articles(
            fragments,
            client,
            TEST_SYSTEM_PROMPT,
            TEST_USER_PROMPT_TEMPLATE,
            metadata=metadata,
        )
        assert result == [
            {"fragment_ids": ["r_text1"], "title": None, "class": "miscellaneous"}
        ]
        assert metadata == {
            "reason": "invalid_response",
            "attempts": 3,
            "fragment_ids": ["r_text1"],
            "fragment_count": 1,
        }

    def test_all_fragment_ids_from_input(self):
        client = MagicMock()
        client.complete.return_value = VALID_RESPONSE
        fragments = [
            {"id": "r_text1", "text": "Hello World"},
            {"id": "r_text2", "text": "Solo"},
        ]
        result = reconstruct_articles(
            fragments, client, TEST_SYSTEM_PROMPT, TEST_USER_PROMPT_TEMPLATE
        )
        all_ids = set()
        for item in result:
            all_ids.update(item["fragment_ids"])
        assert all_ids == {"r_text1", "r_text2"}

    @pytest.mark.parametrize(
        ("item_class", "expected_ids"),
        [
            ("advertisement", [["r_2"], ["r_1"]]),
            ("article", [["r_2", "r_1"]]),
            ("obituary", [["r_2", "r_1"]]),
            ("miscellaneous", [["r_2", "r_1"]]),
            (None, [["r_2", "r_1"]]),
        ],
    )
    def test_splits_only_multiregion_advertisements(self, item_class, expected_ids):
        client = MagicMock()
        grouped = {
            "fragment_ids": ["r_2", "unknown", "r_1"],
            "title": "Grouped",
            "title_ms": "Keterangan",
            "title_en": "Description",
            "class": item_class,
        }
        single = {
            "fragment_ids": ["r_3"],
            "title": "Single",
            "class": "advertisement",
        }
        client.complete.return_value = json.dumps([grouped, single])
        fragments = [
            {"id": "r_1", "text": "a"},
            {"id": "r_2", "text": "b"},
            {"id": "r_3", "text": "c"},
            {"id": "r_4", "text": "Unassigned"},
        ]
        metadata = {}
        result = reconstruct_articles(
            fragments,
            client,
            TEST_SYSTEM_PROMPT,
            TEST_USER_PROMPT_TEMPLATE,
            metadata=metadata,
        )
        assert result == [
            *(dict(grouped, fragment_ids=ids) for ids in expected_ids),
            single,
            {"fragment_ids": ["r_4"], "title": None, "class": "miscellaneous"},
        ]
        expected_metadata = {
            "reason": "unassigned_fragments",
            "attempts": 1,
            "fragment_ids": ["r_4"],
            "fragment_count": 1,
        }
        if item_class == "advertisement":
            expected_metadata["advertisement_splits"] = [["r_2", "r_1"]]
        assert metadata == expected_metadata

    def test_retries_on_first_failure(self):
        client = MagicMock()
        client.complete.side_effect = ["not json", VALID_RESPONSE]
        fragments = [
            {"id": "r_text1", "text": "Hello World"},
            {"id": "r_text2", "text": "Ad text"},
        ]
        result = reconstruct_articles(
            fragments, client, TEST_SYSTEM_PROMPT, TEST_USER_PROMPT_TEMPLATE
        )
        assert len(result) == 2
        assert client.complete.call_count == 2

    def test_custom_prompts_passed_to_client(self):
        client = MagicMock()
        client.complete.return_value = VALID_RESPONSE
        fragments = [{"id": "r_text1", "text": "Hello World"}]
        reconstruct_articles(
            fragments,
            client,
            system_prompt="custom sys",
            user_prompt_template="custom user: {fragments}",
        )
        call_args = client.complete.call_args
        assert call_args[0][0] == "custom sys"
        assert call_args[0][1].startswith("custom user:")

    def test_fragments_sent_as_json(self):
        client = MagicMock()
        client.complete.return_value = VALID_RESPONSE
        fragments = [
            {
                "id": "r_1",
                "text": "hello",
                "hpos": 20,
                "vpos": 30,
                "width": 200,
                "height": 50,
            },
        ]
        reconstruct_articles(
            fragments, client, TEST_SYSTEM_PROMPT, TEST_USER_PROMPT_TEMPLATE
        )
        user_prompt = client.complete.call_args[0][1]
        assert '"id": "r_1"' in user_prompt
        assert '"hpos": 20' in user_prompt
        assert '"vpos": 30' in user_prompt
        assert '"text": "hello"' in user_prompt

    def test_retries_on_api_error(self):
        from openai import APIError

        client = MagicMock()
        client.complete.side_effect = [
            APIError(message="500", request=None, body=None),
            VALID_RESPONSE,
        ]
        fragments = [
            {"id": "r_text1", "text": "Hello World"},
            {"id": "r_text2", "text": "Ad text"},
        ]
        with patch("newspaper_reconstructor.reconstruct.time.sleep"):
            result = reconstruct_articles(
                fragments,
                client,
                TEST_SYSTEM_PROMPT,
                TEST_USER_PROMPT_TEMPLATE,
                max_retries=3,
            )
        assert len(result) == 2
        assert client.complete.call_count == 2

    def test_preserves_fragments_after_all_api_retries_fail(self):
        from openai import APIError

        client = MagicMock()
        client.complete.side_effect = APIError(message="500", request=None, body=None)
        fragments = [{"id": "r_text1", "text": "Hello World"}]
        metadata = {}
        with patch("newspaper_reconstructor.reconstruct.time.sleep"):
            result = reconstruct_articles(
                fragments,
                client,
                TEST_SYSTEM_PROMPT,
                TEST_USER_PROMPT_TEMPLATE,
                max_retries=2,
                metadata=metadata,
            )
        assert result == [
            {"fragment_ids": ["r_text1"], "title": None, "class": "miscellaneous"}
        ]
        assert metadata["reason"] == "api_error"
        assert metadata["attempts"] == 2
        assert client.complete.call_count == 2

    def test_retries_on_timeout_error(self):
        from openai import APITimeoutError

        client = MagicMock()
        mock_req = MagicMock()
        client.complete.side_effect = APITimeoutError(request=mock_req)
        fragments = [
            {"id": "r_text1", "text": "Hello World"},
            {"id": "r_text2", "text": "Ad text"},
        ]
        metadata = {}
        with patch("newspaper_reconstructor.reconstruct.time.sleep"):
            result = reconstruct_articles(
                fragments,
                client,
                TEST_SYSTEM_PROMPT,
                TEST_USER_PROMPT_TEMPLATE,
                max_retries=3,
                metadata=metadata,
            )
        assert result == [
            {"fragment_ids": ["r_text1"], "title": None, "class": "miscellaneous"},
            {"fragment_ids": ["r_text2"], "title": None, "class": "miscellaneous"},
        ]
        assert metadata["reason"] == "timeout"
        assert metadata["attempts"] == 3
        assert client.complete.call_count == 3

    def test_preserves_groups_and_appends_unassigned_fragments_in_input_order(self):
        client = MagicMock()
        article = {
            "fragment_ids": ["r_2", "r_4"],
            "title": "Kept",
            "title_en": "Original translation",
            "class": "article",
        }
        client.complete.return_value = json.dumps([article])
        fragments = [
            {"id": "r_3", "text": "Three"},
            {"id": "r_2", "text": "Two"},
            {"id": "r_1", "text": "One"},
            {"id": "r_4", "text": "Four"},
        ]
        original_fragments = json.loads(json.dumps(fragments))
        metadata = {}
        result = reconstruct_articles(
            fragments,
            client,
            TEST_SYSTEM_PROMPT,
            TEST_USER_PROMPT_TEMPLATE,
            metadata=metadata,
        )
        assert result == [
            article,
            {"fragment_ids": ["r_3"], "title": None, "class": "miscellaneous"},
            {"fragment_ids": ["r_1"], "title": None, "class": "miscellaneous"},
        ]
        assert fragments == original_fragments
        assert metadata == {
            "reason": "unassigned_fragments",
            "attempts": 1,
            "fragment_ids": ["r_3", "r_1"],
            "fragment_count": 2,
        }

    @pytest.mark.parametrize(
        "response",
        [
            "[]",
            '[{"fragment_ids": ["unknown"]}]',
            '[{"fragment_ids": [null, 1, {}, []]}]',
        ],
    )
    def test_retries_unusable_assignments_before_fallback(self, response):
        client = MagicMock()
        client.complete.return_value = response
        metadata = {}
        result = reconstruct_articles(
            [{"id": "r_1", "text": "Hello"}],
            client,
            TEST_SYSTEM_PROMPT,
            TEST_USER_PROMPT_TEMPLATE,
            metadata=metadata,
        )
        assert result == [
            {"fragment_ids": ["r_1"], "title": None, "class": "miscellaneous"}
        ]
        assert metadata["reason"] == "invalid_response"
        assert metadata["attempts"] == 3
        assert client.complete.call_count == 3

    def test_empty_input_skips_llm(self):
        client = MagicMock()
        metadata = {}
        assert (
            reconstruct_articles(
                [],
                client,
                TEST_SYSTEM_PROMPT,
                TEST_USER_PROMPT_TEMPLATE,
                metadata=metadata,
            )
            == []
        )
        assert metadata == {}
        client.complete.assert_not_called()


# ─── classify_fragments ───────────────────────────────────────────────────────

from newspaper_reconstructor.reconstruct import classify_fragments


class TestClassifyFragments:
    def test_parses_valid_json(self):
        client = MagicMock()
        client.complete.return_value = '{"r_1": "article", "r_2": "advertisement"}'
        fragments = [{"id": "r_1", "text": "a"}, {"id": "r_2", "text": "b"}]
        result = classify_fragments(fragments, client, "sys", "user")
        assert result == {"r_1": "article", "r_2": "advertisement"}

    def test_parses_json_with_think_block(self):
        client = MagicMock()
        client.complete.return_value = """<think>
        Hmm, this is an article.
        {
          "this": "is fake"
        }
        </think>
        {"r_1": "article"}"""
        fragments = [{"id": "r_1", "text": "a"}]
        result = classify_fragments(fragments, client, "sys", "user")
        assert result == {"r_1": "article"}


# ─── error logging ────────────────────────────────────────────────────────────


LOGGING_FRAGMENTS = [{"id": "r1", "text": "Hello World"}]


class TestErrorLogging:
    FRAGMENTS = LOGGING_FRAGMENTS

    @staticmethod
    def _client(raw, finish_reason):
        client = MagicMock()

        def complete(system, user, meta=None, raw_response=None):
            if meta is not None:
                meta["finish_reason"] = finish_reason
            return raw

        client.complete.side_effect = complete
        return client

    def test_logs_finish_reason_and_response_tail(self, capsys):
        raw = "reasoning " * 40 + "TRUNCATED-TAIL"
        result = reconstruct_articles(
            self.FRAGMENTS,
            self._client(raw, "length"),
            TEST_SYSTEM_PROMPT,
            TEST_USER_PROMPT_TEMPLATE,
            max_retries=1,
        )
        assert result == [
            {"fragment_ids": ["r1"], "title": None, "class": "miscellaneous"}
        ]
        err = capsys.readouterr().err
        assert "finish_reason=length" in err
        assert "TRUNCATED-TAIL" in err

    def test_final_message_flags_token_limit(self, capsys):
        raw = "reasoning " * 40 + "TRUNCATED-TAIL"
        reconstruct_articles(
            self.FRAGMENTS,
            self._client(raw, "length"),
            TEST_SYSTEM_PROMPT,
            TEST_USER_PROMPT_TEMPLATE,
            max_retries=1,
        )
        assert "--max-tokens" in capsys.readouterr().err

    def test_no_token_limit_flag_when_response_completed(self, capsys):
        reconstruct_articles(
            self.FRAGMENTS,
            self._client(INVALID_RESPONSE, "stop"),
            TEST_SYSTEM_PROMPT,
            TEST_USER_PROMPT_TEMPLATE,
            max_retries=1,
        )
        assert "--max-tokens" not in capsys.readouterr().err

    def test_dumps_raw_response_when_path_given(self, tmp_path):
        raw_out = tmp_path / "raw" / "page.raw.txt"
        raw = "reasoning " * 40 + "TRUNCATED-TAIL"
        reconstruct_articles(
            self.FRAGMENTS,
            self._client(raw, "length"),
            TEST_SYSTEM_PROMPT,
            TEST_USER_PROMPT_TEMPLATE,
            max_retries=1,
            raw_out_path=str(raw_out),
        )
        assert raw_out.read_text(encoding="utf-8") == raw

    def test_saves_raw_dump_when_parsing_succeeds(self, tmp_path):
        raw_out = tmp_path / "raw" / "page.raw.txt"

        client = MagicMock()
        response_json = json.dumps(
            [{"fragment_ids": ["r1"], "title": "t", "class": "article"}]
        )
        client.complete.side_effect = (
            lambda system, user, meta=None, raw_response=None: response_json
        )
        reconstruct_articles(
            self.FRAGMENTS,
            client,
            TEST_SYSTEM_PROMPT,
            TEST_USER_PROMPT_TEMPLATE,
            max_retries=1,
            raw_out_path=str(raw_out),
        )
        assert raw_out.exists()
        assert raw_out.read_text(encoding="utf-8") == response_json

    def test_classify_logs_finish_reason_and_tail(self, capsys):
        raw = "reasoning " * 40 + "TRUNCATED-TAIL"
        result = classify_fragments(
            self.FRAGMENTS,
            self._client(raw, "length"),
            TEST_SYSTEM_PROMPT,
            TEST_USER_PROMPT_TEMPLATE,
            max_retries=1,
        )
        assert result is None
        err = capsys.readouterr().err
        assert "finish_reason=length" in err
        assert "TRUNCATED-TAIL" in err

    def test_saves_full_response_payload_when_client_provides_it(self, tmp_path):
        raw_out = tmp_path / "raw" / "page.raw.json"
        payload = {
            "model": "m",
            "choices": [{"finish_reason": "length"}],
            "usage": {"total_tokens": 99},
        }
        client = MagicMock()

        def complete(system, user, meta=None, raw_response=None):
            if meta is not None:
                meta["finish_reason"] = "length"
            if raw_response is not None:
                raw_response.update(payload)
            return "text"

        client.complete.side_effect = complete
        reconstruct_articles(
            self.FRAGMENTS,
            client,
            TEST_SYSTEM_PROMPT,
            TEST_USER_PROMPT_TEMPLATE,
            max_retries=1,
            raw_out_path=str(raw_out),
        )
        assert json.loads(raw_out.read_text(encoding="utf-8")) == payload


class TestSaveRawResponse:
    def test_writes_raw_text_when_no_payload(self, tmp_path):
        out = tmp_path / "raw" / "page.raw.txt"
        _save_raw_response("text", str(out))
        assert out.read_text(encoding="utf-8") == "text"

    def test_writes_payload_json_when_given(self, tmp_path):
        out = tmp_path / "raw" / "page.raw.json"
        payload = {
            "choices": [{"finish_reason": "length"}],
            "usage": {"total_tokens": 7},
        }
        _save_raw_response("text", str(out), payload)
        assert json.loads(out.read_text(encoding="utf-8")) == payload
