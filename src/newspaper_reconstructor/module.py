"""Article reconstruction as a jawi-pipeline stage.

Implements `Module[ArticleReconstructionInput, ArticleReconstructionOutput]`:
pipeline OCR regions are converted to the fragment format used by the LLM
reconstruction stage, and the LLM's grouped items are mapped to the
pipeline's article contract.
"""

import re
import sys
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

from jawi_pipeline import Config, InputRow, Module
from jawi_pipeline.types import (
    Article,
    ArticleReconstructionInput,
    ArticleReconstructionOutput,
    ImageRegion,
    RegionWithOcr,
)

from newspaper_reconstructor.llm import CompletionClient, make_client
from newspaper_reconstructor.prompts import load_prompt
from newspaper_reconstructor.reconstruct import (
    ReconstructionResult,
    postprocess_reconstruction,
    reconstruct_articles,
)


def input_to_fragments(data: ArticleReconstructionInput) -> list[dict]:
    """Convert pipeline OCR regions into fragment dicts for the LLM stage."""
    fragments = []
    for region in data.regions:
        fragment = _region_to_fragment(region)
        if fragment is not None:
            fragments.append(fragment)
    return fragments


def _region_to_fragment(region: RegionWithOcr) -> dict | None:
    """Map a region to a fragment dict, or None if it carries no text."""
    if isinstance(region, ImageRegion):
        return None
    text = re.sub(r"\s+", " ", " ".join(lo.text for lo in region.line_ocr)).strip()
    if not text:
        return None
    xs = (region.bbox.x1, region.bbox.x2, region.bbox.x3, region.bbox.x4)
    ys = (region.bbox.y1, region.bbox.y2, region.bbox.y3, region.bbox.y4)
    return {
        "id": region.id,
        "text": text,
        "type": region.t,
        "hpos": int(min(xs)),
        "vpos": int(min(ys)),
        "width": int(max(xs) - min(xs)),
        "height": int(max(ys) - min(ys)),
    }


def output_to_items(output: dict) -> list[dict]:
    """Convert a module output dict into the cluster item list format."""
    items = []
    for article in output.get("articles", {}).values():
        item = {
            "fragment_ids": article.get("region_ids", []),
            "title": article.get("title"),
            "class": article.get("item_class"),
        }
        if article.get("title_ms") is not None:
            item["title_ms"] = article["title_ms"]
        if article.get("title_en") is not None:
            item["title_en"] = article["title_en"]
        items.append(item)
    return items


def items_to_articles(
    items: list[dict], article_id_prefix: str = "article_"
) -> ArticleReconstructionOutput:
    """Convert a cluster item list into an ArticleReconstructionOutput."""
    articles = {
        f"{article_id_prefix}{i}": Article(
            region_ids=item["fragment_ids"],
            title=item.get("title"),
            title_ms=item.get("title_ms"),
            title_en=item.get("title_en"),
            item_class=item.get("class"),
        )
        for i, item in enumerate(items, start=1)
    }
    return ArticleReconstructionOutput(articles=articles)


def items_to_module_output(
    items: list[dict], article_id_prefix: str = "article_"
) -> dict:
    """Convert a cluster item list into an ArticleReconstructionOutput dict."""
    return items_to_articles(items, article_id_prefix).model_dump()


class ArticleReconstructionConfig(Config):
    """Configuration for the article reconstruction module.

    LLM fields default to None and fall back to LLM_* environment
    variables via make_client.
    """

    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    provider: str | None = None
    backend: str | None = None
    timeout: float = 300.0
    prompt_file: str = "prompts/v01.01.02.md"
    max_retries: int = 3
    max_workers: int = 1
    model_kwargs: dict | None = None
    article_id_prefix: str = "article_"


class ArticleReconstructionModule(
    Module[ArticleReconstructionInput, ArticleReconstructionOutput]
):
    """Reconstructs articles from OCR regions of a single page."""

    config_cls = ArticleReconstructionConfig

    def __init__(self, config: Config | None = None) -> None:
        super().__init__(config)
        self.client: CompletionClient = make_client(
            model=self.config.model,
            base_url=self.config.base_url,
            api_key=self.config.api_key,
            timeout=self.config.timeout,
            provider=self.config.provider,
            backend=self.config.backend,
            model_kwargs=self.config.model_kwargs,
        )
        self.system_prompt, self.user_prompt = load_prompt(self.config.prompt_file)

    def _request(self, data: ArticleReconstructionInput) -> ReconstructionResult:
        fragments = input_to_fragments(data)
        if not fragments:
            return ReconstructionResult(items=[], fragment_ids=[], attempts=0)
        return reconstruct_articles(
            fragments,
            self.client,
            self.system_prompt,
            self.user_prompt,
            max_retries=self.config.max_retries,
        )

    def _finalize(
        self, data: ArticleReconstructionInput, result: ReconstructionResult
    ) -> ArticleReconstructionOutput:
        metadata = {}
        items = postprocess_reconstruction(result, metadata=metadata)
        if "reason" in metadata:
            print(
                f"Page {data.page.id}: preserved {metadata['fragment_count']} fragments "
                f"as miscellaneous ({metadata['reason']}, "
                f"{metadata['attempts']} attempts).",
                file=sys.stderr,
            )
        return items_to_articles(items, self.config.article_id_prefix)

    def process(self, data: ArticleReconstructionInput) -> ArticleReconstructionOutput:
        return self._finalize(data, self._request(data))

    def _input_rows(self) -> Iterable[InputRow]:
        return []

    def bulk_process(
        self, data: list[ArticleReconstructionInput]
    ) -> Iterator[ArticleReconstructionOutput | None]:
        """Acquire all page reconstructions before finalizing results in input order."""

        def _request(
            page: ArticleReconstructionInput,
        ) -> ReconstructionResult | None:
            try:
                return self._request(page)
            except Exception as e:  # noqa: BLE001
                print(f"Page {page.page.id} failed: {e}", file=sys.stderr)
                return None

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            results = list(executor.map(_request, data))

        for page, result in zip(data, results):
            if result is None:
                yield None
                continue
            try:
                yield self._finalize(page, result)
            except Exception as e:  # noqa: BLE001
                print(f"Page {page.page.id} failed: {e}", file=sys.stderr)
                yield None


def main():
    cli = ArticleReconstructionModule.make_cli()
    cli()
