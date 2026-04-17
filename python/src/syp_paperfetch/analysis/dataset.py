from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from pypdf import PdfReader

from ..manifest import load_test_set
from ..materialize import MaterializeReport, materialize_test_set
from ..models import CuratedPaper, CuratedTestSet
from .models import AnalysisDocument

DEFAULT_MAX_EMBEDDING_CHARS = 24_000


def build_analysis_corpus(
    manifest_path: Path,
    *,
    cache_root: Path | None = None,
    force_download: bool = False,
    max_embedding_chars: int = DEFAULT_MAX_EMBEDDING_CHARS,
) -> tuple[CuratedTestSet, MaterializeReport, list[AnalysisDocument]]:
    test_set = load_test_set(manifest_path)
    report = materialize_test_set(test_set, cache_root=cache_root, force_download=force_download)
    papers_by_id = {paper.paper_id: paper for paper in test_set.papers}

    documents: list[AnalysisDocument] = []
    for materialized in report.papers:
        paper = papers_by_id[materialized.paper_id]
        extraction_error: str | None = None

        try:
            extracted_text = normalize_text(extract_pdf_text(materialized.path))
        except Exception as exc:  # noqa: BLE001 - capture extraction details for artifact output
            extracted_text = ""
            extraction_error = f"{type(exc).__name__}: {exc}"

        extraction_source = "pdf"
        source_text = extracted_text
        if not source_text:
            extraction_source = "abstract_fallback"
            source_text = normalize_text(paper.abstract_excerpt)

        embedding_text = build_embedding_text(
            title=paper.title,
            body=source_text,
            max_chars=max_embedding_chars,
        )
        documents.append(
            AnalysisDocument.from_embedding_text(
                paper_id=paper.paper_id,
                arxiv_id=paper.arxiv_id,
                title=paper.title,
                category=paper.category,
                subcategory=paper.subcategory,
                selection_bucket=paper.selection_bucket.value,
                source_splits=list(paper.source_splits),
                pdf_path=materialized.path,
                extraction_source=extraction_source,
                extracted_text=source_text,
                embedding_text=embedding_text,
                abstract_excerpt=paper.abstract_excerpt,
                extraction_error=extraction_error,
            )
        )

    return test_set, report, documents


def extract_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    chunks: list[str] = []
    for page in reader.pages:
        extracted = page.extract_text() or ""
        cleaned = extracted.strip()
        if cleaned:
            chunks.append(cleaned)
    return "\n\n".join(chunks)


def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).replace("\r\n", "\n").replace("\r", "\n")
    normalized = "".join(
        character
        for character in normalized
        if character.isprintable() or character in {"\n", "\t"}
    )

    lines: list[str] = []
    blank_pending = False
    for raw_line in normalized.split("\n"):
        line = re.sub(r"[^\S\n]+", " ", raw_line).strip()
        if not line:
            blank_pending = True
            continue
        if blank_pending and lines:
            lines.append("")
        lines.append(line)
        blank_pending = False

    return "\n".join(lines).strip()


def build_embedding_text(*, title: str, body: str, max_chars: int) -> str:
    title_text = normalize_text(title)
    body_text = normalize_text(body)
    if not body_text:
        body_text = "(no extractable text available)"
    payload = f"Title: {title_text}\n\nFull text:\n{body_text}".strip()
    if len(payload) <= max_chars:
        return payload
    return f"{payload[: max_chars - 1]}…"


def paper_record_for_documents(papers: list[CuratedPaper]) -> dict[str, CuratedPaper]:
    return {paper.paper_id: paper for paper in papers}
