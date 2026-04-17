from __future__ import annotations

from pathlib import Path

from syp_paperfetch.analysis.dataset import (
    build_analysis_corpus,
    build_embedding_text,
    extract_pdf_text,
    normalize_text,
)
from syp_paperfetch.manifest import save_test_set
from syp_paperfetch.materialize import MaterializeReport, MaterializedPaper
from syp_paperfetch.models import CuratedPaper, CuratedTestSet, SamplingPolicy, SelectionBucket


class _FakePage:
    def __init__(self, text: str) -> None:
        self._text = text

    def extract_text(self) -> str:
        return self._text


class _FakeReader:
    def __init__(self, *_: object, **__: object) -> None:
        self.pages = [_FakePage("  First page text  "), _FakePage("\nSecond page text\n")]


def test_extract_pdf_text_joins_non_empty_pages(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("syp_paperfetch.analysis.dataset.PdfReader", _FakeReader)

    extracted = extract_pdf_text(tmp_path / "paper.pdf")

    assert extracted == "First page text\n\nSecond page text"


def test_normalize_and_build_embedding_text_truncate() -> None:
    normalized = normalize_text("Line 1\r\n\r\nLine\t\t2\x00   with  spaces")
    payload = build_embedding_text(title=" Demo Title ", body=normalized, max_chars=32)

    assert normalized == "Line 1\n\nLine 2 with spaces"
    assert payload.startswith("Title: Demo Title")
    assert payload.endswith("…")
    assert len(payload) == 32


def test_build_analysis_corpus_falls_back_to_abstract(monkeypatch, tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    fake_pdf_path = tmp_path / "files" / "paper.pdf"
    fake_pdf_path.parent.mkdir(parents=True)
    fake_pdf_path.write_bytes(b"%PDF-demo")

    test_set = CuratedTestSet(
        set_id="demo",
        description="Demo",
        source_dataset="OpenMOSS-Team/SciJudgeBench",
        selection_policy=SamplingPolicy(),
        generated_at_ms=1,
        papers=[
            CuratedPaper(
                paper_id="paper-1",
                arxiv_id="1234.5678",
                title="Topic Discovery",
                category="Computer Science",
                subcategory="cs.AI",
                citations=42,
                date="2024-01-01",
                abstract_excerpt="Fallback abstract text",
                selection_bucket=SelectionBucket.TOP,
                paper_url="https://arxiv.org/abs/1234.5678",
                pdf_url="https://arxiv.org/pdf/1234.5678.pdf",
                source_splits=["test"],
            )
        ],
    )
    save_test_set(manifest_path, test_set)

    monkeypatch.setattr(
        "syp_paperfetch.analysis.dataset.materialize_test_set",
        lambda *args, **kwargs: MaterializeReport(
            set_id="demo",
            cache_dir=tmp_path / "cache",
            papers=[
                MaterializedPaper(
                    paper_id="paper-1",
                    arxiv_id="1234.5678",
                    source_url="https://arxiv.org/pdf/1234.5678.pdf",
                    path=fake_pdf_path,
                    sha256="hash",
                    byte_size=len(b"%PDF-demo"),
                    downloaded=False,
                )
            ],
        ),
    )
    monkeypatch.setattr(
        "syp_paperfetch.analysis.dataset.extract_pdf_text",
        lambda path: (_ for _ in ()).throw(ValueError("bad pdf")),
    )

    _, _, documents = build_analysis_corpus(manifest_path)

    assert len(documents) == 1
    assert documents[0].extraction_source == "abstract_fallback"
    assert "Fallback abstract text" in documents[0].embedding_text
    assert documents[0].extraction_error == "ValueError: bad pdf"
