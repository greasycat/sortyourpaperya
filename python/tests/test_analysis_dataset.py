from __future__ import annotations

from pathlib import Path

from syp_paperfetch.analysis.dataset import (
    build_analysis_corpus,
    build_embedding_text,
    clean_for_embedding_prose,
    clean_for_topic_model,
    extract_pdf_text,
    normalize_text,
    preprocess_for_embedding,
    split_prose_into_segments,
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


def test_topic_model_cleaning_repairs_hyphenation_and_deduplicates_terms() -> None:
    normalized = normalize_text("multi-\nmodal learning enables multi-\nmodal learning")
    processed = clean_for_topic_model(normalized)

    assert "multimodal learning enables" in processed
    assert processed.count("multimodal") == 1


def test_prose_cleaning_removes_headers_references_and_inline_citations() -> None:
    normalized = normalize_text(
        "Conference 2024\n1\nGraph Neural Networks\nConference 2024\n2\nGraph Neural Networks\n"
        "\nGraph neural networks improve node classification [12] and outperform baselines (Smith et al., 2020).\n"
        "\nReferences\n[1] Smith 2020"
    )
    processed = clean_for_embedding_prose(normalized)

    assert "conference" not in processed
    assert "smith" not in processed
    assert "[12]" not in processed
    assert "graph neural networks improve node classification" in processed.lower()


def test_preprocess_alias_points_to_topic_model_cleaning() -> None:
    processed = preprocess_for_embedding(
        normalize_text("AI for CV in 3D object detection and rl agents")
    )

    assert "object" in processed
    assert "agents" in processed
    assert "ai" not in processed
    assert "cv" not in processed
    assert "rl" not in processed


def test_build_embedding_text_uses_content_and_truncates() -> None:
    payload = build_embedding_text(
        title=" Demo Title ",
        body="Graph neural networks support node classification.\n\nMessage passing enables contextual inference.",
        max_chars=48,
    )

    assert payload.startswith("Title: Demo Title")
    assert "\n\nContent:\n" in payload
    assert payload.endswith("…")
    assert len(payload) == 48


def test_split_prose_into_segments_respects_paragraph_boundaries() -> None:
    body = (
        "Abstract paragraph about graphs and representation learning.\n\n"
        "Introduction paragraph about graph neural networks and transfer learning.\n\n"
        "Conclusion paragraph about benchmarks and evaluation."
    )

    segments = split_prose_into_segments(body, max_chars=80)

    assert len(segments) >= 2
    assert all(len(segment) <= 80 for segment in segments)
    assert segments[0].startswith("Abstract paragraph")


def test_build_analysis_corpus_falls_back_to_abstract_and_preprocesses(monkeypatch, tmp_path: Path) -> None:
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
    assert "fallback abstract text" in documents[0].embedding_text.lower()
    assert "Content:" in documents[0].embedding_text
    assert "fallback abstract text" in documents[0].topic_model_text.lower()
    assert documents[0].extraction_error == "ValueError: bad pdf"
