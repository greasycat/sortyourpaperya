from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from syp_paperfetch.analysis.models import (
    AnalysisDocument,
    ClusteringBenchmarkConfig,
    EmbeddingArtifacts,
    EmbeddingClientConfig,
)
from syp_paperfetch.analysis.pipeline import run_embedding_analysis


def _document(tmp_path: Path, *, paper_id: str, category: str, text: str) -> AnalysisDocument:
    return AnalysisDocument.from_embedding_text(
        paper_id=paper_id,
        arxiv_id=paper_id,
        title=paper_id,
        category=category,
        subcategory=category,
        selection_bucket="top",
        source_splits=["test"],
        pdf_path=tmp_path / f"{paper_id}.pdf",
        extraction_source="pdf",
        extracted_text=text,
        embedding_text=f"Title: {paper_id}\n\nContent:\n{text}",
        embedding_body=text,
        topic_model_text=text,
        abstract_excerpt=text,
    )


def test_run_embedding_analysis_writes_artifacts(monkeypatch, tmp_path: Path) -> None:
    documents = [
        _document(tmp_path, paper_id="doc-1", category="Computer Science", text="graph network embedding graph"),
        _document(tmp_path, paper_id="doc-2", category="Computer Science", text="graph transformer learning graph"),
        _document(tmp_path, paper_id="doc-3", category="Physics", text="quantum field particle quantum"),
        _document(tmp_path, paper_id="doc-4", category="Physics", text="quantum particle energy field"),
    ]

    monkeypatch.setattr(
        "syp_paperfetch.analysis.pipeline.build_analysis_corpus",
        lambda *args, **kwargs: (
            None,
            SimpleNamespace(cache_dir=tmp_path / "cache"),
            documents,
        ),
    )

    def fake_embed_documents(
        docs: list[AnalysisDocument],
        *,
        config: EmbeddingClientConfig,
        cache_dir: Path,
    ) -> EmbeddingArtifacts:
        cache_dir.mkdir(parents=True, exist_ok=True)
        matrix = np.asarray(
            [
                [0.0, 0.0],
                [0.0, 0.1],
                [5.0, 5.0],
                [5.1, 5.0],
            ],
            dtype=np.float32,
        )
        np.save(cache_dir / "embeddings.npy", matrix)
        (cache_dir / "embeddings.metadata.json").write_text(
            json.dumps(
                {
                    "provider": "openai-compatible",
                    "base_url": config.base_url,
                    "model": config.model,
                    "embedding_strategy": "chunked-mean-pool-v1",
                    "max_chunk_chars": config.max_chunk_chars,
                    "chunk_count": len(docs),
                    "document_count": len(docs),
                    "dimensions": 2,
                    "documents": [
                        {
                            "paper_id": doc.paper_id,
                            "text_sha256": doc.text_sha256,
                            "chunk_count": 1,
                            "chunk_char_counts": [len(doc.embedding_text)],
                        }
                        for doc in docs
                    ],
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        return EmbeddingArtifacts(
            matrix=matrix,
            metadata={"model": config.model, "provider": "openai-compatible"},
            loaded_from_cache=False,
        )

    monkeypatch.setattr("syp_paperfetch.analysis.pipeline.embed_documents", fake_embed_documents)

    result = run_embedding_analysis(
        manifest_path=tmp_path / "manifest.toml",
        embedding_config=EmbeddingClientConfig(
            base_url="https://example.test/v1",
            model="text-embedding-3-small",
            api_key="secret",
        ),
        output_root=tmp_path / "artifacts",
        lda_topics=2,
        clustering_config=ClusteringBenchmarkConfig(
            profile="fast",
            fine_grained_cluster_range=(2, 4),
        ),
    )

    assert result.output_dir == tmp_path / "artifacts"
    assert (result.output_dir / "documents.jsonl").exists()
    assert (result.output_dir / "embeddings.npy").exists()
    assert (result.output_dir / "embeddings.metadata.json").exists()
    assert (result.output_dir / "cluster_runs.json").exists()
    assert (result.output_dir / "cluster_runs.csv").exists()
    assert (result.output_dir / "lda_topics.json").exists()
    assert (result.output_dir / "best_cluster_assignments.json").exists()
    assert (result.output_dir / "summary.md").exists()
    assert (result.output_dir / "plot_true_categories.png").exists()
    assert (result.output_dir / "plot_best_clusters.png").exists()
    assert (result.output_dir / "plot_best_fine_grained_clusters.png").exists()
    assert (result.output_dir / "plot_best_label_recovery_clusters.png").exists()

    assignments = json.loads((result.output_dir / "best_cluster_assignments.json").read_text())
    assert assignments["default_winner"] == "fine_grained"
    assert assignments["best_run"]["method"] == result.best_run.method
    assert assignments["winners"]["fine_grained"]["clusters"]
    assert assignments["winners"]["agglomerative"]["clusters"]
    assert assignments["winners"]["label_recovery"]["clusters"]
