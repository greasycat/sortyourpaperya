from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from syp_paperfetch.analysis.clustering import run_current_best_agglomerative
from syp_paperfetch.analysis.genre_tree import (
    _select_representative_titles,
    annotate_genre_tree,
    run_genre_tree_analysis,
)
from syp_paperfetch.analysis.models import (
    AnalysisDocument,
    EmbeddingArtifacts,
    EmbeddingClientConfig,
    GenreLabelClientConfig,
)
from syp_paperfetch.analysis.topics import annotate_clusters_with_topics, fit_lda_topics
from syp_paperfetch.analysis.visualization import (
    build_agglomerative_hierarchy_view,
    build_winner_record,
)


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


class _FakeGenreClient:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create),
        )

    def _create(self, **kwargs: object) -> SimpleNamespace:
        messages = kwargs["messages"]
        self.calls.append(str(messages[1]["content"]))
        index = len(self.calls)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "genre_label": f"Genre {index}",
                                "genre_summary": f"Summary {index}.",
                            }
                        )
                    )
                )
            ]
        )


def test_select_representative_titles_caps_at_five_and_orders_by_centroid_distance(
    tmp_path: Path,
) -> None:
    documents = [
        _document(
            tmp_path,
            paper_id=f"Paper {index}",
            category="Computer Science",
            text="vision encoder patch image transformer",
        )
        for index in range(6)
    ]
    transformed_embeddings = np.asarray(
        [[float(index), 0.0] for index in range(6)],
        dtype=np.float32,
    )

    selected = _select_representative_titles(
        list(range(6)),
        documents=documents,
        transformed_embeddings=transformed_embeddings,
    )

    assert selected == ["Paper 2", "Paper 3", "Paper 1", "Paper 4", "Paper 0"]


def test_annotate_genre_tree_labels_only_requested_split_levels(tmp_path: Path) -> None:
    documents = [
        _document(tmp_path, paper_id="doc-1", category="Computer Science", text="vision encoder patch image transformer"),
        _document(tmp_path, paper_id="doc-2", category="Computer Science", text="vision encoder patch image attention"),
        _document(tmp_path, paper_id="doc-3", category="Computer Science", text="vision encoder patch image classifier"),
        _document(tmp_path, paper_id="doc-4", category="Computer Science", text="vision encoder patch image backbone"),
        _document(tmp_path, paper_id="doc-5", category="Physics", text="graph operator manifold theorem geometry"),
        _document(tmp_path, paper_id="doc-6", category="Physics", text="graph operator manifold theorem topology"),
        _document(tmp_path, paper_id="doc-7", category="Physics", text="graph operator manifold theorem dynamics"),
        _document(tmp_path, paper_id="doc-8", category="Physics", text="graph operator manifold theorem systems"),
    ]
    lda_result = fit_lda_topics(documents, n_topics=2)
    embeddings = np.asarray(
        [
            [0.00, 0.00],
            [0.00, 0.10],
            [1.00, 0.00],
            [1.00, 0.10],
            [10.0, 10.0],
            [10.0, 10.1],
            [11.0, 10.0],
            [11.0, 10.1],
        ],
        dtype=np.float32,
    )
    run, transform_spaces = run_current_best_agglomerative(
        embeddings,
        [document.category for document in documents],
    )
    annotate_clusters_with_topics([run], documents=documents, lda_result=lda_result)
    hierarchy_view = build_agglomerative_hierarchy_view(
        agglomerative_winner=build_winner_record(
            winner_name="Genre Tree Agglomerative Run",
            run=run,
            documents=documents,
            lda_result=lda_result,
        ),
        documents=documents,
        lda_result=lda_result,
        transformed_embeddings=transform_spaces[run.transform_name].embeddings,
        distance_metric=transform_spaces[run.transform_name].distance_metric,
    )
    client = _FakeGenreClient()

    annotate_genre_tree(
        hierarchy_view,
        documents=documents,
        transformed_embeddings=transform_spaces[run.transform_name].embeddings,
        genre_config=GenreLabelClientConfig(model="gpt-4o-mini", api_key="secret"),
        genre_levels=2,
        client=client,
    )

    root = hierarchy_view["tree"]
    assert "genre_label" not in root
    branches = _collect_branches(root)
    labeled_levels = {
        int(branch["split_level"])
        for branch in branches
        if branch.get("genre_label")
    }
    assert labeled_levels == {1, 2}
    assert all(
        "genre_label" not in branch
        for branch in branches
        if int(branch["split_level"]) > 2
    )
    assert client.calls


def test_run_genre_tree_analysis_writes_text_artifact(monkeypatch, tmp_path: Path) -> None:
    documents = [
        _document(tmp_path, paper_id="doc-1", category="Computer Science", text="vision encoder patch image transformer"),
        _document(tmp_path, paper_id="doc-2", category="Computer Science", text="vision encoder patch image attention"),
        _document(tmp_path, paper_id="doc-3", category="Computer Science", text="vision encoder patch image classifier"),
        _document(tmp_path, paper_id="doc-4", category="Physics", text="graph operator manifold theorem geometry"),
        _document(tmp_path, paper_id="doc-5", category="Physics", text="graph operator manifold theorem topology"),
        _document(tmp_path, paper_id="doc-6", category="Physics", text="graph operator manifold theorem dynamics"),
    ]

    monkeypatch.setattr(
        "syp_paperfetch.analysis.genre_tree.build_analysis_corpus",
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
                [0.1, 0.0],
                [0.2, 0.0],
                [5.0, 5.0],
                [5.1, 5.0],
                [5.2, 5.0],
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

    monkeypatch.setattr("syp_paperfetch.analysis.genre_tree.embed_documents", fake_embed_documents)
    client = _FakeGenreClient()

    result = run_genre_tree_analysis(
        manifest_path=tmp_path / "manifest.toml",
        embedding_config=EmbeddingClientConfig(
            base_url="https://example.test/v1",
            model="text-embedding-3-small",
            api_key="secret",
        ),
        genre_config=GenreLabelClientConfig(model="gpt-4o-mini", api_key="secret"),
        output_root=tmp_path / "artifacts",
        lda_topics=2,
        genre_levels=2,
        client=client,
    )

    assert result.output_dir == tmp_path / "artifacts"
    assert (result.output_dir / "documents.jsonl").exists()
    assert (result.output_dir / "embeddings.npy").exists()
    assert (result.output_dir / "embeddings.metadata.json").exists()
    assert (result.output_dir / "lda_topics.json").exists()
    assert (result.output_dir / "genre_tree.txt").exists()

    rendered = (result.output_dir / "genre_tree.txt").read_text(encoding="utf-8")
    assert "Genre 1" in rendered
    assert "Level 1" in rendered
    assert "Representative titles" in rendered


def _collect_branches(node: dict[str, object]) -> list[dict[str, object]]:
    if node["node_type"] == "leaf":
        return []

    branches = [node]
    for child in node["children"]:
        branches.extend(_collect_branches(child))
    return branches
