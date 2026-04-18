from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from syp_paperfetch.analysis.clustering import run_current_best_agglomerative
from syp_paperfetch.analysis.genre_tree import (
    _request_genre_labels,
    _select_representative_titles,
    annotate_genre_tree,
    collect_visible_genre_nodes,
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


class _FakeWholeTreeClient:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.payloads: list[dict[str, object]] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create),
        )

    def _create(self, **kwargs: object) -> SimpleNamespace:
        messages = kwargs["messages"]
        prompt = str(messages[1]["content"])
        self.calls.append(prompt)
        payload = json.loads(prompt.split("Visible tree JSON:\n", 1)[1])
        self.payloads.append(payload)

        labels: dict[str, dict[str, str]] = {}
        for node in _collect_payload_nodes(list(payload["roots"])):
            labels[str(node["node_id"])] = {
                "genre_label": f"Genre {node['node_id']}",
                "genre_summary": f"Summary for {node['node_id']}.",
            }

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps({"labels": labels}))
                )
            ]
        )


class _MissingNodeClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create),
        )

    def _create(self, **kwargs: object) -> SimpleNamespace:
        messages = kwargs["messages"]
        prompt = str(messages[1]["content"])
        payload = json.loads(prompt.split("Visible tree JSON:\n", 1)[1])
        nodes = _collect_payload_nodes(list(payload["roots"]))
        kept = nodes[:-1]
        labels = {
            str(node["node_id"]): {
                "genre_label": f"Genre {node['node_id']}",
                "genre_summary": f"Summary for {node['node_id']}.",
            }
            for node in kept
        }
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps({"labels": labels}))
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


def test_annotate_genre_tree_uses_single_whole_tree_prompt_and_truncates_output(
    tmp_path: Path,
) -> None:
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
    hierarchy_view, transformed_embeddings = _hierarchy_view(tmp_path, documents)
    client = _FakeWholeTreeClient()

    annotate_genre_tree(
        hierarchy_view,
        documents=documents,
        transformed_embeddings=transformed_embeddings,
        genre_config=GenreLabelClientConfig(model="gpt-4o-mini", api_key="secret"),
        genre_levels=2,
        client=client,
    )

    assert len(client.calls) == 1
    payload = client.payloads[0]
    assert payload["max_level"] == 2
    assert len(payload["roots"]) == 2
    assert all(root["level"] == 1 for root in payload["roots"])
    assert all("representative_titles" in root for root in payload["roots"])

    visible_nodes = collect_visible_genre_nodes(hierarchy_view["genre_tree"]["roots"])
    assert visible_nodes
    assert all(node.get("genre_label") for node in visible_nodes)
    assert all(node["level"] <= 2 for node in visible_nodes)

    rendered = hierarchy_view["genre_tree"]
    assert rendered["node_count"] == len(visible_nodes)


def test_request_genre_labels_rejects_missing_visible_nodes(tmp_path: Path) -> None:
    documents = [
        _document(tmp_path, paper_id="doc-1", category="Computer Science", text="vision encoder patch image transformer"),
        _document(tmp_path, paper_id="doc-2", category="Computer Science", text="vision encoder patch image attention"),
        _document(tmp_path, paper_id="doc-3", category="Physics", text="graph operator manifold theorem geometry"),
        _document(tmp_path, paper_id="doc-4", category="Physics", text="graph operator manifold theorem topology"),
    ]
    hierarchy_view, transformed_embeddings = _hierarchy_view(tmp_path, documents)
    annotate_genre_tree(
        hierarchy_view,
        documents=documents,
        transformed_embeddings=transformed_embeddings,
        genre_config=GenreLabelClientConfig(model="gpt-4o-mini", api_key="secret"),
        genre_levels=1,
        client=_FakeWholeTreeClient(),
    )

    with pytest.raises(ValueError, match="did not match the visible tree"):
        _request_genre_labels(
            _MissingNodeClient(),
            config=GenreLabelClientConfig(model="gpt-4o-mini", api_key="secret"),
            genre_tree=hierarchy_view["genre_tree"],
        )


def test_run_genre_tree_analysis_writes_visible_markdown_tree(monkeypatch, tmp_path: Path) -> None:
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
    client = _FakeWholeTreeClient()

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

    assert len(client.calls) == 1
    assert result.output_dir == tmp_path / "artifacts"
    assert (result.output_dir / "documents.jsonl").exists()
    assert (result.output_dir / "embeddings.npy").exists()
    assert (result.output_dir / "embeddings.metadata.json").exists()
    assert (result.output_dir / "lda_topics.json").exists()
    assert (result.output_dir / "genre_tree.md").exists()

    rendered = (result.output_dir / "genre_tree.md").read_text(encoding="utf-8")
    assert "Genre branch-" in rendered
    assert "Representative titles" in rendered
    assert "Branch N" not in rendered
    assert "Level 3" not in rendered


def _hierarchy_view(
    tmp_path: Path,
    documents: list[AnalysisDocument],
) -> tuple[dict[str, object], np.ndarray]:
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
        ][: len(documents)],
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
    return hierarchy_view, transform_spaces[run.transform_name].embeddings


def _collect_payload_nodes(roots: list[dict[str, object]]) -> list[dict[str, object]]:
    nodes: list[dict[str, object]] = []
    for root in roots:
        nodes.extend(_collect_payload_nodes_from_node(root))
    return nodes


def _collect_payload_nodes_from_node(node: dict[str, object]) -> list[dict[str, object]]:
    nodes = [node]
    for child in node.get("children", []):
        nodes.extend(_collect_payload_nodes_from_node(child))
    return nodes
