from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from syp_paperfetch.analysis.genre_tree import (
    _paper_keyword_request,
    _request_node_keywords,
    _request_paper_keywords,
    _select_representative_titles,
    extract_abstract_text,
    run_genre_tree_analysis,
)
from syp_paperfetch.analysis.models import (
    AnalysisDocument,
    EmbeddingArtifacts,
    EmbeddingClientConfig,
    GenreLabelClientConfig,
)


def _document(
    tmp_path: Path,
    *,
    paper_id: str,
    category: str,
    text: str,
    extraction_source: str = "pdf",
) -> AnalysisDocument:
    return AnalysisDocument.from_embedding_text(
        paper_id=paper_id,
        arxiv_id=paper_id,
        title=f"Title {paper_id}",
        category=category,
        subcategory=category,
        selection_bucket="top",
        source_splits=["test"],
        pdf_path=tmp_path / f"{paper_id}.pdf",
        extraction_source=extraction_source,
        extracted_text=text,
        embedding_text=f"Title: {paper_id}\n\nContent:\n{text}",
        embedding_body=text,
        topic_model_text=text,
        abstract_excerpt=text,
    )


class _FakeKeywordClient:
    def __init__(
        self,
        *,
        drop_paper_ids: set[str] | None = None,
        drop_node_ids: set[str] | None = None,
    ) -> None:
        self.drop_paper_ids = drop_paper_ids or set()
        self.drop_node_ids = drop_node_ids or set()
        self.paper_calls: list[dict[str, object]] = []
        self.node_calls: list[dict[str, object]] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create),
        )

    def _create(self, **kwargs: object) -> SimpleNamespace:
        prompt = str(kwargs["messages"][1]["content"])
        if "Paper batch JSON:\n" in prompt:
            payload = json.loads(prompt.split("Paper batch JSON:\n", 1)[1])
            self.paper_calls.append(payload)
            papers = []
            for paper in payload["papers"]:
                paper_id = str(paper["paper_id"])
                if paper_id in self.drop_paper_ids:
                    continue
                text = str(paper["text"]).lower()
                tokens = []
                for token in re.findall(r"[a-z][a-z]+", text):
                    if token in tokens:
                        continue
                    tokens.append(token)
                    if len(tokens) == 3:
                        break
                papers.append(
                    {
                        "paper_id": paper_id,
                        "keywords": tokens or ["uncategorized"],
                    }
                )
            content = json.dumps({"papers": papers})
        elif "Node batch JSON:\n" in prompt:
            payload = json.loads(prompt.split("Node batch JSON:\n", 1)[1])
            self.node_calls.append(payload)
            nodes = []
            for node in payload["nodes"]:
                node_id = str(node["node_id"])
                if node_id in self.drop_node_ids:
                    continue
                ranked_keywords = [
                    str(item["keyword"]) for item in node["ranked_keywords"][:2]
                ]
                nodes.append(
                    {
                        "node_id": node_id,
                        "genre_keywords": ranked_keywords or ["uncategorized"],
                    }
                )
            content = json.dumps({"nodes": nodes})
        else:
            raise AssertionError("unexpected prompt payload")

        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def test_extract_abstract_text_stops_before_next_section() -> None:
    text = (
        "Title line\n"
        "Abstract\n"
        "We study graph neural operators for scientific simulation.\n"
        "The model improves sample efficiency.\n"
        "\n"
        "1 Introduction\n"
        "This should not be included.\n"
    )

    abstract = extract_abstract_text(text)

    assert abstract == (
        "We study graph neural operators for scientific simulation. "
        "The model improves sample efficiency."
    )


def test_paper_keyword_request_uses_pdf_abstract_and_title_fallback(tmp_path: Path) -> None:
    pdf_document = _document(
        tmp_path,
        paper_id="doc-pdf",
        category="Computer Science",
        text="Abstract\nVision transformers improve image recognition.\n\nIntroduction\nMore text.\n",
    )
    fallback_document = _document(
        tmp_path,
        paper_id="doc-title",
        category="Physics",
        text="No explicit abstract heading here.",
        extraction_source="abstract_fallback",
    )

    pdf_request = _paper_keyword_request(pdf_document)
    fallback_request = _paper_keyword_request(fallback_document)

    assert pdf_request["source_kind"] == "pdf_abstract"
    assert "vision transformers improve image recognition" in pdf_request["text"].lower()
    assert fallback_request == {
        "paper_id": "doc-title",
        "title": "Title doc-title",
        "source_kind": "title_fallback",
        "text": "Title doc-title",
    }


def test_select_representative_titles_caps_at_five_and_orders_by_centroid_distance(
    tmp_path: Path,
) -> None:
    documents = [
        _document(
            tmp_path,
            paper_id=f"Paper {index}",
            category="Computer Science",
            text="Abstract\nvision encoder patch image transformer\n",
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

    assert selected == [
        "Title Paper 2",
        "Title Paper 3",
        "Title Paper 1",
        "Title Paper 4",
        "Title Paper 0",
    ]


def test_request_paper_keywords_rejects_missing_batch_members() -> None:
    client = _FakeKeywordClient(drop_paper_ids={"doc-2"})

    with pytest.raises(ValueError, match="did not match the batch"):
        _request_paper_keywords(
            client,
            config=GenreLabelClientConfig(model="gpt-4o-mini", api_key="secret"),
            batch=[
                {
                    "paper_id": "doc-1",
                    "title": "Doc 1",
                    "source_kind": "title_fallback",
                    "text": "doc 1",
                },
                {
                    "paper_id": "doc-2",
                    "title": "Doc 2",
                    "source_kind": "title_fallback",
                    "text": "doc 2",
                },
            ],
        )


def test_request_node_keywords_rejects_missing_nodes() -> None:
    client = _FakeKeywordClient(drop_node_ids={"cluster-2"})

    with pytest.raises(ValueError, match="did not match the batch"):
        _request_node_keywords(
            client,
            config=GenreLabelClientConfig(model="gpt-4o-mini", api_key="secret"),
            tree_level=1,
            batch=[
                {
                    "node_id": "cluster-1",
                    "node_type": "cluster",
                    "tree_level": 1,
                    "paper_count": 2,
                    "child_node_ids": [],
                    "ranked_keywords": [{"keyword": "vision", "count": 2}],
                },
                {
                    "node_id": "cluster-2",
                    "node_type": "cluster",
                    "tree_level": 1,
                    "paper_count": 2,
                    "child_node_ids": [],
                    "ranked_keywords": [{"keyword": "physics", "count": 2}],
                },
            ],
        )


def test_run_genre_tree_analysis_builds_bottom_up_keyword_tree(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    documents = [
        _document(
            tmp_path,
            paper_id=f"doc-{index:02d}",
            category="Computer Science" if index < 10 else "Physics",
            text=(
                "Abstract\n"
                + (
                    "vision transformer image attention encoder"
                    if index < 10
                    else "graph operator manifold equation dynamics"
                )
                + "\n\nIntroduction\nMore text.\n"
            ),
        )
        for index in range(20)
    ]
    documents[3] = _document(
        tmp_path,
        paper_id="doc-03",
        category="Computer Science",
        text="No explicit abstract heading here.",
        extraction_source="abstract_fallback",
    )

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
                [float(index), 0.0, 0.0, 0.0] if index < 10 else [0.0, float(index), 0.0, 0.0]
                for index in range(len(docs))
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
                    "dimensions": 4,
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
    client = _FakeKeywordClient()

    result = run_genre_tree_analysis(
        manifest_path=tmp_path / "manifest.toml",
        embedding_config=EmbeddingClientConfig(
            base_url="https://example.test/v1",
            model="text-embedding-3-small",
            api_key="secret",
        ),
        genre_config=GenreLabelClientConfig(model="gpt-4o-mini", api_key="secret"),
        output_root=tmp_path / "artifacts",
        paper_keyword_batch_size=25,
        client=client,
    )

    assert len(client.paper_calls) == 1
    assert len(client.node_calls) == result.genre_tree["tree_level_count"]
    assert result.output_dir == tmp_path / "artifacts"
    assert result.genre_folder_dir == result.output_dir / "genre_folders"
    assert (result.output_dir / "documents.jsonl").exists()
    assert (result.output_dir / "embeddings.npy").exists()
    assert (result.output_dir / "embeddings.metadata.json").exists()
    assert (result.output_dir / "paper_keywords.json").exists()
    assert (result.output_dir / "genre_tree.json").exists()
    assert (result.output_dir / "genre_tree.md").exists()
    assert result.genre_folder_dir.exists()
    assert (result.genre_folder_dir / "README.md").exists()
    assert (result.genre_folder_dir / "tree.txt").exists()

    paper_keywords_payload = json.loads(
        (result.output_dir / "paper_keywords.json").read_text(encoding="utf-8")
    )
    paper_keywords_by_id = {
        item["paper_id"]: item for item in paper_keywords_payload["papers"]
    }
    assert paper_keywords_by_id["doc-03"]["source_kind"] == "title_fallback"

    rendered = (result.output_dir / "genre_tree.md").read_text(encoding="utf-8")
    assert "Source keyword counts" in rendered
    assert "Flat Cluster" in rendered
    assert "Branch N" not in rendered
    folder_tree = (result.genre_folder_dir / "tree.txt").read_text(encoding="utf-8")
    assert "genre_folders/" in folder_tree
    assert "papers/" in folder_tree
    assert ".md" in folder_tree

    leaf_nodes = _leaf_nodes(result.genre_tree["tree"])
    assert len(leaf_nodes) == result.agglomerative_run.non_noise_cluster_count
    assert all(node["node_type"] == "cluster" for node in leaf_nodes)
    assert all(node.get("genre_keywords") for node in _all_nodes(result.genre_tree["tree"]))

    paper_files = sorted(result.genre_folder_dir.glob("**/papers/*.md"))
    assert paper_files
    paper_file_text = paper_files[0].read_text(encoding="utf-8")
    assert "Paper ID:" in paper_file_text
    assert "Paper keywords:" in paper_file_text


def _leaf_nodes(node: dict[str, object]) -> list[dict[str, object]]:
    if not node["children"]:
        return [node]
    leaves: list[dict[str, object]] = []
    for child in node["children"]:
        leaves.extend(_leaf_nodes(child))
    return leaves


def _all_nodes(node: dict[str, object]) -> list[dict[str, object]]:
    nodes = [node]
    for child in node["children"]:
        nodes.extend(_all_nodes(child))
    return nodes
