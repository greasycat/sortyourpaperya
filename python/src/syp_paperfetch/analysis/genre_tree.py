from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

from .clustering import run_current_best_agglomerative
from .dataset import DEFAULT_MAX_EMBEDDING_CHARS, build_analysis_corpus
from .embeddings import embed_documents
from .models import (
    AnalysisDocument,
    ClusteringRunResult,
    EmbeddingArtifacts,
    EmbeddingClientConfig,
    GenreLabelClientConfig,
    LdaTopicResult,
)
from .topics import annotate_clusters_with_topics, fit_lda_topics
from .visualization import build_agglomerative_hierarchy_view, build_winner_record

DEFAULT_GENRE_LEVELS = 3
DEFAULT_GENRE_MODEL = "gpt-4o-mini"
MAX_SAMPLE_TITLES = 5


@dataclass(slots=True)
class GenreTreeRunResult:
    output_dir: Path
    documents: list[AnalysisDocument]
    embeddings: EmbeddingArtifacts
    lda_topics: LdaTopicResult
    agglomerative_run: ClusteringRunResult
    hierarchy_view: dict[str, object]


def run_genre_tree_analysis(
    *,
    manifest_path: Path,
    embedding_config: EmbeddingClientConfig,
    genre_config: GenreLabelClientConfig,
    cache_root: Path | None = None,
    output_root: Path | None = None,
    force_download: bool = False,
    max_embedding_chars: int = DEFAULT_MAX_EMBEDDING_CHARS,
    lda_topics: int = 4,
    genre_levels: int = DEFAULT_GENRE_LEVELS,
    title: str | None = None,
    client: OpenAI | None = None,
) -> GenreTreeRunResult:
    if genre_levels < 1:
        raise ValueError("genre_levels must be at least 1")

    _, report, documents = build_analysis_corpus(
        manifest_path,
        cache_root=cache_root,
        force_download=force_download,
        max_embedding_chars=max_embedding_chars,
    )
    output_dir = (
        output_root
        if output_root is not None
        else report.cache_dir / "analysis" / embedding_config.cache_key
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    _write_documents(output_dir / "documents.jsonl", documents)
    embeddings = embed_documents(documents, config=embedding_config, cache_dir=output_dir)
    lda_result = fit_lda_topics(documents, n_topics=lda_topics)
    agglomerative_run, transform_spaces = run_current_best_agglomerative(
        embeddings.matrix,
        [document.category for document in documents],
    )
    annotate_clusters_with_topics([agglomerative_run], documents=documents, lda_result=lda_result)

    agglomerative_winner = build_winner_record(
        winner_name="Genre Tree Agglomerative Run",
        run=agglomerative_run,
        documents=documents,
        lda_result=lda_result,
    )
    transform_space = transform_spaces[agglomerative_run.transform_name]
    hierarchy_view = build_agglomerative_hierarchy_view(
        agglomerative_winner=agglomerative_winner,
        documents=documents,
        lda_result=lda_result,
        transformed_embeddings=transform_space.embeddings,
        distance_metric=transform_space.distance_metric,
    )
    annotate_genre_tree(
        hierarchy_view,
        documents=documents,
        transformed_embeddings=transform_space.embeddings,
        genre_config=genre_config,
        genre_levels=genre_levels,
        client=client,
    )
    hierarchy_view["genre_annotation"] = {
        "levels": int(genre_levels),
        "model": genre_config.model,
    }

    _write_lda_topics(output_dir / "lda_topics.json", lda_result, documents)
    write_genre_tree_text(
        output_dir / "genre_tree.md",
        hierarchy_view,
        title=title or f"{manifest_path.stem} genre tree",
    )

    return GenreTreeRunResult(
        output_dir=output_dir,
        documents=documents,
        embeddings=embeddings,
        lda_topics=lda_result,
        agglomerative_run=agglomerative_run,
        hierarchy_view=hierarchy_view,
    )


def annotate_genre_tree(
    hierarchy_view: dict[str, object],
    *,
    documents: list[AnalysisDocument],
    transformed_embeddings: np.ndarray,
    genre_config: GenreLabelClientConfig,
    genre_levels: int = DEFAULT_GENRE_LEVELS,
    client: OpenAI | None = None,
) -> None:
    if genre_levels < 1:
        return

    paper_index_by_id = {
        document.paper_id: index for index, document in enumerate(documents)
    }
    raw_tree = hierarchy_view["tree"]
    genre_tree = build_visible_genre_tree(
        raw_tree,
        documents=documents,
        transformed_embeddings=transformed_embeddings,
        paper_index_by_id=paper_index_by_id,
        max_level=genre_levels,
    )
    hierarchy_view["genre_tree"] = genre_tree

    visible_nodes = collect_visible_genre_nodes(genre_tree["roots"])
    if not visible_nodes:
        return

    active_client = client or _build_client(genre_config)
    labels_by_node_id = _request_genre_labels(
        active_client,
        config=genre_config,
        genre_tree=genre_tree,
    )
    _apply_genre_labels(genre_tree["roots"], labels_by_node_id)


def build_visible_genre_tree(
    raw_tree: dict[str, object],
    *,
    documents: list[AnalysisDocument],
    transformed_embeddings: np.ndarray,
    paper_index_by_id: dict[str, int],
    max_level: int,
) -> dict[str, object]:
    if raw_tree["node_type"] == "leaf":
        roots = [
            _build_visible_genre_node(
                raw_tree,
                level=1,
                documents=documents,
                transformed_embeddings=transformed_embeddings,
                paper_index_by_id=paper_index_by_id,
                max_level=max_level,
            )
        ]
    else:
        roots = [
            _build_visible_genre_node(
                child,
                level=1,
                documents=documents,
                transformed_embeddings=transformed_embeddings,
                paper_index_by_id=paper_index_by_id,
                max_level=max_level,
            )
            for child in raw_tree["children"]
        ]
    return {
        "max_level": int(max_level),
        "roots": roots,
        "node_count": len(collect_visible_genre_nodes(roots)),
    }


def collect_visible_genre_nodes(roots: list[dict[str, object]]) -> list[dict[str, object]]:
    nodes: list[dict[str, object]] = []
    for root in roots:
        nodes.extend(_collect_visible_genre_nodes(root))
    return nodes


def render_genre_tree_text(
    hierarchy_view: dict[str, object],
    *,
    title: str,
) -> str:
    run = hierarchy_view["run"]
    annotation = hierarchy_view.get("genre_annotation", {})
    genre_tree = hierarchy_view.get("genre_tree")
    if not isinstance(genre_tree, dict):
        raise ValueError("hierarchy view is missing the visible genre tree")

    lines = [
        f"# {title}",
        f"- Method: {run['method']}",
        f"- Transform: {run['transform_name']}",
        f"- Family: {run['method_family']}",
        f"- Params: {json.dumps(run['params'], sort_keys=True)}",
        f"- Flat clusters: {run['non_noise_cluster_count']}",
        f"- Genre levels labeled: {annotation.get('levels', DEFAULT_GENRE_LEVELS)}",
        f"- Genre model: {annotation.get('model', DEFAULT_GENRE_MODEL)}",
        f"- Visible nodes: {genre_tree.get('node_count', 0)}",
        "",
        "## Genre Tree",
    ]

    for root in genre_tree["roots"]:
        _append_genre_tree_lines(lines, root, depth=0)
    return "\n".join(lines) + "\n"


def write_genre_tree_text(
    path: Path,
    hierarchy_view: dict[str, object],
    *,
    title: str,
) -> None:
    path.write_text(
        render_genre_tree_text(hierarchy_view, title=title),
        encoding="utf-8",
    )


def _build_visible_genre_node(
    node: dict[str, object],
    *,
    level: int,
    documents: list[AnalysisDocument],
    transformed_embeddings: np.ndarray,
    paper_index_by_id: dict[str, int],
    max_level: int,
) -> dict[str, object]:
    leaf_indices = _leaf_indices_for_node(node, paper_index_by_id=paper_index_by_id)
    representative_titles = _select_representative_titles(
        leaf_indices,
        documents=documents,
        transformed_embeddings=transformed_embeddings,
    )
    visible_children = (
        [
            _build_visible_genre_node(
                child,
                level=level + 1,
                documents=documents,
                transformed_embeddings=transformed_embeddings,
                paper_index_by_id=paper_index_by_id,
                max_level=max_level,
            )
            for child in node["children"]
        ]
        if node["node_type"] == "branch" and level < max_level
        else []
    )
    visible_node = {
        "node_id": _genre_tree_node_id(node),
        "level": int(level),
        "paper_count": len(leaf_indices),
        "representative_titles": representative_titles,
        "children": visible_children,
    }
    visible_node["child_node_ids"] = [
        str(child["node_id"]) for child in visible_children
    ]
    return visible_node


def _request_genre_labels(
    client: OpenAI,
    *,
    config: GenreLabelClientConfig,
    genre_tree: dict[str, object],
) -> dict[str, dict[str, str]]:
    prompt_payload = {
        "max_level": int(genre_tree["max_level"]),
        "roots": genre_tree["roots"],
    }
    completion = client.chat.completions.create(
        model=config.model,
        temperature=config.temperature,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You label a hierarchy of academic paper clusters. "
                    "Return JSON with a top-level `labels` object keyed by node ID. "
                    "Each node entry must contain `genre_label` and `genre_summary`. "
                    "`genre_label` must be a short noun phrase of 2 to 6 words. "
                    "`genre_summary` must be one concise sentence. "
                    "Label every provided node exactly once."
                ),
            },
            {
                "role": "user",
                "content": (
                    "The tree starts at the first split and stops at the requested level. "
                    "Each node contains its paper count, up to 5 representative paper titles, "
                    "and its visible children.\n\n"
                    "Visible tree JSON:\n"
                    f"{json.dumps(prompt_payload, indent=2, sort_keys=True)}"
                ),
            },
        ],
    )
    content = completion.choices[0].message.content
    if not content:
        raise ValueError("genre label completion returned no content")
    payload = json.loads(content)
    labels = payload.get("labels")
    if not isinstance(labels, dict):
        raise ValueError("genre label response was missing a `labels` object")

    expected_ids = {
        str(node["node_id"])
        for node in collect_visible_genre_nodes(list(genre_tree["roots"]))
    }
    observed_ids = {str(node_id) for node_id in labels}
    missing_ids = sorted(expected_ids - observed_ids)
    unexpected_ids = sorted(observed_ids - expected_ids)
    if missing_ids or unexpected_ids:
        raise ValueError(
            "genre label response did not match the visible tree "
            f"(missing={missing_ids}, unexpected={unexpected_ids})"
        )

    parsed: dict[str, dict[str, str]] = {}
    for node_id, raw_label in labels.items():
        if not isinstance(raw_label, dict):
            raise ValueError(f"genre label entry for {node_id} was not an object")
        genre_label = str(raw_label.get("genre_label", "")).strip()
        genre_summary = str(raw_label.get("genre_summary", "")).strip()
        if not genre_label or not genre_summary:
            raise ValueError(f"genre label entry for {node_id} was incomplete")
        parsed[str(node_id)] = {
            "genre_label": genre_label,
            "genre_summary": genre_summary,
        }
    return parsed


def _apply_genre_labels(
    roots: list[dict[str, object]],
    labels_by_node_id: dict[str, dict[str, str]],
) -> None:
    for node in roots:
        _apply_genre_label(node, labels_by_node_id)


def _apply_genre_label(
    node: dict[str, object],
    labels_by_node_id: dict[str, dict[str, str]],
) -> None:
    label = labels_by_node_id[str(node["node_id"])]
    node["genre_label"] = label["genre_label"]
    node["genre_summary"] = label["genre_summary"]
    for child in node["children"]:
        _apply_genre_label(child, labels_by_node_id)


def _build_client(config: GenreLabelClientConfig) -> OpenAI:
    return OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=config.timeout_seconds,
        max_retries=config.max_retries,
    )


def _genre_tree_node_id(node: dict[str, object]) -> str:
    if node["node_type"] == "leaf":
        return f"leaf-{node['paper_id']}"
    return f"branch-{node['node_id']}"


def _leaf_indices_for_node(
    node: dict[str, object],
    *,
    paper_index_by_id: dict[str, int],
) -> list[int]:
    return [
        paper_index_by_id[leaf["paper_id"]]
        for leaf in _collect_leaves(node)
        if leaf["paper_id"] in paper_index_by_id
    ]


def _collect_leaves(node: dict[str, object]) -> list[dict[str, object]]:
    if node["node_type"] == "leaf":
        return [node]

    leaves: list[dict[str, object]] = []
    for child in node["children"]:
        leaves.extend(_collect_leaves(child))
    return leaves


def _collect_visible_genre_nodes(node: dict[str, object]) -> list[dict[str, object]]:
    nodes = [node]
    for child in node["children"]:
        nodes.extend(_collect_visible_genre_nodes(child))
    return nodes


def _select_representative_titles(
    leaf_indices: list[int],
    *,
    documents: list[AnalysisDocument],
    transformed_embeddings: np.ndarray,
) -> list[str]:
    if not leaf_indices:
        return []

    centroid = transformed_embeddings[leaf_indices].mean(axis=0)
    ranked = sorted(
        (
            float(np.linalg.norm(transformed_embeddings[index] - centroid)),
            documents[index].title.lower(),
            documents[index].paper_id,
            documents[index].title,
        )
        for index in leaf_indices
    )
    return [
        title
        for _, _, _, title in ranked[: min(MAX_SAMPLE_TITLES, len(ranked))]
    ]


def _append_genre_tree_lines(
    lines: list[str],
    node: dict[str, object],
    *,
    depth: int,
) -> None:
    prefix = "  " * depth + "- "
    lines.append(
        prefix
        + f"{node['genre_label']} | Level {int(node['level'])} | {int(node['paper_count'])} papers"
    )
    lines.append("  " * (depth + 1) + f"- Summary: {node['genre_summary']}")

    sample_titles = list(node.get("representative_titles", []))
    if sample_titles:
        lines.append("  " * (depth + 1) + "- Representative titles")
        for title in sample_titles:
            lines.append("  " * (depth + 2) + f"- {title}")

    for child in node["children"]:
        _append_genre_tree_lines(lines, child, depth=depth + 1)


def _write_documents(path: Path, documents: list[AnalysisDocument]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(document.to_record(), sort_keys=True))
            handle.write("\n")


def _write_lda_topics(
    path: Path,
    lda_result: LdaTopicResult,
    documents: list[AnalysisDocument],
) -> None:
    path.write_text(
        json.dumps(lda_result.to_record(documents), indent=2, sort_keys=True),
        encoding="utf-8",
    )
