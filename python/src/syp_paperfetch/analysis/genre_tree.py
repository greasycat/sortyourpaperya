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
MAX_TOPIC_TERMS = 10
MAX_TOPIC_GROUPS = 2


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
        output_dir / "genre_tree.txt",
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
    lda_topics = {
        int(item["topic_id"]): list(item["top_terms"])
        for item in hierarchy_view.get("lda_topics", [])
    }
    active_client = client or _build_client(genre_config)

    root = hierarchy_view["tree"]
    if root["node_type"] == "leaf":
        return

    root["split_level"] = 0
    for child in root["children"]:
        _annotate_branch(
            child,
            level=1,
            documents=documents,
            transformed_embeddings=transformed_embeddings,
            paper_index_by_id=paper_index_by_id,
            lda_topics=lda_topics,
            genre_config=genre_config,
            genre_levels=genre_levels,
            client=active_client,
        )


def render_genre_tree_text(
    hierarchy_view: dict[str, object],
    *,
    title: str,
) -> str:
    run = hierarchy_view["run"]
    annotation = hierarchy_view.get("genre_annotation", {})
    lines = [
        f"# {title}",
        f"- Method: {run['method']}",
        f"- Transform: {run['transform_name']}",
        f"- Family: {run['method_family']}",
        f"- Params: {json.dumps(run['params'], sort_keys=True)}",
        f"- Flat clusters: {run['non_noise_cluster_count']}",
        f"- Genre levels labeled: {annotation.get('levels', DEFAULT_GENRE_LEVELS)}",
        f"- Genre model: {annotation.get('model', DEFAULT_GENRE_MODEL)}",
        "",
        "## Genre Tree",
    ]

    tree = hierarchy_view["tree"]
    if tree["node_type"] == "leaf":
        lines.append(f"- {_format_leaf_line(tree)}")
    else:
        for child in tree["children"]:
            _append_genre_tree_lines(lines, child, depth=0)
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


def _annotate_branch(
    node: dict[str, object],
    *,
    level: int,
    documents: list[AnalysisDocument],
    transformed_embeddings: np.ndarray,
    paper_index_by_id: dict[str, int],
    lda_topics: dict[int, list[str]],
    genre_config: GenreLabelClientConfig,
    genre_levels: int,
    client: OpenAI,
) -> None:
    if node["node_type"] == "leaf":
        return

    leaf_indices = _leaf_indices_for_node(node, paper_index_by_id=paper_index_by_id)
    node["split_level"] = level
    node["representative_titles"] = _select_representative_titles(
        leaf_indices,
        documents=documents,
        transformed_embeddings=transformed_embeddings,
    )
    node["top_topic_terms"] = _node_topic_terms(node, lda_topics=lda_topics)

    if level <= genre_levels:
        genre_label, genre_summary = _request_genre_label(
            client,
            config=genre_config,
            level=level,
            paper_count=int(node["paper_count"]),
            sample_titles=node["representative_titles"],
            topic_terms=node["top_topic_terms"],
        )
        node["genre_label"] = genre_label
        node["genre_summary"] = genre_summary
        node["genre_sample_titles"] = list(node["representative_titles"])

    for child in node["children"]:
        _annotate_branch(
            child,
            level=level + 1,
            documents=documents,
            transformed_embeddings=transformed_embeddings,
            paper_index_by_id=paper_index_by_id,
            lda_topics=lda_topics,
            genre_config=genre_config,
            genre_levels=genre_levels,
            client=client,
        )


def _request_genre_label(
    client: OpenAI,
    *,
    config: GenreLabelClientConfig,
    level: int,
    paper_count: int,
    sample_titles: list[str],
    topic_terms: list[str],
) -> tuple[str, str]:
    topic_text = ", ".join(topic_terms) if topic_terms else "none"
    titles_text = "\n".join(f"- {title}" for title in sample_titles)
    completion = client.chat.completions.create(
        model=config.model,
        temperature=config.temperature,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You label clusters of academic papers. "
                    "Return JSON with keys `genre_label` and `genre_summary`. "
                    "`genre_label` must be a short noun phrase of 2 to 6 words. "
                    "`genre_summary` must be one concise sentence."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Split level: {level}\n"
                    f"Paper count: {paper_count}\n"
                    f"Top topic terms: {topic_text}\n"
                    "Representative paper titles:\n"
                    f"{titles_text}\n\n"
                    "Infer the best genre label for this node."
                ),
            },
        ],
    )
    content = completion.choices[0].message.content
    if not content:
        raise ValueError("genre label completion returned no content")
    payload = json.loads(content)
    genre_label = str(payload["genre_label"]).strip()
    genre_summary = str(payload["genre_summary"]).strip()
    if not genre_label or not genre_summary:
        raise ValueError("genre label response was missing required fields")
    return genre_label, genre_summary


def _build_client(config: GenreLabelClientConfig) -> OpenAI:
    return OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=config.timeout_seconds,
        max_retries=config.max_retries,
    )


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


def _node_topic_terms(
    node: dict[str, object],
    *,
    lda_topics: dict[int, list[str]],
) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    ranked_topics = sorted(
        (
            (int(topic_id), int(count))
            for topic_id, count in node.get("topic_breakdown", {}).items()
        ),
        key=lambda item: (-item[1], item[0]),
    )
    for topic_id, _ in ranked_topics[:MAX_TOPIC_GROUPS]:
        for term in lda_topics.get(topic_id, []):
            if term not in seen:
                terms.append(term)
                seen.add(term)
            if len(terms) >= MAX_TOPIC_TERMS:
                return terms
    return terms


def _append_genre_tree_lines(
    lines: list[str],
    node: dict[str, object],
    *,
    depth: int,
) -> None:
    prefix = "  " * depth + "- "
    if node["node_type"] == "leaf":
        lines.append(prefix + _format_leaf_line(node))
        return

    label = str(node.get("genre_label") or f"Branch N{node['node_id']}")
    topic_terms = ", ".join(node.get("top_topic_terms", [])[:5])
    descriptor = [
        f"Level {int(node.get('split_level', 0))}",
        f"{int(node['paper_count'])} papers",
    ]
    if topic_terms:
        descriptor.append(f"topics: {topic_terms}")
    lines.append(prefix + f"{label} | " + " | ".join(descriptor))

    summary = str(node.get("genre_summary", "")).strip()
    if summary:
        lines.append("  " * (depth + 1) + f"- Summary: {summary}")

    category_summary = _breakdown_summary(node.get("category_breakdown", {}))
    if category_summary:
        lines.append("  " * (depth + 1) + f"- Categories: {category_summary}")

    sample_titles = list(node.get("representative_titles", []))
    if sample_titles:
        lines.append("  " * (depth + 1) + "- Representative titles")
        for title in sample_titles:
            lines.append("  " * (depth + 2) + f"- {title}")

    for child in node["children"]:
        _append_genre_tree_lines(lines, child, depth=depth + 1)


def _format_leaf_line(node: dict[str, object]) -> str:
    return (
        f"{node['title']} | {node['category']} | "
        f"topic {node['dominant_topic']} | {node['arxiv_id']}"
    )


def _breakdown_summary(counts: dict[str, Any]) -> str:
    ranked = sorted(
        ((str(key), int(value)) for key, value in counts.items()),
        key=lambda item: (-item[1], item[0]),
    )
    return ", ".join(f"{name} {count}" for name, count in ranked[:3])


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
