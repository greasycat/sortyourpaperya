from __future__ import annotations

import json
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI
from scipy.cluster.hierarchy import linkage as scipy_linkage
from scipy.cluster.hierarchy import to_tree

from .clustering import run_current_best_agglomerative
from .dataset import DEFAULT_MAX_EMBEDDING_CHARS, build_analysis_corpus
from .embeddings import embed_documents
from .models import (
    AnalysisDocument,
    ClusteringRunResult,
    EmbeddingArtifacts,
    EmbeddingClientConfig,
    GenreLabelClientConfig,
)

DEFAULT_GENRE_MODEL = "gpt-4o-mini"
DEFAULT_PAPER_KEYWORD_BATCH_SIZE = 20
MAX_SAMPLE_TITLES = 5
MAX_NODE_KEYWORD_INPUTS = 40
MAX_MARKDOWN_KEYWORD_COUNTS = 10

_ABSTRACT_HEADING_RE = re.compile(r"^\s*abstract\s*[:.]?\s*$", re.IGNORECASE)
_ABSTRACT_INLINE_RE = re.compile(r"^\s*abstract\s*[:.\-]?\s+(?P<body>.+)$", re.IGNORECASE)
_SECTION_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*)?\s*"
    r"(?:introduction|keywords|index terms|related work|background|method(?:s)?|"
    r"materials?|results?|discussion|experiments?|evaluation|conclusion|references)\s*[:.]?\s*$",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class PaperKeywordRecord:
    paper_id: str
    title: str
    source_kind: str
    keywords: list[str]

    def to_record(self) -> dict[str, object]:
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "source_kind": self.source_kind,
            "keywords": self.keywords,
        }


@dataclass(slots=True)
class GenreTreeRunResult:
    output_dir: Path
    genre_folder_dir: Path
    documents: list[AnalysisDocument]
    embeddings: EmbeddingArtifacts
    agglomerative_run: ClusteringRunResult
    paper_keywords: list[PaperKeywordRecord]
    genre_tree: dict[str, object]


def run_genre_tree_analysis(
    *,
    manifest_path: Path,
    embedding_config: EmbeddingClientConfig,
    genre_config: GenreLabelClientConfig,
    cache_root: Path | None = None,
    output_root: Path | None = None,
    force_download: bool = False,
    max_embedding_chars: int = DEFAULT_MAX_EMBEDDING_CHARS,
    paper_keyword_batch_size: int = DEFAULT_PAPER_KEYWORD_BATCH_SIZE,
    title: str | None = None,
    client: OpenAI | None = None,
) -> GenreTreeRunResult:
    if paper_keyword_batch_size < 1:
        raise ValueError("paper_keyword_batch_size must be at least 1")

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
    agglomerative_run, transform_spaces = run_current_best_agglomerative(
        embeddings.matrix,
        [document.category for document in documents],
    )
    transform_space = transform_spaces[agglomerative_run.transform_name]
    active_client = client or _build_client(genre_config)

    paper_keywords = extract_paper_keywords(
        documents,
        config=genre_config,
        batch_size=paper_keyword_batch_size,
        client=active_client,
    )
    paper_keywords_by_id = {
        record.paper_id: record.keywords for record in paper_keywords
    }

    genre_tree = build_keyword_genre_tree(
        documents=documents,
        transformed_embeddings=transform_space.embeddings,
        agglomerative_run=agglomerative_run,
        distance_metric=transform_space.distance_metric,
    )
    annotate_keyword_genre_tree(
        genre_tree["tree"],
        paper_keywords_by_id=paper_keywords_by_id,
        genre_config=genre_config,
        client=active_client,
    )
    genre_tree["keyword_generation"] = {
        "model": genre_config.model,
        "paper_keyword_batch_size": int(paper_keyword_batch_size),
    }

    _write_json(
        output_dir / "paper_keywords.json",
        {
            "model": genre_config.model,
            "papers": [record.to_record() for record in paper_keywords],
        },
    )
    _write_json(output_dir / "genre_tree.json", genre_tree)
    write_genre_tree_text(
        output_dir / "genre_tree.md",
        genre_tree,
        title=title or f"{manifest_path.stem} genre tree",
    )
    genre_folder_dir = output_dir / "genre_folders"
    write_genre_folder_tree(
        genre_folder_dir,
        genre_tree,
        documents=documents,
        paper_keywords=paper_keywords,
        title=title or f"{manifest_path.stem} genre folders",
    )

    return GenreTreeRunResult(
        output_dir=output_dir,
        genre_folder_dir=genre_folder_dir,
        documents=documents,
        embeddings=embeddings,
        agglomerative_run=agglomerative_run,
        paper_keywords=paper_keywords,
        genre_tree=genre_tree,
    )


def extract_paper_keywords(
    documents: list[AnalysisDocument],
    *,
    config: GenreLabelClientConfig,
    batch_size: int = DEFAULT_PAPER_KEYWORD_BATCH_SIZE,
    client: OpenAI | None = None,
) -> list[PaperKeywordRecord]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    requests = [_paper_keyword_request(document) for document in documents]
    active_client = client or _build_client(config)
    records_by_paper_id: dict[str, PaperKeywordRecord] = {}

    for start in range(0, len(requests), batch_size):
        batch = requests[start : start + batch_size]
        for record in _request_paper_keywords(
            active_client,
            config=config,
            batch=batch,
        ):
            records_by_paper_id[record.paper_id] = record

    return [records_by_paper_id[document.paper_id] for document in documents]


def build_keyword_genre_tree(
    *,
    documents: list[AnalysisDocument],
    transformed_embeddings: np.ndarray,
    agglomerative_run: ClusteringRunResult,
    distance_metric: str,
) -> dict[str, object]:
    label_to_indices: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(agglomerative_run.labels):
        label_to_indices[int(label)].append(index)

    cluster_leaf_sets = {
        frozenset(indices): label for label, indices in label_to_indices.items()
    }
    linkage_name = str(agglomerative_run.params.get("linkage", "average"))
    linkage_metric = "euclidean" if linkage_name == "ward" else distance_metric
    linkage_matrix = scipy_linkage(
        transformed_embeddings,
        method=linkage_name,
        metric=linkage_metric,
        optimal_ordering=True,
    )
    root = to_tree(linkage_matrix)
    tree, _ = _build_keyword_tree_node(
        root,
        documents=documents,
        transformed_embeddings=transformed_embeddings,
        cluster_leaf_sets=cluster_leaf_sets,
        label_by_index={index: int(label) for index, label in enumerate(agglomerative_run.labels)},
    )
    max_tree_level = _assign_tree_levels(tree)
    return {
        "run": {
            "method": agglomerative_run.method,
            "method_family": agglomerative_run.method_family,
            "transform_name": agglomerative_run.transform_name,
            "params": agglomerative_run.params,
            "ari": agglomerative_run.ari,
            "nmi": agglomerative_run.nmi,
            "cluster_count": agglomerative_run.cluster_count,
            "cluster_count_excluding_noise": agglomerative_run.cluster_count_excluding_noise,
            "non_noise_cluster_count": agglomerative_run.non_noise_cluster_count,
            "noise_fraction": agglomerative_run.noise_fraction,
        },
        "tree_source": {
            "linkage": linkage_name,
            "metric": linkage_metric,
        },
        "tree_level_count": int(max_tree_level),
        "tree": tree,
    }


def annotate_keyword_genre_tree(
    root: dict[str, object],
    *,
    paper_keywords_by_id: dict[str, list[str]],
    genre_config: GenreLabelClientConfig,
    client: OpenAI | None = None,
) -> None:
    active_client = client or _build_client(genre_config)
    nodes_by_level = collect_nodes_by_tree_level(root)

    for tree_level in sorted(nodes_by_level):
        batch_nodes = nodes_by_level[tree_level]
        batch_payload: list[dict[str, object]] = []
        for node in batch_nodes:
            keyword_counts = _node_input_keyword_counts(
                node,
                paper_keywords_by_id=paper_keywords_by_id,
            )
            if not keyword_counts:
                raise ValueError(
                    f"keyword genre node {node['node_id']} had no source keywords"
                )
            node["keyword_source_counts"] = {
                keyword: int(count)
                for keyword, count in sorted(
                    keyword_counts.items(),
                    key=lambda item: (-item[1], item[0]),
                )
            }
            batch_payload.append(
                {
                    "node_id": str(node["node_id"]),
                    "node_type": str(node["node_type"]),
                    "tree_level": int(tree_level),
                    "paper_count": int(node["paper_count"]),
                    "child_node_ids": [str(child["node_id"]) for child in node["children"]],
                    "ranked_keywords": [
                        {"keyword": keyword, "count": int(count)}
                        for keyword, count in sorted(
                            keyword_counts.items(),
                            key=lambda item: (-item[1], item[0]),
                        )[:MAX_NODE_KEYWORD_INPUTS]
                    ],
                }
            )

        keywords_by_node_id = _request_node_keywords(
            active_client,
            config=genre_config,
            tree_level=tree_level,
            batch=batch_payload,
        )
        for node in batch_nodes:
            node["genre_keywords"] = keywords_by_node_id[str(node["node_id"])]


def collect_nodes_by_tree_level(root: dict[str, object]) -> dict[int, list[dict[str, object]]]:
    nodes_by_level: dict[int, list[dict[str, object]]] = defaultdict(list)
    _collect_nodes_by_tree_level(root, nodes_by_level)
    return dict(nodes_by_level)


def render_genre_tree_text(
    genre_tree: dict[str, object],
    *,
    title: str,
) -> str:
    run = genre_tree["run"]
    keyword_generation = genre_tree.get("keyword_generation", {})
    lines = [
        f"# {title}",
        f"- Method: {run['method']}",
        f"- Transform: {run['transform_name']}",
        f"- Family: {run['method_family']}",
        f"- Params: {json.dumps(run['params'], sort_keys=True)}",
        f"- Flat clusters: {run['non_noise_cluster_count']}",
        f"- Keyword model: {keyword_generation.get('model', DEFAULT_GENRE_MODEL)}",
        f"- Paper keyword batch size: {keyword_generation.get('paper_keyword_batch_size', DEFAULT_PAPER_KEYWORD_BATCH_SIZE)}",
        f"- Tree levels: {genre_tree.get('tree_level_count', 0)}",
        "",
        "## Genre Tree",
    ]
    _append_genre_tree_lines(lines, genre_tree["tree"], depth=0)
    return "\n".join(lines) + "\n"


def write_genre_tree_text(
    path: Path,
    genre_tree: dict[str, object],
    *,
    title: str,
) -> None:
    path.write_text(
        render_genre_tree_text(genre_tree, title=title),
        encoding="utf-8",
    )


def write_genre_folder_tree(
    base_dir: Path,
    genre_tree: dict[str, object],
    *,
    documents: list[AnalysisDocument],
    paper_keywords: list[PaperKeywordRecord],
    title: str,
) -> None:
    if base_dir.exists():
        shutil.rmtree(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    documents_by_id = {document.paper_id: document for document in documents}
    paper_keywords_by_id = {record.paper_id: record for record in paper_keywords}
    tree_lines = [
        f"{base_dir.name}/",
        "  README.md",
    ]
    _write_root_folder_readme(base_dir / "README.md", genre_tree=genre_tree, title=title)
    root_node = genre_tree["tree"]
    for index, child in enumerate(root_node.get("children", []), start=1):
        child_lines = _write_genre_folder_node(
            child,
            parent_dir=base_dir,
            sibling_index=index,
            documents_by_id=documents_by_id,
            paper_keywords_by_id=paper_keywords_by_id,
        )
        tree_lines.extend(["  " + line for line in child_lines])
    (base_dir / "tree.txt").write_text("\n".join(tree_lines) + "\n", encoding="utf-8")


def _write_root_folder_readme(
    path: Path,
    *,
    genre_tree: dict[str, object],
    title: str,
) -> None:
    root = genre_tree["tree"]
    run = genre_tree["run"]
    lines = [
        f"# {title}",
        "",
        f"- Root keywords: {', '.join(root.get('genre_keywords', []))}",
        f"- Tree level: {int(root.get('tree_level', 0))}",
        f"- Paper count: {int(root.get('paper_count', 0))}",
        f"- Method: {run['method']}",
        f"- Transform: {run['transform_name']}",
        f"- Flat clusters: {run['non_noise_cluster_count']}",
        "",
        "## Child Genres",
    ]
    for child in root.get("children", []):
        lines.append(
            f"- {_node_folder_label(child)} "
            f"({int(child.get('paper_count', 0))} papers)"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_genre_folder_node(
    node: dict[str, object],
    *,
    parent_dir: Path,
    sibling_index: int,
    documents_by_id: dict[str, AnalysisDocument],
    paper_keywords_by_id: dict[str, PaperKeywordRecord],
) -> list[str]:
    folder_name = f"{sibling_index:02d}-{_slugify_folder_name(_node_folder_label(node))}"
    node_dir = parent_dir / folder_name
    node_dir.mkdir(parents=True, exist_ok=True)
    _write_genre_node_readme(
        node_dir / "README.md",
        node=node,
        folder_name=folder_name,
    )

    tree_lines = [
        f"{folder_name}/",
        "  README.md",
    ]
    if node["children"]:
        for child_index, child in enumerate(node["children"], start=1):
            child_lines = _write_genre_folder_node(
                child,
                parent_dir=node_dir,
                sibling_index=child_index,
                documents_by_id=documents_by_id,
                paper_keywords_by_id=paper_keywords_by_id,
            )
            tree_lines.extend(["  " + line for line in child_lines])
    else:
        papers_dir = node_dir / "papers"
        papers_dir.mkdir(exist_ok=True)
        tree_lines.append("  papers/")
        for paper_index, paper_id in enumerate(node.get("paper_ids", []), start=1):
            paper_document = documents_by_id[str(paper_id)]
            paper_record = paper_keywords_by_id.get(str(paper_id))
            paper_filename = (
                f"{paper_index:02d}-"
                f"{_slugify_folder_name(paper_document.title, max_length=48)}.md"
            )
            (papers_dir / paper_filename).write_text(
                _render_leaf_paper_file(
                    paper_document,
                    paper_record=paper_record,
                ),
                encoding="utf-8",
            )
            tree_lines.append(f"    {paper_filename}")
    return tree_lines


def _write_genre_node_readme(
    path: Path,
    *,
    node: dict[str, object],
    folder_name: str,
) -> None:
    lines = [
        f"# {_node_folder_label(node)}",
        "",
        f"- Folder: `{folder_name}`",
        f"- Node ID: `{node['node_id']}`",
        f"- Node type: `{node['node_type']}`",
        f"- Tree level: {int(node['tree_level'])}",
        f"- Paper count: {int(node['paper_count'])}",
    ]
    if node["node_type"] == "cluster":
        lines.append(f"- Flat cluster label: {int(node['flat_cluster_label'])}")
    keyword_counts = list(node.get("keyword_source_counts", {}).items())[:MAX_MARKDOWN_KEYWORD_COUNTS]
    if keyword_counts:
        lines.append("")
        lines.append("## Source Keyword Counts")
        for keyword, count in keyword_counts:
            lines.append(f"- {keyword}: {count}")
    titles = list(node.get("representative_titles", []))
    if titles:
        lines.append("")
        lines.append("## Representative Titles")
        for title in titles:
            lines.append(f"- {title}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render_leaf_paper_file(
    document: AnalysisDocument,
    *,
    paper_record: PaperKeywordRecord | None,
) -> str:
    lines = [
        f"# {document.title}",
        "",
        f"- Paper ID: `{document.paper_id}`",
        f"- arXiv ID: `{document.arxiv_id}`",
        f"- Category: {document.category}",
        f"- Subcategory: {document.subcategory}",
        f"- Keyword source: {paper_record.source_kind if paper_record else 'unknown'}",
    ]
    keywords = paper_record.keywords if paper_record is not None else []
    if keywords:
        lines.append(f"- Paper keywords: {', '.join(keywords)}")
    return "\n".join(lines) + "\n"


def extract_abstract_text(value: str) -> str | None:
    if not value.strip():
        return None

    lines = [line.strip() for line in value.splitlines()]
    for index, line in enumerate(lines):
        if not line:
            continue

        inline_match = _ABSTRACT_INLINE_RE.match(line)
        if inline_match is not None:
            abstract = _consume_abstract_lines(
                [inline_match.group("body").strip(), *lines[index + 1 :]]
            )
            if abstract is not None:
                return abstract

        if _ABSTRACT_HEADING_RE.match(line):
            abstract = _consume_abstract_lines(lines[index + 1 :])
            if abstract is not None:
                return abstract

    return None


def _paper_keyword_request(document: AnalysisDocument) -> dict[str, str]:
    abstract_text = (
        extract_abstract_text(document.embedding_body)
        if document.extraction_source == "pdf"
        else None
    )
    if abstract_text:
        return {
            "paper_id": document.paper_id,
            "title": document.title,
            "source_kind": "pdf_abstract",
            "text": abstract_text,
        }
    return {
        "paper_id": document.paper_id,
        "title": document.title,
        "source_kind": "title_fallback",
        "text": document.title,
    }


def _request_paper_keywords(
    client: OpenAI,
    *,
    config: GenreLabelClientConfig,
    batch: list[dict[str, str]],
) -> list[PaperKeywordRecord]:
    completion = client.chat.completions.create(
        model=config.model,
        temperature=config.temperature,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You extract concise topical keywords from academic paper abstracts. "
                    "Return JSON with a top-level `papers` array. "
                    "Each paper entry must contain `paper_id` and `keywords`. "
                    "Keywords must be short noun phrases, deduplicated, and specific. "
                    "Prefer fewer keywords over many, but never return an empty list. "
                    "Only use evidence present in the provided text."
                ),
            },
            {
                "role": "user",
                "content": "Paper batch JSON:\n"
                + json.dumps({"papers": batch}, indent=2, sort_keys=True),
            },
        ],
    )
    content = completion.choices[0].message.content
    if not content:
        raise ValueError("paper keyword completion returned no content")

    payload = json.loads(content)
    papers = payload.get("papers")
    if not isinstance(papers, list):
        raise ValueError("paper keyword response was missing a `papers` array")

    expected_ids = {str(item["paper_id"]) for item in batch}
    seen_ids: set[str] = set()
    records_by_paper_id: dict[str, PaperKeywordRecord] = {}
    batch_by_id = {str(item["paper_id"]): item for item in batch}
    for raw_paper in papers:
        if not isinstance(raw_paper, dict):
            raise ValueError("paper keyword entry was not an object")
        paper_id = str(raw_paper.get("paper_id", "")).strip()
        if not paper_id:
            raise ValueError("paper keyword entry was missing `paper_id`")
        if paper_id not in batch_by_id:
            raise ValueError(f"paper keyword response included unknown paper ID {paper_id}")
        if paper_id in seen_ids:
            raise ValueError(f"paper keyword response duplicated paper ID {paper_id}")
        keywords = _normalize_keywords(raw_paper.get("keywords"))
        if not keywords:
            raise ValueError(f"paper keyword entry for {paper_id} was empty")
        seen_ids.add(paper_id)
        source_item = batch_by_id[paper_id]
        records_by_paper_id[paper_id] = PaperKeywordRecord(
            paper_id=paper_id,
            title=str(source_item["title"]),
            source_kind=str(source_item["source_kind"]),
            keywords=keywords,
        )

    missing_ids = sorted(expected_ids - seen_ids)
    if missing_ids:
        raise ValueError(
            "paper keyword response did not match the batch "
            f"(missing={missing_ids})"
        )
    return [records_by_paper_id[str(item["paper_id"])] for item in batch]


def _request_node_keywords(
    client: OpenAI,
    *,
    config: GenreLabelClientConfig,
    tree_level: int,
    batch: list[dict[str, object]],
) -> dict[str, list[str]]:
    completion = client.chat.completions.create(
        model=config.model,
        temperature=config.temperature,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You generalize ranked keyword sets for academic paper hierarchy nodes. "
                    "Return JSON with a top-level `nodes` array. "
                    "Each node entry must contain `node_id` and `genre_keywords`. "
                    "Produce the shortest keyword list that still captures the node. "
                    "Use concise technical noun phrases, not sentences. "
                    "Every node must receive at least one keyword."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Summarize the keyword sets for tree level {tree_level}.\n\n"
                    "Node batch JSON:\n"
                    + json.dumps({"nodes": batch}, indent=2, sort_keys=True)
                ),
            },
        ],
    )
    content = completion.choices[0].message.content
    if not content:
        raise ValueError("node keyword completion returned no content")

    payload = json.loads(content)
    nodes = payload.get("nodes")
    if not isinstance(nodes, list):
        raise ValueError("node keyword response was missing a `nodes` array")

    expected_ids = {str(node["node_id"]) for node in batch}
    seen_ids: set[str] = set()
    keywords_by_node_id: dict[str, list[str]] = {}
    for raw_node in nodes:
        if not isinstance(raw_node, dict):
            raise ValueError("node keyword entry was not an object")
        node_id = str(raw_node.get("node_id", "")).strip()
        if not node_id:
            raise ValueError("node keyword entry was missing `node_id`")
        if node_id not in expected_ids:
            raise ValueError(f"node keyword response included unknown node ID {node_id}")
        if node_id in seen_ids:
            raise ValueError(f"node keyword response duplicated node ID {node_id}")
        keywords = _normalize_keywords(raw_node.get("genre_keywords"))
        if not keywords:
            raise ValueError(f"node keyword entry for {node_id} was empty")
        seen_ids.add(node_id)
        keywords_by_node_id[node_id] = keywords

    missing_ids = sorted(expected_ids - seen_ids)
    if missing_ids:
        raise ValueError(
            "node keyword response did not match the batch "
            f"(missing={missing_ids})"
        )
    return keywords_by_node_id


def _build_client(config: GenreLabelClientConfig) -> OpenAI:
    return OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=config.timeout_seconds,
        max_retries=config.max_retries,
    )


def _build_keyword_tree_node(
    node: object,
    *,
    documents: list[AnalysisDocument],
    transformed_embeddings: np.ndarray,
    cluster_leaf_sets: dict[frozenset[int], int],
    label_by_index: dict[int, int],
) -> tuple[dict[str, object], frozenset[int]]:
    if bool(node.is_leaf()):
        leaf_ids = frozenset({int(node.id)})
        cluster_label = int(cluster_leaf_sets.get(leaf_ids, label_by_index[int(node.id)]))
        return (
            _cluster_keyword_node(
                cluster_label=cluster_label,
                leaf_indices=sorted(leaf_ids),
                merge_height=float(getattr(node, "dist", 0.0) or 0.0),
                documents=documents,
                transformed_embeddings=transformed_embeddings,
            ),
            leaf_ids,
        )

    left_child, left_leaf_ids = _build_keyword_tree_node(
        node.left,
        documents=documents,
        transformed_embeddings=transformed_embeddings,
        cluster_leaf_sets=cluster_leaf_sets,
        label_by_index=label_by_index,
    )
    right_child, right_leaf_ids = _build_keyword_tree_node(
        node.right,
        documents=documents,
        transformed_embeddings=transformed_embeddings,
        cluster_leaf_sets=cluster_leaf_sets,
        label_by_index=label_by_index,
    )
    leaf_ids = left_leaf_ids | right_leaf_ids
    if leaf_ids in cluster_leaf_sets:
        return (
            _cluster_keyword_node(
                cluster_label=int(cluster_leaf_sets[leaf_ids]),
                leaf_indices=sorted(leaf_ids),
                merge_height=float(node.dist),
                documents=documents,
                transformed_embeddings=transformed_embeddings,
            ),
            leaf_ids,
        )

    children = [left_child, right_child]
    children.sort(key=_genre_tree_child_sort_key)
    leaf_indices = sorted(leaf_ids)
    return (
        {
            "node_id": f"merge-{int(node.id)}",
            "node_type": "merge",
            "merge_height": float(node.dist),
            "paper_count": len(leaf_indices),
            "paper_ids": _paper_ids_for_indices(leaf_indices, documents=documents),
            "representative_titles": _select_representative_titles(
                leaf_indices,
                documents=documents,
                transformed_embeddings=transformed_embeddings,
            ),
            "children": children,
        },
        leaf_ids,
    )


def _cluster_keyword_node(
    *,
    cluster_label: int,
    leaf_indices: list[int],
    merge_height: float,
    documents: list[AnalysisDocument],
    transformed_embeddings: np.ndarray,
) -> dict[str, object]:
    return {
        "node_id": f"cluster-{cluster_label}",
        "node_type": "cluster",
        "flat_cluster_label": int(cluster_label),
        "merge_height": float(merge_height),
        "paper_count": len(leaf_indices),
        "paper_ids": _paper_ids_for_indices(leaf_indices, documents=documents),
        "representative_titles": _select_representative_titles(
            leaf_indices,
            documents=documents,
            transformed_embeddings=transformed_embeddings,
        ),
        "children": [],
    }


def _paper_ids_for_indices(
    indices: list[int],
    *,
    documents: list[AnalysisDocument],
) -> list[str]:
    items = sorted(
        (
            documents[index].title.lower(),
            documents[index].paper_id,
        )
        for index in indices
    )
    return [paper_id for _, paper_id in items]


def _assign_tree_levels(node: dict[str, object]) -> int:
    if not node["children"]:
        node["tree_level"] = 1
        return 1

    child_levels = [_assign_tree_levels(child) for child in node["children"]]
    node["tree_level"] = 1 + max(child_levels)
    return int(node["tree_level"])


def _collect_nodes_by_tree_level(
    node: dict[str, object],
    nodes_by_level: dict[int, list[dict[str, object]]],
) -> None:
    nodes_by_level[int(node["tree_level"])].append(node)
    for child in node["children"]:
        _collect_nodes_by_tree_level(child, nodes_by_level)


def _node_input_keyword_counts(
    node: dict[str, object],
    *,
    paper_keywords_by_id: dict[str, list[str]],
) -> Counter[str]:
    if node["node_type"] == "cluster":
        counts: Counter[str] = Counter()
        for paper_id in node["paper_ids"]:
            counts.update(paper_keywords_by_id.get(str(paper_id), []))
        return counts

    counts = Counter()
    for child in node["children"]:
        counts.update(list(child.get("genre_keywords", [])))
    return counts


def _consume_abstract_lines(lines: list[str]) -> str | None:
    collected: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if collected:
                break
            continue
        if _SECTION_HEADING_RE.match(stripped):
            break
        collected.append(stripped)

    if not collected:
        return None

    abstract = _normalize_text(" ".join(collected))
    return abstract if abstract else None


def _normalize_text(value: str) -> str:
    return _WHITESPACE_RE.sub(" ", value).strip()


def _normalize_keywords(raw_keywords: object) -> list[str]:
    if not isinstance(raw_keywords, list):
        raise ValueError("keyword payload was not a list")
    seen: set[str] = set()
    keywords: list[str] = []
    for item in raw_keywords:
        keyword = _normalize_text(str(item).lower())
        if not keyword or keyword in seen:
            continue
        seen.add(keyword)
        keywords.append(keyword)
    return keywords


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


def _genre_tree_child_sort_key(node: dict[str, object]) -> tuple[int, str]:
    return (
        -int(node["paper_count"]),
        str(node["node_id"]),
    )


def _append_genre_tree_lines(
    lines: list[str],
    node: dict[str, object],
    *,
    depth: int,
) -> None:
    prefix = "  " * depth + "- "
    node_kind = (
        f"Flat Cluster {node['flat_cluster_label']}"
        if node["node_type"] == "cluster"
        else "Merge"
    )
    lines.append(
        prefix
        + f"{', '.join(node['genre_keywords'])} | {node_kind} | Tree level {int(node['tree_level'])} | {int(node['paper_count'])} papers"
    )

    keyword_counts = list(node.get("keyword_source_counts", {}).items())[:MAX_MARKDOWN_KEYWORD_COUNTS]
    if keyword_counts:
        lines.append(
            "  " * (depth + 1)
            + "- Source keyword counts: "
            + ", ".join(f"{keyword} ({count})" for keyword, count in keyword_counts)
        )

    sample_titles = list(node.get("representative_titles", []))
    if sample_titles:
        lines.append("  " * (depth + 1) + "- Representative titles")
        for title in sample_titles:
            lines.append("  " * (depth + 2) + f"- {title}")

    for child in node["children"]:
        _append_genre_tree_lines(lines, child, depth=depth + 1)


def _node_folder_label(node: dict[str, object]) -> str:
    return ", ".join(node.get("genre_keywords", [])) or str(node["node_id"])


def _slugify_folder_name(value: str, *, max_length: int = 64) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    if not slug:
        slug = "genre"
    return slug[:max_length].rstrip("-") or "genre"


def _write_documents(path: Path, documents: list[AnalysisDocument]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(document.to_record(), sort_keys=True))
            handle.write("\n")


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
