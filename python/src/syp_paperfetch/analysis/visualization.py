from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage as scipy_linkage
from scipy.cluster.hierarchy import to_tree

from .models import AnalysisDocument, ClusteringRunResult, LdaTopicResult


@dataclass(slots=True)
class ClusterRecord:
    label: int
    paper_count: int
    category_breakdown: dict[str, int]
    topic_breakdown: dict[str, int]
    papers: list[dict[str, str]]

    def to_record(self) -> dict[str, object]:
        return {
            "label": self.label,
            "paper_count": self.paper_count,
            "category_breakdown": self.category_breakdown,
            "topic_breakdown": self.topic_breakdown,
            "papers": self.papers,
        }


@dataclass(slots=True)
class HierarchyLeafRecord:
    paper_id: str
    title: str
    category: str
    subcategory: str
    arxiv_id: str
    dominant_topic: int
    final_cluster_label: int

    def to_record(self) -> dict[str, object]:
        return {
            "node_type": "leaf",
            "paper_id": self.paper_id,
            "title": self.title,
            "category": self.category,
            "subcategory": self.subcategory,
            "arxiv_id": self.arxiv_id,
            "dominant_topic": self.dominant_topic,
            "final_cluster_label": self.final_cluster_label,
        }


@dataclass(slots=True)
class HierarchyBranchRecord:
    node_id: int
    paper_count: int
    height: float
    category_breakdown: dict[str, int]
    topic_breakdown: dict[str, int]
    final_cluster_breakdown: dict[str, int]
    flat_cluster_label: int | None
    children: list[dict[str, object]]

    def to_record(self) -> dict[str, object]:
        return {
            "node_type": "branch",
            "node_id": self.node_id,
            "paper_count": self.paper_count,
            "height": self.height,
            "category_breakdown": self.category_breakdown,
            "topic_breakdown": self.topic_breakdown,
            "final_cluster_breakdown": self.final_cluster_breakdown,
            "flat_cluster_label": self.flat_cluster_label,
            "children": self.children,
        }


def build_best_cluster_assignments(
    *,
    fine_grained_best_run: ClusteringRunResult,
    agglomerative_best_run: ClusteringRunResult,
    label_recovery_best_run: ClusteringRunResult,
    documents: list[AnalysisDocument],
    lda_result: LdaTopicResult,
) -> dict[str, object]:
    fine_grained = _winner_record(
        winner_name="Best Overall Run",
        run=fine_grained_best_run,
        documents=documents,
        lda_result=lda_result,
    )
    agglomerative = _winner_record(
        winner_name="Best Agglomerative Run",
        run=agglomerative_best_run,
        documents=documents,
        lda_result=lda_result,
    )
    label_recovery = _winner_record(
        winner_name="Best Label-Recovery Run",
        run=label_recovery_best_run,
        documents=documents,
        lda_result=lda_result,
    )
    return {
        "default_winner": "fine_grained",
        "best_run": fine_grained["run"],
        "lda_topics": [
            {
                "topic_id": topic.topic_id,
                "top_terms": topic.top_terms,
            }
            for topic in lda_result.topics
        ],
        "winners": {
            "fine_grained": fine_grained,
            "agglomerative": agglomerative,
            "label_recovery": label_recovery,
        },
    }


def render_markmap_markdown(assignments: dict[str, object], *, title: str) -> str:
    winners = assignments["winners"]
    lda_topics = {
        str(item["topic_id"]): item["top_terms"] for item in assignments.get("lda_topics", [])
    }

    lines = [f"# {title}"]
    for winner_key in ["fine_grained", "agglomerative", "label_recovery"]:
        winner = winners[winner_key]
        run = winner["run"]
        lines.extend(
            [
                f"## {winner['name']}",
                f"- Method: {run['method']}",
                f"- Transform: {run['transform_name']}",
                f"- Family: {run['method_family']}",
                f"- Params: {json.dumps(run['params'], sort_keys=True)}",
                f"- ARI: {run['ari']:.4f}",
                f"- NMI: {run['nmi']:.4f}",
                f"- Noise fraction: {run['noise_fraction']:.4f}",
                f"- Non-noise clusters: {run['non_noise_cluster_count']}",
            ]
        )
        if run.get("topic_purity") is not None:
            lines.append(f"- Topic purity: {run['topic_purity']:.4f}")

        for cluster in winner["clusters"]:
            label = cluster["label"]
            cluster_title = "Noise" if label == -1 else f"Cluster {label}"
            lines.append(f"### {cluster_title} | {cluster['paper_count']} papers")
            lines.append("#### Category Mix")
            for category, count in cluster["category_breakdown"].items():
                lines.append(f"- {category}: {count}")
            if cluster["topic_breakdown"]:
                lines.append("#### Topic Mix")
                for topic_id, count in cluster["topic_breakdown"].items():
                    topic_terms = ", ".join(lda_topics.get(topic_id, []))
                    suffix = f" | {topic_terms}" if topic_terms else ""
                    lines.append(f"- Topic {topic_id}: {count}{suffix}")
            lines.append("#### Papers")
            for paper in cluster["papers"]:
                paper_title = _escape_markdown_text(paper["title"])
                category = _escape_markdown_text(paper["category"])
                arxiv_id = _escape_markdown_text(paper["arxiv_id"])
                lines.append(f"- {paper_title} | {category} | {arxiv_id}")

    return "\n".join(lines) + "\n"


def build_agglomerative_hierarchy_view(
    *,
    agglomerative_winner: dict[str, object],
    documents: list[AnalysisDocument],
    lda_result: LdaTopicResult,
    transformed_embeddings: np.ndarray,
    distance_metric: str,
) -> dict[str, object]:
    run = agglomerative_winner["run"]
    clusters = agglomerative_winner["clusters"]
    linkage_name = str(run["params"].get("linkage", "average"))
    graph_constraint_relaxed = str(run["method"]).startswith("agglomerative_graph_")

    flat_cluster_by_paper_id: dict[str, int] = {}
    cluster_leaf_sets: dict[frozenset[int], int] = {}
    paper_index_by_id = {
        document.paper_id: index for index, document in enumerate(documents)
    }
    for cluster in clusters:
        label = int(cluster["label"])
        papers = cluster["papers"]
        leaf_indices = {
            paper_index_by_id[paper["paper_id"]]
            for paper in papers
            if paper["paper_id"] in paper_index_by_id
        }
        cluster_leaf_sets[frozenset(leaf_indices)] = label
        for paper in papers:
            flat_cluster_by_paper_id[paper["paper_id"]] = label

    linkage_metric = "euclidean" if linkage_name == "ward" else distance_metric
    linkage_matrix = scipy_linkage(
        transformed_embeddings,
        method=linkage_name,
        metric=linkage_metric,
        optimal_ordering=True,
    )
    root = to_tree(linkage_matrix)
    lda_topics = {topic.topic_id: topic.top_terms for topic in lda_result.topics}

    tree, _ = _hierarchy_node_record(
        root,
        documents=documents,
        dominant_topics=lda_result.dominant_topics,
        flat_cluster_by_paper_id=flat_cluster_by_paper_id,
        cluster_leaf_sets=cluster_leaf_sets,
    )

    return {
        "name": agglomerative_winner["name"],
        "run": run,
        "tree_source": {
            "transform_name": run["transform_name"],
            "linkage": linkage_name,
            "metric": linkage_metric,
            "graph_constraint_relaxed": graph_constraint_relaxed,
        },
        "lda_topics": [
            {
                "topic_id": topic_id,
                "top_terms": terms,
            }
            for topic_id, terms in sorted(lda_topics.items())
        ],
        "tree": tree,
    }


def render_agglomerative_hierarchy_markdown(
    hierarchy_view: dict[str, object],
    *,
    title: str,
) -> str:
    run = hierarchy_view["run"]
    source = hierarchy_view["tree_source"]
    lda_topics = {
        int(item["topic_id"]): item["top_terms"]
        for item in hierarchy_view.get("lda_topics", [])
    }

    lines = [
        f"# {title}",
        f"## {hierarchy_view['name']}",
        f"- Method: {run['method']}",
        f"- Transform: {run['transform_name']}",
        f"- Family: {run['method_family']}",
        f"- Params: {json.dumps(run['params'], sort_keys=True)}",
        f"- ARI: {run['ari']:.4f}",
        f"- NMI: {run['nmi']:.4f}",
        f"- Noise fraction: {run['noise_fraction']:.4f}",
        f"- Flat clusters at selected cut: {run['non_noise_cluster_count']}",
        f"- Hierarchy rebuild: {source['linkage']} linkage with {source['metric']} distance",
    ]
    if source.get("graph_constraint_relaxed"):
        lines.append(
            "- Note: this winner used a graph-constrained flat cut; the hierarchy below "
            "rebuilds the same linkage on the saved transform without the graph constraint."
        )
    lines.extend(["", "## Whole Hierarchy Tree"])
    _append_hierarchy_markdown(
        lines,
        hierarchy_view["tree"],
        lda_topics=lda_topics,
        depth=0,
    )
    return "\n".join(lines) + "\n"


def build_markmap_html(markdown: str, *, page_title: str) -> str:
    description = (
        "Mind map of the benchmark comparison set. Expand the overall winner, "
        "the best agglomerative contender, and the label-recovery winner to inspect "
        "cluster membership, category mix, and LDA topic mix."
    )
    chips = [
        "Drag to pan",
        "Scroll to zoom",
        "Toolbar enabled",
        "Overall + agglomerative + label-recovery",
    ]
    hint = (
        "The page is static except for the CDN-loaded "
        "<code>markmap</code> runtime. Regenerate <code>vis.html</code> after new analysis runs."
    )
    return build_markmap_html_panel(
        markdown=markdown,
        page_title=page_title,
        description=description,
        chips=chips,
        hint=hint,
    )


def build_markmap_html_panel(
    *,
    markdown: str,
    page_title: str,
    description: str,
    chips: list[str],
    hint: str,
) -> str:
    encoded_markdown = json.dumps(markdown)
    escaped_title = escape(page_title)
    escaped_description = escape(description)
    chip_markup = "\n".join(
        f'        <div class="chip">{escape(chip)}</div>' for chip in chips
    )
    return f"""<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>{escaped_title}</title>
    <style>
      :root {{
        color-scheme: light;
        --bg: #f5f1e8;
        --panel: rgba(255, 253, 249, 0.9);
        --ink: #1d1d1b;
        --muted: #685f55;
        --line: rgba(29, 29, 27, 0.12);
        --accent: #b4472f;
      }}
      * {{ box-sizing: border-box; }}
      body {{
        margin: 0;
        font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
        color: var(--ink);
        background:
          radial-gradient(circle at top left, rgba(180, 71, 47, 0.16), transparent 28%),
          radial-gradient(circle at top right, rgba(31, 88, 132, 0.14), transparent 24%),
          linear-gradient(180deg, #f8f3ea 0%, #efe8dc 100%);
        min-height: 100vh;
      }}
      main {{
        display: grid;
        grid-template-columns: 320px minmax(0, 1fr);
        gap: 1rem;
        min-height: 100vh;
        padding: 1rem;
      }}
      aside, section {{
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 18px;
        box-shadow: 0 20px 40px rgba(31, 28, 24, 0.08);
        backdrop-filter: blur(6px);
      }}
      aside {{
        padding: 1.25rem;
      }}
      section {{
        padding: 0.75rem;
        position: relative;
      }}
      h1 {{
        margin: 0 0 0.5rem;
        font-family: "IBM Plex Serif", Georgia, serif;
        font-size: 1.8rem;
        line-height: 1.1;
      }}
      p {{
        margin: 0.4rem 0;
        color: var(--muted);
        line-height: 1.45;
      }}
      .chip {{
        display: inline-block;
        margin: 0.25rem 0.35rem 0 0;
        padding: 0.35rem 0.6rem;
        border-radius: 999px;
        background: rgba(180, 71, 47, 0.1);
        color: var(--accent);
        font-size: 0.84rem;
      }}
      .markmap {{
        position: absolute;
        inset: 0;
        padding: 0.75rem;
      }}
      .markmap > svg {{
        width: 100%;
        height: 100%;
        border-radius: 14px;
      }}
      .hint {{
        font-size: 0.86rem;
      }}
      @media (max-width: 960px) {{
        main {{
          grid-template-columns: 1fr;
        }}
        section {{
          min-height: 75vh;
        }}
      }}
    </style>
    <script>
      window.markmap = {{
        autoLoader: {{
          manual: true,
          toolbar: true,
        }},
      }};
    </script>
    <script src="https://cdn.jsdelivr.net/npm/markmap-autoloader@latest"></script>
  </head>
  <body>
    <main>
      <aside>
        <h1>{escaped_title}</h1>
        <p>{escaped_description}</p>
{chip_markup}
        <p class="hint">{hint}</p>
      </aside>
      <section>
        <div class="markmap">
          <script id="markmap-source" type="text/template"></script>
        </div>
      </section>
    </main>
    <script>
      const markdown = {encoded_markdown};
      document.getElementById('markmap-source').textContent = markdown;
      window.markmap.autoLoader.renderAll();
    </script>
  </body>
</html>
"""


def write_markmap_html(
    output_path: Path,
    *,
    assignments: dict[str, object],
    title: str,
) -> None:
    markdown = render_markmap_markdown(assignments, title=title)
    html = build_markmap_html(markdown, page_title=title)
    output_path.write_text(html, encoding="utf-8")


def write_agglomerative_hierarchy_html(
    output_path: Path,
    *,
    hierarchy_view: dict[str, object],
    title: str,
) -> None:
    markdown = render_agglomerative_hierarchy_markdown(hierarchy_view, title=title)
    html = build_markmap_html_panel(
        markdown=markdown,
        page_title=title,
        description=(
            "Nested mind map for the strongest agglomerative run. Each branch shows how "
            "the winner's flat cut sits inside the full linkage tree, so you can inspect "
            "deeper splits beyond the selected cluster count."
        ),
        chips=[
            "Best agglomerative only",
            "Flat cut + full tree",
            "Branch metadata",
            "Paper-title leaves",
        ],
        hint=(
            "Branch labels summarize subtree size, merge height, dominant categories, "
            "and whether a branch exactly matches one of the final flat clusters."
        ),
    )
    output_path.write_text(html, encoding="utf-8")


def _escape_markdown_text(value: str) -> str:
    replacements = {
        "\\": "\\\\",
        "[": "\\[",
        "]": "\\]",
        "*": "\\*",
        "_": "\\_",
        "`": "\\`",
    }
    output = value
    for old, new in replacements.items():
        output = output.replace(old, new)
    return output


def _winner_record(
    *,
    winner_name: str,
    run: ClusteringRunResult,
    documents: list[AnalysisDocument],
    lda_result: LdaTopicResult,
) -> dict[str, object]:
    clusters: list[ClusterRecord] = []
    unique_labels = sorted({label for label in run.labels if label != -1})
    if -1 in run.labels:
        unique_labels.append(-1)

    for label in unique_labels:
        cluster_documents = [
            (document, lda_result.dominant_topics[index])
            for index, (document, cluster_label) in enumerate(
                zip(documents, run.labels, strict=True)
            )
            if cluster_label == label
        ]
        category_counts = Counter(document.category for document, _ in cluster_documents)
        topic_counts = Counter(topic for _, topic in cluster_documents)
        papers = [
            {
                "paper_id": document.paper_id,
                "title": document.title,
                "category": document.category,
                "subcategory": document.subcategory,
                "arxiv_id": document.arxiv_id,
            }
            for document, _ in cluster_documents
        ]
        papers.sort(key=lambda item: (item["category"], item["title"].lower()))
        clusters.append(
            ClusterRecord(
                label=label,
                paper_count=len(cluster_documents),
                category_breakdown={key: category_counts[key] for key in sorted(category_counts)},
                topic_breakdown={str(key): topic_counts[key] for key in sorted(topic_counts)},
                papers=papers,
            )
        )

    return {
        "name": winner_name,
        "run": {
            "method": run.method,
            "method_family": run.method_family,
            "transform_name": run.transform_name,
            "params": run.params,
            "ari": run.ari,
            "nmi": run.nmi,
            "noise_fraction": run.noise_fraction,
            "topic_purity": run.topic_purity,
            "topic_ari": run.topic_ari,
            "topic_nmi": run.topic_nmi,
            "cluster_count": run.cluster_count,
            "cluster_count_excluding_noise": run.cluster_count_excluding_noise,
            "non_noise_cluster_count": run.non_noise_cluster_count,
            "largest_cluster_fraction": run.largest_cluster_fraction,
            "smallest_non_noise_cluster_size": run.smallest_non_noise_cluster_size,
        },
        "clusters": [cluster.to_record() for cluster in clusters],
    }


def _hierarchy_node_record(
    node: object,
    *,
    documents: list[AnalysisDocument],
    dominant_topics: list[int],
    flat_cluster_by_paper_id: dict[str, int],
    cluster_leaf_sets: dict[frozenset[int], int],
) -> tuple[dict[str, object], frozenset[int]]:
    if bool(node.is_leaf()):
        document = documents[int(node.id)]
        leaf = HierarchyLeafRecord(
            paper_id=document.paper_id,
            title=document.title,
            category=document.category,
            subcategory=document.subcategory,
            arxiv_id=document.arxiv_id,
            dominant_topic=int(dominant_topics[int(node.id)]),
            final_cluster_label=int(flat_cluster_by_paper_id.get(document.paper_id, -1)),
        )
        return leaf.to_record(), frozenset({int(node.id)})

    left_child, left_leaf_ids = _hierarchy_node_record(
        node.left,
        documents=documents,
        dominant_topics=dominant_topics,
        flat_cluster_by_paper_id=flat_cluster_by_paper_id,
        cluster_leaf_sets=cluster_leaf_sets,
    )
    right_child, right_leaf_ids = _hierarchy_node_record(
        node.right,
        documents=documents,
        dominant_topics=dominant_topics,
        flat_cluster_by_paper_id=flat_cluster_by_paper_id,
        cluster_leaf_sets=cluster_leaf_sets,
    )
    leaf_ids = left_leaf_ids | right_leaf_ids
    leaf_index_list = sorted(leaf_ids)
    category_counts = Counter(documents[index].category for index in leaf_index_list)
    topic_counts = Counter(int(dominant_topics[index]) for index in leaf_index_list)
    cluster_counts = Counter(
        int(flat_cluster_by_paper_id.get(documents[index].paper_id, -1))
        for index in leaf_index_list
    )
    children = [left_child, right_child]
    children.sort(key=_hierarchy_child_sort_key)
    branch = HierarchyBranchRecord(
        node_id=int(node.id),
        paper_count=len(leaf_index_list),
        height=float(node.dist),
        category_breakdown={key: category_counts[key] for key in sorted(category_counts)},
        topic_breakdown={str(key): topic_counts[key] for key in sorted(topic_counts)},
        final_cluster_breakdown={str(key): cluster_counts[key] for key in sorted(cluster_counts)},
        flat_cluster_label=cluster_leaf_sets.get(leaf_ids),
        children=children,
    )
    return branch.to_record(), leaf_ids


def _append_hierarchy_markdown(
    lines: list[str],
    node: dict[str, object],
    *,
    lda_topics: dict[int, list[str]],
    depth: int,
) -> None:
    prefix = "  " * depth + "- "
    if node["node_type"] == "leaf":
        lines.append(prefix + _format_hierarchy_leaf(node))
        return

    lines.append(prefix + _format_hierarchy_branch(node, lda_topics=lda_topics))
    for child in node["children"]:
        _append_hierarchy_markdown(
            lines,
            child,
            lda_topics=lda_topics,
            depth=depth + 1,
        )


def _format_hierarchy_leaf(node: dict[str, object]) -> str:
    title = _escape_markdown_text(str(node["title"]))
    category = _escape_markdown_text(str(node["category"]))
    arxiv_id = _escape_markdown_text(str(node["arxiv_id"]))
    return (
        f"{title} | {category} | flat cluster {node['final_cluster_label']} "
        f"| topic {node['dominant_topic']} | {arxiv_id}"
    )


def _format_hierarchy_branch(
    node: dict[str, object],
    *,
    lda_topics: dict[int, list[str]],
) -> str:
    label = (
        f"Flat Cluster {node['flat_cluster_label']}"
        if node.get("flat_cluster_label") is not None
        else f"Branch N{node['node_id']}"
    )
    category_summary = _summarize_breakdown(node["category_breakdown"])
    topic_summary = _summarize_topic_breakdown(node["topic_breakdown"], lda_topics)
    flat_cluster_count = len(node["final_cluster_breakdown"])
    parts = [
        f"{int(node['paper_count'])} papers",
        f"h={float(node['height']):.3f}",
        f"{flat_cluster_count} flat clusters",
        category_summary,
    ]
    if topic_summary:
        parts.append(topic_summary)
    return f"{label} | " + " | ".join(parts)


def _hierarchy_child_sort_key(node: dict[str, object]) -> tuple[int, int, str]:
    if node["node_type"] == "leaf":
        return (0, 1, str(node["title"]).lower())
    return (
        -int(node["paper_count"]),
        -1 if node.get("flat_cluster_label") is not None else 0,
        str(node["node_id"]),
    )


def _summarize_breakdown(counts: dict[str, int], *, limit: int = 2) -> str:
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    if not ranked:
        return "no categories"
    return ", ".join(
        f"{_escape_markdown_text(category)} {count}"
        for category, count in ranked[:limit]
    )


def _summarize_topic_breakdown(
    counts: dict[str, int],
    lda_topics: dict[int, list[str]],
) -> str:
    ranked = sorted(
        ((int(topic_id), count) for topic_id, count in counts.items()),
        key=lambda item: (-item[1], item[0]),
    )
    if not ranked:
        return ""
    topic_id, count = ranked[0]
    terms = ", ".join(lda_topics.get(topic_id, [])[:3])
    if terms:
        terms = _escape_markdown_text(terms)
        return f"Topic {topic_id} ({terms}) {count}"
    return f"Topic {topic_id} {count}"
