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
    fine_grained = build_winner_record(
        winner_name="Best Overall Run",
        run=fine_grained_best_run,
        documents=documents,
        lda_result=lda_result,
    )
    agglomerative = build_winner_record(
        winner_name="Best Agglomerative Run",
        run=agglomerative_best_run,
        documents=documents,
        lda_result=lda_result,
    )
    label_recovery = build_winner_record(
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
    max_height = float(tree["height"]) if tree["node_type"] == "branch" else 0.0
    default_cut_height = _default_cut_height_for_cluster_count(
        tree,
        target_clusters=int(run["non_noise_cluster_count"]),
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
        "max_height": max_height,
        "default_cut_height": default_cut_height,
        "max_depth": _tree_max_depth(tree),
        "default_depth": _tree_max_depth(tree),
        "default_visible_cluster_count": _count_visible_groups(
            tree,
            default_cut_height,
            max_depth=_tree_max_depth(tree),
        ),
        "tree": tree,
    }


def render_agglomerative_hierarchy_markdown(
    hierarchy_view: dict[str, object],
    *,
    title: str,
    cut_height: float | None = None,
    max_depth: int | None = None,
    auto_jump_cut: bool = False,
    jump_ratio: float = 1.5,
) -> str:
    run = hierarchy_view["run"]
    source = hierarchy_view["tree_source"]
    lda_topics = {
        int(item["topic_id"]): item["top_terms"]
        for item in hierarchy_view.get("lda_topics", [])
    }
    effective_cut_height = (
        float(hierarchy_view["default_cut_height"])
        if cut_height is None
        else float(cut_height)
    )
    effective_max_depth = (
        int(hierarchy_view["default_depth"])
        if max_depth is None
        else int(max_depth)
    )
    visible_group_count = _count_visible_groups(
        hierarchy_view["tree"],
        effective_cut_height,
        max_depth=effective_max_depth,
        auto_jump_cut=auto_jump_cut,
        jump_ratio=jump_ratio,
    )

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
        f"- Cut height: {effective_cut_height:.3f}",
        f"- Max visible depth: {effective_max_depth}",
        f"- Auto jump cut: {'on' if auto_jump_cut else 'off'}",
        f"- Jump ratio threshold: {jump_ratio:.2f}x",
        f"- Visible groups at cut: {visible_group_count}",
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
        cut_height=effective_cut_height,
        max_depth=effective_max_depth,
        auto_jump_cut=auto_jump_cut,
        jump_ratio=jump_ratio,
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
    html = build_agglomerative_hierarchy_html(hierarchy_view=hierarchy_view, page_title=title)
    output_path.write_text(html, encoding="utf-8")


def build_agglomerative_hierarchy_html(
    *,
    hierarchy_view: dict[str, object],
    page_title: str,
) -> str:
    escaped_title = escape(page_title)
    page_title_json = json.dumps(page_title)
    hierarchy_json = json.dumps(hierarchy_view)
    max_height = float(hierarchy_view["max_height"])
    default_cut_height = float(hierarchy_view["default_cut_height"])
    max_depth = int(hierarchy_view["max_depth"])
    default_depth = int(hierarchy_view["default_depth"])
    jump_ratio = 1.5
    jump_ratio_min = 1.0
    jump_ratio_max = 3.0
    jump_ratio_step = 0.05
    slider_step = max(max_height / 400.0, 0.001)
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
        grid-template-columns: 360px minmax(0, 1fr);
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
        display: flex;
        flex-direction: column;
        gap: 1rem;
      }}
      section {{
        padding: 0.75rem;
        position: relative;
      }}
      h1 {{
        margin: 0;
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
      .control {{
        padding: 0.85rem 0.95rem;
        border: 1px solid var(--line);
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.45);
      }}
      .control label {{
        display: block;
        font-size: 0.92rem;
        color: var(--muted);
        margin-bottom: 0.5rem;
      }}
      .control input[type="range"] {{
        width: 100%;
      }}
      .metric {{
        font-variant-numeric: tabular-nums;
        font-size: 0.95rem;
        margin-top: 0.5rem;
      }}
      .metric strong {{
        color: var(--ink);
      }}
      .markmap-shell {{
        position: absolute;
        inset: 0;
        padding: 0.75rem;
      }}
      #markmap {{
        width: 100%;
        height: 100%;
        border-radius: 14px;
      }}
      .hint {{
        font-size: 0.86rem;
      }}
      .toolbar-slot {{
        position: absolute;
        right: 1.25rem;
        bottom: 1.25rem;
        z-index: 5;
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
    <script src="https://cdn.jsdelivr.net/npm/d3@7"></script>
    <script src="https://cdn.jsdelivr.net/npm/markmap-view"></script>
    <script src="https://cdn.jsdelivr.net/npm/markmap-lib"></script>
    <script src="https://cdn.jsdelivr.net/npm/markmap-toolbar"></script>
  </head>
  <body>
    <main>
      <aside>
        <div>
          <h1>{escaped_title}</h1>
          <p>Interactive hierarchy view for the strongest agglomerative run. Move the cut-height slider to collapse or expand the dendrogram and inspect how paper groupings change.</p>
          <div class="chip">Best agglomerative only</div>
          <div class="chip">Distance cut slider</div>
          <div class="chip">Branch metadata</div>
          <div class="chip">Paper-title membership</div>
        </div>
        <div class="control">
          <label for="cut-height">Cut height</label>
          <input id="cut-height" type="range" min="0" max="{max_height:.6f}" value="{default_cut_height:.6f}" step="{slider_step:.6f}" />
          <div class="metric"><strong>Selected distance:</strong> <span id="cut-height-value"></span></div>
        </div>
        <div class="control">
          <label for="depth-cut">Max visible depth</label>
          <input id="depth-cut" type="range" min="0" max="{max_depth}" value="{default_depth}" step="1" />
          <div class="metric"><strong>Selected depth:</strong> <span id="depth-cut-value"></span></div>
          <div class="metric"><strong>Visible groups:</strong> <span id="visible-group-count"></span></div>
          <div class="metric"><strong>Reference flat cut:</strong> <span id="reference-flat-count">{int(hierarchy_view['run']['non_noise_cluster_count'])}</span></div>
        </div>
        <div class="control">
          <label for="jump-cut-toggle">Auto-cut large parent/child jumps</label>
          <div class="metric">
            <label><input id="jump-cut-toggle" type="checkbox" /> Enable jump heuristic</label>
          </div>
          <label for="jump-ratio-slider">Jump ratio threshold</label>
          <input id="jump-ratio-slider" type="range" min="{jump_ratio_min:.2f}" max="{jump_ratio_max:.2f}" value="{jump_ratio:.2f}" step="{jump_ratio_step:.2f}" />
          <div class="metric"><strong>Jump threshold:</strong> <span id="jump-ratio-value">{jump_ratio:.2f}x</span></div>
        </div>
        <p class="hint">A branch collapses into one merged group when it falls below the selected distance cut, when its depth reaches the selected max depth, or when the jump toggle is enabled and the parent/child merge-height ratio reaches the configured threshold.</p>
      </aside>
      <section>
        <div class="markmap-shell">
          <svg id="markmap"></svg>
        </div>
        <div class="toolbar-slot" id="toolbar-slot"></div>
      </section>
    </main>
    <script>
      const pageTitle = {page_title_json};
      const hierarchyView = {hierarchy_json};
      const slider = document.getElementById('cut-height');
      const depthSlider = document.getElementById('depth-cut');
      const jumpToggle = document.getElementById('jump-cut-toggle');
      const jumpRatioSlider = document.getElementById('jump-ratio-slider');
      const cutHeightValue = document.getElementById('cut-height-value');
      const depthCutValue = document.getElementById('depth-cut-value');
      const visibleGroupCount = document.getElementById('visible-group-count');
      const jumpRatioValue = document.getElementById('jump-ratio-value');
      const svgEl = document.getElementById('markmap');
      const toolbarSlot = document.getElementById('toolbar-slot');
      const ldaTopics = Object.fromEntries(
        (hierarchyView.lda_topics || []).map((item) => [Number(item.topic_id), item.top_terms]),
      );
      const transformer = new window.markmap.Transformer();
      const loadCSS = window.markmap.loadCSS;
      const loadJS = window.markmap.loadJS;
      const Markmap = window.markmap.Markmap;
      const Toolbar = window.markmap.Toolbar;
      let mm = null;
      let assetsLoaded = false;
      let renderTicket = 0;

      function escapeMarkdownText(value) {{
        return String(value)
          .replace(/\\\\/g, '\\\\\\\\')
          .replace(/\\[/g, '\\\\[')
          .replace(/\\]/g, '\\\\]')
          .replace(/\\*/g, '\\\\*')
          .replace(/_/g, '\\\\_')
          .replace(/`/g, '\\\\`');
      }}

      function summarizeBreakdown(counts, limit = 2) {{
        const entries = Object.entries(counts || {{}})
          .sort((a, b) => (b[1] - a[1]) || a[0].localeCompare(b[0]))
          .slice(0, limit);
        if (!entries.length) return 'no categories';
        return entries.map(([name, count]) => `${{escapeMarkdownText(name)}} ${{count}}`).join(', ');
      }}

      function summarizeTopicBreakdown(counts) {{
        const entries = Object.entries(counts || {{}})
          .map(([topicId, count]) => [Number(topicId), count])
          .sort((a, b) => (b[1] - a[1]) || (a[0] - b[0]));
        if (!entries.length) return '';
        const [topicId, count] = entries[0];
        const terms = (ldaTopics[topicId] || []).slice(0, 3).join(', ');
        return terms ? `Topic ${{topicId}} (${{escapeMarkdownText(terms)}}) ${{count}}` : `Topic ${{topicId}} ${{count}}`;
      }}

      function formatLeaf(node) {{
        return `${{escapeMarkdownText(node.title)}} | ${{escapeMarkdownText(node.category)}} | flat cluster ${{node.final_cluster_label}} | topic ${{node.dominant_topic}} | ${{escapeMarkdownText(node.arxiv_id)}}`;
      }}

      function formatBranch(node) {{
        const label = node.flat_cluster_label !== null && node.flat_cluster_label !== undefined
          ? `Flat Cluster ${{node.flat_cluster_label}}`
          : `Branch N${{node.node_id}}`;
        const topicSummary = summarizeTopicBreakdown(node.topic_breakdown);
        const pieces = [
          `${{node.paper_count}} papers`,
          `h=${{Number(node.height).toFixed(3)}}`,
          `${{Object.keys(node.final_cluster_breakdown || {{}}).length}} flat clusters`,
          summarizeBreakdown(node.category_breakdown),
        ];
        if (topicSummary) pieces.push(topicSummary);
        return `${{label}} | ${{pieces.join(' | ')}}`;
      }}

      function shouldAutoJumpCut(node, parentHeight, enabled, jumpRatio) {{
        if (!enabled) return false;
        if (node.node_type === 'leaf') return false;
        if (parentHeight === null || parentHeight === undefined) return false;
        const nodeHeight = Number(node.height);
        const parent = Number(parentHeight);
        if (!(parent > 0)) return false;
        if (nodeHeight <= 0) return true;
        return (parent / nodeHeight) >= jumpRatio;
      }}

      function collectLeaves(node, output = []) {{
        if (node.node_type === 'leaf') {{
          output.push(node);
          return output;
        }}
        for (const child of node.children || []) collectLeaves(child, output);
        return output;
      }}

      function appendCutNode(lines, node, depth, cutHeight, maxDepth, autoJumpCut, jumpRatio, parentHeight = null) {{
        const prefix = '  '.repeat(depth) + '- ';
        if (node.node_type === 'leaf') {{
          lines.push(prefix + formatLeaf(node));
          return false;
        }}

        const explicitCut = Number(node.height) <= cutHeight || depth >= maxDepth;
        if (explicitCut) {{
          lines.push(prefix + formatBranch(node));
          appendCutClusterDetails(lines, node, depth + 1);
          return true;
        }}

        const childLineGroups = [];
        let childLocked = false;
        for (const child of node.children || []) {{
          const childLines = [];
          const locked = appendCutNode(
            childLines,
            child,
            depth + 1,
            cutHeight,
            maxDepth,
            autoJumpCut,
            jumpRatio,
            Number(node.height),
          );
          childLocked = childLocked || locked;
          childLineGroups.push(childLines);
        }}

        if (
          shouldAutoJumpCut(node, parentHeight, autoJumpCut, jumpRatio) &&
          !childLocked
        ) {{
          lines.push(prefix + formatBranch(node));
          appendCutClusterDetails(lines, node, depth + 1);
          return true;
        }}

        lines.push(prefix + formatBranch(node));
        for (const childLines of childLineGroups) {{
          for (const line of childLines) lines.push(line);
        }}
        return childLocked;
      }}

      function appendCutClusterDetails(lines, node, depth) {{
        const categories = Object.entries(node.category_breakdown || {{}})
          .sort((a, b) => (b[1] - a[1]) || a[0].localeCompare(b[0]));
        if (categories.length) {{
          lines.push('  '.repeat(depth) + '- Category Mix');
          for (const [name, count] of categories) {{
            lines.push('  '.repeat(depth + 1) + `- ${{escapeMarkdownText(name)}}: ${{count}}`);
          }}
        }}
        const topics = Object.entries(node.topic_breakdown || {{}})
          .map(([topicId, count]) => [Number(topicId), count])
          .sort((a, b) => (b[1] - a[1]) || (a[0] - b[0]));
        if (topics.length) {{
          lines.push('  '.repeat(depth) + '- Topic Mix');
          for (const [topicId, count] of topics) {{
            const terms = (ldaTopics[topicId] || []).join(', ');
            const suffix = terms ? ` | ${{escapeMarkdownText(terms)}}` : '';
            lines.push('  '.repeat(depth + 1) + `- Topic ${{topicId}}: ${{count}}${{suffix}}`);
          }}
        }}
        const leaves = collectLeaves(node).sort((a, b) => {{
          const categoryCmp = String(a.category).localeCompare(String(b.category));
          if (categoryCmp !== 0) return categoryCmp;
          return String(a.title).localeCompare(String(b.title));
        }});
        if (leaves.length) {{
          lines.push('  '.repeat(depth) + `- Papers (${{leaves.length}})`);
          for (const leaf of leaves) {{
            lines.push('  '.repeat(depth + 1) + `- ${{formatLeaf(leaf)}}`);
          }}
        }}
      }}

      function countVisibleGroups(node, cutHeight, maxDepth, autoJumpCut, jumpRatio, depth = 0, parentHeight = null) {{
        return visibleGroupSummary(
          node,
          cutHeight,
          maxDepth,
          autoJumpCut,
          jumpRatio,
          depth,
          parentHeight,
        )[0];
      }}

      function visibleGroupSummary(node, cutHeight, maxDepth, autoJumpCut, jumpRatio, depth = 0, parentHeight = null) {{
        if (node.node_type === 'leaf') return [1, false];
        const explicitCut = Number(node.height) <= cutHeight || depth >= maxDepth;
        if (explicitCut) return [1, true];

        const childSummaries = (node.children || []).map((child) =>
          visibleGroupSummary(
            child,
            cutHeight,
            maxDepth,
            autoJumpCut,
            jumpRatio,
            depth + 1,
            Number(node.height),
          ),
        );
        const childCount = childSummaries.reduce((total, [count]) => total + count, 0);
        const childLocked = childSummaries.some(([, locked]) => locked);

        if (
          shouldAutoJumpCut(node, parentHeight, autoJumpCut, jumpRatio) &&
          !childLocked
        ) {{
          return [1, true];
        }}

        return [childCount, childLocked];
      }}

      function buildMarkdown(cutHeight, maxDepth, autoJumpCut, jumpRatio) {{
        const run = hierarchyView.run;
        const source = hierarchyView.tree_source;
        const lines = [
          `# ${{pageTitle}}` ,
          `## ${{hierarchyView.name}}`,
          `- Method: ${{run.method}}`,
          `- Transform: ${{run.transform_name}}`,
          `- Family: ${{run.method_family}}`,
          `- Params: ${{JSON.stringify(run.params)}}`,
          `- ARI: ${{Number(run.ari).toFixed(4)}}`,
          `- NMI: ${{Number(run.nmi).toFixed(4)}}`,
          `- Noise fraction: ${{Number(run.noise_fraction).toFixed(4)}}`,
          `- Flat clusters at selected cut: ${{run.non_noise_cluster_count}}`,
          `- Hierarchy rebuild: ${{source.linkage}} linkage with ${{source.metric}} distance`,
          `- Cut height: ${{Number(cutHeight).toFixed(3)}}`,
          `- Max visible depth: ${{maxDepth}}`,
          `- Auto jump cut: ${{autoJumpCut ? 'on' : 'off'}}`,
          `- Jump ratio threshold: ${{Number(jumpRatio).toFixed(2)}}x`,
          `- Visible groups at cut: ${{countVisibleGroups(hierarchyView.tree, cutHeight, maxDepth, autoJumpCut, jumpRatio)}}`,
        ];
        if (source.graph_constraint_relaxed) {{
          lines.push('- Note: this winner used a graph-constrained flat cut; the hierarchy below rebuilds the same linkage on the saved transform without the graph constraint.');
        }}
        lines.push('', '## Whole Hierarchy Tree');
        appendCutNode(lines, hierarchyView.tree, 0, cutHeight, maxDepth, autoJumpCut, jumpRatio);
        return lines.join('\\n') + '\\n';
      }}

      async function ensureAssets(markdown) {{
        const transformed = transformer.transform(markdown);
        const assets = transformer.getUsedAssets(transformed.features);
        if (!assetsLoaded) {{
          if (assets.styles) loadCSS(assets.styles);
          if (assets.scripts) {{
            await loadJS(assets.scripts, {{
              getMarkmap: () => window.markmap,
            }});
          }}
          assetsLoaded = true;
        }}
        return transformed.root;
      }}

      async function renderAtControls(cutHeight, maxDepth, autoJumpCut, jumpRatio) {{
        const ticket = ++renderTicket;
        const markdown = buildMarkdown(cutHeight, maxDepth, autoJumpCut, jumpRatio);
        const root = await ensureAssets(markdown);
        if (ticket !== renderTicket) return;
        cutHeightValue.textContent = Number(cutHeight).toFixed(3);
        depthCutValue.textContent = String(maxDepth);
        jumpRatioValue.textContent = `${{Number(jumpRatio).toFixed(2)}}x`;
        visibleGroupCount.textContent = String(countVisibleGroups(hierarchyView.tree, cutHeight, maxDepth, autoJumpCut, jumpRatio));
        if (!mm) {{
          mm = Markmap.create(svgEl, {{ duration: 0, maxInitialScale: 4 }}, root);
          const toolbar = Toolbar.create(mm);
          toolbar.el.style.position = 'static';
          toolbarSlot.append(toolbar.el);
        }} else {{
          mm.setData(root);
          mm.fit();
        }}
      }}

      function renderFromInputs() {{
        renderAtControls(
          Number(slider.value),
          Number(depthSlider.value),
          Boolean(jumpToggle.checked),
          Number(jumpRatioSlider.value),
        );
      }}

      slider.addEventListener('input', renderFromInputs);
      depthSlider.addEventListener('input', renderFromInputs);
      jumpToggle.addEventListener('input', renderFromInputs);
      jumpRatioSlider.addEventListener('input', renderFromInputs);

      renderFromInputs();
    </script>
  </body>
</html>
"""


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


def build_winner_record(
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
    cut_height: float | None = None,
    max_depth: int | None = None,
    auto_jump_cut: bool = False,
    jump_ratio: float = 1.5,
    parent_height: float | None = None,
) -> bool:
    prefix = "  " * depth + "- "
    if node["node_type"] == "leaf":
        lines.append(prefix + _format_hierarchy_leaf(node))
        return False

    explicit_cut = (
        (cut_height is not None and float(node["height"]) <= cut_height)
        or (max_depth is not None and depth >= max_depth)
    )
    if explicit_cut:
        lines.append(prefix + _format_hierarchy_branch(node, lda_topics=lda_topics))
        _append_cut_cluster_details(
            lines,
            node,
            lda_topics=lda_topics,
            depth=depth + 1,
        )
        return True

    child_line_groups: list[list[str]] = []
    child_locked = False
    for child in node["children"]:
        child_lines: list[str] = []
        child_locked = (
            _append_hierarchy_markdown(
                child_lines,
                child,
                lda_topics=lda_topics,
                depth=depth + 1,
                cut_height=cut_height,
                max_depth=max_depth,
                auto_jump_cut=auto_jump_cut,
                jump_ratio=jump_ratio,
                parent_height=float(node["height"]),
            )
            or child_locked
        )
        child_line_groups.append(child_lines)

    if (
        _should_auto_jump_cut(
            node,
            parent_height=parent_height,
            auto_jump_cut=auto_jump_cut,
            jump_ratio=jump_ratio,
        )
        and not child_locked
    ):
        lines.append(prefix + _format_hierarchy_branch(node, lda_topics=lda_topics))
        _append_cut_cluster_details(
            lines,
            node,
            lda_topics=lda_topics,
            depth=depth + 1,
        )
        return True

    lines.append(prefix + _format_hierarchy_branch(node, lda_topics=lda_topics))
    for child_lines in child_line_groups:
        lines.extend(child_lines)
    return child_locked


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


def _append_cut_cluster_details(
    lines: list[str],
    node: dict[str, object],
    *,
    lda_topics: dict[int, list[str]],
    depth: int,
) -> None:
    prefix = "  " * depth
    category_counts = sorted(
        node["category_breakdown"].items(),
        key=lambda item: (-item[1], item[0]),
    )
    if category_counts:
        lines.append(prefix + "- Category Mix")
        for category, count in category_counts:
            lines.append(
                prefix + "  " + f"- {_escape_markdown_text(category)}: {count}"
            )

    topic_counts = sorted(
        ((int(topic_id), count) for topic_id, count in node["topic_breakdown"].items()),
        key=lambda item: (-item[1], item[0]),
    )
    if topic_counts:
        lines.append(prefix + "- Topic Mix")
        for topic_id, count in topic_counts:
            topic_terms = ", ".join(lda_topics.get(topic_id, []))
            suffix = f" | {_escape_markdown_text(topic_terms)}" if topic_terms else ""
            lines.append(prefix + "  " + f"- Topic {topic_id}: {count}{suffix}")

    leaves = sorted(
        _collect_leaf_nodes(node),
        key=lambda item: (str(item["category"]), str(item["title"]).lower()),
    )
    if leaves:
        lines.append(prefix + f"- Papers ({len(leaves)})")
        for leaf in leaves:
            lines.append(prefix + "  " + f"- {_format_hierarchy_leaf(leaf)}")


def _collect_leaf_nodes(node: dict[str, object]) -> list[dict[str, object]]:
    if node["node_type"] == "leaf":
        return [node]
    leaves: list[dict[str, object]] = []
    for child in node["children"]:
        leaves.extend(_collect_leaf_nodes(child))
    return leaves


def _count_visible_groups(
    node: dict[str, object],
    cut_height: float,
    *,
    max_depth: int,
    auto_jump_cut: bool = False,
    jump_ratio: float = 1.5,
    depth: int = 0,
    parent_height: float | None = None,
) -> int:
    count, _ = _visible_group_summary(
        node,
        cut_height,
        max_depth=max_depth,
        auto_jump_cut=auto_jump_cut,
        jump_ratio=jump_ratio,
        depth=depth,
        parent_height=parent_height,
    )
    return count


def _visible_group_summary(
    node: dict[str, object],
    cut_height: float,
    *,
    max_depth: int,
    auto_jump_cut: bool = False,
    jump_ratio: float = 1.5,
    depth: int = 0,
    parent_height: float | None = None,
) -> tuple[int, bool]:
    if node["node_type"] == "leaf":
        return 1, False

    explicit_cut = (
        float(node["height"]) <= cut_height
        or depth >= max_depth
    )
    if explicit_cut:
        return 1, True

    child_summaries = [
        _visible_group_summary(
            child,
            cut_height,
            max_depth=max_depth,
            auto_jump_cut=auto_jump_cut,
            jump_ratio=jump_ratio,
            depth=depth + 1,
            parent_height=float(node["height"]),
        )
        for child in node["children"]
    ]
    child_count = sum(count for count, _ in child_summaries)
    child_locked = any(locked for _, locked in child_summaries)

    if (
        _should_auto_jump_cut(
            node,
            parent_height=parent_height,
            auto_jump_cut=auto_jump_cut,
            jump_ratio=jump_ratio,
        )
        and not child_locked
    ):
        return 1, True

    return child_count, child_locked


def _default_cut_height_for_cluster_count(
    node: dict[str, object],
    *,
    target_clusters: int,
) -> float:
    if node["node_type"] == "leaf":
        return 0.0

    candidate_heights = sorted({0.0, *list(_collect_branch_heights(node))})
    matching = [
        height
        for height in candidate_heights
        if _count_visible_groups(node, height, max_depth=_tree_max_depth(node)) == target_clusters
    ]
    if matching:
        flat_branch_heights = [
            float(branch["height"])
            for branch in _collect_branches(node)
            if branch.get("flat_cluster_label") is not None
        ]
        if flat_branch_heights:
            flat_height = max(flat_branch_heights)
            if (
                _count_visible_groups(
                    node,
                    flat_height,
                    max_depth=_tree_max_depth(node),
                )
                == target_clusters
            ):
                return flat_height
        return matching[0]

    ranked = sorted(
        candidate_heights,
        key=lambda height: (
            abs(
                _count_visible_groups(
                    node,
                    height,
                    max_depth=_tree_max_depth(node),
                ) - target_clusters
            ),
            height,
        ),
    )
    return ranked[0] if ranked else 0.0


def _collect_branch_heights(node: dict[str, object]) -> list[float]:
    if node["node_type"] == "leaf":
        return []
    heights = [float(node["height"])]
    for child in node["children"]:
        heights.extend(_collect_branch_heights(child))
    return heights


def _collect_branches(node: dict[str, object]) -> list[dict[str, object]]:
    if node["node_type"] == "leaf":
        return []
    branches = [node]
    for child in node["children"]:
        branches.extend(_collect_branches(child))
    return branches


def _tree_max_depth(node: dict[str, object]) -> int:
    if node["node_type"] == "leaf":
        return 0
    return 1 + max(_tree_max_depth(child) for child in node["children"])


def _should_auto_jump_cut(
    node: dict[str, object],
    *,
    parent_height: float | None,
    auto_jump_cut: bool,
    jump_ratio: float,
) -> bool:
    if not auto_jump_cut:
        return False
    if node["node_type"] == "leaf":
        return False
    if parent_height is None or parent_height <= 0:
        return False
    node_height = float(node["height"])
    if node_height <= 0:
        return True
    return (parent_height / node_height) >= jump_ratio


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
