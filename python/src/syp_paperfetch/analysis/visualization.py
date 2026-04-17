from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from html import escape
from pathlib import Path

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


def build_markmap_html(markdown: str, *, page_title: str) -> str:
    encoded_markdown = json.dumps(markdown)
    escaped_title = escape(page_title)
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
        <p>Mind map of the benchmark comparison set. Expand the overall winner, the best agglomerative contender, and the label-recovery winner to inspect cluster membership, category mix, and LDA topic mix.</p>
        <div class="chip">Drag to pan</div>
        <div class="chip">Scroll to zoom</div>
        <div class="chip">Toolbar enabled</div>
        <div class="chip">Overall + agglomerative + label-recovery</div>
        <p class="hint">The page is static except for the CDN-loaded <code>markmap</code> runtime. Regenerate <code>vis.html</code> after new analysis runs.</p>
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
