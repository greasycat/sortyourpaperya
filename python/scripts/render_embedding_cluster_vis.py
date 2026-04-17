from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import normalize

from syp_paperfetch.analysis.clustering import _build_transform_spaces
from syp_paperfetch.analysis.models import AnalysisDocument, LdaTopic, LdaTopicResult
from syp_paperfetch.analysis.visualization import (
    build_agglomerative_hierarchy_view,
    write_agglomerative_hierarchy_html,
    write_markmap_html,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a markmap-based cluster visualization from embedding-analysis artifacts."
    )
    parser.add_argument("analysis_dir", type=Path, help="Path to an analysis output directory.")
    parser.add_argument(
        "--mode",
        choices=("compare", "agglomerative"),
        default="compare",
        help="Visualization mode. `compare` renders vis.html, `agglomerative` renders vis_agg.html.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output HTML path. Defaults to <analysis_dir>/vis.html or vis_agg.html based on mode.",
    )
    parser.add_argument(
        "--title",
        default="SciJudgeBench Diverse Cluster Map",
        help="Page title and root markmap title.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analysis_dir = args.analysis_dir.resolve()
    assignments_path = analysis_dir / "best_cluster_assignments.json"
    assignments = json.loads(assignments_path.read_text(encoding="utf-8"))

    output_path = args.output.resolve() if args.output else analysis_dir / _default_output_name(args.mode)
    if args.mode == "compare":
        write_markmap_html(output_path, assignments=assignments, title=args.title)
    else:
        agglomerative_transform = _load_transform_space(
            analysis_dir / "embeddings.npy",
            transform_name=assignments["winners"]["agglomerative"]["run"]["transform_name"],
        )
        hierarchy_view = build_agglomerative_hierarchy_view(
            agglomerative_winner=assignments["winners"]["agglomerative"],
            documents=_load_documents(analysis_dir / "documents.jsonl"),
            lda_result=_load_lda_result(analysis_dir / "lda_topics.json"),
            transformed_embeddings=agglomerative_transform.embeddings,
            distance_metric=agglomerative_transform.distance_metric,
        )
        write_agglomerative_hierarchy_html(
            output_path,
            hierarchy_view=hierarchy_view,
            title=args.title,
        )
    print(f"Wrote {output_path}")


def _default_output_name(mode: str) -> str:
    return "vis_agg.html" if mode == "agglomerative" else "vis.html"


def _load_documents(path: Path) -> list[AnalysisDocument]:
    documents: list[AnalysisDocument] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            documents.append(
                AnalysisDocument(
                    paper_id=record["paper_id"],
                    arxiv_id=record["arxiv_id"],
                    title=record["title"],
                    category=record["category"],
                    subcategory=record["subcategory"],
                    selection_bucket=record["selection_bucket"],
                    source_splits=list(record["source_splits"]),
                    pdf_path=Path(record["pdf_path"]),
                    extraction_source=record["extraction_source"],
                    extracted_char_count=int(record["extracted_char_count"]),
                    embedding_char_count=int(record["embedding_char_count"]),
                    topic_model_char_count=int(record["topic_model_char_count"]),
                    text_sha256=record["text_sha256"],
                    embedding_body=record["embedding_body"],
                    embedding_text=record["embedding_text"],
                    topic_model_text=record["topic_model_text"],
                    abstract_excerpt=record["abstract_excerpt"],
                    extraction_error=record.get("extraction_error"),
                )
            )
    return documents


def _load_lda_result(path: Path) -> LdaTopicResult:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return LdaTopicResult(
        topic_count=int(payload["topic_count"]),
        top_terms_per_topic=int(payload["top_terms_per_topic"]),
        vectorizer_params=dict(payload["vectorizer_params"]),
        topics=[
            LdaTopic(topic_id=int(item["topic_id"]), top_terms=list(item["top_terms"]))
            for item in payload["topics"]
        ],
        dominant_topics=[int(item["dominant_topic"]) for item in payload["documents"]],
        document_topic_matrix=np.asarray(
            [item["topic_distribution"] for item in payload["documents"]],
            dtype=float,
        ),
    )


def _load_transform_space(path: Path, *, transform_name: str):
    embeddings = np.load(path)
    normalized_embeddings = normalize(embeddings)
    transform_spaces = _build_transform_spaces(normalized_embeddings)
    return transform_spaces[transform_name]


if __name__ == "__main__":
    main()
