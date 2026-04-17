from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from matplotlib import pyplot as plt

from .clustering import (
    ClusteringEvaluation,
    run_clustering_benchmark,
    select_best_run,
    select_label_recovery_run,
)
from .dataset import DEFAULT_MAX_EMBEDDING_CHARS, build_analysis_corpus
from .embeddings import embed_documents
from .models import (
    AnalysisDocument,
    ClusteringBenchmarkConfig,
    ClusteringRunResult,
    EmbeddingArtifacts,
    EmbeddingClientConfig,
    LdaTopicResult,
)
from .topics import annotate_clusters_with_topics, fit_lda_topics
from .visualization import build_best_cluster_assignments


@dataclass(slots=True)
class AnalysisRunResult:
    output_dir: Path
    documents: list[AnalysisDocument]
    embeddings: EmbeddingArtifacts
    clustering: ClusteringEvaluation
    lda_topics: LdaTopicResult
    best_run: ClusteringRunResult
    fine_grained_best_run: ClusteringRunResult
    agglomerative_best_run: ClusteringRunResult
    label_recovery_best_run: ClusteringRunResult


def run_embedding_analysis(
    *,
    manifest_path: Path,
    embedding_config: EmbeddingClientConfig,
    cache_root: Path | None = None,
    output_root: Path | None = None,
    force_download: bool = False,
    max_embedding_chars: int = DEFAULT_MAX_EMBEDDING_CHARS,
    lda_topics: int = 4,
    clustering_config: ClusteringBenchmarkConfig | None = None,
) -> AnalysisRunResult:
    benchmark_config = clustering_config or ClusteringBenchmarkConfig()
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
    clustering = run_clustering_benchmark(
        embeddings.matrix,
        truth_labels=[document.category for document in documents],
        config=benchmark_config,
    )
    lda_result = fit_lda_topics(documents, n_topics=lda_topics)
    annotate_clusters_with_topics(clustering.runs, documents=documents, lda_result=lda_result)
    fine_grained_best_run = select_best_run(
        clustering.runs,
        cluster_range=benchmark_config.fine_grained_cluster_range,
    )
    agglomerative_runs = [
        run
        for run in clustering.runs
        if run.method.startswith("agglomerative_")
    ]
    agglomerative_best_run = (
        select_best_run(
            agglomerative_runs,
            cluster_range=benchmark_config.fine_grained_cluster_range,
        )
        if agglomerative_runs
        else fine_grained_best_run
    )
    label_recovery_best_run = select_label_recovery_run(clustering.runs)
    best_run = fine_grained_best_run

    _write_cluster_artifacts(
        output_dir,
        clustering,
        fine_grained_best_run=fine_grained_best_run,
        agglomerative_best_run=agglomerative_best_run,
        label_recovery_best_run=label_recovery_best_run,
        benchmark_config=benchmark_config,
    )
    _write_lda_topics(output_dir / "lda_topics.json", lda_result, documents)
    _write_best_cluster_assignments(
        output_dir / "best_cluster_assignments.json",
        fine_grained_best_run=fine_grained_best_run,
        agglomerative_best_run=agglomerative_best_run,
        label_recovery_best_run=label_recovery_best_run,
        documents=documents,
        lda_result=lda_result,
    )
    _write_summary(
        output_dir / "summary.md",
        documents=documents,
        embeddings=embeddings,
        clustering=clustering,
        fine_grained_best_run=fine_grained_best_run,
        agglomerative_best_run=agglomerative_best_run,
        label_recovery_best_run=label_recovery_best_run,
        lda_result=lda_result,
        benchmark_config=benchmark_config,
    )
    _write_projection_plot(
        output_dir / "plot_true_categories.png",
        clustering.transform_projections["umap_2"],
        [document.category for document in documents],
        title="SciJudgeBench Diverse: true categories",
    )
    _write_projection_plot(
        output_dir / "plot_best_fine_grained_clusters.png",
        _projection_for_run(clustering, fine_grained_best_run),
        [str(label) if label != -1 else "noise" for label in fine_grained_best_run.labels],
        title=(
            "SciJudgeBench Diverse: best fine-grained clusters "
            f"({fine_grained_best_run.method} on {fine_grained_best_run.transform_name})"
        ),
    )
    _write_projection_plot(
        output_dir / "plot_best_label_recovery_clusters.png",
        _projection_for_run(clustering, label_recovery_best_run),
        [str(label) if label != -1 else "noise" for label in label_recovery_best_run.labels],
        title=(
            "SciJudgeBench Diverse: best label-recovery clusters "
            f"({label_recovery_best_run.method} on {label_recovery_best_run.transform_name})"
        ),
    )
    _write_projection_plot(
        output_dir / "plot_best_clusters.png",
        _projection_for_run(clustering, fine_grained_best_run),
        [str(label) if label != -1 else "noise" for label in fine_grained_best_run.labels],
        title=(
            "SciJudgeBench Diverse: best fine-grained clusters "
            f"({fine_grained_best_run.method} on {fine_grained_best_run.transform_name})"
        ),
    )

    return AnalysisRunResult(
        output_dir=output_dir,
        documents=documents,
        embeddings=embeddings,
        clustering=clustering,
        lda_topics=lda_result,
        best_run=best_run,
        fine_grained_best_run=fine_grained_best_run,
        agglomerative_best_run=agglomerative_best_run,
        label_recovery_best_run=label_recovery_best_run,
    )


def _write_documents(path: Path, documents: list[AnalysisDocument]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(document.to_record(), sort_keys=True))
            handle.write("\n")


def _write_cluster_artifacts(
    output_dir: Path,
    clustering: ClusteringEvaluation,
    *,
    fine_grained_best_run: ClusteringRunResult,
    agglomerative_best_run: ClusteringRunResult,
    label_recovery_best_run: ClusteringRunResult,
    benchmark_config: ClusteringBenchmarkConfig,
) -> None:
    records = [_cluster_record(run) for run in clustering.runs]
    cluster_runs_path = output_dir / "cluster_runs.json"
    cluster_runs_path.write_text(
        json.dumps(
            {
                "projection_source": "transform_specific",
                "projection_dimensions": int(clustering.transform_projections["umap_2"].shape[1]),
                "reduced_dimensions": int(clustering.reduced_embeddings.shape[1]),
                "benchmark_config": benchmark_config.to_record(),
                "best_run": _cluster_record(fine_grained_best_run),
                "fine_grained_best_run": _cluster_record(fine_grained_best_run),
                "agglomerative_best_run": _cluster_record(agglomerative_best_run),
                "label_recovery_best_run": _cluster_record(label_recovery_best_run),
                "runs": records,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    dataframe = pd.DataFrame(records)
    if not dataframe.empty:
        dataframe["fine_grained_rank"] = _rank_runs(
            clustering.runs,
            strategy="fine_grained",
            cluster_range=benchmark_config.fine_grained_cluster_range,
        )
        dataframe["label_recovery_rank"] = _rank_runs(
            clustering.runs,
            strategy="label_recovery",
            cluster_range=benchmark_config.fine_grained_cluster_range,
        )
        dataframe = dataframe.sort_values(by=["fine_grained_rank", "label_recovery_rank"])
    dataframe.to_csv(output_dir / "cluster_runs.csv", index=False)


def _write_lda_topics(
    path: Path,
    lda_result: LdaTopicResult,
    documents: list[AnalysisDocument],
) -> None:
    path.write_text(
        json.dumps(lda_result.to_record(documents), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_best_cluster_assignments(
    path: Path,
    *,
    fine_grained_best_run: ClusteringRunResult,
    agglomerative_best_run: ClusteringRunResult,
    label_recovery_best_run: ClusteringRunResult,
    documents: list[AnalysisDocument],
    lda_result: LdaTopicResult,
) -> None:
    assignments = build_best_cluster_assignments(
        fine_grained_best_run=fine_grained_best_run,
        agglomerative_best_run=agglomerative_best_run,
        label_recovery_best_run=label_recovery_best_run,
        documents=documents,
        lda_result=lda_result,
    )
    path.write_text(json.dumps(assignments, indent=2, sort_keys=True), encoding="utf-8")


def _write_summary(
    path: Path,
    *,
    documents: list[AnalysisDocument],
    embeddings: EmbeddingArtifacts,
    clustering: ClusteringEvaluation,
    fine_grained_best_run: ClusteringRunResult,
    agglomerative_best_run: ClusteringRunResult,
    label_recovery_best_run: ClusteringRunResult,
    lda_result: LdaTopicResult,
    benchmark_config: ClusteringBenchmarkConfig,
) -> None:
    dataframe = pd.DataFrame([_cluster_record(run) for run in clustering.runs])
    if not dataframe.empty:
        fine_grained_rows = _top_runs_table(
            clustering.runs,
            strategy="fine_grained",
            cluster_range=benchmark_config.fine_grained_cluster_range,
        )
        label_recovery_rows = _top_runs_table(
            clustering.runs,
            strategy="label_recovery",
            cluster_range=benchmark_config.fine_grained_cluster_range,
        )
    else:
        fine_grained_rows = dataframe
        label_recovery_rows = dataframe

    lines = [
        "# Embedding Analysis Summary",
        "",
        f"- Documents analyzed: `{len(documents)}`",
        f"- Embedding model: `{embeddings.metadata.get('model', 'unknown')}`",
        f"- Embedding strategy: `{embeddings.metadata.get('embedding_strategy', 'single-pass')}`",
        f"- Embedding cache hit: `{'yes' if embeddings.loaded_from_cache else 'no'}`",
        f"- Embedding chunks: `{embeddings.metadata.get('chunk_count', len(documents))}`",
        f"- LDA topic count: `{lda_result.topic_count}`",
        f"- Clustering profile: `{benchmark_config.profile}`",
        "- Fine-grained cluster target: "
        f"`{benchmark_config.fine_grained_cluster_range[0]}..{benchmark_config.fine_grained_cluster_range[1]}`",
        "",
        "## Best Fine-Grained Run",
        "",
        f"- Method: `{fine_grained_best_run.method}`",
        f"- Transform: `{fine_grained_best_run.transform_name}`",
        f"- Family: `{fine_grained_best_run.method_family}`",
        f"- Params: `{json.dumps(fine_grained_best_run.params, sort_keys=True)}`",
        f"- Non-noise clusters: `{fine_grained_best_run.non_noise_cluster_count}`",
        f"- ARI vs category: `{fine_grained_best_run.ari:.4f}`",
        f"- NMI vs category: `{fine_grained_best_run.nmi:.4f}`",
        f"- Noise fraction: `{fine_grained_best_run.noise_fraction:.4f}`",
        f"- Topic purity: `{_format_optional(fine_grained_best_run.topic_purity)}`",
        "",
        "## Best Agglomerative Run",
        "",
        f"- Method: `{agglomerative_best_run.method}`",
        f"- Transform: `{agglomerative_best_run.transform_name}`",
        f"- Family: `{agglomerative_best_run.method_family}`",
        f"- Params: `{json.dumps(agglomerative_best_run.params, sort_keys=True)}`",
        f"- Non-noise clusters: `{agglomerative_best_run.non_noise_cluster_count}`",
        f"- ARI vs category: `{agglomerative_best_run.ari:.4f}`",
        f"- NMI vs category: `{agglomerative_best_run.nmi:.4f}`",
        f"- Noise fraction: `{agglomerative_best_run.noise_fraction:.4f}`",
        f"- Topic purity: `{_format_optional(agglomerative_best_run.topic_purity)}`",
        "",
        "## Best Label-Recovery Run",
        "",
        f"- Method: `{label_recovery_best_run.method}`",
        f"- Transform: `{label_recovery_best_run.transform_name}`",
        f"- Family: `{label_recovery_best_run.method_family}`",
        f"- Params: `{json.dumps(label_recovery_best_run.params, sort_keys=True)}`",
        f"- Non-noise clusters: `{label_recovery_best_run.non_noise_cluster_count}`",
        f"- ARI vs category: `{label_recovery_best_run.ari:.4f}`",
        f"- NMI vs category: `{label_recovery_best_run.nmi:.4f}`",
        f"- Noise fraction: `{label_recovery_best_run.noise_fraction:.4f}`",
        f"- Topic purity: `{_format_optional(label_recovery_best_run.topic_purity)}`",
        "",
        "## Top LDA Topics",
        "",
    ]
    for topic in lda_result.topics:
        lines.append(f"- Topic {topic.topic_id}: `{', '.join(topic.top_terms)}`")

    lines.extend(["", "## Top Fine-Grained Runs", ""])
    if fine_grained_rows.empty:
        lines.append("No cluster runs were produced.")
    else:
        lines.extend(_markdown_table_from_dataframe(fine_grained_rows))

    lines.extend(["", "## Top Label-Recovery Runs", ""])
    if label_recovery_rows.empty:
        lines.append("No cluster runs were produced.")
    else:
        lines.extend(_markdown_table_from_dataframe(label_recovery_rows))

    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def _write_projection_plot(
    path: Path,
    projection: np.ndarray,
    labels: list[str],
    *,
    title: str,
) -> None:
    figure, axis = plt.subplots(figsize=(9, 6))
    unique_labels = sorted(set(labels))
    cmap = plt.get_cmap("tab20")
    for index, label in enumerate(unique_labels):
        mask = np.asarray([item == label for item in labels], dtype=bool)
        axis.scatter(
            projection[mask, 0],
            projection[mask, 1],
            label=label,
            alpha=0.85,
            s=48,
            color=cmap(index % max(cmap.N, 1)),
        )
    axis.set_title(title)
    axis.set_xlabel("PC1")
    axis.set_ylabel("PC2")
    axis.legend(loc="best", fontsize="small")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _cluster_record(run: ClusteringRunResult) -> dict[str, Any]:
    record = run.to_record()
    for key, value in run.params.items():
        record[f"param_{key}"] = value
    return record


def _rank_runs(
    runs: list[ClusteringRunResult],
    *,
    strategy: str,
    cluster_range: tuple[int, int],
) -> list[int]:
    if strategy == "fine_grained":
        ranking = sorted(
            enumerate(runs),
            key=lambda item: item[1].fine_grained_ranking_key(cluster_range),
            reverse=True,
        )
    else:
        ranking = sorted(
            enumerate(runs),
            key=lambda item: item[1].label_recovery_ranking_key(),
            reverse=True,
        )

    rank_by_index = {index: rank for rank, (index, _) in enumerate(ranking, start=1)}
    return [rank_by_index[index] for index in range(len(runs))]


def _top_runs_table(
    runs: list[ClusteringRunResult],
    *,
    strategy: str,
    cluster_range: tuple[int, int],
) -> pd.DataFrame:
    dataframe = pd.DataFrame([_cluster_record(run) for run in runs])
    if dataframe.empty:
        return dataframe

    if strategy == "fine_grained":
        ranked = sorted(
            runs,
            key=lambda item: item.fine_grained_ranking_key(cluster_range),
            reverse=True,
        )
    else:
        ranked = sorted(runs, key=lambda item: item.label_recovery_ranking_key(), reverse=True)

    top_records = [_cluster_record(run) for run in ranked[:5]]
    return pd.DataFrame(top_records)


def _projection_for_run(
    clustering: ClusteringEvaluation,
    run: ClusteringRunResult,
) -> np.ndarray:
    return clustering.transform_projections[run.transform_name]


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _markdown_table_from_dataframe(dataframe: pd.DataFrame) -> list[str]:
    headers = list(dataframe.columns)
    rows = [
        [
            _markdown_cell(value)
            for value in row
        ]
        for row in dataframe.itertuples(index=False, name=None)
    ]
    header_row = "| " + " | ".join(headers) + " |"
    separator_row = "| " + " | ".join(["---"] * len(headers)) + " |"
    value_rows = ["| " + " | ".join(row) + " |" for row in rows]
    return [header_row, separator_row, *value_rows]


def _markdown_cell(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
