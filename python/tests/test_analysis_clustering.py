from __future__ import annotations

import numpy as np

from syp_paperfetch.analysis.clustering import (
    _silhouette_or_none,
    run_clustering_benchmark,
    select_best_run,
    select_label_recovery_run,
)
from syp_paperfetch.analysis.models import ClusteringBenchmarkConfig, ClusteringRunResult


def test_clustering_benchmark_finds_high_quality_label_recovery_run() -> None:
    embeddings = np.asarray(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [5.0, 5.0],
            [5.1, 5.0],
            [5.0, 5.1],
        ],
        dtype=np.float32,
    )
    truth = ["A", "A", "A", "B", "B", "B"]

    evaluation = run_clustering_benchmark(
        embeddings,
        truth,
        config=ClusteringBenchmarkConfig(profile="fast", fine_grained_cluster_range=(2, 4)),
    )
    best_run = select_label_recovery_run(evaluation.runs)

    assert evaluation.runs
    assert best_run.ari >= 0.9
    assert best_run.nmi >= 0.9
    assert evaluation.transform_embeddings
    assert evaluation.transform_projections


def test_silhouette_is_none_when_only_one_non_noise_cluster() -> None:
    reduced = np.asarray([[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]], dtype=np.float32)

    assert _silhouette_or_none(reduced, [0, 0, -1]) is None


def test_fine_grained_ranking_prefers_in_band_runs() -> None:
    coarse = ClusteringRunResult.from_labels(
        method="kmeans",
        method_family="centroid",
        transform_name="raw_cosine",
        params={"n_clusters": 4},
        labels=[0] * 8 + [1] * 8 + [2] * 8 + [3] * 8,
        ari=0.9,
        nmi=0.9,
        v_measure=0.9,
        homogeneity=0.9,
        completeness=0.9,
        silhouette_score=0.4,
        noise_label=None,
    )
    coarse.topic_purity = 0.9
    fine = ClusteringRunResult.from_labels(
        method="kmeans",
        method_family="centroid",
        transform_name="umap_10",
        params={"n_clusters": 8},
        labels=[index // 4 for index in range(32)],
        ari=0.5,
        nmi=0.5,
        v_measure=0.5,
        homogeneity=0.5,
        completeness=0.5,
        silhouette_score=0.3,
        noise_label=None,
    )
    fine.topic_purity = 0.7

    best_run = select_best_run([coarse, fine], cluster_range=(6, 16))

    assert best_run is fine
