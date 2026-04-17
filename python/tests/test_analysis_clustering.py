from __future__ import annotations

import numpy as np

from syp_paperfetch.analysis.clustering import _silhouette_or_none, run_density_clustering, select_best_run


def test_density_clustering_finds_high_quality_run() -> None:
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

    evaluation = run_density_clustering(embeddings, truth)
    best_run = select_best_run(evaluation.runs)

    assert evaluation.runs
    assert best_run.ari >= 0.9
    assert best_run.nmi >= 0.9


def test_silhouette_is_none_when_only_one_non_noise_cluster() -> None:
    reduced = np.asarray([[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]], dtype=np.float32)

    assert _silhouette_or_none(reduced, [0, 0, -1]) is None
