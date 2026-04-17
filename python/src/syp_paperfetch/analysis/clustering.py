from __future__ import annotations

from typing import Iterable

import hdbscan
import numpy as np
from sklearn.cluster import DBSCAN, OPTICS
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.preprocessing import normalize

from .models import ClusteringEvaluation, ClusteringRunResult

DBSCAN_EPS_VALUES = (0.3, 0.5, 0.7, 0.9, 1.1)
DBSCAN_MIN_SAMPLES = (2, 3, 4)
OPTICS_MIN_SAMPLES = (2, 3, 4)
OPTICS_XI_VALUES = (0.03, 0.05, 0.1)
HDBSCAN_MIN_CLUSTER_SIZES = (2, 3, 4, 5)
HDBSCAN_MIN_SAMPLES = (1, 2, 3)
RANDOM_STATE = 7


def run_density_clustering(
    embeddings: np.ndarray,
    truth_labels: list[str],
) -> ClusteringEvaluation:
    normalized_embeddings = normalize(embeddings)
    reduced_embeddings = _reduce_dimensions(normalized_embeddings)
    projection_2d = _project_embeddings(normalized_embeddings)

    runs: list[ClusteringRunResult] = []
    runs.extend(_run_dbscan(reduced_embeddings, truth_labels))
    runs.extend(_run_optics(reduced_embeddings, truth_labels))
    runs.extend(_run_hdbscan(reduced_embeddings, truth_labels))

    return ClusteringEvaluation(
        normalized_embeddings=normalized_embeddings,
        reduced_embeddings=reduced_embeddings,
        projection_2d=projection_2d,
        runs=runs,
        truth_labels=truth_labels,
    )


def select_best_run(runs: Iterable[ClusteringRunResult]) -> ClusteringRunResult:
    ranked = sorted(runs, key=lambda item: item.ranking_key(), reverse=True)
    if not ranked:
        raise ValueError("no clustering runs were produced")
    return ranked[0]


def _run_dbscan(
    reduced_embeddings: np.ndarray,
    truth_labels: list[str],
) -> list[ClusteringRunResult]:
    runs: list[ClusteringRunResult] = []
    for eps in DBSCAN_EPS_VALUES:
        for min_samples in DBSCAN_MIN_SAMPLES:
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(reduced_embeddings)
            runs.append(
                _evaluate_cluster_labels(
                    method="dbscan",
                    params={"eps": eps, "min_samples": min_samples},
                    labels=labels.tolist(),
                    reduced_embeddings=reduced_embeddings,
                    truth_labels=truth_labels,
                )
            )
    return runs


def _run_optics(
    reduced_embeddings: np.ndarray,
    truth_labels: list[str],
) -> list[ClusteringRunResult]:
    runs: list[ClusteringRunResult] = []
    for min_samples in OPTICS_MIN_SAMPLES:
        for xi in OPTICS_XI_VALUES:
            labels = OPTICS(min_samples=min_samples, xi=xi).fit_predict(reduced_embeddings)
            runs.append(
                _evaluate_cluster_labels(
                    method="optics",
                    params={"min_samples": min_samples, "xi": xi},
                    labels=labels.tolist(),
                    reduced_embeddings=reduced_embeddings,
                    truth_labels=truth_labels,
                )
            )
    return runs


def _run_hdbscan(
    reduced_embeddings: np.ndarray,
    truth_labels: list[str],
) -> list[ClusteringRunResult]:
    runs: list[ClusteringRunResult] = []
    for min_cluster_size in HDBSCAN_MIN_CLUSTER_SIZES:
        for min_samples in HDBSCAN_MIN_SAMPLES:
            labels = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
            ).fit_predict(reduced_embeddings)
            runs.append(
                _evaluate_cluster_labels(
                    method="hdbscan",
                    params={
                        "min_cluster_size": min_cluster_size,
                        "min_samples": min_samples,
                    },
                    labels=labels.tolist(),
                    reduced_embeddings=reduced_embeddings,
                    truth_labels=truth_labels,
                )
            )
    return runs


def _evaluate_cluster_labels(
    *,
    method: str,
    params: dict[str, object],
    labels: list[int],
    reduced_embeddings: np.ndarray,
    truth_labels: list[str],
) -> ClusteringRunResult:
    silhouette = _silhouette_or_none(reduced_embeddings, labels)
    return ClusteringRunResult.from_labels(
        method=method,
        params=params,
        labels=labels,
        ari=float(adjusted_rand_score(truth_labels, labels)),
        nmi=float(normalized_mutual_info_score(truth_labels, labels)),
        v_measure=float(v_measure_score(truth_labels, labels)),
        homogeneity=float(homogeneity_score(truth_labels, labels)),
        completeness=float(completeness_score(truth_labels, labels)),
        silhouette_score=silhouette,
    )


def _silhouette_or_none(
    reduced_embeddings: np.ndarray,
    labels: list[int],
) -> float | None:
    mask = np.asarray([label != -1 for label in labels], dtype=bool)
    usable_labels = [label for label in labels if label != -1]
    if len(set(usable_labels)) < 2 or mask.sum() <= len(set(usable_labels)):
        return None
    return float(silhouette_score(reduced_embeddings[mask], usable_labels))


def _reduce_dimensions(embeddings: np.ndarray) -> np.ndarray:
    n_samples, n_features = embeddings.shape
    target_dims = min(20, n_samples - 1, n_features)
    if target_dims <= 0 or target_dims >= n_features:
        return embeddings
    return PCA(n_components=target_dims, random_state=RANDOM_STATE).fit_transform(embeddings)


def _project_embeddings(embeddings: np.ndarray) -> np.ndarray:
    n_samples, n_features = embeddings.shape
    target_dims = min(2, n_samples, n_features)
    if target_dims <= 0:
        return np.zeros((n_samples, 2), dtype=np.float32)

    projected = PCA(n_components=target_dims, random_state=RANDOM_STATE).fit_transform(embeddings)
    if target_dims == 1:
        return np.column_stack((projected[:, 0], np.zeros(n_samples)))
    return projected
