from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Iterable

import hdbscan
import numpy as np
from sklearn.cluster import (
    AgglomerativeClustering,
    Birch,
    BisectingKMeans,
    DBSCAN,
    KMeans,
    OPTICS,
    SpectralClustering,
)
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from umap import UMAP

from .models import ClusteringBenchmarkConfig, ClusteringEvaluation, ClusteringRunResult

DBSCAN_EPS_VALUES_FULL = (0.3, 0.5, 0.7, 0.9, 1.1)
DBSCAN_MIN_SAMPLES_FULL = (2, 3, 4)
OPTICS_MIN_SAMPLES_FULL = (2, 3, 4)
OPTICS_XI_VALUES_FULL = (0.03, 0.05, 0.1)
HDBSCAN_MIN_CLUSTER_SIZES_FULL = (2, 3, 4, 5, 8)
HDBSCAN_MIN_SAMPLES_FULL = (1, 2, 3)
CLUSTER_COUNTS_FULL = (6, 8, 10, 12, 16)
NEIGHBOR_COUNTS_FULL = (5, 8, 12)
BIRCH_THRESHOLDS_FULL = (0.3, 0.5, 0.7)
GMM_COVARIANCE_TYPES_FULL = ("diag", "full")

DBSCAN_EPS_VALUES_FAST = (0.5, 0.9)
DBSCAN_MIN_SAMPLES_FAST = (2, 4)
OPTICS_MIN_SAMPLES_FAST = (2, 4)
OPTICS_XI_VALUES_FAST = (0.05,)
HDBSCAN_MIN_CLUSTER_SIZES_FAST = (3, 5, 8)
HDBSCAN_MIN_SAMPLES_FAST = (1, 2)
CLUSTER_COUNTS_FAST = (8, 12)
NEIGHBOR_COUNTS_FAST = (8,)
BIRCH_THRESHOLDS_FAST = (0.5,)
GMM_COVARIANCE_TYPES_FAST = ("diag",)

RAW_TRANSFORM_NAME = "raw_cosine"
PCA_TRANSFORM_NAME = "pca_20"
UMAP_TRANSFORM_NAME = "umap_10"
UMAP_2D_TRANSFORM_NAME = "umap_2"
RANDOM_STATE = 7
UMAP_MIN_DIST = 0.0
UMAP_N_NEIGHBORS = 10
CURRENT_BEST_AGGLOMERATIVE_CLUSTER_COUNT = 16
CURRENT_BEST_AGGLOMERATIVE_LINKAGE = "ward"
CURRENT_BEST_AGGLOMERATIVE_TRANSFORM_NAME = UMAP_TRANSFORM_NAME


@dataclass(slots=True)
class TransformSpace:
    name: str
    embeddings: np.ndarray
    projection_2d: np.ndarray
    distance_metric: str


@dataclass(slots=True)
class BenchmarkGrid:
    dbscan_eps_values: tuple[float, ...]
    dbscan_min_samples: tuple[int, ...]
    optics_min_samples: tuple[int, ...]
    optics_xi_values: tuple[float, ...]
    hdbscan_min_cluster_sizes: tuple[int, ...]
    hdbscan_min_samples: tuple[int, ...]
    cluster_counts: tuple[int, ...]
    neighbor_counts: tuple[int, ...]
    birch_thresholds: tuple[float, ...]
    gmm_covariance_types: tuple[str, ...]


def run_clustering_benchmark(
    embeddings: np.ndarray,
    truth_labels: list[str],
    *,
    config: ClusteringBenchmarkConfig | None = None,
) -> ClusteringEvaluation:
    benchmark_config = config or ClusteringBenchmarkConfig()
    normalized_embeddings = normalize(embeddings)
    transform_spaces = _build_transform_spaces(normalized_embeddings)
    grid = _benchmark_grid(benchmark_config.profile)

    runs: list[ClusteringRunResult] = []
    for space in transform_spaces.values():
        runs.extend(_run_density_methods(space, truth_labels, grid))
        runs.extend(_run_graph_methods(space, truth_labels, grid))
        runs.extend(_run_centroid_methods(space, truth_labels, grid))
        runs.extend(_run_hierarchical_methods(space, truth_labels, grid))
        runs.extend(_run_mixture_methods(space, truth_labels, grid))

    return ClusteringEvaluation(
        normalized_embeddings=normalized_embeddings,
        transform_embeddings={name: space.embeddings for name, space in transform_spaces.items()},
        transform_projections={name: space.projection_2d for name, space in transform_spaces.items()},
        transform_metrics={name: space.distance_metric for name, space in transform_spaces.items()},
        reduced_embeddings=transform_spaces[PCA_TRANSFORM_NAME].embeddings,
        projection_2d=transform_spaces[PCA_TRANSFORM_NAME].projection_2d,
        runs=runs,
        truth_labels=truth_labels,
    )


def run_density_clustering(
    embeddings: np.ndarray,
    truth_labels: list[str],
) -> ClusteringEvaluation:
    return run_clustering_benchmark(embeddings, truth_labels)


def build_transform_spaces(embeddings: np.ndarray) -> dict[str, TransformSpace]:
    normalized_embeddings = normalize(embeddings)
    return _build_transform_spaces(normalized_embeddings)


def run_current_best_agglomerative(
    embeddings: np.ndarray,
    truth_labels: list[str],
) -> tuple[ClusteringRunResult, dict[str, TransformSpace]]:
    if embeddings.shape[0] < 2:
        raise ValueError("current best agglomerative clustering requires at least 2 documents")

    transform_spaces = build_transform_spaces(embeddings)
    space = transform_spaces[CURRENT_BEST_AGGLOMERATIVE_TRANSFORM_NAME]
    n_clusters = min(CURRENT_BEST_AGGLOMERATIVE_CLUSTER_COUNT, space.embeddings.shape[0])
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=CURRENT_BEST_AGGLOMERATIVE_LINKAGE,
    )
    run = _safe_fit_predict(
        model=model,
        method=f"agglomerative_{CURRENT_BEST_AGGLOMERATIVE_LINKAGE}",
        method_family="hierarchical",
        transform_name=space.name,
        params={
            "n_clusters": n_clusters,
            "linkage": CURRENT_BEST_AGGLOMERATIVE_LINKAGE,
        },
        space=space,
        truth_labels=truth_labels,
        noise_label=None,
    )
    if run is None:
        raise ValueError("current best agglomerative clustering did not produce a valid run")
    return run, transform_spaces


def select_best_run(
    runs: Iterable[ClusteringRunResult],
    *,
    cluster_range: tuple[int, int] = (6, 16),
) -> ClusteringRunResult:
    ranked = sorted(
        runs,
        key=lambda item: item.fine_grained_ranking_key(cluster_range),
        reverse=True,
    )
    if not ranked:
        raise ValueError("no clustering runs were produced")
    return ranked[0]


def select_label_recovery_run(runs: Iterable[ClusteringRunResult]) -> ClusteringRunResult:
    ranked = sorted(runs, key=lambda item: item.label_recovery_ranking_key(), reverse=True)
    if not ranked:
        raise ValueError("no clustering runs were produced")
    return ranked[0]


def _run_density_methods(
    space: TransformSpace,
    truth_labels: list[str],
    grid: BenchmarkGrid,
) -> list[ClusteringRunResult]:
    runs: list[ClusteringRunResult] = []
    for eps in grid.dbscan_eps_values:
        for min_samples in grid.dbscan_min_samples:
            model = DBSCAN(eps=eps, min_samples=min_samples, metric=space.distance_metric)
            run = _safe_fit_predict(
                model=model,
                method="dbscan",
                method_family="density",
                transform_name=space.name,
                params={"eps": eps, "min_samples": min_samples},
                space=space,
                truth_labels=truth_labels,
            )
            if run is not None:
                runs.append(run)

    for min_samples in grid.optics_min_samples:
        for xi in grid.optics_xi_values:
            model = OPTICS(min_samples=min_samples, xi=xi, metric=space.distance_metric)
            run = _safe_fit_predict(
                model=model,
                method="optics",
                method_family="density",
                transform_name=space.name,
                params={"min_samples": min_samples, "xi": xi},
                space=space,
                truth_labels=truth_labels,
            )
            if run is not None:
                runs.append(run)

    for min_cluster_size in grid.hdbscan_min_cluster_sizes:
        for min_samples in grid.hdbscan_min_samples:
            model = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                metric=space.distance_metric,
            )
            run = _safe_fit_predict(
                model=model,
                method="hdbscan",
                method_family="density",
                transform_name=space.name,
                params={
                    "min_cluster_size": min_cluster_size,
                    "min_samples": min_samples,
                },
                space=space,
                truth_labels=truth_labels,
            )
            if run is not None:
                runs.append(run)

    return runs


def _run_graph_methods(
    space: TransformSpace,
    truth_labels: list[str],
    grid: BenchmarkGrid,
) -> list[ClusteringRunResult]:
    runs: list[ClusteringRunResult] = []
    sample_count = space.embeddings.shape[0]
    for n_clusters in _valid_cluster_counts(sample_count, grid.cluster_counts):
        for n_neighbors in _valid_neighbor_counts(sample_count, grid.neighbor_counts):
            spectral = SpectralClustering(
                n_clusters=n_clusters,
                affinity="nearest_neighbors",
                n_neighbors=n_neighbors,
                assign_labels="kmeans",
                random_state=RANDOM_STATE,
            )
            run = _safe_fit_predict(
                model=spectral,
                method="spectral_clustering",
                method_family="graph",
                transform_name=space.name,
                params={"n_clusters": n_clusters, "n_neighbors": n_neighbors},
                space=space,
                truth_labels=truth_labels,
            )
            if run is not None:
                runs.append(run)

            connectivity = _kneighbors_connectivity(space, n_neighbors=n_neighbors)
            average = AgglomerativeClustering(
                n_clusters=n_clusters,
                linkage="average",
                metric=space.distance_metric,
                connectivity=connectivity,
            )
            run = _safe_fit_predict(
                model=average,
                method="agglomerative_graph_average",
                method_family="graph",
                transform_name=space.name,
                params={
                    "n_clusters": n_clusters,
                    "n_neighbors": n_neighbors,
                    "linkage": "average",
                },
                space=space,
                truth_labels=truth_labels,
            )
            if run is not None:
                runs.append(run)

            if space.distance_metric == "euclidean":
                ward = AgglomerativeClustering(
                    n_clusters=n_clusters,
                    linkage="ward",
                    connectivity=connectivity,
                )
                run = _safe_fit_predict(
                    model=ward,
                    method="agglomerative_graph_ward",
                    method_family="graph",
                    transform_name=space.name,
                    params={
                        "n_clusters": n_clusters,
                        "n_neighbors": n_neighbors,
                        "linkage": "ward",
                    },
                    space=space,
                    truth_labels=truth_labels,
                )
                if run is not None:
                    runs.append(run)

    return runs


def _run_centroid_methods(
    space: TransformSpace,
    truth_labels: list[str],
    grid: BenchmarkGrid,
) -> list[ClusteringRunResult]:
    runs: list[ClusteringRunResult] = []
    sample_count = space.embeddings.shape[0]
    for n_clusters in _valid_cluster_counts(sample_count, grid.cluster_counts):
        kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init="auto")
        run = _safe_fit_predict(
            model=kmeans,
            method="kmeans",
            method_family="centroid",
            transform_name=space.name,
            params={"n_clusters": n_clusters},
            space=space,
            truth_labels=truth_labels,
            noise_label=None,
        )
        if run is not None:
            runs.append(run)

        bisecting = BisectingKMeans(
            n_clusters=n_clusters,
            random_state=RANDOM_STATE,
            bisecting_strategy="largest_cluster",
        )
        run = _safe_fit_predict(
            model=bisecting,
            method="bisecting_kmeans",
            method_family="centroid",
            transform_name=space.name,
            params={"n_clusters": n_clusters},
            space=space,
            truth_labels=truth_labels,
            noise_label=None,
        )
        if run is not None:
            runs.append(run)

        for threshold in grid.birch_thresholds:
            birch = Birch(n_clusters=n_clusters, threshold=threshold)
            run = _safe_fit_predict(
                model=birch,
                method="birch",
                method_family="centroid",
                transform_name=space.name,
                params={"n_clusters": n_clusters, "threshold": threshold},
                space=space,
                truth_labels=truth_labels,
                noise_label=None,
            )
            if run is not None:
                runs.append(run)

    return runs


def _run_hierarchical_methods(
    space: TransformSpace,
    truth_labels: list[str],
    grid: BenchmarkGrid,
) -> list[ClusteringRunResult]:
    runs: list[ClusteringRunResult] = []
    sample_count = space.embeddings.shape[0]
    for n_clusters in _valid_cluster_counts(sample_count, grid.cluster_counts):
        average = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage="average",
            metric=space.distance_metric,
        )
        run = _safe_fit_predict(
            model=average,
            method="agglomerative_average",
            method_family="hierarchical",
            transform_name=space.name,
            params={"n_clusters": n_clusters, "linkage": "average"},
            space=space,
            truth_labels=truth_labels,
            noise_label=None,
        )
        if run is not None:
            runs.append(run)

        if space.distance_metric == "euclidean":
            ward = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
            run = _safe_fit_predict(
                model=ward,
                method="agglomerative_ward",
                method_family="hierarchical",
                transform_name=space.name,
                params={"n_clusters": n_clusters, "linkage": "ward"},
                space=space,
                truth_labels=truth_labels,
                noise_label=None,
            )
            if run is not None:
                runs.append(run)

    return runs


def _run_mixture_methods(
    space: TransformSpace,
    truth_labels: list[str],
    grid: BenchmarkGrid,
) -> list[ClusteringRunResult]:
    runs: list[ClusteringRunResult] = []
    sample_count = space.embeddings.shape[0]
    for n_clusters in _valid_cluster_counts(sample_count, grid.cluster_counts):
        for covariance_type in grid.gmm_covariance_types:
            mixture = GaussianMixture(
                n_components=n_clusters,
                covariance_type=covariance_type,
                random_state=RANDOM_STATE,
            )
            run = _safe_fit_predict(
                model=mixture,
                method="gaussian_mixture",
                method_family="mixture",
                transform_name=space.name,
                params={"n_clusters": n_clusters, "covariance_type": covariance_type},
                space=space,
                truth_labels=truth_labels,
                noise_label=None,
            )
            if run is not None:
                runs.append(run)

    return runs


def _safe_fit_predict(
    *,
    model: object,
    method: str,
    method_family: str,
    transform_name: str,
    params: dict[str, object],
    space: TransformSpace,
    truth_labels: list[str],
    noise_label: int | None = -1,
) -> ClusteringRunResult | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            labels = _fit_predict(model, space.embeddings)
    except Exception:
        return None

    labels_list = [int(value) for value in labels]
    silhouette = _silhouette_or_none(
        space.embeddings,
        labels_list,
        metric=space.distance_metric,
        noise_label=noise_label,
    )
    return ClusteringRunResult.from_labels(
        method=method,
        method_family=method_family,
        transform_name=transform_name,
        params=params,
        labels=labels_list,
        ari=float(adjusted_rand_score(truth_labels, labels_list)),
        nmi=float(normalized_mutual_info_score(truth_labels, labels_list)),
        v_measure=float(v_measure_score(truth_labels, labels_list)),
        homogeneity=float(homogeneity_score(truth_labels, labels_list)),
        completeness=float(completeness_score(truth_labels, labels_list)),
        silhouette_score=silhouette,
        noise_label=noise_label,
    )


def _fit_predict(model: object, embeddings: np.ndarray) -> list[int] | np.ndarray:
    if hasattr(model, "fit_predict"):
        return model.fit_predict(embeddings)
    if hasattr(model, "fit") and hasattr(model, "predict"):
        fitted = model.fit(embeddings)
        return fitted.predict(embeddings)
    raise TypeError("model does not support fit_predict or fit/predict")


def _silhouette_or_none(
    embeddings: np.ndarray,
    labels: list[int],
    *,
    metric: str = "euclidean",
    noise_label: int | None = -1,
) -> float | None:
    mask = np.asarray(
        [True if noise_label is None else label != noise_label for label in labels],
        dtype=bool,
    )
    usable_labels = [
        label
        for label in labels
        if noise_label is None or label != noise_label
    ]
    if len(set(usable_labels)) < 2 or mask.sum() <= len(set(usable_labels)):
        return None
    return float(silhouette_score(embeddings[mask], usable_labels, metric=metric))


def _build_transform_spaces(embeddings: np.ndarray) -> dict[str, TransformSpace]:
    pca_20 = _pca_embeddings(embeddings, n_components=20)
    pca_2 = _pca_embeddings(embeddings, n_components=2)
    umap_10 = _umap_embeddings(embeddings, n_components=10, metric="cosine")
    umap_2 = _umap_embeddings(embeddings, n_components=2, metric="cosine")

    return {
        RAW_TRANSFORM_NAME: TransformSpace(
            name=RAW_TRANSFORM_NAME,
            embeddings=embeddings,
            projection_2d=umap_2,
            distance_metric="cosine",
        ),
        PCA_TRANSFORM_NAME: TransformSpace(
            name=PCA_TRANSFORM_NAME,
            embeddings=pca_20,
            projection_2d=pca_2,
            distance_metric="euclidean",
        ),
        UMAP_TRANSFORM_NAME: TransformSpace(
            name=UMAP_TRANSFORM_NAME,
            embeddings=umap_10,
            projection_2d=umap_2,
            distance_metric="euclidean",
        ),
        UMAP_2D_TRANSFORM_NAME: TransformSpace(
            name=UMAP_2D_TRANSFORM_NAME,
            embeddings=umap_2,
            projection_2d=umap_2,
            distance_metric="euclidean",
        ),
    }


def _benchmark_grid(profile: str) -> BenchmarkGrid:
    if profile == "fast":
        return BenchmarkGrid(
            dbscan_eps_values=DBSCAN_EPS_VALUES_FAST,
            dbscan_min_samples=DBSCAN_MIN_SAMPLES_FAST,
            optics_min_samples=OPTICS_MIN_SAMPLES_FAST,
            optics_xi_values=OPTICS_XI_VALUES_FAST,
            hdbscan_min_cluster_sizes=HDBSCAN_MIN_CLUSTER_SIZES_FAST,
            hdbscan_min_samples=HDBSCAN_MIN_SAMPLES_FAST,
            cluster_counts=CLUSTER_COUNTS_FAST,
            neighbor_counts=NEIGHBOR_COUNTS_FAST,
            birch_thresholds=BIRCH_THRESHOLDS_FAST,
            gmm_covariance_types=GMM_COVARIANCE_TYPES_FAST,
        )
    return BenchmarkGrid(
        dbscan_eps_values=DBSCAN_EPS_VALUES_FULL,
        dbscan_min_samples=DBSCAN_MIN_SAMPLES_FULL,
        optics_min_samples=OPTICS_MIN_SAMPLES_FULL,
        optics_xi_values=OPTICS_XI_VALUES_FULL,
        hdbscan_min_cluster_sizes=HDBSCAN_MIN_CLUSTER_SIZES_FULL,
        hdbscan_min_samples=HDBSCAN_MIN_SAMPLES_FULL,
        cluster_counts=CLUSTER_COUNTS_FULL,
        neighbor_counts=NEIGHBOR_COUNTS_FULL,
        birch_thresholds=BIRCH_THRESHOLDS_FULL,
        gmm_covariance_types=GMM_COVARIANCE_TYPES_FULL,
    )


def _valid_cluster_counts(sample_count: int, requested: Iterable[int]) -> list[int]:
    return [
        value
        for value in requested
        if 2 <= value < sample_count
    ]


def _valid_neighbor_counts(sample_count: int, requested: Iterable[int]) -> list[int]:
    return [
        value
        for value in requested
        if 2 <= value < sample_count
    ]


def _kneighbors_connectivity(space: TransformSpace, *, n_neighbors: int) -> np.ndarray:
    estimator = NearestNeighbors(n_neighbors=n_neighbors, metric=space.distance_metric)
    estimator.fit(space.embeddings)
    return estimator.kneighbors_graph(mode="connectivity")


def _pca_embeddings(embeddings: np.ndarray, *, n_components: int) -> np.ndarray:
    n_samples, n_features = embeddings.shape
    target_dims = min(n_components, n_samples, n_features)
    if target_dims <= 0:
        return np.zeros((n_samples, max(2, n_components)), dtype=np.float32)
    projected = PCA(n_components=target_dims, random_state=RANDOM_STATE).fit_transform(embeddings)
    if target_dims == 1 and n_components >= 2:
        return np.column_stack((projected[:, 0], np.zeros(n_samples)))
    return np.asarray(projected, dtype=np.float32)


def _umap_embeddings(
    embeddings: np.ndarray,
    *,
    n_components: int,
    metric: str,
) -> np.ndarray:
    n_samples, n_features = embeddings.shape
    target_dims = min(n_components, n_samples, max(1, n_features))
    if target_dims <= 0:
        return np.zeros((n_samples, max(2, n_components)), dtype=np.float32)
    if n_samples < 4:
        return _pca_embeddings(embeddings, n_components=max(target_dims, 2))

    n_neighbors = min(UMAP_N_NEIGHBORS, n_samples - 1)
    reducer = UMAP(
        n_components=target_dims,
        metric=metric,
        n_neighbors=n_neighbors,
        min_dist=UMAP_MIN_DIST,
        random_state=RANDOM_STATE,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reduced = reducer.fit_transform(embeddings)
    if target_dims == 1 and n_components >= 2:
        return np.column_stack((reduced[:, 0], np.zeros(n_samples))).astype(np.float32)
    return np.asarray(reduced, dtype=np.float32)
