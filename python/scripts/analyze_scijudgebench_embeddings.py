from __future__ import annotations

import os
from pathlib import Path

from syp_paperfetch.analysis import (
    ClusteringBenchmarkConfig,
    EmbeddingClientConfig,
    run_embedding_analysis,
)
from syp_paperfetch.dev_config import shared_testsets_cache_root

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_PATH = REPO_ROOT / "assets" / "testsets" / "scijudgebench-diverse.toml"
DEFAULT_FORCE_DOWNLOAD = False
DEFAULT_MAX_EMBEDDING_CHARS = 24_000
DEFAULT_MAX_EMBEDDING_CHUNK_CHARS = 4_000
DEFAULT_LDA_TOPICS = 4
DEFAULT_CLUSTERING_PROFILE = "full"
DEFAULT_FINE_GRAINED_CLUSTER_RANGE = (6, 16)


def main() -> None:
    config = EmbeddingClientConfig(
        base_url=_required_env("SYP_EMBEDDING_BASE_URL"),
        model=_required_env("SYP_EMBEDDING_MODEL"),
        api_key=_required_env("SYP_EMBEDDING_API_KEY"),
        max_chunk_chars=int(
            os.environ.get(
                "SYP_ANALYSIS_MAX_EMBEDDING_CHUNK_CHARS",
                str(DEFAULT_MAX_EMBEDDING_CHUNK_CHARS),
            )
        ),
    )
    manifest_path = Path(os.environ.get("SYP_ANALYSIS_MANIFEST_PATH", DEFAULT_MANIFEST_PATH))
    output_root = os.environ.get("SYP_ANALYSIS_OUTPUT_DIR")
    clustering_config = ClusteringBenchmarkConfig(
        profile=os.environ.get("SYP_ANALYSIS_CLUSTERING_PROFILE", DEFAULT_CLUSTERING_PROFILE),
        fine_grained_cluster_range=_cluster_range_env(
            "SYP_ANALYSIS_FINE_GRAINED_CLUSTER_RANGE",
            default=DEFAULT_FINE_GRAINED_CLUSTER_RANGE,
        ),
    )
    result = run_embedding_analysis(
        manifest_path=manifest_path,
        embedding_config=config,
        cache_root=shared_testsets_cache_root(),
        output_root=Path(output_root) if output_root else None,
        force_download=_env_bool("SYP_ANALYSIS_FORCE_DOWNLOAD", default=DEFAULT_FORCE_DOWNLOAD),
        max_embedding_chars=int(
            os.environ.get("SYP_ANALYSIS_MAX_EMBEDDING_CHARS", str(DEFAULT_MAX_EMBEDDING_CHARS))
        ),
        lda_topics=int(os.environ.get("SYP_ANALYSIS_LDA_TOPICS", str(DEFAULT_LDA_TOPICS))),
        clustering_config=clustering_config,
    )

    print(f"Analysis complete: {result.output_dir}")
    print(
        "Best fine-grained run: "
        f"{result.fine_grained_best_run.method} "
        f"on {result.fine_grained_best_run.transform_name} "
        f"clusters={result.fine_grained_best_run.non_noise_cluster_count} "
        f"ARI={result.fine_grained_best_run.ari:.4f} "
        f"NMI={result.fine_grained_best_run.nmi:.4f} "
        f"noise={result.fine_grained_best_run.noise_fraction:.4f}"
    )
    print(
        "Best label-recovery run: "
        f"{result.label_recovery_best_run.method} "
        f"on {result.label_recovery_best_run.transform_name} "
        f"clusters={result.label_recovery_best_run.non_noise_cluster_count} "
        f"ARI={result.label_recovery_best_run.ari:.4f} "
        f"NMI={result.label_recovery_best_run.nmi:.4f} "
        f"noise={result.label_recovery_best_run.noise_fraction:.4f}"
    )


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if value:
        return value
    raise RuntimeError(f"missing required environment variable: {name}")


def _env_bool(name: str, *, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _cluster_range_env(name: str, *, default: tuple[int, int]) -> tuple[int, int]:
    value = os.environ.get(name)
    if not value:
        return default

    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 2:
        raise RuntimeError(f"{name} must be LOW,HIGH")

    low, high = (int(part) for part in parts)
    if low > high:
        raise RuntimeError(f"{name} low must be <= high")
    return (low, high)


if __name__ == "__main__":
    main()
