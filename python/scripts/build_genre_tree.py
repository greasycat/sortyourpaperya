from __future__ import annotations

import os
from pathlib import Path

from syp_paperfetch.analysis import (
    DEFAULT_GENRE_MODEL,
    DEFAULT_MAX_EMBEDDING_CHARS,
    DEFAULT_PAPER_KEYWORD_BATCH_SIZE,
    EmbeddingClientConfig,
    GenreLabelClientConfig,
    run_genre_tree_analysis,
)
from syp_paperfetch.dev_config import shared_testsets_cache_root

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_PATH = REPO_ROOT / "assets" / "testsets" / "scijudgebench-diverse.toml"
DEFAULT_FORCE_DOWNLOAD = False
DEFAULT_MAX_EMBEDDING_CHUNK_CHARS = 4_000


def main() -> None:
    embedding_config = EmbeddingClientConfig(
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
    genre_config = GenreLabelClientConfig(
        model=os.environ.get("SYP_ANALYSIS_GENRE_MODEL", DEFAULT_GENRE_MODEL),
        api_key=os.environ.get("SYP_ANALYSIS_GENRE_API_KEY") or _required_env("SYP_API_KEY"),
        base_url=os.environ.get("SYP_ANALYSIS_GENRE_BASE_URL") or None,
    )
    manifest_path = Path(os.environ.get("SYP_ANALYSIS_MANIFEST_PATH", DEFAULT_MANIFEST_PATH))
    output_root = os.environ.get("SYP_ANALYSIS_OUTPUT_DIR")

    result = run_genre_tree_analysis(
        manifest_path=manifest_path,
        embedding_config=embedding_config,
        genre_config=genre_config,
        cache_root=shared_testsets_cache_root(),
        output_root=Path(output_root) if output_root else None,
        force_download=_env_bool("SYP_ANALYSIS_FORCE_DOWNLOAD", default=DEFAULT_FORCE_DOWNLOAD),
        max_embedding_chars=int(
            os.environ.get("SYP_ANALYSIS_MAX_EMBEDDING_CHARS", str(DEFAULT_MAX_EMBEDDING_CHARS))
        ),
        paper_keyword_batch_size=int(
            os.environ.get(
                "SYP_ANALYSIS_PAPER_KEYWORD_BATCH_SIZE",
                str(DEFAULT_PAPER_KEYWORD_BATCH_SIZE),
            )
        ),
    )

    print(f"Genre tree complete: {result.output_dir / 'genre_tree.md'}")
    print(f"Genre folders: {result.genre_folder_dir}")
    print(
        "Agglomerative run: "
        f"{result.agglomerative_run.method} "
        f"on {result.agglomerative_run.transform_name} "
        f"clusters={result.agglomerative_run.non_noise_cluster_count} "
        f"ARI={result.agglomerative_run.ari:.4f} "
        f"NMI={result.agglomerative_run.nmi:.4f}"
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


if __name__ == "__main__":
    main()
