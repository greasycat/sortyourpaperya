"""Embedding analysis helpers for curated paper test sets."""

from .clustering import (
    CURRENT_BEST_AGGLOMERATIVE_CLUSTER_COUNT,
    CURRENT_BEST_AGGLOMERATIVE_LINKAGE,
    CURRENT_BEST_AGGLOMERATIVE_TRANSFORM_NAME,
    ClusteringEvaluation,
    TransformSpace,
    build_transform_spaces,
    run_clustering_benchmark,
    run_current_best_agglomerative,
    run_density_clustering,
    select_best_run,
    select_label_recovery_run,
)
from .dataset import DEFAULT_MAX_EMBEDDING_CHARS, build_analysis_corpus, extract_pdf_text
from .embeddings import EmbeddingClientConfig, EmbeddingArtifacts, embed_documents
from .genre_tree import (
    DEFAULT_GENRE_MODEL,
    DEFAULT_PAPER_KEYWORD_BATCH_SIZE,
    GenreTreeRunResult,
    render_genre_tree_text,
    run_genre_tree_analysis,
    write_genre_tree_text,
)
from .models import (
    AnalysisDocument,
    ClusteringBenchmarkConfig,
    ClusteringRunResult,
    GenreLabelClientConfig,
    LdaTopicResult,
)
from .pipeline import AnalysisRunResult, run_embedding_analysis
from .topics import annotate_clusters_with_topics, fit_lda_topics
from .visualization import build_agglomerative_hierarchy_view, build_best_cluster_assignments, build_winner_record, write_markmap_html

__all__ = [
    "AnalysisDocument",
    "AnalysisRunResult",
    "ClusteringBenchmarkConfig",
    "ClusteringEvaluation",
    "ClusteringRunResult",
    "CURRENT_BEST_AGGLOMERATIVE_CLUSTER_COUNT",
    "CURRENT_BEST_AGGLOMERATIVE_LINKAGE",
    "CURRENT_BEST_AGGLOMERATIVE_TRANSFORM_NAME",
    "DEFAULT_MAX_EMBEDDING_CHARS",
    "DEFAULT_GENRE_MODEL",
    "DEFAULT_PAPER_KEYWORD_BATCH_SIZE",
    "EmbeddingArtifacts",
    "EmbeddingClientConfig",
    "GenreLabelClientConfig",
    "GenreTreeRunResult",
    "LdaTopicResult",
    "annotate_clusters_with_topics",
    "build_agglomerative_hierarchy_view",
    "build_best_cluster_assignments",
    "build_analysis_corpus",
    "build_transform_spaces",
    "build_winner_record",
    "embed_documents",
    "extract_pdf_text",
    "fit_lda_topics",
    "render_genre_tree_text",
    "run_clustering_benchmark",
    "run_current_best_agglomerative",
    "run_density_clustering",
    "run_embedding_analysis",
    "run_genre_tree_analysis",
    "select_best_run",
    "select_label_recovery_run",
    "TransformSpace",
    "write_genre_tree_text",
    "write_markmap_html",
]
