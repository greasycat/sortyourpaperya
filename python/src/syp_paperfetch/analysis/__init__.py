"""Embedding analysis helpers for curated paper test sets."""

from .clustering import (
    ClusteringEvaluation,
    run_clustering_benchmark,
    run_density_clustering,
    select_best_run,
    select_label_recovery_run,
)
from .dataset import DEFAULT_MAX_EMBEDDING_CHARS, build_analysis_corpus, extract_pdf_text
from .embeddings import EmbeddingClientConfig, EmbeddingArtifacts, embed_documents
from .models import (
    AnalysisDocument,
    ClusteringBenchmarkConfig,
    ClusteringRunResult,
    LdaTopicResult,
)
from .pipeline import AnalysisRunResult, run_embedding_analysis
from .topics import annotate_clusters_with_topics, fit_lda_topics
from .visualization import build_best_cluster_assignments, write_markmap_html

__all__ = [
    "AnalysisDocument",
    "AnalysisRunResult",
    "ClusteringBenchmarkConfig",
    "ClusteringEvaluation",
    "ClusteringRunResult",
    "DEFAULT_MAX_EMBEDDING_CHARS",
    "EmbeddingArtifacts",
    "EmbeddingClientConfig",
    "LdaTopicResult",
    "annotate_clusters_with_topics",
    "build_best_cluster_assignments",
    "build_analysis_corpus",
    "embed_documents",
    "extract_pdf_text",
    "fit_lda_topics",
    "run_clustering_benchmark",
    "run_density_clustering",
    "run_embedding_analysis",
    "select_best_run",
    "select_label_recovery_run",
    "write_markmap_html",
]
