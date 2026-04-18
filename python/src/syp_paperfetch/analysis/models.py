from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class AnalysisDocument:
    paper_id: str
    arxiv_id: str
    title: str
    category: str
    subcategory: str
    selection_bucket: str
    source_splits: list[str]
    pdf_path: Path
    extraction_source: str
    extracted_char_count: int
    embedding_char_count: int
    topic_model_char_count: int
    text_sha256: str
    embedding_body: str
    embedding_text: str
    topic_model_text: str
    abstract_excerpt: str
    extraction_error: str | None = None

    @classmethod
    def from_embedding_text(
        cls,
        *,
        paper_id: str,
        arxiv_id: str,
        title: str,
        category: str,
        subcategory: str,
        selection_bucket: str,
        source_splits: list[str],
        pdf_path: Path,
        extraction_source: str,
        extracted_text: str,
        embedding_text: str,
        abstract_excerpt: str,
        embedding_body: str | None = None,
        embedding_source_text: str | None = None,
        topic_model_text: str | None = None,
        extraction_error: str | None = None,
    ) -> "AnalysisDocument":
        source_text = embedding_source_text or embedding_text
        body_text = embedding_body if embedding_body is not None else extracted_text
        topic_text = topic_model_text if topic_model_text is not None else extracted_text
        return cls(
            paper_id=paper_id,
            arxiv_id=arxiv_id,
            title=title,
            category=category,
            subcategory=subcategory,
            selection_bucket=selection_bucket,
            source_splits=source_splits,
            pdf_path=pdf_path,
            extraction_source=extraction_source,
            extracted_char_count=len(extracted_text),
            embedding_char_count=len(source_text),
            topic_model_char_count=len(topic_text),
            text_sha256=_hash_text(source_text),
            embedding_body=body_text,
            embedding_text=embedding_text,
            topic_model_text=topic_text,
            abstract_excerpt=abstract_excerpt,
            extraction_error=extraction_error,
        )

    def to_record(self) -> dict[str, object]:
        payload = asdict(self)
        payload["pdf_path"] = str(self.pdf_path)
        return payload


@dataclass(slots=True)
class EmbeddingClientConfig:
    base_url: str
    model: str
    api_key: str
    batch_size: int = 16
    max_chunk_chars: int = 4_000
    timeout_seconds: float = 60.0
    max_retries: int = 3

    @property
    def cache_key(self) -> str:
        model_key = _slugify(self.model)
        base_key = hashlib.sha1(self.base_url.encode("utf-8")).hexdigest()[:10]
        return f"openai-compatible__{model_key}__{base_key}"

    def to_record(self) -> dict[str, object]:
        return {
            "base_url": self.base_url,
            "model": self.model,
            "batch_size": self.batch_size,
            "max_chunk_chars": self.max_chunk_chars,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "cache_key": self.cache_key,
        }


@dataclass(slots=True)
class EmbeddingArtifacts:
    matrix: np.ndarray
    metadata: dict[str, Any]
    loaded_from_cache: bool = False


@dataclass(slots=True)
class GenreLabelClientConfig:
    model: str
    api_key: str
    base_url: str | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 3
    temperature: float = 0.2

    def to_record(self) -> dict[str, object]:
        return {
            "base_url": self.base_url,
            "model": self.model,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "temperature": self.temperature,
        }


@dataclass(slots=True)
class ClusteringBenchmarkConfig:
    profile: str = "full"
    fine_grained_cluster_range: tuple[int, int] = (6, 16)

    def to_record(self) -> dict[str, object]:
        return {
            "profile": self.profile,
            "fine_grained_cluster_range": [
                int(self.fine_grained_cluster_range[0]),
                int(self.fine_grained_cluster_range[1]),
            ],
        }


@dataclass(slots=True)
class ClusteringRunResult:
    method: str
    method_family: str
    transform_name: str
    params: dict[str, object]
    labels: list[int]
    cluster_count: int
    cluster_count_excluding_noise: int
    non_noise_cluster_count: int
    noise_fraction: float
    ari: float
    nmi: float
    v_measure: float
    homogeneity: float
    completeness: float
    silhouette_score: float | None
    cluster_sizes: dict[str, int]
    largest_cluster_fraction: float
    smallest_non_noise_cluster_size: int
    topic_ari: float | None = None
    topic_nmi: float | None = None
    topic_purity: float | None = None
    cluster_topic_breakdown: dict[str, dict[str, int]] = field(default_factory=dict)

    @classmethod
    def from_labels(
        cls,
        *,
        method: str,
        method_family: str,
        transform_name: str,
        params: dict[str, object],
        labels: list[int],
        ari: float,
        nmi: float,
        v_measure: float,
        homogeneity: float,
        completeness: float,
        silhouette_score: float | None,
        noise_label: int | None = -1,
    ) -> "ClusteringRunResult":
        label_counts = Counter(labels)
        non_noise_labels = sorted(
            label
            for label in label_counts
            if noise_label is None or label != noise_label
        )
        non_noise_sizes = [label_counts[label] for label in non_noise_labels]
        largest_cluster_fraction = (
            (max(non_noise_sizes) / len(labels)) if labels and non_noise_sizes else 1.0
        )
        smallest_non_noise_cluster_size = min(non_noise_sizes) if non_noise_sizes else 0
        return cls(
            method=method,
            method_family=method_family,
            transform_name=transform_name,
            params=params,
            labels=labels,
            cluster_count=len(label_counts),
            cluster_count_excluding_noise=len(non_noise_labels),
            non_noise_cluster_count=len(non_noise_labels),
            noise_fraction=(
                0.0
                if noise_label is None or not labels
                else (label_counts.get(noise_label, 0) / len(labels))
            ),
            ari=ari,
            nmi=nmi,
            v_measure=v_measure,
            homogeneity=homogeneity,
            completeness=completeness,
            silhouette_score=silhouette_score,
            cluster_sizes={str(key): value for key, value in sorted(label_counts.items())},
            largest_cluster_fraction=largest_cluster_fraction,
            smallest_non_noise_cluster_size=smallest_non_noise_cluster_size,
        )

    def label_recovery_ranking_key(self) -> tuple[float, float, float, float]:
        purity = self.topic_purity if self.topic_purity is not None else -1.0
        return (self.ari, self.nmi, -self.noise_fraction, purity)

    def fine_grained_ranking_key(
        self,
        cluster_range: tuple[int, int] = (6, 16),
    ) -> tuple[bool, int, float, float, float, float, float]:
        low, high = cluster_range
        in_band = low <= self.non_noise_cluster_count <= high
        if in_band:
            band_proximity = 0
        elif self.non_noise_cluster_count < low:
            band_proximity = -(low - self.non_noise_cluster_count)
        else:
            band_proximity = -(self.non_noise_cluster_count - high)
        purity = self.topic_purity if self.topic_purity is not None else -1.0
        return (
            in_band,
            band_proximity,
            -self.largest_cluster_fraction,
            purity,
            self.ari,
            self.nmi,
            -self.noise_fraction,
        )

    def to_record(self) -> dict[str, object]:
        payload = asdict(self)
        payload.pop("labels", None)
        return payload


@dataclass(slots=True)
class ClusteringEvaluation:
    normalized_embeddings: np.ndarray
    transform_embeddings: dict[str, np.ndarray]
    transform_projections: dict[str, np.ndarray]
    transform_metrics: dict[str, str]
    reduced_embeddings: np.ndarray
    projection_2d: np.ndarray
    runs: list[ClusteringRunResult]
    truth_labels: list[str]


@dataclass(slots=True)
class LdaTopic:
    topic_id: int
    top_terms: list[str]


@dataclass(slots=True)
class LdaTopicResult:
    topic_count: int
    top_terms_per_topic: int
    vectorizer_params: dict[str, object]
    topics: list[LdaTopic]
    dominant_topics: list[int]
    document_topic_matrix: np.ndarray

    def to_record(self, documents: list[AnalysisDocument]) -> dict[str, object]:
        return {
            "topic_count": self.topic_count,
            "top_terms_per_topic": self.top_terms_per_topic,
            "vectorizer_params": self.vectorizer_params,
            "topics": [asdict(topic) for topic in self.topics],
            "documents": [
                {
                    "paper_id": document.paper_id,
                    "category": document.category,
                    "dominant_topic": int(self.dominant_topics[index]),
                    "topic_distribution": [
                        float(value) for value in self.document_topic_matrix[index].tolist()
                    ],
                }
                for index, document in enumerate(documents)
            ],
        }


def _slugify(value: str) -> str:
    collapsed = "".join(character if character.isalnum() else "-" for character in value.lower())
    while "--" in collapsed:
        collapsed = collapsed.replace("--", "-")
    return collapsed.strip("-") or "model"
