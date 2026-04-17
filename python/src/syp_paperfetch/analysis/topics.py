from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.feature_extraction.text import CountVectorizer

from .models import AnalysisDocument, ClusteringRunResult, LdaTopic, LdaTopicResult

TOP_TERMS_PER_TOPIC = 10
RANDOM_STATE = 7


def fit_lda_topics(
    documents: list[AnalysisDocument],
    *,
    n_topics: int = 4,
    top_terms_per_topic: int = TOP_TERMS_PER_TOPIC,
) -> LdaTopicResult:
    vectorizer = CountVectorizer(stop_words="english", min_df=2, max_df=0.8)
    document_term_matrix = vectorizer.fit_transform(
        [document.topic_model_text for document in documents]
    )
    if document_term_matrix.shape[1] == 0:
        raise ValueError("LDA vectorizer produced no features")

    topic_count = max(1, min(n_topics, document_term_matrix.shape[0], document_term_matrix.shape[1]))
    lda = LatentDirichletAllocation(
        n_components=topic_count,
        random_state=RANDOM_STATE,
        learning_method="batch",
    )
    topic_matrix = lda.fit_transform(document_term_matrix)
    feature_names = vectorizer.get_feature_names_out()

    topics: list[LdaTopic] = []
    for index, component in enumerate(lda.components_):
        ranked_indices = np.argsort(component)[::-1][:top_terms_per_topic]
        topics.append(
            LdaTopic(
                topic_id=index,
                top_terms=[str(feature_names[item]) for item in ranked_indices],
            )
        )

    dominant_topics = np.asarray(topic_matrix.argmax(axis=1), dtype=int).tolist()
    return LdaTopicResult(
        topic_count=topic_count,
        top_terms_per_topic=top_terms_per_topic,
        vectorizer_params={"stop_words": "english", "min_df": 2, "max_df": 0.8},
        topics=topics,
        dominant_topics=dominant_topics,
        document_topic_matrix=np.asarray(topic_matrix),
    )


def annotate_clusters_with_topics(
    runs: list[ClusteringRunResult],
    *,
    documents: list[AnalysisDocument],
    lda_result: LdaTopicResult,
) -> None:
    dominant_topics = lda_result.dominant_topics
    for run in runs:
        run.topic_ari = float(adjusted_rand_score(dominant_topics, run.labels))
        run.topic_nmi = float(normalized_mutual_info_score(dominant_topics, run.labels))
        run.topic_purity, run.cluster_topic_breakdown = _cluster_topic_purity(
            documents=documents,
            dominant_topics=dominant_topics,
            labels=run.labels,
        )


def _cluster_topic_purity(
    *,
    documents: list[AnalysisDocument],
    dominant_topics: list[int],
    labels: list[int],
) -> tuple[float | None, dict[str, dict[str, int]]]:
    by_cluster: dict[int, list[int]] = defaultdict(list)
    for label, topic in zip(labels, dominant_topics, strict=True):
        if label == -1:
            continue
        by_cluster[label].append(topic)

    if not by_cluster:
        return None, {}

    weighted_purity = 0.0
    observed_documents = 0
    breakdown: dict[str, dict[str, int]] = {}

    for label, topics in sorted(by_cluster.items()):
        counts = Counter(topics)
        breakdown[str(label)] = {str(topic): count for topic, count in sorted(counts.items())}
        cluster_size = len(topics)
        weighted_purity += (max(counts.values()) / cluster_size) * cluster_size
        observed_documents += cluster_size

    return (weighted_purity / observed_documents), breakdown
