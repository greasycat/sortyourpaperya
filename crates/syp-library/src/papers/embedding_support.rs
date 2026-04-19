use async_trait::async_trait;
use paper_db::{
    ChunkSyncProgressUpdate, EmbeddingCallMetrics as DbEmbeddingCallMetrics,
    EmbeddingClient as DbEmbeddingClient, EmbeddingModelId, EmbeddingRequest as DbEmbeddingRequest,
    EmbeddingResponse as DbEmbeddingResponse, EmbeddingVector as DbEmbeddingVector, PaperDbError,
    PaperInput, PreparedPaperInput, PreparedReferencePaperInput, ReferencePaperInput,
};

use crate::{
    error::AppError,
    llm::{EmbeddingConfig, LlmCallMetrics, LlmProvider, LlmUsageSummary},
    papers::{
        PaperText,
        analysis_text::{
            build_embedding_payload, clean_for_embedding_prose, normalize_text,
            split_prose_into_segments,
        },
    },
    terminal::{ProgressTracker, Verbosity},
    testsets::CuratedPaper,
};

pub(crate) const EMBEDDING_STRATEGY: &str = "cleaned-prose-chunked-mean-pool-v1";
pub(crate) const EMBEDDING_BATCH_SIZE: usize = 16;
pub(crate) const MAX_EMBEDDING_CHUNK_CHARS: usize = 4_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EmbeddingDocumentPlan {
    pub(crate) source_text: String,
    pub(crate) chunk_texts: Vec<String>,
}

pub(crate) struct PaperDbEmbeddingAdapter<'a> {
    pub(crate) inner: &'a dyn crate::llm::EmbeddingClient,
}

#[async_trait]
impl DbEmbeddingClient for PaperDbEmbeddingAdapter<'_> {
    async fn embed(&self, request: &DbEmbeddingRequest) -> paper_db::Result<DbEmbeddingResponse> {
        let response = self
            .inner
            .embed(&crate::llm::EmbeddingRequest::from_texts(
                request.inputs.clone(),
            ))
            .await
            .map_err(|err| PaperDbError::Config(err.to_string()))?;
        Ok(DbEmbeddingResponse {
            embeddings: response
                .embeddings
                .into_iter()
                .map(|vector| DbEmbeddingVector {
                    values: vector.values,
                })
                .collect(),
            metrics: DbEmbeddingCallMetrics {
                provider: response.metrics.provider,
                model: response.metrics.model,
                endpoint_kind: response.metrics.endpoint_kind,
                request_chars: response.metrics.request_chars,
                response_chars: response.metrics.response_chars,
                http_attempt_count: response.metrics.http_attempt_count,
                json_retry_count: response.metrics.json_retry_count,
                semantic_retry_count: response.metrics.semantic_retry_count,
                input_tokens: response.metrics.input_tokens,
                output_tokens: response.metrics.output_tokens,
                total_tokens: response.metrics.total_tokens,
            },
        })
    }
}

#[must_use]
pub(crate) fn build_embedding_config(
    provider: LlmProvider,
    model: String,
    base_url: Option<String>,
    api_key: Option<String>,
) -> EmbeddingConfig {
    EmbeddingConfig {
        provider,
        model,
        base_url,
        api_key,
    }
}

#[must_use]
pub(crate) fn embedding_model_id(
    provider: LlmProvider,
    model: impl Into<String>,
) -> EmbeddingModelId {
    EmbeddingModelId::new(provider_name(provider), model.into())
}

#[must_use]
pub(crate) fn prepare_cleaned_prose_document(
    title: &str,
    raw_text: &str,
    fallback_body: Option<&str>,
) -> EmbeddingDocumentPlan {
    let mut body = clean_for_embedding_prose(&normalize_text(raw_text));
    if body.is_empty()
        && let Some(fallback_body) = fallback_body
    {
        body = clean_for_embedding_prose(&normalize_text(fallback_body));
    }
    build_document_plan(title, &body)
}

#[must_use]
pub(crate) fn prepare_structured_document(title: &str, body: &str) -> EmbeddingDocumentPlan {
    build_document_plan(title, body)
}

#[must_use]
pub(crate) fn prepared_paper_input_from(paper: &PaperText) -> PreparedPaperInput {
    prepared_paper_input_from_parts(
        paper,
        &infer_title_from_path(paper),
        Some(&paper.llm_ready_text),
    )
}

#[must_use]
pub(crate) fn prepared_paper_input_from_parts(
    paper: &PaperText,
    title: &str,
    fallback_body: Option<&str>,
) -> PreparedPaperInput {
    let plan = prepare_cleaned_prose_document(title, &paper.extracted_text, fallback_body);
    PreparedPaperInput {
        paper: PaperInput {
            file_id: paper.file_id.clone(),
            source_path: paper.path.clone(),
            extracted_text: paper.extracted_text.clone(),
            llm_ready_text: paper.llm_ready_text.clone(),
            pages_read: paper.pages_read,
        },
        embedding_source_text: plan.source_text,
        embedding_chunks: plan.chunk_texts,
    }
}

#[must_use]
pub(crate) fn prepared_reference_paper_input_from(
    paper: &CuratedPaper,
) -> PreparedReferencePaperInput {
    let plan = prepare_structured_document(
        &paper.title,
        &format!(
            "Category: {}\nSubcategory: {}\nAbstract:\n{}",
            paper.category, paper.subcategory, paper.abstract_excerpt
        ),
    );
    PreparedReferencePaperInput {
        paper: ReferencePaperInput {
            paper_id: paper.paper_id.clone(),
            title: paper.title.clone(),
            category: paper.category.clone(),
            subcategory: paper.subcategory.clone(),
            abstract_excerpt: paper.abstract_excerpt.clone(),
            embedding_text: plan.source_text,
        },
        embedding_chunks: plan.chunk_texts,
    }
}

#[must_use]
pub(crate) fn usage_from_db_metrics(metrics: Option<&DbEmbeddingCallMetrics>) -> LlmUsageSummary {
    let Some(metrics) = metrics else {
        return LlmUsageSummary::default();
    };

    let mut usage = LlmUsageSummary::default();
    usage.record_call(&LlmCallMetrics {
        provider: metrics.provider.clone(),
        model: metrics.model.clone(),
        endpoint_kind: metrics.endpoint_kind.clone(),
        request_chars: metrics.request_chars,
        response_chars: metrics.response_chars,
        http_attempt_count: metrics.http_attempt_count,
        json_retry_count: metrics.json_retry_count,
        semantic_retry_count: metrics.semantic_retry_count,
        input_tokens: metrics.input_tokens,
        output_tokens: metrics.output_tokens,
        total_tokens: metrics.total_tokens,
    });
    usage
}

pub(crate) fn chunk_sync_progress_handler<'a>(
    verbosity: Verbosity,
    label: &'a str,
) -> impl FnMut(ChunkSyncProgressUpdate) + 'a {
    let mut tracker: Option<ProgressTracker> = None;
    move |update| match update {
        ChunkSyncProgressUpdate::Started { total_chunks } => {
            tracker = Some(ProgressTracker::new(verbosity, total_chunks, label, true));
        }
        ChunkSyncProgressUpdate::Advanced { delta } => {
            if let Some(tracker) = tracker.as_mut() {
                tracker.inc(delta);
            }
        }
        ChunkSyncProgressUpdate::Finished => {
            if let Some(tracker) = tracker.as_mut() {
                tracker.finish();
            }
            tracker = None;
        }
    }
}

pub(crate) fn map_paperdb_error(err: PaperDbError) -> AppError {
    AppError::Execution(format!("paper-db error: {err}"))
}

fn build_document_plan(title: &str, body: &str) -> EmbeddingDocumentPlan {
    let source_text = build_embedding_payload(title, body, None);
    let title_prefix = format!("Title: {}\n\nContent:\n", title.trim());
    let body_limit = MAX_EMBEDDING_CHUNK_CHARS
        .saturating_sub(title_prefix.chars().count())
        .max(64);
    let segments = split_prose_into_segments(body, body_limit);
    let chunk_texts = if segments.is_empty() {
        vec![build_embedding_payload(
            title,
            body,
            Some(MAX_EMBEDDING_CHUNK_CHARS),
        )]
    } else {
        segments
            .into_iter()
            .map(|segment| {
                build_embedding_payload(title, &segment, Some(MAX_EMBEDDING_CHUNK_CHARS))
            })
            .collect()
    };
    EmbeddingDocumentPlan {
        source_text,
        chunk_texts,
    }
}

fn infer_title_from_path(paper: &PaperText) -> String {
    paper
        .path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .map(|stem| stem.replace(['_', '-'], " "))
        .filter(|title| !title.trim().is_empty())
        .unwrap_or_else(|| paper.file_id.clone())
}

fn provider_name(provider: LlmProvider) -> &'static str {
    match provider {
        LlmProvider::Openai => "openai",
        LlmProvider::Ollama => "ollama",
        LlmProvider::Gemini => "gemini",
    }
}
