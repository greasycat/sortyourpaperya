use async_trait::async_trait;
use paper_db::{
    ChunkSyncProgressUpdate, EmbeddingCallMetrics as DbEmbeddingCallMetrics,
    EmbeddingClient as DbEmbeddingClient, EmbeddingModelId, EmbeddingRequest as DbEmbeddingRequest,
    EmbeddingResponse as DbEmbeddingResponse, EmbeddingVector as DbEmbeddingVector, PaperDbError,
    PaperInput, PreparedPaperInput, PreparedReferencePaperInput, ReferencePaperInput,
};

use crate::{
    error::AppError,
    llm::{EmbeddingConfig, LlmProvider, LlmUsageSummary},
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
const EMBEDDING_CACHE_KEY_VERSION: &str = "cache-v2";
const OPENAI_DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
const GEMINI_DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
const OLLAMA_DEFAULT_BASE_URL: &str = "http://localhost:11434";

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
                call_count: 1,
                request_chars: response.metrics.request_chars,
                response_chars: response.metrics.response_chars,
                http_attempt_count: response.metrics.http_attempt_count,
                json_retry_count: response.metrics.json_retry_count,
                semantic_retry_count: response.metrics.semantic_retry_count,
                calls_with_observed_tokens: u64::from(
                    response.metrics.input_tokens.is_some()
                        || response.metrics.output_tokens.is_some()
                        || response.metrics.total_tokens.is_some(),
                ),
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
    base_url: Option<&str>,
) -> EmbeddingModelId {
    let model = model.into();
    let backend_key = embedding_backend_key(provider, base_url);
    EmbeddingModelId::with_storage_model(
        provider_name(provider),
        model.clone(),
        format!("{model}__{EMBEDDING_CACHE_KEY_VERSION}__{backend_key}"),
    )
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

    LlmUsageSummary {
        providers: vec![metrics.provider.clone()],
        models: vec![metrics.model.clone()],
        endpoint_kinds: vec![metrics.endpoint_kind.clone()],
        call_count: metrics.call_count,
        http_attempt_count: metrics.http_attempt_count,
        json_retry_count: metrics.json_retry_count,
        semantic_retry_count: metrics.semantic_retry_count,
        request_chars: metrics.request_chars,
        response_chars: metrics.response_chars,
        calls_with_observed_tokens: metrics.calls_with_observed_tokens,
        input_tokens: metrics.input_tokens,
        output_tokens: metrics.output_tokens,
        total_tokens: metrics.total_tokens,
    }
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

fn embedding_backend_key(provider: LlmProvider, base_url: Option<&str>) -> String {
    let normalized = match provider {
        LlmProvider::Openai => normalize_base_url(base_url.unwrap_or(OPENAI_DEFAULT_BASE_URL)),
        LlmProvider::Ollama => normalize_base_url(base_url.unwrap_or(OLLAMA_DEFAULT_BASE_URL)),
        LlmProvider::Gemini => {
            normalize_gemini_base_url(base_url.unwrap_or(GEMINI_DEFAULT_BASE_URL))
        }
    };
    format!("{}:{normalized}", provider_name(provider))
}

fn normalize_base_url(base_url: &str) -> String {
    base_url.trim_end_matches('/').to_string()
}

fn normalize_gemini_base_url(base_url: &str) -> String {
    let trimmed = normalize_base_url(base_url);
    trimmed
        .strip_suffix("/v1beta")
        .unwrap_or(&trimmed)
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::{embedding_model_id, usage_from_db_metrics};
    use crate::llm::LlmProvider;
    use paper_db::EmbeddingCallMetrics as DbEmbeddingCallMetrics;

    #[test]
    fn usage_from_db_metrics_preserves_aggregated_call_counts() {
        let usage = usage_from_db_metrics(Some(&DbEmbeddingCallMetrics {
            provider: "openai".to_string(),
            model: "text-embedding-3-small".to_string(),
            endpoint_kind: "embeddings".to_string(),
            call_count: 3,
            request_chars: 120,
            response_chars: 0,
            http_attempt_count: 4,
            json_retry_count: 1,
            semantic_retry_count: 0,
            calls_with_observed_tokens: 2,
            input_tokens: Some(42),
            output_tokens: None,
            total_tokens: Some(42),
        }));

        assert_eq!(usage.call_count, 3);
        assert_eq!(usage.calls_with_observed_tokens, 2);
        assert_eq!(usage.input_tokens, Some(42));
        assert_eq!(usage.output_tokens, None);
        assert_eq!(usage.total_tokens, Some(42));
        assert_eq!(usage.http_attempt_count, 4);
    }

    #[test]
    fn embedding_model_id_namespaces_storage_by_backend_and_version() {
        let default_openai =
            embedding_model_id(LlmProvider::Openai, "text-embedding-3-large", None);
        let explicit_openai = embedding_model_id(
            LlmProvider::Openai,
            "text-embedding-3-large",
            Some("https://api.openai.com/v1/"),
        );
        let local_openai = embedding_model_id(
            LlmProvider::Openai,
            "text-embedding-3-large",
            Some("http://localhost:11434/v1"),
        );
        let gemini = embedding_model_id(
            LlmProvider::Gemini,
            "text-embedding-004",
            Some("https://generativelanguage.googleapis.com/v1beta/"),
        );

        assert_eq!(default_openai.model, "text-embedding-3-large");
        assert_eq!(
            default_openai.storage_model(),
            explicit_openai.storage_model()
        );
        assert_ne!(default_openai.storage_model(), default_openai.model);
        assert_ne!(default_openai.storage_model(), local_openai.storage_model());
        assert_eq!(
            gemini.storage_model(),
            "text-embedding-004__cache-v2__gemini:https://generativelanguage.googleapis.com"
        );
    }
}
