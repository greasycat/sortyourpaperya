use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use serde_json::Value;
use syp_ai::error::{AppError as AiError, Result as AiResult};
use tokio::time::sleep;

use super::{
    KeywordBatchProgress, KeywordBatchResult, KeywordPair, TaxonomyBatchProgress,
    TaxonomyBatchResult, extract_keywords, extract_keywords_with_progress, merge_category_batches,
    prompts::{
        build_batch_keyword_prompt, build_category_prompt, build_merge_category_plain_text_prompt,
        build_merge_category_prompt, format_llm_request_debug_message,
    },
    synthesize_categories, synthesize_categories_with_progress,
    taxonomy::{merge_category_batches_with_timeout, parse_plain_text_category_paths},
    validation::{
        aggregate_preliminary_categories, validate_category_depth, validate_keyword_batch_response,
    },
};
use crate::llm::{JsonResponseSchema, LlmCallMetrics, LlmClient, LlmResponse, LlmUsageSummary};
use crate::papers::taxonomy::{
    CategoryTree, ReferenceExemplar, ReferenceLabelScore, TaxonomyReferenceEvidence,
};
use crate::papers::{KeywordSet, PaperText, PreliminaryCategoryPair};
use crate::terminal::Verbosity;

struct ConcurrentKeywordProbeClient {
    calls: AtomicUsize,
    active_calls: AtomicUsize,
    max_active_calls: AtomicUsize,
    started_at: Mutex<Vec<Instant>>,
    delay: Duration,
}

#[derive(Debug, Clone)]
struct CapturedSchemaCall {
    name: String,
    schema: Value,
    user_prompt: String,
}

#[derive(Default)]
struct JsonOnlySchemaProbeClient {
    captured_calls: Mutex<Vec<CapturedSchemaCall>>,
}

struct MergeTimeoutFallbackClient {
    chat_json_delay: Duration,
    chat_json_calls: AtomicUsize,
    chat_calls: AtomicUsize,
    chat_json_prompts: Mutex<Vec<String>>,
    chat_prompts: Mutex<Vec<String>>,
    chat_responses: Mutex<Vec<String>>,
}

struct PlainTextOnlyTaxonomyMergeClient {
    chat_json_calls: AtomicUsize,
    chat_calls: AtomicUsize,
    chat_prompts: Mutex<Vec<String>>,
}

impl MergeTimeoutFallbackClient {
    fn new(chat_json_delay: Duration, chat_responses: Vec<String>) -> Self {
        Self {
            chat_json_delay,
            chat_json_calls: AtomicUsize::new(0),
            chat_calls: AtomicUsize::new(0),
            chat_json_prompts: Mutex::new(Vec::new()),
            chat_prompts: Mutex::new(Vec::new()),
            chat_responses: Mutex::new(chat_responses.into_iter().rev().collect()),
        }
    }
}

impl PlainTextOnlyTaxonomyMergeClient {
    fn new() -> Self {
        Self {
            chat_json_calls: AtomicUsize::new(0),
            chat_calls: AtomicUsize::new(0),
            chat_prompts: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl LlmClient for ConcurrentKeywordProbeClient {
    async fn chat(&self, _system_prompt: &str, user_prompt: &str) -> AiResult<LlmResponse> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.started_at
            .lock()
            .expect("started_at lock")
            .push(Instant::now());
        let active = self.active_calls.fetch_add(1, Ordering::SeqCst) + 1;
        let mut observed = self.max_active_calls.load(Ordering::SeqCst);
        while active > observed {
            match self.max_active_calls.compare_exchange(
                observed,
                active,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => break,
                Err(actual) => observed = actual,
            }
        }

        sleep(self.delay).await;

        let response = if user_prompt.contains("\"file_id\":\"a\"") {
            Ok(llm_response(
                &serde_json::json!({
                    "pairs": [
                        {
                            "file_id": "a",
                            "keywords": ["alpha", "beta"],
                            "preliminary_categories_k_depth": "AI/Sequence Models"
                        }
                    ]
                })
                .to_string(),
            ))
        } else if user_prompt.contains("\"file_id\":\"b\"") {
            Ok(llm_response(
                &serde_json::json!({
                    "pairs": [
                        {
                            "file_id": "b",
                            "keywords": ["gamma", "delta"],
                            "preliminary_categories_k_depth": "AI/Generative Models"
                        }
                    ]
                })
                .to_string(),
            ))
        } else if user_prompt.contains("\"file_id\":\"c\"") {
            Ok(llm_response(
                &serde_json::json!({
                    "pairs": [
                        {
                            "file_id": "c",
                            "keywords": ["epsilon", "zeta"],
                            "preliminary_categories_k_depth": "AI/Vision"
                        }
                    ]
                })
                .to_string(),
            ))
        } else {
            Err(AiError::Execution(
                "probe client could not determine requested file_id".to_string(),
            ))
        };
        self.active_calls.fetch_sub(1, Ordering::SeqCst);
        response
    }
}

#[async_trait]
impl LlmClient for JsonOnlySchemaProbeClient {
    async fn chat(&self, _system_prompt: &str, _user_prompt: &str) -> AiResult<LlmResponse> {
        Err(AiError::Execution(
            "schema probe client requires chat_json()".to_string(),
        ))
    }

    async fn chat_json(
        &self,
        _system_prompt: &str,
        user_prompt: &str,
        schema: &JsonResponseSchema,
    ) -> AiResult<LlmResponse> {
        self.captured_calls
            .lock()
            .expect("captured_calls lock")
            .push(CapturedSchemaCall {
                name: schema.name().to_string(),
                schema: schema.schema().clone(),
                user_prompt: user_prompt.to_string(),
            });

        match schema.name() {
            "keyword_batch_response" => {
                let file_id = if user_prompt.contains("\"file_id\":\"b\"") {
                    "b"
                } else {
                    "a"
                };
                Ok(llm_response(
                    &serde_json::json!({
                        "pairs": [
                            {
                                "file_id": file_id,
                                "keywords": ["alpha", "beta"],
                                "preliminary_categories_k_depth": "AI/Transformers"
                            }
                        ]
                    })
                    .to_string(),
                ))
            }
            "category_response" => Ok(llm_response(
                &serde_json::json!({
                    "categories": [
                        ["AI"],
                        ["AI", "Transformers"]
                    ]
                })
                .to_string(),
            )),
            other => Err(AiError::Execution(format!("unexpected schema {other}"))),
        }
    }
}

#[async_trait]
impl LlmClient for MergeTimeoutFallbackClient {
    async fn chat(&self, _system_prompt: &str, user_prompt: &str) -> AiResult<LlmResponse> {
        self.chat_calls.fetch_add(1, Ordering::SeqCst);
        self.chat_prompts
            .lock()
            .expect("chat_prompts lock")
            .push(user_prompt.to_string());
        let content = self
            .chat_responses
            .lock()
            .expect("chat_responses lock")
            .pop()
            .expect("chat response");
        Ok(llm_response(&content))
    }

    async fn chat_json(
        &self,
        _system_prompt: &str,
        user_prompt: &str,
        _schema: &JsonResponseSchema,
    ) -> AiResult<LlmResponse> {
        self.chat_json_calls.fetch_add(1, Ordering::SeqCst);
        self.chat_json_prompts
            .lock()
            .expect("chat_json_prompts lock")
            .push(user_prompt.to_string());
        sleep(self.chat_json_delay).await;
        Ok(llm_response(
            &serde_json::json!({
                "categories": [
                    ["Late"],
                    ["Late", "Response"]
                ]
            })
            .to_string(),
        ))
    }
}

#[async_trait]
impl LlmClient for PlainTextOnlyTaxonomyMergeClient {
    async fn chat(&self, _system_prompt: &str, user_prompt: &str) -> AiResult<LlmResponse> {
        self.chat_calls.fetch_add(1, Ordering::SeqCst);
        self.chat_prompts
            .lock()
            .expect("chat_prompts lock")
            .push(user_prompt.to_string());
        Ok(llm_response(
            "AI\nAI > Transformers\nSystems\nSystems > Databases",
        ))
    }

    fn prefers_plain_text_taxonomy_merge(&self) -> bool {
        true
    }

    async fn chat_json(
        &self,
        _system_prompt: &str,
        _user_prompt: &str,
        _schema: &JsonResponseSchema,
    ) -> AiResult<LlmResponse> {
        self.chat_json_calls.fetch_add(1, Ordering::SeqCst);
        Err(AiError::Execution(
            "plain-text taxonomy merge client should not receive chat_json()".to_string(),
        ))
    }
}

fn make_paper(id: &str) -> PaperText {
    PaperText {
        file_id: id.to_string(),
        path: PathBuf::from(format!("{id}.pdf")),
        extracted_text: "text".to_string(),
        llm_ready_text: "term list".to_string(),
        pages_read: 1,
    }
}

fn llm_response(content: &str) -> LlmResponse {
    LlmResponse {
        content: content.to_string(),
        metrics: LlmCallMetrics {
            provider: "test".to_string(),
            model: "fake".to_string(),
            endpoint_kind: "chat".to_string(),
            request_chars: 10,
            response_chars: content.chars().count() as u64,
            http_attempt_count: 1,
            ..LlmCallMetrics::default()
        },
    }
}

mod merge;
mod progress;
mod validation_and_prompts;
