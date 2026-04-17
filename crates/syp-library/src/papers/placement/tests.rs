use std::{collections::VecDeque, path::PathBuf, sync::Arc};

use async_trait::async_trait;
use syp_ai::error::{AppError as AiError, Result as AiResult};
use tokio::sync::Mutex;

use super::{
    OutputSnapshot, PlacementBatchProgress, PlacementBatchResult, PlacementOptions,
    generate_placements, generate_placements_with_progress,
    prompts::{
        build_allowed_targets, build_file_context, build_placement_prompt,
        format_placement_request_debug_message,
    },
    validation::{path_depth, validate_placements},
};
use super::{PlacementAssistance, PlacementDecision, PlacementMode};
use crate::{
    llm::{LlmCallMetrics, LlmClient, LlmResponse},
    papers::taxonomy::CategoryTree,
    papers::{KeywordSet, PaperText, PreliminaryCategoryPair},
    terminal::Verbosity,
};

struct StubLlmClient {
    responses: Mutex<VecDeque<String>>,
    calls: Mutex<usize>,
}

#[async_trait]
impl LlmClient for StubLlmClient {
    async fn chat(&self, _system_prompt: &str, _user_prompt: &str) -> AiResult<LlmResponse> {
        let mut calls = self.calls.lock().await;
        *calls += 1;
        drop(calls);

        let mut responses = self.responses.lock().await;
        responses
            .pop_front()
            .map(|content| llm_response(&content))
            .ok_or_else(|| AiError::Execution("stub client ran out of responses".to_string()))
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

mod runtime;
mod validation_and_prompts;
