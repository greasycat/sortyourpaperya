use std::time::Duration;

use rig::{
    OneOrMany,
    completion::{CompletionError, Usage},
    embeddings::EmbeddingError,
    http_client::Error as HttpClientError,
    message::AssistantContent,
};

use crate::{
    error::{AppError, LlmTransportError, Result},
    llm::{EmbeddingRequest, JsonResponseSchema},
};

pub(crate) const HTTP_CONNECT_TIMEOUT_SECS: u64 = 10;
pub(crate) const HTTP_REQUEST_TIMEOUT_SECS: u64 = 180;

pub(crate) fn build_http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(HTTP_CONNECT_TIMEOUT_SECS))
        .timeout(Duration::from_secs(HTTP_REQUEST_TIMEOUT_SECS))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

pub(crate) fn completion_error_to_app(err: CompletionError) -> AppError {
    match err {
        CompletionError::HttpError(err) => http_client_error_to_app(err),
        CompletionError::JsonError(err) => AppError::Json(err),
        CompletionError::UrlError(err) => AppError::Config(format!("invalid provider URL: {err}")),
        CompletionError::RequestError(err) => {
            AppError::Config(format!("invalid completion request: {err}"))
        }
        CompletionError::ResponseError(message) | CompletionError::ProviderError(message) => {
            AppError::Llm(message)
        }
    }
}

pub(crate) fn embedding_error_to_app(err: EmbeddingError) -> AppError {
    match err {
        EmbeddingError::HttpError(err) => http_client_error_to_app(err),
        EmbeddingError::JsonError(err) => AppError::Json(err),
        EmbeddingError::UrlError(err) => AppError::Config(format!("invalid provider URL: {err}")),
        EmbeddingError::DocumentError(err) => {
            AppError::Execution(format!("embedding document error: {err}"))
        }
        EmbeddingError::ResponseError(message) | EmbeddingError::ProviderError(message) => {
            AppError::Llm(message)
        }
    }
}

pub(crate) fn http_client_error_to_app(err: HttpClientError) -> AppError {
    match err {
        HttpClientError::InvalidStatusCode(status) => AppError::Transport(LlmTransportError::new(
            format!("provider returned HTTP {}", status.as_u16()),
            Some(status.as_u16()),
            is_retryable_status(status.as_u16()),
        )),
        HttpClientError::InvalidStatusCodeWithMessage(status, message) => {
            AppError::Transport(LlmTransportError::new(
                format!("provider returned HTTP {}: {message}", status.as_u16()),
                Some(status.as_u16()),
                is_retryable_status(status.as_u16()),
            ))
        }
        HttpClientError::Instance(source) => {
            let message = source.to_string();
            let retryable = source
                .downcast_ref::<reqwest::Error>()
                .is_some_and(is_retryable_reqwest_error);
            AppError::Transport(LlmTransportError::new(message, None, retryable))
        }
        other => AppError::Execution(format!("http client error: {other}")),
    }
}

pub(crate) fn response_schema_to_schemars(schema: &JsonResponseSchema) -> Result<schemars::Schema> {
    Ok(serde_json::from_value(schema.schema().clone())?)
}

#[must_use]
pub(crate) fn extract_text(choice: &OneOrMany<AssistantContent>) -> String {
    choice
        .iter()
        .filter_map(|content| match content {
            AssistantContent::Text(text) => Some(text.text.as_str()),
            _ => None,
        })
        .collect::<String>()
        .trim()
        .to_string()
}

pub(crate) fn usage_tokens(usage: Usage) -> (Option<u64>, Option<u64>, Option<u64>) {
    (
        non_zero_tokens(usage.input_tokens),
        non_zero_tokens(usage.output_tokens),
        non_zero_tokens(usage.total_tokens),
    )
}

#[must_use]
pub(crate) fn prompt_chars(system_prompt: &str, user_prompt: &str) -> u64 {
    (system_prompt.chars().count() + user_prompt.chars().count()) as u64
}

#[must_use]
pub(crate) fn embedding_request_chars(request: &EmbeddingRequest) -> u64 {
    request
        .inputs
        .iter()
        .map(|input| input.text.chars().count() as u64)
        .sum()
}

fn non_zero_tokens(value: u64) -> Option<u64> {
    (value > 0).then_some(value)
}

fn is_retryable_status(status: u16) -> bool {
    status == 429 || (500..=599).contains(&status)
}

fn is_retryable_reqwest_error(err: &reqwest::Error) -> bool {
    err.status()
        .is_some_and(|status| is_retryable_status(status.as_u16()))
        || err.is_timeout()
        || err.is_connect()
        || err.is_request()
}

#[cfg(test)]
pub(crate) mod test_support {
    use serde_json::{Value, json};
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::mpsc,
        thread,
    };

    use crate::llm::JsonResponseSchema;

    pub(crate) fn spawn_single_request_server(
        status_line: &str,
        body: &str,
    ) -> (String, mpsc::Receiver<Vec<u8>>, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub server");
        let addr = listener.local_addr().expect("local addr");
        let (request_tx, request_rx) = mpsc::channel();
        let response = format!(
            "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );

        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept request");
            let request = read_http_request(&mut stream);
            request_tx.send(request).expect("send request bytes");
            stream
                .write_all(response.as_bytes())
                .expect("write response");
            stream.flush().expect("flush response");
        });

        (format!("http://{addr}"), request_rx, handle)
    }

    pub(crate) fn request_body_json(request: &str) -> Value {
        let (_, body) = request
            .split_once("\r\n\r\n")
            .expect("http request should contain body");
        serde_json::from_str(body).expect("request body should be json")
    }

    pub(crate) fn request_path(request: &str) -> String {
        request
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .expect("http request line should include a path")
            .to_string()
    }

    pub(crate) fn request_header(request: &str, header_name: &str) -> Option<String> {
        request
            .lines()
            .skip(1)
            .take_while(|line| !line.is_empty())
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case(header_name)
                    .then(|| value.trim().to_string())
            })
    }

    pub(crate) fn request_query_param(request: &str, key: &str) -> Option<String> {
        let path = request_path(request);
        let (_, query) = path.split_once('?')?;
        query.split('&').find_map(|pair| {
            let (name, value) = pair.split_once('=')?;
            (name == key).then(|| value.to_string())
        })
    }

    pub(crate) fn test_response_schema() -> JsonResponseSchema {
        JsonResponseSchema::new(
            "test_response",
            json!({
                "type": "object",
                "properties": {
                    "ok": {
                        "type": "boolean"
                    }
                },
                "required": ["ok"],
                "additionalProperties": false
            }),
        )
    }

    fn read_http_request(stream: &mut std::net::TcpStream) -> Vec<u8> {
        let mut buffer = Vec::new();
        let mut chunk = [0_u8; 4096];
        let mut expected_total_len = None;

        loop {
            let bytes_read = stream.read(&mut chunk).expect("read request chunk");
            if bytes_read == 0 {
                break;
            }
            buffer.extend_from_slice(&chunk[..bytes_read]);

            if expected_total_len.is_none() {
                expected_total_len = parse_expected_request_len(&buffer);
            }

            if let Some(expected_total_len) = expected_total_len
                && buffer.len() >= expected_total_len
            {
                break;
            }
        }

        buffer
    }

    fn parse_expected_request_len(buffer: &[u8]) -> Option<usize> {
        let header_end = buffer.windows(4).position(|window| window == b"\r\n\r\n")? + 4;
        let headers = std::str::from_utf8(&buffer[..header_end]).ok()?;
        let content_length = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().ok())
                    .flatten()
            })
            .unwrap_or(0);
        Some(header_end + content_length)
    }
}
