use crate::{
    llm::LlmUsageSummary, papers::taxonomy::CategoryTree, report::RunReport, terminal::Verbosity,
};

pub fn print_report(report: &RunReport, verbosity: Verbosity) {
    super::current_backend().show_report(report, verbosity);
}

pub fn print_category_tree(categories: &[CategoryTree], verbosity: Verbosity) {
    super::current_backend().show_category_tree(categories, verbosity);
}

#[must_use]
pub fn render_category_tree(categories: &[CategoryTree]) -> String {
    if categories.is_empty() {
        return "<empty>".to_string();
    }

    let mut lines = Vec::new();
    for category in categories {
        lines.push(category.name.clone());
        render_category_children(&category.children, String::new(), &mut lines);
    }
    lines.join("\n")
}

pub fn render_report_lines(report: &RunReport, verbosity: Verbosity) -> Vec<String> {
    let mut lines = render_report_summary_lines(report, verbosity);
    let action_lines = render_report_action_lines(report, verbosity);
    if !action_lines.is_empty() {
        lines.push(String::new());
        lines.extend(action_lines);
    }
    lines
}

pub fn render_report_summary_lines(report: &RunReport, verbosity: Verbosity) -> Vec<String> {
    let mut lines = vec![
        verbosity.header_stdout("SortYourPapers Summary"),
        format!(
            "{} {}",
            verbosity.muted("mode"),
            if report.dry_run {
                verbosity.warn("preview")
            } else {
                verbosity.good("apply")
            }
        ),
        format!(
            "{} {}",
            verbosity.muted("scanned"),
            verbosity.accent(report.scanned.to_string())
        ),
        format!(
            "{} {}",
            verbosity.muted("processed"),
            verbosity.good(report.processed.to_string())
        ),
        format!(
            "{} {}",
            verbosity.muted("skipped(size)"),
            verbosity.warn(report.skipped.to_string())
        ),
        format!(
            "{} {}",
            verbosity.muted("failed"),
            verbosity.bad(report.failed.to_string())
        ),
        format!(
            "{} {}",
            verbosity.muted("planned_actions"),
            verbosity.accent(report.actions.len().to_string())
        ),
    ];

    if report.embedding_chunks_processed > 0 {
        lines.push(format!(
            "{} {}",
            verbosity.muted("embedding_chunks"),
            verbosity.accent(report.embedding_chunks_processed.to_string())
        ));
    }

    if report.llm_usage.has_activity() {
        lines.push(String::new());
        lines.push(verbosity.header_stdout("LLM Usage"));
        render_llm_usage_stage(
            "keywords",
            &report.llm_usage.keywords,
            verbosity,
            &mut lines,
        );
        render_llm_usage_stage(
            "taxonomy",
            &report.llm_usage.taxonomy,
            verbosity,
            &mut lines,
        );
        render_llm_usage_stage(
            "placements",
            &report.llm_usage.placements,
            verbosity,
            &mut lines,
        );
    }

    lines
}

pub fn render_report_action_lines(report: &RunReport, verbosity: Verbosity) -> Vec<String> {
    if report.actions.is_empty() {
        return Vec::new();
    }

    let mut lines = vec![verbosity.header_stdout("Planned Actions")];
    for action in &report.actions {
        lines.push(format!(
            "{} {} {} {}",
            verbosity.accent("MOVE"),
            action.source.display(),
            verbosity.muted("->"),
            action.destination.display()
        ));
    }
    lines
}

pub(crate) fn render_category_tree_lines(
    categories: &[CategoryTree],
    verbosity: Verbosity,
) -> Vec<String> {
    vec![
        String::new(),
        verbosity.header_stdout("Final Categories"),
        render_category_tree(categories),
    ]
}

fn render_llm_usage_stage(
    label: &str,
    usage: &LlmUsageSummary,
    verbosity: Verbosity,
    lines: &mut Vec<String>,
) {
    if !usage.has_activity() {
        return;
    }

    lines.push(format!(
        "{} calls={} http_attempts={} request_chars={} response_chars={} json_retries={} semantic_retries={}",
        verbosity.accent(label),
        usage.call_count,
        usage.http_attempt_count,
        usage.request_chars,
        usage.response_chars,
        usage.json_retry_count,
        usage.semantic_retry_count,
    ));

    if usage.calls_with_observed_tokens > 0 {
        let mut token_parts = Vec::new();
        if let Some(input_tokens) = usage.input_tokens {
            token_parts.push(format!("prompt={input_tokens}"));
        }
        if let Some(output_tokens) = usage.output_tokens {
            token_parts.push(format!("completion={output_tokens}"));
        }
        if let Some(total_tokens) = usage.total_tokens {
            token_parts.push(format!("total={total_tokens}"));
        }
        token_parts.push(format!(
            "observed_calls={}/{}",
            usage.calls_with_observed_tokens, usage.call_count
        ));
        lines.push(format!(
            "  {} {}",
            verbosity.muted("tokens(best-effort)"),
            token_parts.join(" "),
        ));
    }
}

fn render_category_children(children: &[CategoryTree], prefix: String, lines: &mut Vec<String>) {
    for (index, child) in children.iter().enumerate() {
        let is_last = index + 1 == children.len();
        let branch = if is_last { "\\-- " } else { "|-- " };
        lines.push(format!("{prefix}{branch}{}", child.name));
        let next_prefix = if is_last {
            format!("{prefix}    ")
        } else {
            format!("{prefix}|   ")
        };
        render_category_children(&child.children, next_prefix, lines);
    }
}

#[cfg(test)]
mod tests {
    use super::render_report_summary_lines;
    use crate::{llm::LlmUsageSummary, report::RunReport, terminal::Verbosity};

    #[test]
    fn report_renders_best_effort_token_coverage() {
        let mut report = RunReport::new(true);
        report.llm_usage.keywords = LlmUsageSummary {
            providers: vec!["openai".to_string()],
            models: vec!["gpt-5-mini".to_string()],
            endpoint_kinds: vec!["responses".to_string()],
            call_count: 4,
            request_chars: 100,
            response_chars: 50,
            calls_with_observed_tokens: 2,
            input_tokens: Some(80),
            total_tokens: Some(120),
            ..LlmUsageSummary::default()
        };

        let lines = render_report_summary_lines(&report, Verbosity::new(false, false, true));

        assert!(
            lines
                .iter()
                .any(|line| line.contains("tokens(best-effort)"))
        );
        assert!(
            lines.iter().any(|line| line.contains("observed_calls=2/4")),
            "expected best-effort token coverage line, got: {lines:?}"
        );
        assert!(
            lines.iter().any(|line| line.contains("prompt=80")),
            "expected prompt token total, got: {lines:?}"
        );
        assert!(
            lines.iter().any(|line| line.contains("total=120")),
            "expected total token total, got: {lines:?}"
        );
    }

    #[test]
    fn report_omits_token_line_when_no_token_usage_is_available() {
        let mut report = RunReport::new(true);
        report.llm_usage.placements = LlmUsageSummary {
            providers: vec!["gemini".to_string()],
            models: vec!["gemini-embedding-2-preview".to_string()],
            endpoint_kinds: vec!["embedding".to_string()],
            call_count: 3,
            request_chars: 240,
            response_chars: 0,
            ..LlmUsageSummary::default()
        };

        let lines = render_report_summary_lines(&report, Verbosity::new(false, false, true));

        assert!(
            !lines
                .iter()
                .any(|line| line.contains("tokens(best-effort)")),
            "did not expect token line when token usage is unavailable: {lines:?}"
        );
    }
}
