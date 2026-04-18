use std::sync::OnceLock;

use regex::Regex;

const BOILERPLATE_MARKERS: &[&str] = &[
    "all rights reserved",
    "downloaded from",
    "creative commons",
    "preprint",
    "copyright",
];
const HEADER_KEYWORDS: &[&str] = &["conference", "proceedings", "journal", "arxiv", "doi"];
const TRAILING_SECTION_HEADINGS: &[&str] = &[
    "references",
    "bibliography",
    "works cited",
    "reference",
    "acknowledgements",
    "acknowledgments",
    "appendix",
    "appendices",
    "supplementary material",
    "supplementary materials",
];
const EMBEDDING_EMPTY_BODY: &str = "(no extractable text available)";

pub(crate) fn normalize_text(value: &str) -> String {
    let replaced = value
        .replace("\r\n", "\n")
        .replace('\r', "\n")
        .replace('\t', " ");
    let characters = replaced.chars().collect::<Vec<_>>();
    let mut output = String::with_capacity(replaced.len());
    let mut index = 0usize;

    while index < characters.len() {
        let current = characters[index];
        if current == '\u{00ad}' {
            index += 1;
            continue;
        }

        if current == '-'
            && char_at(&characters, index + 1) == Some('\n')
            && char_at(&characters, index.wrapping_sub(1)).is_some_and(is_ascii_alpha)
            && char_at(&characters, index + 2).is_some_and(is_ascii_alpha)
        {
            index += 2;
            continue;
        }

        if current.is_whitespace() {
            output.push(if current == '\n' { '\n' } else { ' ' });
        } else {
            output.push(current);
        }
        index += 1;
    }

    output
}

pub(crate) fn clean_for_embedding_prose(raw: &str) -> String {
    let mut paragraphs = Vec::new();
    for line in prepare_lines(raw) {
        let cleaned = clean_prose_paragraph(&line);
        if cleaned.is_empty() || looks_like_noise_paragraph(&cleaned) {
            continue;
        }
        paragraphs.push(cleaned);
    }
    paragraphs.join("\n\n")
}

pub(crate) fn build_embedding_payload(title: &str, body: &str, max_chars: Option<usize>) -> String {
    let title_text = clean_line(title);
    let body_text = body
        .split("\n\n")
        .filter_map(|paragraph| {
            let cleaned = clean_line(paragraph);
            (!cleaned.is_empty()).then_some(cleaned)
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    let body_text = if body_text.is_empty() {
        EMBEDDING_EMPTY_BODY.to_string()
    } else {
        body_text
    };
    let payload = format!("Title: {title_text}\n\nContent:\n{body_text}");
    match max_chars {
        Some(limit) if payload.chars().count() > limit && limit > 0 => {
            let truncated = payload
                .chars()
                .take(limit.saturating_sub(1))
                .collect::<String>();
            format!("{truncated}…")
        }
        _ => payload,
    }
}

pub(crate) fn split_prose_into_segments(body: &str, max_chars: usize) -> Vec<String> {
    let paragraphs = body
        .split("\n\n")
        .filter_map(|paragraph| {
            let trimmed = paragraph.trim();
            (!trimmed.is_empty()).then_some(trimmed.to_string())
        })
        .collect::<Vec<_>>();
    if paragraphs.is_empty() {
        return Vec::new();
    }

    let mut segments = Vec::new();
    let mut current = Vec::<String>::new();
    let mut current_len = 0usize;
    for paragraph in paragraphs {
        for part in split_paragraph(&paragraph, max_chars) {
            let addition = part.chars().count() + if current.is_empty() { 0 } else { 2 };
            if !current.is_empty() && current_len + addition > max_chars {
                segments.push(current.join("\n\n"));
                current = vec![part.clone()];
                current_len = part.chars().count();
            } else {
                current.push(part.clone());
                current_len += addition;
            }
        }
    }

    if !current.is_empty() {
        segments.push(current.join("\n\n"));
    }
    segments
}

fn prepare_lines(input_text: &str) -> Vec<String> {
    let raw_lines = input_text.split('\n').map(clean_line).collect::<Vec<_>>();
    let normalized_lines = raw_lines
        .iter()
        .map(|line| normalize_line_for_match(line))
        .collect::<Vec<_>>();

    let mut counts = std::collections::HashMap::<String, usize>::new();
    for normalized in normalized_lines.iter().filter(|line| !line.is_empty()) {
        *counts.entry(normalized.clone()).or_default() += 1;
    }

    let mut filtered = Vec::new();
    let mut saw_trailing_heading = false;
    for (line, normalized) in raw_lines.iter().zip(normalized_lines.iter()) {
        if saw_trailing_heading {
            break;
        }

        if line.is_empty() {
            if filtered
                .last()
                .is_some_and(|previous: &String| !previous.is_empty())
            {
                filtered.push(String::new());
            }
            continue;
        }

        if should_drop_line(
            line,
            normalized,
            counts.get(normalized).copied().unwrap_or(0),
        ) {
            continue;
        }
        if TRAILING_SECTION_HEADINGS.contains(&normalized.as_str()) {
            saw_trailing_heading = true;
            continue;
        }
        filtered.push(line.clone());
    }

    merge_wrapped_lines(&filtered)
}

fn clean_line(line: &str) -> String {
    line.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn normalize_line_for_match(line: &str) -> String {
    let ascii_only = line
        .chars()
        .filter_map(|ch| {
            (ch.is_ascii() && (ch.is_ascii_alphabetic() || ch.is_ascii_whitespace()))
                .then_some(ch.to_ascii_lowercase())
        })
        .collect::<String>();
    ascii_only.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn should_drop_line(line: &str, normalized: &str, occurrences: usize) -> bool {
    if normalized.is_empty() {
        return true;
    }
    if is_page_number_line(line) || contains_boilerplate(normalized) {
        return true;
    }
    occurrences >= 2 && looks_like_repeated_header_footer(line, normalized)
}

fn is_page_number_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }

    let compact = trimmed
        .chars()
        .filter(|ch| !ch.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();
    if compact.chars().all(|ch| ch.is_ascii_digit()) {
        return true;
    }
    if compact.starts_with("page") && compact[4..].chars().all(|ch| ch.is_ascii_digit()) {
        return true;
    }
    compact
        .chars()
        .all(|ch| matches!(ch, 'i' | 'v' | 'x' | 'l' | 'c' | 'd' | 'm'))
}

fn contains_boilerplate(normalized: &str) -> bool {
    BOILERPLATE_MARKERS
        .iter()
        .any(|marker| normalized.contains(marker))
}

fn looks_like_repeated_header_footer(line: &str, normalized: &str) -> bool {
    let word_count = normalized.split_whitespace().count();
    let char_count = line.chars().count();
    let has_digit = line.chars().any(|ch| ch.is_ascii_digit());
    let has_header_keyword = HEADER_KEYWORDS
        .iter()
        .any(|keyword| normalized.contains(keyword));
    char_count <= 80
        && word_count <= 8
        && (has_digit || has_header_keyword || looks_like_heading(line))
}

fn merge_wrapped_lines(lines: &[String]) -> Vec<String> {
    let mut merged = Vec::new();
    let mut current = String::new();

    for line in lines {
        if line.is_empty() {
            if !current.is_empty() {
                merged.push(current.trim().to_string());
                current.clear();
            }
            continue;
        }

        if current.is_empty() {
            current = line.clone();
            continue;
        }

        if should_join_lines(&current, line) {
            current.push(' ');
            current.push_str(line);
        } else {
            merged.push(current.trim().to_string());
            current = line.clone();
        }
    }

    if !current.is_empty() {
        merged.push(current.trim().to_string());
    }
    merged
}

fn should_join_lines(current: &str, next_line: &str) -> bool {
    if looks_like_heading(current) || looks_like_heading(next_line) {
        return false;
    }
    let ends_with_terminal = current.ends_with(['.', '!', '?', ':']);
    let next_starts_lower = next_line
        .chars()
        .next()
        .is_some_and(|ch| ch.is_ascii() && ch.is_ascii_lowercase());
    !ends_with_terminal || next_starts_lower
}

fn clean_prose_paragraph(paragraph: &str) -> String {
    if looks_like_heading(paragraph) {
        return clean_line(paragraph);
    }

    let cleaned = inline_numeric_citation_re().replace_all(paragraph, " ");
    let cleaned = inline_author_year_citation_re().replace_all(&cleaned, " ");
    cleaned
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_matches(|ch: char| matches!(ch, ' ' | ',' | ';'))
        .to_string()
}

fn looks_like_noise_paragraph(paragraph: &str) -> bool {
    if paragraph.is_empty() {
        return true;
    }
    if looks_like_heading(paragraph) {
        return false;
    }

    let alpha_count = paragraph.chars().filter(|ch| ch.is_alphabetic()).count();
    let digit_count = paragraph.chars().filter(|ch| ch.is_ascii_digit()).count();
    let symbol_count = paragraph
        .chars()
        .filter(|ch| !ch.is_alphanumeric() && !ch.is_whitespace())
        .count();
    let token_count = paragraph.split_whitespace().count();
    let alpha_token_count = alpha_tokens(paragraph).len();

    if alpha_count == 0 || alpha_token_count == 0 {
        return true;
    }
    if paragraph.contains('|') {
        return true;
    }
    if token_count >= 4 && digit_count + symbol_count > alpha_count {
        return true;
    }
    paragraph.chars().count() >= 80 && alpha_token_count < 4
}

fn looks_like_heading(line: &str) -> bool {
    let words = line.split_whitespace().collect::<Vec<_>>();
    if words.is_empty() || words.len() > 8 {
        return false;
    }
    if line.ends_with(['.', ',', ';']) {
        return false;
    }

    let alpha_words = words
        .iter()
        .filter(|word| word.chars().any(|ch| ch.is_alphabetic()))
        .count();
    if alpha_words == 0 {
        return false;
    }

    let heading_like = words
        .iter()
        .filter(|word| {
            let cleaned = word
                .chars()
                .filter(|ch| ch.is_alphanumeric())
                .collect::<String>();
            let Some(first) = cleaned.chars().next() else {
                return false;
            };
            (first.is_ascii() && first.is_ascii_uppercase())
                || cleaned.chars().all(|ch| ch.is_ascii_uppercase())
        })
        .count();
    heading_like * 2 >= alpha_words
}

fn split_paragraph(paragraph: &str, max_chars: usize) -> Vec<String> {
    if paragraph.chars().count() <= max_chars {
        return vec![paragraph.to_string()];
    }

    let sentences = split_sentences(paragraph);
    if sentences.len() <= 1 {
        return hard_wrap_text(paragraph, max_chars);
    }

    let mut parts = Vec::new();
    let mut current = String::new();
    for sentence in sentences {
        let candidate = if current.is_empty() {
            sentence.clone()
        } else {
            format!("{current} {sentence}")
        };
        if candidate.chars().count() <= max_chars {
            current = candidate;
            continue;
        }
        if !current.is_empty() {
            parts.push(current);
            current = String::new();
        }
        if sentence.chars().count() <= max_chars {
            current = sentence;
        } else {
            parts.extend(hard_wrap_text(&sentence, max_chars));
        }
    }

    if !current.is_empty() {
        parts.push(current);
    }
    parts
}

fn hard_wrap_text(value: &str, max_chars: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut remaining = value.trim().to_string();
    while !remaining.is_empty() {
        if remaining.chars().count() <= max_chars {
            chunks.push(remaining);
            break;
        }

        let split_at = remaining
            .char_indices()
            .scan(0usize, |char_count, (byte_index, ch)| {
                let within_limit = *char_count < max_chars;
                *char_count += 1;
                within_limit.then_some((byte_index, ch))
            })
            .filter_map(|(byte_index, ch)| (ch == ' ').then_some(byte_index))
            .last()
            .unwrap_or_else(|| byte_index_for_char_limit(&remaining, max_chars));
        chunks.push(remaining[..split_at].trim().to_string());
        remaining = remaining[split_at..].trim().to_string();
    }
    chunks
}

fn alpha_tokens(input_text: &str) -> Vec<String> {
    alpha_token_re()
        .find_iter(input_text)
        .map(|match_| match_.as_str().to_ascii_lowercase())
        .collect()
}

fn is_ascii_alpha(value: char) -> bool {
    value.is_ascii() && value.is_ascii_alphabetic()
}

fn char_at(characters: &[char], index: usize) -> Option<char> {
    characters.get(index).copied()
}

fn byte_index_for_char_limit(value: &str, max_chars: usize) -> usize {
    value
        .char_indices()
        .nth(max_chars)
        .map_or(value.len(), |(byte_index, _)| byte_index)
}

fn split_sentences(paragraph: &str) -> Vec<String> {
    let characters = paragraph.chars().collect::<Vec<_>>();
    let mut sentences = Vec::new();
    let mut current = String::new();
    let mut index = 0usize;

    while index < characters.len() {
        let current_char = characters[index];
        current.push(current_char);

        if matches!(current_char, '.' | '!' | '?') {
            let mut probe = index + 1;
            let mut saw_whitespace = false;
            while probe < characters.len() && characters[probe].is_whitespace() {
                saw_whitespace = true;
                probe += 1;
            }
            if saw_whitespace && probe < characters.len() && characters[probe].is_ascii_uppercase()
            {
                let sentence = current.trim();
                if !sentence.is_empty() {
                    sentences.push(sentence.to_string());
                }
                current.clear();
                index = probe;
                continue;
            }
        }

        index += 1;
    }

    let trailing = current.trim();
    if !trailing.is_empty() {
        sentences.push(trailing.to_string());
    }
    sentences
}

fn inline_numeric_citation_re() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| Regex::new(r"\[(?:\d+(?:\s*[-,]\s*\d+)*)\]").expect("valid regex"))
}

fn inline_author_year_citation_re() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(r"\((?:[^()]{0,80}\b(?:19|20)\d{2}[a-z]?(?:;[^()]*)?)\)").expect("valid regex")
    })
}

fn alpha_token_re() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| Regex::new(r"[A-Za-z]+").expect("valid regex"))
}

#[cfg(test)]
mod tests {
    use super::{
        build_embedding_payload, clean_for_embedding_prose, normalize_text,
        split_prose_into_segments,
    };

    #[test]
    fn prose_cleaning_removes_headers_references_and_inline_citations() {
        let normalized = normalize_text(
            "Conference 2024\n1\nGraph Neural Networks\nConference 2024\n2\nGraph Neural Networks\n\n\
            Graph neural networks improve node classification [12] and outperform baselines (Smith et al., 2020).\n\n\
            References\n[1] Smith 2020",
        );
        let processed = clean_for_embedding_prose(&normalized);

        assert!(!processed.to_ascii_lowercase().contains("conference"));
        assert!(!processed.to_ascii_lowercase().contains("smith"));
        assert!(!processed.contains("[12]"));
        assert!(
            processed
                .to_ascii_lowercase()
                .contains("graph neural networks improve node classification")
        );
    }

    #[test]
    fn build_embedding_payload_includes_title_and_truncates() {
        let payload = build_embedding_payload(
            " Demo Title ",
            "Graph neural networks support node classification.\n\nMessage passing enables contextual inference.",
            Some(48),
        );

        assert!(payload.starts_with("Title: Demo Title"));
        assert!(payload.contains("\n\nContent:\n"));
        assert!(payload.ends_with('…'));
        assert_eq!(payload.chars().count(), 48);
    }

    #[test]
    fn split_prose_segments_respect_paragraph_boundaries() {
        let body = concat!(
            "Abstract paragraph about graphs and representation learning.\n\n",
            "Introduction paragraph about graph neural networks and transfer learning.\n\n",
            "Conclusion paragraph about benchmarks and evaluation."
        );
        let segments = split_prose_into_segments(body, 80);

        assert!(segments.len() >= 2);
        assert!(segments.iter().all(|segment| segment.chars().count() <= 80));
        assert!(segments[0].starts_with("Abstract paragraph"));
    }
}
