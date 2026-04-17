from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

from ..manifest import load_test_set
from ..materialize import MaterializeReport, materialize_test_set
from ..models import CuratedTestSet
from .models import AnalysisDocument

DEFAULT_MAX_EMBEDDING_CHARS = 24_000
MAX_PHRASES = 64
MAX_WORDS = 128
MIN_TERM_LEN = 3
STOPWORDS = {
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "also",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "however",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "let",
    "me",
    "more",
    "most",
    "my",
    "myself",
    "nor",
    "of",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
}
BOILERPLATE_MARKERS = (
    "all rights reserved",
    "downloaded from",
    "creative commons",
    "preprint",
    "copyright",
)
HEADER_KEYWORDS = ("conference", "proceedings", "journal", "arxiv", "doi")
REFERENCE_HEADINGS = {"references", "bibliography", "works cited", "reference"}
ALPHA_TOKEN_RE = re.compile(r"[A-Za-z]+")


def build_analysis_corpus(
    manifest_path: Path,
    *,
    cache_root: Path | None = None,
    force_download: bool = False,
    max_embedding_chars: int = DEFAULT_MAX_EMBEDDING_CHARS,
) -> tuple[CuratedTestSet, MaterializeReport, list[AnalysisDocument]]:
    test_set = load_test_set(manifest_path)
    report = materialize_test_set(test_set, cache_root=cache_root, force_download=force_download)
    papers_by_id = {paper.paper_id: paper for paper in test_set.papers}

    documents: list[AnalysisDocument] = []
    for materialized in report.papers:
        paper = papers_by_id[materialized.paper_id]
        extraction_error: str | None = None

        try:
            extracted_text = extract_pdf_text(materialized.path)
            normalized_text = normalize_text(extracted_text)
        except Exception as exc:  # noqa: BLE001 - capture extraction details for artifact output
            normalized_text = ""
            extraction_error = f"{type(exc).__name__}: {exc}"

        extraction_source = "pdf"
        embedding_body = preprocess_for_embedding(normalized_text)
        if not embedding_body:
            extraction_source = "abstract_fallback"
            normalized_text = normalize_text(paper.abstract_excerpt)
            embedding_body = preprocess_for_embedding(normalized_text)

        embedding_text = build_embedding_text(
            title=paper.title,
            body=embedding_body,
            max_chars=max_embedding_chars,
        )
        documents.append(
            AnalysisDocument.from_embedding_text(
                paper_id=paper.paper_id,
                arxiv_id=paper.arxiv_id,
                title=paper.title,
                category=paper.category,
                subcategory=paper.subcategory,
                selection_bucket=paper.selection_bucket.value,
                source_splits=list(paper.source_splits),
                pdf_path=materialized.path,
                extraction_source=extraction_source,
                extracted_text=normalized_text,
                embedding_text=embedding_text,
                abstract_excerpt=paper.abstract_excerpt,
                extraction_error=extraction_error,
            )
        )

    return test_set, report, documents


def extract_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    chunks: list[str] = []
    for page in reader.pages:
        extracted = page.extract_text() or ""
        cleaned = extracted.strip()
        if cleaned:
            chunks.append(cleaned)
    return "\n\n".join(chunks)


def normalize_text(value: str) -> str:
    replaced = value.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    characters = list(replaced)
    output: list[str] = []
    index = 0

    while index < len(characters):
        current = characters[index]

        if current == "\u00ad":
            index += 1
            continue

        if (
            current == "-"
            and _char_at(characters, index + 1) == "\n"
            and (_char_at(characters, index - 1) or "").isascii()
            and (_char_at(characters, index - 1) or "").isalpha()
            and (_char_at(characters, index + 2) or "").isascii()
            and (_char_at(characters, index + 2) or "").isalpha()
        ):
            index += 2
            continue

        if current.isspace():
            output.append("\n" if current == "\n" else " ")
        else:
            output.append(current)

        index += 1

    return "".join(output)


def preprocess_for_embedding(raw: str) -> str:
    lines = prepare_lines(raw)
    prose = "\n".join(lines)

    seen_phrases: set[str] = set()
    phrases: list[str] = []
    used_words: set[str] = set()
    seen_words: set[str] = set()
    words: list[str] = []

    for line in lines:
        extract_terms_from_line(
            line,
            seen_phrases=seen_phrases,
            phrases=phrases,
            used_words=used_words,
            seen_words=seen_words,
            words=words,
        )
        if len(phrases) >= MAX_PHRASES and len(words) >= MAX_WORDS:
            break

    if not phrases and not words:
        for token in alpha_tokens(prose):
            if len(token) >= MIN_TERM_LEN and token not in seen_words:
                seen_words.add(token)
                words.append(token)
                if len(words) >= MAX_WORDS:
                    break

    return format_terms(phrases, words)


def prepare_lines(input_text: str) -> list[str]:
    raw_lines = [clean_line(line) for line in input_text.splitlines()]
    counts = Counter(normalize_line_for_match(line) for line in raw_lines if line)

    filtered: list[str] = []
    saw_references = False
    for line in raw_lines:
        if saw_references:
            break

        if not line:
            if filtered and filtered[-1]:
                filtered.append("")
            continue

        normalized = normalize_line_for_match(line)
        if should_drop_line(line, normalized, counts.get(normalized, 0)):
            continue

        if normalized in REFERENCE_HEADINGS:
            saw_references = True
            continue

        filtered.append(line)

    return merge_wrapped_lines(filtered)


def clean_line(line: str) -> str:
    return " ".join(line.strip().split())


def normalize_line_for_match(line: str) -> str:
    return " ".join(
        "".join(character.lower() for character in line if character.isascii() and (character.isalpha() or character.isspace())).split()
    )


def should_drop_line(line: str, normalized: str, occurrences: int) -> bool:
    if not normalized:
        return True
    if is_page_number_line(line):
        return True
    if contains_boilerplate(normalized):
        return True
    return occurrences >= 2 and looks_like_repeated_header_footer(line, normalized)


def is_page_number_line(line: str) -> bool:
    trimmed = line.strip()
    if not trimmed:
        return False

    compact = "".join(character for character in trimmed.lower() if not character.isspace())
    if compact.isdigit():
        return True
    if compact.startswith("page") and compact[4:].isdigit():
        return True
    return all(character in "ivxlcdm" for character in compact)


def contains_boilerplate(normalized: str) -> bool:
    return any(marker in normalized for marker in BOILERPLATE_MARKERS)


def looks_like_repeated_header_footer(line: str, normalized: str) -> bool:
    word_count = len(normalized.split())
    char_count = len(line)
    has_digit = any(character.isdigit() for character in line)
    has_header_keyword = any(keyword in normalized for keyword in HEADER_KEYWORDS)
    return (has_digit or has_header_keyword) and char_count <= 80 and word_count <= 8


def merge_wrapped_lines(lines: list[str]) -> list[str]:
    merged: list[str] = []
    current = ""

    for line in lines:
        if not line:
            if current:
                merged.append(current.strip())
                current = ""
            continue

        if not current:
            current = line
            continue

        if should_join_lines(current, line):
            current = f"{current} {line}"
        else:
            merged.append(current.strip())
            current = line

    if current:
        merged.append(current.strip())

    return merged


def should_join_lines(current: str, next_line: str) -> bool:
    if looks_like_heading(current) or looks_like_heading(next_line):
        return False

    ends_with_terminal = current[-1] in ".!?:"
    next_starts_lower = next_line[0].isascii() and next_line[0].islower()
    return (not ends_with_terminal) or next_starts_lower


def looks_like_heading(line: str) -> bool:
    words = line.split()
    if not words or len(words) > 8:
        return False
    if line[-1] in ".,;":
        return False

    alpha_words = sum(any(character.isalpha() for character in word) for word in words)
    if alpha_words == 0:
        return False

    heading_like = 0
    for word in words:
        cleaned = word.strip("".join(character for character in word if not character.isalnum()))
        if not cleaned:
            continue
        if cleaned[0].isascii() and cleaned[0].isupper():
            heading_like += 1
        elif cleaned.isupper():
            heading_like += 1
    return heading_like * 2 >= alpha_words


def extract_terms_from_line(
    line: str,
    *,
    seen_phrases: set[str],
    phrases: list[str],
    used_words: set[str],
    seen_words: set[str],
    words: list[str],
) -> None:
    tokens = alpha_tokens(line)
    run: list[str] = []

    for token in tokens:
        if token in STOPWORDS:
            flush_run(
                run,
                seen_phrases=seen_phrases,
                phrases=phrases,
                used_words=used_words,
                seen_words=seen_words,
                words=words,
            )
        else:
            run.append(token)

    flush_run(
        run,
        seen_phrases=seen_phrases,
        phrases=phrases,
        used_words=used_words,
        seen_words=seen_words,
        words=words,
    )


def flush_run(
    run: list[str],
    *,
    seen_phrases: set[str],
    phrases: list[str],
    used_words: set[str],
    seen_words: set[str],
    words: list[str],
) -> None:
    if not run:
        return

    if len(run) >= 3:
        phrase_len = 3
    elif len(run) >= 2:
        phrase_len = 2
    else:
        phrase_len = 1

    if phrase_len >= 2:
        slice_tokens = run[:phrase_len]
        if (
            all(len(word) >= MIN_TERM_LEN for word in slice_tokens)
            and len(phrases) < MAX_PHRASES
        ):
            phrase = " ".join(slice_tokens)
            if phrase not in seen_phrases:
                seen_phrases.add(phrase)
                used_words.update(slice_tokens)
                phrases.append(phrase)

    for word in run[min(phrase_len, len(run)) :]:
        if (
            len(word) >= MIN_TERM_LEN
            and word not in used_words
            and word not in seen_words
            and len(words) < MAX_WORDS
        ):
            seen_words.add(word)
            words.append(word)

    run.clear()


def alpha_tokens(input_text: str) -> list[str]:
    return [match.group(0).lower() for match in ALPHA_TOKEN_RE.finditer(input_text)]


def format_terms(phrases: list[str], words: list[str]) -> str:
    sections: list[str] = []
    if phrases:
        sections.append(", ".join(phrases))
    if words:
        sections.append(", ".join(words))
    return "\n".join(sections)


def build_embedding_text(*, title: str, body: str, max_chars: int) -> str:
    title_text = clean_line(title)
    body_text = clean_line(body) if "\n" not in body else body.strip()
    if not body_text:
        body_text = "(no extractable text available)"
    payload = f"Title: {title_text}\n\nTerms:\n{body_text}".strip()
    if len(payload) <= max_chars:
        return payload
    return f"{payload[: max_chars - 1]}…"


def _char_at(characters: list[str], index: int) -> str | None:
    if 0 <= index < len(characters):
        return characters[index]
    return None
