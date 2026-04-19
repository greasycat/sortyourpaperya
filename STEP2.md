# Step 2: Metrics and Reporting Rewrite

## Status
- Implemented on `feat/rig-step2`.

## Goal
- Replace the current provider-specific usage accounting with a Rig-backed, best-effort metrics model across `syp-ai`, `paper-db`, `syp-library`, and `syp-workflow`.

## Changes
- Refactor `crates/syp-ai/src/llm/mod.rs` metrics types so completion and embedding usage no longer assume exact provider-native token data.
- Keep provider/model/endpoint labels, call counts, and repo-owned retry counts.
- Keep request and response character counts where the repo computes them locally.
- Treat token counters as optional and best-effort; embedding token usage may be absent.
- Update `crates/paper-db/src/lib.rs` `EmbeddingCallMetrics` and its accumulation helpers to the new semantics.
- Update `crates/syp-library/src/papers/embedding_support.rs` to map Rig-backed embedding calls into the revised `paper-db` metrics shape.
- Update `crates/syp-library/src/report.rs` and `crates/syp-workflow/src/session/{runtime.rs,output_flow.rs}` so run reports propagate the revised usage model cleanly.
- Update `crates/syp-library/src/terminal/report.rs` so missing token data renders without implying exact embedding token accounting.

## Acceptance
- `paper-db` still aggregates cached embedding metrics correctly.
- Run reports still serialize, deserialize, and merge usage without panics.
- Placement, taxonomy, and reference genre-tree flows still surface usage summaries correctly with partial token availability.
