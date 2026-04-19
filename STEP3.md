# Step 3: Tests, Docs, and Final Verification

## Status
- Implemented and verified on `feat/rig-step3`; the three-step Rig migration is now complete.

## Goal
- Finish the Rig migration by aligning tests, docs, and release hygiene with the new transport and metrics behavior.

## Changes
- Add or update adapter tests for OpenAI, Gemini, and Ollama covering auth wiring, base URL overrides, OpenAI `gpt-5*` routing, structured JSON output, and embedding conversion.
- Update retry tests so transport, JSON, and semantic retry accounting still behaves correctly with Rig-backed errors.
- Update `paper-db`, workflow, and report tests to the revised metrics schema.
- Update README or other docs that describe provider transport or usage reporting.
- Keep the split-plan handoff docs in sync until the migration is fully complete.

## Verification
- Run `cargo fmt --all`.
- Run `cargo test --workspace`.
- Run `cargo clippy --workspace --all-targets`.
- Confirm the CLI help paths still work:
- `cargo run -p syp -- --help`
- `cargo run -p syptui -- --help`

## Acceptance
- Workspace tests pass on the Rig-backed adapters.
- Documentation matches the new transport layer and best-effort usage reporting semantics.
- The migration is ready for follow-up work without hidden request-based adapter code paths.
