# SortYourPapers
Use LLMs to sort papers.

## Architecture
- `crates/syp-ai/` holds the Rig-backed OpenAI, Gemini, and Ollama chat/embedding adapters plus retry and usage accounting helpers.
- `crates/syp-library/` holds the reusable paper-domain workflows such as taxonomy synthesis, placement, clustering, and reference-index support.
- `crates/syp-workflow/` holds session orchestration and stage flow that bridge the domain library into the CLI and TUI.
- `crates/syp-core/` holds the shared runtime, config resolution, session persistence, paper pipeline, report types, and plain terminal backend.
- `crates/paper-db/` holds the DuckDB-backed paper/embedding store, including chunk-level plus pooled embedding persistence for the Rust workflows.
- `python/` holds the `uv`-managed maintainer tooling for SciJudgeBench-backed arXiv test-set curation and export.
- `crates/syp/` holds the batch CLI parser and dispatch layer for the `syp` binary.
- `crates/syptui/` holds the `ratatui` frontend, TUI-only preferences, and the `syptui` binary.

## What It Does
- Scans a folder for PDFs (optional recursive mode)
- Ignores files larger than a configurable limit (default `16MB`)
- Extracts text from first `N` pages (default `1`)
- Extracts file-keyword pairs plus a per-file preliminary `k`-depth category text in LLM batches (default `20` files per batch)
- Builds the global taxonomy from the aggregated preliminary category texts, batching those aggregated entries when needed, and returns a linear path array that is rebuilt into a tree
- Displays the merged taxonomy immediately after synthesis and, in interactive terminals, lets you iteratively suggest improvements until you accept it before placement generation begins
- Can optionally feed the current output folder tree into taxonomy merge as naming/grouping guidance
- Remaps papers to final destination folders in stable LLM batches (default `10` files per batch) using each file's keywords, preliminary category text, and the synthesized taxonomy
- Prints the final synthesized category tree at the end of a successful run
- Keeps `taxonomy-mode` for CLI/config compatibility, and uses `taxonomy-batch-size` to control batching of aggregated preliminary-category entries during taxonomy synthesis
- Saves completed taxonomy batches during synthesis so an interrupted run can resume without redoing finished batches
- Supports committed test-set manifests under `assets/testsets/` and a separate Python maintainer workflow for SciJudgeBench sampling and arXiv PDF materialization
- Uses an LLM to:
  - extract keywords per paper
  - suggest a preliminary category text per paper
  - synthesize folder taxonomy from the aggregated preliminary texts
  - remap each PDF into one final destination folder
- Supports preview mode by default and real moves with `--apply`
- Supports rebuild mode to ignore existing folder names and reclassify all PDFs
- Persists each run under the XDG cache dir so interrupted runs can be resumed, including partial keyword/preliminary-category batches
- Shows `indicatif` progress bars in the plain CLI and embedded `ratatui` progress bars in the TUI for preprocessing, keyword batching, taxonomy synthesis, placement batching, and apply-mode moves
- Keeps warnings/errors and the final summary visible by default while suppressing most staging chatter unless `-v` or `-vv` is enabled

## LLM Transport And Reporting
- The Rust workspace uses Rig as the shared provider transport layer for OpenAI, Gemini, and Ollama instead of keeping per-provider handwritten HTTP request code in `syp-ai`.
- Run reports keep exact provider/model labels, call counts, retry counts, and character counts computed locally by the workspace.
- Token totals are best-effort: completion token usage is preserved when the provider exposes it, and embedding token usage may be absent depending on the provider and endpoint.

## Configuration Priority
`CLI > ENV > XDG config > defaults`

XDG config path:
- `$XDG_CONFIG_HOME/sortyourpapers/config.toml`
- fallback: `~/.config/sortyourpapers/config.toml`

## Quick Start
Create default XDG config:
```bash
cargo run -p syp -- init
```

Overwrite existing config:
```bash
cargo run -p syp -- init --force
```

Then run sorting:
```bash
cargo run -p syp -- \
  --input ./papers \
  --output ./sorted \
  --recursive \
  --llm-provider ollama \
  --llm-model llama3.1
```

Launch the TUI:
```bash
cargo run -p syptui --
```

If a run is interrupted after some stages completed, list saved runs and choose one to resume:
```bash
cargo run -p syp -- session resume
```

Resume a specific run id:
```bash
cargo run -p syp -- session resume run-123456789
```

List saved sessions without resuming:
```bash
cargo run -p syp -- session list
```

Remove a saved session:
```bash
cargo run -p syp -- session remove run-123456789
```

Clear all incomplete sessions for the current workspace:
```bash
cargo run -p syp -- session clear
```

Show verbose timing and resume diagnostics:
```bash
cargo run -p syp -- \
  --input ./papers \
  --output ./sorted \
  -v
```

Show full debug output including raw LLM requests:
```bash
cargo run -p syp -- \
  --input ./papers \
  --output ./sorted \
  -vv
```

Suppress progress bars and final summary:
```bash
cargo run -p syp -- \
  --input ./papers \
  --output ./sorted \
  --quiet
```

Apply real moves:
```bash
cargo run -p syp -- \
  --input ./papers \
  --output ./sorted \
  --llm-provider openai \
  --llm-model gpt-4o-mini \
  --api-key "$SYP_API_KEY" \
  --apply
```

Manual text extraction for debugging:
```bash
cargo run -p syp -- extract-text \
  --page-cutoff 2 \
  --pdf-extract-workers 4 \
  --extractor pdf-oxide \
  -vv \
  ./papers/sample.pdf
```

Cluster a materialized SciJudgeBench manifest in Rust using cached embeddings:
```bash
cargo run -p syp -- \
  --embedding-provider openai \
  --embedding-model text-embedding-3-large \
  --embedding-base-url https://api.openai.com/v1 \
  --embedding-api-key-env SYP_EMBEDDING_API_KEY \
  reference cluster \
  --manifest assets/testsets/scijudgebench-diverse.toml \
  --cluster-count 16 \
  --linkage ward
```

Build a Rust keyword genre tree over the same clustered reference set:
```bash
cargo run -p syp -- \
  --llm-provider openai \
  --llm-model gpt-5.4 \
  --llm-base-url https://api.openai.com/v1 \
  --api-key-env SYP_API_KEY \
  --embedding-provider openai \
  --embedding-model text-embedding-3-large \
  --embedding-base-url https://api.openai.com/v1 \
  --embedding-api-key-env SYP_EMBEDDING_API_KEY \
  reference genre-tree \
  --manifest assets/testsets/scijudgebench-diverse.toml \
  --cluster-count 16 \
  --linkage ward
```

## Core Flags
- `init [-f|--force]` create default XDG config file  
- `extract-text [--page-cutoff <u8>] [--extractor <auto|pdf-oxide|pdftotext>] [-v|-vv] <PDF...>` extract text directly  
- `reference index [--manifest <PATH>] [--force]` sync a curated manifest into the DuckDB reference index for embedding-guided taxonomy
- `reference cluster [--manifest <PATH>] [--cluster-count <usize>] [--linkage <average|complete|single|ward>] [--output-dir <PATH>]` extract the full materialized test-set PDFs, clean and chunk prose like the Python experiment, persist chunk and pooled embeddings in DuckDB, pick the best of 3 `fast-umap` 10D reductions against the labeled benchmark objective, and write `cluster_tree.md` plus `cluster_tree.json`
- `reference genre-tree [--manifest <PATH>] [--cluster-count <usize>] [--linkage <average|complete|single|ward>] [--paper-keyword-batch-size <usize>] [--output-dir <PATH>]` reuse the Rust reference clustering pipeline, extract per-paper keywords from PDF-detected abstracts or title fallback, summarize flat clusters and merges bottom-up into generalized keyword genres, and write `paper_keywords.json`, `genre_tree.json`, and `genre_tree.md`
- `session|ses resume [RUN_ID]` list saved sessions and prompt for a choice when `RUN_ID` is omitted, or resume a specific run id from the XDG cache state directory
- `session|ses review [RUN_ID]` display the synthesized category tree for a completed saved session
- `session|ses list|ls` print saved sessions for the current workspace
- `session|ses remove|rm [RUN_ID ...]` delete one or more saved sessions, or prompt for one when omitted interactively
- `session|ses clear|clr` delete incomplete saved sessions for the current workspace
- `-q, --quiet` suppress progress bars and final summary while still printing warnings/errors
- normal mode prints one concise numbered line per top-level stage, for example `[3/10] Filter oversized PDFs`
- `-v, --verbose` enable detailed stage diagnostics such as run/resume headlines and timings
- `-vv` enable full debug output, including raw LLM request payloads
- `-i, --input <PATH>` default `.`  
- `-o, --output <PATH>` default `./sorted`  
- `-r, --recursive` default `false`  
- `-s, --max-file-size-mb <u64>` default `16`  
- `-p, --page-cutoff <u8>` default `1`  
- `--pdf-extract-workers <usize>` default `8`
- `-d, --category-depth <u8>` default `2` (used for per-file preliminary category suggestions and the final synthesized taxonomy)  
- `--taxonomy-mode <global|batch-merge>` default `batch-merge` (both values use the same preliminary-category batching + final merge flow)
- `--taxonomy-batch-size <usize>` default `4` (aggregated preliminary-category entries per taxonomy batch before the final merge request)
- `--use-current-folder-tree` default `false` (include the existing output folder tree as optional guidance during taxonomy merge; ignored in rebuild mode)
- `--subcategories-suggestion-number <usize>` default `5` (taxonomy merge prompt guidance: try to keep subcategory count below this number)
- `--placement-batch-size <usize>` default `10` (papers per placement request)
- `-M, --placement-mode <existing-only|allow-new>` default `existing-only`  
- `-R, --rebuild` default `false`  
- `-a, --apply` move files instead of running in preview mode  
- `-P, --llm-provider <openai|ollama|gemini>` default `gemini`  
- `-m, --llm-model <STRING>` default `gemini-3-flash-preview`  
- `-u, --llm-base-url <URL>` optional  
- `-k, --api-key <STRING>` optional
- `--keyword-batch-size <usize>` default `20` (keyword extraction batch size)

## Resume State
Each normal sorting run creates a state directory under `$XDG_CACHE_HOME/sortyourpapers/resume/<cwd-hash>/runs/<run-id>`.
Fallback when `XDG_CACHE_HOME` is unset: `~/.cache/sortyourpapers/resume/<cwd-hash>/runs/<run-id>`.
Completed stage outputs are written as JSON files, and `latest_run` is stored alongside that workspace’s `runs/` directory.
Interrupted keyword extraction also saves partial batch progress so resume can skip already completed `(file_id, keywords, preliminary_categories_k_depth)` work.
Interrupted taxonomy synthesis also saves completed preliminary-category batches so resume can skip them and continue from the remaining batch plus final merge.
Interrupted placement generation also saves completed placement batches so resume can skip them, preserving the same per-run batch membership.
If a run resumes after taxonomy synthesis but before placement generation, the merged taxonomy is reloaded from `07-synthesize-categories.json` and the inspect stage can re-render it once before placements continue.
`session resume` without a `RUN_ID` prints all saved sessions and asks which one to continue.
`session resume <RUN_ID>` reloads the saved config and continues from the first missing stage instead of repeating earlier LLM calls.
`session review` prints the synthesized category tree for a completed saved session.
`session list` prints saved sessions without resuming.
`session remove` deletes specific saved sessions, and `session clear` removes incomplete ones for the current workspace.
Use `session resume --quiet` if you only want the exit status without the progress stream or final summary.

## Test Sets
- `assets/testsets/` stores committed TOML and JSON metadata artifacts for curated paper sets.
- `uv run --project python paperfetch build-manifest` reads SciJudgeBench metadata from Hugging Face Hub, samples top/bottom/random citation papers per category, and writes matching TOML and JSON artifacts.
- `uv run --project python paperfetch materialize assets/testsets/scijudgebench-diverse.toml` downloads the selected arXiv PDFs plus manifest/state metadata into the shared repo-relative cache from `dev.toml` (`.cache/sortyourpapers/testsets/` by default).
- `uv run --project python paperfetch export assets/testsets/scijudgebench-diverse.toml ./tmp/scijudgebench` copies the cached PDFs into a local directory for runs or manual inspection.
- `cargo run -p syp -- --embedding-provider openai --embedding-model text-embedding-3-large --embedding-base-url https://api.openai.com/v1 --embedding-api-key-env SYP_EMBEDDING_API_KEY reference cluster --manifest assets/testsets/scijudgebench-diverse.toml --linkage ward` runs the Rust-side clustering parity experiment on the materialized test set, cleans full-PDF prose into chunked mean-pooled embeddings, reuses DuckDB-backed chunk and pooled embeddings across runs, searches 3 `fast-umap` reductions before Ward clustering, and writes `cluster_tree.md` plus `cluster_tree.json` under the shared cache.
- `cargo run -p syp -- --llm-provider openai --llm-model gpt-5.4 --llm-base-url https://api.openai.com/v1 --api-key-env SYP_API_KEY --embedding-provider openai --embedding-model text-embedding-3-large --embedding-base-url https://api.openai.com/v1 --embedding-api-key-env SYP_EMBEDDING_API_KEY reference genre-tree --manifest assets/testsets/scijudgebench-diverse.toml --linkage ward` runs the Rust-side keyword genre-tree experiment on top of the parity clustering path, extracts per-paper keywords from abstracts or title fallback, summarizes keyword genres bottom-up over the Ward tree, and writes `paper_keywords.json`, `genre_tree.json`, and `genre_tree.md` under the shared cache.
- `uv run --project python --extra analysis python python/scripts/analyze_scijudgebench_embeddings.py` materializes the committed diverse set, cleans PDF prose for chunked mean-pooled embeddings, builds a separate topic-model text view for LDA, benchmarks density, graph, centroid, hierarchical, and mixture clustering methods across raw/PCA/UMAP spaces, and writes dual-leaderboard analysis artifacts under the shared test-set cache.
- `uv run --project python --extra analysis python python/scripts/build_genre_tree.py` reuses the cleaned corpus pipeline, runs the fixed best agglomerative setup on `umap_10`, extracts per-paper keywords from detected PDF abstracts or title fallback, summarizes keyword sets bottom-up from flat clusters to the root, and writes `paper_keywords.json`, `genre_tree.json`, `genre_tree.md`, and a browsable `genre_folders/` directory under the analysis cache.
- `uv run --project python --extra analysis python python/scripts/render_embedding_cluster_vis.py <analysis-dir>` turns the saved best cluster assignments into a static `markmap`-based `vis.html` for browsing cluster membership by paper title.
- Each curated sample stores paper metadata, the arXiv abstract page URL, and the direct PDF URL.
- The checked-in `scijudgebench-diverse` artifact uses a `5 top + 5 bottom + 5 deterministic random` policy per category.

## Environment Variables
- `SYP_INPUT`
- `SYP_OUTPUT`
- `SYP_RECURSIVE`
- `SYP_MAX_FILE_SIZE_MB`
- `SYP_PAGE_CUTOFF`
- `SYP_PDF_EXTRACT_WORKERS`
- `SYP_CATEGORY_DEPTH`
- `SYP_TAXONOMY_MODE`
- `SYP_TAXONOMY_BATCH_SIZE`
- `SYP_USE_CURRENT_FOLDER_TREE`
- `SYP_PLACEMENT_BATCH_SIZE`
- `SYP_PLACEMENT_MODE`
- `SYP_REBUILD`
- `SYP_BATCH_START_DELAY_MS`
- `SYP_SUBCATEGORIES_SUGGESTION_NUMBER`
- `SYP_LLM_PROVIDER`
- `SYP_LLM_MODEL`
- `SYP_LLM_BASE_URL`
- `SYP_API_KEY`
- `SYP_EMBEDDING_PROVIDER`
- `SYP_EMBEDDING_MODEL`
- `SYP_EMBEDDING_BASE_URL`
- `SYP_EMBEDDING_API_KEY`
- `SYP_KEYWORD_BATCH_SIZE`
- `SYP_ANALYSIS_GENRE_MODEL`
- `SYP_ANALYSIS_GENRE_BASE_URL`
- `SYP_ANALYSIS_GENRE_API_KEY`
- `SYP_ANALYSIS_PAPER_KEYWORD_BATCH_SIZE`
