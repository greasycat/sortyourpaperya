# Python Test-Set Tooling

This directory contains the `uv`-managed maintainer workflow for building and materializing curated paper test sets.

`build-manifest` writes both TOML and JSON artifacts. Each curated sample stores paper metadata, the arXiv abstract page link, and the direct PDF link.

Common commands:

```bash
uv run --project python paperfetch build-manifest
uv run --project python paperfetch materialize assets/testsets/scijudgebench-diverse.toml
uv run --project python paperfetch export assets/testsets/scijudgebench-diverse.toml ./tmp/scijudgebench
uv run --project python --extra analysis python python/scripts/analyze_scijudgebench_embeddings.py
uv run --project python --extra analysis python python/scripts/build_genre_tree.py
uv run --project python --extra analysis python python/scripts/render_embedding_cluster_vis.py ~/.cache/sortyourpapers/testsets/scijudgebench-diverse/analysis/prose-chunked-openai-sdk
uv run --project python --extra analysis --extra dev python -m pytest python/tests
```

By default, `materialize`, `export`, and the analysis script use the shared repo-relative test-set cache from `dev.toml`.

The analysis script reads these environment variables:

- `SYP_EMBEDDING_BASE_URL`
- `SYP_EMBEDDING_MODEL`
- `SYP_EMBEDDING_API_KEY`
- `SYP_ANALYSIS_MANIFEST_PATH` (optional override)
- `SYP_ANALYSIS_OUTPUT_DIR` (optional override)
- `SYP_ANALYSIS_FORCE_DOWNLOAD` (optional boolean)
- `SYP_ANALYSIS_MAX_EMBEDDING_CHARS` (optional integer preview cap for stored cleaned prose, default `24000`)
- `SYP_ANALYSIS_MAX_EMBEDDING_CHUNK_CHARS` (optional integer chunk size for embedding requests, default `4000`)
- `SYP_ANALYSIS_CLUSTERING_PROFILE` (optional `full|fast`, default `full`)
- `SYP_ANALYSIS_FINE_GRAINED_CLUSTER_RANGE` (optional `LOW,HIGH`, default `6,16`)
- `SYP_API_KEY` (used as the default genre-labeling API key)
- `SYP_ANALYSIS_GENRE_MODEL` (optional genre-label model, default `gpt-4o-mini`)
- `SYP_ANALYSIS_GENRE_BASE_URL` (optional override for the genre-label OpenAI-compatible endpoint)
- `SYP_ANALYSIS_GENRE_API_KEY` (optional override for the genre-label API key)
- `SYP_ANALYSIS_PAPER_KEYWORD_BATCH_SIZE` (optional integer, default `20`)

`build_genre_tree.py` writes `paper_keywords.json`, `genre_tree.json`, `genre_tree.md`, and a browsable `genre_folders/` directory in the selected analysis output directory after extracting paper keywords from PDF abstracts or title fallback and summarizing cluster keywords bottom-up from the agglomerative flat clusters to the root.
