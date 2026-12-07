# Changelog

## 0.3.1 — 2026-12-07

- Recall also searches the original stored text: each turn is split into
  overlapping windows, embedded at write time, and returned after the facts
  as notes with exact numbers, names and dates. Entity names that differ only
  in case, quotes, spacing, a leading article or `-`/`_` resolve to one node.
- Replaced the model-free fact extractor, which every Claude Code and Codex
  hook memory goes through. The old regular expression stored sentence
  fragments (`This | is | progress toward`) and let them supersede each other.
  Replayed over a real 2,419-turn hook store, facts went from 4,967 to 1,512,
  superseded facts from 1,577 to 12, and turns that recall flagged as
  "containing a superseded fact" from 1,102 (46%) to 12. Turns that yield no
  fact keep a whole-text note (437 → 1,326 notes). Facts now come only from
  plain clauses about named or definite subjects, and a fact replaces an
  earlier one only when its new value is a name, identifier or number.
- Added `cleanup reextract-hook-facts` (CLI, MCP, Python) to rebuild existing
  hook-captured facts with the new extractor: preview by default, `--apply` to
  change data. Original dates are kept, and facts the old extractor wrongly
  closed are restored. Turns written through the CLI, MCP or Python API are
  not touched.
- The vector pass now considers only entities that carry a current fact. On
  the stores above about half of all embedded entities had none and could
  take the top similarity slots without contributing anything.
- Models load from the local Hugging Face cache when present instead of
  sending about 65 Hub requests per process start: cold recall went from 9.4 s
  to 4.9 s on the same store, and recall works offline once models are cached.
- Recall text sends each stored turn once. A whole-turn note is left out of
  the fact list when the same turn is shown as an original-text passage, and
  is otherwise shortened to 300 characters; the `Memory <id> records` prefix
  and the query-entity/spectral-gap/pass header lines are gone, and each fact
  shows its date. On real stores, MCP text recall at `top_k=10` went from
  about 8.2k to 5k characters and hook context from 4.7k to 3.5–4.3k per
  prompt. `format: "json"` still returns the complete response.
- None of these paths are used by the published benchmark retrievers, so the
  benchmark numbers are unchanged.

## 0.3.0 — 2026-10-25

- Made ingestion, consolidation, and multi-step graph cleanup atomic, with
  nested savepoints and serialized concurrent entity creation.
- Fixed entity prefix collisions, wildcard lookup, mixed entity/literal
  contradictions, epoch-zero validity, and malformed extraction handling.
- Added searchable fallback notes by default, model-free graph/lexical recall,
  structured provenance, and historical recall across CLI, HTTP, and MCP.
- Batched embedding and SQL work, bounded the embedding cache, and handled
  empty lexical corpora and degenerate spectral clustering.
- Kept daemon health checks responsive during inference and protected startup
  with an OS lock so competing processes cannot replace a live socket.
- Hardened HTTP authentication, browser origins, request sizes, input types,
  error responses, and cleanup. Non-loopback binding now requires a token.
- Hardened MCP framing, notifications, argument validation, version negotiation,
  and machine-readable stdout. CLI environment defaults and server flags work
  consistently and errors return nonzero exit codes.
- Added complete verified SQLite backups and storage integrity checks; archive
  format/checksum validation is mandatory. New private data files use `0600`.
- Added cross-platform CI and regression coverage for failure recovery,
  concurrency, interface security, backups, and process-level integrations.
- Reran all 10 published retrieval configurations and seven matched-control/
  ablation arms: every score, subgroup metric, and scoring count reproduces.
- Ran 2,000 fresh LongMemEval-S QA evaluations. Memoria scores 80.2% with the
  plain reader and 86.6% with CoT; the control scores 76.4% and 83.8%.
  Retrieved evidence is unchanged from August, so these QA differences are not
  evidence of gains from the reliability changes. One control judgment reached
  its token limit, with at most a 0.2-point effect.
- Added independent benchmark output paths, QA model/stop-reason metadata,
  a comparison utility, and checksummed rerun artifacts.
- Refreshed setup instructions, API and upgrade guides, and reproducible
  benchmark commands. The suite passes all 194 tests on Linux and macOS CI.

See [the engineering review](docs/ENGINEERING_REVIEW_2026-10-25.md) for measured
database overhead, compatibility details, verification, and remaining limits.
See the [benchmark rerun](benchmarks/BENCHMARK_RERUN_2026-10-25.md) for full
results and [upgrade guide](docs/UPGRADING.md) for existing installations.

## 0.2.0 — 2026-08-12

- Added native, deterministic Claude Code and Codex lifecycle hooks with
  repository-scoped memory and a warm local daemon.
- Added `memoria install codex`, `memoria doctor codex`, idempotent hook
  installation, and Codex-compatible hook output.
- Added current-scope and all-scope storage reporting, soft and hard per-scope
  quotas, archive-first raw retention, checksummed restore, WAL checkpointing,
  optional VACUUM, and stale temporary-hook cleanup.
- Added MCP and HTTP storage-management surfaces; mutating retention and restore
  operations remain dry-run unless explicitly applied.
- Added audited LongMemEval-S, LoCoMo, and PerLTQA retrieval benchmarks and
  clarified the distinction between evidence retrieval and end-to-end QA.

## 0.1.0

- Initial local-first knowledge graph, spectral consolidation, hybrid
  retrieval, CLI, MCP server, and HTTP API.
