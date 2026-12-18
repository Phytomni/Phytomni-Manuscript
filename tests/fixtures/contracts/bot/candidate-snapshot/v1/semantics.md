# Candidate snapshot semantics (v1)

This document defines the cross-repository semantic, replay, digest, and
validation rules for `candidate-snapshot` v1 (`schema_version = 1`).

## Core rules

### 1. Scope proof and source provenance (`scope_flag`)

- `full_snapshot` requires upstream proof that the captured rows represent
  the complete pre-truncation table: `pre_truncation_total` must equal
  `len(candidates)`, `source_ref` must be a non-empty sanitized source
  identifier naming the collection source or stage, and `missing_scope_note`
  must be `null`. A row count of 20 or more does not by itself prove full
  coverage.
- `truncated_only` applies when upstream only returned an already-truncated
  excerpt or could not verify completeness: `missing_scope_note` must be
  non-empty, `pre_truncation_total` may be `null`, and unseen ranks must not
  be inferred.
- When an original input file exists, `source_file_sha256` must be the
  lowercase 64-character hex SHA-256 of that file's raw bytes (never a hash
  of re-exported JSON). When no input file exists, `source_file_sha256` is
  `null`.

### 2. Candidate identity, initial order, ties, and alias deduplication

- Original rows are keyed by unique non-negative `source_row_index` values.
- Initial order places known `initial_rank` values (`>= 1`) ascending, places
  rows with `initial_rank: null` at the end, and breaks equal ranks stably by
  ascending `source_row_index`. Shared-score ties keep `tie_group`. Original
  `source_row_index` and `initial_rank` are never mutated by later reranking.
- Multiple rows may map to the same canonical `entity_id`. Every value in
  `alias_dedup_map` must name a distinct `entity_id` present in `candidates`
  (`alias != target`). Each `deduplicate_alias` event must name a row-backed
  entry (`source_row_index` non-null) and leave at least one other row-backed
  entry with the same `entity_id` in the working list.

### 3. Unified `step_seq` replay of `filter_events` and `manual_additions`

- Merge `filter_events` and `manual_additions` into a single sequence sorted
  by `step_seq`. Values must form a contiguous range `1..N` with no gaps or
  duplicates.
- Filter events require the target item to be present in the working list;
  when `source_row_index` is non-null, it must match a row in `candidates` with
  the same `entity_id`. `keep` preserves position, `exclude` removes the
  item, `rerank` moves the item to 1-based `new_rank`
  (`1 <= new_rank <= len(current)`), and `deduplicate_alias` removes the
  duplicate row while requiring a surviving row-backed item.
- Manual additions appear only in `manual_additions` (not as filter events),
  must introduce an `entity_id` not already in `candidates` or earlier manual
  steps, carry no `initial_rank`, and insert at 1-based `target_rank`
  (`1 <= target_rank <= len(current) + 1`) or append when `target_rank` is
  `null`.

### 4. Final dispatch list (`top20_gene_ids`) and cutoff accountability

- Every stage preserves its actual filtering, deduplication, reranking, manual
  insertion, and cutoff events (`keep` / `exclude`).
- After replaying all operations, the working list must contain unique
  `entity_id` values and at most 20 items. `top20_gene_ids` must equal that
  exact replayed sequence; producers must never substitute the raw first 20
  rows or silently drop excess items without cutoff events.

### 5. Canonical digest (`snapshot_sha256`) and short identifier (`snapshot_id`)

- Strip derived fields (`snapshot_id`, `snapshot_sha256`), sort `candidates`
  by `source_row_index`, sort `filter_events` by `step_seq`, and sort
  `manual_additions` by `step_seq`, while preserving `top20_gene_ids` and all
  other arrays in order.
- Compute `snapshot_sha256` as the lowercase 64-character hex SHA-256 over
  canonical UTF-8 JSON bytes (keys sorted by Unicode code point, compact
  `separators=(",", ":")`, `ensure_ascii=False`, `allow_nan=False`, no BOM or
  trailing newline).
- Set `snapshot_id` to `snapshot_sha256[:16]`. Consumers must verify the full
  `snapshot_sha256` digest rather than relying on `snapshot_id`, and verify
  input file, snapshot, and output artifact digests independently.

## Validation order

Contract validation runs strictly in this fixed sequence and stops on the
first error:

`Schema -> Scope -> Aliases -> Digest -> Short ID -> Replay`

- **Schema error comparison rule:** When comparing `"schema"` failures across
  producers and consumers, compare only `error_code == "schema"` (never the
  field path string), because schema engines format nested paths differently.

## Error codes

### Parser-layer error codes

Strict UTF-8 JSON decoding runs before contract validation and emits:

- `duplicate_key`: A JSON object contains a repeated key.
- `invalid_json`: Malformed JSON, BOM, invalid UTF-8, non-finite number, or
  unpaired Unicode surrogate.

### Contract validation error codes

- `schema` (`Schema`): Structural, type, pattern, extra-field, or non-finite
  value error.
- `pre_truncation_total_mismatch` (`Scope`): `full_snapshot` has
  `pre_truncation_total != len(candidates)`.
- `full_snapshot_requires_source_ref` (`Scope`): `full_snapshot` has `null` or
  empty `source_ref`.
- `full_snapshot_has_missing_note` (`Scope`): `full_snapshot` sets a non-null
  `missing_scope_note`.
- `truncated_requires_missing_note` (`Scope`): `truncated_only` has `null` or
  empty `missing_scope_note`.
- `alias_target_unknown` (`Aliases`): An `alias_dedup_map` target is missing
  from `candidates` or equals its key.
- `snapshot_sha256_mismatch` (`Digest`): `snapshot_sha256` does not match
  canonical body digest.
- `snapshot_id_mismatch` (`Short ID`): `snapshot_id` does not equal
  `snapshot_sha256[:16]`.
- `duplicate_source_row_index` (`Replay`): Two entries in `candidates` share
  the same `source_row_index`.
- `step_seq_not_contiguous` (`Replay`): Combined `step_seq` values are not
  contiguous `1..N`.
- `manual_entity_exists` (`Replay`): A `manual_additions` entry duplicates an
  existing or earlier-added entity.
- `target_rank_out_of_range` (`Replay`): `manual_additions[].target_rank` is
  outside `1..len(current) + 1`.
- `row_entity_mismatch` (`Replay`): `filter_events[].source_row_index` is
  missing or mismatches `entity_id`.
- `item_not_in_list` (`Replay`): A filter event targets an item not currently
  in the working list.
- `new_rank_out_of_range` (`Replay`): `rerank` has `new_rank` missing or
  outside `1..len(current)`.
- `dedup_requires_row` (`Replay`): `deduplicate_alias` specifies
  `source_row_index: null`.
- `dedup_without_survivor` (`Replay`): `deduplicate_alias` would leave no
  row-backed item for `entity_id`.
- `duplicate_after_replay` (`Replay`): Surviving working list after replay
  contains duplicate `entity_id` entries.
- `dispatch_over_limit` (`Replay`): Surviving working list after replay
  exceeds 20 entries.
- `top20_mismatch` (`Replay`): `top20_gene_ids` does not equal the replayed
  working list.
