# Candidate snapshot contract (v1)

Producer: Phytomni-Bot (`agents/network/chain.py`). Consumers vendor this
pack read-only by full commit SHA and verify `MANIFEST.sha256`.

- `schema.json` — generated from `CandidateSnapshotV1`; do not hand-edit.
- `semantics.md` — replay, digest, scope, and error-code rules.
- `fixtures/producer/` — synthetic CSV inputs.
- `fixtures/valid/` — real producer output for those inputs.
- `fixtures/invalid/` — one rule violation each.
- `expected/` — independently reviewed outcome per fixture.

Regenerate the schema and field table with
`uv run python scripts/export_contract_schemas.py`, then refresh the
manifest with
`uv run python scripts/contract_manifest.py write docs/contracts/candidate-snapshot/v1`.

## Fields

<!-- fields:start -->

### CandidateRowV1

| Field              | Type            |
| ------------------ | --------------- |
| `source_row_index` | integer         |
| `entity_id`        | string          |
| `raw_id`           | string          |
| `initial_rank`     | integer \| null |
| `score`            | number \| null  |
| `network_evidence` | string \| null  |
| `tie_group`        | string \| null  |

### CandidateSnapshotV1

| Field                  | Type                               |
| ---------------------- | ---------------------------------- |
| `schema_version`       | const 1                            |
| `snapshot_id`          | string                             |
| `scope_flag`           | enum full_snapshot, truncated_only |
| `pre_truncation_total` | integer \| null                    |
| `data_version`         | string \| null                     |
| `source_file_sha256`   | string \| null                     |
| `source_ref`           | string \| null                     |
| `missing_scope_note`   | string \| null                     |
| `alias_dedup_map`      | object                             |
| `candidates`           | array of CandidateRowV1            |
| `filter_events`        | array of FilterEventV1             |
| `manual_additions`     | array of ManualAdditionV1          |
| `top20_gene_ids`       | array of string                    |
| `snapshot_sha256`      | string                             |

### FilterEventV1

| Field              | Type                                          |
| ------------------ | --------------------------------------------- |
| `step_seq`         | integer                                       |
| `stage`            | string                                        |
| `source_row_index` | integer \| null                               |
| `entity_id`        | string                                        |
| `action`           | enum keep, exclude, rerank, deduplicate_alias |
| `reason`           | string \| null                                |
| `new_rank`         | integer \| null                               |
| `new_score`        | number \| null                                |

### ManualAdditionV1

| Field              | Type            |
| ------------------ | --------------- |
| `entity_id`        | string          |
| `reason`           | string          |
| `source_ref`       | string          |
| `added_ts`         | string          |
| `step_seq`         | integer         |
| `target_rank`      | integer \| null |
| `score`            | number \| null  |
| `network_evidence` | string \| null  |

<!-- fields:end -->
