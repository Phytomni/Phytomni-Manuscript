# Bot run config contract (v1, Draft)

Status: **Draft** (`schema_version = 1`, pre-freeze definition candidate — not
yet frozen). This directory is a static contract definition pack with
synthetic test vectors, not a runtime delivery pack.

Producer: Phytomni-Bot (`contracts/bot_run_config.py`, `run_digests.py`,
`run_batch.py`). Consumers vendor this pack read-only by full commit SHA and
verify `MANIFEST.sha256`.

- `schema.json` — generated from `RunPackSchema` (indexing all 8 record models
  and 8 sub-models in `$defs`); do not hand-edit. `RunPackSchema` is a machine
  schema index only and never introduces a ninth transport file.
- `semantics.md` — transport layout, canonical ordering, digest whitelists,
  parent-chain and DAG invariants, witness binding, and safe error table.
- `fixtures/valid/` — synthetic 8-file batch packs covering core matrix,
  branching/unrun/rerank/supplements, role separation/hit-only/witness, and
  zero-byte empty-table cases.
- `fixtures/invalid/` — synthetic 8-file batch packs with one targeted
  structural or semantic rule violation each.
- `expected/` — matching per-case directories containing `assigned.json`,
  out-of-band `registration.json`, independently reviewed `expected.json`, and
  `witness.json` where applicable.
- `MANIFEST.sha256` — SHA-256 inventory covering every file in this pack except
  itself.

Regenerate the schema and field tables with
`uv run python scripts/export_contract_schemas.py`, then refresh the manifest
with
`uv run python scripts/contract_manifest.py write docs/contracts/bot-run-config/v1`.

## Fields

<!-- fields:start -->

### AttemptRecordV1

| Field                         | Type                       |
| ----------------------------- | -------------------------- |
| `schema_version`              | const 1                    |
| `experiment_id`               | string                     |
| `cell_id`                     | string                     |
| `turn_id`                     | string                     |
| `turn_seq`                    | integer                    |
| `run_id`                      | string                     |
| `business_attempt_no`         | integer                    |
| `stage_id`                    | string                     |
| `stage_order`                 | integer                    |
| `stage_entry_seq`             | integer                    |
| `work_unit_id`                | string                     |
| `unit_index`                  | integer                    |
| `role_key`                    | string                     |
| `call_id`                     | string                     |
| `attempt_no`                  | integer                    |
| `dispatch_id`                 | string                     |
| `parent_call_id`              | string \| null             |
| `call_category`               | enum (7 values)            |
| `counts_against_tool_budget`  | boolean                    |
| `dispatch_confirmation`       | enum (4 values)            |
| `request_digest`              | string \| null             |
| `response_digest`             | string \| null             |
| `requested_model`             | string \| null             |
| `bound_model`                 | string \| null             |
| `reported_model`              | string \| null             |
| `deployment_verified_version` | string \| null             |
| `deployment_evidence_digest`  | string \| null             |
| `model_fallback_reason`       | string \| null             |
| `seed_sent`                   | integer \| null            |
| `seed_verification`           | enum (5 values)            |
| `retrieval_mode`              | enum (6 values)            |
| `retrieval_scope_digest`      | string \| null             |
| `internal_rerank`             | RerankStateV1              |
| `external_rerank`             | RerankStateV1              |
| `service_version`             | string \| null             |
| `data_snapshot_version`       | string \| null             |
| `generation_params`           | GenerationParamsV1 \| null |
| `policy_deviation_codes`      | array of string            |
| `usage`                       | ResourceUsageV1            |
| `started_ts`                  | string                     |
| `finished_ts`                 | string \| null             |
| `outcome`                     | enum (6 values)            |
| `error_code`                  | string \| null             |
| `missing_evidence_reasons`    | array of string            |

- `call_category` values: `model`, `retrieval`, `external_rerank`, `nl2sql`,
  `database`, `tool`, `relay_gateway`.
- `dispatch_confirmation` values: `reserved_unconfirmed`, `confirmed_sent`,
  `proved_unsent`, `send_unknown`.
- `seed_verification` values: `not_applicable`, `verified`, `echo_only`,
  `unverified`, `unsupported`.
- `retrieval_mode` values: `none`, `fixed`, `lexical`, `semantic`, `hybrid`,
  `unknown`.
- `outcome` values: `succeeded`, `failed`, `cancelled`, `timed_out`, `unknown`,
  `unconfirmed`.

### BatchManifestV1

| Field                               | Type                       |
| ----------------------------------- | -------------------------- |
| `schema_version`                    | const 1                    |
| `contract_name`                     | const bot-run-config       |
| `contract_manifest_sha256`          | string                     |
| `producer_commit`                   | string                     |
| `experiment_id`                     | string                     |
| `executor_repo`                     | const bot                  |
| `plan_digest`                       | string                     |
| `projection_digest`                 | string                     |
| `observation_id`                    | string                     |
| `batch_id`                          | string                     |
| `batch_revision`                    | integer                    |
| `prior_manifest_sha256`             | string \| null             |
| `prior_observation_manifest_sha256` | string \| null             |
| `revision_reason`                   | string \| null             |
| `revision_evidence_refs`            | array of string            |
| `changed_cell_ids`                  | array of string            |
| `cutoff_ts`                         | string                     |
| `exported_ts`                       | string                     |
| `witness_ref`                       | string                     |
| `witness_manifest_sha256`           | string                     |
| `stream_watermarks`                 | array of StreamWatermarkV1 |
| `assigned_cell_set_digest`          | string                     |
| `assigned_cell_count`               | integer                    |
| `files`                             | array of FileEntryV1       |

### BudgetPolicyV1

| Field               | Type                          |
| ------------------- | ----------------------------- |
| `turn_tool_cap`     | integer                       |
| `scenario_tool_cap` | integer                       |
| `max_turns`         | integer                       |
| `unit`              | const actual_outbound_attempt |

### EventRecordV1

| Field                  | Type                                                |
| ---------------------- | --------------------------------------------------- |
| `schema_version`       | const 1                                             |
| `experiment_id`        | string                                              |
| `cell_id`              | string                                              |
| `subject_kind`         | enum scenario, turn, run, stage, work_unit, attempt |
| `subject_id`           | string                                              |
| `run_id`               | string \| null                                      |
| `role_key`             | string \| null                                      |
| `producer_id`          | string                                              |
| `stream_id`            | string                                              |
| `seq`                  | integer                                             |
| `event_id`             | string                                              |
| `event_ts`             | string                                              |
| `recorded_ts`          | string \| null                                      |
| `causal_refs`          | array of string                                     |
| `event_type`           | enum (14 values)                                    |
| `reason_code`          | string \| null                                      |
| `dispatch_id`          | string \| null                                      |
| `supplement_seq`       | integer \| null                                     |
| `updated_input_digest` | string \| null                                      |
| `cache_source_scope`   | enum (5 values) \| null                             |
| `count_delta`          | integer \| null                                     |
| `evidence_ref`         | string \| null                                      |

- `event_type` values: `cache_hit`, `dedup_hit`, `budget_reserved`,
  `dispatch_confirmed`, `budget_settled`, `budget_released`, `rerank_degraded`,
  `approval_supplement`, `paused`, `resumed`, `handover`, `stopped`,
  `drift_detected`, `correction_note`.
- `cache_source_scope` values: `same_cell`, `cross_arm`, `cross_replicate`,
  `external_run`, `unknown`.

### FileEntryV1

| Field         | Type            |
| ------------- | --------------- |
| `path`        | enum (7 values) |
| `row_count`   | integer         |
| `byte_length` | integer         |
| `sha256`      | string          |

- `path` values: `scenarios.jsonl`, `turns.jsonl`, `runs.jsonl`, `stages.jsonl`,
  `work_units.jsonl`, `attempts.jsonl`, `events.jsonl`.

### GenerationParamsV1

| Field                      | Type                                        |
| -------------------------- | ------------------------------------------- |
| `temperature`              | number \| null                              |
| `top_p`                    | number \| null                              |
| `frequency_penalty`        | number \| null                              |
| `presence_penalty`         | number \| null                              |
| `n`                        | integer \| null                             |
| `max_tokens`               | integer \| null                             |
| `reasoning_effort`         | string \| null                              |
| `response_format_type`     | enum text, json_object, json_schema \| null |
| `missing_evidence_reasons` | array of string                             |

### PromptTemplateRefV1

| Field         | Type   |
| ------------- | ------ |
| `template_id` | string |
| `sha256`      | string |

### RerankStateV1

| Field             | Type                                    |
| ----------------- | --------------------------------------- |
| `applicable`      | boolean                                 |
| `policy`          | enum on, off, auto, unknown \| null     |
| `raw_status`      | enum (6 values) \| null                 |
| `effective`       | enum enabled, disabled, unknown \| null |
| `degraded_reason` | string \| null                          |

- `raw_status` values: `applied`, `explicit_off`, `degraded_off`,
  `unmet_unavailable`, `skipped_empty`, `unknown`.

### ResourceUsageV1

| Field                   | Type            |
| ----------------------- | --------------- |
| `tool_attempts_charged` | integer         |
| `tool_attempts_pending` | integer         |
| `model_calls`           | integer         |
| `prompt_tokens`         | integer \| null |
| `completion_tokens`     | integer \| null |
| `cost_usd`              | number \| null  |
| `duration_ms`           | integer \| null |
| `has_unknown_usage`     | boolean         |

### RetryPolicyV1

| Field          | Type    |
| -------------- | ------- |
| `max_attempts` | integer |
| `backoff`      | string  |

### RunPackSchema

| Field        | Type                      |
| ------------ | ------------------------- |
| `manifest`   | BatchManifestV1           |
| `scenarios`  | array of ScenarioRecordV1 |
| `turns`      | array of TurnRecordV1     |
| `runs`       | array of RunRecordV1      |
| `stages`     | array of StageRecordV1    |
| `work_units` | array of WorkUnitRecordV1 |
| `attempts`   | array of AttemptRecordV1  |
| `events`     | array of EventRecordV1    |

### RunRecordV1

| Field                      | Type                                 |
| -------------------------- | ------------------------------------ |
| `schema_version`           | const 1                              |
| `experiment_id`            | string                               |
| `cell_id`                  | string                               |
| `turn_id`                  | string                               |
| `turn_seq`                 | integer                              |
| `run_id`                   | string                               |
| `run_role`                 | enum (5 values)                      |
| `business_attempt_no`      | integer                              |
| `prior_run_id`             | string \| null                       |
| `bot_run_id`               | string \| null                       |
| `origin`                   | enum standalone, web                 |
| `submission_id`            | string \| null                       |
| `requested_config`         | string                               |
| `workflow_profile`         | string \| null                       |
| `workflow_version`         | string \| null                       |
| `evidence_mode`            | enum (3 values) \| null              |
| `budget_policy`            | BudgetPolicyV1                       |
| `randomness_protocol`      | enum seed_controlled, natural_random |
| `seed_requested`           | integer \| null                      |
| `observation_mode`         | enum observed, synthetic, unknown    |
| `progress_state`           | enum (4 values)                      |
| `run_status`               | enum (5 values)                      |
| `output_ref`               | string \| null                       |
| `output_revision`          | integer \| null                      |
| `output_digest`            | string \| null                       |
| `usage`                    | ResourceUsageV1                      |
| `missing_evidence_reasons` | array of string                      |
| `non_attributable_reasons` | array of string                      |
| `input_digest`             | string                               |
| `effective_config_digest`  | string                               |
| `run_receipt_digest`       | string                               |

- `run_role` values: `primary`, `retry`, `stage_replay`, `downstream_replay`,
  `derived_eval`.
- `evidence_mode` values: `none`, `fixed_evidence`,
  `matched_retrieval_autonomous`.
- `progress_state` values: `in_progress`, `paused`, `awaiting_reconciliation`,
  `terminal`.
- `run_status` values: `succeeded`, `failed`, `cancelled`, `timed_out`,
  `unknown`.

### ScenarioRecordV1

| Field                  | Type                                         |
| ---------------------- | -------------------------------------------- |
| `schema_version`       | const 1                                      |
| `experiment_id`        | string                                       |
| `cell_id`              | string                                       |
| `scenario_id`          | string                                       |
| `question_id`          | string                                       |
| `replicate_id`         | string                                       |
| `arm_id`               | string                                       |
| `input_source_stratum` | enum baseline, candidate, independent, none  |
| `execution_mode`       | enum product_baseline, controlled_experiment |
| `entry_mode`           | enum direct_agent, expert_auto               |
| `initial_goal_id`      | string                                       |
| `initial_goal_digest`  | string                                       |
| `script_digest`        | string \| null                               |
| `budget_policy`        | BudgetPolicyV1                               |
| `progress_state`       | enum (5 values)                              |
| `terminal_status`      | enum (5 values) \| null                      |
| `stop_or_unrun_reason` | string \| null                               |
| `usage`                | ResourceUsageV1                              |
| `budget_violation`     | boolean                                      |
| `shared_evidence_refs` | array of string                              |

- `progress_state` values: `not_run`, `in_progress`, `paused`,
  `awaiting_reconciliation`, `terminal`.
- `terminal_status` values: `succeeded`, `failed`, `cancelled`, `timed_out`,
  `unknown`.

### StageRecordV1

| Field                              | Type                                  |
| ---------------------------------- | ------------------------------------- |
| `schema_version`                   | const 1                               |
| `experiment_id`                    | string                                |
| `cell_id`                          | string                                |
| `turn_id`                          | string                                |
| `turn_seq`                         | integer                               |
| `run_id`                           | string                                |
| `business_attempt_no`              | integer                               |
| `stage_id`                         | string                                |
| `stage_order`                      | integer                               |
| `stage_entry_seq`                  | integer                               |
| `stage_key`                        | string                                |
| `upstream_input_source`            | enum (5 values)                       |
| `upstream_section_digest`          | string \| null                        |
| `stage_input_digest`               | string \| null                        |
| `stage_output_digest`              | string \| null                        |
| `evidence_digest`                  | string \| null                        |
| `evidence_access_digest`           | string \| null                        |
| `prompt_templates`                 | array of PromptTemplateRefV1 \| null  |
| `prompt_digest`                    | string \| null                        |
| `tool_permissions`                 | array of string \| null               |
| `network_access`                   | enum none, allowlisted, open, unknown |
| `network_allowlist_digest`         | string \| null                        |
| `retry_policy`                     | RetryPolicyV1 \| null                 |
| `cache_policy`                     | string \| null                        |
| `dedup_policy`                     | string \| null                        |
| `cache_identity`                   | string \| null                        |
| `dedup_identity`                   | string \| null                        |
| `retrieval_policy`                 | string \| null                        |
| `internal_rerank_policy`           | enum on, off, auto, unknown \| null   |
| `external_rerank_policy`           | enum on, off, auto, unknown \| null   |
| `non_target_service_config_digest` | string \| null                        |
| `expected_unit_ids`                | array of string                       |
| `expected_units_ref`               | string \| null                        |
| `stage_status`                     | enum (9 values)                       |
| `aggregation_status`               | enum (6 values)                       |
| `missing_evidence_reasons`         | array of string                       |

- `upstream_input_source` values: `live_parent`, `frozen_baseline`,
  `frozen_candidate`, `frozen_independent`, `initial_turn`.
- `stage_status` values: `not_reached`, `skipped`, `in_progress`, `paused`,
  `succeeded`, `failed`, `cancelled`, `timed_out`, `unknown`.
- `aggregation_status` values: `not_applicable`, `complete`, `partial`,
  `substituted`, `failed`, `unknown`.

### StreamWatermarkV1

| Field         | Type    |
| ------------- | ------- |
| `cell_id`     | string  |
| `producer_id` | string  |
| `stream_id`   | string  |
| `last_seq`    | integer |

### TurnRecordV1

| Field                       | Type                           |
| --------------------------- | ------------------------------ |
| `schema_version`            | const 1                        |
| `experiment_id`             | string                         |
| `cell_id`                   | string                         |
| `turn_id`                   | string                         |
| `turn_seq`                  | integer                        |
| `prior_turn_id`             | string \| null                 |
| `goal_id`                   | string                         |
| `prior_goal_id`             | string \| null                 |
| `script_node_id`            | string \| null                 |
| `history_digest`            | string                         |
| `input_digest`              | string                         |
| `supplement_count`          | integer                        |
| `latest_input_digest`       | string                         |
| `entry_mode`                | enum direct_agent, expert_auto |
| `candidate_set_digest`      | string \| null                 |
| `candidate_count`           | integer \| null                |
| `c8_intent_ref`             | string \| null                 |
| `selected_agent`            | string \| null                 |
| `params_valid`              | boolean \| null                |
| `dispatched`                | boolean                        |
| `no_run_reason`             | string \| null                 |
| `turn_budget_cap`           | integer                        |
| `turn_usage`                | ResourceUsageV1                |
| `delivered_run_id`          | string \| null                 |
| `delivered_output_revision` | integer \| null                |
| `delivered_output_digest`   | string \| null                 |

### WorkUnitRecordV1

| Field                         | Type            |
| ----------------------------- | --------------- |
| `schema_version`              | const 1         |
| `experiment_id`               | string          |
| `cell_id`                     | string          |
| `turn_id`                     | string          |
| `turn_seq`                    | integer         |
| `run_id`                      | string          |
| `business_attempt_no`         | integer         |
| `stage_id`                    | string          |
| `stage_order`                 | integer         |
| `stage_entry_seq`             | integer         |
| `work_unit_id`                | string          |
| `unit_index`                  | integer         |
| `unit_status`                 | enum (8 values) |
| `selected_output_status`      | enum (5 values) |
| `substitution_source_unit_id` | string \| null  |
| `substitution_reason`         | string \| null  |
| `material_digest`             | string \| null  |
| `material_ref`                | string \| null  |
| `checkpoint_ref`              | string \| null  |
| `missing_evidence_reasons`    | array of string |

- `unit_status` values: `not_started`, `in_progress`, `paused`, `succeeded`,
  `failed`, `cancelled`, `timed_out`, `unknown`.
- `selected_output_status` values: `unit_output`, `draft_substituted`, `none`,
  `conflict`, `unknown`.

<!-- fields:end -->
