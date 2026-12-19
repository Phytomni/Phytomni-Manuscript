# C5 research plan, execution projection, binding, and trust lock (`c5-plan-v1`)

This document specifies the Manuscript-owned synthetic contract pack for C5
research manifests (`plan.json`), blind execution projections
(`projection.json`), external binding receipts (`binding.json`), and
pre-registered trust locks (`trust.json`) at `schema_version = 1` and
protocol version `c5-plan-v1`.

## Core rules

### 1. Identifiers, digests, timestamps, and canonical JSON

- **Identifiers (`Id`)**: `^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$` (ASCII only).
- **Content digests (`Sha256`)**: `^[a-f0-9]{64}$` computed over canonical
  UTF-8 JSON bytes (`sort_keys=True`, `separators=(",", ":")`,
  `ensure_ascii=False`, `allow_nan=False`, no BOM or trailing newline).
- **Commit SHAs (`CommitSha`)**: `^[a-f0-9]{40}$` (full 40-char lowercase
  hex; short or uppercase SHAs are rejected).
- **Timestamps (`Ts`)**: UTC milliseconds `YYYY-MM-DDTHH:mm:ss.sssZ`
  validated as real calendar dates.
- **No silent coercion**: `bool` is never accepted as `int`, non-finite
  floats (`NaN`, `Infinity`) are rejected, duplicate JSON keys and unpaired
  Unicode surrogates are rejected.
- **Zero untrusted echo**: `PlanContractError(code, path)` formats strictly
  as `f"{code} at {path}"`, suppresses inner exception causes (`from None`),
  and always redacts dynamic keys in open-structure mappings (`script_rules`,
  `gold`, `reviewers`) to `<key>` (keeping only fixed schema field names and
  normalized constant forbidden key names).

### 2. Frozen research manifest (`plan.json`)

Manuscript owns the complete closed-schema research manifest.

- **Top-level required keys**: `schema_version` (`1`),
  `plan_protocol_version` (`"c5-plan-v1"`), `experiment_id`, `plan_version`,
  `batches`, `arms`, `scenarios`, `cells`, `comparisons`,
  `retry_and_output_rules`, `evaluation_protocol`, `stopping_rules`.
  `plan_digest` is optional on raw input and always present on the frozen
  plan; if supplied on input, it must match the recomputed digest.
- **Canonical ordering (order-invariant digest)**:
  - `batches`: sorted ascending.
  - `arms`: sorted ascending by `arm_id`.
  - `scenarios`: sorted ascending by `scenario_id` (`material_refs` keeps
    its exact declared order because material order is semantically binding).
  - `cells`: sorted ascending by `cell_id`.
  - `comparisons`: sorted ascending by `comparison_id`, with
    `allowed_changed_fields`, `applicable_stages`, and
    `non_target_constraints` sorted ascending, and `planned_cell_pairs`
    sorted by `(left_cell_id, right_cell_id)`.
- **Arms (`arms[]`)**: closed objects with opaque blind `arm_id`,
  `requested_config`, `workflow_profile`, `model_profile`,
  `intervention_scope` (`none`, `full_workflow`, `single_stage`,
  `external_nl2sql`), `stage_key` (required `Id` iff
  `intervention_scope == "single_stage"`, else `null`), `evidence_mode`
  (`none`, `fixed_evidence`, `matched_retrieval_autonomous`),
  `execution_mode` (`product_baseline`, `controlled_experiment`),
  `entry_mode` (`direct_agent`, `expert_auto`), `randomness_protocol`
  (`seed_controlled`, `natural_random`), and private `arm_label_private`.
- **Scenarios (`scenarios[]`)**: closed objects with `scenario_id`,
  `question_id`, `input_source_stratum` (`baseline`, `candidate`,
  `independent`, `none`), `initial_goal_id`, `initial_goal_digest`,
  `material_refs`, `script_digest` (`Sha256` or `null`), `script_rules`
  (nullable object containing no forbidden projection keys at any depth,
  matched case-insensitively), `budget_policy` (`turn_tool_cap >= 0`,
  `scenario_tool_cap >= 0`, `max_turns >= 1`,
  `unit == "actual_outbound_attempt"`), private `gold`, and private
  `reviewers`.
- **Sparse cells (`cells[]`)**: unique `cell_id` and unique
  `(scenario_id, replicate_id, arm_id)`. Every `scenario_id`, `arm_id`, and
  `batch_id` must exist in the manifest. `executor_repo` must be `"bot"` or
  `"manuscript"`. `cohort_tier` must be `"core"` or `"stratified_extension"`;
  `sampling_rule_id` is required iff `cohort_tier == "stratified_extension"`,
  else `null`. `seed_requested` is a non-negative `int` iff the arm's
  `randomness_protocol == "seed_controlled"`, else `null`. Unplanned
  combinations have no cell and are never backfilled.
- **Disjoint executor partitions**: partitioning `cells` by
  `(executor_repo, batch_id)` produces pairwise-disjoint subsets whose union
  equals the complete planned cell set `E`.
- **Comparisons (`comparisons[]`)**: unique `comparison_id`, distinct
  existing `arm_a_id` and `arm_b_id` sharing the same `randomness_protocol`,
  `execution_mode`, and `evidence_mode`, valid `comparison_unit`
  (`local_stage`, `downstream`, `single_turn`, `multi_turn`), valid
  `target_factor` (`model`, `workflow`, `retrieval_mode`, `internal_rerank`,
  `external_rerank`, `nl2sql_service`, `stage_intervention`), non-empty
  sorted unique `allowed_changed_fields`, non-empty `expected_direction`,
  sorted unique `applicable_stages`, sorted unique `non_target_constraints`,
  and non-empty `planned_cell_pairs` where every `left_cell_id` /
  `right_cell_id` exists in `cells`, matches `arm_a_id` / `arm_b_id`, shares
  `replicate_id`, shares `input_source_stratum`, and either shares
  `scenario_id` (mandatory for `local_stage` and `downstream`) or shares
  `question_id` (`single_turn` and `multi_turn`). Cross-batch and
  cross-executor partners are allowed.
- **Retry, evaluation, and stopping rules**:
  - `retry_and_output_rules.allow_unplanned_rerun` must be strictly `false`.
  - `evaluation_protocol` (`protocol_version`, `evaluation_form` in
    `{"single_answer", "joint_blind"}`, `scorer_version`, `blinding_version`)
    is private to Manuscript and never projected.
  - `stopping_rules` locks `halt_on_drift`, `halt_on_budget_unknown`, and
    `max_consecutive_infra_failures >= 1`.

### 3. Blind execution projection (`projection.json`)

`project(plan, executor, batch)` produces a strictly whitelisted, deeply
immutable projection for one `(executor_repo, batch_id)` partition:

- Contains only `schema_version`, `projection_protocol_version`,
  `experiment_id`, `plan_digest`, `executor_repo`, `batch_id`,
  `assigned_cell_set_digest`, `assigned_cells`, `arms`, `scenarios`,
  `retry_and_output_rules`, `stopping_rules`, and `projection_digest`.
- `assigned_cells` includes only cells for `(executor, batch)` sorted by
  `cell_id` (stripping `executor_repo` and `batch_id` which live at the top
  level).
- `arms` includes only arms referenced by `assigned_cells`, sorted by
  `arm_id`, with `arm_label_private` stripped.
- `scenarios` includes only scenarios referenced by `assigned_cells`, sorted
  by `scenario_id`, with `gold` and `reviewers` stripped.
- **Blinding guarantee**: none of `FORBIDDEN_PROJECTION_KEYS` (`arm_a_id`,
  `arm_b_id`, `arm_label_private`, `blind_key`, `comparison_id`,
  `comparisons`, `evaluation_labels`, `evaluation_protocol`, `gold`,
  `ground_truth`, `judgments`, `left_cell_id`, `partner_cell_id`,
  `planned_cell_pairs`, `reviewers`, `right_cell_id`, `rubric`, `scores`,
  `standard_answer`, `verdicts`) may appear as a key (matched
  case-insensitively) anywhere in `script_rules` or in a projection at any
  nesting depth.

### 4. External binding receipt (`binding.json`), trust lock (`trust.json`), and anti-replay claims

- **Binding (`binding.json`)**: external receipt binding `schema_version`,
  `projection_protocol_version`, `experiment_id`, `executor_repo`,
  `batch_id`, `observation_id`, `plan_digest`, and `projection_digest`.
- **Pre-registered trust lock (`trust.json`)**: stored outside the exchange
  directory and read-only to executors. Locks `schema_version`,
  `experiment_id`, `executor_repo`, `batch_id`, `observation_id`,
  `authority_generation >= 1`, `holder_ref`, four 40-hex commit SHAs
  (`def_sha`, `plan_sha`, `producer_sha`, `reader_sha`),
  `contract_version >= 1`, `projection_protocol_version`, `plan_digest`,
  `projection_digest`, `allowed_scope` (`offline_synthetic` or
  `controlled_real`), `valid_from_ts < valid_until_ts`, and `revoked`.
- **Authority generation anti-replay & idempotent claims**:
  - Locks are indexed by 5-tuple claim key
    `(experiment_id, executor_repo, batch_id, observation_id, authority_generation)`
    within partition `(experiment_id, executor_repo, batch_id, observation_id)`.
  - `lookup_trust_claim(registry, lock)` resolves a lock against a
    pre-registered ledger:
    1. If the exact 5-tuple exists in `registry` with conflicting non-`revoked`
       fields, reject (`trust_lock_conflict`).
    2. If the registry record for that 5-tuple has `revoked: true` (even if
       the caller presents a stale `revoked: false` copy), or if the lock
       itself has `revoked: true`, reject (`revoked_trust_lock`).
    3. If any entry in the same 4-tuple partition has a strictly higher
       `authority_generation`, reject (`stale_authority_generation`) even if
       the older snapshot says `revoked: false`.
    4. If the exact 5-tuple matches an active latest registry entry, return
       that original registered state idempotently (no re-issue).
  - `validate_trust_lock` and `verify_projection_against_trust` also accept
    `registry`, `min_authority_generation`, and `revoked_generations` to
    enforce anti-replay monotonicity and revocation lists; passing an empty
    `expected_shas={}` is rejected (`empty_collection`).
- **Time window & binding cross-check**:
  - When `now_ts` is supplied, the lock is valid iff
    `valid_from_ts <= now_ts <= valid_until_ts`.
  - Both `projection.json` and `binding.json` are decoded with strict JSON
    parsing, validated independently, and cross-checked against `trust.json`
    on `(experiment_id, executor_repo, batch_id, observation_id)`,
    `projection_protocol_version`, `plan_digest`, and `projection_digest`.
    Simultaneously swapping `(projection, binding)` to another self-consistent
    pair is rejected by `trust.json`.

## Error codes

All violations raise `PlanContractError(code, path)` with message
`f"{code} at {path}"`, `err.__cause__ is None`, and never echo untrusted
input values or dynamic keys:

- Parser: `duplicate_key`, `invalid_json`
- Structure & primitives: `invalid_type`, `missing_field`,
  `unexpected_field`, `empty_collection`, `invalid_value`,
  `invalid_schema_version`, `invalid_protocol_version`, `invalid_id`,
  `invalid_sha256`, `invalid_commit_sha`, `invalid_timestamp`
- Domain enums: `invalid_executor`, `invalid_intervention_scope`,
  `invalid_target_factor`, `invalid_comparison_unit`,
  `invalid_execution_mode`, `invalid_entry_mode`, `invalid_evidence_mode`,
  `invalid_randomness_protocol`, `invalid_input_stratum`,
  `invalid_cohort_tier`, `invalid_budget_unit`, `invalid_evaluation_form`,
  `invalid_allowed_scope`
- Conditional rules: `stage_key_required`, `stage_key_forbidden`,
  `sampling_rule_required`, `sampling_rule_forbidden`, `seed_required`,
  `seed_forbidden`, `unplanned_rerun_forbidden`
- Uniqueness & references: `duplicate_batch_id`, `duplicate_arm_id`,
  `duplicate_scenario_id`, `duplicate_cell_id`, `duplicate_cell_key`,
  `duplicate_comparison_id`, `duplicate_cell_pair`, `duplicate_item`,
  `unknown_batch_id`, `unknown_arm_id`, `unknown_scenario_id`,
  `missing_partner_cell`, `same_arm_comparison`, `pair_arm_mismatch`,
  `pair_key_mismatch`, `randomness_protocol_mismatch`,
  `execution_mode_mismatch`, `evidence_mode_mismatch`,
  `input_stratum_mismatch`, `stage_input_instance_mismatch`
- Blinding & digests: `forbidden_projection_key`, `plan_digest_mismatch`,
  `projection_digest_mismatch`, `assigned_cell_set_digest_mismatch`,
  `projection_order_invalid`, `projection_reference_mismatch`,
  `projection_plan_mismatch`
- Trust lock & anti-replay: `invalid_validity_window`, `revoked_trust_lock`,
  `trust_lock_conflict`, `stale_authority_generation`,
  `trust_lock_not_yet_valid`, `trust_lock_expired`, `commit_sha_mismatch`,
  `trust_binding_mismatch`, `trust_projection_mismatch`
