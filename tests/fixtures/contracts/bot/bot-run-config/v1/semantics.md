# Bot run config semantics (v1, Draft)

This document defines the cross-repository transport layout, canonical
ordering, digest whitelists and JSON skeletons, single-record and cross-table
invariants, external registration and witness bindings, validation order, and
safe error contract for `bot-run-config` v1 (`schema_version = 1`, **Draft**).

## 1. File layout and canonical encoding

A sealed batch delivery consists of exactly **eight** UTF-8 files:

1. `manifest.json` — one `BatchManifestV1` JSON object.
1. `scenarios.jsonl` — `ScenarioRecordV1` rows.
1. `turns.jsonl` — `TurnRecordV1` rows.
1. `runs.jsonl` — `RunRecordV1` rows.
1. `stages.jsonl` — `StageRecordV1` rows.
1. `work_units.jsonl` — `WorkUnitRecordV1` rows.
1. `attempts.jsonl` — `AttemptRecordV1` rows.
1. `events.jsonl` — `EventRecordV1` rows.

`RunPackSchema` in `schema.json` indexes all 8 record models and 8 nested
sub-models in `$defs` for schema export and validation; it never introduces a
ninth transport file.

### Canonical JSON and JSONL rules

- **Canonical JSON bytes**: UTF-8 without BOM, object keys sorted by Unicode
  code point, compact separators `","` and `":"`, non-ASCII Unicode emitted
  directly (`ensure_ascii=False`), and finite numbers only (`NaN`, `Infinity`,
  and `-Infinity` rejected).
- **Strict decoding**: duplicate object keys, unpaired Unicode surrogates,
  unknown extra fields, implicit coercions, and boolean literals masquerading
  as integers (for example `attempt_no: true`) are rejected.
- **`manifest.json` byte locking**: `manifest.json` is written as one canonical
  JSON object (compact UTF-8, single trailing `\n` in sealed fixtures).
  Out-of-band `registration.json.manifest_sha256` hashes the exact raw UTF-8
  bytes of `manifest.json` as read from disk without re-serialization.
- **Canonical JSONL files**: each non-empty JSONL file contains one canonical
  JSON object per line terminated by `\n` (LF only, no CRLF, no blank lines).
- **Zero-byte empty JSONL**: any JSONL table with `row_count = 0` must be
  exactly `0` bytes (`byte_length = 0`) with SHA-256
  `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.
- **Scalar formats**:
  - Identifiers match `^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$`.
  - Reason codes match `^[A-Za-z0-9._:-]{1,64}$`.
  - Digests match lowercase 64-hex `^[a-f0-9]{64}$`.
  - Commit SHAs match lowercase 40-hex `^[a-f0-9]{40}$`.
  - Timestamps match `YYYY-MM-DDTHH:mm:ss.sssZ` and must denote a real UTC
    calendar date and time.
- **Static pack versus runtime delivery**: static definition fixtures use a
  fixed synthetic 64-hex `contract_manifest_sha256` to avoid a circular hash
  dependency with the static pack's own `MANIFEST.sha256`. Runtime deliveries
  bind `contract_manifest_sha256` to the locked definition pack's
  `MANIFEST.sha256` digest.

## 2. Canonical sort keys and uniqueness

Sealed files must already be sorted in strictly ascending order by their
canonical tuple key. Re-sorting unsealed inputs produces identical sealed
bytes, while out-of-order rows in a sealed file are rejected.

| Table              | Canonical sort key                                      |
| ------------------ | ------------------------------------------------------- |
| `scenarios.jsonl`  | `(cell_id)`                                             |
| `turns.jsonl`      | `(cell_id, turn_seq, turn_id)`                          |
| `runs.jsonl`       | `(cell_id, turn_seq, turn_id, business_attempt_no, ...` |
| `stages.jsonl`     | `(run_key..., stage_order, stage_entry_seq, stage_id)`  |
| `work_units.jsonl` | `(stage_key..., unit_index, work_unit_id)`              |
| `attempts.jsonl`   | `(unit_key..., call_id, attempt_no, dispatch_id)`       |
| `events.jsonl`     | `(cell_id, producer_id, stream_id, seq, event_id)`      |

Expanded prefix keys:

- `runs.jsonl`: `cell_id`, `turn_seq`, `turn_id`, `business_attempt_no`,
  `run_id`.
- `stages.jsonl`: `cell_id`, `turn_seq`, `turn_id`, `business_attempt_no`,
  `run_id`, `stage_order`, `stage_entry_seq`, `stage_id`.
- `work_units.jsonl`: `cell_id`, `turn_seq`, `turn_id`, `business_attempt_no`,
  `run_id`, `stage_order`, `stage_entry_seq`, `stage_id`, `unit_index`,
  `work_unit_id`.
- `attempts.jsonl`: `cell_id`, `turn_seq`, `turn_id`, `business_attempt_no`,
  `run_id`, `stage_order`, `stage_entry_seq`, `stage_id`, `unit_index`,
  `work_unit_id`, `call_id`, `attempt_no`, `dispatch_id`.

### Additional ordered arrays and unique keys

- `manifest.files`: must list all 7 JSONL filenames in the exact order shown in
  Section 1.
- `manifest.stream_watermarks`: strictly ascending unique
  `(cell_id, producer_id, stream_id)`.
- `manifest.changed_cell_ids`: when `batch_revision > 1`, strictly ascending
  unique cell IDs that all belong to the assigned cell set.
- `stages[].tool_permissions`: when non-null, strictly ascending unique
  strings.
- Additional table uniqueness constraints:
  - `turns`: unique `(cell_id, turn_id)` and `(cell_id, turn_seq)`.
  - `runs`: unique `(cell_id, run_id)` and
    `(cell_id, turn_id, business_attempt_no)`.
  - `stages`: unique `(cell_id, run_id, stage_id)`, unique
    `(cell_id, run_id, stage_key, stage_entry_seq)`, and unique entries inside
    `expected_unit_ids`.
  - `work_units`: unique `(cell_id, run_id, work_unit_id)` and unique
    `(cell_id, run_id, stage_id, unit_index)`.
  - `attempts`: unique
    `(cell_id, run_id, stage_id, work_unit_id, call_id, attempt_no)` and
    globally unique `dispatch_id` across the entire batch.
  - `events`: unique `(producer_id, event_id)`, unique `(cell_id, event_id)`,
    and unique `(cell_id, producer_id, stream_id, seq)`.

## 3. Digest boundaries and exact JSON skeletons

All digests are lowercase 64-hex SHA-256 over canonical UTF-8 JSON bytes.

### Auxiliary digests

- `context_digest(items)`: SHA-256 of the ordered JSON array `items`.
- `stage_section_digest(boundary, ordered_input_digests)`: SHA-256 of
  `{"boundary": "<non-empty-str>", "ordered_input_digests": ["<sha256>"]}`,
  preserving list order.
- `prompt_templates_digest(templates)`: SHA-256 of the ordered array of closed
  2-key objects `[{"sha256": "<sha256>", "template_id": "<id>"}]`.
- `assigned_cell_set_digest(cell_ids)`: SHA-256 of the sorted unique JSON array
  of assigned `cell_id` strings.

### `input_digest`

Computed over the closed 4-key visible input view:

```json
{
  "context_digest": "<sha256>",
  "evidence_snapshot": "<sha256-or-null>",
  "materials": ["<sha256>"],
  "question": "<non-empty-string>"
}
```

- `materials` preserves order; reversing `materials` changes `input_digest`.
- Initial input preservation: `turn.input_digest` and `run.input_digest` both
  preserve the initial visible input digest and must never be overwritten by
  subsequent `approval_supplement` events. When `supplement_count = 0`,
  `turn.latest_input_digest` must equal `turn.input_digest`.
- In-run approval supplements increment `supplement_seq` (`1, 2, ...`), record
  `updated_input_digest`, update `turn.supplement_count` and
  `turn.latest_input_digest`, and bind to `subject_kind = "run"`,
  `subject_id = run_id`, `run_id = run_id` so the run's `run_receipt_digest`
  seals every in-run supplement event.

### `prompt_templates` and `evidence_access_digest` rules

- When `stage.prompt_templates` is non-null and non-empty, `stage.prompt_digest`
  must be non-null and equal `prompt_templates_digest(stage.prompt_templates)`.
- When `stage.prompt_templates` is `[]`, `stage.prompt_digest` must be either
  `null` or `prompt_templates_digest([])`.
- A `not_reached` stage must set `stage_output_digest: null` and may leave
  `upstream_section_digest`, `stage_input_digest`, `prompt_templates`, and
  `prompt_digest` as `null`.
- `stage.evidence_access_digest` is included in the stage policy projection of
  `effective_config_digest` so changes to evidence access boundaries or corpus
  authorization windows produce distinct configuration digests.

### `effective_config_digest`

Computed over the closed 5-key top-level JSON object:

```json
{
  "budget_policy": {
    "max_turns": 3,
    "scenario_tool_cap": 8,
    "turn_tool_cap": 4,
    "unit": "actual_outbound_attempt"
  },
  "evidence_mode": "<enum-or-null>",
  "stage_configs": [
    {
      "policy_variants": [
        {
          "cache_policy": "<id-or-null>",
          "dedup_policy": "<id-or-null>",
          "evidence_access_digest": "<sha256-or-null>",
          "external_rerank_policy": "<enum-or-null>",
          "internal_rerank_policy": "<enum-or-null>",
          "network_access": "<enum>",
          "network_allowlist_digest": "<sha256-or-null>",
          "non_target_service_config_digest": "<sha256-or-null>",
          "prompt_digest": "<sha256-or-null>",
          "retrieval_policy": "<id-or-null>",
          "retry_policy": {
            "backoff": "<id>",
            "max_attempts": 2
          },
          "tool_permissions": ["<sorted-unique-id>"]
        }
      ],
      "reachability": ["<sorted-unique-tag>"],
      "role_variants": [
        {
          "role_key": "<id>",
          "variants": [
            {
              "bound_model": "<id-or-null>",
              "call_category": "<enum>",
              "data_snapshot_version": "<id-or-null>",
              "deployment_verified_version": "<id-or-null>",
              "external_rerank": {
                "applicable": false,
                "degraded_reason": null,
                "effective": null,
                "policy": null,
                "raw_status": null
              },
              "generation_params": {
                "frequency_penalty": null,
                "max_tokens": 512,
                "missing_evidence_reasons": ["<sorted-unique-reason>"],
                "n": 1,
                "presence_penalty": null,
                "reasoning_effort": null,
                "response_format_type": "text",
                "temperature": 0.0,
                "top_p": 1.0
              },
              "internal_rerank": {
                "applicable": false,
                "degraded_reason": null,
                "effective": null,
                "policy": null,
                "raw_status": null
              },
              "policy_deviation_codes": ["<sorted-unique-reason>"],
              "retrieval_mode": "<enum>",
              "retrieval_scope_digest": "<sha256-or-null>",
              "service_version": "<id-or-null>"
            }
          ]
        }
      ],
      "stage_key": "<id>",
      "stage_order": 0
    }
  ],
  "workflow_profile": "<id-or-null>",
  "workflow_version": "<id-or-null>"
}
```

Exact construction rules for `stage_configs`:

- Group all stage entries of the run by `(stage_order, stage_key)` and sort
  groups ascending by `(stage_order, stage_key)`. Every entry with the same
  `stage_key` within a run must share the same `stage_order`.
- `reachability`: sorted unique tags mapped from `stage_status`:
  - `not_reached` -> `"not_reached"`
  - `skipped` -> `"skipped"`
  - `unknown` -> `"unknown"`
  - `in_progress`, `paused`, `succeeded`, `failed`, `cancelled`, `timed_out` ->
    `"reached"`
- `policy_variants`: for each stage in the group, project the exact 12 keys
  shown above (`retry_policy` and `tool_permissions` remain `null` when null on
  the stage; non-null `tool_permissions` is sorted unique), then deduplicate
  and sort variants ascending by canonical UTF-8 JSON bytes.
- `role_variants`: sorted ascending by `role_key` over the union of attempt
  `role_key` values and `cache_hit` / `dedup_hit` event `role_key` values
  resolved to that stage group. Each entry has exact shape
  `{"role_key": "<id>", "variants": [...]}`:
  - Variants are deduplicated and sorted ascending by canonical UTF-8 JSON
    bytes **only within the same `role_key`**. Swapping models or settings
    between fixed roles (such as `critic` and `reviser`) changes
    `effective_config_digest`.
  - When a `role_key` has attempts in the group, each attempt projects the
    exact 11 keys shown above (`generation_params` is either `null` or the
    exact 9-key object excluding `seed` with sorted unique
    `missing_evidence_reasons`; `policy_deviation_codes` is sorted unique;
    `internal_rerank` and `external_rerank` project their exact 5 keys).
  - Stage-group resolution for `cache_hit` / `dedup_hit` events:
    - `subject_kind == "stage"`: resolve `event.subject_id` directly as
      `stage_id` -> `(stage_order, stage_key)`.
    - `subject_kind == "work_unit"`: resolve `event.subject_id` through
      `work_units.stage_id` -> `(stage_order, stage_key)`.
    - Any other `subject_kind` for `cache_hit` / `dedup_hit` is rejected with
      `parent_mismatch` at `events[i].subject_kind`.
  - When a `role_key` has no attempts in the stage group and appears only via
    `cache_hit` / `dedup_hit` events, `variants` is the exact sentinel array
    `[{"execution_source": "hit_only"}]`.

Volatile instance fields — including `requested_config`, cell/turn/run/unit/
call/dispatch IDs, `input_digest`, seeds, timestamps, outcomes, usage,
`cache_identity`, `dedup_identity`, and `requested_model` / `reported_model` —
are excluded from `effective_config_digest`. Two runs sharing the same
`requested_config` alias with different realized settings yield distinct
`effective_config_digest` values; two runs with identical realized settings on
different questions, seeds, timestamps, or isolated cache/dedup identities
yield equal `effective_config_digest` and distinct `run_receipt_digest`.

### `run_receipt_digest`

Computed over the closed 5-key JSON object:

```json
{
  "attempts": ["<AttemptRecordV1 owned by (cell_id, run_id), sorted>"],
  "events": ["<EventRecordV1 owned by (cell_id, run_id), sorted>"],
  "run": {"<all RunRecordV1 fields except run_receipt_digest>": "..."},
  "stages": ["<StageRecordV1 owned by (cell_id, run_id), sorted>"],
  "work_units": ["<WorkUnitRecordV1 owned by (cell_id, run_id), sorted>"]
}
```

- `run` includes `effective_config_digest` and omits only `run_receipt_digest`.
- `stages`, `work_units`, `attempts`, and `events` are sorted by their Section
  2 canonical sort keys.
- Only run-scoped events (`event.run_id == run.run_id`, i.e., `run_id`
  non-null) belong to `run_receipt_digest`. Scenario-scoped and turn-scoped
  events (`run_id: null`) are sealed via `events.jsonl` in `manifest.json`.

## 4. Single-record invariants

Every model enforces `extra = "forbid"`, strict types, finite floats, and these
single-record invariants:

- **`FileEntryV1`**: `(row_count == 0) == (byte_length == 0)`.
- **`BatchManifestV1`**:
  - `batch_revision == 1` requires `prior_manifest_sha256 == null`,
    `revision_reason == null`, `revision_evidence_refs == []`, and
    `changed_cell_ids == []`.
  - `batch_revision > 1` requires all four fields non-null / non-empty.
  - `files` must contain all 7 exact JSONL filenames (no extras or duplicates),
    and `files["scenarios.jsonl"].row_count == assigned_cell_count`.
- **`RerankStateV1`**:
  - `applicable == false` requires `policy`, `raw_status`, `effective`, and
    `degraded_reason` all `null`.
  - `applicable == true` requires `policy`, `raw_status`, and `effective`
    non-null: `applied` -> `enabled`, `explicit_off` -> `disabled`, `unknown`
    -> `unknown`, `skipped_empty` cannot report `effective == "enabled"`, and
    `degraded_off` / `unmet_unavailable` require non-null `degraded_reason` and
    cannot report `effective == "enabled"`.
- **`ScenarioRecordV1`**:
  - `(progress_state == "terminal") == (terminal_status is not None)`.
  - `progress_state == "not_run"` requires `stop_or_unrun_reason != null`,
    `budget_violation == false`, `usage.tool_attempts_charged == 0`,
    `usage.tool_attempts_pending == 0`, and `usage.model_calls == 0`.
- **`TurnRecordV1`**:
  - `(turn_seq == 1) == (prior_turn_id is None)`.
  - `supplement_count == 0` requires `latest_input_digest == input_digest`.
  - `entry_mode == "expert_auto"` requires `candidate_set_digest != null` and
    `candidate_count != null`.
  - `dispatched == false` requires `no_run_reason != null` and
    `delivered_run_id == null` (while `delivered_output_revision` and
    `delivered_output_digest` remain allowed for direct advice/clarify replies
    such as `c8_intent_ref = "INTENT_ADVICE"`).
- **`RunRecordV1`**:
  - `origin == "standalone"` requires `submission_id == null`.
  - `randomness_protocol == "natural_random"` requires `seed_requested == null`.
  - `progress_state != "terminal"` requires `run_status == "unknown"`.
  - `run_role == "retry"` requires `prior_run_id != null` and
    `business_attempt_no >= 2`.
- **`StageRecordV1`**:
  - `stage_status == "not_reached"` requires `stage_output_digest == null`.
  - `tool_permissions`, when non-null, must be sorted and unique.
- **`WorkUnitRecordV1`**:
  - `selected_output_status == "draft_substituted"` requires both
    `substitution_source_unit_id != null` and `substitution_reason != null`.
  - All other `selected_output_status` values require both fields `null`.
- **`AttemptRecordV1`**:
  - `call_category in {"model", "relay_gateway"}` requires
    `counts_against_tool_budget == false`.
  - Any attempt with `counts_against_tool_budget == false` requires
    `usage.tool_attempts_charged == 0` and `usage.tool_attempts_pending == 0`.
  - `dispatch_confirmation in {"reserved_unconfirmed", "send_unknown"}`
    requires `outcome in {"unconfirmed", "unknown"}`.
  - `dispatch_confirmation == "proved_unsent"` requires
    `outcome != "succeeded"`, `usage.tool_attempts_charged == 0`, and
    `usage.tool_attempts_pending == 0`.
  - `seed_sent == null` forbids `seed_verification in {"verified", "echo_only"}`.
- **`EventRecordV1`**:
  - `subject_kind == "scenario"` requires `subject_id == cell_id` and
    `run_id == null`.
  - `subject_kind == "turn"` requires `run_id == null`.
  - `subject_kind in {"run", "stage", "work_unit", "attempt"}` requires
    `run_id != null`.
  - `subject_kind == "run"` requires `subject_id == run_id`.
  - `event_type in {"budget_reserved", "dispatch_confirmed", "budget_settled", "budget_released"}`
    requires `dispatch_id != null`.
  - `event_type == "approval_supplement"` requires `supplement_seq != null` and
    `updated_input_digest != null`.
  - `event_type in {"cache_hit", "dedup_hit"}` requires
    `cache_source_scope != null` and `role_key != null`.

## 5. Cross-table parent-chain, DAG, and stream invariants

- Every row across all 7 tables must share `manifest.experiment_id`.
- `scenarios.jsonl` cell IDs must exactly equal the assigned cell set;
  `manifest.assigned_cell_count` and `manifest.assigned_cell_set_digest` must
  match that set.
- Parent chain, redundant parent fields, and contiguous 1-based sequences:
  - `turns`: `cell_id` exists in `scenarios` and is not `not_run`; `entry_mode`
    matches `scenario.entry_mode`; `turn_budget_cap` matches
    `scenario.budget_policy.turn_tool_cap`; `turn_seq` is contiguous `1..N` per
    cell with `prior_turn_id` pointing to `turn_seq - 1`.
  - `runs`: `(cell_id, turn_id)` exists and has `dispatched == true`;
    `turn_seq` matches `turn.turn_seq`; `budget_policy` matches
    `scenario.budget_policy`; `business_attempt_no` is contiguous `1..N` per
    turn; `prior_run_id` exists in the same turn with strictly smaller
    `business_attempt_no`; non-null `turn.delivered_run_id` exists in that turn.
  - `stages`: `(cell_id, run_id)` exists; redundant parent fields `turn_id`,
    `turn_seq`, and `business_attempt_no` match parent run; `stage_order` is
    consistent per `(cell_id, run_id, stage_key)`; `stage_entry_seq` is
    contiguous `1..N` per `(cell_id, run_id, stage_key)`.
  - `work_units`: `(cell_id, run_id, stage_id)` exists; redundant parent fields
    `turn_id`, `turn_seq`, `business_attempt_no`, `stage_order`, and
    `stage_entry_seq` match parent stage; `work_unit_id` appears in
    `stage.expected_unit_ids`; a `not_reached` stage allows only
    `unit_status == "not_started"`.
  - `attempts`: `(cell_id, run_id, work_unit_id)` exists; redundant parent
    fields `turn_id`, `turn_seq`, `business_attempt_no`, `stage_id`,
    `stage_order`, `stage_entry_seq`, and `unit_index` match parent work unit;
    parent stage is not `not_reached`; all attempts sharing
    `(cell_id, run_id, call_id)` agree on
    `(stage_id, work_unit_id, parent_call_id)` and have contiguous `attempt_no`
    `1..N`.
- Cross-table event subject and dispatch bindings:
  - `subject_kind == "turn"` requires `(cell_id, subject_id)` in `turns`.
  - `subject_kind == "run"` requires `(cell_id, run_id)` in `runs`.
  - `subject_kind == "stage"` requires `(cell_id, run_id, subject_id)` in
    `stages`.
  - `subject_kind == "work_unit"` requires `(cell_id, run_id, subject_id)` in
    `work_units`.
  - `subject_kind == "attempt"` binds `event.subject_id` to
    `attempt.dispatch_id` (**not** `call_id`): the attempt must exist with
    matching `cell_id` and `run_id`; if `event.dispatch_id` is non-null it must
    equal `event.subject_id`; if `event.role_key` is non-null it must equal
    `attempt.role_key`.
  - `event_type in {"cache_hit", "dedup_hit"}` must have
    `subject_kind in {"stage", "work_unit"}` (else `parent_mismatch` at
    `events[i].subject_kind`).
  - Any non-null `event.dispatch_id` on **any** `subject_kind` must exist in
    `attempts`, match `event.cell_id`, and match `attempt.run_id` whenever
    `event.run_id` is non-null.
- Acyclic graphs:
  - `work_units.substitution_source_unit_id` references an existing unit in the
    same run and must be acyclic (`substitution_cycle`).
  - `attempts.parent_call_id` references an existing `call_id` in the same run
    and must be acyclic (`call_cycle`).
  - `events.causal_refs` contains unique IDs of events in the same `cell_id`,
    must be acyclic including no self-reference (`causal_cycle`), and any
    reference to an event in the same `(producer_id, stream_id)` must satisfy
    `ref.seq < event.seq` (`causal_order_violation`).
- Streams and watermarks:
  - Every `(producer_id, stream_id)` belongs to at most one `cell_id`
    (`cross_cell_stream`).
  - Every event's `(cell_id, producer_id, stream_id)` must appear in
    `manifest.stream_watermarks` (`unregistered_stream`).
  - A registered stream with `last_seq = 0` must have zero events in
    `events.jsonl`; a stream with `last_seq > 0` must have contiguous events
    `1..last_seq` with no gaps or missing tail (`stream_seq_gap`).

## 6. External registration and independent witness binding

Self-consistent batch hashes alone cannot prove delivery authenticity or detect
an omitted entire stream. Consumers therefore bind two out-of-band records:

### External delivery registration (`registration.json`)

Closed 6-key JSON object:

```json
{
  "batch_id": "<id>",
  "batch_revision": 1,
  "experiment_id": "<id>",
  "manifest_sha256": "<sha256-of-raw-manifest.json-bytes>",
  "observation_id": "<id>",
  "schema_version": 1
}
```

`manifest_sha256` must equal the SHA-256 of the raw `manifest.json` bytes read
from disk, and `experiment_id`, `batch_id`, `observation_id`, and
`batch_revision` must match the decoded manifest.

### Independent dispatch witness (`witness.json`)

Closed 6-key JSON object issued directly by the independent egress witness
(containing only observed witness facts, never expected audit verdicts):

```json
{
  "batch_id": "<id>",
  "experiment_id": "<id>",
  "observed_dispatches": ["<dispatch_id>"],
  "schema_version": 1,
  "stream_directory": [
    {
      "cell_id": "<id>",
      "last_seq": 0,
      "producer_id": "<id>",
      "stream_id": "<id>"
    }
  ],
  "witness_ref": "<id>"
}
```

- `manifest.witness_ref` matches `witness.witness_ref`, and
  `manifest.witness_manifest_sha256` must equal the lowercase 64-hex SHA-256 of
  the exact raw UTF-8 bytes of `witness.json`.
- Re-signing a batch pack after deleting a failed stream is caught when
  comparing `manifest.stream_watermarks` and `attempts.jsonl` against
  `witness.stream_directory` and `witness.observed_dispatches`.

## 7. Validation order

Validation runs strictly in this fixed sequence and stops on the first error:

1. **Raw framing and strict JSON**: UTF-8 without BOM, LF JSONL framing,
   strict JSON decoding (`parse_record` / `parse_jsonl_records`).
1. **Record schema**: Pydantic strict models and single-record invariants.
1. **Experiment ownership**: every table row matches `manifest.experiment_id`.
1. **Assigned cell IDs**: strict ID format and uniqueness of `assigned`.
1. **Canonical ordering and unique keys**: strictly ascending sort order for
   all 7 tables plus secondary table uniqueness keys.
1. **Assigned set and revision metadata**: scenario coverage,
   `assigned_cell_count`, `assigned_cell_set_digest`, and `changed_cell_ids`.
1. **Parent chain and non-event DAGs**: `turns` -> `runs` -> `stages` ->
   `work_units` (substitution DAG) -> `attempts` (call DAG).
1. **Streams, watermarks, and causal DAG**: watermark ordering, single-cell
   ownership, event subject/dispatch bindings, contiguous `1..last_seq` stream
   sequences, and event causal DAG + same-stream ordering.
1. **Run digests**: `effective_config_digest` then `run_receipt_digest` for
   each run.
1. **Manifest file integrity and canonical bytes**: fixed `manifest.files`
   order, `row_count`, `byte_length`, raw-byte `sha256`, and byte-for-byte
   equality against canonical JSONL bytes.

## 8. Safe `(code, path)` error table

All contract errors expose only a stable `code` and a safe `path`
(`RunConfigContractError(code, path)` with `__cause__` suppressed). Untrusted
input values, prompts, and secrets are never echoed.

### Path formatting rules

- Manifest fields format as `manifest.<field>` (or `manifest` for model-level
  invariants); nested list indices format as `manifest.files[i].<field>` or
  `manifest.stream_watermarks[i].<field>`.
- Table row fields format as `<kind>[i].<field>` (or `<kind>[i]` for whole-row
  framing or model-level invariants, and `<kind>` for file-level framing errors
  such as missing trailing `\n`).
- Field path tokens matching `^[a-z][a-z0-9_]{0,63}$` are emitted verbatim; any
  other object key is redacted to `<key>`.
- `stream_seq_gap` emits `events[i].seq` when a sequence step is skipped or out
  of step (for example `1 -> 3`), and emits
  `manifest.stream_watermarks[i].last_seq` when `last_seq == 0` has non-empty
  events or when the stream ends short of `last_seq` (missing tail).

| Code                      | Stage                 | Typical safe path         |
| ------------------------- | --------------------- | ------------------------- |
| `invalid_format`          | Framing / Schema      | `attempts[0].attempt_no`  |
| `unsorted_records`        | Ordering / Manifest   | `scenarios[1]`            |
| `duplicate_key`           | Ordering / Uniqueness | `attempts[1].dispatch_id` |
| `assigned_cell_mismatch`  | Assigned set          | `scenarios`               |
| `orphan_record`           | Parent / Ref lookup   | `work_units[0].stage_id`  |
| `parent_mismatch`         | Parent consistency    | `turns[0].entry_mode`     |
| `sequence_gap`            | 1-based sequence      | `turns[1].turn_seq`       |
| `substitution_cycle`      | Work-unit DAG         | `work_units[0].subst...`  |
| `call_cycle`              | Attempt call DAG      | `attempts[0].parent_...`  |
| `cross_cell_stream`       | Stream ownership      | `events[0].stream_id`     |
| `unregistered_stream`     | Stream registration   | `events[0].stream_id`     |
| `stream_seq_gap`          | Stream watermark seq  | `events[1].seq`           |
| `causal_cycle`            | Event causal DAG      | `events[1].causal_refs`   |
| `causal_order_violation`  | Same-stream causality | `events[0].causal_refs`   |
| `digest_mismatch`         | Digests / SHA-256     | `runs[0].effective_...`   |
| `file_integrity_mismatch` | File count / size     | `manifest.files[0]...`    |
| `non_canonical_bytes`     | Canonical raw bytes   | `manifest.files[0]`       |

Full path patterns for truncated examples above:

- `work_units[i].substitution_source_unit_id` (`substitution_cycle`)
- `attempts[i].parent_call_id` (`call_cycle`)
- `runs[i].effective_config_digest`, `runs[i].run_receipt_digest`,
  `stages[i].prompt_digest`, `manifest.assigned_cell_set_digest`,
  `manifest.files[i].sha256` (`digest_mismatch`)
- `manifest.files[i].row_count`, `manifest.files[i].byte_length`, `raw_files`
  (`file_integrity_mismatch`)
