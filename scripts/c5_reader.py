"""Independent C5 bot-run-config v1 pack verifier, batch reader, & receipts.

Implements semantics.md sections 1-8 using only the Python standard library,
``scripts.audit_common``, and ``scripts.c5_digests`` (passes ``python -S``).
All disk reads use single-pass bounded ``dir_fd`` + ``O_NOFOLLOW`` descriptors
so validation and parsing consume only the single verified in-memory buffer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
import errno
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from types import MappingProxyType
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import c5_digests

SCHEMA_VERSION = 1
CONTRACT_NAME = "bot-run-config"
EXECUTOR_REPO = "bot"
EMPTY_SHA256 = (
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)

PACK_JSONL_FILES: tuple[str, ...] = (
    "scenarios.jsonl",
    "turns.jsonl",
    "runs.jsonl",
    "stages.jsonl",
    "work_units.jsonl",
    "attempts.jsonl",
    "events.jsonl",
)
PACK_ALL_FILES: frozenset[str] = frozenset(
    {"manifest.json", *PACK_JSONL_FILES}
)
_TABLE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("scenarios", "scenarios.jsonl", "ScenarioRecordV1"),
    ("turns", "turns.jsonl", "TurnRecordV1"),
    ("runs", "runs.jsonl", "RunRecordV1"),
    ("stages", "stages.jsonl", "StageRecordV1"),
    ("work_units", "work_units.jsonl", "WorkUnitRecordV1"),
    ("attempts", "attempts.jsonl", "AttemptRecordV1"),
    ("events", "events.jsonl", "EventRecordV1"),
)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$", re.ASCII)
_REASON_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$", re.ASCII)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$", re.ASCII)
_COMMIT_RE = re.compile(r"^[a-f0-9]{40}$", re.ASCII)
_TS_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$",
    re.ASCII,
)
_SAFE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$", re.ASCII)
_VENDOR_REL_PATH_RE = re.compile(
    r"^docs/contracts/[a-z0-9-]+/v[1-9][0-9]*$", re.ASCII
)
_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$", re.ASCII)

_DIR_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_FILE_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NONBLOCK", 0)
)

Row = Mapping[str, Any]
Rows = tuple[Row, ...]


class ReaderError(ValueError):
    """Contract or security violation exposing only a safe code and path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


@dataclass(frozen=True)
class Pack:
    """Validated, deeply immutable C5 batch pack."""

    manifest: Row
    scenarios: Rows
    turns: Rows
    runs: Rows
    stages: Rows
    work_units: Rows
    attempts: Rows
    events: Rows
    raw_manifest_sha256: str = ""


def _safe_key(key: Any) -> str:
    if isinstance(key, str) and _SAFE_KEY_RE.fullmatch(key):
        return key
    return "<key>"


def _join(parent: str, field: str) -> str:
    return field if not parent else f"{parent}.{field}"


def _freeze(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    raise ReaderError("invalid_format", "$") from None


# ---------------------------------------------------------------------------
# Declarative schema specification for all 16 models in schema.json
# Field spec format: (kind, nullable, constraint)
# ---------------------------------------------------------------------------

_ENUM_STRATUM = frozenset({"baseline", "candidate", "independent", "none"})
_ENUM_EXEC_MODE = frozenset({"product_baseline", "controlled_experiment"})
_ENUM_ENTRY_MODE = frozenset({"direct_agent", "expert_auto"})
_ENUM_SCENARIO_PROG = frozenset(
    {"not_run", "in_progress", "paused", "awaiting_reconciliation", "terminal"}
)
_ENUM_RUN_PROG = frozenset(
    {"in_progress", "paused", "awaiting_reconciliation", "terminal"}
)
_ENUM_STATUS = frozenset(
    {"succeeded", "failed", "cancelled", "timed_out", "unknown"}
)
_ENUM_RUN_ROLE = frozenset(
    {"primary", "retry", "stage_replay", "downstream_replay", "derived_eval"}
)
_ENUM_ORIGIN = frozenset({"standalone", "web"})
_ENUM_EVIDENCE_MODE = frozenset(
    {"none", "fixed_evidence", "matched_retrieval_autonomous"}
)
_ENUM_RANDOMNESS = frozenset({"seed_controlled", "natural_random"})
_ENUM_OBS_MODE = frozenset({"observed", "synthetic", "unknown"})
_ENUM_UPSTREAM = frozenset(
    {
        "live_parent",
        "frozen_baseline",
        "frozen_candidate",
        "frozen_independent",
        "initial_turn",
    }
)
_ENUM_NET_ACCESS = frozenset({"none", "allowlisted", "open", "unknown"})
_ENUM_RERANK_POLICY = frozenset({"on", "off", "auto", "unknown"})
_ENUM_RERANK_RAW = frozenset(
    {
        "applied",
        "explicit_off",
        "degraded_off",
        "unmet_unavailable",
        "skipped_empty",
        "unknown",
    }
)
_ENUM_RERANK_EFF = frozenset({"enabled", "disabled", "unknown"})
_ENUM_STAGE_STATUS = frozenset(
    {
        "not_reached",
        "skipped",
        "in_progress",
        "paused",
        "succeeded",
        "failed",
        "cancelled",
        "timed_out",
        "unknown",
    }
)
_ENUM_AGG_STATUS = frozenset(
    {"not_applicable", "complete", "partial", "substituted", "failed",
     "unknown"}
)
_ENUM_UNIT_STATUS = frozenset(
    {
        "not_started",
        "in_progress",
        "paused",
        "succeeded",
        "failed",
        "cancelled",
        "timed_out",
        "unknown",
    }
)
_ENUM_OUT_STATUS = frozenset(
    {"unit_output", "draft_substituted", "none", "conflict", "unknown"}
)
_ENUM_CALL_CAT = frozenset(
    {
        "model",
        "retrieval",
        "external_rerank",
        "nl2sql",
        "database",
        "tool",
        "relay_gateway",
    }
)
_ENUM_DISPATCH_CONF = frozenset(
    {"reserved_unconfirmed", "confirmed_sent", "proved_unsent", "send_unknown"}
)
_ENUM_SEED_VER = frozenset(
    {"not_applicable", "verified", "echo_only", "unverified", "unsupported"}
)
_ENUM_RETR_MODE = frozenset(
    {"none", "fixed", "lexical", "semantic", "hybrid", "unknown"}
)
_ENUM_OUTCOME = frozenset(
    {"succeeded", "failed", "cancelled", "timed_out", "unknown", "unconfirmed"}
)
_ENUM_RESP_FMT = frozenset({"text", "json_object", "json_schema"})
_ENUM_SUBJ_KIND = frozenset(
    {"scenario", "turn", "run", "stage", "work_unit", "attempt"}
)
_ENUM_EVENT_TYPE = frozenset(
    {
        "cache_hit",
        "dedup_hit",
        "budget_reserved",
        "dispatch_confirmed",
        "budget_settled",
        "budget_released",
        "rerank_degraded",
        "approval_supplement",
        "paused",
        "resumed",
        "handover",
        "stopped",
        "drift_detected",
        "correction_note",
    }
)
_ENUM_CACHE_SCOPE = frozenset(
    {"same_cell", "cross_arm", "cross_replicate", "external_run", "unknown"}
)
_ENUM_FILE_PATHS = frozenset(PACK_JSONL_FILES)

_FieldSpec = tuple[str, bool, Any]

_MODELS: dict[str, dict[str, _FieldSpec]] = {
    "BudgetPolicyV1": {
        "turn_tool_cap": ("int", False, 0),
        "scenario_tool_cap": ("int", False, 0),
        "max_turns": ("int", False, 1),
        "unit": ("const", False, "actual_outbound_attempt"),
    },
    "ResourceUsageV1": {
        "tool_attempts_charged": ("int", False, 0),
        "tool_attempts_pending": ("int", False, 0),
        "model_calls": ("int", False, 0),
        "prompt_tokens": ("int", True, 0),
        "completion_tokens": ("int", True, 0),
        "cost_usd": ("number", True, 0.0),
        "duration_ms": ("int", True, 0),
        "has_unknown_usage": ("bool", False, None),
    },
    "RetryPolicyV1": {
        "max_attempts": ("int", False, 1),
        "backoff": ("id", False, None),
    },
    "PromptTemplateRefV1": {
        "template_id": ("id", False, None),
        "sha256": ("sha256", False, None),
    },
    "RerankStateV1": {
        "applicable": ("bool", False, None),
        "policy": ("enum", True, _ENUM_RERANK_POLICY),
        "raw_status": ("enum", True, _ENUM_RERANK_RAW),
        "effective": ("enum", True, _ENUM_RERANK_EFF),
        "degraded_reason": ("reason", True, None),
    },
    "GenerationParamsV1": {
        "temperature": ("number", True, None),
        "top_p": ("number", True, None),
        "frequency_penalty": ("number", True, None),
        "presence_penalty": ("number", True, None),
        "n": ("int", True, 1),
        "max_tokens": ("int", True, 1),
        "reasoning_effort": ("reason", True, None),
        "response_format_type": ("enum", True, _ENUM_RESP_FMT),
        "missing_evidence_reasons": ("list_reason", False, None),
    },
    "FileEntryV1": {
        "path": ("enum", False, _ENUM_FILE_PATHS),
        "row_count": ("int", False, 0),
        "byte_length": ("int", False, 0),
        "sha256": ("sha256", False, None),
    },
    "StreamWatermarkV1": {
        "cell_id": ("id", False, None),
        "producer_id": ("id", False, None),
        "stream_id": ("id", False, None),
        "last_seq": ("int", False, 0),
    },
    "BatchManifestV1": {
        "schema_version": ("const", False, SCHEMA_VERSION),
        "contract_name": ("const", False, CONTRACT_NAME),
        "contract_manifest_sha256": ("sha256", False, None),
        "producer_commit": ("commit", False, None),
        "experiment_id": ("id", False, None),
        "executor_repo": ("const", False, EXECUTOR_REPO),
        "plan_digest": ("sha256", False, None),
        "projection_digest": ("sha256", False, None),
        "observation_id": ("id", False, None),
        "batch_id": ("id", False, None),
        "batch_revision": ("int", False, 1),
        "prior_manifest_sha256": ("sha256", True, None),
        "prior_observation_manifest_sha256": ("sha256", True, None),
        "revision_reason": ("reason", True, None),
        "revision_evidence_refs": ("list_id", False, None),
        "changed_cell_ids": ("list_id", False, None),
        "cutoff_ts": ("ts", False, None),
        "exported_ts": ("ts", False, None),
        "witness_ref": ("id", False, None),
        "witness_manifest_sha256": ("sha256", False, None),
        "stream_watermarks": ("list_model", False, "StreamWatermarkV1"),
        "assigned_cell_set_digest": ("sha256", False, None),
        "assigned_cell_count": ("int", False, 0),
        "files": ("list_model", False, "FileEntryV1"),
    },
    "ScenarioRecordV1": {
        "schema_version": ("const", False, SCHEMA_VERSION),
        "experiment_id": ("id", False, None),
        "cell_id": ("id", False, None),
        "scenario_id": ("id", False, None),
        "question_id": ("id", False, None),
        "replicate_id": ("id", False, None),
        "arm_id": ("id", False, None),
        "input_source_stratum": ("enum", False, _ENUM_STRATUM),
        "execution_mode": ("enum", False, _ENUM_EXEC_MODE),
        "entry_mode": ("enum", False, _ENUM_ENTRY_MODE),
        "initial_goal_id": ("id", False, None),
        "initial_goal_digest": ("sha256", False, None),
        "script_digest": ("sha256", True, None),
        "budget_policy": ("model", False, "BudgetPolicyV1"),
        "progress_state": ("enum", False, _ENUM_SCENARIO_PROG),
        "terminal_status": ("enum", True, _ENUM_STATUS),
        "stop_or_unrun_reason": ("reason", True, None),
        "usage": ("model", False, "ResourceUsageV1"),
        "budget_violation": ("bool", False, None),
        "shared_evidence_refs": ("list_id", False, None),
    },
    "TurnRecordV1": {
        "schema_version": ("const", False, SCHEMA_VERSION),
        "experiment_id": ("id", False, None),
        "cell_id": ("id", False, None),
        "turn_id": ("id", False, None),
        "turn_seq": ("int", False, 1),
        "prior_turn_id": ("id", True, None),
        "goal_id": ("id", False, None),
        "prior_goal_id": ("id", True, None),
        "script_node_id": ("id", True, None),
        "history_digest": ("sha256", False, None),
        "input_digest": ("sha256", False, None),
        "supplement_count": ("int", False, 0),
        "latest_input_digest": ("sha256", False, None),
        "entry_mode": ("enum", False, _ENUM_ENTRY_MODE),
        "candidate_set_digest": ("sha256", True, None),
        "candidate_count": ("int", True, 0),
        "c8_intent_ref": ("reason", True, None),
        "selected_agent": ("id", True, None),
        "params_valid": ("bool", True, None),
        "dispatched": ("bool", False, None),
        "no_run_reason": ("reason", True, None),
        "turn_budget_cap": ("int", False, 0),
        "turn_usage": ("model", False, "ResourceUsageV1"),
        "delivered_run_id": ("id", True, None),
        "delivered_output_revision": ("int", True, 1),
        "delivered_output_digest": ("sha256", True, None),
    },
    "RunRecordV1": {
        "schema_version": ("const", False, SCHEMA_VERSION),
        "experiment_id": ("id", False, None),
        "cell_id": ("id", False, None),
        "turn_id": ("id", False, None),
        "turn_seq": ("int", False, 1),
        "run_id": ("id", False, None),
        "run_role": ("enum", False, _ENUM_RUN_ROLE),
        "business_attempt_no": ("int", False, 1),
        "prior_run_id": ("id", True, None),
        "bot_run_id": ("id", True, None),
        "origin": ("enum", False, _ENUM_ORIGIN),
        "submission_id": ("id", True, None),
        "requested_config": ("id", False, None),
        "workflow_profile": ("id", True, None),
        "workflow_version": ("id", True, None),
        "evidence_mode": ("enum", True, _ENUM_EVIDENCE_MODE),
        "budget_policy": ("model", False, "BudgetPolicyV1"),
        "randomness_protocol": ("enum", False, _ENUM_RANDOMNESS),
        "seed_requested": ("int", True, None),
        "observation_mode": ("enum", False, _ENUM_OBS_MODE),
        "progress_state": ("enum", False, _ENUM_RUN_PROG),
        "run_status": ("enum", False, _ENUM_STATUS),
        "output_ref": ("id", True, None),
        "output_revision": ("int", True, 1),
        "output_digest": ("sha256", True, None),
        "usage": ("model", False, "ResourceUsageV1"),
        "missing_evidence_reasons": ("list_reason", False, None),
        "non_attributable_reasons": ("list_reason", False, None),
        "input_digest": ("sha256", False, None),
        "effective_config_digest": ("sha256", False, None),
        "run_receipt_digest": ("sha256", False, None),
    },
    "StageRecordV1": {
        "schema_version": ("const", False, SCHEMA_VERSION),
        "experiment_id": ("id", False, None),
        "cell_id": ("id", False, None),
        "turn_id": ("id", False, None),
        "turn_seq": ("int", False, 1),
        "run_id": ("id", False, None),
        "business_attempt_no": ("int", False, 1),
        "stage_id": ("id", False, None),
        "stage_order": ("int", False, 0),
        "stage_entry_seq": ("int", False, 1),
        "stage_key": ("id", False, None),
        "upstream_input_source": ("enum", False, _ENUM_UPSTREAM),
        "upstream_section_digest": ("sha256", True, None),
        "stage_input_digest": ("sha256", True, None),
        "stage_output_digest": ("sha256", True, None),
        "evidence_digest": ("sha256", True, None),
        "evidence_access_digest": ("sha256", True, None),
        "prompt_templates": ("list_model", True, "PromptTemplateRefV1"),
        "prompt_digest": ("sha256", True, None),
        "tool_permissions": ("list_id", True, None),
        "network_access": ("enum", False, _ENUM_NET_ACCESS),
        "network_allowlist_digest": ("sha256", True, None),
        "retry_policy": ("model", True, "RetryPolicyV1"),
        "cache_policy": ("id", True, None),
        "dedup_policy": ("id", True, None),
        "cache_identity": ("id", True, None),
        "dedup_identity": ("id", True, None),
        "retrieval_policy": ("id", True, None),
        "internal_rerank_policy": ("enum", True, _ENUM_RERANK_POLICY),
        "external_rerank_policy": ("enum", True, _ENUM_RERANK_POLICY),
        "non_target_service_config_digest": ("sha256", True, None),
        "expected_unit_ids": ("list_id", False, None),
        "expected_units_ref": ("sha256", True, None),
        "stage_status": ("enum", False, _ENUM_STAGE_STATUS),
        "aggregation_status": ("enum", False, _ENUM_AGG_STATUS),
        "missing_evidence_reasons": ("list_reason", False, None),
    },
    "WorkUnitRecordV1": {
        "schema_version": ("const", False, SCHEMA_VERSION),
        "experiment_id": ("id", False, None),
        "cell_id": ("id", False, None),
        "turn_id": ("id", False, None),
        "turn_seq": ("int", False, 1),
        "run_id": ("id", False, None),
        "business_attempt_no": ("int", False, 1),
        "stage_id": ("id", False, None),
        "stage_order": ("int", False, 0),
        "stage_entry_seq": ("int", False, 1),
        "work_unit_id": ("id", False, None),
        "unit_index": ("int", False, 0),
        "unit_status": ("enum", False, _ENUM_UNIT_STATUS),
        "selected_output_status": ("enum", False, _ENUM_OUT_STATUS),
        "substitution_source_unit_id": ("id", True, None),
        "substitution_reason": ("reason", True, None),
        "material_digest": ("sha256", True, None),
        "material_ref": ("id", True, None),
        "checkpoint_ref": ("id", True, None),
        "missing_evidence_reasons": ("list_reason", False, None),
    },
    "AttemptRecordV1": {
        "schema_version": ("const", False, SCHEMA_VERSION),
        "experiment_id": ("id", False, None),
        "cell_id": ("id", False, None),
        "turn_id": ("id", False, None),
        "turn_seq": ("int", False, 1),
        "run_id": ("id", False, None),
        "business_attempt_no": ("int", False, 1),
        "stage_id": ("id", False, None),
        "stage_order": ("int", False, 0),
        "stage_entry_seq": ("int", False, 1),
        "work_unit_id": ("id", False, None),
        "unit_index": ("int", False, 0),
        "role_key": ("id", False, None),
        "call_id": ("id", False, None),
        "attempt_no": ("int", False, 1),
        "dispatch_id": ("id", False, None),
        "parent_call_id": ("id", True, None),
        "call_category": ("enum", False, _ENUM_CALL_CAT),
        "counts_against_tool_budget": ("bool", False, None),
        "dispatch_confirmation": ("enum", False, _ENUM_DISPATCH_CONF),
        "request_digest": ("sha256", True, None),
        "response_digest": ("sha256", True, None),
        "requested_model": ("id", True, None),
        "bound_model": ("id", True, None),
        "reported_model": ("id", True, None),
        "deployment_verified_version": ("id", True, None),
        "deployment_evidence_digest": ("sha256", True, None),
        "model_fallback_reason": ("reason", True, None),
        "seed_sent": ("int", True, None),
        "seed_verification": ("enum", False, _ENUM_SEED_VER),
        "retrieval_mode": ("enum", False, _ENUM_RETR_MODE),
        "retrieval_scope_digest": ("sha256", True, None),
        "internal_rerank": ("model", False, "RerankStateV1"),
        "external_rerank": ("model", False, "RerankStateV1"),
        "service_version": ("id", True, None),
        "data_snapshot_version": ("id", True, None),
        "generation_params": ("model", True, "GenerationParamsV1"),
        "policy_deviation_codes": ("list_reason", False, None),
        "usage": ("model", False, "ResourceUsageV1"),
        "started_ts": ("ts", False, None),
        "finished_ts": ("ts", True, None),
        "outcome": ("enum", False, _ENUM_OUTCOME),
        "error_code": ("reason", True, None),
        "missing_evidence_reasons": ("list_reason", False, None),
    },
    "EventRecordV1": {
        "schema_version": ("const", False, SCHEMA_VERSION),
        "experiment_id": ("id", False, None),
        "cell_id": ("id", False, None),
        "subject_kind": ("enum", False, _ENUM_SUBJ_KIND),
        "subject_id": ("id", False, None),
        "run_id": ("id", True, None),
        "role_key": ("id", True, None),
        "producer_id": ("id", False, None),
        "stream_id": ("id", False, None),
        "seq": ("int", False, 1),
        "event_id": ("id", False, None),
        "event_ts": ("ts", False, None),
        "recorded_ts": ("ts", True, None),
        "causal_refs": ("list_id", False, None),
        "event_type": ("enum", False, _ENUM_EVENT_TYPE),
        "reason_code": ("reason", True, None),
        "dispatch_id": ("id", True, None),
        "supplement_seq": ("int", True, 1),
        "updated_input_digest": ("sha256", True, None),
        "cache_source_scope": ("enum", True, _ENUM_CACHE_SCOPE),
        "count_delta": ("int", True, None),
        "evidence_ref": ("id", True, None),
    },
}

_REGISTRATION_SPEC: dict[str, _FieldSpec] = {
    "schema_version": ("const", False, SCHEMA_VERSION),
    "experiment_id": ("id", False, None),
    "batch_id": ("id", False, None),
    "observation_id": ("id", False, None),
    "batch_revision": ("int", False, 1),
    "manifest_sha256": ("sha256", False, None),
}

_SOURCE_KEYS = frozenset(
    {"repo", "path", "commit", "schema_version", "manifest_sha256"}
)


# ---------------------------------------------------------------------------
# Strict scalar and model validation (semantics.md sections 1 & 4)
# ---------------------------------------------------------------------------


def _check_ts(value: Any, path: str) -> None:
    if not isinstance(value, str) or not _TS_RE.fullmatch(value):
        raise ReaderError("invalid_format", path) from None
    try:
        datetime.fromisoformat(f"{value[:-1]}+00:00")
    except ValueError:
        raise ReaderError("invalid_format", path) from None


def _check_value(value: Any, spec: _FieldSpec, path: str) -> None:
    kind, nullable, extra = spec
    if value is None:
        if nullable:
            return
        raise ReaderError("invalid_format", path) from None

    if kind == "const":
        if type(value) is not type(extra) or value != extra:
            raise ReaderError("invalid_format", path) from None
    elif kind == "id":
        if not isinstance(value, str) or not _ID_RE.fullmatch(value):
            raise ReaderError("invalid_format", path) from None
    elif kind == "reason":
        if not isinstance(value, str) or not _REASON_RE.fullmatch(value):
            raise ReaderError("invalid_format", path) from None
    elif kind == "sha256":
        if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
            raise ReaderError("invalid_format", path) from None
    elif kind == "commit":
        if not isinstance(value, str) or not _COMMIT_RE.fullmatch(value):
            raise ReaderError("invalid_format", path) from None
    elif kind == "ts":
        _check_ts(value, path)
    elif kind == "bool":
        if not isinstance(value, bool):
            raise ReaderError("invalid_format", path) from None
    elif kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ReaderError("invalid_format", path) from None
        if extra is not None and value < extra:
            raise ReaderError("invalid_format", path) from None
    elif kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ReaderError("invalid_format", path) from None
        if isinstance(value, float) and not math.isfinite(value):
            raise ReaderError("invalid_format", path) from None
        if extra is not None and value < extra:
            raise ReaderError("invalid_format", path) from None
    elif kind == "enum":
        if not isinstance(value, str) or value not in extra:
            raise ReaderError("invalid_format", path) from None
    elif kind == "list_id":
        if not isinstance(value, list):
            raise ReaderError("invalid_format", path) from None
        for idx, item in enumerate(value):
            if not isinstance(item, str) or not _ID_RE.fullmatch(item):
                raise ReaderError("invalid_format", f"{path}[{idx}]") from None
    elif kind == "list_reason":
        if not isinstance(value, list):
            raise ReaderError("invalid_format", path) from None
        for idx, item in enumerate(value):
            if not isinstance(item, str) or not _REASON_RE.fullmatch(item):
                raise ReaderError("invalid_format", f"{path}[{idx}]") from None
    elif kind == "model":
        _validate_model(value, extra, path)
    elif kind == "list_model":
        if not isinstance(value, list):
            raise ReaderError("invalid_format", path) from None
        for idx, item in enumerate(value):
            _validate_model(item, extra, f"{path}[{idx}]")
    else:
        raise ReaderError("invalid_format", path) from None


def _check_closed_fields(
    obj: Any, spec_map: dict[str, _FieldSpec], path: str
) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ReaderError("invalid_format", path) from None
    keys = set(obj.keys())
    required = set(spec_map.keys())
    extra = sorted(keys - required, key=str)
    if extra:
        raise ReaderError(
            "invalid_format", _join(path, _safe_key(extra[0]))
        ) from None
    missing = sorted(required - keys)
    if missing:
        raise ReaderError("invalid_format", _join(path, missing[0])) from None
    for key, fspec in spec_map.items():
        _check_value(obj[key], fspec, _join(path, key))
    return obj


def _check_single_record_invariants(
    model_name: str, obj: Mapping[str, Any], path: str
) -> None:
    if model_name == "FileEntryV1":
        if (obj["row_count"] == 0) != (obj["byte_length"] == 0):
            raise ReaderError("invalid_format", path) from None
    elif model_name == "BatchManifestV1":
        rev = obj["batch_revision"]
        prior = obj["prior_manifest_sha256"]
        reason = obj["revision_reason"]
        refs = obj["revision_evidence_refs"]
        changed = obj["changed_cell_ids"]
        if rev == 1:
            if (
                prior is not None
                or reason is not None
                or refs
                or changed
            ):
                raise ReaderError("invalid_format", path) from None
        else:
            if (
                prior is None
                or reason is None
                or not refs
                or not changed
            ):
                raise ReaderError("invalid_format", path) from None
        files = obj["files"]
        paths = [f["path"] for f in files]
        if len(paths) != len(PACK_JSONL_FILES) or set(paths) != set(
            PACK_JSONL_FILES
        ):
            raise ReaderError("invalid_format", _join(path, "files")) from None
        scen_entry = next(f for f in files if f["path"] == "scenarios.jsonl")
        if scen_entry["row_count"] != obj["assigned_cell_count"]:
            raise ReaderError("invalid_format", path) from None
    elif model_name == "RerankStateV1":
        _check_rerank_invariant(obj, path)
    elif model_name == "ScenarioRecordV1":
        if (obj["progress_state"] == "terminal") != (
            obj["terminal_status"] is not None
        ):
            raise ReaderError("invalid_format", path) from None
        if obj["progress_state"] == "not_run":
            usage = obj["usage"]
            if (
                obj["stop_or_unrun_reason"] is None
                or obj["budget_violation"] is not False
                or usage["tool_attempts_charged"] != 0
                or usage["tool_attempts_pending"] != 0
                or usage["model_calls"] != 0
            ):
                raise ReaderError("invalid_format", path) from None
    elif model_name == "TurnRecordV1":
        if (obj["turn_seq"] == 1) != (obj["prior_turn_id"] is None):
            raise ReaderError("invalid_format", path) from None
        if (
            obj["supplement_count"] == 0
            and obj["latest_input_digest"] != obj["input_digest"]
        ):
            raise ReaderError("invalid_format", path) from None
        if obj["entry_mode"] == "expert_auto" and (
            obj["candidate_set_digest"] is None
            or obj["candidate_count"] is None
        ):
            raise ReaderError("invalid_format", path) from None
        if obj["dispatched"] is False and (
            obj["no_run_reason"] is None or obj["delivered_run_id"] is not None
        ):
            raise ReaderError("invalid_format", path) from None
    elif model_name == "RunRecordV1":
        if obj["origin"] == "standalone" and obj["submission_id"] is not None:
            raise ReaderError("invalid_format", path) from None
        if (
            obj["randomness_protocol"] == "natural_random"
            and obj["seed_requested"] is not None
        ):
            raise ReaderError("invalid_format", path) from None
        if (
            obj["progress_state"] != "terminal"
            and obj["run_status"] != "unknown"
        ):
            raise ReaderError("invalid_format", path) from None
        if obj["run_role"] == "retry" and (
            obj["prior_run_id"] is None or obj["business_attempt_no"] < 2
        ):
            raise ReaderError("invalid_format", path) from None
    elif model_name == "StageRecordV1":
        if (
            obj["stage_status"] == "not_reached"
            and obj["stage_output_digest"] is not None
        ):
            raise ReaderError("invalid_format", path) from None
        perms = obj["tool_permissions"]
        if perms is not None and (
            len(perms) != len(set(perms)) or perms != sorted(perms)
        ):
            raise ReaderError(
                "invalid_format", _join(path, "tool_permissions")
            ) from None
    elif model_name == "WorkUnitRecordV1":
        sub_src = obj["substitution_source_unit_id"]
        sub_rsn = obj["substitution_reason"]
        if obj["selected_output_status"] == "draft_substituted":
            if sub_src is None or sub_rsn is None:
                raise ReaderError("invalid_format", path) from None
        elif sub_src is not None or sub_rsn is not None:
            raise ReaderError("invalid_format", path) from None
    elif model_name == "AttemptRecordV1":
        _check_attempt_invariant(obj, path)
    elif model_name == "EventRecordV1":
        _check_event_invariant(obj, path)


def _check_rerank_invariant(obj: Mapping[str, Any], path: str) -> None:
    if obj["applicable"] is False:
        if any(
            obj[k] is not None
            for k in ("policy", "raw_status", "effective", "degraded_reason")
        ):
            raise ReaderError("invalid_format", path) from None
        return
    raw_st = obj["raw_status"]
    eff = obj["effective"]
    if obj["policy"] is None or raw_st is None or eff is None:
        raise ReaderError("invalid_format", path) from None
    if raw_st == "applied" and eff != "enabled":
        raise ReaderError("invalid_format", path) from None
    if raw_st == "explicit_off" and eff != "disabled":
        raise ReaderError("invalid_format", path) from None
    if raw_st == "unknown" and eff != "unknown":
        raise ReaderError("invalid_format", path) from None
    if raw_st == "skipped_empty" and eff == "enabled":
        raise ReaderError("invalid_format", path) from None
    if raw_st in ("degraded_off", "unmet_unavailable") and (
        obj["degraded_reason"] is None or eff == "enabled"
    ):
        raise ReaderError("invalid_format", path) from None


def _check_attempt_invariant(obj: Mapping[str, Any], path: str) -> None:
    usage = obj["usage"]
    if (
        obj["call_category"] in ("model", "relay_gateway")
        and obj["counts_against_tool_budget"] is not False
    ):
        raise ReaderError("invalid_format", path) from None
    if obj["counts_against_tool_budget"] is False and (
        usage["tool_attempts_charged"] != 0
        or usage["tool_attempts_pending"] != 0
    ):
        raise ReaderError("invalid_format", path) from None
    conf = obj["dispatch_confirmation"]
    if conf in ("reserved_unconfirmed", "send_unknown") and obj[
        "outcome"
    ] not in ("unconfirmed", "unknown"):
        raise ReaderError("invalid_format", path) from None
    if conf == "proved_unsent" and (
        obj["outcome"] == "succeeded"
        or usage["tool_attempts_charged"] != 0
        or usage["tool_attempts_pending"] != 0
    ):
        raise ReaderError("invalid_format", path) from None
    if obj["seed_sent"] is None and obj["seed_verification"] in (
        "verified",
        "echo_only",
    ):
        raise ReaderError("invalid_format", path) from None


def _check_event_invariant(obj: Mapping[str, Any], path: str) -> None:
    skind = obj["subject_kind"]
    if skind == "scenario" and (
        obj["subject_id"] != obj["cell_id"] or obj["run_id"] is not None
    ):
        raise ReaderError("invalid_format", path) from None
    if skind == "turn" and obj["run_id"] is not None:
        raise ReaderError("invalid_format", path) from None
    if skind in ("run", "stage", "work_unit", "attempt") and (
        obj["run_id"] is None
    ):
        raise ReaderError("invalid_format", path) from None
    if skind == "run" and obj["subject_id"] != obj["run_id"]:
        raise ReaderError("invalid_format", path) from None
    etype = obj["event_type"]
    if (
        etype
        in (
            "budget_reserved",
            "dispatch_confirmed",
            "budget_settled",
            "budget_released",
        )
        and obj["dispatch_id"] is None
    ):
        raise ReaderError("invalid_format", path) from None
    if etype == "approval_supplement" and (
        obj["supplement_seq"] is None or obj["updated_input_digest"] is None
    ):
        raise ReaderError("invalid_format", path) from None
    if etype in ("cache_hit", "dedup_hit") and (
        obj["cache_source_scope"] is None or obj["role_key"] is None
    ):
        raise ReaderError("invalid_format", path) from None


def _validate_model(obj: Any, model_name: str, path: str) -> Mapping[str, Any]:
    checked = _check_closed_fields(obj, _MODELS[model_name], path)
    _check_single_record_invariants(model_name, checked, path)
    return checked


# ---------------------------------------------------------------------------
# Single-pass bounded TOCTOU-safe filesystem readers
# ---------------------------------------------------------------------------


def _read_bounded_fd(fd: int, max_file_bytes: int, path: str) -> bytes:
    try:
        st = os.fstat(fd)
    except OSError:
        raise ReaderError("file_integrity_mismatch", path) from None
    if not stat.S_ISREG(st.st_mode):
        raise ReaderError("file_integrity_mismatch", path) from None
    if st.st_size > max_file_bytes:
        raise ReaderError("file_too_large", path) from None
    chunks: list[bytes] = []
    total = 0
    limit = max_file_bytes + 1
    while total < limit:
        try:
            chunk = os.read(fd, min(65536, limit - total))
        except OSError:
            raise ReaderError("file_integrity_mismatch", path) from None
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    if total > max_file_bytes:
        raise ReaderError("file_too_large", path) from None
    return b"".join(chunks)


def _check_max_file_bytes(max_file_bytes: int) -> None:
    if (
        isinstance(max_file_bytes, bool)
        or not isinstance(max_file_bytes, int)
        or max_file_bytes <= 0
    ):
        raise ReaderError("invalid_format", "max_file_bytes") from None


def _is_symlink_entry(dir_fd: int, name: str) -> bool:
    try:
        return stat.S_ISLNK(os.lstat(name, dir_fd=dir_fd).st_mode)
    except OSError:
        return False


def _open_checked_dir(target: Path, err_path: str) -> int:
    if not isinstance(target, (Path, os.PathLike)):
        raise ReaderError("invalid_format", err_path) from None
    raw = os.fspath(target)
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise ReaderError("invalid_format", err_path) from None
    raw_path = Path(raw)
    if ".." in raw_path.parts:
        raise ReaderError("path_traversal", err_path) from None
    full = (
        raw_path if raw_path.is_absolute() else Path(os.getcwd()) / raw_path
    )
    if ".." in full.parts or not full.anchor:
        raise ReaderError("path_traversal", err_path) from None
    try:
        cur_fd = os.open(full.anchor, _DIR_OPEN_FLAGS)
    except OSError:
        raise ReaderError("file_integrity_mismatch", err_path) from None

    components = [part for part in full.parts[1:] if part and part != "."]
    try:
        for part in components:
            try:
                next_fd = os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP or (
                    exc.errno == errno.ENOTDIR
                    and _is_symlink_entry(cur_fd, part)
                ):
                    raise ReaderError("symlink_rejected", err_path) from None
                raise ReaderError(
                    "file_integrity_mismatch", err_path
                ) from None
            os.close(cur_fd)
            cur_fd = next_fd
        try:
            if not stat.S_ISDIR(os.fstat(cur_fd).st_mode):
                raise ReaderError(
                    "file_integrity_mismatch", err_path
                ) from None
        except OSError:
            raise ReaderError("file_integrity_mismatch", err_path) from None
    except BaseException:
        os.close(cur_fd)
        raise
    return cur_fd


def _read_pack_bytes(root: Path, *, max_file_bytes: int) -> dict[str, bytes]:
    _check_max_file_bytes(max_file_bytes)
    dir_fd = _open_checked_dir(root, "root")
    try:
        try:
            entries = os.listdir(dir_fd)
        except OSError:
            raise ReaderError("file_integrity_mismatch", "raw_files") from None
        if len(entries) != len(set(entries)):
            raise ReaderError("duplicate_key", "raw_files") from None
        entry_set = set(entries)
        extra = entry_set - PACK_ALL_FILES
        if extra:
            raise ReaderError("unexpected_file", "raw_files") from None
        missing = PACK_ALL_FILES - entry_set
        if missing:
            raise ReaderError("file_integrity_mismatch", "raw_files") from None

        raw_files: dict[str, bytes] = {}
        for name in ("manifest.json", *PACK_JSONL_FILES):
            try:
                fd = os.open(name, _FILE_OPEN_FLAGS, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ReaderError(
                        "symlink_rejected", "raw_files"
                    ) from None
                raise ReaderError(
                    "file_integrity_mismatch", "raw_files"
                ) from None
            try:
                raw_files[name] = _read_bounded_fd(
                    fd, max_file_bytes, "raw_files"
                )
            finally:
                os.close(fd)
        return raw_files
    finally:
        os.close(dir_fd)


def _walk_vendored_tree(
    dir_fd: int,
    prefix: str,
    out: dict[str, bytes],
    *,
    max_file_bytes: int,
) -> None:
    entries = sorted(os.listdir(dir_fd))
    if prefix and not entries:
        raise ReaderError("unexpected_file", "pack_dir") from None
    for entry in entries:
        if entry in (".", "..") or "/" in entry or "\\" in entry:
            raise ReaderError("path_traversal", "pack_dir") from None
        rel = entry if not prefix else f"{prefix}/{entry}"
        try:
            st = os.lstat(entry, dir_fd=dir_fd)
        except OSError:
            raise ReaderError("file_integrity_mismatch", "pack_dir") from None
        if stat.S_ISLNK(st.st_mode):
            raise ReaderError("symlink_rejected", "pack_dir") from None
        if stat.S_ISDIR(st.st_mode):
            try:
                sub_fd = os.open(entry, _DIR_OPEN_FLAGS, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP or (
                    exc.errno == errno.ENOTDIR
                    and _is_symlink_entry(dir_fd, entry)
                ):
                    raise ReaderError("symlink_rejected", "pack_dir") from None
                raise ReaderError(
                    "file_integrity_mismatch", "pack_dir"
                ) from None
            try:
                _walk_vendored_tree(
                    sub_fd, rel, out, max_file_bytes=max_file_bytes
                )
            finally:
                os.close(sub_fd)
        elif stat.S_ISREG(st.st_mode):
            try:
                fd = os.open(entry, _FILE_OPEN_FLAGS, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ReaderError("symlink_rejected", "pack_dir") from None
                raise ReaderError(
                    "file_integrity_mismatch", "pack_dir"
                ) from None
            try:
                out[rel] = _read_bounded_fd(fd, max_file_bytes, "pack_dir")
            finally:
                os.close(fd)
        else:
            raise ReaderError("invalid_format", "pack_dir") from None


# ---------------------------------------------------------------------------
# Public API 1: verify_vendored_pack (with optional 3-way git verification)
# ---------------------------------------------------------------------------


def _run_git(repo: Path, *args: str) -> bytes:
    try:
        proc = subprocess.run(
            ["git", "-C", os.fspath(repo), *args],
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError):
        raise ReaderError("origin_mismatch", "source.commit") from None
    return proc.stdout


def _verify_git_origin(
    source_repo: Path,
    source: Mapping[str, Any],
    file_bytes: Mapping[str, bytes],
) -> None:
    repo_fd = _open_checked_dir(source_repo, "source_repo")
    os.close(repo_fd)
    commit = source["commit"]
    pack_path = source["path"]
    try:
        resolved = (
            _run_git(
                source_repo, "rev-parse", "--verify", f"{commit}^{{commit}}"
            )
            .decode("utf-8", "strict")
            .strip()
        )
    except UnicodeDecodeError:
        raise ReaderError("origin_mismatch", "source.commit") from None
    if resolved != commit:
        raise ReaderError("origin_mismatch", "source.commit") from None

    tree_raw = _run_git(
        source_repo, "ls-tree", "-r", "-z", commit, "--", pack_path
    )
    entries = [chunk for chunk in tree_raw.split(b"\x00") if chunk]
    if not entries:
        raise ReaderError("origin_mismatch", "source.path") from None

    prefix = f"{pack_path}/"
    git_objects: dict[str, str] = {}
    for entry in entries:
        header, sep, path_bytes = entry.partition(b"\t")
        if not sep:
            raise ReaderError("origin_mismatch", "source.path") from None
        try:
            parts = header.decode("utf-8", "strict").split(" ")
            full_rel = path_bytes.decode("utf-8", "strict")
        except UnicodeDecodeError:
            raise ReaderError("origin_mismatch", "source.path") from None
        if len(parts) != 3 or parts[0] != "100644" or parts[1] != "blob":
            raise ReaderError("origin_mismatch", "source.path") from None
        if not full_rel.startswith(prefix):
            raise ReaderError("origin_mismatch", "source.path") from None
        rel = full_rel[len(prefix):]
        if not rel or rel in git_objects or ".." in Path(rel).parts:
            raise ReaderError("origin_mismatch", "source.path") from None
        git_objects[rel] = parts[2]

    local_rels = set(file_bytes) - {"SOURCE.json"}
    if set(git_objects) != local_rels:
        raise ReaderError("origin_mismatch", "source.commit") from None
    for rel, obj_sha in sorted(git_objects.items()):
        blob = _run_git(source_repo, "cat-file", "blob", obj_sha)
        if blob != file_bytes[rel]:
            raise ReaderError("origin_mismatch", "source.commit") from None


def verify_vendored_pack(
    pack_dir: Path,
    *,
    source_repo: Path | None = None,
    max_file_bytes: int = 64 * 1024 * 1024,
) -> Row:
    """Verify vendored pack integrity and optional 3-way git origin."""
    _check_max_file_bytes(max_file_bytes)
    dir_fd = _open_checked_dir(pack_dir, "pack_dir")
    file_bytes: dict[str, bytes] = {}
    try:
        _walk_vendored_tree(
            dir_fd, "", file_bytes, max_file_bytes=max_file_bytes
        )
    finally:
        os.close(dir_fd)

    if "SOURCE.json" not in file_bytes:
        raise ReaderError("missing_file", "source") from None
    if "MANIFEST.sha256" not in file_bytes:
        raise ReaderError("missing_file", "manifest") from None

    try:
        source = audit_common.load_strict_json_bytes(file_bytes["SOURCE.json"])
    except audit_common.StrictJsonError:
        raise ReaderError("invalid_format", "source") from None
    if not isinstance(source, dict) or set(source.keys()) != _SOURCE_KEYS:
        raise ReaderError("invalid_format", "source") from None
    if not isinstance(source["repo"], str) or not _REPO_NAME_RE.fullmatch(
        source["repo"]
    ):
        raise ReaderError("invalid_format", "source.repo") from None
    if not isinstance(source["path"], str) or not (
        _VENDOR_REL_PATH_RE.fullmatch(source["path"])
    ):
        raise ReaderError("invalid_format", "source.path") from None
    if not isinstance(source["commit"], str) or not _COMMIT_RE.fullmatch(
        source["commit"]
    ):
        raise ReaderError("invalid_format", "source.commit") from None
    ver = source["schema_version"]
    expected_ver = int(source["path"].rsplit("/v", 1)[1])
    if (
        isinstance(ver, bool)
        or not isinstance(ver, int)
        or ver != expected_ver
    ):
        raise ReaderError("invalid_format", "source.schema_version") from None
    if not isinstance(
        source["manifest_sha256"], str
    ) or not _SHA256_RE.fullmatch(source["manifest_sha256"]):
        raise ReaderError("invalid_format", "source.manifest_sha256") from None

    manifest_raw = file_bytes["MANIFEST.sha256"]
    if audit_common.sha256_bytes(manifest_raw) != source["manifest_sha256"]:
        raise ReaderError(
            "digest_mismatch", "source.manifest_sha256"
        ) from None
    if manifest_raw == b"":
        raise ReaderError("malformed_manifest", "manifest") from None
    if (
        manifest_raw.startswith(b"\xef\xbb\xbf")
        or b"\r" in manifest_raw
        or not manifest_raw.endswith(b"\n")
    ):
        raise ReaderError("invalid_format", "manifest") from None
    try:
        manifest_text = manifest_raw.decode("utf-8", "strict")
    except UnicodeDecodeError:
        raise ReaderError("invalid_format", "manifest") from None
    if "\u2028" in manifest_text or "\u2029" in manifest_text:
        raise ReaderError("invalid_format", "manifest") from None

    listed: dict[str, str] = {}
    for line in manifest_text[:-1].split("\n"):
        if not line:
            raise ReaderError("invalid_format", "manifest") from None
        digest, sep, rel = line.partition("  ")
        if rel in listed:
            raise ReaderError("duplicate_key", "manifest") from None
        if (
            not sep
            or not rel
            or not _SHA256_RE.fullmatch(digest)
            or rel in ("MANIFEST.sha256", "SOURCE.json")
            or rel.startswith("/")
            or ".." in Path(rel).parts
            or "." in Path(rel).parts
        ):
            raise ReaderError("invalid_format", "manifest") from None
        listed[rel] = digest

    if not listed:
        raise ReaderError("malformed_manifest", "manifest") from None

    actual = set(file_bytes) - {"MANIFEST.sha256", "SOURCE.json"}
    if set(listed) - actual:
        raise ReaderError("missing_file", "manifest") from None
    if actual - set(listed):
        raise ReaderError("unlisted_file", "manifest") from None
    for rel, exp_sha in sorted(listed.items()):
        if audit_common.sha256_bytes(file_bytes[rel]) != exp_sha:
            raise ReaderError("digest_mismatch", "manifest") from None

    if source_repo is not None:
        _verify_git_origin(source_repo, source, file_bytes)

    return _freeze(source)


# ---------------------------------------------------------------------------
# JSONL framing & cross-table batch validation (semantics.md sections 5-8)
# ---------------------------------------------------------------------------


def _parse_jsonl_bytes(raw: bytes, table_name: str) -> list[dict[str, Any]]:
    if raw == b"":
        return []
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
        raise ReaderError("invalid_format", table_name) from None
    if not raw.endswith(b"\n"):
        raise ReaderError("invalid_format", table_name) from None
    lines = raw[:-1].split(b"\n")
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(lines):
        row_path = f"{table_name}[{idx}]"
        if not line or not line.strip():
            raise ReaderError("invalid_format", row_path) from None
        try:
            decoded = audit_common.load_strict_json_bytes(line)
        except audit_common.StrictJsonError:
            raise ReaderError("invalid_format", row_path) from None
        if not isinstance(decoded, dict):
            raise ReaderError("invalid_format", row_path) from None
        rows.append(decoded)
    return rows


def _check_registration(
    registration: Row, manifest_raw: bytes
) -> tuple[Mapping[str, Any], str]:
    reg = _check_closed_fields(
        registration, _REGISTRATION_SPEC, "registration"
    )
    actual_sha = audit_common.sha256_bytes(manifest_raw)
    if actual_sha != reg["manifest_sha256"]:
        raise ReaderError(
            "digest_mismatch", "registration.manifest_sha256"
        ) from None
    return reg, actual_sha


def _check_assigned(assigned: Rows) -> list[str]:
    if isinstance(assigned, (str, bytes, bytearray)) or not isinstance(
        assigned, Sequence
    ):
        raise ReaderError("invalid_format", "assigned") from None
    seen: set[str] = set()
    cell_ids: list[str] = []
    for idx, item in enumerate(assigned):
        if not isinstance(item, Mapping) or "cell_id" not in item:
            raise ReaderError(
                "invalid_format", f"assigned[{idx}].cell_id"
            ) from None
        cid = item["cell_id"]
        if not isinstance(cid, str) or not _ID_RE.fullmatch(cid):
            raise ReaderError(
                "invalid_format", f"assigned[{idx}].cell_id"
            ) from None
        if cid in seen:
            raise ReaderError(
                "duplicate_key", f"assigned[{idx}].cell_id"
            ) from None
        seen.add(cid)
        cell_ids.append(cid)
    return cell_ids


def _check_ordering_and_uniqueness(
    tables: Mapping[str, list[dict[str, Any]]],
) -> None:
    sort_fns = {
        "scenarios": c5_digests.scenario_sort_key,
        "turns": c5_digests.turn_sort_key,
        "runs": c5_digests.run_sort_key,
        "stages": c5_digests.stage_sort_key,
        "work_units": c5_digests.work_unit_sort_key,
        "attempts": c5_digests.attempt_sort_key,
        "events": c5_digests.event_sort_key,
    }
    for tname, key_fn in sort_fns.items():
        prev_key: Any = None
        for idx, row in enumerate(tables[tname]):
            cur_key = key_fn(row)
            if idx > 0:
                if cur_key == prev_key:
                    raise ReaderError(
                        "duplicate_key", f"{tname}[{idx}]"
                    ) from None
                if cur_key < prev_key:
                    raise ReaderError(
                        "unsorted_records", f"{tname}[{idx}]"
                    ) from None
            prev_key = cur_key

    seen_turn_id: set[tuple[str, str]] = set()
    seen_turn_seq: set[tuple[str, int]] = set()
    for idx, row in enumerate(tables["turns"]):
        tk = (row["cell_id"], row["turn_id"])
        sk = (row["cell_id"], row["turn_seq"])
        if tk in seen_turn_id:
            raise ReaderError(
                "duplicate_key", f"turns[{idx}].turn_id"
            ) from None
        if sk in seen_turn_seq:
            raise ReaderError(
                "duplicate_key", f"turns[{idx}].turn_seq"
            ) from None
        seen_turn_id.add(tk)
        seen_turn_seq.add(sk)

    seen_run_id: set[tuple[str, str]] = set()
    seen_run_att: set[tuple[str, str, int]] = set()
    for idx, row in enumerate(tables["runs"]):
        rk = (row["cell_id"], row["run_id"])
        ak = (row["cell_id"], row["turn_id"], row["business_attempt_no"])
        if rk in seen_run_id:
            raise ReaderError("duplicate_key", f"runs[{idx}].run_id") from None
        if ak in seen_run_att:
            raise ReaderError(
                "duplicate_key", f"runs[{idx}].business_attempt_no"
            ) from None
        seen_run_id.add(rk)
        seen_run_att.add(ak)

    seen_stage_id: set[tuple[str, str, str]] = set()
    seen_stage_entry: set[tuple[str, str, str, int]] = set()
    for idx, row in enumerate(tables["stages"]):
        sid = (row["cell_id"], row["run_id"], row["stage_id"])
        sek = (
            row["cell_id"],
            row["run_id"],
            row["stage_key"],
            row["stage_entry_seq"],
        )
        if sid in seen_stage_id:
            raise ReaderError(
                "duplicate_key", f"stages[{idx}].stage_id"
            ) from None
        if sek in seen_stage_entry:
            raise ReaderError(
                "duplicate_key", f"stages[{idx}].stage_entry_seq"
            ) from None
        eids = row["expected_unit_ids"]
        if len(eids) != len(set(eids)):
            raise ReaderError(
                "duplicate_key", f"stages[{idx}].expected_unit_ids"
            ) from None
        seen_stage_id.add(sid)
        seen_stage_entry.add(sek)

    seen_wu_id: set[tuple[str, str, str]] = set()
    seen_wu_idx: set[tuple[str, str, str, int]] = set()
    for idx, row in enumerate(tables["work_units"]):
        wid = (row["cell_id"], row["run_id"], row["work_unit_id"])
        wix = (
            row["cell_id"],
            row["run_id"],
            row["stage_id"],
            row["unit_index"],
        )
        if wid in seen_wu_id:
            raise ReaderError(
                "duplicate_key", f"work_units[{idx}].work_unit_id"
            ) from None
        if wix in seen_wu_idx:
            raise ReaderError(
                "duplicate_key", f"work_units[{idx}].unit_index"
            ) from None
        seen_wu_id.add(wid)
        seen_wu_idx.add(wix)

    seen_att_key: set[tuple[str, str, str, str, str, int]] = set()
    seen_dispatch: set[str] = set()
    for idx, row in enumerate(tables["attempts"]):
        ak = (
            row["cell_id"],
            row["run_id"],
            row["stage_id"],
            row["work_unit_id"],
            row["call_id"],
            row["attempt_no"],
        )
        if ak in seen_att_key:
            raise ReaderError(
                "duplicate_key", f"attempts[{idx}].attempt_no"
            ) from None
        if row["dispatch_id"] in seen_dispatch:
            raise ReaderError(
                "duplicate_key", f"attempts[{idx}].dispatch_id"
            ) from None
        seen_att_key.add(ak)
        seen_dispatch.add(row["dispatch_id"])

    seen_ev_prod: set[tuple[str, str]] = set()
    seen_ev_cell: set[tuple[str, str]] = set()
    seen_ev_seq: set[tuple[str, str, str, int]] = set()
    for idx, row in enumerate(tables["events"]):
        pk = (row["producer_id"], row["event_id"])
        ck = (row["cell_id"], row["event_id"])
        sq = (row["cell_id"], row["producer_id"], row["stream_id"], row["seq"])
        if pk in seen_ev_prod or ck in seen_ev_cell:
            raise ReaderError(
                "duplicate_key", f"events[{idx}].event_id"
            ) from None
        if sq in seen_ev_seq:
            raise ReaderError("duplicate_key", f"events[{idx}].seq") from None
        seen_ev_prod.add(pk)
        seen_ev_cell.add(ck)
        seen_ev_seq.add(sq)


def _check_acyclic_single_parent(
    edges: Mapping[str, tuple[int, str | None]],
    code: str,
    table_name: str,
    field_name: str,
) -> None:
    state: dict[str, int] = {}
    for node in sorted(edges, key=lambda n: edges[n][0]):
        if state.get(node, 0) != 0:
            continue
        trail: list[str] = []
        cur: str | None = node
        while cur is not None:
            st = state.get(cur, 0)
            if st == 2:
                break
            if st == 1:
                err_idx = edges[trail[-1]][0]
                raise ReaderError(
                    code, f"{table_name}[{err_idx}].{field_name}"
                ) from None
            state[cur] = 1
            trail.append(cur)
            cur = edges[cur][1] if cur in edges else None
        for visited in trail:
            state[visited] = 2


def _check_parent_chain_and_dags(
    tables: Mapping[str, list[dict[str, Any]]],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, str, str], dict[str, Any]],
    dict[tuple[str, str, str], dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    scenarios_by_cell = {r["cell_id"]: r for r in tables["scenarios"]}

    turns_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    turns_by_cell: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, t in enumerate(tables["turns"]):
        sc = scenarios_by_cell.get(t["cell_id"])
        if sc is None:
            raise ReaderError(
                "orphan_record", f"turns[{idx}].cell_id"
            ) from None
        if sc["progress_state"] == "not_run":
            raise ReaderError(
                "parent_mismatch", f"turns[{idx}].cell_id"
            ) from None
        if t["entry_mode"] != sc["entry_mode"]:
            raise ReaderError(
                "parent_mismatch", f"turns[{idx}].entry_mode"
            ) from None
        if t["turn_budget_cap"] != sc["budget_policy"]["turn_tool_cap"]:
            raise ReaderError(
                "parent_mismatch", f"turns[{idx}].turn_budget_cap"
            ) from None
        turns_by_key[(t["cell_id"], t["turn_id"])] = t
        turns_by_cell.setdefault(t["cell_id"], []).append((idx, t))

    for cell_turns in turns_by_cell.values():
        prev_tid: str | None = None
        for expected_seq, (idx, t) in enumerate(cell_turns, start=1):
            if t["turn_seq"] != expected_seq:
                raise ReaderError(
                    "sequence_gap", f"turns[{idx}].turn_seq"
                ) from None
            if t["prior_turn_id"] != prev_tid:
                raise ReaderError(
                    "parent_mismatch", f"turns[{idx}].prior_turn_id"
                ) from None
            prev_tid = t["turn_id"]

    runs_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    runs_by_turn: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    for idx, r in enumerate(tables["runs"]):
        tkey = (r["cell_id"], r["turn_id"])
        turn = turns_by_key.get(tkey)
        if turn is None:
            raise ReaderError(
                "orphan_record", f"runs[{idx}].turn_id"
            ) from None
        if turn["dispatched"] is not True:
            raise ReaderError(
                "parent_mismatch", f"runs[{idx}].turn_id"
            ) from None
        if r["turn_seq"] != turn["turn_seq"]:
            raise ReaderError(
                "parent_mismatch", f"runs[{idx}].turn_seq"
            ) from None
        sc = scenarios_by_cell[r["cell_id"]]
        if r["budget_policy"] != sc["budget_policy"]:
            raise ReaderError(
                "parent_mismatch", f"runs[{idx}].budget_policy"
            ) from None
        runs_by_key[(r["cell_id"], r["run_id"])] = r
        runs_by_turn.setdefault(tkey, []).append((idx, r))

    for tkey, turn_runs in runs_by_turn.items():
        att_by_rid: dict[str, int] = {}
        for expected_no, (idx, r) in enumerate(turn_runs, start=1):
            if r["business_attempt_no"] != expected_no:
                raise ReaderError(
                    "sequence_gap", f"runs[{idx}].business_attempt_no"
                ) from None
            att_by_rid[r["run_id"]] = expected_no
        for idx, r in turn_runs:
            prid = r["prior_run_id"]
            if prid is not None:
                if prid not in att_by_rid:
                    raise ReaderError(
                        "orphan_record", f"runs[{idx}].prior_run_id"
                    ) from None
                if att_by_rid[prid] >= r["business_attempt_no"]:
                    raise ReaderError(
                        "parent_mismatch", f"runs[{idx}].prior_run_id"
                    ) from None

    for idx, t in enumerate(tables["turns"]):
        drid = t["delivered_run_id"]
        if drid is not None:
            run = runs_by_key.get((t["cell_id"], drid))
            if run is None:
                raise ReaderError(
                    "orphan_record", f"turns[{idx}].delivered_run_id"
                ) from None
            if run["turn_id"] != t["turn_id"]:
                raise ReaderError(
                    "parent_mismatch", f"turns[{idx}].delivered_run_id"
                ) from None

    stages_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    stage_orders: dict[tuple[str, str, str], int] = {}
    stage_entries: dict[
        tuple[str, str, str], list[tuple[int, dict[str, Any]]]
    ] = {}
    for idx, st in enumerate(tables["stages"]):
        rkey = (st["cell_id"], st["run_id"])
        run = runs_by_key.get(rkey)
        if run is None:
            raise ReaderError(
                "orphan_record", f"stages[{idx}].run_id"
            ) from None
        for fld in ("turn_id", "turn_seq", "business_attempt_no"):
            if st[fld] != run[fld]:
                raise ReaderError(
                    "parent_mismatch", f"stages[{idx}].{fld}"
                ) from None
        sgrp = (st["cell_id"], st["run_id"], st["stage_key"])
        if sgrp in stage_orders and stage_orders[sgrp] != st["stage_order"]:
            raise ReaderError(
                "parent_mismatch", f"stages[{idx}].stage_order"
            ) from None
        stage_orders[sgrp] = st["stage_order"]
        stage_entries.setdefault(sgrp, []).append((idx, st))
        stages_by_key[(st["cell_id"], st["run_id"], st["stage_id"])] = st

    for s_list in stage_entries.values():
        for exp_seq, (idx, st) in enumerate(s_list, start=1):
            if st["stage_entry_seq"] != exp_seq:
                raise ReaderError(
                    "sequence_gap", f"stages[{idx}].stage_entry_seq"
                ) from None

    wu_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    wu_sub_by_run: dict[
        tuple[str, str], dict[str, tuple[int, str | None]]
    ] = {}
    for idx, wu in enumerate(tables["work_units"]):
        skey = (wu["cell_id"], wu["run_id"], wu["stage_id"])
        st = stages_by_key.get(skey)
        if st is None:
            raise ReaderError(
                "orphan_record", f"work_units[{idx}].stage_id"
            ) from None
        for fld in (
            "turn_id",
            "turn_seq",
            "business_attempt_no",
            "stage_order",
            "stage_entry_seq",
        ):
            if wu[fld] != st[fld]:
                raise ReaderError(
                    "parent_mismatch", f"work_units[{idx}].{fld}"
                ) from None
        if wu["work_unit_id"] not in st["expected_unit_ids"]:
            raise ReaderError(
                "parent_mismatch", f"work_units[{idx}].work_unit_id"
            ) from None
        if (
            st["stage_status"] == "not_reached"
            and wu["unit_status"] != "not_started"
        ):
            raise ReaderError(
                "parent_mismatch", f"work_units[{idx}].unit_status"
            ) from None
        wu_by_key[(wu["cell_id"], wu["run_id"], wu["work_unit_id"])] = wu
        wu_sub_by_run.setdefault((wu["cell_id"], wu["run_id"]), {})[
            wu["work_unit_id"]
        ] = (idx, wu["substitution_source_unit_id"])

    for rkey, sub_map in wu_sub_by_run.items():
        for wid, (idx, src_id) in sorted(
            sub_map.items(), key=lambda x: x[1][0]
        ):
            if src_id is not None and src_id not in sub_map:
                raise ReaderError(
                    "orphan_record",
                    f"work_units[{idx}].substitution_source_unit_id",
                ) from None
        _check_acyclic_single_parent(
            sub_map,
            "substitution_cycle",
            "work_units",
            "substitution_source_unit_id",
        )

    attempts_by_dispatch: dict[str, dict[str, Any]] = {}
    calls_by_key: dict[
        tuple[str, str, str], list[tuple[int, dict[str, Any]]]
    ] = {}
    calls_by_run: dict[
        tuple[str, str], dict[str, tuple[int, str | None]]
    ] = {}
    for idx, att in enumerate(tables["attempts"]):
        wkey = (att["cell_id"], att["run_id"], att["work_unit_id"])
        wu = wu_by_key.get(wkey)
        if wu is None:
            raise ReaderError(
                "orphan_record", f"attempts[{idx}].work_unit_id"
            ) from None
        for fld in (
            "turn_id",
            "turn_seq",
            "business_attempt_no",
            "stage_id",
            "stage_order",
            "stage_entry_seq",
            "unit_index",
        ):
            if att[fld] != wu[fld]:
                raise ReaderError(
                    "parent_mismatch", f"attempts[{idx}].{fld}"
                ) from None
        st = stages_by_key[(att["cell_id"], att["run_id"], att["stage_id"])]
        if st["stage_status"] == "not_reached":
            raise ReaderError(
                "parent_mismatch", f"attempts[{idx}].stage_id"
            ) from None
        attempts_by_dispatch[att["dispatch_id"]] = att
        ckey = (att["cell_id"], att["run_id"], att["call_id"])
        calls_by_key.setdefault(ckey, []).append((idx, att))

    for (cid, rid, call_id), clist in calls_by_key.items():
        first_idx, first = clist[0]
        for exp_no, (idx, att) in enumerate(clist, start=1):
            for fld in ("stage_id", "work_unit_id", "parent_call_id"):
                if att[fld] != first[fld]:
                    raise ReaderError(
                        "parent_mismatch", f"attempts[{idx}].{fld}"
                    ) from None
            if att["attempt_no"] != exp_no:
                raise ReaderError(
                    "sequence_gap", f"attempts[{idx}].attempt_no"
                ) from None
        calls_by_run.setdefault((cid, rid), {})[call_id] = (
            first_idx,
            first["parent_call_id"],
        )

    for cmap in calls_by_run.values():
        for _, (idx, p_cid) in sorted(cmap.items(), key=lambda x: x[1][0]):
            if p_cid is not None and p_cid not in cmap:
                raise ReaderError(
                    "orphan_record", f"attempts[{idx}].parent_call_id"
                ) from None
        _check_acyclic_single_parent(
            cmap, "call_cycle", "attempts", "parent_call_id"
        )

    return (
        scenarios_by_cell,
        turns_by_key,
        runs_by_key,
        stages_by_key,
        wu_by_key,
        attempts_by_dispatch,
    )


def _check_streams_and_causal_dag(
    manifest: Mapping[str, Any],
    events: list[dict[str, Any]],
    scenarios_by_cell: Mapping[str, dict[str, Any]],
    turns_by_key: Mapping[tuple[str, str], dict[str, Any]],
    runs_by_key: Mapping[tuple[str, str], dict[str, Any]],
    stages_by_key: Mapping[tuple[str, str, str], dict[str, Any]],
    wu_by_key: Mapping[tuple[str, str, str], dict[str, Any]],
    attempts_by_dispatch: Mapping[str, dict[str, Any]],
) -> None:
    stream_owner: dict[tuple[str, str], str] = {}
    wm_by_stream: dict[tuple[str, str, str], tuple[int, int]] = {}
    prev_wm_key: tuple[str, str, str] | None = None
    for idx, wm in enumerate(manifest["stream_watermarks"]):
        wkey = (wm["cell_id"], wm["producer_id"], wm["stream_id"])
        if prev_wm_key is not None:
            if wkey == prev_wm_key:
                raise ReaderError(
                    "duplicate_key", f"manifest.stream_watermarks[{idx}]"
                ) from None
            if wkey < prev_wm_key:
                raise ReaderError(
                    "unsorted_records", f"manifest.stream_watermarks[{idx}]"
                ) from None
        prev_wm_key = wkey
        if wm["cell_id"] not in scenarios_by_cell:
            raise ReaderError(
                "orphan_record", f"manifest.stream_watermarks[{idx}].cell_id"
            ) from None
        ps = (wm["producer_id"], wm["stream_id"])
        if ps in stream_owner and stream_owner[ps] != wm["cell_id"]:
            raise ReaderError(
                "cross_cell_stream",
                f"manifest.stream_watermarks[{idx}].stream_id",
            ) from None
        stream_owner[ps] = wm["cell_id"]
        wm_by_stream[wkey] = (idx, wm["last_seq"])

    events_by_stream: dict[
        tuple[str, str, str], list[tuple[int, dict[str, Any]]]
    ] = {}
    events_by_cell_id: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}
    for idx, ev in enumerate(events):
        cid = ev["cell_id"]
        if cid not in scenarios_by_cell:
            raise ReaderError(
                "orphan_record", f"events[{idx}].cell_id"
            ) from None
        ps = (ev["producer_id"], ev["stream_id"])
        if ps in stream_owner and stream_owner[ps] != cid:
            raise ReaderError(
                "cross_cell_stream", f"events[{idx}].stream_id"
            ) from None
        stream_owner[ps] = cid
        skey = (cid, ev["producer_id"], ev["stream_id"])
        if skey not in wm_by_stream:
            raise ReaderError(
                "unregistered_stream", f"events[{idx}].stream_id"
            ) from None
        _check_event_subject_and_dispatch(
            idx,
            ev,
            turns_by_key,
            runs_by_key,
            stages_by_key,
            wu_by_key,
            attempts_by_dispatch,
        )
        events_by_stream.setdefault(skey, []).append((idx, ev))
        events_by_cell_id[(cid, ev["event_id"])] = (idx, ev)

    for skey, (wm_idx, last_seq) in wm_by_stream.items():
        s_events = events_by_stream.get(skey, [])
        if last_seq == 0:
            if s_events:
                raise ReaderError(
                    "stream_seq_gap",
                    f"manifest.stream_watermarks[{wm_idx}].last_seq",
                ) from None
            continue
        for exp_seq, (ev_idx, ev) in enumerate(s_events, start=1):
            if ev["seq"] != exp_seq or ev["seq"] > last_seq:
                raise ReaderError(
                    "stream_seq_gap", f"events[{ev_idx}].seq"
                ) from None
        if len(s_events) != last_seq:
            raise ReaderError(
                "stream_seq_gap",
                f"manifest.stream_watermarks[{wm_idx}].last_seq",
            ) from None

    _check_causal_dag(events, events_by_cell_id)


def _check_event_subject_and_dispatch(
    idx: int,
    ev: Mapping[str, Any],
    turns_by_key: Mapping[tuple[str, str], dict[str, Any]],
    runs_by_key: Mapping[tuple[str, str], dict[str, Any]],
    stages_by_key: Mapping[tuple[str, str, str], dict[str, Any]],
    wu_by_key: Mapping[tuple[str, str, str], dict[str, Any]],
    attempts_by_dispatch: Mapping[str, dict[str, Any]],
) -> None:
    cid = ev["cell_id"]
    rid = ev["run_id"]
    skind = ev["subject_kind"]
    sid = ev["subject_id"]
    if ev["event_type"] in ("cache_hit", "dedup_hit") and skind not in (
        "stage",
        "work_unit",
    ):
        raise ReaderError(
            "parent_mismatch", f"events[{idx}].subject_kind"
        ) from None
    if skind == "turn":
        if (cid, sid) not in turns_by_key:
            raise ReaderError(
                "orphan_record", f"events[{idx}].subject_id"
            ) from None
    elif skind == "run":
        if (cid, rid) not in runs_by_key:
            raise ReaderError(
                "orphan_record", f"events[{idx}].run_id"
            ) from None
    elif skind == "stage":
        if (cid, rid, sid) not in stages_by_key:
            raise ReaderError(
                "orphan_record", f"events[{idx}].subject_id"
            ) from None
    elif skind == "work_unit":
        if (cid, rid, sid) not in wu_by_key:
            raise ReaderError(
                "orphan_record", f"events[{idx}].subject_id"
            ) from None
    elif skind == "attempt":
        att = attempts_by_dispatch.get(sid)
        if att is None:
            raise ReaderError(
                "orphan_record", f"events[{idx}].subject_id"
            ) from None
        if att["cell_id"] != cid or att["run_id"] != rid:
            raise ReaderError(
                "parent_mismatch", f"events[{idx}].run_id"
            ) from None
        if ev["dispatch_id"] is not None and ev["dispatch_id"] != sid:
            raise ReaderError(
                "parent_mismatch", f"events[{idx}].dispatch_id"
            ) from None
        if ev["role_key"] is not None and ev["role_key"] != att["role_key"]:
            raise ReaderError(
                "parent_mismatch", f"events[{idx}].role_key"
            ) from None

    disp = ev["dispatch_id"]
    if disp is not None:
        att = attempts_by_dispatch.get(disp)
        if att is None:
            raise ReaderError(
                "orphan_record", f"events[{idx}].dispatch_id"
            ) from None
        if att["cell_id"] != cid or (
            rid is not None and att["run_id"] != rid
        ):
            raise ReaderError(
                "parent_mismatch", f"events[{idx}].dispatch_id"
            ) from None


def _check_causal_dag(
    events: list[dict[str, Any]],
    events_by_cell_id: Mapping[tuple[str, str], tuple[int, dict[str, Any]]],
) -> None:
    adj: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for idx, ev in enumerate(events):
        cid = ev["cell_id"]
        refs = ev["causal_refs"]
        if len(refs) != len(set(refs)):
            raise ReaderError(
                "duplicate_key", f"events[{idx}].causal_refs"
            ) from None
        targets: list[tuple[str, str]] = []
        for ref_id in refs:
            if ref_id == ev["event_id"]:
                raise ReaderError(
                    "causal_cycle", f"events[{idx}].causal_refs"
                ) from None
            ref_entry = events_by_cell_id.get((cid, ref_id))
            if ref_entry is None:
                raise ReaderError(
                    "orphan_record", f"events[{idx}].causal_refs"
                ) from None
            _, ref_ev = ref_entry
            if (
                ref_ev["producer_id"] == ev["producer_id"]
                and ref_ev["stream_id"] == ev["stream_id"]
                and ref_ev["seq"] >= ev["seq"]
            ):
                raise ReaderError(
                    "causal_order_violation", f"events[{idx}].causal_refs"
                ) from None
            targets.append((cid, ref_id))
        adj[(cid, ev["event_id"])] = targets

    state: dict[tuple[str, str], int] = {}
    for idx, ev in enumerate(events):
        start = (ev["cell_id"], ev["event_id"])
        if state.get(start, 0) != 0:
            continue
        stack: list[tuple[tuple[str, str], int]] = [(start, 0)]
        state[start] = 1
        while stack:
            node, pos = stack[-1]
            nbrs = adj[node]
            if pos < len(nbrs):
                stack[-1] = (node, pos + 1)
                nxt = nbrs[pos]
                nst = state.get(nxt, 0)
                if nst == 1:
                    err_idx = events_by_cell_id[node][0]
                    raise ReaderError(
                        "causal_cycle", f"events[{err_idx}].causal_refs"
                    ) from None
                if nst == 0:
                    state[nxt] = 1
                    stack.append((nxt, 0))
            else:
                state[node] = 2
                stack.pop()


def _check_stage_and_run_digests(
    runs: Sequence[Row],
    stages: Sequence[Row],
    work_units: Sequence[Row],
    attempts: Sequence[Row],
    events: Sequence[Row],
) -> None:
    for idx, st in enumerate(stages):
        tpls = st["prompt_templates"]
        if tpls is not None:
            try:
                exp_pd = c5_digests.prompt_templates_digest(tpls)
            except ValueError:
                raise ReaderError(
                    "invalid_format", f"stages[{idx}].prompt_templates"
                ) from None
            if len(tpls) > 0:
                if st["prompt_digest"] != exp_pd:
                    raise ReaderError(
                        "digest_mismatch", f"stages[{idx}].prompt_digest"
                    ) from None
            elif st["prompt_digest"] is not None and (
                st["prompt_digest"] != exp_pd
            ):
                raise ReaderError(
                    "digest_mismatch", f"stages[{idx}].prompt_digest"
                ) from None

    children_by_run: dict[tuple[str, str], list[Row]] = {}
    for collection in (stages, work_units, attempts):
        for row in collection:
            children_by_run.setdefault(
                (row["cell_id"], row["run_id"]), []
            ).append(row)
    for ev in events:
        if ev["run_id"] is not None:
            children_by_run.setdefault(
                (ev["cell_id"], ev["run_id"]), []
            ).append(ev)

    for idx, run in enumerate(runs):
        owned = children_by_run.get((run["cell_id"], run["run_id"]), [])
        try:
            calc_eff = c5_digests.effective_config_digest(run, owned)
        except ValueError:
            raise ReaderError(
                "digest_mismatch", f"runs[{idx}].effective_config_digest"
            ) from None
        if run["effective_config_digest"] != calc_eff:
            raise ReaderError(
                "digest_mismatch", f"runs[{idx}].effective_config_digest"
            ) from None
        try:
            calc_rcpt = c5_digests.run_receipt_digest(run, owned)
        except ValueError:
            raise ReaderError(
                "digest_mismatch", f"runs[{idx}].run_receipt_digest"
            ) from None
        if run["run_receipt_digest"] != calc_rcpt:
            raise ReaderError(
                "digest_mismatch", f"runs[{idx}].run_receipt_digest"
            ) from None


# ---------------------------------------------------------------------------
# Public API 2: read_batch
# ---------------------------------------------------------------------------


def read_batch(
    root: Path,
    registration: Row,
    assigned: Rows,
    *,
    max_file_bytes: int = 64 * 1024 * 1024,
) -> Pack:
    """Read, verify against external registration, and validate a C5 batch."""
    # Single bounded TOCTOU-safe read of all 8 files into memory
    raw_files = _read_pack_bytes(root, max_file_bytes=max_file_bytes)

    # Out-of-band registration check BEFORE trusting manifest.json content
    reg, raw_manifest_sha256 = _check_registration(
        registration, raw_files["manifest.json"]
    )

    # Step 1: Raw framing and strict JSON decoding (in-memory only)
    manifest_raw = raw_files["manifest.json"]
    if b"\r" in manifest_raw:
        raise ReaderError("invalid_format", "manifest") from None
    try:
        manifest_obj = audit_common.load_strict_json_bytes(manifest_raw)
    except audit_common.StrictJsonError:
        raise ReaderError("invalid_format", "manifest") from None
    if not isinstance(manifest_obj, dict):
        raise ReaderError("invalid_format", "manifest") from None

    tables: dict[str, list[dict[str, Any]]] = {}
    for tname, fname, _ in _TABLE_SPECS:
        tables[tname] = _parse_jsonl_bytes(raw_files[fname], tname)

    # Step 2: Record schema & single-record invariants
    manifest = _validate_model(manifest_obj, "BatchManifestV1", "manifest")
    for fld in (
        "experiment_id",
        "batch_id",
        "observation_id",
        "batch_revision",
    ):
        if manifest[fld] != reg[fld]:
            raise ReaderError(
                "registration_mismatch", f"manifest.{fld}"
            ) from None

    for tname, _, model_name in _TABLE_SPECS:
        for idx, row in enumerate(tables[tname]):
            _validate_model(row, model_name, f"{tname}[{idx}]")

    # Step 3: Experiment ownership
    exp_id = manifest["experiment_id"]
    for tname, _, _ in _TABLE_SPECS:
        for idx, row in enumerate(tables[tname]):
            if row["experiment_id"] != exp_id:
                raise ReaderError(
                    "parent_mismatch", f"{tname}[{idx}].experiment_id"
                ) from None

    # Step 4: Assigned cell IDs
    assigned_ids = _check_assigned(assigned)

    # Step 5: Canonical ordering and unique keys
    _check_ordering_and_uniqueness(tables)

    # Step 6: Assigned set and revision metadata
    assigned_set = set(assigned_ids)
    scenario_cells = {r["cell_id"] for r in tables["scenarios"]}
    if scenario_cells != assigned_set:
        raise ReaderError("assigned_cell_mismatch", "scenarios") from None
    if manifest["assigned_cell_count"] != len(assigned_set):
        raise ReaderError(
            "assigned_cell_mismatch", "manifest.assigned_cell_count"
        ) from None
    if manifest["assigned_cell_set_digest"] != (
        c5_digests.assigned_cell_set_digest(assigned_ids)
    ):
        raise ReaderError(
            "digest_mismatch", "manifest.assigned_cell_set_digest"
        ) from None
    if manifest["batch_revision"] > 1:
        prev_cid: str | None = None
        for idx, cid in enumerate(manifest["changed_cell_ids"]):
            if prev_cid is not None:
                if cid == prev_cid:
                    raise ReaderError(
                        "duplicate_key", f"manifest.changed_cell_ids[{idx}]"
                    ) from None
                if cid < prev_cid:
                    raise ReaderError(
                        "unsorted_records", f"manifest.changed_cell_ids[{idx}]"
                    ) from None
            prev_cid = cid
            if cid not in assigned_set:
                raise ReaderError(
                    "assigned_cell_mismatch",
                    f"manifest.changed_cell_ids[{idx}]",
                ) from None

    # Step 7: Parent chain and non-event DAGs
    (
        scenarios_by_cell,
        turns_by_key,
        runs_by_key,
        stages_by_key,
        wu_by_key,
        attempts_by_dispatch,
    ) = _check_parent_chain_and_dags(tables)

    # Step 8: Streams, watermarks, and causal DAG
    _check_streams_and_causal_dag(
        manifest,
        tables["events"],
        scenarios_by_cell,
        turns_by_key,
        runs_by_key,
        stages_by_key,
        wu_by_key,
        attempts_by_dispatch,
    )

    # Step 9: Stage prompt & run digests
    _check_stage_and_run_digests(
        tables["runs"],
        tables["stages"],
        tables["work_units"],
        tables["attempts"],
        tables["events"],
    )

    # Step 10: Manifest file integrity and exact canonical raw bytes
    manifest_body = (
        manifest_raw[:-1] if manifest_raw.endswith(b"\n") else manifest_raw
    )
    if manifest_body != audit_common.canonical_json_bytes(manifest_obj):
        raise ReaderError("non_canonical_bytes", "manifest") from None

    rows_by_file = {fname: tables[tname] for tname, fname, _ in _TABLE_SPECS}
    for idx, fentry in enumerate(manifest["files"]):
        if fentry["path"] != PACK_JSONL_FILES[idx]:
            raise ReaderError(
                "unsorted_records", f"manifest.files[{idx}].path"
            ) from None
        fname = fentry["path"]
        raw = raw_files[fname]
        rows = rows_by_file[fname]
        if fentry["row_count"] != len(rows):
            raise ReaderError(
                "file_integrity_mismatch", f"manifest.files[{idx}].row_count"
            ) from None
        if fentry["byte_length"] != len(raw):
            raise ReaderError(
                "file_integrity_mismatch", f"manifest.files[{idx}].byte_length"
            ) from None
        if fentry["sha256"] != audit_common.sha256_bytes(raw):
            raise ReaderError(
                "digest_mismatch", f"manifest.files[{idx}].sha256"
            ) from None
        if raw != c5_digests.canonical_jsonl_bytes(rows):
            raise ReaderError(
                "non_canonical_bytes", f"manifest.files[{idx}]"
            ) from None

    return Pack(
        manifest=_freeze(manifest),
        scenarios=tuple(_freeze(r) for r in tables["scenarios"]),
        turns=tuple(_freeze(r) for r in tables["turns"]),
        runs=tuple(_freeze(r) for r in tables["runs"]),
        stages=tuple(_freeze(r) for r in tables["stages"]),
        work_units=tuple(_freeze(r) for r in tables["work_units"]),
        attempts=tuple(_freeze(r) for r in tables["attempts"]),
        events=tuple(_freeze(r) for r in tables["events"]),
        raw_manifest_sha256=raw_manifest_sha256,
    )


# ---------------------------------------------------------------------------
# Public API 3: verify_receipts
# ---------------------------------------------------------------------------


def _resolve_output_attestation(
    attested: Mapping[str, str],
    cid: str,
    rid: str,
    output_ref: str | None,
    idx: int,
) -> str | None:
    keys = [f"{cid}:{rid}:output"]
    if output_ref is not None and output_ref not in keys:
        keys.append(output_ref)
    matched = [attested[k] for k in keys if k in attested]
    if len(set(matched)) > 1:
        raise ReaderError(
            "digest_mismatch", f"runs[{idx}].output_digest"
        ) from None
    return matched[0] if matched else None


def verify_receipts(
    pack: Pack, *, attested_digests: Mapping[str, str] | None = None
) -> Rows:
    """Independently verify run receipts and material/evidence status."""
    if not isinstance(pack, Pack):
        raise ReaderError("invalid_format", "pack") from None

    attested: dict[str, str] = {}
    if attested_digests is not None:
        if not isinstance(attested_digests, Mapping):
            raise ReaderError("invalid_format", "attested_digests") from None
        for key, digest in attested_digests.items():
            if (
                not isinstance(key, str)
                or not key
                or not isinstance(digest, str)
                or not _SHA256_RE.fullmatch(digest)
            ):
                raise ReaderError(
                    "invalid_format", "attested_digests"
                ) from None
            attested[key] = digest

    scenarios_by_cell = {sc["cell_id"]: sc for sc in pack.scenarios}
    for idx, run in enumerate(pack.runs):
        if run["cell_id"] not in scenarios_by_cell:
            raise ReaderError(
                "orphan_record", f"runs[{idx}].cell_id"
            ) from None

    _check_stage_and_run_digests(
        pack.runs, pack.stages, pack.work_units, pack.attempts, pack.events
    )

    missing_by_run: dict[tuple[str, str], set[str]] = {}
    for run in pack.runs:
        missing_by_run[(run["cell_id"], run["run_id"])] = set(
            run["missing_evidence_reasons"]
        )
    for st in pack.stages:
        key = (st["cell_id"], st["run_id"])
        if key in missing_by_run:
            missing_by_run[key].update(st["missing_evidence_reasons"])
    for wu in pack.work_units:
        key = (wu["cell_id"], wu["run_id"])
        if key in missing_by_run:
            missing_by_run[key].update(wu["missing_evidence_reasons"])
    for att in pack.attempts:
        key = (att["cell_id"], att["run_id"])
        if key in missing_by_run:
            missing_by_run[key].update(att["missing_evidence_reasons"])
            gp = att["generation_params"]
            if gp is not None:
                missing_by_run[key].update(gp["missing_evidence_reasons"])

    runs_by_cell: dict[str, list[tuple[int, Row]]] = {}
    for idx, run in enumerate(pack.runs):
        runs_by_cell.setdefault(run["cell_id"], []).append((idx, run))

    results: list[Row] = []
    for sc in pack.scenarios:
        cid = sc["cell_id"]
        cell_runs = runs_by_cell.get(cid, [])
        if not cell_runs:
            if sc["progress_state"] == "not_run":
                results.append(
                    _freeze(
                        {
                            "cell_id": cid,
                            "run_id": None,
                            "effective_config_digest": None,
                            "run_receipt_digest": None,
                            "receipt_verified": False,
                            "material_verification": "not_run",
                            "evidence_status": "not_run",
                            "missing_evidence_reasons": (),
                            "observation_mode": None,
                        }
                    )
                )
            else:
                results.append(
                    _freeze(
                        {
                            "cell_id": cid,
                            "run_id": None,
                            "effective_config_digest": None,
                            "run_receipt_digest": None,
                            "receipt_verified": False,
                            "material_verification": "unverified",
                            "evidence_status": "unmatched",
                            "missing_evidence_reasons": (),
                            "observation_mode": None,
                        }
                    )
                )
            continue

        for idx, run in cell_runs:
            rid = run["run_id"]
            in_att = attested.get(f"{cid}:{rid}:input")
            if in_att is not None and in_att != run["input_digest"]:
                raise ReaderError(
                    "digest_mismatch", f"runs[{idx}].input_digest"
                ) from None

            out_att = _resolve_output_attestation(
                attested, cid, rid, run["output_ref"], idx
            )
            if run["output_digest"] is None:
                if out_att is not None:
                    raise ReaderError(
                        "digest_mismatch", f"runs[{idx}].output_digest"
                    ) from None
                output_ok = (
                    run["output_ref"] is None
                    and run["output_revision"] is None
                )
            else:
                if out_att is not None and out_att != run["output_digest"]:
                    raise ReaderError(
                        "digest_mismatch", f"runs[{idx}].output_digest"
                    ) from None
                output_ok = out_att is not None

            input_ok = in_att is not None
            mat_ver = "verified" if (input_ok and output_ok) else "unverified"

            miss_reasons = tuple(sorted(missing_by_run[(cid, rid)]))
            if miss_reasons:
                ev_status = "missing_evidence"
            elif (
                mat_ver == "verified"
                and run["observation_mode"] == "observed"
                and not run["non_attributable_reasons"]
            ):
                ev_status = "verified"
            else:
                ev_status = "unverified"

            results.append(
                _freeze(
                    {
                        "cell_id": cid,
                        "run_id": rid,
                        "effective_config_digest": run[
                            "effective_config_digest"
                        ],
                        "run_receipt_digest": run["run_receipt_digest"],
                        "receipt_verified": True,
                        "material_verification": mat_ver,
                        "evidence_status": ev_status,
                        "missing_evidence_reasons": miss_reasons,
                        "observation_mode": run["observation_mode"],
                    }
                )
            )
    return tuple(results)


# ---------------------------------------------------------------------------
# Public API 4: validate_pack & read_and_audit_batch (Task 22 integration)
# ---------------------------------------------------------------------------


def _thaw_value(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ReaderError("invalid_format", path) from None
        return value
    if isinstance(value, str):
        try:
            value.encode("utf-8", "strict")
        except UnicodeEncodeError:
            raise ReaderError("invalid_format", path) from None
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ReaderError("invalid_format", path) from None
            try:
                k.encode("utf-8", "strict")
            except UnicodeEncodeError:
                raise ReaderError("invalid_format", path) from None
            out[k] = _thaw_value(v, _join(path, _safe_key(k)))
        return out
    if isinstance(value, (list, tuple)):
        return [
            _thaw_value(item, f"{path}[{idx}]")
            for idx, item in enumerate(value)
        ]
    raise ReaderError("invalid_format", path) from None


def validate_pack(pack: Pack) -> str:
    """Validate an in-memory Pack against all C5 schema & graph invariants.

    Returns the verified canonical manifest SHA-256 hex digest.
    """
    if not isinstance(pack, Pack):
        raise ReaderError("invalid_format", "pack") from None

    manifest_obj = _thaw_value(pack.manifest, "manifest")
    manifest = _validate_model(manifest_obj, "BatchManifestV1", "manifest")

    tables: dict[str, list[dict[str, Any]]] = {}
    for tname, _, model_name in _TABLE_SPECS:
        raw_seq = getattr(pack, tname, None)
        if isinstance(raw_seq, (str, bytes, bytearray)) or not isinstance(
            raw_seq, Sequence
        ):
            raise ReaderError("invalid_format", tname) from None
        rows_list: list[dict[str, Any]] = []
        for idx, row in enumerate(raw_seq):
            row_path = f"{tname}[{idx}]"
            thawed = _thaw_value(row, row_path)
            if not isinstance(thawed, dict):
                raise ReaderError("invalid_format", row_path) from None
            _validate_model(thawed, model_name, row_path)
            rows_list.append(thawed)
        tables[tname] = rows_list

    exp_id = manifest["experiment_id"]
    for tname, _, _ in _TABLE_SPECS:
        for idx, row in enumerate(tables[tname]):
            if row["experiment_id"] != exp_id:
                raise ReaderError(
                    "parent_mismatch", f"{tname}[{idx}].experiment_id"
                ) from None

    _check_ordering_and_uniqueness(tables)

    scenario_cells = [r["cell_id"] for r in tables["scenarios"]]
    assigned_set = set(scenario_cells)
    if manifest["assigned_cell_count"] != len(assigned_set):
        raise ReaderError(
            "assigned_cell_mismatch", "manifest.assigned_cell_count"
        ) from None
    if manifest["assigned_cell_set_digest"] != (
        c5_digests.assigned_cell_set_digest(scenario_cells)
    ):
        raise ReaderError(
            "digest_mismatch", "manifest.assigned_cell_set_digest"
        ) from None
    if manifest["batch_revision"] > 1:
        prev_cid: str | None = None
        for idx, cid in enumerate(manifest["changed_cell_ids"]):
            if prev_cid is not None:
                if cid == prev_cid:
                    raise ReaderError(
                        "duplicate_key", f"manifest.changed_cell_ids[{idx}]"
                    ) from None
                if cid < prev_cid:
                    raise ReaderError(
                        "unsorted_records", f"manifest.changed_cell_ids[{idx}]"
                    ) from None
            prev_cid = cid
            if cid not in assigned_set:
                raise ReaderError(
                    "assigned_cell_mismatch",
                    f"manifest.changed_cell_ids[{idx}]",
                ) from None

    (
        scenarios_by_cell,
        turns_by_key,
        runs_by_key,
        stages_by_key,
        wu_by_key,
        attempts_by_dispatch,
    ) = _check_parent_chain_and_dags(tables)

    _check_streams_and_causal_dag(
        manifest,
        tables["events"],
        scenarios_by_cell,
        turns_by_key,
        runs_by_key,
        stages_by_key,
        wu_by_key,
        attempts_by_dispatch,
    )

    _check_stage_and_run_digests(
        tables["runs"],
        tables["stages"],
        tables["work_units"],
        tables["attempts"],
        tables["events"],
    )

    rows_by_file = {fname: tables[tname] for tname, fname, _ in _TABLE_SPECS}
    for idx, fentry in enumerate(manifest["files"]):
        if fentry["path"] != PACK_JSONL_FILES[idx]:
            raise ReaderError(
                "unsorted_records", f"manifest.files[{idx}].path"
            ) from None
        fname = fentry["path"]
        rows = rows_by_file[fname]
        raw = c5_digests.canonical_jsonl_bytes(rows)
        if fentry["row_count"] != len(rows):
            raise ReaderError(
                "file_integrity_mismatch", f"manifest.files[{idx}].row_count"
            ) from None
        if fentry["byte_length"] != len(raw):
            raise ReaderError(
                "file_integrity_mismatch", f"manifest.files[{idx}].byte_length"
            ) from None
        if fentry["sha256"] != audit_common.sha256_bytes(raw):
            raise ReaderError(
                "digest_mismatch", f"manifest.files[{idx}].sha256"
            ) from None

    canon_manifest = audit_common.canonical_json_bytes(manifest_obj)
    sha_nl = audit_common.sha256_bytes(canon_manifest + b"\n")
    sha_plain = audit_common.sha256_bytes(canon_manifest)
    raw_sha = pack.raw_manifest_sha256
    if raw_sha == "":
        return sha_nl
    if not isinstance(raw_sha, str) or not _SHA256_RE.fullmatch(raw_sha):
        raise ReaderError("invalid_format", "pack.raw_manifest_sha256") from (
            None
        )
    if raw_sha not in (sha_nl, sha_plain):
        raise ReaderError(
            "digest_mismatch", "pack.raw_manifest_sha256"
        ) from None
    return raw_sha


def read_and_audit_batch(
    root: Path,
    registration: Row,
    assigned: Rows,
    witness: Row,
    attestations: Rows = (),
    *,
    max_file_bytes: int = 64 * 1024 * 1024,
) -> Any:
    """Read a C5 batch from disk and audit it against independent evidence."""
    from scripts import c5_audit

    pack = read_batch(
        root, registration, assigned, max_file_bytes=max_file_bytes
    )
    return c5_audit.audit_batch(pack, witness, attestations)
