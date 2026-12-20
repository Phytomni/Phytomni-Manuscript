"""Manuscript C5 blind pause scope, comparison closure, and release gate.

Strictly stdlib-only (plus ``scripts.audit_common`` and ``scripts.c5_plan``)
so the module imports cleanly under ``python -S`` without third-party or Bot
dependencies. Computes transitive comparison-graph pause closures from frozen
plans, expands unclear boundaries to shared-dependency batches (or halts the
full experiment when undeterminable), preserves pre-notice execution records
as ``pending_audit`` without voiding, emits strictly blind per-executor pause
directives, and gates release of proved-unrelated cells on stop-watermark
acknowledgements and monotonic decision versions.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
import math
from pathlib import Path
import re
import sys
from types import MappingProxyType
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import c5_plan

Row = Mapping[str, Any]
Rows = tuple[Row, ...]

SCHEMA_VERSION = 1
PAUSE_PROTOCOL_VERSION = "c5-pause-v1"

ALLOWED_EXECUTORS: frozenset[str] = c5_plan.ALLOWED_EXECUTORS
ALLOWED_SCOPE_MODES: frozenset[str] = frozenset(
    {
        "comparison_closure",
        "shared_dependency_batches",
        "full_experiment",
    }
)
_DRIFT_TRIGGER_KINDS: frozenset[str] = frozenset(
    {
        "dependency_drift",
        "deployment_drift",
        "workflow_drift",
        "template_drift",
        "retrieval_drift",
        "data_snapshot_drift",
        "tool_policy_drift",
    }
)
ALLOWED_TRIGGER_KINDS: frozenset[str] = _DRIFT_TRIGGER_KINDS | frozenset(
    {
        "budget_unknown",
        "unclear_boundary",
        "unknown_scope",
        "global_integrity_failure",
    }
)

FORBIDDEN_BLIND_KEYS: frozenset[str] = (
    c5_plan.FORBIDDEN_PROJECTION_KEYS
    | frozenset(
        {
            "allowed_changed_fields",
            "answer_key",
            "arm_labels",
            "arm_mapping",
            "blind_id",
            "blind_ids",
            "blind_map",
            "blind_mapping",
            "comparison_audit",
            "comparison_ids",
            "comparison_reasons",
            "comparison_records",
            "correct_answer",
            "expected_direction",
            "non_target_constraints",
            "pair_id",
            "pair_ids",
            "pairs",
            "partner_cell_ids",
            "partner_cells",
            "partners",
            "peer_cell_id",
            "peer_cell_ids",
            "private_tokens",
            "target_factor",
        }
    )
)

_BLOCKING_REASON_CODES: frozenset[str] = frozenset(
    {
        "conflicting_executor_ack",
        "experiment_mismatch",
        "full_experiment_halted",
        "holder_unreachable",
        "in_flight_unreconciled",
        "missing_executor_ack",
        "missing_permit_watermark",
        "no_unrelated_cells",
        "no_unrelated_cells_in_partition",
        "pause_not_confirmed",
        "pause_scope_incomplete",
        "plan_digest_mismatch",
        "scope_digest_mismatch",
        "stale_ack_decision_version",
        "stale_release_decision",
        "superseded_by_newer_pause",
        "watermark_generation_mismatch",
    }
)
_FIXED_DIGEST_FIELDS: frozenset[str] = frozenset(
    {
        "ack_digest",
        "decision_digest",
        "directive_digest",
        "plan_digest",
        "scope_digest",
    }
)
_FIXED_TS_FIELDS: frozenset[str] = frozenset(
    {"ack_ts", "executed_ts", "last_trusted_point", "recorded_ts"}
)
_FIXED_PROTOCOL_ENUM_FIELDS: frozenset[str] = frozenset(
    {
        "blocking_reasons",
        "directive_kind",
        "executor_repo",
        "missing_executors",
        "pause_protocol_version",
        "precautionary_paused_executors",
        "reason_code",
        "reporter_executor",
        "scope_mode",
        "trigger_kind",
    }
)
_FIXED_PROTOCOL_CONSTANTS: frozenset[str] = (
    frozenset(
        {
            PAUSE_PROTOCOL_VERSION,
            "hold",
            "pause",
            "release",
            "unclear_boundary_shared_batches",
            "unknown_scope_full_halt",
        }
    )
    | ALLOWED_EXECUTORS
    | ALLOWED_SCOPE_MODES
    | ALLOWED_TRIGGER_KINDS
    | _BLOCKING_REASON_CODES
)
_VALIDATED_PLAN_ID_FIELDS: frozenset[str] = frozenset(
    {
        "affected_batches",
        "cell_id",
        "experiment_id",
        "paused_cells",
        "released_cells",
        "reported_cells",
        "shared_dependency_batches",
        "still_paused_cells",
    }
)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$", re.ASCII)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$", re.ASCII)
_TS_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$",
    re.ASCII,
)

_ALERT_REQUIRED_KEYS: frozenset[str] = frozenset(
    {"experiment_id", "alert_id", "decision_version", "trigger_kind"}
)
_ALERT_OPTIONAL_KEYS: frozenset[str] = frozenset(
    {
        "plan_digest",
        "prior_decision_version",
        "reporter_executor",
        "dependency_ref",
        "expected_version",
        "observed_version",
        "last_trusted_point",
        "boundary_clear",
        "scope_determinable",
        "reported_cells",
        "shared_dependency_batches",
        "precautionary_paused_executors",
        "cell_observations",
    }
)
_CELL_OBS_REQUIRED_KEYS: frozenset[str] = frozenset({"cell_id"})
_CELL_OBS_OPTIONAL_KEYS: frozenset[str] = frozenset(
    {
        "dependency_refs",
        "observed_version",
        "verified_synchronous",
        "version_indistinguishable",
        "executed",
        "executed_ts",
        "run_id",
        "in_flight",
    }
)
_WATERMARK_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "authority_generation",
        "issued_permit_count",
        "last_dispatch_id",
        "unresolved_permit_count",
        "recorded_ts",
    }
)
_ACK_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "pause_protocol_version",
        "experiment_id",
        "plan_digest",
        "executor_repo",
        "holder_ref",
        "authority_generation",
        "decision_version",
        "scope_digest",
        "paused_confirmed",
        "pause_all_applied",
        "paused_cells",
        "holder_reachable",
        "last_permit_watermark",
        "in_flight_reconciled",
        "unresolved_in_flight_count",
    }
)
_ACK_OPTIONAL_KEYS: frozenset[str] = frozenset(
    {"current_decision_version", "ack_digest", "ack_ts"}
)
_DECISION_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "pause_protocol_version",
        "experiment_id",
        "plan_digest",
        "alert_id",
        "decision_version",
        "scope_mode",
        "pause_all",
        "required_executors",
        "paused_cells",
        "unrelated_cells",
        "cell_executors",
        "scope_digest",
    }
)
_DECISION_OPTIONAL_KEYS: frozenset[str] = frozenset(
    {
        "dependency_ref",
        "expected_version",
        "observed_version",
        "last_trusted_point",
        "trusted_retained_cells",
        "pending_audit_cells",
        "comparison_records",
        "directives",
        "decision_digest",
        "active_pause_version",
        "latest_decision_version",
        "private_tokens",
    }
)
_KNOWN_SAFE_BLIND_KEYS: frozenset[str] = (
    _ALERT_REQUIRED_KEYS
    | _ALERT_OPTIONAL_KEYS
    | _CELL_OBS_REQUIRED_KEYS
    | _CELL_OBS_OPTIONAL_KEYS
    | _WATERMARK_REQUIRED_KEYS
    | _ACK_REQUIRED_KEYS
    | _ACK_OPTIONAL_KEYS
    | frozenset(
        {
            "affected_batch_count",
            "affected_batches",
            "blocking_reasons",
            "directive_digest",
            "directive_kind",
            "missing_executors",
            "pause_all",
            "pause_decision_version",
            "paused_cell_count",
            "reason_code",
            "release_allowed",
            "released_cells",
            "resumable",
            "scope_mode",
            "scope_summary",
            "still_paused_cells",
            "total_paused_cell_count",
        }
    )
)


class PauseContractError(ValueError):
    """Sanitized pause-protocol error exposing only safe code and path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


def _freeze(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PauseContractError("invalid_type", "$") from None
        return value
    if isinstance(value, str):
        try:
            value.encode("utf-8", "strict")
        except UnicodeEncodeError:
            raise PauseContractError("invalid_string", "$") from None
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise PauseContractError("invalid_type", "$") from None
            try:
                key.encode("utf-8", "strict")
            except UnicodeEncodeError:
                raise PauseContractError("invalid_string", "$") from None
            out[key] = _freeze(item)
        return MappingProxyType(out)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    raise PauseContractError("invalid_type", "$") from None


def _to_plain(value: Any, path: str = "$") -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PauseContractError("invalid_type", path) from None
        return value
    if isinstance(value, str):
        return _req_str(value, path)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            clean_key = _req_str(key, path)
            out[clean_key] = _to_plain(item, path)
        return out
    if isinstance(value, (list, tuple)):
        return [_to_plain(item, path) for item in value]
    raise PauseContractError("invalid_type", path) from None


def _req_map(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(
        isinstance(k, str) for k in value
    ):
        raise PauseContractError("invalid_type", path) from None
    return value


def _closed(
    obj: Any,
    required: frozenset[str],
    path: str,
    *,
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    mapping = _req_map(obj, path)
    keys = set(mapping)
    if keys - (required | optional):
        raise PauseContractError("unexpected_field", path) from None
    missing = sorted(required - keys)
    if missing:
        raise PauseContractError(
            "missing_field", f"{path}.{missing[0]}"
        ) from None
    return mapping


def _req_seq(
    value: Any, path: str, *, non_empty: bool = False
) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, (list, tuple)
    ):
        raise PauseContractError("invalid_type", path) from None
    if non_empty and not value:
        raise PauseContractError("empty_collection", path) from None
    return value


def _req_int(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PauseContractError("invalid_type", path) from None
    if value < minimum:
        raise PauseContractError("invalid_value", path) from None
    return value


def _req_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise PauseContractError("invalid_type", path) from None
    return value


def _req_str(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise PauseContractError("invalid_type", path) from None
    try:
        value.encode("utf-8", "strict")
    except UnicodeEncodeError:
        raise PauseContractError("invalid_string", path) from None
    return value


def _req_non_empty_str(value: Any, path: str) -> str:
    text = _req_str(value, path)
    if not text.strip():
        raise PauseContractError("invalid_value", path) from None
    return text


def _opt_non_empty_str(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_non_empty_str(value, path)


def _req_id(value: Any, path: str) -> str:
    text = _req_str(value, path)
    if not _ID_RE.fullmatch(text):
        raise PauseContractError("invalid_id", path) from None
    return text


def _opt_id(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_id(value, path)


def _req_sha256(value: Any, path: str) -> str:
    text = _req_str(value, path)
    if not _SHA256_RE.fullmatch(text):
        raise PauseContractError("invalid_sha256", path) from None
    return text


def _req_ts(value: Any, path: str) -> tuple[str, datetime]:
    text = _req_str(value, path)
    if not _TS_RE.fullmatch(text):
        raise PauseContractError("invalid_timestamp", path) from None
    try:
        parsed = datetime.fromisoformat(f"{text[:-1]}+00:00")
    except ValueError:
        raise PauseContractError("invalid_timestamp", path) from None
    return text, parsed


def _opt_ts(value: Any, path: str) -> tuple[str | None, datetime | None]:
    if value is None:
        return None, None
    return _req_ts(value, path)


def _req_enum(
    value: Any, allowed: frozenset[str], code: str, path: str
) -> str:
    text = _req_str(value, path)
    if text not in allowed:
        raise PauseContractError(code, path) from None
    return text


def _req_schema_and_protocol(mapping: Mapping[str, Any], path: str) -> None:
    ver = _req_int(mapping["schema_version"], f"{path}.schema_version")
    if ver != SCHEMA_VERSION:
        raise PauseContractError(
            "invalid_schema_version", f"{path}.schema_version"
        ) from None
    proto = _req_str(
        mapping["pause_protocol_version"], f"{path}.pause_protocol_version"
    )
    if proto != PAUSE_PROTOCOL_VERSION:
        raise PauseContractError(
            "invalid_protocol_version", f"{path}.pause_protocol_version"
        ) from None


def assert_blind_payload(
    payload: Any,
    *,
    forbidden_tokens: Collection[str] = (),
    path: str = "payload",
) -> None:
    """Recursively verify zero blind-key or private-token leakage."""
    norm_tokens = tuple(
        tok.lower() for tok in forbidden_tokens if isinstance(tok, str) and tok
    )
    norm_token_set = frozenset(norm_tokens)
    stack: list[tuple[Any, str | None]] = [(payload, None)]
    while stack:
        node, field_name = stack.pop()
        if isinstance(node, Mapping):
            for key, value in node.items():
                if not isinstance(key, str):
                    raise PauseContractError("invalid_type", path) from None
                _req_str(key, path)
                low_key = key.lower()
                if low_key in FORBIDDEN_BLIND_KEYS:
                    raise PauseContractError(
                        "forbidden_blind_field", path
                    ) from None
                if norm_tokens and key not in _KNOWN_SAFE_BLIND_KEYS:
                    for tok in norm_tokens:
                        if tok in low_key:
                            raise PauseContractError(
                                "forbidden_blind_value", path
                            ) from None
                stack.append((value, key))
        elif isinstance(node, (list, tuple)):
            for item in node:
                stack.append((item, field_name))
        elif isinstance(node, str):
            _req_str(node, path)
            if not norm_tokens:
                continue
            if field_name in _FIXED_DIGEST_FIELDS and _SHA256_RE.fullmatch(
                node
            ):
                continue
            if (
                field_name in _FIXED_PROTOCOL_ENUM_FIELDS
                and node in _FIXED_PROTOCOL_CONSTANTS
            ):
                continue
            if field_name in _FIXED_TS_FIELDS and _TS_RE.fullmatch(node):
                continue
            low = node.lower()
            if field_name in _VALIDATED_PLAN_ID_FIELDS:
                if low in norm_token_set:
                    raise PauseContractError(
                        "forbidden_blind_value", path
                    ) from None
                continue
            for tok in norm_tokens:
                if tok in low:
                    raise PauseContractError(
                        "forbidden_blind_value", path
                    ) from None


def _extract_nested_strings(node: Any) -> list[str]:
    out: list[str] = []
    stack: list[Any] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            cleaned = cur.strip()
            if cleaned:
                out.append(cleaned)
        elif isinstance(cur, Mapping):
            stack.extend(cur.values())
        elif isinstance(cur, (list, tuple)):
            stack.extend(cur)
    return out


def _collect_plan_private_tokens(frozen_plan: Row) -> frozenset[str]:
    public_ids: set[str] = {
        str(frozen_plan["experiment_id"]),
        str(frozen_plan["plan_version"]),
        str(frozen_plan["plan_protocol_version"]),
        str(frozen_plan["retry_and_output_rules"]["canonical_output_role"]),
    }
    public_ids.update(str(b) for b in frozen_plan["batches"])
    public_ids.update(ALLOWED_EXECUTORS)
    for arm in frozen_plan["arms"]:
        for key in (
            "arm_id",
            "requested_config",
            "workflow_profile",
            "model_profile",
            "intervention_scope",
            "evidence_mode",
            "execution_mode",
            "entry_mode",
            "randomness_protocol",
        ):
            public_ids.add(str(arm[key]))
        if arm["stage_key"] is not None:
            public_ids.add(str(arm["stage_key"]))
    for sc in frozen_plan["scenarios"]:
        for key in (
            "scenario_id",
            "question_id",
            "input_source_stratum",
            "initial_goal_id",
            "initial_goal_digest",
        ):
            public_ids.add(str(sc[key]))
        if sc["script_digest"] is not None:
            public_ids.add(str(sc["script_digest"]))
        public_ids.update(str(ref) for ref in sc["material_refs"])
    for cell in frozen_plan["cells"]:
        for key in (
            "cell_id",
            "scenario_id",
            "replicate_id",
            "arm_id",
            "cohort_tier",
            "batch_id",
            "executor_repo",
        ):
            public_ids.add(str(cell[key]))
        if cell["sampling_rule_id"] is not None:
            public_ids.add(str(cell["sampling_rule_id"]))
    public_lower = {p.lower() for p in public_ids}

    tokens: set[str] = set()
    for cmp_row in frozen_plan["comparisons"]:
        cid = str(cmp_row["comparison_id"])
        if cid.lower() not in public_lower:
            tokens.add(cid)
    for arm in frozen_plan["arms"]:
        label = str(arm["arm_label_private"])
        if label.lower() not in public_lower:
            tokens.add(label)
    for sc in frozen_plan["scenarios"]:
        for text in _extract_nested_strings(sc["reviewers"]):
            if text.lower() not in public_lower:
                tokens.add(text)
        for text in _extract_nested_strings(sc["gold"]):
            if text.lower() not in public_lower:
                tokens.add(text)
    return frozenset(tokens)


def _validate_id_list(
    raw: Any,
    path: str,
    *,
    allowed: Collection[str] | None = None,
    unknown_code: str = "unknown_id",
) -> tuple[str, ...]:
    seq = _req_seq(raw, path)
    seen: set[str] = set()
    for item in seq:
        val = _req_id(item, path)
        if allowed is not None and val not in allowed:
            raise PauseContractError(unknown_code, path) from None
        seen.add(val)
    return tuple(sorted(seen))


def _validate_alert(
    raw_alert: Row,
    frozen_plan: Row,
    cells_by_id: Mapping[str, Row],
    batch_set: frozenset[str],
    private_tokens: frozenset[str],
) -> dict[str, Any]:
    assert_blind_payload(
        raw_alert, forbidden_tokens=private_tokens, path="alert"
    )
    m = _closed(
        raw_alert, _ALERT_REQUIRED_KEYS, "alert", optional=_ALERT_OPTIONAL_KEYS
    )
    exp_id = _req_id(m["experiment_id"], "alert.experiment_id")
    if exp_id != frozen_plan["experiment_id"]:
        raise PauseContractError(
            "experiment_mismatch", "alert.experiment_id"
        ) from None
    if "plan_digest" in m and m["plan_digest"] is not None:
        pd = _req_sha256(m["plan_digest"], "alert.plan_digest")
        if pd != frozen_plan["plan_digest"]:
            raise PauseContractError(
                "plan_digest_mismatch", "alert.plan_digest"
            ) from None

    alert_id = _req_id(m["alert_id"], "alert.alert_id")
    dec_ver = _req_int(
        m["decision_version"], "alert.decision_version", minimum=1
    )
    prior_ver = m.get("prior_decision_version")
    if prior_ver is not None:
        p_int = _req_int(
            prior_ver, "alert.prior_decision_version", minimum=0
        )
        if dec_ver <= p_int:
            raise PauseContractError(
                "non_monotonic_decision_version", "alert.decision_version"
            ) from None

    trigger_kind = _req_enum(
        m["trigger_kind"],
        ALLOWED_TRIGGER_KINDS,
        "invalid_trigger_kind",
        "alert.trigger_kind",
    )
    reporter = m.get("reporter_executor")
    if reporter is not None:
        reporter = _req_enum(
            reporter,
            ALLOWED_EXECUTORS,
            "invalid_executor",
            "alert.reporter_executor",
        )
    dep_ref = _opt_id(m.get("dependency_ref"), "alert.dependency_ref")
    expected_version = _opt_non_empty_str(
        m.get("expected_version"), "alert.expected_version"
    )
    observed_version = _opt_non_empty_str(
        m.get("observed_version"), "alert.observed_version"
    )
    ltp_str, ltp_dt = _opt_ts(
        m.get("last_trusted_point"), "alert.last_trusted_point"
    )
    boundary_clear = _req_bool(
        m.get("boundary_clear", True), "alert.boundary_clear"
    )
    scope_determinable = _req_bool(
        m.get("scope_determinable", True), "alert.scope_determinable"
    )
    reported_cells = _validate_id_list(
        m.get("reported_cells", ()),
        "alert.reported_cells",
        allowed=cells_by_id,
        unknown_code="unknown_cell_id",
    )
    shared_dep_batches = _validate_id_list(
        m.get("shared_dependency_batches", ()),
        "alert.shared_dependency_batches",
        allowed=batch_set,
        unknown_code="unknown_batch_id",
    )
    precautionary_raw = _req_seq(
        m.get("precautionary_paused_executors", ()),
        "alert.precautionary_paused_executors",
    )
    precautionary_execs = tuple(
        sorted(
            {
                _req_enum(
                    ex,
                    ALLOWED_EXECUTORS,
                    "invalid_executor",
                    "alert.precautionary_paused_executors",
                )
                for ex in precautionary_raw
            }
        )
    )

    obs_by_cell: dict[str, dict[str, Any]] = {}
    raw_obs = _req_seq(
        m.get("cell_observations", ()), "alert.cell_observations"
    )
    for item in raw_obs:
        om = _closed(
            item,
            _CELL_OBS_REQUIRED_KEYS,
            "alert.cell_observations",
            optional=_CELL_OBS_OPTIONAL_KEYS,
        )
        cid = _req_id(om["cell_id"], "alert.cell_observations.cell_id")
        if cid not in cells_by_id:
            raise PauseContractError(
                "unknown_cell_id", "alert.cell_observations.cell_id"
            ) from None
        if cid in obs_by_cell:
            raise PauseContractError(
                "duplicate_cell_observation",
                "alert.cell_observations.cell_id",
            ) from None
        dep_refs = _validate_id_list(
            om.get("dependency_refs", ()),
            "alert.cell_observations.dependency_refs",
        )
        exec_ts_str, exec_ts_dt = _opt_ts(
            om.get("executed_ts"), "alert.cell_observations.executed_ts"
        )
        obs_by_cell[cid] = {
            "cell_id": cid,
            "dependency_refs": dep_refs,
            "observed_version": _opt_non_empty_str(
                om.get("observed_version"),
                "alert.cell_observations.observed_version",
            ),
            "verified_synchronous": _req_bool(
                om.get("verified_synchronous", False),
                "alert.cell_observations.verified_synchronous",
            ),
            "version_indistinguishable": _req_bool(
                om.get("version_indistinguishable", False),
                "alert.cell_observations.version_indistinguishable",
            ),
            "executed": _req_bool(
                om.get("executed", False),
                "alert.cell_observations.executed",
            ),
            "executed_ts": exec_ts_str,
            "executed_dt": exec_ts_dt,
            "run_id": _opt_id(
                om.get("run_id"), "alert.cell_observations.run_id"
            ),
            "in_flight": _req_bool(
                om.get("in_flight", False),
                "alert.cell_observations.in_flight",
            ),
        }

    return {
        "experiment_id": exp_id,
        "alert_id": alert_id,
        "decision_version": dec_ver,
        "trigger_kind": trigger_kind,
        "reporter_executor": reporter,
        "dependency_ref": dep_ref,
        "expected_version": expected_version,
        "observed_version": observed_version,
        "last_trusted_point": ltp_str,
        "last_trusted_dt": ltp_dt,
        "boundary_clear": boundary_clear,
        "scope_determinable": scope_determinable,
        "reported_cells": reported_cells,
        "shared_dependency_batches": shared_dep_batches,
        "precautionary_paused_executors": precautionary_execs,
        "obs_by_cell": obs_by_cell,
    }


def _cell_dependency_set(
    arm: Row,
    scenario: Row,
    obs: Mapping[str, Any] | None,
) -> frozenset[str]:
    deps: set[str] = {
        str(arm["model_profile"]),
        str(arm["workflow_profile"]),
        str(arm["requested_config"]),
    }
    if arm["stage_key"] is not None:
        deps.add(str(arm["stage_key"]))
    deps.update(str(ref) for ref in scenario["material_refs"])
    if obs is not None:
        deps.update(obs["dependency_refs"])
    return frozenset(deps)


def _classify_cell_version(
    *,
    uses_dep: bool,
    obs: Mapping[str, Any] | None,
    expected_version: str | None,
    last_trusted_dt: datetime | None,
) -> tuple[str, list[str]]:
    if obs is None:
        if uses_dep:
            return "unverified", ["depends_on_drifted_dependency"]
        return "unobserved", []

    indist = obs["version_indistinguishable"]
    verified_sync = obs["verified_synchronous"]
    obs_ver = obs["observed_version"]
    executed = obs["executed"]
    in_flight = obs["in_flight"]
    exec_dt = obs["executed_dt"]

    if not uses_dep:
        if indist:
            return (
                "indistinguishable",
                ["version_indistinguishable_after_trusted_point"],
            )
        if in_flight:
            return "in_flight", []
        if (
            executed
            and verified_sync
            and last_trusted_dt is not None
            and exec_dt is not None
            and exec_dt <= last_trusted_dt
        ):
            return "early_trusted", []
        if executed:
            return "executed_other_dependency", []
        return "unaffected", []

    if (
        obs_ver is not None
        and expected_version is not None
        and obs_ver != expected_version
    ):
        return "drifted", ["dependency_version_mismatch"]
    if indist:
        return (
            "indistinguishable",
            ["version_indistinguishable_after_trusted_point"],
        )
    if in_flight:
        return "in_flight_dependent", ["in_flight_on_drifted_dependency"]
    if (
        executed
        and verified_sync
        and expected_version is not None
        and obs_ver == expected_version
        and last_trusted_dt is not None
        and exec_dt is not None
        and exec_dt <= last_trusted_dt
    ):
        return "early_trusted", []
    if executed:
        if not verified_sync or obs_ver is None:
            return "unverified", ["unverified_dependency_version"]
        if (
            last_trusted_dt is None
            or exec_dt is None
            or exec_dt > last_trusted_dt
        ):
            return (
                "indistinguishable",
                ["version_indistinguishable_after_trusted_point"],
            )
    return "unexecuted_dependent", ["depends_on_drifted_dependency"]


def _build_comparison_adjacency(
    comparisons: Sequence[Row],
) -> dict[str, list[tuple[str, str]]]:
    adj: dict[str, list[tuple[str, str]]] = {}
    for cmp_row in comparisons:
        cid = str(cmp_row["comparison_id"])
        for pair in cmp_row["planned_cell_pairs"]:
            left = str(pair["left_cell_id"])
            right = str(pair["right_cell_id"])
            adj.setdefault(left, []).append((right, cid))
            adj.setdefault(right, []).append((left, cid))
    return adj


def _expand_comparison_closure(
    seed_cells: set[str],
    adj: Mapping[str, Sequence[tuple[str, str]]],
    cell_reasons: dict[str, set[str]],
) -> set[str]:
    paused: set[str] = set(seed_cells)
    queue: deque[str] = deque(sorted(seed_cells))
    while queue:
        cur = queue.popleft()
        for partner, _cmp_id in adj.get(cur, ()):
            if partner not in paused:
                paused.add(partner)
                cell_reasons.setdefault(partner, set()).add(
                    "partner_in_comparison_closure"
                )
                queue.append(partner)
            elif partner not in seed_cells:
                cell_reasons.setdefault(partner, set()).add(
                    "partner_in_comparison_closure"
                )
    return paused


def _scope_reason_code(scope_mode: str, trigger_kind: str) -> str:
    if scope_mode == "full_experiment":
        return "unknown_scope_full_halt"
    if scope_mode == "shared_dependency_batches":
        return "unclear_boundary_shared_batches"
    return trigger_kind


def evaluate_pause_decision(plan: Row, alert: Row) -> Row:
    """Compute M-private pause audit and strictly blind partition directives.

    Validates ``plan`` through ``c5_plan.freeze_plan`` and ``alert`` against
    a closed blind schema, resolves scope (comparison closure, unclear-boundary
    shared-dependency batch expansion, or full-experiment halt), records
    per-comparison reasons and pre-notice ``pending_audit`` dispositions
    without voiding executed runs, and builds blind per-executor directives.
    """
    try:
        frozen_plan = c5_plan.freeze_plan(plan)
    except c5_plan.PlanContractError as exc:
        raise PauseContractError(exc.code, f"plan.{exc.path}") from None

    arms_by_id = {str(a["arm_id"]): a for a in frozen_plan["arms"]}
    scenarios_by_id = {
        str(s["scenario_id"]): s for s in frozen_plan["scenarios"]
    }
    cells_by_id = {str(c["cell_id"]): c for c in frozen_plan["cells"]}
    batch_set = frozenset(str(b) for b in frozen_plan["batches"])
    all_cell_ids = frozenset(cells_by_id)
    private_tokens = _collect_plan_private_tokens(frozen_plan)

    parsed = _validate_alert(
        alert, frozen_plan, cells_by_id, batch_set, private_tokens
    )
    dep_ref: str | None = parsed["dependency_ref"]
    trigger_kind: str = parsed["trigger_kind"]
    reported_set = frozenset(parsed["reported_cells"])
    obs_by_cell: dict[str, dict[str, Any]] = parsed["obs_by_cell"]
    expected_version: str | None = parsed["expected_version"]
    last_trusted_dt: datetime | None = parsed["last_trusted_dt"]

    cell_uses_dep: dict[str, bool] = {}
    cell_version_status: dict[str, str] = {}
    cell_reasons: dict[str, set[str]] = {cid: set() for cid in all_cell_ids}

    for cid, cell in cells_by_id.items():
        obs = obs_by_cell.get(cid)
        deps = _cell_dependency_set(
            arms_by_id[str(cell["arm_id"])],
            scenarios_by_id[str(cell["scenario_id"])],
            obs,
        )
        uses_dep = dep_ref is not None and dep_ref in deps
        cell_uses_dep[cid] = uses_dep
        v_status, v_reasons = _classify_cell_version(
            uses_dep=uses_dep,
            obs=obs,
            expected_version=expected_version,
            last_trusted_dt=last_trusted_dt,
        )
        cell_version_status[cid] = v_status
        cell_reasons[cid].update(v_reasons)

    # Determine scope tier (fail closed: closure -> shared batches -> full).
    unclear_drift_boundary = trigger_kind in _DRIFT_TRIGGER_KINDS and (
        last_trusted_dt is None or expected_version is None
    )
    boundary_unclear = (
        not parsed["boundary_clear"]
        or trigger_kind == "unclear_boundary"
        or unclear_drift_boundary
    )
    if not boundary_unclear and parsed["shared_dependency_batches"]:
        raise PauseContractError(
            "conflicting_boundary_scope", "alert.shared_dependency_batches"
        ) from None

    any_dep_mapped = any(cell_uses_dep.values())
    unmapped_dep = dep_ref is not None and not any_dep_mapped
    undeterminable = (
        not parsed["scope_determinable"]
        or trigger_kind in {"unknown_scope", "global_integrity_failure"}
        or (trigger_kind in _DRIFT_TRIGGER_KINDS and dep_ref is None)
        or (dep_ref is None and not reported_set)
        or (unmapped_dep and not parsed["shared_dependency_batches"])
    )

    seed_cells: set[str] = set()
    if undeterminable:
        scope_mode = "full_experiment"
        pause_all = True
        seed_cells.update(all_cell_ids)
        for cid in all_cell_ids:
            cell_reasons[cid].add("full_experiment_halt")
    elif boundary_unclear:
        shared_batches: set[str] = set(parsed["shared_dependency_batches"])
        for cid, cell in cells_by_id.items():
            if cell_uses_dep[cid] or cid in reported_set:
                shared_batches.add(str(cell["batch_id"]))
        if not shared_batches:
            scope_mode = "full_experiment"
            pause_all = True
            seed_cells.update(all_cell_ids)
            for cid in all_cell_ids:
                cell_reasons[cid].add("full_experiment_halt")
        else:
            scope_mode = "shared_dependency_batches"
            pause_all = False
            for cid, cell in cells_by_id.items():
                if str(cell["batch_id"]) in shared_batches:
                    seed_cells.add(cid)
                    cell_reasons[cid].add("unclear_boundary_shared_batch")
    else:
        scope_mode = "comparison_closure"
        pause_all = False
        for cid in reported_set:
            seed_cells.add(cid)
            cell_reasons[cid].add("reported_drift_cell")
        for cid in all_cell_ids:
            if cell_reasons[cid]:
                seed_cells.add(cid)
        all_dep_early_trusted = (
            dep_ref is not None
            and any_dep_mapped
            and all(
                cell_version_status[cid] == "early_trusted"
                for cid, uses in cell_uses_dep.items()
                if uses
            )
        )
        if not seed_cells and not all_dep_early_trusted:
            scope_mode = "full_experiment"
            pause_all = True
            seed_cells.update(all_cell_ids)
            for cid in all_cell_ids:
                cell_reasons[cid].add("full_experiment_halt")

    adj = _build_comparison_adjacency(frozen_plan["comparisons"])
    paused_set = (
        set(all_cell_ids)
        if pause_all
        else _expand_comparison_closure(seed_cells, adj, cell_reasons)
    )
    paused_cells = tuple(sorted(paused_set))
    unrelated_cells = (
        () if pause_all else tuple(sorted(all_cell_ids - paused_set))
    )

    pending_audit_rows: list[dict[str, Any]] = []
    pending_audit_set: set[str] = set()
    for cid in paused_cells:
        obs = obs_by_cell.get(cid)
        if obs is not None and (obs["executed"] or obs["in_flight"]):
            cell = cells_by_id[cid]
            pending_audit_set.add(cid)
            pending_audit_rows.append(
                {
                    "cell_id": cid,
                    "executor_repo": str(cell["executor_repo"]),
                    "batch_id": str(cell["batch_id"]),
                    "run_id": obs["run_id"],
                    "executed": obs["executed"],
                    "in_flight": obs["in_flight"],
                    "executed_ts": obs["executed_ts"],
                    "version_status": cell_version_status[cid],
                    "disposition": "pending_audit",
                    "execution_record_preserved": True,
                    "voided": False,
                }
            )

    trusted_retained_cells = tuple(
        sorted(
            cid
            for cid in unrelated_cells
            if cell_version_status[cid] == "early_trusted"
        )
    )

    comparison_records: list[dict[str, Any]] = []
    for cmp_row in frozen_plan["comparisons"]:
        aff_cells: set[str] = set()
        cmp_reasons: set[str] = set()
        cmp_early: set[str] = set()
        cmp_indist: set[str] = set()
        cmp_pending: set[str] = set()
        pair_details: list[dict[str, Any]] = []
        for pair in cmp_row["planned_cell_pairs"]:
            lid = str(pair["left_cell_id"])
            rid = str(pair["right_cell_id"])
            l_paused = lid in paused_set
            r_paused = rid in paused_set
            pair_affected = l_paused or r_paused
            for member in (lid, rid):
                if cell_version_status[member] == "early_trusted":
                    cmp_early.add(member)
                if cell_version_status[member] == "indistinguishable":
                    cmp_indist.add(member)
                if member in pending_audit_set:
                    cmp_pending.add(member)
                if member in paused_set:
                    aff_cells.add(member)
                    cmp_reasons.update(cell_reasons[member])
            if not pair_affected:
                p_disp = "unaffected"
            elif lid in pending_audit_set or rid in pending_audit_set:
                p_disp = "paused_pending_audit"
            else:
                p_disp = "paused"
            pair_details.append(
                {
                    "left_cell_id": lid,
                    "right_cell_id": rid,
                    "left_status": cell_version_status[lid],
                    "right_status": cell_version_status[rid],
                    "pair_disposition": p_disp,
                }
            )
        is_affected = bool(aff_cells)
        comparison_records.append(
            {
                "comparison_id": str(cmp_row["comparison_id"]),
                "arm_a_id": str(cmp_row["arm_a_id"]),
                "arm_b_id": str(cmp_row["arm_b_id"]),
                "affected": is_affected,
                "reason_codes": (
                    tuple(sorted(cmp_reasons))
                    if is_affected
                    else ("unaffected",)
                ),
                "affected_cells": tuple(sorted(aff_cells)),
                "early_trusted_cells": tuple(sorted(cmp_early)),
                "indistinguishable_cells": tuple(sorted(cmp_indist)),
                "pending_audit_cells": tuple(sorted(cmp_pending)),
                "affected_pairs": pair_details,
            }
        )

    all_plan_executors = sorted(
        {str(c["executor_repo"]) for c in frozen_plan["cells"]}
    )
    if pause_all:
        required_executors = tuple(all_plan_executors)
    else:
        req_set = {str(cells_by_id[c]["executor_repo"]) for c in paused_cells}
        req_set.update(parsed["precautionary_paused_executors"])
        if not req_set:
            if parsed["reporter_executor"] is not None:
                req_set.add(parsed["reporter_executor"])
            else:
                req_set.update(all_plan_executors)
        required_executors = tuple(sorted(req_set))

    scope_digest = audit_common.canonical_json_digest(
        {
            "schema_version": SCHEMA_VERSION,
            "pause_protocol_version": PAUSE_PROTOCOL_VERSION,
            "experiment_id": parsed["experiment_id"],
            "plan_digest": str(frozen_plan["plan_digest"]),
            "decision_version": parsed["decision_version"],
            "scope_mode": scope_mode,
            "pause_all": pause_all,
            "dependency_ref": dep_ref,
            "paused_cells": list(paused_cells),
            "required_executors": list(required_executors),
        }
    )

    reason_code = _scope_reason_code(scope_mode, trigger_kind)
    directives: list[dict[str, Any]] = []
    for exec_repo in required_executors:
        part_paused = [
            cid
            for cid in paused_cells
            if str(cells_by_id[cid]["executor_repo"]) == exec_repo
        ]
        part_batches = sorted(
            {str(cells_by_id[cid]["batch_id"]) for cid in part_paused}
        )
        body: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "pause_protocol_version": PAUSE_PROTOCOL_VERSION,
            "directive_kind": "pause",
            "experiment_id": parsed["experiment_id"],
            "plan_digest": str(frozen_plan["plan_digest"]),
            "executor_repo": exec_repo,
            "decision_version": parsed["decision_version"],
            "pause_all": pause_all,
            "paused_cells": part_paused,
            "affected_batches": part_batches,
            "dependency_ref": dep_ref,
            "scope_mode": scope_mode,
            "scope_summary": {
                "scope_mode": scope_mode,
                "pause_all": pause_all,
                "paused_cell_count": len(part_paused),
                "total_paused_cell_count": len(paused_cells),
                "affected_batch_count": len(part_batches),
                "reason_code": reason_code,
            },
            "scope_digest": scope_digest,
        }
        assert_blind_payload(
            body, forbidden_tokens=private_tokens, path="directive"
        )
        body["directive_digest"] = audit_common.canonical_json_digest(body)
        directives.append(body)

    cell_executors = {
        cid: str(cells_by_id[cid]["executor_repo"])
        for cid in sorted(all_cell_ids)
    }
    decision_body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "pause_protocol_version": PAUSE_PROTOCOL_VERSION,
        "experiment_id": parsed["experiment_id"],
        "plan_digest": str(frozen_plan["plan_digest"]),
        "alert_id": parsed["alert_id"],
        "decision_version": parsed["decision_version"],
        "scope_mode": scope_mode,
        "pause_all": pause_all,
        "dependency_ref": dep_ref,
        "expected_version": expected_version,
        "observed_version": parsed["observed_version"],
        "last_trusted_point": parsed["last_trusted_point"],
        "required_executors": list(required_executors),
        "paused_cells": list(paused_cells),
        "unrelated_cells": list(unrelated_cells),
        "trusted_retained_cells": list(trusted_retained_cells),
        "pending_audit_cells": pending_audit_rows,
        "comparison_records": comparison_records,
        "cell_executors": cell_executors,
        "scope_digest": scope_digest,
        "directives": directives,
        "private_tokens": sorted(private_tokens),
    }
    decision_body["decision_digest"] = audit_common.canonical_json_digest(
        decision_body
    )
    return _freeze(decision_body)


def pause_scope(plan: Row, alert: Row) -> Rows:
    """Compute strictly blind per-executor pause directives from plan+alert."""
    decision = evaluate_pause_decision(plan, alert)
    return tuple(decision["directives"])


def _validate_watermark(raw: Any, path: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    assert_blind_payload(raw, path=path)
    m = _closed(raw, _WATERMARK_REQUIRED_KEYS, path)
    gen = _req_int(
        m["authority_generation"],
        f"{path}.authority_generation",
        minimum=1,
    )
    issued = _req_int(
        m["issued_permit_count"],
        f"{path}.issued_permit_count",
        minimum=0,
    )
    last_dp = _opt_id(m["last_dispatch_id"], f"{path}.last_dispatch_id")
    unresolved = _req_int(
        m["unresolved_permit_count"],
        f"{path}.unresolved_permit_count",
        minimum=0,
    )
    rec_ts, _ = _req_ts(m["recorded_ts"], f"{path}.recorded_ts")
    if issued > 0 and last_dp is None:
        raise PauseContractError(
            "inconsistent_watermark", f"{path}.last_dispatch_id"
        ) from None
    if issued == 0 and last_dp is not None:
        raise PauseContractError(
            "inconsistent_watermark", f"{path}.last_dispatch_id"
        ) from None
    if unresolved > issued:
        raise PauseContractError(
            "inconsistent_watermark", f"{path}.unresolved_permit_count"
        ) from None
    return {
        "authority_generation": gen,
        "issued_permit_count": issued,
        "last_dispatch_id": last_dp,
        "unresolved_permit_count": unresolved,
        "recorded_ts": rec_ts,
    }


def build_pause_ack(
    *,
    experiment_id: str,
    plan_digest: str,
    executor_repo: str,
    holder_ref: str,
    authority_generation: int,
    decision_version: int,
    scope_digest: str,
    paused_confirmed: bool,
    pause_all_applied: bool,
    paused_cells: Sequence[str],
    holder_reachable: bool,
    last_permit_watermark: Row | None,
    in_flight_reconciled: bool,
    unresolved_in_flight_count: int,
    current_decision_version: int | None = None,
    ack_ts: str | None = None,
) -> Row:
    """Build and freeze a strictly blind partition pause acknowledgement."""
    exp_id = _req_id(experiment_id, "ack.experiment_id")
    p_dig = _req_sha256(plan_digest, "ack.plan_digest")
    exec_repo = _req_enum(
        executor_repo,
        ALLOWED_EXECUTORS,
        "invalid_executor",
        "ack.executor_repo",
    )
    h_ref = _req_id(holder_ref, "ack.holder_ref")
    gen = _req_int(authority_generation, "ack.authority_generation", minimum=1)
    dec_ver = _req_int(decision_version, "ack.decision_version", minimum=1)
    s_dig = _req_sha256(scope_digest, "ack.scope_digest")
    p_conf = _req_bool(paused_confirmed, "ack.paused_confirmed")
    p_all = _req_bool(pause_all_applied, "ack.pause_all_applied")
    p_cells = list(_validate_id_list(paused_cells, "ack.paused_cells"))
    h_reach = _req_bool(holder_reachable, "ack.holder_reachable")
    wm = _validate_watermark(
        last_permit_watermark, "ack.last_permit_watermark"
    )
    reconciled = _req_bool(in_flight_reconciled, "ack.in_flight_reconciled")
    unres = _req_int(
        unresolved_in_flight_count,
        "ack.unresolved_in_flight_count",
        minimum=0,
    )
    if wm is not None and wm["unresolved_permit_count"] != unres:
        raise PauseContractError(
            "inconsistent_watermark", "ack.last_permit_watermark"
        ) from None
    cur_ver = (
        dec_ver
        if current_decision_version is None
        else _req_int(
            current_decision_version,
            "ack.current_decision_version",
            minimum=1,
        )
    )
    clean_ts = _opt_ts(ack_ts, "ack.ack_ts")[0]
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "pause_protocol_version": PAUSE_PROTOCOL_VERSION,
        "experiment_id": exp_id,
        "plan_digest": p_dig,
        "executor_repo": exec_repo,
        "holder_ref": h_ref,
        "authority_generation": gen,
        "decision_version": dec_ver,
        "current_decision_version": cur_ver,
        "scope_digest": s_dig,
        "paused_confirmed": p_conf,
        "pause_all_applied": p_all,
        "paused_cells": p_cells,
        "holder_reachable": h_reach,
        "last_permit_watermark": wm,
        "in_flight_reconciled": reconciled,
        "unresolved_in_flight_count": unres,
    }
    if clean_ts is not None:
        body["ack_ts"] = clean_ts
    assert_blind_payload(body, path="ack")
    body["ack_digest"] = audit_common.canonical_json_digest(body)
    return _freeze(body)


def _validate_ack(
    raw: Any,
    path: str,
    *,
    forbidden_tokens: Collection[str] = (),
) -> dict[str, Any]:
    assert_blind_payload(raw, forbidden_tokens=forbidden_tokens, path=path)
    m = _closed(raw, _ACK_REQUIRED_KEYS, path, optional=_ACK_OPTIONAL_KEYS)
    _req_schema_and_protocol(m, path)
    dec_ver = _req_int(
        m["decision_version"], f"{path}.decision_version", minimum=1
    )
    has_cur_ver = "current_decision_version" in m
    cur_raw = m.get("current_decision_version")
    cur_ver = (
        dec_ver
        if cur_raw is None
        else _req_int(cur_raw, f"{path}.current_decision_version", minimum=1)
    )
    wm = _validate_watermark(
        m["last_permit_watermark"], f"{path}.last_permit_watermark"
    )
    unres = _req_int(
        m["unresolved_in_flight_count"],
        f"{path}.unresolved_in_flight_count",
        minimum=0,
    )
    if wm is not None and wm["unresolved_permit_count"] != unres:
        raise PauseContractError(
            "inconsistent_watermark", f"{path}.last_permit_watermark"
        ) from None

    digest_body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "pause_protocol_version": PAUSE_PROTOCOL_VERSION,
        "experiment_id": _req_id(m["experiment_id"], f"{path}.experiment_id"),
        "plan_digest": _req_sha256(m["plan_digest"], f"{path}.plan_digest"),
        "executor_repo": _req_enum(
            m["executor_repo"],
            ALLOWED_EXECUTORS,
            "invalid_executor",
            f"{path}.executor_repo",
        ),
        "holder_ref": _req_id(m["holder_ref"], f"{path}.holder_ref"),
        "authority_generation": _req_int(
            m["authority_generation"],
            f"{path}.authority_generation",
            minimum=1,
        ),
        "decision_version": dec_ver,
        "scope_digest": _req_sha256(m["scope_digest"], f"{path}.scope_digest"),
        "paused_confirmed": _req_bool(
            m["paused_confirmed"], f"{path}.paused_confirmed"
        ),
        "pause_all_applied": _req_bool(
            m["pause_all_applied"], f"{path}.pause_all_applied"
        ),
        "paused_cells": list(
            _validate_id_list(m["paused_cells"], f"{path}.paused_cells")
        ),
        "holder_reachable": _req_bool(
            m["holder_reachable"], f"{path}.holder_reachable"
        ),
        "last_permit_watermark": wm,
        "in_flight_reconciled": _req_bool(
            m["in_flight_reconciled"], f"{path}.in_flight_reconciled"
        ),
        "unresolved_in_flight_count": unres,
    }
    if has_cur_ver:
        digest_body["current_decision_version"] = cur_raw
    if "ack_ts" in m:
        digest_body["ack_ts"] = (
            None
            if m["ack_ts"] is None
            else _req_ts(m["ack_ts"], f"{path}.ack_ts")[0]
        )
    if "ack_digest" in m and m["ack_digest"] is not None:
        supplied = _req_sha256(m["ack_digest"], f"{path}.ack_digest")
        if supplied != audit_common.canonical_json_digest(digest_body):
            raise PauseContractError(
                "ack_digest_mismatch", f"{path}.ack_digest"
            ) from None
    normalized = dict(digest_body)
    normalized["current_decision_version"] = cur_ver
    return normalized


def _validate_decision_optional_keys(m: Mapping[str, Any]) -> dict[str, Any]:
    dep_ref = _opt_id(m.get("dependency_ref"), "decision.dependency_ref")
    if "expected_version" in m:
        _opt_non_empty_str(m["expected_version"], "decision.expected_version")
    if "observed_version" in m:
        _opt_non_empty_str(m["observed_version"], "decision.observed_version")
    if "last_trusted_point" in m:
        _opt_ts(m["last_trusted_point"], "decision.last_trusted_point")
    if "trusted_retained_cells" in m:
        _validate_id_list(
            m["trusted_retained_cells"], "decision.trusted_retained_cells"
        )
    if "pending_audit_cells" in m:
        for item in _req_seq(
            m["pending_audit_cells"], "decision.pending_audit_cells"
        ):
            rec = _req_map(item, "decision.pending_audit_cells")
            _req_id(rec.get("cell_id"), "decision.pending_audit_cells.cell_id")
    if "comparison_records" in m:
        for item in _req_seq(
            m["comparison_records"], "decision.comparison_records"
        ):
            rec = _req_map(item, "decision.comparison_records")
            _req_id(
                rec.get("comparison_id"),
                "decision.comparison_records.comparison_id",
            )
    if "directives" in m:
        for item in _req_seq(m["directives"], "decision.directives"):
            _req_map(item, "decision.directives")
            assert_blind_payload(item, path="decision.directives")
    private_tokens: list[str] = []
    if "private_tokens" in m:
        for tok in _req_seq(m["private_tokens"], "decision.private_tokens"):
            private_tokens.append(
                _req_non_empty_str(tok, "decision.private_tokens")
            )

    embedded_latest: int | None = None
    for key in ("active_pause_version", "latest_decision_version"):
        if key in m and m[key] is not None:
            parsed_v = _req_int(m[key], f"decision.{key}", minimum=1)
            if embedded_latest is None or parsed_v > embedded_latest:
                embedded_latest = parsed_v
    return {
        "dependency_ref": dep_ref,
        "embedded_latest": embedded_latest,
        "private_tokens": tuple(private_tokens),
    }


def _validate_decision(raw: Row) -> dict[str, Any]:
    m = _closed(
        raw,
        _DECISION_REQUIRED_KEYS,
        "decision",
        optional=_DECISION_OPTIONAL_KEYS,
    )
    _req_schema_and_protocol(m, "decision")
    exp_id = _req_id(m["experiment_id"], "decision.experiment_id")
    plan_digest = _req_sha256(m["plan_digest"], "decision.plan_digest")
    _req_id(m["alert_id"], "decision.alert_id")
    dec_ver = _req_int(
        m["decision_version"], "decision.decision_version", minimum=1
    )
    scope_mode = _req_enum(
        m["scope_mode"],
        ALLOWED_SCOPE_MODES,
        "invalid_scope_mode",
        "decision.scope_mode",
    )
    pause_all = _req_bool(m["pause_all"], "decision.pause_all")
    if pause_all != (scope_mode == "full_experiment"):
        raise PauseContractError(
            "invalid_pause_scope_state", "decision.pause_all"
        ) from None
    req_exec_seq = _req_seq(
        m["required_executors"], "decision.required_executors", non_empty=True
    )
    required_executors = tuple(
        sorted(
            {
                _req_enum(
                    ex,
                    ALLOWED_EXECUTORS,
                    "invalid_executor",
                    "decision.required_executors",
                )
                for ex in req_exec_seq
            }
        )
    )
    paused_cells = _validate_id_list(
        m["paused_cells"], "decision.paused_cells"
    )
    unrelated_cells = _validate_id_list(
        m["unrelated_cells"], "decision.unrelated_cells"
    )
    if pause_all and unrelated_cells:
        raise PauseContractError(
            "invalid_pause_scope_state", "decision.unrelated_cells"
        ) from None
    if set(paused_cells) & set(unrelated_cells):
        raise PauseContractError(
            "paused_unrelated_overlap", "decision"
        ) from None
    raw_ce = _req_map(m["cell_executors"], "decision.cell_executors")
    cell_executors: dict[str, str] = {}
    for cid, ex in raw_ce.items():
        clean_cid = _req_id(cid, "decision.cell_executors")
        clean_ex = _req_enum(
            ex,
            ALLOWED_EXECUTORS,
            "invalid_executor",
            "decision.cell_executors",
        )
        cell_executors[clean_cid] = clean_ex
    for cid in (*paused_cells, *unrelated_cells):
        if cid not in cell_executors:
            raise PauseContractError(
                "missing_cell_executor", "decision.cell_executors"
            ) from None
    paused_execs = {cell_executors[cid] for cid in paused_cells}
    if not paused_execs.issubset(set(required_executors)):
        raise PauseContractError(
            "missing_required_executor", "decision.required_executors"
        ) from None
    if pause_all and not set(cell_executors.values()).issubset(
        set(required_executors)
    ):
        raise PauseContractError(
            "missing_required_executor", "decision.required_executors"
        ) from None

    opt = _validate_decision_optional_keys(m)
    scope_digest = _req_sha256(m["scope_digest"], "decision.scope_digest")
    expected_scope_digest = audit_common.canonical_json_digest(
        {
            "schema_version": SCHEMA_VERSION,
            "pause_protocol_version": PAUSE_PROTOCOL_VERSION,
            "experiment_id": exp_id,
            "plan_digest": plan_digest,
            "decision_version": dec_ver,
            "scope_mode": scope_mode,
            "pause_all": pause_all,
            "dependency_ref": opt["dependency_ref"],
            "paused_cells": list(paused_cells),
            "required_executors": list(required_executors),
        }
    )
    if scope_digest != expected_scope_digest:
        raise PauseContractError(
            "scope_digest_mismatch", "decision.scope_digest"
        ) from None

    if "decision_digest" in m:
        supplied_dd = _req_sha256(
            m["decision_digest"], "decision.decision_digest"
        )
        plain_body = _to_plain(
            {k: v for k, v in m.items() if k != "decision_digest"},
            "decision",
        )
        if supplied_dd != audit_common.canonical_json_digest(plain_body):
            raise PauseContractError(
                "decision_digest_mismatch", "decision.decision_digest"
            ) from None

    return {
        "experiment_id": exp_id,
        "plan_digest": plan_digest,
        "decision_version": dec_ver,
        "scope_mode": scope_mode,
        "pause_all": pause_all,
        "required_executors": required_executors,
        "paused_cells": paused_cells,
        "unrelated_cells": unrelated_cells,
        "cell_executors": cell_executors,
        "scope_digest": scope_digest,
        "embedded_latest": opt["embedded_latest"],
        "private_tokens": opt["private_tokens"],
    }


def _evaluate_ack_for_executor(
    ack: Mapping[str, Any],
    dec: Mapping[str, Any],
    req_paused_for_exec: frozenset[str],
    blocking_reasons: set[str],
) -> None:
    if ack["experiment_id"] != dec["experiment_id"]:
        blocking_reasons.add("experiment_mismatch")
    if ack["plan_digest"] != dec["plan_digest"]:
        blocking_reasons.add("plan_digest_mismatch")
    if ack["scope_digest"] != dec["scope_digest"]:
        blocking_reasons.add("scope_digest_mismatch")
    if not ack["holder_reachable"]:
        blocking_reasons.add("holder_unreachable")
    if not ack["paused_confirmed"]:
        blocking_reasons.add("pause_not_confirmed")
    if ack["decision_version"] < dec["decision_version"]:
        blocking_reasons.add("stale_ack_decision_version")
    elif ack["decision_version"] > dec["decision_version"]:
        blocking_reasons.add("superseded_by_newer_pause")
    if ack["current_decision_version"] < dec["decision_version"]:
        blocking_reasons.add("stale_ack_decision_version")
    elif ack["current_decision_version"] > dec["decision_version"]:
        blocking_reasons.add("superseded_by_newer_pause")

    if dec["pause_all"]:
        if not ack["pause_all_applied"]:
            blocking_reasons.add("pause_scope_incomplete")
    else:
        if not ack["pause_all_applied"] and not req_paused_for_exec.issubset(
            set(ack["paused_cells"])
        ):
            blocking_reasons.add("pause_scope_incomplete")

    wm = ack["last_permit_watermark"]
    if wm is None:
        blocking_reasons.add("missing_permit_watermark")
    else:
        if wm["authority_generation"] != ack["authority_generation"]:
            blocking_reasons.add("watermark_generation_mismatch")
        if wm["unresolved_permit_count"] > 0:
            blocking_reasons.add("in_flight_unreconciled")

    if (
        not ack["in_flight_reconciled"]
        or ack["unresolved_in_flight_count"] > 0
    ):
        blocking_reasons.add("in_flight_unreconciled")


def _collect_decision_private_tokens(
    decision: Row, dec: Mapping[str, Any]
) -> frozenset[str]:
    public_lower = {
        dec["experiment_id"].lower(),
        *(c.lower() for c in dec["paused_cells"]),
        *(c.lower() for c in dec["unrelated_cells"]),
        *(e.lower() for e in ALLOWED_EXECUTORS),
    }
    tokens: set[str] = set()
    for tok in dec["private_tokens"]:
        if tok.lower() not in public_lower:
            tokens.add(tok)
    raw_cmps = decision.get("comparison_records")
    if isinstance(raw_cmps, (list, tuple)):
        for rec in raw_cmps:
            if isinstance(rec, Mapping):
                cid = rec.get("comparison_id")
                if (
                    isinstance(cid, str)
                    and cid
                    and cid.lower() not in public_lower
                ):
                    tokens.add(cid)
    return frozenset(tokens)


def permit_release(
    decision: Row,
    acks: Rows,
    *,
    latest_decision_version: int | None = None,
    release_decision_version: int | None = None,
) -> Rows:
    """Gate release of proved-unrelated cells on complete blind acks.

    Refuses release (``resumable=False``, ``release_allowed=False``) when any
    required executor is missing, unreachable, lacks a stop watermark, has
    unreconciled in-flight permits, sent conflicting or mismatched acks, or
    when a newer pause decision supersedes this decision. When all gates pass,
    emits monotonic strictly-blind release directives ONLY for proved
    unrelated cells while preserving every affected cell in
    ``still_paused_cells``.
    """
    dec = _validate_decision(decision)
    private_release_tokens = _collect_decision_private_tokens(decision, dec)
    raw_acks = _req_seq(acks, "acks")
    validated_acks = [
        _validate_ack(item, "acks", forbidden_tokens=private_release_tokens)
        for item in raw_acks
    ]

    highest_known = dec["decision_version"]
    if dec["embedded_latest"] is not None:
        highest_known = max(highest_known, dec["embedded_latest"])
    if latest_decision_version is not None:
        clean_latest = _req_int(
            latest_decision_version, "latest_decision_version", minimum=1
        )
        highest_known = max(highest_known, clean_latest)

    blocking_reasons: set[str] = set()
    if highest_known > dec["decision_version"]:
        blocking_reasons.add("superseded_by_newer_pause")

    if release_decision_version is not None:
        req_rel_ver = _req_int(
            release_decision_version, "release_decision_version", minimum=1
        )
        if req_rel_ver <= highest_known:
            blocking_reasons.add("stale_release_decision")
    else:
        req_rel_ver = dec["decision_version"] + 1

    acks_by_exec: dict[str, dict[str, Any]] = {}
    for ack in validated_acks:
        exec_repo = ack["executor_repo"]
        existing = acks_by_exec.get(exec_repo)
        if existing is not None:
            if existing != ack:
                blocking_reasons.add("conflicting_executor_ack")
        else:
            acks_by_exec[exec_repo] = ack

    for exec_repo, ack in sorted(acks_by_exec.items()):
        if exec_repo not in dec["required_executors"]:
            if ack["experiment_id"] != dec["experiment_id"]:
                blocking_reasons.add("experiment_mismatch")
            if ack["plan_digest"] != dec["plan_digest"]:
                blocking_reasons.add("plan_digest_mismatch")
            if (
                ack["decision_version"] > dec["decision_version"]
                or ack["current_decision_version"] > dec["decision_version"]
            ):
                blocking_reasons.add("superseded_by_newer_pause")
            if not ack["holder_reachable"]:
                blocking_reasons.add("holder_unreachable")
            wm = ack["last_permit_watermark"]
            if wm is not None:
                if wm["authority_generation"] != ack["authority_generation"]:
                    blocking_reasons.add("watermark_generation_mismatch")
                if wm["unresolved_permit_count"] > 0:
                    blocking_reasons.add("in_flight_unreconciled")
            if (
                not ack["in_flight_reconciled"]
                or ack["unresolved_in_flight_count"] > 0
            ):
                blocking_reasons.add("in_flight_unreconciled")

    missing_executors: list[str] = []
    cell_executors = dec["cell_executors"]
    for exec_repo in dec["required_executors"]:
        ack = acks_by_exec.get(exec_repo)
        if ack is None:
            missing_executors.append(exec_repo)
            blocking_reasons.add("missing_executor_ack")
            continue
        req_paused = frozenset(
            cid
            for cid in dec["paused_cells"]
            if cell_executors[cid] == exec_repo
        )
        _evaluate_ack_for_executor(ack, dec, req_paused, blocking_reasons)

    if dec["pause_all"] or dec["scope_mode"] == "full_experiment":
        blocking_reasons.add("full_experiment_halted")
    elif not dec["unrelated_cells"]:
        blocking_reasons.add("no_unrelated_cells")

    all_target_executors = sorted(
        set(dec["required_executors"])
        | {cell_executors[cid] for cid in dec["unrelated_cells"]}
    )
    can_resume_globally = not blocking_reasons

    results: list[Row] = []
    for exec_repo in all_target_executors:
        part_unrelated = [
            cid
            for cid in dec["unrelated_cells"]
            if cell_executors[cid] == exec_repo
        ]
        part_still_paused = [
            cid
            for cid in dec["paused_cells"]
            if cell_executors[cid] == exec_repo
        ]
        if can_resume_globally and part_unrelated:
            part_kind = "release"
            part_resumable = True
            part_release_allowed = True
            part_dec_ver = req_rel_ver
            part_released = part_unrelated
            part_pause_all = False
            part_reasons: list[str] = []
        elif can_resume_globally:
            part_kind = "hold"
            part_resumable = False
            part_release_allowed = False
            part_dec_ver = dec["decision_version"]
            part_released = []
            part_pause_all = bool(dec["pause_all"])
            part_reasons = ["no_unrelated_cells_in_partition"]
        else:
            part_kind = "hold"
            part_resumable = False
            part_release_allowed = False
            part_dec_ver = dec["decision_version"]
            part_released = []
            part_pause_all = bool(dec["pause_all"])
            part_reasons = sorted(blocking_reasons)

        body: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "pause_protocol_version": PAUSE_PROTOCOL_VERSION,
            "directive_kind": part_kind,
            "experiment_id": dec["experiment_id"],
            "plan_digest": dec["plan_digest"],
            "executor_repo": exec_repo,
            "pause_decision_version": dec["decision_version"],
            "decision_version": part_dec_ver,
            "resumable": part_resumable,
            "release_allowed": part_release_allowed,
            "pause_all": part_pause_all,
            "released_cells": part_released,
            "still_paused_cells": part_still_paused,
            "blocking_reasons": part_reasons,
            "missing_executors": sorted(missing_executors),
            "scope_digest": dec["scope_digest"],
        }
        assert_blind_payload(
            body, forbidden_tokens=private_release_tokens, path="release"
        )
        body["directive_digest"] = audit_common.canonical_json_digest(body)
        results.append(_freeze(body))
    return tuple(results)
