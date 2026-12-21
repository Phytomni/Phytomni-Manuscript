"""Cross-batch C5 two-party delivery, missingness, and inventory audit.

Strictly stdlib-only (plus ``scripts.audit_common``, ``scripts.c5_plan``,
and ``scripts.c5_audit``) so the module imports cleanly under ``python -S``
without third-party or Bot dependencies. Implements P2a Task 23:
frozen-plan left join, disjoint executor/batch subset enforcement, empty
subset handling, separate missing-delivery / not-run / unscored accounting,
section 4.3 retry-chain and unique final-version checks, idempotent
retransmission vs conflict isolation (never auto-selecting revisions or
high-scoring variants), and section 9.3 local vs global blast-radius
blocking.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
import re
import sys
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import c5_audit
from scripts import c5_plan

Row = Mapping[str, Any]
Rows = tuple[Row, ...]
DeliveryInput = c5_audit.Audit | Row
DeliveryInputs = Sequence[DeliveryInput]

SCHEMA_VERSION = 1
INVENTORY_PROTOCOL_VERSION = "c5-inventory-v1"

ALLOWED_EXECUTORS: frozenset[str] = c5_plan.ALLOWED_EXECUTORS
PRIMARY_DISPOSITIONS: tuple[str, ...] = (
    "blocked_global",
    "isolated",
    "missing_delivery",
    "not_run",
    "budget_violated",
    "unverified",
    "synthetic_only",
    "missing_evidence",
    "non_attributable",
    "unscored",
    "admitted_scored",
)
GLOBAL_FAILURE_CODES: frozenset[str] = frozenset(
    {
        "common_manifest_failure",
        "common_manifest_corrupted",
        "shared_plan_corrupted",
        "shared_exporter_failure",
        "global_identity_failure",
        "global_authorization_failure",
        "global_authority_revoked",
        "global_integrity_failure",
        "observation_window_mismatch",
        "shared_contract_manifest_mismatch",
    }
)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$", re.ASCII)
_REASON_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$", re.ASCII)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$", re.ASCII)
_TS_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$",
    re.ASCII,
)
_SAFE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$", re.ASCII)
_SAFE_PATH_RE = re.compile(
    r"^(?:\$|[A-Za-z][A-Za-z0-9_.-]{0,63})"
    r"(?:\.[A-Za-z0-9_<>-]{1,64}|\[[A-Za-z0-9._:<>-]{1,192}\]){0,16}$",
    re.ASCII,
)

_ALLOWED_SOURCE_KINDS = frozenset({"bot_pack", "manuscript_control"})
_ALLOWED_CONFIRMATIONS = frozenset(
    {"reserved_unconfirmed", "confirmed_sent", "proved_unsent", "send_unknown"}
)
_ALLOWED_OUTCOMES = frozenset(
    {"succeeded", "failed", "cancelled", "timed_out", "unknown", "unconfirmed"}
)
_ALLOWED_BUDGET = frozenset({"verified", "violated", "unverified"})
_ALLOWED_PROGRESS = frozenset(
    {"not_run", "in_progress", "paused", "awaiting_reconciliation", "terminal"}
)
_ALLOWED_RUN_PROGRESS = frozenset(
    {"in_progress", "paused", "awaiting_reconciliation", "terminal"}
)
_ALLOWED_TERMINAL = frozenset(
    {"succeeded", "failed", "cancelled", "timed_out", "unknown"}
)
_ALLOWED_OBS_MODES = frozenset({"observed", "synthetic", "unknown"})
_ALLOWED_RUN_ROLES = frozenset(
    {"primary", "retry", "stage_replay", "downstream_replay", "derived_eval"}
)
_BUSINESS_RUN_ROLES = frozenset({"primary", "retry"})
_ALLOWED_UPSTREAM_DISPOSITIONS = frozenset(
    {
        "isolated",
        "not_run",
        "admitted_observed",
        "budget_violated",
        "unverified",
        "synthetic_only",
        "missing_evidence",
        "non_attributable",
    }
)
_ALLOWED_EVIDENCE_LEVELS = frozenset(
    {
        "missing_material",
        "digest_only",
        "authorized_attestation",
        "raw_recomputed",
        "not_applicable",
    }
)
_ALLOWED_SCORE_STATUS = frozenset(
    {"scored", "unscored", "unadjudicated", "revoked", "disputed"}
)
_ALLOWED_VERDICTS = frozenset({"left_win", "right_win", "tie"})

_DELIVERY_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "executor_repo",
        "observation_id",
        "batch_id",
        "batch_revision",
        "plan_digest",
        "manifest_sha256",
        "witness_verified",
        "budget",
        "admitted",
        "isolated",
        "dispositions",
    }
)
_DELIVERY_OPTIONAL_KEYS = frozenset(
    {
        "source_kind",
        "projection_digest",
        "contract_manifest_sha256",
        "exporter_id",
        "exporter_verified",
        "authority_verified",
        "identity_verified",
        "cutoff_ts",
        "witness_ref",
        "witness_custodian_id",
        "receipt_keys",
        "dispatch_ledger",
        "stream_ledger",
        "reasons",
    }
)
_CELL_REQUIRED_KEYS = frozenset(
    {
        "cell_id",
        "progress_state",
        "terminal_status",
        "disposition",
        "admitted",
        "isolated",
        "budget",
    }
)
_CELL_OPTIONAL_KEYS = frozenset(
    {
        "experiment_id",
        "executor_repo",
        "observation_id",
        "batch_id",
        "batch_revision",
        "scenario_id",
        "question_id",
        "replicate_id",
        "arm_id",
        "observation_mode",
        "budget_violation",
        "charged",
        "pending",
        "charged_lower_bound",
        "known_failures",
        "zero_call_verified",
        "evidence_levels",
        "runs",
        "reasons",
    }
)
_RUN_REQUIRED_KEYS = frozenset(
    {
        "run_id",
        "business_attempt_no",
        "run_role",
        "progress_state",
        "run_status",
    }
)
_RUN_OPTIONAL_KEYS = frozenset(
    {
        "turn_id",
        "turn_seq",
        "prior_run_id",
        "delivered",
        "output_role",
        "observation_mode",
        "receipt_digest",
        "config_digest",
        "input_digest",
        "output_digest",
        "output_version",
        "presentation_digest",
        "admitted",
        "evidence_levels",
        "reasons",
    }
)
_RECEIPT_KEY_REQUIRED = frozenset(
    {
        "experiment_id",
        "executor_repo",
        "observation_id",
        "batch_id",
        "batch_revision",
        "cell_id",
        "run_id",
        "manifest_sha256",
        "receipt_digest",
        "config_digest",
        "input_digest",
        "output_digest",
        "output_version",
        "presentation_digest",
        "witness_ref",
        "receipt_key_digest",
    }
)
_DISPATCH_REQUIRED = frozenset({"dispatch_id", "cell_id"})
_DISPATCH_OPTIONAL = frozenset(
    {
        "experiment_id",
        "executor_repo",
        "turn_id",
        "turn_seq",
        "call_id",
        "attempt_no",
        "call_category",
        "counts_against_tool_budget",
        "delivery_confirmation",
        "witness_confirmation",
        "delivery_outcome",
        "witness_outcome",
        "witness_observations",
        "charged",
        "pending",
        "lower_bound",
        "known_failure",
        "isolated",
        "status",
    }
)
_STREAM_REQUIRED = frozenset({"cell_id", "producer_id", "stream_id"})
_STREAM_OPTIONAL = frozenset(
    {"delivery_last_seq", "witness_last_seq", "status"}
)
_REASON_KEYS = frozenset({"code", "path", "object_kind", "object_id"})
_SINGLE_SCORE_REQUIRED = frozenset(
    {"schema_version", "experiment_id", "cell_id", "status", "score"}
)
_SINGLE_SCORE_OPTIONAL = frozenset(
    {
        "evaluation_form",
        "run_id",
        "output_version",
        "output_digest",
        "score_id",
        "scorer_version",
    }
)
_JOINT_SCORE_REQUIRED = frozenset(
    {
        "schema_version",
        "experiment_id",
        "comparison_id",
        "left_cell_id",
        "right_cell_id",
        "status",
        "verdict",
    }
)
_JOINT_SCORE_OPTIONAL = frozenset(
    {
        "evaluation_form",
        "left_run_id",
        "right_run_id",
        "left_output_version",
        "right_output_version",
        "verdict_id",
        "scorer_version",
    }
)
_GLOBAL_INTEGRITY_REQUIRED = frozenset({"schema_version"})
_GLOBAL_INTEGRITY_OPTIONAL = frozenset(
    {
        "common_manifest_valid",
        "shared_exporter_valid",
        "global_identity_valid",
        "global_authorization_valid",
        "revoked_authority_refs",
        "compromised_exporter_ids",
        "reason_codes",
    }
)


class InventoryError(c5_audit.AuditError):
    """Sanitized structural reconciliation error carrying safe code & path."""


@dataclass(frozen=True)
class InventoryAudit:
    """Immutable cross-batch, two-party C5 inventory reconciliation result."""

    schema_version: int
    inventory_protocol_version: str
    experiment_id: str
    plan_version: str
    plan_digest: str
    observation_id: str | None
    admitted: bool
    isolated: bool
    global_blocked: bool
    full_cohort_releasable: bool
    expected: int
    counted: int
    intersection: int
    planned_pairs: int
    scored_pairs: int
    unexpected: int
    replaced: int
    idempotent_retransmissions: int
    disposition_counts: Row
    missing_delivery_cells: tuple[str, ...]
    not_run_cells: tuple[str, ...]
    unscored_cells: tuple[str, ...]
    isolated_cells: tuple[str, ...]
    blocked_cells: tuple[str, ...]
    admitted_cells: tuple[str, ...]
    scored_cells: tuple[str, ...]
    cross_executor_violations: tuple[str, ...]
    blocked_batches: tuple[str, ...]
    blocked_comparisons: tuple[str, ...]
    executor_partitions: Row
    batches: Row
    comparisons: Row
    dispositions: Row
    receipt_keys: Row
    unexpected_records: Rows
    unexpected_batches: Rows
    reasons: Rows
    audit_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-serializable snapshot of this InventoryAudit."""
        return {
            "schema_version": self.schema_version,
            "inventory_protocol_version": self.inventory_protocol_version,
            "experiment_id": self.experiment_id,
            "plan_version": self.plan_version,
            "plan_digest": self.plan_digest,
            "observation_id": self.observation_id,
            "admitted": self.admitted,
            "isolated": self.isolated,
            "global_blocked": self.global_blocked,
            "full_cohort_releasable": self.full_cohort_releasable,
            "expected": self.expected,
            "counted": self.counted,
            "intersection": self.intersection,
            "planned_pairs": self.planned_pairs,
            "scored_pairs": self.scored_pairs,
            "unexpected": self.unexpected,
            "replaced": self.replaced,
            "idempotent_retransmissions": self.idempotent_retransmissions,
            "disposition_counts": c5_audit.thaw_value(
                self.disposition_counts, "disposition_counts"
            ),
            "missing_delivery_cells": list(self.missing_delivery_cells),
            "not_run_cells": list(self.not_run_cells),
            "unscored_cells": list(self.unscored_cells),
            "isolated_cells": list(self.isolated_cells),
            "blocked_cells": list(self.blocked_cells),
            "admitted_cells": list(self.admitted_cells),
            "scored_cells": list(self.scored_cells),
            "cross_executor_violations": list(self.cross_executor_violations),
            "blocked_batches": list(self.blocked_batches),
            "blocked_comparisons": list(self.blocked_comparisons),
            "executor_partitions": c5_audit.thaw_value(
                self.executor_partitions, "executor_partitions"
            ),
            "batches": c5_audit.thaw_value(self.batches, "batches"),
            "comparisons": c5_audit.thaw_value(
                self.comparisons, "comparisons"
            ),
            "dispositions": c5_audit.thaw_value(
                self.dispositions, "dispositions"
            ),
            "receipt_keys": c5_audit.thaw_value(
                self.receipt_keys, "receipt_keys"
            ),
            "unexpected_records": c5_audit.thaw_value(
                self.unexpected_records, "unexpected_records"
            ),
            "unexpected_batches": c5_audit.thaw_value(
                self.unexpected_batches, "unexpected_batches"
            ),
            "reasons": c5_audit.thaw_value(self.reasons, "reasons"),
            "audit_digest": self.audit_digest,
        }


Audit = InventoryAudit


# ---------------------------------------------------------------------------
# Strict closed-schema scalar and container validation helpers
# ---------------------------------------------------------------------------


def _safe_key(key: Any) -> str:
    if isinstance(key, str) and _SAFE_KEY_RE.fullmatch(key):
        return key
    return "<key>"


def _join(parent: str, child: str) -> str:
    return child if not parent else f"{parent}.{child}"


def _part_key(executor_repo: str, batch_id: str) -> str:
    return f"{executor_repo}:{batch_id}"


def _thaw_clean(value: Any, path: str) -> Any:
    try:
        return c5_audit.thaw_value(value, path)
    except c5_audit.AuditError as exc:
        raise InventoryError(exc.code, exc.path) from None


def _req_closed(
    obj: Any,
    required: frozenset[str],
    path: str,
    *,
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise InventoryError("invalid_format", path) from None
    for k in obj:
        if not isinstance(k, str):
            raise InventoryError("invalid_format", path) from None
    keys = set(obj.keys())
    extra = sorted(keys - (required | optional))
    if extra:
        raise InventoryError(
            "invalid_format", _join(path, _safe_key(extra[0]))
        ) from None
    missing = sorted(required - keys)
    if missing:
        raise InventoryError("invalid_format", _join(path, missing[0])) from (
            None
        )
    return obj


def _req_seq(value: Any, path: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, Sequence
    ):
        raise InventoryError("invalid_format", path) from None
    return value


def _req_id(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise InventoryError("invalid_format", path) from None
    return value


def _opt_id(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_id(value, path)


def _req_reason(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _REASON_RE.fullmatch(value):
        raise InventoryError("invalid_format", path) from None
    return value


def _req_sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise InventoryError("invalid_format", path) from None
    return value


def _opt_sha256(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_sha256(value, path)


def _req_ts(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _TS_RE.fullmatch(value):
        raise InventoryError("invalid_format", path) from None
    try:
        datetime.fromisoformat(f"{value[:-1]}+00:00")
    except ValueError:
        raise InventoryError("invalid_format", path) from None
    return value


def _opt_ts(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_ts(value, path)


def _req_int(value: Any, path: str, *, minimum: int | None = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InventoryError("invalid_format", path) from None
    if minimum is not None and value < minimum:
        raise InventoryError("invalid_format", path) from None
    return value


def _opt_int(value: Any, path: str, *, minimum: int | None = 0) -> int | None:
    if value is None:
        return None
    return _req_int(value, path, minimum=minimum)


def _req_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InventoryError("invalid_format", path) from None
    num = float(value)
    if not math.isfinite(num):
        raise InventoryError("invalid_format", path) from None
    return num


def _opt_number(value: Any, path: str) -> float | None:
    if value is None:
        return None
    return _req_number(value, path)


def _req_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise InventoryError("invalid_format", path) from None
    return value


def _opt_bool(value: Any, path: str) -> bool | None:
    if value is None:
        return None
    return _req_bool(value, path)


def _req_enum(value: Any, allowed: frozenset[str], path: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise InventoryError("invalid_format", path) from None
    return value


def _opt_enum(value: Any, allowed: frozenset[str], path: str) -> str | None:
    if value is None:
        return None
    return _req_enum(value, allowed, path)


def _req_safe_path(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SAFE_PATH_RE.fullmatch(value):
        raise InventoryError("invalid_format", path) from None
    return value


def _parse_reasons_list(raw: Any, path: str) -> list[dict[str, Any]]:
    seq = _req_seq(raw, path)
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(seq):
        rpath = f"{path}[{idx}]"
        obj = _req_closed(item, _REASON_KEYS, rpath)
        out.append(
            {
                "code": _req_reason(obj["code"], f"{rpath}.code"),
                "path": _req_safe_path(obj["path"], f"{rpath}.path"),
                "object_kind": _req_id(
                    obj["object_kind"], f"{rpath}.object_kind"
                ),
                "object_id": _opt_id(obj["object_id"], f"{rpath}.object_id"),
            }
        )
    return c5_audit.dedup_reasons(out)


def _parse_evidence_levels(raw: Any, path: str) -> dict[str, str]:
    obj = _req_closed(raw, frozenset(c5_audit.EVIDENCE_DIMENSIONS), path)
    return {
        dim: _req_enum(obj[dim], _ALLOWED_EVIDENCE_LEVELS, _join(path, dim))
        for dim in c5_audit.EVIDENCE_DIMENSIONS
    }


def _parse_run(raw: Any, path: str) -> dict[str, Any]:
    obj = _req_closed(
        raw, _RUN_REQUIRED_KEYS, path, optional=_RUN_OPTIONAL_KEYS
    )
    out_role = _opt_id(obj.get("output_role"), _join(path, "output_role"))
    ev_levels = (
        _parse_evidence_levels(
            obj["evidence_levels"], _join(path, "evidence_levels")
        )
        if "evidence_levels" in obj
        else {dim: "not_applicable" for dim in c5_audit.EVIDENCE_DIMENSIONS}
    )
    return {
        "run_id": _req_id(obj["run_id"], _join(path, "run_id")),
        "business_attempt_no": _req_int(
            obj["business_attempt_no"],
            _join(path, "business_attempt_no"),
            minimum=1,
        ),
        "run_role": _req_enum(
            obj["run_role"], _ALLOWED_RUN_ROLES, _join(path, "run_role")
        ),
        "turn_id": _opt_id(obj.get("turn_id"), _join(path, "turn_id")),
        "turn_seq": _opt_int(
            obj.get("turn_seq"), _join(path, "turn_seq"), minimum=1
        ),
        "prior_run_id": _opt_id(
            obj.get("prior_run_id"), _join(path, "prior_run_id")
        ),
        "delivered": _opt_bool(obj.get("delivered"), _join(path, "delivered")),
        "output_role": out_role,
        "observation_mode": _opt_enum(
            obj.get("observation_mode"),
            _ALLOWED_OBS_MODES,
            _join(path, "observation_mode"),
        ),
        "progress_state": _req_enum(
            obj["progress_state"],
            _ALLOWED_RUN_PROGRESS,
            _join(path, "progress_state"),
        ),
        "run_status": _req_enum(
            obj["run_status"], _ALLOWED_TERMINAL, _join(path, "run_status")
        ),
        "receipt_digest": _opt_sha256(
            obj.get("receipt_digest"), _join(path, "receipt_digest")
        ),
        "config_digest": _opt_sha256(
            obj.get("config_digest"), _join(path, "config_digest")
        ),
        "input_digest": _opt_sha256(
            obj.get("input_digest"), _join(path, "input_digest")
        ),
        "output_digest": _opt_sha256(
            obj.get("output_digest"), _join(path, "output_digest")
        ),
        "output_version": _opt_id(
            obj.get("output_version"), _join(path, "output_version")
        ),
        "presentation_digest": _opt_sha256(
            obj.get("presentation_digest"), _join(path, "presentation_digest")
        ),
        "admitted": _opt_bool(obj.get("admitted"), _join(path, "admitted")),
        "evidence_levels": ev_levels,
        "reasons": _parse_reasons_list(
            obj.get("reasons", ()), _join(path, "reasons")
        ),
    }


def _parse_cell_disp(
    key: str,
    raw: Any,
    path: str,
    *,
    env_exp: str,
    env_exec: str,
    env_obs: str,
    env_batch: str,
    env_rev: int,
) -> dict[str, Any]:
    cid_key = _req_id(key, path)
    obj = _req_closed(
        raw, _CELL_REQUIRED_KEYS, path, optional=_CELL_OPTIONAL_KEYS
    )
    cid = _req_id(obj["cell_id"], _join(path, "cell_id"))
    if cid != cid_key:
        raise InventoryError("invalid_format", _join(path, "cell_id")) from (
            None
        )
    if "experiment_id" in obj:
        if _req_id(obj["experiment_id"], _join(path, "experiment_id")) != (
            env_exp
        ):
            raise InventoryError(
                "invalid_format", _join(path, "experiment_id")
            ) from None
    if "executor_repo" in obj:
        if (
            _req_enum(
                obj["executor_repo"],
                ALLOWED_EXECUTORS,
                _join(path, "executor_repo"),
            )
            != env_exec
        ):
            raise InventoryError(
                "invalid_format", _join(path, "executor_repo")
            ) from None
    if "observation_id" in obj:
        if _req_id(obj["observation_id"], _join(path, "observation_id")) != (
            env_obs
        ):
            raise InventoryError(
                "invalid_format", _join(path, "observation_id")
            ) from None
    if "batch_id" in obj:
        if _req_id(obj["batch_id"], _join(path, "batch_id")) != env_batch:
            raise InventoryError(
                "invalid_format", _join(path, "batch_id")
            ) from None
    if "batch_revision" in obj:
        if (
            _req_int(
                obj["batch_revision"], _join(path, "batch_revision"), minimum=1
            )
            != env_rev
        ):
            raise InventoryError(
                "invalid_format", _join(path, "batch_revision")
            ) from None

    progress = _req_enum(
        obj["progress_state"],
        _ALLOWED_PROGRESS,
        _join(path, "progress_state"),
    )
    terminal = _opt_enum(
        obj["terminal_status"],
        _ALLOWED_TERMINAL,
        _join(path, "terminal_status"),
    )
    if (progress == "terminal") != (terminal is not None):
        raise InventoryError(
            "invalid_format", _join(path, "terminal_status")
        ) from None

    raw_runs = _req_seq(obj.get("runs", ()), _join(path, "runs"))
    runs = [
        _parse_run(item, f"{path}.runs[{idx}]")
        for idx, item in enumerate(raw_runs)
    ]
    ev_levels = (
        _parse_evidence_levels(
            obj["evidence_levels"], _join(path, "evidence_levels")
        )
        if "evidence_levels" in obj
        else {dim: "not_applicable" for dim in c5_audit.EVIDENCE_DIMENSIONS}
    )
    return {
        "cell_id": cid,
        "scenario_id": _opt_id(
            obj.get("scenario_id"), _join(path, "scenario_id")
        ),
        "question_id": _opt_id(
            obj.get("question_id"), _join(path, "question_id")
        ),
        "replicate_id": _opt_id(
            obj.get("replicate_id"), _join(path, "replicate_id")
        ),
        "arm_id": _opt_id(obj.get("arm_id"), _join(path, "arm_id")),
        "progress_state": progress,
        "terminal_status": terminal,
        "observation_mode": _opt_enum(
            obj.get("observation_mode"),
            _ALLOWED_OBS_MODES,
            _join(path, "observation_mode"),
        ),
        "disposition": _req_enum(
            obj["disposition"],
            _ALLOWED_UPSTREAM_DISPOSITIONS,
            _join(path, "disposition"),
        ),
        "admitted": _req_bool(obj["admitted"], _join(path, "admitted")),
        "isolated": _req_bool(obj["isolated"], _join(path, "isolated")),
        "budget": _req_enum(
            obj["budget"], _ALLOWED_BUDGET, _join(path, "budget")
        ),
        "budget_violation": _req_bool(
            obj.get("budget_violation", obj["budget"] == "violated"),
            _join(path, "budget_violation"),
        ),
        "charged": _req_int(obj.get("charged", 0), _join(path, "charged")),
        "pending": _req_int(obj.get("pending", 0), _join(path, "pending")),
        "charged_lower_bound": _req_int(
            obj.get("charged_lower_bound", 0),
            _join(path, "charged_lower_bound"),
        ),
        "known_failures": _req_int(
            obj.get("known_failures", 0), _join(path, "known_failures")
        ),
        "zero_call_verified": _opt_bool(
            obj.get("zero_call_verified"), _join(path, "zero_call_verified")
        ),
        "evidence_levels": ev_levels,
        "runs": runs,
        "reasons": _parse_reasons_list(
            obj.get("reasons", ()), _join(path, "reasons")
        ),
    }


def _parse_receipt_keys(
    raw: Any,
    path: str,
    *,
    env_exp: str,
    env_exec: str,
    env_obs: str,
    env_batch: str,
    env_rev: int,
    env_man_sha: str,
) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, Mapping):
        raise InventoryError("invalid_format", path) from None
    out: dict[str, dict[str, Any]] = {}
    for k, val in raw.items():
        if not isinstance(k, str):
            raise InventoryError("invalid_format", path) from None
        rk_path = _join(path, _safe_key(k))
        cid_k = _req_id(k, rk_path)
        obj = _req_closed(val, _RECEIPT_KEY_REQUIRED, rk_path)
        cid = _req_id(obj["cell_id"], _join(rk_path, "cell_id"))
        if cid != cid_k:
            raise InventoryError(
                "invalid_format", _join(rk_path, "cell_id")
            ) from None
        body = {
            "experiment_id": _req_id(
                obj["experiment_id"], _join(rk_path, "experiment_id")
            ),
            "executor_repo": _req_enum(
                obj["executor_repo"],
                ALLOWED_EXECUTORS,
                _join(rk_path, "executor_repo"),
            ),
            "observation_id": _req_id(
                obj["observation_id"], _join(rk_path, "observation_id")
            ),
            "batch_id": _req_id(obj["batch_id"], _join(rk_path, "batch_id")),
            "batch_revision": _req_int(
                obj["batch_revision"],
                _join(rk_path, "batch_revision"),
                minimum=1,
            ),
            "cell_id": cid,
            "run_id": _opt_id(obj["run_id"], _join(rk_path, "run_id")),
            "manifest_sha256": _req_sha256(
                obj["manifest_sha256"], _join(rk_path, "manifest_sha256")
            ),
            "receipt_digest": _opt_sha256(
                obj["receipt_digest"], _join(rk_path, "receipt_digest")
            ),
            "config_digest": _opt_sha256(
                obj["config_digest"], _join(rk_path, "config_digest")
            ),
            "input_digest": _opt_sha256(
                obj["input_digest"], _join(rk_path, "input_digest")
            ),
            "output_digest": _opt_sha256(
                obj["output_digest"], _join(rk_path, "output_digest")
            ),
            "output_version": _opt_id(
                obj["output_version"], _join(rk_path, "output_version")
            ),
            "presentation_digest": _opt_sha256(
                obj["presentation_digest"],
                _join(rk_path, "presentation_digest"),
            ),
            "witness_ref": _req_id(
                obj["witness_ref"], _join(rk_path, "witness_ref")
            ),
        }
        for field, expected_v in (
            ("experiment_id", env_exp),
            ("executor_repo", env_exec),
            ("observation_id", env_obs),
            ("batch_id", env_batch),
            ("batch_revision", env_rev),
            ("manifest_sha256", env_man_sha),
        ):
            if body[field] != expected_v:
                raise InventoryError(
                    "invalid_format", _join(rk_path, field)
                ) from None
        supplied = _req_sha256(
            obj["receipt_key_digest"], _join(rk_path, "receipt_key_digest")
        )
        if supplied != audit_common.canonical_json_digest(body):
            raise InventoryError(
                "invalid_format", _join(rk_path, "receipt_key_digest")
            ) from None
        out[cid] = {**body, "receipt_key_digest": supplied}
    return out


def _opt_reason(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_reason(value, path)


def _parse_dispatch_ledger(raw: Any, path: str) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, Mapping):
        raise InventoryError("invalid_format", path) from None
    out: dict[str, dict[str, Any]] = {}
    for k, val in raw.items():
        if not isinstance(k, str):
            raise InventoryError("invalid_format", path) from None
        dpath = _join(path, _safe_key(k))
        did_k = _req_id(k, dpath)
        obj = _req_closed(
            val, _DISPATCH_REQUIRED, dpath, optional=_DISPATCH_OPTIONAL
        )
        did = _req_id(obj["dispatch_id"], _join(dpath, "dispatch_id"))
        if did != did_k:
            raise InventoryError(
                "invalid_format", _join(dpath, "dispatch_id")
            ) from None
        _opt_id(obj.get("experiment_id"), _join(dpath, "experiment_id"))
        _opt_enum(
            obj.get("executor_repo"),
            ALLOWED_EXECUTORS,
            _join(dpath, "executor_repo"),
        )
        _opt_id(obj.get("turn_id"), _join(dpath, "turn_id"))
        _opt_int(obj.get("turn_seq"), _join(dpath, "turn_seq"), minimum=1)
        _opt_id(obj.get("call_id"), _join(dpath, "call_id"))
        _opt_int(obj.get("attempt_no"), _join(dpath, "attempt_no"), minimum=1)
        _opt_id(obj.get("call_category"), _join(dpath, "call_category"))
        _opt_bool(
            obj.get("counts_against_tool_budget"),
            _join(dpath, "counts_against_tool_budget"),
        )
        _opt_enum(
            obj.get("delivery_confirmation"),
            _ALLOWED_CONFIRMATIONS,
            _join(dpath, "delivery_confirmation"),
        )
        _opt_enum(
            obj.get("witness_confirmation"),
            _ALLOWED_CONFIRMATIONS,
            _join(dpath, "witness_confirmation"),
        )
        _opt_enum(
            obj.get("delivery_outcome"),
            _ALLOWED_OUTCOMES,
            _join(dpath, "delivery_outcome"),
        )
        _opt_enum(
            obj.get("witness_outcome"),
            _ALLOWED_OUTCOMES,
            _join(dpath, "witness_outcome"),
        )
        _opt_int(
            obj.get("witness_observations"),
            _join(dpath, "witness_observations"),
            minimum=0,
        )
        _opt_int(
            obj.get("lower_bound"), _join(dpath, "lower_bound"), minimum=0
        )
        _opt_bool(obj.get("known_failure"), _join(dpath, "known_failure"))
        _opt_reason(obj.get("status"), _join(dpath, "status"))
        out[did] = {
            "dispatch_id": did,
            "cell_id": _opt_id(obj["cell_id"], _join(dpath, "cell_id")),
            "charged": _req_int(
                obj.get("charged", 0), _join(dpath, "charged")
            ),
            "pending": _req_int(
                obj.get("pending", 0), _join(dpath, "pending")
            ),
            "isolated": _req_bool(
                obj.get("isolated", False), _join(dpath, "isolated")
            ),
        }
    return out


def _parse_stream_ledger(raw: Any, path: str) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, Mapping):
        raise InventoryError("invalid_format", path) from None
    out: dict[str, dict[str, Any]] = {}
    for k, val in raw.items():
        if not isinstance(k, str) or not k.strip():
            raise InventoryError("invalid_format", path) from None
        spath = _join(path, _safe_key(k))
        obj = _req_closed(
            val, _STREAM_REQUIRED, spath, optional=_STREAM_OPTIONAL
        )
        _opt_int(
            obj.get("delivery_last_seq"),
            _join(spath, "delivery_last_seq"),
            minimum=0,
        )
        _opt_int(
            obj.get("witness_last_seq"),
            _join(spath, "witness_last_seq"),
            minimum=0,
        )
        _opt_reason(obj.get("status"), _join(spath, "status"))
        out[k] = {
            "cell_id": _req_id(obj["cell_id"], _join(spath, "cell_id")),
            "producer_id": _req_id(
                obj["producer_id"], _join(spath, "producer_id")
            ),
            "stream_id": _req_id(obj["stream_id"], _join(spath, "stream_id")),
        }
    return out


def _parse_delivery(
    item: Any, *, channel: str, path: str
) -> dict[str, Any]:
    if isinstance(item, c5_audit.Audit):
        try:
            c5_audit.verify_audit_integrity(item, path)
        except c5_audit.AuditError as exc:
            raise InventoryError(exc.code, exc.path) from None
        plain = item.to_dict()
        is_full_audit = True
    elif isinstance(item, Mapping):
        if channel == "manuscript" or item.get("executor_repo") == (
            "manuscript"
        ):
            try:
                c5_audit.reject_bot_fields(item, path)
            except c5_audit.AuditError as exc:
                raise InventoryError(exc.code, exc.path) from None
        plain = _thaw_clean(item, path)
        if "audit_digest" in plain:
            try:
                c5_audit.verify_audit_integrity(plain, path)
            except c5_audit.AuditError as exc:
                raise InventoryError(exc.code, exc.path) from None
            is_full_audit = True
        else:
            _req_closed(
                plain,
                _DELIVERY_REQUIRED_KEYS,
                path,
                optional=_DELIVERY_OPTIONAL_KEYS,
            )
            is_full_audit = False
    else:
        raise InventoryError("invalid_format", path) from None

    if _req_int(plain["schema_version"], _join(path, "schema_version")) != (
        SCHEMA_VERSION
    ):
        raise InventoryError(
            "invalid_format", _join(path, "schema_version")
        ) from None

    exp_id = _req_id(plain["experiment_id"], _join(path, "experiment_id"))
    exec_repo = _req_enum(
        plain["executor_repo"], ALLOWED_EXECUTORS, _join(path, "executor_repo")
    )
    expected_sk = "bot_pack" if exec_repo == "bot" else "manuscript_control"
    if "source_kind" in plain:
        source_kind = _req_enum(
            plain["source_kind"],
            _ALLOWED_SOURCE_KINDS,
            _join(path, "source_kind"),
        )
        if source_kind != expected_sk:
            raise InventoryError(
                "invalid_format", _join(path, "source_kind")
            ) from None
    else:
        source_kind = expected_sk

    obs_id = _req_id(plain["observation_id"], _join(path, "observation_id"))
    batch_id = _req_id(plain["batch_id"], _join(path, "batch_id"))
    batch_rev = _req_int(
        plain["batch_revision"], _join(path, "batch_revision"), minimum=1
    )
    plan_digest = _req_sha256(plain["plan_digest"], _join(path, "plan_digest"))
    proj_digest = _opt_sha256(
        plain.get("projection_digest"), _join(path, "projection_digest")
    )
    man_sha = _req_sha256(
        plain["manifest_sha256"], _join(path, "manifest_sha256")
    )
    cutoff_ts = _opt_ts(plain.get("cutoff_ts"), _join(path, "cutoff_ts"))
    witness_ref = _opt_id(plain.get("witness_ref"), _join(path, "witness_ref"))
    witness_cust = _opt_id(
        plain.get("witness_custodian_id"), _join(path, "witness_custodian_id")
    )
    witness_verified = _req_bool(
        plain["witness_verified"], _join(path, "witness_verified")
    )
    budget = _req_enum(
        plain["budget"], _ALLOWED_BUDGET, _join(path, "budget")
    )
    admitted = _req_bool(plain["admitted"], _join(path, "admitted"))
    isolated = _req_bool(plain["isolated"], _join(path, "isolated"))

    contract_sha = (
        None
        if is_full_audit
        else _opt_sha256(
            plain.get("contract_manifest_sha256"),
            _join(path, "contract_manifest_sha256"),
        )
    )
    exporter_id = (
        None
        if is_full_audit
        else _opt_id(plain.get("exporter_id"), _join(path, "exporter_id"))
    )
    exporter_verified = (
        True
        if is_full_audit
        else _req_bool(
            plain.get("exporter_verified", True),
            _join(path, "exporter_verified"),
        )
    )
    authority_verified = (
        True
        if is_full_audit
        else _req_bool(
            plain.get("authority_verified", True),
            _join(path, "authority_verified"),
        )
    )
    identity_verified = (
        True
        if is_full_audit
        else _req_bool(
            plain.get("identity_verified", True),
            _join(path, "identity_verified"),
        )
    )

    raw_disps = plain["dispositions"]
    if not isinstance(raw_disps, Mapping):
        raise InventoryError(
            "invalid_format", _join(path, "dispositions")
        ) from None
    disps: dict[str, dict[str, Any]] = {}
    for k in sorted(raw_disps.keys(), key=str):
        if not isinstance(k, str):
            raise InventoryError(
                "invalid_format", _join(path, "dispositions")
            ) from None
        cpath = _join(_join(path, "dispositions"), _safe_key(k))
        disps[k] = _parse_cell_disp(
            k,
            raw_disps[k],
            cpath,
            env_exp=exp_id,
            env_exec=exec_repo,
            env_obs=obs_id,
            env_batch=batch_id,
            env_rev=batch_rev,
        )

    rkeys = (
        _parse_receipt_keys(
            plain["receipt_keys"],
            _join(path, "receipt_keys"),
            env_exp=exp_id,
            env_exec=exec_repo,
            env_obs=obs_id,
            env_batch=batch_id,
            env_rev=batch_rev,
            env_man_sha=man_sha,
        )
        if "receipt_keys" in plain
        else {}
    )
    dled = (
        _parse_dispatch_ledger(
            plain["dispatch_ledger"], _join(path, "dispatch_ledger")
        )
        if "dispatch_ledger" in plain
        else {}
    )
    sled = (
        _parse_stream_ledger(
            plain["stream_ledger"], _join(path, "stream_ledger")
        )
        if "stream_ledger" in plain
        else {}
    )
    reasons = _parse_reasons_list(
        plain.get("reasons", ()), _join(path, "reasons")
    )

    canon_payload: dict[str, Any] = {
        "source_kind": source_kind,
        "experiment_id": exp_id,
        "executor_repo": exec_repo,
        "observation_id": obs_id,
        "batch_id": batch_id,
        "batch_revision": batch_rev,
        "plan_digest": plan_digest,
        "projection_digest": proj_digest,
        "manifest_sha256": man_sha,
        "cutoff_ts": cutoff_ts,
        "witness_ref": witness_ref,
        "witness_custodian_id": witness_cust,
        "witness_verified": witness_verified,
        "budget": budget,
        "admitted": admitted,
        "isolated": isolated,
        "contract_manifest_sha256": contract_sha,
        "exporter_id": exporter_id,
        "exporter_verified": exporter_verified,
        "authority_verified": authority_verified,
        "identity_verified": identity_verified,
        "dispositions": disps,
        "receipt_keys": rkeys,
        "dispatch_ledger": dled,
        "stream_ledger": sled,
        "reasons": reasons,
    }
    if is_full_audit:
        canon_payload["audit_digest"] = plain["audit_digest"]
        canon_payload["witness_source_origin"] = plain[
            "witness_source_origin"
        ]
        canon_payload["charged"] = plain["charged"]
        canon_payload["pending"] = plain["pending"]
        canon_payload["charged_lower_bound"] = plain["charged_lower_bound"]
        canon_payload["known_failures"] = plain["known_failures"]
        canon_payload["budget_violation"] = plain["budget_violation"]
        canon_payload["missing_streams"] = list(plain["missing_streams"])
        canon_payload["unregistered_streams"] = list(
            plain["unregistered_streams"]
        )
        canon_payload["missing_dispatches"] = list(plain["missing_dispatches"])
        canon_payload["unwitnessed_dispatches"] = list(
            plain["unwitnessed_dispatches"]
        )
        canon_payload["isolated_dispatches"] = list(
            plain["isolated_dispatches"]
        )
        canon_payload["deduplicated_dispatches"] = list(
            plain["deduplicated_dispatches"]
        )
        canon_payload["zero_call_verified_cells"] = list(
            plain["zero_call_verified_cells"]
        )
        canon_payload["zero_call_unverified_cells"] = list(
            plain["zero_call_unverified_cells"]
        )
    chan_lbl = "batches" if channel == "bot" else "controls"
    return {
        **canon_payload,
        "channel": channel,
        "input_path": f"{chan_lbl}[{_part_key(exec_repo, batch_id)}]",
        "content_digest": audit_common.canonical_json_digest(canon_payload),
    }


def _parse_scores(scores: Rows) -> list[dict[str, Any]]:
    seq = _req_seq(scores, "scores")
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(seq):
        spath = f"scores[{idx}]"
        if not isinstance(item, Mapping):
            raise InventoryError("invalid_format", spath) from None
        plain = _thaw_clean(item, spath)
        is_joint = (
            plain.get("evaluation_form") == "joint_blind"
            or "comparison_id" in plain
            or "verdict" in plain
        )
        if is_joint:
            obj = _req_closed(
                plain,
                _JOINT_SCORE_REQUIRED,
                spath,
                optional=_JOINT_SCORE_OPTIONAL,
            )
            if (
                _req_int(
                    obj["schema_version"], _join(spath, "schema_version")
                )
                != SCHEMA_VERSION
            ):
                raise InventoryError(
                    "invalid_format", _join(spath, "schema_version")
                ) from None
            if (
                "evaluation_form" in obj
                and obj["evaluation_form"] != "joint_blind"
            ):
                raise InventoryError(
                    "invalid_format", _join(spath, "evaluation_form")
                ) from None
            status = _req_enum(
                obj["status"], _ALLOWED_SCORE_STATUS, _join(spath, "status")
            )
            verdict = _opt_enum(
                obj["verdict"], _ALLOWED_VERDICTS, _join(spath, "verdict")
            )
            if status == "scored" and verdict is None:
                raise InventoryError(
                    "invalid_format", _join(spath, "verdict")
                ) from None
            if (
                status in {"unscored", "unadjudicated"}
                and verdict is not None
            ):
                raise InventoryError(
                    "invalid_format", _join(spath, "verdict")
                ) from None
            comp_id = _req_id(
                obj["comparison_id"], _join(spath, "comparison_id")
            )
            l_cid = _req_id(obj["left_cell_id"], _join(spath, "left_cell_id"))
            r_cid = _req_id(
                obj["right_cell_id"], _join(spath, "right_cell_id")
            )
            out.append(
                {
                    "index": idx,
                    "path": f"scores[{comp_id}:{l_cid}:{r_cid}]",
                    "evaluation_form": "joint_blind",
                    "experiment_id": _req_id(
                        obj["experiment_id"], _join(spath, "experiment_id")
                    ),
                    "comparison_id": comp_id,
                    "left_cell_id": l_cid,
                    "right_cell_id": r_cid,
                    "status": status,
                    "verdict": verdict,
                    "left_run_id": _opt_id(
                        obj.get("left_run_id"), _join(spath, "left_run_id")
                    ),
                    "right_run_id": _opt_id(
                        obj.get("right_run_id"), _join(spath, "right_run_id")
                    ),
                    "left_output_version": _opt_id(
                        obj.get("left_output_version"),
                        _join(spath, "left_output_version"),
                    ),
                    "right_output_version": _opt_id(
                        obj.get("right_output_version"),
                        _join(spath, "right_output_version"),
                    ),
                    "verdict_id": _opt_id(
                        obj.get("verdict_id"), _join(spath, "verdict_id")
                    ),
                    "scorer_version": _opt_id(
                        obj.get("scorer_version"),
                        _join(spath, "scorer_version"),
                    ),
                }
            )
        else:
            obj = _req_closed(
                plain,
                _SINGLE_SCORE_REQUIRED,
                spath,
                optional=_SINGLE_SCORE_OPTIONAL,
            )
            if (
                _req_int(
                    obj["schema_version"], _join(spath, "schema_version")
                )
                != SCHEMA_VERSION
            ):
                raise InventoryError(
                    "invalid_format", _join(spath, "schema_version")
                ) from None
            if (
                "evaluation_form" in obj
                and obj["evaluation_form"] != "single_answer"
            ):
                raise InventoryError(
                    "invalid_format", _join(spath, "evaluation_form")
                ) from None
            status = _req_enum(
                obj["status"], _ALLOWED_SCORE_STATUS, _join(spath, "status")
            )
            score_val = _opt_number(obj["score"], _join(spath, "score"))
            if status == "scored" and score_val is None:
                raise InventoryError(
                    "invalid_format", _join(spath, "score")
                ) from None
            if (
                status in {"unscored", "unadjudicated"}
                and score_val is not None
            ):
                raise InventoryError(
                    "invalid_format", _join(spath, "score")
                ) from None
            s_cid = _req_id(obj["cell_id"], _join(spath, "cell_id"))
            out.append(
                {
                    "index": idx,
                    "path": f"scores[{s_cid}]",
                    "evaluation_form": "single_answer",
                    "experiment_id": _req_id(
                        obj["experiment_id"], _join(spath, "experiment_id")
                    ),
                    "cell_id": s_cid,
                    "status": status,
                    "score": score_val,
                    "run_id": _opt_id(
                        obj.get("run_id"), _join(spath, "run_id")
                    ),
                    "output_version": _opt_id(
                        obj.get("output_version"),
                        _join(spath, "output_version"),
                    ),
                    "output_digest": _opt_sha256(
                        obj.get("output_digest"),
                        _join(spath, "output_digest"),
                    ),
                    "score_id": _opt_id(
                        obj.get("score_id"), _join(spath, "score_id")
                    ),
                    "scorer_version": _opt_id(
                        obj.get("scorer_version"),
                        _join(spath, "scorer_version"),
                    ),
                }
            )
    return out


def _parse_global_integrity(raw: Row | None) -> dict[str, Any]:
    if raw is None:
        return {
            "common_manifest_valid": True,
            "shared_exporter_valid": True,
            "global_identity_valid": True,
            "global_authorization_valid": True,
            "revoked_authority_refs": frozenset(),
            "compromised_exporter_ids": frozenset(),
            "reason_codes": (),
        }
    if not isinstance(raw, Mapping):
        raise InventoryError("invalid_format", "global_integrity") from None
    plain = _thaw_clean(raw, "global_integrity")
    obj = _req_closed(
        plain,
        _GLOBAL_INTEGRITY_REQUIRED,
        "global_integrity",
        optional=_GLOBAL_INTEGRITY_OPTIONAL,
    )
    if (
        _req_int(obj["schema_version"], "global_integrity.schema_version")
        != SCHEMA_VERSION
    ):
        raise InventoryError(
            "invalid_format", "global_integrity.schema_version"
        ) from None
    rev_refs = _req_seq(
        obj.get("revoked_authority_refs", ()),
        "global_integrity.revoked_authority_refs",
    )
    comp_exps = _req_seq(
        obj.get("compromised_exporter_ids", ()),
        "global_integrity.compromised_exporter_ids",
    )
    rcodes = _req_seq(
        obj.get("reason_codes", ()), "global_integrity.reason_codes"
    )
    return {
        "common_manifest_valid": _req_bool(
            obj.get("common_manifest_valid", True),
            "global_integrity.common_manifest_valid",
        ),
        "shared_exporter_valid": _req_bool(
            obj.get("shared_exporter_valid", True),
            "global_integrity.shared_exporter_valid",
        ),
        "global_identity_valid": _req_bool(
            obj.get("global_identity_valid", True),
            "global_integrity.global_identity_valid",
        ),
        "global_authorization_valid": _req_bool(
            obj.get("global_authorization_valid", True),
            "global_integrity.global_authorization_valid",
        ),
        "revoked_authority_refs": frozenset(
            _req_id(x, f"global_integrity.revoked_authority_refs[{i}]")
            for i, x in enumerate(rev_refs)
        ),
        "compromised_exporter_ids": frozenset(
            _req_id(x, f"global_integrity.compromised_exporter_ids[{i}]")
            for i, x in enumerate(comp_exps)
        ),
        "reason_codes": tuple(
            _req_enum(
                x, GLOBAL_FAILURE_CODES, f"global_integrity.reason_codes[{i}]"
            )
            for i, x in enumerate(rcodes)
        ),
    }


# ---------------------------------------------------------------------------
# Section 4.3 business retry chain & unique final delivery version validation
# ---------------------------------------------------------------------------


def _validate_retry_chain_and_final_version(
    *,
    cell_id: str,
    executor_repo: str,
    cell_snap: dict[str, Any],
    receipt_key: dict[str, Any] | None,
    max_business_attempts: int,
    canonical_output_role: str,
    max_turns: int,
    base_path: str,
) -> tuple[bool, dict[str, Any] | None, list[dict[str, Any]]]:
    """Validate section 4.3 retry chain & resolve unique final delivery run."""
    reasons: list[dict[str, Any]] = []
    runs = cell_snap["runs"]
    if cell_snap["progress_state"] == "not_run":
        if runs:
            reasons.append(
                c5_audit.make_reason(
                    "not_run_with_runs", f"{base_path}.runs", "cell", cell_id
                )
            )
            return False, None, reasons
        return True, None, reasons

    seen_run_ids: set[str] = set()
    prior_graph: dict[str, tuple[int, str | None]] = {}
    for idx, run in enumerate(runs):
        rid = run["run_id"]
        if rid in seen_run_ids:
            reasons.append(
                c5_audit.make_reason(
                    "duplicate_run_id",
                    f"{base_path}.runs[{idx}].run_id",
                    "cell",
                    cell_id,
                )
            )
            reasons.append(
                c5_audit.make_reason(
                    "identifier_conflict",
                    f"{base_path}.runs[{idx}].run_id",
                    "cell",
                    cell_id,
                )
            )
        else:
            prior_graph[rid] = (idx, run["prior_run_id"])
        seen_run_ids.add(rid)
        if run["prior_run_id"] == rid:
            reasons.append(
                c5_audit.make_reason(
                    "retry_chain_cycle",
                    f"{base_path}.runs[{idx}].prior_run_id",
                    "run",
                    rid,
                )
            )
            reasons.append(
                c5_audit.make_reason(
                    "retry_chain_broken",
                    f"{base_path}.runs[{idx}].prior_run_id",
                    "run",
                    rid,
                )
            )
            reasons.append(
                c5_audit.make_reason(
                    "identifier_conflict",
                    f"{base_path}.runs[{idx}].prior_run_id",
                    "cell",
                    cell_id,
                )
            )

    # Full run-graph directed cycle check (all roles, including replays)
    visit_state: dict[str, int] = {}
    for start_rid, (start_idx, _) in prior_graph.items():
        if visit_state.get(start_rid, 0) != 0:
            continue
        trail: list[str] = []
        cur: str | None = start_rid
        while cur is not None and cur in prior_graph:
            st = visit_state.get(cur, 0)
            if st == 1:
                reasons.append(
                    c5_audit.make_reason(
                        "retry_chain_cycle",
                        f"{base_path}.runs[{start_idx}].prior_run_id",
                        "cell",
                        cell_id,
                    )
                )
                reasons.append(
                    c5_audit.make_reason(
                        "retry_chain_broken",
                        f"{base_path}.runs[{start_idx}].prior_run_id",
                        "cell",
                        cell_id,
                    )
                )
                reasons.append(
                    c5_audit.make_reason(
                        "identifier_conflict",
                        f"{base_path}.runs[{start_idx}].prior_run_id",
                        "cell",
                        cell_id,
                    )
                )
                break
            if st == 2:
                break
            visit_state[cur] = 1
            trail.append(cur)
            cur = prior_graph[cur][1]
        for node in trail:
            visit_state[node] = 2

    biz_runs: list[tuple[int, dict[str, Any]]] = [
        (idx, r) for idx, r in enumerate(runs) if r["run_role"] in (
            _BUSINESS_RUN_ROLES
        )
    ]
    if not biz_runs:
        if (
            cell_snap["terminal_status"] == "succeeded"
            or cell_snap["admitted"] is True
            or len(runs) > 0
        ):
            reasons.append(
                c5_audit.make_reason(
                    "missing_business_run",
                    f"{base_path}.runs",
                    "cell",
                    cell_id,
                )
            )
            return False, None, reasons
        return len(reasons) == 0, None, reasons

    has_turn_ids = any(r["turn_id"] is not None for _, r in biz_runs)
    has_missing_tid = any(r["turn_id"] is None for _, r in biz_runs)
    if has_turn_ids and has_missing_tid:
        reasons.append(
            c5_audit.make_reason(
                "retry_chain_broken", f"{base_path}.runs", "cell", cell_id
            )
        )
        return False, None, reasons

    turn_groups: dict[tuple[int, str], list[tuple[int, dict[str, Any]]]] = {}
    turn_seq_by_tid: dict[str, int] = {}
    tid_by_turn_seq: dict[int, str] = {}
    for idx, run in biz_runs:
        if has_turn_ids:
            tid = str(run["turn_id"])
            tseq = 1 if run["turn_seq"] is None else int(run["turn_seq"])
            if tseq > max_turns:
                reasons.append(
                    c5_audit.make_reason(
                        "max_turns_exceeded",
                        f"{base_path}.runs[{idx}].turn_seq",
                        "cell",
                        cell_id,
                    )
                )
            if tid in turn_seq_by_tid and turn_seq_by_tid[tid] != tseq:
                reasons.append(
                    c5_audit.make_reason(
                        "retry_chain_broken",
                        f"{base_path}.runs[{idx}].turn_seq",
                        "cell",
                        cell_id,
                    )
                )
            if tseq in tid_by_turn_seq and tid_by_turn_seq[tseq] != tid:
                reasons.append(
                    c5_audit.make_reason(
                        "retry_chain_fork",
                        f"{base_path}.runs[{idx}].turn_id",
                        "cell",
                        cell_id,
                    )
                )
                reasons.append(
                    c5_audit.make_reason(
                        "identifier_conflict",
                        f"{base_path}.runs[{idx}].turn_id",
                        "cell",
                        cell_id,
                    )
                )
            turn_seq_by_tid[tid] = tseq
            tid_by_turn_seq[tseq] = tid
            gkey = (tseq, tid)
        else:
            if run["turn_seq"] is not None and int(run["turn_seq"]) > (
                max_turns
            ):
                reasons.append(
                    c5_audit.make_reason(
                        "max_turns_exceeded",
                        f"{base_path}.runs[{idx}].turn_seq",
                        "cell",
                        cell_id,
                    )
                )
            gkey = (1, "__default__")
        turn_groups.setdefault(gkey, []).append((idx, run))

    if len(turn_groups) > max_turns:
        reasons.append(
            c5_audit.make_reason(
                "max_turns_exceeded", f"{base_path}.runs", "cell", cell_id
            )
        )

    final_by_turn: list[tuple[tuple[int, str], dict[str, Any] | None]] = []
    for gkey in sorted(turn_groups.keys()):
        group = turn_groups[gkey]
        attempt_map: dict[int, tuple[int, dict[str, Any]]] = {}
        seen_priors: set[str] = set()
        group_ok = True

        for idx, run in group:
            rpath = f"{base_path}.runs[{idx}]"
            att_no = run["business_attempt_no"]
            role = run["run_role"]
            prior = run["prior_run_id"]
            if att_no > max_business_attempts:
                group_ok = False
                reasons.append(
                    c5_audit.make_reason(
                        "max_business_attempts_exceeded",
                        f"{rpath}.business_attempt_no",
                        "run",
                        run["run_id"],
                    )
                )
                reasons.append(
                    c5_audit.make_reason(
                        "unplanned_rerun",
                        f"{rpath}.business_attempt_no",
                        "run",
                        run["run_id"],
                    )
                )
            if role == "primary" and (att_no != 1 or prior is not None):
                group_ok = False
                reasons.append(
                    c5_audit.make_reason(
                        "retry_chain_broken",
                        f"{rpath}.business_attempt_no",
                        "run",
                        run["run_id"],
                    )
                )
            if role == "retry" and att_no < 2:
                group_ok = False
                reasons.append(
                    c5_audit.make_reason(
                        "retry_chain_broken",
                        f"{rpath}.business_attempt_no",
                        "run",
                        run["run_id"],
                    )
                )
            if att_no in attempt_map:
                group_ok = False
                reasons.append(
                    c5_audit.make_reason(
                        "retry_chain_fork",
                        f"{rpath}.business_attempt_no",
                        "cell",
                        cell_id,
                    )
                )
                reasons.append(
                    c5_audit.make_reason(
                        "identifier_conflict",
                        f"{rpath}.business_attempt_no",
                        "cell",
                        cell_id,
                    )
                )
            else:
                attempt_map[att_no] = (idx, run)
            if prior is not None:
                if prior in seen_priors:
                    group_ok = False
                    reasons.append(
                        c5_audit.make_reason(
                            "retry_chain_fork",
                            f"{rpath}.prior_run_id",
                            "cell",
                            cell_id,
                        )
                    )
                    reasons.append(
                        c5_audit.make_reason(
                            "identifier_conflict",
                            f"{rpath}.prior_run_id",
                            "cell",
                            cell_id,
                        )
                    )
                seen_priors.add(prior)

        sorted_nos = sorted(attempt_map.keys())
        is_single_control = executor_repo == "manuscript" and len(group) == 1
        if is_single_control:
            only_idx, only_run = group[0]
            other_turn_run_ids = {
                r["run_id"]
                for gk2, grp2 in turn_groups.items()
                if gk2 != gkey
                for _, r in grp2
            } | {
                r["run_id"]
                for r in runs
                if has_turn_ids
                and r["turn_id"] is not None
                and r["turn_id"] != only_run["turn_id"]
            }
            if only_run["business_attempt_no"] > 1:
                if (
                    only_run["prior_run_id"] is None
                    or only_run["prior_run_id"] in other_turn_run_ids
                ):
                    group_ok = False
                    reasons.append(
                        c5_audit.make_reason(
                            "retry_chain_broken",
                            f"{base_path}.runs[{only_idx}].prior_run_id",
                            "run",
                            only_run["run_id"],
                        )
                    )
                rec_lvl = only_run["evidence_levels"]["recovery"]
                if rec_lvl not in {"authorized_attestation", "raw_recomputed"}:
                    group_ok = False
                    reasons.append(
                        c5_audit.make_reason(
                            "recovery_unverified",
                            f"{base_path}.runs[{only_idx}].evidence_levels"
                            ".recovery",
                            "run",
                            only_run["run_id"],
                        )
                    )
        else:
            expected_nos = list(range(1, len(sorted_nos) + 1))
            if sorted_nos != expected_nos:
                group_ok = False
                reasons.append(
                    c5_audit.make_reason(
                        "retry_chain_broken",
                        f"{base_path}.runs",
                        "cell",
                        cell_id,
                    )
                )
            else:
                for k in range(2, len(sorted_nos) + 1):
                    idx_k, run_k = attempt_map[k]
                    _, prev_run = attempt_map[k - 1]
                    if run_k["prior_run_id"] != prev_run["run_id"]:
                        group_ok = False
                        reasons.append(
                            c5_audit.make_reason(
                                "retry_chain_broken",
                                f"{base_path}.runs[{idx_k}].prior_run_id",
                                "run",
                                run_k["run_id"],
                            )
                        )

        delivered_runs = [
            (idx, r) for idx, r in group if r["delivered"] is True
        ]
        succeeded_runs = [
            (idx, r) for idx, r in group if r["run_status"] == "succeeded"
        ]
        if len(delivered_runs) > 1:
            group_ok = False
            reasons.append(
                c5_audit.make_reason(
                    "conflicting_final_versions",
                    f"{base_path}.runs",
                    "cell",
                    cell_id,
                )
            )
            reasons.append(
                c5_audit.make_reason(
                    "identifier_conflict",
                    f"{base_path}.runs",
                    "cell",
                    cell_id,
                )
            )
        if len(succeeded_runs) > 1:
            group_ok = False
            reasons.append(
                c5_audit.make_reason(
                    "conflicting_final_versions",
                    f"{base_path}.runs",
                    "cell",
                    cell_id,
                )
            )
            reasons.append(
                c5_audit.make_reason(
                    "unplanned_rerun",
                    f"{base_path}.runs",
                    "cell",
                    cell_id,
                )
            )
            reasons.append(
                c5_audit.make_reason(
                    "identifier_conflict",
                    f"{base_path}.runs",
                    "cell",
                    cell_id,
                )
            )
        elif len(succeeded_runs) == 1 and sorted_nos:
            _, s_run = succeeded_runs[0]
            if s_run["business_attempt_no"] < sorted_nos[-1]:
                group_ok = False
                reasons.append(
                    c5_audit.make_reason(
                        "unplanned_rerun",
                        f"{base_path}.runs",
                        "cell",
                        cell_id,
                    )
                )
                reasons.append(
                    c5_audit.make_reason(
                        "conflicting_final_versions",
                        f"{base_path}.runs",
                        "cell",
                        cell_id,
                    )
                )

        if sorted_nos:
            last_no = sorted_nos[-1]
            for att_no, (idx_p, prev_r) in attempt_map.items():
                if att_no < last_no and (
                    prev_r["progress_state"] != "terminal"
                    or prev_r["run_status"]
                    not in {"failed", "timed_out", "cancelled"}
                    or prev_r["delivered"] is True
                ):
                    group_ok = False
                    reasons.append(
                        c5_audit.make_reason(
                            "unplanned_rerun",
                            f"{base_path}.runs[{idx_p}].run_status",
                            "cell",
                            cell_id,
                        )
                    )
                    reasons.append(
                        c5_audit.make_reason(
                            "conflicting_final_versions",
                            f"{base_path}.runs[{idx_p}].run_status",
                            "cell",
                            cell_id,
                        )
                    )
                    reasons.append(
                        c5_audit.make_reason(
                            "identifier_conflict",
                            f"{base_path}.runs[{idx_p}].run_status",
                            "cell",
                            cell_id,
                        )
                    )
            if len(delivered_runs) == 1:
                d_idx, d_run = delivered_runs[0]
                if d_run["business_attempt_no"] < last_no or (
                    len(succeeded_runs) == 1
                    and succeeded_runs[0][1]["run_id"] != d_run["run_id"]
                ):
                    group_ok = False
                    reasons.append(
                        c5_audit.make_reason(
                            "conflicting_final_versions",
                            f"{base_path}.runs[{d_idx}].delivered",
                            "cell",
                            cell_id,
                        )
                    )
                    reasons.append(
                        c5_audit.make_reason(
                            "identifier_conflict",
                            f"{base_path}.runs[{d_idx}].delivered",
                            "cell",
                            cell_id,
                        )
                    )

        chosen_turn_run: dict[str, Any] | None = None
        if group_ok:
            if len(delivered_runs) == 1:
                chosen_turn_run = delivered_runs[0][1]
            elif sorted_nos:
                chosen_turn_run = attempt_map[sorted_nos[-1]][1]
            if (
                chosen_turn_run is not None
                and chosen_turn_run["output_role"] is not None
                and chosen_turn_run["output_role"] != canonical_output_role
            ):
                group_ok = False
                reasons.append(
                    c5_audit.make_reason(
                        "output_role_mismatch",
                        f"{base_path}.runs",
                        "run",
                        chosen_turn_run["run_id"],
                    )
                )
                chosen_turn_run = None

        final_by_turn.append((gkey, chosen_turn_run))

    if reasons:
        return False, None, reasons

    selected = next(
        (
            tr
            for _, tr in reversed(final_by_turn)
            if tr is not None and tr["delivered"] is True
        ),
        final_by_turn[-1][1] if final_by_turn else None,
    )
    if selected is not None and receipt_key is not None:
        rk_run = receipt_key["run_id"]
        if rk_run is not None and rk_run != selected["run_id"]:
            reasons.append(
                c5_audit.make_reason(
                    "conflicting_final_versions",
                    f"{base_path}.receipt_key",
                    "cell",
                    cell_id,
                )
            )
            reasons.append(
                c5_audit.make_reason(
                    "identifier_conflict",
                    f"{base_path}.receipt_key",
                    "cell",
                    cell_id,
                )
            )
            return False, None, reasons
        if (
            receipt_key["output_digest"] is not None
            and selected["output_digest"] is not None
            and receipt_key["output_digest"] != selected["output_digest"]
        ):
            reasons.append(
                c5_audit.make_reason(
                    "conflicting_final_versions",
                    f"{base_path}.receipt_key.output_digest",
                    "cell",
                    cell_id,
                )
            )
            return False, None, reasons
        if (
            receipt_key["output_version"] is not None
            and selected["output_version"] is not None
            and receipt_key["output_version"] != selected["output_version"]
        ):
            reasons.append(
                c5_audit.make_reason(
                    "conflicting_final_versions",
                    f"{base_path}.receipt_key.output_version",
                    "cell",
                    cell_id,
                )
            )
            return False, None, reasons

    return True, selected, reasons


def _choose_primary_disposition(
    *,
    global_blocked: bool,
    isolated: bool,
    delivered: bool,
    progress_state: str | None,
    budget: str | None,
    upstream_disposition: str | None,
    observation_mode: str | None,
    admitted: bool,
    scored: bool,
) -> str:
    if global_blocked:
        return "blocked_global"
    if isolated:
        return "isolated"
    if not delivered:
        return "missing_delivery"
    if progress_state == "not_run":
        return "not_run" if budget == "verified" else "unverified"
    if budget == "violated" or upstream_disposition == "budget_violated":
        return "budget_violated"
    if budget == "unverified" or upstream_disposition == "unverified":
        return "unverified"
    if observation_mode == "synthetic" or upstream_disposition == (
        "synthetic_only"
    ):
        return "synthetic_only"
    if upstream_disposition == "missing_evidence":
        return "missing_evidence"
    if upstream_disposition == "non_attributable":
        return "non_attributable"
    if admitted:
        return "admitted_scored" if scored else "unscored"
    return "unverified"


# ---------------------------------------------------------------------------
# Public API: reconcile(plan, batches, controls) -> Audit
# ---------------------------------------------------------------------------


def reconcile(
    plan: Row,
    batches: DeliveryInputs,
    controls: DeliveryInputs,
    *,
    scores: Rows = (),
    global_integrity: Row | None = None,
) -> Audit:
    """Left-join frozen plan with unique-revision Bot & Manuscript deliveries.

    Never auto-selects between competing batch revisions or conflicting final
    versions; isolates both on conflict and never replaces missing planned
    cells with unexpected records or rebuilds cohorts from score unions.
    """
    try:
        frozen_plan = c5_plan.freeze_plan(plan)
    except c5_plan.PlanContractError as exc:
        raise InventoryError(exc.code, exc.path) from None

    exp_id = str(frozen_plan["experiment_id"])
    plan_ver = str(frozen_plan["plan_version"])
    plan_digest = str(frozen_plan["plan_digest"])
    planned_batches = tuple(str(b) for b in frozen_plan["batches"])
    planned_batch_set = frozenset(planned_batches)
    scenarios_by_id = {
        str(sc["scenario_id"]): sc for sc in frozen_plan["scenarios"]
    }
    cells_by_id = {str(c["cell_id"]): c for c in frozen_plan["cells"]}
    retry_rules = frozen_plan["retry_and_output_rules"]
    max_attempts = int(retry_rules["max_business_attempts"])
    canonical_role = str(retry_rules["canonical_output_role"])
    eval_proto = frozen_plan["evaluation_protocol"]
    eval_form = str(eval_proto["evaluation_form"])
    scorer_ver = str(eval_proto["scorer_version"])

    # Partition planned cells by (executor_repo, batch_id) & verify disjoint
    expected_by_part: dict[tuple[str, str], tuple[str, ...]] = {}
    expected_proj_digest: dict[tuple[str, str], str] = {}
    for ex in sorted(ALLOWED_EXECUTORS):
        for bid in planned_batches:
            cids = tuple(
                sorted(
                    cid
                    for cid, c in cells_by_id.items()
                    if c["executor_repo"] == ex and c["batch_id"] == bid
                )
            )
            expected_by_part[(ex, bid)] = cids
            expected_proj_digest[(ex, bid)] = str(
                c5_plan.project(frozen_plan, ex, bid)["projection_digest"]
            )

    planned_bot = frozenset(
        cid for cid, c in cells_by_id.items() if c["executor_repo"] == "bot"
    )
    planned_man = frozenset(
        cid
        for cid, c in cells_by_id.items()
        if c["executor_repo"] == "manuscript"
    )
    intersection = len(planned_bot & planned_man)
    if intersection != 0 or (planned_bot | planned_man) != frozenset(
        cells_by_id
    ):
        raise InventoryError(
            "partition_invariant_violation", "cells"
        ) from None

    # Parse all inputs under closed schemas
    b_seq = _req_seq(batches, "batches")
    c_seq = _req_seq(controls, "controls")
    parsed_deliveries: list[dict[str, Any]] = []
    for idx, item in enumerate(b_seq):
        parsed_deliveries.append(
            _parse_delivery(item, channel="bot", path=f"batches[{idx}]")
        )
    for idx, item in enumerate(c_seq):
        parsed_deliveries.append(
            _parse_delivery(
                item, channel="manuscript", path=f"controls[{idx}]"
            )
        )
    parsed_scores = _parse_scores(scores)
    g_integ = _parse_global_integrity(global_integrity)

    all_reasons: list[dict[str, Any]] = []
    global_reasons: list[dict[str, Any]] = []
    batch_reasons: dict[tuple[str, str], list[dict[str, Any]]] = {
        pk: [] for pk in expected_by_part
    }
    cell_reasons: dict[str, list[dict[str, Any]]] = {
        cid: [] for cid in cells_by_id
    }
    isolated_cells_set: set[str] = set()
    blocked_parts: set[tuple[str, str]] = set()
    isolated_parts: set[tuple[str, str]] = set()
    conflicted_parts: set[tuple[str, str]] = set()
    cross_exec_cells: set[str] = set()

    unexpected_by_cell: dict[str, dict[str, Any]] = {}
    unexpected_batches: list[dict[str, Any]] = []

    def _record_unexpected(
        cell_id: str,
        *,
        source: str,
        executor_repo: str | None,
        batch_id: str | None,
        batch_revision: int | None,
        reason_code: str,
        path: str,
    ) -> None:
        entry = unexpected_by_cell.setdefault(
            cell_id,
            {
                "cell_id": cell_id,
                "sources": [],
                "occurrences": [],
                "replaced": False,
            },
        )
        if source not in entry["sources"]:
            entry["sources"].append(source)
        occ = {
            "source": source,
            "executor_repo": executor_repo,
            "batch_id": batch_id,
            "batch_revision": batch_revision,
            "reason_code": reason_code,
        }
        if occ not in entry["occurrences"]:
            entry["occurrences"].append(occ)
        all_reasons.append(
            c5_audit.make_reason(reason_code, path, "unexpected_cell", cell_id)
        )

    def _add_global(code: str, path: str, obj_id: str | None = None) -> None:
        r = c5_audit.make_reason(code, path, "experiment", obj_id or exp_id)
        global_reasons.append(r)
        all_reasons.append(r)

    # Step 3: Global / shared integrity checks (section 9.3)
    if not g_integ["common_manifest_valid"]:
        _add_global(
            "common_manifest_failure", "global_integrity.common_manifest_valid"
        )
    if not g_integ["shared_exporter_valid"]:
        _add_global(
            "shared_exporter_failure", "global_integrity.shared_exporter_valid"
        )
    if not g_integ["global_identity_valid"]:
        _add_global(
            "global_identity_failure", "global_integrity.global_identity_valid"
        )
    if not g_integ["global_authorization_valid"]:
        _add_global(
            "global_authorization_failure",
            "global_integrity.global_authorization_valid",
        )
    for rcode in g_integ["reason_codes"]:
        if rcode in GLOBAL_FAILURE_CODES:
            _add_global(rcode, "global_integrity.reason_codes")

    obs_ids = {d["observation_id"] for d in parsed_deliveries}
    resolved_obs_id = next(iter(obs_ids)) if len(obs_ids) == 1 else None
    if len(obs_ids) > 1:
        _add_global("observation_window_mismatch", "deliveries.observation_id")

    required_parts = {
        pk for pk, cids in expected_by_part.items() if len(cids) > 0
    }
    delivered_plan_parts = {
        (d["executor_repo"], d["batch_id"])
        for d in parsed_deliveries
        if d["executor_repo"] == d["channel"]
        and d["batch_id"] in planned_batch_set
    }
    if parsed_deliveries and (
        len(delivered_plan_parts) >= 2
        or (required_parts and required_parts <= delivered_plan_parts)
    ):
        if all(d["plan_digest"] != plan_digest for d in parsed_deliveries):
            _add_global("common_manifest_failure", "plan.plan_digest")
        if all(d["experiment_id"] != exp_id for d in parsed_deliveries):
            _add_global("common_manifest_failure", "plan.experiment_id")

    bot_contract_shas = {
        d["contract_manifest_sha256"]
        for d in parsed_deliveries
        if d["executor_repo"] == "bot"
        and d["contract_manifest_sha256"] is not None
    }
    if len(bot_contract_shas) > 1:
        _add_global(
            "shared_contract_manifest_mismatch",
            "batches.contract_manifest_sha256",
        )

    compromised_exporters: set[str] = set(g_integ["compromised_exporter_ids"])
    for d in parsed_deliveries:
        if not d["exporter_verified"]:
            if d["exporter_id"] is None:
                _add_global(
                    "shared_exporter_failure",
                    f"{d['input_path']}.exporter_verified",
                )
            else:
                compromised_exporters.add(d["exporter_id"])
        if not d["authority_verified"]:
            _add_global(
                "global_authorization_failure",
                f"{d['input_path']}.authority_verified",
            )
        if not d["identity_verified"]:
            _add_global(
                "global_identity_failure",
                f"{d['input_path']}.identity_verified",
            )
        for rsn in d["reasons"]:
            if rsn["code"] in GLOBAL_FAILURE_CODES:
                _add_global(rsn["code"], f"{d['input_path']}.reasons")

    # Step 4: Group deliveries by (executor_repo, batch_id), handle swaps/dups
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in parsed_deliveries:
        exec_repo = d["executor_repo"]
        bid = d["batch_id"]
        dpath = d["input_path"]
        if exec_repo != d["channel"]:
            r_chan = c5_audit.make_reason(
                "wrong_executor_channel",
                f"{dpath}.executor_repo",
                "batch",
                _part_key(exec_repo, bid),
            )
            all_reasons.append(r_chan)
            if (exec_repo, bid) in batch_reasons:
                batch_reasons[(exec_repo, bid)].append(r_chan)
                blocked_parts.add((exec_repo, bid))
                isolated_parts.add((exec_repo, bid))
            if (d["channel"], bid) in batch_reasons:
                batch_reasons[(d["channel"], bid)].append(r_chan)
                blocked_parts.add((d["channel"], bid))
            for cid in sorted(d["dispositions"].keys()):
                if cid in cells_by_id:
                    owner_pk = (
                        cells_by_id[cid]["executor_repo"],
                        cells_by_id[cid]["batch_id"],
                    )
                    cross_exec_cells.add(cid)
                    isolated_cells_set.add(cid)
                    blocked_parts.add(owner_pk)
                    cell_reasons[cid].append(r_chan)
                    r_we = c5_audit.make_reason(
                        "wrong_executor",
                        f"{dpath}.dispositions.{_safe_key(cid)}",
                        "cell",
                        cid,
                    )
                    cell_reasons[cid].append(r_we)
                    batch_reasons[owner_pk].append(r_we)
                    all_reasons.append(r_we)
                else:
                    _record_unexpected(
                        cid,
                        source="delivery",
                        executor_repo=exec_repo,
                        batch_id=bid,
                        batch_revision=d["batch_revision"],
                        reason_code="unexpected_cell",
                        path=f"{dpath}.dispositions.{_safe_key(cid)}",
                    )
            continue

        if bid not in planned_batch_set:
            r_ub = c5_audit.make_reason(
                "unexpected_batch",
                f"{dpath}.batch_id",
                "batch",
                _part_key(exec_repo, bid),
            )
            all_reasons.append(r_ub)
            ub_entry = {
                "executor_repo": exec_repo,
                "batch_id": bid,
                "batch_revision": d["batch_revision"],
                "manifest_sha256": d["manifest_sha256"],
                "cell_ids": sorted(d["dispositions"].keys()),
            }
            if ub_entry not in unexpected_batches:
                unexpected_batches.append(ub_entry)
            for cid in sorted(d["dispositions"].keys()):
                if cid in cells_by_id:
                    isolated_cells_set.add(cid)
                    owner_pk = (
                        cells_by_id[cid]["executor_repo"],
                        cells_by_id[cid]["batch_id"],
                    )
                    blocked_parts.add(owner_pk)
                    r_wb = c5_audit.make_reason(
                        "wrong_batch_delivery",
                        f"{dpath}.dispositions.{_safe_key(cid)}",
                        "cell",
                        cid,
                    )
                    cell_reasons[cid].append(r_wb)
                    batch_reasons[owner_pk].append(r_wb)
                    all_reasons.append(r_wb)
                else:
                    _record_unexpected(
                        cid,
                        source="delivery",
                        executor_repo=exec_repo,
                        batch_id=bid,
                        batch_revision=d["batch_revision"],
                        reason_code="unexpected_cell",
                        path=f"{dpath}.dispositions.{_safe_key(cid)}",
                    )
            continue

        grouped.setdefault((exec_repo, bid), []).append(d)

    idempotent_retransmissions = 0
    accepted_part_delivery: dict[tuple[str, str], dict[str, Any]] = {}
    part_retrans_count: dict[tuple[str, str], int] = {
        pk: 0 for pk in expected_by_part
    }
    owner_cell_delivery: dict[
        str, tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]
    ] = {}
    accepted_cells_by_exec: dict[str, set[str]] = {
        "bot": set(),
        "manuscript": set(),
    }

    for pk in sorted(expected_by_part.keys()):
        exec_repo, bid = pk
        pk_lbl = _part_key(exec_repo, bid)
        items = grouped.get(pk, [])
        if not items:
            continue

        # Deduplicate exact idempotent retransmissions by canonical digest
        by_digest: dict[str, dict[str, Any]] = {}
        for d in items:
            cdig = d["content_digest"]
            if cdig in by_digest:
                idempotent_retransmissions += 1
                part_retrans_count[pk] += 1
            else:
                by_digest[cdig] = d

        unique_items = list(by_digest.values())
        if len(unique_items) > 1:
            revs = {d["batch_revision"] for d in unique_items}
            code = (
                "multiple_batch_revisions"
                if len(revs) > 1
                else "conflicting_batch_content"
            )
            r_conf = c5_audit.make_reason(
                code, f"batches[{pk_lbl}]", "batch", pk_lbl
            )
            r_id = c5_audit.make_reason(
                "identifier_conflict", f"batches[{pk_lbl}]", "batch", pk_lbl
            )
            batch_reasons[pk].extend([r_conf, r_id])
            all_reasons.extend([r_conf, r_id])
            blocked_parts.add(pk)
            isolated_parts.add(pk)
            conflicted_parts.add(pk)
            for cid in expected_by_part[pk]:
                isolated_cells_set.add(cid)
                cell_reasons[cid].extend([r_conf, r_id])
            # Also scan any foreign / unexpected cells inside conflicting items
            for d in unique_items:
                for cid in sorted(d["dispositions"].keys()):
                    cpath = f"{d['input_path']}.dispositions.{_safe_key(cid)}"
                    if cid not in cells_by_id:
                        _record_unexpected(
                            cid,
                            source="delivery",
                            executor_repo=exec_repo,
                            batch_id=bid,
                            batch_revision=d["batch_revision"],
                            reason_code="unexpected_cell",
                            path=cpath,
                        )
                    elif cells_by_id[cid]["executor_repo"] != exec_repo:
                        owner_pk = (
                            str(cells_by_id[cid]["executor_repo"]),
                            str(cells_by_id[cid]["batch_id"]),
                        )
                        cross_exec_cells.add(cid)
                        isolated_cells_set.add(cid)
                        blocked_parts.add(owner_pk)
                        r_we = c5_audit.make_reason(
                            "wrong_executor", cpath, "cell", cid
                        )
                        cell_reasons[cid].append(r_we)
                        batch_reasons[owner_pk].append(r_we)
                        all_reasons.append(r_we)
                    elif cells_by_id[cid]["batch_id"] != bid:
                        owner_pk = (
                            str(cells_by_id[cid]["executor_repo"]),
                            str(cells_by_id[cid]["batch_id"]),
                        )
                        isolated_cells_set.add(cid)
                        blocked_parts.add(owner_pk)
                        r_wb = c5_audit.make_reason(
                            "wrong_batch_delivery", cpath, "cell", cid
                        )
                        cell_reasons[cid].append(r_wb)
                        batch_reasons[owner_pk].append(r_wb)
                        all_reasons.append(r_wb)
            continue

        # Single unique delivery for partition pk
        deliv = unique_items[0]
        dpath = deliv["input_path"]
        part_ok = True

        if deliv["experiment_id"] != exp_id:
            part_ok = False
            r = c5_audit.make_reason(
                "experiment_id_mismatch",
                f"{dpath}.experiment_id",
                "batch",
                pk_lbl,
            )
            batch_reasons[pk].append(r)
            all_reasons.append(r)
            blocked_parts.add(pk)
            isolated_parts.add(pk)
        if deliv["plan_digest"] != plan_digest:
            part_ok = False
            r = c5_audit.make_reason(
                "plan_digest_mismatch", f"{dpath}.plan_digest", "batch", pk_lbl
            )
            batch_reasons[pk].append(r)
            all_reasons.append(r)
            blocked_parts.add(pk)
            isolated_parts.add(pk)
        if deliv["projection_digest"] is None:
            part_ok = False
            r = c5_audit.make_reason(
                "missing_projection_digest",
                f"{dpath}.projection_digest",
                "batch",
                pk_lbl,
            )
            batch_reasons[pk].append(r)
            all_reasons.append(r)
            blocked_parts.add(pk)
            isolated_parts.add(pk)
        elif deliv["projection_digest"] != expected_proj_digest[pk]:
            part_ok = False
            r = c5_audit.make_reason(
                "projection_digest_mismatch",
                f"{dpath}.projection_digest",
                "batch",
                pk_lbl,
            )
            batch_reasons[pk].append(r)
            all_reasons.append(r)
            blocked_parts.add(pk)
            isolated_parts.add(pk)
        if compromised_exporters:
            if deliv["exporter_id"] in compromised_exporters:
                part_ok = False
                r = c5_audit.make_reason(
                    "shared_exporter_failure",
                    f"{dpath}.exporter_id",
                    "batch",
                    pk_lbl,
                )
                batch_reasons[pk].append(r)
                all_reasons.append(r)
                blocked_parts.add(pk)
                isolated_parts.add(pk)
            elif deliv["exporter_id"] is None:
                part_ok = False
                r = c5_audit.make_reason(
                    "unknown_exporter_under_compromise",
                    f"{dpath}.exporter_id",
                    "batch",
                    pk_lbl,
                )
                batch_reasons[pk].append(r)
                all_reasons.append(r)
                blocked_parts.add(pk)
                isolated_parts.add(pk)
        if (
            deliv["witness_custodian_id"] is not None
            and deliv["witness_custodian_id"]
            in g_integ["revoked_authority_refs"]
        ):
            part_ok = False
            r = c5_audit.make_reason(
                "revoked_authority",
                f"{dpath}.witness_custodian_id",
                "batch",
                pk_lbl,
            )
            batch_reasons[pk].append(r)
            all_reasons.append(r)
            blocked_parts.add(pk)
            isolated_parts.add(pk)
        if not deliv["witness_verified"]:
            r = c5_audit.make_reason(
                "witness_unverified",
                f"{dpath}.witness_verified",
                "batch",
                pk_lbl,
            )
            batch_reasons[pk].append(r)
            all_reasons.append(r)
            blocked_parts.add(pk)
        if deliv["budget"] == "unverified":
            r = c5_audit.make_reason(
                "batch_budget_unverified",
                f"{dpath}.budget",
                "batch",
                pk_lbl,
            )
            batch_reasons[pk].append(r)
            all_reasons.append(r)
            blocked_parts.add(pk)
        if deliv["isolated"]:
            r = c5_audit.make_reason(
                "batch_isolated", f"{dpath}.isolated", "batch", pk_lbl
            )
            batch_reasons[pk].append(r)
            all_reasons.append(r)
            blocked_parts.add(pk)
            isolated_parts.add(pk)

        for rsn in deliv["reasons"]:
            batch_reasons[pk].append(rsn)
            all_reasons.append(rsn)

        accepted_part_delivery[pk] = deliv
        if not part_ok:
            for cid in expected_by_part[pk]:
                isolated_cells_set.add(cid)
                for br in batch_reasons[pk]:
                    cell_reasons[cid].append(br)

        # Classify every cell inside this delivery
        for cid in sorted(deliv["dispositions"].keys()):
            cpath = f"{dpath}.dispositions.{_safe_key(cid)}"
            if cid not in cells_by_id:
                _record_unexpected(
                    cid,
                    source="delivery",
                    executor_repo=exec_repo,
                    batch_id=bid,
                    batch_revision=deliv["batch_revision"],
                    reason_code="unexpected_cell",
                    path=cpath,
                )
                r_unexp = c5_audit.make_reason(
                    "unexpected_cell", cpath, "batch", pk_lbl
                )
                batch_reasons[pk].append(r_unexp)
                continue

            plan_cell = cells_by_id[cid]
            owner_exec = str(plan_cell["executor_repo"])
            owner_batch = str(plan_cell["batch_id"])
            if owner_exec != exec_repo:
                cross_exec_cells.add(cid)
                isolated_cells_set.add(cid)
                blocked_parts.add(pk)
                blocked_parts.add((owner_exec, owner_batch))
                r_we = c5_audit.make_reason(
                    "wrong_executor", cpath, "cell", cid
                )
                r_ic = c5_audit.make_reason(
                    "identifier_conflict", cpath, "cell", cid
                )
                cell_reasons[cid].extend([r_we, r_ic])
                batch_reasons[pk].append(r_we)
                batch_reasons[(owner_exec, owner_batch)].append(r_we)
                all_reasons.extend([r_we, r_ic])
                continue
            if owner_batch != bid:
                isolated_cells_set.add(cid)
                blocked_parts.add(pk)
                blocked_parts.add((owner_exec, owner_batch))
                r_wb = c5_audit.make_reason(
                    "wrong_batch_delivery", cpath, "cell", cid
                )
                r_ic = c5_audit.make_reason(
                    "identifier_conflict", cpath, "cell", cid
                )
                cell_reasons[cid].extend([r_wb, r_ic])
                batch_reasons[pk].append(r_wb)
                batch_reasons[(owner_exec, owner_batch)].append(r_wb)
                all_reasons.extend([r_wb, r_ic])
                continue

            # Rightful (executor_repo, batch_id) owner delivered this cell
            owner_cell_delivery[cid] = (
                deliv,
                deliv["dispositions"][cid],
                deliv["receipt_keys"].get(cid),
            )
            if part_ok and cid not in isolated_cells_set:
                accepted_cells_by_exec[exec_repo].add(cid)

    # Step 5: Cross-batch dispatch_id & stream conflicts (section 4.2 & 8.2)
    disp_owners: dict[
        tuple[str, str], list[tuple[tuple[str, str], str | None]]
    ] = {}
    stream_owners: dict[
        tuple[str, str, str], list[tuple[tuple[str, str], str]]
    ] = {}
    for pk, deliv in sorted(accepted_part_delivery.items()):
        ex = pk[0]
        exp_set = set(expected_by_part[pk])
        dpath = deliv["input_path"]
        for did, dentry in sorted(deliv["dispatch_ledger"].items()):
            dcid = dentry["cell_id"]
            disp_owners.setdefault((ex, did), []).append((pk, dcid))
            if dcid is None:
                r_uo = c5_audit.make_reason(
                    "unassigned_dispatch_owner",
                    f"{dpath}.dispatch_ledger.{_safe_key(did)}",
                    "dispatch",
                    did,
                )
                blocked_parts.add(pk)
                batch_reasons[pk].append(r_uo)
                all_reasons.append(r_uo)
            elif dcid not in exp_set:
                r_op = c5_audit.make_reason(
                    "dispatch_cell_out_of_partition",
                    f"{dpath}.dispatch_ledger.{_safe_key(did)}",
                    "dispatch",
                    did,
                )
                r_ic = c5_audit.make_reason(
                    "identifier_conflict",
                    f"{dpath}.dispatch_ledger.{_safe_key(did)}",
                    "dispatch",
                    did,
                )
                blocked_parts.add(pk)
                isolated_parts.add(pk)
                batch_reasons[pk].extend([r_op, r_ic])
                all_reasons.extend([r_op, r_ic])
                if dcid in cells_by_id:
                    isolated_cells_set.add(dcid)
                    cell_reasons[dcid].extend([r_op, r_ic])
        for sk_raw, sentry in sorted(deliv["stream_ledger"].items()):
            scid = sentry["cell_id"]
            skey = (ex, sentry["producer_id"], sentry["stream_id"])
            stream_owners.setdefault(skey, []).append((pk, scid))
            if scid not in exp_set:
                r_sp = c5_audit.make_reason(
                    "stream_cell_out_of_partition",
                    f"{dpath}.stream_ledger.{_safe_key(sk_raw)}",
                    "stream",
                    f"{sentry['producer_id']}:{sentry['stream_id']}",
                )
                r_ic = c5_audit.make_reason(
                    "identifier_conflict",
                    f"{dpath}.stream_ledger.{_safe_key(sk_raw)}",
                    "stream",
                    f"{sentry['producer_id']}:{sentry['stream_id']}",
                )
                blocked_parts.add(pk)
                isolated_parts.add(pk)
                batch_reasons[pk].extend([r_sp, r_ic])
                all_reasons.extend([r_sp, r_ic])
                if scid in cells_by_id:
                    isolated_cells_set.add(scid)
                    cell_reasons[scid].extend([r_sp, r_ic])

    for (ex, did), locs in sorted(disp_owners.items()):
        distinct_batches = {pk for pk, _ in locs}
        distinct_cells = {cid for _, cid in locs if cid is not None}
        if len(distinct_batches) > 1 or len(distinct_cells) > 1:
            r_cd = c5_audit.make_reason(
                "cross_batch_dispatch_conflict",
                f"dispatch_ledger.{_safe_key(did)}",
                "dispatch",
                did,
            )
            r_ic = c5_audit.make_reason(
                "identifier_conflict",
                f"dispatch_ledger.{_safe_key(did)}",
                "dispatch",
                did,
            )
            all_reasons.extend([r_cd, r_ic])
            for pk, cid in locs:
                blocked_parts.add(pk)
                isolated_parts.add(pk)
                batch_reasons[pk].extend([r_cd, r_ic])
                if cid is not None and cid in cells_by_id:
                    isolated_cells_set.add(cid)
                    cell_reasons[cid].extend([r_cd, r_ic])

    for (ex, pid, sid), locs in sorted(stream_owners.items()):
        distinct_batches = {pk for pk, _ in locs}
        distinct_cells = {cid for _, cid in locs}
        if len(distinct_batches) > 1 or len(distinct_cells) > 1:
            slbl = f"{pid}:{sid}"
            r_cs = c5_audit.make_reason(
                "cross_batch_stream_conflict",
                f"stream_ledger.{_safe_key(sid)}",
                "stream",
                slbl,
            )
            r_ic = c5_audit.make_reason(
                "identifier_conflict",
                f"stream_ledger.{_safe_key(sid)}",
                "stream",
                slbl,
            )
            all_reasons.extend([r_cs, r_ic])
            for pk, cid in locs:
                blocked_parts.add(pk)
                isolated_parts.add(pk)
                batch_reasons[pk].extend([r_cs, r_ic])
                if cid in cells_by_id:
                    isolated_cells_set.add(cid)
                    cell_reasons[cid].extend([r_cs, r_ic])

    # Index scores strictly without ever creating unplanned cells in cohort
    single_scores_by_cell: dict[str, list[dict[str, Any]]] = {}
    joint_verdicts_by_pair: dict[
        tuple[str, str, str], list[dict[str, Any]]
    ] = {}
    planned_pair_keys: set[tuple[str, str, str]] = {
        (
            str(comp["comparison_id"]),
            str(p["left_cell_id"]),
            str(p["right_cell_id"]),
        )
        for comp in frozen_plan["comparisons"]
        for p in comp["planned_cell_pairs"]
    }
    for sc in parsed_scores:
        spath = sc["path"]
        if sc["experiment_id"] != exp_id:
            all_reasons.append(
                c5_audit.make_reason(
                    "score_experiment_mismatch",
                    f"{spath}.experiment_id",
                    "score",
                    None,
                )
            )
            continue
        if sc["evaluation_form"] != eval_form:
            r_ef = c5_audit.make_reason(
                "evaluation_form_mismatch",
                f"{spath}.evaluation_form",
                "score",
                sc.get("cell_id") or sc.get("comparison_id"),
            )
            all_reasons.append(r_ef)
            if (
                sc["evaluation_form"] == "single_answer"
                and sc["cell_id"] in cell_reasons
            ):
                cell_reasons[sc["cell_id"]].append(r_ef)
            continue
        if sc["evaluation_form"] == "single_answer":
            cid = sc["cell_id"]
            if cid not in cells_by_id:
                _record_unexpected(
                    cid,
                    source="score",
                    executor_repo=None,
                    batch_id=None,
                    batch_revision=None,
                    reason_code="unexpected_scored_cell",
                    path=f"{spath}.cell_id",
                )
            else:
                single_scores_by_cell.setdefault(cid, []).append(sc)
        else:
            pkey = (
                sc["comparison_id"],
                sc["left_cell_id"],
                sc["right_cell_id"],
            )
            if pkey not in planned_pair_keys:
                for side_cid in (sc["left_cell_id"], sc["right_cell_id"]):
                    if side_cid not in cells_by_id:
                        _record_unexpected(
                            side_cid,
                            source="score",
                            executor_repo=None,
                            batch_id=None,
                            batch_revision=None,
                            reason_code="unexpected_scored_cell",
                            path=spath,
                        )
                all_reasons.append(
                    c5_audit.make_reason(
                        "unexpected_verdict_pair",
                        spath,
                        "comparison",
                        sc["comparison_id"],
                    )
                )
            else:
                joint_verdicts_by_pair.setdefault(pkey, []).append(sc)

    # Step 6: Per-planned-cell left join & section 4.3 retry-chain check
    global_blocked = len(global_reasons) > 0
    cell_comp_map: dict[str, list[str]] = {cid: [] for cid in cells_by_id}
    cell_pair_map: dict[str, set[tuple[str, str, str]]] = {
        cid: set() for cid in cells_by_id
    }
    for comp in frozen_plan["comparisons"]:
        comp_id = str(comp["comparison_id"])
        for pair in comp["planned_cell_pairs"]:
            l_side = str(pair["left_cell_id"])
            r_side = str(pair["right_cell_id"])
            pkey_t = (comp_id, l_side, r_side)
            for side in (l_side, r_side):
                if comp_id not in cell_comp_map[side]:
                    cell_comp_map[side].append(comp_id)
                cell_pair_map[side].add(pkey_t)

    cell_state: dict[str, dict[str, Any]] = {}
    receipt_keys_out: dict[str, dict[str, Any] | None] = {}

    for cid in sorted(cells_by_id.keys()):
        pcell = cells_by_id[cid]
        psc = scenarios_by_id[str(pcell["scenario_id"])]
        owner_exec = str(pcell["executor_repo"])
        owner_batch = str(pcell["batch_id"])
        owner_pk = (owner_exec, owner_batch)
        owner_entry = owner_cell_delivery.get(cid)
        creasons = list(cell_reasons[cid])
        if global_blocked:
            creasons.extend(global_reasons)

        c_isolated = cid in isolated_cells_set or owner_pk in isolated_parts
        delivered = owner_entry is not None
        selected_run: dict[str, Any] | None = None
        rk_out: dict[str, Any] | None = None

        if not delivered:
            in_conflict_part = owner_pk in conflicted_parts
            if not in_conflict_part:
                miss_code = (
                    "missing_batch"
                    if owner_pk not in accepted_part_delivery
                    and owner_pk not in grouped
                    else "missing_cell_in_batch"
                )
                r_miss = c5_audit.make_reason(
                    "missing_delivery",
                    f"plan.cells.{_safe_key(cid)}",
                    "cell",
                    cid,
                )
                r_det = c5_audit.make_reason(
                    miss_code,
                    f"batches[{_part_key(owner_exec, owner_batch)}]",
                    "batch",
                    _part_key(owner_exec, owner_batch),
                )
                creasons.extend([r_miss, r_det])
                batch_reasons[owner_pk].extend([r_miss, r_det])
                all_reasons.extend([r_miss, r_det])
                blocked_parts.add(owner_pk)
            c_state: dict[str, Any] = {
                "cell_id": cid,
                "planned_executor": owner_exec,
                "planned_batch_id": owner_batch,
                "scenario_id": str(pcell["scenario_id"]),
                "question_id": str(psc["question_id"]),
                "replicate_id": str(pcell["replicate_id"]),
                "arm_id": str(pcell["arm_id"]),
                "delivered": False,
                "conflicted_batch": in_conflict_part,
                "batch_revision": None,
                "observation_id": None,
                "manifest_sha256": None,
                "progress_state": None,
                "terminal_status": None,
                "observation_mode": None,
                "upstream_disposition": None,
                "admitted": False,
                "isolated": c_isolated,
                "budget": None,
                "scored": False,
                "score_status": (
                    "isolated" if in_conflict_part else "missing_delivery"
                ),
                "selected_run_id": None,
                "output_version": None,
                "output_digest": None,
                "runs": [],
                "reasons": creasons,
            }
        else:
            assert owner_entry is not None
            deliv, csnap, rk_snap = owner_entry
            cpath = f"{deliv['input_path']}.dispositions.{_safe_key(cid)}"
            creasons.extend(csnap["reasons"])
            all_reasons.extend(csnap["reasons"])
            if csnap["isolated"]:
                c_isolated = True
                isolated_cells_set.add(cid)

            # Verify delivered cell metadata against frozen plan
            meta_checks = (
                ("scenario_id", str(pcell["scenario_id"])),
                ("question_id", str(psc["question_id"])),
                ("replicate_id", str(pcell["replicate_id"])),
                ("arm_id", str(pcell["arm_id"])),
            )
            for field, expected_val in meta_checks:
                actual_val = csnap[field]
                if actual_val is not None and actual_val != expected_val:
                    c_isolated = True
                    isolated_cells_set.add(cid)
                    blocked_parts.add(owner_pk)
                    r_meta = c5_audit.make_reason(
                        "plan_cell_metadata_mismatch",
                        f"{cpath}.{field}",
                        "cell",
                        cid,
                    )
                    r_ic = c5_audit.make_reason(
                        "identifier_conflict",
                        f"{cpath}.{field}",
                        "cell",
                        cid,
                    )
                    creasons.extend([r_meta, r_ic])
                    batch_reasons[owner_pk].extend([r_meta, r_ic])
                    all_reasons.extend([r_meta, r_ic])

            # Validate section 4.3 retry chain & unique final version
            chain_ok, selected_run, chain_reasons = (
                _validate_retry_chain_and_final_version(
                    cell_id=cid,
                    executor_repo=owner_exec,
                    cell_snap=csnap,
                    receipt_key=rk_snap,
                    max_business_attempts=max_attempts,
                    canonical_output_role=canonical_role,
                    max_turns=int(psc["budget_policy"]["max_turns"]),
                    base_path=cpath,
                )
            )
            if not chain_ok:
                c_isolated = True
                isolated_cells_set.add(cid)
                blocked_parts.add(owner_pk)
                creasons.extend(chain_reasons)
                batch_reasons[owner_pk].extend(chain_reasons)
                all_reasons.extend(chain_reasons)
                selected_run = None

            c_budget = (
                "unverified"
                if (
                    c_isolated
                    or not deliv["witness_verified"]
                    or deliv["budget"] == "unverified"
                )
                else csnap["budget"]
            )
            if c_budget == "unverified":
                blocked_parts.add(owner_pk)
                r_cb = c5_audit.make_reason(
                    "cell_budget_unverified",
                    f"{cpath}.budget",
                    "cell",
                    cid,
                )
                creasons.append(r_cb)
                batch_reasons[owner_pk].append(r_cb)
                all_reasons.append(r_cb)

            any_syn_run = any(
                r["observation_mode"] == "synthetic" for r in csnap["runs"]
            )
            effective_obs_mode = (
                "synthetic"
                if (csnap["observation_mode"] == "synthetic" or any_syn_run)
                else csnap["observation_mode"]
            )
            run_obs_ok = (
                selected_run is not None
                and selected_run["observation_mode"] == "observed"
                and not any_syn_run
            )
            run_term_ok = (
                selected_run is not None
                and selected_run["progress_state"] == "terminal"
            )
            run_adm_ok = (
                selected_run is not None
                and selected_run["admitted"] is not False
            )
            forged_reasons: list[dict[str, Any]] = []
            if csnap["admitted"] is True:
                if effective_obs_mode == "synthetic":
                    forged_reasons.append(
                        c5_audit.make_reason(
                            "synthetic_observation",
                            f"{cpath}.observation_mode",
                            "cell",
                            cid,
                        )
                    )
                elif csnap["observation_mode"] != "observed" or not run_obs_ok:
                    forged_reasons.append(
                        c5_audit.make_reason(
                            "forged_admission_contradiction",
                            f"{cpath}.observation_mode",
                            "cell",
                            cid,
                        )
                    )
                if csnap["progress_state"] != "terminal" or not run_term_ok:
                    forged_reasons.append(
                        c5_audit.make_reason(
                            "non_terminal_run",
                            f"{cpath}.progress_state",
                            "cell",
                            cid,
                        )
                    )
                if (
                    csnap["disposition"] != "admitted_observed"
                    or deliv["budget"] != "verified"
                    or c_budget != "verified"
                    or csnap["budget_violation"]
                    or not run_adm_ok
                ):
                    forged_reasons.append(
                        c5_audit.make_reason(
                            "forged_admission_contradiction",
                            f"{cpath}.admitted",
                            "cell",
                            cid,
                        )
                    )
                if forged_reasons:
                    creasons.extend(forged_reasons)
                    batch_reasons[owner_pk].extend(forged_reasons)
                    all_reasons.extend(forged_reasons)
                    blocked_parts.add(owner_pk)
            elif any_syn_run and csnap["observation_mode"] != "synthetic":
                r_syn = c5_audit.make_reason(
                    "synthetic_observation",
                    f"{cpath}.observation_mode",
                    "cell",
                    cid,
                )
                creasons.append(r_syn)
                all_reasons.append(r_syn)

            c_admitted = (
                not global_blocked
                and not c_isolated
                and deliv["witness_verified"]
                and deliv["budget"] == "verified"
                and c_budget == "verified"
                and not csnap["budget_violation"]
                and csnap["admitted"] is True
                and csnap["disposition"] == "admitted_observed"
                and effective_obs_mode == "observed"
                and not any_syn_run
                and csnap["progress_state"] == "terminal"
                and chain_ok
                and run_obs_ok
                and run_term_ok
                and run_adm_ok
            )
            if not c_isolated and not global_blocked:
                rk_out = rk_snap

            c_state = {
                "cell_id": cid,
                "planned_executor": owner_exec,
                "planned_batch_id": owner_batch,
                "scenario_id": str(pcell["scenario_id"]),
                "question_id": str(psc["question_id"]),
                "replicate_id": str(pcell["replicate_id"]),
                "arm_id": str(pcell["arm_id"]),
                "delivered": True,
                "conflicted_batch": False,
                "batch_revision": (
                    None if c_isolated else deliv["batch_revision"]
                ),
                "observation_id": deliv["observation_id"],
                "manifest_sha256": deliv["manifest_sha256"],
                "progress_state": csnap["progress_state"],
                "terminal_status": csnap["terminal_status"],
                "observation_mode": effective_obs_mode,
                "upstream_disposition": csnap["disposition"],
                "admitted": c_admitted,
                "isolated": c_isolated,
                "budget": c_budget,
                "scored": False,
                "score_status": "unscored",
                "selected_run_id": (
                    None
                    if (c_isolated or selected_run is None)
                    else selected_run["run_id"]
                ),
                "output_version": (
                    None
                    if (c_isolated or selected_run is None)
                    else selected_run["output_version"]
                ),
                "output_digest": (
                    None
                    if (c_isolated or selected_run is None)
                    else selected_run["output_digest"]
                ),
                "runs": csnap["runs"],
                "reasons": creasons,
            }

        # Attach single-answer scores (never resurrecting missing/not_run/iso)
        if eval_form == "single_answer":
            c_scores = single_scores_by_cell.get(cid, [])
            if c_scores:
                if not c_state["delivered"]:
                    if not c_state["conflicted_batch"]:
                        for sc_rec in c_scores:
                            r_swd = c5_audit.make_reason(
                                "score_without_delivery",
                                sc_rec["path"],
                                "cell",
                                cid,
                            )
                            c_state["reasons"].append(r_swd)
                            all_reasons.append(r_swd)
                elif c_state["progress_state"] == "not_run":
                    for sc_rec in c_scores:
                        r_snr = c5_audit.make_reason(
                            "score_on_not_run_cell",
                            sc_rec["path"],
                            "cell",
                            cid,
                        )
                        c_state["reasons"].append(r_snr)
                        all_reasons.append(r_snr)
                elif c_state["admitted"]:
                    valid_vals: set[float] = set()
                    has_conflict = False
                    for sc_rec in c_scores:
                        if (
                            sc_rec["scorer_version"] is not None
                            and sc_rec["scorer_version"] != scorer_ver
                        ):
                            r_sv = c5_audit.make_reason(
                                "scorer_version_mismatch",
                                f"{sc_rec['path']}.scorer_version",
                                "cell",
                                cid,
                            )
                            c_state["reasons"].append(r_sv)
                            all_reasons.append(r_sv)
                            continue
                        if (
                            sc_rec["run_id"] is not None
                            and sc_rec["run_id"] != c_state["selected_run_id"]
                        ) or (
                            sc_rec["output_version"] is not None
                            and sc_rec["output_version"]
                            != c_state["output_version"]
                        ) or (
                            sc_rec["output_digest"] is not None
                            and sc_rec["output_digest"]
                            != c_state["output_digest"]
                        ):
                            r_om = c5_audit.make_reason(
                                "score_output_mismatch",
                                sc_rec["path"],
                                "cell",
                                cid,
                            )
                            c_state["reasons"].append(r_om)
                            all_reasons.append(r_om)
                            continue
                        if sc_rec["status"] == "scored":
                            assert sc_rec["score"] is not None
                            valid_vals.add(float(sc_rec["score"]))
                        elif sc_rec["status"] in {"revoked", "disputed"}:
                            has_conflict = True
                            r_st = c5_audit.make_reason(
                                f"score_{sc_rec['status']}",
                                f"{sc_rec['path']}.status",
                                "cell",
                                cid,
                            )
                            c_state["reasons"].append(r_st)
                            all_reasons.append(r_st)
                    if len(valid_vals) > 1:
                        has_conflict = True
                        r_sc = c5_audit.make_reason(
                            "score_conflict",
                            f"scores.{_safe_key(cid)}",
                            "cell",
                            cid,
                        )
                        c_state["reasons"].append(r_sc)
                        all_reasons.append(r_sc)
                    if not has_conflict and len(valid_vals) == 1:
                        c_state["scored"] = True
                        c_state["score_status"] = "scored"

        if c_state["isolated"]:
            accepted_cells_by_exec[owner_exec].discard(cid)
            blocked_parts.add(owner_pk)
            if not batch_reasons[owner_pk]:
                r_bb = c5_audit.make_reason(
                    "batch_blocked",
                    f"batches[{_part_key(*owner_pk)}]"
                    f".dispositions.{_safe_key(cid)}",
                    "cell",
                    cid,
                )
                batch_reasons[owner_pk].append(r_bb)
                all_reasons.append(r_bb)
        cell_state[cid] = c_state
        receipt_keys_out[cid] = rk_out

    if global_blocked:
        blocked_parts.update(expected_by_part.keys())

    # Step 7: Comparison & partner reconciliation + joint-blind scoring
    comparisons_out: dict[str, dict[str, Any]] = {}
    blocked_comparisons: set[str] = set()
    partner_blocked_by_cell: dict[str, set[str]] = {
        cid: set() for cid in cells_by_id
    }
    joint_scored_pairs_by_cell: dict[str, set[tuple[str, str, str]]] = {
        cid: set() for cid in cells_by_id
    }
    total_planned_pairs = 0
    total_scored_pairs = 0

    for comp in frozen_plan["comparisons"]:
        comp_id = str(comp["comparison_id"])
        comp_reasons: list[dict[str, Any]] = (
            list(global_reasons) if global_blocked else []
        )
        comp_blocked = global_blocked
        comp_scored = 0
        pairs_out: list[dict[str, Any]] = []

        for pair in comp["planned_cell_pairs"]:
            total_planned_pairs += 1
            lid = str(pair["left_cell_id"])
            rid = str(pair["right_cell_id"])
            ls = cell_state[lid]
            rs = cell_state[rid]
            l_pk = (ls["planned_executor"], ls["planned_batch_id"])
            r_pk = (rs["planned_executor"], rs["planned_batch_id"])

            l_bad = ls["isolated"] or not ls["delivered"] or (
                l_pk in blocked_parts
            )
            r_bad = rs["isolated"] or not rs["delivered"] or (
                r_pk in blocked_parts
            )
            pair_blocked = global_blocked or l_bad or r_bad

            if pair_blocked:
                comp_blocked = True
                if not global_blocked:
                    if l_bad:
                        comp_reasons.append(
                            c5_audit.make_reason(
                                "partner_cell_blocked",
                                f"comparisons[{comp_id}].left_cell_id",
                                "cell",
                                lid,
                            )
                        )
                        comp_reasons.extend(batch_reasons[l_pk])
                        if not r_bad:
                            partner_blocked_by_cell[rid].add(comp_id)
                    if r_bad:
                        comp_reasons.append(
                            c5_audit.make_reason(
                                "partner_cell_blocked",
                                f"comparisons[{comp_id}].right_cell_id",
                                "cell",
                                rid,
                            )
                        )
                        comp_reasons.extend(batch_reasons[r_pk])
                        if not l_bad:
                            partner_blocked_by_cell[lid].add(comp_id)

            pair_scored = False
            if not pair_blocked and ls["admitted"] and rs["admitted"]:
                if eval_form == "single_answer":
                    pair_scored = ls["scored"] and rs["scored"]
                else:
                    verdicts = joint_verdicts_by_pair.get(
                        (comp_id, lid, rid), []
                    )
                    valid_v: set[str] = set()
                    v_bad = False
                    for vr in verdicts:
                        if (
                            vr["scorer_version"] is not None
                            and vr["scorer_version"] != scorer_ver
                        ):
                            r_sv = c5_audit.make_reason(
                                "scorer_version_mismatch",
                                f"{vr['path']}.scorer_version",
                                "comparison",
                                comp_id,
                            )
                            comp_reasons.append(r_sv)
                            all_reasons.append(r_sv)
                            continue
                        if (
                            vr["left_run_id"] is not None
                            and vr["left_run_id"] != ls["selected_run_id"]
                        ) or (
                            vr["right_run_id"] is not None
                            and vr["right_run_id"] != rs["selected_run_id"]
                        ) or (
                            vr["left_output_version"] is not None
                            and vr["left_output_version"]
                            != ls["output_version"]
                        ) or (
                            vr["right_output_version"] is not None
                            and vr["right_output_version"]
                            != rs["output_version"]
                        ):
                            r_om = c5_audit.make_reason(
                                "score_output_mismatch",
                                vr["path"],
                                "comparison",
                                comp_id,
                            )
                            comp_reasons.append(r_om)
                            all_reasons.append(r_om)
                            continue
                        if vr["status"] == "scored":
                            assert vr["verdict"] is not None
                            valid_v.add(str(vr["verdict"]))
                        elif vr["status"] in {"revoked", "disputed"}:
                            v_bad = True
                            r_st = c5_audit.make_reason(
                                f"score_{vr['status']}",
                                f"{vr['path']}.status",
                                "comparison",
                                comp_id,
                            )
                            comp_reasons.append(r_st)
                            all_reasons.append(r_st)
                    if len(valid_v) > 1:
                        v_bad = True
                        r_vc = c5_audit.make_reason(
                            "score_conflict",
                            f"comparisons.{_safe_key(comp_id)}",
                            "comparison",
                            comp_id,
                        )
                        comp_reasons.append(r_vc)
                        all_reasons.append(r_vc)
                    if not v_bad and len(valid_v) == 1:
                        pair_scored = True
                        jb_key = (comp_id, lid, rid)
                        joint_scored_pairs_by_cell[lid].add(jb_key)
                        joint_scored_pairs_by_cell[rid].add(jb_key)

            if global_blocked:
                p_status = "blocked_global"
            elif pair_blocked:
                if (
                    not ls["delivered"]
                    and not rs["delivered"]
                    and not ls["isolated"]
                    and not rs["isolated"]
                ):
                    p_status = "both_missing_delivery"
                elif (not ls["delivered"]) != (not rs["delivered"]) and (
                    not ls["isolated"] and not rs["isolated"]
                ):
                    p_status = "unmatched"
                else:
                    p_status = "blocked"
            elif (
                ls["progress_state"] == "not_run"
                and rs["progress_state"] == "not_run"
            ):
                p_status = "both_not_run"
            elif (ls["progress_state"] == "not_run") != (
                rs["progress_state"] == "not_run"
            ):
                p_status = "unmatched"
            elif pair_scored:
                p_status = "scored"
                comp_scored += 1
                total_scored_pairs += 1
            elif ls["admitted"] and rs["admitted"]:
                if eval_form == "single_answer" and (
                    ls["scored"] != rs["scored"]
                ):
                    p_status = "partially_scored"
                else:
                    p_status = "both_unscored"
            else:
                p_status = "ineligible"

            pairs_out.append(
                {
                    "left_cell_id": lid,
                    "right_cell_id": rid,
                    "left_executor": ls["planned_executor"],
                    "left_batch_id": ls["planned_batch_id"],
                    "right_executor": rs["planned_executor"],
                    "right_batch_id": rs["planned_batch_id"],
                    "cross_batch": (
                        ls["planned_batch_id"] != rs["planned_batch_id"]
                    ),
                    "cross_executor": (
                        ls["planned_executor"] != rs["planned_executor"]
                    ),
                    "blocked": pair_blocked,
                    "scored": pair_scored,
                    "status": p_status,
                }
            )

        if comp_blocked:
            blocked_comparisons.add(comp_id)
        comparisons_out[comp_id] = {
            "comparison_id": comp_id,
            "arm_a_id": str(comp["arm_a_id"]),
            "arm_b_id": str(comp["arm_b_id"]),
            "planned_pairs": len(pairs_out),
            "scored_pairs": comp_scored,
            "blocked": comp_blocked,
            "status": (
                "blocked_global"
                if global_blocked
                else (
                    "blocked"
                    if comp_blocked
                    else (
                        "scored"
                        if comp_scored == len(pairs_out) and pairs_out
                        else "incomplete_scoring"
                    )
                )
            ),
            "pairs": pairs_out,
            "reasons": c5_audit.dedup_reasons(comp_reasons),
        }

    # Finalize per-cell primary dispositions & exact counts
    disp_counts: dict[str, int] = {k: 0 for k in PRIMARY_DISPOSITIONS}
    dispositions_out: dict[str, dict[str, Any]] = {}
    missing_delivery_list: list[str] = []
    not_run_list: list[str] = []
    unscored_list: list[str] = []
    isolated_list: list[str] = []
    synthetic_list: list[str] = []
    blocked_list: list[str] = []
    admitted_list: list[str] = []
    scored_list: list[str] = []

    for cid in sorted(cell_state.keys()):
        st = cell_state[cid]
        if eval_form == "joint_blind" and st["admitted"]:
            p_pairs = cell_pair_map[cid]
            if p_pairs and len(joint_scored_pairs_by_cell[cid]) == len(
                p_pairs
            ):
                st["scored"] = True
                st["score_status"] = "scored"

        owner_pk = (st["planned_executor"], st["planned_batch_id"])
        c_blocked = (
            global_blocked
            or st["isolated"]
            or not st["delivered"]
            or owner_pk in blocked_parts
        )
        if owner_pk in blocked_parts and not global_blocked:
            if batch_reasons[owner_pk]:
                st["reasons"].extend(batch_reasons[owner_pk])
            else:
                r_bb2 = c5_audit.make_reason(
                    "batch_blocked",
                    f"batches[{_part_key(*owner_pk)}]",
                    "batch",
                    _part_key(*owner_pk),
                )
                st["reasons"].append(r_bb2)
                all_reasons.append(r_bb2)
        primary = _choose_primary_disposition(
            global_blocked=global_blocked,
            isolated=st["isolated"],
            delivered=st["delivered"],
            progress_state=st["progress_state"],
            budget=st["budget"],
            upstream_disposition=st["upstream_disposition"],
            observation_mode=st["observation_mode"],
            admitted=st["admitted"] and not c_blocked,
            scored=st["scored"] and not c_blocked,
        )
        effective_admitted = (
            st["admitted"]
            and not c_blocked
            and primary in {"admitted_scored", "unscored"}
        )
        if c_blocked or st["isolated"]:
            accepted_cells_by_exec[st["planned_executor"]].discard(cid)
        disp_counts[primary] += 1
        if primary == "missing_delivery":
            missing_delivery_list.append(cid)
        elif primary == "not_run":
            not_run_list.append(cid)
        elif primary == "unscored":
            unscored_list.append(cid)
        elif primary == "isolated":
            isolated_list.append(cid)
        elif primary == "synthetic_only":
            synthetic_list.append(cid)
        if c_blocked:
            blocked_list.append(cid)
        if effective_admitted:
            admitted_list.append(cid)
        if primary == "admitted_scored":
            scored_list.append(cid)

        dispositions_out[cid] = {
            "cell_id": cid,
            "disposition": primary,
            "planned_executor": st["planned_executor"],
            "planned_batch_id": st["planned_batch_id"],
            "scenario_id": st["scenario_id"],
            "question_id": st["question_id"],
            "replicate_id": st["replicate_id"],
            "arm_id": st["arm_id"],
            "delivered": st["delivered"],
            "batch_revision": st["batch_revision"],
            "observation_id": st["observation_id"],
            "manifest_sha256": st["manifest_sha256"],
            "progress_state": st["progress_state"],
            "terminal_status": st["terminal_status"],
            "observation_mode": st["observation_mode"],
            "admitted": effective_admitted,
            "isolated": st["isolated"],
            "blocked": c_blocked,
            "budget": st["budget"],
            "scored": primary == "admitted_scored",
            "score_status": (
                "scored"
                if primary == "admitted_scored"
                else st["score_status"]
            ),
            "selected_run_id": st["selected_run_id"],
            "output_version": st["output_version"],
            "output_digest": st["output_digest"],
            "partner_comparisons": sorted(cell_comp_map[cid]),
            "partner_blocked_comparisons": sorted(
                partner_blocked_by_cell[cid]
            ),
            "runs": st["runs"],
            "reasons": c5_audit.dedup_reasons(st["reasons"]),
        }

    # Build partition & batch summary tables
    batches_out: dict[str, dict[str, Any]] = {}
    for pk in sorted(expected_by_part.keys()):
        ex, bid = pk
        pk_lbl = _part_key(ex, bid)
        exp_cids = expected_by_part[pk]
        empty_sub = len(exp_cids) == 0
        deliv_opt = accepted_part_delivery.get(pk)
        p_blocked = pk in blocked_parts
        p_isolated = pk in isolated_parts
        b_rsns = list(batch_reasons[pk])
        if global_blocked:
            b_rsns.extend(global_reasons)
        part_disps = {
            dispositions_out[cid]["disposition"] for cid in exp_cids
        }
        if global_blocked:
            b_status = "blocked_global"
        elif p_isolated:
            b_status = "isolated"
        elif p_blocked:
            b_status = "blocked"
        elif empty_sub:
            b_status = "empty_not_required"
        elif any(r["code"] == "unexpected_cell" for r in b_rsns):
            b_status = "unexpected_cells_present"
        elif (
            deliv_opt is not None and deliv_opt["budget"] == "violated"
        ) or "budget_violated" in part_disps:
            b_status = "budget_violated"
        elif "synthetic_only" in part_disps:
            b_status = "synthetic_only"
        elif part_disps & {
            "unverified",
            "missing_evidence",
            "non_attributable",
        }:
            b_status = "incomplete_evidence"
        else:
            b_status = "verified"

        batches_out[pk_lbl] = {
            "executor_repo": ex,
            "batch_id": bid,
            "expected_cell_count": len(exp_cids),
            "expected_cells": list(exp_cids),
            "empty_subset": empty_sub,
            "delivery_required": not empty_sub,
            "delivered": deliv_opt is not None,
            "batch_revision": (
                None
                if (deliv_opt is None or p_isolated or global_blocked)
                else deliv_opt["batch_revision"]
            ),
            "manifest_sha256": (
                None if deliv_opt is None else deliv_opt["manifest_sha256"]
            ),
            "observation_id": (
                None if deliv_opt is None else deliv_opt["observation_id"]
            ),
            "status": b_status,
            "blocked": p_blocked,
            "isolated": p_isolated,
            "retransmission_count": part_retrans_count[pk],
            "reasons": c5_audit.dedup_reasons(b_rsns),
        }

    exec_partitions = {
        ex: {
            "planned_cells": sorted(
                planned_bot if ex == "bot" else planned_man
            ),
            "required_batches": sorted(
                bid
                for (e2, bid), cids in expected_by_part.items()
                if e2 == ex and len(cids) > 0
            ),
            "empty_batches": sorted(
                bid
                for (e2, bid), cids in expected_by_part.items()
                if e2 == ex and len(cids) == 0
            ),
            "accepted_cells": sorted(accepted_cells_by_exec[ex]),
        }
        for ex in ("bot", "manuscript")
    }
    if accepted_cells_by_exec["bot"] & accepted_cells_by_exec["manuscript"]:
        raise InventoryError(
            "partition_invariant_violation", "executor_partitions"
        ) from None

    unexpected_records_list = [
        {
            "cell_id": cid,
            "sources": sorted(entry["sources"]),
            "occurrences": sorted(
                entry["occurrences"],
                key=lambda o: (
                    o["source"],
                    "" if o["executor_repo"] is None else o["executor_repo"],
                    "" if o["batch_id"] is None else o["batch_id"],
                    0 if o["batch_revision"] is None else o["batch_revision"],
                    o["reason_code"],
                ),
            ),
            "replaced": False,
        }
        for cid, entry in sorted(unexpected_by_cell.items())
    ]
    unexpected_batches_sorted = sorted(
        unexpected_batches,
        key=lambda b: (
            b["executor_repo"],
            b["batch_id"],
            b["batch_revision"],
            b["manifest_sha256"],
        ),
    )

    expected_count = len(cells_by_id)
    counted_total = sum(disp_counts.values())
    if counted_total != expected_count:
        raise InventoryError(
            "disposition_count_mismatch", "disposition_counts"
        ) from None

    blocked_batches_tuple = tuple(
        sorted(_part_key(ex, bid) for ex, bid in blocked_parts)
    )
    blocked_comps_tuple = tuple(sorted(blocked_comparisons))
    iso_total = bool(isolated_cells_set) or bool(isolated_parts)
    full_releasable = (
        not global_blocked
        and not blocked_batches_tuple
        and not blocked_comps_tuple
        and not isolated_list
        and not missing_delivery_list
        and not synthetic_list
        and len(unexpected_records_list) == 0
        and len(unexpected_batches_sorted) == 0
    )
    overall_admitted = (
        full_releasable
        and expected_count > 0
        and len(admitted_list) == expected_count
    )

    sorted_reasons = c5_audit.dedup_reasons(all_reasons)
    digest_payload = {
        "schema_version": SCHEMA_VERSION,
        "inventory_protocol_version": INVENTORY_PROTOCOL_VERSION,
        "experiment_id": exp_id,
        "plan_version": plan_ver,
        "plan_digest": plan_digest,
        "observation_id": resolved_obs_id,
        "admitted": overall_admitted,
        "isolated": iso_total,
        "global_blocked": global_blocked,
        "full_cohort_releasable": full_releasable,
        "expected": expected_count,
        "counted": counted_total,
        "intersection": intersection,
        "planned_pairs": total_planned_pairs,
        "scored_pairs": total_scored_pairs,
        "unexpected": len(unexpected_records_list),
        "replaced": 0,
        "idempotent_retransmissions": idempotent_retransmissions,
        "disposition_counts": disp_counts,
        "missing_delivery_cells": missing_delivery_list,
        "not_run_cells": not_run_list,
        "unscored_cells": unscored_list,
        "isolated_cells": isolated_list,
        "blocked_cells": blocked_list,
        "admitted_cells": admitted_list,
        "scored_cells": scored_list,
        "cross_executor_violations": sorted(cross_exec_cells),
        "blocked_batches": list(blocked_batches_tuple),
        "blocked_comparisons": list(blocked_comps_tuple),
        "executor_partitions": exec_partitions,
        "batches": batches_out,
        "comparisons": comparisons_out,
        "dispositions": dispositions_out,
        "receipt_keys": receipt_keys_out,
        "unexpected_records": unexpected_records_list,
        "unexpected_batches": unexpected_batches_sorted,
        "reasons": sorted_reasons,
    }
    audit_digest = audit_common.canonical_json_digest(digest_payload)

    return InventoryAudit(
        schema_version=SCHEMA_VERSION,
        inventory_protocol_version=INVENTORY_PROTOCOL_VERSION,
        experiment_id=exp_id,
        plan_version=plan_ver,
        plan_digest=plan_digest,
        observation_id=resolved_obs_id,
        admitted=overall_admitted,
        isolated=iso_total,
        global_blocked=global_blocked,
        full_cohort_releasable=full_releasable,
        expected=expected_count,
        counted=counted_total,
        intersection=intersection,
        planned_pairs=total_planned_pairs,
        scored_pairs=total_scored_pairs,
        unexpected=len(unexpected_records_list),
        replaced=0,
        idempotent_retransmissions=idempotent_retransmissions,
        disposition_counts=c5_audit.freeze_value(disp_counts),
        missing_delivery_cells=tuple(missing_delivery_list),
        not_run_cells=tuple(not_run_list),
        unscored_cells=tuple(unscored_list),
        isolated_cells=tuple(isolated_list),
        blocked_cells=tuple(blocked_list),
        admitted_cells=tuple(admitted_list),
        scored_cells=tuple(scored_list),
        cross_executor_violations=tuple(sorted(cross_exec_cells)),
        blocked_batches=blocked_batches_tuple,
        blocked_comparisons=blocked_comps_tuple,
        executor_partitions=c5_audit.freeze_value(exec_partitions),
        batches=c5_audit.freeze_value(batches_out),
        comparisons=c5_audit.freeze_value(comparisons_out),
        dispositions=c5_audit.freeze_value(dispositions_out),
        receipt_keys=c5_audit.freeze_value(receipt_keys_out),
        unexpected_records=tuple(
            c5_audit.freeze_value(u) for u in unexpected_records_list
        ),
        unexpected_batches=tuple(
            c5_audit.freeze_value(u) for u in unexpected_batches_sorted
        ),
        reasons=tuple(c5_audit.freeze_value(r) for r in sorted_reasons),
        audit_digest=audit_digest,
    )


# ---------------------------------------------------------------------------
# Revision-selected reconciliation entry point (Task 24 -> Task 27 handoff)
# ---------------------------------------------------------------------------

REVISION_PROTOCOL_VERSION = "c5-revisions-v1"

SELECTED_REVISION_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "revision_protocol_version",
        "experiment_id",
        "plan_digest",
        "executor_repo",
        "batch_id",
        "observation_id",
        "requested_revision",
        "selected_revision",
        "manifest_sha256",
        "manifest_raw_sha256",
        "prior_manifest_sha256",
        "cutoff_ts",
        "exported_ts",
        "chain_digests",
        "usable",
        "selected",
        "auto_selected",
        "explicitly_selected",
        "isolated",
        "common_cause_isolated",
        "known_defective",
        "new_conclusion_allowed",
        "idempotent_duplicates",
        "changed_cell_ids",
        "visible_changed_cell_ids",
        "unique_runs",
        "conflict_branches",
        "delivery_audit_digest",
        "delivery",
        "reasons",
        "selection_digest",
    }
)


def _merge_global_integrity(
    global_integrity: Row | None, extra_codes: set[str]
) -> Row | None:
    if not extra_codes:
        return global_integrity
    parsed = _parse_global_integrity(global_integrity)
    merged_codes = sorted(set(parsed["reason_codes"]) | extra_codes)
    return {
        "schema_version": SCHEMA_VERSION,
        "common_manifest_valid": parsed["common_manifest_valid"],
        "shared_exporter_valid": parsed["shared_exporter_valid"],
        "global_identity_valid": parsed["global_identity_valid"],
        "global_authorization_valid": parsed["global_authorization_valid"],
        "revoked_authority_refs": list(parsed["revoked_authority_refs"]),
        "compromised_exporter_ids": list(parsed["compromised_exporter_ids"]),
        "reason_codes": merged_codes,
    }


_BRANCH_SUMMARY_KEYS: frozenset[str] = frozenset(
    {
        "batch_revision",
        "manifest_sha256",
        "prior_manifest_sha256",
        "exported_ts",
        "isolated",
    }
)
_UNIQUE_RUN_KEYS: frozenset[str] = frozenset({"cell_id", "run_id"})
_FORBIDDEN_PRIVATE_KEYS_SEL: frozenset[str] = frozenset(
    {
        "arm_label_private",
        "blind_key",
        "blind_map",
        "blind_mapping",
        "evaluation_labels",
        "gold",
        "ground_truth",
        "judgments",
        "reviewers",
        "rubric",
        "standard_answer",
    }
)


def _reject_private_keys_sel(node: Any, path: str) -> None:
    stack: list[tuple[Any, str]] = [(node, path)]
    while stack:
        cur, cpath = stack.pop()
        if isinstance(cur, Mapping):
            for key, val in cur.items():
                if not isinstance(key, str):
                    raise InventoryError("invalid_format", cpath) from None
                if key.lower() in _FORBIDDEN_PRIVATE_KEYS_SEL:
                    raise InventoryError(
                        "forbidden_private_field",
                        _join(cpath, _safe_key(key.lower())),
                    ) from None
                stack.append((val, _join(cpath, _safe_key(key))))
        elif isinstance(cur, (list, tuple)):
            for idx, item in enumerate(cur):
                stack.append((item, f"{cpath}[{idx}]"))


def _validate_selected_row_fields(
    plain: Mapping[str, Any], rpath: str
) -> None:
    _opt_int(
        plain["requested_revision"], f"{rpath}.requested_revision", minimum=1
    )
    _opt_int(
        plain["selected_revision"], f"{rpath}.selected_revision", minimum=1
    )
    _opt_sha256(plain["manifest_sha256"], f"{rpath}.manifest_sha256")
    _opt_sha256(plain["manifest_raw_sha256"], f"{rpath}.manifest_raw_sha256")
    _opt_sha256(
        plain["prior_manifest_sha256"], f"{rpath}.prior_manifest_sha256"
    )
    _opt_ts(plain["cutoff_ts"], f"{rpath}.cutoff_ts")
    _opt_ts(plain["exported_ts"], f"{rpath}.exported_ts")
    _req_int(
        plain["idempotent_duplicates"],
        f"{rpath}.idempotent_duplicates",
        minimum=0,
    )
    _opt_sha256(
        plain["delivery_audit_digest"], f"{rpath}.delivery_audit_digest"
    )
    for idx, dig in enumerate(
        _req_seq(plain["chain_digests"], f"{rpath}.chain_digests")
    ):
        _req_sha256(dig, f"{rpath}.chain_digests[{idx}]")
    for field in ("changed_cell_ids", "visible_changed_cell_ids"):
        for idx, cid in enumerate(_req_seq(plain[field], f"{rpath}.{field}")):
            _req_id(cid, f"{rpath}.{field}[{idx}]")
    for idx, ur in enumerate(
        _req_seq(plain["unique_runs"], f"{rpath}.unique_runs")
    ):
        upath = f"{rpath}.unique_runs[{idx}]"
        um = _req_closed(ur, _UNIQUE_RUN_KEYS, upath)
        _req_id(um["cell_id"], f"{upath}.cell_id")
        _req_id(um["run_id"], f"{upath}.run_id")
    for idx, br in enumerate(
        _req_seq(plain["conflict_branches"], f"{rpath}.conflict_branches")
    ):
        bpath = f"{rpath}.conflict_branches[{idx}]"
        bm = _req_closed(br, _BRANCH_SUMMARY_KEYS, bpath)
        _req_int(bm["batch_revision"], f"{bpath}.batch_revision", minimum=1)
        _req_sha256(bm["manifest_sha256"], f"{bpath}.manifest_sha256")
        _opt_sha256(
            bm["prior_manifest_sha256"], f"{bpath}.prior_manifest_sha256"
        )
        _req_ts(bm["exported_ts"], f"{bpath}.exported_ts")
        _req_bool(bm["isolated"], f"{bpath}.isolated")
    if plain["delivery"] is not None and not isinstance(
        plain["delivery"], Mapping
    ):
        raise InventoryError("invalid_format", f"{rpath}.delivery") from None


def reconcile_selected(
    plan: Row,
    selected_revisions: Rows,
    *,
    scores: Rows = (),
    global_integrity: Row | None = None,
    require_all_usable: bool = False,
    allow_historical_lock: bool = False,
) -> Audit:
    """Reconcile a frozen plan using verified output of ``select_revisions``.

    Validates each revision selection row's closed schema and cryptographic
    ``selection_digest``, enforces a unique revision per partition (never
    selecting between competing revisions), excludes unusable or known-
    defective packs from new conclusions, propagates global revision blocks,
    and delegates to :func:`reconcile`.
    """
    try:
        frozen_plan = c5_plan.freeze_plan(plan)
    except c5_plan.PlanContractError as exc:
        raise InventoryError(exc.code, exc.path) from None

    exp_id = str(frozen_plan["experiment_id"])
    plan_digest = str(frozen_plan["plan_digest"])
    seq = _req_seq(selected_revisions, "selected_revisions")

    seen_parts: set[tuple[str, str]] = set()
    seen_obs: set[str] = set()
    bot_deliveries: list[Row] = []
    man_deliveries: list[Row] = []
    extra_global_codes: set[str] = set()

    for idx, item in enumerate(seq):
        rpath = f"selected_revisions[{idx}]"
        plain = _thaw_clean(item, rpath)
        _reject_private_keys_sel(plain, rpath)
        _req_closed(plain, SELECTED_REVISION_KEYS, rpath)

        if (
            _req_int(plain["schema_version"], f"{rpath}.schema_version")
            != SCHEMA_VERSION
        ):
            raise InventoryError(
                "invalid_format", f"{rpath}.schema_version"
            ) from None
        if plain["revision_protocol_version"] != REVISION_PROTOCOL_VERSION:
            raise InventoryError(
                "invalid_format", f"{rpath}.revision_protocol_version"
            ) from None

        supplied_dig = _req_sha256(
            plain["selection_digest"], f"{rpath}.selection_digest"
        )
        body = {k: v for k, v in plain.items() if k != "selection_digest"}
        if audit_common.canonical_json_digest(body) != supplied_dig:
            raise InventoryError(
                "selection_digest_mismatch", f"{rpath}.selection_digest"
            ) from None

        row_exp = _req_id(plain["experiment_id"], f"{rpath}.experiment_id")
        row_pdig = _req_sha256(plain["plan_digest"], f"{rpath}.plan_digest")
        if row_exp != exp_id or row_pdig != plan_digest:
            raise InventoryError("plan_mismatch", rpath) from None

        exec_repo = _req_enum(
            plain["executor_repo"],
            ALLOWED_EXECUTORS,
            f"{rpath}.executor_repo",
        )
        batch_id = _req_id(plain["batch_id"], f"{rpath}.batch_id")
        pk = (exec_repo, batch_id)
        if pk in seen_parts:
            raise InventoryError(
                "duplicate_partition_selection", f"{rpath}.batch_id"
            ) from None
        seen_parts.add(pk)

        obs_id = _opt_id(plain["observation_id"], f"{rpath}.observation_id")
        if obs_id is not None:
            seen_obs.add(obs_id)

        auto_sel = _req_bool(plain["auto_selected"], f"{rpath}.auto_selected")
        if auto_sel:
            raise InventoryError(
                "auto_selection_forbidden", f"{rpath}.auto_selected"
            ) from None

        explicit_sel = _req_bool(
            plain["explicitly_selected"], f"{rpath}.explicitly_selected"
        )
        usable = _req_bool(plain["usable"], f"{rpath}.usable")
        selected = _req_bool(plain["selected"], f"{rpath}.selected")
        isolated = _req_bool(plain["isolated"], f"{rpath}.isolated")
        cc_iso = _req_bool(
            plain["common_cause_isolated"], f"{rpath}.common_cause_isolated"
        )
        known_def = _req_bool(
            plain["known_defective"], f"{rpath}.known_defective"
        )
        new_ok = _req_bool(
            plain["new_conclusion_allowed"],
            f"{rpath}.new_conclusion_allowed",
        )
        if known_def and new_ok:
            raise InventoryError(
                "invalid_format", f"{rpath}.new_conclusion_allowed"
            ) from None
        if usable and not explicit_sel:
            raise InventoryError(
                "implicit_selection_forbidden", f"{rpath}.explicitly_selected"
            ) from None
        _validate_selected_row_fields(plain, rpath)

        reasons = _parse_reasons_list(plain["reasons"], f"{rpath}.reasons")
        rcodes = {r["code"] for r in reasons}
        extra_global_codes.update(rcodes & GLOBAL_FAILURE_CODES)
        if rcodes & {"cross_window_splicing", "observation_window_mismatch"}:
            extra_global_codes.add("observation_window_mismatch")
        if "unknown_common_cause_scope" in rcodes:
            extra_global_codes.add("global_integrity_failure")

        deliv_raw = plain["delivery"]
        synth_only_feed = (
            not usable
            and not selected
            and explicit_sel
            and not isolated
            and not cc_iso
            and not known_def
            and not new_ok
            and rcodes == {"synthetic_observation"}
            and isinstance(deliv_raw, Mapping)
            and isinstance(deliv_raw.get("dispositions"), Mapping)
            and bool(deliv_raw["dispositions"])
            and all(
                isinstance(cs, Mapping)
                and cs.get("observation_mode") == "synthetic"
                and cs.get("admitted") is False
                for cs in deliv_raw["dispositions"].values()
            )
        )
        allowed_to_feed = (
            usable
            and selected
            and explicit_sel
            and not isolated
            and not cc_iso
            and (new_ok or allow_historical_lock)
        )
        if not allowed_to_feed and not synth_only_feed:
            if require_all_usable:
                raise InventoryError(
                    "unusable_revision_selection", rpath
                ) from None
            continue
        if synth_only_feed and require_all_usable:
            raise InventoryError(
                "unusable_revision_selection", rpath
            ) from None

        delivery = plain["delivery"]
        if not isinstance(delivery, Mapping):
            raise InventoryError("invalid_format", f"{rpath}.delivery") from (
                None
            )
        _req_sha256(
            plain["delivery_audit_digest"], f"{rpath}.delivery_audit_digest"
        )
        sel_rev = _req_int(
            plain["selected_revision"],
            f"{rpath}.selected_revision",
            minimum=1,
        )
        man_sha = _req_sha256(
            plain["manifest_sha256"], f"{rpath}.manifest_sha256"
        )
        man_raw_sha = _req_sha256(
            plain["manifest_raw_sha256"], f"{rpath}.manifest_raw_sha256"
        )
        if man_sha != man_raw_sha:
            raise InventoryError(
                "manifest_digest_mismatch", f"{rpath}.manifest_raw_sha256"
            ) from None
        if (
            delivery.get("executor_repo") != exec_repo
            or delivery.get("batch_id") != batch_id
            or delivery.get("observation_id") != obs_id
            or delivery.get("batch_revision") != sel_rev
            or delivery.get("manifest_sha256") != man_sha
        ):
            raise InventoryError("delivery_selection_mismatch", rpath) from (
                None
            )

        if exec_repo == "bot":
            bot_deliveries.append(delivery)
        else:
            man_deliveries.append(delivery)

    if len(seen_obs) > 1:
        extra_global_codes.add("observation_window_mismatch")

    merged_gi = _merge_global_integrity(global_integrity, extra_global_codes)
    return reconcile(
        frozen_plan,
        tuple(bot_deliveries),
        tuple(man_deliveries),
        scores=scores,
        global_integrity=merged_gi,
    )
