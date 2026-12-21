"""C5 revision intake, predecessor-chain validation, and analysis locks.

Strictly stdlib-only (plus ``scripts.audit_common``, ``scripts.c5_plan``,
``scripts.c5_audit``, and ``scripts.c5_inventory``) so the module imports
cleanly under ``python -S`` without third-party or Bot dependencies.

Implements P2a Task 24 (Spec sections 2.6 D24, 4.1-4.3, 8.1-8.4, 9.3, 10.1,
10.2, 11, 12 T24, and F5):
- External predecessor tracing by 4-tuple + observation window and raw
  manifest SHA-256 digest.
- Idempotent deduplication for identical sealed packs vs fail-closed
  isolation for same-revision content conflicts.
- Non-auto-selected predecessor fork isolation with explicit adjudication
  only for valid non-colliding chains.
- Contiguous single-chain verification (rejecting skipped revision numbers
  and broken predecessors).
- Strict observation-window separation (new observation windows are never
  revisions and cross-window splicing is rejected).
- Post-cutoff execution and rerun masquerade rejection, execution-identity
  preservation, change-scope verification, and whole-pack re-verification.
- Fail-closed unknown common-cause blast-radius isolation.
- Known-defective old pack guard for new conclusions while preserving
  byte-for-byte immutability and reproducibility of historical locks.
- Cross-batch comparison and F5 evaluation-object impact computation.
- Seamless handoff into ``c5_inventory.reconcile_selected`` for Task 27.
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
from scripts import c5_inventory
from scripts import c5_plan

Row = Mapping[str, Any]
Rows = tuple[Row, ...]

SCHEMA_VERSION = 1
REVISION_PROTOCOL_VERSION = "c5-revisions-v1"
LOCK_PROTOCOL_VERSION = "c5-analysis-lock-v1"

ALLOWED_EXECUTORS: frozenset[str] = c5_plan.ALLOWED_EXECUTORS
ALLOWED_ROOT_CAUSE_SCOPES: frozenset[str] = frozenset(
    {
        "cell_local",
        "batch_local",
        "shared_exporter",
        "shared_manifest",
        "unknown",
    }
)
FORBIDDEN_REVISION_REASONS: frozenset[str] = frozenset(
    {
        "rerun",
        "unplanned_rerun",
        "new_execution",
        "post_cutoff_execution",
        "post_cutoff_retry",
        "config_change",
        "model_change",
        "new_observation_window",
        "window_extension",
        "late_arrival_backfill",
    }
)
_IMPLICIT_LATEST_TOKENS: frozenset[str] = frozenset(
    {"latest", "newest", "auto", "head", "current", "max"}
)
_FORBIDDEN_PRIVATE_KEYS: frozenset[str] = frozenset(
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

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$", re.ASCII)
_REASON_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$", re.ASCII)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$", re.ASCII)
_COMMIT_RE = re.compile(r"^[a-f0-9]{40}$", re.ASCII)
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
_COMMIT_SHA_KEYS = frozenset(
    {"def_sha", "plan_sha", "producer_sha", "reader_sha"}
)
_REASON_KEYS = frozenset({"code", "path", "object_kind", "object_id"})

_REGISTRY_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "observation_id",
        "executor_repo",
        "batch_id",
        "batch_revision",
        "prior_manifest_sha256",
        "cutoff_ts",
        "exported_ts",
        "audit",
    }
)
_REGISTRY_OPTIONAL_KEYS = frozenset(
    {
        "manifest_sha256",
        "manifest_raw_sha256",
        "registration_id",
        "plan_digest",
        "projection_digest",
        "prior_observation_manifest_sha256",
        "revision_reason",
        "revision_evidence_refs",
        "changed_cell_ids",
        "visible_changed_cell_ids",
        "fact_latest_ts",
        "fact_timing_verified",
        "new_execution_detected",
        "root_cause_scope",
        "root_cause_verified",
        "root_cause_affected_batches",
        "known_defective",
        "defect_reason",
        "contract_manifest_sha256",
        "exporter_id",
    }
)

_SELECTION_REQUIRED_KEYS = frozenset(
    {"executor_repo", "batch_id", "observation_id", "batch_revision"}
)
_SELECTION_OPTIONAL_KEYS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "manifest_sha256",
        "manifest_raw_sha256",
        "adjudication_ref",
        "quarantined_manifest_sha256s",
        "selection_mode",
    }
)
_FULL_AUDIT_ANOMALY_FIELDS: tuple[str, ...] = (
    "missing_streams",
    "unregistered_streams",
    "missing_dispatches",
    "unwitnessed_dispatches",
    "isolated_dispatches",
    "zero_call_unverified_cells",
)
_PACK_BLOCKING_REASONS: frozenset[str] = (
    c5_inventory.GLOBAL_FAILURE_CODES
    | frozenset(
        {
            "post_cutoff_activity",
            "post_cutoff_execution",
            "missing_stream",
            "unregistered_stream",
            "missing_dispatch",
            "unwitnessed_dispatch",
            "isolated_dispatch",
            "zero_call_unverified",
            "witness_unverified",
        }
    )
)
_NON_TERMINAL_STATES: frozenset[str] = frozenset(
    {"in_progress", "paused", "awaiting_reconciliation"}
)
_FAILED_TERMINAL_STATES: frozenset[str] = frozenset(
    {"failed", "timed_out", "cancelled"}
)
_IMMUTABLE_RUN_FIELDS: tuple[str, ...] = (
    "business_attempt_no",
    "run_role",
    "prior_run_id",
    "turn_id",
    "turn_seq",
)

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
_CHANGE_BATCH_REQUIRED = frozenset(
    {"executor_repo", "batch_id", "changed_cell_ids"}
)
_CHANGE_BATCH_OPTIONAL = frozenset(
    {
        "visible_changed_cell_ids",
        "visible_material_changed",
        "batch_revision",
        "selected_revision",
        "common_cause_isolated",
        "run_ids",
        "unique_runs",
    }
)
_CHANGE_CELL_REQUIRED = frozenset({"cell_id"})
_CHANGE_CELL_OPTIONAL = frozenset(
    {"visible_material_changed", "run_id", "batch_id", "executor_repo"}
)
_LOCK_KEYS = frozenset(
    {
        "schema_version",
        "lock_protocol_version",
        "lock_id",
        "report_version",
        "experiment_id",
        "plan_version",
        "plan_digest",
        "observation_id",
        "prior_lock_digest",
        "usable",
        "auto_selected",
        "reproducible",
        "locked_batches",
        "locked_partition_count",
        "locked_partitions",
        "dependencies",
        "impacted",
        "impacted_comparisons",
        "unique_runs",
        "unique_run_count",
        "inventory_audit_digest",
        "isolated_partitions",
        "reasons",
        "lock_digest",
    }
)
_LOCK_DIGEST_EXCLUDED = frozenset({"lock_digest", "reproducible"})


class RevisionError(c5_audit.AuditError):
    """Sanitized revision-contract error carrying only safe code and path."""


@dataclass(frozen=True)
class AnalysisLock:
    """Immutable analysis lock binding verified batch revisions and runs."""

    schema_version: int
    lock_protocol_version: str
    lock_id: str
    report_version: str
    experiment_id: str
    plan_version: str
    plan_digest: str
    observation_id: str | None
    prior_lock_digest: str | None
    usable: bool
    auto_selected: bool
    reproducible: bool
    locked_batches: int
    locked_partition_count: int
    locked_partitions: Rows
    dependencies: Row
    impacted: frozenset[str]
    impacted_comparisons: Rows
    unique_runs: frozenset[tuple[str, str]]
    unique_run_count: int
    selected_rows: Rows
    inventory_audit: c5_inventory.Audit | None
    inventory_audit_digest: str | None
    isolated_partitions: tuple[str, ...]
    reasons: Rows
    lock_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic plain JSON-serializable lock snapshot."""
        return {
            "schema_version": self.schema_version,
            "lock_protocol_version": self.lock_protocol_version,
            "lock_id": self.lock_id,
            "report_version": self.report_version,
            "experiment_id": self.experiment_id,
            "plan_version": self.plan_version,
            "plan_digest": self.plan_digest,
            "observation_id": self.observation_id,
            "prior_lock_digest": self.prior_lock_digest,
            "usable": self.usable,
            "auto_selected": self.auto_selected,
            "reproducible": self.reproducible,
            "locked_batches": self.locked_batches,
            "locked_partition_count": self.locked_partition_count,
            "locked_partitions": _thaw_clean(
                self.locked_partitions, "locked_partitions"
            ),
            "dependencies": _thaw_clean(self.dependencies, "dependencies"),
            "impacted": sorted(self.impacted),
            "impacted_comparisons": _thaw_clean(
                self.impacted_comparisons, "impacted_comparisons"
            ),
            "unique_runs": [
                {"cell_id": cid, "run_id": rid}
                for cid, rid in sorted(self.unique_runs)
            ],
            "unique_run_count": self.unique_run_count,
            "inventory_audit_digest": self.inventory_audit_digest,
            "isolated_partitions": list(self.isolated_partitions),
            "reasons": _thaw_clean(self.reasons, "reasons"),
            "lock_digest": self.lock_digest,
        }


# ---------------------------------------------------------------------------
# Strict closed-schema scalar, container, and security helpers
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
        raise RevisionError(exc.code, exc.path) from None


def _reject_private_keys(node: Any, path: str) -> None:
    stack: list[tuple[Any, str]] = [(node, path)]
    while stack:
        cur, cpath = stack.pop()
        if isinstance(cur, Mapping):
            for key, val in cur.items():
                if not isinstance(key, str):
                    raise RevisionError("invalid_format", cpath) from None
                if key.lower() in _FORBIDDEN_PRIVATE_KEYS:
                    raise RevisionError(
                        "forbidden_private_field",
                        _join(cpath, _safe_key(key.lower())),
                    ) from None
                stack.append((val, _join(cpath, _safe_key(key))))
        elif isinstance(cur, (list, tuple)):
            for idx, item in enumerate(cur):
                stack.append((item, f"{cpath}[{idx}]"))


def _req_closed(
    obj: Any,
    required: frozenset[str],
    path: str,
    *,
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise RevisionError("invalid_format", path) from None
    for k in obj:
        if not isinstance(k, str):
            raise RevisionError("invalid_format", path) from None
    keys = set(obj.keys())
    extra = sorted(keys - (required | optional))
    if extra:
        raise RevisionError(
            "invalid_format", _join(path, _safe_key(extra[0]))
        ) from None
    missing = sorted(required - keys)
    if missing:
        raise RevisionError(
            "invalid_format", _join(path, missing[0])
        ) from None
    return obj


def _req_seq(value: Any, path: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, Sequence
    ):
        raise RevisionError("invalid_format", path) from None
    return value


def _req_id(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise RevisionError("invalid_format", path) from None
    return value


def _opt_id(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_id(value, path)


def _req_reason(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _REASON_RE.fullmatch(value):
        raise RevisionError("invalid_format", path) from None
    return value


def _opt_reason(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_reason(value, path)


def _req_sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise RevisionError("invalid_format", path) from None
    return value


def _opt_sha256(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_sha256(value, path)


def _req_commit_sha(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _COMMIT_RE.fullmatch(value):
        raise RevisionError("invalid_format", path) from None
    return value


def _req_ts(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _TS_RE.fullmatch(value):
        raise RevisionError("invalid_format", path) from None
    try:
        datetime.fromisoformat(f"{value[:-1]}+00:00")
    except ValueError:
        raise RevisionError("invalid_format", path) from None
    return value


def _opt_ts(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_ts(value, path)


def _ts_dt(ts: str) -> datetime:
    return datetime.fromisoformat(f"{ts[:-1]}+00:00")


def _req_int(value: Any, path: str, *, minimum: int | None = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RevisionError("invalid_format", path) from None
    if minimum is not None and value < minimum:
        raise RevisionError("invalid_format", path) from None
    return value


def _opt_int(value: Any, path: str, *, minimum: int | None = 0) -> int | None:
    if value is None:
        return None
    return _req_int(value, path, minimum=minimum)


def _req_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise RevisionError("invalid_format", path) from None
    return value


def _opt_bool(value: Any, path: str) -> bool | None:
    if value is None:
        return None
    return _req_bool(value, path)


def _req_enum(value: Any, allowed: frozenset[str], path: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise RevisionError("invalid_format", path) from None
    return value


def _opt_enum(value: Any, allowed: frozenset[str], path: str) -> str | None:
    if value is None:
        return None
    return _req_enum(value, allowed, path)


def _req_safe_path(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SAFE_PATH_RE.fullmatch(value):
        raise RevisionError("invalid_format", path) from None
    return value


def _req_id_list(
    raw: Any, path: str, *, unique_sorted: bool = False
) -> tuple[str, ...]:
    seq = _req_seq(raw, path)
    items = [_req_id(item, f"{path}[{idx}]") for idx, item in enumerate(seq)]
    if unique_sorted:
        return tuple(sorted(set(items)))
    return tuple(items)


def _req_sha256_list(raw: Any, path: str) -> tuple[str, ...]:
    seq = _req_seq(raw, path)
    return tuple(
        sorted(
            {
                _req_sha256(item, f"{path}[{idx}]")
                for idx, item in enumerate(seq)
            }
        )
    )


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


def _check_finite_numbers(node: Any, path: str) -> None:
    stack: list[tuple[Any, str]] = [(node, path)]
    while stack:
        cur, cpath = stack.pop()
        if isinstance(cur, float) and not math.isfinite(cur):
            raise RevisionError("invalid_format", cpath) from None
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                stack.append((v, _join(cpath, _safe_key(k))))
        elif isinstance(cur, (list, tuple)):
            for idx, item in enumerate(cur):
                stack.append((item, f"{cpath}[{idx}]"))


# ---------------------------------------------------------------------------
# Strict audit / delivery snapshot parser for registry entries
# ---------------------------------------------------------------------------


def _parse_run_snap(raw: Any, path: str) -> dict[str, Any]:
    obj = _req_closed(
        raw, _RUN_REQUIRED_KEYS, path, optional=_RUN_OPTIONAL_KEYS
    )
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
        "output_role": _opt_id(
            obj.get("output_role"), _join(path, "output_role")
        ),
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


def _parse_cell_snap(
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
        raise RevisionError("invalid_format", _join(path, "cell_id")) from None
    if "experiment_id" in obj and (
        _req_id(obj["experiment_id"], _join(path, "experiment_id")) != env_exp
    ):
        raise RevisionError(
            "invalid_format", _join(path, "experiment_id")
        ) from None
    if "executor_repo" in obj and (
        _req_enum(
            obj["executor_repo"],
            ALLOWED_EXECUTORS,
            _join(path, "executor_repo"),
        )
        != env_exec
    ):
        raise RevisionError(
            "invalid_format", _join(path, "executor_repo")
        ) from None
    if "observation_id" in obj and (
        _req_id(obj["observation_id"], _join(path, "observation_id"))
        != env_obs
    ):
        raise RevisionError(
            "invalid_format", _join(path, "observation_id")
        ) from None
    if "batch_id" in obj and (
        _req_id(obj["batch_id"], _join(path, "batch_id")) != env_batch
    ):
        raise RevisionError(
            "invalid_format", _join(path, "batch_id")
        ) from None
    if "batch_revision" in obj and (
        _req_int(
            obj["batch_revision"], _join(path, "batch_revision"), minimum=1
        )
        != env_rev
    ):
        raise RevisionError(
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
        raise RevisionError(
            "invalid_format", _join(path, "terminal_status")
        ) from None

    raw_runs = _req_seq(obj.get("runs", ()), _join(path, "runs"))
    runs = [
        _parse_run_snap(item, f"{path}.runs[{idx}]")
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
            obj.get("budget_violation", False),
            _join(path, "budget_violation"),
        ),
        "charged": _opt_int(
            obj.get("charged"), _join(path, "charged"), minimum=0
        ),
        "pending": _opt_int(
            obj.get("pending"), _join(path, "pending"), minimum=0
        ),
        "charged_lower_bound": _opt_int(
            obj.get("charged_lower_bound"),
            _join(path, "charged_lower_bound"),
            minimum=0,
        ),
        "known_failures": _opt_int(
            obj.get("known_failures"),
            _join(path, "known_failures"),
            minimum=0,
        ),
        "zero_call_verified": _opt_bool(
            obj.get("zero_call_verified"),
            _join(path, "zero_call_verified"),
        ),
        "evidence_levels": ev_levels,
        "runs": runs,
        "reasons": _parse_reasons_list(
            obj.get("reasons", ()), _join(path, "reasons")
        ),
    }


def _parse_receipt_keys_snap(
    raw: Any, path: str, *, env_man_sha: str
) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, Mapping):
        raise RevisionError("invalid_format", path) from None
    out: dict[str, dict[str, Any]] = {}
    for k in sorted(raw.keys(), key=str):
        cid = _req_id(k, path)
        rpath = _join(path, _safe_key(cid))
        obj = _req_closed(raw[k], _RECEIPT_KEY_REQUIRED, rpath)
        if _req_id(obj["cell_id"], _join(rpath, "cell_id")) != cid:
            raise RevisionError(
                "invalid_format", _join(rpath, "cell_id")
            ) from None
        rk_body = {
            "experiment_id": _req_id(
                obj["experiment_id"], _join(rpath, "experiment_id")
            ),
            "executor_repo": _req_enum(
                obj["executor_repo"],
                ALLOWED_EXECUTORS,
                _join(rpath, "executor_repo"),
            ),
            "observation_id": _req_id(
                obj["observation_id"], _join(rpath, "observation_id")
            ),
            "batch_id": _req_id(obj["batch_id"], _join(rpath, "batch_id")),
            "batch_revision": _req_int(
                obj["batch_revision"],
                _join(rpath, "batch_revision"),
                minimum=1,
            ),
            "cell_id": cid,
            "run_id": _opt_id(obj["run_id"], _join(rpath, "run_id")),
            "manifest_sha256": _req_sha256(
                obj["manifest_sha256"], _join(rpath, "manifest_sha256")
            ),
            "receipt_digest": _opt_sha256(
                obj["receipt_digest"], _join(rpath, "receipt_digest")
            ),
            "config_digest": _opt_sha256(
                obj["config_digest"], _join(rpath, "config_digest")
            ),
            "input_digest": _opt_sha256(
                obj["input_digest"], _join(rpath, "input_digest")
            ),
            "output_digest": _opt_sha256(
                obj["output_digest"], _join(rpath, "output_digest")
            ),
            "output_version": _opt_id(
                obj["output_version"], _join(rpath, "output_version")
            ),
            "presentation_digest": _opt_sha256(
                obj["presentation_digest"],
                _join(rpath, "presentation_digest"),
            ),
            "witness_ref": _opt_id(
                obj["witness_ref"], _join(rpath, "witness_ref")
            ),
        }
        if rk_body["manifest_sha256"] != env_man_sha:
            raise RevisionError(
                "invalid_format", _join(rpath, "manifest_sha256")
            ) from None
        supplied = _req_sha256(
            obj["receipt_key_digest"], _join(rpath, "receipt_key_digest")
        )
        if audit_common.canonical_json_digest(rk_body) != supplied:
            raise RevisionError(
                "receipt_key_digest_mismatch",
                _join(rpath, "receipt_key_digest"),
            ) from None
        out[cid] = {**rk_body, "receipt_key_digest": supplied}
    return out


def _parse_audit_input(
    raw: Any, *, expected_exec: str, path: str
) -> dict[str, Any]:
    if isinstance(raw, c5_audit.Audit):
        try:
            c5_audit.verify_audit_integrity(raw, path)
        except c5_audit.AuditError as exc:
            raise RevisionError(exc.code, exc.path) from None
        plain = raw.to_dict()
        is_full_audit = True
    elif isinstance(raw, Mapping):
        if expected_exec == "manuscript" or raw.get("executor_repo") == (
            "manuscript"
        ):
            try:
                c5_audit.reject_bot_fields(raw, path)
            except c5_audit.AuditError as exc:
                raise RevisionError(exc.code, exc.path) from None
        plain = _thaw_clean(raw, path)
        _reject_private_keys(plain, path)
        if "audit_digest" in plain:
            try:
                c5_audit.verify_audit_integrity(plain, path)
            except c5_audit.AuditError as exc:
                raise RevisionError(exc.code, exc.path) from None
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
        raise RevisionError("invalid_format", path) from None

    if _req_int(plain["schema_version"], _join(path, "schema_version")) != (
        SCHEMA_VERSION
    ):
        raise RevisionError(
            "invalid_format", _join(path, "schema_version")
        ) from None
    exp_id = _req_id(plain["experiment_id"], _join(path, "experiment_id"))
    exec_repo = _req_enum(
        plain["executor_repo"], ALLOWED_EXECUTORS, _join(path, "executor_repo")
    )
    if exec_repo == "manuscript":
        try:
            c5_audit.reject_bot_fields(plain, path)
        except c5_audit.AuditError as exc:
            raise RevisionError(exc.code, exc.path) from None
    expected_sk = "bot_pack" if exec_repo == "bot" else "manuscript_control"
    if "source_kind" in plain:
        sk = _req_enum(
            plain["source_kind"],
            _ALLOWED_SOURCE_KINDS,
            _join(path, "source_kind"),
        )
        if sk != expected_sk:
            raise RevisionError(
                "invalid_format", _join(path, "source_kind")
            ) from None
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
    witness_verified = _req_bool(
        plain["witness_verified"], _join(path, "witness_verified")
    )
    budget = _req_enum(plain["budget"], _ALLOWED_BUDGET, _join(path, "budget"))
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
        raise RevisionError(
            "invalid_format", _join(path, "dispositions")
        ) from None
    disps: dict[str, dict[str, Any]] = {}
    for k in sorted(raw_disps.keys(), key=str):
        if not isinstance(k, str):
            raise RevisionError(
                "invalid_format", _join(path, "dispositions")
            ) from None
        cpath = _join(_join(path, "dispositions"), _safe_key(k))
        disps[k] = _parse_cell_snap(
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
        _parse_receipt_keys_snap(
            plain["receipt_keys"],
            _join(path, "receipt_keys"),
            env_man_sha=man_sha,
        )
        if "receipt_keys" in plain
        else {}
    )
    reasons = _parse_reasons_list(
        plain.get("reasons", ()), _join(path, "reasons")
    )
    audit_digest = (
        str(plain["audit_digest"])
        if is_full_audit
        else audit_common.canonical_json_digest(plain)
    )
    anomalies = (
        {
            f: tuple(str(x) for x in plain[f])
            for f in _FULL_AUDIT_ANOMALY_FIELDS
        }
        if is_full_audit
        else {f: () for f in _FULL_AUDIT_ANOMALY_FIELDS}
    )
    return {
        "is_full_audit": is_full_audit,
        "experiment_id": exp_id,
        "executor_repo": exec_repo,
        "observation_id": obs_id,
        "batch_id": batch_id,
        "batch_revision": batch_rev,
        "plan_digest": plan_digest,
        "projection_digest": proj_digest,
        "manifest_sha256": man_sha,
        "cutoff_ts": cutoff_ts,
        "witness_verified": witness_verified,
        "budget": budget,
        "admitted": admitted,
        "isolated": isolated,
        "contract_manifest_sha256": contract_sha,
        "exporter_id": exporter_id,
        "exporter_verified": exporter_verified,
        "authority_verified": authority_verified,
        "identity_verified": identity_verified,
        "anomalies": anomalies,
        "dispositions": disps,
        "receipt_keys": rkeys,
        "reasons": reasons,
        "audit_content_digest": audit_digest,
        "delivery_payload": plain,
    }


def _parse_registry_entry(raw: Any, path: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise RevisionError("invalid_format", path) from None
    for key, val in raw.items():
        if not isinstance(key, str):
            raise RevisionError("invalid_format", path) from None
        if key.lower() in _FORBIDDEN_PRIVATE_KEYS:
            raise RevisionError(
                "forbidden_private_field", _join(path, _safe_key(key.lower()))
            ) from None
        if key != "audit":
            _reject_private_keys(val, _join(path, _safe_key(key)))
            _check_finite_numbers(val, _join(path, _safe_key(key)))
    _req_closed(
        raw, _REGISTRY_REQUIRED_KEYS, path, optional=_REGISTRY_OPTIONAL_KEYS
    )

    if _req_int(raw["schema_version"], _join(path, "schema_version")) != (
        SCHEMA_VERSION
    ):
        raise RevisionError(
            "invalid_format", _join(path, "schema_version")
        ) from None
    exp_id = _req_id(raw["experiment_id"], _join(path, "experiment_id"))
    obs_id = _req_id(raw["observation_id"], _join(path, "observation_id"))
    exec_repo = _req_enum(
        raw["executor_repo"], ALLOWED_EXECUTORS, _join(path, "executor_repo")
    )
    batch_id = _req_id(raw["batch_id"], _join(path, "batch_id"))
    batch_rev = _req_int(
        raw["batch_revision"], _join(path, "batch_revision"), minimum=1
    )

    m_sha = (
        _req_sha256(raw["manifest_sha256"], _join(path, "manifest_sha256"))
        if "manifest_sha256" in raw
        else None
    )
    m_raw_sha = (
        _req_sha256(
            raw["manifest_raw_sha256"], _join(path, "manifest_raw_sha256")
        )
        if "manifest_raw_sha256" in raw
        else None
    )
    if m_sha is None and m_raw_sha is None:
        raise RevisionError(
            "invalid_format", _join(path, "manifest_raw_sha256")
        ) from None
    if m_sha is not None and m_raw_sha is not None and m_sha != m_raw_sha:
        raise RevisionError(
            "manifest_digest_mismatch", _join(path, "manifest_raw_sha256")
        ) from None
    manifest_sha = m_raw_sha if m_raw_sha is not None else m_sha
    assert manifest_sha is not None

    prior_sha = _opt_sha256(
        raw["prior_manifest_sha256"], _join(path, "prior_manifest_sha256")
    )
    prior_obs_sha = _opt_sha256(
        raw.get("prior_observation_manifest_sha256"),
        _join(path, "prior_observation_manifest_sha256"),
    )
    cutoff_ts = _req_ts(raw["cutoff_ts"], _join(path, "cutoff_ts"))
    exported_ts = _req_ts(raw["exported_ts"], _join(path, "exported_ts"))
    rev_reason = _opt_reason(
        raw.get("revision_reason"), _join(path, "revision_reason")
    )
    rev_ev_refs = _req_id_list(
        raw.get("revision_evidence_refs", ()),
        _join(path, "revision_evidence_refs"),
        unique_sorted=True,
    )
    changed_cids = _req_id_list(
        raw.get("changed_cell_ids", ()),
        _join(path, "changed_cell_ids"),
        unique_sorted=True,
    )
    has_explicit_vis = "visible_changed_cell_ids" in raw
    vis_cids = (
        _req_id_list(
            raw["visible_changed_cell_ids"],
            _join(path, "visible_changed_cell_ids"),
            unique_sorted=True,
        )
        if has_explicit_vis
        else None
    )
    fact_latest_ts = _opt_ts(
        raw.get("fact_latest_ts"), _join(path, "fact_latest_ts")
    )
    fact_timing_verified = _opt_bool(
        raw.get("fact_timing_verified"), _join(path, "fact_timing_verified")
    )
    new_exec_detected = _req_bool(
        raw.get("new_execution_detected", False),
        _join(path, "new_execution_detected"),
    )
    rc_scope = _req_enum(
        raw.get("root_cause_scope", "batch_local"),
        ALLOWED_ROOT_CAUSE_SCOPES,
        _join(path, "root_cause_scope"),
    )
    rc_verified = _req_bool(
        raw.get("root_cause_verified", True),
        _join(path, "root_cause_verified"),
    )
    rc_batches = _req_id_list(
        raw.get("root_cause_affected_batches", ()),
        _join(path, "root_cause_affected_batches"),
        unique_sorted=True,
    )
    known_defective = _req_bool(
        raw.get("known_defective", False), _join(path, "known_defective")
    )
    defect_reason = _opt_reason(
        raw.get("defect_reason"), _join(path, "defect_reason")
    )
    plan_digest = _opt_sha256(
        raw.get("plan_digest"), _join(path, "plan_digest")
    )
    proj_digest = _opt_sha256(
        raw.get("projection_digest"), _join(path, "projection_digest")
    )
    contract_sha = _opt_sha256(
        raw.get("contract_manifest_sha256"),
        _join(path, "contract_manifest_sha256"),
    )
    exporter_id = _opt_id(raw.get("exporter_id"), _join(path, "exporter_id"))
    _opt_id(raw.get("registration_id"), _join(path, "registration_id"))

    audit_info = _parse_audit_input(
        raw["audit"], expected_exec=exec_repo, path=_join(path, "audit")
    )
    eff_contract_sha = contract_sha or audit_info["contract_manifest_sha256"]
    eff_exporter_id = exporter_id or audit_info["exporter_id"]
    seal_body = {
        "experiment_id": exp_id,
        "observation_id": obs_id,
        "executor_repo": exec_repo,
        "batch_id": batch_id,
        "batch_revision": batch_rev,
        "manifest_sha256": manifest_sha,
        "prior_manifest_sha256": prior_sha,
        "prior_observation_manifest_sha256": prior_obs_sha,
        "cutoff_ts": cutoff_ts,
        "exported_ts": exported_ts,
        "fact_latest_ts": fact_latest_ts,
        "plan_digest": plan_digest,
        "projection_digest": proj_digest,
        "contract_manifest_sha256": eff_contract_sha,
        "exporter_id": eff_exporter_id,
        "revision_reason": rev_reason,
        "revision_evidence_refs": list(rev_ev_refs),
        "changed_cell_ids": list(changed_cids),
        "visible_changed_cell_ids": (
            None if vis_cids is None else list(vis_cids)
        ),
        "audit_content_digest": audit_info["audit_content_digest"],
    }
    return {
        "input_path": path,
        "experiment_id": exp_id,
        "observation_id": obs_id,
        "executor_repo": exec_repo,
        "batch_id": batch_id,
        "batch_revision": batch_rev,
        "manifest_sha256": manifest_sha,
        "prior_manifest_sha256": prior_sha,
        "prior_observation_manifest_sha256": prior_obs_sha,
        "cutoff_ts": cutoff_ts,
        "exported_ts": exported_ts,
        "revision_reason": rev_reason,
        "revision_evidence_refs": rev_ev_refs,
        "changed_cell_ids": changed_cids,
        "visible_changed_cell_ids": vis_cids,
        "fact_latest_ts": fact_latest_ts,
        "fact_timing_verified": fact_timing_verified,
        "new_execution_detected": new_exec_detected,
        "root_cause_scope": rc_scope,
        "root_cause_verified": rc_verified,
        "root_cause_affected_batches": rc_batches,
        "known_defective": known_defective,
        "defect_reason": defect_reason,
        "plan_digest": plan_digest,
        "projection_digest": proj_digest,
        "contract_manifest_sha256": eff_contract_sha,
        "exporter_id": eff_exporter_id,
        "audit": audit_info,
        "seal_digest": audit_common.canonical_json_digest(seal_body),
    }


def _parse_selection_entry(
    raw: Any, path: str, *, plan_exp_id: str, planned_batches: frozenset[str]
) -> dict[str, Any]:
    plain = _thaw_clean(raw, path)
    _reject_private_keys(plain, path)
    _req_closed(
        plain,
        _SELECTION_REQUIRED_KEYS,
        path,
        optional=_SELECTION_OPTIONAL_KEYS,
    )
    if "schema_version" in plain:
        if (
            _req_int(plain["schema_version"], _join(path, "schema_version"))
            != SCHEMA_VERSION
        ):
            raise RevisionError(
                "invalid_format", _join(path, "schema_version")
            ) from None
    if "experiment_id" in plain:
        if (
            _req_id(plain["experiment_id"], _join(path, "experiment_id"))
            != plan_exp_id
        ):
            raise RevisionError(
                "experiment_mismatch", _join(path, "experiment_id")
            ) from None
    if "selection_mode" in plain:
        mode = plain["selection_mode"]
        if isinstance(mode, str) and mode.lower() in _IMPLICIT_LATEST_TOKENS:
            raise RevisionError(
                "implicit_latest_forbidden", _join(path, "selection_mode")
            ) from None
        if mode != "explicit":
            raise RevisionError(
                "invalid_format", _join(path, "selection_mode")
            ) from None

    raw_rev = plain["batch_revision"]
    if (
        isinstance(raw_rev, str)
        and raw_rev.lower() in _IMPLICIT_LATEST_TOKENS
    ):
        raise RevisionError(
            "implicit_latest_forbidden", _join(path, "batch_revision")
        ) from None
    batch_rev = _req_int(raw_rev, _join(path, "batch_revision"), minimum=1)

    exec_repo = _req_enum(
        plain["executor_repo"], ALLOWED_EXECUTORS, _join(path, "executor_repo")
    )
    batch_id = _req_id(plain["batch_id"], _join(path, "batch_id"))
    if batch_id not in planned_batches:
        raise RevisionError(
            "unknown_batch_id", _join(path, "batch_id")
        ) from None
    obs_id = _req_id(plain["observation_id"], _join(path, "observation_id"))

    m_sha = (
        _req_sha256(plain["manifest_sha256"], _join(path, "manifest_sha256"))
        if "manifest_sha256" in plain
        else None
    )
    m_raw = (
        _req_sha256(
            plain["manifest_raw_sha256"], _join(path, "manifest_raw_sha256")
        )
        if "manifest_raw_sha256" in plain
        else None
    )
    if m_sha is not None and m_raw is not None and m_sha != m_raw:
        raise RevisionError(
            "manifest_digest_mismatch", _join(path, "manifest_raw_sha256")
        ) from None
    pinned_sha = m_raw if m_raw is not None else m_sha

    adj_ref = _opt_id(
        plain.get("adjudication_ref"), _join(path, "adjudication_ref")
    )
    quarantined = _req_sha256_list(
        plain.get("quarantined_manifest_sha256s", ()),
        _join(path, "quarantined_manifest_sha256s"),
    )
    return {
        "path": path,
        "executor_repo": exec_repo,
        "batch_id": batch_id,
        "observation_id": obs_id,
        "batch_revision": batch_rev,
        "pinned_manifest_sha256": pinned_sha,
        "adjudication_ref": adj_ref,
        "quarantined_manifest_sha256s": frozenset(quarantined),
    }


# ---------------------------------------------------------------------------
# Cell diffing, visible-change detection, and chain verification
# ---------------------------------------------------------------------------


def _extract_cell_runs(
    audit_info: Mapping[str, Any], cid: str
) -> dict[str, Mapping[str, Any]]:
    csnap = audit_info["dispositions"].get(cid)
    if csnap is None:
        return {}
    return {str(r["run_id"]): r for r in csnap["runs"]}


def _extract_partition_unique_runs(
    audit_info: Mapping[str, Any],
) -> tuple[dict[str, str], ...]:
    pairs: set[tuple[str, str]] = set()
    for cid, csnap in audit_info["dispositions"].items():
        for run in csnap["runs"]:
            pairs.add((str(cid), str(run["run_id"])))
    return tuple(
        {"cell_id": cid, "run_id": rid} for cid, rid in sorted(pairs)
    )


def _cell_content_fingerprint(
    audit_info: Mapping[str, Any], cid: str
) -> str:
    csnap = audit_info["dispositions"].get(cid)
    rk = audit_info["receipt_keys"].get(cid)
    rk_stable = (
        None
        if rk is None
        else {
            "run_id": rk["run_id"],
            "receipt_digest": rk["receipt_digest"],
            "config_digest": rk["config_digest"],
            "input_digest": rk["input_digest"],
            "output_digest": rk["output_digest"],
            "output_version": rk["output_version"],
            "presentation_digest": rk["presentation_digest"],
            "witness_ref": rk["witness_ref"],
        }
    )
    return audit_common.canonical_json_digest(
        {"cell": csnap, "receipt_key": rk_stable}
    )


def _cell_visible_signature(
    audit_info: Mapping[str, Any], cid: str
) -> tuple[tuple[Any, ...], bool]:
    """Return canonical judge-visible signature and whether it is complete."""
    csnap = audit_info["dispositions"].get(cid)
    rk = audit_info["receipt_keys"].get(cid)
    parts: list[tuple[Any, ...]] = []
    complete = True
    if csnap is not None:
        for run in sorted(csnap["runs"], key=lambda r: str(r["run_id"])):
            idig = run["input_digest"]
            pdig = run["presentation_digest"]
            odig = run["output_digest"]
            over = run["output_version"]
            if pdig is None:
                complete = False
            parts.append((run["run_id"], idig, pdig, odig, over))
    if rk is not None:
        if rk["presentation_digest"] is None and rk["run_id"] is not None:
            complete = False
        parts.append(
            (
                "__rk__",
                rk["run_id"],
                rk["input_digest"],
                rk["presentation_digest"],
                rk["output_digest"],
                rk["output_version"],
            )
        )
    return tuple(parts), complete


def _verify_whole_pack(
    entry: Mapping[str, Any],
    *,
    plan_exp_id: str,
    plan_digest: str,
    expected_cells: tuple[str, ...],
    expected_proj_digest: str,
) -> list[dict[str, Any]]:
    reasons: list[dict[str, Any]] = []
    epath = str(entry["input_path"])
    pk_lbl = _part_key(entry["executor_repo"], entry["batch_id"])
    aud = entry["audit"]

    def _add(
        code: str,
        field: str,
        obj_kind: str = "batch",
        obj_id: str | None = None,
    ) -> None:
        reasons.append(
            c5_audit.make_reason(
                code, _join(epath, field), obj_kind, obj_id or pk_lbl
            )
        )

    if entry["experiment_id"] != plan_exp_id or (
        aud["experiment_id"] != plan_exp_id
    ):
        _add("experiment_mismatch", "experiment_id")
    if entry["plan_digest"] is not None and entry["plan_digest"] != (
        plan_digest
    ):
        _add("plan_digest_mismatch", "plan_digest")
    if aud["plan_digest"] != plan_digest:
        _add("plan_digest_mismatch", "audit.plan_digest")
    if aud["executor_repo"] != entry["executor_repo"]:
        _add("executor_mismatch", "audit.executor_repo")
    if aud["batch_id"] != entry["batch_id"]:
        _add("batch_mismatch", "audit.batch_id")
    if aud["observation_id"] != entry["observation_id"]:
        _add("observation_mismatch", "audit.observation_id")
    if aud["batch_revision"] != entry["batch_revision"]:
        _add("revision_mismatch", "audit.batch_revision")
    if aud["manifest_sha256"] != entry["manifest_sha256"]:
        _add("manifest_digest_mismatch", "audit.manifest_sha256")
    if entry["projection_digest"] is not None and (
        entry["projection_digest"] != expected_proj_digest
    ):
        _add("projection_digest_mismatch", "projection_digest")
    if aud["projection_digest"] is None:
        _add("missing_projection_digest", "audit.projection_digest")
    elif aud["projection_digest"] != expected_proj_digest:
        _add("projection_digest_mismatch", "audit.projection_digest")
    if aud["cutoff_ts"] is None:
        _add("missing_cutoff_ts", "audit.cutoff_ts")
    elif aud["cutoff_ts"] != entry["cutoff_ts"]:
        _add("cutoff_ts_mismatch", "audit.cutoff_ts")

    # Entry timing & post-cutoff guards (applies to v1 and all revisions)
    if _ts_dt(entry["exported_ts"]) < _ts_dt(entry["cutoff_ts"]):
        _add("invalid_export_timestamp", "exported_ts")
    if entry["new_execution_detected"]:
        _add("post_cutoff_execution", "new_execution_detected")
    if entry["fact_latest_ts"] is not None and (
        _ts_dt(entry["fact_latest_ts"]) > _ts_dt(entry["cutoff_ts"])
    ):
        _add("post_cutoff_execution", "fact_latest_ts")
    if entry["fact_timing_verified"] is False:
        _add("fact_timing_unverifiable", "fact_timing_verified")

    if not aud["witness_verified"]:
        _add("pack_reverification_failed", "audit.witness_verified")
    if aud["isolated"]:
        _add("pack_reverification_failed", "audit.isolated")
    if aud["budget"] == "unverified":
        _add("budget_unverified", "audit.budget")
    if not aud["exporter_verified"]:
        _add("shared_exporter_failure", "audit.exporter_verified")
    if not aud["authority_verified"]:
        _add("global_authorization_failure", "audit.authority_verified")
    if not aud["identity_verified"]:
        _add("global_identity_failure", "audit.identity_verified")

    if aud["is_full_audit"]:
        for afield in _FULL_AUDIT_ANOMALY_FIELDS:
            if aud["anomalies"][afield]:
                _add(afield, f"audit.{afield}")

    for rsn in aud["reasons"]:
        rcode = str(rsn["code"])
        if rcode in _PACK_BLOCKING_REASONS:
            _add(rcode, "audit.reasons")

    if tuple(sorted(aud["dispositions"].keys())) != expected_cells:
        _add("assigned_cell_mismatch", "audit.dispositions")

    for cid, csnap in sorted(aud["dispositions"].items()):
        cfield = f"audit.dispositions.{_safe_key(cid)}"
        if csnap["isolated"]:
            _add("cell_isolated", cfield, "cell", cid)
        if csnap["budget"] == "unverified":
            _add("budget_unverified", cfield, "cell", cid)
        if (
            csnap["observation_mode"] == "synthetic"
            or csnap["disposition"] == "synthetic_only"
            or any(
                r["observation_mode"] == "synthetic" for r in csnap["runs"]
            )
        ):
            _add("synthetic_observation", cfield, "cell", cid)
        for crsn in csnap["reasons"]:
            crcode = str(crsn["code"])
            if crcode in _PACK_BLOCKING_REASONS:
                _add(crcode, cfield, "cell", cid)

    all_cells_synthetic = bool(aud["dispositions"]) and all(
        csnap["observation_mode"] == "synthetic"
        and csnap["disposition"] == "synthetic_only"
        and not csnap["admitted"]
        and all(r["observation_mode"] == "synthetic" for r in csnap["runs"])
        for csnap in aud["dispositions"].values()
    )
    pure_synth_only = (
        all_cells_synthetic
        and bool(reasons)
        and all(r["code"] == "synthetic_observation" for r in reasons)
    )
    if (
        reasons
        and not pure_synth_only
        and not any(r["code"] == "pack_reverification_failed" for r in reasons)
    ):
        _add("pack_reverification_failed", "audit")
    return reasons


def _verify_step_transition(
    parent: Mapping[str, Any],
    curr: Mapping[str, Any],
    *,
    expected_cells: frozenset[str],
) -> tuple[list[dict[str, Any]], frozenset[str]]:
    """Verify one contiguous step (parent -> curr) and detect visible diffs."""
    reasons: list[dict[str, Any]] = []
    vis_changed: set[str] = set()
    epath = str(curr["input_path"])
    pk_lbl = _part_key(curr["executor_repo"], curr["batch_id"])

    def _add(code: str, field: str, obj_kind: str = "batch",
             obj_id: str | None = None) -> None:
        reasons.append(
            c5_audit.make_reason(
                code, _join(epath, field), obj_kind, obj_id or pk_lbl
            )
        )

    if curr["prior_observation_manifest_sha256"] is not None:
        _add("new_window_not_revision", "prior_observation_manifest_sha256")
    if curr["cutoff_ts"] != parent["cutoff_ts"]:
        _add("cutoff_ts_changed", "cutoff_ts")
        _add("post_cutoff_execution", "cutoff_ts")
    if _ts_dt(curr["exported_ts"]) < _ts_dt(curr["cutoff_ts"]) or (
        _ts_dt(curr["exported_ts"]) < _ts_dt(parent["exported_ts"])
    ):
        _add("invalid_export_timestamp", "exported_ts")

    rsn = curr["revision_reason"]
    if rsn is None:
        _add("missing_revision_reason", "revision_reason")
    elif rsn in FORBIDDEN_REVISION_REASONS:
        _add("forbidden_revision_reason", "revision_reason")
        if rsn in {"new_observation_window", "window_extension"}:
            _add("new_window_not_revision", "revision_reason")
        else:
            _add("post_cutoff_execution", "revision_reason")

    if not curr["revision_evidence_refs"]:
        _add("missing_revision_evidence", "revision_evidence_refs")

    changed = curr["changed_cell_ids"]
    if not changed:
        _add("missing_changed_cells", "changed_cell_ids")
    for cid in changed:
        if cid not in expected_cells:
            _add("changed_cell_out_of_scope", "changed_cell_ids", "cell", cid)

    # Provable pre-cutoff fact timing (fail-closed: BOTH ts & verified req)
    fact_ts = curr["fact_latest_ts"]
    ft_ver = curr["fact_timing_verified"]
    if curr["new_execution_detected"]:
        _add("post_cutoff_execution", "new_execution_detected")
    if fact_ts is None:
        _add("fact_timing_unverifiable", "fact_latest_ts")
    elif _ts_dt(fact_ts) > _ts_dt(curr["cutoff_ts"]):
        _add("post_cutoff_execution", "fact_latest_ts")
    if ft_ver is not True:
        _add("fact_timing_unverifiable", "fact_timing_verified")

    # Execution identity preservation & change-scope verification
    p_aud = parent["audit"]
    c_aud = curr["audit"]
    changed_set = frozenset(changed)
    for cid in sorted(expected_cells):
        p_cell = p_aud["dispositions"].get(cid)
        c_cell = c_aud["dispositions"].get(cid)
        if p_cell is None or c_cell is None:
            continue
        p_runs = _extract_cell_runs(p_aud, cid)
        c_runs = _extract_cell_runs(c_aud, cid)
        if set(c_runs.keys()) != set(p_runs.keys()):
            _add("execution_identity_changed", "audit.dispositions", "cell",
                 cid)
            _add("post_cutoff_execution", "audit.dispositions", "cell", cid)
        if p_cell["progress_state"] == "not_run" and (
            c_cell["progress_state"] != "not_run"
        ):
            _add("post_cutoff_execution", "audit.dispositions", "cell", cid)
        if (
            p_cell["progress_state"] in _NON_TERMINAL_STATES
            and c_cell["progress_state"] == "terminal"
        ):
            _add("post_cutoff_execution", "audit.dispositions", "cell", cid)
        if (
            p_cell["terminal_status"] in _FAILED_TERMINAL_STATES
            and c_cell["terminal_status"] == "succeeded"
        ):
            _add("post_cutoff_execution", "audit.dispositions", "cell", cid)
            _add(
                "execution_identity_changed",
                "audit.dispositions",
                "cell",
                cid,
            )
        if (
            p_cell["observation_mode"] == "synthetic"
            and c_cell["observation_mode"] == "observed"
        ):
            _add(
                "execution_identity_changed",
                "audit.dispositions",
                "cell",
                cid,
            )
            _add("synthetic_observation", "audit.dispositions", "cell", cid)
        if (
            p_cell["charged"] is not None
            and c_cell["charged"] is not None
            and c_cell["charged"] < p_cell["charged"]
        ):
            _add("accounting_regression", "audit.dispositions", "cell", cid)
            _add(
                "execution_identity_changed",
                "audit.dispositions",
                "cell",
                cid,
            )
        if (
            p_cell["known_failures"] is not None
            and c_cell["known_failures"] is not None
            and c_cell["known_failures"] < p_cell["known_failures"]
        ):
            _add("accounting_regression", "audit.dispositions", "cell", cid)
            _add(
                "execution_identity_changed",
                "audit.dispositions",
                "cell",
                cid,
            )

        for rid in sorted(set(p_runs.keys()) & set(c_runs.keys())):
            pr = p_runs[rid]
            cr = c_runs[rid]
            if any(cr[f] != pr[f] for f in _IMMUTABLE_RUN_FIELDS):
                _add(
                    "execution_identity_changed",
                    "audit.dispositions",
                    "run",
                    rid,
                )
            if (
                pr["run_status"] in _FAILED_TERMINAL_STATES
                and cr["run_status"] == "succeeded"
            ):
                _add(
                    "post_cutoff_execution", "audit.dispositions", "run", rid
                )
                _add(
                    "execution_identity_changed",
                    "audit.dispositions",
                    "run",
                    rid,
                )
            if (
                pr["progress_state"] in _NON_TERMINAL_STATES
                and cr["progress_state"] == "terminal"
            ):
                _add(
                    "post_cutoff_execution", "audit.dispositions", "run", rid
                )
            if (
                pr["observation_mode"] == "synthetic"
                and cr["observation_mode"] == "observed"
            ):
                _add(
                    "execution_identity_changed",
                    "audit.dispositions",
                    "run",
                    rid,
                )
                _add(
                    "synthetic_observation", "audit.dispositions", "run", rid
                )

        if cid not in changed_set:
            if _cell_content_fingerprint(p_aud, cid) != (
                _cell_content_fingerprint(c_aud, cid)
            ):
                _add(
                    "unexplained_cell_change",
                    "changed_cell_ids",
                    "cell",
                    cid,
                )
        else:
            p_sig, p_ok = _cell_visible_signature(p_aud, cid)
            c_sig, c_ok = _cell_visible_signature(c_aud, cid)
            if p_sig != c_sig or not p_ok or not c_ok:
                vis_changed.add(cid)

    exp_vis = curr["visible_changed_cell_ids"]
    if exp_vis is not None:
        exp_vis_set = frozenset(exp_vis)
        if not exp_vis_set.issubset(changed_set):
            _add("visible_change_scope_mismatch", "visible_changed_cell_ids")
        if not vis_changed.issubset(exp_vis_set):
            _add("visible_change_scope_mismatch", "visible_changed_cell_ids")
        vis_changed |= exp_vis_set

    return reasons, frozenset(vis_changed)


def _dedup_partition_nodes(
    entries: Sequence[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    int,
    frozenset[int],
    dict[int, list[dict[str, Any]]],
]:
    """Deduplicate identical sealed transmissions and detect rev conflicts."""
    by_seal: dict[str, dict[str, Any]] = {}
    dup_count = 0
    for entry in entries:
        seal = entry["seal_digest"]
        prev = by_seal.get(seal)
        if prev is not None:
            dup_count += 1
            if entry["known_defective"]:
                prev["known_defective"] = True
            if entry["fact_timing_verified"] is False:
                prev["fact_timing_verified"] = False
            if not entry["root_cause_verified"]:
                prev["root_cause_verified"] = False
            if entry["root_cause_scope"] == "unknown":
                prev["root_cause_scope"] = "unknown"
            if entry["new_execution_detected"]:
                prev["new_execution_detected"] = True
        else:
            by_seal[seal] = dict(entry)

    unique = list(by_seal.values())
    by_rev: dict[int, list[dict[str, Any]]] = {}
    for node in unique:
        by_rev.setdefault(int(node["batch_revision"]), []).append(node)
    conflict_revs = frozenset(
        rev for rev, items in by_rev.items() if len(items) > 1
    )
    return unique, dup_count, conflict_revs, by_rev


def _is_partition_remediated(
    pk: tuple[str, str],
    defect_entry: Mapping[str, Any],
    selected_info: Mapping[tuple[str, str], Mapping[str, Any]],
) -> bool:
    info = selected_info.get(pk)
    if (
        info is None
        or not info["usable"]
        or info["selected_revision"] is None
        or int(info["selected_revision"]) <= 1
        or info["exported_ts"] is None
    ):
        return False
    if _ts_dt(str(info["exported_ts"])) < _ts_dt(
        str(defect_entry["exported_ts"])
    ):
        return False
    src_pk = (defect_entry["executor_repo"], defect_entry["batch_id"])
    if pk == src_pk and int(info["selected_revision"]) < int(
        defect_entry["batch_revision"]
    ):
        return False
    return True


def _compute_common_cause_blocks(
    entries: Sequence[Mapping[str, Any]],
    *,
    required_parts: frozenset[tuple[str, str]],
    target_obs: str | None,
    selected_info: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Compute fail-closed common-cause blast radius across partitions."""
    blocks: dict[tuple[str, str], list[dict[str, Any]]] = {
        pk: [] for pk in required_parts
    }
    relevant = [
        e
        for e in entries
        if target_obs is None or e["observation_id"] == target_obs
    ]
    for entry in relevant:
        scope = entry["root_cause_scope"]
        verified = entry["root_cause_verified"]
        epath = str(entry["input_path"])
        src_exec = entry["executor_repo"]
        src_batch = entry["batch_id"]
        src_exp = entry["exporter_id"]

        if scope == "unknown" or not verified:
            for pk in required_parts:
                blocks[pk].append(
                    c5_audit.make_reason(
                        "unknown_common_cause_scope",
                        _join(epath, "root_cause_scope"),
                        "batch",
                        _part_key(*pk),
                    )
                )
        elif scope == "shared_manifest":
            for pk in required_parts:
                if not _is_partition_remediated(pk, entry, selected_info):
                    blocks[pk].append(
                        c5_audit.make_reason(
                            "shared_common_cause_unremediated",
                            _join(epath, "root_cause_scope"),
                            "batch",
                            _part_key(*pk),
                        )
                    )
        elif scope == "shared_exporter":
            named = frozenset(entry["root_cause_affected_batches"])
            for pk in required_parts:
                ex, bid = pk
                in_blast = (bid in named) if named else (ex == src_exec)
                if in_blast and not _is_partition_remediated(
                    pk, entry, selected_info
                ):
                    blocks[pk].append(
                        c5_audit.make_reason(
                            "shared_common_cause_unremediated",
                            _join(epath, "root_cause_scope"),
                            "batch",
                            _part_key(*pk),
                        )
                    )
        elif entry["root_cause_affected_batches"]:
            for bid in entry["root_cause_affected_batches"]:
                pk = (src_exec, bid)
                if (
                    bid != src_batch
                    and pk in required_parts
                    and not _is_partition_remediated(pk, entry, selected_info)
                ):
                    blocks[pk].append(
                        c5_audit.make_reason(
                            "shared_common_cause_unremediated",
                            _join(epath, "root_cause_affected_batches"),
                            "batch",
                            _part_key(*pk),
                        )
                    )
        if not entry["audit"]["exporter_verified"]:
            for pk in required_parts:
                if src_exp is None or pk[0] == src_exec:
                    blocks[pk].append(
                        c5_audit.make_reason(
                            "shared_exporter_failure",
                            _join(epath, "audit.exporter_verified"),
                            "batch",
                            _part_key(*pk),
                        )
                    )
    return blocks


def _branch_summary(node: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "batch_revision": int(node["batch_revision"]),
        "manifest_sha256": str(node["manifest_sha256"]),
        "prior_manifest_sha256": node["prior_manifest_sha256"],
        "exported_ts": str(node["exported_ts"]),
        "isolated": True,
    }


def _seal_selection_row(body: dict[str, Any]) -> Row:
    body_with_digest = {
        **body,
        "selection_digest": audit_common.canonical_json_digest(body),
    }
    return c5_audit.freeze_value(body_with_digest)


# ---------------------------------------------------------------------------
# Public helper: build_registry_entry
# ---------------------------------------------------------------------------


def build_registry_entry(
    *,
    audit: c5_audit.Audit | Row,
    prior_manifest_sha256: str | None = None,
    prior_observation_manifest_sha256: str | None = None,
    exported_ts: str,
    cutoff_ts: str | None = None,
    revision_reason: str | None = None,
    revision_evidence_refs: Sequence[str] = (),
    changed_cell_ids: Sequence[str] = (),
    visible_changed_cell_ids: Sequence[str] | None = None,
    fact_latest_ts: str | None = None,
    fact_timing_verified: bool | None = None,
    new_execution_detected: bool = False,
    root_cause_scope: str = "batch_local",
    root_cause_verified: bool = True,
    root_cause_affected_batches: Sequence[str] = (),
    known_defective: bool = False,
    defect_reason: str | None = None,
    manifest_raw_sha256: str | None = None,
    registration_id: str | None = None,
) -> Row:
    """Build and validate a canonical external delivery registration row."""
    if isinstance(audit, c5_audit.Audit):
        exp_id = audit.experiment_id
        obs_id = audit.observation_id
        exec_repo = audit.executor_repo
        batch_id = audit.batch_id
        batch_rev = audit.batch_revision
        m_sha = (
            manifest_raw_sha256
            if manifest_raw_sha256 is not None
            else audit.manifest_sha256
        )
        c_ts = cutoff_ts if cutoff_ts is not None else audit.cutoff_ts
        aud_payload: Any = audit.to_dict()
    elif isinstance(audit, Mapping):
        plain_aud = _thaw_clean(audit, "audit")
        exp_id = _req_id(plain_aud.get("experiment_id"), "audit.experiment_id")
        obs_id = _req_id(
            plain_aud.get("observation_id"), "audit.observation_id"
        )
        exec_repo = _req_enum(
            plain_aud.get("executor_repo"),
            ALLOWED_EXECUTORS,
            "audit.executor_repo",
        )
        batch_id = _req_id(plain_aud.get("batch_id"), "audit.batch_id")
        batch_rev = _req_int(
            plain_aud.get("batch_revision"), "audit.batch_revision", minimum=1
        )
        m_sha = (
            manifest_raw_sha256
            if manifest_raw_sha256 is not None
            else _req_sha256(
                plain_aud.get("manifest_sha256"), "audit.manifest_sha256"
            )
        )
        c_ts = (
            cutoff_ts
            if cutoff_ts is not None
            else _req_ts(plain_aud.get("cutoff_ts"), "audit.cutoff_ts")
        )
        aud_payload = plain_aud
    else:
        raise RevisionError("invalid_format", "audit") from None

    rev_refs_list = list(
        _req_seq(revision_evidence_refs, "revision_evidence_refs")
    )
    changed_list = list(_req_seq(changed_cell_ids, "changed_cell_ids"))
    rc_batches_list = list(
        _req_seq(root_cause_affected_batches, "root_cause_affected_batches")
    )
    entry: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": exp_id,
        "observation_id": obs_id,
        "executor_repo": exec_repo,
        "batch_id": batch_id,
        "batch_revision": batch_rev,
        "manifest_raw_sha256": m_sha,
        "prior_manifest_sha256": prior_manifest_sha256,
        "cutoff_ts": c_ts,
        "exported_ts": exported_ts,
        "audit": aud_payload,
        "revision_evidence_refs": rev_refs_list,
        "changed_cell_ids": changed_list,
        "new_execution_detected": new_execution_detected,
        "root_cause_scope": root_cause_scope,
        "root_cause_verified": root_cause_verified,
        "root_cause_affected_batches": rc_batches_list,
        "known_defective": known_defective,
    }
    if prior_observation_manifest_sha256 is not None:
        entry["prior_observation_manifest_sha256"] = (
            prior_observation_manifest_sha256
        )
    if revision_reason is not None:
        entry["revision_reason"] = revision_reason
    if visible_changed_cell_ids is not None:
        entry["visible_changed_cell_ids"] = list(
            _req_seq(visible_changed_cell_ids, "visible_changed_cell_ids")
        )
    if fact_latest_ts is not None:
        entry["fact_latest_ts"] = fact_latest_ts
    if fact_timing_verified is not None:
        entry["fact_timing_verified"] = fact_timing_verified
    if defect_reason is not None:
        entry["defect_reason"] = defect_reason
    if registration_id is not None:
        entry["registration_id"] = registration_id
    _parse_registry_entry(entry, "registry_entry")
    return c5_audit.freeze_value(entry)


# ---------------------------------------------------------------------------
# Public API 1: select_revisions(plan, registry, selection) -> Rows
# ---------------------------------------------------------------------------


def select_revisions(
    plan: Row, registry: Rows, selection: Rows
) -> Rows:
    """Explicitly select and verify one revision per planned partition.

    Never auto-selects from competing branches or directory latest files.
    Validates predecessor chains, raw manifest SHA-256 digests, idempotency
    vs same-revision conflicts, observation-window separation, pre-cutoff
    fact timing, execution-identity preservation, change scope, whole-pack
    re-verification, known-defective old pack restrictions, and fail-closed
    common-cause blast-radius isolation.
    """
    return _select_revisions_internal(
        plan, registry, selection, historical_mode=False
    )


def _select_revisions_internal(
    plan: Row,
    registry: Rows,
    selection: Rows,
    *,
    historical_mode: bool,
) -> Rows:
    try:
        frozen_plan = c5_plan.freeze_plan(plan)
    except c5_plan.PlanContractError as exc:
        raise RevisionError(exc.code, exc.path) from None

    exp_id = str(frozen_plan["experiment_id"])
    plan_digest = str(frozen_plan["plan_digest"])
    planned_batches = frozenset(str(b) for b in frozen_plan["batches"])
    cells_by_part: dict[tuple[str, str], tuple[str, ...]] = {}
    proj_by_part: dict[tuple[str, str], str] = {}
    for ex in sorted(ALLOWED_EXECUTORS):
        for bid in sorted(planned_batches):
            cids = tuple(
                sorted(
                    str(c["cell_id"])
                    for c in frozen_plan["cells"]
                    if c["executor_repo"] == ex and c["batch_id"] == bid
                )
            )
            if cids:
                cells_by_part[(ex, bid)] = cids
                proj_by_part[(ex, bid)] = str(
                    c5_plan.project(frozen_plan, ex, bid)["projection_digest"]
                )
    required_parts = frozenset(cells_by_part.keys())

    reg_seq = _req_seq(registry, "registry")
    sel_seq = _req_seq(selection, "selection")
    parsed_reg = [
        _parse_registry_entry(item, f"registry[{idx}]")
        for idx, item in enumerate(reg_seq)
    ]

    sel_by_part: dict[tuple[str, str], dict[str, Any]] = {}
    for idx, item in enumerate(sel_seq):
        sp = _parse_selection_entry(
            item,
            f"selection[{idx}]",
            plan_exp_id=exp_id,
            planned_batches=planned_batches,
        )
        pk = (sp["executor_repo"], sp["batch_id"])
        if pk in sel_by_part:
            raise RevisionError(
                "duplicate_selection", f"selection[{idx}].batch_id"
            ) from None
        sel_by_part[pk] = sp

    selected_obs = {sp["observation_id"] for sp in sel_by_part.values()}
    cross_window_splicing = len(selected_obs) > 1
    single_obs = next(iter(selected_obs)) if len(selected_obs) == 1 else None

    # Index all manifest digests across windows for cross-window checks
    manifest_windows: dict[tuple[str, str, str], set[str]] = {}
    for e in parsed_reg:
        if e["experiment_id"] == exp_id:
            mkey = (e["executor_repo"], e["batch_id"], e["manifest_sha256"])
            manifest_windows.setdefault(mkey, set()).add(e["observation_id"])

    # Evaluate each required partition independently first
    prelim: dict[tuple[str, str], dict[str, Any]] = {}
    all_parts = sorted(required_parts | set(sel_by_part.keys()))
    for pk in all_parts:
        ex, bid = pk
        pk_lbl = _part_key(ex, bid)
        expected_cids = cells_by_part.get(pk, ())
        expected_cset = frozenset(expected_cids)
        sp = sel_by_part.get(pk)
        reasons: list[dict[str, Any]] = []
        conflict_branches: list[dict[str, Any]] = []

        if pk not in required_parts:
            reasons.append(
                c5_audit.make_reason(
                    "empty_partition_no_obligation",
                    f"selection[{pk_lbl}]",
                    "batch",
                    pk_lbl,
                )
            )
            prelim[pk] = _build_unusable_prelim(
                exp_id,
                plan_digest,
                ex,
                bid,
                obs_id=None if sp is None else sp["observation_id"],
                req_rev=None if sp is None else sp["batch_revision"],
                reasons=reasons,
            )
            continue

        if sp is None:
            reasons.append(
                c5_audit.make_reason(
                    "missing_selection",
                    f"selection[{pk_lbl}]",
                    "batch",
                    pk_lbl,
                )
            )
            prelim[pk] = _build_unusable_prelim(
                exp_id, plan_digest, ex, bid, reasons=reasons
            )
            continue

        obs_id = sp["observation_id"]
        req_rev = sp["batch_revision"]
        allow_hist = historical_mode
        if cross_window_splicing:
            reasons.append(
                c5_audit.make_reason(
                    "cross_window_splicing",
                    f"{sp['path']}.observation_id",
                    "batch",
                    pk_lbl,
                )
            )
            reasons.append(
                c5_audit.make_reason(
                    "observation_window_mismatch",
                    f"{sp['path']}.observation_id",
                    "batch",
                    pk_lbl,
                )
            )

        part_entries = [
            e
            for e in parsed_reg
            if e["experiment_id"] == exp_id
            and e["executor_repo"] == ex
            and e["batch_id"] == bid
            and e["observation_id"] == obs_id
        ]
        unique_nodes, dup_count, conflict_revs, by_rev = (
            _dedup_partition_nodes(part_entries)
        )
        by_sha: dict[str, list[dict[str, Any]]] = {}
        children_by_prior: dict[str, list[dict[str, Any]]] = {}
        defect_children_by_prior: dict[str, list[dict[str, Any]]] = {}
        for node in unique_nodes:
            by_sha.setdefault(node["manifest_sha256"], []).append(node)
            p_sha = node["prior_manifest_sha256"]
            if p_sha is not None:
                children_by_prior.setdefault(p_sha, []).append(node)
                rrsn = node["revision_reason"]
                if rrsn is None or rrsn not in FORBIDDEN_REVISION_REASONS:
                    defect_children_by_prior.setdefault(p_sha, []).append(node)

        # Detect same-revision conflict on requested revision
        rev_candidates = by_rev.get(req_rev, [])
        if req_rev in conflict_revs:
            reasons.append(
                c5_audit.make_reason(
                    "same_revision_content_conflict",
                    f"batches[{pk_lbl}]",
                    "batch",
                    pk_lbl,
                )
            )
            reasons.append(
                c5_audit.make_reason(
                    "identifier_conflict",
                    f"batches[{pk_lbl}]",
                    "batch",
                    pk_lbl,
                )
            )
            # Check if colliding nodes also share a predecessor (fork)
            priors = [
                n["prior_manifest_sha256"]
                for n in rev_candidates
                if n["prior_manifest_sha256"] is not None
            ]
            if len(priors) > len(set(priors)) or req_rev == 1:
                reasons.append(
                    c5_audit.make_reason(
                        "predecessor_fork",
                        f"batches[{pk_lbl}]",
                        "batch",
                        pk_lbl,
                    )
                )
            conflict_branches.extend(
                _branch_summary(n)
                for n in sorted(
                    rev_candidates,
                    key=lambda x: (x["batch_revision"], x["manifest_sha256"]),
                )
            )
            prelim[pk] = _build_unusable_prelim(
                exp_id,
                plan_digest,
                ex,
                bid,
                obs_id=obs_id,
                req_rev=req_rev,
                dup_count=dup_count,
                conflict_branches=conflict_branches,
                reasons=reasons,
            )
            continue

        if not rev_candidates:
            reasons.append(
                c5_audit.make_reason(
                    "revision_not_registered",
                    f"{sp['path']}.batch_revision",
                    "batch",
                    pk_lbl,
                )
            )
            prelim[pk] = _build_unusable_prelim(
                exp_id,
                plan_digest,
                ex,
                bid,
                obs_id=obs_id,
                req_rev=req_rev,
                dup_count=dup_count,
                reasons=reasons,
            )
            continue

        target = rev_candidates[0]
        if (
            sp["pinned_manifest_sha256"] is not None
            and sp["pinned_manifest_sha256"] != target["manifest_sha256"]
        ):
            reasons.append(
                c5_audit.make_reason(
                    "manifest_digest_mismatch",
                    f"{sp['path']}.manifest_raw_sha256",
                    "batch",
                    pk_lbl,
                )
            )

        # Known-defective check on target
        t_sha = target["manifest_sha256"]
        superseded_by_defect = bool(defect_children_by_prior.get(t_sha))
        is_defective = bool(target["known_defective"]) or superseded_by_defect
        new_ok = (not is_defective) and (not allow_hist)
        if is_defective and not allow_hist:
            reasons.append(
                c5_audit.make_reason(
                    "known_defective_pack",
                    f"batches[{pk_lbl}]",
                    "batch",
                    pk_lbl,
                )
            )

        # Walk contiguous predecessor chain from target back to v1
        chain: list[dict[str, Any]] = []
        visited_shas: set[str] = set()
        curr: dict[str, Any] | None = target
        while curr is not None:
            csha = curr["manifest_sha256"]
            if csha in visited_shas:
                reasons.append(
                    c5_audit.make_reason(
                        "predecessor_cycle",
                        f"{curr['input_path']}.prior_manifest_sha256",
                        "batch",
                        pk_lbl,
                    )
                )
                break
            visited_shas.add(csha)
            chain.append(curr)

            sha_entries = by_sha.get(csha, [])
            if len(sha_entries) > 1:
                revs_for_sha = {int(n["batch_revision"]) for n in sha_entries}
                if len(revs_for_sha) > 1:
                    reasons.append(
                        c5_audit.make_reason(
                            "same_manifest_multiple_revisions",
                            f"{curr['input_path']}.manifest_raw_sha256",
                            "batch",
                            pk_lbl,
                        )
                    )
                    reasons.append(
                        c5_audit.make_reason(
                            "identifier_conflict",
                            f"{curr['input_path']}.manifest_raw_sha256",
                            "batch",
                            pk_lbl,
                        )
                    )

            crev = int(curr["batch_revision"])
            if crev in conflict_revs:
                reasons.append(
                    c5_audit.make_reason(
                        "same_revision_content_conflict",
                        f"batches[{pk_lbl}]",
                        "batch",
                        pk_lbl,
                    )
                )
                reasons.append(
                    c5_audit.make_reason(
                        "identifier_conflict",
                        f"batches[{pk_lbl}]",
                        "batch",
                        pk_lbl,
                    )
                )

            psha = curr["prior_manifest_sha256"]
            if crev == 1:
                if psha is not None:
                    reasons.append(
                        c5_audit.make_reason(
                            "invalid_v1_predecessor",
                            f"{curr['input_path']}.prior_manifest_sha256",
                            "batch",
                            pk_lbl,
                        )
                    )
                if curr["revision_reason"] is not None or (
                    curr["revision_evidence_refs"]
                ) or curr["changed_cell_ids"]:
                    reasons.append(
                        c5_audit.make_reason(
                            "invalid_v1_revision_metadata",
                            curr["input_path"],
                            "batch",
                            pk_lbl,
                        )
                    )
                if _ts_dt(curr["exported_ts"]) < _ts_dt(curr["cutoff_ts"]):
                    reasons.append(
                        c5_audit.make_reason(
                            "invalid_export_timestamp",
                            f"{curr['input_path']}.exported_ts",
                            "batch",
                            pk_lbl,
                        )
                    )
                if curr["new_execution_detected"]:
                    reasons.append(
                        c5_audit.make_reason(
                            "post_cutoff_execution",
                            f"{curr['input_path']}.new_execution_detected",
                            "batch",
                            pk_lbl,
                        )
                    )
                if curr["fact_latest_ts"] is not None and (
                    _ts_dt(curr["fact_latest_ts"]) > _ts_dt(curr["cutoff_ts"])
                ):
                    reasons.append(
                        c5_audit.make_reason(
                            "post_cutoff_execution",
                            f"{curr['input_path']}.fact_latest_ts",
                            "batch",
                            pk_lbl,
                        )
                    )
                if curr["fact_timing_verified"] is False:
                    reasons.append(
                        c5_audit.make_reason(
                            "fact_timing_unverifiable",
                            f"{curr['input_path']}.fact_timing_verified",
                            "batch",
                            pk_lbl,
                        )
                    )
                pobs = curr["prior_observation_manifest_sha256"]
                if pobs is not None:
                    wins = manifest_windows.get((ex, bid, pobs), set())
                    if obs_id in wins:
                        reasons.append(
                            c5_audit.make_reason(
                                "invalid_observation_link",
                                f"{curr['input_path']}"
                                ".prior_observation_manifest_sha256",
                                "batch",
                                pk_lbl,
                            )
                        )
                break

            # crev > 1: check predecessor existence, cycle, window, fork
            if psha is None:
                reasons.append(
                    c5_audit.make_reason(
                        "missing_predecessor",
                        f"{curr['input_path']}.prior_manifest_sha256",
                        "batch",
                        pk_lbl,
                    )
                )
                break

            if psha in visited_shas:
                reasons.append(
                    c5_audit.make_reason(
                        "predecessor_cycle",
                        f"{curr['input_path']}.prior_manifest_sha256",
                        "batch",
                        pk_lbl,
                    )
                )
                break

            # Fork check at predecessor psha
            siblings = children_by_prior.get(psha, [])
            if len(siblings) > 1:
                competing = [
                    s for s in siblings if s["manifest_sha256"] != csha
                ]
                competing_shas = frozenset(
                    s["manifest_sha256"] for s in competing
                )
                conflict_branches.extend(
                    _branch_summary(s)
                    for s in sorted(
                        competing,
                        key=lambda x: (
                            x["batch_revision"],
                            x["manifest_sha256"],
                        ),
                    )
                )
                has_same_rev_sibling = any(
                    s["batch_revision"] == crev for s in competing
                )
                adjudicated_ok = (
                    not has_same_rev_sibling
                    and sp["adjudication_ref"] is not None
                    and sp["pinned_manifest_sha256"] == target[
                        "manifest_sha256"
                    ]
                    and competing_shas.issubset(
                        sp["quarantined_manifest_sha256s"]
                    )
                )
                if not adjudicated_ok:
                    reasons.append(
                        c5_audit.make_reason(
                            "predecessor_fork",
                            f"{curr['input_path']}.prior_manifest_sha256",
                            "batch",
                            pk_lbl,
                        )
                    )

            parent_matches = by_sha.get(psha, [])
            if not parent_matches:
                other_wins = manifest_windows.get((ex, bid, psha), set()) - {
                    obs_id
                }
                if other_wins:
                    reasons.append(
                        c5_audit.make_reason(
                            "cross_window_revision",
                            f"{curr['input_path']}.prior_manifest_sha256",
                            "batch",
                            pk_lbl,
                        )
                    )
                    reasons.append(
                        c5_audit.make_reason(
                            "new_window_not_revision",
                            f"{curr['input_path']}.prior_manifest_sha256",
                            "batch",
                            pk_lbl,
                        )
                    )
                else:
                    reasons.append(
                        c5_audit.make_reason(
                            "missing_predecessor",
                            f"{curr['input_path']}.prior_manifest_sha256",
                            "batch",
                            pk_lbl,
                        )
                    )
                    if any(r < crev - 1 for r in by_rev):
                        reasons.append(
                            c5_audit.make_reason(
                                "skipped_revision",
                                f"{curr['input_path']}.batch_revision",
                                "batch",
                                pk_lbl,
                            )
                        )
                break

            if len(parent_matches) > 1:
                revs_p = {int(n["batch_revision"]) for n in parent_matches}
                code_p = (
                    "same_manifest_multiple_revisions"
                    if len(revs_p) > 1
                    else "same_revision_content_conflict"
                )
                reasons.append(
                    c5_audit.make_reason(
                        code_p,
                        f"{curr['input_path']}.prior_manifest_sha256",
                        "batch",
                        pk_lbl,
                    )
                )
                break

            parent = parent_matches[0]
            if parent["prior_manifest_sha256"] in visited_shas:
                reasons.append(
                    c5_audit.make_reason(
                        "predecessor_cycle",
                        f"{curr['input_path']}.prior_manifest_sha256",
                        "batch",
                        pk_lbl,
                    )
                )
                break
            if int(parent["batch_revision"]) != crev - 1:
                reasons.append(
                    c5_audit.make_reason(
                        "skipped_revision",
                        f"{curr['input_path']}.batch_revision",
                        "batch",
                        pk_lbl,
                    )
                )
                break
            curr = parent

        chain_fwd = list(reversed(chain))
        chain_shas = frozenset(n["manifest_sha256"] for n in chain_fwd)
        if sp["quarantined_manifest_sha256s"] & chain_shas:
            reasons.append(
                c5_audit.make_reason(
                    "quarantine_target_conflict",
                    f"{sp['path']}.quarantined_manifest_sha256s",
                    "batch",
                    pk_lbl,
                )
            )
        agg_changed: set[str] = set()
        agg_vis_changed: set[str] = set()
        if chain_fwd and int(chain_fwd[0]["batch_revision"]) == 1:
            for prev_node, next_node in zip(chain_fwd, chain_fwd[1:]):
                step_reasons, step_vis = _verify_step_transition(
                    prev_node, next_node, expected_cells=expected_cset
                )
                reasons.extend(step_reasons)
                agg_changed.update(next_node["changed_cell_ids"])
                agg_vis_changed.update(step_vis)

        # Whole-pack independent re-verification of target
        reasons.extend(
            _verify_whole_pack(
                target,
                plan_exp_id=exp_id,
                plan_digest=plan_digest,
                expected_cells=expected_cids,
                expected_proj_digest=proj_by_part[pk],
            )
        )

        # Deduplicate conflict branch summaries
        dedup_branches: list[dict[str, Any]] = []
        seen_b: set[tuple[int, str]] = set()
        for br in conflict_branches:
            bkey = (br["batch_revision"], br["manifest_sha256"])
            if bkey not in seen_b:
                seen_b.add(bkey)
                dedup_branches.append(br)

        clean_reasons = c5_audit.dedup_reasons(reasons)
        prelim_usable = len(clean_reasons) == 0
        t_disps = target["audit"]["dispositions"]
        pure_synth_verified = (
            bool(clean_reasons)
            and not is_defective
            and all(
                r["code"] == "synthetic_observation" for r in clean_reasons
            )
            and bool(t_disps)
            and all(
                cs["observation_mode"] == "synthetic"
                and cs["disposition"] == "synthetic_only"
                and not cs["admitted"]
                and all(
                    r["observation_mode"] == "synthetic" for r in cs["runs"]
                )
                for cs in t_disps.values()
            )
        )
        emit_delivery = prelim_usable or pure_synth_verified
        prelim[pk] = {
            "experiment_id": exp_id,
            "plan_digest": plan_digest,
            "executor_repo": ex,
            "batch_id": bid,
            "observation_id": obs_id,
            "requested_revision": req_rev,
            "selected_revision": req_rev if emit_delivery else None,
            "manifest_sha256": target["manifest_sha256"],
            "manifest_raw_sha256": target["manifest_sha256"],
            "prior_manifest_sha256": target["prior_manifest_sha256"],
            "cutoff_ts": target["cutoff_ts"],
            "exported_ts": target["exported_ts"],
            "chain_digests": [n["manifest_sha256"] for n in chain_fwd],
            "usable": prelim_usable,
            "selected": prelim_usable,
            "auto_selected": False,
            "explicitly_selected": True,
            "isolated": not emit_delivery,
            "common_cause_isolated": False,
            "known_defective": is_defective,
            "new_conclusion_allowed": new_ok and prelim_usable,
            "idempotent_duplicates": dup_count,
            "changed_cell_ids": sorted(agg_changed),
            "visible_changed_cell_ids": sorted(agg_vis_changed),
            "unique_runs": list(
                _extract_partition_unique_runs(target["audit"])
            ),
            "conflict_branches": dedup_branches,
            "delivery_audit_digest": target["audit"]["audit_content_digest"],
            "delivery": (
                target["audit"]["delivery_payload"] if emit_delivery else None
            ),
            "reasons": clean_reasons,
            "allow_historical_lock": allow_hist,
        }

    # Common-cause fail-closed blast-radius propagation across partitions
    cc_blocks = _compute_common_cause_blocks(
        [e for e in parsed_reg if e["experiment_id"] == exp_id],
        required_parts=required_parts,
        target_obs=single_obs,
        selected_info=prelim,
    )

    output_rows: list[Row] = []
    for pk in all_parts:
        info = dict(prelim[pk])
        allow_hist = bool(info.pop("allow_historical_lock", False))
        extra_cc = cc_blocks.get(pk, [])
        if extra_cc and not allow_hist:
            info["reasons"] = c5_audit.dedup_reasons(
                [*info["reasons"], *extra_cc]
            )
            info["common_cause_isolated"] = True
            info["isolated"] = True
            info["usable"] = False
            info["selected"] = False
            info["selected_revision"] = None
            info["new_conclusion_allowed"] = False
            info["delivery"] = None
        if allow_hist:
            info["new_conclusion_allowed"] = False
        output_rows.append(
            _seal_selection_row(
                {
                    "schema_version": SCHEMA_VERSION,
                    "revision_protocol_version": REVISION_PROTOCOL_VERSION,
                    **info,
                }
            )
        )
    return tuple(output_rows)


def _build_unusable_prelim(
    exp_id: str,
    plan_digest: str,
    exec_repo: str,
    batch_id: str,
    *,
    obs_id: str | None = None,
    req_rev: int | None = None,
    dup_count: int = 0,
    conflict_branches: list[dict[str, Any]] | None = None,
    reasons: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "experiment_id": exp_id,
        "plan_digest": plan_digest,
        "executor_repo": exec_repo,
        "batch_id": batch_id,
        "observation_id": obs_id,
        "requested_revision": req_rev,
        "selected_revision": None,
        "manifest_sha256": None,
        "manifest_raw_sha256": None,
        "prior_manifest_sha256": None,
        "cutoff_ts": None,
        "exported_ts": None,
        "chain_digests": [],
        "usable": False,
        "selected": False,
        "auto_selected": False,
        "explicitly_selected": req_rev is not None,
        "isolated": True,
        "common_cause_isolated": False,
        "known_defective": False,
        "new_conclusion_allowed": False,
        "idempotent_duplicates": dup_count,
        "changed_cell_ids": [],
        "visible_changed_cell_ids": [],
        "unique_runs": [],
        "conflict_branches": list(conflict_branches or []),
        "delivery_audit_digest": None,
        "delivery": None,
        "reasons": c5_audit.dedup_reasons(reasons),
        "allow_historical_lock": False,
    }


# ---------------------------------------------------------------------------
# Public API 2: affected_comparisons(plan, changes) -> Rows
# ---------------------------------------------------------------------------


def _req_change_rev(value: Any, path: str, *, allow_none: bool) -> int | None:
    if value is None and allow_none:
        return None
    if isinstance(value, str) and value.lower() in _IMPLICIT_LATEST_TOKENS:
        raise RevisionError("implicit_latest_forbidden", path) from None
    return _req_int(value, path, minimum=1)


def _parse_changes_input(
    changes: Rows,
    *,
    plan_exp_id: str,
    plan_digest: str,
    cells_by_id: Mapping[str, Row],
    planned_batches: frozenset[str],
) -> tuple[
    set[str],
    set[str],
    dict[str, set[str]],
    set[tuple[str, str]],
    set[tuple[str, str]],
]:
    """Parse select_revisions output or explicit change rows cleanly."""
    seq = _req_seq(changes, "changes")
    changed_cells: set[str] = set()
    visible_cells: set[str] = set()
    cell_runs: dict[str, set[str]] = {}
    cc_isolated_parts: set[tuple[str, str]] = set()
    isolated_parts: set[tuple[str, str]] = set()

    for idx, item in enumerate(seq):
        cpath = f"changes[{idx}]"
        plain = _thaw_clean(item, cpath)
        _reject_private_keys(plain, cpath)
        if not isinstance(plain, Mapping):
            raise RevisionError("invalid_format", cpath) from None

        if "selection_digest" in plain:
            # Accept direct select_revisions output rows
            _req_closed(
                plain,
                c5_inventory.SELECTED_REVISION_KEYS,
                cpath,
            )
            if (
                _req_int(
                    plain["schema_version"], f"{cpath}.schema_version"
                )
                != SCHEMA_VERSION
            ):
                raise RevisionError(
                    "invalid_format", f"{cpath}.schema_version"
                ) from None
            if plain["revision_protocol_version"] != REVISION_PROTOCOL_VERSION:
                raise RevisionError(
                    "invalid_format", f"{cpath}.revision_protocol_version"
                ) from None
            supplied = _req_sha256(
                plain["selection_digest"], f"{cpath}.selection_digest"
            )
            body = {
                k: v for k, v in plain.items() if k != "selection_digest"
            }
            if audit_common.canonical_json_digest(body) != supplied:
                raise RevisionError(
                    "selection_digest_mismatch", f"{cpath}.selection_digest"
                ) from None
            if (
                _req_id(plain["experiment_id"], f"{cpath}.experiment_id")
                != plan_exp_id
                or _req_sha256(plain["plan_digest"], f"{cpath}.plan_digest")
                != plan_digest
            ):
                raise RevisionError("plan_mismatch", cpath) from None
            ex = _req_enum(
                plain["executor_repo"],
                ALLOWED_EXECUTORS,
                f"{cpath}.executor_repo",
            )
            bid = _req_id(plain["batch_id"], f"{cpath}.batch_id")
            if bid not in planned_batches:
                raise RevisionError(
                    "unknown_batch_id", f"{cpath}.batch_id"
                ) from None
            if _req_bool(
                plain["common_cause_isolated"],
                f"{cpath}.common_cause_isolated",
            ):
                cc_isolated_parts.add((ex, bid))
                isolated_parts.add((ex, bid))
            if _req_bool(plain["isolated"], f"{cpath}.isolated"):
                isolated_parts.add((ex, bid))
            cids = _req_id_list(
                plain["changed_cell_ids"], f"{cpath}.changed_cell_ids"
            )
            vcids = _req_id_list(
                plain["visible_changed_cell_ids"],
                f"{cpath}.visible_changed_cell_ids",
            )
            for cid in cids:
                if cid not in cells_by_id:
                    raise RevisionError(
                        "unknown_cell_id", f"{cpath}.changed_cell_ids"
                    ) from None
                cell = cells_by_id[cid]
                if cell["executor_repo"] != ex or cell["batch_id"] != bid:
                    raise RevisionError(
                        "cell_partition_mismatch", f"{cpath}.changed_cell_ids"
                    ) from None
                changed_cells.add(cid)
            for cid in vcids:
                if cid not in cells_by_id:
                    raise RevisionError(
                        "unknown_cell_id", f"{cpath}.visible_changed_cell_ids"
                    ) from None
                visible_cells.add(cid)
            for ur in _req_seq(plain["unique_runs"], f"{cpath}.unique_runs"):
                um = _req_closed(
                    ur,
                    frozenset({"cell_id", "run_id"}),
                    f"{cpath}.unique_runs",
                )
                ucid = _req_id(um["cell_id"], f"{cpath}.unique_runs")
                urid = _req_id(um["run_id"], f"{cpath}.unique_runs")
                cell_runs.setdefault(ucid, set()).add(urid)
        elif "changed_cell_ids" in plain:
            _req_closed(
                plain,
                _CHANGE_BATCH_REQUIRED,
                cpath,
                optional=_CHANGE_BATCH_OPTIONAL,
            )
            ex = _req_enum(
                plain["executor_repo"],
                ALLOWED_EXECUTORS,
                f"{cpath}.executor_repo",
            )
            bid = _req_id(plain["batch_id"], f"{cpath}.batch_id")
            if bid not in planned_batches:
                raise RevisionError(
                    "unknown_batch_id", f"{cpath}.batch_id"
                ) from None
            if "batch_revision" in plain:
                _req_change_rev(
                    plain["batch_revision"],
                    f"{cpath}.batch_revision",
                    allow_none=False,
                )
            if "selected_revision" in plain:
                _req_change_rev(
                    plain["selected_revision"],
                    f"{cpath}.selected_revision",
                    allow_none=True,
                )
            cids = _req_id_list(
                plain["changed_cell_ids"], f"{cpath}.changed_cell_ids"
            )
            cid_set: set[str] = set()
            for cid in cids:
                if cid not in cells_by_id:
                    raise RevisionError(
                        "unknown_cell_id", f"{cpath}.changed_cell_ids"
                    ) from None
                cell = cells_by_id[cid]
                if cell["executor_repo"] != ex or cell["batch_id"] != bid:
                    raise RevisionError(
                        "cell_partition_mismatch", f"{cpath}.changed_cell_ids"
                    ) from None
                changed_cells.add(cid)
                cid_set.add(cid)
            if "visible_changed_cell_ids" in plain:
                vcids = _req_id_list(
                    plain["visible_changed_cell_ids"],
                    f"{cpath}.visible_changed_cell_ids",
                )
                for cid in vcids:
                    if cid not in cells_by_id:
                        raise RevisionError(
                            "unknown_cell_id",
                            f"{cpath}.visible_changed_cell_ids",
                        ) from None
                    if cid not in cid_set:
                        raise RevisionError(
                            "visible_change_scope_mismatch",
                            f"{cpath}.visible_changed_cell_ids",
                        ) from None
                    visible_cells.add(cid)
            elif "visible_material_changed" in plain:
                if _req_bool(
                    plain["visible_material_changed"],
                    f"{cpath}.visible_material_changed",
                ):
                    visible_cells.update(cids)
            else:
                # Fail-closed when visibility is unspecified
                visible_cells.update(cids)
            if _req_bool(
                plain.get("common_cause_isolated", False),
                f"{cpath}.common_cause_isolated",
            ):
                cc_isolated_parts.add((ex, bid))
                isolated_parts.add((ex, bid))
            if "run_ids" in plain:
                rmap = plain["run_ids"]
                if not isinstance(rmap, Mapping):
                    raise RevisionError(
                        "invalid_format", f"{cpath}.run_ids"
                    ) from None
                for rk, rv in rmap.items():
                    rcid = _req_id(rk, f"{cpath}.run_ids")
                    if rcid not in cells_by_id:
                        raise RevisionError(
                            "unknown_cell_id", f"{cpath}.run_ids"
                        ) from None
                    if isinstance(rv, str):
                        cell_runs.setdefault(rcid, set()).add(
                            _req_id(rv, f"{cpath}.run_ids")
                        )
                    else:
                        for item_r in _req_seq(rv, f"{cpath}.run_ids"):
                            cell_runs.setdefault(rcid, set()).add(
                                _req_id(item_r, f"{cpath}.run_ids")
                            )
            if "unique_runs" in plain:
                for ur in _req_seq(
                    plain["unique_runs"], f"{cpath}.unique_runs"
                ):
                    um = _req_closed(
                        ur,
                        frozenset({"cell_id", "run_id"}),
                        f"{cpath}.unique_runs",
                    )
                    ucid = _req_id(um["cell_id"], f"{cpath}.unique_runs")
                    urid = _req_id(um["run_id"], f"{cpath}.unique_runs")
                    cell_runs.setdefault(ucid, set()).add(urid)
        else:
            _req_closed(
                plain,
                _CHANGE_CELL_REQUIRED,
                cpath,
                optional=_CHANGE_CELL_OPTIONAL,
            )
            cid = _req_id(plain["cell_id"], f"{cpath}.cell_id")
            if cid not in cells_by_id:
                raise RevisionError(
                    "unknown_cell_id", f"{cpath}.cell_id"
                ) from None
            cell = cells_by_id[cid]
            if plain.get("batch_id") is not None:
                cbid = _req_id(plain["batch_id"], f"{cpath}.batch_id")
                if cbid != cell["batch_id"]:
                    raise RevisionError(
                        "cell_partition_mismatch", f"{cpath}.batch_id"
                    ) from None
            if plain.get("executor_repo") is not None:
                cex = _req_enum(
                    plain["executor_repo"],
                    ALLOWED_EXECUTORS,
                    f"{cpath}.executor_repo",
                )
                if cex != cell["executor_repo"]:
                    raise RevisionError(
                        "cell_partition_mismatch", f"{cpath}.executor_repo"
                    ) from None
            changed_cells.add(cid)
            if _req_bool(
                plain.get("visible_material_changed", True),
                f"{cpath}.visible_material_changed",
            ):
                visible_cells.add(cid)
            if plain.get("run_id") is not None:
                cell_runs.setdefault(cid, set()).add(
                    _req_id(plain["run_id"], f"{cpath}.run_id")
                )

    return (
        changed_cells,
        visible_cells,
        cell_runs,
        cc_isolated_parts,
        isolated_parts,
    )


def affected_comparisons(plan: Row, changes: Rows) -> Rows:
    """Compute comparisons, cross-batch partners, and F5 rejudge objects."""
    try:
        frozen_plan = c5_plan.freeze_plan(plan)
    except c5_plan.PlanContractError as exc:
        raise RevisionError(exc.code, exc.path) from None

    exp_id = str(frozen_plan["experiment_id"])
    plan_digest = str(frozen_plan["plan_digest"])
    planned_batches = frozenset(str(b) for b in frozen_plan["batches"])
    cells_by_id = {str(c["cell_id"]): c for c in frozen_plan["cells"]}
    eval_form = str(frozen_plan["evaluation_protocol"]["evaluation_form"])

    changed_cells, visible_cells, cell_runs, cc_isolated, iso_parts = (
        _parse_changes_input(
            changes,
            plan_exp_id=exp_id,
            plan_digest=plan_digest,
            cells_by_id=cells_by_id,
            planned_batches=planned_batches,
        )
    )

    impacted_rows: list[Row] = []
    for comp in frozen_plan["comparisons"]:
        cid_comp = str(comp["comparison_id"])
        affected_pairs: list[dict[str, Any]] = []
        comp_changed_cells: set[str] = set()
        comp_vis_cells: set[str] = set()
        dep_batches: set[str] = set()
        dep_parts: set[str] = set()
        rejudge_objs: list[dict[str, Any]] = []
        seen_rejudge: set[tuple[Any, ...]] = set()
        comp_reasons: list[dict[str, Any]] = []
        comp_blocked = False
        any_cross_batch = False

        for pair in comp["planned_cell_pairs"]:
            lid = str(pair["left_cell_id"])
            rid = str(pair["right_cell_id"])
            lc = cells_by_id[lid]
            rc = cells_by_id[rid]
            l_pk = (str(lc["executor_repo"]), str(lc["batch_id"]))
            r_pk = (str(rc["executor_repo"]), str(rc["batch_id"]))
            l_chg = lid in changed_cells
            r_chg = rid in changed_cells
            l_cc = l_pk in cc_isolated
            r_cc = r_pk in cc_isolated
            l_iso = l_pk in iso_parts
            r_iso = r_pk in iso_parts
            if not (l_chg or r_chg or l_iso or r_iso):
                continue

            cross_batch = str(lc["batch_id"]) != str(rc["batch_id"])
            cross_exec = str(lc["executor_repo"]) != str(rc["executor_repo"])
            if cross_batch:
                any_cross_batch = True
            dep_batches.update({str(lc["batch_id"]), str(rc["batch_id"])})
            dep_parts.update({_part_key(*l_pk), _part_key(*r_pk)})

            sides: list[str] = []
            p_changed: list[str] = []
            p_partners: list[str] = []
            p_partner_batches: set[str] = set()
            if l_chg:
                sides.append("left")
                p_changed.append(lid)
                comp_changed_cells.add(lid)
                if not r_chg:
                    p_partners.append(rid)
                    p_partner_batches.add(str(rc["batch_id"]))
            if r_chg:
                sides.append("right")
                p_changed.append(rid)
                comp_changed_cells.add(rid)
                if not l_chg:
                    p_partners.append(lid)
                    p_partner_batches.add(str(lc["batch_id"]))

            p_vis = [c for c in p_changed if c in visible_cells]
            comp_vis_cells.update(p_vis)
            pair_rejudge = bool(p_vis)
            pair_blocked = l_iso or r_iso
            if pair_blocked:
                comp_blocked = True
                block_code = (
                    "common_cause_isolated"
                    if (l_cc or r_cc)
                    else "partition_isolated"
                )
                comp_reasons.append(
                    c5_audit.make_reason(
                        block_code,
                        f"comparisons[{cid_comp}]",
                        "comparison",
                        cid_comp,
                    )
                )
            for c_id in p_changed:
                comp_reasons.append(
                    c5_audit.make_reason(
                        "revision_cell_changed",
                        f"comparisons[{cid_comp}]",
                        "cell",
                        c_id,
                    )
                )
            if cross_batch:
                comp_reasons.append(
                    c5_audit.make_reason(
                        "cross_batch_partner_impacted",
                        f"comparisons[{cid_comp}]",
                        "comparison",
                        cid_comp,
                    )
                )
            if pair_rejudge:
                comp_reasons.append(
                    c5_audit.make_reason(
                        "visible_material_changed",
                        f"comparisons[{cid_comp}]",
                        "comparison",
                        cid_comp,
                    )
                )
                if eval_form == "single_answer":
                    for vc in sorted(p_vis):
                        rids = sorted(cell_runs.get(vc, set()))
                        if rids:
                            for rid_v in rids:
                                key: tuple[Any, ...] = ("cell", vc, rid_v)
                                if key not in seen_rejudge:
                                    seen_rejudge.add(key)
                                    rejudge_objs.append(
                                        {
                                            "object_kind": "cell",
                                            "cell_id": vc,
                                            "run_id": rid_v,
                                        }
                                    )
                        else:
                            key = ("cell", vc, None)
                            if key not in seen_rejudge:
                                seen_rejudge.add(key)
                                rejudge_objs.append(
                                    {
                                        "object_kind": "cell",
                                        "cell_id": vc,
                                    }
                                )
                else:
                    key = ("pair", cid_comp, lid, rid)
                    if key not in seen_rejudge:
                        seen_rejudge.add(key)
                        rejudge_objs.append(
                            {
                                "object_kind": "pair",
                                "comparison_id": cid_comp,
                                "left_cell_id": lid,
                                "right_cell_id": rid,
                            }
                        )
            elif p_changed:
                comp_reasons.append(
                    c5_audit.make_reason(
                        "non_visible_evidence_changed",
                        f"comparisons[{cid_comp}]",
                        "comparison",
                        cid_comp,
                    )
                )

            affected_pairs.append(
                {
                    "left_cell_id": lid,
                    "right_cell_id": rid,
                    "left_executor": str(lc["executor_repo"]),
                    "left_batch_id": str(lc["batch_id"]),
                    "right_executor": str(rc["executor_repo"]),
                    "right_batch_id": str(rc["batch_id"]),
                    "cross_batch": cross_batch,
                    "cross_executor": cross_exec,
                    "changed_sides": sides,
                    "changed_cell_ids": sorted(p_changed),
                    "partner_cell_ids": sorted(p_partners),
                    "partner_batches": sorted(p_partner_batches),
                    "recompute_eligibility": True,
                    "rejudge_required": pair_rejudge,
                    "blocked": pair_blocked,
                }
            )

        if not affected_pairs:
            continue

        unique_changed_runs = [
            {"cell_id": c_id, "run_id": r_id}
            for c_id in sorted(comp_changed_cells)
            for r_id in sorted(cell_runs.get(c_id, set()))
        ]
        impacted_rows.append(
            c5_audit.freeze_value(
                {
                    "comparison_id": cid_comp,
                    "arm_a_id": str(comp["arm_a_id"]),
                    "arm_b_id": str(comp["arm_b_id"]),
                    "comparison_unit": str(comp["comparison_unit"]),
                    "target_factor": str(comp["target_factor"]),
                    "evaluation_form": eval_form,
                    "cross_batch": any_cross_batch,
                    "changed_cell_ids": sorted(comp_changed_cells),
                    "visible_changed_cell_ids": sorted(comp_vis_cells),
                    "dependent_batches": sorted(dep_batches),
                    "dependent_partitions": sorted(dep_parts),
                    "recompute_eligibility": True,
                    "recompute_statistics": True,
                    "rejudge_required": bool(rejudge_objs),
                    "rejudge_objects": rejudge_objs,
                    "unique_changed_runs": unique_changed_runs,
                    "blocked": comp_blocked,
                    "affected_pairs": affected_pairs,
                    "reasons": c5_audit.dedup_reasons(comp_reasons),
                }
            )
        )
    return tuple(impacted_rows)


# ---------------------------------------------------------------------------
# Public API 3: AnalysisLock building, integrity verification, & reproduction
# ---------------------------------------------------------------------------


def _lock_digest_body(plain: Mapping[str, Any]) -> dict[str, Any]:
    return {
        k: v for k, v in plain.items() if k not in _LOCK_DIGEST_EXCLUDED
    }


_LOCK_PART_KEYS: frozenset[str] = frozenset(
    {
        "executor_repo",
        "batch_id",
        "observation_id",
        "batch_revision",
        "manifest_sha256",
        "manifest_raw_sha256",
        "prior_manifest_sha256",
        "cutoff_ts",
        "exported_ts",
        "audit_digest",
        "changed_cell_ids",
        "visible_changed_cell_ids",
    }
)
_LOCK_DEPS_KEYS: frozenset[str] = frozenset(
    {
        "experiment_id",
        "plan_version",
        "plan_digest",
        "observation_id",
        "contract_manifest_sha256",
        "source_commits",
        "required_batches",
        "required_partitions",
        "partition_revisions",
        "comparison_dependencies",
    }
)


def _validate_lock_structure(plain: Mapping[str, Any], path: str) -> None:
    _reject_private_keys(plain, path)
    if (
        _req_int(plain["schema_version"], _join(path, "schema_version"))
        != SCHEMA_VERSION
    ):
        raise RevisionError(
            "invalid_format", _join(path, "schema_version")
        ) from None
    if plain["lock_protocol_version"] != LOCK_PROTOCOL_VERSION:
        raise RevisionError(
            "invalid_format", _join(path, "lock_protocol_version")
        ) from None
    _req_id(plain["lock_id"], _join(path, "lock_id"))
    _req_id(plain["report_version"], _join(path, "report_version"))
    _req_id(plain["experiment_id"], _join(path, "experiment_id"))
    _req_id(plain["plan_version"], _join(path, "plan_version"))
    _req_sha256(plain["plan_digest"], _join(path, "plan_digest"))
    _opt_id(plain["observation_id"], _join(path, "observation_id"))
    _opt_sha256(plain["prior_lock_digest"], _join(path, "prior_lock_digest"))
    _req_bool(plain["usable"], _join(path, "usable"))
    if _req_bool(plain["auto_selected"], _join(path, "auto_selected")):
        raise RevisionError(
            "auto_selection_forbidden", _join(path, "auto_selected")
        ) from None
    _req_bool(plain["reproducible"], _join(path, "reproducible"))
    _req_int(plain["locked_batches"], _join(path, "locked_batches"), minimum=0)
    lp_cnt = _req_int(
        plain["locked_partition_count"],
        _join(path, "locked_partition_count"),
        minimum=0,
    )
    ur_cnt = _req_int(
        plain["unique_run_count"],
        _join(path, "unique_run_count"),
        minimum=0,
    )
    _opt_sha256(
        plain["inventory_audit_digest"], _join(path, "inventory_audit_digest")
    )

    lparts = _req_seq(
        plain["locked_partitions"], _join(path, "locked_partitions")
    )
    if len(lparts) != lp_cnt:
        raise RevisionError(
            "invalid_format", _join(path, "locked_partition_count")
        ) from None
    for idx, part in enumerate(lparts):
        ppath = f"{_join(path, 'locked_partitions')}[{idx}]"
        pm = _req_closed(part, _LOCK_PART_KEYS, ppath)
        _req_enum(
            pm["executor_repo"], ALLOWED_EXECUTORS, f"{ppath}.executor_repo"
        )
        _req_id(pm["batch_id"], f"{ppath}.batch_id")
        _req_id(pm["observation_id"], f"{ppath}.observation_id")
        _req_int(pm["batch_revision"], f"{ppath}.batch_revision", minimum=1)
        msha = _req_sha256(pm["manifest_sha256"], f"{ppath}.manifest_sha256")
        rsha = _req_sha256(
            pm["manifest_raw_sha256"], f"{ppath}.manifest_raw_sha256"
        )
        if msha != rsha:
            raise RevisionError(
                "manifest_digest_mismatch", f"{ppath}.manifest_raw_sha256"
            ) from None
        _opt_sha256(
            pm["prior_manifest_sha256"], f"{ppath}.prior_manifest_sha256"
        )
        _req_ts(pm["cutoff_ts"], f"{ppath}.cutoff_ts")
        _req_ts(pm["exported_ts"], f"{ppath}.exported_ts")
        _req_sha256(pm["audit_digest"], f"{ppath}.audit_digest")
        _req_id_list(pm["changed_cell_ids"], f"{ppath}.changed_cell_ids")
        _req_id_list(
            pm["visible_changed_cell_ids"],
            f"{ppath}.visible_changed_cell_ids",
        )

    dpath = _join(path, "dependencies")
    deps = _req_closed(plain["dependencies"], _LOCK_DEPS_KEYS, dpath)
    _req_id(deps["experiment_id"], f"{dpath}.experiment_id")
    _req_id(deps["plan_version"], f"{dpath}.plan_version")
    _req_sha256(deps["plan_digest"], f"{dpath}.plan_digest")
    _opt_id(deps["observation_id"], f"{dpath}.observation_id")
    _opt_sha256(
        deps["contract_manifest_sha256"], f"{dpath}.contract_manifest_sha256"
    )
    _parse_source_commits(deps["source_commits"])
    _req_id_list(deps["required_batches"], f"{dpath}.required_batches")
    _req_id_list(deps["required_partitions"], f"{dpath}.required_partitions")
    if not isinstance(deps["partition_revisions"], Mapping) or any(
        not isinstance(v, Mapping)
        for v in deps["partition_revisions"].values()
    ):
        raise RevisionError(
            "invalid_format", f"{dpath}.partition_revisions"
        ) from None
    if not isinstance(deps["comparison_dependencies"], Mapping) or any(
        not isinstance(v, Mapping)
        for v in deps["comparison_dependencies"].values()
    ):
        raise RevisionError(
            "invalid_format", f"{dpath}.comparison_dependencies"
        ) from None

    _req_id_list(plain["impacted"], _join(path, "impacted"))
    for idx, cmp_item in enumerate(
        _req_seq(
            plain["impacted_comparisons"], _join(path, "impacted_comparisons")
        )
    ):
        if not isinstance(cmp_item, Mapping):
            raise RevisionError(
                "invalid_format",
                f"{_join(path, 'impacted_comparisons')}[{idx}]",
            ) from None
    uruns = _req_seq(plain["unique_runs"], _join(path, "unique_runs"))
    if len(uruns) != ur_cnt:
        raise RevisionError(
            "invalid_format", _join(path, "unique_run_count")
        ) from None
    for idx, ur in enumerate(uruns):
        upath = f"{_join(path, 'unique_runs')}[{idx}]"
        um = _req_closed(ur, frozenset({"cell_id", "run_id"}), upath)
        _req_id(um["cell_id"], f"{upath}.cell_id")
        _req_id(um["run_id"], f"{upath}.run_id")
    _req_id_list(
        plain["isolated_partitions"], _join(path, "isolated_partitions")
    )
    _parse_reasons_list(plain["reasons"], _join(path, "reasons"))


def verify_analysis_lock_integrity(
    lock: AnalysisLock | Row, path: str = "$"
) -> str:
    """Recompute and verify canonical ``lock_digest`` of an AnalysisLock."""
    if isinstance(lock, AnalysisLock):
        plain = lock.to_dict()
    elif isinstance(lock, Mapping):
        plain = _thaw_clean(lock, path)
        _req_closed(plain, _LOCK_KEYS, path)
    else:
        raise RevisionError("invalid_format", path) from None
    _validate_lock_structure(plain, path)
    supplied = _req_sha256(plain["lock_digest"], _join(path, "lock_digest"))
    computed = audit_common.canonical_json_digest(_lock_digest_body(plain))
    if computed != supplied:
        raise RevisionError(
            "lock_digest_mismatch", _join(path, "lock_digest")
        ) from None
    return computed


def _parse_source_commits(
    source_commits: Mapping[str, str] | None,
) -> dict[str, str] | None:
    if source_commits is None:
        return None
    if not isinstance(source_commits, Mapping):
        raise RevisionError("invalid_format", "source_commits") from None
    _req_closed(source_commits, _COMMIT_SHA_KEYS, "source_commits")
    return {
        k: _req_commit_sha(source_commits[k], f"source_commits.{k}")
        for k in sorted(_COMMIT_SHA_KEYS)
    }


def _compute_lock_diff_changes(
    prior_plain: Mapping[str, Any],
    selected_rows: Rows,
    registry: Rows,
    cells_by_part: Mapping[tuple[str, str], frozenset[str]],
) -> list[dict[str, Any]]:
    """Build exact incremental diff changes from prior_lock to new rows."""
    prior_by_part: dict[tuple[str, str], Mapping[str, Any]] = {}
    for p in prior_plain["locked_partitions"]:
        prior_by_part[(str(p["executor_repo"]), str(p["batch_id"]))] = p

    reg_by_sha: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for idx, item in enumerate(registry):
        parsed = _parse_registry_entry(item, f"registry[{idx}]")
        key = (
            parsed["executor_repo"],
            parsed["batch_id"],
            parsed["observation_id"],
            parsed["manifest_sha256"],
        )
        reg_by_sha.setdefault(key, parsed)

    changes: list[dict[str, Any]] = []
    for row in selected_rows:
        pk = (str(row["executor_repo"]), str(row["batch_id"]))
        prev = prior_by_part.get(pk)
        if row["common_cause_isolated"]:
            changes.append(
                {
                    "executor_repo": pk[0],
                    "batch_id": pk[1],
                    "changed_cell_ids": list(row["changed_cell_ids"]),
                    "visible_changed_cell_ids": list(
                        row["visible_changed_cell_ids"]
                    ),
                    "common_cause_isolated": True,
                    "unique_runs": _thaw_clean(
                        row["unique_runs"], "unique_runs"
                    ),
                }
            )
            continue
        if prev is None or (
            prev["manifest_sha256"] != row["manifest_sha256"]
            or prev["batch_revision"] != row["selected_revision"]
        ):
            chg_cids = list(row["changed_cell_ids"])
            vis_cids = list(row["visible_changed_cell_ids"])
            chain = tuple(row["chain_digests"])
            obs_id = row["observation_id"]
            if (
                prev is not None
                and obs_id is not None
                and prev["manifest_sha256"] in chain
            ):
                p_idx = chain.index(prev["manifest_sha256"])
                step_chg: set[str] = set()
                step_vis: set[str] = set()
                exp_cset = cells_by_part.get(pk, frozenset())
                next_start = p_idx + 1
                for s_prev, s_next in zip(chain[p_idx:], chain[next_start:]):
                    n_prev = reg_by_sha.get(
                        (pk[0], pk[1], str(obs_id), s_prev)
                    )
                    n_next = reg_by_sha.get(
                        (pk[0], pk[1], str(obs_id), s_next)
                    )
                    if n_prev is not None and n_next is not None:
                        step_chg.update(n_next["changed_cell_ids"])
                        _, s_vis = _verify_step_transition(
                            n_prev, n_next, expected_cells=exp_cset
                        )
                        step_vis.update(s_vis)
                if step_chg:
                    chg_cids = sorted(step_chg)
                    vis_cids = sorted(step_vis)
            if chg_cids:
                changes.append(
                    {
                        "executor_repo": pk[0],
                        "batch_id": pk[1],
                        "changed_cell_ids": chg_cids,
                        "visible_changed_cell_ids": vis_cids,
                        "unique_runs": _thaw_clean(
                            row["unique_runs"], "unique_runs"
                        ),
                    }
                )
    return changes


def build_analysis_lock(
    plan: Row,
    registry: Rows,
    selection: Rows,
    *,
    prior_lock: AnalysisLock | Row | None = None,
    scores: Rows = (),
    global_integrity: Row | None = None,
    report_version: str = "report-v1",
    lock_id: str = "lock-01",
    source_commits: Mapping[str, str] | None = None,
    contract_manifest_sha256: str | None = None,
) -> AnalysisLock:
    """Select revisions, reconcile inventory, and build an immutable lock."""
    return _build_analysis_lock_impl(
        plan,
        registry,
        selection,
        prior_lock=prior_lock,
        scores=scores,
        global_integrity=global_integrity,
        report_version=report_version,
        lock_id=lock_id,
        source_commits=source_commits,
        contract_manifest_sha256=contract_manifest_sha256,
        historical_mode=False,
    )


def _build_analysis_lock_impl(
    plan: Row,
    registry: Rows,
    selection: Rows,
    *,
    prior_lock: AnalysisLock | Row | None = None,
    scores: Rows = (),
    global_integrity: Row | None = None,
    report_version: str = "report-v1",
    lock_id: str = "lock-01",
    source_commits: Mapping[str, str] | None = None,
    contract_manifest_sha256: str | None = None,
    historical_mode: bool = False,
) -> AnalysisLock:
    """Internal implementation shared by build and historical reproduction."""
    try:
        frozen_plan = c5_plan.freeze_plan(plan)
    except c5_plan.PlanContractError as exc:
        raise RevisionError(exc.code, exc.path) from None

    clean_lock_id = _req_id(lock_id, "lock_id")
    clean_rep_ver = _req_id(report_version, "report_version")
    clean_commits = _parse_source_commits(source_commits)
    clean_contract_sha = _opt_sha256(
        contract_manifest_sha256, "contract_manifest_sha256"
    )

    exp_id = str(frozen_plan["experiment_id"])
    plan_ver = str(frozen_plan["plan_version"])
    plan_digest = str(frozen_plan["plan_digest"])

    prior_lock_digest: str | None = None
    prior_plain: Mapping[str, Any] | None = None
    if prior_lock is not None:
        prior_lock_digest = verify_analysis_lock_integrity(
            prior_lock, "prior_lock"
        )
        prior_plain = (
            prior_lock.to_dict()
            if isinstance(prior_lock, AnalysisLock)
            else _thaw_clean(prior_lock, "prior_lock")
        )
        if (
            prior_plain["experiment_id"] != exp_id
            or prior_plain["plan_digest"] != plan_digest
        ):
            raise RevisionError("plan_mismatch", "prior_lock") from None

    selected_rows = _select_revisions_internal(
        frozen_plan, registry, selection, historical_mode=historical_mode
    )
    try:
        inv_audit = c5_inventory.reconcile_selected(
            frozen_plan,
            selected_rows,
            scores=scores,
            global_integrity=global_integrity,
            allow_historical_lock=historical_mode,
        )
    except c5_inventory.InventoryError as exc:
        raise RevisionError(exc.code, exc.path) from None

    if prior_plain is not None:
        part_cells: dict[tuple[str, str], set[str]] = {}
        for cell in frozen_plan["cells"]:
            part_cells.setdefault(
                (str(cell["executor_repo"]), str(cell["batch_id"])), set()
            ).add(str(cell["cell_id"]))
        diff_changes = _compute_lock_diff_changes(
            prior_plain,
            selected_rows,
            registry,
            {k: frozenset(v) for k, v in part_cells.items()},
        )
        impacted_rows = affected_comparisons(
            frozen_plan, tuple(diff_changes)
        )
    else:
        impacted_rows = affected_comparisons(frozen_plan, selected_rows)

    # Required batches and partitions from plan
    req_parts_by_batch: dict[str, set[str]] = {}
    for cell in frozen_plan["cells"]:
        req_parts_by_batch.setdefault(str(cell["batch_id"]), set()).add(
            str(cell["executor_repo"])
        )
    required_parts = {
        (ex, bid)
        for bid, execs in req_parts_by_batch.items()
        for ex in execs
    }

    inv_blocked_set = frozenset(inv_audit.blocked_batches)
    inv_batches_map = inv_audit.batches

    locked_parts_list: list[dict[str, Any]] = []
    locked_part_keys: set[tuple[str, str]] = set()
    isolated_parts: list[str] = []
    unique_runs_set: set[tuple[str, str]] = set()
    all_reasons: list[dict[str, Any]] = list(
        _thaw_clean(inv_audit.reasons, "inventory_reasons")
    )
    obs_set: set[str] = set()

    for row in selected_rows:
        pk = (str(row["executor_repo"]), str(row["batch_id"]))
        pk_lbl = _part_key(*pk)
        all_reasons.extend(_thaw_clean(row["reasons"], "reasons"))
        if row["observation_id"] is not None:
            obs_set.add(str(row["observation_id"]))
        inv_part_bad = (
            inv_audit.global_blocked
            or pk_lbl in inv_blocked_set
            or (
                pk_lbl in inv_batches_map
                and bool(inv_batches_map[pk_lbl]["isolated"])
            )
        )
        can_lock = (
            row["usable"] is True
            and row["selected"] is True
            and row["isolated"] is False
            and row["common_cause_isolated"] is False
            and (row["new_conclusion_allowed"] is True or historical_mode)
            and not inv_part_bad
        )
        if can_lock and pk in required_parts:
            locked_part_keys.add(pk)
            for ur in row["unique_runs"]:
                unique_runs_set.add((str(ur["cell_id"]), str(ur["run_id"])))
            locked_parts_list.append(
                {
                    "executor_repo": pk[0],
                    "batch_id": pk[1],
                    "observation_id": str(row["observation_id"]),
                    "batch_revision": int(row["selected_revision"]),
                    "manifest_sha256": str(row["manifest_sha256"]),
                    "manifest_raw_sha256": str(row["manifest_raw_sha256"]),
                    "prior_manifest_sha256": row["prior_manifest_sha256"],
                    "cutoff_ts": str(row["cutoff_ts"]),
                    "exported_ts": str(row["exported_ts"]),
                    "audit_digest": str(row["delivery_audit_digest"]),
                    "changed_cell_ids": list(row["changed_cell_ids"]),
                    "visible_changed_cell_ids": list(
                        row["visible_changed_cell_ids"]
                    ),
                }
            )
        elif pk in required_parts:
            isolated_parts.append(pk_lbl)

    locked_batch_ids = [
        bid
        for bid, execs in sorted(req_parts_by_batch.items())
        if all((ex, bid) in locked_part_keys for ex in execs)
    ]
    resolved_obs = next(iter(obs_set)) if len(obs_set) == 1 else None
    all_usable = (
        len(locked_part_keys) == len(required_parts)
        and len(locked_batch_ids) == len(req_parts_by_batch)
        and not isolated_parts
        and resolved_obs is not None
        and not inv_audit.global_blocked
        and not inv_audit.isolated
        and not inv_audit.blocked_batches
        and not inv_audit.unexpected_batches
    )

    # Pre-list all dependencies (plan, observation, commits, partitions, cmps)
    cells_by_id = {str(c["cell_id"]): c for c in frozen_plan["cells"]}
    comp_deps: dict[str, dict[str, Any]] = {}
    for comp in frozen_plan["comparisons"]:
        cid_comp = str(comp["comparison_id"])
        dbatches: set[str] = set()
        dparts: set[str] = set()
        cb = False
        ce = False
        for pair in comp["planned_cell_pairs"]:
            lc = cells_by_id[str(pair["left_cell_id"])]
            rc = cells_by_id[str(pair["right_cell_id"])]
            dbatches.update({str(lc["batch_id"]), str(rc["batch_id"])})
            dparts.update(
                {
                    _part_key(str(lc["executor_repo"]), str(lc["batch_id"])),
                    _part_key(str(rc["executor_repo"]), str(rc["batch_id"])),
                }
            )
            if lc["batch_id"] != rc["batch_id"]:
                cb = True
            if lc["executor_repo"] != rc["executor_repo"]:
                ce = True
        comp_deps[cid_comp] = {
            "dependent_batches": sorted(dbatches),
            "dependent_partitions": sorted(dparts),
            "cross_batch": cb,
            "cross_executor": ce,
        }

    dependencies = {
        "experiment_id": exp_id,
        "plan_version": plan_ver,
        "plan_digest": plan_digest,
        "observation_id": resolved_obs,
        "contract_manifest_sha256": clean_contract_sha,
        "source_commits": clean_commits,
        "required_batches": sorted(req_parts_by_batch.keys()),
        "required_partitions": sorted(
            _part_key(ex, bid) for ex, bid in required_parts
        ),
        "partition_revisions": {
            _part_key(p["executor_repo"], p["batch_id"]): {
                "observation_id": p["observation_id"],
                "batch_revision": p["batch_revision"],
                "manifest_sha256": p["manifest_sha256"],
                "prior_manifest_sha256": p["prior_manifest_sha256"],
                "cutoff_ts": p["cutoff_ts"],
                "audit_digest": p["audit_digest"],
            }
            for p in locked_parts_list
        },
        "comparison_dependencies": comp_deps,
    }

    impacted_set = frozenset(
        str(c["comparison_id"]) for c in impacted_rows
    )
    unique_runs_frozen = frozenset(unique_runs_set)
    dedup_reasons = c5_audit.dedup_reasons(all_reasons)
    inv_digest = inv_audit.audit_digest

    lock_body = {
        "schema_version": SCHEMA_VERSION,
        "lock_protocol_version": LOCK_PROTOCOL_VERSION,
        "lock_id": clean_lock_id,
        "report_version": clean_rep_ver,
        "experiment_id": exp_id,
        "plan_version": plan_ver,
        "plan_digest": plan_digest,
        "observation_id": resolved_obs,
        "prior_lock_digest": prior_lock_digest,
        "usable": all_usable,
        "auto_selected": False,
        "locked_batches": len(locked_batch_ids),
        "locked_partition_count": len(locked_parts_list),
        "locked_partitions": locked_parts_list,
        "dependencies": dependencies,
        "impacted": sorted(impacted_set),
        "impacted_comparisons": _thaw_clean(
            impacted_rows, "impacted_comparisons"
        ),
        "unique_runs": [
            {"cell_id": cid, "run_id": rid}
            for cid, rid in sorted(unique_runs_frozen)
        ],
        "unique_run_count": len(unique_runs_frozen),
        "inventory_audit_digest": inv_digest,
        "isolated_partitions": sorted(isolated_parts),
        "reasons": dedup_reasons,
    }
    lock_digest = audit_common.canonical_json_digest(lock_body)

    return AnalysisLock(
        schema_version=SCHEMA_VERSION,
        lock_protocol_version=LOCK_PROTOCOL_VERSION,
        lock_id=clean_lock_id,
        report_version=clean_rep_ver,
        experiment_id=exp_id,
        plan_version=plan_ver,
        plan_digest=plan_digest,
        observation_id=resolved_obs,
        prior_lock_digest=prior_lock_digest,
        usable=all_usable,
        auto_selected=False,
        reproducible=all_usable,
        locked_batches=len(locked_batch_ids),
        locked_partition_count=len(locked_parts_list),
        locked_partitions=tuple(
            c5_audit.freeze_value(p) for p in locked_parts_list
        ),
        dependencies=c5_audit.freeze_value(dependencies),
        impacted=impacted_set,
        impacted_comparisons=impacted_rows,
        unique_runs=unique_runs_frozen,
        unique_run_count=len(unique_runs_frozen),
        selected_rows=selected_rows,
        inventory_audit=inv_audit,
        inventory_audit_digest=inv_digest,
        isolated_partitions=tuple(sorted(isolated_parts)),
        reasons=tuple(c5_audit.freeze_value(r) for r in dedup_reasons),
        lock_digest=lock_digest,
    )


def reproduce_analysis_lock(
    plan: Row,
    lock: AnalysisLock | Row,
    registry: Rows,
    *,
    scores: Rows = (),
    global_integrity: Row | None = None,
) -> AnalysisLock:
    """Reproduce an immutable historical AnalysisLock from archived entries.

    Ignores newer revisions, forks, or late arrivals added later to the
    registry and verifies byte-for-byte identity of every pinned manifest,
    unique run set, inventory audit digest, and lock digest.
    """
    expected_lock_digest = verify_analysis_lock_integrity(lock, "lock")
    lock_plain = (
        lock.to_dict()
        if isinstance(lock, AnalysisLock)
        else _thaw_clean(lock, "lock")
    )
    try:
        frozen_plan = c5_plan.freeze_plan(plan)
    except c5_plan.PlanContractError as exc:
        raise RevisionError(exc.code, exc.path) from None

    exp_id = str(frozen_plan["experiment_id"])
    plan_digest = str(frozen_plan["plan_digest"])
    if (
        lock_plain["experiment_id"] != exp_id
        or lock_plain["plan_digest"] != plan_digest
    ):
        raise RevisionError("plan_mismatch", "lock") from None

    pinned_parts = lock_plain["locked_partitions"]
    # Filter registry strictly to exact pinned archived snapshots so later
    # forks or defect updates never mutate historical reproduction
    pinned_keys = {
        (
            str(p["executor_repo"]),
            str(p["batch_id"]),
            str(p["observation_id"]),
            int(p["batch_revision"]),
            str(p["manifest_sha256"]),
        )
        for p in pinned_parts
    }
    reg_seq = _req_seq(registry, "registry")
    parsed_reg = [
        _parse_registry_entry(item, f"registry[{idx}]")
        for idx, item in enumerate(reg_seq)
    ]

    # Collect matching entries plus their exact predecessor chains
    by_part_sha: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for e in parsed_reg:
        if e["experiment_id"] == exp_id:
            by_part_sha.setdefault(
                (
                    e["executor_repo"],
                    e["batch_id"],
                    e["observation_id"],
                    e["manifest_sha256"],
                ),
                [],
            ).append(e)

    repro_reasons: list[dict[str, Any]] = []
    filtered_reg: list[Row] = []
    seen_reg_idx: set[int] = set()
    reg_idx_by_seal: dict[str, int] = {}
    for idx, e in enumerate(parsed_reg):
        reg_idx_by_seal.setdefault(e["seal_digest"], idx)

    pinned_sel: list[dict[str, Any]] = []
    for p in pinned_parts:
        ex = str(p["executor_repo"])
        bid = str(p["batch_id"])
        obs = str(p["observation_id"])
        rev = int(p["batch_revision"])
        msha = str(p["manifest_sha256"])
        exp_aud_dig = str(p["audit_digest"])
        pk_lbl = _part_key(ex, bid)
        pinned_sel.append(
            {
                "executor_repo": ex,
                "batch_id": bid,
                "observation_id": obs,
                "batch_revision": rev,
                "manifest_raw_sha256": msha,
            }
        )

        # Trace pinned chain back to v1 in archived registry
        cur_sha: str | None = msha
        cur_rev = rev
        visited: set[str] = set()
        while cur_sha is not None and cur_sha not in visited:
            visited.add(cur_sha)
            matches = [
                e
                for e in by_part_sha.get((ex, bid, obs, cur_sha), [])
                if e["batch_revision"] == cur_rev
            ]
            if not matches:
                repro_reasons.append(
                    c5_audit.make_reason(
                        "pinned_revision_missing",
                        f"locked_partitions[{pk_lbl}]",
                        "batch",
                        pk_lbl,
                    )
                )
                break
            chosen = matches[0]
            if cur_sha == msha and (
                chosen["audit"]["audit_content_digest"] != exp_aud_dig
            ):
                repro_reasons.append(
                    c5_audit.make_reason(
                        "pinned_audit_digest_mismatch",
                        f"locked_partitions[{pk_lbl}]",
                        "batch",
                        pk_lbl,
                    )
                )
            r_idx = reg_idx_by_seal[chosen["seal_digest"]]
            if r_idx not in seen_reg_idx:
                seen_reg_idx.add(r_idx)
                filtered_reg.append(reg_seq[r_idx])
            cur_sha = chosen["prior_manifest_sha256"]
            cur_rev -= 1

    if repro_reasons or not pinned_keys:
        return _unreproducible_result(
            lock_plain, repro_reasons, expected_lock_digest
        )

    deps = lock_plain["dependencies"]
    rebuilt = _build_analysis_lock_impl(
        frozen_plan,
        tuple(filtered_reg),
        tuple(pinned_sel),
        scores=scores,
        global_integrity=global_integrity,
        report_version=str(lock_plain["report_version"]),
        lock_id=str(lock_plain["lock_id"]),
        source_commits=deps.get("source_commits"),
        contract_manifest_sha256=deps.get("contract_manifest_sha256"),
        historical_mode=True,
    )

    # Restore prior_lock_digest and impacted_comparisons from historical lock
    # when checking full digest reproducibility
    expected_runs = frozenset(
        (str(u["cell_id"]), str(u["run_id"]))
        for u in lock_plain["unique_runs"]
    )
    if rebuilt.unique_runs != expected_runs:
        repro_reasons.append(
            c5_audit.make_reason(
                "unique_runs_mismatch", "unique_runs", "experiment", exp_id
            )
        )
    if rebuilt.inventory_audit_digest != lock_plain["inventory_audit_digest"]:
        repro_reasons.append(
            c5_audit.make_reason(
                "inventory_digest_mismatch",
                "inventory_audit_digest",
                "experiment",
                exp_id,
            )
        )
    if not rebuilt.usable:
        repro_reasons.append(
            c5_audit.make_reason(
                "historical_lock_unusable", "usable", "experiment", exp_id
            )
        )

    repro_body = _lock_digest_body(rebuilt.to_dict())
    repro_body["prior_lock_digest"] = lock_plain["prior_lock_digest"]
    repro_body["impacted"] = list(lock_plain["impacted"])
    repro_body["impacted_comparisons"] = list(
        lock_plain["impacted_comparisons"]
    )
    recomputed_digest = audit_common.canonical_json_digest(repro_body)
    if recomputed_digest != expected_lock_digest:
        repro_reasons.append(
            c5_audit.make_reason(
                "lock_digest_mismatch", "lock_digest", "experiment", exp_id
            )
        )

    is_repro = len(repro_reasons) == 0
    if not is_repro:
        return _unreproducible_result(
            lock_plain, repro_reasons, expected_lock_digest
        )

    return AnalysisLock(
        schema_version=rebuilt.schema_version,
        lock_protocol_version=rebuilt.lock_protocol_version,
        lock_id=rebuilt.lock_id,
        report_version=rebuilt.report_version,
        experiment_id=rebuilt.experiment_id,
        plan_version=rebuilt.plan_version,
        plan_digest=rebuilt.plan_digest,
        observation_id=rebuilt.observation_id,
        prior_lock_digest=lock_plain["prior_lock_digest"],
        usable=rebuilt.usable,
        auto_selected=False,
        reproducible=True,
        locked_batches=rebuilt.locked_batches,
        locked_partition_count=rebuilt.locked_partition_count,
        locked_partitions=rebuilt.locked_partitions,
        dependencies=rebuilt.dependencies,
        impacted=frozenset(str(x) for x in lock_plain["impacted"]),
        impacted_comparisons=tuple(
            c5_audit.freeze_value(c)
            for c in lock_plain["impacted_comparisons"]
        ),
        unique_runs=rebuilt.unique_runs,
        unique_run_count=rebuilt.unique_run_count,
        selected_rows=rebuilt.selected_rows,
        inventory_audit=rebuilt.inventory_audit,
        inventory_audit_digest=rebuilt.inventory_audit_digest,
        isolated_partitions=rebuilt.isolated_partitions,
        reasons=rebuilt.reasons,
        lock_digest=expected_lock_digest,
    )


def _unreproducible_result(
    lock_plain: Mapping[str, Any],
    reasons: list[dict[str, Any]],
    lock_digest: str,
) -> AnalysisLock:
    dedup = c5_audit.dedup_reasons(reasons)
    return AnalysisLock(
        schema_version=SCHEMA_VERSION,
        lock_protocol_version=LOCK_PROTOCOL_VERSION,
        lock_id=str(lock_plain["lock_id"]),
        report_version=str(lock_plain["report_version"]),
        experiment_id=str(lock_plain["experiment_id"]),
        plan_version=str(lock_plain["plan_version"]),
        plan_digest=str(lock_plain["plan_digest"]),
        observation_id=lock_plain["observation_id"],
        prior_lock_digest=lock_plain["prior_lock_digest"],
        usable=False,
        auto_selected=False,
        reproducible=False,
        locked_batches=0,
        locked_partition_count=0,
        locked_partitions=(),
        dependencies=c5_audit.freeze_value(lock_plain["dependencies"]),
        impacted=frozenset(str(x) for x in lock_plain["impacted"]),
        impacted_comparisons=tuple(
            c5_audit.freeze_value(c)
            for c in lock_plain["impacted_comparisons"]
        ),
        unique_runs=frozenset(),
        unique_run_count=0,
        selected_rows=(),
        inventory_audit=None,
        inventory_audit_digest=None,
        isolated_partitions=tuple(
            sorted(
                _part_key(str(p["executor_repo"]), str(p["batch_id"]))
                for p in lock_plain["locked_partitions"]
            )
        ),
        reasons=tuple(c5_audit.freeze_value(r) for r in dedup),
        lock_digest=lock_digest,
    )
