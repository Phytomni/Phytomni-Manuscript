"""Independent C5 per-stream ledger reconciliation and observational admission.

Strictly stdlib-only (plus ``scripts.audit_common``, ``scripts.c5_digests``,
``scripts.c5_reader``, and ``scripts.c5_data``) so the module imports cleanly
under ``python -S`` without third-party or Bot dependencies. Implements P2a
Task 22 (G4): bidirectional stream/watermark/dispatch/budget reconciliation,
independent custodian attestation checks, four-tier evidence classification,
and unified dispositions and receipt keys for both Bot packs and Manuscript
private NL2SQL control deliveries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
from scripts import c5_data
from scripts import c5_digests
from scripts import c5_reader

Row = Mapping[str, Any]
Rows = tuple[Row, ...]

SCHEMA_VERSION = 1
AUDIT_PROTOCOL_VERSION = "c5-audit-v1"

TRUSTED_WITNESS_ORIGINS: frozenset[str] = frozenset(
    {
        "independent_egress_custodian",
        "egress_gateway",
        "independent_witness_custodian",
        "independent_custodian",
    }
)
TRUSTED_ATTESTATION_ORIGINS: frozenset[str] = frozenset(
    {
        "authorized_custodian",
        "independent_custodian",
        "independent_verifier",
        "raw_recomputation",
    }
)
EVIDENCE_DIMENSIONS: tuple[str, ...] = (
    "deployment",
    "seed",
    "rerank",
    "isolation",
    "recovery",
    "materials",
    "output_version",
)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$", re.ASCII)
_REASON_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$", re.ASCII)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$", re.ASCII)
_TS_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$",
    re.ASCII,
)
_SAFE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$", re.ASCII)

_ALLOWED_EXECUTORS = frozenset({"bot", "manuscript"})
_ALLOWED_BOUNDARY_STATUS = frozenset({"closed", "open", "unclear", "failed"})
_ALLOWED_CONFIRMATIONS = frozenset(
    {"reserved_unconfirmed", "confirmed_sent", "proved_unsent", "send_unknown"}
)
_ALLOWED_OUTCOMES = frozenset(
    {"succeeded", "failed", "cancelled", "timed_out", "unknown", "unconfirmed"}
)
_FAILED_OUTCOMES = frozenset({"failed", "timed_out", "cancelled"})
_ALLOWED_ATT_SUBJECTS = frozenset(
    {
        "cell",
        "run",
        "stage",
        "work_unit",
        "attempt",
        "material",
        "output",
        "deployment",
        "seed",
        "rerank",
        "isolation",
        "recovery",
    }
)
_EXEC_LEVEL_SUBJECTS = frozenset(
    {
        "run",
        "stage",
        "work_unit",
        "attempt",
        "output",
        "deployment",
        "seed",
        "rerank",
        "isolation",
        "recovery",
    }
)
_ALLOWED_VISIBLE_SCOPES = frozenset(
    {
        "raw_content",
        "visible_materials",
        "metadata_only",
        "digest_only",
        "redacted",
    }
)
_ALLOWED_VERIFY_METHODS = frozenset(
    {"raw_recomputed", "authorized_attestation", "digest_only"}
)
_EXPORTER_SELF_IDS = frozenset(
    {"exporter", "c5_exporter", "self", "self_signed", "bot", "manuscript"}
)
_FORBIDDEN_BOT_KEYS = frozenset(
    {
        "bot_run_id",
        "bot_pack",
        "bot_workspace",
        "pack_manifest_sha256",
        "contract_manifest_sha256",
        "scenarios_file",
        "turns_file",
        "runs_file",
    }
)
_MIRROR_OWNER_FIELDS: tuple[str, ...] = (
    "experiment_id",
    "executor_repo",
    "batch_id",
    "cell_id",
    "run_id",
    "turn_id",
    "turn_seq",
    "call_id",
    "attempt_no",
    "parent_call_id",
    "owner_id",
    "producer_id",
    "stream_id",
    "seq",
)
_MIRROR_SETTLE_FIELDS: tuple[str, ...] = (
    "call_category",
    "counts_against_tool_budget",
    "dispatch_confirmation",
    "outcome",
    "request_digest",
    "response_digest",
)

_WITNESS_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "batch_id",
        "witness_ref",
        "stream_directory",
        "observed_dispatches",
    }
)
_WITNESS_OPTIONAL_KEYS = frozenset(
    {
        "witness_kind",
        "executor_repo",
        "observation_id",
        "custodian_id",
        "source_origin",
        "self_signed",
        "derived_from_exporter",
        "revoked",
        "issued_ts",
        "expires_ts",
        "cutoff_ts",
        "boundary_clear",
        "boundary_status",
        "allowed_egress_boundaries",
        "unverified_boundaries",
        "witness_manifest_sha256",
        "streams_sha256",
        "sends_sha256",
        "attestations_sha256",
        "custodian_attestations",
        "streams_file",
        "sends_file",
        "zero_call_cells",
        "zero_call_proofs",
        "sends",
        "external_dispatches",
    }
)
_BOT_SEND_EXTRA_KEYS = frozenset(
    {
        "permit_id",
        "generation",
        "halt_version",
        "holder_ref",
        "process_identity",
        "metering_boundary",
        "recorded_ts",
        "settlement_state",
        "settled_ts",
        "error_code",
        "usage",
        "call_ledger_ref",
    }
)
_BOT_SETTLEMENT_STATES = frozenset(
    {
        "in_flight",
        "settled_consumed",
        "settled_released",
        "pending_unknown",
        "unsettled",
    }
)
_BOT_ATT_KEYS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "batch_id",
        "observation_id",
        "executor_repo",
        "custodian_id",
        "custodian_kind",
        "witness_ref",
        "cutoff_ts",
        "witness_manifest_sha256",
        "streams_sha256",
        "sends_sha256",
        "metering_boundaries",
        "tool_categories",
        "zero_call_close_conditions",
        "initial_streams",
        "stream_details",
        "zero_call_cells",
        "cell_attestations",
    }
)
_BOT_CELL_ATT_KEYS = frozenset(
    {
        "cell_id",
        "stream_ids",
        "dispatch_count",
        "tool_dispatch_count",
        "confirmed_sent_count",
        "failed_count",
        "proved_unsent_count",
        "unknown_count",
        "zero_call",
        "zero_tool_call",
        "verified",
        "reasons",
    }
)
_STREAM_REQUIRED_KEYS = frozenset(
    {"cell_id", "producer_id", "stream_id", "last_seq"}
)
_STREAM_OPTIONAL_KEYS = frozenset(
    {"registered_before_first_send", "dynamic", "registered_ts", "closed"}
)
_SEND_REQUIRED_KEYS = frozenset(
    {
        "dispatch_id",
        "cell_id",
        "call_id",
        "attempt_no",
        "call_category",
        "dispatch_confirmation",
        "outcome",
    }
)
_SEND_OPTIONAL_KEYS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "executor_repo",
        "batch_id",
        "run_id",
        "turn_id",
        "turn_seq",
        "parent_call_id",
        "producer_id",
        "stream_id",
        "seq",
        "counts_against_tool_budget",
        "request_digest",
        "response_digest",
        "observer_point",
        "owner_id",
        "ts",
        "egress_boundary",
        "pre_reserved",
        "settled",
    }
)
_ZERO_PROOF_KEYS = frozenset(
    {"cell_id", "verified", "proof_digest", "cutoff_ts"}
)
_EXT_DISPATCH_KEYS = frozenset(
    {"dispatch_id", "experiment_id", "executor_repo", "batch_id", "cell_id"}
)
_STREAMS_FILE_KEYS = frozenset({"filename", "byte_length", "sha256"})
_SENDS_FILE_KEYS = frozenset(
    {"filename", "row_count", "byte_length", "sha256"}
)
_ATT_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "attestation_id",
        "custodian_id",
        "custodian_authorized",
        "revoked",
        "issued_ts",
        "expires_ts",
        "experiment_id",
        "executor_repo",
        "cell_id",
        "run_id",
        "subject_kind",
        "subject_id",
        "role",
        "visible_scope",
        "verification_method",
        "input_digest",
        "output_digest",
        "presentation_digest",
    }
)
_ATT_OPTIONAL_KEYS = frozenset(
    {
        "source_origin",
        "batch_id",
        "observation_id",
        "valid_from_ts",
        "self_signed",
        "derived_from_exporter",
        "work_unit_id",
        "stage_id",
        "dispatch_id",
        "output_version",
        "output_revision",
        "material_digest",
        "evidence_digest",
        "deployment_verified_version",
        "deployment_evidence_digest",
        "service_version",
        "data_snapshot_version",
        "seed_verified",
        "seed_sent",
        "rerank_verified",
        "isolation_verified",
        "recovery_verified",
        "checkpoint_ref",
        "observation_verified",
        "attestation_digest",
    }
)


class AuditError(ValueError):
    """Sanitized structural audit failure carrying only safe code and path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


@dataclass(frozen=True)
class Audit:
    """Immutable C5 batch/control audit result, dispositions, & receipts."""

    schema_version: int
    audit_protocol_version: str
    source_kind: str
    experiment_id: str
    executor_repo: str
    observation_id: str
    batch_id: str
    batch_revision: int
    plan_digest: str
    projection_digest: str | None
    manifest_sha256: str
    cutoff_ts: str
    witness_ref: str
    witness_verified: bool
    witness_custodian_id: str | None
    witness_source_origin: str | None
    budget: str
    admitted: bool
    isolated: bool
    charged: int
    pending: int
    charged_lower_bound: int
    known_failures: int
    budget_violation: bool
    missing_streams: tuple[str, ...]
    unregistered_streams: tuple[str, ...]
    missing_dispatches: tuple[str, ...]
    unwitnessed_dispatches: tuple[str, ...]
    isolated_dispatches: tuple[str, ...]
    deduplicated_dispatches: tuple[str, ...]
    zero_call_verified_cells: tuple[str, ...]
    zero_call_unverified_cells: tuple[str, ...]
    dispositions: Row
    receipt_keys: Row
    dispatch_ledger: Row
    stream_ledger: Row
    reasons: Rows
    audit_digest: str

    @property
    def admitted_cells(self) -> tuple[str, ...]:
        """Sorted cell IDs admitted to real observational attribution."""
        return tuple(
            sorted(
                cid
                for cid, entry in self.dispositions.items()
                if entry["admitted"] is True
            )
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-serializable snapshot of this Audit."""
        return {
            "schema_version": self.schema_version,
            "audit_protocol_version": self.audit_protocol_version,
            "source_kind": self.source_kind,
            "experiment_id": self.experiment_id,
            "executor_repo": self.executor_repo,
            "observation_id": self.observation_id,
            "batch_id": self.batch_id,
            "batch_revision": self.batch_revision,
            "plan_digest": self.plan_digest,
            "projection_digest": self.projection_digest,
            "manifest_sha256": self.manifest_sha256,
            "cutoff_ts": self.cutoff_ts,
            "witness_ref": self.witness_ref,
            "witness_verified": self.witness_verified,
            "witness_custodian_id": self.witness_custodian_id,
            "witness_source_origin": self.witness_source_origin,
            "budget": self.budget,
            "admitted": self.admitted,
            "isolated": self.isolated,
            "charged": self.charged,
            "pending": self.pending,
            "charged_lower_bound": self.charged_lower_bound,
            "known_failures": self.known_failures,
            "budget_violation": self.budget_violation,
            "missing_streams": list(self.missing_streams),
            "unregistered_streams": list(self.unregistered_streams),
            "missing_dispatches": list(self.missing_dispatches),
            "unwitnessed_dispatches": list(self.unwitnessed_dispatches),
            "isolated_dispatches": list(self.isolated_dispatches),
            "deduplicated_dispatches": list(self.deduplicated_dispatches),
            "zero_call_verified_cells": list(self.zero_call_verified_cells),
            "zero_call_unverified_cells": list(
                self.zero_call_unverified_cells
            ),
            "dispositions": _thaw(self.dispositions, "dispositions"),
            "receipt_keys": _thaw(self.receipt_keys, "receipt_keys"),
            "dispatch_ledger": _thaw(self.dispatch_ledger, "dispatch_ledger"),
            "stream_ledger": _thaw(self.stream_ledger, "stream_ledger"),
            "reasons": _thaw(self.reasons, "reasons"),
            "audit_digest": self.audit_digest,
        }


# ---------------------------------------------------------------------------
# Strict scalar, closed-schema, and immutability helpers
# ---------------------------------------------------------------------------


def _safe_key(key: Any) -> str:
    if isinstance(key, str) and _SAFE_KEY_RE.fullmatch(key):
        return key
    return "<key>"


def _join(parent: str, child: str) -> str:
    return child if not parent else f"{parent}.{child}"


def _freeze(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise AuditError("invalid_format", "$") from None
        return value
    if isinstance(value, str):
        try:
            value.encode("utf-8", "strict")
        except UnicodeEncodeError:
            raise AuditError("invalid_format", "$") from None
        return value
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(k): _freeze(v) for k, v in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    raise AuditError("invalid_format", "$") from None


def _thaw(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise AuditError("invalid_format", path) from None
        return value
    if isinstance(value, str):
        try:
            value.encode("utf-8", "strict")
        except UnicodeEncodeError:
            raise AuditError("invalid_format", path) from None
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise AuditError("invalid_format", path) from None
            try:
                k.encode("utf-8", "strict")
            except UnicodeEncodeError:
                raise AuditError("invalid_format", path) from None
            out[k] = _thaw(v, _join(path, _safe_key(k)))
        return out
    if isinstance(value, (list, tuple)):
        return [
            _thaw(item, f"{path}[{idx}]") for idx, item in enumerate(value)
        ]
    raise AuditError("invalid_format", path) from None


def _reject_bot_fields(value: Any, path: str) -> None:
    if isinstance(value, Mapping):
        for k, v in value.items():
            if isinstance(k, str):
                low = k.lower()
                if low.startswith("bot_") or low in _FORBIDDEN_BOT_KEYS:
                    raise AuditError(
                        "forbidden_bot_field", _join(path, _safe_key(k))
                    ) from None
            _reject_bot_fields(v, _join(path, _safe_key(k)))
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _reject_bot_fields(item, f"{path}[{idx}]")


def _req_closed(
    obj: Any,
    required: frozenset[str],
    path: str,
    *,
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise AuditError("invalid_format", path) from None
    for k in obj:
        if not isinstance(k, str):
            raise AuditError("invalid_format", path) from None
    keys = set(obj.keys())
    extra = sorted(keys - (required | optional))
    if extra:
        raise AuditError(
            "invalid_format", _join(path, _safe_key(extra[0]))
        ) from None
    missing = sorted(required - keys)
    if missing:
        raise AuditError("invalid_format", _join(path, missing[0])) from None
    return obj


def _req_id(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise AuditError("invalid_format", path) from None
    return value


def _opt_id(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_id(value, path)


def _req_reason(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _REASON_RE.fullmatch(value):
        raise AuditError("invalid_format", path) from None
    return value


def _opt_reason(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_reason(value, path)


def _req_sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise AuditError("invalid_format", path) from None
    return value


def _opt_sha256(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_sha256(value, path)


def _req_ts(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _TS_RE.fullmatch(value):
        raise AuditError("invalid_format", path) from None
    try:
        datetime.fromisoformat(f"{value[:-1]}+00:00")
    except ValueError:
        raise AuditError("invalid_format", path) from None
    return value


def _opt_ts(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_ts(value, path)


def _ts_dt(ts: str) -> datetime:
    return datetime.fromisoformat(f"{ts[:-1]}+00:00")


def _req_int(value: Any, path: str, *, minimum: int | None = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AuditError("invalid_format", path) from None
    if minimum is not None and value < minimum:
        raise AuditError("invalid_format", path) from None
    return value


def _opt_int(value: Any, path: str, *, minimum: int | None = 0) -> int | None:
    if value is None:
        return None
    return _req_int(value, path, minimum=minimum)


def _req_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise AuditError("invalid_format", path) from None
    return value


def _opt_bool(value: Any, path: str) -> bool | None:
    if value is None:
        return None
    return _req_bool(value, path)


def _req_enum(value: Any, allowed: frozenset[str], path: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise AuditError("invalid_format", path) from None
    return value


def _req_seq(value: Any, path: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, Sequence
    ):
        raise AuditError("invalid_format", path) from None
    return value


def _make_reason(
    code: str,
    path: str,
    object_kind: str,
    object_id: str | None = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "path": path,
        "object_kind": object_kind,
        "object_id": object_id,
    }


def _dedup_reasons(reasons: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str, str | None]] = set()
    out: list[dict[str, Any]] = []
    for r in reasons:
        key = (r["code"], r["path"], r["object_kind"], r["object_id"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    out.sort(
        key=lambda r: (
            r["object_kind"],
            "" if r["object_id"] is None else r["object_id"],
            r["code"],
            r["path"],
        )
    )
    return out


# ---------------------------------------------------------------------------
# Witness & Attestation strict closed-schema parsing
# ---------------------------------------------------------------------------


def _parse_witness(
    witness: Row, *, forbid_bot_fields: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(witness, Mapping):
        raise AuditError("invalid_format", "witness") from None
    if forbid_bot_fields:
        _reject_bot_fields(witness, "witness")
    raw_plain = _thaw(witness, "witness")
    obj = _req_closed(
        raw_plain,
        _WITNESS_REQUIRED_KEYS,
        "witness",
        optional=_WITNESS_OPTIONAL_KEYS,
    )
    if _req_int(obj["schema_version"], "witness.schema_version") != (
        SCHEMA_VERSION
    ):
        raise AuditError("invalid_format", "witness.schema_version") from None

    parsed: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": _req_id(
            obj["experiment_id"], "witness.experiment_id"
        ),
        "batch_id": _req_id(obj["batch_id"], "witness.batch_id"),
        "witness_ref": _req_id(obj["witness_ref"], "witness.witness_ref"),
        "witness_kind": _opt_id(
            obj.get("witness_kind"), "witness.witness_kind"
        ),
        "executor_repo": (
            _req_enum(
                obj["executor_repo"],
                _ALLOWED_EXECUTORS,
                "witness.executor_repo",
            )
            if obj.get("executor_repo") is not None
            else None
        ),
        "observation_id": _opt_id(
            obj.get("observation_id"), "witness.observation_id"
        ),
        "custodian_id": _opt_id(
            obj.get("custodian_id"), "witness.custodian_id"
        ),
        "has_source_origin": "source_origin" in obj,
        "source_origin": _opt_reason(
            obj.get("source_origin"), "witness.source_origin"
        ),
        "self_signed": _opt_bool(
            obj.get("self_signed"), "witness.self_signed"
        ),
        "derived_from_exporter": _opt_bool(
            obj.get("derived_from_exporter"), "witness.derived_from_exporter"
        ),
        "revoked": _req_bool(obj.get("revoked", False), "witness.revoked"),
        "issued_ts": _opt_ts(obj.get("issued_ts"), "witness.issued_ts"),
        "expires_ts": _opt_ts(obj.get("expires_ts"), "witness.expires_ts"),
        "cutoff_ts": _opt_ts(obj.get("cutoff_ts"), "witness.cutoff_ts"),
        "boundary_clear": _req_bool(
            obj.get("boundary_clear", True), "witness.boundary_clear"
        ),
        "boundary_status": _req_enum(
            obj.get("boundary_status", "closed"),
            _ALLOWED_BOUNDARY_STATUS,
            "witness.boundary_status",
        ),
        "witness_manifest_sha256": _opt_sha256(
            obj.get("witness_manifest_sha256"),
            "witness.witness_manifest_sha256",
        ),
        "streams_sha256": _opt_sha256(
            obj.get("streams_sha256"), "witness.streams_sha256"
        ),
        "sends_sha256": _opt_sha256(
            obj.get("sends_sha256"), "witness.sends_sha256"
        ),
        "attestations_sha256": _opt_sha256(
            obj.get("attestations_sha256"), "witness.attestations_sha256"
        ),
        "custodian_attestations": None,
        "streams_file": None,
        "sends_file": None,
    }

    is_bot_custodian = (
        parsed["executor_repo"] == "bot"
        and parsed["witness_kind"] == "bot_witness_custodian"
    )
    if obj.get("custodian_attestations") is not None:
        if not is_bot_custodian:
            raise AuditError(
                "unexpected_field", "witness.custodian_attestations"
            ) from None
        ca_obj = _req_closed(
            obj["custodian_attestations"],
            _BOT_ATT_KEYS,
            "witness.custodian_attestations",
        )
        if (
            _req_int(
                ca_obj["schema_version"],
                "witness.custodian_attestations.schema_version",
            )
            != SCHEMA_VERSION
        ):
            raise AuditError(
                "invalid_format",
                "witness.custodian_attestations.schema_version",
            ) from None
        ca_zc_seq = _req_seq(
            ca_obj["zero_call_cells"],
            "witness.custodian_attestations.zero_call_cells",
        )
        ca_zc_set: set[str] = set()
        for zidx, zcid in enumerate(ca_zc_seq):
            clean_z = _req_id(
                zcid,
                f"witness.custodian_attestations.zero_call_cells[{zidx}]",
            )
            if clean_z in ca_zc_set:
                raise AuditError(
                    "duplicate_key",
                    f"witness.custodian_attestations.zero_call_cells[{zidx}]",
                ) from None
            ca_zc_set.add(clean_z)
        ca_cells_seq = _req_seq(
            ca_obj["cell_attestations"],
            "witness.custodian_attestations.cell_attestations",
        )
        ca_cells: list[dict[str, Any]] = []
        seen_ca_cells: set[str] = set()
        for cidx, citem in enumerate(ca_cells_seq):
            cpath = f"witness.custodian_attestations.cell_attestations[{cidx}]"
            cobj = _req_closed(citem, _BOT_CELL_ATT_KEYS, cpath)
            ccid = _req_id(cobj["cell_id"], f"{cpath}.cell_id")
            if ccid in seen_ca_cells:
                raise AuditError(
                    "duplicate_key", f"{cpath}.cell_id"
                ) from None
            seen_ca_cells.add(ccid)
            sids_seq = _req_seq(cobj["stream_ids"], f"{cpath}.stream_ids")
            rsns_seq = _req_seq(cobj["reasons"], f"{cpath}.reasons")
            ca_cells.append(
                {
                    "cell_id": ccid,
                    "stream_ids": tuple(
                        _req_id(s, f"{cpath}.stream_ids[{si}]")
                        for si, s in enumerate(sids_seq)
                    ),
                    "dispatch_count": _req_int(
                        cobj["dispatch_count"],
                        f"{cpath}.dispatch_count",
                        minimum=0,
                    ),
                    "tool_dispatch_count": _req_int(
                        cobj["tool_dispatch_count"],
                        f"{cpath}.tool_dispatch_count",
                        minimum=0,
                    ),
                    "confirmed_sent_count": _req_int(
                        cobj["confirmed_sent_count"],
                        f"{cpath}.confirmed_sent_count",
                        minimum=0,
                    ),
                    "failed_count": _req_int(
                        cobj["failed_count"],
                        f"{cpath}.failed_count",
                        minimum=0,
                    ),
                    "proved_unsent_count": _req_int(
                        cobj["proved_unsent_count"],
                        f"{cpath}.proved_unsent_count",
                        minimum=0,
                    ),
                    "unknown_count": _req_int(
                        cobj["unknown_count"],
                        f"{cpath}.unknown_count",
                        minimum=0,
                    ),
                    "zero_call": _req_bool(
                        cobj["zero_call"], f"{cpath}.zero_call"
                    ),
                    "zero_tool_call": _req_bool(
                        cobj["zero_tool_call"], f"{cpath}.zero_tool_call"
                    ),
                    "verified": _req_bool(
                        cobj["verified"], f"{cpath}.verified"
                    ),
                    "reasons": tuple(
                        _req_reason(r, f"{cpath}.reasons[{ri}]")
                        for ri, r in enumerate(rsns_seq)
                    ),
                }
            )
        parsed["custodian_attestations"] = {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": _req_id(
                ca_obj["experiment_id"],
                "witness.custodian_attestations.experiment_id",
            ),
            "batch_id": _req_id(
                ca_obj["batch_id"],
                "witness.custodian_attestations.batch_id",
            ),
            "observation_id": _req_id(
                ca_obj["observation_id"],
                "witness.custodian_attestations.observation_id",
            ),
            "executor_repo": _req_enum(
                ca_obj["executor_repo"],
                _ALLOWED_EXECUTORS,
                "witness.custodian_attestations.executor_repo",
            ),
            "custodian_id": _req_id(
                ca_obj["custodian_id"],
                "witness.custodian_attestations.custodian_id",
            ),
            "custodian_kind": _req_reason(
                ca_obj["custodian_kind"],
                "witness.custodian_attestations.custodian_kind",
            ),
            "witness_ref": _req_id(
                ca_obj["witness_ref"],
                "witness.custodian_attestations.witness_ref",
            ),
            "cutoff_ts": _req_ts(
                ca_obj["cutoff_ts"],
                "witness.custodian_attestations.cutoff_ts",
            ),
            "witness_manifest_sha256": _req_sha256(
                ca_obj["witness_manifest_sha256"],
                "witness.custodian_attestations.witness_manifest_sha256",
            ),
            "streams_sha256": _req_sha256(
                ca_obj["streams_sha256"],
                "witness.custodian_attestations.streams_sha256",
            ),
            "sends_sha256": _req_sha256(
                ca_obj["sends_sha256"],
                "witness.custodian_attestations.sends_sha256",
            ),
            "zero_call_cells": ca_zc_set,
            "cell_attestations": ca_cells,
        }

    if obj.get("streams_file") is not None:
        sf = _req_closed(
            obj["streams_file"], _STREAMS_FILE_KEYS, "witness.streams_file"
        )
        if sf["filename"] != "streams.json":
            raise AuditError(
                "invalid_format", "witness.streams_file.filename"
            ) from None
        parsed["streams_file"] = {
            "filename": "streams.json",
            "byte_length": _req_int(
                sf["byte_length"], "witness.streams_file.byte_length"
            ),
            "sha256": _req_sha256(sf["sha256"], "witness.streams_file.sha256"),
        }
    if obj.get("sends_file") is not None:
        df = _req_closed(
            obj["sends_file"], _SENDS_FILE_KEYS, "witness.sends_file"
        )
        if df["filename"] != "sends.jsonl":
            raise AuditError(
                "invalid_format", "witness.sends_file.filename"
            ) from None
        parsed["sends_file"] = {
            "filename": "sends.jsonl",
            "row_count": _req_int(
                df["row_count"], "witness.sends_file.row_count"
            ),
            "byte_length": _req_int(
                df["byte_length"], "witness.sends_file.byte_length"
            ),
            "sha256": _req_sha256(df["sha256"], "witness.sends_file.sha256"),
        }

    raw_allowed_b = obj.get("allowed_egress_boundaries")
    if raw_allowed_b is not None:
        seq_ab = _req_seq(raw_allowed_b, "witness.allowed_egress_boundaries")
        parsed["allowed_egress_boundaries"] = frozenset(
            _req_id(x, f"witness.allowed_egress_boundaries[{i}]")
            for i, x in enumerate(seq_ab)
        )
    else:
        parsed["allowed_egress_boundaries"] = None

    raw_unver_b = obj.get("unverified_boundaries", ())
    seq_ub = _req_seq(raw_unver_b, "witness.unverified_boundaries")
    parsed["unverified_boundaries"] = tuple(
        _req_reason(x, f"witness.unverified_boundaries[{i}]")
        for i, x in enumerate(seq_ub)
    )

    streams_seq = _req_seq(obj["stream_directory"], "witness.stream_directory")
    streams_out: list[dict[str, Any]] = []
    seen_skeys: set[tuple[str, str, str]] = set()
    for idx, item in enumerate(streams_seq):
        spath = f"witness.stream_directory[{idx}]"
        sobj = _req_closed(
            item, _STREAM_REQUIRED_KEYS, spath, optional=_STREAM_OPTIONAL_KEYS
        )
        cid = _req_id(sobj["cell_id"], f"{spath}.cell_id")
        pid = _req_id(sobj["producer_id"], f"{spath}.producer_id")
        sid = _req_id(sobj["stream_id"], f"{spath}.stream_id")
        lseq = _req_int(sobj["last_seq"], f"{spath}.last_seq", minimum=0)
        skey = (cid, pid, sid)
        if skey in seen_skeys:
            raise AuditError("duplicate_key", spath) from None
        seen_skeys.add(skey)
        streams_out.append(
            {
                "index": idx,
                "cell_id": cid,
                "producer_id": pid,
                "stream_id": sid,
                "last_seq": lseq,
                "registered_before_first_send": _req_bool(
                    sobj.get("registered_before_first_send", True),
                    f"{spath}.registered_before_first_send",
                ),
                "dynamic": _req_bool(
                    sobj.get("dynamic", False), f"{spath}.dynamic"
                ),
                "registered_ts": _opt_ts(
                    sobj.get("registered_ts"), f"{spath}.registered_ts"
                ),
                "closed": _req_bool(
                    sobj.get("closed", True), f"{spath}.closed"
                ),
            }
        )
    parsed["stream_directory"] = streams_out

    obs_seq = _req_seq(
        obj["observed_dispatches"], "witness.observed_dispatches"
    )
    obs_list: list[str] = []
    seen_obs: set[str] = set()
    for idx, did in enumerate(obs_seq):
        clean_did = _req_id(did, f"witness.observed_dispatches[{idx}]")
        if clean_did in seen_obs:
            raise AuditError(
                "duplicate_key", f"witness.observed_dispatches[{idx}]"
            ) from None
        seen_obs.add(clean_did)
        obs_list.append(clean_did)
    parsed["observed_dispatches"] = obs_list

    if "zero_call_cells" in obj:
        zc_seq = _req_seq(obj["zero_call_cells"], "witness.zero_call_cells")
        zc_set: set[str] = set()
        for idx, cid in enumerate(zc_seq):
            clean_cid = _req_id(cid, f"witness.zero_call_cells[{idx}]")
            if clean_cid in zc_set:
                raise AuditError(
                    "duplicate_key", f"witness.zero_call_cells[{idx}]"
                ) from None
            zc_set.add(clean_cid)
        parsed["zero_call_cells"] = zc_set
    else:
        parsed["zero_call_cells"] = set()

    zc_proofs: dict[str, dict[str, Any]] = {}
    if "zero_call_proofs" in obj:
        zp_seq = _req_seq(obj["zero_call_proofs"], "witness.zero_call_proofs")
        for idx, item in enumerate(zp_seq):
            zpath = f"witness.zero_call_proofs[{idx}]"
            zobj = _req_closed(item, _ZERO_PROOF_KEYS, zpath)
            cid = _req_id(zobj["cell_id"], f"{zpath}.cell_id")
            if cid in zc_proofs:
                raise AuditError("duplicate_key", f"{zpath}.cell_id") from None
            zc_proofs[cid] = {
                "index": idx,
                "cell_id": cid,
                "verified": _req_bool(zobj["verified"], f"{zpath}.verified"),
                "proof_digest": _req_sha256(
                    zobj["proof_digest"], f"{zpath}.proof_digest"
                ),
                "cutoff_ts": _req_ts(zobj["cutoff_ts"], f"{zpath}.cutoff_ts"),
            }
    parsed["zero_call_proofs"] = zc_proofs

    parsed["has_sends"] = "sends" in obj
    sends_out: list[dict[str, Any]] = []
    send_opt_keys = (
        _SEND_OPTIONAL_KEYS | _BOT_SEND_EXTRA_KEYS
        if is_bot_custodian
        else _SEND_OPTIONAL_KEYS
    )
    if "sends" in obj:
        sends_seq = _req_seq(obj["sends"], "witness.sends")
        for idx, item in enumerate(sends_seq):
            spath = f"witness.sends[{idx}]"
            sobj = _req_closed(
                item, _SEND_REQUIRED_KEYS, spath, optional=send_opt_keys
            )
            if "schema_version" in sobj:
                if (
                    _req_int(sobj["schema_version"], f"{spath}.schema_version")
                    != SCHEMA_VERSION
                ):
                    raise AuditError(
                        "invalid_format", f"{spath}.schema_version"
                    ) from None
            cat = _req_id(sobj["call_category"], f"{spath}.call_category")
            if "counts_against_tool_budget" in sobj:
                counts_tool = _req_bool(
                    sobj["counts_against_tool_budget"],
                    f"{spath}.counts_against_tool_budget",
                )
            elif is_bot_custodian:
                raise AuditError(
                    "missing_field", f"{spath}.counts_against_tool_budget"
                ) from None
            else:
                counts_tool = cat not in {"model", "relay_gateway"}
            if "executor_repo" in sobj:
                s_exec: str | None = _req_enum(
                    sobj["executor_repo"],
                    _ALLOWED_EXECUTORS,
                    f"{spath}.executor_repo",
                )
            else:
                s_exec = parsed["executor_repo"]
            d_conf = _req_enum(
                sobj["dispatch_confirmation"],
                _ALLOWED_CONFIRMATIONS,
                f"{spath}.dispatch_confirmation",
            )
            raw_seq = sobj.get("seq")
            if (
                is_bot_custodian
                and raw_seq == 0
                and not isinstance(raw_seq, bool)
                and d_conf in ("proved_unsent", "reserved_unconfirmed")
            ):
                parsed_seq: int | None = None
            else:
                parsed_seq = _opt_int(raw_seq, f"{spath}.seq", minimum=1)
            if is_bot_custodian and "permit_id" in sobj:
                pid_val = _opt_id(sobj["permit_id"], f"{spath}.permit_id")
                pre_res = pid_val is not None
            else:
                pre_res = _req_bool(
                    sobj.get("pre_reserved", True), f"{spath}.pre_reserved"
                )
            if is_bot_custodian and "settlement_state" in sobj:
                st_state = _req_enum(
                    sobj["settlement_state"],
                    _BOT_SETTLEMENT_STATES,
                    f"{spath}.settlement_state",
                )
                settled_val: bool | None = st_state in (
                    "settled_consumed",
                    "settled_released",
                )
            else:
                settled_val = _opt_bool(
                    sobj.get("settled"), f"{spath}.settled"
                )
            owner_raw = (
                sobj["holder_ref"]
                if is_bot_custodian and "holder_ref" in sobj
                else sobj.get("owner_id")
            )
            ts_raw = (
                sobj["recorded_ts"]
                if is_bot_custodian and "recorded_ts" in sobj
                else sobj.get("ts")
            )
            egress_raw = (
                sobj["metering_boundary"]
                if is_bot_custodian and "metering_boundary" in sobj
                else sobj.get("egress_boundary")
            )
            sends_out.append(
                {
                    "index": idx,
                    "experiment_id": _req_id(
                        sobj.get("experiment_id", parsed["experiment_id"]),
                        f"{spath}.experiment_id",
                    ),
                    "executor_repo": s_exec,
                    "batch_id": _req_id(
                        sobj.get("batch_id", parsed["batch_id"]),
                        f"{spath}.batch_id",
                    ),
                    "cell_id": _req_id(sobj["cell_id"], f"{spath}.cell_id"),
                    "run_id": _opt_id(sobj.get("run_id"), f"{spath}.run_id"),
                    "turn_id": _opt_id(
                        sobj.get("turn_id"), f"{spath}.turn_id"
                    ),
                    "turn_seq": _opt_int(
                        sobj.get("turn_seq"), f"{spath}.turn_seq", minimum=1
                    ),
                    "call_id": _req_id(sobj["call_id"], f"{spath}.call_id"),
                    "attempt_no": _req_int(
                        sobj["attempt_no"], f"{spath}.attempt_no", minimum=1
                    ),
                    "dispatch_id": _req_id(
                        sobj["dispatch_id"], f"{spath}.dispatch_id"
                    ),
                    "parent_call_id": _opt_id(
                        sobj.get("parent_call_id"), f"{spath}.parent_call_id"
                    ),
                    "call_category": cat,
                    "counts_against_tool_budget": counts_tool,
                    "dispatch_confirmation": d_conf,
                    "outcome": _req_enum(
                        sobj["outcome"], _ALLOWED_OUTCOMES, f"{spath}.outcome"
                    ),
                    "request_digest": _opt_sha256(
                        sobj.get("request_digest"), f"{spath}.request_digest"
                    ),
                    "response_digest": _opt_sha256(
                        sobj.get("response_digest"), f"{spath}.response_digest"
                    ),
                    "producer_id": _opt_id(
                        sobj.get("producer_id"), f"{spath}.producer_id"
                    ),
                    "stream_id": _opt_id(
                        sobj.get("stream_id"), f"{spath}.stream_id"
                    ),
                    "seq": parsed_seq,
                    "observer_point": _opt_id(
                        sobj.get("observer_point"), f"{spath}.observer_point"
                    ),
                    "owner_id": _opt_id(owner_raw, f"{spath}.owner_id"),
                    "ts": _opt_ts(ts_raw, f"{spath}.ts"),
                    "egress_boundary": _opt_id(
                        egress_raw, f"{spath}.egress_boundary"
                    ),
                    "pre_reserved": pre_res,
                    "settled": settled_val,
                }
            )
    parsed["sends"] = sends_out

    ext_out: list[dict[str, Any]] = []
    if "external_dispatches" in obj:
        ext_seq = _req_seq(
            obj["external_dispatches"], "witness.external_dispatches"
        )
        for idx, item in enumerate(ext_seq):
            epath = f"witness.external_dispatches[{idx}]"
            eobj = _req_closed(item, _EXT_DISPATCH_KEYS, epath)
            ext_out.append(
                {
                    "index": idx,
                    "dispatch_id": _req_id(
                        eobj["dispatch_id"], f"{epath}.dispatch_id"
                    ),
                    "experiment_id": _req_id(
                        eobj["experiment_id"], f"{epath}.experiment_id"
                    ),
                    "executor_repo": _req_enum(
                        eobj["executor_repo"],
                        _ALLOWED_EXECUTORS,
                        f"{epath}.executor_repo",
                    ),
                    "batch_id": _req_id(eobj["batch_id"], f"{epath}.batch_id"),
                    "cell_id": _req_id(eobj["cell_id"], f"{epath}.cell_id"),
                }
            )
    parsed["external_dispatches"] = ext_out
    return parsed, raw_plain


def _parse_attestations(
    attestations: Rows, *, forbid_bot_fields: bool
) -> list[dict[str, Any]]:
    seq = _req_seq(attestations, "attestations")
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(seq):
        apath = f"attestations[{idx}]"
        if not isinstance(item, Mapping):
            raise AuditError("invalid_format", apath) from None
        if forbid_bot_fields:
            _reject_bot_fields(item, apath)
        raw_plain = _thaw(item, apath)
        obj = _req_closed(
            raw_plain, _ATT_REQUIRED_KEYS, apath, optional=_ATT_OPTIONAL_KEYS
        )
        if _req_int(obj["schema_version"], f"{apath}.schema_version") != (
            SCHEMA_VERSION
        ):
            raise AuditError(
                "invalid_format", f"{apath}.schema_version"
            ) from None
        att_id = _req_id(obj["attestation_id"], f"{apath}.attestation_id")
        if att_id in seen_ids:
            raise AuditError(
                "duplicate_key", f"{apath}.attestation_id"
            ) from None
        seen_ids.add(att_id)

        att_digest = _opt_sha256(
            obj.get("attestation_digest"), f"{apath}.attestation_digest"
        )
        digest_ok = True
        if att_digest is not None:
            body = {
                k: v for k, v in raw_plain.items() if k != "attestation_digest"
            }
            if audit_common.canonical_json_digest(body) != att_digest:
                digest_ok = False

        out.append(
            {
                "index": idx,
                "attestation_id": att_id,
                "custodian_id": _req_id(
                    obj["custodian_id"], f"{apath}.custodian_id"
                ),
                "has_source_origin": "source_origin" in obj,
                "source_origin": _opt_reason(
                    obj.get("source_origin"), f"{apath}.source_origin"
                ),
                "custodian_authorized": _req_bool(
                    obj["custodian_authorized"],
                    f"{apath}.custodian_authorized",
                ),
                "revoked": _req_bool(obj["revoked"], f"{apath}.revoked"),
                "issued_ts": _req_ts(obj["issued_ts"], f"{apath}.issued_ts"),
                "expires_ts": _req_ts(
                    obj["expires_ts"], f"{apath}.expires_ts"
                ),
                "valid_from_ts": _opt_ts(
                    obj.get("valid_from_ts"), f"{apath}.valid_from_ts"
                ),
                "experiment_id": _req_id(
                    obj["experiment_id"], f"{apath}.experiment_id"
                ),
                "executor_repo": _req_enum(
                    obj["executor_repo"],
                    _ALLOWED_EXECUTORS,
                    f"{apath}.executor_repo",
                ),
                "batch_id": _opt_id(obj.get("batch_id"), f"{apath}.batch_id"),
                "observation_id": _opt_id(
                    obj.get("observation_id"), f"{apath}.observation_id"
                ),
                "cell_id": _req_id(obj["cell_id"], f"{apath}.cell_id"),
                "run_id": _opt_id(obj["run_id"], f"{apath}.run_id"),
                "subject_kind": _req_enum(
                    obj["subject_kind"],
                    _ALLOWED_ATT_SUBJECTS,
                    f"{apath}.subject_kind",
                ),
                "subject_id": _req_id(
                    obj["subject_id"], f"{apath}.subject_id"
                ),
                "role": _req_id(obj["role"], f"{apath}.role"),
                "visible_scope": _req_enum(
                    obj["visible_scope"],
                    _ALLOWED_VISIBLE_SCOPES,
                    f"{apath}.visible_scope",
                ),
                "verification_method": _req_enum(
                    obj["verification_method"],
                    _ALLOWED_VERIFY_METHODS,
                    f"{apath}.verification_method",
                ),
                "input_digest": _opt_sha256(
                    obj["input_digest"], f"{apath}.input_digest"
                ),
                "output_digest": _opt_sha256(
                    obj["output_digest"], f"{apath}.output_digest"
                ),
                "presentation_digest": _opt_sha256(
                    obj["presentation_digest"], f"{apath}.presentation_digest"
                ),
                "self_signed": _opt_bool(
                    obj.get("self_signed"), f"{apath}.self_signed"
                ),
                "derived_from_exporter": _opt_bool(
                    obj.get("derived_from_exporter"),
                    f"{apath}.derived_from_exporter",
                ),
                "work_unit_id": _opt_id(
                    obj.get("work_unit_id"), f"{apath}.work_unit_id"
                ),
                "stage_id": _opt_id(obj.get("stage_id"), f"{apath}.stage_id"),
                "dispatch_id": _opt_id(
                    obj.get("dispatch_id"), f"{apath}.dispatch_id"
                ),
                "output_version": _opt_id(
                    obj.get("output_version"), f"{apath}.output_version"
                ),
                "output_revision": _opt_int(
                    obj.get("output_revision"),
                    f"{apath}.output_revision",
                    minimum=1,
                ),
                "material_digest": _opt_sha256(
                    obj.get("material_digest"), f"{apath}.material_digest"
                ),
                "evidence_digest": _opt_sha256(
                    obj.get("evidence_digest"), f"{apath}.evidence_digest"
                ),
                "deployment_verified_version": _opt_id(
                    obj.get("deployment_verified_version"),
                    f"{apath}.deployment_verified_version",
                ),
                "deployment_evidence_digest": _opt_sha256(
                    obj.get("deployment_evidence_digest"),
                    f"{apath}.deployment_evidence_digest",
                ),
                "service_version": _opt_id(
                    obj.get("service_version"), f"{apath}.service_version"
                ),
                "data_snapshot_version": _opt_id(
                    obj.get("data_snapshot_version"),
                    f"{apath}.data_snapshot_version",
                ),
                "seed_verified": _opt_bool(
                    obj.get("seed_verified"), f"{apath}.seed_verified"
                ),
                "seed_sent": _opt_int(
                    obj.get("seed_sent"), f"{apath}.seed_sent", minimum=None
                ),
                "rerank_verified": _opt_bool(
                    obj.get("rerank_verified"), f"{apath}.rerank_verified"
                ),
                "isolation_verified": _opt_bool(
                    obj.get("isolation_verified"),
                    f"{apath}.isolation_verified",
                ),
                "recovery_verified": _opt_bool(
                    obj.get("recovery_verified"), f"{apath}.recovery_verified"
                ),
                "checkpoint_ref": _opt_id(
                    obj.get("checkpoint_ref"), f"{apath}.checkpoint_ref"
                ),
                "observation_verified": _opt_bool(
                    obj.get("observation_verified"),
                    f"{apath}.observation_verified",
                ),
                "digest_ok": digest_ok,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Shared Witness, Stream, Dispatch, and Budget Reconciliation Engine
# ---------------------------------------------------------------------------


def _streams_byte_candidates(
    wit: dict[str, Any], wit_raw: dict[str, Any]
) -> list[bytes]:
    s_list = audit_common.canonical_json_bytes(wit_raw["stream_directory"])
    cands: list[bytes] = [s_list, s_list + b"\n"]
    if (
        wit["witness_kind"] is not None
        and wit["custodian_id"] is not None
        and wit["observation_id"] is not None
        and wit["executor_repo"] is not None
        and wit["cutoff_ts"] is not None
    ):
        payload = {
            "schema_version": SCHEMA_VERSION,
            "witness_kind": wit["witness_kind"],
            "custodian_id": wit["custodian_id"],
            "experiment_id": wit["experiment_id"],
            "batch_id": wit["batch_id"],
            "observation_id": wit["observation_id"],
            "executor_repo": wit["executor_repo"],
            "cutoff_ts": wit["cutoff_ts"],
            "stream_directory": wit_raw["stream_directory"],
            "zero_call_cells": wit_raw.get("zero_call_cells", []),
        }
        s_doc = audit_common.canonical_json_bytes(payload)
        cands.extend([s_doc, s_doc + b"\n"])
    return cands


def _verify_witness_independence(
    wit: dict[str, Any],
    wit_raw: dict[str, Any],
    *,
    experiment_id: str,
    executor_repo: str,
    batch_id: str,
    observation_id: str,
    cutoff_ts: str,
    manifest_witness_ref: str,
    manifest_witness_sha: str,
    producer_ids: set[str],
    expected_custodian_id: str | None = None,
    holder_ref: str | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    reasons: list[dict[str, Any]] = []
    wref = wit["witness_ref"]
    origin = wit["source_origin"]
    if (
        not wit["has_source_origin"]
        or origin is None
        or origin not in TRUSTED_WITNESS_ORIGINS
    ):
        reasons.append(
            _make_reason(
                "non_independent_witness",
                "witness.source_origin",
                "witness",
                wref,
            )
        )
    if wit["self_signed"] is True:
        reasons.append(
            _make_reason(
                "non_independent_witness",
                "witness.self_signed",
                "witness",
                wref,
            )
        )
    if wit["derived_from_exporter"] is True:
        reasons.append(
            _make_reason(
                "non_independent_witness",
                "witness.derived_from_exporter",
                "witness",
                wref,
            )
        )
    cust_id = wit["custodian_id"]
    if (
        cust_id is None
        or cust_id.lower() in _EXPORTER_SELF_IDS
        or cust_id in producer_ids
        or (holder_ref is not None and cust_id == holder_ref)
    ):
        reasons.append(
            _make_reason(
                "non_independent_witness",
                "witness.custodian_id",
                "witness",
                wref,
            )
        )
    if expected_custodian_id is not None and cust_id != expected_custodian_id:
        reasons.append(
            _make_reason(
                "witness_custodian_mismatch",
                "witness.custodian_id",
                "witness",
                wref,
            )
        )
    if wit["revoked"] is True:
        reasons.append(
            _make_reason("witness_revoked", "witness.revoked", "witness", wref)
        )
    if (
        wit["issued_ts"] is not None
        and wit["expires_ts"] is not None
        and _ts_dt(wit["expires_ts"]) <= _ts_dt(wit["issued_ts"])
    ):
        reasons.append(
            _make_reason(
                "witness_invalid_validity_window",
                "witness.expires_ts",
                "witness",
                wref,
            )
        )
    if wit["expires_ts"] is not None and (
        _ts_dt(wit["expires_ts"]) <= _ts_dt(cutoff_ts)
    ):
        reasons.append(
            _make_reason(
                "witness_expired", "witness.expires_ts", "witness", wref
            )
        )

    if wit["experiment_id"] != experiment_id:
        reasons.append(
            _make_reason(
                "witness_scope_mismatch",
                "witness.experiment_id",
                "witness",
                wref,
            )
        )
    if wit["batch_id"] != batch_id:
        reasons.append(
            _make_reason(
                "witness_scope_mismatch", "witness.batch_id", "witness", wref
            )
        )
    if wit["executor_repo"] is None or wit["executor_repo"] != executor_repo:
        reasons.append(
            _make_reason(
                "witness_scope_mismatch",
                "witness.executor_repo",
                "witness",
                wref,
            )
        )
    if (
        wit["observation_id"] is None
        or wit["observation_id"] != observation_id
    ):
        reasons.append(
            _make_reason(
                "witness_scope_mismatch",
                "witness.observation_id",
                "witness",
                wref,
            )
        )
    if wref != manifest_witness_ref:
        reasons.append(
            _make_reason(
                "witness_ref_mismatch", "witness.witness_ref", "witness", wref
            )
        )
    if wit["cutoff_ts"] is None:
        reasons.append(
            _make_reason(
                "unclear_boundary", "witness.cutoff_ts", "witness", wref
            )
        )
    elif wit["cutoff_ts"] != cutoff_ts:
        reasons.append(
            _make_reason(
                "witness_cutoff_mismatch",
                "witness.cutoff_ts",
                "witness",
                wref,
            )
        )

    # Always recompute canonical witness body digest (excluding w_sha field)
    wit_body = {
        k: v for k, v in wit_raw.items() if k != "witness_manifest_sha256"
    }
    canon_body = audit_common.canonical_json_bytes(wit_body)
    body_digests: list[str] = [
        audit_common.sha256_bytes(canon_body + b"\n"),
        audit_common.sha256_bytes(canon_body),
    ]
    if (
        wit["executor_repo"] == "manuscript"
        and wit["witness_kind"]
        in ("manuscript_control_witness", "control_witness_custodian")
        and wit["streams_file"] is not None
        and wit["sends_file"] is not None
        and wit["custodian_id"] is not None
        and wit["observation_id"] is not None
        and wit["cutoff_ts"] is not None
    ):
        ctrl_keys = (
            "schema_version",
            "witness_kind",
            "custodian_id",
            "experiment_id",
            "batch_id",
            "observation_id",
            "executor_repo",
            "witness_ref",
            "cutoff_ts",
            "observed_dispatches",
            "stream_directory",
            "zero_call_cells",
            "streams_file",
            "sends_file",
        )
        ctrl_body = {k: wit_raw[k] for k in ctrl_keys if k in wit_raw}
        if "zero_call_cells" not in ctrl_body:
            ctrl_body["zero_call_cells"] = []
        canon_ctrl = audit_common.canonical_json_bytes(ctrl_body)
        body_digests.extend(
            (
                audit_common.sha256_bytes(canon_ctrl + b"\n"),
                audit_common.sha256_bytes(canon_ctrl),
            )
        )
    if (
        wit["executor_repo"] == "bot"
        and wit["witness_kind"] == "bot_witness_custodian"
    ):
        c_att = wit["custodian_attestations"]
        att_sha = wit["attestations_sha256"]
        bot_req_ok = (
            wit["streams_sha256"] is not None
            and wit["sends_sha256"] is not None
            and wit["has_sends"]
            and wit["custodian_id"] is not None
            and wit["observation_id"] is not None
            and wit["cutoff_ts"] is not None
            and att_sha is not None
            and c_att is not None
        )
        if bot_req_ok:
            raw_catt = wit_raw["custodian_attestations"]
            canon_att = audit_common.canonical_json_bytes(raw_catt)
            att_digs = {
                audit_common.sha256_bytes(canon_att + b"\n"),
                audit_common.sha256_bytes(canon_att),
            }
            att_ok = True
            if att_sha not in att_digs:
                att_ok = False
                reasons.append(
                    _make_reason(
                        "witness_digest_mismatch",
                        "witness.attestations_sha256",
                        "witness",
                        wref,
                    )
                )
            for afld, exp_val in (
                ("executor_repo", "bot"),
                ("experiment_id", wit["experiment_id"]),
                ("batch_id", wit["batch_id"]),
                ("observation_id", wit["observation_id"]),
                ("witness_ref", wref),
                ("custodian_id", wit["custodian_id"]),
                ("custodian_kind", wit["source_origin"]),
                ("cutoff_ts", wit["cutoff_ts"]),
                ("witness_manifest_sha256", manifest_witness_sha),
                ("streams_sha256", wit["streams_sha256"]),
                ("sends_sha256", wit["sends_sha256"]),
            ):
                if c_att[afld] != exp_val:
                    att_ok = False
                    reasons.append(
                        _make_reason(
                            "witness_digest_mismatch",
                            f"witness.custodian_attestations.{afld}",
                            "witness",
                            wref,
                        )
                    )
            verified_zero_all: set[str] = set()
            verified_zero_tool: set[str] = set()
            for ca_item in c_att["cell_attestations"]:
                if ca_item["verified"] is not True or ca_item["reasons"]:
                    reasons.append(
                        _make_reason(
                            "unclear_boundary",
                            "witness.cell_attestations",
                            "witness",
                            wref,
                        )
                    )
                else:
                    if ca_item["zero_call"] is True:
                        verified_zero_all.add(ca_item["cell_id"])
                        verified_zero_tool.add(ca_item["cell_id"])
                    elif ca_item["zero_tool_call"] is True:
                        verified_zero_tool.add(ca_item["cell_id"])
            if c_att["zero_call_cells"] != verified_zero_all:
                att_ok = False
                reasons.append(
                    _make_reason(
                        "witness_digest_mismatch",
                        "witness.custodian_attestations.zero_call_cells",
                        "witness",
                        wref,
                    )
                )
            if wit["zero_call_cells"] != verified_zero_tool:
                att_ok = False
                reasons.append(
                    _make_reason(
                        "witness_digest_mismatch",
                        "witness.zero_call_cells",
                        "witness",
                        wref,
                    )
                )
            if att_ok:
                bot_core = {k: wit_raw[k] for k in _WITNESS_REQUIRED_KEYS}
                canon_core = audit_common.canonical_json_bytes(bot_core)
                body_digests.extend(
                    (
                        audit_common.sha256_bytes(canon_core + b"\n"),
                        audit_common.sha256_bytes(canon_core),
                    )
                )
    if manifest_witness_sha not in body_digests:
        reasons.append(
            _make_reason(
                "witness_digest_mismatch",
                "manifest.witness_manifest_sha256",
                "witness",
                wref,
            )
        )
    w_sha = wit["witness_manifest_sha256"]
    if w_sha is not None and (
        w_sha != manifest_witness_sha or w_sha not in body_digests
    ):
        reasons.append(
            _make_reason(
                "witness_digest_mismatch",
                "witness.witness_manifest_sha256",
                "witness",
                wref,
            )
        )

    # Verify sub-file hashes/lengths whenever declared on witness
    if wit["streams_file"] is not None or wit["streams_sha256"] is not None:
        s_cands = _streams_byte_candidates(wit, wit_raw)
        s_pairs = {
            (len(b), audit_common.sha256_bytes(b)) for b in s_cands
        }
        s_shas = {p[1] for p in s_pairs}
        if wit["streams_file"] is not None:
            sf = wit["streams_file"]
            if (sf["byte_length"], sf["sha256"]) not in s_pairs:
                reasons.append(
                    _make_reason(
                        "witness_digest_mismatch",
                        "witness.streams_file",
                        "witness",
                        wref,
                    )
                )
        if (
            wit["streams_sha256"] is not None
            and wit["streams_sha256"] not in s_shas
        ):
            reasons.append(
                _make_reason(
                    "witness_digest_mismatch",
                    "witness.streams_sha256",
                    "witness",
                    wref,
                )
            )

    if wit["sends_file"] is not None or wit["sends_sha256"] is not None:
        if not wit["has_sends"]:
            reasons.append(
                _make_reason(
                    "witness_digest_mismatch",
                    "witness.sends",
                    "witness",
                    wref,
                )
            )
        else:
            raw_sends = wit_raw["sends"]
            d_bytes = c5_digests.canonical_jsonl_bytes(raw_sends)
            d_sha = audit_common.sha256_bytes(d_bytes)
            if wit["sends_file"] is not None:
                df = wit["sends_file"]
                if (
                    df["row_count"] != len(raw_sends)
                    or df["byte_length"] != len(d_bytes)
                    or df["sha256"] != d_sha
                ):
                    reasons.append(
                        _make_reason(
                            "witness_digest_mismatch",
                            "witness.sends_file",
                            "witness",
                            wref,
                        )
                    )
            if (
                wit["sends_sha256"] is not None
                and wit["sends_sha256"] != d_sha
            ):
                reasons.append(
                    _make_reason(
                        "witness_digest_mismatch",
                        "witness.sends_sha256",
                        "witness",
                        wref,
                    )
                )

    if wit["boundary_clear"] is not True:
        reasons.append(
            _make_reason(
                "unclear_boundary", "witness.boundary_clear", "witness", wref
            )
        )
    if wit["boundary_status"] != "closed":
        reasons.append(
            _make_reason(
                "unclear_boundary", "witness.boundary_status", "witness", wref
            )
        )
    if wit["unverified_boundaries"]:
        reasons.append(
            _make_reason(
                "unclear_boundary",
                "witness.unverified_boundaries",
                "witness",
                wref,
            )
        )

    return len(reasons) == 0, reasons


def _stream_label(skey: tuple[str, str, str]) -> str:
    return f"{skey[0]}:{skey[1]}:{skey[2]}"


def _reconcile_streams_and_dispatches(
    *,
    experiment_id: str,
    executor_repo: str,
    batch_id: str,
    cutoff_ts: str,
    cell_ids: list[str],
    pack_streams: dict[tuple[str, str, str], int],
    pack_attempts: list[dict[str, Any]],
    wit: dict[str, Any],
    witness_verified: bool,
    require_contiguous_witness_seqs: bool = False,
    revision_note_deltas: Mapping[tuple[str, str, str], int] | None = None,
) -> dict[str, Any]:
    """Bidirectionally reconcile streams, watermarks, sends, & attempts."""
    cutoff_dt = _ts_dt(cutoff_ts)
    cell_set = set(cell_ids)
    batch_reasons: list[dict[str, Any]] = []
    cell_reasons: dict[str, list[dict[str, Any]]] = {
        cid: [] for cid in cell_ids
    }
    isolated_cells: set[str] = set()
    isolated_dispatches: set[str] = set()
    budget_unverified_cells: set[str] = set()
    global_budget_unverified = not witness_verified
    global_isolated = False

    def _add_reason(
        code: str,
        path: str,
        obj_kind: str,
        obj_id: str | None,
        *,
        cell_id: str | None = None,
        extra_cells: Sequence[str] = (),
        unverified_budget: bool = False,
        isolate: bool = False,
    ) -> None:
        nonlocal global_budget_unverified, global_isolated
        r = _make_reason(code, path, obj_kind, obj_id)
        batch_reasons.append(r)
        targets = []
        if cell_id is not None and cell_id in cell_reasons:
            targets.append(cell_id)
        for ec in extra_cells:
            if ec in cell_reasons and ec not in targets:
                targets.append(ec)
        if targets:
            for tcid in targets:
                cell_reasons[tcid].append(r)
                if unverified_budget:
                    budget_unverified_cells.add(tcid)
                if isolate:
                    isolated_cells.add(tcid)
        else:
            if unverified_budget:
                global_budget_unverified = True
            if isolate:
                global_isolated = True

    # 1. Stream directory & watermark reconciliation
    wit_streams: dict[tuple[str, str, str], dict[str, Any]] = {}
    wit_stream_owners: dict[tuple[str, str], set[str]] = {}
    for entry in wit["stream_directory"]:
        idx = entry["index"]
        cid = entry["cell_id"]
        pid = entry["producer_id"]
        sid = entry["stream_id"]
        skey = (cid, pid, sid)
        spath = f"witness.stream_directory[{idx}]"
        wit_streams[skey] = entry
        ps = (pid, sid)
        prev_owners = wit_stream_owners.setdefault(ps, set())
        other_owners = sorted(o for o in prev_owners if o != cid)
        if other_owners:
            _add_reason(
                "cross_cell_stream",
                f"{spath}.stream_id",
                "stream",
                _stream_label(skey),
                cell_id=cid,
                extra_cells=other_owners,
                unverified_budget=True,
                isolate=True,
            )
        prev_owners.add(cid)

        if cid not in cell_set:
            _add_reason(
                "unknown_stream_cell",
                f"{spath}.cell_id",
                "stream",
                _stream_label(skey),
                unverified_budget=True,
                isolate=True,
            )
        if entry["registered_before_first_send"] is False:
            _add_reason(
                "unregistered_dynamic_stream",
                f"{spath}.registered_before_first_send",
                "stream",
                _stream_label(skey),
                cell_id=cid,
                unverified_budget=True,
            )
        if entry["closed"] is False:
            _add_reason(
                "unclear_boundary",
                f"{spath}.closed",
                "stream",
                _stream_label(skey),
                cell_id=cid,
                unverified_budget=True,
            )
        if entry["registered_ts"] is not None and (
            _ts_dt(entry["registered_ts"]) > cutoff_dt
        ):
            _add_reason(
                "post_cutoff_activity",
                f"{spath}.registered_ts",
                "stream",
                _stream_label(skey),
                cell_id=cid,
                unverified_budget=True,
            )

    missing_streams: list[str] = []
    unregistered_streams: list[str] = []
    stream_ledger: dict[str, dict[str, Any]] = {}
    all_stream_keys = sorted(set(pack_streams) | set(wit_streams))
    for skey in all_stream_keys:
        cid, pid, sid = skey
        lbl = _stream_label(skey)
        p_seq = pack_streams.get(skey)
        w_ent = wit_streams.get(skey)
        w_seq = None if w_ent is None else w_ent["last_seq"]
        if p_seq is None and w_ent is not None:
            missing_streams.append(lbl)
            _add_reason(
                "omitted_stream",
                f"witness.stream_directory[{w_ent['index']}]",
                "stream",
                lbl,
                cell_id=cid,
                unverified_budget=True,
            )
            status = "omitted_in_delivery"
        elif w_ent is None and p_seq is not None:
            unregistered_streams.append(lbl)
            _add_reason(
                "unregistered_stream",
                "manifest.stream_watermarks",
                "stream",
                lbl,
                cell_id=cid,
                unverified_budget=True,
            )
            status = "unregistered_in_witness"
        elif p_seq != w_seq:
            note_delta = (
                0
                if revision_note_deltas is None
                else int(revision_note_deltas.get(skey, 0))
            )
            if (
                p_seq is not None
                and w_seq is not None
                and p_seq > w_seq
                and (p_seq - w_seq) <= note_delta
            ):
                status = "matched"
            else:
                _add_reason(
                    "stream_watermark_mismatch",
                    f"witness.stream_directory[{w_ent['index']}].last_seq",
                    "stream",
                    lbl,
                    cell_id=cid,
                    unverified_budget=True,
                )
                status = "watermark_mismatch"
        else:
            status = "matched"
        stream_ledger[lbl] = {
            "cell_id": cid,
            "producer_id": pid,
            "stream_id": sid,
            "delivery_last_seq": p_seq,
            "witness_last_seq": w_seq,
            "status": status,
        }

    # 2. Index pack attempts by dispatch_id and check cutoff on start & end
    pack_by_disp: dict[str, dict[str, Any]] = {}
    for att in pack_attempts:
        did = att["dispatch_id"]
        pack_by_disp[did] = att
        if _ts_dt(att["started_ts"]) > cutoff_dt:
            _add_reason(
                "post_cutoff_activity",
                f"{att['path']}.started_ts",
                "attempt",
                did,
                cell_id=att["cell_id"],
                unverified_budget=True,
            )
        end_ts = att.get("ended_ts")
        end_field = att.get("ended_field", "finished_ts")
        if end_ts is not None and _ts_dt(end_ts) > cutoff_dt:
            _add_reason(
                "post_cutoff_activity",
                f"{att['path']}.{end_field}",
                "attempt",
                did,
                cell_id=att["cell_id"],
                unverified_budget=True,
            )

    # 3. Group witness sends by dispatch_id with full-set mirror consistency
    wit_groups: dict[str, list[dict[str, Any]]] = {}
    for s in wit["sends"]:
        wit_groups.setdefault(s["dispatch_id"], []).append(s)

    obs_set = set(wit["observed_dispatches"])
    if wit["has_sends"]:
        if obs_set != set(wit_groups):
            _add_reason(
                "witness_dispatch_mismatch",
                "witness.observed_dispatches",
                "witness",
                wit["witness_ref"],
                unverified_budget=True,
            )
    elif obs_set:
        _add_reason(
            "missing_witness_send_ledger",
            "witness.sends",
            "witness",
            wit["witness_ref"],
            unverified_budget=True,
        )

    wit_dedup: dict[str, dict[str, Any]] = {}
    deduplicated_dispatches: list[str] = []
    allowed_bounds = wit["allowed_egress_boundaries"]
    stream_disp_seqs: dict[tuple[str, str, str], dict[int, set[str]]] = {}

    for did in sorted(wit_groups):
        obs_rows = wit_groups[did]
        owner_conflict = False
        settle_conflict = False
        involved_cells = sorted(
            {r["cell_id"] for r in obs_rows if r["cell_id"] in cell_set}
        )

        for row in obs_rows:
            rpath = f"witness.sends[{row['index']}]"
            rcid = row["cell_id"]
            if row["experiment_id"] != experiment_id:
                owner_conflict = True
                _add_reason(
                    "dispatch_owner_conflict",
                    f"{rpath}.experiment_id",
                    "dispatch",
                    did,
                    cell_id=rcid,
                    extra_cells=involved_cells,
                    unverified_budget=True,
                    isolate=True,
                )
            if (
                row["executor_repo"] is None
                or row["executor_repo"] != executor_repo
            ):
                owner_conflict = True
                _add_reason(
                    "dispatch_owner_conflict",
                    f"{rpath}.executor_repo",
                    "dispatch",
                    did,
                    cell_id=rcid,
                    extra_cells=involved_cells,
                    unverified_budget=True,
                    isolate=True,
                )
            if row["batch_id"] != batch_id:
                owner_conflict = True
                _add_reason(
                    "dispatch_owner_conflict",
                    f"{rpath}.batch_id",
                    "dispatch",
                    did,
                    cell_id=rcid,
                    extra_cells=involved_cells,
                    unverified_budget=True,
                    isolate=True,
                )
            if rcid not in cell_set:
                owner_conflict = True
                _add_reason(
                    "dispatch_owner_conflict",
                    f"{rpath}.cell_id",
                    "dispatch",
                    did,
                    extra_cells=involved_cells,
                    unverified_budget=True,
                    isolate=True,
                )
            if row["ts"] is not None and _ts_dt(row["ts"]) > cutoff_dt:
                _add_reason(
                    "post_cutoff_activity",
                    f"{rpath}.ts",
                    "dispatch",
                    did,
                    cell_id=rcid,
                    unverified_budget=True,
                )
            if row["pre_reserved"] is False:
                _add_reason(
                    "unreserved_dispatch",
                    f"{rpath}.pre_reserved",
                    "dispatch",
                    did,
                    cell_id=rcid,
                    unverified_budget=True,
                )
            if (
                allowed_bounds is not None
                and row["egress_boundary"] is not None
                and row["egress_boundary"] not in allowed_bounds
            ):
                _add_reason(
                    "unauthorized_egress_boundary",
                    f"{rpath}.egress_boundary",
                    "dispatch",
                    did,
                    cell_id=rcid,
                    unverified_budget=True,
                )
            if row["producer_id"] is not None and row["stream_id"] is not None:
                skey = (rcid, row["producer_id"], row["stream_id"])
                w_st = wit_streams.get(skey)
                if w_st is None:
                    _add_reason(
                        "unregistered_stream",
                        f"{rpath}.stream_id",
                        "dispatch",
                        did,
                        cell_id=rcid,
                        unverified_budget=True,
                    )
                elif row["seq"] is not None:
                    if row["seq"] > w_st["last_seq"]:
                        _add_reason(
                            "stream_seq_out_of_range",
                            f"{rpath}.seq",
                            "dispatch",
                            did,
                            cell_id=rcid,
                            unverified_budget=True,
                        )
                    stream_disp_seqs.setdefault(skey, {}).setdefault(
                        row["seq"], set()
                    ).add(did)
                elif w_st["last_seq"] == 0:
                    _add_reason(
                        "stream_seq_out_of_range",
                        f"{rpath}.stream_id",
                        "dispatch",
                        did,
                        cell_id=rcid,
                        unverified_budget=True,
                    )
            elif (
                row["producer_id"] is not None
                or row["stream_id"] is not None
                or row["seq"] is not None
            ):
                _add_reason(
                    "unregistered_stream",
                    f"{rpath}.stream_id",
                    "dispatch",
                    did,
                    cell_id=rcid,
                    unverified_budget=True,
                )

        # Merge all non-null values across ALL mirrored observations
        merged = dict(obs_rows[0])
        for field in _MIRROR_OWNER_FIELDS:
            non_null = [
                (r["index"], r[field])
                for r in obs_rows
                if r[field] is not None
            ]
            distinct = {val for _, val in non_null}
            if len(distinct) > 1:
                owner_conflict = True
                bad_idx = next(
                    i for i, v in non_null[1:] if v != non_null[0][1]
                )
                _add_reason(
                    "dispatch_owner_conflict",
                    f"witness.sends[{bad_idx}].{field}",
                    "dispatch",
                    did,
                    extra_cells=involved_cells,
                    unverified_budget=True,
                    isolate=True,
                )
            elif len(distinct) == 1:
                merged[field] = non_null[0][1]

        for field in _MIRROR_SETTLE_FIELDS:
            non_null = [
                (r["index"], r[field])
                for r in obs_rows
                if r[field] is not None
            ]
            distinct = {val for _, val in non_null}
            if len(distinct) > 1:
                settle_conflict = True
                bad_idx = next(
                    i for i, v in non_null[1:] if v != non_null[0][1]
                )
                _add_reason(
                    "settlement_conflict",
                    f"witness.sends[{bad_idx}].{field}",
                    "dispatch",
                    did,
                    extra_cells=involved_cells,
                    unverified_budget=True,
                    isolate=True,
                )
            elif len(distinct) == 1:
                merged[field] = non_null[0][1]

        if owner_conflict or settle_conflict:
            isolated_dispatches.add(did)
        elif len(obs_rows) > 1:
            deduplicated_dispatches.append(did)

        wit_dedup[did] = {
            "row": merged,
            "observation_count": len(obs_rows),
            "owner_conflict": owner_conflict,
            "settle_conflict": settle_conflict,
            "settled_false": any(r["settled"] is False for r in obs_rows),
            "any_counts_tool": any(
                r["counts_against_tool_budget"] for r in obs_rows
            ),
            "any_confirmed_sent": any(
                r["counts_against_tool_budget"]
                and r["dispatch_confirmation"] == "confirmed_sent"
                for r in obs_rows
            ),
        }

    # Check per-stream seq uniqueness across distinct dispatch_ids & contiguity
    for skey, seq_map in sorted(stream_disp_seqs.items()):
        cid = skey[0]
        lbl = _stream_label(skey)
        for seq_no, dids in sorted(seq_map.items()):
            if len(dids) > 1:
                for d_conf in sorted(dids):
                    isolated_dispatches.add(d_conf)
                _add_reason(
                    "stream_seq_conflict",
                    f"witness.stream_directory[{wit_streams[skey]['index']}]"
                    ".last_seq",
                    "stream",
                    lbl,
                    cell_id=cid,
                    unverified_budget=True,
                    isolate=True,
                )
    if require_contiguous_witness_seqs and wit["has_sends"]:
        for skey, w_ent in sorted(wit_streams.items()):
            cid = skey[0]
            last_seq = w_ent["last_seq"]
            observed_seqs = sorted(stream_disp_seqs.get(skey, {}).keys())
            if observed_seqs != list(range(1, last_seq + 1)):
                _add_reason(
                    "witness_stream_seq_gap",
                    f"witness.stream_directory[{w_ent['index']}].last_seq",
                    "stream",
                    _stream_label(skey),
                    cell_id=cid,
                    unverified_budget=True,
                )

    # 4. External cross-batch dispatch ownership check
    for ext in wit["external_dispatches"]:
        did = ext["dispatch_id"]
        in_local = did in pack_by_disp or did in wit_dedup or did in obs_set
        if not in_local:
            continue
        local_cid = (
            pack_by_disp[did]["cell_id"]
            if did in pack_by_disp
            else (
                wit_dedup[did]["row"]["cell_id"]
                if did in wit_dedup
                else None
            )
        )
        same_owner = (
            ext["experiment_id"] == experiment_id
            and ext["executor_repo"] == executor_repo
            and ext["batch_id"] == batch_id
            and local_cid is not None
            and ext["cell_id"] == local_cid
        )
        if not same_owner:
            isolated_dispatches.add(did)
            _add_reason(
                "cross_batch_dispatch_conflict",
                f"witness.external_dispatches[{ext['index']}].dispatch_id",
                "dispatch",
                did,
                cell_id=local_cid,
                extra_cells=(ext["cell_id"],),
                unverified_budget=True,
                isolate=True,
            )

    # 5. Bidirectional join: pack attempts <-> witness dispatches
    all_disps = sorted(set(pack_by_disp) | set(wit_dedup) | obs_set)
    missing_dispatches: list[str] = []
    unwitnessed_dispatches: list[str] = []
    dispatch_ledger: dict[str, dict[str, Any]] = {}

    for did in all_disps:
        p_att = pack_by_disp.get(did)
        w_grp = wit_dedup.get(did)
        w_row = None if w_grp is None else w_grp["row"]
        disp_isolated = did in isolated_dispatches

        if p_att is not None and w_row is None and did not in obs_set:
            unwitnessed_dispatches.append(did)
            _add_reason(
                "unwitnessed_dispatch",
                f"{p_att['path']}.dispatch_id",
                "dispatch",
                did,
                cell_id=p_att["cell_id"],
                unverified_budget=True,
            )
            status = "unwitnessed_in_witness"
        elif p_att is None and (w_row is not None or did in obs_set):
            missing_dispatches.append(did)
            cid = None if w_row is None else w_row["cell_id"]
            wpath = (
                f"witness.sends[{w_row['index']}]"
                if w_row is not None
                else "witness.observed_dispatches"
            )
            _add_reason(
                "omitted_dispatch",
                wpath,
                "dispatch",
                did,
                cell_id=cid,
                unverified_budget=True,
            )
            status = "omitted_in_delivery"
        elif p_att is not None and w_row is not None:
            owner_checks = (
                ("cell_id", p_att["cell_id"] == w_row["cell_id"]),
                ("call_id", p_att["call_id"] == w_row["call_id"]),
                ("attempt_no", p_att["attempt_no"] == w_row["attempt_no"]),
                (
                    "run_id",
                    w_row["run_id"] is None
                    or p_att["run_id"] is None
                    or p_att["run_id"] == w_row["run_id"],
                ),
                (
                    "turn_id",
                    w_row["turn_id"] is None
                    or p_att["turn_id"] is None
                    or p_att["turn_id"] == w_row["turn_id"],
                ),
                (
                    "turn_seq",
                    w_row["turn_seq"] is None
                    or p_att["turn_seq"] is None
                    or p_att["turn_seq"] == w_row["turn_seq"],
                ),
                (
                    "parent_call_id",
                    w_row["parent_call_id"] is None
                    or p_att.get("parent_call_id") is None
                    or p_att.get("parent_call_id") == w_row["parent_call_id"],
                ),
            )
            for fname, ok in owner_checks:
                if not ok:
                    disp_isolated = True
                    isolated_dispatches.add(did)
                    _add_reason(
                        "dispatch_owner_conflict",
                        f"{p_att['path']}.{fname}",
                        "dispatch",
                        did,
                        cell_id=p_att["cell_id"],
                        extra_cells=(w_row["cell_id"],),
                        unverified_budget=True,
                        isolate=True,
                    )

            settle_checks = (
                (
                    "call_category",
                    p_att["call_category"] == w_row["call_category"],
                ),
                (
                    "counts_against_tool_budget",
                    p_att["counts_against_tool_budget"]
                    == w_row["counts_against_tool_budget"],
                ),
                (
                    "dispatch_confirmation",
                    p_att["dispatch_confirmation"]
                    == w_row["dispatch_confirmation"],
                ),
                ("outcome", p_att["outcome"] == w_row["outcome"]),
                (
                    "request_digest",
                    w_row["request_digest"] is None
                    or p_att.get("request_digest") is None
                    or p_att.get("request_digest") == w_row["request_digest"],
                ),
                (
                    "response_digest",
                    w_row["response_digest"] is None
                    or p_att.get("response_digest") is None
                    or p_att.get("response_digest")
                    == w_row["response_digest"],
                ),
            )
            for fname, ok in settle_checks:
                if not ok:
                    disp_isolated = True
                    isolated_dispatches.add(did)
                    _add_reason(
                        "settlement_conflict",
                        f"{p_att['path']}.{fname}",
                        "dispatch",
                        did,
                        cell_id=p_att["cell_id"],
                        extra_cells=(w_row["cell_id"],),
                        unverified_budget=True,
                        isolate=True,
                    )
            status = "isolated" if disp_isolated else "matched"
        else:
            status = "observed_id_only"

        p_counts = (
            False
            if p_att is None
            else bool(p_att["counts_against_tool_budget"])
        )
        w_counts = (
            False
            if w_grp is None
            else bool(
                w_grp["any_counts_tool"]
                or w_grp["row"]["counts_against_tool_budget"]
            )
        )
        counts_tool = (
            (p_counts or w_counts)
            if (p_att is not None or w_grp is not None)
            else True
        )
        conf_p = None if p_att is None else p_att["dispatch_confirmation"]
        conf_w = None if w_row is None else w_row["dispatch_confirmation"]
        out_p = None if p_att is None else p_att["outcome"]
        out_w = None if w_row is None else w_row["outcome"]

        confirmed_by_witness = bool(
            w_grp is not None
            and (
                w_grp["any_confirmed_sent"]
                or (w_counts and conf_w == "confirmed_sent")
            )
        )
        confirmed_by_pack = bool(p_counts and conf_p == "confirmed_sent")
        lower_bound_unit = (
            1 if (confirmed_by_witness or confirmed_by_pack) else 0
        )

        is_pending = (
            counts_tool
            and not confirmed_by_witness
            and (
                conf_p in {"reserved_unconfirmed", "send_unknown"}
                or conf_w in {"reserved_unconfirmed", "send_unknown"}
                or (w_grp is not None and w_grp["settled_false"])
            )
        )
        is_confirmed_sent = (
            counts_tool
            and not is_pending
            and (confirmed_by_witness or confirmed_by_pack)
        )
        is_failed = (
            out_p in _FAILED_OUTCOMES or out_w in _FAILED_OUTCOMES
        )
        owner_cell = (
            p_att["cell_id"]
            if p_att is not None
            else (w_row["cell_id"] if w_row is not None else None)
        )
        if is_pending:
            _add_reason(
                "unresolved_pending_dispatch",
                (
                    f"{p_att['path']}.dispatch_confirmation"
                    if p_att is not None
                    else f"witness.sends[{w_row['index']}]"
                ),
                "dispatch",
                did,
                cell_id=owner_cell,
                unverified_budget=True,
            )

        dispatch_ledger[did] = {
            "dispatch_id": did,
            "experiment_id": experiment_id,
            "executor_repo": executor_repo,
            "cell_id": owner_cell,
            "turn_id": (
                p_att["turn_id"]
                if (p_att is not None and p_att["turn_id"] is not None)
                else (None if w_row is None else w_row["turn_id"])
            ),
            "turn_seq": (
                p_att["turn_seq"]
                if (p_att is not None and p_att["turn_seq"] is not None)
                else (None if w_row is None else w_row["turn_seq"])
            ),
            "call_id": (
                p_att["call_id"]
                if p_att is not None
                else (None if w_row is None else w_row["call_id"])
            ),
            "attempt_no": (
                p_att["attempt_no"]
                if p_att is not None
                else (None if w_row is None else w_row["attempt_no"])
            ),
            "call_category": (
                p_att["call_category"]
                if p_att is not None
                else (None if w_row is None else w_row["call_category"])
            ),
            "counts_against_tool_budget": counts_tool,
            "delivery_confirmation": conf_p,
            "witness_confirmation": conf_w,
            "delivery_outcome": out_p,
            "witness_outcome": out_w,
            "witness_observations": (
                0 if w_grp is None else w_grp["observation_count"]
            ),
            "charged": 1 if is_confirmed_sent else 0,
            "pending": 1 if is_pending else 0,
            "lower_bound": lower_bound_unit,
            "known_failure": is_failed,
            "isolated": disp_isolated,
            "status": status,
        }

    # 6. Zero-call proofs per cell (invalid zero_call_proof overrides list)
    zero_call_set = set(wit["zero_call_cells"])
    invalid_zero_cells: set[str] = set()
    for cid, zp in wit["zero_call_proofs"].items():
        if zp["verified"] is True and zp["cutoff_ts"] == cutoff_ts:
            zero_call_set.add(cid)
        else:
            invalid_zero_cells.add(cid)
            zero_call_set.discard(cid)
            _add_reason(
                "invalid_zero_call_proof",
                f"witness.zero_call_proofs[{zp['index']}]",
                "cell",
                cid,
                cell_id=cid,
                unverified_budget=True,
            )
            if cid in wit["zero_call_cells"]:
                _add_reason(
                    "zero_call_conflict",
                    f"witness.zero_call_proofs[{zp['index']}]",
                    "cell",
                    cid,
                    cell_id=cid,
                    unverified_budget=True,
                    isolate=True,
                )

    tool_disps_by_cell: dict[str, list[dict[str, Any]]] = {
        cid: [] for cid in cell_ids
    }
    for entry in dispatch_ledger.values():
        cid = entry["cell_id"]
        if cid in tool_disps_by_cell and entry["counts_against_tool_budget"]:
            tool_disps_by_cell[cid].append(entry)

    zero_verified: list[str] = []
    zero_unverified: list[str] = []
    zero_status_by_cell: dict[str, bool | None] = {}
    for cid in cell_ids:
        t_disps = tool_disps_by_cell[cid]
        has_tool_activity = any(
            d["charged"] > 0 or d["pending"] > 0 or d["lower_bound"] > 0
            for d in t_disps
        )
        if has_tool_activity:
            zero_status_by_cell[cid] = None
            if cid in zero_call_set:
                _add_reason(
                    "zero_call_conflict",
                    "witness.zero_call_cells",
                    "cell",
                    cid,
                    cell_id=cid,
                    unverified_budget=True,
                    isolate=True,
                )
        elif t_disps:
            # All tool dispatches for this cell are proved_unsent (0 wire send)
            all_proved_unsent = all(
                d["status"] == "matched"
                and not d["isolated"]
                and d["delivery_confirmation"] == "proved_unsent"
                and d["witness_confirmation"] == "proved_unsent"
                for d in t_disps
            )
            if (
                all_proved_unsent
                and witness_verified
                and cid not in invalid_zero_cells
            ):
                zero_status_by_cell[cid] = True
                zero_verified.append(cid)
            else:
                zero_status_by_cell[cid] = False
                zero_unverified.append(cid)
        else:
            if (
                cid in zero_call_set
                and cid not in invalid_zero_cells
                and witness_verified
            ):
                zero_status_by_cell[cid] = True
                zero_verified.append(cid)
            else:
                zero_status_by_cell[cid] = False
                zero_unverified.append(cid)
                if cid not in zero_call_set and cid not in invalid_zero_cells:
                    _add_reason(
                        "missing_zero_call_proof",
                        "witness.zero_call_cells",
                        "cell",
                        cid,
                        cell_id=cid,
                        unverified_budget=True,
                    )

    return {
        "batch_reasons": batch_reasons,
        "cell_reasons": cell_reasons,
        "isolated_cells": isolated_cells,
        "isolated_dispatches": isolated_dispatches,
        "budget_unverified_cells": budget_unverified_cells,
        "global_budget_unverified": global_budget_unverified,
        "global_isolated": global_isolated,
        "missing_streams": tuple(sorted(missing_streams)),
        "unregistered_streams": tuple(sorted(unregistered_streams)),
        "missing_dispatches": tuple(sorted(missing_dispatches)),
        "unwitnessed_dispatches": tuple(sorted(unwitnessed_dispatches)),
        "deduplicated_dispatches": tuple(sorted(deduplicated_dispatches)),
        "zero_call_verified_cells": tuple(sorted(zero_verified)),
        "zero_call_unverified_cells": tuple(sorted(zero_unverified)),
        "zero_status_by_cell": zero_status_by_cell,
        "dispatch_ledger": dispatch_ledger,
        "stream_ledger": stream_ledger,
    }


# ---------------------------------------------------------------------------
# Attestation validation & 4-tier evidence level helpers
# ---------------------------------------------------------------------------


def _evaluate_attestations(
    atts: list[dict[str, Any]],
    *,
    experiment_id: str,
    executor_repo: str,
    batch_id: str,
    observation_id: str,
    cutoff_ts: str,
    cell_set: set[str],
    run_keys: set[tuple[str, str]],
    producer_ids: set[str],
    holder_ref: str | None = None,
    stage_keys: set[tuple[str, str, str]] | None = None,
    work_unit_keys: set[tuple[str, str, str]] | None = None,
    attempt_keys: set[tuple[str, str, str]] | None = None,
    material_keys: set[tuple[str, str | None, str]] | None = None,
    output_keys: set[tuple[str, str, str]] | None = None,
    checkpoint_keys: set[tuple[str, str, str]] | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, list[dict[str, Any]]],
    set[tuple[str, str | None]],
]:
    cutoff_dt = _ts_dt(cutoff_ts)
    valid_atts: list[dict[str, Any]] = []
    batch_reasons: list[dict[str, Any]] = []
    cell_reasons: dict[str, list[dict[str, Any]]] = {
        cid: [] for cid in cell_set
    }
    revoked_targets: set[tuple[str, str | None]] = set()
    sk_set = stage_keys or set()
    wk_set = work_unit_keys or set()
    ak_set = attempt_keys or set()
    mk_set = material_keys or set()
    ok_set = output_keys or set()
    ck_set = checkpoint_keys or set()

    for att in atts:
        idx = att["index"]
        apath = f"attestations[{idx}]"
        cid = att["cell_id"]
        rid = att["run_id"]
        aid = att["attestation_id"]
        errors: list[dict[str, Any]] = []

        origin = att["source_origin"]
        if (
            not att["has_source_origin"]
            or origin is None
            or origin not in TRUSTED_ATTESTATION_ORIGINS
        ):
            errors.append(
                _make_reason(
                    "non_independent_attestation",
                    f"{apath}.source_origin",
                    "attestation",
                    aid,
                )
            )
        if att["self_signed"] is True:
            errors.append(
                _make_reason(
                    "non_independent_attestation",
                    f"{apath}.self_signed",
                    "attestation",
                    aid,
                )
            )
        if att["derived_from_exporter"] is True:
            errors.append(
                _make_reason(
                    "non_independent_attestation",
                    f"{apath}.derived_from_exporter",
                    "attestation",
                    aid,
                )
            )
        cust = att["custodian_id"]
        if (
            cust.lower() in _EXPORTER_SELF_IDS
            or cust in producer_ids
            or (holder_ref is not None and cust == holder_ref)
        ):
            errors.append(
                _make_reason(
                    "non_independent_attestation",
                    f"{apath}.custodian_id",
                    "attestation",
                    aid,
                )
            )
        if att["custodian_authorized"] is False:
            errors.append(
                _make_reason(
                    "unauthorized_custodian",
                    f"{apath}.custodian_authorized",
                    "attestation",
                    aid,
                )
            )
        if att["revoked"] is True:
            errors.append(
                _make_reason(
                    "attestation_revoked",
                    f"{apath}.revoked",
                    "attestation",
                    aid,
                )
            )
            if cid in cell_set:
                revoked_targets.add((cid, rid))

        iss_dt = _ts_dt(att["issued_ts"])
        exp_dt = _ts_dt(att["expires_ts"])
        if exp_dt <= iss_dt:
            errors.append(
                _make_reason(
                    "attestation_invalid_validity_window",
                    f"{apath}.expires_ts",
                    "attestation",
                    aid,
                )
            )
        if att["valid_from_ts"] is not None:
            vf_dt = _ts_dt(att["valid_from_ts"])
            if exp_dt <= vf_dt:
                errors.append(
                    _make_reason(
                        "attestation_invalid_validity_window",
                        f"{apath}.valid_from_ts",
                        "attestation",
                        aid,
                    )
                )
            if vf_dt > cutoff_dt:
                errors.append(
                    _make_reason(
                        "attestation_not_yet_valid",
                        f"{apath}.valid_from_ts",
                        "attestation",
                        aid,
                    )
                )
        if exp_dt <= cutoff_dt:
            errors.append(
                _make_reason(
                    "attestation_expired",
                    f"{apath}.expires_ts",
                    "attestation",
                    aid,
                )
            )
        if att["experiment_id"] != experiment_id:
            errors.append(
                _make_reason(
                    "attestation_scope_mismatch",
                    f"{apath}.experiment_id",
                    "attestation",
                    aid,
                )
            )
        if att["executor_repo"] != executor_repo:
            errors.append(
                _make_reason(
                    "attestation_scope_mismatch",
                    f"{apath}.executor_repo",
                    "attestation",
                    aid,
                )
            )
        if att["batch_id"] is not None and att["batch_id"] != batch_id:
            errors.append(
                _make_reason(
                    "attestation_scope_mismatch",
                    f"{apath}.batch_id",
                    "attestation",
                    aid,
                )
            )
        if (
            att["observation_id"] is not None
            and att["observation_id"] != observation_id
        ):
            errors.append(
                _make_reason(
                    "attestation_scope_mismatch",
                    f"{apath}.observation_id",
                    "attestation",
                    aid,
                )
            )
        if cid not in cell_set:
            errors.append(
                _make_reason(
                    "attestation_scope_mismatch",
                    f"{apath}.cell_id",
                    "attestation",
                    aid,
                )
            )
        elif rid is not None and (cid, rid) not in run_keys:
            errors.append(
                _make_reason(
                    "attestation_scope_mismatch",
                    f"{apath}.run_id",
                    "attestation",
                    aid,
                )
            )
        else:
            skind = att["subject_kind"]
            sid = att["subject_id"]
            if skind in _EXEC_LEVEL_SUBJECTS and rid is None:
                errors.append(
                    _make_reason(
                        "attestation_scope_mismatch",
                        f"{apath}.run_id",
                        "attestation",
                        aid,
                    )
                )
            if skind == "cell" and sid != cid:
                errors.append(
                    _make_reason(
                        "attestation_scope_mismatch",
                        f"{apath}.subject_id",
                        "attestation",
                        aid,
                    )
                )
            elif skind == "run" and (rid is None or sid != rid):
                errors.append(
                    _make_reason(
                        "attestation_scope_mismatch",
                        f"{apath}.subject_id",
                        "attestation",
                        aid,
                    )
                )
            elif skind == "stage" and (
                rid is None or (cid, rid, sid) not in sk_set
            ):
                errors.append(
                    _make_reason(
                        "attestation_scope_mismatch",
                        f"{apath}.subject_id",
                        "attestation",
                        aid,
                    )
                )
            elif skind == "work_unit" and (
                rid is None or (cid, rid, sid) not in wk_set
            ):
                errors.append(
                    _make_reason(
                        "attestation_scope_mismatch",
                        f"{apath}.subject_id",
                        "attestation",
                        aid,
                    )
                )
            elif skind == "attempt" and (
                rid is None or (cid, rid, sid) not in ak_set
            ):
                errors.append(
                    _make_reason(
                        "attestation_scope_mismatch",
                        f"{apath}.subject_id",
                        "attestation",
                        aid,
                    )
                )
            elif skind == "material":
                mat_ok = (
                    (cid, rid, sid) in mk_set
                    or (cid, None, sid) in mk_set
                    or (rid is not None and sid == rid)
                    or sid == cid
                    or (rid is not None and (cid, rid, sid) in wk_set)
                    or (rid is not None and (cid, rid, sid) in sk_set)
                )
                if not mat_ok:
                    errors.append(
                        _make_reason(
                            "attestation_scope_mismatch",
                            f"{apath}.subject_id",
                            "attestation",
                            aid,
                        )
                    )
            elif skind == "output":
                out_ok = rid is not None and (
                    sid == rid or (cid, rid, sid) in ok_set
                )
                if not out_ok:
                    errors.append(
                        _make_reason(
                            "attestation_scope_mismatch",
                            f"{apath}.subject_id",
                            "attestation",
                            aid,
                        )
                    )
            elif skind in {"deployment", "seed", "rerank"}:
                dim_ok = rid is not None and (
                    sid == rid
                    or (cid, rid, sid) in ak_set
                    or (cid, rid, sid) in sk_set
                )
                if not dim_ok:
                    errors.append(
                        _make_reason(
                            "attestation_scope_mismatch",
                            f"{apath}.subject_id",
                            "attestation",
                            aid,
                        )
                    )
            elif skind == "isolation":
                iso_ok = rid is not None and (
                    sid == rid or (cid, rid, sid) in sk_set
                )
                if not iso_ok:
                    errors.append(
                        _make_reason(
                            "attestation_scope_mismatch",
                            f"{apath}.subject_id",
                            "attestation",
                            aid,
                        )
                    )
            elif skind == "recovery":
                rec_ok = rid is not None and (
                    sid == rid
                    or (cid, rid, sid) in ck_set
                    or (cid, rid, sid) in wk_set
                )
                if not rec_ok:
                    errors.append(
                        _make_reason(
                            "attestation_scope_mismatch",
                            f"{apath}.subject_id",
                            "attestation",
                            aid,
                        )
                    )

            if att["stage_id"] is not None and (
                rid is None or (cid, rid, att["stage_id"]) not in sk_set
            ):
                errors.append(
                    _make_reason(
                        "attestation_scope_mismatch",
                        f"{apath}.stage_id",
                        "attestation",
                        aid,
                    )
                )
            if att["work_unit_id"] is not None and (
                rid is None or (cid, rid, att["work_unit_id"]) not in wk_set
            ):
                errors.append(
                    _make_reason(
                        "attestation_scope_mismatch",
                        f"{apath}.work_unit_id",
                        "attestation",
                        aid,
                    )
                )
            if att["dispatch_id"] is not None and (
                rid is None or (cid, rid, att["dispatch_id"]) not in ak_set
            ):
                errors.append(
                    _make_reason(
                        "attestation_scope_mismatch",
                        f"{apath}.dispatch_id",
                        "attestation",
                        aid,
                    )
                )
        if not att["digest_ok"]:
            errors.append(
                _make_reason(
                    "attestation_digest_mismatch",
                    f"{apath}.attestation_digest",
                    "attestation",
                    aid,
                )
            )

        if errors:
            batch_reasons.extend(errors)
            if cid in cell_reasons:
                cell_reasons[cid].extend(errors)
        else:
            valid_atts.append(att)

    return valid_atts, batch_reasons, cell_reasons, revoked_targets


def _level_rank(level: str) -> int:
    order = {
        "missing_material": 0,
        "digest_only": 1,
        "authorized_attestation": 2,
        "raw_recomputed": 3,
        "not_applicable": 4,
    }
    return order[level]


def _att_evidence_level(
    att: dict[str, Any], *, require_content_scope: bool
) -> str:
    method = att["verification_method"]
    scope = att["visible_scope"]
    if method == "digest_only" or scope in {"digest_only", "redacted"}:
        return "digest_only"
    if scope == "metadata_only":
        return "digest_only" if require_content_scope else (
            "authorized_attestation"
        )
    if method == "raw_recomputed":
        return "raw_recomputed"
    return "authorized_attestation"


def _best_level(levels: Sequence[str], *, default: str) -> str:
    if not levels:
        return default
    return max(levels, key=_level_rank)


def _worst_level(levels: Sequence[str], *, default: str) -> str:
    if not levels:
        return default
    return min(levels, key=_level_rank)


def _is_verified_level(level: str) -> bool:
    return level in {"raw_recomputed", "authorized_attestation"}


def _primary_disposition(
    *,
    progress_state: str,
    isolated: bool,
    budget: str,
    admitted: bool,
    observation_mode: str | None,
    evidence_levels: Mapping[str, str],
    reasons: Sequence[Mapping[str, Any]],
) -> str:
    if isolated:
        return "isolated"
    if progress_state == "not_run":
        return "not_run" if budget == "verified" else "unverified"
    if admitted:
        return "admitted_observed"
    if budget == "violated":
        return "budget_violated"
    if budget == "unverified":
        return "unverified"
    if observation_mode == "synthetic":
        return "synthetic_only"
    if any(lvl == "missing_material" for lvl in evidence_levels.values()):
        return "missing_evidence"
    if any(r["code"] == "non_attributable" for r in reasons):
        return "non_attributable"
    return "unverified"


def _make_receipt_key(
    *,
    experiment_id: str,
    executor_repo: str,
    observation_id: str,
    batch_id: str,
    batch_revision: int,
    cell_id: str,
    run_id: str | None,
    manifest_sha256: str,
    receipt_digest: str | None,
    config_digest: str | None,
    input_digest: str | None,
    output_digest: str | None,
    output_version: str | None,
    presentation_digest: str | None,
    witness_ref: str,
) -> dict[str, Any]:
    body = {
        "experiment_id": experiment_id,
        "executor_repo": executor_repo,
        "observation_id": observation_id,
        "batch_id": batch_id,
        "batch_revision": batch_revision,
        "cell_id": cell_id,
        "run_id": run_id,
        "manifest_sha256": manifest_sha256,
        "receipt_digest": receipt_digest,
        "config_digest": config_digest,
        "input_digest": input_digest,
        "output_digest": output_digest,
        "output_version": output_version,
        "presentation_digest": presentation_digest,
        "witness_ref": witness_ref,
    }
    return {
        **body,
        "receipt_key_digest": audit_common.canonical_json_digest(body),
    }


def _finalize_audit(
    *,
    source_kind: str,
    experiment_id: str,
    executor_repo: str,
    observation_id: str,
    batch_id: str,
    batch_revision: int,
    plan_digest: str,
    projection_digest: str | None,
    manifest_sha256: str,
    cutoff_ts: str,
    witness_ref: str,
    witness_verified: bool,
    witness_custodian_id: str | None,
    witness_source_origin: str | None,
    rec: dict[str, Any],
    dispositions: dict[str, dict[str, Any]],
    receipt_keys: dict[str, dict[str, Any]],
    all_reasons: list[dict[str, Any]],
    extra_isolated: bool,
) -> Audit:
    sorted_reasons = _dedup_reasons(all_reasons)
    isolated = (
        rec["global_isolated"]
        or extra_isolated
        or bool(rec["isolated_cells"])
        or bool(rec["isolated_dispatches"])
        or any(d["isolated"] for d in dispositions.values())
    )
    budget_violation = any(
        d["budget_violation"] for d in dispositions.values()
    )
    any_unverified_budget = (
        rec["global_budget_unverified"]
        or not witness_verified
        or isolated
        or any(d["budget"] == "unverified" for d in dispositions.values())
    )
    if any_unverified_budget:
        budget = "unverified"
    elif budget_violation or any(
        d["budget"] == "violated" for d in dispositions.values()
    ):
        budget = "violated"
    else:
        budget = "verified"

    charged = sum(d["charged"] for d in dispositions.values())
    pending = sum(d["pending"] for d in dispositions.values())
    lower_bound = sum(d["charged_lower_bound"] for d in dispositions.values())
    extra_failed = sum(
        1
        for d in rec["dispatch_ledger"].values()
        if d["known_failure"] and d["cell_id"] not in dispositions
    )
    known_failures = (
        sum(d["known_failures"] for d in dispositions.values()) + extra_failed
    )

    admitted = (
        witness_verified
        and not isolated
        and budget == "verified"
        and len(dispositions) > 0
        and all(d["admitted"] for d in dispositions.values())
    )

    sorted_disps = {k: dispositions[k] for k in sorted(dispositions)}
    sorted_rkeys = {k: receipt_keys[k] for k in sorted(receipt_keys)}
    sorted_dled = {
        k: rec["dispatch_ledger"][k] for k in sorted(rec["dispatch_ledger"])
    }
    sorted_sled = {
        k: rec["stream_ledger"][k] for k in sorted(rec["stream_ledger"])
    }
    iso_disps = tuple(sorted(rec["isolated_dispatches"]))

    digest_payload = {
        "schema_version": SCHEMA_VERSION,
        "audit_protocol_version": AUDIT_PROTOCOL_VERSION,
        "source_kind": source_kind,
        "experiment_id": experiment_id,
        "executor_repo": executor_repo,
        "observation_id": observation_id,
        "batch_id": batch_id,
        "batch_revision": batch_revision,
        "plan_digest": plan_digest,
        "projection_digest": projection_digest,
        "manifest_sha256": manifest_sha256,
        "cutoff_ts": cutoff_ts,
        "witness_ref": witness_ref,
        "witness_verified": witness_verified,
        "witness_custodian_id": witness_custodian_id,
        "witness_source_origin": witness_source_origin,
        "budget": budget,
        "admitted": admitted,
        "isolated": isolated,
        "charged": charged,
        "pending": pending,
        "charged_lower_bound": lower_bound,
        "known_failures": known_failures,
        "budget_violation": budget_violation,
        "missing_streams": list(rec["missing_streams"]),
        "unregistered_streams": list(rec["unregistered_streams"]),
        "missing_dispatches": list(rec["missing_dispatches"]),
        "unwitnessed_dispatches": list(rec["unwitnessed_dispatches"]),
        "isolated_dispatches": list(iso_disps),
        "deduplicated_dispatches": list(rec["deduplicated_dispatches"]),
        "zero_call_verified_cells": list(rec["zero_call_verified_cells"]),
        "zero_call_unverified_cells": list(rec["zero_call_unverified_cells"]),
        "dispositions": sorted_disps,
        "receipt_keys": sorted_rkeys,
        "dispatch_ledger": sorted_dled,
        "stream_ledger": sorted_sled,
        "reasons": sorted_reasons,
    }
    audit_digest = audit_common.canonical_json_digest(digest_payload)

    return Audit(
        schema_version=SCHEMA_VERSION,
        audit_protocol_version=AUDIT_PROTOCOL_VERSION,
        source_kind=source_kind,
        experiment_id=experiment_id,
        executor_repo=executor_repo,
        observation_id=observation_id,
        batch_id=batch_id,
        batch_revision=batch_revision,
        plan_digest=plan_digest,
        projection_digest=projection_digest,
        manifest_sha256=manifest_sha256,
        cutoff_ts=cutoff_ts,
        witness_ref=witness_ref,
        witness_verified=witness_verified,
        witness_custodian_id=witness_custodian_id,
        witness_source_origin=witness_source_origin,
        budget=budget,
        admitted=admitted,
        isolated=isolated,
        charged=charged,
        pending=pending,
        charged_lower_bound=lower_bound,
        known_failures=known_failures,
        budget_violation=budget_violation,
        missing_streams=rec["missing_streams"],
        unregistered_streams=rec["unregistered_streams"],
        missing_dispatches=rec["missing_dispatches"],
        unwitnessed_dispatches=rec["unwitnessed_dispatches"],
        isolated_dispatches=iso_disps,
        deduplicated_dispatches=rec["deduplicated_dispatches"],
        zero_call_verified_cells=rec["zero_call_verified_cells"],
        zero_call_unverified_cells=rec["zero_call_unverified_cells"],
        dispositions=_freeze(sorted_disps),
        receipt_keys=_freeze(sorted_rkeys),
        dispatch_ledger=_freeze(sorted_dled),
        stream_ledger=_freeze(sorted_sled),
        reasons=tuple(_freeze(r) for r in sorted_reasons),
        audit_digest=audit_digest,
    )


# ---------------------------------------------------------------------------
# Bot Pack Audit: Public API 1 (audit_batch)
# ---------------------------------------------------------------------------


def _audit_bot_events(
    pack: c5_reader.Pack,
    cutoff_ts: str,
    cell_reasons: dict[str, list[dict[str, Any]]],
    batch_reasons: list[dict[str, Any]],
    isolated_cells: set[str],
    isolated_dispatches: set[str],
    budget_unverified_cells: set[str],
) -> dict[str, Any]:
    cutoff_dt = _ts_dt(cutoff_ts)
    att_by_disp = {a["dispatch_id"]: a for a in pack.attempts}
    budget_evs: dict[str, list[tuple[int, Row]]] = {}
    hit_evs_by_run: dict[tuple[str, str], list[tuple[int, Row]]] = {}
    hit_evs_by_cell: dict[str, list[tuple[int, Row]]] = {}
    rec_evs_by_run: dict[tuple[str, str], list[tuple[int, Row]]] = {}
    drift_evs_by_run: dict[tuple[str, str], list[tuple[int, Row]]] = {}
    rerank_deg_by_run: dict[tuple[str, str], list[tuple[int, Row]]] = {}
    rec_evs_by_cell: dict[str, list[tuple[int, Row]]] = {}
    drift_evs_by_cell: dict[str, list[tuple[int, Row]]] = {}
    rerank_deg_by_cell: dict[str, list[tuple[int, Row]]] = {}

    for idx, ev in enumerate(pack.events):
        cid = ev["cell_id"]
        epath = f"events[{idx}]"
        if _ts_dt(ev["event_ts"]) > cutoff_dt:
            r = _make_reason(
                "post_cutoff_activity",
                f"{epath}.event_ts",
                "event",
                ev["event_id"],
            )
            batch_reasons.append(r)
            cell_reasons[cid].append(r)
            budget_unverified_cells.add(cid)

        etype = ev["event_type"]
        rid = ev["run_id"]
        if etype in {
            "budget_reserved",
            "dispatch_confirmed",
            "budget_settled",
            "budget_released",
        }:
            did = ev["dispatch_id"]
            if did is not None:
                budget_evs.setdefault(did, []).append((idx, ev))
        if etype in {"cache_hit", "dedup_hit"}:
            if rid is not None:
                hit_evs_by_run.setdefault((cid, rid), []).append((idx, ev))
            else:
                hit_evs_by_cell.setdefault(cid, []).append((idx, ev))
        if etype in {"handover", "resumed", "paused", "correction_note"}:
            if rid is not None:
                rec_evs_by_run.setdefault((cid, rid), []).append((idx, ev))
            else:
                rec_evs_by_cell.setdefault(cid, []).append((idx, ev))
        if etype == "drift_detected":
            if rid is not None:
                drift_evs_by_run.setdefault((cid, rid), []).append((idx, ev))
            else:
                drift_evs_by_cell.setdefault(cid, []).append((idx, ev))
        if etype == "rerank_degraded":
            if rid is not None:
                rerank_deg_by_run.setdefault((cid, rid), []).append((idx, ev))
            else:
                rerank_deg_by_cell.setdefault(cid, []).append((idx, ev))

    for did, ev_list in sorted(budget_evs.items()):
        att = att_by_disp.get(did)
        cid = ev_list[0][1]["cell_id"]
        settled_evs = [
            (i, e) for i, e in ev_list if e["event_type"] == "budget_settled"
        ]
        released_evs = [
            (i, e) for i, e in ev_list if e["event_type"] == "budget_released"
        ]
        reserved_evs = [
            (i, e) for i, e in ev_list if e["event_type"] == "budget_reserved"
        ]
        conf_evs = [
            (i, e)
            for i, e in ev_list
            if e["event_type"] == "dispatch_confirmed"
        ]

        if settled_evs and released_evs:
            r = _make_reason(
                "settlement_conflict",
                f"events[{released_evs[0][0]}].event_type",
                "dispatch",
                did,
            )
            batch_reasons.append(r)
            cell_reasons[cid].append(r)
            isolated_cells.add(cid)
            isolated_dispatches.add(did)
            budget_unverified_cells.add(cid)
        if len(settled_evs) > 1:
            r = _make_reason(
                "duplicate_settlement",
                f"events[{settled_evs[1][0]}].event_type",
                "dispatch",
                did,
            )
            batch_reasons.append(r)
            cell_reasons[cid].append(r)
            isolated_cells.add(cid)
            isolated_dispatches.add(did)
            budget_unverified_cells.add(cid)
        if len(released_evs) > 1:
            r = _make_reason(
                "duplicate_settlement",
                f"events[{released_evs[1][0]}].event_type",
                "dispatch",
                did,
            )
            batch_reasons.append(r)
            cell_reasons[cid].append(r)
            isolated_cells.add(cid)
            isolated_dispatches.add(did)
            budget_unverified_cells.add(cid)

        if att is not None:
            conf = att["dispatch_confirmation"]
            if conf == "confirmed_sent" and released_evs:
                r = _make_reason(
                    "settlement_conflict",
                    f"events[{released_evs[0][0]}].event_type",
                    "dispatch",
                    did,
                )
                batch_reasons.append(r)
                cell_reasons[cid].append(r)
                isolated_cells.add(cid)
                isolated_dispatches.add(did)
                budget_unverified_cells.add(cid)
            if conf == "proved_unsent" and (settled_evs or conf_evs):
                bad_idx = settled_evs[0][0] if settled_evs else conf_evs[0][0]
                r = _make_reason(
                    "settlement_conflict",
                    f"events[{bad_idx}].event_type",
                    "dispatch",
                    did,
                )
                batch_reasons.append(r)
                cell_reasons[cid].append(r)
                isolated_cells.add(cid)
                isolated_dispatches.add(did)
                budget_unverified_cells.add(cid)
            if conf in {"reserved_unconfirmed", "send_unknown"} and (
                settled_evs or released_evs or conf_evs
            ):
                first_bad = (
                    settled_evs[0][0]
                    if settled_evs
                    else (
                        released_evs[0][0]
                        if released_evs
                        else conf_evs[0][0]
                    )
                )
                r = _make_reason(
                    "settlement_conflict",
                    f"events[{first_bad}].event_type",
                    "dispatch",
                    did,
                )
                batch_reasons.append(r)
                cell_reasons[cid].append(r)
                isolated_cells.add(cid)
                isolated_dispatches.add(did)
                budget_unverified_cells.add(cid)

        for _, rev in reserved_evs:
            for l_idx, lev in (*conf_evs, *settled_evs, *released_evs):
                if (
                    rev["producer_id"] == lev["producer_id"]
                    and rev["stream_id"] == lev["stream_id"]
                    and rev["seq"] >= lev["seq"]
                ):
                    r = _make_reason(
                        "causal_order_violation",
                        f"events[{l_idx}].seq",
                        "dispatch",
                        did,
                    )
                    batch_reasons.append(r)
                    cell_reasons[cid].append(r)
                    budget_unverified_cells.add(cid)

        for _, cev in conf_evs:
            for s_idx, sev in settled_evs:
                if (
                    cev["producer_id"] == sev["producer_id"]
                    and cev["stream_id"] == sev["stream_id"]
                    and cev["seq"] >= sev["seq"]
                ):
                    r = _make_reason(
                        "causal_order_violation",
                        f"events[{s_idx}].seq",
                        "dispatch",
                        did,
                    )
                    batch_reasons.append(r)
                    cell_reasons[cid].append(r)
                    budget_unverified_cells.add(cid)

    return {
        "hit_by_run": hit_evs_by_run,
        "hit_by_cell": hit_evs_by_cell,
        "rec_by_run": rec_evs_by_run,
        "drift_by_run": drift_evs_by_run,
        "rerank_deg_by_run": rerank_deg_by_run,
        "rec_by_cell": rec_evs_by_cell,
        "drift_by_cell": drift_evs_by_cell,
        "rerank_deg_by_cell": rerank_deg_by_cell,
    }


def _audit_bot_run(
    *,
    run_idx: int,
    run: Row,
    sc: Row,
    parent_turn: tuple[int, Row] | None,
    stages: list[tuple[int, Row]],
    work_units: list[tuple[int, Row]],
    attempts: list[tuple[int, Row]],
    hit_events: list[tuple[int, Row]],
    rec_events: list[tuple[int, Row]],
    drift_events: list[tuple[int, Row]],
    rerank_deg_events: list[tuple[int, Row]],
    shared_cache_ids: set[str],
    shared_dedup_ids: set[str],
    valid_atts: list[dict[str, Any]],
    revoked_targets: set[tuple[str, str | None]],
    cell_budget: str,
    cell_isolated: bool,
    witness_verified: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    cid = run["cell_id"]
    rid = run["run_id"]
    rpath = f"runs[{run_idx}]"
    reasons: list[dict[str, Any]] = []
    run_isolated = False

    # Execution-level dimensions strictly require run_id == rid
    run_atts = [
        a for a in valid_atts if a["cell_id"] == cid and a["run_id"] == rid
    ]

    if (cid, rid) in revoked_targets or (cid, None) in revoked_targets:
        reasons.append(
            _make_reason("revoked_attestation_present", rpath, "run", rid)
        )

    obs_mode = run["observation_mode"]
    if obs_mode == "synthetic":
        reasons.append(
            _make_reason(
                "synthetic_observation",
                f"{rpath}.observation_mode",
                "run",
                rid,
            )
        )
    elif obs_mode == "unknown":
        reasons.append(
            _make_reason(
                "unknown_observation_mode",
                f"{rpath}.observation_mode",
                "run",
                rid,
            )
        )
    else:
        obs_true = [
            a
            for a in run_atts
            if a["observation_verified"] is True
            and _is_verified_level(
                _att_evidence_level(a, require_content_scope=False)
            )
        ]
        obs_false = [a for a in run_atts if a["observation_verified"] is False]
        if obs_false:
            reasons.append(
                _make_reason(
                    "observation_refuted",
                    f"attestations[{obs_false[0]['index']}]"
                    ".observation_verified",
                    "run",
                    rid,
                )
            )
        elif not obs_true:
            reasons.append(
                _make_reason(
                    "missing_observation_attestation",
                    f"{rpath}.observation_mode",
                    "run",
                    rid,
                )
            )

    for nr_idx, _ in enumerate(run["non_attributable_reasons"]):
        reasons.append(
            _make_reason(
                "non_attributable",
                f"{rpath}.non_attributable_reasons[{nr_idx}]",
                "run",
                rid,
            )
        )
    if run["progress_state"] != "terminal":
        reasons.append(
            _make_reason(
                "non_terminal_run", f"{rpath}.progress_state", "run", rid
            )
        )
    for a_idx, att in attempts:
        for pd_idx, _ in enumerate(att["policy_deviation_codes"]):
            reasons.append(
                _make_reason(
                    "policy_deviation",
                    f"attempts[{a_idx}].policy_deviation_codes[{pd_idx}]",
                    "attempt",
                    att["dispatch_id"],
                )
            )

    # 1. Deployment & service/data version verification
    model_atts = [
        (i, a) for i, a in attempts if a["call_category"] == "model"
    ]
    svc_atts = [
        (i, a)
        for i, a in attempts
        if a["call_category"] in {"nl2sql", "database"}
    ]
    dep_levels: list[str] = []

    for a_idx, att in model_atts:
        apath = f"attempts[{a_idx}]"
        if att["model_fallback_reason"] is not None:
            reasons.append(
                _make_reason(
                    "model_fallback_occurred",
                    f"{apath}.model_fallback_reason",
                    "attempt",
                    att["dispatch_id"],
                )
            )
        dep_ver = att["deployment_verified_version"]
        dep_dig = att["deployment_evidence_digest"]
        if dep_ver is None or dep_dig is None:
            dep_levels.append("missing_material")
            reasons.append(
                _make_reason(
                    "missing_deployment_evidence",
                    f"{apath}.deployment_verified_version",
                    "attempt",
                    att["dispatch_id"],
                )
            )
            continue
        matched_lvls: list[str] = []
        dep_conflict = False
        for vatt in run_atts:
            if (
                vatt["dispatch_id"] is not None
                and vatt["dispatch_id"] != att["dispatch_id"]
            ):
                continue
            v_ver = vatt["deployment_verified_version"]
            v_dig = vatt["deployment_evidence_digest"]
            if v_ver is None and v_dig is None:
                continue
            if (v_ver is not None and v_ver != dep_ver) or (
                v_dig is not None and v_dig != dep_dig
            ):
                dep_conflict = True
                run_isolated = True
                reasons.append(
                    _make_reason(
                        "deployment_attestation_mismatch",
                        f"attestations[{vatt['index']}]"
                        ".deployment_verified_version",
                        "attempt",
                        att["dispatch_id"],
                    )
                )
            elif v_ver is not None and v_dig is not None:
                matched_lvls.append(
                    _att_evidence_level(vatt, require_content_scope=False)
                )
        lvl = (
            "missing_material"
            if dep_conflict
            else _best_level(matched_lvls, default="digest_only")
        )
        dep_levels.append(lvl)
        if not dep_conflict and not _is_verified_level(lvl):
            reasons.append(
                _make_reason(
                    "deployment_unverified",
                    f"{apath}.deployment_verified_version",
                    "attempt",
                    att["dispatch_id"],
                )
            )

    for a_idx, att in svc_atts:
        apath = f"attempts[{a_idx}]"
        svc_v = att["service_version"]
        snap_v = att["data_snapshot_version"]
        if svc_v is None or snap_v is None:
            dep_levels.append("missing_material")
            if svc_v is None:
                reasons.append(
                    _make_reason(
                        "missing_service_version",
                        f"{apath}.service_version",
                        "attempt",
                        att["dispatch_id"],
                    )
                )
            if snap_v is None:
                reasons.append(
                    _make_reason(
                        "missing_data_snapshot_version",
                        f"{apath}.data_snapshot_version",
                        "attempt",
                        att["dispatch_id"],
                    )
                )
            continue
        matched_lvls = []
        svc_conflict = False
        for vatt in run_atts:
            if (
                vatt["dispatch_id"] is not None
                and vatt["dispatch_id"] != att["dispatch_id"]
            ):
                continue
            v_svc = vatt["service_version"]
            v_snap = vatt["data_snapshot_version"]
            if v_svc is None and v_snap is None:
                continue
            if (v_svc is not None and v_svc != svc_v) or (
                v_snap is not None and v_snap != snap_v
            ):
                svc_conflict = True
                run_isolated = True
                reasons.append(
                    _make_reason(
                        "deployment_attestation_mismatch",
                        f"attestations[{vatt['index']}].service_version",
                        "attempt",
                        att["dispatch_id"],
                    )
                )
            elif v_svc is not None and v_snap is not None:
                matched_lvls.append(
                    _att_evidence_level(vatt, require_content_scope=False)
                )
        lvl = (
            "missing_material"
            if svc_conflict
            else _best_level(matched_lvls, default="digest_only")
        )
        dep_levels.append(lvl)
        if not svc_conflict and not _is_verified_level(lvl):
            reasons.append(
                _make_reason(
                    "deployment_unverified",
                    f"{apath}.service_version",
                    "attempt",
                    att["dispatch_id"],
                )
            )

    dep_level = (
        "not_applicable"
        if not dep_levels
        else _worst_level(dep_levels, default="digest_only")
    )

    # 2. Seed verification
    if run["randomness_protocol"] != "seed_controlled":
        seed_level = "not_applicable"
    elif run["seed_requested"] is None:
        seed_level = "missing_material"
        reasons.append(
            _make_reason(
                "missing_seed_request", f"{rpath}.seed_requested", "run", rid
            )
        )
    elif not model_atts:
        seed_level = "missing_material"
        reasons.append(
            _make_reason(
                "seed_unverified", f"{rpath}.seed_requested", "run", rid
            )
        )
    else:
        seed_lvls: list[str] = []
        for a_idx, att in model_atts:
            apath = f"attempts[{a_idx}]"
            sv = att["seed_verification"]
            if att["seed_sent"] != run["seed_requested"] or sv != "verified":
                seed_lvls.append(
                    "missing_material"
                    if att["seed_sent"] is None
                    else "digest_only"
                )
                reasons.append(
                    _make_reason(
                        "seed_unverified",
                        f"{apath}.seed_verification",
                        "attempt",
                        att["dispatch_id"],
                    )
                )
                continue
            matched_lvls = []
            seed_refuted = False
            for vatt in run_atts:
                if (
                    vatt["dispatch_id"] is not None
                    and vatt["dispatch_id"] != att["dispatch_id"]
                ):
                    continue
                if vatt["seed_verified"] is False or (
                    vatt["seed_sent"] is not None
                    and vatt["seed_sent"] != att["seed_sent"]
                ):
                    seed_refuted = True
                    reasons.append(
                        _make_reason(
                            "seed_attestation_mismatch",
                            f"attestations[{vatt['index']}].seed_verified",
                            "attempt",
                            att["dispatch_id"],
                        )
                    )
                elif vatt["seed_verified"] is True:
                    matched_lvls.append(
                        _att_evidence_level(vatt, require_content_scope=False)
                    )
            lvl = (
                "missing_material"
                if seed_refuted
                else _best_level(matched_lvls, default="digest_only")
            )
            seed_lvls.append(lvl)
            if not seed_refuted and not _is_verified_level(lvl):
                reasons.append(
                    _make_reason(
                        "seed_unverified",
                        f"{apath}.seed_verification",
                        "attempt",
                        att["dispatch_id"],
                    )
                )
        seed_level = _worst_level(seed_lvls, default="digest_only")

    # 3. Rerank verification (per-stage policy, dispatch_id match, & events)
    stage_by_id = {st["stage_id"]: st for _, st in stages}
    ext_policy_viol = False
    for a_idx, att in attempts:
        st = stage_by_id.get(att["stage_id"])
        if (
            st is not None
            and st["external_rerank_policy"] == "off"
            and att["call_category"] == "external_rerank"
        ):
            ext_policy_viol = True
            reasons.append(
                _make_reason(
                    "external_rerank_policy_violation",
                    f"attempts[{a_idx}].call_category",
                    "attempt",
                    att["dispatch_id"],
                )
            )
    for e_idx, ev in rerank_deg_events:
        reasons.append(
            _make_reason(
                "rerank_degraded",
                f"events[{e_idx}].event_type",
                "event",
                ev["event_id"],
            )
        )

    rerank_atts = [
        (i, a)
        for i, a in attempts
        if a["internal_rerank"]["applicable"]
        or a["external_rerank"]["applicable"]
    ]
    if rerank_deg_events or ext_policy_viol:
        rerank_level = "missing_material"
    elif not rerank_atts:
        rerank_level = "not_applicable"
    else:
        rr_lvls: list[str] = []
        for a_idx, att in rerank_atts:
            apath = f"attempts[{a_idx}]"
            degraded = False
            applicable_fields: list[str] = []
            for rfield in ("internal_rerank", "external_rerank"):
                rr = att[rfield]
                if not rr["applicable"]:
                    continue
                applicable_fields.append(rfield)
                raw_st = rr["raw_status"]
                if raw_st in {"degraded_off", "unmet_unavailable"}:
                    degraded = True
                    reasons.append(
                        _make_reason(
                            "rerank_degraded",
                            f"{apath}.{rfield}.raw_status",
                            "attempt",
                            att["dispatch_id"],
                        )
                    )
                elif raw_st == "unknown":
                    degraded = True
                    reasons.append(
                        _make_reason(
                            "rerank_unknown",
                            f"{apath}.{rfield}.raw_status",
                            "attempt",
                            att["dispatch_id"],
                        )
                    )
            matched_lvls = []
            rr_refuted = False
            for vatt in run_atts:
                if (
                    vatt["dispatch_id"] is not None
                    and vatt["dispatch_id"] != att["dispatch_id"]
                ):
                    continue
                if vatt["rerank_verified"] is False:
                    rr_refuted = True
                    reasons.append(
                        _make_reason(
                            "rerank_unverified",
                            f"attestations[{vatt['index']}].rerank_verified",
                            "attempt",
                            att["dispatch_id"],
                        )
                    )
                elif vatt["rerank_verified"] is True:
                    matched_lvls.append(
                        _att_evidence_level(vatt, require_content_scope=False)
                    )
            lvl = (
                "missing_material"
                if (degraded or rr_refuted)
                else _best_level(matched_lvls, default="digest_only")
            )
            rr_lvls.append(lvl)
            if not degraded and not rr_refuted and not _is_verified_level(lvl):
                for rf in applicable_fields:
                    reasons.append(
                        _make_reason(
                            "rerank_unverified",
                            f"{apath}.{rf}",
                            "attempt",
                            att["dispatch_id"],
                        )
                    )
        rerank_level = _worst_level(rr_lvls, default="digest_only")

    # 4. Isolation (cache/dedup) verification + cross-cell identity reuse
    iso_contaminated = False
    for e_idx, ev in hit_events:
        if ev["cache_source_scope"] != "same_cell":
            iso_contaminated = True
            reasons.append(
                _make_reason(
                    "isolation_contaminated",
                    f"events[{e_idx}].cache_source_scope",
                    "event",
                    ev["event_id"],
                )
            )
    if sc["execution_mode"] == "controlled_experiment":
        for s_idx, st in stages:
            c_id = st["cache_identity"]
            d_id = st["dedup_identity"]
            if c_id is not None and c_id in shared_cache_ids:
                iso_contaminated = True
                reasons.append(
                    _make_reason(
                        "isolation_identity_reused",
                        f"stages[{s_idx}].cache_identity",
                        "stage",
                        st["stage_id"],
                    )
                )
            if d_id is not None and d_id in shared_dedup_ids:
                iso_contaminated = True
                reasons.append(
                    _make_reason(
                        "isolation_identity_reused",
                        f"stages[{s_idx}].dedup_identity",
                        "stage",
                        st["stage_id"],
                    )
                )

    needs_iso_check = (
        sc["execution_mode"] == "controlled_experiment"
        or bool(hit_events)
        or any(
            st["cache_policy"] is not None or st["dedup_policy"] is not None
            for _, st in stages
        )
    )
    if iso_contaminated:
        iso_level = "missing_material"
    elif not needs_iso_check:
        iso_level = "not_applicable"
    else:
        missing_ident = False
        for s_idx, st in stages:
            if (
                st["cache_policy"] is not None
                and st["cache_identity"] is None
            ):
                missing_ident = True
                reasons.append(
                    _make_reason(
                        "missing_isolation_identity",
                        f"stages[{s_idx}].cache_identity",
                        "stage",
                        st["stage_id"],
                    )
                )
            if (
                st["dedup_policy"] is not None
                and st["dedup_identity"] is None
            ):
                missing_ident = True
                reasons.append(
                    _make_reason(
                        "missing_isolation_identity",
                        f"stages[{s_idx}].dedup_identity",
                        "stage",
                        st["stage_id"],
                    )
                )
        if missing_ident:
            iso_level = "missing_material"
        else:
            matched_lvls = []
            iso_refuted = False
            for vatt in run_atts:
                if vatt["isolation_verified"] is False:
                    iso_refuted = True
                    reasons.append(
                        _make_reason(
                            "isolation_unverified",
                            f"attestations[{vatt['index']}]"
                            ".isolation_verified",
                            "run",
                            rid,
                        )
                    )
                elif vatt["isolation_verified"] is True:
                    matched_lvls.append(
                        _att_evidence_level(vatt, require_content_scope=False)
                    )
            iso_level = (
                "missing_material"
                if iso_refuted
                else _best_level(matched_lvls, default="digest_only")
            )
            if not iso_refuted and not _is_verified_level(iso_level):
                reasons.append(
                    _make_reason("isolation_unverified", rpath, "run", rid)
                )

    # 5. Recovery & drift verification (includes cell-level events & refutes)
    has_recovery = (
        bool(rec_events)
        or bool(drift_events)
        or run["prior_run_id"] is not None
        or run["business_attempt_no"] > 1
    )
    for d_idx, dev in drift_events:
        reasons.append(
            _make_reason(
                "drift_detected",
                f"events[{d_idx}].event_type",
                "event",
                dev["event_id"],
            )
        )
    rec_refuted = False
    for vatt in run_atts:
        if vatt["recovery_verified"] is False:
            rec_refuted = True
            reasons.append(
                _make_reason(
                    "recovery_unverified",
                    f"attestations[{vatt['index']}].recovery_verified",
                    "run",
                    rid,
                )
            )

    if drift_events or rec_refuted:
        rec_level = "missing_material"
    elif not has_recovery:
        rec_level = "not_applicable"
    else:
        ckpts = {
            wu["checkpoint_ref"]
            for _, wu in work_units
            if wu["checkpoint_ref"] is not None
        }
        needs_ckpt = any(
            ev["event_type"] in {"handover", "resumed"}
            for _, ev in rec_events
        )
        if needs_ckpt and not ckpts:
            rec_level = "missing_material"
            reasons.append(
                _make_reason("missing_checkpoint_ref", rpath, "run", rid)
            )
        else:
            matched_lvls = []
            ckpt_mismatch = False
            for vatt in run_atts:
                if vatt["recovery_verified"] is not True:
                    continue
                if ckpts and vatt["checkpoint_ref"] is None:
                    reasons.append(
                        _make_reason(
                            "missing_checkpoint_ref",
                            f"attestations[{vatt['index']}].checkpoint_ref",
                            "run",
                            rid,
                        )
                    )
                    continue
                if ckpts and vatt["checkpoint_ref"] not in ckpts:
                    ckpt_mismatch = True
                    reasons.append(
                        _make_reason(
                            "checkpoint_mismatch",
                            f"attestations[{vatt['index']}].checkpoint_ref",
                            "run",
                            rid,
                        )
                    )
                    continue
                matched_lvls.append(
                    _att_evidence_level(vatt, require_content_scope=False)
                )
            rec_level = (
                "missing_material"
                if ckpt_mismatch
                else _best_level(matched_lvls, default="digest_only")
            )
            if not ckpt_mismatch and not _is_verified_level(rec_level):
                reasons.append(
                    _make_reason("recovery_unverified", rpath, "run", rid)
                )

    # 6. Materials verification (exact per-object missing paths + digest match)
    has_missing_mat = False
    for m_idx, _ in enumerate(run["missing_evidence_reasons"]):
        has_missing_mat = True
        reasons.append(
            _make_reason(
                "missing_material",
                f"{rpath}.missing_evidence_reasons[{m_idx}]",
                "run",
                rid,
            )
        )
    for s_idx, st in stages:
        for m_idx, _ in enumerate(st["missing_evidence_reasons"]):
            has_missing_mat = True
            reasons.append(
                _make_reason(
                    "missing_material",
                    f"stages[{s_idx}].missing_evidence_reasons[{m_idx}]",
                    "stage",
                    st["stage_id"],
                )
            )
    for wu_idx, wu in work_units:
        for m_idx, _ in enumerate(wu["missing_evidence_reasons"]):
            has_missing_mat = True
            reasons.append(
                _make_reason(
                    "missing_material",
                    f"work_units[{wu_idx}].missing_evidence_reasons[{m_idx}]",
                    "work_unit",
                    wu["work_unit_id"],
                )
            )
        if wu["unit_status"] == "succeeded" and wu["material_digest"] is None:
            has_missing_mat = True
            reasons.append(
                _make_reason(
                    "missing_material",
                    f"work_units[{wu_idx}].material_digest",
                    "work_unit",
                    wu["work_unit_id"],
                )
            )
    for a_idx, att in attempts:
        for m_idx, _ in enumerate(att["missing_evidence_reasons"]):
            has_missing_mat = True
            reasons.append(
                _make_reason(
                    "missing_material",
                    f"attempts[{a_idx}].missing_evidence_reasons[{m_idx}]",
                    "attempt",
                    att["dispatch_id"],
                )
            )
        if att["generation_params"] is not None:
            for m_idx, _ in enumerate(
                att["generation_params"]["missing_evidence_reasons"]
            ):
                has_missing_mat = True
                reasons.append(
                    _make_reason(
                        "missing_material",
                        f"attempts[{a_idx}].generation_params"
                        f".missing_evidence_reasons[{m_idx}]",
                        "attempt",
                        att["dispatch_id"],
                    )
                )

    wu_digest_by_id = {
        wu["work_unit_id"]: wu["material_digest"] for _, wu in work_units
    }
    unit_digests = {
        d for d in wu_digest_by_id.values() if d is not None
    }
    stage_ev_by_id = {
        st["stage_id"]: st["evidence_digest"] for _, st in stages
    }
    stage_ev_digests = {
        d for d in stage_ev_by_id.values() if d is not None
    }

    matched_mat_lvls: list[str] = []
    mat_conflict = False
    for vatt in run_atts:
        if vatt["evidence_digest"] is not None:
            target_sid = vatt["stage_id"]
            if target_sid is not None:
                ev_match = (
                    stage_ev_by_id.get(target_sid) == vatt["evidence_digest"]
                )
            else:
                ev_match = vatt["evidence_digest"] in stage_ev_digests
            if not ev_match:
                mat_conflict = True
                run_isolated = True
                reasons.append(
                    _make_reason(
                        "material_digest_mismatch",
                        f"attestations[{vatt['index']}].evidence_digest",
                        "run",
                        rid,
                    )
                )
                continue
        if vatt["input_digest"] is None:
            continue
        if vatt["input_digest"] != run["input_digest"]:
            mat_conflict = True
            run_isolated = True
            reasons.append(
                _make_reason(
                    "material_digest_mismatch",
                    f"attestations[{vatt['index']}].input_digest",
                    "run",
                    rid,
                )
            )
            continue
        if vatt["material_digest"] is not None:
            target_wid = vatt["work_unit_id"]
            if target_wid is not None:
                m_ok = (
                    wu_digest_by_id.get(target_wid) == vatt["material_digest"]
                )
            else:
                m_ok = (
                    not unit_digests or vatt["material_digest"] in unit_digests
                )
            if not m_ok:
                mat_conflict = True
                run_isolated = True
                reasons.append(
                    _make_reason(
                        "material_digest_mismatch",
                        f"attestations[{vatt['index']}].material_digest",
                        "run",
                        rid,
                    )
                )
                continue
        matched_mat_lvls.append(
            _att_evidence_level(vatt, require_content_scope=True)
        )

    if has_missing_mat or mat_conflict:
        mat_level = "missing_material"
    else:
        mat_level = _best_level(matched_mat_lvls, default="digest_only")
        if not _is_verified_level(mat_level):
            reasons.append(
                _make_reason(
                    "material_unverified", f"{rpath}.input_digest", "run", rid
                )
            )

    # 7. Output version & turn.delivered_* consistency
    has_out_conflict = False
    for wu_idx, wu in work_units:
        if wu["selected_output_status"] in {"conflict", "unknown"}:
            has_out_conflict = True
            reasons.append(
                _make_reason(
                    "output_conflict",
                    f"work_units[{wu_idx}].selected_output_status",
                    "work_unit",
                    wu["work_unit_id"],
                )
            )

    if parent_turn is not None:
        t_idx, turn = parent_turn
        if turn["delivered_run_id"] == rid:
            if turn["delivered_output_digest"] != run["output_digest"]:
                has_out_conflict = True
                run_isolated = True
                reasons.append(
                    _make_reason(
                        "delivered_output_mismatch",
                        f"turns[{t_idx}].delivered_output_digest",
                        "turn",
                        turn["turn_id"],
                    )
                )
            if turn["delivered_output_revision"] != run["output_revision"]:
                has_out_conflict = True
                run_isolated = True
                reasons.append(
                    _make_reason(
                        "delivered_output_mismatch",
                        f"turns[{t_idx}].delivered_output_revision",
                        "turn",
                        turn["turn_id"],
                    )
                )

    presentation_digest: str | None = None
    out_dig = run["output_digest"]
    out_rev = run["output_revision"]
    expected_out_ver = None if out_rev is None else f"rev-{out_rev}"
    if has_out_conflict:
        out_level = "missing_material"
    elif out_dig is None:
        if run["run_status"] == "succeeded":
            out_level = "missing_material"
            reasons.append(
                _make_reason(
                    "missing_output_material",
                    f"{rpath}.output_digest",
                    "run",
                    rid,
                )
            )
        else:
            out_level = "not_applicable"
    elif out_rev is None:
        out_level = "missing_material"
        reasons.append(
            _make_reason(
                "missing_output_version",
                f"{rpath}.output_revision",
                "run",
                rid,
            )
        )
    else:
        matched_out_lvls: list[str] = []
        pres_digests: set[str] = set()
        out_mismatch = False
        for vatt in run_atts:
            if vatt["output_digest"] is None:
                continue
            if vatt["output_digest"] != out_dig:
                out_mismatch = True
                run_isolated = True
                reasons.append(
                    _make_reason(
                        "output_digest_mismatch",
                        f"attestations[{vatt['index']}].output_digest",
                        "run",
                        rid,
                    )
                )
                continue
            if (
                vatt["output_revision"] is not None
                and vatt["output_revision"] != out_rev
            ):
                out_mismatch = True
                run_isolated = True
                reasons.append(
                    _make_reason(
                        "output_version_mismatch",
                        f"attestations[{vatt['index']}].output_revision",
                        "run",
                        rid,
                    )
                )
                continue
            if (
                vatt["output_version"] is not None
                and vatt["output_version"] != expected_out_ver
            ):
                out_mismatch = True
                run_isolated = True
                reasons.append(
                    _make_reason(
                        "output_version_mismatch",
                        f"attestations[{vatt['index']}].output_version",
                        "run",
                        rid,
                    )
                )
                continue
            if (
                vatt["output_revision"] is None
                and vatt["output_version"] is None
            ):
                reasons.append(
                    _make_reason(
                        "missing_output_version",
                        f"attestations[{vatt['index']}].output_version",
                        "run",
                        rid,
                    )
                )
                continue
            if vatt["presentation_digest"] is None:
                reasons.append(
                    _make_reason(
                        "missing_presentation_digest",
                        f"attestations[{vatt['index']}].presentation_digest",
                        "run",
                        rid,
                    )
                )
                continue
            lvl = _att_evidence_level(vatt, require_content_scope=True)
            matched_out_lvls.append(lvl)
            if _is_verified_level(lvl):
                pres_digests.add(vatt["presentation_digest"])
        if len(pres_digests) > 1:
            out_mismatch = True
            run_isolated = True
            reasons.append(
                _make_reason(
                    "presentation_digest_conflict", rpath, "run", rid
                )
            )
        elif len(pres_digests) == 1:
            presentation_digest = next(iter(pres_digests))
        out_level = (
            "missing_material"
            if out_mismatch
            else _best_level(matched_out_lvls, default="digest_only")
        )
        if not out_mismatch and not _is_verified_level(out_level):
            reasons.append(
                _make_reason(
                    "output_unverified", f"{rpath}.output_digest", "run", rid
                )
            )

    evidence_levels = {
        "deployment": dep_level,
        "seed": seed_level,
        "rerank": rerank_level,
        "isolation": iso_level,
        "recovery": rec_level,
        "materials": mat_level,
        "output_version": out_level,
    }
    run_admitted = (
        witness_verified
        and not cell_isolated
        and not run_isolated
        and cell_budget == "verified"
        and obs_mode == "observed"
        and len(reasons) == 0
        and all(
            lvl
            in {"raw_recomputed", "authorized_attestation", "not_applicable"}
            for lvl in evidence_levels.values()
        )
    )
    run_record = {
        "run_id": rid,
        "business_attempt_no": run["business_attempt_no"],
        "run_role": run["run_role"],
        "turn_id": run["turn_id"],
        "turn_seq": run["turn_seq"],
        "prior_run_id": run["prior_run_id"],
        "delivered": (
            parent_turn is not None
            and parent_turn[1]["delivered_run_id"] == rid
        ),
        "observation_mode": obs_mode,
        "progress_state": run["progress_state"],
        "run_status": run["run_status"],
        "receipt_digest": run["run_receipt_digest"],
        "config_digest": run["effective_config_digest"],
        "input_digest": run["input_digest"],
        "output_digest": out_dig,
        "output_version": expected_out_ver,
        "presentation_digest": presentation_digest,
        "admitted": run_admitted,
        "evidence_levels": evidence_levels,
        "reasons": _dedup_reasons(reasons),
    }
    return run_record, reasons, run_isolated


def audit_batch(
    pack: c5_reader.Pack, witness: Row, attestations: Rows
) -> Audit:
    """Audit a Bot C5 Pack against independent witness and attestations."""
    try:
        manifest_sha = c5_reader.validate_pack(pack)
        c5_reader.verify_receipts(pack)
    except c5_reader.ReaderError as exc:
        raise AuditError(exc.code, exc.path) from None

    wit, wit_raw = _parse_witness(witness, forbid_bot_fields=False)
    atts = _parse_attestations(attestations, forbid_bot_fields=False)

    m = pack.manifest
    exp_id = m["experiment_id"]
    exec_repo = m["executor_repo"]
    obs_id = m["observation_id"]
    batch_id = m["batch_id"]
    batch_rev = m["batch_revision"]
    cutoff_ts = m["cutoff_ts"]
    cell_ids = [sc["cell_id"] for sc in pack.scenarios]
    cell_set = set(cell_ids)

    producer_ids = (
        {wm["producer_id"] for wm in m["stream_watermarks"]}
        | {ev["producer_id"] for ev in pack.events}
        | {s["producer_id"] for s in wit["stream_directory"]}
        | {
            s["producer_id"]
            for s in wit["sends"]
            if s["producer_id"] is not None
        }
    )
    witness_verified, wit_reasons = _verify_witness_independence(
        wit,
        wit_raw,
        experiment_id=exp_id,
        executor_repo=exec_repo,
        batch_id=batch_id,
        observation_id=obs_id,
        cutoff_ts=cutoff_ts,
        manifest_witness_ref=m["witness_ref"],
        manifest_witness_sha=m["witness_manifest_sha256"],
        producer_ids=producer_ids,
    )

    pack_streams = {
        (wm["cell_id"], wm["producer_id"], wm["stream_id"]): wm["last_seq"]
        for wm in m["stream_watermarks"]
    }
    rev_note_deltas: dict[tuple[str, str, str], int] = {}
    if batch_rev >= 2:
        changed_set = set(m["changed_cell_ids"])
        rev_ev_refs = set(m["revision_evidence_refs"])
        rev_reason = m["revision_reason"]
        evs_by_stream: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
        for ev in pack.events:
            skey_e = (ev["cell_id"], ev["producer_id"], ev["stream_id"])
            evs_by_stream.setdefault(skey_e, []).append(ev)
        for skey_e, p_last in pack_streams.items():
            if skey_e[0] not in changed_set:
                continue
            by_seq = {int(e["seq"]): e for e in evs_by_stream.get(skey_e, ())}
            delta = 0
            cur_s = int(p_last)
            while cur_s > 0:
                ev_cur = by_seq.get(cur_s)
                if (
                    ev_cur is None
                    or ev_cur["event_type"] != "correction_note"
                    or ev_cur["dispatch_id"] is not None
                    or ev_cur["evidence_ref"] not in rev_ev_refs
                    or ev_cur["reason_code"] != rev_reason
                ):
                    break
                delta += 1
                cur_s -= 1
            if delta > 0:
                rev_note_deltas[skey_e] = delta
    norm_attempts = [
        {
            "path": f"attempts[{idx}]",
            "cell_id": att["cell_id"],
            "turn_id": att["turn_id"],
            "turn_seq": att["turn_seq"],
            "run_id": att["run_id"],
            "call_id": att["call_id"],
            "attempt_no": att["attempt_no"],
            "dispatch_id": att["dispatch_id"],
            "parent_call_id": att["parent_call_id"],
            "call_category": att["call_category"],
            "counts_against_tool_budget": att["counts_against_tool_budget"],
            "dispatch_confirmation": att["dispatch_confirmation"],
            "outcome": att["outcome"],
            "request_digest": att["request_digest"],
            "response_digest": att["response_digest"],
            "started_ts": att["started_ts"],
            "ended_ts": att["finished_ts"],
            "ended_field": "finished_ts",
            "tool_attempts_charged": att["usage"]["tool_attempts_charged"],
            "tool_attempts_pending": att["usage"]["tool_attempts_pending"],
        }
        for idx, att in enumerate(pack.attempts)
    ]

    rec = _reconcile_streams_and_dispatches(
        experiment_id=exp_id,
        executor_repo=exec_repo,
        batch_id=batch_id,
        cutoff_ts=cutoff_ts,
        cell_ids=cell_ids,
        pack_streams=pack_streams,
        pack_attempts=norm_attempts,
        wit=wit,
        witness_verified=witness_verified,
        require_contiguous_witness_seqs=False,
        revision_note_deltas=rev_note_deltas,
    )

    all_reasons: list[dict[str, Any]] = list(wit_reasons) + list(
        rec["batch_reasons"]
    )
    cell_reasons = rec["cell_reasons"]
    isolated_cells = rec["isolated_cells"]
    isolated_dispatches = rec["isolated_dispatches"]
    budget_unverified_cells = rec["budget_unverified_cells"]

    for att in norm_attempts:
        cid = att["cell_id"]
        exp_c = (
            1
            if (
                att["counts_against_tool_budget"]
                and att["dispatch_confirmation"] == "confirmed_sent"
            )
            else 0
        )
        exp_p = (
            1
            if (
                att["counts_against_tool_budget"]
                and att["dispatch_confirmation"]
                in {"reserved_unconfirmed", "send_unknown"}
            )
            else 0
        )
        if (
            att["tool_attempts_charged"] != exp_c
            or att["tool_attempts_pending"] != exp_p
        ):
            r = _make_reason(
                "usage_reconciliation_mismatch",
                f"{att['path']}.usage",
                "attempt",
                att["dispatch_id"],
            )
            all_reasons.append(r)
            cell_reasons[cid].append(r)
            budget_unverified_cells.add(cid)

    ev_info = _audit_bot_events(
        pack,
        cutoff_ts,
        cell_reasons,
        all_reasons,
        isolated_cells,
        isolated_dispatches,
        budget_unverified_cells,
    )

    run_keys = {(r["cell_id"], r["run_id"]) for r in pack.runs}
    stage_keys = {
        (s["cell_id"], s["run_id"], s["stage_id"]) for s in pack.stages
    }
    work_unit_keys = {
        (w["cell_id"], w["run_id"], w["work_unit_id"])
        for w in pack.work_units
    }
    attempt_keys = {
        (a["cell_id"], a["run_id"], a["dispatch_id"]) for a in pack.attempts
    }
    material_keys: set[tuple[str, str | None, str]] = {
        (w["cell_id"], w["run_id"], w["material_ref"])
        for w in pack.work_units
        if w["material_ref"] is not None
    }
    output_keys = {
        (r["cell_id"], r["run_id"], r["output_ref"])
        for r in pack.runs
        if r["output_ref"] is not None
    }
    checkpoint_keys = {
        (w["cell_id"], w["run_id"], w["checkpoint_ref"])
        for w in pack.work_units
        if w["checkpoint_ref"] is not None
    }

    valid_atts, att_breasons, att_creasons, revoked_targets = (
        _evaluate_attestations(
            atts,
            experiment_id=exp_id,
            executor_repo=exec_repo,
            batch_id=batch_id,
            observation_id=obs_id,
            cutoff_ts=cutoff_ts,
            cell_set=cell_set,
            run_keys=run_keys,
            producer_ids=producer_ids,
            stage_keys=stage_keys,
            work_unit_keys=work_unit_keys,
            attempt_keys=attempt_keys,
            material_keys=material_keys,
            output_keys=output_keys,
            checkpoint_keys=checkpoint_keys,
        )
    )
    all_reasons.extend(att_breasons)
    for cid, rlist in att_creasons.items():
        cell_reasons[cid].extend(rlist)

    # Detect cross-cell cache_identity / dedup_identity reuse in controlled exp
    ctrl_cells = {
        sc["cell_id"]
        for sc in pack.scenarios
        if sc["execution_mode"] == "controlled_experiment"
    }
    cache_id_cells: dict[str, set[str]] = {}
    dedup_id_cells: dict[str, set[str]] = {}
    for st in pack.stages:
        if st["cell_id"] not in ctrl_cells:
            continue
        if st["cache_identity"] is not None:
            cache_id_cells.setdefault(st["cache_identity"], set()).add(
                st["cell_id"]
            )
        if st["dedup_identity"] is not None:
            dedup_id_cells.setdefault(st["dedup_identity"], set()).add(
                st["cell_id"]
            )
    shared_cache_ids = {
        k for k, cids in cache_id_cells.items() if len(cids) > 1
    }
    shared_dedup_ids = {
        k for k, cids in dedup_id_cells.items() if len(cids) > 1
    }

    turns_by_cell: dict[str, list[tuple[int, Row]]] = {}
    turn_by_key: dict[tuple[str, str], tuple[int, Row]] = {}
    for idx, t in enumerate(pack.turns):
        turns_by_cell.setdefault(t["cell_id"], []).append((idx, t))
        turn_by_key[(t["cell_id"], t["turn_id"])] = (idx, t)
    runs_by_cell: dict[str, list[tuple[int, Row]]] = {}
    for idx, r in enumerate(pack.runs):
        runs_by_cell.setdefault(r["cell_id"], []).append((idx, r))
    stages_by_run: dict[tuple[str, str], list[tuple[int, Row]]] = {}
    for idx, st in enumerate(pack.stages):
        stages_by_run.setdefault((st["cell_id"], st["run_id"]), []).append(
            (idx, st)
        )
    wu_by_run: dict[tuple[str, str], list[tuple[int, Row]]] = {}
    for idx, wu in enumerate(pack.work_units):
        wu_by_run.setdefault((wu["cell_id"], wu["run_id"]), []).append(
            (idx, wu)
        )
    att_by_run: dict[tuple[str, str], list[tuple[int, Row]]] = {}
    for idx, att in enumerate(pack.attempts):
        att_by_run.setdefault((att["cell_id"], att["run_id"]), []).append(
            (idx, att)
        )

    dispositions: dict[str, dict[str, Any]] = {}
    receipt_keys: dict[str, dict[str, Any]] = {}
    extra_isolated = False

    for sc_idx, sc in enumerate(pack.scenarios):
        cid = sc["cell_id"]
        bp = sc["budget_policy"]
        c_disps = [
            d
            for d in rec["dispatch_ledger"].values()
            if d["cell_id"] == cid and not d["isolated"]
        ]
        c_all_disps = [
            d for d in rec["dispatch_ledger"].values() if d["cell_id"] == cid
        ]
        c_charged = sum(d["charged"] for d in c_disps)
        c_pending = sum(d["pending"] for d in c_disps)
        c_lower = sum(d["lower_bound"] for d in c_all_disps)
        c_failed_disps = sum(1 for d in c_all_disps if d["known_failure"])

        c_turns = turns_by_cell.get(cid, [])
        c_runs = runs_by_cell.get(cid, [])
        c_viol = bool(sc["budget_violation"])

        if len(c_turns) > bp["max_turns"]:
            c_viol = True
            r = _make_reason(
                "max_turns_exceeded",
                f"scenarios[{sc_idx}].budget_policy.max_turns",
                "cell",
                cid,
            )
            all_reasons.append(r)
            cell_reasons[cid].append(r)

        if c_charged > bp["scenario_tool_cap"]:
            c_viol = True
            r = _make_reason(
                "scenario_budget_cap_exceeded",
                f"scenarios[{sc_idx}].usage.tool_attempts_charged",
                "cell",
                cid,
            )
            all_reasons.append(r)
            cell_reasons[cid].append(r)

        for t_idx, turn in c_turns:
            tid = turn["turn_id"]
            t_disps = [
                d
                for d in c_disps
                if d["turn_id"] == tid
                or (d["turn_id"] is None and d["turn_seq"] == turn["turn_seq"])
            ]
            t_charged = sum(d["charged"] for d in t_disps)
            t_pending = sum(d["pending"] for d in t_disps)
            if t_charged > turn["turn_budget_cap"]:
                c_viol = True
                r = _make_reason(
                    "turn_budget_cap_exceeded",
                    f"turns[{t_idx}].turn_usage.tool_attempts_charged",
                    "turn",
                    tid,
                )
                all_reasons.append(r)
                cell_reasons[cid].append(r)
            elif (
                t_pending > 0
                and (t_charged + t_pending) > turn["turn_budget_cap"]
            ):
                r = _make_reason(
                    "pending_exceeds_turn_cap",
                    f"turns[{t_idx}].turn_usage.tool_attempts_pending",
                    "turn",
                    tid,
                )
                all_reasons.append(r)
                cell_reasons[cid].append(r)
                budget_unverified_cells.add(cid)

            t_deliv_c = sum(
                a["usage"]["tool_attempts_charged"]
                for a in pack.attempts
                if a["cell_id"] == cid and a["turn_id"] == tid
            )
            t_deliv_p = sum(
                a["usage"]["tool_attempts_pending"]
                for a in pack.attempts
                if a["cell_id"] == cid and a["turn_id"] == tid
            )
            if (
                turn["turn_usage"]["tool_attempts_charged"] != t_deliv_c
                or turn["turn_usage"]["tool_attempts_pending"] != t_deliv_p
            ):
                r = _make_reason(
                    "usage_reconciliation_mismatch",
                    f"turns[{t_idx}].turn_usage",
                    "turn",
                    tid,
                )
                all_reasons.append(r)
                cell_reasons[cid].append(r)
                budget_unverified_cells.add(cid)

        # Reconcile run.usage BEFORE computing c_budget!
        for r_idx, run in c_runs:
            rkey = (cid, run["run_id"])
            r_deliv_c = sum(
                a["usage"]["tool_attempts_charged"]
                for _, a in att_by_run.get(rkey, [])
            )
            r_deliv_p = sum(
                a["usage"]["tool_attempts_pending"]
                for _, a in att_by_run.get(rkey, [])
            )
            if (
                run["usage"]["tool_attempts_charged"] != r_deliv_c
                or run["usage"]["tool_attempts_pending"] != r_deliv_p
            ):
                r = _make_reason(
                    "usage_reconciliation_mismatch",
                    f"runs[{r_idx}].usage",
                    "run",
                    run["run_id"],
                )
                all_reasons.append(r)
                cell_reasons[cid].append(r)
                budget_unverified_cells.add(cid)

        sc_deliv_c = sum(
            a["usage"]["tool_attempts_charged"]
            for a in pack.attempts
            if a["cell_id"] == cid
        )
        sc_deliv_p = sum(
            a["usage"]["tool_attempts_pending"]
            for a in pack.attempts
            if a["cell_id"] == cid
        )
        if (
            sc["usage"]["tool_attempts_charged"] != sc_deliv_c
            or sc["usage"]["tool_attempts_pending"] != sc_deliv_p
        ):
            r = _make_reason(
                "usage_reconciliation_mismatch",
                f"scenarios[{sc_idx}].usage",
                "cell",
                cid,
            )
            all_reasons.append(r)
            cell_reasons[cid].append(r)
            budget_unverified_cells.add(cid)

        c_isolated = cid in isolated_cells or rec["global_isolated"]
        if (
            cid in budget_unverified_cells
            or rec["global_budget_unverified"]
            or c_isolated
            or not witness_verified
        ):
            c_budget = "unverified"
        elif c_viol:
            c_budget = "violated"
        else:
            c_budget = "verified"

        cell_hit_evs = ev_info["hit_by_cell"].get(cid, [])
        cell_rec_evs = ev_info["rec_by_cell"].get(cid, [])
        cell_drift_evs = ev_info["drift_by_cell"].get(cid, [])
        cell_rr_deg_evs = ev_info["rerank_deg_by_cell"].get(cid, [])

        run_records: list[dict[str, Any]] = []
        run_obs_modes: list[str] = []
        any_run_iso = False
        for r_idx, run in c_runs:
            rkey = (cid, run["run_id"])
            r_rec, r_reasons, r_iso = _audit_bot_run(
                run_idx=r_idx,
                run=run,
                sc=sc,
                parent_turn=turn_by_key.get((cid, run["turn_id"])),
                stages=stages_by_run.get(rkey, []),
                work_units=wu_by_run.get(rkey, []),
                attempts=att_by_run.get(rkey, []),
                hit_events=(
                    ev_info["hit_by_run"].get(rkey, []) + cell_hit_evs
                ),
                rec_events=(
                    ev_info["rec_by_run"].get(rkey, []) + cell_rec_evs
                ),
                drift_events=(
                    ev_info["drift_by_run"].get(rkey, []) + cell_drift_evs
                ),
                rerank_deg_events=(
                    ev_info["rerank_deg_by_run"].get(rkey, [])
                    + cell_rr_deg_evs
                ),
                shared_cache_ids=shared_cache_ids,
                shared_dedup_ids=shared_dedup_ids,
                valid_atts=valid_atts,
                revoked_targets=revoked_targets,
                cell_budget=c_budget,
                cell_isolated=c_isolated,
                witness_verified=witness_verified,
            )
            if r_iso:
                any_run_iso = True
                c_isolated = True
                extra_isolated = True
                c_budget = "unverified"
            run_records.append(r_rec)
            run_obs_modes.append(run["observation_mode"])
            all_reasons.extend(r_reasons)
            cell_reasons[cid].extend(r_reasons)

        if any_run_iso:
            for rr in run_records:
                rr["admitted"] = False

        if not run_records:
            cell_levels = {
                dim: "not_applicable" for dim in EVIDENCE_DIMENSIONS
            }
            if sc["progress_state"] != "not_run":
                r = _make_reason(
                    "no_executed_run",
                    f"scenarios[{sc_idx}].progress_state",
                    "cell",
                    cid,
                )
                all_reasons.append(r)
                cell_reasons[cid].append(r)
            for d_idx, dev in cell_drift_evs:
                cell_levels["recovery"] = "missing_material"
                r = _make_reason(
                    "drift_detected",
                    f"events[{d_idx}].event_type",
                    "event",
                    dev["event_id"],
                )
                all_reasons.append(r)
                cell_reasons[cid].append(r)
            for r_idx_e, rev in cell_rec_evs:
                if cell_levels["recovery"] == "not_applicable":
                    cell_levels["recovery"] = "digest_only"
                r = _make_reason(
                    "recovery_unverified",
                    f"events[{r_idx_e}].event_type",
                    "event",
                    rev["event_id"],
                )
                all_reasons.append(r)
                cell_reasons[cid].append(r)
            for rr_idx_e, rrev in cell_rr_deg_evs:
                cell_levels["rerank"] = "missing_material"
                r = _make_reason(
                    "rerank_degraded",
                    f"events[{rr_idx_e}].event_type",
                    "event",
                    rrev["event_id"],
                )
                all_reasons.append(r)
                cell_reasons[cid].append(r)
            for h_idx_e, hev in cell_hit_evs:
                if hev["cache_source_scope"] != "same_cell":
                    cell_levels["isolation"] = "missing_material"
                    r = _make_reason(
                        "isolation_contaminated",
                        f"events[{h_idx_e}].cache_source_scope",
                        "event",
                        hev["event_id"],
                    )
                    all_reasons.append(r)
                    cell_reasons[cid].append(r)
            obs_mode_summary: str | None = None
            c_admitted = False
        else:
            cell_levels = {
                dim: _worst_level(
                    [rr["evidence_levels"][dim] for rr in run_records],
                    default="not_applicable",
                )
                for dim in EVIDENCE_DIMENSIONS
            }
            obs_mode_summary = (
                run_obs_modes[0]
                if len(set(run_obs_modes)) == 1
                else "unknown"
            )
            c_admitted = (
                witness_verified
                and not c_isolated
                and c_budget == "verified"
                and len(cell_reasons[cid]) == 0
                and all(rr["admitted"] for rr in run_records)
            )

        known_failed_runs = sum(
            1 for _, r in c_runs if r["run_status"] in _FAILED_OUTCOMES
        )
        c_known_failures = (
            c_failed_disps
            if c_failed_disps > 0
            else (
                known_failed_runs
                if known_failed_runs > 0
                else (1 if sc["terminal_status"] in _FAILED_OUTCOMES else 0)
            )
        )

        clean_creasons = _dedup_reasons(cell_reasons[cid])
        primary_disp = _primary_disposition(
            progress_state=sc["progress_state"],
            isolated=c_isolated,
            budget=c_budget,
            admitted=c_admitted,
            observation_mode=obs_mode_summary,
            evidence_levels=cell_levels,
            reasons=clean_creasons,
        )

        dispositions[cid] = {
            "cell_id": cid,
            "experiment_id": exp_id,
            "executor_repo": exec_repo,
            "observation_id": obs_id,
            "batch_id": batch_id,
            "batch_revision": batch_rev,
            "scenario_id": sc["scenario_id"],
            "question_id": sc["question_id"],
            "replicate_id": sc["replicate_id"],
            "arm_id": sc["arm_id"],
            "progress_state": sc["progress_state"],
            "terminal_status": sc["terminal_status"],
            "observation_mode": obs_mode_summary,
            "disposition": primary_disp,
            "admitted": c_admitted,
            "isolated": c_isolated,
            "budget": c_budget,
            "budget_violation": c_viol,
            "charged": c_charged,
            "pending": c_pending,
            "charged_lower_bound": c_lower,
            "known_failures": c_known_failures,
            "zero_call_verified": rec["zero_status_by_cell"][cid],
            "evidence_levels": cell_levels,
            "runs": run_records,
            "reasons": clean_creasons,
        }

        chosen_run: dict[str, Any] | None = None
        if run_records:
            delivered_id = next(
                (
                    t["delivered_run_id"]
                    for _, t in reversed(c_turns)
                    if t["delivered_run_id"] is not None
                ),
                None,
            )
            biz_fallback = next(
                (
                    rr
                    for rr in reversed(run_records)
                    if rr["run_role"] in {"primary", "retry"}
                ),
                run_records[-1],
            )
            chosen_run = next(
                (rr for rr in run_records if rr["run_id"] == delivered_id),
                biz_fallback,
            )
        receipt_keys[cid] = _make_receipt_key(
            experiment_id=exp_id,
            executor_repo=exec_repo,
            observation_id=obs_id,
            batch_id=batch_id,
            batch_revision=batch_rev,
            cell_id=cid,
            run_id=None if chosen_run is None else chosen_run["run_id"],
            manifest_sha256=manifest_sha,
            receipt_digest=(
                None if chosen_run is None else chosen_run["receipt_digest"]
            ),
            config_digest=(
                None if chosen_run is None else chosen_run["config_digest"]
            ),
            input_digest=(
                None if chosen_run is None else chosen_run["input_digest"]
            ),
            output_digest=(
                None if chosen_run is None else chosen_run["output_digest"]
            ),
            output_version=(
                None if chosen_run is None else chosen_run["output_version"]
            ),
            presentation_digest=(
                None
                if chosen_run is None
                else chosen_run["presentation_digest"]
            ),
            witness_ref=m["witness_ref"],
        )

    return _finalize_audit(
        source_kind="bot_pack",
        experiment_id=exp_id,
        executor_repo=exec_repo,
        observation_id=obs_id,
        batch_id=batch_id,
        batch_revision=batch_rev,
        plan_digest=m["plan_digest"],
        projection_digest=m["projection_digest"],
        manifest_sha256=manifest_sha,
        cutoff_ts=cutoff_ts,
        witness_ref=m["witness_ref"],
        witness_verified=witness_verified,
        witness_custodian_id=wit["custodian_id"],
        witness_source_origin=wit["source_origin"],
        rec=rec,
        dispositions=dispositions,
        receipt_keys=receipt_keys,
        all_reasons=all_reasons,
        extra_isolated=extra_isolated,
    )


# ---------------------------------------------------------------------------
# Manuscript Control Audit: Public API 2 (audit_control)
# ---------------------------------------------------------------------------


def _validate_control_inputs(
    manifest: Row, cells: Rows
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    if not isinstance(manifest, Mapping):
        raise AuditError("invalid_format", "manifest") from None
    _reject_bot_fields(manifest, "manifest")
    plain_manifest = _thaw(manifest, "manifest")
    try:
        clean_man = c5_data.validate_control_manifest(plain_manifest)
    except c5_data.DataControlError as exc:
        code = (
            "invalid_format"
            if exc.code
            in {
                "unexpected_field",
                "missing_field",
                "invalid_type",
                "invalid_value",
                "invalid_id",
                "invalid_sha256",
                "invalid_timestamp",
                "invalid_commit_sha",
                "invalid_schema_version",
                "invalid_delivery_kind",
                "invalid_protocol_version",
                "invalid_filename",
                "invalid_initial_revision",
            }
            else exc.code
        )
        raise AuditError(code, exc.path) from None

    cell_seq = _req_seq(cells, "cells")
    clean_cells: list[dict[str, Any]] = []
    seen_cells: set[str] = set()
    seen_disps: set[str] = set()
    seen_streams: set[tuple[str, str]] = set()
    exp_id = clean_man["experiment_id"]

    for idx, row in enumerate(cell_seq):
        cpath = f"cells[{idx}]"
        if not isinstance(row, Mapping):
            raise AuditError("invalid_format", cpath) from None
        _reject_bot_fields(row, cpath)
        if "saved_result" in row:
            saved = row["saved_result"]
            if not isinstance(saved, Mapping):
                raise AuditError(
                    "invalid_format", f"{cpath}.saved_result"
                ) from None
            _reject_bot_fields(saved, f"{cpath}.saved_result")
            saved_plain = _thaw(saved, f"{cpath}.saved_result")
            saved_ref = row.get("saved_evaluation_ref")
            if (
                not isinstance(saved_ref, str)
                or audit_common.canonical_json_digest(saved_plain) != saved_ref
            ):
                raise AuditError(
                    "digest_mismatch", f"{cpath}.saved_evaluation_ref"
                ) from None
        try:
            clean_row = c5_data.validate_sealed_control_row(
                row, exp_id, cpath, allow_strip_in_memory=True
            )
        except c5_data.DataControlError as exc:
            code = (
                "invalid_format"
                if exc.code
                in {
                    "unexpected_field",
                    "missing_field",
                    "invalid_type",
                    "invalid_value",
                    "invalid_id",
                    "invalid_sha256",
                    "invalid_timestamp",
                    "invalid_schema_version",
                    "invalid_control_schema",
                    "invalid_origin",
                    "invalid_input_variant",
                    "invalid_observation_mode",
                    "invalid_progress_state",
                    "invalid_terminal_status",
                    "unexpected_terminal_status",
                    "invalid_budget_unit",
                    "invalid_confirmation",
                    "invalid_outcome",
                }
                else exc.code
            )
            raise AuditError(code, exc.path) from None

        cid = clean_row["cell_id"]
        if cid in seen_cells:
            raise AuditError("duplicate_key", f"{cpath}.cell_id") from None
        seen_cells.add(cid)
        for att in clean_row["attempts"]:
            if att["dispatch_id"] in seen_disps:
                raise AuditError(
                    "duplicate_key", f"{cpath}.attempts"
                ) from None
            seen_disps.add(att["dispatch_id"])
        for st in clean_row["streams"]:
            ps_key = (st["producer_id"], st["stream_id"])
            if ps_key in seen_streams:
                raise AuditError(
                    "duplicate_key", f"{cpath}.streams"
                ) from None
            seen_streams.add(ps_key)
        clean_cells.append(clean_row)

    cell_ids = [c["cell_id"] for c in clean_cells]
    if cell_ids != sorted(cell_ids):
        raise AuditError("unsorted_records", "cells") from None

    if clean_man["batch_revision"] > 1:
        rev_refs = clean_man["revision_evidence_refs"]
        clean_refs = [
            _req_id(r, f"manifest.revision_evidence_refs[{i}]")
            for i, r in enumerate(rev_refs)
        ]
        if len(clean_refs) != len(set(clean_refs)):
            raise AuditError(
                "duplicate_key", "manifest.revision_evidence_refs"
            ) from None
        if clean_refs != sorted(clean_refs):
            raise AuditError(
                "unsorted_records", "manifest.revision_evidence_refs"
            ) from None
        chg_ids = clean_man["changed_cell_ids"]
        clean_chg = [
            _req_id(c, f"manifest.changed_cell_ids[{i}]")
            for i, c in enumerate(chg_ids)
        ]
        if len(clean_chg) != len(set(clean_chg)):
            raise AuditError(
                "duplicate_key", "manifest.changed_cell_ids"
            ) from None
        if clean_chg != sorted(clean_chg):
            raise AuditError(
                "unsorted_records", "manifest.changed_cell_ids"
            ) from None
        for idx, cid in enumerate(clean_chg):
            if cid not in seen_cells:
                raise AuditError(
                    "assigned_cell_mismatch",
                    f"manifest.changed_cell_ids[{idx}]",
                ) from None

    cf = clean_man["controls_file"]
    if (
        len(clean_cells) != cf["row_count"]
        or len(clean_cells) != clean_man["record_count"]
        or len(clean_cells) != clean_man["assigned_cell_count"]
    ):
        raise AuditError(
            "file_integrity_mismatch", "manifest.controls_file"
        ) from None

    if clean_man["assigned_cell_set_digest"] != (
        c5_digests.assigned_cell_set_digest(cell_ids)
    ):
        raise AuditError(
            "digest_mismatch", "manifest.assigned_cell_set_digest"
        ) from None

    controls_bytes = c5_digests.canonical_jsonl_bytes(clean_cells)
    if (
        len(controls_bytes) != cf["byte_length"]
        or audit_common.sha256_bytes(controls_bytes) != cf["sha256"]
    ):
        raise AuditError(
            "digest_mismatch", "manifest.controls_file.sha256"
        ) from None

    expected_wms = sorted(
        (st for row in clean_cells for st in row["streams"]),
        key=lambda s: (s["cell_id"], s["producer_id"], s["stream_id"]),
    )
    if clean_man["stream_watermarks"] != expected_wms:
        raise AuditError(
            "stream_watermarks_mismatch", "manifest.stream_watermarks"
        ) from None

    man_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(clean_man) + b"\n"
    )
    return clean_man, clean_cells, man_sha


def _audit_control_cell_evidence(
    *,
    cell_idx: int,
    cell: dict[str, Any],
    valid_atts: list[dict[str, Any]],
    revoked_targets: set[tuple[str, str | None]],
    cell_budget: str,
    cell_isolated: bool,
    witness_verified: bool,
) -> tuple[dict[str, Any] | None, dict[str, str], list[dict[str, Any]], bool]:
    cid = cell["cell_id"]
    cpath = f"cells[{cell_idx}]"
    if cell["progress_state"] == "not_run":
        return (
            None,
            {dim: "not_applicable" for dim in EVIDENCE_DIMENSIONS},
            [],
            False,
        )

    rid = cell["run_id"]
    reasons: list[dict[str, Any]] = []
    extra_iso = False
    cell_atts = [
        a for a in valid_atts if a["cell_id"] == cid and a["run_id"] == rid
    ]

    if (cid, rid) in revoked_targets or (cid, None) in revoked_targets:
        reasons.append(
            _make_reason("revoked_attestation_present", cpath, "run", rid)
        )

    obs_mode = cell["observation_mode"]
    if obs_mode == "synthetic":
        reasons.append(
            _make_reason(
                "synthetic_observation",
                f"{cpath}.observation_mode",
                "run",
                rid,
            )
        )
    elif obs_mode == "unknown":
        reasons.append(
            _make_reason(
                "unknown_observation_mode",
                f"{cpath}.observation_mode",
                "run",
                rid,
            )
        )
    else:
        obs_true = [
            a
            for a in cell_atts
            if a["observation_verified"] is True
            and _is_verified_level(
                _att_evidence_level(a, require_content_scope=False)
            )
        ]
        obs_false = [
            a for a in cell_atts if a["observation_verified"] is False
        ]
        if obs_false:
            reasons.append(
                _make_reason(
                    "observation_refuted",
                    f"attestations[{obs_false[0]['index']}]"
                    ".observation_verified",
                    "run",
                    rid,
                )
            )
        elif not obs_true:
            reasons.append(
                _make_reason(
                    "missing_observation_attestation",
                    f"{cpath}.observation_mode",
                    "run",
                    rid,
                )
            )

    if cell["progress_state"] != "terminal":
        reasons.append(
            _make_reason(
                "non_terminal_run", f"{cpath}.progress_state", "run", rid
            )
        )

    # 1. Deployment (BOTH service_version AND data_snapshot_version required)
    svc = cell["service_version"]
    snap = cell["data_snapshot_version"]
    if svc is None or snap is None:
        dep_level = "missing_material"
        if svc is None:
            reasons.append(
                _make_reason(
                    "missing_service_version",
                    f"{cpath}.service_version",
                    "run",
                    rid,
                )
            )
        if snap is None:
            reasons.append(
                _make_reason(
                    "missing_data_snapshot_version",
                    f"{cpath}.data_snapshot_version",
                    "run",
                    rid,
                )
            )
    else:
        dep_lvls: list[str] = []
        dep_conflict = False
        for vatt in cell_atts:
            v_svc = vatt["service_version"]
            v_snap = vatt["data_snapshot_version"]
            if v_svc is None and v_snap is None:
                continue
            if (v_svc is not None and v_svc != svc) or (
                v_snap is not None and v_snap != snap
            ):
                dep_conflict = True
                extra_iso = True
                reasons.append(
                    _make_reason(
                        "deployment_attestation_mismatch",
                        f"attestations[{vatt['index']}].service_version",
                        "run",
                        rid,
                    )
                )
            elif v_svc is not None and v_snap is not None:
                dep_lvls.append(
                    _att_evidence_level(vatt, require_content_scope=False)
                )
        dep_level = (
            "missing_material"
            if dep_conflict
            else _best_level(dep_lvls, default="digest_only")
        )
        if not dep_conflict and not _is_verified_level(dep_level):
            reasons.append(
                _make_reason(
                    "deployment_unverified",
                    f"{cpath}.service_version",
                    "run",
                    rid,
                )
            )

    # 2-4. Seed / Rerank / Isolation
    seed_level = "not_applicable"
    rerank_level = "not_applicable"
    iso_level = "not_applicable"
    for vatt in cell_atts:
        if vatt["isolation_verified"] is False:
            iso_level = "missing_material"
            reasons.append(
                _make_reason(
                    "isolation_unverified",
                    f"attestations[{vatt['index']}].isolation_verified",
                    "run",
                    rid,
                )
            )

    # 5. Recovery (explicit recovery_verified=False refutation always checked)
    rec_refuted = False
    for vatt in cell_atts:
        if vatt["recovery_verified"] is False:
            rec_refuted = True
            reasons.append(
                _make_reason(
                    "recovery_unverified",
                    f"attestations[{vatt['index']}].recovery_verified",
                    "run",
                    rid,
                )
            )
    if rec_refuted:
        rec_level = "missing_material"
    elif cell["prior_run_id"] is not None or cell["business_attempt_no"] > 1:
        rec_lvls = [
            _att_evidence_level(vatt, require_content_scope=False)
            for vatt in cell_atts
            if vatt["recovery_verified"] is True
        ]
        rec_level = _best_level(rec_lvls, default="digest_only")
        if not _is_verified_level(rec_level):
            reasons.append(
                _make_reason("recovery_unverified", cpath, "run", rid)
            )
    else:
        rec_level = "not_applicable"

    # 6. Materials (always check digest mismatch even when truncated)
    mat_lvls: list[str] = []
    mat_conflict = False
    mat_shas = {m["sha256"] for m in cell["material_refs"]}
    for vatt in cell_atts:
        if vatt["input_digest"] is None:
            continue
        if vatt["input_digest"] != cell["input_digest"]:
            mat_conflict = True
            extra_iso = True
            reasons.append(
                _make_reason(
                    "material_digest_mismatch",
                    f"attestations[{vatt['index']}].input_digest",
                    "run",
                    rid,
                )
            )
            continue
        if (
            vatt["material_digest"] is not None
            and mat_shas
            and vatt["material_digest"] not in mat_shas
        ):
            mat_conflict = True
            extra_iso = True
            reasons.append(
                _make_reason(
                    "material_digest_mismatch",
                    f"attestations[{vatt['index']}].material_digest",
                    "run",
                    rid,
                )
            )
            continue
        mat_lvls.append(_att_evidence_level(vatt, require_content_scope=True))

    if cell["truncated"] or not cell["full_result_verified"]:
        mat_level = "missing_material"
        reasons.append(
            _make_reason(
                "truncated_display_only", f"{cpath}.truncated", "run", rid
            )
        )
    elif mat_conflict:
        mat_level = "missing_material"
    else:
        mat_level = _best_level(mat_lvls, default="digest_only")
        if not _is_verified_level(mat_level):
            reasons.append(
                _make_reason(
                    "material_unverified", f"{cpath}.input_digest", "run", rid
                )
            )

    # 7. Output version
    out_ver = cell["output_version"]
    out_dig = cell["output_digest"]
    presentation_digest: str | None = None
    if out_dig is None:
        if cell["terminal_status"] == "succeeded":
            out_level = "missing_material"
            reasons.append(
                _make_reason(
                    "missing_output_material",
                    f"{cpath}.output_digest",
                    "run",
                    rid,
                )
            )
        else:
            out_level = "not_applicable"
    elif out_ver is None:
        out_level = "missing_material"
        reasons.append(
            _make_reason(
                "missing_output_version",
                f"{cpath}.output_version",
                "run",
                rid,
            )
        )
    else:
        out_lvls: list[str] = []
        pres_set: set[str] = set()
        out_mismatch = False
        for vatt in cell_atts:
            if vatt["output_digest"] is None:
                continue
            if vatt["output_digest"] != out_dig:
                out_mismatch = True
                extra_iso = True
                reasons.append(
                    _make_reason(
                        "output_digest_mismatch",
                        f"attestations[{vatt['index']}].output_digest",
                        "run",
                        rid,
                    )
                )
                continue
            if vatt["output_version"] is None:
                reasons.append(
                    _make_reason(
                        "missing_output_version",
                        f"attestations[{vatt['index']}].output_version",
                        "run",
                        rid,
                    )
                )
                continue
            if vatt["output_version"] != out_ver:
                out_mismatch = True
                extra_iso = True
                reasons.append(
                    _make_reason(
                        "output_version_mismatch",
                        f"attestations[{vatt['index']}].output_version",
                        "run",
                        rid,
                    )
                )
                continue
            if vatt["presentation_digest"] is None:
                reasons.append(
                    _make_reason(
                        "missing_presentation_digest",
                        f"attestations[{vatt['index']}].presentation_digest",
                        "run",
                        rid,
                    )
                )
                continue
            lvl = _att_evidence_level(vatt, require_content_scope=True)
            out_lvls.append(lvl)
            if _is_verified_level(lvl):
                pres_set.add(vatt["presentation_digest"])
        if len(pres_set) > 1:
            out_mismatch = True
            extra_iso = True
            reasons.append(
                _make_reason(
                    "presentation_digest_conflict", cpath, "run", rid
                )
            )
        elif len(pres_set) == 1:
            presentation_digest = next(iter(pres_set))
        out_level = (
            "missing_material"
            if out_mismatch
            else _best_level(out_lvls, default="digest_only")
        )
        if not out_mismatch and not _is_verified_level(out_level):
            reasons.append(
                _make_reason(
                    "output_unverified", f"{cpath}.output_digest", "run", rid
                )
            )

    levels = {
        "deployment": dep_level,
        "seed": seed_level,
        "rerank": rerank_level,
        "isolation": iso_level,
        "recovery": rec_level,
        "materials": mat_level,
        "output_version": out_level,
    }
    run_admitted = (
        witness_verified
        and not cell_isolated
        and not extra_iso
        and cell_budget == "verified"
        and obs_mode == "observed"
        and len(reasons) == 0
        and all(
            lvl
            in {"raw_recomputed", "authorized_attestation", "not_applicable"}
            for lvl in levels.values()
        )
    )
    run_rec = {
        "run_id": rid,
        "business_attempt_no": cell["business_attempt_no"],
        "run_role": (
            "retry" if cell["prior_run_id"] is not None else "primary"
        ),
        "turn_id": cell["turn_id"],
        "turn_seq": cell["turn_seq"],
        "prior_run_id": cell["prior_run_id"],
        "delivered": (
            cell["progress_state"] == "terminal" and out_dig is not None
        ),
        "observation_mode": obs_mode,
        "progress_state": cell["progress_state"],
        "run_status": (
            cell["terminal_status"]
            if cell["terminal_status"] is not None
            else "unknown"
        ),
        "receipt_digest": cell["record_digest"],
        "config_digest": None,
        "input_digest": cell["input_digest"],
        "output_digest": out_dig,
        "output_version": out_ver,
        "presentation_digest": presentation_digest,
        "admitted": run_admitted,
        "evidence_levels": levels,
        "reasons": _dedup_reasons(reasons),
    }
    return run_rec, levels, reasons, extra_iso


def audit_control(
    manifest: Row,
    cells: Rows,
    witness: Row,
    attestations: Rows = (),
) -> Audit:
    """Audit Manuscript private NL2SQL control batch & independent witness."""
    clean_man, clean_cells, manifest_sha = _validate_control_inputs(
        manifest, cells
    )
    wit, wit_raw = _parse_witness(witness, forbid_bot_fields=True)
    atts = _parse_attestations(attestations, forbid_bot_fields=True)

    exp_id = clean_man["experiment_id"]
    exec_repo = clean_man["executor_repo"]
    obs_id = clean_man["observation_id"]
    batch_id = clean_man["batch_id"]
    batch_rev = clean_man["batch_revision"]
    cutoff_ts = clean_man["cutoff_ts"]
    cell_ids = [c["cell_id"] for c in clean_cells]
    cell_set = set(cell_ids)

    producer_ids = (
        {wm["producer_id"] for wm in clean_man["stream_watermarks"]}
        | {s["producer_id"] for s in wit["stream_directory"]}
        | {
            s["producer_id"]
            for s in wit["sends"]
            if s["producer_id"] is not None
        }
    )
    witness_verified, wit_reasons = _verify_witness_independence(
        wit,
        wit_raw,
        experiment_id=exp_id,
        executor_repo=exec_repo,
        batch_id=batch_id,
        observation_id=obs_id,
        cutoff_ts=cutoff_ts,
        manifest_witness_ref=clean_man["witness_ref"],
        manifest_witness_sha=clean_man["witness_manifest_sha256"],
        producer_ids=producer_ids,
        expected_custodian_id=clean_man["witness_custodian_id"],
        holder_ref=clean_man["holder_ref"],
    )

    pack_streams = {
        (wm["cell_id"], wm["producer_id"], wm["stream_id"]): wm["last_seq"]
        for wm in clean_man["stream_watermarks"]
    }
    norm_attempts: list[dict[str, Any]] = []
    for c_idx, cell in enumerate(clean_cells):
        for a_idx, att in enumerate(cell["attempts"]):
            norm_attempts.append(
                {
                    "path": f"cells[{c_idx}].attempts[{a_idx}]",
                    "cell_id": cell["cell_id"],
                    "turn_id": (
                        cell["turn_id"] if cell["turn_seq"] == 1 else None
                    ),
                    "turn_seq": 1 if cell["turn_seq"] == 1 else None,
                    "run_id": cell["run_id"],
                    "call_id": att["call_id"],
                    "attempt_no": att["attempt_no"],
                    "dispatch_id": att["dispatch_id"],
                    "parent_call_id": None,
                    "call_category": att["call_category"],
                    "counts_against_tool_budget": att[
                        "counts_against_tool_budget"
                    ],
                    "dispatch_confirmation": att["dispatch_confirmation"],
                    "outcome": att["outcome"],
                    "request_digest": att["request_digest"],
                    "response_digest": att["response_digest"],
                    "started_ts": att["started_ts"],
                    "ended_ts": att["ended_ts"],
                    "ended_field": "ended_ts",
                }
            )

    rec = _reconcile_streams_and_dispatches(
        experiment_id=exp_id,
        executor_repo=exec_repo,
        batch_id=batch_id,
        cutoff_ts=cutoff_ts,
        cell_ids=cell_ids,
        pack_streams=pack_streams,
        pack_attempts=norm_attempts,
        wit=wit,
        witness_verified=witness_verified,
        require_contiguous_witness_seqs=True,
    )

    all_reasons: list[dict[str, Any]] = list(wit_reasons) + list(
        rec["batch_reasons"]
    )
    cell_reasons = rec["cell_reasons"]
    isolated_cells = rec["isolated_cells"]
    budget_unverified_cells = rec["budget_unverified_cells"]

    run_keys = {
        (c["cell_id"], c["run_id"])
        for c in clean_cells
        if c["run_id"] is not None
    }
    ctrl_attempt_keys = {
        (c["cell_id"], c["run_id"], a["dispatch_id"])
        for c in clean_cells
        if c["run_id"] is not None
        for a in c["attempts"]
    }
    ctrl_material_keys: set[tuple[str, str | None, str]] = {
        (c["cell_id"], c["run_id"], mref["ref_id"])
        for c in clean_cells
        for mref in c["material_refs"]
    }
    ctrl_output_keys = {
        (c["cell_id"], c["run_id"], c["output_version"])
        for c in clean_cells
        if c["run_id"] is not None and c["output_version"] is not None
    }

    valid_atts, att_breasons, att_creasons, revoked_targets = (
        _evaluate_attestations(
            atts,
            experiment_id=exp_id,
            executor_repo=exec_repo,
            batch_id=batch_id,
            observation_id=obs_id,
            cutoff_ts=cutoff_ts,
            cell_set=cell_set,
            run_keys=run_keys,
            producer_ids=producer_ids,
            holder_ref=clean_man["holder_ref"],
            attempt_keys=ctrl_attempt_keys,
            material_keys=ctrl_material_keys,
            output_keys=ctrl_output_keys,
        )
    )
    all_reasons.extend(att_breasons)
    for cid, rlist in att_creasons.items():
        cell_reasons[cid].extend(rlist)

    dispositions: dict[str, dict[str, Any]] = {}
    receipt_keys: dict[str, dict[str, Any]] = {}
    extra_isolated = False

    for c_idx, cell in enumerate(clean_cells):
        cid = cell["cell_id"]
        bp = cell["budget_policy"]
        c_disps = [
            d
            for d in rec["dispatch_ledger"].values()
            if d["cell_id"] == cid and not d["isolated"]
        ]
        c_all_disps = [
            d for d in rec["dispatch_ledger"].values() if d["cell_id"] == cid
        ]
        c_charged = sum(d["charged"] for d in c_disps)
        c_pending = sum(d["pending"] for d in c_disps)
        c_lower = sum(d["lower_bound"] for d in c_all_disps)
        c_failed_disps = sum(1 for d in c_all_disps if d["known_failure"])

        c_viol = bool(cell["usage"]["budget_violation"])
        if c_charged > bp["scenario_tool_cap"]:
            c_viol = True
            r = _make_reason(
                "scenario_budget_cap_exceeded",
                f"cells[{c_idx}].usage.tool_attempts_charged",
                "cell",
                cid,
            )
            all_reasons.append(r)
            cell_reasons[cid].append(r)

        t_seq = cell["turn_seq"]
        if t_seq == 1:
            if c_charged > bp["turn_tool_cap"]:
                c_viol = True
                r = _make_reason(
                    "turn_budget_cap_exceeded",
                    f"cells[{c_idx}].usage.tool_attempts_charged",
                    "cell",
                    cid,
                )
                all_reasons.append(r)
                cell_reasons[cid].append(r)
        elif t_seq is not None and t_seq > 1:
            by_turn: dict[str, int] = {}
            for d in c_disps:
                tk = (
                    d["turn_id"]
                    if d["turn_id"] is not None
                    else (
                        str(d["turn_seq"])
                        if d["turn_seq"] is not None
                        else None
                    )
                )
                if tk is not None:
                    by_turn[tk] = by_turn.get(tk, 0) + d["charged"]
            turn_over = (
                any(cnt > bp["turn_tool_cap"] for cnt in by_turn.values())
                or c_charged > bp["turn_tool_cap"] * t_seq
            )
            if turn_over:
                c_viol = True
                r = _make_reason(
                    "turn_budget_cap_exceeded",
                    f"cells[{c_idx}].usage.tool_attempts_charged",
                    "cell",
                    cid,
                )
                all_reasons.append(r)
                cell_reasons[cid].append(r)

        c_isolated = cid in isolated_cells or rec["global_isolated"]
        if (
            cid in budget_unverified_cells
            or rec["global_budget_unverified"]
            or c_isolated
            or not witness_verified
        ):
            c_budget = "unverified"
        elif c_viol:
            c_budget = "violated"
        else:
            c_budget = "verified"

        run_rec, cell_levels, ev_reasons, ev_iso = (
            _audit_control_cell_evidence(
                cell_idx=c_idx,
                cell=cell,
                valid_atts=valid_atts,
                revoked_targets=revoked_targets,
                cell_budget=c_budget,
                cell_isolated=c_isolated,
                witness_verified=witness_verified,
            )
        )
        if ev_iso:
            c_isolated = True
            extra_isolated = True
            c_budget = "unverified"
            if run_rec is not None:
                run_rec["admitted"] = False
        all_reasons.extend(ev_reasons)
        cell_reasons[cid].extend(ev_reasons)

        run_list = [] if run_rec is None else [run_rec]
        obs_mode_summary = (
            None if run_rec is None else cell["observation_mode"]
        )
        c_admitted = (
            run_rec is not None
            and witness_verified
            and not c_isolated
            and c_budget == "verified"
            and len(cell_reasons[cid]) == 0
            and run_rec["admitted"] is True
        )
        c_known_failures = (
            c_failed_disps
            if c_failed_disps > 0
            else (1 if cell["terminal_status"] in _FAILED_OUTCOMES else 0)
        )

        clean_creasons = _dedup_reasons(cell_reasons[cid])
        primary_disp = _primary_disposition(
            progress_state=cell["progress_state"],
            isolated=c_isolated,
            budget=c_budget,
            admitted=c_admitted,
            observation_mode=obs_mode_summary,
            evidence_levels=cell_levels,
            reasons=clean_creasons,
        )

        dispositions[cid] = {
            "cell_id": cid,
            "experiment_id": exp_id,
            "executor_repo": exec_repo,
            "observation_id": obs_id,
            "batch_id": batch_id,
            "batch_revision": batch_rev,
            "scenario_id": cell["scenario_id"],
            "question_id": cell["question_id"],
            "replicate_id": cell["replicate_id"],
            "arm_id": cell["arm_id"],
            "progress_state": cell["progress_state"],
            "terminal_status": cell["terminal_status"],
            "observation_mode": obs_mode_summary,
            "disposition": primary_disp,
            "admitted": c_admitted,
            "isolated": c_isolated,
            "budget": c_budget,
            "budget_violation": c_viol,
            "charged": c_charged,
            "pending": c_pending,
            "charged_lower_bound": c_lower,
            "known_failures": c_known_failures,
            "zero_call_verified": rec["zero_status_by_cell"][cid],
            "evidence_levels": cell_levels,
            "runs": run_list,
            "reasons": clean_creasons,
        }

        receipt_keys[cid] = _make_receipt_key(
            experiment_id=exp_id,
            executor_repo=exec_repo,
            observation_id=obs_id,
            batch_id=batch_id,
            batch_revision=batch_rev,
            cell_id=cid,
            run_id=cell["run_id"],
            manifest_sha256=manifest_sha,
            receipt_digest=(
                None if run_rec is None else cell["record_digest"]
            ),
            config_digest=None,
            input_digest=cell["input_digest"],
            output_digest=cell["output_digest"],
            output_version=cell["output_version"],
            presentation_digest=(
                None if run_rec is None else run_rec["presentation_digest"]
            ),
            witness_ref=clean_man["witness_ref"],
        )

    return _finalize_audit(
        source_kind="manuscript_control",
        experiment_id=exp_id,
        executor_repo=exec_repo,
        observation_id=obs_id,
        batch_id=batch_id,
        batch_revision=batch_rev,
        plan_digest=clean_man["plan_digest"],
        projection_digest=clean_man["projection_digest"],
        manifest_sha256=manifest_sha,
        cutoff_ts=cutoff_ts,
        witness_ref=clean_man["witness_ref"],
        witness_verified=witness_verified,
        witness_custodian_id=wit["custodian_id"],
        witness_source_origin=wit["source_origin"],
        rec=rec,
        dispositions=dispositions,
        receipt_keys=receipt_keys,
        all_reasons=all_reasons,
        extra_isolated=extra_isolated,
    )


# ---------------------------------------------------------------------------
# Stable public helpers for downstream cross-batch & revision modules
# ---------------------------------------------------------------------------

AUDIT_SNAPSHOT_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "audit_protocol_version",
        "source_kind",
        "experiment_id",
        "executor_repo",
        "observation_id",
        "batch_id",
        "batch_revision",
        "plan_digest",
        "projection_digest",
        "manifest_sha256",
        "cutoff_ts",
        "witness_ref",
        "witness_verified",
        "witness_custodian_id",
        "witness_source_origin",
        "budget",
        "admitted",
        "isolated",
        "charged",
        "pending",
        "charged_lower_bound",
        "known_failures",
        "budget_violation",
        "missing_streams",
        "unregistered_streams",
        "missing_dispatches",
        "unwitnessed_dispatches",
        "isolated_dispatches",
        "deduplicated_dispatches",
        "zero_call_verified_cells",
        "zero_call_unverified_cells",
        "dispositions",
        "receipt_keys",
        "dispatch_ledger",
        "stream_ledger",
        "reasons",
        "audit_digest",
    }
)


def make_reason(
    code: str,
    path: str,
    object_kind: str,
    object_id: str | None = None,
) -> dict[str, Any]:
    """Build a canonical sanitized reason entry."""
    return _make_reason(code, path, object_kind, object_id)


def dedup_reasons(
    reasons: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Deduplicate and canonically sort reason entries."""
    plain = [
        {
            "code": str(r["code"]),
            "path": str(r["path"]),
            "object_kind": str(r["object_kind"]),
            "object_id": (
                None if r["object_id"] is None else str(r["object_id"])
            ),
        }
        for r in reasons
    ]
    return _dedup_reasons(plain)


def freeze_value(value: Any) -> Any:
    """Recursively freeze mappings and sequences into immutable snapshots."""
    return _freeze(value)


def thaw_value(value: Any, path: str = "$") -> Any:
    """Recursively convert frozen snapshots to plain JSON-safe values."""
    return _thaw(value, path)


def reject_bot_fields(value: Any, path: str = "$") -> None:
    """Reject any Bot-only keys recursively inside Manuscript structures."""
    _reject_bot_fields(value, path)


def _is_valid_stream_label(item: Any) -> bool:
    if not isinstance(item, str) or len(item) > 386:
        return False
    colons = [idx for idx, ch in enumerate(item) if ch == ":"]
    if len(colons) < 2:
        return False
    for a_idx, i in enumerate(colons):
        if i == 0 or i > 128 or not _ID_RE.fullmatch(item[:i]):
            continue
        next_idx = a_idx + 1
        mid_start = i + 1
        for j in colons[next_idx:]:
            mid_len = j - mid_start
            tail_start = j + 1
            tail_len = len(item) - tail_start
            if mid_len == 0 or mid_len > 128:
                continue
            if tail_len == 0 or tail_len > 128:
                continue
            if _ID_RE.fullmatch(item[mid_start:j]) and _ID_RE.fullmatch(
                item[tail_start:]
            ):
                return True
    return False


def _validate_audit_snapshot_meta(
    plain: Mapping[str, Any], path: str
) -> None:
    if _req_int(plain["schema_version"], f"{path}.schema_version") != (
        SCHEMA_VERSION
    ):
        raise AuditError(
            "invalid_format", f"{path}.schema_version"
        ) from None
    if plain["audit_protocol_version"] != AUDIT_PROTOCOL_VERSION:
        raise AuditError(
            "invalid_format", f"{path}.audit_protocol_version"
        ) from None
    _opt_reason(
        plain["witness_source_origin"], f"{path}.witness_source_origin"
    )
    for int_field in (
        "charged",
        "pending",
        "charged_lower_bound",
        "known_failures",
    ):
        _req_int(plain[int_field], f"{path}.{int_field}", minimum=0)
    for bool_field in (
        "witness_verified",
        "admitted",
        "isolated",
        "budget_violation",
    ):
        _req_bool(plain[bool_field], f"{path}.{bool_field}")
    for stream_field in ("missing_streams", "unregistered_streams"):
        seq = _req_seq(plain[stream_field], f"{path}.{stream_field}")
        for idx, item in enumerate(seq):
            if not _is_valid_stream_label(item):
                raise AuditError(
                    "invalid_format", f"{path}.{stream_field}[{idx}]"
                ) from None
    for id_list_field in (
        "missing_dispatches",
        "unwitnessed_dispatches",
        "isolated_dispatches",
        "deduplicated_dispatches",
        "zero_call_verified_cells",
        "zero_call_unverified_cells",
    ):
        seq = _req_seq(plain[id_list_field], f"{path}.{id_list_field}")
        for idx, item in enumerate(seq):
            _req_id(item, f"{path}.{id_list_field}[{idx}]")


def verify_audit_integrity(
    audit: Audit | Mapping[str, Any], path: str = "$"
) -> str:
    """Recompute and verify canonical audit_digest on an Audit or snapshot."""
    if isinstance(audit, Audit):
        plain = audit.to_dict()
    elif isinstance(audit, Mapping):
        plain = _thaw(audit, path)
        _req_closed(plain, AUDIT_SNAPSHOT_KEYS, path)
        _validate_audit_snapshot_meta(plain, path)
    else:
        raise AuditError("invalid_format", path) from None
    supplied = _req_sha256(plain["audit_digest"], f"{path}.audit_digest")
    body = {k: v for k, v in plain.items() if k != "audit_digest"}
    computed = audit_common.canonical_json_digest(body)
    if computed != supplied:
        raise AuditError(
            "audit_digest_mismatch", f"{path}.audit_digest"
        ) from None
    return computed
