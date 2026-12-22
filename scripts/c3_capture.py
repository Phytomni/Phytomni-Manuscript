"""Independent C3 v2 capture reconstruction, deduplication, and pairing.

Reconstructs authorized Web Task 20 JSONL exports and raw C3 v2 JSON bundles
without importing Phytomni-Bot runtime code or accepting legacy v1 aliases.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import c3_contract as c3

_HEX64_RE = re.compile(r"[a-f0-9]{64}", re.ASCII)
_EXPECTED_STATES = frozenset({"any", "collected", "unverified"})
_REBIND_REASONS = frozenset({"citation_renumber"})
_REGISTRY_TOP_KEYS = frozenset({"entries", "bundle_metadata"})
_REGISTRY_ENTRY_REQ = frozenset(
    {"question_id", "condition", "replicate_id", "answer_identity"}
)
_REGISTRY_ENTRY_OPT = frozenset(
    {
        "primary_revision",
        "expected_verification_id",
        "expected_content_sha256",
        "expected_answer_sha256",
        "expected_state",
        "rebound_from",
    }
)
_META_REQ = frozenset({"scope_summary", "material_summary"})
_META_OPT = frozenset({"answer_text"})
_PROVENANCE_JSONL = frozenset({"stream", "history"})

IdentityKey = tuple[Any, ...]
StreamKey = tuple[str, str, str]
SlotKey = tuple[str, str, str]


@dataclass(frozen=True)
class CapturedRecord:
    """Validated C3 v2 record reconstructed from one or more sources."""

    question_id: str
    condition: str
    replicate_id: str
    answer_identity: dict[str, Any]
    identity_key: IdentityKey
    answer_sha256: str
    verification_id: str | None
    record_kind: str | None
    parent_verification_id: str | None
    bundle_state: str
    inventory_status: str
    verification_status: str
    incomplete_reason: str | None
    claim_count: int
    row_count: int
    content_sha256: str | None
    reconstructed_digest: str
    provenances: tuple[str, ...]
    batch_ids: tuple[str, ...]
    claims: tuple[dict[str, Any], ...]
    evidence: tuple[dict[str, Any], ...]
    scope_summary: str | None
    material_summary: tuple[dict[str, Any], ...] | None
    primary_sample_key: SlotKey
    is_primary: bool
    role: str
    status: str
    digest_verified: bool
    parent_bindings_verified: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into a JSON-safe mapping for capture exports."""
        return {
            "question_id": self.question_id,
            "condition": self.condition,
            "replicate_id": self.replicate_id,
            "answer_identity": self.answer_identity,
            "answer_sha256": self.answer_sha256,
            "verification_id": self.verification_id,
            "record_kind": self.record_kind,
            "parent_verification_id": self.parent_verification_id,
            "bundle_state": self.bundle_state,
            "inventory_status": self.inventory_status,
            "verification_status": self.verification_status,
            "incomplete_reason": self.incomplete_reason,
            "claim_count": self.claim_count,
            "row_count": self.row_count,
            "content_sha256": self.content_sha256,
            "reconstructed_digest": self.reconstructed_digest,
            "provenances": list(self.provenances),
            "batch_ids": list(self.batch_ids),
            "claim_inventory": list(self.claims),
            "claim_evidence": list(self.evidence),
            "scope_summary": self.scope_summary,
            "material_summary": (
                None
                if self.material_summary is None
                else list(self.material_summary)
            ),
            "is_primary": self.is_primary,
            "role": self.role,
            "status": self.status,
            "digest_verified": self.digest_verified,
            "parent_bindings_verified": self.parent_bindings_verified,
        }


@dataclass(frozen=True)
class QuarantinedRecord:
    """Rejected, conflicting, unknown, truncated, or tampered capture item."""

    reason_code: str
    detail: str
    provenance_scope: str | None = None
    batch_id: str | None = None
    record_id: str | None = None
    question_id: str | None = None
    answer_identity: dict[str, Any] | None = None
    primary_sample_key: SlotKey | None = None
    raw_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize quarantined item into a JSON-safe mapping."""
        return {
            "reason_code": self.reason_code,
            "detail": self.detail,
            "provenance_scope": self.provenance_scope,
            "batch_id": self.batch_id,
            "record_id": self.record_id,
            "question_id": self.question_id,
            "answer_identity": self.answer_identity,
            "primary_sample_key": (
                None
                if self.primary_sample_key is None
                else list(self.primary_sample_key)
            ),
            "raw_digest": self.raw_digest,
        }


@dataclass(frozen=True)
class UnmatchedEntry:
    """Pre-registered slot lacking a valid primary or expected capture."""

    question_id: str
    condition: str
    replicate_id: str
    reason_code: str
    detail: str
    expected_identity: dict[str, Any]
    primary_revision: int | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize unmatched expectation into a JSON-safe mapping."""
        return {
            "question_id": self.question_id,
            "condition": self.condition,
            "replicate_id": self.replicate_id,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "expected_identity": self.expected_identity,
            "primary_revision": self.primary_revision,
        }


@dataclass(frozen=True)
class CaptureResult:
    """Structured output of C3 v2 capture reconstruction and pairing."""

    samples: tuple[CapturedRecord, ...]
    unverified: tuple[CapturedRecord, ...]
    supplements: tuple[CapturedRecord, ...]
    rechecks: tuple[CapturedRecord, ...]
    archived: tuple[CapturedRecord, ...]
    unknown: tuple[QuarantinedRecord, ...]
    conflicts: tuple[QuarantinedRecord, ...]
    rejected_supplements: tuple[QuarantinedRecord, ...]
    unmatched: tuple[UnmatchedEntry, ...]

    @property
    def primary_count(self) -> int:
        """Return count of paired primary collected adjudication samples."""
        return len(self.samples)

    @property
    def quarantined(self) -> tuple[QuarantinedRecord, ...]:
        """Return all quarantined records across unknown, conflicts, and supplements."""
        return self.unknown + self.conflicts + self.rejected_supplements

    def to_dict(self) -> dict[str, Any]:
        """Serialize capture result into a deterministic JSON-safe dictionary."""
        return {
            "schema_version": c3.SCHEMA_VERSION,
            "samples": [item.to_dict() for item in self.samples],
            "unverified": [item.to_dict() for item in self.unverified],
            "supplements": [item.to_dict() for item in self.supplements],
            "rechecks": [item.to_dict() for item in self.rechecks],
            "archived": [item.to_dict() for item in self.archived],
            "unknown": [item.to_dict() for item in self.unknown],
            "conflicts": [item.to_dict() for item in self.conflicts],
            "rejected_supplements": [
                item.to_dict() for item in self.rejected_supplements
            ],
            "unmatched": [item.to_dict() for item in self.unmatched],
            "denominators": {
                "primary_samples": len(self.samples),
                "unverified": len(self.unverified),
                "supplements": len(self.supplements),
                "rechecks": len(self.rechecks),
                "archived": len(self.archived),
                "unknown": len(self.unknown),
                "conflicts": len(self.conflicts),
                "rejected_supplements": len(self.rejected_supplements),
                "unmatched": len(self.unmatched),
            },
        }


@dataclass(frozen=True)
class _RebindTarget:
    identity_key: IdentityKey
    verification_id: str | None
    reason: str


@dataclass(frozen=True)
class _RegistryEntry:
    question_id: str
    condition: str
    replicate_id: str
    slot_key: SlotKey
    expected_identity: dict[str, Any]
    primary_identity_key: IdentityKey
    stream_key: StreamKey | None
    primary_revision: int | None
    expected_verification_id: str | None
    expected_content_sha256: str | None
    expected_answer_sha256: str | None
    expected_state: str
    rebound_from: tuple[_RebindTarget, ...]


@dataclass(frozen=True)
class _BundleMeta:
    scope_summary: str
    material_summary: list[dict[str, Any]]
    answer_text: str | None


@dataclass(frozen=True)
class _Registry:
    entries: tuple[_RegistryEntry, ...]
    by_primary_key: dict[IdentityKey, _RegistryEntry]
    by_rebind_key: dict[IdentityKey, tuple[_RegistryEntry, _RebindTarget]]
    by_stream_key: dict[StreamKey, _RegistryEntry]
    bundle_metadata: dict[str, _BundleMeta]


@dataclass(frozen=True)
class _ParsedRecord:
    answer_identity: dict[str, Any]
    identity_key: IdentityKey
    stream_key: StreamKey | None
    answer_sha256: str
    verification_id: str | None
    record_kind: str | None
    parent_verification_id: str | None
    bundle_state: str
    inventory_status: str
    verification_status: str
    incomplete_reason: str | None
    claim_count: int
    row_count: int
    content_sha256: str | None
    body_digest: str
    reconstructed_digest: str
    digest_verified: bool
    provenance_scope: str
    batch_id: str | None
    record_id: str | None
    claims: tuple[dict[str, Any], ...]
    evidence: tuple[dict[str, Any], ...]
    scope_summary: str | None
    material_summary: tuple[dict[str, Any], ...] | None


def _reject_legacy_aliases_recursive(node: Any, path: str) -> None:
    if isinstance(node, Mapping):
        for key in sorted(node):
            if key in c3.LEGACY_ALIASES:
                raise c3.C3ContractError(
                    c3.REASON_INVALID_FORMAT,
                    f"{path}.{key}" if path else key,
                    f"legacy alias forbidden: {key}",
                )
            _reject_legacy_aliases_recursive(
                node[key], f"{path}.{key}" if path else str(key)
            )
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _reject_legacy_aliases_recursive(item, f"{path}[{idx}]")


def _req_non_empty_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise c3.C3ContractError(
            c3.REASON_INVALID_FORMAT, path, "expected non-blank string"
        )
    return value


def _req_opt_hex64(value: Any, path: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
        raise c3.C3ContractError(
            c3.REASON_INVALID_FORMAT,
            path,
            "expected 64-char lowercase hex SHA-256",
        )
    return value


def _req_nonneg_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise c3.C3ContractError(
            c3.REASON_INVALID_FORMAT, path, "expected integer >= 0"
        )
    return value


def _identity_key_of(identity: Mapping[str, Any]) -> IdentityKey:
    if identity["kind"] == "v2":
        return (
            "v2",
            identity["execution_id"],
            identity["message_id"],
            identity["output_revision"],
        )
    return ("non_v2", identity["answer_id"])


def _stream_key_of(identity: Mapping[str, Any]) -> StreamKey | None:
    if identity["kind"] == "v2":
        return ("v2", identity["execution_id"], identity["message_id"])
    return None


def _check_mapping_keys(
    obj: Any,
    required: frozenset[str],
    optional: frozenset[str],
    path: str,
) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise c3.C3ContractError(
            c3.REASON_INVALID_FORMAT, path, "expected JSON object"
        )
    allowed = required | optional
    for key in sorted(obj):
        if key in c3.LEGACY_ALIASES:
            raise c3.C3ContractError(
                c3.REASON_INVALID_FORMAT,
                f"{path}.{key}",
                f"legacy alias forbidden: {key}",
            )
        if key not in allowed:
            raise c3.C3ContractError(
                c3.REASON_INVALID_FORMAT,
                f"{path}.{key}",
                f"unexpected field: {key}",
            )
    for key in sorted(required):
        if key not in obj:
            raise c3.C3ContractError(
                c3.REASON_INVALID_FORMAT,
                f"{path}.{key}",
                f"missing required field: {key}",
            )
    return obj


def _parse_rebind_target(raw: Any, path: str) -> _RebindTarget:
    if not isinstance(raw, Mapping):
        raise c3.C3ContractError(
            c3.REASON_INVALID_FORMAT, path, "expected rebind mapping"
        )
    kind = raw.get("kind")
    if kind == "v2":
        obj = _check_mapping_keys(
            raw,
            frozenset(
                {"kind", "execution_id", "message_id", "output_revision", "reason"}
            ),
            frozenset({"verification_id"}),
            path,
        )
        key: IdentityKey = (
            "v2",
            _req_non_empty_str(obj["execution_id"], f"{path}.execution_id"),
            _req_non_empty_str(obj["message_id"], f"{path}.message_id"),
            _req_nonneg_int(obj["output_revision"], f"{path}.output_revision"),
        )
    elif kind == "non_v2":
        obj = _check_mapping_keys(
            raw,
            frozenset({"kind", "answer_id", "reason"}),
            frozenset({"verification_id"}),
            path,
        )
        key = (
            "non_v2",
            _req_non_empty_str(obj["answer_id"], f"{path}.answer_id"),
        )
    else:
        raise c3.C3ContractError(
            c3.REASON_INVALID_FORMAT,
            f"{path}.kind",
            "expected 'v2' or 'non_v2'",
        )
    reason = obj["reason"]
    if reason not in _REBIND_REASONS:
        raise c3.C3ContractError(
            c3.REASON_INVALID_FORMAT,
            f"{path}.reason",
            f"expected one of {sorted(_REBIND_REASONS)}",
        )
    ver_id = obj.get("verification_id")
    if ver_id is not None:
        ver_id = _req_non_empty_str(ver_id, f"{path}.verification_id")
    return _RebindTarget(identity_key=key, verification_id=ver_id, reason=reason)


def _parse_registry(registry: Mapping[str, Any]) -> _Registry:
    top = _check_mapping_keys(
        registry, frozenset({"entries"}), _REGISTRY_TOP_KEYS, "registry"
    )
    _reject_legacy_aliases_recursive(top, "registry")
    raw_entries = top["entries"]
    if not isinstance(raw_entries, Sequence) or isinstance(
        raw_entries, (str, bytes, bytearray)
    ):
        raise c3.C3ContractError(
            c3.REASON_INVALID_FORMAT, "registry.entries", "expected sequence"
        )

    entries: list[_RegistryEntry] = []
    by_slot: set[SlotKey] = set()
    by_primary_key: dict[IdentityKey, _RegistryEntry] = {}
    by_rebind_key: dict[IdentityKey, tuple[_RegistryEntry, _RebindTarget]] = {}
    by_stream_key: dict[StreamKey, _RegistryEntry] = {}

    for idx, raw_entry in enumerate(raw_entries):
        path = f"registry.entries[{idx}]"
        entry = _check_mapping_keys(
            raw_entry, _REGISTRY_ENTRY_REQ, _REGISTRY_ENTRY_OPT, path
        )
        question_id = _req_non_empty_str(
            entry["question_id"], f"{path}.question_id"
        )
        condition = _req_non_empty_str(entry["condition"], f"{path}.condition")
        replicate_id = _req_non_empty_str(
            entry["replicate_id"], f"{path}.replicate_id"
        )
        slot_key: SlotKey = (question_id, condition, replicate_id)
        if slot_key in by_slot:
            raise c3.C3ContractError(
                c3.REASON_IDENTIFIER_CONFLICT,
                path,
                f"duplicate registry slot: {slot_key}",
            )
        by_slot.add(slot_key)

        raw_ident = entry["answer_identity"]
        if not isinstance(raw_ident, Mapping):
            raise c3.C3ContractError(
                c3.REASON_INVALID_FORMAT,
                f"{path}.answer_identity",
                "expected mapping",
            )
        kind = raw_ident.get("kind")
        if kind == "v2":
            ident = _check_mapping_keys(
                raw_ident,
                frozenset({"kind", "execution_id", "message_id"}),
                frozenset(),
                f"{path}.answer_identity",
            )
            exec_id = _req_non_empty_str(
                ident["execution_id"], f"{path}.answer_identity.execution_id"
            )
            msg_id = _req_non_empty_str(
                ident["message_id"], f"{path}.answer_identity.message_id"
            )
            if "primary_revision" not in entry or entry["primary_revision"] is None:
                raise c3.C3ContractError(
                    c3.REASON_INVALID_FORMAT,
                    f"{path}.primary_revision",
                    "v2 registry entry requires primary_revision",
                )
            primary_rev: int | None = _req_nonneg_int(
                entry["primary_revision"], f"{path}.primary_revision"
            )
            stream_key: StreamKey | None = ("v2", exec_id, msg_id)
            primary_key: IdentityKey = ("v2", exec_id, msg_id, primary_rev)
            exp_ident: dict[str, Any] = {
                "kind": "v2",
                "execution_id": exec_id,
                "message_id": msg_id,
            }
        elif kind == "non_v2":
            ident = _check_mapping_keys(
                raw_ident,
                frozenset({"kind", "answer_id"}),
                frozenset(),
                f"{path}.answer_identity",
            )
            ans_id = _req_non_empty_str(
                ident["answer_id"], f"{path}.answer_identity.answer_id"
            )
            if entry.get("primary_revision") is not None:
                raise c3.C3ContractError(
                    c3.REASON_INVALID_FORMAT,
                    f"{path}.primary_revision",
                    "non_v2 registry entry forbids primary_revision",
                )
            primary_rev = None
            stream_key = None
            primary_key = ("non_v2", ans_id)
            exp_ident = {"kind": "non_v2", "answer_id": ans_id}
        else:
            raise c3.C3ContractError(
                c3.REASON_INVALID_FORMAT,
                f"{path}.answer_identity.kind",
                "expected 'v2' or 'non_v2'",
            )

        expected_state = entry.get("expected_state", "any")
        if expected_state not in _EXPECTED_STATES:
            raise c3.C3ContractError(
                c3.REASON_INVALID_FORMAT,
                f"{path}.expected_state",
                f"expected one of {sorted(_EXPECTED_STATES)}",
            )
        exp_ver_id = entry.get("expected_verification_id")
        if exp_ver_id is not None:
            exp_ver_id = _req_non_empty_str(
                exp_ver_id, f"{path}.expected_verification_id"
            )
        exp_content_sha = _req_opt_hex64(
            entry.get("expected_content_sha256"),
            f"{path}.expected_content_sha256",
        )
        exp_answer_sha = _req_opt_hex64(
            entry.get("expected_answer_sha256"),
            f"{path}.expected_answer_sha256",
        )

        rebinds: list[_RebindTarget] = []
        raw_rebinds = entry.get("rebound_from", ())
        if not isinstance(raw_rebinds, Sequence) or isinstance(
            raw_rebinds, (str, bytes, bytearray)
        ):
            raise c3.C3ContractError(
                c3.REASON_INVALID_FORMAT,
                f"{path}.rebound_from",
                "expected sequence",
            )
        for r_idx, raw_rb in enumerate(raw_rebinds):
            target = _parse_rebind_target(
                raw_rb, f"{path}.rebound_from[{r_idx}]"
            )
            if target.identity_key == primary_key:
                raise c3.C3ContractError(
                    c3.REASON_IDENTIFIER_CONFLICT,
                    f"{path}.rebound_from[{r_idx}]",
                    "rebound_from cannot match primary identity",
                )
            rebinds.append(target)

        reg_entry = _RegistryEntry(
            question_id=question_id,
            condition=condition,
            replicate_id=replicate_id,
            slot_key=slot_key,
            expected_identity=exp_ident,
            primary_identity_key=primary_key,
            stream_key=stream_key,
            primary_revision=primary_rev,
            expected_verification_id=exp_ver_id,
            expected_content_sha256=exp_content_sha,
            expected_answer_sha256=exp_answer_sha,
            expected_state=expected_state,
            rebound_from=tuple(rebinds),
        )
        if primary_key in by_primary_key:
            raise c3.C3ContractError(
                c3.REASON_IDENTIFIER_CONFLICT,
                f"{path}.answer_identity",
                "duplicate primary identity in registry",
            )
        by_primary_key[primary_key] = reg_entry
        if stream_key is not None:
            if stream_key in by_stream_key:
                raise c3.C3ContractError(
                    c3.REASON_IDENTIFIER_CONFLICT,
                    f"{path}.answer_identity",
                    "duplicate v2 stream identity in registry",
                )
            by_stream_key[stream_key] = reg_entry
        for target in reg_entry.rebound_from:
            if target.identity_key in by_rebind_key:
                raise c3.C3ContractError(
                    c3.REASON_IDENTIFIER_CONFLICT,
                    f"{path}.rebound_from",
                    "duplicate rebound_from identity in registry",
                )
            by_rebind_key[target.identity_key] = (reg_entry, target)
        entries.append(reg_entry)

    for rebind_key, (owner_entry, _) in by_rebind_key.items():
        if rebind_key in by_primary_key:
            raise c3.C3ContractError(
                c3.REASON_IDENTIFIER_CONFLICT,
                "registry.entries",
                (
                    f"rebound_from identity {rebind_key} on slot "
                    f"{owner_entry.slot_key} collides with a primary identity"
                ),
            )
        if rebind_key[0] == "v2":
            rb_stream: StreamKey = (
                rebind_key[0],
                rebind_key[1],
                rebind_key[2],
            )
            stream_owner = by_stream_key.get(rb_stream)
            if stream_owner is not None and stream_owner is not owner_entry:
                raise c3.C3ContractError(
                    c3.REASON_IDENTIFIER_CONFLICT,
                    "registry.entries",
                    (
                        f"rebound_from stream {rb_stream} on slot "
                        f"{owner_entry.slot_key} collides with stream on slot "
                        f"{stream_owner.slot_key}"
                    ),
                )

    bundle_meta: dict[str, _BundleMeta] = {}
    raw_meta = top.get("bundle_metadata", {})
    if not isinstance(raw_meta, Mapping):
        raise c3.C3ContractError(
            c3.REASON_INVALID_FORMAT,
            "registry.bundle_metadata",
            "expected mapping",
        )
    for ver_id, meta_obj in raw_meta.items():
        m_path = f"registry.bundle_metadata.{ver_id}"
        clean_ver_id = _req_non_empty_str(ver_id, m_path)
        checked = _check_mapping_keys(meta_obj, _META_REQ, _META_OPT, m_path)
        scope_summary = _req_non_empty_str(
            checked["scope_summary"], f"{m_path}.scope_summary"
        )
        mat_summary = checked["material_summary"]
        if not isinstance(mat_summary, list):
            raise c3.C3ContractError(
                c3.REASON_INVALID_FORMAT,
                f"{m_path}.material_summary",
                "expected list",
            )
        ans_text = checked.get("answer_text")
        if ans_text is not None and not isinstance(ans_text, str):
            raise c3.C3ContractError(
                c3.REASON_INVALID_FORMAT,
                f"{m_path}.answer_text",
                "expected string",
            )
        bundle_meta[clean_ver_id] = _BundleMeta(
            scope_summary=scope_summary,
            material_summary=list(mat_summary),
            answer_text=ans_text,
        )

    return _Registry(
        entries=tuple(entries),
        by_primary_key=by_primary_key,
        by_rebind_key=by_rebind_key,
        by_stream_key=by_stream_key,
        bundle_metadata=bundle_meta,
    )


def _strip_single_eol(raw_line: bytes) -> bytes:
    if raw_line.endswith(b"\r\n"):
        return raw_line[:-2]
    if raw_line.endswith(b"\n"):
        return raw_line[:-1]
    return raw_line


def _record_body_digest(
    *,
    answer_identity: Mapping[str, Any],
    verification_id: str | None,
    record_kind: str | None,
    parent_verification_id: str | None,
    bundle_state: str,
    inventory_status: str,
    verification_status: str,
    incomplete_reason: str | None,
    claim_count: int,
    row_count: int,
    content_sha256: str | None,
    claims: Sequence[Mapping[str, Any]],
    evidence: Sequence[Mapping[str, Any]],
) -> str:
    payload = {
        "answer_identity": dict(answer_identity),
        "bundle_state": bundle_state,
        "claim_count": claim_count,
        "claim_evidence": list(evidence),
        "claim_inventory": list(claims),
        "content_sha256": content_sha256,
        "incomplete_reason": incomplete_reason,
        "inventory_status": inventory_status,
        "parent_verification_id": parent_verification_id,
        "record_kind": record_kind,
        "row_count": row_count,
        "verification_id": verification_id,
        "verification_status": verification_status,
    }
    return audit_common.canonical_json_digest(payload)


def _build_full_bundle_dict(
    *,
    header: Mapping[str, Any],
    claims: Sequence[Mapping[str, Any]],
    evidence: Sequence[Mapping[str, Any]],
    meta: _BundleMeta,
) -> dict[str, Any]:
    return {
        "schema_version": c3.SCHEMA_VERSION,
        "answer_identity": header["answer_identity"],
        "verification_id": header["verification_id"],
        "record_kind": header["record_kind"],
        "parent_verification_id": header["parent_verification_id"],
        "scope_summary": meta.scope_summary,
        "inventory_status": header["inventory_status"],
        "verification_status": header["verification_status"],
        "incomplete_reason": header["incomplete_reason"],
        "claim_count": header["claim_count"],
        "row_count": header["row_count"],
        "material_summary": meta.material_summary,
        "claim_inventory": list(claims),
        "claim_evidence": list(evidence),
    }


def _quarantine_from_record(
    rec: _ParsedRecord,
    reason_code: str,
    detail: str,
    *,
    entry: _RegistryEntry | None = None,
) -> QuarantinedRecord:
    return QuarantinedRecord(
        reason_code=reason_code,
        detail=detail,
        provenance_scope=rec.provenance_scope,
        batch_id=rec.batch_id,
        record_id=rec.record_id,
        question_id=None if entry is None else entry.question_id,
        answer_identity=dict(rec.answer_identity),
        primary_sample_key=None if entry is None else entry.slot_key,
        raw_digest=rec.content_sha256 or rec.body_digest,
    )


def _parse_raw_bundle(
    raw_line: bytes,
    meta_map: Mapping[str, _BundleMeta],
    line_idx: int,
) -> tuple[_ParsedRecord | None, QuarantinedRecord | None]:
    try:
        bundle = c3.read_bundle(raw_line)
    except c3.C3ContractError as exc:
        return (
            None,
            QuarantinedRecord(
                reason_code=exc.reason_code,
                detail=f"line[{line_idx}]: {exc}",
                provenance_scope="raw_bundle",
                record_id=f"line:{line_idx}",
                raw_digest=audit_common.sha256_bytes(raw_line),
            ),
        )
    ver_id = bundle["verification_id"]
    if bundle["inventory_status"] == "not_collected":
        return (
            None,
            QuarantinedRecord(
                reason_code=c3.REASON_INVALID_FORMAT,
                detail=(
                    f"line[{line_idx}]: collected EvidenceBundle forbids "
                    "inventory_status='not_collected'"
                ),
                provenance_scope="raw_bundle",
                record_id=ver_id,
                answer_identity=dict(bundle["answer_identity"]),
                raw_digest=audit_common.sha256_bytes(raw_line),
            ),
        )
    canon_sha = audit_common.canonical_json_digest(bundle)
    meta = meta_map.get(ver_id)
    if meta is not None:
        if (
            bundle["scope_summary"] != meta.scope_summary
            or audit_common.canonical_json_bytes(bundle["material_summary"])
            != audit_common.canonical_json_bytes(meta.material_summary)
        ):
            return (
                None,
                QuarantinedRecord(
                    reason_code="digest_mismatch",
                    detail=(
                        f"line[{line_idx}]: raw bundle metadata disagrees "
                        "with locked registry.bundle_metadata"
                    ),
                    provenance_scope="raw_bundle",
                    record_id=ver_id,
                    answer_identity=dict(bundle["answer_identity"]),
                    raw_digest=canon_sha,
                ),
            )
        if meta.answer_text is not None:
            try:
                c3.read_bundle(raw_line, answer_text=meta.answer_text)
            except c3.C3ContractError as exc:
                return (
                    None,
                    QuarantinedRecord(
                        reason_code=exc.reason_code,
                        detail=f"line[{line_idx}]: {exc}",
                        provenance_scope="raw_bundle",
                        record_id=ver_id,
                        answer_identity=dict(bundle["answer_identity"]),
                        raw_digest=audit_common.sha256_bytes(raw_line),
                    ),
                )
    state = (
        "empty"
        if bundle["claim_count"] == 0 and bundle["row_count"] == 0
        else "present"
    )
    claims = tuple(bundle["claim_inventory"])
    evidence = tuple(bundle["claim_evidence"])
    body_digest = _record_body_digest(
        answer_identity=bundle["answer_identity"],
        verification_id=ver_id,
        record_kind=bundle["record_kind"],
        parent_verification_id=bundle["parent_verification_id"],
        bundle_state=state,
        inventory_status=bundle["inventory_status"],
        verification_status=bundle["verification_status"],
        incomplete_reason=bundle["incomplete_reason"],
        claim_count=bundle["claim_count"],
        row_count=bundle["row_count"],
        content_sha256=canon_sha,
        claims=claims,
        evidence=evidence,
    )
    ident = dict(bundle["answer_identity"])
    return (
        _ParsedRecord(
            answer_identity=ident,
            identity_key=_identity_key_of(ident),
            stream_key=_stream_key_of(ident),
            answer_sha256=ident["answer_sha256"],
            verification_id=ver_id,
            record_kind=bundle["record_kind"],
            parent_verification_id=bundle["parent_verification_id"],
            bundle_state=state,
            inventory_status=bundle["inventory_status"],
            verification_status=bundle["verification_status"],
            incomplete_reason=bundle["incomplete_reason"],
            claim_count=bundle["claim_count"],
            row_count=bundle["row_count"],
            content_sha256=canon_sha,
            body_digest=body_digest,
            reconstructed_digest=canon_sha,
            digest_verified=True,
            provenance_scope="raw_bundle",
            batch_id=None,
            record_id=ver_id,
            claims=claims,
            evidence=evidence,
            scope_summary=bundle["scope_summary"],
            material_summary=tuple(bundle["material_summary"]),
        ),
        None,
    )


def _parse_raw_unverified(
    raw_line: bytes, line_idx: int
) -> tuple[_ParsedRecord | None, QuarantinedRecord | None]:
    try:
        env = c3.read_legacy_uncollected(raw_line)
    except c3.C3ContractError as exc:
        return (
            None,
            QuarantinedRecord(
                reason_code=exc.reason_code,
                detail=f"line[{line_idx}]: {exc}",
                provenance_scope="raw_bundle",
                record_id=f"line:{line_idx}",
                raw_digest=audit_common.sha256_bytes(raw_line),
            ),
        )
    ident = dict(env["answer_identity"])
    body_digest = _record_body_digest(
        answer_identity=ident,
        verification_id=None,
        record_kind=None,
        parent_verification_id=None,
        bundle_state="unverified",
        inventory_status="not_collected",
        verification_status="not_requested",
        incomplete_reason=env["reason"],
        claim_count=0,
        row_count=0,
        content_sha256=None,
        claims=(),
        evidence=(),
    )
    return (
        _ParsedRecord(
            answer_identity=ident,
            identity_key=_identity_key_of(ident),
            stream_key=_stream_key_of(ident),
            answer_sha256=ident["answer_sha256"],
            verification_id=None,
            record_kind=None,
            parent_verification_id=None,
            bundle_state="unverified",
            inventory_status="not_collected",
            verification_status="not_requested",
            incomplete_reason=env["reason"],
            claim_count=0,
            row_count=0,
            content_sha256=None,
            body_digest=body_digest,
            reconstructed_digest=body_digest,
            digest_verified=False,
            provenance_scope="raw_bundle",
            batch_id=None,
            record_id=f"unverified:{line_idx}",
            claims=(),
            evidence=(),
            scope_summary=None,
            material_summary=None,
        ),
        None,
    )


def _validate_jsonl_group(
    group_key: tuple[str, int, str],
    items: list[tuple[int, dict[str, Any]]],
    *,
    meta_map: Mapping[str, _BundleMeta],
) -> tuple[_ParsedRecord | None, QuarantinedRecord | None]:
    batch_id, rec_seq, scope = group_key
    rec_label = f"{batch_id}:rec:{rec_seq}"
    raw_objects = [obj for _, obj in items]
    line_seqs = [obj.get("line_seq") for obj in raw_objects]
    if any(isinstance(seq, bool) or not isinstance(seq, int) for seq in line_seqs):
        return (
            None,
            QuarantinedRecord(
                reason_code=c3.REASON_INVALID_FORMAT,
                detail=f"{rec_label} ({scope}): non-integer line_seq",
                provenance_scope=scope,
                batch_id=batch_id,
                record_id=rec_label,
            ),
        )
    if line_seqs != list(range(1, len(raw_objects) + 1)):
        has_duplicates = len(set(line_seqs)) != len(line_seqs)
        is_reordered = set(line_seqs) == set(range(1, len(raw_objects) + 1))
        reason = (
            c3.REASON_INVALID_FORMAT
            if (has_duplicates or is_reordered)
            else "truncated_group"
        )
        return (
            None,
            QuarantinedRecord(
                reason_code=reason,
                detail=(
                    f"{rec_label} ({scope}): non-contiguous line_seq {line_seqs}"
                ),
                provenance_scope=scope,
                batch_id=batch_id,
                record_id=rec_label,
            ),
        )
    if (
        len(raw_objects) < 2
        or raw_objects[0].get("line_type") != "header"
        or raw_objects[-1].get("line_type") != "end"
    ):
        return (
            None,
            QuarantinedRecord(
                reason_code="truncated_group",
                detail=f"{rec_label} ({scope}): missing header or end line",
                provenance_scope=scope,
                batch_id=batch_id,
                record_id=rec_label,
            ),
        )

    renumbered = []
    for obj in raw_objects:
        copied = dict(obj)
        copied["record_seq"] = 1
        renumbered.append(audit_common.canonical_json_bytes(copied))
    try:
        validated_records = c3.read_jsonl_export(b"\n".join(renumbered))
    except c3.C3ContractError as exc:
        header_ident = raw_objects[0].get("answer_identity")
        return (
            None,
            QuarantinedRecord(
                reason_code=exc.reason_code,
                detail=f"{rec_label} ({scope}): {exc}",
                provenance_scope=scope,
                batch_id=batch_id,
                record_id=str(raw_objects[0].get("verification_id") or rec_label),
                answer_identity=(
                    dict(header_ident)
                    if isinstance(header_ident, Mapping)
                    else None
                ),
            ),
        )

    rec = validated_records[0]
    lines = rec["lines"]
    header = lines[0]
    end = lines[-1]
    claims = tuple(ln["claim"] for ln in lines[1:-1] if ln["line_type"] == "claim")
    evidence = tuple(
        ln["evidence"] for ln in lines[1:-1] if ln["line_type"] == "evidence"
    )
    if (
        len(claims) != header["claim_count"]
        or len(evidence) != header["row_count"]
        or end["line_count"] != len(lines)
    ):
        return (
            None,
            QuarantinedRecord(
                reason_code="truncated_group",
                detail=f"{rec_label} ({scope}): reconstructed table length mismatch",
                provenance_scope=scope,
                batch_id=batch_id,
                record_id=str(header["verification_id"] or rec_label),
                answer_identity=dict(header["answer_identity"]),
            ),
        )

    ver_id: str | None = header["verification_id"]
    state: str = header["bundle_state"]
    ident = dict(header["answer_identity"])
    body_digest = _record_body_digest(
        answer_identity=ident,
        verification_id=ver_id,
        record_kind=header["record_kind"],
        parent_verification_id=header["parent_verification_id"],
        bundle_state=state,
        inventory_status=header["inventory_status"],
        verification_status=header["verification_status"],
        incomplete_reason=header["incomplete_reason"],
        claim_count=header["claim_count"],
        row_count=header["row_count"],
        content_sha256=header["content_sha256"],
        claims=claims,
        evidence=evidence,
    )

    scope_summary: str | None = None
    material_summary: tuple[dict[str, Any], ...] | None = None
    reconstructed_digest = body_digest
    digest_verified = False

    if state in ("present", "empty"):
        assert ver_id is not None
        meta = meta_map.get(ver_id)
        if meta is not None:
            rebuilt = _build_full_bundle_dict(
                header=header, claims=claims, evidence=evidence, meta=meta
            )
            rebuilt_bytes = audit_common.canonical_json_bytes(rebuilt)
            try:
                c3.read_bundle(rebuilt_bytes)
            except c3.C3ContractError as exc:
                return (
                    None,
                    QuarantinedRecord(
                        reason_code=exc.reason_code,
                        detail=f"{rec_label} ({scope}): {exc}",
                        provenance_scope=scope,
                        batch_id=batch_id,
                        record_id=ver_id,
                        answer_identity=ident,
                        raw_digest=header["content_sha256"],
                    ),
                )
            rebuilt_sha = audit_common.sha256_bytes(rebuilt_bytes)
            if (
                rebuilt_sha != header["content_sha256"]
                or rebuilt_sha != end["content_sha256"]
            ):
                return (
                    None,
                    QuarantinedRecord(
                        reason_code="digest_mismatch",
                        detail=(
                            f"{rec_label} ({scope}): rebuilt canonical digest "
                            f"{rebuilt_sha} != {header['content_sha256']}"
                        ),
                        provenance_scope=scope,
                        batch_id=batch_id,
                        record_id=ver_id,
                        answer_identity=ident,
                        raw_digest=rebuilt_sha,
                    ),
                )
            if meta.answer_text is not None:
                try:
                    c3.read_bundle(rebuilt_bytes, answer_text=meta.answer_text)
                except c3.C3ContractError as exc:
                    return (
                        None,
                        QuarantinedRecord(
                            reason_code=exc.reason_code,
                            detail=f"{rec_label} ({scope}): {exc}",
                            provenance_scope=scope,
                            batch_id=batch_id,
                            record_id=ver_id,
                            answer_identity=ident,
                            raw_digest=rebuilt_sha,
                        ),
                    )
            scope_summary = meta.scope_summary
            material_summary = tuple(meta.material_summary)
            reconstructed_digest = rebuilt_sha
            digest_verified = True

    return (
        _ParsedRecord(
            answer_identity=ident,
            identity_key=_identity_key_of(ident),
            stream_key=_stream_key_of(ident),
            answer_sha256=ident["answer_sha256"],
            verification_id=ver_id,
            record_kind=header["record_kind"],
            parent_verification_id=header["parent_verification_id"],
            bundle_state=state,
            inventory_status=header["inventory_status"],
            verification_status=header["verification_status"],
            incomplete_reason=header["incomplete_reason"],
            claim_count=header["claim_count"],
            row_count=header["row_count"],
            content_sha256=header["content_sha256"],
            body_digest=body_digest,
            reconstructed_digest=reconstructed_digest,
            digest_verified=digest_verified,
            provenance_scope=scope,
            batch_id=batch_id,
            record_id=ver_id or rec_label,
            claims=claims,
            evidence=evidence,
            scope_summary=scope_summary,
            material_summary=material_summary,
        ),
        None,
    )


def _ingest_lines(
    lines: Iterable[bytes], meta_map: Mapping[str, _BundleMeta]
) -> tuple[list[_ParsedRecord], list[QuarantinedRecord]]:
    parsed: list[_ParsedRecord] = []
    conflicts: list[QuarantinedRecord] = []
    jsonl_groups: dict[tuple[str, int, str], list[tuple[int, dict[str, Any]]]] = (
        defaultdict(list)
    )
    scopes_by_batch_rec: dict[tuple[str, int], set[str]] = defaultdict(set)
    tainted_batch_recs: dict[tuple[str, int], str] = {}
    rec_seqs_by_batch: dict[str, set[int]] = defaultdict(set)

    for line_idx, raw_item in enumerate(lines, start=1):
        if not isinstance(raw_item, (bytes, bytearray)):
            conflicts.append(
                QuarantinedRecord(
                    reason_code=c3.REASON_INVALID_FORMAT,
                    detail=f"line[{line_idx}]: expected bytes",
                    record_id=f"line:{line_idx}",
                )
            )
            continue
        raw_line = _strip_single_eol(bytes(raw_item))
        if not raw_line:
            conflicts.append(
                QuarantinedRecord(
                    reason_code=c3.REASON_INVALID_FORMAT,
                    detail=f"line[{line_idx}]: empty line in capture stream",
                    record_id=f"line:{line_idx}",
                )
            )
            continue
        if raw_line.endswith(b"\r"):
            conflicts.append(
                QuarantinedRecord(
                    reason_code=c3.REASON_INVALID_FORMAT,
                    detail=f"line[{line_idx}]: trailing bare carriage return",
                    record_id=f"line:{line_idx}",
                    raw_digest=audit_common.sha256_bytes(raw_line),
                )
            )
            continue
        try:
            obj = c3.parse_strict_json(raw_line, field_path=f"line[{line_idx}]")
        except c3.C3ContractError as exc:
            conflicts.append(
                QuarantinedRecord(
                    reason_code=exc.reason_code,
                    detail=f"line[{line_idx}]: {exc}",
                    record_id=f"line:{line_idx}",
                    raw_digest=audit_common.sha256_bytes(raw_line),
                )
            )
            continue
        if not isinstance(obj, dict):
            conflicts.append(
                QuarantinedRecord(
                    reason_code=c3.REASON_INVALID_FORMAT,
                    detail=f"line[{line_idx}]: expected JSON object",
                    record_id=f"line:{line_idx}",
                )
            )
            continue

        if "line_type" in obj:
            batch_id = obj.get("batch_id")
            rec_seq = obj.get("record_seq")
            scope = obj.get("provenance_scope")
            valid_batch = isinstance(batch_id, str) and bool(batch_id)
            valid_rec = (
                isinstance(rec_seq, int)
                and not isinstance(rec_seq, bool)
                and rec_seq >= 1
            )
            valid_scope = isinstance(scope, str) and scope in _PROVENANCE_JSONL
            if valid_batch and valid_rec:
                rec_seqs_by_batch[batch_id].add(rec_seq)
                if not valid_scope:
                    msg = f"line[{line_idx}]: invalid provenance_scope {scope!r}"
                    tainted_batch_recs[(batch_id, rec_seq)] = msg
                    conflicts.append(
                        QuarantinedRecord(
                            reason_code=c3.REASON_INVALID_FORMAT,
                            detail=msg,
                            provenance_scope=(
                                scope if isinstance(scope, str) else None
                            ),
                            batch_id=batch_id,
                            record_id=str(
                                obj.get("verification_id") or f"line:{line_idx}"
                            ),
                        )
                    )
                    continue
                scopes_by_batch_rec[(batch_id, rec_seq)].add(scope)
                jsonl_groups[(batch_id, rec_seq, scope)].append((line_idx, obj))
            else:
                conflicts.append(
                    QuarantinedRecord(
                        reason_code=c3.REASON_INVALID_FORMAT,
                        detail=(
                            f"line[{line_idx}]: invalid batch_id, record_seq, "
                            "or provenance_scope"
                        ),
                        provenance_scope=scope if isinstance(scope, str) else None,
                        batch_id=batch_id if isinstance(batch_id, str) else None,
                        record_id=f"line:{line_idx}",
                    )
                )
        elif (
            obj.get("status") == "unverified"
            and obj.get("reason") == "legacy_not_collected"
        ):
            rec, err = _parse_raw_unverified(raw_line, line_idx)
            if rec is not None:
                parsed.append(rec)
            if err is not None:
                conflicts.append(err)
        elif (
            "schema_version" in obj
            or "claim_inventory" in obj
            or "claim_evidence" in obj
        ):
            rec, err = _parse_raw_bundle(raw_line, meta_map, line_idx)
            if rec is not None:
                parsed.append(rec)
            if err is not None:
                conflicts.append(err)
        else:
            conflicts.append(
                QuarantinedRecord(
                    reason_code=c3.REASON_INVALID_FORMAT,
                    detail=f"line[{line_idx}]: unrecognized C3 v2 record shape",
                    record_id=f"line:{line_idx}",
                    raw_digest=audit_common.sha256_bytes(raw_line),
                )
            )

    for batch_id, seqs in sorted(rec_seqs_by_batch.items()):
        gap_ranges: list[str] = []
        expected = 1
        for seq in sorted(seqs):
            if seq > expected:
                start, end = expected, seq - 1
                gap_ranges.append(
                    str(start) if start == end else f"{start}-{end}"
                )
            expected = seq + 1
        if gap_ranges:
            preview = gap_ranges[:5]
            suffix = (
                f", ... (+{len(gap_ranges) - 5} more)"
                if len(gap_ranges) > 5
                else ""
            )
            summary = ", ".join(preview) + suffix
            conflicts.append(
                QuarantinedRecord(
                    reason_code="truncated_group",
                    detail=(
                        f"batch {batch_id}: non-contiguous record_seq, "
                        f"missing {summary}"
                    ),
                    batch_id=batch_id,
                    record_id=f"{batch_id}:missing:{gap_ranges[0]}",
                )
            )

    for group_key in sorted(jsonl_groups):
        batch_id, rec_seq, scope = group_key
        items = jsonl_groups[group_key]
        header_ver = items[0][1].get("verification_id")
        rec_label = str(header_ver or f"{batch_id}:rec:{rec_seq}")
        if (batch_id, rec_seq) in tainted_batch_recs:
            conflicts.append(
                QuarantinedRecord(
                    reason_code=c3.REASON_INVALID_FORMAT,
                    detail=tainted_batch_recs[(batch_id, rec_seq)],
                    provenance_scope=scope,
                    batch_id=batch_id,
                    record_id=rec_label,
                )
            )
            continue
        if len(scopes_by_batch_rec[(batch_id, rec_seq)]) > 1:
            scopes_list = sorted(scopes_by_batch_rec[(batch_id, rec_seq)])
            conflicts.append(
                QuarantinedRecord(
                    reason_code="cross_scope_splice",
                    detail=(
                        f"{batch_id}:rec:{rec_seq} spliced across "
                        f"provenance scopes {scopes_list}"
                    ),
                    provenance_scope=scope,
                    batch_id=batch_id,
                    record_id=rec_label,
                )
            )
            continue
        rec, err = _validate_jsonl_group(
            group_key,
            items,
            meta_map=meta_map,
        )
        if rec is not None:
            parsed.append(rec)
        if err is not None:
            conflicts.append(err)

    return parsed, conflicts


def _deduplicate_records(
    parsed: list[_ParsedRecord],
) -> tuple[list[_ParsedRecord], list[QuarantinedRecord]]:
    conflicts: list[QuarantinedRecord] = []
    quarantined_indices: set[int] = set()

    def _quarantine_indices(indices: Sequence[int], detail: str) -> None:
        for idx in indices:
            if idx not in quarantined_indices:
                quarantined_indices.add(idx)
                conflicts.append(
                    _quarantine_from_record(
                        parsed[idx], "identity_conflict", detail
                    )
                )

    # Same answer identity must agree on answer_sha256 and never mix collected/unverified
    by_ident: dict[IdentityKey, list[int]] = defaultdict(list)
    by_ver_id: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(parsed):
        by_ident[rec.identity_key].append(idx)
        if rec.verification_id is not None:
            by_ver_id[rec.verification_id].append(idx)

    for ident_key, indices in by_ident.items():
        shas = {parsed[i].answer_sha256 for i in indices}
        if len(shas) > 1:
            _quarantine_indices(
                indices,
                f"conflicting answer_sha256 for identity {ident_key}",
            )
            continue
        states = {parsed[i].bundle_state == "unverified" for i in indices}
        if len(states) > 1:
            _quarantine_indices(
                indices,
                f"conflicting unverified vs collected state for {ident_key}",
            )
            continue
        initial_ver_ids = {
            parsed[i].verification_id
            for i in indices
            if parsed[i].record_kind == "initial"
        }
        if len(initial_ver_ids) > 1:
            _quarantine_indices(
                indices,
                f"conflicting initial verification_id values for {ident_key}",
            )

    for ver_id, indices in by_ver_id.items():
        ident_keys = {parsed[i].identity_key for i in indices}
        kinds = {parsed[i].record_kind for i in indices}
        if len(ident_keys) > 1 or len(kinds) > 1:
            _quarantine_indices(
                indices,
                f"verification_id {ver_id!r} reused across distinct records",
            )

    # Group non-conflicting copies by logical record key for dual-provenance dedup
    by_logical: dict[tuple[IdentityKey, str | None, str | None], list[int]] = (
        defaultdict(list)
    )
    for idx, rec in enumerate(parsed):
        if idx in quarantined_indices:
            continue
        logical_key = (rec.identity_key, rec.record_kind, rec.verification_id)
        by_logical[logical_key].append(idx)

    deduped: list[_ParsedRecord] = []
    for logical_key in sorted(by_logical, key=str):
        indices = by_logical[logical_key]
        copies = [parsed[i] for i in indices]
        body_digests = {c.body_digest for c in copies}
        content_shas = {c.content_sha256 for c in copies}
        bundle_digests = {
            c.reconstructed_digest for c in copies if c.digest_verified
        }
        meta_conflict = False
        raw_metas = [
            c
            for c in copies
            if c.scope_summary is not None and c.material_summary is not None
        ]
        if raw_metas:
            ref_raw = raw_metas[0]
            assert ref_raw.scope_summary is not None
            assert ref_raw.material_summary is not None
            ref_meta = _BundleMeta(
                scope_summary=ref_raw.scope_summary,
                material_summary=list(ref_raw.material_summary),
                answer_text=None,
            )
            for copy_rec in copies:
                if (
                    copy_rec.bundle_state in ("present", "empty")
                    and not copy_rec.digest_verified
                ):
                    rebuilt = _build_full_bundle_dict(
                        header={
                            "answer_identity": copy_rec.answer_identity,
                            "verification_id": copy_rec.verification_id,
                            "record_kind": copy_rec.record_kind,
                            "parent_verification_id": (
                                copy_rec.parent_verification_id
                            ),
                            "inventory_status": copy_rec.inventory_status,
                            "verification_status": copy_rec.verification_status,
                            "incomplete_reason": copy_rec.incomplete_reason,
                            "claim_count": copy_rec.claim_count,
                            "row_count": copy_rec.row_count,
                        },
                        claims=copy_rec.claims,
                        evidence=copy_rec.evidence,
                        meta=ref_meta,
                    )
                    if (
                        audit_common.canonical_json_digest(rebuilt)
                        != copy_rec.content_sha256
                    ):
                        meta_conflict = True
                        break
        if (
            len(body_digests) > 1
            or len(content_shas) > 1
            or len(bundle_digests) > 1
            or meta_conflict
        ):
            _quarantine_indices(
                indices,
                f"conflicting duplicate copies for logical record {logical_key}",
            )
            continue
        provs = tuple(sorted({c.provenance_scope for c in copies}))
        batches = tuple(
            sorted({c.batch_id for c in copies if c.batch_id is not None})
        )
        # Prefer a copy whose full bundle digest was verified and carries summaries
        best = max(
            copies,
            key=lambda c: (c.digest_verified, c.scope_summary is not None),
        )
        deduped.append(
            _ParsedRecord(
                answer_identity=best.answer_identity,
                identity_key=best.identity_key,
                stream_key=best.stream_key,
                answer_sha256=best.answer_sha256,
                verification_id=best.verification_id,
                record_kind=best.record_kind,
                parent_verification_id=best.parent_verification_id,
                bundle_state=best.bundle_state,
                inventory_status=best.inventory_status,
                verification_status=best.verification_status,
                incomplete_reason=best.incomplete_reason,
                claim_count=best.claim_count,
                row_count=best.row_count,
                content_sha256=best.content_sha256,
                body_digest=best.body_digest,
                reconstructed_digest=best.reconstructed_digest,
                digest_verified=best.digest_verified,
                provenance_scope=",".join(provs),
                batch_id=",".join(batches) if batches else None,
                record_id=best.record_id,
                claims=best.claims,
                evidence=best.evidence,
                scope_summary=best.scope_summary,
                material_summary=best.material_summary,
            )
        )

    return deduped, conflicts


def _occ_signature(occ: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        occ["quote"],
        occ["context"],
        occ["start"],
        occ["end"],
        occ["section_id"],
    )


def _verify_supplement_against_parent(
    supp: _ParsedRecord, parent: _ParsedRecord | None
) -> str | None:
    """Return None when supplement passes independent 1-to-1 check, else error."""
    if parent is None:
        return (
            f"parent verification_id {supp.parent_verification_id!r} "
            "is missing or quarantined"
        )
    if supp.identity_key != parent.identity_key:
        return "supplement answer_identity does not match parent"
    if supp.answer_sha256 != parent.answer_sha256:
        return "supplement answer_sha256 does not match parent"

    parent_claims = {c["claim_id"]: c for c in parent.claims}
    parent_occ_by_id: dict[str, dict[str, Any]] = {}
    parent_occ_owner: dict[str, str] = {}
    for p_claim in parent.claims:
        for occ in p_claim["occurrences"]:
            parent_occ_by_id[occ["occurrence_id"]] = occ
            parent_occ_owner[occ["occurrence_id"]] = p_claim["claim_id"]

    claimed_parent_ids: set[str] = set()
    claimed_parent_occs: set[str] = set()
    for sc in supp.claims:
        binding = sc.get("parent_binding")
        if binding is None:
            return f"supplement claim {sc['claim_id']!r} missing parent_binding"
        p_cid = binding["parent_claim_id"]
        if p_cid not in parent_claims:
            return f"unknown parent_claim_id {p_cid!r}"
        if p_cid in claimed_parent_ids:
            return f"duplicate binding to parent_claim_id {p_cid!r}"
        if binding["answer_sha256"] != parent.answer_sha256:
            return (
                f"parent_binding answer_sha256 mismatch on {sc['claim_id']!r}"
            )
        pc = parent_claims[p_cid]
        if sc["text"] != pc["text"]:
            return (
                f"supplement claim {sc['claim_id']!r} text disagrees with "
                f"parent claim {p_cid!r}"
            )
        if list(sc["qualifiers"]) != list(pc["qualifiers"]):
            return (
                f"supplement claim {sc['claim_id']!r} qualifiers disagree with "
                f"parent claim {p_cid!r}"
            )
        sel_occs = binding["selected_occurrence_ids"]
        if len(sel_occs) != len(set(sel_occs)):
            return (
                f"duplicate selected_occurrence_ids on {sc['claim_id']!r}"
            )
        for occ_id in sel_occs:
            if parent_occ_owner.get(occ_id) != p_cid:
                return (
                    f"selected occurrence_id {occ_id!r} does not belong to "
                    f"parent_claim_id {p_cid!r}"
                )
            if occ_id in claimed_parent_occs:
                return (
                    f"parent occurrence_id {occ_id!r} bound more than once"
                )
            claimed_parent_occs.add(occ_id)

        expected_sigs = sorted(_occ_signature(parent_occ_by_id[o]) for o in sel_occs)
        actual_sigs = sorted(_occ_signature(o) for o in sc["occurrences"])
        if actual_sigs != expected_sigs:
            return (
                f"supplement occurrences on {sc['claim_id']!r} do not match "
                f"selected parent occurrences of {p_cid!r}"
            )
        claimed_parent_ids.add(p_cid)
    return None


def _to_captured(
    rec: _ParsedRecord,
    entry: _RegistryEntry,
    *,
    is_primary: bool,
    role: str,
    status: str,
    parent_bindings_verified: bool = False,
) -> CapturedRecord:
    provs = tuple(sorted(rec.provenance_scope.split(",")))
    batches = (
        () if rec.batch_id is None else tuple(sorted(rec.batch_id.split(",")))
    )
    return CapturedRecord(
        question_id=entry.question_id,
        condition=entry.condition,
        replicate_id=entry.replicate_id,
        answer_identity=dict(rec.answer_identity),
        identity_key=rec.identity_key,
        answer_sha256=rec.answer_sha256,
        verification_id=rec.verification_id,
        record_kind=rec.record_kind,
        parent_verification_id=rec.parent_verification_id,
        bundle_state=rec.bundle_state,
        inventory_status=rec.inventory_status,
        verification_status=rec.verification_status,
        incomplete_reason=rec.incomplete_reason,
        claim_count=rec.claim_count,
        row_count=rec.row_count,
        content_sha256=rec.content_sha256,
        reconstructed_digest=rec.reconstructed_digest,
        provenances=provs,
        batch_ids=batches,
        claims=rec.claims,
        evidence=rec.evidence,
        scope_summary=rec.scope_summary,
        material_summary=rec.material_summary,
        primary_sample_key=entry.slot_key,
        is_primary=is_primary,
        role=role,
        status=status,
        digest_verified=rec.digest_verified,
        parent_bindings_verified=parent_bindings_verified,
    )


def _match_registry_entry(
    rec: _ParsedRecord, reg: _Registry
) -> tuple[_RegistryEntry | None, _RebindTarget | None, bool]:
    """Return (entry, rebind_target, is_exact_primary_match)."""
    if rec.identity_key in reg.by_primary_key:
        return reg.by_primary_key[rec.identity_key], None, True
    if rec.identity_key in reg.by_rebind_key:
        entry, target = reg.by_rebind_key[rec.identity_key]
        return entry, target, False
    if rec.stream_key is not None and rec.stream_key in reg.by_stream_key:
        return reg.by_stream_key[rec.stream_key], None, False
    return None, None, False


def _validate_primary_pins(
    rec: _ParsedRecord, entry: _RegistryEntry
) -> tuple[str, str] | None:
    if (
        entry.expected_verification_id is not None
        and rec.verification_id != entry.expected_verification_id
    ):
        return (
            "identity_conflict",
            "verification_id does not match registered expectation",
        )
    if (
        entry.expected_content_sha256 is not None
        and rec.content_sha256 != entry.expected_content_sha256
    ):
        return (
            "digest_mismatch",
            "content_sha256 does not match registered expectation",
        )
    return None


def _validate_registry_expectations(
    rec: _ParsedRecord, entry: _RegistryEntry, *, check_primary_pins: bool
) -> tuple[str, str] | None:
    if (
        entry.expected_answer_sha256 is not None
        and check_primary_pins
        and rec.answer_sha256 != entry.expected_answer_sha256
    ):
        return (
            "identity_conflict",
            "answer_sha256 does not match registered expectation",
        )
    if check_primary_pins and rec.record_kind == "initial":
        return _validate_primary_pins(rec, entry)
    return None


def _is_valid_rebound_primary(
    rec: _ParsedRecord,
    entry: _RegistryEntry,
    is_primary_key: bool,
    parent: _ParsedRecord | None,
    parent_entry: _RegistryEntry | None,
) -> bool:
    """Return True iff rec is a registered citation-renumber rebound primary."""
    if not is_primary_key:
        return False
    if rec.record_kind != "recheck":
        return False
    if rec.bundle_state not in ("present", "empty"):
        return False
    if rec.verification_id is None:
        return False
    if parent is None or parent.record_kind != "initial":
        return False
    if parent_entry is not entry:
        return False
    return any(
        rb.identity_key == parent.identity_key
        and rb.reason == "citation_renumber"
        and (
            rb.verification_id is None
            or rb.verification_id == parent.verification_id
        )
        for rb in entry.rebound_from
    )


def read_capture(
    lines: Iterable[bytes],
    registry: Mapping[str, Any],
) -> CaptureResult:
    """Reconstruct, verify, deduplicate, and pair C3 v2 capture records."""
    reg = _parse_registry(registry)
    parsed, conflicts = _ingest_lines(lines, reg.bundle_metadata)
    deduped, dedup_conflicts = _deduplicate_records(parsed)
    conflicts.extend(dedup_conflicts)

    unknown: list[QuarantinedRecord] = []
    rejected_supplements: list[QuarantinedRecord] = []
    samples: list[CapturedRecord] = []
    unverified: list[CapturedRecord] = []
    supplements: list[CapturedRecord] = []
    rechecks: list[CapturedRecord] = []
    archived: list[CapturedRecord] = []

    matched_primary_slots: set[SlotKey] = set()
    matched_unverified_slots: set[SlotKey] = set()
    clean_parents_by_ver: dict[str, _ParsedRecord] = {}
    parent_entry_by_ver: dict[str, _RegistryEntry] = {}
    matched_records: list[
        tuple[_ParsedRecord, _RegistryEntry, _RebindTarget | None, bool]
    ] = []

    for rec in deduped:
        entry, rebind_target, is_primary_key = _match_registry_entry(rec, reg)
        if entry is None:
            # A supplement pointing at a registered parent with an unregistered
            # identity is a cross-answer splice, not an ordinary unknown record.
            if (
                rec.record_kind == "supplement"
                and rec.parent_verification_id is not None
            ):
                rejected_supplements.append(
                    _quarantine_from_record(
                        rec,
                        "supplement_mismatch",
                        (
                            "supplement identity is unregistered or parent "
                            f"{rec.parent_verification_id!r} cannot be verified"
                        ),
                    )
                )
            else:
                unknown.append(
                    _quarantine_from_record(
                        rec,
                        "unknown_question",
                        "record identity is not present in capture registry",
                    )
                )
            continue
        if (
            rebind_target is not None
            and rebind_target.verification_id is not None
            and rec.verification_id != rebind_target.verification_id
        ):
            conflicts.append(
                _quarantine_from_record(
                    rec,
                    "identity_conflict",
                    "rebound draft verification_id mismatch",
                    entry=entry,
                )
            )
            continue
        pin_err = _validate_registry_expectations(
            rec, entry, check_primary_pins=is_primary_key
        )
        if pin_err is not None:
            conflicts.append(
                _quarantine_from_record(rec, pin_err[0], pin_err[1], entry=entry)
            )
            continue
        matched_records.append((rec, entry, rebind_target, is_primary_key))
        if (
            rec.record_kind == "initial"
            and rec.bundle_state in ("present", "empty")
            and rec.verification_id is not None
        ):
            clean_parents_by_ver[rec.verification_id] = rec
            parent_entry_by_ver[rec.verification_id] = entry

    primary_candidates_by_slot: dict[
        SlotKey, list[tuple[_ParsedRecord, _RegistryEntry, bool]]
    ] = defaultdict(list)
    for rec, entry, _, is_primary_key in matched_records:
        if rec.bundle_state == "unverified":
            continue
        if rec.record_kind == "initial" and is_primary_key:
            primary_candidates_by_slot[entry.slot_key].append(
                (rec, entry, False)
            )
        elif rec.record_kind == "recheck" and is_primary_key:
            parent = (
                None
                if rec.parent_verification_id is None
                else clean_parents_by_ver.get(rec.parent_verification_id)
            )
            parent_entry = (
                None
                if rec.parent_verification_id is None
                else parent_entry_by_ver.get(rec.parent_verification_id)
            )
            if _is_valid_rebound_primary(
                rec, entry, is_primary_key, parent, parent_entry
            ):
                primary_candidates_by_slot[entry.slot_key].append(
                    (rec, entry, True)
                )

    quarantined_primary_ids: set[int] = set()
    accepted_rebound_ids: set[int] = set()
    for slot_key, candidates in primary_candidates_by_slot.items():
        if len(candidates) > 1:
            for cand_rec, cand_entry, _ in candidates:
                quarantined_primary_ids.add(id(cand_rec))
                if (
                    cand_rec.verification_id is not None
                    and clean_parents_by_ver.get(cand_rec.verification_id)
                    is cand_rec
                ):
                    clean_parents_by_ver.pop(cand_rec.verification_id, None)
                    parent_entry_by_ver.pop(cand_rec.verification_id, None)
                conflicts.append(
                    _quarantine_from_record(
                        cand_rec,
                        "identity_conflict",
                        f"competing primary candidates for slot {slot_key}",
                        entry=cand_entry,
                    )
                )
        else:
            sole_rec, sole_entry, is_rebound = candidates[0]
            if is_rebound:
                pin_err = _validate_primary_pins(sole_rec, sole_entry)
                if pin_err is not None:
                    quarantined_primary_ids.add(id(sole_rec))
                    conflicts.append(
                        _quarantine_from_record(
                            sole_rec, pin_err[0], pin_err[1], entry=sole_entry
                        )
                    )
                else:
                    assert sole_rec.verification_id is not None
                    accepted_rebound_ids.add(id(sole_rec))
                    clean_parents_by_ver[sole_rec.verification_id] = sole_rec
                    parent_entry_by_ver[sole_rec.verification_id] = sole_entry

    for rec, entry, rebind_target, is_primary_key in matched_records:
        if id(rec) in quarantined_primary_ids:
            continue
        if rec.bundle_state == "unverified":
            unverified.append(
                _to_captured(
                    rec,
                    entry,
                    is_primary=False,
                    role="unverified",
                    status="unverified",
                )
            )
            if is_primary_key:
                matched_unverified_slots.add(entry.slot_key)
        elif rec.record_kind == "initial":
            if is_primary_key:
                samples.append(
                    _to_captured(
                        rec,
                        entry,
                        is_primary=True,
                        role="primary",
                        status="paired",
                    )
                )
                matched_primary_slots.add(entry.slot_key)
            else:
                role = (
                    "draft_rebound"
                    if rebind_target is not None
                    else "archived_revision"
                )
                archived.append(
                    _to_captured(
                        rec,
                        entry,
                        is_primary=False,
                        role=role,
                        status="archived",
                    )
                )
        elif rec.record_kind == "supplement":
            parent = (
                None
                if rec.parent_verification_id is None
                else clean_parents_by_ver.get(rec.parent_verification_id)
            )
            err = _verify_supplement_against_parent(rec, parent)
            if err is not None:
                rejected_supplements.append(
                    _quarantine_from_record(
                        rec, "supplement_mismatch", err, entry=entry
                    )
                )
            else:
                supplements.append(
                    _to_captured(
                        rec,
                        entry,
                        is_primary=False,
                        role="supplement",
                        status="paired",
                        parent_bindings_verified=True,
                    )
                )
        elif rec.record_kind == "recheck":
            if id(rec) in accepted_rebound_ids:
                samples.append(
                    _to_captured(
                        rec,
                        entry,
                        is_primary=True,
                        role="primary",
                        status="paired",
                    )
                )
                matched_primary_slots.add(entry.slot_key)
                continue
            parent = (
                None
                if rec.parent_verification_id is None
                else clean_parents_by_ver.get(rec.parent_verification_id)
            )
            if parent is None:
                conflicts.append(
                    _quarantine_from_record(
                        rec,
                        "identity_conflict",
                        (
                            f"recheck parent {rec.parent_verification_id!r} "
                            "is missing or quarantined"
                        ),
                        entry=entry,
                    )
                )
            elif (
                rec.identity_key != parent.identity_key
                or rec.answer_sha256 != parent.answer_sha256
            ):
                conflicts.append(
                    _quarantine_from_record(
                        rec,
                        "identity_conflict",
                        "recheck identity or answer_sha256 disagrees with parent",
                        entry=entry,
                    )
                )
            else:
                rechecks.append(
                    _to_captured(
                        rec,
                        entry,
                        is_primary=False,
                        role="recheck",
                        status="paired",
                    )
                )

    unmatched: list[UnmatchedEntry] = []
    for entry in reg.entries:
        has_primary = entry.slot_key in matched_primary_slots
        has_unverified = entry.slot_key in matched_unverified_slots
        if entry.expected_state == "collected":
            if not has_primary:
                reason = "legacy_uncollected" if has_unverified else "missing_group"
                detail = (
                    "slot expected collected bundle but received legacy unverified"
                    if has_unverified
                    else "expected primary collected record was not captured cleanly"
                )
                unmatched.append(
                    UnmatchedEntry(
                        question_id=entry.question_id,
                        condition=entry.condition,
                        replicate_id=entry.replicate_id,
                        reason_code=reason,
                        detail=detail,
                        expected_identity=dict(entry.expected_identity),
                        primary_revision=entry.primary_revision,
                    )
                )
        elif entry.expected_state == "unverified":
            if not has_unverified:
                unmatched.append(
                    UnmatchedEntry(
                        question_id=entry.question_id,
                        condition=entry.condition,
                        replicate_id=entry.replicate_id,
                        reason_code="missing_group",
                        detail="expected legacy unverified record was not captured",
                        expected_identity=dict(entry.expected_identity),
                        primary_revision=entry.primary_revision,
                    )
                )
        elif not has_primary and not has_unverified:
            unmatched.append(
                UnmatchedEntry(
                    question_id=entry.question_id,
                    condition=entry.condition,
                    replicate_id=entry.replicate_id,
                    reason_code="missing_group",
                    detail="expected record for primary revision was not captured",
                    expected_identity=dict(entry.expected_identity),
                    primary_revision=entry.primary_revision,
                )
            )

    return CaptureResult(
        samples=tuple(samples),
        unverified=tuple(unverified),
        supplements=tuple(supplements),
        rechecks=tuple(rechecks),
        archived=tuple(archived),
        unknown=tuple(unknown),
        conflicts=tuple(conflicts),
        rejected_supplements=tuple(rejected_supplements),
        unmatched=tuple(unmatched),
    )


if __name__ == "__main__":
    raise SystemExit(0)
