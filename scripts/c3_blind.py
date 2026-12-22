"""Two-stage blind adjudication and anti-leakage controls for C3 v2.

Implements isolated Round 1 (original citation per occurrence) and Round 2
(factual correctness and interpretation validity) blind packages, 3-seat
exposure verification, full-context delivery beyond 280 Unicode code points,
cryptographically bound external round locks, and post-lock unblinding using
only stdlib, scripts.audit_common, scripts.c3_capture, and scripts.c3_contract.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import dataclass
import io
import os
from pathlib import Path
import secrets
import shutil
import stat
import sys
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import c3_capture
from scripts import c3_contract as c3

BLIND_SCHEMA_VERSION = 2
ROUND1_NAME = "original_citation"
ROUND2_NAME = "fact_and_interpretation"
ROUND1_DIR_NAME = "round1_original"
ROUND2_DIR_NAME = "round2_fact"
SHEET_JSON_NAME = "sheet.json"
SHEET_TSV_NAME = "sheet.tsv"

CONTEXT_SUFFICIENT = "sufficient"
CONTEXT_INSUFFICIENT = "insufficient_context"
CONTEXT_PLACEHOLDER = "neutral_placeholder"

ROUND1_SHEET_COLUMNS: tuple[str, ...] = (
    "blind_id",
    "material_blind_id",
    "statement_text",
    "qualifiers_json",
    "quote",
    "quote_context",
    "context_status",
    "full_context",
    "reviewer_accessibility",
    "reviewer_relation",
    "reviewer_notes",
)

ROUND2_SHEET_COLUMNS: tuple[str, ...] = (
    "blind_id",
    "material_blind_id",
    "statement_text",
    "qualifiers_json",
    "quotes_json",
    "context_status",
    "full_context",
    "factual_correctness",
    "interpretation_valid",
    "reviewer_notes",
)

VALID_R1_ACCESSIBILITY: frozenset[str] = frozenset(
    {"accessible", "inaccessible", "not_applicable", "unjudgeable"}
)
VALID_R1_RELATIONS: frozenset[str] = frozenset(
    {"supports", "contradicts", "related_only", "unjudgeable"}
)
VALID_R2_FACTUAL: frozenset[str] = frozenset(
    {"correct", "incorrect", "unjudgeable"}
)
VALID_R2_INTERPRETATION: frozenset[str] = frozenset(
    {"valid", "invalid", "unjudgeable"}
)
_READ_PRIVATE_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_SYSTEM_RNG = secrets.SystemRandom()

_DOC_REF_REQ_KEYS: frozenset[str] = frozenset({"doc_id"})
_DOC_REF_OPT_KEYS: frozenset[str] = frozenset({"version", "version_source"})
_SUBMISSION_REQ_KEYS: frozenset[str] = frozenset({"blind_id", "reviewer_id"})
_SUBMISSION_OPT_KEYS: frozenset[str] = frozenset(
    {
        "material_blind_id",
        "accessibility",
        "citation_relation",
        "factual_correctness",
        "interpretation_valid",
        "reason",
        "notes",
    }
)
_APPROVAL_KEYS: frozenset[str] = frozenset(
    {
        "approver_id",
        "approved_at",
        "approval_scope",
        "batch_digest",
        "sheet_digest",
    }
)
_LOCK_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "round_name",
        "batch_digest",
        "sheet_digest",
        "mapping_digest",
        "item_count",
        "submission_count",
        "tie_breaker_count",
        "submissions",
        "tie_breakers",
        "submissions_digest",
        "tie_breakers_digest",
        "approval_record",
        "lock_digest",
    }
)
_REVIEWER_CFG_KEYS: frozenset[str] = frozenset(
    {
        "assignments",
        "default_seats",
        "reviewer_pool",
        "reviewer_profiles",
        "disallowed_versions",
    }
)
_SEAT_KEYS: frozenset[str] = frozenset({"seat_a", "seat_b", "seat_tie"})
_PROFILE_REQ_KEYS: frozenset[str] = frozenset({"reviewer_id"})
_PROFILE_OPT_KEYS: frozenset[str] = frozenset(
    {"seen_doc_versions", "visible_doc_versions"}
)


class BlindPolicyError(ValueError):
    """Raised when blind-adjudication isolation or seat policy is violated."""


class ExposureConflictError(BlindPolicyError):
    """Raised when any reviewer seat has conflicting material exposure."""


class RoundLockError(BlindPolicyError):
    """Raised when a round lock is missing, invalid, premature, or tampered."""


def _req_non_blank(
    value: Any,
    field: str,
    *,
    exc_cls: type[BlindPolicyError] = BlindPolicyError,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise exc_cls(f"Field {field!r} must be a non-blank string.")
    return value


def _req_opt_str(
    value: Any,
    field: str,
    *,
    exc_cls: type[BlindPolicyError] = BlindPolicyError,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise exc_cls(f"Field {field!r} must be a string or None.")
    return value


def _req_text_or_empty(
    value: Any,
    field: str,
    *,
    exc_cls: type[BlindPolicyError] = RoundLockError,
) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise exc_cls(f"Field {field!r} must be a string or None.")
    return value


def _check_closed_keys(
    data: Any,
    required: frozenset[str],
    optional: frozenset[str],
    label: str,
    *,
    exc_cls: type[BlindPolicyError] = RoundLockError,
) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise exc_cls(f"{label} must be a mapping.")
    allowed = required | optional
    for key in data:
        if not isinstance(key, str):
            raise exc_cls(f"{label} contains non-string key: {key!r}.")
        if key not in allowed:
            raise exc_cls(f"{label} contains unexpected field: {key!r}.")
    missing = sorted(required.difference(data.keys()))
    if missing:
        raise exc_cls(f"{label} missing required fields: {missing}.")
    return data


def _req_hex64(value: Any, field: str) -> str:
    try:
        return audit_common.validate_sha256_hex(value)
    except ValueError as exc:
        raise RoundLockError(f"Invalid SHA-256 digest in {field!r}.") from exc


@dataclass(frozen=True, order=True)
class DocVersionRef:
    """Canonical versioned reference to an authorized literature document."""

    doc_id: str
    version: str | None = None
    version_source: str | None = None

    def __post_init__(self) -> None:
        _req_non_blank(self.doc_id, "doc_id")
        if self.version is not None:
            _req_non_blank(self.version, "version")
        if self.version_source is not None:
            _req_non_blank(self.version_source, "version_source")
        if (self.version is None) != (self.version_source is None):
            raise BlindPolicyError(
                "DocVersionRef version and version_source must both be set "
                "or both be None."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "version": self.version,
            "version_source": self.version_source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DocVersionRef:
        checked = _check_closed_keys(
            data,
            _DOC_REF_REQ_KEYS,
            _DOC_REF_OPT_KEYS,
            "DocVersionRef",
            exc_cls=BlindPolicyError,
        )
        return cls(
            doc_id=_req_non_blank(checked["doc_id"], "doc_id"),
            version=_req_opt_str(checked.get("version"), "version"),
            version_source=_req_opt_str(
                checked.get("version_source"), "version_source"
            ),
        )


def _doc_versions_overlap(left: DocVersionRef, right: DocVersionRef) -> bool:
    """Fail-closed version overlap check across two document references."""
    if left.doc_id != right.doc_id:
        return False
    if left.version is None or right.version is None:
        return True
    if left.version != right.version:
        return False
    if left.version_source is None or right.version_source is None:
        return True
    return left.version_source == right.version_source


@dataclass(frozen=True)
class ReviewerProfile:
    """Pre-assignment exposure profile for one virtual reviewer identity."""

    reviewer_id: str
    seen_doc_versions: frozenset[DocVersionRef] = frozenset()
    visible_doc_versions: frozenset[DocVersionRef] = frozenset()

    def __post_init__(self) -> None:
        _req_non_blank(self.reviewer_id, "reviewer_id")
        object.__setattr__(
            self, "seen_doc_versions", frozenset(self.seen_doc_versions)
        )
        object.__setattr__(
            self, "visible_doc_versions", frozenset(self.visible_doc_versions)
        )


@dataclass(frozen=True)
class SeatAssignment:
    """Three distinct independent seats for one blind item."""

    seat_a: str
    seat_b: str
    seat_tie: str

    def __post_init__(self) -> None:
        a = _req_non_blank(self.seat_a, "seat_a")
        b = _req_non_blank(self.seat_b, "seat_b")
        tie = _req_non_blank(self.seat_tie, "seat_tie")
        if len({a, b, tie}) != 3:
            raise BlindPolicyError(
                "Seat assignment requires three distinct reviewer IDs."
            )

    def as_tuple(self) -> tuple[str, str, str]:
        return (self.seat_a, self.seat_b, self.seat_tie)

    def to_dict(self) -> dict[str, str]:
        return {
            "seat_a": self.seat_a,
            "seat_b": self.seat_b,
            "seat_tie": self.seat_tie,
        }


@dataclass(frozen=True)
class AuthorizedContext:
    """Authorized document context returned by an independent reader."""

    doc_id: str
    version: str | None
    version_source: str | None
    content: str
    acquisition_scope: str
    authorized: bool = True
    is_complete_context: bool = True

    def __post_init__(self) -> None:
        _req_non_blank(self.doc_id, "doc_id")
        if not isinstance(self.content, str):
            raise BlindPolicyError("AuthorizedContext.content must be str.")
        _req_non_blank(self.acquisition_scope, "acquisition_scope")


ContextReader = Callable[
    [str, str | None, str | None], AuthorizedContext | None
]


@dataclass(frozen=True)
class RoundSubmission:
    """One independent reviewer submission for Round 1 or Round 2."""

    blind_id: str
    reviewer_id: str
    material_blind_id: str | None = None
    accessibility: str | None = None
    citation_relation: str | None = None
    factual_correctness: str | None = None
    interpretation_valid: str | None = None
    reason: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str):
            raise RoundLockError("RoundSubmission.reason must be a string.")
        if not isinstance(self.notes, str):
            raise RoundLockError("RoundSubmission.notes must be a string.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "blind_id": self.blind_id,
            "material_blind_id": self.material_blind_id,
            "reviewer_id": self.reviewer_id,
            "accessibility": self.accessibility,
            "citation_relation": self.citation_relation,
            "factual_correctness": self.factual_correctness,
            "interpretation_valid": self.interpretation_valid,
            "reason": self.reason,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RoundSubmission:
        checked = _check_closed_keys(
            data,
            _SUBMISSION_REQ_KEYS,
            _SUBMISSION_OPT_KEYS,
            "RoundSubmission",
            exc_cls=RoundLockError,
        )
        return cls(
            blind_id=_req_non_blank(
                checked["blind_id"], "blind_id", exc_cls=RoundLockError
            ),
            reviewer_id=_req_non_blank(
                checked["reviewer_id"], "reviewer_id", exc_cls=RoundLockError
            ),
            material_blind_id=_req_opt_str(
                checked.get("material_blind_id"),
                "material_blind_id",
                exc_cls=RoundLockError,
            ),
            accessibility=_req_opt_str(
                checked.get("accessibility"),
                "accessibility",
                exc_cls=RoundLockError,
            ),
            citation_relation=_req_opt_str(
                checked.get("citation_relation"),
                "citation_relation",
                exc_cls=RoundLockError,
            ),
            factual_correctness=_req_opt_str(
                checked.get("factual_correctness"),
                "factual_correctness",
                exc_cls=RoundLockError,
            ),
            interpretation_valid=_req_opt_str(
                checked.get("interpretation_valid"),
                "interpretation_valid",
                exc_cls=RoundLockError,
            ),
            reason=_req_text_or_empty(checked.get("reason"), "reason"),
            notes=_req_text_or_empty(checked.get("notes"), "notes"),
        )


@dataclass(frozen=True)
class TieBreakerDecision:
    """Third-seat resolution for a disagreement between dual reviewers."""

    blind_id: str
    reviewer_id: str
    material_blind_id: str | None = None
    accessibility: str | None = None
    citation_relation: str | None = None
    factual_correctness: str | None = None
    interpretation_valid: str | None = None
    reason: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str):
            raise RoundLockError("TieBreakerDecision.reason must be a string.")
        if not isinstance(self.notes, str):
            raise RoundLockError("TieBreakerDecision.notes must be a string.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "blind_id": self.blind_id,
            "material_blind_id": self.material_blind_id,
            "reviewer_id": self.reviewer_id,
            "accessibility": self.accessibility,
            "citation_relation": self.citation_relation,
            "factual_correctness": self.factual_correctness,
            "interpretation_valid": self.interpretation_valid,
            "reason": self.reason,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TieBreakerDecision:
        checked = _check_closed_keys(
            data,
            _SUBMISSION_REQ_KEYS,
            _SUBMISSION_OPT_KEYS,
            "TieBreakerDecision",
            exc_cls=RoundLockError,
        )
        return cls(
            blind_id=_req_non_blank(
                checked["blind_id"], "blind_id", exc_cls=RoundLockError
            ),
            reviewer_id=_req_non_blank(
                checked["reviewer_id"], "reviewer_id", exc_cls=RoundLockError
            ),
            material_blind_id=_req_opt_str(
                checked.get("material_blind_id"),
                "material_blind_id",
                exc_cls=RoundLockError,
            ),
            accessibility=_req_opt_str(
                checked.get("accessibility"),
                "accessibility",
                exc_cls=RoundLockError,
            ),
            citation_relation=_req_opt_str(
                checked.get("citation_relation"),
                "citation_relation",
                exc_cls=RoundLockError,
            ),
            factual_correctness=_req_opt_str(
                checked.get("factual_correctness"),
                "factual_correctness",
                exc_cls=RoundLockError,
            ),
            interpretation_valid=_req_opt_str(
                checked.get("interpretation_valid"),
                "interpretation_valid",
                exc_cls=RoundLockError,
            ),
            reason=_req_text_or_empty(checked.get("reason"), "reason"),
            notes=_req_text_or_empty(checked.get("notes"), "notes"),
        )


@dataclass(frozen=True)
class BlindPackage:
    """Handle for a written isolated blind round package."""

    round_name: str
    sheet_id: str
    batch_digest: str
    sheet_digest: str
    mapping_digest: str
    round_dir: Path
    sheet_json_path: Path
    sheet_tsv_path: Path
    secret_mapping_path: Path
    item_count: int
    unit_count: int
    parent_round1_lock_digest: str | None = None


@dataclass(frozen=True)
class RoundLock:
    """Immutable cryptographically bound lock sealing one completed round."""

    schema_version: int
    round_name: str
    batch_digest: str
    sheet_digest: str
    mapping_digest: str
    item_count: int
    submission_count: int
    tie_breaker_count: int
    submissions: tuple[RoundSubmission, ...]
    tie_breakers: tuple[TieBreakerDecision, ...]
    submissions_digest: str
    tie_breakers_digest: str
    approval_record: dict[str, Any]
    lock_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "round_name": self.round_name,
            "batch_digest": self.batch_digest,
            "sheet_digest": self.sheet_digest,
            "mapping_digest": self.mapping_digest,
            "item_count": self.item_count,
            "submission_count": self.submission_count,
            "tie_breaker_count": self.tie_breaker_count,
            "submissions": [sub.to_dict() for sub in self.submissions],
            "tie_breakers": [tie.to_dict() for tie in self.tie_breakers],
            "submissions_digest": self.submissions_digest,
            "tie_breakers_digest": self.tie_breakers_digest,
            "approval_record": dict(self.approval_record),
            "lock_digest": self.lock_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RoundLock:
        checked = _check_closed_keys(
            data, _LOCK_KEYS, frozenset(), "RoundLock", exc_cls=RoundLockError
        )
        schema_ver = checked["schema_version"]
        if isinstance(schema_ver, bool) or schema_ver != BLIND_SCHEMA_VERSION:
            raise RoundLockError("Unsupported round lock schema_version.")
        raw_subs = checked["submissions"]
        raw_ties = checked["tie_breakers"]
        raw_approval = checked["approval_record"]
        if not isinstance(raw_subs, list) or not isinstance(raw_ties, list):
            raise RoundLockError("Round lock submissions/tie_breakers invalid.")
        checked_approval = _check_closed_keys(
            raw_approval,
            _APPROVAL_KEYS,
            frozenset(),
            "RoundLock.approval_record",
            exc_cls=RoundLockError,
        )
        return cls(
            schema_version=schema_ver,
            round_name=_req_non_blank(
                checked["round_name"], "round_name", exc_cls=RoundLockError
            ),
            batch_digest=_req_hex64(checked["batch_digest"], "batch_digest"),
            sheet_digest=_req_hex64(checked["sheet_digest"], "sheet_digest"),
            mapping_digest=_req_hex64(
                checked["mapping_digest"], "mapping_digest"
            ),
            item_count=_req_nonneg_int(checked["item_count"], "item_count"),
            submission_count=_req_nonneg_int(
                checked["submission_count"], "submission_count"
            ),
            tie_breaker_count=_req_nonneg_int(
                checked["tie_breaker_count"], "tie_breaker_count"
            ),
            submissions=tuple(RoundSubmission.from_dict(s) for s in raw_subs),
            tie_breakers=tuple(
                TieBreakerDecision.from_dict(t) for t in raw_ties
            ),
            submissions_digest=_req_hex64(
                checked["submissions_digest"], "submissions_digest"
            ),
            tie_breakers_digest=_req_hex64(
                checked["tie_breakers_digest"], "tie_breakers_digest"
            ),
            approval_record=dict(checked_approval),
            lock_digest=_req_hex64(checked["lock_digest"], "lock_digest"),
        )


def _req_nonneg_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RoundLockError(f"Field {field!r} must be a non-negative integer.")
    return value


@dataclass(frozen=True)
class OriginalCitationAdjudication:
    """Unblinded Round 1 result for one occurrence original citation."""

    question_id: str
    condition: str
    replicate_id: str
    verification_id: str | None
    claim_id: str
    occurrence_id: str
    has_original_citation: bool
    citation_ref: str | None
    doc_id: str | None
    version: str | None
    version_source: str | None
    context_status: str
    accessibility: str
    citation_relation: str
    disagreed: bool
    resolved_by: str
    seat_a: str
    seat_b: str
    seat_tie: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "condition": self.condition,
            "replicate_id": self.replicate_id,
            "verification_id": self.verification_id,
            "claim_id": self.claim_id,
            "occurrence_id": self.occurrence_id,
            "has_original_citation": self.has_original_citation,
            "citation_ref": self.citation_ref,
            "doc_id": self.doc_id,
            "version": self.version,
            "version_source": self.version_source,
            "context_status": self.context_status,
            "accessibility": self.accessibility,
            "citation_relation": self.citation_relation,
            "disagreed": self.disagreed,
            "resolved_by": self.resolved_by,
            "seat_a": self.seat_a,
            "seat_b": self.seat_b,
            "seat_tie": self.seat_tie,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class FactAdjudication:
    """Unblinded Round 2 result keeping factual and interpretation separate."""

    question_id: str
    condition: str
    replicate_id: str
    verification_id: str | None
    claim_id: str
    factual_correctness: str
    interpretation_valid: str
    context_status: str
    disagreed: bool
    resolved_by: str
    seat_a: str
    seat_b: str
    seat_tie: str
    original_material_count: int
    same_round_other_material_count: int
    supplement_material_count: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "condition": self.condition,
            "replicate_id": self.replicate_id,
            "verification_id": self.verification_id,
            "claim_id": self.claim_id,
            "factual_correctness": self.factual_correctness,
            "interpretation_valid": self.interpretation_valid,
            "context_status": self.context_status,
            "disagreed": self.disagreed,
            "resolved_by": self.resolved_by,
            "seat_a": self.seat_a,
            "seat_b": self.seat_b,
            "seat_tie": self.seat_tie,
            "original_material_count": self.original_material_count,
            "same_round_other_material_count": (
                self.same_round_other_material_count
            ),
            "supplement_material_count": self.supplement_material_count,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class Adjudications:
    """Final virtual adjudication records produced after both rounds lock."""

    batch_digest: str
    round1_lock_digest: str
    round2_lock_digest: str
    original_citations: tuple[OriginalCitationAdjudication, ...]
    fact_adjudications: tuple[FactAdjudication, ...]
    denominators: dict[str, int]
    is_virtual_record: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": BLIND_SCHEMA_VERSION,
            "batch_digest": self.batch_digest,
            "round1_lock_digest": self.round1_lock_digest,
            "round2_lock_digest": self.round2_lock_digest,
            "is_virtual_record": self.is_virtual_record,
            "original_citations": [
                item.to_dict() for item in self.original_citations
            ],
            "fact_adjudications": [
                item.to_dict() for item in self.fact_adjudications
            ],
            "denominators": dict(self.denominators),
        }


@dataclass(frozen=True)
class _Round1ItemPlan:
    item_key: str
    sample: c3_capture.CapturedRecord
    claim: Mapping[str, Any]
    occ: Mapping[str, Any]
    own_orig_refs: tuple[DocVersionRef, ...]
    forbidden_refs: frozenset[DocVersionRef]


@dataclass(frozen=True)
class _Round2ItemPlan:
    item_key: str
    sample: c3_capture.CapturedRecord
    claim: Mapping[str, Any]
    all_refs: tuple[DocVersionRef, ...]
    orig_refs: frozenset[DocVersionRef]
    other_refs: frozenset[DocVersionRef]
    supp_refs: frozenset[DocVersionRef]


def round1_item_key(
    sample: c3_capture.CapturedRecord, claim_id: str, occurrence_id: str
) -> str:
    """Return canonical item key for one Round 1 occurrence."""
    return (
        f"{sample.question_id}|{sample.condition}|{sample.replicate_id}"
        f"|{claim_id}|{occurrence_id}"
    )


def round2_item_key(sample: c3_capture.CapturedRecord, claim_id: str) -> str:
    """Return canonical item key for one Round 2 claim."""
    return (
        f"{sample.question_id}|{sample.condition}|{sample.replicate_id}"
        f"|{claim_id}"
    )


def capture_batch_digest(capture: c3_capture.CaptureResult) -> str:
    """Compute canonical SHA-256 digest binding the full capture batch."""
    if not isinstance(capture, c3_capture.CaptureResult):
        raise BlindPolicyError("Expected CaptureResult instance.")
    return audit_common.canonical_json_digest(capture.to_dict())


def _ref_from_mapping(obj: Mapping[str, Any]) -> DocVersionRef | None:
    doc_id = obj.get("doc_id")
    if doc_id is None:
        return None
    if not isinstance(doc_id, str) or not doc_id.strip():
        return None
    version = obj.get("version")
    version_source = obj.get("version_source")
    return DocVersionRef(
        doc_id=doc_id,
        version=version if isinstance(version, str) and version.strip() else None,
        version_source=(
            version_source
            if isinstance(version_source, str) and version_source.strip()
            else None
        ),
    )


def _batch_supplement_refs(
    capture: c3_capture.CaptureResult,
) -> set[DocVersionRef]:
    refs: set[DocVersionRef] = set()
    for supp in capture.supplements:
        for row in supp.evidence:
            ref = _ref_from_mapping(row)
            if ref is not None:
                refs.add(ref)
        for mat in supp.material_summary or ():
            ref = _ref_from_mapping(mat)
            if ref is not None:
                refs.add(ref)
    for sample in capture.samples:
        for row in sample.evidence:
            assocs = row.get("associations", ())
            if any(
                isinstance(a, Mapping) and a.get("source_scope") == "supplement"
                for a in assocs
            ):
                ref = _ref_from_mapping(row)
                if ref is not None:
                    refs.add(ref)
    return refs


def _build_round1_plans(
    capture: c3_capture.CaptureResult,
) -> list[_Round1ItemPlan]:
    supp_refs = _batch_supplement_refs(capture)
    plans: list[_Round1ItemPlan] = []
    seen_keys: set[str] = set()
    for sample in capture.samples:
        sample_refs: set[DocVersionRef] = set()
        for mat in sample.material_summary or ():
            ref = _ref_from_mapping(mat)
            if ref is not None:
                sample_refs.add(ref)
        for row in sample.evidence:
            ref = _ref_from_mapping(row)
            if ref is not None:
                sample_refs.add(ref)
        for claim in sample.claims:
            for occ in claim.get("occurrences", ()):
                for cit in occ.get("original_citations", ()):
                    ref = _ref_from_mapping(cit)
                    if ref is not None:
                        sample_refs.add(ref)

        for claim in sample.claims:
            claim_id = str(claim["claim_id"])
            for occ in claim.get("occurrences", ()):
                occ_id = str(occ["occurrence_id"])
                item_key = round1_item_key(sample, claim_id, occ_id)
                if item_key in seen_keys:
                    raise BlindPolicyError(
                        f"Duplicate Round 1 item key: {item_key!r}"
                    )
                seen_keys.add(item_key)
                own_refs: list[DocVersionRef] = []
                for cit in occ.get("original_citations", ()):
                    ref = _ref_from_mapping(cit)
                    if ref is not None:
                        own_refs.append(ref)
                own_set = set(own_refs)
                forbidden = frozenset(
                    (sample_refs | supp_refs).difference(own_set)
                )
                plans.append(
                    _Round1ItemPlan(
                        item_key=item_key,
                        sample=sample,
                        claim=claim,
                        occ=occ,
                        own_orig_refs=tuple(own_refs),
                        forbidden_refs=forbidden,
                    )
                )
    return plans


def _paired_supplement_refs_by_claim(
    capture: c3_capture.CaptureResult,
    sample: c3_capture.CapturedRecord,
) -> dict[str, set[DocVersionRef]]:
    by_claim: dict[str, set[DocVersionRef]] = {}
    if sample.verification_id is None:
        return by_claim
    for supp in capture.supplements:
        if not supp.parent_bindings_verified:
            continue
        if supp.parent_verification_id != sample.verification_id:
            continue
        if supp.answer_sha256 != sample.answer_sha256:
            continue
        claim_to_parent: dict[str, str] = {}
        for s_claim in supp.claims:
            binding = s_claim.get("parent_binding")
            if isinstance(binding, Mapping):
                p_cid = binding.get("parent_claim_id")
                s_cid = s_claim.get("claim_id")
                if isinstance(p_cid, str) and isinstance(s_cid, str):
                    claim_to_parent[s_cid] = p_cid
        for row in supp.evidence:
            ref = _ref_from_mapping(row)
            if ref is None:
                continue
            p_cid = claim_to_parent.get(str(row.get("claim_id", "")))
            if p_cid is not None:
                by_claim.setdefault(p_cid, set()).add(ref)
    return by_claim


def _build_round2_plans(
    capture: c3_capture.CaptureResult,
) -> list[_Round2ItemPlan]:
    plans: list[_Round2ItemPlan] = []
    seen_keys: set[str] = set()
    for sample in capture.samples:
        supp_by_claim = _paired_supplement_refs_by_claim(capture, sample)
        for claim in sample.claims:
            claim_id = str(claim["claim_id"])
            item_key = round2_item_key(sample, claim_id)
            if item_key in seen_keys:
                raise BlindPolicyError(
                    f"Duplicate Round 2 item key: {item_key!r}"
                )
            seen_keys.add(item_key)
            orig_refs: set[DocVersionRef] = set()
            for occ in claim.get("occurrences", ()):
                for cit in occ.get("original_citations", ()):
                    ref = _ref_from_mapping(cit)
                    if ref is not None:
                        orig_refs.add(ref)
            other_refs: set[DocVersionRef] = set()
            supp_refs: set[DocVersionRef] = set(supp_by_claim.get(claim_id, ()))
            for row in sample.evidence:
                if str(row.get("claim_id", "")) != claim_id:
                    continue
                ref = _ref_from_mapping(row)
                if ref is None:
                    continue
                scopes = {
                    a.get("source_scope")
                    for a in row.get("associations", ())
                    if isinstance(a, Mapping)
                }
                if "original_citation" in scopes:
                    orig_refs.add(ref)
                if "same_round_other" in scopes:
                    other_refs.add(ref)
                if "supplement" in scopes:
                    supp_refs.add(ref)
            all_unique = sorted(orig_refs | other_refs | supp_refs)
            plans.append(
                _Round2ItemPlan(
                    item_key=item_key,
                    sample=sample,
                    claim=claim,
                    all_refs=tuple(all_unique),
                    orig_refs=frozenset(orig_refs),
                    other_refs=frozenset(other_refs),
                    supp_refs=frozenset(supp_refs),
                )
            )
    return plans


def _reviewer_exposure_reason(
    reviewer_id: str,
    plan: _Round1ItemPlan,
    profiles_by_id: Mapping[str, ReviewerProfile],
    assigned_versions: Mapping[str, set[DocVersionRef]],
    assigned_forbidden: Mapping[str, set[DocVersionRef]],
) -> str | None:
    profile = profiles_by_id.get(reviewer_id)
    known_versions: set[DocVersionRef] = set(
        assigned_versions.get(reviewer_id, ())
    )
    if profile is not None:
        known_versions.update(profile.seen_doc_versions)
        known_versions.update(profile.visible_doc_versions)
    for seen in known_versions:
        for forbid in plan.forbidden_refs:
            if _doc_versions_overlap(seen, forbid):
                return (
                    f"reviewer {reviewer_id!r} has seen/visible conflicting "
                    f"material {forbid.doc_id}@{forbid.version} for "
                    f"{plan.item_key!r}"
                )
    prev_forbidden = assigned_forbidden.get(reviewer_id, set())
    for own in plan.own_orig_refs:
        for forbid in prev_forbidden:
            if _doc_versions_overlap(own, forbid):
                return (
                    f"reviewer {reviewer_id!r} would expose {own.doc_id}"
                    f"@{own.version} across occurrences"
                )
    return None


def _merge_profiles(
    *sources: Sequence[ReviewerProfile] | None,
) -> dict[str, ReviewerProfile]:
    merged: dict[str, ReviewerProfile] = {}
    for source in sources:
        for prof in source or ():
            existing = merged.get(prof.reviewer_id)
            if existing is None:
                merged[prof.reviewer_id] = prof
            else:
                merged[prof.reviewer_id] = ReviewerProfile(
                    reviewer_id=prof.reviewer_id,
                    seen_doc_versions=(
                        existing.seen_doc_versions | prof.seen_doc_versions
                    ),
                    visible_doc_versions=(
                        existing.visible_doc_versions
                        | prof.visible_doc_versions
                    ),
                )
    return merged


def _resolve_round1_seats(
    plans: Sequence[_Round1ItemPlan],
    *,
    assignments: Mapping[str, SeatAssignment] | None,
    default_seats: SeatAssignment | None,
    reviewer_pool: Sequence[ReviewerProfile] | None,
    reviewer_profiles: Sequence[ReviewerProfile] | None,
) -> dict[str, SeatAssignment]:
    profiles_by_id = _merge_profiles(reviewer_pool, reviewer_profiles)

    assigned_versions: dict[str, set[DocVersionRef]] = {}
    assigned_forbidden: dict[str, set[DocVersionRef]] = {}
    resolved: dict[str, SeatAssignment] = {}

    if assignments is not None or default_seats is not None:
        if assignments is not None:
            valid_keys = {plan.item_key for plan in plans}
            extra_keys = sorted(set(assignments.keys()).difference(valid_keys))
            if extra_keys:
                raise BlindPolicyError(
                    f"Unknown assignment item keys: {extra_keys}"
                )
        for plan in plans:
            if assignments is not None and plan.item_key in assignments:
                seats = assignments[plan.item_key]
            elif default_seats is not None:
                seats = default_seats
            else:
                raise BlindPolicyError(
                    f"Missing seat assignment for item {plan.item_key!r}."
                )
            if not isinstance(seats, SeatAssignment):
                raise BlindPolicyError(
                    "Seat assignment entry must be SeatAssignment."
                )
            for seat_id in seats.as_tuple():
                err = _reviewer_exposure_reason(
                    seat_id,
                    plan,
                    profiles_by_id,
                    assigned_versions,
                    assigned_forbidden,
                )
                if err is not None:
                    raise ExposureConflictError(err)
            for seat_id in seats.as_tuple():
                assigned_versions.setdefault(seat_id, set()).update(
                    plan.own_orig_refs
                )
                assigned_forbidden.setdefault(seat_id, set()).update(
                    plan.forbidden_refs
                )
            resolved[plan.item_key] = seats
        return resolved

    if reviewer_pool is None:
        raise BlindPolicyError(
            "Round 1 requires assignments, default_seats, or reviewer_pool."
        )

    pool_ids = list(dict.fromkeys(p.reviewer_id for p in reviewer_pool))
    for plan in plans:
        chosen: list[str] = []
        for rev_id in pool_ids:
            err = _reviewer_exposure_reason(
                rev_id,
                plan,
                profiles_by_id,
                assigned_versions,
                assigned_forbidden,
            )
            if err is None:
                chosen.append(rev_id)
            if len(chosen) == 3:
                break
        if len(chosen) < 3:
            raise ExposureConflictError(
                f"Insufficient conflict-free reviewers for {plan.item_key!r}; "
                "need 3 distinct seats."
            )
        seats = SeatAssignment(chosen[0], chosen[1], chosen[2])
        for seat_id in seats.as_tuple():
            assigned_versions.setdefault(seat_id, set()).update(
                plan.own_orig_refs
            )
            assigned_forbidden.setdefault(seat_id, set()).update(
                plan.forbidden_refs
            )
        resolved[plan.item_key] = seats
    return resolved


def _resolve_round2_seats(
    plans: Sequence[_Round2ItemPlan],
    *,
    assignments: Mapping[str, SeatAssignment] | None,
    default_seats: SeatAssignment | None,
    reviewer_pool: Sequence[ReviewerProfile] | None,
    reviewer_profiles: Sequence[ReviewerProfile] | None,
    disallowed_versions: frozenset[DocVersionRef] = frozenset(),
) -> dict[str, SeatAssignment]:
    profiles_by_id = _merge_profiles(reviewer_pool, reviewer_profiles)

    def _r2_blocked(rev_id: str) -> bool:
        if not disallowed_versions:
            return False
        prof = profiles_by_id.get(rev_id)
        if prof is None:
            return False
        known = prof.seen_doc_versions | prof.visible_doc_versions
        return any(
            _doc_versions_overlap(seen, forbid)
            for seen in known
            for forbid in disallowed_versions
        )

    resolved: dict[str, SeatAssignment] = {}
    if assignments is not None or default_seats is not None:
        if assignments is not None:
            valid_keys = {plan.item_key for plan in plans}
            extra_keys = sorted(set(assignments.keys()).difference(valid_keys))
            if extra_keys:
                raise BlindPolicyError(
                    f"Unknown Round 2 assignment item keys: {extra_keys}"
                )
        for plan in plans:
            if assignments is not None and plan.item_key in assignments:
                seats = assignments[plan.item_key]
            elif default_seats is not None:
                seats = default_seats
            else:
                raise BlindPolicyError(
                    f"Missing Round 2 seat assignment for {plan.item_key!r}."
                )
            if not isinstance(seats, SeatAssignment):
                raise BlindPolicyError(
                    "Seat assignment entry must be SeatAssignment."
                )
            for rev_id in seats.as_tuple():
                if _r2_blocked(rev_id):
                    raise ExposureConflictError(
                        f"Round 2 reviewer {rev_id!r} exposed to disallowed "
                        "material."
                    )
            resolved[plan.item_key] = seats
        return resolved

    if reviewer_pool is None:
        raise BlindPolicyError(
            "Round 2 requires assignments, default_seats, or reviewer_pool."
        )
    eligible = [
        rev_id
        for rev_id in dict.fromkeys(p.reviewer_id for p in reviewer_pool)
        if not _r2_blocked(rev_id)
    ]
    if len(eligible) < 3:
        raise ExposureConflictError(
            "Insufficient conflict-free reviewers for Round 2; need 3 seats."
        )
    shared = SeatAssignment(eligible[0], eligible[1], eligible[2])
    for plan in plans:
        resolved[plan.item_key] = shared
    return resolved


def _resolve_context(
    ref: DocVersionRef, context_reader: ContextReader | None
) -> tuple[str, str]:
    """Read authorized untruncated full context; never fall back to snippet."""
    if context_reader is None:
        return (CONTEXT_INSUFFICIENT, "")
    if ref.version is None or ref.version_source is None:
        return (CONTEXT_INSUFFICIENT, "")
    ctx = context_reader(ref.doc_id, ref.version, ref.version_source)
    if ctx is None or not isinstance(ctx, AuthorizedContext):
        return (CONTEXT_INSUFFICIENT, "")
    if (
        ctx.doc_id != ref.doc_id
        or ctx.version != ref.version
        or ctx.version_source != ref.version_source
    ):
        return (CONTEXT_INSUFFICIENT, "")
    if (
        ctx.authorized is not True
        or ctx.acquisition_scope != "full_text"
        or ctx.is_complete_context is not True
        or not isinstance(ctx.content, str)
        or not ctx.content.strip()
    ):
        return (CONTEXT_INSUFFICIENT, "")
    return (CONTEXT_SUFFICIENT, ctx.content)


def _fresh_id(prefix: str, used: set[str], nbytes: int = 12) -> str:
    while True:
        candidate = f"{prefix}-{secrets.token_hex(nbytes)}"
        if candidate not in used:
            used.add(candidate)
            return candidate


def _serialize_tsv(
    columns: tuple[str, ...], rows: Sequence[Sequence[str]]
) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        if len(row) != len(columns):
            raise BlindPolicyError("TSV row width violates allowlisted schema.")
        writer.writerow(row)
    return buf.getvalue().encode("utf-8")


def _read_strict_regular_bytes(path: Path) -> bytes:
    audit_common.reject_symlink_components(path)
    lexical = audit_common.lexical_absolute(path)
    fd = os.open(lexical, _READ_PRIVATE_FLAGS)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RoundLockError(f"Expected regular file: {lexical}")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            return handle.read()
    finally:
        os.close(fd)


def _read_private_bytes(
    path: Path,
    *,
    repo_root: Path = audit_common.REPO_ROOT,
    require_private_permissions: bool = True,
) -> bytes:
    validated = audit_common.validate_external_secret_path(
        path,
        repo_root=repo_root,
        must_exist=True,
        require_private_permissions=require_private_permissions,
    )
    fd = os.open(validated, _READ_PRIVATE_FLAGS)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RoundLockError("External secret file must be regular.")
        if require_private_permissions:
            if st.st_uid != os.getuid():
                raise RoundLockError(
                    "External secret file must be owned by current user."
                )
            if stat.S_IMODE(st.st_mode) != 0o600:
                raise RoundLockError(
                    "External secret file permissions must be exactly 0600."
                )
        with os.fdopen(fd, "rb", closefd=False) as handle:
            return handle.read()
    finally:
        os.close(fd)


def _ensure_non_overlapping_secret_path(
    secret_path: Path,
    output_dir: Path,
    *,
    repo_root: Path,
    require_private_parent: bool,
) -> Path:
    validated = audit_common.validate_external_secret_path(
        secret_path,
        repo_root=repo_root,
        must_exist=False,
        allow_existing=False,
        require_private_permissions=require_private_parent,
    )
    out_lex = audit_common.lexical_absolute(output_dir)
    out_res = Path(os.fspath(output_dir)).resolve(strict=False)
    sec_res = Path(os.fspath(secret_path)).resolve(strict=False)
    for out_p in (out_lex, out_res):
        for sec_p in (validated, sec_res):
            if audit_common.is_same_or_ancestor(
                out_p, sec_p
            ) or audit_common.is_same_or_ancestor(sec_p, out_p):
                raise BlindPolicyError(
                    "Secret mapping path cannot overlap blind output directory."
                )
    return validated


def _write_blind_artifacts(
    *,
    round_dir: Path,
    sheet_bytes: bytes,
    tsv_bytes: bytes,
) -> tuple[Path, Path]:
    round_dir.mkdir(parents=True, exist_ok=False)
    sheet_json_path = round_dir / SHEET_JSON_NAME
    sheet_tsv_path = round_dir / SHEET_TSV_NAME
    audit_common._atomic_write_bytes(sheet_json_path, sheet_bytes)
    audit_common._atomic_write_bytes(sheet_tsv_path, tsv_bytes)
    return sheet_json_path, sheet_tsv_path


def _write_mapping_then_sheets(
    *,
    validated_secret: Path,
    mapping_bytes: bytes,
    round_dir: Path,
    sheet_bytes: bytes,
    tsv_bytes: bytes,
    repo_root: Path,
    require_private_parent: bool,
) -> tuple[Path, Path, Path]:
    written_mapping = audit_common.write_exclusive_private_file(
        validated_secret,
        mapping_bytes,
        repo_root=repo_root,
        require_private_parent=require_private_parent,
    )
    try:
        sheet_json_path, sheet_tsv_path = _write_blind_artifacts(
            round_dir=round_dir,
            sheet_bytes=sheet_bytes,
            tsv_bytes=tsv_bytes,
        )
    except BaseException:
        try:
            written_mapping.unlink()
        except OSError:
            pass
        shutil.rmtree(round_dir, ignore_errors=True)
        raise
    return written_mapping, sheet_json_path, sheet_tsv_path


def build_original_sheet(
    capture: c3_capture.CaptureResult,
    *,
    output_dir: Path,
    secret_mapping_path: Path,
    assignments: Mapping[str, SeatAssignment] | None = None,
    default_seats: SeatAssignment | None = None,
    reviewer_pool: Sequence[ReviewerProfile] | None = None,
    reviewer_profiles: Sequence[ReviewerProfile] | None = None,
    context_reader: ContextReader | None = None,
    repo_root: Path = audit_common.REPO_ROOT,
    require_private_parent: bool = True,
) -> BlindPackage:
    """Build isolated Round 1 original-citation blind sheet and mapping."""
    batch_digest = capture_batch_digest(capture)
    validated_secret = _ensure_non_overlapping_secret_path(
        secret_mapping_path,
        output_dir,
        repo_root=repo_root,
        require_private_parent=require_private_parent,
    )
    plans = _build_round1_plans(capture)
    seat_map = _resolve_round1_seats(
        plans,
        assignments=assignments,
        default_seats=default_seats,
        reviewer_pool=reviewer_pool,
        reviewer_profiles=reviewer_profiles,
    )
    isolated_dir = audit_common.ensure_isolated_output_dir(
        output_dir,
        topic="claim-verification",
        repo_root=repo_root,
    )

    used_ids: set[str] = set()
    sheet_id = _fresh_id("S1", used_ids, nbytes=12)
    public_items: list[dict[str, Any]] = []
    mapping_items: list[dict[str, Any]] = []

    for plan in plans:
        blind_id = _fresh_id("R1", used_ids, nbytes=12)
        seats = seat_map[plan.item_key]
        raw_cits = list(plan.occ.get("original_citations", ()))
        mat_public: list[dict[str, Any]] = []
        mat_mapping: list[dict[str, Any]] = []
        if not raw_cits:
            m_bid = _fresh_id("M1", used_ids, nbytes=8)
            mat_public.append(
                {
                    "material_blind_id": m_bid,
                    "context_status": CONTEXT_PLACEHOLDER,
                    "full_context": "",
                }
            )
            mat_mapping.append(
                {
                    "material_blind_id": m_bid,
                    "has_original_citation": False,
                    "citation_ref": None,
                    "doc_id": None,
                    "version": None,
                    "version_source": None,
                    "context_status": CONTEXT_PLACEHOLDER,
                }
            )
        else:
            for cit in raw_cits:
                m_bid = _fresh_id("M1", used_ids, nbytes=8)
                ref = _ref_from_mapping(cit)
                if ref is None:
                    ctx_status, full_ctx = CONTEXT_INSUFFICIENT, ""
                else:
                    ctx_status, full_ctx = _resolve_context(ref, context_reader)
                mat_public.append(
                    {
                        "material_blind_id": m_bid,
                        "context_status": ctx_status,
                        "full_context": full_ctx,
                    }
                )
                mat_mapping.append(
                    {
                        "material_blind_id": m_bid,
                        "has_original_citation": True,
                        "citation_ref": _req_opt_str(
                            cit.get("citation_ref"), "citation_ref"
                        ),
                        "doc_id": None if ref is None else ref.doc_id,
                        "version": None if ref is None else ref.version,
                        "version_source": (
                            None if ref is None else ref.version_source
                        ),
                        "context_status": ctx_status,
                    }
                )
        paired_mats = list(zip(mat_public, mat_mapping, strict=True))
        _SYSTEM_RNG.shuffle(paired_mats)
        mat_public = [p[0] for p in paired_mats]
        mat_mapping = [p[1] for p in paired_mats]

        qualifiers = [
            str(q) for q in plan.claim.get("qualifiers", ()) if isinstance(q, str)
        ]
        public_items.append(
            {
                "blind_id": blind_id,
                "statement_text": str(plan.claim["text"]),
                "qualifiers": qualifiers,
                "quote": str(plan.occ["quote"]),
                "quote_context": str(plan.occ["context"]),
                "materials": mat_public,
            }
        )
        mapping_items.append(
            {
                "blind_id": blind_id,
                "question_id": plan.sample.question_id,
                "condition": plan.sample.condition,
                "replicate_id": plan.sample.replicate_id,
                "verification_id": plan.sample.verification_id,
                "claim_id": str(plan.claim["claim_id"]),
                "occurrence_id": str(plan.occ["occurrence_id"]),
                "seat_a": seats.seat_a,
                "seat_b": seats.seat_b,
                "seat_tie": seats.seat_tie,
                "materials": mat_mapping,
            }
        )

    paired_items = list(zip(public_items, mapping_items, strict=True))
    _SYSTEM_RNG.shuffle(paired_items)
    public_items = [p[0] for p in paired_items]
    mapping_items = [p[1] for p in paired_items]

    sheet_payload: dict[str, Any] = {
        "round": ROUND1_NAME,
        "sheet_id": sheet_id,
        "item_count": len(public_items),
        "items": public_items,
    }
    tsv_rows: list[tuple[str, ...]] = []
    unit_count = 0
    for item in public_items:
        quals_json = audit_common.canonical_json_bytes(
            item["qualifiers"]
        ).decode("utf-8")
        for mat in item["materials"]:
            unit_count += 1
            tsv_rows.append(
                (
                    item["blind_id"],
                    mat["material_blind_id"],
                    item["statement_text"],
                    quals_json,
                    item["quote"],
                    item["quote_context"],
                    mat["context_status"],
                    mat["full_context"],
                    "",
                    "",
                    "",
                )
            )

    sheet_bytes = audit_common.canonical_json_bytes(sheet_payload) + b"\n"
    tsv_bytes = _serialize_tsv(ROUND1_SHEET_COLUMNS, tsv_rows)
    sheet_digest = audit_common.sha256_bytes(sheet_bytes)
    mapping_payload: dict[str, Any] = {
        "schema_version": BLIND_SCHEMA_VERSION,
        "round": ROUND1_NAME,
        "sheet_id": sheet_id,
        "batch_digest": batch_digest,
        "sheet_digest": sheet_digest,
        "item_count": len(mapping_items),
        "unit_count": unit_count,
        "parent_round1_lock_digest": None,
        "items": mapping_items,
    }
    mapping_bytes = audit_common.canonical_json_bytes(mapping_payload) + b"\n"
    mapping_digest = audit_common.sha256_bytes(mapping_bytes)
    round_dir = isolated_dir / ROUND1_DIR_NAME
    written_mapping, sheet_json_path, sheet_tsv_path = (
        _write_mapping_then_sheets(
            validated_secret=validated_secret,
            mapping_bytes=mapping_bytes,
            round_dir=round_dir,
            sheet_bytes=sheet_bytes,
            tsv_bytes=tsv_bytes,
            repo_root=repo_root,
            require_private_parent=require_private_parent,
        )
    )
    return BlindPackage(
        round_name=ROUND1_NAME,
        sheet_id=sheet_id,
        batch_digest=batch_digest,
        sheet_digest=sheet_digest,
        mapping_digest=mapping_digest,
        round_dir=round_dir,
        sheet_json_path=sheet_json_path,
        sheet_tsv_path=sheet_tsv_path,
        secret_mapping_path=written_mapping,
        item_count=len(public_items),
        unit_count=unit_count,
    )


def _validate_approval_record(
    approval_record: Mapping[str, Any],
    *,
    round_name: str,
    batch_digest: str,
    sheet_digest: str,
) -> dict[str, Any]:
    checked = _check_closed_keys(
        approval_record,
        _APPROVAL_KEYS,
        frozenset(),
        "approval_record",
        exc_cls=RoundLockError,
    )
    approver_id = _req_non_blank(
        checked["approver_id"],
        "approval_record.approver_id",
        exc_cls=RoundLockError,
    )
    approved_at = _req_non_blank(
        checked["approved_at"],
        "approval_record.approved_at",
        exc_cls=RoundLockError,
    )
    scope = _req_non_blank(
        checked["approval_scope"],
        "approval_record.approval_scope",
        exc_cls=RoundLockError,
    )
    if scope != round_name:
        raise RoundLockError(
            f"approval_scope {scope!r} does not match round {round_name!r}."
        )
    a_batch = _req_hex64(
        checked["batch_digest"], "approval_record.batch_digest"
    )
    a_sheet = _req_hex64(
        checked["sheet_digest"], "approval_record.sheet_digest"
    )
    if a_batch != batch_digest:
        raise RoundLockError("approval_record batch_digest mismatch.")
    if a_sheet != sheet_digest:
        raise RoundLockError("approval_record sheet_digest mismatch.")
    return {
        "approver_id": approver_id,
        "approved_at": approved_at,
        "approval_scope": scope,
        "batch_digest": a_batch,
        "sheet_digest": a_sheet,
    }


def _unit_specs_from_mapping(
    mapping: Mapping[str, Any], round_name: str
) -> dict[tuple[str, str | None], dict[str, Any]]:
    specs: dict[tuple[str, str | None], dict[str, Any]] = {}
    items = mapping.get("items")
    if not isinstance(items, list):
        raise RoundLockError("Secret mapping items must be a list.")
    for item in items:
        if not isinstance(item, Mapping):
            raise RoundLockError("Secret mapping item must be an object.")
        bid = _req_non_blank(item.get("blind_id"), "mapping.blind_id")
        seats = SeatAssignment(
            _req_non_blank(item.get("seat_a"), "mapping.seat_a"),
            _req_non_blank(item.get("seat_b"), "mapping.seat_b"),
            _req_non_blank(item.get("seat_tie"), "mapping.seat_tie"),
        )
        mats = item.get("materials", ())
        if not isinstance(mats, list):
            raise RoundLockError("Secret mapping materials must be a list.")
        if round_name == ROUND1_NAME:
            for mat in mats:
                if not isinstance(mat, Mapping):
                    raise RoundLockError("Invalid Round 1 material mapping.")
                m_bid = _req_non_blank(
                    mat.get("material_blind_id"), "mapping.material_blind_id"
                )
                key = (bid, m_bid)
                if key in specs:
                    raise RoundLockError(f"Duplicate mapping unit {key!r}.")
                specs[key] = {
                    "item": item,
                    "material": mat,
                    "seats": seats,
                    "context_status": _req_non_blank(
                        mat.get("context_status"), "mapping.context_status"
                    ),
                }
        elif round_name == ROUND2_NAME:
            key = (bid, None)
            if key in specs:
                raise RoundLockError(f"Duplicate mapping unit {key!r}.")
            has_sufficient = any(
                isinstance(m, Mapping)
                and m.get("context_status") == CONTEXT_SUFFICIENT
                for m in mats
            )
            has_non_ph = any(
                isinstance(m, Mapping)
                and m.get("context_status") != CONTEXT_PLACEHOLDER
                for m in mats
            )
            if has_sufficient:
                agg_status = CONTEXT_SUFFICIENT
            elif has_non_ph:
                agg_status = CONTEXT_INSUFFICIENT
            else:
                agg_status = CONTEXT_PLACEHOLDER
            specs[key] = {
                "item": item,
                "materials": mats,
                "seats": seats,
                "context_status": agg_status,
            }
        else:
            raise RoundLockError(f"Unsupported round name: {round_name!r}")
    return specs


def _validate_r1_verdict(
    verdict: RoundSubmission | TieBreakerDecision,
    context_status: str,
    label: str,
) -> tuple[str, str]:
    acc = verdict.accessibility
    rel = verdict.citation_relation
    if acc not in VALID_R1_ACCESSIBILITY:
        raise RoundLockError(f"Invalid Round 1 accessibility in {label}: {acc!r}")
    if rel not in VALID_R1_RELATIONS:
        raise RoundLockError(
            f"Invalid Round 1 citation_relation in {label}: {rel!r}"
        )
    if context_status == CONTEXT_PLACEHOLDER:
        if acc != "not_applicable" or rel != "unjudgeable":
            raise RoundLockError(
                f"Neutral placeholder in {label} must record "
                "not_applicable/unjudgeable."
            )
    elif context_status == CONTEXT_INSUFFICIENT:
        if rel != "unjudgeable":
            raise RoundLockError(
                f"Item with insufficient_context in {label} must record "
                "citation_relation='unjudgeable'."
            )
        if not verdict.reason.strip():
            raise RoundLockError(
                f"Item with insufficient_context in {label} requires reason."
            )
    elif acc in {"inaccessible", "unjudgeable"} and rel != "unjudgeable":
        raise RoundLockError(
            f"Non-accessible citation in {label} must keep relation "
            "'unjudgeable'."
        )
    return (acc, rel)


def _validate_r2_verdict(
    verdict: RoundSubmission | TieBreakerDecision,
    context_status: str,
    label: str,
) -> tuple[str, str]:
    factual = verdict.factual_correctness
    interp = verdict.interpretation_valid
    if factual not in VALID_R2_FACTUAL:
        raise RoundLockError(
            f"Invalid Round 2 factual_correctness in {label}: {factual!r}"
        )
    if interp not in VALID_R2_INTERPRETATION:
        raise RoundLockError(
            f"Invalid Round 2 interpretation_valid in {label}: {interp!r}"
        )
    if context_status in {CONTEXT_PLACEHOLDER, CONTEXT_INSUFFICIENT}:
        if factual != "unjudgeable" or interp != "unjudgeable":
            raise RoundLockError(
                f"Round 2 item without sufficient context in {label} must "
                "record unjudgeable for factual and interpretation."
            )
    return (factual, interp)


def _evaluate_submissions_and_ties(
    *,
    round_name: str,
    specs: Mapping[tuple[str, str | None], dict[str, Any]],
    submissions: Sequence[RoundSubmission],
    tie_breakers: Sequence[TieBreakerDecision],
) -> tuple[
    tuple[RoundSubmission, ...],
    tuple[TieBreakerDecision, ...],
    dict[tuple[str, str | None], dict[str, Any]],
]:
    subs_by_unit: dict[tuple[str, str | None], dict[str, RoundSubmission]] = {}
    for sub in submissions:
        if not isinstance(sub, RoundSubmission):
            raise RoundLockError("Submission entry must be RoundSubmission.")
        key = (
            sub.blind_id,
            sub.material_blind_id if round_name == ROUND1_NAME else None,
        )
        if round_name == ROUND2_NAME and sub.material_blind_id is not None:
            raise RoundLockError(
                "Round 2 submission must not set material_blind_id."
            )
        if key not in specs:
            raise RoundLockError(f"Unknown submission unit: {key!r}")
        seats: SeatAssignment = specs[key]["seats"]
        if sub.reviewer_id not in {seats.seat_a, seats.seat_b}:
            raise RoundLockError(
                f"Unauthorized or reused reviewer {sub.reviewer_id!r} for "
                f"dual submission on {key!r}."
            )
        unit_subs = subs_by_unit.setdefault(key, {})
        if sub.reviewer_id in unit_subs:
            raise RoundLockError(
                f"Duplicate submission by {sub.reviewer_id!r} on {key!r}."
            )
        unit_subs[sub.reviewer_id] = sub

    ties_by_unit: dict[tuple[str, str | None], TieBreakerDecision] = {}
    for tie in tie_breakers:
        if not isinstance(tie, TieBreakerDecision):
            raise RoundLockError(
                "Tie-breaker entry must be TieBreakerDecision."
            )
        key = (
            tie.blind_id,
            tie.material_blind_id if round_name == ROUND1_NAME else None,
        )
        if round_name == ROUND2_NAME and tie.material_blind_id is not None:
            raise RoundLockError(
                "Round 2 tie-breaker must not set material_blind_id."
            )
        if key not in specs:
            raise RoundLockError(f"Unknown tie-breaker unit: {key!r}")
        seats = specs[key]["seats"]
        if tie.reviewer_id != seats.seat_tie or tie.reviewer_id in {
            seats.seat_a,
            seats.seat_b,
        }:
            raise RoundLockError(
                f"Invalid tie-breaker identity {tie.reviewer_id!r} on {key!r}."
            )
        if key in ties_by_unit:
            raise RoundLockError(f"Duplicate tie-breaker on {key!r}.")
        ties_by_unit[key] = tie

    resolved: dict[tuple[str, str | None], dict[str, Any]] = {}
    for key, spec in sorted(
        specs.items(), key=lambda pair: (pair[0][0], pair[0][1] or "")
    ):
        seats = spec["seats"]
        unit_subs = subs_by_unit.get(key, {})
        if seats.seat_a not in unit_subs or seats.seat_b not in unit_subs:
            raise RoundLockError(f"Missing dual submission for unit {key!r}.")
        sub_a = unit_subs[seats.seat_a]
        sub_b = unit_subs[seats.seat_b]
        ctx_status = spec["context_status"]
        if round_name == ROUND1_NAME:
            pair_a = _validate_r1_verdict(sub_a, ctx_status, f"{key}:seat_a")
            pair_b = _validate_r1_verdict(sub_b, ctx_status, f"{key}:seat_b")
        else:
            pair_a = _validate_r2_verdict(sub_a, ctx_status, f"{key}:seat_a")
            pair_b = _validate_r2_verdict(sub_b, ctx_status, f"{key}:seat_b")

        disagreed = pair_a != pair_b
        tie_opt = ties_by_unit.get(key)
        if disagreed:
            if tie_opt is None:
                raise RoundLockError(
                    f"Unresolved disagreement on unit {key!r}."
                )
            if round_name == ROUND1_NAME:
                final_pair = _validate_r1_verdict(
                    tie_opt, ctx_status, f"{key}:seat_tie"
                )
            else:
                final_pair = _validate_r2_verdict(
                    tie_opt, ctx_status, f"{key}:seat_tie"
                )
            resolved_by = seats.seat_tie
            reason = tie_opt.reason
        else:
            if tie_opt is not None:
                raise RoundLockError(
                    f"Unexpected tie-breaker on agreeing unit {key!r}."
                )
            final_pair = pair_a
            resolved_by = "dual_agreement"
            reason = sub_a.reason or sub_b.reason

        resolved[key] = {
            "final": final_pair,
            "disagreed": disagreed,
            "resolved_by": resolved_by,
            "reason": reason,
            "seats": seats,
            "spec": spec,
        }

    sorted_subs = tuple(
        sorted(
            submissions,
            key=lambda s: (s.blind_id, s.material_blind_id or "", s.reviewer_id),
        )
    )
    sorted_ties = tuple(
        sorted(
            tie_breakers,
            key=lambda t: (t.blind_id, t.material_blind_id or "", t.reviewer_id),
        )
    )
    return sorted_subs, sorted_ties, resolved


def _compute_lock_digest(
    *,
    schema_version: int,
    round_name: str,
    batch_digest: str,
    sheet_digest: str,
    mapping_digest: str,
    item_count: int,
    submission_count: int,
    tie_breaker_count: int,
    submissions_digest: str,
    tie_breakers_digest: str,
    approval_record: Mapping[str, Any],
) -> str:
    payload = {
        "approval_record": dict(approval_record),
        "batch_digest": batch_digest,
        "item_count": item_count,
        "mapping_digest": mapping_digest,
        "round_name": round_name,
        "schema_version": schema_version,
        "sheet_digest": sheet_digest,
        "submission_count": submission_count,
        "submissions_digest": submissions_digest,
        "tie_breaker_count": tie_breaker_count,
        "tie_breakers_digest": tie_breakers_digest,
    }
    return audit_common.canonical_json_digest(payload)


def _cross_check_sheet_ids(
    sheet_bytes: bytes,
    mapping: Mapping[str, Any],
    round_name: str,
) -> None:
    try:
        sheet = audit_common.load_strict_json_bytes(sheet_bytes)
    except audit_common.StrictJsonError as exc:
        raise RoundLockError(f"Invalid blind sheet JSON: {exc}") from exc
    if not isinstance(sheet, Mapping) or sheet.get("round") != round_name:
        raise RoundLockError("Blind sheet round disagrees with lock.")
    if sheet.get("sheet_id") != mapping.get("sheet_id"):
        raise RoundLockError("Blind sheet_id disagrees with secret mapping.")
    sheet_items = sheet.get("items")
    map_items = mapping.get("items")
    if not isinstance(sheet_items, list) or not isinstance(map_items, list):
        raise RoundLockError("Blind sheet/mapping items must be lists.")
    s_pairs = {
        (
            str(it.get("blind_id")),
            tuple(
                sorted(
                    str(m.get("material_blind_id"))
                    for m in it.get("materials", ())
                )
            ),
        )
        for it in sheet_items
        if isinstance(it, Mapping)
    }
    m_pairs = {
        (
            str(it.get("blind_id")),
            tuple(
                sorted(
                    str(m.get("material_blind_id"))
                    for m in it.get("materials", ())
                )
            ),
        )
        for it in map_items
        if isinstance(it, Mapping)
    }
    if s_pairs != m_pairs:
        raise RoundLockError("Blind sheet IDs disagree with secret mapping.")


def _parse_secret_mapping(
    mapping_path: Path,
    *,
    expected_round: str,
    expected_mapping_digest: str | None = None,
    repo_root: Path = audit_common.REPO_ROOT,
    require_private_permissions: bool = True,
) -> tuple[dict[str, Any], str]:
    try:
        raw = _read_private_bytes(
            mapping_path,
            repo_root=repo_root,
            require_private_permissions=require_private_permissions,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise RoundLockError(f"Secret mapping unavailable: {exc}") from exc
    digest = audit_common.sha256_bytes(raw)
    if expected_mapping_digest is not None and digest != expected_mapping_digest:
        raise RoundLockError("Secret mapping digest mismatch.")
    try:
        parsed = audit_common.load_strict_json_bytes(raw)
    except audit_common.StrictJsonError as exc:
        raise RoundLockError(f"Invalid secret mapping JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RoundLockError("Secret mapping must be a JSON object.")
    if parsed.get("schema_version") != BLIND_SCHEMA_VERSION:
        raise RoundLockError("Secret mapping schema_version mismatch.")
    if parsed.get("round") != expected_round:
        raise RoundLockError("Secret mapping round mismatch.")
    return parsed, digest


def lock_round(
    package: BlindPackage,
    *,
    submissions: Sequence[RoundSubmission],
    tie_breakers: Sequence[TieBreakerDecision] = (),
    approval_record: Mapping[str, Any],
    capture: c3_capture.CaptureResult | None = None,
    lock_path: Path | None = None,
    repo_root: Path = audit_common.REPO_ROOT,
    require_private_permissions: bool = True,
) -> RoundLock:
    """Validate and seal a completed blind round into an immutable lock."""
    if not isinstance(package, BlindPackage):
        raise RoundLockError("Expected BlindPackage instance.")
    if capture is not None:
        if capture_batch_digest(capture) != package.batch_digest:
            raise RoundLockError("Capture batch digest disagrees with package.")
    mapping, mapping_digest = _parse_secret_mapping(
        package.secret_mapping_path,
        expected_round=package.round_name,
        expected_mapping_digest=package.mapping_digest,
        repo_root=repo_root,
        require_private_permissions=require_private_permissions,
    )
    sheet_bytes = _read_strict_regular_bytes(package.sheet_json_path)
    sheet_digest = audit_common.sha256_bytes(sheet_bytes)
    if sheet_digest != package.sheet_digest or sheet_digest != mapping.get(
        "sheet_digest"
    ):
        raise RoundLockError("Blind sheet digest mismatch.")
    _cross_check_sheet_ids(sheet_bytes, mapping, package.round_name)
    if mapping.get("batch_digest") != package.batch_digest:
        raise RoundLockError("Secret mapping batch_digest mismatch.")

    clean_approval = _validate_approval_record(
        approval_record,
        round_name=package.round_name,
        batch_digest=package.batch_digest,
        sheet_digest=sheet_digest,
    )
    specs = _unit_specs_from_mapping(mapping, package.round_name)
    sorted_subs, sorted_ties, _ = _evaluate_submissions_and_ties(
        round_name=package.round_name,
        specs=specs,
        submissions=submissions,
        tie_breakers=tie_breakers,
    )
    subs_digest = audit_common.canonical_json_digest(
        [s.to_dict() for s in sorted_subs]
    )
    ties_digest = audit_common.canonical_json_digest(
        [t.to_dict() for t in sorted_ties]
    )
    lock_digest = _compute_lock_digest(
        schema_version=BLIND_SCHEMA_VERSION,
        round_name=package.round_name,
        batch_digest=package.batch_digest,
        sheet_digest=sheet_digest,
        mapping_digest=mapping_digest,
        item_count=len(specs),
        submission_count=len(sorted_subs),
        tie_breaker_count=len(sorted_ties),
        submissions_digest=subs_digest,
        tie_breakers_digest=ties_digest,
        approval_record=clean_approval,
    )
    lock = RoundLock(
        schema_version=BLIND_SCHEMA_VERSION,
        round_name=package.round_name,
        batch_digest=package.batch_digest,
        sheet_digest=sheet_digest,
        mapping_digest=mapping_digest,
        item_count=len(specs),
        submission_count=len(sorted_subs),
        tie_breaker_count=len(sorted_ties),
        submissions=sorted_subs,
        tie_breakers=sorted_ties,
        submissions_digest=subs_digest,
        tie_breakers_digest=ties_digest,
        approval_record=clean_approval,
        lock_digest=lock_digest,
    )
    if lock_path is not None:
        write_round_lock(
            lock,
            lock_path,
            repo_root=repo_root,
            require_private_parent=require_private_permissions,
        )
    return lock


def write_round_lock(
    lock: RoundLock,
    path: Path,
    *,
    repo_root: Path = audit_common.REPO_ROOT,
    require_private_parent: bool = True,
) -> Path:
    """Persist a RoundLock exclusively outside the repository with mode 0600."""
    encoded = audit_common.canonical_json_bytes(lock.to_dict()) + b"\n"
    return audit_common.write_exclusive_private_file(
        path,
        encoded,
        repo_root=repo_root,
        require_private_parent=require_private_parent,
    )


def read_round_lock(
    path: Path,
    *,
    repo_root: Path = audit_common.REPO_ROOT,
    require_private_permissions: bool = True,
) -> RoundLock:
    """Read and parse a RoundLock from an external private JSON file."""
    try:
        raw = _read_private_bytes(
            path,
            repo_root=repo_root,
            require_private_permissions=require_private_permissions,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise RoundLockError(f"Round lock unavailable: {exc}") from exc
    try:
        parsed = audit_common.load_strict_json_bytes(raw)
    except audit_common.StrictJsonError as exc:
        raise RoundLockError(f"Invalid round lock JSON: {exc}") from exc
    return RoundLock.from_dict(parsed)


def _verify_round_lock(
    lock: RoundLock,
    *,
    expected_round: str,
    mapping_path: Path,
    sheet_path: Path | None,
    capture: c3_capture.CaptureResult | None,
    repo_root: Path,
    require_private_permissions: bool,
) -> tuple[dict[str, Any], dict[tuple[str, str | None], dict[str, Any]]]:
    if not isinstance(lock, RoundLock):
        raise RoundLockError(f"Missing or invalid {expected_round} RoundLock.")
    if isinstance(lock.schema_version, bool) or (
        lock.schema_version != BLIND_SCHEMA_VERSION
    ):
        raise RoundLockError("Unsupported RoundLock schema_version.")
    if lock.round_name != expected_round:
        raise RoundLockError(
            f"Expected round {expected_round!r}, got {lock.round_name!r}."
        )
    _req_hex64(lock.batch_digest, "batch_digest")
    _req_hex64(lock.sheet_digest, "sheet_digest")
    _req_hex64(lock.mapping_digest, "mapping_digest")
    _req_hex64(lock.submissions_digest, "submissions_digest")
    _req_hex64(lock.tie_breakers_digest, "tie_breakers_digest")
    _req_hex64(lock.lock_digest, "lock_digest")

    if capture is not None:
        if capture_batch_digest(capture) != lock.batch_digest:
            raise RoundLockError(
                "Capture batch digest does not match locked batch."
            )

    mapping, mapping_digest = _parse_secret_mapping(
        mapping_path,
        expected_round=expected_round,
        expected_mapping_digest=lock.mapping_digest,
        repo_root=repo_root,
        require_private_permissions=require_private_permissions,
    )
    if mapping.get("batch_digest") != lock.batch_digest:
        raise RoundLockError("Mapping batch_digest disagrees with RoundLock.")
    if mapping.get("sheet_digest") != lock.sheet_digest:
        raise RoundLockError("Mapping sheet_digest disagrees with RoundLock.")

    if sheet_path is not None:
        sheet_bytes = _read_strict_regular_bytes(sheet_path)
        if audit_common.sha256_bytes(sheet_bytes) != lock.sheet_digest:
            raise RoundLockError("Blind sheet digest disagrees with RoundLock.")
        _cross_check_sheet_ids(sheet_bytes, mapping, expected_round)

    clean_approval = _validate_approval_record(
        lock.approval_record,
        round_name=expected_round,
        batch_digest=lock.batch_digest,
        sheet_digest=lock.sheet_digest,
    )
    specs = _unit_specs_from_mapping(mapping, expected_round)
    sorted_subs, sorted_ties, resolved = _evaluate_submissions_and_ties(
        round_name=expected_round,
        specs=specs,
        submissions=lock.submissions,
        tie_breakers=lock.tie_breakers,
    )
    subs_digest = audit_common.canonical_json_digest(
        [s.to_dict() for s in sorted_subs]
    )
    ties_digest = audit_common.canonical_json_digest(
        [t.to_dict() for t in sorted_ties]
    )
    if subs_digest != lock.submissions_digest:
        raise RoundLockError("RoundLock submissions_digest mismatch.")
    if ties_digest != lock.tie_breakers_digest:
        raise RoundLockError("RoundLock tie_breakers_digest mismatch.")
    if lock.item_count != len(specs):
        raise RoundLockError("RoundLock item_count mismatch.")
    if lock.submission_count != 2 * len(specs) or lock.submission_count != len(
        sorted_subs
    ):
        raise RoundLockError("RoundLock submission_count mismatch.")
    if lock.tie_breaker_count != len(sorted_ties):
        raise RoundLockError("RoundLock tie_breaker_count mismatch.")
    expected_digest = _compute_lock_digest(
        schema_version=lock.schema_version,
        round_name=lock.round_name,
        batch_digest=lock.batch_digest,
        sheet_digest=lock.sheet_digest,
        mapping_digest=mapping_digest,
        item_count=lock.item_count,
        submission_count=lock.submission_count,
        tie_breaker_count=lock.tie_breaker_count,
        submissions_digest=subs_digest,
        tie_breakers_digest=ties_digest,
        approval_record=clean_approval,
    )
    if expected_digest != lock.lock_digest:
        raise RoundLockError("RoundLock lock_digest verification failed.")
    return mapping, resolved


def open_fact_round(
    lock: RoundLock,
    capture: c3_capture.CaptureResult,
    *,
    round1_mapping_path: Path,
    round1_sheet_path: Path,
    output_dir: Path,
    secret_mapping_path: Path,
    assignments: Mapping[str, SeatAssignment] | None = None,
    default_seats: SeatAssignment | None = None,
    reviewer_pool: Sequence[ReviewerProfile] | None = None,
    reviewer_profiles: Sequence[ReviewerProfile] | None = None,
    disallowed_versions: frozenset[DocVersionRef] = frozenset(),
    context_reader: ContextReader | None = None,
    repo_root: Path = audit_common.REPO_ROOT,
    require_private_parent: bool = True,
    require_private_permissions: bool = True,
) -> BlindPackage:
    """Verify Round 1 lock completely before generating isolated Round 2."""
    r1_mapping, _ = _verify_round_lock(
        lock,
        expected_round=ROUND1_NAME,
        mapping_path=round1_mapping_path,
        sheet_path=round1_sheet_path,
        capture=capture,
        repo_root=repo_root,
        require_private_permissions=require_private_permissions,
    )

    r1_used_ids: set[str] = set()
    for item in r1_mapping.get("items", ()):
        if isinstance(item, Mapping):
            bid = item.get("blind_id")
            if isinstance(bid, str):
                r1_used_ids.add(bid)
            for mat in item.get("materials", ()):
                if isinstance(mat, Mapping):
                    m_bid = mat.get("material_blind_id")
                    if isinstance(m_bid, str):
                        r1_used_ids.add(m_bid)

    plans = _build_round2_plans(capture)
    seat_map = _resolve_round2_seats(
        plans,
        assignments=assignments,
        default_seats=default_seats,
        reviewer_pool=reviewer_pool,
        reviewer_profiles=reviewer_profiles,
        disallowed_versions=disallowed_versions,
    )
    validated_secret = _ensure_non_overlapping_secret_path(
        secret_mapping_path,
        output_dir,
        repo_root=repo_root,
        require_private_parent=require_private_parent,
    )
    r1_out_parent = audit_common.lexical_absolute(round1_sheet_path).parent
    if audit_common.is_same_or_ancestor(
        r1_out_parent, audit_common.lexical_absolute(output_dir)
    ) or audit_common.is_same_or_ancestor(
        audit_common.lexical_absolute(output_dir), r1_out_parent
    ):
        raise BlindPolicyError(
            "Round 2 output directory cannot overlap Round 1 directory."
        )
    isolated_dir = audit_common.ensure_isolated_output_dir(
        output_dir,
        topic="claim-verification",
        repo_root=repo_root,
    )

    used_ids: set[str] = set(r1_used_ids)
    sheet_id = _fresh_id("S2", used_ids, nbytes=12)
    public_items: list[dict[str, Any]] = []
    mapping_items: list[dict[str, Any]] = []

    for plan in plans:
        blind_id = _fresh_id("R2", used_ids, nbytes=12)
        seats = seat_map[plan.item_key]
        mat_public: list[dict[str, Any]] = []
        mat_mapping: list[dict[str, Any]] = []
        if not plan.all_refs:
            m_bid = _fresh_id("M2", used_ids, nbytes=8)
            mat_public.append(
                {
                    "material_blind_id": m_bid,
                    "context_status": CONTEXT_PLACEHOLDER,
                    "full_context": "",
                }
            )
            mat_mapping.append(
                {
                    "material_blind_id": m_bid,
                    "doc_id": None,
                    "version": None,
                    "version_source": None,
                    "context_status": CONTEXT_PLACEHOLDER,
                }
            )
        else:
            for ref in plan.all_refs:
                m_bid = _fresh_id("M2", used_ids, nbytes=8)
                ctx_status, full_ctx = _resolve_context(ref, context_reader)
                mat_public.append(
                    {
                        "material_blind_id": m_bid,
                        "context_status": ctx_status,
                        "full_context": full_ctx,
                    }
                )
                mat_mapping.append(
                    {
                        "material_blind_id": m_bid,
                        "doc_id": ref.doc_id,
                        "version": ref.version,
                        "version_source": ref.version_source,
                        "context_status": ctx_status,
                    }
                )
        paired_mats = list(zip(mat_public, mat_mapping, strict=True))
        _SYSTEM_RNG.shuffle(paired_mats)
        mat_public = [p[0] for p in paired_mats]
        mat_mapping = [p[1] for p in paired_mats]

        qualifiers = [
            str(q) for q in plan.claim.get("qualifiers", ()) if isinstance(q, str)
        ]
        quotes = [
            {
                "quote": str(occ["quote"]),
                "quote_context": str(occ["context"]),
            }
            for occ in plan.claim.get("occurrences", ())
        ]
        _SYSTEM_RNG.shuffle(quotes)
        public_items.append(
            {
                "blind_id": blind_id,
                "statement_text": str(plan.claim["text"]),
                "qualifiers": qualifiers,
                "quotes": quotes,
                "materials": mat_public,
            }
        )
        mapping_items.append(
            {
                "blind_id": blind_id,
                "question_id": plan.sample.question_id,
                "condition": plan.sample.condition,
                "replicate_id": plan.sample.replicate_id,
                "verification_id": plan.sample.verification_id,
                "claim_id": str(plan.claim["claim_id"]),
                "seat_a": seats.seat_a,
                "seat_b": seats.seat_b,
                "seat_tie": seats.seat_tie,
                "original_material_count": len(plan.orig_refs),
                "same_round_other_material_count": len(plan.other_refs),
                "supplement_material_count": len(plan.supp_refs),
                "materials": mat_mapping,
            }
        )

    paired_items = list(zip(public_items, mapping_items, strict=True))
    _SYSTEM_RNG.shuffle(paired_items)
    public_items = [p[0] for p in paired_items]
    mapping_items = [p[1] for p in paired_items]

    sheet_payload: dict[str, Any] = {
        "round": ROUND2_NAME,
        "sheet_id": sheet_id,
        "item_count": len(public_items),
        "items": public_items,
    }
    tsv_rows: list[tuple[str, ...]] = []
    for item in public_items:
        quals_json = audit_common.canonical_json_bytes(
            item["qualifiers"]
        ).decode("utf-8")
        quotes_json = audit_common.canonical_json_bytes(item["quotes"]).decode(
            "utf-8"
        )
        for mat in item["materials"]:
            tsv_rows.append(
                (
                    item["blind_id"],
                    mat["material_blind_id"],
                    item["statement_text"],
                    quals_json,
                    quotes_json,
                    mat["context_status"],
                    mat["full_context"],
                    "",
                    "",
                    "",
                )
            )

    sheet_bytes = audit_common.canonical_json_bytes(sheet_payload) + b"\n"
    tsv_bytes = _serialize_tsv(ROUND2_SHEET_COLUMNS, tsv_rows)
    sheet_digest = audit_common.sha256_bytes(sheet_bytes)
    mapping_payload: dict[str, Any] = {
        "schema_version": BLIND_SCHEMA_VERSION,
        "round": ROUND2_NAME,
        "sheet_id": sheet_id,
        "batch_digest": lock.batch_digest,
        "sheet_digest": sheet_digest,
        "item_count": len(mapping_items),
        "unit_count": len(mapping_items),
        "parent_round1_lock_digest": lock.lock_digest,
        "items": mapping_items,
    }
    mapping_bytes = audit_common.canonical_json_bytes(mapping_payload) + b"\n"
    mapping_digest = audit_common.sha256_bytes(mapping_bytes)
    round_dir = isolated_dir / ROUND2_DIR_NAME
    written_mapping, sheet_json_path, sheet_tsv_path = (
        _write_mapping_then_sheets(
            validated_secret=validated_secret,
            mapping_bytes=mapping_bytes,
            round_dir=round_dir,
            sheet_bytes=sheet_bytes,
            tsv_bytes=tsv_bytes,
            repo_root=repo_root,
            require_private_parent=require_private_parent,
        )
    )
    return BlindPackage(
        round_name=ROUND2_NAME,
        sheet_id=sheet_id,
        batch_digest=lock.batch_digest,
        sheet_digest=sheet_digest,
        mapping_digest=mapping_digest,
        round_dir=round_dir,
        sheet_json_path=sheet_json_path,
        sheet_tsv_path=sheet_tsv_path,
        secret_mapping_path=written_mapping,
        item_count=len(public_items),
        unit_count=len(public_items),
        parent_round1_lock_digest=lock.lock_digest,
    )


def _collect_blind_ids(mapping: Mapping[str, Any]) -> set[str]:
    ids: set[str] = set()
    for item in mapping.get("items", ()):
        if isinstance(item, Mapping):
            bid = item.get("blind_id")
            if isinstance(bid, str):
                ids.add(bid)
            for mat in item.get("materials", ()):
                if isinstance(mat, Mapping):
                    m_bid = mat.get("material_blind_id")
                    if isinstance(m_bid, str):
                        ids.add(m_bid)
    return ids


def unblind_locked(
    first: RoundLock,
    second: RoundLock,
    *,
    round1_mapping_path: Path,
    round2_mapping_path: Path,
    round1_sheet_path: Path | None = None,
    round2_sheet_path: Path | None = None,
    repo_root: Path = audit_common.REPO_ROOT,
    require_private_permissions: bool = True,
) -> Adjudications:
    """Unblind batch only after both Round 1 and Round 2 locks verify."""
    r1_map, r1_resolved = _verify_round_lock(
        first,
        expected_round=ROUND1_NAME,
        mapping_path=round1_mapping_path,
        sheet_path=round1_sheet_path,
        capture=None,
        repo_root=repo_root,
        require_private_permissions=require_private_permissions,
    )
    r2_map, r2_resolved = _verify_round_lock(
        second,
        expected_round=ROUND2_NAME,
        mapping_path=round2_mapping_path,
        sheet_path=round2_sheet_path,
        capture=None,
        repo_root=repo_root,
        require_private_permissions=require_private_permissions,
    )
    if first.batch_digest != second.batch_digest:
        raise RoundLockError("Round 1 and Round 2 batch digests differ.")
    if first.mapping_digest == second.mapping_digest:
        raise RoundLockError("Rounds must use distinct secret mappings.")
    if first.sheet_digest == second.sheet_digest:
        raise RoundLockError("Rounds must use distinct blind sheets.")
    if r2_map.get("parent_round1_lock_digest") != first.lock_digest:
        raise RoundLockError(
            "Round 2 mapping is not bound to the supplied Round 1 lock."
        )
    if not _collect_blind_ids(r1_map).isdisjoint(_collect_blind_ids(r2_map)):
        raise RoundLockError("Round 1 and Round 2 blind IDs overlap.")

    orig_records: list[OriginalCitationAdjudication] = []
    for _, entry in sorted(
        r1_resolved.items(), key=lambda pair: (pair[0][0], pair[0][1] or "")
    ):
        spec = entry["spec"]
        item = spec["item"]
        mat = spec["material"]
        seats: SeatAssignment = entry["seats"]
        acc, rel = entry["final"]
        orig_records.append(
            OriginalCitationAdjudication(
                question_id=str(item["question_id"]),
                condition=str(item["condition"]),
                replicate_id=str(item["replicate_id"]),
                verification_id=item.get("verification_id"),
                claim_id=str(item["claim_id"]),
                occurrence_id=str(item["occurrence_id"]),
                has_original_citation=bool(mat["has_original_citation"]),
                citation_ref=mat.get("citation_ref"),
                doc_id=mat.get("doc_id"),
                version=mat.get("version"),
                version_source=mat.get("version_source"),
                context_status=str(mat["context_status"]),
                accessibility=acc,
                citation_relation=rel,
                disagreed=bool(entry["disagreed"]),
                resolved_by=str(entry["resolved_by"]),
                seat_a=seats.seat_a,
                seat_b=seats.seat_b,
                seat_tie=seats.seat_tie,
                reason=str(entry["reason"]),
            )
        )

    fact_records: list[FactAdjudication] = []
    for _, entry in sorted(r2_resolved.items(), key=lambda pair: pair[0][0]):
        spec = entry["spec"]
        item = spec["item"]
        seats = entry["seats"]
        factual, interp = entry["final"]
        fact_records.append(
            FactAdjudication(
                question_id=str(item["question_id"]),
                condition=str(item["condition"]),
                replicate_id=str(item["replicate_id"]),
                verification_id=item.get("verification_id"),
                claim_id=str(item["claim_id"]),
                factual_correctness=factual,
                interpretation_valid=interp,
                context_status=str(spec["context_status"]),
                disagreed=bool(entry["disagreed"]),
                resolved_by=str(entry["resolved_by"]),
                seat_a=seats.seat_a,
                seat_b=seats.seat_b,
                seat_tie=seats.seat_tie,
                original_material_count=int(item["original_material_count"]),
                same_round_other_material_count=int(
                    item["same_round_other_material_count"]
                ),
                supplement_material_count=int(
                    item["supplement_material_count"]
                ),
                reason=str(entry["reason"]),
            )
        )

    denominators = {
        "round1_units": len(orig_records),
        "round1_citations_with_source": sum(
            1 for r in orig_records if r.has_original_citation
        ),
        "round1_neutral_placeholders": sum(
            1 for r in orig_records if not r.has_original_citation
        ),
        "round1_disagreements": sum(1 for r in orig_records if r.disagreed),
        "round1_insufficient_context": sum(
            1
            for r in orig_records
            if r.context_status == CONTEXT_INSUFFICIENT
        ),
        "round2_claims": len(fact_records),
        "round2_disagreements": sum(1 for r in fact_records if r.disagreed),
        "round2_unjudgeable_factual": sum(
            1 for r in fact_records if r.factual_correctness == "unjudgeable"
        ),
        "round2_unjudgeable_interpretation": sum(
            1 for r in fact_records if r.interpretation_valid == "unjudgeable"
        ),
    }
    return Adjudications(
        batch_digest=first.batch_digest,
        round1_lock_digest=first.lock_digest,
        round2_lock_digest=second.lock_digest,
        original_citations=tuple(orig_records),
        fact_adjudications=tuple(fact_records),
        denominators=denominators,
        is_virtual_record=True,
    )


def load_context_reader_from_json(path: Path) -> ContextReader:
    """Load an independent authorized full-context reader from strict JSON."""
    parsed = c3.parse_strict_json(
        _read_strict_regular_bytes(path), field_path="context_store"
    )
    if not isinstance(parsed, list):
        raise BlindPolicyError("context_store JSON must be a list of objects.")
    by_key: dict[DocVersionRef, AuthorizedContext] = {}
    for entry in parsed:
        if not isinstance(entry, Mapping):
            raise BlindPolicyError("context_store entries must be objects.")
        ref = DocVersionRef(
            doc_id=_req_non_blank(entry.get("doc_id"), "doc_id"),
            version=_req_opt_str(entry.get("version"), "version"),
            version_source=_req_opt_str(
                entry.get("version_source"), "version_source"
            ),
        )
        authorized_val = entry.get("authorized")
        complete_val = entry.get("is_complete_context")
        if not isinstance(authorized_val, bool):
            raise BlindPolicyError(
                "context_store 'authorized' field must be a boolean."
            )
        if not isinstance(complete_val, bool):
            raise BlindPolicyError(
                "context_store 'is_complete_context' field must be a boolean."
            )
        content_val = entry.get("content")
        if not isinstance(content_val, str):
            raise BlindPolicyError(
                "context_store 'content' field must be a string."
            )
        ctx = AuthorizedContext(
            doc_id=ref.doc_id,
            version=ref.version,
            version_source=ref.version_source,
            content=content_val,
            acquisition_scope=_req_non_blank(
                entry.get("acquisition_scope"), "acquisition_scope"
            ),
            authorized=authorized_val,
            is_complete_context=complete_val,
        )
        if ref in by_key:
            raise BlindPolicyError(
                f"Duplicate doc version in context_store: {ref!r}"
            )
        by_key[ref] = ctx

    def _reader(
        doc_id: str, version: str | None, version_source: str | None
    ) -> AuthorizedContext | None:
        return by_key.get(
            DocVersionRef(
                doc_id=doc_id, version=version, version_source=version_source
            )
        )

    return _reader


def load_reviewer_config_from_json(
    path: Path,
) -> dict[str, Any]:
    """Parse seat assignments, default seats, and reviewer profiles JSON."""
    parsed = c3.parse_strict_json(
        _read_strict_regular_bytes(path), field_path="reviewer_config"
    )
    checked = _check_closed_keys(
        parsed,
        frozenset(),
        _REVIEWER_CFG_KEYS,
        "reviewer_config",
        exc_cls=BlindPolicyError,
    )

    def _parse_seats(raw: Any) -> SeatAssignment:
        seat_obj = _check_closed_keys(
            raw,
            _SEAT_KEYS,
            frozenset(),
            "seat_config",
            exc_cls=BlindPolicyError,
        )
        return SeatAssignment(
            seat_a=_req_non_blank(seat_obj["seat_a"], "seat_a"),
            seat_b=_req_non_blank(seat_obj["seat_b"], "seat_b"),
            seat_tie=_req_non_blank(seat_obj["seat_tie"], "seat_tie"),
        )

    def _parse_version_list(raw: Any, field: str) -> frozenset[DocVersionRef]:
        if not isinstance(raw, list):
            raise BlindPolicyError(f"{field} must be a list.")
        return frozenset(DocVersionRef.from_dict(r) for r in raw)

    def _parse_profiles(raw: Any) -> list[ReviewerProfile]:
        if not isinstance(raw, list):
            raise BlindPolicyError("reviewer profiles must be a list.")
        profiles: list[ReviewerProfile] = []
        for item in raw:
            prof_obj = _check_closed_keys(
                item,
                _PROFILE_REQ_KEYS,
                _PROFILE_OPT_KEYS,
                "reviewer_profile",
                exc_cls=BlindPolicyError,
            )
            seen = (
                _parse_version_list(
                    prof_obj["seen_doc_versions"], "seen_doc_versions"
                )
                if "seen_doc_versions" in prof_obj
                else frozenset()
            )
            visible = (
                _parse_version_list(
                    prof_obj["visible_doc_versions"], "visible_doc_versions"
                )
                if "visible_doc_versions" in prof_obj
                else frozenset()
            )
            profiles.append(
                ReviewerProfile(
                    reviewer_id=_req_non_blank(
                        prof_obj["reviewer_id"], "reviewer_id"
                    ),
                    seen_doc_versions=seen,
                    visible_doc_versions=visible,
                )
            )
        return profiles

    assignments: dict[str, SeatAssignment] | None = None
    if "assignments" in checked and checked["assignments"] is not None:
        raw_asg = checked["assignments"]
        if not isinstance(raw_asg, Mapping):
            raise BlindPolicyError("assignments must be an object.")
        assignments = {}
        for key, val in raw_asg.items():
            clean_key = _req_non_blank(key, "assignments key")
            assignments[clean_key] = _parse_seats(val)
    default_seats = (
        None
        if checked.get("default_seats") is None
        else _parse_seats(checked["default_seats"])
    )
    reviewer_pool = (
        None
        if checked.get("reviewer_pool") is None
        else _parse_profiles(checked["reviewer_pool"])
    )
    reviewer_profiles = (
        None
        if checked.get("reviewer_profiles") is None
        else _parse_profiles(checked["reviewer_profiles"])
    )
    disallowed = (
        _parse_version_list(
            checked["disallowed_versions"], "disallowed_versions"
        )
        if "disallowed_versions" in checked
        else frozenset()
    )
    return {
        "assignments": assignments,
        "default_seats": default_seats,
        "reviewer_pool": reviewer_pool,
        "reviewer_profiles": reviewer_profiles,
        "disallowed_versions": disallowed,
    }


if __name__ == "__main__":
    raise SystemExit(0)
