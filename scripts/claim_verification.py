#!/usr/bin/env python3
"""Blind claim verification, evidence schema validation, and adjudication."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
from typing import Any

if __package__ in {None, ""}:
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts.audit_common import (
    CANONICAL_STATUSES,
    NON_SCORABLE_STATUSES,
    STATUS_UNADJUDICATED,
    STATUS_UNMATCHED,
    STATUS_UNVERIFIED,
    STATUS_VERIFIED,
    canonical_json_bytes,
    ensure_isolated_output_dir,
    sha256_bytes,
    validate_external_secret_path,
    write_exclusive_private_file,
    write_provenance,
    write_tsv,
)
from scripts.c3_blind import (
    Adjudications,
    BlindPackage,
    ContextReader,
    DocVersionRef,
    ReviewerProfile,
    RoundLock,
    SeatAssignment,
    build_original_sheet,
    load_context_reader_from_json,
    load_reviewer_config_from_json,
    open_fact_round,
    read_round_lock,
    unblind_locked,
)
from scripts.c3_capture import CaptureResult, read_capture
from scripts.c3_contract import SCHEMA_VERSION as C3_SCHEMA_VERSION
from scripts.c3_contract import parse_strict_json


SCHEMA_VERSION = 1
RULE_VERSION = "claim-verification-v1"
C3_RULE_VERSION = "claim-verification-c3-v2"
VERIFICATION_DIMENSIONS: tuple[str, ...] = (
    "source_traceable",
    "source_supported",
    "factually_correct",
    "explanation_valid",
)
OPTIONAL_EVIDENCE_FIELDS: tuple[str, ...] = ("version", "locator", "relation")
VALID_PROVENANCE_SCOPES: frozenset[str] = frozenset({"stream", "history"})

BLIND_SHEET_ALLOWED_COLUMNS: tuple[str, ...] = (
    "blind_item_id",
    "question_id",
    "species",
    "study_status",
    "claim_text",
    "evidence_locators",
    "evidence_status",
    "annotator_1_source_traceable",
    "annotator_1_source_supported",
    "annotator_1_factually_correct",
    "annotator_1_explanation_valid",
    "annotator_1_evidence_locator",
    "annotator_1_notes",
    "annotator_2_source_traceable",
    "annotator_2_source_supported",
    "annotator_2_factually_correct",
    "annotator_2_explanation_valid",
    "annotator_2_evidence_locator",
    "annotator_2_notes",
)

VERIFIED_CLAIMS_COLUMNS: tuple[str, ...] = (
    "claim_id",
    "question_id",
    "answer_version",
    "run_id",
    "gene",
    "species",
    "study_status",
    "model",
    "opponent",
    "claim_text",
    "source_traceable",
    "source_supported",
    "factually_correct",
    "explanation_valid",
    "verification_status",
    "evidence_status",
    "evidence_locator",
    "evidence_count",
    "legacy_unverified_evidence_count",
    "conflict_flag",
    "conflict_dimensions",
    "adjudicated_by",
    "annotator_1_id",
    "annotator_2_id",
    "cross_run_consistency",
    "cross_run_count",
)

MODEL_GENERATED_LABEL_COLUMNS: tuple[str, ...] = (
    "claim_id",
    "question_id",
    "answer_version",
    "model",
    "model_source_traceable",
    "model_source_supported",
    "model_factually_correct",
    "model_explanation_valid",
    "model_confidence",
    "label_origin",
)

CLAIM_EVIDENCE_COLUMNS: tuple[str, ...] = (
    "claim_id",
    "question_id",
    "answer_version",
    "doc_id",
    "version",
    "locator",
    "relation",
    "provenance_scope",
    "status",
    "missing_evidence_fields",
)


def _clean_required_str(value: Any, *, field: str) -> str:
    if value is None or isinstance(value, bool):
        raise ValueError(f"Field {field!r} must be a non-empty string.")
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        raise ValueError(f"Field {field!r} must be a non-empty string.")
    return text


def _clean_optional_str(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and value != value:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "na"}:
        return None
    return text


def normalize_bool_judgment(value: Any) -> bool | None:
    """Parse a verification judgment into True, False, or None (unadjudicated)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
        raise ValueError(f"Invalid numeric verification judgment: {value!r}")
    text = str(value).strip().lower()
    if text in {"", "na", "nan", "none", "null", "unadjudicated", "unverified"}:
        return None
    if text in {"true", "yes", "1", "pass", "valid"}:
        return True
    if text in {"false", "no", "0", "fail", "invalid"}:
        return False
    raise ValueError(f"Invalid verification judgment value: {value!r}")


@dataclass(frozen=True)
class ClaimEvidence:
    """Schema for claim-to-document evidence with legacy missing-field support."""

    claim_id: str
    question_id: str
    answer_version: str
    doc_id: str
    version: str | None = None
    locator: str | None = None
    relation: str | None = None
    provenance_scope: str = "stream"
    status: str | None = None
    missing_evidence_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "claim_id", _clean_required_str(self.claim_id, field="claim_id"))
        object.__setattr__(self, "question_id", _clean_required_str(self.question_id, field="question_id"))
        object.__setattr__(self, "answer_version", _clean_required_str(self.answer_version, field="answer_version"))
        object.__setattr__(self, "doc_id", _clean_required_str(self.doc_id, field="doc_id"))

        version = _clean_optional_str(self.version)
        locator = _clean_optional_str(self.locator)
        relation = _clean_optional_str(self.relation)
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "locator", locator)
        object.__setattr__(self, "relation", relation)

        scope = _clean_required_str(self.provenance_scope, field="provenance_scope").lower()
        if scope not in VALID_PROVENANCE_SCOPES:
            raise ValueError(
                f"Invalid provenance_scope {scope!r}; expected one of {sorted(VALID_PROVENANCE_SCOPES)}."
            )
        object.__setattr__(self, "provenance_scope", scope)

        missing = tuple(
            field_name
            for field_name, val in (
                ("version", version),
                ("locator", locator),
                ("relation", relation),
            )
            if val is None
        )
        object.__setattr__(self, "missing_evidence_fields", missing)

        if self.status is None or str(self.status).strip() == "":
            resolved_status = STATUS_UNVERIFIED if missing else STATUS_VERIFIED
        else:
            resolved_status = _clean_required_str(self.status, field="status")
            if resolved_status not in CANONICAL_STATUSES:
                raise ValueError(f"Unsupported claim_evidence status: {resolved_status!r}")
            if missing and resolved_status not in NON_SCORABLE_STATUSES:
                raise ValueError(
                    "claim_evidence missing version/locator/relation cannot be marked scorable; "
                    f"must be unverified or another non-scorable status, got {resolved_status!r}."
                )
        object.__setattr__(self, "status", resolved_status)

    def retention_key(self) -> tuple[str, ...]:
        """Return identity key that preserves distinct locators and provenance scopes."""
        return (
            self.claim_id,
            self.question_id,
            self.answer_version,
            self.doc_id,
            self.version or "",
            self.locator or "",
            self.relation or "",
            self.provenance_scope,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "question_id": self.question_id,
            "answer_version": self.answer_version,
            "doc_id": self.doc_id,
            "version": self.version or "",
            "locator": self.locator or "",
            "relation": self.relation or "",
            "provenance_scope": self.provenance_scope,
            "status": self.status,
            "missing_evidence_fields": ",".join(self.missing_evidence_fields),
        }


def parse_claim_evidence(payload: Mapping[str, Any] | ClaimEvidence) -> ClaimEvidence:
    """Parse raw or legacy claim_evidence mapping, flagging missing optional fields as unverified."""
    if isinstance(payload, ClaimEvidence):
        return payload
    version = _clean_optional_str(payload.get("version"))
    locator = _clean_optional_str(payload.get("locator"))
    relation = _clean_optional_str(payload.get("relation"))
    raw_status = _clean_optional_str(payload.get("status"))
    missing = any(val is None for val in (version, locator, relation))
    # Legacy messages lacking optional fields are accepted and explicitly flagged unverified.
    if missing:
        status = STATUS_UNVERIFIED
    else:
        status = raw_status or STATUS_VERIFIED
    return ClaimEvidence(
        claim_id=payload.get("claim_id"),  # type: ignore[arg-type]
        question_id=payload.get("question_id"),  # type: ignore[arg-type]
        answer_version=payload.get("answer_version"),  # type: ignore[arg-type]
        doc_id=payload.get("doc_id"),  # type: ignore[arg-type]
        version=version,
        locator=locator,
        relation=relation,
        provenance_scope=str(payload.get("provenance_scope") or "stream"),
        status=status,
    )


def collect_claim_evidence(
    records: Iterable[ClaimEvidence | Mapping[str, Any]],
) -> list[ClaimEvidence]:
    """Collect claim_evidence without deduplicating distinct locators or provenance scopes."""
    retained: list[ClaimEvidence] = []
    seen_exact: set[tuple[str, ...]] = set()
    for item in records:
        record = parse_claim_evidence(item)
        key = record.retention_key()
        if key not in seen_exact:
            seen_exact.add(key)
            retained.append(record)
    return retained


@dataclass(frozen=True)
class AnnotatorJudgment:
    """Independent human annotator judgment across four verification dimensions."""

    annotator_id: str
    source_traceable: bool | None = None
    source_supported: bool | None = None
    factually_correct: bool | None = None
    explanation_valid: bool | None = None
    evidence_locator: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "annotator_id", _clean_required_str(self.annotator_id, field="annotator_id"))
        for dim in VERIFICATION_DIMENSIONS:
            object.__setattr__(self, dim, normalize_bool_judgment(getattr(self, dim)))
        object.__setattr__(self, "evidence_locator", _clean_optional_str(self.evidence_locator))
        object.__setattr__(self, "notes", "" if self.notes is None else str(self.notes).strip())


@dataclass(frozen=True)
class AdjudicationRecord:
    """Independent conflict resolution record across the four verification dimensions."""

    adjudicator_id: str
    source_traceable: bool | None = None
    source_supported: bool | None = None
    factually_correct: bool | None = None
    explanation_valid: bool | None = None
    evidence_locator: str | None = None
    rationale: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "adjudicator_id", _clean_required_str(self.adjudicator_id, field="adjudicator_id"))
        for dim in VERIFICATION_DIMENSIONS:
            object.__setattr__(self, dim, normalize_bool_judgment(getattr(self, dim)))
        object.__setattr__(self, "evidence_locator", _clean_optional_str(self.evidence_locator))
        object.__setattr__(self, "rationale", "" if self.rationale is None else str(self.rationale).strip())


@dataclass(frozen=True)
class ModelGeneratedLabel:
    """Physically separated model-generated self-assessment (never used for verification)."""

    claim_id: str
    question_id: str
    answer_version: str
    model: str
    model_source_traceable: bool | None = None
    model_source_supported: bool | None = None
    model_factually_correct: bool | None = None
    model_explanation_valid: bool | None = None
    model_confidence: float | None = None
    label_origin: str = "model_self_report"

    def __post_init__(self) -> None:
        object.__setattr__(self, "claim_id", _clean_required_str(self.claim_id, field="claim_id"))
        object.__setattr__(self, "question_id", _clean_required_str(self.question_id, field="question_id"))
        object.__setattr__(self, "answer_version", _clean_required_str(self.answer_version, field="answer_version"))
        object.__setattr__(self, "model", _clean_required_str(self.model, field="model"))
        for dim in (
            "model_source_traceable",
            "model_source_supported",
            "model_factually_correct",
            "model_explanation_valid",
        ):
            object.__setattr__(self, dim, normalize_bool_judgment(getattr(self, dim)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "question_id": self.question_id,
            "answer_version": self.answer_version,
            "model": self.model,
            "model_source_traceable": self.model_source_traceable,
            "model_source_supported": self.model_source_supported,
            "model_factually_correct": self.model_factually_correct,
            "model_explanation_valid": self.model_explanation_valid,
            "model_confidence": self.model_confidence,
            "label_origin": self.label_origin,
        }


@dataclass(frozen=True)
class ClaimRecord:
    """Claim item with optional gene metadata, evidence links, and independent review."""

    claim_id: str
    question_id: str
    answer_version: str
    claim_text: str
    gene: str | None = None
    species: str | None = None
    study_status: str | None = None
    model: str | None = None
    opponent: str | None = None
    run_id: str | None = None
    evidence: tuple[ClaimEvidence, ...] = ()
    annotator_1: AnnotatorJudgment | None = None
    annotator_2: AnnotatorJudgment | None = None
    adjudication: AdjudicationRecord | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "claim_id", _clean_required_str(self.claim_id, field="claim_id"))
        object.__setattr__(self, "question_id", _clean_required_str(self.question_id, field="question_id"))
        object.__setattr__(self, "answer_version", _clean_required_str(self.answer_version, field="answer_version"))
        object.__setattr__(self, "claim_text", _clean_required_str(self.claim_text, field="claim_text"))
        object.__setattr__(self, "gene", _clean_optional_str(self.gene))
        object.__setattr__(self, "species", _clean_optional_str(self.species))
        object.__setattr__(self, "study_status", _clean_optional_str(self.study_status))
        object.__setattr__(self, "model", _clean_optional_str(self.model))
        object.__setattr__(self, "opponent", _clean_optional_str(self.opponent))
        object.__setattr__(self, "run_id", _clean_optional_str(self.run_id))
        collected = tuple(collect_claim_evidence(self.evidence))
        object.__setattr__(self, "evidence", collected)


def _normalize_claim_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def compute_cross_run_consistency(
    claims: Sequence[ClaimRecord],
) -> dict[tuple[str, str, str], tuple[float, int]]:
    """Compute cross-run lexical agreement per (question_id, model, answer_version).

    Consistency is purely descriptive and must never be used to infer factual truth.
    """
    by_question_model: dict[tuple[str, str], list[str]] = {}
    for claim in claims:
        model_key = claim.model or claim.opponent or ""
        by_question_model.setdefault((claim.question_id, model_key), []).append(
            _normalize_claim_text(claim.claim_text)
        )

    counts_by_group: dict[tuple[str, str], Counter[str]] = {
        key: Counter(texts) for key, texts in by_question_model.items()
    }
    result: dict[tuple[str, str, str], tuple[float, int]] = {}
    for claim in claims:
        model_key = claim.model or claim.opponent or ""
        group_counts = counts_by_group[(claim.question_id, model_key)]
        total = sum(group_counts.values())
        norm_text = _normalize_claim_text(claim.claim_text)
        rate = group_counts[norm_text] / total if total > 0 else 0.0
        result[(claim.claim_id, claim.question_id, claim.answer_version)] = (rate, total)
    return result


def load_gene_category_lookup(
    gene_categories: Path | Any,
) -> dict[str, tuple[str, str]]:
    """Load gene-to-(species, study_status) lookup via freeze_fig2_gene_metrics."""
    import pandas as pd

    if isinstance(gene_categories, (Path, str)):
        from scripts.freeze_fig2_gene_metrics import load_gene_categories

        frame = load_gene_categories(Path(gene_categories))
    elif isinstance(gene_categories, pd.DataFrame):
        frame = gene_categories
    else:
        raise TypeError("gene_categories must be a Path, str, or pandas DataFrame.")

    required = {"Species", "Gene", "StudyStatus"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Gene categories table is missing columns: {missing}")

    lookup: dict[str, tuple[str, str]] = {}
    for row in frame.itertuples(index=False):
        gene = str(row.Gene).strip()
        species = str(row.Species).strip()
        status = str(row.StudyStatus).strip()
        if status not in {"well_studied", "uncharacterized"}:
            raise ValueError(f"Unsupported study status {status!r} for gene {gene!r}")
        lookup[gene] = (species, status)
    return lookup


def stratify_claims_by_gene(
    claims: Sequence[ClaimRecord],
    gene_categories: Path | Any | None = None,
) -> list[ClaimRecord]:
    """Attach Species and StudyStatus (well_studied / uncharacterized) from gene categories."""
    if gene_categories is None:
        return list(claims)
    lookup = load_gene_category_lookup(gene_categories)
    stratified: list[ClaimRecord] = []
    for claim in claims:
        key = claim.gene if claim.gene is not None else claim.question_id
        if key in lookup:
            species, study_status = lookup[key]
        elif claim.gene is not None:
            species = claim.species or STATUS_UNMATCHED
            study_status = STATUS_UNMATCHED
        else:
            species = claim.species
            study_status = claim.study_status
        stratified.append(
            ClaimRecord(
                claim_id=claim.claim_id,
                question_id=claim.question_id,
                answer_version=claim.answer_version,
                claim_text=claim.claim_text,
                gene=claim.gene if claim.gene is not None else (key if key in lookup else None),
                species=species,
                study_status=study_status,
                model=claim.model,
                opponent=claim.opponent,
                run_id=claim.run_id,
                evidence=claim.evidence,
                annotator_1=claim.annotator_1,
                annotator_2=claim.annotator_2,
                adjudication=claim.adjudication,
            )
        )
    return stratified


def resolve_claim_verification(
    claim: ClaimRecord,
    *,
    cross_run_consistency: float | None = None,
    cross_run_count: int | None = None,
) -> dict[str, Any]:
    """Resolve dual-annotator and adjudicator judgments without using model labels."""
    evidence_list = list(claim.evidence)
    evidence_count = len(evidence_list)
    legacy_unverified_count = sum(1 for item in evidence_list if item.status == STATUS_UNVERIFIED)
    verified_evidence_count = sum(1 for item in evidence_list if item.status == STATUS_VERIFIED)
    verified_locators = [item.locator for item in evidence_list if item.locator]

    if evidence_count == 0:
        evidence_status = STATUS_UNVERIFIED
    elif verified_evidence_count > 0:
        evidence_status = STATUS_VERIFIED
    else:
        evidence_status = STATUS_UNVERIFIED

    a1 = claim.annotator_1
    a2 = claim.annotator_2
    adj = claim.adjudication

    if a1 is not None and a2 is not None and a1.annotator_id == a2.annotator_id:
        raise ValueError(
            f"Dual independent verification requires distinct annotator IDs, got {a1.annotator_id!r}."
        )
    if adj is not None:
        annotator_ids = {j.annotator_id for j in (a1, a2) if j is not None}
        if adj.adjudicator_id in annotator_ids:
            raise ValueError(
                f"Adjudicator {adj.adjudicator_id!r} must be independent from annotators."
            )

    conflicts: list[str] = []
    if a1 is not None and a2 is not None:
        for dim in VERIFICATION_DIMENSIONS:
            v1 = getattr(a1, dim)
            v2 = getattr(a2, dim)
            if v1 != v2:
                conflicts.append(dim)
    conflict_flag = bool(conflicts)

    resolved_dims: dict[str, bool | None] = {dim: None for dim in VERIFICATION_DIMENSIONS}
    resolved_locator: str | None = None
    adjudicated_by = ""

    if a1 is None or a2 is None:
        verification_status = STATUS_UNADJUDICATED
        if adj is not None:
            resolved_locator = adj.evidence_locator
        elif a1 is not None:
            resolved_locator = a1.evidence_locator
        elif a2 is not None:
            resolved_locator = a2.evidence_locator
    elif conflict_flag:
        if adj is None:
            verification_status = STATUS_UNADJUDICATED
            for dim in VERIFICATION_DIMENSIONS:
                v1 = getattr(a1, dim)
                if v1 == getattr(a2, dim):
                    resolved_dims[dim] = v1
            resolved_locator = a1.evidence_locator or a2.evidence_locator
        else:
            adjudicated_by = adj.adjudicator_id
            for dim in VERIFICATION_DIMENSIONS:
                resolved_dims[dim] = getattr(adj, dim)
            resolved_locator = adj.evidence_locator or a1.evidence_locator or a2.evidence_locator
            if any(resolved_dims[dim] is None for dim in VERIFICATION_DIMENSIONS):
                verification_status = STATUS_UNADJUDICATED
            elif (
                (resolved_dims["source_traceable"] is True or resolved_dims["source_supported"] is True)
                and not (resolved_locator or verified_locators)
            ):
                verification_status = STATUS_UNVERIFIED
            elif evidence_count > 0 and verified_evidence_count == 0 and not resolved_locator:
                verification_status = STATUS_UNVERIFIED
            else:
                verification_status = STATUS_VERIFIED
    else:
        for dim in VERIFICATION_DIMENSIONS:
            resolved_dims[dim] = getattr(a1, dim)
        if a1.evidence_locator and a2.evidence_locator and a1.evidence_locator != a2.evidence_locator:
            resolved_locator = f"{a1.evidence_locator}; {a2.evidence_locator}"
        else:
            resolved_locator = a1.evidence_locator or a2.evidence_locator
        if any(resolved_dims[dim] is None for dim in VERIFICATION_DIMENSIONS):
            verification_status = STATUS_UNADJUDICATED
        elif (
            (resolved_dims["source_traceable"] is True or resolved_dims["source_supported"] is True)
            and not (resolved_locator or verified_locators)
        ):
            verification_status = STATUS_UNVERIFIED
        elif evidence_count > 0 and verified_evidence_count == 0 and not resolved_locator:
            verification_status = STATUS_UNVERIFIED
        else:
            verification_status = STATUS_VERIFIED

    if not resolved_locator and verified_locators:
        resolved_locator = "; ".join(dict.fromkeys(verified_locators))

    return {
        "claim_id": claim.claim_id,
        "question_id": claim.question_id,
        "answer_version": claim.answer_version,
        "run_id": claim.run_id or "",
        "gene": claim.gene or "",
        "species": claim.species or "",
        "study_status": claim.study_status or "",
        "model": claim.model or "",
        "opponent": claim.opponent or (claim.model or ""),
        "claim_text": claim.claim_text,
        "source_traceable": resolved_dims["source_traceable"],
        "source_supported": resolved_dims["source_supported"],
        "factually_correct": resolved_dims["factually_correct"],
        "explanation_valid": resolved_dims["explanation_valid"],
        "verification_status": verification_status,
        "evidence_status": evidence_status,
        "evidence_locator": resolved_locator or "",
        "evidence_count": evidence_count,
        "legacy_unverified_evidence_count": legacy_unverified_count,
        "conflict_flag": conflict_flag,
        "conflict_dimensions": ",".join(conflicts),
        "adjudicated_by": adjudicated_by,
        "annotator_1_id": a1.annotator_id if a1 is not None else "",
        "annotator_2_id": a2.annotator_id if a2 is not None else "",
        "cross_run_consistency": cross_run_consistency,
        "cross_run_count": cross_run_count,
    }


def verify_claims(
    claims: Sequence[ClaimRecord],
    *,
    gene_categories: Path | Any | None = None,
    model_labels: Sequence[ModelGeneratedLabel] = (),
) -> tuple[Any, Any, Any]:
    """Verify claims independently and physically separate model-generated labels.

    Returns (verified_claims_df, claim_evidence_df, model_generated_labels_df).
    """
    import pandas as pd

    stratified = stratify_claims_by_gene(claims, gene_categories=gene_categories)
    consistency_map = compute_cross_run_consistency(stratified)

    verified_rows: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    for claim in stratified:
        rate, count = consistency_map[(claim.claim_id, claim.question_id, claim.answer_version)]
        verified_rows.append(
            resolve_claim_verification(
                claim,
                cross_run_consistency=rate,
                cross_run_count=count,
            )
        )
        for ev in claim.evidence:
            evidence_rows.append(ev.to_dict())

    verified_df = pd.DataFrame.from_records(verified_rows, columns=VERIFIED_CLAIMS_COLUMNS)
    evidence_df = pd.DataFrame.from_records(evidence_rows, columns=CLAIM_EVIDENCE_COLUMNS)
    label_rows = [label.to_dict() for label in model_labels]
    model_labels_df = pd.DataFrame.from_records(label_rows, columns=MODEL_GENERATED_LABEL_COLUMNS)
    return verified_df, evidence_df, model_labels_df


def build_blind_annotation_tables(
    claims: Sequence[ClaimRecord],
    *,
    seed: int = 20260714,
) -> tuple[Any, list[dict[str, Any]]]:
    """Create a blinded annotation DataFrame and an out-of-repo crosswalk payload.

    Strips model names, rankings, historical scores, answer versions, and claim IDs
    from the blinded annotation sheet via strict column whitelisting.
    """
    import pandas as pd

    indices = list(range(len(claims)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    blind_rows: list[dict[str, Any]] = []
    crosswalk_rows: list[dict[str, Any]] = []
    for blind_pos, orig_idx in enumerate(indices, start=1):
        claim = claims[orig_idx]
        blind_item_id = f"BLIND-{blind_pos:05d}"
        locators = "; ".join(
            dict.fromkeys(ev.locator for ev in claim.evidence if ev.locator)
        )
        if not claim.evidence:
            ev_status = STATUS_UNVERIFIED
        elif any(ev.status == STATUS_VERIFIED for ev in claim.evidence):
            ev_status = STATUS_VERIFIED
        else:
            ev_status = STATUS_UNVERIFIED

        blind_rows.append(
            {
                "blind_item_id": blind_item_id,
                "question_id": claim.question_id,
                "species": claim.species or "",
                "study_status": claim.study_status or "",
                "claim_text": claim.claim_text,
                "evidence_locators": locators,
                "evidence_status": ev_status,
                "annotator_1_source_traceable": "",
                "annotator_1_source_supported": "",
                "annotator_1_factually_correct": "",
                "annotator_1_explanation_valid": "",
                "annotator_1_evidence_locator": "",
                "annotator_1_notes": "",
                "annotator_2_source_traceable": "",
                "annotator_2_source_supported": "",
                "annotator_2_factually_correct": "",
                "annotator_2_explanation_valid": "",
                "annotator_2_evidence_locator": "",
                "annotator_2_notes": "",
            }
        )
        crosswalk_rows.append(
            {
                "blind_item_id": blind_item_id,
                "claim_id": claim.claim_id,
                "question_id": claim.question_id,
                "answer_version": claim.answer_version,
                "run_id": claim.run_id or "",
                "gene": claim.gene or "",
                "species": claim.species or "",
                "study_status": claim.study_status or "",
                "model": claim.model or "",
                "opponent": claim.opponent or (claim.model or ""),
                "original_row_index": orig_idx,
            }
        )

    blind_df = pd.DataFrame.from_records(blind_rows, columns=BLIND_SHEET_ALLOWED_COLUMNS)
    if tuple(blind_df.columns) != BLIND_SHEET_ALLOWED_COLUMNS:
        raise AssertionError("Blind annotation sheet violated whitelisted schema.")
    return blind_df, crosswalk_rows


def export_blind_annotation_package(
    claims: Sequence[ClaimRecord],
    *,
    output_dir: Path,
    crosswalk_path: Path,
    gene_categories: Path | Any | None = None,
    seed: int = 20260714,
    input_paths: Sequence[Path] = (),
    source_digests: Mapping[str, Path | str] | None = None,
    require_private_parent: bool = True,
) -> dict[str, Any]:
    """Write blinded annotation sheet in output_dir and crosswalk outside the repo."""
    isolated_dir = ensure_isolated_output_dir(
        output_dir,
        topic="claim-verification",
        input_paths=input_paths,
    )
    stratified = stratify_claims_by_gene(claims, gene_categories=gene_categories)
    blind_df, crosswalk_rows = build_blind_annotation_tables(stratified, seed=seed)

    crosswalk_payload = {
        "schema_version": SCHEMA_VERSION,
        "rule_version": RULE_VERSION,
        "seed": seed,
        "items": crosswalk_rows,
    }
    crosswalk_bytes = canonical_json_bytes(crosswalk_payload)
    written_crosswalk = write_exclusive_private_file(
        crosswalk_path,
        crosswalk_bytes,
        require_private_parent=require_private_parent,
    )

    blind_path = isolated_dir / "blind_annotation_sheet.tsv"
    blind_sha = write_tsv(blind_df, blind_path)
    crosswalk_sha = sha256_bytes(crosswalk_bytes)

    prov_path = isolated_dir / "blind_package_provenance.json"
    default_source_sha = {
        "claims_payload": sha256_bytes(
            canonical_json_bytes(
                [
                    {
                        "claim_id": c.claim_id,
                        "question_id": c.question_id,
                        "answer_version": c.answer_version,
                    }
                    for c in stratified
                ]
            )
        )
    }
    write_provenance(
        prov_path,
        schema_version=SCHEMA_VERSION,
        rule_version=RULE_VERSION,
        mode="blind_export",
        source_sha256=source_digests or default_source_sha,
        outputs={
            "blind_annotation_sheet.tsv": blind_sha,
            "blind_crosswalk": crosswalk_sha,
        },
        denominators={"total_claims": len(stratified)},
        extra={"seed": seed},
    )
    return {
        "output_dir": isolated_dir,
        "blind_sheet_path": blind_path,
        "crosswalk_path": written_crosswalk,
        "provenance_path": prov_path,
        "crosswalk_sha256": crosswalk_sha,
    }


def unblind_annotations(
    blind_df: Any,
    *,
    crosswalk_path: Path,
    require_private_permissions: bool = True,
) -> Any:
    """Join completed blind annotations back to claim identities via external crosswalk."""
    import pandas as pd

    validated_path = validate_external_secret_path(
        crosswalk_path,
        must_exist=True,
        require_private_permissions=require_private_permissions,
    )
    payload = json.loads(validated_path.read_text(encoding="utf-8"))
    crosswalk_df = pd.DataFrame.from_records(payload["items"])
    if "blind_item_id" not in blind_df.columns:
        raise ValueError("Blind sheet is missing 'blind_item_id'.")
    if blind_df["blind_item_id"].duplicated().any():
        raise ValueError("Blind sheet contains duplicate 'blind_item_id' values.")
    if crosswalk_df["blind_item_id"].duplicated().any():
        raise ValueError("Crosswalk contains duplicate 'blind_item_id' values.")
    annotation_cols = [
        col
        for col in blind_df.columns
        if col not in {"question_id", "species", "study_status", "claim_text", "evidence_locators", "evidence_status"}
    ]
    merged = crosswalk_df.merge(
        blind_df[annotation_cols],
        on="blind_item_id",
        how="outer",
        validate="one_to_one",
    )
    return merged


def _load_claims_json(path: Path) -> tuple[list[ClaimRecord], list[ModelGeneratedLabel]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_claims = payload.get("claims", payload) if isinstance(payload, dict) else payload
    raw_model_labels = payload.get("model_labels", []) if isinstance(payload, dict) else []

    claims: list[ClaimRecord] = []
    for entry in raw_claims:
        evidences = tuple(parse_claim_evidence(ev) for ev in entry.get("evidence", ()))
        a1 = AnnotatorJudgment(**entry["annotator_1"]) if entry.get("annotator_1") else None
        a2 = AnnotatorJudgment(**entry["annotator_2"]) if entry.get("annotator_2") else None
        adj = AdjudicationRecord(**entry["adjudication"]) if entry.get("adjudication") else None
        claims.append(
            ClaimRecord(
                claim_id=entry["claim_id"],
                question_id=entry["question_id"],
                answer_version=entry["answer_version"],
                claim_text=entry["claim_text"],
                gene=entry.get("gene"),
                species=entry.get("species"),
                study_status=entry.get("study_status"),
                model=entry.get("model"),
                opponent=entry.get("opponent"),
                run_id=entry.get("run_id"),
                evidence=evidences,
                annotator_1=a1,
                annotator_2=a2,
                adjudication=adj,
            )
        )

    labels = [ModelGeneratedLabel(**item) for item in raw_model_labels]
    return claims, labels


def run_verification_pipeline(
    *,
    claims_json: Path,
    output_dir: Path,
    gene_categories: Path | None = None,
    crosswalk_path: Path | None = None,
    seed: int = 20260714,
    require_private_parent: bool = True,
) -> dict[str, Path]:
    """Run full claim verification and optional blind sheet export into an isolated dir."""
    input_paths = [claims_json]
    if gene_categories is not None:
        input_paths.append(gene_categories)
    isolated_dir = ensure_isolated_output_dir(
        output_dir,
        topic="claim-verification",
        input_paths=input_paths,
    )

    claims, model_labels = _load_claims_json(claims_json)
    verified_df, evidence_df, model_labels_df = verify_claims(
        claims,
        gene_categories=gene_categories,
        model_labels=model_labels,
    )

    verified_path = isolated_dir / "verified_claims.tsv"
    evidence_path = isolated_dir / "claim_evidence.tsv"
    outputs_sha = {
        "verified_claims.tsv": write_tsv(verified_df, verified_path),
        "claim_evidence.tsv": write_tsv(evidence_df, evidence_path),
    }

    written: dict[str, Path] = {
        "output_dir": isolated_dir,
        "verified_claims": verified_path,
        "claim_evidence": evidence_path,
    }

    if not model_labels_df.empty:
        labels_path = isolated_dir / "model_generated_labels.tsv"
        outputs_sha["model_generated_labels.tsv"] = write_tsv(model_labels_df, labels_path)
        written["model_generated_labels"] = labels_path

    if crosswalk_path is not None:
        stratified = stratify_claims_by_gene(claims, gene_categories=gene_categories)
        blind_df, crosswalk_rows = build_blind_annotation_tables(stratified, seed=seed)
        crosswalk_bytes = canonical_json_bytes(
            {
                "schema_version": SCHEMA_VERSION,
                "rule_version": RULE_VERSION,
                "seed": seed,
                "items": crosswalk_rows,
            }
        )
        written["blind_crosswalk"] = write_exclusive_private_file(
            crosswalk_path,
            crosswalk_bytes,
            require_private_parent=require_private_parent,
        )
        blind_path = isolated_dir / "blind_annotation_sheet.tsv"
        outputs_sha["blind_annotation_sheet.tsv"] = write_tsv(blind_df, blind_path)
        outputs_sha["blind_crosswalk"] = sha256_bytes(crosswalk_bytes)
        written["blind_annotation_sheet"] = blind_path

    source_sha: dict[str, Path | str] = {"claims_json": claims_json}
    if gene_categories is not None:
        source_sha["gene_categories"] = gene_categories

    unadjudicated_n = int(verified_df["verification_status"].eq(STATUS_UNADJUDICATED).sum()) if not verified_df.empty else 0
    unverified_n = int(verified_df["verification_status"].eq(STATUS_UNVERIFIED).sum()) if not verified_df.empty else 0
    verified_n = int(verified_df["verification_status"].eq(STATUS_VERIFIED).sum()) if not verified_df.empty else 0

    prov_path = isolated_dir / "claim_verification_provenance.json"
    write_provenance(
        prov_path,
        schema_version=SCHEMA_VERSION,
        rule_version=RULE_VERSION,
        mode="claim_verification",
        source_sha256=source_sha,
        outputs=outputs_sha,
        denominators={
            "total_claims": int(len(verified_df)),
            "verified_claims": verified_n,
            "evidence_records": int(len(evidence_df)),
            "model_label_records": int(len(model_labels_df)),
        },
        exclusions={
            "unadjudicated": unadjudicated_n,
            "unverified": unverified_n,
        },
    )
    written["provenance"] = prov_path
    return written


def read_c3_capture(
    lines: Iterable[bytes],
    registry: Mapping[str, Any],
) -> CaptureResult:
    """Reconstruct and pair C3 v2 capture records without legacy v1 aliases."""
    return read_capture(lines, registry)


def _load_c3_capture_from_paths(
    capture_input: Path, registry_json: Path
) -> CaptureResult:
    registry = parse_strict_json(
        registry_json.read_bytes(), field_path="registry"
    )
    if not isinstance(registry, Mapping):
        raise ValueError("C3 v2 registry JSON must be an object.")
    if capture_input.suffix.lower() == ".json":
        return read_c3_capture([capture_input.read_bytes()], registry)
    with capture_input.open("rb") as handle:
        return read_c3_capture(handle, registry)


def build_c3_original_sheet(
    capture: CaptureResult,
    *,
    output_dir: Path,
    secret_mapping_path: Path,
    assignments: Mapping[str, SeatAssignment] | None = None,
    default_seats: SeatAssignment | None = None,
    reviewer_pool: Sequence[ReviewerProfile] | None = None,
    reviewer_profiles: Sequence[ReviewerProfile] | None = None,
    context_reader: ContextReader | None = None,
    require_private_parent: bool = True,
) -> BlindPackage:
    """Build isolated C3 v2 Round 1 blind package with external mapping."""
    return build_original_sheet(
        capture,
        output_dir=output_dir,
        secret_mapping_path=secret_mapping_path,
        assignments=assignments,
        default_seats=default_seats,
        reviewer_pool=reviewer_pool,
        reviewer_profiles=reviewer_profiles,
        context_reader=context_reader,
        require_private_parent=require_private_parent,
    )


def open_c3_fact_round(
    lock: RoundLock,
    capture: CaptureResult,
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
    require_private_parent: bool = True,
    require_private_permissions: bool = True,
) -> BlindPackage:
    """Verify Round 1 lock and open isolated C3 v2 Round 2 blind package."""
    return open_fact_round(
        lock,
        capture,
        round1_mapping_path=round1_mapping_path,
        round1_sheet_path=round1_sheet_path,
        output_dir=output_dir,
        secret_mapping_path=secret_mapping_path,
        assignments=assignments,
        default_seats=default_seats,
        reviewer_pool=reviewer_pool,
        reviewer_profiles=reviewer_profiles,
        disallowed_versions=disallowed_versions,
        context_reader=context_reader,
        require_private_parent=require_private_parent,
        require_private_permissions=require_private_permissions,
    )


def unblind_c3_locked(
    first: RoundLock,
    second: RoundLock,
    *,
    round1_mapping_path: Path,
    round2_mapping_path: Path,
    round1_sheet_path: Path | None = None,
    round2_sheet_path: Path | None = None,
    require_private_permissions: bool = True,
) -> Adjudications:
    """Unblind C3 v2 adjudications only after both rounds are sealed."""
    return unblind_locked(
        first,
        second,
        round1_mapping_path=round1_mapping_path,
        round2_mapping_path=round2_mapping_path,
        round1_sheet_path=round1_sheet_path,
        round2_sheet_path=round2_sheet_path,
        require_private_permissions=require_private_permissions,
    )


def run_c3_capture_pipeline(
    *,
    capture_input: Path,
    registry_json: Path,
    output_dir: Path,
) -> dict[str, Path]:
    """Run independent C3 v2 capture reconstruction into an isolated dir."""
    isolated_dir = ensure_isolated_output_dir(
        output_dir,
        topic="claim-verification",
        input_paths=[capture_input, registry_json],
    )
    result = _load_c3_capture_from_paths(capture_input, registry_json)

    payload = result.to_dict()
    encoded = canonical_json_bytes(payload) + b"\n"
    result_path = isolated_dir / "c3_capture_result.json"
    result_path.write_bytes(encoded)
    result_sha = sha256_bytes(encoded)

    denoms = payload["denominators"]
    prov_path = isolated_dir / "c3_capture_provenance.json"
    write_provenance(
        prov_path,
        schema_version=C3_SCHEMA_VERSION,
        rule_version=C3_RULE_VERSION,
        mode="c3_capture",
        source_sha256={
            "capture_input": capture_input,
            "registry_json": registry_json,
        },
        outputs={"c3_capture_result.json": result_sha},
        denominators={
            "primary_samples": denoms["primary_samples"],
            "unverified": denoms["unverified"],
            "supplements": denoms["supplements"],
            "rechecks": denoms["rechecks"],
            "archived": denoms["archived"],
        },
        exclusions={
            "unknown": denoms["unknown"],
            "conflicts": denoms["conflicts"],
            "rejected_supplements": denoms["rejected_supplements"],
            "unmatched": denoms["unmatched"],
        },
    )
    return {
        "output_dir": isolated_dir,
        "capture_result": result_path,
        "provenance": prov_path,
    }


def run_c3_blind_round1_pipeline(
    *,
    capture_input: Path,
    registry_json: Path,
    reviewer_config_json: Path,
    secret_mapping_path: Path,
    output_dir: Path,
    context_store_json: Path | None = None,
    require_private_parent: bool = True,
) -> dict[str, Any]:
    """Run C3 v2 Round 1 blind export into an isolated directory."""
    capture = _load_c3_capture_from_paths(capture_input, registry_json)
    cfg = load_reviewer_config_from_json(reviewer_config_json)
    reader = (
        None
        if context_store_json is None
        else load_context_reader_from_json(context_store_json)
    )
    pkg = build_c3_original_sheet(
        capture,
        output_dir=output_dir,
        secret_mapping_path=secret_mapping_path,
        assignments=cfg["assignments"],
        default_seats=cfg["default_seats"],
        reviewer_pool=cfg["reviewer_pool"],
        reviewer_profiles=cfg["reviewer_profiles"],
        context_reader=reader,
        require_private_parent=require_private_parent,
    )
    sources: dict[str, Path | str] = {
        "capture_input": capture_input,
        "registry_json": registry_json,
        "reviewer_config_json": reviewer_config_json,
    }
    if context_store_json is not None:
        sources["context_store_json"] = context_store_json
    prov_path = output_dir / "c3_round1_provenance.json"
    write_provenance(
        prov_path,
        schema_version=C3_SCHEMA_VERSION,
        rule_version=C3_RULE_VERSION,
        mode="c3_blind_round1",
        source_sha256=sources,
        outputs={
            "round1_sheet_json": pkg.sheet_digest,
            "round1_mapping": pkg.mapping_digest,
        },
        denominators={"items": pkg.item_count, "units": pkg.unit_count},
    )
    return {"package": pkg, "provenance": prov_path}


def run_c3_open_round2_pipeline(
    *,
    capture_input: Path,
    registry_json: Path,
    round1_lock_path: Path,
    round1_mapping_path: Path,
    round1_sheet_path: Path,
    reviewer_config_json: Path,
    secret_mapping_path: Path,
    output_dir: Path,
    context_store_json: Path | None = None,
    require_private_parent: bool = True,
    require_private_permissions: bool = True,
) -> dict[str, Any]:
    """Verify Round 1 lock and export isolated C3 v2 Round 2 blind sheets."""
    capture = _load_c3_capture_from_paths(capture_input, registry_json)
    lock1 = read_round_lock(
        round1_lock_path,
        require_private_permissions=require_private_permissions,
    )
    cfg = load_reviewer_config_from_json(reviewer_config_json)
    reader = (
        None
        if context_store_json is None
        else load_context_reader_from_json(context_store_json)
    )
    pkg = open_c3_fact_round(
        lock1,
        capture,
        round1_mapping_path=round1_mapping_path,
        round1_sheet_path=round1_sheet_path,
        output_dir=output_dir,
        secret_mapping_path=secret_mapping_path,
        assignments=cfg["assignments"],
        default_seats=cfg["default_seats"],
        reviewer_pool=cfg["reviewer_pool"],
        reviewer_profiles=cfg["reviewer_profiles"],
        disallowed_versions=cfg["disallowed_versions"],
        context_reader=reader,
        require_private_parent=require_private_parent,
        require_private_permissions=require_private_permissions,
    )
    sources: dict[str, Path | str] = {
        "capture_input": capture_input,
        "registry_json": registry_json,
        "reviewer_config_json": reviewer_config_json,
        "round1_lock": lock1.lock_digest,
    }
    if context_store_json is not None:
        sources["context_store_json"] = context_store_json
    prov_path = output_dir / "c3_round2_provenance.json"
    write_provenance(
        prov_path,
        schema_version=C3_SCHEMA_VERSION,
        rule_version=C3_RULE_VERSION,
        mode="c3_open_round2",
        source_sha256=sources,
        outputs={
            "round2_sheet_json": pkg.sheet_digest,
            "round2_mapping": pkg.mapping_digest,
        },
        denominators={"items": pkg.item_count, "units": pkg.unit_count},
    )
    return {"package": pkg, "provenance": prov_path}


def run_c3_unblind_pipeline(
    *,
    round1_lock_path: Path,
    round1_mapping_path: Path,
    round1_sheet_path: Path,
    round2_lock_path: Path,
    round2_mapping_path: Path,
    round2_sheet_path: Path,
    output_dir: Path,
    require_private_permissions: bool = True,
) -> dict[str, Path]:
    """Unblind locked C3 v2 rounds into an isolated output directory."""
    if round1_sheet_path is None or round2_sheet_path is None:
        raise ValueError(
            "Both round1_sheet_path and round2_sheet_path are required."
        )
    lock1 = read_round_lock(
        round1_lock_path,
        require_private_permissions=require_private_permissions,
    )
    lock2 = read_round_lock(
        round2_lock_path,
        require_private_permissions=require_private_permissions,
    )
    adj = unblind_c3_locked(
        lock1,
        lock2,
        round1_mapping_path=round1_mapping_path,
        round2_mapping_path=round2_mapping_path,
        round1_sheet_path=round1_sheet_path,
        round2_sheet_path=round2_sheet_path,
        require_private_permissions=require_private_permissions,
    )
    isolated_dir = ensure_isolated_output_dir(
        output_dir,
        topic="claim-verification",
    )
    encoded = canonical_json_bytes(adj.to_dict()) + b"\n"
    adj_path = isolated_dir / "adjudications.json"
    adj_path.write_bytes(encoded)
    adj_sha = sha256_bytes(encoded)
    prov_path = isolated_dir / "c3_unblind_provenance.json"
    write_provenance(
        prov_path,
        schema_version=C3_SCHEMA_VERSION,
        rule_version=C3_RULE_VERSION,
        mode="c3_unblind",
        source_sha256={
            "round1_lock": lock1.lock_digest,
            "round2_lock": lock2.lock_digest,
            "round1_mapping": lock1.mapping_digest,
            "round2_mapping": lock2.mapping_digest,
        },
        outputs={"adjudications.json": adj_sha},
        denominators=adj.denominators,
    )
    return {
        "output_dir": isolated_dir,
        "adjudications": adj_path,
        "provenance": prov_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate claim_evidence records, stratify by gene study status, "
            "generate blinded annotation sheets with out-of-repo crosswalks, and "
            "resolve independent dual-annotator claim verifications."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        default="legacy_v1",
        choices=("legacy_v1", "c3_v2"),
        help="Execution mode: legacy_v1 batch pipeline or independent c3_v2 workflow.",
    )
    parser.add_argument(
        "--c3-action",
        default=None,
        choices=("capture", "blind_round1", "open_round2", "unblind"),
        help="C3 v2 action (requires --mode c3_v2; defaults to capture).",
    )
    parser.add_argument("--claims-json", default=None, type=Path, help="Input JSON file containing legacy v1 claims and optional model_labels.")
    parser.add_argument("--capture-input", default=None, type=Path, help="Input C3 v2 JSONL export or raw authorized JSON bundle file.")
    parser.add_argument("--registry-json", default=None, type=Path, help="Locked C3 v2 capture registry JSON file.")
    parser.add_argument("--reviewer-config-json", default=None, type=Path, help="C3 v2 reviewer seat assignment/profile config JSON.")
    parser.add_argument("--context-store-json", default=None, type=Path, help="Optional authorized full-context JSON store for C3 v2 blinding.")
    parser.add_argument("--secret-mapping-path", default=None, type=Path, help="Out-of-repo private path for new C3 v2 blind mapping JSON.")
    parser.add_argument("--round1-lock-path", default=None, type=Path, help="Out-of-repo private Round 1 lock JSON file.")
    parser.add_argument("--round2-lock-path", default=None, type=Path, help="Out-of-repo private Round 2 lock JSON file.")
    parser.add_argument("--round1-mapping-path", default=None, type=Path, help="Out-of-repo private Round 1 secret mapping JSON file.")
    parser.add_argument("--round2-mapping-path", default=None, type=Path, help="Out-of-repo private Round 2 secret mapping JSON file.")
    parser.add_argument("--round1-sheet-path", default=None, type=Path, help="Round 1 blind sheet.json path for lock verification.")
    parser.add_argument("--round2-sheet-path", default=None, type=Path, help="Round 2 blind sheet.json path for lock verification.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Isolated output directory under local_exports/claim-verification/ or outside repo.")
    parser.add_argument("--gene-categories", default=None, type=Path, help="Optional gene_categories.tsv for well_studied/uncharacterized stratification.")
    parser.add_argument("--crosswalk-path", default=None, type=Path, help="Optional out-of-repo path for exclusive private blind crosswalk.")
    parser.add_argument("--seed", default=20260714, type=int, help="Deterministic seed for legacy v1 blind sheet shuffling.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "c3_v2":
        if (
            args.claims_json is not None
            or args.gene_categories is not None
            or args.crosswalk_path is not None
        ):
            parser.error(
                "legacy v1 flags (--claims-json, --gene-categories, --crosswalk-path) "
                "cannot be combined with --mode c3_v2"
            )
        action = args.c3_action or "capture"
        if action == "capture":
            if args.capture_input is None or args.registry_json is None:
                parser.error(
                    "--mode c3_v2 requires both --capture-input and --registry-json"
                )
            run_c3_capture_pipeline(
                capture_input=args.capture_input,
                registry_json=args.registry_json,
                output_dir=args.output_dir,
            )
            return 0
        if action == "blind_round1":
            if (
                args.capture_input is None
                or args.registry_json is None
                or args.reviewer_config_json is None
                or args.secret_mapping_path is None
            ):
                parser.error(
                    "--c3-action blind_round1 requires --capture-input, "
                    "--registry-json, --reviewer-config-json, and --secret-mapping-path"
                )
            run_c3_blind_round1_pipeline(
                capture_input=args.capture_input,
                registry_json=args.registry_json,
                reviewer_config_json=args.reviewer_config_json,
                secret_mapping_path=args.secret_mapping_path,
                output_dir=args.output_dir,
                context_store_json=args.context_store_json,
            )
            return 0
        if action == "open_round2":
            if (
                args.capture_input is None
                or args.registry_json is None
                or args.round1_lock_path is None
                or args.round1_mapping_path is None
                or args.round1_sheet_path is None
                or args.reviewer_config_json is None
                or args.secret_mapping_path is None
            ):
                parser.error(
                    "--c3-action open_round2 requires --capture-input, --registry-json, "
                    "--round1-lock-path, --round1-mapping-path, --round1-sheet-path, "
                    "--reviewer-config-json, and --secret-mapping-path"
                )
            run_c3_open_round2_pipeline(
                capture_input=args.capture_input,
                registry_json=args.registry_json,
                round1_lock_path=args.round1_lock_path,
                round1_mapping_path=args.round1_mapping_path,
                round1_sheet_path=args.round1_sheet_path,
                reviewer_config_json=args.reviewer_config_json,
                secret_mapping_path=args.secret_mapping_path,
                output_dir=args.output_dir,
                context_store_json=args.context_store_json,
            )
            return 0
        if (
            args.round1_lock_path is None
            or args.round1_mapping_path is None
            or args.round1_sheet_path is None
            or args.round2_lock_path is None
            or args.round2_mapping_path is None
            or args.round2_sheet_path is None
        ):
            parser.error(
                "--c3-action unblind requires --round1-lock-path, "
                "--round1-mapping-path, --round1-sheet-path, "
                "--round2-lock-path, --round2-mapping-path, and "
                "--round2-sheet-path"
            )
        run_c3_unblind_pipeline(
            round1_lock_path=args.round1_lock_path,
            round1_mapping_path=args.round1_mapping_path,
            round2_lock_path=args.round2_lock_path,
            round2_mapping_path=args.round2_mapping_path,
            round1_sheet_path=args.round1_sheet_path,
            round2_sheet_path=args.round2_sheet_path,
            output_dir=args.output_dir,
        )
        return 0

    c3_only_flags = (
        args.capture_input,
        args.registry_json,
        args.c3_action,
        args.reviewer_config_json,
        args.context_store_json,
        args.secret_mapping_path,
        args.round1_lock_path,
        args.round2_lock_path,
        args.round1_mapping_path,
        args.round2_mapping_path,
        args.round1_sheet_path,
        args.round2_sheet_path,
    )
    if any(flag is not None for flag in c3_only_flags):
        parser.error("C3 v2 flags require --mode c3_v2")
    if args.claims_json is None:
        parser.error("--claims-json is required in legacy_v1 mode")
    run_verification_pipeline(
        claims_json=args.claims_json,
        output_dir=args.output_dir,
        gene_categories=args.gene_categories,
        crosswalk_path=args.crosswalk_path,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
