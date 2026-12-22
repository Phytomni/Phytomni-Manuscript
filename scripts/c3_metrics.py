"""Independent C3 v2 claim-evidence metric recomputation and reporting.

Recomputes every numerator, denominator, coverage scope, gap, paired supplement
delta, and independent human adjudication column directly from validated
CaptureResult and Adjudications objects without importing Phytomni-Bot runtime
code, trusting pre-computed percentages, or emitting legacy v1 aliases.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from pathlib import Path
import stat
import sys
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import c3_blind
from scripts import c3_capture
from scripts import c3_contract as c3

SCHEMA_VERSION = 2
RULE_VERSION = "c3-claim-metrics-v2"

_ADJ_TOP_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "batch_digest",
        "round1_lock_digest",
        "round2_lock_digest",
        "is_virtual_record",
        "original_citations",
        "fact_adjudications",
        "denominators",
    }
)
_ORIG_ADJ_KEYS: frozenset[str] = frozenset(
    {
        "question_id",
        "condition",
        "replicate_id",
        "verification_id",
        "claim_id",
        "occurrence_id",
        "has_original_citation",
        "citation_ref",
        "doc_id",
        "version",
        "version_source",
        "context_status",
        "accessibility",
        "citation_relation",
        "disagreed",
        "resolved_by",
        "seat_a",
        "seat_b",
        "seat_tie",
        "reason",
    }
)
_FACT_ADJ_KEYS: frozenset[str] = frozenset(
    {
        "question_id",
        "condition",
        "replicate_id",
        "verification_id",
        "claim_id",
        "factual_correctness",
        "interpretation_valid",
        "context_status",
        "disagreed",
        "resolved_by",
        "seat_a",
        "seat_b",
        "seat_tie",
        "original_material_count",
        "same_round_other_material_count",
        "supplement_material_count",
        "reason",
    }
)

_ADJ_DENOM_KEYS: frozenset[str] = frozenset(
    {
        "round1_units",
        "round1_citations_with_source",
        "round1_neutral_placeholders",
        "round1_disagreements",
        "round1_insufficient_context",
        "round2_claims",
        "round2_disagreements",
        "round2_unjudgeable_factual",
        "round2_unjudgeable_interpretation",
    }
)
_VALID_CONTEXT_STATUSES: frozenset[str] = frozenset(
    {
        c3_blind.CONTEXT_SUFFICIENT,
        c3_blind.CONTEXT_INSUFFICIENT,
        c3_blind.CONTEXT_PLACEHOLDER,
    }
)
_READ_REGULAR_FLAGS: int = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)


def read_regular_file_bytes(path: Path) -> bytes:
    """Read bytes from a non-symlink regular file without following links."""
    audit_common.reject_symlink_components(path)
    lexical = audit_common.lexical_absolute(path)
    fd = os.open(lexical, _READ_REGULAR_FLAGS)
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError(f"Expected a regular file: {lexical}")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            return handle.read()
    finally:
        os.close(fd)


RECORDS_TSV_COLUMNS: tuple[str, ...] = (
    "question_id",
    "condition",
    "replicate_id",
    "verification_id",
    "record_kind",
    "inventory_status",
    "verification_status",
    "in_scope_claim_count",
    "workflow_completed_n",
    "workflow_completion_denom",
    "workflow_completion_rate",
    "workflow_completion_display",
    "original_citation_supported_n",
    "original_citation_denom",
    "original_citation_rate",
    "original_citation_display",
    "content_supported_n",
    "traceable_supported_n",
    "uncontested_supported_n",
    "conflict_n",
    "unsupported_only_n",
    "undetermined_n",
    "e1_no_checkable_material_n",
    "d32_inaccessible_completed_n",
)


def _is_non_blank_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_pos_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _ratio(
    numerator: int,
    denominator: int,
    *,
    unit: str,
    status: str | None = None,
    withheld_reason: str | None = None,
    gate_incomplete: bool = False,
) -> dict[str, Any]:
    if withheld_reason is not None:
        return {
            "numerator": None,
            "denominator": None,
            "rate": None,
            "display": "NA",
            "unit": unit,
            "status": status or withheld_reason,
            "reason": withheld_reason,
        }
    if gate_incomplete:
        return {
            "numerator": numerator,
            "denominator": denominator,
            "rate": None,
            "display": "NA",
            "unit": unit,
            "status": status or "known_scope_only_incomplete_input",
        }
    if denominator <= 0:
        return {
            "numerator": numerator,
            "denominator": 0,
            "rate": None,
            "display": "NA",
            "unit": unit,
            "status": status or "not_applicable_zero_denominator",
        }
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator,
        "display": f"{numerator}/{denominator}",
        "unit": unit,
        "status": status or "ok",
    }


def _is_row_traceable(row: Mapping[str, Any]) -> bool:
    """Return True iff row carries verified doc, version, and concrete locator."""
    doc_id = row.get("doc_id")
    version = row.get("version")
    version_source = row.get("version_source")
    locator = row.get("locator")
    if not _is_non_blank_str(doc_id):
        return False
    if not _is_non_blank_str(version):
        return False
    if version_source not in ("upstream", "content_hash"):
        return False
    if version_source == "content_hash" and not _is_pos_int(
        row.get("version_byte_length")
    ):
        return False
    if not _is_non_blank_str(locator):
        return False
    return str(locator).strip().lower() != "unlocated"


def _row_scopes(row: Mapping[str, Any]) -> set[str]:
    scopes: set[str] = set()
    for assoc in row.get("associations", ()):
        if isinstance(assoc, Mapping):
            scope = assoc.get("source_scope")
            if isinstance(scope, str):
                scopes.add(scope)
    return scopes


def _occ_signature(occ: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        occ["quote"],
        occ["context"],
        occ["start"],
        occ["end"],
        occ["section_id"],
    )


def _doc_key(obj: Mapping[str, Any]) -> tuple[str | None, str | None, str | None]:
    return (
        obj.get("doc_id"),
        obj.get("version"),
        obj.get("version_source"),
    )


def _evidence_identity_key(
    row: Mapping[str, Any],
) -> tuple[str, str | None, str | None] | None:
    doc_id = row.get("doc_id")
    version = row.get("version")
    locator = row.get("locator")
    if not _is_non_blank_str(doc_id) or not _is_non_blank_str(version):
        return None
    if not _is_non_blank_str(locator):
        return None
    return (str(doc_id), str(version), str(locator))


def _evaluate_original_citations(
    sample: c3_capture.CapturedRecord,
    claim: Mapping[str, Any],
    ev_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    claim_id = str(claim["claim_id"])
    orig_ev_contradicts_by_occ_doc: set[
        tuple[str | None, tuple[str | None, str | None, str | None]]
    ] = set()
    orig_ev_supports_by_occ_doc: set[
        tuple[str | None, tuple[str | None, str | None, str | None]]
    ] = set()
    for row in ev_rows:
        doc_k = _doc_key(row)
        rel = row.get("relation")
        for assoc in row.get("associations", ()):
            if not isinstance(assoc, Mapping):
                continue
            if assoc.get("source_scope") != "original_citation":
                continue
            occ_id = assoc.get("occurrence_id")
            if rel == "contradicts":
                orig_ev_contradicts_by_occ_doc.add((occ_id, doc_k))
            elif rel == "supports":
                orig_ev_supports_by_occ_doc.add((occ_id, doc_k))

    occurrences = claim.get("occurrences", ())
    occ_without_cit = 0
    units: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    dup_collapsed = 0
    for occ in occurrences:
        occ_id = str(occ["occurrence_id"])
        cits = occ.get("original_citations", ())
        if not cits:
            occ_without_cit += 1
            continue
        seen_exact: set[tuple[Any, ...]] = set()
        for cit in cits:
            unit_key = (
                occ_id,
                cit.get("citation_ref"),
                cit.get("doc_id"),
                cit.get("version"),
                cit.get("version_source"),
            )
            exact_key = unit_key + (
                cit.get("accessibility"),
                cit.get("relation"),
                cit.get("inaccessible_reason"),
            )
            if exact_key in seen_exact:
                dup_collapsed += 1
                continue
            seen_exact.add(exact_key)
            units.setdefault(unit_key, []).append(cit)

    supported_units = 0
    contradicts_units = 0
    related_only_units = 0
    inaccessible_units = 0
    unattempted_units = 0
    transient_units = 0
    conflicted_units = 0
    null_rel_accessible_units = 0
    discrepancies: list[dict[str, Any]] = []
    matched_supports_keys: set[
        tuple[str | None, tuple[str | None, str | None, str | None]]
    ] = set()

    for unit_key, entries in units.items():
        occ_id, cit_ref, doc_id, version, version_source = unit_key
        doc_k = (doc_id, version, version_source)
        access_vals = {e.get("accessibility") for e in entries}
        all_rel_vals = {e.get("relation") for e in entries}
        non_null_rel_vals = {r for r in all_rel_vals if r is not None}
        ev_has_contradict = (occ_id, doc_k) in orig_ev_contradicts_by_occ_doc
        ev_has_support = (occ_id, doc_k) in orig_ev_supports_by_occ_doc

        is_unit_conflict = (
            len(all_rel_vals) > 1
            or len(access_vals) > 1
            or ("supports" in non_null_rel_vals and ev_has_contradict)
        )
        if is_unit_conflict:
            conflicted_units += 1
            continue

        acc = next(iter(access_vals))
        if acc == "inaccessible":
            inaccessible_units += 1
            if ev_has_support:
                discrepancies.append(
                    {
                        "verification_id": sample.verification_id,
                        "claim_id": claim_id,
                        "occurrence_id": occ_id,
                        "citation_ref": cit_ref,
                        "reason": "evidence_supports_inaccessible_citation",
                    }
                )
            continue
        if acc == "unattempted":
            unattempted_units += 1
            if ev_has_support:
                discrepancies.append(
                    {
                        "verification_id": sample.verification_id,
                        "claim_id": claim_id,
                        "occurrence_id": occ_id,
                        "citation_ref": cit_ref,
                        "reason": "evidence_supports_unattempted_citation",
                    }
                )
            continue
        if acc == "transient_failure":
            transient_units += 1
            if ev_has_support:
                discrepancies.append(
                    {
                        "verification_id": sample.verification_id,
                        "claim_id": claim_id,
                        "occurrence_id": occ_id,
                        "citation_ref": cit_ref,
                        "reason": "evidence_supports_transient_citation",
                    }
                )
            continue

        if "supports" in non_null_rel_vals:
            supported_units += 1
            matched_supports_keys.add((occ_id, doc_k))
        elif "contradicts" in non_null_rel_vals:
            contradicts_units += 1
            if ev_has_support:
                discrepancies.append(
                    {
                        "verification_id": sample.verification_id,
                        "claim_id": claim_id,
                        "occurrence_id": occ_id,
                        "citation_ref": cit_ref,
                        "reason": "evidence_supports_contradicted_citation",
                    }
                )
        elif "related_only" in non_null_rel_vals:
            related_only_units += 1
            if ev_has_support:
                discrepancies.append(
                    {
                        "verification_id": sample.verification_id,
                        "claim_id": claim_id,
                        "occurrence_id": occ_id,
                        "citation_ref": cit_ref,
                        "reason": "evidence_supports_related_only_citation",
                    }
                )
        else:
            null_rel_accessible_units += 1
            if ev_has_support:
                discrepancies.append(
                    {
                        "verification_id": sample.verification_id,
                        "claim_id": claim_id,
                        "occurrence_id": occ_id,
                        "citation_ref": cit_ref,
                        "reason": "evidence_supports_unjudged_citation",
                    }
                )

    for stray_key in sorted(
        orig_ev_supports_by_occ_doc - matched_supports_keys, key=str
    ):
        discrepancies.append(
            {
                "verification_id": sample.verification_id,
                "claim_id": claim_id,
                "occurrence_id": stray_key[0],
                "citation_ref": None,
                "reason": "original_citation_row_without_matching_support",
            }
        )

    total_units = len(units)
    return {
        "total_units": total_units,
        "supported_units": supported_units,
        "contradicts_units": contradicts_units,
        "related_only_units": related_only_units,
        "inaccessible_units": inaccessible_units,
        "unattempted_units": unattempted_units,
        "transient_failure_units": transient_units,
        "conflicted_units": conflicted_units,
        "null_rel_accessible_units": null_rel_accessible_units,
        "duplicate_resolutions_collapsed": dup_collapsed,
        "occ_without_cit": occ_without_cit,
        "all_occs_uncited": total_units == 0 and occ_without_cit == len(occurrences),
        "any_occ_uncited": occ_without_cit > 0,
        "discrepancies": discrepancies,
    }


def _evaluate_claim(
    sample: c3_capture.CapturedRecord,
    claim: Mapping[str, Any],
    ev_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    in_scope = bool(claim.get("in_target_scope")) and (
        claim.get("scope_status") == "in_scope"
    )
    check_status = str(claim.get("check_status"))
    incomplete_reason = claim.get("incomplete_reason")
    declared_conflict = bool(claim.get("has_conflict"))

    if not in_scope:
        return {
            "claim_id": str(claim["claim_id"]),
            "in_target_scope": False,
            "scope_status": str(claim.get("scope_status")),
            "check_status": check_status,
            "incomplete_reason": incomplete_reason,
            "original_citation_support": _ratio(
                0,
                0,
                unit="occurrence_original_citation",
                status="out_of_scope",
            ),
            "orig": None,
        }

    # Initial primary metrics never consume supplement-scoped rows.
    same_round_rows = [
        row for row in ev_rows if "supplement" not in _row_scopes(row)
    ]
    orig = _evaluate_original_citations(sample, claim, same_round_rows)

    has_supports = any(r.get("relation") == "supports" for r in same_round_rows)
    has_traceable_supports = any(
        r.get("relation") == "supports" and _is_row_traceable(r)
        for r in same_round_rows
    )
    has_contradicts = any(
        r.get("relation") == "contradicts" for r in same_round_rows
    )
    has_related_only = any(
        r.get("relation") == "related_only" for r in same_round_rows
    )
    has_unsupported_row = any(
        r.get("relation") == "unsupported" for r in same_round_rows
    )
    same_round_other_supported = any(
        r.get("relation") == "supports"
        and "same_round_other" in _row_scopes(r)
        for r in same_round_rows
    )
    orig_supported_claim = orig["supported_units"] > 0

    mixed_support_contradict = (
        (
            (has_supports or orig["supported_units"] > 0)
            and (has_contradicts or orig["contradicts_units"] > 0)
        )
        or (orig["conflicted_units"] > 0)
    )
    is_conflict = declared_conflict or mixed_support_contradict
    has_unverified_orig = (
        orig["inaccessible_units"] > 0
        or orig["unattempted_units"] > 0
        or orig["transient_failure_units"] > 0
    )
    workflow_completed = (
        check_status == "complete"
        and incomplete_reason is None
        and orig["unattempted_units"] == 0
        and orig["transient_failure_units"] == 0
    )
    is_inconsistent_complete = check_status == "complete" and not workflow_completed
    is_d32_completed = (
        workflow_completed
        and orig["inaccessible_units"] > 0
        and orig["conflicted_units"] == 0
    )
    is_uncontested_supported = (
        workflow_completed
        and has_supports
        and not is_conflict
        and not has_unverified_orig
    )
    has_any_evidence_or_orig_verdict = (
        has_supports
        or has_contradicts
        or has_related_only
        or has_unsupported_row
        or orig["conflicted_units"] > 0
        or orig["contradicts_units"] > 0
        or orig["supported_units"] > 0
        or orig["related_only_units"] > 0
    )

    return {
        "claim_id": str(claim["claim_id"]),
        "in_target_scope": True,
        "scope_status": "in_scope",
        "check_status": check_status,
        "incomplete_reason": incomplete_reason,
        "workflow_completed": workflow_completed,
        "is_inconsistent_complete": is_inconsistent_complete,
        "is_e1": check_status == "no_checkable_material",
        "is_d32_completed": is_d32_completed,
        "is_incomplete": check_status == "incomplete",
        "is_running": check_status == "running",
        "is_not_requested": check_status == "not_requested",
        "has_supports": has_supports,
        "has_traceable_supports": has_traceable_supports,
        "untraceable_supported_only": has_supports and not has_traceable_supports,
        "is_uncontested_supported": is_uncontested_supported,
        "is_conflict": is_conflict,
        "declared_conflict": declared_conflict,
        "mixed_support_contradict": mixed_support_contradict,
        "has_contradicts": has_contradicts,
        "contradicts_only": has_contradicts and not has_supports,
        "has_related_only": has_related_only,
        "related_only_only": (
            has_related_only and not has_supports and not has_contradicts
        ),
        "unsupported_only": (
            has_unsupported_row
            and not has_supports
            and not has_contradicts
            and not has_related_only
        ),
        "undetermined": not has_any_evidence_or_orig_verdict,
        "orig_supported_claim": orig_supported_claim,
        "same_round_other_supported": same_round_other_supported,
        "same_round_other_new_supported": (
            same_round_other_supported and not orig_supported_claim
        ),
        "orig": orig,
        "original_citation_support": _ratio(
            orig["supported_units"],
            orig["total_units"],
            unit="occurrence_original_citation",
        ),
    }


def _verify_supplement_bindings_defensive(
    supp: c3_capture.CapturedRecord,
    parent: c3_capture.CapturedRecord | None,
) -> str | None:
    if supp.record_kind != "supplement":
        return "record_kind is not 'supplement'"
    if not supp.parent_bindings_verified:
        return "parent_bindings_verified flag is False"
    if parent is None:
        return f"parent verification_id {supp.parent_verification_id!r} missing"
    if supp.identity_key != parent.identity_key:
        return "supplement identity_key disagrees with parent"
    if supp.answer_sha256 != parent.answer_sha256:
        return "supplement answer_sha256 disagrees with parent"

    parent_claims = {str(c["claim_id"]): c for c in parent.claims}
    parent_occ_by_id: dict[str, Mapping[str, Any]] = {}
    parent_occ_owner: dict[str, str] = {}
    for p_claim in parent.claims:
        p_cid = str(p_claim["claim_id"])
        for occ in p_claim.get("occurrences", ()):
            occ_id = str(occ["occurrence_id"])
            parent_occ_by_id[occ_id] = occ
            parent_occ_owner[occ_id] = p_cid

    claimed_parent_ids: set[str] = set()
    claimed_parent_occs: set[str] = set()
    for sc in supp.claims:
        binding = sc.get("parent_binding")
        if not isinstance(binding, Mapping):
            return f"supplement claim {sc.get('claim_id')!r} missing parent_binding"
        p_cid = binding.get("parent_claim_id")
        if not isinstance(p_cid, str) or p_cid not in parent_claims:
            return f"unknown parent_claim_id {p_cid!r}"
        if p_cid in claimed_parent_ids:
            return f"duplicate binding to parent_claim_id {p_cid!r}"
        if binding.get("answer_sha256") != parent.answer_sha256:
            return f"parent_binding answer_sha256 mismatch on {p_cid!r}"
        pc = parent_claims[p_cid]
        if sc.get("text") != pc.get("text"):
            return f"supplement text disagrees with parent claim {p_cid!r}"
        if list(sc.get("qualifiers", ())) != list(pc.get("qualifiers", ())):
            return f"supplement qualifiers disagree with parent claim {p_cid!r}"
        sel_occs = list(binding.get("selected_occurrence_ids", ()))
        if not sel_occs or len(sel_occs) != len(set(sel_occs)):
            return f"invalid selected_occurrence_ids on {p_cid!r}"
        for occ_id in sel_occs:
            if parent_occ_owner.get(occ_id) != p_cid:
                return f"occurrence_id {occ_id!r} does not belong to {p_cid!r}"
            if occ_id in claimed_parent_occs:
                return f"parent occurrence_id {occ_id!r} bound twice"
            claimed_parent_occs.add(occ_id)
        expected_sigs = sorted(
            _occ_signature(parent_occ_by_id[o]) for o in sel_occs
        )
        actual_sigs = sorted(
            _occ_signature(o) for o in sc.get("occurrences", ())
        )
        if actual_sigs != expected_sigs:
            return f"supplement occurrences mismatch parent {p_cid!r}"
        claimed_parent_ids.add(p_cid)
    return None


def _classify_parent_outcome(
    claim: Mapping[str, Any],
    ev_rows: Sequence[Mapping[str, Any]],
) -> tuple[str, str | None]:
    """Return (outcome, exclude_reason) for baseline comparability."""
    if not (
        bool(claim.get("in_target_scope"))
        and claim.get("scope_status") == "in_scope"
    ):
        return "out_of_scope", "parent_out_of_scope"
    if claim.get("check_status") != "complete":
        return "undetermined", "parent_check_incomplete"
    if claim.get("incomplete_reason") is not None:
        return "undetermined", "parent_incomplete_reason"

    has_supports = any(r.get("relation") == "supports" for r in ev_rows)
    has_contradicts = any(r.get("relation") == "contradicts" for r in ev_rows)
    has_related = any(r.get("relation") == "related_only" for r in ev_rows)
    has_unsupported = any(r.get("relation") == "unsupported" for r in ev_rows)

    orig_access = [
        cit.get("accessibility")
        for occ in claim.get("occurrences", ())
        for cit in occ.get("original_citations", ())
    ]
    has_inaccessible = "inaccessible" in orig_access
    has_unattempted_or_transient = (
        "unattempted" in orig_access or "transient_failure" in orig_access
    )

    if (has_inaccessible or has_unattempted_or_transient) and not (
        has_supports or has_contradicts
    ):
        reason = (
            "parent_inaccessible_unverified"
            if has_inaccessible
            else "parent_original_citation_unattempted"
        )
        return "inaccessible_unverified", reason
    if has_supports and has_contradicts:
        return "conflict", None
    if bool(claim.get("has_conflict")):
        return "conflict", None
    if has_supports:
        return "supported", None
    if has_contradicts:
        return "contradicts", None
    if has_related:
        return "related_only", None
    if has_unsupported:
        return "unsupported", None
    return "undetermined", "parent_no_determined_evidence"


def _classify_supplement_outcome(
    claim: Mapping[str, Any],
    supp_rows: Sequence[Mapping[str, Any]],
    parent_ev_keys: set[tuple[str, str | None, str | None]],
) -> dict[str, Any]:
    """Classify one supplement claim without counting duplicate parent rows."""
    in_scope = bool(claim.get("in_target_scope")) and (
        claim.get("scope_status") == "in_scope"
    )
    duplicate_rows = 0
    new_supp_support_rows = 0
    new_supp_contradict_rows = 0
    any_supports = False
    any_contradicts = False
    any_related = False
    any_unsupported = False

    for row in supp_rows:
        rel = row.get("relation")
        ev_key = _evidence_identity_key(row)
        is_dup = ev_key is not None and ev_key in parent_ev_keys
        if is_dup:
            duplicate_rows += 1
        scopes = _row_scopes(row)
        is_supp_scope = "supplement" in scopes
        if rel == "supports":
            any_supports = True
            if is_supp_scope and not is_dup:
                new_supp_support_rows += 1
        elif rel == "contradicts":
            any_contradicts = True
            if is_supp_scope and not is_dup:
                new_supp_contradict_rows += 1
        elif rel == "related_only":
            any_related = True
        elif rel == "unsupported":
            any_unsupported = True

    if not in_scope:
        outcome = "out_of_scope"
        exclude_reason: str | None = "supplement_out_of_scope"
    elif (
        claim.get("check_status") != "complete"
        or claim.get("incomplete_reason") is not None
    ):
        outcome = "undetermined"
        exclude_reason = "supplement_check_incomplete"
    elif any_supports and any_contradicts:
        outcome = "conflict"
        exclude_reason = None
    elif bool(claim.get("has_conflict")):
        outcome = "conflict"
        exclude_reason = None
    elif any_supports:
        outcome = "supported"
        exclude_reason = None
    elif any_contradicts:
        outcome = "contradicts"
        exclude_reason = None
    elif any_related:
        outcome = "related_only"
        exclude_reason = None
    elif any_unsupported:
        outcome = "unsupported"
        exclude_reason = None
    else:
        outcome = "undetermined"
        exclude_reason = "supplement_no_determined_evidence"

    return {
        "outcome": outcome,
        "exclude_reason": exclude_reason,
        "duplicate_rows": duplicate_rows,
        "has_new_supp_support": new_supp_support_rows > 0,
        "has_new_supp_contradict": new_supp_contradict_rows > 0,
        "has_any_supp_support": new_supp_support_rows > 0,
    }


def _compute_supplement_metrics(
    capture: c3_capture.CaptureResult,
    primary_by_ver: Mapping[str, c3_capture.CapturedRecord],
    *,
    gate_incomplete: bool,
) -> dict[str, Any]:
    unverified_bindings: list[dict[str, Any]] = []
    unpaired_items: list[dict[str, Any]] = []
    by_supplement: list[dict[str, Any]] = []
    seen_parent_claims: set[tuple[str, str]] = set()
    dup_binding_count = 0

    comparable_count = 0
    newly_supported_ids: list[str] = []
    new_conflict_ids: list[str] = []
    supp_supported_ids: list[str] = []
    supp_only_supported_ids: list[str] = []
    dup_parent_ev_count = 0
    parent_inaccessible_excl = 0
    parent_undetermined_excl = 0
    supp_undetermined_excl = 0
    scope_drift_excl = 0

    for supp in capture.supplements:
        parent = (
            None
            if supp.parent_verification_id is None
            else primary_by_ver.get(supp.parent_verification_id)
        )
        bind_err = _verify_supplement_bindings_defensive(supp, parent)
        if bind_err is not None:
            unverified_bindings.append(
                {
                    "verification_id": supp.verification_id,
                    "parent_verification_id": supp.parent_verification_id,
                    "reason": bind_err,
                }
            )
            continue
        assert parent is not None
        assert parent.verification_id is not None

        parent_claims = {str(c["claim_id"]): c for c in parent.claims}
        parent_ev_by_claim: dict[str, list[Mapping[str, Any]]] = {}
        for row in parent.evidence:
            parent_ev_by_claim.setdefault(str(row["claim_id"]), []).append(row)
        supp_ev_by_claim: dict[str, list[Mapping[str, Any]]] = {}
        for row in supp.evidence:
            supp_ev_by_claim.setdefault(str(row["claim_id"]), []).append(row)

        supp_comp = 0
        supp_new = 0
        for sc in supp.claims:
            binding = sc["parent_binding"]
            p_cid = str(binding["parent_claim_id"])
            pair_key = (parent.verification_id, p_cid)
            if pair_key in seen_parent_claims:
                dup_binding_count += 1
                unpaired_items.append(
                    {
                        "supplement_verification_id": supp.verification_id,
                        "parent_verification_id": parent.verification_id,
                        "parent_claim_id": p_cid,
                        "reason": "duplicate_parent_binding_across_supplements",
                    }
                )
                continue
            seen_parent_claims.add(pair_key)

            pc = parent_claims[p_cid]
            qualified_id = f"{parent.verification_id}:{p_cid}"
            all_parent_occs = {
                str(o["occurrence_id"]) for o in pc.get("occurrences", ())
            }
            selected_occs = set(binding["selected_occurrence_ids"])
            if selected_occs != all_parent_occs:
                scope_drift_excl += 1
                unpaired_items.append(
                    {
                        "supplement_verification_id": supp.verification_id,
                        "parent_verification_id": parent.verification_id,
                        "parent_claim_id": p_cid,
                        "qualified_claim_id": qualified_id,
                        "reason": "occurrence_scope_drift",
                    }
                )
                continue

            p_rows = parent_ev_by_claim.get(p_cid, [])
            s_rows = supp_ev_by_claim.get(str(sc["claim_id"]), [])
            parent_ev_keys = {
                k
                for r in p_rows
                if (k := _evidence_identity_key(r)) is not None
            }
            s_info = _classify_supplement_outcome(sc, s_rows, parent_ev_keys)
            dup_parent_ev_count += s_info["duplicate_rows"]

            parent_outcome, parent_excl = _classify_parent_outcome(pc, p_rows)
            parent_had_any_support = any(
                r.get("relation") == "supports" for r in p_rows
            ) or any(
                cit.get("accessibility") == "accessible"
                and cit.get("relation") == "supports"
                for occ in pc.get("occurrences", ())
                for cit in occ.get("original_citations", ())
            )
            if s_info["has_any_supp_support"]:
                supp_supported_ids.append(qualified_id)
                if not parent_had_any_support:
                    supp_only_supported_ids.append(qualified_id)

            if parent_excl is not None:
                if parent_outcome == "inaccessible_unverified":
                    parent_inaccessible_excl += 1
                else:
                    parent_undetermined_excl += 1
                unpaired_items.append(
                    {
                        "supplement_verification_id": supp.verification_id,
                        "parent_verification_id": parent.verification_id,
                        "parent_claim_id": p_cid,
                        "qualified_claim_id": qualified_id,
                        "reason": parent_excl,
                    }
                )
                continue

            if s_info["exclude_reason"] is not None:
                supp_undetermined_excl += 1
                unpaired_items.append(
                    {
                        "supplement_verification_id": supp.verification_id,
                        "parent_verification_id": parent.verification_id,
                        "parent_claim_id": p_cid,
                        "qualified_claim_id": qualified_id,
                        "reason": s_info["exclude_reason"],
                    }
                )
                continue

            comparable_count += 1
            supp_comp += 1
            if (
                parent_outcome == "supported"
                and s_info["has_new_supp_contradict"]
            ):
                new_conflict_ids.append(qualified_id)
            elif (
                parent_outcome in ("unsupported", "related_only", "contradicts")
                and s_info["has_new_supp_support"]
            ):
                if (
                    parent_outcome == "contradicts"
                    or s_info["has_new_supp_contradict"]
                    or s_info["outcome"] == "conflict"
                ):
                    new_conflict_ids.append(qualified_id)
                else:
                    newly_supported_ids.append(qualified_id)
                    supp_new += 1

        pair_gate = (
            gate_incomplete
            or parent.inventory_status != "complete"
            or supp.inventory_status != "complete"
        )
        by_supplement.append(
            {
                "verification_id": supp.verification_id,
                "parent_verification_id": supp.parent_verification_id,
                "paired_supplement_delta": _ratio(
                    supp_new,
                    supp_comp,
                    unit="comparable_paired_claim",
                    gate_incomplete=pair_gate,
                ),
            }
        )

    return {
        "paired_supplement_delta": _ratio(
            len(newly_supported_ids),
            comparable_count,
            unit="comparable_paired_claim",
            gate_incomplete=gate_incomplete,
        ),
        "supplement_record_count": len(capture.supplements),
        "rejected_supplement_count": len(capture.rejected_supplements),
        "unverified_supplement_binding_count": len(unverified_bindings),
        "duplicate_supplement_binding_count": dup_binding_count,
        "paired_comparable_claim_count": comparable_count,
        "paired_newly_supported_claim_count": len(newly_supported_ids),
        "paired_newly_supported_claim_ids": sorted(newly_supported_ids),
        "paired_new_conflict_claim_ids": sorted(new_conflict_ids),
        "supplement_supported_claim_count": len(supp_supported_ids),
        "supplement_supported_claim_ids": sorted(supp_supported_ids),
        "supplement_only_supported_claim_ids": sorted(supp_only_supported_ids),
        "duplicate_parent_evidence_row_count": dup_parent_ev_count,
        "unpaired_claim_count": len(unpaired_items),
        "parent_inaccessible_excluded_count": parent_inaccessible_excl,
        "parent_undetermined_excluded_count": parent_undetermined_excl,
        "supplement_undetermined_excluded_count": supp_undetermined_excl,
        "scope_drift_excluded_count": scope_drift_excl,
        "unpaired_items": unpaired_items,
        "unverified_supplement_bindings": unverified_bindings,
        "by_supplement": by_supplement,
    }


def _compute_human_annotation_recall(
    capture: c3_capture.CaptureResult,
    total_primary_claims: int,
    human_missed_claims: Sequence[Mapping[str, Any]] | None,
    *,
    gate_incomplete: bool,
) -> dict[str, Any]:
    if human_missed_claims is None:
        return _ratio(
            0,
            0,
            unit="claim",
            withheld_reason="withheld_no_human_inventory",
        )
    if isinstance(human_missed_claims, (str, bytes, bytearray)) or not isinstance(
        human_missed_claims, Sequence
    ):
        raise ValueError("human_missed_claims must be a sequence of mappings.")
    valid_qids = {s.question_id for s in capture.samples}
    valid_slots = {s.primary_sample_key for s in capture.samples}
    seen_keys: set[tuple[Any, ...]] = set()
    for idx, entry in enumerate(human_missed_claims):
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"human_missed_claims[{idx}] must be a mapping."
            )
        for key in entry:
            if key in c3.LEGACY_ALIASES:
                raise ValueError(
                    f"human_missed_claims[{idx}] contains legacy alias: {key!r}"
                )
        qid = _req_str(
            entry.get("question_id"), f"human_missed_claims[{idx}].question_id"
        )
        if qid not in valid_qids:
            raise ValueError(
                f"human_missed_claims[{idx}].question_id {qid!r} is outside "
                "audited capture scope."
            )
        cond_raw = entry.get("condition")
        rep_raw = entry.get("replicate_id")
        cond: str | None = None
        rep: str | None = None
        if cond_raw is not None or rep_raw is not None:
            cond = _req_str(cond_raw, f"human_missed_claims[{idx}].condition")
            rep = _req_str(rep_raw, f"human_missed_claims[{idx}].replicate_id")
            if (qid, cond, rep) not in valid_slots:
                raise ValueError(
                    f"human_missed_claims[{idx}] slot {(qid, cond, rep)!r} "
                    "is outside audited capture scope."
                )
        missed_id = entry.get("missed_claim_id")
        desc = entry.get("description")
        text = entry.get("text")
        if missed_id is not None:
            missed_id = _req_str(
                missed_id, f"human_missed_claims[{idx}].missed_claim_id"
            )
        label_val = desc if desc is not None else text
        if label_val is not None:
            label_val = _req_str(
                label_val, f"human_missed_claims[{idx}] description/text"
            )
        if missed_id is None and label_val is None:
            raise ValueError(
                f"human_missed_claims[{idx}] requires non-blank description, "
                "text, or missed_claim_id."
            )
        dedup_key = (
            (qid, cond, rep, "id", missed_id)
            if missed_id is not None
            else (qid, cond, rep, "label", label_val)
        )
        if dedup_key in seen_keys:
            raise ValueError(
                f"Duplicate entry in human_missed_claims at index {idx}."
            )
        seen_keys.add(dedup_key)
    missed_count = len(human_missed_claims)
    return _ratio(
        total_primary_claims,
        total_primary_claims + missed_count,
        unit="claim",
        gate_incomplete=gate_incomplete,
    )


def _withheld_human_section(recall_ratio: dict[str, Any]) -> dict[str, Any]:
    reason = "withheld_no_human_adjudication"
    return {
        "status": reason,
        "is_virtual_record": None,
        "batch_digest_verified": None,
        "round1_lock_digest": None,
        "round2_lock_digest": None,
        "round1_original_citation_support": _ratio(
            0,
            0,
            unit="occurrence_original_citation",
            withheld_reason=reason,
        ),
        "round1_original_citation_support_all_cited": _ratio(
            0,
            0,
            unit="occurrence_original_citation",
            withheld_reason=reason,
        ),
        "round1_disagreement_rate": _ratio(
            0,
            0,
            unit="round1_unit",
            withheld_reason=reason,
        ),
        "round2_factual_accuracy": _ratio(
            0,
            0,
            unit="adjudicable_claim",
            withheld_reason=reason,
        ),
        "round2_interpretation_validity": _ratio(
            0,
            0,
            unit="adjudicable_claim",
            withheld_reason=reason,
        ),
        "round2_disagreement_rate": _ratio(
            0,
            0,
            unit="claim",
            withheld_reason=reason,
        ),
        "counts": {
            "round1_total_units": None,
            "round1_with_original_citation": None,
            "round1_neutral_placeholders": None,
            "round1_accessible_judgeable": None,
            "round1_supported": None,
            "round1_contradicts": None,
            "round1_related_only": None,
            "round1_inaccessible": None,
            "round1_unjudgeable": None,
            "round1_unjudgeable_total": None,
            "round1_insufficient_context": None,
            "round1_disagreements": None,
            "round1_tie_breaker_resolved": None,
            "round2_total_claims": None,
            "round2_factual_judgeable": None,
            "round2_factual_correct": None,
            "round2_factual_incorrect": None,
            "round2_factual_unjudgeable": None,
            "round2_interpretation_judgeable": None,
            "round2_interpretation_valid": None,
            "round2_interpretation_invalid": None,
            "round2_interpretation_unjudgeable": None,
            "round2_insufficient_context": None,
            "round2_disagreements": None,
            "round2_tie_breaker_resolved": None,
        },
        "human_annotation_recall": recall_ratio,
    }


def _validate_seat_resolution(
    *,
    seat_a: str,
    seat_b: str,
    seat_tie: str,
    disagreed: bool,
    resolved_by: str,
    label: str,
) -> None:
    if len({seat_a, seat_b, seat_tie}) != 3:
        raise ValueError(f"{label} requires three distinct reviewer seats.")
    if disagreed:
        if resolved_by != seat_tie:
            raise ValueError(
                f"{label} disagreed item must have resolved_by == seat_tie."
            )
    elif resolved_by != "dual_agreement":
        raise ValueError(
            f"{label} agreeing item must have resolved_by == 'dual_agreement'."
        )


def _compute_human_adjudication(
    capture: c3_capture.CaptureResult,
    human: c3_blind.Adjudications | None,
    recall_ratio: dict[str, Any],
) -> dict[str, Any]:
    if human is None:
        return _withheld_human_section(recall_ratio)
    if not isinstance(human, c3_blind.Adjudications):
        raise ValueError("human must be a c3_blind.Adjudications instance or None.")
    if human.is_virtual_record is not True:
        raise ValueError(
            "Adjudications must remain virtual records (is_virtual_record=True)."
        )
    expected_digest = c3_blind.capture_batch_digest(capture)
    if human.batch_digest != expected_digest:
        raise ValueError(
            "Adjudications batch_digest does not match capture batch digest."
        )

    r1 = human.original_citations
    for idx, item in enumerate(r1):
        _validate_seat_resolution(
            seat_a=item.seat_a,
            seat_b=item.seat_b,
            seat_tie=item.seat_tie,
            disagreed=item.disagreed,
            resolved_by=item.resolved_by,
            label=f"original_citations[{idx}]",
        )
    with_source = [item for item in r1 if item.has_original_citation]
    neutral_n = sum(1 for item in r1 if not item.has_original_citation)
    r1_inaccessible = sum(
        1 for item in with_source if item.accessibility == "inaccessible"
    )
    r1_unjudgeable = sum(
        1
        for item in with_source
        if item.accessibility != "inaccessible"
        and (
            item.citation_relation == "unjudgeable"
            or item.accessibility == "unjudgeable"
        )
    )
    r1_unjudgeable_total = r1_inaccessible + r1_unjudgeable
    r1_judgeable = [
        item
        for item in with_source
        if item.accessibility == "accessible"
        and item.citation_relation in ("supports", "contradicts", "related_only")
    ]
    r1_supported = sum(
        1 for item in r1_judgeable if item.citation_relation == "supports"
    )
    r1_contradicts = sum(
        1 for item in r1_judgeable if item.citation_relation == "contradicts"
    )
    r1_related = sum(
        1 for item in r1_judgeable if item.citation_relation == "related_only"
    )
    r1_insuff_ctx = sum(
        1
        for item in r1
        if item.context_status == c3_blind.CONTEXT_INSUFFICIENT
    )
    r1_disagreed = sum(1 for item in r1 if item.disagreed)
    r1_tie = sum(
        1
        for item in r1
        if item.disagreed and item.resolved_by == item.seat_tie
    )

    r2 = human.fact_adjudications
    for idx, item in enumerate(r2):
        _validate_seat_resolution(
            seat_a=item.seat_a,
            seat_b=item.seat_b,
            seat_tie=item.seat_tie,
            disagreed=item.disagreed,
            resolved_by=item.resolved_by,
            label=f"fact_adjudications[{idx}]",
        )
    f_judgeable = [
        item
        for item in r2
        if item.factual_correctness in ("correct", "incorrect")
    ]
    f_correct = sum(
        1 for item in f_judgeable if item.factual_correctness == "correct"
    )
    f_incorrect = sum(
        1 for item in f_judgeable if item.factual_correctness == "incorrect"
    )
    f_unjudgeable = sum(
        1 for item in r2 if item.factual_correctness == "unjudgeable"
    )

    i_judgeable = [
        item
        for item in r2
        if item.interpretation_valid in ("valid", "invalid")
    ]
    i_valid = sum(
        1 for item in i_judgeable if item.interpretation_valid == "valid"
    )
    i_invalid = sum(
        1 for item in i_judgeable if item.interpretation_valid == "invalid"
    )
    i_unjudgeable = sum(
        1 for item in r2 if item.interpretation_valid == "unjudgeable"
    )
    r2_insuff_ctx = sum(
        1
        for item in r2
        if item.context_status == c3_blind.CONTEXT_INSUFFICIENT
    )
    r2_disagreed = sum(1 for item in r2 if item.disagreed)
    r2_tie = sum(
        1
        for item in r2
        if item.disagreed and item.resolved_by == item.seat_tie
    )

    return {
        "status": "verified_virtual_adjudications",
        "is_virtual_record": True,
        "batch_digest_verified": True,
        "round1_lock_digest": human.round1_lock_digest,
        "round2_lock_digest": human.round2_lock_digest,
        "round1_original_citation_support": _ratio(
            r1_supported,
            len(r1_judgeable),
            unit="occurrence_original_citation",
        ),
        "round1_original_citation_support_all_cited": _ratio(
            r1_supported,
            len(with_source),
            unit="occurrence_original_citation",
        ),
        "round1_disagreement_rate": _ratio(
            r1_disagreed,
            len(r1),
            unit="round1_unit",
        ),
        "round2_factual_accuracy": _ratio(
            f_correct,
            len(f_judgeable),
            unit="adjudicable_claim",
        ),
        "round2_interpretation_validity": _ratio(
            i_valid,
            len(i_judgeable),
            unit="adjudicable_claim",
        ),
        "round2_disagreement_rate": _ratio(
            r2_disagreed,
            len(r2),
            unit="claim",
        ),
        "counts": {
            "round1_total_units": len(r1),
            "round1_with_original_citation": len(with_source),
            "round1_neutral_placeholders": neutral_n,
            "round1_accessible_judgeable": len(r1_judgeable),
            "round1_supported": r1_supported,
            "round1_contradicts": r1_contradicts,
            "round1_related_only": r1_related,
            "round1_inaccessible": r1_inaccessible,
            "round1_unjudgeable": r1_unjudgeable,
            "round1_unjudgeable_total": r1_unjudgeable_total,
            "round1_insufficient_context": r1_insuff_ctx,
            "round1_disagreements": r1_disagreed,
            "round1_tie_breaker_resolved": r1_tie,
            "round2_total_claims": len(r2),
            "round2_factual_judgeable": len(f_judgeable),
            "round2_factual_correct": f_correct,
            "round2_factual_incorrect": f_incorrect,
            "round2_factual_unjudgeable": f_unjudgeable,
            "round2_interpretation_judgeable": len(i_judgeable),
            "round2_interpretation_valid": i_valid,
            "round2_interpretation_invalid": i_invalid,
            "round2_interpretation_unjudgeable": i_unjudgeable,
            "round2_insufficient_context": r2_insuff_ctx,
            "round2_disagreements": r2_disagreed,
            "round2_tie_breaker_resolved": r2_tie,
        },
        "human_annotation_recall": recall_ratio,
    }


def _check_closed_mapping(
    obj: Any,
    keys: frozenset[str],
    label: str,
) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ValueError(f"{label} must be a JSON object.")
    for key in sorted(obj):
        if key in c3.LEGACY_ALIASES:
            raise ValueError(f"{label} contains forbidden legacy alias: {key!r}")
        if key not in keys:
            raise ValueError(f"{label} contains unexpected field: {key!r}")
    missing = sorted(keys.difference(obj.keys()))
    if missing:
        raise ValueError(f"{label} missing required fields: {missing}")
    return obj


def _req_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-blank string.")
    return value


def _req_opt_str(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string or null.")
    return value


def _req_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean.")
    return value


def load_adjudications_from_json(path: Path) -> c3_blind.Adjudications:
    """Strictly load unblinded Adjudications JSON emitted by c3_blind."""
    parsed = c3.parse_strict_json(
        read_regular_file_bytes(path), field_path="adjudications"
    )
    top = _check_closed_mapping(parsed, _ADJ_TOP_KEYS, "adjudications")
    schema_ver = top["schema_version"]
    if (
        isinstance(schema_ver, bool)
        or schema_ver != c3_blind.BLIND_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported adjudications schema_version.")
    if top["is_virtual_record"] is not True:
        raise ValueError("Adjudications JSON must keep is_virtual_record=True.")
    try:
        batch_digest = audit_common.validate_sha256_hex(top["batch_digest"])
        r1_digest = audit_common.validate_sha256_hex(top["round1_lock_digest"])
        r2_digest = audit_common.validate_sha256_hex(top["round2_lock_digest"])
    except ValueError as exc:
        raise ValueError(f"Invalid digest in adjudications JSON: {exc}") from exc

    raw_orig = top["original_citations"]
    raw_fact = top["fact_adjudications"]
    raw_denoms = _check_closed_mapping(
        top["denominators"], _ADJ_DENOM_KEYS, "adjudications.denominators"
    )
    if not isinstance(raw_orig, list) or not isinstance(raw_fact, list):
        raise ValueError("Adjudications tables must be JSON arrays.")
    clean_denoms: dict[str, int] = {}
    for key, val in raw_denoms.items():
        if not _is_nonneg_int(val):
            raise ValueError(f"Invalid denominator entry for {key!r}.")
        clean_denoms[key] = val

    orig_items: list[c3_blind.OriginalCitationAdjudication] = []
    seen_orig_keys: set[tuple[Any, ...]] = set()
    for idx, entry in enumerate(raw_orig):
        label = f"original_citations[{idx}]"
        item = _check_closed_mapping(entry, _ORIG_ADJ_KEYS, label)
        q_id = _req_str(item["question_id"], f"{label}.question_id")
        cond = _req_str(item["condition"], f"{label}.condition")
        rep = _req_str(item["replicate_id"], f"{label}.replicate_id")
        ver_id = _req_opt_str(item["verification_id"], f"{label}.verification_id")
        c_id = _req_str(item["claim_id"], f"{label}.claim_id")
        o_id = _req_str(item["occurrence_id"], f"{label}.occurrence_id")
        has_cit = _req_bool(
            item["has_original_citation"], f"{label}.has_original_citation"
        )
        cit_ref = _req_opt_str(item["citation_ref"], f"{label}.citation_ref")
        doc_id = _req_opt_str(item["doc_id"], f"{label}.doc_id")
        version = _req_opt_str(item["version"], f"{label}.version")
        version_source = _req_opt_str(
            item["version_source"], f"{label}.version_source"
        )
        if (version is None) != (version_source is None):
            raise ValueError(
                f"{label} version and version_source must both be set or null."
            )
        if version is not None and not version.strip():
            raise ValueError(f"{label}.version must be non-blank.")
        if version_source is not None and not version_source.strip():
            raise ValueError(f"{label}.version_source must be non-blank.")
        ctx_status = _req_str(item["context_status"], f"{label}.context_status")
        if ctx_status not in _VALID_CONTEXT_STATUSES:
            raise ValueError(f"Invalid Round 1 context_status: {ctx_status!r}")
        acc = _req_str(item["accessibility"], f"{label}.accessibility")
        rel = _req_str(item["citation_relation"], f"{label}.citation_relation")
        if acc not in c3_blind.VALID_R1_ACCESSIBILITY:
            raise ValueError(f"Invalid Round 1 accessibility: {acc!r}")
        if rel not in c3_blind.VALID_R1_RELATIONS:
            raise ValueError(f"Invalid Round 1 citation_relation: {rel!r}")
        reason = item["reason"]
        if not isinstance(reason, str):
            raise ValueError(f"{label}.reason must be string.")
        if not has_cit:
            if (
                ctx_status != c3_blind.CONTEXT_PLACEHOLDER
                or cit_ref is not None
                or doc_id is not None
                or version is not None
                or version_source is not None
                or acc != "not_applicable"
                or rel != "unjudgeable"
            ):
                raise ValueError(
                    f"{label} neutral placeholder violates invariants."
                )
        else:
            if ctx_status == c3_blind.CONTEXT_PLACEHOLDER:
                raise ValueError(
                    f"{label} cited item cannot use neutral_placeholder."
                )
            if doc_id is None or not doc_id.strip():
                raise ValueError(
                    f"{label} cited item requires non-blank doc_id."
                )
            if ctx_status == c3_blind.CONTEXT_INSUFFICIENT:
                if rel != "unjudgeable" or not reason.strip():
                    raise ValueError(
                        f"{label} insufficient_context requires unjudgeable "
                        "relation and non-blank reason."
                    )
            elif (
                acc in ("inaccessible", "unjudgeable")
                and rel != "unjudgeable"
            ):
                raise ValueError(
                    f"{label} non-accessible citation must keep relation "
                    "'unjudgeable'."
                )
        disagreed = _req_bool(item["disagreed"], f"{label}.disagreed")
        resolved_by = _req_str(item["resolved_by"], f"{label}.resolved_by")
        seat_a = _req_str(item["seat_a"], f"{label}.seat_a")
        seat_b = _req_str(item["seat_b"], f"{label}.seat_b")
        seat_tie = _req_str(item["seat_tie"], f"{label}.seat_tie")
        _validate_seat_resolution(
            seat_a=seat_a,
            seat_b=seat_b,
            seat_tie=seat_tie,
            disagreed=disagreed,
            resolved_by=resolved_by,
            label=label,
        )
        unit_key = (
            q_id,
            cond,
            rep,
            ver_id,
            c_id,
            o_id,
            cit_ref,
            doc_id,
            version,
            version_source,
        )
        if unit_key in seen_orig_keys:
            raise ValueError(f"Duplicate Round 1 unit in {label}.")
        seen_orig_keys.add(unit_key)
        orig_items.append(
            c3_blind.OriginalCitationAdjudication(
                question_id=q_id,
                condition=cond,
                replicate_id=rep,
                verification_id=ver_id,
                claim_id=c_id,
                occurrence_id=o_id,
                has_original_citation=has_cit,
                citation_ref=cit_ref,
                doc_id=doc_id,
                version=version,
                version_source=version_source,
                context_status=ctx_status,
                accessibility=acc,
                citation_relation=rel,
                disagreed=disagreed,
                resolved_by=resolved_by,
                seat_a=seat_a,
                seat_b=seat_b,
                seat_tie=seat_tie,
                reason=reason,
            )
        )

    fact_items: list[c3_blind.FactAdjudication] = []
    seen_fact_keys: set[tuple[Any, ...]] = set()
    for idx, entry in enumerate(raw_fact):
        label = f"fact_adjudications[{idx}]"
        item = _check_closed_mapping(entry, _FACT_ADJ_KEYS, label)
        q_id = _req_str(item["question_id"], f"{label}.question_id")
        cond = _req_str(item["condition"], f"{label}.condition")
        rep = _req_str(item["replicate_id"], f"{label}.replicate_id")
        ver_id = _req_opt_str(item["verification_id"], f"{label}.verification_id")
        c_id = _req_str(item["claim_id"], f"{label}.claim_id")
        ctx_status = _req_str(item["context_status"], f"{label}.context_status")
        if ctx_status not in _VALID_CONTEXT_STATUSES:
            raise ValueError(f"Invalid Round 2 context_status: {ctx_status!r}")
        factual = _req_str(
            item["factual_correctness"], f"{label}.factual_correctness"
        )
        interp = _req_str(
            item["interpretation_valid"], f"{label}.interpretation_valid"
        )
        if factual not in c3_blind.VALID_R2_FACTUAL:
            raise ValueError(f"Invalid Round 2 factual_correctness: {factual!r}")
        if interp not in c3_blind.VALID_R2_INTERPRETATION:
            raise ValueError(f"Invalid Round 2 interpretation_valid: {interp!r}")
        if ctx_status in (
            c3_blind.CONTEXT_PLACEHOLDER,
            c3_blind.CONTEXT_INSUFFICIENT,
        ) and (factual != "unjudgeable" or interp != "unjudgeable"):
            raise ValueError(
                f"{label} without sufficient context must record unjudgeable."
            )
        reason = item["reason"]
        if not isinstance(reason, str):
            raise ValueError(f"{label}.reason must be string.")
        disagreed = _req_bool(item["disagreed"], f"{label}.disagreed")
        resolved_by = _req_str(item["resolved_by"], f"{label}.resolved_by")
        seat_a = _req_str(item["seat_a"], f"{label}.seat_a")
        seat_b = _req_str(item["seat_b"], f"{label}.seat_b")
        seat_tie = _req_str(item["seat_tie"], f"{label}.seat_tie")
        _validate_seat_resolution(
            seat_a=seat_a,
            seat_b=seat_b,
            seat_tie=seat_tie,
            disagreed=disagreed,
            resolved_by=resolved_by,
            label=label,
        )
        for count_field in (
            "original_material_count",
            "same_round_other_material_count",
            "supplement_material_count",
        ):
            if not _is_nonneg_int(item[count_field]):
                raise ValueError(f"{label}.{count_field} must be int >= 0.")
        fact_key = (q_id, cond, rep, ver_id, c_id)
        if fact_key in seen_fact_keys:
            raise ValueError(f"Duplicate Round 2 claim in {label}.")
        seen_fact_keys.add(fact_key)
        fact_items.append(
            c3_blind.FactAdjudication(
                question_id=q_id,
                condition=cond,
                replicate_id=rep,
                verification_id=ver_id,
                claim_id=c_id,
                factual_correctness=factual,
                interpretation_valid=interp,
                context_status=ctx_status,
                disagreed=disagreed,
                resolved_by=resolved_by,
                seat_a=seat_a,
                seat_b=seat_b,
                seat_tie=seat_tie,
                original_material_count=item["original_material_count"],
                same_round_other_material_count=item[
                    "same_round_other_material_count"
                ],
                supplement_material_count=item["supplement_material_count"],
                reason=reason,
            )
        )

    expected_denoms = {
        "round1_units": len(orig_items),
        "round1_citations_with_source": sum(
            1 for r in orig_items if r.has_original_citation
        ),
        "round1_neutral_placeholders": sum(
            1 for r in orig_items if not r.has_original_citation
        ),
        "round1_disagreements": sum(1 for r in orig_items if r.disagreed),
        "round1_insufficient_context": sum(
            1
            for r in orig_items
            if r.context_status == c3_blind.CONTEXT_INSUFFICIENT
        ),
        "round2_claims": len(fact_items),
        "round2_disagreements": sum(1 for r in fact_items if r.disagreed),
        "round2_unjudgeable_factual": sum(
            1 for r in fact_items if r.factual_correctness == "unjudgeable"
        ),
        "round2_unjudgeable_interpretation": sum(
            1 for r in fact_items if r.interpretation_valid == "unjudgeable"
        ),
    }
    if clean_denoms != expected_denoms:
        raise ValueError(
            "Adjudications denominators disagree with loaded tables."
        )

    return c3_blind.Adjudications(
        batch_digest=batch_digest,
        round1_lock_digest=r1_digest,
        round2_lock_digest=r2_digest,
        original_citations=tuple(orig_items),
        fact_adjudications=tuple(fact_items),
        denominators=clean_denoms,
        is_virtual_record=True,
    )


def summarize_capture(
    capture: c3_capture.CaptureResult,
    human: c3_blind.Adjudications | None = None,
    *,
    human_missed_claims: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Independently compute C3 v2 denominators, metrics, gaps, and human columns."""
    if not isinstance(capture, c3_capture.CaptureResult):
        raise ValueError("Expected c3_capture.CaptureResult instance.")

    incomplete_inv_records = sum(
        1 for s in capture.samples if s.inventory_status != "complete"
    )
    incomplete_ver_records = sum(
        1 for s in capture.samples if s.verification_status != "complete"
    )
    input_complete = (
        not capture.unverified
        and not capture.conflicts
        and not capture.unknown
        and not capture.unmatched
        and incomplete_inv_records == 0
    )
    gate_incomplete = not input_complete

    primary_by_ver: dict[str, c3_capture.CapturedRecord] = {}
    record_identities: list[dict[str, Any]] = []
    record_summaries: list[dict[str, Any]] = []
    orig_discrepancies: list[dict[str, Any]] = []

    counts: dict[str, int] = {
        "in_scope_claims": 0,
        "workflow_completed_claims": 0,
        "d32_inaccessible_completed_claims": 0,
        "e1_no_checkable_material_claims": 0,
        "inconsistent_complete_claims": 0,
        "incomplete_claims": 0,
        "running_claims": 0,
        "not_requested_in_scope_claims": 0,
        "out_of_scope_claims": 0,
        "not_requested_claims": 0,
        "original_citation_units_total": 0,
        "original_citation_units_supported": 0,
        "original_citation_units_contradicts": 0,
        "original_citation_units_related_only": 0,
        "original_citation_units_inaccessible": 0,
        "original_citation_units_unattempted": 0,
        "original_citation_units_transient_failure": 0,
        "original_citation_units_conflicted": 0,
        "original_citation_units_null_relation_accessible": 0,
        "duplicate_original_citation_resolutions_collapsed": 0,
        "claims_without_original_citations": 0,
        "claims_with_any_uncited_occurrence": 0,
        "occurrences_without_original_citations": 0,
        "supported_claims": 0,
        "traceable_supported_claims": 0,
        "untraceable_supported_only_claims": 0,
        "uncontested_supported_claims": 0,
        "conflict_claims": 0,
        "declared_conflict_claims": 0,
        "mixed_support_contradict_claims": 0,
        "contradicts_claims": 0,
        "contradicts_only_claims": 0,
        "related_only_claims": 0,
        "related_only_only_claims": 0,
        "unsupported_only_claims": 0,
        "undetermined_claims": 0,
        "original_citation_supported_claims": 0,
        "same_round_other_supported_claims": 0,
        "same_round_other_new_supported_claims": 0,
    }
    total_primary_claims = 0

    for sample in capture.samples:
        if sample.verification_id is not None:
            primary_by_ver[sample.verification_id] = sample
        record_identities.append(
            {
                "question_id": sample.question_id,
                "condition": sample.condition,
                "replicate_id": sample.replicate_id,
                "answer_identity": dict(sample.answer_identity),
                "verification_id": sample.verification_id,
                "record_kind": sample.record_kind,
                "scope_summary": sample.scope_summary,
                "inventory_status": sample.inventory_status,
                "verification_status": sample.verification_status,
                "incomplete_reason": sample.incomplete_reason,
                "provenances": list(sample.provenances),
                "content_sha256": sample.content_sha256,
                "digest_verified": sample.digest_verified,
            }
        )
        ev_by_claim: dict[str, list[Mapping[str, Any]]] = {}
        for row in sample.evidence:
            ev_by_claim.setdefault(str(row["claim_id"]), []).append(row)

        rec_in_scope = 0
        rec_wf_done = 0
        rec_orig_total = 0
        rec_orig_supp = 0
        rec_supp = 0
        rec_trace = 0
        rec_uncontested = 0
        rec_conflict = 0
        rec_unsupp = 0
        rec_undet = 0
        rec_e1 = 0
        rec_d32 = 0
        per_claim: list[dict[str, Any]] = []

        for claim in sample.claims:
            total_primary_claims += 1
            cid = str(claim["claim_id"])
            ev_rows = ev_by_claim.get(cid, [])
            detail = _evaluate_claim(sample, claim, ev_rows)
            per_claim.append(detail)
            if not detail["in_target_scope"]:
                counts["out_of_scope_claims"] += 1
                if detail["check_status"] == "not_requested":
                    counts["not_requested_claims"] += 1
                continue

            rec_in_scope += 1
            counts["in_scope_claims"] += 1
            if detail["workflow_completed"]:
                rec_wf_done += 1
                counts["workflow_completed_claims"] += 1
            if detail["is_d32_completed"]:
                rec_d32 += 1
                counts["d32_inaccessible_completed_claims"] += 1
            if detail["is_e1"]:
                rec_e1 += 1
                counts["e1_no_checkable_material_claims"] += 1
            if detail["is_inconsistent_complete"]:
                counts["inconsistent_complete_claims"] += 1
            if detail["is_incomplete"]:
                counts["incomplete_claims"] += 1
            if detail["is_running"]:
                counts["running_claims"] += 1
            if detail["is_not_requested"]:
                counts["not_requested_in_scope_claims"] += 1
                counts["not_requested_claims"] += 1

            orig = detail["orig"]
            orig_discrepancies.extend(orig["discrepancies"])
            rec_orig_total += orig["total_units"]
            rec_orig_supp += orig["supported_units"]
            counts["original_citation_units_total"] += orig["total_units"]
            counts["original_citation_units_supported"] += orig["supported_units"]
            counts["original_citation_units_contradicts"] += orig[
                "contradicts_units"
            ]
            counts["original_citation_units_related_only"] += orig[
                "related_only_units"
            ]
            counts["original_citation_units_inaccessible"] += orig[
                "inaccessible_units"
            ]
            counts["original_citation_units_unattempted"] += orig[
                "unattempted_units"
            ]
            counts["original_citation_units_transient_failure"] += orig[
                "transient_failure_units"
            ]
            counts["original_citation_units_conflicted"] += orig[
                "conflicted_units"
            ]
            counts["original_citation_units_null_relation_accessible"] += orig[
                "null_rel_accessible_units"
            ]
            counts["duplicate_original_citation_resolutions_collapsed"] += orig[
                "duplicate_resolutions_collapsed"
            ]
            counts["occurrences_without_original_citations"] += orig[
                "occ_without_cit"
            ]
            if orig["all_occs_uncited"]:
                counts["claims_without_original_citations"] += 1
            if orig["any_occ_uncited"]:
                counts["claims_with_any_uncited_occurrence"] += 1

            if detail["has_supports"]:
                rec_supp += 1
                counts["supported_claims"] += 1
            if detail["has_traceable_supports"]:
                rec_trace += 1
                counts["traceable_supported_claims"] += 1
            if detail["untraceable_supported_only"]:
                counts["untraceable_supported_only_claims"] += 1
            if detail["is_uncontested_supported"]:
                rec_uncontested += 1
                counts["uncontested_supported_claims"] += 1
            if detail["is_conflict"]:
                rec_conflict += 1
                counts["conflict_claims"] += 1
            if detail["declared_conflict"]:
                counts["declared_conflict_claims"] += 1
            if detail["mixed_support_contradict"]:
                counts["mixed_support_contradict_claims"] += 1
            if detail["has_contradicts"]:
                counts["contradicts_claims"] += 1
            if detail["contradicts_only"]:
                counts["contradicts_only_claims"] += 1
            if detail["has_related_only"]:
                counts["related_only_claims"] += 1
            if detail["related_only_only"]:
                counts["related_only_only_claims"] += 1
            if detail["unsupported_only"]:
                rec_unsupp += 1
                counts["unsupported_only_claims"] += 1
            if detail["undetermined"]:
                rec_undet += 1
                counts["undetermined_claims"] += 1
            if detail["orig_supported_claim"]:
                counts["original_citation_supported_claims"] += 1
            if detail["same_round_other_supported"]:
                counts["same_round_other_supported_claims"] += 1
            if detail["same_round_other_new_supported"]:
                counts["same_round_other_new_supported_claims"] += 1

        rec_gate = sample.inventory_status != "complete"
        record_summaries.append(
            {
                "question_id": sample.question_id,
                "condition": sample.condition,
                "replicate_id": sample.replicate_id,
                "verification_id": sample.verification_id,
                "record_kind": sample.record_kind,
                "inventory_status": sample.inventory_status,
                "verification_status": sample.verification_status,
                "incomplete_reason": sample.incomplete_reason,
                "in_scope_claim_count": rec_in_scope,
                "check_workflow_completion": _ratio(
                    rec_wf_done,
                    rec_in_scope,
                    unit="target_claim",
                    gate_incomplete=rec_gate,
                ),
                "original_citation_support": _ratio(
                    rec_orig_supp,
                    rec_orig_total,
                    unit="occurrence_original_citation",
                    gate_incomplete=rec_gate,
                ),
                "content_support": _ratio(
                    rec_supp,
                    rec_in_scope,
                    unit="target_claim",
                    gate_incomplete=rec_gate,
                ),
                "traceable_content_support": _ratio(
                    rec_trace,
                    rec_in_scope,
                    unit="target_claim",
                    gate_incomplete=rec_gate,
                ),
                "uncontested_support": _ratio(
                    rec_uncontested,
                    rec_in_scope,
                    unit="target_claim",
                    gate_incomplete=rec_gate,
                ),
                "conflict_rate": _ratio(
                    rec_conflict,
                    rec_in_scope,
                    unit="target_claim",
                    gate_incomplete=rec_gate,
                ),
                "unsupported_only_count": rec_unsupp,
                "undetermined_count": rec_undet,
                "e1_no_checkable_material_count": rec_e1,
                "d32_inaccessible_completed_count": rec_d32,
                "per_claim": per_claim,
            }
        )

    supp_metrics = _compute_supplement_metrics(
        capture,
        primary_by_ver,
        gate_incomplete=gate_incomplete,
    )
    unverified_bindings = supp_metrics.pop("unverified_supplement_bindings")

    recall_ratio = _compute_human_annotation_recall(
        capture,
        total_primary_claims,
        human_missed_claims,
        gate_incomplete=gate_incomplete,
    )
    human_section = _compute_human_adjudication(capture, human, recall_ratio)

    complete_inv_samples = sum(
        1 for s in capture.samples if s.inventory_status == "complete"
    )
    primary_keys = {s.primary_sample_key for s in capture.samples}
    unmatched_keys = {
        (u.question_id, u.condition, u.replicate_id) for u in capture.unmatched
    }
    unverified_only_keys = {
        u.primary_sample_key for u in capture.unverified
    } - primary_keys - unmatched_keys
    expected_slot_count = len(
        primary_keys | unmatched_keys | unverified_only_keys
    )

    reason_codes = sorted(
        {
            *(item.reason_code for item in capture.conflicts),
            *(item.reason_code for item in capture.unknown),
            *(item.reason_code for item in capture.rejected_supplements),
            *(item.reason_code for item in capture.unmatched),
        }
    )
    verification_complete = (
        input_complete
        and incomplete_ver_records == 0
        and all(s.incomplete_reason is None for s in capture.samples)
        and counts["e1_no_checkable_material_claims"] == 0
        and counts["inconsistent_complete_claims"] == 0
        and counts["incomplete_claims"] == 0
        and counts["running_claims"] == 0
        and counts["not_requested_in_scope_claims"] == 0
    )
    if not input_complete:
        reporting_mode = "known_scope_only"
    elif total_primary_claims == 0:
        reporting_mode = "empty_scope"
    else:
        reporting_mode = "complete_scope"

    recheck_records = [
        {
            "question_id": rec.question_id,
            "condition": rec.condition,
            "replicate_id": rec.replicate_id,
            "verification_id": rec.verification_id,
            "parent_verification_id": rec.parent_verification_id,
            "inventory_status": rec.inventory_status,
            "verification_status": rec.verification_status,
            "claim_count": rec.claim_count,
            "row_count": rec.row_count,
        }
        for rec in capture.rechecks
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "rule_version": RULE_VERSION,
        "scope": {
            "input_complete": input_complete,
            "extraction_complete": input_complete,
            "verification_complete": verification_complete,
            "reporting_mode": reporting_mode,
            "primary_record_count": len(capture.samples),
            "in_scope_claim_count": counts["in_scope_claims"],
            "out_of_scope_claim_count": counts["out_of_scope_claims"],
            "not_requested_claim_count": counts["not_requested_claims"],
            "total_primary_claim_count": total_primary_claims,
            "unverified_record_count": len(capture.unverified),
            "supplement_record_count": len(capture.supplements),
            "recheck_record_count": len(capture.rechecks),
            "archived_record_count": len(capture.archived),
            "rejected_supplement_count": len(capture.rejected_supplements),
            "conflict_count": len(capture.conflicts),
            "unknown_record_count": len(capture.unknown),
            "unmatched_slot_count": len(capture.unmatched),
            "record_identities": record_identities,
        },
        "gaps": {
            "unverified_record_count": len(capture.unverified),
            "conflict_count": len(capture.conflicts),
            "unknown_record_count": len(capture.unknown),
            "unmatched_slot_count": len(capture.unmatched),
            "rejected_supplement_count": len(capture.rejected_supplements),
            "unverified_supplement_binding_count": len(unverified_bindings),
            "incomplete_inventory_record_count": incomplete_inv_records,
            "incomplete_verification_record_count": incomplete_ver_records,
            "e1_no_checkable_material_claim_count": counts[
                "e1_no_checkable_material_claims"
            ],
            "inconsistent_complete_claim_count": counts[
                "inconsistent_complete_claims"
            ],
            "incomplete_claim_count": counts["incomplete_claims"],
            "running_claim_count": counts["running_claims"],
            "not_requested_in_scope_claim_count": counts[
                "not_requested_in_scope_claims"
            ],
            "inaccessible_original_citation_count": counts[
                "original_citation_units_inaccessible"
            ],
            "unattempted_original_citation_count": counts[
                "original_citation_units_unattempted"
            ],
            "transient_failure_original_citation_count": counts[
                "original_citation_units_transient_failure"
            ],
            "conflicting_original_citation_count": counts[
                "original_citation_units_conflicted"
            ],
            "original_citation_discrepancy_count": len(orig_discrepancies),
            "untraceable_supported_only_claim_count": counts[
                "untraceable_supported_only_claims"
            ],
            "claims_without_original_citations_count": counts[
                "claims_without_original_citations"
            ],
            "occurrences_without_original_citations_count": counts[
                "occurrences_without_original_citations"
            ],
            "claims_with_any_uncited_occurrence_count": counts[
                "claims_with_any_uncited_occurrence"
            ],
            "duplicate_parent_evidence_row_count": supp_metrics[
                "duplicate_parent_evidence_row_count"
            ],
            "unpaired_supplement_claim_count": supp_metrics[
                "unpaired_claim_count"
            ],
            "duplicate_supplement_binding_count": supp_metrics[
                "duplicate_supplement_binding_count"
            ],
            "reason_codes": reason_codes,
            "details": {
                "unverified_slots": [
                    {
                        "question_id": u.question_id,
                        "condition": u.condition,
                        "replicate_id": u.replicate_id,
                        "reason": u.incomplete_reason,
                    }
                    for u in capture.unverified
                ],
                "unmatched_slots": [u.to_dict() for u in capture.unmatched],
                "conflict_records": [c.to_dict() for c in capture.conflicts],
                "unknown_records": [u.to_dict() for u in capture.unknown],
                "rejected_supplements": [
                    r.to_dict() for r in capture.rejected_supplements
                ],
                "unverified_supplement_bindings": unverified_bindings,
                "original_citation_discrepancies": orig_discrepancies,
            },
        },
        "extraction_processing_completeness": {
            "records_with_complete_inventory": _ratio(
                complete_inv_samples,
                len(capture.samples),
                unit="primary_record",
            ),
            "primary_capture_coverage": _ratio(
                len(capture.samples),
                expected_slot_count,
                unit="registered_slot",
            ),
            "semantic_recall_claimed": False,
            "note": (
                "Inventory traversal completeness does not prove semantic "
                "recall; an independent human missed-claim inventory is required."
            ),
        },
        "human_annotation_recall": recall_ratio,
        "machine_metrics": {
            "check_workflow_completion": _ratio(
                counts["workflow_completed_claims"],
                counts["in_scope_claims"],
                unit="target_claim",
                gate_incomplete=gate_incomplete,
            ),
            "original_citation_support": _ratio(
                counts["original_citation_units_supported"],
                counts["original_citation_units_total"],
                unit="occurrence_original_citation",
                gate_incomplete=gate_incomplete,
            ),
            "content_support": _ratio(
                counts["supported_claims"],
                counts["in_scope_claims"],
                unit="target_claim",
                gate_incomplete=gate_incomplete,
            ),
            "traceable_content_support": _ratio(
                counts["traceable_supported_claims"],
                counts["in_scope_claims"],
                unit="target_claim",
                gate_incomplete=gate_incomplete,
            ),
            "traceable_among_supported": _ratio(
                counts["traceable_supported_claims"],
                counts["supported_claims"],
                unit="supported_claim",
                gate_incomplete=gate_incomplete,
            ),
            "uncontested_support": _ratio(
                counts["uncontested_supported_claims"],
                counts["in_scope_claims"],
                unit="target_claim",
                gate_incomplete=gate_incomplete,
            ),
            "conflict_rate": _ratio(
                counts["conflict_claims"],
                counts["in_scope_claims"],
                unit="target_claim",
                gate_incomplete=gate_incomplete,
            ),
            "original_citation_supported_claim_rate": _ratio(
                counts["original_citation_supported_claims"],
                counts["in_scope_claims"],
                unit="target_claim",
                gate_incomplete=gate_incomplete,
            ),
            "same_round_other_supported_claim_rate": _ratio(
                counts["same_round_other_supported_claims"],
                counts["in_scope_claims"],
                unit="target_claim",
                gate_incomplete=gate_incomplete,
            ),
            "counts": counts,
            "source_scopes_separate": True,
            "initial_records_unchanged_by_supplements_or_human": True,
        },
        "supplement_metrics": supp_metrics,
        "recheck_metrics": {
            "recheck_record_count": len(capture.rechecks),
            "records": recheck_records,
        },
        "human_adjudication": human_section,
        "records": record_summaries,
    }


def build_record_summary_rows(
    summary: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Flatten per-record C3 v2 summary metrics for deterministic TSV export."""
    rows: list[dict[str, Any]] = []
    for rec in summary.get("records", ()):
        wf = rec["check_workflow_completion"]
        orig = rec["original_citation_support"]
        supp = rec["content_support"]
        trace = rec["traceable_content_support"]
        unc = rec["uncontested_support"]
        conf = rec["conflict_rate"]
        rows.append(
            {
                "question_id": rec["question_id"],
                "condition": rec["condition"],
                "replicate_id": rec["replicate_id"],
                "verification_id": rec["verification_id"] or "",
                "record_kind": rec["record_kind"] or "",
                "inventory_status": rec["inventory_status"],
                "verification_status": rec["verification_status"],
                "in_scope_claim_count": rec["in_scope_claim_count"],
                "workflow_completed_n": wf["numerator"],
                "workflow_completion_denom": wf["denominator"],
                "workflow_completion_rate": (
                    "" if wf["rate"] is None else wf["rate"]
                ),
                "workflow_completion_display": wf["display"],
                "original_citation_supported_n": orig["numerator"],
                "original_citation_denom": orig["denominator"],
                "original_citation_rate": (
                    "" if orig["rate"] is None else orig["rate"]
                ),
                "original_citation_display": orig["display"],
                "content_supported_n": supp["numerator"],
                "traceable_supported_n": trace["numerator"],
                "uncontested_supported_n": unc["numerator"],
                "conflict_n": conf["numerator"],
                "unsupported_only_n": rec["unsupported_only_count"],
                "undetermined_n": rec["undetermined_count"],
                "e1_no_checkable_material_n": rec[
                    "e1_no_checkable_material_count"
                ],
                "d32_inaccessible_completed_n": rec[
                    "d32_inaccessible_completed_count"
                ],
            }
        )
    return rows


if __name__ == "__main__":
    raise SystemExit(0)
