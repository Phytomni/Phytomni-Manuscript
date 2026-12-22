"""Adversarial and functional tests for C3 v2 two-stage blind adjudication."""

from __future__ import annotations

import ast
import copy
import csv
import dataclasses
import json
from pathlib import Path
import stat
import subprocess
import sys
from typing import Any, cast

import pytest

from scripts import audit_common
from scripts import c3_capture
from scripts import claim_verification as cv

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_EXE = sys.executable


def _make_private_dir(base: Path, name: str = "private_keys") -> Path:
    path = base / name
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def _sha_text(text: str) -> str:
    return audit_common.sha256_bytes(text.encode("utf-8"))


def _make_sample_record(
    *,
    question_id: str = "Q-100",
    condition: str = "cond-A",
    replicate_id: str = "rep-1",
    verification_id: str = "ver-001",
    claims: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    material_summary: list[dict[str, Any]] | None = None,
    answer_id: str = "ans-001",
    answer_text: str = "Sample answer text.",
    verification_status: str = "complete",
    incomplete_reason: str | None = None,
    extra_sample_meta: dict[str, Any] | None = None,
) -> c3_capture.CapturedRecord:
    ans_sha = _sha_text(answer_text)
    ident: dict[str, Any] = {
        "kind": "non_v2",
        "answer_id": answer_id,
        "answer_sha256": ans_sha,
    }
    mats = tuple(material_summary or [])
    body_digest = audit_common.canonical_json_digest(
        {
            "answer_identity": ident,
            "verification_id": verification_id,
            "claim_inventory": claims,
            "claim_evidence": evidence,
            "material_summary": list(mats),
            "extra": extra_sample_meta,
        }
    )
    return c3_capture.CapturedRecord(
        question_id=question_id,
        condition=condition,
        replicate_id=replicate_id,
        answer_identity=ident,
        identity_key=("non_v2", answer_id),
        answer_sha256=ans_sha,
        verification_id=verification_id,
        record_kind="initial",
        parent_verification_id=None,
        bundle_state="present" if (claims or evidence) else "empty",
        inventory_status="complete",
        verification_status=verification_status,
        incomplete_reason=incomplete_reason,
        claim_count=len(claims),
        row_count=len(evidence),
        content_sha256=body_digest,
        reconstructed_digest=body_digest,
        provenances=("stream",),
        batch_ids=("batch-001",),
        claims=tuple(claims),
        evidence=tuple(evidence),
        scope_summary="All key claims.",
        material_summary=mats,
        primary_sample_key=(question_id, condition, replicate_id),
        is_primary=True,
        role="primary",
        status="paired",
        digest_verified=True,
        parent_bindings_verified=False,
    )


def _make_supplement_record(
    *,
    question_id: str = "Q-100",
    condition: str = "cond-A",
    replicate_id: str = "rep-1",
    verification_id: str = "ver-supp-001",
    parent_verification_id: str = "ver-001",
    parent_claim_id: str = "claim-1",
    selected_occurrence_ids: list[str] | None = None,
    answer_id: str = "ans-001",
    answer_text: str = "Sample answer text.",
    evidence: list[dict[str, Any]],
    material_summary: list[dict[str, Any]] | None = None,
) -> c3_capture.CapturedRecord:
    ans_sha = _sha_text(answer_text)
    ident: dict[str, Any] = {
        "kind": "non_v2",
        "answer_id": answer_id,
        "answer_sha256": ans_sha,
    }
    claim_obj = {
        "claim_id": f"supp-{parent_claim_id}",
        "text": "OsSYN1 promotes elongation.",
        "qualifiers": ["drought"],
        "in_target_scope": True,
        "scope_status": "in_scope",
        "check_status": "complete",
        "has_conflict": False,
        "incomplete_reason": None,
        "parent_binding": {
            "parent_claim_id": parent_claim_id,
            "selected_occurrence_ids": selected_occurrence_ids or ["occ-1"],
            "answer_sha256": ans_sha,
        },
        "occurrences": [
            {
                "occurrence_id": "supp-occ-1",
                "quote": "OsSYN1 promotes elongation [1].",
                "context": "OsSYN1 promotes elongation [1].",
                "start": 0,
                "end": 31,
                "section_id": "sec-results",
                "candidate_locators": [],
                "original_citations": [],
            }
        ],
    }
    mats = tuple(material_summary or [])
    body_digest = audit_common.canonical_json_digest(
        {
            "answer_identity": ident,
            "verification_id": verification_id,
            "parent_verification_id": parent_verification_id,
            "claim_inventory": [claim_obj],
            "claim_evidence": evidence,
            "material_summary": list(mats),
        }
    )
    return c3_capture.CapturedRecord(
        question_id=question_id,
        condition=condition,
        replicate_id=replicate_id,
        answer_identity=ident,
        identity_key=("non_v2", answer_id),
        answer_sha256=ans_sha,
        verification_id=verification_id,
        record_kind="supplement",
        parent_verification_id=parent_verification_id,
        bundle_state="present",
        inventory_status="complete",
        verification_status="complete",
        incomplete_reason=None,
        claim_count=1,
        row_count=len(evidence),
        content_sha256=body_digest,
        reconstructed_digest=body_digest,
        provenances=("stream",),
        batch_ids=("batch-001",),
        claims=(claim_obj,),
        evidence=tuple(evidence),
        scope_summary="Supplement check.",
        material_summary=mats,
        primary_sample_key=(question_id, condition, replicate_id),
        is_primary=False,
        role="supplement",
        status="paired",
        digest_verified=True,
        parent_bindings_verified=True,
    )


def _make_capture(
    samples: list[c3_capture.CapturedRecord],
    *,
    supplements: list[c3_capture.CapturedRecord] | None = None,
    rejected_supplements: list[c3_capture.QuarantinedRecord] | None = None,
) -> c3_capture.CaptureResult:
    return c3_capture.CaptureResult(
        samples=tuple(samples),
        unverified=(),
        supplements=tuple(supplements or ()),
        rechecks=(),
        archived=(),
        unknown=(),
        conflicts=(),
        rejected_supplements=tuple(rejected_supplements or ()),
        unmatched=(),
    )


def _full_doc_fixture() -> tuple[str, str]:
    # Build > 320 Unicode code points containing CJK/emoji so code-point
    # boundaries differ from UTF-8 byte lengths.
    prefix = "🌾水稻实验表明OsSYN1在干旱条件下促进茎秆伸长。"
    pad_needed = 280 - len(prefix)
    assert pad_needed > 0
    first_280 = prefix + ("稳" * pad_needed)
    assert len(first_280) == 280
    negation_tail = "NOT observed in replicate trials; 否定：该效应在重复实验中未成立。"
    full_text = first_280 + negation_tail
    assert len(full_text) > 310
    assert full_text[280:283] == "NOT"
    return first_280, full_text


def _standard_capture() -> c3_capture.CaptureResult:
    sample = _make_sample_record(
        claims=[
            {
                "claim_id": "claim-1",
                "text": "OsSYN1 promotes elongation.",
                "qualifiers": ["drought"],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": True,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-1",
                        "quote": "OsSYN1 promotes elongation [1].",
                        "context": "Abstract: OsSYN1 promotes elongation [1].",
                        "start": 10,
                        "end": 41,
                        "section_id": "sec-abs",
                        "candidate_locators": [],
                        "original_citations": [
                            {
                                "citation_ref": "[1]",
                                "doc_id": "doc-orig-1",
                                "version": "v1",
                                "version_source": "upstream",
                                "version_byte_length": None,
                                "accessibility": "accessible",
                                "inaccessible_reason": None,
                                "relation": "supports",
                            }
                        ],
                    },
                    {
                        "occurrence_id": "occ-2",
                        "quote": "OsSYN1 promotes elongation [2].",
                        "context": "Results: OsSYN1 promotes elongation [2].",
                        "start": 9,
                        "end": 40,
                        "section_id": "sec-res",
                        "candidate_locators": [],
                        "original_citations": [
                            {
                                "citation_ref": "[2]",
                                "doc_id": "doc-orig-2",
                                "version": "v1",
                                "version_source": "upstream",
                                "version_byte_length": None,
                                "accessibility": "accessible",
                                "inaccessible_reason": None,
                                "relation": "related_only",
                            }
                        ],
                    },
                ],
            },
            {
                "claim_id": "claim-2",
                "text": "OsSYN1 binds OsSYN9 directly.",
                "qualifiers": [],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-3",
                        "quote": "OsSYN1 binds OsSYN9 directly.",
                        "context": "Note: OsSYN1 binds OsSYN9 directly.",
                        "start": 6,
                        "end": 35,
                        "section_id": "sec-notes",
                        "candidate_locators": [],
                        "original_citations": [],
                    }
                ],
            },
        ],
        evidence=[
            {
                "claim_id": "claim-1",
                "text": "OsSYN1 promotes elongation.",
                "doc_id": "doc-orig-1",
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "sec1#p1",
                "relation": "supports",
                "snippet": "Short snippet only.",
                "doc_title": "Original Paper One",
                "verification_origin": "auto_suggested",
                "associations": [
                    {"occurrence_id": "occ-1", "source_scope": "original_citation"}
                ],
            },
            {
                "claim_id": "claim-1",
                "text": "OsSYN1 promotes elongation.",
                "doc_id": "doc-other-3",
                "version": "v2",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "sec3#p4",
                "relation": "contradicts",
                "snippet": "Contradictory finding snippet.",
                "doc_title": "Other Same Round Paper",
                "verification_origin": "human_verified",
                "associations": [
                    {"occurrence_id": "occ-1", "source_scope": "same_round_other"}
                ],
            },
            {
                "claim_id": "claim-2",
                "text": "OsSYN1 binds OsSYN9 directly.",
                "doc_id": None,
                "version": None,
                "version_source": None,
                "version_byte_length": None,
                "locator": None,
                "relation": "unsupported",
                "snippet": None,
                "doc_title": None,
                "verification_origin": "auto_suggested",
                "associations": [
                    {"occurrence_id": "occ-3", "source_scope": "same_round_other"}
                ],
            },
        ],
        material_summary=[
            {
                "doc_id": "doc-orig-1",
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "material_type": "paper",
                "source_channels": ["retrieval"],
                "acquisition_scope": "full_text",
            },
            {
                "doc_id": "doc-orig-2",
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "material_type": "paper",
                "source_channels": ["retrieval"],
                "acquisition_scope": "full_text",
            },
            {
                "doc_id": "doc-other-3",
                "version": "v2",
                "version_source": "upstream",
                "version_byte_length": None,
                "material_type": "preprint",
                "source_channels": ["retrieval"],
                "acquisition_scope": "full_text",
            },
        ],
    )
    supp = _make_supplement_record(
        evidence=[
            {
                "claim_id": "supp-claim-1",
                "text": "OsSYN1 promotes elongation.",
                "doc_id": "doc-supp-9",
                "version": "v3",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "sec2#p9",
                "relation": "supports",
                "snippet": "Supplement snippet.",
                "doc_title": "Supplement Paper Nine",
                "verification_origin": "auto_suggested",
                "associations": [
                    {"occurrence_id": "supp-occ-1", "source_scope": "supplement"}
                ],
            }
        ],
        material_summary=[
            {
                "doc_id": "doc-supp-9",
                "version": "v3",
                "version_source": "upstream",
                "version_byte_length": None,
                "material_type": "paper",
                "source_channels": ["supplement"],
                "acquisition_scope": "full_text",
            }
        ],
    )
    return _make_capture([sample], supplements=[supp])


def _read_all_text_under(directory: Path) -> tuple[str, list[str]]:
    rel_paths: list[str] = []
    chunks: list[str] = []
    for path in sorted(directory.rglob("*")):
        rel_paths.append(str(path.relative_to(directory)))
        if path.is_file():
            chunks.append(path.read_text(encoding="utf-8"))
    return "\n".join(chunks), rel_paths


def test_no_hint_before_lock(tmp_path: Path) -> None:
    from scripts import c3_blind

    sentinels = {
        "relation_orig": "LEAK_SENTINEL_REL_ORIG_991",
        "relation_row": "LEAK_SENTINEL_REL_ROW_992",
        "status_check": "LEAK_SENTINEL_CHECK_STATUS_993",
        "status_ver": "LEAK_SENTINEL_VER_STATUS_994",
        "inacc_reason": "LEAK_SENTINEL_INACC_REASON_995",
        "inc_reason": "LEAK_SENTINEL_INC_REASON_996",
        "doc_id": "LEAK_SENTINEL_DOC_ID_997",
        "doc_title": "LEAK_SENTINEL_DOC_TITLE_998",
        "locator": "LEAK_SENTINEL_LOCATOR_999",
        "url": "https://leak-sentinel-url-1000.example/paper.pdf",
        "filename": "LEAK_SENTINEL_FILENAME_1001.pdf",
        "hidden_col": "LEAK_SENTINEL_HIDDEN_COL_1002",
        "question_id": "LEAK_SENTINEL_QID_1003",
        "condition": "LEAK_SENTINEL_COND_1004",
        "claim_id": "LEAK_SENTINEL_CLAIM_ID_1005",
        "occ_id": "LEAK_SENTINEL_OCC_ID_1006",
        "origin": "LEAK_SENTINEL_ORIGIN_1007",
        "scope": "LEAK_SENTINEL_SCOPE_1008",
        "ver_id": "LEAK_SENTINEL_VER_ID_1009",
        "cit_ref": "LEAK_SENTINEL_CIT_REF_1010",
        "snippet": "LEAK_SENTINEL_SNIPPET_1011",
    }
    sample = _make_sample_record(
        question_id=sentinels["question_id"],
        condition=sentinels["condition"],
        verification_id=sentinels["ver_id"],
        verification_status=sentinels["status_ver"],
        incomplete_reason=sentinels["inc_reason"],
        extra_sample_meta={"hidden_col": sentinels["hidden_col"], "link": sentinels["url"]},
        claims=[
            {
                "claim_id": sentinels["claim_id"],
                "text": "Neutral claim alpha.",
                "qualifiers": ["drought"],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": sentinels["status_check"],
                "has_conflict": True,
                "incomplete_reason": sentinels["inc_reason"],
                "hidden_extra": sentinels["hidden_col"],
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": sentinels["occ_id"],
                        "quote": "Neutral claim alpha.",
                        "context": "Context around alpha.",
                        "start": 0,
                        "end": 20,
                        "section_id": sentinels["filename"],
                        "hidden_link": sentinels["url"],
                        "candidate_locators": [],
                        "original_citations": [
                            {
                                "citation_ref": sentinels["cit_ref"],
                                "doc_id": sentinels["doc_id"],
                                "version": "v1",
                                "version_source": "upstream",
                                "version_byte_length": None,
                                "accessibility": "inaccessible",
                                "inaccessible_reason": sentinels["inacc_reason"],
                                "relation": sentinels["relation_orig"],
                                "url": sentinels["url"],
                                "filename": sentinels["filename"],
                            }
                        ],
                    }
                ],
            }
        ],
        evidence=[
            {
                "claim_id": sentinels["claim_id"],
                "text": "Neutral claim alpha.",
                "doc_id": sentinels["doc_id"],
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": sentinels["locator"],
                "relation": sentinels["relation_row"],
                "snippet": sentinels["snippet"],
                "doc_title": sentinels["doc_title"],
                "verification_origin": sentinels["origin"],
                "source_url": sentinels["url"],
                "hidden_col": sentinels["hidden_col"],
                "associations": [
                    {"occurrence_id": sentinels["occ_id"], "source_scope": sentinels["scope"]}
                ],
            }
        ],
        material_summary=[
            {
                "doc_id": sentinels["doc_id"],
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "material_type": "paper",
                "source_channels": ["retrieval"],
                "acquisition_scope": "full_text",
            }
        ],
    )
    capture = _make_capture([sample])
    private_dir = _make_private_dir(tmp_path)
    out_r1 = tmp_path / "r1_out"
    map_r1 = private_dir / "r1_map.json"
    seats = c3_blind.SeatAssignment(seat_a="R-A", seat_b="R-B", seat_tie="R-T")

    pkg1 = c3_blind.build_original_sheet(
        capture,
        output_dir=out_r1,
        secret_mapping_path=map_r1,
        default_seats=seats,
        context_reader=lambda doc_id, ver, src: c3_blind.AuthorizedContext(
            doc_id=doc_id,
            version=ver,
            version_source=src,
            content="Clean authorized full text without identifiers.",
            acquisition_scope="full_text",
            authorized=True,
            is_complete_context=True,
        ),
    )

    assert not (out_r1 / "round2_fact").exists()
    all_text, rel_paths = _read_all_text_under(out_r1)
    combined = all_text + "\n" + "\n".join(rel_paths)
    for label, sentinel in sentinels.items():
        assert sentinel not in combined, f"Leaked {label} sentinel: {sentinel}"

    # Ensure zero evidence_status or legacy/machine/link columns exist.
    sheet_data = json.loads(pkg1.sheet_json_path.read_text(encoding="utf-8"))
    assert set(sheet_data.keys()) == {"round", "sheet_id", "item_count", "items"}
    assert "evidence_status" not in all_text
    assert "source_scope" not in all_text
    assert "verification_origin" not in all_text
    assert "inaccessible_reason" not in all_text
    assert "has_conflict" not in all_text
    assert str(map_r1) not in all_text

    with pkg1.sheet_tsv_path.open("r", encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh, delimiter="\t"))
    assert tuple(header) == c3_blind.ROUND1_SHEET_COLUMNS
    assert "evidence_status" not in header
    assert "relation" not in header
    assert "doc_id" not in header
    assert "url" not in header
    assert "link" not in header

    # Secret mapping permissions and out-of-repo check.
    assert stat.S_IMODE(map_r1.stat().st_mode) == 0o600
    assert stat.S_IMODE(private_dir.stat().st_mode) == 0o700

    # Lock Round 1 and open Round 2: verify zero sentinels and zero Round 1 leakage.
    r1_subs = [
        c3_blind.RoundSubmission(
            blind_id=item["blind_id"],
            material_blind_id=mat["material_blind_id"],
            reviewer_id=rev,
            accessibility="accessible",
            citation_relation="related_only",
            reason="",
            notes=f"R1_VERDICT_LEAK_{rev}",
        )
        for item in sheet_data["items"]
        for mat in item["materials"]
        for rev in ("R-A", "R-B")
    ]
    lock1 = c3_blind.lock_round(
        pkg1,
        submissions=r1_subs,
        tie_breakers=(),
        approval_record={
            "approver_id": "CHAIR-1",
            "approved_at": "2026-12-22T00:00:00Z",
            "approval_scope": "original_citation",
            "batch_digest": pkg1.batch_digest,
            "sheet_digest": pkg1.sheet_digest,
        },
        capture=capture,
        lock_path=private_dir / "r1_lock.json",
    )

    out_r2 = tmp_path / "r2_out"
    map_r2 = private_dir / "r2_map.json"
    pkg2 = c3_blind.open_fact_round(
        lock1,
        capture,
        round1_mapping_path=map_r1,
        round1_sheet_path=pkg1.sheet_json_path,
        output_dir=out_r2,
        secret_mapping_path=map_r2,
        default_seats=seats,
        context_reader=lambda doc_id, ver, src: c3_blind.AuthorizedContext(
            doc_id=doc_id,
            version=ver,
            version_source=src,
            content="Clean authorized full text for fact round.",
            acquisition_scope="full_text",
            authorized=True,
            is_complete_context=True,
        ),
    )

    r2_text, r2_paths = _read_all_text_under(out_r2)
    r2_combined = r2_text + "\n" + "\n".join(r2_paths)
    for label, sentinel in sentinels.items():
        assert sentinel not in r2_combined, f"Round 2 leaked {label} sentinel"
    assert "R1_VERDICT_LEAK_R-A" not in r2_combined
    assert "R1_VERDICT_LEAK_R-B" not in r2_combined
    assert pkg1.sheet_id not in r2_combined
    assert str(map_r1) not in r2_combined
    assert str(map_r2) not in r2_combined
    assert "evidence_status" not in r2_combined
    assert "source_scope" not in r2_combined
    assert "verification_origin" not in r2_combined

    r2_sheet = json.loads(pkg2.sheet_json_path.read_text(encoding="utf-8"))
    r1_ids = {item["blind_id"] for item in sheet_data["items"]} | {
        mat["material_blind_id"]
        for item in sheet_data["items"]
        for mat in item["materials"]
    }
    r2_ids = {item["blind_id"] for item in r2_sheet["items"]} | {
        mat["material_blind_id"]
        for item in r2_sheet["items"]
        for mat in item["materials"]
    }
    assert r1_ids.isdisjoint(r2_ids)
    with pkg2.sheet_tsv_path.open("r", encoding="utf-8", newline="") as fh:
        r2_header = next(csv.reader(fh, delimiter="\t"))
    assert tuple(r2_header) == c3_blind.ROUND2_SHEET_COLUMNS
    assert "factual_correctness" in r2_header
    assert "interpretation_valid" in r2_header


def test_cross_occurrence_and_supplement_exposure_blocked_for_all_seats(
    tmp_path: Path,
) -> None:
    from scripts import c3_blind

    capture = _standard_capture()
    private_dir = _make_private_dir(tmp_path)
    sample = capture.samples[0]
    k_occ1 = c3_blind.round1_item_key(sample, "claim-1", "occ-1")
    k_occ2 = c3_blind.round1_item_key(sample, "claim-1", "occ-2")
    k_occ3 = c3_blind.round1_item_key(sample, "claim-2", "occ-3")

    # Same reviewer assigned to both occ-1 (sees doc-orig-1) and occ-2 (sees doc-orig-2):
    # cross-occurrence exposure MUST be refused.
    shared_assignments = {
        k_occ1: c3_blind.SeatAssignment("A1", "B1", "T1"),
        k_occ2: c3_blind.SeatAssignment("A1", "B2", "T2"),
        k_occ3: c3_blind.SeatAssignment("A3", "B3", "T3"),
    }
    with pytest.raises(c3_blind.ExposureConflictError):
        c3_blind.build_original_sheet(
            capture,
            output_dir=tmp_path / "cross_occ",
            secret_mapping_path=private_dir / "cross_occ_map.json",
            assignments=shared_assignments,
        )

    # Third-seat tie-breaker already saw supplement material -> MUST be refused.
    supp_ref = c3_blind.DocVersionRef("doc-supp-9", "v3", "upstream")
    tie_profile = c3_blind.ReviewerProfile(
        reviewer_id="T-EXPOSED",
        seen_doc_versions=frozenset({supp_ref}),
    )
    pool_bad = [
        c3_blind.ReviewerProfile("A1"),
        c3_blind.ReviewerProfile("B1"),
        tie_profile,
    ]
    with pytest.raises(c3_blind.ExposureConflictError):
        c3_blind.build_original_sheet(
            capture,
            output_dir=tmp_path / "tie_exposed",
            secret_mapping_path=private_dir / "tie_exposed_map.json",
            assignments={
                k_occ1: c3_blind.SeatAssignment("A1", "B1", "T-EXPOSED"),
                k_occ2: c3_blind.SeatAssignment("A2", "B2", "T2"),
                k_occ3: c3_blind.SeatAssignment("A3", "B3", "T3"),
            },
            reviewer_profiles=pool_bad,
        )

    # Visible (not just seen) extra same_round_other doc version -> MUST be refused.
    other_ref = c3_blind.DocVersionRef("doc-other-3", "v2", "upstream")
    with pytest.raises(c3_blind.ExposureConflictError):
        c3_blind.build_original_sheet(
            capture,
            output_dir=tmp_path / "visible_extra",
            secret_mapping_path=private_dir / "visible_extra_map.json",
            assignments={
                k_occ1: c3_blind.SeatAssignment("A1", "B-VIS", "T1"),
                k_occ2: c3_blind.SeatAssignment("A2", "B2", "T2"),
                k_occ3: c3_blind.SeatAssignment("A3", "B3", "T3"),
            },
            reviewer_profiles=[
                c3_blind.ReviewerProfile(
                    reviewer_id="B-VIS",
                    visible_doc_versions=frozenset({other_ref}),
                )
            ],
        )

    # Reviewer pool skips exposed reviewer and picks conflict-free seats across occurrences.
    clean_pool = [
        c3_blind.ReviewerProfile("EXP-SUPP", seen_doc_versions=frozenset({supp_ref})),
        c3_blind.ReviewerProfile("EXP-OTHER", visible_doc_versions=frozenset({other_ref})),
    ] + [c3_blind.ReviewerProfile(f"CLEAN-{idx}") for idx in range(1, 10)]

    pkg = c3_blind.build_original_sheet(
        capture,
        output_dir=tmp_path / "pool_ok",
        secret_mapping_path=private_dir / "pool_ok_map.json",
        reviewer_pool=clean_pool,
    )
    mapping = json.loads((private_dir / "pool_ok_map.json").read_text(encoding="utf-8"))
    assigned_all = {
        seat
        for item in mapping["items"]
        for seat in (item["seat_a"], item["seat_b"], item["seat_tie"])
    }
    assert "EXP-SUPP" not in assigned_all
    assert "EXP-OTHER" not in assigned_all
    assert pkg.item_count == 3


def test_full_context_preserves_281st_codepoint_and_snippet_only_is_unjudgeable(
    tmp_path: Path,
) -> None:
    from scripts import c3_blind

    first_280, full_text = _full_doc_fixture()
    sample = _make_sample_record(
        claims=[
            {
                "claim_id": "claim-full",
                "text": "OsSYN1 increases elongation.",
                "qualifiers": [],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-full",
                        "quote": "OsSYN1 increases elongation [1].",
                        "context": "OsSYN1 increases elongation [1].",
                        "start": 0,
                        "end": 32,
                        "section_id": "sec-1",
                        "candidate_locators": [],
                        "original_citations": [
                            {
                                "citation_ref": "[1]",
                                "doc_id": "doc-neg-281",
                                "version": "v1",
                                "version_source": "upstream",
                                "version_byte_length": None,
                                "accessibility": "accessible",
                                "inaccessible_reason": None,
                                "relation": "contradicts",
                            }
                        ],
                    }
                ],
            },
            {
                "claim_id": "claim-snip",
                "text": "OsSYN1 works in roots.",
                "qualifiers": [],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-snip",
                        "quote": "OsSYN1 works in roots [2].",
                        "context": "OsSYN1 works in roots [2].",
                        "start": 0,
                        "end": 26,
                        "section_id": "sec-2",
                        "candidate_locators": [],
                        "original_citations": [
                            {
                                "citation_ref": "[2]",
                                "doc_id": "doc-snip-only",
                                "version": "v1",
                                "version_source": "upstream",
                                "version_byte_length": None,
                                "accessibility": "accessible",
                                "inaccessible_reason": None,
                                "relation": "supports",
                            }
                        ],
                    }
                ],
            },
        ],
        evidence=[
            {
                "claim_id": "claim-full",
                "text": "OsSYN1 increases elongation.",
                "doc_id": "doc-neg-281",
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "sec1#p1",
                "relation": "contradicts",
                "snippet": first_280,
                "doc_title": "Negation At 281",
                "verification_origin": "auto_suggested",
                "associations": [
                    {"occurrence_id": "occ-full", "source_scope": "original_citation"}
                ],
            },
            {
                "claim_id": "claim-snip",
                "text": "OsSYN1 works in roots.",
                "doc_id": "doc-snip-only",
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "sec2#p1",
                "relation": "supports",
                "snippet": first_280,
                "doc_title": "Snippet Only Doc",
                "verification_origin": "auto_suggested",
                "associations": [
                    {"occurrence_id": "occ-snip", "source_scope": "original_citation"}
                ],
            },
        ],
    )
    capture = _make_capture([sample])
    private_dir = _make_private_dir(tmp_path)
    k_full = c3_blind.round1_item_key(sample, "claim-full", "occ-full")
    k_snip = c3_blind.round1_item_key(sample, "claim-snip", "occ-snip")

    def reader(
        doc_id: str, version: str | None, src: str | None
    ) -> Any:
        if doc_id == "doc-neg-281":
            return c3_blind.AuthorizedContext(
                doc_id=doc_id,
                version=version,
                version_source=src,
                content=full_text,
                acquisition_scope="full_text",
                authorized=True,
                is_complete_context=True,
            )
        # Only a 280-code-point excerpt is available for doc-snip-only.
        return c3_blind.AuthorizedContext(
            doc_id=doc_id,
            version=version,
            version_source=src,
            content=first_280,
            acquisition_scope="excerpt",
            authorized=True,
            is_complete_context=False,
        )

    pkg1 = c3_blind.build_original_sheet(
        capture,
        output_dir=tmp_path / "r1",
        secret_mapping_path=private_dir / "r1_map.json",
        assignments={
            k_full: c3_blind.SeatAssignment("A1", "B1", "T1"),
            k_snip: c3_blind.SeatAssignment("A2", "B2", "T2"),
        },
        context_reader=reader,
    )
    sheet = json.loads(pkg1.sheet_json_path.read_text(encoding="utf-8"))
    by_stmt = {item["statement_text"]: item for item in sheet["items"]}

    full_mat = by_stmt["OsSYN1 increases elongation."]["materials"][0]
    assert full_mat["context_status"] == "sufficient"
    assert len(full_mat["full_context"]) > 280
    assert full_mat["full_context"][280:283] == "NOT"
    assert "否定：该效应在重复实验中未成立。" in full_mat["full_context"]

    snip_mat = by_stmt["OsSYN1 works in roots."]["materials"][0]
    assert snip_mat["context_status"] == "insufficient_context"
    assert snip_mat["full_context"] == ""

    # Trying to guess "supports" on snippet-only item must be refused.
    full_item = by_stmt["OsSYN1 increases elongation."]
    snip_item = by_stmt["OsSYN1 works in roots."]
    bad_subs = [
        c3_blind.RoundSubmission(
            blind_id=full_item["blind_id"],
            material_blind_id=full_mat["material_blind_id"],
            reviewer_id=rev,
            accessibility="accessible",
            citation_relation="contradicts",
        )
        for rev in ("A1", "B1")
    ] + [
        c3_blind.RoundSubmission(
            blind_id=snip_item["blind_id"],
            material_blind_id=snip_mat["material_blind_id"],
            reviewer_id=rev,
            accessibility="accessible",
            citation_relation="supports",
        )
        for rev in ("A2", "B2")
    ]
    with pytest.raises(c3_blind.RoundLockError, match="insufficient_context"):
        c3_blind.lock_round(
            pkg1,
            submissions=bad_subs,
            tie_breakers=(),
            approval_record={
                "approver_id": "CHAIR-1",
                "approved_at": "2026-12-22T00:00:00Z",
                "approval_scope": "original_citation",
                "batch_digest": pkg1.batch_digest,
                "sheet_digest": pkg1.sheet_digest,
            },
            capture=capture,
        )

    # Recording unjudgeable for insufficient_context succeeds cleanly.
    ok_subs = bad_subs[:2] + [
        c3_blind.RoundSubmission(
            blind_id=snip_item["blind_id"],
            material_blind_id=snip_mat["material_blind_id"],
            reviewer_id=rev,
            accessibility="unjudgeable",
            citation_relation="unjudgeable",
            reason="insufficient_context",
        )
        for rev in ("A2", "B2")
    ]
    lock1 = c3_blind.lock_round(
        pkg1,
        submissions=ok_subs,
        tie_breakers=(),
        approval_record={
            "approver_id": "CHAIR-1",
            "approved_at": "2026-12-22T00:00:00Z",
            "approval_scope": "original_citation",
            "batch_digest": pkg1.batch_digest,
            "sheet_digest": pkg1.sheet_digest,
        },
        capture=capture,
        lock_path=private_dir / "r1_lock.json",
    )
    assert lock1.submission_count == 4


def test_tampering_missing_submission_identity_reuse_conflict_and_premature_access(
    tmp_path: Path,
) -> None:
    from scripts import c3_blind

    capture = _standard_capture()
    private_dir = _make_private_dir(tmp_path)
    sample = capture.samples[0]
    k_occ1 = c3_blind.round1_item_key(sample, "claim-1", "occ-1")
    k_occ2 = c3_blind.round1_item_key(sample, "claim-1", "occ-2")
    k_occ3 = c3_blind.round1_item_key(sample, "claim-2", "occ-3")
    assignments = {
        k_occ1: c3_blind.SeatAssignment("A1", "B1", "T1"),
        k_occ2: c3_blind.SeatAssignment("A2", "B2", "T2"),
        k_occ3: c3_blind.SeatAssignment("A3", "B3", "T3"),
    }

    # Reused seat identity rejected during assignment.
    with pytest.raises(c3_blind.BlindPolicyError, match="distinct"):
        c3_blind.build_original_sheet(
            capture,
            output_dir=tmp_path / "dup_ab",
            secret_mapping_path=private_dir / "dup_ab_map.json",
            assignments={
                **assignments,
                k_occ1: c3_blind.SeatAssignment("A1", "A1", "T1"),
            },
        )
    with pytest.raises(c3_blind.BlindPolicyError, match="distinct"):
        c3_blind.build_original_sheet(
            capture,
            output_dir=tmp_path / "dup_tie",
            secret_mapping_path=private_dir / "dup_tie_map.json",
            assignments={
                **assignments,
                k_occ1: c3_blind.SeatAssignment("A1", "B1", "A1"),
            },
        )

    map_r1 = private_dir / "r1_map.json"
    pkg1 = c3_blind.build_original_sheet(
        capture,
        output_dir=tmp_path / "r1",
        secret_mapping_path=map_r1,
        assignments=assignments,
        context_reader=lambda doc_id, ver, src: c3_blind.AuthorizedContext(
            doc_id=doc_id,
            version=ver,
            version_source=src,
            content=f"Full authorized text for {doc_id}@{ver}.",
            acquisition_scope="full_text",
            authorized=True,
            is_complete_context=True,
        ),
    )
    sheet1 = json.loads(pkg1.sheet_json_path.read_text(encoding="utf-8"))
    mapping1 = json.loads(map_r1.read_text(encoding="utf-8"))
    seat_by_bid = {item["blind_id"]: item for item in mapping1["items"]}

    def build_valid_r1_subs() -> tuple[list[Any], list[Any]]:
        subs: list[Any] = []
        ties: list[Any] = []
        for item in sheet1["items"]:
            bid = item["blind_id"]
            info = seat_by_bid[bid]
            mat = item["materials"][0]
            if mat["context_status"] == "neutral_placeholder":
                for rev in (info["seat_a"], info["seat_b"]):
                    subs.append(
                        c3_blind.RoundSubmission(
                            blind_id=bid,
                            material_blind_id=mat["material_blind_id"],
                            reviewer_id=rev,
                            accessibility="not_applicable",
                            citation_relation="unjudgeable",
                            reason="neutral_placeholder",
                        )
                    )
            elif info["occurrence_id"] == "occ-1":
                # Deliberate disagreement resolved by seat_tie.
                subs.append(
                    c3_blind.RoundSubmission(
                        blind_id=bid,
                        material_blind_id=mat["material_blind_id"],
                        reviewer_id=info["seat_a"],
                        accessibility="accessible",
                        citation_relation="supports",
                    )
                )
                subs.append(
                    c3_blind.RoundSubmission(
                        blind_id=bid,
                        material_blind_id=mat["material_blind_id"],
                        reviewer_id=info["seat_b"],
                        accessibility="accessible",
                        citation_relation="related_only",
                    )
                )
                ties.append(
                    c3_blind.TieBreakerDecision(
                        blind_id=bid,
                        material_blind_id=mat["material_blind_id"],
                        reviewer_id=info["seat_tie"],
                        accessibility="accessible",
                        citation_relation="supports",
                        reason="Direct passage match.",
                    )
                )
            else:
                for rev in (info["seat_a"], info["seat_b"]):
                    subs.append(
                        c3_blind.RoundSubmission(
                            blind_id=bid,
                            material_blind_id=mat["material_blind_id"],
                            reviewer_id=rev,
                            accessibility="accessible",
                            citation_relation="related_only",
                        )
                    )
        return subs, ties

    approval1 = {
        "approver_id": "CHAIR-1",
        "approved_at": "2026-12-22T00:00:00Z",
        "approval_scope": "original_citation",
        "batch_digest": pkg1.batch_digest,
        "sheet_digest": pkg1.sheet_digest,
    }
    subs, ties = build_valid_r1_subs()

    # Missing submission rejected.
    with pytest.raises(c3_blind.RoundLockError, match="[Mm]issing"):
        c3_blind.lock_round(
            pkg1,
            submissions=subs[:-1],
            tie_breakers=ties,
            approval_record=approval1,
            capture=capture,
        )

    # Unresolved disagreement rejected.
    with pytest.raises(c3_blind.RoundLockError, match="disagreement"):
        c3_blind.lock_round(
            pkg1,
            submissions=subs,
            tie_breakers=(),
            approval_record=approval1,
            capture=capture,
        )

    # Tie-breaker reusing seat_a rejected.
    bad_tie = dataclasses.replace(ties[0], reviewer_id=seat_by_bid[ties[0].blind_id]["seat_a"])
    with pytest.raises(c3_blind.RoundLockError, match="tie"):
        c3_blind.lock_round(
            pkg1,
            submissions=subs,
            tie_breakers=[bad_tie],
            approval_record=approval1,
            capture=capture,
        )

    lock1 = c3_blind.lock_round(
        pkg1,
        submissions=subs,
        tie_breakers=ties,
        approval_record=approval1,
        capture=capture,
        lock_path=private_dir / "r1_lock.json",
    )

    # Premature Round 2 access (None / tampered lock / swapped capture) MUST NOT create round2_fact.
    premature_dir = tmp_path / "r2_premature"
    with pytest.raises(c3_blind.RoundLockError):
        c3_blind.open_fact_round(
            cast(Any, None),
            capture,
            round1_mapping_path=map_r1,
            round1_sheet_path=pkg1.sheet_json_path,
            output_dir=premature_dir,
            secret_mapping_path=private_dir / "r2_bad1_map.json",
            default_seats=c3_blind.SeatAssignment("R2A", "R2B", "R2T"),
        )
    assert not premature_dir.exists()

    tampered_sub = dataclasses.replace(lock1.submissions[0], citation_relation="contradicts")
    tampered_lock = dataclasses.replace(
        lock1,
        submissions=(tampered_sub,) + lock1.submissions[1:],
    )
    tampered_dir = tmp_path / "r2_tampered"
    with pytest.raises(c3_blind.RoundLockError):
        c3_blind.open_fact_round(
            tampered_lock,
            capture,
            round1_mapping_path=map_r1,
            round1_sheet_path=pkg1.sheet_json_path,
            output_dir=tampered_dir,
            secret_mapping_path=private_dir / "r2_bad2_map.json",
            default_seats=c3_blind.SeatAssignment("R2A", "R2B", "R2T"),
        )
    assert not tampered_dir.exists()

    swapped_capture = _make_capture([capture.samples[0]], supplements=())
    swapped_dir = tmp_path / "r2_swapped"
    with pytest.raises(c3_blind.RoundLockError, match="batch"):
        c3_blind.open_fact_round(
            lock1,
            swapped_capture,
            round1_mapping_path=map_r1,
            round1_sheet_path=pkg1.sheet_json_path,
            output_dir=swapped_dir,
            secret_mapping_path=private_dir / "r2_bad3_map.json",
            default_seats=c3_blind.SeatAssignment("R2A", "R2B", "R2T"),
        )
    assert not swapped_dir.exists()

    # Premature unblinding (only Round 1 locked) rejected.
    with pytest.raises(c3_blind.RoundLockError):
        c3_blind.unblind_locked(
            lock1,
            cast(Any, None),
            round1_mapping_path=map_r1,
            round2_mapping_path=private_dir / "missing_r2_map.json",
        )

    # Full Round 2 -> lock -> unblind happy path with separate factual & interpretation fields.
    map_r2 = private_dir / "r2_map.json"
    pkg2 = c3_blind.open_fact_round(
        lock1,
        capture,
        round1_mapping_path=map_r1,
        round1_sheet_path=pkg1.sheet_json_path,
        output_dir=tmp_path / "r2_ok",
        secret_mapping_path=map_r2,
        default_seats=c3_blind.SeatAssignment("R2A", "R2B", "R2T"),
        context_reader=lambda doc_id, ver, src: c3_blind.AuthorizedContext(
            doc_id=doc_id,
            version=ver,
            version_source=src,
            content=f"Full authorized text for {doc_id}@{ver}.",
            acquisition_scope="full_text",
            authorized=True,
            is_complete_context=True,
        ),
    )
    sheet2 = json.loads(pkg2.sheet_json_path.read_text(encoding="utf-8"))
    assert len(sheet2["items"]) == 2
    by_r2_stmt = {item["statement_text"]: item for item in sheet2["items"]}
    # claim-1 combines orig-1, orig-2, other-3, and supp-9 (no source_scope labels!).
    assert len(by_r2_stmt["OsSYN1 promotes elongation."]["materials"]) == 4
    # claim-2 has no literature materials -> neutral placeholder (no unsupported hint!).
    c2_mats = by_r2_stmt["OsSYN1 binds OsSYN9 directly."]["materials"]
    assert len(c2_mats) == 1
    assert c2_mats[0]["context_status"] == "neutral_placeholder"

    r2_subs = []
    for item in sheet2["items"]:
        is_placeholder = all(
            m["context_status"] == "neutral_placeholder" for m in item["materials"]
        )
        for rev in ("R2A", "R2B"):
            if is_placeholder:
                r2_subs.append(
                    c3_blind.RoundSubmission(
                        blind_id=item["blind_id"],
                        reviewer_id=rev,
                        factual_correctness="unjudgeable",
                        interpretation_valid="unjudgeable",
                        reason="neutral_placeholder",
                    )
                )
            else:
                r2_subs.append(
                    c3_blind.RoundSubmission(
                        blind_id=item["blind_id"],
                        reviewer_id=rev,
                        factual_correctness="correct",
                        interpretation_valid="invalid",
                        reason="Fact matches; interpretation overgeneralized.",
                    )
                )

    lock2 = c3_blind.lock_round(
        pkg2,
        submissions=r2_subs,
        tie_breakers=(),
        approval_record={
            "approver_id": "CHAIR-2",
            "approved_at": "2026-12-22T01:00:00Z",
            "approval_scope": "fact_and_interpretation",
            "batch_digest": pkg2.batch_digest,
            "sheet_digest": pkg2.sheet_digest,
        },
        capture=capture,
        lock_path=private_dir / "r2_lock.json",
    )

    adj = c3_blind.unblind_locked(
        lock1,
        lock2,
        round1_mapping_path=map_r1,
        round2_mapping_path=map_r2,
        round1_sheet_path=pkg1.sheet_json_path,
        round2_sheet_path=pkg2.sheet_json_path,
    )
    assert adj.is_virtual_record is True
    assert len(adj.original_citations) == 3
    by_occ = {row.occurrence_id: row for row in adj.original_citations}
    assert by_occ["occ-1"].citation_relation == "supports"
    assert by_occ["occ-1"].resolved_by == "T1"
    assert by_occ["occ-2"].citation_relation == "related_only"
    assert by_occ["occ-3"].has_original_citation is False
    assert by_occ["occ-3"].accessibility == "not_applicable"
    assert by_occ["occ-3"].citation_relation == "unjudgeable"

    by_claim = {row.claim_id: row for row in adj.fact_adjudications}
    assert by_claim["claim-1"].factual_correctness == "correct"
    assert by_claim["claim-1"].interpretation_valid == "invalid"
    assert by_claim["claim-1"].supplement_material_count == 1
    assert by_claim["claim-2"].factual_correctness == "unjudgeable"
    assert by_claim["claim-2"].interpretation_valid == "unjudgeable"


def test_secret_path_security_and_cli_and_ast_independence(tmp_path: Path) -> None:
    from scripts import c3_blind

    capture = _standard_capture()
    # Repo-internal secret path rejected.
    sample = capture.samples[0]
    distinct_assignments = {
        c3_blind.round1_item_key(sample, "claim-1", "occ-1"): c3_blind.SeatAssignment("A1", "B1", "T1"),
        c3_blind.round1_item_key(sample, "claim-1", "occ-2"): c3_blind.SeatAssignment("A2", "B2", "T2"),
        c3_blind.round1_item_key(sample, "claim-2", "occ-3"): c3_blind.SeatAssignment("A3", "B3", "T3"),
    }
    with pytest.raises(ValueError, match="inside the repository"):
        c3_blind.build_original_sheet(
            capture,
            output_dir=tmp_path / "bad_repo_secret",
            secret_mapping_path=REPO_ROOT / "local_exports" / "bad_map.json",
            assignments=distinct_assignments,
        )

    # Symlink secret path rejected.
    private_dir = _make_private_dir(tmp_path)
    real_target = private_dir / "real.json"
    sym_path = private_dir / "link_map.json"
    sym_path.symlink_to(real_target)
    with pytest.raises(ValueError, match="symbolic link"):
        c3_blind.build_original_sheet(
            capture,
            output_dir=tmp_path / "bad_sym_secret",
            secret_mapping_path=sym_path,
            assignments=distinct_assignments,
        )

    # Overwriting existing secret mapping rejected.
    existing_map = private_dir / "existing_map.json"
    audit_common.write_exclusive_private_file(existing_map, b"{}\n")
    with pytest.raises(FileExistsError):
        c3_blind.build_original_sheet(
            capture,
            output_dir=tmp_path / "bad_existing_secret",
            secret_mapping_path=existing_map,
            assignments=distinct_assignments,
        )

    # AST independence: zero Bot imports across c3_blind.py and claim_verification.py.
    for script_name in ("c3_blind.py", "claim_verification.py"):
        tree = ast.parse(
            (REPO_ROOT / "scripts" / script_name).read_text(encoding="utf-8")
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("mcp_server_phytomni")
                    assert not alias.name.startswith("mcp_client_phytomni")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("mcp_server_phytomni")
                assert not node.module.startswith("mcp_client_phytomni")

    # Legacy CLI flag mixing rejected under --mode c3_v2.
    bad_mix = subprocess.run(
        [
            PY_EXE,
            str(REPO_ROOT / "scripts" / "claim_verification.py"),
            "--mode",
            "c3_v2",
            "--c3-action",
            "blind_round1",
            "--claims-json",
            str(tmp_path / "x.json"),
            "--output-dir",
            str(tmp_path / "cli_bad"),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert bad_mix.returncode != 0
    assert "cannot be combined" in bad_mix.stderr

    # C3 v2 blind flags rejected in legacy_v1 mode.
    bad_legacy = subprocess.run(
        [
            PY_EXE,
            str(REPO_ROOT / "scripts" / "claim_verification.py"),
            "--claims-json",
            str(tmp_path / "x.json"),
            "--c3-action",
            "blind_round1",
            "--output-dir",
            str(tmp_path / "cli_bad2"),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert bad_legacy.returncode != 0
    assert "require --mode c3_v2" in bad_legacy.stderr


def test_cli_c3_v2_blind_round1_open_round2_and_unblind(tmp_path: Path) -> None:
    from scripts import c3_blind

    # Build a real minimal C3 v2 raw bundle + registry JSON for CLI end-to-end test.
    ans_text = "OsSYN1 boosts stem length [1]. OsSYN1 binds OsSYN9."
    ans_sha = _sha_text(ans_text)
    bundle = {
        "schema_version": 2,
        "answer_identity": {
            "kind": "non_v2",
            "answer_id": "ans-cli-001",
            "answer_sha256": ans_sha,
        },
        "verification_id": "ver-cli-001",
        "record_kind": "initial",
        "parent_verification_id": None,
        "scope_summary": "CLI blind test.",
        "inventory_status": "complete",
        "verification_status": "complete",
        "incomplete_reason": None,
        "claim_count": 2,
        "row_count": 1,
        "material_summary": [
            {
                "doc_id": "doc-cli-1",
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "material_type": "paper",
                "source_channels": ["retrieval"],
                "acquisition_scope": "full_text",
            }
        ],
        "claim_inventory": [
            {
                "claim_id": "claim-cli-1",
                "text": "OsSYN1 boosts stem length.",
                "qualifiers": [],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-cli-1",
                        "quote": "OsSYN1 boosts stem length [1].",
                        "context": ans_text,
                        "start": 0,
                        "end": 30,
                        "section_id": "sec-1",
                        "candidate_locators": [],
                        "original_citations": [
                            {
                                "citation_ref": "[1]",
                                "doc_id": "doc-cli-1",
                                "version": "v1",
                                "version_source": "upstream",
                                "version_byte_length": None,
                                "accessibility": "accessible",
                                "inaccessible_reason": None,
                                "relation": "supports",
                            }
                        ],
                    }
                ],
            },
            {
                "claim_id": "claim-cli-2",
                "text": "OsSYN1 binds OsSYN9.",
                "qualifiers": [],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-cli-2",
                        "quote": "OsSYN1 binds OsSYN9.",
                        "context": ans_text,
                        "start": 31,
                        "end": 51,
                        "section_id": "sec-1",
                        "candidate_locators": [],
                        "original_citations": [],
                    }
                ],
            },
        ],
        "claim_evidence": [
            {
                "claim_id": "claim-cli-1",
                "text": "OsSYN1 boosts stem length.",
                "doc_id": "doc-cli-1",
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "sec1#p1",
                "relation": "supports",
                "snippet": "Stem length rose.",
                "doc_title": "CLI Paper",
                "verification_origin": "auto_suggested",
                "associations": [
                    {"occurrence_id": "occ-cli-1", "source_scope": "original_citation"}
                ],
            }
        ],
    }
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_bytes(audit_common.canonical_json_bytes(bundle))
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "question_id": "Q-CLI-1",
                        "condition": "cond-cli",
                        "replicate_id": "rep-1",
                        "answer_identity": {"kind": "non_v2", "answer_id": "ans-cli-001"},
                        "expected_state": "collected",
                    }
                ],
                "bundle_metadata": {
                    "ver-cli-001": {
                        "scope_summary": "CLI blind test.",
                        "material_summary": bundle["material_summary"],
                        "answer_text": ans_text,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    reviewer_cfg_path = tmp_path / "reviewers.json"
    reviewer_cfg_path.write_text(
        json.dumps(
            {
                "assignments": {
                    "Q-CLI-1|cond-cli|rep-1|claim-cli-1|occ-cli-1": {
                        "seat_a": "A1",
                        "seat_b": "B1",
                        "seat_tie": "T1",
                    },
                    "Q-CLI-1|cond-cli|rep-1|claim-cli-2|occ-cli-2": {
                        "seat_a": "A2",
                        "seat_b": "B2",
                        "seat_tie": "T2",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    r2_cfg_path = tmp_path / "reviewers_r2.json"
    r2_cfg_path.write_text(
        json.dumps({"default_seats": {"seat_a": "R2A", "seat_b": "R2B", "seat_tie": "R2T"}}),
        encoding="utf-8",
    )
    ctx_store_path = tmp_path / "ctx_store.json"
    ctx_store_path.write_text(
        json.dumps(
            [
                {
                    "doc_id": "doc-cli-1",
                    "version": "v1",
                    "version_source": "upstream",
                    "content": "Full authorized CLI document text confirming stem length.",
                    "acquisition_scope": "full_text",
                    "authorized": True,
                    "is_complete_context": True,
                }
            ]
        ),
        encoding="utf-8",
    )

    private_dir = _make_private_dir(tmp_path)
    out_r1 = tmp_path / "cli_r1"
    map_r1 = private_dir / "cli_r1_map.json"
    p1 = subprocess.run(
        [
            PY_EXE,
            str(REPO_ROOT / "scripts" / "claim_verification.py"),
            "--mode",
            "c3_v2",
            "--c3-action",
            "blind_round1",
            "--capture-input",
            str(bundle_path),
            "--registry-json",
            str(registry_path),
            "--reviewer-config-json",
            str(reviewer_cfg_path),
            "--context-store-json",
            str(ctx_store_path),
            "--secret-mapping-path",
            str(map_r1),
            "--output-dir",
            str(out_r1),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert p1.returncode == 0, p1.stderr
    sheet1_path = out_r1 / "round1_original" / "sheet.json"
    sheet1 = json.loads(sheet1_path.read_text(encoding="utf-8"))
    map1 = json.loads(map_r1.read_text(encoding="utf-8"))
    info_by_bid = {it["blind_id"]: it for it in map1["items"]}
    capture = cv.read_c3_capture(
        [bundle_path.read_bytes()],
        json.loads(registry_path.read_text(encoding="utf-8")),
    )
    batch_digest = c3_blind.capture_batch_digest(capture)
    sheet1_digest = audit_common.sha256_bytes(sheet1_path.read_bytes())
    pkg1 = c3_blind.BlindPackage(
        round_name="original_citation",
        sheet_id=sheet1["sheet_id"],
        batch_digest=batch_digest,
        sheet_digest=sheet1_digest,
        mapping_digest=audit_common.sha256_bytes(map_r1.read_bytes()),
        round_dir=out_r1 / "round1_original",
        sheet_json_path=sheet1_path,
        sheet_tsv_path=out_r1 / "round1_original" / "sheet.tsv",
        secret_mapping_path=map_r1,
        item_count=len(sheet1["items"]),
        unit_count=sum(len(it["materials"]) for it in sheet1["items"]),
    )
    r1_subs = []
    for it in sheet1["items"]:
        info = info_by_bid[it["blind_id"]]
        mat = it["materials"][0]
        is_ph = mat["context_status"] == "neutral_placeholder"
        for rev in (info["seat_a"], info["seat_b"]):
            r1_subs.append(
                c3_blind.RoundSubmission(
                    blind_id=it["blind_id"],
                    material_blind_id=mat["material_blind_id"],
                    reviewer_id=rev,
                    accessibility="not_applicable" if is_ph else "accessible",
                    citation_relation="unjudgeable" if is_ph else "supports",
                    reason="neutral_placeholder" if is_ph else "",
                )
            )
    lock1_path = private_dir / "cli_r1_lock.json"
    c3_blind.lock_round(
        pkg1,
        submissions=r1_subs,
        tie_breakers=(),
        approval_record={
            "approver_id": "CHAIR-CLI",
            "approved_at": "2026-12-22T02:00:00Z",
            "approval_scope": "original_citation",
            "batch_digest": batch_digest,
            "sheet_digest": sheet1_digest,
        },
        capture=capture,
        lock_path=lock1_path,
    )

    out_r2 = tmp_path / "cli_r2"
    map_r2 = private_dir / "cli_r2_map.json"
    p2 = subprocess.run(
        [
            PY_EXE,
            str(REPO_ROOT / "scripts" / "claim_verification.py"),
            "--mode",
            "c3_v2",
            "--c3-action",
            "open_round2",
            "--capture-input",
            str(bundle_path),
            "--registry-json",
            str(registry_path),
            "--round1-lock-path",
            str(lock1_path),
            "--round1-mapping-path",
            str(map_r1),
            "--round1-sheet-path",
            str(sheet1_path),
            "--reviewer-config-json",
            str(r2_cfg_path),
            "--context-store-json",
            str(ctx_store_path),
            "--secret-mapping-path",
            str(map_r2),
            "--output-dir",
            str(out_r2),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert p2.returncode == 0, p2.stderr
    sheet2_path = out_r2 / "round2_fact" / "sheet.json"
    sheet2 = json.loads(sheet2_path.read_text(encoding="utf-8"))
    sheet2_digest = audit_common.sha256_bytes(sheet2_path.read_bytes())
    lock1_loaded = c3_blind.read_round_lock(lock1_path)
    pkg2 = c3_blind.BlindPackage(
        round_name="fact_and_interpretation",
        sheet_id=sheet2["sheet_id"],
        batch_digest=batch_digest,
        sheet_digest=sheet2_digest,
        mapping_digest=audit_common.sha256_bytes(map_r2.read_bytes()),
        round_dir=out_r2 / "round2_fact",
        sheet_json_path=sheet2_path,
        sheet_tsv_path=out_r2 / "round2_fact" / "sheet.tsv",
        secret_mapping_path=map_r2,
        item_count=len(sheet2["items"]),
        unit_count=len(sheet2["items"]),
        parent_round1_lock_digest=lock1_loaded.lock_digest,
    )
    r2_subs = []
    for it in sheet2["items"]:
        is_ph = all(m["context_status"] == "neutral_placeholder" for m in it["materials"])
        for rev in ("R2A", "R2B"):
            r2_subs.append(
                c3_blind.RoundSubmission(
                    blind_id=it["blind_id"],
                    reviewer_id=rev,
                    factual_correctness="unjudgeable" if is_ph else "correct",
                    interpretation_valid="unjudgeable" if is_ph else "valid",
                    reason="neutral_placeholder" if is_ph else "",
                )
            )
    lock2_path = private_dir / "cli_r2_lock.json"
    c3_blind.lock_round(
        pkg2,
        submissions=r2_subs,
        tie_breakers=(),
        approval_record={
            "approver_id": "CHAIR-CLI-2",
            "approved_at": "2026-12-22T03:00:00Z",
            "approval_scope": "fact_and_interpretation",
            "batch_digest": batch_digest,
            "sheet_digest": sheet2_digest,
        },
        capture=capture,
        lock_path=lock2_path,
    )

    out_adj = tmp_path / "cli_adj"
    p3 = subprocess.run(
        [
            PY_EXE,
            str(REPO_ROOT / "scripts" / "claim_verification.py"),
            "--mode",
            "c3_v2",
            "--c3-action",
            "unblind",
            "--round1-lock-path",
            str(lock1_path),
            "--round1-mapping-path",
            str(map_r1),
            "--round1-sheet-path",
            str(sheet1_path),
            "--round2-lock-path",
            str(lock2_path),
            "--round2-mapping-path",
            str(map_r2),
            "--round2-sheet-path",
            str(sheet2_path),
            "--output-dir",
            str(out_adj),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert p3.returncode == 0, p3.stderr
    adj_data = json.loads((out_adj / "adjudications.json").read_text(encoding="utf-8"))
    assert adj_data["is_virtual_record"] is True
    assert len(adj_data["original_citations"]) == 2
    assert len(adj_data["fact_adjudications"]) == 2
    prov_text = (out_adj / "c3_unblind_provenance.json").read_text(encoding="utf-8")
    assert str(map_r1) not in prov_text
    assert str(map_r2) not in prov_text


def test_additional_adversarial_edge_cases(tmp_path: Path) -> None:
    from scripts import c3_blind

    # Standalone python -S import check.
    imp_proc = subprocess.run(
        [
            PY_EXE,
            "-S",
            "-c",
            "import scripts.c3_blind as m; assert m.BLIND_SCHEMA_VERSION == 2",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert imp_proc.returncode == 0, imp_proc.stderr

    private_dir = _make_private_dir(tmp_path)

    # Empty capture.samples yields neutral empty Round 1 sheet.
    empty_cap = _make_capture([])
    empty_pkg = c3_blind.build_original_sheet(
        empty_cap,
        output_dir=tmp_path / "empty_r1",
        secret_mapping_path=private_dir / "empty_r1_map.json",
        default_seats=c3_blind.SeatAssignment("A", "B", "T"),
    )
    assert empty_pkg.item_count == 0
    assert empty_pkg.unit_count == 0

    # Pool exhaustion (< 3 conflict-free reviewers) MUST stop.
    capture = _standard_capture()
    supp_ref = c3_blind.DocVersionRef("doc-supp-9", "v3", "upstream")
    with pytest.raises(c3_blind.ExposureConflictError):
        c3_blind.build_original_sheet(
            capture,
            output_dir=tmp_path / "small_pool",
            secret_mapping_path=private_dir / "small_pool_map.json",
            reviewer_pool=[
                c3_blind.ReviewerProfile("E1", seen_doc_versions=frozenset({supp_ref})),
                c3_blind.ReviewerProfile("C1"),
                c3_blind.ReviewerProfile("C2"),
            ],
        )

    # Version-specific & unknown-version exposure check (fail-closed).
    sample = capture.samples[0]
    k1 = c3_blind.round1_item_key(sample, "claim-1", "occ-1")
    k2 = c3_blind.round1_item_key(sample, "claim-1", "occ-2")
    k3 = c3_blind.round1_item_key(sample, "claim-2", "occ-3")
    assignments = {
        k1: c3_blind.SeatAssignment("A1", "B1", "T1"),
        k2: c3_blind.SeatAssignment("A2", "B2", "T2"),
        k3: c3_blind.SeatAssignment("A3", "B3", "T3"),
    }
    with pytest.raises(c3_blind.ExposureConflictError):
        c3_blind.build_original_sheet(
            capture,
            output_dir=tmp_path / "unknown_ver_exp",
            secret_mapping_path=private_dir / "unknown_ver_map.json",
            assignments=assignments,
            reviewer_profiles=[
                c3_blind.ReviewerProfile(
                    "A1",
                    seen_doc_versions=frozenset(
                        {c3_blind.DocVersionRef("doc-other-3", None, None)}
                    ),
                )
            ],
        )

    # Wrong-version context returned by reader MUST degrade to insufficient_context.
    map_r1 = private_dir / "edge_r1_map.json"
    pkg1 = c3_blind.build_original_sheet(
        capture,
        output_dir=tmp_path / "edge_r1",
        secret_mapping_path=map_r1,
        assignments=assignments,
        context_reader=lambda doc_id, ver, src: c3_blind.AuthorizedContext(
            doc_id=doc_id,
            version="WRONG-VERSION",
            version_source=src,
            content="Wrong version full text.",
            acquisition_scope="full_text",
            authorized=True,
            is_complete_context=True,
        ),
    )
    sheet1 = json.loads(pkg1.sheet_json_path.read_text(encoding="utf-8"))
    for item in sheet1["items"]:
        for mat in item["materials"]:
            assert mat["context_status"] != "sufficient"
            assert mat["full_context"] == ""

    # Prepare valid Round 1 lock with unjudgeable/neutral verdicts.
    map1 = json.loads(map_r1.read_text(encoding="utf-8"))
    info1 = {it["blind_id"]: it for it in map1["items"]}
    r1_subs = []
    for item in sheet1["items"]:
        info = info1[item["blind_id"]]
        mat = item["materials"][0]
        is_ph = mat["context_status"] == "neutral_placeholder"
        for rev in (info["seat_a"], info["seat_b"]):
            r1_subs.append(
                c3_blind.RoundSubmission(
                    blind_id=item["blind_id"],
                    material_blind_id=mat["material_blind_id"],
                    reviewer_id=rev,
                    accessibility="not_applicable" if is_ph else "unjudgeable",
                    citation_relation="unjudgeable",
                    reason="neutral_placeholder" if is_ph else "insufficient_context",
                )
            )
    lock1_path = private_dir / "edge_r1_lock.json"
    lock1 = c3_blind.lock_round(
        pkg1,
        submissions=r1_subs,
        tie_breakers=(),
        approval_record={
            "approver_id": "CHAIR-EDGE",
            "approved_at": "2026-12-22T04:00:00Z",
            "approval_scope": "original_citation",
            "batch_digest": pkg1.batch_digest,
            "sheet_digest": pkg1.sheet_digest,
        },
        capture=capture,
        lock_path=lock1_path,
    )

    # Weakened permissions on secret mapping rejected.
    map_r1.chmod(0o644)
    try:
        with pytest.raises(c3_blind.RoundLockError, match="0600"):
            c3_blind.open_fact_round(
                lock1,
                capture,
                round1_mapping_path=map_r1,
                round1_sheet_path=pkg1.sheet_json_path,
                output_dir=tmp_path / "edge_bad_perm",
                secret_mapping_path=private_dir / "edge_bad_perm_map.json",
                default_seats=c3_blind.SeatAssignment("R2A", "R2B", "R2T"),
            )
        assert not (tmp_path / "edge_bad_perm").exists()
    finally:
        map_r1.chmod(0o600)

    # Tampered sheet.json on disk rejected without creating Round 2 dir.
    orig_sheet_bytes = pkg1.sheet_json_path.read_bytes()
    pkg1.sheet_json_path.write_bytes(orig_sheet_bytes + b" ")
    try:
        with pytest.raises(c3_blind.RoundLockError, match="digest"):
            c3_blind.open_fact_round(
                lock1,
                capture,
                round1_mapping_path=map_r1,
                round1_sheet_path=pkg1.sheet_json_path,
                output_dir=tmp_path / "edge_bad_sheet",
                secret_mapping_path=private_dir / "edge_bad_sheet_map.json",
                default_seats=c3_blind.SeatAssignment("R2A", "R2B", "R2T"),
            )
        assert not (tmp_path / "edge_bad_sheet").exists()
    finally:
        pkg1.sheet_json_path.write_bytes(orig_sheet_bytes)

    # Round 2 duplicate reviewer profile MUST merge exposure (second clean entry must not clear first).
    bad_ver = c3_blind.DocVersionRef("doc-disallowed", "v9", "upstream")
    with pytest.raises(c3_blind.ExposureConflictError):
        c3_blind.open_fact_round(
            lock1,
            capture,
            round1_mapping_path=map_r1,
            round1_sheet_path=pkg1.sheet_json_path,
            output_dir=tmp_path / "edge_r2_dup_prof",
            secret_mapping_path=private_dir / "edge_r2_dup_prof_map.json",
            default_seats=c3_blind.SeatAssignment("R2A", "R2B", "R2T"),
            reviewer_profiles=[
                c3_blind.ReviewerProfile("R2A", seen_doc_versions=frozenset({bad_ver})),
                c3_blind.ReviewerProfile("R2A"),
            ],
            disallowed_versions=frozenset({bad_ver}),
        )

    # Open Round 2 with insufficient context -> non-unjudgeable verdict rejected.
    map_r2 = private_dir / "edge_r2_map.json"
    pkg2 = c3_blind.open_fact_round(
        lock1,
        capture,
        round1_mapping_path=map_r1,
        round1_sheet_path=pkg1.sheet_json_path,
        output_dir=tmp_path / "edge_r2",
        secret_mapping_path=map_r2,
        default_seats=c3_blind.SeatAssignment("R2A", "R2B", "R2T"),
        context_reader=None,
    )
    sheet2 = json.loads(pkg2.sheet_json_path.read_text(encoding="utf-8"))
    bad_r2_subs = [
        c3_blind.RoundSubmission(
            blind_id=item["blind_id"],
            reviewer_id=rev,
            factual_correctness="correct",
            interpretation_valid="valid",
        )
        for item in sheet2["items"]
        for rev in ("R2A", "R2B")
    ]
    with pytest.raises(c3_blind.RoundLockError, match="unjudgeable"):
        c3_blind.lock_round(
            pkg2,
            submissions=bad_r2_subs,
            tie_breakers=(),
            approval_record={
                "approver_id": "CHAIR-EDGE-2",
                "approved_at": "2026-12-22T05:00:00Z",
                "approval_scope": "fact_and_interpretation",
                "batch_digest": pkg2.batch_digest,
                "sheet_digest": pkg2.sheet_digest,
            },
            capture=capture,
        )

    ok_r2_subs = [
        c3_blind.RoundSubmission(
            blind_id=item["blind_id"],
            reviewer_id=rev,
            factual_correctness="unjudgeable",
            interpretation_valid="unjudgeable",
            reason="insufficient_context",
        )
        for item in sheet2["items"]
        for rev in ("R2A", "R2B")
    ]
    lock2 = c3_blind.lock_round(
        pkg2,
        submissions=ok_r2_subs,
        tie_breakers=(),
        approval_record={
            "approver_id": "CHAIR-EDGE-2",
            "approved_at": "2026-12-22T05:00:00Z",
            "approval_scope": "fact_and_interpretation",
            "batch_digest": pkg2.batch_digest,
            "sheet_digest": pkg2.sheet_digest,
        },
        capture=capture,
    )

    # Swapped (lock2, lock1) rejected.
    with pytest.raises(c3_blind.RoundLockError):
        c3_blind.unblind_locked(
            lock2,
            lock1,
            round1_mapping_path=map_r2,
            round2_mapping_path=map_r1,
        )

    # Tampered Round 2 lock rejected.
    tampered_lock2 = dataclasses.replace(lock2, tie_breaker_count=1)
    with pytest.raises(c3_blind.RoundLockError):
        c3_blind.unblind_locked(
            lock1,
            tampered_lock2,
            round1_mapping_path=map_r1,
            round2_mapping_path=map_r2,
        )
    # Tampered Round 2 parent_round1_lock_digest binding rejected.
    fake_r2_map = json.loads(map_r2.read_text(encoding="utf-8"))
    fake_r2_map["parent_round1_lock_digest"] = "0" * 64
    fake_r2_map_path = private_dir / "fake_r2_map.json"
    fake_bytes = audit_common.canonical_json_bytes(fake_r2_map) + b"\n"
    audit_common.write_exclusive_private_file(fake_r2_map_path, fake_bytes)
    fake_pkg2 = dataclasses.replace(
        pkg2,
        secret_mapping_path=fake_r2_map_path,
        mapping_digest=audit_common.sha256_bytes(fake_bytes),
    )
    fake_lock2 = c3_blind.lock_round(
        fake_pkg2,
        submissions=ok_r2_subs,
        tie_breakers=(),
        approval_record={
            "approver_id": "CHAIR-EDGE-2",
            "approved_at": "2026-12-22T05:00:00Z",
            "approval_scope": "fact_and_interpretation",
            "batch_digest": fake_pkg2.batch_digest,
            "sheet_digest": fake_pkg2.sheet_digest,
        },
        capture=capture,
    )
    with pytest.raises(c3_blind.RoundLockError, match="bound"):
        c3_blind.unblind_locked(
            lock1,
            fake_lock2,
            round1_mapping_path=map_r1,
            round2_mapping_path=fake_r2_map_path,
        )


def test_closed_schemas_context_fail_closed_and_atomic_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import c3_blind

    # 1. Closed schemas reject extra keys and non-string reason/notes.
    valid_sub = {
        "blind_id": "R1-abc",
        "reviewer_id": "A1",
        "material_blind_id": "M1-abc",
        "accessibility": "accessible",
        "citation_relation": "supports",
        "reason": "",
        "notes": "",
    }
    with pytest.raises(c3_blind.RoundLockError, match="unexpected field"):
        c3_blind.RoundSubmission.from_dict({**valid_sub, "extra": "leak"})
    with pytest.raises(c3_blind.RoundLockError, match="unexpected field"):
        c3_blind.TieBreakerDecision.from_dict({**valid_sub, "extra": "leak"})
    for bad_val in (123, {"k": "v"}, ["x"]):
        with pytest.raises(c3_blind.RoundLockError, match="string or None"):
            c3_blind.RoundSubmission.from_dict({**valid_sub, "reason": bad_val})
        with pytest.raises(c3_blind.RoundLockError, match="string or None"):
            c3_blind.TieBreakerDecision.from_dict({**valid_sub, "notes": bad_val})

    # 2. DocVersionRef rejects half-empty pairs; _resolve_context fails closed.
    with pytest.raises(c3_blind.BlindPolicyError, match="both be set"):
        c3_blind.DocVersionRef("doc-1", version="v1", version_source=None)
    with pytest.raises(c3_blind.BlindPolicyError, match="both be set"):
        c3_blind.DocVersionRef("doc-1", version=None, version_source="upstream")

    unversioned_ref = c3_blind.DocVersionRef("doc-1", None, None)
    assert c3_blind._resolve_context(
        unversioned_ref,
        lambda d, v, s: c3_blind.AuthorizedContext(
            doc_id=d,
            version=v,
            version_source=s,
            content="Should never match unversioned ref.",
            acquisition_scope="full_text",
            authorized=True,
            is_complete_context=True,
        ),
    ) == (c3_blind.CONTEXT_INSUFFICIENT, "")

    ver_ref = c3_blind.DocVersionRef("doc-1", "v1", "upstream")
    bad_contexts = [
        c3_blind.AuthorizedContext(
            "doc-1", "v1", "upstream", "text", "full_text",
            authorized=False, is_complete_context=True,
        ),
        c3_blind.AuthorizedContext(
            "doc-1", "v1", "upstream", "text", "full_text",
            authorized=cast(Any, "false"), is_complete_context=True,
        ),
        c3_blind.AuthorizedContext(
            "doc-1", "v1", "upstream", "text", "full_text",
            authorized=True, is_complete_context=cast(Any, 1),
        ),
        c3_blind.AuthorizedContext(
            "doc-1", "v1", "upstream", "text", "metadata_only",
            authorized=True, is_complete_context=True,
        ),
        c3_blind.AuthorizedContext(
            "doc-1", "v1", "upstream", "   \n\t  ", "full_text",
            authorized=True, is_complete_context=True,
        ),
    ]
    for bad_ctx in bad_contexts:
        assert c3_blind._resolve_context(
            ver_ref, lambda d, v, s, c=bad_ctx: c
        ) == (c3_blind.CONTEXT_INSUFFICIENT, "")

    # 3. load_reviewer_config_from_json rejects unknown keys, non-lists, blank keys.
    bad_configs = [
        {"disallowed_version": []},
        {"default_seats": {"seat_a": "A", "seat_b": "B", "seat_tie": "T", "x": "1"}},
        {"reviewer_pool": [{"reviewer_id": "A", "seen_doc_version": []}]},
        {"reviewer_pool": [{"reviewer_id": "A", "seen_doc_versions": "doc-1"}]},
        {"reviewer_pool": [{"reviewer_id": "A", "visible_doc_versions": {"a": 1}}]},
        {"disallowed_versions": "doc-1"},
        {"reviewer_pool": [{"reviewer_id": "A", "seen_doc_versions": [{"doc_id": "d", "extra": 1}]}]},
        {"assignments": {"   ": {"seat_a": "A", "seat_b": "B", "seat_tie": "T"}}},
    ]
    for idx, cfg in enumerate(bad_configs):
        cfg_path = tmp_path / f"bad_cfg_{idx}.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        with pytest.raises(c3_blind.BlindPolicyError):
            c3_blind.load_reviewer_config_from_json(cfg_path)

    # 4. Lock/approval extra keys rejected in memory and on disk.
    capture = _standard_capture()
    private_dir = _make_private_dir(tmp_path)
    sample = capture.samples[0]
    assignments = {
        c3_blind.round1_item_key(sample, "claim-1", "occ-1"): c3_blind.SeatAssignment("A1", "B1", "T1"),
        c3_blind.round1_item_key(sample, "claim-1", "occ-2"): c3_blind.SeatAssignment("A2", "B2", "T2"),
        c3_blind.round1_item_key(sample, "claim-2", "occ-3"): c3_blind.SeatAssignment("A3", "B3", "T3"),
    }
    map_r1 = private_dir / "r1_map.json"
    out_r1 = tmp_path / "r1_ok"
    pkg1 = c3_blind.build_original_sheet(
        capture,
        output_dir=out_r1,
        secret_mapping_path=map_r1,
        assignments=assignments,
        context_reader=lambda d, v, s: c3_blind.AuthorizedContext(
            d, v, s, f"Full text for {d}@{v}.", "full_text", True, True
        ),
    )
    sheet1 = json.loads(pkg1.sheet_json_path.read_text(encoding="utf-8"))
    info1 = {it["blind_id"]: it for it in json.loads(map_r1.read_text(encoding="utf-8"))["items"]}
    r1_subs = []
    for item in sheet1["items"]:
        info = info1[item["blind_id"]]
        mat = item["materials"][0]
        is_ph = mat["context_status"] == "neutral_placeholder"
        for rev in (info["seat_a"], info["seat_b"]):
            r1_subs.append(
                c3_blind.RoundSubmission(
                    blind_id=item["blind_id"],
                    material_blind_id=mat["material_blind_id"],
                    reviewer_id=rev,
                    accessibility="not_applicable" if is_ph else "accessible",
                    citation_relation="unjudgeable" if is_ph else "supports",
                    reason="neutral_placeholder" if is_ph else "",
                )
            )
    good_approval = {
        "approver_id": "CHAIR-1",
        "approved_at": "2026-12-22T06:00:00Z",
        "approval_scope": "original_citation",
        "batch_digest": pkg1.batch_digest,
        "sheet_digest": pkg1.sheet_digest,
    }
    with pytest.raises(c3_blind.RoundLockError, match="unexpected field"):
        c3_blind.lock_round(
            pkg1,
            submissions=r1_subs,
            tie_breakers=(),
            approval_record={**good_approval, "injected": "yes"},
            capture=capture,
        )
    lock1_path = private_dir / "r1_lock.json"
    lock1 = c3_blind.lock_round(
        pkg1,
        submissions=r1_subs,
        tie_breakers=(),
        approval_record=good_approval,
        capture=capture,
        lock_path=lock1_path,
    )
    raw_lock = json.loads(lock1_path.read_text(encoding="utf-8"))
    bad_lock_extra = {**raw_lock, "extra_lock_key": "tampered"}
    with pytest.raises(c3_blind.RoundLockError, match="unexpected field"):
        c3_blind.RoundLock.from_dict(bad_lock_extra)
    bad_approval_disk = copy.deepcopy(raw_lock)
    bad_approval_disk["approval_record"]["extra_note"] = "tampered"
    bad_lock_path = private_dir / "r1_lock_bad.json"
    audit_common.write_exclusive_private_file(
        bad_lock_path, audit_common.canonical_json_bytes(bad_approval_disk) + b"\n"
    )
    with pytest.raises(c3_blind.RoundLockError, match="unexpected field"):
        c3_blind.read_round_lock(bad_lock_path)
    tampered_mem_lock = dataclasses.replace(
        lock1, approval_record={**good_approval, "extra_note": "tampered"}
    )
    with pytest.raises(c3_blind.RoundLockError, match="unexpected field"):
        c3_blind.open_fact_round(
            tampered_mem_lock,
            capture,
            round1_mapping_path=map_r1,
            round1_sheet_path=pkg1.sheet_json_path,
            output_dir=tmp_path / "r2_extra_approval",
            secret_mapping_path=private_dir / "r2_extra_map.json",
            default_seats=c3_blind.SeatAssignment("R2A", "R2B", "R2T"),
        )
    assert not (tmp_path / "r2_extra_approval").exists()

    # 5. Atomic write ordering: failing mapping write leaves zero blind sheets;
    #    failing sheet write cleans up newly created mapping and partial dir.
    preexisting_map = private_dir / "preexisting_map.json"
    audit_common.write_exclusive_private_file(preexisting_map, b"{}\n")
    out_r1_fail = tmp_path / "r1_map_exists"
    with pytest.raises(FileExistsError):
        c3_blind.build_original_sheet(
            capture,
            output_dir=out_r1_fail,
            secret_mapping_path=preexisting_map,
            assignments=assignments,
        )
    assert not (out_r1_fail / "round1_original").exists()

    out_r2_fail = tmp_path / "r2_map_exists"
    with pytest.raises(FileExistsError):
        c3_blind.open_fact_round(
            lock1,
            capture,
            round1_mapping_path=map_r1,
            round1_sheet_path=pkg1.sheet_json_path,
            output_dir=out_r2_fail,
            secret_mapping_path=preexisting_map,
            default_seats=c3_blind.SeatAssignment("R2A", "R2B", "R2T"),
        )
    assert not (out_r2_fail / "round2_fact").exists()

    orphan_map = private_dir / "orphan_map.json"
    orphan_out = tmp_path / "orphan_out"

    def _boom_write(*, round_dir: Path, sheet_bytes: bytes, tsv_bytes: bytes) -> Any:
        round_dir.mkdir(parents=True, exist_ok=True)
        (round_dir / "partial.tmp").write_bytes(b"partial")
        raise RuntimeError("simulated disk failure")

    monkeypatch.setattr(c3_blind, "_write_blind_artifacts", _boom_write)
    with pytest.raises(RuntimeError, match="simulated disk failure"):
        c3_blind.build_original_sheet(
            capture,
            output_dir=orphan_out,
            secret_mapping_path=orphan_map,
            assignments=assignments,
        )
    assert not orphan_map.exists()
    assert not (orphan_out / "round1_original").exists()
    monkeypatch.undo()

    # 6. Round 2 disagreement only on interpretation_valid requires tie-breaker.
    map_r2 = private_dir / "r2_interp_map.json"
    pkg2 = c3_blind.open_fact_round(
        lock1,
        capture,
        round1_mapping_path=map_r1,
        round1_sheet_path=pkg1.sheet_json_path,
        output_dir=tmp_path / "r2_interp",
        secret_mapping_path=map_r2,
        default_seats=c3_blind.SeatAssignment("R2A", "R2B", "R2T"),
        context_reader=lambda d, v, s: c3_blind.AuthorizedContext(
            d, v, s, f"Full text for {d}@{v}.", "full_text", True, True
        ),
    )
    sheet2 = json.loads(pkg2.sheet_json_path.read_text(encoding="utf-8"))
    r2_subs = []
    r2_ties = []
    for item in sheet2["items"]:
        is_ph = all(m["context_status"] == "neutral_placeholder" for m in item["materials"])
        if is_ph:
            for rev in ("R2A", "R2B"):
                r2_subs.append(
                    c3_blind.RoundSubmission(
                        blind_id=item["blind_id"],
                        reviewer_id=rev,
                        factual_correctness="unjudgeable",
                        interpretation_valid="unjudgeable",
                        reason="neutral_placeholder",
                    )
                )
        else:
            r2_subs.append(
                c3_blind.RoundSubmission(
                    blind_id=item["blind_id"],
                    reviewer_id="R2A",
                    factual_correctness="correct",
                    interpretation_valid="valid",
                )
            )
            r2_subs.append(
                c3_blind.RoundSubmission(
                    blind_id=item["blind_id"],
                    reviewer_id="R2B",
                    factual_correctness="correct",
                    interpretation_valid="invalid",
                )
            )
            r2_ties.append(
                c3_blind.TieBreakerDecision(
                    blind_id=item["blind_id"],
                    reviewer_id="R2T",
                    factual_correctness="correct",
                    interpretation_valid="invalid",
                    reason="Overstated causal link.",
                )
            )
    r2_approval = {
        "approver_id": "CHAIR-2",
        "approved_at": "2026-12-22T07:00:00Z",
        "approval_scope": "fact_and_interpretation",
        "batch_digest": pkg2.batch_digest,
        "sheet_digest": pkg2.sheet_digest,
    }
    with pytest.raises(c3_blind.RoundLockError, match="disagreement"):
        c3_blind.lock_round(
            pkg2,
            submissions=r2_subs,
            tie_breakers=(),
            approval_record=r2_approval,
            capture=capture,
        )
    lock2_path = private_dir / "r2_interp_lock.json"
    lock2 = c3_blind.lock_round(
        pkg2,
        submissions=r2_subs,
        tie_breakers=r2_ties,
        approval_record=r2_approval,
        capture=capture,
        lock_path=lock2_path,
    )
    adj = c3_blind.unblind_locked(
        lock1,
        lock2,
        round1_mapping_path=map_r1,
        round2_mapping_path=map_r2,
        round1_sheet_path=pkg1.sheet_json_path,
        round2_sheet_path=pkg2.sheet_json_path,
    )
    by_claim = {row.claim_id: row for row in adj.fact_adjudications}
    assert by_claim["claim-1"].factual_correctness == "correct"
    assert by_claim["claim-1"].interpretation_valid == "invalid"
    assert by_claim["claim-1"].disagreed is True
    assert by_claim["claim-1"].resolved_by == "R2T"

    # 7. CLI --c3-action unblind requires both sheet paths and catches tampered sheet.
    for omitted in ("--round1-sheet-path", "--round2-sheet-path"):
        cmd = [
            PY_EXE,
            str(REPO_ROOT / "scripts" / "claim_verification.py"),
            "--mode", "c3_v2",
            "--c3-action", "unblind",
            "--round1-lock-path", str(lock1_path),
            "--round1-mapping-path", str(map_r1),
            "--round1-sheet-path", str(pkg1.sheet_json_path),
            "--round2-lock-path", str(lock2_path),
            "--round2-mapping-path", str(map_r2),
            "--round2-sheet-path", str(pkg2.sheet_json_path),
            "--output-dir", str(tmp_path / f"cli_miss_{omitted}"),
        ]
        idx = cmd.index(omitted)
        del cmd[idx : idx + 2]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        assert proc.returncode != 0
        assert omitted in proc.stderr

    orig_r2_bytes = pkg2.sheet_json_path.read_bytes()
    pkg2.sheet_json_path.write_bytes(orig_r2_bytes + b" ")
    try:
        tamper_proc = subprocess.run(
            [
                PY_EXE,
                str(REPO_ROOT / "scripts" / "claim_verification.py"),
                "--mode", "c3_v2",
                "--c3-action", "unblind",
                "--round1-lock-path", str(lock1_path),
                "--round1-mapping-path", str(map_r1),
                "--round1-sheet-path", str(pkg1.sheet_json_path),
                "--round2-lock-path", str(lock2_path),
                "--round2-mapping-path", str(map_r2),
                "--round2-sheet-path", str(pkg2.sheet_json_path),
                "--output-dir", str(tmp_path / "cli_tampered_r2"),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert tamper_proc.returncode != 0
        assert "digest" in tamper_proc.stderr
    finally:
        pkg2.sheet_json_path.write_bytes(orig_r2_bytes)
