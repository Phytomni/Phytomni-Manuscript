"""Independent C3 v2 capture reconstruction, pairing, and isolation tests."""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from scripts import audit_common
from scripts import c3_capture
from scripts import c3_contract as c3
from scripts import claim_verification as cv

REPO_ROOT = Path(__file__).resolve().parents[1]
PACK = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "contracts"
    / "bot"
    / "claim-evidence"
    / "v2"
)


def _read_fixture_bytes(rel_path: str) -> bytes:
    return (PACK / rel_path).read_bytes()


def _load_fixture_json(rel_path: str) -> dict[str, Any]:
    return json.loads(_read_fixture_bytes(rel_path).decode("utf-8"))


def _canon_bytes(obj: Any) -> bytes:
    return audit_common.canonical_json_bytes(obj)


def _bundle_to_jsonl_lines(
    bundle: dict[str, Any],
    *,
    batch_id: str,
    record_seq: int,
    provenance_scope: str,
    override_sha: str | None = None,
) -> list[bytes]:
    canon = _canon_bytes(bundle)
    digest = override_sha or audit_common.sha256_bytes(canon)
    state = (
        "empty"
        if bundle["claim_count"] == 0 and bundle["row_count"] == 0
        else "present"
    )
    lines: list[dict[str, Any]] = [
        {
            "schema_version": 2,
            "batch_id": batch_id,
            "record_seq": record_seq,
            "line_seq": 1,
            "provenance_scope": provenance_scope,
            "bundle_state": state,
            "line_type": "header",
            "answer_identity": bundle["answer_identity"],
            "verification_id": bundle["verification_id"],
            "record_kind": bundle["record_kind"],
            "parent_verification_id": bundle["parent_verification_id"],
            "inventory_status": bundle["inventory_status"],
            "verification_status": bundle["verification_status"],
            "incomplete_reason": bundle["incomplete_reason"],
            "claim_count": bundle["claim_count"],
            "row_count": bundle["row_count"],
            "content_sha256": digest,
        }
    ]
    seq = 1
    for claim in bundle["claim_inventory"]:
        seq += 1
        lines.append(
            {
                "schema_version": 2,
                "batch_id": batch_id,
                "record_seq": record_seq,
                "line_seq": seq,
                "provenance_scope": provenance_scope,
                "bundle_state": state,
                "line_type": "claim",
                "verification_id": bundle["verification_id"],
                "claim": claim,
            }
        )
    for row in bundle["claim_evidence"]:
        seq += 1
        lines.append(
            {
                "schema_version": 2,
                "batch_id": batch_id,
                "record_seq": record_seq,
                "line_seq": seq,
                "provenance_scope": provenance_scope,
                "bundle_state": state,
                "line_type": "evidence",
                "verification_id": bundle["verification_id"],
                "evidence": row,
            }
        )
    seq += 1
    lines.append(
        {
            "schema_version": 2,
            "batch_id": batch_id,
            "record_seq": record_seq,
            "line_seq": seq,
            "provenance_scope": provenance_scope,
            "bundle_state": state,
            "line_type": "end",
            "verification_id": bundle["verification_id"],
            "claim_count": bundle["claim_count"],
            "row_count": bundle["row_count"],
            "line_count": seq,
            "content_sha256": digest,
        }
    )
    return [_canon_bytes(line) for line in lines]


def _make_bundle(
    *,
    answer_text: str,
    answer_identity: dict[str, Any],
    verification_id: str,
    record_kind: str = "initial",
    parent_verification_id: str | None = None,
    scope_summary: str = "Synthetic verification scope.",
    inventory_status: str = "complete",
    verification_status: str = "complete",
    incomplete_reason: str | None = None,
    material_summary: list[dict[str, Any]] | None = None,
    claims: list[dict[str, Any]] | None = None,
    evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ans_sha = audit_common.sha256_bytes(answer_text.encode("utf-8"))
    ident = dict(answer_identity)
    ident["answer_sha256"] = ans_sha
    claim_list = [] if claims is None else claims
    row_list = [] if evidence is None else evidence
    return {
        "schema_version": 2,
        "answer_identity": ident,
        "verification_id": verification_id,
        "record_kind": record_kind,
        "parent_verification_id": parent_verification_id,
        "scope_summary": scope_summary,
        "inventory_status": inventory_status,
        "verification_status": verification_status,
        "incomplete_reason": incomplete_reason,
        "claim_count": len(claim_list),
        "row_count": len(row_list),
        "material_summary": [] if material_summary is None else material_summary,
        "claim_inventory": claim_list,
        "claim_evidence": row_list,
    }


def _meta_for(bundle: dict[str, Any], answer_text: str | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "scope_summary": bundle["scope_summary"],
        "material_summary": bundle["material_summary"],
    }
    if answer_text is not None:
        meta["answer_text"] = answer_text
    return meta


def _registry_entry_for(
    bundle: dict[str, Any],
    *,
    question_id: str,
    condition: str = "default",
    replicate_id: str = "r1",
    expected_state: str = "any",
    rebound_from: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ident = bundle["answer_identity"]
    entry_ident: dict[str, Any]
    primary_rev: int | None
    if ident["kind"] == "v2":
        entry_ident = {
            "kind": "v2",
            "execution_id": ident["execution_id"],
            "message_id": ident["message_id"],
        }
        primary_rev = ident["output_revision"]
    else:
        entry_ident = {
            "kind": "non_v2",
            "answer_id": ident["answer_id"],
        }
        primary_rev = None
    entry: dict[str, Any] = {
        "question_id": question_id,
        "condition": condition,
        "replicate_id": replicate_id,
        "answer_identity": entry_ident,
        "primary_revision": primary_rev,
        "expected_state": expected_state,
    }
    if rebound_from is not None:
        entry["rebound_from"] = rebound_from
    return entry


def test_capture_identity() -> None:
    vectors = _load_fixture_json("expected/vectors.json")
    s4 = _load_fixture_json("fixtures/valid/s4_two_claims_same_doc_bundle.json")
    s5 = _load_fixture_json(
        "fixtures/valid/s5_contradict_and_unsupported_bundle.json"
    )
    empty = _load_fixture_json("fixtures/valid/empty_inventory_bundle.json")
    s6 = _load_fixture_json("fixtures/valid/s6_legacy_uncollected.json")

    # 1. Dual provenance (stream + history) for identical primary answer -> 1 sample
    stream_lines = _bundle_to_jsonl_lines(
        s4, batch_id="batch-dual", record_seq=1, provenance_scope="stream"
    )
    history_lines = _bundle_to_jsonl_lines(
        s4, batch_id="batch-dual", record_seq=2, provenance_scope="history"
    )
    reg_dual = {
        "entries": [_registry_entry_for(s4, question_id="Q-S4")],
        "bundle_metadata": {
            s4["verification_id"]: _meta_for(s4, vectors["answers"]["s4_non_v2"])
        },
    }
    res_dual = c3_capture.read_capture(stream_lines + history_lines, reg_dual)
    assert len(res_dual.samples) == 1
    assert res_dual.samples[0].question_id == "Q-S4"
    assert res_dual.samples[0].provenances == ("history", "stream")
    assert res_dual.samples[0].digest_verified is True
    assert res_dual.samples[0].claim_count == 2
    assert res_dual.samples[0].row_count == 2
    assert not res_dual.conflicts
    assert not res_dual.unknown
    assert not res_dual.unmatched

    # 2. Conflicting dual provenance (stream vs history disagree) -> quarantine BOTH
    s4_tampered = copy.deepcopy(s4)
    s4_tampered["claim_evidence"][0]["snippet"] = "Tampered contradictory snippet."
    bad_history_lines = _bundle_to_jsonl_lines(
        s4_tampered,
        batch_id="batch-conflict",
        record_seq=2,
        provenance_scope="history",
        override_sha=audit_common.canonical_json_digest(s4),
    )
    good_stream_lines = _bundle_to_jsonl_lines(
        s4, batch_id="batch-conflict", record_seq=1, provenance_scope="stream"
    )
    res_conflict = c3_capture.read_capture(
        good_stream_lines + bad_history_lines,
        {
            "entries": [_registry_entry_for(s4, question_id="Q-S4")],
        },
    )
    assert len(res_conflict.samples) == 0
    assert len(res_conflict.conflicts) == 2
    assert {c.provenance_scope for c in res_conflict.conflicts} == {
        "stream",
        "history",
    }
    assert len(res_conflict.unmatched) == 1

    # 3. Same answer_sha256 (identical text), different answer identities -> 2 samples
    shared_text = "OsSYN1 increases drought survival."
    b_a = _make_bundle(
        answer_text=shared_text,
        answer_identity={"kind": "non_v2", "answer_id": "ans-same-text-A"},
        verification_id="ver-same-A",
        verification_status="not_requested",
    )
    b_b = _make_bundle(
        answer_text=shared_text,
        answer_identity={"kind": "non_v2", "answer_id": "ans-same-text-B"},
        verification_id="ver-same-B",
        verification_status="not_requested",
    )
    assert b_a["answer_identity"]["answer_sha256"] == (
        b_b["answer_identity"]["answer_sha256"]
    )
    res_same_text = c3_capture.read_capture(
        [_canon_bytes(b_a), _canon_bytes(b_b)],
        {
            "entries": [
                _registry_entry_for(b_a, question_id="Q-SAME-A"),
                _registry_entry_for(b_b, question_id="Q-SAME-B"),
            ]
        },
    )
    assert len(res_same_text.samples) == 2
    assert {s.question_id for s in res_same_text.samples} == {
        "Q-SAME-A",
        "Q-SAME-B",
    }

    # 4. Truncated group (missing end line) -> quarantined & unmatched
    trunc_lines = stream_lines[:-1]
    res_trunc = c3_capture.read_capture(trunc_lines, reg_dual)
    assert len(res_trunc.samples) == 0
    assert any(c.reason_code == "truncated_group" for c in res_trunc.conflicts)
    assert len(res_trunc.unmatched) == 1

    # 5. Missing middle row -> quarantined & unmatched
    missing_row_lines = stream_lines[:2] + stream_lines[3:]
    res_gap = c3_capture.read_capture(missing_row_lines, reg_dual)
    assert len(res_gap.samples) == 0
    assert len(res_gap.conflicts) == 1
    assert len(res_gap.unmatched) == 1

    # 6. Tampered content digest (verified against bundle_metadata) -> quarantined
    tampered_s4 = copy.deepcopy(s4)
    tampered_s4["claim_inventory"][0]["text"] = "Tampered claim statement."
    tampered_s4["claim_evidence"][0]["text"] = "Tampered claim statement."
    tampered_lines = _bundle_to_jsonl_lines(
        tampered_s4,
        batch_id="batch-tamper",
        record_seq=1,
        provenance_scope="stream",
        override_sha=audit_common.canonical_json_digest(s4),
    )
    res_tamper = c3_capture.read_capture(tampered_lines, reg_dual)
    assert len(res_tamper.samples) == 0
    assert any(c.reason_code == "digest_mismatch" for c in res_tamper.conflicts)
    assert len(res_tamper.unmatched) == 1

    # 7. Unknown question_id -> quarantined in unknown, NEVER inferred from text
    res_unknown = c3_capture.read_capture(
        [_canon_bytes(s4)],
        {"entries": [_registry_entry_for(s5, question_id="Q-S5")]},
    )
    assert len(res_unknown.samples) == 0
    assert len(res_unknown.unknown) == 1
    assert res_unknown.unknown[0].reason_code == "unknown_question"
    assert len(res_unknown.unmatched) == 1

    # 8. S4 empty bundle (0 claims, 0 rows) is valid captured sample (NOT rejected!)
    res_empty = c3_capture.read_capture(
        _bundle_to_jsonl_lines(
            empty, batch_id="batch-empty", record_seq=1, provenance_scope="history"
        ),
        {
            "entries": [_registry_entry_for(empty, question_id="Q-EMPTY")],
            "bundle_metadata": {
                empty["verification_id"]: _meta_for(
                    empty, vectors["answers"]["empty_v2"]
                )
            },
        },
    )
    assert len(res_empty.samples) == 1
    assert res_empty.samples[0].bundle_state == "empty"
    assert res_empty.samples[0].inventory_status == "complete"
    assert res_empty.samples[0].claim_count == 0
    assert res_empty.samples[0].row_count == 0
    assert not res_empty.unverified
    assert not res_empty.conflicts

    # 9. S5 unsupported row with doc_id=None, contradicts, and D32 inaccessible citation
    res_s5 = c3_capture.read_capture(
        [_canon_bytes(s5)],
        {"entries": [_registry_entry_for(s5, question_id="Q-S5")]},
    )
    assert len(res_s5.samples) == 1
    s5_sample = res_s5.samples[0]
    assert s5_sample.claim_count == 6
    assert s5_sample.row_count == 4
    null_doc_rows = [r for r in s5_sample.evidence if r["doc_id"] is None]
    assert len(null_doc_rows) == 1
    assert null_doc_rows[0]["relation"] == "unsupported"
    assert any(r["relation"] == "contradicts" for r in s5_sample.evidence)
    d32_cits = [
        cit
        for c in s5_sample.claims
        for occ in c["occurrences"]
        for cit in occ["original_citations"]
        if cit["accessibility"] == "inaccessible"
    ]
    assert len(d32_cits) == 1
    assert d32_cits[0]["relation"] is None
    assert d32_cits[0]["inaccessible_reason"] == "license_restricted"

    # 10. S6 legacy uncollected is distinct from S4 empty (captured in unverified)
    res_s6 = c3_capture.read_capture(
        [_canon_bytes(s6)],
        {
            "entries": [
                {
                    "question_id": "Q-S6",
                    "condition": "legacy",
                    "replicate_id": "r1",
                    "answer_identity": {
                        "kind": "v2",
                        "execution_id": s6["answer_identity"]["execution_id"],
                        "message_id": s6["answer_identity"]["message_id"],
                    },
                    "primary_revision": s6["answer_identity"]["output_revision"],
                    "expected_state": "unverified",
                }
            ]
        },
    )
    assert len(res_s6.samples) == 0
    assert len(res_s6.unverified) == 1
    assert res_s6.unverified[0].bundle_state == "unverified"
    assert res_s6.unverified[0].inventory_status == "not_collected"
    assert res_s6.unverified[0].incomplete_reason == "legacy_not_collected"
    assert res_s6.unverified[0].verification_id is None
    assert not res_s6.unmatched
    assert not res_s6.conflicts

    # If slot strictly expects collected data, S6 stays unverified AND slot is unmatched
    res_s6_expect_collected = c3_capture.read_capture(
        [_canon_bytes(s6)],
        {
            "entries": [
                {
                    "question_id": "Q-S6",
                    "condition": "strict",
                    "replicate_id": "r1",
                    "answer_identity": {
                        "kind": "v2",
                        "execution_id": s6["answer_identity"]["execution_id"],
                        "message_id": s6["answer_identity"]["message_id"],
                    },
                    "primary_revision": s6["answer_identity"]["output_revision"],
                    "expected_state": "collected",
                }
            ]
        },
    )
    assert len(res_s6_expect_collected.samples) == 0
    assert len(res_s6_expect_collected.unverified) == 1
    assert len(res_s6_expect_collected.unmatched) == 1
    assert res_s6_expect_collected.unmatched[0].reason_code == "legacy_uncollected"


def test_s19_s20_revision_selection_and_draft_renumbering() -> None:
    vectors = _load_fixture_json("expected/vectors.json")
    s19_bundle = c3.reconstruct_s19_bundle(
        _read_fixture_bytes("fixtures/valid/s19_size_boundary_recipe.json")
    )
    s19_canon = _canon_bytes(s19_bundle)
    assert len(s19_canon) > 16384

    rev1 = _load_fixture_json("fixtures/valid/s20_cross_revision_bundle_rev1.json")
    rev2 = _load_fixture_json("fixtures/valid/s20_cross_revision_bundle_rev2.json")

    # S19 >16 KiB UTF-8 bundle via JSONL + S20 late rev 1 archived while rev 2 is active primary
    s19_lines = _bundle_to_jsonl_lines(
        s19_bundle, batch_id="batch-s19", record_seq=1, provenance_scope="history"
    )
    rev2_lines = _bundle_to_jsonl_lines(
        rev2, batch_id="batch-s20", record_seq=1, provenance_scope="stream"
    )
    rev1_lines = _bundle_to_jsonl_lines(
        rev1, batch_id="batch-s20", record_seq=2, provenance_scope="stream"
    )
    res = c3_capture.read_capture(
        s19_lines + rev2_lines + rev1_lines,
        {
            "entries": [
                _registry_entry_for(s19_bundle, question_id="Q-S19"),
                _registry_entry_for(rev2, question_id="Q-S20"),
            ],
            "bundle_metadata": {
                s19_bundle["verification_id"]: _meta_for(s19_bundle),
                rev2["verification_id"]: _meta_for(
                    rev2, vectors["answers"]["s20_rev2"]
                ),
                rev1["verification_id"]: _meta_for(
                    rev1, vectors["answers"]["s20_rev1"]
                ),
            },
        },
    )
    assert len(res.samples) == 2
    by_q = {s.question_id: s for s in res.samples}
    assert by_q["Q-S19"].row_count == 56
    assert by_q["Q-S19"].digest_verified is True
    assert by_q["Q-S19"].content_sha256 == (
        vectors["s19_recipe_expected"]["expected_content_sha256"]
    )
    assert by_q["Q-S20"].verification_id == "ver-s20-r2"
    assert by_q["Q-S20"].answer_identity["output_revision"] == 2
    assert len(res.archived) == 1
    assert res.archived[0].verification_id == "ver-s20-r1"
    assert res.archived[0].role == "archived_revision"
    assert not res.unmatched
    assert not res.conflicts

    # Missing pre-registered primary revision (rev 2) -> unmatched, NO substitution by rev 1!
    res_missing_primary = c3_capture.read_capture(
        rev1_lines,
        {
            "entries": [_registry_entry_for(rev2, question_id="Q-S20")],
            "bundle_metadata": {
                rev1["verification_id"]: _meta_for(
                    rev1, vectors["answers"]["s20_rev1"]
                )
            },
        },
    )
    assert len(res_missing_primary.samples) == 0
    assert len(res_missing_primary.archived) == 1
    assert res_missing_primary.archived[0].verification_id == "ver-s20-r1"
    assert len(res_missing_primary.unmatched) == 1
    assert res_missing_primary.unmatched[0].reason_code == "missing_group"

    # Review draft + pure citation-renumbering final revision -> 1 primary sample
    draft = _make_bundle(
        answer_text="Gene X boosts yield [2].",
        answer_identity={
            "kind": "v2",
            "execution_id": "exec-rev-001",
            "message_id": "msg-rev-001",
            "output_revision": 1,
        },
        verification_id="ver-draft-r1",
        verification_status="not_requested",
    )
    final = _make_bundle(
        answer_text="Gene X boosts yield [1].",
        answer_identity={
            "kind": "v2",
            "execution_id": "exec-rev-001",
            "message_id": "msg-rev-001",
            "output_revision": 2,
        },
        verification_id="ver-final-r2",
        verification_status="not_requested",
    )
    res_rebind = c3_capture.read_capture(
        [_canon_bytes(draft), _canon_bytes(final)],
        {
            "entries": [
                _registry_entry_for(
                    final,
                    question_id="Q-REVIEW",
                    rebound_from=[
                        {
                            "kind": "v2",
                            "execution_id": "exec-rev-001",
                            "message_id": "msg-rev-001",
                            "output_revision": 1,
                            "verification_id": "ver-draft-r1",
                            "reason": "citation_renumber",
                        }
                    ],
                )
            ]
        },
    )
    assert len(res_rebind.samples) == 1
    assert res_rebind.samples[0].verification_id == "ver-final-r2"
    assert len(res_rebind.archived) == 1
    assert res_rebind.archived[0].verification_id == "ver-draft-r1"
    assert res_rebind.archived[0].role == "draft_rebound"
    assert not res_rebind.unmatched


def test_supplement_recheck_denominator_and_swapped_id_rejection() -> None:
    ans_text = "Alpha raises height [1]. Beta lowers mass."
    ans_sha = audit_common.sha256_bytes(ans_text.encode("utf-8"))
    ident = {
        "kind": "v2",
        "execution_id": "exec-supp-001",
        "message_id": "msg-supp-001",
        "output_revision": 1,
    }
    mat = [
        {
            "doc_id": "doc-a",
            "version": "v1",
            "version_source": "upstream",
            "version_byte_length": None,
            "material_type": "paper",
            "source_channels": ["retrieval"],
            "acquisition_scope": "full_text",
        }
    ]
    parent_claims = [
        {
            "claim_id": "claim-A",
            "text": "Alpha raises height.",
            "qualifiers": ["drought"],
            "in_target_scope": True,
            "scope_status": "in_scope",
            "check_status": "complete",
            "has_conflict": False,
            "incomplete_reason": None,
            "parent_binding": None,
            "occurrences": [
                {
                    "occurrence_id": "occ-A",
                    "quote": "Alpha raises height [1].",
                    "context": ans_text,
                    "start": 0,
                    "end": 24,
                    "section_id": "sec-1",
                    "candidate_locators": [],
                    "original_citations": [
                        {
                            "citation_ref": "[1]",
                            "doc_id": "doc-a",
                            "version": "v1",
                            "version_source": "upstream",
                            "version_byte_length": None,
                            "accessibility": "accessible",
                            "inaccessible_reason": None,
                            "relation": "related_only",
                        }
                    ],
                }
            ],
        },
        {
            "claim_id": "claim-B",
            "text": "Beta lowers mass.",
            "qualifiers": ["salinity"],
            "in_target_scope": True,
            "scope_status": "in_scope",
            "check_status": "complete",
            "has_conflict": False,
            "incomplete_reason": None,
            "parent_binding": None,
            "occurrences": [
                {
                    "occurrence_id": "occ-B",
                    "quote": "Beta lowers mass.",
                    "context": ans_text,
                    "start": 25,
                    "end": 42,
                    "section_id": "sec-2",
                    "candidate_locators": [],
                    "original_citations": [],
                }
            ],
        },
    ]
    parent = _make_bundle(
        answer_text=ans_text,
        answer_identity=ident,
        verification_id="ver-parent",
        material_summary=mat,
        claims=parent_claims,
        evidence=[
            {
                "claim_id": "claim-A",
                "text": "Alpha raises height.",
                "doc_id": "doc-a",
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "p1",
                "relation": "related_only",
                "snippet": "Alpha context.",
                "doc_title": "Doc A",
                "verification_origin": "auto_suggested",
                "associations": [
                    {"occurrence_id": "occ-A", "source_scope": "original_citation"}
                ],
            }
        ],
    )

    valid_supp_claims = copy.deepcopy(parent_claims)
    valid_supp_claims[0]["parent_binding"] = {
        "parent_claim_id": "claim-A",
        "selected_occurrence_ids": ["occ-A"],
        "answer_sha256": ans_sha,
    }
    valid_supp_claims[1]["parent_binding"] = {
        "parent_claim_id": "claim-B",
        "selected_occurrence_ids": ["occ-B"],
        "answer_sha256": ans_sha,
    }
    valid_supp = _make_bundle(
        answer_text=ans_text,
        answer_identity=ident,
        verification_id="ver-supp-ok",
        record_kind="supplement",
        parent_verification_id="ver-parent",
        material_summary=mat,
        claims=valid_supp_claims,
        evidence=[
            {
                "claim_id": "claim-A",
                "text": "Alpha raises height.",
                "doc_id": "doc-a",
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "p2",
                "relation": "supports",
                "snippet": "Alpha confirmed.",
                "doc_title": "Doc A",
                "verification_origin": "auto_suggested",
                "associations": [
                    {"occurrence_id": "occ-A", "source_scope": "supplement"}
                ],
            }
        ],
    )
    recheck = _make_bundle(
        answer_text=ans_text,
        answer_identity=ident,
        verification_id="ver-recheck-1",
        record_kind="recheck",
        parent_verification_id="ver-parent",
        material_summary=mat,
        claims=copy.deepcopy(parent_claims),
        evidence=[],
    )
    reg = {"entries": [_registry_entry_for(parent, question_id="Q-SUPP")]}

    res_ok = c3_capture.read_capture(
        [_canon_bytes(parent), _canon_bytes(valid_supp), _canon_bytes(recheck)],
        reg,
    )
    # Neither supplement nor recheck may inflate the primary sample denominator!
    assert len(res_ok.samples) == 1
    assert res_ok.samples[0].verification_id == "ver-parent"
    assert len(res_ok.supplements) == 1
    assert res_ok.supplements[0].verification_id == "ver-supp-ok"
    assert res_ok.supplements[0].parent_bindings_verified is True
    assert len(res_ok.rechecks) == 1
    assert res_ok.rechecks[0].verification_id == "ver-recheck-1"
    assert not res_ok.rejected_supplements
    assert not res_ok.conflicts

    # Swapped parent_claim_id between claim A and claim B -> REJECTED!
    swapped_claims = copy.deepcopy(valid_supp_claims)
    swapped_claims[0]["parent_binding"]["parent_claim_id"] = "claim-B"
    swapped_claims[1]["parent_binding"]["parent_claim_id"] = "claim-A"
    swapped_supp = _make_bundle(
        answer_text=ans_text,
        answer_identity=ident,
        verification_id="ver-supp-swapped",
        record_kind="supplement",
        parent_verification_id="ver-parent",
        material_summary=mat,
        claims=swapped_claims,
        evidence=[],
    )
    res_swap = c3_capture.read_capture(
        [_canon_bytes(parent), _canon_bytes(swapped_supp)], reg
    )
    assert len(res_swap.samples) == 1
    assert len(res_swap.supplements) == 0
    assert len(res_swap.rejected_supplements) == 1
    assert res_swap.rejected_supplements[0].reason_code == "supplement_mismatch"

    # Qualifier drift on supplement claim -> REJECTED!
    qual_claims = copy.deepcopy(valid_supp_claims)
    qual_claims[0]["qualifiers"] = ["heat"]
    qual_supp = _make_bundle(
        answer_text=ans_text,
        answer_identity=ident,
        verification_id="ver-supp-qual",
        record_kind="supplement",
        parent_verification_id="ver-parent",
        material_summary=mat,
        claims=qual_claims,
        evidence=[],
    )
    res_qual = c3_capture.read_capture(
        [_canon_bytes(parent), _canon_bytes(qual_supp)], reg
    )
    assert len(res_qual.supplements) == 0
    assert len(res_qual.rejected_supplements) == 1

    # Cross-answer / mismatched answer_sha256 supplement -> REJECTED!
    other_text = "Completely different answer."
    other_supp_claims = copy.deepcopy(valid_supp_claims)
    other_ans_sha = audit_common.sha256_bytes(other_text.encode("utf-8"))
    other_supp_claims[0]["parent_binding"]["answer_sha256"] = other_ans_sha
    other_supp_claims[1]["parent_binding"]["answer_sha256"] = other_ans_sha
    cross_ans_supp = _make_bundle(
        answer_text=other_text,
        answer_identity={
            "kind": "v2",
            "execution_id": "exec-other",
            "message_id": "msg-other",
            "output_revision": 1,
        },
        verification_id="ver-supp-cross-ans",
        record_kind="supplement",
        parent_verification_id="ver-parent",
        material_summary=mat,
        claims=other_supp_claims,
        evidence=[],
    )
    res_cross = c3_capture.read_capture(
        [_canon_bytes(parent), _canon_bytes(cross_ans_supp)], reg
    )
    assert len(res_cross.supplements) == 0
    assert len(res_cross.rejected_supplements) == 1

    # Swapped occurrence quote/span even when IDs look aligned -> REJECTED!
    occ_swap_claims = copy.deepcopy(valid_supp_claims)
    occ_swap_claims[0]["occurrences"][0]["quote"] = "Beta lowers mass."
    occ_swap_claims[0]["occurrences"][0]["start"] = 25
    occ_swap_claims[0]["occurrences"][0]["end"] = 42
    occ_swap_supp = _make_bundle(
        answer_text=ans_text,
        answer_identity=ident,
        verification_id="ver-supp-occ-swap",
        record_kind="supplement",
        parent_verification_id="ver-parent",
        material_summary=mat,
        claims=occ_swap_claims,
        evidence=[],
    )
    res_occ_swap = c3_capture.read_capture(
        [_canon_bytes(parent), _canon_bytes(occ_swap_supp)], reg
    )
    assert len(res_occ_swap.supplements) == 0
    assert len(res_occ_swap.rejected_supplements) == 1

    # Duplicate parent_claim_id binding (two supplement claims -> one parent claim) -> REJECTED!
    dup_bind_claims = copy.deepcopy(valid_supp_claims)
    dup_bind_claims[1]["parent_binding"] = copy.deepcopy(
        dup_bind_claims[0]["parent_binding"]
    )
    dup_bind_supp = _make_bundle(
        answer_text=ans_text,
        answer_identity=ident,
        verification_id="ver-supp-dup-bind",
        record_kind="supplement",
        parent_verification_id="ver-parent",
        material_summary=mat,
        claims=dup_bind_claims,
        evidence=[],
    )
    res_dup_bind = c3_capture.read_capture(
        [_canon_bytes(parent), _canon_bytes(dup_bind_supp)], reg
    )
    assert len(res_dup_bind.supplements) == 0
    assert len(res_dup_bind.rejected_supplements) == 1


def test_cross_scope_jsonl_splice_and_legacy_alias_rejection() -> None:
    s4 = _load_fixture_json("fixtures/valid/s4_two_claims_same_doc_bundle.json")
    raw_lines = _bundle_to_jsonl_lines(
        s4, batch_id="batch-splice", record_seq=1, provenance_scope="stream"
    )
    spliced: list[bytes] = []
    for idx, line in enumerate(raw_lines):
        obj = json.loads(line.decode("utf-8"))
        if idx == 2:
            obj["provenance_scope"] = "history"
        spliced.append(_canon_bytes(obj))

    reg = {"entries": [_registry_entry_for(s4, question_id="Q-S4")]}
    res_splice = c3_capture.read_capture(spliced, reg)
    assert len(res_splice.samples) == 0
    assert any(
        c.reason_code == "cross_scope_splice" for c in res_splice.conflicts
    )
    assert len(res_splice.unmatched) == 1

    # Legacy aliases rejected in v2 raw bundle and in registry
    bad_bundle = copy.deepcopy(s4)
    bad_bundle["claim_inventory"][0]["claim_text"] = "legacy alias"
    res_alias = c3_capture.read_capture([_canon_bytes(bad_bundle)], reg)
    assert len(res_alias.samples) == 0
    assert any(c.reason_code == "invalid_format" for c in res_alias.conflicts)

    with pytest.raises(c3.C3ContractError):
        c3_capture.read_capture([], {"entries": [], "claims": []})


def _split_jsonl_bytes(raw: bytes) -> list[bytes]:
    text = raw.decode("utf-8")
    if not text:
        return []
    has_trailing_lf = text.endswith("\n")
    trimmed = text[:-1] if has_trailing_lf else text
    parts = trimmed.split("\n")
    last = len(parts) - 1
    return [
        (
            line[:-1]
            if (i < last or has_trailing_lf) and line.endswith("\r")
            else line
        ).encode("utf-8")
        for i, line in enumerate(parts)
    ]


def test_web_export_sequence_jsonl_and_missing_group() -> None:
    raw_jsonl = _read_fixture_bytes("fixtures/valid/web_export_sequence.jsonl")
    vectors = _load_fixture_json("expected/vectors.json")
    s4 = _load_fixture_json("fixtures/valid/s4_two_claims_same_doc_bundle.json")
    empty = _load_fixture_json("fixtures/valid/empty_inventory_bundle.json")
    s6 = _load_fixture_json("fixtures/valid/s6_legacy_uncollected.json")

    reg = {
        "entries": [
            _registry_entry_for(s4, question_id="Q-S4"),
            _registry_entry_for(empty, question_id="Q-EMPTY"),
            {
                "question_id": "Q-S6",
                "condition": "legacy",
                "replicate_id": "r1",
                "answer_identity": {
                    "kind": "v2",
                    "execution_id": s6["answer_identity"]["execution_id"],
                    "message_id": s6["answer_identity"]["message_id"],
                },
                "primary_revision": s6["answer_identity"]["output_revision"],
                "expected_state": "unverified",
            },
            {
                "question_id": "Q-MISSING",
                "condition": "default",
                "replicate_id": "r1",
                "answer_identity": {"kind": "non_v2", "answer_id": "ans-absent"},
                "primary_revision": None,
            },
        ],
        "bundle_metadata": {
            s4["verification_id"]: _meta_for(s4, vectors["answers"]["s4_non_v2"]),
            empty["verification_id"]: _meta_for(
                empty, vectors["answers"]["empty_v2"]
            ),
        },
    }
    res = c3_capture.read_capture(_split_jsonl_bytes(raw_jsonl), reg)
    assert len(res.samples) == 2
    assert {s.question_id for s in res.samples} == {"Q-S4", "Q-EMPTY"}
    assert all(s.digest_verified is True for s in res.samples)
    assert len(res.unverified) == 1
    assert res.unverified[0].question_id == "Q-S6"
    assert len(res.unmatched) == 1
    assert res.unmatched[0].question_id == "Q-MISSING"
    assert res.unmatched[0].reason_code == "missing_group"
    assert not res.conflicts
    assert not res.unknown


def test_independence_and_claim_verification_v2_wiring(tmp_path: Path) -> None:
    # AST guard: zero imports from Phytomni-Bot packages in c3_capture.py
    src = (REPO_ROOT / "scripts" / "c3_capture.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "mcp_server_phytomni" not in alias.name
                assert "mcp_client_phytomni" not in alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert "mcp_server_phytomni" not in node.module
            assert "mcp_client_phytomni" not in node.module

    # Standalone script import check
    proc = subprocess.run(
        [sys.executable, "-S", str(REPO_ROOT / "scripts" / "c3_capture.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr

    # claim_verification v2 wiring (CLI + API) keeps v1 completely isolated
    s5 = _load_fixture_json(
        "fixtures/valid/s5_contradict_and_unsupported_bundle.json"
    )
    capture_file = tmp_path / "capture.jsonl"
    capture_file.write_bytes(
        b"\n".join(
            _bundle_to_jsonl_lines(
                s5, batch_id="batch-cli", record_seq=1, provenance_scope="stream"
            )
        )
        + b"\n"
    )
    reg_file = tmp_path / "registry.json"
    reg_file.write_text(
        json.dumps(
            {
                "entries": [_registry_entry_for(s5, question_id="Q-S5")],
                "bundle_metadata": {s5["verification_id"]: _meta_for(s5)},
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "c3_out"
    cli_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "claim_verification.py"),
            "--mode",
            "c3_v2",
            "--capture-input",
            str(capture_file),
            "--registry-json",
            str(reg_file),
            "--output-dir",
            str(out_dir),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert cli_proc.returncode == 0, cli_proc.stderr
    summary = json.loads(
        (out_dir / "c3_capture_result.json").read_text(encoding="utf-8")
    )
    assert summary["schema_version"] == 2
    assert len(summary["samples"]) == 1
    assert summary["samples"][0]["question_id"] == "Q-S5"
    assert summary["samples"][0]["claim_count"] == 6
    assert summary["samples"][0]["row_count"] == 4
    assert summary["samples"][0]["digest_verified"] is True
    assert (out_dir / "c3_capture_provenance.json").exists()

    def _assert_no_legacy_aliases(node: Any) -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                assert key not in c3.LEGACY_ALIASES, f"legacy alias leaked: {key}"
                _assert_no_legacy_aliases(val)
        elif isinstance(node, list):
            for item in node:
                _assert_no_legacy_aliases(item)

    _assert_no_legacy_aliases(summary)

    # Raw .json bundle file input also works via c3_v2 CLI
    raw_json_file = tmp_path / "raw_s5.json"
    raw_json_file.write_bytes(_canon_bytes(s5))
    raw_out = tmp_path / "c3_raw_out"
    raw_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "claim_verification.py"),
            "--mode",
            "c3_v2",
            "--capture-input",
            str(raw_json_file),
            "--registry-json",
            str(reg_file),
            "--output-dir",
            str(raw_out),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert raw_proc.returncode == 0, raw_proc.stderr
    raw_summary = json.loads(
        (raw_out / "c3_capture_result.json").read_text(encoding="utf-8")
    )
    assert len(raw_summary["samples"]) == 1
    assert raw_summary["samples"][0]["provenances"] == ["raw_bundle"]
    _assert_no_legacy_aliases(raw_summary)

    # Mixing legacy v1 flags with c3_v2 mode must fail cleanly
    mix_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "claim_verification.py"),
            "--mode",
            "c3_v2",
            "--claims-json",
            str(capture_file),
            "--capture-input",
            str(capture_file),
            "--registry-json",
            str(reg_file),
            "--output-dir",
            str(tmp_path / "bad_mix"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert mix_proc.returncode != 0


def test_adversarial_edge_cases() -> None:
    vectors = _load_fixture_json("expected/vectors.json")
    s4 = _load_fixture_json("fixtures/valid/s4_two_claims_same_doc_bundle.json")
    rev1 = _load_fixture_json("fixtures/valid/s20_cross_revision_bundle_rev1.json")
    rev2 = _load_fixture_json("fixtures/valid/s20_cross_revision_bundle_rev2.json")

    # 1. S20 ascending order (rev 1 before rev 2) picks rev 2 and archives rev 1
    rev1_lines = _bundle_to_jsonl_lines(
        rev1, batch_id="batch-asc", record_seq=1, provenance_scope="stream"
    )
    rev2_lines = _bundle_to_jsonl_lines(
        rev2, batch_id="batch-asc", record_seq=2, provenance_scope="stream"
    )
    res_asc = c3_capture.read_capture(
        rev1_lines + rev2_lines,
        {
            "entries": [_registry_entry_for(rev2, question_id="Q-S20")],
            "bundle_metadata": {
                rev1["verification_id"]: _meta_for(rev1, vectors["answers"]["s20_rev1"]),
                rev2["verification_id"]: _meta_for(rev2, vectors["answers"]["s20_rev2"]),
            },
        },
    )
    assert [s.verification_id for s in res_asc.samples] == ["ver-s20-r2"]
    assert [a.verification_id for a in res_asc.archived] == ["ver-s20-r1"]

    # 2. Rebound draft arriving without final revision stays archived; slot unmatched
    draft = _make_bundle(
        answer_text="Gene X boosts yield [2].",
        answer_identity={
            "kind": "v2",
            "execution_id": "exec-only-draft",
            "message_id": "msg-only-draft",
            "output_revision": 1,
        },
        verification_id="ver-only-draft",
        verification_status="not_requested",
    )
    final_stub = {
        "question_id": "Q-DRAFT-ONLY",
        "condition": "review",
        "replicate_id": "r1",
        "answer_identity": {
            "kind": "v2",
            "execution_id": "exec-only-draft",
            "message_id": "msg-only-draft",
        },
        "primary_revision": 2,
        "rebound_from": [
            {
                "kind": "v2",
                "execution_id": "exec-only-draft",
                "message_id": "msg-only-draft",
                "output_revision": 1,
                "verification_id": "ver-only-draft",
                "reason": "citation_renumber",
            }
        ],
    }
    res_draft_only = c3_capture.read_capture(
        [_canon_bytes(draft)], {"entries": [final_stub]}
    )
    assert len(res_draft_only.samples) == 0
    assert len(res_draft_only.archived) == 1
    assert res_draft_only.archived[0].role == "draft_rebound"
    assert len(res_draft_only.unmatched) == 1
    assert res_draft_only.unmatched[0].reason_code == "missing_group"

    # 3. Non-contiguous record_seq (1 and 3, missing 2) flags truncated_group
    rec3_lines = _bundle_to_jsonl_lines(
        rev2, batch_id="batch-gap", record_seq=3, provenance_scope="stream"
    )
    res_rec_gap = c3_capture.read_capture(
        _bundle_to_jsonl_lines(
            rev1, batch_id="batch-gap", record_seq=1, provenance_scope="stream"
        )
        + rec3_lines,
        {"entries": [_registry_entry_for(rev2, question_id="Q-S20")]},
    )
    assert any(
        c.reason_code == "truncated_group" and "record_seq" in c.detail
        for c in res_rec_gap.conflicts
    )

    # 4. Out-of-order and duplicate line_seq rejected as invalid_format
    s4_lines = _bundle_to_jsonl_lines(
        s4, batch_id="batch-ord", record_seq=1, provenance_scope="stream"
    )
    swapped_lines = [s4_lines[0], s4_lines[2], s4_lines[1]] + s4_lines[3:]
    res_ooo = c3_capture.read_capture(
        swapped_lines, {"entries": [_registry_entry_for(s4, question_id="Q-S4")]}
    )
    assert len(res_ooo.samples) == 0
    assert any(c.reason_code == "invalid_format" for c in res_ooo.conflicts)

    dup_lines = [s4_lines[0], s4_lines[1], s4_lines[1]] + s4_lines[2:]
    res_dup = c3_capture.read_capture(
        dup_lines, {"entries": [_registry_entry_for(s4, question_id="Q-S4")]}
    )
    assert len(res_dup.samples) == 0
    assert any(c.reason_code == "invalid_format" for c in res_dup.conflicts)

    # 5. stream + raw_bundle agreeing dedups to 1; raw_bundle catches tampered stream
    res_raw_stream = c3_capture.read_capture(
        s4_lines + [_canon_bytes(s4)],
        {"entries": [_registry_entry_for(s4, question_id="Q-S4")]},
    )
    assert len(res_raw_stream.samples) == 1
    assert res_raw_stream.samples[0].provenances == ("raw_bundle", "stream")
    assert res_raw_stream.samples[0].digest_verified is True

    # 6. Standalone JSONL without bundle_metadata marks digest_verified=False
    res_no_meta = c3_capture.read_capture(
        s4_lines, {"entries": [_registry_entry_for(s4, question_id="Q-S4")]}
    )
    assert len(res_no_meta.samples) == 1
    assert res_no_meta.samples[0].digest_verified is False

    # 7. Unregistered answer mentioning registered question_id stays unknown
    sneaky = _make_bundle(
        answer_text="Q-S4 OsSYN1 promotes elongation.",
        answer_identity={"kind": "non_v2", "answer_id": "ans-unregistered"},
        verification_id="ver-unregistered",
        verification_status="not_requested",
    )
    res_sneaky = c3_capture.read_capture(
        [_canon_bytes(sneaky)],
        {"entries": [_registry_entry_for(s4, question_id="Q-S4")]},
    )
    assert len(res_sneaky.samples) == 0
    assert len(res_sneaky.unknown) == 1

    # 8. Same verification_id reused across two different answer identities -> BOTH quarantined
    dup_ver_a = _make_bundle(
        answer_text="Answer A text.",
        answer_identity={"kind": "non_v2", "answer_id": "ans-v-a"},
        verification_id="ver-reused",
        verification_status="not_requested",
    )
    dup_ver_b = _make_bundle(
        answer_text="Answer B text.",
        answer_identity={"kind": "non_v2", "answer_id": "ans-v-b"},
        verification_id="ver-reused",
        verification_status="not_requested",
    )
    res_reused = c3_capture.read_capture(
        [_canon_bytes(dup_ver_a), _canon_bytes(dup_ver_b)],
        {
            "entries": [
                _registry_entry_for(dup_ver_a, question_id="Q-VA"),
                _registry_entry_for(dup_ver_b, question_id="Q-VB"),
            ]
        },
    )
    assert len(res_reused.samples) == 0
    assert len(res_reused.conflicts) == 2
    assert len(res_reused.unmatched) == 2

    # 9. Registry pin mismatch (expected_content_sha256) quarantines and unmatches
    pinned_entry = _registry_entry_for(s4, question_id="Q-S4")
    pinned_entry["expected_content_sha256"] = "0" * 64
    res_pin = c3_capture.read_capture(
        [_canon_bytes(s4)], {"entries": [pinned_entry]}
    )
    assert len(res_pin.samples) == 0
    assert any(c.reason_code == "digest_mismatch" for c in res_pin.conflicts)
    assert len(res_pin.unmatched) == 1

    # 10. Supplement selected_occurrence_ids cross-claim swap & missing parent -> rejected
    ans_text = "Fact one. Fact two."
    ans_sha = audit_common.sha256_bytes(ans_text.encode("utf-8"))
    ident = {
        "kind": "v2",
        "execution_id": "exec-occ",
        "message_id": "msg-occ",
        "output_revision": 1,
    }
    p_claims = [
        {
            "claim_id": "c-1",
            "text": "Fact one.",
            "qualifiers": [],
            "in_target_scope": True,
            "scope_status": "in_scope",
            "check_status": "complete",
            "has_conflict": False,
            "incomplete_reason": None,
            "parent_binding": None,
            "occurrences": [
                {
                    "occurrence_id": "o-1",
                    "quote": "Fact one.",
                    "context": ans_text,
                    "start": 0,
                    "end": 9,
                    "section_id": "s1",
                    "candidate_locators": [],
                    "original_citations": [],
                }
            ],
        },
        {
            "claim_id": "c-2",
            "text": "Fact two.",
            "qualifiers": [],
            "in_target_scope": True,
            "scope_status": "in_scope",
            "check_status": "complete",
            "has_conflict": False,
            "incomplete_reason": None,
            "parent_binding": None,
            "occurrences": [
                {
                    "occurrence_id": "o-2",
                    "quote": "Fact two.",
                    "context": ans_text,
                    "start": 10,
                    "end": 19,
                    "section_id": "s2",
                    "candidate_locators": [],
                    "original_citations": [],
                }
            ],
        },
    ]
    parent = _make_bundle(
        answer_text=ans_text,
        answer_identity=ident,
        verification_id="ver-occ-parent",
        claims=p_claims,
    )
    bad_sel_claims = copy.deepcopy(p_claims[:1])
    bad_sel_claims[0]["parent_binding"] = {
        "parent_claim_id": "c-1",
        "selected_occurrence_ids": ["o-2"],
        "answer_sha256": ans_sha,
    }
    bad_sel_supp = _make_bundle(
        answer_text=ans_text,
        answer_identity=ident,
        verification_id="ver-occ-bad-supp",
        record_kind="supplement",
        parent_verification_id="ver-occ-parent",
        claims=bad_sel_claims,
    )
    orphan_supp = _make_bundle(
        answer_text=ans_text,
        answer_identity=ident,
        verification_id="ver-occ-orphan-supp",
        record_kind="supplement",
        parent_verification_id="ver-missing-parent",
        claims=[],
    )
    orphan_recheck = _make_bundle(
        answer_text=ans_text,
        answer_identity=ident,
        verification_id="ver-occ-orphan-recheck",
        record_kind="recheck",
        parent_verification_id="ver-missing-parent",
        claims=[],
    )
    res_occ = c3_capture.read_capture(
        [
            _canon_bytes(parent),
            _canon_bytes(bad_sel_supp),
            _canon_bytes(orphan_supp),
            _canon_bytes(orphan_recheck),
        ],
        {"entries": [_registry_entry_for(parent, question_id="Q-OCC")]},
    )
    assert len(res_occ.samples) == 1
    assert len(res_occ.supplements) == 0
    assert len(res_occ.rechecks) == 0
    assert len(res_occ.rejected_supplements) == 2
    assert len(res_occ.conflicts) == 1


def test_review_regressions() -> None:
    s4 = _load_fixture_json("fixtures/valid/s4_two_claims_same_doc_bundle.json")

    # 1. Forged sibling raw_bundle (no locked bundle_metadata) must quarantine
    # BOTH genuine JSONL copy/copies and the forged raw_bundle (never pick one).
    stream_lines = _bundle_to_jsonl_lines(
        s4, batch_id="batch-forged", record_seq=1, provenance_scope="stream"
    )
    history_lines = _bundle_to_jsonl_lines(
        s4, batch_id="batch-forged", record_seq=2, provenance_scope="history"
    )
    forged_raw = copy.deepcopy(s4)
    forged_raw["scope_summary"] = "FORGED"
    res_forged = c3_capture.read_capture(
        stream_lines + history_lines + [_canon_bytes(forged_raw)],
        {"entries": [_registry_entry_for(s4, question_id="Q-S4")]},
    )
    assert res_forged.samples == ()
    assert len(res_forged.conflicts) == 3
    assert {c.provenance_scope for c in res_forged.conflicts} == {
        "stream",
        "history",
        "raw_bundle",
    }
    assert len(res_forged.unmatched) == 1

    # 2. Valid Web JSONL containing raw UTF-8 U+2028, U+2029, U+0085 and
    # unescaped <, >, &, / must parse cleanly via both read_jsonl_export and
    # read_capture without splitting mid-string.
    uni_answer = "Gene X\u2028line\u2029para\u0085next <tag> & a/b."
    uni_claim_text = "Gene X\u2028line\u2029para\u0085next <tag> & a/b."
    uni_bundle = _make_bundle(
        answer_text=uni_answer,
        answer_identity={
            "kind": "non_v2",
            "answer_id": "ans-unicode-sep",
        },
        verification_id="ver-unicode-sep",
        material_summary=[
            {
                "doc_id": "doc-uni",
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "material_type": "paper",
                "source_channels": ["retrieval"],
                "acquisition_scope": "full_text",
            }
        ],
        claims=[
            {
                "claim_id": "c-uni",
                "text": uni_claim_text,
                "qualifiers": [],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "o-uni",
                        "quote": uni_answer,
                        "context": uni_answer,
                        "start": 0,
                        "end": len(uni_answer),
                        "section_id": "s1",
                        "candidate_locators": [],
                        "original_citations": [],
                    }
                ],
            }
        ],
        evidence=[
            {
                "claim_id": "c-uni",
                "text": uni_claim_text,
                "doc_id": "doc-uni",
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "p1",
                "relation": "supports",
                "snippet": "Snip\u2028\u2029\u0085 <ok> & x/y",
                "doc_title": "Doc Uni",
                "verification_origin": "auto_suggested",
                "associations": [
                    {"occurrence_id": "o-uni", "source_scope": "same_round_other"}
                ],
            }
        ],
    )
    uni_jsonl = (
        b"\n".join(
            _bundle_to_jsonl_lines(
                uni_bundle,
                batch_id="batch-uni",
                record_seq=1,
                provenance_scope="stream",
            )
        )
        + b"\n"
    )
    parsed_uni = c3.read_jsonl_export(uni_jsonl)
    assert len(parsed_uni) == 1
    res_uni = c3_capture.read_capture(
        _split_jsonl_bytes(uni_jsonl),
        {
            "entries": [_registry_entry_for(uni_bundle, question_id="Q-UNI")],
            "bundle_metadata": {
                uni_bundle["verification_id"]: _meta_for(uni_bundle, uni_answer)
            },
        },
    )
    assert len(res_uni.samples) == 1
    assert res_uni.samples[0].digest_verified is True
    assert res_uni.samples[0].claims[0]["text"] == uni_claim_text
    assert res_uni.samples[0].evidence[0]["snippet"] == "Snip\u2028\u2029\u0085 <ok> & x/y"

    # Valid CRLF (\r\n) JSONL parses cleanly; bare trailing \r at EOF is rejected.
    uni_crlf = uni_jsonl.replace(b"\n", b"\r\n")
    assert len(c3.read_jsonl_export(uni_crlf)) == 1
    bad_eof_cr = uni_crlf[:-1]
    assert bad_eof_cr.endswith(b"\r") and not bad_eof_cr.endswith(b"\n")
    with pytest.raises(c3.C3ContractError) as exc_cr:
        c3.read_jsonl_export(bad_eof_cr)
    assert exc_cr.value.reason_code == "invalid_format"
    res_eof_cr = c3_capture.read_capture(
        _split_jsonl_bytes(bad_eof_cr),
        {"entries": [_registry_entry_for(uni_bundle, question_id="Q-UNI")]},
    )
    assert res_eof_cr.samples == ()
    assert any(c.reason_code == "invalid_format" for c in res_eof_cr.conflicts)
    with pytest.raises(c3.C3ContractError) as exc_single_cr:
        c3.read_jsonl_export(b'{"a":1}\r')
    assert exc_single_cr.value.reason_code == "invalid_format"

    # 3. Raw EvidenceBundle with inventory_status='not_collected' must be
    # quarantined as invalid_format (never misclassified as empty/sample).
    bad_raw_nc = _make_bundle(
        answer_text="Uncollected text.",
        answer_identity={"kind": "non_v2", "answer_id": "ans-raw-nc"},
        verification_id="ver-raw-nc",
        inventory_status="not_collected",
        verification_status="not_requested",
    )
    res_nc = c3_capture.read_capture(
        [_canon_bytes(bad_raw_nc)],
        {"entries": [_registry_entry_for(bad_raw_nc, question_id="Q-NC")]},
    )
    assert res_nc.samples == ()
    assert res_nc.unverified == ()
    assert any(c.reason_code == "invalid_format" for c in res_nc.conflicts)
    assert len(res_nc.unmatched) == 1

    # 4. Standalone JSONL lines with invalid provenance_scope must be quarantined
    # rather than silently dropped.
    bad_scope_lines = []
    for raw_ln in stream_lines:
        obj = json.loads(raw_ln.decode("utf-8"))
        obj["provenance_scope"] = "bogus_scope"
        bad_scope_lines.append(_canon_bytes(obj))
    res_bad_scope = c3_capture.read_capture(
        bad_scope_lines,
        {"entries": [_registry_entry_for(s4, question_id="Q-S4")]},
    )
    assert res_bad_scope.samples == ()
    assert any(
        c.reason_code == "invalid_format" and "provenance_scope" in c.detail
        for c in res_bad_scope.conflicts
    )
    assert len(res_bad_scope.unmatched) == 1

    # 5. Raw bundle disagreeing with locked registry.bundle_metadata on
    # scope_summary or material_summary must quarantine as digest_mismatch.
    meta_bad_scope = _meta_for(s4)
    meta_bad_scope["scope_summary"] = "Different locked scope summary."
    res_meta_scope = c3_capture.read_capture(
        [_canon_bytes(s4)],
        {
            "entries": [_registry_entry_for(s4, question_id="Q-S4")],
            "bundle_metadata": {s4["verification_id"]: meta_bad_scope},
        },
    )
    assert res_meta_scope.samples == ()
    assert any(c.reason_code == "digest_mismatch" for c in res_meta_scope.conflicts)

    meta_bad_mat = _meta_for(s4)
    meta_bad_mat["material_summary"] = []
    res_meta_mat = c3_capture.read_capture(
        [_canon_bytes(s4)],
        {
            "entries": [_registry_entry_for(s4, question_id="Q-S4")],
            "bundle_metadata": {s4["verification_id"]: meta_bad_mat},
        },
    )
    assert res_meta_mat.samples == ()
    assert any(c.reason_code == "digest_mismatch" for c in res_meta_mat.conflicts)

    # 6. Cross-entry rebound_from collisions with another entry's primary_key
    # or v2 stream_key must raise identifier_conflict.
    entry_a = {
        "question_id": "Q-A",
        "condition": "c1",
        "replicate_id": "r1",
        "answer_identity": {
            "kind": "v2",
            "execution_id": "exec-A",
            "message_id": "msg-A",
        },
        "primary_revision": 2,
        "rebound_from": [
            {
                "kind": "v2",
                "execution_id": "exec-B",
                "message_id": "msg-B",
                "output_revision": 2,
                "reason": "citation_renumber",
            }
        ],
    }
    entry_b = {
        "question_id": "Q-B",
        "condition": "c1",
        "replicate_id": "r1",
        "answer_identity": {
            "kind": "v2",
            "execution_id": "exec-B",
            "message_id": "msg-B",
        },
        "primary_revision": 2,
    }
    with pytest.raises(c3.C3ContractError) as exc_primary:
        c3_capture.read_capture([], {"entries": [entry_a, entry_b]})
    assert exc_primary.value.reason_code == "identifier_conflict"

    entry_a_stream = copy.deepcopy(entry_a)
    entry_a_stream["rebound_from"][0]["output_revision"] = 1
    with pytest.raises(c3.C3ContractError) as exc_stream:
        c3_capture.read_capture([], {"entries": [entry_a_stream, entry_b]})
    assert exc_stream.value.reason_code == "identifier_conflict"

    # 7. Crafted huge record_seq (10**9) must quarantine immediately without OOM.
    huge_seq_lines = _bundle_to_jsonl_lines(
        s4, batch_id="batch-huge", record_seq=10**9, provenance_scope="stream"
    )
    res_huge = c3_capture.read_capture(
        huge_seq_lines,
        {"entries": [_registry_entry_for(s4, question_id="Q-S4")]},
    )
    assert any(
        c.reason_code == "truncated_group" and "1-999999999" in c.detail
        for c in res_huge.conflicts
    )


def _make_review_rebind_bundles() -> tuple[
    str, str, dict[str, Any], dict[str, Any]
]:
    draft_text = "Draft: OsSYN1 stabilizes starch [9]."
    final_text = "Final: OsSYN1 stabilizes starch [1]."
    mat = [
        {
            "doc_id": "doc-a07-001",
            "version": "v2025.07",
            "version_source": "upstream",
            "version_byte_length": None,
            "material_type": "paper",
            "source_channels": ["retrieval"],
            "acquisition_scope": "full_text",
        }
    ]
    draft = _make_bundle(
        answer_text=draft_text,
        answer_identity={
            "kind": "v2",
            "execution_id": "exec-rebind-opt-a",
            "message_id": "msg-rebind-opt-a",
            "output_revision": 1,
        },
        verification_id="ver-opt-a-r1",
        record_kind="initial",
        material_summary=mat,
        claims=[
            {
                "claim_id": "claim-opt-a-1",
                "text": "OsSYN1 stabilizes starch.",
                "qualifiers": [],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-opt-a-d1",
                        "quote": "OsSYN1 stabilizes starch [9].",
                        "context": draft_text,
                        "start": 7,
                        "end": 36,
                        "section_id": "sec-results",
                        "candidate_locators": [],
                        "original_citations": [
                            {
                                "citation_ref": "[9]",
                                "doc_id": "doc-a07-001",
                                "version": "v2025.07",
                                "version_source": "upstream",
                                "version_byte_length": None,
                                "accessibility": "accessible",
                                "inaccessible_reason": None,
                                "relation": "supports",
                            }
                        ],
                    }
                ],
            }
        ],
        evidence=[
            {
                "claim_id": "claim-opt-a-1",
                "text": "OsSYN1 stabilizes starch.",
                "doc_id": "doc-a07-001",
                "version": "v2025.07",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "section:results#p4",
                "relation": "supports",
                "snippet": "Starch remained stable under heat stress.",
                "doc_title": "Starch Stability Study",
                "verification_origin": "auto_suggested",
                "associations": [
                    {
                        "occurrence_id": "occ-opt-a-d1",
                        "source_scope": "original_citation",
                    }
                ],
            }
        ],
    )
    final_recheck = _make_bundle(
        answer_text=final_text,
        answer_identity={
            "kind": "v2",
            "execution_id": "exec-rebind-opt-a",
            "message_id": "msg-rebind-opt-a",
            "output_revision": 2,
        },
        verification_id="ver-opt-a-r2",
        record_kind="recheck",
        parent_verification_id="ver-opt-a-r1",
        material_summary=mat,
        claims=[
            {
                "claim_id": "claim-opt-a-1",
                "text": "OsSYN1 stabilizes starch.",
                "qualifiers": [],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-opt-a-f1",
                        "quote": "OsSYN1 stabilizes starch [1].",
                        "context": final_text,
                        "start": 7,
                        "end": 36,
                        "section_id": "sec-results",
                        "candidate_locators": [],
                        "original_citations": [
                            {
                                "citation_ref": "[1]",
                                "doc_id": "doc-a07-001",
                                "version": "v2025.07",
                                "version_source": "upstream",
                                "version_byte_length": None,
                                "accessibility": "accessible",
                                "inaccessible_reason": None,
                                "relation": "supports",
                            }
                        ],
                    }
                ],
            }
        ],
        evidence=[
            {
                "claim_id": "claim-opt-a-1",
                "text": "OsSYN1 stabilizes starch.",
                "doc_id": "doc-a07-001",
                "version": "v2025.07",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "section:results#p4",
                "relation": "supports",
                "snippet": "Starch remained stable under heat stress.",
                "doc_title": "Starch Stability Study",
                "verification_origin": "auto_suggested",
                "associations": [
                    {
                        "occurrence_id": "occ-opt-a-f1",
                        "source_scope": "original_citation",
                    }
                ],
            }
        ],
    )
    return draft_text, final_text, draft, final_recheck


def test_rebound_recheck_primary_option_a() -> None:
    draft_text, final_text, draft, final_recheck = _make_review_rebind_bundles()
    final_sha = audit_common.canonical_json_digest(final_recheck)
    followup_recheck = copy.deepcopy(final_recheck)
    followup_recheck["verification_id"] = "ver-opt-a-r2-followup"
    followup_recheck["parent_verification_id"] = "ver-opt-a-r2"

    reg = {
        "entries": [
            {
                "question_id": "Q-A07-OPT-A",
                "condition": "review",
                "replicate_id": "r1",
                "answer_identity": {
                    "kind": "v2",
                    "execution_id": "exec-rebind-opt-a",
                    "message_id": "msg-rebind-opt-a",
                },
                "primary_revision": 2,
                "expected_state": "collected",
                "expected_verification_id": "ver-opt-a-r2",
                "expected_content_sha256": final_sha,
                "rebound_from": [
                    {
                        "kind": "v2",
                        "execution_id": "exec-rebind-opt-a",
                        "message_id": "msg-rebind-opt-a",
                        "output_revision": 1,
                        "reason": "citation_renumber",
                    }
                ],
            }
        ],
        "bundle_metadata": {
            "ver-opt-a-r1": _meta_for(draft, draft_text),
            "ver-opt-a-r2": _meta_for(final_recheck, final_text),
            "ver-opt-a-r2-followup": _meta_for(followup_recheck, final_text),
        },
    }

    # (a) Valid rebound recheck primary in BOTH [rev1, rev2] and [rev2, rev1] orders,
    # plus a downstream same-identity recheck targeting the rebound final.
    for order in (
        [draft, final_recheck, followup_recheck],
        [followup_recheck, final_recheck, draft],
    ):
        res = c3_capture.read_capture([_canon_bytes(b) for b in order], reg)
        assert not res.conflicts
        assert not res.unknown
        assert not res.unmatched
        assert len(res.samples) == 1
        assert res.samples[0].verification_id == "ver-opt-a-r2"
        assert res.samples[0].is_primary is True
        assert res.samples[0].role == "primary"
        assert len(res.archived) == 1
        assert res.archived[0].verification_id == "ver-opt-a-r1"
        assert res.archived[0].role == "draft_rebound"
        assert len(res.rechecks) == 1
        assert res.rechecks[0].verification_id == "ver-opt-a-r2-followup"

    # Pin enforcement applies to rebound recheck primary too.
    bad_pin_reg = copy.deepcopy(reg)
    bad_pin_reg["entries"][0]["expected_content_sha256"] = "0" * 64
    res_bad_pin = c3_capture.read_capture(
        [_canon_bytes(draft), _canon_bytes(final_recheck)], bad_pin_reg
    )
    assert res_bad_pin.samples == ()
    assert any(c.reason_code == "digest_mismatch" for c in res_bad_pin.conflicts)
    assert len(res_bad_pin.unmatched) == 1

    # (b) Competing initial primary + rebound recheck primary -> BOTH quarantined.
    competing_initial = copy.deepcopy(final_recheck)
    competing_initial["verification_id"] = "ver-opt-a-r2-init"
    competing_initial["record_kind"] = "initial"
    competing_initial["parent_verification_id"] = None
    competing_reg = copy.deepcopy(reg)
    competing_reg["entries"][0].pop("expected_verification_id")
    competing_reg["entries"][0].pop("expected_content_sha256")
    res_compete = c3_capture.read_capture(
        [_canon_bytes(draft), _canon_bytes(competing_initial), _canon_bytes(final_recheck)],
        competing_reg,
    )
    assert res_compete.samples == ()
    assert len(res_compete.unmatched) == 1
    compete_ids = {c.record_id for c in res_compete.conflicts}
    assert {"ver-opt-a-r2-init", "ver-opt-a-r2"} <= compete_ids
    assert all(c.reason_code == "identity_conflict" for c in res_compete.conflicts)

    # Two distinct rebound recheck primaries on the same slot -> BOTH quarantined.
    alt_rebound = copy.deepcopy(final_recheck)
    alt_rebound["verification_id"] = "ver-opt-a-r2-alt"
    res_two_rebound = c3_capture.read_capture(
        [_canon_bytes(draft), _canon_bytes(final_recheck), _canon_bytes(alt_rebound)],
        competing_reg,
    )
    assert res_two_rebound.samples == ()
    assert len(res_two_rebound.unmatched) == 1
    assert {"ver-opt-a-r2", "ver-opt-a-r2-alt"} <= {
        c.record_id for c in res_two_rebound.conflicts
    }

    # (c) Unregistered cross-revision recheck -> STILL quarantined in conflicts.
    unreg_reg = copy.deepcopy(competing_reg)
    unreg_reg["entries"][0].pop("rebound_from")
    res_unreg = c3_capture.read_capture(
        [_canon_bytes(draft), _canon_bytes(final_recheck)], unreg_reg
    )
    assert res_unreg.samples == ()
    assert any(
        c.reason_code == "identity_conflict" and c.record_id == "ver-opt-a-r2"
        for c in res_unreg.conflicts
    )
    assert len(res_unreg.unmatched) == 1

