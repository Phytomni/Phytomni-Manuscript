"""Offline unit and integration tests for blind claim verification."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts import audit_common
from scripts import claim_verification as cv


REPO_ROOT = Path(__file__).resolve().parents[1]
PY_EXE = sys.executable


def test_python_dash_s_cli_help_and_import(tmp_path: Path) -> None:
    help_proc = subprocess.run(
        [PY_EXE, "-S", str(REPO_ROOT / "scripts" / "claim_verification.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--claims-json" in help_proc.stdout
    assert "--output-dir" in help_proc.stdout
    assert "--crosswalk-path" in help_proc.stdout

    imp_proc = subprocess.run(
        [PY_EXE, "-S", "-c", "import scripts.claim_verification as m; assert m.SCHEMA_VERSION == 1"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert imp_proc.returncode == 0, imp_proc.stderr


def test_legacy_missing_optional_fields_flagged_unverified() -> None:
    legacy_msg = {
        "claim_id": "C-LEGACY-1",
        "question_id": "Q1",
        "answer_version": "v1",
        "doc_id": "PMID:123456",
    }
    ev = cv.parse_claim_evidence(legacy_msg)
    assert ev.status == audit_common.STATUS_UNVERIFIED
    assert ev.missing_evidence_fields == ("version", "locator", "relation")

    partial_msg = {
        "claim_id": "C-LEGACY-2",
        "question_id": "Q1",
        "answer_version": "v1",
        "doc_id": "PMID:123456",
        "version": "2024-01",
        "locator": "",
        "relation": "supports",
    }
    ev_partial = cv.parse_claim_evidence(partial_msg)
    assert ev_partial.status == audit_common.STATUS_UNVERIFIED
    assert ev_partial.missing_evidence_fields == ("locator",)

    # Explicit verified status with missing optional fields must be rejected.
    with pytest.raises(ValueError, match="unverified"):
        cv.ClaimEvidence(
            claim_id="C-BAD",
            question_id="Q1",
            answer_version="v1",
            doc_id="DOC1",
            version="v1",
            locator=None,
            relation="supports",
            status=audit_common.STATUS_VERIFIED,
        )

    complete = cv.parse_claim_evidence(
        {
            "claim_id": "C-OK",
            "question_id": "Q1",
            "answer_version": "v1",
            "doc_id": "DOC1",
            "version": "v1",
            "locator": "sec2#p1",
            "relation": "supports",
        }
    )
    assert complete.status == audit_common.STATUS_VERIFIED
    assert complete.missing_evidence_fields == ()


def test_same_doc_different_locator_and_scope_never_deduplicated() -> None:
    records = [
        {
            "claim_id": "C1",
            "question_id": "Q1",
            "answer_version": "v1",
            "doc_id": "DOC-SHARED",
            "version": "2025.1",
            "locator": "section-1#p2",
            "relation": "supports",
            "provenance_scope": "stream",
        },
        {
            "claim_id": "C1",
            "question_id": "Q1",
            "answer_version": "v1",
            "doc_id": "DOC-SHARED",
            "version": "2025.1",
            "locator": "section-4#p9",
            "relation": "supports",
            "provenance_scope": "stream",
        },
        {
            "claim_id": "C1",
            "question_id": "Q1",
            "answer_version": "v1",
            "doc_id": "DOC-SHARED",
            "version": "2025.1",
            "locator": "section-1#p2",
            "relation": "supports",
            "provenance_scope": "history",
        },
    ]
    retained = cv.collect_claim_evidence(records)
    assert len(retained) == 3
    assert {(r.locator, r.provenance_scope) for r in retained} == {
        ("section-1#p2", "stream"),
        ("section-4#p9", "stream"),
        ("section-1#p2", "history"),
    }


def test_gene_stratification_via_load_gene_categories() -> None:
    gene_cat_path = (
        REPO_ROOT
        / "Supplementary Fig. 13-16"
        / "PhytoBench-Gene-for_plot"
        / "gene_categories.tsv"
    )
    claims = [
        cv.ClaimRecord(
            claim_id="C1",
            question_id="AT1G06390",
            answer_version="v1",
            claim_text="AT1G06390 encodes a kinase.",
            gene="AT1G06390",
        ),
        cv.ClaimRecord(
            claim_id="C2",
            question_id="AT1G07140",
            answer_version="v1",
            claim_text="AT1G07140 has unknown function.",
            gene="AT1G07140",
        ),
        cv.ClaimRecord(
            claim_id="C3",
            question_id="UNKNOWN_GENE_99",
            answer_version="v1",
            claim_text="Unmapped gene claim.",
            gene="UNKNOWN_GENE_99",
        ),
    ]
    stratified = cv.stratify_claims_by_gene(claims, gene_categories=gene_cat_path)
    assert (stratified[0].species, stratified[0].study_status) == ("Arabidopsis", "well_studied")
    assert (stratified[1].species, stratified[1].study_status) == ("Arabidopsis", "uncharacterized")
    assert stratified[2].study_status == audit_common.STATUS_UNMATCHED


def test_blind_sheet_strips_leaks_and_crosswalk_outside_repo(tmp_path: Path) -> None:
    out_dir = tmp_path / "blind_out"
    private_dir = tmp_path / "external_keys"
    private_dir.mkdir(mode=0o700)
    private_dir.chmod(0o700)
    crosswalk_path = private_dir / "crosswalk.json"

    claims = [
        cv.ClaimRecord(
            claim_id="Phytomni-AT1G06390-C1",
            question_id="AT1G06390",
            answer_version="R1-score-0.95",
            claim_text="Claim text A without identifiers.",
            gene="AT1G06390",
            species="Arabidopsis",
            study_status="well_studied",
            model="Phytomni",
            opponent="Phytomni",
            run_id="run_1",
            evidence=(
                cv.ClaimEvidence(
                    claim_id="Phytomni-AT1G06390-C1",
                    question_id="AT1G06390",
                    answer_version="R1-score-0.95",
                    doc_id="PMID:111",
                    version="v1",
                    locator="p1#s1",
                    relation="supports",
                ),
            ),
        ),
        cv.ClaimRecord(
            claim_id="Grok-AT1G07140-C2",
            question_id="AT1G07140",
            answer_version="R5-rank5-0.12",
            claim_text="Claim text B without identifiers.",
            gene="AT1G07140",
            species="Arabidopsis",
            study_status="uncharacterized",
            model="Grok",
            opponent="Grok",
            run_id="run_1",
        ),
    ]

    # Attempting to place crosswalk inside the repository must fail.
    with pytest.raises(ValueError, match="inside the repository"):
        cv.export_blind_annotation_package(
            claims,
            output_dir=tmp_path / "bad_out",
            crosswalk_path=REPO_ROOT / "local_exports" / "leak_crosswalk.json",
        )

    result = cv.export_blind_annotation_package(
        claims,
        output_dir=out_dir,
        crosswalk_path=crosswalk_path,
        seed=20260714,
        require_private_parent=True,
    )
    blind_text = result["blind_sheet_path"].read_text(encoding="utf-8")
    blind_df = pd.read_csv(result["blind_sheet_path"], sep="\t", dtype=str).fillna("")

    assert list(blind_df.columns) == list(cv.BLIND_SHEET_ALLOWED_COLUMNS)
    for forbidden in (
        "Phytomni",
        "Grok",
        "R1-score-0.95",
        "R5-rank5-0.12",
        "Phytomni-AT1G06390-C1",
        "Grok-AT1G07140-C2",
        "rank",
        "historical_score",
    ):
        assert forbidden not in blind_text

    assert stat.S_IMODE(crosswalk_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(private_dir.stat().st_mode) == 0o700

    # Provenance must not leak crosswalk path.
    prov_text = result["provenance_path"].read_text(encoding="utf-8")
    assert str(crosswalk_path) not in prov_text
    assert "blind_crosswalk" in json.loads(prov_text)["outputs"]

    # Roundtrip unblinding restores model & claim_id via external crosswalk.
    unblinded = cv.unblind_annotations(blind_df, crosswalk_path=crosswalk_path)
    assert set(unblinded["model"]) == {"Phytomni", "Grok"}
    assert set(unblinded["claim_id"]) == {"Phytomni-AT1G06390-C1", "Grok-AT1G07140-C2"}


def test_four_columns_conflict_adjudication_and_model_label_separation(tmp_path: Path) -> None:
    ev_ok = cv.ClaimEvidence(
        claim_id="C-CONFLICT",
        question_id="Q1",
        answer_version="v1",
        doc_id="DOC1",
        version="v1",
        locator="table1#r2",
        relation="supports",
    )

    # Same annotator ID rejected.
    bad_claim = cv.ClaimRecord(
        claim_id="C-SAME",
        question_id="Q1",
        answer_version="v1",
        claim_text="Test",
        annotator_1=cv.AnnotatorJudgment("A1", True, True, True, True, "loc1"),
        annotator_2=cv.AnnotatorJudgment("A1", True, True, True, True, "loc1"),
    )
    with pytest.raises(ValueError, match="distinct annotator"):
        cv.resolve_claim_verification(bad_claim)

    # Conflict without adjudication -> unadjudicated.
    conflict_unadj = cv.ClaimRecord(
        claim_id="C-CONFLICT",
        question_id="Q1",
        answer_version="v1",
        claim_text="Gene X regulates flowering.",
        species="Rice",
        study_status="well_studied",
        model="Gemini",
        evidence=(ev_ok,),
        annotator_1=cv.AnnotatorJudgment("A1", True, True, True, True, "table1#r2"),
        annotator_2=cv.AnnotatorJudgment("A2", True, False, False, True, "table1#r2"),
    )
    # Conflict WITH independent adjudication -> verified.
    conflict_adj = cv.ClaimRecord(
        claim_id="C-RESOLVED",
        question_id="Q2",
        answer_version="v1",
        claim_text="Gene Y is nuclear localized.",
        species="Rice",
        study_status="well_studied",
        model="Gemini",
        evidence=(ev_ok,),
        annotator_1=cv.AnnotatorJudgment("A1", True, True, True, True, "table1#r2"),
        annotator_2=cv.AnnotatorJudgment("A2", True, False, False, True, "table1#r2"),
        adjudication=cv.AdjudicationRecord("ADJ1", True, False, False, True, "table1#r2", "Source contradicts."),
    )
    # Physically separated model self-report claiming True on everything.
    model_labels = [
        cv.ModelGeneratedLabel(
            claim_id="C-CONFLICT",
            question_id="Q1",
            answer_version="v1",
            model="Gemini",
            model_source_traceable=True,
            model_source_supported=True,
            model_factually_correct=True,
            model_explanation_valid=True,
        ),
        cv.ModelGeneratedLabel(
            claim_id="C-RESOLVED",
            question_id="Q2",
            answer_version="v1",
            model="Gemini",
            model_source_traceable=True,
            model_source_supported=True,
            model_factually_correct=True,
            model_explanation_valid=True,
        ),
    ]

    verified_df, _, labels_df = cv.verify_claims(
        [conflict_unadj, conflict_adj], model_labels=model_labels
    )
    assert len(labels_df) == 2
    assert "model_factually_correct" not in verified_df.columns

    row_unadj = verified_df.loc[verified_df["claim_id"] == "C-CONFLICT"].iloc[0]
    assert row_unadj["verification_status"] == audit_common.STATUS_UNADJUDICATED
    assert bool(row_unadj["conflict_flag"]) is True
    assert row_unadj["factually_correct"] is None

    row_adj = verified_df.loc[verified_df["claim_id"] == "C-RESOLVED"].iloc[0]
    assert row_adj["verification_status"] == audit_common.STATUS_VERIFIED
    assert bool(row_adj["source_traceable"]) is True
    assert bool(row_adj["source_supported"]) is False
    assert bool(row_adj["factually_correct"]) is False
    assert bool(row_adj["explanation_valid"]) is True
    assert row_adj["adjudicated_by"] == "ADJ1"
    assert row_adj["evidence_locator"] == "table1#r2"


def test_consistency_does_not_imply_truth() -> None:
    """Repeated identical wrong claims across runs have consistency=1.0 but factually_correct=False."""
    wrong_text = "Os01g0107900 encodes a chloroplast chlorophyll synthase."
    claims = [
        cv.ClaimRecord(
            claim_id=f"C-WRONG-R{idx}",
            question_id="Os01g0107900",
            answer_version=f"run_{idx}",
            run_id=f"run_{idx}",
            claim_text=wrong_text,
            species="Rice",
            study_status="uncharacterized",
            model="OpenAI",
            evidence=(
                cv.ClaimEvidence(
                    claim_id=f"C-WRONG-R{idx}",
                    question_id="Os01g0107900",
                    answer_version=f"run_{idx}",
                    doc_id="DOC-COUNTER",
                    version="v1",
                    locator="sec3#p1",
                    relation="contradicts",
                ),
            ),
            annotator_1=cv.AnnotatorJudgment("A1", True, False, False, False, "sec3#p1"),
            annotator_2=cv.AnnotatorJudgment("A2", True, False, False, False, "sec3#p1"),
        )
        for idx in (1, 2, 3)
    ]
    # Also add an unadjudicated repeated identical claim across 3 runs.
    claims.extend(
        cv.ClaimRecord(
            claim_id=f"C-UNADJ-R{idx}",
            question_id="Os02g0821600",
            answer_version=f"run_{idx}",
            run_id=f"run_{idx}",
            claim_text="Repeated unreviewed claim.",
            species="Rice",
            study_status="uncharacterized",
            model="OpenAI",
        )
        for idx in (1, 2, 3)
    )
    model_labels = [
        cv.ModelGeneratedLabel(
            claim_id=c.claim_id,
            question_id=c.question_id,
            answer_version=c.answer_version,
            model="OpenAI",
            model_source_traceable=True,
            model_source_supported=True,
            model_factually_correct=True,
            model_explanation_valid=True,
        )
        for c in claims
    ]

    verified_df, _, _ = cv.verify_claims(claims, model_labels=model_labels)
    wrong_rows = verified_df.loc[verified_df["question_id"] == "Os01g0107900"]
    assert (wrong_rows["cross_run_consistency"] == 1.0).all()
    assert (wrong_rows["cross_run_count"] == 3).all()
    assert (wrong_rows["factually_correct"] == False).all()  # noqa: E712

    unadj_rows = verified_df.loc[verified_df["question_id"] == "Os02g0821600"]
    assert (unadj_rows["cross_run_consistency"] == 1.0).all()
    assert (unadj_rows["verification_status"] == audit_common.STATUS_UNADJUDICATED).all()
    assert unadj_rows["factually_correct"].isna().all()


def test_high_similarity_factual_false_preserved(tmp_path: Path) -> None:
    """High surface similarity does not rescue a factually false claim."""
    claims_payload = {
        "claims": [
            {
                "claim_id": "C-SIM-FALSE",
                "question_id": "AT1G14920",
                "answer_version": "v1",
                "claim_text": "GAI promotes gibberellin signaling by degrading DELLA proteins.",
                "species": "Arabidopsis",
                "study_status": "well_studied",
                "model": "Grok",
                "evidence": [
                    {
                        "claim_id": "C-SIM-FALSE",
                        "question_id": "AT1G14920",
                        "answer_version": "v1",
                        "doc_id": "PMID:999",
                        "version": "v1",
                        "locator": "abstract#s2",
                        "relation": "contradicts",
                    }
                ],
                "annotator_1": {
                    "annotator_id": "A1",
                    "source_traceable": True,
                    "source_supported": False,
                    "factually_correct": False,
                    "explanation_valid": False,
                    "evidence_locator": "abstract#s2",
                },
                "annotator_2": {
                    "annotator_id": "A2",
                    "source_traceable": True,
                    "source_supported": False,
                    "factually_correct": False,
                    "explanation_valid": False,
                    "evidence_locator": "abstract#s2",
                },
            }
        ],
        "model_labels": [
            {
                "claim_id": "C-SIM-FALSE",
                "question_id": "AT1G14920",
                "answer_version": "v1",
                "model": "Grok",
                "model_factually_correct": True,
                "model_confidence": 0.96,
            }
        ],
    }
    claims_json = tmp_path / "claims.json"
    claims_json.write_text(json.dumps(claims_payload), encoding="utf-8")

    # Non-empty dir must be rejected by ensure_isolated_output_dir.
    nonempty = tmp_path / "occupied"
    nonempty.mkdir()
    (nonempty / "old.txt").write_text("stale", encoding="utf-8")
    with pytest.raises(ValueError, match="new or empty"):
        cv.run_verification_pipeline(claims_json=claims_json, output_dir=nonempty)

    out_dir = tmp_path / "claim_verification_out"
    written = cv.run_verification_pipeline(claims_json=claims_json, output_dir=out_dir)
    verified = pd.read_csv(written["verified_claims"], sep="\t")
    assert verified.loc[0, "verification_status"] == audit_common.STATUS_VERIFIED
    assert bool(verified.loc[0, "source_traceable"]) is True
    assert bool(verified.loc[0, "source_supported"]) is False
    assert bool(verified.loc[0, "factually_correct"]) is False
    assert bool(verified.loc[0, "explanation_valid"]) is False
    assert written["model_generated_labels"].exists()
    assert written["provenance"].exists()
