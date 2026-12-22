"""Offline unit and integration tests for disentangled claim metric reporting."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts import report_claim_metrics as rcm


REPO_ROOT = Path(__file__).resolve().parents[1]
PY_EXE = sys.executable


def test_python_dash_s_cli_help_and_import(tmp_path: Path) -> None:
    help_proc = subprocess.run(
        [PY_EXE, "-S", str(REPO_ROOT / "scripts" / "report_claim_metrics.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--claims" in help_proc.stdout
    assert "--preference" in help_proc.stdout
    assert "--similarity" in help_proc.stdout
    assert "--output-dir" in help_proc.stdout

    imp_proc = subprocess.run(
        [PY_EXE, "-S", "-c", "import scripts.report_claim_metrics as m; assert m.SCHEMA_VERSION == 1"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert imp_proc.returncode == 0, imp_proc.stderr


def test_preference_does_not_replace_accuracy(tmp_path: Path) -> None:
    """High expert preference and high similarity must not mask low factual accuracy."""
    claims_df = pd.DataFrame(
        [
            {
                "claim_id": f"C{i}",
                "question_id": f"Q{i}",
                "species": "Rice",
                "study_status": "well_studied",
                "opponent": "Gemini",
                "verification_status": "verified",
                "factually_correct": (i == 1),  # 1/4 = 0.25 factual accuracy
                "source_traceable": True,
                "source_supported": (i == 1),
                "explanation_valid": (i == 1),
                "cross_run_consistency": 1.0,
            }
            for i in range(1, 5)
        ]
    )
    similarity_df = pd.DataFrame(
        [
            {
                "question_id": f"Q{i}",
                "species": "Rice",
                "study_status": "well_studied",
                "opponent": "Gemini",
                "bertscore_precision": 0.92,
                "bertscore_f1": 0.91,
            }
            for i in range(1, 5)
        ]
    )
    preference_df = pd.DataFrame(
        [
            {
                "Scope": "overall",
                "Species": "all",
                "StudyStatus": "all",
                "RowModel": "Phytomni",
                "ColumnModel": "Gemini",
                "Probability": 0.72,
                "CI95Lower": 0.61,
                "CI95Upper": 0.82,
                "NJudgments": 120,
                "NExperts": 24,
                "NGenes": 40,
            },
            {
                "Scope": "well_studied.rice",
                "Species": "Rice",
                "StudyStatus": "well_studied",
                "RowModel": "Phytomni",
                "ColumnModel": "Gemini",
                "Probability": 0.75,
                "CI95Lower": 0.60,
                "CI95Upper": 0.88,
                "NJudgments": 60,
                "NExperts": 12,
                "NGenes": 20,
            },
        ]
    )

    out_dir = tmp_path / "metrics_out"
    res = rcm.generate_claim_metrics_report(
        claims_df,
        preference_df,
        similarity_df,
        output_dir=out_dir,
        focal_model="Phytomni",
    )

    # All four separate tables and provenance must exist.
    for key in (
        "claim_accuracy_summary",
        "expert_preference_summary",
        "similarity_consistency_summary",
        "stratified_comparison",
        "provenance",
    ):
        assert res[key].exists()

    acc = pd.read_csv(res["claim_accuracy_summary"], sep="\t")
    pref = pd.read_csv(res["expert_preference_summary"], sep="\t")
    sim = pd.read_csv(res["similarity_consistency_summary"], sep="\t")
    strat = pd.read_csv(res["stratified_comparison"], sep="\t")

    rice_acc = acc.loc[(acc["species"] == "Rice") & (acc["study_status"] == "well_studied")].iloc[0]
    assert rice_acc["factual_accuracy"] == pytest.approx(0.25)
    assert rice_acc["adjudicated_n"] == 4
    assert rice_acc["factually_correct_n"] == 1

    rice_pref = pref.loc[(pref["species"] == "Rice") & (pref["study_status"] == "well_studied")].iloc[0]
    assert rice_pref["win_probability"] == pytest.approx(0.75)

    rice_sim = sim.loc[(sim["species"] == "Rice") & (sim["study_status"] == "well_studied")].iloc[0]
    assert rice_sim["bertscore_precision_mean"] == pytest.approx(0.92)
    assert rice_sim["cross_run_consistency_mean"] == pytest.approx(1.0)

    rice_strat = strat.loc[(strat["species"] == "Rice") & (strat["study_status"] == "well_studied")].iloc[0]
    assert rice_strat["factual_accuracy"] == pytest.approx(0.25)
    assert rice_strat["pl_win_probability"] == pytest.approx(0.75)
    assert rice_strat["bertscore_precision_mean"] == pytest.approx(0.92)


def test_subgroup_ci_crosses_50pct_even_when_pooled_does_not(tmp_path: Path) -> None:
    claims_df = pd.DataFrame(
        [
            {
                "claim_id": "C1",
                "question_id": "Q1",
                "species": "Wheat",
                "study_status": "uncharacterized",
                "opponent": "Claude",
                "verification_status": "verified",
                "factually_correct": True,
            },
            {
                "claim_id": "C2",
                "question_id": "Q2",
                "species": "Rice",
                "study_status": "well_studied",
                "opponent": "Claude",
                "verification_status": "verified",
                "factually_correct": True,
            },
        ]
    )
    similarity_df = pd.DataFrame(
        [
            {
                "question_id": "Q1",
                "species": "Wheat",
                "study_status": "uncharacterized",
                "opponent": "Claude",
                "bertscore_precision": 0.50,
                "bertscore_f1": 0.50,
            },
            {
                "question_id": "Q2",
                "species": "Rice",
                "study_status": "well_studied",
                "opponent": "Claude",
                "bertscore_precision": 0.55,
                "bertscore_f1": 0.54,
            },
        ]
    )
    preference_df = pd.DataFrame(
        [
            {
                "Scope": "overall",
                "Species": "all",
                "StudyStatus": "all",
                "RowModel": "Phytomni",
                "ColumnModel": "Claude",
                "Probability": 0.62,
                "CI95Lower": 0.54,
                "CI95Upper": 0.70,
                "NJudgments": 600,
                "NExperts": 120,
                "NGenes": 200,
            },
            {
                "Scope": "uncharacterized.wheat",
                "Species": "Wheat",
                "StudyStatus": "uncharacterized",
                "RowModel": "Phytomni",
                "ColumnModel": "Claude",
                "Probability": 0.51,
                "CI95Lower": 0.41,
                "CI95Upper": 0.61,
                "NJudgments": 60,
                "NExperts": 24,
                "NGenes": 20,
            },
        ]
    )

    out_dir = tmp_path / "subgroup_ci_out"
    res = rcm.generate_claim_metrics_report(
        claims_df,
        preference_df,
        similarity_df,
        output_dir=out_dir,
        focal_model="Phytomni",
    )
    pref = pd.read_csv(res["expert_preference_summary"], sep="\t")
    strat = pd.read_csv(res["stratified_comparison"], sep="\t")

    pooled_row = pref.loc[pref["scope"] == "pooled"].iloc[0]
    assert bool(pooled_row["pooled_crosses_50pct"]) is False
    assert bool(pooled_row["subgroup_crosses_50pct"]) is False

    wheat_pref = pref.loc[pref["species"] == "Wheat"].iloc[0]
    assert bool(wheat_pref["pooled_crosses_50pct"]) is False
    assert bool(wheat_pref["subgroup_crosses_50pct"]) is True

    wheat_strat = strat.loc[
        (strat["species"] == "Wheat") & (strat["study_status"] == "uncharacterized")
    ].iloc[0]
    assert bool(wheat_strat["pooled_crosses_50pct"]) is False
    assert bool(wheat_strat["subgroup_crosses_50pct"]) is True

    prov = json.loads(res["provenance"].read_text(encoding="utf-8"))
    assert prov["any_subgroup_crosses_50pct"] is True


def test_empty_denominator_zero_of_zero_emits_nan_never_zero(tmp_path: Path) -> None:
    claims_df = pd.DataFrame(
        [
            {
                "claim_id": "C-U1",
                "question_id": "Q1",
                "species": "Maize",
                "study_status": "uncharacterized",
                "opponent": "Grok",
                "verification_status": "unadjudicated",
                "factually_correct": None,
            },
            {
                "claim_id": "C-U2",
                "question_id": "Q2",
                "species": "Maize",
                "study_status": "uncharacterized",
                "opponent": "Grok",
                "verification_status": "unverified",
                "factually_correct": None,
            },
        ]
    )
    similarity_df = pd.DataFrame(
        [
            {
                "question_id": "Q1",
                "species": "Maize",
                "study_status": "uncharacterized",
                "opponent": "Grok",
                "bertscore_precision": 0.60,
                "bertscore_f1": 0.59,
            }
        ]
    )
    preference_df = pd.DataFrame(
        [
            {
                "Scope": "overall",
                "Species": "all",
                "StudyStatus": "all",
                "RowModel": "Phytomni",
                "ColumnModel": "Grok",
                "Probability": 0.84,
                "CI95Lower": 0.78,
                "CI95Upper": 0.89,
                "NJudgments": 600,
                "NExperts": 120,
                "NGenes": 200,
            }
        ]
    )

    out_dir = tmp_path / "empty_denom_out"
    res = rcm.generate_claim_metrics_report(
        claims_df,
        preference_df,
        similarity_df,
        output_dir=out_dir,
        focal_model="Phytomni",
    )
    acc = pd.read_csv(res["claim_accuracy_summary"], sep="\t")
    assert (acc["adjudicated_n"] == 0).all()
    assert (acc["unadjudicated_n"] == 2).all()
    assert (acc["unadjudicated_rate"] == 1.0).all()
    assert acc["factual_accuracy"].isna().all()
    assert acc["ci95_lower_unadjusted"].isna().all()
    assert acc["ci95_upper_unadjusted"].isna().all()
    assert acc["p_value_unadjusted"].isna().all()
    assert acc["p_value_bh_fdr"].isna().all()
    assert (acc["denominator_note"] == rcm.EMPTY_DENOMINATOR_NOTE).all()

    # Provenance JSON must serialize without NaN (allow_nan=False).
    prov = json.loads(res["provenance"].read_text(encoding="utf-8"))
    assert prov["exclusions"]["empty_denominator_strata"] == len(acc)


def test_bh_fdr_correction_and_intervals() -> None:
    p_vals = [0.001, 0.02, 0.04, 0.60, float("nan")]
    q_vals, rejected, fcr_alpha = rcm.benjamini_hochberg(p_vals, alpha=0.05)

    # m = 4 valid tests
    # sorted p: 0.001 (r1)->0.004, 0.02 (r2)->0.04, 0.04 (r3)->0.05333, 0.60 (r4)->0.60
    assert q_vals[0] == pytest.approx(0.004)
    assert q_vals[1] == pytest.approx(0.04)
    assert q_vals[2] == pytest.approx(0.04 * 4 / 3)
    assert q_vals[3] == pytest.approx(0.60)
    assert math.isnan(q_vals[4])
    assert rejected == [True, True, False, False, False]
    assert fcr_alpha == pytest.approx(0.05 * 2 / 4)

    # FCR-adjusted Wilson interval must be at least as wide as unadjusted 95% CI.
    u_low, u_high = rcm.wilson_interval(8, 10, alpha=0.05)
    f_low, f_high = rcm.wilson_interval(8, 10, alpha=fcr_alpha)
    assert f_low <= u_low
    assert f_high >= u_high


def test_join_with_evaluation_review_wide_format_and_frozen_pl_pairwise_ci(tmp_path: Path) -> None:
    """Verify compatibility with evaluation_review wide output and frozen pl_pairwise_ci.tsv."""
    claims_df = pd.DataFrame(
        [
            {
                "claim_id": "C-RICE-1",
                "question_id": "Os01g0107900",
                "species": "Rice",
                "study_status": "uncharacterized",
                "opponent": "Gemini",
                "verification_status": "verified",
                "factually_correct": True,
                "source_traceable": True,
                "source_supported": True,
                "explanation_valid": True,
                "cross_run_consistency": 1.0,
            },
            {
                "claim_id": "C-ARAB-1",
                "question_id": "AT1G06390",
                "species": "Arabidopsis",
                "study_status": "well_studied",
                "opponent": "OpenAI",
                "verification_status": "verified",
                "factually_correct": False,
                "source_traceable": True,
                "source_supported": False,
                "explanation_valid": False,
                "cross_run_consistency": 0.67,
            },
        ]
    )
    wide_similarity = pd.DataFrame(
        [
            {
                "ID": "Os01g0107900",
                "answer": "ref1",
                "Gemini__BERTScore precision": 0.52,
                "Gemini__BERTScore F1": 0.50,
                "Gemini__ROUGE-L F1": 0.30,
                "Gemini__BLEU-4": 0.12,
                "OpenAI__BERTScore precision": 0.48,
                "OpenAI__BERTScore F1": 0.47,
                "OpenAI__ROUGE-L F1": 0.25,
                "OpenAI__BLEU-4": 0.10,
            },
            {
                "ID": "AT1G06390",
                "answer": "ref2",
                "Gemini__BERTScore precision": 0.55,
                "Gemini__BERTScore F1": 0.54,
                "Gemini__ROUGE-L F1": 0.33,
                "Gemini__BLEU-4": 0.15,
                "OpenAI__BERTScore precision": 0.88,
                "OpenAI__BERTScore F1": 0.86,
                "OpenAI__ROUGE-L F1": 0.61,
                "OpenAI__BLEU-4": 0.42,
            },
        ]
    )

    claims_path = tmp_path / "claims.tsv"
    sim_path = tmp_path / "per_question_metrics.csv"
    claims_df.to_csv(claims_path, sep="\t", index=False)
    wide_similarity.to_csv(sim_path, index=False)
    pref_path = (
        REPO_ROOT
        / "Supplementary Fig. 13-16"
        / "PhytoBench-Gene-for_plot"
        / "frozen"
        / "pl_pairwise_ci.tsv"
    )

    out_dir = tmp_path / "cli_metrics_out"
    rc = rcm.main(
        [
            "--claims",
            str(claims_path),
            "--preference",
            str(pref_path),
            "--similarity",
            str(sim_path),
            "--output-dir",
            str(out_dir),
            "--focal-model",
            "Phytomni",
        ]
    )
    assert rc == 0

    strat = pd.read_csv(out_dir / "stratified_comparison.tsv", sep="\t")
    arab_openai = strat.loc[
        (strat["species"] == "Arabidopsis")
        & (strat["study_status"] == "well_studied")
        & (strat["opponent"] == "OpenAI")
    ].iloc[0]
    assert arab_openai["factual_accuracy"] == pytest.approx(0.0)
    assert arab_openai["bertscore_precision_mean"] == pytest.approx(0.88)
    assert arab_openai["preference_n_judgments"] > 0
    assert 0.0 < arab_openai["pl_win_probability"] < 1.0

    # Verify non-empty output directory cannot be reused.
    with pytest.raises(ValueError, match="new or empty"):
        rcm.main(
            [
                "--claims",
                str(claims_path),
                "--preference",
                str(pref_path),
                "--similarity",
                str(sim_path),
                "--output-dir",
                str(out_dir),
            ]
        )


def _sha_text(text: str) -> str:
    from scripts import audit_common

    return audit_common.sha256_bytes(text.encode("utf-8"))


def _span(answer_text: str, quote: str, start_from: int = 0) -> tuple[int, int]:
    idx = answer_text.index(quote, start_from)
    return idx, idx + len(quote)


def _make_occ(
    answer_text: str,
    *,
    occurrence_id: str,
    quote: str,
    section_id: str = "sec-1",
    original_citations: list[dict[str, Any]] | None = None,
    candidate_locators: list[dict[str, Any]] | None = None,
    start_from: int = 0,
) -> dict[str, Any]:
    start, end = _span(answer_text, quote, start_from=start_from)
    return {
        "occurrence_id": occurrence_id,
        "quote": quote,
        "context": answer_text,
        "start": start,
        "end": end,
        "section_id": section_id,
        "candidate_locators": [] if candidate_locators is None else candidate_locators,
        "original_citations": [] if original_citations is None else original_citations,
    }


def _make_cit(
    citation_ref: str,
    doc_id: str,
    *,
    version: str | None = "v1",
    version_source: str | None = "upstream",
    version_byte_length: int | None = None,
    accessibility: str = "accessible",
    inaccessible_reason: str | None = None,
    relation: str | None = "supports",
) -> dict[str, Any]:
    return {
        "citation_ref": citation_ref,
        "doc_id": doc_id,
        "version": version,
        "version_source": version_source,
        "version_byte_length": version_byte_length,
        "accessibility": accessibility,
        "inaccessible_reason": inaccessible_reason,
        "relation": relation,
    }


def _make_claim(
    claim_id: str,
    text: str,
    occurrences: list[dict[str, Any]],
    *,
    qualifiers: list[str] | None = None,
    in_target_scope: bool = True,
    scope_status: str = "in_scope",
    check_status: str = "complete",
    has_conflict: bool = False,
    incomplete_reason: str | None = None,
    parent_binding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "claim_id": claim_id,
        "text": text,
        "qualifiers": [] if qualifiers is None else qualifiers,
        "in_target_scope": in_target_scope,
        "scope_status": scope_status,
        "check_status": check_status,
        "has_conflict": has_conflict,
        "incomplete_reason": incomplete_reason,
        "occurrences": occurrences,
    }
    if parent_binding is not None:
        item["parent_binding"] = parent_binding
    return item


def _make_row(
    claim_id: str,
    text: str,
    *,
    doc_id: str | None,
    version: str | None = "v1",
    version_source: str | None = "upstream",
    version_byte_length: int | None = None,
    locator: str | None = "p1:s1",
    relation: str = "supports",
    associations: list[dict[str, Any]] | None = None,
    snippet: str | None = "Direct evidence excerpt.",
    doc_title: str | None = "Synthetic Paper",
    verification_origin: str = "auto_suggested",
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "claim_id": claim_id,
        "text": text,
        "doc_id": doc_id,
        "version": version if doc_id is not None else None,
        "version_source": version_source if doc_id is not None else None,
        "version_byte_length": version_byte_length if doc_id is not None else None,
        "locator": locator if doc_id is not None else None,
        "relation": relation,
        "associations": [] if associations is None else associations,
        "verification_origin": verification_origin,
    }
    if doc_id is not None:
        if snippet is not None:
            row["snippet"] = snippet
        if doc_title is not None:
            row["doc_title"] = doc_title
    return row


def _make_bundle(
    *,
    answer_text: str,
    answer_id: str,
    verification_id: str,
    claim_inventory: list[dict[str, Any]],
    claim_evidence: list[dict[str, Any]],
    record_kind: str = "initial",
    parent_verification_id: str | None = None,
    inventory_status: str = "complete",
    verification_status: str = "complete",
    incomplete_reason: str | None = None,
    scope_summary: str = "All key claims.",
    material_summary: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ans_sha = _sha_text(answer_text)
    return {
        "schema_version": 2,
        "answer_identity": {
            "kind": "non_v2",
            "answer_id": answer_id,
            "answer_sha256": ans_sha,
        },
        "verification_id": verification_id,
        "record_kind": record_kind,
        "parent_verification_id": parent_verification_id,
        "scope_summary": scope_summary,
        "inventory_status": inventory_status,
        "verification_status": verification_status,
        "incomplete_reason": incomplete_reason,
        "claim_count": len(claim_inventory),
        "row_count": len(claim_evidence),
        "material_summary": [] if material_summary is None else material_summary,
        "claim_inventory": claim_inventory,
        "claim_evidence": claim_evidence,
    }


def _bundle_line(bundle: dict[str, Any]) -> bytes:
    from scripts import audit_common

    return audit_common.canonical_json_bytes(bundle)


def _registry_entry(
    question_id: str,
    answer_id: str,
    *,
    condition: str = "cond-A",
    replicate_id: str = "rep-1",
    expected_state: str = "collected",
) -> dict[str, Any]:
    return {
        "question_id": question_id,
        "condition": condition,
        "replicate_id": replicate_id,
        "answer_identity": {"kind": "non_v2", "answer_id": answer_id},
        "expected_state": expected_state,
    }


def _assert_no_legacy_aliases(node: Any, path: str = "") -> None:
    forbidden = {"claim_text", "doc_version", "claims", "evidence_excerpt"}
    if isinstance(node, dict):
        for key, value in node.items():
            assert key not in forbidden, f"legacy alias {key!r} emitted at {path}"
            child = f"{path}.{key}" if path else str(key)
            _assert_no_legacy_aliases(value, child)
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _assert_no_legacy_aliases(item, f"{path}[{idx}]")


def _make_private_dir(base: Path, name: str = "private_keys") -> Path:
    path = base / name
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def _make_full_context_reader(docs: dict[tuple[str, str | None, str | None], str]) -> Any:
    from scripts import c3_blind

    def _reader(
        doc_id: str, version: str | None, version_source: str | None
    ) -> c3_blind.AuthorizedContext | None:
        text = docs.get((doc_id, version, version_source))
        if text is None:
            return None
        return c3_blind.AuthorizedContext(
            doc_id=doc_id,
            version=version,
            version_source=version_source,
            content=text,
            acquisition_scope="full_text",
            authorized=True,
            is_complete_context=True,
        )

    return _reader


def test_c3_denominators() -> None:
    """Verify exact C3 v2 denominators, D32, E1, untraceable, supplement, zero-denom, recall, and withheld accuracy."""
    from scripts import c3_capture
    from scripts import c3_metrics

    answer_text = (
        "Summary shared [1]. Body shared [1]. "
        "Unlocated claim [2]. Database only claim. "
        "Inaccessible claim [9]. Uncited claim. Supp only claim."
    )
    ans_sha = _sha_text(answer_text)

    shared_occ_1 = _make_occ(
        answer_text,
        occurrence_id="occ-s1",
        quote="Summary shared [1].",
        section_id="sec-summary",
        original_citations=[_make_cit("[1]", "doc-1", relation="supports")],
    )
    shared_occ_2 = _make_occ(
        answer_text,
        occurrence_id="occ-s2",
        quote="Body shared [1].",
        section_id="sec-body",
        original_citations=[_make_cit("[1]", "doc-1", relation="related_only")],
    )
    unloc_occ = _make_occ(
        answer_text,
        occurrence_id="occ-u1",
        quote="Unlocated claim [2].",
        section_id="sec-body",
        original_citations=[_make_cit("[2]", "doc-2", relation="supports")],
    )
    e1_occ = _make_occ(
        answer_text,
        occurrence_id="occ-e1",
        quote="Database only claim.",
        section_id="sec-body",
        original_citations=[],
    )
    d32_occ = _make_occ(
        answer_text,
        occurrence_id="occ-d32",
        quote="Inaccessible claim [9].",
        section_id="sec-body",
        original_citations=[
            _make_cit(
                "[9]",
                "doc-9",
                accessibility="inaccessible",
                inaccessible_reason="access_denied",
                relation=None,
            )
        ],
    )
    uncited_occ = _make_occ(
        answer_text,
        occurrence_id="occ-nc",
        quote="Uncited claim.",
        section_id="sec-body",
        original_citations=[],
    )
    supp_only_occ = _make_occ(
        answer_text,
        occurrence_id="occ-so",
        quote="Supp only claim.",
        section_id="sec-body",
        original_citations=[],
    )

    claim_shared = _make_claim(
        "C-SHARED",
        "Shared claim statement.",
        [shared_occ_1, shared_occ_2],
        has_conflict=True,
    )
    claim_unloc = _make_claim("C-UNLOC", "Unlocated support claim.", [unloc_occ])
    claim_e1 = _make_claim(
        "C-E1",
        "Database annotation only claim.",
        [e1_occ],
        check_status="no_checkable_material",
    )
    claim_d32 = _make_claim("C-D32", "Inaccessible citation claim.", [d32_occ])
    claim_uncited = _make_claim("C-UNCITED", "Uncited unsupported claim.", [uncited_occ])
    claim_supp_only = _make_claim("C-SUPP", "Supplement only supported claim.", [supp_only_occ])

    initial_bundle = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-denom",
        verification_id="ver-init",
        verification_status="incomplete",
        incomplete_reason="e1_no_checkable_material",
        claim_inventory=[
            claim_shared,
            claim_unloc,
            claim_e1,
            claim_d32,
            claim_uncited,
            claim_supp_only,
        ],
        claim_evidence=[
            _make_row(
                "C-SHARED",
                "Shared claim statement.",
                doc_id="doc-1",
                locator="p1:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-s1", "source_scope": "original_citation"}],
            ),
            _make_row(
                "C-SHARED",
                "Shared claim statement.",
                doc_id="doc-1",
                locator="p2:s4",
                relation="related_only",
                associations=[{"occurrence_id": "occ-s2", "source_scope": "original_citation"}],
            ),
            _make_row(
                "C-SHARED",
                "Shared claim statement.",
                doc_id="doc-c",
                locator="p3:s2",
                relation="contradicts",
                associations=[{"occurrence_id": "occ-s1", "source_scope": "same_round_other"}],
            ),
            _make_row(
                "C-UNLOC",
                "Unlocated support claim.",
                doc_id="doc-2",
                locator="unlocated",
                relation="supports",
                associations=[{"occurrence_id": "occ-u1", "source_scope": "original_citation"}],
            ),
            _make_row(
                "C-UNCITED",
                "Uncited unsupported claim.",
                doc_id=None,
                relation="unsupported",
                associations=[],
            ),
            _make_row(
                "C-SUPP",
                "Supplement only supported claim.",
                doc_id=None,
                relation="unsupported",
                associations=[],
            ),
        ],
    )

    supp_bundle = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-denom",
        verification_id="ver-supp",
        record_kind="supplement",
        parent_verification_id="ver-init",
        claim_inventory=[
            _make_claim(
                "S-SUPP",
                "Supplement only supported claim.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-s-so",
                        quote="Supp only claim.",
                        section_id="sec-body",
                        original_citations=[],
                    )
                ],
                parent_binding={
                    "parent_claim_id": "C-SUPP",
                    "selected_occurrence_ids": ["occ-so"],
                    "answer_sha256": ans_sha,
                },
            )
        ],
        claim_evidence=[
            _make_row(
                "S-SUPP",
                "Supplement only supported claim.",
                doc_id="doc-supp",
                locator="p9:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-s-so", "source_scope": "supplement"}],
            )
        ],
    )

    capture = c3_capture.read_capture(
        [_bundle_line(initial_bundle), _bundle_line(supp_bundle)],
        {"entries": [_registry_entry("Q-DENOM", "ans-denom")]},
    )

    summary = c3_metrics.summarize_capture(capture, None)
    _assert_no_legacy_aliases(summary)

    # Workflow completion: 6 in-scope claims; E1 in denominator only; D32 in numerator & denominator.
    wf = summary["machine_metrics"]["check_workflow_completion"]
    assert wf["numerator"] == 5
    assert wf["denominator"] == 6
    assert wf["rate"] == pytest.approx(5 / 6)
    assert wf["display"] == "5/6"

    # Original citations: occ-s1 [1] supports, occ-s2 [1] related_only, occ-u1 [2] supports, occ-d32 [9] inaccessible.
    # Uncited claims add 0 to denominator. Total = 2/4 = 0.5.
    orig = summary["machine_metrics"]["original_citation_support"]
    assert orig["numerator"] == 2
    assert orig["denominator"] == 4
    assert orig["rate"] == pytest.approx(0.5)
    assert orig["display"] == "2/4"

    # Per-claim original citation check on C-SHARED must be exact 1/2.
    shared_detail = {
        item["claim_id"]: item for item in summary["records"][0]["per_claim"]
    }["C-SHARED"]
    assert shared_detail["original_citation_support"]["numerator"] == 1
    assert shared_detail["original_citation_support"]["denominator"] == 2
    assert shared_detail["original_citation_support"]["rate"] == pytest.approx(0.5)
    assert shared_detail["original_citation_support"]["display"] == "1/2"

    # Content support vs traceable (D15) and conflict/uncontested separation.
    mm = summary["machine_metrics"]
    assert mm["content_support"]["numerator"] == 2
    assert mm["content_support"]["denominator"] == 6
    assert mm["traceable_content_support"]["numerator"] == 1
    assert mm["traceable_content_support"]["denominator"] == 6
    assert mm["traceable_among_supported"]["numerator"] == 1
    assert mm["traceable_among_supported"]["denominator"] == 2
    assert mm["uncontested_support"]["numerator"] == 1  # C-UNLOC has no conflict/gap; C-SHARED conflicted.
    assert mm["conflict_rate"]["numerator"] == 1
    assert mm["counts"]["e1_no_checkable_material_claims"] == 1
    assert mm["counts"]["d32_inaccessible_completed_claims"] == 1
    assert mm["counts"]["original_citation_units_inaccessible"] == 1
    assert mm["counts"]["claims_without_original_citations"] == 3  # E1, UNCITED, SUPP
    assert mm["counts"]["unsupported_only_claims"] == 2  # UNCITED, SUPP (NOT E1, NOT D32!)
    assert mm["counts"]["undetermined_claims"] == 2  # E1, D32
    assert mm["counts"]["untraceable_supported_only_claims"] == 1  # C-UNLOC

    # Supplement-only support must NOT raise initial record support rate.
    supp_m = summary["supplement_metrics"]
    assert supp_m["paired_supplement_delta"]["numerator"] == 1
    assert supp_m["paired_supplement_delta"]["denominator"] == 1
    assert supp_m["supplement_supported_claim_ids"] == ["ver-init:C-SUPP"]
    assert mm["counts"]["supported_claims"] == 2

    # Extraction processing completeness vs human annotation recall are strictly distinct.
    epc = summary["extraction_processing_completeness"]
    assert epc["records_with_complete_inventory"]["rate"] == pytest.approx(1.0)
    assert epc["semantic_recall_claimed"] is False
    assert summary["human_annotation_recall"]["rate"] is None
    assert summary["human_annotation_recall"]["display"] == "NA"
    assert summary["human_annotation_recall"]["status"] == "withheld_no_human_inventory"

    summary_with_missed = c3_metrics.summarize_capture(
        capture,
        None,
        human_missed_claims=[{"question_id": "Q-DENOM", "description": "Missed claim"}],
    )
    assert summary_with_missed["extraction_processing_completeness"]["records_with_complete_inventory"]["rate"] == pytest.approx(1.0)
    recall = summary_with_missed["human_annotation_recall"]
    assert recall["numerator"] == 6
    assert recall["denominator"] == 7
    assert recall["rate"] == pytest.approx(6 / 7)

    # Without independent human adjudication, factual accuracy MUST be withheld.
    ha = summary["human_adjudication"]
    assert ha["status"] == "withheld_no_human_adjudication"
    assert ha["round2_factual_accuracy"]["rate"] is None
    assert ha["round2_factual_accuracy"]["display"] == "NA"
    assert ha["round2_interpretation_validity"]["rate"] is None
    assert ha["round1_original_citation_support"]["rate"] is None

    # Zero-denominator empty bundle must emit rate=None and display='NA', never 0.0.
    empty_bundle = _make_bundle(
        answer_text="No key claims here.",
        answer_id="ans-empty",
        verification_id="ver-empty",
        claim_inventory=[],
        claim_evidence=[],
    )
    empty_capture = c3_capture.read_capture(
        [_bundle_line(empty_bundle)],
        {"entries": [_registry_entry("Q-EMPTY", "ans-empty")]},
    )
    empty_summary = c3_metrics.summarize_capture(empty_capture, None)
    for metric_name in (
        "check_workflow_completion",
        "original_citation_support",
        "content_support",
        "traceable_content_support",
        "traceable_among_supported",
        "uncontested_support",
        "conflict_rate",
    ):
        ratio = empty_summary["machine_metrics"][metric_name]
        assert ratio["numerator"] == 0
        assert ratio["denominator"] == 0
        assert ratio["rate"] is None
        assert ratio["display"] == "NA"
    assert empty_summary["supplement_metrics"]["paired_supplement_delta"]["rate"] is None
    assert empty_summary["supplement_metrics"]["paired_supplement_delta"]["display"] == "NA"


def test_c3_shared_citation_one_of_two_and_e3_scope() -> None:
    """Verify 1/2 shared citation across two claims, dedup of repeated resolution, conflict, same_round_other isolation, and E3."""
    from scripts import c3_capture
    from scripts import c3_metrics

    answer_text = "Claim alpha and beta [1]. Duplicate ref [2]. Other supported. Summary [3]. Body [4]."
    bundle = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-shared",
        verification_id="ver-shared",
        claim_inventory=[
            _make_claim(
                "C-A",
                "Claim alpha.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-a",
                        quote="Claim alpha",
                        original_citations=[
                            _make_cit("[1]", "doc-1", relation="supports"),
                            # Identical duplicate resolution must collapse to 1.
                            _make_cit("[1]", "doc-1", relation="supports"),
                        ],
                    )
                ],
            ),
            _make_claim(
                "C-B",
                "Claim beta.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-b",
                        quote="beta [1].",
                        original_citations=[_make_cit("[1]", "doc-1", relation="related_only")],
                    )
                ],
            ),
            _make_claim(
                "C-DUP-CONF",
                "Conflicting duplicate citation.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-dc",
                        quote="Duplicate ref [2].",
                        original_citations=[
                            _make_cit("[2]", "doc-2", relation="supports"),
                            _make_cit("[2]", "doc-2", relation="contradicts"),
                        ],
                    )
                ],
            ),
            _make_claim(
                "C-OTHER",
                "Supported only by same_round_other.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-o",
                        quote="Other supported.",
                        original_citations=[],
                    )
                ],
            ),
            _make_claim(
                "C-E3-OUT",
                "Out of scope body mention.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-out",
                        quote="Body [4].",
                        section_id="sec-body",
                        original_citations=[_make_cit("[4]", "doc-4", relation="supports")],
                    )
                ],
                in_target_scope=False,
                scope_status="out_of_scope",
                check_status="out_of_scope",
            ),
        ],
        claim_evidence=[
            _make_row(
                "C-A",
                "Claim alpha.",
                doc_id="doc-1",
                locator="p1:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-a", "source_scope": "original_citation"}],
            ),
            _make_row(
                "C-B",
                "Claim beta.",
                doc_id="doc-1",
                locator="p1:s2",
                relation="related_only",
                associations=[{"occurrence_id": "occ-b", "source_scope": "original_citation"}],
            ),
            _make_row(
                "C-OTHER",
                "Supported only by same_round_other.",
                doc_id="doc-other",
                locator="p5:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-o", "source_scope": "same_round_other"}],
            ),
        ],
    )
    capture = c3_capture.read_capture(
        [_bundle_line(bundle)],
        {"entries": [_registry_entry("Q-SHARED", "ans-shared")]},
    )
    summary = c3_metrics.summarize_capture(capture, None)
    mm = summary["machine_metrics"]
    # Units in scope: (occ-a,[1])=supports (deduped from 2), (occ-b,[1])=related_only, (occ-dc,[2])=conflicted(excluded from support).
    # C-E3-OUT is out_of_scope so [4] does NOT enter denominator.
    assert mm["original_citation_support"]["numerator"] == 1
    assert mm["original_citation_support"]["denominator"] == 3
    assert mm["counts"]["duplicate_original_citation_resolutions_collapsed"] == 1
    assert mm["counts"]["original_citation_units_conflicted"] == 1
    assert mm["counts"]["out_of_scope_claims"] == 1
    assert mm["counts"]["same_round_other_supported_claims"] == 1
    assert mm["counts"]["same_round_other_new_supported_claims"] == 1
    assert mm["check_workflow_completion"]["denominator"] == 4
    assert mm["check_workflow_completion"]["numerator"] == 4


def test_c3_paired_supplement_delta_design_section_6_1() -> None:
    """Verify Design §6.1 Claim A refused + Claim B unsupported scenario with swapped IDs quarantined."""
    from scripts import c3_capture
    from scripts import c3_metrics

    answer_text = "Claim A text [1]. Claim B text."
    ans_sha = _sha_text(answer_text)
    occ_a = _make_occ(
        answer_text,
        occurrence_id="occ-a",
        quote="Claim A text [1].",
        section_id="sec-1",
        original_citations=[
            _make_cit(
                "[1]",
                "doc-a",
                accessibility="inaccessible",
                inaccessible_reason="http_403_refused",
                relation=None,
            )
        ],
    )
    occ_b = _make_occ(
        answer_text,
        occurrence_id="occ-b",
        quote="Claim B text.",
        section_id="sec-2",
        original_citations=[],
    )
    init_bundle = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-s61",
        verification_id="ver-init-s61",
        claim_inventory=[
            _make_claim("C-A", "Claim A statement.", [occ_a], check_status="complete"),
            _make_claim("C-B", "Claim B statement.", [occ_b], check_status="complete"),
        ],
        claim_evidence=[
            _make_row(
                "C-B",
                "Claim B statement.",
                doc_id=None,
                relation="unsupported",
                associations=[],
            )
        ],
    )
    # Swapped supplement: binds Claim A's parent_claim_id to Claim B's occurrence!
    swapped_supp = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-s61",
        verification_id="ver-supp-swapped",
        record_kind="supplement",
        parent_verification_id="ver-init-s61",
        claim_inventory=[
            _make_claim(
                "S-SWAPPED",
                "Claim A statement.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-sw-b",
                        quote="Claim B text.",
                        section_id="sec-2",
                        original_citations=[],
                    )
                ],
                parent_binding={
                    "parent_claim_id": "C-A",
                    "selected_occurrence_ids": ["occ-b"],
                    "answer_sha256": ans_sha,
                },
            )
        ],
        claim_evidence=[
            _make_row(
                "S-SWAPPED",
                "Claim A statement.",
                doc_id="doc-supp-bad",
                locator="p1:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-sw-b", "source_scope": "supplement"}],
            )
        ],
    )
    # Correctly bound supplement: only Claim A gains support; Claim B remains unsupported.
    valid_supp = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-s61",
        verification_id="ver-supp-valid",
        record_kind="supplement",
        parent_verification_id="ver-init-s61",
        claim_inventory=[
            _make_claim(
                "S-A",
                "Claim A statement.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-sa",
                        quote="Claim A text [1].",
                        section_id="sec-1",
                        original_citations=[],
                    )
                ],
                parent_binding={
                    "parent_claim_id": "C-A",
                    "selected_occurrence_ids": ["occ-a"],
                    "answer_sha256": ans_sha,
                },
            ),
            _make_claim(
                "S-B",
                "Claim B statement.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-sb",
                        quote="Claim B text.",
                        section_id="sec-2",
                        original_citations=[],
                    )
                ],
                parent_binding={
                    "parent_claim_id": "C-B",
                    "selected_occurrence_ids": ["occ-b"],
                    "answer_sha256": ans_sha,
                },
            ),
        ],
        claim_evidence=[
            _make_row(
                "S-A",
                "Claim A statement.",
                doc_id="doc-supp-a",
                locator="p4:s2",
                relation="supports",
                associations=[{"occurrence_id": "occ-sa", "source_scope": "supplement"}],
            ),
            _make_row(
                "S-B",
                "Claim B statement.",
                doc_id=None,
                relation="unsupported",
                associations=[],
            ),
        ],
    )

    capture = c3_capture.read_capture(
        [_bundle_line(init_bundle), _bundle_line(swapped_supp), _bundle_line(valid_supp)],
        {"entries": [_registry_entry("Q-S61", "ans-s61")]},
    )
    assert len(capture.rejected_supplements) == 1
    assert len(capture.supplements) == 1

    summary = c3_metrics.summarize_capture(capture, None)
    _assert_no_legacy_aliases(summary)

    # Initial record metrics unchanged: D32 Claim A completed workflow, original citation 0/1, content support 0/2.
    mm = summary["machine_metrics"]
    assert mm["check_workflow_completion"]["numerator"] == 2
    assert mm["check_workflow_completion"]["denominator"] == 2
    assert mm["original_citation_support"]["numerator"] == 0
    assert mm["original_citation_support"]["denominator"] == 1
    assert mm["content_support"]["numerator"] == 0
    assert mm["content_support"]["denominator"] == 2

    # Paired supplement delta: Claim A excluded (parent inaccessible/refused), Claim B comparable -> 0/1.
    sm = summary["supplement_metrics"]
    assert sm["rejected_supplement_count"] == 1
    assert sm["parent_inaccessible_excluded_count"] == 1
    assert sm["paired_comparable_claim_count"] == 1
    assert sm["paired_newly_supported_claim_count"] == 0
    assert sm["paired_supplement_delta"]["numerator"] == 0
    assert sm["paired_supplement_delta"]["denominator"] == 1
    assert sm["paired_supplement_delta"]["rate"] == pytest.approx(0.0)
    assert sm["paired_supplement_delta"]["display"] == "0/1"
    assert sm["supplement_supported_claim_ids"] == ["ver-init-s61:C-A"]
    assert summary["gaps"]["rejected_supplement_count"] == 1


def test_c3_supplement_duplicate_evidence_and_scope_drift_excluded() -> None:
    """Verify duplicate parent evidence in supplement is not new support and partial occurrence selection is unpaired."""
    from scripts import c3_capture
    from scripts import c3_metrics

    answer_text = "First occ [1]. Second occ."
    ans_sha = _sha_text(answer_text)
    occ_1 = _make_occ(
        answer_text,
        occurrence_id="occ-1",
        quote="First occ [1].",
        section_id="sec-1",
        original_citations=[_make_cit("[1]", "doc-dup", relation="related_only")],
    )
    occ_2 = _make_occ(
        answer_text,
        occurrence_id="occ-2",
        quote="Second occ.",
        section_id="sec-2",
        original_citations=[],
    )
    init_bundle = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-drift",
        verification_id="ver-init-drift",
        claim_inventory=[
            _make_claim("C-DUP", "Duplicate evidence claim.", [occ_1], check_status="complete"),
            _make_claim(
                "C-DRIFT",
                "Two occurrence claim.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-d1",
                        quote="First occ [1].",
                        section_id="sec-1",
                        original_citations=[],
                    ),
                    occ_2,
                ],
                check_status="complete",
            ),
        ],
        claim_evidence=[
            _make_row(
                "C-DUP",
                "Duplicate evidence claim.",
                doc_id="doc-dup",
                locator="p1:s1",
                relation="related_only",
                associations=[{"occurrence_id": "occ-1", "source_scope": "original_citation"}],
            ),
            _make_row(
                "C-DRIFT",
                "Two occurrence claim.",
                doc_id=None,
                relation="unsupported",
                associations=[],
            ),
        ],
    )
    supp_bundle = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-drift",
        verification_id="ver-supp-drift",
        record_kind="supplement",
        parent_verification_id="ver-init-drift",
        claim_inventory=[
            _make_claim(
                "S-DUP",
                "Duplicate evidence claim.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-s1",
                        quote="First occ [1].",
                        section_id="sec-1",
                        original_citations=[],
                    )
                ],
                parent_binding={
                    "parent_claim_id": "C-DUP",
                    "selected_occurrence_ids": ["occ-1"],
                    "answer_sha256": ans_sha,
                },
            ),
            _make_claim(
                "S-DRIFT",
                "Two occurrence claim.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-sd1",
                        quote="First occ [1].",
                        section_id="sec-1",
                        original_citations=[],
                    )
                ],
                parent_binding={
                    "parent_claim_id": "C-DRIFT",
                    "selected_occurrence_ids": ["occ-d1"],
                    "answer_sha256": ans_sha,
                },
            ),
        ],
        claim_evidence=[
            _make_row(
                "S-DUP",
                "Duplicate evidence claim.",
                doc_id="doc-dup",
                locator="p1:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-s1", "source_scope": "supplement"}],
            ),
            _make_row(
                "S-DRIFT",
                "Two occurrence claim.",
                doc_id="doc-new",
                locator="p8:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-sd1", "source_scope": "supplement"}],
            ),
        ],
    )
    capture = c3_capture.read_capture(
        [_bundle_line(init_bundle), _bundle_line(supp_bundle)],
        {"entries": [_registry_entry("Q-DRIFT", "ans-drift")]},
    )
    summary = c3_metrics.summarize_capture(capture, None)
    sm = summary["supplement_metrics"]
    assert sm["duplicate_parent_evidence_row_count"] == 1
    assert sm["scope_drift_excluded_count"] == 1
    assert sm["paired_newly_supported_claim_count"] == 0
    assert sm["paired_supplement_delta"]["numerator"] == 0
    assert sm["paired_supplement_delta"]["denominator"] == 1

    # Hand-crafted CaptureResult with unverified parent bindings must still be excluded.
    import dataclasses

    forged_supp = dataclasses.replace(
        capture.supplements[0], parent_bindings_verified=False
    )
    forged_cap = dataclasses.replace(capture, supplements=(forged_supp,))
    forged_summary = c3_metrics.summarize_capture(forged_cap, None)
    assert forged_summary["supplement_metrics"]["unverified_supplement_binding_count"] == 1
    assert forged_summary["supplement_metrics"]["paired_comparable_claim_count"] == 0
    assert forged_summary["supplement_metrics"]["paired_supplement_delta"]["rate"] is None
    assert forged_summary["supplement_metrics"]["paired_supplement_delta"]["display"] == "NA"


def test_c3_human_adjudication_independent_from_machine(tmp_path: Path) -> None:
    """Verify Round 1 and Round 2 human adjudications stay independent and never alter machine metrics."""
    import dataclasses
    from scripts import c3_blind
    from scripts import c3_capture
    from scripts import c3_metrics

    answer_text = "Fact one [1]. Fact two [2]. Fact three. Fact four [4]. Fact five [5]."
    bundle = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-hum",
        verification_id="ver-hum",
        claim_inventory=[
            _make_claim(
                "C-1",
                "Fact one.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-1",
                        quote="Fact one [1].",
                        original_citations=[_make_cit("[1]", "doc-1", relation="supports")],
                    )
                ],
            ),
            _make_claim(
                "C-2",
                "Fact two.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-2",
                        quote="Fact two [2].",
                        original_citations=[_make_cit("[2]", "doc-2", relation="related_only")],
                    )
                ],
            ),
            _make_claim(
                "C-3",
                "Fact three.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-3",
                        quote="Fact three.",
                        original_citations=[],
                    )
                ],
            ),
            _make_claim(
                "C-4",
                "Fact four.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-4",
                        quote="Fact four [4].",
                        original_citations=[
                            _make_cit(
                                "[4]",
                                "doc-inc",
                                accessibility="inaccessible",
                                inaccessible_reason="paywall",
                                relation=None,
                            )
                        ],
                    )
                ],
            ),
            _make_claim(
                "C-5",
                "Fact five.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-5",
                        quote="Fact five [5].",
                        original_citations=[_make_cit("[5]", "doc-insuff", relation="related_only")],
                    )
                ],
            ),
        ],
        claim_evidence=[
            _make_row(
                "C-1",
                "Fact one.",
                doc_id="doc-1",
                locator="p1:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-1", "source_scope": "original_citation"}],
            ),
            _make_row(
                "C-2",
                "Fact two.",
                doc_id="doc-2",
                locator="p1:s2",
                relation="related_only",
                associations=[{"occurrence_id": "occ-2", "source_scope": "original_citation"}],
            ),
            _make_row(
                "C-3",
                "Fact three.",
                doc_id=None,
                relation="unsupported",
                associations=[],
            ),
            _make_row(
                "C-5",
                "Fact five.",
                doc_id="doc-insuff",
                locator="p1:s5",
                relation="related_only",
                associations=[{"occurrence_id": "occ-5", "source_scope": "original_citation"}],
            ),
        ],
    )
    capture = c3_capture.read_capture(
        [_bundle_line(bundle)],
        {"entries": [_registry_entry("Q-HUM", "ans-hum")]},
    )

    priv_dir = _make_private_dir(tmp_path)
    seats = c3_blind.SeatAssignment(seat_a="rev-a", seat_b="rev-b", seat_tie="rev-tie")
    reader = _make_full_context_reader(
        {
            ("doc-1", "v1", "upstream"): "Full context for doc-1. " * 20,
            ("doc-2", "v1", "upstream"): "Full context for doc-2. " * 20,
        }
    )

    r1_dir = tmp_path / "r1"
    r1_map_path = priv_dir / "r1_map.json"
    sample = capture.samples[0]
    r1_assignments = {
        c3_blind.round1_item_key(sample, "C-1", "occ-1"): c3_blind.SeatAssignment(
            seat_a="r1a-1", seat_b="r1b-1", seat_tie="r1t-1"
        ),
        c3_blind.round1_item_key(sample, "C-2", "occ-2"): c3_blind.SeatAssignment(
            seat_a="r1a-2", seat_b="r1b-2", seat_tie="r1t-2"
        ),
        c3_blind.round1_item_key(sample, "C-3", "occ-3"): c3_blind.SeatAssignment(
            seat_a="r1a-3", seat_b="r1b-3", seat_tie="r1t-3"
        ),
        c3_blind.round1_item_key(sample, "C-4", "occ-4"): c3_blind.SeatAssignment(
            seat_a="r1a-4", seat_b="r1b-4", seat_tie="r1t-4"
        ),
        c3_blind.round1_item_key(sample, "C-5", "occ-5"): c3_blind.SeatAssignment(
            seat_a="r1a-5", seat_b="r1b-5", seat_tie="r1t-5"
        ),
    }
    r1_pkg = c3_blind.build_original_sheet(
        capture,
        output_dir=r1_dir,
        secret_mapping_path=r1_map_path,
        assignments=r1_assignments,
        context_reader=reader,
    )
    r1_map = json.loads(r1_map_path.read_text(encoding="utf-8"))
    r1_subs = []
    r1_ties = []
    for item in r1_map["items"]:
        bid = item["blind_id"]
        cid = item["claim_id"]
        sa, sb, st = item["seat_a"], item["seat_b"], item["seat_tie"]
        for mat in item["materials"]:
            m_bid = mat["material_blind_id"]
            if not mat["has_original_citation"]:
                for rev in (sa, sb):
                    r1_subs.append(
                        c3_blind.RoundSubmission(
                            blind_id=bid,
                            material_blind_id=m_bid,
                            reviewer_id=rev,
                            accessibility="not_applicable",
                            citation_relation="unjudgeable",
                        )
                    )
            elif cid == "C-1":
                # Deliberate disagreement resolved by tie-breaker as contradicts.
                r1_subs.append(
                    c3_blind.RoundSubmission(
                        blind_id=bid,
                        material_blind_id=m_bid,
                        reviewer_id=sa,
                        accessibility="accessible",
                        citation_relation="supports",
                    )
                )
                r1_subs.append(
                    c3_blind.RoundSubmission(
                        blind_id=bid,
                        material_blind_id=m_bid,
                        reviewer_id=sb,
                        accessibility="accessible",
                        citation_relation="contradicts",
                    )
                )
                r1_ties.append(
                    c3_blind.TieBreakerDecision(
                        blind_id=bid,
                        material_blind_id=m_bid,
                        reviewer_id=st,
                        accessibility="accessible",
                        citation_relation="contradicts",
                        reason="tie_resolved_contradicts",
                    )
                )
            elif cid == "C-4":
                for rev in (sa, sb):
                    r1_subs.append(
                        c3_blind.RoundSubmission(
                            blind_id=bid,
                            material_blind_id=m_bid,
                            reviewer_id=rev,
                            accessibility="inaccessible",
                            citation_relation="unjudgeable",
                            reason="paywall_confirmed",
                        )
                    )
            elif cid == "C-5":
                for rev in (sa, sb):
                    r1_subs.append(
                        c3_blind.RoundSubmission(
                            blind_id=bid,
                            material_blind_id=m_bid,
                            reviewer_id=rev,
                            accessibility="unjudgeable",
                            citation_relation="unjudgeable",
                            reason="missing_full_context",
                        )
                    )
            else:
                # C-2: human says supports (opposite of machine related_only!).
                for rev in (sa, sb):
                    r1_subs.append(
                        c3_blind.RoundSubmission(
                            blind_id=bid,
                            material_blind_id=m_bid,
                            reviewer_id=rev,
                            accessibility="accessible",
                            citation_relation="supports",
                        )
                    )

    lock1 = c3_blind.lock_round(
        r1_pkg,
        submissions=r1_subs,
        tie_breakers=r1_ties,
        approval_record={
            "approver_id": "auditor",
            "approved_at": "2026-12-22T00:00:00Z",
            "approval_scope": c3_blind.ROUND1_NAME,
            "batch_digest": r1_pkg.batch_digest,
            "sheet_digest": r1_pkg.sheet_digest,
        },
    )

    r2_dir = tmp_path / "r2"
    r2_map_path = priv_dir / "r2_map.json"
    r2_pkg = c3_blind.open_fact_round(
        lock1,
        capture,
        round1_mapping_path=r1_map_path,
        round1_sheet_path=r1_pkg.sheet_json_path,
        output_dir=r2_dir,
        secret_mapping_path=r2_map_path,
        default_seats=seats,
        context_reader=reader,
    )
    r2_map = json.loads(r2_map_path.read_text(encoding="utf-8"))
    r2_subs = []
    r2_ties = []
    for item in r2_map["items"]:
        bid = item["blind_id"]
        cid = item["claim_id"]
        if cid == "C-1":
            # Round 2 disagreement resolved by tie-breaker on interpretation_valid.
            r2_subs.append(
                c3_blind.RoundSubmission(
                    blind_id=bid,
                    reviewer_id="rev-a",
                    factual_correctness="correct",
                    interpretation_valid="valid",
                )
            )
            r2_subs.append(
                c3_blind.RoundSubmission(
                    blind_id=bid,
                    reviewer_id="rev-b",
                    factual_correctness="correct",
                    interpretation_valid="invalid",
                )
            )
            r2_ties.append(
                c3_blind.TieBreakerDecision(
                    blind_id=bid,
                    reviewer_id="rev-tie",
                    factual_correctness="correct",
                    interpretation_valid="invalid",
                    reason="tie_resolved_interp_invalid",
                )
            )
            continue
        if cid == "C-2":
            fact_v, interp_v = "incorrect", "valid"
        else:
            fact_v, interp_v = "unjudgeable", "unjudgeable"
        for rev in ("rev-a", "rev-b"):
            r2_subs.append(
                c3_blind.RoundSubmission(
                    blind_id=bid,
                    reviewer_id=rev,
                    factual_correctness=fact_v,
                    interpretation_valid=interp_v,
                )
            )
    lock2 = c3_blind.lock_round(
        r2_pkg,
        submissions=r2_subs,
        tie_breakers=r2_ties,
        approval_record={
            "approver_id": "auditor",
            "approved_at": "2026-12-22T00:01:00Z",
            "approval_scope": c3_blind.ROUND2_NAME,
            "batch_digest": r2_pkg.batch_digest,
            "sheet_digest": r2_pkg.sheet_digest,
        },
    )
    adj = c3_blind.unblind_locked(
        lock1,
        lock2,
        round1_mapping_path=r1_map_path,
        round2_mapping_path=r2_map_path,
        round1_sheet_path=r1_pkg.sheet_json_path,
        round2_sheet_path=r2_pkg.sheet_json_path,
    )

    without_human = c3_metrics.summarize_capture(capture, None)
    with_human = c3_metrics.summarize_capture(capture, adj)
    _assert_no_legacy_aliases(with_human)

    # Human adjudication must NOT rewrite machine / Round 1 capture metrics!
    assert with_human["machine_metrics"] == without_human["machine_metrics"]

    ha = with_human["human_adjudication"]
    assert ha["status"] == "verified_virtual_adjudications"
    assert ha["is_virtual_record"] is True
    assert ha["batch_digest_verified"] is True
    assert ha["round1_original_citation_support"]["numerator"] == 1
    assert ha["round1_original_citation_support"]["denominator"] == 2
    assert ha["round1_original_citation_support_all_cited"]["numerator"] == 1
    assert ha["round1_original_citation_support_all_cited"]["denominator"] == 4
    assert ha["round1_disagreement_rate"]["numerator"] == 1
    assert ha["round1_disagreement_rate"]["denominator"] == 5
    assert ha["counts"]["round1_tie_breaker_resolved"] == 1
    assert ha["counts"]["round1_inaccessible"] == 1
    assert ha["counts"]["round1_unjudgeable"] == 1
    assert ha["counts"]["round1_unjudgeable_total"] == 2
    assert ha["round2_factual_accuracy"]["numerator"] == 1
    assert ha["round2_factual_accuracy"]["denominator"] == 2
    assert ha["round2_interpretation_validity"]["numerator"] == 1
    assert ha["round2_interpretation_validity"]["denominator"] == 2
    assert ha["round2_disagreement_rate"]["numerator"] == 1
    assert ha["round2_disagreement_rate"]["denominator"] == 5
    assert ha["counts"]["round2_tie_breaker_resolved"] == 1
    assert ha["counts"]["round2_factual_unjudgeable"] == 3
    assert ha["counts"]["round2_interpretation_unjudgeable"] == 3
    assert ha["counts"]["round1_neutral_placeholders"] == 1

    # Tampered batch_digest, non-virtual flag, or inconsistent resolved_by must be rejected.
    bad_digest = dataclasses.replace(adj, batch_digest="0" * 64)
    with pytest.raises(ValueError, match="batch_digest"):
        c3_metrics.summarize_capture(capture, bad_digest)
    non_virtual = dataclasses.replace(adj, is_virtual_record=False)
    with pytest.raises(ValueError, match="virtual"):
        c3_metrics.summarize_capture(capture, non_virtual)
    bad_resolved = dataclasses.replace(
        adj,
        original_citations=(
            dataclasses.replace(adj.original_citations[0], resolved_by="wrong_seat"),
            *adj.original_citations[1:],
        ),
    )
    with pytest.raises(ValueError, match="resolved_by"):
        c3_metrics.summarize_capture(capture, bad_resolved)


def test_c3_incomplete_capture_reports_known_scope_only() -> None:
    """Verify incomplete captures disclose known scope counts and gaps without extrapolating rates or coercing missing items."""
    from scripts import c3_capture
    from scripts import c3_metrics

    answer_text = "Verified fact."
    good_bundle = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-ok",
        verification_id="ver-ok",
        claim_inventory=[
            _make_claim(
                "C-OK",
                "Verified fact.",
                [_make_occ(answer_text, occurrence_id="occ-ok", quote="Verified fact.")],
            )
        ],
        claim_evidence=[
            _make_row(
                "C-OK",
                "Verified fact.",
                doc_id="doc-ok",
                locator="p1:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-ok", "source_scope": "same_round_other"}],
            )
        ],
    )
    unverified_env = {
        "status": "unverified",
        "reason": "legacy_not_collected",
        "answer_identity": {
            "kind": "non_v2",
            "answer_id": "ans-legacy",
            "answer_sha256": _sha_text("Legacy answer."),
        },
    }
    unknown_bundle = _make_bundle(
        answer_text="Unknown.",
        answer_id="ans-unknown",
        verification_id="ver-unknown",
        claim_inventory=[],
        claim_evidence=[],
    )
    capture = c3_capture.read_capture(
        [
            _bundle_line(good_bundle),
            _bundle_line(unverified_env),
            _bundle_line(unknown_bundle),
            b"{invalid-json",
        ],
        {
            "entries": [
                _registry_entry("Q-OK", "ans-ok"),
                _registry_entry("Q-LEG", "ans-legacy", expected_state="unverified"),
                _registry_entry("Q-MISS", "ans-miss"),
            ]
        },
    )
    summary = c3_metrics.summarize_capture(capture, None)
    assert summary["scope"]["input_complete"] is False
    assert summary["scope"]["reporting_mode"] == "known_scope_only"
    assert summary["gaps"]["unverified_record_count"] == 1
    assert summary["gaps"]["unknown_record_count"] == 1
    assert summary["gaps"]["conflict_count"] == 1
    assert summary["gaps"]["unmatched_slot_count"] == 1

    # Overall batch rates withheld while known numerator/denominator stay exact.
    wf = summary["machine_metrics"]["check_workflow_completion"]
    assert wf["numerator"] == 1
    assert wf["denominator"] == 1
    assert wf["rate"] is None
    assert wf["display"] == "NA"
    assert wf["status"] == "known_scope_only_incomplete_input"
    assert summary["machine_metrics"]["counts"]["unsupported_only_claims"] == 0

    # Complete individual record retains its own scoped ratio.
    rec_wf = summary["records"][0]["check_workflow_completion"]
    assert rec_wf["numerator"] == 1
    assert rec_wf["denominator"] == 1
    assert rec_wf["rate"] == pytest.approx(1.0)

    # Record with inventory_status='incomplete' reports 0/1 inventory completeness and gates machine rates.
    partial_bundle = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-part",
        verification_id="ver-part",
        inventory_status="incomplete",
        verification_status="incomplete",
        incomplete_reason="section_timeout",
        claim_inventory=[
            _make_claim(
                "C-PART",
                "Verified fact.",
                [_make_occ(answer_text, occurrence_id="occ-p", quote="Verified fact.")],
            )
        ],
        claim_evidence=[],
    )
    partial_cap = c3_capture.read_capture(
        [_bundle_line(partial_bundle)],
        {"entries": [_registry_entry("Q-PART", "ans-part")]},
    )
    partial_summary = c3_metrics.summarize_capture(partial_cap, None)
    assert partial_summary["scope"]["input_complete"] is False
    assert partial_summary["gaps"]["incomplete_inventory_record_count"] == 1
    inv_comp = partial_summary["extraction_processing_completeness"]["records_with_complete_inventory"]
    assert inv_comp["numerator"] == 0
    assert inv_comp["denominator"] == 1
    assert inv_comp["rate"] == pytest.approx(0.0)
    assert partial_summary["machine_metrics"]["content_support"]["rate"] is None
    assert partial_summary["records"][0]["content_support"]["rate"] is None


def test_c3_cli_mode_isolation_and_no_bot_imports(tmp_path: Path) -> None:
    """Verify CLI --mode c3_v2, mixed-flag rejection, no legacy aliases, and zero Bot imports."""
    import ast
    from scripts import audit_common
    from scripts import c3_blind
    from scripts import c3_capture

    answer_text = "CLI claim [1]."
    bundle = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-cli",
        verification_id="ver-cli",
        claim_inventory=[
            _make_claim(
                "C-CLI",
                "CLI claim.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-cli",
                        quote="CLI claim [1].",
                        original_citations=[_make_cit("[1]", "doc-cli", relation="supports")],
                    )
                ],
            )
        ],
        claim_evidence=[
            _make_row(
                "C-CLI",
                "CLI claim.",
                doc_id="doc-cli",
                locator="p1:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-cli", "source_scope": "original_citation"}],
            )
        ],
    )
    cap_path = tmp_path / "capture.jsonl"
    reg_path = tmp_path / "registry.json"
    reg = {"entries": [_registry_entry("Q-CLI", "ans-cli")]}
    cap_bytes = _bundle_line(bundle) + b"\n"
    cap_path.write_bytes(cap_bytes)
    reg_path.write_bytes(audit_common.canonical_json_bytes(reg))

    # Build real unblinded adjudications JSON file to test --adjudications-json end-to-end.
    capture = c3_capture.read_capture([_bundle_line(bundle)], reg)
    priv_dir = _make_private_dir(tmp_path)
    seats = c3_blind.SeatAssignment(seat_a="a", seat_b="b", seat_tie="t")
    reader = _make_full_context_reader({("doc-cli", "v1", "upstream"): "Doc text. " * 30})
    r1_map_path = priv_dir / "r1.json"
    r1_pkg = c3_blind.build_original_sheet(
        capture,
        output_dir=tmp_path / "r1",
        secret_mapping_path=r1_map_path,
        default_seats=seats,
        context_reader=reader,
    )
    r1_map = json.loads(r1_map_path.read_text(encoding="utf-8"))
    item1 = r1_map["items"][0]
    m1 = item1["materials"][0]["material_blind_id"]
    lock1 = c3_blind.lock_round(
        r1_pkg,
        submissions=[
            c3_blind.RoundSubmission(
                blind_id=item1["blind_id"],
                material_blind_id=m1,
                reviewer_id=rev,
                accessibility="accessible",
                citation_relation="supports",
            )
            for rev in ("a", "b")
        ],
        approval_record={
            "approver_id": "auditor",
            "approved_at": "2026-12-22T00:00:00Z",
            "approval_scope": c3_blind.ROUND1_NAME,
            "batch_digest": r1_pkg.batch_digest,
            "sheet_digest": r1_pkg.sheet_digest,
        },
    )
    r2_map_path = priv_dir / "r2.json"
    r2_pkg = c3_blind.open_fact_round(
        lock1,
        capture,
        round1_mapping_path=r1_map_path,
        round1_sheet_path=r1_pkg.sheet_json_path,
        output_dir=tmp_path / "r2",
        secret_mapping_path=r2_map_path,
        default_seats=seats,
        context_reader=reader,
    )
    r2_map = json.loads(r2_map_path.read_text(encoding="utf-8"))
    item2 = r2_map["items"][0]
    lock2 = c3_blind.lock_round(
        r2_pkg,
        submissions=[
            c3_blind.RoundSubmission(
                blind_id=item2["blind_id"],
                reviewer_id=rev,
                factual_correctness="correct",
                interpretation_valid="valid",
            )
            for rev in ("a", "b")
        ],
        approval_record={
            "approver_id": "auditor",
            "approved_at": "2026-12-22T00:01:00Z",
            "approval_scope": c3_blind.ROUND2_NAME,
            "batch_digest": r2_pkg.batch_digest,
            "sheet_digest": r2_pkg.sheet_digest,
        },
    )
    adj = c3_blind.unblind_locked(
        lock1,
        lock2,
        round1_mapping_path=r1_map_path,
        round2_mapping_path=r2_map_path,
        round1_sheet_path=r1_pkg.sheet_json_path,
        round2_sheet_path=r2_pkg.sheet_json_path,
    )
    adj_path = tmp_path / "adjudications.json"
    adj_path.write_bytes(audit_common.canonical_json_bytes(adj.to_dict()) + b"\n")

    out_dir = tmp_path / "c3_metrics_out"
    proc = subprocess.run(
        [
            PY_EXE,
            str(REPO_ROOT / "scripts" / "report_claim_metrics.py"),
            "--mode",
            "c3_v2",
            "--capture-input",
            str(cap_path),
            "--registry-json",
            str(reg_path),
            "--adjudications-json",
            str(adj_path),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    summary_payload = audit_common.load_strict_json_bytes(
        (out_dir / "c3_metrics_summary.json").read_bytes()
    )
    _assert_no_legacy_aliases(summary_payload)
    assert summary_payload["schema_version"] == 2
    assert summary_payload["human_adjudication"]["round2_factual_accuracy"]["rate"] == pytest.approx(1.0)
    assert (out_dir / "c3_metrics_records.tsv").exists()
    import csv
    from scripts import c3_metrics

    with (out_dir / "c3_metrics_records.tsv").open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        assert reader.fieldnames == list(c3_metrics.RECORDS_TSV_COLUMNS)
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["question_id"] == "Q-CLI"
    assert rows[0]["verification_id"] == "ver-cli"
    assert rows[0]["workflow_completion_display"] == "1/1"
    assert rows[0]["original_citation_display"] == "1/1"

    # Symlink inputs must fail closed before reading.
    sym_cap = tmp_path / "sym_capture.jsonl"
    sym_cap.symlink_to(cap_path)
    sym_proc = subprocess.run(
        [
            PY_EXE,
            str(REPO_ROOT / "scripts" / "report_claim_metrics.py"),
            "--mode",
            "c3_v2",
            "--capture-input",
            str(sym_cap),
            "--registry-json",
            str(reg_path),
            "--output-dir",
            str(tmp_path / "sym_out"),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert sym_proc.returncode != 0
    assert "symbolic link" in sym_proc.stderr.lower() or "symlink" in sym_proc.stderr.lower() or "ValueError" in sym_proc.stderr

    prov = audit_common.load_strict_json_bytes(
        (out_dir / "c3_metrics_provenance.json").read_bytes()
    )
    assert prov["schema_version"] == 2
    assert prov["mode"] == "c3_v2_metrics"

    # Mixed v1/v2 flags must fail cleanly.
    mixed = subprocess.run(
        [
            PY_EXE,
            str(REPO_ROOT / "scripts" / "report_claim_metrics.py"),
            "--mode",
            "c3_v2",
            "--capture-input",
            str(cap_path),
            "--registry-json",
            str(reg_path),
            "--fdr-alpha",
            "0.05",
            "--output-dir",
            str(tmp_path / "bad_out"),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert mixed.returncode != 0

    mixed_v1 = subprocess.run(
        [
            PY_EXE,
            str(REPO_ROOT / "scripts" / "report_claim_metrics.py"),
            "--capture-input",
            str(cap_path),
            "--output-dir",
            str(tmp_path / "bad_out_v1"),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert mixed_v1.returncode != 0

    # AST check: zero Phytomni-Bot runtime imports in c3_metrics.py and report_claim_metrics.py.
    for script_name in ("c3_metrics.py", "report_claim_metrics.py"):
        tree = ast.parse((REPO_ROOT / "scripts" / script_name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("mcp_server_phytomni", "mcp_client_phytomni"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("mcp_server_phytomni", "mcp_client_phytomni"))


def test_c3_duplicate_conflicts_and_inconsistent_complete_fail_closed() -> None:
    """Verify duplicate relation conflicts never award support/D32 and inconsistent complete claims fail closed."""
    from scripts import c3_capture
    from scripts import c3_metrics

    answer_text = "Dup A [1]. Dup B [2]. Dup C [3]. Dup D [4]. Trans [5]. Unatt [6]. Reason [7]. Mixed [8]."
    bundle = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-fc",
        verification_id="ver-fc",
        incomplete_reason="sample_gap_recorded",
        claim_inventory=[
            _make_claim(
                "C-SR",
                "Supports vs related_only.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-sr",
                        quote="Dup A [1].",
                        original_citations=[
                            _make_cit("[1]", "doc-1", relation="supports"),
                            _make_cit("[1]", "doc-1", relation="related_only"),
                        ],
                    )
                ],
            ),
            _make_claim(
                "C-SN",
                "Supports vs None.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-sn",
                        quote="Dup B [2].",
                        original_citations=[
                            _make_cit("[2]", "doc-2", relation="supports"),
                            _make_cit("[2]", "doc-2", relation=None),
                        ],
                    )
                ],
            ),
            _make_claim(
                "C-CR",
                "Contradicts vs related_only.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-cr",
                        quote="Dup C [3].",
                        original_citations=[
                            _make_cit("[3]", "doc-3", relation="contradicts"),
                            _make_cit("[3]", "doc-3", relation="related_only"),
                        ],
                    )
                ],
            ),
            _make_claim(
                "C-AI",
                "Accessible vs inaccessible.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-ai",
                        quote="Dup D [4].",
                        original_citations=[
                            _make_cit("[4]", "doc-4", relation="supports"),
                            _make_cit(
                                "[4]",
                                "doc-4",
                                accessibility="inaccessible",
                                inaccessible_reason="denied",
                                relation=None,
                            ),
                        ],
                    )
                ],
            ),
            _make_claim(
                "C-TR",
                "Complete with transient failure.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-tr",
                        quote="Trans [5].",
                        original_citations=[
                            _make_cit(
                                "[5]",
                                "doc-5",
                                accessibility="transient_failure",
                                relation=None,
                            )
                        ],
                    )
                ],
                check_status="complete",
            ),
            _make_claim(
                "C-UA",
                "Complete with unattempted citation.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-ua",
                        quote="Unatt [6].",
                        original_citations=[
                            _make_cit(
                                "[6]",
                                "doc-6",
                                accessibility="unattempted",
                                relation=None,
                            )
                        ],
                    )
                ],
                check_status="complete",
            ),
            _make_claim(
                "C-RS",
                "Complete with incomplete_reason.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-rs",
                        quote="Reason [7].",
                        original_citations=[],
                    )
                ],
                check_status="complete",
                incomplete_reason="partial_batch",
            ),
            _make_claim(
                "C-MX",
                "Original supports vs row contradicts.",
                [
                    _make_occ(
                        answer_text,
                        occurrence_id="occ-mx",
                        quote="Mixed [8].",
                        original_citations=[_make_cit("[8]", "doc-8", relation="supports")],
                    )
                ],
                check_status="complete",
            ),
        ],
        claim_evidence=[
            _make_row(
                "C-MX",
                "Original supports vs row contradicts.",
                doc_id="doc-8-other",
                locator="p2:s1",
                relation="contradicts",
                associations=[{"occurrence_id": "occ-mx", "source_scope": "same_round_other"}],
            )
        ],
    )
    capture = c3_capture.read_capture(
        [_bundle_line(bundle)],
        {"entries": [_registry_entry("Q-FC", "ans-fc")]},
    )
    summary = c3_metrics.summarize_capture(capture, None)
    mm = summary["machine_metrics"]
    counts = mm["counts"]
    assert counts["original_citation_units_conflicted"] == 4
    assert counts["original_citation_units_supported"] == 1  # only C-MX [8]
    assert counts["original_citation_units_contradicts"] == 0
    assert counts["original_citation_units_inaccessible"] == 0
    assert counts["d32_inaccessible_completed_claims"] == 0
    assert counts["inconsistent_complete_claims"] == 3
    assert mm["check_workflow_completion"]["numerator"] == 5
    assert mm["check_workflow_completion"]["denominator"] == 8
    assert summary["scope"]["verification_complete"] is False
    per_claim = {item["claim_id"]: item for item in summary["records"][0]["per_claim"]}
    assert per_claim["C-MX"]["is_conflict"] is True
    assert per_claim["C-MX"]["is_uncontested_supported"] is False
    assert per_claim["C-TR"]["workflow_completed"] is False
    assert per_claim["C-UA"]["workflow_completed"] is False
    assert per_claim["C-RS"]["workflow_completed"] is False


def test_c3_human_missed_claims_validation_and_gating() -> None:
    """Verify human_missed_claims rejects malformed/duplicate/out-of-scope entries and gates incomplete captures."""
    from scripts import c3_capture
    from scripts import c3_metrics

    answer_text = "Fact alpha."
    complete_bundle = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-m1",
        verification_id="ver-m1",
        claim_inventory=[
            _make_claim(
                "C-1",
                "Fact alpha.",
                [_make_occ(answer_text, occurrence_id="occ-1", quote="Fact alpha.")],
            )
        ],
        claim_evidence=[],
    )
    cap = c3_capture.read_capture(
        [_bundle_line(complete_bundle)],
        {"entries": [_registry_entry("Q-M1", "ans-m1")]},
    )

    for bad_input in (
        ["not-a-mapping"],
        [{}],
        [{"question_id": "Q-M1"}],
        [{"question_id": "Q-OTHER", "description": "Wrong question"}],
        [{"question_id": "Q-M1", "condition": "cond-B", "replicate_id": "rep-1", "description": "Wrong slot"}],
        [{"question_id": "Q-M1", "claim_text": "legacy alias"}],
        [
            {"question_id": "Q-M1", "description": "Same missed claim"},
            {"question_id": "Q-M1", "description": "Same missed claim"},
        ],
    ):
        with pytest.raises(ValueError):
            c3_metrics.summarize_capture(cap, None, human_missed_claims=bad_input)

    inc_bundle = _make_bundle(
        answer_text=answer_text,
        answer_id="ans-m2",
        verification_id="ver-m2",
        inventory_status="incomplete",
        verification_status="incomplete",
        incomplete_reason="truncated_section",
        claim_inventory=[
            _make_claim(
                "C-1",
                "Fact alpha.",
                [_make_occ(answer_text, occurrence_id="occ-1", quote="Fact alpha.")],
            )
        ],
        claim_evidence=[],
    )
    inc_cap = c3_capture.read_capture(
        [_bundle_line(inc_bundle)],
        {"entries": [_registry_entry("Q-M2", "ans-m2")]},
    )
    inc_summary = c3_metrics.summarize_capture(
        inc_cap,
        None,
        human_missed_claims=[{"question_id": "Q-M2", "description": "Missed claim"}],
    )
    recall = inc_summary["human_annotation_recall"]
    assert recall["rate"] is None
    assert recall["display"] == "NA"
    assert recall["status"] == "known_scope_only_incomplete_input"


def test_c3_paired_supplement_edge_cases() -> None:
    """Verify paired supplement edge cases: inaccessible+related_only, scope drift, conflict parent, new conflicts, gating, and qualified IDs."""
    from scripts import c3_capture
    from scripts import c3_metrics

    text_1 = "Inacc [1]. Drift A. Drift B. Conf parent. Supp parent. Unsupp conf."
    sha_1 = _sha_text(text_1)
    init_1 = _make_bundle(
        answer_text=text_1,
        answer_id="ans-pe1",
        verification_id="ver-pe1",
        claim_inventory=[
            _make_claim(
                "C-IR",
                "Inaccessible with related_only.",
                [
                    _make_occ(
                        text_1,
                        occurrence_id="occ-ir",
                        quote="Inacc [1].",
                        original_citations=[
                            _make_cit(
                                "[1]",
                                "doc-ir",
                                accessibility="inaccessible",
                                inaccessible_reason="denied",
                                relation=None,
                            )
                        ],
                    )
                ],
            ),
            _make_claim(
                "C-DR",
                "Scope drift claim.",
                [
                    _make_occ(text_1, occurrence_id="occ-da", quote="Drift A.", section_id="sec-1"),
                    _make_occ(text_1, occurrence_id="occ-db", quote="Drift B.", section_id="sec-2"),
                ],
            ),
            _make_claim(
                "C-CF",
                "Conflicted parent claim.",
                [_make_occ(text_1, occurrence_id="occ-cf", quote="Conf parent.")],
                has_conflict=True,
            ),
            _make_claim(
                "C-SP",
                "Supported parent claim.",
                [_make_occ(text_1, occurrence_id="occ-sp", quote="Supp parent.")],
            ),
            _make_claim(
                "C-UC",
                "Unsupported parent getting conflict.",
                [_make_occ(text_1, occurrence_id="occ-uc", quote="Unsupp conf.")],
            ),
        ],
        claim_evidence=[
            _make_row(
                "C-IR",
                "Inaccessible with related_only.",
                doc_id="doc-rel",
                locator="p1:s1",
                relation="related_only",
                associations=[{"occurrence_id": "occ-ir", "source_scope": "same_round_other"}],
            ),
            _make_row("C-DR", "Scope drift claim.", doc_id=None, relation="unsupported"),
            _make_row(
                "C-CF",
                "Conflicted parent claim.",
                doc_id="doc-cf-s",
                locator="p1:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-cf", "source_scope": "same_round_other"}],
            ),
            _make_row(
                "C-CF",
                "Conflicted parent claim.",
                doc_id="doc-cf-c",
                locator="p1:s2",
                relation="contradicts",
                associations=[{"occurrence_id": "occ-cf", "source_scope": "same_round_other"}],
            ),
            _make_row(
                "C-SP",
                "Supported parent claim.",
                doc_id="doc-sp",
                locator="p1:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-sp", "source_scope": "same_round_other"}],
            ),
            _make_row(
                "C-UC",
                "Unsupported parent getting conflict.",
                doc_id=None,
                relation="unsupported",
            ),
        ],
    )
    supp_1 = _make_bundle(
        answer_text=text_1,
        answer_id="ans-pe1",
        verification_id="ver-ps1",
        record_kind="supplement",
        parent_verification_id="ver-pe1",
        claim_inventory=[
            _make_claim(
                "S-IR",
                "Inaccessible with related_only.",
                [_make_occ(text_1, occurrence_id="occ-s-ir", quote="Inacc [1].")],
                parent_binding={"parent_claim_id": "C-IR", "selected_occurrence_ids": ["occ-ir"], "answer_sha256": sha_1},
            ),
            _make_claim(
                "S-DR",
                "Scope drift claim.",
                [_make_occ(text_1, occurrence_id="occ-s-da", quote="Drift A.", section_id="sec-1")],
                parent_binding={"parent_claim_id": "C-DR", "selected_occurrence_ids": ["occ-da"], "answer_sha256": sha_1},
            ),
            _make_claim(
                "S-CF",
                "Conflicted parent claim.",
                [_make_occ(text_1, occurrence_id="occ-s-cf", quote="Conf parent.")],
                parent_binding={"parent_claim_id": "C-CF", "selected_occurrence_ids": ["occ-cf"], "answer_sha256": sha_1},
            ),
            _make_claim(
                "S-SP",
                "Supported parent claim.",
                [_make_occ(text_1, occurrence_id="occ-s-sp", quote="Supp parent.")],
                parent_binding={"parent_claim_id": "C-SP", "selected_occurrence_ids": ["occ-sp"], "answer_sha256": sha_1},
            ),
            _make_claim(
                "S-UC",
                "Unsupported parent getting conflict.",
                [_make_occ(text_1, occurrence_id="occ-s-uc", quote="Unsupp conf.")],
                has_conflict=True,
                parent_binding={"parent_claim_id": "C-UC", "selected_occurrence_ids": ["occ-uc"], "answer_sha256": sha_1},
            ),
        ],
        claim_evidence=[
            _make_row(
                "S-IR",
                "Inaccessible with related_only.",
                doc_id="doc-s-ir",
                locator="p2:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-s-ir", "source_scope": "supplement"}],
            ),
            _make_row(
                "S-DR",
                "Scope drift claim.",
                doc_id="doc-s-dr",
                locator="p2:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-s-da", "source_scope": "supplement"}],
            ),
            _make_row(
                "S-CF",
                "Conflicted parent claim.",
                doc_id="doc-s-cf",
                locator="p2:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-s-cf", "source_scope": "supplement"}],
            ),
            _make_row(
                "S-SP",
                "Supported parent claim.",
                doc_id="doc-s-sp",
                locator="p2:s1",
                relation="contradicts",
                associations=[{"occurrence_id": "occ-s-sp", "source_scope": "supplement"}],
            ),
            _make_row(
                "S-UC",
                "Unsupported parent getting conflict.",
                doc_id="doc-s-uc",
                locator="p2:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-s-uc", "source_scope": "supplement"}],
            ),
        ],
    )

    # Two distinct questions sharing claim_id "C-1" must keep qualified IDs distinct.
    t_shared = "Shared ID claim."
    s_shared = _sha_text(t_shared)
    q1_init = _make_bundle(
        answer_text=t_shared,
        answer_id="ans-q1",
        verification_id="ver-q1",
        claim_inventory=[_make_claim("C-1", "Shared ID claim.", [_make_occ(t_shared, occurrence_id="occ-q1", quote=t_shared)])],
        claim_evidence=[_make_row("C-1", "Shared ID claim.", doc_id=None, relation="unsupported")],
    )
    q1_supp = _make_bundle(
        answer_text=t_shared,
        answer_id="ans-q1",
        verification_id="ver-q1s",
        record_kind="supplement",
        parent_verification_id="ver-q1",
        claim_inventory=[
            _make_claim(
                "S-1",
                "Shared ID claim.",
                [_make_occ(t_shared, occurrence_id="occ-q1s", quote=t_shared)],
                parent_binding={"parent_claim_id": "C-1", "selected_occurrence_ids": ["occ-q1"], "answer_sha256": s_shared},
            )
        ],
        claim_evidence=[
            _make_row(
                "S-1",
                "Shared ID claim.",
                doc_id="doc-q1",
                locator="p1:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-q1s", "source_scope": "supplement"}],
            )
        ],
    )
    q2_init = _make_bundle(
        answer_text=t_shared,
        answer_id="ans-q2",
        verification_id="ver-q2",
        claim_inventory=[_make_claim("C-1", "Shared ID claim.", [_make_occ(t_shared, occurrence_id="occ-q2", quote=t_shared)])],
        claim_evidence=[_make_row("C-1", "Shared ID claim.", doc_id=None, relation="unsupported")],
    )
    q2_supp = _make_bundle(
        answer_text=t_shared,
        answer_id="ans-q2",
        verification_id="ver-q2s",
        record_kind="supplement",
        parent_verification_id="ver-q2",
        inventory_status="incomplete",
        verification_status="incomplete",
        incomplete_reason="supp_partial",
        claim_inventory=[
            _make_claim(
                "S-1",
                "Shared ID claim.",
                [_make_occ(t_shared, occurrence_id="occ-q2s", quote=t_shared)],
                parent_binding={"parent_claim_id": "C-1", "selected_occurrence_ids": ["occ-q2"], "answer_sha256": s_shared},
            )
        ],
        claim_evidence=[
            _make_row(
                "S-1",
                "Shared ID claim.",
                doc_id="doc-q2",
                locator="p1:s1",
                relation="supports",
                associations=[{"occurrence_id": "occ-q2s", "source_scope": "supplement"}],
            )
        ],
    )

    cap = c3_capture.read_capture(
        [
            _bundle_line(init_1),
            _bundle_line(supp_1),
            _bundle_line(q1_init),
            _bundle_line(q1_supp),
            _bundle_line(q2_init),
            _bundle_line(q2_supp),
        ],
        {
            "entries": [
                _registry_entry("Q-PE1", "ans-pe1"),
                _registry_entry("Q-1", "ans-q1"),
                _registry_entry("Q-2", "ans-q2"),
            ]
        },
    )
    sm = c3_metrics.summarize_capture(cap, None)["supplement_metrics"]
    assert sm["parent_inaccessible_excluded_count"] == 1
    assert sm["scope_drift_excluded_count"] == 1
    assert "ver-pe1:C-DR" not in sm["supplement_supported_claim_ids"]
    assert "ver-pe1:C-DR" not in sm["supplement_only_supported_claim_ids"]
    assert "ver-pe1:C-CF" in sm["supplement_supported_claim_ids"]
    assert "ver-pe1:C-CF" not in sm["supplement_only_supported_claim_ids"]
    assert "ver-pe1:C-SP" in sm["paired_new_conflict_claim_ids"]
    assert "ver-pe1:C-UC" in sm["paired_new_conflict_claim_ids"]
    assert "ver-pe1:C-UC" not in sm["paired_newly_supported_claim_ids"]
    assert sorted(sm["paired_newly_supported_claim_ids"]) == ["ver-q1:C-1", "ver-q2:C-1"]
    by_supp = {item["verification_id"]: item["paired_supplement_delta"] for item in sm["by_supplement"]}
    assert by_supp["ver-q2s"]["rate"] is None
    assert by_supp["ver-q2s"]["status"] == "known_scope_only_incomplete_input"


def test_c3_load_adjudications_rejects_invalid_inputs(tmp_path: Path) -> None:
    """Verify strict Adjudications JSON loader rejects tampered metadata, bad enums, placeholders, and symlinks."""
    from scripts import audit_common
    from scripts import c3_metrics

    valid: dict[str, Any] = {
        "schema_version": 2,
        "batch_digest": "a" * 64,
        "round1_lock_digest": "b" * 64,
        "round2_lock_digest": "c" * 64,
        "is_virtual_record": True,
        "original_citations": [
            {
                "question_id": "Q1",
                "condition": "cond-A",
                "replicate_id": "rep-1",
                "verification_id": "ver-1",
                "claim_id": "C-1",
                "occurrence_id": "occ-1",
                "has_original_citation": True,
                "citation_ref": "[1]",
                "doc_id": "doc-1",
                "version": "v1",
                "version_source": "upstream",
                "context_status": "sufficient",
                "accessibility": "accessible",
                "citation_relation": "supports",
                "disagreed": True,
                "resolved_by": "seat-t",
                "seat_a": "seat-a",
                "seat_b": "seat-b",
                "seat_tie": "seat-t",
                "reason": "tie",
            },
            {
                "question_id": "Q1",
                "condition": "cond-A",
                "replicate_id": "rep-1",
                "verification_id": "ver-1",
                "claim_id": "C-2",
                "occurrence_id": "occ-2",
                "has_original_citation": False,
                "citation_ref": None,
                "doc_id": None,
                "version": None,
                "version_source": None,
                "context_status": "neutral_placeholder",
                "accessibility": "not_applicable",
                "citation_relation": "unjudgeable",
                "disagreed": False,
                "resolved_by": "dual_agreement",
                "seat_a": "seat-a",
                "seat_b": "seat-b",
                "seat_tie": "seat-t",
                "reason": "",
            },
        ],
        "fact_adjudications": [
            {
                "question_id": "Q1",
                "condition": "cond-A",
                "replicate_id": "rep-1",
                "verification_id": "ver-1",
                "claim_id": "C-1",
                "factual_correctness": "correct",
                "interpretation_valid": "valid",
                "context_status": "sufficient",
                "disagreed": False,
                "resolved_by": "dual_agreement",
                "seat_a": "seat-a",
                "seat_b": "seat-b",
                "seat_tie": "seat-t",
                "original_material_count": 1,
                "same_round_other_material_count": 0,
                "supplement_material_count": 0,
                "reason": "",
            }
        ],
        "denominators": {
            "round1_units": 2,
            "round1_citations_with_source": 1,
            "round1_neutral_placeholders": 1,
            "round1_disagreements": 1,
            "round1_insufficient_context": 0,
            "round2_claims": 1,
            "round2_disagreements": 0,
            "round2_unjudgeable_factual": 0,
            "round2_unjudgeable_interpretation": 0,
        },
    }

    ok_path = tmp_path / "valid_adj.json"
    ok_path.write_bytes(audit_common.canonical_json_bytes(valid))
    loaded = c3_metrics.load_adjudications_from_json(ok_path)
    assert loaded.is_virtual_record is True

    sym_path = tmp_path / "sym_adj.json"
    sym_path.symlink_to(ok_path)
    with pytest.raises(ValueError, match="symbolic link"):
        c3_metrics.load_adjudications_from_json(sym_path)

    import copy

    def _mutate(fn: Any, idx: int) -> None:
        bad = copy.deepcopy(valid)
        fn(bad)
        p = tmp_path / f"bad_{idx}.json"
        p.write_bytes(audit_common.canonical_json_bytes(bad))
        with pytest.raises(ValueError):
            c3_metrics.load_adjudications_from_json(p)

    _mutate(lambda d: d["original_citations"][0].__setitem__("context_status", "bogus"), 1)
    _mutate(lambda d: d["original_citations"][0].__setitem__("resolved_by", "tie_breaker"), 2)
    _mutate(lambda d: d["original_citations"][1].__setitem__("resolved_by", "seat-t"), 3)
    _mutate(lambda d: d["denominators"].__setitem__("claims", 1), 4)
    _mutate(lambda d: d["denominators"].__setitem__("round1_units", 99), 5)
    _mutate(lambda d: d["original_citations"][0].__setitem__("seat_b", "seat-a"), 6)
    _mutate(lambda d: d["original_citations"][1].__setitem__("accessibility", "accessible"), 7)
    _mutate(
        lambda d: d["original_citations"][0].update(
            {"accessibility": "inaccessible", "citation_relation": "supports"}
        ),
        8,
    )
    _mutate(lambda d: d["original_citations"][0].__setitem__("version_source", None), 9)
    _mutate(lambda d: d["original_citations"].append(copy.deepcopy(d["original_citations"][0])), 10)
    _mutate(lambda d: d["fact_adjudications"].append(copy.deepcopy(d["fact_adjudications"][0])), 11)
