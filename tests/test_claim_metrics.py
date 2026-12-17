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
