#!/usr/bin/env python3
"""Disentangled reporting for verified claim accuracy, expert preference, and similarity."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import math
from pathlib import Path
import sys
from typing import Any

if __package__ in {None, ""}:
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts.audit_common import (
    NON_SCORABLE_STATUSES,
    STATUS_UNADJUDICATED,
    STATUS_UNVERIFIED,
    STATUS_VERIFIED,
    ensure_isolated_output_dir,
    write_provenance,
    write_tsv,
)


SCHEMA_VERSION = 1
RULE_VERSION = "claim-metrics-v1"
DEFAULT_FDR_ALPHA = 0.05
EMPTY_DENOMINATOR_NOTE = "empty_denominator_0_of_0"

CLAIM_ACCURACY_COLUMNS: tuple[str, ...] = (
    "scope",
    "species",
    "study_status",
    "opponent",
    "sampling_unit",
    "total_claims",
    "adjudicated_n",
    "unadjudicated_n",
    "unadjudicated_rate",
    "factually_correct_n",
    "factual_accuracy",
    "ci95_lower_unadjusted",
    "ci95_upper_unadjusted",
    "ci_lower_fdr_adjusted",
    "ci_upper_fdr_adjusted",
    "p_value_unadjusted",
    "p_value_bh_fdr",
    "fdr_alpha_used",
    "fdr_rejected",
    "source_traceable_n",
    "source_traceable_rate",
    "source_supported_n",
    "source_supported_rate",
    "explanation_valid_n",
    "explanation_valid_rate",
    "denominator_note",
)

EXPERT_PREFERENCE_COLUMNS: tuple[str, ...] = (
    "scope",
    "pl_scope",
    "species",
    "study_status",
    "focal_model",
    "opponent",
    "sampling_unit",
    "n_judgments",
    "n_experts",
    "n_genes",
    "win_probability",
    "ci95_lower_unadjusted",
    "ci95_upper_unadjusted",
    "ci_lower_fdr_adjusted",
    "ci_upper_fdr_adjusted",
    "crosses_50pct",
    "pooled_win_probability",
    "pooled_ci95_lower",
    "pooled_ci95_upper",
    "pooled_crosses_50pct",
    "subgroup_crosses_50pct",
    "p_value_unadjusted",
    "p_value_bh_fdr",
    "fdr_alpha_used",
    "fdr_rejected",
    "denominator_note",
)

SIMILARITY_CONSISTENCY_COLUMNS: tuple[str, ...] = (
    "scope",
    "species",
    "study_status",
    "opponent",
    "sampling_unit",
    "similarity_n",
    "bertscore_precision_mean",
    "bertscore_precision_ci95_lower",
    "bertscore_precision_ci95_upper",
    "bertscore_f1_mean",
    "bertscore_f1_ci95_lower",
    "bertscore_f1_ci95_upper",
    "rouge_l_f1_mean",
    "bleu_4_mean",
    "consistency_n",
    "cross_run_consistency_mean",
    "denominator_note",
)

STRATIFIED_COMPARISON_COLUMNS: tuple[str, ...] = (
    "scope",
    "species",
    "study_status",
    "focal_model",
    "opponent",
    "claim_sampling_unit",
    "claim_total_n",
    "claim_adjudicated_n",
    "unadjudicated_n",
    "unadjudicated_rate",
    "factually_correct_n",
    "factual_accuracy",
    "factual_accuracy_ci95_lower_unadjusted",
    "factual_accuracy_ci95_upper_unadjusted",
    "factual_accuracy_ci_lower_fdr_adjusted",
    "factual_accuracy_ci_upper_fdr_adjusted",
    "accuracy_p_value_unadjusted",
    "accuracy_p_value_bh_fdr",
    "accuracy_fdr_rejected",
    "preference_sampling_unit",
    "preference_n_judgments",
    "preference_n_experts",
    "preference_n_genes",
    "pl_win_probability",
    "pl_ci95_lower_unadjusted",
    "pl_ci95_upper_unadjusted",
    "pl_ci_lower_fdr_adjusted",
    "pl_ci_upper_fdr_adjusted",
    "pl_p_value_unadjusted",
    "pl_p_value_bh_fdr",
    "pooled_crosses_50pct",
    "subgroup_crosses_50pct",
    "similarity_sampling_unit",
    "similarity_n",
    "bertscore_precision_mean",
    "bertscore_f1_mean",
    "consistency_n",
    "cross_run_consistency_mean",
    "fdr_alpha_used",
    "denominator_note",
)


def _is_finite(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num)


def _coerce_bool_or_none(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip().lower()
    if text in {"", "na", "nan", "none", "null", "unadjudicated", "unverified"}:
        return None
    if text in {"true", "1", "1.0", "yes"}:
        return True
    if text in {"false", "0", "0.0", "no"}:
        return False
    return None


def benjamini_hochberg(
    p_values: Sequence[float | None],
    *,
    alpha: float = DEFAULT_FDR_ALPHA,
) -> tuple[list[float], list[bool], float]:
    """Compute Benjamini-Hochberg adjusted p-values, rejections, and FCR alpha."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")

    adjusted = [float("nan")] * len(p_values)
    rejected = [False] * len(p_values)
    valid_pairs = [(idx, float(p)) for idx, p in enumerate(p_values) if _is_finite(p)]
    m = len(valid_pairs)
    if m == 0:
        return adjusted, rejected, alpha

    sorted_pairs = sorted(valid_pairs, key=lambda item: item[1])
    raw_q = [0.0] * m
    for rank_idx, (_, p_val) in enumerate(sorted_pairs, start=1):
        clamped = min(max(p_val, 0.0), 1.0)
        raw_q[rank_idx - 1] = min(1.0, clamped * m / rank_idx)

    # Enforce monotonicity from largest rank down to smallest rank.
    for pos in range(m - 2, -1, -1):
        raw_q[pos] = min(raw_q[pos], raw_q[pos + 1])

    for (orig_idx, _), q_val in zip(sorted_pairs, raw_q, strict=True):
        adjusted[orig_idx] = q_val
        rejected[orig_idx] = bool(q_val <= alpha)

    num_rejected = sum(1 for flag in rejected if flag)
    # Benjamini & Yekutieli (2005) FCR-adjusted level for simultaneous/selected CIs.
    fcr_alpha = alpha * max(num_rejected, 1) / m
    return adjusted, rejected, fcr_alpha


def wilson_interval(k: int, n: int, *, alpha: float = 0.05) -> tuple[float, float]:
    """Return Wilson score confidence interval for binomial proportion k/n."""
    if n <= 0:
        return float("nan"), float("nan")
    from scipy.stats import norm

    z = float(norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def binomial_two_sided_p(k: int, n: int, *, p0: float = 0.5) -> float:
    """Return exact two-sided binomial p-value against null proportion p0."""
    if n <= 0:
        return float("nan")
    from scipy.stats import binomtest

    return float(binomtest(k, n, p=p0, alternative="two-sided").pvalue)


def mean_t_interval(values: Sequence[float], *, alpha: float = 0.05) -> tuple[float, float, float, int]:
    """Return (mean, ci_lower, ci_upper, n) over finite observations."""
    import numpy as np
    from scipy.stats import t as student_t

    clean = [float(v) for v in values if _is_finite(v)]
    n = len(clean)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    arr = np.asarray(clean, dtype=float)
    mean = float(np.mean(arr))
    if n == 1:
        return mean, float("nan"), float("nan"), 1
    se = float(np.std(arr, ddof=1) / math.sqrt(n))
    if se == 0.0:
        return mean, mean, mean, n
    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return mean, mean - t_crit * se, mean + t_crit * se, n


def _normalize_column_aliases(df: Any, aliases: dict[str, str]) -> Any:
    rename_map: dict[str, str] = {}
    lower_lookup = {col.lower(): col for col in df.columns}
    for alias, canonical in aliases.items():
        if canonical in df.columns:
            continue
        if alias.lower() in lower_lookup:
            src = lower_lookup[alias.lower()]
            if src not in rename_map:
                rename_map[src] = canonical
    return df.rename(columns=rename_map) if rename_map else df.copy()


def normalize_verified_claims_table(claims_df: Any) -> Any:
    """Normalize verified claim metrics into canonical columns."""
    import pandas as pd

    working = _normalize_column_aliases(
        claims_df,
        {
            "QuestionID": "question_id",
            "ID": "question_id",
            "Species": "species",
            "StudyStatus": "study_status",
            "Opponent": "opponent",
            "Model": "model",
            "VerificationStatus": "verification_status",
            "FactuallyCorrect": "factually_correct",
            "SourceTraceable": "source_traceable",
            "SourceSupported": "source_supported",
            "ExplanationValid": "explanation_valid",
            "CrossRunConsistency": "cross_run_consistency",
            "ClaimID": "claim_id",
        },
    )
    if "opponent" not in working.columns and "model" in working.columns:
        working["opponent"] = working["model"]
    if "model" not in working.columns and "opponent" in working.columns:
        working["model"] = working["opponent"]

    required = {"question_id", "species", "study_status", "opponent"}
    missing = sorted(required.difference(working.columns))
    if missing:
        raise ValueError(f"Verified claims table is missing required columns: {missing}")

    for col in ("question_id", "species", "study_status", "opponent"):
        working[col] = working[col].fillna("").astype(str).str.strip()

    if "verification_status" not in working.columns:
        working["verification_status"] = STATUS_VERIFIED
    else:
        working["verification_status"] = (
            working["verification_status"]
            .fillna(STATUS_UNADJUDICATED)
            .astype(str)
            .str.strip()
            .replace("", STATUS_UNADJUDICATED)
        )

    for dim in ("source_traceable", "source_supported", "factually_correct", "explanation_valid"):
        if dim in working.columns:
            working[dim] = working[dim].map(_coerce_bool_or_none)
        else:
            working[dim] = None

    if "cross_run_consistency" in working.columns:
        working["cross_run_consistency"] = pd.to_numeric(
            working["cross_run_consistency"], errors="coerce"
        )
    else:
        working["cross_run_consistency"] = float("nan")
    return working


def normalize_similarity_table(similarity_df: Any) -> Any:
    """Normalize long similarity tables or evaluation_review wide tables."""
    import pandas as pd

    wide_precision_cols = [col for col in similarity_df.columns if str(col).endswith("__BERTScore precision")]
    wide_f1_cols = [col for col in similarity_df.columns if str(col).endswith("__BERTScore F1")]
    if wide_precision_cols or wide_f1_cols:
        id_col = "question_id" if "question_id" in similarity_df.columns else (
            "ID" if "ID" in similarity_df.columns else None
        )
        if id_col is None:
            raise ValueError("Wide per_question_metrics table must contain 'ID' or 'question_id'.")
        models: list[str] = []
        for col in (*wide_f1_cols, *wide_precision_cols):
            model = str(col).split("__", 1)[0]
            if model not in models:
                models.append(model)
        records: list[dict[str, Any]] = []
        for row in similarity_df.to_dict(orient="records"):
            qid = str(row[id_col]).strip()
            for model in models:
                rec: dict[str, Any] = {
                    "question_id": qid,
                    "opponent": model,
                    "bertscore_precision": row.get(f"{model}__BERTScore precision", float("nan")),
                    "bertscore_f1": row.get(f"{model}__BERTScore F1", float("nan")),
                    "bertscore_recall": row.get(f"{model}__BERTScore recall", float("nan")),
                    "rouge_l_f1": row.get(f"{model}__ROUGE-L F1", float("nan")),
                    "bleu_4": row.get(f"{model}__BLEU-4", float("nan")),
                }
                if "species" in row or "Species" in row:
                    rec["species"] = str(row.get("species", row.get("Species", ""))).strip()
                if "study_status" in row or "StudyStatus" in row:
                    rec["study_status"] = str(row.get("study_status", row.get("StudyStatus", ""))).strip()
                records.append(rec)
        working = pd.DataFrame.from_records(records)
    else:
        working = _normalize_column_aliases(
            similarity_df,
            {
                "QuestionID": "question_id",
                "ID": "question_id",
                "Gene": "question_id",
                "Species": "species",
                "StudyStatus": "study_status",
                "Opponent": "opponent",
                "Model": "opponent",
                "BERTScorePrecision": "bertscore_precision",
                "BERTScore precision": "bertscore_precision",
                "BERTScoreF1": "bertscore_f1",
                "BERTScore F1": "bertscore_f1",
                "BERTScoreRecall": "bertscore_recall",
                "BERTScore recall": "bertscore_recall",
                "ROUGE-L F1": "rouge_l_f1",
                "BLEU-4": "bleu_4",
            },
        )

    required = {"question_id", "opponent"}
    missing = sorted(required.difference(working.columns))
    if missing:
        raise ValueError(f"Similarity table is missing required columns: {missing}")

    working["question_id"] = working["question_id"].fillna("").astype(str).str.strip()
    working["opponent"] = working["opponent"].fillna("").astype(str).str.strip()
    for optional_key in ("species", "study_status"):
        if optional_key in working.columns:
            working[optional_key] = working[optional_key].fillna("").astype(str).str.strip()
    for num_col in ("bertscore_precision", "bertscore_f1", "bertscore_recall", "rouge_l_f1", "bleu_4"):
        if num_col in working.columns:
            working[num_col] = pd.to_numeric(working[num_col], errors="coerce")
        else:
            working[num_col] = float("nan")
    return working


def normalize_preference_table(
    preference_df: Any,
    *,
    focal_model: str | None = None,
) -> Any:
    """Normalize pl_pairwise / pl_pairwise_ci or question-level preference tables."""
    import pandas as pd

    working = _normalize_column_aliases(
        preference_df,
        {
            "Scope": "pl_scope",
            "Species": "species",
            "StudyStatus": "study_status",
            "RowModel": "focal_model",
            "FocalModel": "focal_model",
            "ColumnModel": "opponent",
            "Opponent": "opponent",
            "QuestionID": "question_id",
            "ID": "question_id",
            "Probability": "win_probability",
            "WinProbability": "win_probability",
            "CI95Lower": "ci95_lower",
            "CI95Upper": "ci95_upper",
            "NJudgments": "n_judgments",
            "N": "n_judgments",
            "NExperts": "n_experts",
            "NGenes": "n_genes",
        },
    )
    if "focal_model" not in working.columns:
        working["focal_model"] = focal_model or "Focal"
    if focal_model is not None:
        working = working.loc[working["focal_model"].astype(str).str.strip() == focal_model].copy()
    elif "Phytomni" in set(working["focal_model"].astype(str).str.strip()):
        working = working.loc[working["focal_model"].astype(str).str.strip() == "Phytomni"].copy()

    if "opponent" not in working.columns:
        raise ValueError("Preference table must include 'opponent' or 'ColumnModel'.")

    # Exclude self-comparisons where win_probability is NaN or focal_model == opponent.
    working["focal_model"] = working["focal_model"].fillna("").astype(str).str.strip()
    working["opponent"] = working["opponent"].fillna("").astype(str).str.strip()
    working = working.loc[working["focal_model"] != working["opponent"]].copy()

    if "species" not in working.columns:
        working["species"] = "all"
    else:
        working["species"] = working["species"].fillna("all").astype(str).str.strip().replace("", "all")
    if "study_status" not in working.columns:
        working["study_status"] = "all"
    else:
        working["study_status"] = (
            working["study_status"].fillna("all").astype(str).str.strip().replace("", "all")
        )
    if "pl_scope" not in working.columns:
        working["pl_scope"] = [
            "overall" if (sp == "all" and st == "all") else f"{st}.{sp}".strip(".")
            for sp, st in zip(working["species"], working["study_status"], strict=True)
        ]

    for col in ("win_probability", "ci95_lower", "ci95_upper"):
        if col in working.columns:
            working[col] = pd.to_numeric(working[col], errors="coerce")
        else:
            working[col] = float("nan")
    for count_col in ("n_judgments", "n_experts", "n_genes"):
        if count_col in working.columns:
            working[count_col] = pd.to_numeric(working[count_col], errors="coerce")
        else:
            working[count_col] = float("nan")
    if "question_id" in working.columns:
        working["question_id"] = working["question_id"].fillna("").astype(str).str.strip()
    return working.reset_index(drop=True)


def join_claim_preference_similarity(
    claims_df: Any,
    similarity_df: Any,
    preference_df: Any,
    *,
    focal_model: str | None = None,
) -> tuple[Any, Any]:
    """Join claim, similarity, and preference tables without conflating metrics.

    Joins question-level claims and similarity on (species, study_status, opponent, question_id)
    when similarity provides species and study_status, or on (opponent, question_id) when
    similarity is keyed per question/model (e.g. evaluation_review per_question_metrics).
    Preference is joined on (species, study_status, opponent, question_id) if question-level,
    otherwise on (species, study_status, opponent).
    """
    claims = normalize_verified_claims_table(claims_df)
    similarity = normalize_similarity_table(similarity_df)
    preference = normalize_preference_table(preference_df, focal_model=focal_model)

    sim_has_strata = (
        "species" in similarity.columns
        and "study_status" in similarity.columns
        and similarity["species"].ne("").all()
        and similarity["study_status"].ne("").all()
    )
    sim_keys = (
        ["species", "study_status", "opponent", "question_id"]
        if sim_has_strata
        else ["opponent", "question_id"]
    )
    sim_payload_cols = [
        "bertscore_precision",
        "bertscore_f1",
        "bertscore_recall",
        "rouge_l_f1",
        "bleu_4",
    ]
    sim_dedup = similarity[sim_keys + sim_payload_cols].drop_duplicates(subset=sim_keys)
    joined = claims.merge(sim_dedup, on=sim_keys, how="left", validate="many_to_one")

    if "question_id" in preference.columns and preference["question_id"].ne("").any():
        pref_keys = ["species", "study_status", "opponent", "question_id"]
    else:
        pref_keys = ["species", "study_status", "opponent"]

    pref_cols = [
        "focal_model",
        "pl_scope",
        "win_probability",
        "ci95_lower",
        "ci95_upper",
        "n_judgments",
        "n_experts",
        "n_genes",
    ]
    pref_dedup = preference[pref_keys + pref_cols].drop_duplicates(subset=pref_keys)
    joined = joined.merge(pref_dedup, on=pref_keys, how="left", validate="many_to_one")
    return joined, preference


def _enumerate_claim_strata(df: Any) -> list[tuple[str, str, str, str]]:
    """Return ordered (scope, species, study_status, opponent) strata keys."""
    opponents = sorted(df["opponent"].dropna().astype(str).unique().tolist())
    strata: list[tuple[str, str, str, str]] = []
    seen: set[tuple[str, str, str, str]] = set()

    for opp in opponents:
        sub = df.loc[df["opponent"] == opp]
        species_list = sorted(sub["species"].dropna().astype(str).unique().tolist())
        status_list = sorted(sub["study_status"].dropna().astype(str).unique().tolist())

        pooled_key = ("pooled", "all", "all", opp)
        if pooled_key not in seen:
            seen.add(pooled_key)
            strata.append(pooled_key)

        for st in status_list:
            if st and len(species_list) > 1:
                key = ("subgroup", "all", st, opp)
                if key not in seen:
                    seen.add(key)
                    strata.append(key)

        for sp in species_list:
            if sp and len(status_list) > 1:
                key = ("subgroup", sp, "all", opp)
                if key not in seen:
                    seen.add(key)
                    strata.append(key)

        for sp in species_list:
            for st in status_list:
                if not sub.loc[(sub["species"] == sp) & (sub["study_status"] == st)].empty:
                    key = ("subgroup", sp, st, opp)
                    if key not in seen:
                        seen.add(key)
                        strata.append(key)

    return strata


def _slice_stratum(df: Any, *, species: str, study_status: str, opponent: str) -> Any:
    mask = df["opponent"] == opponent
    if species != "all":
        mask = mask & (df["species"] == species)
    if study_status != "all":
        mask = mask & (df["study_status"] == study_status)
    return df.loc[mask]


def _summarize_claim_slice(
    sliced: Any,
    *,
    scope: str,
    species: str,
    study_status: str,
    opponent: str,
) -> dict[str, Any]:
    total_claims = int(len(sliced))
    statuses = sliced["verification_status"].tolist()
    fc_values = sliced["factually_correct"].tolist()
    adjudicated_mask = [
        (st not in NON_SCORABLE_STATUSES) and (fc is True or fc is False)
        for st, fc in zip(statuses, fc_values, strict=True)
    ]
    adjudicated_n = sum(1 for flag in adjudicated_mask if flag)
    unadjudicated_n = total_claims - adjudicated_n
    unadjudicated_rate = unadjudicated_n / total_claims if total_claims > 0 else float("nan")
    factually_correct_n = sum(
        1
        for flag, fc in zip(adjudicated_mask, fc_values, strict=True)
        if flag and fc is True
    )

    if adjudicated_n > 0:
        factual_accuracy = factually_correct_n / adjudicated_n
        ci_low, ci_high = wilson_interval(factually_correct_n, adjudicated_n, alpha=0.05)
        p_val = binomial_two_sided_p(factually_correct_n, adjudicated_n, p0=0.5)
        denom_note = "ok"
    else:
        factual_accuracy = float("nan")
        ci_low, ci_high = float("nan"), float("nan")
        p_val = float("nan")
        denom_note = EMPTY_DENOMINATOR_NOTE

    def _dim_rate(col_name: str) -> tuple[int, float]:
        vals = sliced[col_name].tolist()
        valid = [
            v
            for st, v in zip(statuses, vals, strict=True)
            if (st not in NON_SCORABLE_STATUSES) and (v is True or v is False)
        ]
        denom = len(valid)
        if denom == 0:
            return 0, float("nan")
        return denom, sum(1 for v in valid if v is True) / denom

    trace_n, trace_rate = _dim_rate("source_traceable")
    supp_n, supp_rate = _dim_rate("source_supported")
    expl_n, expl_rate = _dim_rate("explanation_valid")

    return {
        "scope": scope,
        "species": species,
        "study_status": study_status,
        "opponent": opponent,
        "sampling_unit": "claim",
        "total_claims": total_claims,
        "adjudicated_n": adjudicated_n,
        "unadjudicated_n": unadjudicated_n,
        "unadjudicated_rate": unadjudicated_rate,
        "factually_correct_n": factually_correct_n,
        "factual_accuracy": factual_accuracy,
        "ci95_lower_unadjusted": ci_low,
        "ci95_upper_unadjusted": ci_high,
        "ci_lower_fdr_adjusted": float("nan"),
        "ci_upper_fdr_adjusted": float("nan"),
        "p_value_unadjusted": p_val,
        "p_value_bh_fdr": float("nan"),
        "fdr_alpha_used": float("nan"),
        "fdr_rejected": False,
        "source_traceable_n": trace_n,
        "source_traceable_rate": trace_rate,
        "source_supported_n": supp_n,
        "source_supported_rate": supp_rate,
        "explanation_valid_n": expl_n,
        "explanation_valid_rate": expl_rate,
        "denominator_note": denom_note,
    }


def build_claim_accuracy_summary(
    claims_df: Any,
    *,
    fdr_alpha: float = DEFAULT_FDR_ALPHA,
) -> Any:
    """Summarize factual accuracy over adjudicable claims and unadjudicated rates."""
    import pandas as pd

    claims = normalize_verified_claims_table(claims_df)
    strata = _enumerate_claim_strata(claims)
    rows = [
        _summarize_claim_slice(
            _slice_stratum(claims, species=sp, study_status=st, opponent=opp),
            scope=scope,
            species=sp,
            study_status=st,
            opponent=opp,
        )
        for scope, sp, st, opp in strata
    ]
    if rows:
        p_adj, rejected, fcr_alpha = benjamini_hochberg(
            [row["p_value_unadjusted"] for row in rows], alpha=fdr_alpha
        )
        for row, q_val, rej in zip(rows, p_adj, rejected, strict=True):
            row["p_value_bh_fdr"] = q_val
            row["fdr_rejected"] = rej
            row["fdr_alpha_used"] = fcr_alpha
            if row["adjudicated_n"] > 0:
                fcr_low, fcr_high = wilson_interval(
                    row["factually_correct_n"], row["adjudicated_n"], alpha=fcr_alpha
                )
                row["ci_lower_fdr_adjusted"] = fcr_low
                row["ci_upper_fdr_adjusted"] = fcr_high
    return pd.DataFrame.from_records(rows, columns=CLAIM_ACCURACY_COLUMNS)


def build_expert_preference_summary(
    preference_df: Any,
    *,
    focal_model: str | None = None,
    fdr_alpha: float = DEFAULT_FDR_ALPHA,
) -> Any:
    """Summarize expert preference (PL win probabilities) and subgroup 50% CI crossings."""
    import pandas as pd
    from scipy.stats import norm

    pref = normalize_preference_table(preference_df, focal_model=focal_model)
    pooled_lookup: dict[tuple[str, str], tuple[float, float, float, bool]] = {}
    for row in pref.itertuples(index=False):
        if row.species == "all" and row.study_status == "all":
            p = float(row.win_probability) if _is_finite(row.win_probability) else float("nan")
            low = float(row.ci95_lower) if _is_finite(row.ci95_lower) else float("nan")
            high = float(row.ci95_upper) if _is_finite(row.ci95_upper) else float("nan")
            crosses = bool(_is_finite(low) and _is_finite(high) and (low <= 0.5 <= high))
            pooled_lookup[(row.focal_model, row.opponent)] = (p, low, high, crosses)

    rows: list[dict[str, Any]] = []
    for row in pref.itertuples(index=False):
        is_pooled = row.species == "all" and row.study_status == "all"
        scope = "pooled" if is_pooled else "subgroup"
        p = float(row.win_probability) if _is_finite(row.win_probability) else float("nan")
        low = float(row.ci95_lower) if _is_finite(row.ci95_lower) else float("nan")
        high = float(row.ci95_upper) if _is_finite(row.ci95_upper) else float("nan")
        has_ci = _is_finite(low) and _is_finite(high)
        crosses = bool(has_ci and (low <= 0.5 <= high))
        pooled_p, pooled_low, pooled_high, pooled_crosses = pooled_lookup.get(
            (row.focal_model, row.opponent),
            (float("nan"), float("nan"), float("nan"), False),
        )

        if has_ci and _is_finite(p):
            se = (high - low) / (2.0 * 1.96)
            if se > 0.0:
                z = (p - 0.5) / se
                p_val = float(2.0 * norm.sf(abs(z)))
            elif p == 0.5:
                p_val = 1.0
            else:
                p_val = float("nan")
            note = "ok"
        else:
            p_val = float("nan")
            note = "point_only_no_ci" if _is_finite(p) else EMPTY_DENOMINATOR_NOTE

        rows.append(
            {
                "scope": scope,
                "pl_scope": row.pl_scope,
                "species": row.species,
                "study_status": row.study_status,
                "focal_model": row.focal_model,
                "opponent": row.opponent,
                "sampling_unit": "expert_gene_judgment",
                "n_judgments": int(row.n_judgments) if _is_finite(row.n_judgments) else 0,
                "n_experts": int(row.n_experts) if _is_finite(row.n_experts) else 0,
                "n_genes": int(row.n_genes) if _is_finite(row.n_genes) else 0,
                "win_probability": p,
                "ci95_lower_unadjusted": low,
                "ci95_upper_unadjusted": high,
                "ci_lower_fdr_adjusted": float("nan"),
                "ci_upper_fdr_adjusted": float("nan"),
                "crosses_50pct": crosses,
                "pooled_win_probability": pooled_p,
                "pooled_ci95_lower": pooled_low,
                "pooled_ci95_upper": pooled_high,
                "pooled_crosses_50pct": pooled_crosses,
                "subgroup_crosses_50pct": bool((not is_pooled) and crosses),
                "p_value_unadjusted": p_val,
                "p_value_bh_fdr": float("nan"),
                "fdr_alpha_used": float("nan"),
                "fdr_rejected": False,
                "denominator_note": note,
            }
        )

    if rows:
        p_adj, rejected, fcr_alpha = benjamini_hochberg(
            [row["p_value_unadjusted"] for row in rows], alpha=fdr_alpha
        )
        z_fcr = float(norm.ppf(1.0 - fcr_alpha / 2.0))
        scale = z_fcr / 1.96
        for row, q_val, rej in zip(rows, p_adj, rejected, strict=True):
            row["p_value_bh_fdr"] = q_val
            row["fdr_rejected"] = rej
            row["fdr_alpha_used"] = fcr_alpha
            p = row["win_probability"]
            low = row["ci95_lower_unadjusted"]
            high = row["ci95_upper_unadjusted"]
            if _is_finite(p) and _is_finite(low) and _is_finite(high):
                row["ci_lower_fdr_adjusted"] = max(0.0, p - (p - low) * scale)
                row["ci_upper_fdr_adjusted"] = min(1.0, p + (high - p) * scale)

    return pd.DataFrame.from_records(rows, columns=EXPERT_PREFERENCE_COLUMNS)


def build_similarity_consistency_summary(joined_df: Any) -> Any:
    """Summarize text similarity and cross-run consistency separately from accuracy."""
    import pandas as pd

    strata = _enumerate_claim_strata(joined_df)
    rows: list[dict[str, Any]] = []
    for scope, sp, st, opp in strata:
        sliced = _slice_stratum(joined_df, species=sp, study_status=st, opponent=opp)
        # Deduplicate per question_id when computing question-level similarity means.
        per_question = sliced.drop_duplicates(subset=["species", "study_status", "opponent", "question_id"])
        bp_mean, bp_low, bp_high, bp_n = mean_t_interval(per_question["bertscore_precision"].tolist())
        bf1_mean, bf1_low, bf1_high, bf1_n = mean_t_interval(per_question["bertscore_f1"].tolist())
        rl_mean, _, _, _ = mean_t_interval(per_question["rouge_l_f1"].tolist())
        b4_mean, _, _, _ = mean_t_interval(per_question["bleu_4"].tolist())
        cons_mean, _, _, cons_n = mean_t_interval(sliced["cross_run_consistency"].tolist())
        sim_n = max(bp_n, bf1_n)
        note = "ok" if sim_n > 0 else EMPTY_DENOMINATOR_NOTE
        rows.append(
            {
                "scope": scope,
                "species": sp,
                "study_status": st,
                "opponent": opp,
                "sampling_unit": "question",
                "similarity_n": sim_n,
                "bertscore_precision_mean": bp_mean,
                "bertscore_precision_ci95_lower": bp_low,
                "bertscore_precision_ci95_upper": bp_high,
                "bertscore_f1_mean": bf1_mean,
                "bertscore_f1_ci95_lower": bf1_low,
                "bertscore_f1_ci95_upper": bf1_high,
                "rouge_l_f1_mean": rl_mean,
                "bleu_4_mean": b4_mean,
                "consistency_n": cons_n,
                "cross_run_consistency_mean": cons_mean,
                "denominator_note": note,
            }
        )
    return pd.DataFrame.from_records(rows, columns=SIMILARITY_CONSISTENCY_COLUMNS)


def build_stratified_comparison(
    joined_df: Any,
    preference_summary_df: Any,
    *,
    focal_model: str | None = None,
    fdr_alpha: float = DEFAULT_FDR_ALPHA,
) -> Any:
    """Produce disentangled side-by-side stratified comparison without conflating metrics."""
    import pandas as pd

    claim_strata = _enumerate_claim_strata(joined_df)
    pref_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    pooled_crosses_by_opp: dict[str, bool] = {}
    for row in preference_summary_df.to_dict(orient="records"):
        key = (str(row["species"]), str(row["study_status"]), str(row["opponent"]))
        pref_lookup[key] = row
        if str(row["scope"]) == "pooled":
            pooled_crosses_by_opp[str(row["opponent"])] = bool(row["pooled_crosses_50pct"])

    all_keys: list[tuple[str, str, str, str]] = list(claim_strata)
    seen = set(claim_strata)
    for key, pref_row in pref_lookup.items():
        scope = str(pref_row["scope"])
        full_key = (scope, key[0], key[1], key[2])
        if full_key not in seen:
            seen.add(full_key)
            all_keys.append(full_key)

    default_focal = focal_model or (
        str(preference_summary_df["focal_model"].iloc[0])
        if not preference_summary_df.empty
        else "Focal"
    )

    rows: list[dict[str, Any]] = []
    for scope, sp, st, opp in all_keys:
        sliced = _slice_stratum(joined_df, species=sp, study_status=st, opponent=opp)
        acc = _summarize_claim_slice(
            sliced, scope=scope, species=sp, study_status=st, opponent=opp
        )
        per_question = sliced.drop_duplicates(subset=["species", "study_status", "opponent", "question_id"])
        bp_mean, _, _, bp_n = mean_t_interval(per_question["bertscore_precision"].tolist())
        bf1_mean, _, _, bf1_n = mean_t_interval(per_question["bertscore_f1"].tolist())
        cons_mean, _, _, cons_n = mean_t_interval(sliced["cross_run_consistency"].tolist())
        pref_row = pref_lookup.get((sp, st, opp))

        rows.append(
            {
                "scope": scope,
                "species": sp,
                "study_status": st,
                "focal_model": pref_row["focal_model"] if pref_row else default_focal,
                "opponent": opp,
                "claim_sampling_unit": "claim",
                "claim_total_n": acc["total_claims"],
                "claim_adjudicated_n": acc["adjudicated_n"],
                "unadjudicated_n": acc["unadjudicated_n"],
                "unadjudicated_rate": acc["unadjudicated_rate"],
                "factually_correct_n": acc["factually_correct_n"],
                "factual_accuracy": acc["factual_accuracy"],
                "factual_accuracy_ci95_lower_unadjusted": acc["ci95_lower_unadjusted"],
                "factual_accuracy_ci95_upper_unadjusted": acc["ci95_upper_unadjusted"],
                "factual_accuracy_ci_lower_fdr_adjusted": float("nan"),
                "factual_accuracy_ci_upper_fdr_adjusted": float("nan"),
                "accuracy_p_value_unadjusted": acc["p_value_unadjusted"],
                "accuracy_p_value_bh_fdr": float("nan"),
                "accuracy_fdr_rejected": False,
                "preference_sampling_unit": "expert_gene_judgment",
                "preference_n_judgments": pref_row["n_judgments"] if pref_row else 0,
                "preference_n_experts": pref_row["n_experts"] if pref_row else 0,
                "preference_n_genes": pref_row["n_genes"] if pref_row else 0,
                "pl_win_probability": pref_row["win_probability"] if pref_row else float("nan"),
                "pl_ci95_lower_unadjusted": pref_row["ci95_lower_unadjusted"] if pref_row else float("nan"),
                "pl_ci95_upper_unadjusted": pref_row["ci95_upper_unadjusted"] if pref_row else float("nan"),
                "pl_ci_lower_fdr_adjusted": pref_row["ci_lower_fdr_adjusted"] if pref_row else float("nan"),
                "pl_ci_upper_fdr_adjusted": pref_row["ci_upper_fdr_adjusted"] if pref_row else float("nan"),
                "pl_p_value_unadjusted": pref_row["p_value_unadjusted"] if pref_row else float("nan"),
                "pl_p_value_bh_fdr": pref_row["p_value_bh_fdr"] if pref_row else float("nan"),
                "pooled_crosses_50pct": (
                    pref_row["pooled_crosses_50pct"]
                    if pref_row
                    else pooled_crosses_by_opp.get(opp, False)
                ),
                "subgroup_crosses_50pct": pref_row["subgroup_crosses_50pct"] if pref_row else False,
                "similarity_sampling_unit": "question",
                "similarity_n": max(bp_n, bf1_n),
                "bertscore_precision_mean": bp_mean,
                "bertscore_f1_mean": bf1_mean,
                "consistency_n": cons_n,
                "cross_run_consistency_mean": cons_mean,
                "fdr_alpha_used": float("nan"),
                "denominator_note": acc["denominator_note"],
            }
        )

    if rows:
        p_adj, rejected, fcr_alpha = benjamini_hochberg(
            [row["accuracy_p_value_unadjusted"] for row in rows], alpha=fdr_alpha
        )
        for row, q_val, rej in zip(rows, p_adj, rejected, strict=True):
            row["accuracy_p_value_bh_fdr"] = q_val
            row["accuracy_fdr_rejected"] = rej
            row["fdr_alpha_used"] = fcr_alpha
            if row["claim_adjudicated_n"] > 0:
                fcr_low, fcr_high = wilson_interval(
                    row["factually_correct_n"], row["claim_adjudicated_n"], alpha=fcr_alpha
                )
                row["factual_accuracy_ci_lower_fdr_adjusted"] = fcr_low
                row["factual_accuracy_ci_upper_fdr_adjusted"] = fcr_high

    return pd.DataFrame.from_records(rows, columns=STRATIFIED_COMPARISON_COLUMNS)


def generate_claim_metrics_report(
    claims_df: Any,
    preference_df: Any,
    similarity_df: Any,
    *,
    output_dir: Path,
    focal_model: str | None = None,
    fdr_alpha: float = DEFAULT_FDR_ALPHA,
    input_paths: Sequence[Path] = (),
    source_digests: dict[str, Path | str] | None = None,
) -> dict[str, Any]:
    """Generate the four disentangled reporting tables and provenance sidecar."""
    from scripts.audit_common import canonical_json_bytes, sha256_bytes

    isolated_dir = ensure_isolated_output_dir(
        output_dir,
        topic="claim-metrics",
        input_paths=input_paths,
    )

    joined_df, _ = join_claim_preference_similarity(
        claims_df, similarity_df, preference_df, focal_model=focal_model
    )
    accuracy_df = build_claim_accuracy_summary(joined_df, fdr_alpha=fdr_alpha)
    preference_summary_df = build_expert_preference_summary(
        preference_df, focal_model=focal_model, fdr_alpha=fdr_alpha
    )
    similarity_summary_df = build_similarity_consistency_summary(joined_df)
    stratified_df = build_stratified_comparison(
        joined_df, preference_summary_df, focal_model=focal_model, fdr_alpha=fdr_alpha
    )

    acc_path = isolated_dir / "claim_accuracy_summary.tsv"
    pref_path = isolated_dir / "expert_preference_summary.tsv"
    sim_path = isolated_dir / "similarity_consistency_summary.tsv"
    strat_path = isolated_dir / "stratified_comparison.tsv"

    outputs_sha = {
        "claim_accuracy_summary.tsv": write_tsv(accuracy_df, acc_path),
        "expert_preference_summary.tsv": write_tsv(preference_summary_df, pref_path),
        "similarity_consistency_summary.tsv": write_tsv(similarity_summary_df, sim_path),
        "stratified_comparison.tsv": write_tsv(stratified_df, strat_path),
    }

    if source_digests is None:
        source_sha: dict[str, Path | str] = {
            "claims_table": sha256_bytes(canonical_json_bytes({"rows": len(claims_df)})),
            "preference_table": sha256_bytes(canonical_json_bytes({"rows": len(preference_df)})),
            "similarity_table": sha256_bytes(canonical_json_bytes({"rows": len(similarity_df)})),
        }
    else:
        source_sha = dict(source_digests)

    empty_denom_strata = (
        int(accuracy_df["denominator_note"].eq(EMPTY_DENOMINATOR_NOTE).sum())
        if not accuracy_df.empty
        else 0
    )
    unadjudicated_total = (
        int(joined_df["verification_status"].isin(NON_SCORABLE_STATUSES).sum())
        if not joined_df.empty
        else 0
    )
    any_subgroup_crosses = (
        bool(preference_summary_df["subgroup_crosses_50pct"].any())
        if not preference_summary_df.empty
        else False
    )

    prov_path = isolated_dir / "claim_metrics_provenance.json"
    write_provenance(
        prov_path,
        schema_version=SCHEMA_VERSION,
        rule_version=RULE_VERSION,
        mode="disentangled_report",
        source_sha256=source_sha,
        outputs=outputs_sha,
        denominators={
            "total_joined_claims": int(len(joined_df)),
            "accuracy_strata": int(len(accuracy_df)),
            "preference_rows": int(len(preference_summary_df)),
            "similarity_strata": int(len(similarity_summary_df)),
            "stratified_rows": int(len(stratified_df)),
        },
        exclusions={
            "non_scorable_claims": unadjudicated_total,
            "empty_denominator_strata": empty_denom_strata,
        },
        extra={
            "fdr_alpha": fdr_alpha,
            "any_subgroup_crosses_50pct": any_subgroup_crosses,
        },
    )

    return {
        "output_dir": isolated_dir,
        "claim_accuracy_summary": acc_path,
        "expert_preference_summary": pref_path,
        "similarity_consistency_summary": sim_path,
        "stratified_comparison": strat_path,
        "provenance": prov_path,
        "tables": {
            "claim_accuracy_summary": accuracy_df,
            "expert_preference_summary": preference_summary_df,
            "similarity_consistency_summary": similarity_summary_df,
            "stratified_comparison": stratified_df,
        },
    }


def _read_tabular(path: Path) -> Any:
    import pandas as pd

    suffix = path.suffix.lower()
    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".xlsx":
        return pd.read_excel(path, engine="openpyxl")
    raise ValueError(f"Unsupported tabular file extension: {path.suffix}")


def generate_c3_metrics_report(
    *,
    capture_input: Path,
    registry_json: Path,
    output_dir: Path,
    adjudications_json: Path | None = None,
) -> dict[str, Any]:
    """Run independent C3 v2 metric recomputation into an isolated directory."""
    import csv
    import io
    from collections.abc import Mapping
    from scripts import c3_capture
    from scripts import c3_contract
    from scripts import c3_metrics
    from scripts.audit_common import (
        _atomic_write_bytes,
        canonical_json_bytes,
        sha256_bytes,
    )

    input_paths = [capture_input, registry_json]
    if adjudications_json is not None:
        input_paths.append(adjudications_json)
    isolated_dir = ensure_isolated_output_dir(
        output_dir,
        topic="claim-metrics",
        input_paths=input_paths,
    )

    registry_bytes = c3_metrics.read_regular_file_bytes(registry_json)
    registry = c3_contract.parse_strict_json(
        registry_bytes, field_path="registry"
    )
    if not isinstance(registry, Mapping):
        raise ValueError("C3 v2 registry JSON must be an object.")
    capture_bytes = c3_metrics.read_regular_file_bytes(capture_input)
    if capture_input.suffix.lower() == ".json":
        capture = c3_capture.read_capture([capture_bytes], registry)
    else:
        capture = c3_capture.read_capture(io.BytesIO(capture_bytes), registry)

    human = (
        None
        if adjudications_json is None
        else c3_metrics.load_adjudications_from_json(adjudications_json)
    )
    summary = c3_metrics.summarize_capture(capture, human=human)

    summary_bytes = canonical_json_bytes(summary) + b"\n"
    summary_path = isolated_dir / "c3_metrics_summary.json"
    _atomic_write_bytes(summary_path, summary_bytes)

    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=c3_metrics.RECORDS_TSV_COLUMNS,
        delimiter="\t",
        lineterminator="\n",
    )
    writer.writeheader()
    for row in c3_metrics.build_record_summary_rows(summary):
        writer.writerow(row)
    records_bytes = buf.getvalue().encode("utf-8")
    records_path = isolated_dir / "c3_metrics_records.tsv"
    _atomic_write_bytes(records_path, records_bytes)

    source_sha: dict[str, Path | str] = {
        "capture_input": capture_input,
        "registry_json": registry_json,
    }
    if adjudications_json is not None:
        source_sha["adjudications_json"] = adjudications_json

    scope = summary["scope"]
    gaps = summary["gaps"]
    prov_path = isolated_dir / "c3_metrics_provenance.json"
    write_provenance(
        prov_path,
        schema_version=c3_metrics.SCHEMA_VERSION,
        rule_version=c3_metrics.RULE_VERSION,
        mode="c3_v2_metrics",
        source_sha256=source_sha,
        outputs={
            "c3_metrics_summary.json": sha256_bytes(summary_bytes),
            "c3_metrics_records.tsv": sha256_bytes(records_bytes),
        },
        denominators={
            "primary_records": scope["primary_record_count"],
            "in_scope_claims": scope["in_scope_claim_count"],
            "original_citation_units": summary["machine_metrics"]["counts"][
                "original_citation_units_total"
            ],
            "paired_comparable_supplement_claims": summary[
                "supplement_metrics"
            ]["paired_comparable_claim_count"],
        },
        exclusions={
            "unverified_records": gaps["unverified_record_count"],
            "conflicts": gaps["conflict_count"],
            "unknown_records": gaps["unknown_record_count"],
            "unmatched_slots": gaps["unmatched_slot_count"],
            "rejected_supplements": gaps["rejected_supplement_count"],
            "e1_no_checkable_material_claims": gaps[
                "e1_no_checkable_material_claim_count"
            ],
        },
        extra={
            "input_complete": scope["input_complete"],
            "reporting_mode": scope["reporting_mode"],
            "human_adjudication_status": summary["human_adjudication"]["status"],
        },
    )
    return {
        "output_dir": isolated_dir,
        "summary_json": summary_path,
        "records_tsv": records_path,
        "provenance": prov_path,
        "summary": summary,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Join verified claim metrics with expert preference and similarity tables "
            "and emit separate, BH-FDR-adjusted summary tables, or independently "
            "recompute C3 v2 claim-evidence denominators and human adjudication columns."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        default="legacy_v1",
        choices=("legacy_v1", "c3_v2"),
        help="Reporting mode: legacy_v1 tabular pipeline or independent c3_v2 metrics.",
    )
    parser.add_argument("--claims", default=None, type=Path, help="Verified claims TSV/CSV.")
    parser.add_argument("--preference", default=None, type=Path, help="Expert preference (pl_pairwise / pl_pairwise_ci) TSV/CSV.")
    parser.add_argument("--similarity", default=None, type=Path, help="Similarity / per_question_metrics TSV/CSV/XLSX.")
    parser.add_argument("--capture-input", default=None, type=Path, help="C3 v2 JSONL export or raw authorized JSON bundle file.")
    parser.add_argument("--registry-json", default=None, type=Path, help="Locked C3 v2 capture registry JSON file.")
    parser.add_argument("--adjudications-json", default=None, type=Path, help="Optional unblinded C3 v2 Adjudications JSON file.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Isolated output directory under local_exports/claim-metrics/ or outside repo.")
    parser.add_argument("--focal-model", default=None, help="Focal RowModel name for PL pairwise preference rows.")
    parser.add_argument("--fdr-alpha", default=None, type=float, help="Benjamini-Hochberg FDR control level for legacy_v1 mode (default: 0.05).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "c3_v2":
        if (
            args.claims is not None
            or args.preference is not None
            or args.similarity is not None
            or args.focal_model is not None
            or args.fdr_alpha is not None
        ):
            parser.error(
                "legacy v1 flags (--claims, --preference, --similarity, "
                "--focal-model, --fdr-alpha) cannot be combined with --mode c3_v2"
            )
        if args.capture_input is None or args.registry_json is None:
            parser.error(
                "--mode c3_v2 requires both --capture-input and --registry-json"
            )
        generate_c3_metrics_report(
            capture_input=args.capture_input,
            registry_json=args.registry_json,
            output_dir=args.output_dir,
            adjudications_json=args.adjudications_json,
        )
        return 0

    if (
        args.capture_input is not None
        or args.registry_json is not None
        or args.adjudications_json is not None
    ):
        parser.error("C3 v2 flags require --mode c3_v2")
    if (
        args.claims is None
        or args.preference is None
        or args.similarity is None
    ):
        parser.error(
            "--claims, --preference, and --similarity are required in legacy_v1 mode"
        )
    fdr_alpha = DEFAULT_FDR_ALPHA if args.fdr_alpha is None else args.fdr_alpha
    claims_df = _read_tabular(args.claims)
    preference_df = _read_tabular(args.preference)
    similarity_df = _read_tabular(args.similarity)
    generate_claim_metrics_report(
        claims_df,
        preference_df,
        similarity_df,
        output_dir=args.output_dir,
        focal_model=args.focal_model,
        fdr_alpha=fdr_alpha,
        input_paths=(args.claims, args.preference, args.similarity),
        source_digests={
            "claims": args.claims,
            "preference": args.preference,
            "similarity": args.similarity,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
