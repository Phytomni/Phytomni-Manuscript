"""Offline unit and integration tests for Milestone M3-E paired ablation & trace manifest."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts import audit_common, paired_ablation


ROOT = Path(__file__).resolve().parents[1]
EVAL_TRACE_PATH = ROOT / "Knowledge&ReviewAgent Evaluation" / "evaluation_trace.py"


def _load_evaluation_trace_module():
    spec = importlib.util.spec_from_file_location("evaluation_trace_under_test", EVAL_TRACE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_run(
    run_id: str,
    *,
    requested_config: str | None = None,
    comparison_mode: str = "matched_retrieval_autonomous",
    model_family: str = "Phyto-Reasoner",
    model_version: str = "phyto-reasoner-v1",
    base_model_version: str = "qwen2.5-72b",
    workflow_version: str = "wf-v1",
    retrieval_mode: str = "hybrid",
    internal_rerank_effective: str = "disabled",
    external_rerank_effective: str = "disabled",
    evidence_snapshot: str = "ev-snap-20260701",
    cohort_digest: str | None = None,
    cache_identity: str = "cache-v1",
    dedup_identity: str = "dedup-v1",
    prompt_digest: str = "prompt-v1",
    tool_permissions: str = "search,python",
    budget_cap: float | None = 100.0,
    actual_cost: float | None = 40.0,
    over_budget: bool = False,
    network_access: str = "disabled",
    retry_policy: str = "max3",
    effective_config: dict | None = None,
    scorer_version: str = "entity-v1",
    run_status: str = "completed",
    source_record_locator: str | None = None,
    model_stage: str = "",
) -> dict:
    return {
        "run_id": run_id,
        "requested_config": requested_config or run_id,
        "comparison_mode": comparison_mode,
        "model_family": model_family,
        "model_version": model_version,
        "base_model_version": base_model_version,
        "workflow_version": workflow_version,
        "retrieval_mode": retrieval_mode,
        "internal_rerank_effective": internal_rerank_effective,
        "external_rerank_effective": external_rerank_effective,
        "evidence_snapshot": evidence_snapshot,
        "cohort_digest": cohort_digest or ("a" * 64),
        "cache_identity": cache_identity,
        "dedup_identity": dedup_identity,
        "prompt_digest": prompt_digest,
        "tool_permissions": tool_permissions,
        "budget_cap": budget_cap,
        "actual_cost": actual_cost,
        "over_budget": over_budget,
        "network_access": network_access,
        "retry_policy": retry_policy,
        "effective_config": effective_config or {},
        "scorer_version": scorer_version,
        "run_status": run_status,
        "source_record_locator": source_record_locator or f"table:runs#row={run_id}",
        "model_stage": model_stage,
    }


def _make_items(
    run_id: str,
    rows: list[tuple[str, str, float | None, str]],
    *,
    scorer_version: str = "entity-v1",
) -> list[dict]:
    items = []
    for idx, (qid, species, score, status) in enumerate(rows, start=1):
        items.append(
            {
                "run_id": run_id,
                "question_id": qid,
                "species": species,
                "score": score,
                "status": status,
                "scorer_version": scorer_version,
                "source_record_locator": f"table:{run_id}#row={idx}",
            }
        )
    return items


def test_python_dash_s_import_cli_help_and_trace_isolation(tmp_path):
    res_help = subprocess.run(
        [sys.executable, "-S", str(ROOT / "scripts/paired_ablation.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res_help.returncode == 0, res_help.stderr
    assert "--output-dir" in res_help.stdout
    assert "--manifest" in res_help.stdout

    res_import = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import scripts.paired_ablation as m; assert m.SCHEMA_VERSION == 1",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res_import.returncode == 0, res_import.stderr

    # Verify evaluation_trace.py does not import from root scripts/
    tree = ast.parse(EVAL_TRACE_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("scripts")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("scripts")


def test_trace_evaluator_signature_legacy_parity_and_run_manifest(tmp_path):
    eval_trace = _load_evaluation_trace_module()
    evaluator = eval_trace.TraceEvaluator.__new__(eval_trace.TraceEvaluator)
    evaluator.input_hash = "b" * 64
    evaluator.df = pd.DataFrame({"ID": ["q1", "q2", "q3"], "answer": ["a", "b", "c"]})
    evaluator.ids = ["q1", "q2", "q3"]
    evaluator.id_column = "ID"
    evaluator.reference_column = "answer"
    evaluator.bert_model = "bert-base-uncased"
    evaluator.bert_score_num_layers = 9
    evaluator.bleurt_model_path = ""
    evaluator.empty_answer_policy = "zero"
    evaluator.resume = True
    evaluator.checkpoint_dir = tmp_path / "checkpoints"
    evaluator.checkpoint_dir.mkdir()
    evaluator.manifest_metadata = {
        "model_version": "phyto-reasoner-pt-v2",
        "base_model_version": "qwen2.5-72b",
        "evidence_snapshot": "snap-20260701",
    }

    legacy_sig = evaluator.signature("Phyto-Reasoner")
    assert set(legacy_sig.keys()) == {
        "metric_version",
        "answer_clean_version",
        "input_sha256",
        "model",
        "row_count",
        "reference_column",
        "bert_model",
        "bert_score_num_layers",
        "bleurt_model_path",
        "empty_answer_policy",
    }

    # Existing legacy checkpoint with only the 10 legacy signature keys must still load.
    ckpt_path = evaluator.checkpoint_path("Phyto-Reasoner")
    ckpt_payload = {
        "signature": legacy_sig,
        "completed": 1,
        "records": {"0": {"id": "q1", "keyword_coverage": 1.0}},
    }
    ckpt_path.write_text(json.dumps(ckpt_payload), encoding="utf-8")
    loaded = evaluator.load_checkpoint("Phyto-Reasoner")
    assert loaded == {0: {"id": "q1", "keyword_coverage": 1.0}}

    manifest = evaluator.run_manifest(
        "Phyto-Reasoner",
        prompt_digest="c" * 64,
        tool_permissions=["search"],
        budget_cap=50.0,
        network_access="disabled",
        retry_policy="exponential_backoff_3",
        internal_rerank_effective="enabled",
        external_rerank_effective="disabled",
    )
    # Legacy signature fields remain embedded and unaltered
    for key, val in legacy_sig.items():
        assert manifest[key] == val
    expected_cohort = hashlib.sha256(
        json.dumps(
            {"id_column": "ID", "ids": ["q1", "q2", "q3"], "row_count": 3},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    assert manifest["cohort_digest"] == expected_cohort
    assert manifest["model_version"] == "phyto-reasoner-pt-v2"
    assert manifest["base_model_version"] == "qwen2.5-72b"
    assert manifest["evidence_snapshot"] == "snap-20260701"
    assert manifest["prompt_digest"] == "c" * 64
    assert manifest["tool_permissions"] == ["search"]
    assert manifest["budget_cap"] == 50.0
    assert manifest["network_access"] == "disabled"
    assert manifest["retry_policy"] == "exponential_backoff_3"
    assert manifest["internal_rerank_effective"] == "enabled"
    assert manifest["external_rerank_effective"] == "disabled"

    default_manifest = evaluator.run_manifest("Phyto-Reasoner")
    assert default_manifest["internal_rerank_effective"] == "unknown"
    assert default_manifest["external_rerank_effective"] == "unknown"


def test_single_factor_pairs_exclude_unknown_rerank():
    items_base = [
        ("q1", "Oryza sativa", 0.0, "measured_zero"),
        ("q2", "Arabidopsis thaliana", 1.0, "measured"),
        ("q3", "Zea mays", 0.0, "measured_zero"),
    ]
    items_hybrid = [
        ("q1", "Oryza sativa", 1.0, "measured"),
        ("q2", "Arabidopsis thaliana", 1.0, "measured"),
        ("q3", "Zea mays", 1.0, "measured"),
    ]
    items_unknown = [
        ("q1", "Oryza sativa", 1.0, "measured"),
        ("q2", "Arabidopsis thaliana", 0.0, "measured_zero"),
        ("q3", "Zea mays", 1.0, "measured"),
    ]

    manifest = {
        "schema_version": 1,
        "runs": [
            _make_run("run_sem", retrieval_mode="semantic"),
            _make_run("run_hyb", retrieval_mode="hybrid"),
            _make_run(
                "run_hyb_int_rerank",
                retrieval_mode="hybrid",
                internal_rerank_effective="enabled",
            ),
            _make_run(
                "run_unknown_int",
                retrieval_mode="hybrid",
                internal_rerank_effective="unknown",
            ),
            _make_run(
                "run_unknown_ext",
                retrieval_mode="hybrid",
                external_rerank_effective=None,
            ),
        ],
        "items": [
            *_make_items("run_sem", items_base),
            *_make_items("run_hyb", items_hybrid),
            *_make_items("run_hyb_int_rerank", items_hybrid),
            *_make_items("run_unknown_int", items_unknown),
            *_make_items("run_unknown_ext", items_unknown),
        ],
    }

    result = paired_ablation.run_paired_ablation(manifest, bootstrap_reps=200)
    summary = result.matched_retrieval_autonomous_summary

    pair_ids = set(summary["comparison_id"])
    assert "run_sem__vs__run_hyb" in pair_ids
    assert "run_hyb__vs__run_hyb_int_rerank" in pair_ids
    # Multi-factor (semantic -> hybrid + internal_rerank_effective) must be excluded
    assert "run_sem__vs__run_hyb_int_rerank" not in pair_ids
    # Unknown effective rerank runs must never appear in any pair
    assert all("run_unknown_int" not in cid and "run_unknown_ext" not in cid for cid in pair_ids)

    exclusions = result.exclusions
    run_exclusions = dict(
        zip(
            exclusions.loc[exclusions["exclusion_level"] == "run", "run_id"],
            exclusions.loc[exclusions["exclusion_level"] == "run", "exclusion_reason"],
        )
    )
    assert run_exclusions["run_unknown_int"] == "unknown_internal_rerank_effective"
    assert run_exclusions["run_unknown_ext"] == "unknown_external_rerank_effective"

    pair_exclusions = exclusions.loc[exclusions["exclusion_level"] == "pair"]
    mf = pair_exclusions.loc[
        (pair_exclusions["run_id"] == "run_sem")
        & (pair_exclusions["partner_run_id"] == "run_hyb_int_rerank")
    ]
    assert len(mf) == 1
    assert mf.iloc[0]["exclusion_reason"] == "multi_factor_change"
    assert "retrieval_mode" in mf.iloc[0]["changed_factors"]
    assert "internal_rerank_effective" in mf.iloc[0]["changed_factors"]


def test_same_display_name_differing_effective_config_never_merged():
    shared_label = "Phyto-Reasoner (hybrid)"
    items = [
        ("q1", "Oryza sativa", 1.0, "measured"),
        ("q2", "Glycine max", 0.0, "measured_zero"),
    ]
    manifest = {
        "schema_version": 1,
        "runs": [
            _make_run(
                "r_cfg_a",
                requested_config=shared_label,
                effective_config={"top_k": 5},
                cache_identity="cache-1",
                dedup_identity="dedup-1",
                workflow_version="wf-1",
                model_version="m-1",
                evidence_snapshot="ev-1",
            ),
            _make_run(
                "r_cfg_b",
                requested_config=shared_label,
                effective_config={"top_k": 20},
                cache_identity="cache-2",
                dedup_identity="dedup-2",
                workflow_version="wf-2",
                model_version="m-1",
                evidence_snapshot="ev-2",
            ),
        ],
        "items": [
            *_make_items("r_cfg_a", items),
            *_make_items("r_cfg_b", items),
        ],
    }

    result = paired_ablation.run_paired_ablation(manifest, bootstrap_reps=100)
    reg = result.run_registry
    assert len(reg) == 2
    assert set(reg["run_id"]) == {"r_cfg_a", "r_cfg_b"}
    assert reg.loc[0, "effective_identity_digest"] != reg.loc[1, "effective_identity_digest"]
    assert result.matched_retrieval_autonomous_summary.empty
    assert (result.exclusions["exclusion_reason"] == "mismatched_evidence_snapshot").any()


def test_excludes_mismatched_cohort_failed_over_budget_and_unpaired_items():
    manifest = {
        "schema_version": 1,
        "runs": [
            _make_run(
                "base_model",
                model_version="qwen-72b-base",
                base_model_version="qwen-72b-base",
                model_stage="base",
            ),
            _make_run(
                "post_model",
                model_version="phyto-72b-sft",
                base_model_version="qwen-72b-base",
                model_stage="post_trained",
            ),
            _make_run(
                "failed_run_id",
                model_version="phyto-72b-rl",
                base_model_version="qwen-72b-base",
                run_status="failed",
            ),
            _make_run(
                "over_budget_run_id",
                model_version="phyto-72b-rl2",
                base_model_version="qwen-72b-base",
                budget_cap=10.0,
                actual_cost=15.0,
            ),
            _make_run(
                "wrong_cohort_run_id",
                model_version="phyto-72b-sft2",
                base_model_version="qwen-72b-base",
                cohort_digest="f" * 64,
            ),
        ],
        "items": [
            *_make_items(
                "base_model",
                [
                    ("q1", "Oryza sativa", 0.0, "measured_zero"),
                    ("q2", "Oryza sativa", 1.0, "measured"),
                    ("q3", "Zea mays", 1.0, "measured"),  # partner truncated
                    ("q4", "Mix", 1.0, "measured"),       # only in base_model
                ],
            ),
            *_make_items(
                "post_model",
                [
                    ("q1", "Oryza sativa", 1.0, "measured"),
                    ("q2", "Oryza sativa", 1.0, "measured"),
                    ("q3", "Zea mays", 0.0, "truncated"),  # non-scorable
                    ("q5", "Glycine max", 1.0, "measured"),  # only in post_model
                ],
            ),
            *_make_items("failed_run_id", [("q1", "Oryza sativa", 1.0, "measured")]),
            *_make_items("over_budget_run_id", [("q1", "Oryza sativa", 1.0, "measured")]),
            *_make_items("wrong_cohort_run_id", [("q1", "Oryza sativa", 1.0, "measured")]),
        ],
    }

    result = paired_ablation.run_paired_ablation(manifest, bootstrap_reps=200)
    summary = result.matched_retrieval_autonomous_summary
    assert set(summary["comparison_id"]) == {"base_model__vs__post_model"}

    overall = summary.loc[summary["species_group"] == "Overall"].iloc[0]
    assert overall["denominator"] == 2
    assert overall["numerator_a"] == 1.0
    assert overall["numerator_b"] == 2.0
    assert overall["ties"] == 1
    assert overall["target_factor"] == "model_version"

    exclusions = result.exclusions
    assert set(exclusions["exclusion_reason"]) >= {
        "failed_run",
        "over_budget",
        "mismatched_cohort",
        "non_scorable_item:truncated",
        "unpaired_partner_excluded",
        "unpaired_item",
    }


def test_fixed_evidence_and_matched_retrieval_modes_stay_strictly_separate():
    shared_items = [
        ("q1", "Oryza sativa", 0.0, "measured_zero"),
        ("q2", "Triticum Aestivum", 1.0, "measured"),
    ]
    manifest = {
        "schema_version": 1,
        "runs": [
            _make_run(
                "fe_kw",
                comparison_mode="fixed_evidence",
                retrieval_mode="keyword",
            ),
            _make_run(
                "fe_hyb",
                comparison_mode="fixed_evidence",
                retrieval_mode="hybrid",
            ),
            _make_run(
                "mr_kw",
                comparison_mode="matched_retrieval_autonomous",
                retrieval_mode="keyword",
            ),
            _make_run(
                "mr_hyb",
                comparison_mode="matched_retrieval_autonomous",
                retrieval_mode="hybrid",
            ),
        ],
        "items": [
            *_make_items("fe_kw", shared_items),
            *_make_items(
                "fe_hyb",
                [
                    ("q1", "Oryza sativa", 1.0, "measured"),
                    ("q2", "Triticum Aestivum", 1.0, "measured"),
                ],
            ),
            *_make_items("mr_kw", shared_items),
            *_make_items("mr_hyb", shared_items),
        ],
    }

    result = paired_ablation.run_paired_ablation(manifest, bootstrap_reps=100)
    assert set(result.fixed_evidence_summary["comparison_id"]) == {"fe_kw__vs__fe_hyb"}
    assert set(result.matched_retrieval_autonomous_summary["comparison_id"]) == {"mr_kw__vs__mr_hyb"}
    assert (result.fixed_evidence_summary["comparison_mode"] == "fixed_evidence").all()
    assert (
        result.matched_retrieval_autonomous_summary["comparison_mode"]
        == "matched_retrieval_autonomous"
    ).all()

    # Explicit cross-mode comparison must be rejected
    manifest_cross = dict(manifest)
    manifest_cross["comparisons"] = [
        {"comparison_id": "cross_bad", "arm_a_run_id": "fe_kw", "arm_b_run_id": "mr_hyb"}
    ]
    cross_res = paired_ablation.run_paired_ablation(manifest_cross, bootstrap_reps=100)
    assert cross_res.fixed_evidence_summary.empty
    assert cross_res.matched_retrieval_autonomous_summary.empty
    assert (cross_res.exclusions["exclusion_reason"] == "cross_mode_comparison").any()


def test_species_groups_overall_sum_unrounded_delta_and_best_baseline():
    # Cover all 6 species groups with non-terminating fraction 1/3 to assert unrounded delta
    kw_items = [
        ("q_os1", "Oryza sativa", 0.0, "measured_zero"),
        ("q_os2", "Oryza sativa", 1.0, "measured"),
        ("q_os3", "Oryza sativa", 0.0, "measured_zero"),
        ("q_at1", "Arabidopsis thaliana", 0.0, "measured_zero"),
        ("q_zm1", "Zea mays", 1.0, "measured"),
        ("q_gm1", "Glycine max", 0.0, "measured_zero"),
        ("q_ta1", "Triticum Aestivum", 0.0, "measured_zero"),
        ("q_mix1", "Solanum lycopersicum", 0.0, "measured_zero"),
    ]
    sem_items = [
        ("q_os1", "Oryza sativa", 1.0, "measured"),
        ("q_os2", "Oryza sativa", 1.0, "measured"),
        ("q_os3", "Oryza sativa", 0.0, "measured_zero"),
        ("q_at1", "Arabidopsis thaliana", 1.0, "measured"),
        ("q_zm1", "Zea mays", 1.0, "measured"),
        ("q_gm1", "Glycine max", 0.0, "measured_zero"),
        ("q_ta1", "Triticum Aestivum", 0.0, "measured_zero"),
        ("q_mix1", "Solanum lycopersicum", 0.0, "measured_zero"),
    ]
    hyb_items = [
        ("q_os1", "Oryza sativa", 1.0, "measured"),
        ("q_os2", "Oryza sativa", 1.0, "measured"),
        ("q_os3", "Oryza sativa", 0.0, "measured_zero"),
        ("q_at1", "Arabidopsis thaliana", 1.0, "measured"),
        ("q_zm1", "Zea mays", 1.0, "measured"),
        ("q_gm1", "Glycine max", 1.0, "measured"),
        ("q_ta1", "Triticum Aestivum", 1.0, "measured"),
        ("q_mix1", "Solanum lycopersicum", 1.0, "measured"),
    ]

    manifest = {
        "schema_version": 1,
        "runs": [
            _make_run("kw", retrieval_mode="keyword", scorer_version="entity-v2"),
            _make_run("sem", retrieval_mode="semantic", scorer_version="entity-v2"),
            _make_run("hyb", retrieval_mode="hybrid", scorer_version="entity-v2"),
        ],
        "items": [
            *_make_items("kw", kw_items, scorer_version="entity-v2"),
            *_make_items("sem", sem_items, scorer_version="entity-v2"),
            *_make_items("hyb", hyb_items, scorer_version="entity-v2"),
        ],
    }

    result = paired_ablation.run_paired_ablation(manifest, bootstrap_reps=500)
    summary = result.matched_retrieval_autonomous_summary
    kw_vs_hyb = summary.loc[summary["comparison_id"] == "kw__vs__hyb"].copy()

    assert list(kw_vs_hyb["species_group"]) == [*paired_ablation.SPECIES_GROUPS, "Overall"]
    groups_only = kw_vs_hyb.loc[kw_vs_hyb["species_group"] != "Overall"]
    overall = kw_vs_hyb.loc[kw_vs_hyb["species_group"] == "Overall"].iloc[0]

    assert overall["numerator_a"] == pytest.approx(groups_only["numerator_a"].sum(), abs=1e-12)
    assert overall["numerator_b"] == pytest.approx(groups_only["numerator_b"].sum(), abs=1e-12)
    assert int(overall["denominator"]) == int(groups_only["denominator"].sum())
    assert int(overall["ties"]) == int(groups_only["ties"].sum())
    assert int(overall["a_wins"]) == int(groups_only["a_wins"].sum())
    assert int(overall["b_wins"]) == int(groups_only["b_wins"].sum())

    os_row = kw_vs_hyb.loc[kw_vs_hyb["species_group"] == "Oryza sativa"].iloc[0]
    assert os_row["denominator"] == 3
    assert os_row["delta"] == pytest.approx(1.0 / 3.0, rel=0, abs=1e-15)
    assert os_row["delta"] != 0.33

    # Against hybrid (7/8 = 0.875), semantic (4/8 = 0.5) beats keyword (2/8 = 0.25) as best baseline
    assert overall["best_baseline"] == "sem"
    assert overall["best_baseline_score"] == pytest.approx(0.5, abs=1e-15)
    assert overall["delta_vs_best_baseline"] == pytest.approx(7.0 / 8.0 - 0.5, abs=1e-15)
    assert overall["scorer_versions"] == "entity-v2"
    assert "table:hyb#row=" in overall["source_record_locators"]


def test_deterministic_paired_bootstrap_ci_and_order_invariance():
    items_a = [
        ("q1", "Oryza sativa", 0.0, "measured_zero"),
        ("q2", "Oryza sativa", 1.0, "measured"),
        ("q3", "Oryza sativa", 0.0, "measured_zero"),
        ("q4", "Oryza sativa", 0.0, "measured_zero"),
        ("q5", "Oryza sativa", 1.0, "measured"),
    ]
    items_b = [
        ("q1", "Oryza sativa", 1.0, "measured"),
        ("q2", "Oryza sativa", 1.0, "measured"),
        ("q3", "Oryza sativa", 1.0, "measured"),
        ("q4", "Oryza sativa", 0.0, "measured_zero"),
        ("q5", "Oryza sativa", 1.0, "measured"),
    ]
    m1 = {
        "schema_version": 1,
        "runs": [_make_run("a", retrieval_mode="keyword"), _make_run("b", retrieval_mode="hybrid")],
        "items": [*_make_items("a", items_a), *_make_items("b", items_b)],
    }
    m2 = {
        "schema_version": 1,
        "runs": [_make_run("a", retrieval_mode="keyword"), _make_run("b", retrieval_mode="hybrid")],
        "items": [*reversed(_make_items("b", items_b)), *reversed(_make_items("a", items_a))],
    }

    r1 = paired_ablation.run_paired_ablation(m1, bootstrap_seed=20260714, bootstrap_reps=500)
    r2 = paired_ablation.run_paired_ablation(m2, bootstrap_seed=20260714, bootstrap_reps=500)

    row1 = r1.matched_retrieval_autonomous_summary.loc[
        r1.matched_retrieval_autonomous_summary["species_group"] == "Overall"
    ].iloc[0]
    row2 = r2.matched_retrieval_autonomous_summary.loc[
        r2.matched_retrieval_autonomous_summary["species_group"] == "Overall"
    ].iloc[0]

    assert row1["ci_low"] == row2["ci_low"]
    assert row1["ci_high"] == row2["ci_high"]
    assert row1["delta"] == row2["delta"]
    assert row1["ci_low"] <= row1["delta"] <= row1["ci_high"]

    # Zero-variance difference case
    ci_lo, ci_hi = paired_ablation.paired_bootstrap_ci([0.25, 0.25, 0.25], seed=42, reps=100)
    assert ci_lo == 0.25 and ci_hi == 0.25


def test_cli_export_isolation_and_provenance_sidecar(tmp_path):
    manifest_path = tmp_path / "ablation_manifest.json"
    manifest_payload = {
        "schema_version": 1,
        "runs": [
            _make_run("fe_a", comparison_mode="fixed_evidence", retrieval_mode="keyword"),
            _make_run("fe_b", comparison_mode="fixed_evidence", retrieval_mode="semantic"),
        ],
        "items": [
            *_make_items("fe_a", [("q1", "Oryza sativa", 0.0, "measured_zero")]),
            *_make_items("fe_b", [("q1", "Oryza sativa", 1.0, "measured")]),
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

    # Reject non-empty output directory
    nonempty = tmp_path / "nonempty_out"
    nonempty.mkdir()
    (nonempty / "stale.tsv").write_text("stale\n", encoding="utf-8")
    with pytest.raises(ValueError):
        paired_ablation.main(["--manifest", str(manifest_path), "--output-dir", str(nonempty)])

    out_dir = tmp_path / "fresh_paired_out"
    rc = paired_ablation.main(
        [
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(out_dir),
            "--bootstrap-reps",
            "200",
        ]
    )
    assert rc == 0

    expected_files = {
        "fixed_evidence_summary.tsv",
        "matched_retrieval_autonomous_summary.tsv",
        "paired_items.tsv",
        "run_registry.tsv",
        "exclusions.tsv",
        "paired_ablation_provenance.json",
    }
    assert {p.name for p in out_dir.iterdir()} == expected_files

    prov = json.loads((out_dir / "paired_ablation_provenance.json").read_text(encoding="utf-8"))
    assert prov["schema_version"] == 1
    assert prov["rule_version"] == paired_ablation.RULE_VERSION
    assert prov["mode"] == "paired_ablation"
    assert prov["source_sha256"]["ablation_manifest"] == audit_common.sha256_file(manifest_path)
    assert prov["denominators"]["fixed_evidence_pairs"] == 1
    assert prov["denominators"]["matched_retrieval_autonomous_pairs"] == 0
    for filename, digest in prov["outputs"].items():
        assert audit_common.sha256_file(out_dir / filename) == digest


def test_schema_validators_reject_invalid_inputs():
    with pytest.raises(ValueError):
        paired_ablation.validate_ablation_manifest(
            {
                "schema_version": 1,
                "runs": [_make_run("dup"), _make_run("dup")],
                "items": [],
            }
        )

    with pytest.raises(ValueError):
        paired_ablation.validate_ablation_manifest(
            {
                "schema_version": 1,
                "runs": [_make_run("r1")],
                "items": _make_items("missing_run", [("q1", "Oryza sativa", 1.0, "measured")]),
            }
        )

    with pytest.raises(ValueError):
        paired_ablation.validate_ablation_manifest(
            {
                "schema_version": 1,
                "runs": [_make_run("r1")],
                "items": [
                    *_make_items("r1", [("q1", "Oryza sativa", 1.0, "measured")]),
                    *_make_items("r1", [("q1", "Oryza sativa", 0.0, "measured_zero")]),
                ],
            }
        )

    forbidden_local = "/" + "home" + "/user/private.xlsx"
    with pytest.raises(ValueError):
        paired_ablation.validate_run_config(
            _make_run("r_path", source_record_locator=forbidden_local)
        )

    with pytest.raises(ValueError):
        paired_ablation.validate_item_record(
            {"run_id": "r1", "question_id": "q1", "species": "Oryza sativa", "score": math.nan}
        )

    with pytest.raises(ValueError):
        paired_ablation.validate_run_config(
            _make_run(
                "r_conflict",
                retrieval_mode="semantic",
                effective_config={"retrieval_mode": "hybrid"},
            )
        )
