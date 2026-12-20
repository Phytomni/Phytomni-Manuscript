"""Offline unit and integration tests for C5 unified paired ablation entry.

Preserves all 10 legacy obligation groups from M3-E under the new C5 contract
(Plan Task 27, lines 1084-1085). Mapping of legacy test functions to new C5
contract evidence:

 1. test_python_dash_s_import_cli_help_and_trace_isolation
    Old: python3 -S --help & import SCHEMA_VERSION == 1; evaluation_trace.py
         does not import root scripts/.
    New: Same + verifies CLI exposes ONLY the 5 new C5 flags (--manifest,
         --deliveries, --evidence, --judgments, --output-dir) and rejects
         removed legacy flags (--runs, --items, --comparisons).
 2. test_trace_evaluator_signature_legacy_parity_and_run_manifest
    Old: TraceEvaluator.signature() 10 legacy keys, legacy checkpoint load,
         run_manifest() metadata + default "unknown" rerank flags.
    New: Preserved verbatim against Knowledge&ReviewAgent Evaluation.
 3. test_single_factor_pairs_exclude_unknown_rerank
    Old: Single-factor retrieval & internal rerank pairs pass; multi-factor
         excluded; unknown internal/external rerank excluded; _RERANK_ORDER
         has only disabled/enabled.
    New: Enforced via c5_eligibility.compare_facts + c5_report.build_report +
         paired_ablation._RERANK_ORDER == {"disabled": 0, "enabled": 1}
         (never containing "unknown").
 4. test_same_display_name_differing_effective_config_never_merged
    Old: Identical requested_config label with differing effective config,
         cache/dedup, workflow, and evidence snapshot never merged.
    New: Enforced via frozen C5 arms sharing requested_config with distinct
         effective facts & snapshots remaining separate and excluded on
         cross-comparison.
 5. test_excludes_mismatched_cohort_failed_over_budget_and_unpaired_items
    Old: Failed, over-budget, mismatched cohort, non-scorable/unadjudicated,
         and unpaired partner items excluded with exact denominators.
    New: Enforced via c5_inventory.reconcile + c5_eligibility.compare_facts +
         c5_scoring.attach_verdict + c5_report.build_report exclusions_rows.
 6. test_fixed_evidence_and_matched_retrieval_modes_stay_strictly_separate
    Old: fixed_evidence and matched_retrieval_autonomous reported separately;
         cross-mode comparison rejected.
    New: Enforced via report.by_section separation + strict_pairs mode tags +
         cross-mode rejection in c5_plan.freeze_plan and c5_eligibility.
 7. test_species_groups_overall_sum_unrounded_delta_and_best_baseline
    Old: 6 SPECIES_GROUPS + Overall, exact sum identity, unrounded 1/3 delta,
         and best_baseline selection.
    New: Enforced via c5_report.build_report species stratification, unrounded
         1/3 delta, and common-support-only best_baseline selection.
 8. test_deterministic_paired_bootstrap_ci_and_order_invariance
    Old: Deterministic paired_bootstrap_ci invariant to item ordering +
         zero-variance exact interval.
    New: Enforced via pure-stdlib paired_ablation.paired_bootstrap_ci and
         order-invariant c5_report.build_report bootstrap CIs.
 9. test_cli_export_isolation_and_provenance_sidecar
    Old: Rejects non-empty output dir; exports isolated files + provenance
         SHA-256 verification.
    New: Enforced via 5-flag CLI atomic 6-file publication into fresh/empty
         output dir + analysis-lock.json raw-byte SHA-256 verification with
         externalized lock digest.
10. test_schema_validators_reject_invalid_inputs
    Old: Rejects duplicate IDs, unknown refs, local home paths, NaN, and
         conflicting fields.
    New: Enforced via strict C5 closed-schema validators + explicit rejection
         of legacy ablation_manifest shapes and legacy ambiguous field names.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd
import pytest

from scripts import (
    audit_common,
    c5_eligibility,
    c5_inventory,
    c5_plan,
    c5_report,
    c5_revisions,
    c5_scoring,
    paired_ablation,
)

ROOT = Path(__file__).resolve().parents[1]
EVAL_TRACE_PATH = (
    ROOT / "Knowledge&ReviewAgent Evaluation" / "evaluation_trace.py"
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
SHA_D = "d" * 64
SHA_E = "e" * 64
SHA_F = "f" * 64
COMMIT_BOT = "1" * 40
COMMIT_MAN = "2" * 40
TS_CUT = "2026-12-20T10:00:00.000Z"
TS_EXP = "2026-12-20T10:05:00.000Z"


def _sha(tag: str) -> str:
    return audit_common.canonical_json_digest({"tag": tag})


def _load_evaluation_trace_module():
    spec = importlib.util.spec_from_file_location(
        "evaluation_trace_under_test", EVAL_TRACE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _arm(
    arm_id: str,
    *,
    requested_config: str | None = None,
    evidence_mode: str = "matched_retrieval_autonomous",
    model_profile: str = "model-v1",
    workflow_profile: str = "wf-v1",
) -> dict[str, Any]:
    return {
        "arm_id": arm_id,
        "requested_config": requested_config or f"cfg-{arm_id}",
        "workflow_profile": workflow_profile,
        "model_profile": model_profile,
        "intervention_scope": "full_workflow",
        "stage_key": None,
        "evidence_mode": evidence_mode,
        "execution_mode": "controlled_experiment",
        "entry_mode": "direct_agent",
        "randomness_protocol": "seed_controlled",
        "arm_label_private": f"priv-{arm_id}",
    }


def _scenario(
    scenario_id: str,
    question_id: str,
    species: str,
    *,
    stratum: str = "baseline",
) -> dict[str, Any]:
    return {
        "scenario_id": scenario_id,
        "question_id": question_id,
        "input_source_stratum": stratum,
        "initial_goal_id": f"goal-{scenario_id}",
        "initial_goal_digest": _sha(f"goal-{scenario_id}"),
        "material_refs": [],
        "script_digest": None,
        "script_rules": None,
        "budget_policy": {
            "turn_tool_cap": 2,
            "scenario_tool_cap": 4,
            "max_turns": 2,
            "unit": "actual_outbound_attempt",
        },
        "gold": {"species": species, "answer_id": f"ans-{scenario_id}"},
        "reviewers": ["rev-synth-01"],
    }


def _cell(
    cell_id: str,
    scenario_id: str,
    arm_id: str,
    *,
    batch_id: str = "batch-1",
    replicate_id: str = "rep-1",
) -> dict[str, Any]:
    return {
        "cell_id": cell_id,
        "scenario_id": scenario_id,
        "replicate_id": replicate_id,
        "arm_id": arm_id,
        "batch_id": batch_id,
        "executor_repo": "bot",
        "cohort_tier": "core",
        "sampling_rule_id": None,
        "seed_requested": 42,
    }


def _plan(
    exp_id: str,
    arms: list[dict[str, Any]],
    scenarios: list[dict[str, Any]],
    cells: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    *,
    batches: list[str] | None = None,
    scorer_version: str = "entity-v2",
) -> c5_plan.Row:
    return c5_plan.freeze_plan(
        {
            "schema_version": 1,
            "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
            "experiment_id": exp_id,
            "plan_version": "plan-v1",
            "batches": batches or ["batch-1"],
            "arms": arms,
            "scenarios": scenarios,
            "cells": cells,
            "comparisons": comparisons,
            "retry_and_output_rules": {
                "max_business_attempts": 1,
                "canonical_output_role": "primary",
                "allow_unplanned_rerun": False,
            },
            "evaluation_protocol": {
                "protocol_version": "eval-v1",
                "evaluation_form": "single_answer",
                "scorer_version": scorer_version,
                "blinding_version": "blind-v1",
            },
            "stopping_rules": {
                "halt_on_drift": True,
                "halt_on_budget_unknown": True,
                "max_consecutive_infra_failures": 3,
            },
        }
    )


def _delivery(
    plan: c5_plan.Row,
    *,
    batch_id: str = "batch-1",
    overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ovs = overrides or {}
    exp_id = str(plan["experiment_id"])
    man_sha = _sha(f"man:{exp_id}:{batch_id}")
    proj_dig = str(c5_plan.project(plan, "bot", batch_id)["projection_digest"])
    scen_map = {str(s["scenario_id"]): s for s in plan["scenarios"]}
    disps: dict[str, dict[str, Any]] = {}
    rkeys: dict[str, dict[str, Any]] = {}

    for cell in plan["cells"]:
        if str(cell["batch_id"]) != batch_id:
            continue
        cid = str(cell["cell_id"])
        sc = scen_map[str(cell["scenario_id"])]
        ov = ovs.get(cid, {})
        prog = ov.get("progress_state", "terminal")
        term = (
            None
            if prog != "terminal"
            else ov.get("terminal_status", "succeeded")
        )
        cbud = ov.get("budget", "verified")
        bviol = bool(ov.get("budget_violation", cbud == "violated"))
        if prog == "not_run":
            udisp = "not_run"
        elif bviol:
            udisp = "budget_violated"
        elif cbud == "unverified":
            udisp = "unverified"
        else:
            udisp = "admitted_observed"
        adm = (
            udisp == "admitted_observed"
            and prog == "terminal"
            and term == "succeeded"
        )
        runs: list[dict[str, Any]] = []
        if prog != "not_run":
            rid = f"run-{cid}"
            out_v = f"out-{cid}-v1"
            out_d = (
                None
                if term in ("failed", "cancelled", "timed_out")
                else _sha(f"out-{cid}")
            )
            robj = {
                "run_id": rid,
                "business_attempt_no": 1,
                "run_role": "primary",
                "turn_id": f"turn-{cid}-1",
                "turn_seq": 1,
                "prior_run_id": None,
                "delivered": True,
                "output_role": "primary",
                "observation_mode": "observed",
                "progress_state": prog,
                "run_status": term if term is not None else "unknown",
                "receipt_digest": _sha(f"rcpt-{rid}"),
                "config_digest": _sha(f"cfg-{cell['arm_id']}"),
                "input_digest": _sha(f"in-{cid}"),
                "output_digest": out_d,
                "output_version": out_v,
                "presentation_digest": _sha(f"pres-{cid}"),
                "admitted": adm,
            }
            runs.append(robj)
            rk = {
                "experiment_id": exp_id,
                "executor_repo": "bot",
                "observation_id": "obs-1",
                "batch_id": batch_id,
                "batch_revision": 1,
                "cell_id": cid,
                "run_id": rid,
                "manifest_sha256": man_sha,
                "receipt_digest": robj["receipt_digest"],
                "config_digest": robj["config_digest"],
                "input_digest": robj["input_digest"],
                "output_digest": out_d,
                "output_version": out_v,
                "presentation_digest": robj["presentation_digest"],
                "witness_ref": f"wit-bot-{batch_id}",
            }
            rk["receipt_key_digest"] = audit_common.canonical_json_digest(rk)
            rkeys[cid] = rk
        disps[cid] = {
            "cell_id": cid,
            "scenario_id": str(cell["scenario_id"]),
            "question_id": str(sc["question_id"]),
            "replicate_id": str(cell["replicate_id"]),
            "arm_id": str(cell["arm_id"]),
            "progress_state": prog,
            "terminal_status": term,
            "observation_mode": "observed",
            "disposition": udisp,
            "admitted": adm,
            "isolated": False,
            "budget": cbud,
            "budget_violation": bviol,
            "charged": 0 if prog == "not_run" else 1,
            "pending": 0,
            "charged_lower_bound": 0 if prog == "not_run" else 1,
            "known_failures": 1 if term == "failed" else 0,
            "zero_call_verified": True,
            "runs": runs,
            "reasons": [],
        }
    return {
        "schema_version": 1,
        "experiment_id": exp_id,
        "executor_repo": "bot",
        "source_kind": "bot_pack",
        "observation_id": "obs-1",
        "batch_id": batch_id,
        "batch_revision": 1,
        "plan_digest": str(plan["plan_digest"]),
        "projection_digest": proj_dig,
        "manifest_sha256": man_sha,
        "contract_manifest_sha256": SHA_A,
        "cutoff_ts": TS_CUT,
        "witness_ref": f"wit-bot-{batch_id}",
        "witness_verified": True,
        "budget": "verified",
        "admitted": True,
        "isolated": False,
        "dispositions": disps,
        "receipt_keys": rkeys,
        "reasons": [],
    }


def _fact(
    plan: c5_plan.Row,
    cell_id: str,
    *,
    retrieval_mode: str = "hybrid",
    internal_eff: str = "disabled",
    external_eff: str = "disabled",
    model_id: str = "model-v1",
    deployment: str = "dep-v1",
    workflow_version: str = "wf-v1",
    evidence_snapshot: str = SHA_D,
    cache_identity: str | None = None,
    dedup_identity: str | None = None,
    budget_status: str = "verified",
    run_status: str = "succeeded",
    progress_state: str = "terminal",
) -> dict[str, Any]:
    cell = next(c for c in plan["cells"] if str(c["cell_id"]) == cell_id)
    arm = next(a for a in plan["arms"] if str(a["arm_id"]) == cell["arm_id"])
    sc = next(
        s
        for s in plan["scenarios"]
        if str(s["scenario_id"]) == cell["scenario_id"]
    )
    ev_mode = str(arm["evidence_mode"])
    int_pol = (
        "off"
        if internal_eff == "disabled"
        else ("on" if internal_eff == "enabled" else "unknown")
    )
    int_raw = (
        "explicit_off"
        if internal_eff == "disabled"
        else ("applied" if internal_eff == "enabled" else "unknown")
    )
    ext_pol = (
        "off"
        if external_eff == "disabled"
        else ("on" if external_eff == "enabled" else "unknown")
    )
    ext_raw = (
        "explicit_off"
        if external_eff == "disabled"
        else ("applied" if external_eff == "enabled" else "unknown")
    )
    cid_cache = cache_identity or f"cache-{cell_id}"
    cid_dedup = dedup_identity or f"dedup-{cell_id}"
    fact: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": str(plan["experiment_id"]),
        "cell_id": cell_id,
        "scenario_id": str(cell["scenario_id"]),
        "question_id": str(sc["question_id"]),
        "replicate_id": str(cell["replicate_id"]),
        "arm_id": str(cell["arm_id"]),
        "executor_repo": "bot",
        "batch_id": str(cell["batch_id"]),
        "batch_revision": 1,
        "observation_id": "obs-1",
        "run_id": f"run-{cell_id}",
        "run_role": "primary",
        "requested_config": str(arm["requested_config"]),
        "output_version": f"out-{cell_id}-v1",
        "output_digest": _sha(f"out-{cell_id}"),
        "input_source_stratum": str(sc["input_source_stratum"]),
        "execution_mode": str(arm["execution_mode"]),
        "entry_mode": str(arm["entry_mode"]),
        "evidence_mode": ev_mode,
        "randomness_protocol": str(arm["randomness_protocol"]),
        "seed_requested": cell["seed_requested"],
        "observation_mode": "observed",
        "observation_verified": True,
        "audit_admitted": True,
        "witness_verified": True,
        "workflow_profile": str(arm["workflow_profile"]),
        "workflow_version": workflow_version,
        "budget_policy": dict(sc["budget_policy"]),
        "progress_state": progress_state,
        "run_status": run_status,
        "budget_status": budget_status,
        "budget_violation": budget_status == "violated",
        "turns": [
            {
                "turn_id": f"turn-{cell_id}-1",
                "turn_seq": 1,
                "goal_id": str(sc["initial_goal_id"]),
                "history_digest": _sha(f"hist-{sc['scenario_id']}"),
                "input_digest": _sha(f"turn-in-{sc['scenario_id']}"),
                "latest_input_digest": _sha(f"turn-in-{sc['scenario_id']}"),
                "supplement_count": 0,
            }
        ],
        "isolation": {
            "isolation_verified": True,
            "cache_policy": "iso-v1",
            "dedup_policy": "iso-v1",
            "cache_identity": cid_cache,
            "dedup_identity": cid_dedup,
            "cache_source_scopes": ["same_cell"],
            "dedup_source_scopes": ["same_cell"],
        },
        "stages": [
            {
                "stage_key": "answer",
                "stage_order": 0,
                "stage_status": (
                    "succeeded" if run_status == "succeeded" else "failed"
                ),
                "upstream_input_source": "initial_turn",
                "stage_input_digest": _sha(f"sin-{sc['scenario_id']}"),
                "stage_output_digest": _sha(f"sout-{cell_id}"),
                "evidence_digest": (
                    evidence_snapshot if ev_mode == "fixed_evidence" else None
                ),
                "evidence_access_digest": (
                    SHA_C
                    if ev_mode == "matched_retrieval_autonomous"
                    else None
                ),
                "prompt_digest": SHA_E,
                "tool_permissions": ["search"],
                "network_access": "none",
                "retry_policy": {"max_attempts": 1, "backoff": "none"},
                "cache_policy": "iso-v1",
                "dedup_policy": "iso-v1",
                "cache_identity": cid_cache,
                "dedup_identity": cid_dedup,
                "retrieval_policy": retrieval_mode,
                "internal_rerank_policy": int_pol,
                "external_rerank_policy": ext_pol,
                "aggregation_status": "complete",
                "expected_unit_ids": ["u-0"],
                "work_units": [
                    {
                        "work_unit_id": "u-0",
                        "unit_index": 0,
                        "unit_status": (
                            "succeeded"
                            if run_status == "succeeded"
                            else "failed"
                        ),
                        "selected_output_status": "unit_output",
                        "bound_model": model_id,
                        "deployment_verified_version": deployment,
                    }
                ],
                "roles": [
                    {
                        "role_key": "generator",
                        "call_category": "model",
                        "requested_model": model_id,
                        "bound_model": model_id,
                        "reported_model": model_id,
                        "deployment_verified_version": deployment,
                        "deployment_evidence_digest": _sha(
                            f"dep-{deployment}"
                        ),
                        "deployment_verified": True,
                        "seed_sent": 42,
                        "seed_verification": "verified",
                        "retrieval_mode": retrieval_mode,
                        "internal_rerank": {
                            "applicable": True,
                            "policy": int_pol,
                            "raw_status": int_raw,
                            "effective": internal_eff,
                            "degraded_reason": None,
                        },
                        "external_rerank": {
                            "applicable": True,
                            "policy": ext_pol,
                            "raw_status": ext_raw,
                            "effective": external_eff,
                            "degraded_reason": None,
                        },
                        "execution_source": "attempt",
                    }
                ],
            }
        ],
    }
    if ev_mode == "fixed_evidence":
        fact["evidence_snapshot"] = evidence_snapshot
        fact["ordered_evidence_digests"] = [evidence_snapshot]
        fact["truncation_boundary_digest"] = SHA_F
    else:
        fact["evidence_access_digest"] = SHA_C
        fact["corpus_window_version"] = "corpus-v1"
        fact["corpus_comparability_verified"] = True
    return fact


def _single_rec(
    plan: c5_plan.Row,
    cell_id: str,
    score: float | None,
    *,
    status: str = "scored",
) -> dict[str, Any]:
    ep = plan["evaluation_protocol"]
    return {
        "schema_version": 1,
        "section": "single_answer",
        "record_id": f"srec-{cell_id}",
        "experiment_id": str(plan["experiment_id"]),
        "cell_id": cell_id,
        "run_id": f"run-{cell_id}",
        "output_version": f"out-{cell_id}-v1",
        "output_digest": _sha(f"out-{cell_id}"),
        "evaluation_protocol_version": str(ep["protocol_version"]),
        "rubric_version": "rubric-v1",
        "scorer_kind": "automated",
        "scorer_version": str(ep["scorer_version"]),
        "status": status,
        "score": score,
        "revoked": False,
        "disputed": False,
        "provenance": {
            "source_verified": True,
            "verification_method": "raw_recomputed",
            "custodian_id": "custodian-eval-1",
            "attestation_digest": _sha(f"att-{cell_id}"),
        },
    }


def _evaluate_pairs(
    plan: c5_plan.Row,
    facts: dict[str, dict[str, Any]],
    scores_by_cell: dict[str, dict[str, Any]],
    *,
    model_registry: dict[str, Any] | None = None,
) -> tuple[Any, ...]:
    arms_by_id = {str(a["arm_id"]): a for a in plan["arms"]}
    ep = plan["evaluation_protocol"]
    out: list[Any] = []
    for comp in plan["comparisons"]:
        cid_c = str(comp["comparison_id"])
        arm_a = arms_by_id[str(comp["arm_a_id"])]
        spec: dict[str, Any] = {
            "schema_version": 1,
            "comparison_id": cid_c,
            "experiment_id": str(plan["experiment_id"]),
            "arm_a_id": str(comp["arm_a_id"]),
            "arm_b_id": str(comp["arm_b_id"]),
            "comparison_unit": str(comp["comparison_unit"]),
            "target_factor": str(comp["target_factor"]),
            "allowed_changed_fields": list(comp["allowed_changed_fields"]),
            "expected_direction": str(comp["expected_direction"]),
            "applicable_stages": list(comp["applicable_stages"]),
            "non_target_constraints": list(comp["non_target_constraints"]),
            "execution_mode": str(arm_a["execution_mode"]),
            "evidence_mode": str(arm_a["evidence_mode"]),
            "entry_mode": str(arm_a["entry_mode"]),
            "randomness_protocol": str(arm_a["randomness_protocol"]),
        }
        if model_registry is not None:
            spec["model_registry"] = model_registry
        for pair in comp["planned_cell_pairs"]:
            lid = str(pair["left_cell_id"])
            rid = str(pair["right_cell_id"])
            if lid not in facts or rid not in facts:
                continue
            elig = c5_eligibility.compare_facts(spec, facts[lid], facts[rid])
            out.append(elig)
            jdgs = tuple(
                scores_by_cell[x] for x in (lid, rid) if x in scores_by_cell
            )
            pv = c5_scoring.attach_verdict(
                {
                    "schema_version": 1,
                    "eligibility": elig,
                    "evaluation_form": "single_answer",
                    "evaluation_protocol_version": str(ep["protocol_version"]),
                    "scorer_version": str(ep["scorer_version"]),
                },
                jdgs,
            )
            out.append(pv)
    return tuple(out)


# ---------------------------------------------------------------------------
# Obligation 1: python -S import, 5-flag --help, and evaluation_trace isolation
# ---------------------------------------------------------------------------


def test_python_dash_s_import_cli_help_and_trace_isolation(tmp_path):
    res_help = subprocess.run(
        [
            sys.executable,
            "-S",
            str(ROOT / "scripts/paired_ablation.py"),
            "--help",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res_help.returncode == 0, res_help.stderr
    for flag in (
        "--manifest",
        "--deliveries",
        "--evidence",
        "--judgments",
        "--output-dir",
    ):
        assert flag in res_help.stdout
    for old_flag in (
        "--runs",
        "--items",
        "--comparisons",
        "--bootstrap-seed",
        "--bootstrap-reps",
    ):
        assert old_flag not in res_help.stdout

    res_import = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import scripts.paired_ablation as m, scripts.c5_report as r; "
                "assert m.SCHEMA_VERSION == 1 and r.SCHEMA_VERSION == 1"
            ),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res_import.returncode == 0, res_import.stderr

    tree = ast.parse(EVAL_TRACE_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("scripts")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("scripts")


# ---------------------------------------------------------------------------
# Obligation 2: TraceEvaluator legacy signature parity & run_manifest
# ---------------------------------------------------------------------------


def test_trace_evaluator_signature_legacy_parity_and_run_manifest(tmp_path):
    eval_trace = _load_evaluation_trace_module()
    evaluator = eval_trace.TraceEvaluator.__new__(eval_trace.TraceEvaluator)
    evaluator.input_hash = "b" * 64
    evaluator.df = pd.DataFrame(
        {"ID": ["q1", "q2", "q3"], "answer": ["a", "b", "c"]}
    )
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


# ---------------------------------------------------------------------------
# Obligation 3: Unknown rerank excluded & _RERANK_ORDER never has "unknown"
# ---------------------------------------------------------------------------


def test_single_factor_pairs_exclude_unknown_rerank():
    assert dict(paired_ablation._RERANK_ORDER) == {"disabled": 0, "enabled": 1}
    assert "unknown" not in paired_ablation._RERANK_ORDER

    scens = [
        _scenario("sc-1", "q1", "Oryza sativa"),
        _scenario("sc-2", "q2", "Arabidopsis thaliana"),
    ]
    arms = [
        _arm("arm-sem"),
        _arm("arm-hyb"),
        _arm("arm-hyb-int"),
        _arm("arm-unk-int"),
        _arm("arm-unk-ext"),
    ]
    cells = [
        _cell(f"c-{a['arm_id']}-{i}", f"sc-{i}", a["arm_id"])
        for a in arms
        for i in (1, 2)
    ]
    comps = [
        {
            "comparison_id": "cmp-sem-hyb",
            "arm_a_id": "arm-sem",
            "arm_b_id": "arm-hyb",
            "comparison_unit": "single_turn",
            "target_factor": "retrieval_mode",
            "allowed_changed_fields": ["retrieval_mode", "retrieval_policy"],
            "expected_direction": "upgrade",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["model"],
            "planned_cell_pairs": [
                {
                    "left_cell_id": "c-arm-sem-1",
                    "right_cell_id": "c-arm-hyb-1",
                },
                {
                    "left_cell_id": "c-arm-sem-2",
                    "right_cell_id": "c-arm-hyb-2",
                },
            ],
        },
        {
            "comparison_id": "cmp-hyb-int",
            "arm_a_id": "arm-hyb",
            "arm_b_id": "arm-hyb-int",
            "comparison_unit": "single_turn",
            "target_factor": "internal_rerank",
            "allowed_changed_fields": [
                "internal_rerank",
                "internal_rerank_policy",
                "internal_rerank_effective",
            ],
            "expected_direction": "enable",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["model"],
            "planned_cell_pairs": [
                {
                    "left_cell_id": "c-arm-hyb-1",
                    "right_cell_id": "c-arm-hyb-int-1",
                },
            ],
        },
        {
            "comparison_id": "cmp-multi-bad",
            "arm_a_id": "arm-sem",
            "arm_b_id": "arm-hyb-int",
            "comparison_unit": "single_turn",
            "target_factor": "retrieval_mode",
            "allowed_changed_fields": ["retrieval_mode", "retrieval_policy"],
            "expected_direction": "upgrade",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["model"],
            "planned_cell_pairs": [
                {
                    "left_cell_id": "c-arm-sem-1",
                    "right_cell_id": "c-arm-hyb-int-1",
                },
            ],
        },
        {
            "comparison_id": "cmp-unk-int",
            "arm_a_id": "arm-hyb",
            "arm_b_id": "arm-unk-int",
            "comparison_unit": "single_turn",
            "target_factor": "internal_rerank",
            "allowed_changed_fields": [
                "internal_rerank",
                "internal_rerank_policy",
                "internal_rerank_effective",
            ],
            "expected_direction": "enable",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["model"],
            "planned_cell_pairs": [
                {
                    "left_cell_id": "c-arm-hyb-1",
                    "right_cell_id": "c-arm-unk-int-1",
                },
            ],
        },
        {
            "comparison_id": "cmp-unk-ext",
            "arm_a_id": "arm-hyb",
            "arm_b_id": "arm-unk-ext",
            "comparison_unit": "single_turn",
            "target_factor": "external_rerank",
            "allowed_changed_fields": [
                "external_rerank",
                "external_rerank_policy",
                "external_rerank_effective",
            ],
            "expected_direction": "enable",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["model"],
            "planned_cell_pairs": [
                {
                    "left_cell_id": "c-arm-hyb-1",
                    "right_cell_id": "c-arm-unk-ext-1",
                },
            ],
        },
    ]
    plan = _plan("exp-rerank-01", arms, scens, cells, comps)
    audit = c5_inventory.reconcile(plan, (_delivery(plan),), ())

    facts: dict[str, dict[str, Any]] = {}
    scores: dict[str, dict[str, Any]] = {}
    for c in plan["cells"]:
        cid = str(c["cell_id"])
        aid = str(c["arm_id"])
        rmode = "semantic" if aid == "arm-sem" else "hybrid"
        ieff = (
            "enabled"
            if aid == "arm-hyb-int"
            else ("unknown" if aid == "arm-unk-int" else "disabled")
        )
        eeff = "unknown" if aid == "arm-unk-ext" else "disabled"
        facts[cid] = _fact(
            plan,
            cid,
            retrieval_mode=rmode,
            internal_eff=ieff,
            external_eff=eeff,
        )
        scores[cid] = _single_rec(plan, cid, 0.0 if aid == "arm-sem" else 1.0)

    verdicts = _evaluate_pairs(plan, facts, scores)
    rep = paired_ablation.build_report(
        plan, audit, verdicts, bootstrap_reps=50
    )

    assert rep.strict_pairs["cmp-sem-hyb"]["scored_pairs"] == 2
    assert rep.strict_pairs["cmp-hyb-int"]["scored_pairs"] == 1
    assert rep.strict_pairs["cmp-multi-bad"]["evidence_eligible_pairs"] == 0
    assert rep.strict_pairs["cmp-unk-int"]["evidence_eligible_pairs"] == 0
    assert rep.strict_pairs["cmp-unk-ext"]["evidence_eligible_pairs"] == 0

    bad_cmps = ("cmp-multi-bad", "cmp-unk-int", "cmp-unk-ext")
    pair_by_cmp = {
        str(r["comparison_id"]): r
        for r in rep.pairs_rows
        if r["comparison_id"] in bad_cmps
    }
    assert "unregistered_deviation" in pair_by_cmp["cmp-multi-bad"][
        "non_single_factor_states"
    ]
    assert "unknown_fact" in pair_by_cmp["cmp-unk-int"][
        "non_single_factor_states"
    ]
    assert "unknown_fact" in pair_by_cmp["cmp-unk-ext"][
        "non_single_factor_states"
    ]


# ---------------------------------------------------------------------------
# Obligation 4: Same requested_config, differing effective config never merged
# ---------------------------------------------------------------------------


def test_same_display_name_differing_effective_config_never_merged():
    shared_label = "phyto-reasoner-hybrid"
    scens = [_scenario("sc-1", "q1", "Oryza sativa")]
    arms = [
        _arm(
            "arm-cfg-a",
            requested_config=shared_label,
            evidence_mode="fixed_evidence",
        ),
        _arm(
            "arm-cfg-b",
            requested_config=shared_label,
            evidence_mode="fixed_evidence",
        ),
    ]
    cells = [
        _cell("c-a-1", "sc-1", "arm-cfg-a"),
        _cell("c-b-1", "sc-1", "arm-cfg-b"),
    ]
    comps = [
        {
            "comparison_id": "cmp-same-label",
            "arm_a_id": "arm-cfg-a",
            "arm_b_id": "arm-cfg-b",
            "comparison_unit": "single_turn",
            "target_factor": "retrieval_mode",
            "allowed_changed_fields": ["retrieval_mode", "retrieval_policy"],
            "expected_direction": "two_sided",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["workflow_version"],
            "planned_cell_pairs": [
                {"left_cell_id": "c-a-1", "right_cell_id": "c-b-1"}
            ],
        }
    ]
    plan = _plan("exp-same-label-01", arms, scens, cells, comps)
    audit = c5_inventory.reconcile(plan, (_delivery(plan),), ())

    facts = {
        "c-a-1": _fact(
            plan,
            "c-a-1",
            workflow_version="wf-1",
            evidence_snapshot=_sha("ev-1"),
            cache_identity="cache-1",
            dedup_identity="dedup-1",
        ),
        "c-b-1": _fact(
            plan,
            "c-b-1",
            workflow_version="wf-2",
            evidence_snapshot=_sha("ev-2"),
            cache_identity="cache-2",
            dedup_identity="dedup-2",
        ),
    }
    scores = {
        "c-a-1": _single_rec(plan, "c-a-1", 1.0),
        "c-b-1": _single_rec(plan, "c-b-1", 1.0),
    }
    verdicts = _evaluate_pairs(plan, facts, scores)
    rep = paired_ablation.build_report(
        plan, audit, verdicts, bootstrap_reps=50
    )

    assert len(rep.dispositions_rows) == 2
    assert {r["arm_id"] for r in rep.dispositions_rows} == {
        "arm-cfg-a",
        "arm-cfg-b",
    }
    assert rep.strict_pairs["cmp-same-label"]["evidence_eligible_pairs"] == 0
    assert rep.strict_pairs["cmp-same-label"]["scored_pairs"] == 0
    excl_codes = {e["reason_code"] for e in rep.exclusions_rows}
    assert "fixed_evidence_mismatch" in excl_codes
    assert "workflow_confounded" in excl_codes


# ---------------------------------------------------------------------------
# Obligation 5: Excludes mismatched cohort, failed, over-budget, & unpaired
# ---------------------------------------------------------------------------


def test_excludes_mismatched_cohort_failed_over_budget_and_unpaired_items():
    scens = [
        _scenario("sc-1", "q1", "Oryza sativa"),
        _scenario("sc-2", "q2", "Oryza sativa"),
        _scenario("sc-3", "q3", "Zea mays"),
        _scenario("sc-4", "q4", "Mix"),
    ]
    arms = [
        _arm("arm-base", model_profile="qwen-base"),
        _arm("arm-post", model_profile="phyto-sft"),
        _arm("arm-failed", model_profile="phyto-rl"),
        _arm("arm-overb", model_profile="phyto-rl2"),
    ]
    cells = [
        *[_cell(f"c-base-{i}", f"sc-{i}", "arm-base") for i in (1, 2, 3, 4)],
        *[_cell(f"c-post-{i}", f"sc-{i}", "arm-post") for i in (1, 2, 3, 4)],
        _cell("c-fail-1", "sc-1", "arm-failed"),
        _cell("c-over-1", "sc-1", "arm-overb"),
    ]
    comps = [
        {
            "comparison_id": "cmp-base-post",
            "arm_a_id": "arm-base",
            "arm_b_id": "arm-post",
            "comparison_unit": "single_turn",
            "target_factor": "model",
            "allowed_changed_fields": [
                "bound_model",
                "deployment_verified_version",
            ],
            "expected_direction": "base_to_post_trained",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["workflow_profile"],
            "planned_cell_pairs": [
                {"left_cell_id": f"c-base-{i}", "right_cell_id": f"c-post-{i}"}
                for i in (1, 2, 3, 4)
            ],
        },
        {
            "comparison_id": "cmp-base-fail",
            "arm_a_id": "arm-base",
            "arm_b_id": "arm-failed",
            "comparison_unit": "single_turn",
            "target_factor": "model",
            "allowed_changed_fields": [
                "bound_model",
                "deployment_verified_version",
            ],
            "expected_direction": "base_to_post_trained",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["workflow_profile"],
            "planned_cell_pairs": [
                {"left_cell_id": "c-base-1", "right_cell_id": "c-fail-1"}
            ],
        },
        {
            "comparison_id": "cmp-base-over",
            "arm_a_id": "arm-base",
            "arm_b_id": "arm-overb",
            "comparison_unit": "single_turn",
            "target_factor": "model",
            "allowed_changed_fields": [
                "bound_model",
                "deployment_verified_version",
            ],
            "expected_direction": "base_to_post_trained",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["workflow_profile"],
            "planned_cell_pairs": [
                {"left_cell_id": "c-base-1", "right_cell_id": "c-over-1"}
            ],
        },
    ]
    plan = _plan("exp-excl-01", arms, scens, cells, comps)
    deliv = _delivery(
        plan,
        overrides={
            "c-post-4": {"progress_state": "not_run"},
            "c-fail-1": {"terminal_status": "failed"},
            "c-over-1": {"budget": "violated", "budget_violation": True},
        },
    )
    audit = c5_inventory.reconcile(plan, (deliv,), ())

    model_reg = {
        "qwen-base": {
            "model_family": "phyto-72b",
            "base_model": "qwen-base",
            "training_stage": "base",
            "allowed_deployments": ["dep-base-1"],
        },
        "phyto-sft": {
            "model_family": "phyto-72b",
            "base_model": "qwen-base",
            "training_stage": "sft",
            "allowed_deployments": ["dep-sft-1"],
        },
        "phyto-rl": {
            "model_family": "phyto-72b",
            "base_model": "qwen-base",
            "training_stage": "rl",
            "allowed_deployments": ["dep-rl-1"],
        },
        "phyto-rl2": {
            "model_family": "phyto-72b",
            "base_model": "qwen-base",
            "training_stage": "rl",
            "allowed_deployments": ["dep-rl2-1"],
        },
    }
    facts = {
        **{
            f"c-base-{i}": _fact(
                plan,
                f"c-base-{i}",
                model_id="qwen-base",
                deployment="dep-base-1",
            )
            for i in (1, 2, 3, 4)
        },
        **{
            f"c-post-{i}": _fact(
                plan,
                f"c-post-{i}",
                model_id="phyto-sft",
                deployment="dep-sft-1",
            )
            for i in (1, 2, 3)
        },
        "c-post-4": _fact(
            plan,
            "c-post-4",
            model_id="phyto-sft",
            deployment="dep-sft-1",
            progress_state="not_run",
            run_status="unknown",
        ),
        "c-fail-1": _fact(
            plan,
            "c-fail-1",
            model_id="phyto-rl",
            deployment="dep-rl-1",
            run_status="failed",
        ),
        "c-over-1": _fact(
            plan,
            "c-over-1",
            model_id="phyto-rl2",
            deployment="dep-rl2-1",
            budget_status="violated",
        ),
    }
    scores = {
        "c-base-1": _single_rec(plan, "c-base-1", 0.0),
        "c-base-2": _single_rec(plan, "c-base-2", 1.0),
        "c-base-3": _single_rec(plan, "c-base-3", 1.0),
        "c-base-4": _single_rec(plan, "c-base-4", 1.0),
        "c-post-1": _single_rec(plan, "c-post-1", 1.0),
        "c-post-2": _single_rec(plan, "c-post-2", 1.0),
        "c-post-3": _single_rec(
            plan, "c-post-3", None, status="unadjudicated"
        ),
    }
    verdicts = _evaluate_pairs(plan, facts, scores, model_registry=model_reg)
    rep = paired_ablation.build_report(
        plan, audit, verdicts, bootstrap_reps=50
    )

    bp = rep.strict_pairs["cmp-base-post"]
    assert bp["planned_pairs"] == 4
    assert bp["scored_pairs"] == 2
    ov = bp["by_species"]["Overall"]
    assert ov["denominator"] == 2
    assert ov["numerator_a"] == 1.0
    assert ov["numerator_b"] == 2.0
    assert ov["ties"] == 1

    assert rep.strict_pairs["cmp-base-fail"]["evidence_eligible_pairs"] == 0
    assert rep.strict_pairs["cmp-base-over"]["evidence_eligible_pairs"] == 0
    excl_codes = {e["reason_code"] for e in rep.exclusions_rows}
    assert "budget_violated" in excl_codes
    assert any("not_succeeded" in c or "failed" in c for c in excl_codes)

    # Mismatched cohort stratum / corpus window MUST be excluded explicitly
    cohort_spec = {
        "schema_version": 1,
        "comparison_id": "cmp-base-post",
        "experiment_id": "exp-excl-01",
        "arm_a_id": "arm-base",
        "arm_b_id": "arm-post",
        "comparison_unit": "single_turn",
        "target_factor": "model",
        "allowed_changed_fields": [
            "bound_model",
            "deployment_verified_version",
        ],
        "expected_direction": "base_to_post_trained",
        "applicable_stages": ["answer"],
        "non_target_constraints": ["workflow_profile"],
        "execution_mode": "controlled_experiment",
        "evidence_mode": "matched_retrieval_autonomous",
        "entry_mode": "direct_agent",
        "randomness_protocol": "seed_controlled",
        "model_registry": model_reg,
    }
    f_left_coh = dict(facts["c-base-1"])
    f_right_coh = {
        **facts["c-post-1"],
        "input_source_stratum": "candidate",
        "corpus_window_version": "corpus-v2",
    }
    er_cohort = c5_eligibility.compare_facts(
        cohort_spec, f_left_coh, f_right_coh
    )
    assert er_cohort.eligible is False
    assert any(
        "stratum" in c or "cohort" in c or "corpus" in c
        for c in er_cohort.exclusion_codes
    )


# ---------------------------------------------------------------------------
# Obligation 6: fixed_evidence & matched_retrieval_autonomous strictly separate
# ---------------------------------------------------------------------------


def test_fixed_evidence_and_matched_retrieval_modes_stay_strictly_separate():
    scens = [
        _scenario("sc-1", "q1", "Oryza sativa"),
        _scenario("sc-2", "q2", "Triticum Aestivum"),
    ]
    arms = [
        _arm("fe-kw", evidence_mode="fixed_evidence"),
        _arm("fe-hyb", evidence_mode="fixed_evidence"),
        _arm("mr-kw", evidence_mode="matched_retrieval_autonomous"),
        _arm("mr-hyb", evidence_mode="matched_retrieval_autonomous"),
    ]
    cells = [
        _cell(f"c-{a['arm_id']}-{i}", f"sc-{i}", a["arm_id"])
        for a in arms
        for i in (1, 2)
    ]
    comps = [
        {
            "comparison_id": "fe-kw__vs__fe-hyb",
            "arm_a_id": "fe-kw",
            "arm_b_id": "fe-hyb",
            "comparison_unit": "single_turn",
            "target_factor": "internal_rerank",
            "allowed_changed_fields": [
                "internal_rerank",
                "internal_rerank_policy",
                "internal_rerank_effective",
            ],
            "expected_direction": "enable",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["model"],
            "planned_cell_pairs": [
                {"left_cell_id": "c-fe-kw-1", "right_cell_id": "c-fe-hyb-1"},
                {"left_cell_id": "c-fe-kw-2", "right_cell_id": "c-fe-hyb-2"},
            ],
        },
        {
            "comparison_id": "mr-kw__vs__mr-hyb",
            "arm_a_id": "mr-kw",
            "arm_b_id": "mr-hyb",
            "comparison_unit": "single_turn",
            "target_factor": "retrieval_mode",
            "allowed_changed_fields": ["retrieval_mode", "retrieval_policy"],
            "expected_direction": "upgrade",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["model"],
            "planned_cell_pairs": [
                {"left_cell_id": "c-mr-kw-1", "right_cell_id": "c-mr-hyb-1"},
                {"left_cell_id": "c-mr-kw-2", "right_cell_id": "c-mr-hyb-2"},
            ],
        },
    ]
    plan = _plan("exp-modes-01", arms, scens, cells, comps)
    audit = c5_inventory.reconcile(plan, (_delivery(plan),), ())

    facts = {
        str(c["cell_id"]): _fact(
            plan,
            str(c["cell_id"]),
            retrieval_mode=(
                "fixed"
                if str(c["arm_id"]).startswith("fe-")
                else ("lexical" if "kw" in str(c["arm_id"]) else "hybrid")
            ),
            internal_eff=(
                "enabled" if str(c["arm_id"]) == "fe-hyb" else "disabled"
            ),
        )
        for c in plan["cells"]
    }
    scores = {
        str(c["cell_id"]): _single_rec(
            plan, str(c["cell_id"]), 1.0 if "hyb" in str(c["arm_id"]) else 0.0
        )
        for c in plan["cells"]
    }
    verdicts = _evaluate_pairs(plan, facts, scores)
    rep = paired_ablation.build_report(
        plan, audit, verdicts, bootstrap_reps=50
    )

    assert rep.by_section["fixed_evidence"].planned == 4
    assert rep.by_section["matched_retrieval_autonomous"].planned == 4
    assert (
        rep.strict_pairs["fe-kw__vs__fe-hyb"]["evidence_mode"]
        == "fixed_evidence"
    )
    assert (
        rep.strict_pairs["mr-kw__vs__mr-hyb"]["evidence_mode"]
        == "matched_retrieval_autonomous"
    )

    # Cross-mode comparison MUST be rejected by plan validator
    with pytest.raises(c5_plan.PlanContractError) as exc_cross:
        _plan(
            "exp-cross-bad",
            arms,
            scens,
            cells,
            [
                {
                    "comparison_id": "cross-bad",
                    "arm_a_id": "fe-kw",
                    "arm_b_id": "mr-hyb",
                    "comparison_unit": "single_turn",
                    "target_factor": "retrieval_mode",
                    "allowed_changed_fields": ["retrieval_mode"],
                    "expected_direction": "upgrade",
                    "applicable_stages": ["answer"],
                    "non_target_constraints": [],
                    "planned_cell_pairs": [
                        {
                            "left_cell_id": "c-fe-kw-1",
                            "right_cell_id": "c-mr-hyb-1",
                        }
                    ],
                }
            ],
        )
    assert exc_cross.value.code == "evidence_mode_mismatch"

    # Cross-mode comparison MUST ALSO be rejected by c5_eligibility
    cross_spec = {
        "schema_version": 1,
        "comparison_id": "cross-elig-bad",
        "experiment_id": "exp-modes-01",
        "arm_a_id": "fe-kw",
        "arm_b_id": "mr-hyb",
        "comparison_unit": "single_turn",
        "target_factor": "retrieval_mode",
        "allowed_changed_fields": ["retrieval_mode", "retrieval_policy"],
        "expected_direction": "upgrade",
        "applicable_stages": ["answer"],
        "non_target_constraints": ["model"],
        "execution_mode": "controlled_experiment",
        "evidence_mode": "fixed_evidence",
        "entry_mode": "direct_agent",
        "randomness_protocol": "seed_controlled",
    }
    er_cross = c5_eligibility.compare_facts(
        cross_spec, facts["c-fe-kw-1"], facts["c-mr-hyb-1"]
    )
    assert er_cross.eligible is False
    assert "evidence_mode_mismatch" in er_cross.exclusion_codes


# ---------------------------------------------------------------------------
# Obligation 7: Species groups, Overall sum, unrounded 1/3 delta, best baseline
# ---------------------------------------------------------------------------


def test_species_groups_overall_sum_unrounded_delta_and_best_baseline():
    sp_items = [
        ("sc-os1", "q-os1", "Oryza sativa", 0.0, 1.0, 1.0),
        ("sc-os2", "q-os2", "Oryza sativa", 1.0, 1.0, 1.0),
        ("sc-os3", "q-os3", "Oryza sativa", 0.0, 0.0, 0.0),
        ("sc-at1", "q-at1", "Arabidopsis thaliana", 0.0, 1.0, 1.0),
        ("sc-zm1", "q-zm1", "Zea mays", 1.0, 1.0, 1.0),
        ("sc-gm1", "q-gm1", "Glycine max", 0.0, 0.0, 1.0),
        ("sc-ta1", "q-ta1", "Triticum Aestivum", 0.0, 0.0, 1.0),
        ("sc-mx1", "q-mx1", "Solanum lycopersicum", 0.0, 0.0, 1.0),
    ]
    scens = [_scenario(s, q, sp) for s, q, sp, *_ in sp_items]
    arms = [_arm("arm-kw"), _arm("arm-sem"), _arm("arm-hyb")]
    cells = [
        _cell(f"c-{a['arm_id']}-{s}", s, a["arm_id"])
        for a in arms
        for s, *_ in sp_items
    ]
    comps = [
        {
            "comparison_id": "kw__vs__hyb",
            "arm_a_id": "arm-kw",
            "arm_b_id": "arm-hyb",
            "comparison_unit": "single_turn",
            "target_factor": "retrieval_mode",
            "allowed_changed_fields": ["retrieval_mode", "retrieval_policy"],
            "expected_direction": "upgrade",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["model"],
            "planned_cell_pairs": [
                {
                    "left_cell_id": f"c-arm-kw-{s}",
                    "right_cell_id": f"c-arm-hyb-{s}",
                }
                for s, *_ in sp_items
            ],
        },
        {
            "comparison_id": "sem__vs__hyb",
            "arm_a_id": "arm-sem",
            "arm_b_id": "arm-hyb",
            "comparison_unit": "single_turn",
            "target_factor": "retrieval_mode",
            "allowed_changed_fields": ["retrieval_mode", "retrieval_policy"],
            "expected_direction": "upgrade",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["model"],
            "planned_cell_pairs": [
                {
                    "left_cell_id": f"c-arm-sem-{s}",
                    "right_cell_id": f"c-arm-hyb-{s}",
                }
                for s, *_ in sp_items
            ],
        },
    ]
    plan = _plan("exp-species-01", arms, scens, cells, comps)
    audit = c5_inventory.reconcile(plan, (_delivery(plan),), ())

    facts: dict[str, dict[str, Any]] = {}
    scores: dict[str, dict[str, Any]] = {}
    mode_map = {
        "arm-kw": "lexical",
        "arm-sem": "semantic",
        "arm-hyb": "hybrid",
    }
    for s, _q, _sp, s_kw, s_sem, s_hyb in sp_items:
        for aid, sval in (
            ("arm-kw", s_kw),
            ("arm-sem", s_sem),
            ("arm-hyb", s_hyb),
        ):
            cid = f"c-{aid}-{s}"
            facts[cid] = _fact(plan, cid, retrieval_mode=mode_map[aid])
            scores[cid] = _single_rec(plan, cid, sval)

    verdicts = _evaluate_pairs(plan, facts, scores)
    rep = paired_ablation.build_report(
        plan, audit, verdicts, bootstrap_reps=200
    )

    by_sp = rep.strict_pairs["kw__vs__hyb"]["by_species"]
    assert list(by_sp.keys()) == [*paired_ablation.SPECIES_GROUPS, "Overall"]

    overall = by_sp["Overall"]
    groups = [by_sp[g] for g in paired_ablation.SPECIES_GROUPS]
    assert overall["numerator_a"] == pytest.approx(
        sum(g["numerator_a"] for g in groups), abs=1e-12
    )
    assert overall["numerator_b"] == pytest.approx(
        sum(g["numerator_b"] for g in groups), abs=1e-12
    )
    assert overall["denominator"] == sum(g["denominator"] for g in groups)
    assert overall["ties"] == sum(g["ties"] for g in groups)
    assert overall["a_wins"] == sum(g["a_wins"] for g in groups)
    assert overall["b_wins"] == sum(g["b_wins"] for g in groups)

    os_row = by_sp["Oryza sativa"]
    assert os_row["denominator"] == 3
    assert os_row["delta"] == pytest.approx(1.0 / 3.0, rel=0, abs=1e-15)
    assert os_row["delta"] != 0.33

    # On identical 8-item common support, sem (0.5) beats kw (0.25)
    assert overall["best_baseline"] == "arm-sem"
    assert overall["best_baseline_score"] == pytest.approx(0.5, abs=1e-15)
    assert overall["delta_vs_best_baseline"] == pytest.approx(
        7.0 / 8.0 - 0.5, abs=1e-15
    )


# ---------------------------------------------------------------------------
# Obligation 8: Deterministic paired bootstrap CI & input order invariance
# ---------------------------------------------------------------------------


def test_deterministic_paired_bootstrap_ci_and_order_invariance():
    scens = [
        _scenario(f"sc-{i}", f"q{i}", "Oryza sativa") for i in range(1, 6)
    ]
    arms = [_arm("arm-a"), _arm("arm-b")]
    cells = [
        _cell(f"c-{aid}-{i}", f"sc-{i}", aid)
        for aid in ("arm-a", "arm-b")
        for i in range(1, 6)
    ]
    comps = [
        {
            "comparison_id": "a__vs__b",
            "arm_a_id": "arm-a",
            "arm_b_id": "arm-b",
            "comparison_unit": "single_turn",
            "target_factor": "retrieval_mode",
            "allowed_changed_fields": ["retrieval_mode", "retrieval_policy"],
            "expected_direction": "upgrade",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["model"],
            "planned_cell_pairs": [
                {
                    "left_cell_id": f"c-arm-a-{i}",
                    "right_cell_id": f"c-arm-b-{i}",
                }
                for i in range(1, 6)
            ],
        }
    ]
    plan = _plan("exp-boot-01", arms, scens, cells, comps)
    audit = c5_inventory.reconcile(plan, (_delivery(plan),), ())
    facts = {
        str(c["cell_id"]): _fact(
            plan,
            str(c["cell_id"]),
            retrieval_mode="lexical" if c["arm_id"] == "arm-a" else "hybrid",
        )
        for c in plan["cells"]
    }
    sa = [0.0, 1.0, 0.0, 0.0, 1.0]
    sb = [1.0, 1.0, 1.0, 0.0, 1.0]
    scores = {
        **{
            f"c-arm-a-{i}": _single_rec(plan, f"c-arm-a-{i}", sa[i - 1])
            for i in range(1, 6)
        },
        **{
            f"c-arm-b-{i}": _single_rec(plan, f"c-arm-b-{i}", sb[i - 1])
            for i in range(1, 6)
        },
    }
    verdicts = _evaluate_pairs(plan, facts, scores)

    r1 = paired_ablation.build_report(
        plan, audit, verdicts, bootstrap_seed=20260714, bootstrap_reps=500
    )
    r2 = paired_ablation.build_report(
        plan,
        audit,
        tuple(reversed(verdicts)),
        bootstrap_seed=20260714,
        bootstrap_reps=500,
    )
    row1 = r1.strict_pairs["a__vs__b"]["by_species"]["Overall"]
    row2 = r2.strict_pairs["a__vs__b"]["by_species"]["Overall"]
    assert row1["ci_low"] == row2["ci_low"]
    assert row1["ci_high"] == row2["ci_high"]
    assert row1["delta"] == row2["delta"]
    assert row1["ci_low"] <= row1["delta"] <= row1["ci_high"]

    ci_lo, ci_hi = paired_ablation.paired_bootstrap_ci(
        [0.25, 0.25, 0.25], seed=42, reps=100
    )
    assert ci_lo == 0.25 and ci_hi == 0.25
    ci_p1 = paired_ablation.paired_bootstrap_ci(
        [0.0, 1.0, 0.0, 1.0], seed=99, reps=200
    )
    ci_p2 = paired_ablation.paired_bootstrap_ci(
        [1.0, 0.0, 1.0, 0.0], seed=99, reps=200
    )
    assert ci_p1 == ci_p2


# ---------------------------------------------------------------------------
# Obligation 9: Empty-dir export isolation & analysis-lock provenance sidecar
# ---------------------------------------------------------------------------


def test_cli_export_isolation_and_provenance_sidecar(tmp_path):
    scens = [_scenario("sc-1", "q1", "Oryza sativa")]
    arms = [
        _arm("fe-a", evidence_mode="fixed_evidence"),
        _arm("fe-b", evidence_mode="fixed_evidence"),
    ]
    cells = [_cell("c-a-1", "sc-1", "fe-a"), _cell("c-b-1", "sc-1", "fe-b")]
    comps = [
        {
            "comparison_id": "fe-a__vs__fe-b",
            "arm_a_id": "fe-a",
            "arm_b_id": "fe-b",
            "comparison_unit": "single_turn",
            "target_factor": "internal_rerank",
            "allowed_changed_fields": [
                "internal_rerank",
                "internal_rerank_policy",
                "internal_rerank_effective",
            ],
            "expected_direction": "enable",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["model"],
            "planned_cell_pairs": [
                {"left_cell_id": "c-a-1", "right_cell_id": "c-b-1"}
            ],
        }
    ]
    plan = _plan("exp-iso-01", arms, scens, cells, comps)
    deliv = _delivery(plan)
    reg_entry = c5_revisions.build_registry_entry(
        audit=deliv, exported_ts=TS_EXP, cutoff_ts=TS_CUT
    )
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    m_path = in_dir / "manifest.json"
    d_path = in_dir / "deliveries.json"
    e_path = in_dir / "evidence.json"
    j_path = in_dir / "judgments.json"
    m_path.write_bytes(
        audit_common.canonical_json_bytes(c5_plan.thaw_row(plan)) + b"\n"
    )
    d_path.write_bytes(
        audit_common.canonical_json_bytes(
            {
                "schema_version": 1,
                "experiment_id": "exp-iso-01",
                "contract_manifest_sha256": SHA_A,
                "source_commits": {
                    "bot_source_sha": COMMIT_BOT,
                    "manuscript_source_sha": COMMIT_MAN,
                },
                "registry": [c5_plan.thaw_row(reg_entry)],
                "selection": [
                    {
                        "executor_repo": "bot",
                        "batch_id": "batch-1",
                        "observation_id": "obs-1",
                        "batch_revision": 1,
                        "manifest_sha256": deliv["manifest_sha256"],
                    }
                ],
            }
        )
        + b"\n"
    )
    e_path.write_bytes(
        audit_common.canonical_json_bytes(
            {
                "schema_version": 1,
                "experiment_id": "exp-iso-01",
                "cell_facts": {
                    "c-a-1": _fact(
                        plan,
                        "c-a-1",
                        retrieval_mode="fixed",
                        internal_eff="disabled",
                    ),
                    "c-b-1": _fact(
                        plan,
                        "c-b-1",
                        retrieval_mode="fixed",
                        internal_eff="enabled",
                    ),
                },
                "bootstrap_reps": 100,
            }
        )
        + b"\n"
    )
    j_path.write_bytes(
        audit_common.canonical_json_bytes(
            {
                "schema_version": 1,
                "experiment_id": "exp-iso-01",
                "single_answer": [
                    _single_rec(plan, "c-a-1", 0.0),
                    _single_rec(plan, "c-b-1", 1.0),
                ],
            }
        )
        + b"\n"
    )

    nonempty = tmp_path / "nonempty_out"
    nonempty.mkdir()
    (nonempty / "stale.txt").write_text("stale\n", encoding="utf-8")
    with pytest.raises(paired_ablation.ReportError):
        paired_ablation.main(
            [
                "--manifest",
                str(m_path),
                "--deliveries",
                str(d_path),
                "--evidence",
                str(e_path),
                "--judgments",
                str(j_path),
                "--output-dir",
                str(nonempty),
            ]
        )

    out_dir = tmp_path / "fresh_c5_out"
    rc = paired_ablation.main(
        [
            "--manifest",
            str(m_path),
            "--deliveries",
            str(d_path),
            "--evidence",
            str(e_path),
            "--judgments",
            str(j_path),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert {p.name for p in out_dir.iterdir()} == set(
        paired_ablation.OUTPUT_FILES
    )

    lock = json.loads((out_dir / "analysis-lock.json").read_text("utf-8"))
    assert lock["schema_version"] == 1
    assert lock["manifest_file_sha256"] == audit_common.sha256_file(m_path)
    assert lock["deliveries_digest"] == audit_common.sha256_file(d_path)
    assert lock["evidence_digest"] == audit_common.sha256_file(e_path)
    assert lock["judgments_digest"] == audit_common.sha256_file(j_path)
    for fname, entry in lock["outputs"].items():
        assert audit_common.sha256_file(out_dir / fname) == entry["sha256"]

    cov = json.loads((out_dir / "coverage.json").read_text("utf-8"))
    assert cov["denominators"]["planned_pairs"] == 1
    assert cov["denominators"]["scored_pairs"] == 1
    assert cov["by_section"]["fixed_evidence"]["planned"] == 2
    assert cov["by_section"]["matched_retrieval_autonomous"]["planned"] == 0


# ---------------------------------------------------------------------------
# Obligation 10: Strict schema validators & explicit legacy format rejection
# ---------------------------------------------------------------------------


def test_schema_validators_reject_invalid_inputs():
    # Legacy single-file ablation_manifest rejected
    with pytest.raises(paired_ablation.ReportError) as exc_old:
        paired_ablation.validate_plan_input(
            {"schema_version": 1, "runs": [], "items": []}
        )
    assert exc_old.value.code == "legacy_format_rejected"

    # Legacy ambiguous field names rejected
    for bad_key in ("display_name", "arm_a_run_id", "score_a"):
        with pytest.raises(paired_ablation.ReportError) as exc_amb:
            paired_ablation.validate_plan_input(
                {"schema_version": 1, bad_key: "legacy"}
            )
        assert exc_amb.value.code == "legacy_format_rejected"

    # Duplicate arm IDs rejected
    scens = [_scenario("sc-1", "q1", "Oryza sativa")]
    with pytest.raises(paired_ablation.ReportError):
        paired_ablation.validate_plan_input(
            {
                "schema_version": 1,
                "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
                "experiment_id": "exp-bad-dup",
                "plan_version": "p1",
                "batches": ["b1"],
                "arms": [_arm("dup"), _arm("dup")],
                "scenarios": scens,
                "cells": [_cell("c1", "sc-1", "dup", batch_id="b1")],
                "comparisons": [],
                "retry_and_output_rules": {
                    "max_business_attempts": 1,
                    "canonical_output_role": "primary",
                    "allow_unplanned_rerun": False,
                },
                "evaluation_protocol": {
                    "protocol_version": "e1",
                    "evaluation_form": "single_answer",
                    "scorer_version": "s1",
                    "blinding_version": "b1",
                },
                "stopping_rules": {
                    "halt_on_drift": True,
                    "halt_on_budget_unknown": True,
                    "max_consecutive_infra_failures": 2,
                },
            }
        )

    # Local filesystem home path rejected
    forbidden_local = "/" + "home" + "/user/private.xlsx"
    with pytest.raises(paired_ablation.ReportError):
        paired_ablation.normalize_species_group(forbidden_local)

    # Non-finite and boolean bootstrap values rejected
    with pytest.raises(ValueError):
        paired_ablation.paired_bootstrap_ci([math.nan], seed=1, reps=10)
    with pytest.raises(ValueError):
        paired_ablation.paired_bootstrap_ci([0.5], seed=True, reps=10)
    with pytest.raises(ValueError):
        paired_ablation.paired_bootstrap_ci([0.5], seed=1, reps=True)

    # Unknown extra key rejected in common-support baseline selector
    with pytest.raises(c5_report.ReportError):
        paired_ablation.select_best_baseline(
            "arm-t",
            "Overall",
            {
                "base-1": (
                    {
                        "scenario_id": "sc-1",
                        "replicate_id": "rep-1",
                        "evaluation_unit": "single_turn",
                        "target_arm_actual_version": "v1",
                        "baseline_score": 0.5,
                        "target_score": 1.0,
                        "unknown_extra": 123,
                    },
                )
            },
        )

    # Unknown references (arm_id / scenario_id / cell_id) rejected
    with pytest.raises(paired_ablation.ReportError):
        paired_ablation.validate_plan_input(
            {
                "schema_version": 1,
                "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
                "experiment_id": "exp-bad-ref",
                "plan_version": "p1",
                "batches": ["b1"],
                "arms": [_arm("arm-a")],
                "scenarios": scens,
                "cells": [_cell("c1", "sc-unknown", "arm-a", batch_id="b1")],
                "comparisons": [],
                "retry_and_output_rules": {
                    "max_business_attempts": 1,
                    "canonical_output_role": "primary",
                    "allow_unplanned_rerun": False,
                },
                "evaluation_protocol": {
                    "protocol_version": "e1",
                    "evaluation_form": "single_answer",
                    "scorer_version": "s1",
                    "blinding_version": "b1",
                },
                "stopping_rules": {
                    "halt_on_drift": True,
                    "halt_on_budget_unknown": True,
                    "max_consecutive_infra_failures": 2,
                },
            }
        )

    # Conflicting fields (comparison arm_a_id == arm_b_id) rejected
    with pytest.raises(paired_ablation.ReportError):
        paired_ablation.validate_plan_input(
            {
                "schema_version": 1,
                "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
                "experiment_id": "exp-bad-conflict",
                "plan_version": "p1",
                "batches": ["b1"],
                "arms": [_arm("arm-a")],
                "scenarios": scens,
                "cells": [_cell("c1", "sc-1", "arm-a", batch_id="b1")],
                "comparisons": [
                    {
                        "comparison_id": "cmp-self",
                        "arm_a_id": "arm-a",
                        "arm_b_id": "arm-a",
                        "comparison_unit": "single_turn",
                        "target_factor": "retrieval_mode",
                        "allowed_changed_fields": ["retrieval_mode"],
                        "expected_direction": "upgrade",
                        "applicable_stages": ["answer"],
                        "non_target_constraints": [],
                        "planned_cell_pairs": [
                            {"left_cell_id": "c1", "right_cell_id": "c1"}
                        ],
                    }
                ],
                "retry_and_output_rules": {
                    "max_business_attempts": 1,
                    "canonical_output_role": "primary",
                    "allow_unplanned_rerun": False,
                },
                "evaluation_protocol": {
                    "protocol_version": "e1",
                    "evaluation_form": "single_answer",
                    "scorer_version": "s1",
                    "blinding_version": "b1",
                },
                "stopping_rules": {
                    "halt_on_drift": True,
                    "halt_on_budget_unknown": True,
                    "max_consecutive_infra_failures": 2,
                },
            }
        )
