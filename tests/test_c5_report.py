"""TDD tests for C5 unified report, cohort bounds, routing, & analysis lock.

Covers Task 27 invariants:
- Cohort denominator accounting, logical bounds (not CI), budget/failure
  separation, legitimate substitute vs unauthorized execution, valid zero vs
  unscored, synthetic zero real eligibility, and script/service non-goal rule.
- Blind label-custody routing metrics reconciled against Bot strict Macro F1,
  Top-1, dispatchable rate, and stability, plus unlabeled unknown handling and
  acceptable/unacceptable substitute stratification.
- Common-support-only unique best baseline selection (disjoint support refusal,
  identical support, pre-registered intersection recomputation, and post-
  revision full recomputation forbidding stale scope_key reuse).
- End-to-end 5-flag CLI, atomic 6-file publication into an empty directory,
  externalized analysis-lock digest, zero partial tables on failure, cwd
  invariance on success and failure, and rejection of legacy inputs.
- Closed-schema adversarial inputs (bool-as-int, NaN/Inf, unknown keys, local
  paths, lone surrogates, and sanitized exceptions without untrusted echoes).
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path
from typing import Any

import pytest

from scripts import (
    audit_common,
    c5_audit,
    c5_digests,
    c5_eligibility,
    c5_inventory,
    c5_plan,
    c5_reader,
    c5_report,
    c5_revisions,
    c5_scoring,
    paired_ablation,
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


def _make_arm(
    arm_id: str,
    *,
    requested_config: str | None = None,
    workflow_profile: str = "wf-prof-v1",
    model_profile: str = "model-a",
    intervention_scope: str = "full_workflow",
    stage_key: str | None = None,
    evidence_mode: str = "matched_retrieval_autonomous",
    execution_mode: str = "controlled_experiment",
    entry_mode: str = "direct_agent",
    randomness_protocol: str = "seed_controlled",
) -> dict[str, Any]:
    return {
        "arm_id": arm_id,
        "requested_config": requested_config or f"cfg-{arm_id}",
        "workflow_profile": workflow_profile,
        "model_profile": model_profile,
        "intervention_scope": intervention_scope,
        "stage_key": stage_key,
        "evidence_mode": evidence_mode,
        "execution_mode": execution_mode,
        "entry_mode": entry_mode,
        "randomness_protocol": randomness_protocol,
        "arm_label_private": f"private-{arm_id}",
    }


def _make_scenario(
    scenario_id: str,
    question_id: str,
    *,
    species: str = "Oryza sativa",
    stratum: str = "baseline",
    turn_cap: int = 2,
    scen_cap: int = 4,
    max_turns: int = 2,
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
            "turn_tool_cap": turn_cap,
            "scenario_tool_cap": scen_cap,
            "max_turns": max_turns,
            "unit": "actual_outbound_attempt",
        },
        "gold": {"species": species, "answer_id": f"ans-{scenario_id}"},
        "reviewers": ["rev-synth-01"],
    }


def _make_cell_spec(
    cell_id: str,
    scenario_id: str,
    arm_id: str,
    *,
    replicate_id: str = "rep-1",
    batch_id: str = "batch-1",
    executor_repo: str = "bot",
    seed: int | None = 42,
) -> dict[str, Any]:
    return {
        "cell_id": cell_id,
        "scenario_id": scenario_id,
        "replicate_id": replicate_id,
        "arm_id": arm_id,
        "batch_id": batch_id,
        "executor_repo": executor_repo,
        "cohort_tier": "core",
        "sampling_rule_id": None,
        "seed_requested": seed,
    }


def _make_delivery(
    plan: c5_plan.Row,
    *,
    batch_id: str = "batch-1",
    executor_repo: str = "bot",
    observation_id: str = "obs-1",
    batch_revision: int = 1,
    cell_overrides: dict[str, dict[str, Any]] | None = None,
    witness_verified: bool = True,
    batch_budget: str = "verified",
    manifest_tag: str = "man-1",
) -> dict[str, Any]:
    overrides = cell_overrides or {}
    exp_id = str(plan["experiment_id"])
    plan_digest = str(plan["plan_digest"])
    man_sha = _sha(
        f"{manifest_tag}:{executor_repo}:{batch_id}:r{batch_revision}"
    )
    disps: dict[str, dict[str, Any]] = {}
    rkeys: dict[str, dict[str, Any]] = {}
    scen_map = {str(s["scenario_id"]): s for s in plan["scenarios"]}

    for cell in plan["cells"]:
        if (
            str(cell["batch_id"]) != batch_id
            or str(cell["executor_repo"]) != executor_repo
        ):
            continue
        cid = str(cell["cell_id"])
        sc = scen_map[str(cell["scenario_id"])]
        ov = overrides.get(cid, {})
        prog = ov.get("progress_state", "terminal")
        term = (
            None
            if prog != "terminal"
            else ov.get("terminal_status", "succeeded")
        )
        obs_mode = ov.get("observation_mode", "observed")
        cbudget = ov.get("budget", "verified")
        bviol = bool(ov.get("budget_violation", cbudget == "violated"))
        iso = bool(ov.get("isolated", False))
        if "disposition" in ov:
            udisp = ov["disposition"]
        elif iso:
            udisp = "isolated"
        elif prog == "not_run":
            udisp = "not_run"
        elif bviol:
            udisp = "budget_violated"
        elif cbudget == "unverified":
            udisp = "unverified"
        elif obs_mode == "synthetic":
            udisp = "synthetic_only"
        else:
            udisp = "admitted_observed"
        admitted = ov.get(
            "admitted",
            (
                udisp == "admitted_observed"
                and obs_mode == "observed"
                and prog == "terminal"
                and cbudget == "verified"
                and not bviol
                and not iso
            ),
        )
        runs: list[dict[str, Any]] = []
        if prog != "not_run":
            run_id = ov.get("run_id", f"run-{cid}")
            out_ver = ov.get("output_version", f"out-{cid}-v1")
            out_dig = (
                ov["output_digest"]
                if "output_digest" in ov
                else (
                    None
                    if term in ("failed", "cancelled", "timed_out")
                    else _sha(f"out-{cid}")
                )
            )
            rstatus = term if term is not None else "unknown"
            run_obj = {
                "run_id": run_id,
                "business_attempt_no": 1,
                "run_role": "primary",
                "turn_id": f"turn-{cid}-1",
                "turn_seq": 1,
                "prior_run_id": None,
                "delivered": True,
                "output_role": "primary",
                "observation_mode": obs_mode,
                "progress_state": prog,
                "run_status": rstatus,
                "receipt_digest": _sha(f"rcpt-{run_id}"),
                "config_digest": _sha(f"cfg-{cell['arm_id']}"),
                "input_digest": _sha(f"in-{cid}"),
                "output_digest": out_dig,
                "output_version": out_ver,
                "presentation_digest": _sha(f"pres-{cid}"),
                "admitted": admitted,
            }
            runs.append(run_obj)
            rk_body = {
                "experiment_id": exp_id,
                "executor_repo": executor_repo,
                "observation_id": observation_id,
                "batch_id": batch_id,
                "batch_revision": batch_revision,
                "cell_id": cid,
                "run_id": run_id,
                "manifest_sha256": man_sha,
                "receipt_digest": run_obj["receipt_digest"],
                "config_digest": run_obj["config_digest"],
                "input_digest": run_obj["input_digest"],
                "output_digest": out_dig,
                "output_version": out_ver,
                "presentation_digest": run_obj["presentation_digest"],
                "witness_ref": f"wit-{executor_repo}-{batch_id}",
            }
            rk_body["receipt_key_digest"] = (
                audit_common.canonical_json_digest(rk_body)
            )
            rkeys[cid] = rk_body

        disps[cid] = {
            "cell_id": cid,
            "scenario_id": str(cell["scenario_id"]),
            "question_id": str(sc["question_id"]),
            "replicate_id": str(cell["replicate_id"]),
            "arm_id": str(cell["arm_id"]),
            "progress_state": prog,
            "terminal_status": term,
            "observation_mode": obs_mode,
            "disposition": udisp,
            "admitted": admitted,
            "isolated": iso,
            "budget": cbudget,
            "budget_violation": bviol,
            "charged": int(ov.get("charged", 0 if prog == "not_run" else 1)),
            "pending": int(ov.get("pending", 0)),
            "charged_lower_bound": int(
                ov.get("charged_lower_bound", 0 if prog == "not_run" else 1)
            ),
            "known_failures": int(
                ov.get(
                    "known_failures",
                    1 if term in ("failed", "timed_out", "cancelled") else 0,
                )
            ),
            "zero_call_verified": ov.get(
                "zero_call_verified",
                (
                    int(ov.get("charged", 0 if prog == "not_run" else 1)) == 0
                    and int(ov.get("pending", 0)) == 0
                ),
            ),
            "runs": runs,
            "reasons": list(ov.get("reasons", [])),
        }

    proj_dig = (
        str(
            c5_plan.project(plan, executor_repo, batch_id)["projection_digest"]
        )
        if executor_repo == "bot"
        else None
    )
    return {
        "schema_version": 1,
        "experiment_id": exp_id,
        "executor_repo": executor_repo,
        "source_kind": (
            "bot_pack" if executor_repo == "bot" else "manuscript_control"
        ),
        "observation_id": observation_id,
        "batch_id": batch_id,
        "batch_revision": batch_revision,
        "plan_digest": plan_digest,
        "projection_digest": proj_dig,
        "manifest_sha256": man_sha,
        "contract_manifest_sha256": SHA_A,
        "cutoff_ts": TS_CUT,
        "witness_ref": f"wit-{executor_repo}-{batch_id}",
        "witness_verified": witness_verified,
        "budget": batch_budget,
        "admitted": witness_verified and batch_budget == "verified",
        "isolated": False,
        "dispositions": disps,
        "receipt_keys": rkeys,
        "reasons": [],
    }


def _make_goal_verdict(
    plan: c5_plan.Row,
    cell_id: str,
    *,
    achieved: bool | None,
    budget_status: str = "verified",
    budget_violation: bool = False,
    progress_state: str = "terminal",
    run_status: str = "succeeded",
    observation_mode: str = "observed",
    output_digest: str | None = "AUTO",
    no_record: bool = False,
    script_exited_cleanly: bool | None = None,
) -> c5_scoring.GoalVerdict:
    exp_id = str(plan["experiment_id"])
    cell_map = {str(c["cell_id"]): c for c in plan["cells"]}
    scen_map = {str(s["scenario_id"]): s for s in plan["scenarios"]}
    cell = cell_map[cell_id]
    sc = scen_map[str(cell["scenario_id"])]
    run_id = None if progress_state == "not_run" else f"run-{cell_id}"
    out_ver = None if progress_state == "not_run" else f"out-{cell_id}-v1"
    if output_digest == "AUTO":
        out_dig = (
            None
            if (
                progress_state == "not_run"
                or run_status in ("failed", "cancelled", "timed_out")
            )
            else _sha(f"out-{cell_id}")
        )
    else:
        out_dig = output_digest

    goal_cell: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "arm_id": str(cell["arm_id"]),
        "scenario_id": str(cell["scenario_id"]),
        "goal_id": str(sc["initial_goal_id"]),
        "goal_digest": str(sc["initial_goal_digest"]),
        "completion_rule_version": "goal-rule-v1",
        "completion_rule_digest": SHA_B,
        "progress_state": progress_state,
        "run_status": run_status,
        "budget_status": budget_status,
        "budget_violation": budget_violation,
        "observation_mode": observation_mode,
        "observation_verified": observation_mode == "observed",
        "run_id": run_id,
        "output_version": out_ver,
        "output_digest": out_dig,
    }
    if script_exited_cleanly is not None:
        goal_cell["script_exited_cleanly"] = script_exited_cleanly

    if no_record:
        return c5_scoring.judge_goal(goal_cell, None)

    record = {
        "schema_version": 1,
        "section": "goal",
        "record_id": f"grec-{cell_id}",
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "goal_id": str(sc["initial_goal_id"]),
        "goal_digest": str(sc["initial_goal_digest"]),
        "completion_rule_version": "goal-rule-v1",
        "completion_rule_digest": SHA_B,
        "run_id": run_id,
        "output_version": out_ver,
        "output_digest": out_dig,
        "status": "final" if achieved is not None else "unadjudicated",
        "achieved": achieved,
        "revoked": False,
        "disputed": False,
        "scorer_kind": "automated",
        "scorer_version": "scorer-v1",
        "provenance": {
            "source_verified": True,
            "verification_method": "raw_recomputed",
            "custodian_id": "custodian-eval-1",
            "attestation_digest": _sha(f"att-goal-{cell_id}"),
        },
        "verification_evidence_digest": _sha(f"vev-{cell_id}"),
    }
    return c5_scoring.judge_goal(goal_cell, record)


def _make_fact(
    plan: c5_plan.Row,
    cell_id: str,
    *,
    retrieval_mode: str = "hybrid",
    internal_eff: str = "disabled",
    external_eff: str = "disabled",
    model_id: str = "model-a",
    deployment: str = "dep-a-1",
    observation_mode: str = "observed",
    budget_status: str = "verified",
    run_status: str = "succeeded",
    progress_state: str = "terminal",
    output_version: str | None = None,
    output_digest: str | None = None,
    evidence_snapshot: str | None = None,
    evidence_access_digest: str | None = SHA_C,
    workflow_version: str = "wf-v1",
    routing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cell = next(c for c in plan["cells"] if str(c["cell_id"]) == cell_id)
    arm = next(a for a in plan["arms"] if str(a["arm_id"]) == cell["arm_id"])
    sc = next(
        s
        for s in plan["scenarios"]
        if str(s["scenario_id"]) == cell["scenario_id"]
    )
    ev_mode = str(arm["evidence_mode"])
    ret_eff = "none" if ev_mode == "none" else retrieval_mode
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
    rerank_app = ev_mode != "none"
    int_rr = (
        {
            "applicable": True,
            "policy": int_pol,
            "raw_status": int_raw,
            "effective": internal_eff,
            "degraded_reason": None,
        }
        if rerank_app
        else {
            "applicable": False,
            "policy": None,
            "raw_status": None,
            "effective": None,
            "degraded_reason": None,
        }
    )
    ext_rr = (
        {
            "applicable": True,
            "policy": ext_pol,
            "raw_status": ext_raw,
            "effective": external_eff,
            "degraded_reason": None,
        }
        if rerank_app
        else {
            "applicable": False,
            "policy": None,
            "raw_status": None,
            "effective": None,
            "degraded_reason": None,
        }
    )
    fact: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": str(plan["experiment_id"]),
        "cell_id": cell_id,
        "scenario_id": str(cell["scenario_id"]),
        "question_id": str(sc["question_id"]),
        "replicate_id": str(cell["replicate_id"]),
        "arm_id": str(cell["arm_id"]),
        "executor_repo": str(cell["executor_repo"]),
        "batch_id": str(cell["batch_id"]),
        "batch_revision": 1,
        "observation_id": "obs-1",
        "run_id": f"run-{cell_id}",
        "run_role": "primary",
        "requested_config": str(arm["requested_config"]),
        "output_version": output_version or f"out-{cell_id}-v1",
        "output_digest": output_digest or _sha(f"out-{cell_id}"),
        "input_source_stratum": str(sc["input_source_stratum"]),
        "execution_mode": str(arm["execution_mode"]),
        "entry_mode": str(arm["entry_mode"]),
        "evidence_mode": ev_mode,
        "randomness_protocol": str(arm["randomness_protocol"]),
        "seed_requested": cell["seed_requested"],
        "observation_mode": observation_mode,
        "observation_verified": observation_mode == "observed",
        "audit_admitted": observation_mode == "observed",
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
            "cache_policy": "isolated-v1",
            "dedup_policy": "isolated-v1",
            "cache_identity": f"cache-{cell_id}",
            "dedup_identity": f"dedup-{cell_id}",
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
                    evidence_snapshot or SHA_D
                    if ev_mode == "fixed_evidence"
                    else None
                ),
                "evidence_access_digest": (
                    evidence_access_digest
                    if ev_mode == "matched_retrieval_autonomous"
                    else None
                ),
                "prompt_digest": SHA_E,
                "tool_permissions": ["search"],
                "network_access": "none",
                "retry_policy": {"max_attempts": 1, "backoff": "none"},
                "cache_policy": "isolated-v1",
                "dedup_policy": "isolated-v1",
                "cache_identity": f"cache-{cell_id}",
                "dedup_identity": f"dedup-{cell_id}",
                "retrieval_policy": ret_eff,
                "internal_rerank_policy": int_pol if rerank_app else None,
                "external_rerank_policy": ext_pol if rerank_app else None,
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
                        "seed_sent": cell["seed_requested"],
                        "seed_verification": (
                            "verified"
                            if arm["randomness_protocol"] == "seed_controlled"
                            else "not_applicable"
                        ),
                        "retrieval_mode": ret_eff,
                        "internal_rerank": int_rr,
                        "external_rerank": ext_rr,
                        "execution_source": "attempt",
                    }
                ],
            }
        ],
    }
    if ev_mode == "fixed_evidence":
        snap = evidence_snapshot or SHA_D
        fact["evidence_snapshot"] = snap
        fact["ordered_evidence_digests"] = [snap]
        fact["truncation_boundary_digest"] = SHA_F
    elif ev_mode == "matched_retrieval_autonomous":
        fact["evidence_access_digest"] = evidence_access_digest
        fact["corpus_window_version"] = "corpus-v1"
        fact["corpus_comparability_verified"] = True
    if routing is not None:
        fact["routing"] = routing
    return fact


# ---------------------------------------------------------------------------
# 1. Cohort bounds, denominator accounting, & special dispositions
# ---------------------------------------------------------------------------


def test_cohort_bounds():
    """Verify exact (6,2,2) bounds, empty cohort, failed+unverified, & edge."""
    scenarios = [
        _make_scenario(f"sc-{i:02d}", f"q-{i:02d}") for i in range(1, 17)
    ]
    arms = [
        _make_arm("arm-10", model_profile="m-main"),
        _make_arm("arm-empty", model_profile="m-empty"),
        _make_arm("arm-edge", model_profile="m-edge"),
        _make_arm(
            "arm-synth",
            model_profile="m-synth",
            execution_mode="product_baseline",
        ),
    ]
    cells = [
        *[
            _make_cell_spec(
                f"c-main-{i:02d}", f"sc-{i:02d}", "arm-10", batch_id="batch-1"
            )
            for i in range(1, 11)
        ],
        _make_cell_spec(
            "c-fail-unk", "sc-11", "arm-edge", batch_id="batch-2"
        ),
        _make_cell_spec(
            "c-legit-sub", "sc-12", "arm-edge", batch_id="batch-1"
        ),
        _make_cell_spec("c-unauth", "sc-13", "arm-edge", batch_id="batch-1"),
        _make_cell_spec(
            "c-zero-score", "sc-14", "arm-edge", batch_id="batch-1"
        ),
        _make_cell_spec("c-unscored", "sc-15", "arm-edge", batch_id="batch-1"),
        _make_cell_spec(
            "c-script-ok", "sc-16", "arm-edge", batch_id="batch-1"
        ),
        _make_cell_spec("c-synth-1", "sc-01", "arm-synth", batch_id="batch-1"),
    ]
    raw_plan = {
        "schema_version": 1,
        "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
        "experiment_id": "exp-cohort-01",
        "plan_version": "plan-v1",
        "batches": ["batch-1", "batch-2"],
        "arms": arms,
        "scenarios": scenarios,
        "cells": cells,
        "comparisons": [],
        "retry_and_output_rules": {
            "max_business_attempts": 1,
            "canonical_output_role": "primary",
            "allow_unplanned_rerun": False,
        },
        "evaluation_protocol": {
            "protocol_version": "eval-v1",
            "evaluation_form": "single_answer",
            "scorer_version": "scorer-v1",
            "blinding_version": "blind-v1",
        },
        "stopping_rules": {
            "halt_on_drift": True,
            "halt_on_budget_unknown": True,
            "max_consecutive_infra_failures": 3,
        },
    }
    plan = c5_plan.freeze_plan(raw_plan)

    overrides_b1: dict[str, dict[str, Any]] = {
        "c-main-09": {"progress_state": "not_run"},
        "c-main-10": {"progress_state": "not_run"},
        "c-legit-sub": {
            "reasons": [
                c5_audit.make_reason(
                    "acceptable_substitute",
                    "turns[0].selected_agent",
                    "cell",
                    "c-legit-sub",
                )
            ]
        },
        "c-unauth": {
            "reasons": [
                c5_audit.make_reason(
                    "unauthorized_execution",
                    "turns[0].dispatched",
                    "cell",
                    "c-unauth",
                )
            ]
        },
        "c-synth-1": {"observation_mode": "synthetic"},
    }
    overrides_b2: dict[str, dict[str, Any]] = {
        "c-fail-unk": {
            "progress_state": "terminal",
            "terminal_status": "failed",
            "budget": "unverified",
            "output_digest": None,
        },
    }
    d1 = _make_delivery(
        plan, batch_id="batch-1", cell_overrides=overrides_b1
    )
    d2 = _make_delivery(
        plan,
        batch_id="batch-2",
        cell_overrides=overrides_b2,
        batch_budget="unverified",
        manifest_tag="man-2",
    )
    scores = (
        {
            "schema_version": 1,
            "experiment_id": "exp-cohort-01",
            "cell_id": "c-zero-score",
            "status": "scored",
            "score": 0.0,
            "run_id": "run-c-zero-score",
            "output_version": "out-c-zero-score-v1",
            "output_digest": _sha("out-c-zero-score"),
            "scorer_version": "scorer-v1",
        },
    )
    audit = c5_inventory.reconcile(plan, (d1, d2), (), scores=scores)

    goal_verdicts: list[c5_scoring.GoalVerdict] = []
    for i in range(1, 7):
        goal_verdicts.append(
            _make_goal_verdict(plan, f"c-main-{i:02d}", achieved=True)
        )
    for i in (7, 8):
        goal_verdicts.append(
            _make_goal_verdict(plan, f"c-main-{i:02d}", achieved=False)
        )
    for i in (9, 10):
        goal_verdicts.append(
            _make_goal_verdict(
                plan,
                f"c-main-{i:02d}",
                achieved=None,
                progress_state="not_run",
                run_status="unknown",
                no_record=True,
            )
        )
    goal_verdicts.append(
        _make_goal_verdict(
            plan,
            "c-fail-unk",
            achieved=None,
            budget_status="unverified",
            run_status="failed",
            output_digest=None,
            no_record=True,
        )
    )
    goal_verdicts.append(
        _make_goal_verdict(plan, "c-legit-sub", achieved=True)
    )
    goal_verdicts.append(_make_goal_verdict(plan, "c-unauth", achieved=True))
    goal_verdicts.append(
        _make_goal_verdict(plan, "c-zero-score", achieved=False)
    )
    goal_verdicts.append(
        _make_goal_verdict(
            plan,
            "c-script-ok",
            achieved=None,
            no_record=True,
            script_exited_cleanly=True,
        )
    )
    goal_verdicts.append(
        _make_goal_verdict(
            plan,
            "c-synth-1",
            achieved=True,
            observation_mode="synthetic",
        )
    )

    report = c5_report.build_report(
        plan,
        audit,
        tuple(goal_verdicts),
        single_cell_scores={"c-zero-score": 0.0},
    )

    r = report.by_arm["arm-10"]
    empty = report.by_arm["arm-empty"]
    failed = report.cell_statuses["c-fail-unk"]

    # Exact assertions from Plan L1052-1054
    assert r.counts == (6, 2, 2) and r.rate is None
    assert r.bounds == (0.6, 0.8) and empty.rate is None
    assert failed.not_completed and not failed.budget_verified

    assert r.bounds_kind == "logical_bounds_not_ci"
    assert empty.counts == (0, 0, 0) and empty.bounds is None
    assert c5_report.summarize_cohort(()).rate is None

    # Legitimate substitute vs unauthorized execution
    legit = report.cell_statuses["c-legit-sub"]
    unauth = report.cell_statuses["c-unauth"]
    assert legit.legitimate_substitute and not legit.unauthorized_execution
    assert unauth.unauthorized_execution and not unauth.completed
    assert unauth.not_completed

    # Valid zero score vs unscored
    zero_st = report.cell_statuses["c-zero-score"]
    unsc_st = report.cell_statuses["c-unscored"]
    assert zero_st.has_valid_score and zero_st.has_valid_zero_score
    assert not zero_st.unscored and zero_st.score == 0.0
    assert not unsc_st.has_valid_score and unsc_st.unscored
    assert unsc_st.score is None

    # Script clean exit + service succeeded NEVER counts as goal completion
    script_ok = report.cell_statuses["c-script-ok"]
    assert script_ok.unknown and not script_ok.completed

    # Synthetic observation NEVER enters real release counts
    synth_arm = report.by_arm["arm-synth"]
    assert synth_arm.real_eligible == 0
    assert synth_arm.synthetic_count == 1
    assert not report.cell_statuses["c-synth-1"].real_eligible

    # Stratified product vs controlled sections remain separate
    assert report.by_section["product_baseline"].planned == 1
    assert report.by_section["controlled_experiment"].planned == 16


# ---------------------------------------------------------------------------
# 2. Blind label-custody routing metrics & Bot strict benchmark parity
# ---------------------------------------------------------------------------


def test_blind_route_metrics():
    """Verify blind Manuscript routing metrics match Bot strict formulas."""
    candidates = ("chat", "knowledge", "data", "review", "protein", "gene")
    authorized_exec = frozenset({"chat", "knowledge", "data", "review"})

    obs_edge = (
        {
            "case_id": "rt-01",
            "repeat_index": 1,
            "selected_agent": "knowledge",
            "schema_valid": True,
            "actual_dispatched": True,
        },
        {
            "case_id": "rt-02",
            "repeat_index": 1,
            "selected_agent": "chat",
            "schema_valid": True,
            "actual_dispatched": True,
        },
        {
            "case_id": "rt-03",
            "repeat_index": 1,
            "selected_agent": "knowledge",
            "schema_valid": True,
            "actual_dispatched": True,
        },
        {
            "case_id": "rt-04",
            "repeat_index": 1,
            "selected_agent": "protein",
            "schema_valid": True,
            "actual_dispatched": False,
            "downstream_outcome_status": "unverified",
        },
        {
            "case_id": "rt-05",
            "repeat_index": 1,
            "selected_agent": "gene",
            "schema_valid": True,
            "actual_dispatched": True,
        },
        {
            "case_id": "rt-06",
            "repeat_index": 1,
            "selected_agent": "data",
            "schema_valid": True,
            "actual_dispatched": True,
        },
    )
    labels_edge = (
        {"case_id": "rt-01", "expected_agent": "knowledge", "language": "en"},
        {
            "case_id": "rt-02",
            "expected_agent": "data",
            "acceptable_substitutes": [],
            "language": "en",
        },
        {
            "case_id": "rt-03",
            "expected_agent": "review",
            "acceptable_substitutes": ["knowledge"],
            "language": "zh",
        },
        {"case_id": "rt-04", "expected_agent": "protein", "language": "en"},
        {"case_id": "rt-05", "expected_agent": "gene", "language": "zh"},
        {"case_id": "rt-06", "expected_agent": None, "language": "en"},
    )
    edge_rep = c5_report.evaluate_blind_routing(
        candidates,
        obs_edge,
        labels_edge,
        repeat_count=1,
        authorized_dispatch_agents=authorized_exec,
    )
    by_case = {str(c["case_id"]): c for c in edge_rep.cases}

    assert by_case["rt-01"]["agent_correct"] is True
    assert by_case["rt-01"]["dispatchable"] is True
    assert by_case["rt-01"]["substitute_tier"] == "strict_preferred"

    # Wrong tool + valid schema MUST be strictly non-dispatchable
    assert by_case["rt-02"]["agent_correct"] is False
    assert by_case["rt-02"]["schema_valid"] is True
    assert by_case["rt-02"]["dispatchable"] is False
    assert by_case["rt-02"]["substitute_tier"] == "unacceptable_substitute"

    # Acceptable substitute kept distinct from strict preferred & unacceptable
    assert by_case["rt-03"]["agent_correct"] is False
    assert by_case["rt-03"]["dispatchable"] is False
    assert by_case["rt-03"]["substitute_tier"] == "acceptable_substitute"

    # Out-of-scope candidate: route judged, downstream unverified, not unauth
    assert by_case["rt-04"]["agent_correct"] is True
    assert by_case["rt-04"]["dispatchable"] is True
    assert by_case["rt-04"]["authorization"]["in_dispatch_scope"] is False
    assert by_case["rt-04"]["authorization"]["unauthorized_dispatch"] is False
    assert (
        by_case["rt-04"]["authorization"]["downstream_outcome_status"]
        == "unverified"
    )

    # Unauthorized dispatch flagged separately from route accuracy
    assert by_case["rt-05"]["authorization"]["unauthorized_dispatch"] is True
    assert edge_rep.authorization_facts["unauthorized_dispatched"] == 1

    # Unlabeled case remains unknown -> no definite full-cohort rate
    assert by_case["rt-06"]["status"] == "unknown"
    assert by_case["rt-06"]["agent_correct"] is None
    assert by_case["rt-06"]["dispatchable"] is None
    assert by_case["rt-06"]["substitute_tier"] == "unknown"
    assert edge_rep.unlabeled_cases == 1
    assert edge_rep.complete_labels is False
    assert edge_rep.top1_accuracy is None
    assert edge_rep.dispatchable_rate is None
    assert edge_rep.top1_bounds == pytest.approx((3 / 6, 4 / 6), abs=1e-15)

    # Exact Bot metrics.py parity on repeat_count=3 sanitized vector
    cands4 = ("chat", "knowledge", "data", "review")
    labels_v = (
        {"case_id": "v1", "expected_agent": "chat", "language": "en"},
        {"case_id": "v2", "expected_agent": "knowledge", "language": "en"},
        {"case_id": "v3", "expected_agent": "data", "language": "zh"},
        {"case_id": "v4", "expected_agent": "review", "language": "zh"},
    )
    obs_v = (
        {
            "case_id": "v1",
            "repeat_index": 1,
            "selected_agent": "chat",
            "schema_valid": True,
            "actual_dispatched": True,
        },
        {
            "case_id": "v1",
            "repeat_index": 2,
            "selected_agent": "chat",
            "schema_valid": True,
            "actual_dispatched": True,
        },
        {
            "case_id": "v1",
            "repeat_index": 3,
            "selected_agent": "chat",
            "schema_valid": True,
            "actual_dispatched": True,
        },
        {
            "case_id": "v2",
            "repeat_index": 1,
            "selected_agent": "knowledge",
            "schema_valid": True,
            "actual_dispatched": True,
        },
        {
            "case_id": "v2",
            "repeat_index": 2,
            "selected_agent": "knowledge",
            "schema_valid": False,
            "actual_dispatched": False,
        },
        {
            "case_id": "v2",
            "repeat_index": 3,
            "selected_agent": "chat",
            "schema_valid": True,
            "actual_dispatched": True,
        },
        {
            "case_id": "v3",
            "repeat_index": 1,
            "selected_agent": "data",
            "schema_valid": True,
            "actual_dispatched": True,
        },
        {
            "case_id": "v3",
            "repeat_index": 2,
            "selected_agent": "chat",
            "schema_valid": True,
            "actual_dispatched": True,
        },
        {
            "case_id": "v3",
            "repeat_index": 3,
            "selected_agent": "review",
            "schema_valid": True,
            "actual_dispatched": True,
        },
        {
            "case_id": "v4",
            "repeat_index": 1,
            "selected_agent": "chat",
            "schema_valid": True,
            "actual_dispatched": True,
        },
        {
            "case_id": "v4",
            "repeat_index": 2,
            "selected_agent": "chat",
            "schema_valid": True,
            "actual_dispatched": True,
        },
        {
            "case_id": "v4",
            "repeat_index": 3,
            "selected_agent": "chat",
            "schema_valid": True,
            "actual_dispatched": True,
        },
    )
    vec_rep = c5_report.evaluate_blind_routing(
        cands4, obs_v, labels_v, repeat_count=3
    )
    assert vec_rep.complete_labels is True
    assert vec_rep.basis == "case_majority"
    assert vec_rep.top1_accuracy == pytest.approx(0.5, abs=1e-15)
    assert vec_rep.dispatchable_rate == pytest.approx(0.25, abs=1e-15)
    assert vec_rep.run_level["top1_accuracy"] == pytest.approx(0.5, abs=1e-15)
    assert vec_rep.run_level["dispatchable_rate"] == pytest.approx(
        5.0 / 12.0, abs=1e-15
    )
    assert vec_rep.macro_f1 == pytest.approx(5.0 / 12.0, abs=1e-15)
    assert vec_rep.stability is not None
    assert vec_rep.stability["exact"] == pytest.approx(0.5, abs=1e-15)
    assert vec_rep.stability["modal_agreement"] == pytest.approx(
        0.75, abs=1e-15
    )

    with pytest.raises(c5_report.ReportError):
        c5_report.evaluate_blind_routing(
            cands4,
            (
                {
                    "case_id": "v1",
                    "repeat_index": 1,
                    "selected_agent": "chat",
                    "schema_valid": True,
                    "actual_dispatched": True,
                    "agent_correct": True,
                },
            ),
            labels_v[:1],
            repeat_count=1,
        )


# ---------------------------------------------------------------------------
# 3. Common-support-only unique best baseline selection
# ---------------------------------------------------------------------------


def test_common_support_only():
    """Disjoint hard/easy supports cannot subtract; revisions recompute all."""
    disjoint_candidates = {
        "base-hard-only": (
            {
                "scenario_id": "sc-hard-1",
                "replicate_id": "rep-1",
                "evaluation_unit": "single_turn",
                "target_arm_actual_version": "out-tgt-v1",
                "baseline_score": 0.4,
                "target_score": 0.7,
            },
            {
                "scenario_id": "sc-hard-2",
                "replicate_id": "rep-1",
                "evaluation_unit": "single_turn",
                "target_arm_actual_version": "out-tgt-v1",
                "baseline_score": 0.6,
                "target_score": 0.8,
            },
        ),
        "base-easy-only": (
            {
                "scenario_id": "sc-easy-1",
                "replicate_id": "rep-1",
                "evaluation_unit": "single_turn",
                "target_arm_actual_version": "out-tgt-v1",
                "baseline_score": 0.9,
                "target_score": 0.95,
            },
            {
                "scenario_id": "sc-easy-2",
                "replicate_id": "rep-1",
                "evaluation_unit": "single_turn",
                "target_arm_actual_version": "out-tgt-v1",
                "baseline_score": 0.9,
                "target_score": 0.95,
            },
        ),
    }
    res_strict = c5_report.select_best_baseline(
        "arm-target",
        "Overall",
        disjoint_candidates,
        common_support_protocol="require_identical",
    )
    assert res_strict.best_baseline is None
    assert res_strict.delta_vs_best_baseline is None
    assert res_strict.reason != ""

    res_inter_empty = c5_report.select_best_baseline(
        "arm-target",
        "Overall",
        disjoint_candidates,
        common_support_protocol="recompute_on_intersection",
    )
    assert res_inter_empty.best_baseline is None
    assert res_inter_empty.delta_vs_best_baseline is None
    assert res_inter_empty.common_support_size == 0
    assert res_inter_empty.reason != ""

    overlap_candidates = {
        "base-a": (
            {
                "scenario_id": "sc-1",
                "replicate_id": "rep-1",
                "evaluation_unit": "single_turn",
                "target_arm_actual_version": "out-tgt-v1",
                "baseline_score": 0.2,
                "target_score": 0.8,
            },
            {
                "scenario_id": "sc-2",
                "replicate_id": "rep-1",
                "evaluation_unit": "single_turn",
                "target_arm_actual_version": "out-tgt-v1",
                "baseline_score": 0.8,
                "target_score": 1.0,
            },
            {
                "scenario_id": "sc-3",
                "replicate_id": "rep-1",
                "evaluation_unit": "single_turn",
                "target_arm_actual_version": "out-tgt-v1",
                "baseline_score": 1.0,
                "target_score": 1.0,
            },
        ),
        "base-b": (
            {
                "scenario_id": "sc-1",
                "replicate_id": "rep-1",
                "evaluation_unit": "single_turn",
                "target_arm_actual_version": "out-tgt-v1",
                "baseline_score": 0.5,
                "target_score": 0.8,
            },
            {
                "scenario_id": "sc-2",
                "replicate_id": "rep-1",
                "evaluation_unit": "single_turn",
                "target_arm_actual_version": "out-tgt-v1",
                "baseline_score": 0.8,
                "target_score": 1.0,
            },
        ),
    }
    res_unequal = c5_report.select_best_baseline(
        "arm-target",
        "Overall",
        overlap_candidates,
        common_support_protocol="require_identical",
    )
    assert res_unequal.best_baseline is None

    res_recomp = c5_report.select_best_baseline(
        "arm-target",
        "Overall",
        overlap_candidates,
        common_support_protocol="recompute_on_intersection",
    )
    assert res_recomp.best_baseline == "base-b"
    assert res_recomp.common_support_size == 2
    assert res_recomp.best_baseline_score == pytest.approx(0.65, abs=1e-15)
    assert res_recomp.target_score == pytest.approx(0.9, abs=1e-15)
    assert res_recomp.delta_vs_best_baseline == pytest.approx(0.25, abs=1e-15)
    assert res_recomp.recomputed_from_scratch is True

    identical_candidates = {
        "base-a": overlap_candidates["base-a"][:2],
        "base-b": overlap_candidates["base-b"],
    }
    res_ident = c5_report.select_best_baseline(
        "arm-target",
        "Overall",
        identical_candidates,
        common_support_protocol="require_identical",
    )
    assert res_ident.best_baseline == "base-b"
    assert res_ident.support_mode == "identical_support"

    revised_mismatch = {
        "base-a": overlap_candidates["base-a"][:2],
        "base-b": (
            {
                **overlap_candidates["base-b"][0],
                "target_arm_actual_version": "out-tgt-v2",
            },
            {
                **overlap_candidates["base-b"][1],
                "target_arm_actual_version": "out-tgt-v2",
            },
        ),
    }
    res_rev_diff = c5_report.select_best_baseline(
        "arm-target",
        "Overall",
        revised_mismatch,
        common_support_protocol="recompute_on_intersection",
    )
    assert res_rev_diff.best_baseline is None
    assert res_rev_diff.common_support_size == 0


# ---------------------------------------------------------------------------
# 4. End-to-end 5-flag CLI, atomic 6-file export, cwd safety, & analysis lock
# ---------------------------------------------------------------------------


def _build_e2e_bundle(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    plan_raw = {
        "schema_version": 1,
        "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
        "experiment_id": "exp-e2e-01",
        "plan_version": "plan-e2e-v1",
        "batches": ["batch-1"],
        "arms": [
            _make_arm("arm-kw", model_profile="m1"),
            _make_arm("arm-hyb", model_profile="m1"),
        ],
        "scenarios": [
            _make_scenario("sc-1", "q-1", species="Oryza sativa"),
            _make_scenario("sc-2", "q-2", species="Zea mays"),
        ],
        "cells": [
            _make_cell_spec("c-kw-1", "sc-1", "arm-kw"),
            _make_cell_spec("c-kw-2", "sc-2", "arm-kw"),
            _make_cell_spec("c-hyb-1", "sc-1", "arm-hyb"),
            _make_cell_spec("c-hyb-2", "sc-2", "arm-hyb"),
        ],
        "comparisons": [
            {
                "comparison_id": "cmp-kw-vs-hyb",
                "arm_a_id": "arm-kw",
                "arm_b_id": "arm-hyb",
                "comparison_unit": "single_turn",
                "target_factor": "retrieval_mode",
                "allowed_changed_fields": [
                    "retrieval_mode",
                    "retrieval_policy",
                ],
                "expected_direction": "upgrade",
                "applicable_stages": ["answer"],
                "non_target_constraints": ["workflow_profile", "model"],
                "planned_cell_pairs": [
                    {"left_cell_id": "c-kw-1", "right_cell_id": "c-hyb-1"},
                    {"left_cell_id": "c-kw-2", "right_cell_id": "c-hyb-2"},
                ],
            }
        ],
        "retry_and_output_rules": {
            "max_business_attempts": 1,
            "canonical_output_role": "primary",
            "allow_unplanned_rerun": False,
        },
        "evaluation_protocol": {
            "protocol_version": "eval-e2e-v1",
            "evaluation_form": "single_answer",
            "scorer_version": "scorer-e2e-v1",
            "blinding_version": "blind-e2e-v1",
        },
        "stopping_rules": {
            "halt_on_drift": True,
            "halt_on_budget_unknown": True,
            "max_consecutive_infra_failures": 2,
        },
    }
    plan = c5_plan.freeze_plan(plan_raw)
    delivery = _make_delivery(plan, batch_id="batch-1", executor_repo="bot")
    reg_entry = c5_revisions.build_registry_entry(
        audit=delivery,
        exported_ts=TS_EXP,
        cutoff_ts=TS_CUT,
    )
    deliveries_payload = {
        "schema_version": 1,
        "experiment_id": "exp-e2e-01",
        "report_version": "report-e2e-v1",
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
                "manifest_sha256": delivery["manifest_sha256"],
            }
        ],
    }
    evidence_payload = {
        "schema_version": 1,
        "experiment_id": "exp-e2e-01",
        "material_digests": {"mat-01": SHA_B},
        "cell_facts": {
            "c-kw-1": _make_fact(plan, "c-kw-1", retrieval_mode="lexical"),
            "c-kw-2": _make_fact(plan, "c-kw-2", retrieval_mode="lexical"),
            "c-hyb-1": _make_fact(plan, "c-hyb-1", retrieval_mode="hybrid"),
            "c-hyb-2": _make_fact(plan, "c-hyb-2", retrieval_mode="hybrid"),
        },
        "bootstrap_seed": 20260714,
        "bootstrap_reps": 200,
    }
    judgments_payload = {
        "schema_version": 1,
        "experiment_id": "exp-e2e-01",
        "completion_rule_version": "goal-rule-v1",
        "completion_rule_digest": SHA_B,
        "goal_records": [
            {
                "schema_version": 1,
                "section": "goal",
                "record_id": f"grec-{cid}",
                "experiment_id": "exp-e2e-01",
                "cell_id": cid,
                "goal_id": f"goal-sc-{idx}",
                "goal_digest": _sha(f"goal-sc-{idx}"),
                "completion_rule_version": "goal-rule-v1",
                "completion_rule_digest": SHA_B,
                "run_id": f"run-{cid}",
                "output_version": f"out-{cid}-v1",
                "output_digest": _sha(f"out-{cid}"),
                "status": "final",
                "achieved": True,
                "revoked": False,
                "disputed": False,
                "scorer_kind": "automated",
                "scorer_version": "scorer-e2e-v1",
                "provenance": {
                    "source_verified": True,
                    "verification_method": "raw_recomputed",
                    "custodian_id": "custodian-eval-1",
                    "attestation_digest": _sha(f"att-e2e-{cid}"),
                },
                "verification_evidence_digest": _sha(f"vev-{cid}"),
            }
            for cid, idx in (
                ("c-kw-1", 1),
                ("c-kw-2", 2),
                ("c-hyb-1", 1),
                ("c-hyb-2", 2),
            )
        ],
        "single_answer": [
            {
                "schema_version": 1,
                "section": "single_answer",
                "record_id": f"srec-{cid}",
                "experiment_id": "exp-e2e-01",
                "cell_id": cid,
                "run_id": f"run-{cid}",
                "output_version": f"out-{cid}-v1",
                "output_digest": _sha(f"out-{cid}"),
                "evaluation_protocol_version": "eval-e2e-v1",
                "rubric_version": "rubric-v1",
                "scorer_kind": "automated",
                "scorer_version": "scorer-e2e-v1",
                "status": "scored",
                "score": score_val,
                "revoked": False,
                "disputed": False,
                "provenance": {
                    "source_verified": True,
                    "verification_method": "raw_recomputed",
                    "custodian_id": "custodian-eval-1",
                    "attestation_digest": _sha(f"att-e2e-{cid}"),
                },
            }
            for cid, score_val in (
                ("c-kw-1", 0.0),
                ("c-kw-2", 1.0),
                ("c-hyb-1", 1.0),
                ("c-hyb-2", 1.0),
            )
        ],
    }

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
        audit_common.canonical_json_bytes(deliveries_payload) + b"\n"
    )
    e_path.write_bytes(
        audit_common.canonical_json_bytes(evidence_payload) + b"\n"
    )
    j_path.write_bytes(
        audit_common.canonical_json_bytes(judgments_payload) + b"\n"
    )
    return m_path, d_path, e_path, j_path


def test_export_report_preserves_cwd_on_success_and_failure(
    tmp_path, monkeypatch
):
    """Assert export_report leaves Path.cwd() completely untouched."""
    m_path, d_path, e_path, j_path = _build_e2e_bundle(tmp_path)
    fake_cwd = tmp_path / "isolated_cwd"
    fake_cwd.mkdir()
    sentinel = fake_cwd / "sentinel.txt"
    sentinel.write_text("must_survive\n", encoding="utf-8")
    monkeypatch.chdir(fake_cwd)

    # Success path leaves cwd and sentinel completely untouched
    out_ok = tmp_path / "cwd_ok_out"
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
            str(out_ok),
        ]
    )
    assert rc == 0
    assert Path.cwd().resolve() == fake_cwd.resolve()
    assert sentinel.read_text(encoding="utf-8") == "must_survive\n"
    assert sorted(p.name for p in fake_cwd.iterdir()) == ["sentinel.txt"]

    # Failure path also leaves cwd untouched and cleans staging dir
    out_fail = tmp_path / "cwd_fail_out"
    out_fail.mkdir()

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("injected_cwd_failure")

    monkeypatch.setattr(c5_report, "_pre_publish_hook", _boom)
    with pytest.raises(RuntimeError):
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
                str(out_fail),
            ]
        )
    assert Path.cwd().resolve() == fake_cwd.resolve()
    assert sentinel.read_text(encoding="utf-8") == "must_survive\n"
    assert sorted(p.name for p in fake_cwd.iterdir()) == ["sentinel.txt"]
    assert list(out_fail.iterdir()) == []
    assert not any(
        p.name.startswith(".c5_report_stage_") for p in tmp_path.iterdir()
    )


def test_end_to_end_cli_atomic_publish_and_analysis_lock(
    tmp_path, monkeypatch
):
    """Verify 5-flag CLI publishes 6 files atomically and locks raw digests."""
    m_path, d_path, e_path, j_path = _build_e2e_bundle(tmp_path)

    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    marker = nonempty / "keep.txt"
    marker.write_text("preserve\n", encoding="utf-8")
    with pytest.raises(c5_report.ReportError):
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
    assert [p.name for p in nonempty.iterdir()] == ["keep.txt"]

    reg_file = tmp_path / "not_a_dir"
    reg_file.write_text("file\n", encoding="utf-8")
    with pytest.raises(c5_report.ReportError):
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
                str(reg_file),
            ]
        )

    fail_out = tmp_path / "fail_empty"
    fail_out.mkdir()

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("injected_publish_failure")

    monkeypatch.setattr(c5_report, "_pre_publish_hook", _boom)
    with pytest.raises(RuntimeError):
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
                str(fail_out),
            ]
        )
    assert list(fail_out.iterdir()) == []
    monkeypatch.undo()

    out_dir = tmp_path / "published_out"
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
    expected_six = {
        "dispositions.jsonl",
        "pairs.jsonl",
        "exclusions.jsonl",
        "budget.jsonl",
        "coverage.json",
        "analysis-lock.json",
    }
    assert {p.name for p in out_dir.iterdir()} == expected_six

    lock = json.loads((out_dir / "analysis-lock.json").read_text("utf-8"))
    assert lock["lock_digest_externalized"] is True
    assert "lock_digest" not in lock
    assert "self_sha256" not in lock
    assert "analysis_lock_sha256" not in lock
    assert lock["source_commits"]["bot_source_sha"] == COMMIT_BOT
    assert lock["source_commits"]["manuscript_source_sha"] == COMMIT_MAN
    assert lock["contract_manifest_sha256"] == SHA_A
    assert lock["report_version"] == "report-e2e-v1"
    assert lock["manifest_file_sha256"] == audit_common.sha256_file(m_path)
    assert lock["deliveries_digest"] == audit_common.sha256_file(d_path)
    assert lock["evidence_digest"] == audit_common.sha256_file(e_path)
    assert lock["judgments_digest"] == audit_common.sha256_file(j_path)
    assert len(lock["selected_revisions"]) == 1
    assert set(lock["outputs"].keys()) == expected_six - {"analysis-lock.json"}

    ext_lock_sha = audit_common.sha256_file(out_dir / "analysis-lock.json")
    verified = c5_report.verify_published_outputs(
        out_dir, expected_lock_sha256=ext_lock_sha
    )
    assert verified["analysis_lock_sha256"] == ext_lock_sha

    cov = json.loads((out_dir / "coverage.json").read_text("utf-8"))
    assert cov["denominators"]["planned_cells"] == 4
    assert cov["denominators"]["planned_pairs"] == 2
    assert cov["denominators"]["evidence_eligible_pairs"] == 2
    assert cov["denominators"]["real_eligible_pairs"] == 2
    assert cov["denominators"]["scored_pairs"] == 2
    assert cov["denominators"]["real_scored_pairs"] == 2
    overall_pair = cov["strict_pairs"]["cmp-kw-vs-hyb"]["by_species"][
        "Overall"
    ]
    assert overall_pair["delta"] == pytest.approx(0.5, abs=1e-15)
    assert overall_pair["formal_inference_status"] == "deferred_to_p2b"
    disp_lines = (
        (out_dir / "dispositions.jsonl").read_text("utf-8").splitlines()
    )
    pair_lines = (out_dir / "pairs.jsonl").read_text("utf-8").splitlines()
    bud_lines = (out_dir / "budget.jsonl").read_text("utf-8").splitlines()
    assert len(disp_lines) == 4
    assert len(pair_lines) == 2
    assert len(bud_lines) == 4
    bud_rows = [json.loads(ln) for ln in bud_lines]
    assert all(r["charged"] == 1 for r in bud_rows)
    assert all(r["zero_call_verified"] is False for r in bud_rows)
    assert all(r["witness_verified"] is True for r in bud_rows)

    # Pre-existing empty output_dir ALSO succeeds atomically
    pre_empty = tmp_path / "pre_existing_empty"
    pre_empty.mkdir()
    rc_pre = paired_ablation.main(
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
            str(pre_empty),
        ]
    )
    assert rc_pre == 0
    assert {p.name for p in pre_empty.iterdir()} == expected_six

    # bool-as-int inside evidence JSON rejected fail-closed
    bad_ev = tmp_path / "bad_ev.json"
    ev_data = json.loads(e_path.read_text("utf-8"))
    ev_data["bootstrap_reps"] = True
    bad_ev.write_text(json.dumps(ev_data), encoding="utf-8")
    with pytest.raises(c5_report.ReportError):
        paired_ablation.main(
            [
                "--manifest",
                str(m_path),
                "--deliveries",
                str(d_path),
                "--evidence",
                str(bad_ev),
                "--judgments",
                str(j_path),
                "--output-dir",
                str(tmp_path / "bad_ev_out"),
            ]
        )

    cov_path = out_dir / "coverage.json"
    cov_path.write_bytes(cov_path.read_bytes() + b" ")
    with pytest.raises(c5_report.ReportError):
        c5_report.verify_published_outputs(
            out_dir, expected_lock_sha256=ext_lock_sha
        )

    legacy_path = tmp_path / "legacy_manifest.json"
    legacy_path.write_text(
        json.dumps({"schema_version": 1, "runs": [], "items": []}),
        encoding="utf-8",
    )
    with pytest.raises(c5_report.ReportError) as exc_leg:
        paired_ablation.main(
            [
                "--manifest",
                str(legacy_path),
                "--deliveries",
                str(d_path),
                "--evidence",
                str(e_path),
                "--judgments",
                str(j_path),
                "--output-dir",
                str(tmp_path / "leg_out"),
            ]
        )
    assert exc_leg.value.code == "legacy_format_rejected"

    with pytest.raises(SystemExit) as exc_cli:
        paired_ablation.main(
            ["--runs", str(m_path), "--output-dir", str(tmp_path / "cli_out")]
        )
    assert exc_cli.value.code != 0


# ---------------------------------------------------------------------------
# 5. Closed-schema adversarial tests & sanitized error checks
# ---------------------------------------------------------------------------


def test_closed_schema_adversarial_and_sanitized_errors():
    """Reject bool-as-int, NaN/Inf, unknown keys, local paths, & surrogates."""
    cands = ("chat", "knowledge")

    with pytest.raises(c5_report.ReportError):
        c5_report.evaluate_blind_routing(cands, (), (), repeat_count=True)
    with pytest.raises(c5_report.ReportError):
        c5_report.evaluate_blind_routing(
            cands,
            (
                {
                    "case_id": "c1",
                    "repeat_index": True,
                    "selected_agent": "chat",
                    "schema_valid": True,
                    "actual_dispatched": True,
                },
            ),
            ({"case_id": "c1", "expected_agent": "chat"},),
            repeat_count=1,
        )

    for bad_val in (math.nan, math.inf, -math.inf, True):
        with pytest.raises(c5_report.ReportError):
            c5_report.select_best_baseline(
                "arm-t",
                "Overall",
                {
                    "base-a": (
                        {
                            "scenario_id": "sc-1",
                            "replicate_id": "rep-1",
                            "evaluation_unit": "single_turn",
                            "target_arm_actual_version": "v1",
                            "baseline_score": bad_val,
                            "target_score": 1.0,
                        },
                    )
                },
            )
    with pytest.raises(ValueError):
        paired_ablation.paired_bootstrap_ci([math.nan], seed=1, reps=10)
    with pytest.raises(ValueError):
        paired_ablation.paired_bootstrap_ci([True], seed=1, reps=10)

    canary = "SECRET_CANARY_TOKEN_99123"
    with pytest.raises(c5_report.ReportError) as exc_unk:
        c5_report.evaluate_blind_routing(
            cands,
            (
                {
                    "case_id": "c1",
                    "repeat_index": 1,
                    "selected_agent": "chat",
                    "schema_valid": True,
                    "actual_dispatched": True,
                    canary: "bad",
                },
            ),
            ({"case_id": "c1", "expected_agent": "chat"},),
            repeat_count=1,
        )
    assert canary not in str(exc_unk.value)

    local_home = "/" + "home" + "/alice/secret.json"
    with pytest.raises(c5_report.ReportError) as exc_path:
        c5_report.select_best_baseline(
            "arm-t",
            "Overall",
            {
                "base-a": (
                    {
                        "scenario_id": local_home,
                        "replicate_id": "rep-1",
                        "evaluation_unit": "single_turn",
                        "target_arm_actual_version": "v1",
                        "baseline_score": 0.5,
                        "target_score": 1.0,
                    },
                )
            },
        )
    assert "alice" not in str(exc_path.value)

    with pytest.raises(c5_report.ReportError):
        c5_report.select_best_baseline("arm-\ud800", "Overall", {})

    with pytest.raises(c5_report.ReportError) as exc_amb:
        c5_report.validate_plan_input(
            {
                "schema_version": 1,
                "display_name": "old",
                "runs": [],
                "items": [],
            }
        )
    assert exc_amb.value.code == "legacy_format_rejected"


# ---------------------------------------------------------------------------
# 6. Adversarial Review Remediation Regression Tests (B1-B5, M1-M4, MINOR 1-7)
# ---------------------------------------------------------------------------


def _write_minimal_bot_pack(
    pack_dir: Path,
    plan: c5_plan.Row,
    *,
    batch_id: str = "batch-1",
    observation_id: str = "obs-1",
    batch_revision: int = 1,
    internal_rerank_by_cell: dict[str, str],
    output_tag: str = "rev1",
    contract_manifest_sha256: str = SHA_A,
    prior_manifest_sha256: str | None = None,
    revision_reason: str | None = None,
    revision_evidence_refs: list[str] | None = None,
    changed_cell_ids: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Write a complete, schema-valid Bot pack on disk with witness & atts."""
    pack_dir.mkdir(parents=True, exist_ok=True)
    exp_id = str(plan["experiment_id"])
    proj = c5_plan.project(plan, "bot", batch_id)
    proj_digest = str(proj["projection_digest"])
    arms_by_id = {str(a["arm_id"]): a for a in plan["arms"]}
    scen_by_id = {str(s["scenario_id"]): s for s in plan["scenarios"]}

    scenarios_rows: list[dict[str, Any]] = []
    turns_rows: list[dict[str, Any]] = []
    runs_rows: list[dict[str, Any]] = []
    stages_rows: list[dict[str, Any]] = []
    units_rows: list[dict[str, Any]] = []
    attempts_rows: list[dict[str, Any]] = []
    events_rows: list[dict[str, Any]] = []
    watermarks: list[dict[str, Any]] = []
    wit_streams: list[dict[str, Any]] = []
    wit_sends: list[dict[str, Any]] = []
    obs_disps: list[str] = []
    attestations: list[dict[str, Any]] = []
    zero_cells: list[str] = []

    def _att_base(
        *,
        att_id: str,
        cid: str,
        rid: str,
        sc_id: str,
        subject_kind: str,
        subject_id: str,
        role: str,
        vis_scope: str = "raw_content",
        include_output: bool = False,
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "attestation_id": att_id,
            "custodian_id": "cust-indep-1",
            "source_origin": "independent_custodian",
            "custodian_authorized": True,
            "revoked": False,
            "issued_ts": "2026-12-20T09:50:00.000Z",
            "expires_ts": "2026-12-20T12:00:00.000Z",
            "experiment_id": exp_id,
            "executor_repo": "bot",
            "batch_id": batch_id,
            "observation_id": observation_id,
            "cell_id": cid,
            "run_id": rid,
            "subject_kind": subject_kind,
            "subject_id": subject_id,
            "role": role,
            "visible_scope": vis_scope,
            "verification_method": "authorized_attestation",
            "input_digest": _sha(f"in-{sc_id}"),
            "output_digest": (
                _sha(f"out-{cid}-{output_tag}") if include_output else None
            ),
            "presentation_digest": (
                _sha(f"pres-{cid}-{output_tag}") if include_output else None
            ),
            **extra,
        }

    batch_cells = sorted(
        (
            c
            for c in plan["cells"]
            if str(c["batch_id"]) == batch_id
            and str(c["executor_repo"]) == "bot"
        ),
        key=lambda c: str(c["cell_id"]),
    )
    for cell in batch_cells:
        cid = str(cell["cell_id"])
        arm = arms_by_id[str(cell["arm_id"])]
        sc = scen_by_id[str(cell["scenario_id"])]
        sc_id = str(sc["scenario_id"])
        rid = f"run-{cid}-{output_tag}"
        tid = f"turn-{cid}-1"
        sid = f"stage-{cid}-0"
        uid = f"unit-{cid}-0"
        out_dig = _sha(f"out-{cid}-{output_tag}")
        out_ver = "rev-1"
        in_dig = _sha(f"in-{sc_id}")
        irr_eff = internal_rerank_by_cell[cid]
        irr_pol = "on" if irr_eff == "enabled" else "off"
        irr_raw = "applied" if irr_eff == "enabled" else "explicit_off"
        zero_cells.append(cid)
        watermarks.append(
            {
                "cell_id": cid,
                "producer_id": "bot-worker-1",
                "stream_id": f"stream-{cid}",
                "last_seq": 1,
            }
        )
        wit_streams.append(
            {
                "cell_id": cid,
                "producer_id": "bot-worker-1",
                "stream_id": f"stream-{cid}",
                "last_seq": 1,
            }
        )
        disp_id = f"disp-model-{cid}-{output_tag}"
        obs_disps.append(disp_id)
        wit_sends.append(
            {
                "dispatch_id": disp_id,
                "experiment_id": exp_id,
                "executor_repo": "bot",
                "batch_id": batch_id,
                "cell_id": cid,
                "run_id": rid,
                "turn_id": tid,
                "turn_seq": 1,
                "call_id": f"call-{cid}-1",
                "attempt_no": 1,
                "parent_call_id": None,
                "owner_id": "bot-worker-1",
                "producer_id": "bot-worker-1",
                "stream_id": f"stream-{cid}",
                "seq": 1,
                "egress_boundary": "egress-main",
                "call_category": "model",
                "counts_against_tool_budget": False,
                "dispatch_confirmation": "confirmed_sent",
                "settled": True,
                "outcome": "succeeded",
                "request_digest": _sha(f"req-{cid}-{output_tag}"),
                "response_digest": _sha(f"resp-{cid}-{output_tag}"),
                "ts": "2026-12-20T09:55:00.000Z",
            }
        )
        att_row = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "turn_id": tid,
            "turn_seq": 1,
            "run_id": rid,
            "business_attempt_no": 1,
            "stage_id": sid,
            "stage_order": 0,
            "stage_entry_seq": 1,
            "work_unit_id": uid,
            "unit_index": 0,
            "role_key": "generator",
            "call_id": f"call-{cid}-1",
            "attempt_no": 1,
            "dispatch_id": disp_id,
            "parent_call_id": None,
            "call_category": "model",
            "counts_against_tool_budget": False,
            "dispatch_confirmation": "confirmed_sent",
            "request_digest": _sha(f"req-{cid}-{output_tag}"),
            "response_digest": _sha(f"resp-{cid}-{output_tag}"),
            "requested_model": str(arm["model_profile"]),
            "bound_model": str(arm["model_profile"]),
            "reported_model": str(arm["model_profile"]),
            "deployment_verified_version": f"dep-{arm['model_profile']}",
            "deployment_evidence_digest": _sha(f"dep-{arm['model_profile']}"),
            "model_fallback_reason": None,
            "seed_sent": cell["seed_requested"],
            "seed_verification": "verified",
            "retrieval_mode": "none",
            "retrieval_scope_digest": None,
            "internal_rerank": {
                "applicable": True,
                "policy": irr_pol,
                "raw_status": irr_raw,
                "effective": irr_eff,
                "degraded_reason": None,
            },
            "external_rerank": {
                "applicable": True,
                "policy": "off",
                "raw_status": "explicit_off",
                "effective": "disabled",
                "degraded_reason": None,
            },
            "service_version": "svc-v1",
            "data_snapshot_version": "corpus-v1",
            "generation_params": {
                "temperature": 0.0,
                "top_p": 1.0,
                "frequency_penalty": None,
                "presence_penalty": None,
                "n": 1,
                "max_tokens": 256,
                "reasoning_effort": None,
                "response_format_type": "text",
                "missing_evidence_reasons": [],
            },
            "policy_deviation_codes": [],
            "usage": {
                "tool_attempts_charged": 0,
                "tool_attempts_pending": 0,
                "model_calls": 1,
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "cost_usd": 0.01,
                "duration_ms": 100,
                "has_unknown_usage": False,
            },
            "started_ts": "2026-12-20T09:55:00.000Z",
            "finished_ts": "2026-12-20T09:55:01.000Z",
            "outcome": "succeeded",
            "error_code": None,
            "missing_evidence_reasons": [],
        }
        attempts_rows.append(att_row)
        ev_row = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "subject_kind": "attempt",
            "subject_id": disp_id,
            "run_id": rid,
            "role_key": "generator",
            "producer_id": "bot-worker-1",
            "stream_id": f"stream-{cid}",
            "seq": 1,
            "event_id": f"evt-{cid}-{output_tag}-1",
            "event_ts": "2026-12-20T09:55:00.500Z",
            "recorded_ts": "2026-12-20T09:55:00.600Z",
            "causal_refs": [],
            "event_type": "dispatch_confirmed",
            "reason_code": None,
            "dispatch_id": disp_id,
            "supplement_seq": None,
            "updated_input_digest": None,
            "cache_source_scope": None,
            "count_delta": None,
            "evidence_ref": None,
        }
        events_rows.append(ev_row)
        unit_row = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "turn_id": tid,
            "turn_seq": 1,
            "run_id": rid,
            "business_attempt_no": 1,
            "stage_id": sid,
            "stage_order": 0,
            "stage_entry_seq": 1,
            "work_unit_id": uid,
            "unit_index": 0,
            "unit_status": "succeeded",
            "selected_output_status": "unit_output",
            "substitution_source_unit_id": None,
            "substitution_reason": None,
            "material_digest": _sha(f"mat-{sc_id}"),
            "material_ref": f"matref-{sc_id}",
            "checkpoint_ref": None,
            "missing_evidence_reasons": [],
        }
        units_rows.append(unit_row)
        stage_row = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "turn_id": tid,
            "turn_seq": 1,
            "run_id": rid,
            "business_attempt_no": 1,
            "stage_id": sid,
            "stage_key": "answer",
            "stage_order": 0,
            "stage_entry_seq": 1,
            "upstream_input_source": "initial_turn",
            "upstream_section_digest": None,
            "stage_input_digest": _sha(f"sin-{sc_id}"),
            "stage_output_digest": out_dig,
            "evidence_digest": None,
            "evidence_access_digest": None,
            "prompt_templates": None,
            "prompt_digest": SHA_E,
            "tool_permissions": ["search"],
            "network_access": "none",
            "network_allowlist_digest": None,
            "retry_policy": {"max_attempts": 1, "backoff": "none"},
            "cache_policy": "isolated-v1",
            "dedup_policy": "isolated-v1",
            "cache_identity": f"cache-{cid}",
            "dedup_identity": f"dedup-{cid}",
            "retrieval_policy": "none",
            "internal_rerank_policy": irr_pol,
            "external_rerank_policy": "off",
            "non_target_service_config_digest": None,
            "expected_unit_ids": [uid],
            "expected_units_ref": None,
            "stage_status": "succeeded",
            "aggregation_status": "complete",
            "missing_evidence_reasons": [],
        }
        stages_rows.append(stage_row)
        run_obj: dict[str, Any] = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "turn_id": tid,
            "turn_seq": 1,
            "run_id": rid,
            "run_role": "primary",
            "business_attempt_no": 1,
            "prior_run_id": None,
            "bot_run_id": None,
            "origin": "standalone",
            "submission_id": None,
            "requested_config": str(arm["requested_config"]),
            "workflow_profile": str(arm["workflow_profile"]),
            "workflow_version": "wf-v1",
            "evidence_mode": str(arm["evidence_mode"]),
            "budget_policy": dict(sc["budget_policy"]),
            "randomness_protocol": str(arm["randomness_protocol"]),
            "seed_requested": cell["seed_requested"],
            "observation_mode": "observed",
            "progress_state": "terminal",
            "run_status": "succeeded",
            "output_ref": f"outref-{cid}-{output_tag}",
            "output_revision": 1,
            "output_digest": out_dig,
            "usage": {
                "tool_attempts_charged": 0,
                "tool_attempts_pending": 0,
                "model_calls": 1,
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "cost_usd": 0.01,
                "duration_ms": 100,
                "has_unknown_usage": False,
            },
            "missing_evidence_reasons": [],
            "non_attributable_reasons": [],
            "input_digest": in_dig,
        }
        children = [stage_row, unit_row, att_row, ev_row]
        run_obj["effective_config_digest"] = (
            c5_digests.effective_config_digest(run_obj, children)
        )
        run_obj["run_receipt_digest"] = c5_digests.run_receipt_digest(
            run_obj, children
        )
        runs_rows.append(run_obj)
        turns_rows.append(
            {
                "schema_version": 1,
                "experiment_id": exp_id,
                "cell_id": cid,
                "turn_id": tid,
                "turn_seq": 1,
                "prior_turn_id": None,
                "goal_id": str(sc["initial_goal_id"]),
                "prior_goal_id": None,
                "script_node_id": None,
                "history_digest": _sha(f"hist-{sc_id}"),
                "input_digest": in_dig,
                "supplement_count": 0,
                "latest_input_digest": in_dig,
                "entry_mode": str(arm["entry_mode"]),
                "candidate_set_digest": None,
                "candidate_count": None,
                "c8_intent_ref": None,
                "selected_agent": None,
                "params_valid": None,
                "dispatched": True,
                "no_run_reason": None,
                "turn_budget_cap": int(sc["budget_policy"]["turn_tool_cap"]),
                "turn_usage": {
                    "tool_attempts_charged": 0,
                    "tool_attempts_pending": 0,
                    "model_calls": 1,
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "cost_usd": 0.01,
                    "duration_ms": 100,
                    "has_unknown_usage": False,
                },
                "delivered_run_id": rid,
                "delivered_output_revision": 1,
                "delivered_output_digest": out_dig,
            }
        )
        scenarios_rows.append(
            {
                "schema_version": 1,
                "experiment_id": exp_id,
                "cell_id": cid,
                "scenario_id": sc_id,
                "question_id": str(sc["question_id"]),
                "replicate_id": str(cell["replicate_id"]),
                "arm_id": str(cell["arm_id"]),
                "input_source_stratum": str(sc["input_source_stratum"]),
                "execution_mode": str(arm["execution_mode"]),
                "entry_mode": str(arm["entry_mode"]),
                "initial_goal_id": str(sc["initial_goal_id"]),
                "initial_goal_digest": str(sc["initial_goal_digest"]),
                "script_digest": None,
                "budget_policy": dict(sc["budget_policy"]),
                "progress_state": "terminal",
                "terminal_status": "succeeded",
                "stop_or_unrun_reason": None,
                "usage": {
                    "tool_attempts_charged": 0,
                    "tool_attempts_pending": 0,
                    "model_calls": 1,
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "cost_usd": 0.01,
                    "duration_ms": 100,
                    "has_unknown_usage": False,
                },
                "budget_violation": False,
                "shared_evidence_refs": [],
            }
        )
        attestations.extend(
            [
                _att_base(
                    att_id=f"att-dep-{cid}-{output_tag}",
                    cid=cid,
                    rid=rid,
                    sc_id=sc_id,
                    subject_kind="deployment",
                    subject_id=disp_id,
                    role="generator",
                    extra={
                        "dispatch_id": disp_id,
                        "deployment_verified_version": (
                            f"dep-{arm['model_profile']}"
                        ),
                        "deployment_evidence_digest": _sha(
                            f"dep-{arm['model_profile']}"
                        ),
                        "service_version": "svc-v1",
                        "data_snapshot_version": "corpus-v1",
                    },
                ),
                _att_base(
                    att_id=f"att-seed-{cid}-{output_tag}",
                    cid=cid,
                    rid=rid,
                    sc_id=sc_id,
                    subject_kind="seed",
                    subject_id=disp_id,
                    role="generator",
                    extra={
                        "dispatch_id": disp_id,
                        "seed_verified": True,
                        "seed_sent": cell["seed_requested"],
                    },
                ),
                _att_base(
                    att_id=f"att-rr-{cid}-{output_tag}",
                    cid=cid,
                    rid=rid,
                    sc_id=sc_id,
                    subject_kind="rerank",
                    subject_id=disp_id,
                    role="generator",
                    extra={"dispatch_id": disp_id, "rerank_verified": True},
                ),
                _att_base(
                    att_id=f"att-iso-{cid}-{output_tag}",
                    cid=cid,
                    rid=rid,
                    sc_id=sc_id,
                    subject_kind="isolation",
                    subject_id=rid,
                    role="generator",
                    extra={"isolation_verified": True},
                ),
                _att_base(
                    att_id=f"att-mat-{cid}-{output_tag}",
                    cid=cid,
                    rid=rid,
                    sc_id=sc_id,
                    subject_kind="material",
                    subject_id=uid,
                    role="generator",
                    extra={
                        "work_unit_id": uid,
                        "stage_id": sid,
                        "material_digest": _sha(f"mat-{sc_id}"),
                    },
                ),
                _att_base(
                    att_id=f"att-out-{cid}-{output_tag}",
                    cid=cid,
                    rid=rid,
                    sc_id=sc_id,
                    subject_kind="output",
                    subject_id=rid,
                    role="generator",
                    include_output=True,
                    extra={
                        "output_version": out_ver,
                        "output_revision": 1,
                        "observation_verified": True,
                    },
                ),
            ]
        )

    files_map = {
        "scenarios.jsonl": scenarios_rows,
        "turns.jsonl": turns_rows,
        "runs.jsonl": runs_rows,
        "stages.jsonl": stages_rows,
        "work_units.jsonl": units_rows,
        "attempts.jsonl": attempts_rows,
        "events.jsonl": events_rows,
    }
    file_entries: list[dict[str, Any]] = []
    for fname in c5_reader.PACK_JSONL_FILES:
        data = c5_digests.canonical_jsonl_bytes(files_map[fname])
        (pack_dir / fname).write_bytes(data)
        file_entries.append(
            {
                "path": fname,
                "row_count": len(files_map[fname]),
                "byte_length": len(data),
                "sha256": audit_common.sha256_bytes(data),
            }
        )

    witness = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "executor_repo": "bot",
        "batch_id": batch_id,
        "observation_id": observation_id,
        "witness_ref": f"wit-bot-{batch_id}-{output_tag}",
        "custodian_id": "cust-witness-1",
        "source_origin": "independent_egress_custodian",
        "self_signed": False,
        "derived_from_exporter": False,
        "revoked": False,
        "boundary_status": "closed",
        "cutoff_ts": TS_CUT,
        "allowed_egress_boundaries": ["egress-main"],
        "observed_dispatches": obs_disps,
        "stream_directory": wit_streams,
        "sends": wit_sends,
        "zero_call_cells": zero_cells,
    }
    wit_manifest_sha = audit_common.canonical_json_digest(witness)
    cell_ids_sorted = [sc["cell_id"] for sc in scenarios_rows]
    wm_sorted = sorted(
        watermarks,
        key=lambda w: (w["cell_id"], w["producer_id"], w["stream_id"]),
    )
    manifest = {
        "schema_version": 1,
        "contract_name": "bot-run-config",
        "contract_manifest_sha256": contract_manifest_sha256,
        "producer_commit": COMMIT_BOT,
        "experiment_id": exp_id,
        "executor_repo": "bot",
        "plan_digest": str(plan["plan_digest"]),
        "projection_digest": proj_digest,
        "observation_id": observation_id,
        "batch_id": batch_id,
        "batch_revision": batch_revision,
        "prior_manifest_sha256": prior_manifest_sha256,
        "prior_observation_manifest_sha256": None,
        "revision_reason": revision_reason,
        "revision_evidence_refs": list(revision_evidence_refs or []),
        "changed_cell_ids": sorted(changed_cell_ids or []),
        "cutoff_ts": TS_CUT,
        "exported_ts": (
            TS_EXP if batch_revision == 1 else "2026-12-20T10:15:00.000Z"
        ),
        "witness_ref": witness["witness_ref"],
        "witness_manifest_sha256": wit_manifest_sha,
        "stream_watermarks": wm_sorted,
        "assigned_cell_set_digest": c5_digests.assigned_cell_set_digest(
            cell_ids_sorted
        ),
        "assigned_cell_count": len(cell_ids_sorted),
        "files": file_entries,
    }
    manifest_bytes = audit_common.canonical_json_bytes(manifest) + b"\n"
    (pack_dir / "manifest.json").write_bytes(manifest_bytes)
    man_raw_sha = audit_common.sha256_bytes(manifest_bytes)

    registration = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "batch_id": batch_id,
        "observation_id": observation_id,
        "batch_revision": batch_revision,
        "manifest_sha256": man_raw_sha,
    }
    return registration, witness, attestations


def test_b1_budget_jsonl_real_ledger_and_witness_verification():
    """B1: budget.jsonl preserves real counts & witness_verified, no fake 0."""
    scenarios = [
        _make_scenario(f"sc-{i}", f"q-{i}", turn_cap=4, scen_cap=4)
        for i in range(1, 6)
    ]
    arms = [_make_arm("arm-b")]
    cells = [
        _make_cell_spec("c-charged", "sc-1", "arm-b", batch_id="batch-1"),
        _make_cell_spec("c-over", "sc-2", "arm-b", batch_id="batch-1"),
        _make_cell_spec("c-pending", "sc-3", "arm-b", batch_id="batch-1"),
        _make_cell_spec("c-zero-ok", "sc-4", "arm-b", batch_id="batch-1"),
        _make_cell_spec("c-unwit-viol", "sc-5", "arm-b", batch_id="batch-2"),
    ]
    plan = c5_plan.freeze_plan(
        {
            "schema_version": 1,
            "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
            "experiment_id": "exp-b1-01",
            "plan_version": "plan-v1",
            "batches": ["batch-1", "batch-2"],
            "arms": arms,
            "scenarios": scenarios,
            "cells": cells,
            "comparisons": [],
            "retry_and_output_rules": {
                "max_business_attempts": 1,
                "canonical_output_role": "primary",
                "allow_unplanned_rerun": False,
            },
            "evaluation_protocol": {
                "protocol_version": "eval-v1",
                "evaluation_form": "single_answer",
                "scorer_version": "scorer-v1",
                "blinding_version": "blind-v1",
            },
            "stopping_rules": {
                "halt_on_drift": True,
                "halt_on_budget_unknown": True,
                "max_consecutive_infra_failures": 2,
            },
        }
    )
    d1 = _make_delivery(
        plan,
        batch_id="batch-1",
        witness_verified=True,
        cell_overrides={
            "c-charged": {
                "charged": 2,
                "pending": 0,
                "charged_lower_bound": 2,
                "known_failures": 0,
                "zero_call_verified": False,
            },
            "c-over": {
                "budget": "violated",
                "budget_violation": True,
                "charged": 5,
                "pending": 0,
                "charged_lower_bound": 5,
                "known_failures": 0,
                "zero_call_verified": False,
            },
            "c-pending": {
                "budget": "unverified",
                "charged": 1,
                "pending": 2,
                "charged_lower_bound": 3,
                "known_failures": 1,
                "zero_call_verified": False,
            },
            "c-zero-ok": {
                "charged": 0,
                "pending": 0,
                "charged_lower_bound": 0,
                "known_failures": 0,
                "zero_call_verified": True,
            },
        },
    )
    d2 = _make_delivery(
        plan,
        batch_id="batch-2",
        witness_verified=False,
        batch_budget="violated",
        manifest_tag="man-2",
        cell_overrides={
            "c-unwit-viol": {
                "budget": "violated",
                "budget_violation": True,
                "charged": 6,
                "pending": 0,
                "charged_lower_bound": 6,
                "known_failures": 0,
                "zero_call_verified": False,
            },
        },
    )
    audit = c5_inventory.reconcile(plan, (d1, d2), ())

    # Without deliveries/budget_ledgers: MUST NOT fabricate 0 or True
    rep_no_ledger = c5_report.build_report(plan, audit, ())
    b_no = {str(r["cell_id"]): r for r in rep_no_ledger.budget_rows}
    assert b_no["c-charged"]["charged"] is None
    assert b_no["c-charged"]["pending"] is None
    assert b_no["c-charged"]["charged_lower_bound"] is None
    assert b_no["c-charged"]["known_failures"] is None
    assert b_no["c-charged"]["zero_call_verified"] is False
    assert b_no["c-charged"]["witness_verified"] is None
    assert b_no["c-unwit-viol"]["witness_verified"] is None

    # With verified deliveries: preserve exact real counts & witness_verified
    rep_with = c5_report.build_report(
        plan, audit, (), deliveries=(d1, d2)
    )
    b_ok = {str(r["cell_id"]): r for r in rep_with.budget_rows}
    assert b_ok["c-charged"]["charged"] == 2
    assert b_ok["c-charged"]["pending"] == 0
    assert b_ok["c-charged"]["charged_lower_bound"] == 2
    assert b_ok["c-charged"]["zero_call_verified"] is False
    assert b_ok["c-charged"]["witness_verified"] is True

    assert b_ok["c-over"]["budget_violated"] is True
    assert b_ok["c-over"]["charged"] == 5
    assert b_ok["c-over"]["charged_lower_bound"] == 5
    assert b_ok["c-over"]["zero_call_verified"] is False
    assert b_ok["c-over"]["witness_verified"] is True

    assert b_ok["c-pending"]["budget_verified"] is False
    assert b_ok["c-pending"]["charged"] == 1
    assert b_ok["c-pending"]["pending"] == 2
    assert b_ok["c-pending"]["charged_lower_bound"] == 3
    assert b_ok["c-pending"]["known_failures"] == 1
    assert b_ok["c-pending"]["zero_call_verified"] is False

    assert b_ok["c-zero-ok"]["charged"] == 0
    assert b_ok["c-zero-ok"]["pending"] == 0
    assert b_ok["c-zero-ok"]["zero_call_verified"] is True
    assert b_ok["c-zero-ok"]["witness_verified"] is True

    # Unwitnessed budget_violated batch MUST report witness_verified is False!
    assert b_ok["c-unwit-viol"]["budget_violated"] is True
    assert b_ok["c-unwit-viol"]["charged"] == 6
    assert b_ok["c-unwit-viol"]["witness_verified"] is False
    assert b_ok["c-unwit-viol"]["zero_call_verified"] is False


def test_b2_output_dir_empty_cwd_and_path_guards(tmp_path, monkeypatch):
    """B2: empty cwd + Path('')/Path('.')/symlinks/overlap never touch cwd."""
    m_path, d_path, e_path, j_path = _build_e2e_bundle(tmp_path)
    empty_cwd = tmp_path / "empty_cwd"
    empty_cwd.mkdir()
    orig_ino = os.stat(empty_cwd).st_ino
    monkeypatch.chdir(empty_cwd)

    # CLI must reject empty or whitespace --output-dir before Path("") -> "."
    for bad_arg in ("", "   "):
        with pytest.raises(SystemExit) as exc_cli:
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
                    bad_arg,
                ]
            )
        assert exc_cli.value.code != 0
        assert os.stat(empty_cwd).st_ino == orig_ino
        assert list(empty_cwd.iterdir()) == []

    # Direct export_report against Path(""), Path("."), empty_cwd, ancestor
    plan = c5_plan.freeze_plan(json.loads(m_path.read_text("utf-8")))
    del_obj = json.loads(d_path.read_text("utf-8"))
    srevs = c5_revisions.select_revisions(
        plan, tuple(del_obj["registry"]), tuple(del_obj["selection"])
    )
    inv_a = c5_inventory.reconcile_selected(plan, srevs)
    rep = c5_report.build_report(plan, inv_a, ())
    lock_meta = {
        "manifest_file_sha256": audit_common.sha256_file(m_path),
        "source_commits": del_obj["source_commits"],
        "contract_manifest_sha256": SHA_A,
        "selected_revisions": [
            {
                "executor_repo": str(sr["executor_repo"]),
                "batch_id": str(sr["batch_id"]),
                "observation_id": sr["observation_id"],
                "batch_revision": sr["selected_revision"],
                "manifest_sha256": sr["manifest_sha256"],
                "manifest_raw_sha256": sr["manifest_raw_sha256"],
                "prior_manifest_sha256": sr["prior_manifest_sha256"],
                "cutoff_ts": sr["cutoff_ts"],
                "exported_ts": sr["exported_ts"],
                "audit_digest": sr["delivery_audit_digest"],
                "selection_digest": sr["selection_digest"],
            }
            for sr in srevs
        ],
        "deliveries_digest": audit_common.sha256_file(d_path),
        "evidence_digest": audit_common.sha256_file(e_path),
        "material_digests": {},
        "scoring_protocol_version": c5_scoring.SCORING_PROTOCOL_VERSION,
        "scorer_version": "scorer-e2e-v1",
        "judgments_digest": audit_common.sha256_file(j_path),
        "inventory_audit_digest": inv_a.audit_digest,
    }
    for bad_target in (Path(""), Path("."), empty_cwd, tmp_path):
        with pytest.raises(c5_report.ReportError):
            c5_report.export_report(
                rep,
                output_dir=bad_target,
                lock_meta=lock_meta,
                input_paths=(m_path, d_path, e_path, j_path),
            )
        assert os.stat(empty_cwd).st_ino == orig_ino
        assert list(empty_cwd.iterdir()) == []

    # Symlink target, symlink parent, and input-output overlap rejected
    real_empty = tmp_path / "real_empty_target"
    real_empty.mkdir()
    sym_target = tmp_path / "sym_target"
    sym_target.symlink_to(real_empty)
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_empty)
    for bad_out in (sym_target, sym_parent / "child", m_path.parent):
        with pytest.raises(c5_report.ReportError):
            c5_report.export_report(
                rep,
                output_dir=bad_out,
                lock_meta=lock_meta,
                input_paths=(m_path, d_path, e_path, j_path),
            )

    # _safe_remove_stage_dir ignores symlink stage dir and ".." paths
    victim = tmp_path / "victim_dir"
    victim.mkdir()
    (victim / "keep.txt").write_text("ok\n", encoding="utf-8")
    sym_stage = tmp_path / ".c5_report_stage_sym"
    sym_stage.symlink_to(victim)
    c5_report._safe_remove_stage_dir(
        sym_stage, expected_parent=tmp_path, published=False
    )
    assert (victim / "keep.txt").exists()


def test_b3_pack_relpath_multi_revision_witnesses_prior_lock_and_checks(
    tmp_path,
):
    """B3: deferred pack extraction, witness binding, & prior_lock."""
    plan = c5_plan.freeze_plan(
        {
            "schema_version": 1,
            "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
            "experiment_id": "exp-b3-01",
            "plan_version": "plan-v1",
            "batches": ["batch-1"],
            "arms": [
                _make_arm("arm-kw", model_profile="m1", evidence_mode="none"),
                _make_arm("arm-hyb", model_profile="m1", evidence_mode="none"),
            ],
            "scenarios": [_make_scenario("sc-1", "q-1")],
            "cells": [
                _make_cell_spec("c-kw-1", "sc-1", "arm-kw"),
                _make_cell_spec("c-hyb-1", "sc-1", "arm-hyb"),
            ],
            "comparisons": [
                {
                    "comparison_id": "cmp-kw-hyb",
                    "arm_a_id": "arm-kw",
                    "arm_b_id": "arm-hyb",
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
                            "left_cell_id": "c-kw-1",
                            "right_cell_id": "c-hyb-1",
                        }
                    ],
                }
            ],
            "retry_and_output_rules": {
                "max_business_attempts": 1,
                "canonical_output_role": "primary",
                "allow_unplanned_rerun": False,
            },
            "evaluation_protocol": {
                "protocol_version": "eval-v1",
                "evaluation_form": "single_answer",
                "scorer_version": "scorer-v1",
                "blinding_version": "blind-v1",
            },
            "stopping_rules": {
                "halt_on_drift": True,
                "halt_on_budget_unknown": True,
                "max_consecutive_infra_failures": 2,
            },
        }
    )

    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    reg1, wit1, atts1 = _write_minimal_bot_pack(
        in_dir / "pack_r1",
        plan,
        observation_id="obs-1",
        batch_revision=1,
        internal_rerank_by_cell={"c-kw-1": "disabled", "c-hyb-1": "enabled"},
        output_tag="rev1",
    )
    reg_other, wit_other, atts_other = _write_minimal_bot_pack(
        in_dir / "pack_obs2",
        plan,
        observation_id="obs-2",
        batch_revision=1,
        internal_rerank_by_cell={"c-kw-1": "enabled", "c-hyb-1": "enabled"},
        output_tag="obs2",
    )
    reg2, wit2, atts2 = _write_minimal_bot_pack(
        in_dir / "pack_r2",
        plan,
        observation_id="obs-1",
        batch_revision=2,
        internal_rerank_by_cell={"c-kw-1": "enabled", "c-hyb-1": "enabled"},
        output_tag="rev2",
        prior_manifest_sha256=reg1["manifest_sha256"],
        revision_reason="re_export_fix",
        revision_evidence_refs=["rev-ev-01"],
        changed_cell_ids=["c-hyb-1", "c-kw-1"],
    )
    m_path = in_dir / "manifest.json"
    d_path = in_dir / "deliveries.json"
    e_path = in_dir / "evidence.json"
    j_path = in_dir / "judgments.json"
    m_path.write_bytes(
        audit_common.canonical_json_bytes(c5_plan.thaw_row(plan)) + b"\n"
    )

    # Register pack_r1 (obs-1) & pack_obs2 (obs-2, listed later); bind
    # witnesses & attestations from --evidence; select obs-1 rev 1 ->
    # extracted facts MUST come strictly from obs-1 (never overwritten)!
    deliveries_r1 = {
        "schema_version": 1,
        "experiment_id": "exp-b3-01",
        "contract_manifest_sha256": SHA_A,
        "source_commits": {
            "bot_source_sha": COMMIT_BOT,
            "manuscript_source_sha": COMMIT_MAN,
        },
        "registry": [
            {
                "pack_relpath": "pack_r1",
                "registration": reg1,
                "witness_ref": wit1["witness_ref"],
            },
            {
                "pack_relpath": "pack_obs2",
                "registration": reg_other,
                "witness_ref": wit_other["witness_ref"],
            },
        ],
        "selection": [
            {
                "executor_repo": "bot",
                "batch_id": "batch-1",
                "observation_id": "obs-1",
                "batch_revision": 1,
                "manifest_sha256": reg1["manifest_sha256"],
            }
        ],
    }
    evidence_r1 = {
        "schema_version": 1,
        "experiment_id": "exp-b3-01",
        "witnesses": [wit1, wit_other, wit2],
        "attestations": [*atts1, *atts_other, *atts2],
        "bootstrap_reps": 50,
    }
    judgments_r1 = {
        "schema_version": 1,
        "experiment_id": "exp-b3-01",
        "single_answer": [
            {
                "schema_version": 1,
                "section": "single_answer",
                "record_id": f"srec-{cid}",
                "experiment_id": "exp-b3-01",
                "cell_id": cid,
                "run_id": f"run-{cid}-rev1",
                "output_version": "rev-1",
                "output_digest": _sha(f"out-{cid}-rev1"),
                "evaluation_protocol_version": "eval-v1",
                "rubric_version": "rubric-v1",
                "scorer_kind": "automated",
                "scorer_version": "scorer-v1",
                "status": "scored",
                "score": val,
                "revoked": False,
                "disputed": False,
                "provenance": {
                    "source_verified": True,
                    "verification_method": "raw_recomputed",
                    "custodian_id": "custodian-eval-1",
                    "attestation_digest": _sha(f"att-sc-{cid}"),
                },
            }
            for cid, val in (("c-kw-1", 0.0), ("c-hyb-1", 1.0))
        ],
    }
    d_path.write_bytes(
        audit_common.canonical_json_bytes(deliveries_r1) + b"\n"
    )
    e_path.write_bytes(audit_common.canonical_json_bytes(evidence_r1) + b"\n")
    j_path.write_bytes(audit_common.canonical_json_bytes(judgments_r1) + b"\n")

    out_r1 = tmp_path / "out_r1"
    receipt = c5_report.run_pipeline(
        manifest_path=m_path,
        deliveries_path=d_path,
        evidence_path=e_path,
        judgments_path=j_path,
        output_dir=out_r1,
    )
    pairs = [
        json.loads(ln)
        for ln in (out_r1 / "pairs.jsonl").read_text("utf-8").splitlines()
    ]
    # rev 1 has lexical vs hybrid -> eligible & scored! If rev 2 overwrote
    # facts (hybrid vs hybrid), pair would have been ineligible!
    assert len(pairs) == 1
    assert pairs[0]["evidence_eligible"] is True
    assert pairs[0]["scored"] is True
    assert pairs[0]["left_run_id"] == "run-c-kw-1-rev1"
    assert receipt.analysis_lock_sha256

    # Malformed witness in --evidence MUST be rejected (never ignored)
    bad_ev = tmp_path / "bad_wit_ev.json"
    bad_ev.write_bytes(
        audit_common.canonical_json_bytes(
            {
                "schema_version": 1,
                "experiment_id": "exp-b3-01",
                "witnesses": [{"bad": "witness"}],
            }
        )
        + b"\n"
    )
    with pytest.raises(c5_report.ReportError):
        c5_report.run_pipeline(
            manifest_path=m_path,
            deliveries_path=d_path,
            evidence_path=bad_ev,
            judgments_path=j_path,
            output_dir=tmp_path / "out_bad_wit",
        )

    # Prior lock verification: tampered prior_lock rejected, valid recorded
    assigned_b1 = c5_plan.partition_cells(plan)[("bot", "batch-1")]
    p1 = c5_reader.read_batch(in_dir / "pack_r1", reg1, assigned_b1)
    a1 = c5_audit.audit_batch(p1, wit1, tuple(atts1))
    re1 = c5_revisions.build_registry_entry(
        audit=a1,
        manifest_raw_sha256=p1.raw_manifest_sha256,
        exported_ts=str(p1.manifest["exported_ts"]),
        cutoff_ts=str(p1.manifest["cutoff_ts"]),
    )
    prior_lock = c5_revisions.build_analysis_lock(
        plan,
        (re1,),
        (
            {
                "executor_repo": "bot",
                "batch_id": "batch-1",
                "observation_id": "obs-1",
                "batch_revision": 1,
                "manifest_raw_sha256": reg1["manifest_sha256"],
            },
        ),
        lock_id="lock-r1",
        report_version="report-r1",
    )
    tampered_lock = prior_lock.to_dict()
    tampered_lock["lock_digest"] = SHA_F
    bad_del = dict(deliveries_r1)
    bad_del["prior_lock"] = tampered_lock
    bad_d_path = in_dir / "bad_prior_lock_del.json"
    bad_d_path.write_bytes(audit_common.canonical_json_bytes(bad_del) + b"\n")
    with pytest.raises(c5_report.ReportError) as exc_pl:
        c5_report.run_pipeline(
            manifest_path=m_path,
            deliveries_path=bad_d_path,
            evidence_path=e_path,
            judgments_path=j_path,
            output_dir=tmp_path / "out_bad_prior",
        )
    assert exc_pl.value.code == "lock_digest_mismatch"

    # Valid prior_lock when selecting rev 2 -> records prior_lock_digest +
    # impacted_comparisons in analysis-lock.json
    del_r2 = dict(deliveries_r1)
    del_r2["registry"] = [
        {
            "pack_relpath": "pack_r1",
            "registration": reg1,
            "witness_ref": wit1["witness_ref"],
        },
        {
            "pack_relpath": "pack_r2",
            "registration": reg2,
            "witness_ref": wit2["witness_ref"],
            "prior_manifest_sha256": reg1["manifest_sha256"],
            "revision_reason": "re_export_fix",
            "revision_evidence_refs": ["rev-ev-01"],
            "changed_cell_ids": ["c-hyb-1", "c-kw-1"],
        },
    ]
    del_r2["prior_lock"] = prior_lock.to_dict()
    del_r2["selection"] = [
        {
            "executor_repo": "bot",
            "batch_id": "batch-1",
            "observation_id": "obs-1",
            "batch_revision": 2,
            "manifest_sha256": reg2["manifest_sha256"],
        }
    ]
    d2_path = in_dir / "del_r2.json"
    d2_path.write_bytes(audit_common.canonical_json_bytes(del_r2) + b"\n")
    out_r2 = tmp_path / "out_r2"
    c5_report.run_pipeline(
        manifest_path=m_path,
        deliveries_path=d2_path,
        evidence_path=e_path,
        judgments_path=j_path,
        output_dir=out_r2,
    )
    lock_r2 = json.loads((out_r2 / "analysis-lock.json").read_text("utf-8"))
    assert lock_r2["prior_lock_digest"] == prior_lock.lock_digest
    assert "cmp-kw-hyb" in lock_r2["impacted_comparisons"]

    # Contradictory contract_manifest_sha256 rejected
    bad_csha_del = dict(deliveries_r1)
    bad_csha_del["contract_manifest_sha256"] = SHA_F
    bad_csha_path = in_dir / "bad_csha.json"
    bad_csha_path.write_bytes(
        audit_common.canonical_json_bytes(bad_csha_del) + b"\n"
    )
    with pytest.raises(c5_report.ReportError) as exc_csha:
        c5_report.run_pipeline(
            manifest_path=m_path,
            deliveries_path=bad_csha_path,
            evidence_path=e_path,
            judgments_path=j_path,
            output_dir=tmp_path / "out_bad_csha",
        )
    assert exc_csha.value.code == "contract_manifest_mismatch"

    # evidence.cell_facts contradicting selected inv_audit rejected
    bad_cf_ev = dict(evidence_r1)
    bad_cf_ev["cell_facts"] = {
        "c-kw-1": {
            **_make_fact(plan, "c-kw-1", retrieval_mode="none"),
            "run_id": "run-contradicting-id",
        }
    }
    bad_cf_path = in_dir / "bad_cf.json"
    bad_cf_path.write_bytes(
        audit_common.canonical_json_bytes(bad_cf_ev) + b"\n"
    )
    with pytest.raises(c5_report.ReportError) as exc_cf:
        c5_report.run_pipeline(
            manifest_path=m_path,
            deliveries_path=d_path,
            evidence_path=bad_cf_path,
            judgments_path=j_path,
            output_dir=tmp_path / "out_bad_cf",
        )
    assert exc_cf.value.code == "cell_fact_delivery_mismatch"


def test_b4_pair_gating_staleness_and_conflict_rejection():
    """B4: gate unauth/over-budget/unverified/stale/conflicting er & pv."""
    plan = c5_plan.freeze_plan(
        {
            "schema_version": 1,
            "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
            "experiment_id": "exp-b4-01",
            "plan_version": "plan-v1",
            "batches": ["batch-1"],
            "arms": [_make_arm("arm-a"), _make_arm("arm-b")],
            "scenarios": [
                _make_scenario("sc-1", "q-1"),
                _make_scenario("sc-2", "q-2"),
                _make_scenario("sc-3", "q-3"),
                _make_scenario("sc-4", "q-4"),
            ],
            "cells": [
                _make_cell_spec("c-a-1", "sc-1", "arm-a"),
                _make_cell_spec("c-b-1", "sc-1", "arm-b"),
                _make_cell_spec("c-a-2", "sc-2", "arm-a"),
                _make_cell_spec("c-b-2", "sc-2", "arm-b"),
                _make_cell_spec("c-a-3", "sc-3", "arm-a"),
                _make_cell_spec("c-b-3", "sc-3", "arm-b"),
                _make_cell_spec("c-a-4", "sc-4", "arm-a"),
                _make_cell_spec("c-b-4", "sc-4", "arm-b"),
            ],
            "comparisons": [
                {
                    "comparison_id": "cmp-ab",
                    "arm_a_id": "arm-a",
                    "arm_b_id": "arm-b",
                    "comparison_unit": "single_turn",
                    "target_factor": "retrieval_mode",
                    "allowed_changed_fields": [
                        "retrieval_mode",
                        "retrieval_policy",
                    ],
                    "expected_direction": "upgrade",
                    "applicable_stages": ["answer"],
                    "non_target_constraints": ["model"],
                    "planned_cell_pairs": [
                        {
                            "left_cell_id": f"c-a-{i}",
                            "right_cell_id": f"c-b-{i}",
                        }
                        for i in (1, 2, 3, 4)
                    ],
                }
            ],
            "retry_and_output_rules": {
                "max_business_attempts": 1,
                "canonical_output_role": "primary",
                "allow_unplanned_rerun": False,
            },
            "evaluation_protocol": {
                "protocol_version": "eval-v1",
                "evaluation_form": "single_answer",
                "scorer_version": "scorer-v1",
                "blinding_version": "blind-v1",
            },
            "stopping_rules": {
                "halt_on_drift": True,
                "halt_on_budget_unknown": True,
                "max_consecutive_infra_failures": 2,
            },
        }
    )
    deliv = _make_delivery(
        plan,
        cell_overrides={
            # Pair 1: unauthorized execution on left cell
            "c-a-1": {
                "reasons": [
                    c5_audit.make_reason(
                        "unauthorized_execution",
                        "turns[0].dispatched",
                        "cell",
                        "c-a-1",
                    )
                ]
            },
            # Pair 2: budget violated on right cell
            "c-b-2": {"budget": "violated", "budget_violation": True},
            # Pair 3: delivered output_digest differs from stale er/pv
            "c-b-3": {"output_digest": _sha("out-c-b-3-new")},
            # Pair 4: valid cells, but er vs pv conflict + goal None mismatch
            "c-a-4": {"output_digest": None, "terminal_status": "failed"},
        },
    )
    audit = c5_inventory.reconcile(plan, (deliv,), ())

    spec = {
        "schema_version": 1,
        "comparison_id": "cmp-ab",
        "experiment_id": "exp-b4-01",
        "arm_a_id": "arm-a",
        "arm_b_id": "arm-b",
        "comparison_unit": "single_turn",
        "target_factor": "retrieval_mode",
        "allowed_changed_fields": ["retrieval_mode", "retrieval_policy"],
        "expected_direction": "upgrade",
        "applicable_stages": ["answer"],
        "non_target_constraints": ["model"],
        "execution_mode": "controlled_experiment",
        "evidence_mode": "matched_retrieval_autonomous",
        "entry_mode": "direct_agent",
        "randomness_protocol": "seed_controlled",
    }

    def _srec(cid: str, score: float) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "section": "single_answer",
            "record_id": f"sr-{cid}",
            "experiment_id": "exp-b4-01",
            "cell_id": cid,
            "run_id": f"run-{cid}",
            "output_version": f"out-{cid}-v1",
            "output_digest": _sha(f"out-{cid}"),
            "evaluation_protocol_version": "eval-v1",
            "rubric_version": "rubric-v1",
            "scorer_kind": "automated",
            "scorer_version": "scorer-v1",
            "status": "scored",
            "score": score,
            "revoked": False,
            "disputed": False,
            "provenance": {
                "source_verified": True,
                "verification_method": "raw_recomputed",
                "custodian_id": "custodian-eval-1",
                "attestation_digest": _sha(f"att-{cid}"),
            },
        }

    verdicts: list[Any] = []
    # Pairs 1, 2, 3: forge optimistic eligible er & pv claiming eligible=True
    for i in (1, 2, 3):
        fl = _make_fact(plan, f"c-a-{i}", retrieval_mode="lexical")
        fr = _make_fact(plan, f"c-b-{i}", retrieval_mode="hybrid")
        er = c5_eligibility.compare_facts(spec, fl, fr)
        pv = c5_scoring.attach_verdict(
            {
                "schema_version": 1,
                "eligibility": er,
                "evaluation_form": "single_answer",
                "evaluation_protocol_version": "eval-v1",
                "scorer_version": "scorer-v1",
            },
            (_srec(f"c-a-{i}", 0.0), _srec(f"c-b-{i}", 1.0)),
        )
        verdicts.extend([er, pv])

    # Pair 4: conflicting er (ineligible) vs pv (built from eligible er)
    fl4_ok = _make_fact(plan, "c-a-4", retrieval_mode="lexical")
    fr4_ok = _make_fact(plan, "c-b-4", retrieval_mode="hybrid")
    er4_ok = c5_eligibility.compare_facts(spec, fl4_ok, fr4_ok)
    pv4_ok = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": er4_ok,
            "evaluation_form": "single_answer",
            "evaluation_protocol_version": "eval-v1",
            "scorer_version": "scorer-v1",
        },
        (_srec("c-a-4", 0.0), _srec("c-b-4", 1.0)),
    )
    fl4_bad = _make_fact(
        plan, "c-a-4", retrieval_mode="hybrid"
    )  # same -> ineligible
    er4_bad = c5_eligibility.compare_facts(spec, fl4_bad, fr4_ok)
    # GoalVerdict for c-a-4 has non-None output_digest while delivery has None
    gv_stale_none = _make_goal_verdict(
        plan,
        "c-a-4",
        achieved=True,
        output_digest=_sha("out-c-a-4"),
    )
    verdicts.extend([er4_bad, pv4_ok, gv_stale_none])

    rep = c5_report.build_report(plan, audit, tuple(verdicts))
    by_left = {str(p["left_cell_id"]): p for p in rep.pairs_rows}
    for i in (1, 2, 3, 4):
        row = by_left[f"c-a-{i}"]
        assert row["evidence_eligible"] is False
        assert row["scored"] is False
    assert "unauthorized_execution" in by_left["c-a-1"]["exclusion_codes"]
    assert "budget_violated" in by_left["c-a-2"]["exclusion_codes"]
    assert "stale_verdict_output_mismatch" in by_left["c-a-3"][
        "exclusion_codes"
    ]
    assert "pair_verdict_eligibility_mismatch" in by_left["c-a-4"][
        "exclusion_codes"
    ]
    # One-sided None output_digest in GoalVerdict MUST be caught as stale
    st4 = rep.cell_statuses["c-a-4"]
    assert st4.unknown is True
    assert st4.completed is False
    assert "stale_verdict_output_mismatch" in st4.reason_codes

    # R2-M1: stale or conflicted PairVerdict MUST NOT leak single scores
    for cid_unscored in ("c-b-3", "c-a-4"):
        st_u = rep.cell_statuses[cid_unscored]
        assert st_u.score is None
        assert st_u.unscored is True
        assert st_u.has_valid_zero_score is False


def test_b5_synthetic_isolation_cohorts_pairs_baselines_and_routing():
    """B5: synthetic observations never pollute real rates/deltas/routing."""
    plan = c5_plan.freeze_plan(
        {
            "schema_version": 1,
            "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
            "experiment_id": "exp-b5-01",
            "plan_version": "plan-v1",
            "batches": ["batch-1"],
            "arms": [_make_arm("arm-a"), _make_arm("arm-b")],
            "scenarios": [_make_scenario("sc-1", "q-1")],
            "cells": [
                _make_cell_spec("c-a-1", "sc-1", "arm-a"),
                _make_cell_spec("c-b-1", "sc-1", "arm-b"),
            ],
            "comparisons": [
                {
                    "comparison_id": "cmp-synth",
                    "arm_a_id": "arm-a",
                    "arm_b_id": "arm-b",
                    "comparison_unit": "single_turn",
                    "target_factor": "retrieval_mode",
                    "allowed_changed_fields": [
                        "retrieval_mode",
                        "retrieval_policy",
                    ],
                    "expected_direction": "upgrade",
                    "applicable_stages": ["answer"],
                    "non_target_constraints": ["model"],
                    "planned_cell_pairs": [
                        {"left_cell_id": "c-a-1", "right_cell_id": "c-b-1"}
                    ],
                }
            ],
            "retry_and_output_rules": {
                "max_business_attempts": 1,
                "canonical_output_role": "primary",
                "allow_unplanned_rerun": False,
            },
            "evaluation_protocol": {
                "protocol_version": "eval-v1",
                "evaluation_form": "single_answer",
                "scorer_version": "scorer-v1",
                "blinding_version": "blind-v1",
            },
            "stopping_rules": {
                "halt_on_drift": True,
                "halt_on_budget_unknown": True,
                "max_consecutive_infra_failures": 2,
            },
        }
    )
    deliv = _make_delivery(
        plan,
        cell_overrides={
            "c-a-1": {"observation_mode": "synthetic"},
            "c-b-1": {"observation_mode": "synthetic"},
        },
    )
    audit = c5_inventory.reconcile(plan, (deliv,), ())
    spec = {
        "schema_version": 1,
        "comparison_id": "cmp-synth",
        "experiment_id": "exp-b5-01",
        "arm_a_id": "arm-a",
        "arm_b_id": "arm-b",
        "comparison_unit": "single_turn",
        "target_factor": "retrieval_mode",
        "allowed_changed_fields": ["retrieval_mode", "retrieval_policy"],
        "expected_direction": "upgrade",
        "applicable_stages": ["answer"],
        "non_target_constraints": ["model"],
        "execution_mode": "controlled_experiment",
        "evidence_mode": "matched_retrieval_autonomous",
        "entry_mode": "direct_agent",
        "randomness_protocol": "seed_controlled",
    }
    fl = {
        **_make_fact(plan, "c-a-1", retrieval_mode="lexical"),
        "observation_mode": "synthetic",
        "observation_verified": False,
        "audit_admitted": False,
        "upstream_disposition": "synthetic_only",
    }
    fr = {
        **_make_fact(plan, "c-b-1", retrieval_mode="hybrid"),
        "observation_mode": "synthetic",
        "observation_verified": False,
        "audit_admitted": False,
        "upstream_disposition": "synthetic_only",
    }
    er = c5_eligibility.compare_facts(spec, fl, fr)
    assert er.eligible is True and er.real_eligible is False
    pv = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": er,
            "evaluation_form": "single_answer",
            "evaluation_protocol_version": "eval-v1",
            "scorer_version": "scorer-v1",
        },
        (
            {
                "schema_version": 1,
                "section": "single_answer",
                "record_id": "sr-a",
                "experiment_id": "exp-b5-01",
                "cell_id": "c-a-1",
                "run_id": "run-c-a-1",
                "output_version": "out-c-a-1-v1",
                "output_digest": _sha("out-c-a-1"),
                "evaluation_protocol_version": "eval-v1",
                "rubric_version": "rubric-v1",
                "scorer_kind": "automated",
                "scorer_version": "scorer-v1",
                "status": "scored",
                "score": 0.0,
                "revoked": False,
                "disputed": False,
                "provenance": {
                    "source_verified": True,
                    "verification_method": "raw_recomputed",
                    "custodian_id": "custodian-eval-1",
                    "attestation_digest": _sha("att-a"),
                },
            },
            {
                "schema_version": 1,
                "section": "single_answer",
                "record_id": "sr-b",
                "experiment_id": "exp-b5-01",
                "cell_id": "c-b-1",
                "run_id": "run-c-b-1",
                "output_version": "out-c-b-1-v1",
                "output_digest": _sha("out-c-b-1"),
                "evaluation_protocol_version": "eval-v1",
                "rubric_version": "rubric-v1",
                "scorer_kind": "automated",
                "scorer_version": "scorer-v1",
                "status": "scored",
                "score": 1.0,
                "revoked": False,
                "disputed": False,
                "provenance": {
                    "source_verified": True,
                    "verification_method": "raw_recomputed",
                    "custodian_id": "custodian-eval-1",
                    "attestation_digest": _sha("att-b"),
                },
            },
        ),
    )
    gv_a = _make_goal_verdict(
        plan, "c-a-1", achieved=True, observation_mode="synthetic"
    )
    gv_b = _make_goal_verdict(
        plan, "c-b-1", achieved=True, observation_mode="synthetic"
    )
    rep = c5_report.build_report(plan, audit, (er, pv, gv_a, gv_b))

    # Pure synthetic cohort: real denominator == 0, rate None, real_elig == 0
    assert rep.overall.real_eligible == 0
    assert rep.overall.synthetic_count == 2
    assert rep.overall.rate is None
    assert rep.overall.bounds is None
    assert rep.overall.counts == (0, 0, 0)
    assert rep.overall.synthetic_counts == (2, 0, 0)

    # Synthetic pairs MUST NOT pollute primary by_species delta/best_baseline
    ov_sp = rep.strict_pairs["cmp-synth"]["by_species"]["Overall"]
    assert ov_sp["denominator"] == 0
    assert ov_sp["real_denominator"] == 0
    assert ov_sp["rate_a"] is None
    assert ov_sp["rate_b"] is None
    assert ov_sp["delta"] is None
    assert ov_sp["best_baseline"] is None
    assert ov_sp["synthetic_drill"]["denominator"] == 1

    # Blind routing: synthetic observations isolated from official metrics
    cands = ("chat", "knowledge")
    synth_rt = c5_report.evaluate_blind_routing(
        cands,
        (
            {
                "case_id": "s1",
                "repeat_index": 1,
                "selected_agent": "chat",
                "schema_valid": True,
                "actual_dispatched": True,
                "observation_mode": "synthetic",
            },
        ),
        ({"case_id": "s1", "expected_agent": "chat"},),
        repeat_count=1,
    )
    assert synth_rt.real_eligible == 0
    assert synth_rt.synthetic_count == 1
    assert synth_rt.top1_accuracy is None
    assert synth_rt.dispatchable_rate is None
    assert synth_rt.macro_f1 is None
    assert synth_rt.macro["f1"] is None
    assert synth_rt.synthetic_subset["total_cases"] == 1

    mixed_rt = c5_report.evaluate_blind_routing(
        cands,
        (
            {
                "case_id": "r1",
                "repeat_index": 1,
                "selected_agent": "knowledge",
                "schema_valid": True,
                "actual_dispatched": True,
                "observation_mode": "observed",
            },
            {
                "case_id": "s1",
                "repeat_index": 1,
                "selected_agent": "chat",
                "schema_valid": True,
                "actual_dispatched": True,
                "observation_mode": "synthetic",
            },
        ),
        (
            {"case_id": "r1", "expected_agent": "chat"},
            {"case_id": "s1", "expected_agent": "chat"},
        ),
        repeat_count=1,
    )
    assert mixed_rt.real_eligible == 1
    assert mixed_rt.synthetic_count == 1
    # Official top1 must be 0.0 (only r1 counts), NOT 0.5!
    assert mixed_rt.top1_accuracy == 0.0


def test_m1_long_ids_and_zero_scored_candidate_baseline():
    """M1: long valid IDs never crash _req_id; 0-scored baseline kept."""
    plan = c5_plan.freeze_plan(
        {
            "schema_version": 1,
            "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
            "experiment_id": "exp-m1-01",
            "plan_version": "plan-v1",
            "batches": ["batch-1"],
            "arms": [
                _make_arm("base-a"),
                _make_arm("base-b"),
                _make_arm("arm-tgt"),
            ],
            "scenarios": [_make_scenario("sc-1", "q-1")],
            "cells": [
                _make_cell_spec("c-ba-1", "sc-1", "base-a"),
                _make_cell_spec("c-bb-1", "sc-1", "base-b"),
                _make_cell_spec("c-tg-1", "sc-1", "arm-tgt"),
            ],
            "comparisons": [
                {
                    "comparison_id": "cmp-ba-tg",
                    "arm_a_id": "base-a",
                    "arm_b_id": "arm-tgt",
                    "comparison_unit": "single_turn",
                    "target_factor": "retrieval_mode",
                    "allowed_changed_fields": [
                        "retrieval_mode",
                        "retrieval_policy",
                    ],
                    "expected_direction": "upgrade",
                    "applicable_stages": ["answer"],
                    "non_target_constraints": ["model"],
                    "planned_cell_pairs": [
                        {"left_cell_id": "c-ba-1", "right_cell_id": "c-tg-1"}
                    ],
                },
                {
                    "comparison_id": "cmp-bb-tg",
                    "arm_a_id": "base-b",
                    "arm_b_id": "arm-tgt",
                    "comparison_unit": "single_turn",
                    "target_factor": "retrieval_mode",
                    "allowed_changed_fields": [
                        "retrieval_mode",
                        "retrieval_policy",
                    ],
                    "expected_direction": "upgrade",
                    "applicable_stages": ["answer"],
                    "non_target_constraints": ["model"],
                    "planned_cell_pairs": [
                        {"left_cell_id": "c-bb-1", "right_cell_id": "c-tg-1"}
                    ],
                },
            ],
            "retry_and_output_rules": {
                "max_business_attempts": 1,
                "canonical_output_role": "primary",
                "allow_unplanned_rerun": False,
            },
            "evaluation_protocol": {
                "protocol_version": "eval-v1",
                "evaluation_form": "single_answer",
                "scorer_version": "scorer-v1",
                "blinding_version": "blind-v1",
            },
            "stopping_rules": {
                "halt_on_drift": True,
                "halt_on_budget_unknown": True,
                "max_consecutive_infra_failures": 2,
            },
        }
    )
    long_run = "r" * 60
    long_ver = "v" * 60
    deliv = _make_delivery(
        plan,
        cell_overrides={
            "c-tg-1": {"run_id": long_run, "output_version": long_ver},
            "c-bb-1": {"terminal_status": "failed", "output_digest": None},
        },
    )
    audit = c5_inventory.reconcile(plan, (deliv,), ())

    spec_a = {
        "schema_version": 1,
        "comparison_id": "cmp-ba-tg",
        "experiment_id": "exp-m1-01",
        "arm_a_id": "base-a",
        "arm_b_id": "arm-tgt",
        "comparison_unit": "single_turn",
        "target_factor": "retrieval_mode",
        "allowed_changed_fields": ["retrieval_mode", "retrieval_policy"],
        "expected_direction": "upgrade",
        "applicable_stages": ["answer"],
        "non_target_constraints": ["model"],
        "execution_mode": "controlled_experiment",
        "evidence_mode": "matched_retrieval_autonomous",
        "entry_mode": "direct_agent",
        "randomness_protocol": "seed_controlled",
    }
    fl = _make_fact(plan, "c-ba-1", retrieval_mode="lexical")
    fr = {
        **_make_fact(plan, "c-tg-1", retrieval_mode="hybrid"),
        "run_id": long_run,
        "output_version": long_ver,
    }
    er_a = c5_eligibility.compare_facts(spec_a, fl, fr)
    pv_a = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": er_a,
            "evaluation_form": "single_answer",
            "evaluation_protocol_version": "eval-v1",
            "scorer_version": "scorer-v1",
        },
        (
            {
                "schema_version": 1,
                "section": "single_answer",
                "record_id": "sr-ba",
                "experiment_id": "exp-m1-01",
                "cell_id": "c-ba-1",
                "run_id": "run-c-ba-1",
                "output_version": "out-c-ba-1-v1",
                "output_digest": _sha("out-c-ba-1"),
                "evaluation_protocol_version": "eval-v1",
                "rubric_version": "rubric-v1",
                "scorer_kind": "automated",
                "scorer_version": "scorer-v1",
                "status": "scored",
                "score": 0.4,
                "revoked": False,
                "disputed": False,
                "provenance": {
                    "source_verified": True,
                    "verification_method": "raw_recomputed",
                    "custodian_id": "custodian-eval-1",
                    "attestation_digest": _sha("att-ba"),
                },
            },
            {
                "schema_version": 1,
                "section": "single_answer",
                "record_id": "sr-tg",
                "experiment_id": "exp-m1-01",
                "cell_id": "c-tg-1",
                "run_id": long_run,
                "output_version": long_ver,
                "output_digest": _sha("out-c-tg-1"),
                "evaluation_protocol_version": "eval-v1",
                "rubric_version": "rubric-v1",
                "scorer_kind": "automated",
                "scorer_version": "scorer-v1",
                "status": "scored",
                "score": 0.9,
                "revoked": False,
                "disputed": False,
                "provenance": {
                    "source_verified": True,
                    "verification_method": "raw_recomputed",
                    "custodian_id": "custodian-eval-1",
                    "attestation_digest": _sha("att-tg"),
                },
            },
        ),
    )

    # Must NOT crash on long IDs AND must NOT drop 0-scored base-b!
    rep = c5_report.build_report(plan, audit, (er_a, pv_a))
    ov = rep.strict_pairs["cmp-ba-tg"]["by_species"]["Overall"]
    assert ov["denominator"] == 1
    assert ov["best_baseline"] is None


def test_m2_blind_routing_boundaries():
    """M2: schema_valid=None bounds, partial None top-level, auth & rc>1."""
    cands = ("chat", "knowledge")

    # 1. agent_correct=True & schema_valid=None -> dispatchable=None & bounds
    rep_sv = c5_report.evaluate_blind_routing(
        cands,
        (
            {
                "case_id": "c1",
                "repeat_index": 1,
                "selected_agent": "chat",
                "schema_valid": None,
                "actual_dispatched": False,
            },
            {
                "case_id": "c2",
                "repeat_index": 1,
                "selected_agent": "knowledge",
                "schema_valid": True,
                "actual_dispatched": True,
            },
        ),
        (
            {"case_id": "c1", "expected_agent": "chat"},
            {"case_id": "c2", "expected_agent": "knowledge"},
        ),
        repeat_count=1,
    )
    assert rep_sv.top1_accuracy == 1.0
    assert rep_sv.dispatchable_rate is None
    assert rep_sv.dispatchable_bounds == pytest.approx((0.5, 1.0), abs=1e-15)
    assert rep_sv.run_level["dispatchable_rate"] is None

    # 1b. rc=3 with schema_valid=None on 2 of 3 matching repeats -> unknown
    rep_sv3 = c5_report.evaluate_blind_routing(
        cands,
        (
            {
                "case_id": "c1",
                "repeat_index": 1,
                "selected_agent": "chat",
                "schema_valid": True,
                "actual_dispatched": True,
            },
            {
                "case_id": "c1",
                "repeat_index": 2,
                "selected_agent": "chat",
                "schema_valid": None,
                "actual_dispatched": False,
            },
            {
                "case_id": "c1",
                "repeat_index": 3,
                "selected_agent": "chat",
                "schema_valid": None,
                "actual_dispatched": False,
            },
        ),
        ({"case_id": "c1", "expected_agent": "chat"},),
        repeat_count=3,
    )
    assert rep_sv3.cases[0]["dispatchable"] is None
    assert rep_sv3.dispatchable_rate is None
    assert rep_sv3.dispatchable_bounds == pytest.approx((0.0, 1.0), abs=1e-15)

    # 1c. Empty cohort -> top-level definite rates are None
    rep_empty = c5_report.evaluate_blind_routing(cands, (), (), repeat_count=1)
    assert rep_empty.top1_accuracy is None
    assert rep_empty.dispatchable_rate is None
    assert rep_empty.macro["f1"] is None
    assert rep_empty.per_agent["chat"]["f1"] is None
    assert rep_empty.run_level["top1_accuracy"] is None

    # 2. Unlabeled case -> top-level macro/per_agent/run_level definite None
    rep_part = c5_report.evaluate_blind_routing(
        cands,
        (
            {
                "case_id": "c1",
                "repeat_index": 1,
                "selected_agent": "chat",
                "schema_valid": True,
                "actual_dispatched": True,
            },
            {
                "case_id": "c2",
                "repeat_index": 1,
                "selected_agent": "knowledge",
                "schema_valid": True,
                "actual_dispatched": True,
            },
        ),
        (
            {"case_id": "c1", "expected_agent": "chat"},
            {"case_id": "c2", "expected_agent": None},
        ),
        repeat_count=1,
    )
    assert rep_part.macro["f1"] is None
    assert rep_part.per_agent["chat"]["f1"] is None
    assert rep_part.run_level["top1_accuracy"] is None
    assert rep_part.labeled_subset["macro"]["f1"] is not None

    # 3. authorized_dispatch_agents rejects str/bytes/Mapping
    bad_auths: tuple[Any, ...] = ("chat", b"chat", {"chat": True})
    for bad_auth in bad_auths:
        with pytest.raises(c5_report.ReportError):
            c5_report.evaluate_blind_routing(
                cands, (), (), authorized_dispatch_agents=bad_auth
            )

    # 4. rc=3: unlabeled repeat 2 unauthorized detected; uniform status kept
    rep_rc3 = c5_report.evaluate_blind_routing(
        cands,
        (
            {
                "case_id": "u1",
                "repeat_index": 1,
                "selected_agent": "chat",
                "schema_valid": True,
                "actual_dispatched": False,
                "downstream_outcome_status": "not_executed",
            },
            {
                "case_id": "u1",
                "repeat_index": 2,
                "selected_agent": "knowledge",
                "schema_valid": True,
                "actual_dispatched": True,
                "downstream_outcome_status": "verified",
            },
            {
                "case_id": "u1",
                "repeat_index": 3,
                "selected_agent": "chat",
                "schema_valid": True,
                "actual_dispatched": False,
                "downstream_outcome_status": "not_executed",
            },
            {
                "case_id": "l1",
                "repeat_index": 1,
                "selected_agent": "chat",
                "schema_valid": True,
                "actual_dispatched": True,
                "downstream_outcome_status": "verified",
            },
            {
                "case_id": "l1",
                "repeat_index": 2,
                "selected_agent": "chat",
                "schema_valid": True,
                "actual_dispatched": True,
                "downstream_outcome_status": "verified",
            },
            {
                "case_id": "l1",
                "repeat_index": 3,
                "selected_agent": "chat",
                "schema_valid": True,
                "actual_dispatched": True,
                "downstream_outcome_status": "verified",
            },
        ),
        (
            {"case_id": "u1", "expected_agent": None},
            {"case_id": "l1", "expected_agent": "chat"},
        ),
        repeat_count=3,
        authorized_dispatch_agents=("chat",),
    )
    by_c = {str(c["case_id"]): c for c in rep_rc3.cases}
    assert by_c["u1"]["authorization"]["unauthorized_dispatch"] is True
    assert by_c["l1"]["authorization"]["downstream_outcome_status"] == (
        "verified"
    )

    # 5. Mapping labels key mismatch rejected
    with pytest.raises(c5_report.ReportError):
        c5_report.evaluate_blind_routing(
            cands,
            (),
            {"wrong-key": {"case_id": "c1", "expected_agent": "chat"}},
        )


def test_m3_strict_validation_immutable_plan_jsonl_lock_and_unassigned(
    tmp_path,
):
    """M3: sanitized errors, immutable plan fields, JSONL/lock, & owner."""
    m_path, d_path, e_path, j_path = _build_e2e_bundle(tmp_path)
    plan = c5_plan.freeze_plan(json.loads(m_path.read_text("utf-8")))
    del_obj = json.loads(d_path.read_text("utf-8"))
    srevs = c5_revisions.select_revisions(
        plan, tuple(del_obj["registry"]), tuple(del_obj["selection"])
    )
    inv_a = c5_inventory.reconcile_selected(plan, srevs)

    # Non-mapping / bad types raise ReportError (never raw KeyError/TypeError)
    for bad_field, bad_val in (
        ("goal_verdicts", [123]),
        ("pair_verdicts", [{}]),
        ("single_answer", ["bad"]),
        ("joint_blind", [123]),
    ):
        jdg_bad = json.loads(j_path.read_text("utf-8"))
        jdg_bad[bad_field] = bad_val
        p_bad = tmp_path / f"jdg_{bad_field}.json"
        p_bad.write_text(json.dumps(jdg_bad), encoding="utf-8")
        with pytest.raises(c5_report.ReportError):
            c5_report.run_pipeline(
                manifest_path=m_path,
                deliveries_path=d_path,
                evidence_path=e_path,
                judgments_path=p_bad,
                output_dir=tmp_path / f"out_{bad_field}",
            )

    # Immutable plan field overwrite via comparison_specs or pair_envelopes
    ev_imm = json.loads(e_path.read_text("utf-8"))
    ev_imm["comparison_specs"] = {
        "cmp-kw-vs-hyb": {"evidence_mode": "fixed_evidence"}
    }
    p_ev_imm = tmp_path / "ev_imm.json"
    p_ev_imm.write_text(json.dumps(ev_imm), encoding="utf-8")
    with pytest.raises(c5_report.ReportError):
        c5_report.run_pipeline(
            manifest_path=m_path,
            deliveries_path=d_path,
            evidence_path=p_ev_imm,
            judgments_path=j_path,
            output_dir=tmp_path / "out_ev_imm",
        )

    jdg_imm = json.loads(j_path.read_text("utf-8"))
    jdg_imm["pair_envelopes"] = {
        "cmp-kw-vs-hyb": {"evaluation_form": "joint_blind"}
    }
    p_jdg_imm = tmp_path / "jdg_imm.json"
    p_jdg_imm.write_text(json.dumps(jdg_imm), encoding="utf-8")
    with pytest.raises(c5_report.ReportError):
        c5_report.run_pipeline(
            manifest_path=m_path,
            deliveries_path=d_path,
            evidence_path=e_path,
            judgments_path=p_jdg_imm,
            output_dir=tmp_path / "out_jdg_imm",
        )

    # build_report bad cell_facts / single_cell_scores / species_map
    bad_cf: Any = "bad"
    bad_sp: Any = {"sc-1": 123}
    with pytest.raises(c5_report.ReportError):
        c5_report.build_report(plan, inv_a, (), cell_facts=bad_cf)
    with pytest.raises(c5_report.ReportError):
        c5_report.build_report(
            plan, inv_a, (), single_cell_scores={"unplanned-cell": 1.0}
        )
    with pytest.raises(c5_report.ReportError):
        c5_report.build_report(plan, inv_a, (), species_map=bad_sp)

    # verify_published_outputs rejects blank JSONL line, CRLF, missing LF,
    # extra lock key, and report_digest mismatch
    out_ok = tmp_path / "out_m3_ok"
    receipt = c5_report.run_pipeline(
        manifest_path=m_path,
        deliveries_path=d_path,
        evidence_path=e_path,
        judgments_path=j_path,
        output_dir=out_ok,
    )
    assert receipt.analysis_lock_sha256

    def _tamper_and_rehash(
        target_dir: Path, fname: str, content: bytes
    ) -> str:
        (target_dir / fname).write_bytes(content)
        lock = json.loads(
            (target_dir / "analysis-lock.json").read_text("utf-8")
        )
        lock["outputs"][fname]["sha256"] = audit_common.sha256_bytes(content)
        lock["outputs"][fname]["byte_length"] = len(content)
        lb = audit_common.canonical_json_bytes(lock) + b"\n"
        (target_dir / "analysis-lock.json").write_bytes(lb)
        return audit_common.sha256_bytes(lb)

    # Blank line in JSONL
    d_blank = tmp_path / "out_blank"
    c5_report.run_pipeline(
        manifest_path=m_path,
        deliveries_path=d_path,
        evidence_path=e_path,
        judgments_path=j_path,
        output_dir=d_blank,
    )
    raw_disp = (d_blank / "dispositions.jsonl").read_bytes()
    sha_bl = _tamper_and_rehash(
        d_blank, "dispositions.jsonl", raw_disp + b"\n"
    )
    with pytest.raises(c5_report.ReportError):
        c5_report.verify_published_outputs(
            d_blank, expected_lock_sha256=sha_bl
        )

    # CRLF in JSONL
    d_crlf = tmp_path / "out_crlf"
    c5_report.run_pipeline(
        manifest_path=m_path,
        deliveries_path=d_path,
        evidence_path=e_path,
        judgments_path=j_path,
        output_dir=d_crlf,
    )
    sha_cr = _tamper_and_rehash(
        d_crlf,
        "dispositions.jsonl",
        raw_disp.replace(b"\n", b"\r\n"),
    )
    with pytest.raises(c5_report.ReportError):
        c5_report.verify_published_outputs(d_crlf, expected_lock_sha256=sha_cr)

    # Missing trailing LF in JSONL
    d_nolf = tmp_path / "out_nolf"
    c5_report.run_pipeline(
        manifest_path=m_path,
        deliveries_path=d_path,
        evidence_path=e_path,
        judgments_path=j_path,
        output_dir=d_nolf,
    )
    sha_nl = _tamper_and_rehash(
        d_nolf, "dispositions.jsonl", raw_disp.rstrip(b"\n")
    )
    with pytest.raises(c5_report.ReportError):
        c5_report.verify_published_outputs(d_nolf, expected_lock_sha256=sha_nl)

    # Extra key in analysis-lock.json rejected
    d_ext = tmp_path / "out_ext"
    c5_report.run_pipeline(
        manifest_path=m_path,
        deliveries_path=d_path,
        evidence_path=e_path,
        judgments_path=j_path,
        output_dir=d_ext,
    )
    lock_ext = json.loads((d_ext / "analysis-lock.json").read_text("utf-8"))
    lock_ext["rogue_key"] = "x"
    ext_bytes = audit_common.canonical_json_bytes(lock_ext) + b"\n"
    (d_ext / "analysis-lock.json").write_bytes(ext_bytes)
    with pytest.raises(c5_report.ReportError):
        c5_report.verify_published_outputs(
            d_ext, expected_lock_sha256=audit_common.sha256_bytes(ext_bytes)
        )

    # Mismatched report_digest between analysis-lock.json and coverage.json
    d_rmis = tmp_path / "out_rmis"
    c5_report.run_pipeline(
        manifest_path=m_path,
        deliveries_path=d_path,
        evidence_path=e_path,
        judgments_path=j_path,
        output_dir=d_rmis,
    )
    lock_rmis = json.loads((d_rmis / "analysis-lock.json").read_text("utf-8"))
    lock_rmis["report_digest"] = SHA_F
    rmis_bytes = audit_common.canonical_json_bytes(lock_rmis) + b"\n"
    (d_rmis / "analysis-lock.json").write_bytes(rmis_bytes)
    with pytest.raises(c5_report.ReportError):
        c5_report.verify_published_outputs(
            d_rmis, expected_lock_sha256=audit_common.sha256_bytes(rmis_bytes)
        )

    # _validate_lock_meta rejects bad selected_revisions, duplicate partition,
    # and invalid optional report_version
    base_meta = {
        "manifest_file_sha256": audit_common.sha256_file(m_path),
        "source_commits": del_obj["source_commits"],
        "contract_manifest_sha256": SHA_A,
        "selected_revisions": [
            {
                "executor_repo": "bot",
                "batch_id": "batch-1",
                "observation_id": "obs-1",
                "batch_revision": 1,
                "manifest_sha256": SHA_B,
                "manifest_raw_sha256": SHA_B,
                "prior_manifest_sha256": None,
                "cutoff_ts": TS_CUT,
                "exported_ts": TS_EXP,
                "audit_digest": SHA_C,
                "selection_digest": SHA_D,
            }
        ],
        "deliveries_digest": audit_common.sha256_file(d_path),
        "evidence_digest": audit_common.sha256_file(e_path),
        "material_digests": {},
        "scoring_protocol_version": c5_scoring.SCORING_PROTOCOL_VERSION,
        "scorer_version": "scorer-e2e-v1",
        "judgments_digest": audit_common.sha256_file(j_path),
        "inventory_audit_digest": inv_a.audit_digest,
    }
    with pytest.raises(c5_report.ReportError):
        c5_report._validate_lock_meta(
            {**base_meta, "selected_revisions": [{"bad": "rev"}]}
        )
    with pytest.raises(c5_report.ReportError):
        c5_report._validate_lock_meta(
            {
                **base_meta,
                "selected_revisions": [
                    base_meta["selected_revisions"][0],
                    base_meta["selected_revisions"][0],
                ],
            }
        )
    with pytest.raises(c5_report.ReportError):
        c5_report._validate_lock_meta({**base_meta, "report_version": 123})

    # single_cell_scores rejects not_run cell
    deliv_nr = _make_delivery(
        plan, cell_overrides={"c-kw-1": {"progress_state": "not_run"}}
    )
    inv_nr = c5_inventory.reconcile(plan, (deliv_nr,), ())
    with pytest.raises(c5_report.ReportError):
        c5_report.build_report(
            plan, inv_nr, (), single_cell_scores={"c-kw-1": 0.5}
        )

    # unassigned_dispatch_owner downgrades cell budget_status to unverified
    deliv_uo = _make_delivery(plan, batch_id="batch-1")
    deliv_uo["dispatch_ledger"] = {
        "disp-unassigned": {"dispatch_id": "disp-unassigned", "cell_id": None}
    }
    inv_uo = c5_inventory.reconcile(plan, (deliv_uo,), ())
    rep_uo = c5_report.build_report(plan, inv_uo, ())
    assert rep_uo.cell_statuses["c-kw-1"].budget_status == "unverified"
    assert rep_uo.cell_statuses["c-kw-1"].budget_verified is False

    # Unplanned GoalVerdict rejected instead of silently dropped
    other_raw = c5_plan.thaw_row(plan)
    other_raw.pop("plan_digest", None)
    other_raw["cells"] = [_make_cell_spec("c-extra-99", "sc-1", "arm-kw")]
    other_raw["comparisons"] = []
    other_plan = c5_plan.freeze_plan(other_raw)
    gv_unplanned = _make_goal_verdict(other_plan, "c-extra-99", achieved=True)
    with pytest.raises(c5_report.ReportError):
        c5_report.build_report(plan, inv_a, (gv_unplanned,))


def test_m4_joint_blind_end_to_end_pipeline(tmp_path):
    """M4: joint_blind end-to-end 5-flag CLI run publishes verified 6 files."""
    plan = c5_plan.freeze_plan(
        {
            "schema_version": 1,
            "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
            "experiment_id": "exp-jb-01",
            "plan_version": "plan-jb-v1",
            "batches": ["batch-1"],
            "arms": [_make_arm("arm-kw"), _make_arm("arm-hyb")],
            "scenarios": [_make_scenario("sc-1", "q-1")],
            "cells": [
                _make_cell_spec("c-kw-1", "sc-1", "arm-kw"),
                _make_cell_spec("c-hyb-1", "sc-1", "arm-hyb"),
            ],
            "comparisons": [
                {
                    "comparison_id": "cmp-jb",
                    "arm_a_id": "arm-kw",
                    "arm_b_id": "arm-hyb",
                    "comparison_unit": "single_turn",
                    "target_factor": "retrieval_mode",
                    "allowed_changed_fields": [
                        "retrieval_mode",
                        "retrieval_policy",
                    ],
                    "expected_direction": "upgrade",
                    "applicable_stages": ["answer"],
                    "non_target_constraints": ["model"],
                    "planned_cell_pairs": [
                        {"left_cell_id": "c-kw-1", "right_cell_id": "c-hyb-1"}
                    ],
                }
            ],
            "retry_and_output_rules": {
                "max_business_attempts": 1,
                "canonical_output_role": "primary",
                "allow_unplanned_rerun": False,
            },
            "evaluation_protocol": {
                "protocol_version": "eval-jb-v1",
                "evaluation_form": "joint_blind",
                "scorer_version": "scorer-jb-v1",
                "blinding_version": "blind-jb-v1",
            },
            "stopping_rules": {
                "halt_on_drift": True,
                "halt_on_budget_unknown": True,
                "max_consecutive_infra_failures": 2,
            },
        }
    )
    deliv = _make_delivery(plan)
    reg_e = c5_revisions.build_registry_entry(
        audit=deliv, exported_ts=TS_EXP, cutoff_ts=TS_CUT
    )
    in_dir = tmp_path / "jb_in"
    in_dir.mkdir()
    m_p = in_dir / "manifest.json"
    d_p = in_dir / "deliveries.json"
    e_p = in_dir / "evidence.json"
    j_p = in_dir / "judgments.json"
    m_p.write_bytes(
        audit_common.canonical_json_bytes(c5_plan.thaw_row(plan)) + b"\n"
    )
    d_p.write_bytes(
        audit_common.canonical_json_bytes(
            {
                "schema_version": 1,
                "experiment_id": "exp-jb-01",
                "contract_manifest_sha256": SHA_A,
                "source_commits": {
                    "bot_source_sha": COMMIT_BOT,
                    "manuscript_source_sha": COMMIT_MAN,
                },
                "registry": [c5_plan.thaw_row(reg_e)],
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
    e_p.write_bytes(
        audit_common.canonical_json_bytes(
            {
                "schema_version": 1,
                "experiment_id": "exp-jb-01",
                "cell_facts": {
                    "c-kw-1": _make_fact(
                        plan, "c-kw-1", retrieval_mode="lexical"
                    ),
                    "c-hyb-1": _make_fact(
                        plan, "c-hyb-1", retrieval_mode="hybrid"
                    ),
                },
            }
        )
        + b"\n"
    )
    blinding_obj = {
        "blinding_version": "blind-jb-v1",
        "blinding_verified": True,
        "blinding_map_digest": SHA_C,
        "blind_ids": {"left": "B1", "right": "B2"},
        "arm_identity_exposed": False,
    }
    j_p.write_bytes(
        audit_common.canonical_json_bytes(
            {
                "schema_version": 1,
                "experiment_id": "exp-jb-01",
                "pair_envelopes": {
                    "cmp-jb": {
                        "blinding": blinding_obj,
                        "display_order": ["right", "left"],
                    }
                },
                "joint_blind": [
                    {
                        "schema_version": 1,
                        "section": "joint_blind",
                        "record_id": "jrec-1",
                        "experiment_id": "exp-jb-01",
                        "comparison_id": "cmp-jb",
                        "left_cell_id": "c-kw-1",
                        "right_cell_id": "c-hyb-1",
                        "left_run_id": "run-c-kw-1",
                        "right_run_id": "run-c-hyb-1",
                        "left_output_version": "out-c-kw-1-v1",
                        "right_output_version": "out-c-hyb-1-v1",
                        "left_output_digest": _sha("out-c-kw-1"),
                        "right_output_digest": _sha("out-c-hyb-1"),
                        "evaluation_protocol_version": "eval-jb-v1",
                        "rubric_version": "rubric-v1",
                        "scorer_kind": "human",
                        "scorer_version": "scorer-jb-v1",
                        "reviewer_identity_digest": SHA_D,
                        "status": "scored",
                        "displayed_verdict": "display_left_win",
                        "display_order": ["right", "left"],
                        "blinding": blinding_obj,
                        "revoked": False,
                        "disputed": False,
                        "provenance": {
                            "source_verified": True,
                            "verification_method": "authorized_attestation",
                            "custodian_id": "cust-human-1",
                            "attestation_digest": _sha("att-jb-1"),
                        },
                    }
                ],
            }
        )
        + b"\n"
    )
    out_jb = tmp_path / "jb_out"
    rc = paired_ablation.main(
        [
            "--manifest",
            str(m_p),
            "--deliveries",
            str(d_p),
            "--evidence",
            str(e_p),
            "--judgments",
            str(j_p),
            "--output-dir",
            str(out_jb),
        ]
    )
    assert rc == 0
    pairs = [
        json.loads(ln)
        for ln in (out_jb / "pairs.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(pairs) == 1
    assert pairs[0]["scored"] is True
    assert pairs[0]["verdict"] == "right_win"
    assert pairs[0]["outcome_relation"] == "b_better"
    assert pairs[0]["display_order"] == ["right", "left"]


def test_minor_fixes_regression():
    """MINOR 1-7: to_dict parity, tie-break, external_nl2sql, digest, boot."""
    plan = c5_plan.freeze_plan(
        {
            "schema_version": 1,
            "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
            "experiment_id": "exp-minor-01",
            "plan_version": "plan-v1",
            "batches": ["batch-1"],
            "arms": [
                _make_arm("arm-e2e", intervention_scope="full_workflow"),
                _make_arm(
                    "arm-nl2sql",
                    intervention_scope="external_nl2sql",
                    evidence_mode="none",
                ),
            ],
            "scenarios": [_make_scenario("sc-1", "q-1")],
            "cells": [
                _make_cell_spec("c-e2e", "sc-1", "arm-e2e"),
                _make_cell_spec("c-nl2", "sc-1", "arm-nl2sql"),
            ],
            "comparisons": [],
            "retry_and_output_rules": {
                "max_business_attempts": 1,
                "canonical_output_role": "primary",
                "allow_unplanned_rerun": False,
            },
            "evaluation_protocol": {
                "protocol_version": "eval-v1",
                "evaluation_form": "single_answer",
                "scorer_version": "scorer-v1",
                "blinding_version": "blind-v1",
            },
            "stopping_rules": {
                "halt_on_drift": True,
                "halt_on_budget_unknown": True,
                "max_consecutive_infra_failures": 2,
            },
        }
    )
    deliv = _make_delivery(plan)
    audit = c5_inventory.reconcile(plan, (deliv,), ())
    rep = c5_report.build_report(plan, audit, ())

    # MINOR 2: Report.to_dict() matches Mapping keys
    assert set(rep.to_dict().keys()) == set(rep.keys())

    # MINOR 5: by_section["end_to_end"] excludes external_nl2sql
    assert rep.by_section["end_to_end"].planned == 1

    # MINOR 6: tampered InventoryAudit.audit_digest rejected
    tampered = dataclasses.replace(audit, audit_digest=SHA_F)
    with pytest.raises(c5_report.ReportError):
        c5_report.build_report(plan, tampered, ())

    # MINOR 3: select_best_baseline tie records tied_baselines & picks min id
    tied = c5_report.select_best_baseline(
        "arm-t",
        "Overall",
        {
            "base-z": (
                {
                    "scenario_id": "sc-1",
                    "replicate_id": "rep-1",
                    "evaluation_unit": "single_turn",
                    "target_arm_actual_version": "v1",
                    "baseline_score": 0.8,
                    "target_score": 0.9,
                },
            ),
            "base-a": (
                {
                    "scenario_id": "sc-1",
                    "replicate_id": "rep-1",
                    "evaluation_unit": "single_turn",
                    "target_arm_actual_version": "v1",
                    "baseline_score": 0.8,
                    "target_score": 0.9,
                },
            ),
        },
    )
    assert tied.best_baseline == "base-a"
    assert tied.tied_baselines == ("base-a", "base-z")

    # MINOR 7: exact zero-variance & non-sequence raises ValueError
    tiny_diffs = [0.0, 1e-13]
    lo, hi = paired_ablation.paired_bootstrap_ci(tiny_diffs, seed=7, reps=200)
    assert lo <= sum(tiny_diffs) / 2.0 <= hi
    bad_diffs: Any = 123
    with pytest.raises(ValueError):
        paired_ablation.paired_bootstrap_ci(bad_diffs)


def test_r2_m1_single_score_gating_and_conflict_rejection():
    """R2-M1: conflicting valid PairVerdict scores raise; mismatched gated."""
    plan = c5_plan.freeze_plan(
        {
            "schema_version": 1,
            "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
            "experiment_id": "exp-r2m1-01",
            "plan_version": "plan-v1",
            "batches": ["batch-1"],
            "arms": [
                _make_arm("base-a"),
                _make_arm("base-b"),
                _make_arm("arm-tgt"),
            ],
            "scenarios": [_make_scenario("sc-1", "q-1")],
            "cells": [
                _make_cell_spec("c-ba-1", "sc-1", "base-a"),
                _make_cell_spec("c-bb-1", "sc-1", "base-b"),
                _make_cell_spec("c-tg-1", "sc-1", "arm-tgt"),
            ],
            "comparisons": [
                {
                    "comparison_id": "cmp-ba-tg",
                    "arm_a_id": "base-a",
                    "arm_b_id": "arm-tgt",
                    "comparison_unit": "single_turn",
                    "target_factor": "retrieval_mode",
                    "allowed_changed_fields": [
                        "retrieval_mode",
                        "retrieval_policy",
                    ],
                    "expected_direction": "upgrade",
                    "applicable_stages": ["answer"],
                    "non_target_constraints": ["model"],
                    "planned_cell_pairs": [
                        {"left_cell_id": "c-ba-1", "right_cell_id": "c-tg-1"}
                    ],
                },
                {
                    "comparison_id": "cmp-bb-tg",
                    "arm_a_id": "base-b",
                    "arm_b_id": "arm-tgt",
                    "comparison_unit": "single_turn",
                    "target_factor": "retrieval_mode",
                    "allowed_changed_fields": [
                        "retrieval_mode",
                        "retrieval_policy",
                    ],
                    "expected_direction": "upgrade",
                    "applicable_stages": ["answer"],
                    "non_target_constraints": ["model"],
                    "planned_cell_pairs": [
                        {"left_cell_id": "c-bb-1", "right_cell_id": "c-tg-1"}
                    ],
                },
            ],
            "retry_and_output_rules": {
                "max_business_attempts": 1,
                "canonical_output_role": "primary",
                "allow_unplanned_rerun": False,
            },
            "evaluation_protocol": {
                "protocol_version": "eval-v1",
                "evaluation_form": "single_answer",
                "scorer_version": "scorer-v1",
                "blinding_version": "blind-v1",
            },
            "stopping_rules": {
                "halt_on_drift": True,
                "halt_on_budget_unknown": True,
                "max_consecutive_infra_failures": 2,
            },
        }
    )
    deliv = _make_delivery(plan)
    audit = c5_inventory.reconcile(plan, (deliv,), ())

    def _spec_for(cid_c: str, arm_a: str) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "comparison_id": cid_c,
            "experiment_id": "exp-r2m1-01",
            "arm_a_id": arm_a,
            "arm_b_id": "arm-tgt",
            "comparison_unit": "single_turn",
            "target_factor": "retrieval_mode",
            "allowed_changed_fields": ["retrieval_mode", "retrieval_policy"],
            "expected_direction": "upgrade",
            "applicable_stages": ["answer"],
            "non_target_constraints": ["model"],
            "execution_mode": "controlled_experiment",
            "evidence_mode": "matched_retrieval_autonomous",
            "entry_mode": "direct_agent",
            "randomness_protocol": "seed_controlled",
        }

    def _srec(rid: str, cid: str, val: float) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "section": "single_answer",
            "record_id": rid,
            "experiment_id": "exp-r2m1-01",
            "cell_id": cid,
            "run_id": f"run-{cid}",
            "output_version": f"out-{cid}-v1",
            "output_digest": _sha(f"out-{cid}"),
            "evaluation_protocol_version": "eval-v1",
            "rubric_version": "rubric-v1",
            "scorer_kind": "automated",
            "scorer_version": "scorer-v1",
            "status": "scored",
            "score": val,
            "revoked": False,
            "disputed": False,
            "provenance": {
                "source_verified": True,
                "verification_method": "raw_recomputed",
                "custodian_id": "custodian-eval-1",
                "attestation_digest": _sha(f"att-{rid}"),
            },
        }

    fa = _make_fact(plan, "c-ba-1", retrieval_mode="lexical")
    fb = _make_fact(plan, "c-bb-1", retrieval_mode="semantic")
    ft = _make_fact(plan, "c-tg-1", retrieval_mode="hybrid")
    er1 = c5_eligibility.compare_facts(
        _spec_for("cmp-ba-tg", "base-a"), fa, ft
    )
    er2 = c5_eligibility.compare_facts(
        _spec_for("cmp-bb-tg", "base-b"), fb, ft
    )

    pv1 = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": er1,
            "evaluation_form": "single_answer",
            "evaluation_protocol_version": "eval-v1",
            "scorer_version": "scorer-v1",
        },
        (_srec("sr-ba", "c-ba-1", 0.5), _srec("sr-tg-1", "c-tg-1", 0.2)),
    )
    pv2_conflict = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": er2,
            "evaluation_form": "single_answer",
            "evaluation_protocol_version": "eval-v1",
            "scorer_version": "scorer-v1",
        },
        (_srec("sr-bb", "c-bb-1", 0.6), _srec("sr-tg-2", "c-tg-1", 0.9)),
    )
    with pytest.raises(c5_report.ReportError) as exc_conf:
        c5_report.build_report(plan, audit, (er1, pv1, er2, pv2_conflict))
    assert exc_conf.value.code == "conflicting_cell_score"

    # Matching scores across both valid PairVerdicts succeed cleanly
    pv2_same = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": er2,
            "evaluation_form": "single_answer",
            "evaluation_protocol_version": "eval-v1",
            "scorer_version": "scorer-v1",
        },
        (_srec("sr-bb-ok", "c-bb-1", 0.6), _srec("sr-tg-ok", "c-tg-1", 0.2)),
    )
    rep_ok = c5_report.build_report(plan, audit, (er1, pv1, er2, pv2_same))
    assert rep_ok.cell_statuses["c-tg-1"].score == 0.2


def test_r2_m2_goal_verdict_binding_and_goal_cells_immutability(tmp_path):
    """R2-M2: GoalVerdict binding checks + immutable goal_cells protection."""
    m_path, d_path, e_path, j_path = _build_e2e_bundle(tmp_path)
    plan = c5_plan.freeze_plan(json.loads(m_path.read_text("utf-8")))
    del_obj = json.loads(d_path.read_text("utf-8"))
    srevs = c5_revisions.select_revisions(
        plan, tuple(del_obj["registry"]), tuple(del_obj["selection"])
    )
    inv_a = c5_inventory.reconcile_selected(plan, srevs)

    def _custom_gv(
        cid: str,
        *,
        arm_id: str | None = None,
        scenario_id: str | None = None,
        goal_id: str | None = None,
        goal_digest: str | None = None,
        obs_mode: str = "observed",
    ) -> c5_scoring.GoalVerdict:
        cell = next(c for c in plan["cells"] if str(c["cell_id"]) == cid)
        sc = next(
            s
            for s in plan["scenarios"]
            if str(s["scenario_id"]) == cell["scenario_id"]
        )
        gid = goal_id or str(sc["initial_goal_id"])
        gdig = goal_digest or str(sc["initial_goal_digest"])
        gcell = {
            "schema_version": 1,
            "experiment_id": str(plan["experiment_id"]),
            "cell_id": cid,
            "arm_id": arm_id or str(cell["arm_id"]),
            "scenario_id": scenario_id or str(cell["scenario_id"]),
            "goal_id": gid,
            "goal_digest": gdig,
            "completion_rule_version": "goal-rule-v1",
            "completion_rule_digest": SHA_B,
            "progress_state": "terminal",
            "run_status": "succeeded",
            "budget_status": "verified",
            "budget_violation": False,
            "observation_mode": obs_mode,
            "observation_verified": obs_mode == "observed",
            "isolated": False,
            "run_id": f"run-{cid}",
            "output_version": f"out-{cid}-v1",
            "output_digest": _sha(f"out-{cid}"),
        }
        grec = {
            "schema_version": 1,
            "section": "goal",
            "record_id": f"grec-m2-{cid}",
            "experiment_id": str(plan["experiment_id"]),
            "cell_id": cid,
            "goal_id": gid,
            "goal_digest": gdig,
            "completion_rule_version": "goal-rule-v1",
            "completion_rule_digest": SHA_B,
            "run_id": f"run-{cid}",
            "output_version": f"out-{cid}-v1",
            "output_digest": _sha(f"out-{cid}"),
            "status": "final",
            "achieved": True,
            "revoked": False,
            "disputed": False,
            "scorer_kind": "automated",
            "scorer_version": "scorer-e2e-v1",
            "provenance": {
                "source_verified": True,
                "verification_method": "raw_recomputed",
                "custodian_id": "custodian-eval-1",
                "attestation_digest": _sha(f"att-m2-{cid}"),
            },
            "verification_evidence_digest": _sha(f"vev-m2-{cid}"),
        }
        return c5_scoring.judge_goal(gcell, grec)

    # 1. Wrong goal_id, wrong arm_id, wrong scenario_id, wrong obs_mode
    gv_bad_goal = _custom_gv("c-kw-1", goal_id="goal-wrong")
    gv_bad_arm = _custom_gv("c-kw-2", arm_id="arm-hyb")
    gv_bad_sc = _custom_gv("c-hyb-1", scenario_id="sc-2")
    gv_bad_obs = _custom_gv("c-hyb-2", obs_mode="synthetic")
    rep_m2 = c5_report.build_report(
        plan, inv_a, (gv_bad_goal, gv_bad_arm, gv_bad_sc, gv_bad_obs)
    )
    for cid in ("c-kw-1", "c-kw-2", "c-hyb-1", "c-hyb-2"):
        st = rep_m2.cell_statuses[cid]
        assert st.unknown is True
        assert st.completed is False
        assert "stale_verdict_goal_mismatch" in st.reason_codes

    # 2. run_pipeline: goal_cells allows non-immutable metadata only
    jdg_meta = json.loads(j_path.read_text("utf-8"))
    jdg_meta["goal_cells"] = {"c-kw-1": {"script_exited_cleanly": True}}
    p_meta = tmp_path / "jdg_meta.json"
    p_meta.write_text(json.dumps(jdg_meta), encoding="utf-8")
    out_meta = tmp_path / "out_meta"
    c5_report.run_pipeline(
        manifest_path=m_path,
        deliveries_path=d_path,
        evidence_path=e_path,
        judgments_path=p_meta,
        output_dir=out_meta,
    )
    disps = {
        row["cell_id"]: row
        for row in (
            json.loads(ln)
            for ln in (out_meta / "dispositions.jsonl")
            .read_text("utf-8")
            .splitlines()
        )
    }
    assert disps["c-kw-1"]["script_exited_cleanly"] is True
    assert disps["c-kw-1"]["completed"] is True

    # 3. run_pipeline: goal_cells immutable field override MUST raise
    for bad_key, bad_val in (
        ("budget_status", "unverified"),
        ("goal_id", "forged-goal"),
        ("observation_mode", "synthetic"),
        ("output_digest", SHA_F),
        ("run_id", "run-forged"),
        ("arm_id", "arm-hyb"),
    ):
        jdg_ov = json.loads(j_path.read_text("utf-8"))
        jdg_ov["goal_cells"] = {"c-kw-1": {bad_key: bad_val}}
        p_ov = tmp_path / f"jdg_ov_{bad_key}.json"
        p_ov.write_text(json.dumps(jdg_ov), encoding="utf-8")
        with pytest.raises(c5_report.ReportError) as exc_ov:
            c5_report.run_pipeline(
                manifest_path=m_path,
                deliveries_path=d_path,
                evidence_path=e_path,
                judgments_path=p_ov,
                output_dir=tmp_path / f"out_ov_{bad_key}",
            )
        assert exc_ov.value.code == "immutable_plan_field_override"

    # Unknown extra key in goal_cells rejected
    jdg_ext = json.loads(j_path.read_text("utf-8"))
    jdg_ext["goal_cells"] = {"c-kw-1": {"rogue_extra": 1}}
    p_ext = tmp_path / "jdg_ext.json"
    p_ext.write_text(json.dumps(jdg_ext), encoding="utf-8")
    with pytest.raises(c5_report.ReportError):
        c5_report.run_pipeline(
            manifest_path=m_path,
            deliveries_path=d_path,
            evidence_path=e_path,
            judgments_path=p_ext,
            output_dir=tmp_path / "out_gc_ext",
        )


def test_r2_m3_pack_manifest_revision_metadata_authority(tmp_path):
    """R2-M3: pack.manifest is authoritative for 5 revision fields."""
    plan = c5_plan.freeze_plan(
        {
            "schema_version": 1,
            "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
            "experiment_id": "exp-r2m3-01",
            "plan_version": "plan-v1",
            "batches": ["batch-1"],
            "arms": [
                _make_arm("arm-kw", model_profile="m1", evidence_mode="none"),
                _make_arm("arm-hyb", model_profile="m1", evidence_mode="none"),
            ],
            "scenarios": [_make_scenario("sc-1", "q-1")],
            "cells": [
                _make_cell_spec("c-kw-1", "sc-1", "arm-kw"),
                _make_cell_spec("c-hyb-1", "sc-1", "arm-hyb"),
            ],
            "comparisons": [
                {
                    "comparison_id": "cmp-kw-hyb",
                    "arm_a_id": "arm-kw",
                    "arm_b_id": "arm-hyb",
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
                            "left_cell_id": "c-kw-1",
                            "right_cell_id": "c-hyb-1",
                        }
                    ],
                }
            ],
            "retry_and_output_rules": {
                "max_business_attempts": 1,
                "canonical_output_role": "primary",
                "allow_unplanned_rerun": False,
            },
            "evaluation_protocol": {
                "protocol_version": "eval-v1",
                "evaluation_form": "single_answer",
                "scorer_version": "scorer-v1",
                "blinding_version": "blind-v1",
            },
            "stopping_rules": {
                "halt_on_drift": True,
                "halt_on_budget_unknown": True,
                "max_consecutive_infra_failures": 2,
            },
        }
    )
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    reg1, wit1, atts1 = _write_minimal_bot_pack(
        in_dir / "pack_r1",
        plan,
        observation_id="obs-1",
        batch_revision=1,
        internal_rerank_by_cell={"c-kw-1": "disabled", "c-hyb-1": "enabled"},
        output_tag="rev1",
    )
    reg2, wit2, atts2 = _write_minimal_bot_pack(
        in_dir / "pack_r2",
        plan,
        observation_id="obs-1",
        batch_revision=2,
        internal_rerank_by_cell={"c-kw-1": "disabled", "c-hyb-1": "enabled"},
        output_tag="rev2",
        prior_manifest_sha256=reg1["manifest_sha256"],
        revision_reason="re_export_fix",
        revision_evidence_refs=["rev-ev-01"],
        changed_cell_ids=["c-hyb-1", "c-kw-1"],
    )
    m_path = in_dir / "manifest.json"
    e_path = in_dir / "evidence.json"
    j_path = in_dir / "judgments.json"
    m_path.write_bytes(
        audit_common.canonical_json_bytes(c5_plan.thaw_row(plan)) + b"\n"
    )
    e_path.write_bytes(
        audit_common.canonical_json_bytes(
            {
                "schema_version": 1,
                "experiment_id": "exp-r2m3-01",
                "witnesses": [wit1, wit2],
                "attestations": [*atts1, *atts2],
                "bootstrap_reps": 20,
            }
        )
        + b"\n"
    )
    j_path.write_bytes(
        audit_common.canonical_json_bytes(
            {"schema_version": 1, "experiment_id": "exp-r2m3-01"}
        )
        + b"\n"
    )

    def _run_with_r2_extra(extra: dict[str, Any], out_name: str) -> Path:
        del_p = in_dir / f"del_{out_name}.json"
        del_p.write_bytes(
            audit_common.canonical_json_bytes(
                {
                    "schema_version": 1,
                    "experiment_id": "exp-r2m3-01",
                    "contract_manifest_sha256": SHA_A,
                    "source_commits": {
                        "bot_source_sha": COMMIT_BOT,
                        "manuscript_source_sha": COMMIT_MAN,
                    },
                    "registry": [
                        {
                            "pack_relpath": "pack_r1",
                            "registration": reg1,
                            "witness_ref": wit1["witness_ref"],
                        },
                        {
                            "pack_relpath": "pack_r2",
                            "registration": reg2,
                            "witness_ref": wit2["witness_ref"],
                            **extra,
                        },
                    ],
                    "selection": [
                        {
                            "executor_repo": "bot",
                            "batch_id": "batch-1",
                            "observation_id": "obs-1",
                            "batch_revision": 2,
                            "manifest_sha256": reg2["manifest_sha256"],
                        }
                    ],
                }
            )
            + b"\n"
        )
        out_d = tmp_path / out_name
        c5_report.run_pipeline(
            manifest_path=m_path,
            deliveries_path=del_p,
            evidence_path=e_path,
            judgments_path=j_path,
            output_dir=out_d,
        )
        return out_d

    # 1. Wrapper omits all 5 revision fields -> read authoritatively from pack
    out_from_pack = _run_with_r2_extra({}, "out_from_pack")
    lock_pack = json.loads(
        (out_from_pack / "analysis-lock.json").read_text("utf-8")
    )
    assert (
        lock_pack["selected_revisions"][0]["prior_manifest_sha256"]
        == reg1["manifest_sha256"]
    )

    # 2. Wrapper provides matching values (reordered changed_cell_ids ok)
    _run_with_r2_extra(
        {
            "prior_manifest_sha256": reg1["manifest_sha256"],
            "revision_reason": "re_export_fix",
            "revision_evidence_refs": ["rev-ev-01"],
            "changed_cell_ids": ["c-kw-1", "c-hyb-1"],
        },
        "out_match_order",
    )

    # 3. Wrapper tampers changed_cell_ids or prior_manifest_sha256 -> rejected
    for field, forged in (
        ("changed_cell_ids", ["c-kw-1"]),
        ("prior_manifest_sha256", SHA_F),
        ("revision_reason", "forged_reason"),
        ("revision_evidence_refs", ["rev-ev-99"]),
    ):
        with pytest.raises(c5_report.ReportError) as exc_mm:
            _run_with_r2_extra({field: forged}, f"out_bad_{field}")
        assert exc_mm.value.code == "pack_manifest_mismatch"
        assert exc_mm.value.path == f"deliveries.registry[1].{field}"


def test_r2_m4_blind_routing_unknown_observation_mode_bounds():
    """R2-M4: observation_mode='unknown' never inflates real hits or bounds."""
    cands = ("chat", "knowledge")
    rt_unk = c5_report.evaluate_blind_routing(
        cands,
        (
            {
                "case_id": "u1",
                "repeat_index": 1,
                "selected_agent": "chat",
                "schema_valid": True,
                "actual_dispatched": True,
                "observation_mode": "unknown",
            },
        ),
        ({"case_id": "u1", "expected_agent": "chat"},),
        repeat_count=1,
    )
    assert rt_unk.real_eligible == 0
    assert rt_unk.total_cases == 1
    assert rt_unk.labeled_cases == 0
    assert rt_unk.top1_accuracy is None
    assert rt_unk.dispatchable_rate is None
    assert rt_unk.macro_f1 is None
    assert rt_unk.top1_bounds == (0.0, 1.0)
    assert rt_unk.dispatchable_bounds == (0.0, 1.0)
    assert rt_unk.substitutes["strict_preferred"] == 0
    assert rt_unk.substitutes["unknown"] == 1

    # Mixed: 1 observed hit + 1 unknown-mode hit -> bounds (0.5, 1.0)
    rt_mix = c5_report.evaluate_blind_routing(
        cands,
        (
            {
                "case_id": "o1",
                "repeat_index": 1,
                "selected_agent": "chat",
                "schema_valid": True,
                "actual_dispatched": True,
                "observation_mode": "observed",
            },
            {
                "case_id": "u1",
                "repeat_index": 1,
                "selected_agent": "chat",
                "schema_valid": True,
                "actual_dispatched": True,
                "observation_mode": "unknown",
            },
        ),
        (
            {"case_id": "o1", "expected_agent": "chat"},
            {"case_id": "u1", "expected_agent": "chat"},
        ),
        repeat_count=1,
    )
    assert rt_mix.real_eligible == 1
    assert rt_mix.total_cases == 2
    assert rt_mix.labeled_cases == 1
    assert rt_mix.top1_accuracy is None
    assert rt_mix.top1_bounds == (0.5, 1.0)
    assert rt_mix.dispatchable_bounds == (0.5, 1.0)


def test_r2_minor_witness_trust_goal_records_and_terminal_cell_facts(tmp_path):
    """R2-m1..m3: untrusted witness, bad/dup goal_records, terminal facts."""
    m_path, d_path, e_path, j_path = _build_e2e_bundle(tmp_path)

    # R2-m1: pre-audited delivery with witness_verified=True contradicts
    # untrusted --evidence witness with same witness_ref
    base_wit = {
        "schema_version": 1,
        "experiment_id": "exp-e2e-01",
        "batch_id": "batch-1",
        "executor_repo": "bot",
        "witness_ref": "wit-bot-batch-1",
        "custodian_id": "custodian-1",
        "source_origin": "independent_egress_custodian",
        "cutoff_ts": TS_CUT,
        "boundary_clear": True,
        "boundary_status": "closed",
        "stream_directory": [],
        "observed_dispatches": [],
    }
    for flag_k, flag_v in (
        ("revoked", True),
        ("self_signed", True),
        ("derived_from_exporter", True),
        ("boundary_clear", False),
        ("boundary_status", "open"),
    ):
        ev_w = json.loads(e_path.read_text("utf-8"))
        ev_w["witnesses"] = [{**base_wit, flag_k: flag_v}]
        p_ev_w = tmp_path / f"ev_wit_{flag_k}.json"
        p_ev_w.write_text(json.dumps(ev_w), encoding="utf-8")
        with pytest.raises(c5_report.ReportError) as exc_wt:
            c5_report.run_pipeline(
                manifest_path=m_path,
                deliveries_path=d_path,
                evidence_path=p_ev_w,
                judgments_path=j_path,
                output_dir=tmp_path / f"out_wt_{flag_k}",
            )
        assert exc_wt.value.code == "witness_trust_mismatch"
        assert exc_wt.value.path == "evidence.witnesses"

    # R2-m2: unknown cell_id and duplicate non-invalidated goal_records
    jdg_unk = json.loads(j_path.read_text("utf-8"))
    bad_grec = dict(jdg_unk["goal_records"][0])
    bad_grec["record_id"] = "grec-unplanned"
    bad_grec["cell_id"] = "c-nonexistent"
    jdg_unk["goal_records"].append(bad_grec)
    p_unk = tmp_path / "jdg_unk_grec.json"
    p_unk.write_text(json.dumps(jdg_unk), encoding="utf-8")
    with pytest.raises(c5_report.ReportError) as exc_ug:
        c5_report.run_pipeline(
            manifest_path=m_path,
            deliveries_path=d_path,
            evidence_path=e_path,
            judgments_path=p_unk,
            output_dir=tmp_path / "out_unk_grec",
        )
    assert exc_ug.value.code == "unknown_cell_id"

    jdg_dup = json.loads(j_path.read_text("utf-8"))
    dup_grec = dict(jdg_dup["goal_records"][0])
    dup_grec["record_id"] = "grec-dup-kw-1"
    jdg_dup["goal_records"].append(dup_grec)
    p_dup = tmp_path / "jdg_dup_grec.json"
    p_dup.write_text(json.dumps(jdg_dup), encoding="utf-8")
    with pytest.raises(c5_report.ReportError) as exc_dg:
        c5_report.run_pipeline(
            manifest_path=m_path,
            deliveries_path=d_path,
            evidence_path=e_path,
            judgments_path=p_dup,
            output_dir=tmp_path / "out_dup_grec",
        )
    assert exc_dg.value.code == "duplicate_goal_record"

    # R2-m3: terminal cell fact omitting/nulling output_version or digest
    for mode, field in (
        ("omit", "output_version"),
        ("none", "output_version"),
        ("omit", "output_digest"),
        ("none", "output_digest"),
    ):
        ev_f = json.loads(e_path.read_text("utf-8"))
        if mode == "omit":
            ev_f["cell_facts"]["c-kw-1"].pop(field, None)
        else:
            ev_f["cell_facts"]["c-kw-1"][field] = None
        p_ev_f = tmp_path / f"ev_term_{mode}_{field}.json"
        p_ev_f.write_text(json.dumps(ev_f), encoding="utf-8")
        with pytest.raises(c5_report.ReportError) as exc_tf:
            c5_report.run_pipeline(
                manifest_path=m_path,
                deliveries_path=d_path,
                evidence_path=p_ev_f,
                judgments_path=j_path,
                output_dir=tmp_path / f"out_tf_{mode}_{field}",
            )
        assert exc_tf.value.code == "cell_fact_delivery_mismatch"
