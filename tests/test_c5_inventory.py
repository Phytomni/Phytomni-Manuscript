"""Independent tests for C5 Task 23: cross-batch inventory reconciliation."""

from __future__ import annotations

import copy
import dataclasses
import socket
from typing import Any

import pytest

from scripts import audit_common
from scripts import c5_audit
from scripts import c5_data
from scripts import c5_digests
from scripts import c5_inventory
from scripts import c5_plan
from scripts import c5_reader


SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
SHA_D = "d" * 64
SHA_E = "e" * 64
SHA_F = "f" * 64
SHA_1 = "1" * 64
SHA_2 = "2" * 64
SHA_3 = "3" * 64
SHA_4 = "4" * 64
COMMIT_1 = "1" * 40
EXP_ID = "exp-inv-01"
OBS_ID = "obs-01"
CUTOFF_TS = "2026-12-20T10:05:00.000Z"


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        socket.socket,
        "connect",
        lambda *_: pytest.fail("Unexpected real network socket access"),
    )


# ---------------------------------------------------------------------------
# Deterministic synthetic builders (plan, delivery snapshots, & real Audits)
# ---------------------------------------------------------------------------


def _budget_policy(
    *, turn_cap: int = 2, scenario_cap: int = 3, max_turns: int = 2
) -> dict[str, Any]:
    return {
        "turn_tool_cap": turn_cap,
        "scenario_tool_cap": scenario_cap,
        "max_turns": max_turns,
        "unit": "actual_outbound_attempt",
    }


def _make_arm(
    arm_id: str,
    *,
    label: str,
    model_profile: str = "model-a",
    workflow_profile: str = "wf-chat-v1",
    intervention_scope: str = "full_workflow",
    evidence_mode: str = "fixed_evidence",
) -> dict[str, Any]:
    return {
        "arm_id": arm_id,
        "arm_label_private": label,
        "requested_config": f"cfg-{arm_id}",
        "workflow_profile": workflow_profile,
        "model_profile": model_profile,
        "intervention_scope": intervention_scope,
        "stage_key": None,
        "evidence_mode": evidence_mode,
        "execution_mode": "controlled_experiment",
        "entry_mode": "direct_agent",
        "randomness_protocol": "seed_controlled",
    }


def _make_scenario(
    scenario_id: str,
    *,
    question_id: str = "q-001",
    max_turns: int = 2,
) -> dict[str, Any]:
    return {
        "scenario_id": scenario_id,
        "question_id": question_id,
        "input_source_stratum": "baseline",
        "initial_goal_id": f"goal-{scenario_id}",
        "initial_goal_digest": SHA_1,
        "material_refs": ["mat-01"],
        "script_digest": None,
        "script_rules": None,
        "budget_policy": _budget_policy(max_turns=max_turns),
        "gold": {"answer": "42"},
        "reviewers": ["rev-01"],
    }


def _make_cell(
    cell_id: str,
    *,
    scenario_id: str,
    arm_id: str,
    executor_repo: str,
    batch_id: str = "batch-01",
    replicate_id: str = "rep-1",
    seed_requested: int = 42,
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
        "seed_requested": seed_requested,
    }


def _make_plan(
    *,
    batches: list[str],
    cells: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    scenarios: list[dict[str, Any]] | None = None,
    arms: list[dict[str, Any]] | None = None,
    max_business_attempts: int = 2,
    canonical_output_role: str = "final_answer",
    evaluation_form: str = "single_answer",
    experiment_id: str = EXP_ID,
    plan_version: str = "plan-v1",
) -> c5_plan.Row:
    raw = {
        "schema_version": 1,
        "plan_protocol_version": "c5-plan-v1",
        "experiment_id": experiment_id,
        "plan_version": plan_version,
        "batches": batches,
        "arms": arms
        or [
            _make_arm("arm-a", label="baseline-bot"),
            _make_arm(
                "arm-b",
                label="control-manuscript",
                model_profile="model-b",
                intervention_scope="external_nl2sql",
            ),
        ],
        "scenarios": scenarios or [_make_scenario("sc-01")],
        "cells": cells,
        "comparisons": comparisons,
        "retry_and_output_rules": {
            "max_business_attempts": max_business_attempts,
            "canonical_output_role": canonical_output_role,
            "allow_unplanned_rerun": False,
        },
        "evaluation_protocol": {
            "protocol_version": "eval-v1",
            "evaluation_form": evaluation_form,
            "scorer_version": "scorer-v1",
            "blinding_version": "blind-v1",
        },
        "stopping_rules": {
            "halt_on_drift": True,
            "halt_on_budget_unknown": True,
            "max_consecutive_infra_failures": 3,
        },
    }
    return c5_plan.freeze_plan(raw)


def _make_comparison(
    comparison_id: str,
    pairs: list[tuple[str, str]],
    *,
    arm_a_id: str = "arm-a",
    arm_b_id: str = "arm-b",
) -> dict[str, Any]:
    return {
        "comparison_id": comparison_id,
        "arm_a_id": arm_a_id,
        "arm_b_id": arm_b_id,
        "comparison_unit": "single_turn",
        "target_factor": "model",
        "allowed_changed_fields": ["bound_model"],
        "expected_direction": "two_sided",
        "applicable_stages": [],
        "non_target_constraints": ["same_prompt"],
        "planned_cell_pairs": [
            {"left_cell_id": left, "right_cell_id": right}
            for left, right in pairs
        ],
    }


def _two_executor_plan(
    *, evaluation_form: str = "single_answer"
) -> c5_plan.Row:
    return _make_plan(
        batches=["batch-01"],
        cells=[
            _make_cell(
                "cell-bot",
                scenario_id="sc-01",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
            _make_cell(
                "cell-man",
                scenario_id="sc-01",
                arm_id="arm-b",
                executor_repo="manuscript",
                batch_id="batch-01",
            ),
        ],
        comparisons=[
            _make_comparison("cmp-01", [("cell-bot", "cell-man")]),
        ],
        evaluation_form=evaluation_form,
    )


def _make_run_snap(
    *,
    run_id: str = "run-01",
    business_attempt_no: int = 1,
    run_role: str = "primary",
    prior_run_id: str | None = None,
    turn_id: str | None = "turn-01",
    turn_seq: int | None = 1,
    delivered: bool = True,
    progress_state: str = "terminal",
    run_status: str = "succeeded",
    observation_mode: str = "observed",
    output_digest: str | None = SHA_4,
    output_version: str | None = "rev-1",
    output_role: str | None = "final_answer",
    admitted: bool = True,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "business_attempt_no": business_attempt_no,
        "run_role": run_role,
        "turn_id": turn_id,
        "turn_seq": turn_seq,
        "prior_run_id": prior_run_id,
        "delivered": delivered,
        "output_role": output_role,
        "observation_mode": observation_mode,
        "progress_state": progress_state,
        "run_status": run_status,
        "receipt_digest": SHA_2,
        "config_digest": SHA_3,
        "input_digest": SHA_1,
        "output_digest": output_digest,
        "output_version": output_version,
        "presentation_digest": SHA_F,
        "admitted": admitted,
        "evidence_levels": {
            dim: "authorized_attestation"
            for dim in c5_audit.EVIDENCE_DIMENSIONS
        },
        "reasons": [],
    }


def _make_cell_snap(
    cell_id: str,
    *,
    scenario_id: str = "sc-01",
    question_id: str = "q-001",
    replicate_id: str = "rep-1",
    arm_id: str = "arm-a",
    progress_state: str = "terminal",
    terminal_status: str | None = "succeeded",
    observation_mode: str | None = "observed",
    disposition: str = "admitted_observed",
    admitted: bool = True,
    isolated: bool = False,
    budget: str = "verified",
    runs: list[dict[str, Any]] | None = None,
    reasons: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if progress_state == "not_run":
        terminal_status = None
        observation_mode = None
        disposition = "not_run" if budget == "verified" else "unverified"
        admitted = False
        run_list: list[dict[str, Any]] = [] if runs is None else runs
    else:
        run_list = (
            [_make_run_snap(run_id=f"run-{cell_id}")]
            if runs is None
            else runs
        )
    return {
        "cell_id": cell_id,
        "scenario_id": scenario_id,
        "question_id": question_id,
        "replicate_id": replicate_id,
        "arm_id": arm_id,
        "progress_state": progress_state,
        "terminal_status": terminal_status,
        "observation_mode": observation_mode,
        "disposition": disposition,
        "admitted": admitted,
        "isolated": isolated,
        "budget": budget,
        "budget_violation": budget == "violated",
        "charged": 0 if progress_state == "not_run" else 1,
        "pending": 0,
        "charged_lower_bound": 0 if progress_state == "not_run" else 1,
        "known_failures": 1 if terminal_status == "failed" else 0,
        "zero_call_verified": True if progress_state == "not_run" else None,
        "evidence_levels": {
            dim: (
                "not_applicable"
                if progress_state == "not_run"
                else "authorized_attestation"
            )
            for dim in c5_audit.EVIDENCE_DIMENSIONS
        },
        "runs": run_list,
        "reasons": list(reasons or []),
    }


def _make_delivery(
    plan: c5_plan.Row,
    *,
    executor_repo: str,
    batch_id: str = "batch-01",
    batch_revision: int = 1,
    observation_id: str = OBS_ID,
    cell_snaps: dict[str, dict[str, Any]],
    manifest_sha256: str | None = None,
    projection_digest: str | None = "AUTO",
    contract_manifest_sha256: str | None = None,
    exporter_id: str | None = None,
    exporter_verified: bool = True,
    authority_verified: bool = True,
    identity_verified: bool = True,
    witness_verified: bool = True,
    budget: str = "verified",
    admitted: bool | None = None,
    isolated: bool = False,
    dispatch_ledger: dict[str, dict[str, Any]] | None = None,
    stream_ledger: dict[str, dict[str, Any]] | None = None,
    reasons: list[dict[str, Any]] | None = None,
    plan_digest: str | None = None,
    experiment_id: str | None = None,
) -> dict[str, Any]:
    exp_id = experiment_id or str(plan["experiment_id"])
    p_dig = plan_digest or str(plan["plan_digest"])
    if projection_digest == "AUTO":
        if batch_id in plan["batches"]:
            proj_dig: str | None = str(
                c5_plan.project(plan, executor_repo, batch_id)[
                    "projection_digest"
                ]
            )
        else:
            proj_dig = None
    else:
        proj_dig = projection_digest

    if admitted is None:
        admitted = (
            witness_verified
            and not isolated
            and budget == "verified"
            and bool(cell_snaps)
            and all(c["admitted"] for c in cell_snaps.values())
        )
    receipt_keys: dict[str, dict[str, Any]] = {}
    for cid, snap in sorted(cell_snaps.items()):
        runs = snap["runs"]
        delivered = [r for r in runs if r.get("delivered") is True]
        chosen = (
            delivered[0]
            if len(delivered) == 1
            else (runs[-1] if runs else None)
        )
        m_sha = manifest_sha256 or audit_common.canonical_json_digest(
            {
                "executor_repo": executor_repo,
                "batch_id": batch_id,
                "batch_revision": batch_revision,
                "cells": sorted(cell_snaps.keys()),
                "outputs": [
                    (k, [r.get("output_digest") for r in v["runs"]])
                    for k, v in sorted(cell_snaps.items())
                ],
            }
        )
        rk_body = {
            "experiment_id": exp_id,
            "executor_repo": executor_repo,
            "observation_id": observation_id,
            "batch_id": batch_id,
            "batch_revision": batch_revision,
            "cell_id": cid,
            "run_id": None if chosen is None else chosen["run_id"],
            "manifest_sha256": m_sha,
            "receipt_digest": (
                None if chosen is None else chosen.get("receipt_digest")
            ),
            "config_digest": (
                None
                if chosen is None or executor_repo == "manuscript"
                else chosen.get("config_digest")
            ),
            "input_digest": (
                None if chosen is None else chosen.get("input_digest")
            ),
            "output_digest": (
                None if chosen is None else chosen.get("output_digest")
            ),
            "output_version": (
                None if chosen is None else chosen.get("output_version")
            ),
            "presentation_digest": (
                None if chosen is None else chosen.get("presentation_digest")
            ),
            "witness_ref": f"wit-{executor_repo}-{batch_id}",
        }
        receipt_keys[cid] = {
            **rk_body,
            "receipt_key_digest": audit_common.canonical_json_digest(rk_body),
        }

    m_sha_final = manifest_sha256 or audit_common.canonical_json_digest(
        {
            "executor_repo": executor_repo,
            "batch_id": batch_id,
            "batch_revision": batch_revision,
            "cells": sorted(cell_snaps.keys()),
            "outputs": [
                (k, [r.get("output_digest") for r in v["runs"]])
                for k, v in sorted(cell_snaps.items())
            ],
        }
    )
    snap_out: dict[str, Any] = {
        "schema_version": 1,
        "source_kind": (
            "bot_pack" if executor_repo == "bot" else "manuscript_control"
        ),
        "experiment_id": exp_id,
        "executor_repo": executor_repo,
        "observation_id": observation_id,
        "batch_id": batch_id,
        "batch_revision": batch_revision,
        "plan_digest": p_dig,
        "projection_digest": proj_dig,
        "manifest_sha256": m_sha_final,
        "cutoff_ts": CUTOFF_TS,
        "witness_ref": f"wit-{executor_repo}-{batch_id}",
        "witness_verified": witness_verified,
        "budget": budget,
        "admitted": admitted,
        "isolated": isolated,
        "exporter_verified": exporter_verified,
        "authority_verified": authority_verified,
        "identity_verified": identity_verified,
        "dispositions": cell_snaps,
        "receipt_keys": receipt_keys,
        "reasons": list(reasons or []),
    }
    if contract_manifest_sha256 is not None:
        snap_out["contract_manifest_sha256"] = contract_manifest_sha256
    if exporter_id is not None:
        snap_out["exporter_id"] = exporter_id
    if dispatch_ledger is not None:
        snap_out["dispatch_ledger"] = dispatch_ledger
    if stream_ledger is not None:
        snap_out["stream_ledger"] = stream_ledger
    return snap_out


def _make_score(
    cell_id: str,
    *,
    score: float | int | None = 0.85,
    status: str = "scored",
    experiment_id: str = EXP_ID,
    run_id: str | None = None,
    output_version: str | None = None,
    output_digest: str | None = None,
    scorer_version: str = "scorer-v1",
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "schema_version": 1,
        "evaluation_form": "single_answer",
        "experiment_id": experiment_id,
        "cell_id": cell_id,
        "status": status,
        "score": score,
        "scorer_version": scorer_version,
    }
    if run_id is not None:
        out["run_id"] = run_id
    if output_version is not None:
        out["output_version"] = output_version
    if output_digest is not None:
        out["output_digest"] = output_digest
    return out


def _make_joint_verdict(
    comparison_id: str,
    left_cell_id: str,
    right_cell_id: str,
    *,
    verdict: str | None = "left_win",
    status: str = "scored",
    experiment_id: str = EXP_ID,
    scorer_version: str = "scorer-v1",
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "evaluation_form": "joint_blind",
        "experiment_id": experiment_id,
        "comparison_id": comparison_id,
        "left_cell_id": left_cell_id,
        "right_cell_id": right_cell_id,
        "status": status,
        "verdict": verdict,
        "scorer_version": scorer_version,
    }


def _build_real_bot_audit(
    plan: c5_plan.Row, *, cell_id: str = "cell-bot", batch_id: str = "batch-01"
) -> c5_audit.Audit:
    """Produce a real verified c5_audit.Audit from audit_batch."""
    proj = c5_plan.project(plan, "bot", batch_id)
    exp_id = str(plan["experiment_id"])
    bp = _budget_policy()
    rerank_na = {
        "applicable": False,
        "policy": None,
        "raw_status": None,
        "effective": None,
        "degraded_reason": None,
    }
    usage_tool = {
        "tool_attempts_charged": 1,
        "tool_attempts_pending": 0,
        "model_calls": 0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "cost_usd": 0.0,
        "duration_ms": 50,
        "has_unknown_usage": False,
    }
    usage_model = {
        "tool_attempts_charged": 0,
        "tool_attempts_pending": 0,
        "model_calls": 1,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "cost_usd": 0.01,
        "duration_ms": 100,
        "has_unknown_usage": False,
    }
    usage_1 = {
        "tool_attempts_charged": 1,
        "tool_attempts_pending": 0,
        "model_calls": 1,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "cost_usd": 0.01,
        "duration_ms": 150,
        "has_unknown_usage": False,
    }
    att_model = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "turn_id": "turn-01",
        "turn_seq": 1,
        "run_id": f"run-{cell_id}",
        "business_attempt_no": 1,
        "stage_id": "stage-01",
        "stage_order": 0,
        "stage_entry_seq": 1,
        "work_unit_id": "unit-01",
        "unit_index": 0,
        "role_key": "generator",
        "call_id": "call-00",
        "attempt_no": 1,
        "dispatch_id": f"disp-{cell_id}-00",
        "parent_call_id": None,
        "call_category": "model",
        "counts_against_tool_budget": False,
        "dispatch_confirmation": "confirmed_sent",
        "request_digest": SHA_1,
        "response_digest": SHA_2,
        "requested_model": "model-a",
        "bound_model": "model-a",
        "reported_model": "model-a",
        "deployment_verified_version": "dep-v1",
        "deployment_evidence_digest": SHA_D,
        "model_fallback_reason": None,
        "seed_sent": 42,
        "seed_verification": "verified",
        "retrieval_mode": "none",
        "retrieval_scope_digest": None,
        "internal_rerank": rerank_na,
        "external_rerank": rerank_na,
        "service_version": None,
        "data_snapshot_version": None,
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
        "usage": usage_model,
        "started_ts": "2026-12-20T10:00:00.000Z",
        "finished_ts": "2026-12-20T10:00:00.400Z",
        "outcome": "succeeded",
        "error_code": None,
        "missing_evidence_reasons": [],
    }
    att = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "turn_id": "turn-01",
        "turn_seq": 1,
        "run_id": f"run-{cell_id}",
        "business_attempt_no": 1,
        "stage_id": "stage-01",
        "stage_order": 0,
        "stage_entry_seq": 1,
        "work_unit_id": "unit-01",
        "unit_index": 0,
        "role_key": "tool_runner",
        "call_id": "call-01",
        "attempt_no": 1,
        "dispatch_id": f"disp-{cell_id}-01",
        "parent_call_id": None,
        "call_category": "tool",
        "counts_against_tool_budget": True,
        "dispatch_confirmation": "confirmed_sent",
        "request_digest": SHA_1,
        "response_digest": SHA_2,
        "requested_model": None,
        "bound_model": None,
        "reported_model": None,
        "deployment_verified_version": None,
        "deployment_evidence_digest": None,
        "model_fallback_reason": None,
        "seed_sent": None,
        "seed_verification": "not_applicable",
        "retrieval_mode": "none",
        "retrieval_scope_digest": None,
        "internal_rerank": rerank_na,
        "external_rerank": rerank_na,
        "service_version": None,
        "data_snapshot_version": None,
        "generation_params": None,
        "policy_deviation_codes": [],
        "usage": usage_tool,
        "started_ts": "2026-12-20T10:00:00.500Z",
        "finished_ts": "2026-12-20T10:00:01.000Z",
        "outcome": "succeeded",
        "error_code": None,
        "missing_evidence_reasons": [],
    }
    ev0 = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "subject_kind": "attempt",
        "subject_id": f"disp-{cell_id}-00",
        "run_id": f"run-{cell_id}",
        "role_key": "generator",
        "producer_id": "bot-worker-1",
        "stream_id": "stream-01",
        "seq": 1,
        "event_id": "evt-00",
        "event_ts": "2026-12-20T10:00:00.200Z",
        "recorded_ts": "2026-12-20T10:00:00.300Z",
        "causal_refs": [],
        "event_type": "dispatch_confirmed",
        "reason_code": None,
        "dispatch_id": f"disp-{cell_id}-00",
        "supplement_seq": None,
        "updated_input_digest": None,
        "cache_source_scope": None,
        "count_delta": None,
        "evidence_ref": "wit-bot-01",
    }
    ev = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "subject_kind": "attempt",
        "subject_id": f"disp-{cell_id}-01",
        "run_id": f"run-{cell_id}",
        "role_key": "tool_runner",
        "producer_id": "bot-worker-1",
        "stream_id": "stream-01",
        "seq": 2,
        "event_id": "evt-01",
        "event_ts": "2026-12-20T10:00:00.500Z",
        "recorded_ts": "2026-12-20T10:00:00.600Z",
        "causal_refs": [],
        "event_type": "budget_settled",
        "reason_code": None,
        "dispatch_id": f"disp-{cell_id}-01",
        "supplement_seq": None,
        "updated_input_digest": None,
        "cache_source_scope": None,
        "count_delta": 1,
        "evidence_ref": "wit-bot-01",
    }
    wu = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "turn_id": "turn-01",
        "turn_seq": 1,
        "run_id": f"run-{cell_id}",
        "business_attempt_no": 1,
        "stage_id": "stage-01",
        "stage_order": 0,
        "stage_entry_seq": 1,
        "work_unit_id": "unit-01",
        "unit_index": 0,
        "unit_status": "succeeded",
        "selected_output_status": "unit_output",
        "substitution_source_unit_id": None,
        "substitution_reason": None,
        "material_digest": SHA_3,
        "material_ref": "mat-01",
        "checkpoint_ref": "ckpt-01",
        "missing_evidence_reasons": [],
    }
    stage = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "turn_id": "turn-01",
        "turn_seq": 1,
        "run_id": f"run-{cell_id}",
        "business_attempt_no": 1,
        "stage_id": "stage-01",
        "stage_order": 0,
        "stage_entry_seq": 1,
        "stage_key": "answer",
        "upstream_input_source": "initial_turn",
        "upstream_section_digest": None,
        "stage_input_digest": SHA_1,
        "stage_output_digest": SHA_4,
        "evidence_digest": SHA_3,
        "evidence_access_digest": None,
        "prompt_templates": None,
        "prompt_digest": None,
        "tool_permissions": ["tool-a"],
        "network_access": "none",
        "network_allowlist_digest": None,
        "retry_policy": {"max_attempts": 1, "backoff": "fixed-0s"},
        "cache_policy": "isolated-v1",
        "dedup_policy": "isolated-v1",
        "cache_identity": f"cache-{cell_id}",
        "dedup_identity": f"dedup-{cell_id}",
        "retrieval_policy": None,
        "internal_rerank_policy": None,
        "external_rerank_policy": None,
        "non_target_service_config_digest": None,
        "expected_unit_ids": ["unit-01"],
        "expected_units_ref": None,
        "stage_status": "succeeded",
        "aggregation_status": "complete",
        "missing_evidence_reasons": [],
    }
    run = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "turn_id": "turn-01",
        "turn_seq": 1,
        "run_id": f"run-{cell_id}",
        "run_role": "primary",
        "business_attempt_no": 1,
        "prior_run_id": None,
        "bot_run_id": None,
        "origin": "standalone",
        "submission_id": None,
        "requested_config": "cfg-arm-a",
        "workflow_profile": "wf-chat-v1",
        "workflow_version": "wf-v1",
        "evidence_mode": "fixed_evidence",
        "budget_policy": bp,
        "randomness_protocol": "seed_controlled",
        "seed_requested": 42,
        "observation_mode": "observed",
        "progress_state": "terminal",
        "run_status": "succeeded",
        "output_ref": "out-01",
        "output_revision": 1,
        "output_digest": SHA_4,
        "usage": usage_1,
        "missing_evidence_reasons": [],
        "non_attributable_reasons": [],
        "input_digest": SHA_1,
        "effective_config_digest": SHA_2,
        "run_receipt_digest": SHA_3,
    }
    owned = [stage, wu, att_model, att, ev0, ev]
    run["effective_config_digest"] = c5_digests.effective_config_digest(
        run, owned
    )
    run["run_receipt_digest"] = c5_digests.run_receipt_digest(run, owned)
    turn = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "turn_id": "turn-01",
        "turn_seq": 1,
        "prior_turn_id": None,
        "goal_id": "goal-sc-01",
        "prior_goal_id": None,
        "script_node_id": None,
        "history_digest": SHA_1,
        "input_digest": SHA_1,
        "supplement_count": 0,
        "latest_input_digest": SHA_1,
        "entry_mode": "direct_agent",
        "candidate_set_digest": None,
        "candidate_count": None,
        "c8_intent_ref": None,
        "selected_agent": "chat",
        "params_valid": True,
        "dispatched": True,
        "no_run_reason": None,
        "turn_budget_cap": 2,
        "turn_usage": usage_1,
        "delivered_run_id": f"run-{cell_id}",
        "delivered_output_revision": 1,
        "delivered_output_digest": SHA_4,
    }
    scenario = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "scenario_id": "sc-01",
        "question_id": "q-001",
        "replicate_id": "rep-1",
        "arm_id": "arm-a",
        "input_source_stratum": "baseline",
        "execution_mode": "controlled_experiment",
        "entry_mode": "direct_agent",
        "initial_goal_id": "goal-sc-01",
        "initial_goal_digest": SHA_1,
        "script_digest": None,
        "budget_policy": bp,
        "progress_state": "terminal",
        "terminal_status": "succeeded",
        "stop_or_unrun_reason": None,
        "usage": usage_1,
        "budget_violation": False,
        "shared_evidence_refs": [],
    }
    wit_body = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "executor_repo": "bot",
        "batch_id": batch_id,
        "observation_id": OBS_ID,
        "witness_ref": "wit-bot-01",
        "custodian_id": "cust-egress-01",
        "source_origin": "independent_egress_custodian",
        "issued_ts": "2026-12-20T09:50:00.000Z",
        "expires_ts": "2026-12-20T12:00:00.000Z",
        "cutoff_ts": CUTOFF_TS,
        "boundary_clear": True,
        "boundary_status": "closed",
        "stream_directory": [
            {
                "cell_id": cell_id,
                "producer_id": "bot-worker-1",
                "stream_id": "stream-01",
                "last_seq": 2,
                "registered_before_first_send": True,
                "dynamic": False,
                "closed": True,
            }
        ],
        "observed_dispatches": [f"disp-{cell_id}-00", f"disp-{cell_id}-01"],
        "sends": [
            {
                "schema_version": 1,
                "experiment_id": exp_id,
                "executor_repo": "bot",
                "batch_id": batch_id,
                "cell_id": cell_id,
                "run_id": f"run-{cell_id}",
                "turn_id": "turn-01",
                "turn_seq": 1,
                "call_id": "call-00",
                "attempt_no": 1,
                "dispatch_id": f"disp-{cell_id}-00",
                "call_category": "model",
                "counts_against_tool_budget": False,
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "request_digest": SHA_1,
                "response_digest": SHA_2,
                "producer_id": "bot-worker-1",
                "stream_id": "stream-01",
                "seq": 1,
                "ts": "2026-12-20T10:00:00.200Z",
            },
            {
                "schema_version": 1,
                "experiment_id": exp_id,
                "executor_repo": "bot",
                "batch_id": batch_id,
                "cell_id": cell_id,
                "run_id": f"run-{cell_id}",
                "turn_id": "turn-01",
                "turn_seq": 1,
                "call_id": "call-01",
                "attempt_no": 1,
                "dispatch_id": f"disp-{cell_id}-01",
                "call_category": "tool",
                "counts_against_tool_budget": True,
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "request_digest": SHA_1,
                "response_digest": SHA_2,
                "producer_id": "bot-worker-1",
                "stream_id": "stream-01",
                "seq": 2,
                "ts": "2026-12-20T10:00:00.500Z",
            },
        ],
    }
    wit_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(wit_body) + b"\n"
    )
    witness = {**wit_body, "witness_manifest_sha256": wit_sha}
    tables = {
        "scenarios.jsonl": [scenario],
        "turns.jsonl": [turn],
        "runs.jsonl": [run],
        "stages.jsonl": [stage],
        "work_units.jsonl": [wu],
        "attempts.jsonl": [att_model, att],
        "events.jsonl": [ev0, ev],
    }
    file_entries = []
    for fname in c5_reader.PACK_JSONL_FILES:
        raw = c5_digests.canonical_jsonl_bytes(tables[fname])
        file_entries.append(
            {
                "path": fname,
                "row_count": len(tables[fname]),
                "byte_length": len(raw),
                "sha256": audit_common.sha256_bytes(raw),
            }
        )
    manifest = {
        "schema_version": 1,
        "contract_name": "bot-run-config",
        "contract_manifest_sha256": SHA_A,
        "producer_commit": COMMIT_1,
        "experiment_id": exp_id,
        "executor_repo": "bot",
        "plan_digest": str(plan["plan_digest"]),
        "projection_digest": str(proj["projection_digest"]),
        "observation_id": OBS_ID,
        "batch_id": batch_id,
        "batch_revision": 1,
        "prior_manifest_sha256": None,
        "prior_observation_manifest_sha256": None,
        "revision_reason": None,
        "revision_evidence_refs": [],
        "changed_cell_ids": [],
        "cutoff_ts": CUTOFF_TS,
        "exported_ts": "2026-12-20T10:06:00.000Z",
        "witness_ref": "wit-bot-01",
        "witness_manifest_sha256": wit_sha,
        "stream_watermarks": [
            {
                "cell_id": cell_id,
                "producer_id": "bot-worker-1",
                "stream_id": "stream-01",
                "last_seq": 2,
            }
        ],
        "assigned_cell_set_digest": c5_digests.assigned_cell_set_digest(
            [cell_id]
        ),
        "assigned_cell_count": 1,
        "files": file_entries,
    }
    man_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(manifest) + b"\n"
    )
    pack = c5_reader.Pack(
        manifest=c5_audit.freeze_value(manifest),
        scenarios=(c5_audit.freeze_value(scenario),),
        turns=(c5_audit.freeze_value(turn),),
        runs=(c5_audit.freeze_value(run),),
        stages=(c5_audit.freeze_value(stage),),
        work_units=(c5_audit.freeze_value(wu),),
        attempts=(
            c5_audit.freeze_value(att_model),
            c5_audit.freeze_value(att),
        ),
        events=(c5_audit.freeze_value(ev0), c5_audit.freeze_value(ev)),
        raw_manifest_sha256=man_sha,
    )
    attestation = {
        "schema_version": 1,
        "attestation_id": f"att-{cell_id}-01",
        "custodian_id": "cust-verify-01",
        "source_origin": "authorized_custodian",
        "custodian_authorized": True,
        "revoked": False,
        "issued_ts": "2026-12-20T09:50:00.000Z",
        "expires_ts": "2026-12-20T12:00:00.000Z",
        "experiment_id": exp_id,
        "executor_repo": "bot",
        "batch_id": batch_id,
        "observation_id": OBS_ID,
        "cell_id": cell_id,
        "run_id": f"run-{cell_id}",
        "subject_kind": "run",
        "subject_id": f"run-{cell_id}",
        "role": "auditor",
        "visible_scope": "raw_content",
        "verification_method": "authorized_attestation",
        "input_digest": SHA_1,
        "output_digest": SHA_4,
        "presentation_digest": SHA_F,
        "output_revision": 1,
        "material_digest": SHA_3,
        "evidence_digest": SHA_3,
        "deployment_verified_version": "dep-v1",
        "deployment_evidence_digest": SHA_D,
        "seed_verified": True,
        "seed_sent": 42,
        "isolation_verified": True,
        "observation_verified": True,
    }
    return c5_audit.audit_batch(pack, witness, (attestation,))


def _build_real_control_audit(
    plan: c5_plan.Row, *, cell_id: str = "cell-man", batch_id: str = "batch-01"
) -> c5_audit.Audit:
    """Produce a real verified c5_audit.Audit from audit_control."""
    proj = c5_plan.project(plan, "manuscript", batch_id)
    exp_id = str(plan["experiment_id"])
    cell_in = {
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "scenario_id": "sc-01",
        "question_id": "q-001",
        "replicate_id": "rep-1",
        "arm_id": "arm-b",
        "input_variant": "original",
        "budget_policy": _budget_policy(),
    }
    result_in = {
        "executor_repo": "manuscript",
        "observation_mode": "observed",
        "progress_state": "terminal",
        "terminal_status": "succeeded",
        "stop_or_unrun_reason": None,
        "turn_id": "turn-m-01",
        "turn_seq": 1,
        "run_id": f"run-{cell_id}",
        "business_attempt_no": 1,
        "prior_run_id": None,
        "output_version": "rev-1",
        "output_digest": SHA_4,
        "input_digest": SHA_1,
        "input_variant": "original",
        "service_version": "nl2sql-svc-v1",
        "data_snapshot_version": "snap-2026-12",
        "truncated": False,
        "full_result_verified": True,
        "auth_calls": 0,
        "budget_violation": False,
        "attempts": [
            {
                "call_id": "call-m-01",
                "attempt_no": 1,
                "dispatch_id": f"disp-{cell_id}-01",
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "request_digest": SHA_1,
                "response_digest": SHA_2,
                "started_ts": "2026-12-20T10:00:00.000Z",
                "ended_ts": "2026-12-20T10:00:01.000Z",
                "call_category": "nl2sql",
                "counts_against_tool_budget": True,
            }
        ],
        "streams": [
            {
                "cell_id": cell_id,
                "producer_id": "man-worker-1",
                "stream_id": "stream-m-01",
                "last_seq": 1,
            }
        ],
        "material_refs": [
            {
                "ref_id": "mat-m-01",
                "role": "input_material",
                "sha256": SHA_3,
                "byte_length": 64,
            }
        ],
    }
    sealed = c5_data.record_control(cell_in, result_in)
    row_plain = c5_audit.thaw_value(sealed, "cell")
    controls_bytes = c5_digests.canonical_jsonl_bytes([row_plain])
    wit_body = {
        "schema_version": 1,
        "witness_kind": c5_data.WITNESS_KIND,
        "custodian_id": "cust-man-egress-01",
        "source_origin": "independent_egress_custodian",
        "issued_ts": "2026-12-20T09:50:00.000Z",
        "expires_ts": "2026-12-20T12:00:00.000Z",
        "experiment_id": exp_id,
        "batch_id": batch_id,
        "observation_id": OBS_ID,
        "executor_repo": "manuscript",
        "witness_ref": "wit-man-01",
        "cutoff_ts": CUTOFF_TS,
        "boundary_clear": True,
        "boundary_status": "closed",
        "stream_directory": [
            {
                "cell_id": cell_id,
                "producer_id": "man-worker-1",
                "stream_id": "stream-m-01",
                "last_seq": 1,
                "registered_before_first_send": True,
                "dynamic": False,
                "closed": True,
            }
        ],
        "observed_dispatches": [f"disp-{cell_id}-01"],
        "sends": [
            {
                "schema_version": 1,
                "experiment_id": exp_id,
                "executor_repo": "manuscript",
                "batch_id": batch_id,
                "cell_id": cell_id,
                "run_id": f"run-{cell_id}",
                "turn_id": "turn-m-01",
                "turn_seq": 1,
                "call_id": "call-m-01",
                "attempt_no": 1,
                "dispatch_id": f"disp-{cell_id}-01",
                "call_category": "nl2sql",
                "counts_against_tool_budget": True,
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "request_digest": SHA_1,
                "response_digest": SHA_2,
                "producer_id": "man-worker-1",
                "stream_id": "stream-m-01",
                "seq": 1,
                "ts": "2026-12-20T10:00:00.500Z",
            }
        ],
    }
    wit_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(wit_body) + b"\n"
    )
    witness = {**wit_body, "witness_manifest_sha256": wit_sha}
    manifest = {
        "schema_version": 1,
        "delivery_kind": c5_data.CONTROL_DELIVERY_KIND,
        "control_protocol_version": c5_data.CONTROL_PROTOCOL_VERSION,
        "executor_repo": "manuscript",
        "producer_commit_sha": COMMIT_1,
        "experiment_id": exp_id,
        "plan_version": str(plan["plan_version"]),
        "plan_digest": str(plan["plan_digest"]),
        "projection_digest": str(proj["projection_digest"]),
        "observation_id": OBS_ID,
        "prior_observation_manifest_sha256": None,
        "batch_id": batch_id,
        "batch_revision": 1,
        "prior_manifest_sha256": None,
        "revision_reason": None,
        "revision_evidence_refs": [],
        "changed_cell_ids": [],
        "authority_generation": 1,
        "holder_ref": "holder-man-01",
        "cutoff_ts": CUTOFF_TS,
        "exported_ts": "2026-12-20T10:06:00.000Z",
        "corrected_ts": None,
        "assigned_cell_count": 1,
        "assigned_cell_set_digest": c5_digests.assigned_cell_set_digest(
            [cell_id]
        ),
        "record_count": 1,
        "stream_watermarks": list(row_plain["streams"]),
        "external_registration_ref": "reg-man-01",
        "witness_ref": "wit-man-01",
        "witness_manifest_sha256": wit_sha,
        "witness_custodian_id": "cust-man-egress-01",
        "controls_file": {
            "filename": "controls.jsonl",
            "row_count": 1,
            "byte_length": len(controls_bytes),
            "sha256": audit_common.sha256_bytes(controls_bytes),
        },
    }
    attestation = {
        "schema_version": 1,
        "attestation_id": f"att-{cell_id}-01",
        "custodian_id": "cust-verify-01",
        "source_origin": "authorized_custodian",
        "custodian_authorized": True,
        "revoked": False,
        "issued_ts": "2026-12-20T09:50:00.000Z",
        "expires_ts": "2026-12-20T12:00:00.000Z",
        "experiment_id": exp_id,
        "executor_repo": "manuscript",
        "batch_id": batch_id,
        "observation_id": OBS_ID,
        "cell_id": cell_id,
        "run_id": f"run-{cell_id}",
        "subject_kind": "run",
        "subject_id": f"run-{cell_id}",
        "role": "auditor",
        "visible_scope": "raw_content",
        "verification_method": "authorized_attestation",
        "input_digest": SHA_1,
        "output_digest": SHA_4,
        "presentation_digest": SHA_F,
        "output_version": "rev-1",
        "material_digest": SHA_3,
        "service_version": "nl2sql-svc-v1",
        "data_snapshot_version": "snap-2026-12",
        "observation_verified": True,
    }
    return c5_audit.audit_control(
        manifest, (row_plain,), witness, (attestation,)
    )


# ---------------------------------------------------------------------------
# 1. Task 23 primary test: swap, both-missing, not-run, omitted, extra, fork
# ---------------------------------------------------------------------------


def test_keep_both_missing() -> None:
    """Cover swap, unscored pair, 3 missing classes, extra, & conflict."""
    plan = _two_executor_plan()

    # (a) Swapped delivery: Bot delivers Manuscript's cell & vice versa.
    swapped_bot = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={"cell-man": _make_cell_snap("cell-man", arm_id="arm-b")},
    )
    swapped_man = _make_delivery(
        plan,
        executor_repo="manuscript",
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
    )
    r = c5_inventory.reconcile(plan, (swapped_bot,), (swapped_man,))
    assert r.expected == 2 and r.counted == 2 and r.intersection == 0
    assert r.cross_executor_violations == ("cell-bot", "cell-man")
    assert r.dispositions["cell-bot"]["disposition"] == "isolated"
    assert r.dispositions["cell-man"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "wrong_executor"
        for rsn in r.dispositions["cell-bot"]["reasons"]
    )
    assert any(
        rsn["code"] == "missing_delivery"
        for rsn in r.dispositions["cell-bot"]["reasons"]
    )
    assert r.planned_pairs == 1 and r.scored_pairs == 0
    assert sum(r.disposition_counts.values()) == r.expected
    assert r.full_cohort_releasable is False

    # (b) Both arms validly delivered & executed, neither has a score.
    valid_bot = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
    )
    valid_man = _make_delivery(
        plan,
        executor_repo="manuscript",
        cell_snaps={"cell-man": _make_cell_snap("cell-man", arm_id="arm-b")},
    )
    missing = c5_inventory.reconcile(plan, (valid_bot,), (valid_man,))
    assert missing.planned_pairs == 1 and missing.scored_pairs == 0
    assert missing.expected == 2 and missing.counted == 2
    assert missing.intersection == 0
    assert missing.dispositions["cell-bot"]["disposition"] == "unscored"
    assert missing.dispositions["cell-man"]["disposition"] == "unscored"
    assert missing.disposition_counts["unscored"] == 2
    assert missing.disposition_counts["missing_delivery"] == 0
    assert missing.disposition_counts["not_run"] == 0
    assert missing.comparisons["cmp-01"]["pairs"][0]["status"] == (
        "both_unscored"
    )
    assert sum(missing.disposition_counts.values()) == missing.expected

    # (c) Three missing classes: omitted batch, not_run, and unscored.
    three_plan = _make_plan(
        batches=["batch-01", "batch-02"],
        scenarios=[
            _make_scenario("sc-01", question_id="q-001"),
            _make_scenario("sc-02", question_id="q-002"),
        ],
        cells=[
            _make_cell(
                "cell-not-run",
                scenario_id="sc-01",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
            _make_cell(
                "cell-unscored",
                scenario_id="sc-01",
                arm_id="arm-b",
                executor_repo="manuscript",
                batch_id="batch-01",
            ),
            _make_cell(
                "cell-omitted",
                scenario_id="sc-02",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-02",
            ),
        ],
        comparisons=[
            _make_comparison("cmp-01", [("cell-not-run", "cell-unscored")]),
        ],
    )
    b1_bot = _make_delivery(
        three_plan,
        executor_repo="bot",
        batch_id="batch-01",
        cell_snaps={
            "cell-not-run": _make_cell_snap(
                "cell-not-run",
                arm_id="arm-a",
                progress_state="not_run",
            )
        },
    )
    b1_man = _make_delivery(
        three_plan,
        executor_repo="manuscript",
        batch_id="batch-01",
        cell_snaps={
            "cell-unscored": _make_cell_snap("cell-unscored", arm_id="arm-b")
        },
    )
    # batch-02 for Bot is completely omitted!
    tri = c5_inventory.reconcile(three_plan, (b1_bot,), (b1_man,))
    assert tri.expected == 3 and tri.counted == 3
    assert tri.disposition_counts["missing_delivery"] == 1
    assert tri.disposition_counts["not_run"] == 1
    assert tri.disposition_counts["unscored"] == 1
    assert tri.missing_delivery_cells == ("cell-omitted",)
    assert tri.not_run_cells == ("cell-not-run",)
    assert tri.unscored_cells == ("cell-unscored",)
    assert "bot:batch-02" in tri.blocked_batches
    assert sum(tri.disposition_counts.values()) == tri.expected

    # (d) Extra high-scoring unexpected cell never replaces missing cell.
    bot_with_extra = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a"),
            "cell-extra-hi": _make_cell_snap("cell-extra-hi", arm_id="arm-b"),
        },
    )
    extra = c5_inventory.reconcile(
        plan,
        (bot_with_extra,),
        (),
        scores=(
            _make_score("cell-bot", score=0.70),
            _make_score("cell-extra-hi", score=1.00),
        ),
    )
    assert extra.unexpected == 1 and extra.replaced == 0
    assert extra.expected == 2 and extra.counted == 2
    assert "cell-extra-hi" not in extra.dispositions
    assert extra.dispositions["cell-man"]["disposition"] == "missing_delivery"
    assert extra.scored_pairs == 0
    assert sum(extra.disposition_counts.values()) == extra.expected

    # (e) Two conflicting final versions: isolate both, never pick max!
    conflict_runs = [
        _make_run_snap(
            run_id="run-v1",
            business_attempt_no=1,
            run_role="primary",
            delivered=True,
            output_digest=SHA_1,
            output_version="rev-1",
        ),
        _make_run_snap(
            run_id="run-v2",
            business_attempt_no=2,
            run_role="retry",
            prior_run_id="run-v1",
            delivered=True,
            output_digest=SHA_2,
            output_version="rev-2",
        ),
    ]
    bot_conflict = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot", arm_id="arm-a", runs=conflict_runs
            )
        },
    )
    conf = c5_inventory.reconcile(
        plan,
        (bot_conflict,),
        (valid_man,),
        scores=(
            _make_score(
                "cell-bot",
                score=0.20,
                run_id="run-v1",
                output_version="rev-1",
            ),
            _make_score(
                "cell-bot",
                score=0.99,
                run_id="run-v2",
                output_version="rev-2",
            ),
            _make_score("cell-man", score=0.50),
        ),
    )
    assert conf.expected == 2 and conf.counted == 2
    assert conf.dispositions["cell-bot"]["disposition"] == "isolated"
    assert conf.dispositions["cell-bot"]["isolated"] is True
    assert conf.dispositions["cell-bot"]["selected_run_id"] is None
    assert conf.dispositions["cell-bot"]["scored"] is False
    assert conf.scored_pairs == 0
    assert any(
        rsn["code"] == "conflicting_final_versions"
        for rsn in conf.dispositions["cell-bot"]["reasons"]
    )
    assert "cmp-01" in conf.blocked_comparisons


# ---------------------------------------------------------------------------
# 2. Real Task 22 Audit objects, to_dict round-trip, & projection verification
# ---------------------------------------------------------------------------


def test_real_c5_audit_objects_and_integrity_checks() -> None:
    """Accept real Audit objects from audit_batch & audit_control."""
    plan = _two_executor_plan()
    bot_aud = _build_real_bot_audit(plan, cell_id="cell-bot")
    man_aud = _build_real_control_audit(plan, cell_id="cell-man")
    assert bot_aud.admitted is True
    assert man_aud.admitted is True

    # Unscored run with real Audit instances
    unscored = c5_inventory.reconcile(plan, (bot_aud,), (man_aud,))
    assert isinstance(unscored, c5_inventory.Audit)
    assert unscored.expected == 2 and unscored.counted == 2
    assert unscored.intersection == 0
    assert unscored.planned_pairs == 1 and unscored.scored_pairs == 0
    assert unscored.disposition_counts["unscored"] == 2
    assert unscored.full_cohort_releasable is True

    # Scored run with real Audit instances + dict round-trip yields same digest
    scores = (
        _make_score(
            "cell-bot",
            score=0.0,
            run_id="run-cell-bot",
            output_version="rev-1",
            output_digest=SHA_4,
        ),
        _make_score(
            "cell-man",
            score=1.0,
            run_id="run-cell-man",
            output_version="rev-1",
            output_digest=SHA_4,
        ),
    )
    scored = c5_inventory.reconcile(
        plan, (bot_aud,), (man_aud,), scores=scores
    )
    assert scored.expected == 2 and scored.counted == 2
    assert scored.planned_pairs == 1 and scored.scored_pairs == 1
    assert scored.disposition_counts["admitted_scored"] == 2
    assert scored.admitted is True
    assert scored.full_cohort_releasable is True

    # Audit.to_dict() produces identical semantic audit_digest
    from_dicts = c5_inventory.reconcile(
        plan, (bot_aud.to_dict(),), (man_aud.to_dict(),), scores=scores
    )
    assert from_dicts.audit_digest == scored.audit_digest

    # Tampered Audit.to_dict() digest rejected cleanly
    tampered = bot_aud.to_dict()
    tampered["audit_digest"] = "0" * 64
    with pytest.raises(c5_inventory.InventoryError) as exc_tamper:
        c5_inventory.reconcile(plan, (tampered,), (man_aud,))
    assert exc_tamper.value.code == "audit_digest_mismatch"
    assert exc_tamper.value.__cause__ is None

    # Swapping real Audit into wrong channel (Manuscript audit inside batches)
    swapped_chan = c5_inventory.reconcile(plan, (man_aud,), (bot_aud,))
    assert swapped_chan.dispositions["cell-bot"]["disposition"] == "isolated"
    assert swapped_chan.dispositions["cell-man"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "wrong_executor_channel"
        for rsn in swapped_chan.reasons
    )

    # Mismatched projection_digest isolates that batch
    bad_proj = _make_delivery(
        plan,
        executor_repo="bot",
        projection_digest=SHA_E,
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
    )
    proj_res = c5_inventory.reconcile(plan, (bad_proj,), (man_aud,))
    assert proj_res.dispositions["cell-bot"]["disposition"] == "isolated"
    assert "bot:batch-01" in proj_res.blocked_batches
    assert any(
        rsn["code"] == "projection_digest_mismatch"
        for rsn in proj_res.dispositions["cell-bot"]["reasons"]
    )


# ---------------------------------------------------------------------------
# 3. Cross-batch partners, empty subsets, & joint_blind evaluation protocol
# ---------------------------------------------------------------------------


def test_empty_executor_subset_has_no_delivery_obligation() -> None:
    """Empty (executor, batch) partitions need no delivery & raise no err."""
    plan = _make_plan(
        batches=["batch-bot-only", "batch-man-only"],
        cells=[
            _make_cell(
                "cell-bot",
                scenario_id="sc-01",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-bot-only",
            ),
            _make_cell(
                "cell-man",
                scenario_id="sc-01",
                arm_id="arm-b",
                executor_repo="manuscript",
                batch_id="batch-man-only",
            ),
        ],
        comparisons=[
            _make_comparison("cmp-cross", [("cell-bot", "cell-man")])
        ],
    )
    bot_del = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-bot-only",
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
    )
    man_del = _make_delivery(
        plan,
        executor_repo="manuscript",
        batch_id="batch-man-only",
        cell_snaps={"cell-man": _make_cell_snap("cell-man", arm_id="arm-b")},
    )
    res = c5_inventory.reconcile(
        plan,
        (bot_del,),
        (man_del,),
        scores=(
            _make_score("cell-bot", score=0.8),
            _make_score("cell-man", score=0.6),
        ),
    )
    assert res.expected == 2 and res.counted == 2 and res.intersection == 0
    assert res.planned_pairs == 1 and res.scored_pairs == 1
    assert res.blocked_batches == ()
    assert res.blocked_comparisons == ()
    assert res.full_cohort_releasable is True
    assert res.admitted is True
    assert res.batches["manuscript:batch-bot-only"]["empty_subset"] is True
    assert (
        res.batches["manuscript:batch-bot-only"]["delivery_required"] is False
    )
    assert res.batches["bot:batch-man-only"]["empty_subset"] is True
    assert res.batches["bot:batch-man-only"]["delivery_required"] is False
    pair = res.comparisons["cmp-cross"]["pairs"][0]
    assert pair["cross_batch"] is True and pair["cross_executor"] is True

    # Explicitly delivering an empty 0-cell batch for empty subset is ok
    empty_man_b1 = _make_delivery(
        plan,
        executor_repo="manuscript",
        batch_id="batch-bot-only",
        cell_snaps={},
        admitted=True,
    )
    res_empty = c5_inventory.reconcile(
        plan,
        (bot_del,),
        (man_del, empty_man_b1),
        scores=(
            _make_score("cell-bot", score=0.8),
            _make_score("cell-man", score=0.6),
        ),
    )
    assert res_empty.full_cohort_releasable is True
    assert res_empty.unexpected == 0


def test_joint_blind_scoring_alignment() -> None:
    """Joint-blind plans need pair verdicts; single scores do not qualify."""
    plan = _two_executor_plan(evaluation_form="joint_blind")
    bot_del = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
    )
    man_del = _make_delivery(
        plan,
        executor_repo="manuscript",
        cell_snaps={"cell-man": _make_cell_snap("cell-man", arm_id="arm-b")},
    )

    # Single-answer scores do NOT score a joint_blind plan
    wrong_form = c5_inventory.reconcile(
        plan,
        (bot_del,),
        (man_del,),
        scores=(
            _make_score("cell-bot", score=1.0),
            _make_score("cell-man", score=0.5),
        ),
    )
    assert wrong_form.planned_pairs == 1 and wrong_form.scored_pairs == 0
    assert wrong_form.disposition_counts["unscored"] == 2
    assert any(
        rsn["code"] == "evaluation_form_mismatch"
        for rsn in wrong_form.reasons
    )

    # Single valid joint verdict scores the pair cleanly
    joint_ok = c5_inventory.reconcile(
        plan,
        (bot_del,),
        (man_del,),
        scores=(_make_joint_verdict("cmp-01", "cell-bot", "cell-man"),),
    )
    assert joint_ok.planned_pairs == 1 and joint_ok.scored_pairs == 1
    assert joint_ok.disposition_counts["admitted_scored"] == 2

    # Two conflicting verdicts for the same pair never pick one
    joint_conf = c5_inventory.reconcile(
        plan,
        (bot_del,),
        (man_del,),
        scores=(
            _make_joint_verdict(
                "cmp-01", "cell-bot", "cell-man", verdict="left_win"
            ),
            _make_joint_verdict(
                "cmp-01", "cell-bot", "cell-man", verdict="right_win"
            ),
        ),
    )
    assert joint_conf.planned_pairs == 1 and joint_conf.scored_pairs == 0
    assert any(rsn["code"] == "score_conflict" for rsn in joint_conf.reasons)


# ---------------------------------------------------------------------------
# 4. Idempotent retransmission vs conflicting revisions & content
# ---------------------------------------------------------------------------


def test_idempotent_retransmission_vs_conflicting_revisions() -> None:
    """Identical resubmission is idempotent; multiple revisions isolate."""
    plan = _two_executor_plan()
    bot_r1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_revision=1,
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
    )
    man_r1 = _make_delivery(
        plan,
        executor_repo="manuscript",
        batch_revision=1,
        cell_snaps={"cell-man": _make_cell_snap("cell-man", arm_id="arm-b")},
    )

    # (a) Exact duplicate resubmission is idempotent
    idem = c5_inventory.reconcile(
        plan,
        (bot_r1, copy.deepcopy(bot_r1)),
        (man_r1, copy.deepcopy(man_r1)),
        scores=(
            _make_score("cell-bot", score=0.9),
            _make_score("cell-man", score=0.8),
        ),
    )
    assert idem.expected == 2 and idem.counted == 2
    assert idem.idempotent_retransmissions == 2
    assert idem.isolated is False
    assert idem.scored_pairs == 1
    assert idem.full_cohort_releasable is True

    # (b) Two different revisions (rev 1 & rev 2) -> refuse to pick latest!
    bot_r2 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_revision=2,
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                runs=[
                    _make_run_snap(
                        run_id="run-cell-bot-r2",
                        output_digest=SHA_E,
                        output_version="rev-2",
                    )
                ],
            )
        },
    )
    multi_rev = c5_inventory.reconcile(
        plan,
        (bot_r1, bot_r2),
        (man_r1,),
        scores=(
            _make_score(
                "cell-bot",
                score=1.0,
                run_id="run-cell-bot-r2",
                output_version="rev-2",
            ),
            _make_score("cell-man", score=0.5),
        ),
    )
    assert multi_rev.dispositions["cell-bot"]["disposition"] == "isolated"
    assert multi_rev.dispositions["cell-bot"]["batch_revision"] is None
    assert multi_rev.batches["bot:batch-01"]["batch_revision"] is None
    assert "bot:batch-01" in multi_rev.blocked_batches
    assert "cmp-01" in multi_rev.blocked_comparisons
    assert multi_rev.scored_pairs == 0
    assert any(
        rsn["code"] == "multiple_batch_revisions"
        for rsn in multi_rev.dispositions["cell-bot"]["reasons"]
    )
    assert any(
        rsn["code"] == "identifier_conflict"
        for rsn in multi_rev.dispositions["cell-bot"]["reasons"]
    )

    # (c) Same revision (rev 1) with different content -> isolate both!
    bot_r1_fork = _make_delivery(
        plan,
        executor_repo="bot",
        batch_revision=1,
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                runs=[
                    _make_run_snap(
                        run_id="run-cell-bot-fork", output_digest=SHA_C
                    )
                ],
            )
        },
    )
    same_rev_diff = c5_inventory.reconcile(
        plan, (bot_r1, bot_r1_fork), (man_r1,)
    )
    assert same_rev_diff.dispositions["cell-bot"]["disposition"] == "isolated"
    assert "bot:batch-01" in same_rev_diff.blocked_batches
    assert any(
        rsn["code"] == "conflicting_batch_content"
        for rsn in same_rev_diff.dispositions["cell-bot"]["reasons"]
    )


# ---------------------------------------------------------------------------
# 5. Section 4.3 retry chains & cross-batch dispatch/stream conflicts
# ---------------------------------------------------------------------------


def test_section_4_3_retry_chains_and_cross_batch_conflicts() -> None:
    """Validate unique retry chains, forks, max attempts, & cross-batch IDs."""
    plan = _two_executor_plan()
    valid_man = _make_delivery(
        plan,
        executor_repo="manuscript",
        cell_snaps={"cell-man": _make_cell_snap("cell-man", arm_id="arm-b")},
    )

    # (a) Clean retry chain: attempt 1 failed -> attempt 2 succeeded
    clean_retry = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                runs=[
                    _make_run_snap(
                        run_id="run-1",
                        business_attempt_no=1,
                        run_role="primary",
                        prior_run_id=None,
                        delivered=False,
                        run_status="failed",
                        output_digest=None,
                        output_version=None,
                    ),
                    _make_run_snap(
                        run_id="run-2",
                        business_attempt_no=2,
                        run_role="retry",
                        prior_run_id="run-1",
                        delivered=True,
                        run_status="succeeded",
                        output_digest=SHA_4,
                        output_version="rev-1",
                    ),
                ],
            )
        },
    )
    ok = c5_inventory.reconcile(
        plan,
        (clean_retry,),
        (valid_man,),
        scores=(
            _make_score("cell-bot", score=0.8, run_id="run-2"),
            _make_score("cell-man", score=0.7),
        ),
    )
    assert ok.dispositions["cell-bot"]["disposition"] == "admitted_scored"
    assert ok.dispositions["cell-bot"]["selected_run_id"] == "run-2"
    assert len(ok.dispositions["cell-bot"]["runs"]) == 2
    assert ok.scored_pairs == 1

    # (b) Forked retry chain: two attempt-2 runs from run-1
    forked_retry = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                runs=[
                    _make_run_snap(
                        run_id="run-1",
                        business_attempt_no=1,
                        run_role="primary",
                        delivered=False,
                        run_status="failed",
                        output_digest=None,
                        output_version=None,
                    ),
                    _make_run_snap(
                        run_id="run-2a",
                        business_attempt_no=2,
                        run_role="retry",
                        prior_run_id="run-1",
                        delivered=False,
                        output_digest=SHA_1,
                    ),
                    _make_run_snap(
                        run_id="run-2b",
                        business_attempt_no=2,
                        run_role="retry",
                        prior_run_id="run-1",
                        delivered=True,
                        output_digest=SHA_2,
                    ),
                ],
            )
        },
    )
    forked = c5_inventory.reconcile(plan, (forked_retry,), (valid_man,))
    assert forked.dispositions["cell-bot"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "retry_chain_fork"
        for rsn in forked.dispositions["cell-bot"]["reasons"]
    )

    # (c) Exceeding max_business_attempts (=2) -> unplanned rerun isolated
    too_many = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                runs=[
                    _make_run_snap(
                        run_id="run-1",
                        business_attempt_no=1,
                        run_role="primary",
                        delivered=False,
                        run_status="failed",
                        output_digest=None,
                        output_version=None,
                    ),
                    _make_run_snap(
                        run_id="run-2",
                        business_attempt_no=2,
                        run_role="retry",
                        prior_run_id="run-1",
                        delivered=False,
                        run_status="failed",
                        output_digest=None,
                        output_version=None,
                    ),
                    _make_run_snap(
                        run_id="run-3",
                        business_attempt_no=3,
                        run_role="retry",
                        prior_run_id="run-2",
                        delivered=True,
                        output_digest=SHA_4,
                    ),
                ],
            )
        },
    )
    over = c5_inventory.reconcile(plan, (too_many,), (valid_man,))
    assert over.dispositions["cell-bot"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "max_business_attempts_exceeded"
        for rsn in over.dispositions["cell-bot"]["reasons"]
    )

    # (d) Wrong canonical output_role -> isolated
    bad_role = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                runs=[
                    _make_run_snap(run_id="run-1", output_role="draft_only")
                ],
            )
        },
    )
    role_res = c5_inventory.reconcile(plan, (bad_role,), (valid_man,))
    assert role_res.dispositions["cell-bot"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "output_role_mismatch"
        for rsn in role_res.dispositions["cell-bot"]["reasons"]
    )

    # (e) Cross-batch duplicate dispatch_id isolates both batches & cells
    plan_2b = _make_plan(
        batches=["batch-01", "batch-02"],
        scenarios=[
            _make_scenario("sc-01", question_id="q-001"),
            _make_scenario("sc-02", question_id="q-002"),
        ],
        cells=[
            _make_cell(
                "c1",
                scenario_id="sc-01",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
            _make_cell(
                "c2",
                scenario_id="sc-02",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-02",
            ),
        ],
        comparisons=[],
    )
    shared_disp = {
        "disp-shared-01": {
            "dispatch_id": "disp-shared-01",
            "cell_id": "c1",
            "charged": 1,
            "pending": 0,
            "isolated": False,
        }
    }
    b1 = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-01",
        cell_snaps={"c1": _make_cell_snap("c1", arm_id="arm-a")},
        dispatch_ledger=shared_disp,
    )
    b2 = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-02",
        cell_snaps={
            "c2": _make_cell_snap(
                "c2", scenario_id="sc-02", question_id="q-002", arm_id="arm-a"
            )
        },
        dispatch_ledger={
            "disp-shared-01": {
                "dispatch_id": "disp-shared-01",
                "cell_id": "c2",
                "charged": 1,
                "pending": 0,
                "isolated": False,
            }
        },
    )
    xdisp = c5_inventory.reconcile(plan_2b, (b1, b2), ())
    assert xdisp.dispositions["c1"]["disposition"] == "isolated"
    assert xdisp.dispositions["c2"]["disposition"] == "isolated"
    assert "bot:batch-01" in xdisp.blocked_batches
    assert "bot:batch-02" in xdisp.blocked_batches
    assert any(
        rsn["code"] == "cross_batch_dispatch_conflict"
        for rsn in xdisp.reasons
    )


# ---------------------------------------------------------------------------
# 6. Section 9.3 blast radius: local batch/partner isolation vs global block
# ---------------------------------------------------------------------------


def test_section_9_3_local_vs_global_blocking() -> None:
    """Local issues block batch & partner; global issues block everything."""
    plan = _make_plan(
        batches=["batch-01", "batch-02", "batch-03"],
        scenarios=[
            _make_scenario("sc-01", question_id="q-001"),
            _make_scenario("sc-02", question_id="q-002"),
        ],
        cells=[
            _make_cell(
                "c1-bot",
                scenario_id="sc-01",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
            _make_cell(
                "c2-man",
                scenario_id="sc-01",
                arm_id="arm-b",
                executor_repo="manuscript",
                batch_id="batch-02",
            ),
            _make_cell(
                "c3-bot",
                scenario_id="sc-02",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-03",
            ),
            _make_cell(
                "c4-man",
                scenario_id="sc-02",
                arm_id="arm-b",
                executor_repo="manuscript",
                batch_id="batch-03",
            ),
        ],
        comparisons=[
            _make_comparison("cmp-12", [("c1-bot", "c2-man")]),
            _make_comparison("cmp-34", [("c3-bot", "c4-man")]),
        ],
    )
    scores = (
        _make_score("c1-bot", score=0.9),
        _make_score("c2-man", score=0.7),
        _make_score("c3-bot", score=0.8),
        _make_score("c4-man", score=0.6),
    )

    b1_bad = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        witness_verified=False,
        budget="unverified",
        admitted=False,
        isolated=True,
        cell_snaps={
            "c1-bot": _make_cell_snap(
                "c1-bot",
                arm_id="arm-a",
                disposition="isolated",
                admitted=False,
                isolated=True,
                budget="unverified",
            )
        },
    )
    b2_ok = _make_delivery(
        plan,
        executor_repo="manuscript",
        batch_id="batch-02",
        cell_snaps={"c2-man": _make_cell_snap("c2-man", arm_id="arm-b")},
    )
    b3_bot = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-03",
        cell_snaps={
            "c3-bot": _make_cell_snap(
                "c3-bot",
                scenario_id="sc-02",
                question_id="q-002",
                arm_id="arm-a",
            )
        },
    )
    b3_man = _make_delivery(
        plan,
        executor_repo="manuscript",
        batch_id="batch-03",
        cell_snaps={
            "c4-man": _make_cell_snap(
                "c4-man",
                scenario_id="sc-02",
                question_id="q-002",
                arm_id="arm-b",
            )
        },
    )

    # (a) Local failure in batch-01 only blocks batch-01 & cmp-12; batch-03 ok!
    local = c5_inventory.reconcile(
        plan, (b1_bad, b3_bot), (b2_ok, b3_man), scores=scores
    )
    assert local.global_blocked is False
    assert local.blocked_batches == ("bot:batch-01",)
    assert local.blocked_comparisons == ("cmp-12",)
    assert local.comparisons["cmp-12"]["blocked"] is True
    assert local.comparisons["cmp-12"]["scored_pairs"] == 0
    assert local.dispositions["c2-man"]["partner_blocked_comparisons"] == (
        "cmp-12",
    )
    assert local.comparisons["cmp-34"]["blocked"] is False
    assert local.comparisons["cmp-34"]["scored_pairs"] == 1
    assert local.dispositions["c3-bot"]["disposition"] == "admitted_scored"
    assert local.dispositions["c4-man"]["disposition"] == "admitted_scored"
    assert local.full_cohort_releasable is False
    assert sum(local.disposition_counts.values()) == local.expected == 4

    # (b) Shared plan corrupted (all deliveries mismatch plan_digest)
    b1_ok = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        cell_snaps={"c1-bot": _make_cell_snap("c1-bot", arm_id="arm-a")},
    )
    altered_plan = _make_plan(
        batches=["batch-01", "batch-02", "batch-03"],
        scenarios=[
            _make_scenario("sc-01", question_id="q-001"),
            _make_scenario("sc-02", question_id="q-002"),
        ],
        cells=[
            _make_cell(
                "c1-bot",
                scenario_id="sc-01",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
            _make_cell(
                "c2-man",
                scenario_id="sc-01",
                arm_id="arm-b",
                executor_repo="manuscript",
                batch_id="batch-02",
            ),
            _make_cell(
                "c3-bot",
                scenario_id="sc-02",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-03",
            ),
            _make_cell(
                "c4-man",
                scenario_id="sc-02",
                arm_id="arm-b",
                executor_repo="manuscript",
                batch_id="batch-03",
            ),
        ],
        comparisons=[
            _make_comparison("cmp-12", [("c1-bot", "c2-man")]),
            _make_comparison("cmp-34", [("c3-bot", "c4-man")]),
        ],
        plan_version="plan-v2-corrupted",
    )
    shared_plan_fail = c5_inventory.reconcile(
        altered_plan, (b1_ok, b3_bot), (b2_ok, b3_man), scores=scores
    )
    assert shared_plan_fail.global_blocked is True
    assert shared_plan_fail.scored_pairs == 0
    assert shared_plan_fail.blocked_comparisons == ("cmp-12", "cmp-34")
    assert all(
        d["disposition"] == "blocked_global"
        for d in shared_plan_fail.dispositions.values()
    )

    # (c) Shared exporter / global identity / global authorization failures
    for flag in (
        "common_manifest_valid",
        "shared_exporter_valid",
        "global_identity_valid",
        "global_authorization_valid",
    ):
        g_fail = c5_inventory.reconcile(
            plan,
            (b1_ok, b3_bot),
            (b2_ok, b3_man),
            scores=scores,
            global_integrity={"schema_version": 1, flag: False},
        )
        assert g_fail.global_blocked is True
        assert g_fail.scored_pairs == 0
        assert g_fail.blocked_comparisons == ("cmp-12", "cmp-34")
        assert g_fail.disposition_counts["blocked_global"] == 4
        assert g_fail.full_cohort_releasable is False

    # (d) Delivery-level shared exporter failure flag also blocks globally
    b1_exp_fail = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        exporter_verified=False,
        cell_snaps={"c1-bot": _make_cell_snap("c1-bot", arm_id="arm-a")},
    )
    exp_block = c5_inventory.reconcile(
        plan, (b1_exp_fail, b3_bot), (b2_ok, b3_man), scores=scores
    )
    assert exp_block.global_blocked is True
    assert exp_block.scored_pairs == 0

    # (e) Mixing two observation windows across batches blocks globally
    b3_other_obs = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-03",
        observation_id="obs-02",
        cell_snaps={
            "c3-bot": _make_cell_snap(
                "c3-bot",
                scenario_id="sc-02",
                question_id="q-002",
                arm_id="arm-a",
            )
        },
    )
    mixed_obs = c5_inventory.reconcile(
        plan, (b1_ok, b3_other_obs), (b2_ok, b3_man), scores=scores
    )
    assert mixed_obs.global_blocked is True
    assert any(
        rsn["code"] == "observation_window_mismatch"
        for rsn in mixed_obs.reasons
    )
    assert mixed_obs.scored_pairs == 0


# ---------------------------------------------------------------------------
# 7. Never rebuild cohort from score union; disposition sum == len(plan.cells)
# ---------------------------------------------------------------------------


def test_never_rebuild_cohort_from_score_union() -> None:
    """Cohort is strictly plan-driven; extra scores never alter keys."""
    plan = _make_plan(
        batches=["batch-01", "batch-02"],
        scenarios=[
            _make_scenario("sc-01", question_id="q-001"),
            _make_scenario("sc-02", question_id="q-002"),
        ],
        cells=[
            _make_cell(
                "c1",
                scenario_id="sc-01",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
            _make_cell(
                "c2",
                scenario_id="sc-01",
                arm_id="arm-b",
                executor_repo="manuscript",
                batch_id="batch-01",
            ),
            _make_cell(
                "c3",
                scenario_id="sc-02",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-02",
            ),
            _make_cell(
                "c4",
                scenario_id="sc-02",
                arm_id="arm-b",
                executor_repo="manuscript",
                batch_id="batch-02",
            ),
        ],
        comparisons=[
            _make_comparison("cmp-1", [("c1", "c2")]),
            _make_comparison("cmp-2", [("c3", "c4")]),
        ],
    )
    b1_bot = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        cell_snaps={"c1": _make_cell_snap("c1", arm_id="arm-a")},
    )
    b1_man = _make_delivery(
        plan,
        executor_repo="manuscript",
        batch_id="batch-01",
        cell_snaps={"c2": _make_cell_snap("c2", arm_id="arm-b")},
    )
    b2_bot = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        cell_snaps={
            "c3": _make_cell_snap(
                "c3",
                scenario_id="sc-02",
                question_id="q-002",
                arm_id="arm-a",
                progress_state="not_run",
            )
        },
    )
    # b2_man (c4) is omitted!
    res = c5_inventory.reconcile(
        plan,
        (b1_bot, b2_bot),
        (b1_man,),
        scores=(
            _make_score("c1", score=0.0),
            _make_score("c2", score=None, status="unscored"),
            _make_score("c3", score=1.0),
            _make_score("c4", score=1.0),
            _make_score("c-extra-left", score=1.0),
            _make_score("c-extra-right", score=1.0),
        ),
    )
    assert res.expected == 4 and res.counted == 4
    assert set(res.dispositions.keys()) == {"c1", "c2", "c3", "c4"}
    assert sum(res.disposition_counts.values()) == len(plan["cells"])
    assert res.dispositions["c1"]["disposition"] == "admitted_scored"
    assert res.dispositions["c2"]["disposition"] == "unscored"
    assert res.dispositions["c3"]["disposition"] == "not_run"
    assert res.dispositions["c4"]["disposition"] == "missing_delivery"
    assert any(
        rsn["code"] == "score_on_not_run_cell"
        for rsn in res.dispositions["c3"]["reasons"]
    )
    assert any(
        rsn["code"] == "score_without_delivery"
        for rsn in res.dispositions["c4"]["reasons"]
    )
    assert res.unexpected == 2 and res.replaced == 0
    assert res.planned_pairs == 2 and res.scored_pairs == 0


# ---------------------------------------------------------------------------
# 8. Closed schema, bool-as-int, NaN/Inf, surrogates, sanitization, determinism
# ---------------------------------------------------------------------------


def test_closed_schema_bool_as_int_sanitization_and_determinism() -> None:
    """Reject extra keys, bool-as-int, NaN/Inf, surrogates, & secret echo."""
    plan = _two_executor_plan()
    bot_del = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
    )
    man_del = _make_delivery(
        plan,
        executor_repo="manuscript",
        cell_snaps={"cell-man": _make_cell_snap("cell-man", arm_id="arm-b")},
    )

    # Extra key on delivery snapshot
    extra_del = dict(bot_del, unexpected_bonus_key=1)
    with pytest.raises(c5_inventory.InventoryError) as exc_extra:
        c5_inventory.reconcile(plan, (extra_del,), (man_del,))
    assert exc_extra.value.code == "invalid_format"
    assert exc_extra.value.__cause__ is None

    # bool-as-int on batch_revision & score
    bool_rev = dict(bot_del, batch_revision=True)
    with pytest.raises(c5_inventory.InventoryError) as exc_bool_rev:
        c5_inventory.reconcile(plan, (bool_rev,), (man_del,))
    assert exc_bool_rev.value.code == "invalid_format"
    assert exc_bool_rev.value.__cause__ is None

    with pytest.raises(c5_inventory.InventoryError) as exc_bool_score:
        c5_inventory.reconcile(
            plan,
            (bot_del,),
            (man_del,),
            scores=(_make_score("cell-bot", score=True),),
        )
    assert exc_bool_score.value.code == "invalid_format"
    assert exc_bool_score.value.__cause__ is None

    # NaN / Inf in score
    for bad_num in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(c5_inventory.InventoryError) as exc_num:
            c5_inventory.reconcile(
                plan,
                (bot_del,),
                (man_del,),
                scores=(_make_score("cell-bot", score=bad_num),),
            )
        assert exc_num.value.code == "invalid_format"
        assert exc_num.value.__cause__ is None

    # Unpaired surrogate rejected cleanly
    bad_surr = dict(bot_del, observation_id="obs-\ud800")
    with pytest.raises(c5_inventory.InventoryError) as exc_surr:
        c5_inventory.reconcile(plan, (bad_surr,), (man_del,))
    assert exc_surr.value.__cause__ is None

    # Secret sentinel never echoed in sanitized error message
    secret = "SECRET-TOKEN-DO-NOT-ECHO-999"
    bad_secret = dict(bot_del, experiment_id=f"invalid {secret}")
    with pytest.raises(c5_inventory.InventoryError) as exc_sec:
        c5_inventory.reconcile(plan, (bad_secret,), (man_del,))
    assert secret not in str(exc_sec.value)
    assert secret not in exc_sec.value.path
    assert secret not in exc_sec.value.code
    assert exc_sec.value.__cause__ is None

    # Forbidden bot_* key inside controls rejected
    bad_ctrl = dict(man_del, bot_run_id="bot-leak-01")
    with pytest.raises(c5_inventory.InventoryError) as exc_bot_field:
        c5_inventory.reconcile(plan, (bot_del,), (bad_ctrl,))
    assert exc_bot_field.value.code == "forbidden_bot_field"
    assert exc_bot_field.value.__cause__ is None

    # Non-sequence batches/controls rejected
    bad_batches: Any = "not-a-seq"
    with pytest.raises(c5_inventory.InventoryError):
        c5_inventory.reconcile(plan, bad_batches, (man_del,))

    # Extra key in global_integrity rejected
    with pytest.raises(c5_inventory.InventoryError):
        c5_inventory.reconcile(
            plan,
            (bot_del,),
            (man_del,),
            global_integrity={"schema_version": 1, "extra_flag": True},
        )

    # Deep immutability & order-independent audit_digest
    s1 = _make_score("cell-bot", score=0.7)
    s2 = _make_score("cell-man", score=0.6)
    out_a = c5_inventory.reconcile(
        plan, (bot_del,), (man_del,), scores=(s1, s2)
    )
    out_b = c5_inventory.reconcile(
        plan, (bot_del,), (man_del,), scores=(s2, s1)
    )
    assert out_a.audit_digest == out_b.audit_digest
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(out_a, "expected", 99)
    disp_map: Any = out_a.dispositions
    with pytest.raises(TypeError):
        disp_map["cell-bot"] = {}


def test_adversarial_integrity_and_edge_cases() -> None:
    """Cover forged synthetic admission, empty runs, wrong batch, & export."""
    plan = _two_executor_plan()
    valid_man = _make_delivery(
        plan,
        executor_repo="manuscript",
        cell_snaps={"cell-man": _make_cell_snap("cell-man", arm_id="arm-b")},
    )

    # (a) Forged synthetic cell claiming admitted=True never enters real scores
    syn_forged = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                observation_mode="synthetic",
                disposition="admitted_observed",
                admitted=True,
                runs=[
                    _make_run_snap(
                        run_id="run-cell-bot", observation_mode="synthetic"
                    )
                ],
            )
        },
    )
    syn_res = c5_inventory.reconcile(
        plan,
        (syn_forged,),
        (valid_man,),
        scores=(
            _make_score("cell-bot", score=1.0),
            _make_score("cell-man", score=0.5),
        ),
    )
    assert syn_res.dispositions["cell-bot"]["disposition"] == "synthetic_only"
    assert syn_res.dispositions["cell-bot"]["admitted"] is False
    assert syn_res.scored_pairs == 0

    # (b) Empty runs=[] on claimed succeeded/admitted cell -> isolated
    no_runs = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a", runs=[])
        },
    )
    no_runs_res = c5_inventory.reconcile(plan, (no_runs,), (valid_man,))
    assert no_runs_res.dispositions["cell-bot"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "missing_business_run"
        for rsn in no_runs_res.dispositions["cell-bot"]["reasons"]
    )

    # (c) Retrying after unknown attempt violates section 4.3 / 7.1
    unk_retry = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                runs=[
                    _make_run_snap(
                        run_id="run-1",
                        business_attempt_no=1,
                        run_role="primary",
                        delivered=False,
                        run_status="unknown",
                        output_digest=None,
                        output_version=None,
                    ),
                    _make_run_snap(
                        run_id="run-2",
                        business_attempt_no=2,
                        run_role="retry",
                        prior_run_id="run-1",
                        delivered=True,
                        run_status="succeeded",
                    ),
                ],
            )
        },
    )
    unk_res = c5_inventory.reconcile(plan, (unk_retry,), (valid_man,))
    assert unk_res.dispositions["cell-bot"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "unplanned_rerun"
        for rsn in unk_res.dispositions["cell-bot"]["reasons"]
    )

    # (d) Plan-cell metadata mismatch (arm_id tampered) isolates cell
    bad_meta = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-b")},
    )
    meta_res = c5_inventory.reconcile(plan, (bad_meta,), (valid_man,))
    assert meta_res.dispositions["cell-bot"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "plan_cell_metadata_mismatch"
        for rsn in meta_res.dispositions["cell-bot"]["reasons"]
    )

    # (e) Wrong-batch delivery blocks both batches & populates sibling reasons
    plan_2b = _make_plan(
        batches=["batch-01", "batch-02"],
        scenarios=[
            _make_scenario("sc-01", question_id="q-001"),
            _make_scenario("sc-02", question_id="q-002"),
        ],
        cells=[
            _make_cell(
                "c1",
                scenario_id="sc-01",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
            _make_cell(
                "c2",
                scenario_id="sc-02",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-02",
            ),
        ],
        comparisons=[],
    )
    b1_ok = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-01",
        cell_snaps={"c1": _make_cell_snap("c1", arm_id="arm-a")},
    )
    b2_wrong = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-02",
        cell_snaps={
            "c1": _make_cell_snap("c1", arm_id="arm-a"),
            "c2": _make_cell_snap(
                "c2", scenario_id="sc-02", question_id="q-002", arm_id="arm-a"
            ),
        },
    )
    wb_res = c5_inventory.reconcile(plan_2b, (b1_ok, b2_wrong), ())
    assert wb_res.dispositions["c1"]["disposition"] == "isolated"
    assert wb_res.dispositions["c2"]["blocked"] is True
    assert len(wb_res.dispositions["c2"]["reasons"]) > 0
    assert wb_res.blocked_batches == ("bot:batch-01", "bot:batch-02")

    # (f) Compromised shared exporter_id propagates across batches sharing it
    b1_exp = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-01",
        exporter_id="bot-exp-shared",
        exporter_verified=False,
        cell_snaps={"c1": _make_cell_snap("c1", arm_id="arm-a")},
    )
    b2_exp = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-02",
        exporter_id="bot-exp-shared",
        exporter_verified=True,
        cell_snaps={
            "c2": _make_cell_snap(
                "c2", scenario_id="sc-02", question_id="q-002", arm_id="arm-a"
            )
        },
    )
    exp_prop = c5_inventory.reconcile(plan_2b, (b1_exp, b2_exp), ())
    assert exp_prop.dispositions["c1"]["disposition"] == "isolated"
    assert exp_prop.dispositions["c2"]["disposition"] == "isolated"
    assert exp_prop.blocked_batches == ("bot:batch-01", "bot:batch-02")

    # (g) Receipt key envelope mismatch raises InventoryError
    bad_rk_del = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
    )
    rk_mut = dict(bad_rk_del["receipt_keys"]["cell-bot"])
    rk_mut["batch_id"] = "batch-99"
    rk_body = {k: v for k, v in rk_mut.items() if k != "receipt_key_digest"}
    rk_mut["receipt_key_digest"] = audit_common.canonical_json_digest(rk_body)
    bad_rk_del["receipt_keys"]["cell-bot"] = rk_mut
    with pytest.raises(c5_inventory.InventoryError) as exc_rk:
        c5_inventory.reconcile(plan, (bad_rk_del,), (valid_man,))
    assert exc_rk.value.code == "invalid_format"
    assert exc_rk.value.__cause__ is None

    # (h) Shuffled batches + unexpected scores produce identical audit_digest
    b1_shuf = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-01",
        cell_snaps={
            "c1": _make_cell_snap("c1", arm_id="arm-a"),
            "c-extra": _make_cell_snap("c-extra", arm_id="arm-a"),
        },
    )
    b2_shuf = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-02",
        cell_snaps={
            "c2": _make_cell_snap(
                "c2", scenario_id="sc-02", question_id="q-002", arm_id="arm-a"
            )
        },
    )
    sc_x = _make_score("c-extra", score=1.0)
    sc_1 = _make_score("c1", score=0.5)
    r_ord1 = c5_inventory.reconcile(
        plan_2b, (b1_shuf, b2_shuf), (), scores=(sc_x, sc_1)
    )
    r_ord2 = c5_inventory.reconcile(
        plan_2b, (b2_shuf, b1_shuf), (), scores=(sc_1, sc_x)
    )
    assert r_ord1.audit_digest == r_ord2.audit_digest
    assert r_ord1.batches["bot:batch-01"]["status"] == (
        "unexpected_cells_present"
    )


# ---------------------------------------------------------------------------
# 9. Review-driven adversarial regressions (BLOCKER 1-4, MAJOR 1-5, MINOR 1-3)
# ---------------------------------------------------------------------------


def _build_real_bot_audit_custom(
    plan: c5_plan.Row,
    *,
    cell_id: str = "cell-bot",
    batch_id: str = "batch-01",
    observation_mode: str = "observed",
    extra_observed_dispatch: str | None = None,
    witness_source_origin: str = "independent_egress_custodian",
    second_turn_failed: bool = False,
    with_stage_replay_only: bool = False,
    corrupt_witness_send: bool = False,
    extra_missing_stream: tuple[str, str] | None = None,
) -> c5_audit.Audit:
    """Build real c5_audit.Audit variants for F4, synthetic, & multi-turn."""
    proj = c5_plan.project(plan, "bot", batch_id)
    exp_id = str(plan["experiment_id"])
    bp = _budget_policy()
    rerank_na = {
        "applicable": False,
        "policy": None,
        "raw_status": None,
        "effective": None,
        "degraded_reason": None,
    }
    usage_tool = {
        "tool_attempts_charged": 1,
        "tool_attempts_pending": 0,
        "model_calls": 0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "cost_usd": 0.0,
        "duration_ms": 50,
        "has_unknown_usage": False,
    }
    usage_model = {
        "tool_attempts_charged": 0,
        "tool_attempts_pending": 0,
        "model_calls": 1,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "cost_usd": 0.01,
        "duration_ms": 100,
        "has_unknown_usage": False,
    }
    usage_zero = {
        "tool_attempts_charged": 0,
        "tool_attempts_pending": 0,
        "model_calls": 0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "cost_usd": 0.0,
        "duration_ms": 10,
        "has_unknown_usage": False,
    }
    usage_1 = {
        "tool_attempts_charged": 1,
        "tool_attempts_pending": 0,
        "model_calls": 1,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "cost_usd": 0.01,
        "duration_ms": 150,
        "has_unknown_usage": False,
    }
    att_model = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "turn_id": "turn-01",
        "turn_seq": 1,
        "run_id": f"run-{cell_id}",
        "business_attempt_no": 1,
        "stage_id": "stage-01",
        "stage_order": 0,
        "stage_entry_seq": 1,
        "work_unit_id": "unit-01",
        "unit_index": 0,
        "role_key": "generator",
        "call_id": "call-00",
        "attempt_no": 1,
        "dispatch_id": f"disp-{cell_id}-00",
        "parent_call_id": None,
        "call_category": "model",
        "counts_against_tool_budget": False,
        "dispatch_confirmation": "confirmed_sent",
        "request_digest": SHA_1,
        "response_digest": SHA_2,
        "requested_model": "model-a",
        "bound_model": "model-a",
        "reported_model": "model-a",
        "deployment_verified_version": "dep-v1",
        "deployment_evidence_digest": SHA_D,
        "model_fallback_reason": None,
        "seed_sent": 42,
        "seed_verification": "verified",
        "retrieval_mode": "none",
        "retrieval_scope_digest": None,
        "internal_rerank": rerank_na,
        "external_rerank": rerank_na,
        "service_version": None,
        "data_snapshot_version": None,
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
        "usage": usage_model,
        "started_ts": "2026-12-20T10:00:00.000Z",
        "finished_ts": "2026-12-20T10:00:00.400Z",
        "outcome": "succeeded",
        "error_code": None,
        "missing_evidence_reasons": [],
    }
    att = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "turn_id": "turn-01",
        "turn_seq": 1,
        "run_id": f"run-{cell_id}",
        "business_attempt_no": 1,
        "stage_id": "stage-01",
        "stage_order": 0,
        "stage_entry_seq": 1,
        "work_unit_id": "unit-01",
        "unit_index": 0,
        "role_key": "tool_runner",
        "call_id": "call-01",
        "attempt_no": 1,
        "dispatch_id": f"disp-{cell_id}-01",
        "parent_call_id": None,
        "call_category": "tool",
        "counts_against_tool_budget": True,
        "dispatch_confirmation": "confirmed_sent",
        "request_digest": SHA_1,
        "response_digest": SHA_2,
        "requested_model": None,
        "bound_model": None,
        "reported_model": None,
        "deployment_verified_version": None,
        "deployment_evidence_digest": None,
        "model_fallback_reason": None,
        "seed_sent": None,
        "seed_verification": "not_applicable",
        "retrieval_mode": "none",
        "retrieval_scope_digest": None,
        "internal_rerank": rerank_na,
        "external_rerank": rerank_na,
        "service_version": None,
        "data_snapshot_version": None,
        "generation_params": None,
        "policy_deviation_codes": [],
        "usage": usage_tool,
        "started_ts": "2026-12-20T10:00:00.500Z",
        "finished_ts": "2026-12-20T10:00:01.000Z",
        "outcome": "succeeded",
        "error_code": None,
        "missing_evidence_reasons": [],
    }
    ev0 = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "subject_kind": "attempt",
        "subject_id": f"disp-{cell_id}-00",
        "run_id": f"run-{cell_id}",
        "role_key": "generator",
        "producer_id": "bot-worker-1",
        "stream_id": "stream-01",
        "seq": 1,
        "event_id": "evt-00",
        "event_ts": "2026-12-20T10:00:00.200Z",
        "recorded_ts": "2026-12-20T10:00:00.300Z",
        "causal_refs": [],
        "event_type": "dispatch_confirmed",
        "reason_code": None,
        "dispatch_id": f"disp-{cell_id}-00",
        "supplement_seq": None,
        "updated_input_digest": None,
        "cache_source_scope": None,
        "count_delta": None,
        "evidence_ref": "wit-bot-01",
    }
    ev = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "subject_kind": "attempt",
        "subject_id": f"disp-{cell_id}-01",
        "run_id": f"run-{cell_id}",
        "role_key": "tool_runner",
        "producer_id": "bot-worker-1",
        "stream_id": "stream-01",
        "seq": 2,
        "event_id": "evt-01",
        "event_ts": "2026-12-20T10:00:00.500Z",
        "recorded_ts": "2026-12-20T10:00:00.600Z",
        "causal_refs": [],
        "event_type": "budget_settled",
        "reason_code": None,
        "dispatch_id": f"disp-{cell_id}-01",
        "supplement_seq": None,
        "updated_input_digest": None,
        "cache_source_scope": None,
        "count_delta": 1,
        "evidence_ref": "wit-bot-01",
    }
    wu = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "turn_id": "turn-01",
        "turn_seq": 1,
        "run_id": f"run-{cell_id}",
        "business_attempt_no": 1,
        "stage_id": "stage-01",
        "stage_order": 0,
        "stage_entry_seq": 1,
        "work_unit_id": "unit-01",
        "unit_index": 0,
        "unit_status": "succeeded",
        "selected_output_status": "unit_output",
        "substitution_source_unit_id": None,
        "substitution_reason": None,
        "material_digest": SHA_3,
        "material_ref": "mat-01",
        "checkpoint_ref": "ckpt-01",
        "missing_evidence_reasons": [],
    }
    stage = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "turn_id": "turn-01",
        "turn_seq": 1,
        "run_id": f"run-{cell_id}",
        "business_attempt_no": 1,
        "stage_id": "stage-01",
        "stage_order": 0,
        "stage_entry_seq": 1,
        "stage_key": "answer",
        "upstream_input_source": "initial_turn",
        "upstream_section_digest": None,
        "stage_input_digest": SHA_1,
        "stage_output_digest": SHA_4,
        "evidence_digest": SHA_3,
        "evidence_access_digest": None,
        "prompt_templates": None,
        "prompt_digest": None,
        "tool_permissions": ["tool-a"],
        "network_access": "none",
        "network_allowlist_digest": None,
        "retry_policy": {"max_attempts": 1, "backoff": "fixed-0s"},
        "cache_policy": "isolated-v1",
        "dedup_policy": "isolated-v1",
        "cache_identity": f"cache-{cell_id}",
        "dedup_identity": f"dedup-{cell_id}",
        "retrieval_policy": None,
        "internal_rerank_policy": None,
        "external_rerank_policy": None,
        "non_target_service_config_digest": None,
        "expected_unit_ids": ["unit-01"],
        "expected_units_ref": None,
        "stage_status": "succeeded",
        "aggregation_status": "complete",
        "missing_evidence_reasons": [],
    }
    run1_status = "failed" if with_stage_replay_only else "succeeded"
    run1_out_dig = None if with_stage_replay_only else SHA_4
    run1_out_rev = None if with_stage_replay_only else 1
    run1_out_ref = None if with_stage_replay_only else "out-01"
    run = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "turn_id": "turn-01",
        "turn_seq": 1,
        "run_id": f"run-{cell_id}",
        "run_role": "primary",
        "business_attempt_no": 1,
        "prior_run_id": None,
        "bot_run_id": None,
        "origin": "standalone",
        "submission_id": None,
        "requested_config": "cfg-arm-a",
        "workflow_profile": "wf-chat-v1",
        "workflow_version": "wf-v1",
        "evidence_mode": "fixed_evidence",
        "budget_policy": bp,
        "randomness_protocol": "seed_controlled",
        "seed_requested": 42,
        "observation_mode": observation_mode,
        "progress_state": "terminal",
        "run_status": run1_status,
        "output_ref": run1_out_ref,
        "output_revision": run1_out_rev,
        "output_digest": run1_out_dig,
        "usage": usage_1,
        "missing_evidence_reasons": [],
        "non_attributable_reasons": [],
        "input_digest": SHA_1,
        "effective_config_digest": SHA_2,
        "run_receipt_digest": SHA_3,
    }
    owned = [stage, wu, att_model, att, ev0, ev]
    run["effective_config_digest"] = c5_digests.effective_config_digest(
        run, owned
    )
    run["run_receipt_digest"] = c5_digests.run_receipt_digest(run, owned)
    turn1 = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "turn_id": "turn-01",
        "turn_seq": 1,
        "prior_turn_id": None,
        "goal_id": "goal-sc-01",
        "prior_goal_id": None,
        "script_node_id": None,
        "history_digest": SHA_1,
        "input_digest": SHA_1,
        "supplement_count": 0,
        "latest_input_digest": SHA_1,
        "entry_mode": "direct_agent",
        "candidate_set_digest": None,
        "candidate_count": None,
        "c8_intent_ref": None,
        "selected_agent": "chat",
        "params_valid": True,
        "dispatched": True,
        "no_run_reason": None,
        "turn_budget_cap": 2,
        "turn_usage": usage_1,
        "delivered_run_id": (
            None if with_stage_replay_only else f"run-{cell_id}"
        ),
        "delivered_output_revision": run1_out_rev,
        "delivered_output_digest": run1_out_dig,
    }
    turns_list = [turn1]
    runs_list = [run]
    if second_turn_failed:
        turn2 = {
            **turn1,
            "turn_id": "turn-02",
            "turn_seq": 2,
            "prior_turn_id": "turn-01",
            "turn_usage": usage_zero,
            "delivered_run_id": None,
            "delivered_output_revision": None,
            "delivered_output_digest": None,
        }
        run2 = {
            **run,
            "turn_id": "turn-02",
            "turn_seq": 2,
            "run_id": f"run-{cell_id}-t2",
            "run_role": "primary",
            "business_attempt_no": 1,
            "prior_run_id": None,
            "run_status": "failed",
            "output_ref": None,
            "output_revision": None,
            "output_digest": None,
            "usage": usage_zero,
        }
        run2["effective_config_digest"] = c5_digests.effective_config_digest(
            run2, []
        )
        run2["run_receipt_digest"] = c5_digests.run_receipt_digest(run2, [])
        turns_list.append(turn2)
        runs_list.append(run2)
    if with_stage_replay_only:
        run_rep = {
            **run,
            "run_id": f"run-{cell_id}-replay",
            "run_role": "stage_replay",
            "business_attempt_no": 2,
            "prior_run_id": f"run-{cell_id}",
            "run_status": "failed",
            "output_ref": None,
            "output_revision": None,
            "output_digest": None,
            "usage": usage_zero,
        }
        run_rep["effective_config_digest"] = (
            c5_digests.effective_config_digest(run_rep, [])
        )
        run_rep["run_receipt_digest"] = c5_digests.run_receipt_digest(
            run_rep, []
        )
        runs_list.append(run_rep)

    scenario = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "scenario_id": "sc-01",
        "question_id": "q-001",
        "replicate_id": "rep-1",
        "arm_id": "arm-a",
        "input_source_stratum": "baseline",
        "execution_mode": "controlled_experiment",
        "entry_mode": "direct_agent",
        "initial_goal_id": "goal-sc-01",
        "initial_goal_digest": SHA_1,
        "script_digest": None,
        "budget_policy": bp,
        "progress_state": "terminal",
        "terminal_status": run1_status,
        "stop_or_unrun_reason": None,
        "usage": usage_1,
        "budget_violation": False,
        "shared_evidence_refs": [],
    }
    obs_disps = [f"disp-{cell_id}-00", f"disp-{cell_id}-01"]
    if extra_observed_dispatch is not None:
        obs_disps.append(extra_observed_dispatch)
    stream_dir = [
        {
            "cell_id": cell_id,
            "producer_id": "bot-worker-1",
            "stream_id": "stream-01",
            "last_seq": 2,
            "registered_before_first_send": True,
            "dynamic": False,
            "closed": True,
        }
    ]
    if extra_missing_stream is not None:
        stream_dir.append(
            {
                "cell_id": cell_id,
                "producer_id": extra_missing_stream[0],
                "stream_id": extra_missing_stream[1],
                "last_seq": 1,
                "registered_before_first_send": True,
                "dynamic": False,
                "closed": True,
            }
        )
    wit_body = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "executor_repo": "bot",
        "batch_id": batch_id,
        "observation_id": OBS_ID,
        "witness_ref": "wit-bot-01",
        "custodian_id": "cust-egress-01",
        "source_origin": witness_source_origin,
        "issued_ts": "2026-12-20T09:50:00.000Z",
        "expires_ts": "2026-12-20T12:00:00.000Z",
        "cutoff_ts": CUTOFF_TS,
        "boundary_clear": True,
        "boundary_status": "closed",
        "stream_directory": stream_dir,
        "observed_dispatches": obs_disps,
        "sends": [
            {
                "schema_version": 1,
                "experiment_id": exp_id,
                "executor_repo": "bot",
                "batch_id": batch_id,
                "cell_id": cell_id,
                "run_id": f"run-{cell_id}",
                "turn_id": "turn-01",
                "turn_seq": 1,
                "call_id": "call-00",
                "attempt_no": 1,
                "dispatch_id": f"disp-{cell_id}-00",
                "call_category": "model",
                "counts_against_tool_budget": False,
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "request_digest": SHA_1,
                "response_digest": SHA_2,
                "producer_id": "bot-worker-1",
                "stream_id": "stream-01",
                "seq": 1,
                "ts": "2026-12-20T10:00:00.200Z",
            },
            {
                "schema_version": 1,
                "experiment_id": exp_id,
                "executor_repo": "bot",
                "batch_id": batch_id,
                "cell_id": cell_id,
                "run_id": f"run-{cell_id}",
                "turn_id": "turn-01",
                "turn_seq": 1,
                "call_id": "call-01",
                "attempt_no": 1,
                "dispatch_id": f"disp-{cell_id}-01",
                "call_category": "tool",
                "counts_against_tool_budget": True,
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "request_digest": SHA_F if corrupt_witness_send else SHA_1,
                "response_digest": SHA_2,
                "producer_id": "bot-worker-1",
                "stream_id": "stream-01",
                "seq": 2,
                "ts": "2026-12-20T10:00:00.500Z",
            },
        ],
    }
    wit_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(wit_body) + b"\n"
    )
    witness = {**wit_body, "witness_manifest_sha256": wit_sha}
    tables = {
        "scenarios.jsonl": [scenario],
        "turns.jsonl": sorted(turns_list, key=c5_digests.turn_sort_key),
        "runs.jsonl": sorted(runs_list, key=c5_digests.run_sort_key),
        "stages.jsonl": [stage],
        "work_units.jsonl": [wu],
        "attempts.jsonl": [att_model, att],
        "events.jsonl": [ev0, ev],
    }
    file_entries = []
    for fname in c5_reader.PACK_JSONL_FILES:
        raw = c5_digests.canonical_jsonl_bytes(tables[fname])
        file_entries.append(
            {
                "path": fname,
                "row_count": len(tables[fname]),
                "byte_length": len(raw),
                "sha256": audit_common.sha256_bytes(raw),
            }
        )
    manifest = {
        "schema_version": 1,
        "contract_name": "bot-run-config",
        "contract_manifest_sha256": SHA_A,
        "producer_commit": COMMIT_1,
        "experiment_id": exp_id,
        "executor_repo": "bot",
        "plan_digest": str(plan["plan_digest"]),
        "projection_digest": str(proj["projection_digest"]),
        "observation_id": OBS_ID,
        "batch_id": batch_id,
        "batch_revision": 1,
        "prior_manifest_sha256": None,
        "prior_observation_manifest_sha256": None,
        "revision_reason": None,
        "revision_evidence_refs": [],
        "changed_cell_ids": [],
        "cutoff_ts": CUTOFF_TS,
        "exported_ts": "2026-12-20T10:06:00.000Z",
        "witness_ref": "wit-bot-01",
        "witness_manifest_sha256": wit_sha,
        "stream_watermarks": [
            {
                "cell_id": cell_id,
                "producer_id": "bot-worker-1",
                "stream_id": "stream-01",
                "last_seq": 2,
            }
        ],
        "assigned_cell_set_digest": c5_digests.assigned_cell_set_digest(
            [cell_id]
        ),
        "assigned_cell_count": 1,
        "files": file_entries,
    }
    man_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(manifest) + b"\n"
    )
    pack = c5_reader.Pack(
        manifest=c5_audit.freeze_value(manifest),
        scenarios=(c5_audit.freeze_value(scenario),),
        turns=tuple(c5_audit.freeze_value(t) for t in tables["turns.jsonl"]),
        runs=tuple(c5_audit.freeze_value(r) for r in tables["runs.jsonl"]),
        stages=(c5_audit.freeze_value(stage),),
        work_units=(c5_audit.freeze_value(wu),),
        attempts=(
            c5_audit.freeze_value(att_model),
            c5_audit.freeze_value(att),
        ),
        events=(c5_audit.freeze_value(ev0), c5_audit.freeze_value(ev)),
        raw_manifest_sha256=man_sha,
    )
    attestation = {
        "schema_version": 1,
        "attestation_id": f"att-{cell_id}-01",
        "custodian_id": "cust-verify-01",
        "source_origin": "authorized_custodian",
        "custodian_authorized": True,
        "revoked": False,
        "issued_ts": "2026-12-20T09:50:00.000Z",
        "expires_ts": "2026-12-20T12:00:00.000Z",
        "experiment_id": exp_id,
        "executor_repo": "bot",
        "batch_id": batch_id,
        "observation_id": OBS_ID,
        "cell_id": cell_id,
        "run_id": f"run-{cell_id}",
        "subject_kind": "run",
        "subject_id": f"run-{cell_id}",
        "role": "auditor",
        "visible_scope": "raw_content",
        "verification_method": "authorized_attestation",
        "input_digest": SHA_1,
        "output_digest": run1_out_dig,
        "presentation_digest": SHA_F,
        "output_revision": run1_out_rev,
        "material_digest": SHA_3,
        "evidence_digest": SHA_3,
        "deployment_verified_version": "dep-v1",
        "deployment_evidence_digest": SHA_D,
        "seed_verified": True,
        "seed_sent": 42,
        "isolation_verified": True,
        "observation_verified": True,
    }
    return c5_audit.audit_batch(pack, witness, (attestation,))


def test_blocker1_and_blocker4_real_audit_f4_and_synthetic() -> None:
    """Real Audit F4 omitted dispatch (cell_id=None) & synthetic blocking."""
    plan = _two_executor_plan()
    man_aud = _build_real_control_audit(plan, cell_id="cell-man")

    # BLOCKER-1 & BLOCKER-4: F4 omitted dispatch -> cell_id is None in ledger
    f4_aud = _build_real_bot_audit_custom(
        plan,
        cell_id="cell-bot",
        extra_observed_dispatch="disp-omitted-fail-99",
    )
    assert f4_aud.budget == "unverified"
    assert f4_aud.dispatch_ledger["disp-omitted-fail-99"]["cell_id"] is None

    f4_res = c5_inventory.reconcile(plan, (f4_aud,), (man_aud,))
    assert "bot:batch-01" in f4_res.blocked_batches
    assert "cmp-01" in f4_res.blocked_comparisons
    assert f4_res.batches["bot:batch-01"]["status"] != "verified"
    assert f4_res.full_cohort_releasable is False
    assert f4_res.admitted is False
    assert f4_res.scored_pairs == 0
    assert "cell-bot" not in f4_res.executor_partitions["bot"][
        "accepted_cells"
    ]

    # BLOCKER-4: Real synthetic Audit never verified or full_cohort_releasable
    syn_aud = _build_real_bot_audit_custom(
        plan, cell_id="cell-bot", observation_mode="synthetic"
    )
    syn_res = c5_inventory.reconcile(
        plan,
        (syn_aud,),
        (man_aud,),
        scores=(
            _make_score("cell-bot", score=1.0),
            _make_score("cell-man", score=0.5),
        ),
    )
    assert syn_res.dispositions["cell-bot"]["disposition"] == "synthetic_only"
    assert syn_res.dispositions["cell-bot"]["admitted"] is False
    assert syn_res.batches["bot:batch-01"]["status"] != "verified"
    assert syn_res.full_cohort_releasable is False
    assert syn_res.admitted is False
    assert syn_res.scored_pairs == 0

    # Real isolated=True Audit (tampered witness send digest) -> isolated batch
    iso_aud = _build_real_bot_audit_custom(
        plan, cell_id="cell-bot", corrupt_witness_send=True
    )
    assert iso_aud.isolated is True
    iso_res = c5_inventory.reconcile(plan, (iso_aud,), (man_aud,))
    assert iso_res.batches["bot:batch-01"]["status"] == "isolated"
    assert iso_res.dispositions["cell-bot"]["disposition"] == "isolated"
    assert "bot:batch-01" in iso_res.blocked_batches
    assert "cmp-01" in iso_res.blocked_comparisons
    assert len(iso_res.comparisons["cmp-01"]["reasons"]) > 0
    assert "cell-bot" not in iso_res.executor_partitions["bot"][
        "accepted_cells"
    ]

    # Sibling cell in a 2-cell batch blocked by isolated peer gets reasons
    plan_sib = _make_plan(
        batches=["batch-01"],
        scenarios=[
            _make_scenario("sc-01", question_id="q-001"),
            _make_scenario("sc-02", question_id="q-002"),
        ],
        cells=[
            _make_cell(
                "c-ok",
                scenario_id="sc-01",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
            _make_cell(
                "c-bad",
                scenario_id="sc-02",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
        ],
        comparisons=[],
    )
    sib_del = _make_delivery(
        plan_sib,
        executor_repo="bot",
        cell_snaps={
            "c-ok": _make_cell_snap("c-ok", arm_id="arm-a"),
            "c-bad": _make_cell_snap(
                "c-bad",
                scenario_id="sc-02",
                question_id="q-002",
                arm_id="arm-a",
                isolated=True,
                admitted=False,
                disposition="isolated",
                budget="unverified",
            ),
        },
    )
    sib_res = c5_inventory.reconcile(
        plan_sib,
        (sib_del,),
        (),
        scores=(_make_score("c-ok", score=0.9),),
    )
    assert sib_res.dispositions["c-ok"]["blocked"] is True
    assert sib_res.dispositions["c-ok"]["admitted"] is False
    assert len(sib_res.dispositions["c-ok"]["reasons"]) > 0
    assert "c-ok" not in sib_res.executor_partitions["bot"]["accepted_cells"]
    assert "c-bad" not in sib_res.executor_partitions["bot"]["accepted_cells"]


def test_blocker2_forged_admitted_contradictions_rejected() -> None:
    """Forged admitted=True cannot bypass mode, terminal, or batch budget."""
    plan = _two_executor_plan()
    valid_man = _make_delivery(
        plan,
        executor_repo="manuscript",
        cell_snaps={"cell-man": _make_cell_snap("cell-man", arm_id="arm-b")},
    )
    scores = (
        _make_score("cell-bot", score=0.9),
        _make_score("cell-man", score=0.8),
    )

    # (a) observation_mode=None with admitted=True
    none_mode = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                observation_mode=None,
                admitted=True,
            )
        },
    )
    r_none = c5_inventory.reconcile(
        plan, (none_mode,), (valid_man,), scores=scores
    )
    assert r_none.dispositions["cell-bot"]["admitted"] is False
    assert r_none.scored_pairs == 0
    assert r_none.admitted is False
    assert r_none.full_cohort_releasable is False
    assert "bot:batch-01" in r_none.blocked_batches
    assert "cell-bot" not in r_none.executor_partitions["bot"][
        "accepted_cells"
    ]

    # (b) progress_state="paused" (non-terminal) with admitted=True
    paused_cell = _make_cell_snap(
        "cell-bot",
        arm_id="arm-a",
        progress_state="paused",
        terminal_status=None,
        admitted=True,
    )
    paused_del = _make_delivery(
        plan, executor_repo="bot", cell_snaps={"cell-bot": paused_cell}
    )
    r_paused = c5_inventory.reconcile(
        plan, (paused_del,), (valid_man,), scores=scores
    )
    assert r_paused.dispositions["cell-bot"]["admitted"] is False
    assert r_paused.scored_pairs == 0
    assert r_paused.full_cohort_releasable is False
    assert "bot:batch-01" in r_paused.blocked_batches
    assert "cell-bot" not in r_paused.executor_partitions["bot"][
        "accepted_cells"
    ]

    # (c) upstream disposition="unverified" with admitted=True
    bad_disp = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                disposition="unverified",
                admitted=True,
            )
        },
    )
    r_bdisp = c5_inventory.reconcile(
        plan, (bad_disp,), (valid_man,), scores=scores
    )
    assert r_bdisp.dispositions["cell-bot"]["admitted"] is False
    assert r_bdisp.dispositions["cell-bot"]["disposition"] == "unverified"
    assert r_bdisp.scored_pairs == 0
    assert r_bdisp.full_cohort_releasable is False
    assert "bot:batch-01" in r_bdisp.blocked_batches
    assert "cell-bot" not in r_bdisp.executor_partitions["bot"][
        "accepted_cells"
    ]

    # (d) cell observed + admitted=True, but run has observation_mode=synthetic
    run_syn_del = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                observation_mode="observed",
                admitted=True,
                runs=[
                    _make_run_snap(
                        run_id="run-cell-bot", observation_mode="synthetic"
                    )
                ],
            )
        },
    )
    r_rsyn = c5_inventory.reconcile(
        plan, (run_syn_del,), (valid_man,), scores=scores
    )
    assert r_rsyn.dispositions["cell-bot"]["admitted"] is False
    assert r_rsyn.dispositions["cell-bot"]["disposition"] == "synthetic_only"
    assert r_rsyn.scored_pairs == 0
    assert r_rsyn.full_cohort_releasable is False
    assert "bot:batch-01" in r_rsyn.blocked_batches
    assert "cell-bot" not in r_rsyn.executor_partitions["bot"][
        "accepted_cells"
    ]

    # (e) deliv["budget"] == "unverified" while cell claims budget="verified"
    unver_batch = _make_delivery(
        plan,
        executor_repo="bot",
        budget="unverified",
        admitted=False,
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot", arm_id="arm-a", budget="verified", admitted=True
            )
        },
    )
    r_ub = c5_inventory.reconcile(
        plan, (unver_batch,), (valid_man,), scores=scores
    )
    assert r_ub.dispositions["cell-bot"]["admitted"] is False
    assert r_ub.dispositions["cell-bot"]["budget"] == "unverified"
    assert "bot:batch-01" in r_ub.blocked_batches
    assert r_ub.batches["bot:batch-01"]["status"] != "verified"
    assert r_ub.full_cohort_releasable is False
    assert r_ub.scored_pairs == 0

    # (f) budget_violated batch never gets status="verified"
    viol_del = _make_delivery(
        plan,
        executor_repo="bot",
        budget="violated",
        admitted=False,
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                budget="violated",
                disposition="budget_violated",
                admitted=False,
            )
        },
    )
    r_viol = c5_inventory.reconcile(
        plan, (viol_del,), (valid_man,), scores=scores
    )
    assert r_viol.batches["bot:batch-01"]["status"] == "budget_violated"
    assert r_viol.scored_pairs == 0

    # (g) Forged synthetic + admitted=True -> never admitted or contradictory
    syn_forged = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                observation_mode="synthetic",
                disposition="admitted_observed",
                admitted=True,
            )
        },
    )
    r_sf = c5_inventory.reconcile(
        plan, (syn_forged,), (valid_man,), scores=scores
    )
    assert r_sf.dispositions["cell-bot"]["disposition"] == "synthetic_only"
    assert r_sf.dispositions["cell-bot"]["admitted"] is False
    assert r_sf.scored_pairs == 0
    assert r_sf.admitted is False

    # (h) Forged runs=[] + admitted=True -> isolated with missing_business_run
    zero_runs = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot", arm_id="arm-a", runs=[], admitted=True
            )
        },
    )
    r_zr = c5_inventory.reconcile(
        plan, (zero_runs,), (valid_man,), scores=scores
    )
    assert r_zr.dispositions["cell-bot"]["disposition"] == "isolated"
    assert r_zr.dispositions["cell-bot"]["admitted"] is False
    assert r_zr.scored_pairs == 0
    assert any(
        rsn["code"] == "missing_business_run"
        for rsn in r_zr.dispositions["cell-bot"]["reasons"]
    )

    # (i) Mixed retry chain: synthetic Attempt 1 (failed) + observed Attempt 2
    mixed_retry = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                observation_mode="observed",
                disposition="admitted_observed",
                admitted=True,
                runs=[
                    _make_run_snap(
                        run_id="run-1",
                        business_attempt_no=1,
                        run_role="primary",
                        observation_mode="synthetic",
                        run_status="failed",
                        delivered=False,
                        output_digest=None,
                        output_version=None,
                    ),
                    _make_run_snap(
                        run_id="run-2",
                        business_attempt_no=2,
                        run_role="retry",
                        prior_run_id="run-1",
                        observation_mode="observed",
                        run_status="succeeded",
                        delivered=True,
                    ),
                ],
            )
        },
    )
    r_mix = c5_inventory.reconcile(
        plan, (mixed_retry,), (valid_man,), scores=scores
    )
    assert r_mix.dispositions["cell-bot"]["admitted"] is False
    assert r_mix.dispositions["cell-bot"]["disposition"] == "synthetic_only"
    assert r_mix.scored_pairs == 0
    assert r_mix.full_cohort_releasable is False
    assert "bot:batch-01" in r_mix.blocked_batches
    assert "cell-bot" not in r_mix.executor_partitions["bot"][
        "accepted_cells"
    ]


def test_blocker3_cycles_superseded_turns_and_multiturn_replay() -> None:
    """Detect prior_run_id cycles, turn forks, & align multi-turn/replay."""
    plan = _two_executor_plan()
    valid_man = _make_delivery(
        plan,
        executor_repo="manuscript",
        cell_snaps={"cell-man": _make_cell_snap("cell-man", arm_id="arm-b")},
    )
    valid_bot = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
    )

    # (a) Self-loop on single-control Manuscript cell
    self_loop_man = _make_delivery(
        plan,
        executor_repo="manuscript",
        cell_snaps={
            "cell-man": _make_cell_snap(
                "cell-man",
                arm_id="arm-b",
                runs=[
                    _make_run_snap(
                        run_id="run-self",
                        business_attempt_no=2,
                        run_role="retry",
                        prior_run_id="run-self",
                    )
                ],
            )
        },
    )
    r_sl = c5_inventory.reconcile(plan, (valid_bot,), (self_loop_man,))
    assert r_sl.dispositions["cell-man"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "retry_chain_cycle"
        for rsn in r_sl.dispositions["cell-man"]["reasons"]
    )

    # (b) Cross-turn directed cycle + stage_replay cycle
    replay_cycle = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                runs=[
                    _make_run_snap(run_id="run-1", business_attempt_no=1),
                    _make_run_snap(
                        run_id="rep-a",
                        business_attempt_no=1,
                        run_role="stage_replay",
                        prior_run_id="rep-b",
                        delivered=False,
                    ),
                    _make_run_snap(
                        run_id="rep-b",
                        business_attempt_no=1,
                        run_role="stage_replay",
                        prior_run_id="rep-a",
                        delivered=False,
                    ),
                ],
            )
        },
    )
    r_cyc = c5_inventory.reconcile(plan, (replay_cycle,), (valid_man,))
    assert r_cyc.dispositions["cell-bot"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "retry_chain_cycle"
        for rsn in r_cyc.dispositions["cell-bot"]["reasons"]
    )

    # (b2) Cross-turn directed cycle (turn-01 <-> turn-02)
    xturn_cycle = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                runs=[
                    _make_run_snap(
                        run_id="run-t1",
                        turn_id="turn-01",
                        turn_seq=1,
                        business_attempt_no=1,
                        run_role="primary",
                        prior_run_id="run-t2",
                    ),
                    _make_run_snap(
                        run_id="run-t2",
                        turn_id="turn-02",
                        turn_seq=2,
                        business_attempt_no=1,
                        run_role="primary",
                        prior_run_id="run-t1",
                        delivered=False,
                    ),
                ],
            )
        },
    )
    r_xtc = c5_inventory.reconcile(plan, (xturn_cycle,), (valid_man,))
    assert r_xtc.dispositions["cell-bot"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "retry_chain_cycle"
        for rsn in r_xtc.dispositions["cell-bot"]["reasons"]
    )

    # (b3) Superseded non-terminal attempt replaced by attempt 2
    nonterm_retry = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                runs=[
                    _make_run_snap(
                        run_id="run-1",
                        business_attempt_no=1,
                        run_role="primary",
                        progress_state="in_progress",
                        run_status="unknown",
                        delivered=False,
                        output_digest=None,
                        output_version=None,
                    ),
                    _make_run_snap(
                        run_id="run-2",
                        business_attempt_no=2,
                        run_role="retry",
                        prior_run_id="run-1",
                        delivered=True,
                        run_status="succeeded",
                    ),
                ],
            )
        },
    )
    r_ntr = c5_inventory.reconcile(plan, (nonterm_retry,), (valid_man,))
    assert r_ntr.dispositions["cell-bot"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "unplanned_rerun"
        for rsn in r_ntr.dispositions["cell-bot"]["reasons"]
    )

    # (c) Single-control retry without verified recovery evidence
    unver_rec_run = _make_run_snap(
        run_id="run-m-2",
        business_attempt_no=2,
        run_role="retry",
        prior_run_id="run-m-1",
    )
    unver_rec_run["evidence_levels"]["recovery"] = "digest_only"
    unver_rec_man = _make_delivery(
        plan,
        executor_repo="manuscript",
        cell_snaps={
            "cell-man": _make_cell_snap(
                "cell-man", arm_id="arm-b", runs=[unver_rec_run]
            )
        },
    )
    r_rec = c5_inventory.reconcile(plan, (valid_bot,), (unver_rec_man,))
    assert r_rec.dispositions["cell-man"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "recovery_unverified"
        for rsn in r_rec.dispositions["cell-man"]["reasons"]
    )

    # (d) Attempt 1 delivered=True, failed while Attempt 2 exists -> conflict
    deliv_fail = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                runs=[
                    _make_run_snap(
                        run_id="run-1",
                        business_attempt_no=1,
                        run_role="primary",
                        delivered=True,
                        run_status="failed",
                        output_digest=None,
                        output_version=None,
                    ),
                    _make_run_snap(
                        run_id="run-2",
                        business_attempt_no=2,
                        run_role="retry",
                        prior_run_id="run-1",
                        delivered=False,
                        run_status="succeeded",
                    ),
                ],
            )
        },
    )
    r_df = c5_inventory.reconcile(plan, (deliv_fail,), (valid_man,))
    assert r_df.dispositions["cell-bot"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "conflicting_final_versions"
        for rsn in r_df.dispositions["cell-bot"]["reasons"]
    )

    # (e) Two distinct turn_ids sharing turn_seq=1 -> retry_chain_fork
    fork_turns = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                runs=[
                    _make_run_snap(
                        run_id="run-1a", turn_id="turn-1a", turn_seq=1
                    ),
                    _make_run_snap(
                        run_id="run-1b",
                        turn_id="turn-1b",
                        turn_seq=1,
                        delivered=False,
                    ),
                ],
            )
        },
    )
    r_ft = c5_inventory.reconcile(plan, (fork_turns,), (valid_man,))
    assert r_ft.dispositions["cell-bot"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "retry_chain_fork"
        for rsn in r_ft.dispositions["cell-bot"]["reasons"]
    )

    # (f) turn_seq=3 exceeds scenario max_turns=2
    over_turn = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                runs=[
                    _make_run_snap(
                        run_id="run-t3", turn_id="turn-03", turn_seq=3
                    )
                ],
            )
        },
    )
    r_ot = c5_inventory.reconcile(plan, (over_turn,), (valid_man,))
    assert r_ot.dispositions["cell-bot"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "max_turns_exceeded"
        for rsn in r_ot.dispositions["cell-bot"]["reasons"]
    )

    # (g) Real Audit multi-turn (t1 delivered, t2 failed) & stage_replay match
    mt_aud = _build_real_bot_audit_custom(
        plan, cell_id="cell-bot", second_turn_failed=True
    )
    man_aud = _build_real_control_audit(plan, cell_id="cell-man")
    r_mt = c5_inventory.reconcile(plan, (mt_aud,), (man_aud,))
    assert not any(
        rsn["code"] == "conflicting_final_versions"
        for rsn in r_mt.dispositions["cell-bot"]["reasons"]
    )

    rep_aud = _build_real_bot_audit_custom(
        plan, cell_id="cell-bot", with_stage_replay_only=True
    )
    r_rep = c5_inventory.reconcile(plan, (rep_aud,), (man_aud,))
    assert not any(
        rsn["code"] == "conflicting_final_versions"
        for rsn in r_rep.dispositions["cell-bot"]["reasons"]
    )


def test_major1_to_major4_and_minor_hardening() -> None:
    """Cover projection_digest=None, strict schema, conflict, stream, minor."""
    plan = _two_executor_plan()
    bot_aud = _build_real_bot_audit(plan, cell_id="cell-bot")
    man_aud = _build_real_control_audit(plan, cell_id="cell-man")
    bot_del = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
    )
    man_del = _make_delivery(
        plan,
        executor_repo="manuscript",
        cell_snaps={"cell-man": _make_cell_snap("cell-man", arm_id="arm-b")},
    )

    # MINOR-2: dead "has_delivered" never leaks into dispositions[*]["runs"]
    clean = c5_inventory.reconcile(plan, (bot_del,), (man_del,))
    for run in clean.dispositions["cell-bot"]["runs"]:
        assert "has_delivered" not in run

    # MAJOR-1: projection_digest=None on planned batch -> isolated
    no_proj = _make_delivery(
        plan,
        executor_repo="bot",
        projection_digest=None,
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
    )
    r_np = c5_inventory.reconcile(plan, (no_proj,), (man_del,))
    assert r_np.dispositions["cell-bot"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "missing_projection_digest"
        for rsn in r_np.dispositions["cell-bot"]["reasons"]
    )

    # MAJOR-2: bool-as-int in Audit.to_dict() (even with recomputed digest)
    bad_aud_dict = bot_aud.to_dict()
    bad_aud_dict["charged"] = True
    body = {k: v for k, v in bad_aud_dict.items() if k != "audit_digest"}
    bad_aud_dict["audit_digest"] = audit_common.canonical_json_digest(body)
    with pytest.raises(c5_inventory.InventoryError) as exc_bi:
        c5_inventory.reconcile(plan, (bad_aud_dict,), (man_aud,))
    assert exc_bi.value.code == "invalid_format"
    assert exc_bi.value.__cause__ is None

    # MAJOR-2: bool-as-int in dispatch_ledger & stream_ledger
    bad_dl = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
        dispatch_ledger={
            "disp-1": {
                "dispatch_id": "disp-1",
                "cell_id": "cell-bot",
                "attempt_no": True,
            }
        },
    )
    with pytest.raises(c5_inventory.InventoryError):
        c5_inventory.reconcile(plan, (bad_dl,), (man_del,))

    bad_sl = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
        stream_ledger={
            "cell-bot:p1:s1": {
                "cell_id": "cell-bot",
                "producer_id": "p1",
                "stream_id": "s1",
                "delivery_last_seq": True,
            }
        },
    )
    with pytest.raises(c5_inventory.InventoryError):
        c5_inventory.reconcile(plan, (bad_sl,), (man_del,))

    # MAJOR-2: invalid score_id, unsafe reasons[].path, & unknown global code
    bad_sc = _make_score("cell-bot", score=0.5)
    bad_sc["score_id"] = "bad score id!"
    with pytest.raises(c5_inventory.InventoryError):
        c5_inventory.reconcile(
            plan, (bot_del,), (man_del,), scores=(bad_sc,)
        )

    bad_path_del = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
        reasons=[
            {
                "code": "witness_unverified",
                "path": "/home/user/.env/secret",
                "object_kind": "batch",
                "object_id": "bot:batch-01",
            }
        ],
    )
    with pytest.raises(c5_inventory.InventoryError):
        c5_inventory.reconcile(plan, (bad_path_del,), (man_del,))

    with pytest.raises(c5_inventory.InventoryError):
        c5_inventory.reconcile(
            plan,
            (bot_del,),
            (man_del,),
            global_integrity={
                "schema_version": 1,
                "reason_codes": ["non_global_code_typo"],
            },
        )

    # MAJOR-3: conflicting revisions never emit missing_delivery / score_no_del
    bot_r2 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_revision=2,
        cell_snaps={
            "cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a"),
            "cell-man": _make_cell_snap("cell-man", arm_id="arm-b"),
        },
    )
    r_conf = c5_inventory.reconcile(
        plan,
        (bot_del, bot_r2),
        (man_del,),
        scores=(_make_score("cell-bot", score=0.9),),
    )
    c_codes = {
        rsn["code"] for rsn in r_conf.dispositions["cell-bot"]["reasons"]
    }
    assert "multiple_batch_revisions" in c_codes
    assert "missing_delivery" not in c_codes
    assert "missing_cell_in_batch" not in c_codes
    assert "score_without_delivery" not in c_codes
    assert any(rsn["code"] == "wrong_executor" for rsn in r_conf.reasons)
    assert len(r_conf.comparisons["cmp-01"]["reasons"]) > 0
    assert "cell-bot" not in r_conf.executor_partitions["bot"][
        "accepted_cells"
    ]

    # MAJOR-3: wrong-channel delivery adds wrong_executor to top-level reasons
    r_wc = c5_inventory.reconcile(plan, (man_del,), (bot_del,))
    assert any(rsn["code"] == "wrong_executor" for rsn in r_wc.reasons)

    # MAJOR-4: different witness_source_origin on real Audit is conflict
    alt_orig_aud = _build_real_bot_audit_custom(
        plan,
        cell_id="cell-bot",
        witness_source_origin="egress_gateway",
    )
    r_orig = c5_inventory.reconcile(plan, (bot_aud, alt_orig_aud), (man_aud,))
    assert r_orig.idempotent_retransmissions == 0
    assert r_orig.dispositions["cell-bot"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "conflicting_batch_content"
        for rsn in r_orig.dispositions["cell-bot"]["reasons"]
    )

    # MAJOR-4: cross-batch duplicate stream_id with SAME cell_id + MINOR-3
    plan_2b = _make_plan(
        batches=["batch-01", "batch-02"],
        scenarios=[
            _make_scenario("sc-01", question_id="q-001"),
            _make_scenario("sc-02", question_id="q-002"),
        ],
        cells=[
            _make_cell(
                "c1",
                scenario_id="sc-01",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
            _make_cell(
                "c2",
                scenario_id="sc-02",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-02",
            ),
        ],
        comparisons=[],
    )
    b1_st = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-01",
        cell_snaps={"c1": _make_cell_snap("c1", arm_id="arm-a")},
        stream_ledger={
            "c1:p1:s-dup": {
                "cell_id": "c1",
                "producer_id": "p1",
                "stream_id": "s-dup",
            }
        },
    )
    b2_st = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-02",
        cell_snaps={
            "c2": _make_cell_snap(
                "c2", scenario_id="sc-02", question_id="q-002", arm_id="arm-a"
            )
        },
        stream_ledger={
            "c1:p1:s-dup": {
                "cell_id": "c1",
                "producer_id": "p1",
                "stream_id": "s-dup",
            }
        },
    )
    r_st = c5_inventory.reconcile(plan_2b, (b1_st, b2_st), ())
    assert "bot:batch-01" in r_st.blocked_batches
    assert "bot:batch-02" in r_st.blocked_batches
    assert any(
        rsn["code"] == "cross_batch_stream_conflict" for rsn in r_st.reasons
    )

    # MAJOR-4: out-of-partition dispatch_ledger & stream_ledger cell_id
    b1_oop = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-01",
        cell_snaps={"c1": _make_cell_snap("c1", arm_id="arm-a")},
        dispatch_ledger={
            "disp-foreign": {"dispatch_id": "disp-foreign", "cell_id": "c2"}
        },
        stream_ledger={
            "c2:p1:s-foreign": {
                "cell_id": "c2",
                "producer_id": "p1",
                "stream_id": "s-foreign",
            }
        },
    )
    r_oop = c5_inventory.reconcile(plan_2b, (b1_oop,), ())
    oop_codes = {rsn["code"] for rsn in r_oop.reasons}
    assert "dispatch_cell_out_of_partition" in oop_codes
    assert "stream_cell_out_of_partition" in oop_codes
    assert "bot:batch-01" in r_oop.blocked_batches
    assert r_oop.dispositions["c2"]["disposition"] == "isolated"

    # MAJOR-3: conflicted revision containing same-executor wrong-batch cell
    b1_ok_2b = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-01",
        cell_snaps={"c1": _make_cell_snap("c1", arm_id="arm-a")},
    )
    b1_r2_wb = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "c1": _make_cell_snap("c1", arm_id="arm-a"),
            "c2": _make_cell_snap(
                "c2", scenario_id="sc-02", question_id="q-002", arm_id="arm-a"
            ),
        },
    )
    r_cwb = c5_inventory.reconcile(plan_2b, (b1_ok_2b, b1_r2_wb), ())
    assert any(rsn["code"] == "wrong_batch_delivery" for rsn in r_cwb.reasons)
    assert r_cwb.dispositions["c2"]["disposition"] == "isolated"

    # MINOR-3: single bad batch plan_digest does not mask missing batch-02
    b1_bad_pd = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-01",
        plan_digest=SHA_F,
        cell_snaps={"c1": _make_cell_snap("c1", arm_id="arm-a")},
    )
    r_pd = c5_inventory.reconcile(plan_2b, (b1_bad_pd,), ())
    assert r_pd.global_blocked is False
    assert r_pd.dispositions["c1"]["disposition"] == "isolated"
    assert r_pd.dispositions["c2"]["disposition"] == "missing_delivery"

    # MINOR-3: compromised_exporter_ids fail-closes unknown exporter_id=None
    b1_no_exp = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-01",
        exporter_id=None,
        cell_snaps={"c1": _make_cell_snap("c1", arm_id="arm-a")},
    )
    b2_clean_exp = _make_delivery(
        plan_2b,
        executor_repo="bot",
        batch_id="batch-02",
        exporter_id="exp-clean",
        cell_snaps={
            "c2": _make_cell_snap(
                "c2", scenario_id="sc-02", question_id="q-002", arm_id="arm-a"
            )
        },
    )
    r_ce = c5_inventory.reconcile(
        plan_2b,
        (b1_no_exp, b2_clean_exp),
        (),
        global_integrity={
            "schema_version": 1,
            "compromised_exporter_ids": ["exp-bad"],
        },
    )
    assert "bot:batch-01" in r_ce.blocked_batches
    assert "bot:batch-02" not in r_ce.blocked_batches

    # MINOR-3: joint_blind tracks exact pairs inside same comparison_id
    jb_plan = _make_plan(
        batches=["batch-01"],
        scenarios=[
            _make_scenario("sc-01", question_id="q-001"),
            _make_scenario("sc-02", question_id="q-001"),
        ],
        cells=[
            _make_cell(
                "c-left",
                scenario_id="sc-01",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
            _make_cell(
                "c-right-1",
                scenario_id="sc-01",
                arm_id="arm-b",
                executor_repo="manuscript",
                batch_id="batch-01",
            ),
            _make_cell(
                "c-right-2",
                scenario_id="sc-02",
                arm_id="arm-b",
                executor_repo="manuscript",
                batch_id="batch-01",
            ),
        ],
        comparisons=[
            _make_comparison(
                "cmp-multi",
                [("c-left", "c-right-1"), ("c-left", "c-right-2")],
            )
        ],
        evaluation_form="joint_blind",
    )
    jb_bot = _make_delivery(
        jb_plan,
        executor_repo="bot",
        cell_snaps={"c-left": _make_cell_snap("c-left", arm_id="arm-a")},
    )
    jb_man = _make_delivery(
        jb_plan,
        executor_repo="manuscript",
        cell_snaps={
            "c-right-1": _make_cell_snap("c-right-1", arm_id="arm-b"),
            "c-right-2": _make_cell_snap(
                "c-right-2", scenario_id="sc-02", arm_id="arm-b"
            ),
        },
    )
    jb_res = c5_inventory.reconcile(
        jb_plan,
        (jb_bot,),
        (jb_man,),
        scores=(_make_joint_verdict("cmp-multi", "c-left", "c-right-1"),),
    )
    assert jb_res.planned_pairs == 2 and jb_res.scored_pairs == 1
    assert jb_res.dispositions["c-right-1"]["disposition"] == "admitted_scored"
    assert jb_res.dispositions["c-right-2"]["disposition"] == "unscored"
    assert jb_res.dispositions["c-left"]["disposition"] == "unscored"


def test_round2_major_and_minor_regressions() -> None:
    """Cover R2-MAJOR-2/3 and R2-MINOR-1/2 regressions."""
    # R2-MAJOR-2: colon-containing valid IDs (cell::01, cell:-1) in
    # missing_streams pass verify_audit_integrity & reconcile round-trip
    colon_plan = _make_plan(
        batches=["batch-01"],
        scenarios=[_make_scenario("sc-01", question_id="q-001")],
        cells=[
            _make_cell(
                "cell::01",
                scenario_id="sc-01",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
            _make_cell(
                "cell:-1",
                scenario_id="sc-01",
                arm_id="arm-b",
                executor_repo="manuscript",
                batch_id="batch-01",
            ),
        ],
        comparisons=[
            _make_comparison("cmp-01", [("cell::01", "cell:-1")])
        ],
    )
    bot_colon_aud = _build_real_bot_audit_custom(
        colon_plan,
        cell_id="cell::01",
        extra_missing_stream=("bot-worker::2", "stream:-02"),
    )
    assert "cell::01:bot-worker::2:stream:-02" in bot_colon_aud.missing_streams
    man_colon_aud = _build_real_control_audit(colon_plan, cell_id="cell:-1")
    bot_colon_dict = bot_colon_aud.to_dict()
    assert c5_audit.verify_audit_integrity(bot_colon_dict) == (
        bot_colon_aud.audit_digest
    )
    r_colon = c5_inventory.reconcile(
        colon_plan, (bot_colon_dict,), (man_colon_aud.to_dict(),)
    )
    assert r_colon.expected == 2 and r_colon.counted == 2
    assert "bot:batch-01" in r_colon.blocked_batches

    # Invalid stream labels (empty segment, illegal char, too few colons, >386)
    for bad_label in (
        ":p1:s1",
        "bad id:p1:s1",
        "only:one",
        "a" * 130 + ":p1:s1",
    ):
        tampered = dict(bot_colon_dict)
        tampered["missing_streams"] = [bad_label]
        body = {k: v for k, v in tampered.items() if k != "audit_digest"}
        tampered["audit_digest"] = audit_common.canonical_json_digest(body)
        with pytest.raises(c5_audit.AuditError) as exc_sl:
            c5_audit.verify_audit_integrity(tampered)
        assert exc_sl.value.code == "invalid_format"

    # R2-MAJOR-3: pair status is "blocked" (never "both_missing_delivery")
    # when both sides are isolated by conflicting revisions or swapped delivery
    plan = _two_executor_plan()
    bot_r1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_revision=1,
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
    )
    bot_r2 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_revision=2,
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
    )
    man_r1 = _make_delivery(
        plan,
        executor_repo="manuscript",
        batch_revision=1,
        cell_snaps={"cell-man": _make_cell_snap("cell-man", arm_id="arm-b")},
    )
    man_r2 = _make_delivery(
        plan,
        executor_repo="manuscript",
        batch_revision=2,
        cell_snaps={"cell-man": _make_cell_snap("cell-man", arm_id="arm-b")},
    )
    r_both_conf = c5_inventory.reconcile(
        plan, (bot_r1, bot_r2), (man_r1, man_r2)
    )
    assert r_both_conf.comparisons["cmp-01"]["pairs"][0]["status"] == "blocked"

    # Swapped cross-executor delivery -> both isolated -> "blocked"
    bot_swapped = _make_delivery(
        plan,
        executor_repo="bot",
        cell_snaps={"cell-man": _make_cell_snap("cell-man", arm_id="arm-b")},
    )
    man_swapped = _make_delivery(
        plan,
        executor_repo="manuscript",
        cell_snaps={"cell-bot": _make_cell_snap("cell-bot", arm_id="arm-a")},
    )
    r_swapped = c5_inventory.reconcile(plan, (bot_swapped,), (man_swapped,))
    assert r_swapped.comparisons["cmp-01"]["pairs"][0]["status"] == "blocked"

    # True missing delivery on both sides remains "both_missing_delivery"
    r_true_miss = c5_inventory.reconcile(plan, (), ())
    assert (
        r_true_miss.comparisons["cmp-01"]["pairs"][0]["status"]
        == "both_missing_delivery"
    )

    # R2-MINOR-1: multi-turn single-control retry cannot point prior_run_id
    # to another turn's run_id within the same cell
    xturn_ctrl = _make_delivery(
        plan,
        executor_repo="manuscript",
        cell_snaps={
            "cell-man": _make_cell_snap(
                "cell-man",
                arm_id="arm-b",
                runs=[
                    _make_run_snap(
                        run_id="run-t1",
                        turn_id="turn-01",
                        turn_seq=1,
                        business_attempt_no=1,
                        run_role="primary",
                        prior_run_id=None,
                        delivered=False,
                    ),
                    _make_run_snap(
                        run_id="run-t2",
                        turn_id="turn-02",
                        turn_seq=2,
                        business_attempt_no=2,
                        run_role="retry",
                        prior_run_id="run-t1",
                        delivered=True,
                    ),
                ],
            )
        },
    )
    r_xt_ctrl = c5_inventory.reconcile(plan, (bot_r1,), (xturn_ctrl,))
    assert r_xt_ctrl.dispositions["cell-man"]["disposition"] == "isolated"
    assert any(
        rsn["code"] == "retry_chain_broken"
        for rsn in r_xt_ctrl.dispositions["cell-man"]["reasons"]
    )

    # R2-MINOR-2: top-level r.reasons is a superset of every cell's reasons
    # (including upstream csnap["reasons"] & batch_blocked fallback)
    up_reason = {
        "code": "upstream_custom_warning",
        "path": "cells.cell-bot",
        "object_kind": "cell",
        "object_id": "cell-bot",
    }
    bot_up_rsn = _make_delivery(
        plan,
        executor_repo="bot",
        reasons=[],
        cell_snaps={
            "cell-bot": _make_cell_snap(
                "cell-bot",
                arm_id="arm-a",
                disposition="missing_evidence",
                admitted=False,
                reasons=[up_reason],
            )
        },
    )
    r_up = c5_inventory.reconcile(plan, (bot_up_rsn,), (man_r1,))
    top_set = {tuple(sorted(r.items())) for r in r_up.reasons}
    for c_entry in r_up.dispositions.values():
        for cr in c_entry["reasons"]:
            assert tuple(sorted(cr.items())) in top_set

    plan_2c = _make_plan(
        batches=["batch-01"],
        scenarios=[
            _make_scenario("sc-01", question_id="q-001"),
            _make_scenario("sc-02", question_id="q-002"),
        ],
        cells=[
            _make_cell(
                "c-ok",
                scenario_id="sc-01",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
            _make_cell(
                "c-bad",
                scenario_id="sc-02",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
        ],
        comparisons=[],
    )
    del_2c = _make_delivery(
        plan_2c,
        executor_repo="bot",
        reasons=[],
        cell_snaps={
            "c-ok": _make_cell_snap("c-ok", arm_id="arm-a"),
            "c-bad": _make_cell_snap(
                "c-bad",
                scenario_id="sc-02",
                question_id="q-002",
                arm_id="arm-a",
                isolated=True,
                admitted=False,
                disposition="isolated",
                budget="verified",
            ),
        },
    )
    r_2c = c5_inventory.reconcile(plan_2c, (del_2c,), ())
    top_2c = {tuple(sorted(r.items())) for r in r_2c.reasons}
    for c_entry in r_2c.dispositions.values():
        for cr in c_entry["reasons"]:
            assert tuple(sorted(cr.items())) in top_2c
