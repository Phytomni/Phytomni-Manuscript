"""Independent tests for C5 Task 24: revision intake and new analysis locks."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import socket
from typing import Any

import pytest

from scripts import audit_common
from scripts import c5_audit
from scripts import c5_digests
from scripts import c5_inventory
from scripts import c5_plan
from scripts import c5_reader
from scripts import c5_revisions


SHA_1 = "1" * 64
SHA_2 = "2" * 64
SHA_3 = "3" * 64
SHA_4 = "4" * 64
SHA_5 = "5" * 64
SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
SHA_D = "d" * 64
SHA_E = "e" * 64
SHA_F = "f" * 64
COMMIT_1 = "1" * 40
COMMIT_2 = "2" * 40
COMMIT_3 = "3" * 40
COMMIT_4 = "4" * 40

EXP_ID = "exp-rev-01"
OBS_1 = "obs-01"
OBS_2 = "obs-02"
CUTOFF_1 = "2026-12-20T10:05:00.000Z"
CUTOFF_2 = "2026-12-20T12:05:00.000Z"
FACT_BEFORE_1 = "2026-12-20T10:02:00.000Z"
FACT_AFTER_1 = "2026-12-20T10:09:00.000Z"
EXPORT_V1 = "2026-12-20T10:06:00.000Z"
EXPORT_V2 = "2026-12-20T10:20:00.000Z"
EXPORT_V3 = "2026-12-20T10:35:00.000Z"
SECRET_GOLD = "SECRET_GOLD_SENTINEL_99123"
SECRET_REV = "SECRET_REVIEWER_SENTINEL_88412"
SECRET_LABEL = "SECRET_PRIVATE_ARM_LABEL_77311"


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        socket.socket,
        "connect",
        lambda *_: pytest.fail("Unexpected real network socket access"),
    )


# ---------------------------------------------------------------------------
# Deterministic synthetic builders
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
    intervention_scope: str = "full_workflow",
) -> dict[str, Any]:
    return {
        "arm_id": arm_id,
        "arm_label_private": label,
        "requested_config": f"cfg-{arm_id}",
        "workflow_profile": "wf-chat-v1",
        "model_profile": model_profile,
        "intervention_scope": intervention_scope,
        "stage_key": None,
        "evidence_mode": "fixed_evidence",
        "execution_mode": "controlled_experiment",
        "entry_mode": "direct_agent",
        "randomness_protocol": "seed_controlled",
    }


def _make_scenario(
    scenario_id: str, *, question_id: str = "q-001"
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
        "budget_policy": _budget_policy(),
        "gold": {"answer": SECRET_GOLD},
        "reviewers": [SECRET_REV],
    }


def _make_cell(
    cell_id: str,
    *,
    scenario_id: str,
    arm_id: str,
    executor_repo: str = "bot",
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


def _make_f5_plan(
    *,
    evaluation_form: str = "single_answer",
    cross_executor: bool = False,
) -> c5_plan.Row:
    """Two-batch F5 plan: cell-a shared by p1 (same batch) & p2 (cross)."""
    man_exec = "manuscript" if cross_executor else "bot"
    raw = {
        "schema_version": 1,
        "plan_protocol_version": "c5-plan-v1",
        "experiment_id": EXP_ID,
        "plan_version": "plan-v1",
        "batches": ["batch-01", "batch-02"],
        "arms": [
            _make_arm("arm-a", label=f"{SECRET_LABEL}-a"),
            _make_arm(
                "arm-b",
                label=f"{SECRET_LABEL}-b",
                model_profile="model-b",
            ),
            _make_arm(
                "arm-c",
                label=f"{SECRET_LABEL}-c",
                model_profile="model-c",
                intervention_scope=(
                    "external_nl2sql" if cross_executor else "full_workflow"
                ),
            ),
        ],
        "scenarios": [_make_scenario("sc-01", question_id="q-001")],
        "cells": [
            _make_cell(
                "cell-a",
                scenario_id="sc-01",
                arm_id="arm-a",
                executor_repo="bot",
                batch_id="batch-01",
            ),
            _make_cell(
                "cell-b",
                scenario_id="sc-01",
                arm_id="arm-b",
                executor_repo="bot",
                batch_id="batch-01",
            ),
            _make_cell(
                "cell-c",
                scenario_id="sc-01",
                arm_id="arm-c",
                executor_repo=man_exec,
                batch_id="batch-02",
            ),
        ],
        "comparisons": [
            _make_comparison(
                "p1",
                [("cell-a", "cell-b")],
                arm_a_id="arm-a",
                arm_b_id="arm-b",
            ),
            _make_comparison(
                "p2",
                [("cell-a", "cell-c")],
                arm_a_id="arm-a",
                arm_b_id="arm-c",
            ),
        ],
        "retry_and_output_rules": {
            "max_business_attempts": 2,
            "canonical_output_role": "final_answer",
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


def _make_run_snap(
    *,
    run_id: str,
    config_digest: str = SHA_3,
    input_digest: str = SHA_1,
    output_digest: str = SHA_4,
    output_version: str = "out-v1",
    presentation_digest: str = SHA_F,
    receipt_digest: str = SHA_2,
    progress_state: str = "terminal",
    run_status: str = "succeeded",
    admitted: bool = True,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "business_attempt_no": 1,
        "run_role": "primary",
        "turn_id": "turn-01",
        "turn_seq": 1,
        "prior_run_id": None,
        "delivered": True,
        "output_role": "final_answer",
        "observation_mode": "observed",
        "progress_state": progress_state,
        "run_status": run_status,
        "receipt_digest": receipt_digest,
        "config_digest": config_digest,
        "input_digest": input_digest,
        "output_digest": output_digest,
        "output_version": output_version,
        "presentation_digest": presentation_digest,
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
    arm_id: str,
    run_id: str | None = None,
    progress_state: str = "terminal",
    terminal_status: str | None = "succeeded",
    disposition: str = "admitted_observed",
    admitted: bool = True,
    isolated: bool = False,
    budget: str = "verified",
    runs: list[dict[str, Any]] | None = None,
    presentation_digest: str = SHA_F,
    output_digest: str = SHA_4,
    output_version: str = "out-v1",
    config_digest: str = SHA_3,
) -> dict[str, Any]:
    if progress_state == "not_run":
        terminal_status = None
        obs_mode: str | None = None
        disposition = "not_run"
        admitted = False
        run_list: list[dict[str, Any]] = [] if runs is None else runs
    else:
        obs_mode = "observed"
        run_list = (
            [
                _make_run_snap(
                    run_id=run_id or f"run-{cell_id}",
                    presentation_digest=presentation_digest,
                    output_digest=output_digest,
                    output_version=output_version,
                    config_digest=config_digest,
                    progress_state=progress_state,
                    run_status=terminal_status or "unknown",
                    admitted=admitted,
                )
            ]
            if runs is None
            else runs
        )
    return {
        "cell_id": cell_id,
        "scenario_id": "sc-01",
        "question_id": "q-001",
        "replicate_id": "rep-1",
        "arm_id": arm_id,
        "progress_state": progress_state,
        "terminal_status": terminal_status,
        "observation_mode": obs_mode,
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
        "reasons": [],
    }


def _make_delivery(
    plan: c5_plan.Row,
    *,
    executor_repo: str,
    batch_id: str,
    batch_revision: int,
    observation_id: str = OBS_1,
    cell_snaps: dict[str, dict[str, Any]],
    manifest_sha256: str | None = None,
    cutoff_ts: str = CUTOFF_1,
    witness_verified: bool = True,
    isolated: bool = False,
    budget: str = "verified",
    exporter_id: str | None = None,
    exporter_verified: bool = True,
) -> dict[str, Any]:
    exp_id = str(plan["experiment_id"])
    plan_digest = str(plan["plan_digest"])
    proj_digest = str(
        c5_plan.project(plan, executor_repo, batch_id)["projection_digest"]
    )
    m_sha = manifest_sha256 or audit_common.canonical_json_digest(
        {
            "experiment_id": exp_id,
            "executor_repo": executor_repo,
            "observation_id": observation_id,
            "batch_id": batch_id,
            "batch_revision": batch_revision,
            "cutoff_ts": cutoff_ts,
            "cells": sorted(cell_snaps.keys()),
            "runs": {
                k: [
                    (
                        r["run_id"],
                        r["config_digest"],
                        r["output_digest"],
                        r["output_version"],
                        r["presentation_digest"],
                    )
                    for r in v["runs"]
                ]
                for k, v in sorted(cell_snaps.items())
            },
        }
    )
    receipt_keys: dict[str, dict[str, Any]] = {}
    for cid, snap in sorted(cell_snaps.items()):
        chosen = snap["runs"][-1] if snap["runs"] else None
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
                None if chosen is None else chosen["receipt_digest"]
            ),
            "config_digest": (
                None
                if chosen is None or executor_repo == "manuscript"
                else chosen["config_digest"]
            ),
            "input_digest": (
                None if chosen is None else chosen["input_digest"]
            ),
            "output_digest": (
                None if chosen is None else chosen["output_digest"]
            ),
            "output_version": (
                None if chosen is None else chosen["output_version"]
            ),
            "presentation_digest": (
                None if chosen is None else chosen["presentation_digest"]
            ),
            "witness_ref": f"wit-{executor_repo}-{batch_id}",
        }
        receipt_keys[cid] = {
            **rk_body,
            "receipt_key_digest": audit_common.canonical_json_digest(rk_body),
        }
    admitted = (
        witness_verified
        and not isolated
        and budget == "verified"
        and bool(cell_snaps)
        and all(c["admitted"] for c in cell_snaps.values())
    )
    out: dict[str, Any] = {
        "schema_version": 1,
        "source_kind": (
            "bot_pack" if executor_repo == "bot" else "manuscript_control"
        ),
        "experiment_id": exp_id,
        "executor_repo": executor_repo,
        "observation_id": observation_id,
        "batch_id": batch_id,
        "batch_revision": batch_revision,
        "plan_digest": plan_digest,
        "projection_digest": proj_digest,
        "manifest_sha256": m_sha,
        "cutoff_ts": cutoff_ts,
        "witness_ref": f"wit-{executor_repo}-{batch_id}",
        "witness_verified": witness_verified,
        "budget": budget,
        "admitted": admitted,
        "isolated": isolated,
        "exporter_verified": exporter_verified,
        "authority_verified": True,
        "identity_verified": True,
        "dispositions": cell_snaps,
        "receipt_keys": receipt_keys,
        "reasons": [],
    }
    if exporter_id is not None:
        out["exporter_id"] = exporter_id
    return out


def _make_reg_entry(
    delivery: dict[str, Any] | c5_audit.Audit,
    *,
    prior_manifest_sha256: str | None = None,
    prior_observation_manifest_sha256: str | None = None,
    exported_ts: str = EXPORT_V1,
    cutoff_ts: str | None = None,
    revision_reason: str | None = None,
    revision_evidence_refs: list[str] | None = None,
    changed_cell_ids: list[str] | None = None,
    visible_changed_cell_ids: list[str] | None = None,
    fact_latest_ts: str | None = FACT_BEFORE_1,
    fact_timing_verified: bool | None = None,
    root_cause_scope: str = "batch_local",
    root_cause_verified: bool = True,
    root_cause_affected_batches: list[str] | None = None,
    known_defective: bool = False,
    defect_reason: str | None = None,
    new_execution_detected: bool = False,
    manifest_raw_sha256: str | None = None,
) -> dict[str, Any]:
    if isinstance(delivery, c5_audit.Audit):
        exp_id = delivery.experiment_id
        obs_id = delivery.observation_id
        exec_repo = delivery.executor_repo
        batch_id = delivery.batch_id
        batch_rev = delivery.batch_revision
        m_sha = manifest_raw_sha256 or delivery.manifest_sha256
        c_ts = cutoff_ts or delivery.cutoff_ts
    else:
        exp_id = str(delivery["experiment_id"])
        obs_id = str(delivery["observation_id"])
        exec_repo = str(delivery["executor_repo"])
        batch_id = str(delivery["batch_id"])
        batch_rev = int(delivery["batch_revision"])
        m_sha = manifest_raw_sha256 or str(delivery["manifest_sha256"])
        c_ts = cutoff_ts or str(delivery["cutoff_ts"])

    entry: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "observation_id": obs_id,
        "executor_repo": exec_repo,
        "batch_id": batch_id,
        "batch_revision": batch_rev,
        "manifest_raw_sha256": m_sha,
        "prior_manifest_sha256": prior_manifest_sha256,
        "cutoff_ts": c_ts,
        "exported_ts": exported_ts,
        "audit": delivery,
        "root_cause_scope": root_cause_scope,
        "root_cause_verified": root_cause_verified,
        "known_defective": known_defective,
        "new_execution_detected": new_execution_detected,
    }
    if prior_observation_manifest_sha256 is not None:
        entry["prior_observation_manifest_sha256"] = (
            prior_observation_manifest_sha256
        )
    if revision_reason is not None:
        entry["revision_reason"] = revision_reason
    if revision_evidence_refs is not None:
        entry["revision_evidence_refs"] = list(revision_evidence_refs)
    if changed_cell_ids is not None:
        entry["changed_cell_ids"] = list(changed_cell_ids)
    if visible_changed_cell_ids is not None:
        entry["visible_changed_cell_ids"] = list(visible_changed_cell_ids)
    if fact_latest_ts is not None:
        entry["fact_latest_ts"] = fact_latest_ts
    if fact_timing_verified is not None:
        entry["fact_timing_verified"] = fact_timing_verified
    if root_cause_affected_batches is not None:
        entry["root_cause_affected_batches"] = list(
            root_cause_affected_batches
        )
    if defect_reason is not None:
        entry["defect_reason"] = defect_reason
    return entry


def _sel(
    batch_id: str,
    batch_revision: int,
    *,
    executor_repo: str = "bot",
    observation_id: str = OBS_1,
    manifest_raw_sha256: str | None = None,
    adjudication_ref: str | None = None,
    quarantined_manifest_sha256s: list[str] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "executor_repo": executor_repo,
        "batch_id": batch_id,
        "observation_id": observation_id,
        "batch_revision": batch_revision,
    }
    if manifest_raw_sha256 is not None:
        out["manifest_raw_sha256"] = manifest_raw_sha256
    if adjudication_ref is not None:
        out["adjudication_ref"] = adjudication_ref
    if quarantined_manifest_sha256s is not None:
        out["quarantined_manifest_sha256s"] = list(
            quarantined_manifest_sha256s
        )
    return out


def _write_real_pack_dir(
    root: Path,
    plan: c5_plan.Row,
    *,
    batch_id: str,
    batch_revision: int,
    cell_specs: list[tuple[str, str]],
    observation_id: str = OBS_1,
    prior_manifest_sha256: str | None = None,
    revision_reason: str | None = None,
    revision_evidence_refs: list[str] | None = None,
    changed_cell_ids: list[str] | None = None,
    cutoff_ts: str = CUTOFF_1,
    exported_ts: str = EXPORT_V1,
    deployment_version: str = "dep-v1",
    cell_overrides: dict[str, dict[str, str]] | None = None,
) -> tuple[Path, dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Write a complete, canonical, sealed C5 pack directory on disk."""
    root.mkdir(parents=True, exist_ok=True)
    exp_id = str(plan["experiment_id"])
    proj = c5_plan.project(plan, "bot", batch_id)
    bp = _budget_policy()
    rerank_na = {
        "applicable": False,
        "policy": None,
        "raw_status": None,
        "effective": None,
        "degraded_reason": None,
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
    usage_tot = {
        "tool_attempts_charged": 1,
        "tool_attempts_pending": 0,
        "model_calls": 1,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "cost_usd": 0.01,
        "duration_ms": 150,
        "has_unknown_usage": False,
    }

    scenarios: list[dict[str, Any]] = []
    turns: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    stages: list[dict[str, Any]] = []
    work_units: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    watermarks: list[dict[str, Any]] = []
    witness_sends: list[dict[str, Any]] = []
    witness_dispatches: list[str] = []
    attestations: list[dict[str, Any]] = []
    wit_ref = f"wit-bot-{batch_id}"

    for cid, arm_id in sorted(cell_specs):
        run_id = f"run-{cid}"
        disp_m = f"disp-{cid}-00"
        disp_t = f"disp-{cid}-01"
        is_changed = batch_revision > 1 and cid in (changed_cell_ids or [])
        ovr = (cell_overrides or {}).get(cid, {})
        out_dig = ovr.get("output_digest", SHA_5 if is_changed else SHA_4)
        pres_dig = ovr.get(
            "presentation_digest", SHA_E if is_changed else SHA_F
        )
        default_dep = deployment_version if is_changed else "dep-v1"
        cell_dep_ver = ovr.get("deployment_version", default_dep)

        att_m = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "turn_id": "turn-01",
            "turn_seq": 1,
            "run_id": run_id,
            "business_attempt_no": 1,
            "stage_id": "stage-01",
            "stage_order": 0,
            "stage_entry_seq": 1,
            "work_unit_id": "unit-01",
            "unit_index": 0,
            "role_key": "generator",
            "call_id": "call-00",
            "attempt_no": 1,
            "dispatch_id": disp_m,
            "parent_call_id": None,
            "call_category": "model",
            "counts_against_tool_budget": False,
            "dispatch_confirmation": "confirmed_sent",
            "request_digest": SHA_1,
            "response_digest": SHA_2,
            "requested_model": "model-a",
            "bound_model": "model-a",
            "reported_model": "model-a",
            "deployment_verified_version": cell_dep_ver,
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
        att_t = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "turn_id": "turn-01",
            "turn_seq": 1,
            "run_id": run_id,
            "business_attempt_no": 1,
            "stage_id": "stage-01",
            "stage_order": 0,
            "stage_entry_seq": 1,
            "work_unit_id": "unit-01",
            "unit_index": 0,
            "role_key": "tool_runner",
            "call_id": "call-01",
            "attempt_no": 1,
            "dispatch_id": disp_t,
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
            "cell_id": cid,
            "subject_kind": "attempt",
            "subject_id": disp_m,
            "run_id": run_id,
            "role_key": "generator",
            "producer_id": "bot-worker-1",
            "stream_id": f"stream-{cid}",
            "seq": 1,
            "event_id": f"evt-{cid}-01",
            "event_ts": "2026-12-20T10:00:00.200Z",
            "recorded_ts": "2026-12-20T10:00:00.300Z",
            "causal_refs": [],
            "event_type": "dispatch_confirmed",
            "reason_code": None,
            "dispatch_id": disp_m,
            "supplement_seq": None,
            "updated_input_digest": None,
            "cache_source_scope": None,
            "count_delta": None,
            "evidence_ref": wit_ref,
        }
        ev1 = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "subject_kind": "attempt",
            "subject_id": disp_t,
            "run_id": run_id,
            "role_key": "tool_runner",
            "producer_id": "bot-worker-1",
            "stream_id": f"stream-{cid}",
            "seq": 2,
            "event_id": f"evt-{cid}-02",
            "event_ts": "2026-12-20T10:00:00.500Z",
            "recorded_ts": "2026-12-20T10:00:00.600Z",
            "causal_refs": [],
            "event_type": "budget_settled",
            "reason_code": None,
            "dispatch_id": disp_t,
            "supplement_seq": None,
            "updated_input_digest": None,
            "cache_source_scope": None,
            "count_delta": 1,
            "evidence_ref": wit_ref,
        }
        wu = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "turn_id": "turn-01",
            "turn_seq": 1,
            "run_id": run_id,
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
            "cell_id": cid,
            "turn_id": "turn-01",
            "turn_seq": 1,
            "run_id": run_id,
            "business_attempt_no": 1,
            "stage_id": "stage-01",
            "stage_order": 0,
            "stage_entry_seq": 1,
            "stage_key": "answer",
            "upstream_input_source": "initial_turn",
            "upstream_section_digest": None,
            "stage_input_digest": SHA_1,
            "stage_output_digest": out_dig,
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
            "cache_identity": f"cache-{cid}",
            "dedup_identity": f"dedup-{cid}",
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
            "cell_id": cid,
            "turn_id": "turn-01",
            "turn_seq": 1,
            "run_id": run_id,
            "run_role": "primary",
            "business_attempt_no": 1,
            "prior_run_id": None,
            "bot_run_id": f"bot-{cid}",
            "origin": "standalone",
            "submission_id": None,
            "requested_config": f"cfg-{arm_id}",
            "workflow_profile": "wf-chat-v1",
            "workflow_version": "wf-v1",
            "evidence_mode": "fixed_evidence",
            "budget_policy": bp,
            "randomness_protocol": "seed_controlled",
            "seed_requested": 42,
            "observation_mode": "observed",
            "progress_state": "terminal",
            "run_status": "succeeded",
            "output_ref": f"out-{cid}",
            "output_revision": 1,
            "output_digest": out_dig,
            "usage": usage_tot,
            "missing_evidence_reasons": [],
            "non_attributable_reasons": [],
            "input_digest": SHA_1,
            "effective_config_digest": SHA_2,
            "run_receipt_digest": SHA_3,
        }
        owned = [stage, wu, att_m, att_t, ev0, ev1]
        run["effective_config_digest"] = c5_digests.effective_config_digest(
            run, owned
        )
        run["run_receipt_digest"] = c5_digests.run_receipt_digest(run, owned)
        turn = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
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
            "turn_usage": usage_tot,
            "delivered_run_id": run_id,
            "delivered_output_revision": 1,
            "delivered_output_digest": out_dig,
        }
        scen = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "cell_id": cid,
            "scenario_id": "sc-01",
            "question_id": "q-001",
            "replicate_id": "rep-1",
            "arm_id": arm_id,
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
            "usage": usage_tot,
            "budget_violation": False,
            "shared_evidence_refs": [],
        }

        scenarios.append(scen)
        turns.append(turn)
        runs.append(run)
        stages.append(stage)
        work_units.append(wu)
        attempts.extend([att_m, att_t])
        events.extend([ev0, ev1])
        watermarks.append(
            {
                "cell_id": cid,
                "producer_id": "bot-worker-1",
                "stream_id": f"stream-{cid}",
                "last_seq": 2,
            }
        )
        witness_dispatches.extend([disp_m, disp_t])
        witness_sends.extend(
            [
                {
                    "schema_version": 1,
                    "experiment_id": exp_id,
                    "executor_repo": "bot",
                    "batch_id": batch_id,
                    "cell_id": cid,
                    "run_id": run_id,
                    "turn_id": "turn-01",
                    "turn_seq": 1,
                    "call_id": "call-00",
                    "attempt_no": 1,
                    "dispatch_id": disp_m,
                    "call_category": "model",
                    "counts_against_tool_budget": False,
                    "dispatch_confirmation": "confirmed_sent",
                    "outcome": "succeeded",
                    "request_digest": SHA_1,
                    "response_digest": SHA_2,
                    "producer_id": "bot-worker-1",
                    "stream_id": f"stream-{cid}",
                    "seq": 1,
                    "ts": "2026-12-20T10:00:00.200Z",
                },
                {
                    "schema_version": 1,
                    "experiment_id": exp_id,
                    "executor_repo": "bot",
                    "batch_id": batch_id,
                    "cell_id": cid,
                    "run_id": run_id,
                    "turn_id": "turn-01",
                    "turn_seq": 1,
                    "call_id": "call-01",
                    "attempt_no": 1,
                    "dispatch_id": disp_t,
                    "call_category": "tool",
                    "counts_against_tool_budget": True,
                    "dispatch_confirmation": "confirmed_sent",
                    "outcome": "succeeded",
                    "request_digest": SHA_1,
                    "response_digest": SHA_2,
                    "producer_id": "bot-worker-1",
                    "stream_id": f"stream-{cid}",
                    "seq": 2,
                    "ts": "2026-12-20T10:00:00.500Z",
                },
            ]
        )
        attestations.append(
            {
                "schema_version": 1,
                "attestation_id": f"att-{cid}-r{batch_revision}",
                "custodian_id": "custodian-01",
                "custodian_authorized": True,
                "source_origin": "authorized_custodian",
                "revoked": False,
                "issued_ts": "2026-12-20T09:50:00.000Z",
                "expires_ts": "2027-01-01T00:00:00.000Z",
                "experiment_id": exp_id,
                "executor_repo": "bot",
                "batch_id": batch_id,
                "observation_id": observation_id,
                "cell_id": cid,
                "run_id": run_id,
                "subject_kind": "run",
                "subject_id": run_id,
                "role": "auditor",
                "visible_scope": "raw_content",
                "verification_method": "authorized_attestation",
                "input_digest": SHA_1,
                "output_digest": out_dig,
                "output_revision": 1,
                "presentation_digest": pres_dig,
                "material_digest": SHA_3,
                "evidence_digest": SHA_3,
                "deployment_verified_version": cell_dep_ver,
                "deployment_evidence_digest": SHA_D,
                "seed_verified": True,
                "seed_sent": 42,
                "isolation_verified": True,
                "recovery_verified": True,
                "observation_verified": True,
            }
        )

    wit_body = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "executor_repo": "bot",
        "batch_id": batch_id,
        "observation_id": observation_id,
        "witness_ref": wit_ref,
        "custodian_id": "egress-gw-01",
        "source_origin": "independent_egress_custodian",
        "issued_ts": "2026-12-20T09:50:00.000Z",
        "expires_ts": "2027-01-01T00:00:00.000Z",
        "cutoff_ts": cutoff_ts,
        "boundary_clear": True,
        "boundary_status": "closed",
        "stream_directory": [
            {
                **wm,
                "registered_before_first_send": True,
                "dynamic": False,
                "closed": True,
            }
            for wm in watermarks
        ],
        "observed_dispatches": witness_dispatches,
        "sends": witness_sends,
    }
    witness_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(wit_body) + b"\n"
    )
    witness_obj = {**wit_body, "witness_manifest_sha256": witness_sha}

    tables = [
        ("scenarios.jsonl", scenarios),
        ("turns.jsonl", turns),
        ("runs.jsonl", runs),
        ("stages.jsonl", stages),
        ("work_units.jsonl", work_units),
        ("attempts.jsonl", attempts),
        ("events.jsonl", events),
    ]
    file_entries: list[dict[str, Any]] = []
    for fname, rows in tables:
        raw = b"".join(
            audit_common.canonical_json_bytes(r) + b"\n" for r in rows
        )
        (root / fname).write_bytes(raw)
        file_entries.append(
            {
                "path": fname,
                "row_count": len(rows),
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
        "observation_id": observation_id,
        "batch_id": batch_id,
        "batch_revision": batch_revision,
        "prior_manifest_sha256": prior_manifest_sha256,
        "prior_observation_manifest_sha256": None,
        "revision_reason": revision_reason,
        "revision_evidence_refs": list(revision_evidence_refs or []),
        "changed_cell_ids": sorted(changed_cell_ids or []),
        "cutoff_ts": cutoff_ts,
        "exported_ts": exported_ts,
        "witness_ref": wit_ref,
        "witness_manifest_sha256": witness_sha,
        "stream_watermarks": watermarks,
        "assigned_cell_set_digest": c5_digests.assigned_cell_set_digest(
            [c for c, _ in cell_specs]
        ),
        "assigned_cell_count": len(cell_specs),
        "files": file_entries,
    }
    manifest_bytes = audit_common.canonical_json_bytes(manifest) + b"\n"
    (root / "manifest.json").write_bytes(manifest_bytes)
    manifest_sha = audit_common.sha256_bytes(manifest_bytes)
    registration = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "batch_id": batch_id,
        "observation_id": observation_id,
        "batch_revision": batch_revision,
        "manifest_sha256": manifest_sha,
    }
    return root, registration, witness_obj, attestations


# ---------------------------------------------------------------------------
# 1. Plan L958-964 mandatory test: test_branch_and_late_arrival
# ---------------------------------------------------------------------------


def test_branch_and_late_arrival() -> None:
    """Cover forks, skipped revs, cross-window, late rerun, and F5."""
    plan = _make_f5_plan(evaluation_form="single_answer")

    # Initial v1 deliveries for batch-01 (cell-a, cell-b) and batch-02 (cell-c)
    b1_v1_deliv = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_v1_deliv = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={
            "cell-c": _make_cell_snap("cell-c", arm_id="arm-c"),
        },
    )
    b1_v1_reg = _make_reg_entry(b1_v1_deliv, exported_ts=EXPORT_V1)
    b2_v1_reg = _make_reg_entry(b2_v1_deliv, exported_ts=EXPORT_V1)
    b1_v1_sha = b1_v1_deliv["manifest_sha256"]

    # Lock initial v1 report
    sel_v1 = (_sel("batch-01", 1), _sel("batch-02", 1))
    old_initial = c5_revisions.build_analysis_lock(
        plan,
        (b1_v1_reg, b2_v1_reg),
        sel_v1,
        lock_id="lock-v1",
        report_version="report-v1",
    )
    assert old_initial.usable and old_initial.locked_batches == 2

    # Valid v2 for batch-01: F5 - only judge-visible material of cell-a changed
    b1_v2_deliv = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a",
                arm_id="arm-a",
                run_id="run-cell-a",
                presentation_digest=SHA_E,
                output_digest=SHA_5,
                output_version="out-v2",
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b1_v2_reg = _make_reg_entry(
        b1_v2_deliv,
        prior_manifest_sha256=b1_v1_sha,
        exported_ts=EXPORT_V2,
        revision_reason="citation_omission_backfill",
        revision_evidence_refs=["ev-cite-01"],
        changed_cell_ids=["cell-a"],
        visible_changed_cell_ids=["cell-a"],
        fact_latest_ts=FACT_BEFORE_1,
        fact_timing_verified=True,
    )

    # Fork variant: competing v2b pointing to the SAME predecessor v1
    b1_v2b_deliv = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a",
                arm_id="arm-a",
                run_id="run-cell-a",
                presentation_digest=SHA_C,
                output_digest=SHA_B,
                output_version="out-v2b",
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b1_v2b_reg = _make_reg_entry(
        b1_v2b_deliv,
        prior_manifest_sha256=b1_v1_sha,
        exported_ts=EXPORT_V3,
        revision_reason="citation_omission_backfill",
        revision_evidence_refs=["ev-cite-02"],
        changed_cell_ids=["cell-a"],
        fact_latest_ts=FACT_BEFORE_1,
        fact_timing_verified=True,
    )

    # Skipped revision: v3 pointing straight to v1 (missing v2)
    b1_v3_skip_deliv = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=3,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a",
                arm_id="arm-a",
                run_id="run-cell-a",
                presentation_digest=SHA_E,
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b1_v3_skip_reg = _make_reg_entry(
        b1_v3_skip_deliv,
        prior_manifest_sha256=b1_v1_sha,
        exported_ts=EXPORT_V3,
        revision_reason="export_omission_correction",
        revision_evidence_refs=["ev-skip-01"],
        changed_cell_ids=["cell-a"],
        fact_latest_ts=FACT_BEFORE_1,
        fact_timing_verified=True,
    )

    # Late arrival: post-cutoff rerun masquerading as v2 correction
    b1_late_deliv = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a",
                arm_id="arm-a",
                run_id="run-cell-a-post-cutoff-rerun",
                presentation_digest=SHA_E,
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b1_late_reg = _make_reg_entry(
        b1_late_deliv,
        prior_manifest_sha256=b1_v1_sha,
        exported_ts=EXPORT_V2,
        revision_reason="export_omission_correction",
        revision_evidence_refs=["ev-late-01"],
        changed_cell_ids=["cell-a"],
        fact_latest_ts=FACT_AFTER_1,
        fact_timing_verified=False,
    )

    # Cross-window attempt: obs-02 claiming to revise obs-01
    b1_xwin_deliv = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        observation_id=OBS_2,
        cutoff_ts=CUTOFF_2,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b1_xwin_reg = _make_reg_entry(
        b1_xwin_deliv,
        prior_manifest_sha256=b1_v1_sha,
        cutoff_ts=CUTOFF_2,
        exported_ts="2026-12-20T12:10:00.000Z",
        revision_reason="export_omission_correction",
        revision_evidence_refs=["ev-xwin-01"],
        changed_cell_ids=["cell-a"],
        fact_latest_ts=CUTOFF_2,
        fact_timing_verified=True,
    )

    sel_v2 = (_sel("batch-01", 2), _sel("batch-02", 1))
    sel_v3 = (_sel("batch-01", 3), _sel("batch-02", 1))

    fork = c5_revisions.build_analysis_lock(
        plan, (b1_v1_reg, b1_v2_reg, b1_v2b_reg, b2_v1_reg), sel_v2
    )
    skipped = c5_revisions.build_analysis_lock(
        plan, (b1_v1_reg, b1_v3_skip_reg, b2_v1_reg), sel_v3
    )
    late = c5_revisions.build_analysis_lock(
        plan, (b1_v1_reg, b1_late_reg, b2_v1_reg), sel_v2
    )
    xwin = c5_revisions.build_analysis_lock(
        plan,
        (b1_v1_reg, b1_xwin_reg, b2_v1_reg),
        (_sel("batch-01", 2, observation_id=OBS_2), _sel("batch-02", 1)),
    )

    # Reproduce old lock even when newer v2, fork, skipped, & late entries
    # reside in the registry (old lock stays immutable & reproducible)
    old = c5_revisions.reproduce_analysis_lock(
        plan,
        old_initial,
        (
            b1_v1_reg,
            b1_v2_reg,
            b1_v2b_reg,
            b1_v3_skip_reg,
            b2_v1_reg,
        ),
    )

    # Build new lock from the valid single-chain v2 + unchanged batch-02 v1
    new = c5_revisions.build_analysis_lock(
        plan,
        (b1_v1_reg, b1_v2_reg, b2_v1_reg),
        sel_v2,
        prior_lock=old_initial,
        lock_id="lock-v2",
        report_version="report-v2",
    )

    # Exact Plan L961-963 assertions verbatim:
    assert not fork.auto_selected and not skipped.usable
    assert new.locked_batches == 2 and new.impacted == {'p1', 'p2'}
    assert new.unique_runs == old.unique_runs and old.reproducible

    # Additional domain checks on fork, skipped, late, cross-window, & F5
    assert not fork.usable
    assert not late.usable
    assert not xwin.usable
    assert new.usable and not new.auto_selected
    assert new.lock_digest != old.lock_digest
    assert new.prior_lock_digest == old.lock_digest
    assert old.lock_digest == old_initial.lock_digest
    assert old.inventory_audit_digest == old_initial.inventory_audit_digest

    late_codes = {r["code"] for r in late.reasons}
    assert "post_cutoff_execution" in late_codes
    assert "execution_identity_changed" in late_codes
    xwin_codes = {r["code"] for r in xwin.reasons}
    assert "cross_window_splicing" in xwin_codes
    assert "new_window_not_revision" in xwin_codes

    # F5: p2 is cross-batch, single-answer rejudge targets only cell-a once
    by_cmp = {c["comparison_id"]: c for c in new.impacted_comparisons}
    assert by_cmp["p1"]["cross_batch"] is False
    assert by_cmp["p2"]["cross_batch"] is True
    assert by_cmp["p2"]["dependent_batches"] == ("batch-01", "batch-02")
    assert by_cmp["p1"]["rejudge_required"] is True
    assert by_cmp["p2"]["rejudge_required"] is True
    assert by_cmp["p1"]["rejudge_objects"] == (
        {"object_kind": "cell", "cell_id": "cell-a", "run_id": "run-cell-a"},
    )
    assert by_cmp["p2"]["rejudge_objects"] == (
        {"object_kind": "cell", "cell_id": "cell-a", "run_id": "run-cell-a"},
    )
    assert len(new.unique_runs) == 3


# ---------------------------------------------------------------------------
# 2. Idempotent deduplication vs same-revision content conflict
# ---------------------------------------------------------------------------


def test_idempotent_dedup_and_same_revision_content_conflict() -> None:
    plan = _make_f5_plan()
    b1_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    e1 = _make_reg_entry(b1_v1, exported_ts=EXPORT_V1)
    e1_dup = _make_reg_entry(copy.deepcopy(b1_v1), exported_ts=EXPORT_V1)
    e2 = _make_reg_entry(b2_v1, exported_ts=EXPORT_V1)

    rows = c5_revisions.select_revisions(
        plan,
        (e1, e1_dup, e2),
        (_sel("batch-01", 1), _sel("batch-02", 1)),
    )
    b1_row = next(r for r in rows if r["batch_id"] == "batch-01")
    assert b1_row["usable"] is True
    assert b1_row["idempotent_duplicates"] == 1
    assert b1_row["isolated"] is False

    # Same 4-tuple (exp, exec, batch, rev=1) with different content/digest
    b1_v1_conflict = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", output_digest=SHA_5
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    e1_bad = _make_reg_entry(b1_v1_conflict, exported_ts=EXPORT_V1)

    # Even with an adjudication_ref, same-4-tuple content conflict is unusable
    conf_rows = c5_revisions.select_revisions(
        plan,
        (e1, e1_bad, e2),
        (
            _sel(
                "batch-01",
                1,
                manifest_raw_sha256=b1_v1["manifest_sha256"],
                adjudication_ref="adj-01",
                quarantined_manifest_sha256s=[
                    b1_v1_conflict["manifest_sha256"]
                ],
            ),
            _sel("batch-02", 1),
        ),
    )
    b1_conf = next(r for r in conf_rows if r["batch_id"] == "batch-01")
    assert b1_conf["usable"] is False
    assert b1_conf["auto_selected"] is False
    assert b1_conf["isolated"] is True
    codes = {r["code"] for r in b1_conf["reasons"]}
    assert "same_revision_content_conflict" in codes
    assert "identifier_conflict" in codes

    # Same manifest_sha256 claimed with altered audit payload -> conflict!
    b1_v1_tampered_audit = copy.deepcopy(b1_v1)
    b1_v1_tampered_audit["witness_verified"] = False
    b1_v1_tampered_audit["admitted"] = False
    e1_same_sha_diff_audit = _make_reg_entry(
        b1_v1_tampered_audit,
        exported_ts=EXPORT_V1,
        manifest_raw_sha256=b1_v1["manifest_sha256"],
    )
    conf2 = c5_revisions.select_revisions(
        plan,
        (e1, e1_same_sha_diff_audit, e2),
        (_sel("batch-01", 1), _sel("batch-02", 1)),
    )
    b1_conf2 = next(r for r in conf2 if r["batch_id"] == "batch-01")
    assert b1_conf2["usable"] is False
    assert "same_revision_content_conflict" in {
        r["code"] for r in b1_conf2["reasons"]
    }


# ---------------------------------------------------------------------------
# 3. Predecessor fork: different revisions sharing same prior + adjudication
# ---------------------------------------------------------------------------


def test_predecessor_fork_different_revisions_and_explicit_adjudication() -> (
    None
):
    plan = _make_f5_plan()
    b1_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    b1_v2 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", presentation_digest=SHA_E
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b1_v3_fork = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=3,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", presentation_digest=SHA_C
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    v1_sha = b1_v1["manifest_sha256"]
    v2_sha = b1_v2["manifest_sha256"]
    v3_sha = b1_v3_fork["manifest_sha256"]

    reg = (
        _make_reg_entry(b1_v1, exported_ts=EXPORT_V1),
        _make_reg_entry(
            b1_v2,
            prior_manifest_sha256=v1_sha,
            exported_ts=EXPORT_V2,
            revision_reason="export_omission_correction",
            revision_evidence_refs=["ev-01"],
            changed_cell_ids=["cell-a"],
            fact_latest_ts=FACT_BEFORE_1,
            fact_timing_verified=True,
        ),
        _make_reg_entry(
            b1_v3_fork,
            prior_manifest_sha256=v1_sha,
            exported_ts=EXPORT_V3,
            revision_reason="export_omission_correction",
            revision_evidence_refs=["ev-02"],
            changed_cell_ids=["cell-a"],
            fact_latest_ts=FACT_BEFORE_1,
            fact_timing_verified=True,
        ),
        _make_reg_entry(b2_v1, exported_ts=EXPORT_V1),
    )

    # Without explicit manual adjudication -> fork cannot auto-select
    no_adj = c5_revisions.select_revisions(
        plan, reg, (_sel("batch-01", 2), _sel("batch-02", 1))
    )
    r1 = next(r for r in no_adj if r["batch_id"] == "batch-01")
    assert r1["auto_selected"] is False
    assert r1["usable"] is False
    assert r1["isolated"] is True
    assert "predecessor_fork" in {x["code"] for x in r1["reasons"]}

    # With explicit manual adjudication pinning v2 & quarantining v3 branch
    with_adj = c5_revisions.select_revisions(
        plan,
        reg,
        (
            _sel(
                "batch-01",
                2,
                manifest_raw_sha256=v2_sha,
                adjudication_ref="manual-adj-2026-01",
                quarantined_manifest_sha256s=[v3_sha],
            ),
            _sel("batch-02", 1),
        ),
    )
    r1_adj = next(r for r in with_adj if r["batch_id"] == "batch-01")
    assert r1_adj["auto_selected"] is False
    assert r1_adj["explicitly_selected"] is True
    assert r1_adj["usable"] is True
    assert len(r1_adj["conflict_branches"]) == 1
    assert r1_adj["conflict_branches"][0]["manifest_sha256"] == v3_sha
    assert r1_adj["conflict_branches"][0]["isolated"] is True

    # Even WITH adjudication, v3 (which skips v2) is NEVER usable!
    adj_v3 = c5_revisions.select_revisions(
        plan,
        reg,
        (
            _sel(
                "batch-01",
                3,
                manifest_raw_sha256=v3_sha,
                adjudication_ref="manual-adj-2026-02",
                quarantined_manifest_sha256s=[v2_sha],
            ),
            _sel("batch-02", 1),
        ),
    )
    r1_v3 = next(r for r in adj_v3 if r["batch_id"] == "batch-01")
    assert r1_v3["usable"] is False
    assert "skipped_revision" in {x["code"] for x in r1_v3["reasons"]}


# ---------------------------------------------------------------------------
# 4. Contiguous v1 -> v2 -> v3 chain & missing predecessor rejection
# ---------------------------------------------------------------------------


def test_contiguous_multi_step_chain_and_missing_predecessor() -> None:
    plan = _make_f5_plan()
    b1_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b1_v2 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", config_digest=SHA_C
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b1_v3 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=3,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a",
                arm_id="arm-a",
                config_digest=SHA_C,
                presentation_digest=SHA_E,
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    e1 = _make_reg_entry(b1_v1, exported_ts=EXPORT_V1)
    e2 = _make_reg_entry(
        b1_v2,
        prior_manifest_sha256=b1_v1["manifest_sha256"],
        exported_ts=EXPORT_V2,
        revision_reason="contemporaneous_evidence_backfill",
        revision_evidence_refs=["ev-dep-01"],
        changed_cell_ids=["cell-a"],
        visible_changed_cell_ids=[],
        fact_latest_ts=FACT_BEFORE_1,
        fact_timing_verified=True,
    )
    e3 = _make_reg_entry(
        b1_v3,
        prior_manifest_sha256=b1_v2["manifest_sha256"],
        exported_ts=EXPORT_V3,
        revision_reason="citation_omission_backfill",
        revision_evidence_refs=["ev-cite-01"],
        changed_cell_ids=["cell-a"],
        visible_changed_cell_ids=["cell-a"],
        fact_latest_ts=FACT_BEFORE_1,
        fact_timing_verified=True,
    )
    eb2 = _make_reg_entry(b2_v1, exported_ts=EXPORT_V1)

    lock_v3 = c5_revisions.build_analysis_lock(
        plan,
        (e1, e2, e3, eb2),
        (_sel("batch-01", 3), _sel("batch-02", 1)),
    )
    assert lock_v3.usable is True
    assert lock_v3.locked_batches == 2
    b1_row = next(
        r for r in lock_v3.selected_rows if r["batch_id"] == "batch-01"
    )
    assert b1_row["chain_digests"] == (
        b1_v1["manifest_sha256"],
        b1_v2["manifest_sha256"],
        b1_v3["manifest_sha256"],
    )

    # Drop v2 from registry -> v3 has missing predecessor -> unusable
    broken = c5_revisions.select_revisions(
        plan, (e1, e3, eb2), (_sel("batch-01", 3), _sel("batch-02", 1))
    )
    b1_broken = next(r for r in broken if r["batch_id"] == "batch-01")
    assert b1_broken["usable"] is False
    assert "missing_predecessor" in {r["code"] for r in b1_broken["reasons"]}


# ---------------------------------------------------------------------------
# 5. New observation window vs cross-window revision & splicing
# ---------------------------------------------------------------------------


def test_observation_window_separation_and_cross_window_rejection() -> None:
    plan = _make_f5_plan()
    b1_o1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        observation_id=OBS_1,
        cutoff_ts=CUTOFF_1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_o1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        observation_id=OBS_1,
        cutoff_ts=CUTOFF_1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    # Valid new observation window obs-02 starts at batch_revision=1 and links
    # via prior_observation_manifest_sha256 (NOT as revision=2!)
    b1_o2 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        observation_id=OBS_2,
        cutoff_ts=CUTOFF_2,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_o2 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        observation_id=OBS_2,
        cutoff_ts=CUTOFF_2,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    reg = (
        _make_reg_entry(b1_o1, cutoff_ts=CUTOFF_1, exported_ts=EXPORT_V1),
        _make_reg_entry(b2_o1, cutoff_ts=CUTOFF_1, exported_ts=EXPORT_V1),
        _make_reg_entry(
            b1_o2,
            prior_observation_manifest_sha256=b1_o1["manifest_sha256"],
            cutoff_ts=CUTOFF_2,
            exported_ts="2026-12-20T12:06:00.000Z",
        ),
        _make_reg_entry(
            b2_o2,
            prior_observation_manifest_sha256=b2_o1["manifest_sha256"],
            cutoff_ts=CUTOFF_2,
            exported_ts="2026-12-20T12:06:00.000Z",
        ),
    )

    # Pure obs-02 analysis lock succeeds cleanly
    lock_o2 = c5_revisions.build_analysis_lock(
        plan,
        reg,
        (
            _sel("batch-01", 1, observation_id=OBS_2),
            _sel("batch-02", 1, observation_id=OBS_2),
        ),
    )
    assert lock_o2.usable is True
    assert lock_o2.observation_id == OBS_2

    # Splicing obs-01 (batch-01) with obs-02 (batch-02) is rejected globally
    spliced = c5_revisions.build_analysis_lock(
        plan,
        reg,
        (
            _sel("batch-01", 1, observation_id=OBS_1),
            _sel("batch-02", 1, observation_id=OBS_2),
        ),
    )
    assert spliced.usable is False
    assert spliced.inventory_audit is not None
    assert spliced.inventory_audit.global_blocked is True
    assert "cross_window_splicing" in {r["code"] for r in spliced.reasons}


# ---------------------------------------------------------------------------
# 6. Post-cutoff masquerade, scope violation, & non-visible F5 evaluation
# ---------------------------------------------------------------------------


def test_post_cutoff_scope_mismatch_and_f5_evaluation_forms() -> None:
    plan_single = _make_f5_plan(evaluation_form="single_answer")
    plan_joint = _make_f5_plan(evaluation_form="joint_blind")

    b1_v1 = _make_delivery(
        plan_single,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_v1 = _make_delivery(
        plan_single,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    v1_sha = b1_v1["manifest_sha256"]
    e1 = _make_reg_entry(b1_v1, exported_ts=EXPORT_V1)
    eb2 = _make_reg_entry(b2_v1, exported_ts=EXPORT_V1)

    # Case A: cutoff_ts moved forward
    b1_cut = _make_delivery(
        plan_single,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cutoff_ts=CUTOFF_2,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", config_digest=SHA_C
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    rows_cut = c5_revisions.select_revisions(
        plan_single,
        (
            e1,
            _make_reg_entry(
                b1_cut,
                prior_manifest_sha256=v1_sha,
                cutoff_ts=CUTOFF_2,
                exported_ts="2026-12-20T12:10:00.000Z",
                revision_reason="export_omission_correction",
                revision_evidence_refs=["ev-1"],
                changed_cell_ids=["cell-a"],
                fact_latest_ts=FACT_BEFORE_1,
                fact_timing_verified=True,
            ),
            eb2,
        ),
        (_sel("batch-01", 2), _sel("batch-02", 1)),
    )
    r_cut = next(r for r in rows_cut if r["batch_id"] == "batch-01")
    assert r_cut["usable"] is False
    assert "cutoff_ts_changed" in {r["code"] for r in r_cut["reasons"]}

    # Case B: unlisted cell-b silently mutated while changed_cell_ids=[cell-a]
    b1_unlisted = _make_delivery(
        plan_single,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", config_digest=SHA_C
            ),
            "cell-b": _make_cell_snap(
                "cell-b", arm_id="arm-b", output_digest=SHA_5
            ),
        },
    )
    rows_unl = c5_revisions.select_revisions(
        plan_single,
        (
            e1,
            _make_reg_entry(
                b1_unlisted,
                prior_manifest_sha256=v1_sha,
                exported_ts=EXPORT_V2,
                revision_reason="export_omission_correction",
                revision_evidence_refs=["ev-1"],
                changed_cell_ids=["cell-a"],
                fact_latest_ts=FACT_BEFORE_1,
                fact_timing_verified=True,
            ),
            eb2,
        ),
        (_sel("batch-01", 2), _sel("batch-02", 1)),
    )
    r_unl = next(r for r in rows_unl if r["batch_id"] == "batch-01")
    assert r_unl["usable"] is False
    assert "unexplained_cell_change" in {r["code"] for r in r_unl["reasons"]}

    # Case C: forbidden revision_reason ("rerun")
    b1_rerun_rsn = _make_delivery(
        plan_single,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", config_digest=SHA_C
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    rows_rr = c5_revisions.select_revisions(
        plan_single,
        (
            e1,
            _make_reg_entry(
                b1_rerun_rsn,
                prior_manifest_sha256=v1_sha,
                exported_ts=EXPORT_V2,
                revision_reason="rerun",
                revision_evidence_refs=["ev-1"],
                changed_cell_ids=["cell-a"],
                fact_latest_ts=FACT_BEFORE_1,
                fact_timing_verified=True,
            ),
            eb2,
        ),
        (_sel("batch-01", 2), _sel("batch-02", 1)),
    )
    r_rr = next(r for r in rows_rr if r["batch_id"] == "batch-01")
    assert r_rr["usable"] is False
    assert "forbidden_revision_reason" in {r["code"] for r in r_rr["reasons"]}

    # Case D: missing timing proof (neither fact_timing_verified nor ts)
    e2_notime = _make_reg_entry(
        b1_rerun_rsn,
        prior_manifest_sha256=v1_sha,
        exported_ts=EXPORT_V2,
        revision_reason="export_omission_correction",
        revision_evidence_refs=["ev-1"],
        changed_cell_ids=["cell-a"],
        fact_latest_ts=None,
        fact_timing_verified=None,
    )
    rows_nt = c5_revisions.select_revisions(
        plan_single,
        (e1, e2_notime, eb2),
        (_sel("batch-01", 2), _sel("batch-02", 1)),
    )
    r_nt = next(r for r in rows_nt if r["batch_id"] == "batch-01")
    assert r_nt["usable"] is False
    assert "fact_timing_unverifiable" in {r["code"] for r in r_nt["reasons"]}

    # Case E: F5 non-visible evidence change vs joint-blind visible change
    nonvis_cmp = c5_revisions.affected_comparisons(
        plan_single,
        (
            {
                "executor_repo": "bot",
                "batch_id": "batch-01",
                "changed_cell_ids": ["cell-a"],
                "visible_changed_cell_ids": [],
            },
        ),
    )
    assert {c["comparison_id"] for c in nonvis_cmp} == {"p1", "p2"}
    for item in nonvis_cmp:
        assert item["recompute_eligibility"] is True
        assert item["rejudge_required"] is False
        assert item["rejudge_objects"] == ()

    joint_cmp = c5_revisions.affected_comparisons(
        plan_joint,
        (
            {
                "executor_repo": "bot",
                "batch_id": "batch-01",
                "changed_cell_ids": ["cell-a"],
                "visible_changed_cell_ids": ["cell-a"],
            },
        ),
    )
    by_j = {c["comparison_id"]: c for c in joint_cmp}
    assert set(by_j.keys()) == {"p1", "p2"}
    assert by_j["p1"]["rejudge_required"] is True
    assert by_j["p2"]["rejudge_required"] is True
    assert by_j["p1"]["rejudge_objects"] == (
        {
            "object_kind": "pair",
            "comparison_id": "p1",
            "left_cell_id": "cell-a",
            "right_cell_id": "cell-b",
        },
    )
    assert by_j["p2"]["rejudge_objects"] == (
        {
            "object_kind": "pair",
            "comparison_id": "p2",
            "left_cell_id": "cell-a",
            "right_cell_id": "cell-c",
        },
    )


# ---------------------------------------------------------------------------
# 7. Unknown common-cause fail-closed isolation
# ---------------------------------------------------------------------------


def test_unknown_common_cause_fail_closed_isolation() -> None:
    plan = _make_f5_plan()
    b1_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b1_v2_unk = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", config_digest=SHA_C
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    reg_unk = (
        _make_reg_entry(b1_v1, exported_ts=EXPORT_V1),
        _make_reg_entry(
            b1_v2_unk,
            prior_manifest_sha256=b1_v1["manifest_sha256"],
            exported_ts=EXPORT_V2,
            revision_reason="export_omission_correction",
            revision_evidence_refs=["ev-cc-01"],
            changed_cell_ids=["cell-a"],
            visible_changed_cell_ids=[],
            fact_latest_ts=FACT_BEFORE_1,
            fact_timing_verified=True,
            root_cause_scope="unknown",
            root_cause_verified=False,
        ),
        _make_reg_entry(b2_v1, exported_ts=EXPORT_V1),
    )

    lock_unk = c5_revisions.build_analysis_lock(
        plan, reg_unk, (_sel("batch-01", 2), _sel("batch-02", 1))
    )
    assert lock_unk.usable is False
    assert lock_unk.locked_batches == 0
    assert lock_unk.inventory_audit is not None
    assert lock_unk.inventory_audit.global_blocked is True
    for row in lock_unk.selected_rows:
        assert row["common_cause_isolated"] is True
        assert row["usable"] is False
    assert "unknown_common_cause_scope" in {
        r["code"] for r in lock_unk.reasons
    }

    # Shared exporter affecting batch-01 and batch-02: if only batch-01 revised
    # then batch-02 is fail-closed isolated until batch-02 also ships v2!
    reg_shared = (
        _make_reg_entry(b1_v1, exported_ts=EXPORT_V1),
        _make_reg_entry(
            b1_v2_unk,
            prior_manifest_sha256=b1_v1["manifest_sha256"],
            exported_ts=EXPORT_V2,
            revision_reason="export_omission_correction",
            revision_evidence_refs=["ev-cc-02"],
            changed_cell_ids=["cell-a"],
            visible_changed_cell_ids=[],
            fact_latest_ts=FACT_BEFORE_1,
            fact_timing_verified=True,
            root_cause_scope="shared_exporter",
            root_cause_verified=True,
            root_cause_affected_batches=["batch-01", "batch-02"],
        ),
        _make_reg_entry(b2_v1, exported_ts=EXPORT_V1),
    )
    rows_shared = c5_revisions.select_revisions(
        plan, reg_shared, (_sel("batch-01", 2), _sel("batch-02", 1))
    )
    r_b2 = next(r for r in rows_shared if r["batch_id"] == "batch-02")
    assert r_b2["usable"] is False
    assert r_b2["common_cause_isolated"] is True
    assert "shared_common_cause_unremediated" in {
        r["code"] for r in r_b2["reasons"]
    }


# ---------------------------------------------------------------------------
# 8. Known-defective old pack forbidden for new conclusions, old reproducible
# ---------------------------------------------------------------------------


def test_known_defective_old_pack_and_old_lock_reproducibility() -> None:
    plan = _make_f5_plan()
    b1_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    e1 = _make_reg_entry(b1_v1, exported_ts=EXPORT_V1)
    e2 = _make_reg_entry(b2_v1, exported_ts=EXPORT_V1)
    sel_v1 = (_sel("batch-01", 1), _sel("batch-02", 1))

    old_lock = c5_revisions.build_analysis_lock(plan, (e1, e2), sel_v1)
    assert old_lock.usable is True and old_lock.reproducible is True

    # Defect discovered in batch-01 v1 (flagged known_defective=True)
    e1_def = _make_reg_entry(
        b1_v1,
        exported_ts=EXPORT_V1,
        known_defective=True,
        defect_reason="omitted_citation_evidence",
    )
    # Cannot build a NEW analysis conclusion from known-defective v1
    new_from_def = c5_revisions.build_analysis_lock(plan, (e1_def, e2), sel_v1)
    assert new_from_def.usable is False
    b1_row = next(
        r for r in new_from_def.selected_rows if r["batch_id"] == "batch-01"
    )
    assert b1_row["known_defective"] is True
    assert b1_row["new_conclusion_allowed"] is False
    assert "known_defective_pack" in {r["code"] for r in b1_row["reasons"]}

    # Even if a failed v2 correction exists (not explicitly flagged on v1),
    # v1 is still known-defective for new conclusions!
    b1_v2_failed = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        witness_verified=False,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", presentation_digest=SHA_E
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    e2_fail = _make_reg_entry(
        b1_v2_failed,
        prior_manifest_sha256=b1_v1["manifest_sha256"],
        exported_ts=EXPORT_V2,
        revision_reason="export_omission_correction",
        revision_evidence_refs=["ev-fail-01"],
        changed_cell_ids=["cell-a"],
        fact_latest_ts=FACT_BEFORE_1,
        fact_timing_verified=True,
    )
    new_after_failed_v2 = c5_revisions.build_analysis_lock(
        plan, (e1, e2_fail, e2), sel_v1
    )
    assert new_after_failed_v2.usable is False
    assert "known_defective_pack" in {
        r["code"] for r in new_after_failed_v2.reasons
    }

    # Yet the historical locked report remains 100% reproducible!
    repro = c5_revisions.reproduce_analysis_lock(
        plan, old_lock, (e1_def, e2_fail, e2)
    )
    assert repro.reproducible is True
    assert repro.lock_digest == old_lock.lock_digest
    assert repro.unique_runs == old_lock.unique_runs

    # Missing archived v1 in registry -> not reproducible
    repro_missing = c5_revisions.reproduce_analysis_lock(
        plan, old_lock, (e2,)
    )
    assert repro_missing.reproducible is False

    # Tampered old lock dict fails integrity check
    tampered = old_lock.to_dict()
    tampered["report_version"] = "report-tampered"
    with pytest.raises(c5_revisions.RevisionError) as exc_info:
        c5_revisions.verify_analysis_lock_integrity(tampered)
    assert exc_info.value.code == "lock_digest_mismatch"
    assert exc_info.value.__cause__ is None


# ---------------------------------------------------------------------------
# 9. End-to-end with real c5_reader + c5_audit + c5_inventory & no dir-latest
# ---------------------------------------------------------------------------


def test_real_c5_audit_e2e_and_never_picks_latest_dir_file(
    tmp_path: Path,
) -> None:
    plan = _make_f5_plan(evaluation_form="single_answer")
    b1_cells = [("cell-a", "arm-a"), ("cell-b", "arm-b")]
    b2_cells = [("cell-c", "arm-c")]
    proj_b1 = c5_plan.project(plan, "bot", "batch-01")
    proj_b2 = c5_plan.project(plan, "bot", "batch-02")

    p1_v1_dir, r1_v1, w1_v1, a1_v1 = _write_real_pack_dir(
        tmp_path / "batch-01-v1",
        plan,
        batch_id="batch-01",
        batch_revision=1,
        cell_specs=b1_cells,
        exported_ts=EXPORT_V1,
    )
    p1_v2_dir, r1_v2, w1_v2, a1_v2 = _write_real_pack_dir(
        tmp_path / "batch-01-v2",
        plan,
        batch_id="batch-01",
        batch_revision=2,
        cell_specs=b1_cells,
        prior_manifest_sha256=r1_v1["manifest_sha256"],
        revision_reason="citation_omission_backfill",
        revision_evidence_refs=["ev-real-01"],
        changed_cell_ids=["cell-a"],
        exported_ts=EXPORT_V2,
    )
    # Write a NEWER v3 directory on disk with newer mtime; must NEVER be picked
    p1_v3_dir, r1_v3, w1_v3, a1_v3 = _write_real_pack_dir(
        tmp_path / "batch-01-v3",
        plan,
        batch_id="batch-01",
        batch_revision=3,
        cell_specs=b1_cells,
        prior_manifest_sha256=r1_v2["manifest_sha256"],
        revision_reason="metadata_omission_fix",
        revision_evidence_refs=["ev-real-02"],
        changed_cell_ids=["cell-b"],
        exported_ts=EXPORT_V3,
        deployment_version="dep-v2",
        cell_overrides={
            "cell-a": {
                "output_digest": SHA_5,
                "presentation_digest": SHA_E,
            }
        },
    )
    future_ts = 1_900_000_000.0
    os.utime(p1_v3_dir / "manifest.json", (future_ts, future_ts))

    # Also write a newer observation window (obs-02 v1) with newer timestamp
    p1_o2_dir, r1_o2, w1_o2, a1_o2 = _write_real_pack_dir(
        tmp_path / "batch-01-obs2-v1",
        plan,
        batch_id="batch-01",
        batch_revision=1,
        observation_id=OBS_2,
        cell_specs=b1_cells,
        cutoff_ts=CUTOFF_2,
        exported_ts="2026-12-20T12:06:00.000Z",
    )

    p2_v1_dir, r2_v1, w2_v1, a2_v1 = _write_real_pack_dir(
        tmp_path / "batch-02-v1",
        plan,
        batch_id="batch-02",
        batch_revision=1,
        cell_specs=b2_cells,
        exported_ts=EXPORT_V1,
    )

    def _audit_dir(
        pdir: Path,
        reg: dict[str, Any],
        wit: dict[str, Any],
        atts: list[dict[str, Any]],
        proj: c5_plan.Row,
    ) -> c5_audit.Audit:
        pack = c5_reader.read_batch(
            pdir, reg, tuple(proj["assigned_cells"])
        )
        return c5_audit.audit_batch(pack, wit, tuple(atts))

    aud_b1_v1 = _audit_dir(p1_v1_dir, r1_v1, w1_v1, a1_v1, proj_b1)
    aud_b1_v2 = _audit_dir(p1_v2_dir, r1_v2, w1_v2, a1_v2, proj_b1)
    aud_b1_v3 = _audit_dir(p1_v3_dir, r1_v3, w1_v3, a1_v3, proj_b1)
    aud_b1_o2 = _audit_dir(p1_o2_dir, r1_o2, w1_o2, a1_o2, proj_b1)
    aud_b2_v1 = _audit_dir(p2_v1_dir, r2_v1, w2_v1, a2_v1, proj_b2)
    assert aud_b1_v1.admitted and aud_b1_v2.admitted and aud_b2_v1.admitted

    # Registry before v3 is registered (v3 sits newer on disk + obs-02 newer
    # in registry; explicit selection of obs-01 v2 must use ONLY obs-01 v2)
    reg_v2 = (
        c5_revisions.build_registry_entry(
            audit=aud_b1_v1, exported_ts=EXPORT_V1
        ),
        c5_revisions.build_registry_entry(
            audit=aud_b1_v2,
            prior_manifest_sha256=aud_b1_v1.manifest_sha256,
            exported_ts=EXPORT_V2,
            revision_reason="citation_omission_backfill",
            revision_evidence_refs=["ev-real-01"],
            changed_cell_ids=["cell-a"],
            fact_latest_ts=FACT_BEFORE_1,
            fact_timing_verified=True,
        ),
        c5_revisions.build_registry_entry(
            audit=aud_b1_o2,
            prior_observation_manifest_sha256=aud_b1_v2.manifest_sha256,
            cutoff_ts=CUTOFF_2,
            exported_ts="2026-12-20T12:06:00.000Z",
        ),
        c5_revisions.build_registry_entry(
            audit=aud_b2_v1, exported_ts=EXPORT_V1
        ),
    )

    old_lock = c5_revisions.build_analysis_lock(
        plan,
        (reg_v2[0], reg_v2[3]),
        (_sel("batch-01", 1), _sel("batch-02", 1)),
    )
    assert old_lock.usable is True

    # Explicitly select v2 (NOT newer v3 on disk, NOT newer obs-02 in reg!)
    new_lock = c5_revisions.build_analysis_lock(
        plan,
        reg_v2,
        (
            _sel(
                "batch-01",
                2,
                manifest_raw_sha256=aud_b1_v2.manifest_sha256,
            ),
            _sel(
                "batch-02",
                1,
                manifest_raw_sha256=aud_b2_v1.manifest_sha256,
            ),
        ),
        prior_lock=old_lock,
        source_commits={
            "def_sha": COMMIT_1,
            "plan_sha": COMMIT_2,
            "producer_sha": COMMIT_3,
            "reader_sha": COMMIT_4,
        },
        contract_manifest_sha256=SHA_A,
    )
    assert new_lock.usable is True
    assert new_lock.locked_batches == 2
    assert new_lock.impacted == {"p1", "p2"}
    assert new_lock.unique_runs == old_lock.unique_runs
    b1_locked = next(
        p for p in new_lock.locked_partitions if p["batch_id"] == "batch-01"
    )
    assert b1_locked["batch_revision"] == 2
    assert b1_locked["manifest_sha256"] == aud_b1_v2.manifest_sha256
    assert b1_locked["manifest_sha256"] != aud_b1_v3.manifest_sha256
    assert new_lock.inventory_audit is not None
    assert new_lock.inventory_audit.admitted is True
    assert new_lock.inventory_audit.full_cohort_releasable is True
    assert new_lock.inventory_audit.batches["bot:batch-01"][
        "batch_revision"
    ] == 2

    # Task 27 handoff: select_revisions -> c5_inventory.reconcile_selected
    selected = c5_revisions.select_revisions(
        plan,
        reg_v2,
        (_sel("batch-01", 2), _sel("batch-02", 1)),
    )
    inv_audit = c5_inventory.reconcile_selected(plan, selected)
    assert inv_audit.audit_digest == new_lock.inventory_audit_digest
    assert inv_audit.admitted is True

    # Once v3 IS formally registered as a defect fix over v2, both old_lock
    # and new_lock stay reproducible, while a brand-new v2 lock is blocked
    # (v2 is now superseded by a defect fix) and a v3 lock succeeds.
    reg_all = (
        *reg_v2,
        c5_revisions.build_registry_entry(
            audit=aud_b1_v3,
            prior_manifest_sha256=aud_b1_v2.manifest_sha256,
            exported_ts=EXPORT_V3,
            revision_reason="metadata_omission_fix",
            revision_evidence_refs=["ev-real-02"],
            changed_cell_ids=["cell-b"],
            fact_latest_ts=FACT_BEFORE_1,
            fact_timing_verified=True,
        ),
    )
    old_repro = c5_revisions.reproduce_analysis_lock(plan, old_lock, reg_all)
    assert old_repro.reproducible is True
    assert old_repro.lock_digest == old_lock.lock_digest
    v2_repro = c5_revisions.reproduce_analysis_lock(plan, new_lock, reg_all)
    assert v2_repro.reproducible is True
    assert v2_repro.lock_digest == new_lock.lock_digest
    v2_blocked = c5_revisions.build_analysis_lock(
        plan, reg_all, (_sel("batch-01", 2), _sel("batch-02", 1))
    )
    assert v2_blocked.usable is False
    assert "known_defective_pack" in {r["code"] for r in v2_blocked.reasons}
    v3_lock = c5_revisions.build_analysis_lock(
        plan,
        reg_all,
        (_sel("batch-01", 3), _sel("batch-02", 1)),
        prior_lock=new_lock,
    )
    assert v3_lock.usable is True
    assert v3_lock.locked_batches == 2
    assert v3_lock.impacted == {"p1"}

    # Implicit "latest" selection is strictly forbidden (rev or selection_mode)
    with pytest.raises(c5_revisions.RevisionError) as exc_latest:
        c5_revisions.select_revisions(
            plan,
            reg_all,
            (
                {
                    "executor_repo": "bot",
                    "batch_id": "batch-01",
                    "observation_id": OBS_1,
                    "batch_revision": "latest",
                },
                _sel("batch-02", 1),
            ),
        )
    assert exc_latest.value.code == "implicit_latest_forbidden"
    assert exc_latest.value.__cause__ is None

    with pytest.raises(c5_revisions.RevisionError) as exc_mode:
        c5_revisions.select_revisions(
            plan,
            reg_all,
            (
                {**_sel("batch-01", 3), "selection_mode": "latest"},
                _sel("batch-02", 1),
            ),
        )
    assert exc_mode.value.code == "implicit_latest_forbidden"
    assert exc_mode.value.__cause__ is None


# ---------------------------------------------------------------------------
# 10. Dual-executor cross-batch F5 + closed schema & zero private leakage
# ---------------------------------------------------------------------------


def test_dual_executor_f5_and_closed_schema_security() -> None:
    plan = _make_f5_plan(cross_executor=True)
    b1_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b1_v2 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", presentation_digest=SHA_E
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_man_v1 = _make_delivery(
        plan,
        executor_repo="manuscript",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    reg = (
        _make_reg_entry(b1_v1, exported_ts=EXPORT_V1),
        _make_reg_entry(
            b1_v2,
            prior_manifest_sha256=b1_v1["manifest_sha256"],
            exported_ts=EXPORT_V2,
            revision_reason="citation_omission_backfill",
            revision_evidence_refs=["ev-dual-01"],
            changed_cell_ids=["cell-a"],
            fact_latest_ts=FACT_BEFORE_1,
            fact_timing_verified=True,
        ),
        _make_reg_entry(b2_man_v1, exported_ts=EXPORT_V1),
    )
    sel = (
        _sel("batch-01", 2, executor_repo="bot"),
        _sel("batch-02", 1, executor_repo="manuscript"),
    )
    lock = c5_revisions.build_analysis_lock(plan, reg, sel)
    assert lock.usable is True
    assert lock.locked_batches == 2
    assert lock.impacted == {"p1", "p2"}
    assert lock.inventory_audit is not None
    assert lock.inventory_audit.admitted is True
    assert lock.inventory_audit.intersection == 0

    # Zero private leakage across all outputs
    serialized = json.dumps(lock.to_dict(), sort_keys=True)
    for secret in (SECRET_GOLD, SECRET_REV, SECRET_LABEL):
        assert secret not in serialized
    for sel_row in lock.selected_rows:
        row_json = json.dumps(
            c5_audit.thaw_value(sel_row, "row"), sort_keys=True
        )
        for secret in (SECRET_GOLD, SECRET_REV, SECRET_LABEL):
            assert secret not in row_json

    # Closed schema checks: bool-as-int, NaN/Inf, unknown field, invalid path
    bad_bool: dict[str, Any] = {
        "executor_repo": "bot",
        "batch_id": "batch-01",
        "observation_id": OBS_1,
        "batch_revision": True,
    }
    with pytest.raises(c5_revisions.RevisionError) as exc_bool:
        c5_revisions.select_revisions(plan, reg, (bad_bool, sel[1]))
    assert exc_bool.value.code == "invalid_format"
    assert exc_bool.value.__cause__ is None

    bad_extra = {**_sel("batch-01", 2), "unexpected_key": "sentinel_val"}
    with pytest.raises(c5_revisions.RevisionError) as exc_extra:
        c5_revisions.select_revisions(plan, reg, (bad_extra, sel[1]))
    assert exc_extra.value.code == "invalid_format"
    assert "sentinel_val" not in str(exc_extra.value)
    assert exc_extra.value.__cause__ is None

    bad_nan_entry = copy.deepcopy(reg[0])
    bad_nan_entry["audit"] = copy.deepcopy(b1_v1)
    bad_nan_entry["audit"]["dispositions"]["cell-a"]["charged"] = math.nan
    with pytest.raises(c5_revisions.RevisionError) as exc_nan:
        c5_revisions.select_revisions(plan, (bad_nan_entry,), (sel[0],))
    assert exc_nan.value.code == "invalid_format"
    assert exc_nan.value.__cause__ is None

    bad_path_entry = copy.deepcopy(reg[0])
    bad_path_entry["audit"] = copy.deepcopy(b1_v1)
    bad_path_entry["audit"]["reasons"] = [
        {
            "code": "bad",
            "path": "/etc/passwd",
            "object_kind": "cell",
            "object_id": "cell-a",
        }
    ]
    with pytest.raises(c5_revisions.RevisionError) as exc_path:
        c5_revisions.select_revisions(plan, (bad_path_entry,), (sel[0],))
    assert exc_path.value.code == "invalid_format"
    assert "/etc/passwd" not in str(exc_path.value)
    assert exc_path.value.__cause__ is None

    # Bot-only field inside manuscript control delivery must be rejected
    bad_man = copy.deepcopy(reg[2])
    bad_man["audit"] = copy.deepcopy(b2_man_v1)
    bad_man["audit"]["bot_workspace"] = "leak"
    with pytest.raises(c5_revisions.RevisionError) as exc_bot:
        c5_revisions.select_revisions(plan, (reg[0], bad_man), sel)
    assert exc_bot.value.code == "forbidden_bot_field"
    assert exc_bot.value.__cause__ is None

    # Tampered selection_digest rejected by c5_inventory.reconcile_selected
    tampered_sel = c5_audit.thaw_value(lock.selected_rows[0], "sel")
    tampered_sel["selected_revision"] = 99
    with pytest.raises(c5_inventory.InventoryError) as exc_tamper:
        c5_inventory.reconcile_selected(
            plan, (tampered_sel, lock.selected_rows[1])
        )
    assert exc_tamper.value.code == "selection_digest_mismatch"
    assert exc_tamper.value.__cause__ is None

    # Inf rejected & private field injection rejected with zero echo
    bad_inf = copy.deepcopy(reg[0])
    bad_inf["audit"] = copy.deepcopy(b1_v1)
    bad_inf["audit"]["dispositions"]["cell-a"]["charged"] = math.inf
    with pytest.raises(c5_revisions.RevisionError) as exc_inf:
        c5_revisions.select_revisions(plan, (bad_inf,), (sel[0],))
    assert exc_inf.value.code == "invalid_format"
    assert exc_inf.value.__cause__ is None

    bad_priv = {**_sel("batch-01", 2), "gold": SECRET_GOLD}
    with pytest.raises(c5_revisions.RevisionError) as exc_priv:
        c5_revisions.select_revisions(plan, reg, (bad_priv, sel[1]))
    assert exc_priv.value.code == "forbidden_private_field"
    assert SECRET_GOLD not in str(exc_priv.value)
    assert exc_priv.value.__cause__ is None

    # not_run -> executed masquerading as revision must be rejected
    b1_nr = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", progress_state="not_run"
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b1_nr_v2 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    nr_rows = c5_revisions.select_revisions(
        plan,
        (
            _make_reg_entry(b1_nr, exported_ts=EXPORT_V1),
            _make_reg_entry(
                b1_nr_v2,
                prior_manifest_sha256=b1_nr["manifest_sha256"],
                exported_ts=EXPORT_V2,
                revision_reason="export_omission_correction",
                revision_evidence_refs=["ev-nr-01"],
                changed_cell_ids=["cell-a"],
                fact_latest_ts=FACT_BEFORE_1,
                fact_timing_verified=True,
            ),
            reg[2],
        ),
        sel,
    )
    nr_b1 = next(r for r in nr_rows if r["batch_id"] == "batch-01")
    assert nr_b1["usable"] is False
    assert "post_cutoff_execution" in {r["code"] for r in nr_b1["reasons"]}


# ---------------------------------------------------------------------------
# 11. Adversarial review regression suite (B1-B4, M1-M3, MINOR 1-4)
# ---------------------------------------------------------------------------


def test_b1_whole_pack_rejects_unverified_missing_streams_synthetic_and_nulls(
    tmp_path: Path,
) -> None:
    """B1: reject unverified budget, missing stream, cell iso, synthetic."""
    plan = _make_f5_plan()
    b1_cells = [("cell-a", "arm-a"), ("cell-b", "arm-b")]
    proj_b1 = c5_plan.project(plan, "bot", "batch-01")
    pdir, reg_p, wit, atts = _write_real_pack_dir(
        tmp_path / "b1-miss-stream",
        plan,
        batch_id="batch-01",
        batch_revision=1,
        cell_specs=b1_cells,
    )
    # Witness reports an extra stream omitted from the sealed pack ->
    # real c5_audit.Audit has missing_streams != (), budget='unverified'
    wit_extra = copy.deepcopy(wit)
    wit_extra["stream_directory"].append(
        {
            "cell_id": "cell-a",
            "producer_id": "bot-worker-1",
            "stream_id": "stream-omitted-fail",
            "last_seq": 1,
            "registered_before_first_send": True,
            "dynamic": False,
            "closed": True,
        }
    )
    pack = c5_reader.read_batch(
        pdir, reg_p, tuple(proj_b1["assigned_cells"])
    )
    aud_miss = c5_audit.audit_batch(pack, wit_extra, tuple(atts))
    assert aud_miss.budget == "unverified" or aud_miss.missing_streams

    b2_ok = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    e2 = _make_reg_entry(b2_ok, exported_ts=EXPORT_V1)
    sel = (_sel("batch-01", 1), _sel("batch-02", 1))

    rows_miss = c5_revisions.select_revisions(
        plan, (_make_reg_entry(aud_miss, exported_ts=EXPORT_V1), e2), sel
    )
    r_miss = next(r for r in rows_miss if r["batch_id"] == "batch-01")
    assert r_miss["usable"] is False
    assert r_miss["new_conclusion_allowed"] is False

    # Tampered audit_digest on full audit snapshot raises RevisionError
    tampered_aud = aud_miss.to_dict()
    tampered_aud["charged"] = 999
    with pytest.raises(c5_revisions.RevisionError) as exc_aud:
        c5_revisions.select_revisions(
            plan,
            (_make_reg_entry(tampered_aud, exported_ts=EXPORT_V1), e2),
            sel,
        )
    assert exc_aud.value.code == "audit_digest_mismatch"
    assert exc_aud.value.__cause__ is None

    # Synthetic observation mode must NEVER become usable / new conclusion
    b1_syn = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": {
                **_make_cell_snap("cell-a", arm_id="arm-a"),
                "observation_mode": "synthetic",
                "disposition": "synthetic_only",
                "admitted": False,
            },
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    rows_syn = c5_revisions.select_revisions(
        plan, (_make_reg_entry(b1_syn, exported_ts=EXPORT_V1), e2), sel
    )
    r_syn = next(r for r in rows_syn if r["batch_id"] == "batch-01")
    assert r_syn["usable"] is False
    assert r_syn["new_conclusion_allowed"] is False
    assert "synthetic_observation" in {r["code"] for r in r_syn["reasons"]}

    # Cell-level isolated=True & unverified budget rejected
    b1_ciso = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a",
                arm_id="arm-a",
                isolated=True,
                admitted=False,
                disposition="isolated",
            ),
            "cell-b": _make_cell_snap(
                "cell-b",
                arm_id="arm-b",
                budget="unverified",
                admitted=False,
                disposition="unverified",
            ),
        },
    )
    rows_ciso = c5_revisions.select_revisions(
        plan, (_make_reg_entry(b1_ciso, exported_ts=EXPORT_V1), e2), sel
    )
    r_ciso = next(r for r in rows_ciso if r["batch_id"] == "batch-01")
    assert r_ciso["usable"] is False
    ciso_codes = {r["code"] for r in r_ciso["reasons"]}
    assert "cell_isolated" in ciso_codes
    assert "budget_unverified" in ciso_codes

    # Missing projection_digest or cutoff_ts on audit rejected fail-closed
    b1_nulls = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b1_nulls["projection_digest"] = None
    b1_nulls["cutoff_ts"] = None
    rows_null = c5_revisions.select_revisions(
        plan,
        (
            _make_reg_entry(
                b1_nulls, cutoff_ts=CUTOFF_1, exported_ts=EXPORT_V1
            ),
            e2,
        ),
        sel,
    )
    r_null = next(r for r in rows_null if r["batch_id"] == "batch-01")
    assert r_null["usable"] is False
    null_codes = {r["code"] for r in r_null["reasons"]}
    assert "missing_projection_digest" in null_codes
    assert "missing_cutoff_ts" in null_codes

    # Legal not_run + verified-budget legal failed cells remain accepted (9.3)
    b1_legit = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", progress_state="not_run"
            ),
            "cell-b": _make_cell_snap(
                "cell-b",
                arm_id="arm-b",
                terminal_status="failed",
                admitted=False,
                disposition="admitted_observed",
            ),
        },
    )
    rows_legit = c5_revisions.select_revisions(
        plan, (_make_reg_entry(b1_legit, exported_ts=EXPORT_V1), e2), sel
    )
    r_legit = next(r for r in rows_legit if r["batch_id"] == "batch-01")
    assert r_legit["usable"] is True


def test_b2_build_lock_propagates_inventory_isolation_and_blocks() -> None:
    """B2: inventory blocked/isolated batches must never count as locked."""
    plan = _make_f5_plan()
    # Two competing delivered final runs in cell-a -> passes selection shape,
    # but c5_inventory.reconcile isolates batch-01 on section 4.3 conflict!
    b1_conf = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a",
                arm_id="arm-a",
                runs=[
                    _make_run_snap(run_id="run-a-1", output_digest=SHA_4),
                    _make_run_snap(run_id="run-a-2", output_digest=SHA_5),
                ],
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_ok = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    lock = c5_revisions.build_analysis_lock(
        plan,
        (
            _make_reg_entry(b1_conf, exported_ts=EXPORT_V1),
            _make_reg_entry(b2_ok, exported_ts=EXPORT_V1),
        ),
        (_sel("batch-01", 1), _sel("batch-02", 1)),
    )
    assert lock.inventory_audit is not None
    assert lock.inventory_audit.isolated is True
    assert "bot:batch-01" in lock.inventory_audit.blocked_batches
    assert lock.usable is False
    assert lock.locked_batches == 1
    assert "bot:batch-01" in lock.isolated_partitions
    assert all(p["batch_id"] != "batch-01" for p in lock.locked_partitions)
    assert any(
        r["code"] == "conflicting_final_versions" for r in lock.reasons
    )


def test_b3_public_allow_historical_lock_rejected_and_no_cc_bypass() -> None:
    """B3: public selection rejects allow_historical_lock & no CC bypass."""
    plan = _make_f5_plan()
    b1_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    e1 = _make_reg_entry(b1_v1, exported_ts=EXPORT_V1)
    e2 = _make_reg_entry(b2_v1, exported_ts=EXPORT_V1)
    old_lock = c5_revisions.build_analysis_lock(
        plan, (e1, e2), (_sel("batch-01", 1), _sel("batch-02", 1))
    )

    # Public selection with allow_historical_lock=True is strictly rejected
    bad_sel = {**_sel("batch-01", 1), "allow_historical_lock": True}
    with pytest.raises(c5_revisions.RevisionError) as exc_hist:
        c5_revisions.select_revisions(
            plan, (e1, e2), (bad_sel, _sel("batch-02", 1))
        )
    assert exc_hist.value.code == "invalid_format"
    assert exc_hist.value.__cause__ is None

    with pytest.raises(c5_revisions.RevisionError) as exc_hist2:
        c5_revisions.build_analysis_lock(
            plan, (e1, e2), (bad_sel, _sel("batch-02", 1))
        )
    assert exc_hist2.value.code == "invalid_format"
    assert exc_hist2.value.__cause__ is None

    # Historical reproduction sets new_conclusion_allowed=False on all rows
    repro = c5_revisions.reproduce_analysis_lock(plan, old_lock, (e1, e2))
    assert repro.reproducible is True
    assert all(
        row["new_conclusion_allowed"] is False for row in repro.selected_rows
    )
    # Feeding historical repro rows into default reconcile_selected refuses
    inv_new = c5_inventory.reconcile_selected(plan, repro.selected_rows)
    assert inv_new.admitted is False


def test_b4_dual_fact_timing_and_v1_timing_guards() -> None:
    """B4: rev>1 needs BOTH fact_latest_ts<=cutoff & verified; v1 checked."""
    plan = _make_f5_plan()
    b1_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b1_v2 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", config_digest=SHA_C
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    e1 = _make_reg_entry(b1_v1, exported_ts=EXPORT_V1)
    e2_b2 = _make_reg_entry(b2_v1, exported_ts=EXPORT_V1)
    sel_v2 = (_sel("batch-01", 2), _sel("batch-02", 1))

    # Omitting fact_latest_ts even with fact_timing_verified=True -> rejected
    v2_no_ts = _make_reg_entry(
        b1_v2,
        prior_manifest_sha256=b1_v1["manifest_sha256"],
        exported_ts=EXPORT_V2,
        revision_reason="export_omission_correction",
        revision_evidence_refs=["ev-1"],
        changed_cell_ids=["cell-a"],
        fact_latest_ts=None,
        fact_timing_verified=True,
    )
    r_nots = next(
        r
        for r in c5_revisions.select_revisions(
            plan, (e1, v2_no_ts, e2_b2), sel_v2
        )
        if r["batch_id"] == "batch-01"
    )
    assert r_nots["usable"] is False
    assert "fact_timing_unverifiable" in {x["code"] for x in r_nots["reasons"]}

    # Omitting fact_timing_verified with fact_latest_ts<=cutoff -> rejected
    v2_no_flag = _make_reg_entry(
        b1_v2,
        prior_manifest_sha256=b1_v1["manifest_sha256"],
        exported_ts=EXPORT_V2,
        revision_reason="export_omission_correction",
        revision_evidence_refs=["ev-1"],
        changed_cell_ids=["cell-a"],
        fact_latest_ts=FACT_BEFORE_1,
        fact_timing_verified=None,
    )
    r_noflag = next(
        r
        for r in c5_revisions.select_revisions(
            plan, (e1, v2_no_flag, e2_b2), sel_v2
        )
        if r["batch_id"] == "batch-01"
    )
    assert r_noflag["usable"] is False
    assert "fact_timing_unverifiable" in {
        x["code"] for x in r_noflag["reasons"]
    }

    # v1 timing violations: exported_ts < cutoff_ts, fact_latest_ts > cutoff,
    # new_execution_detected=True, fact_timing_verified=False
    sel_v1 = (_sel("batch-01", 1), _sel("batch-02", 1))
    bad_v1_cases = [
        (
            _make_reg_entry(b1_v1, exported_ts="2026-12-20T10:01:00.000Z"),
            "invalid_export_timestamp",
        ),
        (
            _make_reg_entry(
                b1_v1, exported_ts=EXPORT_V1, fact_latest_ts=FACT_AFTER_1
            ),
            "post_cutoff_execution",
        ),
        (
            _make_reg_entry(
                b1_v1, exported_ts=EXPORT_V1, new_execution_detected=True
            ),
            "post_cutoff_execution",
        ),
        (
            _make_reg_entry(
                b1_v1, exported_ts=EXPORT_V1, fact_timing_verified=False
            ),
            "fact_timing_unverifiable",
        ),
    ]
    for bad_e1, exp_code in bad_v1_cases:
        row = next(
            r
            for r in c5_revisions.select_revisions(
                plan, (bad_e1, e2_b2), sel_v1
            )
            if r["batch_id"] == "batch-01"
        )
        assert row["usable"] is False
        assert exp_code in {x["code"] for x in row["reasons"]}


def test_m1_immutable_execution_facts_same_run_id_tampering() -> None:
    """M1: same run_id mutating status, progress, mode, role, or usage."""
    plan = _make_f5_plan()
    b2_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    eb2 = _make_reg_entry(b2_v1, exported_ts=EXPORT_V1)
    sel_v2 = (_sel("batch-01", 2), _sel("batch-02", 1))

    def _run_step(c1: dict[str, Any], c2: dict[str, Any]) -> set[str]:
        d1 = _make_delivery(
            plan,
            executor_repo="bot",
            batch_id="batch-01",
            batch_revision=1,
            cell_snaps={
                "cell-a": c1,
                "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
            },
        )
        d2 = _make_delivery(
            plan,
            executor_repo="bot",
            batch_id="batch-01",
            batch_revision=2,
            cell_snaps={
                "cell-a": c2,
                "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
            },
        )
        rows = c5_revisions.select_revisions(
            plan,
            (
                _make_reg_entry(d1, exported_ts=EXPORT_V1),
                _make_reg_entry(
                    d2,
                    prior_manifest_sha256=d1["manifest_sha256"],
                    exported_ts=EXPORT_V2,
                    revision_reason="export_omission_correction",
                    revision_evidence_refs=["ev-m1"],
                    changed_cell_ids=["cell-a"],
                    fact_latest_ts=FACT_BEFORE_1,
                    fact_timing_verified=True,
                ),
                eb2,
            ),
            sel_v2,
        )
        r1 = next(r for r in rows if r["batch_id"] == "batch-01")
        assert r1["usable"] is False
        return {x["code"] for x in r1["reasons"]}

    # 1. timed_out -> succeeded on same run_id
    codes_to = _run_step(
        _make_cell_snap(
            "cell-a",
            arm_id="arm-a",
            terminal_status="timed_out",
            admitted=False,
        ),
        _make_cell_snap("cell-a", arm_id="arm-a", terminal_status="succeeded"),
    )
    assert "post_cutoff_execution" in codes_to

    # 2. in_progress -> terminal succeeded on same run_id
    codes_prog = _run_step(
        _make_cell_snap(
            "cell-a",
            arm_id="arm-a",
            progress_state="in_progress",
            terminal_status=None,
            admitted=False,
        ),
        _make_cell_snap("cell-a", arm_id="arm-a", terminal_status="succeeded"),
    )
    assert "post_cutoff_execution" in codes_prog

    # 3. synthetic -> observed laundering on same run_id
    c_syn = _make_cell_snap("cell-a", arm_id="arm-a", admitted=False)
    c_syn["observation_mode"] = "synthetic"
    c_syn["runs"][0]["observation_mode"] = "synthetic"
    codes_syn = _run_step(c_syn, _make_cell_snap("cell-a", arm_id="arm-a"))
    assert "execution_identity_changed" in codes_syn

    # 4. Immutable run field (turn_seq / run_role) altered on same run_id
    c_role1 = _make_cell_snap("cell-a", arm_id="arm-a")
    c_role2 = _make_cell_snap("cell-a", arm_id="arm-a")
    c_role2["runs"][0]["turn_seq"] = 2
    codes_role = _run_step(c_role1, c_role2)
    assert "execution_identity_changed" in codes_role

    # 5. Accounting regression: charged decreased in v2
    c_chg1 = _make_cell_snap("cell-a", arm_id="arm-a")
    c_chg1["charged"] = 3
    c_chg2 = _make_cell_snap("cell-a", arm_id="arm-a")
    c_chg2["charged"] = 1
    codes_chg = _run_step(c_chg1, c_chg2)
    assert "accounting_regression" in codes_chg


def test_m2_common_cause_exporter_temporal_and_global_prop() -> None:
    """M2: null exporter_id fails closed, early v2 not exempt, global prop."""
    plan = _make_f5_plan()
    b1_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        exporter_verified=False,
        exporter_id=None,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    sel_v1 = (_sel("batch-01", 1), _sel("batch-02", 1))
    rows_exp = c5_revisions.select_revisions(
        plan,
        (
            _make_reg_entry(b1_v1, exported_ts=EXPORT_V1),
            _make_reg_entry(b2_v1, exported_ts=EXPORT_V1),
        ),
        sel_v1,
    )
    # Null exporter_id with exporter_verified=False must block ALL partitions!
    for r in rows_exp:
        assert r["usable"] is False
        assert r["common_cause_isolated"] is True
        assert "shared_exporter_failure" in {x["code"] for x in r["reasons"]}
    # reconcile_selected must propagate shared_exporter_failure -> global_block
    inv_exp = c5_inventory.reconcile_selected(plan, rows_exp)
    assert inv_exp.global_blocked is True

    # Early batch-02 v2 (exported BEFORE batch-01's shared_exporter report)
    # must NOT be exempted as remediating the later-discovered shared defect!
    b1_clean = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b1_v2_late_cc = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", config_digest=SHA_C
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_v2_early = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=2,
        cell_snaps={
            "cell-c": _make_cell_snap(
                "cell-c", arm_id="arm-c", config_digest=SHA_C
            )
        },
    )
    rows_time = c5_revisions.select_revisions(
        plan,
        (
            _make_reg_entry(b1_clean, exported_ts=EXPORT_V1),
            _make_reg_entry(
                b1_v2_late_cc,
                prior_manifest_sha256=b1_clean["manifest_sha256"],
                exported_ts=EXPORT_V3,
                revision_reason="export_omission_correction",
                revision_evidence_refs=["ev-cc-late"],
                changed_cell_ids=["cell-a"],
                visible_changed_cell_ids=[],
                fact_latest_ts=FACT_BEFORE_1,
                fact_timing_verified=True,
                root_cause_scope="shared_exporter",
                root_cause_verified=True,
                root_cause_affected_batches=["batch-01", "batch-02"],
            ),
            _make_reg_entry(b2_v1, exported_ts=EXPORT_V1),
            _make_reg_entry(
                b2_v2_early,
                prior_manifest_sha256=b2_v1["manifest_sha256"],
                exported_ts=EXPORT_V2,
                revision_reason="export_omission_correction",
                revision_evidence_refs=["ev-b2-early"],
                changed_cell_ids=["cell-c"],
                visible_changed_cell_ids=[],
                fact_latest_ts=FACT_BEFORE_1,
                fact_timing_verified=True,
            ),
        ),
        (_sel("batch-01", 2), _sel("batch-02", 2)),
    )
    r_b2_early = next(r for r in rows_time if r["batch_id"] == "batch-02")
    assert r_b2_early["usable"] is False
    assert r_b2_early["common_cause_isolated"] is True
    assert "shared_common_cause_unremediated" in {
        x["code"] for x in r_b2_early["reasons"]
    }


def test_m3_closed_schema_affected_lock_dedup_and_quarantine() -> None:
    """M3: schema/integrity/conflict checks across all entry points."""
    plan = _make_f5_plan()
    b1_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    e1 = _make_reg_entry(b1_v1, exported_ts=EXPORT_V1)
    e2 = _make_reg_entry(b2_v1, exported_ts=EXPORT_V1)

    # 1. seal_body includes exported_ts/fact_latest_ts: different timestamps
    # on same 4-tuple must conflict, NOT deduplicate as idempotent!
    e1_diff_ts = _make_reg_entry(
        b1_v1, exported_ts=EXPORT_V2, fact_latest_ts=FACT_BEFORE_1
    )
    rows_ts_conf = c5_revisions.select_revisions(
        plan, (e1, e1_diff_ts, e2), (_sel("batch-01", 1), _sel("batch-02", 1))
    )
    r_tsc = next(r for r in rows_ts_conf if r["batch_id"] == "batch-01")
    assert r_tsc["usable"] is False
    assert "same_revision_content_conflict" in {
        x["code"] for x in r_tsc["reasons"]
    }

    # 2. quarantined_manifest_sha256s listing target itself -> conflict
    rows_qself = c5_revisions.select_revisions(
        plan,
        (e1, e2),
        (
            _sel(
                "batch-01",
                1,
                manifest_raw_sha256=b1_v1["manifest_sha256"],
                quarantined_manifest_sha256s=[b1_v1["manifest_sha256"]],
            ),
            _sel("batch-02", 1),
        ),
    )
    r_qself = next(r for r in rows_qself if r["batch_id"] == "batch-01")
    assert r_qself["usable"] is False
    assert "quarantine_target_conflict" in {
        x["code"] for x in r_qself["reasons"]
    }

    # 3. affected_comparisons: isolated forked row impacts comparisons
    b1_v1_fork = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", output_digest=SHA_5
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    fork_rows = c5_revisions.select_revisions(
        plan,
        (e1, _make_reg_entry(b1_v1_fork, exported_ts=EXPORT_V1), e2),
        (_sel("batch-01", 1), _sel("batch-02", 1)),
    )
    fork_imp = c5_revisions.affected_comparisons(plan, fork_rows)
    assert {c["comparison_id"] for c in fork_imp} == {"p1", "p2"}
    assert all(c["blocked"] is True for c in fork_imp)

    # 4. affected_comparisons: batch/cell closed validation & multi-run
    with pytest.raises(c5_revisions.RevisionError) as exc_ch_bool:
        c5_revisions.affected_comparisons(
            plan,
            (
                {
                    "executor_repo": "bot",
                    "batch_id": "batch-01",
                    "changed_cell_ids": ["cell-a"],
                    "batch_revision": True,
                },
            ),
        )
    assert exc_ch_bool.value.code == "invalid_format"

    with pytest.raises(c5_revisions.RevisionError) as exc_ch_part:
        c5_revisions.affected_comparisons(
            plan,
            (
                {
                    "executor_repo": "bot",
                    "batch_id": "batch-02",
                    "changed_cell_ids": ["cell-a"],
                },
            ),
        )
    assert exc_ch_part.value.code == "cell_partition_mismatch"

    with pytest.raises(c5_revisions.RevisionError) as exc_ch_vis:
        c5_revisions.affected_comparisons(
            plan,
            (
                {
                    "executor_repo": "bot",
                    "batch_id": "batch-01",
                    "changed_cell_ids": ["cell-a"],
                    "visible_changed_cell_ids": ["cell-b"],
                },
            ),
        )
    assert exc_ch_vis.value.code == "visible_change_scope_mismatch"

    with pytest.raises(c5_revisions.RevisionError) as exc_cell_part:
        c5_revisions.affected_comparisons(
            plan, ({"cell_id": "cell-a", "batch_id": "batch-02"},)
        )
    assert exc_cell_part.value.code == "cell_partition_mismatch"

    multi_run_cmp = c5_revisions.affected_comparisons(
        plan,
        (
            {
                "executor_repo": "bot",
                "batch_id": "batch-01",
                "changed_cell_ids": ["cell-a"],
                "unique_runs": [
                    {"cell_id": "cell-a", "run_id": "run-1"},
                    {"cell_id": "cell-a", "run_id": "run-2"},
                ],
            },
        ),
    )
    p1_mr = next(c for c in multi_run_cmp if c["comparison_id"] == "p1")
    assert len(p1_mr["unique_changed_runs"]) == 2
    assert len(p1_mr["rejudge_objects"]) == 2

    # 5. verify_analysis_lock_integrity rejects malformed fields even with
    # freshly computed valid lock_digest
    lock_ok = c5_revisions.build_analysis_lock(
        plan, (e1, e2), (_sel("batch-01", 1), _sel("batch-02", 1))
    )
    for field, bad_val in (
        ("reproducible", "yes"),
        ("auto_selected", True),
        ("locked_batches", True),
        ("locked_partitions", ["not-a-dict"]),
    ):
        forged = lock_ok.to_dict()
        forged[field] = bad_val
        body = {
            k: v
            for k, v in forged.items()
            if k not in {"lock_digest", "reproducible"}
        }
        forged["lock_digest"] = audit_common.canonical_json_digest(body)
        with pytest.raises(c5_revisions.RevisionError) as exc_lk:
            c5_revisions.verify_analysis_lock_integrity(forged)
        assert exc_lk.value.__cause__ is None

    # 6. reconcile_selected rejects contradictory known_defective + new_ok
    sel_ok = c5_revisions.select_revisions(
        plan, (e1, e2), (_sel("batch-01", 1), _sel("batch-02", 1))
    )
    forged_sel = c5_audit.thaw_value(sel_ok[0], "sel")
    forged_sel["known_defective"] = True
    forged_sel["new_conclusion_allowed"] = True
    sbody = {k: v for k, v in forged_sel.items() if k != "selection_digest"}
    forged_sel["selection_digest"] = audit_common.canonical_json_digest(sbody)
    with pytest.raises(c5_inventory.InventoryError) as exc_rs:
        c5_inventory.reconcile_selected(plan, (forged_sel, sel_ok[1]))
    assert exc_rs.value.code == "invalid_format"
    assert exc_rs.value.__cause__ is None


def test_minor_builder_cycles_cross_rev_sha_and_input_digest_visibility() -> (
    None
):
    """MINOR 1-3: builder empty/str checks, cycles/cross-rev SHA, input dig."""
    plan = _make_f5_plan()
    b1_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=1,
        cell_snaps={
            "cell-a": _make_cell_snap("cell-a", arm_id="arm-a"),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    b2_v1 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-02",
        batch_revision=1,
        cell_snaps={"cell-c": _make_cell_snap("cell-c", arm_id="arm-c")},
    )
    eb2 = _make_reg_entry(b2_v1, exported_ts=EXPORT_V1)

    # MINOR 1: explicit empty string rejected, bare str sequence rejected
    with pytest.raises(c5_revisions.RevisionError) as exc_emp:
        c5_revisions.build_registry_entry(
            audit=b1_v1, exported_ts=EXPORT_V1, manifest_raw_sha256=""
        )
    assert exc_emp.value.code == "invalid_format"

    with pytest.raises(c5_revisions.RevisionError) as exc_str:
        c5_revisions.build_registry_entry(
            audit=b1_v1, exported_ts=EXPORT_V1, changed_cell_ids="cell-a"
        )
    assert exc_str.value.code == "invalid_format"

    # MINOR 2: self-loop cycle (v2 -> v2) produces predecessor_cycle
    b1_self = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "cell-a": _make_cell_snap(
                "cell-a", arm_id="arm-a", config_digest=SHA_C
            ),
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    e_self = _make_reg_entry(
        b1_self,
        prior_manifest_sha256=b1_self["manifest_sha256"],
        exported_ts=EXPORT_V2,
        revision_reason="export_omission_correction",
        revision_evidence_refs=["ev-cyc"],
        changed_cell_ids=["cell-a"],
        fact_latest_ts=FACT_BEFORE_1,
        fact_timing_verified=True,
    )
    r_cyc = next(
        r
        for r in c5_revisions.select_revisions(
            plan,
            (_make_reg_entry(b1_v1, exported_ts=EXPORT_V1), e_self, eb2),
            (_sel("batch-01", 2), _sel("batch-02", 1)),
        )
        if r["batch_id"] == "batch-01"
    )
    assert r_cyc["usable"] is False
    assert "predecessor_cycle" in {x["code"] for x in r_cyc["reasons"]}

    # MINOR 2b: same manifest_sha256 across rev 1 & rev 2 -> conflict
    b1_same_sha_v2 = copy.deepcopy(b1_v1)
    b1_same_sha_v2["batch_revision"] = 2
    for cid, rk in b1_same_sha_v2["receipt_keys"].items():
        rk["batch_revision"] = 2
        body = {k: v for k, v in rk.items() if k != "receipt_key_digest"}
        rk["receipt_key_digest"] = audit_common.canonical_json_digest(body)
    e_same_sha = _make_reg_entry(
        b1_same_sha_v2,
        manifest_raw_sha256=b1_v1["manifest_sha256"],
        prior_manifest_sha256=b1_v1["manifest_sha256"],
        exported_ts=EXPORT_V2,
        revision_reason="export_omission_correction",
        revision_evidence_refs=["ev-dup-sha"],
        changed_cell_ids=["cell-a"],
        fact_latest_ts=FACT_BEFORE_1,
        fact_timing_verified=True,
    )
    r_dup_sha = next(
        r
        for r in c5_revisions.select_revisions(
            plan,
            (_make_reg_entry(b1_v1, exported_ts=EXPORT_V1), e_same_sha, eb2),
            (_sel("batch-01", 2), _sel("batch-02", 1)),
        )
        if r["batch_id"] == "batch-01"
    )
    assert r_dup_sha["usable"] is False
    assert "same_manifest_multiple_revisions" in {
        x["code"] for x in r_dup_sha["reasons"]
    }

    # MINOR 3: input_digest change triggers visible_changed_cell_ids -> rejudge
    c_in = _make_cell_snap("cell-a", arm_id="arm-a")
    c_in["runs"][0]["input_digest"] = SHA_5
    b1_in_v2 = _make_delivery(
        plan,
        executor_repo="bot",
        batch_id="batch-01",
        batch_revision=2,
        cell_snaps={
            "cell-a": c_in,
            "cell-b": _make_cell_snap("cell-b", arm_id="arm-b"),
        },
    )
    sel_in = c5_revisions.select_revisions(
        plan,
        (
            _make_reg_entry(b1_v1, exported_ts=EXPORT_V1),
            _make_reg_entry(
                b1_in_v2,
                prior_manifest_sha256=b1_v1["manifest_sha256"],
                exported_ts=EXPORT_V2,
                revision_reason="material_binding_backfill",
                revision_evidence_refs=["ev-in-01"],
                changed_cell_ids=["cell-a"],
                fact_latest_ts=FACT_BEFORE_1,
                fact_timing_verified=True,
            ),
            eb2,
        ),
        (_sel("batch-01", 2), _sel("batch-02", 1)),
    )
    r_in = next(r for r in sel_in if r["batch_id"] == "batch-01")
    assert r_in["usable"] is True
    assert r_in["visible_changed_cell_ids"] == ("cell-a",)
    imp_in = c5_revisions.affected_comparisons(plan, sel_in)
    assert all(c["rejudge_required"] is True for c in imp_in)
