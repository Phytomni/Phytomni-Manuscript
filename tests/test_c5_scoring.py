"""Independent tests for C5 Task 26: score reuse, joint blind, & goal."""

from __future__ import annotations

from collections.abc import Mapping
import copy
import dataclasses
import json
import math
import socket
from typing import Any

import pytest

from scripts import audit_common
from scripts import c5_eligibility
from scripts import c5_plan
from scripts import c5_revisions
from scripts import c5_scoring


EXP_ID = "exp-c5-score-01"
SHA_1 = "1" * 64
SHA_2 = "2" * 64
SHA_3 = "3" * 64
SHA_4 = "4" * 64
SHA_5 = "5" * 64
SHA_6 = "6" * 64
SHA_7 = "7" * 64
SHA_8 = "8" * 64
SHA_9 = "9" * 64
SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
SHA_D = "d" * 64
SHA_E = "e" * 64
SHA_F = "f" * 64

SECRET_GOLD = "SECRET_GOLD_SENTINEL_91427"
SECRET_JUDGE = "SECRET_JUDGE_SENTINEL_30841"
SECRET_PATH = "/" + "home" + "/alice/private_scores.json"
WIN_PATH = "C:\\" + "Users" + "\\bob\\blind_map.json"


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


def _sha(tag: str) -> str:
    return audit_common.canonical_json_digest({"tag": tag})


def _provenance(
    *,
    source_verified: bool = True,
    verification_method: str = "raw_recomputed",
    custodian_id: str = "custodian-manuscript-01",
    attestation_digest: str | None = SHA_1,
    self_signed: bool = False,
    source_kind: str = "bot_pack",
) -> dict[str, Any]:
    return {
        "source_verified": source_verified,
        "verification_method": verification_method,
        "custodian_id": custodian_id,
        "attestation_digest": attestation_digest,
        "self_signed": self_signed,
        "source_kind": source_kind,
    }


def _blinding(
    *,
    blinding_version: str = "blind-v1",
    blinding_verified: bool = True,
    blinding_map_digest: str | None = SHA_2,
    blind_ids: dict[str, str] | None = None,
    arm_identity_exposed: bool = False,
) -> dict[str, Any]:
    return {
        "blinding_version": blinding_version,
        "blinding_verified": blinding_verified,
        "blinding_map_digest": blinding_map_digest,
        "blind_ids": (
            {"single": "blind-s-001"} if blind_ids is None else blind_ids
        ),
        "arm_identity_exposed": arm_identity_exposed,
    }


def _single_visible(
    idx: int,
    *,
    presentation_version: str = "pres-v1",
    extra_citation: bool = False,
    answer_sha: str | None = None,
) -> dict[str, Any]:
    parts: list[dict[str, Any]] = [
        {
            "role": "question",
            "part_id": f"q-{idx:03d}",
            "content_sha256": _sha(f"question-{idx}"),
            "position": "single",
            "display_format": "markdown",
            "order_index": 0,
        },
        {
            "role": "context",
            "part_id": f"ctx-{idx:03d}",
            "content_sha256": _sha(f"context-{idx}"),
            "position": "single",
            "display_format": "markdown",
            "order_index": 1,
        },
        {
            "role": "answer",
            "part_id": f"ans-{idx:03d}",
            "content_sha256": (
                _sha(f"answer-{idx}") if answer_sha is None else answer_sha
            ),
            "position": "single",
            "display_format": "markdown",
            "order_index": 2,
        },
    ]
    if extra_citation:
        parts.append(
            {
                "role": "citation",
                "part_id": f"cit-{idx:03d}",
                "content_sha256": _sha(f"citation-new-{idx}"),
                "position": "single",
                "display_format": "markdown",
                "order_index": 3,
            }
        )
    return {
        "unit_kind": "single_answer",
        "presentation_version": presentation_version,
        "ordered_visible_parts": parts,
    }


def _joint_visible(
    *,
    left_tag: str = "left-ans-1",
    right_tag: str = "right-ans-1",
    order: tuple[str, str] = ("left", "right"),
    presentation_version: str = "pres-joint-v1",
    left_extra_citation: bool = False,
) -> dict[str, Any]:
    first, second = order
    first_sha = _sha(left_tag if first == "left" else right_tag)
    second_sha = _sha(right_tag if second == "right" else left_tag)
    parts: list[dict[str, Any]] = [
        {
            "role": "question",
            "part_id": "q-joint-01",
            "content_sha256": _sha("joint-question-01"),
            "position": "shared",
            "display_format": "markdown",
            "order_index": 0,
        },
        {
            "role": "answer",
            "part_id": f"slot-0-{first}",
            "content_sha256": first_sha,
            "position": "left",
            "slot_label": "A",
            "display_format": "markdown",
            "order_index": 1,
        },
        {
            "role": "answer",
            "part_id": f"slot-1-{second}",
            "content_sha256": second_sha,
            "position": "right",
            "slot_label": "B",
            "display_format": "markdown",
            "order_index": 2,
        },
    ]
    if left_extra_citation:
        parts.append(
            {
                "role": "citation",
                "part_id": "cit-left-new",
                "content_sha256": _sha("left-citation-added"),
                "position": "left" if first == "left" else "right",
                "slot_label": "A" if first == "left" else "B",
                "display_format": "markdown",
                "order_index": 3,
            }
        )
    return {
        "unit_kind": "joint_blind",
        "presentation_version": presentation_version,
        "ordered_visible_parts": parts,
    }


def _goal_visible(
    tag: str,
    *,
    presentation_version: str = "pres-goal-v1",
    extra_citation: bool = False,
) -> dict[str, Any]:
    parts: list[dict[str, Any]] = [
        {
            "role": "goal_statement",
            "part_id": f"goal-{tag}",
            "content_sha256": _sha(f"goal-stmt-{tag}"),
            "position": "single",
            "display_format": "markdown",
            "order_index": 0,
        },
        {
            "role": "output",
            "part_id": f"out-{tag}",
            "content_sha256": _sha(f"goal-out-{tag}"),
            "position": "single",
            "display_format": "markdown",
            "order_index": 1,
        },
    ]
    if extra_citation:
        parts.append(
            {
                "role": "citation",
                "part_id": f"cit-{tag}",
                "content_sha256": _sha(f"goal-cit-{tag}"),
                "position": "single",
                "display_format": "markdown",
                "order_index": 2,
            }
        )
    return {
        "unit_kind": "goal",
        "presentation_version": presentation_version,
        "ordered_visible_parts": parts,
    }


def _reuse_obj_single(
    idx: int,
    *,
    record_id: str | None = None,
    run_id: str | None = None,
    output_version: str = "rev-1",
    output_digest: str | None = None,
    visible_materials: dict[str, Any] | None = None,
    extra_citation: bool = False,
    non_visible_metadata: dict[str, Any] | None = None,
    display_position: str = "slot-single",
    blinding: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    evaluation_protocol_version: str = "eval-proto-v1",
    rubric_version: str = "rubric-v1",
    rubric_digest: str | None = SHA_3,
    scorer_kind: str = "automated",
    scorer_version: str = "scorer-v1",
    reviewer_identity_digest: str | None = None,
    gold_digest: str | None = SHA_4,
    status: str = "final",
    revoked: bool = False,
    disputed: bool = False,
    record_complete: bool = True,
    score: float | None = 1.0,
) -> dict[str, Any]:
    cid = f"cell-{idx:03d}"
    rid = f"run-{idx:03d}" if run_id is None else run_id
    out_d = _sha(f"out-{idx}") if output_digest is None else output_digest
    vm = (
        _single_visible(idx, extra_citation=extra_citation)
        if visible_materials is None
        else visible_materials
    )
    bl = (
        _blinding(blind_ids={"single": f"blind-obj-{idx:03d}"})
        if blinding is None
        else blinding
    )
    return {
        "schema_version": 1,
        "experiment_id": EXP_ID,
        "unit_kind": "single_answer",
        "object_id": f"obj-{idx:03d}",
        "evaluation_unit": "single_turn",
        "record_id": f"rec-{idx:03d}" if record_id is None else record_id,
        "cell_id": cid,
        "run_id": rid,
        "output_version": output_version,
        "output_digest": out_d,
        "visible_materials": vm,
        "display_position": display_position,
        "blinding": bl,
        "provenance": _provenance() if provenance is None else provenance,
        "evaluation_protocol_version": evaluation_protocol_version,
        "rubric_version": rubric_version,
        "rubric_digest": rubric_digest,
        "scorer_kind": scorer_kind,
        "scorer_version": scorer_version,
        "reviewer_identity_digest": reviewer_identity_digest,
        "gold_digest": gold_digest,
        "status": status,
        "revoked": revoked,
        "disputed": disputed,
        "record_complete": record_complete,
        "score": score,
        "non_visible_metadata": (
            {"deployment_evidence_digest": SHA_5, "batch_revision": 1}
            if non_visible_metadata is None
            else non_visible_metadata
        ),
    }


def _reuse_obj_joint(
    *,
    object_id: str = "pair-obj-001",
    record_id: str = "jrec-001",
    comparison_id: str = "cmp-001",
    left_cell_id: str = "cell-a",
    right_cell_id: str = "cell-b",
    left_run_id: str = "run-a",
    right_run_id: str = "run-b",
    left_output_version: str = "rev-1",
    right_output_version: str = "rev-1",
    left_output_digest: str = SHA_A,
    right_output_digest: str = SHA_B,
    display_order: tuple[str, str] = ("left", "right"),
    left_extra_citation: bool = False,
    blinding: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    status: str = "final",
    revoked: bool = False,
    disputed: bool = False,
    non_visible_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bl = (
        _blinding(
            blind_ids={"left": "blind-L-01", "right": "blind-R-01"},
            blinding_map_digest=SHA_6,
        )
        if blinding is None
        else blinding
    )
    left_pos = (
        "display_left" if display_order[0] == "left" else "display_right"
    )
    right_pos = (
        "display_right" if display_order[1] == "right" else "display_left"
    )
    return {
        "schema_version": 1,
        "experiment_id": EXP_ID,
        "unit_kind": "joint_blind",
        "object_id": object_id,
        "evaluation_unit": "single_turn",
        "record_id": record_id,
        "comparison_id": comparison_id,
        "left_cell_id": left_cell_id,
        "right_cell_id": right_cell_id,
        "left_run_id": left_run_id,
        "right_run_id": right_run_id,
        "left_output_version": left_output_version,
        "right_output_version": right_output_version,
        "left_output_digest": left_output_digest,
        "right_output_digest": right_output_digest,
        "visible_materials": _joint_visible(
            order=display_order,
            left_extra_citation=left_extra_citation,
        ),
        "display_order": list(display_order),
        "left_position": left_pos,
        "right_position": right_pos,
        "blinding": bl,
        "provenance": _provenance() if provenance is None else provenance,
        "evaluation_protocol_version": "eval-proto-v1",
        "rubric_version": "rubric-joint-v1",
        "rubric_digest": SHA_7,
        "scorer_kind": "human",
        "scorer_version": "panel-v1",
        "reviewer_identity_digest": SHA_8,
        "gold_digest": None,
        "status": status,
        "revoked": revoked,
        "disputed": disputed,
        "record_complete": True,
        "non_visible_metadata": (
            {"batch_revision": 1}
            if non_visible_metadata is None
            else non_visible_metadata
        ),
    }


def _make_eligibility_result(
    *,
    comparison_id: str = "cmp-001",
    left_cell_id: str = "cell-a",
    right_cell_id: str = "cell-b",
    left_arm_id: str = "arm-base",
    right_arm_id: str = "arm-sft",
    left_run_id: str = "run-a",
    right_run_id: str = "run-b",
    left_output_version: str = "rev-1",
    right_output_version: str = "rev-1",
    left_output_digest: str = SHA_A,
    right_output_digest: str = SHA_B,
    observation_mode: str = "observed",
    observation_verified: bool = True,
    template_changed: bool = False,
) -> c5_eligibility.EligibilityResult:
    """Build a genuine, cryptographically sealed Task 25 EligibilityResult."""
    registry = {
        "model-base": {
            "model_family": "phyto-qwen",
            "base_model": "qwen2.5-72b",
            "training_stage": "base",
            "allowed_deployments": ["dep-base-r1"],
            "deployment_generations": {"dep-base-r1": 1},
        },
        "model-sft": {
            "model_family": "phyto-qwen",
            "base_model": "qwen2.5-72b",
            "training_stage": "sft",
            "allowed_deployments": ["dep-sft-r1"],
            "deployment_generations": {"dep-sft-r1": 1},
        },
    }
    spec = {
        "schema_version": 1,
        "comparison_id": comparison_id,
        "experiment_id": EXP_ID,
        "arm_a_id": left_arm_id,
        "arm_b_id": right_arm_id,
        "comparison_unit": "single_turn",
        "comparison_family": "model_comparison",
        "target_factor": "model",
        "allowed_changed_fields": [
            "bound_model",
            "deployment_verified_version",
            "deployment_evidence_digest",
            "requested_model",
            "reported_model",
        ],
        "expected_direction": "same_family_stage_upgrade",
        "applicable_stages": ["generate"],
        "non_target_constraints": ["prompt_templates", "generation_params"],
        "evidence_mode": "none",
        "execution_mode": "controlled_experiment",
        "entry_mode": "direct_agent",
        "randomness_protocol": "seed_controlled",
        "model_registry": registry,
    }

    def _fact(
        cid: str,
        arm: str,
        rid: str,
        out_v: str,
        out_d: str,
        model: str,
        dep: str,
        tpl_sha: str,
    ) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "experiment_id": EXP_ID,
            "batch_id": "batch-1",
            "batch_revision": 1,
            "observation_id": "obs-01",
            "cell_id": cid,
            "scenario_id": "scn-01",
            "question_id": "q-01",
            "replicate_id": "rep-1",
            "arm_id": arm,
            "executor_repo": "bot",
            "input_source_stratum": "none",
            "execution_mode": "controlled_experiment",
            "entry_mode": "direct_agent",
            "evidence_mode": "none",
            "randomness_protocol": "seed_controlled",
            "observation_mode": observation_mode,
            "observation_verified": observation_verified,
            "audit_admitted": True,
            "witness_verified": True,
            "isolated": False,
            "upstream_disposition": (
                "admitted_observed"
                if observation_mode == "observed"
                else "synthetic_only"
            ),
            "workflow_profile": "chat-default",
            "workflow_version": "wf-v1",
            "run_id": rid,
            "run_role": "primary",
            "requested_config": f"cfg-{arm}",
            "output_version": out_v,
            "output_digest": out_d,
            "effective_config_digest": _sha(f"cfg-{model}"),
            "run_receipt_digest": _sha(f"rcpt-{rid}"),
            "budget_policy": {
                "turn_tool_cap": 4,
                "scenario_tool_cap": 8,
                "max_turns": 1,
                "unit": "actual_outbound_attempt",
            },
            "progress_state": "terminal",
            "run_status": "succeeded",
            "budget_status": "verified",
            "budget_violation": False,
            "seed_requested": 42,
            "initial_goal_id": "goal-01",
            "initial_goal_digest": SHA_9,
            "script_digest": SHA_C,
            "turns": [
                {
                    "turn_id": f"turn-{cid}-1",
                    "turn_seq": 1,
                    "goal_id": "goal-01",
                    "history_digest": SHA_1,
                    "input_digest": SHA_2,
                    "latest_input_digest": SHA_2,
                    "supplement_count": 0,
                    "dispatched": True,
                    "delivered_run_id": rid,
                    "delivered_output_digest": out_d,
                }
            ],
            "isolation": {
                "isolation_verified": True,
                "cache_policy": "disabled",
                "dedup_policy": "disabled",
                "cache_identity": f"cache-{cid}",
                "dedup_identity": f"dedup-{cid}",
                "cache_source_scopes": [],
                "dedup_source_scopes": [],
                "shared_inflight_coalescing": False,
                "registry_bleed": False,
            },
            "stages": [
                {
                    "stage_key": "generate",
                    "stage_order": 1,
                    "stage_status": "succeeded",
                    "stage_id": f"stg-{cid}-1",
                    "stage_entry_seq": 1,
                    "turn_seq": 1,
                    "run_id": rid,
                    "upstream_input_source": "initial_turn",
                    "stage_input_digest": SHA_2,
                    "stage_output_digest": out_d,
                    "prompt_digest": tpl_sha,
                    "prompt_templates": [
                        {"template_id": "chat-tpl", "sha256": tpl_sha}
                    ],
                    "tool_permissions": [],
                    "network_access": "none",
                    "retry_policy": {"max_attempts": 1, "backoff": "fixed"},
                    "cache_policy": "disabled",
                    "dedup_policy": "disabled",
                    "cache_identity": f"cache-{cid}",
                    "dedup_identity": f"dedup-{cid}",
                    "retrieval_policy": "none",
                    "internal_rerank_policy": "off",
                    "external_rerank_policy": "off",
                    "aggregation_status": "not_applicable",
                    "roles": [
                        {
                            "role_key": "generator",
                            "call_category": "model",
                            "requested_model": model,
                            "bound_model": model,
                            "reported_model": model,
                            "deployment_verified_version": dep,
                            "deployment_evidence_digest": _sha(f"dep-{dep}"),
                            "deployment_verified": True,
                            "seed_sent": 42,
                            "seed_verification": "verified",
                            "retrieval_mode": "none",
                            "internal_rerank": {
                                "applicable": False,
                                "policy": None,
                                "raw_status": None,
                                "effective": None,
                                "degraded_reason": None,
                            },
                            "external_rerank": {
                                "applicable": False,
                                "policy": None,
                                "raw_status": None,
                                "effective": None,
                                "degraded_reason": None,
                            },
                            "generation_params": {
                                "temperature": 0.0,
                                "top_p": 1.0,
                                "frequency_penalty": None,
                                "presence_penalty": None,
                                "n": 1,
                                "max_tokens": 512,
                                "reasoning_effort": None,
                                "response_format_type": "text",
                                "missing_evidence_reasons": [],
                            },
                            "policy_deviation_codes": [],
                            "execution_source": "attempt",
                            "missing_evidence_reasons": [],
                        }
                    ],
                }
            ],
            "missing_evidence_reasons": [],
            "non_attributable_reasons": [],
        }

    left = _fact(
        left_cell_id,
        left_arm_id,
        left_run_id,
        left_output_version,
        left_output_digest,
        "model-base",
        "dep-base-r1",
        SHA_D,
    )
    right = _fact(
        right_cell_id,
        right_arm_id,
        right_run_id,
        right_output_version,
        right_output_digest,
        "model-sft",
        "dep-sft-r1",
        SHA_E if template_changed else SHA_D,
    )
    return c5_eligibility.compare_facts(spec, left, right)


def _single_judgment(
    *,
    record_id: str,
    cell_id: str,
    run_id: str,
    output_version: str = "rev-1",
    output_digest: str = SHA_A,
    score: float | None = 0.8,
    status: str = "final",
    revoked: bool = False,
    disputed: bool = False,
    visible_materials: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    blinding: dict[str, Any] | None = None,
    rubric_version: str = "rubric-v1",
    rubric_digest: str | None = SHA_3,
    scorer_version: str = "scorer-v1",
    gold_digest: str | None = SHA_4,
    prior_record_id: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "section": "single_answer",
        "record_id": record_id,
        "experiment_id": EXP_ID,
        "cell_id": cell_id,
        "run_id": run_id,
        "output_version": output_version,
        "output_digest": output_digest,
        "evaluation_protocol_version": "eval-proto-v1",
        "rubric_version": rubric_version,
        "rubric_digest": rubric_digest,
        "scorer_kind": "automated",
        "scorer_version": scorer_version,
        "gold_digest": gold_digest,
        "status": status,
        "score": score,
        "revoked": revoked,
        "disputed": disputed,
        "provenance": _provenance() if provenance is None else provenance,
        "visible_materials": visible_materials,
        "blinding": (
            _blinding(blind_ids={"single": f"blind-{cell_id}"})
            if blinding is None
            else blinding
        ),
        "prior_record_id": prior_record_id,
    }


def _joint_judgment(
    *,
    record_id: str = "jverdict-01",
    record_kind: str = "final",
    comparison_id: str = "cmp-001",
    left_cell_id: str = "cell-a",
    right_cell_id: str = "cell-b",
    left_run_id: str = "run-a",
    right_run_id: str = "run-b",
    left_output_version: str = "rev-1",
    right_output_version: str = "rev-1",
    left_output_digest: str = SHA_A,
    right_output_digest: str = SHA_B,
    display_order: tuple[str, str] = ("left", "right"),
    displayed_verdict: str | None = "display_left_win",
    resolved_verdict: str | None = None,
    panel_protocol: str = "majority_vote",
    expected_votes: int | None = None,
    reviewer_identity_digest: str | None = SHA_8,
    status: str = "final",
    revoked: bool = False,
    disputed: bool = False,
    blinding: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    visible_materials: dict[str, Any] | None = None,
    prior_record_id: str | None = None,
) -> dict[str, Any]:
    bl = (
        _blinding(
            blind_ids={"left": "blind-L-01", "right": "blind-R-01"},
            blinding_map_digest=SHA_6,
        )
        if blinding is None
        else blinding
    )
    vm = (
        _joint_visible(order=display_order)
        if visible_materials is None
        else visible_materials
    )
    return {
        "schema_version": 1,
        "section": "joint_blind",
        "record_id": record_id,
        "record_kind": record_kind,
        "experiment_id": EXP_ID,
        "comparison_id": comparison_id,
        "left_cell_id": left_cell_id,
        "right_cell_id": right_cell_id,
        "left_run_id": left_run_id,
        "right_run_id": right_run_id,
        "left_output_version": left_output_version,
        "right_output_version": right_output_version,
        "left_output_digest": left_output_digest,
        "right_output_digest": right_output_digest,
        "display_order": list(display_order),
        "displayed_verdict": displayed_verdict,
        "resolved_verdict": resolved_verdict,
        "panel_protocol": panel_protocol,
        "expected_votes": expected_votes,
        "reviewer_identity_digest": reviewer_identity_digest,
        "blinding": bl,
        "evaluation_protocol_version": "eval-proto-v1",
        "rubric_version": "rubric-joint-v1",
        "rubric_digest": SHA_7,
        "scorer_kind": "human",
        "scorer_version": "panel-v1",
        "status": status,
        "revoked": revoked,
        "disputed": disputed,
        "provenance": _provenance() if provenance is None else provenance,
        "visible_materials": vm,
        "prior_record_id": prior_record_id,
    }


def _goal_cell(
    *,
    cell_id: str = "cell-a",
    arm_id: str = "arm-base",
    run_id: str | None = "run-a",
    output_version: str | None = "rev-1",
    output_digest: str | None = SHA_A,
    progress_state: str = "terminal",
    run_status: str = "succeeded",
    budget_status: str = "verified",
    budget_violation: bool = False,
    observation_mode: str = "observed",
    observation_verified: bool = True,
    script_exited_cleanly: bool = True,
    visible_materials: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment_id": EXP_ID,
        "cell_id": cell_id,
        "arm_id": arm_id,
        "scenario_id": "scn-01",
        "goal_id": "goal-01",
        "goal_digest": SHA_9,
        "completion_rule_version": "goal-rule-v1",
        "completion_rule_digest": SHA_F,
        "progress_state": progress_state,
        "run_status": run_status,
        "budget_status": budget_status,
        "budget_violation": budget_violation,
        "observation_mode": observation_mode,
        "observation_verified": observation_verified,
        "run_id": run_id,
        "output_version": output_version,
        "output_digest": output_digest,
        "script_exited_cleanly": script_exited_cleanly,
        "visible_materials": (
            _goal_visible(cell_id)
            if visible_materials is None and run_id is not None
            else visible_materials
        ),
    }


def _goal_record(
    *,
    record_id: str = "grec-a-01",
    cell_id: str = "cell-a",
    run_id: str | None = "run-a",
    output_version: str | None = "rev-1",
    output_digest: str | None = SHA_A,
    achieved: bool | None = True,
    status: str = "final",
    revoked: bool = False,
    disputed: bool = False,
    provenance: dict[str, Any] | None = None,
    verification_evidence_digest: str | None = SHA_E,
    visible_materials: dict[str, Any] | None = None,
    prior_record_id: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "section": "goal",
        "record_id": record_id,
        "experiment_id": EXP_ID,
        "cell_id": cell_id,
        "goal_id": "goal-01",
        "goal_digest": SHA_9,
        "completion_rule_version": "goal-rule-v1",
        "completion_rule_digest": SHA_F,
        "run_id": run_id,
        "output_version": output_version,
        "output_digest": output_digest,
        "status": status,
        "achieved": achieved,
        "revoked": revoked,
        "disputed": disputed,
        "scorer_kind": "automated",
        "scorer_version": "goal-checker-v1",
        "provenance": _provenance() if provenance is None else provenance,
        "verification_evidence_digest": verification_evidence_digest,
        "visible_materials": (
            _goal_visible(cell_id)
            if visible_materials is None
            else visible_materials
        ),
        "prior_record_id": prior_record_id,
    }


# ---------------------------------------------------------------------------
# 1. Core Plan L1014-1032 test: test_reuse_visible_materials
# ---------------------------------------------------------------------------


def test_reuse_visible_materials() -> None:
    """100 objects (3 non-visible deploy, 2 new visible citations), joint,
    reordering, missing vs valid zero, blinding/scorer/revoked/disputed."""
    # Build 100 independent evaluation objects:
    # - 0..2: ONLY non-visible deployment evidence supplemented -> reused
    # - 3..4: new visible citation added -> needs_review
    # - 5..99: unchanged -> reused
    batch_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for idx in range(100):
        prev = _reuse_obj_single(idx)
        curr = copy.deepcopy(prev)
        if idx in (0, 1, 2):
            curr["non_visible_metadata"] = {
                "deployment_evidence_digest": _sha(f"deploy-supp-{idx}"),
                "deployment_verified_version": "dep-base-r1",
                "batch_revision": 2,
            }
        elif idx in (3, 4):
            curr["visible_materials"] = _single_visible(
                idx, extra_citation=True
            )
            curr["non_visible_metadata"] = {
                "deployment_evidence_digest": SHA_5,
                "batch_revision": 2,
            }
        batch_pairs.append((prev, curr))

    r = c5_scoring.evaluate_reuse_batch(batch_pairs)
    assert isinstance(r, Mapping)
    assert r.total == 100
    assert r.non_visible_only_changed == 3
    assert set(r.needs_review_object_ids) == {"obj-003", "obj-004"}
    assert set(r.non_visible_changed_object_ids) == {
        "obj-000",
        "obj-001",
        "obj-002",
    }
    assert r.bot_exportable is False
    # Verify per-object explanations for 98/2 and preservation of prior IDs
    for idx in range(100):
        oid = f"obj-{idx:03d}"
        exp = r.explanations[oid]
        assert exp["previous_record_id"] == f"rec-{idx:03d}"
        assert exp["eligibility_recheck_required"] is True
        if idx in (3, 4):
            assert exp["needs_review"] is True
            assert "visible_materials_changed" in exp["reason_codes"]
        elif idx in (0, 1, 2):
            assert exp["reused"] is True
            assert exp["non_visible_metadata_changed"] is True
            assert exp["reason_codes"] == ()
        else:
            assert exp["reused"] is True
            assert exp["non_visible_metadata_changed"] is False

    # Joint blind with 3 independent reviewer votes -> counts as 1 pair,
    # NEVER 3 pairs and NEVER invents single-arm scores.
    elig = _make_eligibility_result()
    joint_pair_spec = {
        "schema_version": 1,
        "eligibility": elig,
        "evaluation_form": "joint_blind",
        "display_order": ["left", "right"],
        "blinding": _blinding(
            blind_ids={"left": "blind-L-01", "right": "blind-R-01"},
            blinding_map_digest=SHA_6,
        ),
        "joint_visible_materials": _joint_visible(order=("left", "right")),
    }
    votes = (
        _joint_judgment(
            record_id="vote-1",
            record_kind="vote",
            displayed_verdict="display_left_win",
            expected_votes=3,
            reviewer_identity_digest=_sha("rev-1"),
        ),
        _joint_judgment(
            record_id="vote-2",
            record_kind="vote",
            displayed_verdict="display_left_win",
            expected_votes=3,
            reviewer_identity_digest=_sha("rev-2"),
        ),
        _joint_judgment(
            record_id="vote-3",
            record_kind="vote",
            displayed_verdict="display_right_win",
            expected_votes=3,
            reviewer_identity_digest=_sha("rev-3"),
        ),
    )
    joint = c5_scoring.attach_verdict(joint_pair_spec, votes)
    assert joint.verdict == "left_win"
    assert joint.vote_count == 3
    assert joint.real_scored is True and joint.real_pairs == 1
    assert joint.left_score is None and joint.right_score is None
    assert joint.bot_exportable is False

    # Reordered presentation (left/right swapped) invalidates reuse & pair
    prev_joint = _reuse_obj_joint(display_order=("left", "right"))
    curr_reordered = _reuse_obj_joint(display_order=("right", "left"))
    reordered = c5_scoring.reuse_decision(prev_joint, curr_reordered)
    assert "display_order_changed" in reordered.reason_codes
    assert "visible_materials_changed" in reordered.reason_codes
    assert reordered.previous_record_id == "jrec-001"
    assert reordered.overwrites_previous_record is False

    # Also verify attach_verdict rejects reusing a ("left", "right") judgment
    # on a pair expecting ("right", "left")
    reordered_pair_spec = dict(joint_pair_spec)
    reordered_pair_spec["display_order"] = ["right", "left"]
    reordered_pair_spec["joint_visible_materials"] = _joint_visible(
        order=("right", "left")
    )
    reordered_attached = c5_scoring.attach_verdict(
        reordered_pair_spec,
        (_joint_judgment(display_order=("left", "right")),),
    )
    assert reordered_attached.needs_review is True
    assert reordered_attached.reordered is True
    assert reordered_attached.pairs == 0
    assert reordered_attached.verdict is None
    assert reordered_attached.score is None

    # Missing judgment -> NEVER filled with zero
    single_pair_spec = {
        "schema_version": 1,
        "eligibility": elig,
        "evaluation_form": "single_answer",
    }
    missing = c5_scoring.attach_verdict(single_pair_spec, ())
    assert missing.pairs == 0
    assert missing.scored is False
    assert missing.has_valid_score is False
    assert "missing_left_judgment" in missing.reason_codes
    assert "missing_right_judgment" in missing.reason_codes

    # Exact Plan L1018-1020 assertions verbatim:
    assert (r.reused, r.needs_review) == (98, 2)
    assert joint.pairs == 1 and not joint.single_scores
    assert reordered.needs_review and missing.score is None

    # Valid zero score (0.0) vs missing (None)
    zero_pair = c5_scoring.attach_verdict(
        single_pair_spec,
        (
            _single_judgment(
                record_id="s-l-zero",
                cell_id="cell-a",
                run_id="run-a",
                output_digest=SHA_A,
                score=0.0,
            ),
            _single_judgment(
                record_id="s-r-zero",
                cell_id="cell-b",
                run_id="run-b",
                output_digest=SHA_B,
                score=0.0,
            ),
        ),
    )
    assert zero_pair.scored is True
    assert zero_pair.has_valid_score is True
    assert zero_pair.pairs == 1
    assert zero_pair.left_score == 0.0
    assert zero_pair.right_score == 0.0
    assert zero_pair.score == 0.0
    assert zero_pair.single_scores["left"] == 0.0
    assert zero_pair.single_scores["right"] == 0.0

    # Missing only one side in single_answer -> score is None
    one_side = c5_scoring.attach_verdict(
        single_pair_spec,
        (
            _single_judgment(
                record_id="s-l-only",
                cell_id="cell-a",
                run_id="run-a",
                output_digest=SHA_A,
                score=0.9,
            ),
        ),
    )
    assert one_side.score is None
    assert one_side.pairs == 0
    assert one_side.scored is False
    assert one_side.has_valid_score is False
    assert "missing_right_judgment" in one_side.reason_codes

    # Swapped display order recorded consistently resolves canonical direction
    swapped_valid = c5_scoring.attach_verdict(
        reordered_pair_spec,
        (
            _joint_judgment(
                record_id="j-swapped-ok",
                display_order=("right", "left"),
                displayed_verdict="display_left_win",
            ),
        ),
    )
    assert swapped_valid.pairs == 1
    assert swapped_valid.verdict == "right_win"
    assert not swapped_valid.single_scores

    # Individual reuse_decision invalidation triggers
    base_prev = _reuse_obj_single(50)

    # Display position changed
    c_pos = copy.deepcopy(base_prev)
    c_pos["display_position"] = "slot-second"
    d_pos = c5_scoring.reuse_decision(base_prev, c_pos)
    assert (
        d_pos.needs_review
        and "display_position_changed" in d_pos.reason_codes
    )

    # Blind ID changed
    c_blind = copy.deepcopy(base_prev)
    c_blind["blinding"]["blind_ids"] = {"single": "blind-obj-999"}
    d_blind = c5_scoring.reuse_decision(base_prev, c_blind)
    assert d_blind.needs_review and "blind_id_changed" in d_blind.reason_codes

    # Blinding exposed arm identity
    c_exp = copy.deepcopy(base_prev)
    c_exp["blinding"]["arm_identity_exposed"] = True
    d_exp = c5_scoring.reuse_decision(base_prev, c_exp)
    assert d_exp.needs_review and "blinding_compromised" in d_exp.reason_codes

    # Scorer version changed
    c_sc = copy.deepcopy(base_prev)
    c_sc["scorer_version"] = "scorer-v2"
    d_sc = c5_scoring.reuse_decision(base_prev, c_sc)
    assert d_sc.needs_review and "scorer_version_changed" in d_sc.reason_codes

    # Rubric & gold changed (non-short-circuiting reports both!)
    c_rg = copy.deepcopy(base_prev)
    c_rg["rubric_version"] = "rubric-v2"
    c_rg["gold_digest"] = SHA_E
    d_rg = c5_scoring.reuse_decision(base_prev, c_rg)
    assert d_rg.needs_review
    assert "rubric_version_changed" in d_rg.reason_codes
    assert "gold_digest_changed" in d_rg.reason_codes

    # Revoked and disputed flags
    p_rev = copy.deepcopy(base_prev)
    p_rev["revoked"] = True
    d_rev = c5_scoring.reuse_decision(p_rev, base_prev)
    assert d_rev.needs_review and "prior_record_revoked" in d_rev.reason_codes

    p_disp = copy.deepcopy(base_prev)
    p_disp["disputed"] = True
    d_disp = c5_scoring.reuse_decision(p_disp, base_prev)
    assert d_disp.needs_review
    assert "prior_record_disputed" in d_disp.reason_codes

    # Digest-only or self-signed provenance fails reuse
    c_dig = copy.deepcopy(base_prev)
    c_dig["provenance"]["verification_method"] = "digest_only"
    d_dig = c5_scoring.reuse_decision(base_prev, c_dig)
    assert d_dig.needs_review
    assert "digest_only_provenance_insufficient" in d_dig.reason_codes

    c_self = copy.deepcopy(base_prev)
    c_self["provenance"]["self_signed"] = True
    d_self = c5_scoring.reuse_decision(base_prev, c_self)
    assert d_self.needs_review
    assert "self_signed_provenance_rejected" in d_self.reason_codes

    # Multi-vote fail-closed: revoked vote, disputed vote, tie, dup reviewer
    votes_rev = list(votes)
    votes_rev[2] = _joint_judgment(
        record_id="vote-3-rev",
        record_kind="vote",
        displayed_verdict="display_right_win",
        expected_votes=3,
        reviewer_identity_digest=_sha("rev-3"),
        revoked=True,
    )
    j_rev = c5_scoring.attach_verdict(joint_pair_spec, tuple(votes_rev))
    assert j_rev.pairs == 0 and j_rev.verdict is None and j_rev.needs_review
    assert "record_revoked" in j_rev.reason_codes

    votes_disp = list(votes)
    votes_disp[1] = _joint_judgment(
        record_id="vote-2-disp",
        record_kind="vote",
        displayed_verdict="display_left_win",
        expected_votes=3,
        reviewer_identity_digest=_sha("rev-2"),
        disputed=True,
    )
    j_disp = c5_scoring.attach_verdict(joint_pair_spec, tuple(votes_disp))
    assert j_disp.pairs == 0 and j_disp.verdict is None and j_disp.needs_review
    assert "record_disputed" in j_disp.reason_codes

    votes_split = (
        _joint_judgment(
            record_id="vs-1",
            record_kind="vote",
            displayed_verdict="display_left_win",
            expected_votes=3,
            reviewer_identity_digest=_sha("rev-1"),
        ),
        _joint_judgment(
            record_id="vs-2",
            record_kind="vote",
            displayed_verdict="display_right_win",
            expected_votes=3,
            reviewer_identity_digest=_sha("rev-2"),
        ),
        _joint_judgment(
            record_id="vs-3",
            record_kind="vote",
            displayed_verdict="tie",
            expected_votes=3,
            reviewer_identity_digest=_sha("rev-3"),
        ),
    )
    j_split = c5_scoring.attach_verdict(joint_pair_spec, votes_split)
    assert j_split.pairs == 0 and j_split.verdict is None
    assert "no_panel_majority" in j_split.reason_codes

    # Eligibility-first gate: ineligible pair & synthetic real_eligible gate
    inelig = _make_eligibility_result(template_changed=True)
    assert not inelig.eligible
    inelig_v = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": inelig,
            "evaluation_form": "single_answer",
        },
        (
            _single_judgment(
                record_id="in-l",
                cell_id="cell-a",
                run_id="run-a",
                output_digest=SHA_A,
                score=1.0,
            ),
            _single_judgment(
                record_id="in-r",
                cell_id="cell-b",
                run_id="run-b",
                output_digest=SHA_B,
                score=1.0,
            ),
        ),
    )
    assert inelig_v.eligible is False
    assert inelig_v.scored is False
    assert inelig_v.pairs == 0
    assert inelig_v.score is None
    assert not inelig_v.single_scores
    assert "pair_not_eligible" in inelig_v.reason_codes

    synth_elig = _make_eligibility_result(
        observation_mode="synthetic", observation_verified=False
    )
    assert synth_elig.eligible is True
    assert synth_elig.real_eligible is False
    synth_v = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": synth_elig,
            "evaluation_form": "single_answer",
        },
        (
            _single_judgment(
                record_id="sy-l",
                cell_id="cell-a",
                run_id="run-a",
                output_digest=SHA_A,
                score=0.5,
            ),
            _single_judgment(
                record_id="sy-r",
                cell_id="cell-b",
                run_id="run-b",
                output_digest=SHA_B,
                score=0.9,
            ),
        ),
    )
    assert synth_v.eligible is True and synth_v.scored is True
    assert synth_v.pairs == 1
    assert synth_v.real_eligible is False
    assert synth_v.real_scored is False
    assert synth_v.real_pairs == 0

    # Recompute statistics across 3 distinct pairs (valid zero, missing, synth)
    elig_miss = _make_eligibility_result(
        left_cell_id="cell-a2",
        right_cell_id="cell-b2",
        left_run_id="run-a2",
        right_run_id="run-b2",
    )
    missing_2 = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": elig_miss,
            "evaluation_form": "single_answer",
        },
        (),
    )
    synth_elig_3 = _make_eligibility_result(
        left_cell_id="cell-a3",
        right_cell_id="cell-b3",
        left_run_id="run-a3",
        right_run_id="run-b3",
        observation_mode="synthetic",
        observation_verified=False,
    )
    synth_v_3 = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": synth_elig_3,
            "evaluation_form": "single_answer",
        },
        (
            _single_judgment(
                record_id="sy3-l",
                cell_id="cell-a3",
                run_id="run-a3",
                output_digest=SHA_A,
                score=0.5,
            ),
            _single_judgment(
                record_id="sy3-r",
                cell_id="cell-b3",
                run_id="run-b3",
                output_digest=SHA_B,
                score=0.9,
            ),
        ),
    )
    stats = c5_scoring.recompute_statistics((zero_pair, missing_2, synth_v_3))
    assert stats.total_pairs == 3
    assert stats.scored_pairs == 2
    assert stats.real_scored_pairs == 1
    cmp_stats = stats.by_comparison["cmp-001"]
    assert cmp_stats["valid_zero_pairs"] == 1
    assert cmp_stats["real_valid_zero_pairs"] == 1
    assert cmp_stats["missing_score_pairs"] == 1
    assert math.isclose(cmp_stats["mean_delta"], 0.2, rel_tol=1e-12)
    assert math.isclose(cmp_stats["real_mean_delta"], 0.0, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 2. F5 cross-comparison & cross-batch revision invalidation + recomputation
# ---------------------------------------------------------------------------


def test_f5_revision_invalidation_and_recomputation() -> None:
    """F5: one shared cell across 2 cross-batch comparisons; visible change
    invalidates once per execution, recomputes comparisons & joint pairs."""
    # Single-answer objects:
    # - cell-shared (batch-1) used in cmp-1 (vs cell-b1 in batch-2) and
    #   cmp-2 (vs cell-b2 in batch-2)
    # - cell-u1 (batch-1) only gets non-visible deployment metadata supplement
    #   in cmp-3 (vs cell-u2 in batch-2)
    prev_shared = _reuse_obj_single(10, record_id="rec-shared-v1")
    curr_shared = copy.deepcopy(prev_shared)
    curr_shared["visible_materials"] = _single_visible(
        10, extra_citation=True
    )

    prev_b1 = _reuse_obj_single(11, record_id="rec-b1-v1")
    prev_b2 = _reuse_obj_single(12, record_id="rec-b2-v1")

    prev_u1 = _reuse_obj_single(13, record_id="rec-u1-v1")
    curr_u1 = copy.deepcopy(prev_u1)
    curr_u1["non_visible_metadata"] = {
        "deployment_evidence_digest": _sha("u1-deploy-supp"),
        "batch_revision": 2,
    }
    prev_u2 = _reuse_obj_single(14, record_id="rec-u2-v1")

    batch = c5_scoring.evaluate_reuse_batch(
        (
            (prev_shared, curr_shared),
            (prev_b1, copy.deepcopy(prev_b1)),
            (prev_b2, copy.deepcopy(prev_b2)),
            (prev_u1, curr_u1),
            (prev_u2, copy.deepcopy(prev_u2)),
        )
    )
    # Exactly 1 execution object invalidated, 4 reused (including u1!)
    assert (batch.reused, batch.needs_review) == (4, 1)
    assert batch.needs_review_object_ids == ("obj-010",)
    assert batch.non_visible_changed_object_ids == ("obj-013",)

    # Verify cross-comparison recomputation when shared cell's old score
    # no longer matches new visible materials digest
    elig_1 = _make_eligibility_result(
        comparison_id="cmp-f5-1",
        left_cell_id="cell-010",
        right_cell_id="cell-011",
        left_run_id="run-010",
        right_run_id="run-011",
        left_output_digest=_sha("out-10"),
        right_output_digest=_sha("out-11"),
    )
    elig_2 = _make_eligibility_result(
        comparison_id="cmp-f5-2",
        left_cell_id="cell-010",
        right_cell_id="cell-012",
        left_run_id="run-010",
        right_run_id="run-012",
        left_output_digest=_sha("out-10"),
        right_output_digest=_sha("out-12"),
    )
    elig_3 = _make_eligibility_result(
        comparison_id="cmp-f5-3",
        left_cell_id="cell-013",
        right_cell_id="cell-014",
        left_run_id="run-013",
        right_run_id="run-014",
        left_output_digest=_sha("out-13"),
        right_output_digest=_sha("out-14"),
    )

    old_j_shared = _single_judgment(
        record_id="rec-shared-v1",
        cell_id="cell-010",
        run_id="run-010",
        output_digest=_sha("out-10"),
        score=0.4,
        visible_materials=_single_visible(10, extra_citation=False),
    )
    j_b1 = _single_judgment(
        record_id="rec-b1-v1",
        cell_id="cell-011",
        run_id="run-011",
        output_digest=_sha("out-11"),
        score=0.9,
        visible_materials=_single_visible(11),
    )
    j_b2 = _single_judgment(
        record_id="rec-b2-v1",
        cell_id="cell-012",
        run_id="run-012",
        output_digest=_sha("out-12"),
        score=0.8,
        visible_materials=_single_visible(12),
    )
    j_u1 = _single_judgment(
        record_id="rec-u1-v1",
        cell_id="cell-013",
        run_id="run-013",
        output_digest=_sha("out-13"),
        score=0.5,
        visible_materials=_single_visible(13),
    )
    j_u2 = _single_judgment(
        record_id="rec-u2-v1",
        cell_id="cell-014",
        run_id="run-014",
        output_digest=_sha("out-14"),
        score=0.75,
        visible_materials=_single_visible(14),
    )

    # Post-revision expected visible materials on left side of cmp-1 & cmp-2
    v1 = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": elig_1,
            "evaluation_form": "single_answer",
            "left_visible_materials": curr_shared["visible_materials"],
            "right_visible_materials": _single_visible(11),
        },
        (old_j_shared, j_b1),
    )
    v2 = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": elig_2,
            "evaluation_form": "single_answer",
            "left_visible_materials": curr_shared["visible_materials"],
            "right_visible_materials": _single_visible(12),
        },
        (old_j_shared, j_b2),
    )
    v3 = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": elig_3,
            "evaluation_form": "single_answer",
            "left_visible_materials": curr_u1["visible_materials"],
            "right_visible_materials": _single_visible(14),
        },
        (j_u1, j_u2),
    )
    assert v1.needs_review and v1.score is None and v1.pairs == 0
    assert "visible_materials_changed" in v1.reason_codes
    assert v2.needs_review and v2.score is None and v2.pairs == 0
    assert v3.scored and not v3.needs_review and v3.pairs == 1
    assert math.isclose(v3.delta, 0.25, rel_tol=1e-12)

    recomp = c5_scoring.recompute_statistics((v1, v2, v3))
    assert recomp.scored_pairs == 1
    assert recomp.needs_review_pairs == 2
    assert recomp.by_comparison["cmp-f5-1"]["scored_pairs"] == 0
    assert recomp.by_comparison["cmp-f5-2"]["scored_pairs"] == 0
    assert recomp.by_comparison["cmp-f5-3"]["scored_pairs"] == 1

    # Joint-blind F5: changing ONE side invalidates BOTH joint pairs touching
    # cell-shared while keeping unrelated joint pair reusable
    j_p1_prev = _reuse_obj_joint(
        object_id="jp-1",
        record_id="jrec-1",
        comparison_id="cmp-f5-1",
        left_cell_id="cell-010",
        right_cell_id="cell-011",
    )
    j_p1_curr = _reuse_obj_joint(
        object_id="jp-1",
        record_id="jrec-1",
        comparison_id="cmp-f5-1",
        left_cell_id="cell-010",
        right_cell_id="cell-011",
        left_extra_citation=True,
    )
    j_p2_prev = _reuse_obj_joint(
        object_id="jp-2",
        record_id="jrec-2",
        comparison_id="cmp-f5-2",
        left_cell_id="cell-010",
        right_cell_id="cell-012",
    )
    j_p2_curr = _reuse_obj_joint(
        object_id="jp-2",
        record_id="jrec-2",
        comparison_id="cmp-f5-2",
        left_cell_id="cell-010",
        right_cell_id="cell-012",
        left_extra_citation=True,
    )
    j_p3_prev = _reuse_obj_joint(
        object_id="jp-3",
        record_id="jrec-3",
        comparison_id="cmp-f5-3",
        left_cell_id="cell-013",
        right_cell_id="cell-014",
    )
    j_p3_curr = copy.deepcopy(j_p3_prev)
    j_p3_curr["non_visible_metadata"] = {"batch_revision": 2}

    j_batch = c5_scoring.evaluate_reuse_batch(
        (
            (j_p1_prev, j_p1_curr),
            (j_p2_prev, j_p2_curr),
            (j_p3_prev, j_p3_curr),
        )
    )
    assert (j_batch.reused, j_batch.needs_review) == (1, 2)
    assert set(j_batch.needs_review_object_ids) == {"jp-1", "jp-2"}
    assert j_batch.reused_object_ids == ("jp-3",)

    # Confirm consistency with Task 24 c5_revisions.affected_comparisons
    plan = _make_f5_plan()
    affected = c5_revisions.affected_comparisons(
        plan,
        (
            {
                "executor_repo": "bot",
                "batch_id": "batch-1",
                "changed_cell_ids": ["cell-010", "cell-013"],
                "visible_changed_cell_ids": ["cell-010"],
            },
        ),
    )
    affected_by_id = {row["comparison_id"]: row for row in affected}
    assert affected_by_id["cmp-f5-1"]["rejudge_required"] is True
    assert affected_by_id["cmp-f5-2"]["rejudge_required"] is True
    assert affected_by_id["cmp-f5-3"]["rejudge_required"] is False


# ---------------------------------------------------------------------------
# 3. Core Plan L1033-1035 test: test_goal_not_preference
# ---------------------------------------------------------------------------


def test_goal_not_preference() -> None:
    """Left wins joint preference while both arms fail goal; missing right
    arm does not block left arm goal completion; revision invalidates only
    the changed arm; script success != goal completion; scores.json strict
    3-way partition."""
    # (A) Joint blind says left_win, YET both arms fail independent goal check
    elig = _make_eligibility_result()
    joint_left_win = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": elig,
            "evaluation_form": "joint_blind",
            "display_order": ["left", "right"],
        },
        (_joint_judgment(displayed_verdict="display_left_win"),),
    )
    assert joint_left_win.pairs == 1
    assert joint_left_win.verdict == "left_win"

    left_cell = _goal_cell(
        cell_id="cell-a",
        arm_id="arm-base",
        run_id="run-a",
        output_digest=SHA_A,
    )
    right_cell = _goal_cell(
        cell_id="cell-b", arm_id="arm-sft", run_id="run-b", output_digest=SHA_B
    )
    left_goal_fail = c5_scoring.judge_goal(
        left_cell,
        _goal_record(
            record_id="g-left-fail",
            cell_id="cell-a",
            run_id="run-a",
            output_digest=SHA_A,
            achieved=False,
        ),
    )
    right_goal_fail = c5_scoring.judge_goal(
        right_cell,
        _goal_record(
            record_id="g-right-fail",
            cell_id="cell-b",
            run_id="run-b",
            output_digest=SHA_B,
            achieved=False,
        ),
    )
    assert left_goal_fail.completed is False
    assert left_goal_fail.not_completed is True
    assert left_goal_fail.goal_achieved is False
    assert left_goal_fail.outcome == "not_completed"
    assert right_goal_fail.completed is False
    assert right_goal_fail.not_completed is True
    assert right_goal_fail.goal_achieved is False
    assert right_goal_fail.outcome == "not_completed"

    # (B) Missing right arm (not_run, no record) -> left arm STILL completes!
    missing_right_cell = _goal_cell(
        cell_id="cell-b",
        arm_id="arm-sft",
        run_id=None,
        output_version=None,
        output_digest=None,
        progress_state="not_run",
        run_status="unknown",
        budget_status="unverified",
        script_exited_cleanly=False,
        visible_materials=None,
    )
    right_missing_goal = c5_scoring.judge_goal(missing_right_cell, None)
    assert right_missing_goal.outcome == "unknown"
    assert right_missing_goal.unknown is True
    assert right_missing_goal.completed is False
    assert right_missing_goal.not_completed is False

    left_indep_goal = c5_scoring.judge_goal(
        left_cell,
        _goal_record(
            record_id="g-left-ok",
            cell_id="cell-a",
            run_id="run-a",
            output_digest=SHA_A,
            achieved=True,
        ),
    )
    assert left_indep_goal.outcome == "completed"
    assert left_indep_goal.completed is True
    assert left_indep_goal.within_budget_completed is True
    assert left_indep_goal.real_completed is True
    assert left_indep_goal.needs_review is False

    # (C) Script exited cleanly + run_status="succeeded" != goal completed!
    unadj_goal = c5_scoring.judge_goal(left_cell, None)
    assert unadj_goal.completed is False
    assert unadj_goal.unknown is True
    assert unadj_goal.outcome == "unknown"
    assert "missing_goal_record" in unadj_goal.reason_codes

    unadj_rec_goal = c5_scoring.judge_goal(
        left_cell,
        _goal_record(
            record_id="g-unadj",
            cell_id="cell-a",
            run_id="run-a",
            output_digest=SHA_A,
            achieved=None,
            status="unadjudicated",
        ),
    )
    assert unadj_rec_goal.completed is False
    assert unadj_rec_goal.unknown is True
    assert unadj_rec_goal.outcome == "unknown"

    # (D) Budget interaction: over-budget completion != within_budget_completed
    over_budget_cell = _goal_cell(
        cell_id="cell-a",
        budget_status="violated",
        budget_violation=True,
    )
    over_goal = c5_scoring.judge_goal(
        over_budget_cell,
        _goal_record(record_id="g-over", achieved=True),
    )
    assert over_goal.goal_achieved is True
    assert over_goal.within_budget_completed is False
    assert over_goal.completed is False
    assert over_goal.budget_violated is True
    assert over_goal.outcome == "not_completed"
    assert "completed_over_budget" in over_goal.reason_codes

    unver_budget_cell = _goal_cell(
        cell_id="cell-a", budget_status="unverified"
    )
    unver_goal = c5_scoring.judge_goal(
        unver_budget_cell,
        _goal_record(record_id="g-unver-b", achieved=True),
    )
    assert unver_goal.goal_achieved is True
    assert unver_goal.completed is False
    assert unver_goal.unknown is True
    assert unver_goal.budget_verified is False
    assert unver_goal.outcome == "unknown"

    # (E) Revision changes visible materials ONLY on left arm -> left goal
    # verdict invalidated, unchanged right arm goal verdict stays valid!
    left_cell_rev2 = _goal_cell(
        cell_id="cell-a",
        arm_id="arm-base",
        run_id="run-a",
        output_digest=SHA_A,
        visible_materials=_goal_visible("cell-a", extra_citation=True),
    )
    old_left_rec = _goal_record(
        record_id="g-left-v1",
        cell_id="cell-a",
        run_id="run-a",
        output_digest=SHA_A,
        achieved=True,
    )
    old_right_rec = _goal_record(
        record_id="g-right-v1",
        cell_id="cell-b",
        run_id="run-b",
        output_digest=SHA_B,
        achieved=True,
    )
    rev_left = c5_scoring.judge_goal(left_cell_rev2, old_left_rec)
    rev_right = c5_scoring.judge_goal(right_cell, old_right_rec)
    assert rev_left.needs_review is True
    assert rev_left.completed is False
    assert rev_left.outcome == "unknown"
    assert rev_left.previous_record_id == "g-left-v1"
    assert "visible_materials_changed" in rev_left.reason_codes
    assert rev_right.needs_review is False
    assert rev_right.completed is True
    assert rev_right.outcome == "completed"

    # Synthetic cell cannot be real_completed
    synth_cell = _goal_cell(
        observation_mode="synthetic", observation_verified=False
    )
    synth_goal = c5_scoring.judge_goal(
        synth_cell, _goal_record(record_id="g-synth", achieved=True)
    )
    assert synth_goal.completed is True
    assert synth_goal.real_completed is False

    # (F) scores.json strict three-way partition validation
    valid_scores_doc = {
        "schema_version": 1,
        "scoring_protocol_version": c5_scoring.SCORING_PROTOCOL_VERSION,
        "experiment_id": EXP_ID,
        "goal": [old_left_rec, old_right_rec],
        "single_answer": [
            _single_judgment(
                record_id="sa-1",
                cell_id="cell-a",
                run_id="run-a",
                output_digest=SHA_A,
                score=0.75,
            )
        ],
        "joint_blind": [_joint_judgment(record_id="jb-1")],
    }
    parsed = c5_scoring.validate_scores_document(valid_scores_doc)
    assert parsed.bot_exportable is False
    assert len(parsed.goal) == 2
    assert len(parsed.single_answer) == 1
    assert len(parsed.joint_blind) == 1
    assert c5_scoring.verify_scores_document_integrity(parsed) == (
        parsed.scores_digest
    )

    # Round-trip via strict JSON bytes loader
    raw_bytes = audit_common.canonical_json_bytes(parsed.to_dict())
    loaded = c5_scoring.load_scores_document(raw_bytes)
    assert loaded.scores_digest == parsed.scores_digest

    # Cross-section mixing MUST be rejected
    mixed_goal_in_sa = copy.deepcopy(valid_scores_doc)
    mixed_goal_in_sa["single_answer"].append(
        _goal_record(record_id="g-mixed-1")
    )
    with pytest.raises(c5_scoring.ScoringError) as exc_mix1:
        c5_scoring.validate_scores_document(mixed_goal_in_sa)
    assert exc_mix1.value.code == "section_mismatch"

    mixed_sa_in_jb = copy.deepcopy(valid_scores_doc)
    mixed_sa_in_jb["joint_blind"].append(
        _single_judgment(
            record_id="sa-mixed-1",
            cell_id="cell-a",
            run_id="run-a",
            output_digest=SHA_A,
        )
    )
    with pytest.raises(c5_scoring.ScoringError) as exc_mix2:
        c5_scoring.validate_scores_document(mixed_sa_in_jb)
    assert exc_mix2.value.code == "section_mismatch"

    mixed_jb_in_goal = copy.deepcopy(valid_scores_doc)
    mixed_jb_in_goal["goal"].append(_joint_judgment(record_id="jb-mixed-1"))
    with pytest.raises(c5_scoring.ScoringError) as exc_mix3:
        c5_scoring.validate_scores_document(mixed_jb_in_goal)
    assert exc_mix3.value.code == "section_mismatch"

    # Duplicate record_id across sections MUST be rejected
    dup_id_doc = copy.deepcopy(valid_scores_doc)
    dup_id_doc["single_answer"][0]["record_id"] = "g-left-v1"
    with pytest.raises(c5_scoring.ScoringError) as exc_dup:
        c5_scoring.validate_scores_document(dup_id_doc)
    assert exc_dup.value.code == "duplicate_record_id"


# ---------------------------------------------------------------------------
# 4. Closed schema, adversarial, integrity, & Bot blind boundary tests
# ---------------------------------------------------------------------------


def test_closed_schema_adversarial_and_bot_blind_boundary() -> None:
    """Reject bool-as-int/float, NaN/Inf, unknown keys, local paths, cycles,
    tampered digests, and enforce Bot blind boundary + sanitized errors."""
    base = _reuse_obj_single(1)

    # bool-as-int in schema_version
    bad_bool_sv = copy.deepcopy(base)
    bad_bool_sv["schema_version"] = True
    with pytest.raises(c5_scoring.ScoringError) as e1:
        c5_scoring.reuse_decision(bad_bool_sv, base)
    assert e1.value.__cause__ is None and e1.value.__suppress_context__ is True

    # bool-as-float in score
    bad_bool_sc = copy.deepcopy(base)
    bad_bool_sc["score"] = True
    with pytest.raises(c5_scoring.ScoringError):
        c5_scoring.reuse_decision(bad_bool_sc, base)

    # NaN / Inf / -Inf
    for bad_num in (math.nan, math.inf, -math.inf):
        bad_f = copy.deepcopy(base)
        bad_f["score"] = bad_num
        with pytest.raises(c5_scoring.ScoringError):
            c5_scoring.reuse_decision(bad_f, base)

    # Unknown extra key in closed schema
    bad_extra = copy.deepcopy(base)
    bad_extra["unexpected_field"] = "nope"
    with pytest.raises(c5_scoring.ScoringError) as e_ext:
        c5_scoring.reuse_decision(bad_extra, base)
    assert e_ext.value.code == "invalid_format"

    # Local paths rejected without echoing path
    for p_val in (SECRET_PATH, WIN_PATH):
        bad_path = copy.deepcopy(base)
        bad_path["non_visible_metadata"] = {"note": p_val}
        with pytest.raises(c5_scoring.ScoringError) as e_path:
            c5_scoring.reuse_decision(bad_path, base)
        assert "alice" not in str(e_path.value)
        assert "bob" not in str(e_path.value)

    # Cyclic mapping and cyclic list rejected cleanly (no RecursionError)
    cyc_map: dict[str, Any] = copy.deepcopy(base)
    cyc_map["non_visible_metadata"] = {}
    cyc_map["non_visible_metadata"]["self"] = cyc_map["non_visible_metadata"]
    with pytest.raises(c5_scoring.ScoringError):
        c5_scoring.reuse_decision(cyc_map, base)

    cyc_list: list[Any] = []
    cyc_list.append(cyc_list)
    bad_cyc_l = copy.deepcopy(base)
    bad_cyc_l["non_visible_metadata"] = {"loop": cyc_list}
    with pytest.raises(c5_scoring.ScoringError):
        c5_scoring.reuse_decision(bad_cyc_l, base)

    # Unpaired UTF-16 surrogate rejected
    bad_sur = copy.deepcopy(base)
    bad_sur["non_visible_metadata"] = {"bad": "\ud800"}
    with pytest.raises(c5_scoring.ScoringError):
        c5_scoring.reuse_decision(bad_sur, base)

    # Secret sentinel never leaked in error messages
    bad_secret = copy.deepcopy(base)
    bad_secret["record_id"] = SECRET_GOLD
    bad_secret["schema_version"] = "not-int"
    with pytest.raises(c5_scoring.ScoringError) as e_sec:
        c5_scoring.reuse_decision(bad_secret, base)
    assert SECRET_GOLD not in str(e_sec.value)
    assert SECRET_JUDGE not in str(e_sec.value)

    # Tampered eligibility_digest rejected by attach_verdict
    inelig = _make_eligibility_result(template_changed=True)
    forged_elig = inelig.to_dict()
    forged_elig["eligible"] = True
    forged_elig["real_eligible"] = True
    forged_elig["real_admitted_count"] = 1
    with pytest.raises(c5_scoring.ScoringError) as e_tamper:
        c5_scoring.attach_verdict(
            {
                "schema_version": 1,
                "eligibility": forged_elig,
                "evaluation_form": "single_answer",
            },
            (),
        )
    assert e_tamper.value.code == "eligibility_digest_mismatch"

    # Tampered visible_materials_digest rejected
    bad_vmd = copy.deepcopy(base)
    bad_vmd["visible_materials_digest"] = SHA_F
    with pytest.raises(c5_scoring.ScoringError) as e_vmd:
        c5_scoring.reuse_decision(bad_vmd, base)
    assert e_vmd.value.code == "visible_materials_digest_mismatch"

    # Tampered output digests detected by integrity verifiers
    dec = c5_scoring.reuse_decision(base, base)
    assert c5_scoring.verify_reuse_decision_integrity(dec) == (
        dec.decision_digest
    )
    tampered_dec = dec.to_dict()
    tampered_dec["reused"] = False
    with pytest.raises(c5_scoring.ScoringError) as e_dec:
        c5_scoring.verify_reuse_decision_integrity(tampered_dec)
    assert e_dec.value.code == "decision_digest_mismatch"

    elig_ok = _make_eligibility_result()
    pv = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": elig_ok,
            "evaluation_form": "joint_blind",
        },
        (_joint_judgment(),),
    )
    assert c5_scoring.verify_pair_verdict_integrity(pv) == pv.verdict_digest
    tampered_pv = pv.to_dict()
    tampered_pv["verdict"] = "right_win"
    with pytest.raises(c5_scoring.ScoringError) as e_pv:
        c5_scoring.verify_pair_verdict_integrity(tampered_pv)
    assert e_pv.value.code == "verdict_digest_mismatch"

    gv = c5_scoring.judge_goal(_goal_cell(), _goal_record())
    assert c5_scoring.verify_goal_verdict_integrity(gv) == (
        gv.goal_verdict_digest
    )
    tampered_gv = gv.to_dict()
    tampered_gv["completed"] = False
    with pytest.raises(c5_scoring.ScoringError) as e_gv:
        c5_scoring.verify_goal_verdict_integrity(tampered_gv)
    assert e_gv.value.code == "goal_verdict_digest_mismatch"

    # Immutability check on returned dataclasses
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(dec, "reused", False)

    # Bot blind export boundary: clean projection passes; any scoring/gold/
    # blinding artifact or field is rejected!
    plan = _make_f5_plan()
    proj = c5_plan.project(plan, "bot", "batch-1")
    c5_scoring.assert_bot_blind_boundary(proj)

    for forbidden_obj in (dec, pv, gv):
        with pytest.raises(c5_scoring.ScoringError) as e_bot:
            c5_scoring.assert_bot_blind_boundary(forbidden_obj)
        assert e_bot.value.code == "forbidden_bot_export_field"

    for bad_key in (
        "scores",
        "gold_digest",
        "blinding_map_digest",
        "blind_ids",
        "verdict",
        "reviewer_identity_digest",
        "displayed_verdict",
    ):
        leaky = {"experiment_id": EXP_ID, "nested": {bad_key: "x"}}
        with pytest.raises(c5_scoring.ScoringError) as e_leak:
            c5_scoring.assert_bot_blind_boundary(leaky)
        assert e_leak.value.code == "forbidden_bot_export_field"

    # Strict JSON loader rejects duplicate keys and BOM
    dup_json = b'{"schema_version": 1, "schema_version": 1}'
    with pytest.raises(c5_scoring.ScoringError):
        c5_scoring.load_scores_document(dup_json)
    bom_json = b"\xef\xbb\xbf" + json.dumps({"schema_version": 1}).encode()
    with pytest.raises(c5_scoring.ScoringError):
        c5_scoring.load_scores_document(bom_json)

    # Batch summary & statistics integrity verifiers detect tampering
    batch_sum = c5_scoring.evaluate_reuse_batch(((base, base),))
    assert c5_scoring.verify_reuse_batch_integrity(batch_sum) == (
        batch_sum.summary_digest
    )
    tampered_batch = batch_sum.to_dict()
    tampered_batch["reused"] = 0
    with pytest.raises(c5_scoring.ScoringError) as e_bs:
        c5_scoring.verify_reuse_batch_integrity(tampered_batch)
    assert e_bs.value.code == "summary_digest_mismatch"

    stats_ok = c5_scoring.recompute_statistics((pv,), (gv,))
    assert c5_scoring.verify_statistics_integrity(stats_ok) == (
        stats_ok.statistics_digest
    )
    tampered_stats = stats_ok.to_dict()
    tampered_stats["scored_pairs"] = 99
    with pytest.raises(c5_scoring.ScoringError) as e_st:
        c5_scoring.verify_statistics_integrity(tampered_stats)
    assert e_st.value.code == "statistics_digest_mismatch"


def test_direct_eligibility_supersede_panel_and_goal_reuse_edge_cases() -> (
    None
):
    """Cover direct EligibilityResult, part-order sensitivity, non-destructive
    supersede chains vs cherry-picking, panel guards, and goal reuse/stats."""
    elig = _make_eligibility_result()

    # Direct EligibilityResult & dict snapshot accepted without wrapper
    sa_pair = (
        _single_judgment(
            record_id="dir-l",
            cell_id="cell-a",
            run_id="run-a",
            output_digest=SHA_A,
            score=0,
        ),
        _single_judgment(
            record_id="dir-r",
            cell_id="cell-b",
            run_id="run-b",
            output_digest=SHA_B,
            score=1.0,
        ),
    )
    v_direct = c5_scoring.attach_verdict(elig, sa_pair)
    v_snap = c5_scoring.attach_verdict(elig.to_dict(), sa_pair)
    assert v_direct.scored and v_direct.left_score == 0.0
    assert v_direct.score == 1.0
    assert v_direct.verdict_digest == v_snap.verdict_digest

    # Mixing single_answer and joint_blind judgments raises section_mismatch
    with pytest.raises(c5_scoring.ScoringError) as e_mix:
        c5_scoring.attach_verdict(elig, (sa_pair[0], _joint_judgment()))
    assert e_mix.value.code == "section_mismatch"

    # Passing a goal record to attach_verdict raises section_mismatch
    with pytest.raises(c5_scoring.ScoringError) as e_gmix:
        c5_scoring.attach_verdict(elig, (_goal_record(),))
    assert e_gmix.value.code == "section_mismatch"

    # Part-order swap inside ordered_visible_parts changes digest & invalidates
    vm_a = {
        "unit_kind": "single_answer",
        "presentation_version": "pres-v1",
        "ordered_visible_parts": [
            {"role": "question", "content_sha256": SHA_1},
            {"role": "citation", "content_sha256": SHA_2},
            {"role": "citation", "content_sha256": SHA_3},
        ],
    }
    vm_b = {
        "unit_kind": "single_answer",
        "presentation_version": "pres-v1",
        "ordered_visible_parts": [
            {"role": "question", "content_sha256": SHA_1},
            {"role": "citation", "content_sha256": SHA_3},
            {"role": "citation", "content_sha256": SHA_2},
        ],
    }
    assert c5_scoring.visible_materials_digest(vm_a) != (
        c5_scoring.visible_materials_digest(vm_b)
    )
    dec_order = c5_scoring.reuse_decision(
        _reuse_obj_single(20, visible_materials=vm_a),
        _reuse_obj_single(20, visible_materials=vm_b),
    )
    assert dec_order.needs_review
    assert "visible_materials_changed" in dec_order.reason_codes

    # Non-destructive supersede preserves old revoked ID while blocking
    # competing non-revoked finals (no cherry-picking)
    old_rev = _single_judgment(
        record_id="sa-l-v1",
        cell_id="cell-a",
        run_id="run-a",
        output_digest=SHA_A,
        score=0.2,
        status="revoked",
        revoked=True,
    )
    new_final = _single_judgment(
        record_id="sa-l-v2",
        cell_id="cell-a",
        run_id="run-a",
        output_digest=SHA_A,
        score=0.7,
        prior_record_id="sa-l-v1",
    )
    right_final = _single_judgment(
        record_id="sa-r-v1",
        cell_id="cell-b",
        run_id="run-b",
        output_digest=SHA_B,
        score=0.9,
    )
    v_sup = c5_scoring.attach_verdict(elig, (old_rev, new_final, right_final))
    assert v_sup.scored and v_sup.pairs == 1
    assert "sa-l-v1" in v_sup.previous_record_ids
    assert "sa-l-v2" in v_sup.record_ids

    competing = _single_judgment(
        record_id="sa-l-alt",
        cell_id="cell-a",
        run_id="run-a",
        output_digest=SHA_A,
        score=1.0,
    )
    v_conflict = c5_scoring.attach_verdict(
        elig, (new_final, competing, right_final)
    )
    assert not v_conflict.scored and v_conflict.score is None
    assert "conflicting_final_judgments" in v_conflict.reason_codes

    # Joint-blind pool filtering + swapped cell_id detection + panel guards
    pool = (
        _joint_judgment(record_id="jb-match", comparison_id="cmp-001"),
        _joint_judgment(
            record_id="jb-other",
            comparison_id="cmp-999",
            left_cell_id="cell-x",
            right_cell_id="cell-y",
        ),
    )
    v_pool = c5_scoring.attach_verdict(elig, pool)
    assert v_pool.scored and v_pool.pairs == 1
    assert v_pool.record_ids == ("jb-match",)

    swapped_cells = _joint_judgment(
        record_id="jb-swap-cells",
        left_cell_id="cell-b",
        right_cell_id="cell-a",
    )
    v_swapped = c5_scoring.attach_verdict(elig, (swapped_cells,))
    assert not v_swapped.scored and v_swapped.needs_review
    assert "cell_id_mismatch" in v_swapped.reason_codes

    # Duplicate reviewer vote & unanimous disagreement & wrong resolved_verdict
    dup_rev_votes = (
        _joint_judgment(
            record_id="dv-1",
            record_kind="vote",
            reviewer_identity_digest=SHA_8,
            expected_votes=2,
        ),
        _joint_judgment(
            record_id="dv-2",
            record_kind="vote",
            reviewer_identity_digest=SHA_8,
            expected_votes=2,
        ),
    )
    v_dup_rev = c5_scoring.attach_verdict(elig, dup_rev_votes)
    assert not v_dup_rev.scored and v_dup_rev.pairs == 0
    assert "duplicate_reviewer_vote" in v_dup_rev.reason_codes

    unanim_disagree = (
        _joint_judgment(
            record_id="un-1",
            record_kind="vote",
            panel_protocol="unanimous",
            displayed_verdict="display_left_win",
            reviewer_identity_digest=_sha("u1"),
            expected_votes=2,
        ),
        _joint_judgment(
            record_id="un-2",
            record_kind="vote",
            panel_protocol="unanimous",
            displayed_verdict="display_right_win",
            reviewer_identity_digest=_sha("u2"),
            expected_votes=2,
        ),
    )
    v_unanim = c5_scoring.attach_verdict(elig, unanim_disagree)
    assert not v_unanim.scored and v_unanim.pairs == 0
    assert "unresolved_panel_disagreement" in v_unanim.reason_codes

    bad_map = _joint_judgment(
        record_id="bm-1",
        display_order=("right", "left"),
        displayed_verdict="display_left_win",
        resolved_verdict="left_win",
    )
    v_bad_map = c5_scoring.attach_verdict(elig, (bad_map,))
    assert not v_bad_map.scored and v_bad_map.needs_review
    assert "verdict_mapping_mismatch" in v_bad_map.reason_codes

    # Goal reuse_decision & human missing reviewer identity
    prev_g = {
        "schema_version": 1,
        "experiment_id": EXP_ID,
        "unit_kind": "goal",
        "object_id": "gobj-01",
        "evaluation_unit": "goal",
        "record_id": "grec-01",
        "cell_id": "cell-a",
        "run_id": "run-a",
        "output_version": "rev-1",
        "output_digest": SHA_A,
        "goal_id": "goal-01",
        "goal_digest": SHA_9,
        "completion_rule_version": "goal-rule-v1",
        "completion_rule_digest": SHA_F,
        "visible_materials": _goal_visible("cell-a"),
        "provenance": _provenance(),
        "evaluation_protocol_version": "eval-proto-v1",
        "rubric_version": "goal-rule-v1",
        "scorer_kind": "human",
        "scorer_version": "panel-v1",
        "reviewer_identity_digest": SHA_8,
        "status": "final",
        "revoked": False,
        "disputed": False,
        "achieved": True,
        "non_visible_metadata": {"batch_revision": 1},
    }
    curr_g_nv = copy.deepcopy(prev_g)
    curr_g_nv["non_visible_metadata"] = {"batch_revision": 2}
    dg_ok = c5_scoring.reuse_decision(prev_g, curr_g_nv)
    assert dg_ok.reused and dg_ok.non_visible_metadata_changed

    curr_g_rule = copy.deepcopy(prev_g)
    curr_g_rule["completion_rule_version"] = "goal-rule-v2"
    curr_g_rule["reviewer_identity_digest"] = None
    dg_bad = c5_scoring.reuse_decision(prev_g, curr_g_rule)
    assert dg_bad.needs_review
    assert "completion_rule_changed" in dg_bad.reason_codes
    assert "missing_reviewer_identity" in dg_bad.reason_codes

    # Goal provenance & evidence fail-closed checks + cohort bounds (6, 2, 2)
    g_dig = c5_scoring.judge_goal(
        _goal_cell(),
        _goal_record(
            record_id="g-dig",
            provenance=_provenance(verification_method="digest_only"),
        ),
    )
    assert g_dig.needs_review and not g_dig.completed
    assert "digest_only_provenance_insufficient" in g_dig.reason_codes

    g_no_ev = c5_scoring.judge_goal(
        _goal_cell(),
        _goal_record(record_id="g-noev", verification_evidence_digest=None),
    )
    assert g_no_ev.needs_review and not g_no_ev.completed
    assert "missing_verification_evidence" in g_no_ev.reason_codes

    failed_unver = c5_scoring.judge_goal(
        _goal_cell(
            run_status="failed",
            budget_status="unverified",
            output_digest=None,
            output_version=None,
            visible_materials=None,
        ),
        None,
    )
    assert failed_unver.not_completed is True
    assert failed_unver.budget_verified is False

    # 10-cell cohort: 6 completed, 2 not_completed, 2 unknown -> [0.6, 0.8]
    g_verdicts = []
    for i in range(6):
        g_verdicts.append(
            c5_scoring.judge_goal(
                _goal_cell(cell_id=f"c-ok-{i}", run_id=f"r-ok-{i}"),
                _goal_record(
                    record_id=f"gr-ok-{i}",
                    cell_id=f"c-ok-{i}",
                    run_id=f"r-ok-{i}",
                    achieved=True,
                ),
            )
        )
    for i in range(2):
        g_verdicts.append(
            c5_scoring.judge_goal(
                _goal_cell(cell_id=f"c-no-{i}", run_id=f"r-no-{i}"),
                _goal_record(
                    record_id=f"gr-no-{i}",
                    cell_id=f"c-no-{i}",
                    run_id=f"r-no-{i}",
                    achieved=False,
                ),
            )
        )
    for i in range(2):
        g_verdicts.append(
            c5_scoring.judge_goal(
                _goal_cell(
                    cell_id=f"c-uk-{i}",
                    run_id=None,
                    output_version=None,
                    output_digest=None,
                    progress_state="not_run",
                    run_status="unknown",
                    budget_status="unverified",
                    visible_materials=None,
                ),
                None,
            )
        )
    g_stats = c5_scoring.recompute_statistics((), tuple(g_verdicts))
    arm_st = g_stats.by_arm["arm-base"]
    counts = (
        arm_st["completed"],
        arm_st["not_completed"],
        arm_st["unknown"],
    )
    assert counts == (6, 2, 2)
    assert arm_st["rate"] is None
    assert math.isclose(arm_st["bounds"][0], 0.6, rel_tol=1e-12)
    assert math.isclose(arm_st["bounds"][1], 0.8, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 5. Adversarial review regressions: B1-B4, M1-M6, m1-m4
# ---------------------------------------------------------------------------


def test_review_blockers_b1_to_b4() -> None:
    """Cover BLOCKER findings B1 (multi-final crash), B2 (panel loopholes),
    B3 (enforced pair constraints), and B4 (strict optional field typing)."""
    elig = _make_eligibility_result()

    # [B1] Multiple conflicting active joint_blind finals with no votes must
    # NOT raise IndexError; must fail closed with null display/blinding.
    f1 = _joint_judgment(
        record_id="jf-1", displayed_verdict="display_left_win"
    )
    f2 = _joint_judgment(
        record_id="jf-2", displayed_verdict="display_right_win"
    )
    v_b1 = c5_scoring.attach_verdict(elig, (f1, f2))
    assert v_b1.scored is False
    assert v_b1.pairs == 0
    assert v_b1.needs_review is True
    assert v_b1.verdict is None
    assert v_b1.display_order is None
    assert v_b1.blinding_map_digest is None
    assert "conflicting_final_judgments" in v_b1.reason_codes

    # [B2] Anonymous vote (reviewer_identity_digest=None) blocked
    anon_votes = (
        _joint_judgment(
            record_id="av-1",
            record_kind="vote",
            reviewer_identity_digest=None,
            expected_votes=2,
        ),
        _joint_judgment(
            record_id="av-2",
            record_kind="vote",
            reviewer_identity_digest=None,
            expected_votes=2,
        ),
    )
    v_anon = c5_scoring.attach_verdict(elig, anon_votes)
    assert not v_anon.scored and v_anon.pairs == 0 and v_anon.needs_review
    assert "missing_reviewer_identity" in v_anon.reason_codes

    # [B2] Human final joint verdict without reviewer_identity_digest blocked
    anon_final = _joint_judgment(
        record_id="af-1", reviewer_identity_digest=None
    )
    v_af = c5_scoring.attach_verdict(elig, (anon_final,))
    assert not v_af.scored and v_af.needs_review
    assert "missing_reviewer_identity" in v_af.reason_codes

    # [B2] panel_protocol="single_adjudicator" rejects multiple votes
    single_adj_multi = (
        _joint_judgment(
            record_id="sa-v1",
            record_kind="vote",
            panel_protocol="single_adjudicator",
            reviewer_identity_digest=_sha("r1"),
        ),
        _joint_judgment(
            record_id="sa-v2",
            record_kind="vote",
            panel_protocol="single_adjudicator",
            reviewer_identity_digest=_sha("r2"),
        ),
    )
    v_sam = c5_scoring.attach_verdict(elig, single_adj_multi)
    assert not v_sam.scored and v_sam.pairs == 0 and v_sam.needs_review
    assert "single_adjudicator_multiple_votes" in v_sam.reason_codes

    # [B2] Cross-vote gold_digest & scorer_kind mismatch rejected
    gold_mismatch_votes = (
        _joint_judgment(
            record_id="gm-1",
            record_kind="vote",
            reviewer_identity_digest=_sha("g1"),
            expected_votes=2,
        ),
        {
            **_joint_judgment(
                record_id="gm-2",
                record_kind="vote",
                reviewer_identity_digest=_sha("g2"),
                expected_votes=2,
            ),
            "gold_digest": SHA_F,
            "scorer_kind": "hybrid",
        },
    )
    v_gm = c5_scoring.attach_verdict(elig, gold_mismatch_votes)
    assert not v_gm.scored and v_gm.needs_review
    assert "panel_vote_inconsistent" in v_gm.reason_codes

    # [B2] Combined votes + final with mismatched blinding/gold rejected
    vote_ok = _joint_judgment(
        record_id="vf-v1",
        record_kind="vote",
        panel_protocol="single_adjudicator",
        reviewer_identity_digest=_sha("vf1"),
        expected_votes=1,
    )
    final_mismatch = {
        **_joint_judgment(
            record_id="vf-f1",
            record_kind="final",
            reviewer_identity_digest=_sha("vf2"),
        ),
        "gold_digest": SHA_E,
    }
    v_vf = c5_scoring.attach_verdict(elig, (vote_ok, final_mismatch))
    assert not v_vf.scored and v_vf.needs_review
    assert "panel_adjudication_inconsistent" in v_vf.reason_codes

    # [B3] require_real_eligible=True blocks synthetic pair
    synth_elig = _make_eligibility_result(
        observation_mode="synthetic", observation_verified=False
    )
    v_req_real = c5_scoring.attach_verdict(
        {
            "schema_version": 1,
            "eligibility": synth_elig,
            "evaluation_form": "single_answer",
            "require_real_eligible": True,
        },
        (
            _single_judgment(
                record_id="rr-l",
                cell_id="cell-a",
                run_id="run-a",
                output_digest=SHA_A,
                score=0.7,
            ),
            _single_judgment(
                record_id="rr-r",
                cell_id="cell-b",
                run_id="run-b",
                output_digest=SHA_B,
                score=0.9,
            ),
        ),
    )
    assert v_req_real.scored is False
    assert v_req_real.pairs == 0
    assert v_req_real.score is None
    assert "pair_not_real_eligible" in v_req_real.reason_codes

    # [B3] Single-answer expected blinding enforced even when item blinding
    # is None
    sa_bl_pair = {
        "schema_version": 1,
        "eligibility": elig,
        "evaluation_form": "single_answer",
        "blinding": _blinding(
            blind_ids={"left": "blind-cell-a", "right": "blind-cell-b"},
            blinding_map_digest=SHA_2,
        ),
    }
    l_no_bl = _single_judgment(
        record_id="nbl-l",
        cell_id="cell-a",
        run_id="run-a",
        output_digest=SHA_A,
        blinding=None,
    )
    l_no_bl["blinding"] = None
    r_ok_bl = _single_judgment(
        record_id="nbl-r",
        cell_id="cell-b",
        run_id="run-b",
        output_digest=SHA_B,
    )
    v_nbl = c5_scoring.attach_verdict(sa_bl_pair, (l_no_bl, r_ok_bl))
    assert not v_nbl.scored and v_nbl.needs_review
    assert "missing_blinding_evidence" in v_nbl.reason_codes

    # [B3] Single-answer human missing reviewer + cross-arm scorer/blinding
    l_human = {
        **_single_judgment(
            record_id="hm-l",
            cell_id="cell-a",
            run_id="run-a",
            output_digest=SHA_A,
        ),
        "scorer_kind": "human",
        "reviewer_identity_digest": None,
    }
    r_diff_bl = _single_judgment(
        record_id="hm-r",
        cell_id="cell-b",
        run_id="run-b",
        output_digest=SHA_B,
        blinding=_blinding(
            blind_ids={"single": "blind-cell-b"}, blinding_map_digest=SHA_9
        ),
    )
    v_hm = c5_scoring.attach_verdict(elig, (l_human, r_diff_bl))
    assert not v_hm.scored and v_hm.needs_review
    assert "missing_reviewer_identity" in v_hm.reason_codes
    assert "cross_arm_rule_mismatch" in v_hm.reason_codes
    assert "cross_arm_blinding_mismatch" in v_hm.reason_codes

    # [B3] Joint pair expected left_position / right_position enforced
    j_pos_pair = {
        "schema_version": 1,
        "eligibility": elig,
        "evaluation_form": "joint_blind",
        "display_order": ["left", "right"],
        "left_position": "display_left",
        "right_position": "display_right",
    }
    j_wrong_pos = {
        **_joint_judgment(record_id="jp-wrong"),
        "left_position": "slot-custom-1",
        "right_position": "slot-custom-2",
    }
    v_jpos = c5_scoring.attach_verdict(j_pos_pair, (j_wrong_pos,))
    assert not v_jpos.scored and v_jpos.needs_review and v_jpos.reordered
    assert "display_position_changed" in v_jpos.reason_codes

    # [B4] Optional fields strictly type/format checked across all 3 parsers
    for bad_sa in (
        {"object_id": True},
        {"evaluation_unit": "not-a-unit"},
        {"non_visible_metadata": ["not-a-dict"]},
    ):
        j_bad = {
            **_single_judgment(
                record_id="b4-sa",
                cell_id="cell-a",
                run_id="run-a",
                output_digest=SHA_A,
            ),
            **bad_sa,
        }
        with pytest.raises(c5_scoring.ScoringError):
            c5_scoring.attach_verdict(elig, (j_bad,))

    for bad_jb in (
        {"object_id": 123},
        {"evaluation_unit": True},
        {"non_visible_metadata": "bad"},
    ):
        j_bad = {**_joint_judgment(record_id="b4-jb"), **bad_jb}
        with pytest.raises(c5_scoring.ScoringError):
            c5_scoring.attach_verdict(elig, (j_bad,))

    for bad_gr in (
        {"object_id": True},
        {"evaluation_protocol_version": 99},
        {"rubric_version": ""},
        {"rubric_digest": "not-sha"},
        {"gold_digest": True},
        {"reviewer_identity_digest": "bad-sha"},
        {"display_position": False},
        {"non_visible_metadata": [1, 2]},
    ):
        r_bad = {**_goal_record(record_id="b4-gr"), **bad_gr}
        with pytest.raises(c5_scoring.ScoringError):
            c5_scoring.judge_goal(_goal_cell(), r_bad)


def test_review_majors_m1_to_m6_and_minors() -> None:
    """Cover MAJOR findings M1-M6 and MINOR findings m1-m4."""
    elig = _make_eligibility_result()

    # [M1] Duplicate pair / duplicate goal in recompute_statistics rejected
    pv_1 = c5_scoring.attach_verdict(
        elig,
        (
            _single_judgment(
                record_id="m1-l1",
                cell_id="cell-a",
                run_id="run-a",
                output_digest=SHA_A,
                score=0.8,
            ),
            _single_judgment(
                record_id="m1-r1",
                cell_id="cell-b",
                run_id="run-b",
                output_digest=SHA_B,
                score=0.8,
            ),
        ),
    )
    with pytest.raises(c5_scoring.ScoringError) as e_dup_p:
        c5_scoring.recompute_statistics((pv_1, pv_1))
    assert e_dup_p.value.code == "duplicate_pair_verdict"

    gv_real = c5_scoring.judge_goal(
        _goal_cell(cell_id="cell-g1", run_id="run-g1"),
        _goal_record(
            record_id="gr-g1",
            cell_id="cell-g1",
            run_id="run-g1",
            achieved=True,
        ),
    )
    with pytest.raises(c5_scoring.ScoringError) as e_dup_g:
        c5_scoring.recompute_statistics((), (gv_real, gv_real))
    assert e_dup_g.value.code == "duplicate_goal_verdict"

    # [m3] Same 0.8/0.8 pair has delta=0.0 but valid_zero_pairs MUST be 0!
    # Also _REASON_RE dead constant removed.
    assert not hasattr(c5_scoring, "_REASON_RE")
    st_eq = c5_scoring.recompute_statistics((pv_1,))
    assert st_eq.by_comparison["cmp-001"]["valid_zero_pairs"] == 0
    assert st_eq.by_comparison["cmp-001"]["real_valid_zero_pairs"] == 0

    # [M1] Synthetic goal never contaminates real_* arm rate/bounds
    gv_synth = c5_scoring.judge_goal(
        _goal_cell(
            cell_id="cell-gs",
            run_id="run-gs",
            observation_mode="synthetic",
            observation_verified=False,
        ),
        _goal_record(
            record_id="gr-gs",
            cell_id="cell-gs",
            run_id="run-gs",
            achieved=True,
        ),
    )
    st_only_synth = c5_scoring.recompute_statistics((), (gv_synth,))
    arm_synth = st_only_synth.by_arm["arm-base"]
    assert arm_synth["total_cells"] == 1 and arm_synth["completed"] == 1
    assert arm_synth["real_total_cells"] == 0
    assert arm_synth["real_completed"] == 0
    assert arm_synth["real_rate"] is None
    assert arm_synth["real_bounds"] is None

    st_mixed = c5_scoring.recompute_statistics((), (gv_real, gv_synth))
    arm_mix = st_mixed.by_arm["arm-base"]
    assert arm_mix["total_cells"] == 2 and arm_mix["completed"] == 2
    assert arm_mix["real_total_cells"] == 1 and arm_mix["real_completed"] == 1
    assert arm_mix["real_rate"] == 1.0
    assert arm_mix["real_bounds"] == (1.0, 1.0)

    # [M2] Self-referential and cyclic prior_record_id fail closed
    self_ref_l = _single_judgment(
        record_id="sr-l",
        cell_id="cell-a",
        run_id="run-a",
        output_digest=SHA_A,
        prior_record_id="sr-l",
    )
    ok_r = _single_judgment(
        record_id="sr-r",
        cell_id="cell-b",
        run_id="run-b",
        output_digest=SHA_B,
    )
    v_sr = c5_scoring.attach_verdict(elig, (self_ref_l, ok_r))
    assert not v_sr.scored and v_sr.needs_review
    assert "cyclic_prior_record_chain" in v_sr.reason_codes

    cyc_rev_a = _single_judgment(
        record_id="cyc-a",
        cell_id="cell-a",
        run_id="run-a",
        output_digest=SHA_A,
        status="revoked",
        revoked=True,
        prior_record_id="cyc-b",
    )
    cyc_rev_b = _single_judgment(
        record_id="cyc-b",
        cell_id="cell-a",
        run_id="run-a",
        output_digest=SHA_A,
        status="revoked",
        revoked=True,
        prior_record_id="cyc-a",
    )
    cyc_active = _single_judgment(
        record_id="cyc-act",
        cell_id="cell-a",
        run_id="run-a",
        output_digest=SHA_A,
        prior_record_id="cyc-a",
    )
    v_cyc = c5_scoring.attach_verdict(
        elig, (cyc_rev_a, cyc_rev_b, cyc_active, ok_r)
    )
    assert not v_cyc.scored and v_cyc.needs_review
    assert "cyclic_prior_record_chain" in v_cyc.reason_codes

    # [M3] Non-terminal cells, isolated=True cells, & human reviewer in goal
    for state in ("in_progress", "paused", "awaiting_reconciliation"):
        g_nt = c5_scoring.judge_goal(
            _goal_cell(progress_state=state),
            _goal_record(record_id=f"gr-nt-{state}", achieved=True),
        )
        assert g_nt.needs_review and g_nt.outcome == "unknown"
        assert not g_nt.completed
        assert "goal_record_for_non_terminal_cell" in g_nt.reason_codes

    g_iso_false = c5_scoring.judge_goal(
        {**_goal_cell(), "isolated": True},
        _goal_record(record_id="gr-iso-f", achieved=False),
    )
    assert g_iso_false.outcome == "unknown" and g_iso_false.unknown
    assert not g_iso_false.not_completed and not g_iso_false.completed
    assert "cell_isolated" in g_iso_false.reason_codes

    g_iso_fail_none = c5_scoring.judge_goal(
        {
            **_goal_cell(
                run_status="failed",
                output_digest=None,
                output_version=None,
                visible_materials=None,
            ),
            "isolated": True,
        },
        None,
    )
    assert g_iso_fail_none.outcome == "unknown" and g_iso_fail_none.unknown
    assert "cell_isolated" in g_iso_fail_none.reason_codes

    g_hum_no_rev = c5_scoring.judge_goal(
        _goal_cell(),
        {
            **_goal_record(record_id="gr-hum"),
            "scorer_kind": "human",
            "reviewer_identity_digest": None,
        },
    )
    assert g_hum_no_rev.needs_review and not g_hum_no_rev.completed
    assert "missing_reviewer_identity" in g_hum_no_rev.reason_codes

    # [M4] Provenance custodian, source_kind eq, blinding & omitted score
    base = _reuse_obj_single(60)
    c_att_nocust = copy.deepcopy(base)
    c_att_nocust["provenance"] = _provenance(
        verification_method="authorized_attestation", custodian_id=None
    )
    d_nc = c5_scoring.reuse_decision(base, c_att_nocust)
    assert d_nc.needs_review
    assert "missing_provenance_custodian" in d_nc.reason_codes

    c_att_bot = copy.deepcopy(base)
    c_att_bot["provenance"] = _provenance(
        verification_method="authorized_attestation", custodian_id="bot"
    )
    d_bot_cust = c5_scoring.reuse_decision(base, c_att_bot)
    assert d_bot_cust.needs_review
    assert "self_signed_provenance_rejected" in d_bot_cust.reason_codes

    c_src_none = copy.deepcopy(base)
    c_src_none["provenance"]["source_kind"] = None
    d_src = c5_scoring.reuse_decision(base, c_src_none)
    assert d_src.needs_review
    assert "provenance_source_mismatch" in d_src.reason_codes

    c_no_bids = copy.deepcopy(base)
    c_no_bids["blinding"].pop("blind_ids")
    d_nb = c5_scoring.reuse_decision(base, c_no_bids)
    assert d_nb.needs_review and "missing_blind_ids" in d_nb.reason_codes

    j_extra_slot = _reuse_obj_joint()
    j_extra_slot["blinding"]["blind_ids"]["extra"] = "blind-X"
    d_jex = c5_scoring.reuse_decision(_reuse_obj_joint(), j_extra_slot)
    assert d_jex.needs_review
    assert "invalid_pair_blind_ids" in d_jex.reason_codes

    prev_no_score = copy.deepcopy(base)
    prev_no_score.pop("score")
    d_nosc = c5_scoring.reuse_decision(prev_no_score, base)
    assert d_nosc.needs_review and "prior_score_missing" in d_nosc.reason_codes

    # [m4] current.revoked / current.disputed report exact "current.*" paths
    c_rev = copy.deepcopy(base)
    c_rev["revoked"] = True
    d_crev = c5_scoring.reuse_decision(base, c_rev)
    assert any(r["path"] == "current.revoked" for r in d_crev.reasons)
    c_disp = copy.deepcopy(base)
    c_disp["disputed"] = True
    d_cdisp = c5_scoring.reuse_decision(base, c_disp)
    assert any(r["path"] == "current.disputed" for r in d_cdisp.reasons)

    # [M5] Bot blind boundary: key safety + 20 new private keys + disjointness
    assert c5_scoring.FORBIDDEN_BOT_EXPORT_KEYS.isdisjoint(
        c5_plan._SAFE_PROJECTION_SCHEMA_KEYS
    )
    with pytest.raises(c5_scoring.ScoringError) as e_key_sur:
        c5_scoring.assert_bot_blind_boundary({"\ud800": "v"})
    assert e_key_sur.value.code == "invalid_format"
    with pytest.raises(c5_scoring.ScoringError) as e_key_path:
        c5_scoring.assert_bot_blind_boundary({SECRET_PATH: "v"})
    assert e_key_path.value.code == "invalid_format"
    for priv_key in (
        "visible_materials",
        "display_order",
        "prior_record_id",
        "previous_record_ids",
        "previous_judgment_ids",
        "evaluation_protocol_version",
        "panel_protocol",
        "arm_identity_exposed",
        "within_budget_completed",
        "real_completed",
        "real_scored",
        "real_pairs",
        "left_wins",
        "right_wins",
        "mean_delta",
        "mean_left_score",
        "mean_right_score",
        "completion_rule_version",
        "verification_evidence_digest",
        "scorer_kind",
    ):
        with pytest.raises(c5_scoring.ScoringError) as e_pk:
            c5_scoring.assert_bot_blind_boundary({priv_key: "x"})
        assert e_pk.value.code == "forbidden_bot_export_field"

    # [M6] Forged snapshots with recomputed digest violating core invariants
    dec_forged = c5_scoring.reuse_decision(base, base).to_dict()
    dec_forged["bot_exportable"] = True
    dec_forged["decision_digest"] = audit_common.canonical_json_digest(
        {k: v for k, v in dec_forged.items() if k != "decision_digest"}
    )
    with pytest.raises(c5_scoring.ScoringError) as e_be:
        c5_scoring.verify_reuse_decision_integrity(dec_forged)
    assert e_be.value.code == "forbidden_bot_export_field"

    dec_forged_ov = c5_scoring.reuse_decision(base, base).to_dict()
    dec_forged_ov["overwrites_previous_record"] = True
    dec_forged_ov["decision_digest"] = audit_common.canonical_json_digest(
        {k: v for k, v in dec_forged_ov.items() if k != "decision_digest"}
    )
    with pytest.raises(c5_scoring.ScoringError) as e_ov:
        c5_scoring.verify_reuse_decision_integrity(dec_forged_ov)
    assert e_ov.value.code == "invalid_snapshot_invariant"

    dec_forged_sv = c5_scoring.reuse_decision(base, base).to_dict()
    dec_forged_sv["schema_version"] = True
    dec_forged_sv["decision_digest"] = audit_common.canonical_json_digest(
        {k: v for k, v in dec_forged_sv.items() if k != "decision_digest"}
    )
    with pytest.raises(c5_scoring.ScoringError) as e_sv:
        c5_scoring.verify_reuse_decision_integrity(dec_forged_sv)
    assert e_sv.value.code == "invalid_format"

    pv_forged = pv_1.to_dict()
    pv_forged["real_eligible"] = False
    pv_forged["real_scored"] = True
    pv_forged["verdict_digest"] = audit_common.canonical_json_digest(
        {k: v for k, v in pv_forged.items() if k != "verdict_digest"}
    )
    with pytest.raises(c5_scoring.ScoringError) as e_pvi:
        c5_scoring.verify_pair_verdict_integrity(pv_forged)
    assert e_pvi.value.code == "invalid_snapshot_invariant"

    # [M6] Defense-in-depth on EligibilityResult real_eligible invariant
    bad_elig = elig.to_dict()
    bad_elig["left_observation_mode"] = "synthetic"
    bad_elig["real_eligible"] = True
    bad_elig["real_admitted_count"] = 1
    bad_elig["eligibility_digest"] = audit_common.canonical_json_digest(
        {k: v for k, v in bad_elig.items() if k != "eligibility_digest"}
    )
    with pytest.raises(c5_scoring.ScoringError) as e_elig_inv:
        c5_scoring.attach_verdict(bad_elig, ())
    assert e_elig_inv.value.code == "invalid_eligibility_invariant"

    # [m1] Strict comparison_id filtering prevents cross-comparison bleed
    other_cmp_j = _joint_judgment(
        record_id="jb-cmp-other", comparison_id="cmp-other"
    )
    v_m1 = c5_scoring.attach_verdict(elig, (other_cmp_j,))
    assert not v_m1.scored and "missing_joint_judgment" in v_m1.reason_codes

    # [m2] ScoresDocument preserves created_ts in digest & round-trip
    ts_doc = {
        "schema_version": 1,
        "scoring_protocol_version": c5_scoring.SCORING_PROTOCOL_VERSION,
        "experiment_id": EXP_ID,
        "created_ts": "2026-12-20T12:00:00.000Z",
        "goal": [],
        "single_answer": [],
        "joint_blind": [],
    }
    sd_ts = c5_scoring.validate_scores_document(ts_doc)
    assert sd_ts.created_ts == "2026-12-20T12:00:00.000Z"
    rt_sd = c5_scoring.load_scores_document(
        audit_common.canonical_json_bytes(sd_ts.to_dict())
    )
    assert rt_sd.created_ts == "2026-12-20T12:00:00.000Z"
    assert rt_sd.scores_digest == sd_ts.scores_digest
    tamp_ts = sd_ts.to_dict()
    tamp_ts["created_ts"] = "2026-12-20T12:00:01.000Z"
    with pytest.raises(c5_scoring.ScoringError) as e_ts:
        c5_scoring.verify_scores_document_integrity(tamp_ts)
    assert e_ts.value.code == "scores_digest_mismatch"


# ---------------------------------------------------------------------------
# Helper: minimal valid frozen plan for F5 + Bot projection boundary tests
# ---------------------------------------------------------------------------


def _make_f5_plan() -> dict[str, Any]:
    budget = {
        "turn_tool_cap": 4,
        "scenario_tool_cap": 8,
        "max_turns": 1,
        "unit": "actual_outbound_attempt",
    }

    def _arm(arm_id: str, model: str) -> dict[str, Any]:
        return {
            "arm_id": arm_id,
            "arm_label_private": f"priv-{arm_id}",
            "requested_config": f"cfg-{arm_id}",
            "workflow_profile": "chat-default",
            "model_profile": model,
            "intervention_scope": "full_workflow",
            "stage_key": None,
            "evidence_mode": "none",
            "execution_mode": "controlled_experiment",
            "entry_mode": "direct_agent",
            "randomness_protocol": "seed_controlled",
        }

    return {
        "schema_version": 1,
        "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
        "experiment_id": EXP_ID,
        "plan_version": "plan-f5-v1",
        "batches": ["batch-1", "batch-2"],
        "arms": [
            _arm("arm-base", "model-base"),
            _arm("arm-sft", "model-sft"),
            _arm("arm-rl", "model-rl"),
        ],
        "scenarios": [
            {
                "scenario_id": "scn-01",
                "question_id": "q-01",
                "input_source_stratum": "none",
                "initial_goal_id": "goal-01",
                "initial_goal_digest": SHA_9,
                "material_refs": [],
                "script_digest": SHA_C,
                "script_rules": {"max_turns": 1},
                "budget_policy": budget,
                "gold": {"answer_digest": SHA_4},
                "reviewers": ["rev-private-1"],
            },
            {
                "scenario_id": "scn-02",
                "question_id": "q-02",
                "input_source_stratum": "none",
                "initial_goal_id": "goal-02",
                "initial_goal_digest": SHA_9,
                "material_refs": [],
                "script_digest": SHA_C,
                "script_rules": {"max_turns": 1},
                "budget_policy": budget,
                "gold": {"answer_digest": SHA_4},
                "reviewers": ["rev-private-1"],
            },
        ],
        "cells": [
            {
                "cell_id": "cell-010",
                "scenario_id": "scn-01",
                "replicate_id": "rep-1",
                "arm_id": "arm-base",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 42,
                "batch_id": "batch-1",
                "executor_repo": "bot",
            },
            {
                "cell_id": "cell-011",
                "scenario_id": "scn-01",
                "replicate_id": "rep-1",
                "arm_id": "arm-sft",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 42,
                "batch_id": "batch-2",
                "executor_repo": "bot",
            },
            {
                "cell_id": "cell-012",
                "scenario_id": "scn-01",
                "replicate_id": "rep-1",
                "arm_id": "arm-rl",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 42,
                "batch_id": "batch-2",
                "executor_repo": "bot",
            },
            {
                "cell_id": "cell-013",
                "scenario_id": "scn-02",
                "replicate_id": "rep-1",
                "arm_id": "arm-base",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 42,
                "batch_id": "batch-1",
                "executor_repo": "bot",
            },
            {
                "cell_id": "cell-014",
                "scenario_id": "scn-02",
                "replicate_id": "rep-1",
                "arm_id": "arm-sft",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 42,
                "batch_id": "batch-2",
                "executor_repo": "bot",
            },
        ],
        "comparisons": [
            {
                "comparison_id": "cmp-f5-1",
                "arm_a_id": "arm-base",
                "arm_b_id": "arm-sft",
                "comparison_unit": "single_turn",
                "target_factor": "model",
                "allowed_changed_fields": ["bound_model"],
                "expected_direction": "upgrade",
                "applicable_stages": ["generate"],
                "non_target_constraints": ["evidence_mode"],
                "planned_cell_pairs": [
                    {"left_cell_id": "cell-010", "right_cell_id": "cell-011"}
                ],
            },
            {
                "comparison_id": "cmp-f5-2",
                "arm_a_id": "arm-base",
                "arm_b_id": "arm-rl",
                "comparison_unit": "single_turn",
                "target_factor": "model",
                "allowed_changed_fields": ["bound_model"],
                "expected_direction": "upgrade",
                "applicable_stages": ["generate"],
                "non_target_constraints": ["evidence_mode"],
                "planned_cell_pairs": [
                    {"left_cell_id": "cell-010", "right_cell_id": "cell-012"}
                ],
            },
            {
                "comparison_id": "cmp-f5-3",
                "arm_a_id": "arm-base",
                "arm_b_id": "arm-sft",
                "comparison_unit": "single_turn",
                "target_factor": "model",
                "allowed_changed_fields": ["bound_model"],
                "expected_direction": "upgrade",
                "applicable_stages": ["generate"],
                "non_target_constraints": ["evidence_mode"],
                "planned_cell_pairs": [
                    {"left_cell_id": "cell-013", "right_cell_id": "cell-014"}
                ],
            },
        ],
        "retry_and_output_rules": {
            "max_business_attempts": 1,
            "canonical_output_role": "primary",
            "allow_unplanned_rerun": False,
        },
        "evaluation_protocol": {
            "protocol_version": "eval-proto-v1",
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
