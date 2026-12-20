"""Independent tests for C5 Task 25: single-factor attribution & multi-turn."""

from __future__ import annotations

from collections.abc import Mapping
import copy
import json
import math
from pathlib import Path
import socket
from typing import Any

import pytest

from scripts import audit_common
from scripts import c5_audit
from scripts import c5_digests
from scripts import c5_eligibility
from scripts import c5_reader


ROOT = Path(__file__).resolve().parents[1]
VENDOR_FIXTURES = (
    ROOT
    / "tests"
    / "fixtures"
    / "contracts"
    / "bot"
    / "bot-run-config"
    / "v1"
    / "fixtures"
    / "valid"
)

EXP_ID = "exp-c5-elig-01"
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

SECRET_GOLD = "SECRET_GOLD_SENTINEL_73819"
SECRET_JUDGE = "SECRET_JUDGE_SENTINEL_49201"
SECRET_LABEL = "SECRET_ARM_LABEL_SENTINEL_61042"
SECRET_PATH = "/" + "home" + "/alice/private_scores.json"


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
    *, turn_cap: int = 4, scenario_cap: int = 8, max_turns: int = 3
) -> dict[str, Any]:
    return {
        "turn_tool_cap": turn_cap,
        "scenario_tool_cap": scenario_cap,
        "max_turns": max_turns,
        "unit": "actual_outbound_attempt",
    }


def _model_registry() -> dict[str, dict[str, Any]]:
    return {
        "model-base": {
            "model_family": "phyto-qwen",
            "base_model": "qwen2.5-72b",
            "training_stage": "base",
            "allowed_deployments": ["dep-base-r1", "dep-base-r2"],
            "deployment_generations": {"dep-base-r1": 1, "dep-base-r2": 2},
        },
        "model-sft": {
            "model_family": "phyto-qwen",
            "base_model": "qwen2.5-72b",
            "training_stage": "sft",
            "allowed_deployments": ["dep-sft-r1"],
            "deployment_generations": {"dep-sft-r1": 1},
        },
        "model-rl": {
            "model_family": "phyto-qwen",
            "base_model": "qwen2.5-72b",
            "training_stage": "rl",
            "allowed_deployments": ["dep-rl-r1"],
            "deployment_generations": {"dep-rl-r1": 1},
        },
        "model-other-fam": {
            "model_family": "phyto-llama",
            "base_model": "llama3-70b",
            "training_stage": "sft",
            "allowed_deployments": ["dep-llama-r1"],
            "deployment_generations": {"dep-llama-r1": 1},
        },
    }


def _rerank_state(
    *,
    applicable: bool = False,
    policy: str | None = None,
    raw_status: str | None = None,
    effective: str | None = None,
    degraded_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "applicable": applicable,
        "policy": policy,
        "raw_status": raw_status,
        "effective": effective,
        "degraded_reason": degraded_reason,
    }


def _gen_params(*, temperature: float = 0.0) -> dict[str, Any]:
    return {
        "temperature": temperature,
        "top_p": 1.0,
        "frequency_penalty": None,
        "presence_penalty": None,
        "n": 1,
        "max_tokens": 512,
        "reasoning_effort": None,
        "response_format_type": "text",
        "missing_evidence_reasons": [],
    }


def _make_role(
    role_key: str = "generator",
    *,
    call_category: str = "model",
    bound_model: str | None = "model-base",
    deployment_verified_version: str | None = "dep-base-r1",
    deployment_evidence_digest: str | None = SHA_1,
    deployment_verified: bool | None = True,
    requested_model: str | None = None,
    reported_model: str | None = None,
    model_fallback_reason: str | None = None,
    seed_sent: int | None = 101,
    seed_verification: str = "verified",
    retrieval_mode: str = "none",
    retrieval_scope_digest: str | None = None,
    internal_rerank: dict[str, Any] | None = None,
    external_rerank: dict[str, Any] | None = None,
    service_version: str | None = None,
    data_snapshot_version: str | None = None,
    generation_params: dict[str, Any] | None = None,
    policy_deviation_codes: list[str] | None = None,
    execution_source: str = "attempt",
    missing_evidence_reasons: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "role_key": role_key,
        "call_category": call_category,
        "requested_model": (
            bound_model if requested_model is None else requested_model
        ),
        "bound_model": bound_model,
        "reported_model": (
            bound_model if reported_model is None else reported_model
        ),
        "deployment_verified_version": deployment_verified_version,
        "deployment_evidence_digest": deployment_evidence_digest,
        "deployment_verified": deployment_verified,
        "model_fallback_reason": model_fallback_reason,
        "seed_sent": seed_sent,
        "seed_verification": seed_verification,
        "retrieval_mode": retrieval_mode,
        "retrieval_scope_digest": retrieval_scope_digest,
        "internal_rerank": (
            _rerank_state() if internal_rerank is None else internal_rerank
        ),
        "external_rerank": (
            _rerank_state() if external_rerank is None else external_rerank
        ),
        "service_version": service_version,
        "data_snapshot_version": data_snapshot_version,
        "generation_params": (
            _gen_params()
            if generation_params is None and call_category == "model"
            else generation_params
        ),
        "policy_deviation_codes": list(policy_deviation_codes or ()),
        "execution_source": execution_source,
        "missing_evidence_reasons": list(missing_evidence_reasons or ()),
    }


def _make_unit(
    work_unit_id: str,
    unit_index: int,
    *,
    unit_status: str = "succeeded",
    selected_output_status: str = "unit_output",
    bound_model: str | None = "model-base",
    deployment_verified_version: str | None = "dep-base-r1",
    substitution_source_unit_id: str | None = None,
    substitution_reason: str | None = None,
    checkpoint_ref: str | None = None,
    recovered_from_same_run: bool = False,
) -> dict[str, Any]:
    return {
        "work_unit_id": work_unit_id,
        "unit_index": unit_index,
        "unit_status": unit_status,
        "selected_output_status": selected_output_status,
        "substitution_source_unit_id": substitution_source_unit_id,
        "substitution_reason": substitution_reason,
        "bound_model": bound_model,
        "deployment_verified_version": deployment_verified_version,
        "checkpoint_ref": checkpoint_ref,
        "recovered_from_same_run": recovered_from_same_run,
        "missing_evidence_reasons": [],
    }


def _make_stage(
    stage_key: str = "generate",
    *,
    stage_order: int = 0,
    stage_status: str = "succeeded",
    upstream_input_source: str | None = "initial_turn",
    upstream_section_digest: str | None = SHA_2,
    stage_input_digest: str | None = SHA_3,
    stage_output_digest: str | None = SHA_4,
    consumed_upstream_stage_key: str | None = None,
    consumed_upstream_output_digest: str | None = None,
    evidence_digest: str | None = None,
    evidence_access_digest: str | None = None,
    prompt_digest: str | None = SHA_5,
    tool_permissions: list[str] | None = None,
    network_access: str | None = "none",
    network_allowlist_digest: str | None = None,
    retry_policy: dict[str, Any] | None = None,
    cache_policy: str | None = "isolated-v1",
    dedup_policy: str | None = "isolated-v1",
    cache_identity: str | None = "cache-left",
    dedup_identity: str | None = "dedup-left",
    retrieval_policy: str | None = None,
    internal_rerank_policy: str | None = None,
    external_rerank_policy: str | None = None,
    non_target_service_config_digest: str | None = None,
    expected_unit_ids: list[str] | None = None,
    aggregation_status: str = "complete",
    work_units: list[dict[str, Any]] | None = None,
    roles: list[dict[str, Any]] | None = None,
    missing_evidence_reasons: list[str] | None = None,
) -> dict[str, Any]:
    units = (
        [_make_unit("u-0", 0)]
        if work_units is None
        else list(work_units)
    )
    exp_ids = (
        [u["work_unit_id"] for u in units]
        if expected_unit_ids is None
        else list(expected_unit_ids)
    )
    return {
        "stage_key": stage_key,
        "stage_order": stage_order,
        "stage_status": stage_status,
        "upstream_input_source": upstream_input_source,
        "upstream_section_digest": upstream_section_digest,
        "stage_input_digest": stage_input_digest,
        "stage_output_digest": stage_output_digest,
        "consumed_upstream_stage_key": consumed_upstream_stage_key,
        "consumed_upstream_output_digest": consumed_upstream_output_digest,
        "evidence_digest": evidence_digest,
        "evidence_access_digest": evidence_access_digest,
        "prompt_digest": prompt_digest,
        "tool_permissions": (
            ["chat_generate"]
            if tool_permissions is None
            else list(tool_permissions)
        ),
        "network_access": network_access,
        "network_allowlist_digest": network_allowlist_digest,
        "retry_policy": (
            {"max_attempts": 2, "backoff": "fixed-100ms"}
            if retry_policy is None
            else retry_policy
        ),
        "cache_policy": cache_policy,
        "dedup_policy": dedup_policy,
        "cache_identity": cache_identity,
        "dedup_identity": dedup_identity,
        "retrieval_policy": retrieval_policy,
        "internal_rerank_policy": internal_rerank_policy,
        "external_rerank_policy": external_rerank_policy,
        "non_target_service_config_digest": non_target_service_config_digest,
        "expected_unit_ids": exp_ids,
        "aggregation_status": aggregation_status,
        "work_units": units,
        "roles": [_make_role()] if roles is None else list(roles),
        "missing_evidence_reasons": list(missing_evidence_reasons or ()),
    }


def _make_turn(
    turn_seq: int = 1,
    *,
    turn_id: str | None = None,
    goal_id: str = "goal-01",
    history_digest: str = SHA_6,
    input_digest: str = SHA_7,
    latest_input_digest: str | None = None,
    supplement_count: int = 0,
    approval_supplements: list[dict[str, Any]] | None = None,
    prior_turn_id: str | None = None,
    script_node_id: str | None = None,
) -> dict[str, Any]:
    return {
        "turn_id": turn_id or f"turn-{turn_seq}",
        "turn_seq": turn_seq,
        "prior_turn_id": prior_turn_id,
        "goal_id": goal_id,
        "script_node_id": script_node_id,
        "history_digest": history_digest,
        "input_digest": input_digest,
        "supplement_count": supplement_count,
        "latest_input_digest": (
            input_digest
            if latest_input_digest is None
            else latest_input_digest
        ),
        "approval_supplements": list(approval_supplements or ()),
    }


def _make_fact(
    *,
    cell_id: str,
    arm_id: str,
    run_id: str,
    bound_model: str = "model-base",
    deployment_verified_version: str | None = "dep-base-r1",
    deployment_evidence_digest: str | None = SHA_1,
    deployment_verified: bool | None = True,
    scenario_id: str = "sc-01",
    question_id: str = "q-001",
    replicate_id: str = "rep-1",
    executor_repo: str = "bot",
    input_source_stratum: str = "baseline",
    execution_mode: str = "controlled_experiment",
    entry_mode: str = "direct_agent",
    evidence_mode: str = "fixed_evidence",
    randomness_protocol: str = "seed_controlled",
    observation_mode: str = "synthetic",
    observation_verified: bool = False,
    workflow_profile: str = "wf-chat-v1",
    workflow_version: str = "wf-1.0",
    progress_state: str = "terminal",
    run_status: str = "succeeded",
    budget_status: str = "verified",
    budget_violation: bool = False,
    seed_requested: int | None = 101,
    evidence_snapshot: str | None = SHA_8,
    ordered_evidence_digests: list[str] | None = None,
    truncation_boundary_digest: str | None = SHA_9,
    evidence_access_digest: str | None = None,
    corpus_window_version: str | None = None,
    corpus_comparability_verified: bool | None = None,
    script_digest: str | None = None,
    info_supply_rules_digest: str | None = None,
    script_uncovered: bool = False,
    ad_hoc_reply: bool = False,
    initial_goal_id: str | None = "goal-01",
    initial_goal_digest: str | None = SHA_A,
    material_refs: list[str] | None = None,
    turns: list[dict[str, Any]] | None = None,
    stages: list[dict[str, Any]] | None = None,
    isolation: dict[str, Any] | None = None,
    routing: dict[str, Any] | None = None,
    data_chain: dict[str, Any] | None = None,
    missing_evidence_reasons: list[str] | None = None,
    non_attributable_reasons: list[str] | None = None,
    isolated: bool = False,
) -> dict[str, Any]:
    cache_id = f"cache-{cell_id}"
    dedup_id = f"dedup-{cell_id}"
    default_stage = _make_stage(
        cache_identity=cache_id,
        dedup_identity=dedup_id,
        evidence_digest=(
            SHA_8 if evidence_mode == "fixed_evidence" else None
        ),
        evidence_access_digest=evidence_access_digest,
        work_units=[
            _make_unit(
                "u-0",
                0,
                bound_model=bound_model,
                deployment_verified_version=deployment_verified_version,
            )
        ],
        roles=[
            _make_role(
                bound_model=bound_model,
                deployment_verified_version=deployment_verified_version,
                deployment_evidence_digest=deployment_evidence_digest,
                deployment_verified=deployment_verified,
                seed_sent=seed_requested,
                seed_verification=(
                    "verified"
                    if randomness_protocol == "seed_controlled"
                    else "not_applicable"
                ),
            )
        ],
    )
    default_iso = {
        "isolation_verified": True,
        "cache_policy": "isolated-v1",
        "dedup_policy": "isolated-v1",
        "cache_identity": cache_id,
        "dedup_identity": dedup_id,
        "cache_source_scopes": [],
        "dedup_source_scopes": [],
        "shared_inflight_coalescing": False,
        "registry_bleed": False,
    }
    return {
        "schema_version": 1,
        "experiment_id": EXP_ID,
        "batch_id": "batch-01",
        "batch_revision": 1,
        "cell_id": cell_id,
        "scenario_id": scenario_id,
        "question_id": question_id,
        "replicate_id": replicate_id,
        "arm_id": arm_id,
        "executor_repo": executor_repo,
        "input_source_stratum": input_source_stratum,
        "execution_mode": execution_mode,
        "entry_mode": entry_mode,
        "evidence_mode": evidence_mode,
        "randomness_protocol": randomness_protocol,
        "observation_mode": observation_mode,
        "observation_verified": observation_verified,
        "workflow_profile": workflow_profile,
        "workflow_version": workflow_version,
        "run_id": run_id,
        "output_version": f"out-{run_id}",
        "output_digest": SHA_B,
        "run_receipt_digest": SHA_C,
        "budget_policy": _budget_policy(),
        "progress_state": progress_state,
        "run_status": run_status,
        "budget_status": budget_status,
        "budget_violation": budget_violation,
        "isolated": isolated,
        "seed_requested": seed_requested,
        "initial_goal_id": initial_goal_id,
        "initial_goal_digest": initial_goal_digest,
        "material_refs": (
            ["mat-01"] if material_refs is None else material_refs
        ),
        "evidence_snapshot": (
            evidence_snapshot if evidence_mode == "fixed_evidence" else None
        ),
        "ordered_evidence_digests": (
            [SHA_1, SHA_2]
            if ordered_evidence_digests is None
            and evidence_mode == "fixed_evidence"
            else ordered_evidence_digests
        ),
        "truncation_boundary_digest": (
            truncation_boundary_digest
            if evidence_mode == "fixed_evidence"
            else None
        ),
        "evidence_access_digest": evidence_access_digest,
        "corpus_window_version": corpus_window_version,
        "corpus_comparability_verified": corpus_comparability_verified,
        "script_digest": script_digest,
        "info_supply_rules_digest": info_supply_rules_digest,
        "script_uncovered": script_uncovered,
        "ad_hoc_reply": ad_hoc_reply,
        "turns": [_make_turn(1)] if turns is None else list(turns),
        "stages": [default_stage] if stages is None else list(stages),
        "isolation": default_iso if isolation is None else isolation,
        "routing": routing,
        "data_chain": data_chain,
        "missing_evidence_reasons": list(missing_evidence_reasons or ()),
        "non_attributable_reasons": list(non_attributable_reasons or ()),
    }


def _make_spec(
    *,
    comparison_id: str = "cmp-model-01",
    comparison_unit: str = "single_turn",
    target_factor: str = "model",
    comparison_family: str | None = None,
    allowed_changed_fields: list[str] | None = None,
    expected_direction: str = "two_sided",
    applicable_stages: list[str] | None = None,
    non_target_constraints: list[str] | None = None,
    target_stage_key: str | None = None,
    target_role_keys: list[str] | None = None,
    intervention_scope: str | None = None,
    execution_mode: str = "controlled_experiment",
    evidence_mode: str | None = None,
    entry_mode: str | None = None,
    model_registry: dict[str, dict[str, Any]] | None = None,
    optional_stages: list[str] | None = None,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "schema_version": 1,
        "comparison_id": comparison_id,
        "experiment_id": EXP_ID,
        "arm_a_id": "arm-a",
        "arm_b_id": "arm-b",
        "comparison_unit": comparison_unit,
        "target_factor": target_factor,
        "allowed_changed_fields": (
            ["bound_model", "deployment_verified_version"]
            if allowed_changed_fields is None
            else list(allowed_changed_fields)
        ),
        "expected_direction": expected_direction,
        "applicable_stages": list(applicable_stages or ()),
        "non_target_constraints": (
            ["same_prompt"]
            if non_target_constraints is None
            else list(non_target_constraints)
        ),
        "execution_mode": execution_mode,
        "model_registry": (
            _model_registry() if model_registry is None else model_registry
        ),
    }
    if comparison_family is not None:
        spec["comparison_family"] = comparison_family
    if target_stage_key is not None:
        spec["target_stage_key"] = target_stage_key
    if target_role_keys is not None:
        spec["target_role_keys"] = list(target_role_keys)
    if intervention_scope is not None:
        spec["intervention_scope"] = intervention_scope
    if evidence_mode is not None:
        spec["evidence_mode"] = evidence_mode
    if entry_mode is not None:
        spec["entry_mode"] = entry_mode
    if optional_stages is not None:
        spec["optional_stages"] = list(optional_stages)
    return spec


# ---------------------------------------------------------------------------
# 1. Plan L986-993 mandatory test_logical_intervention
# ---------------------------------------------------------------------------


def test_logical_intervention() -> None:
    """Verify Plan L986-993 core attribution & multi-turn invariants."""
    spec_model = _make_spec(
        comparison_id="cmp-only-model",
        comparison_unit="single_turn",
        target_factor="model",
    )
    left_base = _make_fact(
        cell_id="cell-a",
        arm_id="arm-a",
        run_id="run-a",
        bound_model="model-base",
        deployment_verified_version="dep-base-r1",
        deployment_evidence_digest=SHA_1,
    )
    right_sft = _make_fact(
        cell_id="cell-b",
        arm_id="arm-b",
        run_id="run-b",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
        deployment_evidence_digest=SHA_2,
    )
    only_model = c5_eligibility.compare_facts(
        spec_model, left_base, right_sft
    )

    # Extra prompt template change alongside model swap -> confounded
    right_tpl = copy.deepcopy(right_sft)
    right_tpl["stages"][0]["prompt_digest"] = SHA_F
    template = c5_eligibility.compare_facts(spec_model, left_base, right_tpl)

    # Multi-chapter Review stage switching only 1 of 3 chapters -> partial
    spec_stage = _make_spec(
        comparison_id="cmp-review-stage",
        comparison_unit="local_stage",
        target_factor="model",
        intervention_scope="single_stage",
        target_stage_key="revise",
        applicable_stages=["revise"],
    )
    left_review = _make_fact(
        cell_id="cell-rev-a",
        arm_id="arm-a",
        run_id="run-rev-a",
        stages=[
            _make_stage(
                "revise",
                cache_identity="cache-rev-a",
                dedup_identity="dedup-rev-a",
                work_units=[
                    _make_unit(
                        "ch-1", 0, bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    ),
                    _make_unit(
                        "ch-2", 1, bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    ),
                    _make_unit(
                        "ch-3", 2, bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    ),
                ],
                roles=[
                    _make_role(
                        "reviser",
                        bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    )
                ],
            )
        ],
    )
    right_partial = _make_fact(
        cell_id="cell-rev-b",
        arm_id="arm-b",
        run_id="run-rev-b",
        stages=[
            _make_stage(
                "revise",
                cache_identity="cache-rev-b",
                dedup_identity="dedup-rev-b",
                work_units=[
                    _make_unit(
                        "ch-1", 0, bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    ),
                    _make_unit(
                        "ch-2", 1, bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    ),
                    _make_unit(
                        "ch-3", 2, bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    ),
                ],
                roles=[
                    _make_role(
                        "reviser",
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
            )
        ],
    )
    partial = c5_eligibility.compare_facts(
        spec_stage, left_review, right_partial
    )

    # Multi-turn dialogue with different turn counts (1 vs 2 turns)
    spec_dialogue = _make_spec(
        comparison_id="cmp-dialogue",
        comparison_unit="multi_turn",
        target_factor="model",
    )
    left_dlg = _make_fact(
        cell_id="cell-dlg-a",
        arm_id="arm-a",
        run_id="run-dlg-a",
        bound_model="model-base",
        deployment_verified_version="dep-base-r1",
        script_digest=SHA_D,
        info_supply_rules_digest=SHA_E,
        turns=[_make_turn(1, script_node_id="node-direct")],
    )
    right_dlg = _make_fact(
        cell_id="cell-dlg-b",
        arm_id="arm-b",
        run_id="run-dlg-b",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
        script_digest=SHA_D,
        info_supply_rules_digest=SHA_E,
        turns=[
            _make_turn(1, script_node_id="node-clarify"),
            _make_turn(
                2,
                prior_turn_id="turn-1",
                history_digest=SHA_F,
                input_digest=SHA_E,
                script_node_id="node-answer",
            ),
        ],
    )
    dialogue = c5_eligibility.compare_facts(
        spec_dialogue, left_dlg, right_dlg
    )

    # Exact Plan L990-992 assertions:
    assert only_model.factors == ('model',) and only_model.eligible
    assert not template.eligible and not partial.stage_eligible
    assert dialogue.goal_comparable and not dialogue.turn_comparable

    # Additional Plan L986-987 cases:
    # 1) Same model, different deployment generation -> drift
    right_diff_gen = _make_fact(
        cell_id="cell-gen-b",
        arm_id="arm-b",
        run_id="run-gen-b",
        bound_model="model-base",
        deployment_verified_version="dep-base-r2",
        deployment_evidence_digest=SHA_2,
    )
    same_model_gen = c5_eligibility.compare_facts(
        spec_model, left_base, right_diff_gen
    )
    assert not same_model_gen.eligible
    assert "same_model_deployment_drift" in same_model_gen.exclusion_codes
    assert "no_observed_change" in same_model_gen.non_single_factor_states
    assert "unregistered_deviation" in same_model_gen.non_single_factor_states

    # 2) Heterogeneous input source (reordered fixed evidence)
    right_reordered = copy.deepcopy(right_sft)
    right_reordered["ordered_evidence_digests"] = [SHA_2, SHA_1]
    hetero = c5_eligibility.compare_facts(
        spec_model, left_base, right_reordered
    )
    assert not hetero.eligible
    assert "fixed_evidence_order_mismatch" in hetero.exclusion_codes

    # 3) Cross-group cache hit
    right_cross_cache = copy.deepcopy(right_sft)
    right_cross_cache["isolation"]["cache_source_scopes"] = ["cross_arm"]
    cross_cache = c5_eligibility.compare_facts(
        spec_model, left_base, right_cross_cache
    )
    assert not cross_cache.eligible
    assert "cross_group_cache_hit" in cross_cache.exclusion_codes

    # Synthetic positive rule checks still never earn real_eligible
    assert only_model.real_eligible is False
    assert dialogue.eligible is True and dialogue.real_eligible is False


# ---------------------------------------------------------------------------
# 2. Model lineage, family/training stage, role swap (R10), & external NL2SQL
# ---------------------------------------------------------------------------


def test_model_lineage_training_stage_and_deployment_verification() -> None:
    spec_pt = _make_spec(
        comparison_id="cmp-post-train",
        expected_direction="base_to_post_trained",
        non_target_constraints=["same_base_model", "same_model_family"],
    )
    left_base = _make_fact(
        cell_id="c-base",
        arm_id="arm-a",
        run_id="r-base",
        bound_model="model-base",
        deployment_verified_version="dep-base-r1",
    )
    right_sft = _make_fact(
        cell_id="c-sft",
        arm_id="arm-b",
        run_id="r-sft",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
    )
    ok = c5_eligibility.compare_facts(spec_pt, left_base, right_sft)
    assert ok.eligible and ok.factors == ("model",)
    assert ok.observed_direction == "upgrade"

    # Cross-family cannot masquerade as post-training ablation
    right_other_fam = _make_fact(
        cell_id="c-llama",
        arm_id="arm-b",
        run_id="r-llama",
        bound_model="model-other-fam",
        deployment_verified_version="dep-llama-r1",
    )
    cross_fam = c5_eligibility.compare_facts(
        spec_pt, left_base, right_other_fam
    )
    assert not cross_fam.eligible
    assert "cross_family_not_post_training" in cross_fam.exclusion_codes

    # Reversed stage order fails expected_direction
    reversed_pt = c5_eligibility.compare_facts(
        spec_pt,
        _make_fact(
            cell_id="c-sft-l",
            arm_id="arm-a",
            run_id="r-sft-l",
            bound_model="model-sft",
            deployment_verified_version="dep-sft-r1",
        ),
        _make_fact(
            cell_id="c-base-r",
            arm_id="arm-b",
            run_id="r-base-r",
            bound_model="model-base",
            deployment_verified_version="dep-base-r1",
        ),
    )
    assert not reversed_pt.eligible
    assert "direction_mismatch" in reversed_pt.exclusion_codes

    # Unknown model absent from Manuscript registry
    right_unknown = _make_fact(
        cell_id="c-unk",
        arm_id="arm-b",
        run_id="r-unk",
        bound_model="model-unlisted",
        deployment_verified_version="dep-unlisted-r1",
    )
    unk = c5_eligibility.compare_facts(spec_pt, left_base, right_unknown)
    assert not unk.eligible
    assert "unknown_model_lineage" in unk.exclusion_codes
    assert "unknown_fact" in unk.non_single_factor_states

    # Unregistered deployment for a known model
    right_bad_dep = _make_fact(
        cell_id="c-baddep",
        arm_id="arm-b",
        run_id="r-baddep",
        bound_model="model-sft",
        deployment_verified_version="dep-rogue-r9",
    )
    bad_dep = c5_eligibility.compare_facts(spec_pt, left_base, right_bad_dep)
    assert not bad_dep.eligible
    assert "unregistered_deployment_mapping" in bad_dep.exclusion_codes

    # Unverified deployment (None or deployment_verified=False)
    right_unver = _make_fact(
        cell_id="c-unver",
        arm_id="arm-b",
        run_id="r-unver",
        bound_model="model-sft",
        deployment_verified_version=None,
        deployment_verified=False,
    )
    unver = c5_eligibility.compare_facts(spec_pt, left_base, right_unver)
    assert not unver.eligible
    assert "unverified_deployment" in unver.exclusion_codes
    assert "unknown_fact" in unver.non_single_factor_states


def test_role_swap_r10_and_external_nl2sql_isolation() -> None:
    # R10: swapping critic and reviser models inside same stage when only
    # critic is targeted must fail with non_target_role_changed.
    spec_role = _make_spec(
        comparison_id="cmp-r10-role",
        comparison_unit="local_stage",
        target_factor="model",
        intervention_scope="single_stage",
        target_stage_key="critique_revise",
        applicable_stages=["critique_revise"],
        target_role_keys=["critic"],
    )
    left_r10 = _make_fact(
        cell_id="c-r10-a",
        arm_id="arm-a",
        run_id="r-r10-a",
        stages=[
            _make_stage(
                "critique_revise",
                cache_identity="cache-r10-a",
                dedup_identity="dedup-r10-a",
                roles=[
                    _make_role(
                        "critic",
                        bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    ),
                    _make_role(
                        "reviser",
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    ),
                ],
            )
        ],
    )
    right_r10 = _make_fact(
        cell_id="c-r10-b",
        arm_id="arm-b",
        run_id="r-r10-b",
        stages=[
            _make_stage(
                "critique_revise",
                cache_identity="cache-r10-b",
                dedup_identity="dedup-r10-b",
                roles=[
                    _make_role(
                        "critic",
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    ),
                    _make_role(
                        "reviser",
                        bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    ),
                ],
            )
        ],
    )
    r10 = c5_eligibility.compare_facts(spec_role, left_r10, right_r10)
    assert not r10.eligible
    assert "non_target_role_changed" in r10.exclusion_codes
    assert "unregistered_deviation" in r10.non_single_factor_states

    # External NL2SQL must NOT move with generation model
    spec_gen = _make_spec(
        comparison_id="cmp-data-gen",
        target_factor="model",
        evidence_mode="none",
    )
    left_data = _make_fact(
        cell_id="c-d-a",
        arm_id="arm-a",
        run_id="r-d-a",
        evidence_mode="none",
        data_chain={
            "input_variant": "original",
            "service_version": "nl2sql-v1",
            "data_snapshot_version": "db-2026-12",
            "truncated": False,
            "full_result_verified": True,
        },
        stages=[
            _make_stage(
                "data_exec",
                cache_identity="cache-d-a",
                dedup_identity="dedup-d-a",
                roles=[
                    _make_role(
                        "generator",
                        bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    ),
                    _make_role(
                        "nl2sql_client",
                        call_category="nl2sql",
                        bound_model=None,
                        deployment_verified_version=None,
                        deployment_evidence_digest=None,
                        deployment_verified=None,
                        seed_sent=None,
                        seed_verification="not_applicable",
                        service_version="nl2sql-v1",
                        data_snapshot_version="db-2026-12",
                    ),
                ],
            )
        ],
    )
    right_data_drift = copy.deepcopy(left_data)
    right_data_drift["cell_id"] = "c-d-b"
    right_data_drift["arm_id"] = "arm-b"
    right_data_drift["run_id"] = "r-d-b"
    right_data_drift["isolation"]["cache_identity"] = "cache-d-b"
    right_data_drift["isolation"]["dedup_identity"] = "dedup-d-b"
    right_data_drift["stages"][0]["cache_identity"] = "cache-d-b"
    right_data_drift["stages"][0]["dedup_identity"] = "dedup-d-b"
    right_data_drift["stages"][0]["roles"][0]["bound_model"] = "model-sft"
    right_data_drift["stages"][0]["roles"][0][
        "deployment_verified_version"
    ] = "dep-sft-r1"
    right_data_drift["stages"][0]["work_units"][0]["bound_model"] = "model-sft"
    right_data_drift["stages"][0]["work_units"][0][
        "deployment_verified_version"
    ] = "dep-sft-r1"
    right_data_drift["stages"][0]["roles"][1]["service_version"] = "nl2sql-v2"
    right_data_drift["data_chain"]["service_version"] = "nl2sql-v2"

    confounded = c5_eligibility.compare_facts(
        spec_gen, left_data, right_data_drift
    )
    assert not confounded.eligible
    assert "external_nl2sql_confounded" in confounded.exclusion_codes

    # Dedicated external NL2SQL service comparison with matching input_variant
    spec_nl2sql = _make_spec(
        comparison_id="cmp-nl2sql",
        target_factor="nl2sql_service",
        intervention_scope="external_nl2sql",
        allowed_changed_fields=["service_version"],
        evidence_mode="none",
    )
    right_nl2sql_ok = copy.deepcopy(right_data_drift)
    right_nl2sql_ok["stages"][0]["roles"][0]["bound_model"] = "model-base"
    right_nl2sql_ok["stages"][0]["roles"][0][
        "deployment_verified_version"
    ] = "dep-base-r1"
    right_nl2sql_ok["stages"][0]["work_units"][0]["bound_model"] = "model-base"
    right_nl2sql_ok["stages"][0]["work_units"][0][
        "deployment_verified_version"
    ] = "dep-base-r1"
    ok_nl = c5_eligibility.compare_facts(
        spec_nl2sql, left_data, right_nl2sql_ok
    )
    assert ok_nl.eligible and ok_nl.factors == ("nl2sql_service",)

    # Original vs rewrite input_variant mismatch fails
    right_rewrite = copy.deepcopy(right_nl2sql_ok)
    right_rewrite["data_chain"]["input_variant"] = "rewrite"
    bad_var = c5_eligibility.compare_facts(
        spec_nl2sql, left_data, right_rewrite
    )
    assert not bad_var.eligible
    assert "data_input_variant_mismatch" in bad_var.exclusion_codes


# ---------------------------------------------------------------------------
# 3. Whole-stage integrity (R05, T07) & downstream consumption (T04)
# ---------------------------------------------------------------------------


def test_stage_recovery_r05_substitution_t07_and_downstream_t04() -> None:
    spec_stage = _make_spec(
        comparison_id="cmp-stage-r05",
        comparison_unit="local_stage",
        target_factor="model",
        intervention_scope="single_stage",
        target_stage_key="revise",
        applicable_stages=["revise"],
    )
    left_full = _make_fact(
        cell_id="c-st-a",
        arm_id="arm-a",
        run_id="r-st-a",
        stages=[
            _make_stage(
                "revise",
                cache_identity="cache-st-a",
                dedup_identity="dedup-st-a",
                work_units=[
                    _make_unit(
                        f"ch-{i}",
                        i - 1,
                        bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    )
                    for i in range(1, 4)
                ],
                roles=[
                    _make_role(
                        "reviser",
                        bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    )
                ],
            )
        ],
    )
    # R05 positive: chapters 1-2 recovered from same run (already model-sft),
    # chapter 3 completed with model-sft -> whole stage valid!
    right_r05 = _make_fact(
        cell_id="c-st-b",
        arm_id="arm-b",
        run_id="r-st-b",
        stages=[
            _make_stage(
                "revise",
                cache_identity="cache-st-b",
                dedup_identity="dedup-st-b",
                work_units=[
                    _make_unit(
                        "ch-1", 0, bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                        checkpoint_ref="ckpt-1", recovered_from_same_run=True,
                    ),
                    _make_unit(
                        "ch-2", 1, bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                        checkpoint_ref="ckpt-2", recovered_from_same_run=True,
                    ),
                    _make_unit(
                        "ch-3", 2, bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    ),
                ],
                roles=[
                    _make_role(
                        "reviser",
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
            )
        ],
    )
    r05 = c5_eligibility.compare_facts(spec_stage, left_full, right_r05)
    assert r05.stage_eligible and r05.eligible

    # T07 draft substitution fails whole-stage eligibility
    right_sub = copy.deepcopy(right_r05)
    right_sub["stages"][0]["aggregation_status"] = "substituted"
    right_sub["stages"][0]["work_units"][2]["selected_output_status"] = (
        "draft_substituted"
    )
    right_sub["stages"][0]["work_units"][2]["substitution_source_unit_id"] = (
        "draft-3"
    )
    right_sub["stages"][0]["work_units"][2]["substitution_reason"] = (
        "empty_revision_fallback"
    )
    t07 = c5_eligibility.compare_facts(spec_stage, left_full, right_sub)
    assert not t07.stage_eligible and not t07.eligible
    assert "stage_draft_substituted" in t07.exclusion_codes

    # T04 downstream contribution: critique -> revise
    spec_down = _make_spec(
        comparison_id="cmp-down-t04",
        comparison_unit="downstream",
        target_factor="model",
        intervention_scope="single_stage",
        target_stage_key="critique",
        applicable_stages=["critique"],
    )
    left_down = _make_fact(
        cell_id="c-dn-a",
        arm_id="arm-a",
        run_id="r-dn-a",
        stages=[
            _make_stage(
                "critique",
                stage_order=0,
                upstream_input_source="frozen_baseline",
                upstream_section_digest=SHA_1,
                stage_input_digest=SHA_2,
                stage_output_digest=SHA_3,
                cache_identity="cache-dn-a-0",
                dedup_identity="dedup-dn-a-0",
                roles=[
                    _make_role(
                        "critic",
                        bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    )
                ],
            ),
            _make_stage(
                "revise",
                stage_order=1,
                upstream_input_source="live_parent",
                upstream_section_digest=SHA_3,
                stage_input_digest=SHA_3,
                stage_output_digest=SHA_4,
                consumed_upstream_stage_key="critique",
                consumed_upstream_output_digest=SHA_3,
                cache_identity="cache-dn-a-1",
                dedup_identity="dedup-dn-a-1",
                roles=[
                    _make_role(
                        "reviser",
                        bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    )
                ],
            ),
        ],
    )
    right_down_ok = _make_fact(
        cell_id="c-dn-b",
        arm_id="arm-b",
        run_id="r-dn-b",
        stages=[
            _make_stage(
                "critique",
                stage_order=0,
                upstream_input_source="frozen_baseline",
                upstream_section_digest=SHA_1,
                stage_input_digest=SHA_2,
                stage_output_digest=SHA_5,
                cache_identity="cache-dn-b-0",
                dedup_identity="dedup-dn-b-0",
                work_units=[
                    _make_unit(
                        "u-0", 0, bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
                roles=[
                    _make_role(
                        "critic",
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
            ),
            _make_stage(
                "revise",
                stage_order=1,
                upstream_input_source="live_parent",
                upstream_section_digest=SHA_5,
                stage_input_digest=SHA_5,
                stage_output_digest=SHA_6,
                consumed_upstream_stage_key="critique",
                consumed_upstream_output_digest=SHA_5,
                cache_identity="cache-dn-b-1",
                dedup_identity="dedup-dn-b-1",
                roles=[
                    _make_role(
                        "reviser",
                        bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    )
                ],
            ),
        ],
    )
    down_ok = c5_eligibility.compare_facts(
        spec_down, left_down, right_down_ok
    )
    assert down_ok.stage_eligible and down_ok.eligible
    assert down_ok.verified_checks["downstream_consumed"] is True

    # Downstream fed original frozen critique instead of live upstream output
    right_down_stale = copy.deepcopy(right_down_ok)
    right_down_stale["stages"][1]["upstream_input_source"] = "frozen_baseline"
    right_down_stale["stages"][1]["consumed_upstream_output_digest"] = SHA_3
    down_stale = c5_eligibility.compare_facts(
        spec_down, left_down, right_down_stale
    )
    assert not down_stale.stage_eligible and not down_stale.eligible
    assert "downstream_not_consuming_upstream" in down_stale.exclusion_codes


# ---------------------------------------------------------------------------
# 4. Evidence modes (fixed, matched_retrieval_autonomous, none) & isolation
# ---------------------------------------------------------------------------


def test_evidence_modes_and_autonomous_retrieval_rules() -> None:
    spec_auto = _make_spec(
        comparison_id="cmp-auto-ret",
        target_factor="model",
        evidence_mode="matched_retrieval_autonomous",
    )
    left_auto = _make_fact(
        cell_id="c-au-a",
        arm_id="arm-a",
        run_id="r-au-a",
        evidence_mode="matched_retrieval_autonomous",
        evidence_access_digest=SHA_1,
        corpus_window_version="corpus-2026-12",
        corpus_comparability_verified=True,
        stages=[
            _make_stage(
                "retrieve_gen",
                cache_identity="cache-au-a",
                dedup_identity="dedup-au-a",
                evidence_digest=SHA_2,
                evidence_access_digest=SHA_1,
                retrieval_policy="hybrid-top10",
                internal_rerank_policy="on",
                external_rerank_policy="off",
                roles=[
                    _make_role(
                        "generator",
                        bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                        retrieval_mode="hybrid",
                        retrieval_scope_digest=SHA_1,
                        internal_rerank=_rerank_state(
                            applicable=True,
                            policy="on",
                            raw_status="applied",
                            effective="enabled",
                        ),
                        external_rerank=_rerank_state(
                            applicable=True,
                            policy="off",
                            raw_status="explicit_off",
                            effective="disabled",
                        ),
                    )
                ],
            )
        ],
    )
    # Different retrieved doc hits (evidence_digest=SHA_3 vs SHA_2) ALLOWED!
    right_auto = copy.deepcopy(left_auto)
    right_auto["cell_id"] = "c-au-b"
    right_auto["arm_id"] = "arm-b"
    right_auto["run_id"] = "r-au-b"
    right_auto["isolation"]["cache_identity"] = "cache-au-b"
    right_auto["isolation"]["dedup_identity"] = "dedup-au-b"
    right_auto["stages"][0]["cache_identity"] = "cache-au-b"
    right_auto["stages"][0]["dedup_identity"] = "dedup-au-b"
    right_auto["stages"][0]["evidence_digest"] = SHA_3
    right_auto["stages"][0]["work_units"][0]["bound_model"] = "model-sft"
    right_auto["stages"][0]["work_units"][0][
        "deployment_verified_version"
    ] = "dep-sft-r1"
    right_auto["stages"][0]["roles"][0]["bound_model"] = "model-sft"
    right_auto["stages"][0]["roles"][0][
        "deployment_verified_version"
    ] = "dep-sft-r1"

    ok_auto = c5_eligibility.compare_facts(spec_auto, left_auto, right_auto)
    assert ok_auto.eligible and ok_auto.factors == ("model",)

    # Mismatched access rules / corpus window / unverified comparability fails
    bad_access = copy.deepcopy(right_auto)
    bad_access["evidence_access_digest"] = SHA_F
    bad_access["corpus_window_version"] = "corpus-2026-11"
    bad_access["corpus_comparability_verified"] = False
    res_bad_acc = c5_eligibility.compare_facts(
        spec_auto, left_auto, bad_access
    )
    assert not res_bad_acc.eligible
    assert "evidence_access_mismatch" in res_bad_acc.exclusion_codes
    assert "corpus_window_mismatch" in res_bad_acc.exclusion_codes
    assert "corpus_comparability_unverified" in res_bad_acc.exclusion_codes

    # Fixed evidence truncation mismatch & live retrieval forbidden
    spec_fix = _make_spec(
        comparison_id="cmp-fix",
        target_factor="model",
        evidence_mode="fixed_evidence",
    )
    left_fix = _make_fact(cell_id="cf-a", arm_id="arm-a", run_id="rf-a")
    right_fix = _make_fact(
        cell_id="cf-b",
        arm_id="arm-b",
        run_id="rf-b",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
        truncation_boundary_digest=SHA_F,
    )
    right_fix["stages"][0]["roles"][0]["retrieval_mode"] = "hybrid"
    res_fix = c5_eligibility.compare_facts(spec_fix, left_fix, right_fix)
    assert not res_fix.eligible
    assert "truncation_boundary_mismatch" in res_fix.exclusion_codes
    assert "live_retrieval_in_fixed_evidence" in res_fix.exclusion_codes

    # Cross evidence mode (fixed vs matched_retrieval_autonomous) rejected
    cross_mode = c5_eligibility.compare_facts(
        _make_spec(comparison_id="cmp-cross-ev"), left_fix, right_auto
    )
    assert not cross_mode.eligible
    assert "evidence_mode_mismatch" in cross_mode.exclusion_codes

    # Chat none mode with unexpected retrieval rejected
    spec_chat = _make_spec(
        comparison_id="cmp-chat",
        target_factor="model",
        evidence_mode="none",
    )
    left_chat = _make_fact(
        cell_id="cc-a", arm_id="arm-a", run_id="rc-a", evidence_mode="none"
    )
    right_chat = _make_fact(
        cell_id="cc-b",
        arm_id="arm-b",
        run_id="rc-b",
        evidence_mode="none",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
    )
    assert c5_eligibility.compare_facts(
        spec_chat, left_chat, right_chat
    ).eligible
    right_chat_leak = copy.deepcopy(right_chat)
    right_chat_leak["stages"][0]["roles"][0]["retrieval_mode"] = "lexical"
    leak_res = c5_eligibility.compare_facts(
        spec_chat, left_chat, right_chat_leak
    )
    assert not leak_res.eligible
    assert "unexpected_retrieval_in_none_mode" in leak_res.exclusion_codes


def test_cache_dedup_policy_vs_instance_isolation() -> None:
    spec = _make_spec(comparison_id="cmp-iso")
    left = _make_fact(cell_id="ci-a", arm_id="arm-a", run_id="ri-a")
    right = _make_fact(
        cell_id="ci-b",
        arm_id="arm-b",
        run_id="ri-b",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
    )
    # Same-cell cache hit with distinct isolated instances is valid
    right["isolation"]["cache_source_scopes"] = ["same_cell"]
    assert c5_eligibility.compare_facts(spec, left, right).eligible

    # Shared cache & dedup instance + in-flight coalescing + registry bleed
    # + policy mismatch -> ALL reported without short-circuit!
    bad = copy.deepcopy(right)
    bad["isolation"]["cache_identity"] = left["isolation"]["cache_identity"]
    bad["isolation"]["dedup_identity"] = left["isolation"]["dedup_identity"]
    bad["isolation"]["cache_policy"] = "shared-v2"
    bad["isolation"]["dedup_policy"] = "shared-v2"
    bad["isolation"]["cache_source_scopes"] = ["cross_replicate", "unknown"]
    bad["isolation"]["dedup_source_scopes"] = ["external_run"]
    bad["isolation"]["shared_inflight_coalescing"] = True
    bad["isolation"]["registry_bleed"] = True
    bad["isolation"]["isolation_verified"] = False

    res = c5_eligibility.compare_facts(spec, left, bad)
    assert not res.eligible
    codes = set(res.exclusion_codes)
    assert {
        "shared_cache_instance",
        "shared_dedup_instance",
        "cache_policy_mismatch",
        "dedup_policy_mismatch",
        "cross_group_cache_hit",
        "cross_group_dedup_hit",
        "unknown_cache_source_scope",
        "shared_inflight_coalescing",
        "registry_bleed_detected",
        "isolation_unverified",
    } <= codes


# ---------------------------------------------------------------------------
# 5. Five independent non-single-factor states & zero short-circuiting
# ---------------------------------------------------------------------------


def test_five_non_single_factor_states_and_non_short_circuit() -> None:
    spec_model = _make_spec(comparison_id="cmp-5states")
    left = _make_fact(cell_id="c5-a", arm_id="arm-a", run_id="r5-a")

    # (1) Zero change: no_observed_change
    same_right = _make_fact(
        cell_id="c5-b",
        arm_id="arm-b",
        run_id="r5-b",
        bound_model="model-base",
        deployment_verified_version="dep-base-r1",
    )
    r_zero = c5_eligibility.compare_facts(spec_model, left, same_right)
    assert not r_zero.eligible
    assert "no_observed_change" in r_zero.non_single_factor_states
    assert "no_observed_change" in r_zero.exclusion_codes

    # (2) Unregistered deviation (policy_deviation_codes + temperature drift)
    dev_right = _make_fact(
        cell_id="c5-dev",
        arm_id="arm-b",
        run_id="r5-dev",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
    )
    dev_right["stages"][0]["roles"][0]["generation_params"][
        "temperature"
    ] = 0.7
    dev_right["stages"][0]["roles"][0]["policy_deviation_codes"] = [
        "temp_override"
    ]
    r_dev = c5_eligibility.compare_facts(spec_model, left, dev_right)
    assert not r_dev.eligible
    assert "unregistered_deviation" in r_dev.non_single_factor_states
    assert "policy_deviation_recorded" in r_dev.exclusion_codes

    # (3) Policy degraded: external rerank auto -> degraded_off
    spec_rr = _make_spec(
        comparison_id="cmp-rr-deg",
        target_factor="external_rerank",
        allowed_changed_fields=["external_rerank"],
        expected_direction="enable",
        evidence_mode="matched_retrieval_autonomous",
    )
    left_rr_off = _make_fact(
        cell_id="c-rr-a",
        arm_id="arm-a",
        run_id="r-rr-a",
        evidence_mode="matched_retrieval_autonomous",
        evidence_access_digest=SHA_1,
        corpus_window_version="corpus-v1",
        corpus_comparability_verified=True,
        stages=[
            _make_stage(
                "rerank",
                cache_identity="cache-rr-a",
                dedup_identity="dedup-rr-a",
                evidence_access_digest=SHA_1,
                external_rerank_policy="off",
                roles=[
                    _make_role(
                        "reranker",
                        call_category="external_rerank",
                        bound_model=None,
                        deployment_verified_version=None,
                        deployment_evidence_digest=None,
                        deployment_verified=None,
                        seed_sent=None,
                        seed_verification="not_applicable",
                        retrieval_mode="hybrid",
                        retrieval_scope_digest=SHA_1,
                        external_rerank=_rerank_state(
                            applicable=True,
                            policy="off",
                            raw_status="explicit_off",
                            effective="disabled",
                        ),
                    )
                ],
            )
        ],
    )
    right_rr_deg = copy.deepcopy(left_rr_off)
    right_rr_deg["cell_id"] = "c-rr-b"
    right_rr_deg["arm_id"] = "arm-b"
    right_rr_deg["run_id"] = "r-rr-b"
    right_rr_deg["isolation"]["cache_identity"] = "cache-rr-b"
    right_rr_deg["isolation"]["dedup_identity"] = "dedup-rr-b"
    right_rr_deg["stages"][0]["cache_identity"] = "cache-rr-b"
    right_rr_deg["stages"][0]["dedup_identity"] = "dedup-rr-b"
    right_rr_deg["stages"][0]["external_rerank_policy"] = "auto"
    right_rr_deg["stages"][0]["roles"][0]["external_rerank"] = _rerank_state(
        applicable=True,
        policy="auto",
        raw_status="degraded_off",
        effective="disabled",
        degraded_reason="reranker_timeout",
    )
    r_deg = c5_eligibility.compare_facts(spec_rr, left_rr_off, right_rr_deg)
    assert not r_deg.eligible
    assert "policy_degraded" in r_deg.non_single_factor_states
    assert "no_observed_change" in r_deg.non_single_factor_states
    assert "rerank_policy_degraded" in r_deg.exclusion_codes

    # (4) Intervention not reached (target stage not_reached & skipped_empty)
    spec_nr = _make_spec(
        comparison_id="cmp-not-reached",
        comparison_unit="local_stage",
        target_factor="model",
        intervention_scope="single_stage",
        target_stage_key="generate",
        applicable_stages=["generate"],
    )
    right_nr = _make_fact(
        cell_id="c5-nr",
        arm_id="arm-b",
        run_id="r5-nr",
        stages=[
            _make_stage(
                "generate",
                stage_status="not_reached",
                stage_output_digest=None,
                cache_identity="cache-nr",
                dedup_identity="dedup-nr",
                work_units=[],
                expected_unit_ids=[],
                aggregation_status="not_applicable",
                roles=[],
            )
        ],
    )
    r_nr = c5_eligibility.compare_facts(spec_nr, left, right_nr)
    assert not r_nr.eligible and not r_nr.stage_eligible
    assert "intervention_not_reached" in r_nr.non_single_factor_states
    assert "intervention_not_reached" in r_nr.exclusion_codes

    # (5) Unknown / unverified facts (echo_only seed + unverified budget)
    right_unk = _make_fact(
        cell_id="c5-unk",
        arm_id="arm-b",
        run_id="r5-unk",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
        budget_status="unverified",
        missing_evidence_reasons=["witness_absent"],
    )
    right_unk["stages"][0]["roles"][0]["seed_verification"] = "echo_only"
    r_unk = c5_eligibility.compare_facts(spec_model, left, right_unk)
    assert not r_unk.eligible
    assert "unknown_fact" in r_unk.non_single_factor_states
    assert {
        "seed_unverified",
        "budget_unverified",
        "missing_evidence",
    } <= set(r_unk.exclusion_codes)

    # Simultaneous multi-exclusion (ZERO short-circuiting)
    right_all_bad = copy.deepcopy(right_rr_deg)
    right_all_bad["execution_mode"] = "product_baseline"
    right_all_bad["budget_status"] = "violated"
    right_all_bad["budget_violation"] = True
    right_all_bad["stages"][0]["prompt_digest"] = SHA_F
    right_all_bad["isolation"]["cache_source_scopes"] = ["cross_arm"]
    right_all_bad["missing_evidence_reasons"] = ["attestation_missing"]
    multi = c5_eligibility.compare_facts(spec_rr, left_rr_off, right_all_bad)
    assert not multi.eligible
    assert {
        "execution_mode_mismatch",
        "product_baseline_mixed_with_controlled",
        "budget_violated",
        "prompt_template_changed",
        "rerank_policy_degraded",
        "cross_group_cache_hit",
        "missing_evidence",
    } <= set(multi.exclusion_codes)
    assert {
        "no_observed_change",
        "unregistered_deviation",
        "policy_degraded",
        "unknown_fact",
    } <= set(multi.non_single_factor_states)


# ---------------------------------------------------------------------------
# 6. Unknown rerank obligation & _RERANK_ORDER + inapplicable stages
# ---------------------------------------------------------------------------


def test_unknown_rerank_never_in_rerank_order_and_inapplicable_safe() -> None:
    assert "unknown" not in c5_eligibility._RERANK_ORDER
    assert dict(c5_eligibility.RERANK_ORDER) == {"disabled": 0, "enabled": 1}

    spec_rr = _make_spec(
        comparison_id="cmp-rr-clean",
        target_factor="external_rerank",
        allowed_changed_fields=["external_rerank"],
        expected_direction="enable",
        evidence_mode="matched_retrieval_autonomous",
    )

    def _rr_fact(
        cell_id: str,
        arm_id: str,
        *,
        policy: str,
        raw_status: str,
        effective: str,
    ) -> dict[str, Any]:
        return _make_fact(
            cell_id=cell_id,
            arm_id=arm_id,
            run_id=f"run-{cell_id}",
            evidence_mode="matched_retrieval_autonomous",
            evidence_access_digest=SHA_1,
            corpus_window_version="corpus-v1",
            corpus_comparability_verified=True,
            stages=[
                _make_stage(
                    "rerank",
                    cache_identity=f"cache-{cell_id}",
                    dedup_identity=f"dedup-{cell_id}",
                    evidence_access_digest=SHA_1,
                    external_rerank_policy=policy,
                    roles=[
                        _make_role(
                            "reranker",
                            call_category="external_rerank",
                            bound_model=None,
                            deployment_verified_version=None,
                            deployment_evidence_digest=None,
                            deployment_verified=None,
                            seed_sent=None,
                            seed_verification="not_applicable",
                            retrieval_mode="hybrid",
                            retrieval_scope_digest=SHA_1,
                            external_rerank=_rerank_state(
                                applicable=True,
                                policy=policy,
                                raw_status=raw_status,
                                effective=effective,
                            ),
                        )
                    ],
                )
            ],
        )

    left_off = _rr_fact(
        "c-off", "arm-a",
        policy="off", raw_status="explicit_off", effective="disabled",
    )
    right_on = _rr_fact(
        "c-on", "arm-b",
        policy="on", raw_status="applied", effective="enabled",
    )
    clean_rr = c5_eligibility.compare_facts(spec_rr, left_off, right_on)
    assert clean_rr.eligible
    assert clean_rr.factors == ("external_rerank",)
    assert clean_rr.observed_direction == "enable"

    # Unknown rerank MUST remain unknown, never oriented, and be excluded
    right_unk = _rr_fact(
        "c-unk-rr", "arm-b",
        policy="auto", raw_status="unknown", effective="unknown",
    )
    unk_rr = c5_eligibility.compare_facts(spec_rr, left_off, right_unk)
    assert not unk_rr.eligible
    assert unk_rr.observed_direction == "unknown"
    assert "unknown_external_rerank_effective" in unk_rr.exclusion_codes
    assert "unknown_fact" in unk_rr.non_single_factor_states

    # skipped_empty is NOT equivalent to explicit_off
    right_skip = _rr_fact(
        "c-skip-rr", "arm-b",
        policy="on", raw_status="skipped_empty", effective="disabled",
    )
    skip_rr = c5_eligibility.compare_facts(spec_rr, left_off, right_skip)
    assert not skip_rr.eligible
    assert "rerank_skipped_empty" in skip_rr.exclusion_codes
    assert "intervention_not_reached" in skip_rr.non_single_factor_states

    # Optional non-target stage not reached on one branch in multi-turn does
    # NOT cause false config drift
    spec_opt = _make_spec(
        comparison_id="cmp-opt-stage",
        comparison_unit="multi_turn",
        target_factor="model",
        optional_stages=["clarify_helper"],
    )
    left_opt = _make_fact(
        cell_id="co-a",
        arm_id="arm-a",
        run_id="ro-a",
        script_digest=SHA_D,
        info_supply_rules_digest=SHA_E,
        stages=[
            _make_stage(
                "generate",
                stage_order=0,
                cache_identity="cache-co-a",
                dedup_identity="dedup-co-a",
            ),
            _make_stage(
                "clarify_helper",
                stage_order=1,
                stage_status="not_reached",
                stage_output_digest=None,
                cache_identity="cache-co-a-opt",
                dedup_identity="dedup-co-a-opt",
                work_units=[],
                expected_unit_ids=[],
                aggregation_status="not_applicable",
                roles=[],
            ),
        ],
    )
    right_opt = _make_fact(
        cell_id="co-b",
        arm_id="arm-b",
        run_id="ro-b",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
        script_digest=SHA_D,
        info_supply_rules_digest=SHA_E,
        stages=[
            _make_stage(
                "generate",
                stage_order=0,
                cache_identity="cache-co-b",
                dedup_identity="dedup-co-b",
                work_units=[
                    _make_unit(
                        "u-0", 0, bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
                roles=[
                    _make_role(
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
            ),
            _make_stage(
                "clarify_helper",
                stage_order=1,
                stage_status="succeeded",
                cache_identity="cache-co-b-opt",
                dedup_identity="dedup-co-b-opt",
                work_units=[
                    _make_unit(
                        "u-opt", 0, bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
                roles=[
                    _make_role(
                        "clarifier",
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
            ),
        ],
    )
    opt_res = c5_eligibility.compare_facts(spec_opt, left_opt, right_opt)
    assert opt_res.eligible and opt_res.goal_comparable


# ---------------------------------------------------------------------------
# 7. Multi-turn script/info-supply mismatch & R04 approval supplements
# ---------------------------------------------------------------------------


def test_multi_turn_script_mismatch_and_r04_approval_supplements() -> None:
    spec_mt = _make_spec(
        comparison_id="cmp-mt-bad",
        comparison_unit="multi_turn",
        target_factor="model",
    )
    left_mt = _make_fact(
        cell_id="cmt-a",
        arm_id="arm-a",
        run_id="rmt-a",
        script_digest=SHA_D,
        info_supply_rules_digest=SHA_E,
    )
    right_bad_script = _make_fact(
        cell_id="cmt-b",
        arm_id="arm-b",
        run_id="rmt-b",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
        script_digest=SHA_F,
        info_supply_rules_digest=SHA_C,
        script_uncovered=True,
    )
    bad_mt = c5_eligibility.compare_facts(spec_mt, left_mt, right_bad_script)
    assert not bad_mt.goal_comparable
    assert not bad_mt.turn_comparable
    assert not bad_mt.eligible
    assert {
        "script_digest_mismatch",
        "info_supply_rules_mismatch",
        "script_uncovered",
    } <= set(bad_mt.exclusion_codes)

    # R04: same initial input_digest, different ordered approval_supplements
    spec_st = _make_spec(
        comparison_id="cmp-r04-sup",
        comparison_unit="single_turn",
        target_factor="model",
    )
    left_sup = _make_fact(
        cell_id="csup-a",
        arm_id="arm-a",
        run_id="rsup-a",
        turns=[
            _make_turn(
                1,
                input_digest=SHA_7,
                supplement_count=1,
                latest_input_digest=SHA_8,
                approval_supplements=[
                    {"supplement_seq": 1, "updated_input_digest": SHA_8}
                ],
            )
        ],
    )
    right_sup_diff = _make_fact(
        cell_id="csup-b",
        arm_id="arm-b",
        run_id="rsup-b",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
        turns=[
            _make_turn(
                1,
                input_digest=SHA_7,
                supplement_count=1,
                latest_input_digest=SHA_9,
                approval_supplements=[
                    {"supplement_seq": 1, "updated_input_digest": SHA_9}
                ],
            )
        ],
    )
    r04_diff = c5_eligibility.compare_facts(spec_st, left_sup, right_sup_diff)
    assert not r04_diff.turn_comparable
    assert not r04_diff.eligible
    assert "approval_supplement_mismatch" in r04_diff.exclusion_codes

    # Identical ordered approval supplements -> turn_comparable is True
    right_sup_same = copy.deepcopy(right_sup_diff)
    right_sup_same["turns"][0]["latest_input_digest"] = SHA_8
    right_sup_same["turns"][0]["approval_supplements"][0][
        "updated_input_digest"
    ] = SHA_8
    r04_same = c5_eligibility.compare_facts(spec_st, left_sup, right_sup_same)
    assert r04_same.turn_comparable and r04_same.eligible


# ---------------------------------------------------------------------------
# 8. Comparison family separation & product_baseline boundary
# ---------------------------------------------------------------------------


def test_comparison_families_and_product_baseline_isolation() -> None:
    # product_baseline must never mix with controlled_experiment or yield
    # single-factor controlled attribution
    spec_ctrl = _make_spec(comparison_id="cmp-pb-mix")
    left_ctrl = _make_fact(cell_id="cpb-a", arm_id="arm-a", run_id="rpb-a")
    right_pb = _make_fact(
        cell_id="cpb-b",
        arm_id="arm-b",
        run_id="rpb-b",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
        execution_mode="product_baseline",
    )
    mix = c5_eligibility.compare_facts(spec_ctrl, left_ctrl, right_pb)
    assert not mix.eligible
    assert "execution_mode_mismatch" in mix.exclusion_codes
    assert "product_baseline_mixed_with_controlled" in mix.exclusion_codes

    left_pb = _make_fact(
        cell_id="cpb-a2",
        arm_id="arm-a",
        run_id="rpb-a2",
        execution_mode="product_baseline",
    )
    both_pb = c5_eligibility.compare_facts(
        _make_spec(
            comparison_id="cmp-pb-only",
            execution_mode="product_baseline",
        ),
        left_pb,
        right_pb,
    )
    assert not both_pb.eligible
    assert "product_baseline_not_single_factor" in both_pb.exclusion_codes

    # Model comparison rejects workflow change; workflow comparison locks model
    right_wf = _make_fact(
        cell_id="cwf-b",
        arm_id="arm-b",
        run_id="rwf-b",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
        workflow_profile="wf-knowledge-v2",
        workflow_version="wf-2.0",
    )
    model_vs_wf = c5_eligibility.compare_facts(spec_ctrl, left_ctrl, right_wf)
    assert not model_vs_wf.eligible
    assert "workflow" in model_vs_wf.factors
    assert "model" in model_vs_wf.factors

    # Diagonal workflow_bundle explicitly separated from single-factor model
    spec_bundle = _make_spec(
        comparison_id="cmp-bundle",
        target_factor="workflow_bundle",
        comparison_family="workflow_bundle",
        allowed_changed_fields=[
            "workflow_profile",
            "workflow_version",
            "bound_model",
            "deployment_verified_version",
        ],
        expected_direction="bundle",
    )
    bundle = c5_eligibility.compare_facts(spec_bundle, left_ctrl, right_wf)
    assert bundle.eligible
    assert bundle.comparison_family == "workflow_bundle"
    assert bundle.single_factor is False

    # Routing diagnostic strictly separated, checks candidate set & scope
    spec_route = _make_spec(
        comparison_id="cmp-route",
        target_factor="routing",
        comparison_family="routing_diagnostic",
        allowed_changed_fields=["bound_model", "deployment_verified_version"],
        expected_direction="diagnostic",
        entry_mode="expert_auto",
    )
    left_route = _make_fact(
        cell_id="crt-a",
        arm_id="arm-a",
        run_id="rrt-a",
        entry_mode="expert_auto",
        routing={
            "candidate_set_digest": SHA_1,
            "candidate_count": 10,
            "c8_intent_ref": "INTENT_EXECUTE",
            "selected_agent": "knowledge",
            "params_valid": True,
            "dispatched": True,
            "out_of_scope_dispatched": False,
            "authorized_candidates": ["chat", "knowledge", "data", "review"],
        },
    )
    right_route_oos = _make_fact(
        cell_id="crt-b",
        arm_id="arm-b",
        run_id="rrt-b",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
        entry_mode="expert_auto",
        routing={
            "candidate_set_digest": SHA_1,
            "candidate_count": 10,
            "c8_intent_ref": "INTENT_EXECUTE",
            "selected_agent": "gene_tool_external",
            "params_valid": True,
            "dispatched": False,
            "out_of_scope_dispatched": False,
            "authorized_candidates": ["chat", "knowledge", "data", "review"],
        },
    )
    rt_ok = c5_eligibility.compare_facts(
        spec_route, left_route, right_route_oos
    )
    assert rt_ok.eligible
    assert rt_ok.comparison_family == "routing_diagnostic"
    assert rt_ok.verified_checks["downstream_verified"] is False

    # Unauthorized out-of-scope dispatch fails
    right_route_unauth = copy.deepcopy(right_route_oos)
    right_route_unauth["routing"]["out_of_scope_dispatched"] = True
    right_route_unauth["routing"]["dispatched"] = True
    rt_bad = c5_eligibility.compare_facts(
        spec_route, left_route, right_route_unauth
    )
    assert not rt_bad.eligible
    assert "unauthorized_tool_dispatch" in rt_bad.exclusion_codes

    # Direct vs expert_auto entry_mode mismatch fails
    rt_entry_mix = c5_eligibility.compare_facts(
        spec_route, left_ctrl, right_route_oos
    )
    assert not rt_entry_mix.eligible
    assert "entry_mode_mismatch" in rt_entry_mix.exclusion_codes


# ---------------------------------------------------------------------------
# 9. Synthetic never gets real_eligible; forged observed rejected (T01)
# ---------------------------------------------------------------------------


def test_synthetic_never_real_eligible_and_forged_observed_rejected() -> None:
    spec = _make_spec(comparison_id="cmp-real-gate")

    # Synthetic pair -> eligible=True (rule check), real_eligible=False (0)
    syn_l = _make_fact(
        cell_id="cs-a", arm_id="arm-a", run_id="rs-a",
        observation_mode="synthetic", observation_verified=False,
    )
    syn_r = _make_fact(
        cell_id="cs-b", arm_id="arm-b", run_id="rs-b",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
        observation_mode="synthetic", observation_verified=False,
    )
    res_syn = c5_eligibility.compare_facts(spec, syn_l, syn_r)
    assert res_syn.eligible is True
    assert res_syn.real_eligible is False
    assert res_syn.real_admitted_count == 0
    assert "synthetic_observation" in res_syn.real_exclusion_codes

    # Verified observed pair -> both eligible and real_eligible True
    obs_l = _make_fact(
        cell_id="co-a", arm_id="arm-a", run_id="ro-a",
        observation_mode="observed", observation_verified=True,
    )
    obs_r = _make_fact(
        cell_id="co-b", arm_id="arm-b", run_id="ro-b",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
        observation_mode="observed", observation_verified=True,
    )
    res_obs = c5_eligibility.compare_facts(spec, obs_l, obs_r)
    assert res_obs.eligible is True
    assert res_obs.real_eligible is True
    assert res_obs.real_admitted_count == 1
    assert res_obs.real_exclusion_codes == ()

    # Forged observed without independent verification -> BOTH False
    forged_r = copy.deepcopy(obs_r)
    forged_r["observation_verified"] = False
    res_forged = c5_eligibility.compare_facts(spec, obs_l, forged_r)
    assert res_forged.eligible is False
    assert res_forged.real_eligible is False
    assert "unverified_observation_mode" in res_forged.exclusion_codes

    # Mixed observed + synthetic -> BOTH False
    res_mix = c5_eligibility.compare_facts(spec, obs_l, syn_r)
    assert res_mix.eligible is False
    assert res_mix.real_eligible is False
    assert "observation_mode_mismatch" in res_mix.exclusion_codes


# ---------------------------------------------------------------------------
# 10. Forbidden scoring fields, closed schema, sanitization, order invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "forbidden_key,secret_val",
    [
        ("score", 1.0),
        ("scores", [1.0, 0.0]),
        ("verdict", "left_win"),
        ("judgments", [{"winner": "left"}]),
        ("gold", {"answer": SECRET_GOLD}),
        ("ground_truth", SECRET_GOLD),
        ("reviewers", [SECRET_JUDGE]),
        ("rubric", "strict"),
        ("blind_key", "blind-001"),
        ("arm_label_private", SECRET_LABEL),
        ("scorer_version", "scorer-v1"),
        ("goal_achieved", True),
    ],
)
def test_rejects_scoring_and_private_fields_fail_closed(
    forbidden_key: str, secret_val: Any
) -> None:
    spec = _make_spec(comparison_id="cmp-forbid")
    left = _make_fact(cell_id="cf1-a", arm_id="arm-a", run_id="rf1-a")
    right = _make_fact(
        cell_id="cf1-b",
        arm_id="arm-b",
        run_id="rf1-b",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
    )

    bad_right = copy.deepcopy(right)
    bad_right[forbidden_key] = secret_val
    with pytest.raises(c5_eligibility.EligibilityError) as exc_info:
        c5_eligibility.compare_facts(spec, left, bad_right)
    err = exc_info.value
    assert err.code == "forbidden_scoring_field"
    assert err.__cause__ is None
    assert SECRET_GOLD not in str(err)
    assert SECRET_JUDGE not in str(err)
    assert SECRET_LABEL not in str(err)

    # Also rejected when nested inside spec
    bad_spec = copy.deepcopy(spec)
    bad_spec[forbidden_key] = secret_val
    with pytest.raises(c5_eligibility.EligibilityError) as exc_spec:
        c5_eligibility.compare_facts(bad_spec, left, right)
    assert exc_spec.value.code == "forbidden_scoring_field"
    assert exc_spec.value.__cause__ is None


def test_closed_schema_types_paths_immutability_and_order_invariance() -> None:
    spec = _make_spec(comparison_id="cmp-strict")
    left = _make_fact(cell_id="cs1-a", arm_id="arm-a", run_id="rs1-a")
    right = _make_fact(
        cell_id="cs1-b",
        arm_id="arm-b",
        run_id="rs1-b",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
    )

    # bool-as-int rejected
    bad_bool = copy.deepcopy(left)
    bad_bool["schema_version"] = True
    with pytest.raises(c5_eligibility.EligibilityError) as e_bool:
        c5_eligibility.compare_facts(spec, bad_bool, right)
    assert e_bool.value.code == "invalid_format"
    assert e_bool.value.__cause__ is None

    # NaN / Inf rejected
    for non_finite in (math.nan, math.inf, -math.inf):
        bad_nan = copy.deepcopy(left)
        bad_nan["stages"][0]["roles"][0]["generation_params"][
            "temperature"
        ] = non_finite
        with pytest.raises(c5_eligibility.EligibilityError) as e_nan:
            c5_eligibility.compare_facts(spec, bad_nan, right)
        assert e_nan.value.code == "invalid_format"
        assert e_nan.value.__cause__ is None

    # Unknown extra key rejected
    bad_extra = copy.deepcopy(left)
    bad_extra["unregistered_extra_key"] = "val"
    with pytest.raises(c5_eligibility.EligibilityError) as e_extra:
        c5_eligibility.compare_facts(spec, bad_extra, right)
    assert e_extra.value.code == "invalid_format"
    assert e_extra.value.__cause__ is None

    # Local filesystem path rejected without echoing path
    bad_path = copy.deepcopy(left)
    bad_path["cell_id"] = SECRET_PATH
    with pytest.raises(c5_eligibility.EligibilityError) as e_path:
        c5_eligibility.compare_facts(spec, bad_path, right)
    assert SECRET_PATH not in str(e_path.value)
    assert e_path.value.__cause__ is None

    # Result is Mapping + immutable + integrity verifiable + order-invariant
    res1 = c5_eligibility.compare_facts(spec, left, right)
    assert isinstance(res1, Mapping)
    assert res1["eligible"] is True and res1["factors"] == ("model",)
    assert c5_eligibility.verify_eligibility_integrity(res1) == (
        res1.eligibility_digest
    )
    with pytest.raises((AttributeError, TypeError)):
        setattr(res1, "eligible", False)

    # Internally consistent tampered snapshot fails digest integrity check
    tampered = res1.to_dict()
    tampered["real_eligible"] = True
    tampered["real_admitted_count"] = 1
    with pytest.raises(c5_eligibility.EligibilityError) as e_tamp:
        c5_eligibility.verify_eligibility_integrity(tampered)
    assert e_tamp.value.code == "eligibility_digest_mismatch"

    # Internally contradictory snapshot fails structural validation
    contradict = res1.to_dict()
    contradict["real_eligible"] = True
    with pytest.raises(c5_eligibility.EligibilityError) as e_con:
        c5_eligibility.verify_eligibility_integrity(contradict)
    assert e_con.value.code == "invalid_format"

    # Shuffling stage/role/unit order produces identical digest
    left_multi = copy.deepcopy(left)
    left_multi["stages"].append(
        _make_stage(
            "summarize",
            stage_order=1,
            cache_identity="cache-sum-a",
            dedup_identity="dedup-sum-a",
        )
    )
    right_multi = copy.deepcopy(right)
    right_multi["stages"].append(
        _make_stage(
            "summarize",
            stage_order=1,
            cache_identity="cache-sum-b",
            dedup_identity="dedup-sum-b",
            work_units=[
                _make_unit(
                    "u-0", 0, bound_model="model-sft",
                    deployment_verified_version="dep-sft-r1",
                )
            ],
            roles=[
                _make_role(
                    bound_model="model-sft",
                    deployment_verified_version="dep-sft-r1",
                )
            ],
        )
    )
    res_ord1 = c5_eligibility.compare_facts(spec, left_multi, right_multi)
    left_shuf = copy.deepcopy(left_multi)
    left_shuf["stages"].reverse()
    right_shuf = copy.deepcopy(right_multi)
    right_shuf["stages"].reverse()
    res_ord2 = c5_eligibility.compare_facts(spec, left_shuf, right_shuf)
    assert res_ord1.eligibility_digest == res_ord2.eligibility_digest


# ---------------------------------------------------------------------------
# 11. End-to-end Pack extraction bridge against vendored fixture
# ---------------------------------------------------------------------------


def test_extract_cell_facts_from_vendored_single_turn_2x2_pack() -> None:
    exp_dir = (
        VENDOR_FIXTURES.parent.parent / "expected" / "single_turn_2x2"
    )
    reg_doc = json.loads(
        (exp_dir / "registration.json").read_text(encoding="utf-8")
    )
    assigned_doc = json.loads(
        (exp_dir / "assigned.json").read_text(encoding="utf-8")
    )
    pack = c5_reader.read_batch(
        VENDOR_FIXTURES / "single_turn_2x2", reg_doc, assigned_doc
    )
    reg = {
        "model-alpha": {
            "model_family": "phyto-test",
            "base_model": "base-test",
            "training_stage": "base",
            "allowed_deployments": ["dep-alpha-v1"],
        },
        "model-beta": {
            "model_family": "phyto-test",
            "base_model": "base-test",
            "training_stage": "sft",
            "allowed_deployments": ["dep-beta-v1"],
        },
    }

    # Without an independent c5_audit.Audit, extract_cell_facts MUST NOT
    # silently fabricate verified budget, isolation, or deployment flags.
    chat_l = c5_eligibility.extract_cell_facts(pack, "cell-01")
    chat_r = c5_eligibility.extract_cell_facts(pack, "cell-03")
    assert chat_l["budget_status"] == "unverified"
    assert chat_l["isolation"]["isolation_verified"] is False
    assert chat_l["stages"][0]["roles"][0]["deployment_verified"] is False
    assert chat_l["output_version"] == "rev-1"

    chat_spec = {
        "schema_version": 1,
        "comparison_id": "cmp-pack-chat",
        "experiment_id": "exp:2026-c5-v1",
        "arm_a_id": "arm-a1",
        "arm_b_id": "arm-b1",
        "comparison_unit": "single_turn",
        "target_factor": "model",
        "allowed_changed_fields": [
            "bound_model",
            "deployment_verified_version",
        ],
        "expected_direction": "base_to_post_trained",
        "applicable_stages": [],
        "non_target_constraints": ["same_prompt"],
        "execution_mode": "controlled_experiment",
        "evidence_mode": "none",
        "model_registry": reg,
    }
    chat_res = c5_eligibility.compare_facts(chat_spec, chat_l, chat_r)
    assert chat_res.factors == ("model",)
    assert not chat_res.eligible and not chat_res.real_eligible
    assert {
        "budget_unverified",
        "isolation_unverified",
        "unverified_deployment",
        "initial_goal_mismatch",
    } <= set(chat_res.exclusion_codes)


def test_additional_stage_rerank_retrieval_workflow_and_optional_guards(
) -> None:
    # 1. Local stage cross-stratum and stage_input_digest mismatch (T06)
    spec_local = _make_spec(
        comparison_id="cmp-local-t06",
        comparison_unit="local_stage",
        target_factor="model",
        intervention_scope="single_stage",
        target_stage_key="critique",
        applicable_stages=["critique"],
    )
    left_loc = _make_fact(
        cell_id="cl-a",
        arm_id="arm-a",
        run_id="rl-a",
        input_source_stratum="baseline",
        stages=[
            _make_stage(
                "critique",
                cache_identity="cache-cl-a",
                dedup_identity="dedup-cl-a",
                upstream_input_source="frozen_baseline",
                upstream_section_digest=SHA_1,
                stage_input_digest=SHA_2,
            )
        ],
    )
    right_loc_bad = _make_fact(
        cell_id="cl-b",
        arm_id="arm-b",
        run_id="rl-b",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
        input_source_stratum="candidate",
        stages=[
            _make_stage(
                "critique",
                cache_identity="cache-cl-b",
                dedup_identity="dedup-cl-b",
                upstream_input_source="frozen_baseline",
                upstream_section_digest=SHA_1,
                stage_input_digest=SHA_9,
                work_units=[
                    _make_unit(
                        "u-0", 0, bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
                roles=[
                    _make_role(
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
            )
        ],
    )
    loc_res = c5_eligibility.compare_facts(spec_local, left_loc, right_loc_bad)
    assert not loc_res.stage_eligible and not loc_res.eligible
    assert "input_source_stratum_mismatch" in loc_res.exclusion_codes
    assert "stage_input_digest_mismatch" in loc_res.exclusion_codes

    # 2. Optional stage reached on one side STILL audits deployment & rerank
    spec_opt = _make_spec(
        comparison_id="cmp-opt-bad",
        comparison_unit="multi_turn",
        target_factor="model",
        optional_stages=["clarify_helper"],
    )
    left_opt = _make_fact(
        cell_id="cob-a",
        arm_id="arm-a",
        run_id="rob-a",
        script_digest=SHA_D,
        info_supply_rules_digest=SHA_E,
        stages=[
            _make_stage(
                "generate",
                stage_order=0,
                cache_identity="cache-cob-a",
                dedup_identity="dedup-cob-a",
            ),
            _make_stage(
                "clarify_helper",
                stage_order=1,
                stage_status="not_reached",
                stage_output_digest=None,
                cache_identity="cache-cob-a1",
                dedup_identity="dedup-cob-a1",
                work_units=[],
                expected_unit_ids=[],
                aggregation_status="not_applicable",
                roles=[],
            ),
        ],
    )
    right_opt_bad = _make_fact(
        cell_id="cob-b",
        arm_id="arm-b",
        run_id="rob-b",
        bound_model="model-sft",
        deployment_verified_version="dep-sft-r1",
        script_digest=SHA_D,
        info_supply_rules_digest=SHA_E,
        stages=[
            _make_stage(
                "generate",
                stage_order=0,
                cache_identity="cache-cob-b",
                dedup_identity="dedup-cob-b",
                work_units=[
                    _make_unit(
                        "u-0", 0, bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
                roles=[
                    _make_role(
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
            ),
            _make_stage(
                "clarify_helper",
                stage_order=1,
                stage_status="succeeded",
                cache_identity="cache-cob-b1",
                dedup_identity="dedup-cob-b1",
                work_units=[
                    _make_unit(
                        "u-opt", 0, bound_model="model-sft",
                        deployment_verified_version=None,
                    )
                ],
                roles=[
                    _make_role(
                        "clarifier",
                        bound_model="model-sft",
                        deployment_verified_version=None,
                        deployment_verified=False,
                    )
                ],
            ),
        ],
    )
    opt_bad = c5_eligibility.compare_facts(spec_opt, left_opt, right_opt_bad)
    assert not opt_bad.eligible
    assert "unverified_deployment" in opt_bad.exclusion_codes

    # 3. Stage-level external_rerank_policy="off" contradicting effective="on"
    spec_rr_off = _make_spec(
        comparison_id="cmp-rr-contradict",
        target_factor="model",
        evidence_mode="matched_retrieval_autonomous",
    )
    left_rc = _make_fact(
        cell_id="crc-a",
        arm_id="arm-a",
        run_id="rrc-a",
        evidence_mode="matched_retrieval_autonomous",
        evidence_access_digest=SHA_1,
        corpus_comparability_verified=True,
        stages=[
            _make_stage(
                "retrieve_gen",
                cache_identity="cache-crc-a",
                dedup_identity="dedup-crc-a",
                evidence_access_digest=SHA_1,
                external_rerank_policy="off",
                roles=[
                    _make_role(
                        "generator",
                        bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                        retrieval_mode="hybrid",
                        retrieval_scope_digest=SHA_1,
                        external_rerank=_rerank_state(
                            applicable=True,
                            policy="off",
                            raw_status="explicit_off",
                            effective="disabled",
                        ),
                    )
                ],
            )
        ],
    )
    right_rc = copy.deepcopy(left_rc)
    right_rc["cell_id"] = "crc-b"
    right_rc["arm_id"] = "arm-b"
    right_rc["run_id"] = "rrc-b"
    right_rc["isolation"]["cache_identity"] = "cache-crc-b"
    right_rc["isolation"]["dedup_identity"] = "dedup-crc-b"
    right_rc["stages"][0]["cache_identity"] = "cache-crc-b"
    right_rc["stages"][0]["dedup_identity"] = "dedup-crc-b"
    right_rc["stages"][0]["work_units"][0]["bound_model"] = "model-sft"
    right_rc["stages"][0]["work_units"][0][
        "deployment_verified_version"
    ] = "dep-sft-r1"
    right_rc["stages"][0]["roles"][0]["bound_model"] = "model-sft"
    right_rc["stages"][0]["roles"][0][
        "deployment_verified_version"
    ] = "dep-sft-r1"
    # Policy says off on stage, but role actually ran rerank!
    right_rc["stages"][0]["roles"][0]["external_rerank"] = _rerank_state(
        applicable=True,
        policy="on",
        raw_status="applied",
        effective="enabled",
    )
    res_rc = c5_eligibility.compare_facts(spec_rr_off, left_rc, right_rc)
    assert not res_rc.eligible
    assert "rerank_policy_effective_mismatch" in res_rc.exclusion_codes
    assert "rerank_off_executed" in res_rc.exclusion_codes

    # 4. Clean retrieval_mode upgrade (lexical -> hybrid)
    spec_ret = _make_spec(
        comparison_id="cmp-ret-up",
        target_factor="retrieval_mode",
        allowed_changed_fields=["retrieval_mode", "retrieval_policy"],
        expected_direction="upgrade",
        evidence_mode="matched_retrieval_autonomous",
    )
    left_ret = copy.deepcopy(left_rc)
    left_ret["stages"][0]["retrieval_policy"] = "lexical-top10"
    left_ret["stages"][0]["roles"][0]["retrieval_mode"] = "lexical"
    right_ret = copy.deepcopy(left_ret)
    right_ret["cell_id"] = "cret-b"
    right_ret["arm_id"] = "arm-b"
    right_ret["run_id"] = "rret-b"
    right_ret["isolation"]["cache_identity"] = "cache-cret-b"
    right_ret["isolation"]["dedup_identity"] = "dedup-cret-b"
    right_ret["stages"][0]["cache_identity"] = "cache-cret-b"
    right_ret["stages"][0]["dedup_identity"] = "dedup-cret-b"
    right_ret["stages"][0]["retrieval_policy"] = "hybrid-top10"
    right_ret["stages"][0]["roles"][0]["retrieval_mode"] = "hybrid"
    res_ret = c5_eligibility.compare_facts(spec_ret, left_ret, right_ret)
    assert res_ret.eligible
    assert res_ret.factors == ("retrieval_mode",)
    assert res_ret.observed_direction == "upgrade"

    # 5. Independent workflow switch locks model deployment
    spec_wf = _make_spec(
        comparison_id="cmp-wf-only",
        target_factor="workflow",
        comparison_family="workflow_bundle",
        allowed_changed_fields=["workflow_profile", "workflow_version"],
        expected_direction="two_sided",
    )
    left_wf = _make_fact(cell_id="cwf1-a", arm_id="arm-a", run_id="rwf1-a")
    right_wf_ok = _make_fact(
        cell_id="cwf1-b",
        arm_id="arm-b",
        run_id="rwf1-b",
        bound_model="model-base",
        deployment_verified_version="dep-base-r1",
        workflow_profile="wf-knowledge-v2",
        workflow_version="wf-2.0",
    )
    res_wf_ok = c5_eligibility.compare_facts(spec_wf, left_wf, right_wf_ok)
    assert res_wf_ok.eligible and res_wf_ok.factors == ("workflow",)

    right_wf_conf = copy.deepcopy(right_wf_ok)
    right_wf_conf["stages"][0]["roles"][0]["bound_model"] = "model-sft"
    right_wf_conf["stages"][0]["roles"][0][
        "deployment_verified_version"
    ] = "dep-sft-r1"
    right_wf_conf["stages"][0]["work_units"][0]["bound_model"] = "model-sft"
    right_wf_conf["stages"][0]["work_units"][0][
        "deployment_verified_version"
    ] = "dep-sft-r1"
    res_wf_bad = c5_eligibility.compare_facts(spec_wf, left_wf, right_wf_conf)
    assert not res_wf_bad.eligible
    assert "model_confounded" in res_wf_bad.exclusion_codes


# ---------------------------------------------------------------------------
# 12. Real Pack + real c5_audit.Audit & B1-B10 / M1-M6 / MINOR 1-5 tests
# ---------------------------------------------------------------------------


def _build_real_pack_and_audit(
    *,
    obs_mode: str = "observed",
    multi_turn: bool = False,
    turn1_bad_dep: bool = False,
    reentry: bool = False,
    multi_attempt_conflict: bool = False,
    hit_only_role: bool = False,
    oos_route: bool = False,
    include_not_run: bool = False,
    witness_tamper: bool = False,
) -> tuple[c5_reader.Pack, c5_audit.Audit]:
    exp_id = EXP_ID
    commit = "1" * 40
    bp = _budget_policy()
    u_zero = {
        "tool_attempts_charged": 0,
        "tool_attempts_pending": 0,
        "model_calls": 0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "cost_usd": 0.0,
        "duration_ms": 100,
        "has_unknown_usage": False,
    }
    u_mod = {
        "tool_attempts_charged": 0,
        "tool_attempts_pending": 0,
        "model_calls": 1,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "cost_usd": 0.01,
        "duration_ms": 120,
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
    attestations: list[dict[str, Any]] = []
    obs_disps: list[str] = []
    zero_cells: list[str] = []

    cell_specs = [
        ("cell-01", "arm-a", "model-base", "dep-base-r1", SHA_1),
        ("cell-02", "arm-b", "model-sft", "dep-sft-r1", SHA_2),
    ]
    for c_idx, (cid, aid, mod, dep, dep_dig) in enumerate(cell_specs, 1):
        entry = "expert_auto" if oos_route else "direct_agent"
        n_turns = 2 if multi_turn else 1
        n_calls = n_turns * (2 if reentry else 1)
        if multi_attempt_conflict and c_idx == 2:
            n_calls += 1
        sc_usage = dict(u_mod, model_calls=n_calls)
        scenarios.append(
            {
                "schema_version": 1,
                "experiment_id": exp_id,
                "cell_id": cid,
                "scenario_id": "sc-01",
                "question_id": "q-001",
                "replicate_id": "rep-1",
                "arm_id": aid,
                "input_source_stratum": "none",
                "execution_mode": "controlled_experiment",
                "entry_mode": entry,
                "initial_goal_id": "goal-01",
                "initial_goal_digest": SHA_A,
                "script_digest": SHA_D if multi_turn else None,
                "budget_policy": bp,
                "progress_state": "terminal",
                "terminal_status": "succeeded",
                "stop_or_unrun_reason": None,
                "usage": sc_usage,
                "budget_violation": False,
                "shared_evidence_refs": [],
            }
        )
        zero_cells.append(cid)
        ev_seq = 0
        for tseq in range(1, n_turns + 1):
            tid = f"turn-{c_idx}-{tseq}"
            rid = f"run-{c_idx}-{tseq}"
            prior_tid = None if tseq == 1 else f"turn-{c_idx}-{tseq - 1}"
            sel_agent = (
                "gene_tool_external"
                if (oos_route and c_idx == 2)
                else "chat"
            )
            t_calls = 2 if reentry else 1
            if multi_attempt_conflict and c_idx == 2 and tseq == 1:
                t_calls += 1
            t_usage = dict(u_mod, model_calls=t_calls)
            turns.append(
                {
                    "schema_version": 1,
                    "experiment_id": exp_id,
                    "cell_id": cid,
                    "turn_id": tid,
                    "turn_seq": tseq,
                    "prior_turn_id": prior_tid,
                    "goal_id": "goal-01",
                    "prior_goal_id": None,
                    "script_node_id": f"node-{tseq}" if multi_turn else None,
                    "history_digest": SHA_6,
                    "input_digest": SHA_7,
                    "supplement_count": 0,
                    "latest_input_digest": SHA_7,
                    "entry_mode": entry,
                    "candidate_set_digest": SHA_1 if oos_route else None,
                    "candidate_count": 10 if oos_route else None,
                    "c8_intent_ref": "INTENT_EXECUTE" if oos_route else None,
                    "selected_agent": sel_agent,
                    "params_valid": True,
                    "dispatched": True,
                    "no_run_reason": None,
                    "turn_budget_cap": bp["turn_tool_cap"],
                    "turn_usage": t_usage,
                    "delivered_run_id": rid,
                    "delivered_output_revision": 1,
                    "delivered_output_digest": SHA_B,
                }
            )
            run_st: list[dict[str, Any]] = []
            run_wu: list[dict[str, Any]] = []
            run_at: list[dict[str, Any]] = []
            run_ev: list[dict[str, Any]] = []
            n_entries = 2 if reentry else 1
            for eseq in range(1, n_entries + 1):
                sid = f"st-{c_idx}-{tseq}-{eseq}"
                uid = f"wu-{c_idx}-{tseq}-{eseq}"
                st_row = {
                    "schema_version": 1,
                    "experiment_id": exp_id,
                    "cell_id": cid,
                    "turn_id": tid,
                    "turn_seq": tseq,
                    "run_id": rid,
                    "business_attempt_no": 1,
                    "stage_id": sid,
                    "stage_order": 0,
                    "stage_entry_seq": eseq,
                    "stage_key": "generate",
                    "upstream_input_source": "initial_turn",
                    "upstream_section_digest": SHA_2,
                    "stage_input_digest": SHA_3,
                    "stage_output_digest": SHA_4,
                    "evidence_digest": None,
                    "evidence_access_digest": None,
                    "prompt_templates": None,
                    "prompt_digest": SHA_5,
                    "tool_permissions": ["chat_generate"],
                    "network_access": "none",
                    "network_allowlist_digest": None,
                    "retry_policy": {
                        "max_attempts": 2,
                        "backoff": "fixed-100ms",
                    },
                    "cache_policy": "isolated-v1",
                    "dedup_policy": "isolated-v1",
                    "cache_identity": f"cache-{cid}",
                    "dedup_identity": f"dedup-{cid}",
                    "retrieval_policy": None,
                    "internal_rerank_policy": None,
                    "external_rerank_policy": None,
                    "non_target_service_config_digest": None,
                    "expected_unit_ids": [uid],
                    "expected_units_ref": None,
                    "stage_status": "succeeded",
                    "aggregation_status": "complete",
                    "missing_evidence_reasons": [],
                }
                wu_row = {
                    "schema_version": 1,
                    "experiment_id": exp_id,
                    "cell_id": cid,
                    "turn_id": tid,
                    "turn_seq": tseq,
                    "run_id": rid,
                    "business_attempt_no": 1,
                    "stage_id": sid,
                    "stage_order": 0,
                    "stage_entry_seq": eseq,
                    "work_unit_id": uid,
                    "unit_index": 0,
                    "unit_status": "succeeded",
                    "selected_output_status": "unit_output",
                    "substitution_source_unit_id": None,
                    "substitution_reason": None,
                    "material_digest": SHA_3,
                    "material_ref": None,
                    "checkpoint_ref": None,
                    "missing_evidence_reasons": [],
                }
                run_st.append(st_row)
                run_wu.append(wu_row)
                att_specs = [(1, mod, dep, dep_dig, "verified")]
                if (
                    multi_attempt_conflict
                    and c_idx == 2
                    and tseq == 1
                    and eseq == 1
                ):
                    att_specs = [
                        (1, "model-base", "dep-base-r1", SHA_1, "echo_only"),
                        (2, mod, dep, dep_dig, "verified"),
                    ]
                if turn1_bad_dep and c_idx == 2 and tseq == 1:
                    att_specs = [(1, mod, None, None, "verified")]
                for ano, a_mod, a_dep, a_dig, a_sver in att_specs:
                    did = f"disp-{c_idx}-{tseq}-{eseq}-{ano}"
                    att_row = {
                        "schema_version": 1,
                        "experiment_id": exp_id,
                        "cell_id": cid,
                        "turn_id": tid,
                        "turn_seq": tseq,
                        "run_id": rid,
                        "business_attempt_no": 1,
                        "stage_id": sid,
                        "stage_order": 0,
                        "stage_entry_seq": eseq,
                        "work_unit_id": uid,
                        "unit_index": 0,
                        "role_key": "generator",
                        "call_id": f"call-{c_idx}-{tseq}-{eseq}",
                        "attempt_no": ano,
                        "dispatch_id": did,
                        "parent_call_id": None,
                        "call_category": "model",
                        "counts_against_tool_budget": False,
                        "dispatch_confirmation": "confirmed_sent",
                        "request_digest": SHA_1,
                        "response_digest": SHA_2,
                        "requested_model": a_mod,
                        "bound_model": a_mod,
                        "reported_model": a_mod,
                        "deployment_verified_version": a_dep,
                        "deployment_evidence_digest": a_dig,
                        "model_fallback_reason": None,
                        "seed_sent": 101,
                        "seed_verification": a_sver,
                        "retrieval_mode": "none",
                        "retrieval_scope_digest": None,
                        "internal_rerank": _rerank_state(),
                        "external_rerank": _rerank_state(),
                        "service_version": None,
                        "data_snapshot_version": None,
                        "generation_params": _gen_params(),
                        "policy_deviation_codes": [],
                        "usage": u_mod,
                        "started_ts": "2026-12-20T10:00:00.000Z",
                        "finished_ts": "2026-12-20T10:00:01.000Z",
                        "outcome": "succeeded",
                        "error_code": None,
                        "missing_evidence_reasons": [],
                    }
                    run_at.append(att_row)
                    obs_disps.append(did)
                if hit_only_role and c_idx == 2 and tseq == 1 and eseq == 1:
                    ev_seq += 1
                    run_ev.append(
                        {
                            "schema_version": 1,
                            "experiment_id": exp_id,
                            "cell_id": cid,
                            "subject_kind": "stage",
                            "subject_id": sid,
                            "run_id": rid,
                            "role_key": "cached_helper",
                            "producer_id": "bot-worker-1",
                            "stream_id": f"stream-{cid}",
                            "seq": ev_seq,
                            "event_id": f"evt-{cid}-{ev_seq}",
                            "event_ts": "2026-12-20T10:00:00.500Z",
                            "recorded_ts": "2026-12-20T10:00:00.600Z",
                            "causal_refs": [],
                            "event_type": "cache_hit",
                            "reason_code": None,
                            "dispatch_id": None,
                            "supplement_seq": None,
                            "updated_input_digest": None,
                            "cache_source_scope": "same_cell",
                            "count_delta": None,
                            "evidence_ref": None,
                        }
                    )

            run_row: dict[str, Any] = {
                "schema_version": 1,
                "experiment_id": exp_id,
                "cell_id": cid,
                "turn_id": tid,
                "turn_seq": tseq,
                "run_id": rid,
                "run_role": "primary",
                "business_attempt_no": 1,
                "prior_run_id": None,
                "bot_run_id": f"bot-{rid}",
                "origin": "standalone",
                "submission_id": None,
                "requested_config": f"cfg-{aid}",
                "workflow_profile": "wf-chat-v1",
                "workflow_version": "wf-1.0",
                "evidence_mode": "none",
                "budget_policy": bp,
                "randomness_protocol": "seed_controlled",
                "seed_requested": 101,
                "observation_mode": obs_mode,
                "progress_state": "terminal",
                "run_status": "succeeded",
                "output_ref": f"out-{rid}",
                "output_revision": 1,
                "output_digest": SHA_B,
                "usage": t_usage,
                "missing_evidence_reasons": [],
                "non_attributable_reasons": [],
                "input_digest": SHA_7,
                "effective_config_digest": SHA_1,
                "run_receipt_digest": SHA_1,
            }
            children = [*run_st, *run_wu, *run_at, *run_ev]
            run_row["effective_config_digest"] = (
                c5_digests.effective_config_digest(run_row, children)
            )
            run_row["run_receipt_digest"] = c5_digests.run_receipt_digest(
                run_row, children
            )
            runs.append(run_row)
            stages.extend(run_st)
            work_units.extend(run_wu)
            attempts.extend(run_at)
            events.extend(run_ev)

            if not (turn1_bad_dep and c_idx == 2 and tseq == 1):
                attestations.append(
                    {
                        "schema_version": 1,
                        "attestation_id": f"att-{cid}-{tseq}",
                        "custodian_id": "custodian-01",
                        "source_origin": "authorized_custodian",
                        "custodian_authorized": True,
                        "revoked": False,
                        "issued_ts": "2026-12-20T10:02:00.000Z",
                        "expires_ts": "2026-12-21T10:02:00.000Z",
                        "experiment_id": exp_id,
                        "executor_repo": "bot",
                        "batch_id": "batch-01",
                        "observation_id": "obs-01",
                        "cell_id": cid,
                        "run_id": rid,
                        "subject_kind": "run",
                        "subject_id": rid,
                        "role": "full_run",
                        "visible_scope": "raw_content",
                        "verification_method": "raw_recomputed",
                        "input_digest": SHA_7,
                        "output_digest": SHA_B,
                        "output_revision": 1,
                        "output_version": "rev-1",
                        "presentation_digest": SHA_C,
                        "material_digest": SHA_3,
                        "deployment_verified_version": dep,
                        "deployment_evidence_digest": dep_dig,
                        "seed_verified": True,
                        "seed_sent": 101,
                        "isolation_verified": True,
                        "observation_verified": obs_mode == "observed",
                    }
                )
        watermarks.append(
            {
                "cell_id": cid,
                "producer_id": "bot-worker-1",
                "stream_id": f"stream-{cid}",
                "last_seq": ev_seq,
            }
        )

    if include_not_run:
        scenarios.append(
            {
                "schema_version": 1,
                "experiment_id": exp_id,
                "cell_id": "cell-03",
                "scenario_id": "sc-01",
                "question_id": "q-001",
                "replicate_id": "rep-1",
                "arm_id": "arm-a",
                "input_source_stratum": "none",
                "execution_mode": "controlled_experiment",
                "entry_mode": "direct_agent",
                "initial_goal_id": "goal-01",
                "initial_goal_digest": SHA_A,
                "script_digest": None,
                "budget_policy": bp,
                "progress_state": "not_run",
                "terminal_status": None,
                "stop_or_unrun_reason": "paused_before_start",
                "usage": u_zero,
                "budget_violation": False,
                "shared_evidence_refs": [],
            }
        )
        zero_cells.append("cell-03")

    scenarios.sort(key=c5_digests.scenario_sort_key)
    turns.sort(key=c5_digests.turn_sort_key)
    runs.sort(key=c5_digests.run_sort_key)
    stages.sort(key=c5_digests.stage_sort_key)
    work_units.sort(key=c5_digests.work_unit_sort_key)
    attempts.sort(key=c5_digests.attempt_sort_key)
    events.sort(key=c5_digests.event_sort_key)
    watermarks.sort(
        key=lambda w: (w["cell_id"], w["producer_id"], w["stream_id"])
    )

    witness: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "batch_id": "batch-01",
        "observation_id": "obs-01",
        "executor_repo": "bot",
        "witness_ref": "wit-01",
        "custodian_id": "egress-custodian-01",
        "source_origin": "independent_egress_custodian",
        "self_signed": False,
        "derived_from_exporter": False,
        "revoked": False,
        "issued_ts": "2026-12-20T10:05:00.000Z",
        "expires_ts": "2026-12-21T10:05:00.000Z",
        "cutoff_ts": "2026-12-20T10:05:00.000Z",
        "stream_directory": watermarks,
        "observed_dispatches": sorted(obs_disps),
        "zero_call_cells": sorted(zero_cells),
        "sends": [
            {
                "dispatch_id": a["dispatch_id"],
                "cell_id": a["cell_id"],
                "run_id": a["run_id"],
                "turn_id": a["turn_id"],
                "turn_seq": a["turn_seq"],
                "call_id": a["call_id"],
                "attempt_no": a["attempt_no"],
                "call_category": a["call_category"],
                "counts_against_tool_budget": a["counts_against_tool_budget"],
                "dispatch_confirmation": a["dispatch_confirmation"],
                "outcome": a["outcome"],
                "request_digest": a["request_digest"],
                "response_digest": a["response_digest"],
            }
            for a in attempts
        ],
    }
    wit_sha = audit_common.canonical_json_digest(witness)
    if witness_tamper:
        witness["self_signed"] = True

    tables = {
        "scenarios.jsonl": scenarios,
        "turns.jsonl": turns,
        "runs.jsonl": runs,
        "stages.jsonl": stages,
        "work_units.jsonl": work_units,
        "attempts.jsonl": attempts,
        "events.jsonl": events,
    }
    files_meta = []
    for fname in c5_reader.PACK_JSONL_FILES:
        raw_b = c5_digests.canonical_jsonl_bytes(tables[fname])
        files_meta.append(
            {
                "path": fname,
                "row_count": len(tables[fname]),
                "byte_length": len(raw_b),
                "sha256": audit_common.sha256_bytes(raw_b),
            }
        )
    cids = [s["cell_id"] for s in scenarios]
    manifest = {
        "schema_version": 1,
        "contract_name": "bot-run-config",
        "contract_manifest_sha256": SHA_E,
        "producer_commit": commit,
        "experiment_id": exp_id,
        "executor_repo": "bot",
        "plan_digest": SHA_F,
        "projection_digest": SHA_D,
        "observation_id": "obs-01",
        "batch_id": "batch-01",
        "batch_revision": 1,
        "prior_manifest_sha256": None,
        "prior_observation_manifest_sha256": None,
        "revision_reason": None,
        "revision_evidence_refs": [],
        "changed_cell_ids": [],
        "cutoff_ts": "2026-12-20T10:05:00.000Z",
        "exported_ts": "2026-12-20T10:06:00.000Z",
        "witness_ref": "wit-01",
        "witness_manifest_sha256": wit_sha,
        "stream_watermarks": watermarks,
        "assigned_cell_set_digest": c5_digests.assigned_cell_set_digest(cids),
        "assigned_cell_count": len(cids),
        "files": files_meta,
    }
    raw_man_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(manifest) + b"\n"
    )
    pack = c5_reader.Pack(
        manifest=c5_audit.freeze_value(manifest),
        scenarios=c5_audit.freeze_value(scenarios),
        turns=c5_audit.freeze_value(turns),
        runs=c5_audit.freeze_value(runs),
        stages=c5_audit.freeze_value(stages),
        work_units=c5_audit.freeze_value(work_units),
        attempts=c5_audit.freeze_value(attempts),
        events=c5_audit.freeze_value(events),
        raw_manifest_sha256=raw_man_sha,
    )
    audit = c5_audit.audit_batch(pack, witness, tuple(attestations))
    return pack, audit


def test_b1_b2_real_pack_and_real_audit_integration() -> None:
    spec = _make_spec(
        comparison_id="cmp-real-audit",
        target_factor="model",
        evidence_mode="none",
        expected_direction="base_to_post_trained",
    )

    # (a) Real observed Pack + real c5_audit.Audit -> eligible & real_eligible
    pack_obs, audit_obs = _build_real_pack_and_audit(obs_mode="observed")
    left_o = c5_eligibility.extract_cell_facts(
        pack_obs, "cell-01", audit=audit_obs
    )
    right_o = c5_eligibility.extract_cell_facts(
        pack_obs, "cell-02", audit=audit_obs
    )
    assert left_o["output_version"] == "rev-1"
    res_obs = c5_eligibility.compare_facts(spec, left_o, right_o)
    assert res_obs.eligible is True
    assert res_obs.real_eligible is True
    assert res_obs.real_admitted_count == 1
    assert res_obs.factors == ("model",)

    # (b) Real synthetic Pack + real Audit (admitted=False, synthetic_only)
    pack_syn, audit_syn = _build_real_pack_and_audit(obs_mode="synthetic")
    left_s = c5_eligibility.extract_cell_facts(
        pack_syn, "cell-01", audit=audit_syn
    )
    right_s = c5_eligibility.extract_cell_facts(
        pack_syn, "cell-02", audit=audit_syn
    )
    res_syn = c5_eligibility.compare_facts(spec, left_s, right_s)
    assert res_syn.eligible is True
    assert res_syn.real_eligible is False
    assert res_syn.real_admitted_count == 0
    assert "synthetic_observation" in res_syn.real_exclusion_codes

    # (c) Cross-pack / mismatched Audit rejected fail-closed
    with pytest.raises(c5_eligibility.EligibilityError) as e_mis:
        c5_eligibility.extract_cell_facts(pack_obs, "cell-01", audit=audit_syn)
    assert e_mis.value.code == "audit_pack_mismatch"
    assert e_mis.value.__cause__ is None

    # (d) Invalid non-Audit passed to audit= rejected
    with pytest.raises(c5_eligibility.EligibilityError) as e_bad_aud:
        c5_eligibility.extract_cell_facts(
            pack_obs, "cell-01", audit={"admitted": True}
        )
    assert e_bad_aud.value.code == "invalid_format"

    # (e) Tampered witness -> audit.witness_verified=False -> ineligible
    pack_w, audit_w = _build_real_pack_and_audit(
        obs_mode="observed", witness_tamper=True
    )
    res_w = c5_eligibility.compare_facts(
        spec,
        c5_eligibility.extract_cell_facts(pack_w, "cell-01", audit=audit_w),
        c5_eligibility.extract_cell_facts(pack_w, "cell-02", audit=audit_w),
    )
    assert not res_w.eligible and not res_w.real_eligible
    assert "witness_unverified" in res_w.exclusion_codes

    # (f) not_run cell has no run -> honest unknown/None (never ":rNone")
    pack_nr, audit_nr = _build_real_pack_and_audit(
        obs_mode="observed", include_not_run=True
    )
    nr_fact = c5_eligibility.extract_cell_facts(
        pack_nr, "cell-03", audit=audit_nr
    )
    assert nr_fact["output_version"] is None
    assert nr_fact["evidence_mode"] == "unknown"
    assert nr_fact["randomness_protocol"] == "unknown"

    # (g) Multi-turn pack: turn-1 unverified deployment NOT masked by turn-2
    pack_mt, audit_mt = _build_real_pack_and_audit(
        obs_mode="observed", multi_turn=True, turn1_bad_dep=True
    )
    mt_spec = _make_spec(
        comparison_id="cmp-mt-pack",
        comparison_unit="multi_turn",
        target_factor="model",
        evidence_mode="none",
    )
    res_mt = c5_eligibility.compare_facts(
        mt_spec,
        c5_eligibility.extract_cell_facts(
            pack_mt, "cell-01", audit=audit_mt,
            info_supply_rules_digest=SHA_E,
        ),
        c5_eligibility.extract_cell_facts(
            pack_mt, "cell-02", audit=audit_mt,
            info_supply_rules_digest=SHA_E,
        ),
    )
    assert not res_mt.eligible
    assert "unverified_deployment" in res_mt.exclusion_codes

    # (h) Multi-attempt conflict & echo_only seed in attempt 1 NOT hidden
    pack_ma, audit_ma = _build_real_pack_and_audit(
        obs_mode="observed", multi_attempt_conflict=True
    )
    res_ma = c5_eligibility.compare_facts(
        spec,
        c5_eligibility.extract_cell_facts(pack_ma, "cell-01", audit=audit_ma),
        c5_eligibility.extract_cell_facts(pack_ma, "cell-02", audit=audit_ma),
    )
    assert not res_ma.eligible
    assert "seed_unverified" in res_ma.exclusion_codes
    assert "inconsistent_role_attempts" in res_ma.exclusion_codes

    # (i) Legal stage re-entry (stage_entry_seq=1,2) accepted cleanly
    pack_re, audit_re = _build_real_pack_and_audit(
        obs_mode="observed", reentry=True
    )
    res_re = c5_eligibility.compare_facts(
        spec,
        c5_eligibility.extract_cell_facts(pack_re, "cell-01", audit=audit_re),
        c5_eligibility.extract_cell_facts(pack_re, "cell-02", audit=audit_re),
    )
    assert res_re.eligible and res_re.real_eligible

    # (j) Pure cache_hit role (no attempts) preserved as hit_only
    pack_ho, audit_ho = _build_real_pack_and_audit(
        obs_mode="observed", hit_only_role=True
    )
    ho_fact = c5_eligibility.extract_cell_facts(
        pack_ho, "cell-02", audit=audit_ho
    )
    ho_roles = {r["role_key"]: r for r in ho_fact["stages"][0]["roles"]}
    assert "cached_helper" in ho_roles
    assert ho_roles["cached_helper"]["execution_source"] == "hit_only"

    # (k) Out-of-scope dispatched route detected from real TurnRecordV1
    pack_rt, audit_rt = _build_real_pack_and_audit(
        obs_mode="observed", oos_route=True
    )
    rt_fact = c5_eligibility.extract_cell_facts(
        pack_rt, "cell-02", audit=audit_rt
    )
    assert rt_fact["routing"]["out_of_scope_dispatched"] is True
    rt_spec = _make_spec(
        comparison_id="cmp-rt-pack",
        target_factor="routing",
        comparison_family="routing_diagnostic",
        allowed_changed_fields=["bound_model", "deployment_verified_version"],
        expected_direction="diagnostic",
        evidence_mode="none",
        entry_mode="expert_auto",
    )
    res_rt = c5_eligibility.compare_facts(
        rt_spec,
        c5_eligibility.extract_cell_facts(pack_rt, "cell-01", audit=audit_rt),
        rt_fact,
    )
    assert not res_rt.eligible
    assert "unauthorized_tool_dispatch" in res_rt.exclusion_codes


def test_b3_b4_partial_workflow_multi_role_and_role_swap_directions() -> None:
    # B3a: full_workflow with 2 stages where only stage 0 switched model
    spec_fw = _make_spec(
        comparison_id="cmp-b3-fw",
        target_factor="model",
        intervention_scope="full_workflow",
    )
    left_2s = _make_fact(
        cell_id="cb3-a",
        arm_id="arm-a",
        run_id="rb3-a",
        stages=[
            _make_stage(
                "plan", stage_order=0,
                cache_identity="c-a0", dedup_identity="d-a0",
            ),
            _make_stage(
                "generate", stage_order=1,
                cache_identity="c-a1", dedup_identity="d-a1",
            ),
        ],
    )
    right_half = _make_fact(
        cell_id="cb3-b",
        arm_id="arm-b",
        run_id="rb3-b",
        stages=[
            _make_stage(
                "plan", stage_order=0,
                cache_identity="c-b0", dedup_identity="d-b0",
                work_units=[
                    _make_unit(
                        "u-0", 0, bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
                roles=[
                    _make_role(
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
            ),
            _make_stage(
                "generate", stage_order=1,
                cache_identity="c-b1", dedup_identity="d-b1",
                work_units=[
                    _make_unit(
                        "u-0", 0, bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    )
                ],
                roles=[
                    _make_role(
                        bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    )
                ],
            ),
        ],
    )
    res_fw = c5_eligibility.compare_facts(spec_fw, left_2s, right_half)
    assert not res_fw.eligible and not res_fw.stage_eligible
    assert "partial_workflow_intervention" in res_fw.exclusion_codes

    # B3b: multi-role target stage where only 1 of 2 roles switched
    spec_mr = _make_spec(
        comparison_id="cmp-b3-mr",
        comparison_unit="local_stage",
        target_factor="model",
        intervention_scope="single_stage",
        target_stage_key="review",
        applicable_stages=["review"],
    )
    left_mr = _make_fact(
        cell_id="cmr-a",
        arm_id="arm-a",
        run_id="rmr-a",
        stages=[
            _make_stage(
                "review",
                cache_identity="cmr-ca",
                dedup_identity="cmr-da",
                work_units=[
                    {
                        **_make_unit("u-0", 0),
                        "role_models": {
                            "critic": "model-base",
                            "reviser": "model-base",
                        },
                        "role_deployments": {
                            "critic": "dep-base-r1",
                            "reviser": "dep-base-r1",
                        },
                    }
                ],
                roles=[
                    _make_role("critic", bound_model="model-base"),
                    _make_role("reviser", bound_model="model-base"),
                ],
            )
        ],
    )
    right_mr = copy.deepcopy(left_mr)
    right_mr["cell_id"] = "cmr-b"
    right_mr["arm_id"] = "arm-b"
    right_mr["run_id"] = "rmr-b"
    right_mr["isolation"]["cache_identity"] = "cmr-cb"
    right_mr["isolation"]["dedup_identity"] = "cmr-db"
    right_mr["stages"][0]["cache_identity"] = "cmr-cb"
    right_mr["stages"][0]["dedup_identity"] = "cmr-db"
    right_mr["stages"][0]["roles"][0]["bound_model"] = "model-sft"
    right_mr["stages"][0]["roles"][0][
        "deployment_verified_version"
    ] = "dep-sft-r1"
    right_mr["stages"][0]["work_units"][0]["role_models"][
        "critic"
    ] = "model-sft"
    right_mr["stages"][0]["work_units"][0]["role_deployments"][
        "critic"
    ] = "dep-sft-r1"
    res_mr = c5_eligibility.compare_facts(spec_mr, left_mr, right_mr)
    assert not res_mr.eligible and not res_mr.stage_eligible
    assert "partial_stage_intervention" in res_mr.exclusion_codes

    # B4: R10 role swap (base->sft & sft->base) caught under two_sided & l2r
    left_sw = copy.deepcopy(left_mr)
    left_sw["stages"][0]["roles"][1]["bound_model"] = "model-sft"
    left_sw["stages"][0]["roles"][1][
        "deployment_verified_version"
    ] = "dep-sft-r1"
    left_sw["stages"][0]["work_units"][0]["role_models"][
        "reviser"
    ] = "model-sft"
    left_sw["stages"][0]["work_units"][0]["role_deployments"][
        "reviser"
    ] = "dep-sft-r1"
    right_sw = copy.deepcopy(right_mr)
    for exp_dir in ("two_sided", "left_to_right"):
        sp = _make_spec(
            comparison_id=f"cmp-b4-{exp_dir}",
            comparison_unit="local_stage",
            target_factor="model",
            intervention_scope="single_stage",
            target_stage_key="review",
            applicable_stages=["review"],
            expected_direction=exp_dir,
        )
        res_sw = c5_eligibility.compare_facts(sp, left_sw, right_sw)
        assert not res_sw.eligible
        assert "role_swap_confound" in res_sw.exclusion_codes
        assert "conflicting_model_direction" in res_sw.exclusion_codes

    # MINOR 1: left_to_right rejects stage downgrade (sft -> base)
    sp_l2r = _make_spec(
        comparison_id="cmp-l2r-down", expected_direction="left_to_right"
    )
    res_down = c5_eligibility.compare_facts(
        sp_l2r,
        _make_fact(
            cell_id="cl2r-a", arm_id="arm-a", run_id="rl2r-a",
            bound_model="model-sft", deployment_verified_version="dep-sft-r1",
        ),
        _make_fact(
            cell_id="cl2r-b", arm_id="arm-b", run_id="rl2r-b",
            bound_model="model-base",
            deployment_verified_version="dep-base-r1",
        ),
    )
    assert not res_down.eligible
    assert "direction_mismatch" in res_down.exclusion_codes


def test_b5_b6_unverified_deployment_and_stage_unit_recovery_guards() -> None:
    spec = _make_spec(comparison_id="cmp-b5-b6")
    left = _make_fact(cell_id="cb5-a", arm_id="arm-a", run_id="rb5-a")

    # B5: omitted deployment_verified (None) or missing evidence digest fails
    r_no_ver = _make_fact(
        cell_id="cb5-b1", arm_id="arm-b", run_id="rb5-b1",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
        deployment_verified=None,
    )
    res_nv = c5_eligibility.compare_facts(spec, left, r_no_ver)
    assert not res_nv.eligible
    assert "unverified_deployment" in res_nv.exclusion_codes

    r_no_dig = _make_fact(
        cell_id="cb5-b2", arm_id="arm-b", run_id="rb5-b2",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
        deployment_evidence_digest=None,
    )
    res_nd = c5_eligibility.compare_facts(spec, left, r_no_dig)
    assert not res_nd.eligible
    assert "unverified_deployment" in res_nd.exclusion_codes

    # B6a: checkpoint_ref with recovered_from_same_run=False -> cross-run
    r_splice = _make_fact(
        cell_id="cb6-b1", arm_id="arm-b", run_id="rb6-b1",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
    )
    r_splice["stages"][0]["work_units"][0]["checkpoint_ref"] = "ckpt-foreign"
    r_splice["stages"][0]["work_units"][0]["recovered_from_same_run"] = False
    res_sp = c5_eligibility.compare_facts(spec, left, r_splice)
    assert not res_sp.eligible and not res_sp.stage_eligible
    assert "cross_run_recovery_splicing" in res_sp.exclusion_codes

    # B6b: unit omitting bound_model in a model stage -> unknown_unit_model
    r_nomod = _make_fact(
        cell_id="cb6-b2", arm_id="arm-b", run_id="rb6-b2",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
    )
    r_nomod["stages"][0]["work_units"][0]["bound_model"] = None
    res_nm = c5_eligibility.compare_facts(spec, left, r_nomod)
    assert not res_nm.eligible and not res_nm.stage_eligible
    assert "unknown_unit_model" in res_nm.exclusion_codes

    # B6c: duplicate work_unit_id or unit_index rejected by parser
    bad_dup_u = copy.deepcopy(left)
    bad_dup_u["stages"][0]["expected_unit_ids"] = ["u-0"]
    bad_dup_u["stages"][0]["work_units"].append(_make_unit("u-0", 1))
    with pytest.raises(c5_eligibility.EligibilityError) as e_du:
        c5_eligibility.compare_facts(spec, bad_dup_u, r_splice)
    assert e_du.value.code == "invalid_format"

    bad_dup_idx = copy.deepcopy(left)
    bad_dup_idx["stages"][0]["expected_unit_ids"] = ["u-0", "u-1"]
    bad_dup_idx["stages"][0]["work_units"].append(_make_unit("u-1", 0))
    with pytest.raises(c5_eligibility.EligibilityError) as e_di:
        c5_eligibility.compare_facts(spec, bad_dup_idx, r_splice)
    assert e_di.value.code == "invalid_format"


def test_b7_downstream_three_stage_chain_and_missing_guards() -> None:
    spec_dn = _make_spec(
        comparison_id="cmp-b7-dn",
        comparison_unit="downstream",
        target_factor="model",
        intervention_scope="single_stage",
        target_stage_key="critique",
        applicable_stages=["critique"],
    )
    # 1. Missing intervened stage on right -> no KeyError, clean exclusion
    left_1 = _make_fact(
        cell_id="cb7-a", arm_id="arm-a", run_id="rb7-a",
        stages=[
            _make_stage(
                "critique", stage_order=0, stage_output_digest=SHA_3,
                cache_identity="c7a0", dedup_identity="d7a0",
            ),
            _make_stage(
                "revise", stage_order=1, upstream_input_source="live_parent",
                stage_input_digest=SHA_3, stage_output_digest=SHA_4,
                consumed_upstream_stage_key="critique",
                consumed_upstream_output_digest=SHA_3,
                cache_identity="c7a1", dedup_identity="d7a1",
            ),
        ],
    )
    right_missing_crit = _make_fact(
        cell_id="cb7-b", arm_id="arm-b", run_id="rb7-b",
        stages=[
            _make_stage(
                "revise", stage_order=1, upstream_input_source="live_parent",
                stage_input_digest=SHA_3, stage_output_digest=SHA_4,
                consumed_upstream_stage_key="critique",
                consumed_upstream_output_digest=SHA_3,
                cache_identity="c7b1", dedup_identity="d7b1",
            ),
        ],
    )
    res_nokey = c5_eligibility.compare_facts(
        spec_dn, left_1, right_missing_crit
    )
    assert not res_nokey.eligible and not res_nokey.stage_eligible
    assert "intervention_not_reached" in res_nokey.exclusion_codes

    # 2. Three-stage chain critique(0) -> revise(1) -> summarize(2)
    left_3 = copy.deepcopy(left_1)
    left_3["stages"].append(
        _make_stage(
            "summarize", stage_order=2, upstream_input_source="live_parent",
            stage_input_digest=SHA_4, stage_output_digest=SHA_5,
            consumed_upstream_stage_key="revise",
            consumed_upstream_output_digest=SHA_4,
            cache_identity="c7a2", dedup_identity="d7a2",
        )
    )
    right_3 = _make_fact(
        cell_id="cb7-b3", arm_id="arm-b", run_id="rb7-b3",
        stages=[
            _make_stage(
                "critique", stage_order=0, stage_output_digest=SHA_6,
                cache_identity="c7b0", dedup_identity="d7b0",
                work_units=[
                    _make_unit(
                        "u-0", 0, bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
                roles=[
                    _make_role(
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
            ),
            _make_stage(
                "revise", stage_order=1, upstream_input_source="live_parent",
                stage_input_digest=SHA_6, stage_output_digest=SHA_7,
                consumed_upstream_stage_key="critique",
                consumed_upstream_output_digest=SHA_6,
                cache_identity="c7b1", dedup_identity="d7b1",
            ),
            _make_stage(
                "summarize", stage_order=2,
                upstream_input_source="live_parent",
                stage_input_digest=SHA_7, stage_output_digest=SHA_8,
                consumed_upstream_stage_key="revise",
                consumed_upstream_output_digest=SHA_7,
                cache_identity="c7b2", dedup_identity="d7b2",
            ),
        ],
    )
    res_3ok = c5_eligibility.compare_facts(spec_dn, left_3, right_3)
    assert res_3ok.stage_eligible and res_3ok.eligible

    # 3. No downstream stage at all -> downstream_stage_not_reached
    left_only_c = _make_fact(
        cell_id="cb7-ac", arm_id="arm-a", run_id="rb7-ac",
        stages=[left_1["stages"][0]],
    )
    right_only_c = _make_fact(
        cell_id="cb7-bc", arm_id="arm-b", run_id="rb7-bc",
        stages=[right_3["stages"][0]],
    )
    res_nodn = c5_eligibility.compare_facts(spec_dn, left_only_c, right_only_c)
    assert not res_nodn.stage_eligible and not res_nodn.eligible
    assert "downstream_stage_not_reached" in res_nodn.exclusion_codes

    # 4. Downstream live_parent missing consumed_upstream_output_digest -> fail
    right_3_missing = copy.deepcopy(right_3)
    right_3_missing["stages"][1]["consumed_upstream_output_digest"] = None
    res_miss_dig = c5_eligibility.compare_facts(
        spec_dn, left_3, right_3_missing
    )
    assert not res_miss_dig.stage_eligible and not res_miss_dig.eligible
    assert "downstream_not_consuming_upstream" in res_miss_dig.exclusion_codes


def test_b8_fail_closed_isolation_evidence_routing_and_data_chain() -> None:
    spec = _make_spec(comparison_id="cmp-b8")
    left = _make_fact(cell_id="cb8-a", arm_id="arm-a", run_id="rb8-a")
    right = _make_fact(
        cell_id="cb8-b", arm_id="arm-b", run_id="rb8-b",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
    )

    # 1. Both sides omit isolation in controlled_experiment -> unverified
    l_noiso, r_noiso = copy.deepcopy(left), copy.deepcopy(right)
    l_noiso["isolation"] = None
    r_noiso["isolation"] = None
    res_ni = c5_eligibility.compare_facts(spec, l_noiso, r_noiso)
    assert not res_ni.eligible
    assert "isolation_unverified" in res_ni.exclusion_codes

    # 2. matched_retrieval_autonomous: corpus_comparability_verified=None +
    #    swapped per-stage evidence_access_digest caught
    spec_au = _make_spec(
        comparison_id="cmp-b8-au",
        evidence_mode="matched_retrieval_autonomous",
    )
    l_au = _make_fact(
        cell_id="cb8-au-a", arm_id="arm-a", run_id="rb8-au-a",
        evidence_mode="matched_retrieval_autonomous",
        evidence_access_digest=SHA_1,
        corpus_comparability_verified=None,
        stages=[
            _make_stage(
                "s1", stage_order=0, evidence_access_digest=SHA_1,
                cache_identity="ca1", dedup_identity="da1",
            ),
            _make_stage(
                "s2", stage_order=1, evidence_access_digest=SHA_2,
                cache_identity="ca2", dedup_identity="da2",
            ),
        ],
    )
    r_au = _make_fact(
        cell_id="cb8-au-b", arm_id="arm-b", run_id="rb8-au-b",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
        evidence_mode="matched_retrieval_autonomous",
        evidence_access_digest=SHA_1,
        corpus_comparability_verified=True,
        stages=[
            _make_stage(
                "s1", stage_order=0, evidence_access_digest=SHA_2,
                cache_identity="cb1", dedup_identity="db1",
                work_units=[
                    _make_unit(
                        "u-0", 0, bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
                roles=[
                    _make_role(
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
            ),
            _make_stage(
                "s2", stage_order=1, evidence_access_digest=SHA_1,
                cache_identity="cb2", dedup_identity="db2",
                work_units=[
                    _make_unit(
                        "u-0", 0, bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
                roles=[
                    _make_role(
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
            ),
        ],
    )
    res_au = c5_eligibility.compare_facts(spec_au, l_au, r_au)
    assert not res_au.eligible
    assert "corpus_comparability_unverified" in res_au.exclusion_codes
    assert "evidence_access_mismatch" in res_au.exclusion_codes

    # 3. fixed_evidence with truncation_boundary=None, retrieval category,
    #    and single-side stage evidence_digest=None
    l_fx, r_fx = copy.deepcopy(left), copy.deepcopy(right)
    l_fx["truncation_boundary_digest"] = None
    r_fx["truncation_boundary_digest"] = None
    r_fx["stages"][0]["evidence_digest"] = None
    r_fx["stages"][0]["roles"].append(
        _make_role(
            "ret", call_category="retrieval", bound_model=None,
            deployment_verified_version=None, deployment_evidence_digest=None,
            deployment_verified=None, seed_sent=None,
            seed_verification="not_applicable", retrieval_mode="fixed",
        )
    )
    res_fx = c5_eligibility.compare_facts(spec, l_fx, r_fx)
    assert not res_fx.eligible
    assert {
        "truncation_boundary_unverified",
        "live_retrieval_in_fixed_evidence",
        "stage_evidence_digest_mismatch",
    } <= set(res_fx.exclusion_codes)

    # 4. Chat none mode with injected evidence_snapshot rejected
    spec_ch = _make_spec(comparison_id="cmp-b8-ch", evidence_mode="none")
    l_ch = _make_fact(
        cell_id="cb8-ca", arm_id="arm-a", run_id="rb8-ca",
        evidence_mode="none",
    )
    r_ch = _make_fact(
        cell_id="cb8-cb", arm_id="arm-b", run_id="rb8-cb",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
        evidence_mode="none",
    )
    r_ch["evidence_snapshot"] = SHA_8
    res_ch = c5_eligibility.compare_facts(spec_ch, l_ch, r_ch)
    assert not res_ch.eligible
    assert "unexpected_evidence_in_none_mode" in res_ch.exclusion_codes

    # 5. Routing dispatched=True with out-of-scope agent & omitted flag -> fail
    spec_rt = _make_spec(
        comparison_id="cmp-b8-rt",
        target_factor="routing",
        comparison_family="routing_diagnostic",
        allowed_changed_fields=["bound_model", "deployment_verified_version"],
        expected_direction="diagnostic",
        entry_mode="expert_auto",
    )
    l_rt = _make_fact(
        cell_id="cb8-ra", arm_id="arm-a", run_id="rb8-ra",
        entry_mode="expert_auto",
        routing={
            "candidate_set_digest": SHA_1, "candidate_count": 10,
            "selected_agent": "chat", "params_valid": True, "dispatched": True,
        },
    )
    r_rt = _make_fact(
        cell_id="cb8-rb", arm_id="arm-b", run_id="rb8-rb",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
        entry_mode="expert_auto",
        routing={
            "candidate_set_digest": SHA_1, "candidate_count": 10,
            "selected_agent": "rogue_tool", "params_valid": True,
            "dispatched": True,
        },
    )
    res_rt = c5_eligibility.compare_facts(spec_rt, l_rt, r_rt)
    assert not res_rt.eligible
    assert "unauthorized_tool_dispatch" in res_rt.exclusion_codes

    # 6. Data chain full_result_verified=None -> fail-closed
    l_dc, r_dc = copy.deepcopy(left), copy.deepcopy(right)
    l_dc["data_chain"] = {
        "input_variant": "original", "service_version": "s1",
        "data_snapshot_version": "d1", "full_result_verified": None,
    }
    r_dc["data_chain"] = {
        "input_variant": "original", "service_version": "s1",
        "data_snapshot_version": "d1", "full_result_verified": True,
    }
    res_dc = c5_eligibility.compare_facts(spec, l_dc, r_dc)
    assert not res_dc.eligible
    assert "data_result_truncated_or_unverified" in res_dc.exclusion_codes


def test_b9_b10_multiturn_r04_and_allowed_changed_fields_contract() -> None:
    # B9a: R04 supplement_count > 0 with empty approval_supplements rejected
    spec_st = _make_spec(comparison_id="cmp-b9-r04")
    left_r04 = _make_fact(
        cell_id="cb9-a", arm_id="arm-a", run_id="rb9-a",
        turns=[
            _make_turn(
                1, supplement_count=1, latest_input_digest=SHA_9,
                approval_supplements=[],
            )
        ],
    )
    right_r04 = _make_fact(
        cell_id="cb9-b", arm_id="arm-b", run_id="rb9-b",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
    )
    with pytest.raises(c5_eligibility.EligibilityError) as e_r04:
        c5_eligibility.compare_facts(spec_st, left_r04, right_r04)
    assert e_r04.value.code == "invalid_format"

    # B9b: multi_turn missing info_supply_rules_digest & empty turns -> fail
    spec_mt = _make_spec(
        comparison_id="cmp-b9-mt", comparison_unit="multi_turn"
    )
    l_mt = _make_fact(
        cell_id="cb9-ma", arm_id="arm-a", run_id="rb9-ma",
        script_digest=SHA_D, info_supply_rules_digest=None, turns=[],
    )
    r_mt = _make_fact(
        cell_id="cb9-mb", arm_id="arm-b", run_id="rb9-mb",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
        script_digest=SHA_D, info_supply_rules_digest=None, turns=[],
    )
    res_mt = c5_eligibility.compare_facts(spec_mt, l_mt, r_mt)
    assert not res_mt.goal_comparable and not res_mt.turn_comparable
    assert not res_mt.eligible
    assert {
        "missing_info_supply_rules_digest",
        "missing_turns",
    } <= set(res_mt.exclusion_codes)

    # B9c: different question_id -> source_locked False -> goal/turn False
    l_q = _make_fact(
        cell_id="cb9-qa", arm_id="arm-a", run_id="rb9-qa", question_id="q-1"
    )
    r_q = _make_fact(
        cell_id="cb9-qb", arm_id="arm-b", run_id="rb9-qb", question_id="q-2",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
    )
    res_q = c5_eligibility.compare_facts(spec_st, l_q, r_q)
    assert not res_q.goal_comparable and not res_q.turn_comparable

    # B10a: stage_intervention targeting prompt_digest only (model locked!)
    spec_si = _make_spec(
        comparison_id="cmp-b10-si",
        comparison_unit="local_stage",
        target_factor="stage_intervention",
        intervention_scope="single_stage",
        target_stage_key="generate",
        applicable_stages=["generate"],
        allowed_changed_fields=["prompt_digest"],
    )
    l_si = _make_fact(cell_id="cb10-a", arm_id="arm-a", run_id="rb10-a")
    r_si = _make_fact(cell_id="cb10-b", arm_id="arm-b", run_id="rb10-b")
    r_si["stages"][0]["prompt_digest"] = SHA_F
    res_si = c5_eligibility.compare_facts(spec_si, l_si, r_si)
    assert res_si.eligible and res_si.factors == ("prompt_template",)

    # B10b: workflow with allowed_changed_fields=["workflow_version"] rejects
    # undeclared prompt_digest change
    spec_wf_narrow = _make_spec(
        comparison_id="cmp-b10-wf",
        target_factor="workflow",
        comparison_family="workflow_bundle",
        allowed_changed_fields=["workflow_version"],
    )
    r_wfn = _make_fact(
        cell_id="cb10-wb", arm_id="arm-b", run_id="rb10-wb",
        workflow_version="wf-2.0",
    )
    r_wfn["stages"][0]["prompt_digest"] = SHA_F
    res_wfn = c5_eligibility.compare_facts(spec_wf_narrow, l_si, r_wfn)
    assert not res_wfn.eligible
    assert "prompt_template_changed" in res_wfn.exclusion_codes


def test_m1_to_m5_and_minor_edge_cases() -> None:
    # M1: stage rerank policy is None, role has policy="off", effective="on"
    spec_m1 = _make_spec(
        comparison_id="cmp-m1", evidence_mode="matched_retrieval_autonomous"
    )
    l_m1 = _make_fact(
        cell_id="cm1-a", arm_id="arm-a", run_id="rm1-a",
        evidence_mode="matched_retrieval_autonomous",
        evidence_access_digest=SHA_1, corpus_comparability_verified=True,
        stages=[
            _make_stage(
                "gen", cache_identity="cm1-ca", dedup_identity="cm1-da",
                evidence_access_digest=SHA_1, external_rerank_policy=None,
                roles=[
                    _make_role(
                        "generator", bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                        retrieval_mode="hybrid", retrieval_scope_digest=SHA_1,
                        external_rerank=_rerank_state(
                            applicable=True, policy="off",
                            raw_status="applied", effective="enabled",
                        ),
                    )
                ],
            )
        ],
    )
    r_m1 = copy.deepcopy(l_m1)
    r_m1["cell_id"] = "cm1-b"
    r_m1["arm_id"] = "arm-b"
    r_m1["run_id"] = "rm1-b"
    r_m1["isolation"]["cache_identity"] = "cm1-cb"
    r_m1["isolation"]["dedup_identity"] = "cm1-db"
    r_m1["stages"][0]["cache_identity"] = "cm1-cb"
    r_m1["stages"][0]["dedup_identity"] = "cm1-db"
    r_m1["stages"][0]["work_units"][0]["bound_model"] = "model-sft"
    r_m1["stages"][0]["work_units"][0][
        "deployment_verified_version"
    ] = "dep-sft-r1"
    r_m1["stages"][0]["roles"][0]["bound_model"] = "model-sft"
    r_m1["stages"][0]["roles"][0][
        "deployment_verified_version"
    ] = "dep-sft-r1"
    res_m1 = c5_eligibility.compare_facts(spec_m1, l_m1, r_m1)
    assert not res_m1.eligible
    assert "rerank_off_executed" in res_m1.exclusion_codes

    # M2: seed_sent != seed_requested detected
    spec_m2 = _make_spec(comparison_id="cmp-m2")
    l_m2 = _make_fact(cell_id="cm2-a", arm_id="arm-a", run_id="rm2-a")
    r_m2 = _make_fact(
        cell_id="cm2-b", arm_id="arm-b", run_id="rm2-b",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
    )
    r_m2["stages"][0]["roles"][0]["seed_sent"] = 999
    res_m2 = c5_eligibility.compare_facts(spec_m2, l_m2, r_m2)
    assert not res_m2.eligible
    assert "seed_sent_mismatch" in res_m2.exclusion_codes

    # M3: optional stage missing on left, present with bad dep on right
    spec_m3 = _make_spec(
        comparison_id="cmp-m3", comparison_unit="multi_turn",
        optional_stages=["opt_s"],
    )
    l_m3 = _make_fact(
        cell_id="cm3-a", arm_id="arm-a", run_id="rm3-a",
        script_digest=SHA_D, info_supply_rules_digest=SHA_E,
    )
    r_m3 = _make_fact(
        cell_id="cm3-b", arm_id="arm-b", run_id="rm3-b",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
        script_digest=SHA_D, info_supply_rules_digest=SHA_E,
    )
    r_m3["stages"].append(
        _make_stage(
            "opt_s", stage_order=1, cache_identity="c3-o",
            dedup_identity="d3-o",
            roles=[
                _make_role(
                    "helper", bound_model="model-sft",
                    deployment_verified_version=None,
                    deployment_verified=False,
                )
            ],
        )
    )
    res_m3 = c5_eligibility.compare_facts(spec_m3, l_m3, r_m3)
    assert not res_m3.eligible
    assert "unverified_deployment" in res_m3.exclusion_codes

    # M4: target stage not_reached on left STILL audits reached right
    spec_m4 = _make_spec(
        comparison_id="cmp-m4", comparison_unit="local_stage",
        target_stage_key="generate", applicable_stages=["generate"],
    )
    l_m4 = _make_fact(
        cell_id="cm4-a", arm_id="arm-a", run_id="rm4-a",
        stages=[
            _make_stage(
                "generate", stage_status="not_reached",
                stage_output_digest=None, work_units=[], expected_unit_ids=[],
                aggregation_status="not_applicable", roles=[],
            )
        ],
    )
    r_m4 = _make_fact(
        cell_id="cm4-b", arm_id="arm-b", run_id="rm4-b",
        bound_model="model-sft", deployment_verified_version=None,
        deployment_verified=False,
    )
    res_m4 = c5_eligibility.compare_facts(spec_m4, l_m4, r_m4)
    assert {
        "intervention_not_reached",
        "unverified_deployment",
    } <= set(res_m4.exclusion_codes)

    # M5: verify_eligibility_integrity rejects bool-as-int in mapping snapshot
    ok_res = c5_eligibility.compare_facts(spec_m2, l_m2, _make_fact(
        cell_id="cm5-b", arm_id="arm-b", run_id="rm5-b",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
    ))
    snap = ok_res.to_dict()
    snap["schema_version"] = True
    snap["eligibility_digest"] = audit_common.canonical_json_digest(
        {k: v for k, v in snap.items() if k != "eligibility_digest"}
    )
    with pytest.raises(c5_eligibility.EligibilityError) as e_m5:
        c5_eligibility.verify_eligibility_integrity(snap)
    assert e_m5.value.code == "invalid_format"

    # MINOR 2: expanded forbidden keys rejected even when deeply nested
    nested_forbid = copy.deepcopy(l_m2)
    nested_forbid["stages"][0]["gold_sql"] = "SELECT 1"
    with pytest.raises(c5_eligibility.EligibilityError) as e_nf:
        c5_eligibility.compare_facts(spec_m2, nested_forbid, r_m2)
    assert e_nf.value.code == "forbidden_scoring_field"

    # MINOR 3: turn 1 with prior_turn_id != None rejected
    bad_pt = copy.deepcopy(l_m2)
    bad_pt["turns"][0]["prior_turn_id"] = "turn-0"
    with pytest.raises(c5_eligibility.EligibilityError) as e_pt:
        c5_eligibility.compare_facts(spec_m2, bad_pt, r_m2)
    assert e_pt.value.code == "invalid_format"

    # MINOR 4: extract_cell_facts rejects bare str for ordered_evidence_digests
    pack_min, _ = _build_real_pack_and_audit(obs_mode="synthetic")
    with pytest.raises(c5_eligibility.EligibilityError) as e_str:
        c5_eligibility.extract_cell_facts(
            pack_min, "cell-01", ordered_evidence_digests=SHA_1
        )
    assert e_str.value.code == "invalid_format"

    # MINOR 5: cyclic container & unpaired surrogate rejected fail-closed
    cyc: dict[str, Any] = copy.deepcopy(l_m2)
    cyc["stages"].append(cyc)
    with pytest.raises(c5_eligibility.EligibilityError) as e_cyc:
        c5_eligibility.compare_facts(spec_m2, cyc, r_m2)
    assert e_cyc.value.code == "invalid_format"

    surr = copy.deepcopy(l_m2)
    surr["cell_id"] = "bad-\ud800"
    with pytest.raises(c5_eligibility.EligibilityError) as e_sur:
        c5_eligibility.compare_facts(spec_m2, surr, r_m2)
    assert e_sur.value.code == "invalid_format"

    # M4b: retrieval_mode unchanged alongside unrelated unknown_fact STILL
    # reports no_observed_change
    spec_ret_u = _make_spec(
        comparison_id="cmp-m4-ret",
        target_factor="retrieval_mode",
        allowed_changed_fields=["retrieval_mode", "retrieval_policy"],
        evidence_mode="matched_retrieval_autonomous",
    )
    l_ru = _make_fact(
        cell_id="cru-a", arm_id="arm-a", run_id="rru-a",
        evidence_mode="matched_retrieval_autonomous",
        evidence_access_digest=SHA_1, corpus_comparability_verified=True,
        budget_status="unverified",
        stages=[
            _make_stage(
                "ret", cache_identity="cru-ca", dedup_identity="cru-da",
                evidence_access_digest=SHA_1, retrieval_policy="hybrid-10",
                roles=[
                    _make_role(
                        "generator", bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                        retrieval_mode="hybrid", retrieval_scope_digest=SHA_1,
                    )
                ],
            )
        ],
    )
    r_ru = copy.deepcopy(l_ru)
    r_ru["cell_id"] = "cru-b"
    r_ru["arm_id"] = "arm-b"
    r_ru["run_id"] = "rru-b"
    r_ru["isolation"]["cache_identity"] = "cru-cb"
    r_ru["isolation"]["dedup_identity"] = "cru-db"
    r_ru["stages"][0]["cache_identity"] = "cru-cb"
    r_ru["stages"][0]["dedup_identity"] = "cru-db"
    res_ru = c5_eligibility.compare_facts(spec_ret_u, l_ru, r_ru)
    assert "no_observed_change" in res_ru.exclusion_codes
    assert "budget_unverified" in res_ru.exclusion_codes

    # M4c: model direction with 1st pair unknown + 2nd pair cross-family
    # reports BOTH unknown_model_lineage AND cross_family_not_post_training
    spec_pt2 = _make_spec(
        comparison_id="cmp-m4-pt2",
        expected_direction="base_to_post_trained",
        non_target_constraints=["same_base_model", "same_model_family"],
    )
    l_pt2 = _make_fact(
        cell_id="cpt-a", arm_id="arm-a", run_id="rpt-a",
        stages=[
            _make_stage(
                "s1", stage_order=0, cache_identity="cpa0",
                dedup_identity="dpa0",
                work_units=[
                    _make_unit(
                        "u0", 0, bound_model="model-unlisted",
                        deployment_verified_version="dep-unk-1",
                    )
                ],
                roles=[
                    _make_role(
                        bound_model="model-unlisted",
                        deployment_verified_version="dep-unk-1",
                    )
                ],
            ),
            _make_stage(
                "s2", stage_order=1, cache_identity="cpa1",
                dedup_identity="dpa1",
                work_units=[
                    _make_unit(
                        "u0", 0, bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    )
                ],
                roles=[
                    _make_role(
                        bound_model="model-base",
                        deployment_verified_version="dep-base-r1",
                    )
                ],
            ),
        ],
    )
    r_pt2 = _make_fact(
        cell_id="cpt-b", arm_id="arm-b", run_id="rpt-b",
        stages=[
            _make_stage(
                "s1", stage_order=0, cache_identity="cpb0",
                dedup_identity="dpb0",
                work_units=[
                    _make_unit(
                        "u0", 0, bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
                roles=[
                    _make_role(
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    )
                ],
            ),
            _make_stage(
                "s2", stage_order=1, cache_identity="cpb1",
                dedup_identity="dpb1",
                work_units=[
                    _make_unit(
                        "u0", 0, bound_model="model-other-fam",
                        deployment_verified_version="dep-llama-r1",
                    )
                ],
                roles=[
                    _make_role(
                        bound_model="model-other-fam",
                        deployment_verified_version="dep-llama-r1",
                    )
                ],
            ),
        ],
    )
    res_pt2 = c5_eligibility.compare_facts(spec_pt2, l_pt2, r_pt2)
    assert {
        "unknown_model_lineage",
        "cross_family_not_post_training",
    } <= set(res_pt2.exclusion_codes)

    # B10c: routing with workflow_profile/workflow_version allowed
    spec_rt_wf = _make_spec(
        comparison_id="cmp-b10-rtwf",
        target_factor="routing",
        comparison_family="routing_diagnostic",
        allowed_changed_fields=["workflow_profile", "workflow_version"],
        expected_direction="diagnostic",
        entry_mode="expert_auto",
    )
    l_rwf = _make_fact(
        cell_id="crw-a", arm_id="arm-a", run_id="rrw-a",
        entry_mode="expert_auto",
        routing={
            "candidate_set_digest": SHA_1, "candidate_count": 10,
            "selected_agent": "chat", "params_valid": True, "dispatched": True,
        },
    )
    r_rwf = _make_fact(
        cell_id="crw-b", arm_id="arm-b", run_id="rrw-b",
        entry_mode="expert_auto",
        workflow_profile="wf-router-v2", workflow_version="wf-2.0",
        routing={
            "candidate_set_digest": SHA_1, "candidate_count": 10,
            "selected_agent": "knowledge", "params_valid": True,
            "dispatched": True,
        },
    )
    assert c5_eligibility.compare_facts(spec_rt_wf, l_rwf, r_rwf).eligible

    # M2b: right is seed_controlled (missing seed_sent) while left is
    # natural_random -> right side's seed is STILL audited!
    l_nat = _make_fact(
        cell_id="cnat-a", arm_id="arm-a", run_id="rnat-a",
        randomness_protocol="natural_random", seed_requested=None,
    )
    r_sc = _make_fact(
        cell_id="cnat-b", arm_id="arm-b", run_id="rnat-b",
        bound_model="model-sft", deployment_verified_version="dep-sft-r1",
        randomness_protocol="seed_controlled", seed_requested=101,
    )
    r_sc["stages"][0]["roles"][0]["seed_sent"] = None
    r_sc["stages"][0]["roles"][0]["seed_verification"] = "unverified"
    res_nat = c5_eligibility.compare_facts(spec_m2, l_nat, r_sc)
    assert {
        "randomness_protocol_mismatch",
        "seed_unverified",
    } <= set(res_nat.exclusion_codes)

    # B6d: multi-role stage unit role_models mismatching stage role -> partial
    spec_mr2 = _make_spec(
        comparison_id="cmp-b6-mr",
        comparison_unit="local_stage",
        target_factor="model",
        intervention_scope="single_stage",
        target_stage_key="review",
        applicable_stages=["review"],
    )
    l_mr2 = _make_fact(
        cell_id="cmr2-a", arm_id="arm-a", run_id="rmr2-a",
        stages=[
            _make_stage(
                "review", cache_identity="c-mr2a", dedup_identity="d-mr2a",
                work_units=[
                    {
                        **_make_unit("u-0", 0),
                        "role_models": {
                            "critic": "model-base", "reviser": "model-base",
                        },
                        "role_deployments": {
                            "critic": "dep-base-r1", "reviser": "dep-base-r1",
                        },
                    }
                ],
                roles=[
                    _make_role("critic", bound_model="model-base"),
                    _make_role("reviser", bound_model="model-base"),
                ],
            )
        ],
    )
    r_mr2 = copy.deepcopy(l_mr2)
    r_mr2["cell_id"] = "cmr2-b"
    r_mr2["arm_id"] = "arm-b"
    r_mr2["run_id"] = "rmr2-b"
    r_mr2["isolation"]["cache_identity"] = "c-mr2b"
    r_mr2["isolation"]["dedup_identity"] = "d-mr2b"
    r_mr2["stages"][0]["cache_identity"] = "c-mr2b"
    r_mr2["stages"][0]["dedup_identity"] = "d-mr2b"
    for rl in r_mr2["stages"][0]["roles"]:
        rl["bound_model"] = "model-sft"
        rl["deployment_verified_version"] = "dep-sft-r1"
    # Unit still reports reviser ran model-base!
    r_mr2["stages"][0]["work_units"][0]["role_models"]["critic"] = "model-sft"
    r_mr2["stages"][0]["work_units"][0]["role_deployments"][
        "critic"
    ] = "dep-sft-r1"
    res_mr2 = c5_eligibility.compare_facts(spec_mr2, l_mr2, r_mr2)
    assert not res_mr2.stage_eligible and not res_mr2.eligible
    assert "partial_stage_intervention" in res_mr2.exclusion_codes


def _build_r2_retry_and_replay_pack(
    *,
    prior_obs_mode: str = "observed",
    paused_with_supp: bool = False,
    attempt_conflict_field: str | None = None,
) -> tuple[c5_reader.Pack, c5_audit.Audit]:
    """Build valid Pack+Audit for R2-B1 (retry/replay/paused) & R2-M3."""
    exp_id = EXP_ID
    commit = "1" * 40
    bp = _budget_policy()
    u_mod = {
        "tool_attempts_charged": 0,
        "tool_attempts_pending": 0,
        "model_calls": 1,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "cost_usd": 0.01,
        "duration_ms": 120,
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
    attestations: list[dict[str, Any]] = []
    obs_disps: list[str] = []
    zero_cells: list[str] = []

    cell_specs = [
        ("cell-01", "arm-a", "model-base", "dep-base-r1", SHA_1),
        ("cell-02", "arm-b", "model-sft", "dep-sft-r1", SHA_2),
    ]
    for c_idx, (cid, aid, mod, dep, dep_dig) in enumerate(cell_specs, 1):
        is_paused = paused_with_supp and c_idx == 2
        is_retry_cell = (
            not paused_with_supp
            and attempt_conflict_field is None
            and c_idx == 2
        )
        is_m3_cell = attempt_conflict_field is not None and c_idx == 2
        n_calls = 3 if is_retry_cell else (2 if is_m3_cell else 1)
        sc_usage = dict(u_mod, model_calls=n_calls)
        scenarios.append(
            {
                "schema_version": 1,
                "experiment_id": exp_id,
                "cell_id": cid,
                "scenario_id": "sc-01",
                "question_id": "q-001",
                "replicate_id": "rep-1",
                "arm_id": aid,
                "input_source_stratum": "none",
                "execution_mode": "controlled_experiment",
                "entry_mode": "direct_agent",
                "initial_goal_id": "goal-01",
                "initial_goal_digest": SHA_A,
                "script_digest": None,
                "budget_policy": bp,
                "progress_state": "paused" if is_paused else "terminal",
                "terminal_status": None if is_paused else "succeeded",
                "stop_or_unrun_reason": (
                    "awaiting_approval" if is_paused else None
                ),
                "usage": sc_usage,
                "budget_violation": False,
                "shared_evidence_refs": [],
            }
        )
        zero_cells.append(cid)
        tid = f"turn-{c_idx}-1"
        delivered_rid = None if is_paused else f"run-{c_idx}-1"
        turns.append(
            {
                "schema_version": 1,
                "experiment_id": exp_id,
                "cell_id": cid,
                "turn_id": tid,
                "turn_seq": 1,
                "prior_turn_id": None,
                "goal_id": "goal-01",
                "prior_goal_id": None,
                "script_node_id": None,
                "history_digest": SHA_6,
                "input_digest": SHA_7,
                "supplement_count": 1 if is_paused else 0,
                "latest_input_digest": SHA_9 if is_paused else SHA_7,
                "entry_mode": "direct_agent",
                "candidate_set_digest": None,
                "candidate_count": None,
                "c8_intent_ref": None,
                "selected_agent": "chat",
                "params_valid": True,
                "dispatched": True,
                "no_run_reason": None,
                "turn_budget_cap": bp["turn_tool_cap"],
                "turn_usage": sc_usage,
                "delivered_run_id": delivered_rid,
                "delivered_output_revision": None if is_paused else 1,
                "delivered_output_digest": None if is_paused else SHA_B,
            }
        )

        if is_retry_cell:
            run_specs = [
                (
                    "run-2-1-fail", "primary", 1, None,
                    prior_obs_mode, "terminal", "failed", None, None,
                ),
                (
                    "run-2-1", "retry", 2, "run-2-1-fail",
                    "observed", "terminal", "succeeded", 1, SHA_B,
                ),
                (
                    "run-2-1-replay", "stage_replay", 3, "run-2-1",
                    "observed", "terminal", "succeeded", 1, SHA_B,
                ),
            ]
        elif is_paused:
            run_specs = [
                (
                    "run-2-1-paused", "primary", 1, None,
                    "observed", "paused", "unknown", None, None,
                ),
            ]
        else:
            run_specs = [
                (
                    f"run-{c_idx}-1", "primary", 1, None,
                    "observed", "terminal", "succeeded", 1, SHA_B,
                ),
            ]

        ev_seq = 0
        for (
            rid, rrole, bno, prior_rid,
            r_obs, r_prog, r_stat, out_rev, out_dig,
        ) in run_specs:
            sid = f"st-{rid}"
            uid = f"wu-{rid}"
            st_stat = (
                "failed"
                if r_stat == "failed"
                else ("unknown" if r_stat == "unknown" else "succeeded")
            )
            st_row = {
                "schema_version": 1,
                "experiment_id": exp_id,
                "cell_id": cid,
                "turn_id": tid,
                "turn_seq": 1,
                "run_id": rid,
                "business_attempt_no": bno,
                "stage_id": sid,
                "stage_order": 0,
                "stage_entry_seq": 1,
                "stage_key": "generate",
                "upstream_input_source": "initial_turn",
                "upstream_section_digest": SHA_2,
                "stage_input_digest": SHA_3,
                "stage_output_digest": (
                    None if st_stat != "succeeded" else SHA_4
                ),
                "evidence_digest": None,
                "evidence_access_digest": None,
                "prompt_templates": None,
                "prompt_digest": SHA_5,
                "tool_permissions": ["chat_generate"],
                "network_access": "none",
                "network_allowlist_digest": None,
                "retry_policy": {
                    "max_attempts": 2,
                    "backoff": "fixed-100ms",
                },
                "cache_policy": "isolated-v1",
                "dedup_policy": "isolated-v1",
                "cache_identity": f"cache-{cid}",
                "dedup_identity": f"dedup-{cid}",
                "retrieval_policy": None,
                "internal_rerank_policy": None,
                "external_rerank_policy": None,
                "non_target_service_config_digest": None,
                "expected_unit_ids": [uid],
                "expected_units_ref": None,
                "stage_status": st_stat,
                "aggregation_status": (
                    "complete" if st_stat == "succeeded" else "unknown"
                ),
                "missing_evidence_reasons": [],
            }
            wu_row = {
                "schema_version": 1,
                "experiment_id": exp_id,
                "cell_id": cid,
                "turn_id": tid,
                "turn_seq": 1,
                "run_id": rid,
                "business_attempt_no": bno,
                "stage_id": sid,
                "stage_order": 0,
                "stage_entry_seq": 1,
                "work_unit_id": uid,
                "unit_index": 0,
                "unit_status": st_stat,
                "selected_output_status": (
                    "unit_output"
                    if st_stat == "succeeded"
                    else ("none" if st_stat == "failed" else "unknown")
                ),
                "substitution_source_unit_id": None,
                "substitution_reason": None,
                "material_digest": SHA_3,
                "material_ref": None,
                "checkpoint_ref": None,
                "missing_evidence_reasons": [],
            }

            if is_m3_cell:
                if attempt_conflict_field == "service_version":
                    att_extras = [
                        (1, "nl2sql-v1", "snap-2026-01", None),
                        (2, "nl2sql-v2", "snap-2026-01", None),
                    ]
                elif attempt_conflict_field == "service_version_partial_none":
                    att_extras = [
                        (1, None, "snap-2026-01", None),
                        (2, "nl2sql-v2", "snap-2026-01", None),
                    ]
                elif attempt_conflict_field == "data_snapshot_version":
                    att_extras = [
                        (1, "nl2sql-v1", "snap-2026-01", None),
                        (2, "nl2sql-v1", "snap-2026-02", None),
                    ]
                else:
                    att_extras = [
                        (1, None, None, SHA_1),
                        (2, None, None, SHA_2),
                    ]
            else:
                att_extras = [(1, None, None, None)]

            run_at: list[dict[str, Any]] = []
            for ano, sv_v, ds_v, rs_v in att_extras:
                did = f"disp-{rid}-{ano}"
                att_row = {
                    "schema_version": 1,
                    "experiment_id": exp_id,
                    "cell_id": cid,
                    "turn_id": tid,
                    "turn_seq": 1,
                    "run_id": rid,
                    "business_attempt_no": bno,
                    "stage_id": sid,
                    "stage_order": 0,
                    "stage_entry_seq": 1,
                    "work_unit_id": uid,
                    "unit_index": 0,
                    "role_key": "generator",
                    "call_id": f"call-{rid}",
                    "attempt_no": ano,
                    "dispatch_id": did,
                    "parent_call_id": None,
                    "call_category": "model",
                    "counts_against_tool_budget": False,
                    "dispatch_confirmation": "confirmed_sent",
                    "request_digest": SHA_1,
                    "response_digest": SHA_2,
                    "requested_model": mod,
                    "bound_model": mod,
                    "reported_model": mod,
                    "deployment_verified_version": dep,
                    "deployment_evidence_digest": dep_dig,
                    "model_fallback_reason": None,
                    "seed_sent": 101,
                    "seed_verification": "verified",
                    "retrieval_mode": "none",
                    "retrieval_scope_digest": rs_v,
                    "internal_rerank": _rerank_state(),
                    "external_rerank": _rerank_state(),
                    "service_version": sv_v,
                    "data_snapshot_version": ds_v,
                    "generation_params": _gen_params(),
                    "policy_deviation_codes": [],
                    "usage": u_mod,
                    "started_ts": "2026-12-20T10:00:00.000Z",
                    "finished_ts": "2026-12-20T10:00:01.000Z",
                    "outcome": (
                        "failed" if r_stat == "failed" else "succeeded"
                    ),
                    "error_code": (
                        "upstream_503" if r_stat == "failed" else None
                    ),
                    "missing_evidence_reasons": [],
                }
                run_at.append(att_row)
                obs_disps.append(did)

            run_ev: list[dict[str, Any]] = []
            if is_paused:
                ev_seq += 1
                run_ev.append(
                    {
                        "schema_version": 1,
                        "experiment_id": exp_id,
                        "cell_id": cid,
                        "subject_kind": "run",
                        "subject_id": rid,
                        "run_id": rid,
                        "role_key": None,
                        "producer_id": "bot-worker-1",
                        "stream_id": f"stream-{cid}",
                        "seq": ev_seq,
                        "event_id": f"evt-{cid}-{ev_seq}",
                        "event_ts": "2026-12-20T10:00:00.500Z",
                        "recorded_ts": "2026-12-20T10:00:00.600Z",
                        "causal_refs": [],
                        "event_type": "approval_supplement",
                        "reason_code": None,
                        "dispatch_id": None,
                        "supplement_seq": 1,
                        "updated_input_digest": SHA_9,
                        "cache_source_scope": None,
                        "count_delta": None,
                        "evidence_ref": None,
                    }
                )

            run_usage = dict(u_mod, model_calls=len(run_at))
            run_row: dict[str, Any] = {
                "schema_version": 1,
                "experiment_id": exp_id,
                "cell_id": cid,
                "turn_id": tid,
                "turn_seq": 1,
                "run_id": rid,
                "run_role": rrole,
                "business_attempt_no": bno,
                "prior_run_id": prior_rid,
                "bot_run_id": f"bot-{rid}",
                "origin": "standalone",
                "submission_id": None,
                "requested_config": f"cfg-{aid}",
                "workflow_profile": "wf-chat-v1",
                "workflow_version": "wf-1.0",
                "evidence_mode": "none",
                "budget_policy": bp,
                "randomness_protocol": "seed_controlled",
                "seed_requested": 101,
                "observation_mode": r_obs,
                "progress_state": r_prog,
                "run_status": r_stat,
                "output_ref": None if out_rev is None else f"out-{rid}",
                "output_revision": out_rev,
                "output_digest": out_dig,
                "usage": run_usage,
                "missing_evidence_reasons": [],
                "non_attributable_reasons": [],
                "input_digest": SHA_7,
                "effective_config_digest": SHA_1,
                "run_receipt_digest": SHA_1,
            }
            children = [st_row, wu_row, *run_at, *run_ev]
            run_row["effective_config_digest"] = (
                c5_digests.effective_config_digest(run_row, children)
            )
            run_row["run_receipt_digest"] = c5_digests.run_receipt_digest(
                run_row, children
            )
            runs.append(run_row)
            stages.append(st_row)
            work_units.append(wu_row)
            attempts.extend(run_at)
            events.extend(run_ev)

            if r_stat in ("succeeded", "failed"):
                att_rec: dict[str, Any] = {
                    "schema_version": 1,
                    "attestation_id": f"att-{rid}",
                    "custodian_id": "custodian-01",
                    "source_origin": "authorized_custodian",
                    "custodian_authorized": True,
                    "revoked": False,
                    "issued_ts": "2026-12-20T10:02:00.000Z",
                    "expires_ts": "2026-12-21T10:02:00.000Z",
                    "experiment_id": exp_id,
                    "executor_repo": "bot",
                    "batch_id": "batch-01",
                    "observation_id": "obs-01",
                    "cell_id": cid,
                    "run_id": rid,
                    "subject_kind": "run",
                    "subject_id": rid,
                    "role": "full_run",
                    "visible_scope": "raw_content",
                    "verification_method": "raw_recomputed",
                    "input_digest": SHA_7,
                    "output_digest": out_dig,
                    "output_revision": out_rev,
                    "output_version": (
                        None if out_rev is None else f"rev-{out_rev}"
                    ),
                    "presentation_digest": (
                        None if out_rev is None else SHA_C
                    ),
                    "material_digest": SHA_3,
                    "deployment_verified_version": dep,
                    "deployment_evidence_digest": dep_dig,
                    "seed_verified": True,
                    "seed_sent": 101,
                    "isolation_verified": True,
                    "observation_verified": r_obs == "observed",
                }
                if bno > 1:
                    att_rec["recovery_verified"] = True
                attestations.append(att_rec)
        watermarks.append(
            {
                "cell_id": cid,
                "producer_id": "bot-worker-1",
                "stream_id": f"stream-{cid}",
                "last_seq": ev_seq,
            }
        )

    scenarios.sort(key=c5_digests.scenario_sort_key)
    turns.sort(key=c5_digests.turn_sort_key)
    runs.sort(key=c5_digests.run_sort_key)
    stages.sort(key=c5_digests.stage_sort_key)
    work_units.sort(key=c5_digests.work_unit_sort_key)
    attempts.sort(key=c5_digests.attempt_sort_key)
    events.sort(key=c5_digests.event_sort_key)
    watermarks.sort(
        key=lambda w: (w["cell_id"], w["producer_id"], w["stream_id"])
    )

    witness: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "batch_id": "batch-01",
        "observation_id": "obs-01",
        "executor_repo": "bot",
        "witness_ref": "wit-01",
        "custodian_id": "egress-custodian-01",
        "source_origin": "independent_egress_custodian",
        "self_signed": False,
        "derived_from_exporter": False,
        "revoked": False,
        "issued_ts": "2026-12-20T10:05:00.000Z",
        "expires_ts": "2026-12-21T10:05:00.000Z",
        "cutoff_ts": "2026-12-20T10:05:00.000Z",
        "stream_directory": watermarks,
        "observed_dispatches": sorted(obs_disps),
        "zero_call_cells": sorted(zero_cells),
        "sends": [
            {
                "dispatch_id": a["dispatch_id"],
                "cell_id": a["cell_id"],
                "run_id": a["run_id"],
                "turn_id": a["turn_id"],
                "turn_seq": a["turn_seq"],
                "call_id": a["call_id"],
                "attempt_no": a["attempt_no"],
                "call_category": a["call_category"],
                "counts_against_tool_budget": a["counts_against_tool_budget"],
                "dispatch_confirmation": a["dispatch_confirmation"],
                "outcome": a["outcome"],
                "request_digest": a["request_digest"],
                "response_digest": a["response_digest"],
            }
            for a in attempts
        ],
    }
    wit_sha = audit_common.canonical_json_digest(witness)
    tables = {
        "scenarios.jsonl": scenarios,
        "turns.jsonl": turns,
        "runs.jsonl": runs,
        "stages.jsonl": stages,
        "work_units.jsonl": work_units,
        "attempts.jsonl": attempts,
        "events.jsonl": events,
    }
    files_meta = []
    for fname in c5_reader.PACK_JSONL_FILES:
        raw_b = c5_digests.canonical_jsonl_bytes(tables[fname])
        files_meta.append(
            {
                "path": fname,
                "row_count": len(tables[fname]),
                "byte_length": len(raw_b),
                "sha256": audit_common.sha256_bytes(raw_b),
            }
        )
    cids = [s["cell_id"] for s in scenarios]
    manifest = {
        "schema_version": 1,
        "contract_name": "bot-run-config",
        "contract_manifest_sha256": SHA_E,
        "producer_commit": commit,
        "experiment_id": exp_id,
        "executor_repo": "bot",
        "plan_digest": SHA_F,
        "projection_digest": SHA_D,
        "observation_id": "obs-01",
        "batch_id": "batch-01",
        "batch_revision": 1,
        "prior_manifest_sha256": None,
        "prior_observation_manifest_sha256": None,
        "revision_reason": None,
        "revision_evidence_refs": [],
        "changed_cell_ids": [],
        "cutoff_ts": "2026-12-20T10:05:00.000Z",
        "exported_ts": "2026-12-20T10:06:00.000Z",
        "witness_ref": "wit-01",
        "witness_manifest_sha256": wit_sha,
        "stream_watermarks": watermarks,
        "assigned_cell_set_digest": c5_digests.assigned_cell_set_digest(cids),
        "assigned_cell_count": len(cids),
        "files": files_meta,
    }
    raw_man_sha = audit_common.sha256_bytes(
        audit_common.canonical_json_bytes(manifest) + b"\n"
    )
    pack = c5_reader.Pack(
        manifest=c5_audit.freeze_value(manifest),
        scenarios=c5_audit.freeze_value(scenarios),
        turns=c5_audit.freeze_value(turns),
        runs=c5_audit.freeze_value(runs),
        stages=c5_audit.freeze_value(stages),
        work_units=c5_audit.freeze_value(work_units),
        attempts=c5_audit.freeze_value(attempts),
        events=c5_audit.freeze_value(events),
        raw_manifest_sha256=raw_man_sha,
    )
    c5_reader.validate_pack(pack)
    audit = c5_audit.audit_batch(pack, witness, tuple(attestations))
    return pack, audit


def test_r2_b1_business_retry_derived_replay_and_paused_supplement() -> None:
    """R2-B1: retry + stage_replay must pick canonical run; paused supps."""
    spec = _make_spec(comparison_id="cmp-r2-b1")

    # (a) attempt 1 primary failed -> attempt 2 retry delivered + stage_replay
    pack, audit = _build_r2_retry_and_replay_pack()
    left = c5_eligibility.extract_cell_facts(pack, "cell-01", audit=audit)
    right = c5_eligibility.extract_cell_facts(pack, "cell-02", audit=audit)
    assert right["run_id"] == "run-2-1"
    assert right["run_status"] == "succeeded"
    assert len(right["stages"]) == 1
    assert right["stages"][0]["run_id"] == "run-2-1"
    res = c5_eligibility.compare_facts(spec, left, right)
    assert res.eligible and res.real_eligible and res.real_admitted_count == 1

    # (b) Superseded failed attempt 1 had synthetic -> cell observation_mode
    # MUST still be contagious "synthetic" and block real_eligible!
    pack_s, audit_s = _build_r2_retry_and_replay_pack(
        prior_obs_mode="synthetic"
    )
    ls = c5_eligibility.extract_cell_facts(pack_s, "cell-01", audit=audit_s)
    rs = c5_eligibility.extract_cell_facts(pack_s, "cell-02", audit=audit_s)
    assert rs["run_id"] == "run-2-1"
    assert rs["observation_mode"] == "synthetic"
    res_s = c5_eligibility.compare_facts(spec, ls, rs)
    assert not res_s.real_eligible and res_s.real_admitted_count == 0

    # (c) Paused turn (delivered_run_id is None) with approval_supplement
    pack_p, audit_p = _build_r2_retry_and_replay_pack(paused_with_supp=True)
    lp = c5_eligibility.extract_cell_facts(pack_p, "cell-01", audit=audit_p)
    rp = c5_eligibility.extract_cell_facts(pack_p, "cell-02", audit=audit_p)
    assert rp["turns"][0]["delivered_run_id"] is None
    assert [dict(s) for s in rp["turns"][0]["approval_supplements"]] == [
        {"supplement_seq": 1, "updated_input_digest": SHA_9}
    ]
    res_p = c5_eligibility.compare_facts(spec, lp, rp)
    assert not res_p.eligible
    assert {
        "non_terminal_execution",
        "approval_supplement_mismatch",
    } <= set(res_p.exclusion_codes)


def test_r2_b2_reentry_and_multiturn_partial_model_coverage() -> None:
    """R2-B2: partial model switch across stage re-entry or multi-turn."""
    # (a) single_stage re-entry: revise:e1 switched, revise:e2 left unchanged
    spec_re = _make_spec(
        comparison_id="cmp-r2-b2-re",
        comparison_unit="local_stage",
        target_factor="model",
        intervention_scope="single_stage",
        target_stage_key="revise",
        applicable_stages=["revise"],
    )
    l_re = _make_fact(
        cell_id="cr2-a", arm_id="arm-a", run_id="rr2-a",
        stages=[
            {
                **_make_stage(
                    "revise", stage_order=0,
                    cache_identity="c-r2a", dedup_identity="d-r2a",
                    roles=[_make_role("reviser", bound_model="model-base")],
                ),
                "stage_entry_seq": 1,
            },
            {
                **_make_stage(
                    "revise", stage_order=0,
                    cache_identity="c-r2a", dedup_identity="d-r2a",
                    roles=[_make_role("reviser", bound_model="model-base")],
                ),
                "stage_entry_seq": 2,
            },
        ],
    )
    r_re = _make_fact(
        cell_id="cr2-b", arm_id="arm-b", run_id="rr2-b",
        stages=[
            {
                **_make_stage(
                    "revise", stage_order=0,
                    cache_identity="c-r2b", dedup_identity="d-r2b",
                    work_units=[
                        _make_unit(
                            "u-0", 0,
                            bound_model="model-sft",
                            deployment_verified_version="dep-sft-r1",
                        )
                    ],
                    roles=[
                        _make_role(
                            "reviser",
                            bound_model="model-sft",
                            deployment_verified_version="dep-sft-r1",
                        )
                    ],
                ),
                "stage_entry_seq": 1,
            },
            {
                **_make_stage(
                    "revise", stage_order=0,
                    cache_identity="c-r2b", dedup_identity="d-r2b",
                    roles=[_make_role("reviser", bound_model="model-base")],
                ),
                "stage_entry_seq": 2,
            },
        ],
    )
    res_re = c5_eligibility.compare_facts(spec_re, l_re, r_re)
    assert not res_re.eligible
    assert not res_re.stage_eligible
    assert not res_re.real_eligible
    assert "partial_stage_intervention" in res_re.exclusion_codes

    # (b) Multi-turn same stage_key switched in turn 1, unchanged in turn 2
    spec_mt = _make_spec(
        comparison_id="cmp-r2-b2-mt",
        comparison_unit="multi_turn",
        target_factor="model",
        intervention_scope="single_stage",
        target_stage_key="generate",
        applicable_stages=["generate"],
    )
    l_mt = _make_fact(
        cell_id="cm2-a", arm_id="arm-a", run_id="rm2-a",
        script_digest=SHA_D, info_supply_rules_digest=SHA_E,
        turns=[
            _make_turn(1, turn_id="t1", script_node_id="n1"),
            _make_turn(
                2, turn_id="t2", prior_turn_id="t1", script_node_id="n2"
            ),
        ],
        stages=[
            {
                **_make_stage(
                    "generate",
                    cache_identity="c-m2a", dedup_identity="d-m2a",
                ),
                "turn_seq": 1,
            },
            {
                **_make_stage(
                    "generate",
                    cache_identity="c-m2a", dedup_identity="d-m2a",
                ),
                "turn_seq": 2,
            },
        ],
    )
    r_mt = _make_fact(
        cell_id="cm2-b", arm_id="arm-b", run_id="rm2-b",
        script_digest=SHA_D, info_supply_rules_digest=SHA_E,
        turns=[
            _make_turn(1, turn_id="t1", script_node_id="n1"),
            _make_turn(
                2, turn_id="t2", prior_turn_id="t1", script_node_id="n2"
            ),
        ],
        stages=[
            {
                **_make_stage(
                    "generate",
                    cache_identity="c-m2b", dedup_identity="d-m2b",
                    work_units=[
                        _make_unit(
                            "u-0", 0,
                            bound_model="model-sft",
                            deployment_verified_version="dep-sft-r1",
                        )
                    ],
                    roles=[
                        _make_role(
                            "generator",
                            bound_model="model-sft",
                            deployment_verified_version="dep-sft-r1",
                        )
                    ],
                ),
                "turn_seq": 1,
            },
            {
                **_make_stage(
                    "generate",
                    cache_identity="c-m2b", dedup_identity="d-m2b",
                ),
                "turn_seq": 2,
            },
        ],
    )
    res_mt = c5_eligibility.compare_facts(spec_mt, l_mt, r_mt)
    assert not res_mt.eligible and not res_mt.stage_eligible
    assert "partial_stage_intervention" in res_mt.exclusion_codes


def test_r2_m1_downstream_causal_connectivity_status_and_order() -> None:
    """R2-M1: causal break back to pre-intervention stage, failed, order."""
    spec_ds = _make_spec(
        comparison_id="cmp-r2-m1",
        comparison_unit="downstream",
        target_factor="model",
        intervention_scope="single_stage",
        target_stage_key="critique",
        applicable_stages=["draft", "critique", "revise"],
    )

    # (a) revise points back to pre-intervention draft(0) instead of critique
    l_brk = _make_fact(
        cell_id="cm1-a", arm_id="arm-a", run_id="rm1-a",
        stages=[
            _make_stage(
                "draft", stage_order=0, stage_output_digest=SHA_1,
                cache_identity="c-m1a", dedup_identity="d-m1a",
            ),
            _make_stage(
                "critique", stage_order=1, stage_output_digest=SHA_2,
                cache_identity="c-m1a", dedup_identity="d-m1a",
            ),
            _make_stage(
                "revise", stage_order=2,
                upstream_input_source="live_parent",
                consumed_upstream_stage_key="draft",
                consumed_upstream_output_digest=SHA_1,
                stage_input_digest=SHA_1,
                stage_output_digest=SHA_3,
                cache_identity="c-m1a", dedup_identity="d-m1a",
            ),
        ],
    )
    r_brk = copy.deepcopy(l_brk)
    r_brk["cell_id"] = "cm1-b"
    r_brk["arm_id"] = "arm-b"
    r_brk["run_id"] = "rm1-b"
    r_brk["isolation"]["cache_identity"] = "c-m1b"
    r_brk["isolation"]["dedup_identity"] = "d-m1b"
    for st in r_brk["stages"]:
        st["cache_identity"] = "c-m1b"
        st["dedup_identity"] = "d-m1b"
    r_brk["stages"][1]["work_units"][0]["bound_model"] = "model-sft"
    r_brk["stages"][1]["work_units"][0][
        "deployment_verified_version"
    ] = "dep-sft-r1"
    r_brk["stages"][1]["roles"][0]["bound_model"] = "model-sft"
    r_brk["stages"][1]["roles"][0][
        "deployment_verified_version"
    ] = "dep-sft-r1"
    res_brk = c5_eligibility.compare_facts(spec_ds, l_brk, r_brk)
    assert not res_brk.eligible and not res_brk.stage_eligible
    assert not res_brk.verified_checks["downstream_consumed"]
    assert "downstream_not_consuming_upstream" in res_brk.exclusion_codes

    # (b) Downstream stage_status == "failed" -> must fail stage_eligible
    l_fld = copy.deepcopy(l_brk)
    r_fld = copy.deepcopy(r_brk)
    for f_side in (l_fld, r_fld):
        rev_st = f_side["stages"][2]
        rev_st["consumed_upstream_stage_key"] = "critique"
        rev_st["consumed_upstream_output_digest"] = SHA_2
        rev_st["stage_input_digest"] = SHA_2
    r_fld["stages"][2]["stage_status"] = "failed"
    res_fld = c5_eligibility.compare_facts(spec_ds, l_fld, r_fld)
    assert not res_fld.eligible and not res_fld.stage_eligible
    assert "downstream_stage_not_succeeded" in res_fld.exclusion_codes

    # (c) Re-entered downstream stages: shuffling stages list must be invariant
    l_ord = copy.deepcopy(l_brk)
    r_ord = copy.deepcopy(r_brk)
    for f_side, cid_tag in ((l_ord, "m1a"), (r_ord, "m1b")):
        f_side["stages"][2]["consumed_upstream_stage_key"] = "critique"
        f_side["stages"][2]["consumed_upstream_output_digest"] = SHA_2
        f_side["stages"][2]["stage_input_digest"] = SHA_2
        f_side["stages"][2]["stage_entry_seq"] = 1
        f_side["stages"][2]["stage_output_digest"] = SHA_8
        f_side["stages"].append(
            {
                **_make_stage(
                    "revise", stage_order=2,
                    upstream_input_source="live_parent",
                    consumed_upstream_stage_key="critique",
                    consumed_upstream_output_digest=SHA_2,
                    stage_input_digest=SHA_2,
                    stage_output_digest=SHA_3,
                    cache_identity=f"c-{cid_tag}",
                    dedup_identity=f"d-{cid_tag}",
                ),
                "stage_entry_seq": 2,
            }
        )
    l_shuf = copy.deepcopy(l_ord)
    r_shuf = copy.deepcopy(r_ord)
    l_shuf["stages"] = list(reversed(l_shuf["stages"]))
    r_shuf["stages"] = list(reversed(r_shuf["stages"]))
    res_ord = c5_eligibility.compare_facts(spec_ds, l_ord, r_ord)
    res_shuf = c5_eligibility.compare_facts(spec_ds, l_shuf, r_shuf)
    assert res_ord.eligible and res_shuf.eligible
    assert res_ord.eligibility_digest == res_shuf.eligibility_digest
    assert res_ord.exclusion_codes == res_shuf.exclusion_codes


def test_r2_m2_mixed_non_opposite_model_direction_excluded() -> None:
    """R2-M2: upgrade + same_stage mixed under two_sided must be excluded."""
    reg = dict(_model_registry())
    reg["model-sft-alt"] = {
        "model_family": "phyto-qwen",
        "base_model": "qwen2.5-72b",
        "training_stage": "sft",
        "allowed_deployments": ["dep-sft-alt-r1"],
        "deployment_generations": {"dep-sft-alt-r1": 1},
    }
    spec = _make_spec(
        comparison_id="cmp-r2-m2",
        expected_direction="two_sided",
        model_registry=reg,
    )
    l_m2 = _make_fact(
        cell_id="cm2-x", arm_id="arm-a", run_id="rm2-x",
        stages=[
            _make_stage(
                "review", cache_identity="c-mx", dedup_identity="d-mx",
                work_units=[
                    {
                        **_make_unit("u-0", 0),
                        "role_models": {
                            "critic": "model-base",
                            "reviser": "model-sft",
                        },
                        "role_deployments": {
                            "critic": "dep-base-r1",
                            "reviser": "dep-sft-r1",
                        },
                    }
                ],
                roles=[
                    _make_role("critic", bound_model="model-base"),
                    _make_role(
                        "reviser",
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    ),
                ],
            )
        ],
    )
    r_m2 = _make_fact(
        cell_id="cm2-y", arm_id="arm-b", run_id="rm2-y",
        stages=[
            _make_stage(
                "review", cache_identity="c-my", dedup_identity="d-my",
                work_units=[
                    {
                        **_make_unit("u-0", 0),
                        "role_models": {
                            "critic": "model-sft",
                            "reviser": "model-sft-alt",
                        },
                        "role_deployments": {
                            "critic": "dep-sft-r1",
                            "reviser": "dep-sft-alt-r1",
                        },
                    }
                ],
                roles=[
                    _make_role(
                        "critic",
                        bound_model="model-sft",
                        deployment_verified_version="dep-sft-r1",
                    ),
                    _make_role(
                        "reviser",
                        bound_model="model-sft-alt",
                        deployment_verified_version="dep-sft-alt-r1",
                    ),
                ],
            )
        ],
    )
    res = c5_eligibility.compare_facts(spec, l_m2, r_m2)
    assert res.observed_direction == "mixed"
    assert not res.eligible
    assert not res.verified_checks["direction_verified"]
    assert "conflicting_model_direction" in res.exclusion_codes


def test_r2_m3_multi_attempt_service_snapshot_and_scope_conflict() -> None:
    """R2-M3: multi-attempt conflicts on service/snapshot/retrieval_scope."""
    spec = _make_spec(comparison_id="cmp-r2-m3")
    for field_case, proj_field in (
        ("service_version", "service_version"),
        ("service_version_partial_none", "service_version"),
        ("data_snapshot_version", "data_snapshot_version"),
        ("retrieval_scope_digest", "retrieval_scope_digest"),
    ):
        pack, audit = _build_r2_retry_and_replay_pack(
            attempt_conflict_field=field_case
        )
        lf = c5_eligibility.extract_cell_facts(pack, "cell-01", audit=audit)
        rf = c5_eligibility.extract_cell_facts(pack, "cell-02", audit=audit)
        role_r = rf["stages"][0]["roles"][0]
        assert role_r[proj_field] is None
        res = c5_eligibility.compare_facts(spec, lf, rf)
        assert not res.eligible
        assert "inconsistent_role_attempts" in res.exclusion_codes
        assert "unregistered_deviation" in res.non_single_factor_states
