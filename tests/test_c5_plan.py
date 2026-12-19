"""Tests for Manuscript C5 research plan, blind projection, and trust lock."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import subprocess
import sys
import traceback
from typing import Any

import pytest

from scripts import audit_common
from scripts import c5_plan

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = (
    REPO_ROOT / "tests" / "fixtures" / "contracts" / "manuscript" / "c5-plan"
)


def _load_fixture_json(name: str) -> dict[str, Any]:
    raw = (FIXTURE_DIR / name).read_bytes()
    doc = audit_common.load_strict_json_bytes(raw)
    assert isinstance(doc, dict)
    return doc


def _collect_all_keys(node: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(node, dict) or hasattr(node, "items"):
        for key, value in node.items():
            keys.add(key)
            keys.update(_collect_all_keys(value))
    elif isinstance(node, (list, tuple)):
        for item in node:
            keys.update(_collect_all_keys(item))
    return keys


def _base_plan_dict() -> dict[str, Any]:
    doc = _load_fixture_json("plan.json")
    doc.pop("plan_digest", None)
    return copy.deepcopy(doc)


def _sample_trust_bundle() -> tuple[
    c5_plan.Row, c5_plan.Row, c5_plan.Row, c5_plan.Row, bytes, bytes
]:
    plan = c5_plan.freeze_plan(_base_plan_dict())
    proj = c5_plan.project(plan, "bot", "batch-1")
    binding = c5_plan.build_binding(plan, proj, observation_id="obs-synth-001")
    trust = c5_plan.build_trust_lock(
        experiment_id=plan["experiment_id"],
        executor_repo="bot",
        batch_id="batch-1",
        observation_id="obs-synth-001",
        authority_generation=1,
        holder_ref="holder-synth-bot-01",
        def_sha="a" * 40,
        plan_sha="b" * 40,
        producer_sha="c" * 40,
        reader_sha="d" * 40,
        contract_version=1,
        plan_digest=plan["plan_digest"],
        projection_digest=proj["projection_digest"],
        allowed_scope="offline_synthetic",
        valid_from_ts="2026-12-19T00:00:00.000Z",
        valid_until_ts="2026-12-26T00:00:00.000Z",
    )
    proj_bytes = audit_common.canonical_json_bytes(c5_plan.thaw_row(proj))
    bind_bytes = audit_common.canonical_json_bytes(c5_plan.thaw_row(binding))
    return plan, proj, binding, trust, proj_bytes, bind_bytes


def test_partition_sparse_cells() -> None:
    raw = _base_plan_dict()
    plan = c5_plan.freeze_plan(raw)

    bot_projection = c5_plan.project(plan, "bot", "batch-1")
    man_projection = c5_plan.project(plan, "manuscript", "batch-1")

    bot_ids = {cell["cell_id"] for cell in bot_projection["assigned_cells"]}
    man_ids = {cell["cell_id"] for cell in man_projection["assigned_cells"]}
    projection = bot_projection

    assert len(bot_ids | man_ids) == 6 and not bot_ids & man_ids
    assert len(bot_ids) == 5 and len(man_ids) == 1
    assert not {"gold", "comparisons", "reviewers"} & projection.keys()

    # Recursive case-insensitive check: zero forbidden keys at any depth.
    bot_keys_lower = {k.lower() for k in _collect_all_keys(bot_projection)}
    man_keys_lower = {k.lower() for k in _collect_all_keys(man_projection)}
    assert not (c5_plan.FORBIDDEN_PROJECTION_KEYS & bot_keys_lower)
    assert not (c5_plan.FORBIDDEN_PROJECTION_KEYS & man_keys_lower)

    # Only arms & scenarios referenced by assigned cells are projected.
    assert [a["arm_id"] for a in bot_projection["arms"]] == [
        "arm-alpha",
        "arm-beta",
        "arm-data-bot",
    ]
    assert [a["arm_id"] for a in man_projection["arms"]] == ["arm-gamma"]
    assert [s["scenario_id"] for s in man_projection["scenarios"]] == [
        "sc-data-ext-001"
    ]

    # Disjoint partition helper covers cell set E without backfill.
    parts = c5_plan.partition_cells(plan)
    assert set(parts.keys()) == {("bot", "batch-1"), ("manuscript", "batch-1")}
    assert {c["cell_id"] for c in parts[("bot", "batch-1")]} == bot_ids
    assert {c["cell_id"] for c in parts[("manuscript", "batch-1")]} == man_ids
    assert len(plan["cells"]) == 6


def test_shuffled_input_produces_identical_digests() -> None:
    canonical_plan = c5_plan.freeze_plan(_base_plan_dict())
    canonical_proj = c5_plan.project(canonical_plan, "bot", "batch-1")

    shuffled = _base_plan_dict()
    shuffled["arms"] = list(reversed(shuffled["arms"]))
    shuffled["scenarios"] = list(reversed(shuffled["scenarios"]))
    shuffled["cells"] = [
        shuffled["cells"][5],
        shuffled["cells"][2],
        shuffled["cells"][0],
        shuffled["cells"][4],
        shuffled["cells"][1],
        shuffled["cells"][3],
    ]
    shuffled["comparisons"] = list(reversed(shuffled["comparisons"]))
    for cmp_item in shuffled["comparisons"]:
        cmp_item["allowed_changed_fields"] = list(
            reversed(cmp_item["allowed_changed_fields"])
        )
        cmp_item["non_target_constraints"] = list(
            reversed(cmp_item["non_target_constraints"])
        )
        cmp_item["planned_cell_pairs"] = list(
            reversed(cmp_item["planned_cell_pairs"])
        )

    shuffled_plan = c5_plan.freeze_plan(shuffled)
    shuffled_proj = c5_plan.project(shuffled_plan, "bot", "batch-1")

    assert shuffled_plan["plan_digest"] == canonical_plan["plan_digest"]
    assert (
        shuffled_proj["projection_digest"]
        == canonical_proj["projection_digest"]
    )
    assert (
        shuffled_proj["assigned_cell_set_digest"]
        == canonical_proj["assigned_cell_set_digest"]
    )
    assert c5_plan.thaw_row(shuffled_plan) == c5_plan.thaw_row(canonical_plan)
    assert c5_plan.thaw_row(shuffled_proj) == c5_plan.thaw_row(canonical_proj)

    # Reversing material_refs IS semantically meaningful and changes digests.
    reordered_mats = _base_plan_dict()
    reordered_mats["scenarios"][1]["material_refs"] = list(
        reversed(reordered_mats["scenarios"][1]["material_refs"])
    )
    reordered_plan = c5_plan.freeze_plan(reordered_mats)
    reordered_proj = c5_plan.project(reordered_plan, "bot", "batch-1")
    assert reordered_plan["plan_digest"] != canonical_plan["plan_digest"]
    assert (
        reordered_proj["projection_digest"]
        != canonical_proj["projection_digest"]
    )


def test_frozen_plan_and_projection_are_deeply_immutable() -> None:
    plan = c5_plan.freeze_plan(_base_plan_dict())
    proj = c5_plan.project(plan, "bot", "batch-1")

    with pytest.raises(TypeError):
        plan["experiment_id"] = "mutated"  # type: ignore[index]
    with pytest.raises(TypeError):
        plan["cells"][0]["cell_id"] = "mutated"  # type: ignore[index]
    with pytest.raises(TypeError):
        proj["assigned_cells"][0]["arm_id"] = "mutated"  # type: ignore[index]
    assert isinstance(plan["cells"], tuple)
    assert isinstance(proj["assigned_cells"], tuple)

    refrozen = c5_plan.freeze_plan(plan)
    assert refrozen["plan_digest"] == plan["plan_digest"]


def _mutate_duplicate_cell_id(doc: dict[str, Any]) -> None:
    doc["cells"][1]["cell_id"] = doc["cells"][0]["cell_id"]


def _mutate_duplicate_cell_key(doc: dict[str, Any]) -> None:
    doc["cells"][1]["replicate_id"] = doc["cells"][0]["replicate_id"]


def _mutate_missing_partner_cell(doc: dict[str, Any]) -> None:
    doc["comparisons"][0]["planned_cell_pairs"][0][
        "right_cell_id"
    ] = "cell-does-not-exist"


def _mutate_unauthorized_target_factor(doc: dict[str, Any]) -> None:
    doc["comparisons"][0]["target_factor"] = "arbitrary_magic_factor"


def _mutate_invalid_intervention_scope(doc: dict[str, Any]) -> None:
    doc["arms"][0]["intervention_scope"] = "multi_stage_freeform"


def _mutate_stage_key_required(doc: dict[str, Any]) -> None:
    doc["arms"][0]["intervention_scope"] = "single_stage"
    doc["arms"][0]["stage_key"] = None


def _mutate_stage_key_forbidden(doc: dict[str, Any]) -> None:
    doc["arms"][0]["intervention_scope"] = "full_workflow"
    doc["arms"][0]["stage_key"] = "chat_generate"


def _mutate_seed_on_natural_random(doc: dict[str, Any]) -> None:
    for arm in doc["arms"]:
        arm["randomness_protocol"] = "natural_random"
    doc["cells"][0]["seed_requested"] = 42


def _mutate_missing_seed_on_seed_controlled(doc: dict[str, Any]) -> None:
    doc["cells"][0]["seed_requested"] = None


def _mutate_bool_as_int_seed(doc: dict[str, Any]) -> None:
    doc["cells"][0]["seed_requested"] = True


def _mutate_bool_as_int_schema_version(doc: dict[str, Any]) -> None:
    doc["schema_version"] = True


def _mutate_bool_as_int_budget(doc: dict[str, Any]) -> None:
    doc["scenarios"][0]["budget_policy"]["turn_tool_cap"] = True


def _mutate_missing_sampling_rule_on_extension(doc: dict[str, Any]) -> None:
    doc["cells"][4]["sampling_rule_id"] = None


def _mutate_unexpected_sampling_rule_on_core(doc: dict[str, Any]) -> None:
    doc["cells"][0]["sampling_rule_id"] = "strat-data-v1"


def _mutate_allow_unplanned_rerun(doc: dict[str, Any]) -> None:
    doc["retry_and_output_rules"]["allow_unplanned_rerun"] = True


def _mutate_forbidden_key_in_script_rules(doc: dict[str, Any]) -> None:
    doc["scenarios"][1]["script_rules"]["nested"] = {"gold": "leak"}


def _mutate_wrong_plan_digest(doc: dict[str, Any]) -> None:
    doc["plan_digest"] = "0" * 64


def _mutate_uppercase_sha256(doc: dict[str, Any]) -> None:
    doc["scenarios"][0]["initial_goal_digest"] = "A" * 64


def _mutate_same_arm_comparison(doc: dict[str, Any]) -> None:
    doc["comparisons"][0]["arm_b_id"] = doc["comparisons"][0]["arm_a_id"]


def _mutate_cross_randomness_comparison(doc: dict[str, Any]) -> None:
    doc["arms"][0]["randomness_protocol"] = "natural_random"
    doc["cells"][0]["seed_requested"] = None
    doc["cells"][1]["seed_requested"] = None


def _mutate_cross_execution_mode_comparison(doc: dict[str, Any]) -> None:
    doc["arms"][0]["execution_mode"] = "product_baseline"


def _mutate_cross_evidence_mode_comparison(doc: dict[str, Any]) -> None:
    doc["arms"][2]["evidence_mode"] = "matched_retrieval_autonomous"


def _mutate_unexpected_top_field(doc: dict[str, Any]) -> None:
    doc["extra_secret"] = "unexpected"


def _mutate_trailing_newline_id(doc: dict[str, Any]) -> None:
    doc["experiment_id"] = "exp-c5-synth-001\n"


def _mutate_unpaired_surrogate(doc: dict[str, Any]) -> None:
    doc["arms"][0]["arm_label_private"] = "bad-\ud800-surrogate"


@pytest.mark.parametrize(
    ("mutator", "expected_code", "expected_path"),
    [
        (_mutate_duplicate_cell_id, "duplicate_cell_id", "cells[1].cell_id"),
        (_mutate_duplicate_cell_key, "duplicate_cell_key", "cells[1]"),
        (
            _mutate_missing_partner_cell,
            "missing_partner_cell",
            "comparisons[0].planned_cell_pairs[0].right_cell_id",
        ),
        (
            _mutate_unauthorized_target_factor,
            "invalid_target_factor",
            "comparisons[0].target_factor",
        ),
        (
            _mutate_invalid_intervention_scope,
            "invalid_intervention_scope",
            "arms[0].intervention_scope",
        ),
        (
            _mutate_stage_key_required,
            "stage_key_required",
            "arms[0].stage_key",
        ),
        (
            _mutate_stage_key_forbidden,
            "stage_key_forbidden",
            "arms[0].stage_key",
        ),
        (
            _mutate_seed_on_natural_random,
            "seed_forbidden",
            "cells[0].seed_requested",
        ),
        (
            _mutate_missing_seed_on_seed_controlled,
            "seed_required",
            "cells[0].seed_requested",
        ),
        (_mutate_bool_as_int_seed, "invalid_type", "cells[0].seed_requested"),
        (
            _mutate_bool_as_int_schema_version,
            "invalid_type",
            "schema_version",
        ),
        (
            _mutate_bool_as_int_budget,
            "invalid_type",
            "scenarios[0].budget_policy.turn_tool_cap",
        ),
        (
            _mutate_missing_sampling_rule_on_extension,
            "sampling_rule_required",
            "cells[4].sampling_rule_id",
        ),
        (
            _mutate_unexpected_sampling_rule_on_core,
            "sampling_rule_forbidden",
            "cells[0].sampling_rule_id",
        ),
        (
            _mutate_allow_unplanned_rerun,
            "unplanned_rerun_forbidden",
            "retry_and_output_rules.allow_unplanned_rerun",
        ),
        (
            _mutate_forbidden_key_in_script_rules,
            "forbidden_projection_key",
            "scenarios[1].script_rules.<key>.gold",
        ),
        (_mutate_wrong_plan_digest, "plan_digest_mismatch", "plan_digest"),
        (
            _mutate_uppercase_sha256,
            "invalid_sha256",
            "scenarios[0].initial_goal_digest",
        ),
        (
            _mutate_same_arm_comparison,
            "same_arm_comparison",
            "comparisons[0].arm_b_id",
        ),
        (
            _mutate_cross_randomness_comparison,
            "randomness_protocol_mismatch",
            "comparisons[0]",
        ),
        (
            _mutate_cross_execution_mode_comparison,
            "execution_mode_mismatch",
            "comparisons[0]",
        ),
        (
            _mutate_cross_evidence_mode_comparison,
            "evidence_mode_mismatch",
            "comparisons[1]",
        ),
        (_mutate_unexpected_top_field, "unexpected_field", "$"),
        (_mutate_trailing_newline_id, "invalid_id", "experiment_id"),
        (
            _mutate_unpaired_surrogate,
            "invalid_value",
            "arms[0].arm_label_private",
        ),
    ],
)
def test_plan_validation_rejects_invalid_cases(
    mutator: Any, expected_code: str, expected_path: str
) -> None:
    doc = _base_plan_dict()
    mutator(doc)
    with pytest.raises(c5_plan.PlanContractError) as exc_info:
        c5_plan.freeze_plan(doc)
    assert exc_info.value.code == expected_code
    assert exc_info.value.path == expected_path
    assert exc_info.value.__cause__ is None
    assert str(exc_info.value) == f"{expected_code} at {expected_path}"


def test_comparison_stratum_and_stage_instance_invariants() -> None:
    # Build two scenarios sharing question_id so cross-scenario checks run.
    doc = _base_plan_dict()
    sc_variant = copy.deepcopy(doc["scenarios"][0])
    sc_variant["scenario_id"] = "sc-chat-001-cand"
    sc_variant["input_source_stratum"] = "candidate"
    doc["scenarios"].append(sc_variant)
    # Point right cell of rep-1 to the different-stratum variant scenario.
    doc["cells"][2]["scenario_id"] = "sc-chat-001-cand"

    with pytest.raises(c5_plan.PlanContractError) as exc_stratum:
        c5_plan.freeze_plan(doc)
    assert (exc_stratum.value.code, exc_stratum.value.path) == (
        "input_stratum_mismatch",
        "comparisons[0].planned_cell_pairs[0]",
    )

    # Same stratum & question_id, different scenario_id:
    # allowed for single_turn, rejected for local_stage and downstream.
    doc["scenarios"][-1]["input_source_stratum"] = "independent"
    valid_single_turn = c5_plan.freeze_plan(doc)
    assert len(valid_single_turn["cells"]) == 6

    for unit in ("local_stage", "downstream"):
        staged_doc = copy.deepcopy(doc)
        staged_doc["comparisons"][0]["comparison_unit"] = unit
        with pytest.raises(c5_plan.PlanContractError) as exc_stage:
            c5_plan.freeze_plan(staged_doc)
        assert (exc_stage.value.code, exc_stage.value.path) == (
            "stage_input_instance_mismatch",
            "comparisons[0].planned_cell_pairs[0]",
        )


@pytest.mark.parametrize(
    ("bad_key", "expected_norm"),
    [
        ("Gold", "gold"),
        ("GOLD", "gold"),
        ("Reviewers", "reviewers"),
        ("Partner_Cell_Id", "partner_cell_id"),
        ("Planned_Cell_Pairs", "planned_cell_pairs"),
        ("Comparison_Id", "comparison_id"),
        ("Left_Cell_Id", "left_cell_id"),
        ("Right_Cell_Id", "right_cell_id"),
        ("Arm_A_Id", "arm_a_id"),
        ("Arm_B_Id", "arm_b_id"),
        ("Arm_Label_Private", "arm_label_private"),
        ("Evaluation_Protocol", "evaluation_protocol"),
        ("Judgments", "judgments"),
        ("Verdicts", "verdicts"),
    ],
)
def test_forbidden_projection_keys_case_insensitive(
    bad_key: str, expected_norm: str
) -> None:
    assert expected_norm in c5_plan.FORBIDDEN_PROJECTION_KEYS
    doc = _base_plan_dict()
    doc["scenarios"][1]["script_rules"]["rule_group"] = {bad_key: "leak"}
    with pytest.raises(c5_plan.PlanContractError) as exc_info:
        c5_plan.freeze_plan(doc)
    assert exc_info.value.code == "forbidden_projection_key"
    assert (
        exc_info.value.path
        == f"scenarios[1].script_rules.<key>.{expected_norm}"
    )


def test_cross_batch_single_stage_natural_random_and_empty_partition() -> None:
    doc = _base_plan_dict()
    doc["batches"] = ["batch-2", "batch-1"]
    doc["arms"][0]["intervention_scope"] = "single_stage"
    doc["arms"][0]["stage_key"] = "review_revise"
    for arm in doc["arms"]:
        arm["randomness_protocol"] = "natural_random"
    for cell in doc["cells"]:
        cell["seed_requested"] = None
    doc["cells"][2]["batch_id"] = "batch-2"

    plan = c5_plan.freeze_plan(doc)
    assert plan["batches"] == ("batch-1", "batch-2")

    bot_b2 = c5_plan.project(plan, "bot", "batch-2")
    assert [c["cell_id"] for c in bot_b2["assigned_cells"]] == [
        "cell-core-b-r1"
    ]

    man_b2 = c5_plan.project(plan, "manuscript", "batch-2")
    assert man_b2["assigned_cells"] == ()
    assert man_b2["arms"] == ()
    assert man_b2["scenarios"] == ()
    assert (
        man_b2["assigned_cell_set_digest"]
        == audit_common.canonical_json_digest([])
    )


def test_error_messages_never_echo_untrusted_values() -> None:
    canary = "SECRET-CANARY-VALUE-999"

    # 1. Invalid ID value with canary.
    doc1 = _base_plan_dict()
    doc1["experiment_id"] = f"{canary} invalid space"
    with pytest.raises(c5_plan.PlanContractError) as exc1:
        c5_plan.freeze_plan(doc1)
    assert canary not in str(exc1.value)
    assert exc1.value.__cause__ is None

    # 2. Unexpected top-level key matching canary.
    doc2 = _base_plan_dict()
    doc2[canary] = "x"
    with pytest.raises(c5_plan.PlanContractError) as exc2:
        c5_plan.freeze_plan(doc2)
    assert canary not in str(exc2.value)
    assert exc2.value.__cause__ is None

    # 3. Space-free ID-matching canary as dynamic key inside script_rules.
    doc3 = _base_plan_dict()
    doc3["scenarios"][1]["script_rules"][canary] = {"Gold": "leak"}
    with pytest.raises(c5_plan.PlanContractError) as exc3:
        c5_plan.freeze_plan(doc3)
    assert exc3.value.path == "scenarios[1].script_rules.<key>.gold"
    assert exc3.value.__cause__ is None
    assert canary not in "".join(traceback.format_exception(exc3.value))

    # 4. Space-free ID-matching canary as dynamic key inside gold with NaN.
    doc4 = _base_plan_dict()
    doc4["scenarios"][0]["gold"][canary] = float("nan")
    with pytest.raises(c5_plan.PlanContractError) as exc4:
        c5_plan.freeze_plan(doc4)
    assert exc4.value.path == "scenarios[0].gold.<key>"
    assert exc4.value.__cause__ is None
    assert canary not in "".join(traceback.format_exception(exc4.value))

    # 5. Duplicate JSON key with canary suppressed via `from None`.
    _, _, _, trust, _, bind_bytes = _sample_trust_bundle()
    dup_bytes = f'{{"{canary}": 1, "{canary}": 2}}'.encode("utf-8")
    with pytest.raises(c5_plan.PlanContractError) as exc5:
        c5_plan.verify_projection_against_trust(dup_bytes, bind_bytes, trust)
    assert exc5.value.code == "duplicate_key"
    assert exc5.value.__cause__ is None
    assert canary not in "".join(traceback.format_exception(exc5.value))


def test_trust_lock_and_binding_verification() -> None:
    plan, proj, binding, trust, proj_bytes, bind_bytes = _sample_trust_bundle()

    validated_trust = c5_plan.validate_trust_lock(
        trust,
        expected_shas={
            "def_sha": "a" * 40,
            "plan_sha": "b" * 40,
            "producer_sha": "c" * 40,
            "reader_sha": "d" * 40,
        },
        now_ts="2026-12-20T00:00:00.000Z",
    )
    assert validated_trust["revoked"] is False

    verified_proj, verified_bind = c5_plan.verify_projection_against_trust(
        proj_bytes,
        bind_bytes,
        trust,
        now_ts="2026-12-20T00:00:00.000Z",
    )
    assert verified_proj["projection_digest"] == proj["projection_digest"]
    assert verified_bind["observation_id"] == "obs-synth-001"

    # 1. Revoked lock rejected.
    revoked_trust = c5_plan.build_trust_lock(
        **{**c5_plan.thaw_row(trust), "revoked": True}
    )
    with pytest.raises(c5_plan.PlanContractError) as exc_rev:
        c5_plan.validate_trust_lock(revoked_trust)
    assert (exc_rev.value.code, exc_rev.value.path) == (
        "revoked_trust_lock",
        "revoked",
    )
    with pytest.raises(c5_plan.PlanContractError) as exc_rev_v:
        c5_plan.verify_projection_against_trust(
            proj_bytes, bind_bytes, revoked_trust
        )
    assert exc_rev_v.value.code == "revoked_trust_lock"

    # 2. Expired and not-yet-valid locks rejected.
    with pytest.raises(c5_plan.PlanContractError) as exc_exp:
        c5_plan.verify_projection_against_trust(
            proj_bytes,
            bind_bytes,
            trust,
            now_ts="2026-12-26T00:00:00.001Z",
        )
    assert (exc_exp.value.code, exc_exp.value.path) == (
        "trust_lock_expired",
        "valid_until_ts",
    )
    with pytest.raises(c5_plan.PlanContractError) as exc_early:
        c5_plan.validate_trust_lock(
            trust, now_ts="2026-12-18T23:59:59.999Z"
        )
    assert (exc_early.value.code, exc_early.value.path) == (
        "trust_lock_not_yet_valid",
        "valid_from_ts",
    )

    # 3. Short SHA, uppercase SHA, empty expected_shas, mismatched SHA.
    for bad_sha in ("a" * 12, "A" * 40):
        bad_sha_dict = c5_plan.thaw_row(trust)
        bad_sha_dict["def_sha"] = bad_sha
        with pytest.raises(c5_plan.PlanContractError) as exc_sha:
            c5_plan.validate_trust_lock(bad_sha_dict)
        assert (exc_sha.value.code, exc_sha.value.path) == (
            "invalid_commit_sha",
            "def_sha",
        )

    with pytest.raises(c5_plan.PlanContractError) as exc_empty_sha:
        c5_plan.validate_trust_lock(trust, expected_shas={})
    assert (exc_empty_sha.value.code, exc_empty_sha.value.path) == (
        "empty_collection",
        "expected_shas",
    )

    with pytest.raises(c5_plan.PlanContractError) as exc_exp_sha:
        c5_plan.validate_trust_lock(
            trust, expected_shas={"producer_sha": "f" * 40}
        )
    assert (exc_exp_sha.value.code, exc_exp_sha.value.path) == (
        "commit_sha_mismatch",
        "producer_sha",
    )

    # 4. authority_generation=0 and bool-as-int in trust_lock rejected.
    bad_gen = c5_plan.thaw_row(trust)
    bad_gen["authority_generation"] = 0
    with pytest.raises(c5_plan.PlanContractError) as exc_gen0:
        c5_plan.validate_trust_lock(bad_gen)
    assert (exc_gen0.value.code, exc_gen0.value.path) == (
        "invalid_value",
        "authority_generation",
    )

    for int_field in ("authority_generation", "contract_version"):
        bad_bool = c5_plan.thaw_row(trust)
        bad_bool[int_field] = True
        with pytest.raises(c5_plan.PlanContractError) as exc_bool:
            c5_plan.validate_trust_lock(bad_bool)
        assert (exc_bool.value.code, exc_bool.value.path) == (
            "invalid_type",
            int_field,
        )

    # 5. Swapped self-consistent (projection, binding) pair rejected.
    other_raw = _base_plan_dict()
    other_raw["cells"][0]["seed_requested"] = 999
    other_plan = c5_plan.freeze_plan(other_raw)
    other_proj = c5_plan.project(other_plan, "bot", "batch-1")
    other_bind = c5_plan.build_binding(
        other_plan, other_proj, observation_id="obs-synth-001"
    )
    other_proj_bytes = audit_common.canonical_json_bytes(
        c5_plan.thaw_row(other_proj)
    )
    other_bind_bytes = audit_common.canonical_json_bytes(
        c5_plan.thaw_row(other_bind)
    )
    with pytest.raises(c5_plan.PlanContractError) as exc_swap:
        c5_plan.verify_projection_against_trust(
            other_proj_bytes, other_bind_bytes, trust
        )
    assert exc_swap.value.code == "trust_binding_mismatch"

    with pytest.raises(c5_plan.PlanContractError) as exc_pswap:
        c5_plan.verify_projection_against_trust(
            other_proj_bytes, bind_bytes, trust
        )
    assert exc_pswap.value.code == "trust_projection_mismatch"

    # 6. Strict JSON rejects duplicate keys, BOM, NaN, Infinity, surrogates.
    for bad_bytes, exp_code in (
        (b'{"schema_version": 1, "schema_version": 1}', "duplicate_key"),
        (b"\xef\xbb\xbf" + proj_bytes, "invalid_json"),
        (b'{"schema_version": NaN}', "invalid_json"),
        (b'{"schema_version": Infinity}', "invalid_json"),
        (b'{"a": "\\uD800"}', "invalid_json"),
    ):
        with pytest.raises(c5_plan.PlanContractError) as exc_bad:
            c5_plan.verify_projection_against_trust(
                bad_bytes, bind_bytes, trust
            )
        assert (exc_bad.value.code, exc_bad.value.path) == (
            exp_code,
            "projection",
        )
        assert exc_bad.value.__cause__ is None

    # 7. Invalid validity window & invalid calendar date rejected.
    bad_window = c5_plan.thaw_row(trust)
    bad_window["valid_until_ts"] = bad_window["valid_from_ts"]
    with pytest.raises(c5_plan.PlanContractError) as exc_win:
        c5_plan.validate_trust_lock(bad_window)
    assert (exc_win.value.code, exc_win.value.path) == (
        "invalid_validity_window",
        "valid_until_ts",
    )

    bad_date = c5_plan.thaw_row(trust)
    bad_date["valid_until_ts"] = "2026-02-30T00:00:00.000Z"
    with pytest.raises(c5_plan.PlanContractError) as exc_date:
        c5_plan.validate_trust_lock(bad_date)
    assert (exc_date.value.code, exc_date.value.path) == (
        "invalid_timestamp",
        "valid_until_ts",
    )
    assert exc_date.value.__cause__ is None

    # 8. Tampered projection with forbidden key rejected (case-insensitive).
    tampered = c5_plan.thaw_row(proj)
    tampered["scenarios"][0]["Gold"] = {"leak": True}
    tampered_bytes = audit_common.canonical_json_bytes(tampered)
    with pytest.raises(c5_plan.PlanContractError) as exc_leak:
        c5_plan.verify_projection_against_trust(
            tampered_bytes, bind_bytes, trust
        )
    assert (exc_leak.value.code, exc_leak.value.path) == (
        "forbidden_projection_key",
        "scenarios[0].gold",
    )

    # 9. build_binding and project reject mismatched or invalid args.
    with pytest.raises(c5_plan.PlanContractError) as exc_bind_mis:
        c5_plan.build_binding(plan, other_proj, observation_id="obs-synth-001")
    assert exc_bind_mis.value.code == "projection_plan_mismatch"

    with pytest.raises(c5_plan.PlanContractError) as exc_exec:
        c5_plan.project(plan, "unknown_exec", "batch-1")
    assert (exc_exec.value.code, exc_exec.value.path) == (
        "invalid_executor",
        "executor",
    )

    with pytest.raises(c5_plan.PlanContractError) as exc_batch:
        c5_plan.project(plan, "bot", "batch-missing")
    assert (exc_batch.value.code, exc_batch.value.path) == (
        "unknown_batch_id",
        "batch",
    )


def test_authority_generation_anti_replay_and_idempotent_claims() -> None:
    _, proj, _, lock_g1, proj_bytes, bind_bytes = _sample_trust_bundle()
    lock_g1_revoked = c5_plan.build_trust_lock(
        **{**c5_plan.thaw_row(lock_g1), "revoked": True}
    )
    lock_g2 = c5_plan.build_trust_lock(
        **{
            **c5_plan.thaw_row(lock_g1),
            "authority_generation": 2,
            "holder_ref": "holder-synth-bot-02",
        }
    )
    lock_g1_conflict = c5_plan.build_trust_lock(
        **{
            **c5_plan.thaw_row(lock_g1),
            "holder_ref": "holder-synth-impostor",
        }
    )
    other_partition_g9 = c5_plan.build_trust_lock(
        **{
            **c5_plan.thaw_row(lock_g1),
            "observation_id": "obs-synth-other",
            "authority_generation": 9,
        }
    )

    # 1. Exact active 5-tuple returns original registered state idempotently.
    claimed = c5_plan.lookup_trust_claim(
        [other_partition_g9, lock_g1], lock_g1
    )
    assert c5_plan.thaw_row(claimed) == c5_plan.thaw_row(lock_g1)
    validated = c5_plan.validate_trust_lock(
        lock_g1, registry=[other_partition_g9, lock_g1]
    )
    assert validated["authority_generation"] == 1

    # 2. Registry revoked gen 1 rejects stale `revoked: false` copy.
    with pytest.raises(c5_plan.PlanContractError) as exc_rev:
        c5_plan.lookup_trust_claim([lock_g1_revoked], lock_g1)
    assert (exc_rev.value.code, exc_rev.value.path) == (
        "revoked_trust_lock",
        "revoked",
    )
    with pytest.raises(c5_plan.PlanContractError) as exc_rev_v:
        c5_plan.verify_projection_against_trust(
            proj_bytes, bind_bytes, lock_g1, registry=[lock_g1_revoked]
        )
    assert (exc_rev_v.value.code, exc_rev_v.value.path) == (
        "revoked_trust_lock",
        "revoked",
    )

    # 3. Same 5-tuple with altered content raises trust_lock_conflict.
    with pytest.raises(c5_plan.PlanContractError) as exc_conf:
        c5_plan.lookup_trust_claim([lock_g1], lock_g1_conflict)
    assert exc_conf.value.code == "trust_lock_conflict"

    # 4. Higher generation in same partition rejects stale gen 1 even if
    # gen 1 snapshot says revoked=False.
    with pytest.raises(c5_plan.PlanContractError) as exc_stale:
        c5_plan.lookup_trust_claim([lock_g1, lock_g2], lock_g1)
    assert (exc_stale.value.code, exc_stale.value.path) == (
        "stale_authority_generation",
        "authority_generation",
    )
    with pytest.raises(c5_plan.PlanContractError) as exc_stale_v:
        c5_plan.verify_projection_against_trust(
            proj_bytes, bind_bytes, lock_g1, registry=[lock_g2]
        )
    assert (exc_stale_v.value.code, exc_stale_v.value.path) == (
        "stale_authority_generation",
        "authority_generation",
    )

    # 5. New higher generation succeeds against prior generation in registry.
    v_proj, _ = c5_plan.verify_projection_against_trust(
        proj_bytes, bind_bytes, lock_g2, registry=[lock_g1_revoked]
    )
    assert v_proj["projection_digest"] == proj["projection_digest"]

    # 6. min_authority_generation and revoked_generations enforced directly.
    with pytest.raises(c5_plan.PlanContractError) as exc_min:
        c5_plan.validate_trust_lock(lock_g1, min_authority_generation=2)
    assert (exc_min.value.code, exc_min.value.path) == (
        "stale_authority_generation",
        "authority_generation",
    )

    with pytest.raises(c5_plan.PlanContractError) as exc_rgen:
        c5_plan.verify_projection_against_trust(
            proj_bytes, bind_bytes, lock_g1, revoked_generations={1}
        )
    assert (exc_rgen.value.code, exc_rgen.value.path) == (
        "revoked_trust_lock",
        "authority_generation",
    )


def test_validate_projection_edge_cases() -> None:
    _, proj, _, _, _, _ = _sample_trust_bundle()

    # Non-dict root fails with invalid_type (even if list holds forbidden key).
    with pytest.raises(c5_plan.PlanContractError) as exc_root:
        c5_plan.validate_projection([{"gold": 1}])  # type: ignore[arg-type]
    assert (exc_root.value.code, exc_root.value.path) == ("invalid_type", "$")

    # Out-of-order assigned_cells rejected.
    unordered_cells = c5_plan.thaw_row(proj)
    unordered_cells["assigned_cells"] = list(
        reversed(unordered_cells["assigned_cells"])
    )
    with pytest.raises(c5_plan.PlanContractError) as exc_oc:
        c5_plan.validate_projection(unordered_cells)
    assert (exc_oc.value.code, exc_oc.value.path) == (
        "projection_order_invalid",
        "assigned_cells",
    )

    # Out-of-order arms rejected.
    unordered_arms = c5_plan.thaw_row(proj)
    unordered_arms["arms"] = list(reversed(unordered_arms["arms"]))
    with pytest.raises(c5_plan.PlanContractError) as exc_oa:
        c5_plan.validate_projection(unordered_arms)
    assert (exc_oa.value.code, exc_oa.value.path) == (
        "projection_order_invalid",
        "arms",
    )

    # Stray unreferenced arm rejected.
    stray_arm = c5_plan.thaw_row(proj)
    extra_arm = copy.deepcopy(stray_arm["arms"][0])
    extra_arm["arm_id"] = "arm-zzz-unused"
    stray_arm["arms"].append(extra_arm)
    with pytest.raises(c5_plan.PlanContractError) as exc_sa:
        c5_plan.validate_projection(stray_arm)
    assert (exc_sa.value.code, exc_sa.value.path) == (
        "projection_reference_mismatch",
        "arms",
    )

    # Stray unreferenced scenario rejected.
    stray_sc = c5_plan.thaw_row(proj)
    extra_sc = copy.deepcopy(stray_sc["scenarios"][0])
    extra_sc["scenario_id"] = "sc-zzz-unused"
    stray_sc["scenarios"].append(extra_sc)
    with pytest.raises(c5_plan.PlanContractError) as exc_ss:
        c5_plan.validate_projection(stray_sc)
    assert (exc_ss.value.code, exc_ss.value.path) == (
        "projection_reference_mismatch",
        "scenarios",
    )


def test_additional_reference_and_pairing_rejections() -> None:
    doc_arm = _base_plan_dict()
    doc_arm["cells"][0]["arm_id"] = "arm-nonexistent"
    with pytest.raises(c5_plan.PlanContractError) as exc_arm:
        c5_plan.freeze_plan(doc_arm)
    assert (exc_arm.value.code, exc_arm.value.path) == (
        "unknown_arm_id",
        "cells[0].arm_id",
    )

    doc_pair_arm = _base_plan_dict()
    doc_pair_arm["comparisons"][0]["planned_cell_pairs"][0] = {
        "left_cell_id": "cell-core-b-r1",
        "right_cell_id": "cell-core-a-r1",
    }
    with pytest.raises(c5_plan.PlanContractError) as exc_pa:
        c5_plan.freeze_plan(doc_pair_arm)
    assert (exc_pa.value.code, exc_pa.value.path) == (
        "pair_arm_mismatch",
        "comparisons[0].planned_cell_pairs[0].left_cell_id",
    )

    doc_pair_rep = _base_plan_dict()
    doc_pair_rep["comparisons"][0]["planned_cell_pairs"][0] = {
        "left_cell_id": "cell-core-a-r1",
        "right_cell_id": "cell-core-b-r2",
    }
    with pytest.raises(c5_plan.PlanContractError) as exc_pr:
        c5_plan.freeze_plan(doc_pair_rep)
    assert (exc_pr.value.code, exc_pr.value.path) == (
        "pair_key_mismatch",
        "comparisons[0].planned_cell_pairs[0]",
    )

    doc_nan = _base_plan_dict()
    doc_nan["scenarios"][0]["gold"]["score"] = float("nan")
    with pytest.raises(c5_plan.PlanContractError) as exc_nan:
        c5_plan.freeze_plan(doc_nan)
    assert (exc_nan.value.code, exc_nan.value.path) == (
        "invalid_type",
        "scenarios[0].gold.<key>",
    )


def test_fixture_pack_matches_verbatim() -> None:
    semantics = FIXTURE_DIR / "semantics.md"
    assert semantics.is_file() and semantics.stat().st_size > 200

    plan_raw = _load_fixture_json("plan.json")
    proj_raw = _load_fixture_json("projection.json")
    expected = _load_fixture_json("expected.json")

    # Independent digest checks directly via audit_common on stripped JSON.
    plan_body = {k: v for k, v in plan_raw.items() if k != "plan_digest"}
    proj_body = {k: v for k, v in proj_raw.items() if k != "projection_digest"}
    assert audit_common.canonical_json_digest(plan_body) == (
        expected["plan_digest"]
    )
    assert audit_common.canonical_json_digest(proj_body) == (
        expected["projection_digest"]
    )
    assert audit_common.canonical_json_digest(
        [c["cell_id"] for c in proj_raw["assigned_cells"]]
    ) == expected["assigned_cell_set_digest"]

    plan = c5_plan.freeze_plan(plan_raw)
    assert plan["plan_digest"] == expected["plan_digest"]
    assert len(plan["comparisons"]) == expected["expected_comparison_count"]

    bot_proj = c5_plan.project(plan, "bot", "batch-1")
    man_proj = c5_plan.project(plan, "manuscript", "batch-1")

    assert c5_plan.thaw_row(bot_proj) == proj_raw
    assert bot_proj["projection_digest"] == expected["projection_digest"]
    assert (
        bot_proj["assigned_cell_set_digest"]
        == expected["assigned_cell_set_digest"]
    )
    assert [c["cell_id"] for c in bot_proj["assigned_cells"]] == expected[
        "bot_cell_ids"
    ]
    assert [c["cell_id"] for c in man_proj["assigned_cells"]] == expected[
        "manuscript_cell_ids"
    ]
    assert [a["arm_id"] for a in bot_proj["arms"]] == expected["bot_arm_ids"]
    assert [s["scenario_id"] for s in bot_proj["scenarios"]] == expected[
        "bot_scenario_ids"
    ]
    assert expected["forbidden_keys_absent"] is True
    assert not (
        c5_plan.FORBIDDEN_PROJECTION_KEYS
        & {k.lower() for k in _collect_all_keys(bot_proj)}
    )

    trust_sample = c5_plan.validate_trust_lock(
        expected["trust_lock_sample"],
        now_ts="2026-12-20T00:00:00.000Z",
    )
    binding = c5_plan.build_binding(
        plan,
        bot_proj,
        observation_id=trust_sample["observation_id"],
    )
    verified_proj, verified_bind = c5_plan.verify_projection_against_trust(
        (FIXTURE_DIR / "projection.json").read_bytes(),
        audit_common.canonical_json_bytes(c5_plan.thaw_row(binding)),
        trust_sample,
        now_ts="2026-12-20T00:00:00.000Z",
    )
    assert verified_proj["projection_digest"] == expected["projection_digest"]
    assert verified_bind["plan_digest"] == expected["plan_digest"]


def test_python_minus_s_stdlib_only_import() -> None:
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import scripts.c5_plan as m; assert m.SCHEMA_VERSION == 1",
        ],
        cwd=os.fspath(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
