"""Manuscript C5 research manifest, sparse cells, blind projection, trust lock.

Stdlib-only module (plus ``scripts.audit_common``) implementing the C5 plan
protocol (``c5-plan-v1``): strict validation and canonical freezing of research
manifests, disjoint executor-batch partitioning, whitelisted blind execution
projections, external binding receipts, and pre-registered trust-lock checks
with authority-generation anti-replay semantics.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
import math
from pathlib import Path
import re
import sys
from types import MappingProxyType
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common

SCHEMA_VERSION = 1
PROJECTION_PROTOCOL_VERSION = "c5-plan-v1"

ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$", re.ASCII)
SHA256_PATTERN = re.compile(r"^[a-f0-9]{64}$", re.ASCII)
COMMIT_SHA_PATTERN = re.compile(r"^[a-f0-9]{40}$", re.ASCII)
TS_PATTERN = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$",
    re.ASCII,
)

FORBIDDEN_PROJECTION_KEYS: frozenset[str] = frozenset({
    "arm_a_id", "arm_b_id", "arm_label_private", "blind_key",
    "comparison_id", "comparisons", "evaluation_labels",
    "evaluation_protocol", "gold", "ground_truth", "judgments",
    "left_cell_id", "partner_cell_id", "planned_cell_pairs",
    "reviewers", "right_cell_id", "rubric", "scores",
    "standard_answer", "verdicts",
})

ALLOWED_EXECUTORS: frozenset[str] = frozenset({"bot", "manuscript"})
ALLOWED_INTERVENTION_SCOPES: frozenset[str] = frozenset({
    "none", "full_workflow", "single_stage", "external_nl2sql",
})
ALLOWED_TARGET_FACTORS: frozenset[str] = frozenset({
    "model", "workflow", "retrieval_mode", "internal_rerank",
    "external_rerank", "nl2sql_service", "stage_intervention",
})
ALLOWED_COMPARISON_UNITS: frozenset[str] = frozenset({
    "local_stage", "downstream", "single_turn", "multi_turn",
})
ALLOWED_EXECUTION_MODES: frozenset[str] = frozenset({
    "product_baseline", "controlled_experiment",
})
ALLOWED_ENTRY_MODES: frozenset[str] = frozenset({
    "direct_agent", "expert_auto",
})
ALLOWED_EVIDENCE_MODES: frozenset[str] = frozenset({
    "none", "fixed_evidence", "matched_retrieval_autonomous",
})
ALLOWED_RANDOMNESS_PROTOCOLS: frozenset[str] = frozenset({
    "seed_controlled", "natural_random",
})
ALLOWED_INPUT_STRATA: frozenset[str] = frozenset({
    "baseline", "candidate", "independent", "none",
})
ALLOWED_COHORT_TIERS: frozenset[str] = frozenset({
    "core", "stratified_extension",
})
ALLOWED_EVALUATION_FORMS: frozenset[str] = frozenset({
    "single_answer", "joint_blind",
})
ALLOWED_TRUST_SCOPES: frozenset[str] = frozenset({
    "offline_synthetic", "controlled_real",
})
ALLOWED_BUDGET_UNITS: frozenset[str] = frozenset({"actual_outbound_attempt"})
_COMMIT_SHA_FIELDS: frozenset[str] = frozenset({
    "def_sha", "plan_sha", "producer_sha", "reader_sha",
})

_PLAN_REQUIRED_KEYS: frozenset[str] = frozenset({
    "schema_version", "plan_protocol_version", "experiment_id",
    "plan_version", "batches", "arms", "scenarios", "cells", "comparisons",
    "retry_and_output_rules", "evaluation_protocol", "stopping_rules",
})
_PLAN_OPTIONAL_KEYS: frozenset[str] = frozenset({"plan_digest"})
_ARM_PUBLIC_KEYS: frozenset[str] = frozenset({
    "arm_id", "requested_config", "workflow_profile", "model_profile",
    "intervention_scope", "stage_key", "evidence_mode", "execution_mode",
    "entry_mode", "randomness_protocol",
})
_ARM_PLAN_KEYS: frozenset[str] = _ARM_PUBLIC_KEYS | {"arm_label_private"}
_BUDGET_POLICY_KEYS: frozenset[str] = frozenset({
    "turn_tool_cap", "scenario_tool_cap", "max_turns", "unit",
})
_SCENARIO_PUBLIC_KEYS: frozenset[str] = frozenset({
    "scenario_id", "question_id", "input_source_stratum", "initial_goal_id",
    "initial_goal_digest", "material_refs", "script_digest", "script_rules",
    "budget_policy",
})
_SCENARIO_PLAN_KEYS: frozenset[str] = _SCENARIO_PUBLIC_KEYS | {
    "gold", "reviewers",
}
_CELL_PUBLIC_KEYS: frozenset[str] = frozenset({
    "cell_id", "scenario_id", "replicate_id", "arm_id", "cohort_tier",
    "sampling_rule_id", "seed_requested",
})
_CELL_PLAN_KEYS: frozenset[str] = _CELL_PUBLIC_KEYS | {
    "batch_id", "executor_repo",
}
_COMPARISON_KEYS: frozenset[str] = frozenset({
    "comparison_id", "arm_a_id", "arm_b_id", "comparison_unit",
    "target_factor", "allowed_changed_fields", "expected_direction",
    "applicable_stages", "non_target_constraints", "planned_cell_pairs",
})
_CELL_PAIR_KEYS: frozenset[str] = frozenset({"left_cell_id", "right_cell_id"})
_RETRY_RULES_KEYS: frozenset[str] = frozenset({
    "max_business_attempts", "canonical_output_role", "allow_unplanned_rerun",
})
_EVAL_PROTOCOL_KEYS: frozenset[str] = frozenset({
    "protocol_version", "evaluation_form", "scorer_version",
    "blinding_version",
})
_STOPPING_RULES_KEYS: frozenset[str] = frozenset({
    "halt_on_drift", "halt_on_budget_unknown",
    "max_consecutive_infra_failures",
})
_PROJECTION_KEYS: frozenset[str] = frozenset({
    "schema_version", "projection_protocol_version", "experiment_id",
    "plan_digest", "executor_repo", "batch_id", "assigned_cell_set_digest",
    "assigned_cells", "arms", "scenarios", "retry_and_output_rules",
    "stopping_rules", "projection_digest",
})
_SAFE_PROJECTION_SCHEMA_KEYS: frozenset[str] = (
    _PROJECTION_KEYS | _ARM_PUBLIC_KEYS | _SCENARIO_PUBLIC_KEYS
    | _CELL_PUBLIC_KEYS | _BUDGET_POLICY_KEYS | _RETRY_RULES_KEYS
    | _STOPPING_RULES_KEYS
)
_BINDING_KEYS: frozenset[str] = frozenset({
    "schema_version", "projection_protocol_version", "experiment_id",
    "executor_repo", "batch_id", "observation_id", "plan_digest",
    "projection_digest",
})
_TRUST_LOCK_KEYS: frozenset[str] = frozenset({
    "schema_version", "experiment_id", "executor_repo", "batch_id",
    "observation_id", "authority_generation", "holder_ref", "def_sha",
    "plan_sha", "producer_sha", "reader_sha", "contract_version",
    "projection_protocol_version", "plan_digest", "projection_digest",
    "allowed_scope", "valid_from_ts", "valid_until_ts", "revoked",
})

Row = Mapping[str, Any]
Rows = tuple[Row, ...]


class PlanContractError(ValueError):
    """Contract violation with a stable error code and safe field path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


def _join(parent: str, field: str) -> str:
    return field if parent == "$" else f"{parent}.{field}"


def freeze_row(value: Any) -> Any:
    """Recursively freeze mappings and sequences into immutable snapshots."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PlanContractError("invalid_type", "$")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise PlanContractError("invalid_type", "$")
            frozen[key] = freeze_row(item)
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(freeze_row(item) for item in value)
    raise PlanContractError("invalid_type", "$")


def thaw_row(value: Any) -> Any:
    """Recursively convert frozen snapshots into plain dicts and lists."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PlanContractError("invalid_type", "$")
        return value
    if isinstance(value, Mapping):
        plain: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise PlanContractError("invalid_type", "$")
            plain[key] = thaw_row(item)
        return plain
    if isinstance(value, (list, tuple)):
        return [thaw_row(item) for item in value]
    raise PlanContractError("invalid_type", "$")


def _req_map(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(
        isinstance(k, str) for k in value
    ):
        raise PlanContractError("invalid_type", path)
    return value


def _closed(
    obj: Any,
    required: frozenset[str],
    path: str,
    *,
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    mapping = _req_map(obj, path)
    keys = set(mapping)
    if keys - (required | optional):
        raise PlanContractError("unexpected_field", path)
    missing = sorted(required - keys)
    if missing:
        raise PlanContractError("missing_field", _join(path, missing[0]))
    return mapping


def _req_seq(
    value: Any, path: str, *, non_empty: bool = False
) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, (list, tuple)
    ):
        raise PlanContractError("invalid_type", path)
    if non_empty and not value:
        raise PlanContractError("empty_collection", path)
    return value


def _req_int(value: Any, path: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PlanContractError("invalid_type", path)
    if minimum is not None and value < minimum:
        raise PlanContractError("invalid_value", path)
    return value


def _req_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise PlanContractError("invalid_type", path)
    return value


def _req_str(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise PlanContractError("invalid_type", path)
    try:
        value.encode("utf-8", "strict")
    except UnicodeEncodeError:
        raise PlanContractError("invalid_value", path) from None
    return value


def _req_non_empty_str(value: Any, path: str) -> str:
    text = _req_str(value, path)
    if not text.strip():
        raise PlanContractError("invalid_value", path)
    return text


def _req_id(value: Any, path: str) -> str:
    text = _req_str(value, path)
    if not ID_PATTERN.fullmatch(text):
        raise PlanContractError("invalid_id", path)
    return text


def _req_sha256(value: Any, path: str) -> str:
    text = _req_str(value, path)
    if not SHA256_PATTERN.fullmatch(text):
        raise PlanContractError("invalid_sha256", path)
    try:
        return audit_common.validate_sha256_hex(text)
    except ValueError:
        raise PlanContractError("invalid_sha256", path) from None


def _req_commit_sha(value: Any, path: str) -> str:
    text = _req_str(value, path)
    if not COMMIT_SHA_PATTERN.fullmatch(text):
        raise PlanContractError("invalid_commit_sha", path)
    return text


def _req_ts(value: Any, path: str) -> tuple[str, datetime]:
    text = _req_str(value, path)
    if not TS_PATTERN.fullmatch(text):
        raise PlanContractError("invalid_timestamp", path)
    try:
        return text, datetime.fromisoformat(f"{text[:-1]}+00:00")
    except ValueError:
        raise PlanContractError("invalid_timestamp", path) from None


def _req_enum(
    value: Any, allowed: frozenset[str], code: str, path: str
) -> str:
    text = _req_str(value, path)
    if text not in allowed:
        raise PlanContractError(code, path)
    return text


def _validate_json_value(
    value: Any, path: str, *, forbid_projection_keys: bool = False
) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PlanContractError("invalid_type", path)
        return value
    if isinstance(value, str):
        return _req_str(value, path)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            k = _req_str(key, path)
            lowered = k.lower()
            if (
                forbid_projection_keys
                and lowered in FORBIDDEN_PROJECTION_KEYS
            ):
                raise PlanContractError(
                    "forbidden_projection_key", _join(path, lowered)
                )
            out[k] = _validate_json_value(
                item,
                _join(path, "<key>"),
                forbid_projection_keys=forbid_projection_keys,
            )
        return out
    if isinstance(value, (list, tuple)):
        return [
            _validate_json_value(
                item,
                f"{path}[{idx}]",
                forbid_projection_keys=forbid_projection_keys,
            )
            for idx, item in enumerate(value)
        ]
    raise PlanContractError("invalid_type", path)


def _assert_no_forbidden_keys(
    node: Any, path: str = "$", *, in_open_map: bool = False
) -> None:
    if isinstance(node, Mapping):
        for key, value in node.items():
            if not isinstance(key, str):
                raise PlanContractError("invalid_type", path)
            lowered = key.lower()
            if lowered in FORBIDDEN_PROJECTION_KEYS:
                raise PlanContractError(
                    "forbidden_projection_key", _join(path, lowered)
                )
            if not in_open_map and key in _SAFE_PROJECTION_SCHEMA_KEYS:
                child_seg = key
                child_open = key == "script_rules"
            else:
                child_seg = "<key>"
                child_open = True
            _assert_no_forbidden_keys(
                value, _join(path, child_seg), in_open_map=child_open
            )
    elif isinstance(node, (list, tuple)):
        for idx, item in enumerate(node):
            _assert_no_forbidden_keys(
                item, f"{path}[{idx}]", in_open_map=in_open_map
            )


def _val_schema_ver(value: Any, path: str) -> int:
    ver = _req_int(value, path)
    if ver != SCHEMA_VERSION:
        raise PlanContractError("invalid_schema_version", path)
    return ver


def _val_proto_ver(value: Any, path: str) -> str:
    proto = _req_str(value, path)
    if proto != PROJECTION_PROTOCOL_VERSION:
        raise PlanContractError("invalid_protocol_version", path)
    return proto


def _val_budget_policy(raw: Any, path: str) -> dict[str, Any]:
    m = _closed(raw, _BUDGET_POLICY_KEYS, path)
    return {
        "turn_tool_cap": _req_int(
            m["turn_tool_cap"], _join(path, "turn_tool_cap"), minimum=0
        ),
        "scenario_tool_cap": _req_int(
            m["scenario_tool_cap"],
            _join(path, "scenario_tool_cap"),
            minimum=0,
        ),
        "max_turns": _req_int(
            m["max_turns"], _join(path, "max_turns"), minimum=1
        ),
        "unit": _req_enum(
            m["unit"],
            ALLOWED_BUDGET_UNITS,
            "invalid_budget_unit",
            _join(path, "unit"),
        ),
    }


def _val_retry_rules(raw: Any, path: str) -> dict[str, Any]:
    m = _closed(raw, _RETRY_RULES_KEYS, path)
    rerun_path = _join(path, "allow_unplanned_rerun")
    if _req_bool(m["allow_unplanned_rerun"], rerun_path) is not False:
        raise PlanContractError("unplanned_rerun_forbidden", rerun_path)
    return {
        "max_business_attempts": _req_int(
            m["max_business_attempts"],
            _join(path, "max_business_attempts"),
            minimum=1,
        ),
        "canonical_output_role": _req_id(
            m["canonical_output_role"], _join(path, "canonical_output_role")
        ),
        "allow_unplanned_rerun": False,
    }


def _val_eval_protocol(raw: Any, path: str) -> dict[str, Any]:
    m = _closed(raw, _EVAL_PROTOCOL_KEYS, path)
    return {
        "protocol_version": _req_id(
            m["protocol_version"], _join(path, "protocol_version")
        ),
        "evaluation_form": _req_enum(
            m["evaluation_form"],
            ALLOWED_EVALUATION_FORMS,
            "invalid_evaluation_form",
            _join(path, "evaluation_form"),
        ),
        "scorer_version": _req_id(
            m["scorer_version"], _join(path, "scorer_version")
        ),
        "blinding_version": _req_id(
            m["blinding_version"], _join(path, "blinding_version")
        ),
    }


def _val_stopping_rules(raw: Any, path: str) -> dict[str, Any]:
    m = _closed(raw, _STOPPING_RULES_KEYS, path)
    return {
        "halt_on_drift": _req_bool(
            m["halt_on_drift"], _join(path, "halt_on_drift")
        ),
        "halt_on_budget_unknown": _req_bool(
            m["halt_on_budget_unknown"], _join(path, "halt_on_budget_unknown")
        ),
        "max_consecutive_infra_failures": _req_int(
            m["max_consecutive_infra_failures"],
            _join(path, "max_consecutive_infra_failures"),
            minimum=1,
        ),
    }


def _val_arm(raw: Any, path: str, *, include_private: bool) -> dict[str, Any]:
    m = _closed(
        raw, _ARM_PLAN_KEYS if include_private else _ARM_PUBLIC_KEYS, path
    )
    scope = _req_enum(
        m["intervention_scope"],
        ALLOWED_INTERVENTION_SCOPES,
        "invalid_intervention_scope",
        _join(path, "intervention_scope"),
    )
    stage_path = _join(path, "stage_key")
    if scope == "single_stage":
        if m["stage_key"] is None:
            raise PlanContractError("stage_key_required", stage_path)
        stage_key: str | None = _req_id(m["stage_key"], stage_path)
    else:
        if m["stage_key"] is not None:
            raise PlanContractError("stage_key_forbidden", stage_path)
        stage_key = None

    arm: dict[str, Any] = {
        "arm_id": _req_id(m["arm_id"], _join(path, "arm_id")),
        "requested_config": _req_id(
            m["requested_config"], _join(path, "requested_config")
        ),
        "workflow_profile": _req_id(
            m["workflow_profile"], _join(path, "workflow_profile")
        ),
        "model_profile": _req_id(
            m["model_profile"], _join(path, "model_profile")
        ),
        "intervention_scope": scope,
        "stage_key": stage_key,
        "evidence_mode": _req_enum(
            m["evidence_mode"],
            ALLOWED_EVIDENCE_MODES,
            "invalid_evidence_mode",
            _join(path, "evidence_mode"),
        ),
        "execution_mode": _req_enum(
            m["execution_mode"],
            ALLOWED_EXECUTION_MODES,
            "invalid_execution_mode",
            _join(path, "execution_mode"),
        ),
        "entry_mode": _req_enum(
            m["entry_mode"],
            ALLOWED_ENTRY_MODES,
            "invalid_entry_mode",
            _join(path, "entry_mode"),
        ),
        "randomness_protocol": _req_enum(
            m["randomness_protocol"],
            ALLOWED_RANDOMNESS_PROTOCOLS,
            "invalid_randomness_protocol",
            _join(path, "randomness_protocol"),
        ),
    }
    if include_private:
        arm["arm_label_private"] = _req_non_empty_str(
            m["arm_label_private"], _join(path, "arm_label_private")
        )
    return arm


def _val_scenario(
    raw: Any, path: str, *, include_private: bool
) -> dict[str, Any]:
    m = _closed(
        raw,
        _SCENARIO_PLAN_KEYS if include_private else _SCENARIO_PUBLIC_KEYS,
        path,
    )
    refs_path = _join(path, "material_refs")
    material_refs = [
        _req_id(item, f"{refs_path}[{idx}]")
        for idx, item in enumerate(_req_seq(m["material_refs"], refs_path))
    ]
    sd_path = _join(path, "script_digest")
    script_digest = (
        None
        if m["script_digest"] is None
        else _req_sha256(m["script_digest"], sd_path)
    )
    rules_path = _join(path, "script_rules")
    if m["script_rules"] is None:
        script_rules: dict[str, Any] | None = None
    else:
        _req_map(m["script_rules"], rules_path)
        script_rules = _validate_json_value(
            m["script_rules"], rules_path, forbid_projection_keys=True
        )

    sc: dict[str, Any] = {
        "scenario_id": _req_id(m["scenario_id"], _join(path, "scenario_id")),
        "question_id": _req_id(m["question_id"], _join(path, "question_id")),
        "input_source_stratum": _req_enum(
            m["input_source_stratum"],
            ALLOWED_INPUT_STRATA,
            "invalid_input_stratum",
            _join(path, "input_source_stratum"),
        ),
        "initial_goal_id": _req_id(
            m["initial_goal_id"], _join(path, "initial_goal_id")
        ),
        "initial_goal_digest": _req_sha256(
            m["initial_goal_digest"], _join(path, "initial_goal_digest")
        ),
        "material_refs": material_refs,
        "script_digest": script_digest,
        "script_rules": script_rules,
        "budget_policy": _val_budget_policy(
            m["budget_policy"], _join(path, "budget_policy")
        ),
    }
    if include_private:
        sc["gold"] = _validate_json_value(m["gold"], _join(path, "gold"))
        rev_path = _join(path, "reviewers")
        sc["reviewers"] = [
            _validate_json_value(item, f"{rev_path}[{idx}]")
            for idx, item in enumerate(_req_seq(m["reviewers"], rev_path))
        ]
    return sc


def _val_cell_common(
    m: Mapping[str, Any],
    path: str,
    arms_by_id: Mapping[str, Mapping[str, Any]],
    scenarios_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    cell_id = _req_id(m["cell_id"], _join(path, "cell_id"))
    sc_path = _join(path, "scenario_id")
    scenario_id = _req_id(m["scenario_id"], sc_path)
    if scenario_id not in scenarios_by_id:
        raise PlanContractError("unknown_scenario_id", sc_path)
    replicate_id = _req_id(m["replicate_id"], _join(path, "replicate_id"))
    arm_path = _join(path, "arm_id")
    arm_id = _req_id(m["arm_id"], arm_path)
    if arm_id not in arms_by_id:
        raise PlanContractError("unknown_arm_id", arm_path)

    tier = _req_enum(
        m["cohort_tier"],
        ALLOWED_COHORT_TIERS,
        "invalid_cohort_tier",
        _join(path, "cohort_tier"),
    )
    samp_path = _join(path, "sampling_rule_id")
    if tier == "stratified_extension":
        if m["sampling_rule_id"] is None:
            raise PlanContractError("sampling_rule_required", samp_path)
        sampling_rule_id: str | None = _req_id(
            m["sampling_rule_id"], samp_path
        )
    else:
        if m["sampling_rule_id"] is not None:
            raise PlanContractError("sampling_rule_forbidden", samp_path)
        sampling_rule_id = None

    seed_path = _join(path, "seed_requested")
    if arms_by_id[arm_id]["randomness_protocol"] == "seed_controlled":
        if m["seed_requested"] is None:
            raise PlanContractError("seed_required", seed_path)
        seed_requested: int | None = _req_int(
            m["seed_requested"], seed_path, minimum=0
        )
    else:
        if m["seed_requested"] is not None:
            raise PlanContractError("seed_forbidden", seed_path)
        seed_requested = None

    return {
        "cell_id": cell_id,
        "scenario_id": scenario_id,
        "replicate_id": replicate_id,
        "arm_id": arm_id,
        "cohort_tier": tier,
        "sampling_rule_id": sampling_rule_id,
        "seed_requested": seed_requested,
    }


def _val_sorted_unique(
    raw: Any, path: str, *, non_empty: bool, as_ids: bool
) -> list[str]:
    seq = _req_seq(raw, path, non_empty=non_empty)
    seen: set[str] = set()
    for idx, elem in enumerate(seq):
        ep = f"{path}[{idx}]"
        text = _req_id(elem, ep) if as_ids else _req_non_empty_str(elem, ep)
        if text in seen:
            raise PlanContractError("duplicate_item", ep)
        seen.add(text)
    return sorted(seen)


def _val_comparisons(
    raw_comparisons: Any,
    arms_by_id: Mapping[str, Mapping[str, Any]],
    scenarios_by_id: Mapping[str, Mapping[str, Any]],
    cells_by_id: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    seen_ids: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(_req_seq(raw_comparisons, "comparisons")):
        path = f"comparisons[{idx}]"
        m = _closed(item, _COMPARISON_KEYS, path)
        cid_path = _join(path, "comparison_id")
        cid = _req_id(m["comparison_id"], cid_path)
        if cid in seen_ids:
            raise PlanContractError("duplicate_comparison_id", cid_path)
        seen_ids.add(cid)

        a_path, b_path = _join(path, "arm_a_id"), _join(path, "arm_b_id")
        arm_a_id = _req_id(m["arm_a_id"], a_path)
        arm_b_id = _req_id(m["arm_b_id"], b_path)
        if arm_a_id not in arms_by_id:
            raise PlanContractError("unknown_arm_id", a_path)
        if arm_b_id not in arms_by_id:
            raise PlanContractError("unknown_arm_id", b_path)
        if arm_a_id == arm_b_id:
            raise PlanContractError("same_arm_comparison", b_path)
        arm_a, arm_b = arms_by_id[arm_a_id], arms_by_id[arm_b_id]
        if arm_a["randomness_protocol"] != arm_b["randomness_protocol"]:
            raise PlanContractError("randomness_protocol_mismatch", path)
        if arm_a["execution_mode"] != arm_b["execution_mode"]:
            raise PlanContractError("execution_mode_mismatch", path)
        if arm_a["evidence_mode"] != arm_b["evidence_mode"]:
            raise PlanContractError("evidence_mode_mismatch", path)

        comparison_unit = _req_enum(
            m["comparison_unit"],
            ALLOWED_COMPARISON_UNITS,
            "invalid_comparison_unit",
            _join(path, "comparison_unit"),
        )
        target_factor = _req_enum(
            m["target_factor"],
            ALLOWED_TARGET_FACTORS,
            "invalid_target_factor",
            _join(path, "target_factor"),
        )

        pairs_path = _join(path, "planned_cell_pairs")
        seen_pairs: set[tuple[str, str]] = set()
        pairs: list[dict[str, str]] = []
        for p_idx, raw_pair in enumerate(
            _req_seq(m["planned_cell_pairs"], pairs_path, non_empty=True)
        ):
            pp = f"{pairs_path}[{p_idx}]"
            pm = _closed(raw_pair, _CELL_PAIR_KEYS, pp)
            lp, rp = _join(pp, "left_cell_id"), _join(pp, "right_cell_id")
            lid, rid = _req_id(pm["left_cell_id"], lp), _req_id(
                pm["right_cell_id"], rp
            )
            if lid not in cells_by_id:
                raise PlanContractError("missing_partner_cell", lp)
            if rid not in cells_by_id:
                raise PlanContractError("missing_partner_cell", rp)
            lc, rc = cells_by_id[lid], cells_by_id[rid]
            if lc["arm_id"] != arm_a_id:
                raise PlanContractError("pair_arm_mismatch", lp)
            if rc["arm_id"] != arm_b_id:
                raise PlanContractError("pair_arm_mismatch", rp)

            left_sc = scenarios_by_id[lc["scenario_id"]]
            right_sc = scenarios_by_id[rc["scenario_id"]]
            same_rep = lc["replicate_id"] == rc["replicate_id"]
            same_sc_or_q = (
                lc["scenario_id"] == rc["scenario_id"]
                or left_sc["question_id"] == right_sc["question_id"]
            )
            if not (same_rep and same_sc_or_q):
                raise PlanContractError("pair_key_mismatch", pp)
            if (
                left_sc["input_source_stratum"]
                != right_sc["input_source_stratum"]
            ):
                raise PlanContractError("input_stratum_mismatch", pp)
            if (
                comparison_unit in ("local_stage", "downstream")
                and lc["scenario_id"] != rc["scenario_id"]
            ):
                raise PlanContractError("stage_input_instance_mismatch", pp)
            if (lid, rid) in seen_pairs:
                raise PlanContractError("duplicate_cell_pair", pp)
            seen_pairs.add((lid, rid))
            pairs.append({"left_cell_id": lid, "right_cell_id": rid})
        pairs.sort(key=lambda p: (p["left_cell_id"], p["right_cell_id"]))

        normalized.append({
            "comparison_id": cid,
            "arm_a_id": arm_a_id,
            "arm_b_id": arm_b_id,
            "comparison_unit": comparison_unit,
            "target_factor": target_factor,
            "allowed_changed_fields": _val_sorted_unique(
                m["allowed_changed_fields"],
                _join(path, "allowed_changed_fields"),
                non_empty=True,
                as_ids=False,
            ),
            "expected_direction": _req_non_empty_str(
                m["expected_direction"], _join(path, "expected_direction")
            ),
            "applicable_stages": _val_sorted_unique(
                m["applicable_stages"],
                _join(path, "applicable_stages"),
                non_empty=False,
                as_ids=True,
            ),
            "non_target_constraints": _val_sorted_unique(
                m["non_target_constraints"],
                _join(path, "non_target_constraints"),
                non_empty=False,
                as_ids=False,
            ),
            "planned_cell_pairs": pairs,
        })
    normalized.sort(key=lambda c: c["comparison_id"])
    return normalized


def freeze_plan(raw: Row) -> Row:
    """Validate, canonically normalize, digest, and freeze a research plan."""
    m = _closed(
        raw, _PLAN_REQUIRED_KEYS, "$", optional=_PLAN_OPTIONAL_KEYS
    )
    schema_version = _val_schema_ver(m["schema_version"], "schema_version")
    protocol_version = _val_proto_ver(
        m["plan_protocol_version"], "plan_protocol_version"
    )
    experiment_id = _req_id(m["experiment_id"], "experiment_id")
    plan_version = _req_id(m["plan_version"], "plan_version")

    batch_set: set[str] = set()
    for idx, b in enumerate(_req_seq(m["batches"], "batches", non_empty=True)):
        bp = f"batches[{idx}]"
        bid = _req_id(b, bp)
        if bid in batch_set:
            raise PlanContractError("duplicate_batch_id", bp)
        batch_set.add(bid)

    arms_by_id: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(_req_seq(m["arms"], "arms", non_empty=True)):
        arm = _val_arm(item, f"arms[{idx}]", include_private=True)
        if arm["arm_id"] in arms_by_id:
            raise PlanContractError("duplicate_arm_id", f"arms[{idx}].arm_id")
        arms_by_id[arm["arm_id"]] = arm

    scenarios_by_id: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(
        _req_seq(m["scenarios"], "scenarios", non_empty=True)
    ):
        sc = _val_scenario(item, f"scenarios[{idx}]", include_private=True)
        if sc["scenario_id"] in scenarios_by_id:
            raise PlanContractError(
                "duplicate_scenario_id", f"scenarios[{idx}].scenario_id"
            )
        scenarios_by_id[sc["scenario_id"]] = sc

    cells_by_id: dict[str, dict[str, Any]] = {}
    seen_keys: set[tuple[str, str, str]] = set()
    for idx, item in enumerate(_req_seq(m["cells"], "cells", non_empty=True)):
        cp = f"cells[{idx}]"
        cm = _closed(item, _CELL_PLAN_KEYS, cp)
        cell = _val_cell_common(cm, cp, arms_by_id, scenarios_by_id)
        bp = _join(cp, "batch_id")
        bid = _req_id(cm["batch_id"], bp)
        if bid not in batch_set:
            raise PlanContractError("unknown_batch_id", bp)
        cell["batch_id"] = bid
        cell["executor_repo"] = _req_enum(
            cm["executor_repo"],
            ALLOWED_EXECUTORS,
            "invalid_executor",
            _join(cp, "executor_repo"),
        )
        if cell["cell_id"] in cells_by_id:
            raise PlanContractError(
                "duplicate_cell_id", _join(cp, "cell_id")
            )
        ckey = (cell["scenario_id"], cell["replicate_id"], cell["arm_id"])
        if ckey in seen_keys:
            raise PlanContractError("duplicate_cell_key", cp)
        seen_keys.add(ckey)
        cells_by_id[cell["cell_id"]] = cell

    body: dict[str, Any] = {
        "schema_version": schema_version,
        "plan_protocol_version": protocol_version,
        "experiment_id": experiment_id,
        "plan_version": plan_version,
        "batches": sorted(batch_set),
        "arms": [arms_by_id[k] for k in sorted(arms_by_id)],
        "scenarios": [scenarios_by_id[k] for k in sorted(scenarios_by_id)],
        "cells": [cells_by_id[k] for k in sorted(cells_by_id)],
        "comparisons": _val_comparisons(
            m["comparisons"], arms_by_id, scenarios_by_id, cells_by_id
        ),
        "retry_and_output_rules": _val_retry_rules(
            m["retry_and_output_rules"], "retry_and_output_rules"
        ),
        "evaluation_protocol": _val_eval_protocol(
            m["evaluation_protocol"], "evaluation_protocol"
        ),
        "stopping_rules": _val_stopping_rules(
            m["stopping_rules"], "stopping_rules"
        ),
    }
    digest = audit_common.canonical_json_digest(body)
    if "plan_digest" in m:
        if _req_sha256(m["plan_digest"], "plan_digest") != digest:
            raise PlanContractError("plan_digest_mismatch", "plan_digest")
    body["plan_digest"] = digest
    return freeze_row(body)


def partition_cells(plan: Row) -> dict[tuple[str, str], Rows]:
    """Partition cells by (executor_repo, batch_id) into disjoint tuples."""
    frozen = freeze_plan(plan)
    buckets: dict[tuple[str, str], list[Row]] = {}
    for cell in frozen["cells"]:
        buckets.setdefault(
            (cell["executor_repo"], cell["batch_id"]), []
        ).append(cell)
    return {key: tuple(buckets[key]) for key in sorted(buckets)}


def project(plan: Row, executor: str, batch: str) -> Row:
    """Build a strictly whitelisted blind execution projection."""
    frozen = freeze_plan(plan)
    valid_exec = _req_enum(
        executor, ALLOWED_EXECUTORS, "invalid_executor", "executor"
    )
    valid_batch = _req_id(batch, "batch")
    if valid_batch not in frozen["batches"]:
        raise PlanContractError("unknown_batch_id", "batch")

    assigned = sorted(
        (
            c
            for c in frozen["cells"]
            if c["executor_repo"] == valid_exec
            and c["batch_id"] == valid_batch
        ),
        key=lambda c: c["cell_id"],
    )
    assigned_cells = [
        {k: cell[k] for k in _CELL_PUBLIC_KEYS} for cell in assigned
    ]
    ref_arms = {c["arm_id"] for c in assigned_cells}
    ref_scenarios = {c["scenario_id"] for c in assigned_cells}

    proj_arms = sorted(
        (
            {k: arm[k] for k in _ARM_PUBLIC_KEYS}
            for arm in frozen["arms"]
            if arm["arm_id"] in ref_arms
        ),
        key=lambda a: a["arm_id"],
    )
    proj_scenarios = sorted(
        (
            {k: thaw_row(sc[k]) for k in _SCENARIO_PUBLIC_KEYS}
            for sc in frozen["scenarios"]
            if sc["scenario_id"] in ref_scenarios
        ),
        key=lambda s: s["scenario_id"],
    )
    set_digest = audit_common.canonical_json_digest(
        [c["cell_id"] for c in assigned_cells]
    )
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "projection_protocol_version": PROJECTION_PROTOCOL_VERSION,
        "experiment_id": frozen["experiment_id"],
        "plan_digest": frozen["plan_digest"],
        "executor_repo": valid_exec,
        "batch_id": valid_batch,
        "assigned_cell_set_digest": set_digest,
        "assigned_cells": assigned_cells,
        "arms": proj_arms,
        "scenarios": proj_scenarios,
        "retry_and_output_rules": thaw_row(frozen["retry_and_output_rules"]),
        "stopping_rules": thaw_row(frozen["stopping_rules"]),
    }
    _assert_no_forbidden_keys(body, "$")
    body["projection_digest"] = audit_common.canonical_json_digest(body)
    return freeze_row(body)


def validate_projection(raw: Row) -> Row:
    """Strictly validate a projection object, its blinding, and digests."""
    _req_map(raw, "$")
    _assert_no_forbidden_keys(raw, "$")
    m = _closed(raw, _PROJECTION_KEYS, "$")

    arms_list: list[dict[str, Any]] = []
    arms_by_id: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(_req_seq(m["arms"], "arms")):
        arm = _val_arm(item, f"arms[{idx}]", include_private=False)
        if arm["arm_id"] in arms_by_id:
            raise PlanContractError("duplicate_arm_id", f"arms[{idx}].arm_id")
        arms_by_id[arm["arm_id"]] = arm
        arms_list.append(arm)
    if [a["arm_id"] for a in arms_list] != sorted(arms_by_id):
        raise PlanContractError("projection_order_invalid", "arms")

    scenarios_list: list[dict[str, Any]] = []
    scenarios_by_id: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(_req_seq(m["scenarios"], "scenarios")):
        sc = _val_scenario(item, f"scenarios[{idx}]", include_private=False)
        if sc["scenario_id"] in scenarios_by_id:
            raise PlanContractError(
                "duplicate_scenario_id", f"scenarios[{idx}].scenario_id"
            )
        scenarios_by_id[sc["scenario_id"]] = sc
        scenarios_list.append(sc)
    if [s["scenario_id"] for s in scenarios_list] != sorted(scenarios_by_id):
        raise PlanContractError("projection_order_invalid", "scenarios")

    cells_list: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    for idx, item in enumerate(
        _req_seq(m["assigned_cells"], "assigned_cells")
    ):
        cp = f"assigned_cells[{idx}]"
        cm = _closed(item, _CELL_PUBLIC_KEYS, cp)
        cell = _val_cell_common(cm, cp, arms_by_id, scenarios_by_id)
        if cell["cell_id"] in seen_ids:
            raise PlanContractError("duplicate_cell_id", _join(cp, "cell_id"))
        ckey = (cell["scenario_id"], cell["replicate_id"], cell["arm_id"])
        if ckey in seen_keys:
            raise PlanContractError("duplicate_cell_key", cp)
        seen_ids.add(cell["cell_id"])
        seen_keys.add(ckey)
        cells_list.append(cell)
    if [c["cell_id"] for c in cells_list] != sorted(seen_ids):
        raise PlanContractError("projection_order_invalid", "assigned_cells")
    if set(arms_by_id) != {c["arm_id"] for c in cells_list}:
        raise PlanContractError("projection_reference_mismatch", "arms")
    if set(scenarios_by_id) != {c["scenario_id"] for c in cells_list}:
        raise PlanContractError("projection_reference_mismatch", "scenarios")

    set_digest = _req_sha256(
        m["assigned_cell_set_digest"], "assigned_cell_set_digest"
    )
    if set_digest != audit_common.canonical_json_digest(
        [c["cell_id"] for c in cells_list]
    ):
        raise PlanContractError(
            "assigned_cell_set_digest_mismatch", "assigned_cell_set_digest"
        )

    body: dict[str, Any] = {
        "schema_version": _val_schema_ver(
            m["schema_version"], "schema_version"
        ),
        "projection_protocol_version": _val_proto_ver(
            m["projection_protocol_version"], "projection_protocol_version"
        ),
        "experiment_id": _req_id(m["experiment_id"], "experiment_id"),
        "plan_digest": _req_sha256(m["plan_digest"], "plan_digest"),
        "executor_repo": _req_enum(
            m["executor_repo"],
            ALLOWED_EXECUTORS,
            "invalid_executor",
            "executor_repo",
        ),
        "batch_id": _req_id(m["batch_id"], "batch_id"),
        "assigned_cell_set_digest": set_digest,
        "assigned_cells": cells_list,
        "arms": arms_list,
        "scenarios": scenarios_list,
        "retry_and_output_rules": _val_retry_rules(
            m["retry_and_output_rules"], "retry_and_output_rules"
        ),
        "stopping_rules": _val_stopping_rules(
            m["stopping_rules"], "stopping_rules"
        ),
    }
    supplied_digest = _req_sha256(m["projection_digest"], "projection_digest")
    if supplied_digest != audit_common.canonical_json_digest(body):
        raise PlanContractError(
            "projection_digest_mismatch", "projection_digest"
        )
    body["projection_digest"] = supplied_digest
    return freeze_row(body)


def validate_binding(raw: Row) -> Row:
    """Validate an external projection binding receipt."""
    m = _closed(raw, _BINDING_KEYS, "$")
    return freeze_row({
        "schema_version": _val_schema_ver(
            m["schema_version"], "schema_version"
        ),
        "projection_protocol_version": _val_proto_ver(
            m["projection_protocol_version"], "projection_protocol_version"
        ),
        "experiment_id": _req_id(m["experiment_id"], "experiment_id"),
        "executor_repo": _req_enum(
            m["executor_repo"],
            ALLOWED_EXECUTORS,
            "invalid_executor",
            "executor_repo",
        ),
        "batch_id": _req_id(m["batch_id"], "batch_id"),
        "observation_id": _req_id(m["observation_id"], "observation_id"),
        "plan_digest": _req_sha256(m["plan_digest"], "plan_digest"),
        "projection_digest": _req_sha256(
            m["projection_digest"], "projection_digest"
        ),
    })


def build_binding(plan: Row, projection: Row, *, observation_id: str) -> Row:
    """Build an external binding receipt tying projection to frozen plan."""
    frozen_plan = freeze_plan(plan)
    frozen_proj = validate_projection(projection)
    valid_obs_id = _req_id(observation_id, "observation_id")

    if (
        frozen_proj["experiment_id"] != frozen_plan["experiment_id"]
        or frozen_proj["plan_digest"] != frozen_plan["plan_digest"]
        or frozen_proj["batch_id"] not in frozen_plan["batches"]
    ):
        raise PlanContractError("projection_plan_mismatch", "projection")

    expected = project(
        frozen_plan, frozen_proj["executor_repo"], frozen_proj["batch_id"]
    )
    if expected["projection_digest"] != frozen_proj["projection_digest"]:
        raise PlanContractError("projection_plan_mismatch", "projection")

    return freeze_row({
        "schema_version": SCHEMA_VERSION,
        "projection_protocol_version": PROJECTION_PROTOCOL_VERSION,
        "experiment_id": frozen_plan["experiment_id"],
        "executor_repo": frozen_proj["executor_repo"],
        "batch_id": frozen_proj["batch_id"],
        "observation_id": valid_obs_id,
        "plan_digest": frozen_plan["plan_digest"],
        "projection_digest": frozen_proj["projection_digest"],
    })


def _val_trust_lock_shape(
    raw: Row, path: str = "$"
) -> tuple[dict[str, Any], datetime, datetime]:
    m = _closed(raw, _TRUST_LOCK_KEYS, path)
    vf_str, vf_dt = _req_ts(m["valid_from_ts"], _join(path, "valid_from_ts"))
    vu_str, vu_dt = _req_ts(m["valid_until_ts"], _join(path, "valid_until_ts"))
    if vf_dt >= vu_dt:
        raise PlanContractError(
            "invalid_validity_window", _join(path, "valid_until_ts")
        )
    lock = {
        "schema_version": _val_schema_ver(
            m["schema_version"], _join(path, "schema_version")
        ),
        "experiment_id": _req_id(
            m["experiment_id"], _join(path, "experiment_id")
        ),
        "executor_repo": _req_enum(
            m["executor_repo"],
            ALLOWED_EXECUTORS,
            "invalid_executor",
            _join(path, "executor_repo"),
        ),
        "batch_id": _req_id(m["batch_id"], _join(path, "batch_id")),
        "observation_id": _req_id(
            m["observation_id"], _join(path, "observation_id")
        ),
        "authority_generation": _req_int(
            m["authority_generation"],
            _join(path, "authority_generation"),
            minimum=1,
        ),
        "holder_ref": _req_id(m["holder_ref"], _join(path, "holder_ref")),
        "def_sha": _req_commit_sha(m["def_sha"], _join(path, "def_sha")),
        "plan_sha": _req_commit_sha(m["plan_sha"], _join(path, "plan_sha")),
        "producer_sha": _req_commit_sha(
            m["producer_sha"], _join(path, "producer_sha")
        ),
        "reader_sha": _req_commit_sha(
            m["reader_sha"], _join(path, "reader_sha")
        ),
        "contract_version": _req_int(
            m["contract_version"], _join(path, "contract_version"), minimum=1
        ),
        "projection_protocol_version": _val_proto_ver(
            m["projection_protocol_version"],
            _join(path, "projection_protocol_version"),
        ),
        "plan_digest": _req_sha256(
            m["plan_digest"], _join(path, "plan_digest")
        ),
        "projection_digest": _req_sha256(
            m["projection_digest"], _join(path, "projection_digest")
        ),
        "allowed_scope": _req_enum(
            m["allowed_scope"],
            ALLOWED_TRUST_SCOPES,
            "invalid_allowed_scope",
            _join(path, "allowed_scope"),
        ),
        "valid_from_ts": vf_str,
        "valid_until_ts": vu_str,
        "revoked": _req_bool(m["revoked"], _join(path, "revoked")),
    }
    return lock, vf_dt, vu_dt


def _trust_partition_key(lock: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        lock["experiment_id"],
        lock["executor_repo"],
        lock["batch_id"],
        lock["observation_id"],
    )


def _trust_claim_key(
    lock: Mapping[str, Any],
) -> tuple[str, str, str, str, int]:
    return (*_trust_partition_key(lock), lock["authority_generation"])


def _trust_claim_body(lock: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in lock.items() if k != "revoked"}


def lookup_trust_claim(registry: Sequence[Row], lock: Row) -> Row:
    """Resolve a trust lock against a pre-registered anti-replay ledger."""
    target, _, _ = _val_trust_lock_shape(lock)
    entries = _req_seq(registry, "registry")

    by_claim: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    max_gen_by_part: dict[tuple[str, str, str, str], int] = {}
    for idx, entry in enumerate(entries):
        parsed, _, _ = _val_trust_lock_shape(entry, f"registry[{idx}]")
        ckey = _trust_claim_key(parsed)
        pkey = _trust_partition_key(parsed)
        prev = by_claim.get(ckey)
        if prev is not None:
            if _trust_claim_body(prev) != _trust_claim_body(parsed):
                raise PlanContractError(
                    "trust_lock_conflict", f"registry[{idx}]"
                )
            if parsed["revoked"]:
                prev["revoked"] = True
        else:
            by_claim[ckey] = parsed
        cur_max = max_gen_by_part.get(pkey, 0)
        if parsed["authority_generation"] > cur_max:
            max_gen_by_part[pkey] = parsed["authority_generation"]

    target_ckey = _trust_claim_key(target)
    target_pkey = _trust_partition_key(target)
    existing = by_claim.get(target_ckey)
    if existing is not None:
        if _trust_claim_body(existing) != _trust_claim_body(target):
            raise PlanContractError("trust_lock_conflict", "$")
        if existing["revoked"] or target["revoked"]:
            raise PlanContractError("revoked_trust_lock", "revoked")
        if max_gen_by_part.get(target_pkey, 0) > (
            target["authority_generation"]
        ):
            raise PlanContractError(
                "stale_authority_generation", "authority_generation"
            )
        return freeze_row(existing)

    if target["revoked"]:
        raise PlanContractError("revoked_trust_lock", "revoked")
    if max_gen_by_part.get(target_pkey, 0) > target["authority_generation"]:
        raise PlanContractError(
            "stale_authority_generation", "authority_generation"
        )
    return freeze_row(target)


def build_trust_lock(
    *,
    experiment_id: str,
    executor_repo: str,
    batch_id: str,
    observation_id: str,
    authority_generation: int,
    holder_ref: str,
    def_sha: str,
    plan_sha: str,
    producer_sha: str,
    reader_sha: str,
    contract_version: int,
    plan_digest: str,
    projection_digest: str,
    allowed_scope: str,
    valid_from_ts: str,
    valid_until_ts: str,
    revoked: bool = False,
    projection_protocol_version: str = PROJECTION_PROTOCOL_VERSION,
    schema_version: int = SCHEMA_VERSION,
) -> Row:
    """Build and shape-validate a pre-registered trust lock snapshot."""
    lock, _, _ = _val_trust_lock_shape({
        "schema_version": schema_version,
        "experiment_id": experiment_id,
        "executor_repo": executor_repo,
        "batch_id": batch_id,
        "observation_id": observation_id,
        "authority_generation": authority_generation,
        "holder_ref": holder_ref,
        "def_sha": def_sha,
        "plan_sha": plan_sha,
        "producer_sha": producer_sha,
        "reader_sha": reader_sha,
        "contract_version": contract_version,
        "projection_protocol_version": projection_protocol_version,
        "plan_digest": plan_digest,
        "projection_digest": projection_digest,
        "allowed_scope": allowed_scope,
        "valid_from_ts": valid_from_ts,
        "valid_until_ts": valid_until_ts,
        "revoked": revoked,
    })
    return freeze_row(lock)


def _val_revoked_generations(raw: Collection[int]) -> frozenset[int]:
    if isinstance(raw, (str, bytes, bytearray, Mapping)) or not isinstance(
        raw, Collection
    ):
        raise PlanContractError("invalid_type", "revoked_generations")
    return frozenset(
        _req_int(gen, "revoked_generations", minimum=1) for gen in raw
    )


def validate_trust_lock(
    raw: Row,
    *,
    expected_shas: Mapping[str, str] | None = None,
    now_ts: str | None = None,
    registry: Sequence[Row] | None = None,
    min_authority_generation: int | None = None,
    revoked_generations: Collection[int] = (),
) -> Row:
    """Validate an active trust lock, anti-replay state, SHAs, and window."""
    lock, vf_dt, vu_dt = _val_trust_lock_shape(raw)
    if registry is not None:
        resolved = lookup_trust_claim(registry, raw)
    else:
        if lock["revoked"] is True:
            raise PlanContractError("revoked_trust_lock", "revoked")
        resolved = freeze_row(lock)

    if min_authority_generation is not None:
        min_gen = _req_int(
            min_authority_generation, "min_authority_generation", minimum=1
        )
        if resolved["authority_generation"] < min_gen:
            raise PlanContractError(
                "stale_authority_generation", "authority_generation"
            )

    revoked_gen_set = _val_revoked_generations(revoked_generations)
    if resolved["authority_generation"] in revoked_gen_set:
        raise PlanContractError("revoked_trust_lock", "authority_generation")

    if now_ts is not None:
        _, now_dt = _req_ts(now_ts, "now_ts")
        if now_dt < vf_dt:
            raise PlanContractError(
                "trust_lock_not_yet_valid", "valid_from_ts"
            )
        if now_dt > vu_dt:
            raise PlanContractError("trust_lock_expired", "valid_until_ts")

    if expected_shas is not None:
        sha_map = _req_map(expected_shas, "expected_shas")
        if not sha_map:
            raise PlanContractError("empty_collection", "expected_shas")
        if set(sha_map) - _COMMIT_SHA_FIELDS:
            raise PlanContractError("unexpected_field", "expected_shas")
        for key in sorted(sha_map):
            expected_val = _req_commit_sha(
                sha_map[key], f"expected_shas.{key}"
            )
            if resolved[key] != expected_val:
                raise PlanContractError("commit_sha_mismatch", key)

    return resolved


def _parse_json_object(data: bytes, path: str) -> Mapping[str, Any]:
    if not isinstance(data, bytes):
        raise PlanContractError("invalid_type", path)
    try:
        parsed = audit_common.load_strict_json_bytes(data)
    except audit_common.StrictJsonError as exc:
        code = (
            "duplicate_key"
            if str(exc).startswith("duplicate key:")
            else "invalid_json"
        )
        raise PlanContractError(code, path) from None
    return _req_map(parsed, path)


def verify_projection_against_trust(
    projection_bytes: bytes,
    binding_bytes: bytes,
    trust: Row,
    *,
    now_ts: str | None = None,
    expected_shas: Mapping[str, str] | None = None,
    registry: Sequence[Row] | None = None,
    min_authority_generation: int | None = None,
    revoked_generations: Collection[int] = (),
) -> tuple[Row, Row]:
    """Parse and verify projection and binding bytes against a trust lock."""
    valid_trust = validate_trust_lock(
        trust,
        expected_shas=expected_shas,
        now_ts=now_ts,
        registry=registry,
        min_authority_generation=min_authority_generation,
        revoked_generations=revoked_generations,
    )
    frozen_proj = validate_projection(
        _parse_json_object(projection_bytes, "projection")
    )
    frozen_bind = validate_binding(
        _parse_json_object(binding_bytes, "binding")
    )

    for key in (
        "projection_protocol_version", "experiment_id", "executor_repo",
        "batch_id", "observation_id", "plan_digest", "projection_digest",
    ):
        if frozen_bind[key] != valid_trust[key]:
            raise PlanContractError("trust_binding_mismatch", key)

    for key in (
        "projection_protocol_version", "experiment_id", "executor_repo",
        "batch_id", "plan_digest", "projection_digest",
    ):
        if (
            frozen_proj[key] != valid_trust[key]
            or frozen_proj[key] != frozen_bind[key]
        ):
            raise PlanContractError("trust_projection_mismatch", key)

    return frozen_proj, frozen_bind
