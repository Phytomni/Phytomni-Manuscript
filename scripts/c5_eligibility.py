"""Independent C5 single-factor attribution and multi-turn eligibility engine.

Strictly stdlib-only (plus ``scripts.audit_common``, ``scripts.c5_audit``,
``scripts.c5_plan``, and ``scripts.c5_reader``) so the module imports cleanly
under ``python -S`` without third-party or Bot dependencies. Implements P2a
Task 25 (Spec sections 5.1-5.3, 6.1-6.4, 8.3-8.4, 9.2, 11-12):
- Strict fail-closed rejection of scoring, verdict, gold, blind-key, and
  private reviewer fields (eligibility is strictly score-independent).
- Logical single-factor attribution using Manuscript model lineage/family/
  training-stage registries and permitted coupled field relations.
- Five independent, non-short-circuiting non-single-factor states:
  ``no_observed_change``, ``unregistered_deviation``, ``policy_degraded``,
  ``intervention_not_reached``, and ``unknown_fact``.
- Whole-stage unit homogeneity, R05 recovery vs cross-run splicing, T07 draft
  substitution detection, and T04 multi-hop live downstream consumption.
- Evidence-mode isolation (``fixed_evidence`` ordered content/truncation vs
  ``matched_retrieval_autonomous`` per-stage access/corpus comparability vs
  ``none`` Chat), cache/dedup policy equality with strict instance isolation,
  inapplicable stage safety, and unknown rerank preserved outside
  ``_RERANK_ORDER``.
- Multi-turn goal comparability vs strict turn-by-turn comparability
  (including R04 ordered approval supplements and stage re-entry).
- Comparison-family isolation (model vs workflow bundle vs routing diagnostic)
  and ``product_baseline`` / ``controlled_experiment`` boundary enforcement.
- Strict ``real_eligible`` gate ensuring synthetic or unverified observations
  never enter real research admission queues.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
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
from scripts import c5_audit
from scripts import c5_plan
from scripts import c5_reader

Row = Mapping[str, Any]
Rows = tuple[Row, ...]

SCHEMA_VERSION = 1
ELIGIBILITY_PROTOCOL_VERSION = "c5-eligibility-v1"

# Unknown rerank MUST NEVER enter RERANK_ORDER / _RERANK_ORDER.
RERANK_ORDER: Mapping[str, int] = MappingProxyType(
    {"disabled": 0, "enabled": 1}
)
_RERANK_ORDER: Mapping[str, int] = RERANK_ORDER

RETRIEVAL_ORDER: Mapping[str, int] = MappingProxyType(
    {"none": 0, "fixed": 1, "lexical": 2, "semantic": 3, "hybrid": 4}
)
MODEL_STAGE_ORDER: Mapping[str, int] = MappingProxyType(
    {
        "base": 0,
        "pretrain": 0,
        "sft": 1,
        "rl": 2,
        "post_trained": 3,
        "reasoning": 4,
    }
)

NON_SINGLE_FACTOR_STATES: tuple[str, ...] = (
    "no_observed_change",
    "unregistered_deviation",
    "policy_degraded",
    "intervention_not_reached",
    "unknown_fact",
)

ALLOWED_COMPARISON_UNITS: frozenset[str] = c5_plan.ALLOWED_COMPARISON_UNITS
ALLOWED_EXECUTION_MODES: frozenset[str] = c5_plan.ALLOWED_EXECUTION_MODES
ALLOWED_ENTRY_MODES: frozenset[str] = c5_plan.ALLOWED_ENTRY_MODES
ALLOWED_EVIDENCE_MODES: frozenset[str] = c5_plan.ALLOWED_EVIDENCE_MODES
ALLOWED_FACT_EVIDENCE_MODES: frozenset[str] = ALLOWED_EVIDENCE_MODES | {
    "unknown"
}
ALLOWED_RANDOMNESS: frozenset[str] = c5_plan.ALLOWED_RANDOMNESS_PROTOCOLS
ALLOWED_FACT_RANDOMNESS: frozenset[str] = ALLOWED_RANDOMNESS | {"unknown"}
ALLOWED_EXECUTORS: frozenset[str] = c5_plan.ALLOWED_EXECUTORS
ALLOWED_STRATA: frozenset[str] = c5_plan.ALLOWED_INPUT_STRATA
ALLOWED_SCOPES: frozenset[str] = c5_plan.ALLOWED_INTERVENTION_SCOPES

ALLOWED_TARGET_FACTORS: frozenset[str] = frozenset(
    {
        "model",
        "workflow",
        "workflow_bundle",
        "retrieval_mode",
        "internal_rerank",
        "external_rerank",
        "nl2sql_service",
        "stage_intervention",
        "routing",
    }
)
ALLOWED_COMPARISON_FAMILIES: frozenset[str] = frozenset(
    {
        "model_comparison",
        "component_ablation",
        "workflow_bundle",
        "routing_diagnostic",
    }
)
ALLOWED_EXPECTED_DIRECTIONS: frozenset[str] = frozenset(
    {
        "two_sided",
        "left_to_right",
        "base_to_post_trained",
        "post_training_ablation",
        "same_family_stage_upgrade",
        "upgrade",
        "downgrade",
        "enable",
        "disable",
        "bundle",
        "diagnostic",
    }
)
ALLOWED_RESEARCH_AGENTS: frozenset[str] = frozenset(
    {"chat", "knowledge", "data", "review"}
)
ALLOWED_OBS_MODES: frozenset[str] = frozenset(
    {"observed", "synthetic", "unknown"}
)
ALLOWED_PROGRESS: frozenset[str] = frozenset(
    {"not_run", "in_progress", "paused", "awaiting_reconciliation", "terminal"}
)
ALLOWED_RUN_STATUS: frozenset[str] = frozenset(
    {"succeeded", "failed", "cancelled", "timed_out", "unknown"}
)
ALLOWED_RUN_ROLES: frozenset[str] = frozenset(
    {"primary", "retry", "stage_replay", "downstream_replay", "derived_eval"}
)
ALLOWED_BUDGET_STATUS: frozenset[str] = frozenset(
    {"verified", "violated", "unverified"}
)
ALLOWED_STAGE_STATUS: frozenset[str] = frozenset(
    {
        "not_reached",
        "skipped",
        "in_progress",
        "paused",
        "succeeded",
        "failed",
        "cancelled",
        "timed_out",
        "unknown",
    }
)
ALLOWED_AGG_STATUS: frozenset[str] = frozenset(
    {
        "not_applicable",
        "complete",
        "partial",
        "substituted",
        "failed",
        "unknown",
    }
)
ALLOWED_UNIT_STATUS: frozenset[str] = frozenset(
    {
        "not_started",
        "in_progress",
        "paused",
        "succeeded",
        "failed",
        "cancelled",
        "timed_out",
        "unknown",
    }
)
ALLOWED_OUT_STATUS: frozenset[str] = frozenset(
    {"unit_output", "draft_substituted", "none", "conflict", "unknown"}
)
ALLOWED_CALL_CAT: frozenset[str] = frozenset(
    {
        "model",
        "retrieval",
        "external_rerank",
        "nl2sql",
        "database",
        "tool",
        "relay_gateway",
    }
)
ALLOWED_UPSTREAM: frozenset[str] = frozenset(
    {
        "live_parent",
        "frozen_baseline",
        "frozen_candidate",
        "frozen_independent",
        "initial_turn",
    }
)
ALLOWED_NET_ACCESS: frozenset[str] = frozenset(
    {"none", "allowlisted", "open", "unknown"}
)
ALLOWED_RERANK_POLICY: frozenset[str] = frozenset(
    {"on", "off", "auto", "unknown"}
)
ALLOWED_RERANK_RAW: frozenset[str] = frozenset(
    {
        "applied",
        "explicit_off",
        "degraded_off",
        "unmet_unavailable",
        "skipped_empty",
        "unknown",
    }
)
ALLOWED_RERANK_EFF: frozenset[str] = frozenset(
    {"enabled", "disabled", "unknown"}
)
ALLOWED_RETR_MODE: frozenset[str] = frozenset(
    {"none", "fixed", "lexical", "semantic", "hybrid", "unknown"}
)
ALLOWED_SEED_VER: frozenset[str] = frozenset(
    {"not_applicable", "verified", "echo_only", "unverified", "unsupported"}
)
ALLOWED_CACHE_SCOPE: frozenset[str] = frozenset(
    {"same_cell", "cross_arm", "cross_replicate", "external_run", "unknown"}
)
ALLOWED_EXEC_SOURCE: frozenset[str] = frozenset(
    {"attempt", "hit_only", "not_executed"}
)
ALLOWED_RESP_FMT: frozenset[str] = frozenset(
    {"text", "json_object", "json_schema"}
)
ALLOWED_INPUT_VARIANTS: frozenset[str] = frozenset({"original", "rewrite"})
ALLOWED_EVIDENCE_LEVELS: frozenset[str] = frozenset(
    {
        "missing_material",
        "digest_only",
        "authorized_attestation",
        "raw_recomputed",
        "not_applicable",
    }
)
_VERIFIED_EVIDENCE_LEVELS: frozenset[str] = frozenset(
    {"authorized_attestation", "raw_recomputed"}
)
_DISABLED_POLICIES: frozenset[str] = frozenset({"disabled", "off", "none"})
ALLOWED_UPSTREAM_DISPOSITIONS: frozenset[str] = frozenset(
    {
        "blocked_global",
        "isolated",
        "missing_delivery",
        "not_run",
        "budget_violated",
        "unverified",
        "synthetic_only",
        "missing_evidence",
        "non_attributable",
        "unscored",
        "admitted_scored",
        "admitted_observed",
    }
)
_PASSING_UPSTREAM_DISPOSITIONS: frozenset[str] = frozenset(
    {"admitted_observed", "synthetic_only", "unscored", "admitted_scored"}
)

FORBIDDEN_EVALUATION_KEYS: frozenset[str] = frozenset(
    {
        "a_wins",
        "adjudication",
        "answer_correct",
        "arm_label_private",
        "b_wins",
        "best_baseline",
        "best_baseline_score",
        "blind_id",
        "blind_key",
        "blind_map",
        "blind_mapping",
        "blinding_map",
        "blinding_version",
        "ci_high",
        "ci_low",
        "correct_answer",
        "delta",
        "evaluation_labels",
        "evaluation_protocol",
        "expected_answer",
        "goal_achieved",
        "goal_verdict",
        "gold",
        "gold_answer",
        "gold_result",
        "gold_sql",
        "ground_truth",
        "item_delta",
        "judge",
        "judge_id",
        "judges",
        "judgment",
        "judgments",
        "outcome_relation",
        "private_arm_label",
        "rate_a",
        "rate_b",
        "reference_answer",
        "result_set_correct",
        "reviewer",
        "reviewer_id",
        "reviewers",
        "rubric",
        "score",
        "score_a",
        "score_b",
        "score_id",
        "score_status",
        "scorer",
        "scorer_version",
        "scores",
        "sql_valid",
        "standard_answer",
        "ties",
        "verdict",
        "verdict_id",
        "verdicts",
        "winner",
    }
)

FACTOR_ALLOWED_FIELDS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "model": frozenset(
            {
                "model",
                "bound_model",
                "deployment_verified_version",
                "deployment_evidence_digest",
                "requested_model",
                "reported_model",
            }
        ),
        "stage_intervention": frozenset(
            {
                "model",
                "bound_model",
                "deployment_verified_version",
                "deployment_evidence_digest",
                "requested_model",
                "reported_model",
                "prompt_digest",
                "prompt_templates",
                "generation_params",
                "retrieval_mode",
                "retrieval_policy",
                "internal_rerank",
                "internal_rerank_policy",
                "internal_rerank_effective",
                "external_rerank",
                "external_rerank_policy",
                "external_rerank_effective",
            }
        ),
        "retrieval_mode": frozenset({"retrieval_mode", "retrieval_policy"}),
        "internal_rerank": frozenset(
            {
                "internal_rerank",
                "internal_rerank_policy",
                "internal_rerank_effective",
            }
        ),
        "external_rerank": frozenset(
            {
                "external_rerank",
                "external_rerank_policy",
                "external_rerank_effective",
            }
        ),
        "nl2sql_service": frozenset({"nl2sql_service", "service_version"}),
        "workflow": frozenset(
            {
                "workflow",
                "workflow_profile",
                "workflow_version",
                "prompt_digest",
                "prompt_templates",
                "stage_structure",
                "tool_permissions",
                "retry_policy",
            }
        ),
        "workflow_bundle": frozenset(
            {
                "workflow_bundle",
                "workflow",
                "workflow_profile",
                "workflow_version",
                "model",
                "bound_model",
                "deployment_verified_version",
                "deployment_evidence_digest",
                "requested_model",
                "reported_model",
                "prompt_digest",
                "prompt_templates",
                "stage_structure",
                "tool_permissions",
                "retry_policy",
                "retrieval_mode",
                "retrieval_policy",
                "internal_rerank",
                "internal_rerank_policy",
                "internal_rerank_effective",
                "external_rerank",
                "external_rerank_policy",
                "external_rerank_effective",
            }
        ),
        "routing": frozenset(
            {
                "routing",
                "selected_agent",
                "c8_intent_ref",
                "params_valid",
                "dispatched",
                "model",
                "bound_model",
                "deployment_verified_version",
                "workflow_profile",
                "workflow_version",
            }
        ),
    }
)
_KNOWN_CHANGEABLE_FIELDS: frozenset[str] = frozenset().union(
    *FACTOR_ALLOWED_FIELDS.values()
)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$", re.ASCII)
_REASON_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$", re.ASCII)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$", re.ASCII)
_SAFE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$", re.ASCII)
_HOME_PREFIX = "/" + "home/"
_USERS_PREFIX = "/" + "users/"
_WIN_USERS_PREFIX = "users\\"
_LOCAL_PATH_RE = re.compile(
    rf"(?i)(?:^|[\s'\"(=])"
    rf"(?:{re.escape(_HOME_PREFIX)}|{re.escape(_USERS_PREFIX)}"
    rf"|[a-z]:\\{re.escape(_WIN_USERS_PREFIX)})"
)

_SPEC_REQUIRED: frozenset[str] = frozenset(
    {
        "schema_version",
        "comparison_id",
        "experiment_id",
        "arm_a_id",
        "arm_b_id",
        "comparison_unit",
        "target_factor",
        "allowed_changed_fields",
        "expected_direction",
        "applicable_stages",
        "non_target_constraints",
    }
)
_SPEC_OPTIONAL: frozenset[str] = frozenset(
    {
        "comparison_family",
        "intervention_scope",
        "target_stage_key",
        "target_role_keys",
        "execution_mode",
        "evidence_mode",
        "entry_mode",
        "randomness_protocol",
        "require_turn_comparable",
        "model_registry",
        "optional_stages",
    }
)
_MODEL_REG_REQUIRED: frozenset[str] = frozenset(
    {"model_family", "base_model", "training_stage", "allowed_deployments"}
)
_MODEL_REG_OPTIONAL: frozenset[str] = frozenset({"deployment_generations"})

_FACT_REQUIRED: frozenset[str] = frozenset(
    {
        "schema_version",
        "experiment_id",
        "cell_id",
        "scenario_id",
        "question_id",
        "replicate_id",
        "arm_id",
        "executor_repo",
        "input_source_stratum",
        "execution_mode",
        "entry_mode",
        "evidence_mode",
        "randomness_protocol",
        "observation_mode",
        "workflow_profile",
        "workflow_version",
        "budget_policy",
        "progress_state",
        "run_status",
        "budget_status",
        "stages",
    }
)
_FACT_OPTIONAL: frozenset[str] = frozenset(
    {
        "batch_id",
        "batch_revision",
        "observation_id",
        "run_id",
        "run_role",
        "requested_config",
        "output_version",
        "output_digest",
        "effective_config_digest",
        "run_receipt_digest",
        "observation_verified",
        "audit_admitted",
        "witness_verified",
        "isolated",
        "budget_violation",
        "upstream_disposition",
        "seed_requested",
        "initial_goal_id",
        "initial_goal_digest",
        "material_refs",
        "materials_digest",
        "evidence_snapshot",
        "ordered_evidence_digests",
        "truncation_boundary_digest",
        "evidence_access_digest",
        "corpus_window_version",
        "corpus_comparability_verified",
        "script_digest",
        "info_supply_rules_digest",
        "script_uncovered",
        "ad_hoc_reply",
        "turns",
        "isolation",
        "routing",
        "data_chain",
        "evidence_levels",
        "missing_evidence_reasons",
        "non_attributable_reasons",
    }
)
_BUDGET_KEYS: frozenset[str] = frozenset(
    {"turn_tool_cap", "scenario_tool_cap", "max_turns", "unit"}
)
_TURN_REQUIRED: frozenset[str] = frozenset(
    {
        "turn_id",
        "turn_seq",
        "goal_id",
        "history_digest",
        "input_digest",
        "latest_input_digest",
        "supplement_count",
    }
)
_TURN_OPTIONAL: frozenset[str] = frozenset(
    {
        "prior_turn_id",
        "prior_goal_id",
        "script_node_id",
        "approval_supplements",
        "dispatched",
        "no_run_reason",
        "delivered_run_id",
        "delivered_output_digest",
    }
)
_SUPP_KEYS: frozenset[str] = frozenset(
    {"supplement_seq", "updated_input_digest"}
)
_STAGE_REQUIRED: frozenset[str] = frozenset(
    {"stage_key", "stage_order", "stage_status"}
)
_STAGE_OPTIONAL: frozenset[str] = frozenset(
    {
        "stage_id",
        "stage_entry_seq",
        "turn_seq",
        "run_id",
        "upstream_input_source",
        "upstream_section_digest",
        "stage_input_digest",
        "stage_output_digest",
        "consumed_upstream_stage_key",
        "consumed_upstream_output_digest",
        "evidence_digest",
        "evidence_access_digest",
        "prompt_digest",
        "prompt_templates",
        "tool_permissions",
        "network_access",
        "network_allowlist_digest",
        "retry_policy",
        "cache_policy",
        "dedup_policy",
        "cache_identity",
        "dedup_identity",
        "retrieval_policy",
        "internal_rerank_policy",
        "external_rerank_policy",
        "non_target_service_config_digest",
        "expected_unit_ids",
        "aggregation_status",
        "work_units",
        "roles",
        "missing_evidence_reasons",
    }
)
_UNIT_REQUIRED: frozenset[str] = frozenset(
    {"work_unit_id", "unit_index", "unit_status", "selected_output_status"}
)
_UNIT_OPTIONAL: frozenset[str] = frozenset(
    {
        "substitution_source_unit_id",
        "substitution_reason",
        "bound_model",
        "deployment_verified_version",
        "role_models",
        "role_deployments",
        "checkpoint_ref",
        "recovered_from_same_run",
        "missing_evidence_reasons",
    }
)
_ROLE_REQUIRED: frozenset[str] = frozenset({"role_key", "call_category"})
_ROLE_OPTIONAL: frozenset[str] = frozenset(
    {
        "requested_model",
        "bound_model",
        "reported_model",
        "deployment_verified_version",
        "deployment_evidence_digest",
        "deployment_verified",
        "model_fallback_reason",
        "seed_sent",
        "seed_verification",
        "retrieval_mode",
        "retrieval_scope_digest",
        "internal_rerank",
        "external_rerank",
        "service_version",
        "data_snapshot_version",
        "generation_params",
        "policy_deviation_codes",
        "execution_source",
        "attempt_model_conflict",
        "attempt_param_conflict",
        "attempt_retrieval_conflict",
        "attempt_service_conflict",
        "missing_evidence_reasons",
    }
)
_RERANK_KEYS: frozenset[str] = frozenset(
    {"applicable", "policy", "raw_status", "effective", "degraded_reason"}
)
_GEN_KEYS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
        "n",
        "max_tokens",
        "reasoning_effort",
        "response_format_type",
        "missing_evidence_reasons",
    }
)
_PROMPT_TPL_KEYS: frozenset[str] = frozenset({"template_id", "sha256"})
_RETRY_KEYS: frozenset[str] = frozenset({"max_attempts", "backoff"})
_ISO_REQUIRED: frozenset[str] = frozenset({"isolation_verified"})
_ISO_OPTIONAL: frozenset[str] = frozenset(
    {
        "cache_policy",
        "dedup_policy",
        "cache_identity",
        "dedup_identity",
        "cache_source_scopes",
        "dedup_source_scopes",
        "shared_inflight_coalescing",
        "registry_bleed",
    }
)
_ROUTING_REQUIRED: frozenset[str] = frozenset({"dispatched"})
_ROUTING_OPTIONAL: frozenset[str] = frozenset(
    {
        "candidate_set_digest",
        "candidate_count",
        "c8_intent_ref",
        "selected_agent",
        "params_valid",
        "out_of_scope_dispatched",
        "authorized_candidates",
    }
)
_DATA_CHAIN_REQUIRED: frozenset[str] = frozenset({"input_variant"})
_DATA_CHAIN_OPTIONAL: frozenset[str] = frozenset(
    {
        "service_version",
        "data_snapshot_version",
        "truncated",
        "full_result_verified",
    }
)
_REASON_KEYS: frozenset[str] = frozenset(
    {"code", "path", "object_kind", "object_id"}
)

_STAGE_BLOCKING_CODES: frozenset[str] = frozenset(
    {
        "partial_stage_intervention",
        "partial_workflow_intervention",
        "incomplete_stage_units",
        "stage_draft_substituted",
        "stage_unit_failed",
        "stage_unit_output_invalid",
        "stage_aggregation_failed",
        "unknown_unit_status",
        "unknown_unit_model",
        "unknown_aggregation_status",
        "unknown_stage_status",
        "cross_run_recovery_splicing",
        "unverified_recovery_checkpoint",
        "intervention_not_reached",
        "target_stage_not_succeeded",
        "stage_input_instance_mismatch",
        "stage_input_source_mismatch",
        "stage_upstream_section_mismatch",
        "stage_input_digest_mismatch",
        "downstream_not_consuming_upstream",
        "downstream_stage_not_reached",
        "missing_target_stage_key",
        "input_source_stratum_mismatch",
        "non_target_role_changed",
        "non_target_stage_model_changed",
    }
)

_RESULT_FIELDS: tuple[str, ...] = (
    "schema_version",
    "eligibility_protocol_version",
    "comparison_id",
    "experiment_id",
    "comparison_unit",
    "comparison_family",
    "target_factor",
    "single_factor",
    "expected_direction",
    "observed_direction",
    "left_cell_id",
    "right_cell_id",
    "left_arm_id",
    "right_arm_id",
    "left_run_id",
    "right_run_id",
    "left_batch_id",
    "right_batch_id",
    "left_batch_revision",
    "right_batch_revision",
    "left_output_version",
    "right_output_version",
    "left_output_digest",
    "right_output_digest",
    "left_receipt_digest",
    "right_receipt_digest",
    "left_observation_mode",
    "right_observation_mode",
    "factors",
    "eligible",
    "real_eligible",
    "real_admitted_count",
    "stage_eligible",
    "goal_comparable",
    "turn_comparable",
    "diff_paths",
    "allowed_diff_paths",
    "disallowed_diff_paths",
    "verified_checks",
    "non_single_factor_states",
    "exclusion_codes",
    "exclusions",
    "real_exclusion_codes",
    "eligibility_digest",
)
_RESULT_KEY_SET: frozenset[str] = frozenset(_RESULT_FIELDS)


class EligibilityError(c5_audit.AuditError):
    """Sanitized eligibility-contract failure carrying only safe code/path."""


@dataclass(frozen=True)
class EligibilityResult(Mapping[str, Any]):
    """Immutable, score-independent attribution & comparability verdict."""

    schema_version: int
    eligibility_protocol_version: str
    comparison_id: str
    experiment_id: str
    comparison_unit: str
    comparison_family: str
    target_factor: str
    single_factor: bool
    expected_direction: str
    observed_direction: str
    left_cell_id: str
    right_cell_id: str
    left_arm_id: str
    right_arm_id: str
    left_run_id: str | None
    right_run_id: str | None
    left_batch_id: str | None
    right_batch_id: str | None
    left_batch_revision: int | None
    right_batch_revision: int | None
    left_output_version: str | None
    right_output_version: str | None
    left_output_digest: str | None
    right_output_digest: str | None
    left_receipt_digest: str | None
    right_receipt_digest: str | None
    left_observation_mode: str
    right_observation_mode: str
    factors: tuple[str, ...]
    eligible: bool
    real_eligible: bool
    real_admitted_count: int
    stage_eligible: bool
    goal_comparable: bool
    turn_comparable: bool
    diff_paths: tuple[str, ...]
    allowed_diff_paths: tuple[str, ...]
    disallowed_diff_paths: tuple[str, ...]
    verified_checks: Row
    non_single_factor_states: tuple[str, ...]
    exclusion_codes: tuple[str, ...]
    exclusions: Rows
    real_exclusion_codes: tuple[str, ...]
    eligibility_digest: str

    def __getitem__(self, key: str) -> Any:
        if key not in _RESULT_KEY_SET:
            raise KeyError(key) from None
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_RESULT_FIELDS)

    def __len__(self) -> int:
        return len(_RESULT_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic plain JSON-serializable snapshot."""
        return {
            "schema_version": self.schema_version,
            "eligibility_protocol_version": self.eligibility_protocol_version,
            "comparison_id": self.comparison_id,
            "experiment_id": self.experiment_id,
            "comparison_unit": self.comparison_unit,
            "comparison_family": self.comparison_family,
            "target_factor": self.target_factor,
            "single_factor": self.single_factor,
            "expected_direction": self.expected_direction,
            "observed_direction": self.observed_direction,
            "left_cell_id": self.left_cell_id,
            "right_cell_id": self.right_cell_id,
            "left_arm_id": self.left_arm_id,
            "right_arm_id": self.right_arm_id,
            "left_run_id": self.left_run_id,
            "right_run_id": self.right_run_id,
            "left_batch_id": self.left_batch_id,
            "right_batch_id": self.right_batch_id,
            "left_batch_revision": self.left_batch_revision,
            "right_batch_revision": self.right_batch_revision,
            "left_output_version": self.left_output_version,
            "right_output_version": self.right_output_version,
            "left_output_digest": self.left_output_digest,
            "right_output_digest": self.right_output_digest,
            "left_receipt_digest": self.left_receipt_digest,
            "right_receipt_digest": self.right_receipt_digest,
            "left_observation_mode": self.left_observation_mode,
            "right_observation_mode": self.right_observation_mode,
            "factors": list(self.factors),
            "eligible": self.eligible,
            "real_eligible": self.real_eligible,
            "real_admitted_count": self.real_admitted_count,
            "stage_eligible": self.stage_eligible,
            "goal_comparable": self.goal_comparable,
            "turn_comparable": self.turn_comparable,
            "diff_paths": list(self.diff_paths),
            "allowed_diff_paths": list(self.allowed_diff_paths),
            "disallowed_diff_paths": list(self.disallowed_diff_paths),
            "verified_checks": _thaw_clean(
                self.verified_checks, "verified_checks"
            ),
            "non_single_factor_states": list(self.non_single_factor_states),
            "exclusion_codes": list(self.exclusion_codes),
            "exclusions": _thaw_clean(self.exclusions, "exclusions"),
            "real_exclusion_codes": list(self.real_exclusion_codes),
            "eligibility_digest": self.eligibility_digest,
        }


# ---------------------------------------------------------------------------
# Strict scalar, closed-schema, cycle-safe, and security helpers
# ---------------------------------------------------------------------------


def _safe_key(key: Any) -> str:
    if isinstance(key, str) and _SAFE_KEY_RE.fullmatch(key):
        return key
    return "<key>"


def _join(parent: str, child: str) -> str:
    return child if not parent else f"{parent}.{child}"


def _thaw_clean(value: Any, path: str) -> Any:
    try:
        return c5_audit.thaw_value(value, path)
    except c5_audit.AuditError as exc:
        raise EligibilityError(exc.code, exc.path) from None


def _scan_input_safety(node: Any, path: str) -> None:
    """Fail-closed scan rejecting scoring keys, cycles, paths, & bad types."""
    active: set[int] = set()
    # Stack entries: (is_exit, obj_or_id, cpath)
    stack: list[tuple[bool, Any, str]] = [(False, node, path)]
    while stack:
        is_exit, cur, cpath = stack.pop()
        if is_exit:
            active.discard(cur)
            continue
        if cur is None or isinstance(cur, (bool, int)):
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise EligibilityError("invalid_format", cpath) from None
            continue
        if isinstance(cur, str):
            try:
                cur.encode("utf-8", "strict")
            except UnicodeEncodeError:
                raise EligibilityError("invalid_format", cpath) from None
            if _LOCAL_PATH_RE.search(cur):
                raise EligibilityError("invalid_format", cpath) from None
            continue
        if isinstance(cur, Mapping):
            cid = id(cur)
            if cid in active:
                raise EligibilityError("invalid_format", cpath) from None
            active.add(cid)
            stack.append((True, cid, cpath))
            for key, val in cur.items():
                if not isinstance(key, str):
                    raise EligibilityError("invalid_format", cpath) from None
                try:
                    key.encode("utf-8", "strict")
                except UnicodeEncodeError:
                    raise EligibilityError("invalid_format", cpath) from None
                low = key.lower()
                if low in FORBIDDEN_EVALUATION_KEYS:
                    raise EligibilityError(
                        "forbidden_scoring_field",
                        _join(cpath, _safe_key(low)),
                    ) from None
                if _LOCAL_PATH_RE.search(key):
                    raise EligibilityError("invalid_format", cpath) from None
                stack.append((False, val, _join(cpath, _safe_key(key))))
            continue
        if isinstance(cur, (list, tuple)):
            cid = id(cur)
            if cid in active:
                raise EligibilityError("invalid_format", cpath) from None
            active.add(cid)
            stack.append((True, cid, cpath))
            for idx, item in enumerate(cur):
                stack.append((False, item, f"{cpath}[{idx}]"))
            continue
        raise EligibilityError("invalid_format", cpath) from None


def _req_closed(
    obj: Any,
    required: frozenset[str],
    path: str,
    *,
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise EligibilityError("invalid_format", path) from None
    for key in obj:
        if not isinstance(key, str):
            raise EligibilityError("invalid_format", path) from None
    keys = set(obj.keys())
    extra = sorted(keys - (required | optional))
    if extra:
        raise EligibilityError(
            "invalid_format", _join(path, _safe_key(extra[0]))
        ) from None
    missing = sorted(required - keys)
    if missing:
        raise EligibilityError(
            "invalid_format", _join(path, missing[0])
        ) from None
    return obj


def _req_seq(
    value: Any, path: str, *, non_empty: bool = False
) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, Sequence
    ):
        raise EligibilityError("invalid_format", path) from None
    if non_empty and not value:
        raise EligibilityError("invalid_format", path) from None
    return value


def _req_id(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise EligibilityError("invalid_format", path) from None
    return value


def _opt_id(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_id(value, path)


def _req_reason(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _REASON_RE.fullmatch(value):
        raise EligibilityError("invalid_format", path) from None
    return value


def _opt_reason(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_reason(value, path)


def _req_sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise EligibilityError("invalid_format", path) from None
    return value


def _opt_sha256(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_sha256(value, path)


def _req_int(value: Any, path: str, *, minimum: int | None = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EligibilityError("invalid_format", path) from None
    if minimum is not None and value < minimum:
        raise EligibilityError("invalid_format", path) from None
    return value


def _opt_int(value: Any, path: str, *, minimum: int | None = 0) -> int | None:
    if value is None:
        return None
    return _req_int(value, path, minimum=minimum)


def _opt_num(value: Any, path: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EligibilityError("invalid_format", path) from None
    num = float(value)
    if not math.isfinite(num):
        raise EligibilityError("invalid_format", path) from None
    return num


def _req_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise EligibilityError("invalid_format", path) from None
    return value


def _opt_bool(value: Any, path: str) -> bool | None:
    if value is None:
        return None
    return _req_bool(value, path)


def _req_enum(value: Any, allowed: frozenset[str], path: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise EligibilityError("invalid_format", path) from None
    return value


def _opt_enum(value: Any, allowed: frozenset[str], path: str) -> str | None:
    if value is None:
        return None
    return _req_enum(value, allowed, path)


# ---------------------------------------------------------------------------
# Closed-schema parsers for spec and left/right cell facts
# ---------------------------------------------------------------------------


def _infer_family(target_factor: str) -> str:
    if target_factor in ("model", "stage_intervention"):
        return "model_comparison"
    if target_factor in ("workflow", "workflow_bundle"):
        return "workflow_bundle"
    if target_factor == "routing":
        return "routing_diagnostic"
    return "component_ablation"


def _field_allowed(
    spec: dict[str, Any],
    tokens: frozenset[str],
    *,
    in_target_stage: bool = True,
    in_target_role: bool = True,
) -> bool:
    if not (in_target_stage and in_target_role):
        return False
    legal = FACTOR_ALLOWED_FIELDS[spec["target_factor"]]
    effective = set(spec["allowed_changed_fields"]) & legal
    return bool(tokens & effective)


def _parse_model_registry(raw: Any, path: str) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, Mapping):
        raise EligibilityError("invalid_format", path) from None
    out: dict[str, dict[str, Any]] = {}
    for model_id, entry in raw.items():
        mid = _req_id(model_id, path)
        epath = _join(path, _safe_key(mid))
        obj = _req_closed(
            entry, _MODEL_REG_REQUIRED, epath, optional=_MODEL_REG_OPTIONAL
        )
        deps_seq = _req_seq(
            obj["allowed_deployments"],
            _join(epath, "allowed_deployments"),
            non_empty=True,
        )
        deps = tuple(
            sorted(
                {
                    _req_id(d, f"{epath}.allowed_deployments[{i}]")
                    for i, d in enumerate(deps_seq)
                }
            )
        )
        dep_set = set(deps)
        gens_raw = obj.get("deployment_generations")
        gens: dict[str, Any] = {}
        if gens_raw is not None:
            gpath = _join(epath, "deployment_generations")
            if not isinstance(gens_raw, Mapping):
                raise EligibilityError("invalid_format", gpath) from None
            for dk, dv in gens_raw.items():
                dep_id = _req_id(dk, gpath)
                if dep_id not in dep_set:
                    raise EligibilityError("invalid_format", gpath) from None
                if isinstance(dv, bool) or not isinstance(dv, (int, str)):
                    raise EligibilityError("invalid_format", gpath) from None
                if isinstance(dv, str):
                    _req_id(dv, gpath)
                elif dv < 0:
                    raise EligibilityError("invalid_format", gpath) from None
                gens[dep_id] = dv
        out[mid] = {
            "model_family": _req_id(
                obj["model_family"], _join(epath, "model_family")
            ),
            "base_model": _req_id(
                obj["base_model"], _join(epath, "base_model")
            ),
            "training_stage": _req_enum(
                obj["training_stage"],
                frozenset(MODEL_STAGE_ORDER.keys()),
                _join(epath, "training_stage"),
            ),
            "allowed_deployments": deps,
            "deployment_generations": gens,
        }
    return out


def _parse_spec(raw: Row) -> dict[str, Any]:
    _scan_input_safety(raw, "spec")
    obj = _req_closed(raw, _SPEC_REQUIRED, "spec", optional=_SPEC_OPTIONAL)
    if _req_int(obj["schema_version"], "spec.schema_version") != (
        SCHEMA_VERSION
    ):
        raise EligibilityError(
            "invalid_format", "spec.schema_version"
        ) from None

    target_factor = _req_enum(
        obj["target_factor"], ALLOWED_TARGET_FACTORS, "spec.target_factor"
    )
    comp_unit = _req_enum(
        obj["comparison_unit"],
        ALLOWED_COMPARISON_UNITS,
        "spec.comparison_unit",
    )
    inferred_family = _infer_family(target_factor)
    comp_family = (
        _req_enum(
            obj["comparison_family"],
            ALLOWED_COMPARISON_FAMILIES,
            "spec.comparison_family",
        )
        if "comparison_family" in obj and obj["comparison_family"] is not None
        else inferred_family
    )

    acf_seq = _req_seq(
        obj["allowed_changed_fields"],
        "spec.allowed_changed_fields",
        non_empty=True,
    )
    allowed_fields: list[str] = []
    for idx, field in enumerate(acf_seq):
        fp = f"spec.allowed_changed_fields[{idx}]"
        fname = _req_reason(field, fp)
        if fname not in _KNOWN_CHANGEABLE_FIELDS:
            raise EligibilityError("invalid_format", fp) from None
        allowed_fields.append(fname)

    app_seq = _req_seq(obj["applicable_stages"], "spec.applicable_stages")
    applicable_stages = tuple(
        sorted(
            {
                _req_id(st, f"spec.applicable_stages[{i}]")
                for i, st in enumerate(app_seq)
            }
        )
    )
    ntc_seq = _req_seq(
        obj["non_target_constraints"], "spec.non_target_constraints"
    )
    non_target_constraints = tuple(
        sorted(
            {
                _req_reason(c, f"spec.non_target_constraints[{i}]")
                for i, c in enumerate(ntc_seq)
            }
        )
    )
    opt_stages_raw = obj.get("optional_stages", ())
    opt_seq = _req_seq(opt_stages_raw, "spec.optional_stages")
    optional_stages = tuple(
        sorted(
            {
                _req_id(st, f"spec.optional_stages[{i}]")
                for i, st in enumerate(opt_seq)
            }
        )
    )
    role_keys_raw = obj.get("target_role_keys")
    target_role_keys: tuple[str, ...] = ()
    if role_keys_raw is not None:
        rk_seq = _req_seq(role_keys_raw, "spec.target_role_keys")
        target_role_keys = tuple(
            sorted(
                {
                    _req_id(rk, f"spec.target_role_keys[{i}]")
                    for i, rk in enumerate(rk_seq)
                }
            )
        )

    model_reg = (
        _parse_model_registry(obj["model_registry"], "spec.model_registry")
        if obj.get("model_registry") is not None
        else None
    )
    req_turn = _opt_bool(
        obj.get("require_turn_comparable"), "spec.require_turn_comparable"
    )
    if req_turn is None:
        req_turn = comp_unit == "single_turn"

    return {
        "schema_version": SCHEMA_VERSION,
        "comparison_id": _req_id(obj["comparison_id"], "spec.comparison_id"),
        "experiment_id": _req_id(obj["experiment_id"], "spec.experiment_id"),
        "arm_a_id": _req_id(obj["arm_a_id"], "spec.arm_a_id"),
        "arm_b_id": _req_id(obj["arm_b_id"], "spec.arm_b_id"),
        "comparison_unit": comp_unit,
        "comparison_family": comp_family,
        "inferred_family": inferred_family,
        "target_factor": target_factor,
        "allowed_changed_fields": tuple(sorted(set(allowed_fields))),
        "expected_direction": _req_enum(
            obj["expected_direction"],
            ALLOWED_EXPECTED_DIRECTIONS,
            "spec.expected_direction",
        ),
        "applicable_stages": applicable_stages,
        "optional_stages": optional_stages,
        "non_target_constraints": non_target_constraints,
        "intervention_scope": _opt_enum(
            obj.get("intervention_scope"),
            ALLOWED_SCOPES,
            "spec.intervention_scope",
        ),
        "target_stage_key": _opt_id(
            obj.get("target_stage_key"), "spec.target_stage_key"
        ),
        "target_role_keys": target_role_keys,
        "execution_mode": _opt_enum(
            obj.get("execution_mode"),
            ALLOWED_EXECUTION_MODES,
            "spec.execution_mode",
        ),
        "evidence_mode": _opt_enum(
            obj.get("evidence_mode"),
            ALLOWED_EVIDENCE_MODES,
            "spec.evidence_mode",
        ),
        "entry_mode": _opt_enum(
            obj.get("entry_mode"), ALLOWED_ENTRY_MODES, "spec.entry_mode"
        ),
        "randomness_protocol": _opt_enum(
            obj.get("randomness_protocol"),
            ALLOWED_RANDOMNESS,
            "spec.randomness_protocol",
        ),
        "require_turn_comparable": req_turn,
        "model_registry": model_reg,
    }


def _parse_budget_policy(raw: Any, path: str) -> dict[str, Any]:
    obj = _req_closed(raw, _BUDGET_KEYS, path)
    if obj["unit"] != "actual_outbound_attempt":
        raise EligibilityError("invalid_format", _join(path, "unit")) from None
    return {
        "turn_tool_cap": _req_int(
            obj["turn_tool_cap"], _join(path, "turn_tool_cap"), minimum=0
        ),
        "scenario_tool_cap": _req_int(
            obj["scenario_tool_cap"],
            _join(path, "scenario_tool_cap"),
            minimum=0,
        ),
        "max_turns": _req_int(
            obj["max_turns"], _join(path, "max_turns"), minimum=1
        ),
        "unit": "actual_outbound_attempt",
    }


def _parse_rerank(raw: Any, path: str) -> dict[str, Any]:
    obj = _req_closed(raw, _RERANK_KEYS, path)
    applicable = _req_bool(obj["applicable"], _join(path, "applicable"))
    policy = _opt_enum(
        obj["policy"], ALLOWED_RERANK_POLICY, _join(path, "policy")
    )
    raw_status = _opt_enum(
        obj["raw_status"], ALLOWED_RERANK_RAW, _join(path, "raw_status")
    )
    effective = _opt_enum(
        obj["effective"], ALLOWED_RERANK_EFF, _join(path, "effective")
    )
    degraded_reason = _opt_reason(
        obj["degraded_reason"], _join(path, "degraded_reason")
    )
    if not applicable:
        if (
            policy is not None
            or raw_status is not None
            or effective is not None
            or degraded_reason is not None
        ):
            raise EligibilityError("invalid_format", path) from None
    else:
        if policy is None or raw_status is None or effective is None:
            raise EligibilityError("invalid_format", path) from None
        if raw_status == "applied" and effective != "enabled":
            raise EligibilityError("invalid_format", path) from None
        if raw_status == "explicit_off" and effective != "disabled":
            raise EligibilityError("invalid_format", path) from None
        if raw_status == "unknown" and effective != "unknown":
            raise EligibilityError("invalid_format", path) from None
        if raw_status == "skipped_empty" and effective == "enabled":
            raise EligibilityError("invalid_format", path) from None
        if raw_status in ("degraded_off", "unmet_unavailable"):
            if degraded_reason is None or effective == "enabled":
                raise EligibilityError("invalid_format", path) from None
    return {
        "applicable": applicable,
        "policy": policy,
        "raw_status": raw_status,
        "effective": effective,
        "degraded_reason": degraded_reason,
    }


def _parse_gen_params(raw: Any, path: str) -> dict[str, Any]:
    obj = _req_closed(raw, _GEN_KEYS, path)
    m_seq = _req_seq(
        obj["missing_evidence_reasons"],
        _join(path, "missing_evidence_reasons"),
    )
    return {
        "temperature": _opt_num(
            obj["temperature"], _join(path, "temperature")
        ),
        "top_p": _opt_num(obj["top_p"], _join(path, "top_p")),
        "frequency_penalty": _opt_num(
            obj["frequency_penalty"], _join(path, "frequency_penalty")
        ),
        "presence_penalty": _opt_num(
            obj["presence_penalty"], _join(path, "presence_penalty")
        ),
        "n": _opt_int(obj["n"], _join(path, "n"), minimum=1),
        "max_tokens": _opt_int(
            obj["max_tokens"], _join(path, "max_tokens"), minimum=1
        ),
        "reasoning_effort": _opt_reason(
            obj["reasoning_effort"], _join(path, "reasoning_effort")
        ),
        "response_format_type": _opt_enum(
            obj["response_format_type"],
            ALLOWED_RESP_FMT,
            _join(path, "response_format_type"),
        ),
        "missing_evidence_reasons": tuple(
            sorted(
                {
                    _req_reason(r, f"{path}.missing_evidence_reasons[{i}]")
                    for i, r in enumerate(m_seq)
                }
            )
        ),
    }


def _parse_turn(raw: Any, path: str) -> dict[str, Any]:
    obj = _req_closed(raw, _TURN_REQUIRED, path, optional=_TURN_OPTIONAL)
    t_seq = _req_int(obj["turn_seq"], _join(path, "turn_seq"), minimum=1)
    prior_tid = _opt_id(obj.get("prior_turn_id"), _join(path, "prior_turn_id"))
    if (t_seq == 1) != (prior_tid is None):
        raise EligibilityError(
            "invalid_format", _join(path, "prior_turn_id")
        ) from None

    input_dig = _req_sha256(obj["input_digest"], _join(path, "input_digest"))
    latest_dig = _req_sha256(
        obj["latest_input_digest"], _join(path, "latest_input_digest")
    )
    supp_count = _req_int(
        obj["supplement_count"], _join(path, "supplement_count"), minimum=0
    )
    raw_supps = _req_seq(
        obj.get("approval_supplements", ()),
        _join(path, "approval_supplements"),
    )
    supps: list[tuple[int, str]] = []
    for idx, item in enumerate(raw_supps):
        sp = f"{path}.approval_supplements[{idx}]"
        sm = _req_closed(item, _SUPP_KEYS, sp)
        seq = _req_int(
            sm["supplement_seq"], _join(sp, "supplement_seq"), minimum=1
        )
        dig = _req_sha256(
            sm["updated_input_digest"], _join(sp, "updated_input_digest")
        )
        supps.append((seq, dig))
    if supp_count == 0:
        if latest_dig != input_dig or supps:
            raise EligibilityError("invalid_format", path) from None
    else:
        if len(supps) != supp_count:
            raise EligibilityError(
                "invalid_format", _join(path, "approval_supplements")
            ) from None
        expected_seqs = list(range(1, supp_count + 1))
        if [s[0] for s in supps] != expected_seqs:
            raise EligibilityError(
                "invalid_format", _join(path, "approval_supplements")
            ) from None
        if supps[-1][1] != latest_dig:
            raise EligibilityError(
                "invalid_format", _join(path, "latest_input_digest")
            ) from None
    return {
        "turn_id": _req_id(obj["turn_id"], _join(path, "turn_id")),
        "turn_seq": t_seq,
        "prior_turn_id": prior_tid,
        "goal_id": _req_id(obj["goal_id"], _join(path, "goal_id")),
        "prior_goal_id": _opt_id(
            obj.get("prior_goal_id"), _join(path, "prior_goal_id")
        ),
        "script_node_id": _opt_id(
            obj.get("script_node_id"), _join(path, "script_node_id")
        ),
        "history_digest": _req_sha256(
            obj["history_digest"], _join(path, "history_digest")
        ),
        "input_digest": input_dig,
        "supplement_count": supp_count,
        "latest_input_digest": latest_dig,
        "approval_supplements": tuple(supps),
        "dispatched": _req_bool(
            obj.get("dispatched", True), _join(path, "dispatched")
        ),
        "no_run_reason": _opt_reason(
            obj.get("no_run_reason"), _join(path, "no_run_reason")
        ),
        "delivered_run_id": _opt_id(
            obj.get("delivered_run_id"), _join(path, "delivered_run_id")
        ),
        "delivered_output_digest": _opt_sha256(
            obj.get("delivered_output_digest"),
            _join(path, "delivered_output_digest"),
        ),
    }


def _parse_unit(raw: Any, path: str) -> dict[str, Any]:
    obj = _req_closed(raw, _UNIT_REQUIRED, path, optional=_UNIT_OPTIONAL)
    out_st = _req_enum(
        obj["selected_output_status"],
        ALLOWED_OUT_STATUS,
        _join(path, "selected_output_status"),
    )
    sub_src = _opt_id(
        obj.get("substitution_source_unit_id"),
        _join(path, "substitution_source_unit_id"),
    )
    sub_rsn = _opt_reason(
        obj.get("substitution_reason"), _join(path, "substitution_reason")
    )
    if out_st == "draft_substituted":
        if sub_src is None or sub_rsn is None:
            raise EligibilityError("invalid_format", path) from None
    elif sub_src is not None or sub_rsn is not None:
        raise EligibilityError("invalid_format", path) from None

    role_models_raw = obj.get("role_models")
    role_models: dict[str, str] = {}
    if role_models_raw is not None:
        if not isinstance(role_models_raw, Mapping):
            raise EligibilityError(
                "invalid_format", _join(path, "role_models")
            ) from None
        for rk, mv in role_models_raw.items():
            role_models[_req_id(rk, _join(path, "role_models"))] = _req_id(
                mv, _join(path, "role_models")
            )
    role_deps_raw = obj.get("role_deployments")
    role_deps: dict[str, str | None] = {}
    if role_deps_raw is not None:
        if not isinstance(role_deps_raw, Mapping):
            raise EligibilityError(
                "invalid_format", _join(path, "role_deployments")
            ) from None
        for rk, dv in role_deps_raw.items():
            role_deps[_req_id(rk, _join(path, "role_deployments"))] = _opt_id(
                dv, _join(path, "role_deployments")
            )
    miss_seq = _req_seq(
        obj.get("missing_evidence_reasons", ()),
        _join(path, "missing_evidence_reasons"),
    )
    return {
        "work_unit_id": _req_id(
            obj["work_unit_id"], _join(path, "work_unit_id")
        ),
        "unit_index": _req_int(
            obj["unit_index"], _join(path, "unit_index"), minimum=0
        ),
        "unit_status": _req_enum(
            obj["unit_status"], ALLOWED_UNIT_STATUS, _join(path, "unit_status")
        ),
        "selected_output_status": out_st,
        "substitution_source_unit_id": sub_src,
        "substitution_reason": sub_rsn,
        "bound_model": _opt_id(
            obj.get("bound_model"), _join(path, "bound_model")
        ),
        "deployment_verified_version": _opt_id(
            obj.get("deployment_verified_version"),
            _join(path, "deployment_verified_version"),
        ),
        "role_models": role_models,
        "role_deployments": role_deps,
        "checkpoint_ref": _opt_id(
            obj.get("checkpoint_ref"), _join(path, "checkpoint_ref")
        ),
        "recovered_from_same_run": _req_bool(
            obj.get("recovered_from_same_run", False),
            _join(path, "recovered_from_same_run"),
        ),
        "missing_evidence_reasons": tuple(
            sorted(
                {
                    _req_reason(r, f"{path}.missing_evidence_reasons[{i}]")
                    for i, r in enumerate(miss_seq)
                }
            )
        ),
    }


def _parse_role(raw: Any, path: str) -> dict[str, Any]:
    obj = _req_closed(raw, _ROLE_REQUIRED, path, optional=_ROLE_OPTIONAL)
    int_rr = (
        _parse_rerank(obj["internal_rerank"], _join(path, "internal_rerank"))
        if obj.get("internal_rerank") is not None
        else {
            "applicable": False,
            "policy": None,
            "raw_status": None,
            "effective": None,
            "degraded_reason": None,
        }
    )
    ext_rr = (
        _parse_rerank(obj["external_rerank"], _join(path, "external_rerank"))
        if obj.get("external_rerank") is not None
        else {
            "applicable": False,
            "policy": None,
            "raw_status": None,
            "effective": None,
            "degraded_reason": None,
        }
    )
    gen_p = (
        _parse_gen_params(
            obj["generation_params"], _join(path, "generation_params")
        )
        if obj.get("generation_params") is not None
        else None
    )
    dev_seq = _req_seq(
        obj.get("policy_deviation_codes", ()),
        _join(path, "policy_deviation_codes"),
    )
    miss_seq = _req_seq(
        obj.get("missing_evidence_reasons", ()),
        _join(path, "missing_evidence_reasons"),
    )
    return {
        "role_key": _req_id(obj["role_key"], _join(path, "role_key")),
        "call_category": _req_enum(
            obj["call_category"],
            ALLOWED_CALL_CAT,
            _join(path, "call_category"),
        ),
        "requested_model": _opt_id(
            obj.get("requested_model"), _join(path, "requested_model")
        ),
        "bound_model": _opt_id(
            obj.get("bound_model"), _join(path, "bound_model")
        ),
        "reported_model": _opt_id(
            obj.get("reported_model"), _join(path, "reported_model")
        ),
        "deployment_verified_version": _opt_id(
            obj.get("deployment_verified_version"),
            _join(path, "deployment_verified_version"),
        ),
        "deployment_evidence_digest": _opt_sha256(
            obj.get("deployment_evidence_digest"),
            _join(path, "deployment_evidence_digest"),
        ),
        "deployment_verified": _opt_bool(
            obj.get("deployment_verified"), _join(path, "deployment_verified")
        ),
        "model_fallback_reason": _opt_reason(
            obj.get("model_fallback_reason"),
            _join(path, "model_fallback_reason"),
        ),
        "seed_sent": _opt_int(
            obj.get("seed_sent"), _join(path, "seed_sent"), minimum=0
        ),
        "seed_verification": _req_enum(
            obj.get("seed_verification", "not_applicable"),
            ALLOWED_SEED_VER,
            _join(path, "seed_verification"),
        ),
        "retrieval_mode": _req_enum(
            obj.get("retrieval_mode", "none"),
            ALLOWED_RETR_MODE,
            _join(path, "retrieval_mode"),
        ),
        "retrieval_scope_digest": _opt_sha256(
            obj.get("retrieval_scope_digest"),
            _join(path, "retrieval_scope_digest"),
        ),
        "internal_rerank": int_rr,
        "external_rerank": ext_rr,
        "service_version": _opt_id(
            obj.get("service_version"), _join(path, "service_version")
        ),
        "data_snapshot_version": _opt_id(
            obj.get("data_snapshot_version"),
            _join(path, "data_snapshot_version"),
        ),
        "generation_params": gen_p,
        "policy_deviation_codes": tuple(
            sorted(
                {
                    _req_reason(c, f"{path}.policy_deviation_codes[{i}]")
                    for i, c in enumerate(dev_seq)
                }
            )
        ),
        "execution_source": _req_enum(
            obj.get("execution_source", "attempt"),
            ALLOWED_EXEC_SOURCE,
            _join(path, "execution_source"),
        ),
        "attempt_model_conflict": _req_bool(
            obj.get("attempt_model_conflict", False),
            _join(path, "attempt_model_conflict"),
        ),
        "attempt_param_conflict": _req_bool(
            obj.get("attempt_param_conflict", False),
            _join(path, "attempt_param_conflict"),
        ),
        "attempt_retrieval_conflict": _req_bool(
            obj.get("attempt_retrieval_conflict", False),
            _join(path, "attempt_retrieval_conflict"),
        ),
        "attempt_service_conflict": _req_bool(
            obj.get("attempt_service_conflict", False),
            _join(path, "attempt_service_conflict"),
        ),
        "missing_evidence_reasons": tuple(
            sorted(
                {
                    _req_reason(r, f"{path}.missing_evidence_reasons[{i}]")
                    for i, r in enumerate(miss_seq)
                }
            )
        ),
    }


def _parse_stage(raw: Any, path: str) -> dict[str, Any]:
    obj = _req_closed(raw, _STAGE_REQUIRED, path, optional=_STAGE_OPTIONAL)
    prompt_tpls = obj.get("prompt_templates")
    parsed_tpls: tuple[dict[str, str], ...] | None = None
    if prompt_tpls is not None:
        t_seq = _req_seq(prompt_tpls, _join(path, "prompt_templates"))
        parsed_tpls = tuple(
            {
                "template_id": _req_id(
                    _req_closed(
                        item, _PROMPT_TPL_KEYS, f"{path}.prompt_templates[{i}]"
                    )["template_id"],
                    f"{path}.prompt_templates[{i}].template_id",
                ),
                "sha256": _req_sha256(
                    item["sha256"], f"{path}.prompt_templates[{i}].sha256"
                ),
            }
            for i, item in enumerate(t_seq)
        )
    tool_perms_raw = obj.get("tool_permissions")
    tool_perms: tuple[str, ...] | None = None
    if tool_perms_raw is not None:
        tp_seq = _req_seq(tool_perms_raw, _join(path, "tool_permissions"))
        tool_perms = tuple(
            sorted(
                {
                    _req_id(t, f"{path}.tool_permissions[{i}]")
                    for i, t in enumerate(tp_seq)
                }
            )
        )
    retry_raw = obj.get("retry_policy")
    retry_pol: dict[str, Any] | None = None
    if retry_raw is not None:
        rm = _req_closed(retry_raw, _RETRY_KEYS, _join(path, "retry_policy"))
        retry_pol = {
            "max_attempts": _req_int(
                rm["max_attempts"],
                _join(path, "retry_policy.max_attempts"),
                minimum=1,
            ),
            "backoff": _req_id(
                rm["backoff"], _join(path, "retry_policy.backoff")
            ),
        }
    exp_seq = _req_seq(
        obj.get("expected_unit_ids", ()), _join(path, "expected_unit_ids")
    )
    exp_ids = tuple(
        _req_id(uid, f"{path}.expected_unit_ids[{i}]")
        for i, uid in enumerate(exp_seq)
    )
    if len(set(exp_ids)) != len(exp_ids):
        raise EligibilityError(
            "invalid_format", _join(path, "expected_unit_ids")
        ) from None

    units_seq = _req_seq(obj.get("work_units", ()), _join(path, "work_units"))
    parsed_units: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    seen_uindices: set[int] = set()
    for i, raw_u in enumerate(units_seq):
        up = f"{path}.work_units[{i}]"
        u = _parse_unit(raw_u, up)
        if u["work_unit_id"] in seen_uids:
            raise EligibilityError(
                "invalid_format", f"{up}.work_unit_id"
            ) from None
        if u["unit_index"] in seen_uindices:
            raise EligibilityError(
                "invalid_format", f"{up}.unit_index"
            ) from None
        seen_uids.add(u["work_unit_id"])
        seen_uindices.add(u["unit_index"])
        parsed_units.append(u)
    units = sorted(
        parsed_units, key=lambda u: (u["unit_index"], u["work_unit_id"])
    )

    roles_seq = _req_seq(obj.get("roles", ()), _join(path, "roles"))
    roles: dict[str, dict[str, Any]] = {}
    for i, item in enumerate(roles_seq):
        parsed_role = _parse_role(item, f"{path}.roles[{i}]")
        rkey = parsed_role["role_key"]
        if rkey in roles:
            raise EligibilityError(
                "invalid_format", f"{path}.roles[{i}].role_key"
            ) from None
        roles[rkey] = parsed_role

    miss_seq = _req_seq(
        obj.get("missing_evidence_reasons", ()),
        _join(path, "missing_evidence_reasons"),
    )
    return {
        "stage_key": _req_id(obj["stage_key"], _join(path, "stage_key")),
        "stage_order": _req_int(
            obj["stage_order"], _join(path, "stage_order"), minimum=0
        ),
        "stage_entry_seq": _req_int(
            obj.get("stage_entry_seq", 1),
            _join(path, "stage_entry_seq"),
            minimum=1,
        ),
        "turn_seq": _opt_int(
            obj.get("turn_seq"), _join(path, "turn_seq"), minimum=1
        ),
        "run_id": _opt_id(obj.get("run_id"), _join(path, "run_id")),
        "stage_id": _opt_id(obj.get("stage_id"), _join(path, "stage_id")),
        "stage_status": _req_enum(
            obj["stage_status"],
            ALLOWED_STAGE_STATUS,
            _join(path, "stage_status"),
        ),
        "upstream_input_source": _opt_enum(
            obj.get("upstream_input_source"),
            ALLOWED_UPSTREAM,
            _join(path, "upstream_input_source"),
        ),
        "upstream_section_digest": _opt_sha256(
            obj.get("upstream_section_digest"),
            _join(path, "upstream_section_digest"),
        ),
        "stage_input_digest": _opt_sha256(
            obj.get("stage_input_digest"), _join(path, "stage_input_digest")
        ),
        "stage_output_digest": _opt_sha256(
            obj.get("stage_output_digest"), _join(path, "stage_output_digest")
        ),
        "consumed_upstream_stage_key": _opt_id(
            obj.get("consumed_upstream_stage_key"),
            _join(path, "consumed_upstream_stage_key"),
        ),
        "consumed_upstream_output_digest": _opt_sha256(
            obj.get("consumed_upstream_output_digest"),
            _join(path, "consumed_upstream_output_digest"),
        ),
        "evidence_digest": _opt_sha256(
            obj.get("evidence_digest"), _join(path, "evidence_digest")
        ),
        "evidence_access_digest": _opt_sha256(
            obj.get("evidence_access_digest"),
            _join(path, "evidence_access_digest"),
        ),
        "prompt_digest": _opt_sha256(
            obj.get("prompt_digest"), _join(path, "prompt_digest")
        ),
        "prompt_templates": parsed_tpls,
        "tool_permissions": tool_perms,
        "network_access": _opt_enum(
            obj.get("network_access"),
            ALLOWED_NET_ACCESS,
            _join(path, "network_access"),
        ),
        "network_allowlist_digest": _opt_sha256(
            obj.get("network_allowlist_digest"),
            _join(path, "network_allowlist_digest"),
        ),
        "retry_policy": retry_pol,
        "cache_policy": _opt_id(
            obj.get("cache_policy"), _join(path, "cache_policy")
        ),
        "dedup_policy": _opt_id(
            obj.get("dedup_policy"), _join(path, "dedup_policy")
        ),
        "cache_identity": _opt_id(
            obj.get("cache_identity"), _join(path, "cache_identity")
        ),
        "dedup_identity": _opt_id(
            obj.get("dedup_identity"), _join(path, "dedup_identity")
        ),
        "retrieval_policy": _opt_id(
            obj.get("retrieval_policy"), _join(path, "retrieval_policy")
        ),
        "internal_rerank_policy": _opt_enum(
            obj.get("internal_rerank_policy"),
            ALLOWED_RERANK_POLICY,
            _join(path, "internal_rerank_policy"),
        ),
        "external_rerank_policy": _opt_enum(
            obj.get("external_rerank_policy"),
            ALLOWED_RERANK_POLICY,
            _join(path, "external_rerank_policy"),
        ),
        "non_target_service_config_digest": _opt_sha256(
            obj.get("non_target_service_config_digest"),
            _join(path, "non_target_service_config_digest"),
        ),
        "expected_unit_ids": exp_ids,
        "aggregation_status": _req_enum(
            obj.get("aggregation_status", "not_applicable"),
            ALLOWED_AGG_STATUS,
            _join(path, "aggregation_status"),
        ),
        "work_units": tuple(units),
        "roles": roles,
        "missing_evidence_reasons": tuple(
            sorted(
                {
                    _req_reason(r, f"{path}.missing_evidence_reasons[{i}]")
                    for i, r in enumerate(miss_seq)
                }
            )
        ),
    }


def _parse_isolation(raw: Any, path: str) -> dict[str, Any]:
    obj = _req_closed(raw, _ISO_REQUIRED, path, optional=_ISO_OPTIONAL)
    c_seq = _req_seq(
        obj.get("cache_source_scopes", ()),
        _join(path, "cache_source_scopes"),
    )
    d_seq = _req_seq(
        obj.get("dedup_source_scopes", ()),
        _join(path, "dedup_source_scopes"),
    )
    return {
        "isolation_verified": _req_bool(
            obj["isolation_verified"], _join(path, "isolation_verified")
        ),
        "cache_policy": _opt_id(
            obj.get("cache_policy"), _join(path, "cache_policy")
        ),
        "dedup_policy": _opt_id(
            obj.get("dedup_policy"), _join(path, "dedup_policy")
        ),
        "cache_identity": _opt_id(
            obj.get("cache_identity"), _join(path, "cache_identity")
        ),
        "dedup_identity": _opt_id(
            obj.get("dedup_identity"), _join(path, "dedup_identity")
        ),
        "cache_source_scopes": tuple(
            sorted(
                {
                    _req_enum(
                        s, ALLOWED_CACHE_SCOPE,
                        f"{path}.cache_source_scopes[{i}]",
                    )
                    for i, s in enumerate(c_seq)
                }
            )
        ),
        "dedup_source_scopes": tuple(
            sorted(
                {
                    _req_enum(
                        s, ALLOWED_CACHE_SCOPE,
                        f"{path}.dedup_source_scopes[{i}]",
                    )
                    for i, s in enumerate(d_seq)
                }
            )
        ),
        "shared_inflight_coalescing": _opt_bool(
            obj.get("shared_inflight_coalescing", False),
            _join(path, "shared_inflight_coalescing"),
        ),
        "registry_bleed": _opt_bool(
            obj.get("registry_bleed", False), _join(path, "registry_bleed")
        ),
    }


def _parse_routing(raw: Any, path: str) -> dict[str, Any]:
    obj = _req_closed(
        raw, _ROUTING_REQUIRED, path, optional=_ROUTING_OPTIONAL
    )
    auth_seq = _req_seq(
        obj.get("authorized_candidates", ()),
        _join(path, "authorized_candidates"),
    )
    return {
        "candidate_set_digest": _opt_sha256(
            obj.get("candidate_set_digest"),
            _join(path, "candidate_set_digest"),
        ),
        "candidate_count": _opt_int(
            obj.get("candidate_count"),
            _join(path, "candidate_count"),
            minimum=0,
        ),
        "c8_intent_ref": _opt_reason(
            obj.get("c8_intent_ref"), _join(path, "c8_intent_ref")
        ),
        "selected_agent": _opt_id(
            obj.get("selected_agent"), _join(path, "selected_agent")
        ),
        "params_valid": _opt_bool(
            obj.get("params_valid"), _join(path, "params_valid")
        ),
        "dispatched": _req_bool(obj["dispatched"], _join(path, "dispatched")),
        "out_of_scope_dispatched": _req_bool(
            obj.get("out_of_scope_dispatched", False),
            _join(path, "out_of_scope_dispatched"),
        ),
        "authorized_candidates": tuple(
            _req_id(a, f"{path}.authorized_candidates[{i}]")
            for i, a in enumerate(auth_seq)
        ),
    }


def _parse_data_chain(raw: Any, path: str) -> dict[str, Any]:
    obj = _req_closed(
        raw, _DATA_CHAIN_REQUIRED, path, optional=_DATA_CHAIN_OPTIONAL
    )
    return {
        "input_variant": _req_enum(
            obj["input_variant"],
            ALLOWED_INPUT_VARIANTS,
            _join(path, "input_variant"),
        ),
        "service_version": _opt_id(
            obj.get("service_version"), _join(path, "service_version")
        ),
        "data_snapshot_version": _opt_id(
            obj.get("data_snapshot_version"),
            _join(path, "data_snapshot_version"),
        ),
        "truncated": _req_bool(
            obj.get("truncated", False), _join(path, "truncated")
        ),
        "full_result_verified": _opt_bool(
            obj.get("full_result_verified"),
            _join(path, "full_result_verified"),
        ),
    }


def _parse_evidence_levels(raw: Any, path: str) -> dict[str, str]:
    obj = _req_closed(raw, frozenset(c5_audit.EVIDENCE_DIMENSIONS), path)
    return {
        dim: _req_enum(obj[dim], ALLOWED_EVIDENCE_LEVELS, _join(path, dim))
        for dim in c5_audit.EVIDENCE_DIMENSIONS
    }


def _parse_fact(raw: Row, side: str) -> dict[str, Any]:
    _scan_input_safety(raw, side)
    obj = _req_closed(raw, _FACT_REQUIRED, side, optional=_FACT_OPTIONAL)
    if _req_int(obj["schema_version"], f"{side}.schema_version") != (
        SCHEMA_VERSION
    ):
        raise EligibilityError(
            "invalid_format", f"{side}.schema_version"
        ) from None

    rand_proto = _req_enum(
        obj["randomness_protocol"],
        ALLOWED_FACT_RANDOMNESS,
        f"{side}.randomness_protocol",
    )
    seed_req = _opt_int(
        obj.get("seed_requested"), f"{side}.seed_requested", minimum=0
    )
    if rand_proto == "natural_random" and seed_req is not None:
        raise EligibilityError(
            "invalid_format", f"{side}.seed_requested"
        ) from None

    obs_mode = _req_enum(
        obj["observation_mode"], ALLOWED_OBS_MODES, f"{side}.observation_mode"
    )
    obs_ver_raw = _opt_bool(
        obj.get("observation_verified"), f"{side}.observation_verified"
    )
    obs_verified = False if obs_ver_raw is None else obs_ver_raw

    turns_seq = _req_seq(obj.get("turns", ()), f"{side}.turns")
    turns = sorted(
        (
            _parse_turn(t, f"{side}.turns[{i}]")
            for i, t in enumerate(turns_seq)
        ),
        key=lambda t: t["turn_seq"],
    )
    if turns:
        if [t["turn_seq"] for t in turns] != list(range(1, len(turns) + 1)):
            raise EligibilityError("invalid_format", f"{side}.turns") from None
        for idx in range(1, len(turns)):
            if turns[idx]["prior_turn_id"] != turns[idx - 1]["turn_id"]:
                raise EligibilityError(
                    "invalid_format", f"{side}.turns[{idx}].prior_turn_id"
                ) from None

    stages_seq = _req_seq(obj["stages"], f"{side}.stages")
    stages_by_inst: dict[tuple[int, str, int], dict[str, Any]] = {}
    for i, item in enumerate(stages_seq):
        st = _parse_stage(item, f"{side}.stages[{i}]")
        ikey = (
            0 if st["turn_seq"] is None else st["turn_seq"],
            st["stage_key"],
            st["stage_entry_seq"],
        )
        if ikey in stages_by_inst:
            raise EligibilityError(
                "invalid_format", f"{side}.stages[{i}].stage_key"
            ) from None
        stages_by_inst[ikey] = st

    mat_seq = _req_seq(obj.get("material_refs", ()), f"{side}.material_refs")
    material_refs = tuple(
        _req_id(m, f"{side}.material_refs[{i}]") for i, m in enumerate(mat_seq)
    )
    ord_ev_raw = obj.get("ordered_evidence_digests")
    ordered_ev: tuple[str, ...] | None = None
    if ord_ev_raw is not None:
        oe_seq = _req_seq(ord_ev_raw, f"{side}.ordered_evidence_digests")
        ordered_ev = tuple(
            _req_sha256(d, f"{side}.ordered_evidence_digests[{i}]")
            for i, d in enumerate(oe_seq)
        )
    miss_seq = _req_seq(
        obj.get("missing_evidence_reasons", ()),
        f"{side}.missing_evidence_reasons",
    )
    non_attr_seq = _req_seq(
        obj.get("non_attributable_reasons", ()),
        f"{side}.non_attributable_reasons",
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": _req_id(
            obj["experiment_id"], f"{side}.experiment_id"
        ),
        "batch_id": _opt_id(obj.get("batch_id"), f"{side}.batch_id"),
        "batch_revision": _opt_int(
            obj.get("batch_revision"), f"{side}.batch_revision", minimum=1
        ),
        "observation_id": _opt_id(
            obj.get("observation_id"), f"{side}.observation_id"
        ),
        "cell_id": _req_id(obj["cell_id"], f"{side}.cell_id"),
        "scenario_id": _req_id(obj["scenario_id"], f"{side}.scenario_id"),
        "question_id": _req_id(obj["question_id"], f"{side}.question_id"),
        "replicate_id": _req_id(obj["replicate_id"], f"{side}.replicate_id"),
        "arm_id": _req_id(obj["arm_id"], f"{side}.arm_id"),
        "executor_repo": _req_enum(
            obj["executor_repo"], ALLOWED_EXECUTORS, f"{side}.executor_repo"
        ),
        "input_source_stratum": _req_enum(
            obj["input_source_stratum"],
            ALLOWED_STRATA,
            f"{side}.input_source_stratum",
        ),
        "execution_mode": _req_enum(
            obj["execution_mode"],
            ALLOWED_EXECUTION_MODES,
            f"{side}.execution_mode",
        ),
        "entry_mode": _req_enum(
            obj["entry_mode"], ALLOWED_ENTRY_MODES, f"{side}.entry_mode"
        ),
        "evidence_mode": _req_enum(
            obj["evidence_mode"],
            ALLOWED_FACT_EVIDENCE_MODES,
            f"{side}.evidence_mode",
        ),
        "randomness_protocol": rand_proto,
        "observation_mode": obs_mode,
        "observation_verified": obs_verified,
        "audit_admitted": _opt_bool(
            obj.get("audit_admitted"), f"{side}.audit_admitted"
        ),
        "witness_verified": _opt_bool(
            obj.get("witness_verified"), f"{side}.witness_verified"
        ),
        "isolated": _req_bool(obj.get("isolated", False), f"{side}.isolated"),
        "upstream_disposition": _opt_enum(
            obj.get("upstream_disposition"),
            ALLOWED_UPSTREAM_DISPOSITIONS,
            f"{side}.upstream_disposition",
        ),
        "workflow_profile": _opt_id(
            obj["workflow_profile"], f"{side}.workflow_profile"
        ),
        "workflow_version": _opt_id(
            obj["workflow_version"], f"{side}.workflow_version"
        ),
        "run_id": _opt_id(obj.get("run_id"), f"{side}.run_id"),
        "run_role": _opt_enum(
            obj.get("run_role"), ALLOWED_RUN_ROLES, f"{side}.run_role"
        ),
        "requested_config": _opt_id(
            obj.get("requested_config"), f"{side}.requested_config"
        ),
        "output_version": _opt_id(
            obj.get("output_version"), f"{side}.output_version"
        ),
        "output_digest": _opt_sha256(
            obj.get("output_digest"), f"{side}.output_digest"
        ),
        "effective_config_digest": _opt_sha256(
            obj.get("effective_config_digest"),
            f"{side}.effective_config_digest",
        ),
        "run_receipt_digest": _opt_sha256(
            obj.get("run_receipt_digest"), f"{side}.run_receipt_digest"
        ),
        "budget_policy": _parse_budget_policy(
            obj["budget_policy"], f"{side}.budget_policy"
        ),
        "progress_state": _req_enum(
            obj["progress_state"], ALLOWED_PROGRESS, f"{side}.progress_state"
        ),
        "run_status": _req_enum(
            obj["run_status"], ALLOWED_RUN_STATUS, f"{side}.run_status"
        ),
        "budget_status": _req_enum(
            obj["budget_status"],
            ALLOWED_BUDGET_STATUS,
            f"{side}.budget_status",
        ),
        "budget_violation": _req_bool(
            obj.get("budget_violation", False), f"{side}.budget_violation"
        ),
        "seed_requested": seed_req,
        "initial_goal_id": _opt_id(
            obj.get("initial_goal_id"), f"{side}.initial_goal_id"
        ),
        "initial_goal_digest": _opt_sha256(
            obj.get("initial_goal_digest"), f"{side}.initial_goal_digest"
        ),
        "material_refs": material_refs,
        "materials_digest": _opt_sha256(
            obj.get("materials_digest"), f"{side}.materials_digest"
        ),
        "evidence_snapshot": _opt_sha256(
            obj.get("evidence_snapshot"), f"{side}.evidence_snapshot"
        ),
        "ordered_evidence_digests": ordered_ev,
        "truncation_boundary_digest": _opt_sha256(
            obj.get("truncation_boundary_digest"),
            f"{side}.truncation_boundary_digest",
        ),
        "evidence_access_digest": _opt_sha256(
            obj.get("evidence_access_digest"), f"{side}.evidence_access_digest"
        ),
        "corpus_window_version": _opt_id(
            obj.get("corpus_window_version"), f"{side}.corpus_window_version"
        ),
        "corpus_comparability_verified": _opt_bool(
            obj.get("corpus_comparability_verified"),
            f"{side}.corpus_comparability_verified",
        ),
        "script_digest": _opt_sha256(
            obj.get("script_digest"), f"{side}.script_digest"
        ),
        "info_supply_rules_digest": _opt_sha256(
            obj.get("info_supply_rules_digest"),
            f"{side}.info_supply_rules_digest",
        ),
        "script_uncovered": _req_bool(
            obj.get("script_uncovered", False), f"{side}.script_uncovered"
        ),
        "ad_hoc_reply": _req_bool(
            obj.get("ad_hoc_reply", False), f"{side}.ad_hoc_reply"
        ),
        "turns": tuple(turns),
        "stages": stages_by_inst,
        "isolation": (
            _parse_isolation(obj["isolation"], f"{side}.isolation")
            if obj.get("isolation") is not None
            else None
        ),
        "routing": (
            _parse_routing(obj["routing"], f"{side}.routing")
            if obj.get("routing") is not None
            else None
        ),
        "data_chain": (
            _parse_data_chain(obj["data_chain"], f"{side}.data_chain")
            if obj.get("data_chain") is not None
            else None
        ),
        "evidence_levels": (
            _parse_evidence_levels(
                obj["evidence_levels"], f"{side}.evidence_levels"
            )
            if obj.get("evidence_levels") is not None
            else None
        ),
        "missing_evidence_reasons": tuple(
            sorted(
                {
                    _req_reason(r, f"{side}.missing_evidence_reasons[{i}]")
                    for i, r in enumerate(miss_seq)
                }
            )
        ),
        "non_attributable_reasons": tuple(
            sorted(
                {
                    _req_reason(r, f"{side}.non_attributable_reasons[{i}]")
                    for i, r in enumerate(non_attr_seq)
                }
            )
        ),
    }


# ---------------------------------------------------------------------------
# Non-short-circuiting comparison accumulator & phase evaluators
# ---------------------------------------------------------------------------


class _Collector:
    """Accumulates diffs, logical factors, checks, states, and exclusions."""

    def __init__(self, comparison_id: str) -> None:
        self.comparison_id = comparison_id
        self.exclusions: list[dict[str, Any]] = []
        self.real_exclusion_codes: set[str] = set()
        self.states: set[str] = set()
        self.factors: set[str] = set()
        self.diff_paths: set[str] = set()
        self.allowed_diff_paths: set[str] = set()
        self.disallowed_diff_paths: set[str] = set()
        self.model_pairs: list[tuple[str, str]] = []
        self.target_model_loci_changed: set[tuple[str, str, str]] = set()
        self.target_model_loci_unchanged: set[tuple[str, str, str]] = set()
        self.retrieval_pairs: list[tuple[str, str]] = []
        self.retrieval_unknown_seen: bool = False
        self.rerank_pairs: dict[str, list[tuple[str, str]]] = {
            "internal_rerank": [],
            "external_rerank": [],
        }
        self.rerank_applicable_seen: dict[str, bool] = {
            "internal_rerank": False,
            "external_rerank": False,
        }
        self.rerank_unknown_seen: dict[str, bool] = {
            "internal_rerank": False,
            "external_rerank": False,
        }
        self.checks: dict[str, bool] = {
            "source_locked": True,
            "protocol_locked": True,
            "evidence_locked": True,
            "isolation_verified": True,
            "intervention_applied": True,
            "direction_verified": True,
            "whole_stage_verified": True,
            "downstream_consumed": True,
            "downstream_verified": True,
            "rerank_verified": True,
            "model_lineage_verified": True,
            "turn_comparable": True,
            "goal_comparable": True,
            "real_observation_verified": False,
        }

    def exclude(
        self,
        code: str,
        path: str,
        *,
        object_kind: str = "comparison",
        object_id: str | None = None,
        state: str | None = None,
    ) -> None:
        oid = self.comparison_id if object_id is None else object_id
        self.exclusions.append(
            c5_audit.make_reason(code, path, object_kind, oid)
        )
        if state is not None:
            self.states.add(state)

    def add_diff(self, path: str, *, allowed: bool) -> None:
        self.diff_paths.add(path)
        if allowed:
            self.allowed_diff_paths.add(path)
        else:
            self.disallowed_diff_paths.add(path)


def _stage_label(ikey: tuple[int, str, int]) -> str:
    tseq, skey, eseq = ikey
    parts = [skey]
    if tseq > 0:
        parts.insert(0, f"t{tseq}")
    if eseq > 1:
        parts.append(f"e{eseq}")
    return ":".join(parts)


def _check_identity_and_modes(
    spec: dict[str, Any],
    left: dict[str, Any],
    right: dict[str, Any],
    col: _Collector,
) -> None:
    if (
        left["experiment_id"] != spec["experiment_id"]
        or right["experiment_id"] != spec["experiment_id"]
    ):
        col.checks["source_locked"] = False
        col.exclude("experiment_id_mismatch", "experiment_id")
    if spec["arm_a_id"] == spec["arm_b_id"]:
        col.checks["source_locked"] = False
        col.exclude("same_arm_comparison", "spec.arm_b_id")
    if left["arm_id"] != spec["arm_a_id"]:
        col.checks["source_locked"] = False
        col.exclude(
            "arm_mismatch", "left.arm_id",
            object_kind="cell", object_id=left["cell_id"],
        )
    if right["arm_id"] != spec["arm_b_id"]:
        col.checks["source_locked"] = False
        col.exclude(
            "arm_mismatch", "right.arm_id",
            object_kind="cell", object_id=right["cell_id"],
        )
    if left["cell_id"] == right["cell_id"]:
        col.checks["source_locked"] = False
        col.exclude("same_cell_comparison", "right.cell_id")
    if left["replicate_id"] != right["replicate_id"]:
        col.checks["source_locked"] = False
        col.exclude("replicate_mismatch", "replicate_id")
    if left["question_id"] != right["question_id"]:
        col.checks["source_locked"] = False
        col.exclude("question_id_mismatch", "question_id")
    if left["input_source_stratum"] != right["input_source_stratum"]:
        col.checks["source_locked"] = False
        col.exclude("input_source_stratum_mismatch", "input_source_stratum")
    if (
        spec["comparison_unit"] in ("local_stage", "downstream")
        and left["scenario_id"] != right["scenario_id"]
    ):
        col.checks["source_locked"] = False
        col.checks["whole_stage_verified"] = False
        col.exclude("stage_input_instance_mismatch", "scenario_id")

    if left["execution_mode"] != right["execution_mode"]:
        col.checks["protocol_locked"] = False
        col.exclude("execution_mode_mismatch", "execution_mode")
        if "product_baseline" in (
            left["execution_mode"], right["execution_mode"]
        ):
            col.exclude(
                "product_baseline_mixed_with_controlled", "execution_mode"
            )
    if spec["execution_mode"] is not None:
        for side, fact in (("left", left), ("right", right)):
            if fact["execution_mode"] != spec["execution_mode"]:
                col.checks["protocol_locked"] = False
                col.exclude(
                    "spec_execution_mode_mismatch", f"{side}.execution_mode"
                )
    if (
        spec["comparison_family"] in ("model_comparison", "component_ablation")
        and "product_baseline"
        in (left["execution_mode"], right["execution_mode"])
    ):
        col.checks["protocol_locked"] = False
        col.exclude("product_baseline_not_single_factor", "execution_mode")

    if left["entry_mode"] != right["entry_mode"]:
        col.checks["protocol_locked"] = False
        col.exclude("entry_mode_mismatch", "entry_mode")
    if spec["entry_mode"] is not None:
        for side, fact in (("left", left), ("right", right)):
            if fact["entry_mode"] != spec["entry_mode"]:
                col.checks["protocol_locked"] = False
                col.exclude("spec_entry_mode_mismatch", f"{side}.entry_mode")
    if spec["comparison_family"] != spec["inferred_family"]:
        col.checks["protocol_locked"] = False
        col.exclude("comparison_family_mismatch", "spec.comparison_family")
    if spec["comparison_family"] == "routing_diagnostic" and (
        left["entry_mode"] != "expert_auto"
        or right["entry_mode"] != "expert_auto"
    ):
        col.checks["protocol_locked"] = False
        col.exclude("routing_requires_expert_auto", "entry_mode")

    legal_for_target = FACTOR_ALLOWED_FIELDS[spec["target_factor"]]
    for field in spec["allowed_changed_fields"]:
        if field not in legal_for_target:
            col.checks["protocol_locked"] = False
            col.exclude(
                "target_factor_field_violation",
                f"spec.allowed_changed_fields.{_safe_key(field)}",
            )

    if (
        left["randomness_protocol"] == "unknown"
        or right["randomness_protocol"] == "unknown"
    ):
        col.checks["protocol_locked"] = False
        col.exclude(
            "unknown_randomness_protocol",
            "randomness_protocol",
            state="unknown_fact",
        )
    if left["randomness_protocol"] != right["randomness_protocol"]:
        col.checks["protocol_locked"] = False
        col.exclude("randomness_protocol_mismatch", "randomness_protocol")
    if spec["randomness_protocol"] is not None:
        for side, fact in (("left", left), ("right", right)):
            if fact["randomness_protocol"] != spec["randomness_protocol"]:
                col.checks["protocol_locked"] = False
                col.exclude(
                    "spec_randomness_protocol_mismatch",
                    f"{side}.randomness_protocol",
                )
    if (
        left["randomness_protocol"] == "seed_controlled"
        and right["randomness_protocol"] == "seed_controlled"
    ):
        if left["seed_requested"] is None or right["seed_requested"] is None:
            col.checks["protocol_locked"] = False
            col.exclude(
                "seed_unverified", "seed_requested", state="unknown_fact"
            )
        elif left["seed_requested"] != right["seed_requested"]:
            col.checks["protocol_locked"] = False
            col.add_diff("seed_requested", allowed=False)
            col.exclude(
                "seed_requested_mismatch",
                "seed_requested",
                state="unregistered_deviation",
            )

    if left["budget_policy"] != right["budget_policy"]:
        col.checks["protocol_locked"] = False
        col.add_diff("budget_policy", allowed=False)
        col.exclude(
            "budget_policy_mismatch",
            "budget_policy",
            state="unregistered_deviation",
        )


def _check_observation_and_health(
    left: dict[str, Any], right: dict[str, Any], col: _Collector
) -> None:
    l_obs = left["observation_mode"]
    r_obs = right["observation_mode"]
    if l_obs == "unknown" or r_obs == "unknown":
        col.exclude(
            "unknown_observation_mode",
            "observation_mode",
            state="unknown_fact",
        )
        col.real_exclusion_codes.add("unknown_observation_mode")
    if l_obs != r_obs:
        col.exclude("observation_mode_mismatch", "observation_mode")
        col.real_exclusion_codes.add("observation_mode_mismatch")
    if l_obs == "synthetic" or r_obs == "synthetic":
        col.real_exclusion_codes.add("synthetic_observation")

    for side, fact in (("left", left), ("right", right)):
        cid = fact["cell_id"]
        if fact["witness_verified"] is False:
            col.exclude(
                "witness_unverified",
                f"{side}.witness_verified",
                object_kind="cell",
                object_id=cid,
                state="unknown_fact",
            )
            col.real_exclusion_codes.add("witness_unverified")
        if fact["observation_mode"] == "observed" and not (
            fact["observation_verified"]
        ):
            col.exclude(
                "unverified_observation_mode",
                f"{side}.observation_verified",
                object_kind="cell",
                object_id=cid,
                state="unknown_fact",
            )
            col.real_exclusion_codes.add("unverified_observation_mode")

        is_clean_synthetic_audit = (
            fact["observation_mode"] == "synthetic"
            and fact["upstream_disposition"] == "synthetic_only"
            and not fact["isolated"]
            and fact["budget_status"] == "verified"
            and fact["witness_verified"] is not False
        )
        if fact["audit_admitted"] is False and not is_clean_synthetic_audit:
            col.exclude(
                "upstream_audit_not_admitted",
                f"{side}.audit_admitted",
                object_kind="cell",
                object_id=cid,
            )
            col.real_exclusion_codes.add("upstream_audit_not_admitted")
        if fact["isolated"]:
            col.exclude(
                "upstream_isolated",
                f"{side}.isolated",
                object_kind="cell",
                object_id=cid,
            )
        disp = fact["upstream_disposition"]
        if disp is not None and disp not in _PASSING_UPSTREAM_DISPOSITIONS:
            col.exclude(
                "upstream_disposition_ineligible",
                f"{side}.upstream_disposition",
                object_kind="cell",
                object_id=cid,
            )
        if fact["progress_state"] != "terminal":
            col.exclude(
                "non_terminal_execution",
                f"{side}.progress_state",
                object_kind="cell",
                object_id=cid,
                state="unknown_fact",
            )
        if fact["run_status"] == "unknown":
            col.exclude(
                "unknown_run_status",
                f"{side}.run_status",
                object_kind="cell",
                object_id=cid,
                state="unknown_fact",
            )
        elif fact["run_status"] != "succeeded":
            col.exclude(
                "non_succeeded_run",
                f"{side}.run_status",
                object_kind="cell",
                object_id=cid,
            )
        if fact["budget_status"] == "violated" or fact["budget_violation"]:
            col.exclude(
                "budget_violated",
                f"{side}.budget_status",
                object_kind="cell",
                object_id=cid,
            )
        elif fact["budget_status"] == "unverified":
            col.exclude(
                "budget_unverified",
                f"{side}.budget_status",
                object_kind="cell",
                object_id=cid,
                state="unknown_fact",
            )
        if fact["missing_evidence_reasons"]:
            col.exclude(
                "missing_evidence",
                f"{side}.missing_evidence_reasons",
                object_kind="cell",
                object_id=cid,
                state="unknown_fact",
            )
        if fact["non_attributable_reasons"]:
            col.exclude(
                "upstream_non_attributable",
                f"{side}.non_attributable_reasons",
                object_kind="cell",
                object_id=cid,
            )
        ev_levels = fact["evidence_levels"]
        if ev_levels is not None:
            for dim, lvl in ev_levels.items():
                if lvl in ("missing_material", "digest_only"):
                    col.exclude(
                        f"unverified_evidence_{dim}",
                        f"{side}.evidence_levels.{dim}",
                        object_kind="cell",
                        object_id=cid,
                        state="unknown_fact",
                    )

    col.checks["real_observation_verified"] = (
        l_obs == "observed"
        and r_obs == "observed"
        and left["observation_verified"] is True
        and right["observation_verified"] is True
        and left["audit_admitted"] is not False
        and right["audit_admitted"] is not False
        and left["witness_verified"] is not False
        and right["witness_verified"] is not False
    )


def _check_evidence_conditions(
    spec: dict[str, Any],
    left: dict[str, Any],
    right: dict[str, Any],
    col: _Collector,
) -> None:
    if (
        left["evidence_mode"] == "unknown"
        or right["evidence_mode"] == "unknown"
    ):
        col.checks["evidence_locked"] = False
        col.exclude(
            "unknown_evidence_mode", "evidence_mode", state="unknown_fact"
        )
    if left["evidence_mode"] != right["evidence_mode"]:
        col.checks["evidence_locked"] = False
        col.exclude("evidence_mode_mismatch", "evidence_mode")
    if spec["evidence_mode"] is not None:
        for side, fact in (("left", left), ("right", right)):
            if fact["evidence_mode"] != spec["evidence_mode"]:
                col.checks["evidence_locked"] = False
                col.exclude(
                    "spec_evidence_mode_mismatch", f"{side}.evidence_mode"
                )
    if (
        left["evidence_mode"] != right["evidence_mode"]
        or left["evidence_mode"] == "unknown"
    ):
        return

    mode = left["evidence_mode"]
    if mode == "fixed_evidence":
        if (
            left["evidence_snapshot"] is None
            or right["evidence_snapshot"] is None
        ):
            col.checks["evidence_locked"] = False
            col.exclude(
                "fixed_evidence_missing",
                "evidence_snapshot",
                state="unknown_fact",
            )
        elif left["evidence_snapshot"] != right["evidence_snapshot"]:
            col.checks["evidence_locked"] = False
            col.add_diff("evidence_snapshot", allowed=False)
            col.exclude("fixed_evidence_mismatch", "evidence_snapshot")

        l_ord = left["ordered_evidence_digests"]
        r_ord = right["ordered_evidence_digests"]
        if l_ord is not None or r_ord is not None:
            if (
                l_ord is None
                or r_ord is None
                or len(l_ord) == 0
                or len(r_ord) == 0
            ):
                col.checks["evidence_locked"] = False
                col.exclude(
                    "fixed_evidence_missing",
                    "ordered_evidence_digests",
                    state="unknown_fact",
                )
            elif l_ord != r_ord:
                col.checks["evidence_locked"] = False
                col.add_diff("ordered_evidence_digests", allowed=False)
                if sorted(l_ord) == sorted(r_ord):
                    col.exclude(
                        "fixed_evidence_order_mismatch",
                        "ordered_evidence_digests",
                    )
                else:
                    col.exclude(
                        "fixed_evidence_content_mismatch",
                        "ordered_evidence_digests",
                    )

        l_tr = left["truncation_boundary_digest"]
        r_tr = right["truncation_boundary_digest"]
        if l_tr is None or r_tr is None:
            col.checks["evidence_locked"] = False
            col.exclude(
                "truncation_boundary_unverified",
                "truncation_boundary_digest",
                state="unknown_fact",
            )
        elif l_tr != r_tr:
            col.checks["evidence_locked"] = False
            col.add_diff("truncation_boundary_digest", allowed=False)
            col.exclude(
                "truncation_boundary_mismatch", "truncation_boundary_digest"
            )

        for side, fact in (("left", left), ("right", right)):
            for ikey, st in sorted(fact["stages"].items()):
                slabel = _stage_label(ikey)
                for rkey, role in sorted(st["roles"].items()):
                    if (
                        role["retrieval_mode"]
                        in ("lexical", "semantic", "hybrid")
                        or role["call_category"] == "retrieval"
                    ):
                        col.checks["evidence_locked"] = False
                        col.exclude(
                            "live_retrieval_in_fixed_evidence",
                            f"{side}.stages.{slabel}.roles.{rkey}"
                            ".retrieval_mode",
                            state="unregistered_deviation",
                        )

    elif mode == "matched_retrieval_autonomous":
        has_any_access = False
        if (
            left["evidence_access_digest"] is not None
            or right["evidence_access_digest"] is not None
        ):
            if (
                left["evidence_access_digest"] is None
                or right["evidence_access_digest"] is None
            ):
                col.checks["evidence_locked"] = False
                col.exclude(
                    "evidence_access_unverified",
                    "evidence_access_digest",
                    state="unknown_fact",
                )
            elif (
                left["evidence_access_digest"]
                != right["evidence_access_digest"]
            ):
                col.checks["evidence_locked"] = False
                col.add_diff("evidence_access_digest", allowed=False)
                col.exclude(
                    "evidence_access_mismatch",
                    "evidence_access_digest",
                    state="unregistered_deviation",
                )
            else:
                has_any_access = True

        # Per-stage ordered check (never unordered set across stages!)
        l_st_map = left["stages"]
        r_st_map = right["stages"]
        for ikey in sorted(set(l_st_map) & set(r_st_map)):
            ls = l_st_map[ikey]
            rs = r_st_map[ikey]
            slabel = _stage_label(ikey)
            la = ls["evidence_access_digest"]
            ra = rs["evidence_access_digest"]
            if la is not None or ra is not None:
                if la is None or ra is None:
                    col.checks["evidence_locked"] = False
                    col.exclude(
                        "evidence_access_unverified",
                        f"stages.{slabel}.evidence_access_digest",
                        state="unknown_fact",
                    )
                elif la != ra:
                    col.checks["evidence_locked"] = False
                    col.add_diff(
                        f"stages.{slabel}.evidence_access_digest",
                        allowed=False,
                    )
                    col.exclude(
                        "evidence_access_mismatch",
                        f"stages.{slabel}.evidence_access_digest",
                        state="unregistered_deviation",
                    )
                else:
                    has_any_access = True

        if not has_any_access:
            col.checks["evidence_locked"] = False
            col.exclude(
                "evidence_access_unverified",
                "evidence_access_digest",
                state="unknown_fact",
            )
        if left["corpus_window_version"] != right["corpus_window_version"]:
            col.checks["evidence_locked"] = False
            col.add_diff("corpus_window_version", allowed=False)
            col.exclude(
                "corpus_window_mismatch",
                "corpus_window_version",
                state="unregistered_deviation",
            )
        for side, fact in (("left", left), ("right", right)):
            if fact["corpus_comparability_verified"] is not True:
                col.checks["evidence_locked"] = False
                col.exclude(
                    "corpus_comparability_unverified",
                    f"{side}.corpus_comparability_verified",
                    state="unknown_fact",
                )

    elif mode == "none":
        for side, fact in (("left", left), ("right", right)):
            if (
                fact["evidence_snapshot"] is not None
                or fact["ordered_evidence_digests"] is not None
                or fact["truncation_boundary_digest"] is not None
            ):
                col.checks["evidence_locked"] = False
                col.exclude(
                    "unexpected_evidence_in_none_mode",
                    f"{side}.evidence_snapshot",
                    state="unregistered_deviation",
                )
            for ikey, st in sorted(fact["stages"].items()):
                slabel = _stage_label(ikey)
                if st["evidence_digest"] is not None:
                    col.checks["evidence_locked"] = False
                    col.exclude(
                        "unexpected_evidence_in_none_mode",
                        f"{side}.stages.{slabel}.evidence_digest",
                        state="unregistered_deviation",
                    )
                for rkey, role in sorted(st["roles"].items()):
                    if (
                        role["retrieval_mode"] != "none"
                        or role["call_category"]
                        in ("retrieval", "external_rerank")
                    ):
                        col.checks["evidence_locked"] = False
                        col.exclude(
                            "unexpected_retrieval_in_none_mode",
                            f"{side}.stages.{slabel}.roles.{rkey}"
                            ".retrieval_mode",
                            state="unregistered_deviation",
                        )


def _check_isolation_pair(
    l_pol_c: str | None,
    r_pol_c: str | None,
    l_pol_d: str | None,
    r_pol_d: str | None,
    l_id_c: str | None,
    r_id_c: str | None,
    l_id_d: str | None,
    r_id_d: str | None,
    path_prefix: str,
    controlled: bool,
    col: _Collector,
    *,
    require_policy: bool = False,
) -> None:
    if l_pol_c != r_pol_c:
        col.checks["isolation_verified"] = False
        col.add_diff(_join(path_prefix, "cache_policy"), allowed=False)
        col.exclude(
            "cache_policy_mismatch",
            _join(path_prefix, "cache_policy"),
            state="unregistered_deviation",
        )
    if l_pol_d != r_pol_d:
        col.checks["isolation_verified"] = False
        col.add_diff(_join(path_prefix, "dedup_policy"), allowed=False)
        col.exclude(
            "dedup_policy_mismatch",
            _join(path_prefix, "dedup_policy"),
            state="unregistered_deviation",
        )
    if controlled:
        if require_policy:
            if l_pol_c is None or r_pol_c is None:
                col.checks["isolation_verified"] = False
                col.exclude(
                    "isolation_unverified",
                    _join(path_prefix, "cache_policy"),
                    state="unknown_fact",
                )
            if l_pol_d is None or r_pol_d is None:
                col.checks["isolation_verified"] = False
                col.exclude(
                    "isolation_unverified",
                    _join(path_prefix, "dedup_policy"),
                    state="unknown_fact",
                )
        for pol, cid_val, fname in (
            (l_pol_c, l_id_c, "cache_identity"),
            (r_pol_c, r_id_c, "cache_identity"),
            (l_pol_d, l_id_d, "dedup_identity"),
            (r_pol_d, r_id_d, "dedup_identity"),
        ):
            if (
                pol is not None
                and pol.lower() not in _DISABLED_POLICIES
                and cid_val is None
            ):
                col.checks["isolation_verified"] = False
                col.exclude(
                    "isolation_unverified",
                    _join(path_prefix, fname),
                    state="unknown_fact",
                )
        if l_id_c is not None and r_id_c is not None and l_id_c == r_id_c:
            col.checks["isolation_verified"] = False
            col.exclude(
                "shared_cache_instance",
                _join(path_prefix, "cache_identity"),
            )
        if l_id_d is not None and r_id_d is not None and l_id_d == r_id_d:
            col.checks["isolation_verified"] = False
            col.exclude(
                "shared_dedup_instance",
                _join(path_prefix, "dedup_identity"),
            )


def _check_isolation(
    left: dict[str, Any], right: dict[str, Any], col: _Collector
) -> None:
    controlled = (
        left["execution_mode"] == "controlled_experiment"
        or right["execution_mode"] == "controlled_experiment"
    )
    l_iso = left["isolation"]
    r_iso = right["isolation"]
    if l_iso is not None and r_iso is not None:
        _check_isolation_pair(
            l_iso["cache_policy"],
            r_iso["cache_policy"],
            l_iso["dedup_policy"],
            r_iso["dedup_policy"],
            l_iso["cache_identity"],
            r_iso["cache_identity"],
            l_iso["dedup_identity"],
            r_iso["dedup_identity"],
            "isolation",
            controlled,
            col,
            require_policy=controlled,
        )
    elif controlled or l_iso is not None or r_iso is not None:
        col.checks["isolation_verified"] = False
        col.exclude(
            "isolation_unverified", "isolation", state="unknown_fact"
        )

    for side, fact in (("left", left), ("right", right)):
        iso = fact["isolation"]
        if iso is None:
            continue
        cid = fact["cell_id"]
        if not iso["isolation_verified"]:
            col.checks["isolation_verified"] = False
            col.exclude(
                "isolation_unverified",
                f"{side}.isolation.isolation_verified",
                object_kind="cell",
                object_id=cid,
                state="unknown_fact",
            )
        for scope in iso["cache_source_scopes"]:
            if scope in ("cross_arm", "cross_replicate", "external_run"):
                col.checks["isolation_verified"] = False
                col.exclude(
                    "cross_group_cache_hit",
                    f"{side}.isolation.cache_source_scopes",
                    object_kind="cell",
                    object_id=cid,
                )
            elif scope == "unknown":
                col.checks["isolation_verified"] = False
                col.exclude(
                    "unknown_cache_source_scope",
                    f"{side}.isolation.cache_source_scopes",
                    object_kind="cell",
                    object_id=cid,
                    state="unknown_fact",
                )
        for scope in iso["dedup_source_scopes"]:
            if scope in ("cross_arm", "cross_replicate", "external_run"):
                col.checks["isolation_verified"] = False
                col.exclude(
                    "cross_group_dedup_hit",
                    f"{side}.isolation.dedup_source_scopes",
                    object_kind="cell",
                    object_id=cid,
                )
            elif scope == "unknown":
                col.checks["isolation_verified"] = False
                col.exclude(
                    "unknown_dedup_source_scope",
                    f"{side}.isolation.dedup_source_scopes",
                    object_kind="cell",
                    object_id=cid,
                    state="unknown_fact",
                )
        if iso["shared_inflight_coalescing"] is True:
            col.checks["isolation_verified"] = False
            col.exclude(
                "shared_inflight_coalescing",
                f"{side}.isolation.shared_inflight_coalescing",
                object_kind="cell",
                object_id=cid,
            )
        elif iso["shared_inflight_coalescing"] is None and controlled:
            col.checks["isolation_verified"] = False
            col.exclude(
                "isolation_unverified",
                f"{side}.isolation.shared_inflight_coalescing",
                object_kind="cell",
                object_id=cid,
                state="unknown_fact",
            )
        if iso["registry_bleed"] is True:
            col.checks["isolation_verified"] = False
            col.exclude(
                "registry_bleed_detected",
                f"{side}.isolation.registry_bleed",
                object_kind="cell",
                object_id=cid,
            )
        elif iso["registry_bleed"] is None and controlled:
            col.checks["isolation_verified"] = False
            col.exclude(
                "isolation_unverified",
                f"{side}.isolation.registry_bleed",
                object_kind="cell",
                object_id=cid,
                state="unknown_fact",
            )


def _check_turns_and_goal(
    spec: dict[str, Any],
    left: dict[str, Any],
    right: dict[str, Any],
    col: _Collector,
) -> None:
    is_mt = spec["comparison_unit"] == "multi_turn"
    req_turn = spec["require_turn_comparable"]

    goal_ok = True
    if left["material_refs"] != right["material_refs"]:
        goal_ok = False
        col.add_diff("material_refs", allowed=False)
        col.exclude("material_refs_mismatch", "material_refs")
    if left["materials_digest"] != right["materials_digest"]:
        goal_ok = False
        col.add_diff("materials_digest", allowed=False)
        col.exclude("materials_digest_mismatch", "materials_digest")

    for side, fact in (("left", left), ("right", right)):
        if fact["script_uncovered"]:
            goal_ok = False
            col.exclude("script_uncovered", f"{side}.script_uncovered")
        if fact["ad_hoc_reply"]:
            goal_ok = False
            col.exclude("ad_hoc_reply", f"{side}.ad_hoc_reply")

    if is_mt:
        if (
            left["initial_goal_id"] is None
            or right["initial_goal_id"] is None
            or left["initial_goal_id"] != right["initial_goal_id"]
            or left["initial_goal_digest"] is None
            or right["initial_goal_digest"] is None
            or left["initial_goal_digest"] != right["initial_goal_digest"]
        ):
            goal_ok = False
            col.exclude("initial_goal_mismatch", "initial_goal_digest")
        if left["script_digest"] is None or right["script_digest"] is None:
            goal_ok = False
            col.exclude(
                "missing_script_digest",
                "script_digest",
                state="unknown_fact",
            )
        elif left["script_digest"] != right["script_digest"]:
            goal_ok = False
            col.add_diff("script_digest", allowed=False)
            col.exclude("script_digest_mismatch", "script_digest")
        if (
            left["info_supply_rules_digest"] is None
            or right["info_supply_rules_digest"] is None
        ):
            goal_ok = False
            col.exclude(
                "missing_info_supply_rules_digest",
                "info_supply_rules_digest",
                state="unknown_fact",
            )
        elif (
            left["info_supply_rules_digest"]
            != right["info_supply_rules_digest"]
        ):
            goal_ok = False
            col.add_diff("info_supply_rules_digest", allowed=False)
            col.exclude(
                "info_supply_rules_mismatch", "info_supply_rules_digest"
            )
    else:
        if (
            left["initial_goal_digest"] is not None
            and right["initial_goal_digest"] is not None
            and left["initial_goal_digest"] != right["initial_goal_digest"]
        ):
            goal_ok = False
            col.exclude("initial_goal_mismatch", "initial_goal_digest")
        if left["script_digest"] != right["script_digest"]:
            goal_ok = False
            col.exclude("script_digest_mismatch", "script_digest")
        if (
            left["info_supply_rules_digest"]
            != right["info_supply_rules_digest"]
        ):
            goal_ok = False
            col.exclude(
                "info_supply_rules_mismatch", "info_supply_rules_digest"
            )

    l_turns = left["turns"]
    r_turns = right["turns"]
    turn_ok = True
    if not l_turns or not r_turns:
        turn_ok = False
        if is_mt:
            goal_ok = False
        if req_turn or is_mt:
            col.exclude("missing_turns", "turns", state="unknown_fact")
    elif len(l_turns) != len(r_turns):
        turn_ok = False
        if req_turn:
            col.exclude("turn_count_mismatch", "turns")
    else:
        for idx, (lt, rt) in enumerate(zip(l_turns, r_turns)):
            tp = f"turns[{idx}]"
            if is_mt and lt["goal_id"] != rt["goal_id"]:
                turn_ok = False
                if req_turn:
                    col.exclude("turn_goal_mismatch", f"{tp}.goal_id")
            if lt["history_digest"] != rt["history_digest"]:
                turn_ok = False
                if req_turn:
                    col.exclude(
                        "turn_history_mismatch", f"{tp}.history_digest"
                    )
            if lt["input_digest"] != rt["input_digest"]:
                turn_ok = False
                if req_turn:
                    col.exclude("turn_input_mismatch", f"{tp}.input_digest")
            if lt["script_node_id"] != rt["script_node_id"]:
                turn_ok = False
                if req_turn:
                    col.exclude("script_node_mismatch", f"{tp}.script_node_id")
            if (
                lt["supplement_count"] != rt["supplement_count"]
                or lt["approval_supplements"] != rt["approval_supplements"]
                or lt["latest_input_digest"] != rt["latest_input_digest"]
            ):
                turn_ok = False
                if req_turn:
                    col.exclude(
                        "approval_supplement_mismatch",
                        f"{tp}.approval_supplements",
                    )

    if not goal_ok:
        turn_ok = False

    shared_ok = (
        col.checks["source_locked"]
        and col.checks["protocol_locked"]
        and col.checks["evidence_locked"]
        and col.checks["isolation_verified"]
    )
    col.checks["goal_comparable"] = goal_ok and shared_ok
    col.checks["turn_comparable"] = turn_ok and shared_ok


def _check_work_units(
    side: str,
    slabel: str,
    stage: dict[str, Any],
    is_target_stage: bool,
    spec: dict[str, Any],
    col: _Collector,
) -> None:
    agg = stage["aggregation_status"]
    sp = f"{side}.stages.{slabel}"
    if agg == "substituted":
        col.checks["whole_stage_verified"] = False
        col.exclude("stage_draft_substituted", f"{sp}.aggregation_status")
    elif agg == "partial":
        col.checks["whole_stage_verified"] = False
        col.exclude("incomplete_stage_units", f"{sp}.aggregation_status")
    elif agg == "failed":
        col.checks["whole_stage_verified"] = False
        col.exclude("stage_aggregation_failed", f"{sp}.aggregation_status")
    elif agg == "unknown":
        col.checks["whole_stage_verified"] = False
        col.exclude(
            "unknown_aggregation_status",
            f"{sp}.aggregation_status",
            state="unknown_fact",
        )

    units = stage["work_units"]
    exp_ids = stage["expected_unit_ids"]
    reached = stage["stage_status"] not in ("not_reached", "skipped")
    if reached:
        unit_ids = {u["work_unit_id"] for u in units}
        if exp_ids and unit_ids != set(exp_ids):
            col.checks["whole_stage_verified"] = False
            col.exclude("incomplete_stage_units", f"{sp}.work_units")

    model_roles = {
        rk: role
        for rk, role in stage["roles"].items()
        if role["call_category"] == "model" or role["bound_model"] is not None
    }
    distinct_models: set[tuple[str | None, str | None]] = set()
    distinct_role_models: dict[str, set[tuple[str, str | None]]] = {}
    for idx, unit in enumerate(units):
        up = f"{sp}.work_units[{idx}]"
        if unit["missing_evidence_reasons"]:
            col.exclude(
                "missing_evidence",
                f"{up}.missing_evidence_reasons",
                state="unknown_fact",
            )
        if unit["checkpoint_ref"] is not None and not (
            unit["recovered_from_same_run"]
        ):
            col.checks["whole_stage_verified"] = False
            col.exclude(
                "cross_run_recovery_splicing",
                f"{up}.recovered_from_same_run",
                state="unregistered_deviation",
            )
        elif unit["recovered_from_same_run"] and (
            unit["checkpoint_ref"] is None
        ):
            col.checks["whole_stage_verified"] = False
            col.exclude(
                "unverified_recovery_checkpoint",
                f"{up}.checkpoint_ref",
                state="unknown_fact",
            )
        if unit["selected_output_status"] == "draft_substituted":
            col.checks["whole_stage_verified"] = False
            col.exclude(
                "stage_draft_substituted", f"{up}.selected_output_status"
            )
        elif unit["selected_output_status"] in ("none", "conflict"):
            col.checks["whole_stage_verified"] = False
            col.exclude(
                "stage_unit_output_invalid", f"{up}.selected_output_status"
            )
        elif unit["selected_output_status"] == "unknown":
            col.checks["whole_stage_verified"] = False
            col.exclude(
                "unknown_unit_status",
                f"{up}.selected_output_status",
                state="unknown_fact",
            )

        if reached:
            if unit["unit_status"] == "unknown":
                col.checks["whole_stage_verified"] = False
                col.exclude(
                    "unknown_unit_status",
                    f"{up}.unit_status",
                    state="unknown_fact",
                )
            elif unit["unit_status"] != "succeeded":
                col.checks["whole_stage_verified"] = False
                col.exclude("stage_unit_failed", f"{up}.unit_status")

            if model_roles:
                has_bm = unit["bound_model"] is not None
                has_rm = bool(
                    set(model_roles) & set(unit["role_models"].keys())
                )
                if not has_bm and not has_rm:
                    col.checks["whole_stage_verified"] = False
                    col.exclude(
                        "unknown_unit_model",
                        f"{up}.bound_model",
                        state="unknown_fact",
                    )

        if unit["bound_model"] is not None:
            distinct_models.add(
                (unit["bound_model"], unit["deployment_verified_version"])
            )
        for rk, rm in unit["role_models"].items():
            distinct_role_models.setdefault(rk, set()).add(
                (rm, unit["role_deployments"].get(rk))
            )

    if len(distinct_models) > 1 or any(
        len(vals) > 1 for vals in distinct_role_models.values()
    ):
        col.checks["whole_stage_verified"] = False
        col.exclude(
            "partial_stage_intervention",
            f"{sp}.work_units",
            state="unregistered_deviation",
        )

    # Verify unit model/deployment consistency against ALL model roles
    if reached and model_roles:
        for rk, role in sorted(model_roles.items()):
            r_bm = role["bound_model"]
            r_dep = role["deployment_verified_version"]
            if rk in distinct_role_models and len(
                distinct_role_models[rk]
            ) == 1:
                u_bm, u_dep = next(iter(distinct_role_models[rk]))
                if u_bm != r_bm or (u_dep is not None and u_dep != r_dep):
                    col.checks["whole_stage_verified"] = False
                    col.exclude(
                        "partial_stage_intervention",
                        f"{sp}.roles.{rk}",
                        state="unregistered_deviation",
                    )
            elif (
                len(model_roles) == 1
                and len(distinct_models) == 1
                and is_target_stage
                and _field_allowed(spec, frozenset({"model", "bound_model"}))
            ):
                u_bm, u_dep = next(iter(distinct_models))
                if u_bm != r_bm or u_dep != r_dep:
                    col.checks["whole_stage_verified"] = False
                    col.exclude(
                        "partial_stage_intervention",
                        f"{sp}.roles.{rk}",
                        state="unregistered_deviation",
                    )


def _check_single_role_deployment(
    reg: dict[str, dict[str, Any]] | None,
    side: str,
    rp: str,
    role: dict[str, Any],
    col: _Collector,
) -> None:
    bm = role["bound_model"]
    dep = role["deployment_verified_version"]
    if (
        bm is None
        or dep is None
        or dep == "unknown"
        or role["deployment_verified"] is not True
        or role["deployment_evidence_digest"] is None
    ):
        col.checks["model_lineage_verified"] = False
        col.exclude(
            "unverified_deployment",
            f"{side}.{rp}.deployment_verified_version",
            state="unknown_fact",
        )
    if reg is not None and bm is not None:
        if bm not in reg:
            col.checks["model_lineage_verified"] = False
            col.exclude(
                "unknown_model_lineage",
                f"{side}.{rp}.bound_model",
                state="unknown_fact",
            )
        elif dep is not None and dep not in reg[bm]["allowed_deployments"]:
            col.checks["model_lineage_verified"] = False
            col.exclude(
                "unregistered_deployment_mapping",
                f"{side}.{rp}.deployment_verified_version",
                state="unregistered_deviation",
            )


def _check_role_model(
    spec: dict[str, Any],
    skey: str,
    slabel: str,
    rkey: str,
    lr: dict[str, Any],
    rr: dict[str, Any],
    in_target_stage: bool,
    in_target_role: bool,
    col: _Collector,
) -> None:
    if (
        lr["call_category"] != "model"
        and rr["call_category"] != "model"
        and lr["bound_model"] is None
        and rr["bound_model"] is None
    ):
        return

    reg = spec["model_registry"]
    rp = f"stages.{slabel}.roles.{rkey}"
    _check_single_role_deployment(reg, "left", rp, lr, col)
    _check_single_role_deployment(reg, "right", rp, rr, col)

    model_change_allowed = _field_allowed(
        spec,
        frozenset({"model", "bound_model"}),
        in_target_stage=in_target_stage,
        in_target_role=in_target_role,
    )
    if lr["bound_model"] != rr["bound_model"]:
        col.factors.add("model")
        col.add_diff(f"{rp}.bound_model", allowed=model_change_allowed)
        if (
            lr["deployment_verified_version"]
            != rr["deployment_verified_version"]
        ):
            col.add_diff(
                f"{rp}.deployment_verified_version",
                allowed=model_change_allowed,
            )
        if (
            lr["deployment_evidence_digest"]
            != rr["deployment_evidence_digest"]
        ):
            col.add_diff(
                f"{rp}.deployment_evidence_digest",
                allowed=model_change_allowed,
            )
        if not model_change_allowed:
            if not in_target_stage:
                col.exclude(
                    "non_target_stage_model_changed",
                    f"{rp}.bound_model",
                    state="unregistered_deviation",
                )
            elif not in_target_role:
                col.exclude(
                    "non_target_role_changed",
                    f"{rp}.bound_model",
                    state="unregistered_deviation",
                )
            else:
                col.exclude(
                    "model_confounded",
                    f"{rp}.bound_model",
                    state="unregistered_deviation",
                )
        elif in_target_stage and in_target_role:
            col.target_model_loci_changed.add((skey, slabel, rkey))
        if lr["bound_model"] is not None and rr["bound_model"] is not None:
            col.model_pairs.append((lr["bound_model"], rr["bound_model"]))
    else:
        if in_target_stage and in_target_role and model_change_allowed:
            col.target_model_loci_unchanged.add((skey, slabel, rkey))
        l_dep = lr["deployment_verified_version"]
        r_dep = rr["deployment_verified_version"]
        if l_dep != r_dep:
            col.factors.add("deployment_generation")
            col.add_diff(f"{rp}.deployment_verified_version", allowed=False)
            col.exclude(
                "same_model_deployment_drift",
                f"{rp}.deployment_verified_version",
                state="unregistered_deviation",
            )
            bm = lr["bound_model"]
            if (
                reg is not None
                and bm in reg
                and l_dep is not None
                and r_dep is not None
            ):
                gens = reg[bm]["deployment_generations"]
                if l_dep in gens and r_dep in gens and (
                    gens[l_dep] != gens[r_dep]
                ):
                    col.checks["model_lineage_verified"] = False


def _check_single_rerank_consistency(
    side: str,
    rp: str,
    layer: str,
    rr: dict[str, Any],
    col: _Collector,
) -> bool:
    """Validate single-side rerank state; return True if unknown."""
    is_unknown = False
    if (
        rr["effective"] == "unknown"
        or rr["raw_status"] == "unknown"
        or rr["policy"] == "unknown"
        or rr["effective"] not in RERANK_ORDER
    ):
        is_unknown = True
        col.rerank_unknown_seen[layer] = True
        col.checks["rerank_verified"] = False
        col.exclude(
            f"unknown_{layer}_effective",
            f"{side}.{rp}.effective",
            state="unknown_fact",
        )
    if (
        rr["raw_status"] in ("degraded_off", "unmet_unavailable")
        or rr["degraded_reason"] is not None
    ):
        col.checks["rerank_verified"] = False
        col.exclude(
            "rerank_policy_degraded",
            f"{side}.{rp}.raw_status",
            state="policy_degraded",
        )
    if rr["policy"] == "off" and (
        rr["effective"] == "enabled" or rr["raw_status"] == "applied"
    ):
        col.checks["rerank_verified"] = False
        col.exclude(
            "rerank_off_executed",
            f"{side}.{rp}.effective",
            state="unregistered_deviation",
        )
        col.exclude(
            "rerank_policy_effective_mismatch",
            f"{side}.{rp}.policy",
            state="unregistered_deviation",
        )
    elif rr["policy"] == "on" and rr["raw_status"] == "explicit_off":
        col.checks["rerank_verified"] = False
        col.exclude(
            "rerank_policy_effective_mismatch",
            f"{side}.{rp}.policy",
            state="unregistered_deviation",
        )
    elif rr["policy"] == "off" and rr["raw_status"] in (
        "degraded_off",
        "unmet_unavailable",
    ):
        col.checks["rerank_verified"] = False
        col.exclude(
            "rerank_policy_effective_mismatch",
            f"{side}.{rp}.policy",
            state="unregistered_deviation",
        )
    return is_unknown


def _check_role_rerank_layer(
    spec: dict[str, Any],
    slabel: str,
    rkey: str,
    layer: str,
    l_rr: dict[str, Any],
    r_rr: dict[str, Any],
    in_target_stage: bool,
    in_target_role: bool,
    col: _Collector,
) -> None:
    rp = f"stages.{slabel}.roles.{rkey}.{layer}"
    if not l_rr["applicable"] and not r_rr["applicable"]:
        return
    tokens = frozenset({layer, f"{layer}_policy", f"{layer}_effective"})
    if l_rr["applicable"] != r_rr["applicable"]:
        col.checks["rerank_verified"] = False
        allowed = _field_allowed(
            spec,
            tokens | frozenset({"workflow_bundle"}),
            in_target_stage=in_target_stage,
            in_target_role=in_target_role,
        )
        col.add_diff(f"{rp}.applicable", allowed=allowed)
        if not allowed:
            col.exclude(
                "rerank_applicability_mismatch",
                f"{rp}.applicable",
                state="unregistered_deviation",
            )
        return

    col.rerank_applicable_seen[layer] = True
    l_unk = _check_single_rerank_consistency("left", rp, layer, l_rr, col)
    r_unk = _check_single_rerank_consistency("right", rp, layer, r_rr, col)
    is_unknown = l_unk or r_unk

    for side, rr in (("left", l_rr), ("right", r_rr)):
        if rr["raw_status"] == "skipped_empty":
            if spec["target_factor"] == layer or (
                spec["target_factor"] == "stage_intervention"
                and _field_allowed(
                    spec, tokens,
                    in_target_stage=in_target_stage,
                    in_target_role=in_target_role,
                )
            ):
                col.checks["rerank_verified"] = False
                col.exclude(
                    "rerank_skipped_empty",
                    f"{side}.{rp}.raw_status",
                    state="intervention_not_reached",
                )
            elif l_rr["raw_status"] != r_rr["raw_status"]:
                col.checks["rerank_verified"] = False
                col.exclude(
                    "rerank_skipped_empty",
                    f"{side}.{rp}.raw_status",
                )

    if is_unknown:
        return

    allowed = _field_allowed(
        spec,
        tokens,
        in_target_stage=in_target_stage,
        in_target_role=in_target_role,
    )
    if l_rr["effective"] != r_rr["effective"]:
        col.factors.add(layer)
        col.add_diff(f"{rp}.effective", allowed=allowed)
        if not allowed:
            col.exclude(
                f"{layer}_confounded",
                f"{rp}.effective",
                state="unregistered_deviation",
            )
        col.rerank_pairs[layer].append((l_rr["effective"], r_rr["effective"]))
    elif l_rr["policy"] != r_rr["policy"]:
        col.add_diff(f"{rp}.policy", allowed=allowed)
        if not allowed:
            col.exclude(
                f"{layer}_policy_mismatch",
                f"{rp}.policy",
                state="unregistered_deviation",
            )


def _check_single_side_role_health(
    spec: dict[str, Any],
    side: str,
    fact: dict[str, Any],
    rp: str,
    role: dict[str, Any],
    col: _Collector,
    *,
    check_model_and_rerank: bool = False,
) -> None:
    if role["missing_evidence_reasons"]:
        col.exclude(
            "missing_evidence",
            f"{side}.{rp}.missing_evidence_reasons",
            state="unknown_fact",
        )
    if role["policy_deviation_codes"]:
        col.exclude(
            "policy_deviation_recorded",
            f"{side}.{rp}.policy_deviation_codes",
            state="unregistered_deviation",
        )
    if (
        role["attempt_model_conflict"]
        or role["attempt_param_conflict"]
        or role["attempt_retrieval_conflict"]
        or role["attempt_service_conflict"]
    ):
        col.exclude(
            "inconsistent_role_attempts",
            f"{side}.{rp}",
            state="unregistered_deviation",
        )
    if role["model_fallback_reason"] is not None:
        col.exclude(
            "model_fallback_occurred",
            f"{side}.{rp}.model_fallback_reason",
            state="policy_degraded",
        )
        col.states.add("unregistered_deviation")
    if (
        fact["randomness_protocol"] == "seed_controlled"
        and role["call_category"] == "model"
    ):
        if role["seed_verification"] != "verified" or (
            role["seed_sent"] is None
        ):
            col.exclude(
                "seed_unverified",
                f"{side}.{rp}.seed_verification",
                state="unknown_fact",
            )
        elif (
            fact["seed_requested"] is not None
            and role["seed_sent"] != fact["seed_requested"]
        ):
            col.exclude(
                "seed_sent_mismatch",
                f"{side}.{rp}.seed_sent",
                state="unregistered_deviation",
            )
    gp = role["generation_params"]
    if gp is not None and gp["missing_evidence_reasons"]:
        col.exclude(
            "missing_evidence",
            f"{side}.{rp}.generation_params.missing_evidence_reasons",
            state="unknown_fact",
        )

    if not check_model_and_rerank:
        return
    if role["call_category"] == "model" or role["bound_model"] is not None:
        _check_single_role_deployment(
            spec["model_registry"], side, rp, role, col
        )
    if role["retrieval_mode"] == "unknown":
        col.retrieval_unknown_seen = True
        col.exclude(
            "unknown_retrieval_mode",
            f"{side}.{rp}.retrieval_mode",
            state="unknown_fact",
        )
    for layer in ("internal_rerank", "external_rerank"):
        rr = role[layer]
        if rr["applicable"]:
            _check_single_rerank_consistency(
                side, f"{rp}.{layer}", layer, rr, col
            )


def _check_reached_single_side_stage(
    spec: dict[str, Any],
    side: str,
    fact: dict[str, Any],
    slabel: str,
    stage: dict[str, Any],
    col: _Collector,
) -> None:
    """Audit single-side integrity of a stage reached on only one arm."""
    _check_work_units(side, slabel, stage, False, spec, col)
    if stage["network_access"] == "unknown":
        col.exclude(
            "unknown_network_access",
            f"{side}.stages.{slabel}.network_access",
            state="unknown_fact",
        )
    for rkey, role in sorted(stage["roles"].items()):
        _check_single_side_role_health(
            spec,
            side,
            fact,
            f"stages.{slabel}.roles.{rkey}",
            role,
            col,
            check_model_and_rerank=True,
        )


def _check_stage_rerank_policies(
    spec: dict[str, Any],
    slabel: str,
    ls: dict[str, Any],
    rs: dict[str, Any],
    in_target: bool,
    col: _Collector,
) -> None:
    sp = f"stages.{slabel}"
    for layer, pol_key in (
        ("internal_rerank", "internal_rerank_policy"),
        ("external_rerank", "external_rerank_policy"),
    ):
        l_pol = ls[pol_key]
        r_pol = rs[pol_key]
        if l_pol == "unknown" or r_pol == "unknown":
            col.checks["rerank_verified"] = False
            col.exclude(
                f"unknown_{layer}_policy",
                f"{sp}.{pol_key}",
                state="unknown_fact",
            )
        elif l_pol != r_pol:
            allowed = _field_allowed(
                spec,
                frozenset({layer, f"{layer}_policy"}),
                in_target_stage=in_target,
            )
            col.add_diff(f"{sp}.{pol_key}", allowed=allowed)
            if not allowed:
                col.exclude(
                    f"{layer}_policy_mismatch",
                    f"{sp}.{pol_key}",
                    state="unregistered_deviation",
                )
        for side, st in (("left", ls), ("right", rs)):
            st_pol = st[pol_key]
            if st_pol is None:
                continue
            for rkey, role in sorted(st["roles"].items()):
                rr = role[layer]
                if not rr["applicable"]:
                    continue
                if rr["policy"] is not None and rr["policy"] != st_pol:
                    col.checks["rerank_verified"] = False
                    col.exclude(
                        "rerank_policy_effective_mismatch",
                        f"{side}.{sp}.roles.{rkey}.{layer}.policy",
                        state="unregistered_deviation",
                    )
                if st_pol == "off" and rr["effective"] == "enabled":
                    col.checks["rerank_verified"] = False
                    col.exclude(
                        "rerank_off_executed",
                        f"{side}.{sp}.roles.{rkey}.{layer}.effective",
                        state="unregistered_deviation",
                    )


def _check_role_pair(
    spec: dict[str, Any],
    left: dict[str, Any],
    right: dict[str, Any],
    skey: str,
    slabel: str,
    rkey: str,
    lr: dict[str, Any],
    rr: dict[str, Any],
    in_target_stage: bool,
    in_target_role: bool,
    col: _Collector,
) -> None:
    rp = f"stages.{slabel}.roles.{rkey}"
    for side, fact, role in (("left", left, lr), ("right", right, rr)):
        if role["execution_source"] == "not_executed" and (
            in_target_stage and in_target_role
        ):
            col.checks["intervention_applied"] = False
            col.exclude(
                "intervention_not_reached",
                f"{side}.{rp}.execution_source",
                state="intervention_not_reached",
            )
        _check_single_side_role_health(
            spec, side, fact, rp, role, col, check_model_and_rerank=False
        )

    if lr["call_category"] != rr["call_category"]:
        col.add_diff(f"{rp}.call_category", allowed=False)
        col.exclude(
            "call_category_mismatch",
            f"{rp}.call_category",
            state="unregistered_deviation",
        )

    _check_role_model(
        spec, skey, slabel, rkey, lr, rr, in_target_stage, in_target_role, col
    )

    if lr["generation_params"] != rr["generation_params"]:
        gp_allowed = _field_allowed(
            spec,
            frozenset({"generation_params"}),
            in_target_stage=in_target_stage,
            in_target_role=in_target_role,
        )
        col.factors.add("generation_params")
        col.add_diff(f"{rp}.generation_params", allowed=gp_allowed)
        if not gp_allowed:
            col.exclude(
                "generation_params_mismatch",
                f"{rp}.generation_params",
                state="unregistered_deviation",
            )

    if lr["retrieval_mode"] == "unknown" or rr["retrieval_mode"] == "unknown":
        col.retrieval_unknown_seen = True
        col.exclude(
            "unknown_retrieval_mode",
            f"{rp}.retrieval_mode",
            state="unknown_fact",
        )
    elif lr["retrieval_mode"] != rr["retrieval_mode"]:
        ret_allowed = _field_allowed(
            spec,
            frozenset({"retrieval_mode"}),
            in_target_stage=in_target_stage,
            in_target_role=in_target_role,
        )
        col.factors.add("retrieval_mode")
        col.add_diff(f"{rp}.retrieval_mode", allowed=ret_allowed)
        if not ret_allowed:
            col.exclude(
                "retrieval_mode_confounded",
                f"{rp}.retrieval_mode",
                state="unregistered_deviation",
            )
        col.retrieval_pairs.append(
            (lr["retrieval_mode"], rr["retrieval_mode"])
        )
    if lr["retrieval_scope_digest"] != rr["retrieval_scope_digest"]:
        col.add_diff(f"{rp}.retrieval_scope_digest", allowed=False)
        col.exclude(
            "retrieval_scope_mismatch",
            f"{rp}.retrieval_scope_digest",
            state="unregistered_deviation",
        )

    _check_role_rerank_layer(
        spec, slabel, rkey, "internal_rerank",
        lr["internal_rerank"], rr["internal_rerank"],
        in_target_stage, in_target_role, col,
    )
    _check_role_rerank_layer(
        spec, slabel, rkey, "external_rerank",
        lr["external_rerank"], rr["external_rerank"],
        in_target_stage, in_target_role, col,
    )

    is_nl2sql = (
        lr["call_category"] == "nl2sql" or rr["call_category"] == "nl2sql"
    )
    if is_nl2sql:
        for side, role in (("left", lr), ("right", rr)):
            if (
                role["service_version"] is None
                or role["data_snapshot_version"] is None
            ):
                col.exclude(
                    "unknown_service_or_data_version",
                    f"{side}.{rp}.service_version",
                    state="unknown_fact",
                )
    if lr["service_version"] != rr["service_version"]:
        sv_allowed = _field_allowed(
            spec,
            frozenset({"nl2sql_service", "service_version"}),
            in_target_stage=in_target_stage,
            in_target_role=in_target_role,
        )
        col.factors.add("nl2sql_service")
        col.add_diff(f"{rp}.service_version", allowed=sv_allowed)
        if not sv_allowed:
            code = (
                "external_nl2sql_confounded"
                if spec["target_factor"] == "model" and is_nl2sql
                else "service_version_mismatch"
            )
            col.exclude(
                code,
                f"{rp}.service_version",
                state="unregistered_deviation",
            )
    if lr["data_snapshot_version"] != rr["data_snapshot_version"]:
        col.factors.add("data_snapshot")
        col.add_diff(f"{rp}.data_snapshot_version", allowed=False)
        col.exclude(
            "data_snapshot_mismatch",
            f"{rp}.data_snapshot_version",
            state="unregistered_deviation",
        )


def _check_downstream_chain(
    spec: dict[str, Any],
    l_stages: dict[tuple[int, str, int], dict[str, Any]],
    r_stages: dict[tuple[int, str, int], dict[str, Any]],
    intervened_key: str | None,
    col: _Collector,
) -> None:
    if spec["comparison_unit"] != "downstream":
        return
    if intervened_key is None:
        col.checks["downstream_consumed"] = False
        col.checks["whole_stage_verified"] = False
        col.exclude("missing_target_stage_key", "spec.target_stage_key")
        return

    l_by_key: dict[str, dict[str, Any]] = {}
    for _, st in sorted(l_stages.items()):
        l_by_key[st["stage_key"]] = st
    r_by_key: dict[str, dict[str, Any]] = {}
    for _, st in sorted(r_stages.items()):
        r_by_key[st["stage_key"]] = st
    if intervened_key not in l_by_key or intervened_key not in r_by_key:
        col.checks["downstream_consumed"] = False
        col.checks["whole_stage_verified"] = False
        return

    intervened_order = l_by_key[intervened_key]["stage_order"]
    ordered_keys = sorted(
        (
            (l_by_key[k]["stage_order"], k)
            for k in (set(l_by_key) & set(r_by_key))
            if l_by_key[k]["stage_order"] > intervened_order
        )
    )
    reached_downstream = 0
    connected: dict[str, set[str]] = {
        "left": {intervened_key},
        "right": {intervened_key},
    }
    prev_key = intervened_key
    for _, skey in ordered_keys:
        ls = l_by_key[skey]
        rs = r_by_key[skey]
        if (
            ls["stage_status"] in ("not_reached", "skipped")
            or rs["stage_status"] in ("not_reached", "skipped")
        ):
            continue
        reached_downstream += 1
        for side, st, by_k in (
            ("left", ls, l_by_key),
            ("right", rs, r_by_key),
        ):
            side_ok = True
            if st["stage_status"] != "succeeded":
                side_ok = False
                col.checks["downstream_consumed"] = False
                col.checks["downstream_verified"] = False
                col.checks["whole_stage_verified"] = False
                col.exclude(
                    "downstream_stage_not_succeeded",
                    f"{side}.stages.{skey}.stage_status",
                )
            if st["upstream_input_source"] != "live_parent":
                side_ok = False
                col.checks["downstream_consumed"] = False
                col.checks["whole_stage_verified"] = False
                col.exclude(
                    "downstream_not_consuming_upstream",
                    f"{side}.stages.{skey}.upstream_input_source",
                )
                continue
            up_key = st["consumed_upstream_stage_key"] or prev_key
            up_st = by_k.get(up_key)
            if (
                up_st is None
                or up_st["stage_order"] >= st["stage_order"]
                or up_key not in connected[side]
            ):
                side_ok = False
                col.checks["downstream_consumed"] = False
                col.checks["whole_stage_verified"] = False
                col.exclude(
                    "downstream_not_consuming_upstream",
                    f"{side}.stages.{skey}.consumed_upstream_stage_key",
                )
                continue
            up_out = up_st["stage_output_digest"]
            cons = st["consumed_upstream_output_digest"]
            if (
                up_out is None
                or cons is None
                or st["stage_input_digest"] is None
            ):
                side_ok = False
                col.checks["downstream_consumed"] = False
                col.checks["whole_stage_verified"] = False
                col.exclude(
                    "downstream_not_consuming_upstream",
                    f"{side}.stages.{skey}.consumed_upstream_output_digest",
                    state="unknown_fact",
                )
            elif cons != up_out:
                side_ok = False
                col.checks["downstream_consumed"] = False
                col.checks["whole_stage_verified"] = False
                col.exclude(
                    "downstream_not_consuming_upstream",
                    f"{side}.stages.{skey}.consumed_upstream_output_digest",
                )
            if side_ok:
                connected[side].add(skey)
        prev_key = skey

    if reached_downstream == 0:
        col.checks["downstream_consumed"] = False
        col.checks["whole_stage_verified"] = False
        col.exclude(
            "downstream_stage_not_reached",
            "stages",
            state="intervention_not_reached",
        )


def _check_stages_and_workflow(
    spec: dict[str, Any],
    left: dict[str, Any],
    right: dict[str, Any],
    col: _Collector,
) -> None:
    wf_prof_allowed = _field_allowed(
        spec, frozenset({"workflow", "workflow_bundle", "workflow_profile"})
    )
    wf_ver_allowed = _field_allowed(
        spec, frozenset({"workflow", "workflow_bundle", "workflow_version"})
    )
    wf_struct_allowed = _field_allowed(
        spec, frozenset({"workflow_bundle", "stage_structure"})
    )

    if left["workflow_profile"] != right["workflow_profile"]:
        col.factors.add("workflow")
        col.add_diff("workflow_profile", allowed=wf_prof_allowed)
        if not wf_prof_allowed:
            col.exclude(
                "workflow_confounded",
                "workflow_profile",
                state="unregistered_deviation",
            )
    if left["workflow_version"] != right["workflow_version"]:
        col.factors.add("workflow")
        col.add_diff("workflow_version", allowed=wf_ver_allowed)
        if not wf_ver_allowed:
            col.exclude(
                "workflow_confounded",
                "workflow_version",
                state="unregistered_deviation",
            )

    l_stages = left["stages"]
    r_stages = right["stages"]
    all_ikeys = sorted(set(l_stages) | set(r_stages))
    all_skeys = {ik[1] for ik in all_ikeys}
    optional_stages = set(spec["optional_stages"])
    if spec["target_stage_key"] is not None:
        target_stages: set[str] = {spec["target_stage_key"]}
    elif spec["applicable_stages"]:
        target_stages = set(spec["applicable_stages"])
    else:
        target_stages = all_skeys - optional_stages
    target_roles = set(spec["target_role_keys"])
    is_mt = spec["comparison_unit"] == "multi_turn"
    controlled = (
        left["execution_mode"] == "controlled_experiment"
        or right["execution_mode"] == "controlled_experiment"
    )
    min_turns = min(len(left["turns"]), len(right["turns"]))

    intervened_key = spec["target_stage_key"]
    if intervened_key is None and len(spec["applicable_stages"]) == 1:
        intervened_key = spec["applicable_stages"][0]

    for ikey in all_ikeys:
        tseq, skey, _ = ikey
        slabel = _stage_label(ikey)
        ls = l_stages.get(ikey)
        rs = r_stages.get(ikey)
        in_target = skey in target_stages
        is_extra_mt_turn = is_mt and tseq > min_turns

        if ls is None or rs is None:
            present_side, present_fact, present_st = (
                ("left", left, ls) if ls is not None else ("right", right, rs)
            )
            if (
                present_st is not None
                and present_st["stage_status"]
                not in ("not_reached", "skipped")
            ):
                _check_reached_single_side_stage(
                    spec, present_side, present_fact, slabel, present_st, col
                )
            if (skey in optional_stages and not in_target) or is_extra_mt_turn:
                continue
            if not wf_struct_allowed:
                col.factors.add("workflow")
                col.add_diff(f"stages.{slabel}", allowed=False)
                col.exclude(
                    "stage_structure_mismatch",
                    f"stages.{slabel}",
                    state="unregistered_deviation",
                )
            if in_target:
                col.checks["whole_stage_verified"] = False
                col.exclude(
                    "intervention_not_reached",
                    f"stages.{slabel}",
                    state="intervention_not_reached",
                )
            continue

        for side, st in (("left", ls), ("right", rs)):
            if st["missing_evidence_reasons"]:
                col.exclude(
                    "missing_evidence",
                    f"{side}.stages.{slabel}.missing_evidence_reasons",
                    state="unknown_fact",
                )
            if st["stage_status"] == "unknown":
                col.checks["whole_stage_verified"] = False
                col.exclude(
                    "unknown_stage_status",
                    f"{side}.stages.{slabel}.stage_status",
                    state="unknown_fact",
                )

        l_unreached = ls["stage_status"] in ("not_reached", "skipped")
        r_unreached = rs["stage_status"] in ("not_reached", "skipped")
        if in_target and (l_unreached or r_unreached):
            col.checks["intervention_applied"] = False
            col.checks["whole_stage_verified"] = False
            col.exclude(
                "intervention_not_reached",
                f"stages.{slabel}.stage_status",
                state="intervention_not_reached",
            )
            # Do NOT short-circuit: still audit whichever arm reached it!
            if not l_unreached:
                _check_reached_single_side_stage(
                    spec, "left", left, slabel, ls, col
                )
            if not r_unreached:
                _check_reached_single_side_stage(
                    spec, "right", right, slabel, rs, col
                )
            continue
        if not in_target and (l_unreached or r_unreached):
            if not l_unreached:
                _check_reached_single_side_stage(
                    spec, "left", left, slabel, ls, col
                )
            if not r_unreached:
                _check_reached_single_side_stage(
                    spec, "right", right, slabel, rs, col
                )
            if skey in optional_stages or is_mt:
                continue
            if l_unreached != r_unreached and not wf_struct_allowed:
                col.exclude(
                    "stage_reachability_mismatch",
                    f"stages.{slabel}.stage_status",
                    state="unregistered_deviation",
                )
            continue

        if in_target:
            for side, st in (("left", ls), ("right", rs)):
                if st["stage_status"] not in ("succeeded", "unknown"):
                    col.checks["whole_stage_verified"] = False
                    col.exclude(
                        "target_stage_not_succeeded",
                        f"{side}.stages.{slabel}.stage_status",
                    )

        _check_work_units("left", slabel, ls, in_target, spec, col)
        _check_work_units("right", slabel, rs, in_target, spec, col)

        if spec["comparison_unit"] in ("local_stage", "downstream") and (
            in_target
        ):
            if ls["upstream_input_source"] != rs["upstream_input_source"]:
                col.checks["whole_stage_verified"] = False
                col.exclude(
                    "stage_input_source_mismatch",
                    f"stages.{slabel}.upstream_input_source",
                )
            if (
                ls["upstream_section_digest"] is None
                or rs["upstream_section_digest"] is None
                or ls["upstream_section_digest"]
                != rs["upstream_section_digest"]
            ):
                col.checks["whole_stage_verified"] = False
                col.exclude(
                    "stage_upstream_section_mismatch",
                    f"stages.{slabel}.upstream_section_digest",
                )
            if (
                ls["stage_input_digest"] is None
                or rs["stage_input_digest"] is None
                or ls["stage_input_digest"] != rs["stage_input_digest"]
            ):
                col.checks["whole_stage_verified"] = False
                col.exclude(
                    "stage_input_digest_mismatch",
                    f"stages.{slabel}.stage_input_digest",
                )

        sp = f"stages.{slabel}"
        if (
            ls["prompt_digest"] != rs["prompt_digest"]
            or ls["prompt_templates"] != rs["prompt_templates"]
        ):
            p_allowed = _field_allowed(
                spec,
                frozenset({"prompt_digest", "prompt_templates"}),
                in_target_stage=in_target,
            )
            col.factors.add("prompt_template")
            col.add_diff(f"{sp}.prompt_digest", allowed=p_allowed)
            if not p_allowed:
                col.exclude(
                    "prompt_template_changed",
                    f"{sp}.prompt_digest",
                    state="unregistered_deviation",
                )
        if ls["tool_permissions"] != rs["tool_permissions"]:
            tp_allowed = _field_allowed(
                spec,
                frozenset({"tool_permissions"}),
                in_target_stage=in_target,
            )
            col.factors.add("tool_permissions")
            col.add_diff(f"{sp}.tool_permissions", allowed=tp_allowed)
            if not tp_allowed:
                col.exclude(
                    "tool_permissions_mismatch",
                    f"{sp}.tool_permissions",
                    state="unregistered_deviation",
                )
        if (
            ls["network_access"] == "unknown"
            or rs["network_access"] == "unknown"
        ):
            col.exclude(
                "unknown_network_access",
                f"{sp}.network_access",
                state="unknown_fact",
            )
        elif (
            ls["network_access"] != rs["network_access"]
            or ls["network_allowlist_digest"]
            != rs["network_allowlist_digest"]
        ):
            col.add_diff(f"{sp}.network_access", allowed=False)
            col.exclude(
                "network_access_mismatch",
                f"{sp}.network_access",
                state="unregistered_deviation",
            )
        if ls["retry_policy"] != rs["retry_policy"]:
            rp_allowed = _field_allowed(
                spec, frozenset({"retry_policy"}), in_target_stage=in_target
            )
            col.add_diff(f"{sp}.retry_policy", allowed=rp_allowed)
            if not rp_allowed:
                col.exclude(
                    "retry_policy_mismatch",
                    f"{sp}.retry_policy",
                    state="unregistered_deviation",
                )
        if (
            ls["non_target_service_config_digest"]
            != rs["non_target_service_config_digest"]
        ):
            col.add_diff(
                f"{sp}.non_target_service_config_digest", allowed=False
            )
            col.exclude(
                "non_target_service_config_mismatch",
                f"{sp}.non_target_service_config_digest",
                state="unregistered_deviation",
            )
        if ls["retrieval_policy"] != rs["retrieval_policy"]:
            ret_pol_allowed = _field_allowed(
                spec,
                frozenset({"retrieval_policy", "retrieval_mode"}),
                in_target_stage=in_target,
            )
            col.add_diff(f"{sp}.retrieval_policy", allowed=ret_pol_allowed)
            if not ret_pol_allowed:
                col.exclude(
                    "retrieval_policy_mismatch",
                    f"{sp}.retrieval_policy",
                    state="unregistered_deviation",
                )

        if (
            left["evidence_mode"] == "fixed_evidence"
            and right["evidence_mode"] == "fixed_evidence"
            and spec["target_factor"]
            not in ("internal_rerank", "external_rerank", "workflow_bundle")
            and ls["evidence_digest"] != rs["evidence_digest"]
        ):
            col.checks["evidence_locked"] = False
            col.add_diff(f"{sp}.evidence_digest", allowed=False)
            col.exclude(
                "stage_evidence_digest_mismatch", f"{sp}.evidence_digest"
            )

        _check_stage_rerank_policies(spec, slabel, ls, rs, in_target, col)

        _check_isolation_pair(
            ls["cache_policy"],
            rs["cache_policy"],
            ls["dedup_policy"],
            rs["dedup_policy"],
            ls["cache_identity"],
            rs["cache_identity"],
            ls["dedup_identity"],
            rs["dedup_identity"],
            sp,
            controlled,
            col,
        )

        l_roles = ls["roles"]
        r_roles = rs["roles"]
        for rkey in sorted(set(l_roles) | set(r_roles)):
            lr = l_roles.get(rkey)
            rr = r_roles.get(rkey)
            if lr is None or rr is None:
                if not wf_struct_allowed:
                    col.add_diff(f"{sp}.roles.{rkey}", allowed=False)
                    col.exclude(
                        "role_structure_mismatch",
                        f"{sp}.roles.{rkey}",
                        state="unregistered_deviation",
                    )
                continue
            in_target_role = (not target_roles) or (rkey in target_roles)
            _check_role_pair(
                spec, left, right, skey, slabel, rkey, lr, rr,
                in_target, in_target_role, col,
            )

    _check_downstream_chain(spec, l_stages, r_stages, intervened_key, col)


def _check_data_chain_and_routing(
    spec: dict[str, Any],
    left: dict[str, Any],
    right: dict[str, Any],
    col: _Collector,
) -> None:
    l_dc = left["data_chain"]
    r_dc = right["data_chain"]
    if l_dc is not None or r_dc is not None:
        if l_dc is None or r_dc is None:
            col.exclude(
                "missing_data_chain_facts",
                "data_chain",
                state="unknown_fact",
            )
        else:
            if l_dc["input_variant"] != r_dc["input_variant"]:
                col.add_diff("data_chain.input_variant", allowed=False)
                col.exclude(
                    "data_input_variant_mismatch", "data_chain.input_variant"
                )
            for side, dc in (("left", l_dc), ("right", r_dc)):
                if (
                    dc["service_version"] is None
                    or dc["data_snapshot_version"] is None
                ):
                    col.exclude(
                        "unknown_service_or_data_version",
                        f"{side}.data_chain.service_version",
                        state="unknown_fact",
                    )
                if dc["truncated"] or dc["full_result_verified"] is not True:
                    col.exclude(
                        "data_result_truncated_or_unverified",
                        f"{side}.data_chain.truncated",
                        state="unknown_fact",
                    )
            if l_dc["service_version"] != r_dc["service_version"]:
                sv_allowed = _field_allowed(
                    spec, frozenset({"nl2sql_service", "service_version"})
                )
                col.factors.add("nl2sql_service")
                col.add_diff(
                    "data_chain.service_version", allowed=sv_allowed
                )
                if not sv_allowed:
                    code = (
                        "external_nl2sql_confounded"
                        if spec["target_factor"] == "model"
                        else "service_version_mismatch"
                    )
                    col.exclude(
                        code,
                        "data_chain.service_version",
                        state="unregistered_deviation",
                    )
            if l_dc["data_snapshot_version"] != r_dc["data_snapshot_version"]:
                col.factors.add("data_snapshot")
                col.add_diff("data_chain.data_snapshot_version", allowed=False)
                col.exclude(
                    "data_snapshot_mismatch",
                    "data_chain.data_snapshot_version",
                    state="unregistered_deviation",
                )

    is_route = (
        spec["comparison_family"] == "routing_diagnostic"
        or left["entry_mode"] == "expert_auto"
        or right["entry_mode"] == "expert_auto"
    )
    if is_route:
        l_rt = left["routing"]
        r_rt = right["routing"]
        if l_rt is None or r_rt is None:
            col.exclude(
                "missing_routing_facts", "routing", state="unknown_fact"
            )
            return
        if (
            l_rt["candidate_set_digest"] is None
            or r_rt["candidate_set_digest"] is None
            or l_rt["candidate_set_digest"] != r_rt["candidate_set_digest"]
        ):
            col.exclude(
                "candidate_set_mismatch", "routing.candidate_set_digest"
            )
        for side, rt in (("left", l_rt), ("right", r_rt)):
            cnt = rt["candidate_count"]
            if cnt is None or cnt < 1 or cnt > 10:
                col.exclude(
                    "candidate_count_out_of_range",
                    f"{side}.routing.candidate_count",
                )
            sel = rt["selected_agent"]
            auth = rt["authorized_candidates"]
            unauth = rt["out_of_scope_dispatched"] or (
                rt["dispatched"]
                and (
                    sel is None
                    or sel not in ALLOWED_RESEARCH_AGENTS
                    or (bool(auth) and sel not in auth)
                    or rt["params_valid"] is not True
                )
            )
            if unauth:
                col.exclude(
                    "unauthorized_tool_dispatch",
                    f"{side}.routing.out_of_scope_dispatched",
                )
            if (
                not rt["dispatched"]
                or sel is None
                or sel not in ALLOWED_RESEARCH_AGENTS
            ):
                col.checks["downstream_verified"] = False
        if l_rt["candidate_count"] != r_rt["candidate_count"]:
            col.exclude("candidate_set_mismatch", "routing.candidate_count")


def _check_partial_model_coverage(
    spec: dict[str, Any], col: _Collector
) -> None:
    if not (
        col.target_model_loci_changed and col.target_model_loci_unchanged
    ):
        return
    ch_stages = {skey for skey, _, _ in col.target_model_loci_changed}
    un_stages = {skey for skey, _, _ in col.target_model_loci_unchanged}
    col.checks["whole_stage_verified"] = False
    col.checks["intervention_applied"] = False
    emitted = False
    if ch_stages & un_stages:
        col.exclude(
            "partial_stage_intervention",
            "stages",
            state="unregistered_deviation",
        )
        emitted = True
    if (
        un_stages - ch_stages
        and spec["intervention_scope"] != "single_stage"
    ):
        col.exclude(
            "partial_workflow_intervention",
            "stages",
            state="unregistered_deviation",
        )
        emitted = True
    if not emitted:
        col.exclude(
            "partial_stage_intervention",
            "stages",
            state="unregistered_deviation",
        )


def _check_direction_and_cardinality(
    spec: dict[str, Any], col: _Collector
) -> str:
    tf = spec["target_factor"]
    exp_dir = spec["expected_direction"]
    obs_dir = "none"

    if tf == "model":
        _check_partial_model_coverage(spec, col)
        if "model" not in col.factors:
            if "intervention_not_reached" not in col.states:
                col.checks["intervention_applied"] = False
                col.exclude(
                    "no_observed_change",
                    "target_factor",
                    state="no_observed_change",
                )
        else:
            obs_dir = _evaluate_model_direction(spec, col)
    elif tf == "stage_intervention":
        eff = set(spec["allowed_changed_fields"]) & FACTOR_ALLOWED_FIELDS[tf]
        if {"model", "bound_model"} & eff:
            _check_partial_model_coverage(spec, col)
            if "model" not in col.factors:
                if "intervention_not_reached" not in col.states:
                    col.checks["intervention_applied"] = False
                    col.exclude(
                        "no_observed_change",
                        "target_factor",
                        state="no_observed_change",
                    )
            else:
                obs_dir = _evaluate_model_direction(spec, col)
        elif {"internal_rerank", "internal_rerank_policy",
              "internal_rerank_effective"} & eff:
            obs_dir = _evaluate_rerank_target("internal_rerank", exp_dir, col)
        elif {"external_rerank", "external_rerank_policy",
              "external_rerank_effective"} & eff:
            obs_dir = _evaluate_rerank_target("external_rerank", exp_dir, col)
        elif {"retrieval_mode", "retrieval_policy"} & eff:
            obs_dir = _evaluate_retrieval_target(exp_dir, col)
        else:
            if not col.factors:
                if "intervention_not_reached" not in col.states:
                    col.checks["intervention_applied"] = False
                    col.exclude(
                        "no_observed_change",
                        "target_factor",
                        state="no_observed_change",
                    )
            else:
                obs_dir = "two_sided"
    elif tf in ("internal_rerank", "external_rerank"):
        obs_dir = _evaluate_rerank_target(tf, exp_dir, col)
    elif tf == "retrieval_mode":
        obs_dir = _evaluate_retrieval_target(exp_dir, col)
    elif tf == "nl2sql_service":
        if "nl2sql_service" not in col.factors:
            col.checks["intervention_applied"] = False
            col.exclude(
                "no_observed_change",
                "nl2sql_service",
                state="no_observed_change",
            )
        else:
            obs_dir = "two_sided"
    elif tf == "workflow":
        if "workflow" not in col.factors:
            col.checks["intervention_applied"] = False
            col.exclude(
                "no_observed_change", "workflow", state="no_observed_change"
            )
        else:
            obs_dir = "bundle" if exp_dir == "bundle" else "two_sided"
    elif tf == "workflow_bundle":
        if not col.factors:
            col.checks["intervention_applied"] = False
            col.exclude(
                "no_observed_change",
                "workflow_bundle",
                state="no_observed_change",
            )
        else:
            obs_dir = "bundle"
    elif tf == "routing":
        obs_dir = "diagnostic"

    if (
        spec["comparison_family"] in ("model_comparison", "component_ablation")
        and len(col.factors) > 1
    ):
        col.exclude("multi_factor_change", "factors")

    return obs_dir


def _evaluate_rerank_target(
    layer: str, exp_dir: str, col: _Collector
) -> str:
    if not col.rerank_applicable_seen[layer]:
        col.checks["intervention_applied"] = False
        col.exclude(
            "target_rerank_not_applicable",
            layer,
            state="intervention_not_reached",
        )
        return "not_applicable"
    if col.rerank_unknown_seen[layer]:
        col.checks["direction_verified"] = False
        return "unknown"
    if not col.rerank_pairs[layer]:
        if "intervention_not_reached" not in col.states:
            col.checks["intervention_applied"] = False
            col.exclude(
                "no_observed_change", layer, state="no_observed_change"
            )
        return "none"
    return _evaluate_rerank_direction(
        layer, exp_dir, col.rerank_pairs[layer], col
    )


def _evaluate_retrieval_target(exp_dir: str, col: _Collector) -> str:
    if col.retrieval_unknown_seen:
        col.checks["direction_verified"] = False
        return "unknown"
    if not col.retrieval_pairs:
        if "intervention_not_reached" not in col.states:
            col.checks["intervention_applied"] = False
            col.exclude(
                "no_observed_change",
                "retrieval_mode",
                state="no_observed_change",
            )
        return "none"
    return _evaluate_retrieval_direction(exp_dir, col.retrieval_pairs, col)


def _evaluate_model_direction(spec: dict[str, Any], col: _Collector) -> str:
    reg = spec["model_registry"]
    exp_dir = spec["expected_direction"]
    constraints = set(spec["non_target_constraints"])
    needs_lineage = exp_dir in (
        "base_to_post_trained",
        "post_training_ablation",
        "same_family_stage_upgrade",
        "upgrade",
        "downgrade",
    ) or bool({"same_base_model", "same_model_family"} & constraints)

    # Detect inverted / swapped model pairs across roles or stages (R10/B4)
    unique_pairs = set(col.model_pairs)
    has_swap = any((b, a) in unique_pairs for a, b in unique_pairs if a != b)
    if has_swap:
        col.checks["direction_verified"] = False
        col.exclude(
            "role_swap_confound",
            "model_pairs",
            state="unregistered_deviation",
        )
        col.exclude(
            "conflicting_model_direction",
            "model_pairs",
            state="unregistered_deviation",
        )

    if needs_lineage and reg is None:
        col.checks["model_lineage_verified"] = False
        col.checks["direction_verified"] = False
        col.exclude(
            "unknown_model_lineage",
            "spec.model_registry",
            state="unknown_fact",
        )
        return "unknown"

    observed_dirs: set[str] = set()
    saw_unknown = False
    for l_mod, r_mod in col.model_pairs:
        if reg is None or l_mod not in reg or r_mod not in reg:
            if needs_lineage or reg is not None:
                col.checks["model_lineage_verified"] = False
                col.checks["direction_verified"] = False
                saw_unknown = True
            else:
                observed_dirs.add("two_sided")
            continue
        li, ri = reg[l_mod], reg[r_mod]
        same_fam = li["model_family"] == ri["model_family"]
        same_base = li["base_model"] == ri["base_model"]
        if (
            exp_dir
            in (
                "base_to_post_trained",
                "post_training_ablation",
                "same_family_stage_upgrade",
            )
            or "same_base_model" in constraints
            or "same_model_family" in constraints
        ):
            if not same_fam or (
                (
                    "same_base_model" in constraints
                    or exp_dir
                    in ("base_to_post_trained", "post_training_ablation")
                )
                and not same_base
            ):
                col.checks["model_lineage_verified"] = False
                col.checks["direction_verified"] = False
                col.exclude(
                    "cross_family_not_post_training", "model_lineage"
                )
        l_rk = MODEL_STAGE_ORDER[li["training_stage"]]
        r_rk = MODEL_STAGE_ORDER[ri["training_stage"]]
        if r_rk > l_rk:
            observed_dirs.add("upgrade")
        elif r_rk < l_rk:
            observed_dirs.add("downgrade")
        else:
            observed_dirs.add("same_stage")

        if exp_dir == "base_to_post_trained":
            if (
                li["training_stage"] not in ("base", "pretrain")
                or r_rk <= l_rk
            ):
                col.checks["direction_verified"] = False
                col.exclude("direction_mismatch", "expected_direction")
        elif exp_dir in (
            "post_training_ablation",
            "same_family_stage_upgrade",
            "upgrade",
        ):
            if r_rk <= l_rk:
                col.checks["direction_verified"] = False
                col.exclude("direction_mismatch", "expected_direction")
        elif exp_dir == "downgrade":
            if r_rk >= l_rk:
                col.checks["direction_verified"] = False
                col.exclude("direction_mismatch", "expected_direction")
        elif exp_dir == "left_to_right":
            if r_rk < l_rk:
                col.checks["direction_verified"] = False
                col.exclude("direction_mismatch", "expected_direction")

    if len(observed_dirs) > 1:
        col.checks["direction_verified"] = False
        col.exclude(
            "conflicting_model_direction",
            "model_pairs",
            state="unregistered_deviation",
        )
    if saw_unknown:
        return "unknown"
    if len(observed_dirs) == 1:
        return next(iter(observed_dirs))
    if not observed_dirs:
        return "none"
    return "mixed"


def _evaluate_rerank_direction(
    layer: str,
    exp_dir: str,
    pairs: Sequence[tuple[str, str]],
    col: _Collector,
) -> str:
    dirs: set[str] = set()
    for l_eff, r_eff in pairs:
        if l_eff not in RERANK_ORDER or r_eff not in RERANK_ORDER:
            col.checks["direction_verified"] = False
            return "unknown"
        l_rk = RERANK_ORDER[l_eff]
        r_rk = RERANK_ORDER[r_eff]
        if r_rk > l_rk:
            dirs.add("enable")
        elif r_rk < l_rk:
            dirs.add("disable")
    if len(dirs) != 1:
        col.checks["direction_verified"] = False
        col.exclude("direction_mismatch", layer)
        return "mixed" if dirs else "none"
    obs = next(iter(dirs))
    if exp_dir in ("enable", "upgrade", "left_to_right") and obs != "enable":
        col.checks["direction_verified"] = False
        col.exclude("direction_mismatch", layer)
    elif exp_dir in ("disable", "downgrade") and obs != "disable":
        col.checks["direction_verified"] = False
        col.exclude("direction_mismatch", layer)
    return obs


def _evaluate_retrieval_direction(
    exp_dir: str,
    pairs: Sequence[tuple[str, str]],
    col: _Collector,
) -> str:
    dirs: set[str] = set()
    for l_ret, r_ret in pairs:
        if l_ret not in RETRIEVAL_ORDER or r_ret not in RETRIEVAL_ORDER:
            col.checks["direction_verified"] = False
            return "unknown"
        l_rk = RETRIEVAL_ORDER[l_ret]
        r_rk = RETRIEVAL_ORDER[r_ret]
        if r_rk > l_rk:
            dirs.add("upgrade")
        elif r_rk < l_rk:
            dirs.add("downgrade")
    if len(dirs) != 1:
        col.checks["direction_verified"] = False
        col.exclude("direction_mismatch", "retrieval_mode")
        return "mixed" if dirs else "none"
    obs = next(iter(dirs))
    if exp_dir in ("upgrade", "left_to_right") and obs != "upgrade":
        col.checks["direction_verified"] = False
        col.exclude("direction_mismatch", "retrieval_mode")
    elif exp_dir == "downgrade" and obs != "downgrade":
        col.checks["direction_verified"] = False
        col.exclude("direction_mismatch", "retrieval_mode")
    return obs


# ---------------------------------------------------------------------------
# Public API: compare_facts, verify_eligibility_integrity, extract_cell_facts
# ---------------------------------------------------------------------------


def compare_facts(
    spec: Row, left: Row, right: Row
) -> EligibilityResult:
    """Compare audited facts of two cells without reading any scores.

    Returns an immutable ``EligibilityResult`` (which also implements the
    ``Mapping[str, Any]`` protocol) containing observed logical factors,
    diff paths, verification checks, rule-level and real-observation
    eligibility, stage/goal/turn comparability, and all exclusion codes
    without short-circuiting.
    """
    parsed_spec = _parse_spec(spec)
    parsed_left = _parse_fact(left, "left")
    parsed_right = _parse_fact(right, "right")

    col = _Collector(parsed_spec["comparison_id"])

    _check_identity_and_modes(parsed_spec, parsed_left, parsed_right, col)
    _check_observation_and_health(parsed_left, parsed_right, col)
    _check_evidence_conditions(parsed_spec, parsed_left, parsed_right, col)
    _check_isolation(parsed_left, parsed_right, col)
    _check_turns_and_goal(parsed_spec, parsed_left, parsed_right, col)
    _check_stages_and_workflow(parsed_spec, parsed_left, parsed_right, col)
    _check_data_chain_and_routing(parsed_spec, parsed_left, parsed_right, col)
    obs_dir = _check_direction_and_cardinality(parsed_spec, col)

    deduped_excl = c5_audit.dedup_reasons(col.exclusions)
    excl_codes = tuple(sorted({r["code"] for r in deduped_excl}))
    ordered_states = tuple(
        st for st in NON_SINGLE_FACTOR_STATES if st in col.states
    )
    factors = tuple(sorted(col.factors))
    eligible = len(deduped_excl) == 0
    stage_eligible = (
        col.checks["whole_stage_verified"]
        and col.checks["downstream_consumed"]
        and not bool(set(excl_codes) & _STAGE_BLOCKING_CODES)
    )
    goal_comparable = col.checks["goal_comparable"]
    turn_comparable = col.checks["turn_comparable"]
    real_eligible = bool(eligible and col.checks["real_observation_verified"])
    real_admitted_count = 1 if real_eligible else 0
    if not eligible and not col.real_exclusion_codes:
        col.real_exclusion_codes.add("rule_ineligible")
    real_excl_codes = tuple(sorted(col.real_exclusion_codes))
    single_factor = (
        parsed_spec["comparison_family"]
        in ("model_comparison", "component_ablation")
        and len(factors) == 1
        and eligible
    )

    body = {
        "schema_version": SCHEMA_VERSION,
        "eligibility_protocol_version": ELIGIBILITY_PROTOCOL_VERSION,
        "comparison_id": parsed_spec["comparison_id"],
        "experiment_id": parsed_spec["experiment_id"],
        "comparison_unit": parsed_spec["comparison_unit"],
        "comparison_family": parsed_spec["comparison_family"],
        "target_factor": parsed_spec["target_factor"],
        "single_factor": single_factor,
        "expected_direction": parsed_spec["expected_direction"],
        "observed_direction": obs_dir,
        "left_cell_id": parsed_left["cell_id"],
        "right_cell_id": parsed_right["cell_id"],
        "left_arm_id": parsed_left["arm_id"],
        "right_arm_id": parsed_right["arm_id"],
        "left_run_id": parsed_left["run_id"],
        "right_run_id": parsed_right["run_id"],
        "left_batch_id": parsed_left["batch_id"],
        "right_batch_id": parsed_right["batch_id"],
        "left_batch_revision": parsed_left["batch_revision"],
        "right_batch_revision": parsed_right["batch_revision"],
        "left_output_version": parsed_left["output_version"],
        "right_output_version": parsed_right["output_version"],
        "left_output_digest": parsed_left["output_digest"],
        "right_output_digest": parsed_right["output_digest"],
        "left_receipt_digest": parsed_left["run_receipt_digest"],
        "right_receipt_digest": parsed_right["run_receipt_digest"],
        "left_observation_mode": parsed_left["observation_mode"],
        "right_observation_mode": parsed_right["observation_mode"],
        "factors": list(factors),
        "eligible": eligible,
        "real_eligible": real_eligible,
        "real_admitted_count": real_admitted_count,
        "stage_eligible": stage_eligible,
        "goal_comparable": goal_comparable,
        "turn_comparable": turn_comparable,
        "diff_paths": sorted(col.diff_paths),
        "allowed_diff_paths": sorted(col.allowed_diff_paths),
        "disallowed_diff_paths": sorted(col.disallowed_diff_paths),
        "verified_checks": dict(sorted(col.checks.items())),
        "non_single_factor_states": list(ordered_states),
        "exclusion_codes": list(excl_codes),
        "exclusions": deduped_excl,
        "real_exclusion_codes": list(real_excl_codes),
    }
    digest = audit_common.canonical_json_digest(body)
    return EligibilityResult(
        schema_version=SCHEMA_VERSION,
        eligibility_protocol_version=ELIGIBILITY_PROTOCOL_VERSION,
        comparison_id=parsed_spec["comparison_id"],
        experiment_id=parsed_spec["experiment_id"],
        comparison_unit=parsed_spec["comparison_unit"],
        comparison_family=parsed_spec["comparison_family"],
        target_factor=parsed_spec["target_factor"],
        single_factor=single_factor,
        expected_direction=parsed_spec["expected_direction"],
        observed_direction=obs_dir,
        left_cell_id=parsed_left["cell_id"],
        right_cell_id=parsed_right["cell_id"],
        left_arm_id=parsed_left["arm_id"],
        right_arm_id=parsed_right["arm_id"],
        left_run_id=parsed_left["run_id"],
        right_run_id=parsed_right["run_id"],
        left_batch_id=parsed_left["batch_id"],
        right_batch_id=parsed_right["batch_id"],
        left_batch_revision=parsed_left["batch_revision"],
        right_batch_revision=parsed_right["batch_revision"],
        left_output_version=parsed_left["output_version"],
        right_output_version=parsed_right["output_version"],
        left_output_digest=parsed_left["output_digest"],
        right_output_digest=parsed_right["output_digest"],
        left_receipt_digest=parsed_left["run_receipt_digest"],
        right_receipt_digest=parsed_right["run_receipt_digest"],
        left_observation_mode=parsed_left["observation_mode"],
        right_observation_mode=parsed_right["observation_mode"],
        factors=factors,
        eligible=eligible,
        real_eligible=real_eligible,
        real_admitted_count=real_admitted_count,
        stage_eligible=stage_eligible,
        goal_comparable=goal_comparable,
        turn_comparable=turn_comparable,
        diff_paths=tuple(sorted(col.diff_paths)),
        allowed_diff_paths=tuple(sorted(col.allowed_diff_paths)),
        disallowed_diff_paths=tuple(sorted(col.disallowed_diff_paths)),
        verified_checks=c5_audit.freeze_value(
            dict(sorted(col.checks.items()))
        ),
        non_single_factor_states=ordered_states,
        exclusion_codes=excl_codes,
        exclusions=c5_audit.freeze_value(deduped_excl),
        real_exclusion_codes=real_excl_codes,
        eligibility_digest=digest,
    )


def _validate_result_snapshot(plain: Mapping[str, Any], path: str) -> None:
    if _req_int(plain["schema_version"], _join(path, "schema_version")) != (
        SCHEMA_VERSION
    ):
        raise EligibilityError(
            "invalid_format", _join(path, "schema_version")
        ) from None
    if plain["eligibility_protocol_version"] != ELIGIBILITY_PROTOCOL_VERSION:
        raise EligibilityError(
            "invalid_format", _join(path, "eligibility_protocol_version")
        ) from None
    for id_f in (
        "comparison_id",
        "experiment_id",
        "left_cell_id",
        "right_cell_id",
        "left_arm_id",
        "right_arm_id",
    ):
        _req_id(plain[id_f], _join(path, id_f))
    for opt_id_f in (
        "left_run_id",
        "right_run_id",
        "left_batch_id",
        "right_batch_id",
        "left_output_version",
        "right_output_version",
    ):
        _opt_id(plain[opt_id_f], _join(path, opt_id_f))
    for opt_int_f in ("left_batch_revision", "right_batch_revision"):
        _opt_int(plain[opt_int_f], _join(path, opt_int_f), minimum=1)
    for opt_sha_f in (
        "left_output_digest",
        "right_output_digest",
        "left_receipt_digest",
        "right_receipt_digest",
    ):
        _opt_sha256(plain[opt_sha_f], _join(path, opt_sha_f))
    _req_enum(
        plain["comparison_unit"],
        ALLOWED_COMPARISON_UNITS,
        _join(path, "comparison_unit"),
    )
    _req_enum(
        plain["comparison_family"],
        ALLOWED_COMPARISON_FAMILIES,
        _join(path, "comparison_family"),
    )
    _req_enum(
        plain["target_factor"],
        ALLOWED_TARGET_FACTORS,
        _join(path, "target_factor"),
    )
    _req_enum(
        plain["expected_direction"],
        ALLOWED_EXPECTED_DIRECTIONS,
        _join(path, "expected_direction"),
    )
    _req_reason(
        plain["observed_direction"], _join(path, "observed_direction")
    )
    for obs_f in ("left_observation_mode", "right_observation_mode"):
        _req_enum(plain[obs_f], ALLOWED_OBS_MODES, _join(path, obs_f))
    for b_f in (
        "single_factor",
        "eligible",
        "real_eligible",
        "stage_eligible",
        "goal_comparable",
        "turn_comparable",
    ):
        _req_bool(plain[b_f], _join(path, b_f))
    rac = _req_int(
        plain["real_admitted_count"],
        _join(path, "real_admitted_count"),
        minimum=0,
    )
    if rac not in (0, 1) or rac != (1 if plain["real_eligible"] else 0):
        raise EligibilityError(
            "invalid_format", _join(path, "real_admitted_count")
        ) from None
    for list_f in (
        "factors",
        "diff_paths",
        "allowed_diff_paths",
        "disallowed_diff_paths",
        "exclusion_codes",
        "real_exclusion_codes",
    ):
        seq = _req_seq(plain[list_f], _join(path, list_f))
        for idx, item in enumerate(seq):
            if not isinstance(item, str) or not item:
                raise EligibilityError(
                    "invalid_format", f"{_join(path, list_f)}[{idx}]"
                ) from None
    st_seq = _req_seq(
        plain["non_single_factor_states"],
        _join(path, "non_single_factor_states"),
    )
    for idx, st in enumerate(st_seq):
        _req_enum(
            st,
            frozenset(NON_SINGLE_FACTOR_STATES),
            f"{_join(path, 'non_single_factor_states')}[{idx}]",
        )
    vc = plain["verified_checks"]
    if not isinstance(vc, Mapping):
        raise EligibilityError(
            "invalid_format", _join(path, "verified_checks")
        ) from None
    for k, v in vc.items():
        if not isinstance(k, str):
            raise EligibilityError(
                "invalid_format", _join(path, "verified_checks")
            ) from None
        _req_bool(v, _join(_join(path, "verified_checks"), _safe_key(k)))
    ex_seq = _req_seq(plain["exclusions"], _join(path, "exclusions"))
    for idx, item in enumerate(ex_seq):
        ep = f"{_join(path, 'exclusions')}[{idx}]"
        em = _req_closed(item, _REASON_KEYS, ep)
        _req_reason(em["code"], _join(ep, "code"))
        if not isinstance(em["path"], str) or not em["path"]:
            raise EligibilityError("invalid_format", _join(ep, "path")) from (
                None
            )
        _req_id(em["object_kind"], _join(ep, "object_kind"))
        _opt_id(em["object_id"], _join(ep, "object_id"))


def verify_eligibility_integrity(
    result: EligibilityResult | Mapping[str, Any], path: str = "$"
) -> str:
    """Recompute and verify ``eligibility_digest`` on a result or snapshot."""
    if isinstance(result, EligibilityResult):
        plain = result.to_dict()
    elif isinstance(result, Mapping):
        _scan_input_safety(result, path)
        plain = _thaw_clean(result, path)
        _req_closed(plain, _RESULT_KEY_SET, path)
        _validate_result_snapshot(plain, path)
    else:
        raise EligibilityError("invalid_format", path) from None

    supplied = _req_sha256(
        plain["eligibility_digest"], _join(path, "eligibility_digest")
    )
    body = {k: v for k, v in plain.items() if k != "eligibility_digest"}
    computed = audit_common.canonical_json_digest(body)
    if computed != supplied:
        raise EligibilityError(
            "eligibility_digest_mismatch", _join(path, "eligibility_digest")
        ) from None
    return computed


def _merge_rerank_attempts(
    attempts: Sequence[Row], field: str
) -> dict[str, Any]:
    """Select the highest-severity rerank state across attempts of a role."""
    severity = {
        "unknown": 4,
        "unmet_unavailable": 3,
        "degraded_off": 3,
        "skipped_empty": 2,
        "applied": 1,
        "explicit_off": 1,
    }
    best = _thaw_clean(attempts[-1][field], field)
    best_score = severity.get(str(best.get("raw_status")), 0)
    for att in attempts:
        cand = _thaw_clean(att[field], field)
        if not cand["applicable"]:
            continue
        score = severity.get(str(cand.get("raw_status")), 0)
        if not best["applicable"] or score > best_score:
            best = cand
            best_score = score
    return best


def _worst_seed_verification(attempts: Sequence[Row]) -> str:
    order = {
        "unverified": 4,
        "unsupported": 3,
        "echo_only": 2,
        "verified": 1,
        "not_applicable": 0,
    }
    worst = "not_applicable"
    worst_rank = 0
    for att in attempts:
        sv = str(att["seed_verification"])
        rk = order.get(sv, 4)
        if rk > worst_rank:
            worst = sv
            worst_rank = rk
    return worst


def _pick_canonical_run(cands: Sequence[Row]) -> Row | None:
    if not cands:
        return None
    biz = [
        (idx, r)
        for idx, r in enumerate(cands)
        if r["run_role"] in ("primary", "retry")
    ]
    if biz:
        return max(
            biz, key=lambda pair: (pair[1]["business_attempt_no"], pair[0])
        )[1]
    return cands[-1]


def _validate_pack_audit_binding(
    pack: c5_reader.Pack, audit: c5_audit.Audit, cid: str
) -> Mapping[str, Any]:
    try:
        pack_man_sha = c5_reader.validate_pack(pack)
    except c5_reader.ReaderError as exc:
        raise EligibilityError(exc.code, exc.path) from None
    try:
        c5_audit.verify_audit_integrity(audit, "audit")
    except c5_audit.AuditError as exc:
        raise EligibilityError(exc.code, exc.path) from None
    m = pack.manifest
    if (
        audit.experiment_id != m["experiment_id"]
        or audit.executor_repo != m["executor_repo"]
        or audit.observation_id != m["observation_id"]
        or audit.batch_id != m["batch_id"]
        or audit.batch_revision != m["batch_revision"]
        or audit.manifest_sha256 != pack_man_sha
        or cid not in audit.dispositions
    ):
        raise EligibilityError("audit_pack_mismatch", "audit") from None
    return audit.dispositions[cid]


def extract_cell_facts(
    pack: c5_reader.Pack,
    cell_id: str,
    *,
    run_id: str | None = None,
    audit: c5_audit.Audit | None = None,
    observation_verified: bool | None = None,
    corpus_comparability_verified: bool | None = None,
    corpus_window_version: str | None = None,
    info_supply_rules_digest: str | None = None,
    evidence_snapshot: str | None = None,
    ordered_evidence_digests: Sequence[str] | None = None,
    truncation_boundary_digest: str | None = None,
    isolation_verified: bool | None = None,
    budget_status: str | None = None,
) -> Row:
    """Project a validated ``c5_reader.Pack`` cell into a closed fact Row."""
    if not isinstance(pack, c5_reader.Pack):
        raise EligibilityError("invalid_format", "pack") from None
    cid = _req_id(cell_id, "cell_id")
    if run_id is not None:
        _req_id(run_id, "run_id")
    if audit is not None and not isinstance(audit, c5_audit.Audit):
        raise EligibilityError("invalid_format", "audit") from None
    _opt_bool(observation_verified, "observation_verified")
    _opt_bool(corpus_comparability_verified, "corpus_comparability_verified")
    _opt_id(corpus_window_version, "corpus_window_version")
    _opt_sha256(info_supply_rules_digest, "info_supply_rules_digest")
    _opt_sha256(evidence_snapshot, "evidence_snapshot")
    _opt_sha256(truncation_boundary_digest, "truncation_boundary_digest")
    _opt_bool(isolation_verified, "isolation_verified")
    _opt_enum(budget_status, ALLOWED_BUDGET_STATUS, "budget_status")

    norm_ord_ev: list[str] | None = None
    if ordered_evidence_digests is not None:
        oe_seq = _req_seq(ordered_evidence_digests, "ordered_evidence_digests")
        norm_ord_ev = [
            _req_sha256(d, f"ordered_evidence_digests[{i}]")
            for i, d in enumerate(oe_seq)
        ]

    scen_map = {s["cell_id"]: s for s in pack.scenarios}
    if cid not in scen_map:
        raise EligibilityError("unknown_cell_id", "cell_id") from None
    scen = scen_map[cid]

    cell_audit: Mapping[str, Any] | None = None
    audit_runs_by_id: dict[str, Mapping[str, Any]] = {}
    if audit is not None:
        cell_audit = _validate_pack_audit_binding(pack, audit, cid)
        for rr in cell_audit["runs"]:
            audit_runs_by_id[rr["run_id"]] = rr

    cell_turns = sorted(
        (t for t in pack.turns if t["cell_id"] == cid),
        key=lambda t: t["turn_seq"],
    )
    cell_runs = [r for r in pack.runs if r["cell_id"] == cid]
    runs_by_id = {r["run_id"]: r for r in cell_runs}

    # Select ONE canonical effective run per turn (or explicit run_id);
    # never mix superseded failed attempts or replay/derived runs.
    selected_runs: list[Row] = []
    turn_effective_run: dict[str, Row] = {}
    if run_id is not None:
        if run_id not in runs_by_id:
            raise EligibilityError("unknown_run_id", "run_id") from None
        chosen = runs_by_id[run_id]
        selected_runs = [chosen]
        turn_effective_run[chosen["turn_id"]] = chosen
    elif cell_turns:
        seen_rids: set[str] = set()
        for t in cell_turns:
            drid = t["delivered_run_id"]
            if drid is not None and drid in runs_by_id:
                eff_run: Row | None = runs_by_id[drid]
            else:
                t_runs = [r for r in cell_runs if r["turn_id"] == t["turn_id"]]
                eff_run = _pick_canonical_run(t_runs)
            if eff_run is not None:
                turn_effective_run[t["turn_id"]] = eff_run
                if eff_run["run_id"] not in seen_rids:
                    selected_runs.append(eff_run)
                    seen_rids.add(eff_run["run_id"])
    else:
        fallback_run = _pick_canonical_run(cell_runs)
        if fallback_run is not None:
            selected_runs = [fallback_run]

    primary_run: Row | None = selected_runs[-1] if selected_runs else None
    cell_events = [e for e in pack.events if e["cell_id"] == cid]
    supp_by_run: dict[str, list[dict[str, Any]]] = {}
    supp_by_turn: dict[str, list[dict[str, Any]]] = {}
    cache_scopes: list[str] = []
    dedup_scopes: list[str] = []
    for ev in cell_events:
        if ev["event_type"] == "approval_supplement":
            item = {
                "supplement_seq": ev["supplement_seq"],
                "updated_input_digest": ev["updated_input_digest"],
            }
            if ev["run_id"] is not None:
                supp_by_run.setdefault(ev["run_id"], []).append(item)
            elif ev["subject_kind"] == "turn":
                supp_by_turn.setdefault(ev["subject_id"], []).append(item)
        elif ev["event_type"] == "cache_hit" and (
            ev["cache_source_scope"] is not None
        ):
            cache_scopes.append(ev["cache_source_scope"])
        elif ev["event_type"] == "dedup_hit" and (
            ev["cache_source_scope"] is not None
        ):
            dedup_scopes.append(ev["cache_source_scope"])

    turns_out: list[dict[str, Any]] = []
    for t in cell_turns:
        drid = t["delivered_run_id"]
        eff_t = turn_effective_run.get(t["turn_id"])
        supp_rid = (
            drid
            if drid is not None
            else (eff_t["run_id"] if eff_t is not None else None)
        )
        raw_supps: list[dict[str, Any]] = []
        if supp_rid is not None:
            raw_supps.extend(supp_by_run.get(supp_rid, []))
        raw_supps.extend(supp_by_turn.get(t["turn_id"], []))
        supps = sorted(raw_supps, key=lambda s: s["supplement_seq"])
        turns_out.append(
            {
                "turn_id": t["turn_id"],
                "turn_seq": t["turn_seq"],
                "prior_turn_id": t["prior_turn_id"],
                "goal_id": t["goal_id"],
                "prior_goal_id": t["prior_goal_id"],
                "script_node_id": t["script_node_id"],
                "history_digest": t["history_digest"],
                "input_digest": t["input_digest"],
                "supplement_count": t["supplement_count"],
                "latest_input_digest": t["latest_input_digest"],
                "approval_supplements": supps,
                "dispatched": t["dispatched"],
                "no_run_reason": t["no_run_reason"],
                "delivered_run_id": drid,
                "delivered_output_digest": t["delivered_output_digest"],
            }
        )

    stages_out: list[dict[str, Any]] = []
    stage_cache_pol: str | None = None
    stage_dedup_pol: str | None = None
    stage_cache_id: str | None = None
    stage_dedup_id: str | None = None
    stage_ev_acc: str | None = None

    for run in selected_runs:
        rid = run["run_id"]
        aud_run = audit_runs_by_id.get(rid)
        run_dep_verified = (
            aud_run is not None
            and aud_run["evidence_levels"]["deployment"]
            in _VERIFIED_EVIDENCE_LEVELS
        )
        run_stages = [
            s
            for s in pack.stages
            if s["cell_id"] == cid and s["run_id"] == rid
        ]
        run_units = [
            u
            for u in pack.work_units
            if u["cell_id"] == cid and u["run_id"] == rid
        ]
        run_attempts = [
            a
            for a in pack.attempts
            if a["cell_id"] == cid and a["run_id"] == rid
        ]
        run_events = [
            e for e in cell_events if e["run_id"] == rid
        ]
        wu_to_stage = {u["work_unit_id"]: u["stage_id"] for u in run_units}
        hit_roles_by_stage: dict[str, set[str]] = {}
        for ev in run_events:
            if ev["event_type"] not in ("cache_hit", "dedup_hit"):
                continue
            rkey_ev = ev["role_key"]
            if not rkey_ev:
                continue
            if ev["subject_kind"] == "stage":
                hit_roles_by_stage.setdefault(ev["subject_id"], set()).add(
                    rkey_ev
                )
            elif ev["subject_kind"] == "work_unit":
                target_sid = wu_to_stage.get(ev["subject_id"])
                if target_sid is not None:
                    hit_roles_by_stage.setdefault(target_sid, set()).add(
                        rkey_ev
                    )

        for st in run_stages:
            sid = st["stage_id"]
            if stage_cache_pol is None:
                stage_cache_pol = st["cache_policy"]
                stage_dedup_pol = st["dedup_policy"]
                stage_cache_id = st["cache_identity"]
                stage_dedup_id = st["dedup_identity"]
            if stage_ev_acc is None and st["evidence_access_digest"]:
                stage_ev_acc = st["evidence_access_digest"]
            st_units = [u for u in run_units if u["stage_id"] == sid]
            st_atts = [a for a in run_attempts if a["stage_id"] == sid]
            att_by_unit: dict[str, list[Row]] = {}
            att_by_role: dict[str, list[Row]] = {}
            for att in st_atts:
                att_by_unit.setdefault(att["work_unit_id"], []).append(att)
                att_by_role.setdefault(att["role_key"], []).append(att)

            units_proj: list[dict[str, Any]] = []
            for u in st_units:
                u_atts = att_by_unit.get(u["work_unit_id"], [])
                u_mod_atts = [
                    a for a in u_atts if a["bound_model"] is not None
                ]
                u_role_models: dict[str, str] = {}
                u_role_deps: dict[str, str | None] = {}
                for a in u_mod_atts:
                    u_role_models[a["role_key"]] = a["bound_model"]
                    u_role_deps[a["role_key"]] = (
                        a["deployment_verified_version"]
                    )
                distinct_u = {
                    (a["bound_model"], a["deployment_verified_version"])
                    for a in u_mod_atts
                }
                u_bm = (
                    next(iter(distinct_u))[0] if len(distinct_u) == 1 else None
                )
                u_dep = (
                    next(iter(distinct_u))[1] if len(distinct_u) == 1 else None
                )
                units_proj.append(
                    {
                        "work_unit_id": u["work_unit_id"],
                        "unit_index": u["unit_index"],
                        "unit_status": u["unit_status"],
                        "selected_output_status": u["selected_output_status"],
                        "substitution_source_unit_id": u[
                            "substitution_source_unit_id"
                        ],
                        "substitution_reason": u["substitution_reason"],
                        "bound_model": u_bm,
                        "deployment_verified_version": u_dep,
                        "role_models": u_role_models,
                        "role_deployments": u_role_deps,
                        "checkpoint_ref": u["checkpoint_ref"],
                        "recovered_from_same_run": (
                            u["checkpoint_ref"] is not None
                            and aud_run is not None
                            and aud_run["evidence_levels"]["recovery"]
                            in _VERIFIED_EVIDENCE_LEVELS
                        ),
                        "missing_evidence_reasons": list(
                            u["missing_evidence_reasons"]
                        ),
                    }
                )

            roles_proj: list[dict[str, Any]] = []
            st_hit_roles = hit_roles_by_stage.get(sid, set())
            for rkey in sorted(set(att_by_role) | st_hit_roles):
                if rkey not in att_by_role:
                    roles_proj.append(
                        {
                            "role_key": rkey,
                            "call_category": "tool",
                            "execution_source": "hit_only",
                        }
                    )
                    continue
                r_atts = att_by_role[rkey]
                last_att = r_atts[-1]
                all_dev = sorted(
                    {c for a in r_atts for c in a["policy_deviation_codes"]}
                )
                all_miss = sorted(
                    {r for a in r_atts for r in a["missing_evidence_reasons"]}
                )
                fb_rsn = next(
                    (
                        a["model_fallback_reason"]
                        for a in r_atts
                        if a["model_fallback_reason"] is not None
                    ),
                    None,
                )
                mod_pairs_r = {
                    (a["bound_model"], a["deployment_verified_version"])
                    for a in r_atts
                    if a["call_category"] == "model"
                    or a["bound_model"] is not None
                }
                att_mod_conflict = len(mod_pairs_r) > 1
                gp_sigs = {
                    audit_common.canonical_json_bytes(
                        _thaw_clean(
                            a["generation_params"], "generation_params"
                        )
                    )
                    for a in r_atts
                    if a["generation_params"] is not None
                }
                att_param_conflict = len(gp_sigs) > 1
                ret_modes = {a["retrieval_mode"] for a in r_atts}
                rs_vals = {a["retrieval_scope_digest"] for a in r_atts}
                att_rs_conflict = len(rs_vals) > 1
                merged_rs = (
                    None
                    if (None in rs_vals or att_rs_conflict)
                    else last_att["retrieval_scope_digest"]
                )
                att_ret_conflict = (
                    len(ret_modes - {"unknown"}) > 1 or att_rs_conflict
                )
                merged_ret = (
                    "unknown"
                    if "unknown" in ret_modes
                    else last_att["retrieval_mode"]
                )
                sv_vals = {a["service_version"] for a in r_atts}
                att_sv_conflict = len(sv_vals) > 1
                merged_sv = (
                    None
                    if (None in sv_vals or att_sv_conflict)
                    else last_att["service_version"]
                )
                ds_vals = {a["data_snapshot_version"] for a in r_atts}
                att_ds_conflict = len(ds_vals) > 1
                merged_ds = (
                    None
                    if (None in ds_vals or att_ds_conflict)
                    else last_att["data_snapshot_version"]
                )
                att_svc_conflict = att_sv_conflict or att_ds_conflict
                is_model_role = (
                    last_att["call_category"] == "model"
                    or last_att["bound_model"] is not None
                )
                any_missing_dep = any(
                    a["deployment_verified_version"] is None
                    or a["deployment_evidence_digest"] is None
                    for a in r_atts
                    if a["call_category"] == "model"
                    or a["bound_model"] is not None
                )
                eff_dep_ver = (
                    (run_dep_verified and not any_missing_dep)
                    if is_model_role
                    else None
                )
                eff_dep_id = (
                    None
                    if any_missing_dep
                    else last_att["deployment_verified_version"]
                )
                eff_dep_dig = (
                    None
                    if any_missing_dep
                    else last_att["deployment_evidence_digest"]
                )
                bad_seed_att = next(
                    (
                        a
                        for a in r_atts
                        if run["randomness_protocol"] == "seed_controlled"
                        and a["call_category"] == "model"
                        and a["seed_sent"] != run["seed_requested"]
                    ),
                    None,
                )
                eff_seed_sent = (
                    last_att["seed_sent"]
                    if bad_seed_att is None
                    else bad_seed_att["seed_sent"]
                )
                eff_seed_ver = _worst_seed_verification(r_atts)
                merged_gp = (
                    None
                    if last_att["generation_params"] is None
                    else _thaw_clean(
                        last_att["generation_params"], "generation_params"
                    )
                )
                if merged_gp is not None:
                    merged_gp["missing_evidence_reasons"] = sorted(
                        {
                            r
                            for a in r_atts
                            if a["generation_params"] is not None
                            for r in a["generation_params"][
                                "missing_evidence_reasons"
                            ]
                        }
                    )
                roles_proj.append(
                    {
                        "role_key": rkey,
                        "call_category": last_att["call_category"],
                        "requested_model": last_att["requested_model"],
                        "bound_model": last_att["bound_model"],
                        "reported_model": last_att["reported_model"],
                        "deployment_verified_version": eff_dep_id,
                        "deployment_evidence_digest": eff_dep_dig,
                        "deployment_verified": eff_dep_ver,
                        "model_fallback_reason": fb_rsn,
                        "seed_sent": eff_seed_sent,
                        "seed_verification": eff_seed_ver,
                        "retrieval_mode": merged_ret,
                        "retrieval_scope_digest": merged_rs,
                        "internal_rerank": _merge_rerank_attempts(
                            r_atts, "internal_rerank"
                        ),
                        "external_rerank": _merge_rerank_attempts(
                            r_atts, "external_rerank"
                        ),
                        "service_version": merged_sv,
                        "data_snapshot_version": merged_ds,
                        "generation_params": merged_gp,
                        "policy_deviation_codes": all_dev,
                        "execution_source": "attempt",
                        "attempt_model_conflict": att_mod_conflict,
                        "attempt_param_conflict": att_param_conflict,
                        "attempt_retrieval_conflict": att_ret_conflict,
                        "attempt_service_conflict": att_svc_conflict,
                        "missing_evidence_reasons": all_miss,
                    }
                )

            stages_out.append(
                {
                    "stage_key": st["stage_key"],
                    "stage_order": st["stage_order"],
                    "stage_entry_seq": st["stage_entry_seq"],
                    "turn_seq": st["turn_seq"],
                    "run_id": rid,
                    "stage_id": sid,
                    "stage_status": st["stage_status"],
                    "upstream_input_source": st["upstream_input_source"],
                    "upstream_section_digest": st["upstream_section_digest"],
                    "stage_input_digest": st["stage_input_digest"],
                    "stage_output_digest": st["stage_output_digest"],
                    "evidence_digest": st["evidence_digest"],
                    "evidence_access_digest": st["evidence_access_digest"],
                    "prompt_digest": st["prompt_digest"],
                    "prompt_templates": (
                        None
                        if st["prompt_templates"] is None
                        else _thaw_clean(
                            st["prompt_templates"], "prompt_templates"
                        )
                    ),
                    "tool_permissions": (
                        None
                        if st["tool_permissions"] is None
                        else list(st["tool_permissions"])
                    ),
                    "network_access": st["network_access"],
                    "network_allowlist_digest": st[
                        "network_allowlist_digest"
                    ],
                    "retry_policy": (
                        None
                        if st["retry_policy"] is None
                        else _thaw_clean(st["retry_policy"], "retry_policy")
                    ),
                    "cache_policy": st["cache_policy"],
                    "dedup_policy": st["dedup_policy"],
                    "cache_identity": st["cache_identity"],
                    "dedup_identity": st["dedup_identity"],
                    "retrieval_policy": st["retrieval_policy"],
                    "internal_rerank_policy": st["internal_rerank_policy"],
                    "external_rerank_policy": st["external_rerank_policy"],
                    "non_target_service_config_digest": st[
                        "non_target_service_config_digest"
                    ],
                    "expected_unit_ids": list(st["expected_unit_ids"]),
                    "aggregation_status": st["aggregation_status"],
                    "work_units": units_proj,
                    "roles": roles_proj,
                    "missing_evidence_reasons": list(
                        st["missing_evidence_reasons"]
                    ),
                }
            )

    # Aggregate observation_mode across ALL cell_runs (synthetic/unknown
    # contagious even from superseded historical runs).
    if not cell_runs:
        obs_mode = "unknown"
    else:
        obs_modes = {r["observation_mode"] for r in cell_runs}
        if "unknown" in obs_modes:
            obs_mode = "unknown"
        elif "synthetic" in obs_modes:
            obs_mode = "synthetic"
        else:
            obs_mode = "observed"

    if not selected_runs:
        ev_mode = "unknown"
        rand_proto = "unknown"
        agg_run_status = "unknown"
    else:
        ev_modes = {
            "unknown" if r["evidence_mode"] is None else r["evidence_mode"]
            for r in selected_runs
        }
        ev_mode = next(iter(ev_modes)) if len(ev_modes) == 1 else "unknown"
        r_protos = {r["randomness_protocol"] for r in selected_runs}
        rand_proto = (
            next(iter(r_protos)) if len(r_protos) == 1 else "unknown"
        )
        statuses = {r["run_status"] for r in selected_runs}
        if "unknown" in statuses:
            agg_run_status = "unknown"
        elif statuses == {"succeeded"}:
            agg_run_status = "succeeded"
        else:
            agg_run_status = next(
                (r["run_status"] for r in selected_runs
                 if r["run_status"] != "succeeded"),
                "unknown",
            )

    if budget_status is not None:
        resolved_budget_status = budget_status
    elif cell_audit is not None and audit is not None:
        b_aud = str(cell_audit["budget"])
        resolved_budget_status = (
            "unverified"
            if (not audit.witness_verified and b_aud == "verified")
            else b_aud
        )
    elif scen["budget_violation"]:
        resolved_budget_status = "violated"
    else:
        resolved_budget_status = "unverified"

    if observation_verified is not None:
        obs_ver = observation_verified
    elif cell_audit is not None and audit is not None:
        obs_ver = bool(
            obs_mode == "observed"
            and cell_audit["admitted"] is True
            and audit.witness_verified is True
        )
    else:
        obs_ver = False

    if isolation_verified is not None:
        iso_ver = isolation_verified
        inflight_flag: bool | None = False if iso_ver else None
        bleed_flag: bool | None = False if iso_ver else None
    elif cell_audit is not None:
        iso_lvl = cell_audit["evidence_levels"]["isolation"]
        iso_contam = any(
            r["code"]
            in ("isolation_contaminated", "isolation_identity_reused")
            for r in cell_audit["reasons"]
        )
        iso_ver = bool(
            iso_lvl in (_VERIFIED_EVIDENCE_LEVELS | {"not_applicable"})
            and not iso_contam
            and not cell_audit["isolated"]
        )
        inflight_flag = False if iso_ver else None
        bleed_flag = False if iso_ver else None
    else:
        iso_ver = False
        inflight_flag = None
        bleed_flag = None

    routing_out: dict[str, Any] | None = None
    if scen["entry_mode"] == "expert_auto" and cell_turns:
        lt = cell_turns[-1]
        any_oos = any(
            t["dispatched"]
            and (
                t["selected_agent"] not in ALLOWED_RESEARCH_AGENTS
                or t["params_valid"] is not True
            )
            for t in cell_turns
        )
        routing_out = {
            "candidate_set_digest": lt["candidate_set_digest"],
            "candidate_count": lt["candidate_count"],
            "c8_intent_ref": lt["c8_intent_ref"],
            "selected_agent": lt["selected_agent"],
            "params_valid": lt["params_valid"],
            "dispatched": lt["dispatched"],
            "out_of_scope_dispatched": any_oos,
            "authorized_candidates": [],
        }

    # Align output_version with c5_audit.py:4159,4965 ("rev-<N>" or None)
    if audit is not None and cid in audit.receipt_keys:
        out_ver = audit.receipt_keys[cid]["output_version"]
    elif (
        primary_run is not None
        and primary_run["output_revision"] is not None
    ):
        out_ver = f"rev-{primary_run['output_revision']}"
    else:
        out_ver = None

    all_run_miss = sorted(
        {
            r
            for run in selected_runs
            for r in run["missing_evidence_reasons"]
        }
    )
    all_run_non_attr = sorted(
        {
            r
            for run in selected_runs
            for r in run["non_attributable_reasons"]
        }
    )
    if cell_audit is not None:
        for r_item in cell_audit["reasons"]:
            code = str(r_item["code"])
            if code == "synthetic_observation":
                continue
            if code not in all_run_non_attr:
                all_run_non_attr.append(code)
        all_run_non_attr.sort()

    fact: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": pack.manifest["experiment_id"],
        "batch_id": pack.manifest["batch_id"],
        "batch_revision": pack.manifest["batch_revision"],
        "observation_id": pack.manifest["observation_id"],
        "cell_id": cid,
        "scenario_id": scen["scenario_id"],
        "question_id": scen["question_id"],
        "replicate_id": scen["replicate_id"],
        "arm_id": scen["arm_id"],
        "executor_repo": pack.manifest["executor_repo"],
        "input_source_stratum": scen["input_source_stratum"],
        "execution_mode": scen["execution_mode"],
        "entry_mode": scen["entry_mode"],
        "evidence_mode": ev_mode,
        "randomness_protocol": rand_proto,
        "observation_mode": obs_mode,
        "observation_verified": obs_ver,
        "audit_admitted": (
            None if cell_audit is None else bool(cell_audit["admitted"])
        ),
        "witness_verified": (
            None if audit is None else bool(audit.witness_verified)
        ),
        "isolated": (
            False if cell_audit is None else bool(cell_audit["isolated"])
        ),
        "upstream_disposition": (
            None if cell_audit is None else str(cell_audit["disposition"])
        ),
        "workflow_profile": (
            None if primary_run is None else primary_run["workflow_profile"]
        ),
        "workflow_version": (
            None if primary_run is None else primary_run["workflow_version"]
        ),
        "run_id": None if primary_run is None else primary_run["run_id"],
        "run_role": None if primary_run is None else primary_run["run_role"],
        "requested_config": (
            None if primary_run is None else primary_run["requested_config"]
        ),
        "output_version": out_ver,
        "output_digest": (
            None if primary_run is None else primary_run["output_digest"]
        ),
        "effective_config_digest": (
            None
            if primary_run is None
            else primary_run["effective_config_digest"]
        ),
        "run_receipt_digest": (
            None if primary_run is None else primary_run["run_receipt_digest"]
        ),
        "budget_policy": _thaw_clean(scen["budget_policy"], "budget_policy"),
        "progress_state": scen["progress_state"],
        "run_status": agg_run_status,
        "budget_status": resolved_budget_status,
        "budget_violation": (
            bool(cell_audit["budget_violation"])
            if cell_audit is not None
            else bool(scen["budget_violation"])
        ),
        "seed_requested": (
            None if primary_run is None else primary_run["seed_requested"]
        ),
        "initial_goal_id": scen["initial_goal_id"],
        "initial_goal_digest": scen["initial_goal_digest"],
        "script_digest": scen["script_digest"],
        "info_supply_rules_digest": info_supply_rules_digest,
        "evidence_snapshot": evidence_snapshot,
        "ordered_evidence_digests": norm_ord_ev,
        "truncation_boundary_digest": truncation_boundary_digest,
        "evidence_access_digest": stage_ev_acc,
        "corpus_window_version": corpus_window_version,
        "corpus_comparability_verified": corpus_comparability_verified,
        "turns": turns_out,
        "stages": stages_out,
        "isolation": {
            "isolation_verified": iso_ver,
            "cache_policy": stage_cache_pol,
            "dedup_policy": stage_dedup_pol,
            "cache_identity": stage_cache_id,
            "dedup_identity": stage_dedup_id,
            "cache_source_scopes": sorted(set(cache_scopes)),
            "dedup_source_scopes": sorted(set(dedup_scopes)),
            "shared_inflight_coalescing": inflight_flag,
            "registry_bleed": bleed_flag,
        },
        "routing": routing_out,
        "evidence_levels": (
            None
            if cell_audit is None
            else _thaw_clean(cell_audit["evidence_levels"], "evidence_levels")
        ),
        "missing_evidence_reasons": all_run_miss,
        "non_attributable_reasons": all_run_non_attr,
    }
    return c5_audit.freeze_value(fact)
