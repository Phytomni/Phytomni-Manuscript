"""C5 unified research reporting, cohort bounds, routing, & analysis lock.

Strictly stdlib-only (plus local ``scripts.*`` modules) so the module imports
cleanly under ``python -S`` without third-party or Bot dependencies.

Implements P2a Task 27 (Spec sections 6.2, 6.4, 8.1, 9.1-9.3, 10.1-10.2,
11-12):
- Frozen-plan cohort denominator accounting with exact
  ``(completed, known_not_completed, unknown)`` triples, definite rate only
  when ``unknown == 0`` and ``planned > 0``, and logical bounds explicitly
  separated from confidence intervals.
- Strict separation of budget-verified completion, known failure with
  unverified budget, budget violation, legitimate substitute vs unauthorized
  execution, valid zero score vs unscored, synthetic zero real eligibility,
  and script/service success never implying goal completion.
- Blind Manuscript label-custody routing metrics reconciled with Bot strict
  Macro F1, Top-1, dispatchable rate, and stability, separating acceptable
  substitutes, unacceptable substitutes, unlabeled unknown, and actual
  authorization/dispatch facts.
- Common-support-only unique best baseline selection keyed by
  ``(scenario_id, replicate_id, evaluation_unit, target_arm_actual_version)``
  with full recomputation after revisions and zero stale ``scope_key`` reuse.
- Atomic 6-file publication into an isolated empty directory
  (``dispositions.jsonl``, ``pairs.jsonl``, ``exclusions.jsonl``,
  ``budget.jsonl``, ``coverage.json``, ``analysis-lock.json``) with an
  externalized lock SHA-256 digest and zero partial tables on failure.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import random
import re
import shutil
import stat
import sys
import tempfile
from types import MappingProxyType
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import c5_audit
from scripts import c5_eligibility
from scripts import c5_inventory
from scripts import c5_plan
from scripts import c5_reader
from scripts import c5_revisions
from scripts import c5_scoring

Row = Mapping[str, Any]
Rows = tuple[Row, ...]
Audit = c5_inventory.Audit | c5_audit.Audit

SCHEMA_VERSION = 1
REPORT_PROTOCOL_VERSION = "c5-report-v1"
LOCK_PROTOCOL_VERSION = "c5-report-lock-v1"
OUTPUT_TOPIC = "paired-ablation"

MAIN_SPECIES: tuple[str, ...] = (
    "Oryza sativa",
    "Arabidopsis thaliana",
    "Zea mays",
    "Glycine max",
    "Triticum Aestivum",
)
SPECIES_GROUPS: tuple[str, ...] = (*MAIN_SPECIES, "Mix")

# Unknown rerank MUST NEVER enter _RERANK_ORDER.
_RERANK_ORDER: Mapping[str, int] = c5_eligibility._RERANK_ORDER

DEFAULT_BOOTSTRAP_SEED = 20260714
DEFAULT_BOOTSTRAP_REPS = 2000

PROVIDER_ERROR = "__PROVIDER_ERROR__"
ROUTING_ERROR = "__ROUTING_ERROR__"
NO_MAJORITY = "__NO_MAJORITY__"
MAX_ROUTING_CANDIDATES = 10

OUTPUT_FILES: tuple[str, ...] = (
    "dispositions.jsonl",
    "pairs.jsonl",
    "exclusions.jsonl",
    "budget.jsonl",
    "coverage.json",
    "analysis-lock.json",
)
DATA_OUTPUT_FILES: tuple[str, ...] = (
    "dispositions.jsonl",
    "pairs.jsonl",
    "exclusions.jsonl",
    "budget.jsonl",
    "coverage.json",
)
_LOCK_SELF_HASH_KEYS: frozenset[str] = frozenset(
    {"lock_digest", "self_sha256", "analysis_lock_sha256", "lock_sha256"}
)
_LEGACY_MANIFEST_KEYS: frozenset[str] = frozenset(
    {"runs", "items", "ablation_manifest", "paired_items", "run_registry"}
)
_LEGACY_AMBIGUOUS_KEYS: frozenset[str] = frozenset(
    {
        "display_name",
        "arm_a_run_id",
        "arm_b_run_id",
        "score_a",
        "score_b",
        "requested_config_name",
    }
)
_FORBIDDEN_OBS_LABEL_KEYS: frozenset[str] = frozenset(
    {
        "expected_agent",
        "agent_correct",
        "dispatchable",
        "acceptable_substitutes",
        "substitute_tier",
        "gold",
        "ground_truth",
    }
)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$", re.ASCII)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$", re.ASCII)
_COMMIT_RE = re.compile(r"^[a-f0-9]{40}$", re.ASCII)
_SAFE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$", re.ASCII)
_HOME_PREFIX = "/" + "home/"
_USERS_PREFIX = "/" + "users/"
_WIN_USERS_PREFIX = "users\\"
_LOCAL_PATH_RE = re.compile(
    rf"(?i)(?:^|[\s'\"(=])"
    rf"(?:{re.escape(_HOME_PREFIX)}|{re.escape(_USERS_PREFIX)}"
    rf"|[a-z]:\\{re.escape(_WIN_USERS_PREFIX)})"
)

_ALLOWED_COMMON_SUPPORT_PROTOCOLS: frozenset[str] = frozenset(
    {"require_identical", "recompute_on_intersection"}
)
_ALLOWED_DOWNSTREAM_STATUS: frozenset[str] = frozenset(
    {"verified", "unverified", "not_executed", "failed", "unknown"}
)
_ALLOWED_LANGUAGES: frozenset[str] = frozenset({"en", "zh"})
_ALLOWED_SOURCE_COMMIT_KEYS: frozenset[str] = frozenset(
    {
        "bot_source_sha",
        "manuscript_source_sha",
        "def_sha",
        "plan_sha",
        "producer_sha",
        "reader_sha",
    }
)

_ROUTING_OBS_REQ: frozenset[str] = frozenset(
    {
        "case_id",
        "repeat_index",
        "selected_agent",
        "schema_valid",
        "actual_dispatched",
    }
)
_ROUTING_OBS_OPT: frozenset[str] = frozenset(
    {
        "cell_id",
        "candidate_set_digest",
        "authorized_for_dispatch",
        "dispatch_necessary",
        "error_code",
        "downstream_outcome_status",
        "observation_mode",
    }
)
_ROUTING_LABEL_REQ: frozenset[str] = frozenset({"case_id", "expected_agent"})
_ROUTING_LABEL_OPT: frozenset[str] = frozenset(
    {
        "acceptable_substitutes",
        "language",
        "execution_required",
        "label_version",
    }
)
_BASELINE_OBS_REQ: frozenset[str] = frozenset(
    {
        "scenario_id",
        "replicate_id",
        "evaluation_unit",
        "target_arm_actual_version",
        "baseline_score",
        "target_score",
    }
)
_BASELINE_OBS_OPT: frozenset[str] = frozenset(
    {"batch_revision", "manifest_sha256", "comparison_id"}
)
_DELIVERIES_REQ: frozenset[str] = frozenset(
    {
        "schema_version",
        "experiment_id",
        "contract_manifest_sha256",
        "source_commits",
        "registry",
        "selection",
    }
)
_DELIVERIES_OPT: frozenset[str] = frozenset(
    {"report_version", "global_integrity", "prior_lock"}
)
_EVIDENCE_REQ: frozenset[str] = frozenset({"schema_version", "experiment_id"})
_EVIDENCE_OPT: frozenset[str] = frozenset(
    {
        "witnesses",
        "attestations",
        "material_digests",
        "cell_facts",
        "comparison_specs",
        "eligibility_results",
        "routing_candidates",
        "routing_observations",
        "routing_repeat_count",
        "authorized_dispatch_agents",
        "species_map",
        "common_support_protocol",
        "bootstrap_seed",
        "bootstrap_reps",
    }
)
_JUDGMENTS_REQ: frozenset[str] = frozenset({"schema_version", "experiment_id"})
_JUDGMENTS_OPT: frozenset[str] = frozenset(
    {
        "scores_document",
        "goal_cells",
        "goal_records",
        "goal_verdicts",
        "single_answer",
        "joint_blind",
        "pair_verdicts",
        "pair_envelopes",
        "reuse_pairs",
        "routing_labels",
        "completion_rule_version",
        "completion_rule_digest",
    }
)
_UNAUTH_REASON_CODES: frozenset[str] = frozenset(
    {
        "unauthorized_execution",
        "unauthorized_dispatch",
        "out_of_scope_dispatched",
        "unnecessary_execution",
    }
)
_LEGIT_SUB_REASON_CODES: frozenset[str] = frozenset(
    {
        "acceptable_substitute",
        "legitimate_substitute",
        "draft_substituted",
    }
)
_BUDGET_LEDGER_OPT: frozenset[str] = frozenset(
    {
        "charged",
        "pending",
        "charged_lower_bound",
        "known_failures",
        "zero_call_verified",
        "witness_verified",
    }
)
_PACK_ENTRY_REQ: frozenset[str] = frozenset({"pack_relpath", "registration"})
_PACK_ENTRY_OPT: frozenset[str] = frozenset(
    {
        "witness",
        "witness_ref",
        "attestations",
        "prior_manifest_sha256",
        "prior_observation_manifest_sha256",
        "revision_reason",
        "revision_evidence_refs",
        "changed_cell_ids",
        "visible_changed_cell_ids",
        "fact_latest_ts",
        "fact_timing_verified",
        "new_execution_detected",
        "root_cause_scope",
        "root_cause_verified",
        "root_cause_affected_batches",
        "known_defective",
        "defect_reason",
        "registration_id",
    }
)
_COMP_SPEC_IMMUTABLE: frozenset[str] = frozenset(
    {
        "schema_version",
        "experiment_id",
        "comparison_id",
        "arm_a_id",
        "arm_b_id",
        "comparison_unit",
        "target_factor",
        "allowed_changed_fields",
        "expected_direction",
        "applicable_stages",
        "non_target_constraints",
        "execution_mode",
        "evidence_mode",
        "entry_mode",
        "randomness_protocol",
    }
)
_COMP_SPEC_ALLOWED_OPT: frozenset[str] = frozenset(
    {
        "comparison_family",
        "intervention_scope",
        "target_stage_key",
        "target_role_keys",
        "require_turn_comparable",
        "model_registry",
        "optional_stages",
    }
)
_PAIR_ENV_IMMUTABLE: frozenset[str] = frozenset(
    {
        "schema_version",
        "experiment_id",
        "comparison_id",
        "eligibility",
        "evaluation_form",
        "evaluation_protocol_version",
        "scorer_version",
    }
)
_PAIR_ENV_ALLOWED_OPT: frozenset[str] = frozenset(
    {
        "rubric_version",
        "rubric_digest",
        "gold_digest",
        "left_visible_materials",
        "left_visible_materials_digest",
        "right_visible_materials",
        "right_visible_materials_digest",
        "joint_visible_materials",
        "joint_visible_materials_digest",
        "blinding",
        "display_position",
        "display_order",
        "left_position",
        "right_position",
        "previous_judgment_ids",
        "require_real_eligible",
    }
)
_GOAL_CELL_IMMUTABLE: frozenset[str] = frozenset(
    {
        "schema_version",
        "experiment_id",
        "cell_id",
        "arm_id",
        "scenario_id",
        "goal_id",
        "goal_digest",
        "completion_rule_version",
        "completion_rule_digest",
        "progress_state",
        "run_status",
        "budget_status",
        "budget_violation",
        "observation_mode",
        "observation_verified",
        "isolated",
        "run_id",
        "output_version",
        "output_digest",
        "batch_id",
        "batch_revision",
    }
)
_GOAL_CELL_ALLOWED_META: frozenset[str] = frozenset(
    {
        "script_exited_cleanly",
        "visible_materials",
        "visible_materials_digest",
        "budget_exhausted",
        "non_visible_metadata",
    }
)
_SELECTED_REV_LOCK_KEYS: frozenset[str] = frozenset(
    {
        "executor_repo",
        "batch_id",
        "observation_id",
        "batch_revision",
        "manifest_sha256",
        "manifest_raw_sha256",
        "prior_manifest_sha256",
        "cutoff_ts",
        "exported_ts",
        "audit_digest",
        "selection_digest",
    }
)
_ANALYSIS_LOCK_FILE_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "lock_protocol_version",
        "report_version",
        "experiment_id",
        "plan_version",
        "plan_digest",
        "observation_id",
        "manifest_file_sha256",
        "source_commits",
        "contract_manifest_sha256",
        "selected_revisions",
        "prior_lock_digest",
        "impacted_comparisons",
        "deliveries_digest",
        "evidence_digest",
        "material_digests",
        "scoring_protocol_version",
        "scorer_version",
        "judgments_digest",
        "scores_digest",
        "inventory_audit_digest",
        "report_digest",
        "lock_digest_externalized",
        "outputs",
    }
)
_OUTPUT_ENTRY_KEYS: frozenset[str] = frozenset(
    {"sha256", "byte_length", "row_count"}
)


class ReportError(c5_audit.AuditError):
    """Sanitized report contract violation carrying only safe code & path."""


# ---------------------------------------------------------------------------
# Immutable Mapping-compatible report dataclasses
# ---------------------------------------------------------------------------

_COHORT_FIELDS: tuple[str, ...] = (
    "planned",
    "real_planned",
    "completed",
    "known_not_completed",
    "unknown",
    "counts",
    "rate",
    "bounds",
    "bounds_kind",
    "coverage_rate",
    "budget_violated",
    "budget_unverified",
    "legitimate_substitutes",
    "unauthorized_executions",
    "valid_zero_scores",
    "unscored",
    "real_eligible",
    "synthetic_count",
    "synthetic_counts",
    "synthetic_rate",
    "synthetic_bounds",
    "observed_count",
)
_COHORT_KEY_SET: frozenset[str] = frozenset(_COHORT_FIELDS)


@dataclass(frozen=True)
class CohortSummary(Mapping[str, Any]):
    """Immutable full-cohort denominator and logical-bounds summary."""

    planned: int
    real_planned: int
    completed: int
    known_not_completed: int
    unknown: int
    counts: tuple[int, int, int]
    rate: float | None
    bounds: tuple[float, float] | None
    bounds_kind: str
    coverage_rate: float | None
    budget_violated: int
    budget_unverified: int
    legitimate_substitutes: int
    unauthorized_executions: int
    valid_zero_scores: int
    unscored: int
    real_eligible: int
    synthetic_count: int
    synthetic_counts: tuple[int, int, int]
    synthetic_rate: float | None
    synthetic_bounds: tuple[float, float] | None
    observed_count: int

    def __getitem__(self, key: str) -> Any:
        if key not in _COHORT_KEY_SET:
            raise KeyError(key) from None
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_COHORT_FIELDS)

    def __len__(self) -> int:
        return len(_COHORT_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable plain dictionary snapshot."""
        return {
            "planned": self.planned,
            "real_planned": self.real_planned,
            "completed": self.completed,
            "known_not_completed": self.known_not_completed,
            "unknown": self.unknown,
            "counts": list(self.counts),
            "rate": self.rate,
            "bounds": None if self.bounds is None else list(self.bounds),
            "bounds_kind": self.bounds_kind,
            "coverage_rate": self.coverage_rate,
            "budget_violated": self.budget_violated,
            "budget_unverified": self.budget_unverified,
            "legitimate_substitutes": self.legitimate_substitutes,
            "unauthorized_executions": self.unauthorized_executions,
            "valid_zero_scores": self.valid_zero_scores,
            "unscored": self.unscored,
            "real_eligible": self.real_eligible,
            "synthetic_count": self.synthetic_count,
            "synthetic_counts": list(self.synthetic_counts),
            "synthetic_rate": self.synthetic_rate,
            "synthetic_bounds": (
                None
                if self.synthetic_bounds is None
                else list(self.synthetic_bounds)
            ),
            "observed_count": self.observed_count,
        }


_CELL_STATUS_FIELDS: tuple[str, ...] = (
    "cell_id",
    "arm_id",
    "scenario_id",
    "question_id",
    "replicate_id",
    "species_group",
    "execution_mode",
    "entry_mode",
    "evidence_mode",
    "executor_repo",
    "batch_id",
    "batch_revision",
    "observation_id",
    "manifest_sha256",
    "observation_mode",
    "disposition",
    "goal_outcome",
    "completed",
    "not_completed",
    "unknown",
    "goal_achieved",
    "budget_status",
    "budget_verified",
    "budget_violated",
    "real_eligible",
    "has_valid_score",
    "has_valid_zero_score",
    "unscored",
    "score",
    "legitimate_substitute",
    "unauthorized_execution",
    "script_exited_cleanly",
    "service_succeeded",
    "selected_run_id",
    "output_version",
    "output_digest",
    "reason_codes",
    "reasons",
)
_CELL_STATUS_KEY_SET: frozenset[str] = frozenset(_CELL_STATUS_FIELDS)


@dataclass(frozen=True)
class CellStatus(Mapping[str, Any]):
    """Immutable per-cell disposition, goal, budget, and scoring status."""

    cell_id: str
    arm_id: str
    scenario_id: str
    question_id: str
    replicate_id: str
    species_group: str
    execution_mode: str
    entry_mode: str
    evidence_mode: str
    executor_repo: str
    batch_id: str
    batch_revision: int | None
    observation_id: str | None
    manifest_sha256: str | None
    observation_mode: str
    disposition: str
    goal_outcome: str
    completed: bool
    not_completed: bool
    unknown: bool
    goal_achieved: bool | None
    budget_status: str
    budget_verified: bool
    budget_violated: bool
    real_eligible: bool
    has_valid_score: bool
    has_valid_zero_score: bool
    unscored: bool
    score: float | None
    legitimate_substitute: bool
    unauthorized_execution: bool
    script_exited_cleanly: bool | None
    service_succeeded: bool | None
    selected_run_id: str | None
    output_version: str | None
    output_digest: str | None
    reason_codes: tuple[str, ...]
    reasons: Rows

    def __getitem__(self, key: str) -> Any:
        if key not in _CELL_STATUS_KEY_SET:
            raise KeyError(key) from None
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_CELL_STATUS_FIELDS)

    def __len__(self) -> int:
        return len(_CELL_STATUS_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable plain dictionary snapshot."""
        return {
            "cell_id": self.cell_id,
            "arm_id": self.arm_id,
            "scenario_id": self.scenario_id,
            "question_id": self.question_id,
            "replicate_id": self.replicate_id,
            "species_group": self.species_group,
            "execution_mode": self.execution_mode,
            "entry_mode": self.entry_mode,
            "evidence_mode": self.evidence_mode,
            "executor_repo": self.executor_repo,
            "batch_id": self.batch_id,
            "batch_revision": self.batch_revision,
            "observation_id": self.observation_id,
            "manifest_sha256": self.manifest_sha256,
            "observation_mode": self.observation_mode,
            "disposition": self.disposition,
            "goal_outcome": self.goal_outcome,
            "completed": self.completed,
            "not_completed": self.not_completed,
            "unknown": self.unknown,
            "goal_achieved": self.goal_achieved,
            "budget_status": self.budget_status,
            "budget_verified": self.budget_verified,
            "budget_violated": self.budget_violated,
            "real_eligible": self.real_eligible,
            "has_valid_score": self.has_valid_score,
            "has_valid_zero_score": self.has_valid_zero_score,
            "unscored": self.unscored,
            "score": self.score,
            "legitimate_substitute": self.legitimate_substitute,
            "unauthorized_execution": self.unauthorized_execution,
            "script_exited_cleanly": self.script_exited_cleanly,
            "service_succeeded": self.service_succeeded,
            "selected_run_id": self.selected_run_id,
            "output_version": self.output_version,
            "output_digest": self.output_digest,
            "reason_codes": list(self.reason_codes),
            "reasons": _thaw_clean(self.reasons, "reasons"),
        }


_BASELINE_FIELDS: tuple[str, ...] = (
    "target_arm_id",
    "stratum",
    "best_baseline",
    "tied_baselines",
    "best_baseline_score",
    "target_score",
    "delta_vs_best_baseline",
    "support_mode",
    "common_support_size",
    "common_support_keys",
    "recomputed_from_scratch",
    "reason",
    "candidate_supports",
)
_BASELINE_KEY_SET: frozenset[str] = frozenset(_BASELINE_FIELDS)


@dataclass(frozen=True)
class BaselineSelection(Mapping[str, Any]):
    """Immutable common-support-only best baseline selection result."""

    target_arm_id: str
    stratum: str
    best_baseline: str | None
    tied_baselines: tuple[str, ...]
    best_baseline_score: float | None
    target_score: float | None
    delta_vs_best_baseline: float | None
    support_mode: str
    common_support_size: int
    common_support_keys: tuple[tuple[str, str, str, str], ...]
    recomputed_from_scratch: bool
    reason: str
    candidate_supports: Row

    def __getitem__(self, key: str) -> Any:
        if key not in _BASELINE_KEY_SET:
            raise KeyError(key) from None
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_BASELINE_FIELDS)

    def __len__(self) -> int:
        return len(_BASELINE_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable plain dictionary snapshot."""
        return {
            "target_arm_id": self.target_arm_id,
            "stratum": self.stratum,
            "best_baseline": self.best_baseline,
            "tied_baselines": list(self.tied_baselines),
            "best_baseline_score": self.best_baseline_score,
            "target_score": self.target_score,
            "delta_vs_best_baseline": self.delta_vs_best_baseline,
            "support_mode": self.support_mode,
            "common_support_size": self.common_support_size,
            "common_support_keys": [list(k) for k in self.common_support_keys],
            "recomputed_from_scratch": self.recomputed_from_scratch,
            "reason": self.reason,
            "candidate_supports": _thaw_clean(
                self.candidate_supports, "candidate_supports"
            ),
        }


_ROUTING_FIELDS: tuple[str, ...] = (
    "schema_version",
    "candidates",
    "repeat_count",
    "basis",
    "total_cases",
    "real_eligible",
    "synthetic_count",
    "labeled_cases",
    "unlabeled_cases",
    "unknown_dispatchable_cases",
    "complete_labels",
    "top1_accuracy",
    "dispatchable_rate",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "top1_bounds",
    "dispatchable_bounds",
    "run_level",
    "majority",
    "per_agent",
    "macro",
    "stability",
    "labeled_subset",
    "synthetic_subset",
    "substitutes",
    "authorization_facts",
    "cases",
)
_ROUTING_KEY_SET: frozenset[str] = frozenset(_ROUTING_FIELDS)


@dataclass(frozen=True)
class RoutingReport(Mapping[str, Any]):
    """Immutable blind label-custody routing metrics report."""

    schema_version: int
    candidates: tuple[str, ...]
    repeat_count: int
    basis: str
    total_cases: int
    real_eligible: int
    synthetic_count: int
    labeled_cases: int
    unlabeled_cases: int
    unknown_dispatchable_cases: int
    complete_labels: bool
    top1_accuracy: float | None
    dispatchable_rate: float | None
    macro_precision: float | None
    macro_recall: float | None
    macro_f1: float | None
    top1_bounds: tuple[float, float] | None
    dispatchable_bounds: tuple[float, float] | None
    run_level: Row
    majority: Row | None
    per_agent: Row
    macro: Row
    stability: Row | None
    labeled_subset: Row
    synthetic_subset: Row
    substitutes: Row
    authorization_facts: Row
    cases: Rows

    def __getitem__(self, key: str) -> Any:
        if key not in _ROUTING_KEY_SET:
            raise KeyError(key) from None
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_ROUTING_FIELDS)

    def __len__(self) -> int:
        return len(_ROUTING_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable plain dictionary snapshot."""
        return {
            "schema_version": self.schema_version,
            "candidates": list(self.candidates),
            "repeat_count": self.repeat_count,
            "basis": self.basis,
            "total_cases": self.total_cases,
            "real_eligible": self.real_eligible,
            "synthetic_count": self.synthetic_count,
            "labeled_cases": self.labeled_cases,
            "unlabeled_cases": self.unlabeled_cases,
            "unknown_dispatchable_cases": self.unknown_dispatchable_cases,
            "complete_labels": self.complete_labels,
            "top1_accuracy": self.top1_accuracy,
            "dispatchable_rate": self.dispatchable_rate,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "top1_bounds": (
                None if self.top1_bounds is None else list(self.top1_bounds)
            ),
            "dispatchable_bounds": (
                None
                if self.dispatchable_bounds is None
                else list(self.dispatchable_bounds)
            ),
            "run_level": _thaw_clean(self.run_level, "run_level"),
            "majority": (
                None
                if self.majority is None
                else _thaw_clean(self.majority, "majority")
            ),
            "per_agent": _thaw_clean(self.per_agent, "per_agent"),
            "macro": _thaw_clean(self.macro, "macro"),
            "stability": (
                None
                if self.stability is None
                else _thaw_clean(self.stability, "stability")
            ),
            "labeled_subset": _thaw_clean(
                self.labeled_subset, "labeled_subset"
            ),
            "synthetic_subset": _thaw_clean(
                self.synthetic_subset, "synthetic_subset"
            ),
            "substitutes": _thaw_clean(self.substitutes, "substitutes"),
            "authorization_facts": _thaw_clean(
                self.authorization_facts, "authorization_facts"
            ),
            "cases": _thaw_clean(self.cases, "cases"),
        }


_REPORT_FIELDS: tuple[str, ...] = (
    "schema_version",
    "report_protocol_version",
    "report_version",
    "experiment_id",
    "plan_version",
    "plan_digest",
    "observation_id",
    "full_cohort_releasable",
    "formal_inference_status",
    "overall",
    "by_arm",
    "by_section",
    "strict_pairs",
    "best_baselines",
    "routing",
    "cell_statuses",
    "dispositions_rows",
    "pairs_rows",
    "exclusions_rows",
    "budget_rows",
    "coverage",
    "denominators",
    "reasons",
    "report_digest",
)
_REPORT_KEY_SET: frozenset[str] = frozenset(_REPORT_FIELDS)


@dataclass(frozen=True)
class Report(Mapping[str, Any]):
    """Immutable unified C5 audit and stratified research report."""

    schema_version: int
    report_protocol_version: str
    report_version: str
    experiment_id: str
    plan_version: str
    plan_digest: str
    observation_id: str | None
    full_cohort_releasable: bool
    formal_inference_status: str
    overall: CohortSummary
    by_arm: Row
    by_section: Row
    strict_pairs: Row
    best_baselines: Row
    routing: RoutingReport | None
    cell_statuses: Row
    dispositions_rows: Rows
    pairs_rows: Rows
    exclusions_rows: Rows
    budget_rows: Rows
    coverage: Row
    denominators: Row
    reasons: Rows
    report_digest: str

    @property
    def counts(self) -> tuple[int, int, int]:
        """Overall cohort triple (completed, known_not_completed, unknown)."""
        return self.overall.counts

    @property
    def rate(self) -> float | None:
        """Overall definite completion rate or None when unknown > 0."""
        return self.overall.rate

    @property
    def bounds(self) -> tuple[float, float] | None:
        """Overall logical bounds (not CI) or None when empty."""
        return self.overall.bounds

    @property
    def real_eligible(self) -> int:
        """Count of real-observation admitted cells (0 for synthetic)."""
        return self.overall.real_eligible

    def __getitem__(self, key: str) -> Any:
        if key not in _REPORT_KEY_SET:
            raise KeyError(key) from None
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_REPORT_FIELDS)

    def __len__(self) -> int:
        return len(_REPORT_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable plain dictionary snapshot."""
        return {
            "schema_version": self.schema_version,
            "report_protocol_version": self.report_protocol_version,
            "report_version": self.report_version,
            "experiment_id": self.experiment_id,
            "plan_version": self.plan_version,
            "plan_digest": self.plan_digest,
            "observation_id": self.observation_id,
            "full_cohort_releasable": self.full_cohort_releasable,
            "formal_inference_status": self.formal_inference_status,
            "overall": self.overall.to_dict(),
            "by_arm": {k: v.to_dict() for k, v in self.by_arm.items()},
            "by_section": {
                k: v.to_dict() for k, v in self.by_section.items()
            },
            "strict_pairs": _thaw_clean(self.strict_pairs, "strict_pairs"),
            "best_baselines": {
                k: v.to_dict() for k, v in self.best_baselines.items()
            },
            "routing": (
                None if self.routing is None else self.routing.to_dict()
            ),
            "cell_statuses": {
                k: v.to_dict() for k, v in self.cell_statuses.items()
            },
            "dispositions_rows": _thaw_clean(
                self.dispositions_rows, "dispositions_rows"
            ),
            "pairs_rows": _thaw_clean(self.pairs_rows, "pairs_rows"),
            "exclusions_rows": _thaw_clean(
                self.exclusions_rows, "exclusions_rows"
            ),
            "budget_rows": _thaw_clean(self.budget_rows, "budget_rows"),
            "coverage": _thaw_clean(self.coverage, "coverage"),
            "denominators": _thaw_clean(self.denominators, "denominators"),
            "reasons": _thaw_clean(self.reasons, "reasons"),
            "report_digest": self.report_digest,
        }


_RECEIPT_FIELDS: tuple[str, ...] = (
    "output_dir",
    "files",
    "output_sha256",
    "analysis_lock_sha256",
    "report_digest",
)
_RECEIPT_KEY_SET: frozenset[str] = frozenset(_RECEIPT_FIELDS)


@dataclass(frozen=True)
class ExportReceipt(Mapping[str, Any]):
    """Immutable receipt of atomic 6-file publication with external lock."""

    output_dir: Path
    files: Row
    output_sha256: Row
    analysis_lock_sha256: str
    report_digest: str

    def __getitem__(self, key: str) -> Any:
        if key not in _RECEIPT_KEY_SET:
            raise KeyError(key) from None
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_RECEIPT_FIELDS)

    def __len__(self) -> int:
        return len(_RECEIPT_FIELDS)


# ---------------------------------------------------------------------------
# Strict scalar, closed-schema, and safety validators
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
        raise ReportError(exc.code, exc.path) from None


def _freeze_clean(value: Any) -> Any:
    try:
        return c5_audit.freeze_value(value)
    except c5_audit.AuditError as exc:
        raise ReportError(exc.code, exc.path) from None


def _scan_safety(node: Any, path: str) -> None:
    """Iterative cycle-safe check rejecting NaN/Inf, surrogates, & paths."""
    active: set[int] = set()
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
                raise ReportError("invalid_format", cpath) from None
            continue
        if isinstance(cur, str):
            try:
                cur.encode("utf-8", "strict")
            except UnicodeEncodeError:
                raise ReportError("invalid_format", cpath) from None
            if _LOCAL_PATH_RE.search(cur):
                raise ReportError("local_path_forbidden", cpath) from None
            continue
        if isinstance(cur, Mapping):
            oid = id(cur)
            if oid in active:
                raise ReportError("cyclic_input", cpath) from None
            active.add(oid)
            stack.append((True, oid, cpath))
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ReportError("invalid_format", cpath) from None
                try:
                    k.encode("utf-8", "strict")
                except UnicodeEncodeError:
                    raise ReportError("invalid_format", cpath) from None
                if _LOCAL_PATH_RE.search(k):
                    raise ReportError("local_path_forbidden", cpath) from None
                stack.append((False, v, _join(cpath, _safe_key(k))))
            continue
        if isinstance(cur, (list, tuple)):
            oid = id(cur)
            if oid in active:
                raise ReportError("cyclic_input", cpath) from None
            active.add(oid)
            stack.append((True, oid, cpath))
            for idx, item in enumerate(cur):
                stack.append((False, item, f"{cpath}[{idx}]"))
            continue
        raise ReportError("invalid_format", cpath) from None


def _req_closed(
    obj: Any,
    required: frozenset[str],
    path: str,
    *,
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ReportError("invalid_format", path) from None
    for k in obj:
        if not isinstance(k, str):
            raise ReportError("invalid_format", path) from None
    keys = set(obj.keys())
    extra = sorted(keys - (required | optional))
    if extra:
        raise ReportError(
            "invalid_format", _join(path, _safe_key(extra[0]))
        ) from None
    missing = sorted(required - keys)
    if missing:
        raise ReportError("invalid_format", _join(path, missing[0])) from None
    return obj


def _req_seq(value: Any, path: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, Sequence
    ):
        raise ReportError("invalid_format", path) from None
    return value


def _req_id(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise ReportError("invalid_format", path) from None
    if _LOCAL_PATH_RE.search(value):
        raise ReportError("local_path_forbidden", path) from None
    if not _ID_RE.fullmatch(value):
        raise ReportError("invalid_format", path) from None
    return value


def _opt_id(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_id(value, path)


def _req_sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ReportError("invalid_format", path) from None
    return value


def _opt_sha256(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_sha256(value, path)


def _req_commit(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _COMMIT_RE.fullmatch(value):
        raise ReportError("invalid_format", path) from None
    return value


def _req_int(value: Any, path: str, *, minimum: int | None = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ReportError("invalid_format", path) from None
    if minimum is not None and value < minimum:
        raise ReportError("invalid_format", path) from None
    return value


def _req_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ReportError("invalid_format", path) from None
    return value


def _opt_bool(value: Any, path: str) -> bool | None:
    if value is None:
        return None
    return _req_bool(value, path)


def _req_float(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReportError("invalid_format", path) from None
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ReportError("invalid_format", path) from None
    return parsed


def _req_enum(value: Any, allowed: frozenset[str], path: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ReportError("invalid_format", path) from None
    return value


def _reject_legacy_shape(raw: Any, path: str) -> None:
    if not isinstance(raw, Mapping):
        return
    keys = {str(k) for k in raw if isinstance(k, str)}
    if keys & _LEGACY_MANIFEST_KEYS:
        raise ReportError("legacy_format_rejected", path) from None
    if keys & _LEGACY_AMBIGUOUS_KEYS:
        raise ReportError("legacy_format_rejected", path) from None


def validate_plan_input(raw: Any, path: str = "plan") -> Row:
    """Validate frozen C5 plan and explicitly reject legacy manifest shapes."""
    _scan_safety(raw, path)
    _reject_legacy_shape(raw, path)
    try:
        return c5_plan.freeze_plan(raw)
    except c5_plan.PlanContractError as exc:
        raise ReportError(exc.code, _join(path, exc.path)) from None


# ---------------------------------------------------------------------------
# Species normalization & stdlib-only deterministic paired bootstrap CI
# ---------------------------------------------------------------------------


def normalize_species_group(species: Any) -> str:
    """Normalize a species label into one of the six canonical groups."""
    if species is None:
        return "Mix"
    text = str(species)
    if _LOCAL_PATH_RE.search(text):
        raise ReportError("local_path_forbidden", "species") from None
    cleaned = re.sub(r"[_-]+", " ", text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    lookup = {item.lower(): item for item in MAIN_SPECIES}
    return lookup.get(cleaned.lower(), "Mix")


def _linear_quantile(sorted_values: Sequence[float], q: float) -> float:
    n = len(sorted_values)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(sorted_values[0])
    index = (n - 1) * q
    lo = math.floor(index)
    hi = math.ceil(index)
    if lo == hi:
        return float(sorted_values[lo])
    weight = index - lo
    return float(
        sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * weight
    )


def _derive_bootstrap_seed(
    base_seed: int,
    evidence_mode: str,
    comparison_id: str,
    species_group: str,
) -> int:
    token = f"{base_seed}|{evidence_mode}|{comparison_id}|{species_group}"
    return int.from_bytes(
        hashlib.sha256(token.encode("utf-8")).digest()[:8], "little"
    )


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    reps: int = DEFAULT_BOOTSTRAP_REPS,
) -> tuple[float, float]:
    """Compute a stdlib-only deterministic, order-invariant 95% CI."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("bootstrap seed must be an integer.") from None
    if isinstance(reps, bool) or not isinstance(reps, int) or reps < 1:
        raise ValueError("bootstrap reps must be an integer >= 1.") from None
    if isinstance(diffs, (str, bytes, bytearray)) or not isinstance(
        diffs, Sequence
    ):
        raise ValueError(
            "diffs must be a sequence of finite numbers."
        ) from None
    clean: list[float] = []
    for item in diffs:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(
                "Paired differences must be finite numbers."
            ) from None
        val = float(item)
        if not math.isfinite(val):
            raise ValueError("Paired differences must be finite.") from None
        clean.append(val)
    n = len(clean)
    if n == 0:
        return float("nan"), float("nan")
    clean.sort()
    first = clean[0]
    if n == 1 or all(v == first for v in clean):
        return first, first

    rng = random.Random(seed)
    boot_means = sorted(
        sum(rng.choices(clean, k=n)) / n for _ in range(reps)
    )
    low = _linear_quantile(boot_means, 0.025)
    high = _linear_quantile(boot_means, 0.975)
    return float(low), float(high)


# ---------------------------------------------------------------------------
# 1. Cohort bounds & denominator accounting
# ---------------------------------------------------------------------------


def summarize_cohort(cells: Sequence[CellStatus | Row]) -> CohortSummary:
    """Summarize exact real cohort counts/bounds separated from synthetic."""
    planned = len(cells)
    real_planned = 0
    completed = 0
    known_not_completed = 0
    unknown = 0
    synth_completed = 0
    synth_not_completed = 0
    synth_unknown = 0
    budget_violated = 0
    budget_unverified = 0
    legit_subs = 0
    unauth = 0
    valid_zeros = 0
    unscored = 0
    real_elig = 0
    synth_cnt = 0
    obs_cnt = 0

    for item in cells:
        outcome = str(item["goal_outcome"])
        obs_mode = str(item["observation_mode"])
        if obs_mode == "synthetic":
            synth_cnt += 1
            if outcome == "completed":
                synth_completed += 1
            elif outcome == "not_completed":
                synth_not_completed += 1
            else:
                synth_unknown += 1
        else:
            real_planned += 1
            if obs_mode == "observed":
                obs_cnt += 1
            if outcome == "completed":
                completed += 1
            elif outcome == "not_completed":
                known_not_completed += 1
            else:
                unknown += 1
        if item["budget_violated"]:
            budget_violated += 1
        if not item["budget_verified"] and not item["budget_violated"]:
            budget_unverified += 1
        if item["legitimate_substitute"]:
            legit_subs += 1
        if item["unauthorized_execution"]:
            unauth += 1
        if item["has_valid_zero_score"]:
            valid_zeros += 1
        if item["unscored"]:
            unscored += 1
        if item["real_eligible"]:
            real_elig += 1

    if real_planned == 0:
        rate: float | None = None
        bounds: tuple[float, float] | None = None
        cov: float | None = None
    else:
        rate = (completed / real_planned) if unknown == 0 else None
        bounds = (
            completed / real_planned,
            (completed + unknown) / real_planned,
        )
        cov = (completed + known_not_completed) / real_planned

    if synth_cnt == 0:
        s_rate: float | None = None
        s_bounds: tuple[float, float] | None = None
    else:
        s_rate = (
            (synth_completed / synth_cnt) if synth_unknown == 0 else None
        )
        s_bounds = (
            synth_completed / synth_cnt,
            (synth_completed + synth_unknown) / synth_cnt,
        )

    return CohortSummary(
        planned=planned,
        real_planned=real_planned,
        completed=completed,
        known_not_completed=known_not_completed,
        unknown=unknown,
        counts=(completed, known_not_completed, unknown),
        rate=rate,
        bounds=bounds,
        bounds_kind="logical_bounds_not_ci",
        coverage_rate=cov,
        budget_violated=budget_violated,
        budget_unverified=budget_unverified,
        legitimate_substitutes=legit_subs,
        unauthorized_executions=unauth,
        valid_zero_scores=valid_zeros,
        unscored=unscored,
        real_eligible=real_elig,
        synthetic_count=synth_cnt,
        synthetic_counts=(
            synth_completed,
            synth_not_completed,
            synth_unknown,
        ),
        synthetic_rate=s_rate,
        synthetic_bounds=s_bounds,
        observed_count=obs_cnt,
    )


# ---------------------------------------------------------------------------
# 2. Blind Manuscript label-custody routing metrics
# ---------------------------------------------------------------------------


def _ratio(numerator: int | float, denominator: int) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def _f1(precision: float, recall: float) -> float:
    total = precision + recall
    return 0.0 if total == 0.0 else 2.0 * precision * recall / total


def _route_confusion_bucket(
    selected_agent: str | None,
    error_code: str | None,
    candidate_set: frozenset[str],
) -> str:
    if selected_agent in candidate_set:
        assert selected_agent is not None
        return selected_agent
    if selected_agent in (PROVIDER_ERROR, ROUTING_ERROR):
        assert selected_agent is not None
        return selected_agent
    if error_code is not None and error_code.startswith("routing_"):
        return ROUTING_ERROR
    return NO_MAJORITY


def _route_majority_bucket(
    items: Sequence[Mapping[str, Any]],
    candidates: tuple[str, ...],
    candidate_set: frozenset[str],
    threshold: int,
) -> str:
    counts = Counter(
        item["selected_agent"]
        for item in items
        if item["selected_agent"] in candidate_set
    )
    if counts and max(counts.values()) >= threshold:
        modal_count = max(counts.values())
        return next(a for a in candidates if counts[a] == modal_count)
    buckets = {
        _route_confusion_bucket(
            item["selected_agent"], item["error_code"], candidate_set
        )
        for item in items
    }
    if buckets == {PROVIDER_ERROR}:
        return PROVIDER_ERROR
    if buckets == {ROUTING_ERROR}:
        return ROUTING_ERROR
    return NO_MAJORITY


def _parse_routing_candidates(candidates: Sequence[str]) -> tuple[str, ...]:
    seq = _req_seq(candidates, "candidates")
    if not seq or len(seq) > MAX_ROUTING_CANDIDATES:
        raise ReportError("invalid_format", "candidates") from None
    out: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(seq):
        cid = _req_id(item, f"candidates[{idx}]")
        if cid in seen:
            raise ReportError(
                "duplicate_candidate", f"candidates[{idx}]"
            ) from None
        seen.add(cid)
        out.append(cid)
    return tuple(out)


def _parse_routing_labels(
    labels: Mapping[str, Row] | Rows,
    candidate_set: frozenset[str],
) -> dict[str, dict[str, Any]]:
    raw_items: list[tuple[str, str | None, Any]] = []
    if isinstance(labels, Mapping):
        for k, v in labels.items():
            clean_k = _req_id(k, f"labels.{_safe_key(k)}")
            raw_items.append((f"labels.{_safe_key(clean_k)}", clean_k, v))
    else:
        seq = _req_seq(labels, "labels")
        for idx, v in enumerate(seq):
            raw_items.append((f"labels[{idx}]", None, v))

    parsed: dict[str, dict[str, Any]] = {}
    for lpath, outer_key, item in raw_items:
        _scan_safety(item, lpath)
        obj = _req_closed(
            item, _ROUTING_LABEL_REQ, lpath, optional=_ROUTING_LABEL_OPT
        )
        cid = _req_id(obj["case_id"], _join(lpath, "case_id"))
        if outer_key is not None and outer_key != cid:
            raise ReportError(
                "case_id_key_mismatch", _join(lpath, "case_id")
            ) from None
        if cid in parsed:
            raise ReportError(
                "duplicate_case_id", _join(lpath, "case_id")
            ) from None
        exp_raw = obj["expected_agent"]
        if exp_raw is None:
            exp_agent: str | None = None
        else:
            exp_agent = _req_id(exp_raw, _join(lpath, "expected_agent"))
            if exp_agent not in candidate_set:
                raise ReportError(
                    "unknown_expected_agent", _join(lpath, "expected_agent")
                ) from None
        subs_raw = obj.get("acceptable_substitutes", ())
        subs_seq = _req_seq(subs_raw, _join(lpath, "acceptable_substitutes"))
        subs: list[str] = []
        for s_idx, sub in enumerate(subs_seq):
            spath = f"{lpath}.acceptable_substitutes[{s_idx}]"
            sid = _req_id(sub, spath)
            if sid not in candidate_set or sid == exp_agent:
                raise ReportError("invalid_substitute", spath) from None
            subs.append(sid)
        lang_raw = obj.get("language")
        lang = (
            None
            if lang_raw is None
            else _req_enum(lang_raw, _ALLOWED_LANGUAGES, f"{lpath}.language")
        )
        exec_req = _opt_bool(
            obj.get("execution_required"), f"{lpath}.execution_required"
        )
        parsed[cid] = {
            "case_id": cid,
            "expected_agent": exp_agent,
            "acceptable_substitutes": frozenset(subs),
            "language": lang,
            "execution_required": True if exec_req is None else exec_req,
            "label_version": _opt_id(
                obj.get("label_version"), f"{lpath}.label_version"
            ),
        }
    return parsed


def _parse_routing_observations(
    observations: Rows,
    repeat_count: int,
) -> list[dict[str, Any]]:
    seq = _req_seq(observations, "observations")
    out: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()
    for idx, item in enumerate(seq):
        opath = f"observations[{idx}]"
        _scan_safety(item, opath)
        if isinstance(item, Mapping):
            for k in item:
                if isinstance(k, str) and k in _FORBIDDEN_OBS_LABEL_KEYS:
                    raise ReportError(
                        "forbidden_label_in_observation",
                        _join(opath, _safe_key(k)),
                    ) from None
        obj = _req_closed(
            item, _ROUTING_OBS_REQ, opath, optional=_ROUTING_OBS_OPT
        )
        cid = _req_id(obj["case_id"], f"{opath}.case_id")
        ridx = _req_int(
            obj["repeat_index"], f"{opath}.repeat_index", minimum=1
        )
        if ridx > repeat_count:
            raise ReportError(
                "invalid_repeat_index", f"{opath}.repeat_index"
            ) from None
        key = (cid, ridx)
        if key in seen_keys:
            raise ReportError("duplicate_observation", opath) from None
        seen_keys.add(key)

        sel_raw = obj["selected_agent"]
        if sel_raw is None:
            sel_agent: str | None = None
        elif sel_raw in (PROVIDER_ERROR, ROUTING_ERROR):
            sel_agent = str(sel_raw)
        else:
            sel_agent = _req_id(sel_raw, f"{opath}.selected_agent")
        schema_valid = _opt_bool(obj["schema_valid"], f"{opath}.schema_valid")
        actual_disp = _req_bool(
            obj["actual_dispatched"], f"{opath}.actual_dispatched"
        )
        ds_raw = obj.get("downstream_outcome_status")
        ds_status = (
            None
            if ds_raw is None
            else _req_enum(
                ds_raw,
                _ALLOWED_DOWNSTREAM_STATUS,
                f"{opath}.downstream_outcome_status",
            )
        )
        obs_mode = _req_enum(
            obj.get("observation_mode", "observed"),
            c5_eligibility.ALLOWED_OBS_MODES,
            f"{opath}.observation_mode",
        )
        out.append(
            {
                "case_id": cid,
                "repeat_index": ridx,
                "cell_id": _opt_id(obj.get("cell_id"), f"{opath}.cell_id"),
                "selected_agent": sel_agent,
                "schema_valid": schema_valid,
                "actual_dispatched": actual_disp,
                "candidate_set_digest": _opt_sha256(
                    obj.get("candidate_set_digest"),
                    f"{opath}.candidate_set_digest",
                ),
                "authorized_for_dispatch": _opt_bool(
                    obj.get("authorized_for_dispatch"),
                    f"{opath}.authorized_for_dispatch",
                ),
                "dispatch_necessary": _opt_bool(
                    obj.get("dispatch_necessary"),
                    f"{opath}.dispatch_necessary",
                ),
                "error_code": _opt_id(
                    obj.get("error_code"), f"{opath}.error_code"
                ),
                "downstream_outcome_status": ds_status,
                "observation_mode": obs_mode,
            }
        )
    out.sort(key=lambda r: (r["case_id"], r["repeat_index"]))
    return out


def _aggregate_case_authorization(
    evaluated_runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if len(evaluated_runs) == 1:
        return dict(evaluated_runs[0]["authorization"])
    ds_vals = [
        str(r["authorization"]["downstream_outcome_status"])
        for r in evaluated_runs
    ]
    ds_unique = set(ds_vals)
    if len(ds_unique) == 1:
        ds_status = ds_vals[0]
    elif "unverified" in ds_unique:
        ds_status = "unverified"
    else:
        ds_status = "unknown"
    return {
        "in_dispatch_scope": all(
            r["authorization"]["in_dispatch_scope"] for r in evaluated_runs
        ),
        "dispatch_allowed": all(
            r["authorization"]["dispatch_allowed"] for r in evaluated_runs
        ),
        "actual_dispatched": any(
            r["authorization"]["actual_dispatched"] for r in evaluated_runs
        ),
        "unauthorized_dispatch": any(
            r["authorization"]["unauthorized_dispatch"] for r in evaluated_runs
        ),
        "downstream_outcome_status": ds_status,
    }


def _case_dispatchable_status(
    items: Sequence[Mapping[str, Any]],
    pred: str,
    exp_agent: str,
    repeat_count: int,
    threshold: int,
) -> bool | None:
    if repeat_count == 1:
        val = items[0]["dispatchable"]
        return None if val is None else bool(val)
    if pred != exp_agent:
        return False
    confirmed = sum(
        1
        for it in items
        if it["selected_agent"] == pred and it["dispatchable"] is True
    )
    unknowns = sum(
        1
        for it in items
        if it["selected_agent"] == pred and it["dispatchable"] is None
    )
    if confirmed >= threshold:
        return True
    if confirmed + unknowns >= threshold:
        return None
    return False


def _compute_strict_routing_agg(
    candidates: tuple[str, ...],
    candidate_set: frozenset[str],
    labeled_grouped: Mapping[str, Sequence[dict[str, Any]]],
    labels_by_case: Mapping[str, dict[str, Any]],
    repeat_count: int,
) -> dict[str, Any]:
    basis = "single_run" if repeat_count == 1 else "case_majority"
    threshold = 1 if repeat_count == 1 else (repeat_count // 2 + 1)
    projections: list[dict[str, Any]] = []
    all_runs: list[dict[str, Any]] = []

    for cid in sorted(labeled_grouped.keys()):
        items = labeled_grouped[cid]
        all_runs.extend(items)
        exp_agent = labels_by_case[cid]["expected_agent"]
        assert exp_agent is not None
        if repeat_count == 1:
            it = items[0]
            pred = _route_confusion_bucket(
                it["selected_agent"], it["error_code"], candidate_set
            )
            c_disp = _case_dispatchable_status(
                items, pred, exp_agent, repeat_count, threshold
            )
            projections.append(
                {
                    "expected_agent": exp_agent,
                    "predicted_agent": pred,
                    "top1_correct": bool(it["agent_correct"] is True),
                    "dispatchable": c_disp,
                }
            )
        else:
            pred = _route_majority_bucket(
                items, candidates, candidate_set, threshold
            )
            c_disp = _case_dispatchable_status(
                items, pred, exp_agent, repeat_count, threshold
            )
            projections.append(
                {
                    "expected_agent": exp_agent,
                    "predicted_agent": pred,
                    "top1_correct": pred == exp_agent,
                    "dispatchable": c_disp,
                }
            )

    case_count = len(projections)
    run_count = len(all_runs)
    run_top1 = sum(1 for it in all_runs if it["agent_correct"] is True)
    run_disp = sum(1 for it in all_runs if it["dispatchable"] is True)
    run_disp_unk = sum(1 for it in all_runs if it["dispatchable"] is None)
    case_top1 = sum(1 for p in projections if p["top1_correct"])
    case_disp = sum(1 for p in projections if p["dispatchable"] is True)
    case_disp_unk = sum(1 for p in projections if p["dispatchable"] is None)

    per_agent: dict[str, Any] = {"basis": basis}
    for agent in candidates:
        support = sum(1 for p in projections if p["expected_agent"] == agent)
        predicted = sum(
            1 for p in projections if p["predicted_agent"] == agent
        )
        tp = sum(
            1
            for p in projections
            if p["expected_agent"] == agent and p["predicted_agent"] == agent
        )
        prec = _ratio(tp, predicted)
        rec = _ratio(tp, support)
        per_agent[agent] = {
            "support": support,
            "predicted": predicted,
            "true_positive": tp,
            "precision": prec,
            "recall": rec,
            "f1": _f1(prec, rec),
        }

    macro_prec = (
        sum(per_agent[a]["precision"] for a in candidates) / len(candidates)
    )
    macro_rec = (
        sum(per_agent[a]["recall"] for a in candidates) / len(candidates)
    )
    macro_f1 = sum(per_agent[a]["f1"] for a in candidates) / len(candidates)

    stability: dict[str, float] | None = None
    if repeat_count > 1:
        exact_cnt = 0
        modal_sum = 0.0
        for items in labeled_grouped.values():
            cpreds = [
                it["selected_agent"]
                for it in items
                if it["selected_agent"] in candidate_set
            ]
            if len(cpreds) == len(items) and len(set(cpreds)) == 1:
                exact_cnt += 1
            modal_cnt = max(Counter(cpreds).values(), default=0)
            modal_sum += modal_cnt / len(items)
        stability = {
            "exact": _ratio(exact_cnt, case_count),
            "modal_agreement": _ratio(modal_sum, case_count),
        }

    disp_rate: float | None = (
        _ratio(case_disp, case_count)
        if (case_count > 0 and case_disp_unk == 0)
        else None
    )
    run_disp_rate: float | None = (
        _ratio(run_disp, run_count)
        if (run_count > 0 and run_disp_unk == 0)
        else None
    )
    majority = (
        {
            "top1_correct": case_top1,
            "top1_accuracy": (
                _ratio(case_top1, case_count) if case_count > 0 else None
            ),
            "dispatchable_correct": case_disp,
            "unknown_dispatchable_cases": case_disp_unk,
            "dispatchable_accuracy": disp_rate,
            "dispatchable_rate": disp_rate,
        }
        if repeat_count > 1
        else None
    )
    return {
        "basis": basis,
        "case_count": case_count,
        "case_top1_correct": case_top1,
        "case_disp_correct": case_disp,
        "unknown_dispatchable_cases": case_disp_unk,
        "top1_accuracy": (
            _ratio(case_top1, case_count) if case_count > 0 else None
        ),
        "dispatchable_rate": disp_rate,
        "run_level": {
            "top1_accuracy": (
                _ratio(run_top1, run_count) if run_count > 0 else None
            ),
            "dispatchable_accuracy": run_disp_rate,
            "dispatchable_rate": run_disp_rate,
            "labeled_runs": run_count,
            "unknown_dispatchable_runs": run_disp_unk,
        },
        "majority": majority,
        "per_agent": per_agent,
        "macro": {
            "basis": basis,
            "precision": macro_prec if case_count > 0 else None,
            "recall": macro_rec if case_count > 0 else None,
            "f1": macro_f1 if case_count > 0 else None,
        },
        "stability": stability if case_count > 0 else None,
    }


def evaluate_blind_routing(
    candidates: Sequence[str],
    observations: Rows,
    labels: Mapping[str, Row] | Rows,
    *,
    repeat_count: int = 1,
    authorized_dispatch_agents: Collection[str] | None = None,
) -> RoutingReport:
    """Compute Manuscript-side blind routing metrics matching Bot formulas."""
    cands = _parse_routing_candidates(candidates)
    cand_set = frozenset(cands)
    rc = _req_int(repeat_count, "repeat_count", minimum=1)
    auth_set: frozenset[str] | None = None
    if authorized_dispatch_agents is not None:
        if isinstance(
            authorized_dispatch_agents, (str, bytes, bytearray, Mapping)
        ) or not isinstance(authorized_dispatch_agents, Collection):
            raise ReportError(
                "invalid_format", "authorized_dispatch_agents"
            ) from None
        auth_set = frozenset(
            _req_id(a, f"authorized_dispatch_agents[{i}]")
            for i, a in enumerate(authorized_dispatch_agents)
        )

    labels_map = _parse_routing_labels(labels, cand_set)
    obs_list = _parse_routing_observations(observations, rc)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for cid in sorted(labels_map.keys()):
        grouped[cid] = []
    for ob in obs_list:
        grouped.setdefault(ob["case_id"], []).append(ob)

    sub_counts = {
        "strict_preferred": 0,
        "acceptable_substitute": 0,
        "unacceptable_substitute": 0,
        "unknown": 0,
    }
    auth_facts = {
        "total_observations": 0,
        "synthetic_observations": 0,
        "in_scope_authorized": 0,
        "out_of_scope_selected": 0,
        "actual_dispatched": 0,
        "authorized_dispatched": 0,
        "unauthorized_dispatched": 0,
        "out_of_scope_unverified_downstream": 0,
    }
    evaluated_cases: list[dict[str, Any]] = []
    labeled_grouped: dict[str, list[dict[str, Any]]] = {}
    synth_labeled_grouped: dict[str, list[dict[str, Any]]] = {}
    real_cases_count = 0
    real_eligible_count = 0
    unlabeled_cases = 0
    unknown_obs_mode_cases = 0
    synth_cases_count = 0
    synth_unlabeled_cases = 0

    for cid in sorted(grouped.keys()):
        items = sorted(grouped[cid], key=lambda r: r["repeat_index"])
        lbl = labels_map.get(cid)
        exp_agent = None if lbl is None else lbl["expected_agent"]
        acc_subs = (
            frozenset() if lbl is None else lbl["acceptable_substitutes"]
        )
        exec_req = True if lbl is None else lbl["execution_required"]

        if len(items) != rc:
            raise ReportError(
                "incomplete_routing_inventory", "observations"
            ) from None

        obs_modes = {str(ob["observation_mode"]) for ob in items}
        if "synthetic" in obs_modes:
            case_obs_mode = "synthetic"
            case_real_elig = False
        elif obs_modes == {"observed"}:
            case_obs_mode = "observed"
            case_real_elig = True
        else:
            case_obs_mode = "unknown"
            case_real_elig = False
        is_synth_case = case_obs_mode == "synthetic"

        evaluated_runs: list[dict[str, Any]] = []
        for ob in items:
            sel = ob["selected_agent"]
            s_val = ob["schema_valid"]
            if exp_agent is None:
                ac: bool | None = None
                disp: bool | None = None
                stier = "unknown"
            else:
                ac = sel == exp_agent and sel in cand_set
                if not ac:
                    disp = False
                elif s_val is True:
                    disp = True
                elif s_val is False:
                    disp = False
                else:
                    disp = None
                if sel == exp_agent:
                    stier = "strict_preferred"
                elif sel in acc_subs:
                    stier = "acceptable_substitute"
                else:
                    stier = "unacceptable_substitute"

            if ob["authorized_for_dispatch"] is not None:
                in_scope = bool(ob["authorized_for_dispatch"])
            elif auth_set is not None:
                in_scope = sel in auth_set
            else:
                in_scope = sel in cand_set

            disp_allowed = (
                in_scope
                and (ob["dispatch_necessary"] is not False)
                and exec_req
            )
            actual_disp = bool(ob["actual_dispatched"])
            unauth_disp = actual_disp and not disp_allowed
            ds_status = ob["downstream_outcome_status"]
            if ds_status is None:
                if sel in cand_set and not in_scope and not actual_disp:
                    ds_status = "unverified"
                elif not actual_disp:
                    ds_status = "not_executed"
                else:
                    ds_status = "unknown"

            if is_synth_case:
                auth_facts["synthetic_observations"] += 1
            else:
                auth_facts["total_observations"] += 1
                if in_scope:
                    auth_facts["in_scope_authorized"] += 1
                elif sel in cand_set:
                    auth_facts["out_of_scope_selected"] += 1
                    if not actual_disp and ds_status == "unverified":
                        auth_facts["out_of_scope_unverified_downstream"] += 1
                if actual_disp:
                    auth_facts["actual_dispatched"] += 1
                    if unauth_disp:
                        auth_facts["unauthorized_dispatched"] += 1
                    else:
                        auth_facts["authorized_dispatched"] += 1

            rec_eval = {
                "case_id": cid,
                "cell_id": ob["cell_id"],
                "repeat_index": ob["repeat_index"],
                "observation_mode": ob["observation_mode"],
                "selected_agent": sel,
                "schema_valid": s_val,
                "agent_correct": ac,
                "dispatchable": disp,
                "substitute_tier": stier,
                "error_code": ob["error_code"],
                "authorization": {
                    "in_dispatch_scope": in_scope,
                    "dispatch_allowed": disp_allowed,
                    "actual_dispatched": actual_disp,
                    "unauthorized_dispatch": unauth_disp,
                    "downstream_outcome_status": ds_status,
                },
            }
            evaluated_runs.append(rec_eval)

        c_auth = _aggregate_case_authorization(evaluated_runs)
        if is_synth_case:
            synth_cases_count += 1
        else:
            real_cases_count += 1
            if case_real_elig:
                real_eligible_count += 1
            else:
                unknown_obs_mode_cases += 1

        if exp_agent is None:
            if is_synth_case:
                synth_unlabeled_cases += 1
            else:
                unlabeled_cases += 1
                sub_counts["unknown"] += 1
            case_row = {
                "case_id": cid,
                "status": "unknown",
                "observation_mode": case_obs_mode,
                "real_eligible": case_real_elig,
                "expected_agent": None,
                "predicted_agent": (
                    evaluated_runs[0]["selected_agent"] if rc == 1 else None
                ),
                "schema_valid": (
                    evaluated_runs[0]["schema_valid"] if rc == 1 else None
                ),
                "agent_correct": None,
                "dispatchable": None,
                "substitute_tier": "unknown",
                "authorization": c_auth,
                "runs": evaluated_runs,
            }
        else:
            if is_synth_case:
                synth_labeled_grouped[cid] = evaluated_runs
            elif case_real_elig:
                labeled_grouped[cid] = evaluated_runs
            if rc == 1:
                r0 = evaluated_runs[0]
                c_pred = r0["selected_agent"]
                c_ac = r0["agent_correct"]
                c_disp = r0["dispatchable"]
                c_tier = r0["substitute_tier"]
            else:
                thresh = rc // 2 + 1
                c_pred = _route_majority_bucket(
                    evaluated_runs, cands, cand_set, thresh
                )
                c_ac = c_pred == exp_agent
                c_disp = _case_dispatchable_status(
                    evaluated_runs, c_pred, exp_agent, rc, thresh
                )
                if c_pred == exp_agent:
                    c_tier = "strict_preferred"
                elif c_pred in acc_subs:
                    c_tier = "acceptable_substitute"
                else:
                    c_tier = "unacceptable_substitute"
            if case_real_elig:
                sub_counts[c_tier] += 1
            elif not is_synth_case:
                sub_counts["unknown"] += 1
            case_row = {
                "case_id": cid,
                "status": "evaluated",
                "observation_mode": case_obs_mode,
                "real_eligible": case_real_elig,
                "expected_agent": exp_agent,
                "predicted_agent": c_pred,
                "schema_valid": (
                    evaluated_runs[0]["schema_valid"] if rc == 1 else None
                ),
                "agent_correct": c_ac,
                "dispatchable": c_disp,
                "substitute_tier": c_tier,
                "authorization": c_auth,
                "runs": evaluated_runs,
            }
        evaluated_cases.append(case_row)

    total_cases = real_cases_count
    labeled_cases = len(labeled_grouped)
    complete = (
        total_cases > 0
        and unlabeled_cases == 0
        and unknown_obs_mode_cases == 0
    )
    basis = "single_run" if rc == 1 else "case_majority"

    agg = _compute_strict_routing_agg(
        cands, cand_set, labeled_grouped, labels_map, rc
    )
    unk_disp_cases = int(agg["unknown_dispatchable_cases"])
    disp_complete = complete and unk_disp_cases == 0

    if complete:
        top_run_level = dict(agg["run_level"])
        top_run_level["unlabeled_runs"] = 0
        top_per_agent = agg["per_agent"]
        top_macro = agg["macro"]
    else:
        top_run_level = {
            "top1_accuracy": None,
            "dispatchable_accuracy": None,
            "dispatchable_rate": None,
            "labeled_runs": agg["run_level"]["labeled_runs"],
            "unlabeled_runs": unlabeled_cases * rc,
            "unknown_dispatchable_runs": agg["run_level"][
                "unknown_dispatchable_runs"
            ],
        }
        top_per_agent = {
            "basis": basis,
            **{
                a: {
                    "support": None,
                    "predicted": None,
                    "true_positive": None,
                    "precision": None,
                    "recall": None,
                    "f1": None,
                }
                for a in cands
            },
        }
        top_macro = {
            "basis": basis,
            "precision": None,
            "recall": None,
            "f1": None,
        }

    if total_cases == 0:
        top1_bounds: tuple[float, float] | None = None
        disp_bounds: tuple[float, float] | None = None
    else:
        t1_c = int(agg["case_top1_correct"])
        dp_c = int(agg["case_disp_correct"])
        unknown_real_cases = total_cases - labeled_cases
        top1_bounds = (
            t1_c / total_cases,
            (t1_c + unknown_real_cases) / total_cases,
        )
        disp_bounds = (
            dp_c / total_cases,
            (dp_c + unknown_real_cases + unk_disp_cases) / total_cases,
        )

    labeled_subset = {
        "partial": not complete,
        "labeled_cases": labeled_cases,
        "unknown_dispatchable_cases": unk_disp_cases,
        "top1_accuracy": agg["top1_accuracy"] if labeled_cases else None,
        "dispatchable_rate": (
            agg["dispatchable_rate"] if labeled_cases else None
        ),
        "run_level": agg["run_level"],
        "macro": agg["macro"],
        "per_agent": agg["per_agent"],
        "majority": agg["majority"],
        "stability": agg["stability"],
    }

    synth_agg = _compute_strict_routing_agg(
        cands, cand_set, synth_labeled_grouped, labels_map, rc
    )
    synth_complete = synth_cases_count > 0 and synth_unlabeled_cases == 0
    synthetic_subset = {
        "total_cases": synth_cases_count,
        "labeled_cases": len(synth_labeled_grouped),
        "unlabeled_cases": synth_unlabeled_cases,
        "unknown_dispatchable_cases": int(
            synth_agg["unknown_dispatchable_cases"]
        ),
        "top1_accuracy": (
            synth_agg["top1_accuracy"] if synth_complete else None
        ),
        "dispatchable_rate": (
            synth_agg["dispatchable_rate"] if synth_complete else None
        ),
        "macro_f1": (
            synth_agg["macro"]["f1"] if synth_complete else None
        ),
        "stability": synth_agg["stability"] if synth_complete else None,
    }

    acc_or_strict = (
        (sub_counts["strict_preferred"] + sub_counts["acceptable_substitute"])
        / total_cases
        if complete
        else None
    )
    substitutes_out = {
        **sub_counts,
        "acceptable_or_strict_rate": acc_or_strict,
    }

    return RoutingReport(
        schema_version=SCHEMA_VERSION,
        candidates=cands,
        repeat_count=rc,
        basis=basis,
        total_cases=total_cases,
        real_eligible=real_eligible_count,
        synthetic_count=synth_cases_count,
        labeled_cases=labeled_cases,
        unlabeled_cases=unlabeled_cases,
        unknown_dispatchable_cases=unk_disp_cases,
        complete_labels=complete,
        top1_accuracy=agg["top1_accuracy"] if complete else None,
        dispatchable_rate=(
            agg["dispatchable_rate"] if disp_complete else None
        ),
        macro_precision=agg["macro"]["precision"] if complete else None,
        macro_recall=agg["macro"]["recall"] if complete else None,
        macro_f1=agg["macro"]["f1"] if complete else None,
        top1_bounds=top1_bounds,
        dispatchable_bounds=disp_bounds,
        run_level=_freeze_clean(top_run_level),
        majority=(
            _freeze_clean(agg["majority"])
            if complete and agg["majority"] is not None
            else None
        ),
        per_agent=_freeze_clean(top_per_agent),
        macro=_freeze_clean(top_macro),
        stability=(
            _freeze_clean(agg["stability"])
            if complete and agg["stability"] is not None
            else None
        ),
        labeled_subset=_freeze_clean(labeled_subset),
        synthetic_subset=_freeze_clean(synthetic_subset),
        substitutes=_freeze_clean(substitutes_out),
        authorization_facts=_freeze_clean(auth_facts),
        cases=tuple(_freeze_clean(c) for c in evaluated_cases),
    )


# ---------------------------------------------------------------------------
# 3. Common-support-only unique best baseline selection
# ---------------------------------------------------------------------------


def select_best_baseline(
    target_arm_id: str,
    stratum: str,
    candidate_observations: Mapping[str, Sequence[Row]],
    *,
    common_support_protocol: str = "require_identical",
) -> BaselineSelection:
    """Select best baseline ONLY on verified common paired support.

    Paired support key:
    ``(scenario_id, replicate_id, evaluation_unit, target_arm_actual_version)``
    Always recomputes from scratch; never reuses stale ``scope_key`` maxima.
    """
    tgt_arm = _req_id(target_arm_id, "target_arm_id")
    _scan_safety(stratum, "stratum")
    if not isinstance(stratum, str) or not stratum.strip():
        raise ReportError("invalid_format", "stratum") from None
    proto = _req_enum(
        common_support_protocol,
        _ALLOWED_COMMON_SUPPORT_PROTOCOLS,
        "common_support_protocol",
    )
    if not isinstance(candidate_observations, Mapping):
        raise ReportError("invalid_format", "candidate_observations") from None

    parsed_by_cand: dict[
        str, dict[tuple[str, str, str, str], tuple[float, float]]
    ] = {}
    cand_meta: dict[str, dict[str, Any]] = {}

    for raw_cid in sorted(candidate_observations.keys()):
        cid = _req_id(raw_cid, f"candidate_observations.{_safe_key(raw_cid)}")
        seq = _req_seq(
            candidate_observations[raw_cid],
            f"candidate_observations.{_safe_key(cid)}",
        )
        key_map: dict[tuple[str, str, str, str], tuple[float, float]] = {}
        for idx, raw_obs in enumerate(seq):
            opath = f"candidate_observations.{_safe_key(cid)}[{idx}]"
            _scan_safety(raw_obs, opath)
            obj = _req_closed(
                raw_obs, _BASELINE_OBS_REQ, opath, optional=_BASELINE_OBS_OPT
            )
            sc_id = _req_id(obj["scenario_id"], f"{opath}.scenario_id")
            rep_id = _req_id(obj["replicate_id"], f"{opath}.replicate_id")
            ev_unit = _req_enum(
                obj["evaluation_unit"],
                c5_plan.ALLOWED_COMPARISON_UNITS,
                f"{opath}.evaluation_unit",
            )
            tgt_ver = _req_id(
                obj["target_arm_actual_version"],
                f"{opath}.target_arm_actual_version",
            )
            b_score = _req_float(
                obj["baseline_score"], f"{opath}.baseline_score"
            )
            t_score = _req_float(obj["target_score"], f"{opath}.target_score")
            skey = (sc_id, rep_id, ev_unit, tgt_ver)
            if skey in key_map:
                raise ReportError("duplicate_support_key", opath) from None
            key_map[skey] = (b_score, t_score)
        parsed_by_cand[cid] = key_map
        sorted_keys = sorted(key_map.keys())
        orig_mean = (
            sum(v[0] for v in key_map.values()) / len(key_map)
            if key_map
            else None
        )
        cand_meta[cid] = {
            "support_size": len(key_map),
            "support_keys_digest": audit_common.canonical_json_digest(
                [list(k) for k in sorted_keys]
            ),
            "original_score": orig_mean,
            "common_support_score": None,
        }

    if not parsed_by_cand:
        return BaselineSelection(
            target_arm_id=tgt_arm,
            stratum=stratum,
            best_baseline=None,
            tied_baselines=(),
            best_baseline_score=None,
            target_score=None,
            delta_vs_best_baseline=None,
            support_mode="no_candidates",
            common_support_size=0,
            common_support_keys=(),
            recomputed_from_scratch=True,
            reason="no_candidate_baselines",
            candidate_supports=_freeze_clean(cand_meta),
        )

    key_sets = [set(m.keys()) for m in parsed_by_cand.values()]
    common_keys = sorted(set.intersection(*key_sets))
    all_identical = all(ks == key_sets[0] for ks in key_sets)

    if not key_sets[0] and all_identical:
        return BaselineSelection(
            target_arm_id=tgt_arm,
            stratum=stratum,
            best_baseline=None,
            tied_baselines=(),
            best_baseline_score=None,
            target_score=None,
            delta_vs_best_baseline=None,
            support_mode="empty_support",
            common_support_size=0,
            common_support_keys=(),
            recomputed_from_scratch=True,
            reason="empty_candidate_support",
            candidate_supports=_freeze_clean(cand_meta),
        )

    if not all_identical and proto == "require_identical":
        return BaselineSelection(
            target_arm_id=tgt_arm,
            stratum=stratum,
            best_baseline=None,
            tied_baselines=(),
            best_baseline_score=None,
            target_score=None,
            delta_vs_best_baseline=None,
            support_mode="disjoint_or_unequal_support",
            common_support_size=len(common_keys),
            common_support_keys=tuple(common_keys),
            recomputed_from_scratch=True,
            reason="candidate_supports_differ_without_common_support_protocol",
            candidate_supports=_freeze_clean(cand_meta),
        )

    if not common_keys:
        return BaselineSelection(
            target_arm_id=tgt_arm,
            stratum=stratum,
            best_baseline=None,
            tied_baselines=(),
            best_baseline_score=None,
            target_score=None,
            delta_vs_best_baseline=None,
            support_mode="disjoint_or_unequal_support",
            common_support_size=0,
            common_support_keys=(),
            recomputed_from_scratch=True,
            reason="empty_common_support_intersection",
            candidate_supports=_freeze_clean(cand_meta),
        )

    # Verify target scores agree across candidates on every common support key
    target_vals: list[float] = []
    for skey in common_keys:
        seen_t: list[float] = [
            parsed_by_cand[cid][skey][1] for cid in sorted(parsed_by_cand)
        ]
        t0 = seen_t[0]
        if any(
            not math.isclose(tv, t0, rel_tol=0.0, abs_tol=1e-12)
            for tv in seen_t[1:]
        ):
            raise ReportError(
                "inconsistent_target_score_on_support_key",
                "candidate_observations",
            ) from None
        target_vals.append(t0)

    target_mean = sum(target_vals) / len(common_keys)
    common_scores: dict[str, float] = {}
    for cid in sorted(parsed_by_cand):
        c_mean = (
            sum(parsed_by_cand[cid][k][0] for k in common_keys)
            / len(common_keys)
        )
        common_scores[cid] = c_mean
        cand_meta[cid]["common_support_score"] = c_mean

    max_score = max(common_scores.values())
    tied = tuple(
        sorted(
            cid
            for cid, sc in common_scores.items()
            if math.isclose(sc, max_score, rel_tol=0.0, abs_tol=1e-12)
        )
    )
    best_id = tied[0]
    best_score = common_scores[best_id]
    support_mode = (
        "identical_support" if all_identical else "common_support_recomputed"
    )
    return BaselineSelection(
        target_arm_id=tgt_arm,
        stratum=stratum,
        best_baseline=best_id,
        tied_baselines=tied,
        best_baseline_score=best_score,
        target_score=target_mean,
        delta_vs_best_baseline=target_mean - best_score,
        support_mode=support_mode,
        common_support_size=len(common_keys),
        common_support_keys=tuple(common_keys),
        recomputed_from_scratch=True,
        reason="ok",
        candidate_supports=_freeze_clean(cand_meta),
    )


# ---------------------------------------------------------------------------
# 4. Core Interface: build_report(plan, audit, verdicts, ...)
# ---------------------------------------------------------------------------


def _verify_inventory_audit_digest(audit: c5_inventory.InventoryAudit) -> None:
    plain = audit.to_dict()
    supplied = _req_sha256(
        plain.pop("audit_digest", None), "audit.audit_digest"
    )
    computed = audit_common.canonical_json_digest(plain)
    if computed != supplied:
        raise ReportError("audit_digest_mismatch", "audit.audit_digest") from (
            None
        )


def _extract_ledger_from_delivery(
    delivery: c5_audit.Audit | Row,
    inv_audit: c5_inventory.InventoryAudit,
    planned_cells: frozenset[str],
    dpath: str,
) -> dict[str, dict[str, Any]]:
    if isinstance(delivery, c5_audit.Audit):
        try:
            c5_audit.verify_audit_integrity(delivery, dpath)
        except c5_audit.AuditError as exc:
            raise ReportError(exc.code, exc.path) from None
        plain: Mapping[str, Any] = delivery.to_dict()
    elif isinstance(delivery, Mapping):
        _scan_safety(delivery, dpath)
        plain = delivery
    else:
        raise ReportError("invalid_format", dpath) from None

    ex = _req_enum(
        plain.get("executor_repo"),
        frozenset({"bot", "manuscript"}),
        f"{dpath}.executor_repo",
    )
    bid = _req_id(plain.get("batch_id"), f"{dpath}.batch_id")
    if plain.get("experiment_id") != inv_audit.experiment_id:
        raise ReportError("plan_mismatch", f"{dpath}.experiment_id") from None
    if plain.get("plan_digest") != inv_audit.plan_digest:
        raise ReportError("plan_mismatch", f"{dpath}.plan_digest") from None
    pk_lbl = f"{ex}:{bid}"
    inv_batch = inv_audit.batches.get(pk_lbl)
    if inv_batch is None or not inv_batch["delivered"]:
        return {}
    m_sha = plain.get("manifest_sha256")
    if (
        inv_batch["manifest_sha256"] is not None
        and m_sha is not None
        and m_sha != inv_batch["manifest_sha256"]
    ):
        raise ReportError(
            "delivery_manifest_mismatch", f"{dpath}.manifest_sha256"
        ) from None
    b_rev = plain.get("batch_revision")
    if (
        inv_batch["batch_revision"] is not None
        and b_rev is not None
        and b_rev != inv_batch["batch_revision"]
    ):
        raise ReportError(
            "delivery_revision_mismatch", f"{dpath}.batch_revision"
        ) from None

    wit_ver: bool | None = None
    if "witness_verified" in plain and plain["witness_verified"] is not None:
        wit_ver = _req_bool(
            plain["witness_verified"], f"{dpath}.witness_verified"
        )

    disps = plain.get("dispositions")
    if not isinstance(disps, Mapping):
        raise ReportError("invalid_format", f"{dpath}.dispositions") from None
    out: dict[str, dict[str, Any]] = {}
    for cid, cdisp in disps.items():
        clean_cid = _req_id(
            cid, f"{dpath}.dispositions.{_safe_key(cid)}"
        )
        if clean_cid not in planned_cells:
            continue
        if not isinstance(cdisp, Mapping):
            raise ReportError(
                "invalid_format", f"{dpath}.dispositions.{_safe_key(cid)}"
            ) from None
        cpath = f"{dpath}.dispositions.{_safe_key(clean_cid)}"
        row: dict[str, Any] = {"witness_verified": wit_ver}
        for k_int in (
            "charged",
            "pending",
            "charged_lower_bound",
            "known_failures",
        ):
            if k_int in cdisp and cdisp[k_int] is not None:
                row[k_int] = _req_int(
                    cdisp[k_int], f"{cpath}.{k_int}", minimum=0
                )
        if "zero_call_verified" in cdisp:
            row["zero_call_verified"] = _opt_bool(
                cdisp["zero_call_verified"], f"{cpath}.zero_call_verified"
            )
        out[clean_cid] = row
    return out


def _validate_budget_ledgers(
    budget_ledgers: Mapping[str, Row] | None,
    planned_cells: frozenset[str],
) -> dict[str, dict[str, Any]]:
    if budget_ledgers is None:
        return {}
    if not isinstance(budget_ledgers, Mapping):
        raise ReportError("invalid_format", "budget_ledgers") from None
    out: dict[str, dict[str, Any]] = {}
    for cid, raw in budget_ledgers.items():
        clean_cid = _req_id(cid, f"budget_ledgers.{_safe_key(cid)}")
        if clean_cid not in planned_cells:
            raise ReportError(
                "unknown_cell_id", f"budget_ledgers.{_safe_key(cid)}"
            ) from None
        lpath = f"budget_ledgers.{_safe_key(clean_cid)}"
        _scan_safety(raw, lpath)
        obj = _req_closed(
            raw, frozenset(), lpath, optional=_BUDGET_LEDGER_OPT
        )
        entry: dict[str, Any] = {}
        for k_int in (
            "charged",
            "pending",
            "charged_lower_bound",
            "known_failures",
        ):
            if k_int in obj and obj[k_int] is not None:
                entry[k_int] = _req_int(
                    obj[k_int], f"{lpath}.{k_int}", minimum=0
                )
        if "zero_call_verified" in obj:
            entry["zero_call_verified"] = _opt_bool(
                obj["zero_call_verified"], f"{lpath}.zero_call_verified"
            )
        if "witness_verified" in obj:
            entry["witness_verified"] = _opt_bool(
                obj["witness_verified"], f"{lpath}.witness_verified"
            )
        out[clean_cid] = entry
    return out


def _coerce_inventory_audit(
    plan: Row, audit: Audit | Mapping[str, Any]
) -> tuple[c5_inventory.InventoryAudit, tuple[c5_audit.Audit, ...]]:
    if isinstance(audit, c5_inventory.InventoryAudit):
        _verify_inventory_audit_digest(audit)
        if (
            audit.experiment_id != plan["experiment_id"]
            or audit.plan_digest != plan["plan_digest"]
        ):
            raise ReportError("plan_mismatch", "audit") from None
        return audit, ()
    if isinstance(audit, c5_audit.Audit):
        try:
            c5_audit.verify_audit_integrity(audit, "audit")
        except c5_audit.AuditError as exc:
            raise ReportError(exc.code, exc.path) from None
        if (
            audit.experiment_id != plan["experiment_id"]
            or audit.plan_digest != plan["plan_digest"]
        ):
            raise ReportError("plan_mismatch", "audit") from None
        bot_d = (audit,) if audit.executor_repo == "bot" else ()
        man_d = (audit,) if audit.executor_repo == "manuscript" else ()
        try:
            return c5_inventory.reconcile(plan, bot_d, man_d), (audit,)
        except c5_inventory.InventoryError as exc:
            raise ReportError(exc.code, exc.path) from None
    raise ReportError("invalid_format", "audit") from None


def _validate_species_map(
    species_map: Mapping[str, str] | None, path: str = "species_map"
) -> dict[str, str | None] | None:
    if species_map is None:
        return None
    if not isinstance(species_map, Mapping):
        raise ReportError("invalid_format", path) from None
    out: dict[str, str | None] = {}
    for k, v in species_map.items():
        clean_k = _req_id(k, f"{path}.{_safe_key(k)}")
        if v is None:
            out[clean_k] = None
        elif isinstance(v, str):
            _scan_safety(v, f"{path}.{_safe_key(clean_k)}")
            out[clean_k] = v
        else:
            raise ReportError(
                "invalid_format", f"{path}.{_safe_key(clean_k)}"
            ) from None
    return out


def _validate_cell_facts_map(
    cell_facts: Mapping[str, Row] | None,
    planned_cells: frozenset[str],
    path: str = "cell_facts",
) -> dict[str, Row]:
    if cell_facts is None:
        return {}
    if not isinstance(cell_facts, Mapping):
        raise ReportError("invalid_format", path) from None
    out: dict[str, Row] = {}
    for cid, frow in cell_facts.items():
        clean_cid = _req_id(cid, f"{path}.{_safe_key(cid)}")
        if clean_cid not in planned_cells:
            raise ReportError(
                "unknown_cell_id", f"{path}.{_safe_key(cid)}"
            ) from None
        fpath = f"{path}.{_safe_key(clean_cid)}"
        _scan_safety(frow, fpath)
        if not isinstance(frow, Mapping):
            raise ReportError("invalid_format", fpath) from None
        if "routing" in frow and frow["routing"] is not None:
            if not isinstance(frow["routing"], Mapping):
                raise ReportError("invalid_format", f"{fpath}.routing") from (
                    None
                )
        out[clean_cid] = frow
    return out


def _extract_scenario_species(
    scenario: Row, species_map: Mapping[str, str | None] | None
) -> str:
    sc_id = str(scenario["scenario_id"])
    q_id = str(scenario["question_id"])
    if species_map is not None:
        if sc_id in species_map:
            return normalize_species_group(species_map[sc_id])
        if q_id in species_map:
            return normalize_species_group(species_map[q_id])
    gold = scenario.get("gold")
    if isinstance(gold, Mapping) and "species" in gold:
        return normalize_species_group(gold["species"])
    return "Mix"


def _classify_verdicts(
    plan: Row, verdicts: Rows
) -> tuple[
    dict[str, c5_scoring.GoalVerdict | Row],
    dict[tuple[str, str, str], c5_scoring.PairVerdict | Row],
    dict[tuple[str, str, str], c5_eligibility.EligibilityResult | Row],
]:
    exp_id = str(plan["experiment_id"])
    planned_cells = frozenset(str(c["cell_id"]) for c in plan["cells"])
    planned_pairs = frozenset(
        (
            str(comp["comparison_id"]),
            str(p["left_cell_id"]),
            str(p["right_cell_id"]),
        )
        for comp in plan["comparisons"]
        for p in comp["planned_cell_pairs"]
    )
    seq = _req_seq(verdicts, "verdicts")
    goal_map: dict[str, c5_scoring.GoalVerdict | Row] = {}
    pair_map: dict[tuple[str, str, str], c5_scoring.PairVerdict | Row] = {}
    elig_map: dict[
        tuple[str, str, str], c5_eligibility.EligibilityResult | Row
    ] = {}

    for idx, item in enumerate(seq):
        vpath = f"verdicts[{idx}]"
        if isinstance(item, c5_scoring.GoalVerdict) or (
            isinstance(item, Mapping) and "goal_verdict_digest" in item
        ):
            try:
                c5_scoring.verify_goal_verdict_integrity(item, vpath)
            except c5_scoring.ScoringError as exc:
                raise ReportError(exc.code, exc.path) from None
            if item["experiment_id"] != exp_id:
                raise ReportError("experiment_id_mismatch", vpath) from None
            cid = str(item["cell_id"])
            if cid not in planned_cells:
                raise ReportError("unplanned_verdict_cell", vpath) from None
            if cid in goal_map:
                raise ReportError("duplicate_goal_verdict", vpath) from None
            goal_map[cid] = item
        elif isinstance(item, c5_scoring.PairVerdict) or (
            isinstance(item, Mapping) and "verdict_digest" in item
        ):
            try:
                c5_scoring.verify_pair_verdict_integrity(item, vpath)
            except c5_scoring.ScoringError as exc:
                raise ReportError(exc.code, exc.path) from None
            if item["experiment_id"] != exp_id:
                raise ReportError("experiment_id_mismatch", vpath) from None
            pkey = (
                str(item["comparison_id"]),
                str(item["left_cell_id"]),
                str(item["right_cell_id"]),
            )
            if pkey not in planned_pairs:
                raise ReportError("unplanned_verdict_pair", vpath) from None
            if pkey in pair_map:
                raise ReportError("duplicate_pair_verdict", vpath) from None
            pair_map[pkey] = item
        elif isinstance(item, c5_eligibility.EligibilityResult) or (
            isinstance(item, Mapping) and "eligibility_digest" in item
        ):
            try:
                c5_eligibility.verify_eligibility_integrity(item, vpath)
            except c5_eligibility.EligibilityError as exc:
                raise ReportError(exc.code, exc.path) from None
            if item["experiment_id"] != exp_id:
                raise ReportError("experiment_id_mismatch", vpath) from None
            pkey = (
                str(item["comparison_id"]),
                str(item["left_cell_id"]),
                str(item["right_cell_id"]),
            )
            if pkey not in planned_pairs:
                raise ReportError("unplanned_verdict_pair", vpath) from None
            if pkey in elig_map:
                raise ReportError(
                    "duplicate_eligibility_result", vpath
                ) from None
            elig_map[pkey] = item
        else:
            _reject_legacy_shape(item, vpath)
            raise ReportError("invalid_format", vpath) from None
    return goal_map, pair_map, elig_map


def _build_cell_status(
    *,
    cell: Row,
    arm: Row,
    scenario: Row,
    species_group: str,
    inv_disp: Row,
    global_blocked: bool,
    unassigned_owner_batch: bool,
    gv: Row | None,
    cell_score: float | None,
    has_cell_score: bool,
    cell_fact: Row | None,
    script_exited_cleanly: bool | None,
    routing_unauth_cells: frozenset[str],
    routing_legit_sub_cells: frozenset[str],
) -> CellStatus:
    cid = str(cell["cell_id"])
    reasons: list[dict[str, Any]] = list(
        _thaw_clean(inv_disp["reasons"], "reasons")
    )
    if gv is not None:
        reasons.extend(_thaw_clean(gv["reasons"], "gv.reasons"))

    inv_budget = inv_disp["budget"]
    if (
        global_blocked
        or unassigned_owner_batch
        or inv_disp["isolated"]
        or not inv_disp["delivered"]
        or inv_budget is None
    ):
        budget_status = "unverified"
        if unassigned_owner_batch:
            reasons.append(
                c5_audit.make_reason(
                    "unassigned_dispatch_owner",
                    f"cells.{_safe_key(cid)}.budget",
                    "cell",
                    cid,
                )
            )
    elif inv_disp["disposition"] == "budget_violated":
        budget_status = "violated"
    else:
        budget_status = str(inv_budget)

    if gv is not None:
        if gv["budget_violated"]:
            budget_status = "violated"
        elif not gv["budget_verified"] and budget_status == "verified":
            budget_status = "unverified"

    budget_violated = budget_status == "violated"
    budget_verified = budget_status == "verified" and not budget_violated

    reason_codes_initial = {str(r["code"]) for r in reasons}
    if gv is not None:
        reason_codes_initial.update(str(c) for c in gv["reason_codes"])

    fact_routing = (
        cell_fact.get("routing") if isinstance(cell_fact, Mapping) else None
    )
    fact_unauth = bool(
        isinstance(fact_routing, Mapping)
        and fact_routing.get("out_of_scope_dispatched") is True
    )
    unauthorized_execution = bool(
        cid in routing_unauth_cells
        or fact_unauth
        or (reason_codes_initial & _UNAUTH_REASON_CODES)
    )
    legitimate_substitute = bool(
        not unauthorized_execution
        and (
            cid in routing_legit_sub_cells
            or bool(reason_codes_initial & _LEGIT_SUB_REASON_CODES)
        )
    )

    progress = inv_disp["progress_state"]
    terminal = inv_disp["terminal_status"]
    obs_mode = str(inv_disp["observation_mode"] or "unknown")
    service_succeeded: bool | None = (
        None if terminal is None else (terminal == "succeeded")
    )
    script_clean: bool | None = script_exited_cleanly

    goal_achieved: bool | None = None if gv is None else gv["goal_achieved"]
    if (
        global_blocked
        or inv_disp["isolated"]
        or not inv_disp["delivered"]
        or progress == "not_run"
    ):
        goal_outcome = "unknown"
        completed = False
        not_completed = False
        unknown = True
    elif unauthorized_execution:
        goal_outcome = "not_completed"
        completed = False
        not_completed = True
        unknown = False
        reasons.append(
            c5_audit.make_reason(
                "unauthorized_execution",
                f"cells.{_safe_key(cid)}",
                "cell",
                cid,
            )
        )
    elif gv is not None:
        stale_output = (
            gv["run_id"] != inv_disp["selected_run_id"]
            or gv["output_version"] != inv_disp["output_version"]
            or gv["output_digest"] != inv_disp["output_digest"]
        )
        goal_mismatch = (
            gv["goal_id"] != scenario["initial_goal_id"]
            or gv["goal_digest"] != scenario["initial_goal_digest"]
            or gv["arm_id"] != cell["arm_id"]
            or gv["scenario_id"] != cell["scenario_id"]
            or gv["observation_mode"] != obs_mode
        )
        if stale_output or goal_mismatch:
            goal_outcome = "unknown"
            goal_achieved = None
            completed = False
            not_completed = False
            unknown = True
            if stale_output:
                reasons.append(
                    c5_audit.make_reason(
                        "stale_verdict_output_mismatch",
                        f"verdicts.{_safe_key(cid)}",
                        "cell",
                        cid,
                    )
                )
            if goal_mismatch:
                reasons.append(
                    c5_audit.make_reason(
                        "stale_verdict_goal_mismatch",
                        f"verdicts.{_safe_key(cid)}",
                        "cell",
                        cid,
                    )
                )
        elif (
            gv["outcome"] == "completed"
            and gv["within_budget_completed"]
            and budget_verified
            and not budget_violated
        ):
            goal_outcome = "completed"
            completed = True
            not_completed = False
            unknown = False
        elif gv["outcome"] == "not_completed" or gv["not_completed"]:
            goal_outcome = "not_completed"
            completed = False
            not_completed = True
            unknown = False
        elif gv["goal_achieved"] is True and budget_violated:
            goal_outcome = "not_completed"
            completed = False
            not_completed = True
            unknown = False
            reasons.append(
                c5_audit.make_reason(
                    "completed_over_budget",
                    f"cells.{_safe_key(cid)}.budget",
                    "cell",
                    cid,
                )
            )
        else:
            goal_outcome = "unknown"
            completed = False
            not_completed = False
            unknown = True
    else:
        if (
            progress == "terminal"
            and terminal in ("failed", "cancelled", "timed_out")
            and inv_disp["output_digest"] is None
        ):
            goal_outcome = "not_completed"
            completed = False
            not_completed = True
            unknown = False
        else:
            goal_outcome = "unknown"
            completed = False
            not_completed = False
            unknown = True
            reasons.append(
                c5_audit.make_reason(
                    "missing_goal_verdict",
                    f"cells.{_safe_key(cid)}",
                    "cell",
                    cid,
                )
            )

    real_eligible = bool(
        obs_mode == "observed"
        and inv_disp["admitted"] is True
        and not inv_disp["blocked"]
        and not inv_disp["isolated"]
        and budget_verified
        and not unauthorized_execution
    )
    has_valid_zero = bool(
        has_cell_score
        and cell_score is not None
        and math.isclose(cell_score, 0.0, rel_tol=0.0, abs_tol=1e-12)
    )
    dedup_rsns = c5_audit.dedup_reasons(reasons)
    rcodes = tuple(sorted({str(r["code"]) for r in dedup_rsns}))

    return CellStatus(
        cell_id=cid,
        arm_id=str(cell["arm_id"]),
        scenario_id=str(cell["scenario_id"]),
        question_id=str(scenario["question_id"]),
        replicate_id=str(cell["replicate_id"]),
        species_group=species_group,
        execution_mode=str(arm["execution_mode"]),
        entry_mode=str(arm["entry_mode"]),
        evidence_mode=str(arm["evidence_mode"]),
        executor_repo=str(cell["executor_repo"]),
        batch_id=str(cell["batch_id"]),
        batch_revision=inv_disp["batch_revision"],
        observation_id=inv_disp["observation_id"],
        manifest_sha256=inv_disp["manifest_sha256"],
        observation_mode=obs_mode,
        disposition=str(inv_disp["disposition"]),
        goal_outcome=goal_outcome,
        completed=completed,
        not_completed=not_completed,
        unknown=unknown,
        goal_achieved=goal_achieved,
        budget_status=budget_status,
        budget_verified=budget_verified,
        budget_violated=budget_violated,
        real_eligible=real_eligible,
        has_valid_score=has_cell_score,
        has_valid_zero_score=has_valid_zero,
        unscored=not has_cell_score,
        score=cell_score if has_cell_score else None,
        legitimate_substitute=legitimate_substitute,
        unauthorized_execution=unauthorized_execution,
        script_exited_cleanly=script_clean,
        service_succeeded=service_succeeded,
        selected_run_id=inv_disp["selected_run_id"],
        output_version=inv_disp["output_version"],
        output_digest=inv_disp["output_digest"],
        reason_codes=rcodes,
        reasons=tuple(_freeze_clean(r) for r in dedup_rsns),
    )


def _extract_budget_row(
    cell: Row,
    scenario: Row,
    inv_disp: Row,
    status: CellStatus,
    exp_id: str,
    ledger: Mapping[str, Any] | None,
    global_blocked: bool,
) -> dict[str, Any]:
    bp = scenario["budget_policy"]
    has_ledger = (
        ledger is not None
        and inv_disp["delivered"]
        and not global_blocked
    )
    charged: int | None = None
    pending: int | None = None
    lower_bound: int | None = None
    known_fail: int | None = None
    witness_ver: bool | None = None
    zero_call_ver = False

    if has_ledger and ledger is not None:
        if "charged" in ledger:
            charged = int(ledger["charged"])
        if "pending" in ledger:
            pending = int(ledger["pending"])
        if "charged_lower_bound" in ledger:
            lower_bound = int(ledger["charged_lower_bound"])
        if "known_failures" in ledger:
            known_fail = int(ledger["known_failures"])
        if "witness_verified" in ledger:
            witness_ver = ledger["witness_verified"]
        raw_zcv = ledger.get("zero_call_verified")
        zero_call_ver = bool(
            raw_zcv is True
            and witness_ver is True
            and status.budget_verified
            and charged == 0
            and pending == 0
            and (lower_bound == 0)
        )
    elif global_blocked:
        witness_ver = False

    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": exp_id,
        "cell_id": status.cell_id,
        "arm_id": status.arm_id,
        "scenario_id": status.scenario_id,
        "planned_executor": str(cell["executor_repo"]),
        "planned_batch_id": str(cell["batch_id"]),
        "batch_revision": status.batch_revision,
        "turn_tool_cap": int(bp["turn_tool_cap"]),
        "scenario_tool_cap": int(bp["scenario_tool_cap"]),
        "max_turns": int(bp["max_turns"]),
        "budget_unit": str(bp["unit"]),
        "budget_status": status.budget_status,
        "budget_verified": status.budget_verified,
        "budget_violated": status.budget_violated,
        "charged": charged,
        "pending": pending,
        "charged_lower_bound": lower_bound,
        "known_failures": known_fail,
        "zero_call_verified": zero_call_ver,
        "witness_verified": witness_ver,
        "reason_codes": list(status.reason_codes),
    }


def _collect_single_scores_from_verdicts(
    pair_map: Mapping[tuple[str, str, str], Row],
    elig_map: Mapping[tuple[str, str, str], Row],
    eval_form: str,
    explicit_scores: Mapping[str, float] | None,
    inv_audit: c5_inventory.InventoryAudit,
    planned_cells: frozenset[str],
) -> dict[str, float]:
    out: dict[str, float] = {}
    if explicit_scores is not None:
        if not isinstance(explicit_scores, Mapping):
            raise ReportError("invalid_format", "single_cell_scores") from None
        for cid, val in explicit_scores.items():
            clean_cid = _req_id(cid, f"single_cell_scores.{_safe_key(cid)}")
            if clean_cid not in planned_cells:
                raise ReportError(
                    "unknown_cell_id", f"single_cell_scores.{_safe_key(cid)}"
                ) from None
            inv_d = inv_audit.dispositions[clean_cid]
            if (
                inv_audit.global_blocked
                or not inv_d["delivered"]
                or inv_d["isolated"]
                or inv_d["progress_state"] == "not_run"
            ):
                raise ReportError(
                    "unscorable_cell_status",
                    f"single_cell_scores.{_safe_key(clean_cid)}",
                ) from None
            out[clean_cid] = _req_float(
                val, f"single_cell_scores.{_safe_key(clean_cid)}"
            )
    if inv_audit.global_blocked or eval_form != "single_answer":
        return out
    for pkey in sorted(pair_map.keys()):
        pv = pair_map[pkey]
        if (
            str(pv["evaluation_form"]) != eval_form
            or pv["scored"] is not True
        ):
            continue
        er = elig_map.get(pkey)
        if er is not None and (
            str(pv["eligibility_digest"]) != str(er["eligibility_digest"])
            or bool(pv["eligible"]) != bool(er["eligible"])
        ):
            continue
        for prefix, cid_k, score_k in (
            ("left", "left_cell_id", "left_score"),
            ("right", "right_cell_id", "right_score"),
        ):
            sc_val = pv[score_k]
            if sc_val is None:
                continue
            cid = str(pv[cid_k])
            inv_d = inv_audit.dispositions.get(cid)
            if (
                inv_d is None
                or not inv_d["delivered"]
                or inv_d["isolated"]
                or inv_d["progress_state"] == "not_run"
            ):
                continue
            if (
                pv[f"{prefix}_run_id"] != inv_d["selected_run_id"]
                or pv[f"{prefix}_output_version"] != inv_d["output_version"]
                or pv[f"{prefix}_output_digest"] != inv_d["output_digest"]
            ):
                continue
            if (
                er is not None
                and er[f"{prefix}_batch_revision"] != inv_d["batch_revision"]
            ):
                continue
            fval = float(sc_val)
            if cid in out and not math.isclose(
                out[cid], fval, rel_tol=0.0, abs_tol=1e-12
            ):
                raise ReportError(
                    "conflicting_cell_score",
                    f"verdicts.single_score.{_safe_key(cid)}",
                ) from None
            out[cid] = fval
    return out


def _build_pair_and_stratum_tables(
    *,
    plan: Row,
    inv_audit: c5_inventory.InventoryAudit,
    cell_statuses: Mapping[str, CellStatus],
    pair_map: Mapping[tuple[str, str, str], Row],
    elig_map: Mapping[tuple[str, str, str], Row],
    common_support_protocol: str,
    bootstrap_seed: int,
    bootstrap_reps: int,
) -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, BaselineSelection],
    list[dict[str, Any]],
]:
    exp_id = str(plan["experiment_id"])
    arms_by_id = {str(a["arm_id"]): a for a in plan["arms"]}
    eval_form = str(plan["evaluation_protocol"]["evaluation_form"])

    pair_rows: list[dict[str, Any]] = []
    pair_exclusions: list[dict[str, Any]] = []
    strict_pairs_out: dict[str, dict[str, Any]] = {}
    baseline_buckets: dict[
        tuple[str, str, str, str, str, str, str],
        dict[str, list[dict[str, Any]]],
    ] = {}
    comp_meta: dict[str, tuple[str, str, str, str, str, str]] = {}

    for comp in plan["comparisons"]:
        comp_id = str(comp["comparison_id"])
        arm_a_id = str(comp["arm_a_id"])
        arm_b_id = str(comp["arm_b_id"])
        arm_a = arms_by_id[arm_a_id]
        exec_mode = str(arm_a["execution_mode"])
        entry_mode = str(arm_a["entry_mode"])
        ev_mode = str(arm_a["evidence_mode"])
        comp_unit = str(comp["comparison_unit"])
        target_factor = str(comp["target_factor"])
        comp_meta[comp_id] = (
            exec_mode,
            entry_mode,
            ev_mode,
            comp_unit,
            target_factor,
            arm_b_id,
        )

        planned_n = len(comp["planned_cell_pairs"])
        ev_elig_n = 0
        real_elig_n = 0
        scored_n = 0
        real_scored_n = 0
        excluded_n = 0

        by_sp: dict[str, list[dict[str, Any]]] = {
            sp: [] for sp in SPECIES_GROUPS
        }
        all_scored_items: list[dict[str, Any]] = []

        for pair in comp["planned_cell_pairs"]:
            lid = str(pair["left_cell_id"])
            rid = str(pair["right_cell_id"])
            ls = cell_statuses[lid]
            rs = cell_statuses[rid]
            if eval_form == "single_answer":
                for sp_key in (ls.species_group, "Overall"):
                    bkey = (
                        exec_mode,
                        entry_mode,
                        ev_mode,
                        comp_unit,
                        target_factor,
                        arm_b_id,
                        sp_key,
                    )
                    baseline_buckets.setdefault(bkey, {}).setdefault(
                        arm_a_id, []
                    )

            pkey = (comp_id, lid, rid)
            pv = pair_map.get(pkey)
            er = elig_map.get(pkey)

            inv_comp = inv_audit.comparisons.get(comp_id)
            inv_pair = None
            if inv_comp is not None:
                for ip in inv_comp["pairs"]:
                    if (
                        ip["left_cell_id"] == lid
                        and ip["right_cell_id"] == rid
                    ):
                        inv_pair = ip
                        break

            pair_blocked = bool(
                inv_audit.global_blocked
                or (inv_pair is not None and inv_pair["blocked"])
            )
            excl_codes: set[str] = set()
            reason_codes: set[str] = set()
            nsf_states: list[str] = []
            comp_family = "component_ablation"
            elig_digest: str | None = None
            verdict_digest: str | None = None

            er_stale = False
            pv_stale = False
            pv_er_conflict = False
            pv_form_mismatch = False

            if er is not None:
                elig_digest = str(er["eligibility_digest"])
                comp_family = str(er["comparison_family"])
                nsf_states = list(er["non_single_factor_states"])
                excl_codes.update(str(c) for c in er["exclusion_codes"])
                er_stale = (
                    er["left_run_id"] != ls.selected_run_id
                    or er["right_run_id"] != rs.selected_run_id
                    or er["left_output_version"] != ls.output_version
                    or er["right_output_version"] != rs.output_version
                    or er["left_output_digest"] != ls.output_digest
                    or er["right_output_digest"] != rs.output_digest
                    or er["left_batch_revision"] != ls.batch_revision
                    or er["right_batch_revision"] != rs.batch_revision
                )
                if er_stale:
                    excl_codes.add("stale_eligibility_mismatch")

            if pv is not None:
                verdict_digest = str(pv["verdict_digest"])
                elig_digest = str(pv["eligibility_digest"])
                excl_codes.update(
                    str(c) for c in pv["eligibility_exclusion_codes"]
                )
                reason_codes.update(str(c) for c in pv["reason_codes"])
                pv_stale = (
                    pv["left_run_id"] != ls.selected_run_id
                    or pv["right_run_id"] != rs.selected_run_id
                    or pv["left_output_version"] != ls.output_version
                    or pv["right_output_version"] != rs.output_version
                    or pv["left_output_digest"] != ls.output_digest
                    or pv["right_output_digest"] != rs.output_digest
                )
                if pv_stale:
                    excl_codes.add("stale_verdict_output_mismatch")
                if str(pv["evaluation_form"]) != eval_form:
                    pv_form_mismatch = True
                    excl_codes.add("evaluation_form_mismatch")
                if er is not None and (
                    str(pv["eligibility_digest"])
                    != str(er["eligibility_digest"])
                    or bool(pv["eligible"]) != bool(er["eligible"])
                ):
                    pv_er_conflict = True
                    excl_codes.add("pair_verdict_eligibility_mismatch")

            if pair_blocked:
                excl_codes.add("pair_blocked_in_inventory")
            if ls.unauthorized_execution or rs.unauthorized_execution:
                excl_codes.add("unauthorized_execution")
            if ls.budget_violated or rs.budget_violated:
                excl_codes.add("budget_violated")
            if (not ls.budget_verified and not ls.budget_violated) or (
                not rs.budget_verified and not rs.budget_violated
            ):
                excl_codes.add("budget_unverified")

            cells_ok = (
                not pair_blocked
                and not ls.unauthorized_execution
                and not rs.unauthorized_execution
                and not ls.budget_violated
                and not rs.budget_violated
                and ls.budget_verified
                and rs.budget_verified
            )

            if pv is not None:
                ev_elig = (
                    bool(pv["eligible"])
                    and (er is None or bool(er["eligible"]))
                    and cells_ok
                    and not er_stale
                    and not pv_stale
                    and not pv_er_conflict
                    and not pv_form_mismatch
                )
                r_elig = (
                    bool(pv["real_eligible"])
                    and (er is None or bool(er["real_eligible"]))
                    and ls.real_eligible
                    and rs.real_eligible
                    and ev_elig
                )
                is_scored = bool(pv["scored"]) and ev_elig
                is_real_scored = (
                    bool(pv["real_scored"]) and r_elig and is_scored
                )
                if is_scored:
                    l_score = pv["left_score"]
                    r_score = pv["right_score"]
                    delta_v = pv["delta"]
                    verdict_v = pv["verdict"]
                else:
                    l_score = None
                    r_score = None
                    delta_v = None
                    verdict_v = None
                disp_order = (
                    None
                    if pv["display_order"] is None
                    else list(pv["display_order"])
                )
                needs_rev = bool(pv["needs_review"])
            elif er is not None:
                ev_elig = bool(er["eligible"]) and cells_ok and not er_stale
                r_elig = (
                    bool(er["real_eligible"])
                    and ls.real_eligible
                    and rs.real_eligible
                    and ev_elig
                )
                is_scored = False
                is_real_scored = False
                l_score = None
                r_score = None
                delta_v = None
                verdict_v = None
                disp_order = None
                needs_rev = False
                if ev_elig:
                    reason_codes.add("unscored")
            else:
                ok_disps = ("admitted_scored", "unscored", "synthetic_only")
                ev_elig = (
                    cells_ok
                    and ls.disposition in ok_disps
                    and rs.disposition in ok_disps
                )
                r_elig = ev_elig and ls.real_eligible and rs.real_eligible
                is_scored = False
                is_real_scored = False
                l_score = None
                r_score = None
                delta_v = None
                verdict_v = None
                disp_order = None
                needs_rev = False
                if not ev_elig:
                    excl_codes.add("pair_ineligible")
                else:
                    reason_codes.add("unscored")

            if ev_elig:
                ev_elig_n += 1
            else:
                excluded_n += 1
            if r_elig:
                real_elig_n += 1
            if is_scored:
                scored_n += 1
            if is_real_scored:
                real_scored_n += 1

            rel: str | None = None
            if is_scored:
                if eval_form == "single_answer" and (
                    l_score is not None and r_score is not None
                ):
                    if math.isclose(
                        l_score, r_score, rel_tol=0.0, abs_tol=1e-12
                    ):
                        rel = "tie"
                    elif r_score > l_score:
                        rel = "b_better"
                    else:
                        rel = "a_better"
                elif verdict_v == "tie":
                    rel = "tie"
                elif verdict_v == "right_win":
                    rel = "b_better"
                elif verdict_v == "left_win":
                    rel = "a_better"

            prow = {
                "schema_version": SCHEMA_VERSION,
                "experiment_id": exp_id,
                "comparison_id": comp_id,
                "comparison_unit": comp_unit,
                "comparison_family": comp_family,
                "target_factor": target_factor,
                "execution_mode": exec_mode,
                "entry_mode": entry_mode,
                "evidence_mode": ev_mode,
                "evaluation_form": eval_form,
                "species_group": ls.species_group,
                "left_cell_id": lid,
                "right_cell_id": rid,
                "left_arm_id": arm_a_id,
                "right_arm_id": arm_b_id,
                "left_scenario_id": ls.scenario_id,
                "right_scenario_id": rs.scenario_id,
                "question_id": ls.question_id,
                "replicate_id": ls.replicate_id,
                "left_run_id": ls.selected_run_id,
                "right_run_id": rs.selected_run_id,
                "left_batch_id": ls.batch_id,
                "right_batch_id": rs.batch_id,
                "left_batch_revision": ls.batch_revision,
                "right_batch_revision": rs.batch_revision,
                "left_output_version": ls.output_version,
                "right_output_version": rs.output_version,
                "left_output_digest": ls.output_digest,
                "right_output_digest": rs.output_digest,
                "left_observation_mode": ls.observation_mode,
                "right_observation_mode": rs.observation_mode,
                "evidence_eligible": ev_elig,
                "real_eligible": r_elig,
                "scored": is_scored,
                "real_scored": is_real_scored,
                "left_score": l_score,
                "right_score": r_score,
                "item_delta": delta_v,
                "outcome_relation": rel,
                "verdict": verdict_v,
                "display_order": disp_order,
                "needs_review": needs_rev,
                "eligibility_digest": elig_digest,
                "verdict_digest": verdict_digest,
                "non_single_factor_states": nsf_states,
                "exclusion_codes": sorted(excl_codes),
                "reason_codes": sorted(reason_codes),
            }
            pair_rows.append(prow)

            if not ev_elig or not is_scored:
                codes_to_log = sorted(excl_codes | reason_codes) or [
                    "unscored"
                ]
                for code in codes_to_log:
                    pair_exclusions.append(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "experiment_id": exp_id,
                            "level": "pair",
                            "object_id": f"{comp_id}:{lid}:{rid}",
                            "comparison_id": comp_id,
                            "cell_id": lid,
                            "partner_cell_id": rid,
                            "reason_code": code,
                            "path": f"comparisons.{_safe_key(comp_id)}",
                            "details_code": (
                                "ineligible" if not ev_elig else "unscored"
                            ),
                        }
                    )

            if is_scored:
                by_sp[ls.species_group].append(prow)
                all_scored_items.append(prow)
                if (
                    is_real_scored
                    and eval_form == "single_answer"
                    and l_score is not None
                    and r_score is not None
                ):
                    tgt_ver = audit_common.canonical_json_digest(
                        {
                            "run_id": rs.selected_run_id,
                            "output_version": rs.output_version,
                            "output_digest": rs.output_digest,
                        }
                    )
                    obs_entry = {
                        "scenario_id": rs.scenario_id,
                        "replicate_id": rs.replicate_id,
                        "evaluation_unit": comp_unit,
                        "target_arm_actual_version": tgt_ver,
                        "baseline_score": float(l_score),
                        "target_score": float(r_score),
                        "comparison_id": comp_id,
                    }
                    for sp_key in (ls.species_group, "Overall"):
                        bkey = (
                            exec_mode,
                            entry_mode,
                            ev_mode,
                            comp_unit,
                            target_factor,
                            arm_b_id,
                            sp_key,
                        )
                        baseline_buckets.setdefault(bkey, {}).setdefault(
                            arm_a_id, []
                        ).append(obs_entry)

        by_species_out: dict[str, dict[str, Any]] = {}
        for sp_group in (*SPECIES_GROUPS, "Overall"):
            grp = (
                all_scored_items if sp_group == "Overall" else by_sp[sp_group]
            )
            real_grp = [r for r in grp if r["real_scored"]]
            synth_grp = [r for r in grp if not r["real_scored"]]
            denom = len(real_grp)
            real_denom = denom
            ties = sum(1 for r in real_grp if r["outcome_relation"] == "tie")
            a_wins = sum(
                1 for r in real_grp if r["outcome_relation"] == "a_better"
            )
            b_wins = sum(
                1 for r in real_grp if r["outcome_relation"] == "b_better"
            )
            if eval_form == "single_answer" and denom > 0:
                num_a: float | None = float(
                    sum(float(r["left_score"]) for r in real_grp)
                )
                num_b: float | None = float(
                    sum(float(r["right_score"]) for r in real_grp)
                )
                rate_a: float | None = num_a / denom
                rate_b: float | None = num_b / denom
                delta_mean: float | None = rate_b - rate_a
                diffs = [
                    float(r["right_score"]) - float(r["left_score"])
                    for r in sorted(
                        real_grp,
                        key=lambda x: (
                            x["left_cell_id"],
                            x["right_cell_id"],
                        ),
                    )
                ]
                grp_seed = _derive_bootstrap_seed(
                    bootstrap_seed, ev_mode, comp_id, sp_group
                )
                ci_lo, ci_hi = paired_bootstrap_ci(
                    diffs, seed=grp_seed, reps=bootstrap_reps
                )
            elif eval_form == "single_answer":
                num_a = 0.0
                num_b = 0.0
                rate_a = None
                rate_b = None
                delta_mean = None
                ci_lo = None
                ci_hi = None
            else:
                num_a = None
                num_b = None
                rate_a = None
                rate_b = None
                delta_mean = None
                ci_lo = None
                ci_hi = None

            s_denom = len(synth_grp)
            if eval_form == "single_answer" and s_denom > 0:
                s_num_a: float | None = float(
                    sum(float(r["left_score"]) for r in synth_grp)
                )
                s_num_b: float | None = float(
                    sum(float(r["right_score"]) for r in synth_grp)
                )
                s_rate_a: float | None = s_num_a / s_denom
                s_rate_b: float | None = s_num_b / s_denom
                s_delta: float | None = s_rate_b - s_rate_a
            else:
                s_num_a = None
                s_num_b = None
                s_rate_a = None
                s_rate_b = None
                s_delta = None

            by_species_out[sp_group] = {
                "species_group": sp_group,
                "denominator": denom,
                "real_denominator": real_denom,
                "numerator_a": num_a,
                "numerator_b": num_b,
                "ties": ties,
                "a_wins": a_wins,
                "b_wins": b_wins,
                "rate_a": rate_a,
                "rate_b": rate_b,
                "delta": delta_mean,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "bootstrap_seed": bootstrap_seed,
                "bootstrap_reps": bootstrap_reps,
                "best_baseline": None,
                "best_baseline_score": None,
                "delta_vs_best_baseline": None,
                "best_baseline_reason": "no_candidate_baselines",
                "synthetic_drill": {
                    "denominator": s_denom,
                    "numerator_a": s_num_a,
                    "numerator_b": s_num_b,
                    "rate_a": s_rate_a,
                    "rate_b": s_rate_b,
                    "delta": s_delta,
                    "ties": sum(
                        1 for r in synth_grp if r["outcome_relation"] == "tie"
                    ),
                    "a_wins": sum(
                        1
                        for r in synth_grp
                        if r["outcome_relation"] == "a_better"
                    ),
                    "b_wins": sum(
                        1
                        for r in synth_grp
                        if r["outcome_relation"] == "b_better"
                    ),
                },
                "formal_inference_status": "deferred_to_p2b",
            }

        strict_pairs_out[comp_id] = {
            "comparison_id": comp_id,
            "arm_a_id": arm_a_id,
            "arm_b_id": arm_b_id,
            "comparison_unit": comp_unit,
            "target_factor": target_factor,
            "execution_mode": exec_mode,
            "entry_mode": entry_mode,
            "evidence_mode": ev_mode,
            "evaluation_form": eval_form,
            "planned_pairs": planned_n,
            "evidence_eligible_pairs": ev_elig_n,
            "real_eligible_pairs": real_elig_n,
            "scored_pairs": scored_n,
            "real_scored_pairs": real_scored_n,
            "excluded_pairs": excluded_n,
            "by_species": by_species_out,
        }

    best_baselines_out: dict[str, BaselineSelection] = {}
    for bkey in sorted(baseline_buckets.keys()):
        (
            exec_mode,
            entry_mode,
            ev_mode,
            comp_unit,
            target_factor,
            arm_b_id,
            sp_key,
        ) = bkey
        sel = select_best_baseline(
            arm_b_id,
            sp_key,
            baseline_buckets[bkey],
            common_support_protocol=common_support_protocol,
        )
        label = (
            f"{exec_mode}:{entry_mode}:{ev_mode}:{comp_unit}:"
            f"{target_factor}:{arm_b_id}:{sp_key}"
        )
        best_baselines_out[label] = sel

    for comp_id, c_out in strict_pairs_out.items():
        (
            exec_mode,
            entry_mode,
            ev_mode,
            comp_unit,
            target_factor,
            arm_b_id,
        ) = comp_meta[comp_id]
        for sp_key, srow in c_out["by_species"].items():
            label = (
                f"{exec_mode}:{entry_mode}:{ev_mode}:{comp_unit}:"
                f"{target_factor}:{arm_b_id}:{sp_key}"
            )
            sel = best_baselines_out.get(label)
            if sel is not None:
                srow["best_baseline"] = sel.best_baseline
                srow["best_baseline_score"] = sel.best_baseline_score
                srow["delta_vs_best_baseline"] = sel.delta_vs_best_baseline
                srow["best_baseline_reason"] = sel.reason

    pair_rows.sort(
        key=lambda r: (
            r["comparison_id"],
            r["left_cell_id"],
            r["right_cell_id"],
        )
    )
    return pair_rows, strict_pairs_out, best_baselines_out, pair_exclusions


def build_report(
    plan: Row,
    audit: Audit,
    verdicts: Rows,
    *,
    cell_facts: Mapping[str, Row] | None = None,
    single_cell_scores: Mapping[str, float] | None = None,
    deliveries: Sequence[c5_audit.Audit | Row] = (),
    budget_ledgers: Mapping[str, Row] | None = None,
    script_exit_flags: Mapping[str, bool] | None = None,
    routing_report: RoutingReport | None = None,
    species_map: Mapping[str, str] | None = None,
    common_support_protocol: str = "require_identical",
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    report_version: str = "report-v1",
) -> Report:
    """Build an immutable unified C5 report from frozen plan, audit, verdicts.

    Starts strictly from the frozen plan (never inferring cohorts from old
    fields or scored subsets). Separates product vs controlled, direct Agent
    vs Expert auto-routing, end-to-end, fixed evidence vs autonomous
    retrieval, and synthetic vs real observational admission.
    """
    frozen_plan = validate_plan_input(plan, "plan")
    inv_audit, coerced_deliveries = _coerce_inventory_audit(frozen_plan, audit)
    clean_rep_ver = _req_id(report_version, "report_version")
    _req_int(bootstrap_seed, "bootstrap_seed", minimum=None)
    _req_int(bootstrap_reps, "bootstrap_reps", minimum=1)
    _req_enum(
        common_support_protocol,
        _ALLOWED_COMMON_SUPPORT_PROTOCOLS,
        "common_support_protocol",
    )

    exp_id = str(frozen_plan["experiment_id"])
    planned_cells = frozenset(str(c["cell_id"]) for c in frozen_plan["cells"])
    clean_species = _validate_species_map(species_map, "species_map")
    clean_facts = _validate_cell_facts_map(
        cell_facts, planned_cells, "cell_facts"
    )
    clean_script_flags: dict[str, bool] = {}
    if script_exit_flags is not None:
        if not isinstance(script_exit_flags, Mapping):
            raise ReportError("invalid_format", "script_exit_flags") from None
        for k_sf, v_sf in script_exit_flags.items():
            ck = _req_id(k_sf, f"script_exit_flags.{_safe_key(k_sf)}")
            if ck not in planned_cells:
                raise ReportError(
                    "unknown_cell_id", f"script_exit_flags.{_safe_key(k_sf)}"
                ) from None
            clean_script_flags[ck] = _req_bool(
                v_sf, f"script_exit_flags.{_safe_key(ck)}"
            )

    deliv_seq = _req_seq(deliveries, "deliveries")
    cell_ledgers: dict[str, dict[str, Any]] = {}
    for d_idx, deliv_item in enumerate((*coerced_deliveries, *deliv_seq)):
        extracted = _extract_ledger_from_delivery(
            deliv_item, inv_audit, planned_cells, f"deliveries[{d_idx}]"
        )
        cell_ledgers.update(extracted)
    explicit_ledgers = _validate_budget_ledgers(budget_ledgers, planned_cells)
    for cid_l, l_ov in explicit_ledgers.items():
        merged = dict(cell_ledgers.get(cid_l, {}))
        merged.update(l_ov)
        cell_ledgers[cid_l] = merged

    goal_map, pair_map, elig_map = _classify_verdicts(frozen_plan, verdicts)
    eval_form_plan = str(
        frozen_plan["evaluation_protocol"]["evaluation_form"]
    )
    scores_by_cell = _collect_single_scores_from_verdicts(
        pair_map,
        elig_map,
        eval_form_plan,
        single_cell_scores,
        inv_audit,
        planned_cells,
    )

    unassigned_owner_parts: set[tuple[str, str]] = set()
    for b_info in inv_audit.batches.values():
        if any(
            str(r["code"]) == "unassigned_dispatch_owner"
            for r in b_info["reasons"]
        ):
            unassigned_owner_parts.add(
                (str(b_info["executor_repo"]), str(b_info["batch_id"]))
            )

    routing_unauth: set[str] = set()
    routing_legit: set[str] = set()
    if routing_report is not None:
        if not isinstance(routing_report, RoutingReport):
            raise ReportError("invalid_format", "routing_report") from None
        for rcase in routing_report.cases:
            for rrun in rcase["runs"]:
                cid_r = rrun.get("cell_id")
                if isinstance(cid_r, str):
                    if rrun["authorization"]["unauthorized_dispatch"]:
                        routing_unauth.add(cid_r)
                    elif rrun["substitute_tier"] == "acceptable_substitute":
                        routing_legit.add(cid_r)

    arms_by_id = {str(a["arm_id"]): a for a in frozen_plan["arms"]}
    scen_by_id = {str(s["scenario_id"]): s for s in frozen_plan["scenarios"]}

    cell_statuses: dict[str, CellStatus] = {}
    dispositions_rows: list[dict[str, Any]] = []
    budget_rows: list[dict[str, Any]] = []
    exclusions_rows: list[dict[str, Any]] = []

    for cell in sorted(frozen_plan["cells"], key=lambda c: str(c["cell_id"])):
        cid = str(cell["cell_id"])
        arm = arms_by_id[str(cell["arm_id"])]
        sc = scen_by_id[str(cell["scenario_id"])]
        sp_group = _extract_scenario_species(sc, clean_species)
        inv_disp = inv_audit.dispositions[cid]
        cfact = clean_facts.get(cid)
        has_sc = cid in scores_by_cell
        pk = (str(cell["executor_repo"]), str(cell["batch_id"]))
        c_status = _build_cell_status(
            cell=cell,
            arm=arm,
            scenario=sc,
            species_group=sp_group,
            inv_disp=inv_disp,
            global_blocked=inv_audit.global_blocked,
            unassigned_owner_batch=pk in unassigned_owner_parts,
            gv=goal_map.get(cid),
            cell_score=scores_by_cell.get(cid),
            has_cell_score=has_sc,
            cell_fact=cfact,
            script_exited_cleanly=clean_script_flags.get(cid),
            routing_unauth_cells=frozenset(routing_unauth),
            routing_legit_sub_cells=frozenset(routing_legit),
        )
        cell_statuses[cid] = c_status
        d_row = {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": exp_id,
            **c_status.to_dict(),
        }
        dispositions_rows.append(d_row)
        budget_rows.append(
            _extract_budget_row(
                cell,
                sc,
                inv_disp,
                c_status,
                exp_id,
                cell_ledgers.get(cid),
                inv_audit.global_blocked,
            )
        )

        if not c_status.real_eligible or c_status.disposition not in (
            "admitted_scored",
            "unscored",
        ):
            for rcode in c_status.reason_codes:
                exclusions_rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "experiment_id": exp_id,
                        "level": "cell",
                        "object_id": cid,
                        "comparison_id": None,
                        "cell_id": cid,
                        "partner_cell_id": None,
                        "reason_code": rcode,
                        "path": f"dispositions.{_safe_key(cid)}",
                        "details_code": c_status.disposition,
                    }
                )

    for urec in inv_audit.unexpected_records:
        exclusions_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "experiment_id": exp_id,
                "level": "unexpected",
                "object_id": str(urec["cell_id"]),
                "comparison_id": None,
                "cell_id": str(urec["cell_id"]),
                "partner_cell_id": None,
                "reason_code": "unexpected_cell",
                "path": "unexpected_records",
                "details_code": "unexpected_record",
            }
        )

    if inv_audit.global_blocked:
        for rsn in inv_audit.reasons:
            if str(rsn["code"]) in c5_inventory.GLOBAL_FAILURE_CODES:
                exclusions_rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "experiment_id": exp_id,
                        "level": "global",
                        "object_id": exp_id,
                        "comparison_id": None,
                        "cell_id": None,
                        "partner_cell_id": None,
                        "reason_code": str(rsn["code"]),
                        "path": str(rsn["path"]),
                        "details_code": "global_blocked",
                    }
                )

    pair_rows, strict_pairs, best_baselines, pair_excls = (
        _build_pair_and_stratum_tables(
            plan=frozen_plan,
            inv_audit=inv_audit,
            cell_statuses=cell_statuses,
            pair_map=pair_map,
            elig_map=elig_map,
            common_support_protocol=common_support_protocol,
            bootstrap_seed=bootstrap_seed,
            bootstrap_reps=bootstrap_reps,
        )
    )
    exclusions_rows.extend(pair_excls)

    seen_excl: set[tuple[Any, ...]] = set()
    dedup_excls: list[dict[str, Any]] = []
    for ex in exclusions_rows:
        ekey = (
            ex["level"],
            ex["object_id"],
            ex["comparison_id"],
            ex["cell_id"],
            ex["partner_cell_id"],
            ex["reason_code"],
            ex["path"],
        )
        if ekey not in seen_excl:
            seen_excl.add(ekey)
            dedup_excls.append(ex)
    dedup_excls.sort(
        key=lambda r: (
            r["level"],
            r["object_id"],
            "" if r["comparison_id"] is None else r["comparison_id"],
            r["reason_code"],
            r["path"],
        )
    )

    ordered_statuses = [cell_statuses[cid] for cid in sorted(cell_statuses)]
    overall = summarize_cohort(ordered_statuses)
    by_arm = {
        aid: summarize_cohort(
            [s for s in ordered_statuses if s.arm_id == aid]
        )
        for aid in sorted(arms_by_id.keys())
    }
    by_section = {
        "product_baseline": summarize_cohort(
            [
                s
                for s in ordered_statuses
                if s.execution_mode == "product_baseline"
            ]
        ),
        "controlled_experiment": summarize_cohort(
            [
                s
                for s in ordered_statuses
                if s.execution_mode == "controlled_experiment"
            ]
        ),
        "direct_agent": summarize_cohort(
            [s for s in ordered_statuses if s.entry_mode == "direct_agent"]
        ),
        "expert_auto": summarize_cohort(
            [s for s in ordered_statuses if s.entry_mode == "expert_auto"]
        ),
        "end_to_end": summarize_cohort(
            [
                s
                for s in ordered_statuses
                if arms_by_id[s.arm_id]["intervention_scope"]
                not in ("single_stage", "external_nl2sql")
            ]
        ),
        "fixed_evidence": summarize_cohort(
            [
                s
                for s in ordered_statuses
                if s.evidence_mode == "fixed_evidence"
            ]
        ),
        "matched_retrieval_autonomous": summarize_cohort(
            [
                s
                for s in ordered_statuses
                if s.evidence_mode == "matched_retrieval_autonomous"
            ]
        ),
        "no_retrieval": summarize_cohort(
            [s for s in ordered_statuses if s.evidence_mode == "none"]
        ),
    }

    disp_counts = dict(
        sorted(Counter(s.disposition for s in ordered_statuses).items())
    )
    excl_counts = dict(
        sorted(Counter(e["reason_code"] for e in dedup_excls).items())
    )
    denominators = {
        "planned_cells": len(ordered_statuses),
        "delivered_cells": sum(
            1
            for cid in cell_statuses
            if inv_audit.dispositions[cid]["delivered"]
        ),
        "real_eligible_cells": overall.real_eligible,
        "synthetic_cells": overall.synthetic_count,
        "goal_completed": overall.completed,
        "goal_known_not_completed": overall.known_not_completed,
        "goal_unknown": overall.unknown,
        "planned_pairs": sum(
            int(c["planned_pairs"]) for c in strict_pairs.values()
        ),
        "evidence_eligible_pairs": sum(
            int(c["evidence_eligible_pairs"]) for c in strict_pairs.values()
        ),
        "real_eligible_pairs": sum(
            int(c["real_eligible_pairs"]) for c in strict_pairs.values()
        ),
        "scored_pairs": sum(
            int(c["scored_pairs"]) for c in strict_pairs.values()
        ),
        "real_scored_pairs": sum(
            int(c["real_scored_pairs"]) for c in strict_pairs.values()
        ),
        "excluded_pairs": sum(
            int(c["excluded_pairs"]) for c in strict_pairs.values()
        ),
    }
    full_releasable = bool(
        inv_audit.full_cohort_releasable
        and overall.synthetic_count == 0
        and overall.unauthorized_executions == 0
        and overall.budget_violated == 0
    )

    all_reasons: list[dict[str, Any]] = list(
        _thaw_clean(inv_audit.reasons, "inv_audit.reasons")
    )
    for st in ordered_statuses:
        all_reasons.extend(_thaw_clean(st.reasons, "cell.reasons"))
    dedup_rsns = c5_audit.dedup_reasons(all_reasons)

    cov_body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "report_protocol_version": REPORT_PROTOCOL_VERSION,
        "report_version": clean_rep_ver,
        "experiment_id": exp_id,
        "plan_version": str(frozen_plan["plan_version"]),
        "plan_digest": str(frozen_plan["plan_digest"]),
        "observation_id": inv_audit.observation_id,
        "full_cohort_releasable": full_releasable,
        "formal_inference_status": "deferred_to_p2b",
        "overall": overall.to_dict(),
        "by_arm": {k: v.to_dict() for k, v in by_arm.items()},
        "by_section": {k: v.to_dict() for k, v in by_section.items()},
        "strict_pairs": strict_pairs,
        "best_baselines": {k: v.to_dict() for k, v in best_baselines.items()},
        "routing": (
            None if routing_report is None else routing_report.to_dict()
        ),
        "denominators": denominators,
        "disposition_counts": disp_counts,
        "exclusion_counts": excl_counts,
    }
    report_digest = audit_common.canonical_json_digest(
        {
            "coverage": cov_body,
            "dispositions": dispositions_rows,
            "pairs": pair_rows,
            "exclusions": dedup_excls,
            "budget": budget_rows,
        }
    )
    cov_body["report_digest"] = report_digest

    return Report(
        schema_version=SCHEMA_VERSION,
        report_protocol_version=REPORT_PROTOCOL_VERSION,
        report_version=clean_rep_ver,
        experiment_id=exp_id,
        plan_version=str(frozen_plan["plan_version"]),
        plan_digest=str(frozen_plan["plan_digest"]),
        observation_id=inv_audit.observation_id,
        full_cohort_releasable=full_releasable,
        formal_inference_status="deferred_to_p2b",
        overall=overall,
        by_arm=MappingProxyType(by_arm),
        by_section=MappingProxyType(by_section),
        strict_pairs=_freeze_clean(strict_pairs),
        best_baselines=MappingProxyType(best_baselines),
        routing=routing_report,
        cell_statuses=MappingProxyType(cell_statuses),
        dispositions_rows=tuple(_freeze_clean(r) for r in dispositions_rows),
        pairs_rows=tuple(_freeze_clean(r) for r in pair_rows),
        exclusions_rows=tuple(_freeze_clean(r) for r in dedup_excls),
        budget_rows=tuple(_freeze_clean(r) for r in budget_rows),
        coverage=_freeze_clean(cov_body),
        denominators=_freeze_clean(denominators),
        reasons=tuple(_freeze_clean(r) for r in dedup_rsns),
        report_digest=report_digest,
    )


# ---------------------------------------------------------------------------
# 5. Atomic 6-file publication & analysis-lock verification
# ---------------------------------------------------------------------------


def _canonical_jsonl_bytes(rows: Sequence[Row]) -> bytes:
    if not rows:
        return b""
    parts = [
        audit_common.canonical_json_bytes(_thaw_clean(row, "row")) + b"\n"
        for row in rows
    ]
    return b"".join(parts)


def _pre_publish_hook(stage_dir: Path, output_dir: Path) -> None:
    """Internal seam verified right before atomic directory swap."""
    del stage_dir, output_dir


def _write_stage_file(path: Path, data: bytes) -> None:
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd = os.open(os.fspath(path), flags, 0o600)
    try:
        view = memoryview(data)
        total = 0
        while total < len(view):
            written = os.write(fd, view[total:])
            if written <= 0:
                raise OSError("short_write") from None
            total += written
        os.fsync(fd)
    finally:
        os.close(fd)


def _opt_int_min(
    value: Any, path: str, *, minimum: int = 1
) -> int | None:
    if value is None:
        return None
    return _req_int(value, path, minimum=minimum)


def _opt_nonempty_str(value: Any, path: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ReportError("invalid_format", path) from None
    _scan_safety(value, path)
    return value


def _validate_selected_rev_locks(raw_revs: Any) -> list[dict[str, Any]]:
    seq = _req_seq(raw_revs, "lock_meta.selected_revisions")
    seen_parts: set[tuple[str, str]] = set()
    clean_revs: list[dict[str, Any]] = []
    for idx, item in enumerate(seq):
        rpath = f"lock_meta.selected_revisions[{idx}]"
        obj = _req_closed(item, _SELECTED_REV_LOCK_KEYS, rpath)
        ex = _req_enum(
            obj["executor_repo"],
            frozenset({"bot", "manuscript"}),
            f"{rpath}.executor_repo",
        )
        bid = _req_id(obj["batch_id"], f"{rpath}.batch_id")
        pk = (ex, bid)
        if pk in seen_parts:
            raise ReportError("duplicate_partition_revision", rpath) from None
        seen_parts.add(pk)
        clean_revs.append(
            {
                "executor_repo": ex,
                "batch_id": bid,
                "observation_id": _opt_id(
                    obj["observation_id"], f"{rpath}.observation_id"
                ),
                "batch_revision": _opt_int_min(
                    obj["batch_revision"], f"{rpath}.batch_revision", minimum=1
                ),
                "manifest_sha256": _opt_sha256(
                    obj["manifest_sha256"], f"{rpath}.manifest_sha256"
                ),
                "manifest_raw_sha256": _opt_sha256(
                    obj["manifest_raw_sha256"], f"{rpath}.manifest_raw_sha256"
                ),
                "prior_manifest_sha256": _opt_sha256(
                    obj["prior_manifest_sha256"],
                    f"{rpath}.prior_manifest_sha256",
                ),
                "cutoff_ts": _opt_nonempty_str(
                    obj["cutoff_ts"], f"{rpath}.cutoff_ts"
                ),
                "exported_ts": _opt_nonempty_str(
                    obj["exported_ts"], f"{rpath}.exported_ts"
                ),
                "audit_digest": _opt_sha256(
                    obj["audit_digest"], f"{rpath}.audit_digest"
                ),
                "selection_digest": _req_sha256(
                    obj["selection_digest"], f"{rpath}.selection_digest"
                ),
            }
        )
    return clean_revs


def _validate_lock_meta(lock_meta: Mapping[str, Any]) -> dict[str, Any]:
    _scan_safety(lock_meta, "lock_meta")
    req = frozenset(
        {
            "manifest_file_sha256",
            "source_commits",
            "contract_manifest_sha256",
            "selected_revisions",
            "deliveries_digest",
            "evidence_digest",
            "material_digests",
            "scoring_protocol_version",
            "scorer_version",
            "judgments_digest",
            "inventory_audit_digest",
        }
    )
    opt = frozenset(
        {
            "scores_digest",
            "report_version",
            "prior_lock_digest",
            "impacted_comparisons",
        }
    )
    obj = _req_closed(lock_meta, req, "lock_meta", optional=opt)

    commits_raw = obj["source_commits"]
    if not isinstance(commits_raw, Mapping):
        raise ReportError(
            "invalid_format", "lock_meta.source_commits"
        ) from None
    extra_c = sorted(set(commits_raw.keys()) - _ALLOWED_SOURCE_COMMIT_KEYS)
    if extra_c:
        raise ReportError(
            "invalid_format",
            f"lock_meta.source_commits.{_safe_key(extra_c[0])}",
        ) from None
    for must_c in ("bot_source_sha", "manuscript_source_sha"):
        if must_c not in commits_raw:
            raise ReportError(
                "missing_field", f"lock_meta.source_commits.{must_c}"
            ) from None
    clean_commits = {
        str(k): _req_commit(v, f"lock_meta.source_commits.{_safe_key(k)}")
        for k, v in sorted(commits_raw.items())
    }

    mat_raw = obj["material_digests"]
    if not isinstance(mat_raw, Mapping):
        raise ReportError(
            "invalid_format", "lock_meta.material_digests"
        ) from None
    clean_mats = {
        _req_id(k, f"lock_meta.material_digests.{_safe_key(k)}"): _req_sha256(
            v, f"lock_meta.material_digests.{_safe_key(k)}"
        )
        for k, v in sorted(mat_raw.items())
    }

    clean_revs = _validate_selected_rev_locks(obj["selected_revisions"])
    rep_ver_opt = _opt_id(
        obj.get("report_version"), "lock_meta.report_version"
    )
    prior_dig = _opt_sha256(
        obj.get("prior_lock_digest"), "lock_meta.prior_lock_digest"
    )
    raw_imp = obj.get("impacted_comparisons", ())
    imp_seq = _req_seq(raw_imp, "lock_meta.impacted_comparisons")
    clean_imp = sorted(
        {
            _req_id(c, f"lock_meta.impacted_comparisons[{i}]")
            for i, c in enumerate(imp_seq)
        }
    )

    return {
        "manifest_file_sha256": _req_sha256(
            obj["manifest_file_sha256"], "lock_meta.manifest_file_sha256"
        ),
        "source_commits": clean_commits,
        "contract_manifest_sha256": _req_sha256(
            obj["contract_manifest_sha256"],
            "lock_meta.contract_manifest_sha256",
        ),
        "selected_revisions": clean_revs,
        "prior_lock_digest": prior_dig,
        "impacted_comparisons": clean_imp,
        "report_version": rep_ver_opt,
        "deliveries_digest": _req_sha256(
            obj["deliveries_digest"], "lock_meta.deliveries_digest"
        ),
        "evidence_digest": _req_sha256(
            obj["evidence_digest"], "lock_meta.evidence_digest"
        ),
        "material_digests": clean_mats,
        "scoring_protocol_version": _req_id(
            obj["scoring_protocol_version"],
            "lock_meta.scoring_protocol_version",
        ),
        "scorer_version": _req_id(
            obj["scorer_version"], "lock_meta.scorer_version"
        ),
        "judgments_digest": _req_sha256(
            obj["judgments_digest"], "lock_meta.judgments_digest"
        ),
        "scores_digest": _opt_sha256(
            obj.get("scores_digest"), "lock_meta.scores_digest"
        ),
        "inventory_audit_digest": _req_sha256(
            obj["inventory_audit_digest"], "lock_meta.inventory_audit_digest"
        ),
    }


def _safe_remove_stage_dir(
    stage_dir: Path | None,
    *,
    expected_parent: Path,
    published: bool,
) -> None:
    """Cleanup staging dir with strict safety guards; never touches cwd."""
    if published or stage_dir is None:
        return
    if not stage_dir.is_absolute():
        return
    if ".." in stage_dir.parts:
        return
    if stage_dir.is_symlink():
        return
    if not stage_dir.name.startswith(".c5_report_stage_"):
        return
    if stage_dir.parent != expected_parent:
        return
    if not stage_dir.exists():
        return
    stage_resolved = stage_dir.resolve()
    if stage_resolved.parent != expected_parent.resolve():
        return
    cwd_resolved = Path.cwd().resolve()
    if stage_resolved == cwd_resolved or audit_common.is_same_or_ancestor(
        stage_resolved, cwd_resolved
    ):
        return
    shutil.rmtree(stage_dir, ignore_errors=True)


def _validate_output_dir(
    output_dir: Path | str, input_paths: Sequence[Path]
) -> Path:
    if isinstance(output_dir, str):
        if not output_dir.strip():
            raise ReportError("invalid_output_dir", "output_dir") from None
        raw_p = Path(output_dir)
    elif isinstance(output_dir, Path):
        raw_p = output_dir
    else:
        raise ReportError("invalid_output_dir", "output_dir") from None

    if not raw_p.parts or str(raw_p).strip() in ("", "."):
        raise ReportError("invalid_output_dir", "output_dir") from None

    try:
        audit_common.reject_symlink_components(raw_p)
        target_dir = audit_common.ensure_isolated_output_dir(
            raw_p,
            topic=OUTPUT_TOPIC,
            input_paths=input_paths,
            create=False,
        )
        audit_common.reject_symlink_components(target_dir.parent)
    except ValueError:
        raise ReportError("invalid_output_dir", "output_dir") from None

    cwd_resolved = Path.cwd().resolve()
    target_resolved = target_dir.resolve(strict=False)
    if target_resolved == cwd_resolved or audit_common.is_same_or_ancestor(
        target_resolved, cwd_resolved
    ):
        raise ReportError("invalid_output_dir", "output_dir") from None
    return target_dir


def export_report(
    report: Report,
    *,
    output_dir: Path,
    lock_meta: Mapping[str, Any],
    input_paths: Sequence[Path] = (),
) -> ExportReceipt:
    """Atomically publish all 6 C5 report files into an empty directory.

    Writes and verifies all 6 files inside a hidden sibling staging directory
    before atomically swapping into ``output_dir``. Any failure leaves
    ``output_dir`` completely untouched (zero partial tables). The SHA-256 of
    ``analysis-lock.json`` is externalized in the returned ``ExportReceipt``
    and NEVER embedded inside ``analysis-lock.json``.
    """
    if not isinstance(report, Report):
        raise ReportError("invalid_format", "report") from None
    clean_meta = _validate_lock_meta(lock_meta)
    if (
        clean_meta["report_version"] is not None
        and clean_meta["report_version"] != report.report_version
    ):
        raise ReportError(
            "report_version_mismatch", "lock_meta.report_version"
        ) from None

    target_dir = _validate_output_dir(output_dir, input_paths)
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir: Path | None = Path(
        tempfile.mkdtemp(prefix=".c5_report_stage_", dir=target_dir.parent)
    )
    published = False
    try:
        encoded_map: dict[str, tuple[bytes, int | None]] = {
            "dispositions.jsonl": (
                _canonical_jsonl_bytes(report.dispositions_rows),
                len(report.dispositions_rows),
            ),
            "pairs.jsonl": (
                _canonical_jsonl_bytes(report.pairs_rows),
                len(report.pairs_rows),
            ),
            "exclusions.jsonl": (
                _canonical_jsonl_bytes(report.exclusions_rows),
                len(report.exclusions_rows),
            ),
            "budget.jsonl": (
                _canonical_jsonl_bytes(report.budget_rows),
                len(report.budget_rows),
            ),
            "coverage.json": (
                audit_common.canonical_json_bytes(
                    _thaw_clean(report.coverage, "coverage")
                )
                + b"\n",
                None,
            ),
        }

        outputs_lock: dict[str, dict[str, Any]] = {}
        output_sha256: dict[str, str] = {}
        for fname in DATA_OUTPUT_FILES:
            payload, rcount = encoded_map[fname]
            dest = stage_dir / fname
            _write_stage_file(dest, payload)
            disk_sha = audit_common.sha256_file(dest)
            mem_sha = audit_common.sha256_bytes(payload)
            if disk_sha != mem_sha:
                raise ReportError("stage_digest_mismatch", fname) from None
            outputs_lock[fname] = {
                "sha256": disk_sha,
                "byte_length": len(payload),
                "row_count": rcount,
            }
            output_sha256[fname] = disk_sha

        lock_payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "lock_protocol_version": LOCK_PROTOCOL_VERSION,
            "report_version": report.report_version,
            "experiment_id": report.experiment_id,
            "plan_version": report.plan_version,
            "plan_digest": report.plan_digest,
            "observation_id": report.observation_id,
            "manifest_file_sha256": clean_meta["manifest_file_sha256"],
            "source_commits": clean_meta["source_commits"],
            "contract_manifest_sha256": clean_meta["contract_manifest_sha256"],
            "selected_revisions": clean_meta["selected_revisions"],
            "prior_lock_digest": clean_meta["prior_lock_digest"],
            "impacted_comparisons": clean_meta["impacted_comparisons"],
            "deliveries_digest": clean_meta["deliveries_digest"],
            "evidence_digest": clean_meta["evidence_digest"],
            "material_digests": clean_meta["material_digests"],
            "scoring_protocol_version": clean_meta["scoring_protocol_version"],
            "scorer_version": clean_meta["scorer_version"],
            "judgments_digest": clean_meta["judgments_digest"],
            "scores_digest": clean_meta["scores_digest"],
            "inventory_audit_digest": clean_meta["inventory_audit_digest"],
            "report_digest": report.report_digest,
            "lock_digest_externalized": True,
            "outputs": outputs_lock,
        }
        lock_bytes = audit_common.canonical_json_bytes(lock_payload) + b"\n"
        lock_stage = stage_dir / "analysis-lock.json"
        _write_stage_file(lock_stage, lock_bytes)
        lock_sha = audit_common.sha256_file(lock_stage)
        if lock_sha != audit_common.sha256_bytes(lock_bytes):
            raise ReportError(
                "stage_digest_mismatch", "analysis-lock.json"
            ) from None

        verify_published_outputs(stage_dir, expected_lock_sha256=lock_sha)
        _pre_publish_hook(stage_dir, target_dir)

        try:
            os.replace(stage_dir, target_dir)
        except OSError:
            raise ReportError("atomic_publish_failed", "output_dir") from None
        published = True
        stage_dir = None
    finally:
        _safe_remove_stage_dir(
            stage_dir, expected_parent=target_dir.parent, published=published
        )

    return ExportReceipt(
        output_dir=target_dir,
        files=MappingProxyType({f: target_dir / f for f in OUTPUT_FILES}),
        output_sha256=MappingProxyType(output_sha256),
        analysis_lock_sha256=lock_sha,
        report_digest=report.report_digest,
    )


def verify_published_outputs(
    output_dir: Path,
    *,
    expected_lock_sha256: str | None = None,
) -> Row:
    """Verify exact 6 published files, raw-byte SHA-256s, & external lock."""
    root = Path(output_dir)
    try:
        audit_common.reject_symlink_components(root)
    except ValueError:
        raise ReportError("invalid_output_dir", "output_dir") from None
    try:
        st = root.lstat()
    except OSError:
        raise ReportError("invalid_output_dir", "output_dir") from None
    if not stat.S_ISDIR(st.st_mode):
        raise ReportError("invalid_output_dir", "output_dir") from None

    present = sorted(p.name for p in root.iterdir())
    if set(present) != set(OUTPUT_FILES) or len(present) != len(OUTPUT_FILES):
        raise ReportError("output_file_set_mismatch", "output_dir") from None
    for fname in OUTPUT_FILES:
        fst = (root / fname).lstat()
        if not stat.S_ISREG(fst.st_mode):
            raise ReportError("invalid_output_file", fname) from None

    lock_path = root / "analysis-lock.json"
    try:
        lock_bytes = lock_path.read_bytes()
    except OSError:
        raise ReportError("unreadable_output", "analysis-lock.json") from None
    if b"\r" in lock_bytes or not lock_bytes.endswith(b"\n"):
        raise ReportError("invalid_format", "analysis-lock.json") from None
    actual_lock_sha = audit_common.sha256_bytes(lock_bytes)
    if expected_lock_sha256 is not None:
        exp_sha = _req_sha256(expected_lock_sha256, "expected_lock_sha256")
        if actual_lock_sha != exp_sha:
            raise ReportError(
                "analysis_lock_digest_mismatch", "analysis-lock.json"
            ) from None

    try:
        lock_obj = audit_common.load_strict_json_bytes(lock_bytes)
    except audit_common.StrictJsonError:
        raise ReportError("invalid_format", "analysis-lock.json") from None
    if not isinstance(lock_obj, Mapping):
        raise ReportError("invalid_format", "analysis-lock.json") from None
    if set(lock_obj.keys()) & _LOCK_SELF_HASH_KEYS:
        raise ReportError(
            "self_referential_lock_digest", "analysis-lock.json"
        ) from None
    _req_closed(lock_obj, _ANALYSIS_LOCK_FILE_KEYS, "analysis-lock.json")
    if (
        _req_int(
            lock_obj["schema_version"], "analysis-lock.json.schema_version"
        )
        != SCHEMA_VERSION
    ):
        raise ReportError(
            "invalid_format", "analysis-lock.json.schema_version"
        ) from None
    if lock_obj["lock_protocol_version"] != LOCK_PROTOCOL_VERSION:
        raise ReportError(
            "invalid_format", "analysis-lock.json.lock_protocol_version"
        ) from None
    if lock_obj["lock_digest_externalized"] is not True:
        raise ReportError(
            "invalid_format", "analysis-lock.json.lock_digest_externalized"
        ) from None
    lock_rep_dig = _req_sha256(
        lock_obj["report_digest"], "analysis-lock.json.report_digest"
    )
    _validate_selected_rev_locks(lock_obj["selected_revisions"])

    outputs = lock_obj["outputs"]
    if not isinstance(outputs, Mapping) or set(outputs.keys()) != set(
        DATA_OUTPUT_FILES
    ):
        raise ReportError(
            "invalid_format", "analysis-lock.json.outputs"
        ) from None

    cov_obj: Mapping[str, Any] | None = None
    for fname in DATA_OUTPUT_FILES:
        entry = _req_closed(
            outputs[fname], _OUTPUT_ENTRY_KEYS, f"outputs.{fname}"
        )
        try:
            raw = (root / fname).read_bytes()
        except OSError:
            raise ReportError("unreadable_output", fname) from None
        if audit_common.sha256_bytes(raw) != entry["sha256"]:
            raise ReportError("output_digest_mismatch", fname) from None
        blen = entry["byte_length"]
        if isinstance(blen, bool) or blen != len(raw):
            raise ReportError("output_length_mismatch", fname) from None
        if b"\r" in raw:
            raise ReportError("invalid_jsonl_format", fname) from None
        if fname.endswith(".jsonl"):
            rcnt = entry["row_count"]
            if isinstance(rcnt, bool) or not isinstance(rcnt, int) or rcnt < 0:
                raise ReportError(
                    "output_row_count_mismatch", fname
                ) from None
            if raw == b"":
                lines: list[bytes] = []
            else:
                if not raw.endswith(b"\n"):
                    raise ReportError("invalid_jsonl_format", fname) from None
                lines = raw[:-1].split(b"\n")
                if any(ln == b"" for ln in lines):
                    raise ReportError("invalid_jsonl_format", fname) from None
            if len(lines) != rcnt:
                raise ReportError(
                    "output_row_count_mismatch", fname
                ) from None
            for ln in lines:
                try:
                    parsed_ln = audit_common.load_strict_json_bytes(ln)
                except audit_common.StrictJsonError:
                    raise ReportError("invalid_format", fname) from None
                if not isinstance(parsed_ln, Mapping):
                    raise ReportError("invalid_format", fname) from None
        else:
            if not raw.endswith(b"\n"):
                raise ReportError("invalid_format", fname) from None
            try:
                parsed_cov = audit_common.load_strict_json_bytes(raw)
            except audit_common.StrictJsonError:
                raise ReportError("invalid_format", fname) from None
            if not isinstance(parsed_cov, Mapping):
                raise ReportError("invalid_format", fname) from None
            cov_obj = parsed_cov

    if (
        cov_obj is None
        or cov_obj.get("report_digest") != lock_rep_dig
        or cov_obj.get("experiment_id") != lock_obj["experiment_id"]
        or cov_obj.get("plan_digest") != lock_obj["plan_digest"]
    ):
        raise ReportError("report_digest_mismatch", "coverage.json") from None

    return _freeze_clean(
        {
            "verified": True,
            "analysis_lock_sha256": actual_lock_sha,
            "outputs": outputs,
            "report_digest": lock_rep_dig,
        }
    )


# ---------------------------------------------------------------------------
# 6. End-to-end 5-flag pipeline loader & orchestrator
# ---------------------------------------------------------------------------


def _read_strict_json_file(path: Path, label: str) -> tuple[Any, str]:
    if isinstance(path, str) and not path.strip():
        raise ReportError("unreadable_input", label) from None
    p = Path(path)
    if not p.parts or str(p).strip() in ("", "."):
        raise ReportError("unreadable_input", label) from None
    try:
        audit_common.reject_symlink_components(p)
        st = p.lstat()
    except (OSError, ValueError):
        raise ReportError("unreadable_input", label) from None
    if not stat.S_ISREG(st.st_mode):
        raise ReportError("unreadable_input", label) from None
    try:
        raw = p.read_bytes()
    except OSError:
        raise ReportError("unreadable_input", label) from None
    digest = audit_common.sha256_bytes(raw)
    try:
        parsed = audit_common.load_strict_json_bytes(raw)
    except audit_common.StrictJsonError:
        raise ReportError("invalid_json", label) from None
    return parsed, digest


def _build_comp_spec_for_eligibility(
    plan: Row,
    comp: Row,
    override: Mapping[str, Any] | None,
) -> dict[str, Any]:
    arms_by_id = {str(a["arm_id"]): a for a in plan["arms"]}
    arm_a = arms_by_id[str(comp["arm_a_id"])]
    comp_id = str(comp["comparison_id"])
    spec: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "comparison_id": comp_id,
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
    if override is not None:
        opath = f"evidence.comparison_specs.{_safe_key(comp_id)}"
        if not isinstance(override, Mapping):
            raise ReportError("invalid_format", opath) from None
        for k in override:
            if isinstance(k, str) and k in _COMP_SPEC_IMMUTABLE:
                raise ReportError(
                    "immutable_plan_field_override",
                    _join(opath, _safe_key(k)),
                ) from None
        _req_closed(
            override, frozenset(), opath, optional=_COMP_SPEC_ALLOWED_OPT
        )
        for k, v in override.items():
            spec[str(k)] = v
    return spec


def _index_evidence_witnesses_and_attestations(
    plan: Row, ev_obj: Mapping[str, Any]
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[tuple[str, str], list[dict[str, Any]]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    exp_id = str(plan["experiment_id"])
    planned_batches = frozenset(str(b) for b in plan["batches"])
    planned_cells = frozenset(str(c["cell_id"]) for c in plan["cells"])

    wit_by_ref: dict[str, dict[str, Any]] = {}
    wit_parsed_by_ref: dict[str, dict[str, Any]] = {}
    wit_by_part: dict[tuple[str, str], list[dict[str, Any]]] = {}
    raw_wits_all: list[dict[str, Any]] = []
    if ev_obj.get("witnesses") is not None:
        wseq = _req_seq(ev_obj["witnesses"], "evidence.witnesses")
        for idx, raw_w in enumerate(wseq):
            wpath = f"evidence.witnesses[{idx}]"
            try:
                parsed_w, plain_w = c5_audit._parse_witness(
                    raw_w, forbid_bot_fields=False
                )
            except c5_audit.AuditError as exc:
                raise ReportError(exc.code, f"{wpath}.{exc.path}") from None
            if parsed_w["experiment_id"] != exp_id:
                raise ReportError(
                    "experiment_id_mismatch", f"{wpath}.experiment_id"
                ) from None
            bid = str(parsed_w["batch_id"])
            if bid not in planned_batches:
                raise ReportError(
                    "unknown_batch_id", f"{wpath}.batch_id"
                ) from None
            wref = str(parsed_w["witness_ref"])
            if wref in wit_by_ref:
                if audit_common.canonical_json_digest(
                    wit_by_ref[wref]
                ) != audit_common.canonical_json_digest(plain_w):
                    raise ReportError("duplicate_witness_ref", wpath) from None
            else:
                wit_by_ref[wref] = plain_w
                wit_parsed_by_ref[wref] = parsed_w
                ex = str(parsed_w.get("executor_repo") or "bot")
                wit_by_part.setdefault((ex, bid), []).append(plain_w)
                raw_wits_all.append(plain_w)

    raw_atts_all: list[dict[str, Any]] = []
    if ev_obj.get("attestations") is not None:
        aseq = _req_seq(ev_obj["attestations"], "evidence.attestations")
        try:
            parsed_atts = c5_audit._parse_attestations(
                aseq, forbid_bot_fields=False
            )
        except c5_audit.AuditError as exc:
            raise ReportError(
                exc.code, f"evidence.attestations.{exc.path}"
            ) from None
        for idx, (patt, raw_a) in enumerate(zip(parsed_atts, aseq)):
            apath = f"evidence.attestations[{idx}]"
            if patt["experiment_id"] != exp_id:
                raise ReportError(
                    "experiment_id_mismatch", f"{apath}.experiment_id"
                ) from None
            if patt["cell_id"] not in planned_cells:
                raise ReportError(
                    "unknown_cell_id", f"{apath}.cell_id"
                ) from None
            if (
                patt["batch_id"] is not None
                and patt["batch_id"] not in planned_batches
            ):
                raise ReportError(
                    "unknown_batch_id", f"{apath}.batch_id"
                ) from None
            raw_atts_all.append(_thaw_clean(raw_a, apath))

    return (
        wit_by_ref,
        wit_parsed_by_ref,
        wit_by_part,
        raw_wits_all,
        raw_atts_all,
    )


def _resolve_pack_registry_entries(
    plan: Row,
    raw_registry: Sequence[Any],
    base_dir: Path,
    *,
    wit_by_ref: Mapping[str, dict[str, Any]],
    wit_by_part: Mapping[tuple[str, str], Sequence[dict[str, Any]]],
    evidence_attestations: Sequence[dict[str, Any]],
) -> tuple[
    list[Any],
    dict[tuple[str, str, int, str], tuple[c5_reader.Pack, c5_audit.Audit]],
]:
    """Audit on-disk pack_relpath entries without premature fact override."""
    resolved: list[Any] = []
    pack_index: dict[
        tuple[str, str, int, str], tuple[c5_reader.Pack, c5_audit.Audit]
    ] = {}
    parts = c5_plan.partition_cells(plan)
    for idx, entry in enumerate(raw_registry):
        if isinstance(entry, Mapping) and "pack_relpath" in entry:
            epath = f"deliveries.registry[{idx}]"
            obj = _req_closed(
                entry, _PACK_ENTRY_REQ, epath, optional=_PACK_ENTRY_OPT
            )
            rel = obj["pack_relpath"]
            if (
                not isinstance(rel, str)
                or not rel
                or rel.startswith("/")
                or ".." in Path(rel).parts
            ):
                raise ReportError(
                    "invalid_format", f"{epath}.pack_relpath"
                ) from None
            pack_root = base_dir / rel
            reg = obj["registration"]
            if not isinstance(reg, Mapping):
                raise ReportError(
                    "invalid_format", f"{epath}.registration"
                ) from None
            bid = _req_id(
                reg.get("batch_id"), f"{epath}.registration.batch_id"
            )
            ex_reg = "bot"
            inline_wit = obj.get("witness")
            wref_opt = _opt_id(obj.get("witness_ref"), f"{epath}.witness_ref")
            matched_ev_wit: dict[str, Any] | None = None
            if wref_opt is not None:
                matched_ev_wit = wit_by_ref.get(wref_opt)
                if matched_ev_wit is None and inline_wit is None:
                    raise ReportError(
                        "missing_witness", f"{epath}.witness_ref"
                    ) from None
            elif inline_wit is None:
                cands_w = wit_by_part.get((ex_reg, bid), ())
                if len(cands_w) == 1:
                    matched_ev_wit = cands_w[0]
                else:
                    raise ReportError("missing_witness", epath) from None
            if inline_wit is not None:
                if not isinstance(inline_wit, Mapping):
                    raise ReportError(
                        "invalid_format", f"{epath}.witness"
                    ) from None
                if matched_ev_wit is not None:
                    if audit_common.canonical_json_digest(
                        _thaw_clean(inline_wit, f"{epath}.witness")
                    ) != audit_common.canonical_json_digest(matched_ev_wit):
                        raise ReportError(
                            "witness_mismatch", f"{epath}.witness"
                        ) from None
                chosen_wit: Mapping[str, Any] = inline_wit
            else:
                assert matched_ev_wit is not None
                chosen_wit = matched_ev_wit

            inline_atts = _req_seq(
                obj.get("attestations", ()), f"{epath}.attestations"
            )
            obs_reg = _opt_id(
                reg.get("observation_id"),
                f"{epath}.registration.observation_id",
            )
            assigned = parts.get((ex_reg, bid), ())
            try:
                pack = c5_reader.read_batch(pack_root, reg, assigned)
            except c5_reader.ReaderError as exc:
                raise ReportError(exc.code, exc.path) from None

            pack_cell_ids = {str(s["cell_id"]) for s in pack.scenarios}
            pack_run_ids = {str(r["run_id"]) for r in pack.runs}
            combined_atts: list[Any] = list(inline_atts)
            seen_att_ids = {
                str(a["attestation_id"])
                for a in inline_atts
                if isinstance(a, Mapping) and "attestation_id" in a
            }
            for ev_att in evidence_attestations:
                if ev_att.get("batch_id") not in (None, bid):
                    continue
                if (
                    obs_reg is not None
                    and ev_att.get("observation_id") not in (None, obs_reg)
                ):
                    continue
                if ev_att.get("cell_id") not in pack_cell_ids:
                    continue
                att_rid = ev_att.get("run_id")
                if att_rid is not None and att_rid not in pack_run_ids:
                    continue
                aid_ev = str(ev_att["attestation_id"])
                if aid_ev not in seen_att_ids:
                    seen_att_ids.add(aid_ev)
                    combined_atts.append(ev_att)

            try:
                aud = c5_audit.audit_batch(
                    pack, chosen_wit, tuple(combined_atts)
                )
            except c5_audit.AuditError as exc:
                raise ReportError(exc.code, exc.path) from None

            pkey = (
                aud.executor_repo,
                aud.batch_id,
                aud.batch_revision,
                pack.raw_manifest_sha256,
            )
            pack_index.setdefault(pkey, (pack, aud))

            reg_kwargs: dict[str, Any] = {
                "audit": aud,
                "manifest_raw_sha256": pack.raw_manifest_sha256,
                "exported_ts": str(pack.manifest["exported_ts"]),
                "cutoff_ts": str(pack.manifest["cutoff_ts"]),
            }
            for scalar_k in (
                "prior_manifest_sha256",
                "prior_observation_manifest_sha256",
                "revision_reason",
            ):
                auth_v = pack.manifest[scalar_k]
                if scalar_k in obj:
                    wrap_v = obj[scalar_k]
                    if type(wrap_v) is not type(auth_v) or wrap_v != auth_v:
                        raise ReportError(
                            "pack_manifest_mismatch", f"{epath}.{scalar_k}"
                        ) from None
                reg_kwargs[scalar_k] = auth_v
            for list_k in ("revision_evidence_refs", "changed_cell_ids"):
                auth_seq = tuple(str(x) for x in pack.manifest[list_k])
                auth_sorted = sorted(auth_seq)
                if list_k in obj:
                    raw_wrap = obj[list_k]
                    if (
                        isinstance(raw_wrap, (str, bytes, bytearray))
                        or not isinstance(raw_wrap, Sequence)
                        or any(not isinstance(x, str) for x in raw_wrap)
                    ):
                        raise ReportError(
                            "pack_manifest_mismatch", f"{epath}.{list_k}"
                        ) from None
                    wrap_list = list(raw_wrap)
                    if (
                        len(wrap_list) != len(set(wrap_list))
                        or sorted(wrap_list) != auth_sorted
                    ):
                        raise ReportError(
                            "pack_manifest_mismatch", f"{epath}.{list_k}"
                        ) from None
                reg_kwargs[list_k] = auth_seq
            for opt_k in (
                "visible_changed_cell_ids",
                "fact_latest_ts",
                "fact_timing_verified",
                "new_execution_detected",
                "root_cause_scope",
                "root_cause_verified",
                "root_cause_affected_batches",
                "known_defective",
                "defect_reason",
                "registration_id",
            ):
                if opt_k in obj:
                    reg_kwargs[opt_k] = obj[opt_k]
            try:
                reg_row = c5_revisions.build_registry_entry(**reg_kwargs)
            except c5_revisions.RevisionError as exc:
                raise ReportError(exc.code, exc.path) from None
            resolved.append(reg_row)
        else:
            resolved.append(entry)
    return resolved, pack_index


def _compute_prior_lock_impact(
    plan: Row,
    prior_lock: Any,
    selected_revs: Rows,
) -> tuple[str, list[str]]:
    try:
        prior_digest = c5_revisions.verify_analysis_lock_integrity(
            prior_lock, "deliveries.prior_lock"
        )
    except c5_revisions.RevisionError as exc:
        raise ReportError(exc.code, exc.path) from None
    prior_plain = (
        prior_lock.to_dict()
        if isinstance(prior_lock, c5_revisions.AnalysisLock)
        else _thaw_clean(prior_lock, "deliveries.prior_lock")
    )
    if (
        prior_plain["experiment_id"] != plan["experiment_id"]
        or prior_plain["plan_digest"] != plan["plan_digest"]
    ):
        raise ReportError("plan_mismatch", "deliveries.prior_lock") from None

    prior_by_part: dict[tuple[str, str], Mapping[str, Any]] = {
        (str(p["executor_repo"]), str(p["batch_id"])): p
        for p in prior_plain["locked_partitions"]
    }
    parts = c5_plan.partition_cells(plan)
    changes: list[Any] = []
    for sr in selected_revs:
        pk = (str(sr["executor_repo"]), str(sr["batch_id"]))
        prev = prior_by_part.get(pk)
        if sr["common_cause_isolated"] or sr["isolated"]:
            changes.append(sr)
            continue
        if prev is None or (
            prev["manifest_sha256"] != sr["manifest_sha256"]
            or prev["batch_revision"] != sr["selected_revision"]
        ):
            chg_cids = list(sr["changed_cell_ids"])
            vis_cids = list(sr["visible_changed_cell_ids"])
            if not chg_cids:
                chg_cids = list(parts.get(pk, ()))
                vis_cids = list(chg_cids)
            if chg_cids:
                changes.append(
                    {
                        "executor_repo": pk[0],
                        "batch_id": pk[1],
                        "changed_cell_ids": chg_cids,
                        "visible_changed_cell_ids": vis_cids,
                        "common_cause_isolated": False,
                        "unique_runs": _thaw_clean(
                            sr["unique_runs"], "unique_runs"
                        ),
                    }
                )
    if not changes:
        return prior_digest, []
    try:
        imp_rows = c5_revisions.affected_comparisons(plan, tuple(changes))
    except c5_revisions.RevisionError as exc:
        raise ReportError(exc.code, exc.path) from None
    imp_ids = sorted({str(r["comparison_id"]) for r in imp_rows})
    return prior_digest, imp_ids


def _cross_check_cell_fact_against_inventory(
    cid: str,
    frow: Row,
    inv_disp: Row,
    exp_id: str,
    fpath: str,
) -> None:
    if frow.get("experiment_id") != exp_id or frow.get("cell_id") != cid:
        raise ReportError("cell_fact_delivery_mismatch", fpath) from None
    if not inv_disp["delivered"] or inv_disp["isolated"]:
        return
    if (
        inv_disp["selected_run_id"] is not None
        and frow.get("run_id") != inv_disp["selected_run_id"]
    ):
        raise ReportError(
            "cell_fact_delivery_mismatch", f"{fpath}.run_id"
        ) from None
    is_terminal = inv_disp["progress_state"] == "terminal"
    if inv_disp["output_version"] is not None:
        if is_terminal:
            if frow.get("output_version") != inv_disp["output_version"]:
                raise ReportError(
                    "cell_fact_delivery_mismatch", f"{fpath}.output_version"
                ) from None
        elif (
            frow.get("output_version") is not None
            and frow.get("output_version") != inv_disp["output_version"]
        ):
            raise ReportError(
                "cell_fact_delivery_mismatch", f"{fpath}.output_version"
            ) from None
    if is_terminal and inv_disp["output_digest"] is not None:
        if (
            "output_digest" not in frow
            or frow.get("output_digest") != inv_disp["output_digest"]
        ):
            raise ReportError(
                "cell_fact_delivery_mismatch", f"{fpath}.output_digest"
            ) from None
    elif "output_digest" in frow and (
        frow.get("output_digest") != inv_disp["output_digest"]
    ):
        raise ReportError(
            "cell_fact_delivery_mismatch", f"{fpath}.output_digest"
        ) from None
    if (
        inv_disp["observation_mode"] is not None
        and frow.get("observation_mode") != inv_disp["observation_mode"]
    ):
        raise ReportError(
            "cell_fact_delivery_mismatch", f"{fpath}.observation_mode"
        ) from None
    if (
        inv_disp["budget"] is not None
        and frow.get("budget_status") != inv_disp["budget"]
    ):
        raise ReportError(
            "cell_fact_delivery_mismatch", f"{fpath}.budget_status"
        ) from None
    if (
        inv_disp["progress_state"] is not None
        and frow.get("progress_state") != inv_disp["progress_state"]
    ):
        raise ReportError(
            "cell_fact_delivery_mismatch", f"{fpath}.progress_state"
        ) from None
    if (
        inv_disp["batch_revision"] is not None
        and frow.get("batch_revision") is not None
        and frow.get("batch_revision") != inv_disp["batch_revision"]
    ):
        raise ReportError(
            "cell_fact_delivery_mismatch", f"{fpath}.batch_revision"
        ) from None
    if (
        inv_disp["terminal_status"] is not None
        and frow.get("run_status") is not None
        and frow.get("run_status") != inv_disp["terminal_status"]
    ):
        raise ReportError(
            "cell_fact_delivery_mismatch", f"{fpath}.run_status"
        ) from None


def run_pipeline(
    *,
    manifest_path: Path,
    deliveries_path: Path,
    evidence_path: Path,
    judgments_path: Path,
    output_dir: Path,
) -> ExportReceipt:
    """Execute full C5 offline audit & unified report pipeline."""
    _validate_output_dir(
        output_dir,
        (
            Path(manifest_path),
            Path(deliveries_path),
            Path(evidence_path),
            Path(judgments_path),
        ),
    )
    man_raw, man_sha = _read_strict_json_file(manifest_path, "manifest")
    del_raw, del_sha = _read_strict_json_file(deliveries_path, "deliveries")
    ev_raw, ev_sha = _read_strict_json_file(evidence_path, "evidence")
    jdg_raw, jdg_sha = _read_strict_json_file(judgments_path, "judgments")

    plan = validate_plan_input(man_raw, "manifest")
    exp_id = str(plan["experiment_id"])
    planned_cells = frozenset(str(c["cell_id"]) for c in plan["cells"])
    planned_comp_ids = frozenset(
        str(c["comparison_id"]) for c in plan["comparisons"]
    )
    planned_pair_keys = frozenset(
        f"{c['comparison_id']}:{p['left_cell_id']}:{p['right_cell_id']}"
        for c in plan["comparisons"]
        for p in c["planned_cell_pairs"]
    )

    # 1. Pre-validate evidence envelope & independent witnesses/attestations
    _scan_safety(ev_raw, "evidence")
    _reject_legacy_shape(ev_raw, "evidence")
    ev_obj = _req_closed(
        ev_raw, _EVIDENCE_REQ, "evidence", optional=_EVIDENCE_OPT
    )
    if (
        _req_int(ev_obj["schema_version"], "evidence.schema_version")
        != SCHEMA_VERSION
    ):
        raise ReportError("invalid_format", "evidence.schema_version") from (
            None
        )
    if _req_id(ev_obj["experiment_id"], "evidence.experiment_id") != exp_id:
        raise ReportError(
            "experiment_id_mismatch", "evidence.experiment_id"
        ) from None
    (
        wit_by_ref,
        wit_parsed_by_ref,
        wit_by_part,
        raw_wits_all,
        raw_atts_all,
    ) = _index_evidence_witnesses_and_attestations(plan, ev_obj)

    # 2. Validate deliveries & run revision selection + cross-batch inventory
    _scan_safety(del_raw, "deliveries")
    _reject_legacy_shape(del_raw, "deliveries")
    del_obj = _req_closed(
        del_raw, _DELIVERIES_REQ, "deliveries", optional=_DELIVERIES_OPT
    )
    if (
        _req_int(del_obj["schema_version"], "deliveries.schema_version")
        != SCHEMA_VERSION
    ):
        raise ReportError(
            "invalid_format", "deliveries.schema_version"
        ) from None
    if (
        _req_id(del_obj["experiment_id"], "deliveries.experiment_id")
        != exp_id
    ):
        raise ReportError(
            "experiment_id_mismatch", "deliveries.experiment_id"
        ) from None
    contract_sha = _req_sha256(
        del_obj["contract_manifest_sha256"],
        "deliveries.contract_manifest_sha256",
    )
    report_ver = _req_id(
        del_obj.get("report_version", "report-v1"),
        "deliveries.report_version",
    )

    raw_reg = _req_seq(del_obj["registry"], "deliveries.registry")
    raw_sel = _req_seq(del_obj["selection"], "deliveries.selection")
    resolved_reg, pack_index = _resolve_pack_registry_entries(
        plan,
        raw_reg,
        Path(deliveries_path).parent,
        wit_by_ref=wit_by_ref,
        wit_by_part=wit_by_part,
        evidence_attestations=raw_atts_all,
    )
    try:
        selected_revs = c5_revisions.select_revisions(
            plan, tuple(resolved_reg), tuple(raw_sel)
        )
        inv_audit = c5_inventory.reconcile_selected(
            plan,
            selected_revs,
            global_integrity=del_obj.get("global_integrity"),
        )
    except (c5_revisions.RevisionError, c5_inventory.InventoryError) as exc:
        raise ReportError(exc.code, exc.path) from None

    prior_lock_digest: str | None = None
    impacted_comparisons: list[str] = []
    if del_obj.get("prior_lock") is not None:
        prior_lock_digest, impacted_comparisons = _compute_prior_lock_impact(
            plan, del_obj["prior_lock"], selected_revs
        )

    # Extract cell facts & verified deliveries ONLY from uniquely selected
    # usable revisions; cross-check contract_manifest_sha256 & witnesses.
    extracted_facts: dict[str, Row] = {}
    selected_deliveries: list[Row] = []
    selected_wit_refs_by_part: dict[tuple[str, str], str] = {}
    selected_deliv_by_part: dict[tuple[str, str], Mapping[str, Any]] = {}
    selected_deliv_by_wref: dict[str, Mapping[str, Any]] = {}
    for sr in selected_revs:
        sr_codes = {str(r["code"]) for r in sr["reasons"]}
        sr_deliv = sr["delivery"]
        sr_disps = (
            sr_deliv.get("dispositions")
            if isinstance(sr_deliv, Mapping)
            else None
        )
        sr_pure_synth = (
            sr["explicitly_selected"] is True
            and not sr["usable"]
            and not sr["selected"]
            and not sr["isolated"]
            and not sr["common_cause_isolated"]
            and not sr["known_defective"]
            and not sr["new_conclusion_allowed"]
            and sr_codes == {"synthetic_observation"}
            and isinstance(sr_deliv, Mapping)
            and isinstance(sr_disps, Mapping)
            and bool(sr_disps)
            and all(
                isinstance(cs, Mapping)
                and cs.get("observation_mode") == "synthetic"
                and cs.get("admitted") is False
                for cs in sr_disps.values()
            )
        )
        if not (sr["usable"] and sr["selected"]) and not sr_pure_synth:
            continue
        ex = str(sr["executor_repo"])
        bid = str(sr["batch_id"])
        srev = sr["selected_revision"]
        msha = sr["manifest_sha256"]
        deliv_payload = sr["delivery"]
        if isinstance(deliv_payload, Mapping):
            selected_deliveries.append(deliv_payload)
            selected_deliv_by_part[(ex, bid)] = deliv_payload
            if isinstance(deliv_payload.get("witness_ref"), str):
                wref_sel = str(deliv_payload["witness_ref"])
                selected_wit_refs_by_part[(ex, bid)] = wref_sel
                selected_deliv_by_wref[wref_sel] = deliv_payload
            if ex == "bot":
                d_csha = deliv_payload.get("contract_manifest_sha256")
                if d_csha is not None and d_csha != contract_sha:
                    raise ReportError(
                        "contract_manifest_mismatch",
                        "deliveries.contract_manifest_sha256",
                    ) from None
        if srev is not None and msha is not None:
            pair_pack = pack_index.get((ex, bid, int(srev), str(msha)))
            if pair_pack is not None:
                pack, aud = pair_pack
                if ex == "bot":
                    p_csha = pack.manifest.get("contract_manifest_sha256")
                    if p_csha != contract_sha:
                        raise ReportError(
                            "contract_manifest_mismatch",
                            "deliveries.contract_manifest_sha256",
                        ) from None
                for sc in pack.scenarios:
                    cid = str(sc["cell_id"])
                    try:
                        extracted_facts[cid] = (
                            c5_eligibility.extract_cell_facts(
                                pack, cid, audit=aud
                            )
                        )
                    except c5_eligibility.EligibilityError as exc:
                        raise ReportError(exc.code, exc.path) from None

    # Cross-check evidence witnesses against selected pre-audited deliveries
    for raw_w in raw_wits_all:
        w_ex = str(raw_w.get("executor_repo") or "bot")
        w_bid = str(raw_w["batch_id"])
        w_ref = str(raw_w["witness_ref"])
        sel_wref = selected_wit_refs_by_part.get((w_ex, w_bid))
        if sel_wref is not None and sel_wref != w_ref:
            # Allow multi-revision witness archives when pack_index used them
            if not any(
                k[0] == w_ex and k[1] == w_bid for k in pack_index
            ):
                raise ReportError(
                    "witness_mismatch", "evidence.witnesses"
                ) from None
        parsed_w = wit_parsed_by_ref.get(w_ref)
        sel_deliv = selected_deliv_by_part.get((w_ex, w_bid))
        if sel_deliv is None or sel_deliv.get("witness_ref") != w_ref:
            sel_deliv = selected_deliv_by_wref.get(w_ref)
        if (
            parsed_w is not None
            and sel_deliv is not None
            and sel_deliv.get("witness_ref") == w_ref
            and sel_deliv.get("witness_verified") is True
        ):
            wit_untrusted = (
                parsed_w["revoked"] is True
                or parsed_w["self_signed"] is True
                or parsed_w["derived_from_exporter"] is True
                or parsed_w["boundary_clear"] is False
                or parsed_w["boundary_status"] != "closed"
            )
            if wit_untrusted:
                raise ReportError(
                    "witness_trust_mismatch", "evidence.witnesses"
                ) from None

    # 3. Validate cell facts & run score-independent eligibility checks
    cell_facts: dict[str, Row] = dict(extracted_facts)
    if "cell_facts" in ev_obj and ev_obj["cell_facts"] is not None:
        ev_facts = _validate_cell_facts_map(
            ev_obj["cell_facts"], planned_cells, "evidence.cell_facts"
        )
        for clean_cid, frow in ev_facts.items():
            fpath = f"evidence.cell_facts.{_safe_key(clean_cid)}"
            _cross_check_cell_fact_against_inventory(
                clean_cid,
                frow,
                inv_audit.dispositions[clean_cid],
                exp_id,
                fpath,
            )
            if clean_cid in extracted_facts:
                if audit_common.canonical_json_digest(
                    _thaw_clean(extracted_facts[clean_cid], fpath)
                ) != audit_common.canonical_json_digest(
                    _thaw_clean(frow, fpath)
                ):
                    raise ReportError(
                        "cell_fact_delivery_mismatch", fpath
                    ) from None
            else:
                cell_facts[clean_cid] = frow

    comp_overrides = ev_obj.get("comparison_specs") or {}
    if not isinstance(comp_overrides, Mapping):
        raise ReportError(
            "invalid_format", "evidence.comparison_specs"
        ) from None
    for k_co in comp_overrides:
        ck_co = _req_id(
            k_co, f"evidence.comparison_specs.{_safe_key(k_co)}"
        )
        if ck_co not in planned_comp_ids:
            raise ReportError(
                "unknown_comparison_id",
                f"evidence.comparison_specs.{_safe_key(k_co)}",
            ) from None

    elig_by_pair: dict[
        tuple[str, str, str], c5_eligibility.EligibilityResult
    ] = {}
    if "eligibility_results" in ev_obj and ev_obj["eligibility_results"]:
        for idx, er in enumerate(
            _req_seq(
                ev_obj["eligibility_results"], "evidence.eligibility_results"
            )
        ):
            try:
                c5_eligibility.verify_eligibility_integrity(
                    er, f"evidence.eligibility_results[{idx}]"
                )
            except c5_eligibility.EligibilityError as exc:
                raise ReportError(exc.code, exc.path) from None
            pkey = (
                str(er["comparison_id"]),
                str(er["left_cell_id"]),
                str(er["right_cell_id"]),
            )
            elig_by_pair[pkey] = er

    for comp in plan["comparisons"]:
        cid_c = str(comp["comparison_id"])
        spec = _build_comp_spec_for_eligibility(
            plan, comp, comp_overrides.get(cid_c)
        )
        for pair in comp["planned_cell_pairs"]:
            lid = str(pair["left_cell_id"])
            rid = str(pair["right_cell_id"])
            pkey = (cid_c, lid, rid)
            if pkey not in elig_by_pair and (
                lid in cell_facts and rid in cell_facts
            ):
                try:
                    elig_by_pair[pkey] = c5_eligibility.compare_facts(
                        spec, cell_facts[lid], cell_facts[rid]
                    )
                except c5_eligibility.EligibilityError as exc:
                    raise ReportError(exc.code, exc.path) from None

    # 4. Validate private judgments, reuse decisions, goal & pair verdicts
    _scan_safety(jdg_raw, "judgments")
    _reject_legacy_shape(jdg_raw, "judgments")
    jdg_obj = _req_closed(
        jdg_raw, _JUDGMENTS_REQ, "judgments", optional=_JUDGMENTS_OPT
    )
    if (
        _req_int(jdg_obj["schema_version"], "judgments.schema_version")
        != SCHEMA_VERSION
    ):
        raise ReportError(
            "invalid_format", "judgments.schema_version"
        ) from None
    if _req_id(jdg_obj["experiment_id"], "judgments.experiment_id") != exp_id:
        raise ReportError(
            "experiment_id_mismatch", "judgments.experiment_id"
        ) from None

    scores_digest: str | None = None
    goal_recs_list: list[Row] = []
    single_recs_list: list[Row] = []
    joint_recs_list: list[Row] = []
    if jdg_obj.get("scores_document") is not None:
        try:
            sdoc = c5_scoring.validate_scores_document(
                jdg_obj["scores_document"]
            )
        except c5_scoring.ScoringError as exc:
            raise ReportError(exc.code, exc.path) from None
        scores_digest = sdoc.scores_digest
        goal_recs_list.extend(sdoc.goal)
        single_recs_list.extend(sdoc.single_answer)
        joint_recs_list.extend(sdoc.joint_blind)
    if jdg_obj.get("goal_records") is not None:
        goal_recs_list.extend(
            _req_seq(jdg_obj["goal_records"], "judgments.goal_records")
        )
    if jdg_obj.get("single_answer") is not None:
        sa_seq = _req_seq(jdg_obj["single_answer"], "judgments.single_answer")
        for s_idx, s_item in enumerate(sa_seq):
            spath = f"judgments.single_answer[{s_idx}]"
            if not isinstance(s_item, Mapping):
                raise ReportError("invalid_format", spath) from None
            _req_id(s_item.get("record_id"), f"{spath}.record_id")
            _req_id(s_item.get("cell_id"), f"{spath}.cell_id")
            single_recs_list.append(s_item)
    if jdg_obj.get("joint_blind") is not None:
        jb_seq = _req_seq(jdg_obj["joint_blind"], "judgments.joint_blind")
        for j_idx, j_item in enumerate(jb_seq):
            jpath = f"judgments.joint_blind[{j_idx}]"
            if not isinstance(j_item, Mapping):
                raise ReportError("invalid_format", jpath) from None
            _req_id(j_item.get("record_id"), f"{jpath}.record_id")
            _req_id(j_item.get("comparison_id"), f"{jpath}.comparison_id")
            _req_id(j_item.get("left_cell_id"), f"{jpath}.left_cell_id")
            _req_id(j_item.get("right_cell_id"), f"{jpath}.right_cell_id")
            joint_recs_list.append(j_item)

    invalidated_rec_ids: set[str] = set()
    if jdg_obj.get("reuse_pairs"):
        rp_seq = _req_seq(jdg_obj["reuse_pairs"], "judgments.reuse_pairs")
        for idx, item in enumerate(rp_seq):
            rm = _req_closed(
                item,
                frozenset({"previous", "current"}),
                f"judgments.reuse_pairs[{idx}]",
            )
            try:
                dec = c5_scoring.reuse_decision(rm["previous"], rm["current"])
            except c5_scoring.ScoringError as exc:
                raise ReportError(exc.code, exc.path) from None
            if not dec.reused:
                invalidated_rec_ids.add(dec.previous_record_id)

    verdicts_list: list[Any] = []
    pre_goal_cells: set[str] = set()
    if jdg_obj.get("goal_verdicts") is not None:
        for gv_idx, gv in enumerate(
            _req_seq(jdg_obj["goal_verdicts"], "judgments.goal_verdicts")
        ):
            gvpath = f"judgments.goal_verdicts[{gv_idx}]"
            try:
                c5_scoring.verify_goal_verdict_integrity(gv, gvpath)
            except c5_scoring.ScoringError as exc:
                raise ReportError(exc.code, exc.path) from None
            verdicts_list.append(gv)
            pre_goal_cells.add(str(gv["cell_id"]))

    goal_rec_by_cell: dict[str, Row] = {}
    for g_idx, gr in enumerate(goal_recs_list):
        gpath = f"judgments.goal_records[{g_idx}]"
        if not isinstance(gr, Mapping) or "cell_id" not in gr:
            raise ReportError("invalid_format", gpath) from None
        rid_g = _req_id(gr.get("record_id"), f"{gpath}.record_id")
        cid_g = _req_id(gr["cell_id"], f"{gpath}.cell_id")
        if cid_g not in planned_cells:
            raise ReportError("unknown_cell_id", f"{gpath}.cell_id") from None
        if rid_g in invalidated_rec_ids:
            continue
        if cid_g in goal_rec_by_cell:
            raise ReportError("duplicate_goal_record", gpath) from None
        goal_rec_by_cell[cid_g] = gr

    comp_rule_ver = _req_id(
        jdg_obj.get("completion_rule_version", "goal-rule-v1"),
        "judgments.completion_rule_version",
    )
    comp_rule_dig = _req_sha256(
        jdg_obj.get(
            "completion_rule_digest",
            audit_common.canonical_json_digest({"rule": comp_rule_ver}),
        ),
        "judgments.completion_rule_digest",
    )
    unassigned_parts: set[tuple[str, str]] = set()
    for b_info in inv_audit.batches.values():
        if any(
            str(r["code"]) == "unassigned_dispatch_owner"
            for r in b_info["reasons"]
        ):
            unassigned_parts.add(
                (str(b_info["executor_repo"]), str(b_info["batch_id"]))
            )
    scen_by_id = {str(s["scenario_id"]): s for s in plan["scenarios"]}
    cell_by_id = {str(c["cell_id"]): c for c in plan["cells"]}

    def _auth_goal_cell(cid_a: str) -> tuple[dict[str, Any], dict[str, Any]]:
        cell_a = cell_by_id[cid_a]
        inv_d_a = inv_audit.dispositions[cid_a]
        sc_a = scen_by_id[str(cell_a["scenario_id"])]
        prog_a = inv_d_a["progress_state"] or "not_run"
        rstat_a = (
            inv_d_a["terminal_status"]
            if inv_d_a["terminal_status"] is not None
            else "unknown"
        )
        pk_a = (str(cell_a["executor_repo"]), str(cell_a["batch_id"]))
        if inv_d_a["disposition"] == "budget_violated":
            bstat_a = "violated"
        elif pk_a in unassigned_parts:
            bstat_a = "unverified"
        else:
            bstat_a = inv_d_a["budget"] or "unverified"
        obs_m_a = inv_d_a["observation_mode"] or "unknown"
        base_gc: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": exp_id,
            "cell_id": cid_a,
            "arm_id": str(cell_a["arm_id"]),
            "scenario_id": str(cell_a["scenario_id"]),
            "goal_id": str(sc_a["initial_goal_id"]),
            "goal_digest": str(sc_a["initial_goal_digest"]),
            "completion_rule_version": comp_rule_ver,
            "completion_rule_digest": comp_rule_dig,
            "progress_state": prog_a,
            "run_status": rstat_a,
            "budget_status": bstat_a,
            "budget_violation": bstat_a == "violated",
            "observation_mode": obs_m_a,
            "observation_verified": (
                obs_m_a == "observed" and inv_d_a["admitted"] is True
            ),
            "isolated": bool(inv_d_a["isolated"]),
            "run_id": inv_d_a["selected_run_id"],
            "output_version": inv_d_a["output_version"],
            "output_digest": inv_d_a["output_digest"],
        }
        imm_map = dict(base_gc)
        imm_map["batch_id"] = str(cell_a["batch_id"])
        imm_map["batch_revision"] = inv_d_a["batch_revision"]
        return base_gc, imm_map

    goal_cells_ov = jdg_obj.get("goal_cells") or {}
    if not isinstance(goal_cells_ov, Mapping):
        raise ReportError("invalid_format", "judgments.goal_cells") from None
    script_exit_flags: dict[str, bool] = {}
    validated_goal_meta: dict[str, dict[str, Any]] = {}
    for gcid, gval in goal_cells_ov.items():
        clean_gcid = _req_id(
            gcid, f"judgments.goal_cells.{_safe_key(gcid)}"
        )
        gcpath = f"judgments.goal_cells.{_safe_key(clean_gcid)}"
        if clean_gcid not in planned_cells:
            raise ReportError("unknown_cell_id", gcpath) from None
        gobj = _req_closed(
            gval,
            frozenset(),
            gcpath,
            optional=_GOAL_CELL_IMMUTABLE | _GOAL_CELL_ALLOWED_META,
        )
        _, imm_expected = _auth_goal_cell(clean_gcid)
        meta_out: dict[str, Any] = {}
        for k_g, v_g in gobj.items():
            if k_g in _GOAL_CELL_IMMUTABLE:
                exp_v = imm_expected[k_g]
                if type(v_g) is not type(exp_v) or v_g != exp_v:
                    raise ReportError(
                        "immutable_plan_field_override",
                        _join(gcpath, _safe_key(k_g)),
                    ) from None
            elif k_g == "script_exited_cleanly":
                if v_g is not None:
                    clean_sc_b = _req_bool(v_g, _join(gcpath, k_g))
                    script_exit_flags[clean_gcid] = clean_sc_b
                    meta_out[k_g] = clean_sc_b
                else:
                    meta_out[k_g] = None
            else:
                meta_out[k_g] = v_g
        validated_goal_meta[clean_gcid] = meta_out

    for cell in plan["cells"]:
        cid = str(cell["cell_id"])
        if cid in pre_goal_cells:
            continue
        gcell, _ = _auth_goal_cell(cid)
        extra_meta = validated_goal_meta.get(cid)
        if extra_meta:
            gcell.update(extra_meta)
        try:
            verdicts_list.append(
                c5_scoring.judge_goal(gcell, goal_rec_by_cell.get(cid))
            )
        except c5_scoring.ScoringError as exc:
            raise ReportError(exc.code, exc.path) from None

    pre_pair_keys: set[tuple[str, str, str]] = set()
    if jdg_obj.get("pair_verdicts") is not None:
        for pv_idx, pv in enumerate(
            _req_seq(jdg_obj["pair_verdicts"], "judgments.pair_verdicts")
        ):
            pvpath = f"judgments.pair_verdicts[{pv_idx}]"
            try:
                c5_scoring.verify_pair_verdict_integrity(pv, pvpath)
            except c5_scoring.ScoringError as exc:
                raise ReportError(exc.code, exc.path) from None
            verdicts_list.append(pv)
            pre_pair_keys.add(
                (
                    str(pv["comparison_id"]),
                    str(pv["left_cell_id"]),
                    str(pv["right_cell_id"]),
                )
            )

    eval_form = str(plan["evaluation_protocol"]["evaluation_form"])
    eval_proto_ver = str(plan["evaluation_protocol"]["protocol_version"])
    scorer_ver = str(plan["evaluation_protocol"]["scorer_version"])
    pair_envs = jdg_obj.get("pair_envelopes") or {}
    if not isinstance(pair_envs, Mapping):
        raise ReportError(
            "invalid_format", "judgments.pair_envelopes"
        ) from None
    for pe_key, pe_val in pair_envs.items():
        pe_path = f"judgments.pair_envelopes.{_safe_key(pe_key)}"
        if not isinstance(pe_key, str) or (
            pe_key not in planned_comp_ids and pe_key not in planned_pair_keys
        ):
            raise ReportError("unknown_comparison_id", pe_path) from None
        if not isinstance(pe_val, Mapping):
            raise ReportError("invalid_format", pe_path) from None
        for k_pe in pe_val:
            if isinstance(k_pe, str) and k_pe in _PAIR_ENV_IMMUTABLE:
                raise ReportError(
                    "immutable_plan_field_override",
                    _join(pe_path, _safe_key(k_pe)),
                ) from None
        _req_closed(
            pe_val, frozenset(), pe_path, optional=_PAIR_ENV_ALLOWED_OPT
        )

    valid_single = [
        r
        for r in single_recs_list
        if str(r.get("record_id", "")) not in invalidated_rec_ids
    ]
    valid_joint = [
        r
        for r in joint_recs_list
        if str(r.get("record_id", "")) not in invalidated_rec_ids
    ]
    for pkey, er in sorted(elig_by_pair.items()):
        verdicts_list.append(er)
        if pkey in pre_pair_keys:
            continue
        cid_c, lid, rid = pkey
        penv: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "eligibility": er,
            "evaluation_form": eval_form,
            "evaluation_protocol_version": eval_proto_ver,
            "scorer_version": scorer_ver,
        }
        full_pkey = f"{cid_c}:{lid}:{rid}"
        if cid_c in pair_envs:
            for k, v in pair_envs[cid_c].items():
                penv[str(k)] = v
        if full_pkey in pair_envs:
            for k, v in pair_envs[full_pkey].items():
                penv[str(k)] = v
        if eval_form == "single_answer":
            matching = tuple(
                r for r in valid_single if str(r.get("cell_id")) in (lid, rid)
            )
        else:
            matching = tuple(
                r
                for r in valid_joint
                if str(r.get("comparison_id")) == cid_c
                and str(r.get("left_cell_id")) == lid
                and str(r.get("right_cell_id")) == rid
            )
        try:
            verdicts_list.append(c5_scoring.attach_verdict(penv, matching))
        except c5_scoring.ScoringError as exc:
            raise ReportError(exc.code, exc.path) from None

    routing_rep: RoutingReport | None = None
    if ev_obj.get("routing_candidates") is not None:
        r_rc = _req_int(
            ev_obj.get("routing_repeat_count", 1),
            "evidence.routing_repeat_count",
            minimum=1,
        )
        routing_rep = evaluate_blind_routing(
            ev_obj["routing_candidates"],
            ev_obj.get("routing_observations", ()),
            jdg_obj.get("routing_labels", ()),
            repeat_count=r_rc,
            authorized_dispatch_agents=ev_obj.get(
                "authorized_dispatch_agents"
            ),
        )

    cs_proto = _req_enum(
        ev_obj.get("common_support_protocol", "require_identical"),
        _ALLOWED_COMMON_SUPPORT_PROTOCOLS,
        "evidence.common_support_protocol",
    )
    b_seed = _req_int(
        ev_obj.get("bootstrap_seed", DEFAULT_BOOTSTRAP_SEED),
        "evidence.bootstrap_seed",
        minimum=None,
    )
    b_reps = _req_int(
        ev_obj.get("bootstrap_reps", DEFAULT_BOOTSTRAP_REPS),
        "evidence.bootstrap_reps",
        minimum=1,
    )
    _validate_species_map(ev_obj.get("species_map"), "evidence.species_map")

    report = build_report(
        plan,
        inv_audit,
        tuple(verdicts_list),
        cell_facts=cell_facts,
        deliveries=tuple(selected_deliveries),
        script_exit_flags=script_exit_flags or None,
        routing_report=routing_rep,
        species_map=ev_obj.get("species_map"),
        common_support_protocol=cs_proto,
        bootstrap_seed=b_seed,
        bootstrap_reps=b_reps,
        report_version=report_ver,
    )

    raw_mats = ev_obj.get("material_digests")
    if raw_mats is None:
        mat_digests: dict[str, Any] = {}
    elif isinstance(raw_mats, Mapping):
        mat_digests = dict(raw_mats)
    else:
        raise ReportError(
            "invalid_format", "evidence.material_digests"
        ) from None
    selected_rev_locks = [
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
        for sr in selected_revs
    ]
    lock_meta = {
        "manifest_file_sha256": man_sha,
        "source_commits": del_obj["source_commits"],
        "contract_manifest_sha256": contract_sha,
        "selected_revisions": selected_rev_locks,
        "prior_lock_digest": prior_lock_digest,
        "impacted_comparisons": impacted_comparisons,
        "report_version": report_ver,
        "deliveries_digest": del_sha,
        "evidence_digest": ev_sha,
        "material_digests": mat_digests,
        "scoring_protocol_version": c5_scoring.SCORING_PROTOCOL_VERSION,
        "scorer_version": scorer_ver,
        "judgments_digest": jdg_sha,
        "scores_digest": scores_digest,
        "inventory_audit_digest": inv_audit.audit_digest,
    }
    return export_report(
        report,
        output_dir=output_dir,
        lock_meta=lock_meta,
        input_paths=(
            manifest_path,
            deliveries_path,
            evidence_path,
            judgments_path,
        ),
    )
