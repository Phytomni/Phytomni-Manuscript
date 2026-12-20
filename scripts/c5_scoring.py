"""Independent C5 score reuse, joint-blind adjudication, and goal verdicts.

Strictly stdlib-only (plus ``scripts.audit_common``, ``scripts.c5_audit``,
``scripts.c5_eligibility``, and ``scripts.c5_plan``) so the module imports
cleanly under ``python -S`` without third-party or Bot dependencies.

Implements P2a Task 26 (Spec sections 6.2, 6.4, 8.1, 9.1-9.2, 10.1-10.2,
11-12, R11, T25, and F5):
- Visible-materials canonical digest ``H({unit_kind, ordered_visible_parts,
  presentation_version})`` separating reviewer-visible content from non-visible
  background metadata (such as deployment evidence).
- Strict ``reuse_decision(previous, current)`` checking execution identity,
  output version/digest, visible materials, verified provenance, protocol,
  rubric, scorer/reviewer identity, gold, display position/order, blinding
  conditions, and revocation/dispute flags without ever overwriting prior IDs.
- Eligibility-first ``attach_verdict(pair, judgments)`` verifying Task 25
  ``EligibilityResult`` integrity before attaching single-answer or joint-blind
  verdicts, keeping valid zero scores distinct from unadjudicated ``None``,
  preventing multi-vote double counting, and enforcing ``real_eligible``.
- Independent single-arm ``judge_goal(cell, record)`` ensuring service/script
  success never implies goal completion and separating preference from goal.
- Strict three-section ``scores.json`` partitioning (``goal``,
  ``single_answer``, ``joint_blind``) and fail-closed Bot blind boundary checks
  ensuring scoring/gold/blinding data can never be exported back to Bot.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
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
from scripts import c5_audit
from scripts import c5_eligibility
from scripts import c5_plan

Row = Mapping[str, Any]
Rows = tuple[Row, ...]

SCHEMA_VERSION = 1
SCORING_PROTOCOL_VERSION = "c5-scoring-v1"

ALLOWED_UNIT_KINDS: frozenset[str] = frozenset(
    {"single_answer", "joint_blind", "goal"}
)
ALLOWED_EVALUATION_FORMS: frozenset[str] = frozenset(
    {"single_answer", "joint_blind"}
)
ALLOWED_EVALUATION_UNITS: frozenset[str] = (
    c5_plan.ALLOWED_COMPARISON_UNITS | frozenset({"goal"})
)
ALLOWED_SCORER_KINDS: frozenset[str] = frozenset(
    {"human", "automated", "hybrid"}
)
ALLOWED_RECORD_STATUSES: frozenset[str] = frozenset(
    {"final", "scored", "unadjudicated", "revoked", "disputed", "incomplete"}
)
FINAL_RECORD_STATUSES: frozenset[str] = frozenset({"final", "scored"})
ALLOWED_PROVENANCE_METHODS: frozenset[str] = frozenset(
    {
        "raw_recomputed",
        "authorized_attestation",
        "digest_only",
        "missing_material",
    }
)
VERIFIED_PROVENANCE_METHODS: frozenset[str] = frozenset(
    {"raw_recomputed", "authorized_attestation"}
)
ALLOWED_SOURCE_KINDS: frozenset[str] = frozenset(
    {"bot_pack", "manuscript_control"}
)
ALLOWED_VISIBLE_PART_ROLES: frozenset[str] = frozenset(
    {
        "question",
        "context",
        "answer",
        "citation",
        "attachment",
        "evidence",
        "output",
        "prompt",
        "goal_statement",
        "completion_evidence",
        "rubric_note",
    }
)
ALLOWED_PART_POSITIONS: frozenset[str] = frozenset(
    {"single", "shared", "left", "right"}
)
ALLOWED_DISPLAYED_VERDICTS: frozenset[str] = frozenset(
    {"display_left_win", "display_right_win", "tie"}
)
ALLOWED_CANONICAL_VERDICTS: frozenset[str] = frozenset(
    {"left_win", "right_win", "tie"}
)
ALLOWED_JOINT_RECORD_KINDS: frozenset[str] = frozenset({"final", "vote"})
ALLOWED_PANEL_PROTOCOLS: frozenset[str] = frozenset(
    {"single_adjudicator", "majority_vote", "unanimous"}
)
ALLOWED_GOAL_OUTCOMES: frozenset[str] = frozenset(
    {"completed", "not_completed", "unknown"}
)
ALLOWED_BUDGET_STATUSES: frozenset[str] = frozenset(
    {"verified", "violated", "unverified"}
)
ALLOWED_PROGRESS_STATES: frozenset[str] = c5_eligibility.ALLOWED_PROGRESS
ALLOWED_RUN_STATUSES: frozenset[str] = c5_eligibility.ALLOWED_RUN_STATUS
ALLOWED_OBS_MODES: frozenset[str] = c5_eligibility.ALLOWED_OBS_MODES

FORBIDDEN_BOT_EXPORT_KEYS: frozenset[str] = (
    c5_plan.FORBIDDEN_PROJECTION_KEYS
    | c5_eligibility.FORBIDDEN_EVALUATION_KEYS
    | frozenset(
        {
            "achieved",
            "arm_identity_exposed",
            "blind_ids",
            "blinding",
            "blinding_map_digest",
            "blinding_verified",
            "bot_exportable",
            "completion_rule_digest",
            "completion_rule_version",
            "decision_digest",
            "display_order",
            "displayed_verdict",
            "evaluation_protocol_version",
            "goal_verdict_digest",
            "gold_digest",
            "joint_blind",
            "left_score",
            "left_wins",
            "mean_delta",
            "mean_left_score",
            "mean_right_score",
            "needs_review",
            "panel_protocol",
            "previous_judgment_ids",
            "previous_record_id",
            "previous_record_ids",
            "prior_record_id",
            "real_completed",
            "real_pairs",
            "real_scored",
            "resolved_verdict",
            "reviewer_identity_digest",
            "right_score",
            "right_wins",
            "rubric_digest",
            "rubric_version",
            "scorer_kind",
            "scores_digest",
            "scoring_protocol_version",
            "single_answer",
            "single_scores",
            "statistics_digest",
            "summary_digest",
            "verdict_digest",
            "verification_evidence_digest",
            "visible_materials",
            "visible_materials_digest",
            "within_budget_completed",
        }
    )
)

_EXPORTER_SELF_IDS: frozenset[str] = c5_audit._EXPORTER_SELF_IDS
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$", re.ASCII)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$", re.ASCII)
_TS_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$",
    re.ASCII,
)
_SAFE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$", re.ASCII)
_HOME_PREFIX = "/" + "home/"
_USERS_PREFIX = "/" + "users/"
_WIN_USERS_PREFIX = "users\\"
_LOCAL_PATH_RE = re.compile(
    rf"(?i)(?:^|[\s'\"(=])"
    rf"(?:{re.escape(_HOME_PREFIX)}|{re.escape(_USERS_PREFIX)}"
    rf"|[a-z]:\\{re.escape(_WIN_USERS_PREFIX)})"
)

# Closed schema field definitions
_VISIBLE_MAT_KEYS: frozenset[str] = frozenset(
    {"unit_kind", "presentation_version", "ordered_visible_parts"}
)
_VISIBLE_PART_REQ: frozenset[str] = frozenset({"role", "content_sha256"})
_VISIBLE_PART_OPT: frozenset[str] = frozenset(
    {"part_id", "position", "slot_label", "display_format", "order_index"}
)
_PROVENANCE_REQ: frozenset[str] = frozenset(
    {"source_verified", "verification_method"}
)
_PROVENANCE_OPT: frozenset[str] = frozenset(
    {
        "custodian_id",
        "attestation_digest",
        "source_chain_digest",
        "self_signed",
        "source_kind",
    }
)
_BLINDING_REQ: frozenset[str] = frozenset(
    {"blinding_version", "blinding_verified", "blinding_map_digest"}
)
_BLINDING_OPT: frozenset[str] = frozenset(
    {"blind_ids", "arm_identity_exposed"}
)
_REUSE_OBJ_REQ: frozenset[str] = frozenset(
    {
        "schema_version",
        "experiment_id",
        "unit_kind",
        "object_id",
        "evaluation_unit",
        "record_id",
        "provenance",
        "evaluation_protocol_version",
        "rubric_version",
        "scorer_kind",
        "scorer_version",
        "status",
        "revoked",
        "disputed",
    }
)
_REUSE_OBJ_OPT: frozenset[str] = frozenset(
    {
        "cell_id",
        "run_id",
        "output_version",
        "output_digest",
        "comparison_id",
        "left_cell_id",
        "right_cell_id",
        "left_run_id",
        "right_run_id",
        "left_output_version",
        "right_output_version",
        "left_output_digest",
        "right_output_digest",
        "goal_id",
        "goal_digest",
        "completion_rule_version",
        "completion_rule_digest",
        "visible_materials",
        "visible_materials_digest",
        "display_position",
        "display_order",
        "left_position",
        "right_position",
        "blinding",
        "rubric_digest",
        "reviewer_identity_digest",
        "gold_digest",
        "gold_applicable",
        "record_complete",
        "score",
        "achieved",
        "non_visible_metadata",
        "prior_record_id",
        "recorded_ts",
    }
)
_PAIR_ENV_REQ: frozenset[str] = frozenset(
    {"schema_version", "eligibility", "evaluation_form"}
)
_PAIR_ENV_OPT: frozenset[str] = frozenset(
    {
        "evaluation_protocol_version",
        "rubric_version",
        "rubric_digest",
        "scorer_version",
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
_SINGLE_JUDGMENT_REQ: frozenset[str] = frozenset(
    {
        "schema_version",
        "section",
        "record_id",
        "experiment_id",
        "cell_id",
        "run_id",
        "output_version",
        "output_digest",
        "evaluation_protocol_version",
        "rubric_version",
        "scorer_kind",
        "scorer_version",
        "status",
        "score",
        "revoked",
        "disputed",
        "provenance",
    }
)
_SINGLE_JUDGMENT_OPT: frozenset[str] = frozenset(
    {
        "object_id",
        "evaluation_unit",
        "rubric_digest",
        "gold_digest",
        "reviewer_identity_digest",
        "visible_materials",
        "visible_materials_digest",
        "display_position",
        "blinding",
        "non_visible_metadata",
        "prior_record_id",
        "vote_count",
        "panel_protocol_version",
        "recorded_ts",
    }
)
_JOINT_JUDGMENT_REQ: frozenset[str] = frozenset(
    {
        "schema_version",
        "section",
        "record_id",
        "experiment_id",
        "comparison_id",
        "left_cell_id",
        "right_cell_id",
        "left_run_id",
        "right_run_id",
        "left_output_version",
        "right_output_version",
        "left_output_digest",
        "right_output_digest",
        "display_order",
        "displayed_verdict",
        "blinding",
        "evaluation_protocol_version",
        "rubric_version",
        "scorer_kind",
        "scorer_version",
        "status",
        "revoked",
        "disputed",
        "provenance",
    }
)
_JOINT_JUDGMENT_OPT: frozenset[str] = frozenset(
    {
        "record_kind",
        "resolved_verdict",
        "panel_protocol",
        "expected_votes",
        "reviewer_identity_digest",
        "object_id",
        "evaluation_unit",
        "rubric_digest",
        "gold_digest",
        "visible_materials",
        "visible_materials_digest",
        "left_position",
        "right_position",
        "non_visible_metadata",
        "prior_record_id",
        "recorded_ts",
    }
)
_GOAL_CELL_REQ: frozenset[str] = frozenset(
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
        "observation_mode",
    }
)
_GOAL_CELL_OPT: frozenset[str] = frozenset(
    {
        "run_id",
        "output_version",
        "output_digest",
        "visible_materials",
        "visible_materials_digest",
        "script_exited_cleanly",
        "budget_exhausted",
        "budget_violation",
        "isolated",
        "observation_verified",
        "batch_id",
        "batch_revision",
        "non_visible_metadata",
    }
)
_GOAL_RECORD_REQ: frozenset[str] = frozenset(
    {
        "schema_version",
        "section",
        "record_id",
        "experiment_id",
        "cell_id",
        "goal_id",
        "goal_digest",
        "completion_rule_version",
        "completion_rule_digest",
        "run_id",
        "output_version",
        "output_digest",
        "status",
        "achieved",
        "revoked",
        "disputed",
        "scorer_kind",
        "scorer_version",
        "provenance",
        "verification_evidence_digest",
    }
)
_GOAL_RECORD_OPT: frozenset[str] = frozenset(
    {
        "object_id",
        "evaluation_protocol_version",
        "rubric_version",
        "rubric_digest",
        "gold_digest",
        "reviewer_identity_digest",
        "visible_materials",
        "visible_materials_digest",
        "display_position",
        "blinding",
        "non_visible_metadata",
        "prior_record_id",
        "recorded_ts",
    }
)
_SCORES_DOC_REQ: frozenset[str] = frozenset(
    {
        "schema_version",
        "scoring_protocol_version",
        "experiment_id",
        "goal",
        "single_answer",
        "joint_blind",
    }
)
_SCORES_DOC_OPT: frozenset[str] = frozenset(
    {"scores_digest", "bot_exportable", "created_ts"}
)

_REUSE_FIELDS: tuple[str, ...] = (
    "schema_version",
    "scoring_protocol_version",
    "experiment_id",
    "unit_kind",
    "object_id",
    "evaluation_unit",
    "previous_record_id",
    "cell_id",
    "run_id",
    "output_version",
    "output_digest",
    "comparison_id",
    "left_cell_id",
    "right_cell_id",
    "left_run_id",
    "right_run_id",
    "left_output_version",
    "right_output_version",
    "left_output_digest",
    "right_output_digest",
    "previous_visible_materials_digest",
    "current_visible_materials_digest",
    "decision",
    "reused",
    "needs_review",
    "preserves_previous_record",
    "overwrites_previous_record",
    "bot_exportable",
    "non_visible_metadata_changed",
    "eligibility_recheck_required",
    "reason_codes",
    "reasons",
    "decision_digest",
)
_REUSE_KEY_SET: frozenset[str] = frozenset(_REUSE_FIELDS)

_BATCH_FIELDS: tuple[str, ...] = (
    "schema_version",
    "scoring_protocol_version",
    "total",
    "reused",
    "needs_review",
    "non_visible_only_changed",
    "reused_object_ids",
    "needs_review_object_ids",
    "non_visible_changed_object_ids",
    "eligibility_recheck_object_ids",
    "decisions",
    "explanations",
    "bot_exportable",
    "summary_digest",
)
_BATCH_KEY_SET: frozenset[str] = frozenset(_BATCH_FIELDS)

_PAIR_VERDICT_FIELDS: tuple[str, ...] = (
    "schema_version",
    "scoring_protocol_version",
    "comparison_id",
    "experiment_id",
    "evaluation_form",
    "left_cell_id",
    "right_cell_id",
    "left_arm_id",
    "right_arm_id",
    "left_run_id",
    "right_run_id",
    "left_output_version",
    "right_output_version",
    "left_output_digest",
    "right_output_digest",
    "eligibility_digest",
    "eligible",
    "real_eligible",
    "scored",
    "real_scored",
    "pairs",
    "real_pairs",
    "vote_count",
    "has_valid_score",
    "has_valid_verdict",
    "score",
    "left_score",
    "right_score",
    "delta",
    "single_scores",
    "verdict",
    "displayed_verdict",
    "display_order",
    "blinding_map_digest",
    "needs_review",
    "reordered",
    "record_ids",
    "previous_record_ids",
    "eligibility_exclusion_codes",
    "reason_codes",
    "reasons",
    "bot_exportable",
    "verdict_digest",
)
_PAIR_VERDICT_KEY_SET: frozenset[str] = frozenset(_PAIR_VERDICT_FIELDS)

_GOAL_VERDICT_FIELDS: tuple[str, ...] = (
    "schema_version",
    "scoring_protocol_version",
    "experiment_id",
    "cell_id",
    "arm_id",
    "scenario_id",
    "goal_id",
    "goal_digest",
    "completion_rule_version",
    "completion_rule_digest",
    "run_id",
    "output_version",
    "output_digest",
    "observation_mode",
    "record_id",
    "previous_record_id",
    "outcome",
    "goal_achieved",
    "completed",
    "within_budget_completed",
    "not_completed",
    "unknown",
    "budget_verified",
    "budget_violated",
    "real_completed",
    "needs_review",
    "has_valid_verdict",
    "verification_evidence_digest",
    "visible_materials_digest",
    "reason_codes",
    "reasons",
    "bot_exportable",
    "goal_verdict_digest",
)
_GOAL_VERDICT_KEY_SET: frozenset[str] = frozenset(_GOAL_VERDICT_FIELDS)

_SCORES_DOC_FIELDS: tuple[str, ...] = (
    "schema_version",
    "scoring_protocol_version",
    "experiment_id",
    "created_ts",
    "goal",
    "single_answer",
    "joint_blind",
    "bot_exportable",
    "scores_digest",
)
_SCORES_DOC_KEY_SET: frozenset[str] = frozenset(_SCORES_DOC_FIELDS)

_STATS_FIELDS: tuple[str, ...] = (
    "schema_version",
    "scoring_protocol_version",
    "total_pairs",
    "eligible_pairs",
    "real_eligible_pairs",
    "scored_pairs",
    "real_scored_pairs",
    "needs_review_pairs",
    "total_goal_cells",
    "goal_completed",
    "goal_not_completed",
    "goal_unknown",
    "by_comparison",
    "by_arm",
    "bot_exportable",
    "statistics_digest",
)
_STATS_KEY_SET: frozenset[str] = frozenset(_STATS_FIELDS)


class ScoringError(c5_audit.AuditError):
    """Sanitized scoring-contract failure carrying only safe code and path."""


# ---------------------------------------------------------------------------
# Immutable Mapping-compatible result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReuseDecision(Mapping[str, Any]):
    """Immutable per-object score reuse decision with integrity digest."""

    schema_version: int
    scoring_protocol_version: str
    experiment_id: str
    unit_kind: str
    object_id: str
    evaluation_unit: str
    previous_record_id: str
    cell_id: str | None
    run_id: str | None
    output_version: str | None
    output_digest: str | None
    comparison_id: str | None
    left_cell_id: str | None
    right_cell_id: str | None
    left_run_id: str | None
    right_run_id: str | None
    left_output_version: str | None
    right_output_version: str | None
    left_output_digest: str | None
    right_output_digest: str | None
    previous_visible_materials_digest: str | None
    current_visible_materials_digest: str | None
    decision: str
    reused: bool
    needs_review: bool
    preserves_previous_record: bool
    overwrites_previous_record: bool
    bot_exportable: bool
    non_visible_metadata_changed: bool
    eligibility_recheck_required: bool
    reason_codes: tuple[str, ...]
    reasons: Rows
    decision_digest: str

    def __getitem__(self, key: str) -> Any:
        if key not in _REUSE_KEY_SET:
            raise KeyError(key) from None
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_REUSE_FIELDS)

    def __len__(self) -> int:
        return len(_REUSE_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable snapshot."""
        return {
            "schema_version": self.schema_version,
            "scoring_protocol_version": self.scoring_protocol_version,
            "experiment_id": self.experiment_id,
            "unit_kind": self.unit_kind,
            "object_id": self.object_id,
            "evaluation_unit": self.evaluation_unit,
            "previous_record_id": self.previous_record_id,
            "cell_id": self.cell_id,
            "run_id": self.run_id,
            "output_version": self.output_version,
            "output_digest": self.output_digest,
            "comparison_id": self.comparison_id,
            "left_cell_id": self.left_cell_id,
            "right_cell_id": self.right_cell_id,
            "left_run_id": self.left_run_id,
            "right_run_id": self.right_run_id,
            "left_output_version": self.left_output_version,
            "right_output_version": self.right_output_version,
            "left_output_digest": self.left_output_digest,
            "right_output_digest": self.right_output_digest,
            "previous_visible_materials_digest": (
                self.previous_visible_materials_digest
            ),
            "current_visible_materials_digest": (
                self.current_visible_materials_digest
            ),
            "decision": self.decision,
            "reused": self.reused,
            "needs_review": self.needs_review,
            "preserves_previous_record": self.preserves_previous_record,
            "overwrites_previous_record": self.overwrites_previous_record,
            "bot_exportable": self.bot_exportable,
            "non_visible_metadata_changed": self.non_visible_metadata_changed,
            "eligibility_recheck_required": self.eligibility_recheck_required,
            "reason_codes": list(self.reason_codes),
            "reasons": _thaw_clean(self.reasons, "reasons"),
            "decision_digest": self.decision_digest,
        }


@dataclass(frozen=True)
class ReuseBatchSummary(Mapping[str, Any]):
    """Immutable batch score reuse summary with per-object explanations."""

    schema_version: int
    scoring_protocol_version: str
    total: int
    reused: int
    needs_review: int
    non_visible_only_changed: int
    reused_object_ids: tuple[str, ...]
    needs_review_object_ids: tuple[str, ...]
    non_visible_changed_object_ids: tuple[str, ...]
    eligibility_recheck_object_ids: tuple[str, ...]
    decisions: tuple[ReuseDecision, ...]
    explanations: Row
    bot_exportable: bool
    summary_digest: str

    def __getitem__(self, key: str) -> Any:
        if key not in _BATCH_KEY_SET:
            raise KeyError(key) from None
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_BATCH_FIELDS)

    def __len__(self) -> int:
        return len(_BATCH_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable snapshot."""
        return {
            "schema_version": self.schema_version,
            "scoring_protocol_version": self.scoring_protocol_version,
            "total": self.total,
            "reused": self.reused,
            "needs_review": self.needs_review,
            "non_visible_only_changed": self.non_visible_only_changed,
            "reused_object_ids": list(self.reused_object_ids),
            "needs_review_object_ids": list(self.needs_review_object_ids),
            "non_visible_changed_object_ids": list(
                self.non_visible_changed_object_ids
            ),
            "eligibility_recheck_object_ids": list(
                self.eligibility_recheck_object_ids
            ),
            "decisions": [d.to_dict() for d in self.decisions],
            "explanations": _thaw_clean(self.explanations, "explanations"),
            "bot_exportable": self.bot_exportable,
            "summary_digest": self.summary_digest,
        }


@dataclass(frozen=True)
class PairVerdict(Mapping[str, Any]):
    """Immutable eligibility-gated paired scoring or joint-blind verdict."""

    schema_version: int
    scoring_protocol_version: str
    comparison_id: str
    experiment_id: str
    evaluation_form: str
    left_cell_id: str
    right_cell_id: str
    left_arm_id: str
    right_arm_id: str
    left_run_id: str | None
    right_run_id: str | None
    left_output_version: str | None
    right_output_version: str | None
    left_output_digest: str | None
    right_output_digest: str | None
    eligibility_digest: str
    eligible: bool
    real_eligible: bool
    scored: bool
    real_scored: bool
    pairs: int
    real_pairs: int
    vote_count: int
    has_valid_score: bool
    has_valid_verdict: bool
    score: float | None
    left_score: float | None
    right_score: float | None
    delta: float | None
    single_scores: Row
    verdict: str | None
    displayed_verdict: str | None
    display_order: tuple[str, ...] | None
    blinding_map_digest: str | None
    needs_review: bool
    reordered: bool
    record_ids: tuple[str, ...]
    previous_record_ids: tuple[str, ...]
    eligibility_exclusion_codes: tuple[str, ...]
    reason_codes: tuple[str, ...]
    reasons: Rows
    bot_exportable: bool
    verdict_digest: str

    def __getitem__(self, key: str) -> Any:
        if key not in _PAIR_VERDICT_KEY_SET:
            raise KeyError(key) from None
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_PAIR_VERDICT_FIELDS)

    def __len__(self) -> int:
        return len(_PAIR_VERDICT_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable snapshot."""
        return {
            "schema_version": self.schema_version,
            "scoring_protocol_version": self.scoring_protocol_version,
            "comparison_id": self.comparison_id,
            "experiment_id": self.experiment_id,
            "evaluation_form": self.evaluation_form,
            "left_cell_id": self.left_cell_id,
            "right_cell_id": self.right_cell_id,
            "left_arm_id": self.left_arm_id,
            "right_arm_id": self.right_arm_id,
            "left_run_id": self.left_run_id,
            "right_run_id": self.right_run_id,
            "left_output_version": self.left_output_version,
            "right_output_version": self.right_output_version,
            "left_output_digest": self.left_output_digest,
            "right_output_digest": self.right_output_digest,
            "eligibility_digest": self.eligibility_digest,
            "eligible": self.eligible,
            "real_eligible": self.real_eligible,
            "scored": self.scored,
            "real_scored": self.real_scored,
            "pairs": self.pairs,
            "real_pairs": self.real_pairs,
            "vote_count": self.vote_count,
            "has_valid_score": self.has_valid_score,
            "has_valid_verdict": self.has_valid_verdict,
            "score": self.score,
            "left_score": self.left_score,
            "right_score": self.right_score,
            "delta": self.delta,
            "single_scores": _thaw_clean(self.single_scores, "single_scores"),
            "verdict": self.verdict,
            "displayed_verdict": self.displayed_verdict,
            "display_order": (
                None
                if self.display_order is None
                else list(self.display_order)
            ),
            "blinding_map_digest": self.blinding_map_digest,
            "needs_review": self.needs_review,
            "reordered": self.reordered,
            "record_ids": list(self.record_ids),
            "previous_record_ids": list(self.previous_record_ids),
            "eligibility_exclusion_codes": list(
                self.eligibility_exclusion_codes
            ),
            "reason_codes": list(self.reason_codes),
            "reasons": _thaw_clean(self.reasons, "reasons"),
            "bot_exportable": self.bot_exportable,
            "verdict_digest": self.verdict_digest,
        }


@dataclass(frozen=True)
class GoalVerdict(Mapping[str, Any]):
    """Immutable single-arm goal completion adjudication verdict."""

    schema_version: int
    scoring_protocol_version: str
    experiment_id: str
    cell_id: str
    arm_id: str
    scenario_id: str
    goal_id: str
    goal_digest: str
    completion_rule_version: str
    completion_rule_digest: str
    run_id: str | None
    output_version: str | None
    output_digest: str | None
    observation_mode: str
    record_id: str | None
    previous_record_id: str | None
    outcome: str
    goal_achieved: bool | None
    completed: bool
    within_budget_completed: bool
    not_completed: bool
    unknown: bool
    budget_verified: bool
    budget_violated: bool
    real_completed: bool
    needs_review: bool
    has_valid_verdict: bool
    verification_evidence_digest: str | None
    visible_materials_digest: str | None
    reason_codes: tuple[str, ...]
    reasons: Rows
    bot_exportable: bool
    goal_verdict_digest: str

    def __getitem__(self, key: str) -> Any:
        if key not in _GOAL_VERDICT_KEY_SET:
            raise KeyError(key) from None
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_GOAL_VERDICT_FIELDS)

    def __len__(self) -> int:
        return len(_GOAL_VERDICT_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable snapshot."""
        return {
            "schema_version": self.schema_version,
            "scoring_protocol_version": self.scoring_protocol_version,
            "experiment_id": self.experiment_id,
            "cell_id": self.cell_id,
            "arm_id": self.arm_id,
            "scenario_id": self.scenario_id,
            "goal_id": self.goal_id,
            "goal_digest": self.goal_digest,
            "completion_rule_version": self.completion_rule_version,
            "completion_rule_digest": self.completion_rule_digest,
            "run_id": self.run_id,
            "output_version": self.output_version,
            "output_digest": self.output_digest,
            "observation_mode": self.observation_mode,
            "record_id": self.record_id,
            "previous_record_id": self.previous_record_id,
            "outcome": self.outcome,
            "goal_achieved": self.goal_achieved,
            "completed": self.completed,
            "within_budget_completed": self.within_budget_completed,
            "not_completed": self.not_completed,
            "unknown": self.unknown,
            "budget_verified": self.budget_verified,
            "budget_violated": self.budget_violated,
            "real_completed": self.real_completed,
            "needs_review": self.needs_review,
            "has_valid_verdict": self.has_valid_verdict,
            "verification_evidence_digest": self.verification_evidence_digest,
            "visible_materials_digest": self.visible_materials_digest,
            "reason_codes": list(self.reason_codes),
            "reasons": _thaw_clean(self.reasons, "reasons"),
            "bot_exportable": self.bot_exportable,
            "goal_verdict_digest": self.goal_verdict_digest,
        }


@dataclass(frozen=True)
class ScoresDocument(Mapping[str, Any]):
    """Immutable strictly partitioned scores.json snapshot."""

    schema_version: int
    scoring_protocol_version: str
    experiment_id: str
    created_ts: str | None
    goal: Rows
    single_answer: Rows
    joint_blind: Rows
    bot_exportable: bool
    scores_digest: str

    def __getitem__(self, key: str) -> Any:
        if key not in _SCORES_DOC_KEY_SET:
            raise KeyError(key) from None
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_SCORES_DOC_FIELDS)

    def __len__(self) -> int:
        return len(_SCORES_DOC_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable snapshot."""
        return {
            "schema_version": self.schema_version,
            "scoring_protocol_version": self.scoring_protocol_version,
            "experiment_id": self.experiment_id,
            "created_ts": self.created_ts,
            "goal": _thaw_clean(self.goal, "goal"),
            "single_answer": _thaw_clean(self.single_answer, "single_answer"),
            "joint_blind": _thaw_clean(self.joint_blind, "joint_blind"),
            "bot_exportable": self.bot_exportable,
            "scores_digest": self.scores_digest,
        }


@dataclass(frozen=True)
class ScoringStatistics(Mapping[str, Any]):
    """Immutable recomputed scoring and goal statistics snapshot."""

    schema_version: int
    scoring_protocol_version: str
    total_pairs: int
    eligible_pairs: int
    real_eligible_pairs: int
    scored_pairs: int
    real_scored_pairs: int
    needs_review_pairs: int
    total_goal_cells: int
    goal_completed: int
    goal_not_completed: int
    goal_unknown: int
    by_comparison: Row
    by_arm: Row
    bot_exportable: bool
    statistics_digest: str

    def __getitem__(self, key: str) -> Any:
        if key not in _STATS_KEY_SET:
            raise KeyError(key) from None
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_STATS_FIELDS)

    def __len__(self) -> int:
        return len(_STATS_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable snapshot."""
        return {
            "schema_version": self.schema_version,
            "scoring_protocol_version": self.scoring_protocol_version,
            "total_pairs": self.total_pairs,
            "eligible_pairs": self.eligible_pairs,
            "real_eligible_pairs": self.real_eligible_pairs,
            "scored_pairs": self.scored_pairs,
            "real_scored_pairs": self.real_scored_pairs,
            "needs_review_pairs": self.needs_review_pairs,
            "total_goal_cells": self.total_goal_cells,
            "goal_completed": self.goal_completed,
            "goal_not_completed": self.goal_not_completed,
            "goal_unknown": self.goal_unknown,
            "by_comparison": _thaw_clean(self.by_comparison, "by_comparison"),
            "by_arm": _thaw_clean(self.by_arm, "by_arm"),
            "bot_exportable": self.bot_exportable,
            "statistics_digest": self.statistics_digest,
        }


_PRIVATE_SCORING_TYPES = (
    ReuseDecision,
    ReuseBatchSummary,
    PairVerdict,
    GoalVerdict,
    ScoresDocument,
    ScoringStatistics,
)


# ---------------------------------------------------------------------------
# Strict safety, closed-schema, and scalar validators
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
        raise ScoringError(exc.code, exc.path) from None


def _freeze_clean(value: Any, path: str = "$") -> Any:
    try:
        return c5_audit.freeze_value(value)
    except c5_audit.AuditError as exc:
        raise ScoringError(exc.code, exc.path or path) from None


def _scan_safety(node: Any, path: str) -> None:
    """Iterative cycle-safe scanner rejecting NaN/Inf, surrogates, & paths."""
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
                raise ScoringError("invalid_format", cpath) from None
            continue
        if isinstance(cur, str):
            try:
                cur.encode("utf-8", "strict")
            except UnicodeEncodeError:
                raise ScoringError("invalid_format", cpath) from None
            if _LOCAL_PATH_RE.search(cur):
                raise ScoringError("invalid_format", cpath) from None
            continue
        if isinstance(cur, Mapping):
            cid = id(cur)
            if cid in active:
                raise ScoringError("invalid_format", cpath) from None
            active.add(cid)
            stack.append((True, cid, cpath))
            for key, val in cur.items():
                if not isinstance(key, str):
                    raise ScoringError("invalid_format", cpath) from None
                try:
                    key.encode("utf-8", "strict")
                except UnicodeEncodeError:
                    raise ScoringError("invalid_format", cpath) from None
                if _LOCAL_PATH_RE.search(key):
                    raise ScoringError("invalid_format", cpath) from None
                stack.append((False, val, _join(cpath, _safe_key(key))))
            continue
        if isinstance(cur, (list, tuple)):
            cid = id(cur)
            if cid in active:
                raise ScoringError("invalid_format", cpath) from None
            active.add(cid)
            stack.append((True, cid, cpath))
            for idx, item in enumerate(cur):
                stack.append((False, item, f"{cpath}[{idx}]"))
            continue
        raise ScoringError("invalid_format", cpath) from None


def _req_closed(
    obj: Any,
    required: frozenset[str],
    path: str,
    *,
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ScoringError("invalid_format", path) from None
    for key in obj:
        if not isinstance(key, str):
            raise ScoringError("invalid_format", path) from None
    keys = set(obj.keys())
    extra = sorted(keys - (required | optional))
    if extra:
        raise ScoringError(
            "invalid_format", _join(path, _safe_key(extra[0]))
        ) from None
    missing = sorted(required - keys)
    if missing:
        raise ScoringError(
            "invalid_format", _join(path, missing[0])
        ) from None
    return obj


def _req_seq(
    value: Any, path: str, *, non_empty: bool = False
) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, Sequence
    ):
        raise ScoringError("invalid_format", path) from None
    if non_empty and not value:
        raise ScoringError("invalid_format", path) from None
    return value


def _req_id(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ScoringError("invalid_format", path) from None
    return value


def _opt_id(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_id(value, path)


def _req_sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ScoringError("invalid_format", path) from None
    return value


def _opt_sha256(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _req_sha256(value, path)


def _req_int(value: Any, path: str, *, minimum: int | None = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ScoringError("invalid_format", path) from None
    if minimum is not None and value < minimum:
        raise ScoringError("invalid_format", path) from None
    return value


def _opt_int(value: Any, path: str, *, minimum: int | None = 0) -> int | None:
    if value is None:
        return None
    return _req_int(value, path, minimum=minimum)


def _opt_num(value: Any, path: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScoringError("invalid_format", path) from None
    num = float(value)
    if not math.isfinite(num):
        raise ScoringError("invalid_format", path) from None
    return num


def _req_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ScoringError("invalid_format", path) from None
    return value


def _opt_bool(value: Any, path: str) -> bool | None:
    if value is None:
        return None
    return _req_bool(value, path)


def _req_enum(value: Any, allowed: frozenset[str], path: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ScoringError("invalid_format", path) from None
    return value


def _opt_enum(
    value: Any, allowed: frozenset[str], path: str
) -> str | None:
    if value is None:
        return None
    return _req_enum(value, allowed, path)


def _opt_ts(value: Any, path: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _TS_RE.fullmatch(value):
        raise ScoringError("invalid_format", path) from None
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError:
        raise ScoringError("invalid_format", path) from None
    return value


def _req_display_order(value: Any, path: str) -> tuple[str, str]:
    seq = _req_seq(value, path)
    if len(seq) != 2:
        raise ScoringError("invalid_format", path) from None
    first = _req_enum(seq[0], frozenset({"left", "right"}), f"{path}[0]")
    second = _req_enum(seq[1], frozenset({"left", "right"}), f"{path}[1]")
    if first == second:
        raise ScoringError("invalid_format", path) from None
    return (first, second)


def _opt_display_order(value: Any, path: str) -> tuple[str, str] | None:
    if value is None:
        return None
    return _req_display_order(value, path)


def _add_reason(
    reasons: list[dict[str, Any]],
    code: str,
    path: str,
    object_kind: str,
    object_id: str | None = None,
) -> None:
    reasons.append(c5_audit.make_reason(code, path, object_kind, object_id))


def _dedup_codes(
    reasons: Sequence[dict[str, Any]],
) -> tuple[tuple[str, ...], Rows]:
    deduped = c5_audit.dedup_reasons(reasons)
    codes = tuple(sorted({str(r["code"]) for r in deduped}))
    frozen = tuple(_freeze_clean(r, "reasons") for r in deduped)
    return codes, frozen


# ---------------------------------------------------------------------------
# Visible materials digest, provenance, and blinding parsers
# ---------------------------------------------------------------------------


def _normalize_visible_materials(
    materials: Any,
    path: str = "visible_materials",
    *,
    expected_unit_kind: str | None = None,
) -> tuple[dict[str, Any], str]:
    _scan_safety(materials, path)
    mapping = _req_closed(materials, _VISIBLE_MAT_KEYS, path)
    unit_kind = _req_enum(
        mapping["unit_kind"], ALLOWED_UNIT_KINDS, _join(path, "unit_kind")
    )
    if expected_unit_kind is not None and unit_kind != expected_unit_kind:
        raise ScoringError(
            "unit_kind_mismatch", _join(path, "unit_kind")
        ) from None
    pres_ver = _req_id(
        mapping["presentation_version"], _join(path, "presentation_version")
    )
    raw_parts = _req_seq(
        mapping["ordered_visible_parts"],
        _join(path, "ordered_visible_parts"),
        non_empty=True,
    )
    norm_parts: list[dict[str, Any]] = []
    for idx, part in enumerate(raw_parts):
        ppath = f"{_join(path, 'ordered_visible_parts')}[{idx}]"
        pm = _req_closed(
            part, _VISIBLE_PART_REQ, ppath, optional=_VISIBLE_PART_OPT
        )
        norm: dict[str, Any] = {
            "role": _req_enum(
                pm["role"], ALLOWED_VISIBLE_PART_ROLES, _join(ppath, "role")
            ),
            "content_sha256": _req_sha256(
                pm["content_sha256"], _join(ppath, "content_sha256")
            ),
        }
        if "part_id" in pm and pm["part_id"] is not None:
            norm["part_id"] = _req_id(pm["part_id"], _join(ppath, "part_id"))
        if "position" in pm and pm["position"] is not None:
            norm["position"] = _req_enum(
                pm["position"],
                ALLOWED_PART_POSITIONS,
                _join(ppath, "position"),
            )
        if "slot_label" in pm and pm["slot_label"] is not None:
            norm["slot_label"] = _req_id(
                pm["slot_label"], _join(ppath, "slot_label")
            )
        if "display_format" in pm and pm["display_format"] is not None:
            norm["display_format"] = _req_id(
                pm["display_format"], _join(ppath, "display_format")
            )
        if "order_index" in pm and pm["order_index"] is not None:
            norm["order_index"] = _req_int(
                pm["order_index"], _join(ppath, "order_index"), minimum=0
            )
        norm_parts.append(norm)
    payload = {
        "unit_kind": unit_kind,
        "ordered_visible_parts": norm_parts,
        "presentation_version": pres_ver,
    }
    digest = audit_common.canonical_json_digest(payload)
    return payload, digest


def visible_materials_digest(
    materials: Row, path: str = "visible_materials"
) -> str:
    """Compute Spec section 10.2 canonical digest of visible materials.

    Formula: ``H({unit_kind, ordered_visible_parts, presentation_version})``.
    """
    _, digest = _normalize_visible_materials(materials, path)
    return digest


def _resolve_visible_materials(
    mapping: Mapping[str, Any],
    path: str,
    *,
    mat_key: str = "visible_materials",
    digest_key: str = "visible_materials_digest",
    expected_unit_kind: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    raw_vm = mapping.get(mat_key)
    raw_dig = _opt_sha256(mapping.get(digest_key), _join(path, digest_key))
    if raw_vm is None:
        return None, raw_dig
    norm_vm, computed = _normalize_visible_materials(
        raw_vm, _join(path, mat_key), expected_unit_kind=expected_unit_kind
    )
    if raw_dig is not None and raw_dig != computed:
        raise ScoringError(
            "visible_materials_digest_mismatch", _join(path, digest_key)
        ) from None
    return norm_vm, computed


def _parse_provenance(raw: Any, path: str) -> dict[str, Any]:
    pm = _req_closed(raw, _PROVENANCE_REQ, path, optional=_PROVENANCE_OPT)
    att = _opt_sha256(
        pm.get("attestation_digest"), _join(path, "attestation_digest")
    )
    chain = _opt_sha256(
        pm.get("source_chain_digest"), _join(path, "source_chain_digest")
    )
    return {
        "source_verified": _req_bool(
            pm["source_verified"], _join(path, "source_verified")
        ),
        "verification_method": _req_enum(
            pm["verification_method"],
            ALLOWED_PROVENANCE_METHODS,
            _join(path, "verification_method"),
        ),
        "custodian_id": _opt_id(
            pm.get("custodian_id"), _join(path, "custodian_id")
        ),
        "attestation_digest": att if att is not None else chain,
        "self_signed": bool(
            _opt_bool(pm.get("self_signed"), _join(path, "self_signed"))
            or False
        ),
        "source_kind": _opt_enum(
            pm.get("source_kind"),
            ALLOWED_SOURCE_KINDS,
            _join(path, "source_kind"),
        ),
    }


def _check_provenance(
    prov: Mapping[str, Any],
    path: str,
    object_kind: str,
    object_id: str | None,
    reasons: list[dict[str, Any]],
) -> None:
    if prov["self_signed"]:
        _add_reason(
            reasons,
            "self_signed_provenance_rejected",
            _join(path, "self_signed"),
            object_kind,
            object_id,
        )
    method = prov["verification_method"]
    if method == "digest_only":
        _add_reason(
            reasons,
            "digest_only_provenance_insufficient",
            _join(path, "verification_method"),
            object_kind,
            object_id,
        )
    elif method == "missing_material":
        _add_reason(
            reasons,
            "missing_material_provenance",
            _join(path, "verification_method"),
            object_kind,
            object_id,
        )
    if not prov["source_verified"]:
        _add_reason(
            reasons,
            "provenance_unverified",
            _join(path, "source_verified"),
            object_kind,
            object_id,
        )
    if (
        method in VERIFIED_PROVENANCE_METHODS
        and prov["attestation_digest"] is None
    ):
        _add_reason(
            reasons,
            "missing_provenance_attestation",
            _join(path, "attestation_digest"),
            object_kind,
            object_id,
        )
    custodian = prov["custodian_id"]
    if method == "authorized_attestation" and custodian is None:
        _add_reason(
            reasons,
            "missing_provenance_custodian",
            _join(path, "custodian_id"),
            object_kind,
            object_id,
        )
    elif custodian is not None and custodian.lower() in _EXPORTER_SELF_IDS:
        _add_reason(
            reasons,
            "self_signed_provenance_rejected",
            _join(path, "custodian_id"),
            object_kind,
            object_id,
        )


def _parse_blinding(raw: Any, path: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    bm = _req_closed(raw, _BLINDING_REQ, path, optional=_BLINDING_OPT)
    raw_bids = bm.get("blind_ids")
    norm_bids: dict[str, str] = {}
    if raw_bids is not None:
        if not isinstance(raw_bids, Mapping) or not raw_bids:
            raise ScoringError(
                "invalid_format", _join(path, "blind_ids")
            ) from None
        for k, v in sorted(raw_bids.items()):
            bk = _req_id(k, _join(path, "blind_ids"))
            bv = _req_id(v, _join(_join(path, "blind_ids"), _safe_key(bk)))
            norm_bids[bk] = bv
    return {
        "blinding_version": _req_id(
            bm["blinding_version"], _join(path, "blinding_version")
        ),
        "blinding_verified": _req_bool(
            bm["blinding_verified"], _join(path, "blinding_verified")
        ),
        "blinding_map_digest": _opt_sha256(
            bm["blinding_map_digest"], _join(path, "blinding_map_digest")
        ),
        "blind_ids": norm_bids,
        "arm_identity_exposed": bool(
            _opt_bool(
                bm.get("arm_identity_exposed"),
                _join(path, "arm_identity_exposed"),
            )
            or False
        ),
    }


def _check_blinding_single(
    bl: Mapping[str, Any] | None,
    path: str,
    object_kind: str,
    object_id: str | None,
    reasons: list[dict[str, Any]],
    *,
    require_pair_slots: bool = False,
    require_blind_ids: bool = False,
) -> None:
    if bl is None:
        _add_reason(
            reasons, "missing_blinding_evidence", path, object_kind, object_id
        )
        return
    if bl["arm_identity_exposed"]:
        _add_reason(
            reasons,
            "blinding_compromised",
            _join(path, "arm_identity_exposed"),
            object_kind,
            object_id,
        )
    if not bl["blinding_verified"]:
        _add_reason(
            reasons,
            "blinding_unverified",
            _join(path, "blinding_verified"),
            object_kind,
            object_id,
        )
    if bl["blinding_map_digest"] is None:
        _add_reason(
            reasons,
            "missing_blinding_map",
            _join(path, "blinding_map_digest"),
            object_kind,
            object_id,
        )
    bids = bl["blind_ids"]
    if require_pair_slots:
        if (
            set(bids.keys()) != {"left", "right"}
            or bids["left"] == bids["right"]
        ):
            _add_reason(
                reasons,
                "invalid_pair_blind_ids",
                _join(path, "blind_ids"),
                object_kind,
                object_id,
            )
    elif require_blind_ids and not bids:
        _add_reason(
            reasons,
            "missing_blind_ids",
            _join(path, "blind_ids"),
            object_kind,
            object_id,
        )


def _check_display_positions_consistent(
    display_order: tuple[str, str],
    left_pos: str | None,
    right_pos: str | None,
    path: str,
) -> None:
    if left_pos is None and right_pos is None:
        return
    if (
        left_pos is not None
        and right_pos is not None
        and left_pos == right_pos
    ):
        raise ScoringError("invalid_format", path) from None
    expected_left = (
        "display_left" if display_order[0] == "left" else "display_right"
    )
    expected_right = (
        "display_right" if display_order[1] == "right" else "display_left"
    )
    if left_pos in ("display_left", "display_right") and (
        left_pos != expected_left
    ):
        raise ScoringError(
            "invalid_format", _join(path, "left_position")
        ) from None
    if right_pos in ("display_left", "display_right") and (
        right_pos != expected_right
    ):
        raise ScoringError(
            "invalid_format", _join(path, "right_position")
        ) from None


def _resolve_joint_verdict(
    displayed: str, display_order: tuple[str, str]
) -> str:
    if displayed == "tie":
        return "tie"
    winner_side = (
        display_order[0]
        if displayed == "display_left_win"
        else display_order[1]
    )
    return "left_win" if winner_side == "left" else "right_win"


# ---------------------------------------------------------------------------
# 1. Core Interface: reuse_decision & evaluate_reuse_batch
# ---------------------------------------------------------------------------


def _parse_reuse_object(raw: Any, path: str) -> dict[str, Any]:
    _scan_safety(raw, path)
    obj = _req_closed(raw, _REUSE_OBJ_REQ, path, optional=_REUSE_OBJ_OPT)
    if (
        _req_int(obj["schema_version"], _join(path, "schema_version"))
        != SCHEMA_VERSION
    ):
        raise ScoringError(
            "invalid_format", _join(path, "schema_version")
        ) from None
    unit_kind = _req_enum(
        obj["unit_kind"], ALLOWED_UNIT_KINDS, _join(path, "unit_kind")
    )
    vm, vm_digest = _resolve_visible_materials(
        obj, path, expected_unit_kind=unit_kind
    )
    display_order = _opt_display_order(
        obj.get("display_order"), _join(path, "display_order")
    )
    left_pos = _opt_id(obj.get("left_position"), _join(path, "left_position"))
    right_pos = _opt_id(
        obj.get("right_position"), _join(path, "right_position")
    )
    if display_order is not None:
        _check_display_positions_consistent(
            display_order, left_pos, right_pos, path
        )
    non_vis = obj.get("non_visible_metadata")
    if non_vis is not None and not isinstance(non_vis, Mapping):
        raise ScoringError(
            "invalid_format", _join(path, "non_visible_metadata")
        ) from None
    _opt_ts(obj.get("recorded_ts"), _join(path, "recorded_ts"))
    return {
        "experiment_id": _req_id(
            obj["experiment_id"], _join(path, "experiment_id")
        ),
        "unit_kind": unit_kind,
        "object_id": _req_id(obj["object_id"], _join(path, "object_id")),
        "evaluation_unit": _req_enum(
            obj["evaluation_unit"],
            ALLOWED_EVALUATION_UNITS,
            _join(path, "evaluation_unit"),
        ),
        "record_id": _req_id(obj["record_id"], _join(path, "record_id")),
        "cell_id": _opt_id(obj.get("cell_id"), _join(path, "cell_id")),
        "run_id": _opt_id(obj.get("run_id"), _join(path, "run_id")),
        "output_version": _opt_id(
            obj.get("output_version"), _join(path, "output_version")
        ),
        "output_digest": _opt_sha256(
            obj.get("output_digest"), _join(path, "output_digest")
        ),
        "comparison_id": _opt_id(
            obj.get("comparison_id"), _join(path, "comparison_id")
        ),
        "left_cell_id": _opt_id(
            obj.get("left_cell_id"), _join(path, "left_cell_id")
        ),
        "right_cell_id": _opt_id(
            obj.get("right_cell_id"), _join(path, "right_cell_id")
        ),
        "left_run_id": _opt_id(
            obj.get("left_run_id"), _join(path, "left_run_id")
        ),
        "right_run_id": _opt_id(
            obj.get("right_run_id"), _join(path, "right_run_id")
        ),
        "left_output_version": _opt_id(
            obj.get("left_output_version"), _join(path, "left_output_version")
        ),
        "right_output_version": _opt_id(
            obj.get("right_output_version"),
            _join(path, "right_output_version"),
        ),
        "left_output_digest": _opt_sha256(
            obj.get("left_output_digest"), _join(path, "left_output_digest")
        ),
        "right_output_digest": _opt_sha256(
            obj.get("right_output_digest"), _join(path, "right_output_digest")
        ),
        "goal_id": _opt_id(obj.get("goal_id"), _join(path, "goal_id")),
        "goal_digest": _opt_sha256(
            obj.get("goal_digest"), _join(path, "goal_digest")
        ),
        "completion_rule_version": _opt_id(
            obj.get("completion_rule_version"),
            _join(path, "completion_rule_version"),
        ),
        "completion_rule_digest": _opt_sha256(
            obj.get("completion_rule_digest"),
            _join(path, "completion_rule_digest"),
        ),
        "visible_materials": vm,
        "visible_materials_digest": vm_digest,
        "display_position": _opt_id(
            obj.get("display_position"), _join(path, "display_position")
        ),
        "display_order": display_order,
        "left_position": left_pos,
        "right_position": right_pos,
        "blinding": _parse_blinding(
            obj.get("blinding"), _join(path, "blinding")
        ),
        "provenance": _parse_provenance(
            obj["provenance"], _join(path, "provenance")
        ),
        "evaluation_protocol_version": _req_id(
            obj["evaluation_protocol_version"],
            _join(path, "evaluation_protocol_version"),
        ),
        "rubric_version": _req_id(
            obj["rubric_version"], _join(path, "rubric_version")
        ),
        "rubric_digest": _opt_sha256(
            obj.get("rubric_digest"), _join(path, "rubric_digest")
        ),
        "scorer_kind": _req_enum(
            obj["scorer_kind"],
            ALLOWED_SCORER_KINDS,
            _join(path, "scorer_kind"),
        ),
        "scorer_version": _req_id(
            obj["scorer_version"], _join(path, "scorer_version")
        ),
        "reviewer_identity_digest": _opt_sha256(
            obj.get("reviewer_identity_digest"),
            _join(path, "reviewer_identity_digest"),
        ),
        "gold_digest": _opt_sha256(
            obj.get("gold_digest"), _join(path, "gold_digest")
        ),
        "gold_applicable": _opt_bool(
            obj.get("gold_applicable"), _join(path, "gold_applicable")
        ),
        "status": _req_enum(
            obj["status"], ALLOWED_RECORD_STATUSES, _join(path, "status")
        ),
        "revoked": _req_bool(obj["revoked"], _join(path, "revoked")),
        "disputed": _req_bool(obj["disputed"], _join(path, "disputed")),
        "record_complete": (
            True
            if obj.get("record_complete") is None
            else _req_bool(
                obj["record_complete"], _join(path, "record_complete")
            )
        ),
        "has_score_field": "score" in obj,
        "score": _opt_num(obj.get("score"), _join(path, "score")),
        "has_achieved_field": "achieved" in obj,
        "achieved": _opt_bool(obj.get("achieved"), _join(path, "achieved")),
        "non_visible_metadata": (
            {}
            if non_vis is None
            else _thaw_clean(non_vis, _join(path, "non_visible_metadata"))
        ),
        "prior_record_id": _opt_id(
            obj.get("prior_record_id"), _join(path, "prior_record_id")
        ),
    }


def _check_reuse_identities(
    prev: Mapping[str, Any],
    curr: Mapping[str, Any],
    oid: str,
    reasons: list[dict[str, Any]],
) -> None:
    if prev["experiment_id"] != curr["experiment_id"]:
        _add_reason(
            reasons,
            "experiment_id_mismatch",
            "current.experiment_id",
            "object",
            oid,
        )
    if prev["unit_kind"] != curr["unit_kind"]:
        _add_reason(
            reasons, "unit_kind_mismatch", "current.unit_kind", "object", oid
        )
    if prev["object_id"] != curr["object_id"]:
        _add_reason(
            reasons, "object_id_mismatch", "current.object_id", "object", oid
        )
    if prev["evaluation_unit"] != curr["evaluation_unit"]:
        _add_reason(
            reasons,
            "evaluation_unit_mismatch",
            "current.evaluation_unit",
            "object",
            oid,
        )

    if prev["unit_kind"] == "joint_blind":
        for field, miss_code, diff_code in (
            (
                "comparison_id",
                "missing_comparison_id",
                "comparison_id_mismatch",
            ),
            ("left_cell_id", "missing_cell_identity", "cell_id_mismatch"),
            ("right_cell_id", "missing_cell_identity", "cell_id_mismatch"),
            ("left_run_id", "missing_run_identity", "run_id_mismatch"),
            ("right_run_id", "missing_run_identity", "run_id_mismatch"),
            (
                "left_output_version",
                "missing_output_version",
                "output_version_mismatch",
            ),
            (
                "right_output_version",
                "missing_output_version",
                "output_version_mismatch",
            ),
            (
                "left_output_digest",
                "missing_output_digest",
                "output_digest_mismatch",
            ),
            (
                "right_output_digest",
                "missing_output_digest",
                "output_digest_mismatch",
            ),
        ):
            if prev[field] is None or curr[field] is None:
                _add_reason(
                    reasons, miss_code, f"current.{field}", "object", oid
                )
            elif prev[field] != curr[field]:
                _add_reason(
                    reasons, diff_code, f"current.{field}", "object", oid
                )
    else:
        for field, miss_code, diff_code in (
            ("cell_id", "missing_cell_identity", "cell_id_mismatch"),
            ("run_id", "missing_run_identity", "run_id_mismatch"),
            (
                "output_version",
                "missing_output_version",
                "output_version_mismatch",
            ),
            (
                "output_digest",
                "missing_output_digest",
                "output_digest_mismatch",
            ),
        ):
            if prev[field] is None or curr[field] is None:
                _add_reason(
                    reasons, miss_code, f"current.{field}", "object", oid
                )
            elif prev[field] != curr[field]:
                _add_reason(
                    reasons, diff_code, f"current.{field}", "object", oid
                )
        if prev["unit_kind"] == "goal":
            for field, miss_code, diff_code in (
                ("goal_id", "missing_goal_id", "goal_id_mismatch"),
                ("goal_digest", "missing_goal_digest", "goal_digest_mismatch"),
                (
                    "completion_rule_version",
                    "missing_completion_rule",
                    "completion_rule_changed",
                ),
                (
                    "completion_rule_digest",
                    "missing_completion_rule",
                    "completion_rule_changed",
                ),
            ):
                if prev[field] is None or curr[field] is None:
                    _add_reason(
                        reasons, miss_code, f"current.{field}", "object", oid
                    )
                elif prev[field] != curr[field]:
                    _add_reason(
                        reasons, diff_code, f"current.{field}", "object", oid
                    )


def _check_reuse_blinding(
    prev: Mapping[str, Any],
    curr: Mapping[str, Any],
    oid: str,
    reasons: list[dict[str, Any]],
) -> None:
    p_bl = prev["blinding"]
    c_bl = curr["blinding"]
    is_joint = prev["unit_kind"] == "joint_blind"
    is_single = prev["unit_kind"] == "single_answer"
    if prev["unit_kind"] == "goal" and p_bl is None and c_bl is None:
        return
    if p_bl is None:
        _add_reason(
            reasons,
            "missing_blinding_evidence",
            "previous.blinding",
            "object",
            oid,
        )
    else:
        _check_blinding_single(
            p_bl,
            "previous.blinding",
            "object",
            oid,
            reasons,
            require_pair_slots=is_joint,
            require_blind_ids=is_single,
        )
    if c_bl is None:
        _add_reason(
            reasons,
            "missing_blinding_evidence",
            "current.blinding",
            "object",
            oid,
        )
    else:
        _check_blinding_single(
            c_bl,
            "current.blinding",
            "object",
            oid,
            reasons,
            require_pair_slots=is_joint,
            require_blind_ids=is_single,
        )
    if p_bl is not None and c_bl is not None:
        if p_bl["blinding_version"] != c_bl["blinding_version"]:
            _add_reason(
                reasons,
                "blinding_version_changed",
                "current.blinding.blinding_version",
                "object",
                oid,
            )
        if p_bl["blinding_map_digest"] != c_bl["blinding_map_digest"]:
            _add_reason(
                reasons,
                "blinding_map_changed",
                "current.blinding.blinding_map_digest",
                "object",
                oid,
            )
        if p_bl["blind_ids"] != c_bl["blind_ids"]:
            _add_reason(
                reasons,
                "blind_id_changed",
                "current.blinding.blind_ids",
                "object",
                oid,
            )


def reuse_decision(previous: Row, current: Row) -> ReuseDecision:
    """Decide whether a prior score/verdict can be reused under Spec 10.2.

    Fixes original execution, evaluation unit, and output version; compares
    only reviewer-visible materials digest, provenance, rules, scorer/reviewer,
    gold, presentation, blinding, and revocation/dispute flags. Never mutates
    or overwrites prior records and never marks outputs Bot-exportable.
    """
    prev = _parse_reuse_object(previous, "previous")
    curr = _parse_reuse_object(current, "current")
    oid = prev["object_id"]
    reasons: list[dict[str, Any]] = []

    # 1. Execution & evaluation-unit identity
    _check_reuse_identities(prev, curr, oid, reasons)

    # 2. Prior record completeness, revocation, dispute, and finality
    if prev["revoked"] or prev["status"] == "revoked":
        _add_reason(
            reasons, "prior_record_revoked", "previous.revoked", "object", oid
        )
    if curr["revoked"] or curr["status"] == "revoked":
        _add_reason(
            reasons, "prior_record_revoked", "current.revoked", "object", oid
        )
    if prev["disputed"] or prev["status"] == "disputed":
        _add_reason(
            reasons,
            "prior_record_disputed",
            "previous.disputed",
            "object",
            oid,
        )
    if curr["disputed"] or curr["status"] == "disputed":
        _add_reason(
            reasons,
            "prior_record_disputed",
            "current.disputed",
            "object",
            oid,
        )
    if prev["prior_record_id"] == prev["record_id"]:
        _add_reason(
            reasons,
            "cyclic_prior_record_chain",
            "previous.prior_record_id",
            "object",
            oid,
        )
    if curr["prior_record_id"] == curr["record_id"]:
        _add_reason(
            reasons,
            "cyclic_prior_record_chain",
            "current.prior_record_id",
            "object",
            oid,
        )
    if not prev["record_complete"] or prev["status"] == "incomplete":
        _add_reason(
            reasons,
            "prior_record_incomplete",
            "previous.record_complete",
            "object",
            oid,
        )
    elif prev["status"] not in FINAL_RECORD_STATUSES and prev[
        "status"
    ] not in ("revoked", "disputed"):
        _add_reason(
            reasons, "prior_record_not_final", "previous.status", "object", oid
        )
    if prev["unit_kind"] == "single_answer" and (
        not prev["has_score_field"] or prev["score"] is None
    ):
        _add_reason(
            reasons, "prior_score_missing", "previous.score", "object", oid
        )
    if prev["unit_kind"] == "goal" and (
        not prev["has_achieved_field"] or prev["achieved"] is None
    ):
        _add_reason(
            reasons,
            "prior_goal_verdict_missing",
            "previous.achieved",
            "object",
            oid,
        )

    # 3. Visible materials digest (Spec section 10.2)
    p_vmd = prev["visible_materials_digest"]
    c_vmd = curr["visible_materials_digest"]
    if p_vmd is None or c_vmd is None:
        _add_reason(
            reasons,
            "missing_visible_materials",
            "current.visible_materials",
            "object",
            oid,
        )
    elif p_vmd != c_vmd:
        _add_reason(
            reasons,
            "visible_materials_changed",
            "current.visible_materials",
            "object",
            oid,
        )
        p_vm = prev["visible_materials"]
        c_vm = curr["visible_materials"]
        if (
            p_vm is not None
            and c_vm is not None
            and p_vm["presentation_version"] != c_vm["presentation_version"]
        ):
            _add_reason(
                reasons,
                "presentation_changed",
                "current.visible_materials.presentation_version",
                "object",
                oid,
            )

    # 4. Display position & joint display order
    if prev["display_position"] != curr["display_position"]:
        _add_reason(
            reasons,
            "display_position_changed",
            "current.display_position",
            "object",
            oid,
        )
    if prev["unit_kind"] == "joint_blind":
        if prev["display_order"] is None or curr["display_order"] is None:
            _add_reason(
                reasons,
                "missing_display_order",
                "current.display_order",
                "object",
                oid,
            )
        elif prev["display_order"] != curr["display_order"]:
            _add_reason(
                reasons,
                "display_order_changed",
                "current.display_order",
                "object",
                oid,
            )
        if (
            prev["left_position"] != curr["left_position"]
            or prev["right_position"] != curr["right_position"]
        ):
            _add_reason(
                reasons,
                "display_position_changed",
                "current.left_position",
                "object",
                oid,
            )

    # 5. Provenance chain verification on both old and new materials
    _check_provenance(
        prev["provenance"], "previous.provenance", "object", oid, reasons
    )
    _check_provenance(
        curr["provenance"], "current.provenance", "object", oid, reasons
    )
    if prev["provenance"]["source_kind"] != curr["provenance"]["source_kind"]:
        _add_reason(
            reasons,
            "provenance_source_mismatch",
            "current.provenance.source_kind",
            "object",
            oid,
        )

    # 6. Protocol, rubric, scorer/reviewer identity, and gold standard
    for field, code in (
        ("evaluation_protocol_version", "evaluation_protocol_changed"),
        ("rubric_version", "rubric_version_changed"),
        ("rubric_digest", "rubric_digest_changed"),
        ("scorer_kind", "scorer_kind_changed"),
        ("scorer_version", "scorer_version_changed"),
        ("reviewer_identity_digest", "reviewer_identity_changed"),
        ("gold_digest", "gold_digest_changed"),
    ):
        if prev[field] != curr[field]:
            _add_reason(reasons, code, f"current.{field}", "object", oid)
    if (
        prev["scorer_kind"] in ("human", "hybrid")
        or curr["scorer_kind"] in ("human", "hybrid")
    ) and (
        prev["reviewer_identity_digest"] is None
        or curr["reviewer_identity_digest"] is None
    ):
        _add_reason(
            reasons,
            "missing_reviewer_identity",
            "current.reviewer_identity_digest",
            "object",
            oid,
        )
    if (
        prev["gold_applicable"] is True or curr["gold_applicable"] is True
    ) and (prev["gold_digest"] is None or curr["gold_digest"] is None):
        _add_reason(
            reasons,
            "missing_gold_digest",
            "current.gold_digest",
            "object",
            oid,
        )

    # 7. Blinding conditions and blind IDs
    _check_reuse_blinding(prev, curr, oid, reasons)

    # 8. Non-visible metadata delta (does NOT trigger needs_review!)
    non_vis_changed = audit_common.canonical_json_bytes(
        prev["non_visible_metadata"]
    ) != audit_common.canonical_json_bytes(curr["non_visible_metadata"])

    reason_codes, frozen_reasons = _dedup_codes(reasons)
    needs_review = len(reason_codes) > 0
    reused = not needs_review

    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "experiment_id": prev["experiment_id"],
        "unit_kind": prev["unit_kind"],
        "object_id": oid,
        "evaluation_unit": prev["evaluation_unit"],
        "previous_record_id": prev["record_id"],
        "cell_id": prev["cell_id"],
        "run_id": prev["run_id"],
        "output_version": prev["output_version"],
        "output_digest": prev["output_digest"],
        "comparison_id": prev["comparison_id"],
        "left_cell_id": prev["left_cell_id"],
        "right_cell_id": prev["right_cell_id"],
        "left_run_id": prev["left_run_id"],
        "right_run_id": prev["right_run_id"],
        "left_output_version": prev["left_output_version"],
        "right_output_version": prev["right_output_version"],
        "left_output_digest": prev["left_output_digest"],
        "right_output_digest": prev["right_output_digest"],
        "previous_visible_materials_digest": p_vmd,
        "current_visible_materials_digest": c_vmd,
        "decision": "reuse" if reused else "needs_review",
        "reused": reused,
        "needs_review": needs_review,
        "preserves_previous_record": True,
        "overwrites_previous_record": False,
        "bot_exportable": False,
        "non_visible_metadata_changed": non_vis_changed,
        "eligibility_recheck_required": True,
        "reason_codes": list(reason_codes),
        "reasons": _thaw_clean(frozen_reasons, "reasons"),
    }
    digest = audit_common.canonical_json_digest(body)
    return ReuseDecision(
        schema_version=SCHEMA_VERSION,
        scoring_protocol_version=SCORING_PROTOCOL_VERSION,
        experiment_id=prev["experiment_id"],
        unit_kind=prev["unit_kind"],
        object_id=oid,
        evaluation_unit=prev["evaluation_unit"],
        previous_record_id=prev["record_id"],
        cell_id=prev["cell_id"],
        run_id=prev["run_id"],
        output_version=prev["output_version"],
        output_digest=prev["output_digest"],
        comparison_id=prev["comparison_id"],
        left_cell_id=prev["left_cell_id"],
        right_cell_id=prev["right_cell_id"],
        left_run_id=prev["left_run_id"],
        right_run_id=prev["right_run_id"],
        left_output_version=prev["left_output_version"],
        right_output_version=prev["right_output_version"],
        left_output_digest=prev["left_output_digest"],
        right_output_digest=prev["right_output_digest"],
        previous_visible_materials_digest=p_vmd,
        current_visible_materials_digest=c_vmd,
        decision="reuse" if reused else "needs_review",
        reused=reused,
        needs_review=needs_review,
        preserves_previous_record=True,
        overwrites_previous_record=False,
        bot_exportable=False,
        non_visible_metadata_changed=non_vis_changed,
        eligibility_recheck_required=True,
        reason_codes=reason_codes,
        reasons=frozen_reasons,
        decision_digest=digest,
    )


def evaluate_reuse_batch(
    pairs: Sequence[tuple[Row, Row]],
) -> ReuseBatchSummary:
    """Evaluate score reuse across a batch of independent objects."""
    seq = _req_seq(pairs, "pairs")
    decisions: list[ReuseDecision] = []
    seen_ids: set[str] = set()
    explanations: dict[str, Any] = {}
    reused_ids: list[str] = []
    review_ids: list[str] = []
    non_vis_ids: list[str] = []
    recheck_ids: list[str] = []

    for idx, pair in enumerate(seq):
        p_seq = _req_seq(pair, f"pairs[{idx}]")
        if len(p_seq) != 2:
            raise ScoringError("invalid_format", f"pairs[{idx}]") from None
        dec = reuse_decision(p_seq[0], p_seq[1])
        if dec.object_id in seen_ids:
            raise ScoringError(
                "duplicate_object_id", f"pairs[{idx}].object_id"
            ) from None
        seen_ids.add(dec.object_id)
        decisions.append(dec)
        if dec.reused:
            reused_ids.append(dec.object_id)
            if dec.non_visible_metadata_changed:
                non_vis_ids.append(dec.object_id)
        else:
            review_ids.append(dec.object_id)
        if dec.eligibility_recheck_required:
            recheck_ids.append(dec.object_id)
        explanations[dec.object_id] = {
            "decision": dec.decision,
            "reused": dec.reused,
            "needs_review": dec.needs_review,
            "previous_record_id": dec.previous_record_id,
            "non_visible_metadata_changed": dec.non_visible_metadata_changed,
            "eligibility_recheck_required": dec.eligibility_recheck_required,
            "reason_codes": list(dec.reason_codes),
            "reasons": _thaw_clean(dec.reasons, "reasons"),
            "decision_digest": dec.decision_digest,
        }

    reused_t = tuple(reused_ids)
    review_t = tuple(review_ids)
    non_vis_t = tuple(non_vis_ids)
    recheck_t = tuple(recheck_ids)
    decisions_t = tuple(decisions)
    body = {
        "schema_version": SCHEMA_VERSION,
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "total": len(decisions_t),
        "reused": len(reused_t),
        "needs_review": len(review_t),
        "non_visible_only_changed": len(non_vis_t),
        "reused_object_ids": list(reused_t),
        "needs_review_object_ids": list(review_t),
        "non_visible_changed_object_ids": list(non_vis_t),
        "eligibility_recheck_object_ids": list(recheck_t),
        "decisions": [d.to_dict() for d in decisions_t],
        "explanations": explanations,
        "bot_exportable": False,
    }
    digest = audit_common.canonical_json_digest(body)
    return ReuseBatchSummary(
        schema_version=SCHEMA_VERSION,
        scoring_protocol_version=SCORING_PROTOCOL_VERSION,
        total=len(decisions_t),
        reused=len(reused_t),
        needs_review=len(review_t),
        non_visible_only_changed=len(non_vis_t),
        reused_object_ids=reused_t,
        needs_review_object_ids=review_t,
        non_visible_changed_object_ids=non_vis_t,
        eligibility_recheck_object_ids=recheck_t,
        decisions=decisions_t,
        explanations=_freeze_clean(explanations, "explanations"),
        bot_exportable=False,
        summary_digest=digest,
    )


# ---------------------------------------------------------------------------
# 2. Core Interface: attach_verdict
# ---------------------------------------------------------------------------


def _verify_eligibility_input(
    raw: Any, path: str
) -> dict[str, Any]:
    try:
        c5_eligibility.verify_eligibility_integrity(raw, path)
    except c5_eligibility.EligibilityError as exc:
        raise ScoringError(exc.code, exc.path) from None
    elig = (
        raw.to_dict()
        if isinstance(raw, c5_eligibility.EligibilityResult)
        else _thaw_clean(raw, path)
    )
    if elig["real_eligible"] and not (
        elig["eligible"] is True
        and elig["left_observation_mode"] == "observed"
        and elig["right_observation_mode"] == "observed"
    ):
        raise ScoringError("invalid_eligibility_invariant", path) from None
    return elig


def _parse_pair_input(pair: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    if isinstance(pair, c5_eligibility.EligibilityResult):
        elig = _verify_eligibility_input(pair, "pair")
        return elig, {"evaluation_form": None}
    if not isinstance(pair, Mapping):
        raise ScoringError("invalid_format", "pair") from None
    if "eligibility_digest" in pair and "eligibility" not in pair:
        elig = _verify_eligibility_input(pair, "pair")
        return elig, {"evaluation_form": None}

    _scan_safety(pair, "pair")
    env = _req_closed(pair, _PAIR_ENV_REQ, "pair", optional=_PAIR_ENV_OPT)
    if (
        _req_int(env["schema_version"], "pair.schema_version")
        != SCHEMA_VERSION
    ):
        raise ScoringError("invalid_format", "pair.schema_version") from None
    elig = _verify_eligibility_input(env["eligibility"], "pair.eligibility")
    eval_form = _req_enum(
        env["evaluation_form"],
        ALLOWED_EVALUATION_FORMS,
        "pair.evaluation_form",
    )
    _, left_vmd = _resolve_visible_materials(
        env,
        "pair",
        mat_key="left_visible_materials",
        digest_key="left_visible_materials_digest",
        expected_unit_kind="single_answer",
    )
    _, right_vmd = _resolve_visible_materials(
        env,
        "pair",
        mat_key="right_visible_materials",
        digest_key="right_visible_materials_digest",
        expected_unit_kind="single_answer",
    )
    _, joint_vmd = _resolve_visible_materials(
        env,
        "pair",
        mat_key="joint_visible_materials",
        digest_key="joint_visible_materials_digest",
        expected_unit_kind="joint_blind",
    )
    disp_order = _opt_display_order(
        env.get("display_order"), "pair.display_order"
    )
    left_pos = _opt_id(env.get("left_position"), "pair.left_position")
    right_pos = _opt_id(env.get("right_position"), "pair.right_position")
    if disp_order is not None:
        _check_display_positions_consistent(
            disp_order, left_pos, right_pos, "pair"
        )
    prev_ids_raw = env.get("previous_judgment_ids")
    prev_ids: tuple[str, ...] = ()
    if prev_ids_raw is not None:
        pseq = _req_seq(prev_ids_raw, "pair.previous_judgment_ids")
        prev_ids = tuple(
            _req_id(item, f"pair.previous_judgment_ids[{i}]")
            for i, item in enumerate(pseq)
        )
    expected: dict[str, Any] = {
        "evaluation_form": eval_form,
        "evaluation_protocol_version": _opt_id(
            env.get("evaluation_protocol_version"),
            "pair.evaluation_protocol_version",
        ),
        "rubric_version": _opt_id(
            env.get("rubric_version"), "pair.rubric_version"
        ),
        "rubric_digest": _opt_sha256(
            env.get("rubric_digest"), "pair.rubric_digest"
        ),
        "scorer_version": _opt_id(
            env.get("scorer_version"), "pair.scorer_version"
        ),
        "gold_digest": _opt_sha256(env.get("gold_digest"), "pair.gold_digest"),
        "left_visible_materials_digest": left_vmd,
        "right_visible_materials_digest": right_vmd,
        "joint_visible_materials_digest": joint_vmd,
        "blinding": _parse_blinding(env.get("blinding"), "pair.blinding"),
        "display_position": _opt_id(
            env.get("display_position"), "pair.display_position"
        ),
        "display_order": disp_order,
        "left_position": left_pos,
        "right_position": right_pos,
        "previous_judgment_ids": prev_ids,
        "require_real_eligible": bool(
            _opt_bool(
                env.get("require_real_eligible"), "pair.require_real_eligible"
            )
            or False
        ),
    }
    return elig, expected


def _parse_single_judgment(raw: Any, path: str) -> dict[str, Any]:
    _scan_safety(raw, path)
    if not isinstance(raw, Mapping):
        raise ScoringError("invalid_format", path) from None
    section = raw.get("section")
    if section != "single_answer":
        raise ScoringError(
            "section_mismatch", _join(path, "section")
        ) from None
    jm = _req_closed(
        raw, _SINGLE_JUDGMENT_REQ, path, optional=_SINGLE_JUDGMENT_OPT
    )
    if (
        _req_int(jm["schema_version"], _join(path, "schema_version"))
        != SCHEMA_VERSION
    ):
        raise ScoringError(
            "invalid_format", _join(path, "schema_version")
        ) from None
    vm, vmd = _resolve_visible_materials(
        jm, path, expected_unit_kind="single_answer"
    )
    _opt_ts(jm.get("recorded_ts"), _join(path, "recorded_ts"))
    _opt_int(jm.get("vote_count"), _join(path, "vote_count"), minimum=1)
    _opt_id(
        jm.get("panel_protocol_version"),
        _join(path, "panel_protocol_version"),
    )
    _opt_id(jm.get("object_id"), _join(path, "object_id"))
    _opt_enum(
        jm.get("evaluation_unit"),
        ALLOWED_EVALUATION_UNITS,
        _join(path, "evaluation_unit"),
    )
    if (
        jm.get("non_visible_metadata") is not None
        and not isinstance(jm["non_visible_metadata"], Mapping)
    ):
        raise ScoringError(
            "invalid_format", _join(path, "non_visible_metadata")
        ) from None
    return {
        "schema_version": SCHEMA_VERSION,
        "section": "single_answer",
        "record_id": _req_id(jm["record_id"], _join(path, "record_id")),
        "experiment_id": _req_id(
            jm["experiment_id"], _join(path, "experiment_id")
        ),
        "cell_id": _req_id(jm["cell_id"], _join(path, "cell_id")),
        "run_id": _req_id(jm["run_id"], _join(path, "run_id")),
        "output_version": _req_id(
            jm["output_version"], _join(path, "output_version")
        ),
        "output_digest": _req_sha256(
            jm["output_digest"], _join(path, "output_digest")
        ),
        "evaluation_protocol_version": _req_id(
            jm["evaluation_protocol_version"],
            _join(path, "evaluation_protocol_version"),
        ),
        "rubric_version": _req_id(
            jm["rubric_version"], _join(path, "rubric_version")
        ),
        "rubric_digest": _opt_sha256(
            jm.get("rubric_digest"), _join(path, "rubric_digest")
        ),
        "scorer_kind": _req_enum(
            jm["scorer_kind"], ALLOWED_SCORER_KINDS, _join(path, "scorer_kind")
        ),
        "scorer_version": _req_id(
            jm["scorer_version"], _join(path, "scorer_version")
        ),
        "gold_digest": _opt_sha256(
            jm.get("gold_digest"), _join(path, "gold_digest")
        ),
        "reviewer_identity_digest": _opt_sha256(
            jm.get("reviewer_identity_digest"),
            _join(path, "reviewer_identity_digest"),
        ),
        "status": _req_enum(
            jm["status"], ALLOWED_RECORD_STATUSES, _join(path, "status")
        ),
        "score": _opt_num(jm["score"], _join(path, "score")),
        "revoked": _req_bool(jm["revoked"], _join(path, "revoked")),
        "disputed": _req_bool(jm["disputed"], _join(path, "disputed")),
        "provenance": _parse_provenance(
            jm["provenance"], _join(path, "provenance")
        ),
        "visible_materials": vm,
        "visible_materials_digest": vmd,
        "display_position": _opt_id(
            jm.get("display_position"), _join(path, "display_position")
        ),
        "blinding": _parse_blinding(
            jm.get("blinding"), _join(path, "blinding")
        ),
        "prior_record_id": _opt_id(
            jm.get("prior_record_id"), _join(path, "prior_record_id")
        ),
    }


def _parse_joint_judgment(raw: Any, path: str) -> dict[str, Any]:
    _scan_safety(raw, path)
    if not isinstance(raw, Mapping):
        raise ScoringError("invalid_format", path) from None
    section = raw.get("section")
    if section != "joint_blind":
        raise ScoringError(
            "section_mismatch", _join(path, "section")
        ) from None
    jm = _req_closed(
        raw, _JOINT_JUDGMENT_REQ, path, optional=_JOINT_JUDGMENT_OPT
    )
    if (
        _req_int(jm["schema_version"], _join(path, "schema_version"))
        != SCHEMA_VERSION
    ):
        raise ScoringError(
            "invalid_format", _join(path, "schema_version")
        ) from None
    display_order = _req_display_order(
        jm["display_order"], _join(path, "display_order")
    )
    left_pos = _opt_id(jm.get("left_position"), _join(path, "left_position"))
    right_pos = _opt_id(
        jm.get("right_position"), _join(path, "right_position")
    )
    _check_display_positions_consistent(
        display_order, left_pos, right_pos, path
    )
    vm, vmd = _resolve_visible_materials(
        jm, path, expected_unit_kind="joint_blind"
    )
    _opt_ts(jm.get("recorded_ts"), _join(path, "recorded_ts"))
    _opt_id(jm.get("object_id"), _join(path, "object_id"))
    _opt_enum(
        jm.get("evaluation_unit"),
        ALLOWED_EVALUATION_UNITS,
        _join(path, "evaluation_unit"),
    )
    if (
        jm.get("non_visible_metadata") is not None
        and not isinstance(jm["non_visible_metadata"], Mapping)
    ):
        raise ScoringError(
            "invalid_format", _join(path, "non_visible_metadata")
        ) from None
    rec_kind = _opt_enum(
        jm.get("record_kind"),
        ALLOWED_JOINT_RECORD_KINDS,
        _join(path, "record_kind"),
    )
    panel_proto = _opt_enum(
        jm.get("panel_protocol"),
        ALLOWED_PANEL_PROTOCOLS,
        _join(path, "panel_protocol"),
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "section": "joint_blind",
        "record_id": _req_id(jm["record_id"], _join(path, "record_id")),
        "record_kind": "final" if rec_kind is None else rec_kind,
        "experiment_id": _req_id(
            jm["experiment_id"], _join(path, "experiment_id")
        ),
        "comparison_id": _req_id(
            jm["comparison_id"], _join(path, "comparison_id")
        ),
        "left_cell_id": _req_id(
            jm["left_cell_id"], _join(path, "left_cell_id")
        ),
        "right_cell_id": _req_id(
            jm["right_cell_id"], _join(path, "right_cell_id")
        ),
        "left_run_id": _req_id(jm["left_run_id"], _join(path, "left_run_id")),
        "right_run_id": _req_id(
            jm["right_run_id"], _join(path, "right_run_id")
        ),
        "left_output_version": _req_id(
            jm["left_output_version"], _join(path, "left_output_version")
        ),
        "right_output_version": _req_id(
            jm["right_output_version"], _join(path, "right_output_version")
        ),
        "left_output_digest": _req_sha256(
            jm["left_output_digest"], _join(path, "left_output_digest")
        ),
        "right_output_digest": _req_sha256(
            jm["right_output_digest"], _join(path, "right_output_digest")
        ),
        "display_order": display_order,
        "left_position": left_pos,
        "right_position": right_pos,
        "displayed_verdict": _opt_enum(
            jm["displayed_verdict"],
            ALLOWED_DISPLAYED_VERDICTS,
            _join(path, "displayed_verdict"),
        ),
        "resolved_verdict": _opt_enum(
            jm.get("resolved_verdict"),
            ALLOWED_CANONICAL_VERDICTS,
            _join(path, "resolved_verdict"),
        ),
        "panel_protocol": (
            "majority_vote" if panel_proto is None else panel_proto
        ),
        "expected_votes": _opt_int(
            jm.get("expected_votes"), _join(path, "expected_votes"), minimum=1
        ),
        "reviewer_identity_digest": _opt_sha256(
            jm.get("reviewer_identity_digest"),
            _join(path, "reviewer_identity_digest"),
        ),
        "blinding": _parse_blinding(jm["blinding"], _join(path, "blinding")),
        "evaluation_protocol_version": _req_id(
            jm["evaluation_protocol_version"],
            _join(path, "evaluation_protocol_version"),
        ),
        "rubric_version": _req_id(
            jm["rubric_version"], _join(path, "rubric_version")
        ),
        "rubric_digest": _opt_sha256(
            jm.get("rubric_digest"), _join(path, "rubric_digest")
        ),
        "scorer_kind": _req_enum(
            jm["scorer_kind"], ALLOWED_SCORER_KINDS, _join(path, "scorer_kind")
        ),
        "scorer_version": _req_id(
            jm["scorer_version"], _join(path, "scorer_version")
        ),
        "gold_digest": _opt_sha256(
            jm.get("gold_digest"), _join(path, "gold_digest")
        ),
        "status": _req_enum(
            jm["status"], ALLOWED_RECORD_STATUSES, _join(path, "status")
        ),
        "revoked": _req_bool(jm["revoked"], _join(path, "revoked")),
        "disputed": _req_bool(jm["disputed"], _join(path, "disputed")),
        "provenance": _parse_provenance(
            jm["provenance"], _join(path, "provenance")
        ),
        "visible_materials": vm,
        "visible_materials_digest": vmd,
        "prior_record_id": _opt_id(
            jm.get("prior_record_id"), _join(path, "prior_record_id")
        ),
    }


def _parse_judgments_for_form(
    judgments: Any, expected_form: str | None
) -> tuple[str, list[dict[str, Any]]]:
    seq = _req_seq(judgments, "judgments")
    resolved_form = expected_form
    parsed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(seq):
        jpath = f"judgments[{idx}]"
        if not isinstance(raw, Mapping):
            raise ScoringError("invalid_format", jpath) from None
        sec = raw.get("section")
        if sec not in ALLOWED_EVALUATION_FORMS:
            raise ScoringError(
                "section_mismatch", _join(jpath, "section")
            ) from None
        if resolved_form is None:
            resolved_form = str(sec)
        elif sec != resolved_form:
            raise ScoringError(
                "section_mismatch", _join(jpath, "section")
            ) from None
        item = (
            _parse_single_judgment(raw, jpath)
            if resolved_form == "single_answer"
            else _parse_joint_judgment(raw, jpath)
        )
        rid = item["record_id"]
        if rid in seen_ids:
            raise ScoringError(
                "duplicate_record_id", _join(jpath, "record_id")
            ) from None
        seen_ids.add(rid)
        parsed.append(item)
    return ("unknown" if resolved_form is None else resolved_form), parsed


def _build_pair_verdict(
    *,
    elig: Mapping[str, Any],
    eval_form: str,
    scored: bool,
    pairs: int,
    vote_count: int,
    has_valid_score: bool,
    has_valid_verdict: bool,
    score: float | None,
    left_score: float | None,
    right_score: float | None,
    delta: float | None,
    single_scores: Mapping[str, float],
    verdict: str | None,
    displayed_verdict: str | None,
    display_order: tuple[str, str] | None,
    blinding_map_digest: str | None,
    needs_review: bool,
    reordered: bool,
    record_ids: Sequence[str],
    previous_record_ids: Sequence[str],
    reasons: Sequence[dict[str, Any]],
) -> PairVerdict:
    elig_ok = bool(elig["eligible"])
    real_elig = bool(elig["real_eligible"])
    real_scored = bool(scored and real_elig)
    real_pairs = 1 if real_scored else 0
    reason_codes, frozen_reasons = _dedup_codes(reasons)
    elig_ex = tuple(str(c) for c in elig["exclusion_codes"])
    rec_t = tuple(sorted(set(record_ids)))
    prev_t = tuple(sorted(set(previous_record_ids)))
    ss_plain = {k: float(v) for k, v in single_scores.items()}
    body = {
        "schema_version": SCHEMA_VERSION,
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "comparison_id": elig["comparison_id"],
        "experiment_id": elig["experiment_id"],
        "evaluation_form": eval_form,
        "left_cell_id": elig["left_cell_id"],
        "right_cell_id": elig["right_cell_id"],
        "left_arm_id": elig["left_arm_id"],
        "right_arm_id": elig["right_arm_id"],
        "left_run_id": elig["left_run_id"],
        "right_run_id": elig["right_run_id"],
        "left_output_version": elig["left_output_version"],
        "right_output_version": elig["right_output_version"],
        "left_output_digest": elig["left_output_digest"],
        "right_output_digest": elig["right_output_digest"],
        "eligibility_digest": elig["eligibility_digest"],
        "eligible": elig_ok,
        "real_eligible": real_elig,
        "scored": scored,
        "real_scored": real_scored,
        "pairs": pairs,
        "real_pairs": real_pairs,
        "vote_count": vote_count,
        "has_valid_score": has_valid_score,
        "has_valid_verdict": has_valid_verdict,
        "score": score,
        "left_score": left_score,
        "right_score": right_score,
        "delta": delta,
        "single_scores": ss_plain,
        "verdict": verdict,
        "displayed_verdict": displayed_verdict,
        "display_order": (
            None if display_order is None else list(display_order)
        ),
        "blinding_map_digest": blinding_map_digest,
        "needs_review": needs_review,
        "reordered": reordered,
        "record_ids": list(rec_t),
        "previous_record_ids": list(prev_t),
        "eligibility_exclusion_codes": list(elig_ex),
        "reason_codes": list(reason_codes),
        "reasons": _thaw_clean(frozen_reasons, "reasons"),
        "bot_exportable": False,
    }
    digest = audit_common.canonical_json_digest(body)
    return PairVerdict(
        schema_version=SCHEMA_VERSION,
        scoring_protocol_version=SCORING_PROTOCOL_VERSION,
        comparison_id=str(elig["comparison_id"]),
        experiment_id=str(elig["experiment_id"]),
        evaluation_form=eval_form,
        left_cell_id=str(elig["left_cell_id"]),
        right_cell_id=str(elig["right_cell_id"]),
        left_arm_id=str(elig["left_arm_id"]),
        right_arm_id=str(elig["right_arm_id"]),
        left_run_id=elig["left_run_id"],
        right_run_id=elig["right_run_id"],
        left_output_version=elig["left_output_version"],
        right_output_version=elig["right_output_version"],
        left_output_digest=elig["left_output_digest"],
        right_output_digest=elig["right_output_digest"],
        eligibility_digest=str(elig["eligibility_digest"]),
        eligible=elig_ok,
        real_eligible=real_elig,
        scored=scored,
        real_scored=real_scored,
        pairs=pairs,
        real_pairs=real_pairs,
        vote_count=vote_count,
        has_valid_score=has_valid_score,
        has_valid_verdict=has_valid_verdict,
        score=score,
        left_score=left_score,
        right_score=right_score,
        delta=delta,
        single_scores=MappingProxyType(ss_plain),
        verdict=verdict,
        displayed_verdict=displayed_verdict,
        display_order=display_order,
        blinding_map_digest=blinding_map_digest,
        needs_review=needs_review,
        reordered=reordered,
        record_ids=rec_t,
        previous_record_ids=prev_t,
        eligibility_exclusion_codes=elig_ex,
        reason_codes=reason_codes,
        reasons=frozen_reasons,
        bot_exportable=False,
        verdict_digest=digest,
    )


def _validate_single_side_judgment(
    item: Mapping[str, Any],
    *,
    side: str,
    elig: Mapping[str, Any],
    expected: Mapping[str, Any],
    reasons: list[dict[str, Any]],
) -> tuple[bool, bool]:
    """Validate one side of a single_answer pair; return (valid, needs_rev)."""
    cid = str(elig[f"{side}_cell_id"])
    path = f"judgments.{side}"
    before = len(reasons)
    needs_rev = False

    if item["experiment_id"] != elig["experiment_id"]:
        _add_reason(
            reasons,
            "experiment_id_mismatch",
            f"{path}.experiment_id",
            "cell",
            cid,
        )
        needs_rev = True
    exp_run_id = elig[f"{side}_run_id"]
    if exp_run_id is None or item["run_id"] != exp_run_id:
        _add_reason(reasons, "run_id_mismatch", f"{path}.run_id", "cell", cid)
        needs_rev = True
    if (
        elig[f"{side}_output_version"] is None
        or item["output_version"] != elig[f"{side}_output_version"]
    ):
        _add_reason(
            reasons,
            "output_version_mismatch",
            f"{path}.output_version",
            "cell",
            cid,
        )
        needs_rev = True
    if (
        elig[f"{side}_output_digest"] is None
        or item["output_digest"] != elig[f"{side}_output_digest"]
    ):
        _add_reason(
            reasons,
            "output_digest_mismatch",
            f"{path}.output_digest",
            "cell",
            cid,
        )
        needs_rev = True

    if item["revoked"] or item["status"] == "revoked":
        _add_reason(reasons, "record_revoked", f"{path}.revoked", "cell", cid)
        needs_rev = True
    if item["disputed"] or item["status"] == "disputed":
        _add_reason(
            reasons, "record_disputed", f"{path}.disputed", "cell", cid
        )
        needs_rev = True
    if item["status"] not in FINAL_RECORD_STATUSES and item["status"] not in (
        "revoked",
        "disputed",
    ):
        _add_reason(
            reasons, "judgment_not_final", f"{path}.status", "cell", cid
        )
    if item["score"] is None:
        _add_reason(
            reasons, f"missing_{side}_score", f"{path}.score", "cell", cid
        )

    prov_before = len(reasons)
    _check_provenance(
        item["provenance"], f"{path}.provenance", "cell", cid, reasons
    )
    if len(reasons) > prov_before:
        needs_rev = True

    if item["blinding"] is not None:
        bl_before = len(reasons)
        _check_blinding_single(
            item["blinding"],
            f"{path}.blinding",
            "cell",
            cid,
            reasons,
            require_blind_ids=True,
        )
        if len(reasons) > bl_before:
            needs_rev = True

    exp_bl = expected.get("blinding")
    if exp_bl is not None:
        if item["blinding"] is None:
            _add_reason(
                reasons,
                "missing_blinding_evidence",
                f"{path}.blinding",
                "cell",
                cid,
            )
            needs_rev = True
        else:
            if (
                item["blinding"]["blinding_version"]
                != exp_bl["blinding_version"]
            ):
                _add_reason(
                    reasons,
                    "blinding_version_changed",
                    f"{path}.blinding.blinding_version",
                    "cell",
                    cid,
                )
                needs_rev = True
            if (
                item["blinding"]["blinding_map_digest"]
                != exp_bl["blinding_map_digest"]
            ):
                _add_reason(
                    reasons,
                    "blinding_map_changed",
                    f"{path}.blinding.blinding_map_digest",
                    "cell",
                    cid,
                )
                needs_rev = True
            exp_bids = exp_bl["blind_ids"]
            if exp_bids:
                item_bids = item["blinding"]["blind_ids"]
                if side in exp_bids:
                    item_val = item_bids.get(side, item_bids.get("single"))
                    if item_val != exp_bids[side]:
                        _add_reason(
                            reasons,
                            "blind_id_changed",
                            f"{path}.blinding.blind_ids",
                            "cell",
                            cid,
                        )
                        needs_rev = True
                elif item_bids != exp_bids:
                    _add_reason(
                        reasons,
                        "blind_id_changed",
                        f"{path}.blinding.blind_ids",
                        "cell",
                        cid,
                    )
                    needs_rev = True

    if (
        item["scorer_kind"] in ("human", "hybrid")
        and item["reviewer_identity_digest"] is None
    ):
        _add_reason(
            reasons,
            "missing_reviewer_identity",
            f"{path}.reviewer_identity_digest",
            "cell",
            cid,
        )
        needs_rev = True

    exp_vmd = expected.get(f"{side}_visible_materials_digest")
    if exp_vmd is not None:
        if item["visible_materials_digest"] is None:
            _add_reason(
                reasons,
                "missing_visible_materials",
                f"{path}.visible_materials",
                "cell",
                cid,
            )
            needs_rev = True
        elif item["visible_materials_digest"] != exp_vmd:
            _add_reason(
                reasons,
                "visible_materials_changed",
                f"{path}.visible_materials",
                "cell",
                cid,
            )
            needs_rev = True

    for field, code in (
        ("evaluation_protocol_version", "evaluation_protocol_changed"),
        ("rubric_version", "rubric_version_changed"),
        ("rubric_digest", "rubric_digest_changed"),
        ("scorer_version", "scorer_version_changed"),
        ("gold_digest", "gold_digest_changed"),
        ("display_position", "display_position_changed"),
    ):
        exp_val = expected.get(field)
        if exp_val is not None and item[field] != exp_val:
            _add_reason(reasons, code, f"{path}.{field}", "cell", cid)
            needs_rev = True

    return (len(reasons) == before), needs_rev


def _resolve_superseded_finals(
    items: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], bool]:
    """Separate active finals from explicitly superseded revoked records.

    Preserves all superseded record IDs without overwriting them. Returns
    ``(effective_items, superseded_ids, has_cycle)``. Any self-reference or
    cycle in ``prior_record_id`` links sets ``has_cycle=True`` and fails
    closed. Any revoked record NOT explicitly chained via ``prior_record_id``
    remains in ``effective_items`` so callers fail closed.
    """
    by_id = {it["record_id"]: it for it in items}
    for it in items:
        if it["prior_record_id"] == it["record_id"]:
            return list(items), [], True
        seen_walk: set[str] = {it["record_id"]}
        nxt = it["prior_record_id"]
        while nxt is not None and nxt in by_id:
            if nxt in seen_walk:
                return list(items), [], True
            seen_walk.add(nxt)
            nxt = by_id[nxt]["prior_record_id"]

    active = [
        it for it in items if not it["revoked"] and it["status"] != "revoked"
    ]
    revoked = [
        it for it in items if it["revoked"] or it["status"] == "revoked"
    ]
    if len(active) != 1 or not revoked:
        return list(items), [], False
    rev_by_id = {it["record_id"]: it for it in revoked}
    chained: list[str] = []
    cur_prior = active[0]["prior_record_id"]
    while cur_prior is not None and cur_prior in rev_by_id:
        if cur_prior in chained:
            return list(items), [], True
        chained.append(cur_prior)
        cur_prior = rev_by_id[cur_prior]["prior_record_id"]
    if len(chained) == len(revoked):
        return active, chained, False
    return list(items), [], False


def _attach_single_answer(
    elig: Mapping[str, Any],
    expected: Mapping[str, Any],
    parsed: Sequence[dict[str, Any]],
) -> PairVerdict:
    cid = str(elig["comparison_id"])
    left_cid = str(elig["left_cell_id"])
    right_cid = str(elig["right_cell_id"])
    left_items = [j for j in parsed if j["cell_id"] == left_cid]
    right_items = [j for j in parsed if j["cell_id"] == right_cid]
    reasons: list[dict[str, Any]] = []
    needs_rev = False
    rec_ids: list[str] = []
    prev_ids: list[str] = list(expected.get("previous_judgment_ids", ()))

    def _pick(
        items: Sequence[dict[str, Any]], side: str
    ) -> dict[str, Any] | None:
        nonlocal needs_rev
        if not items:
            _add_reason(
                reasons,
                f"missing_{side}_judgment",
                f"judgments.{side}",
                "comparison",
                cid,
            )
            return None
        eff_items, superseded_ids, has_cycle = _resolve_superseded_finals(
            items
        )
        prev_ids.extend(superseded_ids)
        if has_cycle:
            _add_reason(
                reasons,
                "cyclic_prior_record_chain",
                f"judgments.{side}.prior_record_id",
                "comparison",
                cid,
            )
            needs_rev = True
        if len(eff_items) > 1:
            _add_reason(
                reasons,
                "conflicting_final_judgments",
                f"judgments.{side}",
                "comparison",
                cid,
            )
            needs_rev = True
            for it in eff_items:
                rec_ids.append(it["record_id"])
                if it["prior_record_id"] is not None:
                    prev_ids.append(it["prior_record_id"])
            return None
        chosen = eff_items[0]
        rec_ids.append(chosen["record_id"])
        if chosen["prior_record_id"] is not None:
            prev_ids.append(chosen["prior_record_id"])
        return chosen

    left_j = _pick(left_items, "left")
    right_j = _pick(right_items, "right")

    left_ok = False
    right_ok = False
    if left_j is not None:
        left_ok, l_nr = _validate_single_side_judgment(
            left_j, side="left", elig=elig, expected=expected, reasons=reasons
        )
        needs_rev = needs_rev or l_nr
    if right_j is not None:
        right_ok, r_nr = _validate_single_side_judgment(
            right_j,
            side="right",
            elig=elig,
            expected=expected,
            reasons=reasons,
        )
        needs_rev = needs_rev or r_nr

    if left_j is not None and right_j is not None:
        for field in (
            "evaluation_protocol_version",
            "rubric_version",
            "rubric_digest",
            "scorer_kind",
            "scorer_version",
            "gold_digest",
        ):
            if left_j[field] != right_j[field]:
                _add_reason(
                    reasons,
                    "cross_arm_rule_mismatch",
                    f"judgments.{field}",
                    "comparison",
                    cid,
                )
                needs_rev = True
        l_bl = left_j["blinding"]
        r_bl = right_j["blinding"]
        if (l_bl is None) != (r_bl is None) or (
            l_bl is not None
            and r_bl is not None
            and (
                l_bl["blinding_version"] != r_bl["blinding_version"]
                or l_bl["blinding_map_digest"] != r_bl["blinding_map_digest"]
            )
        ):
            _add_reason(
                reasons,
                "cross_arm_blinding_mismatch",
                "judgments.blinding",
                "comparison",
                cid,
            )
            needs_rev = True

    if left_ok and right_ok and not reasons and left_j and right_j:
        l_sc = float(left_j["score"])
        r_sc = float(right_j["score"])
        delta = r_sc - l_sc
        bl_dig = (
            None
            if left_j["blinding"] is None
            else left_j["blinding"]["blinding_map_digest"]
        )
        return _build_pair_verdict(
            elig=elig,
            eval_form="single_answer",
            scored=True,
            pairs=1,
            vote_count=0,
            has_valid_score=True,
            has_valid_verdict=True,
            score=delta,
            left_score=l_sc,
            right_score=r_sc,
            delta=delta,
            single_scores={"left": l_sc, "right": r_sc},
            verdict=None,
            displayed_verdict=None,
            display_order=None,
            blinding_map_digest=bl_dig,
            needs_review=False,
            reordered=False,
            record_ids=rec_ids,
            previous_record_ids=prev_ids,
            reasons=reasons,
        )

    return _build_pair_verdict(
        elig=elig,
        eval_form="single_answer",
        scored=False,
        pairs=0,
        vote_count=0,
        has_valid_score=False,
        has_valid_verdict=False,
        score=None,
        left_score=None,
        right_score=None,
        delta=None,
        single_scores={},
        verdict=None,
        displayed_verdict=None,
        display_order=None,
        blinding_map_digest=None,
        needs_review=needs_rev,
        reordered=False,
        record_ids=rec_ids,
        previous_record_ids=prev_ids,
        reasons=reasons,
    )


def _validate_joint_record(
    item: Mapping[str, Any],
    *,
    idx: int,
    elig: Mapping[str, Any],
    expected: Mapping[str, Any],
    reasons: list[dict[str, Any]],
) -> tuple[str | None, bool, bool]:
    """Validate one joint_blind record; return (resolved, needs_rev, reord)."""
    cid = str(elig["comparison_id"])
    path = f"judgments[{idx}]"
    needs_rev = False
    reordered = False

    if item["experiment_id"] != elig["experiment_id"]:
        _add_reason(
            reasons,
            "experiment_id_mismatch",
            f"{path}.experiment_id",
            "comparison",
            cid,
        )
        needs_rev = True
    if item["comparison_id"] != cid:
        _add_reason(
            reasons,
            "comparison_id_mismatch",
            f"{path}.comparison_id",
            "comparison",
            cid,
        )
        needs_rev = True
    for field, code in (
        ("left_cell_id", "cell_id_mismatch"),
        ("right_cell_id", "cell_id_mismatch"),
        ("left_run_id", "run_id_mismatch"),
        ("right_run_id", "run_id_mismatch"),
        ("left_output_version", "output_version_mismatch"),
        ("right_output_version", "output_version_mismatch"),
        ("left_output_digest", "output_digest_mismatch"),
        ("right_output_digest", "output_digest_mismatch"),
    ):
        if elig[field] is None or item[field] != elig[field]:
            _add_reason(reasons, code, f"{path}.{field}", "comparison", cid)
            needs_rev = True

    if item["revoked"] or item["status"] == "revoked":
        _add_reason(
            reasons, "record_revoked", f"{path}.revoked", "comparison", cid
        )
        needs_rev = True
    if item["disputed"] or item["status"] == "disputed":
        _add_reason(
            reasons, "record_disputed", f"{path}.disputed", "comparison", cid
        )
        needs_rev = True
    if item["status"] not in FINAL_RECORD_STATUSES and item["status"] not in (
        "revoked",
        "disputed",
    ):
        _add_reason(
            reasons, "judgment_not_final", f"{path}.status", "comparison", cid
        )

    before_prov = len(reasons)
    _check_provenance(
        item["provenance"], f"{path}.provenance", "comparison", cid, reasons
    )
    if len(reasons) > before_prov:
        needs_rev = True

    before_bl = len(reasons)
    _check_blinding_single(
        item["blinding"],
        f"{path}.blinding",
        "comparison",
        cid,
        reasons,
        require_pair_slots=True,
    )
    if len(reasons) > before_bl:
        needs_rev = True

    exp_order = expected.get("display_order")
    if exp_order is not None and item["display_order"] != exp_order:
        _add_reason(
            reasons,
            "display_order_changed",
            f"{path}.display_order",
            "comparison",
            cid,
        )
        needs_rev = True
        reordered = True

    exp_lpos = expected.get("left_position")
    if exp_lpos is not None and item["left_position"] != exp_lpos:
        _add_reason(
            reasons,
            "display_position_changed",
            f"{path}.left_position",
            "comparison",
            cid,
        )
        needs_rev = True
        reordered = True

    exp_rpos = expected.get("right_position")
    if exp_rpos is not None and item["right_position"] != exp_rpos:
        _add_reason(
            reasons,
            "display_position_changed",
            f"{path}.right_position",
            "comparison",
            cid,
        )
        needs_rev = True
        reordered = True

    if (
        item["record_kind"] == "vote"
        or item["scorer_kind"] in ("human", "hybrid")
    ) and item["reviewer_identity_digest"] is None:
        _add_reason(
            reasons,
            "missing_reviewer_identity",
            f"{path}.reviewer_identity_digest",
            "comparison",
            cid,
        )
        needs_rev = True

    exp_bl = expected.get("blinding")
    if exp_bl is not None and item["blinding"] is not None:
        if item["blinding"]["blinding_version"] != exp_bl["blinding_version"]:
            _add_reason(
                reasons,
                "blinding_version_changed",
                f"{path}.blinding.blinding_version",
                "comparison",
                cid,
            )
            needs_rev = True
        if (
            item["blinding"]["blinding_map_digest"]
            != exp_bl["blinding_map_digest"]
        ):
            _add_reason(
                reasons,
                "blinding_map_changed",
                f"{path}.blinding.blinding_map_digest",
                "comparison",
                cid,
            )
            needs_rev = True
        if item["blinding"]["blind_ids"] != exp_bl["blind_ids"]:
            _add_reason(
                reasons,
                "blind_id_changed",
                f"{path}.blinding.blind_ids",
                "comparison",
                cid,
            )
            needs_rev = True

    exp_vmd = expected.get("joint_visible_materials_digest")
    if exp_vmd is not None:
        if item["visible_materials_digest"] is None:
            _add_reason(
                reasons,
                "missing_visible_materials",
                f"{path}.visible_materials",
                "comparison",
                cid,
            )
            needs_rev = True
        elif item["visible_materials_digest"] != exp_vmd:
            _add_reason(
                reasons,
                "visible_materials_changed",
                f"{path}.visible_materials",
                "comparison",
                cid,
            )
            needs_rev = True

    for field, code in (
        ("evaluation_protocol_version", "evaluation_protocol_changed"),
        ("rubric_version", "rubric_version_changed"),
        ("rubric_digest", "rubric_digest_changed"),
        ("scorer_version", "scorer_version_changed"),
        ("gold_digest", "gold_digest_changed"),
    ):
        exp_val = expected.get(field)
        if exp_val is not None and item[field] != exp_val:
            _add_reason(reasons, code, f"{path}.{field}", "comparison", cid)
            needs_rev = True

    displayed = item["displayed_verdict"]
    if displayed is None:
        _add_reason(
            reasons,
            "missing_joint_verdict",
            f"{path}.displayed_verdict",
            "comparison",
            cid,
        )
        return None, needs_rev, reordered

    resolved = _resolve_joint_verdict(displayed, item["display_order"])
    if (
        item["resolved_verdict"] is not None
        and item["resolved_verdict"] != resolved
    ):
        _add_reason(
            reasons,
            "verdict_mapping_mismatch",
            f"{path}.resolved_verdict",
            "comparison",
            cid,
        )
        needs_rev = True
        return None, needs_rev, reordered

    return resolved, needs_rev, reordered


def _aggregate_joint_votes(
    votes: Sequence[dict[str, Any]],
    vote_resolved: Sequence[str | None],
    cid: str,
    reasons: list[dict[str, Any]],
) -> tuple[str | None, bool]:
    needs_rev = False
    ref = votes[0]
    seen_reviewers: set[str] = set()
    for idx, vote in enumerate(votes):
        for field in (
            "display_order",
            "visible_materials_digest",
            "evaluation_protocol_version",
            "rubric_version",
            "rubric_digest",
            "scorer_kind",
            "scorer_version",
            "gold_digest",
            "panel_protocol",
            "expected_votes",
        ):
            if vote[field] != ref[field]:
                _add_reason(
                    reasons,
                    "panel_vote_inconsistent",
                    f"judgments[{idx}].{field}",
                    "comparison",
                    cid,
                )
                needs_rev = True
        if vote["blinding"] != ref["blinding"]:
            _add_reason(
                reasons,
                "panel_blinding_inconsistent",
                f"judgments[{idx}].blinding",
                "comparison",
                cid,
            )
            needs_rev = True
        rev_id = vote["reviewer_identity_digest"]
        if rev_id is not None:
            if rev_id in seen_reviewers:
                _add_reason(
                    reasons,
                    "duplicate_reviewer_vote",
                    f"judgments[{idx}].reviewer_identity_digest",
                    "comparison",
                    cid,
                )
                needs_rev = True
            seen_reviewers.add(rev_id)

    exp_votes = ref["expected_votes"]
    if exp_votes is not None and len(votes) != exp_votes:
        _add_reason(
            reasons,
            "incomplete_vote_panel",
            "judgments",
            "comparison",
            cid,
        )
        needs_rev = True

    proto = ref["panel_protocol"]
    total = len(vote_resolved)
    if proto == "single_adjudicator" and total != 1:
        _add_reason(
            reasons,
            "single_adjudicator_multiple_votes",
            "judgments",
            "comparison",
            cid,
        )
        return None, True

    if any(v is None for v in vote_resolved):
        return None, needs_rev

    counts: dict[str, int] = {}
    for res in vote_resolved:
        if res is not None:
            counts[res] = counts.get(res, 0) + 1

    if proto == "unanimous":
        if len(counts) != 1:
            _add_reason(
                reasons,
                "unresolved_panel_disagreement",
                "judgments",
                "comparison",
                cid,
            )
            return None, True
        return next(iter(counts)), needs_rev

    # majority_vote (strict majority > total / 2)
    winner: str | None = None
    for verdict_val, cnt in counts.items():
        if cnt * 2 > total:
            winner = verdict_val
            break
    if winner is None:
        _add_reason(
            reasons, "no_panel_majority", "judgments", "comparison", cid
        )
        return None, True
    return winner, needs_rev


def _attach_joint_blind(
    elig: Mapping[str, Any],
    expected: Mapping[str, Any],
    parsed: Sequence[dict[str, Any]],
) -> PairVerdict:
    cid = str(elig["comparison_id"])
    relevant = [j for j in parsed if j["comparison_id"] == cid]
    reasons: list[dict[str, Any]] = []
    needs_rev = False
    reordered = False
    prev_ids = list(expected.get("previous_judgment_ids", ()))

    if not relevant:
        _add_reason(
            reasons, "missing_joint_judgment", "judgments", "comparison", cid
        )
        return _build_pair_verdict(
            elig=elig,
            eval_form="joint_blind",
            scored=False,
            pairs=0,
            vote_count=0,
            has_valid_score=False,
            has_valid_verdict=False,
            score=None,
            left_score=None,
            right_score=None,
            delta=None,
            single_scores={},
            verdict=None,
            displayed_verdict=None,
            display_order=None,
            blinding_map_digest=None,
            needs_review=False,
            reordered=False,
            record_ids=(),
            previous_record_ids=prev_ids,
            reasons=reasons,
        )

    raw_finals = [j for j in relevant if j["record_kind"] == "final"]
    raw_votes = [j for j in relevant if j["record_kind"] == "vote"]
    eff_finals, superseded_ids, has_cycle = _resolve_superseded_finals(
        raw_finals
    )
    prev_ids.extend(superseded_ids)
    if has_cycle or any(
        v["prior_record_id"] == v["record_id"] for v in raw_votes
    ):
        _add_reason(
            reasons,
            "cyclic_prior_record_chain",
            "judgments.prior_record_id",
            "comparison",
            cid,
        )
        needs_rev = True
    eff_all = [*eff_finals, *raw_votes]
    rec_ids = [j["record_id"] for j in eff_all]
    for j in eff_all:
        if j["prior_record_id"] is not None:
            prev_ids.append(j["prior_record_id"])

    finals: list[tuple[dict[str, Any], str | None]] = []
    votes: list[dict[str, Any]] = []
    vote_resolved: list[str | None] = []
    for idx, item in enumerate(eff_all):
        resolved, nr, reord = _validate_joint_record(
            item, idx=idx, elig=elig, expected=expected, reasons=reasons
        )
        needs_rev = needs_rev or nr
        reordered = reordered or reord
        if item["record_kind"] == "vote":
            votes.append(item)
            vote_resolved.append(resolved)
        else:
            finals.append((item, resolved))

    if len(finals) > 1:
        _add_reason(
            reasons,
            "conflicting_final_judgments",
            "judgments",
            "comparison",
            cid,
        )
        needs_rev = True

    panel_verdict: str | None = None
    if votes:
        panel_verdict, p_nr = _aggregate_joint_votes(
            votes, vote_resolved, cid, reasons
        )
        needs_rev = needs_rev or p_nr

    final_verdict: str | None = None
    if len(finals) == 1:
        final_verdict = finals[0][1]

    chosen_verdict: str | None = None
    if votes and len(finals) == 1:
        final_item = finals[0][0]
        vote_ref = votes[0]
        for field in (
            "display_order",
            "blinding",
            "visible_materials_digest",
            "evaluation_protocol_version",
            "rubric_version",
            "rubric_digest",
            "scorer_kind",
            "scorer_version",
            "gold_digest",
        ):
            if final_item[field] != vote_ref[field]:
                _add_reason(
                    reasons,
                    "panel_adjudication_inconsistent",
                    f"judgments.{field}",
                    "comparison",
                    cid,
                )
                needs_rev = True
        if panel_verdict != final_verdict:
            _add_reason(
                reasons,
                "panel_adjudication_conflict",
                "judgments",
                "comparison",
                cid,
            )
            needs_rev = True
        elif not reasons:
            chosen_verdict = final_verdict
    elif len(finals) == 1:
        chosen_verdict = final_verdict
    elif votes:
        chosen_verdict = panel_verdict

    ref = finals[0][0] if finals else votes[0]
    vote_cnt = len(votes) if votes else 1
    if not reasons and chosen_verdict is not None:
        disp_v = (
            ref["displayed_verdict"]
            if len(finals) == 1
            else (
                "tie"
                if chosen_verdict == "tie"
                else (
                    "display_left_win"
                    if (
                        (
                            chosen_verdict == "left_win"
                            and ref["display_order"][0] == "left"
                        )
                        or (
                            chosen_verdict == "right_win"
                            and ref["display_order"][0] == "right"
                        )
                    )
                    else "display_right_win"
                )
            )
        )
        bl_dig = (
            None
            if ref["blinding"] is None
            else ref["blinding"]["blinding_map_digest"]
        )
        return _build_pair_verdict(
            elig=elig,
            eval_form="joint_blind",
            scored=True,
            pairs=1,
            vote_count=vote_cnt,
            has_valid_score=False,
            has_valid_verdict=True,
            score=None,
            left_score=None,
            right_score=None,
            delta=None,
            single_scores={},
            verdict=chosen_verdict,
            displayed_verdict=disp_v,
            display_order=ref["display_order"],
            blinding_map_digest=bl_dig,
            needs_review=False,
            reordered=False,
            record_ids=rec_ids,
            previous_record_ids=prev_ids,
            reasons=reasons,
        )

    fail_disp_order = None if len(finals) > 1 else ref["display_order"]
    fail_bl_dig = (
        None
        if (len(finals) > 1 or ref["blinding"] is None)
        else ref["blinding"]["blinding_map_digest"]
    )
    return _build_pair_verdict(
        elig=elig,
        eval_form="joint_blind",
        scored=False,
        pairs=0,
        vote_count=vote_cnt,
        has_valid_score=False,
        has_valid_verdict=False,
        score=None,
        left_score=None,
        right_score=None,
        delta=None,
        single_scores={},
        verdict=None,
        displayed_verdict=None,
        display_order=fail_disp_order,
        blinding_map_digest=fail_bl_dig,
        needs_review=needs_rev,
        reordered=reordered,
        record_ids=rec_ids,
        previous_record_ids=prev_ids,
        reasons=reasons,
    )


def attach_verdict(pair: Row, judgments: Rows) -> PairVerdict:
    """Verify pair eligibility first, then attach single or joint verdicts.

    Never fills missing judgments with zero, distinguishes valid zero ``0.0``
    from unadjudicated ``None``, never invents single scores for joint-blind
    verdicts, prevents multi-vote double counting, and enforces the Task 25
    ``real_eligible`` gate.
    """
    elig, expected = _parse_pair_input(pair)
    eval_form, parsed = _parse_judgments_for_form(
        judgments, expected["evaluation_form"]
    )
    cid = str(elig["comparison_id"])

    # Eligibility-first gate: ineligible pairs NEVER produce scorable verdicts
    if not elig["eligible"]:
        reasons: list[dict[str, Any]] = []
        _add_reason(
            reasons, "pair_not_eligible", "pair.eligibility", "comparison", cid
        )
        return _build_pair_verdict(
            elig=elig,
            eval_form=eval_form,
            scored=False,
            pairs=0,
            vote_count=0,
            has_valid_score=False,
            has_valid_verdict=False,
            score=None,
            left_score=None,
            right_score=None,
            delta=None,
            single_scores={},
            verdict=None,
            displayed_verdict=None,
            display_order=expected.get("display_order"),
            blinding_map_digest=None,
            needs_review=False,
            reordered=False,
            record_ids=(),
            previous_record_ids=expected.get("previous_judgment_ids", ()),
            reasons=reasons,
        )

    if expected.get("require_real_eligible") and not elig["real_eligible"]:
        reasons_real: list[dict[str, Any]] = []
        _add_reason(
            reasons_real,
            "pair_not_real_eligible",
            "pair.eligibility",
            "comparison",
            cid,
        )
        return _build_pair_verdict(
            elig=elig,
            eval_form=eval_form,
            scored=False,
            pairs=0,
            vote_count=0,
            has_valid_score=False,
            has_valid_verdict=False,
            score=None,
            left_score=None,
            right_score=None,
            delta=None,
            single_scores={},
            verdict=None,
            displayed_verdict=None,
            display_order=expected.get("display_order"),
            blinding_map_digest=None,
            needs_review=False,
            reordered=False,
            record_ids=(),
            previous_record_ids=expected.get("previous_judgment_ids", ()),
            reasons=reasons_real,
        )

    if eval_form == "single_answer":
        return _attach_single_answer(elig, expected, parsed)
    if eval_form == "joint_blind":
        return _attach_joint_blind(elig, expected, parsed)

    reasons_unk: list[dict[str, Any]] = []
    _add_reason(
        reasons_unk, "missing_judgment", "judgments", "comparison", cid
    )
    return _build_pair_verdict(
        elig=elig,
        eval_form="unknown",
        scored=False,
        pairs=0,
        vote_count=0,
        has_valid_score=False,
        has_valid_verdict=False,
        score=None,
        left_score=None,
        right_score=None,
        delta=None,
        single_scores={},
        verdict=None,
        displayed_verdict=None,
        display_order=None,
        blinding_map_digest=None,
        needs_review=False,
        reordered=False,
        record_ids=(),
        previous_record_ids=(),
        reasons=reasons_unk,
    )


# ---------------------------------------------------------------------------
# 3. Core Interface: judge_goal
# ---------------------------------------------------------------------------


def _parse_goal_cell(raw: Any, path: str = "cell") -> dict[str, Any]:
    _scan_safety(raw, path)
    cm = _req_closed(raw, _GOAL_CELL_REQ, path, optional=_GOAL_CELL_OPT)
    if (
        _req_int(cm["schema_version"], _join(path, "schema_version"))
        != SCHEMA_VERSION
    ):
        raise ScoringError(
            "invalid_format", _join(path, "schema_version")
        ) from None
    vm, vmd = _resolve_visible_materials(
        cm, path, expected_unit_kind="goal"
    )
    _opt_id(cm.get("batch_id"), _join(path, "batch_id"))
    _opt_int(
        cm.get("batch_revision"), _join(path, "batch_revision"), minimum=1
    )
    if (
        cm.get("non_visible_metadata") is not None
        and not isinstance(cm["non_visible_metadata"], Mapping)
    ):
        raise ScoringError(
            "invalid_format", _join(path, "non_visible_metadata")
        ) from None
    return {
        "experiment_id": _req_id(
            cm["experiment_id"], _join(path, "experiment_id")
        ),
        "cell_id": _req_id(cm["cell_id"], _join(path, "cell_id")),
        "arm_id": _req_id(cm["arm_id"], _join(path, "arm_id")),
        "scenario_id": _req_id(cm["scenario_id"], _join(path, "scenario_id")),
        "goal_id": _req_id(cm["goal_id"], _join(path, "goal_id")),
        "goal_digest": _req_sha256(
            cm["goal_digest"], _join(path, "goal_digest")
        ),
        "completion_rule_version": _req_id(
            cm["completion_rule_version"],
            _join(path, "completion_rule_version"),
        ),
        "completion_rule_digest": _req_sha256(
            cm["completion_rule_digest"],
            _join(path, "completion_rule_digest"),
        ),
        "progress_state": _req_enum(
            cm["progress_state"],
            ALLOWED_PROGRESS_STATES,
            _join(path, "progress_state"),
        ),
        "run_status": _req_enum(
            cm["run_status"], ALLOWED_RUN_STATUSES, _join(path, "run_status")
        ),
        "budget_status": _req_enum(
            cm["budget_status"],
            ALLOWED_BUDGET_STATUSES,
            _join(path, "budget_status"),
        ),
        "observation_mode": _req_enum(
            cm["observation_mode"],
            ALLOWED_OBS_MODES,
            _join(path, "observation_mode"),
        ),
        "run_id": _opt_id(cm.get("run_id"), _join(path, "run_id")),
        "output_version": _opt_id(
            cm.get("output_version"), _join(path, "output_version")
        ),
        "output_digest": _opt_sha256(
            cm.get("output_digest"), _join(path, "output_digest")
        ),
        "visible_materials": vm,
        "visible_materials_digest": vmd,
        "script_exited_cleanly": _opt_bool(
            cm.get("script_exited_cleanly"),
            _join(path, "script_exited_cleanly"),
        ),
        "budget_exhausted": _opt_bool(
            cm.get("budget_exhausted"), _join(path, "budget_exhausted")
        ),
        "budget_violation": bool(
            _opt_bool(
                cm.get("budget_violation"), _join(path, "budget_violation")
            )
            or False
        ),
        "isolated": bool(
            _opt_bool(cm.get("isolated"), _join(path, "isolated")) or False
        ),
        "observation_verified": bool(
            _opt_bool(
                cm.get("observation_verified"),
                _join(path, "observation_verified"),
            )
            or False
        ),
    }


def _parse_goal_record(raw: Any, path: str = "record") -> dict[str, Any]:
    _scan_safety(raw, path)
    if not isinstance(raw, Mapping):
        raise ScoringError("invalid_format", path) from None
    if raw.get("section") != "goal":
        raise ScoringError(
            "section_mismatch", _join(path, "section")
        ) from None
    rm = _req_closed(raw, _GOAL_RECORD_REQ, path, optional=_GOAL_RECORD_OPT)
    if (
        _req_int(rm["schema_version"], _join(path, "schema_version"))
        != SCHEMA_VERSION
    ):
        raise ScoringError(
            "invalid_format", _join(path, "schema_version")
        ) from None
    vm, vmd = _resolve_visible_materials(
        rm, path, expected_unit_kind="goal"
    )
    _opt_ts(rm.get("recorded_ts"), _join(path, "recorded_ts"))
    _opt_id(rm.get("object_id"), _join(path, "object_id"))
    _opt_id(
        rm.get("evaluation_protocol_version"),
        _join(path, "evaluation_protocol_version"),
    )
    _opt_id(rm.get("rubric_version"), _join(path, "rubric_version"))
    _opt_sha256(rm.get("rubric_digest"), _join(path, "rubric_digest"))
    _opt_sha256(rm.get("gold_digest"), _join(path, "gold_digest"))
    rev_id = _opt_sha256(
        rm.get("reviewer_identity_digest"),
        _join(path, "reviewer_identity_digest"),
    )
    _opt_id(rm.get("display_position"), _join(path, "display_position"))
    if (
        rm.get("non_visible_metadata") is not None
        and not isinstance(rm["non_visible_metadata"], Mapping)
    ):
        raise ScoringError(
            "invalid_format", _join(path, "non_visible_metadata")
        ) from None
    return {
        "schema_version": SCHEMA_VERSION,
        "section": "goal",
        "record_id": _req_id(rm["record_id"], _join(path, "record_id")),
        "experiment_id": _req_id(
            rm["experiment_id"], _join(path, "experiment_id")
        ),
        "cell_id": _req_id(rm["cell_id"], _join(path, "cell_id")),
        "goal_id": _req_id(rm["goal_id"], _join(path, "goal_id")),
        "goal_digest": _req_sha256(
            rm["goal_digest"], _join(path, "goal_digest")
        ),
        "completion_rule_version": _req_id(
            rm["completion_rule_version"],
            _join(path, "completion_rule_version"),
        ),
        "completion_rule_digest": _req_sha256(
            rm["completion_rule_digest"],
            _join(path, "completion_rule_digest"),
        ),
        "run_id": _opt_id(rm["run_id"], _join(path, "run_id")),
        "output_version": _opt_id(
            rm["output_version"], _join(path, "output_version")
        ),
        "output_digest": _opt_sha256(
            rm["output_digest"], _join(path, "output_digest")
        ),
        "status": _req_enum(
            rm["status"], ALLOWED_RECORD_STATUSES, _join(path, "status")
        ),
        "achieved": _opt_bool(rm["achieved"], _join(path, "achieved")),
        "revoked": _req_bool(rm["revoked"], _join(path, "revoked")),
        "disputed": _req_bool(rm["disputed"], _join(path, "disputed")),
        "scorer_kind": _req_enum(
            rm["scorer_kind"], ALLOWED_SCORER_KINDS, _join(path, "scorer_kind")
        ),
        "scorer_version": _req_id(
            rm["scorer_version"], _join(path, "scorer_version")
        ),
        "reviewer_identity_digest": rev_id,
        "provenance": _parse_provenance(
            rm["provenance"], _join(path, "provenance")
        ),
        "verification_evidence_digest": _opt_sha256(
            rm["verification_evidence_digest"],
            _join(path, "verification_evidence_digest"),
        ),
        "visible_materials": vm,
        "visible_materials_digest": vmd,
        "blinding": _parse_blinding(
            rm.get("blinding"), _join(path, "blinding")
        ),
        "prior_record_id": _opt_id(
            rm.get("prior_record_id"), _join(path, "prior_record_id")
        ),
    }


def _finalize_goal_verdict(
    *,
    cell: Mapping[str, Any],
    record_id: str | None,
    previous_record_id: str | None,
    outcome: str,
    goal_achieved: bool | None,
    completed: bool,
    within_budget_completed: bool,
    not_completed: bool,
    unknown: bool,
    budget_verified: bool,
    budget_violated: bool,
    needs_review: bool,
    has_valid_verdict: bool,
    verification_evidence_digest: str | None,
    visible_materials_digest_val: str | None,
    reasons: Sequence[dict[str, Any]],
) -> GoalVerdict:
    real_completed = bool(
        within_budget_completed
        and cell["observation_mode"] == "observed"
        and cell["observation_verified"] is True
        and not cell["isolated"]
    )
    reason_codes, frozen_reasons = _dedup_codes(reasons)
    body = {
        "schema_version": SCHEMA_VERSION,
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "experiment_id": cell["experiment_id"],
        "cell_id": cell["cell_id"],
        "arm_id": cell["arm_id"],
        "scenario_id": cell["scenario_id"],
        "goal_id": cell["goal_id"],
        "goal_digest": cell["goal_digest"],
        "completion_rule_version": cell["completion_rule_version"],
        "completion_rule_digest": cell["completion_rule_digest"],
        "run_id": cell["run_id"],
        "output_version": cell["output_version"],
        "output_digest": cell["output_digest"],
        "observation_mode": cell["observation_mode"],
        "record_id": record_id,
        "previous_record_id": previous_record_id,
        "outcome": outcome,
        "goal_achieved": goal_achieved,
        "completed": completed,
        "within_budget_completed": within_budget_completed,
        "not_completed": not_completed,
        "unknown": unknown,
        "budget_verified": budget_verified,
        "budget_violated": budget_violated,
        "real_completed": real_completed,
        "needs_review": needs_review,
        "has_valid_verdict": has_valid_verdict,
        "verification_evidence_digest": verification_evidence_digest,
        "visible_materials_digest": visible_materials_digest_val,
        "reason_codes": list(reason_codes),
        "reasons": _thaw_clean(frozen_reasons, "reasons"),
        "bot_exportable": False,
    }
    digest = audit_common.canonical_json_digest(body)
    return GoalVerdict(
        schema_version=SCHEMA_VERSION,
        scoring_protocol_version=SCORING_PROTOCOL_VERSION,
        experiment_id=cell["experiment_id"],
        cell_id=cell["cell_id"],
        arm_id=cell["arm_id"],
        scenario_id=cell["scenario_id"],
        goal_id=cell["goal_id"],
        goal_digest=cell["goal_digest"],
        completion_rule_version=cell["completion_rule_version"],
        completion_rule_digest=cell["completion_rule_digest"],
        run_id=cell["run_id"],
        output_version=cell["output_version"],
        output_digest=cell["output_digest"],
        observation_mode=cell["observation_mode"],
        record_id=record_id,
        previous_record_id=previous_record_id,
        outcome=outcome,
        goal_achieved=goal_achieved,
        completed=completed,
        within_budget_completed=within_budget_completed,
        not_completed=not_completed,
        unknown=unknown,
        budget_verified=budget_verified,
        budget_violated=budget_violated,
        real_completed=real_completed,
        needs_review=needs_review,
        has_valid_verdict=has_valid_verdict,
        verification_evidence_digest=verification_evidence_digest,
        visible_materials_digest=visible_materials_digest_val,
        reason_codes=reason_codes,
        reasons=frozen_reasons,
        bot_exportable=False,
        goal_verdict_digest=digest,
    )


def judge_goal(cell: Row, record: Row | None) -> GoalVerdict:
    """Independently adjudicate single-arm goal completion against frozen rule.

    Binds execution, frozen goal, completion rule, actual output version, and
    verification evidence. Script exit or ``run_status == 'succeeded'`` never
    implies goal completion.
    """
    c = _parse_goal_cell(cell, "cell")
    cid = c["cell_id"]
    budget_violated = bool(
        c["budget_status"] == "violated" or c["budget_violation"]
    )
    budget_verified = bool(
        c["budget_status"] == "verified" and not budget_violated
    )
    reasons: list[dict[str, Any]] = []

    if record is None:
        if c["isolated"]:
            _add_reason(reasons, "cell_isolated", "cell.isolated", "cell", cid)
        if c["progress_state"] == "not_run":
            _add_reason(
                reasons, "cell_not_run", "cell.progress_state", "cell", cid
            )
            return _finalize_goal_verdict(
                cell=c,
                record_id=None,
                previous_record_id=None,
                outcome="unknown",
                goal_achieved=None,
                completed=False,
                within_budget_completed=False,
                not_completed=False,
                unknown=True,
                budget_verified=budget_verified,
                budget_violated=budget_violated,
                needs_review=False,
                has_valid_verdict=False,
                verification_evidence_digest=None,
                visible_materials_digest_val=c["visible_materials_digest"],
                reasons=reasons,
            )
        _add_reason(reasons, "missing_goal_record", "record", "cell", cid)
        if (
            not c["isolated"]
            and c["progress_state"] == "terminal"
            and c["run_status"] in ("failed", "cancelled", "timed_out")
            and c["output_digest"] is None
        ):
            return _finalize_goal_verdict(
                cell=c,
                record_id=None,
                previous_record_id=None,
                outcome="not_completed",
                goal_achieved=False,
                completed=False,
                within_budget_completed=False,
                not_completed=True,
                unknown=False,
                budget_verified=budget_verified,
                budget_violated=budget_violated,
                needs_review=False,
                has_valid_verdict=False,
                verification_evidence_digest=None,
                visible_materials_digest_val=c["visible_materials_digest"],
                reasons=reasons,
            )
        return _finalize_goal_verdict(
            cell=c,
            record_id=None,
            previous_record_id=None,
            outcome="unknown",
            goal_achieved=None,
            completed=False,
            within_budget_completed=False,
            not_completed=False,
            unknown=True,
            budget_verified=budget_verified,
            budget_violated=budget_violated,
            needs_review=False,
            has_valid_verdict=False,
            verification_evidence_digest=None,
            visible_materials_digest_val=c["visible_materials_digest"],
            reasons=reasons,
        )

    rec = _parse_goal_record(record, "record")
    needs_rev = False

    if c["progress_state"] == "not_run":
        _add_reason(
            reasons,
            "goal_record_for_unrun_cell",
            "cell.progress_state",
            "cell",
            cid,
        )
        needs_rev = True
    elif c["progress_state"] != "terminal":
        _add_reason(
            reasons,
            "goal_record_for_non_terminal_cell",
            "cell.progress_state",
            "cell",
            cid,
        )
        needs_rev = True

    if rec["prior_record_id"] == rec["record_id"]:
        _add_reason(
            reasons,
            "cyclic_prior_record_chain",
            "record.prior_record_id",
            "cell",
            cid,
        )
        needs_rev = True

    if (
        rec["scorer_kind"] in ("human", "hybrid")
        and rec["reviewer_identity_digest"] is None
    ):
        _add_reason(
            reasons,
            "missing_reviewer_identity",
            "record.reviewer_identity_digest",
            "cell",
            cid,
        )
        needs_rev = True

    for field, code in (
        ("experiment_id", "experiment_id_mismatch"),
        ("cell_id", "cell_id_mismatch"),
        ("goal_id", "goal_id_mismatch"),
        ("goal_digest", "goal_digest_mismatch"),
        ("completion_rule_version", "completion_rule_changed"),
        ("completion_rule_digest", "completion_rule_changed"),
    ):
        if rec[field] != c[field]:
            _add_reason(reasons, code, f"record.{field}", "cell", cid)
            needs_rev = True

    for field, miss_code, diff_code in (
        ("run_id", "missing_run_identity", "run_id_mismatch"),
        (
            "output_version",
            "missing_output_version",
            "output_version_mismatch",
        ),
        ("output_digest", "missing_output_digest", "output_digest_mismatch"),
    ):
        if c[field] is None or rec[field] is None:
            _add_reason(reasons, miss_code, f"record.{field}", "cell", cid)
            needs_rev = True
        elif rec[field] != c[field]:
            _add_reason(reasons, diff_code, f"record.{field}", "cell", cid)
            needs_rev = True

    if c["visible_materials_digest"] is not None:
        if rec["visible_materials_digest"] is None:
            _add_reason(
                reasons,
                "missing_visible_materials",
                "record.visible_materials",
                "cell",
                cid,
            )
            needs_rev = True
        elif rec["visible_materials_digest"] != c["visible_materials_digest"]:
            _add_reason(
                reasons,
                "visible_materials_changed",
                "record.visible_materials",
                "cell",
                cid,
            )
            needs_rev = True

    if rec["revoked"] or rec["status"] == "revoked":
        _add_reason(reasons, "record_revoked", "record.revoked", "cell", cid)
        needs_rev = True
    if rec["disputed"] or rec["status"] == "disputed":
        _add_reason(reasons, "record_disputed", "record.disputed", "cell", cid)
        needs_rev = True
    if rec["verification_evidence_digest"] is None:
        _add_reason(
            reasons,
            "missing_verification_evidence",
            "record.verification_evidence_digest",
            "cell",
            cid,
        )
        needs_rev = True

    before_prov = len(reasons)
    _check_provenance(
        rec["provenance"], "record.provenance", "cell", cid, reasons
    )
    if len(reasons) > before_prov:
        needs_rev = True

    if rec["blinding"] is not None:
        before_bl = len(reasons)
        _check_blinding_single(
            rec["blinding"], "record.blinding", "cell", cid, reasons
        )
        if len(reasons) > before_bl:
            needs_rev = True

    if needs_rev:
        if c["isolated"]:
            _add_reason(reasons, "cell_isolated", "cell.isolated", "cell", cid)
        return _finalize_goal_verdict(
            cell=c,
            record_id=None,
            previous_record_id=rec["record_id"],
            outcome="unknown",
            goal_achieved=None,
            completed=False,
            within_budget_completed=False,
            not_completed=False,
            unknown=True,
            budget_verified=budget_verified,
            budget_violated=budget_violated,
            needs_review=True,
            has_valid_verdict=False,
            verification_evidence_digest=rec["verification_evidence_digest"],
            visible_materials_digest_val=c["visible_materials_digest"],
            reasons=reasons,
        )

    if rec["status"] not in FINAL_RECORD_STATUSES or rec["achieved"] is None:
        if c["isolated"]:
            _add_reason(reasons, "cell_isolated", "cell.isolated", "cell", cid)
        _add_reason(
            reasons, "goal_unadjudicated", "record.achieved", "cell", cid
        )
        return _finalize_goal_verdict(
            cell=c,
            record_id=rec["record_id"],
            previous_record_id=rec["prior_record_id"],
            outcome="unknown",
            goal_achieved=None,
            completed=False,
            within_budget_completed=False,
            not_completed=False,
            unknown=True,
            budget_verified=budget_verified,
            budget_violated=budget_violated,
            needs_review=False,
            has_valid_verdict=False,
            verification_evidence_digest=rec["verification_evidence_digest"],
            visible_materials_digest_val=rec["visible_materials_digest"],
            reasons=reasons,
        )

    if c["isolated"]:
        _add_reason(reasons, "cell_isolated", "cell.isolated", "cell", cid)
        return _finalize_goal_verdict(
            cell=c,
            record_id=rec["record_id"],
            previous_record_id=rec["prior_record_id"],
            outcome="unknown",
            goal_achieved=rec["achieved"],
            completed=False,
            within_budget_completed=False,
            not_completed=False,
            unknown=True,
            budget_verified=budget_verified,
            budget_violated=budget_violated,
            needs_review=False,
            has_valid_verdict=True,
            verification_evidence_digest=rec["verification_evidence_digest"],
            visible_materials_digest_val=rec["visible_materials_digest"],
            reasons=reasons,
        )

    if rec["achieved"] is False:
        return _finalize_goal_verdict(
            cell=c,
            record_id=rec["record_id"],
            previous_record_id=rec["prior_record_id"],
            outcome="not_completed",
            goal_achieved=False,
            completed=False,
            within_budget_completed=False,
            not_completed=True,
            unknown=False,
            budget_verified=budget_verified,
            budget_violated=budget_violated,
            needs_review=False,
            has_valid_verdict=True,
            verification_evidence_digest=rec["verification_evidence_digest"],
            visible_materials_digest_val=rec["visible_materials_digest"],
            reasons=reasons,
        )

    # rec["achieved"] is True: enforce Spec section 6.4 budget discipline
    if budget_violated:
        _add_reason(
            reasons, "completed_over_budget", "cell.budget_status", "cell", cid
        )
        return _finalize_goal_verdict(
            cell=c,
            record_id=rec["record_id"],
            previous_record_id=rec["prior_record_id"],
            outcome="not_completed",
            goal_achieved=True,
            completed=False,
            within_budget_completed=False,
            not_completed=True,
            unknown=False,
            budget_verified=False,
            budget_violated=True,
            needs_review=False,
            has_valid_verdict=True,
            verification_evidence_digest=rec["verification_evidence_digest"],
            visible_materials_digest_val=rec["visible_materials_digest"],
            reasons=reasons,
        )

    if not budget_verified:
        _add_reason(
            reasons, "budget_unverified", "cell.budget_status", "cell", cid
        )
        return _finalize_goal_verdict(
            cell=c,
            record_id=rec["record_id"],
            previous_record_id=rec["prior_record_id"],
            outcome="unknown",
            goal_achieved=True,
            completed=False,
            within_budget_completed=False,
            not_completed=False,
            unknown=True,
            budget_verified=False,
            budget_violated=False,
            needs_review=False,
            has_valid_verdict=True,
            verification_evidence_digest=rec["verification_evidence_digest"],
            visible_materials_digest_val=rec["visible_materials_digest"],
            reasons=reasons,
        )

    return _finalize_goal_verdict(
        cell=c,
        record_id=rec["record_id"],
        previous_record_id=rec["prior_record_id"],
        outcome="completed",
        goal_achieved=True,
        completed=True,
        within_budget_completed=True,
        not_completed=False,
        unknown=False,
        budget_verified=True,
        budget_violated=False,
        needs_review=False,
        has_valid_verdict=True,
        verification_evidence_digest=rec["verification_evidence_digest"],
        visible_materials_digest_val=rec["visible_materials_digest"],
        reasons=reasons,
    )


# ---------------------------------------------------------------------------
# 4. scores.json strict three-section partitioning & strict JSON loader
# ---------------------------------------------------------------------------


def validate_scores_document(doc: Row) -> ScoresDocument:
    """Validate strictly partitioned scores.json (goal / single / joint)."""
    _scan_safety(doc, "scores")
    mapping = _req_closed(
        doc, _SCORES_DOC_REQ, "scores", optional=_SCORES_DOC_OPT
    )
    if (
        _req_int(mapping["schema_version"], "scores.schema_version")
        != SCHEMA_VERSION
    ):
        raise ScoringError(
            "invalid_format", "scores.schema_version"
        ) from None
    if mapping["scoring_protocol_version"] != SCORING_PROTOCOL_VERSION:
        raise ScoringError(
            "invalid_format", "scores.scoring_protocol_version"
        ) from None
    if "bot_exportable" in mapping:
        if _req_bool(mapping["bot_exportable"], "scores.bot_exportable"):
            raise ScoringError(
                "forbidden_bot_export_field", "scores.bot_exportable"
            ) from None
    created_ts = _opt_ts(mapping.get("created_ts"), "scores.created_ts")
    exp_id = _req_id(mapping["experiment_id"], "scores.experiment_id")

    seen_ids: set[str] = set()
    goal_items: list[dict[str, Any]] = []
    single_items: list[dict[str, Any]] = []
    joint_items: list[dict[str, Any]] = []

    for idx, raw in enumerate(_req_seq(mapping["goal"], "scores.goal")):
        item = _parse_goal_record(raw, f"scores.goal[{idx}]")
        if item["experiment_id"] != exp_id:
            raise ScoringError(
                "experiment_id_mismatch", f"scores.goal[{idx}].experiment_id"
            ) from None
        if item["record_id"] in seen_ids:
            raise ScoringError(
                "duplicate_record_id", f"scores.goal[{idx}].record_id"
            ) from None
        seen_ids.add(item["record_id"])
        goal_items.append(_thaw_clean(raw, f"scores.goal[{idx}]"))

    for idx, raw in enumerate(
        _req_seq(mapping["single_answer"], "scores.single_answer")
    ):
        item = _parse_single_judgment(raw, f"scores.single_answer[{idx}]")
        if item["experiment_id"] != exp_id:
            raise ScoringError(
                "experiment_id_mismatch",
                f"scores.single_answer[{idx}].experiment_id",
            ) from None
        if item["record_id"] in seen_ids:
            raise ScoringError(
                "duplicate_record_id",
                f"scores.single_answer[{idx}].record_id",
            ) from None
        seen_ids.add(item["record_id"])
        single_items.append(_thaw_clean(raw, f"scores.single_answer[{idx}]"))

    for idx, raw in enumerate(
        _req_seq(mapping["joint_blind"], "scores.joint_blind")
    ):
        item = _parse_joint_judgment(raw, f"scores.joint_blind[{idx}]")
        if item["experiment_id"] != exp_id:
            raise ScoringError(
                "experiment_id_mismatch",
                f"scores.joint_blind[{idx}].experiment_id",
            ) from None
        if item["record_id"] in seen_ids:
            raise ScoringError(
                "duplicate_record_id",
                f"scores.joint_blind[{idx}].record_id",
            ) from None
        seen_ids.add(item["record_id"])
        joint_items.append(_thaw_clean(raw, f"scores.joint_blind[{idx}]"))

    body = {
        "schema_version": SCHEMA_VERSION,
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "experiment_id": exp_id,
        "created_ts": created_ts,
        "goal": goal_items,
        "single_answer": single_items,
        "joint_blind": joint_items,
        "bot_exportable": False,
    }
    computed = audit_common.canonical_json_digest(body)
    supplied = _opt_sha256(
        mapping.get("scores_digest"), "scores.scores_digest"
    )
    if supplied is not None and supplied != computed:
        raise ScoringError(
            "scores_digest_mismatch", "scores.scores_digest"
        ) from None

    return ScoresDocument(
        schema_version=SCHEMA_VERSION,
        scoring_protocol_version=SCORING_PROTOCOL_VERSION,
        experiment_id=exp_id,
        created_ts=created_ts,
        goal=tuple(_freeze_clean(x, "scores.goal") for x in goal_items),
        single_answer=tuple(
            _freeze_clean(x, "scores.single_answer") for x in single_items
        ),
        joint_blind=tuple(
            _freeze_clean(x, "scores.joint_blind") for x in joint_items
        ),
        bot_exportable=False,
        scores_digest=computed,
    )


def load_scores_document(data: bytes) -> ScoresDocument:
    """Strictly parse UTF-8 JSON bytes into a partitioned ScoresDocument."""
    if not isinstance(data, (bytes, bytearray)):
        raise ScoringError("invalid_format", "scores") from None
    try:
        parsed = audit_common.load_strict_json_bytes(bytes(data))
    except audit_common.StrictJsonError:
        raise ScoringError("invalid_format", "scores") from None
    if not isinstance(parsed, Mapping):
        raise ScoringError("invalid_format", "scores") from None
    return validate_scores_document(parsed)


# ---------------------------------------------------------------------------
# 5. Recomputing original statistics from raw verdicts (Plan L1036 & F5)
# ---------------------------------------------------------------------------


def recompute_statistics(
    pair_verdicts: Sequence[PairVerdict],
    goal_verdicts: Sequence[GoalVerdict] = (),
) -> ScoringStatistics:
    """Recompute all pair and goal statistics from verified verdict records."""
    pv_seq = _req_seq(pair_verdicts, "pair_verdicts")
    gv_seq = _req_seq(goal_verdicts, "goal_verdicts")

    by_cmp_acc: dict[str, dict[str, Any]] = {}
    seen_pair_keys: set[tuple[str, str, str]] = set()
    total_pairs = 0
    eligible_pairs = 0
    real_eligible_pairs = 0
    scored_pairs = 0
    real_scored_pairs = 0
    needs_review_pairs = 0

    for idx, pv in enumerate(pv_seq):
        if not isinstance(pv, PairVerdict):
            raise ScoringError(
                "invalid_format", f"pair_verdicts[{idx}]"
            ) from None
        verify_pair_verdict_integrity(pv, f"pair_verdicts[{idx}]")
        pair_key = (pv.comparison_id, pv.left_cell_id, pv.right_cell_id)
        if pair_key in seen_pair_keys:
            raise ScoringError(
                "duplicate_pair_verdict", f"pair_verdicts[{idx}]"
            ) from None
        seen_pair_keys.add(pair_key)
        total_pairs += 1
        if pv.eligible:
            eligible_pairs += 1
        if pv.real_eligible:
            real_eligible_pairs += 1
        scored_pairs += pv.pairs
        real_scored_pairs += pv.real_pairs
        if pv.needs_review:
            needs_review_pairs += 1

        bucket = by_cmp_acc.setdefault(
            pv.comparison_id,
            {
                "total_pairs": 0,
                "eligible_pairs": 0,
                "real_eligible_pairs": 0,
                "scored_pairs": 0,
                "real_scored_pairs": 0,
                "needs_review_pairs": 0,
                "missing_score_pairs": 0,
                "real_missing_score_pairs": 0,
                "valid_zero_pairs": 0,
                "real_valid_zero_pairs": 0,
                "left_scores": [],
                "right_scores": [],
                "deltas": [],
                "real_left_scores": [],
                "real_right_scores": [],
                "real_deltas": [],
                "left_wins": 0,
                "right_wins": 0,
                "ties": 0,
                "total_votes": 0,
                "real_left_wins": 0,
                "real_right_wins": 0,
                "real_ties": 0,
                "real_total_votes": 0,
            },
        )
        bucket["total_pairs"] += 1
        if pv.eligible:
            bucket["eligible_pairs"] += 1
        if pv.real_eligible:
            bucket["real_eligible_pairs"] += 1
        bucket["scored_pairs"] += pv.pairs
        bucket["real_scored_pairs"] += pv.real_pairs
        if pv.needs_review:
            bucket["needs_review_pairs"] += 1
        if pv.eligible and not pv.scored:
            bucket["missing_score_pairs"] += 1
        if pv.real_eligible and not pv.real_scored:
            bucket["real_missing_score_pairs"] += 1
        if (
            pv.has_valid_score
            and pv.left_score is not None
            and pv.right_score is not None
            and pv.delta is not None
        ):
            is_zero = pv.left_score == 0.0 or pv.right_score == 0.0
            bucket["left_scores"].append(pv.left_score)
            bucket["right_scores"].append(pv.right_score)
            bucket["deltas"].append(pv.delta)
            if is_zero:
                bucket["valid_zero_pairs"] += 1
            if pv.real_scored:
                bucket["real_left_scores"].append(pv.left_score)
                bucket["real_right_scores"].append(pv.right_score)
                bucket["real_deltas"].append(pv.delta)
                if is_zero:
                    bucket["real_valid_zero_pairs"] += 1
        if pv.evaluation_form == "joint_blind" and pv.scored:
            bucket["total_votes"] += pv.vote_count
            if pv.verdict == "left_win":
                bucket["left_wins"] += 1
            elif pv.verdict == "right_win":
                bucket["right_wins"] += 1
            elif pv.verdict == "tie":
                bucket["ties"] += 1
            if pv.real_scored:
                bucket["real_total_votes"] += pv.vote_count
                if pv.verdict == "left_win":
                    bucket["real_left_wins"] += 1
                elif pv.verdict == "right_win":
                    bucket["real_right_wins"] += 1
                elif pv.verdict == "tie":
                    bucket["real_ties"] += 1

    by_comparison: dict[str, dict[str, Any]] = {}
    for cid in sorted(by_cmp_acc):
        b = by_cmp_acc[cid]
        n_s = len(b["deltas"])
        n_r = len(b["real_deltas"])
        by_comparison[cid] = {
            "total_pairs": b["total_pairs"],
            "eligible_pairs": b["eligible_pairs"],
            "real_eligible_pairs": b["real_eligible_pairs"],
            "scored_pairs": b["scored_pairs"],
            "real_scored_pairs": b["real_scored_pairs"],
            "needs_review_pairs": b["needs_review_pairs"],
            "missing_score_pairs": b["missing_score_pairs"],
            "real_missing_score_pairs": b["real_missing_score_pairs"],
            "valid_zero_pairs": b["valid_zero_pairs"],
            "real_valid_zero_pairs": b["real_valid_zero_pairs"],
            "mean_left_score": (
                None if n_s == 0 else sum(b["left_scores"]) / n_s
            ),
            "mean_right_score": (
                None if n_s == 0 else sum(b["right_scores"]) / n_s
            ),
            "mean_delta": None if n_s == 0 else sum(b["deltas"]) / n_s,
            "real_mean_left_score": (
                None if n_r == 0 else sum(b["real_left_scores"]) / n_r
            ),
            "real_mean_right_score": (
                None if n_r == 0 else sum(b["real_right_scores"]) / n_r
            ),
            "real_mean_delta": (
                None if n_r == 0 else sum(b["real_deltas"]) / n_r
            ),
            "left_wins": b["left_wins"],
            "right_wins": b["right_wins"],
            "ties": b["ties"],
            "total_votes": b["total_votes"],
            "real_left_wins": b["real_left_wins"],
            "real_right_wins": b["real_right_wins"],
            "real_ties": b["real_ties"],
            "real_total_votes": b["real_total_votes"],
        }

    by_arm_acc: dict[str, dict[str, int]] = {}
    seen_goal_keys: set[tuple[str, str, str]] = set()
    total_goals = 0
    goal_completed = 0
    goal_not_completed = 0
    goal_unknown = 0
    for idx, gv in enumerate(gv_seq):
        if not isinstance(gv, GoalVerdict):
            raise ScoringError(
                "invalid_format", f"goal_verdicts[{idx}]"
            ) from None
        verify_goal_verdict_integrity(gv, f"goal_verdicts[{idx}]")
        goal_key = (gv.experiment_id, gv.cell_id, gv.goal_id)
        if goal_key in seen_goal_keys:
            raise ScoringError(
                "duplicate_goal_verdict", f"goal_verdicts[{idx}]"
            ) from None
        seen_goal_keys.add(goal_key)
        total_goals += 1
        arm_b = by_arm_acc.setdefault(
            gv.arm_id,
            {
                "total_cells": 0,
                "completed": 0,
                "not_completed": 0,
                "unknown": 0,
                "budget_violated": 0,
                "real_total_cells": 0,
                "real_completed": 0,
                "real_not_completed": 0,
                "real_unknown": 0,
            },
        )
        arm_b["total_cells"] += 1
        if gv.outcome == "completed":
            goal_completed += 1
            arm_b["completed"] += 1
        elif gv.outcome == "not_completed":
            goal_not_completed += 1
            arm_b["not_completed"] += 1
        else:
            goal_unknown += 1
            arm_b["unknown"] += 1
        if gv.budget_violated:
            arm_b["budget_violated"] += 1
        if gv.observation_mode != "synthetic":
            arm_b["real_total_cells"] += 1
            if gv.real_completed:
                arm_b["real_completed"] += 1
            elif gv.outcome == "not_completed":
                arm_b["real_not_completed"] += 1
            else:
                arm_b["real_unknown"] += 1

    by_arm: dict[str, dict[str, Any]] = {}
    for arm_id in sorted(by_arm_acc):
        ab = by_arm_acc[arm_id]
        n = ab["total_cells"]
        comp = ab["completed"]
        unk = ab["unknown"]
        rn = ab["real_total_cells"]
        rcomp = ab["real_completed"]
        runk = ab["real_unknown"]
        by_arm[arm_id] = {
            "total_cells": n,
            "completed": comp,
            "not_completed": ab["not_completed"],
            "unknown": unk,
            "budget_violated": ab["budget_violated"],
            "rate": (comp / n) if (n > 0 and unk == 0) else None,
            "bounds": None if n == 0 else [comp / n, (comp + unk) / n],
            "real_total_cells": rn,
            "real_completed": rcomp,
            "real_not_completed": ab["real_not_completed"],
            "real_unknown": runk,
            "real_rate": (rcomp / rn) if (rn > 0 and runk == 0) else None,
            "real_bounds": (
                None if rn == 0 else [rcomp / rn, (rcomp + runk) / rn]
            ),
        }

    body = {
        "schema_version": SCHEMA_VERSION,
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "total_pairs": total_pairs,
        "eligible_pairs": eligible_pairs,
        "real_eligible_pairs": real_eligible_pairs,
        "scored_pairs": scored_pairs,
        "real_scored_pairs": real_scored_pairs,
        "needs_review_pairs": needs_review_pairs,
        "total_goal_cells": total_goals,
        "goal_completed": goal_completed,
        "goal_not_completed": goal_not_completed,
        "goal_unknown": goal_unknown,
        "by_comparison": by_comparison,
        "by_arm": by_arm,
        "bot_exportable": False,
    }
    digest = audit_common.canonical_json_digest(body)
    return ScoringStatistics(
        schema_version=SCHEMA_VERSION,
        scoring_protocol_version=SCORING_PROTOCOL_VERSION,
        total_pairs=total_pairs,
        eligible_pairs=eligible_pairs,
        real_eligible_pairs=real_eligible_pairs,
        scored_pairs=scored_pairs,
        real_scored_pairs=real_scored_pairs,
        needs_review_pairs=needs_review_pairs,
        total_goal_cells=total_goals,
        goal_completed=goal_completed,
        goal_not_completed=goal_not_completed,
        goal_unknown=goal_unknown,
        by_comparison=_freeze_clean(by_comparison, "by_comparison"),
        by_arm=_freeze_clean(by_arm, "by_arm"),
        bot_exportable=False,
        statistics_digest=digest,
    )


# ---------------------------------------------------------------------------
# 6. Integrity verifiers & Bot blind export boundary guard
# ---------------------------------------------------------------------------


def _verify_snapshot_invariants(
    plain: Mapping[str, Any], cls: type[Any], path: str
) -> None:
    if cls is ReuseDecision:
        if not _req_bool(
            plain["preserves_previous_record"],
            _join(path, "preserves_previous_record"),
        ):
            raise ScoringError("invalid_snapshot_invariant", path) from None
        if _req_bool(
            plain["overwrites_previous_record"],
            _join(path, "overwrites_previous_record"),
        ):
            raise ScoringError("invalid_snapshot_invariant", path) from None
        reused = _req_bool(plain["reused"], _join(path, "reused"))
        nr = _req_bool(plain["needs_review"], _join(path, "needs_review"))
        if reused == nr or plain["decision"] != (
            "reuse" if reused else "needs_review"
        ):
            raise ScoringError("invalid_snapshot_invariant", path) from None
    elif cls is PairVerdict:
        el = _req_bool(plain["eligible"], _join(path, "eligible"))
        rel = _req_bool(plain["real_eligible"], _join(path, "real_eligible"))
        sc = _req_bool(plain["scored"], _join(path, "scored"))
        rsc = _req_bool(plain["real_scored"], _join(path, "real_scored"))
        pairs = _req_int(plain["pairs"], _join(path, "pairs"), minimum=0)
        rpairs = _req_int(
            plain["real_pairs"], _join(path, "real_pairs"), minimum=0
        )
        if (
            (rel and not el)
            or (sc and not el)
            or (rsc and not (rel and sc))
            or pairs != (1 if sc else 0)
            or rpairs != (1 if rsc else 0)
        ):
            raise ScoringError("invalid_snapshot_invariant", path) from None
        if plain["evaluation_form"] == "joint_blind" and (
            plain["single_scores"]
            or plain["left_score"] is not None
            or plain["right_score"] is not None
        ):
            raise ScoringError("invalid_snapshot_invariant", path) from None
    elif cls is GoalVerdict:
        _req_enum(
            plain["outcome"], ALLOWED_GOAL_OUTCOMES, _join(path, "outcome")
        )
        _req_enum(
            plain["observation_mode"],
            ALLOWED_OBS_MODES,
            _join(path, "observation_mode"),
        )
        comp = _req_bool(plain["completed"], _join(path, "completed"))
        wbc = _req_bool(
            plain["within_budget_completed"],
            _join(path, "within_budget_completed"),
        )
        ncomp = _req_bool(plain["not_completed"], _join(path, "not_completed"))
        unk = _req_bool(plain["unknown"], _join(path, "unknown"))
        rcomp = _req_bool(
            plain["real_completed"], _join(path, "real_completed")
        )
        if (
            (rcomp and not wbc)
            or (wbc and not comp)
            or (int(comp) + int(ncomp) + int(unk) != 1)
            or (rcomp and plain["observation_mode"] != "observed")
        ):
            raise ScoringError("invalid_snapshot_invariant", path) from None
    elif cls is ReuseBatchSummary:
        tot = _req_int(plain["total"], _join(path, "total"), minimum=0)
        reu = _req_int(plain["reused"], _join(path, "reused"), minimum=0)
        nr = _req_int(
            plain["needs_review"], _join(path, "needs_review"), minimum=0
        )
        if reu + nr != tot:
            raise ScoringError("invalid_snapshot_invariant", path) from None
    elif cls is ScoresDocument:
        _opt_ts(plain["created_ts"], _join(path, "created_ts"))
    elif cls is ScoringStatistics:
        tp = _req_int(
            plain["total_pairs"], _join(path, "total_pairs"), minimum=0
        )
        ep = _req_int(
            plain["eligible_pairs"], _join(path, "eligible_pairs"), minimum=0
        )
        rep = _req_int(
            plain["real_eligible_pairs"],
            _join(path, "real_eligible_pairs"),
            minimum=0,
        )
        sp = _req_int(
            plain["scored_pairs"], _join(path, "scored_pairs"), minimum=0
        )
        rsp = _req_int(
            plain["real_scored_pairs"],
            _join(path, "real_scored_pairs"),
            minimum=0,
        )
        if rep > ep or ep > tp or rsp > sp or sp > ep:
            raise ScoringError("invalid_snapshot_invariant", path) from None


def _verify_snapshot_digest(
    obj: Any,
    *,
    cls: type[Any],
    key_set: frozenset[str],
    digest_field: str,
    mismatch_code: str,
    path: str,
) -> str:
    if isinstance(obj, cls):
        plain = obj.to_dict()
    elif isinstance(obj, Mapping):
        _scan_safety(obj, path)
        plain = _thaw_clean(obj, path)
        _req_closed(plain, key_set, path)
    else:
        raise ScoringError("invalid_format", path) from None
    if (
        _req_int(plain["schema_version"], _join(path, "schema_version"))
        != SCHEMA_VERSION
    ):
        raise ScoringError(
            "invalid_format", _join(path, "schema_version")
        ) from None
    if plain["scoring_protocol_version"] != SCORING_PROTOCOL_VERSION:
        raise ScoringError(
            "invalid_format", _join(path, "scoring_protocol_version")
        ) from None
    if _req_bool(plain["bot_exportable"], _join(path, "bot_exportable")):
        raise ScoringError(
            "forbidden_bot_export_field", _join(path, "bot_exportable")
        ) from None
    supplied = _req_sha256(plain[digest_field], _join(path, digest_field))
    body = {k: v for k, v in plain.items() if k != digest_field}
    computed = audit_common.canonical_json_digest(body)
    if computed != supplied:
        raise ScoringError(
            mismatch_code, _join(path, digest_field)
        ) from None
    _verify_snapshot_invariants(plain, cls, path)
    return supplied


def verify_reuse_decision_integrity(
    decision: ReuseDecision | Mapping[str, Any], path: str = "$"
) -> str:
    """Recompute and verify ``decision_digest`` on a ReuseDecision."""
    return _verify_snapshot_digest(
        decision,
        cls=ReuseDecision,
        key_set=_REUSE_KEY_SET,
        digest_field="decision_digest",
        mismatch_code="decision_digest_mismatch",
        path=path,
    )


def verify_pair_verdict_integrity(
    verdict: PairVerdict | Mapping[str, Any], path: str = "$"
) -> str:
    """Recompute and verify ``verdict_digest`` on a PairVerdict."""
    return _verify_snapshot_digest(
        verdict,
        cls=PairVerdict,
        key_set=_PAIR_VERDICT_KEY_SET,
        digest_field="verdict_digest",
        mismatch_code="verdict_digest_mismatch",
        path=path,
    )


def verify_goal_verdict_integrity(
    verdict: GoalVerdict | Mapping[str, Any], path: str = "$"
) -> str:
    """Recompute and verify ``goal_verdict_digest`` on a GoalVerdict."""
    return _verify_snapshot_digest(
        verdict,
        cls=GoalVerdict,
        key_set=_GOAL_VERDICT_KEY_SET,
        digest_field="goal_verdict_digest",
        mismatch_code="goal_verdict_digest_mismatch",
        path=path,
    )


def verify_scores_document_integrity(
    doc: ScoresDocument | Mapping[str, Any], path: str = "$"
) -> str:
    """Recompute and verify ``scores_digest`` on a ScoresDocument."""
    return _verify_snapshot_digest(
        doc,
        cls=ScoresDocument,
        key_set=_SCORES_DOC_KEY_SET,
        digest_field="scores_digest",
        mismatch_code="scores_digest_mismatch",
        path=path,
    )


def verify_reuse_batch_integrity(
    summary: ReuseBatchSummary | Mapping[str, Any], path: str = "$"
) -> str:
    """Recompute and verify ``summary_digest`` on a ReuseBatchSummary."""
    return _verify_snapshot_digest(
        summary,
        cls=ReuseBatchSummary,
        key_set=_BATCH_KEY_SET,
        digest_field="summary_digest",
        mismatch_code="summary_digest_mismatch",
        path=path,
    )


def verify_statistics_integrity(
    stats: ScoringStatistics | Mapping[str, Any], path: str = "$"
) -> str:
    """Recompute and verify ``statistics_digest`` on a ScoringStatistics."""
    return _verify_snapshot_digest(
        stats,
        cls=ScoringStatistics,
        key_set=_STATS_KEY_SET,
        digest_field="statistics_digest",
        mismatch_code="statistics_digest_mismatch",
        path=path,
    )


def assert_bot_blind_boundary(payload: Any, path: str = "$") -> None:
    """Fail closed if any scoring, gold, or blinding data leaks to Bot."""
    active: set[int] = set()
    stack: list[tuple[bool, Any, str]] = [(False, payload, path)]
    while stack:
        is_exit, cur, cpath = stack.pop()
        if is_exit:
            active.discard(cur)
            continue
        if isinstance(cur, _PRIVATE_SCORING_TYPES):
            raise ScoringError("forbidden_bot_export_field", cpath) from None
        if cur is None or isinstance(cur, (bool, int)):
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise ScoringError("invalid_format", cpath) from None
            continue
        if isinstance(cur, str):
            try:
                cur.encode("utf-8", "strict")
            except UnicodeEncodeError:
                raise ScoringError("invalid_format", cpath) from None
            if _LOCAL_PATH_RE.search(cur):
                raise ScoringError("invalid_format", cpath) from None
            continue
        if isinstance(cur, Mapping):
            cid = id(cur)
            if cid in active:
                raise ScoringError("invalid_format", cpath) from None
            active.add(cid)
            stack.append((True, cid, cpath))
            for key, val in cur.items():
                if not isinstance(key, str):
                    raise ScoringError("invalid_format", cpath) from None
                try:
                    key.encode("utf-8", "strict")
                except UnicodeEncodeError:
                    raise ScoringError("invalid_format", cpath) from None
                if _LOCAL_PATH_RE.search(key):
                    raise ScoringError("invalid_format", cpath) from None
                low = key.lower()
                if low in FORBIDDEN_BOT_EXPORT_KEYS:
                    raise ScoringError(
                        "forbidden_bot_export_field",
                        _join(cpath, _safe_key(low)),
                    ) from None
                stack.append((False, val, _join(cpath, _safe_key(key))))
            continue
        if isinstance(cur, (list, tuple)):
            cid = id(cur)
            if cid in active:
                raise ScoringError("invalid_format", cpath) from None
            active.add(cid)
            stack.append((True, cid, cpath))
            for idx, item in enumerate(cur):
                stack.append((False, item, f"{cpath}[{idx}]"))
            continue
        raise ScoringError("invalid_format", cpath) from None
