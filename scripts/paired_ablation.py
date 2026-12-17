#!/usr/bin/env python3
"""Same-item paired ablation verification and reporting.

Implements the stdlib-only `ablation_manifest` schema and validators alongside
single-factor same-item pairing across fixed-evidence and matched-retrieval
autonomous comparison modes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import audit_common

SCHEMA_VERSION = 1
RULE_VERSION = "paired-ablation-v1"
OUTPUT_TOPIC = "paired-ablation"

COMPARISON_MODES: tuple[str, ...] = ("fixed_evidence", "matched_retrieval_autonomous")
MAIN_SPECIES: tuple[str, ...] = (
    "Oryza sativa",
    "Arabidopsis thaliana",
    "Zea mays",
    "Glycine max",
    "Triticum Aestivum",
)
SPECIES_GROUPS: tuple[str, ...] = (*MAIN_SPECIES, "Mix")

TARGET_FACTORS: tuple[str, ...] = (
    "retrieval_mode",
    "internal_rerank_effective",
    "external_rerank_effective",
    "model_version",
)
RETRIEVAL_FACTORS: frozenset[str] = frozenset(
    {"retrieval_mode", "internal_rerank_effective", "external_rerank_effective"}
)
MODEL_FACTORS: frozenset[str] = frozenset({"model_version"})
CONTROLLED_INVARIANT_FIELDS: tuple[str, ...] = (
    "base_model_version",
    "workflow_version",
    "prompt_digest",
    "tool_permissions",
    "budget_cap",
    "network_access",
    "retry_policy",
    "cache_identity",
    "dedup_identity",
)
_MIRRORED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        *TARGET_FACTORS,
        *CONTROLLED_INVARIANT_FIELDS,
        "comparison_mode",
        "evidence_snapshot",
        "cohort_digest",
        "scorer_version",
    }
)

DEFAULT_BOOTSTRAP_SEED = 20260714
DEFAULT_BOOTSTRAP_REPS = 2000

_ELIGIBLE_RUN_STATUSES: frozenset[str] = frozenset(
    {"ok", "completed", "success", "measured", "verified", "measured_zero"}
)
_SCORABLE_ITEM_STATUSES: frozenset[str] = frozenset(
    {
        audit_common.STATUS_MEASURED,
        audit_common.STATUS_VERIFIED,
        audit_common.STATUS_MEASURED_ZERO,
    }
)
_HOME_PREFIX = "/" + "home/"
_USERS_PREFIX = "/" + "users/"
_WIN_USERS_PREFIX = "users\\"
_LOCAL_PATH_RE = re.compile(
    rf"(?i)(?:^|[\s'\"(=])(?:{re.escape(_HOME_PREFIX)}|{re.escape(_USERS_PREFIX)}|[a-z]:\\{re.escape(_WIN_USERS_PREFIX)})"
)

_RETRIEVAL_ORDER: dict[str, int] = {
    "none": 0,
    "fixed": 1,
    "keyword": 2,
    "bm25": 2,
    "lexical": 2,
    "semantic": 3,
    "dense": 3,
    "vector": 3,
    "hybrid": 4,
}
_RERANK_ORDER: dict[str, int] = {"disabled": 0, "enabled": 1}
_MODEL_STAGE_ORDER: dict[str, int] = {
    "base": 0,
    "pretrain": 0,
    "pretrained": 0,
    "sft": 1,
    "rl": 2,
    "post_trained": 3,
    "post-trained": 3,
    "posttrained": 3,
}

SUMMARY_COLUMNS: tuple[str, ...] = (
    "comparison_id",
    "comparison_mode",
    "factor_category",
    "target_factor",
    "arm_a_run_id",
    "arm_b_run_id",
    "arm_a_requested_config",
    "arm_b_requested_config",
    "arm_a_value",
    "arm_b_value",
    "species_group",
    "numerator_a",
    "numerator_b",
    "denominator",
    "ties",
    "a_wins",
    "b_wins",
    "rate_a",
    "rate_b",
    "delta",
    "ci_low",
    "ci_high",
    "bootstrap_reps",
    "bootstrap_seed",
    "best_baseline",
    "best_baseline_score",
    "delta_vs_best_baseline",
    "evidence_snapshot",
    "cohort_digest",
    "scorer_versions",
    "source_record_locators",
)
PAIRED_ITEMS_COLUMNS: tuple[str, ...] = (
    "comparison_id",
    "comparison_mode",
    "factor_category",
    "target_factor",
    "question_id",
    "species",
    "species_group",
    "arm_a_run_id",
    "arm_b_run_id",
    "arm_a_requested_config",
    "arm_b_requested_config",
    "score_a",
    "score_b",
    "item_delta",
    "outcome_relation",
    "source_locator_a",
    "source_locator_b",
    "scorer_version_a",
    "scorer_version_b",
    "evidence_snapshot",
    "cohort_digest",
)
RUN_REGISTRY_COLUMNS: tuple[str, ...] = (
    "run_id",
    "requested_config",
    "comparison_mode",
    "model_family",
    "model_version",
    "base_model_version",
    "workflow_version",
    "retrieval_mode",
    "internal_rerank_effective",
    "external_rerank_effective",
    "evidence_snapshot",
    "cohort_digest",
    "cache_identity",
    "dedup_identity",
    "effective_config_digest",
    "effective_identity_digest",
    "scorer_version",
    "run_status",
    "over_budget",
    "eligible",
    "exclusion_reason",
    "source_record_locator",
)
EXCLUSION_COLUMNS: tuple[str, ...] = (
    "exclusion_level",
    "exclusion_reason",
    "comparison_mode",
    "run_id",
    "partner_run_id",
    "question_id",
    "changed_factors",
    "details",
    "source_record_locator",
)


def _clean_text(value: Any, *, field_name: str = "value", allow_empty: bool = True) -> str:
    if value is None:
        text = ""
    else:
        text = str(value).strip()
    if not allow_empty and not text:
        raise ValueError(f"{field_name} must be a non-empty string.")
    if _LOCAL_PATH_RE.search(text):
        raise ValueError(f"{field_name} cannot contain local filesystem home paths.")
    return text


def _optional_finite_float(value: Any, *, field_name: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a boolean.")
    if isinstance(value, str) and value.strip().lower() in {"na", "n/a", "nan", "none", "null"}:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number.") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be finite (no NaN or Infinity).")
    return parsed


def _parse_bool(value: Any, *, default: bool = False, field_name: str = "flag") -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in (0, 1):
            return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "1", "yes", "y"}:
            return True
        if low in {"false", "0", "no", "n"}:
            return False
    raise ValueError(f"{field_name} must be a boolean value, got {value!r}.")


def normalize_species_group(species: Any) -> str:
    """Normalize a species label into one of the six canonical manuscript groups."""
    text = re.sub(r"[_-]+", " ", "" if species is None else str(species)).strip()
    text = re.sub(r"\s+", " ", text)
    lookup = {item.lower(): item for item in MAIN_SPECIES}
    return lookup.get(text.lower(), "Mix")


def normalize_rerank_effective(value: Any) -> str:
    """Normalize effective rerank flags to 'enabled', 'disabled', or 'unknown'."""
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return "enabled" if value else "disabled"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return "enabled"
        if value == 0:
            return "disabled"
        return "unknown"
    low = str(value).strip().lower()
    if low in {"enabled", "enable", "true", "on", "yes", "1"}:
        return "enabled"
    if low in {"disabled", "disable", "false", "off", "no", "0", "none"}:
        return "disabled"
    return "unknown"


def normalize_network_access(value: Any) -> str:
    if value is None or value == "":
        return "unknown"
    if isinstance(value, bool):
        return "enabled" if value else "disabled"
    low = str(value).strip().lower()
    if low in {"enabled", "true", "on", "yes", "1", "online", "allowed"}:
        return "enabled"
    if low in {"disabled", "false", "off", "no", "0", "offline", "blocked", "none"}:
        return "disabled"
    return low


def normalize_run_status(value: Any) -> str:
    if value is None or value == "":
        return "completed"
    return str(value).strip().lower()


def normalize_item_status(value: Any, *, score: float | None = None) -> str:
    if value is None or value == "":
        if score is None:
            return audit_common.STATUS_NOT_MEASURED
        return audit_common.STATUS_MEASURED_ZERO if score == 0.0 else audit_common.STATUS_MEASURED
    low = str(value).strip().lower()
    if low in audit_common.CANONICAL_STATUSES:
        return low
    if low in {"ok", "completed", "success", "scored"}:
        if score is None:
            return audit_common.STATUS_NOT_MEASURED
        return audit_common.STATUS_MEASURED_ZERO if score == 0.0 else audit_common.STATUS_MEASURED
    if low in {"failed", "error", "timeout", "refused", "unexecuted"}:
        return audit_common.STATUS_NOT_MEASURED
    raise ValueError(f"Unsupported item status: {value!r}")


def _canonical_tool_permissions(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return ""
        if stripped.startswith(("[", "{")):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return stripped
            return audit_common.canonical_json_bytes(parsed).decode("utf-8")
        return stripped
    return audit_common.canonical_json_bytes(value).decode("utf-8")


def _parse_effective_config(value: Any) -> dict[str, Any]:
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError("effective_config JSON string must decode to a mapping.")
        value = parsed
    if not isinstance(value, Mapping):
        raise ValueError("effective_config must be a mapping or JSON object string.")
    cleaned: dict[str, Any] = {}
    for key, item in value.items():
        clean_key = _clean_text(key, field_name="effective_config key", allow_empty=False)
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f"effective_config[{clean_key!r}] cannot be NaN or Infinity.")
        if isinstance(item, str) and _LOCAL_PATH_RE.search(item):
            raise ValueError(f"effective_config[{clean_key!r}] cannot contain local home paths.")
        cleaned[clean_key] = item
    return cleaned


def _resolve_mirrored_field(
    raw: Mapping[str, Any],
    effective_config: Mapping[str, Any],
    field_name: str,
    *,
    default: Any = "",
) -> Any:
    has_top = field_name in raw and raw[field_name] not in (None, "")
    has_cfg = field_name in effective_config and effective_config[field_name] not in (None, "")
    if has_top and has_cfg and raw[field_name] != effective_config[field_name]:
        raise ValueError(
            f"Conflicting values for {field_name!r} between top-level field and effective_config."
        )
    if has_top:
        return raw[field_name]
    if has_cfg:
        return effective_config[field_name]
    return default


@dataclass(frozen=True)
class AblationRunConfig:
    run_id: str
    requested_config: str
    comparison_mode: str
    model_family: str
    model_version: str
    base_model_version: str
    workflow_version: str
    retrieval_mode: str
    internal_rerank_effective: str
    external_rerank_effective: str
    evidence_snapshot: str
    cohort_digest: str
    cache_identity: str
    dedup_identity: str
    prompt_digest: str
    tool_permissions: str
    budget_cap: float | None
    actual_cost: float | None
    over_budget: bool
    network_access: str
    retry_policy: str
    effective_config: dict[str, Any]
    effective_config_digest: str
    effective_identity_digest: str
    scorer_version: str
    run_status: str
    source_record_locator: str
    model_stage: str = ""


@dataclass(frozen=True)
class AblationItemRecord:
    run_id: str
    question_id: str
    species: str
    species_group: str
    score: float | None
    status: str
    over_budget: bool
    actual_cost: float | None
    budget_cap: float | None
    scorer_version: str
    source_record_locator: str


@dataclass(frozen=True)
class AblationComparisonSpec:
    comparison_id: str
    arm_a_run_id: str
    arm_b_run_id: str


@dataclass(frozen=True)
class AblationManifest:
    runs: tuple[AblationRunConfig, ...]
    items: tuple[AblationItemRecord, ...]
    comparisons: tuple[AblationComparisonSpec, ...] = ()
    schema_version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class PairedAblationResult:
    fixed_evidence_summary: Any
    matched_retrieval_autonomous_summary: Any
    paired_items: Any
    run_registry: Any
    exclusions: Any
    denominators: dict[str, int]
    exclusion_counts: dict[str, int] = field(default_factory=dict)


def validate_run_config(raw: Mapping[str, Any] | AblationRunConfig) -> AblationRunConfig:
    """Validate and normalize a single run entry of `ablation_manifest`."""
    if isinstance(raw, AblationRunConfig):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError("Run record must be a mapping.")

    run_id = _clean_text(raw.get("run_id"), field_name="run_id", allow_empty=False)
    requested_raw = raw.get("requested_config")
    if requested_raw in (None, ""):
        requested_raw = raw.get("display_name")
    requested_config = _clean_text(
        requested_raw if requested_raw not in (None, "") else run_id,
        field_name="requested_config",
        allow_empty=False,
    )
    effective_config = _parse_effective_config(raw.get("effective_config"))
    comparison_mode = _clean_text(
        _resolve_mirrored_field(raw, effective_config, "comparison_mode", default=""),
        field_name="comparison_mode",
        allow_empty=False,
    )
    model_family = _clean_text(raw.get("model_family", ""), field_name="model_family")
    model_version = _clean_text(
        _resolve_mirrored_field(raw, effective_config, "model_version", default=""),
        field_name="model_version",
    )
    base_model_version = _clean_text(
        _resolve_mirrored_field(raw, effective_config, "base_model_version", default=""),
        field_name="base_model_version",
    )
    workflow_version = _clean_text(
        _resolve_mirrored_field(raw, effective_config, "workflow_version", default=""),
        field_name="workflow_version",
    )
    retrieval_mode = _clean_text(
        _resolve_mirrored_field(raw, effective_config, "retrieval_mode", default=""),
        field_name="retrieval_mode",
    ).lower()

    internal_raw = raw.get("internal_rerank_effective")
    if internal_raw is None and "internal_rerank_effective" in effective_config:
        internal_raw = effective_config["internal_rerank_effective"]
    internal_rerank_effective = normalize_rerank_effective(internal_raw)

    external_raw = raw.get("external_rerank_effective")
    if external_raw is None and "external_rerank_effective" in effective_config:
        external_raw = effective_config["external_rerank_effective"]
    external_rerank_effective = normalize_rerank_effective(external_raw)

    evidence_snapshot = _clean_text(
        _resolve_mirrored_field(raw, effective_config, "evidence_snapshot", default=""),
        field_name="evidence_snapshot",
    )
    cohort_digest = _clean_text(
        _resolve_mirrored_field(raw, effective_config, "cohort_digest", default=""),
        field_name="cohort_digest",
    )
    cache_identity = _clean_text(
        _resolve_mirrored_field(raw, effective_config, "cache_identity", default=""),
        field_name="cache_identity",
    )
    dedup_identity = _clean_text(
        _resolve_mirrored_field(raw, effective_config, "dedup_identity", default=""),
        field_name="dedup_identity",
    )
    prompt_digest = _clean_text(
        _resolve_mirrored_field(raw, effective_config, "prompt_digest", default=""),
        field_name="prompt_digest",
    )
    tool_permissions = _clean_text(
        _canonical_tool_permissions(
            _resolve_mirrored_field(raw, effective_config, "tool_permissions", default="")
        ),
        field_name="tool_permissions",
    )
    budget_cap = _optional_finite_float(
        _resolve_mirrored_field(raw, effective_config, "budget_cap", default=None),
        field_name="budget_cap",
    )
    actual_cost = _optional_finite_float(raw.get("actual_cost"), field_name="actual_cost")
    over_budget = _parse_bool(raw.get("over_budget"), default=False, field_name="over_budget")
    if budget_cap is not None and actual_cost is not None and actual_cost > budget_cap:
        over_budget = True

    network_access = normalize_network_access(
        _resolve_mirrored_field(raw, effective_config, "network_access", default="")
    )
    retry_policy = _clean_text(
        _resolve_mirrored_field(raw, effective_config, "retry_policy", default=""),
        field_name="retry_policy",
    )
    scorer_version = _clean_text(
        _resolve_mirrored_field(raw, effective_config, "scorer_version", default=""),
        field_name="scorer_version",
    )
    run_status = normalize_run_status(raw.get("run_status", raw.get("status")))
    source_record_locator = _clean_text(
        raw.get("source_record_locator", f"run:{run_id}"),
        field_name="source_record_locator",
        allow_empty=False,
    )
    model_stage = _clean_text(raw.get("model_stage", ""), field_name="model_stage").lower()

    extra_effective = {
        k: v for k, v in effective_config.items() if k not in _MIRRORED_CONFIG_KEYS
    }
    effective_config_digest = audit_common.canonical_json_digest(effective_config)
    effective_identity_payload = {
        "comparison_mode": comparison_mode,
        "model_version": model_version,
        "base_model_version": base_model_version,
        "workflow_version": workflow_version,
        "retrieval_mode": retrieval_mode,
        "internal_rerank_effective": internal_rerank_effective,
        "external_rerank_effective": external_rerank_effective,
        "evidence_snapshot": evidence_snapshot,
        "cohort_digest": cohort_digest,
        "cache_identity": cache_identity,
        "dedup_identity": dedup_identity,
        "prompt_digest": prompt_digest,
        "tool_permissions": tool_permissions,
        "budget_cap": budget_cap,
        "network_access": network_access,
        "retry_policy": retry_policy,
        "scorer_version": scorer_version,
        "extra_effective": extra_effective,
    }
    effective_identity_digest = audit_common.canonical_json_digest(effective_identity_payload)

    return AblationRunConfig(
        run_id=run_id,
        requested_config=requested_config,
        comparison_mode=comparison_mode,
        model_family=model_family,
        model_version=model_version,
        base_model_version=base_model_version,
        workflow_version=workflow_version,
        retrieval_mode=retrieval_mode,
        internal_rerank_effective=internal_rerank_effective,
        external_rerank_effective=external_rerank_effective,
        evidence_snapshot=evidence_snapshot,
        cohort_digest=cohort_digest,
        cache_identity=cache_identity,
        dedup_identity=dedup_identity,
        prompt_digest=prompt_digest,
        tool_permissions=tool_permissions,
        budget_cap=budget_cap,
        actual_cost=actual_cost,
        over_budget=over_budget,
        network_access=network_access,
        retry_policy=retry_policy,
        effective_config=effective_config,
        effective_config_digest=effective_config_digest,
        effective_identity_digest=effective_identity_digest,
        scorer_version=scorer_version,
        run_status=run_status,
        source_record_locator=source_record_locator,
        model_stage=model_stage,
    )


def validate_item_record(
    raw: Mapping[str, Any] | AblationItemRecord,
    *,
    default_scorer_version: str = "",
) -> AblationItemRecord:
    """Validate and normalize a single item observation entry."""
    if isinstance(raw, AblationItemRecord):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError("Item record must be a mapping.")

    run_id = _clean_text(raw.get("run_id"), field_name="run_id", allow_empty=False)
    question_id = _clean_text(raw.get("question_id"), field_name="question_id", allow_empty=False)
    species = _clean_text(raw.get("species", ""), field_name="species")
    sp_group = normalize_species_group(species)
    score = _optional_finite_float(raw.get("score"), field_name="score")
    status = normalize_item_status(raw.get("status"), score=score)
    budget_cap = _optional_finite_float(raw.get("budget_cap"), field_name="budget_cap")
    actual_cost = _optional_finite_float(raw.get("actual_cost"), field_name="actual_cost")
    over_budget = _parse_bool(raw.get("over_budget"), default=False, field_name="over_budget")
    if budget_cap is not None and actual_cost is not None and actual_cost > budget_cap:
        over_budget = True
    scorer_version = _clean_text(
        raw.get("scorer_version", default_scorer_version),
        field_name="scorer_version",
    )
    source_record_locator = _clean_text(
        raw.get("source_record_locator", f"{run_id}:{question_id}"),
        field_name="source_record_locator",
        allow_empty=False,
    )
    return AblationItemRecord(
        run_id=run_id,
        question_id=question_id,
        species=species or sp_group,
        species_group=sp_group,
        score=score,
        status=status,
        over_budget=over_budget,
        actual_cost=actual_cost,
        budget_cap=budget_cap,
        scorer_version=scorer_version,
        source_record_locator=source_record_locator,
    )


def validate_comparison_spec(
    raw: Mapping[str, Any] | AblationComparisonSpec,
) -> AblationComparisonSpec:
    if isinstance(raw, AblationComparisonSpec):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError("Comparison spec must be a mapping.")
    arm_a = _clean_text(raw.get("arm_a_run_id"), field_name="arm_a_run_id", allow_empty=False)
    arm_b = _clean_text(raw.get("arm_b_run_id"), field_name="arm_b_run_id", allow_empty=False)
    comp_id = _clean_text(
        raw.get("comparison_id") or f"{arm_a}__vs__{arm_b}",
        field_name="comparison_id",
        allow_empty=False,
    )
    return AblationComparisonSpec(
        comparison_id=comp_id,
        arm_a_run_id=arm_a,
        arm_b_run_id=arm_b,
    )


def validate_ablation_manifest(
    raw: Mapping[str, Any] | AblationManifest,
) -> AblationManifest:
    """Validate an entire `ablation_manifest` payload using stdlib primitives only."""
    if isinstance(raw, AblationManifest):
        schema_version = raw.schema_version
        raw_runs: Sequence[Any] = raw.runs
        raw_items: Sequence[Any] = raw.items
        raw_comparisons: Sequence[Any] = raw.comparisons
    elif isinstance(raw, Mapping):
        schema_version = raw.get("schema_version", SCHEMA_VERSION)
        raw_runs = raw.get("runs")  # type: ignore[assignment]
        raw_items = raw.get("items")  # type: ignore[assignment]
        raw_comparisons = raw.get("comparisons") or ()
        if not isinstance(raw_runs, Sequence) or isinstance(raw_runs, (str, bytes)):
            raise ValueError("ablation_manifest requires a 'runs' sequence.")
        if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
            raise ValueError("ablation_manifest requires an 'items' sequence.")
        if not isinstance(raw_comparisons, Sequence) or isinstance(raw_comparisons, (str, bytes)):
            raise ValueError("ablation_manifest 'comparisons' must be a sequence when supplied.")
    else:
        raise ValueError("ablation_manifest must be a mapping or AblationManifest.")

    if isinstance(schema_version, bool) or schema_version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported ablation_manifest schema_version: {schema_version!r}")

    runs: list[AblationRunConfig] = []
    seen_run_ids: dict[str, AblationRunConfig] = {}
    for entry in raw_runs:
        run = validate_run_config(entry)
        if run.run_id in seen_run_ids:
            raise ValueError(f"Duplicate run_id in ablation_manifest: {run.run_id!r}")
        seen_run_ids[run.run_id] = run
        runs.append(run)

    items: list[AblationItemRecord] = []
    seen_item_keys: set[tuple[str, str]] = set()
    for entry in raw_items:
        run_key = _clean_text(
            entry.run_id if isinstance(entry, AblationItemRecord) else entry.get("run_id"),
            field_name="item.run_id",
            allow_empty=False,
        )
        parent = seen_run_ids.get(run_key)
        if parent is None:
            raise ValueError(f"Item references unknown run_id: {run_key!r}")
        item = validate_item_record(entry, default_scorer_version=parent.scorer_version)
        pair_key = (item.run_id, item.question_id)
        if pair_key in seen_item_keys:
            raise ValueError(
                f"Duplicate (run_id, question_id) item record: {pair_key!r}"
            )
        seen_item_keys.add(pair_key)
        items.append(item)

    comparisons: list[AblationComparisonSpec] = []
    seen_comp_ids: set[str] = set()
    for entry in raw_comparisons:
        spec = validate_comparison_spec(entry)
        if spec.arm_a_run_id not in seen_run_ids or spec.arm_b_run_id not in seen_run_ids:
            raise ValueError(
                f"Comparison {spec.comparison_id!r} references unknown run_id."
            )
        if spec.arm_a_run_id == spec.arm_b_run_id:
            raise ValueError(
                f"Comparison {spec.comparison_id!r} cannot pair a run with itself."
            )
        if spec.comparison_id in seen_comp_ids:
            raise ValueError(f"Duplicate comparison_id: {spec.comparison_id!r}")
        seen_comp_ids.add(spec.comparison_id)
        comparisons.append(spec)

    return AblationManifest(
        runs=tuple(runs),
        items=tuple(items),
        comparisons=tuple(comparisons),
        schema_version=SCHEMA_VERSION,
    )


def evaluate_run_eligibility(run: AblationRunConfig) -> tuple[bool, str]:
    """Check whether a run passes status, budget, rerank-effective, and metadata gates."""
    if run.comparison_mode not in COMPARISON_MODES:
        return False, "invalid_comparison_mode"
    if run.run_status not in _ELIGIBLE_RUN_STATUSES:
        return False, "failed_run"
    if run.over_budget or (
        run.budget_cap is not None and run.actual_cost is not None and run.actual_cost > run.budget_cap
    ):
        return False, "over_budget"
    if run.internal_rerank_effective == "unknown":
        return False, "unknown_internal_rerank_effective"
    if run.external_rerank_effective == "unknown":
        return False, "unknown_external_rerank_effective"
    if not run.cohort_digest:
        return False, "missing_cohort_digest"
    if not run.evidence_snapshot:
        return False, "missing_evidence_snapshot"
    if not run.scorer_version:
        return False, "missing_scorer_version"
    return True, ""


def evaluate_item_eligibility(item: AblationItemRecord, run: AblationRunConfig) -> tuple[bool, str]:
    """Check whether an item observation inside an eligible run is scorable."""
    if item.over_budget or (
        item.budget_cap is not None and item.actual_cost is not None and item.actual_cost > item.budget_cap
    ):
        return False, "over_budget"
    if item.status in audit_common.NON_SCORABLE_STATUSES or item.status not in _SCORABLE_ITEM_STATUSES:
        return False, f"non_scorable_item:{item.status}"
    if item.score is None or not math.isfinite(item.score):
        return False, "missing_score"
    if item.scorer_version != run.scorer_version:
        return False, "mismatched_scorer_version"
    return True, ""


def _effective_extra_map(run: AblationRunConfig) -> dict[str, Any]:
    return {
        k: v for k, v in run.effective_config.items() if k not in _MIRRORED_CONFIG_KEYS
    }


def diff_run_factors(
    run_a: AblationRunConfig,
    run_b: AblationRunConfig,
) -> tuple[bool, str, list[str]]:
    """Return (is_single_factor_valid, exclusion_reason, changed_factors)."""
    if run_a.comparison_mode != run_b.comparison_mode:
        return False, "cross_mode_comparison", []
    if run_a.cohort_digest != run_b.cohort_digest:
        return False, "mismatched_cohort", []
    if run_a.evidence_snapshot != run_b.evidence_snapshot:
        return False, "mismatched_evidence_snapshot", []
    if run_a.scorer_version != run_b.scorer_version:
        return False, "mismatched_scorer_version", []

    changed: list[str] = []
    for field_name in (*TARGET_FACTORS, *CONTROLLED_INVARIANT_FIELDS):
        if getattr(run_a, field_name) != getattr(run_b, field_name):
            changed.append(field_name)

    extra_a = _effective_extra_map(run_a)
    extra_b = _effective_extra_map(run_b)
    for key in sorted(set(extra_a) | set(extra_b)):
        if extra_a.get(key) != extra_b.get(key):
            changed.append(f"effective_config.{key}")

    if not changed:
        return False, "no_factor_variation", []
    if len(changed) > 1:
        return False, "multi_factor_change", changed
    if changed[0] not in TARGET_FACTORS:
        return False, f"non_target_factor_change:{changed[0]}", changed
    return True, "", changed


def _fixed_context_digest(run: AblationRunConfig, target_factor: str) -> str:
    payload: dict[str, Any] = {
        "comparison_mode": run.comparison_mode,
        "cohort_digest": run.cohort_digest,
        "evidence_snapshot": run.evidence_snapshot,
        "scorer_version": run.scorer_version,
        "extra_effective": _effective_extra_map(run),
    }
    for field_name in (*TARGET_FACTORS, *CONTROLLED_INVARIANT_FIELDS):
        if field_name != target_factor:
            payload[field_name] = getattr(run, field_name)
    return audit_common.canonical_json_digest(payload)


def _orient_auto_pair(
    run_i: AblationRunConfig,
    run_j: AblationRunConfig,
    target_factor: str,
) -> tuple[AblationRunConfig, AblationRunConfig]:
    def sort_key(run: AblationRunConfig) -> tuple[Any, ...]:
        val = str(getattr(run, target_factor))
        if target_factor == "retrieval_mode":
            return (_RETRIEVAL_ORDER.get(val.lower(), 99), val.lower(), run.run_id)
        if target_factor in {"internal_rerank_effective", "external_rerank_effective"}:
            return (_RERANK_ORDER.get(val.lower(), 99), val.lower(), run.run_id)
        if target_factor == "model_version":
            stage_rank = _MODEL_STAGE_ORDER.get(run.model_stage, 99)
            is_base_match = 0 if (run.base_model_version and val == run.base_model_version) else 1
            return (stage_rank, is_base_match, val.lower(), run.run_id)
        return (val.lower(), run.run_id)

    ordered = sorted((run_i, run_j), key=sort_key)
    return ordered[0], ordered[1]


def _derive_bootstrap_seed(
    base_seed: int,
    comparison_mode: str,
    arm_a_run_id: str,
    arm_b_run_id: str,
    species_group: str,
) -> int:
    token = f"{base_seed}|{comparison_mode}|{arm_a_run_id}|{arm_b_run_id}|{species_group}"
    return int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:8], "little")


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    reps: int = DEFAULT_BOOTSTRAP_REPS,
) -> tuple[float, float]:
    """Compute a deterministic paired percentile bootstrap 95% CI."""
    if reps < 1:
        raise ValueError("bootstrap reps must be >= 1.")
    n = len(diffs)
    if n == 0:
        return float("nan"), float("nan")

    import numpy as np

    arr = np.asarray(diffs, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("Paired differences must be finite.")
    if n == 1 or np.allclose(arr, arr[0], rtol=0.0, atol=1e-12):
        val = float(arr[0])
        return val, val

    rng = np.random.default_rng(seed)
    chunk_size = 500
    means_parts: list[Any] = []
    remaining = reps
    while remaining > 0:
        batch = min(chunk_size, remaining)
        indices = rng.integers(0, n, size=(batch, n))
        means_parts.append(arr[indices].mean(axis=1))
        remaining -= batch
    boot_means = np.concatenate(means_parts)
    low, high = np.quantile(boot_means, [0.025, 0.975])
    return float(low), float(high)


def _format_locator_summary(locators: Sequence[str], *, limit: int = 8) -> str:
    unique = sorted({loc for loc in locators if loc})
    if not unique:
        return ""
    if len(unique) <= limit:
        return "|".join(unique)
    shown = "|".join(unique[:limit])
    return f"{shown}|...(+{len(unique) - limit} more)"


def run_paired_ablation(
    manifest_input: AblationManifest | Mapping[str, Any],
    *,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
) -> PairedAblationResult:
    """Validate manifest, form single-factor same-item pairs, and compute stratified tables."""
    import pandas as pd

    manifest = validate_ablation_manifest(manifest_input)

    run_by_id = {run.run_id: run for run in manifest.runs}
    run_eligibility: dict[str, tuple[bool, str]] = {}
    registry_rows: list[dict[str, Any]] = []
    exclusion_rows: list[dict[str, Any]] = []

    for run in manifest.runs:
        eligible, reason = evaluate_run_eligibility(run)
        run_eligibility[run.run_id] = (eligible, reason)
        registry_rows.append(
            {
                "run_id": run.run_id,
                "requested_config": run.requested_config,
                "comparison_mode": run.comparison_mode,
                "model_family": run.model_family,
                "model_version": run.model_version,
                "base_model_version": run.base_model_version,
                "workflow_version": run.workflow_version,
                "retrieval_mode": run.retrieval_mode,
                "internal_rerank_effective": run.internal_rerank_effective,
                "external_rerank_effective": run.external_rerank_effective,
                "evidence_snapshot": run.evidence_snapshot,
                "cohort_digest": run.cohort_digest,
                "cache_identity": run.cache_identity,
                "dedup_identity": run.dedup_identity,
                "effective_config_digest": run.effective_config_digest,
                "effective_identity_digest": run.effective_identity_digest,
                "scorer_version": run.scorer_version,
                "run_status": run.run_status,
                "over_budget": run.over_budget,
                "eligible": eligible,
                "exclusion_reason": reason,
                "source_record_locator": run.source_record_locator,
            }
        )
        if not eligible:
            exclusion_rows.append(
                {
                    "exclusion_level": "run",
                    "exclusion_reason": reason,
                    "comparison_mode": run.comparison_mode,
                    "run_id": run.run_id,
                    "partner_run_id": "",
                    "question_id": "",
                    "changed_factors": "",
                    "details": f"requested_config={run.requested_config}",
                    "source_record_locator": run.source_record_locator,
                }
            )

    scorable_items_by_run: dict[str, dict[str, AblationItemRecord]] = {
        run.run_id: {} for run in manifest.runs
    }
    excluded_items_by_run: dict[str, dict[str, str]] = {
        run.run_id: {} for run in manifest.runs
    }
    for item in manifest.items:
        run = run_by_id[item.run_id]
        run_ok, run_reason = run_eligibility[item.run_id]
        if not run_ok:
            excluded_items_by_run[item.run_id][item.question_id] = run_reason
            continue
        item_ok, item_reason = evaluate_item_eligibility(item, run)
        if not item_ok:
            excluded_items_by_run[item.run_id][item.question_id] = item_reason
            exclusion_rows.append(
                {
                    "exclusion_level": "item",
                    "exclusion_reason": item_reason,
                    "comparison_mode": run.comparison_mode,
                    "run_id": item.run_id,
                    "partner_run_id": "",
                    "question_id": item.question_id,
                    "changed_factors": "",
                    "details": f"status={item.status}",
                    "source_record_locator": item.source_record_locator,
                }
            )
            continue
        scorable_items_by_run[item.run_id][item.question_id] = item

    candidate_pairs: list[tuple[str, AblationRunConfig, AblationRunConfig]] = []
    if manifest.comparisons:
        for spec in manifest.comparisons:
            candidate_pairs.append(
                (spec.comparison_id, run_by_id[spec.arm_a_run_id], run_by_id[spec.arm_b_run_id])
            )
    else:
        for mode in COMPARISON_MODES:
            mode_runs = [r for r in manifest.runs if r.comparison_mode == mode]
            for i in range(len(mode_runs)):
                for j in range(i + 1, len(mode_runs)):
                    r_i = mode_runs[i]
                    r_j = mode_runs[j]
                    ok_i, _ = run_eligibility[r_i.run_id]
                    ok_j, _ = run_eligibility[r_j.run_id]
                    if not (ok_i and ok_j):
                        continue
                    valid, reason, changed = diff_run_factors(r_i, r_j)
                    if valid:
                        arm_a, arm_b = _orient_auto_pair(r_i, r_j, changed[0])
                        comp_id = f"{arm_a.run_id}__vs__{arm_b.run_id}"
                    else:
                        arm_a, arm_b = r_i, r_j
                        comp_id = f"{arm_a.run_id}__vs__{arm_b.run_id}"
                    candidate_pairs.append((comp_id, arm_a, arm_b))

    valid_pairs: list[tuple[str, AblationRunConfig, AblationRunConfig, str]] = []
    for comp_id, arm_a, arm_b in candidate_pairs:
        ok_a, reason_a = run_eligibility[arm_a.run_id]
        ok_b, reason_b = run_eligibility[arm_b.run_id]
        if not ok_a or not ok_b:
            exclusion_rows.append(
                {
                    "exclusion_level": "pair",
                    "exclusion_reason": reason_a if not ok_a else reason_b,
                    "comparison_mode": arm_a.comparison_mode
                    if arm_a.comparison_mode == arm_b.comparison_mode
                    else "cross_mode",
                    "run_id": arm_a.run_id,
                    "partner_run_id": arm_b.run_id,
                    "question_id": "",
                    "changed_factors": "",
                    "details": f"comparison_id={comp_id}",
                    "source_record_locator": f"{arm_a.source_record_locator};{arm_b.source_record_locator}",
                }
            )
            continue

        valid, reason, changed = diff_run_factors(arm_a, arm_b)
        if not valid:
            exclusion_rows.append(
                {
                    "exclusion_level": "pair",
                    "exclusion_reason": reason,
                    "comparison_mode": arm_a.comparison_mode
                    if arm_a.comparison_mode == arm_b.comparison_mode
                    else "cross_mode",
                    "run_id": arm_a.run_id,
                    "partner_run_id": arm_b.run_id,
                    "question_id": "",
                    "changed_factors": ",".join(changed),
                    "details": f"comparison_id={comp_id}",
                    "source_record_locator": f"{arm_a.source_record_locator};{arm_b.source_record_locator}",
                }
            )
            continue

        valid_pairs.append((comp_id, arm_a, arm_b, changed[0]))

    paired_item_rows: list[dict[str, Any]] = []
    raw_summary_rows: list[dict[str, Any]] = []
    # Track baseline rates per (mode, target_factor, fixed_context_digest, species_group)
    baseline_rates: dict[tuple[str, str, str, str], dict[str, float]] = {}

    for comp_id, arm_a, arm_b, target_factor in valid_pairs:
        factor_category = "retrieval" if target_factor in RETRIEVAL_FACTORS else "model"
        items_a = scorable_items_by_run[arm_a.run_id]
        items_b = scorable_items_by_run[arm_b.run_id]
        all_qids = sorted(set(items_a) | set(items_b))

        paired_records: list[tuple[AblationItemRecord, AblationItemRecord]] = []
        for qid in all_qids:
            rec_a = items_a.get(qid)
            rec_b = items_b.get(qid)
            if rec_a is None or rec_b is None:
                present_rec = rec_a if rec_a is not None else rec_b
                missing_run_id = arm_b.run_id if rec_a is not None else arm_a.run_id
                partner_reason = excluded_items_by_run[missing_run_id].get(qid)
                exclusion_reason = (
                    "unpaired_partner_excluded" if partner_reason else "unpaired_item"
                )
                exclusion_rows.append(
                    {
                        "exclusion_level": "item",
                        "exclusion_reason": exclusion_reason,
                        "comparison_mode": arm_a.comparison_mode,
                        "run_id": present_rec.run_id,  # type: ignore[union-attr]
                        "partner_run_id": missing_run_id,
                        "question_id": qid,
                        "changed_factors": target_factor,
                        "details": (
                            f"comparison_id={comp_id};partner_reason={partner_reason}"
                            if partner_reason
                            else f"comparison_id={comp_id}"
                        ),
                        "source_record_locator": present_rec.source_record_locator,  # type: ignore[union-attr]
                    }
                )
                continue
            if rec_a.species_group != rec_b.species_group:
                exclusion_rows.append(
                    {
                        "exclusion_level": "item",
                        "exclusion_reason": "mismatched_item_species",
                        "comparison_mode": arm_a.comparison_mode,
                        "run_id": arm_a.run_id,
                        "partner_run_id": arm_b.run_id,
                        "question_id": qid,
                        "changed_factors": target_factor,
                        "details": f"{rec_a.species_group}!={rec_b.species_group}",
                        "source_record_locator": f"{rec_a.source_record_locator};{rec_b.source_record_locator}",
                    }
                )
                continue
            paired_records.append((rec_a, rec_b))

        if not paired_records:
            exclusion_rows.append(
                {
                    "exclusion_level": "pair",
                    "exclusion_reason": "no_paired_items",
                    "comparison_mode": arm_a.comparison_mode,
                    "run_id": arm_a.run_id,
                    "partner_run_id": arm_b.run_id,
                    "question_id": "",
                    "changed_factors": target_factor,
                    "details": f"comparison_id={comp_id}",
                    "source_record_locator": f"{arm_a.source_record_locator};{arm_b.source_record_locator}",
                }
            )
            continue

        by_group: dict[str, list[tuple[AblationItemRecord, AblationItemRecord]]] = {
            sp: [] for sp in SPECIES_GROUPS
        }
        for rec_a, rec_b in paired_records:
            assert rec_a.score is not None and rec_b.score is not None
            diff = rec_b.score - rec_a.score
            if math.isclose(rec_a.score, rec_b.score, rel_tol=0.0, abs_tol=1e-12):
                relation = "tie"
            elif rec_b.score > rec_a.score:
                relation = "b_better"
            else:
                relation = "a_better"
            paired_item_rows.append(
                {
                    "comparison_id": comp_id,
                    "comparison_mode": arm_a.comparison_mode,
                    "factor_category": factor_category,
                    "target_factor": target_factor,
                    "question_id": rec_a.question_id,
                    "species": rec_a.species,
                    "species_group": rec_a.species_group,
                    "arm_a_run_id": arm_a.run_id,
                    "arm_b_run_id": arm_b.run_id,
                    "arm_a_requested_config": arm_a.requested_config,
                    "arm_b_requested_config": arm_b.requested_config,
                    "score_a": rec_a.score,
                    "score_b": rec_b.score,
                    "item_delta": diff,
                    "outcome_relation": relation,
                    "source_locator_a": rec_a.source_record_locator,
                    "source_locator_b": rec_b.source_record_locator,
                    "scorer_version_a": rec_a.scorer_version,
                    "scorer_version_b": rec_b.scorer_version,
                    "evidence_snapshot": arm_a.evidence_snapshot,
                    "cohort_digest": arm_a.cohort_digest,
                }
            )
            by_group[rec_a.species_group].append((rec_a, rec_b))

        fixed_ctx = _fixed_context_digest(arm_a, target_factor)
        arm_a_val = str(getattr(arm_a, target_factor))
        arm_b_val = str(getattr(arm_b, target_factor))
        scorer_versions = "|".join(sorted({arm_a.scorer_version, arm_b.scorer_version}))

        group_summaries: list[dict[str, Any]] = []
        for sp_group in SPECIES_GROUPS:
            grp = by_group[sp_group]
            denom = len(grp)
            num_a = float(sum(a.score for a, _ in grp if a.score is not None))
            num_b = float(sum(b.score for _, b in grp if b.score is not None))
            ties = sum(
                1
                for a, b in grp
                if a.score is not None
                and b.score is not None
                and math.isclose(a.score, b.score, rel_tol=0.0, abs_tol=1e-12)
            )
            a_wins = sum(
                1
                for a, b in grp
                if a.score is not None and b.score is not None and a.score > b.score + 1e-12
            )
            b_wins = sum(
                1
                for a, b in grp
                if a.score is not None and b.score is not None and b.score > a.score + 1e-12
            )
            if denom > 0:
                rate_a = num_a / denom
                rate_b = num_b / denom
                delta = rate_b - rate_a
                diffs = [
                    (b.score - a.score)
                    for a, b in grp
                    if a.score is not None and b.score is not None
                ]
                grp_seed = _derive_bootstrap_seed(
                    bootstrap_seed, arm_a.comparison_mode, arm_a.run_id, arm_b.run_id, sp_group
                )
                ci_low, ci_high = paired_bootstrap_ci(
                    diffs, seed=grp_seed, reps=bootstrap_reps
                )
                scope_key = (
                    arm_a.comparison_mode,
                    target_factor,
                    fixed_ctx,
                    arm_b.run_id,
                    sp_group,
                )
                baseline_rates.setdefault(scope_key, {})[arm_a.run_id] = rate_a
            else:
                rate_a = float("nan")
                rate_b = float("nan")
                delta = float("nan")
                ci_low = float("nan")
                ci_high = float("nan")

            locators = _format_locator_summary(
                [
                    arm_a.source_record_locator,
                    arm_b.source_record_locator,
                    *(a.source_record_locator for a, _ in grp),
                    *(b.source_record_locator for _, b in grp),
                ]
            )
            row = {
                "_fixed_ctx": fixed_ctx,
                "comparison_id": comp_id,
                "comparison_mode": arm_a.comparison_mode,
                "factor_category": factor_category,
                "target_factor": target_factor,
                "arm_a_run_id": arm_a.run_id,
                "arm_b_run_id": arm_b.run_id,
                "arm_a_requested_config": arm_a.requested_config,
                "arm_b_requested_config": arm_b.requested_config,
                "arm_a_value": arm_a_val,
                "arm_b_value": arm_b_val,
                "species_group": sp_group,
                "numerator_a": num_a,
                "numerator_b": num_b,
                "denominator": denom,
                "ties": ties,
                "a_wins": a_wins,
                "b_wins": b_wins,
                "rate_a": rate_a,
                "rate_b": rate_b,
                "delta": delta,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "bootstrap_reps": bootstrap_reps,
                "bootstrap_seed": bootstrap_seed,
                "evidence_snapshot": arm_a.evidence_snapshot,
                "cohort_digest": arm_a.cohort_digest,
                "scorer_versions": scorer_versions,
                "source_record_locators": locators,
            }
            group_summaries.append(row)
            raw_summary_rows.append(row)

        overall_num_a = float(sum(r["numerator_a"] for r in group_summaries))
        overall_num_b = float(sum(r["numerator_b"] for r in group_summaries))
        overall_denom = int(sum(r["denominator"] for r in group_summaries))
        overall_ties = int(sum(r["ties"] for r in group_summaries))
        overall_a_wins = int(sum(r["a_wins"] for r in group_summaries))
        overall_b_wins = int(sum(r["b_wins"] for r in group_summaries))
        overall_rate_a = overall_num_a / overall_denom
        overall_rate_b = overall_num_b / overall_denom
        overall_delta = overall_rate_b - overall_rate_a
        overall_diffs = [
            (b.score - a.score)
            for a, b in paired_records
            if a.score is not None and b.score is not None
        ]
        overall_seed = _derive_bootstrap_seed(
            bootstrap_seed, arm_a.comparison_mode, arm_a.run_id, arm_b.run_id, "Overall"
        )
        overall_ci_low, overall_ci_high = paired_bootstrap_ci(
            overall_diffs, seed=overall_seed, reps=bootstrap_reps
        )
        overall_scope_key = (
            arm_a.comparison_mode,
            target_factor,
            fixed_ctx,
            arm_b.run_id,
            "Overall",
        )
        baseline_rates.setdefault(overall_scope_key, {})[arm_a.run_id] = overall_rate_a

        overall_locators = _format_locator_summary(
            [
                arm_a.source_record_locator,
                arm_b.source_record_locator,
                *(a.source_record_locator for a, _ in paired_records),
                *(b.source_record_locator for _, b in paired_records),
            ]
        )
        raw_summary_rows.append(
            {
                "_fixed_ctx": fixed_ctx,
                "comparison_id": comp_id,
                "comparison_mode": arm_a.comparison_mode,
                "factor_category": factor_category,
                "target_factor": target_factor,
                "arm_a_run_id": arm_a.run_id,
                "arm_b_run_id": arm_b.run_id,
                "arm_a_requested_config": arm_a.requested_config,
                "arm_b_requested_config": arm_b.requested_config,
                "arm_a_value": arm_a_val,
                "arm_b_value": arm_b_val,
                "species_group": "Overall",
                "numerator_a": overall_num_a,
                "numerator_b": overall_num_b,
                "denominator": overall_denom,
                "ties": overall_ties,
                "a_wins": overall_a_wins,
                "b_wins": overall_b_wins,
                "rate_a": overall_rate_a,
                "rate_b": overall_rate_b,
                "delta": overall_delta,
                "ci_low": overall_ci_low,
                "ci_high": overall_ci_high,
                "bootstrap_reps": bootstrap_reps,
                "bootstrap_seed": bootstrap_seed,
                "evidence_snapshot": arm_a.evidence_snapshot,
                "cohort_digest": arm_a.cohort_digest,
                "scorer_versions": scorer_versions,
                "source_record_locators": overall_locators,
            }
        )

    # Populate best_baseline fields per (comparison_mode, target_factor, fixed_ctx, species_group)
    for row in raw_summary_rows:
        fixed_ctx = row.pop("_fixed_ctx")
        if row["denominator"] == 0:
            row["best_baseline"] = ""
            row["best_baseline_score"] = float("nan")
            row["delta_vs_best_baseline"] = float("nan")
            continue
        scope_key = (
            row["comparison_mode"],
            row["target_factor"],
            fixed_ctx,
            row["arm_b_run_id"],
            row["species_group"],
        )
        candidates = baseline_rates.get(scope_key, {})
        best_id, best_score = max(
            sorted(candidates.items()),
            key=lambda kv: (kv[1], kv[0]),
        )
        row["best_baseline"] = best_id
        row["best_baseline_score"] = best_score
        row["delta_vs_best_baseline"] = row["rate_b"] - best_score

    fixed_rows = [r for r in raw_summary_rows if r["comparison_mode"] == "fixed_evidence"]
    matched_rows = [
        r for r in raw_summary_rows if r["comparison_mode"] == "matched_retrieval_autonomous"
    ]

    fixed_df = pd.DataFrame(fixed_rows, columns=SUMMARY_COLUMNS)
    matched_df = pd.DataFrame(matched_rows, columns=SUMMARY_COLUMNS)
    paired_items_df = pd.DataFrame(paired_item_rows, columns=PAIRED_ITEMS_COLUMNS)
    registry_df = pd.DataFrame(registry_rows, columns=RUN_REGISTRY_COLUMNS)
    exclusions_df = pd.DataFrame(exclusion_rows, columns=EXCLUSION_COLUMNS)

    reason_counts = dict(sorted(Counter(r["exclusion_reason"] for r in exclusion_rows).items()))
    denominators = {
        "total_runs": len(manifest.runs),
        "eligible_runs": sum(1 for ok, _ in run_eligibility.values() if ok),
        "excluded_runs": sum(1 for ok, _ in run_eligibility.values() if not ok),
        "total_items": len(manifest.items),
        "valid_pairs": len([p for p in valid_pairs if any(r["comparison_id"] == p[0] for r in raw_summary_rows)]),
        "fixed_evidence_pairs": len({r["comparison_id"] for r in fixed_rows}),
        "matched_retrieval_autonomous_pairs": len({r["comparison_id"] for r in matched_rows}),
        "fixed_evidence_paired_items": int(
            sum(r["denominator"] for r in fixed_rows if r["species_group"] == "Overall")
        ),
        "matched_retrieval_autonomous_paired_items": int(
            sum(r["denominator"] for r in matched_rows if r["species_group"] == "Overall")
        ),
    }

    return PairedAblationResult(
        fixed_evidence_summary=fixed_df,
        matched_retrieval_autonomous_summary=matched_df,
        paired_items=paired_items_df,
        run_registry=registry_df,
        exclusions=exclusions_df,
        denominators=denominators,
        exclusion_counts=reason_counts,
    )


def export_paired_ablation(
    manifest_input: AblationManifest | Mapping[str, Any],
    *,
    output_dir: Path,
    source_sha256: Mapping[str, Path | str],
    input_paths: Sequence[Path] = (),
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
) -> dict[str, Path]:
    """Run paired ablation analysis and write isolated TSVs + provenance sidecar."""
    isolated_dir = audit_common.ensure_isolated_output_dir(
        output_dir,
        topic=OUTPUT_TOPIC,
        input_paths=input_paths,
    )
    result = run_paired_ablation(
        manifest_input,
        bootstrap_seed=bootstrap_seed,
        bootstrap_reps=bootstrap_reps,
    )

    output_specs = {
        "fixed_evidence_summary.tsv": result.fixed_evidence_summary,
        "matched_retrieval_autonomous_summary.tsv": result.matched_retrieval_autonomous_summary,
        "paired_items.tsv": result.paired_items,
        "run_registry.tsv": result.run_registry,
        "exclusions.tsv": result.exclusions,
    }
    written_paths: dict[str, Path] = {}
    output_digests: dict[str, str] = {}
    for filename, frame in output_specs.items():
        dest = isolated_dir / filename
        output_digests[filename] = audit_common.write_tsv(frame, dest)
        written_paths[filename] = dest

    prov_path = isolated_dir / "paired_ablation_provenance.json"
    audit_common.write_provenance(
        prov_path,
        schema_version=SCHEMA_VERSION,
        rule_version=RULE_VERSION,
        mode="paired_ablation",
        source_sha256=source_sha256,
        outputs=output_digests,
        denominators=result.denominators,
        exclusions=result.exclusion_counts,
        extra={
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_reps": bootstrap_reps,
            "species_groups": list(SPECIES_GROUPS),
            "comparison_modes": list(COMPARISON_MODES),
        },
    )
    written_paths["paired_ablation_provenance.json"] = prov_path
    return written_paths


def _load_records_file(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON array in {path}")
        return payload
    if suffix in {".tsv", ".csv"}:
        import pandas as pd

        sep = "\t" if suffix == ".tsv" else ","
        frame = pd.read_csv(path, sep=sep, keep_default_na=False)
        return frame.to_dict(orient="records")
    raise ValueError(f"Unsupported records extension: {path.suffix}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run single-factor same-item paired ablation audits across "
            "fixed_evidence and matched_retrieval_autonomous modes."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to ablation_manifest JSON file containing runs, items, and optional comparisons.",
    )
    parser.add_argument(
        "--runs",
        type=Path,
        default=None,
        help="Optional runs table (.json, .tsv, or .csv) when not using --manifest.",
    )
    parser.add_argument(
        "--items",
        type=Path,
        default=None,
        help="Optional items table (.json, .tsv, or .csv) when not using --manifest.",
    )
    parser.add_argument(
        "--comparisons",
        type=Path,
        default=None,
        help="Optional explicit comparison pairs (.json, .tsv, or .csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Isolated output directory (external or under local_exports/paired-ablation/<run>).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="Deterministic PRNG seed for paired bootstrap 95%% CIs.",
    )
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPS,
        help="Number of bootstrap replicates for paired 95%% CIs.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    input_paths: list[Path] = []
    source_sha256: dict[str, Path] = {}

    if args.manifest is not None:
        manifest_path = Path(args.manifest)
        input_paths.append(manifest_path)
        source_sha256["ablation_manifest"] = manifest_path
        manifest_payload: dict[str, Any] = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
    else:
        if args.runs is None or args.items is None:
            raise ValueError("Supply either --manifest or both --runs and --items.")
        runs_path = Path(args.runs)
        items_path = Path(args.items)
        input_paths.extend([runs_path, items_path])
        source_sha256["runs"] = runs_path
        source_sha256["items"] = items_path
        manifest_payload = {
            "schema_version": SCHEMA_VERSION,
            "runs": _load_records_file(runs_path),
            "items": _load_records_file(items_path),
        }
        if args.comparisons is not None:
            comp_path = Path(args.comparisons)
            input_paths.append(comp_path)
            source_sha256["comparisons"] = comp_path
            manifest_payload["comparisons"] = _load_records_file(comp_path)

    export_paired_ablation(
        manifest_payload,
        output_dir=args.output_dir,
        source_sha256=source_sha256,
        input_paths=input_paths,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_reps=args.bootstrap_reps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
