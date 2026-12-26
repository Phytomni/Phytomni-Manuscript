"""Independent offline reader and provenance verifier for genome-delivery v1.

Validates vendored ``genome-delivery/v1`` contract packs against an external
out-of-pack lock file, enforces non-conflation and forbidden-field invariants
on ``delivery_view`` wire payloads, verifies dual-cutoff replay immutability,
and builds/validates independent ``genome_delivery`` provenance sidecars using
only the Python standard library, ``scripts.audit_common``, and
``scripts.vendor_contract``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any, Mapping

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import vendor_contract as vc

SCHEMA_VERSION = 1
CONTRACT_NAME = "genome-delivery"
CONTRACT_VERSION = "1.0.0"
LEGACY_CONTRACT_VERSION = "0"
PROVENANCE_SCHEMA_VERSION = 1
PROVENANCE_RULE_VERSION = "genome-delivery-v1"
PROVENANCE_MODE_DEFAULT = "offline_audit"
R5_R6_SUITE_NAME = "r5_r6_cross_cases"
R5_R6_FIXTURE_RELPATH = "fixtures/r5_r6_cross_cases.json"
EXPECTED_R5_R6_SCENARIO_IDS = (
    "r5_r6_01_late_receipt_and_first_late_delivery",
    "r5_r6_02_budget_and_stop_races",
    "r5_r6_03_parent_terminal_and_third_block_boundary",
    "r5_r6_04_late_evidence_selection_lock",
    "r5_r6_05_same_source_late_evidence_and_transfer_atomicity",
    "r5_r6_06_multi_failure_formal_vs_supplemental_invariance",
    "r5_r6_07_equal_coverage_tie_and_report_conflict_isolation",
    "r5_r6_08_entry_close_order_and_in_progress_stats",
    "r5_r6_09_expired_confirmation_and_supplemental_reuse",
    "r5_r6_10_supplemental_explicit_reference_and_exact_correction",
    "r5_r6_11_post_close_late_delivery_identity_and_frozen_batch",
)

REASON_INVALID_FORMAT = "invalid_format"
REASON_INVALID_DIGEST = "invalid_digest"
REASON_CONFLATION = "conflation_violation"
REASON_PRIVATE_FIELD = "forbidden_private_field"
REASON_CUTOFF_DRIFT = "cutoff_metric_drift"
REASON_RELEASE_FENCE = "release_fence_violation"

VERIFICATION_STATUSES = frozenset({"verified", "unverified", "failed"})
SIGNOFF_STATUSES = frozenset({"signed", "pending_signoff", "rejected"})
DEPLOYMENT_PROFILE_FULL_HARD_ISOLATED = "full_hard_isolated"
DEPLOYMENT_PROFILE_THREE_REPO_ENFORCED = "three_repo_enforced"
DEPLOYMENT_PROFILES = frozenset(
    {
        DEPLOYMENT_PROFILE_FULL_HARD_ISOLATED,
        DEPLOYMENT_PROFILE_THREE_REPO_ENFORCED,
    }
)
PLATFORM_ENFORCEMENT_EMPIRICAL_PARTIAL = "empirically_probed_partial"
THREE_REPO_DELIVERY_STATUSES = frozenset({"unverified", "verified"})
REQUIRED_THREE_REPO_RESIDUAL_RISKS = (
    "logical_subdir_shared_pvc",
    "unsupported_frozen_ga_load_round",
)
DEFAULT_THREE_REPO_RESIDUAL_RISKS = (
    "logical_subdir_shared_pvc",
    "unsupported_frozen_ga_load_round",
    "platform_backfill_10s_window",
    "pfs_no_worm",
)
_MAX_RESIDUAL_RISKS = 64
_MAX_RESIDUAL_RISK_LEN = 256

_HEX40_RE = re.compile(r"\A[0-9a-f]{40}\Z")
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_PACK_PATH_RE = re.compile(r"^docs/contracts/[a-z0-9-]+/v[1-9][0-9]*$")
_LOCK_KEYS = frozenset(
    {"repo", "path", "commit", "schema_version", "manifest_sha256"}
)
_VERDICT_AXES = (
    "execution",
    "delivery",
    "service",
    "goal",
    "reproduction",
    "reuse",
)
_FORBIDDEN_PRIVATE_FIELDS = frozenset(
    {
        "__parent_id",
        "agent_thread_id",
        "attempts_claimed",
        "auth_generation",
        "capability_token",
        "claim_generation",
        "claim_worker_id",
        "conversation_messages",
        "delivery_internal",
        "internal_db_key",
        "inventory_ref",
        "last_error_code",
        "lease_token",
        "maintenance_generation",
        "owner_secret",
        "owner_subject",
        "prebind_proof",
        "prebind_token",
        "private_agent_state",
        "raw_dispatch_key",
        "service_token",
        "staging_path",
        "storage_credential",
        "workspace_path",
        "x_phyto_owner",
    }
)
_V2_REQUIRED_KEYS = frozenset(
    {
        "contract_name",
        "contract_generation",
        "contract_version",
        "contract_mode",
        "authorized",
        "access_scope",
        "surface",
        "run_id",
        "original_run_status",
        "files",
        "formal_files",
        "formal_groups",
        "supplements",
        "formal_missing",
        "optional_missing",
        "candidates",
        "late",
        "complete",
        "actual_delivery_times",
        "parent_deadline_utc",
        "bot_ready",
        "web_owner_readable",
        "historical_service",
        "service",
        "current_goal_met",
        "reusable",
        "reusable_reason",
        "axes",
        "historical_basis",
        "reproduction_diff",
        "current_work_report_version",
        "single_run_report_revision",
        "pending_late_delivery_stopped",
        "late_delivery_eligible",
        "legacy_record",
        "retracted",
        "can_control",
        "can_download",
        "control_intents",
        "rejection_reasons",
    }
)
_V2_OPTIONAL_KEYS = frozenset({"deployment_profile", "residual_risks"})
_LEGACY_REQUIRED_KEYS = frozenset(
    {
        "contract_version",
        "contract_mode",
        "authorized",
        "run_id",
        "status",
        "service",
        "complete",
        "formal_missing",
        "reusable",
        "rejection_reasons",
    }
)
_GROUP_REQUIRED_KEYS = frozenset(
    {
        "group_id",
        "category",
        "source_execution_id",
        "source_attempt_seq",
        "group_revision",
        "target",
        "effective_at",
        "delivered_late",
        "linked_late",
        "files",
        "compatibility_note",
        "scope_note",
    }
)
_REPRO_DIFF_KEYS = frozenset(
    {
        "promised_items",
        "provided_items",
        "missing_items",
        "substitutions",
        "incomplete",
    }
)
_CANDIDATE_FREEZE_DIGEST_KEYS = frozenset(
    {
        "bot_commit_sha",
        "wheel_sha256",
        "execution_runtime_archive_sha256",
        "execution_runtime_manifest_sha256",
        "delivery_pack_manifest_sha256",
    }
)
_CANDIDATE_FREEZE_SHA256_KEYS = (
    "wheel_sha256",
    "execution_runtime_archive_sha256",
    "execution_runtime_manifest_sha256",
    "delivery_pack_manifest_sha256",
)
_RELEASE_FENCE_KEYS = frozenset(
    {
        "a20_status",
        "platform_enforcement",
        "release_owner_signoff",
        "release_allowed",
    }
)
_FULL_HARD_ISOLATED_FENCE_KEYS = _RELEASE_FENCE_KEYS | frozenset(
    {"deployment_profile"}
)
_THREE_REPO_RELEASE_FENCE_KEYS = frozenset(
    {
        "deployment_profile",
        "a20_hard_isolation_status",
        "a20_three_repo_delivery_status",
        "platform_enforcement",
        "empirical_probe_digest",
        "residual_risks",
        "residual_risks_acknowledged",
        "web_consumer_signoff",
        "manuscript_consumer_signoff",
        "release_owner_signoff",
        "full_hard_isolated_release_allowed",
        "three_repo_release_allowed",
    }
)
_DELIVERY_PROFILES_TOP_KEYS = frozenset(
    {
        "default_profile",
        "supported_profiles",
        "full_hard_isolated",
        "three_repo_enforced",
    }
)
_DELIVERY_FULL_PROFILE_KEYS = frozenset(
    {
        "a20_hard_isolation_status",
        "platform_enforcement",
        "full_hard_isolated_release_allowed",
        "requires_signoffs",
    }
)
_DELIVERY_THREE_REPO_PROFILE_KEYS = frozenset(
    {
        "a20_hard_isolation_status",
        "a20_three_repo_delivery_status",
        "full_hard_isolated_release_allowed",
        "three_repo_release_allowed",
        "platform_enforcement",
        "empirical_probe_digest",
        "continuation_strategy",
        "analysis_time_unit",
        "stop_reserve_seconds_min",
        "residual_risks_acknowledged",
        "residual_risks",
        "requires_signoffs",
    }
)
_DELIVERY_THREE_REPO_PROFILE_OPTIONAL_KEYS = frozenset(
    {"live_acceptance_digest", "sign_off_status"}
)
_THREE_REPO_SIGNOFF_KEYS = frozenset(
    {"web_consumer", "manuscript_consumer", "release_owner"}
)
_GROUP_PROV_KEYS = frozenset(
    {
        "formal_group_count",
        "formal_group_ids",
        "formal_file_count",
        "formal_missing_by_run",
        "formal_groups",
        "supplemental_group_count",
        "supplemental_group_ids",
        "supplemental_file_count",
        "late_supplemental_group_count",
        "supplemental_groups",
    }
)
_GROUP_PROV_ENTRY_KEYS = frozenset(
    {
        "run_id",
        "group_id",
        "category",
        "source_execution_id",
        "source_attempt_seq",
        "group_revision",
        "delivered_late",
        "linked_late",
        "file_count",
        "file_digests",
    }
)
_FILE_DIGEST_ENTRY_KEYS = frozenset(
    {
        "file_id",
        "item",
        "category",
        "content_digest",
        "delivered_late",
    }
)
_REPRO_SUMMARY_KEYS = frozenset(
    {
        "total_runs",
        "incomplete_runs",
        "runs_with_missing_items",
        "runs_with_substitutions",
        "by_run",
    }
)
_AXES_SUMMARY_KEYS = frozenset({"total_runs", "axes", "by_run"})
_AXES_RUN_ENTRY_KEYS = frozenset(
    {
        "axes",
        "complete",
        "bot_ready",
        "web_owner_readable",
        "historical_service",
        "service",
        "current_goal_met",
        "reusable",
        "legacy_record",
        "late",
        "retracted",
    }
)
_SIDECAR_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "rule_version",
        "mode",
        "source_sha256",
        "outputs",
        "contract_name",
        "contract_generation",
        "contract_version",
        "group_provenance",
        "reproduction_diff",
        "verdict_axes_summary",
        "candidate_freeze_digest",
        "release_fence",
    }
)
_SIDECAR_OPTIONAL_KEYS = frozenset({"denominators", "exclusions"})
_NON_REUSABLE_AXIS_VALUES = frozenset(
    {"ineligible", "invalidated", "historical_only"}
)
_R5_R6_TOP_KEYS = frozenset(
    {
        "contract_name",
        "contract_version",
        "scenario_count",
        "scenarios",
        "suite",
    }
)
_R5_R6_SCENARIO_KEYS = frozenset(
    {
        "id",
        "summary",
        "acceptance_refs",
        "delivery_view",
        "companions",
        "expected",
    }
)
_R5_R6_COMPANION_EXPECTATIONS: dict[str, dict[str, tuple[str, str]]] = {
    "r5_r6_01_late_receipt_and_first_late_delivery": {
        "on_time_late": ("on_time_late_receipt", "late"),
        "unproven_complete": ("post_deadline_unproven_blocked", "complete"),
    },
    "r5_r6_02_budget_and_stop_races": {
        "hold_can_download": ("isolation_hold_wins", "can_download"),
        "stopped_delivery_axis": (
            "stop_pending_blocks_unsent",
            "axes.delivery",
        ),
    },
    "r5_r6_03_parent_terminal_and_third_block_boundary": {
        "pending_can_download": (
            "parent_terminal_pending_staged",
            "can_download",
        ),
    },
    "r5_r6_04_late_evidence_selection_lock": {
        "pre_lock_complete": ("pre_lock_source_b_wins", "complete"),
    },
    "r5_r6_05_same_source_late_evidence_and_transfer_atomicity": {
        "transfer_failed_can_download": (
            "group_transfer_failed_atomic",
            "can_download",
        ),
        "transfer_failed_formal_files": (
            "group_transfer_failed_atomic",
            "len:formal_files",
        ),
    },
    "r5_r6_06_multi_failure_formal_vs_supplemental_invariance": {},
    "r5_r6_07_equal_coverage_tie_and_report_conflict_isolation": {
        "supp_failure_can_download": (
            "supplemental_failure_keeps_formal",
            "can_download",
        ),
        "supp_failure_retracted": (
            "supplemental_failure_keeps_formal",
            "retracted",
        ),
    },
    "r5_r6_08_entry_close_order_and_in_progress_stats": {
        "expired_service_axis": (
            "expired_without_terminal_evidence",
            "axes.service",
        ),
        "retry_execution_axis": (
            "formal_retry_in_progress",
            "axes.execution",
        ),
    },
    "r5_r6_09_expired_confirmation_and_supplemental_reuse": {
        "standalone_reusable": (
            "supplemental_standalone_reuse_eligible",
            "reusable",
        ),
        "standalone_reuse_axis": (
            "supplemental_standalone_reuse_eligible",
            "axes.reuse",
        ),
    },
    "r5_r6_10_supplemental_explicit_reference_and_exact_correction": {
        "retracted_can_download": (
            "retracted_exact_version_blocked",
            "can_download",
        ),
    },
    "r5_r6_11_post_close_late_delivery_identity_and_frozen_batch": {
        "open_delivery_complete": ("open_delivery_verified_once", "complete"),
        "open_delivery_service": ("open_delivery_verified_once", "service"),
    },
}
_R5_R6_PRIMARY_EXPECTATIONS: dict[str, str] = {
    "primary_complete": "complete",
    "primary_late": "late",
    "primary_late_delivery_eligible": "late_delivery_eligible",
    "primary_formal_missing": "formal_missing",
    "primary_formal_files": "len:formal_files",
    "primary_supplements": "len:supplements",
    "primary_candidates": "len:candidates",
    "primary_group_revision": "formal_groups[0].group_revision",
    "primary_current_work_report_version": "current_work_report_version",
    "primary_historical_service": "historical_service",
    "primary_current_goal_met": "current_goal_met",
    "primary_reusable": "reusable",
    "primary_delivery_axis": "axes.delivery",
    "primary_service_axis": "axes.service",
    "primary_reuse_axis": "axes.reuse",
    "primary_execution_axis": "axes.execution",
    "primary_goal_axis": "axes.goal",
    "primary_reproduction_axis": "axes.reproduction",
}


class GenomeDeliveryContractError(ValueError):
    """Fail-closed validation error with stable reason code and field path."""

    def __init__(
        self, reason_code: str, field_path: str, detail: str = ""
    ) -> None:
        msg = f"{reason_code} at {field_path}"
        if detail:
            msg = f"{msg}: {detail}"
        super().__init__(msg)
        self.reason_code = reason_code
        self.field_path = field_path


def _fail(
    reason_code: str, field_path: str, detail: str = ""
) -> Any:
    raise GenomeDeliveryContractError(reason_code, field_path, detail)


def parse_strict_json(raw: bytes, *, field_path: str = "root") -> Any:
    """Parse UTF-8 JSON rejecting duplicate keys, NaN, and Infinity."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GenomeDeliveryContractError(
            REASON_INVALID_FORMAT, field_path, "invalid UTF-8"
        ) from exc

    def _no_dupes(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                _fail(
                    REASON_INVALID_FORMAT,
                    f"{field_path}.{key}",
                    "duplicate JSON key",
                )
            out[key] = value
        return out

    def _bad_constant(token: str) -> Any:
        _fail(REASON_INVALID_FORMAT, field_path, f"invalid constant {token}")

    try:
        return json.loads(
            text,
            object_pairs_hook=_no_dupes,
            parse_constant=_bad_constant,
        )
    except json.JSONDecodeError as exc:
        raise GenomeDeliveryContractError(
            REASON_INVALID_FORMAT, field_path, str(exc)
        ) from exc


def _reject_symlink_ancestry(path: Path, field_path: str) -> Path:
    if path.is_symlink():
        _fail(REASON_INVALID_FORMAT, field_path, "symlink not allowed")
    resolved = path.resolve()
    if resolved != path.absolute():
        # Reject paths that traverse through a symlinked parent segment.
        for ancestor in (path, *path.parents):
            if ancestor.is_symlink():
                _fail(
                    REASON_INVALID_FORMAT,
                    field_path,
                    "symlinked ancestor not allowed",
                )
    return resolved


def verify_vendored_pack(pack_dir: Path, lock_path: Path) -> dict[str, Any]:
    """Verify a vendored genome-delivery/v1 pack against an external lock."""
    if not pack_dir.exists() or not pack_dir.is_dir():
        _fail(REASON_INVALID_FORMAT, "pack", "pack directory missing")
    resolved_pack = _reject_symlink_ancestry(pack_dir, "pack")
    if not lock_path.exists() or not lock_path.is_file():
        _fail(REASON_INVALID_FORMAT, "lock", "external lock file missing")
    resolved_lock = _reject_symlink_ancestry(lock_path, "lock")
    if resolved_pack in resolved_lock.parents or resolved_lock == resolved_pack:
        _fail(
            REASON_INVALID_FORMAT,
            "lock",
            "lock file must live outside the vendored pack",
        )
    lock = parse_strict_json(resolved_lock.read_bytes(), field_path="lock")
    if not isinstance(lock, dict) or set(lock) != _LOCK_KEYS:
        _fail(REASON_INVALID_FORMAT, "lock", "invalid lock keys")
    if not isinstance(lock["repo"], str) or not lock["repo"]:
        _fail(REASON_INVALID_FORMAT, "lock.repo", "empty repo")
    if not isinstance(lock["commit"], str) or not _HEX40_RE.fullmatch(
        lock["commit"]
    ):
        _fail(REASON_INVALID_FORMAT, "lock.commit", "invalid commit sha")
    if not isinstance(lock["path"], str) or not _PACK_PATH_RE.fullmatch(
        lock["path"]
    ):
        _fail(REASON_INVALID_FORMAT, "lock.path", "invalid pack path")
    schema_version = lock["schema_version"]
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != SCHEMA_VERSION
    ):
        _fail(
            REASON_INVALID_FORMAT,
            "lock.schema_version",
            "unsupported schema_version",
        )
    if not isinstance(lock["manifest_sha256"], str) or not _HEX64_RE.fullmatch(
        lock["manifest_sha256"]
    ):
        _fail(
            REASON_INVALID_FORMAT,
            "lock.manifest_sha256",
            "invalid manifest digest",
        )
    problems = vc.check_vendored(resolved_pack)
    if problems:
        _fail(REASON_INVALID_FORMAT, "pack", "; ".join(problems))
    manifest_bytes = (resolved_pack / vc.MANIFEST_NAME).read_bytes()
    actual_manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if actual_manifest_sha != lock["manifest_sha256"]:
        _fail(
            REASON_INVALID_FORMAT,
            "lock.manifest_sha256",
            "manifest digest mismatch",
        )
    source = parse_strict_json(
        (resolved_pack / vc.SOURCE_NAME).read_bytes(), field_path="source"
    )
    if source != lock:
        _fail(
            REASON_INVALID_FORMAT,
            "lock",
            "lock does not match pack SOURCE.json",
        )
    return lock


def find_forbidden_private_fields(
    payload: Any,
    *,
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
) -> tuple[str, ...]:
    """Recursively collect forbidden transport-private keys from a payload."""
    hits: set[str] = set()
    stack: list[Any] = [payload]
    while stack:
        current = stack.pop()
        if isinstance(current, Mapping):
            for key, value in current.items():
                if isinstance(key, str) and key in forbidden:
                    hits.add(key)
                stack.append(value)
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
    return tuple(sorted(hits))


def _require_bool(obj: Mapping[str, Any], key: str, path: str) -> bool:
    val = obj.get(key)
    if not isinstance(val, bool):
        _fail(REASON_INVALID_FORMAT, f"{path}.{key}", "expected bool")
    return val


def _require_str(obj: Mapping[str, Any], key: str, path: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str):
        _fail(REASON_INVALID_FORMAT, f"{path}.{key}", "expected str")
    return val


def _validate_group(
    group: Any, *, expected_category: str, path: str
) -> Mapping[str, Any]:
    if not isinstance(group, Mapping):
        _fail(REASON_INVALID_FORMAT, path, "expected group object")
    if set(group) != _GROUP_REQUIRED_KEYS:
        _fail(REASON_INVALID_FORMAT, path, "invalid group keys")
    category = _require_str(group, "category", path)
    if category != expected_category:
        _fail(
            REASON_CONFLATION,
            f"{path}.category",
            f"expected {expected_category!r}, got {category!r}",
        )
    files = group.get("files")
    if not isinstance(files, list):
        _fail(REASON_INVALID_FORMAT, f"{path}.files", "expected list")
    for idx, entry in enumerate(files):
        if not isinstance(entry, Mapping):
            _fail(
                REASON_INVALID_FORMAT,
                f"{path}.files[{idx}]",
                "expected file object",
            )
        if entry.get("category") != expected_category:
            _fail(
                REASON_CONFLATION,
                f"{path}.files[{idx}].category",
                f"file category mismatch for {expected_category!r}",
            )
    return group


def _validate_residual_risks_list(
    raw: Any,
    path: str,
    *,
    require_three_repo_mandatory: bool,
) -> list[str]:
    if not isinstance(raw, list):
        _fail(REASON_INVALID_FORMAT, path, "expected list[str]")
    if len(raw) > _MAX_RESIDUAL_RISKS:
        _fail(
            REASON_INVALID_FORMAT,
            path,
            f"residual_risks exceeds max length {_MAX_RESIDUAL_RISKS}",
        )
    clean: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw):
        ipath = f"{path}[{idx}]"
        if (
            not isinstance(item, str)
            or not item.strip()
            or item != item.strip()
            or len(item) > _MAX_RESIDUAL_RISK_LEN
        ):
            _fail(
                REASON_INVALID_FORMAT,
                ipath,
                "expected non-empty bounded stripped str",
            )
        if item in seen:
            _fail(
                REASON_INVALID_FORMAT,
                ipath,
                f"duplicate residual risk {item!r}",
            )
        seen.add(item)
        clean.append(item)
    if require_three_repo_mandatory:
        if not clean:
            _fail(
                REASON_RELEASE_FENCE,
                path,
                "residual_risks must be non-empty under three_repo_enforced",
            )
        missing = [
            req
            for req in REQUIRED_THREE_REPO_RESIDUAL_RISKS
            if req not in seen
        ]
        if missing:
            _fail(
                REASON_RELEASE_FENCE,
                path,
                "three_repo_enforced residual_risks missing mandatory "
                "entries: " + ", ".join(missing),
            )
    return clean


def _validate_v2_view(payload: Mapping[str, Any], path: str) -> dict[str, Any]:
    keys = set(payload)
    if not _V2_REQUIRED_KEYS.issubset(keys) or not keys.issubset(
        _V2_REQUIRED_KEYS | _V2_OPTIONAL_KEYS
    ):
        _fail(REASON_INVALID_FORMAT, path, "invalid v2 delivery_view keys")
    if payload["contract_name"] != CONTRACT_NAME:
        _fail(REASON_INVALID_FORMAT, f"{path}.contract_name", "wrong name")
    if (
        isinstance(payload["contract_generation"], bool)
        or payload["contract_generation"] != SCHEMA_VERSION
    ):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.contract_generation",
            "wrong generation",
        )
    if payload["contract_version"] != CONTRACT_VERSION:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.contract_version",
            "wrong contract_version",
        )
    authorized = _require_bool(payload, "authorized", path)
    complete = _require_bool(payload, "complete", path)
    bot_ready = _require_bool(payload, "bot_ready", path)
    web_owner_readable = _require_bool(payload, "web_owner_readable", path)
    reusable = _require_bool(payload, "reusable", path)
    legacy_record = _require_bool(payload, "legacy_record", path)
    _require_bool(payload, "current_goal_met", path)
    _require_bool(payload, "late", path)
    _require_bool(payload, "retracted", path)
    _require_str(payload, "historical_service", path)
    service = _require_str(payload, "service", path)

    axes = payload.get("axes")
    if not isinstance(axes, Mapping) or set(axes) != set(_VERDICT_AXES):
        _fail(REASON_INVALID_FORMAT, f"{path}.axes", "must contain 6 axes")
    for axis_name in _VERDICT_AXES:
        _require_str(axes, axis_name, f"{path}.axes")

    repro_diff = payload.get("reproduction_diff")
    if (
        not isinstance(repro_diff, Mapping)
        or set(repro_diff) != _REPRO_DIFF_KEYS
    ):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.reproduction_diff",
            "invalid reproduction_diff keys",
        )

    for list_key in ("files", "formal_files"):
        items = payload.get(list_key)
        if not isinstance(items, list):
            _fail(REASON_INVALID_FORMAT, f"{path}.{list_key}", "expected list")
        for idx, entry in enumerate(items):
            if not isinstance(entry, Mapping):
                _fail(
                    REASON_INVALID_FORMAT,
                    f"{path}.{list_key}[{idx}]",
                    "expected file object",
                )
            if entry.get("category") != "formal":
                _fail(
                    REASON_CONFLATION,
                    f"{path}.{list_key}[{idx}].category",
                    "supplemental entry found in formal file list",
                )

    formal_groups = payload.get("formal_groups")
    supplements = payload.get("supplements")
    if not isinstance(formal_groups, list):
        _fail(REASON_INVALID_FORMAT, f"{path}.formal_groups", "expected list")
    if not isinstance(supplements, list):
        _fail(REASON_INVALID_FORMAT, f"{path}.supplements", "expected list")
    for idx, group in enumerate(formal_groups):
        _validate_group(
            group,
            expected_category="formal",
            path=f"{path}.formal_groups[{idx}]",
        )
    for idx, group in enumerate(supplements):
        _validate_group(
            group,
            expected_category="supplemental",
            path=f"{path}.supplements[{idx}]",
        )

    formal_missing = payload.get("formal_missing")
    if not isinstance(formal_missing, list) or not all(
        isinstance(item, str) for item in formal_missing
    ):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.formal_missing",
            "expected list[str]",
        )

    if bot_ready and not web_owner_readable:
        if service == "success" or axes["service"] == "success":
            _fail(
                REASON_CONFLATION,
                f"{path}.service",
                "bot_ready without web_owner_readable cannot map to success",
            )
        if complete:
            _fail(
                REASON_CONFLATION,
                f"{path}.complete",
                "bot_ready without web_owner_readable cannot be complete",
            )
    if supplements and formal_missing and complete:
        _fail(
            REASON_CONFLATION,
            f"{path}.complete",
            "supplemental group cannot satisfy formal_missing",
        )
    if legacy_record and reusable:
        _fail(
            REASON_CONFLATION,
            f"{path}.reusable",
            "legacy_record cannot be automatically reusable",
        )
    if not authorized and (
        payload["files"]
        or payload["formal_groups"]
        or payload["supplements"]
        or payload["candidates"]
        or payload["can_control"]
        or payload["can_download"]
    ):
        _fail(
            REASON_CONFLATION,
            f"{path}.authorized",
            "unauthorized view leaked files, candidates, or privileges",
        )
    if "deployment_profile" in payload:
        profile = _require_str(payload, "deployment_profile", path)
        if profile not in DEPLOYMENT_PROFILES:
            _fail(
                REASON_INVALID_FORMAT,
                f"{path}.deployment_profile",
                f"unsupported deployment_profile {profile!r}",
            )
    if "residual_risks" in payload:
        risks = _validate_residual_risks_list(
            payload["residual_risks"],
            f"{path}.residual_risks",
            require_three_repo_mandatory=False,
        )
        if not authorized and risks:
            _fail(
                REASON_CONFLATION,
                f"{path}.authorized",
                "unauthorized view leaked residual_risks",
            )
    return dict(payload)


def validate_delivery_view(
    payload: Any,
    *,
    path: str = "delivery_view",
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
) -> dict[str, Any]:
    """Validate one ``delivery_view`` payload in v2 or legacy_readonly mode."""
    if not isinstance(payload, Mapping):
        _fail(REASON_INVALID_FORMAT, path, "expected JSON object")
    leaked = find_forbidden_private_fields(payload, forbidden=forbidden)
    if leaked:
        _fail(REASON_PRIVATE_FIELD, f"{path}.{leaked[0]}", "private key leaked")
    mode = payload.get("contract_mode")
    if mode == "v2":
        return _validate_v2_view(payload, path)
    if mode == "legacy_readonly":
        if set(payload) != _LEGACY_REQUIRED_KEYS:
            _fail(
                REASON_INVALID_FORMAT,
                path,
                "invalid legacy_readonly delivery_view keys",
            )
        _require_bool(payload, "authorized", path)
        _require_bool(payload, "complete", path)
        reusable = _require_bool(payload, "reusable", path)
        if reusable:
            _fail(
                REASON_CONFLATION,
                f"{path}.reusable",
                "legacy_readonly view cannot be reusable",
            )
        return dict(payload)
    _fail(
        REASON_INVALID_FORMAT,
        f"{path}.contract_mode",
        f"unsupported contract_mode {mode!r}",
    )
    return {}  # pragma: no cover


def summarize_cutoff_snapshot(
    views: list[Mapping[str, Any]],
) -> dict[str, int]:
    """Compute frozen primary evaluation statistics over validated v2 views."""
    validated = [
        validate_delivery_view(view, path=f"views[{idx}]")
        for idx, view in enumerate(views)
    ]
    for idx, view in enumerate(validated):
        if view["contract_mode"] != "v2":
            _fail(
                REASON_INVALID_FORMAT,
                f"views[{idx}].contract_mode",
                "dual-cutoff replay requires confirmed v2 delivery views",
            )
    return {
        "total_runs": len(validated),
        "complete_runs": sum(1 for item in validated if item["complete"]),
        "service_success_runs": sum(
            1
            for item in validated
            if item["web_owner_readable"]
            and item["axes"]["service"] == "success"
        ),
        "goal_met_runs": sum(
            1 for item in validated if item["current_goal_met"]
        ),
        "reusable_runs": sum(1 for item in validated if item["reusable"]),
        "late_supplemented_runs": sum(
            1
            for item in validated
            if item["axes"]["delivery"] == "late_supplemented"
        ),
    }


def verify_dual_cutoff_replay(
    pre_cutoff: list[Mapping[str, Any]],
    post_cutoff: list[Mapping[str, Any]],
) -> dict[str, int]:
    """Verify post-cutoff late supplements never mutate frozen primary stats."""
    pre_stats = summarize_cutoff_snapshot(pre_cutoff)
    post_stats = summarize_cutoff_snapshot(post_cutoff)
    pre_ids = [str(item["run_id"]) for item in pre_cutoff]
    post_ids = [str(item["run_id"]) for item in post_cutoff]
    if pre_ids != post_ids:
        _fail(
            REASON_CUTOFF_DRIFT,
            "run_ids",
            "post-cutoff snapshot altered run identity set",
        )
    for metric in (
        "total_runs",
        "complete_runs",
        "service_success_runs",
        "goal_met_runs",
        "reusable_runs",
    ):
        if pre_stats[metric] != post_stats[metric]:
            _fail(
                REASON_CUTOFF_DRIFT,
                metric,
                f"frozen primary metric drifted: "
                f"pre={pre_stats[metric]} post={post_stats[metric]}",
            )
    if (
        post_stats["late_supplemented_runs"]
        < pre_stats["late_supplemented_runs"]
    ):
        _fail(
            REASON_CUTOFF_DRIFT,
            "late_supplemented_runs",
            "late supplement count decreased after cutoff",
        )
    return {
        "total_runs": pre_stats["total_runs"],
        "complete_runs": pre_stats["complete_runs"],
        "service_success_runs": pre_stats["service_success_runs"],
        "goal_met_runs": pre_stats["goal_met_runs"],
        "reusable_runs": pre_stats["reusable_runs"],
        "late_supplemented_runs_pre_cutoff": pre_stats[
            "late_supplemented_runs"
        ],
        "late_supplemented_runs_post_cutoff": post_stats[
            "late_supplemented_runs"
        ],
    }


def _require_non_empty_str(obj: Mapping[str, Any], key: str, path: str) -> str:
    val = _require_str(obj, key, path)
    if not val.strip():
        _fail(REASON_INVALID_FORMAT, f"{path}.{key}", "expected non-empty str")
    return val


def _require_non_neg_int(obj: Mapping[str, Any], key: str, path: str) -> int:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.{key}",
            "expected non-negative int",
        )
    return val


def _require_hex40(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _HEX40_RE.fullmatch(value):
        _fail(
            REASON_INVALID_DIGEST,
            path,
            "expected lowercase 40-char hexadecimal commit SHA",
        )
    return value


def _require_hex64(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
        _fail(
            REASON_INVALID_DIGEST,
            path,
            "expected lowercase 64-char SHA-256 hexadecimal digest",
        )
    return value


def _validate_provenance_map_key(key: Any, path: str) -> str:
    if (
        not isinstance(key, str)
        or not key.strip()
        or key != key.strip()
        or "/" in key
        or "\\" in key
        or ".." in key
        or key == "."
    ):
        _fail(REASON_INVALID_FORMAT, path, f"invalid provenance key {key!r}")
    return key


def _resolve_sha256_input(value: str | os.PathLike[str], path: str) -> str:
    if isinstance(value, os.PathLike):
        raw_path = Path(value)
        try:
            audit_common.reject_symlink_components(raw_path)
            st = raw_path.lstat()
        except (OSError, ValueError) as exc:
            raise GenomeDeliveryContractError(
                REASON_INVALID_FORMAT, path, str(exc)
            ) from exc
        if not stat.S_ISREG(st.st_mode):
            _fail(REASON_INVALID_FORMAT, path, "digest input is not a file")
        return audit_common.sha256_file(raw_path)
    return _require_hex64(value, path)


def build_candidate_freeze_digest(
    *,
    bot_commit_sha: str,
    wheel_sha256: str | os.PathLike[str],
    execution_runtime_archive_sha256: str | os.PathLike[str],
    execution_runtime_manifest_sha256: str | os.PathLike[str],
    delivery_pack_manifest_sha256: str | os.PathLike[str],
) -> dict[str, str]:
    """Build and validate a five-field candidate freeze digest block."""
    raw = {
        "bot_commit_sha": bot_commit_sha,
        "wheel_sha256": _resolve_sha256_input(
            wheel_sha256, "candidate_freeze_digest.wheel_sha256"
        ),
        "execution_runtime_archive_sha256": _resolve_sha256_input(
            execution_runtime_archive_sha256,
            "candidate_freeze_digest.execution_runtime_archive_sha256",
        ),
        "execution_runtime_manifest_sha256": _resolve_sha256_input(
            execution_runtime_manifest_sha256,
            "candidate_freeze_digest.execution_runtime_manifest_sha256",
        ),
        "delivery_pack_manifest_sha256": _resolve_sha256_input(
            delivery_pack_manifest_sha256,
            "candidate_freeze_digest.delivery_pack_manifest_sha256",
        ),
    }
    return validate_candidate_freeze_digest(raw)


def _reject_forbidden_fields(
    payload: Any,
    path: str,
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
) -> None:
    leaked = find_forbidden_private_fields(payload, forbidden=forbidden)
    if leaked:
        _fail(
            REASON_PRIVATE_FIELD,
            f"{path}.{leaked[0]}",
            "private key leaked",
        )


def validate_candidate_freeze_digest(
    digest: Any,
    *,
    path: str = "candidate_freeze_digest",
    expected_lock: Mapping[str, Any] | None = None,
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
) -> dict[str, str]:
    """Strictly validate candidate freeze commit SHA and SHA-256 digests."""
    _reject_forbidden_fields(digest, path, forbidden)
    if not isinstance(digest, Mapping):
        _fail(REASON_INVALID_FORMAT, path, "expected JSON object")
    if set(digest) != _CANDIDATE_FREEZE_DIGEST_KEYS:
        _fail(
            REASON_INVALID_FORMAT,
            path,
            "invalid candidate_freeze_digest keys",
        )
    out: dict[str, str] = {
        "bot_commit_sha": _require_hex40(
            digest["bot_commit_sha"], f"{path}.bot_commit_sha"
        )
    }
    for key in _CANDIDATE_FREEZE_SHA256_KEYS:
        out[key] = _require_hex64(digest[key], f"{path}.{key}")
    if expected_lock is not None:
        if not isinstance(expected_lock, Mapping):
            _fail(REASON_INVALID_FORMAT, "expected_lock", "expected mapping")
        lock_commit = _require_hex40(
            expected_lock.get("commit"), "expected_lock.commit"
        )
        lock_manifest = _require_hex64(
            expected_lock.get("manifest_sha256"),
            "expected_lock.manifest_sha256",
        )
        if out["bot_commit_sha"] != lock_commit:
            _fail(
                REASON_INVALID_DIGEST,
                f"{path}.bot_commit_sha",
                "bot_commit_sha does not match expected lock commit",
            )
        if out["delivery_pack_manifest_sha256"] != lock_manifest:
            _fail(
                REASON_INVALID_DIGEST,
                f"{path}.delivery_pack_manifest_sha256",
                "delivery_pack_manifest_sha256 does not match expected lock",
            )
    return out


def build_release_fence(
    *,
    deployment_profile: str | None = None,
    a20_status: str = "unverified",
    platform_enforcement: str = "unverified",
    release_owner_signoff: str = "pending_signoff",
    release_allowed: bool = False,
) -> dict[str, Any]:
    """Build a conservative fail-closed full_hard_isolated release fence."""
    fence: dict[str, Any] = {
        "a20_status": a20_status,
        "platform_enforcement": platform_enforcement,
        "release_owner_signoff": release_owner_signoff,
        "release_allowed": release_allowed,
    }
    if deployment_profile is not None:
        fence["deployment_profile"] = deployment_profile
    return validate_release_fence(fence)


def build_three_repo_release_fence(
    *,
    empirical_probe_digest: str | os.PathLike[str],
    a20_hard_isolation_status: str = "unverified",
    a20_three_repo_delivery_status: str = "unverified",
    platform_enforcement: str = PLATFORM_ENFORCEMENT_EMPIRICAL_PARTIAL,
    residual_risks: list[str] | tuple[str, ...] = (
        DEFAULT_THREE_REPO_RESIDUAL_RISKS
    ),
    residual_risks_acknowledged: bool = False,
    web_consumer_signoff: str = "pending_signoff",
    manuscript_consumer_signoff: str = "pending_signoff",
    release_owner_signoff: str = "pending_signoff",
    full_hard_isolated_release_allowed: bool = False,
    three_repo_release_allowed: bool = False,
    expected_empirical_probe_digest: str | None = None,
) -> dict[str, Any]:
    """Build a fail-closed three_repo_enforced release fence record."""
    risks_list: Any = (
        list(residual_risks)
        if isinstance(residual_risks, tuple)
        else residual_risks
    )
    resolved_probe = _resolve_sha256_input(
        empirical_probe_digest,
        "release_fence.empirical_probe_digest",
    )
    return validate_release_fence(
        {
            "deployment_profile": DEPLOYMENT_PROFILE_THREE_REPO_ENFORCED,
            "a20_hard_isolation_status": a20_hard_isolation_status,
            "a20_three_repo_delivery_status": a20_three_repo_delivery_status,
            "platform_enforcement": platform_enforcement,
            "empirical_probe_digest": resolved_probe,
            "residual_risks": risks_list,
            "residual_risks_acknowledged": residual_risks_acknowledged,
            "web_consumer_signoff": web_consumer_signoff,
            "manuscript_consumer_signoff": manuscript_consumer_signoff,
            "release_owner_signoff": release_owner_signoff,
            "full_hard_isolated_release_allowed": (
                full_hard_isolated_release_allowed
            ),
            "three_repo_release_allowed": three_repo_release_allowed,
        },
        expected_empirical_probe_digest=expected_empirical_probe_digest,
    )


def _validate_full_hard_isolated_release_fence(
    fence: Mapping[str, Any],
    *,
    path: str,
    explicit_profile: bool,
    expected_empirical_probe_digest: str | None,
) -> dict[str, Any]:
    expected_keys = (
        _FULL_HARD_ISOLATED_FENCE_KEYS
        if explicit_profile
        else _RELEASE_FENCE_KEYS
    )
    if set(fence) != expected_keys:
        _fail(REASON_INVALID_FORMAT, path, "invalid release_fence keys")
    a20_status = _require_str(fence, "a20_status", path)
    if a20_status not in VERIFICATION_STATUSES:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.a20_status",
            f"unsupported a20_status {a20_status!r}",
        )
    platform_enforcement = _require_str(fence, "platform_enforcement", path)
    if platform_enforcement == PLATFORM_ENFORCEMENT_EMPIRICAL_PARTIAL:
        _fail(
            REASON_RELEASE_FENCE,
            f"{path}.platform_enforcement",
            "empirically_probed_partial cannot satisfy full_hard_isolated",
        )
    if platform_enforcement not in VERIFICATION_STATUSES:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.platform_enforcement",
            f"unsupported platform_enforcement {platform_enforcement!r}",
        )
    release_owner_signoff = _require_str(fence, "release_owner_signoff", path)
    if release_owner_signoff not in SIGNOFF_STATUSES:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.release_owner_signoff",
            f"unsupported release_owner_signoff {release_owner_signoff!r}",
        )
    release_allowed = _require_bool(fence, "release_allowed", path)
    if expected_empirical_probe_digest is not None:
        _require_hex64(
            expected_empirical_probe_digest,
            "expected_empirical_probe_digest",
        )
        _fail(
            REASON_RELEASE_FENCE,
            f"{path}.deployment_profile",
            "expected_empirical_probe_digest requires three_repo_enforced",
        )
    blocking: list[str] = []
    if a20_status != "verified":
        blocking.append(f"a20_status={a20_status!r}")
    if platform_enforcement != "verified":
        blocking.append(f"platform_enforcement={platform_enforcement!r}")
    if release_owner_signoff != "signed":
        blocking.append(f"release_owner_signoff={release_owner_signoff!r}")
    if release_allowed and blocking:
        _fail(
            REASON_RELEASE_FENCE,
            f"{path}.release_allowed",
            "release_allowed=True rejected while gates remain unsatisfied: "
            + ", ".join(blocking),
        )
    result: dict[str, Any] = {
        "a20_status": a20_status,
        "platform_enforcement": platform_enforcement,
        "release_owner_signoff": release_owner_signoff,
        "release_allowed": release_allowed,
    }
    if explicit_profile:
        result["deployment_profile"] = DEPLOYMENT_PROFILE_FULL_HARD_ISOLATED
    return result


def _validate_three_repo_release_fence(
    fence: Mapping[str, Any],
    *,
    path: str,
    expected_empirical_probe_digest: str | None,
) -> dict[str, Any]:
    if set(fence) != _THREE_REPO_RELEASE_FENCE_KEYS:
        _fail(
            REASON_INVALID_FORMAT,
            path,
            "invalid three_repo_enforced release_fence keys",
        )
    a20_hard = _require_str(fence, "a20_hard_isolation_status", path)
    if a20_hard not in VERIFICATION_STATUSES:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.a20_hard_isolation_status",
            f"unsupported a20_hard_isolation_status {a20_hard!r}",
        )
    if a20_hard != "unverified":
        _fail(
            REASON_RELEASE_FENCE,
            f"{path}.a20_hard_isolation_status",
            "three_repo_enforced requires "
            "a20_hard_isolation_status='unverified' "
            "(hard isolation cannot be falsified)",
        )
    full_allowed = _require_bool(
        fence, "full_hard_isolated_release_allowed", path
    )
    if full_allowed:
        _fail(
            REASON_RELEASE_FENCE,
            f"{path}.full_hard_isolated_release_allowed",
            "full_hard_isolated_release_allowed must be False under "
            "three_repo_enforced",
        )
    platform_enforcement = _require_str(fence, "platform_enforcement", path)
    if platform_enforcement in VERIFICATION_STATUSES:
        _fail(
            REASON_RELEASE_FENCE,
            f"{path}.platform_enforcement",
            "three_repo_enforced requires "
            f"platform_enforcement={PLATFORM_ENFORCEMENT_EMPIRICAL_PARTIAL!r},"
            f" got {platform_enforcement!r}",
        )
    if platform_enforcement != PLATFORM_ENFORCEMENT_EMPIRICAL_PARTIAL:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.platform_enforcement",
            f"unsupported platform_enforcement {platform_enforcement!r}",
        )
    empirical_probe_digest = _require_hex64(
        fence.get("empirical_probe_digest"),
        f"{path}.empirical_probe_digest",
    )
    if expected_empirical_probe_digest is not None:
        pinned_probe = _require_hex64(
            expected_empirical_probe_digest,
            "expected_empirical_probe_digest",
        )
        if empirical_probe_digest != pinned_probe:
            _fail(
                REASON_INVALID_DIGEST,
                f"{path}.empirical_probe_digest",
                "empirical_probe_digest does not match expected probe digest",
            )
    residual_risks = _validate_residual_risks_list(
        fence.get("residual_risks"),
        f"{path}.residual_risks",
        require_three_repo_mandatory=True,
    )
    residual_risks_acknowledged = _require_bool(
        fence, "residual_risks_acknowledged", path
    )
    a20_three_repo = _require_str(
        fence, "a20_three_repo_delivery_status", path
    )
    if a20_three_repo not in THREE_REPO_DELIVERY_STATUSES:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.a20_three_repo_delivery_status",
            f"unsupported a20_three_repo_delivery_status {a20_three_repo!r}",
        )
    web_signoff = _require_str(fence, "web_consumer_signoff", path)
    if web_signoff not in SIGNOFF_STATUSES:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.web_consumer_signoff",
            f"unsupported web_consumer_signoff {web_signoff!r}",
        )
    ms_signoff = _require_str(fence, "manuscript_consumer_signoff", path)
    if ms_signoff not in SIGNOFF_STATUSES:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.manuscript_consumer_signoff",
            f"unsupported manuscript_consumer_signoff {ms_signoff!r}",
        )
    owner_signoff = _require_str(fence, "release_owner_signoff", path)
    if owner_signoff not in SIGNOFF_STATUSES:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.release_owner_signoff",
            f"unsupported release_owner_signoff {owner_signoff!r}",
        )
    three_repo_allowed = _require_bool(
        fence, "three_repo_release_allowed", path
    )
    blocking: list[str] = []
    if a20_three_repo != "verified":
        blocking.append(f"a20_three_repo_delivery_status={a20_three_repo!r}")
    if not residual_risks_acknowledged:
        blocking.append("residual_risks_acknowledged=False")
    if web_signoff != "signed":
        blocking.append(f"web_consumer_signoff={web_signoff!r}")
    if ms_signoff != "signed":
        blocking.append(f"manuscript_consumer_signoff={ms_signoff!r}")
    if owner_signoff != "signed":
        blocking.append(f"release_owner_signoff={owner_signoff!r}")
    if three_repo_allowed and blocking:
        _fail(
            REASON_RELEASE_FENCE,
            f"{path}.three_repo_release_allowed",
            "three_repo_release_allowed=True rejected while gates remain "
            "unsatisfied: " + ", ".join(blocking),
        )
    return {
        "deployment_profile": DEPLOYMENT_PROFILE_THREE_REPO_ENFORCED,
        "a20_hard_isolation_status": a20_hard,
        "a20_three_repo_delivery_status": a20_three_repo,
        "platform_enforcement": platform_enforcement,
        "empirical_probe_digest": empirical_probe_digest,
        "residual_risks": residual_risks,
        "residual_risks_acknowledged": residual_risks_acknowledged,
        "web_consumer_signoff": web_signoff,
        "manuscript_consumer_signoff": ms_signoff,
        "release_owner_signoff": owner_signoff,
        "full_hard_isolated_release_allowed": full_allowed,
        "three_repo_release_allowed": three_repo_allowed,
    }


def validate_release_fence(
    fence: Any,
    *,
    path: str = "release_fence",
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
    expected_empirical_probe_digest: str | None = None,
) -> dict[str, Any]:
    """Validate dual-profile fail-closed release_fence invariants."""
    _reject_forbidden_fields(fence, path, forbidden)
    if not isinstance(fence, Mapping):
        _fail(REASON_INVALID_FORMAT, path, "expected JSON object")
    if "deployment_profile" not in fence:
        return _validate_full_hard_isolated_release_fence(
            fence,
            path=path,
            explicit_profile=False,
            expected_empirical_probe_digest=expected_empirical_probe_digest,
        )
    profile = _require_str(fence, "deployment_profile", path)
    if profile == DEPLOYMENT_PROFILE_FULL_HARD_ISOLATED:
        return _validate_full_hard_isolated_release_fence(
            fence,
            path=path,
            explicit_profile=True,
            expected_empirical_probe_digest=expected_empirical_probe_digest,
        )
    if profile == DEPLOYMENT_PROFILE_THREE_REPO_ENFORCED:
        return _validate_three_repo_release_fence(
            fence,
            path=path,
            expected_empirical_probe_digest=expected_empirical_probe_digest,
        )
    _fail(
        REASON_INVALID_FORMAT,
        f"{path}.deployment_profile",
        f"unsupported deployment_profile {profile!r}",
    )
    return {}  # pragma: no cover


def validate_delivery_pack_deployment_profiles(
    delivery_doc: Any,
    *,
    path: str = "delivery.deployment_profiles",
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
    expected_empirical_probe_digest: str | None = None,
    expected_live_acceptance_digest: str | None = None,
) -> dict[str, Any]:
    """Validate the dual-profile ``deployment_profiles`` contract block."""
    _reject_forbidden_fields(delivery_doc, path, forbidden)
    if not isinstance(delivery_doc, Mapping):
        _fail(REASON_INVALID_FORMAT, path, "expected delivery.json object")
    profiles = delivery_doc.get("deployment_profiles")
    if (
        not isinstance(profiles, Mapping)
        or set(profiles) != _DELIVERY_PROFILES_TOP_KEYS
    ):
        _fail(REASON_INVALID_FORMAT, path, "invalid deployment_profiles keys")
    if profiles["default_profile"] != "legacy":
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.default_profile",
            "default_profile must remain 'legacy'",
        )
    supported = profiles.get("supported_profiles")
    if supported != [
        "legacy",
        DEPLOYMENT_PROFILE_THREE_REPO_ENFORCED,
        DEPLOYMENT_PROFILE_FULL_HARD_ISOLATED,
    ]:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.supported_profiles",
            "unexpected supported_profiles sequence",
        )

    full_cfg = profiles.get("full_hard_isolated")
    fpath = f"{path}.full_hard_isolated"
    if (
        not isinstance(full_cfg, Mapping)
        or set(full_cfg) != _DELIVERY_FULL_PROFILE_KEYS
    ):
        _fail(REASON_INVALID_FORMAT, fpath, "invalid full_hard_isolated keys")
    full_a20 = _require_str(full_cfg, "a20_hard_isolation_status", fpath)
    if full_a20 not in VERIFICATION_STATUSES:
        _fail(
            REASON_INVALID_FORMAT,
            f"{fpath}.a20_hard_isolation_status",
            f"unsupported status {full_a20!r}",
        )
    full_plat = _require_str(full_cfg, "platform_enforcement", fpath)
    if full_plat == PLATFORM_ENFORCEMENT_EMPIRICAL_PARTIAL:
        _fail(
            REASON_RELEASE_FENCE,
            f"{fpath}.platform_enforcement",
            "empirically_probed_partial cannot satisfy full_hard_isolated",
        )
    if full_plat not in VERIFICATION_STATUSES:
        _fail(
            REASON_INVALID_FORMAT,
            f"{fpath}.platform_enforcement",
            f"unsupported platform_enforcement {full_plat!r}",
        )
    full_rel = _require_bool(
        full_cfg, "full_hard_isolated_release_allowed", fpath
    )
    if full_rel and (full_a20 != "verified" or full_plat != "verified"):
        _fail(
            REASON_RELEASE_FENCE,
            f"{fpath}.full_hard_isolated_release_allowed",
            "full_hard_isolated_release_allowed=True rejected while "
            "hard isolation or platform enforcement is unverified",
        )
    full_reqs = full_cfg.get("requires_signoffs")
    if not isinstance(full_reqs, list) or not full_reqs or not all(
        isinstance(item, str) and item.strip() for item in full_reqs
    ):
        _fail(
            REASON_INVALID_FORMAT,
            f"{fpath}.requires_signoffs",
            "expected non-empty list[str]",
        )

    tr_cfg = profiles.get("three_repo_enforced")
    tpath = f"{path}.three_repo_enforced"
    if not isinstance(tr_cfg, Mapping):
        _fail(
            REASON_INVALID_FORMAT,
            tpath,
            "invalid three_repo_enforced keys",
        )
    tr_keys = set(tr_cfg)
    if not _DELIVERY_THREE_REPO_PROFILE_KEYS.issubset(
        tr_keys
    ) or not tr_keys.issubset(
        _DELIVERY_THREE_REPO_PROFILE_KEYS
        | _DELIVERY_THREE_REPO_PROFILE_OPTIONAL_KEYS
    ):
        _fail(
            REASON_INVALID_FORMAT,
            tpath,
            "invalid three_repo_enforced keys",
        )
    top_signoffs = delivery_doc.get("sign_off_status")
    if not isinstance(top_signoffs, Mapping):
        _fail(
            REASON_INVALID_FORMAT,
            "delivery.sign_off_status",
            "expected sign_off_status mapping",
        )
    if full_rel and top_signoffs.get("release_owner") != "signed":
        _fail(
            REASON_RELEASE_FENCE,
            f"{fpath}.full_hard_isolated_release_allowed",
            "full_hard_isolated_release_allowed=True requires top-level "
            "release_owner='signed'",
        )
    if "sign_off_status" in tr_cfg:
        tr_signoffs = tr_cfg["sign_off_status"]
        if (
            not isinstance(tr_signoffs, Mapping)
            or set(tr_signoffs) != _THREE_REPO_SIGNOFF_KEYS
        ):
            _fail(
                REASON_INVALID_FORMAT,
                f"{tpath}.sign_off_status",
                "invalid three_repo_enforced sign_off_status keys",
            )
    else:
        tr_signoffs = top_signoffs
    validate_release_fence(
        {
            "deployment_profile": DEPLOYMENT_PROFILE_THREE_REPO_ENFORCED,
            "a20_hard_isolation_status": tr_cfg["a20_hard_isolation_status"],
            "a20_three_repo_delivery_status": tr_cfg[
                "a20_three_repo_delivery_status"
            ],
            "platform_enforcement": tr_cfg["platform_enforcement"],
            "empirical_probe_digest": tr_cfg["empirical_probe_digest"],
            "residual_risks": tr_cfg["residual_risks"],
            "residual_risks_acknowledged": tr_cfg[
                "residual_risks_acknowledged"
            ],
            "web_consumer_signoff": tr_signoffs.get("web_consumer"),
            "manuscript_consumer_signoff": tr_signoffs.get(
                "manuscript_consumer"
            ),
            "release_owner_signoff": tr_signoffs.get("release_owner"),
            "full_hard_isolated_release_allowed": tr_cfg[
                "full_hard_isolated_release_allowed"
            ],
            "three_repo_release_allowed": tr_cfg["three_repo_release_allowed"],
        },
        path=tpath,
        forbidden=forbidden,
        expected_empirical_probe_digest=expected_empirical_probe_digest,
    )
    live_digest: str | None = None
    if "live_acceptance_digest" in tr_cfg:
        live_digest = _require_hex64(
            tr_cfg["live_acceptance_digest"],
            f"{tpath}.live_acceptance_digest",
        )
    if expected_live_acceptance_digest is not None:
        pinned_live = _require_hex64(
            expected_live_acceptance_digest,
            "expected_live_acceptance_digest",
        )
        if live_digest != pinned_live:
            _fail(
                REASON_INVALID_DIGEST,
                f"{tpath}.live_acceptance_digest",
                "live_acceptance_digest does not match expected digest",
            )
    if (
        tr_cfg["three_repo_release_allowed"]
        or tr_cfg["a20_three_repo_delivery_status"] == "verified"
    ) and live_digest is None:
        _fail(
            REASON_RELEASE_FENCE,
            f"{tpath}.live_acceptance_digest",
            "verified/released three_repo_enforced profile requires "
            "64-hex live_acceptance_digest",
        )
    if tr_cfg["continuation_strategy"] != "fresh_start_artifact_seeded":
        _fail(
            REASON_INVALID_FORMAT,
            f"{tpath}.continuation_strategy",
            "expected 'fresh_start_artifact_seeded'",
        )
    if tr_cfg["analysis_time_unit"] != "minutes":
        _fail(
            REASON_INVALID_FORMAT,
            f"{tpath}.analysis_time_unit",
            "expected 'minutes'",
        )
    stop_min = _require_non_neg_int(tr_cfg, "stop_reserve_seconds_min", tpath)
    if stop_min < 60:
        _fail(
            REASON_RELEASE_FENCE,
            f"{tpath}.stop_reserve_seconds_min",
            "stop_reserve_seconds_min must be at least 60",
        )
    tr_reqs = tr_cfg.get("requires_signoffs")
    if tr_reqs != [
        "web_consumer",
        "manuscript_consumer",
        "release_owner",
    ]:
        _fail(
            REASON_INVALID_FORMAT,
            f"{tpath}.requires_signoffs",
            "expected web_consumer, manuscript_consumer, release_owner",
        )
    return {
        "default_profile": "legacy",
        "supported_profiles": list(supported),
        "full_hard_isolated": dict(full_cfg),
        "three_repo_enforced": dict(tr_cfg),
    }


def _validate_group_prov_entry(
    entry: Any, *, expected_category: str, path: str
) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        _fail(REASON_INVALID_FORMAT, path, "expected group provenance object")
    if set(entry) != _GROUP_PROV_ENTRY_KEYS:
        _fail(REASON_INVALID_FORMAT, path, "invalid group provenance keys")
    run_id = _require_non_empty_str(entry, "run_id", path)
    group_id = _require_non_empty_str(entry, "group_id", path)
    category = _require_str(entry, "category", path)
    if category != expected_category:
        _fail(
            REASON_CONFLATION,
            f"{path}.category",
            f"expected {expected_category!r}, got {category!r}",
        )
    source_execution_id = _require_non_empty_str(
        entry, "source_execution_id", path
    )
    source_attempt_seq = _require_non_neg_int(
        entry, "source_attempt_seq", path
    )
    group_revision = _require_non_neg_int(entry, "group_revision", path)
    delivered_late = _require_bool(entry, "delivered_late", path)
    linked_late = _require_bool(entry, "linked_late", path)
    if expected_category == "formal" and linked_late:
        _fail(
            REASON_CONFLATION,
            f"{path}.linked_late",
            "formal group cannot be linked_late",
        )
    file_count = _require_non_neg_int(entry, "file_count", path)
    file_digests = entry.get("file_digests")
    if not isinstance(file_digests, list):
        _fail(REASON_INVALID_FORMAT, f"{path}.file_digests", "expected list")
    if len(file_digests) != file_count:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.file_count",
            "file_count does not match file_digests length",
        )
    validated_files: list[dict[str, Any]] = []
    for idx, fobj in enumerate(file_digests):
        fpath = f"{path}.file_digests[{idx}]"
        if not isinstance(fobj, Mapping):
            _fail(REASON_INVALID_FORMAT, fpath, "expected file digest object")
        if set(fobj) != _FILE_DIGEST_ENTRY_KEYS:
            _fail(REASON_INVALID_FORMAT, fpath, "invalid file digest keys")
        f_cat = _require_str(fobj, "category", fpath)
        if f_cat != expected_category:
            _fail(
                REASON_CONFLATION,
                f"{fpath}.category",
                f"expected {expected_category!r}, got {f_cat!r}",
            )
        validated_files.append(
            {
                "file_id": _require_non_empty_str(fobj, "file_id", fpath),
                "item": _require_non_empty_str(fobj, "item", fpath),
                "category": f_cat,
                "content_digest": _require_hex64(
                    fobj.get("content_digest"), f"{fpath}.content_digest"
                ),
                "delivered_late": _require_bool(
                    fobj, "delivered_late", fpath
                ),
            }
        )
    return {
        "run_id": run_id,
        "group_id": group_id,
        "category": category,
        "source_execution_id": source_execution_id,
        "source_attempt_seq": source_attempt_seq,
        "group_revision": group_revision,
        "delivered_late": delivered_late,
        "linked_late": linked_late,
        "file_count": file_count,
        "file_digests": validated_files,
    }


def validate_group_provenance(
    group_provenance: Any,
    *,
    path: str = "group_provenance",
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
) -> dict[str, Any]:
    """Validate strictly separated formal and supplemental group provenance."""
    _reject_forbidden_fields(group_provenance, path, forbidden)
    if not isinstance(group_provenance, Mapping):
        _fail(REASON_INVALID_FORMAT, path, "expected JSON object")
    if set(group_provenance) != _GROUP_PROV_KEYS:
        _fail(REASON_INVALID_FORMAT, path, "invalid group_provenance keys")
    formal_raw = group_provenance.get("formal_groups")
    supp_raw = group_provenance.get("supplemental_groups")
    if not isinstance(formal_raw, list):
        _fail(REASON_INVALID_FORMAT, f"{path}.formal_groups", "expected list")
    if not isinstance(supp_raw, list):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.supplemental_groups",
            "expected list",
        )
    formal_groups = [
        _validate_group_prov_entry(
            item,
            expected_category="formal",
            path=f"{path}.formal_groups[{idx}]",
        )
        for idx, item in enumerate(formal_raw)
    ]
    supplemental_groups = [
        _validate_group_prov_entry(
            item,
            expected_category="supplemental",
            path=f"{path}.supplemental_groups[{idx}]",
        )
        for idx, item in enumerate(supp_raw)
    ]
    formal_pairs: set[tuple[str, str]] = set()
    formal_file_pairs: set[tuple[str, str]] = set()
    for idx, entry in enumerate(formal_groups):
        pair = (entry["run_id"], entry["group_id"])
        if pair in formal_pairs:
            _fail(
                REASON_CONFLATION,
                f"{path}.formal_groups[{idx}].group_id",
                f"duplicate formal group {pair}",
            )
        formal_pairs.add(pair)
        for fobj in entry["file_digests"]:
            formal_file_pairs.add((entry["run_id"], fobj["file_id"]))
    supp_pairs: set[tuple[str, str]] = set()
    for idx, entry in enumerate(supplemental_groups):
        pair = (entry["run_id"], entry["group_id"])
        if pair in formal_pairs:
            _fail(
                REASON_CONFLATION,
                f"{path}.supplemental_groups[{idx}].group_id",
                f"group appears in both formal and supplemental sets: {pair}",
            )
        if pair in supp_pairs:
            _fail(
                REASON_CONFLATION,
                f"{path}.supplemental_groups[{idx}].group_id",
                f"duplicate supplemental group {pair}",
            )
        supp_pairs.add(pair)
        for fidx, fobj in enumerate(entry["file_digests"]):
            fpair = (entry["run_id"], fobj["file_id"])
            if fpair in formal_file_pairs:
                _fail(
                    REASON_CONFLATION,
                    f"{path}.supplemental_groups[{idx}].file_digests[{fidx}]",
                    f"file appears in both formal and supplemental: {fpair}",
                )

    formal_group_count = _require_non_neg_int(
        group_provenance, "formal_group_count", path
    )
    if formal_group_count != len(formal_groups):
        _fail(
            REASON_CONFLATION,
            f"{path}.formal_group_count",
            "formal_group_count mismatches formal_groups length",
        )
    formal_group_ids = group_provenance.get("formal_group_ids")
    if not isinstance(formal_group_ids, list) or not all(
        isinstance(item, str) for item in formal_group_ids
    ):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.formal_group_ids",
            "expected list[str]",
        )
    if formal_group_ids != [g["group_id"] for g in formal_groups]:
        _fail(
            REASON_CONFLATION,
            f"{path}.formal_group_ids",
            "formal_group_ids mismatches formal_groups entries",
        )
    formal_file_count = _require_non_neg_int(
        group_provenance, "formal_file_count", path
    )
    if formal_file_count != sum(g["file_count"] for g in formal_groups):
        _fail(
            REASON_CONFLATION,
            f"{path}.formal_file_count",
            "formal_file_count mismatches formal_groups file counts",
        )

    supp_group_count = _require_non_neg_int(
        group_provenance, "supplemental_group_count", path
    )
    if supp_group_count != len(supplemental_groups):
        _fail(
            REASON_CONFLATION,
            f"{path}.supplemental_group_count",
            "supplemental_group_count mismatches supplemental_groups length",
        )
    supp_group_ids = group_provenance.get("supplemental_group_ids")
    if not isinstance(supp_group_ids, list) or not all(
        isinstance(item, str) for item in supp_group_ids
    ):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.supplemental_group_ids",
            "expected list[str]",
        )
    if supp_group_ids != [g["group_id"] for g in supplemental_groups]:
        _fail(
            REASON_CONFLATION,
            f"{path}.supplemental_group_ids",
            "supplemental_group_ids mismatches supplemental_groups entries",
        )
    supp_file_count = _require_non_neg_int(
        group_provenance, "supplemental_file_count", path
    )
    if supp_file_count != sum(g["file_count"] for g in supplemental_groups):
        _fail(
            REASON_CONFLATION,
            f"{path}.supplemental_file_count",
            "supplemental_file_count mismatches supplemental file counts",
        )
    late_supp_count = _require_non_neg_int(
        group_provenance, "late_supplemental_group_count", path
    )
    expected_late_supp = sum(
        1
        for g in supplemental_groups
        if g["delivered_late"] or g["linked_late"]
    )
    if late_supp_count != expected_late_supp:
        _fail(
            REASON_CONFLATION,
            f"{path}.late_supplemental_group_count",
            "late_supplemental_group_count mismatches late flags",
        )

    missing_raw = group_provenance.get("formal_missing_by_run")
    if not isinstance(missing_raw, Mapping):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.formal_missing_by_run",
            "expected mapping",
        )
    missing_by_run: dict[str, list[str]] = {}
    for run_id, items in missing_raw.items():
        if not isinstance(run_id, str) or not run_id.strip():
            _fail(
                REASON_INVALID_FORMAT,
                f"{path}.formal_missing_by_run",
                "expected non-empty run_id keys",
            )
        if not isinstance(items, list) or not all(
            isinstance(item, str) for item in items
        ):
            _fail(
                REASON_INVALID_FORMAT,
                f"{path}.formal_missing_by_run.{run_id}",
                "expected list[str]",
            )
        missing_by_run[run_id] = list(items)

    return {
        "formal_group_count": formal_group_count,
        "formal_group_ids": list(formal_group_ids),
        "formal_file_count": formal_file_count,
        "formal_missing_by_run": missing_by_run,
        "formal_groups": formal_groups,
        "supplemental_group_count": supp_group_count,
        "supplemental_group_ids": list(supp_group_ids),
        "supplemental_file_count": supp_file_count,
        "late_supplemental_group_count": late_supp_count,
        "supplemental_groups": supplemental_groups,
    }


def _validate_repro_diff_obj(entry: Any, path: str) -> dict[str, Any]:
    if not isinstance(entry, Mapping) or set(entry) != _REPRO_DIFF_KEYS:
        _fail(REASON_INVALID_FORMAT, path, "invalid reproduction_diff keys")
    out: dict[str, Any] = {}
    for list_key in ("promised_items", "provided_items", "missing_items"):
        items = entry.get(list_key)
        if not isinstance(items, list) or not all(
            isinstance(item, str) for item in items
        ):
            _fail(
                REASON_INVALID_FORMAT,
                f"{path}.{list_key}",
                "expected list[str]",
            )
        out[list_key] = list(items)
    substitutions = entry.get("substitutions")
    if not isinstance(substitutions, list):
        _fail(
            REASON_INVALID_FORMAT, f"{path}.substitutions", "expected list"
        )
    out["substitutions"] = list(substitutions)
    incomplete = _require_bool(entry, "incomplete", path)
    if out["missing_items"] and not incomplete:
        _fail(
            REASON_CONFLATION,
            f"{path}.incomplete",
            "missing reproduction items cannot be marked incomplete=False",
        )
    out["incomplete"] = incomplete
    return out


def validate_reproduction_diff_summary(
    summary: Any,
    *,
    path: str = "reproduction_diff",
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
) -> dict[str, Any]:
    """Validate batch reproduction_diff summary and per-run records."""
    _reject_forbidden_fields(summary, path, forbidden)
    if not isinstance(summary, Mapping) or set(summary) != _REPRO_SUMMARY_KEYS:
        _fail(REASON_INVALID_FORMAT, path, "invalid reproduction_diff keys")
    by_run_raw = summary.get("by_run")
    if not isinstance(by_run_raw, Mapping):
        _fail(REASON_INVALID_FORMAT, f"{path}.by_run", "expected mapping")
    by_run: dict[str, dict[str, Any]] = {}
    for run_id, entry in by_run_raw.items():
        if not isinstance(run_id, str) or not run_id.strip():
            _fail(
                REASON_INVALID_FORMAT,
                f"{path}.by_run",
                "expected non-empty run_id keys",
            )
        by_run[run_id] = _validate_repro_diff_obj(
            entry, f"{path}.by_run.{run_id}"
        )
    total_runs = _require_non_neg_int(summary, "total_runs", path)
    incomplete_runs = _require_non_neg_int(summary, "incomplete_runs", path)
    missing_runs = _require_non_neg_int(
        summary, "runs_with_missing_items", path
    )
    sub_runs = _require_non_neg_int(summary, "runs_with_substitutions", path)
    if total_runs != len(by_run):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.total_runs",
            "total_runs mismatches by_run length",
        )
    if incomplete_runs != sum(
        1 for item in by_run.values() if item["incomplete"]
    ):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.incomplete_runs",
            "incomplete_runs mismatches by_run records",
        )
    if missing_runs != sum(
        1 for item in by_run.values() if item["missing_items"]
    ):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.runs_with_missing_items",
            "runs_with_missing_items mismatches by_run records",
        )
    if sub_runs != sum(
        1 for item in by_run.values() if item["substitutions"]
    ):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.runs_with_substitutions",
            "runs_with_substitutions mismatches by_run records",
        )
    return {
        "total_runs": total_runs,
        "incomplete_runs": incomplete_runs,
        "runs_with_missing_items": missing_runs,
        "runs_with_substitutions": sub_runs,
        "by_run": by_run,
    }


def validate_verdict_axes_summary(
    summary: Any,
    *,
    path: str = "verdict_axes_summary",
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
) -> dict[str, Any]:
    """Validate 6 independent verdict axes summary and per-run invariants."""
    _reject_forbidden_fields(summary, path, forbidden)
    if not isinstance(summary, Mapping) or set(summary) != _AXES_SUMMARY_KEYS:
        _fail(
            REASON_INVALID_FORMAT, path, "invalid verdict_axes_summary keys"
        )
    total_runs = _require_non_neg_int(summary, "total_runs", path)
    axes_raw = summary.get("axes")
    if not isinstance(axes_raw, Mapping) or set(axes_raw) != set(
        _VERDICT_AXES
    ):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.axes",
            "axes must contain all 6 independent verdict axes",
        )
    axes_counts: dict[str, dict[str, int]] = {}
    for axis_name in _VERDICT_AXES:
        hist = axes_raw[axis_name]
        apath = f"{path}.axes.{axis_name}"
        if not isinstance(hist, Mapping):
            _fail(REASON_INVALID_FORMAT, apath, "expected axis count mapping")
        clean_hist: dict[str, int] = {}
        for label, count in hist.items():
            if not isinstance(label, str) or not label.strip():
                _fail(REASON_INVALID_FORMAT, apath, "expected non-empty label")
            if isinstance(count, bool) or not isinstance(count, int):
                _fail(
                    REASON_INVALID_FORMAT,
                    f"{apath}.{label}",
                    "expected positive int count",
                )
            if count <= 0:
                _fail(
                    REASON_INVALID_FORMAT,
                    f"{apath}.{label}",
                    "axis count must be positive",
                )
            clean_hist[label] = count
        if sum(clean_hist.values()) != total_runs:
            _fail(
                REASON_CONFLATION,
                apath,
                "axis count sum mismatches total_runs",
            )
        axes_counts[axis_name] = clean_hist

    by_run_raw = summary.get("by_run")
    if not isinstance(by_run_raw, Mapping):
        _fail(REASON_INVALID_FORMAT, f"{path}.by_run", "expected mapping")
    if len(by_run_raw) != total_runs:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.total_runs",
            "total_runs mismatches by_run length",
        )
    computed_axes: dict[str, dict[str, int]] = {
        axis_name: {} for axis_name in _VERDICT_AXES
    }
    by_run: dict[str, dict[str, Any]] = {}
    for run_id, entry in by_run_raw.items():
        if not isinstance(run_id, str) or not run_id.strip():
            _fail(
                REASON_INVALID_FORMAT,
                f"{path}.by_run",
                "expected non-empty run_id keys",
            )
        rpath = f"{path}.by_run.{run_id}"
        if (
            not isinstance(entry, Mapping)
            or set(entry) != _AXES_RUN_ENTRY_KEYS
        ):
            _fail(REASON_INVALID_FORMAT, rpath, "invalid run axes entry keys")
        run_axes_raw = entry.get("axes")
        if not isinstance(run_axes_raw, Mapping) or set(run_axes_raw) != set(
            _VERDICT_AXES
        ):
            _fail(
                REASON_INVALID_FORMAT,
                f"{rpath}.axes",
                "run axes must contain all 6 axes",
            )
        run_axes = {
            axis_name: _require_non_empty_str(
                run_axes_raw, axis_name, f"{rpath}.axes"
            )
            for axis_name in _VERDICT_AXES
        }
        complete = _require_bool(entry, "complete", rpath)
        bot_ready = _require_bool(entry, "bot_ready", rpath)
        web_owner_readable = _require_bool(entry, "web_owner_readable", rpath)
        historical_service = _require_non_empty_str(
            entry, "historical_service", rpath
        )
        service = _require_non_empty_str(entry, "service", rpath)
        current_goal_met = _require_bool(entry, "current_goal_met", rpath)
        reusable = _require_bool(entry, "reusable", rpath)
        legacy_record = _require_bool(entry, "legacy_record", rpath)
        late = _require_bool(entry, "late", rpath)
        retracted = _require_bool(entry, "retracted", rpath)
        if bot_ready and not web_owner_readable:
            if service == "success" or run_axes["service"] == "success":
                _fail(
                    REASON_CONFLATION,
                    f"{rpath}.service",
                    "bot_ready without web_owner_readable cannot be success",
                )
            if complete:
                _fail(
                    REASON_CONFLATION,
                    f"{rpath}.complete",
                    "bot_ready without web_owner_readable cannot be complete",
                )
        if legacy_record and reusable:
            _fail(
                REASON_CONFLATION,
                f"{rpath}.reusable",
                "legacy_record cannot be automatically reusable",
            )
        if retracted and reusable:
            _fail(
                REASON_CONFLATION,
                f"{rpath}.reusable",
                "retracted run cannot be reusable",
            )
        if run_axes["reuse"] in _NON_REUSABLE_AXIS_VALUES and reusable:
            reuse_val = run_axes["reuse"]
            _fail(
                REASON_CONFLATION,
                f"{rpath}.reusable",
                f"reusable=True conflicts with axes.reuse={reuse_val!r}",
            )
        if run_axes["goal"] == "unmet" and current_goal_met:
            _fail(
                REASON_CONFLATION,
                f"{rpath}.current_goal_met",
                "current_goal_met=True conflicts with axes.goal='unmet'",
            )
        for axis_name, label in run_axes.items():
            computed_axes[axis_name][label] = (
                computed_axes[axis_name].get(label, 0) + 1
            )
        by_run[run_id] = {
            "axes": run_axes,
            "complete": complete,
            "bot_ready": bot_ready,
            "web_owner_readable": web_owner_readable,
            "historical_service": historical_service,
            "service": service,
            "current_goal_met": current_goal_met,
            "reusable": reusable,
            "legacy_record": legacy_record,
            "late": late,
            "retracted": retracted,
        }
    if computed_axes != axes_counts:
        _fail(
            REASON_CONFLATION,
            f"{path}.axes",
            "axes summary counts disagree with by_run entries",
        )
    return {
        "total_runs": total_runs,
        "axes": axes_counts,
        "by_run": by_run,
    }


def _extract_group_provenance_entry(
    run_id: str, group: Mapping[str, Any], *, path: str
) -> dict[str, Any]:
    file_digests: list[dict[str, Any]] = []
    for idx, fobj in enumerate(group["files"]):
        fpath = f"{path}.files[{idx}]"
        file_digests.append(
            {
                "file_id": _require_non_empty_str(fobj, "file_id", fpath),
                "item": _require_non_empty_str(fobj, "item", fpath),
                "category": _require_str(fobj, "category", fpath),
                "content_digest": _require_hex64(
                    fobj.get("content_digest"), f"{fpath}.content_digest"
                ),
                "delivered_late": _require_bool(
                    fobj, "delivered_late", fpath
                ),
            }
        )
    return {
        "run_id": run_id,
        "group_id": _require_non_empty_str(group, "group_id", path),
        "category": _require_str(group, "category", path),
        "source_execution_id": _require_non_empty_str(
            group, "source_execution_id", path
        ),
        "source_attempt_seq": _require_non_neg_int(
            group, "source_attempt_seq", path
        ),
        "group_revision": _require_non_neg_int(group, "group_revision", path),
        "delivered_late": _require_bool(group, "delivered_late", path),
        "linked_late": _require_bool(group, "linked_late", path),
        "file_count": len(file_digests),
        "file_digests": file_digests,
    }


def build_delivery_provenance_sidecar(
    views: list[Mapping[str, Any]],
    *,
    source_sha256: Mapping[str, Path | str],
    outputs: Mapping[str, str],
    candidate_freeze_digest: Mapping[str, Any],
    release_fence: Mapping[str, Any] | None = None,
    schema_version: int = PROVENANCE_SCHEMA_VERSION,
    rule_version: str = PROVENANCE_RULE_VERSION,
    mode: str = PROVENANCE_MODE_DEFAULT,
    denominators: Mapping[str, Any] | None = None,
    exclusions: Mapping[str, Any] | None = None,
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
    expected_lock: Mapping[str, Any] | None = None,
    expected_empirical_probe_digest: str | None = None,
) -> dict[str, Any]:
    """Build and strictly validate a genome_delivery provenance sidecar."""
    for label, section in (
        ("source_sha256", source_sha256),
        ("outputs", outputs),
        ("candidate_freeze_digest", candidate_freeze_digest),
        ("release_fence", release_fence),
        ("denominators", denominators),
        ("exclusions", exclusions),
    ):
        _reject_forbidden_fields(section, label, forbidden)
    if not isinstance(views, list):
        _fail(REASON_INVALID_FORMAT, "views", "expected list of views")
    validated_views: list[dict[str, Any]] = []
    seen_runs: set[str] = set()
    for idx, view in enumerate(views):
        vpath = f"views[{idx}]"
        checked = validate_delivery_view(view, path=vpath, forbidden=forbidden)
        if checked["contract_mode"] != "v2":
            _fail(
                REASON_INVALID_FORMAT,
                f"{vpath}.contract_mode",
                "provenance sidecar requires confirmed v2 delivery views",
            )
        run_id = _require_non_empty_str(checked, "run_id", vpath)
        if run_id in seen_runs:
            _fail(
                REASON_CONFLATION,
                f"{vpath}.run_id",
                f"duplicate run_id {run_id!r} in provenance sidecar batch",
            )
        seen_runs.add(run_id)
        validated_views.append(checked)

    formal_groups: list[dict[str, Any]] = []
    supplemental_groups: list[dict[str, Any]] = []
    formal_missing_by_run: dict[str, list[str]] = {}
    repro_by_run: dict[str, dict[str, Any]] = {}
    axes_counts: dict[str, dict[str, int]] = {
        axis_name: {} for axis_name in _VERDICT_AXES
    }
    axes_by_run: dict[str, dict[str, Any]] = {}

    for idx, view in enumerate(validated_views):
        run_id = str(view["run_id"])
        for gidx, group in enumerate(view["formal_groups"]):
            formal_groups.append(
                _extract_group_provenance_entry(
                    run_id,
                    group,
                    path=f"views[{idx}].formal_groups[{gidx}]",
                )
            )
        for gidx, group in enumerate(view["supplements"]):
            supplemental_groups.append(
                _extract_group_provenance_entry(
                    run_id,
                    group,
                    path=f"views[{idx}].supplements[{gidx}]",
                )
            )
        formal_missing_by_run[run_id] = list(view["formal_missing"])
        repro_by_run[run_id] = _validate_repro_diff_obj(
            view["reproduction_diff"],
            path=f"views[{idx}].reproduction_diff",
        )
        run_axes = {axis: str(view["axes"][axis]) for axis in _VERDICT_AXES}
        for axis, label in run_axes.items():
            axes_counts[axis][label] = axes_counts[axis].get(label, 0) + 1
        axes_by_run[run_id] = {
            "axes": run_axes,
            "complete": view["complete"],
            "bot_ready": view["bot_ready"],
            "web_owner_readable": view["web_owner_readable"],
            "historical_service": view["historical_service"],
            "service": view["service"],
            "current_goal_met": view["current_goal_met"],
            "reusable": view["reusable"],
            "legacy_record": view["legacy_record"],
            "late": view["late"],
            "retracted": view["retracted"],
        }

    norm_sources: dict[str, str] = {}
    if not isinstance(source_sha256, Mapping):
        _fail(REASON_INVALID_FORMAT, "source_sha256", "expected mapping")
    for key, val in source_sha256.items():
        clean_key = _validate_provenance_map_key(
            key, f"source_sha256.{key!r}"
        )
        norm_sources[clean_key] = _resolve_sha256_input(
            val, f"source_sha256.{clean_key}"
        )

    norm_outputs: dict[str, str] = {}
    if not isinstance(outputs, Mapping):
        _fail(REASON_INVALID_FORMAT, "outputs", "expected mapping")
    for key, val in outputs.items():
        clean_key = _validate_provenance_map_key(key, f"outputs.{key!r}")
        norm_outputs[clean_key] = _require_hex64(val, f"outputs.{clean_key}")

    group_provenance = {
        "formal_group_count": len(formal_groups),
        "formal_group_ids": [g["group_id"] for g in formal_groups],
        "formal_file_count": sum(g["file_count"] for g in formal_groups),
        "formal_missing_by_run": formal_missing_by_run,
        "formal_groups": formal_groups,
        "supplemental_group_count": len(supplemental_groups),
        "supplemental_group_ids": [g["group_id"] for g in supplemental_groups],
        "supplemental_file_count": sum(
            g["file_count"] for g in supplemental_groups
        ),
        "late_supplemental_group_count": sum(
            1
            for g in supplemental_groups
            if g["delivered_late"] or g["linked_late"]
        ),
        "supplemental_groups": supplemental_groups,
    }
    reproduction_diff = {
        "total_runs": len(repro_by_run),
        "incomplete_runs": sum(
            1 for item in repro_by_run.values() if item["incomplete"]
        ),
        "runs_with_missing_items": sum(
            1 for item in repro_by_run.values() if item["missing_items"]
        ),
        "runs_with_substitutions": sum(
            1 for item in repro_by_run.values() if item["substitutions"]
        ),
        "by_run": repro_by_run,
    }
    verdict_axes_summary = {
        "total_runs": len(axes_by_run),
        "axes": axes_counts,
        "by_run": axes_by_run,
    }
    freeze = validate_candidate_freeze_digest(
        candidate_freeze_digest, expected_lock=expected_lock
    )
    fence = (
        build_release_fence()
        if release_fence is None
        else validate_release_fence(
            release_fence,
            forbidden=forbidden,
            expected_empirical_probe_digest=expected_empirical_probe_digest,
        )
    )
    default_denominators = {
        "total_runs": len(validated_views),
        "complete_runs": sum(1 for v in validated_views if v["complete"]),
        "service_success_runs": sum(
            1
            for v in validated_views
            if v["web_owner_readable"] and v["axes"]["service"] == "success"
        ),
        "historical_service_success_runs": sum(
            1 for v in validated_views if v["historical_service"] == "success"
        ),
        "goal_met_runs": sum(
            1 for v in validated_views if v["current_goal_met"]
        ),
        "reusable_runs": sum(1 for v in validated_views if v["reusable"]),
        "late_supplemented_runs": sum(
            1
            for v in validated_views
            if v["axes"]["delivery"] == "late_supplemented"
        ),
        "legacy_record_runs": sum(
            1 for v in validated_views if v["legacy_record"]
        ),
        "bot_ready_without_web_readable_runs": sum(
            1
            for v in validated_views
            if v["bot_ready"] and not v["web_owner_readable"]
        ),
    }

    payload: dict[str, Any] = {
        "schema_version": schema_version,
        "rule_version": rule_version,
        "mode": mode,
        "source_sha256": norm_sources,
        "outputs": norm_outputs,
        "denominators": (
            default_denominators
            if denominators is None
            else dict(denominators)
        ),
        "contract_name": CONTRACT_NAME,
        "contract_generation": SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "group_provenance": group_provenance,
        "reproduction_diff": reproduction_diff,
        "verdict_axes_summary": verdict_axes_summary,
        "candidate_freeze_digest": freeze,
        "release_fence": fence,
    }
    if exclusions is not None:
        payload["exclusions"] = dict(exclusions)
    return validate_delivery_provenance_sidecar(
        payload,
        forbidden=forbidden,
        expected_lock=expected_lock,
        expected_empirical_probe_digest=expected_empirical_probe_digest,
    )


def validate_delivery_provenance_sidecar(
    payload: Any,
    *,
    path: str = "provenance_sidecar",
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
    expected_lock: Mapping[str, Any] | None = None,
    expected_empirical_probe_digest: str | None = None,
) -> dict[str, Any]:
    """Fail-closed validation of a genome_delivery provenance sidecar."""
    if not isinstance(payload, Mapping):
        _fail(REASON_INVALID_FORMAT, path, "expected JSON object")
    _reject_forbidden_fields(payload, path, forbidden)
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise GenomeDeliveryContractError(
            REASON_INVALID_FORMAT, path, f"not finite JSON: {exc}"
        ) from exc

    keys = set(payload)
    missing = _SIDECAR_REQUIRED_KEYS - keys
    if missing:
        _fail(
            REASON_INVALID_FORMAT,
            path,
            f"missing sidecar keys: {sorted(missing)}",
        )
    unexpected = keys - (_SIDECAR_REQUIRED_KEYS | _SIDECAR_OPTIONAL_KEYS)
    if unexpected:
        _fail(
            REASON_INVALID_FORMAT,
            path,
            f"unexpected sidecar keys: {sorted(unexpected)}",
        )

    schema_version = payload["schema_version"]
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != PROVENANCE_SCHEMA_VERSION
    ):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.schema_version",
            "unsupported provenance schema_version",
        )
    rule_version = _require_non_empty_str(payload, "rule_version", path)
    mode = _require_non_empty_str(payload, "mode", path)
    if payload["contract_name"] != CONTRACT_NAME:
        _fail(REASON_INVALID_FORMAT, f"{path}.contract_name", "wrong name")
    if (
        isinstance(payload["contract_generation"], bool)
        or payload["contract_generation"] != SCHEMA_VERSION
    ):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.contract_generation",
            "wrong generation",
        )
    if payload["contract_version"] != CONTRACT_VERSION:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.contract_version",
            "wrong contract_version",
        )

    clean_sources: dict[str, str] = {}
    sources_raw = payload["source_sha256"]
    if not isinstance(sources_raw, Mapping):
        _fail(
            REASON_INVALID_FORMAT, f"{path}.source_sha256", "expected mapping"
        )
    for key, val in sources_raw.items():
        clean_key = _validate_provenance_map_key(
            key, f"{path}.source_sha256.{key!r}"
        )
        clean_sources[clean_key] = _require_hex64(
            val, f"{path}.source_sha256.{clean_key}"
        )

    clean_outputs: dict[str, str] = {}
    outputs_raw = payload["outputs"]
    if not isinstance(outputs_raw, Mapping):
        _fail(REASON_INVALID_FORMAT, f"{path}.outputs", "expected mapping")
    for key, val in outputs_raw.items():
        clean_key = _validate_provenance_map_key(
            key, f"{path}.outputs.{key!r}"
        )
        clean_outputs[clean_key] = _require_hex64(
            val, f"{path}.outputs.{clean_key}"
        )

    group_provenance = validate_group_provenance(
        payload["group_provenance"], path=f"{path}.group_provenance"
    )
    reproduction_diff = validate_reproduction_diff_summary(
        payload["reproduction_diff"], path=f"{path}.reproduction_diff"
    )
    verdict_axes_summary = validate_verdict_axes_summary(
        payload["verdict_axes_summary"], path=f"{path}.verdict_axes_summary"
    )
    candidate_freeze_digest = validate_candidate_freeze_digest(
        payload["candidate_freeze_digest"],
        path=f"{path}.candidate_freeze_digest",
        expected_lock=expected_lock,
    )
    release_fence = validate_release_fence(
        payload["release_fence"],
        path=f"{path}.release_fence",
        forbidden=forbidden,
        expected_empirical_probe_digest=expected_empirical_probe_digest,
    )

    axes_runs = set(verdict_axes_summary["by_run"])
    repro_runs = set(reproduction_diff["by_run"])
    missing_runs = set(group_provenance["formal_missing_by_run"])
    if axes_runs != repro_runs or axes_runs != missing_runs:
        _fail(
            REASON_CONFLATION,
            f"{path}.run_ids",
            "run_id sets disagree across group_provenance, "
            "reproduction_diff, and verdict_axes_summary",
        )
    runs_with_supplements: set[str] = set()
    for idx, entry in enumerate(group_provenance["formal_groups"]):
        if entry["run_id"] not in axes_runs:
            _fail(
                REASON_CONFLATION,
                f"{path}.group_provenance.formal_groups[{idx}].run_id",
                "formal group references unknown run_id",
            )
    for idx, entry in enumerate(group_provenance["supplemental_groups"]):
        if entry["run_id"] not in axes_runs:
            _fail(
                REASON_CONFLATION,
                f"{path}.group_provenance.supplemental_groups[{idx}].run_id",
                "supplemental group references unknown run_id",
            )
        runs_with_supplements.add(entry["run_id"])
    for run_id, run_summary in verdict_axes_summary["by_run"].items():
        if (
            run_id in runs_with_supplements
            and group_provenance["formal_missing_by_run"][run_id]
            and run_summary["complete"]
        ):
            _fail(
                REASON_CONFLATION,
                f"{path}.verdict_axes_summary.by_run.{run_id}.complete",
                "supplemental group cannot satisfy formal_missing",
            )

    result: dict[str, Any] = {
        "schema_version": schema_version,
        "rule_version": rule_version,
        "mode": mode,
        "source_sha256": clean_sources,
        "outputs": clean_outputs,
        "contract_name": CONTRACT_NAME,
        "contract_generation": SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "group_provenance": group_provenance,
        "reproduction_diff": reproduction_diff,
        "verdict_axes_summary": verdict_axes_summary,
        "candidate_freeze_digest": candidate_freeze_digest,
        "release_fence": release_fence,
    }
    for opt_key in ("denominators", "exclusions"):
        if opt_key in payload:
            opt_val = payload[opt_key]
            if not isinstance(opt_val, Mapping):
                _fail(
                    REASON_INVALID_FORMAT,
                    f"{path}.{opt_key}",
                    "expected mapping",
                )
            result[opt_key] = dict(opt_val)
    return result


def write_delivery_provenance_sidecar(
    path: Path,
    views: list[Mapping[str, Any]],
    *,
    source_sha256: Mapping[str, Path | str],
    outputs: Mapping[str, str],
    candidate_freeze_digest: Mapping[str, Any],
    release_fence: Mapping[str, Any] | None = None,
    schema_version: int = PROVENANCE_SCHEMA_VERSION,
    rule_version: str = PROVENANCE_RULE_VERSION,
    mode: str = PROVENANCE_MODE_DEFAULT,
    denominators: Mapping[str, Any] | None = None,
    exclusions: Mapping[str, Any] | None = None,
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
    expected_lock: Mapping[str, Any] | None = None,
    expected_empirical_probe_digest: str | None = None,
) -> Path:
    """Validate and atomically write a provenance sidecar via audit_common."""
    sidecar = build_delivery_provenance_sidecar(
        views,
        source_sha256=source_sha256,
        outputs=outputs,
        candidate_freeze_digest=candidate_freeze_digest,
        release_fence=release_fence,
        schema_version=schema_version,
        rule_version=rule_version,
        mode=mode,
        denominators=denominators,
        exclusions=exclusions,
        forbidden=forbidden,
        expected_lock=expected_lock,
        expected_empirical_probe_digest=expected_empirical_probe_digest,
    )
    extra = {
        "contract_name": sidecar["contract_name"],
        "contract_generation": sidecar["contract_generation"],
        "contract_version": sidecar["contract_version"],
        "group_provenance": sidecar["group_provenance"],
        "reproduction_diff": sidecar["reproduction_diff"],
        "verdict_axes_summary": sidecar["verdict_axes_summary"],
        "candidate_freeze_digest": sidecar["candidate_freeze_digest"],
        "release_fence": sidecar["release_fence"],
    }
    try:
        return audit_common.write_provenance(
            path,
            schema_version=sidecar["schema_version"],
            rule_version=sidecar["rule_version"],
            mode=sidecar["mode"],
            source_sha256=sidecar["source_sha256"],
            outputs=sidecar["outputs"],
            denominators=sidecar.get("denominators"),
            exclusions=sidecar.get("exclusions"),
            extra=extra,
        )
    except ValueError as exc:
        raise GenomeDeliveryContractError(
            REASON_INVALID_FORMAT, "provenance_sidecar.path", str(exc)
        ) from exc


def load_and_validate_delivery_provenance_sidecar(
    path: Path,
    *,
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
    expected_lock: Mapping[str, Any] | None = None,
    expected_empirical_probe_digest: str | None = None,
) -> dict[str, Any]:
    """Read and strictly validate a written genome_delivery sidecar file."""
    try:
        audit_common.reject_symlink_components(path)
        st = path.lstat()
    except (OSError, ValueError) as exc:
        raise GenomeDeliveryContractError(
            REASON_INVALID_FORMAT, "provenance_sidecar.path", str(exc)
        ) from exc
    if not stat.S_ISREG(st.st_mode):
        _fail(
            REASON_INVALID_FORMAT,
            "provenance_sidecar.path",
            "sidecar path is not a regular file",
        )
    try:
        parsed = audit_common.load_strict_json_bytes(path.read_bytes())
    except audit_common.StrictJsonError as exc:
        raise GenomeDeliveryContractError(
            REASON_INVALID_FORMAT, "provenance_sidecar", str(exc)
        ) from exc
    return validate_delivery_provenance_sidecar(
        parsed,
        path="provenance_sidecar",
        forbidden=forbidden,
        expected_lock=expected_lock,
        expected_empirical_probe_digest=expected_empirical_probe_digest,
    )


def _extract_view_expectation(
    view: Mapping[str, Any], spec: str, path: str
) -> Any:
    if spec.startswith("len:"):
        key = spec[4:]
        items = view.get(key)
        if not isinstance(items, list):
            _fail(REASON_INVALID_FORMAT, f"{path}.{key}", "expected list")
        return len(items)
    if spec.startswith("axes."):
        axis_name = spec[5:]
        return view["axes"][axis_name]
    if spec == "formal_groups[0].group_revision":
        groups = view.get("formal_groups")
        if not isinstance(groups, list) or not groups:
            _fail(
                REASON_CONFLATION,
                f"{path}.formal_groups",
                "expected at least one formal group for revision check",
            )
        return groups[0]["group_revision"]
    return view[spec]


def validate_r5_r6_cross_cases(
    payload: Any,
    *,
    path: str = R5_R6_SUITE_NAME,
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
) -> dict[str, Any]:
    """Validate the 11-scenario R5 x R6 cross-case fixture suite."""
    _reject_forbidden_fields(payload, path, forbidden)
    if not isinstance(payload, Mapping) or set(payload) != _R5_R6_TOP_KEYS:
        _fail(REASON_INVALID_FORMAT, path, "invalid r5_r6_cross_cases keys")
    if payload["contract_name"] != CONTRACT_NAME:
        _fail(REASON_INVALID_FORMAT, f"{path}.contract_name", "wrong name")
    if payload["contract_version"] != CONTRACT_VERSION:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.contract_version",
            "wrong contract_version",
        )
    if payload["suite"] != R5_R6_SUITE_NAME:
        _fail(REASON_INVALID_FORMAT, f"{path}.suite", "wrong suite name")
    scenario_count = _require_non_neg_int(payload, "scenario_count", path)
    scenarios_raw = payload.get("scenarios")
    if not isinstance(scenarios_raw, list):
        _fail(REASON_INVALID_FORMAT, f"{path}.scenarios", "expected list")
    if scenario_count != len(EXPECTED_R5_R6_SCENARIO_IDS) or len(
        scenarios_raw
    ) != len(EXPECTED_R5_R6_SCENARIO_IDS):
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.scenarios",
            f"expected exactly {len(EXPECTED_R5_R6_SCENARIO_IDS)} scenarios",
        )

    validated_scenarios: list[dict[str, Any]] = []
    primary_views: list[dict[str, Any]] = []
    all_views: list[dict[str, Any]] = []
    seen_scenario_ids: list[str] = []
    seen_run_ids: set[str] = set()

    for idx, entry in enumerate(scenarios_raw):
        spath = f"{path}.scenarios[{idx}]"
        if (
            not isinstance(entry, Mapping)
            or set(entry) != _R5_R6_SCENARIO_KEYS
        ):
            _fail(REASON_INVALID_FORMAT, spath, "invalid scenario keys")
        sid = _require_non_empty_str(entry, "id", spath)
        if sid in seen_scenario_ids:
            _fail(
                REASON_INVALID_FORMAT,
                f"{spath}.id",
                f"duplicate scenario id {sid!r}",
            )
        seen_scenario_ids.append(sid)
        summary = _require_non_empty_str(entry, "summary", spath)
        refs = entry.get("acceptance_refs")
        if (
            not isinstance(refs, list)
            or not refs
            or not all(isinstance(r, str) and r.strip() for r in refs)
        ):
            _fail(
                REASON_INVALID_FORMAT,
                f"{spath}.acceptance_refs",
                "expected non-empty list[str]",
            )
        primary = validate_delivery_view(
            entry["delivery_view"],
            path=f"{spath}.delivery_view",
            forbidden=forbidden,
        )
        if primary["contract_mode"] != "v2":
            _fail(
                REASON_INVALID_FORMAT,
                f"{spath}.delivery_view.contract_mode",
                "R5 x R6 scenario requires v2 delivery_view",
            )
        p_run_id = _require_non_empty_str(
            primary, "run_id", f"{spath}.delivery_view"
        )
        if p_run_id in seen_run_ids:
            _fail(
                REASON_CONFLATION,
                f"{spath}.delivery_view.run_id",
                f"duplicate run_id {p_run_id!r}",
            )
        seen_run_ids.add(p_run_id)
        primary_views.append(primary)
        all_views.append(primary)

        companions_raw = entry.get("companions")
        if not isinstance(companions_raw, Mapping):
            _fail(
                REASON_INVALID_FORMAT,
                f"{spath}.companions",
                "expected mapping",
            )
        companions: dict[str, dict[str, Any]] = {}
        for cname, cview in companions_raw.items():
            if not isinstance(cname, str) or not cname.strip():
                _fail(
                    REASON_INVALID_FORMAT,
                    f"{spath}.companions",
                    "expected non-empty companion keys",
                )
            cpath = f"{spath}.companions.{cname}"
            checked = validate_delivery_view(
                cview, path=cpath, forbidden=forbidden
            )
            if checked["contract_mode"] != "v2":
                _fail(
                    REASON_INVALID_FORMAT,
                    f"{cpath}.contract_mode",
                    "R5 x R6 companion requires v2 delivery_view",
                )
            c_run_id = _require_non_empty_str(checked, "run_id", cpath)
            if c_run_id in seen_run_ids:
                _fail(
                    REASON_CONFLATION,
                    f"{cpath}.run_id",
                    f"duplicate run_id {c_run_id!r}",
                )
            seen_run_ids.add(c_run_id)
            companions[cname] = checked
            all_views.append(checked)

        expected = entry.get("expected")
        if not isinstance(expected, Mapping) or not expected:
            _fail(
                REASON_INVALID_FORMAT,
                f"{spath}.expected",
                "expected non-empty expectation mapping",
            )
        validated_scenarios.append(
            {
                "id": sid,
                "summary": summary,
                "acceptance_refs": list(refs),
                "delivery_view": primary,
                "companions": companions,
                "expected": dict(expected),
            }
        )

    if tuple(seen_scenario_ids) != EXPECTED_R5_R6_SCENARIO_IDS:
        _fail(
            REASON_INVALID_FORMAT,
            f"{path}.scenarios",
            "scenario IDs do not match the canonical 11 R5 x R6 sequence",
        )
    return {
        "contract_name": CONTRACT_NAME,
        "contract_version": CONTRACT_VERSION,
        "suite": R5_R6_SUITE_NAME,
        "scenario_count": scenario_count,
        "scenarios": validated_scenarios,
        "primary_views": primary_views,
        "all_views": all_views,
    }


def load_and_validate_r5_r6_cross_cases(
    pack_dir: Path,
    lock_path: Path,
    *,
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify pack/lock integrity, then load and validate 11 R5 x R6 cases."""
    lock = verify_vendored_pack(pack_dir, lock_path)
    fixture_path = pack_dir / R5_R6_FIXTURE_RELPATH
    try:
        audit_common.reject_symlink_components(fixture_path)
        st = fixture_path.lstat()
    except (OSError, ValueError) as exc:
        raise GenomeDeliveryContractError(
            REASON_INVALID_FORMAT, R5_R6_FIXTURE_RELPATH, str(exc)
        ) from exc
    if not stat.S_ISREG(st.st_mode):
        _fail(
            REASON_INVALID_FORMAT,
            R5_R6_FIXTURE_RELPATH,
            "fixture path is not a regular file",
        )
    try:
        parsed = audit_common.load_strict_json_bytes(fixture_path.read_bytes())
    except audit_common.StrictJsonError as exc:
        raise GenomeDeliveryContractError(
            REASON_INVALID_FORMAT, R5_R6_FIXTURE_RELPATH, str(exc)
        ) from exc
    validated = validate_r5_r6_cross_cases(
        parsed, path=R5_R6_SUITE_NAME, forbidden=forbidden
    )
    return lock, validated


def replay_r5_r6_cross_cases(
    payload: Mapping[str, Any],
    *,
    forbidden: frozenset[str] = _FORBIDDEN_PRIVATE_FIELDS,
) -> dict[str, Any]:
    """Replay and assert every expectation across all 11 R5 x R6 scenarios."""
    validated = validate_r5_r6_cross_cases(
        payload, path=R5_R6_SUITE_NAME, forbidden=forbidden
    )
    checked_expectations = 0
    for scenario in validated["scenarios"]:
        sid = scenario["id"]
        primary = scenario["delivery_view"]
        companions = scenario["companions"]
        companion_map = _R5_R6_COMPANION_EXPECTATIONS[sid]
        for exp_key, exp_val in scenario["expected"].items():
            if exp_key in _R5_R6_PRIMARY_EXPECTATIONS:
                spec = _R5_R6_PRIMARY_EXPECTATIONS[exp_key]
                actual = _extract_view_expectation(
                    primary, spec, f"{sid}.delivery_view"
                )
            elif exp_key in companion_map:
                cname, spec = companion_map[exp_key]
                if cname not in companions:
                    _fail(
                        REASON_INVALID_FORMAT,
                        f"{sid}.companions.{cname}",
                        "missing required companion view",
                    )
                actual = _extract_view_expectation(
                    companions[cname], spec, f"{sid}.companions.{cname}"
                )
            else:
                _fail(
                    REASON_INVALID_FORMAT,
                    f"{sid}.expected.{exp_key}",
                    "unsupported or unverified expectation key",
                )
            if type(actual) is not type(exp_val) or actual != exp_val:
                _fail(
                    REASON_CONFLATION,
                    f"{sid}.expected.{exp_key}",
                    f"expected {exp_val!r}, got {actual!r}",
                )
            checked_expectations += 1
    return {
        "suite": R5_R6_SUITE_NAME,
        "scenario_count": validated["scenario_count"],
        "total_views": len(validated["all_views"]),
        "scenario_ids": [sc["id"] for sc in validated["scenarios"]],
        "checked_expectations": checked_expectations,
        "primary_metrics": summarize_cutoff_snapshot(
            validated["primary_views"]
        ),
        "all_views_metrics": summarize_cutoff_snapshot(validated["all_views"]),
    }
