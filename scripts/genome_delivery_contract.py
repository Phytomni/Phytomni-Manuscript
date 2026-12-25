"""Independent offline reader and dual-cutoff verifier for genome-delivery v1.

Validates vendored ``genome-delivery/v1`` contract packs against an external
out-of-pack lock file, enforces non-conflation and forbidden-field invariants
on ``delivery_view`` wire payloads, and verifies dual-cutoff replay immutability
using only the Python standard library and ``scripts.vendor_contract``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import vendor_contract as vc

SCHEMA_VERSION = 1
CONTRACT_NAME = "genome-delivery"
CONTRACT_VERSION = "1.0.0"
LEGACY_CONTRACT_VERSION = "0"

REASON_INVALID_FORMAT = "invalid_format"
REASON_CONFLATION = "conflation_violation"
REASON_PRIVATE_FIELD = "forbidden_private_field"
REASON_CUTOFF_DRIFT = "cutoff_metric_drift"

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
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
        elif isinstance(current, list):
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


def _validate_v2_view(payload: Mapping[str, Any], path: str) -> dict[str, Any]:
    if set(payload) != _V2_REQUIRED_KEYS:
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
