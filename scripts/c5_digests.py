"""Independent C5 bot-run-config v1 digests and canonical sort keys.

Implements semantics.md sections 2 and 3 using only the Python standard
library and ``scripts.audit_common`` (safe under ``python -S``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import re
import sys
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common

Row = Mapping[str, Any]
Rows = tuple[Row, ...]

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$", re.ASCII)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$", re.ASCII)
_INPUT_VIEW_KEYS = frozenset(
    {"context_digest", "evidence_snapshot", "materials", "question"}
)
_PROMPT_TEMPLATE_KEYS = frozenset({"template_id", "sha256"})
_REACHED_STATUSES = frozenset(
    {"in_progress", "paused", "succeeded", "failed", "cancelled", "timed_out"}
)


def _to_plain(value: Any) -> Any:
    """Convert frozen mappings/tuples into plain JSON-serializable objects."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float in digest input")
        return value
    if isinstance(value, str):
        try:
            value.encode("utf-8", "strict")
        except UnicodeEncodeError:
            raise ValueError("invalid UTF-8 string in digest input") from None
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("mapping key must be string")
            try:
                key.encode("utf-8", "strict")
            except UnicodeEncodeError:
                raise ValueError("unpaired_surrogate") from None
            out[key] = _to_plain(item)
        return out
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    raise ValueError("unsupported type in digest input")


def _require_id(value: Any) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ValueError("invalid identifier")
    return value


def _require_sha256(value: Any) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError("invalid sha256")
    return audit_common.validate_sha256_hex(value)


def scenario_sort_key(row: Row) -> tuple[str]:
    """Canonical sort key for scenarios.jsonl rows."""
    return (row["cell_id"],)


def turn_sort_key(row: Row) -> tuple[str, int, str]:
    """Canonical sort key for turns.jsonl rows."""
    return (row["cell_id"], row["turn_seq"], row["turn_id"])


def run_sort_key(row: Row) -> tuple[str, int, str, int, str]:
    """Canonical sort key for runs.jsonl rows."""
    return (
        row["cell_id"],
        row["turn_seq"],
        row["turn_id"],
        row["business_attempt_no"],
        row["run_id"],
    )


def stage_sort_key(row: Row) -> tuple[str, int, str, int, str, int, int, str]:
    """Canonical sort key for stages.jsonl rows."""
    return (
        row["cell_id"],
        row["turn_seq"],
        row["turn_id"],
        row["business_attempt_no"],
        row["run_id"],
        row["stage_order"],
        row["stage_entry_seq"],
        row["stage_id"],
    )


def work_unit_sort_key(
    row: Row,
) -> tuple[str, int, str, int, str, int, int, str, int, str]:
    """Canonical sort key for work_units.jsonl rows."""
    return (
        row["cell_id"],
        row["turn_seq"],
        row["turn_id"],
        row["business_attempt_no"],
        row["run_id"],
        row["stage_order"],
        row["stage_entry_seq"],
        row["stage_id"],
        row["unit_index"],
        row["work_unit_id"],
    )


def attempt_sort_key(
    row: Row,
) -> tuple[str, int, str, int, str, int, int, str, int, str, str, int, str]:
    """Canonical sort key for attempts.jsonl rows."""
    return (
        row["cell_id"],
        row["turn_seq"],
        row["turn_id"],
        row["business_attempt_no"],
        row["run_id"],
        row["stage_order"],
        row["stage_entry_seq"],
        row["stage_id"],
        row["unit_index"],
        row["work_unit_id"],
        row["call_id"],
        row["attempt_no"],
        row["dispatch_id"],
    )


def event_sort_key(row: Row) -> tuple[str, str, str, int, str]:
    """Canonical sort key for events.jsonl rows."""
    return (
        row["cell_id"],
        row["producer_id"],
        row["stream_id"],
        row["seq"],
        row["event_id"],
    )


def canonical_jsonl_bytes(rows: Sequence[Row]) -> bytes:
    """Encode rows as canonical LF-terminated JSONL (zero bytes if empty)."""
    if not rows:
        return b""
    return b"".join(
        audit_common.canonical_json_bytes(_to_plain(row)) + b"\n"
        for row in rows
    )


def context_digest(items: Sequence[Any]) -> str:
    """SHA-256 of canonical JSON encoding of the ordered context array."""
    if isinstance(items, (str, bytes, bytearray)) or not isinstance(
        items, Sequence
    ):
        raise ValueError("context items must be a JSON array")
    return audit_common.canonical_json_digest([_to_plain(x) for x in items])


def stage_section_digest(
    boundary: str, ordered_input_digests: Sequence[str]
) -> str:
    """SHA-256 of a stage section boundary and ordered input digest list."""
    if not isinstance(boundary, str) or not boundary.strip():
        raise ValueError("boundary must be a non-empty string")
    if isinstance(
        ordered_input_digests, (str, bytes, bytearray)
    ) or not isinstance(ordered_input_digests, Sequence):
        raise ValueError("ordered_input_digests must be a sequence")
    digests = [_require_sha256(d) for d in ordered_input_digests]
    return audit_common.canonical_json_digest(
        {"boundary": _to_plain(boundary), "ordered_input_digests": digests}
    )


def prompt_templates_digest(templates: Sequence[Mapping[str, Any]]) -> str:
    """SHA-256 of the ordered list of closed {template_id, sha256} refs."""
    if isinstance(templates, (str, bytes, bytearray)) or not isinstance(
        templates, Sequence
    ):
        raise ValueError("templates must be a sequence")
    items: list[dict[str, str]] = []
    for entry in templates:
        if (
            not isinstance(entry, Mapping)
            or set(entry.keys()) != _PROMPT_TEMPLATE_KEYS
        ):
            raise ValueError("invalid prompt template entry")
        items.append(
            {
                "sha256": _require_sha256(entry["sha256"]),
                "template_id": _require_id(entry["template_id"]),
            }
        )
    return audit_common.canonical_json_digest(items)


def assigned_cell_set_digest(cell_ids: Sequence[str]) -> str:
    """SHA-256 of the sorted unique JSON array of assigned cell IDs."""
    if isinstance(cell_ids, (str, bytes, bytearray)) or not isinstance(
        cell_ids, Sequence
    ):
        raise ValueError("cell_ids must be a sequence")
    unique_sorted = sorted({_require_id(cid) for cid in cell_ids})
    return audit_common.canonical_json_digest(unique_sorted)


def input_digest(visible: Row) -> str:
    """SHA-256 over the closed 4-key visible input view."""
    if (
        not isinstance(visible, Mapping)
        or set(visible.keys()) != _INPUT_VIEW_KEYS
    ):
        raise ValueError("visible input view must have exact 4 keys")
    ctx_dig = _require_sha256(visible["context_digest"])
    ev_snap = visible["evidence_snapshot"]
    if ev_snap is not None:
        ev_snap = _require_sha256(ev_snap)
    materials_raw = visible["materials"]
    if isinstance(materials_raw, (str, bytes, bytearray)) or not isinstance(
        materials_raw, Sequence
    ):
        raise ValueError("materials must be a sequence of sha256 digests")
    materials = [_require_sha256(m) for m in materials_raw]
    question = visible["question"]
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    return audit_common.canonical_json_digest(
        {
            "context_digest": ctx_dig,
            "evidence_snapshot": ev_snap,
            "materials": materials,
            "question": _to_plain(question),
        }
    )


def _classify_children(
    run: Row, children: Sequence[Row]
) -> tuple[list[Row], list[Row], list[Row], list[Row]]:
    """Split child records owned by (run.cell_id, run.run_id) into 4 lists."""
    cell_id = run["cell_id"]
    run_id = run["run_id"]
    stages: list[Row] = []
    work_units: list[Row] = []
    attempts: list[Row] = []
    events: list[Row] = []
    for row in children:
        if not isinstance(row, Mapping):
            raise ValueError("child row must be a mapping")
        keys = row.keys()
        if "event_id" in keys and "event_type" in keys:
            if row.get("cell_id") == cell_id and row.get("run_id") == run_id:
                events.append(row)
        elif "call_id" in keys and "attempt_no" in keys:
            if row.get("cell_id") == cell_id and row.get("run_id") == run_id:
                attempts.append(row)
        elif "work_unit_id" in keys and "unit_status" in keys:
            if row.get("cell_id") == cell_id and row.get("run_id") == run_id:
                work_units.append(row)
        elif "stage_key" in keys and "stage_status" in keys:
            if row.get("cell_id") == cell_id and row.get("run_id") == run_id:
                stages.append(row)
        else:
            raise ValueError("unrecognized child record type")
    return stages, work_units, attempts, events


def _dedup_sort_canonical(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_bytes: dict[bytes, dict[str, Any]] = {}
    for item in items:
        encoded = audit_common.canonical_json_bytes(item)
        if encoded not in by_bytes:
            by_bytes[encoded] = item
    return [by_bytes[key] for key in sorted(by_bytes)]


def _reachability_tag(stage_status: str) -> str:
    if stage_status in ("not_reached", "skipped", "unknown"):
        return stage_status
    if stage_status in _REACHED_STATUSES:
        return "reached"
    raise ValueError("invalid stage_status")


def _project_rerank(raw: Row) -> dict[str, Any]:
    return {
        "applicable": raw["applicable"],
        "degraded_reason": raw["degraded_reason"],
        "effective": raw["effective"],
        "policy": raw["policy"],
        "raw_status": raw["raw_status"],
    }


def _project_generation_params(raw: Row | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    return {
        "frequency_penalty": _to_plain(raw["frequency_penalty"]),
        "max_tokens": raw["max_tokens"],
        "missing_evidence_reasons": sorted(
            set(raw["missing_evidence_reasons"])
        ),
        "n": raw["n"],
        "presence_penalty": _to_plain(raw["presence_penalty"]),
        "reasoning_effort": raw["reasoning_effort"],
        "response_format_type": raw["response_format_type"],
        "temperature": _to_plain(raw["temperature"]),
        "top_p": _to_plain(raw["top_p"]),
    }


def _project_stage_policy(st: Row) -> dict[str, Any]:
    retry = st["retry_policy"]
    perms = st["tool_permissions"]
    return {
        "cache_policy": st["cache_policy"],
        "dedup_policy": st["dedup_policy"],
        "evidence_access_digest": st["evidence_access_digest"],
        "external_rerank_policy": st["external_rerank_policy"],
        "internal_rerank_policy": st["internal_rerank_policy"],
        "network_access": st["network_access"],
        "network_allowlist_digest": st["network_allowlist_digest"],
        "non_target_service_config_digest": st[
            "non_target_service_config_digest"
        ],
        "prompt_digest": st["prompt_digest"],
        "retrieval_policy": st["retrieval_policy"],
        "retry_policy": (
            None
            if retry is None
            else {
                "backoff": retry["backoff"],
                "max_attempts": retry["max_attempts"],
            }
        ),
        "tool_permissions": (
            None if perms is None else sorted(set(perms))
        ),
    }


def _project_attempt_variant(att: Row) -> dict[str, Any]:
    return {
        "bound_model": att["bound_model"],
        "call_category": att["call_category"],
        "data_snapshot_version": att["data_snapshot_version"],
        "deployment_verified_version": att["deployment_verified_version"],
        "external_rerank": _project_rerank(att["external_rerank"]),
        "generation_params": _project_generation_params(
            att["generation_params"]
        ),
        "internal_rerank": _project_rerank(att["internal_rerank"]),
        "policy_deviation_codes": sorted(set(att["policy_deviation_codes"])),
        "retrieval_mode": att["retrieval_mode"],
        "retrieval_scope_digest": att["retrieval_scope_digest"],
        "service_version": att["service_version"],
    }


def effective_config_digest(run: Row, children: Sequence[Row]) -> str:
    """Compute effective_config_digest per semantics.md section 3."""
    stages, work_units, attempts, events = _classify_children(run, children)

    key_to_order: dict[str, int] = {}
    groups: dict[tuple[int, str], list[Row]] = {}
    stage_id_to_group: dict[str, tuple[int, str]] = {}
    for st in stages:
        s_key = st["stage_key"]
        s_ord = st["stage_order"]
        if s_key in key_to_order and key_to_order[s_key] != s_ord:
            raise ValueError("inconsistent stage_order for stage_key")
        key_to_order[s_key] = s_ord
        grp = (s_ord, s_key)
        groups.setdefault(grp, []).append(st)
        stage_id_to_group[st["stage_id"]] = grp

    unit_id_to_group: dict[str, tuple[int, str]] = {}
    for wu in work_units:
        if wu["stage_id"] not in stage_id_to_group:
            raise ValueError("work unit references unknown stage_id")
        unit_id_to_group[wu["work_unit_id"]] = stage_id_to_group[
            wu["stage_id"]
        ]

    attempts_by_group_role: dict[
        tuple[int, str], dict[str, list[dict[str, Any]]]
    ] = {}
    for att in attempts:
        if att["stage_id"] not in stage_id_to_group:
            raise ValueError("attempt references unknown stage_id")
        grp = stage_id_to_group[att["stage_id"]]
        role_map = attempts_by_group_role.setdefault(grp, {})
        role_map.setdefault(att["role_key"], []).append(
            _project_attempt_variant(att)
        )

    hit_roles_by_group: dict[tuple[int, str], set[str]] = {}
    for ev in events:
        if ev["event_type"] not in ("cache_hit", "dedup_hit"):
            continue
        skind = ev["subject_kind"]
        sid = ev["subject_id"]
        if skind == "stage":
            if sid not in stage_id_to_group:
                raise ValueError("hit event references unknown stage_id")
            grp = stage_id_to_group[sid]
        elif skind == "work_unit":
            if sid not in unit_id_to_group:
                raise ValueError("hit event references unknown work_unit_id")
            grp = unit_id_to_group[sid]
        else:
            raise ValueError("cache_hit/dedup_hit requires stage or work_unit")
        role_key = ev["role_key"]
        if not isinstance(role_key, str) or not role_key:
            raise ValueError("hit event requires role_key")
        hit_roles_by_group.setdefault(grp, set()).add(role_key)

    stage_configs: list[dict[str, Any]] = []
    for grp in sorted(groups):
        stage_order, stage_key = grp
        st_rows = groups[grp]
        reachability = sorted(
            {_reachability_tag(st["stage_status"]) for st in st_rows}
        )
        policy_variants = _dedup_sort_canonical(
            [_project_stage_policy(st) for st in st_rows]
        )
        role_attempts = attempts_by_group_role.get(grp, {})
        hit_roles = hit_roles_by_group.get(grp, set())
        all_roles = sorted(set(role_attempts) | hit_roles)
        role_variants: list[dict[str, Any]] = []
        for role_key in all_roles:
            if role_key in role_attempts:
                variants = _dedup_sort_canonical(role_attempts[role_key])
            else:
                variants = [{"execution_source": "hit_only"}]
            role_variants.append(
                {"role_key": role_key, "variants": variants}
            )
        stage_configs.append(
            {
                "policy_variants": policy_variants,
                "reachability": reachability,
                "role_variants": role_variants,
                "stage_key": stage_key,
                "stage_order": stage_order,
            }
        )

    bp = run["budget_policy"]
    payload = {
        "budget_policy": {
            "max_turns": bp["max_turns"],
            "scenario_tool_cap": bp["scenario_tool_cap"],
            "turn_tool_cap": bp["turn_tool_cap"],
            "unit": bp["unit"],
        },
        "evidence_mode": run["evidence_mode"],
        "stage_configs": stage_configs,
        "workflow_profile": run["workflow_profile"],
        "workflow_version": run["workflow_version"],
    }
    return audit_common.canonical_json_digest(payload)


def run_receipt_digest(run: Row, children: Sequence[Row]) -> str:
    """Compute run_receipt_digest per semantics.md section 3."""
    stages, work_units, attempts, events = _classify_children(run, children)
    run_body = {
        k: _to_plain(v) for k, v in run.items() if k != "run_receipt_digest"
    }
    payload = {
        "attempts": [
            _to_plain(r) for r in sorted(attempts, key=attempt_sort_key)
        ],
        "events": [_to_plain(r) for r in sorted(events, key=event_sort_key)],
        "run": run_body,
        "stages": [_to_plain(r) for r in sorted(stages, key=stage_sort_key)],
        "work_units": [
            _to_plain(r) for r in sorted(work_units, key=work_unit_sort_key)
        ],
    }
    return audit_common.canonical_json_digest(payload)
