"""Independent reader for the candidate-snapshot v1 contract.

Implements the vendored pack's semantics.md without sharing code with
the producer: strict parse, closed field sets, scope and alias rules,
canonical digest, and row-keyed replay over one step_seq order.
"""

from __future__ import annotations

from dataclasses import dataclass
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

MAX_DISPATCH = 20
_HEX64 = re.compile(r"[a-f0-9]{64}")
_HEX16 = re.compile(r"[a-f0-9]{16}")
_TS = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", re.ASCII
)
_SCOPES = {"full_snapshot", "truncated_only"}
_ACTIONS = {"keep", "exclude", "rerank", "deduplicate_alias"}

# field -> (kind, nullable)
_TOP = {
    "schema_version": ("int", False),
    "snapshot_id": ("str", False),
    "scope_flag": ("str", False),
    "pre_truncation_total": ("int", True),
    "data_version": ("str", True),
    "source_file_sha256": ("str", True),
    "source_ref": ("str", True),
    "missing_scope_note": ("str", True),
    "alias_dedup_map": ("object", False),
    "candidates": ("array", False),
    "filter_events": ("array", False),
    "manual_additions": ("array", False),
    "top20_gene_ids": ("array", False),
    "snapshot_sha256": ("str", False),
}
_ROW = {
    "source_row_index": ("int", False),
    "entity_id": ("str", False),
    "raw_id": ("str", False),
    "initial_rank": ("int", True),
    "score": ("number", True),
    "network_evidence": ("str", True),
    "tie_group": ("str", True),
}
_EVENT = {
    "step_seq": ("int", False),
    "stage": ("str", False),
    "source_row_index": ("int", True),
    "entity_id": ("str", False),
    "action": ("str", False),
    "reason": ("str", True),
    "new_rank": ("int", True),
    "new_score": ("number", True),
}
_MANUAL = {
    "entity_id": ("str", False),
    "reason": ("str", False),
    "source_ref": ("str", False),
    "added_ts": ("str", False),
    "step_seq": ("int", False),
    "target_rank": ("int", True),
    "score": ("number", True),
    "network_evidence": ("str", True),
}


class ContractError(ValueError):
    """Contract violation with a stable code and a field path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


ReplayItem = tuple[int | None, str]


@dataclass(frozen=True)
class ReplayStep:
    """One applied operation, in step_seq order."""

    step_seq: int
    kind: str
    action: str
    stage: str | None
    source_row_index: int | None
    entity_id: str
    reason: str | None
    active_before: int
    active_after: int


@dataclass(frozen=True)
class ReplayTrace:
    """Initial order, every applied step, and the dispatched items."""

    initial: tuple[ReplayItem, ...]
    steps: tuple[ReplayStep, ...]
    final: tuple[ReplayItem, ...]


def _kind_ok(value: Any, kind: str) -> bool:
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            return True
        return isinstance(value, float) and math.isfinite(value)
    if kind == "str":
        return isinstance(value, str)
    if kind == "object":
        return isinstance(value, dict)
    return isinstance(value, list)


def _fields(obj: Any, spec: dict[str, tuple[str, bool]], path: str) -> None:
    if not isinstance(obj, dict) or set(obj) != set(spec):
        raise ContractError("schema", path)
    for key, (kind, nullable) in spec.items():
        value = obj[key]
        if value is None and nullable:
            continue
        if not _kind_ok(value, kind):
            raise ContractError("schema", f"{path}.{key}")


def _min(value: Any, low: int, path: str) -> None:
    if value is not None and value < low:
        raise ContractError("schema", path)


def _check_shape(doc: Any) -> None:
    _fields(doc, _TOP, "$")
    if doc["schema_version"] != 1 or doc["scope_flag"] not in _SCOPES:
        raise ContractError("schema", "$.schema_version|scope_flag")
    if not _HEX16.fullmatch(doc["snapshot_id"]):
        raise ContractError("schema", "$.snapshot_id")
    for key in ("snapshot_sha256", "source_file_sha256"):
        if doc[key] is not None and not _HEX64.fullmatch(doc[key]):
            raise ContractError("schema", f"$.{key}")
    _min(doc["pre_truncation_total"], 0, "$.pre_truncation_total")
    if not all(
        isinstance(k, str) and isinstance(v, str)
        for k, v in doc["alias_dedup_map"].items()
    ):
        raise ContractError("schema", "$.alias_dedup_map")
    ids = doc["top20_gene_ids"]
    if len(ids) > MAX_DISPATCH or not all(isinstance(i, str) for i in ids):
        raise ContractError("schema", "$.top20_gene_ids")
    for i, row in enumerate(doc["candidates"]):
        p = f"$.candidates[{i}]"
        _fields(row, _ROW, p)
        _min(row["source_row_index"], 0, p)
        _min(row["initial_rank"], 1, p)
        if not row["entity_id"] or not row["raw_id"]:
            raise ContractError("schema", p)
    for i, ev in enumerate(doc["filter_events"]):
        p = f"$.filter_events[{i}]"
        _fields(ev, _EVENT, p)
        if ev["action"] not in _ACTIONS or not ev["entity_id"]:
            raise ContractError("schema", p)
        if not ev["stage"]:
            raise ContractError("schema", p)
        _min(ev["step_seq"], 1, p)
        _min(ev["source_row_index"], 0, p)
        _min(ev["new_rank"], 1, p)
    for i, m in enumerate(doc["manual_additions"]):
        p = f"$.manual_additions[{i}]"
        _fields(m, _MANUAL, p)
        if not (m["entity_id"] and m["reason"] and m["source_ref"]):
            raise ContractError("schema", p)
        if not _TS.fullmatch(m["added_ts"]):
            raise ContractError("schema", p)
        _min(m["step_seq"], 1, p)
        _min(m["target_rank"], 1, p)


def compute_candidate_snapshot_sha256(doc: dict[str, Any]) -> str:
    """Compute canonical SHA-256 over the snapshot body."""
    body = {
        k: v
        for k, v in doc.items()
        if k not in ("snapshot_id", "snapshot_sha256")
    }
    body["candidates"] = sorted(
        body["candidates"], key=lambda r: r["source_row_index"]
    )
    body["filter_events"] = sorted(
        body["filter_events"], key=lambda e: e["step_seq"]
    )
    body["manual_additions"] = sorted(
        body["manual_additions"], key=lambda m: m["step_seq"]
    )
    return audit_common.canonical_json_digest(body)


def _apply_manual(
    op: dict[str, Any],
    work: list[ReplayItem],
    known: set[str],
    path: str,
) -> None:
    entity = op["entity_id"]
    if entity in known:
        raise ContractError("manual_entity_exists", path)
    known.add(entity)
    target = op["target_rank"]
    if target is None:
        work.append((None, entity))
    elif 1 <= target <= len(work) + 1:
        work.insert(target - 1, (None, entity))
    else:
        raise ContractError("target_rank_out_of_range", path)


def _apply_event(
    op: dict[str, Any],
    work: list[ReplayItem],
    rows: dict[int, dict[str, Any]],
    path: str,
) -> None:
    row_index = op["source_row_index"]
    if row_index is not None and (
        row_index not in rows
        or rows[row_index]["entity_id"] != op["entity_id"]
    ):
        raise ContractError("row_entity_mismatch", path)
    item = (row_index, op["entity_id"])
    if item not in work:
        raise ContractError("item_not_in_list", path)
    action = op["action"]
    if action == "keep":
        return
    if action == "rerank":
        new_rank = op["new_rank"]
        if new_rank is None or not 1 <= new_rank <= len(work):
            raise ContractError("new_rank_out_of_range", path)
        work.remove(item)
        work.insert(new_rank - 1, item)
        return
    if action == "deduplicate_alias":
        if row_index is None:
            raise ContractError("dedup_requires_row", path)
        if not any(
            other[1] == item[1]
            and other != item
            and other[0] is not None
            for other in work
        ):
            raise ContractError("dedup_without_survivor", path)
    work.remove(item)


def trace_candidate_replay(doc: dict[str, Any]) -> ReplayTrace:
    """Replay both operation kinds in step_seq order, recording each."""
    rows = {r["source_row_index"]: r for r in doc["candidates"]}
    if len(rows) != len(doc["candidates"]):
        raise ContractError("duplicate_source_row_index", "candidates")
    ops = sorted(
        [("event", e) for e in doc["filter_events"]]
        + [("manual", m) for m in doc["manual_additions"]],
        key=lambda pair: pair[1]["step_seq"],
    )
    if [op["step_seq"] for _, op in ops] != list(range(1, len(ops) + 1)):
        raise ContractError("step_seq_not_contiguous", "step_seq")
    ordered = sorted(
        doc["candidates"],
        key=lambda r: (
            r["initial_rank"] is None,
            r["initial_rank"] or 0,
            r["source_row_index"],
        ),
    )
    work: list[ReplayItem] = [
        (r["source_row_index"], r["entity_id"]) for r in ordered
    ]
    initial = tuple(work)
    known = {r["entity_id"] for r in doc["candidates"]}
    steps: list[ReplayStep] = []
    for kind, op in ops:
        path = f"step_seq[{op['step_seq']}]"
        before = len(work)
        if kind == "manual":
            _apply_manual(op, work, known, path)
            steps.append(
                ReplayStep(
                    step_seq=op["step_seq"],
                    kind="manual",
                    action="manual_add",
                    stage=None,
                    source_row_index=None,
                    entity_id=op["entity_id"],
                    reason=op["reason"],
                    active_before=before,
                    active_after=len(work),
                )
            )
            continue
        _apply_event(op, work, rows, path)
        steps.append(
            ReplayStep(
                step_seq=op["step_seq"],
                kind="event",
                action=op["action"],
                stage=op["stage"],
                source_row_index=op["source_row_index"],
                entity_id=op["entity_id"],
                reason=op["reason"],
                active_before=before,
                active_after=len(work),
            )
        )
    final = tuple(work)
    entities = [entity for _, entity in final]
    if len(entities) != len(set(entities)):
        raise ContractError("duplicate_after_replay", "top20_gene_ids")
    if len(entities) > MAX_DISPATCH:
        raise ContractError("dispatch_over_limit", "top20_gene_ids")
    return ReplayTrace(initial=initial, steps=tuple(steps), final=final)


def replay_candidate_snapshot(doc: dict[str, Any]) -> list[str]:
    """Replay filter events and manual additions in step_seq order."""
    return [entity for _, entity in trace_candidate_replay(doc).final]


def _check_rules(doc: dict[str, Any]) -> None:
    if doc["scope_flag"] == "full_snapshot":
        if doc["pre_truncation_total"] != len(doc["candidates"]):
            raise ContractError(
                "pre_truncation_total_mismatch", "pre_truncation_total"
            )
        if not doc["source_ref"]:
            raise ContractError(
                "full_snapshot_requires_source_ref", "source_ref"
            )
        if doc["missing_scope_note"] is not None:
            raise ContractError(
                "full_snapshot_has_missing_note", "missing_scope_note"
            )
    elif not doc["missing_scope_note"]:
        raise ContractError(
            "truncated_requires_missing_note", "missing_scope_note"
        )
    entities = {r["entity_id"] for r in doc["candidates"]}
    for alias, target in sorted(doc["alias_dedup_map"].items()):
        if target not in entities or alias == target:
            raise ContractError(
                "alias_target_unknown", f"alias_dedup_map.{alias}"
            )
    if doc["snapshot_sha256"] != compute_candidate_snapshot_sha256(doc):
        raise ContractError("snapshot_sha256_mismatch", "snapshot_sha256")
    if doc["snapshot_id"] != doc["snapshot_sha256"][:16]:
        raise ContractError("snapshot_id_mismatch", "snapshot_id")
    if replay_candidate_snapshot(doc) != doc["top20_gene_ids"]:
        raise ContractError("top20_mismatch", "top20_gene_ids")


def validate_candidate_snapshot_document(doc: Any) -> dict[str, Any]:
    """Run every shape and rule check on a parsed document."""
    _check_shape(doc)
    _check_rules(doc)
    return doc


def load_candidate_snapshot_document(path: Path) -> dict[str, Any]:
    """Parse and fully validate one snapshot document."""
    try:
        doc = audit_common.load_strict_json_bytes(Path(path).read_bytes())
    except audit_common.StrictJsonError as exc:
        code = (
            "duplicate_key"
            if str(exc).startswith("duplicate key:")
            else "invalid_json"
        )
        raise ContractError(code, "$") from exc
    return validate_candidate_snapshot_document(doc)
