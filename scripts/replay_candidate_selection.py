"""Replay candidate selection from a candidate-snapshot v1 document.

Input is the contract JSON, or the tables expanded from it with their
manifest. Both paths re-validate the document with the independent
reader, replay rows by source_row_index in one step_seq order, assess
independently frozen historical evidence without inventing credentials,
and publish one verified batch of audit tables, expanded tables, and
provenance. A truncated_only snapshot never yields a selection rate or
position deltas.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from copy import deepcopy
import csv
from dataclasses import dataclass
import errno
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import candidate_snapshot_contract as csc
from scripts import candidate_snapshot_tsv as cst

SCHEMA_VERSION = 2
RULE_VERSION = "candidate-selection-v2"
OUTPUT_TOPIC = "candidate-selection"
TABLES_DIRNAME = "snapshot_tables"
PROVENANCE_NAME = "candidate_selection-provenance.json"

AUDIT_VERSION = 1
_AUDIT_ORIGINS = frozenset({"historical", "fresh_reproduction", "synthetic"})
_AUDIT_KEYS = frozenset(
    {
        "audit_version",
        "analysis_origin",
        "evidence_ref",
        "ownership_ref",
        "source_ref",
        "source_file_sha256",
        "data_version",
        "scope_flag",
        "snapshot_sha256",
        "expected_steps",
    }
)
_AUDIT_STEP_KEYS = frozenset(
    {
        "step_seq",
        "kind",
        "stage",
        "action",
        "source_row_index",
        "entity_id",
        "active_before",
        "active_after",
    }
)
_SCOPES = frozenset({"full_snapshot", "truncated_only"})
_EVENT_ACTIONS = frozenset({"keep", "exclude", "rerank", "deduplicate_alias"})
_BINDING_FIELDS = (
    "snapshot_sha256",
    "source_file_sha256",
    "source_ref",
    "data_version",
    "scope_flag",
)
_STEP_IDENTITY_FIELDS = (
    "kind",
    "stage",
    "action",
    "source_row_index",
    "entity_id",
)
_STEP_COUNT_FIELDS = ("active_before", "active_after")
_BUNDLE_KEYS = frozenset(
    {
        "document",
        "audit",
        "source_sha256",
        "summary",
        "rank_transitions",
        "added_items",
        "eliminated_items",
        "step_counts",
    }
)

STATE_SELECTED = "selected"
STATE_MANUALLY_ADDED = "manually_added"
STATE_EXCLUDED = "excluded"
STATE_ALIAS_DEDUPLICATED = "alias_deduplicated"
_REMOVAL_STATE = {
    "exclude": STATE_EXCLUDED,
    "deduplicate_alias": STATE_ALIAS_DEDUPLICATED,
}

SUMMARY_COLUMNS = (
    "snapshot_id",
    "snapshot_sha256",
    "scope_flag",
    "replay_status",
    "analysis_origin",
    "evidence_status",
    "evidence_ref",
    "history_eligible",
    "source_file_sha256",
    "data_version",
    "candidate_row_count",
    "distinct_candidate_entities",
    "pre_truncation_denominator",
    "alias_deduplicated_count",
    "excluded_count",
    "manual_additions_count",
    "snapshot_rows_dispatched",
    "manual_items_dispatched",
    "final_selected_count",
    "full_selection_rate",
    "rule_version",
)
TRANSITION_COLUMNS = (
    "origin",
    "source_row_index",
    "entity_id",
    "raw_id",
    "initial_rank",
    "initial_order",
    "dispatch_position",
    "position_delta",
    "score",
    "network_evidence",
    "tie_group",
    "final_state",
    "removal_step",
    "removal_reason",
    "evidence_status",
    "species",
    "study_status",
)
ADDED_COLUMNS = (
    "entity_id",
    "step_seq",
    "target_rank",
    "dispatch_position",
    "score",
    "network_evidence",
    "reason",
    "source_ref",
    "added_ts",
    "final_state",
    "evidence_status",
)
ELIMINATED_COLUMNS = (
    "origin",
    "source_row_index",
    "entity_id",
    "raw_id",
    "initial_rank",
    "removal_step",
    "removal_action",
    "removal_stage",
    "removal_reason",
    "evidence_status",
)
STEP_COLUMNS = (
    "step_seq",
    "kind",
    "stage",
    "action",
    "source_row_index",
    "entity_id",
    "reason",
    "active_before",
    "active_after",
)


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _canonical_snapshot_copy(doc: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(doc)
    out["candidates"].sort(key=lambda row: row["source_row_index"])
    out["filter_events"].sort(key=lambda row: row["step_seq"])
    out["manual_additions"].sort(key=lambda row: row["step_seq"])
    return out


def _validate_sha256_or_error(
    value: Any, *, code: str, path: str, nullable: bool = False
) -> str | None:
    if value is None and nullable:
        return None
    try:
        return audit_common.validate_sha256_hex(value)
    except ValueError as exc:
        raise csc.ContractError(code, path) from exc


def _validate_audit_step(step: Any, idx: int, seen_seqs: set[int]) -> None:
    where = f"expected_steps[{idx}]"
    if not isinstance(step, dict) or set(step) != _AUDIT_STEP_KEYS:
        raise csc.ContractError("audit_manifest_invalid", where)
    seq = step["step_seq"]
    if not _is_strict_int(seq) or seq < 1 or seq in seen_seqs:
        raise csc.ContractError("audit_manifest_invalid", f"{where}.step_seq")
    seen_seqs.add(seq)

    kind = step["kind"]
    stage = step["stage"]
    action = step["action"]
    row_index = step["source_row_index"]
    entity_id = step["entity_id"]
    if not isinstance(entity_id, str) or not entity_id:
        raise csc.ContractError("audit_manifest_invalid", f"{where}.entity_id")

    if kind == "manual":
        if action != "manual_add" or stage is not None or row_index is not None:
            raise csc.ContractError("audit_manifest_invalid", where)
    elif kind == "event":
        if (
            action not in _EVENT_ACTIONS
            or not isinstance(stage, str)
            or not stage
        ):
            raise csc.ContractError("audit_manifest_invalid", where)
        if row_index is not None and (
            not _is_strict_int(row_index) or row_index < 0
        ):
            raise csc.ContractError(
                "audit_manifest_invalid", f"{where}.source_row_index"
            )
    else:
        raise csc.ContractError("audit_manifest_invalid", f"{where}.kind")

    for count_field in _STEP_COUNT_FIELDS:
        val = step[count_field]
        if not _is_strict_int(val) or val < 0:
            raise csc.ContractError(
                "audit_manifest_invalid", f"{where}.{count_field}"
            )


def _parse_audit_manifest(raw: bytes) -> dict[str, Any]:
    try:
        record = audit_common.load_strict_json_bytes(raw)
    except audit_common.StrictJsonError as exc:
        raise csc.ContractError(
            "audit_manifest_invalid", "audit_manifest"
        ) from exc
    if not isinstance(record, dict) or set(record) != _AUDIT_KEYS:
        raise csc.ContractError("audit_manifest_invalid", "audit_manifest")
    if (
        not _is_strict_int(record["audit_version"])
        or record["audit_version"] != AUDIT_VERSION
    ):
        raise csc.ContractError(
            "audit_manifest_invalid", "audit_manifest.audit_version"
        )
    if (
        not isinstance(record["analysis_origin"], str)
        or record["analysis_origin"] not in _AUDIT_ORIGINS
    ):
        raise csc.ContractError(
            "audit_manifest_invalid", "audit_manifest.analysis_origin"
        )
    if (
        not isinstance(record["scope_flag"], str)
        or record["scope_flag"] not in _SCOPES
    ):
        raise csc.ContractError(
            "audit_manifest_invalid", "audit_manifest.scope_flag"
        )
    for field in ("evidence_ref", "ownership_ref", "source_ref", "data_version"):
        val = record[field]
        if val is not None and not isinstance(val, str):
            raise csc.ContractError(
                "audit_manifest_invalid", f"audit_manifest.{field}"
            )
    _validate_sha256_or_error(
        record["snapshot_sha256"],
        code="audit_manifest_invalid",
        path="audit_manifest.snapshot_sha256",
        nullable=False,
    )
    _validate_sha256_or_error(
        record["source_file_sha256"],
        code="audit_manifest_invalid",
        path="audit_manifest.source_file_sha256",
        nullable=True,
    )
    steps = record["expected_steps"]
    if steps is not None:
        if not isinstance(steps, list):
            raise csc.ContractError(
                "audit_manifest_invalid", "audit_manifest.expected_steps"
            )
        seen_seqs: set[int] = set()
        for idx, step in enumerate(steps):
            _validate_audit_step(step, idx, seen_seqs)
    return record


def _unmatched_entry(side: str, step: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "side": side,
        "step_seq": step["step_seq"],
        "kind": step["kind"],
        "stage": step["stage"],
        "action": step["action"],
        "source_row_index": step["source_row_index"],
        "entity_id": step["entity_id"],
    }


def _step_to_dict(step: csc.ReplayStep) -> dict[str, Any]:
    return {
        "step_seq": step.step_seq,
        "kind": step.kind,
        "stage": step.stage,
        "action": step.action,
        "source_row_index": step.source_row_index,
        "entity_id": step.entity_id,
        "active_before": step.active_before,
        "active_after": step.active_after,
    }


def _anomaly(
    code: str,
    field: str,
    *,
    step_seq: int | None = None,
    expected: Any = None,
    observed: Any = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "field": field,
        "step_seq": step_seq,
        "expected": expected,
        "observed": observed,
    }


def assess_historical_evidence(
    doc: dict[str, Any],
    trace: csc.ReplayTrace,
    *,
    audit_bytes: bytes | None,
    expected_audit_sha256: str | None,
) -> dict[str, Any]:
    """Compare independently reviewed evidence against one validated replay."""
    if audit_bytes is None and expected_audit_sha256 is None:
        return {
            "analysis_origin": "unknown",
            "evidence_status": audit_common.STATUS_UNVERIFIED,
            "evidence_ref": None,
            "anomalies": [
                _anomaly(
                    "missing_audit",
                    "audit_manifest",
                    expected="bound_audit_manifest",
                    observed=None,
                )
            ],
            "unmatched_records": [],
        }
    if audit_bytes is None or expected_audit_sha256 is None:
        missing = (
            "audit_manifest"
            if audit_bytes is None
            else "expected_audit_sha256"
        )
        raise csc.ContractError("audit_pair_required", missing)
    if not isinstance(audit_bytes, (bytes, bytearray)):
        raise csc.ContractError("audit_manifest_invalid", "audit_manifest")
    raw = bytes(audit_bytes)
    expected_hex = _validate_sha256_or_error(
        expected_audit_sha256,
        code="audit_manifest_invalid",
        path="expected_audit_sha256",
        nullable=False,
    )
    if audit_common.sha256_bytes(raw) != expected_hex:
        raise csc.ContractError("audit_digest_mismatch", "audit_manifest")

    record = _parse_audit_manifest(raw)
    anomalies: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []

    if not _is_non_empty_str(record["evidence_ref"]):
        anomalies.append(
            _anomaly(
                "missing_evidence",
                "evidence_ref",
                expected="non_empty_ref",
                observed=record["evidence_ref"],
            )
        )
    if not _is_non_empty_str(record["ownership_ref"]):
        anomalies.append(
            _anomaly(
                "missing_ownership",
                "ownership_ref",
                expected="non_empty_ref",
                observed=record["ownership_ref"],
            )
        )

    for field in _BINDING_FIELDS:
        if record[field] != doc[field]:
            anomalies.append(
                _anomaly(
                    "binding_mismatch",
                    field,
                    expected=record[field],
                    observed=doc[field],
                )
            )
    if record["analysis_origin"] == "historical":
        for field in ("source_ref", "data_version"):
            if not _is_non_empty_str(record[field]):
                anomalies.append(
                    _anomaly(
                        "missing_evidence",
                        field,
                        expected="non_empty_ref",
                        observed=record[field],
                    )
                )

    expected_steps = record["expected_steps"]
    if expected_steps is None:
        anomalies.append(
            _anomaly(
                "missing_steps",
                "expected_steps",
                expected="step_sequence",
                observed=None,
            )
        )
    else:
        expected_by_seq = {step["step_seq"]: step for step in expected_steps}
        observed_by_seq = {
            step.step_seq: _step_to_dict(step) for step in trace.steps
        }
        expected_stages = {
            step["stage"]
            for step in expected_steps
            if step["stage"] is not None
        }
        observed_stages = {
            step.stage for step in trace.steps if step.stage is not None
        }
        for stage in sorted(expected_stages - observed_stages):
            anomalies.append(
                _anomaly(
                    "missing_stage",
                    "stage",
                    expected=stage,
                    observed=None,
                )
            )

        for seq in sorted(set(expected_by_seq) | set(observed_by_seq)):
            exp = expected_by_seq.get(seq)
            obs = observed_by_seq.get(seq)
            if exp is not None and obs is None:
                unmatched.append(_unmatched_entry("expected_only", exp))
                anomalies.append(
                    _anomaly(
                        "step_mismatch",
                        "step_seq",
                        step_seq=seq,
                        expected=f"{exp['kind']}:{exp['action']}",
                        observed=None,
                    )
                )
                continue
            if exp is None and obs is not None:
                unmatched.append(_unmatched_entry("observed_only", obs))
                anomalies.append(
                    _anomaly(
                        "step_mismatch",
                        "step_seq",
                        step_seq=seq,
                        expected=None,
                        observed=f"{obs['kind']}:{obs['action']}",
                    )
                )
                continue
            assert exp is not None and obs is not None
            diff_identity = [
                field
                for field in _STEP_IDENTITY_FIELDS
                if exp[field] != obs[field]
            ]
            if diff_identity:
                unmatched.append(_unmatched_entry("expected_only", exp))
                unmatched.append(_unmatched_entry("observed_only", obs))
                for field in diff_identity:
                    anomalies.append(
                        _anomaly(
                            "step_mismatch",
                            field,
                            step_seq=seq,
                            expected=exp[field],
                            observed=obs[field],
                        )
                    )
            for field in _STEP_COUNT_FIELDS:
                if exp[field] != obs[field]:
                    anomalies.append(
                        _anomaly(
                            "count_mismatch",
                            field,
                            step_seq=seq,
                            expected=exp[field],
                            observed=obs[field],
                        )
                    )

    anomalies.sort(
        key=lambda item: (
            item["step_seq"] is not None,
            item["step_seq"] or 0,
            item["code"],
            item["field"],
            "" if item["expected"] is None else str(item["expected"]),
            "" if item["observed"] is None else str(item["observed"]),
        )
    )
    unmatched.sort(
        key=lambda item: (
            item["step_seq"],
            item["side"],
            item["kind"],
            "" if item["stage"] is None else item["stage"],
            item["action"],
            -1
            if item["source_row_index"] is None
            else item["source_row_index"],
            item["entity_id"],
        )
    )

    verified = (
        record["analysis_origin"] == "historical"
        and _is_non_empty_str(record["evidence_ref"])
        and _is_non_empty_str(record["ownership_ref"])
        and _is_non_empty_str(record["source_ref"])
        and _is_non_empty_str(record["data_version"])
        and expected_steps is not None
        and not anomalies
        and not unmatched
    )
    evidence_status = (
        audit_common.STATUS_VERIFIED
        if verified
        else audit_common.STATUS_UNVERIFIED
    )
    return {
        "analysis_origin": record["analysis_origin"],
        "evidence_status": evidence_status,
        "evidence_ref": record["evidence_ref"],
        "anomalies": anomalies,
        "unmatched_records": unmatched,
    }


def _historical_rates_allowed(
    audit: dict[str, Any], full: bool, total: int | None
) -> bool:
    return (
        audit["analysis_origin"] == "historical"
        and audit["evidence_status"] == audit_common.STATUS_VERIFIED
        and full
        and total is not None
        and total > 0
    )


def _project(
    validated: dict[str, Any],
    trace: csc.ReplayTrace,
    audit: dict[str, Any],
    categories: Mapping[str, tuple[str, str]],
) -> dict[str, Any]:
    full = validated["scope_flag"] == "full_snapshot"
    status = audit["evidence_status"]
    position = {item: pos for pos, item in enumerate(trace.final, start=1)}
    order = {item: pos for pos, item in enumerate(trace.initial, start=1)}
    removed = {
        (step.source_row_index, step.entity_id): step
        for step in trace.steps
        if step.action in _REMOVAL_STATE
    }

    transitions: list[dict[str, Any]] = []
    for row in sorted(
        validated["candidates"], key=lambda r: r["source_row_index"]
    ):
        item = (row["source_row_index"], row["entity_id"])
        step = removed.get(item)
        dispatch = position.get(item)
        delta = (
            dispatch - order[item]
            if full and dispatch is not None and row["initial_rank"] is not None
            else None
        )
        species, study = categories.get(row["entity_id"], ("", ""))
        transitions.append(
            {
                "origin": "snapshot",
                "source_row_index": row["source_row_index"],
                "entity_id": row["entity_id"],
                "raw_id": row["raw_id"],
                "initial_rank": row["initial_rank"],
                "initial_order": order[item],
                "dispatch_position": dispatch,
                "position_delta": delta,
                "score": row["score"],
                "network_evidence": row["network_evidence"],
                "tie_group": row["tie_group"],
                "final_state": (
                    _REMOVAL_STATE[step.action] if step else STATE_SELECTED
                ),
                "removal_step": step.step_seq if step else None,
                "removal_reason": step.reason if step else None,
                "evidence_status": status,
                "species": species,
                "study_status": study,
            }
        )

    added: list[dict[str, Any]] = []
    for manual in sorted(
        validated["manual_additions"], key=lambda m: m["step_seq"]
    ):
        item = (None, manual["entity_id"])
        step = removed.get(item)
        state = STATE_EXCLUDED if step else STATE_MANUALLY_ADDED
        species, study = categories.get(manual["entity_id"], ("", ""))
        transitions.append(
            {
                "origin": "manual_addition",
                "source_row_index": None,
                "entity_id": manual["entity_id"],
                "raw_id": None,
                "initial_rank": None,
                "initial_order": None,
                "dispatch_position": position.get(item),
                "position_delta": None,
                "score": manual["score"],
                "network_evidence": manual["network_evidence"],
                "tie_group": None,
                "final_state": state,
                "removal_step": step.step_seq if step else None,
                "removal_reason": step.reason if step else None,
                "evidence_status": status,
                "species": species,
                "study_status": study,
            }
        )
        added.append(
            {
                "entity_id": manual["entity_id"],
                "step_seq": manual["step_seq"],
                "target_rank": manual["target_rank"],
                "dispatch_position": position.get(item),
                "score": manual["score"],
                "network_evidence": manual["network_evidence"],
                "reason": manual["reason"],
                "source_ref": manual["source_ref"],
                "added_ts": manual["added_ts"],
                "final_state": state,
                "evidence_status": status,
            }
        )

    raw_ids = {
        r["source_row_index"]: r["raw_id"] for r in validated["candidates"]
    }
    ranks = {
        r["source_row_index"]: r["initial_rank"]
        for r in validated["candidates"]
    }
    eliminated = [
        {
            "origin": (
                "snapshot"
                if step.source_row_index is not None
                else "manual_addition"
            ),
            "source_row_index": step.source_row_index,
            "entity_id": step.entity_id,
            "raw_id": raw_ids.get(step.source_row_index),
            "initial_rank": ranks.get(step.source_row_index),
            "removal_step": step.step_seq,
            "removal_action": step.action,
            "removal_stage": step.stage,
            "removal_reason": step.reason,
            "evidence_status": status,
        }
        for step in trace.steps
        if step.action in _REMOVAL_STATE
    ]

    step_counts = [
        {
            "step_seq": step.step_seq,
            "kind": step.kind,
            "stage": step.stage,
            "action": step.action,
            "source_row_index": step.source_row_index,
            "entity_id": step.entity_id,
            "reason": step.reason,
            "active_before": step.active_before,
            "active_after": step.active_after,
        }
        for step in trace.steps
    ]

    rows_dispatched = sum(1 for idx, _ in trace.final if idx is not None)
    pre_total = validated["pre_truncation_total"]
    actions = [step.action for step in trace.steps]
    summary = {
        "snapshot_id": validated["snapshot_id"],
        "snapshot_sha256": validated["snapshot_sha256"],
        "scope_flag": validated["scope_flag"],
        "replay_status": "matched",
        "analysis_origin": audit["analysis_origin"],
        "evidence_status": status,
        "evidence_ref": audit["evidence_ref"],
        "history_eligible": _historical_rates_allowed(audit, full, pre_total),
        "source_file_sha256": validated["source_file_sha256"],
        "data_version": validated["data_version"],
        "candidate_row_count": len(validated["candidates"]),
        "distinct_candidate_entities": len(
            {r["entity_id"] for r in validated["candidates"]}
        ),
        "pre_truncation_denominator": pre_total if full else None,
        "alias_deduplicated_count": actions.count("deduplicate_alias"),
        "excluded_count": actions.count("exclude"),
        "manual_additions_count": len(validated["manual_additions"]),
        "snapshot_rows_dispatched": rows_dispatched,
        "manual_items_dispatched": len(trace.final) - rows_dispatched,
        "final_selected_count": len(trace.final),
        "full_selection_rate": (
            rows_dispatched / pre_total if full and pre_total else None
        ),
        "rule_version": RULE_VERSION,
    }
    return {
        "summary": summary,
        "rank_transitions": transitions,
        "added_items": added,
        "eliminated_items": eliminated,
        "step_counts": step_counts,
    }


def _decode_verified_payload(result: CandidateReplayResult) -> dict[str, Any]:
    if not isinstance(result, CandidateReplayResult):
        raise csc.ContractError("replay_result_mismatch", "result")
    payload = object.__getattribute__(result, "_payload")
    digest = object.__getattribute__(result, "_payload_sha256")
    if (
        not isinstance(payload, bytes)
        or not isinstance(digest, str)
        or audit_common.sha256_bytes(payload) != digest
    ):
        raise csc.ContractError("replay_result_mismatch", "payload_sha256")
    try:
        bundle = audit_common.load_strict_json_bytes(payload)
    except audit_common.StrictJsonError as exc:
        raise csc.ContractError("replay_result_mismatch", "payload") from exc
    if not isinstance(bundle, dict) or set(bundle) != _BUNDLE_KEYS:
        raise csc.ContractError("replay_result_mismatch", "payload")
    try:
        doc = csc.validate_candidate_snapshot_document(bundle["document"])
    except csc.ContractError as exc:
        raise csc.ContractError("replay_result_mismatch", "document") from exc
    summary = bundle["summary"]
    audit = bundle["audit"]
    if (
        not isinstance(summary, dict)
        or not isinstance(audit, dict)
        or not isinstance(bundle["source_sha256"], dict)
        or summary.get("snapshot_sha256") != doc["snapshot_sha256"]
        or summary.get("snapshot_id") != doc["snapshot_id"]
        or summary.get("scope_flag") != doc["scope_flag"]
        or summary.get("evidence_status") != audit.get("evidence_status")
        or summary.get("analysis_origin") != audit.get("analysis_origin")
    ):
        raise csc.ContractError("replay_result_mismatch", "summary")
    return bundle


@dataclass(frozen=True)
class CandidateReplayResult:
    """Immutable validated replay bundle with defensive copy accessors."""

    _payload: bytes
    _payload_sha256: str

    @property
    def document(self) -> dict[str, Any]:
        return _decode_verified_payload(self)["document"]

    @property
    def summary(self) -> dict[str, Any]:
        return _decode_verified_payload(self)["summary"]

    @property
    def audit(self) -> dict[str, Any]:
        return _decode_verified_payload(self)["audit"]

    @property
    def rank_transitions(self) -> list[dict[str, Any]]:
        return _decode_verified_payload(self)["rank_transitions"]

    @property
    def added_items(self) -> list[dict[str, Any]]:
        return _decode_verified_payload(self)["added_items"]

    @property
    def eliminated_items(self) -> list[dict[str, Any]]:
        return _decode_verified_payload(self)["eliminated_items"]

    @property
    def step_counts(self) -> list[dict[str, Any]]:
        return _decode_verified_payload(self)["step_counts"]


def _freeze_gene_categories(
    gene_categories: Mapping[str, tuple[str, str]] | None,
) -> dict[str, tuple[str, str]]:
    if gene_categories is None:
        return {}
    if not isinstance(gene_categories, Mapping):
        raise TypeError("gene_categories must be a mapping.")
    validated: list[tuple[str, tuple[str, str]]] = []
    for key, pair in gene_categories.items():
        if not isinstance(key, str):
            raise TypeError("gene_categories keys must be strings.")
        if not key:
            raise ValueError("gene_categories keys must be non-empty.")
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise TypeError(
                "gene_categories values must be 2-element (species, study) tuples."
            )
        species, study = pair
        if not isinstance(species, str) or not isinstance(study, str):
            raise TypeError(
                "gene_categories values must contain strings only."
            )
        validated.append((key, (species, study)))
    validated.sort(key=lambda item: item[0])
    return dict(validated)


def _build_replay_result(
    doc: dict[str, Any],
    *,
    gene_categories: Mapping[str, tuple[str, str]] | None,
    audit_bytes: bytes | None,
    expected_audit_sha256: str | None,
    bound_sources: Mapping[str, str],
) -> CandidateReplayResult:
    doc_copy = deepcopy(doc)
    validated = csc.validate_candidate_snapshot_document(doc_copy)
    frozen_categories = _freeze_gene_categories(gene_categories)
    trace = csc.trace_candidate_replay(validated)
    audit = assess_historical_evidence(
        validated,
        trace,
        audit_bytes=audit_bytes,
        expected_audit_sha256=expected_audit_sha256,
    )
    projected = _project(validated, trace, audit, frozen_categories)
    bundle = {
        "document": validated,
        "audit": audit,
        "source_sha256": dict(bound_sources),
        **projected,
    }
    payload = audit_common.canonical_json_bytes(bundle)
    return CandidateReplayResult(
        _payload=payload,
        _payload_sha256=audit_common.sha256_bytes(payload),
    )


def replay_candidate_selection(
    doc: dict[str, Any],
    *,
    gene_categories: Mapping[str, tuple[str, str]] | None = None,
    audit_bytes: bytes | None = None,
    expected_audit_sha256: str | None = None,
) -> CandidateReplayResult:
    """Freeze and validate inputs, replay by row, and assess evidence."""
    doc_copy = deepcopy(doc)
    validated = csc.validate_candidate_snapshot_document(doc_copy)
    frozen_categories = _freeze_gene_categories(gene_categories)
    bound_sources: dict[str, str] = {
        "snapshot_document": audit_common.canonical_json_digest(validated),
    }
    if gene_categories is not None:
        bound_sources["gene_categories_map"] = (
            audit_common.canonical_json_digest(frozen_categories)
        )
    if audit_bytes is not None and isinstance(audit_bytes, (bytes, bytearray)):
        bound_sources["audit_manifest"] = audit_common.sha256_bytes(
            bytes(audit_bytes)
        )
    return _build_replay_result(
        validated,
        gene_categories=frozen_categories,
        audit_bytes=audit_bytes,
        expected_audit_sha256=expected_audit_sha256,
        bound_sources=bound_sources,
    )


def _records_to_dataframe(
    records: list[dict[str, Any]], columns: Sequence[str]
) -> Any:
    import pandas as pd

    if not records:
        return pd.DataFrame(columns=list(columns))

    def cell(column: str, value: Any) -> Any:
        if value is None:
            return ""
        if column in {"score", "new_score"}:
            return audit_common.canonical_json_bytes(value).decode("ascii")
        return value

    normalized = [
        {col: cell(col, row.get(col)) for col in columns} for row in records
    ]
    return pd.DataFrame(normalized, columns=list(columns))


def _table_specs(
    bundle: Mapping[str, Any],
) -> tuple[tuple[str, list[dict[str, Any]], tuple[str, ...]], ...]:
    return (
        ("selection_summary.tsv", [bundle["summary"]], SUMMARY_COLUMNS),
        ("rank_transitions.tsv", bundle["rank_transitions"], TRANSITION_COLUMNS),
        ("added_items.tsv", bundle["added_items"], ADDED_COLUMNS),
        ("eliminated_items.tsv", bundle["eliminated_items"], ELIMINATED_COLUMNS),
        ("step_counts.tsv", bundle["step_counts"], STEP_COLUMNS),
    )


def _write_tables(
    bundle: Mapping[str, Any], isolated: Path
) -> tuple[dict[str, Path], dict[str, str]]:
    written: dict[str, Path] = {}
    digests: dict[str, str] = {}
    for filename, records, columns in _table_specs(bundle):
        target = isolated / filename
        frame = _records_to_dataframe(records, columns)
        digests[filename] = audit_common.write_tsv(frame, target)
        written[filename] = target

    tables = cst.write_candidate_snapshot_tables(
        bundle["document"], isolated / TABLES_DIRNAME
    )
    for name, path in tables.items():
        key = f"{TABLES_DIRNAME}.{name}"
        written[key] = path
        digests[key] = audit_common.sha256_file(path)

    return written, digests


def _verify_staged_tables(
    bundle: Mapping[str, Any],
    batch_dir: Path,
    staged_written: Mapping[str, Path],
    digests: Mapping[str, str],
) -> None:
    try:
        back = cst.read_candidate_snapshot_tables(batch_dir / TABLES_DIRNAME)
    except csc.ContractError as exc:
        raise csc.ContractError(
            "replay_result_mismatch", TABLES_DIRNAME
        ) from exc
    expected_canonical = audit_common.canonical_json_bytes(
        _canonical_snapshot_copy(bundle["document"])
    )
    observed_canonical = audit_common.canonical_json_bytes(
        _canonical_snapshot_copy(back)
    )
    if (
        observed_canonical != expected_canonical
        or back["top20_gene_ids"] != bundle["document"]["top20_gene_ids"]
        or back["snapshot_sha256"] != bundle["document"]["snapshot_sha256"]
    ):
        raise csc.ContractError("replay_result_mismatch", TABLES_DIRNAME)

    for filename, records, columns in _table_specs(bundle):
        path = batch_dir / filename
        old_limit = csv.field_size_limit()
        csv.field_size_limit(max(old_limit, path.stat().st_size))
        try:
            with path.open(encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle, delimiter="\t")
                rows = list(reader)
        finally:
            csv.field_size_limit(old_limit)
        if not rows or tuple(rows[0]) != columns or len(rows) - 1 != len(records):
            raise csc.ContractError("replay_result_mismatch", filename)

    for key, expected_digest in digests.items():
        if audit_common.sha256_file(staged_written[key]) != expected_digest:
            raise csc.ContractError("replay_result_mismatch", key)


def _verify_staged_provenance(
    bundle: Mapping[str, Any],
    batch_dir: Path,
    digests: Mapping[str, str],
) -> None:
    provenance_path = batch_dir / PROVENANCE_NAME
    try:
        prov = audit_common.load_strict_json_bytes(provenance_path.read_bytes())
    except (OSError, audit_common.StrictJsonError) as exc:
        raise csc.ContractError(
            "replay_result_mismatch", PROVENANCE_NAME
        ) from exc
    summary = bundle["summary"]
    audit = bundle["audit"]
    if (
        not isinstance(prov, dict)
        or prov.get("schema_version") != SCHEMA_VERSION
        or prov.get("rule_version") != RULE_VERSION
        or prov.get("mode") != audit["analysis_origin"]
        or prov.get("source_sha256") != bundle["source_sha256"]
        or prov.get("outputs") != dict(digests)
        or prov.get("snapshot_sha256") != summary["snapshot_sha256"]
        or prov.get("evidence_status") != audit["evidence_status"]
        or prov.get("history_eligible") != summary["history_eligible"]
        or prov.get("anomalies") != audit["anomalies"]
        or prov.get("unmatched_records") != audit["unmatched_records"]
    ):
        raise csc.ContractError("replay_result_mismatch", PROVENANCE_NAME)

    expected_rel = {
        *(filename for filename, _, _ in _table_specs(bundle)),
        *(f"{TABLES_DIRNAME}/{name}" for name in (*cst.TABLES, cst.MANIFEST_NAME)),
        PROVENANCE_NAME,
    }
    actual_rel = {
        path.relative_to(batch_dir).as_posix()
        for path in batch_dir.rglob("*")
        if path.is_file()
    }
    if actual_rel != expected_rel:
        raise csc.ContractError("replay_result_mismatch", "batch")


def _ensure_parents_tracked(parent: Path) -> list[Path]:
    missing: list[Path] = []
    cur = parent
    while not cur.exists():
        missing.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent
    created: list[Path] = []
    for path in reversed(missing):
        path.mkdir(parents=False, exist_ok=False)
        created.append(path)
    return created


def _cleanup_empty_parents(created: Sequence[Path]) -> None:
    for path in reversed(created):
        try:
            path.rmdir()
        except OSError:
            break


def write_replay_outputs(
    result: CandidateReplayResult,
    *,
    output_dir: Path,
    input_paths: Sequence[Path] = (),
    repo_root: Path = audit_common.REPO_ROOT,
) -> dict[str, Path]:
    """Verify result, stage one full batch, re-verify, and publish atomically."""
    bundle = _decode_verified_payload(result)
    isolated_target = audit_common.ensure_isolated_output_dir(
        output_dir,
        topic=OUTPUT_TOPIC,
        input_paths=input_paths,
        repo_root=repo_root,
        create=False,
    )
    if isolated_target.exists() or isolated_target.is_symlink():
        raise FileExistsError("Output directory already exists.")

    created_parents = _ensure_parents_tracked(isolated_target.parent)
    try:
        with TemporaryDirectory(
            prefix=".candidate-selection-", dir=isolated_target.parent
        ) as tmp_root:
            batch_dir = Path(tmp_root) / "batch"
            batch_dir.mkdir(parents=False, exist_ok=False)
            staged_written, digests = _write_tables(bundle, batch_dir)
            _verify_staged_tables(bundle, batch_dir, staged_written, digests)

            summary = bundle["summary"]
            audit = bundle["audit"]
            provenance_path = batch_dir / PROVENANCE_NAME
            audit_common.write_provenance(
                provenance_path,
                schema_version=SCHEMA_VERSION,
                rule_version=RULE_VERSION,
                mode=audit["analysis_origin"],
                source_sha256=bundle["source_sha256"],
                outputs=digests,
                denominators={
                    "pre_truncation_denominator": summary[
                        "pre_truncation_denominator"
                    ],
                    "snapshot_rows_dispatched": summary[
                        "snapshot_rows_dispatched"
                    ],
                    "manual_items_dispatched": summary[
                        "manual_items_dispatched"
                    ],
                    "final_selected_count": summary["final_selected_count"],
                    "full_selection_rate_computable": (
                        summary["full_selection_rate"] is not None
                    ),
                },
                exclusions={
                    "alias_deduplicated": summary["alias_deduplicated_count"],
                    "excluded": summary["excluded_count"],
                    "anomalies": len(audit["anomalies"]),
                    "unmatched_records": len(audit["unmatched_records"]),
                },
                extra={
                    "snapshot_id": summary["snapshot_id"],
                    "snapshot_sha256": summary["snapshot_sha256"],
                    "scope_flag": summary["scope_flag"],
                    "data_version": summary["data_version"],
                    "source_file_sha256": summary["source_file_sha256"],
                    "replay_status": summary["replay_status"],
                    "analysis_origin": audit["analysis_origin"],
                    "evidence_status": audit["evidence_status"],
                    "evidence_ref": audit["evidence_ref"],
                    "history_eligible": summary["history_eligible"],
                    "anomalies": audit["anomalies"],
                    "unmatched_records": audit["unmatched_records"],
                },
            )
            _verify_staged_provenance(bundle, batch_dir, digests)

            if isolated_target.exists() or isolated_target.is_symlink():
                raise FileExistsError("Output directory already exists.")
            os.rename(batch_dir, isolated_target)
    except BaseException:
        _cleanup_empty_parents(created_parents)
        raise

    published: dict[str, Path] = {}
    for key, staged_path in staged_written.items():
        published[key] = isolated_target / staged_path.relative_to(batch_dir)
    published[PROVENANCE_NAME] = isolated_target / PROVENANCE_NAME
    return published


def _load_gene_category_map(path: Path) -> dict[str, tuple[str, str]]:
    from scripts.freeze_fig2_gene_metrics import load_gene_categories

    frame = load_gene_categories(path)
    return {
        str(row.Gene): (str(row.Species), str(row.StudyStatus))
        for row in frame.itertuples(index=False)
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Replay candidate selection from a candidate-snapshot v1 document."
        ),
        allow_abbrev=False,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--snapshot-json",
        type=Path,
        help="candidate-snapshot v1 JSON document.",
    )
    source.add_argument(
        "--tsv-dir",
        type=Path,
        help="Directory of tables expanded from a snapshot, with manifest.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Fresh isolated directory for audit tables and provenance.",
    )
    parser.add_argument(
        "--expected-snapshot-sha256",
        default=None,
        help="Refuse the input unless its snapshot_sha256 equals this value.",
    )
    parser.add_argument(
        "--gene-categories",
        type=Path,
        default=None,
        help="Optional Species/Gene/StudyStatus TSV for annotation columns.",
    )
    parser.add_argument("--audit-manifest", type=Path)
    parser.add_argument("--expected-audit-sha256")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if (args.audit_manifest is None) != (
            args.expected_audit_sha256 is None
        ):
            missing = (
                "audit_manifest"
                if args.audit_manifest is None
                else "expected_audit_sha256"
            )
            raise csc.ContractError("audit_pair_required", missing)

        expected_snapshot = (
            _validate_sha256_or_error(
                args.expected_snapshot_sha256,
                code="expected_snapshot_mismatch",
                path="snapshot_sha256",
                nullable=False,
            )
            if args.expected_snapshot_sha256 is not None
            else None
        )
        expected_audit = (
            _validate_sha256_or_error(
                args.expected_audit_sha256,
                code="audit_manifest_invalid",
                path="expected_audit_sha256",
                nullable=False,
            )
            if args.expected_audit_sha256 is not None
            else None
        )

        primary_input = (
            args.snapshot_json
            if args.snapshot_json is not None
            else args.tsv_dir
        )
        input_paths: list[Path] = [primary_input]
        if args.gene_categories is not None:
            input_paths.append(args.gene_categories)
        if args.audit_manifest is not None:
            input_paths.append(args.audit_manifest)

        isolated_target = audit_common.ensure_isolated_output_dir(
            args.output_dir,
            topic=OUTPUT_TOPIC,
            input_paths=input_paths,
            create=False,
        )
        if isolated_target.exists() or isolated_target.is_symlink():
            raise FileExistsError("Output directory already exists.")

        bound_sources: dict[str, str] = {}
        categories: dict[str, tuple[str, str]] | None = None
        audit_bytes: bytes | None = None

        with TemporaryDirectory(prefix=".candidate-selection-in-") as tmp_in:
            stage = Path(tmp_in)
            if args.snapshot_json is not None:
                raw_snapshot = args.snapshot_json.read_bytes()
                bound_sources["snapshot_json"] = audit_common.sha256_bytes(
                    raw_snapshot
                )
                staged_json = stage / "snapshot.json"
                staged_json.write_bytes(raw_snapshot)
                doc = csc.load_candidate_snapshot_document(staged_json)
            else:
                tsv_stat = args.tsv_dir.stat()
                if not stat.S_ISDIR(tsv_stat.st_mode):
                    raise NotADirectoryError(
                        errno.ENOTDIR, os.strerror(errno.ENOTDIR)
                    )
                tsv_stage = stage / TABLES_DIRNAME
                tsv_stage.mkdir(parents=False, exist_ok=False)
                for filename in (cst.MANIFEST_NAME, *cst.TABLES):
                    src_file = args.tsv_dir / filename
                    if src_file.is_file():
                        data = src_file.read_bytes()
                        bound_sources[f"{TABLES_DIRNAME}.{filename}"] = (
                            audit_common.sha256_bytes(data)
                        )
                        (tsv_stage / filename).write_bytes(data)
                doc = cst.read_candidate_snapshot_tables(tsv_stage)

            if (
                expected_snapshot is not None
                and doc["snapshot_sha256"] != expected_snapshot
            ):
                raise csc.ContractError(
                    "expected_snapshot_mismatch", "snapshot_sha256"
                )

            if args.gene_categories is not None:
                raw_categories = args.gene_categories.read_bytes()
                bound_sources["gene_categories"] = audit_common.sha256_bytes(
                    raw_categories
                )
                staged_categories = stage / "gene_categories.tsv"
                staged_categories.write_bytes(raw_categories)
                categories = _load_gene_category_map(staged_categories)

            if args.audit_manifest is not None:
                audit_bytes = args.audit_manifest.read_bytes()
                bound_sources["audit_manifest"] = audit_common.sha256_bytes(
                    audit_bytes
                )

        result = _build_replay_result(
            doc,
            gene_categories=categories,
            audit_bytes=audit_bytes,
            expected_audit_sha256=expected_audit,
            bound_sources=bound_sources,
        )
        write_replay_outputs(
            result,
            output_dir=args.output_dir,
            input_paths=input_paths,
        )
    except csc.ContractError as exc:
        print(f"contract error: {exc.code} at {exc.path}", file=sys.stderr)
        return 2
    except (ValueError, FileExistsError) as exc:
        print(f"validation error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(
            f"io error: {exc.strerror or type(exc).__name__}", file=sys.stderr
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
