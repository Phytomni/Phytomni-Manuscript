"""Cross-repo C3 v2 exchange, blind adjudication, and tampering tests.

Runs in standalone mode against approved vendored G2 claim-evidence/v2 fixtures
when C3_EXCHANGE_DIR is unset, and fails closed in joint mode when
C3_EXCHANGE_DIR is set. Zero Phytomni-Bot imports are permitted.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Mapping
import copy
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Any

import pytest

from scripts import audit_common
from scripts import c3_blind
from scripts import c3_capture
from scripts import c3_contract as c3
from scripts import c3_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = (
    REPO_ROOT / "tests" / "fixtures" / "contracts" / "bot" / "claim-evidence" / "v2"
)
LOCK_PATH = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "contracts"
    / "bot"
    / "claim-evidence"
    / "v2.lock.json"
)
EXPECTED_G2_MANIFEST_SHA256 = (
    "42256b0015f75e91e1ce9ef3236a4654595b23eb60b61e6b00cd4e3a2e1e1e38"
)
EXPORT_RELPATH = "exports/combined_export.jsonl"
_HEX40_RE = re.compile(r"^[a-f0-9]{40}$")
_HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
_FORBIDDEN_BLIND_TOKENS = (
    "evidence_status",
    "source_scope",
    "verification_origin",
    "inaccessible_reason",
    "has_conflict",
)
_ENVELOPE_KEYS = frozenset(
    {
        "schema_version",
        "delivery_state",
        "bundle",
        "transport_metadata",
        "claim_evidence_ref",
        "unavailable_reason",
    }
)
_EXPECTED_METRIC_KEYS = (
    "primary_sample_count",
    "unverified_count",
    "archived_count",
    "supplement_count",
    "recheck_count",
    "target_in_scope_claims",
    "workflow_completed_claims",
    "e1_no_checkable_material_claims",
    "d32_completed_claims",
    "original_citation_supported",
    "original_citation_total",
    "paired_supplement_newly_supported",
    "paired_supplement_denominator",
    "s4_empty_sample_count",
    "s5_unsupported_null_doc_rows",
    "s19_bundle_size_bytes_gt_16384",
)
_EXCLUSIVE_FLAGS = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)


def _canon(obj: Any) -> bytes:
    return audit_common.canonical_json_bytes(obj)


def _sha256_text(text: str) -> str:
    return audit_common.sha256_bytes(text.encode("utf-8"))


def _verify_g2_lock() -> dict[str, Any]:
    lock = c3.verify_vendored_pack(PACK_DIR, LOCK_PATH)
    manifest_sha = audit_common.sha256_file(PACK_DIR / "MANIFEST.sha256")
    if (
        lock["manifest_sha256"] != EXPECTED_G2_MANIFEST_SHA256
        or manifest_sha != EXPECTED_G2_MANIFEST_SHA256
    ):
        raise ValueError("Vendored G2 MANIFEST.sha256 disagrees with frozen pin")
    return lock


def _resolve_safe_subfile(base_dir: Path, relpath: str) -> Path:
    if not isinstance(relpath, str) or not relpath.strip() or "\x00" in relpath:
        raise ValueError(f"Invalid relative artifact path: {relpath!r}")
    if "\\" in relpath or relpath.startswith("/"):
        raise ValueError(f"Artifact path must be relative POSIX: {relpath!r}")
    parts = Path(relpath).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Artifact path traversal rejected: {relpath!r}")
    audit_common.reject_symlink_components(base_dir)
    base_resolved = base_dir.resolve(strict=True)
    candidate = base_dir / relpath
    audit_common.reject_symlink_components(candidate)
    if candidate.is_symlink():
        raise ValueError(f"Artifact symlink rejected: {relpath!r}")
    target = candidate.resolve(strict=True)
    if target == base_resolved or not target.is_relative_to(base_resolved):
        raise ValueError(f"Artifact escapes base directory: {relpath!r}")
    if not target.is_file():
        raise FileNotFoundError(f"Artifact is not a regular file: {relpath!r}")
    return target


def _write_json(path: Path, payload: Any) -> tuple[int, str]:
    raw = _canon(payload) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    canon_raw = _canon(payload)
    return len(canon_raw), audit_common.sha256_bytes(canon_raw)


def _write_exclusive_json(path: Path, payload: Any) -> None:
    encoded = (
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    audit_common.reject_symlink_components(path)
    fd = os.open(path, _EXCLUSIVE_FLAGS, 0o644)
    try:
        view = memoryview(encoded)
        offset = 0
        while offset < len(view):
            written = os.write(fd, view[offset:])
            if written <= 0:
                raise OSError("Short write while writing manuscript manifest")
            offset += written
        os.fsync(fd)
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise
    finally:
        os.close(fd)


def _bundle_to_jsonl_lines(
    bundle: Mapping[str, Any],
    *,
    batch_id: str,
    record_seq: int,
    provenance_scope: str,
) -> list[bytes]:
    digest = audit_common.sha256_bytes(_canon(bundle))
    state = (
        "empty"
        if bundle["claim_count"] == 0 and bundle["row_count"] == 0
        else "present"
    )
    lines: list[dict[str, Any]] = [
        {
            "schema_version": 2,
            "batch_id": batch_id,
            "record_seq": record_seq,
            "line_seq": 1,
            "provenance_scope": provenance_scope,
            "bundle_state": state,
            "line_type": "header",
            "answer_identity": bundle["answer_identity"],
            "verification_id": bundle["verification_id"],
            "record_kind": bundle["record_kind"],
            "parent_verification_id": bundle["parent_verification_id"],
            "inventory_status": bundle["inventory_status"],
            "verification_status": bundle["verification_status"],
            "incomplete_reason": bundle["incomplete_reason"],
            "claim_count": bundle["claim_count"],
            "row_count": bundle["row_count"],
            "content_sha256": digest,
        }
    ]
    seq = 1
    for claim in bundle["claim_inventory"]:
        seq += 1
        lines.append(
            {
                "schema_version": 2,
                "batch_id": batch_id,
                "record_seq": record_seq,
                "line_seq": seq,
                "provenance_scope": provenance_scope,
                "bundle_state": state,
                "line_type": "claim",
                "verification_id": bundle["verification_id"],
                "claim": claim,
            }
        )
    for row in bundle["claim_evidence"]:
        seq += 1
        lines.append(
            {
                "schema_version": 2,
                "batch_id": batch_id,
                "record_seq": record_seq,
                "line_seq": seq,
                "provenance_scope": provenance_scope,
                "bundle_state": state,
                "line_type": "evidence",
                "verification_id": bundle["verification_id"],
                "evidence": row,
            }
        )
    seq += 1
    lines.append(
        {
            "schema_version": 2,
            "batch_id": batch_id,
            "record_seq": record_seq,
            "line_seq": seq,
            "provenance_scope": provenance_scope,
            "bundle_state": state,
            "line_type": "end",
            "verification_id": bundle["verification_id"],
            "claim_count": bundle["claim_count"],
            "row_count": bundle["row_count"],
            "line_count": seq,
            "content_sha256": digest,
        }
    )
    return [_canon(line) for line in lines]


def _unverified_to_jsonl_lines(
    env: Mapping[str, Any],
    *,
    batch_id: str,
    record_seq: int,
    provenance_scope: str,
) -> list[bytes]:
    header = {
        "schema_version": 2,
        "batch_id": batch_id,
        "record_seq": record_seq,
        "line_seq": 1,
        "provenance_scope": provenance_scope,
        "bundle_state": "unverified",
        "line_type": "header",
        "answer_identity": env["answer_identity"],
        "verification_id": None,
        "record_kind": None,
        "parent_verification_id": None,
        "inventory_status": "not_collected",
        "verification_status": "not_requested",
        "incomplete_reason": env["reason"],
        "claim_count": 0,
        "row_count": 0,
        "content_sha256": None,
    }
    end = {
        "schema_version": 2,
        "batch_id": batch_id,
        "record_seq": record_seq,
        "line_seq": 2,
        "provenance_scope": provenance_scope,
        "bundle_state": "unverified",
        "line_type": "end",
        "verification_id": None,
        "claim_count": 0,
        "row_count": 0,
        "line_count": 2,
        "content_sha256": None,
    }
    return [_canon(header), _canon(end)]


def _make_evidence_ref(bundle: Mapping[str, Any], view_id: str) -> dict[str, Any]:
    raw = _canon(bundle)
    return {
        "kind": "artifact",
        "id": f"art-{bundle['verification_id']}",
        "artifact_type": "claim_evidence",
        "schema_version": 2,
        "answer_identity": bundle["answer_identity"],
        "verification_id": bundle["verification_id"],
        "view_id": view_id,
        "claim_count": bundle["claim_count"],
        "row_count": bundle["row_count"],
        "size_bytes": len(raw),
        "content_sha256": audit_common.sha256_bytes(raw),
    }


def _make_delivery_envelope(
    bundle: Mapping[str, Any], view_id: str
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "delivery_state": "reference",
        "bundle": None,
        "transport_metadata": None,
        "claim_evidence_ref": _make_evidence_ref(bundle, view_id),
        "unavailable_reason": None,
    }


def _make_evidence_page(
    bundle: Mapping[str, Any],
    *,
    view: str,
    view_id: str,
    items: list[dict[str, Any]],
    claim_id: str | None = None,
) -> dict[str, Any]:
    digest = audit_common.sha256_bytes(_canon(bundle))
    body: dict[str, Any] = {
        "schema_version": 2,
        "view": view,
        "claim_id": claim_id,
        "answer_identity": bundle["answer_identity"],
        "verification_id": bundle["verification_id"],
        "content_sha256": digest,
        "view_id": view_id,
        "offset": 0,
        "limit": max(1, len(items)),
        "total": len(items),
        "items": items,
        "next_cursor": None,
    }
    body["page_sha256"] = audit_common.canonical_json_digest(body)
    return body


def _make_bundle(
    *,
    execution_id: str,
    message_id: str,
    output_revision: int,
    answer_text: str,
    verification_id: str,
    record_kind: str = "initial",
    parent_verification_id: str | None = None,
    scope_summary: str = "All key claims in target scope.",
    inventory_status: str = "complete",
    verification_status: str = "complete",
    incomplete_reason: str | None = None,
    material_summary: list[dict[str, Any]],
    claims: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    bundle = {
        "schema_version": 2,
        "answer_identity": {
            "kind": "v2",
            "execution_id": execution_id,
            "message_id": message_id,
            "output_revision": output_revision,
            "answer_sha256": _sha256_text(answer_text),
        },
        "verification_id": verification_id,
        "record_kind": record_kind,
        "parent_verification_id": parent_verification_id,
        "scope_summary": scope_summary,
        "inventory_status": inventory_status,
        "verification_status": verification_status,
        "incomplete_reason": incomplete_reason,
        "claim_count": len(claims),
        "row_count": len(evidence),
        "material_summary": material_summary,
        "claim_inventory": claims,
        "claim_evidence": evidence,
    }
    return c3.read_bundle(_canon(bundle), answer_text=answer_text)


def _long_context_with_281_negation(doc_tag: str) -> tuple[str, str]:
    prefix = f"🌾水稻{doc_tag}实验表明OsSYN1在干旱条件下促进茎秆伸长。"
    pad_len = 280 - len(prefix)
    assert pad_len > 0
    head = prefix + ("稳" * pad_len)
    assert len(head) == 280
    tail = f"NOT observed in {doc_tag} replicate trials; 否定：该效应在重复实验中未成立。"
    full = head + tail
    assert len(full) > 300
    assert full[280:283] == "NOT"
    return full, tail


def _build_standalone_exchange(exchange_root: Path, g2_lock: dict[str, Any]) -> None:
    """Build a synthetic Bot+Web exchange directory from vendored G2 vectors."""
    bot_dir = exchange_root / "bot"
    web_dir = exchange_root / "web"
    (bot_dir / "bundles").mkdir(parents=True, exist_ok=True)
    (bot_dir / "events").mkdir(parents=True, exist_ok=True)
    (bot_dir / "pages").mkdir(parents=True, exist_ok=True)
    (web_dir / "exports").mkdir(parents=True, exist_ok=True)

    vectors = json.loads((PACK_DIR / "expected" / "vectors.json").read_text("utf-8"))
    answers = vectors["answers"]

    s4_empty = c3.read_bundle(
        (PACK_DIR / "fixtures" / "valid" / "empty_inventory_bundle.json").read_bytes(),
        answer_text=answers["empty_v2"],
    )
    s5_bundle = c3.read_bundle(
        (
            PACK_DIR
            / "fixtures"
            / "valid"
            / "s5_contradict_and_unsupported_bundle.json"
        ).read_bytes(),
        answer_text=answers["s5_v2"],
    )
    s6_env = c3.read_legacy_uncollected(
        (PACK_DIR / "fixtures" / "valid" / "s6_legacy_uncollected.json").read_bytes()
    )
    s19_recipe = json.loads(
        (PACK_DIR / "fixtures" / "valid" / "s19_size_boundary_recipe.json").read_text(
            "utf-8"
        )
    )
    s19_bundle = c3.reconstruct_s19_bundle(
        (PACK_DIR / "fixtures" / "valid" / "s19_size_boundary_recipe.json").read_bytes()
    )
    s20_rev1 = c3.read_bundle(
        (
            PACK_DIR / "fixtures" / "valid" / "s20_cross_revision_bundle_rev1.json"
        ).read_bytes(),
        answer_text=answers["s20_rev1"],
    )
    s20_rev2 = c3.read_bundle(
        (
            PACK_DIR / "fixtures" / "valid" / "s20_cross_revision_bundle_rev2.json"
        ).read_bytes(),
        answer_text=answers["s20_rev2"],
    )

    a01_full_ctx, _ = _long_context_with_281_negation("A01")
    a01_answer = "OsSYN1 regulates grain filling [1]. OsSYN1 alters tillering [1]."
    a01_bundle = _make_bundle(
        execution_id="exec-a01-001",
        message_id="msg-a01-001",
        output_revision=1,
        answer_text=a01_answer,
        verification_id="ver-a01-001",
        material_summary=[
            {
                "doc_id": "doc-a01-full",
                "version": "v2025.09",
                "version_source": "upstream",
                "version_byte_length": None,
                "material_type": "paper",
                "source_channels": ["retrieval"],
                "acquisition_scope": "full_text",
            }
        ],
        claims=[
            {
                "claim_id": "claim-a01-001",
                "text": "OsSYN1 regulates grain filling and tillering.",
                "qualifiers": ["field"],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-a01-001",
                        "quote": "OsSYN1 regulates grain filling [1].",
                        "context": a01_answer,
                        "start": 0,
                        "end": 35,
                        "section_id": "sec-results",
                        "candidate_locators": [],
                        "original_citations": [
                            {
                                "citation_ref": "[1]",
                                "doc_id": "doc-a01-full",
                                "version": "v2025.09",
                                "version_source": "upstream",
                                "version_byte_length": None,
                                "accessibility": "accessible",
                                "inaccessible_reason": None,
                                "relation": "supports",
                            }
                        ],
                    },
                    {
                        "occurrence_id": "occ-a01-002",
                        "quote": "OsSYN1 alters tillering [1].",
                        "context": a01_answer,
                        "start": 36,
                        "end": 64,
                        "section_id": "sec-discussion",
                        "candidate_locators": [],
                        "original_citations": [
                            {
                                "citation_ref": "[1]",
                                "doc_id": "doc-a01-full",
                                "version": "v2025.09",
                                "version_source": "upstream",
                                "version_byte_length": None,
                                "accessibility": "accessible",
                                "inaccessible_reason": None,
                                "relation": "related_only",
                            }
                        ],
                    },
                ],
            }
        ],
        evidence=[
            {
                "claim_id": "claim-a01-001",
                "text": "OsSYN1 regulates grain filling and tillering.",
                "doc_id": "doc-a01-full",
                "version": "v2025.09",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "section:results#p3",
                "relation": "supports",
                "snippet": "Grain filling responded to OsSYN1 dosage.",
                "doc_title": "Synthetic Grain Study",
                "verification_origin": "auto_suggested",
                "associations": [
                    {
                        "occurrence_id": "occ-a01-001",
                        "source_scope": "original_citation",
                    }
                ],
            },
            {
                "claim_id": "claim-a01-001",
                "text": "OsSYN1 regulates grain filling and tillering.",
                "doc_id": "doc-a01-full",
                "version": "v2025.09",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "section:discussion#p1",
                "relation": "related_only",
                "snippet": "Tillering was noted as a background phenotype.",
                "doc_title": "Synthetic Grain Study",
                "verification_origin": "auto_suggested",
                "associations": [
                    {
                        "occurrence_id": "occ-a01-002",
                        "source_scope": "original_citation",
                    }
                ],
            },
        ],
    )

    a02_answer = (
        "OsSYN1 shifts flowering date. "
        "OsSYN1 raises salinity survival [2]."
    )
    a02_ans_sha = _sha256_text(a02_answer)
    a02_init_bundle = _make_bundle(
        execution_id="exec-a02-001",
        message_id="msg-a02-001",
        output_revision=1,
        answer_text=a02_answer,
        verification_id="ver-a02-init",
        material_summary=[
            {
                "doc_id": "doc-a02-locked",
                "version": "v2024.08",
                "version_source": "upstream",
                "version_byte_length": None,
                "material_type": "paper",
                "source_channels": ["retrieval"],
                "acquisition_scope": "metadata_only",
            }
        ],
        claims=[
            {
                "claim_id": "claim-a02-001",
                "text": "OsSYN1 shifts flowering date.",
                "qualifiers": ["long_day"],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-a02-001",
                        "quote": "OsSYN1 shifts flowering date.",
                        "context": a02_answer,
                        "start": 0,
                        "end": 29,
                        "section_id": "sec-results",
                        "candidate_locators": [],
                        "original_citations": [],
                    }
                ],
            },
            {
                "claim_id": "claim-a02-002",
                "text": "OsSYN1 raises salinity survival.",
                "qualifiers": [],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-a02-002",
                        "quote": "OsSYN1 raises salinity survival [2].",
                        "context": a02_answer,
                        "start": 30,
                        "end": 66,
                        "section_id": "sec-results",
                        "candidate_locators": [],
                        "original_citations": [
                            {
                                "citation_ref": "[2]",
                                "doc_id": "doc-a02-locked",
                                "version": "v2024.08",
                                "version_source": "upstream",
                                "version_byte_length": None,
                                "accessibility": "inaccessible",
                                "inaccessible_reason": "paywalled",
                                "relation": None,
                            }
                        ],
                    }
                ],
            },
        ],
        evidence=[
            {
                "claim_id": "claim-a02-001",
                "text": "OsSYN1 shifts flowering date.",
                "doc_id": None,
                "version": None,
                "version_source": None,
                "version_byte_length": None,
                "locator": None,
                "relation": "unsupported",
                "snippet": None,
                "doc_title": None,
                "verification_origin": "auto_suggested",
                "associations": [
                    {
                        "occurrence_id": "occ-a02-001",
                        "source_scope": "same_round_other",
                    }
                ],
            }
        ],
    )
    e1_answer = "OsSYN1 maps to marker M9."
    e1_bundle = _make_bundle(
        execution_id="exec-e1-001",
        message_id="msg-e1-001",
        output_revision=1,
        answer_text=e1_answer,
        verification_id="ver-e1-001",
        scope_summary="Database-annotation-only E1 claim.",
        material_summary=[
            {
                "doc_id": "db-rice-marker-m9",
                "version": "v2025.02",
                "version_source": "upstream",
                "version_byte_length": None,
                "material_type": "database_annotation",
                "source_channels": ["database"],
                "acquisition_scope": "metadata_only",
            }
        ],
        claims=[
            {
                "claim_id": "claim-e1-001",
                "text": "OsSYN1 maps to marker M9.",
                "qualifiers": [],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "no_checkable_material",
                "has_conflict": False,
                "incomplete_reason": "database_annotation_only",
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-e1-001",
                        "quote": e1_answer,
                        "context": e1_answer,
                        "start": 0,
                        "end": len(e1_answer),
                        "section_id": "sec-notes",
                        "candidate_locators": [],
                        "original_citations": [],
                    }
                ],
            }
        ],
        evidence=[],
    )
    a02_supp_bundle = _make_bundle(
        execution_id="exec-a02-001",
        message_id="msg-a02-001",
        output_revision=1,
        answer_text=a02_answer,
        verification_id="ver-a02-supp",
        record_kind="supplement",
        parent_verification_id="ver-a02-init",
        scope_summary="Paired supplement check for claim-a02-001.",
        material_summary=[
            {
                "doc_id": "doc-a02-supp",
                "version": "v2025.10",
                "version_source": "upstream",
                "version_byte_length": None,
                "material_type": "uploaded_document",
                "source_channels": ["supplement"],
                "acquisition_scope": "full_text",
            }
        ],
        claims=[
            {
                "claim_id": "claim-a02-supp-001",
                "text": "OsSYN1 shifts flowering date.",
                "qualifiers": ["long_day"],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": {
                    "parent_claim_id": "claim-a02-001",
                    "selected_occurrence_ids": ["occ-a02-001"],
                    "answer_sha256": a02_ans_sha,
                },
                "occurrences": [
                    {
                        "occurrence_id": "occ-a02-supp-occ-001",
                        "quote": "OsSYN1 shifts flowering date.",
                        "context": a02_answer,
                        "start": 0,
                        "end": 29,
                        "section_id": "sec-results",
                        "candidate_locators": [],
                        "original_citations": [],
                    }
                ],
            }
        ],
        evidence=[
            {
                "claim_id": "claim-a02-supp-001",
                "text": "OsSYN1 shifts flowering date.",
                "doc_id": "doc-a02-supp",
                "version": "v2025.10",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "section:supplement#p1",
                "relation": "related_only",
                "snippet": "Flowering time was mentioned without perturbation data.",
                "doc_title": "Uploaded Supplement Note",
                "verification_origin": "human_verified",
                "associations": [
                    {
                        "occurrence_id": "occ-a02-supp-occ-001",
                        "source_scope": "supplement",
                    }
                ],
            }
        ],
    )

    a07_draft_answer = "Draft: OsSYN1 stabilizes starch [9]."
    a07_final_answer = "Final: OsSYN1 stabilizes starch [1]."
    a07_mat = [
        {
            "doc_id": "doc-a07-001",
            "version": "v2025.07",
            "version_source": "upstream",
            "version_byte_length": None,
            "material_type": "paper",
            "source_channels": ["retrieval"],
            "acquisition_scope": "full_text",
        }
    ]
    a07_draft_bundle = _make_bundle(
        execution_id="exec-a07-001",
        message_id="msg-a07-001",
        output_revision=1,
        answer_text=a07_draft_answer,
        verification_id="ver-a07-r1",
        scope_summary="Review draft before citation renumbering.",
        material_summary=a07_mat,
        claims=[
            {
                "claim_id": "claim-a07-d1",
                "text": "OsSYN1 stabilizes starch.",
                "qualifiers": [],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-a07-d1",
                        "quote": "OsSYN1 stabilizes starch [9].",
                        "context": a07_draft_answer,
                        "start": 7,
                        "end": 36,
                        "section_id": "sec-results",
                        "candidate_locators": [],
                        "original_citations": [
                            {
                                "citation_ref": "[9]",
                                "doc_id": "doc-a07-001",
                                "version": "v2025.07",
                                "version_source": "upstream",
                                "version_byte_length": None,
                                "accessibility": "accessible",
                                "inaccessible_reason": None,
                                "relation": "supports",
                            }
                        ],
                    }
                ],
            }
        ],
        evidence=[
            {
                "claim_id": "claim-a07-d1",
                "text": "OsSYN1 stabilizes starch.",
                "doc_id": "doc-a07-001",
                "version": "v2025.07",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "section:results#p4",
                "relation": "supports",
                "snippet": "Starch remained stable under heat stress.",
                "doc_title": "Starch Stability Study",
                "verification_origin": "auto_suggested",
                "associations": [
                    {
                        "occurrence_id": "occ-a07-d1",
                        "source_scope": "original_citation",
                    }
                ],
            }
        ],
    )
    a07_final_bundle = _make_bundle(
        execution_id="exec-a07-001",
        message_id="msg-a07-001",
        output_revision=2,
        answer_text=a07_final_answer,
        verification_id="ver-a07-r2",
        record_kind="recheck",
        parent_verification_id="ver-a07-r1",
        scope_summary="Final answer after citation renumbering.",
        material_summary=a07_mat,
        claims=[
            {
                "claim_id": "claim-a07-f1",
                "text": "OsSYN1 stabilizes starch.",
                "qualifiers": [],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-a07-f1",
                        "quote": "OsSYN1 stabilizes starch [1].",
                        "context": a07_final_answer,
                        "start": 7,
                        "end": 36,
                        "section_id": "sec-results",
                        "candidate_locators": [],
                        "original_citations": [
                            {
                                "citation_ref": "[1]",
                                "doc_id": "doc-a07-001",
                                "version": "v2025.07",
                                "version_source": "upstream",
                                "version_byte_length": None,
                                "accessibility": "accessible",
                                "inaccessible_reason": None,
                                "relation": "supports",
                            }
                        ],
                    }
                ],
            }
        ],
        evidence=[
            {
                "claim_id": "claim-a07-f1",
                "text": "OsSYN1 stabilizes starch.",
                "doc_id": "doc-a07-001",
                "version": "v2025.07",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "section:results#p4",
                "relation": "supports",
                "snippet": "Starch remained stable under heat stress.",
                "doc_title": "Starch Stability Study",
                "verification_origin": "auto_suggested",
                "associations": [
                    {
                        "occurrence_id": "occ-a07-f1",
                        "source_scope": "original_citation",
                    }
                ],
            }
        ],
    )
    a10_recheck_bundle = _make_bundle(
        execution_id="exec-a01-001",
        message_id="msg-a01-001",
        output_revision=1,
        answer_text=a01_answer,
        verification_id="ver-a10-recheck-1",
        record_kind="recheck",
        parent_verification_id="ver-a01-001",
        scope_summary="Recheck audit of accessible A01/A05 answer.",
        material_summary=a01_bundle["material_summary"],
        claims=[
            {
                "claim_id": "claim-a01-rc1",
                "text": "OsSYN1 regulates grain filling and tillering.",
                "qualifiers": ["field"],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": False,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": "occ-a01-rc1",
                        "quote": "OsSYN1 regulates grain filling [1].",
                        "context": a01_answer,
                        "start": 0,
                        "end": 35,
                        "section_id": "sec-results",
                        "candidate_locators": [],
                        "original_citations": [
                            {
                                "citation_ref": "[1]",
                                "doc_id": "doc-a01-full",
                                "version": "v2025.09",
                                "version_source": "upstream",
                                "version_byte_length": None,
                                "accessibility": "accessible",
                                "inaccessible_reason": None,
                                "relation": "supports",
                            }
                        ],
                    }
                ],
            }
        ],
        evidence=[
            {
                "claim_id": "claim-a01-rc1",
                "text": "OsSYN1 regulates grain filling and tillering.",
                "doc_id": "doc-a01-full",
                "version": "v2025.09",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": "section:results#p3",
                "relation": "supports",
                "snippet": "Grain filling responded to OsSYN1 dosage.",
                "doc_title": "Synthetic Grain Study",
                "verification_origin": "auto_suggested",
                "associations": [
                    {
                        "occurrence_id": "occ-a01-rc1",
                        "source_scope": "original_citation",
                    }
                ],
            }
        ],
    )

    # Order puts S20 rev 2 before rev 1 to verify out-of-order archival.
    bundle_specs: list[dict[str, Any]] = [
        {
            "slot_id": "slot_s4_empty",
            "question_id": "Q-S4-EMPTY",
            "condition": "baseline",
            "replicate_id": "r1",
            "is_primary_slot": True,
            "expected_state": "collected",
            "primary_output_revision": 0,
            "rebound_from": None,
            "answer_text": answers["empty_v2"],
            "bundle": s4_empty,
            "pages": False,
        },
        {
            "slot_id": "slot_s5_conflict",
            "question_id": "Q-S5-CONFLICT",
            "condition": "baseline",
            "replicate_id": "r1",
            "is_primary_slot": True,
            "expected_state": "collected",
            "primary_output_revision": 1,
            "rebound_from": None,
            "answer_text": answers["s5_v2"],
            "bundle": s5_bundle,
            "pages": True,
        },
        {
            "slot_id": "slot_s19_large",
            "question_id": "Q-S19-LARGE",
            "condition": "baseline",
            "replicate_id": "r1",
            "is_primary_slot": True,
            "expected_state": "collected",
            "primary_output_revision": 1,
            "rebound_from": None,
            "answer_text": s19_recipe["answer_text"],
            "bundle": s19_bundle,
            "pages": False,
        },
        {
            "slot_id": "slot_s20_rev2",
            "question_id": "Q-S20-REV",
            "condition": "baseline",
            "replicate_id": "r1",
            "is_primary_slot": True,
            "expected_state": "collected",
            "primary_output_revision": 2,
            "rebound_from": None,
            "answer_text": answers["s20_rev2"],
            "bundle": s20_rev2,
            "pages": False,
        },
        {
            "slot_id": "slot_s20_rev1",
            "question_id": "Q-S20-REV",
            "condition": "baseline",
            "replicate_id": "r1",
            "is_primary_slot": False,
            "expected_state": "collected",
            "primary_output_revision": 2,
            "rebound_from": None,
            "answer_text": answers["s20_rev1"],
            "bundle": s20_rev1,
            "pages": False,
        },
        {
            "slot_id": "slot_a01_a05",
            "question_id": "Q-A01",
            "condition": "baseline",
            "replicate_id": "r1",
            "is_primary_slot": True,
            "expected_state": "collected",
            "primary_output_revision": 1,
            "rebound_from": None,
            "answer_text": a01_answer,
            "bundle": a01_bundle,
            "pages": False,
        },
        {
            "slot_id": "slot_a02_d32",
            "question_id": "Q-A02",
            "condition": "baseline",
            "replicate_id": "r1",
            "is_primary_slot": True,
            "expected_state": "collected",
            "primary_output_revision": 1,
            "rebound_from": None,
            "answer_text": a02_answer,
            "bundle": a02_init_bundle,
            "pages": False,
        },
        {
            "slot_id": "slot_e1_db_only",
            "question_id": "Q-E1-DB",
            "condition": "baseline",
            "replicate_id": "r1",
            "is_primary_slot": True,
            "expected_state": "collected",
            "primary_output_revision": 1,
            "rebound_from": None,
            "answer_text": e1_answer,
            "bundle": e1_bundle,
            "pages": False,
        },
        {
            "slot_id": "slot_a10_supplement",
            "question_id": "Q-A02",
            "condition": "baseline",
            "replicate_id": "r1",
            "is_primary_slot": False,
            "expected_state": "collected",
            "primary_output_revision": 1,
            "rebound_from": None,
            "answer_text": a02_answer,
            "bundle": a02_supp_bundle,
            "pages": False,
        },
        {
            "slot_id": "slot_a07_review_final_rev2",
            "question_id": "Q-A07",
            "condition": "review",
            "replicate_id": "r1",
            "is_primary_slot": True,
            "expected_state": "collected",
            "primary_output_revision": 2,
            "rebound_from": [
                {
                    "kind": "v2",
                    "execution_id": "exec-a07-001",
                    "message_id": "msg-a07-001",
                    "output_revision": 1,
                    "reason": "citation_renumber",
                }
            ],
            "answer_text": a07_final_answer,
            "bundle": a07_final_bundle,
            "pages": False,
        },
        {
            "slot_id": "slot_a07_review_draft_rev1",
            "question_id": "Q-A07",
            "condition": "review",
            "replicate_id": "r1",
            "is_primary_slot": False,
            "expected_state": "collected",
            "primary_output_revision": 2,
            "rebound_from": None,
            "answer_text": a07_draft_answer,
            "bundle": a07_draft_bundle,
            "pages": False,
        },
        {
            "slot_id": "slot_a10_recheck",
            "question_id": "Q-A01",
            "condition": "baseline",
            "replicate_id": "r1",
            "is_primary_slot": False,
            "expected_state": "collected",
            "primary_output_revision": 1,
            "rebound_from": None,
            "answer_text": a01_answer,
            "bundle": a10_recheck_bundle,
            "pages": False,
        },
    ]

    records: list[dict[str, Any]] = []
    stream_lines: list[bytes] = []
    history_lines: list[bytes] = []
    rec_seq = 0
    for spec in bundle_specs:
        rec_seq += 1
        bundle = spec["bundle"]
        slot_id = spec["slot_id"]
        view_id = f"view-{bundle['verification_id']}"
        bundle_rel = f"bundles/{slot_id}.json"
        b_size, b_sha = _write_json(bot_dir / bundle_rel, bundle)
        event_rel = f"events/{slot_id}.event.json"
        if slot_id in ("slot_s20_rev1", "slot_s20_rev2"):
            ident = bundle["answer_identity"]
            _write_json(
                bot_dir / event_rel,
                {
                    "schema_version": 2,
                    "execution_id": ident["execution_id"],
                    "type": "message.completed",
                    "public_payload": {
                        "message_id": ident["message_id"],
                        "output_revision": ident["output_revision"],
                        "claim_evidence_state": "reference",
                        "claim_evidence_ref": _make_evidence_ref(bundle, view_id),
                    },
                },
            )
        else:
            _write_json(
                bot_dir / event_rel,
                _make_delivery_envelope(bundle, view_id),
            )
        inv_pages: list[str] = []
        detail_pages: dict[str, list[str]] = {}
        if spec["pages"]:
            inv_rel = f"pages/{slot_id}_inv_0.json"
            _write_json(
                bot_dir / inv_rel,
                _make_evidence_page(
                    bundle,
                    view="inventory",
                    view_id=view_id,
                    items=list(bundle["claim_inventory"]),
                ),
            )
            inv_pages.append(inv_rel)
            first_cid = bundle["claim_inventory"][0]["claim_id"]
            det_items = [
                row for row in bundle["claim_evidence"] if row["claim_id"] == first_cid
            ]
            det_rel = f"pages/{slot_id}_det_{first_cid}.json"
            _write_json(
                bot_dir / det_rel,
                _make_evidence_page(
                    bundle,
                    view="detail",
                    view_id=view_id,
                    items=det_items,
                    claim_id=first_cid,
                ),
            )
            detail_pages[first_cid] = [det_rel]
        records.append(
            {
                "slot_id": slot_id,
                "question_id": spec["question_id"],
                "condition": spec["condition"],
                "replicate_id": spec["replicate_id"],
                "record_kind": bundle["record_kind"],
                "expected_state": spec["expected_state"],
                "is_primary_slot": spec["is_primary_slot"],
                "primary_output_revision": spec["primary_output_revision"],
                "rebound_from": spec["rebound_from"],
                "answer_text": spec["answer_text"],
                "answer_identity": bundle["answer_identity"],
                "delivery_state": "reference",
                "unavailable_reason": None,
                "evidence_ref": _make_evidence_ref(bundle, view_id),
                "v2_event_relpath": event_rel,
                "bundle_relpath": bundle_rel,
                "bundle_sha256": b_sha,
                "bundle_size_bytes": b_size,
                "scope_summary": bundle["scope_summary"],
                "material_summary": bundle["material_summary"],
                "inventory_page_relpaths": inv_pages,
                "detail_pages_by_claim": detail_pages,
            }
        )
        stream_lines.extend(
            _bundle_to_jsonl_lines(
                bundle,
                batch_id="batch-stream-001",
                record_seq=rec_seq,
                provenance_scope="stream",
            )
        )
        history_lines.extend(
            _bundle_to_jsonl_lines(
                bundle,
                batch_id="batch-history-001",
                record_seq=rec_seq,
                provenance_scope="history",
            )
        )

    rec_seq += 1
    s6_rel = "bundles/slot_a04_s6_legacy.json"
    s6_size, s6_sha = _write_json(bot_dir / s6_rel, s6_env)
    records.append(
        {
            "slot_id": "slot_a04_s6_legacy",
            "question_id": "Q-S6-LEGACY",
            "condition": "legacy",
            "replicate_id": "r1",
            "record_kind": None,
            "expected_state": "unverified",
            "is_primary_slot": True,
            "primary_output_revision": 0,
            "rebound_from": None,
            "answer_text": None,
            "answer_identity": s6_env["answer_identity"],
            "delivery_state": "unavailable",
            "unavailable_reason": s6_env["reason"],
            "evidence_ref": None,
            "v2_event_relpath": None,
            "bundle_relpath": s6_rel,
            "bundle_sha256": s6_sha,
            "bundle_size_bytes": s6_size,
            "scope_summary": None,
            "material_summary": None,
            "inventory_page_relpaths": [],
            "detail_pages_by_claim": {},
        }
    )
    stream_lines.extend(
        _unverified_to_jsonl_lines(
            s6_env,
            batch_id="batch-stream-001",
            record_seq=rec_seq,
            provenance_scope="stream",
        )
    )
    history_lines.extend(
        _unverified_to_jsonl_lines(
            s6_env,
            batch_id="batch-history-001",
            record_seq=rec_seq,
            provenance_scope="history",
        )
    )

    authorized_contexts = [
        {
            "doc_id": "doc-a01-full",
            "version": "v2025.09",
            "version_source": "upstream",
            "content": a01_full_ctx,
        },
        {
            "doc_id": "doc-rice-001",
            "version": "v2025.04",
            "version_source": "upstream",
            "content": (
                "Full authorized text of Rice Growth Pathways confirming "
                "mild-drought stem elongation assays with mock controls."
            ),
        },
        {
            "doc_id": "doc-a07-001",
            "version": "v2025.07",
            "version_source": "upstream",
            "content": (
                "Full authorized text of Starch Stability Study measuring "
                "granule integrity across heat-stress replicates."
            ),
        },
        {
            "doc_id": "doc-a02-supp",
            "version": "v2025.10",
            "version_source": "upstream",
            "content": (
                "Full authorized text of Uploaded Supplement Note discussing "
                "background flowering phenotypes without knockout data."
            ),
        },
    ]

    s19_size = len(_canon(s19_bundle))
    assert s19_size > 16384
    batch_run_id = "standalone-c3-exchange-001"
    bot_manifest = {
        "schema_version": 2,
        "batch_run_id": batch_run_id,
        "g2_def_sha": g2_lock["commit"],
        "g2_manifest_sha256": g2_lock["manifest_sha256"],
        "scenarios_verified": ["S4", "S5", "S6", "S19", "S20", "A01", "A02", "A07"],
        "records": records,
        "authorized_contexts": authorized_contexts,
        "s20_out_of_order_events": {
            "active_revision": 2,
            "archived_revision": 1,
            "arrival_event_relpaths": [
                "events/slot_s20_rev2.event.json",
                "events/slot_s20_rev1.event.json",
            ],
            "execution_id": s20_rev2["answer_identity"]["execution_id"],
            "message_id": s20_rev2["answer_identity"]["message_id"],
        },
        "expected_metrics": {
            "primary_sample_count": 8,
            "unverified_count": 1,
            "archived_count": 2,
            "supplement_count": 1,
            "recheck_count": 1,
            "target_in_scope_claims": 11,
            "workflow_completed_claims": 9,
            "e1_no_checkable_material_claims": 2,
            "d32_completed_claims": 2,
            "original_citation_supported": 3,
            "original_citation_total": 6,
            "paired_supplement_newly_supported": 0,
            "paired_supplement_denominator": 1,
            "s4_empty_sample_count": 1,
            "s5_unsupported_null_doc_rows": 2,
            "s19_bundle_size_bytes_gt_16384": True,
        },
        "security_receipts": {
            "cross_tenant_denied": True,
            "v2_inline_rejected": True,
            "legacy_unverified_not_empty": True,
        },
    }
    _write_json(bot_dir / "bot_manifest.json", bot_manifest)

    export_bytes = b"\n".join(stream_lines + history_lines) + b"\n"
    export_path = web_dir / EXPORT_RELPATH
    export_path.write_bytes(export_bytes)
    web_manifest = {
        "schema_version": 2,
        "batch_run_id": batch_run_id,
        "g2_def_sha": g2_lock["commit"],
        "g2_manifest_sha256": g2_lock["manifest_sha256"],
        "export_jsonl_relpath": EXPORT_RELPATH,
        "export_jsonl_sha256": audit_common.sha256_bytes(export_bytes),
        "exported_stream_records": rec_seq,
        "exported_history_records": rec_seq,
        "s20_late_rev1_archived": True,
        "negative_checks": {
            "cross_tenant_denied": True,
            "tampered_page_rejected": True,
            "last_line_tamper_rejected": True,
        },
    }
    _write_json(web_dir / "web_manifest.json", web_manifest)


def _assert_secret_isolated(secret_root: Path, exchange_root: Path) -> None:
    audit_common.reject_symlink_components(secret_root)
    sec_stat = secret_root.lstat()
    if not stat.S_ISDIR(sec_stat.st_mode):
        raise ValueError("secret_root must be a real directory")
    if sec_stat.st_uid != os.getuid() or stat.S_IMODE(sec_stat.st_mode) != 0o700:
        raise ValueError("secret_root must be owned by current user with mode 0700")
    sec_res = secret_root.resolve(strict=True)
    repo_res = REPO_ROOT.resolve(strict=True)
    ex_res = exchange_root.resolve(strict=False)
    if audit_common.is_same_or_ancestor(repo_res, sec_res):
        raise ValueError("secret_root cannot reside inside repository")
    if audit_common.is_same_or_ancestor(
        ex_res, sec_res
    ) or audit_common.is_same_or_ancestor(sec_res, ex_res):
        raise ValueError("secret_root cannot overlap exchange_root")


def _validate_s20_out_of_order_events(bot_dir: Path, raw_s20: Any) -> None:
    if not isinstance(raw_s20, Mapping):
        raise ValueError("bot_manifest.s20_out_of_order_events must be an object")
    active_rev = raw_s20.get("active_revision")
    archived_rev = raw_s20.get("archived_revision")
    if (
        isinstance(active_rev, bool)
        or not isinstance(active_rev, int)
        or isinstance(archived_rev, bool)
        or not isinstance(archived_rev, int)
        or active_rev <= archived_rev
    ):
        raise ValueError("s20_out_of_order_events requires active > archived revision")
    exec_id = raw_s20.get("execution_id")
    msg_id = raw_s20.get("message_id")
    if not all(isinstance(x, str) and x.strip() for x in (exec_id, msg_id)):
        raise ValueError("s20_out_of_order_events requires execution_id and message_id")
    relpaths = raw_s20.get("arrival_event_relpaths")
    if not isinstance(relpaths, list) or len(relpaths) < 2:
        raise ValueError(
            "s20_out_of_order_events.arrival_event_relpaths must hold >= 2 paths"
        )
    revs: list[int] = []
    for relpath in relpaths:
        ev_bytes = _resolve_safe_subfile(bot_dir, relpath).read_bytes()
        event = c3.parse_strict_json(ev_bytes, field_path=f"s20_event:{relpath}")
        if not isinstance(event, Mapping):
            raise ValueError(f"S20 event must be a JSON object: {relpath!r}")
        if event.get("execution_id") != exec_id:
            raise ValueError(f"S20 event execution_id mismatch: {relpath!r}")
        payload = event.get("public_payload")
        if not isinstance(payload, Mapping):
            raise ValueError(f"S20 event missing public_payload: {relpath!r}")
        if payload.get("message_id") != msg_id:
            raise ValueError(f"S20 event message_id mismatch: {relpath!r}")
        rev = payload.get("output_revision")
        if isinstance(rev, bool) or not isinstance(rev, int):
            raise ValueError(f"S20 event missing int output_revision: {relpath!r}")
        ref = payload.get("claim_evidence_ref")
        if ref is not None:
            checked_ref = c3.read_evidence_ref(_canon(ref))
            ref_ident = checked_ref["answer_identity"]
            if (
                ref_ident["kind"] != "v2"
                or ref_ident["execution_id"] != exec_id
                or ref_ident["message_id"] != msg_id
                or ref_ident["output_revision"] != rev
            ):
                raise ValueError(
                    f"S20 event claim_evidence_ref disagrees with payload: {relpath!r}"
                )
        revs.append(rev)
    if (
        active_rev not in revs
        or archived_rev not in revs
        or revs.index(active_rev) > revs.index(archived_rev)
    ):
        raise ValueError(
            "S20 events must deliver active_revision before archived_revision"
        )


def _validate_jsonl_batches(export_bytes: bytes) -> tuple[list[bytes], dict[str, int]]:
    if export_bytes.startswith(b"\xef\xbb\xbf"):
        raise ValueError("combined_export.jsonl must not start with UTF-8 BOM")
    text = export_bytes.decode("utf-8")
    if not text:
        raise ValueError("combined_export.jsonl must not be empty")
    has_trailing_lf = text.endswith("\n")
    trimmed = text[:-1] if has_trailing_lf else text
    parts = trimmed.split("\n")
    last = len(parts) - 1
    raw_lines = [
        line[:-1] if (i < last or has_trailing_lf) and line.endswith("\r") else line
        for i, line in enumerate(parts)
    ]
    if not raw_lines:
        raise ValueError("combined_export.jsonl has no records")
    by_batch: dict[str, list[bytes]] = defaultdict(list)
    scope_counts: dict[str, int] = defaultdict(int)
    out_lines: list[bytes] = []
    for raw_line in raw_lines:
        if "\r" in raw_line:
            raise ValueError("combined_export.jsonl contains bare carriage return")
        encoded = raw_line.encode("utf-8")
        obj = c3.parse_strict_json(encoded, field_path="combined_export")
        if not isinstance(obj, dict):
            raise ValueError("combined_export.jsonl line must be a JSON object")
        batch_id = obj.get("batch_id")
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise ValueError("combined_export.jsonl line missing batch_id")
        by_batch[batch_id].append(encoded)
        if obj.get("line_type") == "header":
            scope = obj.get("provenance_scope")
            if scope not in ("stream", "history"):
                raise ValueError(f"Invalid provenance_scope: {scope!r}")
            scope_counts[scope] += 1
        out_lines.append(encoded)
    for batch_id, batch_lines in by_batch.items():
        c3.read_jsonl_export(b"\n".join(batch_lines) + b"\n")
    return out_lines, dict(scope_counts)


def _convert_rebound_from(
    raw_rebound: Any, records_by_slot: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]] | None:
    if raw_rebound is None or raw_rebound == []:
        return None
    items = [raw_rebound] if isinstance(raw_rebound, Mapping) else raw_rebound
    if not isinstance(items, list):
        raise ValueError(f"Unsupported rebound_from shape: {raw_rebound!r}")
    converted: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, str):
            if item not in records_by_slot:
                raise ValueError(f"rebound_from references unknown slot_id: {item!r}")
            src = records_by_slot[item]
            ident = src["answer_identity"]
            ref = src.get("evidence_ref")
            ver_id = ref.get("verification_id") if isinstance(ref, Mapping) else None
            entry = _rebind_entry_from_identity(ident, ver_id, "citation_renumber")
        elif isinstance(item, Mapping):
            reason = item.get("reason", "citation_renumber")
            if reason != "citation_renumber":
                raise ValueError(f"Unsupported rebound_from reason: {reason!r}")
            if "slot_id" in item:
                slot_id = item["slot_id"]
                if slot_id not in records_by_slot:
                    raise ValueError(
                        f"rebound_from references unknown slot_id: {slot_id!r}"
                    )
                src = records_by_slot[slot_id]
                ident = src["answer_identity"]
                ref = src.get("evidence_ref")
                ver_id = (
                    item.get("verification_id")
                    if "verification_id" in item
                    else (
                        ref.get("verification_id") if isinstance(ref, Mapping) else None
                    )
                )
                entry = _rebind_entry_from_identity(ident, ver_id, reason)
            elif "answer_identity" in item:
                entry = _rebind_entry_from_identity(
                    item["answer_identity"], item.get("verification_id"), reason
                )
            else:
                entry = _rebind_entry_from_identity(
                    item, item.get("verification_id"), reason
                )
        else:
            raise ValueError(f"Invalid rebound_from entry: {item!r}")
        converted.append(entry)
    return converted


def _rebind_entry_from_identity(
    ident: Mapping[str, Any], ver_id: Any, reason: str
) -> dict[str, Any]:
    kind = ident.get("kind")
    if kind == "v2":
        out: dict[str, Any] = {
            "kind": "v2",
            "execution_id": ident["execution_id"],
            "message_id": ident["message_id"],
            "output_revision": ident["output_revision"],
            "reason": reason,
        }
    elif kind == "non_v2":
        out = {
            "kind": "non_v2",
            "answer_id": ident["answer_id"],
            "reason": reason,
        }
    else:
        raise ValueError(f"Unsupported rebound_from identity kind: {kind!r}")
    if ver_id is not None:
        out["verification_id"] = ver_id
    return out


def _validate_manifest_header(
    manifest: Any, label: str, *, g2_manifest_sha: str
) -> tuple[str, str]:
    if not isinstance(manifest, dict):
        raise ValueError(f"{label} must be a JSON object")
    if manifest.get("schema_version") != 2:
        raise ValueError(f"{label} schema_version must be 2")
    run_id = manifest.get("batch_run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError(f"{label} batch_run_id must be a non-blank string")
    def_sha = manifest.get("g2_def_sha")
    if not isinstance(def_sha, str) or not _HEX40_RE.fullmatch(def_sha):
        raise ValueError(f"{label} g2_def_sha must be a 40-char lowercase hex SHA")
    m_sha = manifest.get("g2_manifest_sha256")
    if m_sha != EXPECTED_G2_MANIFEST_SHA256 or m_sha != g2_manifest_sha:
        raise ValueError(f"{label} g2_manifest_sha256 does not match frozen G2 pin")
    return run_id, def_sha


def _validate_page_files(
    bot_dir: Path,
    rec: Mapping[str, Any],
    bundle: Mapping[str, Any],
    bundle_sha: str,
) -> None:
    inv_paths = rec.get("inventory_page_relpaths", [])
    if not isinstance(inv_paths, list):
        raise ValueError("inventory_page_relpaths must be a list")
    for rel in inv_paths:
        page_raw = _resolve_safe_subfile(bot_dir, rel).read_bytes()
        page = c3.read_evidence_page(page_raw)
        if (
            page["view"] != "inventory"
            or page["verification_id"] != bundle["verification_id"]
            or page["content_sha256"] != bundle_sha
        ):
            raise ValueError(f"Inventory page mismatch for {rel!r}")
    det_map = rec.get("detail_pages_by_claim", {})
    if not isinstance(det_map, dict):
        raise ValueError("detail_pages_by_claim must be an object")
    for claim_id, raw_val in det_map.items():
        rels = [raw_val] if isinstance(raw_val, str) else raw_val
        if not isinstance(rels, list):
            raise ValueError(
                f"detail_pages_by_claim[{claim_id!r}] must be str or list[str]"
            )
        for rel in rels:
            page_raw = _resolve_safe_subfile(bot_dir, rel).read_bytes()
            page = c3.read_evidence_page(page_raw)
            if (
                page["view"] != "detail"
                or page["claim_id"] != claim_id
                or page["verification_id"] != bundle["verification_id"]
                or page["content_sha256"] != bundle_sha
            ):
                raise ValueError(f"Detail page mismatch for {rel!r}")


def _load_and_verify_exchange_inputs(
    exchange_root: Path,
    *,
    g2_lock: dict[str, Any],
    expected_run_id: str | None,
) -> dict[str, Any]:
    audit_common.reject_symlink_components(exchange_root)
    if not exchange_root.is_dir():
        raise FileNotFoundError(f"Exchange root does not exist: {exchange_root}")
    existing_out = exchange_root / "manuscript" / "manuscript_manifest.json"
    if existing_out.exists() or existing_out.is_symlink():
        raise ValueError(
            "Refusing cross-batch reuse: manuscript_manifest.json already exists"
        )
    bot_dir = exchange_root / "bot"
    web_dir = exchange_root / "web"
    bot_manifest_path = _resolve_safe_subfile(bot_dir, "bot_manifest.json")
    web_manifest_path = _resolve_safe_subfile(web_dir, "web_manifest.json")
    bot_manifest = c3.parse_strict_json(
        bot_manifest_path.read_bytes(), field_path="bot_manifest"
    )
    web_manifest = c3.parse_strict_json(
        web_manifest_path.read_bytes(), field_path="web_manifest"
    )
    bot_run_id, bot_def_sha = _validate_manifest_header(
        bot_manifest, "bot_manifest", g2_manifest_sha=g2_lock["manifest_sha256"]
    )
    web_run_id, web_def_sha = _validate_manifest_header(
        web_manifest, "web_manifest", g2_manifest_sha=g2_lock["manifest_sha256"]
    )
    if bot_run_id != web_run_id:
        raise ValueError(
            f"batch_run_id mismatch: bot={bot_run_id!r} web={web_run_id!r}"
        )
    if expected_run_id is not None and bot_run_id != expected_run_id:
        raise ValueError(
            f"batch_run_id {bot_run_id!r} != C3_EXCHANGE_RUN_ID {expected_run_id!r}"
        )
    if bot_def_sha != web_def_sha:
        raise ValueError(
            f"g2_def_sha mismatch: bot={bot_def_sha!r} web={web_def_sha!r}"
        )

    export_rel = web_manifest.get("export_jsonl_relpath")
    if export_rel != EXPORT_RELPATH:
        raise ValueError(f"Unexpected export_jsonl_relpath: {export_rel!r}")
    export_path = _resolve_safe_subfile(web_dir, export_rel)
    export_bytes = export_path.read_bytes()
    declared_export_sha = web_manifest.get("export_jsonl_sha256")
    if not isinstance(declared_export_sha, str) or not _HEX64_RE.fullmatch(
        declared_export_sha
    ):
        raise ValueError("Invalid web_manifest.export_jsonl_sha256")
    if audit_common.sha256_bytes(export_bytes) != declared_export_sha:
        raise ValueError("web/exports/combined_export.jsonl SHA-256 mismatch")

    web_jsonl_lines, scope_counts = _validate_jsonl_batches(export_bytes)
    if scope_counts.get("stream", 0) != web_manifest.get("exported_stream_records"):
        raise ValueError("exported_stream_records disagrees with JSONL headers")
    if scope_counts.get("history", 0) != web_manifest.get("exported_history_records"):
        raise ValueError("exported_history_records disagrees with JSONL headers")
    if web_manifest.get("s20_late_rev1_archived") is not True:
        raise ValueError("web_manifest.s20_late_rev1_archived must be True")
    web_neg = web_manifest.get("negative_checks")
    if not isinstance(web_neg, dict) or not web_neg or not all(
        v is True for v in web_neg.values()
    ):
        raise ValueError("web_manifest.negative_checks must all be True")

    expected_metrics = bot_manifest.get("expected_metrics")
    if not isinstance(expected_metrics, dict):
        raise ValueError("bot_manifest.expected_metrics must be an object")
    for key in _EXPECTED_METRIC_KEYS:
        if key not in expected_metrics:
            raise ValueError(f"bot_manifest.expected_metrics missing key: {key!r}")

    _validate_s20_out_of_order_events(
        bot_dir, bot_manifest.get("s20_out_of_order_events")
    )

    raw_records = bot_manifest.get("records")
    if not isinstance(raw_records, list) or not raw_records:
        raise ValueError("bot_manifest.records must be a non-empty list")
    records_by_slot: dict[str, dict[str, Any]] = {}
    for rec in raw_records:
        if not isinstance(rec, dict) or not isinstance(rec.get("slot_id"), str):
            raise ValueError("Each bot_manifest record requires string slot_id")
        if rec["slot_id"] in records_by_slot:
            raise ValueError(f"Duplicate slot_id in bot_manifest: {rec['slot_id']!r}")
        records_by_slot[rec["slot_id"]] = rec

    raw_bundle_lines: list[bytes] = []
    bundle_metadata: dict[str, dict[str, Any]] = {}
    parsed_bundles_by_slot: dict[str, dict[str, Any]] = {}
    s6_raw_missing_slots: set[tuple[str, str, str]] = set()
    entries: list[dict[str, Any]] = []

    for rec in raw_records:
        slot_id = rec["slot_id"]
        ident = rec["answer_identity"]
        expected_state = rec["expected_state"]
        if expected_state not in ("collected", "unverified"):
            raise ValueError(f"Unsupported expected_state on {slot_id!r}")
        bundle_rel = rec.get("bundle_relpath")
        parsed_bundle: dict[str, Any] | None = None
        has_raw_unverified = False
        if bundle_rel is not None:
            b_bytes = _resolve_safe_subfile(bot_dir, bundle_rel).read_bytes()
            if expected_state == "unverified":
                checked_legacy = c3.read_legacy_uncollected(b_bytes)
                canon_leg = _canon(checked_legacy)
                if (
                    rec.get("bundle_sha256") is not None
                    and audit_common.sha256_bytes(canon_leg) != rec.get("bundle_sha256")
                ):
                    raise ValueError(f"bundle_sha256 mismatch on {slot_id!r}")
                if (
                    rec.get("bundle_size_bytes") is not None
                    and len(canon_leg) != rec.get("bundle_size_bytes")
                ):
                    raise ValueError(f"bundle_size_bytes mismatch on {slot_id!r}")
                if checked_legacy["answer_identity"] != ident:
                    raise ValueError(
                        f"Legacy answer_identity mismatch on {slot_id!r}"
                    )
                raw_bundle_lines.append(canon_leg)
                has_raw_unverified = True
            else:
                parsed_bundle = c3.read_bundle(
                    b_bytes, answer_text=rec.get("answer_text")
                )
                canon_b = _canon(parsed_bundle)
                canon_sha = audit_common.sha256_bytes(canon_b)
                if canon_sha != rec.get("bundle_sha256"):
                    raise ValueError(f"bundle_sha256 mismatch on {slot_id!r}")
                if len(canon_b) != rec.get("bundle_size_bytes"):
                    raise ValueError(f"bundle_size_bytes mismatch on {slot_id!r}")
                if (
                    parsed_bundle["scope_summary"] != rec.get("scope_summary")
                    or _canon(parsed_bundle["material_summary"])
                    != _canon(rec.get("material_summary"))
                ):
                    raise ValueError(
                        f"Manifest summary disagrees with bundle {slot_id!r}"
                    )
                ev_ref = rec.get("evidence_ref")
                if ev_ref is not None:
                    checked_ref = c3.read_evidence_ref(_canon(ev_ref))
                    if (
                        checked_ref["verification_id"]
                        != parsed_bundle["verification_id"]
                        or checked_ref["content_sha256"] != canon_sha
                        or checked_ref["size_bytes"] != len(canon_b)
                        or checked_ref["claim_count"] != parsed_bundle["claim_count"]
                        or checked_ref["row_count"] != parsed_bundle["row_count"]
                        or checked_ref["answer_identity"]
                        != parsed_bundle["answer_identity"]
                    ):
                        raise ValueError(f"evidence_ref mismatch on {slot_id!r}")
                _validate_page_files(bot_dir, rec, parsed_bundle, canon_sha)
                parsed_bundles_by_slot[slot_id] = parsed_bundle
                raw_bundle_lines.append(canon_b)
                meta: dict[str, Any] = {
                    "scope_summary": parsed_bundle["scope_summary"],
                    "material_summary": parsed_bundle["material_summary"],
                }
                if rec.get("answer_text") is not None:
                    meta["answer_text"] = rec["answer_text"]
                bundle_metadata[parsed_bundle["verification_id"]] = meta

        ev_rel = rec.get("v2_event_relpath")
        if ev_rel is not None:
            ev_bytes = _resolve_safe_subfile(bot_dir, ev_rel).read_bytes()
            ev_obj = c3.parse_strict_json(ev_bytes, field_path=f"event:{slot_id}")
            if expected_state == "unverified":
                if (
                    isinstance(ev_obj, dict)
                    and ev_obj.get("status") == "unverified"
                    and ev_obj.get("reason") == "legacy_not_collected"
                ):
                    checked_legacy = c3.read_legacy_uncollected(ev_bytes)
                    if not has_raw_unverified:
                        raw_bundle_lines.append(_canon(checked_legacy))
                        has_raw_unverified = True
                elif isinstance(ev_obj, dict) and set(ev_obj.keys()) <= _ENVELOPE_KEYS:
                    c3.read_delivery_envelope(ev_bytes)
                else:
                    raise ValueError(
                        f"Unverified event on {slot_id!r} has unexpected shape"
                    )
            elif isinstance(ev_obj, dict) and set(ev_obj.keys()) <= _ENVELOPE_KEYS:
                c3.read_delivery_envelope(ev_bytes)

        if rec.get("is_primary_slot") is True:
            if ident["kind"] == "v2":
                reg_ident: dict[str, Any] = {
                    "kind": "v2",
                    "execution_id": ident["execution_id"],
                    "message_id": ident["message_id"],
                }
                primary_rev = rec.get("primary_output_revision")
                if primary_rev is None:
                    primary_rev = ident["output_revision"]
                if primary_rev != ident["output_revision"]:
                    raise ValueError(
                        f"primary_output_revision mismatch on {slot_id!r}"
                    )
            else:
                reg_ident = {
                    "kind": "non_v2",
                    "answer_id": ident["answer_id"],
                }
                primary_rev = None
            entry: dict[str, Any] = {
                "question_id": rec["question_id"],
                "condition": rec["condition"],
                "replicate_id": rec["replicate_id"],
                "answer_identity": reg_ident,
                "expected_state": expected_state,
                "expected_answer_sha256": ident["answer_sha256"],
            }
            if primary_rev is not None:
                entry["primary_revision"] = primary_rev
            if expected_state == "collected":
                if parsed_bundle is None:
                    raise ValueError(f"Collected primary slot missing bundle: {slot_id}")
                entry["expected_verification_id"] = parsed_bundle["verification_id"]
                entry["expected_content_sha256"] = rec["bundle_sha256"]
            elif not has_raw_unverified:
                s6_raw_missing_slots.add(
                    (rec["question_id"], rec["condition"], rec["replicate_id"])
                )
            rebinds = _convert_rebound_from(rec.get("rebound_from"), records_by_slot)
            if rebinds is not None:
                entry["rebound_from"] = rebinds
            entries.append(entry)

    auth_contexts = bot_manifest.get("authorized_contexts")
    if not isinstance(auth_contexts, list) or not auth_contexts:
        raise ValueError("bot_manifest.authorized_contexts must be non-empty")
    context_map: dict[tuple[str, str, str], c3_blind.AuthorizedContext] = {}
    long_tails: list[str] = []
    for ctx_entry in auth_contexts:
        if not isinstance(ctx_entry, dict):
            raise ValueError("authorized_contexts entries must be objects")
        key = (
            ctx_entry["doc_id"],
            ctx_entry["version"],
            ctx_entry["version_source"],
        )
        content = ctx_entry["content"]
        if not all(isinstance(x, str) and x.strip() for x in (*key, content)):
            raise ValueError(f"Invalid authorized_context entry: {ctx_entry!r}")
        if key in context_map:
            raise ValueError(f"Duplicate authorized_context key: {key!r}")
        context_map[key] = c3_blind.AuthorizedContext(
            doc_id=key[0],
            version=key[1],
            version_source=key[2],
            content=content,
            acquisition_scope="full_text",
            authorized=True,
            is_complete_context=True,
        )
        if len(content) > c3.MAX_SNIPPET_CODEPOINTS:
            long_tails.append(content[c3.MAX_SNIPPET_CODEPOINTS :])
    if not long_tails:
        raise ValueError(
            "At least one authorized_context must exceed 280 Unicode code points"
        )

    return {
        "batch_run_id": bot_run_id,
        "g2_def_sha": bot_def_sha,
        "bot_manifest": bot_manifest,
        "web_manifest": web_manifest,
        "web_jsonl_lines": web_jsonl_lines,
        "raw_bundle_lines": raw_bundle_lines,
        "registry": {"entries": entries, "bundle_metadata": bundle_metadata},
        "context_map": context_map,
        "long_tails": long_tails,
        "parsed_bundles_by_slot": parsed_bundles_by_slot,
        "s6_raw_missing_slots": s6_raw_missing_slots,
    }


def _sample_signature(rec: c3_capture.CapturedRecord) -> tuple[Any, ...]:
    return (
        rec.primary_sample_key,
        rec.identity_key,
        rec.answer_sha256,
        rec.verification_id,
        rec.content_sha256,
        rec.reconstructed_digest,
        rec.claim_count,
        rec.row_count,
        rec.bundle_state,
        rec.inventory_status,
        rec.verification_status,
    )


def _verify_s20_revision_tracker(parsed_bundles: Mapping[str, dict[str, Any]]) -> None:
    s20_rev2 = [
        b
        for slot, b in parsed_bundles.items()
        if "s20" in slot.lower() and b["answer_identity"]["output_revision"] == 2
    ]
    s20_rev1 = [
        b
        for slot, b in parsed_bundles.items()
        if "s20" in slot.lower() and b["answer_identity"]["output_revision"] == 1
    ]
    assert s20_rev2 and s20_rev1
    tracker = c3.RevisionTracker()
    assert tracker.ingest(s20_rev2[0]) == "accepted"
    assert tracker.ingest(s20_rev1[0]) == "archived"
    assert tracker.active["verification_id"] == s20_rev2[0]["verification_id"]
    assert tracker.archived[0]["verification_id"] == s20_rev1[0]["verification_id"]


def _verify_three_way_capture(
    inputs: Mapping[str, Any],
) -> tuple[c3_capture.CaptureResult, c3_capture.CaptureResult, c3_capture.CaptureResult]:
    reg = inputs["registry"]
    cap_web = c3_capture.read_capture(inputs["web_jsonl_lines"], reg)
    cap_raw = c3_capture.read_capture(inputs["raw_bundle_lines"], reg)
    cap_both = c3_capture.read_capture(
        inputs["web_jsonl_lines"] + inputs["raw_bundle_lines"], reg
    )

    for label, cap in (("web", cap_web), ("both", cap_both)):
        assert not cap.conflicts, f"{label} had conflicts: {cap.conflicts}"
        assert not cap.unknown, f"{label} had unknown: {cap.unknown}"
        assert not cap.unmatched, f"{label} had unmatched: {cap.unmatched}"
        assert not cap.rejected_supplements, (
            f"{label} had rejected supplements: {cap.rejected_supplements}"
        )

    assert not cap_raw.conflicts
    assert not cap_raw.unknown
    assert not cap_raw.rejected_supplements
    raw_unmatched_slots = {
        (u.question_id, u.condition, u.replicate_id) for u in cap_raw.unmatched
    }
    assert raw_unmatched_slots == inputs["s6_raw_missing_slots"]
    assert all(u.reason_code == "missing_group" for u in cap_raw.unmatched)

    web_sigs = [_sample_signature(s) for s in cap_web.samples]
    raw_sigs = [_sample_signature(s) for s in cap_raw.samples]
    both_sigs = [_sample_signature(s) for s in cap_both.samples]
    assert web_sigs == raw_sigs == both_sigs
    assert all(s.digest_verified is True for s in cap_web.samples)
    assert all(s.digest_verified is True for s in cap_raw.samples)
    assert all(s.digest_verified is True for s in cap_both.samples)
    assert all(s.provenances == ("history", "stream") for s in cap_web.samples)
    assert all(s.provenances == ("raw_bundle",) for s in cap_raw.samples)
    assert all(
        s.provenances == ("history", "raw_bundle", "stream") for s in cap_both.samples
    )

    archived_roles = {a.role for a in cap_both.archived}
    assert "archived_revision" in archived_roles
    assert "draft_rebound" in archived_roles
    return cap_web, cap_raw, cap_both


def _read_dir_text(root: Path) -> str:
    parts: list[str] = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            parts.append(str(path.relative_to(root)))
            parts.append(path.read_text(encoding="utf-8"))
    return "\n".join(parts)


def _run_blind_adjudication(
    capture: c3_capture.CaptureResult,
    *,
    context_map: Mapping[tuple[str, str, str], c3_blind.AuthorizedContext],
    long_tails: list[str],
    work_dir: Path,
    secret_root: Path,
) -> tuple[c3_blind.Adjudications, c3_blind.BlindPackage, c3_blind.RoundLock]:
    def _reader(
        doc_id: str, version: str | None, version_source: str | None
    ) -> c3_blind.AuthorizedContext | None:
        if version is None or version_source is None:
            return None
        return context_map.get((doc_id, version, version_source))

    r1_assignments: dict[str, c3_blind.SeatAssignment] = {}
    r1_idx = 0
    for sample in capture.samples:
        for claim in sample.claims:
            for occ in claim["occurrences"]:
                r1_idx += 1
                key = c3_blind.round1_item_key(
                    sample, claim["claim_id"], occ["occurrence_id"]
                )
                r1_assignments[key] = c3_blind.SeatAssignment(
                    f"r1-u{r1_idx}-a", f"r1-u{r1_idx}-b", f"r1-u{r1_idx}-tie"
                )

    r1_map_path = secret_root / "r1_map.json"
    pkg1 = c3_blind.build_original_sheet(
        capture,
        output_dir=work_dir / "blind_r1",
        secret_mapping_path=r1_map_path,
        assignments=r1_assignments,
        context_reader=_reader,
        repo_root=REPO_ROOT,
        require_private_parent=True,
    )
    assert stat.S_IMODE(r1_map_path.stat().st_mode) == 0o600
    r1_text = _read_dir_text(pkg1.round_dir)
    for token in _FORBIDDEN_BLIND_TOKENS:
        assert token not in r1_text
    assert str(secret_root) not in r1_text
    assert any(tail in r1_text for tail in long_tails)

    r1_sheet = json.loads(pkg1.sheet_json_path.read_text("utf-8"))
    r1_mapping = json.loads(r1_map_path.read_text("utf-8"))
    r1_seats_by_id = {
        it["blind_id"]: (it["seat_a"], it["seat_b"], it["seat_tie"])
        for it in r1_mapping["items"]
    }
    r1_subs: list[c3_blind.RoundSubmission] = []
    r1_ties: list[c3_blind.TieBreakerDecision] = []
    r1_disagree_used = False
    for item in r1_sheet["items"]:
        seat_a, seat_b, seat_tie = r1_seats_by_id[item["blind_id"]]
        for mat in item["materials"]:
            ctx_status = mat["context_status"]
            if ctx_status == c3_blind.CONTEXT_PLACEHOLDER:
                va = ("not_applicable", "unjudgeable", "")
                vb = va
            elif ctx_status == c3_blind.CONTEXT_INSUFFICIENT:
                va = ("inaccessible", "unjudgeable", "insufficient_context")
                vb = va
            elif not r1_disagree_used:
                r1_disagree_used = True
                va = ("accessible", "supports", "")
                vb = ("accessible", "related_only", "")
                r1_ties.append(
                    c3_blind.TieBreakerDecision(
                        blind_id=item["blind_id"],
                        material_blind_id=mat["material_blind_id"],
                        reviewer_id=seat_tie,
                        accessibility="accessible",
                        citation_relation="supports",
                        reason="tie_resolved_supports",
                    )
                )
            else:
                va = ("accessible", "supports", "")
                vb = va
            r1_subs.append(
                c3_blind.RoundSubmission(
                    blind_id=item["blind_id"],
                    material_blind_id=mat["material_blind_id"],
                    reviewer_id=seat_a,
                    accessibility=va[0],
                    citation_relation=va[1],
                    reason=va[2],
                )
            )
            r1_subs.append(
                c3_blind.RoundSubmission(
                    blind_id=item["blind_id"],
                    material_blind_id=mat["material_blind_id"],
                    reviewer_id=seat_b,
                    accessibility=vb[0],
                    citation_relation=vb[1],
                    reason=vb[2],
                )
            )

    batch_digest = c3_blind.capture_batch_digest(capture)
    r1_lock = c3_blind.lock_round(
        pkg1,
        submissions=r1_subs,
        tie_breakers=r1_ties,
        approval_record={
            "approver_id": "virtual-chair-001",
            "approved_at": "2026-12-22T00:00:00Z",
            "approval_scope": c3_blind.ROUND1_NAME,
            "batch_digest": batch_digest,
            "sheet_digest": pkg1.sheet_digest,
        },
        capture=capture,
        lock_path=secret_root / "r1.lock.json",
        repo_root=REPO_ROOT,
        require_private_permissions=True,
    )

    r2_assignments: dict[str, c3_blind.SeatAssignment] = {}
    r2_idx = 0
    for sample in capture.samples:
        for claim in sample.claims:
            r2_idx += 1
            key = c3_blind.round2_item_key(sample, claim["claim_id"])
            r2_assignments[key] = c3_blind.SeatAssignment(
                f"r2-c{r2_idx}-a", f"r2-c{r2_idx}-b", f"r2-c{r2_idx}-tie"
            )

    r2_map_path = secret_root / "r2_map.json"
    pkg2 = c3_blind.open_fact_round(
        r1_lock,
        capture,
        round1_mapping_path=r1_map_path,
        round1_sheet_path=pkg1.sheet_json_path,
        output_dir=work_dir / "blind_r2",
        secret_mapping_path=r2_map_path,
        assignments=r2_assignments,
        context_reader=_reader,
        repo_root=REPO_ROOT,
        require_private_parent=True,
        require_private_permissions=True,
    )
    assert stat.S_IMODE(r2_map_path.stat().st_mode) == 0o600
    r2_text = _read_dir_text(pkg2.round_dir)
    for token in _FORBIDDEN_BLIND_TOKENS:
        assert token not in r2_text
    assert str(secret_root) not in r2_text
    assert any(tail in r2_text for tail in long_tails)

    r2_sheet = json.loads(pkg2.sheet_json_path.read_text("utf-8"))
    r2_mapping = json.loads(r2_map_path.read_text("utf-8"))
    r1_ids = {it["blind_id"] for it in r1_sheet["items"]}
    r2_ids = {it["blind_id"] for it in r2_sheet["items"]}
    assert r1_ids.isdisjoint(r2_ids)

    r2_seats_by_id = {
        it["blind_id"]: (it["seat_a"], it["seat_b"], it["seat_tie"])
        for it in r2_mapping["items"]
    }
    r2_subs: list[c3_blind.RoundSubmission] = []
    r2_ties: list[c3_blind.TieBreakerDecision] = []
    r2_disagree_used = False
    for item in r2_sheet["items"]:
        seat_a, seat_b, seat_tie = r2_seats_by_id[item["blind_id"]]
        statuses = {mat["context_status"] for mat in item["materials"]}
        sufficient = c3_blind.CONTEXT_SUFFICIENT in statuses
        if not sufficient:
            fa = ("unjudgeable", "unjudgeable", "insufficient_context")
            fb = fa
        elif not r2_disagree_used:
            r2_disagree_used = True
            fa = ("correct", "valid", "")
            fb = ("correct", "invalid", "")
            r2_ties.append(
                c3_blind.TieBreakerDecision(
                    blind_id=item["blind_id"],
                    reviewer_id=seat_tie,
                    factual_correctness="correct",
                    interpretation_valid="invalid",
                    reason="interpretation_overstates_scope",
                )
            )
        else:
            fa = ("correct", "valid", "")
            fb = fa
        r2_subs.append(
            c3_blind.RoundSubmission(
                blind_id=item["blind_id"],
                reviewer_id=seat_a,
                factual_correctness=fa[0],
                interpretation_valid=fa[1],
                reason=fa[2],
            )
        )
        r2_subs.append(
            c3_blind.RoundSubmission(
                blind_id=item["blind_id"],
                reviewer_id=seat_b,
                factual_correctness=fb[0],
                interpretation_valid=fb[1],
                reason=fb[2],
            )
        )

    r2_lock = c3_blind.lock_round(
        pkg2,
        submissions=r2_subs,
        tie_breakers=r2_ties,
        approval_record={
            "approver_id": "virtual-chair-001",
            "approved_at": "2026-12-22T00:05:00Z",
            "approval_scope": c3_blind.ROUND2_NAME,
            "batch_digest": batch_digest,
            "sheet_digest": pkg2.sheet_digest,
        },
        capture=capture,
        lock_path=secret_root / "r2.lock.json",
        repo_root=REPO_ROOT,
        require_private_permissions=True,
    )

    adjudications = c3_blind.unblind_locked(
        r1_lock,
        r2_lock,
        round1_mapping_path=r1_map_path,
        round2_mapping_path=r2_map_path,
        round1_sheet_path=pkg1.sheet_json_path,
        round2_sheet_path=pkg2.sheet_json_path,
        repo_root=REPO_ROOT,
        require_private_permissions=True,
    )
    assert adjudications.is_virtual_record is True
    assert adjudications.batch_digest == batch_digest
    assert adjudications.round1_lock_digest == r1_lock.lock_digest
    assert adjudications.round2_lock_digest == r2_lock.lock_digest
    return adjudications, pkg1, r1_lock


def _recompute_group_digest_and_lines(
    group_objs: list[dict[str, Any]], meta_map: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    header = group_objs[0]
    ver_id = header["verification_id"]
    meta = meta_map[ver_id]
    claims = [o["claim"] for o in group_objs if o["line_type"] == "claim"]
    evidence = [o["evidence"] for o in group_objs if o["line_type"] == "evidence"]
    full_bundle = {
        "schema_version": 2,
        "answer_identity": header["answer_identity"],
        "verification_id": ver_id,
        "record_kind": header["record_kind"],
        "parent_verification_id": header["parent_verification_id"],
        "scope_summary": meta["scope_summary"],
        "inventory_status": header["inventory_status"],
        "verification_status": header["verification_status"],
        "incomplete_reason": header["incomplete_reason"],
        "claim_count": len(claims),
        "row_count": len(evidence),
        "material_summary": meta["material_summary"],
        "claim_inventory": claims,
        "claim_evidence": evidence,
    }
    digest = audit_common.canonical_json_digest(full_bundle)
    updated: list[dict[str, Any]] = []
    for idx, obj in enumerate(group_objs, start=1):
        new_obj = copy.deepcopy(obj)
        new_obj["line_seq"] = idx
        if new_obj["line_type"] == "header":
            new_obj["claim_count"] = len(claims)
            new_obj["row_count"] = len(evidence)
            new_obj["content_sha256"] = digest
        elif new_obj["line_type"] == "end":
            new_obj["claim_count"] = len(claims)
            new_obj["row_count"] = len(evidence)
            new_obj["line_count"] = len(group_objs)
            new_obj["content_sha256"] = digest
        updated.append(new_obj)
    return updated


def _group_export_records(lines: list[bytes]) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    cur_key: tuple[str, int, str] | None = None
    for raw in lines:
        obj = json.loads(raw.decode("utf-8"))
        key = (obj["batch_id"], obj["record_seq"], obj["provenance_scope"])
        if key != cur_key:
            groups.append([obj])
            cur_key = key
        else:
            groups[-1].append(obj)
    return groups


def _flatten_groups(groups: list[list[dict[str, Any]]]) -> list[bytes]:
    out: list[bytes] = []
    for grp in groups:
        for obj in grp:
            out.append(_canon(obj))
    return out


def _verify_negative_controls(
    inputs: Mapping[str, Any],
    cap_both: c3_capture.CaptureResult,
    pkg1: c3_blind.BlindPackage,
    r1_lock: c3_blind.RoundLock,
    *,
    work_dir: Path,
    secret_root: Path,
) -> dict[str, bool]:
    reg = inputs["registry"]
    meta_map = reg["bundle_metadata"]
    parsed_bundles = inputs["parsed_bundles_by_slot"]
    s19_ver_ids = {
        b["verification_id"]
        for slot, b in parsed_bundles.items()
        if "s19" in slot.lower()
    }
    s20_r1_ver_ids = {
        b["verification_id"]
        for slot, b in parsed_bundles.items()
        if "s20" in slot.lower() and b["answer_identity"]["output_revision"] == 1
    }
    s20_r2_ver_ids = {
        b["verification_id"]
        for slot, b in parsed_bundles.items()
        if "s20" in slot.lower() and b["answer_identity"]["output_revision"] == 2
    }
    assert s19_ver_ids and s20_r1_ver_ids and s20_r2_ver_ids

    # 1. Last evidence line of S19 replaced -> quarantined & excluded from samples.
    # First check single-scope tamper trips conflicts and gates metrics; then
    # verify mutating all export copies removes S19 from samples entirely.
    groups_last_h = _group_export_records(inputs["web_jsonl_lines"])
    s19_h_mutated = False
    for grp in groups_last_h:
        if (
            grp[0]["verification_id"] in s19_ver_ids
            and grp[0]["provenance_scope"] == "history"
        ):
            ev_indices = [i for i, o in enumerate(grp) if o["line_type"] == "evidence"]
            assert ev_indices
            grp[ev_indices[-1]]["evidence"]["snippet"] = "TAMPERED_LAST_EVIDENCE_LINE"
            s19_h_mutated = True
            break
    assert s19_h_mutated
    res_last_h = c3_capture.read_capture(_flatten_groups(groups_last_h), reg)
    assert any(c.reason_code == "digest_mismatch" for c in res_last_h.conflicts)
    assert c3_metrics.summarize_capture(res_last_h)["scope"]["input_complete"] is False

    groups_last = _group_export_records(inputs["web_jsonl_lines"])
    s19_mutated = 0
    for grp in groups_last:
        if grp[0]["verification_id"] in s19_ver_ids:
            ev_indices = [i for i, o in enumerate(grp) if o["line_type"] == "evidence"]
            assert ev_indices
            grp[ev_indices[-1]]["evidence"]["snippet"] = "TAMPERED_LAST_EVIDENCE_LINE"
            s19_mutated += 1
    assert s19_mutated >= 2
    res_last = c3_capture.read_capture(_flatten_groups(groups_last), reg)
    assert res_last.conflicts
    assert any(c.reason_code == "digest_mismatch" for c in res_last.conflicts)
    assert all(s.verification_id not in s19_ver_ids for s in res_last.samples)

    # 2. Cross-revision splice: S20 rev 1 line spliced into S20 rev 2 group.
    groups_splice = _group_export_records(inputs["web_jsonl_lines"])
    rev1_hdr = next(
        grp[0]
        for grp in groups_splice
        if grp[0]["verification_id"] in s20_r1_ver_ids
        and grp[0]["provenance_scope"] == "history"
    )
    spliced_count = 0
    for grp in groups_splice:
        if grp[0]["verification_id"] in s20_r2_ver_ids:
            spliced_line = copy.deepcopy(rev1_hdr)
            spliced_line["batch_id"] = grp[0]["batch_id"]
            spliced_line["record_seq"] = grp[0]["record_seq"]
            spliced_line["provenance_scope"] = grp[0]["provenance_scope"]
            spliced_line["line_seq"] = 2
            grp.insert(1, spliced_line)
            spliced_count += 1
    assert spliced_count >= 2
    res_splice = c3_capture.read_capture(_flatten_groups(groups_splice), reg)
    assert res_splice.conflicts
    assert all(s.verification_id not in s20_r2_ver_ids for s in res_splice.samples)

    # 3. Cross-provenance missing original citation -> BOTH stream & history quarantined.
    groups_drop = _group_export_records(inputs["web_jsonl_lines"])
    dropped_ver_id: str | None = None
    for idx, grp in enumerate(groups_drop):
        if grp[0]["provenance_scope"] != "history":
            continue
        for obj in grp:
            if obj["line_type"] != "claim":
                continue
            for occ in obj["claim"]["occurrences"]:
                if occ["original_citations"]:
                    occ["original_citations"].pop(0)
                    dropped_ver_id = grp[0]["verification_id"]
                    break
            if dropped_ver_id is not None:
                break
        if dropped_ver_id is not None:
            groups_drop[idx] = _recompute_group_digest_and_lines(grp, meta_map)
            break
    assert dropped_ver_id is not None
    res_drop = c3_capture.read_capture(_flatten_groups(groups_drop), reg)
    drop_conflicts = [c for c in res_drop.conflicts if c.record_id == dropped_ver_id]
    assert {c.provenance_scope for c in drop_conflicts} >= {"stream", "history"}
    assert all(s.verification_id != dropped_ver_id for s in res_drop.samples)

    # 4. Swapped supplement parent_claim_id -> isolated into rejected_supplements.
    groups_supp = _group_export_records(inputs["web_jsonl_lines"])
    supp_ver_ids = {s.verification_id for s in cap_both.supplements}
    assert supp_ver_ids
    swapped = 0
    for idx, grp in enumerate(groups_supp):
        if grp[0]["verification_id"] in supp_ver_ids:
            parent_ver_id = grp[0]["parent_verification_id"]
            parent = next(
                s for s in cap_both.samples if s.verification_id == parent_ver_id
            )
            claim_obj = next(o["claim"] for o in grp if o["line_type"] == "claim")
            cur_parent_cid = claim_obj["parent_binding"]["parent_claim_id"]
            alt_parent_cid = next(
                (
                    c["claim_id"]
                    for c in parent.claims
                    if c["claim_id"] != cur_parent_cid
                ),
                "claim-swapped-unknown",
            )
            claim_obj["parent_binding"]["parent_claim_id"] = alt_parent_cid
            groups_supp[idx] = _recompute_group_digest_and_lines(grp, meta_map)
            swapped += 1
    assert swapped >= 2
    res_supp = c3_capture.read_capture(_flatten_groups(groups_supp), reg)
    assert res_supp.rejected_supplements
    assert any(
        r.reason_code == "supplement_mismatch" for r in res_supp.rejected_supplements
    )
    assert not any(
        s.verification_id in supp_ver_ids for s in res_supp.supplements
    )

    # 5a. F5 sentinel leakage check on a deep-copied capture.
    f5_sentinels = {
        "doc_id": "F5_SENTINEL_DOC_991",
        "cit_ref": "[F5_CIT_992]",
        "locator": "F5_LOC_993",
        "snippet": "F5_SNIP_994",
        "doc_title": "F5_TITLE_995",
        "inacc_reason": "F5_INACC_996",
        "section_id": "F5_SEC_997",
    }
    base_sample = next(
        s
        for s in cap_both.samples
        if any(
            occ["original_citations"]
            for c in s.claims
            for occ in c["occurrences"]
        )
    )
    f5_sample = copy.deepcopy(base_sample)
    first_claim = f5_sample.claims[0]
    first_occ = next(o for o in first_claim["occurrences"] if o["original_citations"])
    first_occ["section_id"] = f5_sentinels["section_id"]
    first_occ["original_citations"][0]["citation_ref"] = f5_sentinels["cit_ref"]
    first_occ["original_citations"][0]["doc_id"] = f5_sentinels["doc_id"]
    first_occ["original_citations"][0]["accessibility"] = "inaccessible"
    first_occ["original_citations"][0]["relation"] = None
    first_occ["original_citations"][0]["inaccessible_reason"] = f5_sentinels[
        "inacc_reason"
    ]
    if f5_sample.evidence:
        f5_sample.evidence[0]["doc_id"] = f5_sentinels["doc_id"]
        f5_sample.evidence[0]["locator"] = f5_sentinels["locator"]
        f5_sample.evidence[0]["snippet"] = f5_sentinels["snippet"]
        f5_sample.evidence[0]["doc_title"] = f5_sentinels["doc_title"]
    f5_cap = c3_capture.CaptureResult(
        samples=(f5_sample,),
        unverified=(),
        supplements=(),
        rechecks=(),
        archived=(),
        unknown=(),
        conflicts=(),
        rejected_supplements=(),
        unmatched=(),
    )
    f5_r1_map = secret_root / "f5_r1_map.json"
    f5_assignments = {
        c3_blind.round1_item_key(f5_sample, c["claim_id"], o["occurrence_id"]): (
            c3_blind.SeatAssignment(
                f"f5-{i}-a", f"f5-{i}-b", f"f5-{i}-tie"
            )
        )
        for i, (c, o) in enumerate(
            (c, o) for c in f5_sample.claims for o in c["occurrences"]
        )
    }
    f5_pkg1 = c3_blind.build_original_sheet(
        f5_cap,
        output_dir=work_dir / "f5_blind_r1",
        secret_mapping_path=f5_r1_map,
        assignments=f5_assignments,
        repo_root=REPO_ROOT,
        require_private_parent=True,
    )
    f5_r1_text = _read_dir_text(f5_pkg1.round_dir)
    for label, token in f5_sentinels.items():
        assert token not in f5_r1_text, f"F5 sentinel leaked ({label}): {token}"
    for token in _FORBIDDEN_BLIND_TOKENS:
        assert token not in f5_r1_text

    # 5b. Tampered Round 1 lock rejected before opening Round 2.
    tampered_lock_dict = r1_lock.to_dict()
    tampered_lock_dict["lock_digest"] = "0" * 64
    tampered_lock = c3_blind.RoundLock.from_dict(tampered_lock_dict)
    with pytest.raises(c3_blind.RoundLockError):
        c3_blind.open_fact_round(
            tampered_lock,
            cap_both,
            round1_mapping_path=pkg1.secret_mapping_path,
            round1_sheet_path=pkg1.sheet_json_path,
            output_dir=work_dir / "blind_r2_tampered",
            secret_mapping_path=secret_root / "r2_tampered_map.json",
            default_seats=c3_blind.SeatAssignment("tx-a", "tx-b", "tx-tie"),
            repo_root=REPO_ROOT,
            require_private_parent=True,
            require_private_permissions=True,
        )

    # 5c. Cross-occurrence reviewer reuse across conflicting materials rejected.
    multi_doc_sample = next(
        s
        for s in cap_both.samples
        if len(
            {
                (cit["doc_id"], cit["version"], cit["version_source"])
                for c in s.claims
                for o in c["occurrences"]
                for cit in o["original_citations"]
            }
        )
        >= 2
    )
    reuse_cap = c3_capture.CaptureResult(
        samples=(multi_doc_sample,),
        unverified=(),
        supplements=(),
        rechecks=(),
        archived=(),
        unknown=(),
        conflicts=(),
        rejected_supplements=(),
        unmatched=(),
    )
    reuse_seats = c3_blind.SeatAssignment("dup-a", "dup-b", "dup-tie")
    with pytest.raises(c3_blind.ExposureConflictError):
        c3_blind.build_original_sheet(
            reuse_cap,
            output_dir=work_dir / "blind_reuse",
            secret_mapping_path=secret_root / "reuse_map.json",
            default_seats=reuse_seats,
            repo_root=REPO_ROOT,
            require_private_parent=True,
        )

    return {
        "last_evidence_line_tampered_quarantined": True,
        "cross_revision_splice_quarantined": True,
        "cross_provenance_missing_original_citation_quarantined": True,
        "swapped_supplement_parent_claim_rejected": True,
        "blind_f5_leakage_absent": True,
        "tampered_round1_lock_rejected": True,
        "cross_occurrence_reviewer_reuse_rejected": True,
    }


def _verify_and_compare_metrics(
    inputs: Mapping[str, Any],
    cap_both: c3_capture.CaptureResult,
    adjudications: c3_blind.Adjudications,
) -> dict[str, Any]:
    m_no_human = c3_metrics.summarize_capture(cap_both, human=None)
    assert m_no_human["human_adjudication"]["status"] == "withheld_no_human_adjudication"
    assert m_no_human["human_adjudication"]["round2_factual_accuracy"]["rate"] is None
    assert (
        m_no_human["human_adjudication"]["round2_interpretation_validity"]["rate"]
        is None
    )

    m_with_human = c3_metrics.summarize_capture(cap_both, human=adjudications)
    assert _canon(m_with_human["machine_metrics"]) == _canon(
        m_no_human["machine_metrics"]
    )
    human_sec = m_with_human["human_adjudication"]
    assert human_sec["status"] == "verified_virtual_adjudications"
    assert human_sec["is_virtual_record"] is True
    assert human_sec["counts"]["round1_total_units"] > 0
    assert human_sec["counts"]["round2_total_claims"] > 0

    records = inputs["bot_manifest"]["records"]
    s4_qids = {
        r["question_id"]
        for r in records
        if r.get("is_primary_slot")
        and ("s4" in r["slot_id"].lower() or "s4" in r["question_id"].lower())
    }
    s19_recs = [
        r
        for r in records
        if r.get("is_primary_slot")
        and ("s19" in r["slot_id"].lower() or "s19" in r["question_id"].lower())
    ]
    assert s19_recs
    s19_qids = {r["question_id"] for r in s19_recs}
    s19_gt_16384 = all(
        (r.get("bundle_size_bytes") or 0) > 16384
        and r.get("delivery_state") == "reference"
        for r in s19_recs
    ) and any(
        s.question_id in s19_qids and s.digest_verified is True
        for s in cap_both.samples
    )

    counts = m_with_human["machine_metrics"]["counts"]
    supp = m_with_human["supplement_metrics"]
    s4_empty_count = sum(
        1
        for s in cap_both.samples
        if s.question_id in s4_qids
        and s.bundle_state == "empty"
        and s.inventory_status == "complete"
        and s.claim_count == 0
        and s.row_count == 0
    )
    s5_null_doc_rows = sum(
        1
        for s in cap_both.samples
        for row in s.evidence
        if row["relation"] == "unsupported"
        and row["doc_id"] is None
        and row["version"] is None
        and row["version_source"] is None
        and row["version_byte_length"] is None
        and row["locator"] is None
        and row["snippet"] is None
        and row["doc_title"] is None
    )

    recomputed = {
        "primary_sample_count": len(cap_both.samples),
        "unverified_count": len(cap_both.unverified),
        "archived_count": len(cap_both.archived),
        "supplement_count": len(cap_both.supplements),
        "recheck_count": len(cap_both.rechecks),
        "target_in_scope_claims": counts["in_scope_claims"],
        "workflow_completed_claims": counts["workflow_completed_claims"],
        "e1_no_checkable_material_claims": counts["e1_no_checkable_material_claims"],
        "d32_completed_claims": counts["d32_inaccessible_completed_claims"],
        "original_citation_supported": counts["original_citation_units_supported"],
        "original_citation_total": counts["original_citation_units_total"],
        "paired_supplement_newly_supported": supp["paired_newly_supported_claim_count"],
        "paired_supplement_denominator": supp["paired_comparable_claim_count"],
        "s4_empty_sample_count": s4_empty_count,
        "s5_unsupported_null_doc_rows": s5_null_doc_rows,
        "s19_bundle_size_bytes_gt_16384": s19_gt_16384,
    }
    expected = inputs["bot_manifest"]["expected_metrics"]
    for key in _EXPECTED_METRIC_KEYS:
        assert recomputed[key] == expected[key], (
            f"Metric mismatch for {key}: recomputed={recomputed[key]!r} "
            f"expected={expected[key]!r}"
        )
    paired_delta = supp["paired_supplement_delta"]
    assert paired_delta["numerator"] == 0
    assert paired_delta["denominator"] == 1
    if cap_both.unverified:
        assert paired_delta["rate"] is None
        assert paired_delta["display"] == "NA"
        assert paired_delta["status"] == "known_scope_only_incomplete_input"
    else:
        assert paired_delta["display"] == "0/1"
    assert m_with_human["scope"]["primary_record_count"] == len(cap_both.samples)
    assert m_with_human["scope"]["unverified_record_count"] == len(cap_both.unverified)
    assert m_with_human["scope"]["archived_record_count"] == len(cap_both.archived)
    return {
        **recomputed,
        "human_round1_units": human_sec["counts"]["round1_total_units"],
        "human_round2_claims": human_sec["counts"]["round2_total_claims"],
        "human_withheld_without_adjudication": True,
        "machine_metrics_invariant_with_human": True,
    }


def _run_manuscript_exchange(
    exchange_root: Path,
    secret_root: Path,
    *,
    expected_run_id: str | None = None,
) -> dict[str, Any]:
    """Execute independent Manuscript verification over an exchange root."""
    g2_lock = _verify_g2_lock()
    _assert_secret_isolated(secret_root, exchange_root)
    inputs = _load_and_verify_exchange_inputs(
        exchange_root,
        g2_lock=g2_lock,
        expected_run_id=expected_run_id,
    )
    _verify_s20_revision_tracker(inputs["parsed_bundles_by_slot"])
    _, _, cap_both = _verify_three_way_capture(inputs)

    with tempfile.TemporaryDirectory(prefix="c3-exchange-work-") as tmp_work:
        work_dir = Path(tmp_work)
        adjudications, pkg1, r1_lock = _run_blind_adjudication(
            cap_both,
            context_map=inputs["context_map"],
            long_tails=inputs["long_tails"],
            work_dir=work_dir,
            secret_root=secret_root,
        )
        recomputed_metrics = _verify_and_compare_metrics(inputs, cap_both, adjudications)
        negative_checks = _verify_negative_controls(
            inputs,
            cap_both,
            pkg1,
            r1_lock,
            work_dir=work_dir,
            secret_root=secret_root,
        )

    manuscript_manifest = {
        "schema_version": 2,
        "batch_run_id": inputs["batch_run_id"],
        "g2_def_sha": inputs["g2_def_sha"],
        "g2_manifest_sha256": EXPECTED_G2_MANIFEST_SHA256,
        "raw_vs_web_digest_parity": True,
        "primary_sample_count": len(cap_both.samples),
        "unverified_count": len(cap_both.unverified),
        "archived_count": len(cap_both.archived),
        "recomputed_metrics": recomputed_metrics,
        "human_adjudication_virtual_only": True,
        "negative_checks": negative_checks,
    }
    out_path = exchange_root / "manuscript" / "manuscript_manifest.json"
    _write_exclusive_json(out_path, manuscript_manifest)
    return manuscript_manifest


def test_c3_exchange(tmp_path: Path) -> None:
    """Verify full Bot/Web/Manuscript C3 v2 exchange and negative controls."""
    g2_lock = _verify_g2_lock()
    env_dir = os.environ.get("C3_EXCHANGE_DIR", "").strip()
    env_run_id = os.environ.get("C3_EXCHANGE_RUN_ID", "").strip() or None
    if env_dir:
        exchange_root = Path(env_dir)
    else:
        exchange_root = tmp_path / "standalone_exchange"
        _build_standalone_exchange(exchange_root, g2_lock)
    with tempfile.TemporaryDirectory(prefix="c3-exchange-secret-") as tmp_sec:
        secret_root = Path(tmp_sec)
        secret_root.chmod(0o700)
        manifest = _run_manuscript_exchange(
            exchange_root,
            secret_root,
            expected_run_id=env_run_id,
        )
    assert manifest["schema_version"] == 2
    assert manifest["g2_manifest_sha256"] == EXPECTED_G2_MANIFEST_SHA256
    assert manifest["raw_vs_web_digest_parity"] is True
    assert manifest["human_adjudication_virtual_only"] is True
    assert all(val is True for val in manifest["negative_checks"].values())
    written = json.loads(
        (exchange_root / "manuscript" / "manuscript_manifest.json").read_text("utf-8")
    )
    assert written == manifest


def test_c3_exchange_joint_fails_closed_on_missing_or_reused(
    tmp_path: Path,
) -> None:
    """Joint exchange mode must fail closed on missing artifacts or reuse."""
    g2_lock = _verify_g2_lock()

    def _run_expect_fail(root: Path, *, expected_run_id: str | None = None) -> None:
        with tempfile.TemporaryDirectory(prefix="c3-exchange-secret-") as tmp_sec:
            secret_root = Path(tmp_sec)
            secret_root.chmod(0o700)
            with pytest.raises((FileNotFoundError, ValueError, c3.C3ContractError)):
                _run_manuscript_exchange(
                    root, secret_root, expected_run_id=expected_run_id
                )

    # Missing bot_manifest.json / web_manifest.json.
    empty_root = tmp_path / "empty_exchange"
    empty_root.mkdir()
    _run_expect_fail(empty_root)

    # Missing combined_export.jsonl.
    no_export = tmp_path / "no_export"
    _build_standalone_exchange(no_export, g2_lock)
    (no_export / "web" / EXPORT_RELPATH).unlink()
    _run_expect_fail(no_export)

    # Mismatched batch_run_id.
    bad_run = tmp_path / "bad_run"
    _build_standalone_exchange(bad_run, g2_lock)
    wm = json.loads((bad_run / "web" / "web_manifest.json").read_text("utf-8"))
    wm["batch_run_id"] = "other-batch-999"
    _write_json(bad_run / "web" / "web_manifest.json", wm)
    _run_expect_fail(bad_run)

    # C3_EXCHANGE_RUN_ID mismatch.
    run_mismatch = tmp_path / "run_mismatch"
    _build_standalone_exchange(run_mismatch, g2_lock)
    _run_expect_fail(run_mismatch, expected_run_id="wrong-expected-run")

    # Tampered g2_manifest_sha256.
    bad_g2 = tmp_path / "bad_g2"
    _build_standalone_exchange(bad_g2, g2_lock)
    bm = json.loads((bad_g2 / "bot" / "bot_manifest.json").read_text("utf-8"))
    bm["g2_manifest_sha256"] = "0" * 64
    _write_json(bad_g2 / "bot" / "bot_manifest.json", bm)
    _run_expect_fail(bad_g2)

    # Path traversal in bot_manifest bundle_relpath.
    traversal = tmp_path / "traversal"
    _build_standalone_exchange(traversal, g2_lock)
    bm_trav = json.loads((traversal / "bot" / "bot_manifest.json").read_text("utf-8"))
    bm_trav["records"][0]["bundle_relpath"] = "../web/web_manifest.json"
    _write_json(traversal / "bot" / "bot_manifest.json", bm_trav)
    _run_expect_fail(traversal)

    # Tampered export SHA-256.
    bad_sha = tmp_path / "bad_sha"
    _build_standalone_exchange(bad_sha, g2_lock)
    (bad_sha / "web" / EXPORT_RELPATH).write_bytes(b"{}\n")
    _run_expect_fail(bad_sha)

    # Pre-existing manuscript_manifest.json rejects cross-batch reuse.
    reused = tmp_path / "reused"
    _build_standalone_exchange(reused, g2_lock)
    ms_dir = reused / "manuscript"
    ms_dir.mkdir()
    (ms_dir / "manuscript_manifest.json").write_text("{}\n", encoding="utf-8")
    _run_expect_fail(reused)

    # Secret root overlapping exchange_root rejected.
    overlap = tmp_path / "overlap"
    _build_standalone_exchange(overlap, g2_lock)
    overlap_secret = overlap / "secret_inside"
    overlap_secret.mkdir(mode=0o700)
    overlap_secret.chmod(0o700)
    with pytest.raises(ValueError):
        _run_manuscript_exchange(overlap, overlap_secret)


def test_c3_exchange_zero_bot_imports_and_no_waivers() -> None:
    """Ensure this test suite stays isolated from Bot code and waivers."""
    source = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {"mcp_server_phytomni", "mcp_client_phytomni"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden
    waiver_tokens = (
        "# type" + ": ignore",
        "# no" + "qa",
        "# pylint" + ": disable",
    )
    for token in waiver_tokens:
        assert token not in source
