"""Independent consumer tests for the vendored claim-evidence v2 contract."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest

from scripts import audit_common
from scripts import c3_contract as c3
from scripts import vendor_contract as vc

REPO_ROOT = Path(__file__).resolve().parents[1]
PACK = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "contracts"
    / "bot"
    / "claim-evidence"
    / "v2"
)
LOCK_PATH = PACK.parent / "v2.lock.json"
EXPECTED_DEF_SHA = "9c698a87818d3b60ac213666bd996e46ce3acc77"
EXPECTED_MANIFEST_SHA256 = (
    "42256b0015f75e91e1ce9ef3236a4654595b23eb60b61e6b00cd4e3a2e1e1e38"
)


def _load_vectors() -> dict[str, Any]:
    return json.loads(
        (PACK / "expected" / "vectors.json").read_text(encoding="utf-8")
    )


def _read_fixture(rel_path: str) -> bytes:
    return (PACK / rel_path).read_bytes()


def _to_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _seal_page(page: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in page.items() if k != "page_sha256"}
    page["page_sha256"] = audit_common.canonical_json_digest(body)
    return page


def _seal_inline_envelope(env: dict[str, Any]) -> dict[str, Any]:
    raw_canon = audit_common.canonical_json_bytes(env["bundle"])
    env["transport_metadata"]["size_bytes"] = len(raw_canon)
    env["transport_metadata"]["content_sha256"] = audit_common.sha256_bytes(
        raw_canon
    )
    env["transport_metadata"]["claim_count"] = env["bundle"]["claim_count"]
    env["transport_metadata"]["row_count"] = env["bundle"]["row_count"]
    return env


def _dispatch_vector(
    vec: dict[str, Any], vectors_doc: dict[str, Any]
) -> Any:
    raw = _read_fixture(vec["path"])
    kind = vec["kind"]
    answer_text: str | None = None
    if vec.get("validate_answer"):
        answer_text = vectors_doc["answers"][vec["answer_key"]]

    if kind == "bundle":
        return c3.read_bundle(raw, answer_text=answer_text)
    if kind == "ref":
        return c3.read_evidence_ref(raw)
    if kind == "delivery_envelope":
        return c3.read_delivery_envelope(raw)
    if kind == "legacy_uncollected":
        return c3.read_legacy_uncollected(raw)
    if kind == "verification_request":
        return c3.read_verification_request(raw)
    if kind == "evidence_page":
        return c3.read_evidence_page(raw)
    if kind == "view_renewal":
        return c3.read_view_renewal(raw)
    if kind == "review_binding":
        return c3.read_review_binding(raw)
    if kind == "jsonl_export":
        return c3.read_jsonl_export(raw)
    if kind == "s19_recipe":
        return c3.reconstruct_s19_bundle(raw)
    if kind == "s21_vectors":
        return c3.check_s21_vectors(
            raw, vectors_doc["s21_benchmark_vectors"]
        )
    if kind == "s21_invalid_json":
        return c3.parse_strict_json(raw, field_path="root")
    raise AssertionError(f"Unhandled fixture kind: {kind}")


def test_c3_consumer_vectors(tmp_path: Path) -> None:
    vectors_doc = _load_vectors()

    # 1. S5 bundle with doc_id=None unsupported row must be readable.
    s5_raw = _read_fixture(
        "fixtures/valid/s5_contradict_and_unsupported_bundle.json"
    )
    s5_bundle = c3.read_bundle(s5_raw, answer_text=vectors_doc["answers"]["s5_v2"])
    null_doc_rows = [
        row for row in s5_bundle["claim_evidence"] if row["doc_id"] is None
    ]
    assert len(null_doc_rows) == 1
    assert null_doc_rows[0]["claim_id"] == "claim-003"
    assert null_doc_rows[0]["relation"] == "unsupported"
    assert null_doc_rows[0]["version"] is None
    assert null_doc_rows[0]["version_source"] is None
    assert null_doc_rows[0]["version_byte_length"] is None
    assert null_doc_rows[0]["locator"] is None
    assert null_doc_rows[0]["snippet"] is None
    assert null_doc_rows[0]["doc_title"] is None

    # 2. version_source=None with non-null version must be rejected.
    bad = copy.deepcopy(s5_bundle)
    bad["material_summary"][0]["version_source"] = None
    with pytest.raises(c3.C3ContractError) as exc_info:
        c3.read_bundle(_to_bytes(bad))
    assert exc_info.value.reason_code == "invalid_format"
    assert exc_info.value.field_path == "material_summary[0].version_source"

    # 3. Missing external lock must fail verification.
    pack_copy = tmp_path / "v2"
    shutil.copytree(PACK, pack_copy)
    missing_lock = tmp_path / "missing.lock.json"
    with pytest.raises(c3.C3ContractError) as missing_exc:
        c3.verify_vendored_pack(pack_copy, missing_lock)
    assert missing_exc.value.reason_code == "invalid_format"

    # 4. Self-tampered in-pack MANIFEST.sha256 (even if SOURCE.json is also
    # rewritten inside the pack) must fail against the out-of-pack lock.
    lock_copy = tmp_path / "v2.lock.json"
    shutil.copy2(LOCK_PATH, lock_copy)
    assert c3.verify_vendored_pack(pack_copy, lock_copy)["commit"] == (
        EXPECTED_DEF_SHA
    )

    readme = pack_copy / "README.md"
    readme.write_bytes(readme.read_bytes() + b"\ntampered\n")
    entries = []
    for line in (
        (pack_copy / vc.MANIFEST_NAME)
        .read_text(encoding="utf-8")
        .splitlines()
    ):
        digest, rel = line.split("  ", 1)
        if rel == "README.md":
            digest = hashlib.sha256(readme.read_bytes()).hexdigest()
        entries.append(f"{digest}  {rel}\n")
    new_manifest = "".join(entries).encode("utf-8")
    (pack_copy / vc.MANIFEST_NAME).write_bytes(new_manifest)
    source = json.loads(
        (pack_copy / vc.SOURCE_NAME).read_text(encoding="utf-8")
    )
    source["manifest_sha256"] = hashlib.sha256(new_manifest).hexdigest()
    (pack_copy / vc.SOURCE_NAME).write_text(
        json.dumps(source, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    # In-pack check alone would pass after self-tampering; external lock catches it.
    assert vc.check_vendored(pack_copy) == []
    with pytest.raises(c3.C3ContractError) as tamper_exc:
        c3.verify_vendored_pack(pack_copy, lock_copy)
    assert tamper_exc.value.reason_code == "invalid_format"


def test_vendored_pack_matches_external_lock() -> None:
    lock = c3.verify_vendored_pack(PACK, LOCK_PATH)
    assert lock["repo"] == "Phytomni-Bot"
    assert lock["path"] == "docs/contracts/claim-evidence/v2"
    assert lock["commit"] == EXPECTED_DEF_SHA
    assert lock["schema_version"] == 2
    assert lock["manifest_sha256"] == EXPECTED_MANIFEST_SHA256
    assert vc.check_vendored(PACK) == []


def test_verify_vendored_pack_rejects_lock_and_pack_tampering(
    tmp_path: Path,
) -> None:
    pack_copy = tmp_path / "v2"
    lock_copy = tmp_path / "v2.lock.json"
    shutil.copytree(PACK, pack_copy)
    shutil.copy2(LOCK_PATH, lock_copy)

    # Extra unlisted file inside pack
    (pack_copy / "extra.txt").write_bytes(b"oops\n")
    with pytest.raises(c3.C3ContractError) as exc_extra:
        c3.verify_vendored_pack(pack_copy, lock_copy)
    assert exc_extra.value.reason_code == "invalid_format"
    (pack_copy / "extra.txt").unlink()

    # Corrupt file without updating manifest
    readme = pack_copy / "README.md"
    orig_readme = readme.read_bytes()
    readme.write_bytes(orig_readme + b"x")
    with pytest.raises(c3.C3ContractError) as exc_file:
        c3.verify_vendored_pack(pack_copy, lock_copy)
    assert exc_file.value.reason_code == "invalid_format"
    readme.write_bytes(orig_readme)

    # Commit mismatch in external lock
    bad_lock = json.loads(lock_copy.read_text(encoding="utf-8"))
    bad_lock["commit"] = "0" * 40
    lock_copy.write_text(json.dumps(bad_lock), encoding="utf-8")
    with pytest.raises(c3.C3ContractError) as exc_commit:
        c3.verify_vendored_pack(pack_copy, lock_copy)
    assert exc_commit.value.reason_code == "invalid_format"

    # Malformed lock JSON / extra keys / wrong schema_version
    for payload in (
        b"{bad",
        _to_bytes({**bad_lock, "commit": EXPECTED_DEF_SHA, "extra": 1}),
        _to_bytes(
            {**bad_lock, "commit": EXPECTED_DEF_SHA, "schema_version": True}
        ),
        _to_bytes(
            {
                **bad_lock,
                "commit": EXPECTED_DEF_SHA,
                "path": "/abs/path",
            }
        ),
    ):
        lock_copy.write_bytes(payload)
        with pytest.raises(c3.C3ContractError) as exc_lock:
            c3.verify_vendored_pack(pack_copy, lock_copy)
        assert exc_lock.value.reason_code == "invalid_format"


def test_all_vectors_counts_and_execution() -> None:
    vectors_doc = _load_vectors()
    vectors = vectors_doc["vectors"]
    valid_vecs = [v for v in vectors if v["expected_valid"]]
    invalid_vecs = [v for v in vectors if not v["expected_valid"]]
    assert len(valid_vecs) == 21
    assert len(invalid_vecs) == 26

    for vec in valid_vecs:
        result = _dispatch_vector(vec, vectors_doc)
        kind = vec["kind"]
        if kind == "bundle":
            canon = audit_common.canonical_json_bytes(result)
            assert result["claim_count"] == vec["expected_claim_count"]
            assert result["row_count"] == vec["expected_row_count"]
            assert len(canon) == vec["expected_size_bytes"]
            assert audit_common.sha256_bytes(canon) == (
                vec["expected_content_sha256"]
            )
            rels = sorted({r["relation"] for r in result["claim_evidence"]})
            assert rels == vec["expected_relations"]
        elif kind == "delivery_envelope":
            assert result["delivery_state"] == vec["expected_delivery_state"]
        elif kind == "evidence_page":
            assert result["page_sha256"] == vec["expected_page_sha256"]
        elif kind == "jsonl_export":
            assert len(result) == vec["expected_record_count"]
            total_lines = sum(len(rec["lines"]) for rec in result)
            assert total_lines == vec["expected_line_count"]
            states = [rec["bundle_state"] for rec in result]
            assert states == vec["expected_bundle_states"]
        elif kind == "s19_recipe":
            exp = vectors_doc["s19_recipe_expected"]
            canon = audit_common.canonical_json_bytes(result)
            assert result["claim_count"] == exp["expected_claim_count"]
            assert result["row_count"] == exp["expected_row_count"]
            assert len(canon) == exp["expected_size_bytes"]
            assert len(canon) > exp["min_event_boundary_bytes"]
            assert audit_common.sha256_bytes(canon) == (
                exp["expected_content_sha256"]
            )
            supports = sum(
                1
                for r in result["claim_evidence"]
                if r["relation"] == "supports"
            )
            contradicts = sum(
                1
                for r in result["claim_evidence"]
                if r["relation"] == "contradicts"
            )
            assert supports == exp["supports_row_count"]
            assert contradicts == exp["contradicts_row_count"]
            first_con = canon.index(b'"relation":"contradicts"')
            assert first_con > exp["first_contradicts_byte_offset_gt"]
        elif kind == "s21_vectors":
            assert len(result) == len(vectors_doc["s21_benchmark_vectors"])

    for vec in invalid_vecs:
        with pytest.raises(c3.C3ContractError) as exc_info:
            _dispatch_vector(vec, vectors_doc)
        assert exc_info.value.reason_code == vec["expected_reason_code"], (
            vec["id"]
        )
        assert exc_info.value.field_path == vec["expected_field_path"], (
            vec["id"]
        )


def test_s20_cross_revision_sequence() -> None:
    vectors_doc = _load_vectors()
    seq = vectors_doc["s20_sequence"]
    tracker = c3.RevisionTracker()
    for rel_path in seq["arrival_order"]:
        bundle = c3.read_bundle(_read_fixture(rel_path))
        outcome = tracker.ingest(bundle)
        assert outcome in {"accepted", "archived"}

    assert tracker.active is not None
    assert tracker.active["answer_identity"]["output_revision"] == (
        seq["active_revision"]
    )
    assert tracker.active["verification_id"] == seq["active_verification_id"]
    assert [
        b["answer_identity"]["output_revision"] for b in tracker.archived
    ] == seq["archived_revisions"]
    assert [b["verification_id"] for b in tracker.archived] == (
        seq["archived_verification_ids"]
    )

    # Ascending arrival promotes newer revision and archives older revision.
    rev1 = c3.read_bundle(_read_fixture(seq["arrival_order"][1]))
    rev2 = c3.read_bundle(_read_fixture(seq["arrival_order"][0]))
    asc = c3.RevisionTracker()
    assert asc.ingest(rev1) == "accepted"
    assert asc.ingest(rev2) == "accepted"
    assert asc.active is not None
    assert asc.active["verification_id"] == "ver-s20-r2"
    assert [b["verification_id"] for b in asc.archived] == ["ver-s20-r1"]

    # Idempotent replay vs conflicting same-revision frame.
    assert asc.ingest(copy.deepcopy(rev2)) == "unchanged"
    conflict = copy.deepcopy(rev2)
    conflict["scope_summary"] = "Conflicting revision 2 payload."
    with pytest.raises(c3.C3ContractError) as exc_info:
        asc.ingest(conflict)
    assert exc_info.value.reason_code == "identifier_conflict"


def test_bundle_version_and_null_doc_invariants() -> None:
    s5 = json.loads(
        _read_fixture(
            "fixtures/valid/s5_contradict_and_unsupported_bundle.json"
        ).decode("utf-8")
    )

    # upstream version with non-null byte length
    b1 = copy.deepcopy(s5)
    b1["material_summary"][0]["version_byte_length"] = 10
    with pytest.raises(c3.C3ContractError) as e1:
        c3.read_bundle(_to_bytes(b1))
    assert e1.value.reason_code == "invalid_format"

    # content_hash with non-64-hex version
    b2 = copy.deepcopy(s5)
    b2["material_summary"][1]["version"] = "not-a-sha"
    with pytest.raises(c3.C3ContractError) as e2:
        c3.read_bundle(_to_bytes(b2))
    assert e2.value.reason_code == "invalid_format"

    # version=None with version_source="upstream"
    b3 = copy.deepcopy(s5)
    b3["material_summary"][0]["version"] = None
    with pytest.raises(c3.C3ContractError) as e3:
        c3.read_bundle(_to_bytes(b3))
    assert e3.value.reason_code == "invalid_format"

    # unsupported row coexisting with another row for same claim
    b4 = copy.deepcopy(s5)
    extra_row = copy.deepcopy(b4["claim_evidence"][3])
    extra_row["claim_id"] = "claim-001"
    extra_row["text"] = b4["claim_inventory"][0]["text"]
    extra_row["associations"] = [
        {"occurrence_id": "occ-s5-001", "source_scope": "same_round_other"}
    ]
    b4["claim_evidence"].append(extra_row)
    b4["row_count"] = len(b4["claim_evidence"])
    with pytest.raises(c3.C3ContractError) as e4:
        c3.read_bundle(_to_bytes(b4))
    assert e4.value.reason_code == "invalid_format"

    # unsupported row with non-null snippet
    b5 = copy.deepcopy(s5)
    b5["claim_evidence"][3]["snippet"] = "should be null"
    with pytest.raises(c3.C3ContractError) as e5:
        c3.read_bundle(_to_bytes(b5))
    assert e5.value.reason_code == "invalid_format"

    # no_checkable_material claim with evidence row
    b6 = copy.deepcopy(s5)
    bad_row = copy.deepcopy(b6["claim_evidence"][0])
    bad_row["claim_id"] = "claim-005"
    bad_row["text"] = b6["claim_inventory"][4]["text"]
    bad_row["associations"] = [
        {"occurrence_id": "occ-s5-005", "source_scope": "same_round_other"}
    ]
    b6["claim_evidence"].append(bad_row)
    b6["row_count"] = len(b6["claim_evidence"])
    with pytest.raises(c3.C3ContractError) as e6:
        c3.read_bundle(_to_bytes(b6))
    assert e6.value.reason_code == "invalid_format"

    # snippet boundary: 280 emoji allowed, 281 rejected
    b7 = copy.deepcopy(s5)
    b7["claim_evidence"][0]["snippet"] = "🌾" * 280
    assert c3.read_bundle(_to_bytes(b7))["row_count"] == 4
    b7["claim_evidence"][0]["snippet"] = "🌾" * 281
    with pytest.raises(c3.C3ContractError) as e7:
        c3.read_bundle(_to_bytes(b7))
    assert e7.value.reason_code == "invalid_format"

    # D32: inaccessible original citation cannot carry relation
    b8 = copy.deepcopy(s5)
    b8["claim_inventory"][3]["occurrences"][0]["original_citations"][0][
        "relation"
    ] = "supports"
    with pytest.raises(c3.C3ContractError) as e8:
        c3.read_bundle(_to_bytes(b8))
    assert e8.value.reason_code == "invalid_format"

    # D32: inaccessible original citation requires non-blank reason
    b9 = copy.deepcopy(s5)
    b9["claim_inventory"][3]["occurrences"][0]["original_citations"][0][
        "inaccessible_reason"
    ] = None
    with pytest.raises(c3.C3ContractError) as e9:
        c3.read_bundle(_to_bytes(b9))
    assert e9.value.reason_code == "invalid_format"


def test_bundle_record_kind_and_identity_conflicts() -> None:
    s4 = json.loads(
        _read_fixture(
            "fixtures/valid/s4_two_claims_same_doc_bundle.json"
        ).decode("utf-8")
    )

    # initial forbids parent_verification_id
    b1 = copy.deepcopy(s4)
    b1["parent_verification_id"] = "ver-parent"
    with pytest.raises(c3.C3ContractError) as e1:
        c3.read_bundle(_to_bytes(b1))
    assert e1.value.reason_code == "invalid_format"

    # initial forbids supplement source_scope
    b2 = copy.deepcopy(s4)
    b2["claim_evidence"][0]["associations"][0]["source_scope"] = "supplement"
    with pytest.raises(c3.C3ContractError) as e2:
        c3.read_bundle(_to_bytes(b2))
    assert e2.value.reason_code == "invalid_format"

    # supplement requires distinct parent_verification_id
    b3 = copy.deepcopy(s4)
    b3["record_kind"] = "supplement"
    b3["parent_verification_id"] = None
    with pytest.raises(c3.C3ContractError) as e3:
        c3.read_bundle(_to_bytes(b3))
    assert e3.value.reason_code == "invalid_format"

    b4 = copy.deepcopy(s4)
    b4["record_kind"] = "recheck"
    b4["parent_verification_id"] = b4["verification_id"]
    with pytest.raises(c3.C3ContractError) as e4:
        c3.read_bundle(_to_bytes(b4))
    assert e4.value.reason_code == "identifier_conflict"

    # duplicate claim_id -> identifier_conflict
    b5 = copy.deepcopy(s4)
    dup = copy.deepcopy(b5["claim_inventory"][0])
    dup["occurrences"][0]["occurrence_id"] = "occ-dup"
    b5["claim_inventory"].append(dup)
    b5["claim_count"] = len(b5["claim_inventory"])
    with pytest.raises(c3.C3ContractError) as e5:
        c3.read_bundle(_to_bytes(b5))
    assert e5.value.reason_code == "identifier_conflict"

    # mismatched row.text -> identifier_conflict
    b6 = copy.deepcopy(s4)
    b6["claim_evidence"][0]["text"] = "Different claim text."
    with pytest.raises(c3.C3ContractError) as e6:
        c3.read_bundle(_to_bytes(b6))
    assert e6.value.reason_code == "identifier_conflict"

    # duplicate occurrence_id -> identifier_conflict
    b7 = copy.deepcopy(s4)
    b7["claim_inventory"][1]["occurrences"][0]["occurrence_id"] = (
        "occ-s4-001"
    )
    with pytest.raises(c3.C3ContractError) as e7:
        c3.read_bundle(_to_bytes(b7))
    assert e7.value.reason_code == "identifier_conflict"

    # orphan occurrence_id -> invalid_format
    b8 = copy.deepcopy(s4)
    b8["claim_evidence"][0]["associations"][0]["occurrence_id"] = (
        "occ-missing"
    )
    with pytest.raises(c3.C3ContractError) as e8:
        c3.read_bundle(_to_bytes(b8))
    assert e8.value.reason_code == "invalid_format"


def test_companion_envelope_page_request_renewal_binding_export_rules() -> (
    None
):
    # Delivery envelope inline count mismatch
    env = json.loads(
        _read_fixture("fixtures/valid/delivery_inline_non_v2.json").decode(
            "utf-8"
        )
    )
    env_bad = copy.deepcopy(env)
    env_bad["transport_metadata"]["claim_count"] = 99
    with pytest.raises(c3.C3ContractError) as e_env:
        c3.read_delivery_envelope(_to_bytes(env_bad))
    assert e_env.value.reason_code == "invalid_format"

    # Optional defaults omitted still validate cleanly
    env_min = copy.deepcopy(env)
    env_min["claim_evidence_ref"] = None
    env_min.pop("claim_evidence_ref")
    env_min.pop("unavailable_reason")
    _seal_inline_envelope(env_min)
    assert c3.read_delivery_envelope(_to_bytes(env_min))["delivery_state"] == (
        "inline"
    )

    # EvidencePage view mismatch & next_cursor invariant
    page_inv = json.loads(
        _read_fixture("fixtures/valid/evidence_page_inventory.json").decode(
            "utf-8"
        )
    )
    p_bad1 = copy.deepcopy(page_inv)
    p_bad1["claim_id"] = "claim-001"
    _seal_page(p_bad1)
    with pytest.raises(c3.C3ContractError) as e_p1:
        c3.read_evidence_page(_to_bytes(p_bad1))
    assert e_p1.value.reason_code == "invalid_format"

    p_bad2 = copy.deepcopy(page_inv)
    p_bad2["next_cursor"] = None
    _seal_page(p_bad2)
    with pytest.raises(c3.C3ContractError) as e_p2:
        c3.read_evidence_page(_to_bytes(p_bad2))
    assert e_p2.value.reason_code == "invalid_format"

    page_det = json.loads(
        _read_fixture("fixtures/valid/evidence_page_detail.json").decode(
            "utf-8"
        )
    )
    p_bad3 = copy.deepcopy(page_det)
    p_bad3["items"][1]["claim_id"] = "claim-002"
    _seal_page(p_bad3)
    with pytest.raises(c3.C3ContractError) as e_p3:
        c3.read_evidence_page(_to_bytes(p_bad3))
    assert e_p3.value.reason_code == "invalid_format"

    # VerificationRequest selected with empty targets
    req_bad = {
        "request_kind": "initial",
        "mode": "selected",
        "targets": {"section_ids": [], "quotes": [], "claim_ids": []},
        "supplement": False,
        "recheck_of": None,
    }
    with pytest.raises(c3.C3ContractError) as e_req:
        c3.read_verification_request(_to_bytes(req_bad))
    assert e_req.value.reason_code == "invalid_format"

    # ViewRenewalResult mismatched verification_id
    ren = json.loads(
        _read_fixture("fixtures/valid/view_renewal_v2.json").decode("utf-8")
    )
    ren["claim_evidence_ref"]["verification_id"] = "ver-other"
    with pytest.raises(c3.C3ContractError) as e_ren:
        c3.read_view_renewal(_to_bytes(ren))
    assert e_ren.value.reason_code == "identifier_conflict"

    # ReviewVerificationBinding ref verification_id mismatch
    rb = json.loads(
        _read_fixture(
            "fixtures/valid/review_binding_open_reference.json"
        ).decode("utf-8")
    )
    rb["claim_evidence_ref"]["verification_id"] = "ver-other"
    with pytest.raises(c3.C3ContractError) as e_rb:
        c3.read_review_binding(_to_bytes(rb))
    assert e_rb.value.reason_code == "identifier_conflict"

    # JSONL claim line after evidence line
    lines = _read_fixture("fixtures/valid/web_export_sequence.jsonl").decode(
        "utf-8"
    ).splitlines()
    swapped = list(lines)
    c2 = json.loads(swapped[2])
    e1 = json.loads(swapped[3])
    c2["line_seq"], e1["line_seq"] = 3, 2
    swapped[2] = json.dumps(e1, separators=(",", ":"))
    swapped[3] = json.dumps(c2, separators=(",", ":"))
    with pytest.raises(c3.C3ContractError) as e_jsonl:
        c3.read_jsonl_export(("\n".join(swapped) + "\n").encode("utf-8"))
    assert e_jsonl.value.reason_code == "invalid_format"


def test_strict_json_and_module_independence(tmp_path: Path) -> None:
    for raw in (
        b'{"x": 1e400}',
        b"\xff\xfe",
        b'{"\\uD800": 1}',
        b'{"a": 1} trailing',
    ):
        with pytest.raises(c3.C3ContractError) as exc_info:
            c3.parse_strict_json(raw, field_path="root")
        assert exc_info.value.reason_code == "invalid_format"
        assert exc_info.value.field_path == "root"

    # Zero imports from Phytomni-Bot runtime code
    src = (REPO_ROOT / "scripts" / "c3_contract.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "mcp_server_phytomni" not in alias.name
                assert "mcp_client_phytomni" not in alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert "mcp_server_phytomni" not in node.module
            assert "mcp_client_phytomni" not in node.module

    # Standalone import/execution works from an unrelated cwd
    script = REPO_ROOT / "scripts" / "c3_contract.py"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr


def test_integer_constants_reject_float_equivalents() -> None:
    empty = json.loads(
        _read_fixture("fixtures/valid/empty_inventory_bundle.json").decode(
            "utf-8"
        )
    )
    empty["schema_version"] = 2.0
    with pytest.raises(c3.C3ContractError) as exc_bundle:
        c3.read_bundle(_to_bytes(empty))
    assert exc_bundle.value.reason_code == "invalid_format"
    assert exc_bundle.value.field_path == "schema_version"

    legacy = json.loads(
        _read_fixture("fixtures/valid/s6_legacy_uncollected.json").decode(
            "utf-8"
        )
    )
    legacy["source_schema_version"] = 1.0
    with pytest.raises(c3.C3ContractError) as exc_legacy:
        c3.read_legacy_uncollected(_to_bytes(legacy))
    assert exc_legacy.value.reason_code == "invalid_format"
    assert exc_legacy.value.field_path == "source_schema_version"

    recipe = json.loads(
        _read_fixture("fixtures/valid/s19_size_boundary_recipe.json").decode(
            "utf-8"
        )
    )
    recipe["recipe_version"] = 1.0
    with pytest.raises(c3.C3ContractError) as exc_recipe:
        c3.reconstruct_s19_bundle(_to_bytes(recipe))
    assert exc_recipe.value.reason_code == "invalid_format"
    assert exc_recipe.value.field_path == "recipe_version"


def test_verify_vendored_pack_rejects_in_pack_lock_and_symlink_pack(
    tmp_path: Path,
) -> None:
    pack_copy = tmp_path / "v2"
    lock_copy = tmp_path / "v2.lock.json"
    shutil.copytree(PACK, pack_copy)
    shutil.copy2(LOCK_PATH, lock_copy)

    # Passing an in-pack file (such as SOURCE.json) as the lock must fail.
    with pytest.raises(c3.C3ContractError) as exc_in_pack:
        c3.verify_vendored_pack(pack_copy, pack_copy / vc.SOURCE_NAME)
    assert exc_in_pack.value.reason_code == "invalid_format"
    assert exc_in_pack.value.field_path == "lock"

    # Relative traversal back into the pack must also fail.
    traversal = pack_copy / ".." / "v2" / vc.SOURCE_NAME
    with pytest.raises(c3.C3ContractError) as exc_trav:
        c3.verify_vendored_pack(pack_copy, traversal)
    assert exc_trav.value.reason_code == "invalid_format"
    assert exc_trav.value.field_path == "lock"

    # Symlinked pack directory must be rejected.
    pack_link = tmp_path / "v2_link"
    pack_link.symlink_to(pack_copy, target_is_directory=True)
    with pytest.raises(c3.C3ContractError) as exc_link:
        c3.verify_vendored_pack(pack_link, lock_copy)
    assert exc_link.value.reason_code == "invalid_format"
    assert exc_link.value.field_path == "pack"

    # Lock reached through a symlinked directory pointing into the pack fails.
    with pytest.raises(c3.C3ContractError) as exc_lock_link:
        c3.verify_vendored_pack(pack_copy, pack_link / vc.SOURCE_NAME)
    assert exc_lock_link.value.reason_code == "invalid_format"
    assert exc_lock_link.value.field_path == "lock"


def test_jsonl_export_enforces_header_invariants_for_empty_and_present() -> (
    None
):
    raw_lines = _read_fixture(
        "fixtures/valid/web_export_sequence.jsonl"
    ).decode("utf-8").splitlines()
    # Record 1 (lines 0..5) is present; record 2 (lines 6..7) is empty.
    present_lines = [json.loads(line) for line in raw_lines[:6]]
    empty_lines = [json.loads(line) for line in raw_lines[6:8]]
    for obj in empty_lines:
        obj["record_seq"] = 1

    def _encode(objs: list[dict[str, Any]]) -> bytes:
        return (
            "\n".join(json.dumps(obj, separators=(",", ":")) for obj in objs)
            + "\n"
        ).encode("utf-8")

    cases: list[tuple[str, list[dict[str, Any]], Any, str, str]] = [
        (
            "present_initial_with_parent",
            present_lines,
            lambda h: h.update(parent_verification_id="ver-parent"),
            "invalid_format",
            "header.parent_verification_id",
        ),
        (
            "present_supplement_missing_parent",
            present_lines,
            lambda h: h.update(
                record_kind="supplement", parent_verification_id=None
            ),
            "invalid_format",
            "header.parent_verification_id",
        ),
        (
            "present_recheck_self_link",
            present_lines,
            lambda h: h.update(
                record_kind="recheck",
                parent_verification_id=h["verification_id"],
            ),
            "identifier_conflict",
            "header.parent_verification_id",
        ),
        (
            "present_not_collected",
            present_lines,
            lambda h: h.update(inventory_status="not_collected"),
            "invalid_format",
            "header.inventory_status",
        ),
        (
            "present_incomplete_without_reason",
            present_lines,
            lambda h: h.update(
                verification_status="incomplete", incomplete_reason=None
            ),
            "invalid_format",
            "header.incomplete_reason",
        ),
        (
            "empty_not_collected",
            empty_lines,
            lambda h: h.update(inventory_status="not_collected"),
            "invalid_format",
            "header.inventory_status",
        ),
        (
            "empty_incomplete_without_reason",
            empty_lines,
            lambda h: h.update(
                verification_status="incomplete", incomplete_reason=None
            ),
            "invalid_format",
            "header.incomplete_reason",
        ),
    ]
    for label, base, mutate, exp_code, exp_path in cases:
        mutated = copy.deepcopy(base)
        mutate(mutated[0])
        with pytest.raises(c3.C3ContractError) as exc_info:
            c3.read_jsonl_export(_encode(mutated))
        assert exc_info.value.reason_code == exp_code, label
        assert exc_info.value.field_path == exp_path, label
