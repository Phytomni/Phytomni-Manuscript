"""Independent offline consumer tests for the genome-delivery v1 pack."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import pytest

from scripts import genome_delivery_contract as gd
from scripts import vendor_contract as vc

REPO_ROOT = Path(__file__).resolve().parents[1]
PACK = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "contracts"
    / "bot"
    / "genome-delivery"
    / "v1"
)
LOCK_PATH = PACK.parent / "v1.lock.json"
EXPECTED_BOT_SHA = "4e952a00bea09be303c2f04d41f7a0633edaa582"
EXPECTED_MANIFEST_SHA256 = (
    "8a37163d1bd5d9cf0edfaeb0d55296ecbce46f0019df616a96b73529b3bed027"
)


def _read_json(rel_path: str) -> dict[str, Any]:
    raw = (PACK / rel_path).read_bytes()
    parsed = gd.parse_strict_json(raw, field_path=rel_path)
    assert isinstance(parsed, dict)
    return parsed


def test_vendored_pack_matches_external_lock() -> None:
    lock = gd.verify_vendored_pack(PACK, LOCK_PATH)
    assert lock["repo"] == "Phytomni-Bot"
    assert lock["path"] == "docs/contracts/genome-delivery/v1"
    assert lock["commit"] == EXPECTED_BOT_SHA
    assert lock["schema_version"] == 1
    assert lock["manifest_sha256"] == EXPECTED_MANIFEST_SHA256
    assert vc.check_vendored(PACK) == []


def test_verify_vendored_pack_rejects_tampering_in_pack_lock_and_symlinks(
    tmp_path: Path,
) -> None:
    pack_copy = tmp_path / "v1"
    lock_copy = tmp_path / "v1.lock.json"
    shutil.copytree(PACK, pack_copy)
    shutil.copy2(LOCK_PATH, lock_copy)

    # In-pack lock must be rejected.
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_in_pack:
        gd.verify_vendored_pack(pack_copy, pack_copy / vc.SOURCE_NAME)
    assert exc_in_pack.value.reason_code == gd.REASON_INVALID_FORMAT
    assert exc_in_pack.value.field_path == "lock"

    # Symlinked pack directory must be rejected.
    pack_link = tmp_path / "v1_link"
    pack_link.symlink_to(pack_copy, target_is_directory=True)
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_link:
        gd.verify_vendored_pack(pack_link, lock_copy)
    assert exc_link.value.reason_code == gd.REASON_INVALID_FORMAT
    assert exc_link.value.field_path == "pack"

    # Self-rewriting in-pack MANIFEST + SOURCE is caught by external lock.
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
    assert vc.check_vendored(pack_copy) == []
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_tamper:
        gd.verify_vendored_pack(pack_copy, lock_copy)
    assert exc_tamper.value.reason_code == gd.REASON_INVALID_FORMAT


def test_all_seven_canonical_delivery_cases_match_contract() -> None:
    delivery = _read_json("delivery.json")
    forbidden = frozenset(delivery["forbidden_public_schema_fields"])
    assert len(forbidden) == 25
    cases = {case["id"]: case for case in delivery["cases"]}
    assert len(cases) == 7

    for case_id, case in cases.items():
        fixture = _read_json(f"fixtures/{case_id}.json")
        view = gd.validate_delivery_view(
            fixture, path=case_id, forbidden=forbidden
        )
        exp = case["expected"]

        if "authorized" in exp:
            assert view["authorized"] is exp["authorized"]
        if "access_scope" in exp:
            assert view["access_scope"] == exp["access_scope"]
        if exp.get("files_empty"):
            assert view["files"] == []
            assert view["formal_files"] == []
        if exp.get("candidates_empty"):
            assert view["candidates"] == []
        if "can_control" in exp:
            assert view["can_control"] is exp["can_control"]
        if "can_download" in exp:
            assert view["can_download"] is exp["can_download"]
        if "formal_missing" in exp:
            assert view["formal_missing"] == exp["formal_missing"]
        if exp.get("has_supplements"):
            assert len(view["supplements"]) >= 1
        if "late" in exp:
            assert view["late"] is exp["late"]
        if "complete" in exp:
            assert view["complete"] is exp["complete"]
        if "original_run_status" in exp:
            assert view["original_run_status"] == exp["original_run_status"]
        if "historical_service" in exp:
            assert view["historical_service"] == exp["historical_service"]
        if "current_goal_met" in exp:
            assert view["current_goal_met"] is exp["current_goal_met"]
        if "reusable" in exp:
            assert view["reusable"] is exp["reusable"]
        if "contract_mode" in exp:
            assert view["contract_mode"] == exp["contract_mode"]
        if exp.get("allowed_v2") is False:
            assert view["contract_mode"] == "legacy_readonly"
            assert "axes" not in view
            assert "supplements" not in view
        if exp.get("service_not_success"):
            assert view["service"] != "success"
            assert view["axes"]["service"] != "success"
        for axis in ("delivery", "service", "goal", "reuse"):
            key = f"axes_{axis}"
            if key in exp:
                assert view["axes"][axis] == exp[key]


def test_dual_cutoff_replay_preserves_frozen_primary_statistics() -> None:
    replay = _read_json("fixtures/dual_cutoff_replay.json")
    metrics = gd.verify_dual_cutoff_replay(
        replay["pre_cutoff"], replay["post_cutoff"]
    )
    assert metrics == replay["expected_primary_metrics"]

    # Mutating post-cutoff so late supplement flips complete=True must fail.
    mutated_post = copy.deepcopy(replay["post_cutoff"])
    mutated_post[1]["formal_missing"] = []
    mutated_post[1]["complete"] = True
    mutated_post[1]["axes"]["delivery"] = "late"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_drift:
        gd.verify_dual_cutoff_replay(replay["pre_cutoff"], mutated_post)
    assert exc_drift.value.reason_code == gd.REASON_CUTOFF_DRIFT
    assert exc_drift.value.field_path == "complete_runs"


def test_negative_conflation_duplicate_keys_and_all_25_forbidden_fields() -> (
    None
):
    delivery = _read_json("delivery.json")
    partial = _read_json("fixtures/partial_formal_with_late_supplement.json")

    # 1. All 25 forbidden private fields fail closed recursively.
    for key in delivery["forbidden_public_schema_fields"]:
        leaked = copy.deepcopy(partial)
        leaked["supplements"][0]["files"][0][key] = "redacted-test"
        with pytest.raises(gd.GenomeDeliveryContractError) as exc_priv:
            gd.validate_delivery_view(leaked)
        assert exc_priv.value.reason_code == gd.REASON_PRIVATE_FIELD

    # 2. Supplemental file inside formal files list fails closed.
    merged = copy.deepcopy(partial)
    merged["files"].append(copy.deepcopy(partial["supplements"][0]["files"][0]))
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_merge:
        gd.validate_delivery_view(merged)
    assert exc_merge.value.reason_code == gd.REASON_CONFLATION

    # 3. Supplemental filling formal_missing with complete=True fails closed.
    filled = copy.deepcopy(partial)
    filled["complete"] = True
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_fill:
        gd.validate_delivery_view(filled)
    assert exc_fill.value.reason_code == gd.REASON_CONFLATION

    # 4. bot_ready without web_owner_readable mapped to success fails closed.
    bot_ready = _read_json("fixtures/bot_ready_not_web_success.json")
    bad_ready = copy.deepcopy(bot_ready)
    bad_ready["service"] = "success"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_ready:
        gd.validate_delivery_view(bad_ready)
    assert exc_ready.value.reason_code == gd.REASON_CONFLATION

    # 5. legacy_record marked reusable=True fails closed.
    legacy = _read_json("fixtures/legacy_pre_isolation_readonly.json")
    bad_legacy = copy.deepcopy(legacy)
    bad_legacy["reusable"] = True
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_legacy:
        gd.validate_delivery_view(bad_legacy)
    assert exc_legacy.value.reason_code == gd.REASON_CONFLATION

    # 6. Duplicate JSON keys fail closed.
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_dup:
        gd.parse_strict_json(b'{"run_id": "a", "run_id": "b"}')
    assert exc_dup.value.reason_code == gd.REASON_INVALID_FORMAT


def test_genome_delivery_modules_have_zero_bot_runtime_imports() -> None:
    forbidden_roots = {"mcp_server_phytomni", "mcp_client_phytomni"}
    for rel in (
        "scripts/genome_delivery_contract.py",
        "tests/test_genome_delivery_contract.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots, rel
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_roots, rel
