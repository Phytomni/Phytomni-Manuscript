"""Independent offline consumer tests for the genome-delivery v1 pack."""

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
EXPECTED_BOT_SHA = "6e101fed2e440a1e54badf4f6257000bbbdcdf3e"
EXPECTED_MANIFEST_SHA256 = (
    "bdf3daeae19ba60351b42d52dfa830db3b9bbeed3c4e5ab7191860e0befd2959"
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
        "scripts/audit_common.py",
        "scripts/vendor_contract.py",
        "tests/test_contract_vendor.py",
        "tests/test_genome_delivery_contract.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots, rel
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_roots, rel


def test_genome_delivery_contract_imports_cleanly_under_python_dash_s() -> (
    None
):
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import scripts.genome_delivery_contract as m; "
                "assert m.CONTRACT_NAME == 'genome-delivery'"
            ),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def _sample_v2_views() -> list[dict[str, Any]]:
    return [
        _read_json("fixtures/partial_formal_with_late_supplement.json"),
        _read_json("fixtures/post_delivery_key_evidence_correction.json"),
        _read_json("fixtures/bot_ready_not_web_success.json"),
        _read_json("fixtures/legacy_pre_isolation_readonly.json"),
        _read_json("fixtures/delegated_file_only.json"),
        _read_json("fixtures/outsider_denied.json"),
    ]


def _sample_freeze_digest() -> dict[str, str]:
    return {
        "bot_commit_sha": EXPECTED_BOT_SHA,
        "wheel_sha256": "1" * 64,
        "execution_runtime_archive_sha256": "2" * 64,
        "execution_runtime_manifest_sha256": "3" * 64,
        "delivery_pack_manifest_sha256": EXPECTED_MANIFEST_SHA256,
    }


def test_provenance_sidecar_write_readback_and_lock_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = gd.verify_vendored_pack(PACK, LOCK_PATH)
    views = _sample_v2_views()

    wheel_file = tmp_path / "private_build" / "phytomni_bot-0.1.5.whl"
    wheel_file.parent.mkdir(parents=True)
    wheel_file.write_bytes(b"synthetic-wheel-payload")
    runtime_arc = tmp_path / "private_build" / "execution_runtime.tar.gz"
    runtime_arc.write_bytes(b"synthetic-runtime-archive")
    runtime_man = tmp_path / "private_build" / "execution_runtime.manifest"
    runtime_man.write_bytes(b"synthetic-runtime-manifest")
    private_src = tmp_path / "1-3_0001_private_export.json"
    private_src.write_bytes(b'{"synthetic": true}\n')

    freeze = gd.build_candidate_freeze_digest(
        bot_commit_sha=lock["commit"],
        wheel_sha256=wheel_file,
        execution_runtime_archive_sha256=runtime_arc,
        execution_runtime_manifest_sha256=runtime_man,
        delivery_pack_manifest_sha256=PACK / vc.MANIFEST_NAME,
    )
    assert freeze["delivery_pack_manifest_sha256"] == EXPECTED_MANIFEST_SHA256
    assert freeze["wheel_sha256"] == hashlib.sha256(
        b"synthetic-wheel-payload"
    ).hexdigest()

    write_calls: list[Path] = []
    real_write = audit_common.write_provenance

    def _spy_write(path: Path, **kwargs: Any) -> Path:
        write_calls.append(path)
        return real_write(path, **kwargs)

    monkeypatch.setattr(audit_common, "write_provenance", _spy_write)

    out_hex = hashlib.sha256(b"summary-table").hexdigest()
    sidecar_path = tmp_path / "genome-delivery-provenance.json"
    returned = gd.write_delivery_provenance_sidecar(
        sidecar_path,
        views,
        source_sha256={
            "exported_views": private_src,
            "delivery_pack_manifest": PACK / vc.MANIFEST_NAME,
        },
        outputs={"genome_delivery_summary.tsv": out_hex},
        candidate_freeze_digest=freeze,
        exclusions={"legacy_readonly_views": 1},
        expected_lock=lock,
    )
    assert returned == sidecar_path
    assert write_calls == [sidecar_path]

    raw_text = sidecar_path.read_text(encoding="utf-8")
    assert raw_text.endswith("\n")
    for leaked_hint in (
        "1-3_0001",
        "private_export.json",
        "private_build",
        "phytomni_bot-0.1.5.whl",
        str(tmp_path),
    ):
        assert leaked_hint not in raw_text

    loaded = gd.load_and_validate_delivery_provenance_sidecar(
        sidecar_path, expected_lock=lock
    )
    assert loaded["schema_version"] == gd.PROVENANCE_SCHEMA_VERSION
    assert loaded["rule_version"] == gd.PROVENANCE_RULE_VERSION
    assert loaded["mode"] == gd.PROVENANCE_MODE_DEFAULT
    assert loaded["contract_name"] == gd.CONTRACT_NAME
    assert loaded["contract_generation"] == gd.SCHEMA_VERSION
    assert loaded["contract_version"] == gd.CONTRACT_VERSION
    assert loaded["exclusions"] == {"legacy_readonly_views": 1}

    gp = loaded["group_provenance"]
    assert gp["formal_group_count"] == 5
    assert gp["supplemental_group_count"] == 1
    assert gp["late_supplemental_group_count"] == 1
    assert gp["formal_group_ids"] == ["g-f", "g-f", "g-f", "g-f", "g-f"]
    assert gp["supplemental_group_ids"] == ["g-s"]
    assert gp["formal_file_count"] == 8
    assert gp["supplemental_file_count"] == 1
    assert gp["formal_missing_by_run"]["run-case-partial-late"] == ["report"]
    assert gp["supplemental_groups"][0]["delivered_late"] is True
    assert gp["supplemental_groups"][0]["linked_late"] is True

    axes_summary = loaded["verdict_axes_summary"]
    assert axes_summary["total_runs"] == 6
    assert set(axes_summary["axes"]) == {
        "execution",
        "delivery",
        "service",
        "goal",
        "reproduction",
        "reuse",
    }
    for counts in axes_summary["axes"].values():
        assert sum(counts.values()) == 6

    corr = axes_summary["by_run"]["run-case-correction"]
    assert corr["historical_service"] == "success"
    assert corr["axes"]["service"] == "success"
    assert corr["current_goal_met"] is False
    assert corr["axes"]["goal"] == "unmet"
    assert corr["reusable"] is False
    assert corr["axes"]["reuse"] == "invalidated"

    bot_only = axes_summary["by_run"]["run-case-bot-ready"]
    assert bot_only["bot_ready"] is True
    assert bot_only["web_owner_readable"] is False
    assert bot_only["service"] != "success"
    assert bot_only["complete"] is False

    legacy_entry = axes_summary["by_run"]["run-case-legacy"]
    assert legacy_entry["legacy_record"] is True
    assert legacy_entry["reusable"] is False
    assert legacy_entry["axes"]["reuse"] == "historical_only"

    assert loaded["reproduction_diff"]["total_runs"] == 6
    assert loaded["reproduction_diff"]["incomplete_runs"] == 0
    assert loaded["candidate_freeze_digest"] == freeze
    assert loaded["release_fence"] == {
        "a20_status": "unverified",
        "platform_enforcement": "unverified",
        "release_owner_signoff": "pending_signoff",
        "release_allowed": False,
    }
    assert loaded["denominators"]["bot_ready_without_web_readable_runs"] == 1
    assert loaded["denominators"]["historical_service_success_runs"] == 2
    assert loaded["denominators"]["goal_met_runs"] == 1
    assert loaded["denominators"]["reusable_runs"] == 0
    assert loaded["denominators"]["late_supplemented_runs"] == 1
    assert loaded["denominators"]["legacy_record_runs"] == 1

    # Dual-cutoff replay post-cutoff batch with shared group_id validates.
    replay = _read_json("fixtures/dual_cutoff_replay.json")
    replay_sidecar = tmp_path / "dual-cutoff-provenance.json"
    gd.write_delivery_provenance_sidecar(
        replay_sidecar,
        replay["post_cutoff"],
        source_sha256={"replay": out_hex},
        outputs={"replay.tsv": out_hex},
        candidate_freeze_digest=freeze,
        expected_lock=lock,
    )
    replay_loaded = gd.load_and_validate_delivery_provenance_sidecar(
        replay_sidecar, expected_lock=lock
    )
    assert replay_loaded["group_provenance"]["formal_group_count"] == 2
    assert replay_loaded["group_provenance"]["supplemental_group_count"] == 1

    # Unconfirmed legacy_readonly view cannot enter a v2 provenance sidecar.
    legacy_view = _read_json("fixtures/unconfirmed_consumer_downgraded.json")
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_legacy:
        gd.build_delivery_provenance_sidecar(
            [legacy_view],
            source_sha256={"src": out_hex},
            outputs={"out": out_hex},
            candidate_freeze_digest=freeze,
        )
    assert exc_legacy.value.reason_code == gd.REASON_INVALID_FORMAT


def test_provenance_sidecar_rejects_conflation_and_axes_tampering() -> None:
    out_hex = "a" * 64
    base = gd.build_delivery_provenance_sidecar(
        _sample_v2_views(),
        source_sha256={"src": out_hex},
        outputs={"out": out_hex},
        candidate_freeze_digest=_sample_freeze_digest(),
    )

    # 1. Supplemental group misfiled into formal_groups.
    bad = copy.deepcopy(base)
    bad["group_provenance"]["formal_groups"][0]["category"] = "supplemental"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_delivery_provenance_sidecar(bad)
    assert exc.value.reason_code == gd.REASON_CONFLATION

    # 2. Formal group misfiled into supplemental_groups.
    bad = copy.deepcopy(base)
    bad["group_provenance"]["supplemental_groups"][0]["category"] = "formal"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_delivery_provenance_sidecar(bad)
    assert exc.value.reason_code == gd.REASON_CONFLATION

    # 3. Supplemental file inside formal group's file_digests.
    bad = copy.deepcopy(base)
    bad["group_provenance"]["formal_groups"][0]["file_digests"][0][
        "category"
    ] = "supplemental"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_delivery_provenance_sidecar(bad)
    assert exc.value.reason_code == gd.REASON_CONFLATION

    # 4. Formal group marked linked_late=True.
    bad = copy.deepcopy(base)
    bad["group_provenance"]["formal_groups"][0]["linked_late"] = True
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_delivery_provenance_sidecar(bad)
    assert exc.value.reason_code == gd.REASON_CONFLATION

    # 5. Same (run_id, group_id) appearing in both formal and supplemental.
    bad = copy.deepcopy(base)
    bad["group_provenance"]["supplemental_groups"][0]["group_id"] = "g-f"
    bad["group_provenance"]["supplemental_group_ids"] = ["g-f"]
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_delivery_provenance_sidecar(bad)
    assert exc.value.reason_code == gd.REASON_CONFLATION

    # 6. Same (run_id, file_id) appearing in both formal and supplemental.
    bad = copy.deepcopy(base)
    bad["group_provenance"]["supplemental_groups"][0]["file_digests"][0][
        "file_id"
    ] = "f-tbl"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_delivery_provenance_sidecar(bad)
    assert exc.value.reason_code == gd.REASON_CONFLATION

    # 7. Tampered late_supplemental_group_count.
    bad = copy.deepcopy(base)
    bad["group_provenance"]["late_supplemental_group_count"] = 0
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_delivery_provenance_sidecar(bad)
    assert exc.value.reason_code == gd.REASON_CONFLATION

    # 8. Supplemental group satisfying formal_missing with complete=True.
    bad = copy.deepcopy(base)
    bad["verdict_axes_summary"]["by_run"]["run-case-partial-late"][
        "complete"
    ] = True
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_delivery_provenance_sidecar(bad)
    assert exc.value.reason_code == gd.REASON_CONFLATION

    # 9. Collapsed 6 axes (missing one axis).
    bad = copy.deepcopy(base)
    del bad["verdict_axes_summary"]["axes"]["reuse"]
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_delivery_provenance_sidecar(bad)
    assert exc.value.reason_code == gd.REASON_INVALID_FORMAT

    # 10. Tampered axis histogram counts disagreeing with by_run.
    bad = copy.deepcopy(base)
    bad["verdict_axes_summary"]["axes"]["service"] = {"success": 6}
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_delivery_provenance_sidecar(bad)
    assert exc.value.reason_code == gd.REASON_CONFLATION

    # 11. bot_ready without web_owner_readable promoted to service=success.
    bad = copy.deepcopy(base)
    bad["verdict_axes_summary"]["by_run"]["run-case-bot-ready"][
        "service"
    ] = "success"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_delivery_provenance_sidecar(bad)
    assert exc.value.reason_code == gd.REASON_CONFLATION

    # 12. legacy_record flipped to reusable=True.
    bad = copy.deepcopy(base)
    bad["verdict_axes_summary"]["by_run"]["run-case-legacy"][
        "reusable"
    ] = True
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_delivery_provenance_sidecar(bad)
    assert exc.value.reason_code == gd.REASON_CONFLATION

    # 13. reproduction_diff with missing_items marked incomplete=False.
    bad = copy.deepcopy(base)
    bad["reproduction_diff"]["by_run"]["run-case-partial-late"][
        "missing_items"
    ] = ["env"]
    bad["reproduction_diff"]["runs_with_missing_items"] = 1
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_delivery_provenance_sidecar(bad)
    assert exc.value.reason_code == gd.REASON_CONFLATION

    # 14. Duplicate run_id in views fails closed.
    dup = _read_json("fixtures/partial_formal_with_late_supplement.json")
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.build_delivery_provenance_sidecar(
            [dup, copy.deepcopy(dup)],
            source_sha256={"src": out_hex},
            outputs={"out": out_hex},
            candidate_freeze_digest=_sample_freeze_digest(),
        )
    assert exc.value.reason_code == gd.REASON_CONFLATION


@pytest.mark.parametrize(
    "bad_commit",
    [
        "A" * 40,
        "a" * 39,
        "a" * 41,
        "a" * 64,
        "g" * 40,
        ("a" * 40) + "\n",
        "",
        None,
        123,
    ],
)
def test_candidate_freeze_digest_rejects_malformed_commit_sha(
    bad_commit: Any,
) -> None:
    digest = _sample_freeze_digest()
    digest["bot_commit_sha"] = bad_commit
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_candidate_freeze_digest(digest)
    assert exc.value.reason_code == gd.REASON_INVALID_DIGEST
    assert exc.value.field_path == "candidate_freeze_digest.bot_commit_sha"


@pytest.mark.parametrize(
    "field",
    [
        "wheel_sha256",
        "execution_runtime_archive_sha256",
        "execution_runtime_manifest_sha256",
        "delivery_pack_manifest_sha256",
    ],
)
@pytest.mark.parametrize(
    "bad_sha",
    [
        "A" * 64,
        "a" * 40,
        "a" * 63,
        "a" * 65,
        "z" * 64,
        ("a" * 64) + "\n",
        "/tmp/wheel.whl",
        None,
        True,
    ],
)
def test_candidate_freeze_digest_rejects_malformed_sha256(
    field: str, bad_sha: Any
) -> None:
    digest = _sample_freeze_digest()
    digest[field] = bad_sha
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_candidate_freeze_digest(digest)
    assert exc.value.reason_code == gd.REASON_INVALID_DIGEST
    assert exc.value.field_path == f"candidate_freeze_digest.{field}"


def test_candidate_freeze_digest_lock_mismatch_and_symlink_rejection(
    tmp_path: Path,
) -> None:
    lock = gd.verify_vendored_pack(PACK, LOCK_PATH)

    wrong_commit = _sample_freeze_digest()
    wrong_commit["bot_commit_sha"] = "0" * 40
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_commit:
        gd.validate_candidate_freeze_digest(wrong_commit, expected_lock=lock)
    assert exc_commit.value.reason_code == gd.REASON_INVALID_DIGEST

    wrong_manifest = _sample_freeze_digest()
    wrong_manifest["delivery_pack_manifest_sha256"] = "0" * 64
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_man:
        gd.validate_candidate_freeze_digest(wrong_manifest, expected_lock=lock)
    assert exc_man.value.reason_code == gd.REASON_INVALID_DIGEST

    real_whl = tmp_path / "bot.whl"
    real_whl.write_bytes(b"whl")
    link_whl = tmp_path / "bot_link.whl"
    link_whl.symlink_to(real_whl)
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_link:
        gd.build_candidate_freeze_digest(
            bot_commit_sha=EXPECTED_BOT_SHA,
            wheel_sha256=link_whl,
            execution_runtime_archive_sha256="2" * 64,
            execution_runtime_manifest_sha256="3" * 64,
            delivery_pack_manifest_sha256=EXPECTED_MANIFEST_SHA256,
        )
    assert exc_link.value.reason_code == gd.REASON_INVALID_FORMAT

    # Malformed file content_digest inside group_provenance also fails closed.
    out_hex = "a" * 64
    sidecar = gd.build_delivery_provenance_sidecar(
        _sample_v2_views(),
        source_sha256={"src": out_hex},
        outputs={"out": out_hex},
        candidate_freeze_digest=_sample_freeze_digest(),
    )
    sidecar["group_provenance"]["formal_groups"][0]["file_digests"][0][
        "content_digest"
    ] = "NOT-A-SHA256"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_file_sha:
        gd.validate_delivery_provenance_sidecar(sidecar)
    assert exc_file_sha.value.reason_code == gd.REASON_INVALID_DIGEST


@pytest.mark.parametrize(
    ("a20_status", "platform_enforcement", "release_owner_signoff"),
    [
        ("unverified", "verified", "signed"),
        ("failed", "verified", "signed"),
        ("verified", "unverified", "signed"),
        ("verified", "failed", "signed"),
        ("verified", "verified", "pending_signoff"),
        ("verified", "verified", "rejected"),
        ("unverified", "unverified", "pending_signoff"),
    ],
)
def test_release_fence_rejects_release_allowed_when_gates_unsatisfied(
    tmp_path: Path,
    a20_status: str,
    platform_enforcement: str,
    release_owner_signoff: str,
) -> None:
    fence = {
        "a20_status": a20_status,
        "platform_enforcement": platform_enforcement,
        "release_owner_signoff": release_owner_signoff,
        "release_allowed": True,
    }
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_release_fence(fence)
    assert exc.value.reason_code == gd.REASON_RELEASE_FENCE
    assert exc.value.field_path == "release_fence.release_allowed"

    # Writing a sidecar with a violated fence fails closed before disk I/O.
    out_path = tmp_path / "blocked-sidecar.json"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_write:
        gd.write_delivery_provenance_sidecar(
            out_path,
            _sample_v2_views(),
            source_sha256={"src": "a" * 64},
            outputs={"out": "b" * 64},
            candidate_freeze_digest=_sample_freeze_digest(),
            release_fence=fence,
        )
    assert exc_write.value.reason_code == gd.REASON_RELEASE_FENCE
    assert not out_path.exists()


def test_release_fence_accepts_conservative_and_fully_verified_states() -> (
    None
):
    default_fence = gd.build_release_fence()
    assert default_fence == {
        "a20_status": "unverified",
        "platform_enforcement": "unverified",
        "release_owner_signoff": "pending_signoff",
        "release_allowed": False,
    }
    released = gd.build_release_fence(
        a20_status="verified",
        platform_enforcement="verified",
        release_owner_signoff="signed",
        release_allowed=True,
    )
    assert released["release_allowed"] is True

    conservative_hold = gd.build_release_fence(
        a20_status="verified",
        platform_enforcement="verified",
        release_owner_signoff="signed",
        release_allowed=False,
    )
    assert conservative_hold["release_allowed"] is False

    for bad_fence in (
        {**default_fence, "a20_status": "approved"},
        {**default_fence, "platform_enforcement": ""},
        {**default_fence, "release_owner_signoff": "verified"},
        {**default_fence, "release_allowed": 1},
    ):
        with pytest.raises(gd.GenomeDeliveryContractError) as exc:
            gd.validate_release_fence(bad_fence)
        assert exc.value.reason_code == gd.REASON_INVALID_FORMAT


def test_provenance_sidecar_rejects_all_25_forbidden_fields_and_bad_io(
    tmp_path: Path,
) -> None:
    delivery = _read_json("delivery.json")
    forbidden_keys = delivery["forbidden_public_schema_fields"]
    assert len(forbidden_keys) == 25

    out_hex = "a" * 64
    base = gd.build_delivery_provenance_sidecar(
        _sample_v2_views(),
        source_sha256={"src": out_hex},
        outputs={"out": out_hex},
        candidate_freeze_digest=_sample_freeze_digest(),
    )

    for idx, key in enumerate(forbidden_keys):
        leaked = copy.deepcopy(base)
        slot = idx % 6
        if slot == 0:
            leaked[key] = "redacted"
        elif slot == 1:
            leaked["denominators"][key] = "redacted"
        elif slot == 2:
            leaked["group_provenance"]["supplemental_groups"][0][
                "file_digests"
            ][0][key] = "redacted"
        elif slot == 3:
            leaked["reproduction_diff"]["by_run"]["run-case-partial-late"][
                "substitutions"
            ].append({key: "redacted"})
        elif slot == 4:
            leaked["candidate_freeze_digest"][key] = "redacted"
        else:
            leaked["release_fence"][key] = "redacted"
        with pytest.raises(gd.GenomeDeliveryContractError) as exc_priv:
            gd.validate_delivery_provenance_sidecar(leaked)
        assert exc_priv.value.reason_code == gd.REASON_PRIVATE_FIELD

    # Forbidden key in source_sha256 fails closed during build as well.
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_src:
        gd.build_delivery_provenance_sidecar(
            _sample_v2_views(),
            source_sha256={"owner_secret": out_hex},
            outputs={"out": out_hex},
            candidate_freeze_digest=_sample_freeze_digest(),
        )
    assert exc_src.value.reason_code == gd.REASON_PRIVATE_FIELD

    # Symlink write/readback, BOM, duplicate keys, and NaN fail closed.
    real_sidecar = tmp_path / "real-sidecar.json"
    gd.write_delivery_provenance_sidecar(
        real_sidecar,
        _sample_v2_views(),
        source_sha256={"src": out_hex},
        outputs={"out": out_hex},
        candidate_freeze_digest=_sample_freeze_digest(),
    )
    baseline_bytes = real_sidecar.read_bytes()
    link_sidecar = tmp_path / "link-sidecar.json"
    link_sidecar.symlink_to(real_sidecar)

    with pytest.raises(gd.GenomeDeliveryContractError) as exc_wlink:
        gd.write_delivery_provenance_sidecar(
            link_sidecar,
            _sample_v2_views(),
            source_sha256={"src": out_hex},
            outputs={"out": out_hex},
            candidate_freeze_digest=_sample_freeze_digest(),
        )
    assert exc_wlink.value.reason_code == gd.REASON_INVALID_FORMAT
    assert real_sidecar.read_bytes() == baseline_bytes

    with pytest.raises(gd.GenomeDeliveryContractError) as exc_rlink:
        gd.load_and_validate_delivery_provenance_sidecar(link_sidecar)
    assert exc_rlink.value.reason_code == gd.REASON_INVALID_FORMAT

    bom_file = tmp_path / "bom-sidecar.json"
    bom_file.write_bytes(b"\xef\xbb\xbf" + baseline_bytes)
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_bom:
        gd.load_and_validate_delivery_provenance_sidecar(bom_file)
    assert exc_bom.value.reason_code == gd.REASON_INVALID_FORMAT

    dup_file = tmp_path / "dup-sidecar.json"
    dup_file.write_bytes(b'{"mode": "a", "mode": "b"}\n')
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_dup:
        gd.load_and_validate_delivery_provenance_sidecar(dup_file)
    assert exc_dup.value.reason_code == gd.REASON_INVALID_FORMAT

    nan_out = tmp_path / "nan-sidecar.json"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_nan:
        gd.write_delivery_provenance_sidecar(
            nan_out,
            _sample_v2_views(),
            source_sha256={"src": out_hex},
            outputs={"out": out_hex},
            candidate_freeze_digest=_sample_freeze_digest(),
            denominators={"bad_float": float("nan")},
        )
    assert exc_nan.value.reason_code == gd.REASON_INVALID_FORMAT
    assert not nan_out.exists()


def test_r5_r6_eleven_cross_scenarios_load_replay_and_match_lock() -> None:
    delivery = _read_json("delivery.json")
    forbidden = frozenset(delivery["forbidden_public_schema_fields"])
    assert len(forbidden) == 25

    lock, suite = gd.load_and_validate_r5_r6_cross_cases(
        PACK, LOCK_PATH, forbidden=forbidden
    )
    assert lock["commit"] == EXPECTED_BOT_SHA
    assert lock["manifest_sha256"] == EXPECTED_MANIFEST_SHA256
    assert suite["scenario_count"] == 11
    assert len(suite["scenarios"]) == 11
    assert len(suite["primary_views"]) == 11
    assert len(suite["all_views"]) == 24
    assert (
        tuple(sc["id"] for sc in suite["scenarios"])
        == gd.EXPECTED_R5_R6_SCENARIO_IDS
    )

    raw_suite = _read_json(gd.R5_R6_FIXTURE_RELPATH)
    assert (
        gd.find_forbidden_private_fields(raw_suite, forbidden=forbidden) == ()
    )

    report = gd.replay_r5_r6_cross_cases(raw_suite, forbidden=forbidden)
    assert report["suite"] == gd.R5_R6_SUITE_NAME
    assert report["scenario_count"] == 11
    assert report["total_views"] == 24
    assert report["checked_expectations"] == sum(
        len(sc["expected"]) for sc in suite["scenarios"]
    )
    assert report["checked_expectations"] >= 45
    assert report["primary_metrics"] == {
        "total_runs": 11,
        "complete_runs": 4,
        "service_success_runs": 4,
        "goal_met_runs": 3,
        "reusable_runs": 3,
        "late_supplemented_runs": 4,
    }

    by_id = {sc["id"]: sc for sc in suite["scenarios"]}
    for late_supp_id in (
        "r5_r6_04_late_evidence_selection_lock",
        "r5_r6_06_multi_failure_formal_vs_supplemental_invariance",
        "r5_r6_09_expired_confirmation_and_supplemental_reuse",
        "r5_r6_11_post_close_late_delivery_identity_and_frozen_batch",
    ):
        dv = by_id[late_supp_id]["delivery_view"]
        assert dv["complete"] is False
        assert dv["formal_missing"] == ["report"]
        assert len(dv["formal_groups"]) == 1
        assert len(dv["supplements"]) == 1
        assert dv["axes"]["delivery"] == "late_supplemented"
        assert dv["historical_service"] == "failed"

    sc10 = by_id[
        "r5_r6_10_supplemental_explicit_reference_and_exact_correction"
    ]
    assert sc10["delivery_view"]["historical_service"] == "success"
    assert sc10["delivery_view"]["current_goal_met"] is False
    assert sc10["delivery_view"]["reusable"] is False
    assert sc10["delivery_view"]["axes"]["reuse"] == "invalidated"
    retracted_comp = sc10["companions"]["retracted_exact_version_blocked"]
    assert retracted_comp["retracted"] is True
    assert retracted_comp["can_download"] is False
    assert retracted_comp["reusable"] is False


def test_r5_r6_dual_cutoff_invariance_and_sidecar_roundtrip(
    tmp_path: Path,
) -> None:
    lock, suite = gd.load_and_validate_r5_r6_cross_cases(PACK, LOCK_PATH)
    post_primaries = suite["primary_views"]

    # Construct pre-cutoff snapshot before post-cutoff late supplements link.
    pre_primaries = copy.deepcopy(post_primaries)
    for view in pre_primaries:
        if view["axes"]["delivery"] == "late_supplemented":
            supp_ids = {g["group_id"] for g in view["supplements"]}
            view["supplements"] = []
            view["late"] = False
            view["axes"]["delivery"] = "partial"
            view["actual_delivery_times"] = {
                gid: ts
                for gid, ts in view["actual_delivery_times"].items()
                if gid not in supp_ids
            }

    replay_metrics = gd.verify_dual_cutoff_replay(
        pre_primaries, post_primaries
    )
    assert replay_metrics == {
        "total_runs": 11,
        "complete_runs": 4,
        "service_success_runs": 4,
        "goal_met_runs": 3,
        "reusable_runs": 3,
        "late_supplemented_runs_pre_cutoff": 0,
        "late_supplemented_runs_post_cutoff": 4,
    }

    freeze = gd.build_candidate_freeze_digest(
        bot_commit_sha=lock["commit"],
        wheel_sha256="1" * 64,
        execution_runtime_archive_sha256="2" * 64,
        execution_runtime_manifest_sha256="3" * 64,
        delivery_pack_manifest_sha256=PACK / vc.MANIFEST_NAME,
    )
    out_hex = hashlib.sha256(b"r5-r6-summary").hexdigest()

    # Round-trip sidecar for the 11 primary R5 x R6 views.
    primary_sidecar_path = tmp_path / "r5-r6-primaries-provenance.json"
    gd.write_delivery_provenance_sidecar(
        primary_sidecar_path,
        post_primaries,
        source_sha256={
            "r5_r6_cross_cases": PACK / gd.R5_R6_FIXTURE_RELPATH,
            "delivery_pack_manifest": PACK / vc.MANIFEST_NAME,
        },
        outputs={"r5_r6_primaries.tsv": out_hex},
        candidate_freeze_digest=freeze,
        expected_lock=lock,
    )
    assert str(tmp_path) not in primary_sidecar_path.read_text(
        encoding="utf-8"
    )
    loaded_primaries = gd.load_and_validate_delivery_provenance_sidecar(
        primary_sidecar_path, expected_lock=lock
    )
    assert loaded_primaries["group_provenance"]["formal_group_count"] == 11
    assert (
        loaded_primaries["group_provenance"]["supplemental_group_count"] == 5
    )
    assert (
        loaded_primaries["group_provenance"]["late_supplemental_group_count"]
        == 5
    )
    assert loaded_primaries["verdict_axes_summary"]["total_runs"] == 11
    for counts in loaded_primaries["verdict_axes_summary"]["axes"].values():
        assert sum(counts.values()) == 11
    assert loaded_primaries["release_fence"]["release_allowed"] is False
    assert (
        loaded_primaries["candidate_freeze_digest"]["bot_commit_sha"]
        == EXPECTED_BOT_SHA
    )
    assert (
        loaded_primaries["candidate_freeze_digest"][
            "delivery_pack_manifest_sha256"
        ]
        == EXPECTED_MANIFEST_SHA256
    )

    # Round-trip sidecar for all 24 R5 x R6 views (11 primary + 13 companion).
    all_sidecar_path = tmp_path / "r5-r6-all24-provenance.json"
    gd.write_delivery_provenance_sidecar(
        all_sidecar_path,
        suite["all_views"],
        source_sha256={"r5_r6_cross_cases": PACK / gd.R5_R6_FIXTURE_RELPATH},
        outputs={"r5_r6_all24.tsv": out_hex},
        candidate_freeze_digest=freeze,
        expected_lock=lock,
    )
    loaded_all = gd.load_and_validate_delivery_provenance_sidecar(
        all_sidecar_path, expected_lock=lock
    )
    assert loaded_all["group_provenance"]["formal_group_count"] == 19
    assert loaded_all["group_provenance"]["supplemental_group_count"] == 5
    assert loaded_all["verdict_axes_summary"]["total_runs"] == 24
    retracted_run = loaded_all["verdict_axes_summary"]["by_run"][
        "run-r5r6-10-retracted"
    ]
    assert retracted_run["retracted"] is True
    assert retracted_run["reusable"] is False


def test_r5_r6_negative_tampering_conflation_and_forbidden_fields(
    tmp_path: Path,
) -> None:
    delivery = _read_json("delivery.json")
    forbidden = frozenset(delivery["forbidden_public_schema_fields"])
    raw_suite = _read_json(gd.R5_R6_FIXTURE_RELPATH)

    # 1. Tampering with r5_r6_cross_cases.json in a vendored copy fails lock.
    pack_copy = tmp_path / "v1"
    lock_copy = tmp_path / "v1.lock.json"
    shutil.copytree(PACK, pack_copy)
    shutil.copy2(LOCK_PATH, lock_copy)
    fixture_copy = pack_copy / gd.R5_R6_FIXTURE_RELPATH
    fixture_copy.write_bytes(fixture_copy.read_bytes() + b"\n")
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_tamper:
        gd.load_and_validate_r5_r6_cross_cases(pack_copy, lock_copy)
    assert exc_tamper.value.reason_code == gd.REASON_INVALID_FORMAT

    # 2. Missing scenario (10 instead of 11) fails closed.
    short_suite = copy.deepcopy(raw_suite)
    short_suite["scenarios"].pop()
    short_suite["scenario_count"] = 10
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_short:
        gd.validate_r5_r6_cross_cases(short_suite)
    assert exc_short.value.reason_code == gd.REASON_INVALID_FORMAT

    # 3. Unknown/unverified expectation key fails closed.
    bad_exp = copy.deepcopy(raw_suite)
    bad_exp["scenarios"][0]["expected"]["unmapped_assertion"] = True
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_exp:
        gd.replay_r5_r6_cross_cases(bad_exp)
    assert exc_exp.value.reason_code == gd.REASON_INVALID_FORMAT

    # 4. Late supplement flipping complete=True in r5_r6_04 fails closed.
    bad_s4 = copy.deepcopy(raw_suite)
    bad_s4["scenarios"][3]["delivery_view"]["complete"] = True
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_s4:
        gd.replay_r5_r6_cross_cases(bad_s4)
    assert exc_s4.value.reason_code == gd.REASON_CONFLATION

    # 5. Rewriting historical_service in r5_r6_10 fails replay check.
    bad_s10 = copy.deepcopy(raw_suite)
    bad_s10["scenarios"][9]["delivery_view"]["historical_service"] = "failed"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_s10:
        gd.replay_r5_r6_cross_cases(bad_s10)
    assert exc_s10.value.reason_code == gd.REASON_CONFLATION

    # 6. Isolation hold companion allowing download in r5_r6_02 fails replay.
    bad_s2 = copy.deepcopy(raw_suite)
    bad_s2["scenarios"][1]["companions"]["isolation_hold_wins"][
        "can_download"
    ] = True
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_s2:
        gd.replay_r5_r6_cross_cases(bad_s2)
    assert exc_s2.value.reason_code == gd.REASON_CONFLATION

    # 7. All 25 forbidden private fields fail closed recursively across suite.
    for idx, key in enumerate(sorted(forbidden)):
        leaked = copy.deepcopy(raw_suite)
        if idx % 2 == 0:
            leaked["scenarios"][idx % 11]["delivery_view"][key] = "redacted"
        else:
            leaked["scenarios"][0]["companions"]["on_time_late_receipt"][
                "formal_groups"
            ][0][key] = "redacted"
        with pytest.raises(gd.GenomeDeliveryContractError) as exc_priv:
            gd.validate_r5_r6_cross_cases(leaked, forbidden=forbidden)
        assert exc_priv.value.reason_code == gd.REASON_PRIVATE_FIELD


EMPIRICAL_PROBE_DIGEST = (
    "06930f267f56d5afd1717dae5a22ea0eae246f71ad56414cd00a9a60036c5c06"
)
LIVE_ACCEPTANCE_DIGEST = (
    "5bff8556640ce7a4ae9e134c7dd57114c1cb6fcd46e4c98da575c99152512cef"
)


def _signed_three_repo_fence() -> dict[str, Any]:
    return {
        "deployment_profile": gd.DEPLOYMENT_PROFILE_THREE_REPO_ENFORCED,
        "a20_hard_isolation_status": "unverified",
        "a20_three_repo_delivery_status": "verified",
        "platform_enforcement": gd.PLATFORM_ENFORCEMENT_EMPIRICAL_PARTIAL,
        "empirical_probe_digest": EMPIRICAL_PROBE_DIGEST,
        "residual_risks": list(gd.DEFAULT_THREE_REPO_RESIDUAL_RISKS),
        "residual_risks_acknowledged": True,
        "web_consumer_signoff": "signed",
        "manuscript_consumer_signoff": "signed",
        "release_owner_signoff": "signed",
        "full_hard_isolated_release_allowed": False,
        "three_repo_release_allowed": True,
    }


def test_release_fence_full_hard_isolated_explicit_and_cross_guards() -> None:
    explicit_default = gd.build_release_fence(
        deployment_profile=gd.DEPLOYMENT_PROFILE_FULL_HARD_ISOLATED
    )
    assert explicit_default == {
        "deployment_profile": gd.DEPLOYMENT_PROFILE_FULL_HARD_ISOLATED,
        "a20_status": "unverified",
        "platform_enforcement": "unverified",
        "release_owner_signoff": "pending_signoff",
        "release_allowed": False,
    }

    explicit_released = gd.build_release_fence(
        deployment_profile=gd.DEPLOYMENT_PROFILE_FULL_HARD_ISOLATED,
        a20_status="verified",
        platform_enforcement="verified",
        release_owner_signoff="signed",
        release_allowed=True,
    )
    assert explicit_released["release_allowed"] is True
    assert (
        explicit_released["deployment_profile"]
        == gd.DEPLOYMENT_PROFILE_FULL_HARD_ISOLATED
    )

    # Partial empirical probing can never satisfy full_hard_isolated.
    for partial_fence in (
        {
            "a20_status": "verified",
            "platform_enforcement": gd.PLATFORM_ENFORCEMENT_EMPIRICAL_PARTIAL,
            "release_owner_signoff": "signed",
            "release_allowed": True,
        },
        {
            "deployment_profile": gd.DEPLOYMENT_PROFILE_FULL_HARD_ISOLATED,
            "a20_status": "unverified",
            "platform_enforcement": gd.PLATFORM_ENFORCEMENT_EMPIRICAL_PARTIAL,
            "release_owner_signoff": "pending_signoff",
            "release_allowed": False,
        },
    ):
        with pytest.raises(gd.GenomeDeliveryContractError) as exc_partial:
            gd.validate_release_fence(partial_fence)
        assert exc_partial.value.reason_code == gd.REASON_RELEASE_FENCE
        assert (
            exc_partial.value.field_path
            == "release_fence.platform_enforcement"
        )

    # Pinning empirical probe digest against full_hard_isolated fails closed.
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_pin:
        gd.validate_release_fence(
            explicit_default,
            expected_empirical_probe_digest=EMPIRICAL_PROBE_DIGEST,
        )
    assert exc_pin.value.reason_code == gd.REASON_RELEASE_FENCE

    # Unsupported deployment_profile values fail closed.
    for bad_profile in ("legacy", "", "partial", None, 123, True):
        with pytest.raises(gd.GenomeDeliveryContractError) as exc_prof:
            gd.validate_release_fence(
                {**explicit_default, "deployment_profile": bad_profile}
            )
        assert exc_prof.value.reason_code == gd.REASON_INVALID_FORMAT
        assert (
            exc_prof.value.field_path == "release_fence.deployment_profile"
        )

    # Mixing three_repo_enforced keys into full_hard_isolated fails closed.
    mixed = {
        **explicit_default,
        "empirical_probe_digest": EMPIRICAL_PROBE_DIGEST,
    }
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_mixed:
        gd.validate_release_fence(mixed)
    assert exc_mixed.value.reason_code == gd.REASON_INVALID_FORMAT


def test_release_fence_three_repo_enforced_positive_and_sidecar_roundtrip(
    tmp_path: Path,
) -> None:
    lock = gd.verify_vendored_pack(PACK, LOCK_PATH)
    freeze = _sample_freeze_digest()
    out_hex = "b" * 64

    # Conservative default three_repo_enforced fence from file path input.
    probe_file = tmp_path / "private_probe" / "probe_report.json"
    probe_file.parent.mkdir(parents=True)
    probe_file.write_bytes(b'{"empirical": true}\n')
    probe_sha = hashlib.sha256(b'{"empirical": true}\n').hexdigest()

    default_three_repo = gd.build_three_repo_release_fence(
        empirical_probe_digest=probe_file
    )
    assert default_three_repo == {
        "deployment_profile": gd.DEPLOYMENT_PROFILE_THREE_REPO_ENFORCED,
        "a20_hard_isolation_status": "unverified",
        "a20_three_repo_delivery_status": "unverified",
        "platform_enforcement": gd.PLATFORM_ENFORCEMENT_EMPIRICAL_PARTIAL,
        "empirical_probe_digest": probe_sha,
        "residual_risks": list(gd.DEFAULT_THREE_REPO_RESIDUAL_RISKS),
        "residual_risks_acknowledged": False,
        "web_consumer_signoff": "pending_signoff",
        "manuscript_consumer_signoff": "pending_signoff",
        "release_owner_signoff": "pending_signoff",
        "full_hard_isolated_release_allowed": False,
        "three_repo_release_allowed": False,
    }

    # Symlink probe input fails closed.
    probe_link = tmp_path / "probe_link.json"
    probe_link.symlink_to(probe_file)
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_link:
        gd.build_three_repo_release_fence(empirical_probe_digest=probe_link)
    assert exc_link.value.reason_code == gd.REASON_INVALID_FORMAT

    # Fully signed three_repo_enforced fence permits three_repo_release_allowed
    # while preserving a20_hard_isolation_status='unverified' and
    # full_hard_isolated_release_allowed=False.
    released = gd.build_three_repo_release_fence(
        empirical_probe_digest=EMPIRICAL_PROBE_DIGEST,
        a20_three_repo_delivery_status="verified",
        residual_risks=list(gd.REQUIRED_THREE_REPO_RESIDUAL_RISKS),
        residual_risks_acknowledged=True,
        web_consumer_signoff="signed",
        manuscript_consumer_signoff="signed",
        release_owner_signoff="signed",
        three_repo_release_allowed=True,
        expected_empirical_probe_digest=EMPIRICAL_PROBE_DIGEST,
    )
    assert released["a20_hard_isolation_status"] == "unverified"
    assert released["full_hard_isolated_release_allowed"] is False
    assert released["three_repo_release_allowed"] is True

    # Conservative hold with all gates signed also validates cleanly.
    held = gd.build_three_repo_release_fence(
        empirical_probe_digest=EMPIRICAL_PROBE_DIGEST,
        a20_three_repo_delivery_status="verified",
        residual_risks_acknowledged=True,
        web_consumer_signoff="signed",
        manuscript_consumer_signoff="signed",
        release_owner_signoff="signed",
        three_repo_release_allowed=False,
    )
    assert held["three_repo_release_allowed"] is False

    # Write and read back provenance sidecar with three_repo_enforced fence.
    sidecar_path = tmp_path / "three-repo-provenance.json"
    gd.write_delivery_provenance_sidecar(
        sidecar_path,
        _sample_v2_views(),
        source_sha256={"src": out_hex},
        outputs={"summary.tsv": out_hex},
        candidate_freeze_digest=freeze,
        release_fence=released,
        expected_lock=lock,
        expected_empirical_probe_digest=EMPIRICAL_PROBE_DIGEST,
    )
    raw_text = sidecar_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in raw_text

    loaded = gd.load_and_validate_delivery_provenance_sidecar(
        sidecar_path,
        expected_lock=lock,
        expected_empirical_probe_digest=EMPIRICAL_PROBE_DIGEST,
    )
    assert loaded["release_fence"] == released

    # Mismatched expected_empirical_probe_digest fails closed on readback.
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_mismatch:
        gd.load_and_validate_delivery_provenance_sidecar(
            sidecar_path,
            expected_lock=lock,
            expected_empirical_probe_digest="0" * 64,
        )
    assert exc_mismatch.value.reason_code == gd.REASON_INVALID_DIGEST
    assert (
        exc_mismatch.value.field_path
        == "provenance_sidecar.release_fence.empirical_probe_digest"
    )

    # On-disk tampering to falsify hard isolation fails closed on readback.
    tampered = json.loads(raw_text)
    tampered["release_fence"]["a20_hard_isolation_status"] = "verified"
    tampered_path = tmp_path / "tampered-three-repo.json"
    tampered_path.write_text(
        json.dumps(tampered, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_tamper:
        gd.load_and_validate_delivery_provenance_sidecar(
            tampered_path, expected_lock=lock
        )
    assert exc_tamper.value.reason_code == gd.REASON_RELEASE_FENCE


@pytest.mark.parametrize(
    ("overrides", "expected_reason", "expected_field"),
    [
        # Anti-falsification: hard isolation cannot be verified or failed.
        (
            {
                "a20_hard_isolation_status": "verified",
                "three_repo_release_allowed": False,
            },
            gd.REASON_RELEASE_FENCE,
            "release_fence.a20_hard_isolation_status",
        ),
        (
            {
                "a20_hard_isolation_status": "failed",
                "three_repo_release_allowed": False,
            },
            gd.REASON_RELEASE_FENCE,
            "release_fence.a20_hard_isolation_status",
        ),
        (
            {"a20_hard_isolation_status": "verified"},
            gd.REASON_RELEASE_FENCE,
            "release_fence.a20_hard_isolation_status",
        ),
        # Anti-falsification: full_hard_isolated_release_allowed never True.
        (
            {
                "full_hard_isolated_release_allowed": True,
                "three_repo_release_allowed": False,
            },
            gd.REASON_RELEASE_FENCE,
            "release_fence.full_hard_isolated_release_allowed",
        ),
        (
            {"full_hard_isolated_release_allowed": True},
            gd.REASON_RELEASE_FENCE,
            "release_fence.full_hard_isolated_release_allowed",
        ),
        # Anti-falsification: platform_enforcement must be partial empirical.
        (
            {
                "platform_enforcement": "verified",
                "three_repo_release_allowed": False,
            },
            gd.REASON_RELEASE_FENCE,
            "release_fence.platform_enforcement",
        ),
        (
            {
                "platform_enforcement": "unverified",
                "three_repo_release_allowed": False,
            },
            gd.REASON_RELEASE_FENCE,
            "release_fence.platform_enforcement",
        ),
        (
            {
                "platform_enforcement": "failed",
                "three_repo_release_allowed": False,
            },
            gd.REASON_RELEASE_FENCE,
            "release_fence.platform_enforcement",
        ),
        # Mandatory residual_risks entries cannot be omitted.
        (
            {"residual_risks": [], "three_repo_release_allowed": False},
            gd.REASON_RELEASE_FENCE,
            "release_fence.residual_risks",
        ),
        (
            {
                "residual_risks": ["logical_subdir_shared_pvc"],
                "three_repo_release_allowed": False,
            },
            gd.REASON_RELEASE_FENCE,
            "release_fence.residual_risks",
        ),
        (
            {
                "residual_risks": ["unsupported_frozen_ga_load_round"],
                "three_repo_release_allowed": False,
            },
            gd.REASON_RELEASE_FENCE,
            "release_fence.residual_risks",
        ),
        (
            {
                "residual_risks": [
                    "platform_backfill_10s_window",
                    "pfs_no_worm",
                ],
                "three_repo_release_allowed": False,
            },
            gd.REASON_RELEASE_FENCE,
            "release_fence.residual_risks",
        ),
        # Every single release gate blocks three_repo_release_allowed=True.
        (
            {"a20_three_repo_delivery_status": "unverified"},
            gd.REASON_RELEASE_FENCE,
            "release_fence.three_repo_release_allowed",
        ),
        (
            {"residual_risks_acknowledged": False},
            gd.REASON_RELEASE_FENCE,
            "release_fence.three_repo_release_allowed",
        ),
        (
            {"web_consumer_signoff": "pending_signoff"},
            gd.REASON_RELEASE_FENCE,
            "release_fence.three_repo_release_allowed",
        ),
        (
            {"web_consumer_signoff": "rejected"},
            gd.REASON_RELEASE_FENCE,
            "release_fence.three_repo_release_allowed",
        ),
        (
            {"manuscript_consumer_signoff": "pending_signoff"},
            gd.REASON_RELEASE_FENCE,
            "release_fence.three_repo_release_allowed",
        ),
        (
            {"manuscript_consumer_signoff": "rejected"},
            gd.REASON_RELEASE_FENCE,
            "release_fence.three_repo_release_allowed",
        ),
        (
            {"release_owner_signoff": "pending_signoff"},
            gd.REASON_RELEASE_FENCE,
            "release_fence.three_repo_release_allowed",
        ),
        (
            {"release_owner_signoff": "rejected"},
            gd.REASON_RELEASE_FENCE,
            "release_fence.three_repo_release_allowed",
        ),
    ],
)
def test_release_fence_three_repo_anti_falsification_and_gate_matrix(
    tmp_path: Path,
    overrides: dict[str, Any],
    expected_reason: str,
    expected_field: str,
) -> None:
    fence = {**_signed_three_repo_fence(), **overrides}
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_release_fence(fence)
    assert exc.value.reason_code == expected_reason
    assert exc.value.field_path == expected_field

    # Sidecar write fails closed before creating any file on disk.
    out_path = tmp_path / "blocked-three-repo-sidecar.json"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_write:
        gd.write_delivery_provenance_sidecar(
            out_path,
            _sample_v2_views(),
            source_sha256={"src": "a" * 64},
            outputs={"out": "b" * 64},
            candidate_freeze_digest=_sample_freeze_digest(),
            release_fence=fence,
        )
    assert exc_write.value.reason_code == expected_reason
    assert not out_path.exists()


@pytest.mark.parametrize(
    "bad_digest",
    [
        "A" * 64,
        "a" * 40,
        "a" * 63,
        "a" * 65,
        "g" * 64,
        ("a" * 64) + "\n",
        "",
        None,
        True,
        123,
    ],
)
def test_release_fence_three_repo_rejects_malformed_probe_digest(
    bad_digest: Any,
) -> None:
    fence = {
        **_signed_three_repo_fence(),
        "empirical_probe_digest": bad_digest,
        "three_repo_release_allowed": False,
    }
    with pytest.raises(gd.GenomeDeliveryContractError) as exc:
        gd.validate_release_fence(fence)
    assert exc.value.reason_code == gd.REASON_INVALID_DIGEST
    assert exc.value.field_path == "release_fence.empirical_probe_digest"


def test_release_fence_three_repo_malformed_and_25_private_keys() -> None:
    delivery = _read_json("delivery.json")
    forbidden_keys = delivery["forbidden_public_schema_fields"]
    assert len(forbidden_keys) == 25

    base = _signed_three_repo_fence()
    base["three_repo_release_allowed"] = False

    for bad_fence in (
        {**base, "a20_hard_isolation_status": "unknown"},
        {**base, "a20_three_repo_delivery_status": "failed"},
        {**base, "a20_three_repo_delivery_status": "approved"},
        {**base, "platform_enforcement": "partial"},
        {**base, "residual_risks": "logical_subdir_shared_pvc"},
        {
            **base,
            "residual_risks": [
                "logical_subdir_shared_pvc",
                "logical_subdir_shared_pvc",
                "unsupported_frozen_ga_load_round",
            ],
        },
        {
            **base,
            "residual_risks": [
                " logical_subdir_shared_pvc ",
                "unsupported_frozen_ga_load_round",
            ],
        },
        {**base, "residual_risks": ["logical_subdir_shared_pvc", 123]},
        {**base, "residual_risks_acknowledged": 1},
        {**base, "web_consumer_signoff": "approved"},
        {**base, "manuscript_consumer_signoff": ""},
        {**base, "release_owner_signoff": "verified"},
        {**base, "full_hard_isolated_release_allowed": 0},
        {**base, "three_repo_release_allowed": 0},
        {**base, "release_allowed": False},
        {**base, "a20_status": "unverified"},
        {k: v for k, v in base.items() if k != "empirical_probe_digest"},
    ):
        with pytest.raises(gd.GenomeDeliveryContractError) as exc:
            gd.validate_release_fence(bad_fence)
        assert exc.value.reason_code == gd.REASON_INVALID_FORMAT

    # All 25 forbidden private keys fail closed recursively in release_fence
    # and in a full provenance sidecar using three_repo_enforced.
    sidecar_base = gd.build_delivery_provenance_sidecar(
        _sample_v2_views(),
        source_sha256={"src": "a" * 64},
        outputs={"out": "b" * 64},
        candidate_freeze_digest=_sample_freeze_digest(),
        release_fence=_signed_three_repo_fence(),
    )
    for idx, key in enumerate(forbidden_keys):
        leaked_fence = copy.deepcopy(base)
        if idx % 2 == 0:
            leaked_fence[key] = "redacted"
        else:
            leaked_fence["residual_risks"].append({key: "redacted"})
        with pytest.raises(gd.GenomeDeliveryContractError) as exc_fence:
            gd.validate_release_fence(leaked_fence)
        assert exc_fence.value.reason_code == gd.REASON_PRIVATE_FIELD

        leaked_sidecar = copy.deepcopy(sidecar_base)
        leaked_sidecar["release_fence"][key] = "redacted"
        with pytest.raises(gd.GenomeDeliveryContractError) as exc_sidecar:
            gd.validate_delivery_provenance_sidecar(leaked_sidecar)
        assert exc_sidecar.value.reason_code == gd.REASON_PRIVATE_FIELD


def test_v2_delivery_view_optional_deployment_profile_and_residual_risks() -> (
    None
):
    partial = _read_json("fixtures/partial_formal_with_late_supplement.json")
    annotated = copy.deepcopy(partial)
    annotated["deployment_profile"] = gd.DEPLOYMENT_PROFILE_THREE_REPO_ENFORCED
    annotated["residual_risks"] = list(gd.DEFAULT_THREE_REPO_RESIDUAL_RISKS)
    validated = gd.validate_delivery_view(annotated)
    assert (
        validated["deployment_profile"]
        == gd.DEPLOYMENT_PROFILE_THREE_REPO_ENFORCED
    )
    assert validated["residual_risks"] == list(
        gd.DEFAULT_THREE_REPO_RESIDUAL_RISKS
    )

    bad_profile = copy.deepcopy(partial)
    bad_profile["deployment_profile"] = "legacy"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_prof:
        gd.validate_delivery_view(bad_profile)
    assert exc_prof.value.reason_code == gd.REASON_INVALID_FORMAT

    bad_risks = copy.deepcopy(partial)
    bad_risks["residual_risks"] = ["dup", "dup"]
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_dup:
        gd.validate_delivery_view(bad_risks)
    assert exc_dup.value.reason_code == gd.REASON_INVALID_FORMAT

    bad_extra = copy.deepcopy(partial)
    bad_extra["unexpected_key"] = True
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_extra:
        gd.validate_delivery_view(bad_extra)
    assert exc_extra.value.reason_code == gd.REASON_INVALID_FORMAT

    outsider = _read_json("fixtures/outsider_denied.json")
    outsider_leaked = copy.deepcopy(outsider)
    outsider_leaked["deployment_profile"] = (
        gd.DEPLOYMENT_PROFILE_THREE_REPO_ENFORCED
    )
    outsider_leaked["residual_risks"] = ["logical_subdir_shared_pvc"]
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_out:
        gd.validate_delivery_view(outsider_leaked)
    assert exc_out.value.reason_code == gd.REASON_CONFLATION


def test_vendored_delivery_json_deployment_profiles_contract() -> None:
    delivery = _read_json("delivery.json")
    assert delivery["sign_off_status"] == {
        "web_consumer": "signed",
        "manuscript_consumer": "signed",
        "platform_enforcement": "unverified",
        "release_owner": "pending_signoff",
    }
    profiles = gd.validate_delivery_pack_deployment_profiles(
        delivery,
        expected_empirical_probe_digest=EMPIRICAL_PROBE_DIGEST,
        expected_live_acceptance_digest=LIVE_ACCEPTANCE_DIGEST,
    )
    assert profiles["default_profile"] == "legacy"
    assert profiles["supported_profiles"] == [
        "legacy",
        "three_repo_enforced",
        "full_hard_isolated",
    ]
    full_cfg = profiles["full_hard_isolated"]
    assert full_cfg["a20_hard_isolation_status"] == "unverified"
    assert full_cfg["platform_enforcement"] == "unverified"
    assert full_cfg["full_hard_isolated_release_allowed"] is False

    tr_cfg = profiles["three_repo_enforced"]
    assert tr_cfg["a20_hard_isolation_status"] == "unverified"
    assert tr_cfg["a20_three_repo_delivery_status"] == "verified"
    assert tr_cfg["full_hard_isolated_release_allowed"] is False
    assert tr_cfg["three_repo_release_allowed"] is True
    assert (
        tr_cfg["platform_enforcement"]
        == gd.PLATFORM_ENFORCEMENT_EMPIRICAL_PARTIAL
    )
    assert tr_cfg["empirical_probe_digest"] == EMPIRICAL_PROBE_DIGEST
    assert tr_cfg["live_acceptance_digest"] == LIVE_ACCEPTANCE_DIGEST
    assert tr_cfg["continuation_strategy"] == "fresh_start_artifact_seeded"
    assert tr_cfg["analysis_time_unit"] == "minutes"
    assert tr_cfg["stop_reserve_seconds_min"] == 60
    assert tr_cfg["residual_risks_acknowledged"] is True
    assert tr_cfg["residual_risks"] == list(
        gd.DEFAULT_THREE_REPO_RESIDUAL_RISKS
    )
    assert tr_cfg["sign_off_status"] == {
        "web_consumer": "signed",
        "manuscript_consumer": "signed",
        "release_owner": "signed",
    }

    # Anti-falsification tampering checks on vendored deployment_profiles.
    tampered_hard = copy.deepcopy(delivery)
    tampered_hard["deployment_profiles"]["three_repo_enforced"][
        "a20_hard_isolation_status"
    ] = "verified"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_hard:
        gd.validate_delivery_pack_deployment_profiles(tampered_hard)
    assert exc_hard.value.reason_code == gd.REASON_RELEASE_FENCE

    tampered_full_rel = copy.deepcopy(delivery)
    tampered_full_rel["deployment_profiles"]["three_repo_enforced"][
        "full_hard_isolated_release_allowed"
    ] = True
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_full:
        gd.validate_delivery_pack_deployment_profiles(tampered_full_rel)
    assert exc_full.value.reason_code == gd.REASON_RELEASE_FENCE

    tampered_hard_top = copy.deepcopy(delivery)
    tampered_hard_top["deployment_profiles"]["full_hard_isolated"][
        "full_hard_isolated_release_allowed"
    ] = True
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_hard_top:
        gd.validate_delivery_pack_deployment_profiles(tampered_hard_top)
    assert exc_hard_top.value.reason_code == gd.REASON_RELEASE_FENCE

    tampered_tr_unack = copy.deepcopy(delivery)
    tampered_tr_unack["deployment_profiles"]["three_repo_enforced"][
        "residual_risks_acknowledged"
    ] = False
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_unack:
        gd.validate_delivery_pack_deployment_profiles(tampered_tr_unack)
    assert exc_unack.value.reason_code == gd.REASON_RELEASE_FENCE

    tampered_tr_unsign = copy.deepcopy(delivery)
    tampered_tr_unsign["deployment_profiles"]["three_repo_enforced"][
        "sign_off_status"
    ]["release_owner"] = "pending_signoff"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_unsign:
        gd.validate_delivery_pack_deployment_profiles(tampered_tr_unsign)
    assert exc_unsign.value.reason_code == gd.REASON_RELEASE_FENCE

    tampered_missing_live = copy.deepcopy(delivery)
    del tampered_missing_live["deployment_profiles"]["three_repo_enforced"][
        "live_acceptance_digest"
    ]
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_missing_live:
        gd.validate_delivery_pack_deployment_profiles(tampered_missing_live)
    assert exc_missing_live.value.reason_code == gd.REASON_RELEASE_FENCE

    tampered_digest = copy.deepcopy(delivery)
    tampered_digest["deployment_profiles"]["three_repo_enforced"][
        "empirical_probe_digest"
    ] = "0" * 64
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_dig:
        gd.validate_delivery_pack_deployment_profiles(
            tampered_digest,
            expected_empirical_probe_digest=EMPIRICAL_PROBE_DIGEST,
        )
    assert exc_dig.value.reason_code == gd.REASON_INVALID_DIGEST

    tampered_live_digest = copy.deepcopy(delivery)
    tampered_live_digest["deployment_profiles"]["three_repo_enforced"][
        "live_acceptance_digest"
    ] = "0" * 64
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_live_dig:
        gd.validate_delivery_pack_deployment_profiles(
            tampered_live_digest,
            expected_live_acceptance_digest=LIVE_ACCEPTANCE_DIGEST,
        )
    assert exc_live_dig.value.reason_code == gd.REASON_INVALID_DIGEST

    tampered_stop = copy.deepcopy(delivery)
    tampered_stop["deployment_profiles"]["three_repo_enforced"][
        "stop_reserve_seconds_min"
    ] = 30
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_stop:
        gd.validate_delivery_pack_deployment_profiles(tampered_stop)
    assert exc_stop.value.reason_code == gd.REASON_RELEASE_FENCE

    tampered_priv = copy.deepcopy(delivery)
    tampered_priv["deployment_profiles"]["three_repo_enforced"][
        "owner_secret"
    ] = "redacted"
    with pytest.raises(gd.GenomeDeliveryContractError) as exc_priv:
        gd.validate_delivery_pack_deployment_profiles(tampered_priv)
    assert exc_priv.value.reason_code == gd.REASON_PRIVATE_FIELD
