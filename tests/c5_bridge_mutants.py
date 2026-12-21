"""Manuscript Task 28 semantic mutant verifier across all 10 categories.

Strictly stdlib + local ``scripts.*`` modules only (safe under ``python3 -S``,
zero third-party or Bot imports). Always operates on fresh isolated copies
and NEVER modifies positive ``RUN_DIR``, ``MAN_CASE``, or ``B_WITNESS``.
"""

from __future__ import annotations

from collections.abc import Callable
import importlib
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT_STR = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT_STR not in sys.path:
        sys.path.insert(0, _REPO_ROOT_STR)

from scripts import audit_common
from scripts import c5_audit
from scripts import c5_digests
from scripts import c5_plan
from scripts import c5_reader
from scripts import c5_report


def _full_mod() -> Any:
    return importlib.import_module("tests.c5_bridge_full")


def _parse_jsonl(path: Path) -> list[dict[str, Any]]:
    raw = path.read_bytes()
    if not raw:
        return []
    return [
        audit_common.load_strict_json_bytes(line)
        for line in raw[:-1].split(b"\n")
    ]


def _resign_outer_delivery(
    job_dir: Path,
    *,
    delivery_name: str = "delivery",
    reg_name: str = "registration.json",
    recompute_run_digests: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recompute ONLY non-target outer digests; never alters witness."""
    deliv = job_dir / delivery_name
    tables: dict[str, list[dict[str, Any]]] = {}
    for fname in c5_reader.PACK_JSONL_FILES:
        kind = fname[: -len(".jsonl")]
        tables[kind] = _parse_jsonl(deliv / fname)

    if recompute_run_digests:
        children_by_run: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for kind in ("stages", "work_units", "attempts"):
            for row in tables[kind]:
                children_by_run.setdefault(
                    (row["cell_id"], row["run_id"]), []
                ).append(row)
        for ev in tables["events"]:
            if ev["run_id"] is not None:
                children_by_run.setdefault(
                    (ev["cell_id"], ev["run_id"]), []
                ).append(ev)
        for run in tables["runs"]:
            kids = children_by_run.get((run["cell_id"], run["run_id"]), [])
            run["effective_config_digest"] = (
                c5_digests.effective_config_digest(run, kids)
            )
            run["run_receipt_digest"] = c5_digests.run_receipt_digest(
                run, kids
            )
        (deliv / "runs.jsonl").write_bytes(
            c5_digests.canonical_jsonl_bytes(tables["runs"])
        )

    file_entries: list[dict[str, Any]] = []
    for fname in c5_reader.PACK_JSONL_FILES:
        kind = fname[: -len(".jsonl")]
        raw = (deliv / fname).read_bytes()
        file_entries.append(
            {
                "path": fname,
                "row_count": len(tables[kind]),
                "byte_length": len(raw),
                "sha256": audit_common.sha256_bytes(raw),
            }
        )
    man = audit_common.load_strict_json_bytes(
        (deliv / "manifest.json").read_bytes()
    )
    assert isinstance(man, dict)
    man["files"] = file_entries
    mbytes = audit_common.canonical_json_bytes(man) + b"\n"
    (deliv / "manifest.json").write_bytes(mbytes)

    reg = audit_common.load_strict_json_bytes(
        (job_dir / reg_name).read_bytes()
    )
    assert isinstance(reg, dict)
    reg["batch_revision"] = man["batch_revision"]
    reg["manifest_sha256"] = audit_common.sha256_bytes(mbytes)
    (job_dir / reg_name).write_bytes(
        audit_common.canonical_json_bytes(reg) + b"\n"
    )
    return man, reg


def _strip_rev2(r_copy: Path, m_copy: Path) -> None:
    jobs_dir = r_copy / "jobs"
    if jobs_dir.is_dir():
        for jdir in jobs_dir.iterdir():
            if not jdir.is_dir():
                continue
            rev_dir = jdir / "delivery_rev2"
            if rev_dir.is_dir():
                shutil.rmtree(rev_dir)
            rev_reg = jdir / "registration_rev2.json"
            if rev_reg.exists():
                rev_reg.unlink()
    ev_dir = m_copy / "revision_evidence"
    if ev_dir.is_dir():
        shutil.rmtree(ev_dir)


def _clone_fresh_case(
    src_run: Path,
    src_man: Path,
    src_wit: Path,
    dst_root: Path,
    *,
    keep_rev2: bool = False,
) -> tuple[Path, Path, Path]:
    r_copy = dst_root / "run_dir"
    m_copy = dst_root / "man_case"
    w_copy = dst_root / "b_witness"
    shutil.copytree(src_run, r_copy)
    shutil.copytree(src_man, m_copy)
    shutil.copytree(src_wit, w_copy)
    # Remove prior outputs so isolated mutant re-runs register / pipeline
    for stale in (
        "intake",
        "out",
        "register.json",
        "proof.json",
        "intake_receipts.json",
    ):
        target = m_copy / stale
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    if not keep_rev2:
        _strip_rev2(r_copy, m_copy)
    return r_copy, m_copy, w_copy


def _run_expect_exc(
    category: str,
    expected_code: str,
    expected_path: str,
    fn: Callable[[], Any],
    exc_types: tuple[type[BaseException], ...],
) -> dict[str, Any]:
    full = _full_mod()
    try:
        fn()
    except exc_types as exc:
        actual_code = str(getattr(exc, "code", ""))
        actual_path = str(getattr(exc, "path", ""))
        if (actual_code, actual_path) != (expected_code, expected_path):
            raise full.FullBridgeError(
                "mutant_mismatch", f"mutate.{category}"
            ) from None
        return {
            "category": category,
            "expected_code": expected_code,
            "expected_path": expected_path,
            "actual_code": actual_code,
            "actual_path": actual_path,
            "matched": True,
        }
    raise full.FullBridgeError(
        "mutant_escaped", f"mutate.{category}"
    ) from None


def _run_audit_reason_mutant(
    category: str,
    expected_code: str,
    expected_path: str,
    *,
    job_dir: Path,
    wit_dir: Path,
    private_tokens: tuple[bytes, ...],
    require_unverified_budget: bool = True,
    expected_rerank_level: tuple[str, str] | None = None,
) -> dict[str, Any]:
    full = _full_mod()
    proj = audit_common.load_strict_json_bytes(
        (job_dir / "projection.json").read_bytes()
    )
    reg = audit_common.load_strict_json_bytes(
        (job_dir / "registration.json").read_bytes()
    )
    pack = c5_reader.read_batch(
        job_dir / "delivery", reg, proj["assigned_cells"]
    )
    audit_wit, _ = full._load_bot_witness_for_audit(
        wit_dir, pack, private_tokens
    )
    aud = c5_audit.audit_batch(pack, audit_wit, ())
    if require_unverified_budget and aud.budget != "unverified":
        raise full.FullBridgeError(
            "mutant_escaped", f"mutate.{category}"
        ) from None
    if expected_rerank_level is not None:
        cid, want_lvl = expected_rerank_level
        actual_lvl = aud.dispositions[cid]["evidence_levels"]["rerank"]
        if actual_lvl != want_lvl:
            raise full.FullBridgeError(
                "mutant_escaped", f"mutate.{category}"
            ) from None
    hit = next(
        (
            r
            for r in aud.reasons
            if r["code"] == expected_code and r["path"] == expected_path
        ),
        None,
    )
    if hit is None:
        raise full.FullBridgeError(
            "mutant_mismatch", f"mutate.{category}"
        ) from None
    return {
        "category": category,
        "expected_code": expected_code,
        "expected_path": expected_path,
        "actual_code": str(hit["code"]),
        "actual_path": str(hit["path"]),
        "matched": True,
    }


def mutate_full(
    run_dir: Path,
    man_case: Path,
    *,
    trust_path: Path | None = None,
    witness_root: Path | None = None,
    vendored_pack_dir: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run all 10 semantic mutation categories on fresh isolated copies."""
    full = _full_mod()
    rdir = full._validate_dir_input(run_dir, "run_dir")
    mdir = full._validate_dir_input(man_case, "man_case")
    full._assert_disjoint(rdir, mdir, "man_case")
    wroot = full._resolve_witness_root(witness_root, required=True)
    assert wroot is not None
    full._assert_disjoint(wroot, rdir, "B_WITNESS")
    full._assert_disjoint(wroot, mdir, "B_WITNESS")

    vpack = vendored_pack_dir or full.VENDORED_CONTRACT_DIR
    rroot = repo_root or full.REPO_ROOT
    plan = c5_plan.freeze_plan(
        full._parse_json_obj(
            full._read_regular_bytes(mdir / "plan.json", "plan.json"),
            "plan.json",
        )
    )
    priv_tokens = full._collect_private_tokens(plan)
    err_types: tuple[type[BaseException], ...] = (
        full.FullBridgeError,
        c5_plan.PlanContractError,
        c5_reader.ReaderError,
        c5_audit.AuditError,
        c5_report.ReportError,
    )

    eff_trust = full._resolve_trust_path(trust_path)
    full._assert_disjoint(eff_trust, rdir, "C5_TEST_TRUST")
    full._assert_disjoint(eff_trust, mdir, "C5_TEST_TRUST")
    full._assert_disjoint(eff_trust, wroot, "C5_TEST_TRUST")

    def _reg_kwargs(wc: Path) -> dict[str, Any]:
        return {
            "trust_path": eff_trust,
            "witness_root": wc,
            "vendored_pack_dir": vpack,
            "repo_root": rroot,
        }

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="c5-mutants-") as raw_tmp:
        tmp = Path(raw_tmp)

        # 1. Structure: missing pack JSONL file
        r1, m1, w1 = _clone_fresh_case(rdir, mdir, wroot, tmp / "m01")
        (r1 / "jobs" / "job-b01" / "delivery" / "events.jsonl").unlink()
        results.append(
            _run_expect_exc(
                "structure",
                "file_integrity_mismatch",
                "raw_files",
                lambda: full.register_full(r1, m1, **_reg_kwargs(w1)),
                err_types,
            )
        )

        # 2. Identity: tampered producer_commit after outer reg resign
        r2, m2, w2 = _clone_fresh_case(rdir, mdir, wroot, tmp / "m02")
        j2 = r2 / "jobs" / "job-b01"
        man2 = audit_common.load_strict_json_bytes(
            (j2 / "delivery" / "manifest.json").read_bytes()
        )
        assert isinstance(man2, dict)
        man2["producer_commit"] = "0" * 40
        (j2 / "delivery" / "manifest.json").write_bytes(
            audit_common.canonical_json_bytes(man2) + b"\n"
        )
        _resign_outer_delivery(j2)
        results.append(
            _run_expect_exc(
                "identity",
                "producer_commit_mismatch",
                "manifest.producer_commit",
                lambda: full.register_full(r2, m2, **_reg_kwargs(w2)),
                err_types,
            )
        )

        # 3. Ownership: Bot job binding claims manuscript executor_repo
        r3, m3, w3 = _clone_fresh_case(rdir, mdir, wroot, tmp / "m03")
        b3_path = r3 / "jobs" / "job-b01" / "binding.json"
        b3 = audit_common.load_strict_json_bytes(b3_path.read_bytes())
        assert isinstance(b3, dict)
        b3["executor_repo"] = "manuscript"
        b3_path.write_bytes(audit_common.canonical_json_bytes(b3) + b"\n")
        results.append(
            _run_expect_exc(
                "ownership",
                "trust_binding_mismatch",
                "executor_repo",
                lambda: full.register_full(r3, m3, **_reg_kwargs(w3)),
                err_types,
            )
        )

        # 4. Timing: post-cutoff finished_ts (outer digests recomputed only)
        r4, _, w4 = _clone_fresh_case(rdir, mdir, wroot, tmp / "m04")
        j4 = r4 / "jobs" / "job-b01"
        atts4 = _parse_jsonl(j4 / "delivery" / "attempts.jsonl")
        atts4[0]["finished_ts"] = "2026-12-19T10:15:00.000Z"
        (j4 / "delivery" / "attempts.jsonl").write_bytes(
            c5_digests.canonical_jsonl_bytes(atts4)
        )
        _resign_outer_delivery(j4, recompute_run_digests=True)
        results.append(
            _run_audit_reason_mutant(
                "timing",
                "post_cutoff_activity",
                "attempts[0].finished_ts",
                job_dir=j4,
                wit_dir=w4 / "job-b01",
                private_tokens=priv_tokens,
            )
        )

        # 5. Input order: reversed scenarios.jsonl after outer manifest resign
        r5, m5, w5 = _clone_fresh_case(rdir, mdir, wroot, tmp / "m05")
        j5 = r5 / "jobs" / "job-b01"
        scs5 = list(
            reversed(_parse_jsonl(j5 / "delivery" / "scenarios.jsonl"))
        )
        (j5 / "delivery" / "scenarios.jsonl").write_bytes(
            c5_digests.canonical_jsonl_bytes(scs5)
        )
        _resign_outer_delivery(j5)
        results.append(
            _run_expect_exc(
                "input_order",
                "unsorted_records",
                "scenarios[1]",
                lambda: full.register_full(r5, m5, **_reg_kwargs(w5)),
                err_types,
            )
        )

        # 6. Evidence conditions: degraded external rerank (outer resign only)
        r6, _, w6 = _clone_fresh_case(rdir, mdir, wroot, tmp / "m06")
        j6 = r6 / "jobs" / "job-b01"
        atts6 = _parse_jsonl(j6 / "delivery" / "attempts.jsonl")
        ret_idx = next(
            idx
            for idx, att in enumerate(atts6)
            if att["external_rerank"]["applicable"] is True
        )
        ret_cid = str(atts6[ret_idx]["cell_id"])
        atts6[ret_idx]["external_rerank"] = {
            "applicable": True,
            "policy": atts6[ret_idx]["external_rerank"]["policy"],
            "raw_status": "degraded_off",
            "effective": "disabled",
            "degraded_reason": "timeout",
        }
        (j6 / "delivery" / "attempts.jsonl").write_bytes(
            c5_digests.canonical_jsonl_bytes(atts6)
        )
        _resign_outer_delivery(j6, recompute_run_digests=True)
        results.append(
            _run_audit_reason_mutant(
                "evidence_conditions",
                "rerank_degraded",
                f"attempts[{ret_idx}].external_rerank.raw_status",
                job_dir=j6,
                wit_dir=w6 / "job-b01",
                private_tokens=priv_tokens,
                require_unverified_budget=False,
                expected_rerank_level=(ret_cid, "missing_material"),
            )
        )

        # 7. Roles: attempt role_key diverged from event role_key (outer only)
        r7, m7, w7 = _clone_fresh_case(rdir, mdir, wroot, tmp / "m07")
        j7 = r7 / "jobs" / "job-b01"
        atts7 = _parse_jsonl(j7 / "delivery" / "attempts.jsonl")
        evs7 = _parse_jsonl(j7 / "delivery" / "events.jsonl")
        target_disp = str(atts7[0]["dispatch_id"])
        ev_idx7 = next(
            idx
            for idx, ev in enumerate(evs7)
            if ev["subject_kind"] == "attempt"
            and ev["subject_id"] == target_disp
            and ev["role_key"] is not None
        )
        atts7[0]["role_key"] = "unauthorized_planner"
        (j7 / "delivery" / "attempts.jsonl").write_bytes(
            c5_digests.canonical_jsonl_bytes(atts7)
        )
        _resign_outer_delivery(j7, recompute_run_digests=True)
        results.append(
            _run_expect_exc(
                "roles",
                "parent_mismatch",
                f"events[{ev_idx7}].role_key",
                lambda: full.register_full(r7, m7, **_reg_kwargs(w7)),
                err_types,
            )
        )

        # 8. Budgets: tampered attempt call_category/budget vs intact witness
        r8, _, w8 = _clone_fresh_case(rdir, mdir, wroot, tmp / "m08")
        j8 = r8 / "jobs" / "job-b01"
        atts8 = _parse_jsonl(j8 / "delivery" / "attempts.jsonl")
        atts8[0]["call_category"] = "tool"
        atts8[0]["counts_against_tool_budget"] = True
        atts8[0]["usage"]["tool_attempts_charged"] = 1
        atts8[0]["usage"]["model_calls"] = 0
        (j8 / "delivery" / "attempts.jsonl").write_bytes(
            c5_digests.canonical_jsonl_bytes(atts8)
        )
        _resign_outer_delivery(j8, recompute_run_digests=True)
        results.append(
            _run_audit_reason_mutant(
                "budgets",
                "settlement_conflict",
                "attempts[0].call_category",
                job_dir=j8,
                wit_dir=w8 / "job-b01",
                private_tokens=priv_tokens,
            )
        )

        # 9. Revisions: forked batch_revision=2 prior_manifest_sha256
        r9, m9, w9 = _clone_fresh_case(rdir, mdir, wroot, tmp / "m09")
        j9 = r9 / "jobs" / "job-b01"
        shutil.copytree(j9 / "delivery", j9 / "delivery_rev2")
        shutil.copy2(j9 / "registration.json", j9 / "registration_rev2.json")
        m9_doc = audit_common.load_strict_json_bytes(
            (j9 / "delivery_rev2" / "manifest.json").read_bytes()
        )
        assert isinstance(m9_doc, dict)
        m9_doc["batch_revision"] = 2
        m9_doc["prior_manifest_sha256"] = "9" * 64
        m9_doc["revision_reason"] = "pre_cutoff_export_omission"
        m9_doc["revision_evidence_refs"] = ["ev-fork-01"]
        m9_doc["changed_cell_ids"] = ["cell-m0-w0-r1"]
        (j9 / "delivery_rev2" / "manifest.json").write_bytes(
            audit_common.canonical_json_bytes(m9_doc) + b"\n"
        )
        _resign_outer_delivery(
            j9,
            delivery_name="delivery_rev2",
            reg_name="registration_rev2.json",
        )
        results.append(
            _run_expect_exc(
                "revisions",
                "revision_fork_detected",
                "manifest.prior_manifest_sha256",
                lambda: full.register_full(r9, m9, **_reg_kwargs(w9)),
                err_types,
            )
        )

        # 10. Scoring: inject observed override for synthetic cell in scores
        r10, m10, w10 = _clone_fresh_case(
            rdir, mdir, wroot, tmp / "m10", keep_rev2=True
        )
        full.register_full(r10, m10, **_reg_kwargs(w10))
        scores10 = {
            "schema_version": 1,
            "experiment_id": str(plan["experiment_id"]),
            "goal_cells": {
                "cell-m0-w0-r1": {"observation_mode": "observed"}
            },
            "single_answer": [],
            "goal_records": [],
        }
        (m10 / "scores.json").write_bytes(
            audit_common.canonical_json_bytes(scores10) + b"\n"
        )
        results.append(
            _run_expect_exc(
                "scoring",
                "immutable_plan_field_override",
                "judgments.goal_cells.<key>.observation_mode",
                lambda: c5_report.run_pipeline(
                    manifest_path=m10 / "plan.json",
                    deliveries_path=m10 / "register.json",
                    evidence_path=m10 / "proof.json",
                    judgments_path=m10 / "scores.json",
                    output_dir=m10 / "out",
                ),
                err_types,
            )
        )

    return {
        "schema_version": 1,
        "action": "mutate",
        "categories_verified": [item["category"] for item in results],
        "mutants_passed": len(results),
        "results": results,
    }
