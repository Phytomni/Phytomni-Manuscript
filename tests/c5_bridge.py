"""Manuscript offline cross-repo bridge for C5 Task 07 (prepare & verify).

Strictly stdlib + ``scripts.audit_common``, ``scripts.c5_plan``,
``scripts.c5_reader``, and ``scripts.c5_digests`` only (safe under
``python -S``; zero third-party or Bot imports).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import errno
import importlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT_STR = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT_STR not in sys.path:
        sys.path.insert(0, _REPO_ROOT_STR)

from scripts import audit_common
from scripts import c5_digests
from scripts import c5_plan
from scripts import c5_reader

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
VENDORED_CONTRACT_DIR: Path = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "contracts"
    / "bot"
    / "bot-run-config"
    / "v1"
)

PILOT_EXPERIMENT_ID = "exp-c5-pilot-01"
PILOT_PLAN_VERSION = "plan-pilot-v1"
PILOT_BATCH_ID = "batch-pilot-1"
PILOT_OBSERVATION_ID = "obs-pilot-1"
PILOT_EXECUTOR_REPO = "bot"
ALLOWED_OFFLINE_SCOPE = "offline_synthetic"
EXPECTED_SOURCE_REPO = "Phytomni-Bot"
EXPECTED_SOURCE_PATH = "docs/contracts/bot-run-config/v1"

MAX_FILE_BYTES = 16 * 1024 * 1024

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$", re.ASCII)
_COMMIT_RE = re.compile(r"^[a-f0-9]{40}$", re.ASCII)
_RUN_DIR_ALLOWED_FILES = frozenset(
    {"projection.json", "binding.json", "registration.json", "batch"}
)
_WITNESS_DIR_ALLOWED_FILES = frozenset(
    {"witness.json", "streams.json", "sends.jsonl"}
)
_WITNESS_KEYS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "batch_id",
        "witness_ref",
        "observed_dispatches",
        "stream_directory",
    }
)
_WATERMARK_KEYS = frozenset(
    {"cell_id", "producer_id", "stream_id", "last_seq"}
)

_DIR_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_FILE_READ_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NONBLOCK", 0)
)
_FILE_WRITE_EXCL_FLAGS = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_EXTRA_CANARY_TOKENS: tuple[bytes, ...] = (
    b"PROMPT_CANARY",
    b"SECRET_PROMPT_CANARY",
)


class BridgeError(ValueError):
    """Bridge contract or isolation failure with only safe code and path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


def _raw_pilot_plan() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "plan_protocol_version": c5_plan.PROJECTION_PROTOCOL_VERSION,
        "experiment_id": PILOT_EXPERIMENT_ID,
        "plan_version": PILOT_PLAN_VERSION,
        "batches": [PILOT_BATCH_ID],
        "arms": [
            {
                "arm_id": "arm-pilot-a",
                "requested_config": "cfg-pilot-chat-a-v1",
                "workflow_profile": "chat-direct-v1",
                "model_profile": "model-profile-a",
                "intervention_scope": "full_workflow",
                "stage_key": None,
                "evidence_mode": "none",
                "execution_mode": "controlled_experiment",
                "entry_mode": "direct_agent",
                "randomness_protocol": "seed_controlled",
                "arm_label_private": "private-baseline-arm",
            },
            {
                "arm_id": "arm-pilot-b",
                "requested_config": "cfg-pilot-chat-b-v1",
                "workflow_profile": "chat-direct-v1",
                "model_profile": "model-profile-b",
                "intervention_scope": "full_workflow",
                "stage_key": None,
                "evidence_mode": "none",
                "execution_mode": "controlled_experiment",
                "entry_mode": "direct_agent",
                "randomness_protocol": "seed_controlled",
                "arm_label_private": "private-candidate-arm",
            },
        ],
        "scenarios": [
            {
                "scenario_id": "sc-pilot-chat-001",
                "question_id": "q-pilot-chat-001",
                "input_source_stratum": "none",
                "initial_goal_id": "goal-pilot-001",
                "initial_goal_digest": "a" * 64,
                "material_refs": [],
                "script_digest": None,
                "script_rules": None,
                "budget_policy": {
                    "turn_tool_cap": 2,
                    "scenario_tool_cap": 4,
                    "max_turns": 1,
                    "unit": "actual_outbound_attempt",
                },
                "gold": {"answer_key": "SYNTHETIC_GOLD_PRIVATE_991"},
                "reviewers": ["REV-PRIVATE-01"],
            }
        ],
        "cells": [
            {
                "cell_id": "cell-pilot-a-r1",
                "scenario_id": "sc-pilot-chat-001",
                "replicate_id": "rep-1",
                "arm_id": "arm-pilot-a",
                "batch_id": PILOT_BATCH_ID,
                "executor_repo": PILOT_EXECUTOR_REPO,
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 42,
            },
            {
                "cell_id": "cell-pilot-b-r1",
                "scenario_id": "sc-pilot-chat-001",
                "replicate_id": "rep-1",
                "arm_id": "arm-pilot-b",
                "batch_id": PILOT_BATCH_ID,
                "executor_repo": PILOT_EXECUTOR_REPO,
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 42,
            },
        ],
        "comparisons": [
            {
                "comparison_id": "cmp-pilot-model",
                "arm_a_id": "arm-pilot-a",
                "arm_b_id": "arm-pilot-b",
                "comparison_unit": "single_turn",
                "target_factor": "model",
                "allowed_changed_fields": [
                    "bound_model",
                    "deployment_verified_version",
                ],
                "expected_direction": "b_gt_a",
                "applicable_stages": ["chat_generate"],
                "non_target_constraints": [
                    "workflow_profile",
                    "evidence_mode",
                ],
                "planned_cell_pairs": [
                    {
                        "left_cell_id": "cell-pilot-a-r1",
                        "right_cell_id": "cell-pilot-b-r1",
                    }
                ],
            }
        ],
        "retry_and_output_rules": {
            "max_business_attempts": 1,
            "canonical_output_role": "primary",
            "allow_unplanned_rerun": False,
        },
        "evaluation_protocol": {
            "protocol_version": "eval-pilot-v1",
            "evaluation_form": "single_answer",
            "scorer_version": "scorer-pilot-v1",
            "blinding_version": "blind-pilot-v1",
        },
        "stopping_rules": {
            "halt_on_drift": True,
            "halt_on_budget_unknown": True,
            "max_consecutive_infra_failures": 2,
        },
    }


def build_pilot_plan() -> c5_plan.Row:
    """Return the frozen Task 07 single-turn 2-arm pilot plan."""
    return c5_plan.freeze_plan(_raw_pilot_plan())


def pilot_projection_digests() -> dict[str, str]:
    """Return exact digests for independent trust-lock construction."""
    plan = build_pilot_plan()
    proj = c5_plan.project(plan, PILOT_EXECUTOR_REPO, PILOT_BATCH_ID)
    return {
        "plan_digest": str(plan["plan_digest"]),
        "projection_digest": str(proj["projection_digest"]),
        "assigned_cell_set_digest": str(proj["assigned_cell_set_digest"]),
    }


def _collect_strings(node: Any) -> list[str]:
    found: list[str] = []
    if isinstance(node, str):
        if node.strip():
            found.append(node)
    elif isinstance(node, Mapping):
        for val in node.values():
            found.extend(_collect_strings(val))
    elif isinstance(node, (list, tuple)):
        for item in node:
            found.extend(_collect_strings(item))
    return found


def _pilot_private_tokens() -> tuple[bytes, ...]:
    plan = build_pilot_plan()
    tokens: set[bytes] = set(_EXTRA_CANARY_TOKENS)
    for arm in plan["arms"]:
        tokens.add(str(arm["arm_label_private"]).encode("utf-8"))
    for sc in plan["scenarios"]:
        for val in _collect_strings(sc["gold"]):
            tokens.add(val.encode("utf-8"))
        for val in _collect_strings(sc["reviewers"]):
            tokens.add(val.encode("utf-8"))
    for cmp_row in plan["comparisons"]:
        tokens.add(str(cmp_row["comparison_id"]).encode("utf-8"))
    ev_proto = plan["evaluation_protocol"]
    for key in ("protocol_version", "scorer_version", "blinding_version"):
        tokens.add(str(ev_proto[key]).encode("utf-8"))
    return tuple(sorted(tokens))


def _scan_no_private_leaks(
    data: bytes, tokens: Sequence[bytes], err_path: str
) -> None:
    for token in tokens:
        if token in data:
            raise BridgeError("private_leak_detected", err_path) from None


def _utc_now_ts() -> str:
    now = datetime.now(timezone.utc)
    ms = now.microsecond // 1000
    return now.strftime("%Y-%m-%dT%H:%M:%S") + f".{ms:03d}Z"


def current_man_git_head(repo_root: Path = REPO_ROOT) -> str:
    """Return the exact 40-hex git HEAD SHA of the Manuscript checkout."""
    try:
        proc = subprocess.run(
            ["git", "-C", os.fspath(repo_root), "rev-parse", "--verify",
             "HEAD"],
            check=True,
            capture_output=True,
        )
        sha = proc.stdout.decode("utf-8", "strict").strip()
    except (OSError, subprocess.CalledProcessError, UnicodeDecodeError):
        raise BridgeError("git_head_unavailable", "reader_sha") from None
    if not _COMMIT_RE.fullmatch(sha):
        raise BridgeError("git_head_unavailable", "reader_sha") from None
    return sha


# ---------------------------------------------------------------------------
# Path isolation and single-pass O_NOFOLLOW filesystem helpers
# ---------------------------------------------------------------------------


def _validate_path_input(raw: Path | str, err_path: str) -> Path:
    if not isinstance(raw, (Path, str)):
        raise BridgeError("invalid_path", err_path) from None
    text = os.fspath(raw)
    if not isinstance(text, str) or not text.strip() or "\x00" in text:
        raise BridgeError("invalid_path", err_path) from None
    path = Path(text)
    if ".." in path.parts:
        raise BridgeError("path_traversal", err_path) from None
    return path


def _safe_close(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _list_dir_fd(dir_fd: int, err_path: str) -> list[str]:
    try:
        return os.listdir(dir_fd)
    except OSError:
        raise BridgeError("io_error", err_path) from None


def _fstat_fd(fd: int, err_path: str) -> os.stat_result:
    try:
        return os.fstat(fd)
    except OSError:
        raise BridgeError("io_error", err_path) from None


def _fsync_fd(fd: int, err_path: str) -> None:
    try:
        os.fsync(fd)
    except OSError:
        raise BridgeError("io_error", err_path) from None


def _cwd_path(err_path: str) -> Path:
    try:
        return Path(os.getcwd())
    except OSError:
        raise BridgeError("io_error", err_path) from None


def _lexical_abs(path: Path, err_path: str) -> Path:
    try:
        return audit_common.lexical_absolute(path)
    except OSError:
        raise BridgeError("io_error", err_path) from None


def _resolve_path(path: Path, err_path: str) -> Path:
    try:
        return Path(os.fspath(path)).resolve(strict=False)
    except (OSError, RuntimeError):
        raise BridgeError("invalid_path", err_path) from None


def _reject_symlinks(path: Path, err_path: str) -> None:
    try:
        audit_common.reject_symlink_components(path)
    except ValueError as exc:
        if "symbolic link" in str(exc):
            raise BridgeError("symlink_rejected", err_path) from None
        raise BridgeError("invalid_path", err_path) from None
    except OSError:
        raise BridgeError("io_error", err_path) from None


def _assert_strictly_outside(
    external: Path, run_dir: Path, err_path: str
) -> None:
    _reject_symlinks(run_dir, "run_dir")
    _reject_symlinks(external, err_path)
    run_lex = _lexical_abs(run_dir, "run_dir")
    run_res = _resolve_path(run_dir, "run_dir")
    ext_lex = _lexical_abs(external, err_path)
    ext_res = _resolve_path(external, err_path)
    for rd in (run_lex, run_res):
        for ep in (ext_lex, ext_res):
            if audit_common.is_same_or_ancestor(
                rd, ep
            ) or audit_common.is_same_or_ancestor(ep, rd):
                raise BridgeError("path_overlap", err_path) from None


def _is_symlink_entry(dir_fd: int, name: str) -> bool:
    try:
        return stat.S_ISLNK(os.lstat(name, dir_fd=dir_fd).st_mode)
    except OSError:
        return False


def _open_dir(
    target: Path, err_path: str, *, create: bool = False, mode: int = 0o755
) -> int:
    path = _validate_path_input(target, err_path)
    if create:
        _reject_symlinks(path, err_path)
    full = path if path.is_absolute() else _cwd_path(err_path) / path
    if ".." in full.parts or not full.anchor:
        raise BridgeError("path_traversal", err_path) from None
    try:
        cur_fd = os.open(full.anchor, _DIR_OPEN_FLAGS)
    except OSError:
        raise BridgeError("invalid_path", err_path) from None

    components = [part for part in full.parts[1:] if part and part != "."]
    try:
        for part in components:
            try:
                next_fd = os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
            except OSError as exc:
                if create and exc.errno == errno.ENOENT:
                    try:
                        os.mkdir(part, mode=mode, dir_fd=cur_fd)
                    except OSError:
                        raise BridgeError("io_error", err_path) from None
                    try:
                        next_fd = os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
                    except OSError as open_exc:
                        if open_exc.errno in (errno.ELOOP, errno.ENOTDIR):
                            raise BridgeError(
                                "symlink_rejected", err_path
                            ) from None
                        raise BridgeError("io_error", err_path) from None
                    try:
                        os.fchmod(next_fd, mode)
                    except OSError:
                        _safe_close(next_fd)
                        raise BridgeError("io_error", err_path) from None
                elif exc.errno == errno.ELOOP or (
                    exc.errno == errno.ENOTDIR
                    and _is_symlink_entry(cur_fd, part)
                ):
                    raise BridgeError("symlink_rejected", err_path) from None
                elif exc.errno == errno.ENOENT:
                    raise BridgeError("missing_path", err_path) from None
                else:
                    raise BridgeError("invalid_path", err_path) from None
            _safe_close(cur_fd)
            cur_fd = next_fd
        if not stat.S_ISDIR(_fstat_fd(cur_fd, err_path).st_mode):
            raise BridgeError("invalid_path", err_path) from None
    except BaseException:
        _safe_close(cur_fd)
        raise
    return cur_fd


def _read_bounded_fd(fd: int, max_bytes: int, err_path: str) -> bytes:
    st = _fstat_fd(fd, err_path)
    if not stat.S_ISREG(st.st_mode):
        raise BridgeError("invalid_file", err_path) from None
    if st.st_size > max_bytes:
        raise BridgeError("file_too_large", err_path) from None
    chunks: list[bytes] = []
    total = 0
    limit = max_bytes + 1
    while total < limit:
        try:
            chunk = os.read(fd, min(65536, limit - total))
        except OSError:
            raise BridgeError("io_error", err_path) from None
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    if total > max_bytes:
        raise BridgeError("file_too_large", err_path) from None
    return b"".join(chunks)


def _read_checked_file_at(
    dir_fd: int, name: str, err_path: str, max_bytes: int = MAX_FILE_BYTES
) -> bytes:
    try:
        fd = os.open(name, _FILE_READ_FLAGS, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise BridgeError("symlink_rejected", err_path) from None
        if exc.errno == errno.ENOENT:
            raise BridgeError("missing_file", err_path) from None
        raise BridgeError("io_error", err_path) from None
    try:
        return _read_bounded_fd(fd, max_bytes, err_path)
    finally:
        _safe_close(fd)


def _read_checked_regular_file(
    target: Path, err_path: str, max_bytes: int = MAX_FILE_BYTES
) -> bytes:
    path = _validate_path_input(target, err_path)
    _reject_symlinks(path, err_path)
    full = path if path.is_absolute() else _cwd_path(err_path) / path
    if not full.name or full.name in (".", ".."):
        raise BridgeError("invalid_path", err_path) from None
    parent_fd = _open_dir(full.parent, err_path)
    try:
        return _read_checked_file_at(parent_fd, full.name, err_path, max_bytes)
    finally:
        _safe_close(parent_fd)


def _write_new_file_at(
    dir_fd: int, name: str, data: bytes, mode: int, err_path: str
) -> None:
    try:
        fd = os.open(name, _FILE_WRITE_EXCL_FLAGS, mode, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            raise BridgeError("file_exists", err_path) from None
        if exc.errno == errno.ELOOP:
            raise BridgeError("symlink_rejected", err_path) from None
        raise BridgeError("io_error", err_path) from None
    try:
        view = memoryview(data)
        total = 0
        while total < len(view):
            try:
                written = os.write(fd, view[total:])
            except OSError:
                raise BridgeError("io_error", err_path) from None
            if written <= 0:
                raise BridgeError("io_error", err_path) from None
            total += written
        _fsync_fd(fd, err_path)
    except BaseException:
        try:
            os.unlink(name, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    finally:
        _safe_close(fd)


def _precheck_empty_or_new_run_dir(run_dir: Path) -> Path:
    path = _validate_path_input(run_dir, "run_dir")
    _reject_symlinks(path, "run_dir")
    lexical = _lexical_abs(path, "run_dir")
    try:
        st = lexical.lstat()
    except FileNotFoundError:
        return lexical
    except OSError:
        raise BridgeError("io_error", "run_dir") from None
    if stat.S_ISLNK(st.st_mode):
        raise BridgeError("symlink_rejected", "run_dir") from None
    if not stat.S_ISDIR(st.st_mode):
        raise BridgeError("invalid_run_dir", "run_dir") from None
    dir_fd = _open_dir(lexical, "run_dir")
    try:
        if _list_dir_fd(dir_fd, "run_dir"):
            raise BridgeError("non_empty_run_dir", "run_dir") from None
    finally:
        _safe_close(dir_fd)
    return lexical


def _precheck_private_dir(private_dir: Path) -> Path:
    path = _validate_path_input(private_dir, "C5_MAN_PRIVATE_DIR")
    _reject_symlinks(path, "C5_MAN_PRIVATE_DIR")
    lexical = _lexical_abs(path, "C5_MAN_PRIVATE_DIR")
    try:
        st = lexical.lstat()
    except FileNotFoundError:
        return lexical
    except OSError:
        raise BridgeError("io_error", "C5_MAN_PRIVATE_DIR") from None
    if stat.S_ISLNK(st.st_mode):
        raise BridgeError("symlink_rejected", "C5_MAN_PRIVATE_DIR") from None
    if not stat.S_ISDIR(st.st_mode):
        raise BridgeError("invalid_path", "C5_MAN_PRIVATE_DIR") from None
    dir_fd = _open_dir(lexical, "C5_MAN_PRIVATE_DIR")
    try:
        if "plan.json" in _list_dir_fd(dir_fd, "C5_MAN_PRIVATE_DIR"):
            raise BridgeError("file_exists", "private.plan.json") from None
    finally:
        _safe_close(dir_fd)
    return lexical


# ---------------------------------------------------------------------------
# Strict JSON / JSONL parsing helpers (no untrusted key echo)
# ---------------------------------------------------------------------------


def _parse_strict_json(raw: bytes, err_path: str) -> Any:
    if b"\r" in raw:
        raise BridgeError("invalid_json", err_path) from None
    try:
        return audit_common.load_strict_json_bytes(raw)
    except audit_common.StrictJsonError as exc:
        code = (
            "duplicate_key"
            if str(exc).startswith("duplicate key:")
            else "invalid_json"
        )
        raise BridgeError(code, err_path) from None


def _parse_strict_json_object(raw: bytes, err_path: str) -> dict[str, Any]:
    parsed = _parse_strict_json(raw, err_path)
    if not isinstance(parsed, dict):
        raise BridgeError("invalid_type", err_path) from None
    return parsed


def _parse_strict_jsonl_objects(
    raw: bytes, err_path: str
) -> list[dict[str, Any]]:
    if raw == b"":
        return []
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
        raise BridgeError("invalid_json", err_path) from None
    if not raw.endswith(b"\n"):
        raise BridgeError("invalid_json", err_path) from None
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(raw[:-1].split(b"\n")):
        row_path = f"{err_path}[{idx}]"
        if not line or not line.strip():
            raise BridgeError("invalid_json", row_path) from None
        obj = _parse_strict_json_object(line, row_path)
        rows.append(obj)
    return rows


# ---------------------------------------------------------------------------
# Projection-to-batch & witness cross-verification helpers
# ---------------------------------------------------------------------------


def _check_projection_vs_batch(
    projection: c5_plan.Row, pack: c5_reader.Pack
) -> None:
    arms_by_id = {str(a["arm_id"]): a for a in projection["arms"]}
    scs_by_id = {str(s["scenario_id"]): s for s in projection["scenarios"]}
    cells_by_id = {
        str(c["cell_id"]): c for c in projection["assigned_cells"]
    }

    pack_scs_by_cell = {str(sc["cell_id"]): sc for sc in pack.scenarios}
    if set(pack_scs_by_cell) != set(cells_by_id):
        raise BridgeError("projection_batch_mismatch", "scenarios") from None

    for idx, sc in enumerate(pack.scenarios):
        cid = str(sc["cell_id"])
        cell = cells_by_id[cid]
        arm = arms_by_id[str(cell["arm_id"])]
        proj_sc = scs_by_id[str(cell["scenario_id"])]
        checks = (
            ("scenario_id", sc["scenario_id"], cell["scenario_id"]),
            ("replicate_id", sc["replicate_id"], cell["replicate_id"]),
            ("arm_id", sc["arm_id"], cell["arm_id"]),
            ("question_id", sc["question_id"], proj_sc["question_id"]),
            (
                "input_source_stratum",
                sc["input_source_stratum"],
                proj_sc["input_source_stratum"],
            ),
            (
                "initial_goal_id",
                sc["initial_goal_id"],
                proj_sc["initial_goal_id"],
            ),
            (
                "initial_goal_digest",
                sc["initial_goal_digest"],
                proj_sc["initial_goal_digest"],
            ),
            ("script_digest", sc["script_digest"], proj_sc["script_digest"]),
            ("execution_mode", sc["execution_mode"], arm["execution_mode"]),
            ("entry_mode", sc["entry_mode"], arm["entry_mode"]),
            (
                "budget_policy",
                c5_plan.thaw_row(sc["budget_policy"]),
                c5_plan.thaw_row(proj_sc["budget_policy"]),
            ),
        )
        for field, actual, expected in checks:
            if actual != expected:
                raise BridgeError(
                    "projection_batch_mismatch", f"scenarios[{idx}].{field}"
                ) from None

    max_biz = int(
        projection["retry_and_output_rules"]["max_business_attempts"]
    )
    for idx, turn in enumerate(pack.turns):
        cid = str(turn["cell_id"])
        cell = cells_by_id.get(cid)
        if cell is None:
            raise BridgeError(
                "projection_batch_mismatch", f"turns[{idx}].cell_id"
            ) from None
        proj_sc = scs_by_id[str(cell["scenario_id"])]
        if turn["turn_seq"] > proj_sc["budget_policy"]["max_turns"]:
            raise BridgeError(
                "projection_batch_mismatch", f"turns[{idx}].turn_seq"
            ) from None
        if (
            turn["turn_seq"] == 1
            and turn["goal_id"] != proj_sc["initial_goal_id"]
        ):
            raise BridgeError(
                "projection_batch_mismatch", f"turns[{idx}].goal_id"
            ) from None

    for idx, run in enumerate(pack.runs):
        cid = str(run["cell_id"])
        cell = cells_by_id.get(cid)
        if cell is None:
            raise BridgeError(
                "projection_batch_mismatch", f"runs[{idx}].cell_id"
            ) from None
        if run["business_attempt_no"] > max_biz:
            raise BridgeError(
                "projection_batch_mismatch",
                f"runs[{idx}].business_attempt_no",
            ) from None
        arm = arms_by_id[str(cell["arm_id"])]
        run_checks = (
            ("requested_config", run["requested_config"],
             arm["requested_config"]),
            ("workflow_profile", run["workflow_profile"],
             arm["workflow_profile"]),
            ("evidence_mode", run["evidence_mode"], arm["evidence_mode"]),
            (
                "randomness_protocol",
                run["randomness_protocol"],
                arm["randomness_protocol"],
            ),
            ("seed_requested", run["seed_requested"], cell["seed_requested"]),
        )
        for field, actual, expected in run_checks:
            if actual != expected:
                raise BridgeError(
                    "projection_batch_mismatch", f"runs[{idx}].{field}"
                ) from None


def _validate_watermark_list(
    raw: Any, err_path: str
) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        raise BridgeError("invalid_type", err_path) from None
    out: list[dict[str, Any]] = []
    prev_key: tuple[str, str, str] | None = None
    for idx, item in enumerate(raw):
        ipath = f"{err_path}[{idx}]"
        if not isinstance(item, dict) or set(item.keys()) != _WATERMARK_KEYS:
            raise BridgeError("invalid_format", ipath) from None
        for key in ("cell_id", "producer_id", "stream_id"):
            val = item[key]
            if not isinstance(val, str) or not _ID_RE.fullmatch(val):
                raise BridgeError("invalid_format", f"{ipath}.{key}") from None
        last_seq = item["last_seq"]
        if (
            isinstance(last_seq, bool)
            or not isinstance(last_seq, int)
            or last_seq < 0
        ):
            raise BridgeError(
                "invalid_format", f"{ipath}.last_seq"
            ) from None
        wkey = (item["cell_id"], item["producer_id"], item["stream_id"])
        if prev_key is not None and wkey <= prev_key:
            raise BridgeError("unsorted_witness_streams", ipath) from None
        prev_key = wkey
        out.append(
            {
                "cell_id": item["cell_id"],
                "producer_id": item["producer_id"],
                "stream_id": item["stream_id"],
                "last_seq": last_seq,
            }
        )
    return out


def _verify_witness(
    witness_dir: Path,
    pack: c5_reader.Pack,
    private_tokens: Sequence[bytes],
) -> dict[str, str]:
    wit_fd = _open_dir(witness_dir, "witness_dir")
    try:
        wit_entries = _list_dir_fd(wit_fd, "witness_dir")
        if set(wit_entries) - _WITNESS_DIR_ALLOWED_FILES:
            raise BridgeError("unexpected_file", "witness_dir") from None
        witness_bytes = _read_checked_file_at(
            wit_fd, "witness.json", "witness.json"
        )
        streams_bytes = _read_checked_file_at(
            wit_fd, "streams.json", "witness.streams.json"
        )
        sends_bytes = _read_checked_file_at(
            wit_fd, "sends.jsonl", "witness.sends.jsonl"
        )
    finally:
        _safe_close(wit_fd)

    _scan_no_private_leaks(witness_bytes, private_tokens, "witness.json")
    _scan_no_private_leaks(
        streams_bytes, private_tokens, "witness.streams.json"
    )
    _scan_no_private_leaks(sends_bytes, private_tokens, "witness.sends.jsonl")

    witness_sha = audit_common.sha256_bytes(witness_bytes)
    if witness_sha != pack.manifest["witness_manifest_sha256"]:
        raise BridgeError(
            "witness_digest_mismatch", "manifest.witness_manifest_sha256"
        ) from None

    witness = _parse_strict_json_object(witness_bytes, "witness")
    _scan_no_private_leaks(
        audit_common.canonical_json_bytes(witness),
        private_tokens,
        "witness.json",
    )
    if set(witness.keys()) != _WITNESS_KEYS:
        raise BridgeError("invalid_format", "witness") from None
    sv = witness["schema_version"]
    if isinstance(sv, bool) or sv != c5_reader.SCHEMA_VERSION:
        raise BridgeError(
            "invalid_format", "witness.schema_version"
        ) from None
    if witness["experiment_id"] != pack.manifest["experiment_id"]:
        raise BridgeError(
            "witness_metadata_mismatch", "witness.experiment_id"
        ) from None
    if witness["batch_id"] != pack.manifest["batch_id"]:
        raise BridgeError(
            "witness_metadata_mismatch", "witness.batch_id"
        ) from None
    if witness["witness_ref"] != pack.manifest["witness_ref"]:
        raise BridgeError(
            "witness_ref_mismatch", "witness.witness_ref"
        ) from None

    wit_streams = _validate_watermark_list(
        witness["stream_directory"], "witness.stream_directory"
    )
    manifest_streams = [
        c5_plan.thaw_row(wm) for wm in pack.manifest["stream_watermarks"]
    ]
    if wit_streams != manifest_streams:
        raise BridgeError(
            "witness_stream_mismatch", "witness.stream_directory"
        ) from None

    raw_disps = witness["observed_dispatches"]
    if not isinstance(raw_disps, list):
        raise BridgeError(
            "invalid_type", "witness.observed_dispatches"
        ) from None
    wit_disp_set: set[str] = set()
    for idx, disp in enumerate(raw_disps):
        if not isinstance(disp, str) or not _ID_RE.fullmatch(disp):
            raise BridgeError(
                "invalid_format", f"witness.observed_dispatches[{idx}]"
            ) from None
        if disp in wit_disp_set:
            raise BridgeError(
                "duplicate_key", f"witness.observed_dispatches[{idx}]"
            ) from None
        wit_disp_set.add(disp)

    attempts_by_disp = {str(a["dispatch_id"]): a for a in pack.attempts}
    if wit_disp_set != set(attempts_by_disp):
        raise BridgeError(
            "witness_dispatch_mismatch", "witness.observed_dispatches"
        ) from None

    streams_doc = _parse_strict_json(streams_bytes, "witness.streams.json")
    _scan_no_private_leaks(
        audit_common.canonical_json_bytes(streams_doc),
        private_tokens,
        "witness.streams.json",
    )
    streams_list = _validate_watermark_list(
        streams_doc, "witness.streams.json"
    )
    if streams_list != wit_streams:
        raise BridgeError(
            "witness_streams_file_mismatch", "witness.streams.json"
        ) from None

    sends_rows = _parse_strict_jsonl_objects(
        sends_bytes, "witness.sends.jsonl"
    )
    _scan_no_private_leaks(
        c5_digests.canonical_jsonl_bytes(sends_rows),
        private_tokens,
        "witness.sends.jsonl",
    )
    wit_stream_keys = {
        (w["cell_id"], w["producer_id"], w["stream_id"]) for w in wit_streams
    }
    send_disp_set: set[str] = set()
    req_str_fields = (
        "experiment_id",
        "cell_id",
        "run_id",
        "call_id",
        "call_category",
        "dispatch_confirmation",
        "outcome",
        "producer_id",
        "stream_id",
    )
    for idx, row in enumerate(sends_rows):
        spath = f"witness.sends[{idx}]"
        disp_id = row.get("dispatch_id")
        if not isinstance(disp_id, str) or not _ID_RE.fullmatch(disp_id):
            raise BridgeError(
                "invalid_format", f"{spath}.dispatch_id"
            ) from None
        if disp_id in send_disp_set:
            raise BridgeError(
                "duplicate_key", f"{spath}.dispatch_id"
            ) from None
        send_disp_set.add(disp_id)

        att = attempts_by_disp.get(disp_id)
        if att is None:
            raise BridgeError(
                "witness_sends_file_mismatch", f"{spath}.dispatch_id"
            ) from None

        for field in req_str_fields:
            val = row.get(field)
            if not isinstance(val, str) or not val:
                raise BridgeError(
                    "invalid_format", f"{spath}.{field}"
                ) from None

        att_no = row.get("attempt_no")
        if (
            isinstance(att_no, bool)
            or not isinstance(att_no, int)
            or att_no < 1
        ):
            raise BridgeError(
                "invalid_format", f"{spath}.attempt_no"
            ) from None

        if row["experiment_id"] != witness["experiment_id"]:
            raise BridgeError(
                "witness_sends_file_mismatch", f"{spath}.experiment_id"
            ) from None
        for field in (
            "cell_id",
            "run_id",
            "call_id",
            "attempt_no",
            "call_category",
            "dispatch_confirmation",
            "outcome",
        ):
            if row[field] != att[field]:
                raise BridgeError(
                    "witness_sends_file_mismatch", f"{spath}.{field}"
                ) from None

        skey = (row["cell_id"], row["producer_id"], row["stream_id"])
        if skey not in wit_stream_keys:
            raise BridgeError(
                "witness_sends_file_mismatch", f"{spath}.stream_id"
            ) from None

    if send_disp_set != wit_disp_set:
        raise BridgeError(
            "witness_sends_file_mismatch", "witness.sends.jsonl"
        ) from None

    return {
        "witness.json": witness_sha,
        "streams.json": audit_common.sha256_bytes(streams_bytes),
        "sends.jsonl": audit_common.sha256_bytes(sends_bytes),
    }


def _check_pilot_acceptance(
    pack: c5_reader.Pack, receipts: c5_reader.Rows
) -> tuple[int, int, int]:
    if len(pack.scenarios) != 2:
        raise BridgeError(
            "pilot_scenario_count_mismatch", "scenarios"
        ) from None
    if len(pack.runs) != 2:
        raise BridgeError("pilot_run_count_mismatch", "runs") from None

    for idx, rcpt in enumerate(receipts):
        if rcpt["run_id"] is None or rcpt["receipt_verified"] is not True:
            raise BridgeError(
                "receipt_not_verified", f"receipts[{idx}]"
            ) from None

    for idx, run in enumerate(pack.runs):
        mode = run["observation_mode"]
        if mode == "observed":
            raise BridgeError(
                "observed_run_forbidden", f"runs[{idx}].observation_mode"
            ) from None
        if mode != "synthetic":
            raise BridgeError(
                "non_synthetic_run_forbidden", f"runs[{idx}].observation_mode"
            ) from None

    real_eligible = sum(
        1
        for rcpt in receipts
        if rcpt["observation_mode"] == "observed"
        and rcpt["evidence_status"] == "verified"
    )
    if real_eligible != 0:
        raise BridgeError("observed_run_forbidden", "receipts") from None

    succeeded = [
        sc
        for sc in pack.scenarios
        if sc["progress_state"] == "terminal"
        and sc["terminal_status"] == "succeeded"
    ]
    failed = [
        sc
        for sc in pack.scenarios
        if sc["progress_state"] == "terminal"
        and sc["terminal_status"] == "failed"
    ]
    if len(succeeded) != 1 or len(failed) != 1:
        raise BridgeError("pilot_outcome_mismatch", "scenarios") from None
    if failed[0]["stop_or_unrun_reason"] is None:
        raise BridgeError(
            "pilot_outcome_mismatch", "scenarios.stop_or_unrun_reason"
        ) from None

    return len(succeeded), len(failed), real_eligible


def _compute_batch_digests_and_scan_leaks(
    pack: c5_reader.Pack,
    registration: Mapping[str, Any],
    private_tokens: Sequence[bytes],
) -> tuple[dict[str, str], dict[str, str]]:
    manifest_canonical = audit_common.canonical_json_bytes(
        c5_plan.thaw_row(pack.manifest)
    )
    _scan_no_private_leaks(
        manifest_canonical, private_tokens, "batch.manifest.json"
    )

    table_by_file: tuple[tuple[str, c5_reader.Rows], ...] = (
        ("scenarios.jsonl", pack.scenarios),
        ("turns.jsonl", pack.turns),
        ("runs.jsonl", pack.runs),
        ("stages.jsonl", pack.stages),
        ("work_units.jsonl", pack.work_units),
        ("attempts.jsonl", pack.attempts),
        ("events.jsonl", pack.events),
    )
    received: dict[str, str] = {"manifest.json": pack.raw_manifest_sha256}
    transmitted: dict[str, str] = {
        "manifest.json": str(registration["manifest_sha256"])
    }
    manifest_files = {
        str(entry["path"]): str(entry["sha256"])
        for entry in pack.manifest["files"]
    }
    for fname, rows in table_by_file:
        raw = c5_digests.canonical_jsonl_bytes(rows)
        _scan_no_private_leaks(raw, private_tokens, f"batch.{fname}")
        received[fname] = audit_common.sha256_bytes(raw)
        transmitted[fname] = manifest_files[fname]

    if received != transmitted:
        raise BridgeError("digest_mismatch", "batch.files") from None
    return transmitted, received


# ---------------------------------------------------------------------------
# Public actions: prepare_run, verify_run, main
# ---------------------------------------------------------------------------


def prepare_run(
    run_dir: Path,
    *,
    trust_path: Path,
    private_dir: Path | None = None,
    now_ts: str | None = None,
    expected_reader_sha: str | None = None,
    check_reader_sha: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Prepare blind projection.json and binding.json in an empty run_dir."""
    raw_run = _validate_path_input(run_dir, "run_dir")
    _reject_symlinks(raw_run, "run_dir")
    checked_trust = _validate_path_input(trust_path, "C5_TEST_TRUST")
    _assert_strictly_outside(checked_trust, raw_run, "C5_TEST_TRUST")

    checked_run = _precheck_empty_or_new_run_dir(raw_run)

    checked_priv: Path | None = None
    if private_dir is not None:
        raw_priv = _validate_path_input(private_dir, "C5_MAN_PRIVATE_DIR")
        _assert_strictly_outside(raw_priv, raw_run, "C5_MAN_PRIVATE_DIR")
        checked_priv = _precheck_private_dir(raw_priv)

    plan = build_pilot_plan()
    projection = c5_plan.project(plan, PILOT_EXECUTOR_REPO, PILOT_BATCH_ID)
    binding = c5_plan.build_binding(
        plan, projection, observation_id=PILOT_OBSERVATION_ID
    )
    proj_bytes = (
        audit_common.canonical_json_bytes(c5_plan.thaw_row(projection)) + b"\n"
    )
    bind_bytes = (
        audit_common.canonical_json_bytes(c5_plan.thaw_row(binding)) + b"\n"
    )

    trust_raw = _read_checked_regular_file(checked_trust, "C5_TEST_TRUST")
    trust_obj = _parse_strict_json_object(trust_raw, "trust")

    eff_now = now_ts if now_ts is not None else _utc_now_ts()
    expected_shas: dict[str, str] | None = None
    if check_reader_sha:
        eff_reader = (
            expected_reader_sha
            if expected_reader_sha is not None
            else current_man_git_head(repo_root)
        )
        expected_shas = {"reader_sha": eff_reader}

    valid_trust = c5_plan.validate_trust_lock(
        trust_obj, expected_shas=expected_shas, now_ts=eff_now
    )
    if valid_trust["allowed_scope"] != ALLOWED_OFFLINE_SCOPE:
        raise BridgeError(
            "invalid_allowed_scope", "trust.allowed_scope"
        ) from None
    if valid_trust["contract_version"] != c5_reader.SCHEMA_VERSION:
        raise BridgeError(
            "invalid_contract_version", "trust.contract_version"
        ) from None

    c5_plan.verify_projection_against_trust(
        proj_bytes,
        bind_bytes,
        valid_trust,
        expected_shas=expected_shas,
        now_ts=eff_now,
    )

    private_tokens = _pilot_private_tokens()
    _scan_no_private_leaks(proj_bytes, private_tokens, "projection.json")
    _scan_no_private_leaks(bind_bytes, private_tokens, "binding.json")

    run_fd = _open_dir(checked_run, "run_dir", create=True, mode=0o755)
    try:
        if _list_dir_fd(run_fd, "run_dir"):
            raise BridgeError("non_empty_run_dir", "run_dir") from None
        _write_new_file_at(
            run_fd, "projection.json", proj_bytes, 0o644, "projection.json"
        )
        _write_new_file_at(
            run_fd, "binding.json", bind_bytes, 0o644, "binding.json"
        )
        _fsync_fd(run_fd, "run_dir")
    finally:
        _safe_close(run_fd)

    if checked_priv is not None:
        plan_bytes = (
            audit_common.canonical_json_bytes(c5_plan.thaw_row(plan)) + b"\n"
        )
        priv_fd = _open_dir(
            checked_priv, "C5_MAN_PRIVATE_DIR", create=True, mode=0o700
        )
        try:
            _write_new_file_at(
                priv_fd, "plan.json", plan_bytes, 0o600, "private.plan.json"
            )
            _fsync_fd(priv_fd, "C5_MAN_PRIVATE_DIR")
        finally:
            _safe_close(priv_fd)

    return {
        "schema_version": 1,
        "action": "prepare",
        "experiment_id": str(projection["experiment_id"]),
        "batch_id": str(projection["batch_id"]),
        "observation_id": str(binding["observation_id"]),
        "plan_digest": str(projection["plan_digest"]),
        "projection_digest": str(projection["projection_digest"]),
        "assigned_cell_set_digest": str(
            projection["assigned_cell_set_digest"]
        ),
        "files": {
            "projection.json": audit_common.sha256_bytes(proj_bytes),
            "binding.json": audit_common.sha256_bytes(bind_bytes),
        },
    }


def verify_run(
    run_dir: Path,
    *,
    trust_path: Path,
    witness_dir: Path,
    vendored_pack_dir: Path = VENDORED_CONTRACT_DIR,
    now_ts: str | None = None,
    expected_reader_sha: str | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Independently verify exchange files, 8-file C5 batch, and witness."""
    checked_run = _validate_path_input(run_dir, "run_dir")
    _reject_symlinks(checked_run, "run_dir")
    checked_trust = _validate_path_input(trust_path, "C5_TEST_TRUST")
    _assert_strictly_outside(checked_trust, checked_run, "C5_TEST_TRUST")
    checked_wit = _validate_path_input(witness_dir, "C5_TEST_WITNESS_DIR")
    _assert_strictly_outside(checked_wit, checked_run, "C5_TEST_WITNESS_DIR")

    try:
        source = c5_reader.verify_vendored_pack(vendored_pack_dir)
    except OSError:
        raise BridgeError("io_error", "vendored_pack") from None
    if source["repo"] != EXPECTED_SOURCE_REPO:
        raise BridgeError(
            "invalid_contract_source", "source.repo"
        ) from None
    if source["path"] != EXPECTED_SOURCE_PATH:
        raise BridgeError(
            "invalid_contract_source", "source.path"
        ) from None
    if source["schema_version"] != c5_reader.SCHEMA_VERSION:
        raise BridgeError(
            "invalid_contract_source", "source.schema_version"
        ) from None

    trust_raw = _read_checked_regular_file(checked_trust, "C5_TEST_TRUST")
    trust_obj = _parse_strict_json_object(trust_raw, "trust")

    eff_now = now_ts if now_ts is not None else _utc_now_ts()
    eff_reader = (
        expected_reader_sha
        if expected_reader_sha is not None
        else current_man_git_head(repo_root)
    )
    expected_shas = {
        "def_sha": str(source["commit"]),
        "reader_sha": eff_reader,
    }
    valid_trust = c5_plan.validate_trust_lock(
        trust_obj, expected_shas=expected_shas, now_ts=eff_now
    )
    if valid_trust["allowed_scope"] != ALLOWED_OFFLINE_SCOPE:
        raise BridgeError(
            "invalid_allowed_scope", "trust.allowed_scope"
        ) from None
    if valid_trust["contract_version"] != source["schema_version"]:
        raise BridgeError(
            "invalid_contract_version", "trust.contract_version"
        ) from None
    if valid_trust["executor_repo"] != PILOT_EXECUTOR_REPO:
        raise BridgeError(
            "invalid_executor", "trust.executor_repo"
        ) from None

    run_fd = _open_dir(checked_run, "run_dir")
    try:
        run_entries = _list_dir_fd(run_fd, "run_dir")
        if "plan.json" in run_entries:
            raise BridgeError(
                "private_plan_in_exchange", "run_dir.plan.json"
            ) from None
        if set(run_entries) - _RUN_DIR_ALLOWED_FILES:
            raise BridgeError("unexpected_file", "run_dir") from None
        proj_bytes = _read_checked_file_at(
            run_fd, "projection.json", "projection.json"
        )
        bind_bytes = _read_checked_file_at(
            run_fd, "binding.json", "binding.json"
        )
        reg_bytes = _read_checked_file_at(
            run_fd, "registration.json", "registration.json"
        )
    finally:
        _safe_close(run_fd)

    private_tokens = _pilot_private_tokens()
    _scan_no_private_leaks(proj_bytes, private_tokens, "projection.json")
    _scan_no_private_leaks(bind_bytes, private_tokens, "binding.json")
    _scan_no_private_leaks(reg_bytes, private_tokens, "registration.json")

    projection, binding = c5_plan.verify_projection_against_trust(
        proj_bytes,
        bind_bytes,
        valid_trust,
        expected_shas=expected_shas,
        now_ts=eff_now,
    )
    _scan_no_private_leaks(
        audit_common.canonical_json_bytes(c5_plan.thaw_row(projection)),
        private_tokens,
        "projection.json",
    )
    _scan_no_private_leaks(
        audit_common.canonical_json_bytes(c5_plan.thaw_row(binding)),
        private_tokens,
        "binding.json",
    )

    registration = _parse_strict_json_object(reg_bytes, "registration")
    _scan_no_private_leaks(
        audit_common.canonical_json_bytes(registration),
        private_tokens,
        "registration.json",
    )

    try:
        pack = c5_reader.read_batch(
            checked_run / "batch", registration, projection["assigned_cells"]
        )
    except OSError:
        raise BridgeError("io_error", "batch") from None
    receipts = c5_reader.verify_receipts(pack)

    if pack.manifest["batch_revision"] != 1:
        raise BridgeError(
            "pilot_revision_mismatch", "manifest.batch_revision"
        ) from None

    if pack.manifest["producer_commit"] != valid_trust["producer_sha"]:
        raise BridgeError(
            "producer_commit_mismatch", "manifest.producer_commit"
        ) from None
    if pack.manifest["contract_manifest_sha256"] != source["manifest_sha256"]:
        raise BridgeError(
            "contract_manifest_mismatch", "manifest.contract_manifest_sha256"
        ) from None
    if pack.manifest["plan_digest"] != valid_trust["plan_digest"]:
        raise BridgeError(
            "plan_digest_mismatch", "manifest.plan_digest"
        ) from None
    if pack.manifest["projection_digest"] != valid_trust["projection_digest"]:
        raise BridgeError(
            "projection_digest_mismatch", "manifest.projection_digest"
        ) from None
    for fld in (
        "experiment_id",
        "batch_id",
        "observation_id",
        "executor_repo",
    ):
        if pack.manifest[fld] != valid_trust[fld]:
            raise BridgeError(
                "trust_manifest_mismatch", f"manifest.{fld}"
            ) from None
    if (
        pack.manifest["assigned_cell_set_digest"]
        != projection["assigned_cell_set_digest"]
    ):
        raise BridgeError(
            "assigned_cell_set_digest_mismatch",
            "manifest.assigned_cell_set_digest",
        ) from None

    _check_projection_vs_batch(projection, pack)
    witness_digests = _verify_witness(checked_wit, pack, private_tokens)
    transmitted_digests, received_digests = (
        _compute_batch_digests_and_scan_leaks(
            pack, registration, private_tokens
        )
    )
    succeeded_count, failed_count, real_eligible = _check_pilot_acceptance(
        pack, receipts
    )

    return {
        "schema_version": 1,
        "action": "verify",
        "experiment_id": str(pack.manifest["experiment_id"]),
        "batch_id": str(pack.manifest["batch_id"]),
        "observation_id": str(pack.manifest["observation_id"]),
        "plan_digest": str(pack.manifest["plan_digest"]),
        "projection_digest": str(pack.manifest["projection_digest"]),
        "assigned_cell_set_digest": str(
            pack.manifest["assigned_cell_set_digest"]
        ),
        "def_sha": str(source["commit"]),
        "producer_commit": str(pack.manifest["producer_commit"]),
        "reader_sha": eff_reader,
        "contract_manifest_sha256": str(source["manifest_sha256"]),
        "manifest_sha256": pack.raw_manifest_sha256,
        "witness_ref": str(pack.manifest["witness_ref"]),
        "witness_manifest_sha256": str(
            pack.manifest["witness_manifest_sha256"]
        ),
        "scenario_count": len(pack.scenarios),
        "succeeded_count": succeeded_count,
        "failed_count": failed_count,
        "run_count": len(pack.runs),
        "real_eligible": real_eligible,
        "observation_modes": sorted(
            {str(r["observation_mode"]) for r in pack.runs}
        ),
        "receipts_verified": True,
        "witness_verified": True,
        "transmitted_digests": transmitted_digests,
        "received_digests": received_digests,
        "exchange_digests": {
            "projection.json": audit_common.sha256_bytes(proj_bytes),
            "binding.json": audit_common.sha256_bytes(bind_bytes),
            "registration.json": audit_common.sha256_bytes(reg_bytes),
        },
        "witness_digests": witness_digests,
        "binding_observation_id": str(binding["observation_id"]),
    }


def _require_env_path(var_name: str) -> Path:
    val = os.environ.get(var_name)
    if val is None or not val.strip():
        raise BridgeError("missing_env", var_name) from None
    return _validate_path_input(val, var_name)


def _optional_env_path(var_name: str) -> Path | None:
    val = os.environ.get(var_name)
    if val is None or not val.strip():
        return None
    return _validate_path_input(val, var_name)


_FULL_ACTIONS = frozenset({"prepare-full", "register", "check-full", "mutate"})


def _run_full_action(
    action: str, raw_run_dir: str, raw_man_case: str
) -> dict[str, Any]:
    run_dir = _validate_path_input(raw_run_dir, "run_dir")
    man_case = _validate_path_input(raw_man_case, "man_case")
    full_mod = importlib.import_module("tests.c5_bridge_full")
    try:
        if action == "prepare-full":
            return dict(full_mod.prepare_full(run_dir, man_case))
        if action == "register":
            return dict(full_mod.register_full(run_dir, man_case))
        if action == "check-full":
            return dict(full_mod.check_full(run_dir, man_case))
        mut_mod = importlib.import_module("tests.c5_bridge_mutants")
        return dict(mut_mod.mutate_full(run_dir, man_case))
    except full_mod.FULL_BRIDGE_ERROR_TYPES as exc:
        raise BridgeError(exc.code, exc.path) from None


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Task 07 pilot & Task 28 full bridge actions."""
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if len(args) == 2 and args[0] in ("prepare", "verify"):
            action, raw_run_dir = args[0], args[1]
            run_dir = _validate_path_input(raw_run_dir, "run_dir")
            trust_path = _require_env_path("C5_TEST_TRUST")
            if action == "prepare":
                private_dir = _optional_env_path("C5_MAN_PRIVATE_DIR")
                result = prepare_run(
                    run_dir,
                    trust_path=trust_path,
                    private_dir=private_dir,
                )
            else:
                witness_dir = _require_env_path("C5_TEST_WITNESS_DIR")
                result = verify_run(
                    run_dir,
                    trust_path=trust_path,
                    witness_dir=witness_dir,
                )
        elif len(args) == 3 and args[0] in _FULL_ACTIONS:
            result = _run_full_action(args[0], args[1], args[2])
        else:
            raise BridgeError("invalid_arguments", "argv") from None
    except (
        BridgeError,
        c5_plan.PlanContractError,
        c5_reader.ReaderError,
    ) as exc:
        sys.stderr.write(f"{exc.code} at {exc.path}\n")
        return 2
    except OSError:
        sys.stderr.write("io_error at bridge\n")
        return 2

    sys.stdout.write(
        json.dumps(
            result,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
