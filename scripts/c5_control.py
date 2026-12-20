"""Manuscript independent C5 NL2SQL control authority, budget, & witness.

Strictly stdlib-only (plus ``scripts.audit_common``) so the module imports
cleanly under ``python -S`` without third-party or Bot dependencies.
Implements Manuscript's independent responsibility partition, external
non-copyable authority registry, local SQLite dual-budget workspace,
step-by-step dispatch gate, drift/pause handling, and separate egress
witness custodian per P2a design sections 4, 6.4, 7, and 11.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
import threading
from types import MappingProxyType
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common

Row = Mapping[str, Any]
Rows = tuple[Row, ...]

EXECUTOR_REPO = "manuscript"
CONTROL_PROTOCOL_VERSION = "m-nl2sql-control-v1"
PAUSE_PROTOCOL_VERSION = "c5-pause-v1"
PAUSE_SCHEMA_VERSION = 1
WITNESS_SCHEMA_VERSION = 1
WITNESS_KIND = "manuscript_control_witness"

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$", re.ASCII)
_SAFE_REASON_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$", re.ASCII)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$", re.ASCII)
_TS_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$",
    re.ASCII,
)
_FORBIDDEN_BOT_KEYS = frozenset(
    {
        "bot_run_id",
        "bot_pack",
        "bot_workspace",
        "pack_manifest_sha256",
        "contract_manifest_sha256",
    }
)
_FORBIDDEN_BLIND_KEYS = frozenset(
    {
        "allowed_changed_fields",
        "answer_key",
        "arm_a_id",
        "arm_b_id",
        "arm_label_private",
        "arm_labels",
        "arm_mapping",
        "blind_id",
        "blind_ids",
        "blind_key",
        "blind_map",
        "blind_mapping",
        "comparison_audit",
        "comparison_id",
        "comparison_ids",
        "comparison_reasons",
        "comparison_records",
        "comparisons",
        "correct_answer",
        "evaluation_labels",
        "evaluation_protocol",
        "expected_direction",
        "gold",
        "ground_truth",
        "judgments",
        "left_cell_id",
        "non_target_constraints",
        "pair_id",
        "pair_ids",
        "pairs",
        "partner_cell_id",
        "partner_cell_ids",
        "partner_cells",
        "partners",
        "peer_cell_id",
        "peer_cell_ids",
        "planned_cell_pairs",
        "private_tokens",
        "reviewers",
        "right_cell_id",
        "rubric",
        "scores",
        "standard_answer",
        "target_factor",
        "verdicts",
    }
)
_PAUSE_DIRECTIVE_KEYS = frozenset(
    {
        "schema_version",
        "pause_protocol_version",
        "directive_kind",
        "experiment_id",
        "plan_digest",
        "executor_repo",
        "decision_version",
        "pause_all",
        "paused_cells",
        "affected_batches",
        "dependency_ref",
        "scope_mode",
        "scope_summary",
        "scope_digest",
        "directive_digest",
    }
)
_RELEASE_DIRECTIVE_KEYS = frozenset(
    {
        "schema_version",
        "pause_protocol_version",
        "directive_kind",
        "experiment_id",
        "plan_digest",
        "executor_repo",
        "pause_decision_version",
        "decision_version",
        "resumable",
        "release_allowed",
        "pause_all",
        "released_cells",
        "still_paused_cells",
        "blocking_reasons",
        "missing_executors",
        "scope_digest",
        "directive_digest",
    }
)
_SCOPE_SUMMARY_KEYS = frozenset(
    {
        "scope_mode",
        "pause_all",
        "paused_cell_count",
        "total_paused_cell_count",
        "affected_batch_count",
        "reason_code",
    }
)
_ALLOWED_CONFIRMATIONS = frozenset(
    {"confirmed_sent", "proved_unsent", "send_unknown"}
)
_ALLOWED_OUTCOMES = frozenset(
    {"succeeded", "failed", "cancelled", "timed_out", "unknown", "unconfirmed"}
)


class ControlError(ValueError):
    """Sanitized control-plane failure carrying only safe code and path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


def _check_utf8_str(value: str, path: str) -> str:
    try:
        value.encode("utf-8", "strict")
    except UnicodeEncodeError:
        raise ControlError("invalid_string", path) from None
    return value


def freeze_value(value: Any) -> Any:
    """Recursively freeze mappings and sequences into immutable snapshots."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ControlError("invalid_float", "$") from None
        return value
    if isinstance(value, str):
        return _check_utf8_str(value, "$")
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ControlError("invalid_type", "$") from None
            _check_utf8_str(key, "$")
            frozen[key] = freeze_value(item)
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(freeze_value(item) for item in value)
    raise ControlError("invalid_type", "$") from None


def thaw_value(value: Any) -> Any:
    """Recursively convert frozen snapshots into plain dicts and lists."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        return _check_utf8_str(value, "$")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ControlError("invalid_float", "$") from None
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ControlError("invalid_type", "$") from None
            _check_utf8_str(k, "$")
            out[k] = thaw_value(v)
        return out
    if isinstance(value, (list, tuple)):
        return [thaw_value(item) for item in value]
    raise ControlError("invalid_type", "$") from None


def _req_id(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ControlError("invalid_id", path) from None
    return value


def _req_sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ControlError("invalid_sha256", path) from None
    return value


def _req_ts(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _TS_RE.fullmatch(value):
        raise ControlError("invalid_timestamp", path) from None
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError:
        raise ControlError("invalid_timestamp", path) from None
    return value


def _req_int(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ControlError("invalid_type", path) from None
    if value < minimum:
        raise ControlError("invalid_value", path) from None
    return value


def _req_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ControlError("invalid_type", path) from None
    return value


def _req_timeout(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ControlError("invalid_value", path) from None
    num = float(value)
    if not math.isfinite(num) or num <= 0.0:
        raise ControlError("invalid_value", path) from None
    return num


def _req_manuscript_executor(value: Any, path: str) -> str:
    if value != EXECUTOR_REPO:
        raise ControlError("invalid_executor", path) from None
    return EXECUTOR_REPO


def _sanitize_error_reason(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        if _SAFE_REASON_RE.fullmatch(cleaned):
            return cleaned
    return "upstream_error"


def _reject_forbidden_bot_keys(value: Any, path: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str):
                low = key.lower()
                if low.startswith("bot_") or low in _FORBIDDEN_BOT_KEYS:
                    raise ControlError("forbidden_bot_field", path) from None
            _reject_forbidden_bot_keys(item, path)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_forbidden_bot_keys(item, path)


def _reject_forbidden_blind_keys(value: Any, path: str) -> None:
    stack: list[Any] = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, Mapping):
            for key, item in node.items():
                if not isinstance(key, str):
                    raise ControlError("invalid_type", path) from None
                _check_utf8_str(key, path)
                if key.lower() in _FORBIDDEN_BLIND_KEYS:
                    raise ControlError(
                        "forbidden_blind_field", path
                    ) from None
                stack.append(item)
        elif isinstance(node, (list, tuple)):
            stack.extend(node)
        elif isinstance(node, str):
            _check_utf8_str(node, path)


def _validate_blind_directive_common(
    directive: Any,
    required_keys: frozenset[str],
    expected_kind: str,
    path: str,
) -> dict[str, Any]:
    _reject_forbidden_blind_keys(directive, path)
    if not isinstance(directive, Mapping) or not all(
        isinstance(k, str) for k in directive
    ):
        raise ControlError("invalid_type", path) from None
    keys = set(directive)
    if keys - required_keys:
        raise ControlError("unexpected_field", path) from None
    missing = sorted(required_keys - keys)
    if missing:
        raise ControlError("missing_field", f"{path}.{missing[0]}") from None

    ver = _req_int(directive["schema_version"], f"{path}.schema_version")
    if ver != PAUSE_SCHEMA_VERSION:
        raise ControlError(
            "invalid_schema_version", f"{path}.schema_version"
        ) from None
    if directive["pause_protocol_version"] != PAUSE_PROTOCOL_VERSION:
        raise ControlError(
            "invalid_protocol_version", f"{path}.pause_protocol_version"
        ) from None
    if directive["directive_kind"] != expected_kind:
        raise ControlError(
            "invalid_directive_kind", f"{path}.directive_kind"
        ) from None

    supplied_digest = _req_sha256(
        directive["directive_digest"], f"{path}.directive_digest"
    )
    body = {
        k: thaw_value(v)
        for k, v in directive.items()
        if k != "directive_digest"
    }
    try:
        expected_digest = audit_common.canonical_json_digest(body)
    except (TypeError, ValueError, UnicodeEncodeError):
        raise ControlError("invalid_string", path) from None
    if supplied_digest != expected_digest:
        raise ControlError(
            "directive_digest_mismatch", f"{path}.directive_digest"
        ) from None
    return body


def _validate_scope_summary(
    summary: Any,
    *,
    scope_mode: str,
    pause_all: bool,
    paused_cell_count: int,
    affected_batch_count: int,
) -> None:
    if not isinstance(summary, Mapping) or not all(
        isinstance(k, str) for k in summary
    ):
        raise ControlError("invalid_type", "pause.scope_summary") from None
    keys = set(summary)
    if keys - _SCOPE_SUMMARY_KEYS:
        raise ControlError(
            "unexpected_field", "pause.scope_summary"
        ) from None
    missing = sorted(_SCOPE_SUMMARY_KEYS - keys)
    if missing:
        raise ControlError(
            "missing_field", f"pause.scope_summary.{missing[0]}"
        ) from None
    if summary["scope_mode"] != scope_mode:
        raise ControlError(
            "invalid_value", "pause.scope_summary.scope_mode"
        ) from None
    s_pall = _req_bool(summary["pause_all"], "pause.scope_summary.pause_all")
    if s_pall != pause_all:
        raise ControlError(
            "invalid_value", "pause.scope_summary.pause_all"
        ) from None
    s_pcount = _req_int(
        summary["paused_cell_count"],
        "pause.scope_summary.paused_cell_count",
        minimum=0,
    )
    if s_pcount != paused_cell_count:
        raise ControlError(
            "invalid_value", "pause.scope_summary.paused_cell_count"
        ) from None
    s_tcount = _req_int(
        summary["total_paused_cell_count"],
        "pause.scope_summary.total_paused_cell_count",
        minimum=0,
    )
    if s_tcount < paused_cell_count:
        raise ControlError(
            "invalid_value", "pause.scope_summary.total_paused_cell_count"
        ) from None
    s_bcount = _req_int(
        summary["affected_batch_count"],
        "pause.scope_summary.affected_batch_count",
        minimum=0,
    )
    if s_bcount != affected_batch_count:
        raise ControlError(
            "invalid_value", "pause.scope_summary.affected_batch_count"
        ) from None
    _req_id(summary["reason_code"], "pause.scope_summary.reason_code")


def _req_id_seq(value: Any, path: str) -> list[str]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, Sequence
    ):
        raise ControlError("invalid_type", path) from None
    return sorted({_req_id(item, path) for item in value})


def _acquire_lock(lock: threading.RLock, timeout: float, path: str) -> None:
    if not lock.acquire(timeout=timeout):
        raise ControlError("lock_timeout", path) from None


def _ensure_safe_local_file_path(path: Path, path_label: str) -> Path:
    try:
        audit_common.reject_symlink_components(path)
    except (OSError, ValueError):
        raise ControlError("unsafe_path", path_label) from None
    lexical = audit_common.lexical_absolute(path)
    if not lexical.name:
        raise ControlError("unsafe_path", path_label) from None
    return lexical


def ensure_fresh_dir(dest: Path, path_label: str) -> Path:
    """Validate and create a fresh empty non-symlink directory."""
    try:
        audit_common.reject_symlink_components(dest)
    except (OSError, ValueError):
        raise ControlError("unsafe_path", path_label) from None
    lexical = audit_common.lexical_absolute(dest)
    try:
        st = lexical.lstat()
    except FileNotFoundError:
        st = None
    except OSError:
        raise ControlError("unsafe_path", path_label) from None
    if st is not None:
        if not stat.S_ISDIR(st.st_mode):
            raise ControlError("destination_not_dir", path_label) from None
        try:
            has_entries = any(lexical.iterdir())
        except OSError:
            raise ControlError("unsafe_path", path_label) from None
        if has_entries:
            raise ControlError("destination_not_empty", path_label) from None
    else:
        try:
            lexical.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise ControlError("write_failed", path_label) from None
    return lexical


def write_new_regular(path: Path, data: bytes) -> None:
    """Atomically create a new 0600 non-symlink regular file."""
    safe_path = _ensure_safe_local_file_path(path, "output")
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd: int | None = None
    try:
        fd = os.open(os.fspath(safe_path), flags, 0o600)
        view = memoryview(data)
        total = 0
        while total < len(view):
            written = os.write(fd, view[total:])
            if written <= 0:
                raise ControlError("write_failed", "output") from None
            total += written
        os.fsync(fd)
    except ControlError:
        raise
    except OSError:
        raise ControlError("write_failed", "output") from None
    finally:
        if fd is not None:
            os.close(fd)


class ControlAuthorityRegistry:
    """External non-copyable authority registry for Manuscript partitions.

    Tracks the sole active holder per ``(experiment_id, "manuscript")``
    partition bound to a non-transferable ``process_identity``, plus
    monotonic blind pause directives. Copying a workspace database snapshot
    never copies or transfers authority held in this external registry.
    """

    def __init__(self, *, lock_timeout_seconds: float = 5.0) -> None:
        self._timeout = _req_timeout(lock_timeout_seconds, "lock_timeout")
        self._lock = threading.RLock()
        self._reachable = True
        self._holders: dict[tuple[str, str], dict[str, Any]] = {}
        self._pauses: dict[tuple[str, str], dict[str, Any]] = {}

    def set_reachable(self, reachable: bool) -> None:
        """Toggle reachability (fail-closed pause when unreachable)."""
        val = _req_bool(reachable, "authority.reachable")
        _acquire_lock(self._lock, self._timeout, "authority")
        try:
            self._reachable = val
        finally:
            self._lock.release()

    def _require_reachable(self) -> None:
        if not self._reachable:
            raise ControlError("authority_unreachable", "authority") from None

    def register_holder(
        self,
        *,
        experiment_id: str,
        holder_ref: str,
        process_identity: str,
        executor_repo: str = EXECUTOR_REPO,
        generation: int = 1,
    ) -> Row:
        exp_id = _req_id(experiment_id, "authority.experiment_id")
        exec_repo = _req_manuscript_executor(
            executor_repo, "authority.executor_repo"
        )
        h_ref = _req_id(holder_ref, "authority.holder_ref")
        proc_id = _req_id(process_identity, "authority.process_identity")
        gen = _req_int(generation, "authority.generation", minimum=1)

        _acquire_lock(self._lock, self._timeout, "authority")
        try:
            self._require_reachable()
            key = (exp_id, exec_repo)
            existing = self._holders.get(key)
            if existing is not None:
                if existing["state"] == "active":
                    raise ControlError(
                        "active_holder_exists", "authority"
                    ) from None
                if gen <= existing["generation"]:
                    raise ControlError(
                        "stale_authority_generation", "authority.generation"
                    ) from None
            entry = {
                "experiment_id": exp_id,
                "executor_repo": exec_repo,
                "generation": gen,
                "holder_ref": h_ref,
                "process_identity": proc_id,
                "state": "active",
            }
            self._holders[key] = entry
            return freeze_value(entry)
        finally:
            self._lock.release()

    def freeze_holder(
        self,
        *,
        experiment_id: str,
        executor_repo: str = EXECUTOR_REPO,
        generation: int | None = None,
    ) -> Row:
        exp_id = _req_id(experiment_id, "authority.experiment_id")
        exec_repo = _req_manuscript_executor(
            executor_repo, "authority.executor_repo"
        )
        _acquire_lock(self._lock, self._timeout, "authority")
        try:
            self._require_reachable()
            entry = self._holders.get((exp_id, exec_repo))
            if entry is None:
                raise ControlError(
                    "unregistered_holder", "authority"
                ) from None
            if generation is not None:
                gen = _req_int(generation, "authority.generation", minimum=1)
                if entry["generation"] != gen:
                    raise ControlError(
                        "stale_authority_generation", "authority.generation"
                    ) from None
            if entry["state"] != "active":
                raise ControlError(
                    "holder_not_active", "authority.state"
                ) from None
            entry["state"] = "frozen"
            return freeze_value(entry)
        finally:
            self._lock.release()

    def revoke_holder(
        self,
        *,
        experiment_id: str,
        executor_repo: str = EXECUTOR_REPO,
        generation: int | None = None,
    ) -> Row:
        exp_id = _req_id(experiment_id, "authority.experiment_id")
        exec_repo = _req_manuscript_executor(
            executor_repo, "authority.executor_repo"
        )
        _acquire_lock(self._lock, self._timeout, "authority")
        try:
            self._require_reachable()
            entry = self._holders.get((exp_id, exec_repo))
            if entry is None:
                raise ControlError(
                    "unregistered_holder", "authority"
                ) from None
            if generation is not None:
                gen = _req_int(generation, "authority.generation", minimum=1)
                if entry["generation"] != gen:
                    raise ControlError(
                        "stale_authority_generation", "authority.generation"
                    ) from None
            entry["state"] = "revoked"
            return freeze_value(entry)
        finally:
            self._lock.release()

    def handover(
        self,
        *,
        experiment_id: str,
        from_generation: int,
        new_holder_ref: str,
        new_process_identity: str,
        pending_dispatches: int,
        executor_repo: str = EXECUTOR_REPO,
    ) -> Row:
        exp_id = _req_id(experiment_id, "authority.experiment_id")
        exec_repo = _req_manuscript_executor(
            executor_repo, "authority.executor_repo"
        )
        from_gen = _req_int(
            from_generation, "authority.from_generation", minimum=1
        )
        h_ref = _req_id(new_holder_ref, "authority.new_holder_ref")
        proc_id = _req_id(
            new_process_identity, "authority.new_process_identity"
        )
        pending = _req_int(
            pending_dispatches, "authority.pending_dispatches", minimum=0
        )
        if pending > 0:
            raise ControlError(
                "pending_dispatches_unresolved", "authority.pending_dispatches"
            ) from None

        _acquire_lock(self._lock, self._timeout, "authority")
        try:
            self._require_reachable()
            key = (exp_id, exec_repo)
            entry = self._holders.get(key)
            if entry is None:
                raise ControlError(
                    "unregistered_holder", "authority"
                ) from None
            if entry["generation"] != from_gen:
                raise ControlError(
                    "stale_authority_generation", "authority.from_generation"
                ) from None
            if entry["state"] != "frozen":
                raise ControlError(
                    "holder_not_frozen", "authority.state"
                ) from None
            new_entry = {
                "experiment_id": exp_id,
                "executor_repo": exec_repo,
                "generation": from_gen + 1,
                "holder_ref": h_ref,
                "process_identity": proc_id,
                "state": "active",
            }
            self._holders[key] = new_entry
            return freeze_value(new_entry)
        finally:
            self._lock.release()

    def emergency_takeover(
        self,
        *,
        experiment_id: str,
        from_generation: int,
        new_holder_ref: str,
        new_process_identity: str,
        human_approval_ref: str | None,
        isolation_proof: Row | None,
        pending_dispatches: int,
        executor_repo: str = EXECUTOR_REPO,
    ) -> Row:
        exp_id = _req_id(experiment_id, "authority.experiment_id")
        exec_repo = _req_manuscript_executor(
            executor_repo, "authority.executor_repo"
        )
        from_gen = _req_int(
            from_generation, "authority.from_generation", minimum=1
        )
        h_ref = _req_id(new_holder_ref, "authority.new_holder_ref")
        proc_id = _req_id(
            new_process_identity, "authority.new_process_identity"
        )
        if not isinstance(human_approval_ref, str) or not _ID_RE.fullmatch(
            human_approval_ref
        ):
            raise ControlError(
                "human_approval_required", "authority.human_approval_ref"
            ) from None
        if not isinstance(isolation_proof, Mapping):
            raise ControlError(
                "isolation_proof_required", "authority.isolation_proof"
            ) from None
        if isolation_proof.get("isolated") is not True:
            raise ControlError(
                "isolation_proof_required",
                "authority.isolation_proof.isolated",
            ) from None
        _req_id(
            isolation_proof.get("proof_ref"),
            "authority.isolation_proof.proof_ref",
        )
        _req_sha256(
            isolation_proof.get("proof_digest"),
            "authority.isolation_proof.proof_digest",
        )
        pending = _req_int(
            pending_dispatches, "authority.pending_dispatches", minimum=0
        )
        if pending > 0:
            raise ControlError(
                "pending_dispatches_unresolved", "authority.pending_dispatches"
            ) from None

        _acquire_lock(self._lock, self._timeout, "authority")
        try:
            self._require_reachable()
            key = (exp_id, exec_repo)
            entry = self._holders.get(key)
            if entry is None:
                raise ControlError(
                    "unregistered_holder", "authority"
                ) from None
            if entry["generation"] != from_gen:
                raise ControlError(
                    "stale_authority_generation", "authority.from_generation"
                ) from None
            new_entry = {
                "experiment_id": exp_id,
                "executor_repo": exec_repo,
                "generation": from_gen + 1,
                "holder_ref": h_ref,
                "process_identity": proc_id,
                "state": "active",
            }
            self._holders[key] = new_entry
            return freeze_value(new_entry)
        finally:
            self._lock.release()

    def apply_pause_directive(
        self,
        directive: Row | None = None,
        *,
        experiment_id: str | None = None,
        decision_version: int | None = None,
        cell_ids: Sequence[str] = (),
        pause_all: bool = False,
        scope_digest: str | None = None,
        executor_repo: str = EXECUTOR_REPO,
    ) -> Row:
        plan_digest: str | None = None
        full_halt = False
        if directive is not None:
            if (
                experiment_id is not None
                or decision_version is not None
                or cell_ids
                or pause_all
                or scope_digest is not None
                or executor_repo != EXECUTOR_REPO
            ):
                raise ControlError("invalid_argument", "pause") from None
            parsed = _validate_blind_directive_common(
                directive, _PAUSE_DIRECTIVE_KEYS, "pause", "pause"
            )
            exp_id = _req_id(parsed["experiment_id"], "pause.experiment_id")
            exec_repo = _req_manuscript_executor(
                parsed["executor_repo"], "pause.executor_repo"
            )
            plan_digest = _req_sha256(
                parsed["plan_digest"], "pause.plan_digest"
            )
            dec_ver = _req_int(
                parsed["decision_version"], "pause.decision_version", minimum=1
            )
            p_all = _req_bool(parsed["pause_all"], "pause.pause_all")
            clean_cells = _req_id_seq(
                parsed["paused_cells"], "pause.paused_cells"
            )
            clean_batches = _req_id_seq(
                parsed["affected_batches"], "pause.affected_batches"
            )
            if parsed["dependency_ref"] is not None:
                _req_id(parsed["dependency_ref"], "pause.dependency_ref")
            scope_mode = parsed["scope_mode"]
            if scope_mode not in {
                "comparison_closure",
                "shared_dependency_batches",
                "full_experiment",
            }:
                raise ControlError(
                    "invalid_scope_mode", "pause.scope_mode"
                ) from None
            if p_all != (scope_mode == "full_experiment"):
                raise ControlError(
                    "invalid_pause_scope_state", "pause.pause_all"
                ) from None
            _validate_scope_summary(
                parsed["scope_summary"],
                scope_mode=scope_mode,
                pause_all=p_all,
                paused_cell_count=len(clean_cells),
                affected_batch_count=len(clean_batches),
            )
            clean_scope = _req_sha256(
                parsed["scope_digest"], "pause.scope_digest"
            )
            full_halt = scope_mode == "full_experiment"
        else:
            exp_id = _req_id(experiment_id, "pause.experiment_id")
            exec_repo = _req_manuscript_executor(
                executor_repo, "pause.executor_repo"
            )
            dec_ver = _req_int(
                decision_version, "pause.decision_version", minimum=1
            )
            p_all = _req_bool(pause_all, "pause.pause_all")
            clean_cells = _req_id_seq(cell_ids, "pause.cell_ids")
            clean_scope = (
                _req_sha256(scope_digest, "pause.scope_digest")
                if scope_digest is not None
                else None
            )

        _acquire_lock(self._lock, self._timeout, "authority")
        try:
            self._require_reachable()
            key = (exp_id, exec_repo)
            state = self._pauses.get(key)
            if state is not None and dec_ver <= state["decision_version"]:
                raise ControlError(
                    "stale_pause_decision", "pause.decision_version"
                ) from None
            prev_plan = (
                state.get("plan_digest") if state is not None else None
            )
            if (
                plan_digest is not None
                and prev_plan is not None
                and plan_digest != prev_plan
            ):
                raise ControlError(
                    "plan_digest_mismatch", "pause.plan_digest"
                ) from None
            next_plan = plan_digest if plan_digest is not None else prev_plan
            prev_full = (
                bool(state.get("full_experiment_halted", False))
                if state is not None
                else False
            )
            merged = set(state["paused_cells"]) if state is not None else set()
            merged.update(clean_cells)
            next_state = {
                "experiment_id": exp_id,
                "executor_repo": exec_repo,
                "decision_version": dec_ver,
                "pause_all": p_all
                or (bool(state["pause_all"]) if state is not None else False),
                "full_experiment_halted": full_halt or prev_full,
                "paused_cells": sorted(merged),
                "plan_digest": next_plan,
                "scope_digest": clean_scope,
            }
            self._pauses[key] = next_state
            return freeze_value(next_state)
        finally:
            self._lock.release()

    def apply_release_directive(self, directive: Row) -> Row:
        """Apply a strictly blind monotonic release directive from M."""
        parsed = _validate_blind_directive_common(
            directive, _RELEASE_DIRECTIVE_KEYS, "release", "release"
        )
        exp_id = _req_id(parsed["experiment_id"], "release.experiment_id")
        exec_repo = _req_manuscript_executor(
            parsed["executor_repo"], "release.executor_repo"
        )
        plan_digest = _req_sha256(
            parsed["plan_digest"], "release.plan_digest"
        )
        pause_ver = _req_int(
            parsed["pause_decision_version"],
            "release.pause_decision_version",
            minimum=1,
        )
        dec_ver = _req_int(
            parsed["decision_version"], "release.decision_version", minimum=1
        )
        resumable = _req_bool(parsed["resumable"], "release.resumable")
        release_allowed = _req_bool(
            parsed["release_allowed"], "release.release_allowed"
        )
        p_all = _req_bool(parsed["pause_all"], "release.pause_all")
        released = _req_id_seq(
            parsed["released_cells"], "release.released_cells"
        )
        still_paused = _req_id_seq(
            parsed["still_paused_cells"], "release.still_paused_cells"
        )
        blocking = _req_id_seq(
            parsed["blocking_reasons"], "release.blocking_reasons"
        )
        missing_execs = _req_id_seq(
            parsed["missing_executors"], "release.missing_executors"
        )
        scope_digest = _req_sha256(
            parsed["scope_digest"], "release.scope_digest"
        )

        if not resumable or not release_allowed:
            raise ControlError("release_not_allowed", "release") from None
        if blocking:
            raise ControlError(
                "release_not_allowed", "release.blocking_reasons"
            ) from None
        if missing_execs:
            raise ControlError(
                "release_not_allowed", "release.missing_executors"
            ) from None
        if p_all:
            raise ControlError(
                "release_not_allowed", "release.pause_all"
            ) from None
        if not released:
            raise ControlError(
                "empty_release_scope", "release.released_cells"
            ) from None
        if dec_ver <= pause_ver:
            raise ControlError(
                "stale_pause_decision", "release.decision_version"
            ) from None
        if set(released) & set(still_paused):
            raise ControlError("release_scope_conflict", "release") from None

        _acquire_lock(self._lock, self._timeout, "authority")
        try:
            self._require_reachable()
            key = (exp_id, exec_repo)
            state = self._pauses.get(key)
            if state is None:
                raise ControlError("no_active_pause", "release") from None
            if state.get("full_experiment_halted"):
                raise ControlError(
                    "full_experiment_halted", "release"
                ) from None
            if dec_ver <= state["decision_version"]:
                raise ControlError(
                    "stale_pause_decision", "release.decision_version"
                ) from None
            if pause_ver != state["decision_version"]:
                raise ControlError(
                    "stale_pause_decision", "release.pause_decision_version"
                ) from None
            if (
                state["scope_digest"] is None
                or state["scope_digest"] != scope_digest
            ):
                raise ControlError(
                    "scope_digest_mismatch", "release.scope_digest"
                ) from None
            if (
                state.get("plan_digest") is None
                or state.get("plan_digest") != plan_digest
            ):
                raise ControlError(
                    "plan_digest_mismatch", "release.plan_digest"
                ) from None
            if set(released) & set(state["paused_cells"]):
                raise ControlError(
                    "release_paused_cell_forbidden", "release.released_cells"
                ) from None
            remaining = sorted(set(state["paused_cells"]) | set(still_paused))
            next_state = {
                "experiment_id": exp_id,
                "executor_repo": exec_repo,
                "decision_version": dec_ver,
                "pause_all": False,
                "full_experiment_halted": False,
                "paused_cells": remaining,
                "plan_digest": plan_digest,
                "scope_digest": scope_digest,
            }
            self._pauses[key] = next_state
            return freeze_value(next_state)
        finally:
            self._lock.release()

    def pause_state(
        self,
        experiment_id: str,
        executor_repo: str = EXECUTOR_REPO,
    ) -> Row | None:
        exp_id = _req_id(experiment_id, "pause.experiment_id")
        exec_repo = _req_manuscript_executor(
            executor_repo, "pause.executor_repo"
        )
        _acquire_lock(self._lock, self._timeout, "authority")
        try:
            self._require_reachable()
            state = self._pauses.get((exp_id, exec_repo))
            return None if state is None else freeze_value(state)
        finally:
            self._lock.release()

    def release_pause_directive(
        self,
        *,
        experiment_id: str,
        decision_version: int,
        cell_ids: Sequence[str] = (),
        release_all: bool = False,
        executor_repo: str = EXECUTOR_REPO,
    ) -> Row:
        exp_id = _req_id(experiment_id, "pause.experiment_id")
        exec_repo = _req_manuscript_executor(
            executor_repo, "pause.executor_repo"
        )
        dec_ver = _req_int(
            decision_version, "pause.decision_version", minimum=1
        )
        r_all = _req_bool(release_all, "pause.release_all")
        if isinstance(cell_ids, (str, bytes)) or not isinstance(
            cell_ids, Sequence
        ):
            raise ControlError("invalid_type", "pause.cell_ids") from None
        release_set = {_req_id(c, "pause.cell_ids") for c in cell_ids}

        _acquire_lock(self._lock, self._timeout, "authority")
        try:
            self._require_reachable()
            key = (exp_id, exec_repo)
            state = self._pauses.get(key)
            if state is None or dec_ver <= state["decision_version"]:
                raise ControlError(
                    "stale_pause_decision", "pause.decision_version"
                ) from None
            if state.get("full_experiment_halted"):
                raise ControlError("full_experiment_halted", "pause") from None
            remaining = (
                []
                if r_all
                else sorted(set(state["paused_cells"]) - release_set)
            )
            next_state = {
                "experiment_id": exp_id,
                "executor_repo": exec_repo,
                "decision_version": dec_ver,
                "pause_all": False if r_all else state["pause_all"],
                "full_experiment_halted": False,
                "paused_cells": remaining,
                "plan_digest": state.get("plan_digest"),
                "scope_digest": state["scope_digest"],
            }
            self._pauses[key] = next_state
            return freeze_value(next_state)
        finally:
            self._lock.release()

    def is_paused(
        self,
        experiment_id: str,
        cell_id: str,
        executor_repo: str = EXECUTOR_REPO,
    ) -> bool:
        _acquire_lock(self._lock, self._timeout, "authority")
        try:
            self._require_reachable()
            state = self._pauses.get((experiment_id, executor_repo))
            if state is None:
                return False
            return bool(state["pause_all"]) or cell_id in state["paused_cells"]
        finally:
            self._lock.release()

    def lookup(
        self,
        experiment_id: str,
        executor_repo: str = EXECUTOR_REPO,
    ) -> Row | None:
        _acquire_lock(self._lock, self._timeout, "authority")
        try:
            self._require_reachable()
            entry = self._holders.get((experiment_id, executor_repo))
            return None if entry is None else freeze_value(entry)
        finally:
            self._lock.release()


def verify_holder(
    registry: ControlAuthorityRegistry,
    grant: Row,
    scope: Row,
) -> Row:
    """Verify unique active external authority for a Manuscript partition."""
    if not isinstance(registry, ControlAuthorityRegistry):
        raise ControlError("authority_unreachable", "authority") from None
    if not isinstance(grant, Mapping):
        raise ControlError("invalid_type", "grant") from None
    if not isinstance(scope, Mapping):
        raise ControlError("invalid_type", "scope") from None

    exp_id = _req_id(grant.get("experiment_id"), "grant.experiment_id")
    exec_repo = _req_manuscript_executor(
        grant.get("executor_repo"), "grant.executor_repo"
    )
    gen = _req_int(grant.get("generation"), "grant.generation", minimum=1)
    h_ref = _req_id(grant.get("holder_ref"), "grant.holder_ref")
    proc_id = _req_id(grant.get("process_identity"), "grant.process_identity")

    scope_exp = _req_id(scope.get("experiment_id"), "scope.experiment_id")
    scope_exec = _req_manuscript_executor(
        scope.get("executor_repo"), "scope.executor_repo"
    )
    if exp_id != scope_exp or exec_repo != scope_exec:
        raise ControlError("scope_mismatch", "scope") from None

    active = registry.lookup(exp_id, exec_repo)
    if active is None:
        raise ControlError("unregistered_holder", "authority") from None
    if gen < active["generation"]:
        raise ControlError(
            "stale_authority_generation", "grant.generation"
        ) from None
    if gen > active["generation"]:
        raise ControlError(
            "authority_generation_mismatch", "grant.generation"
        ) from None
    if active["state"] != "active":
        raise ControlError("holder_not_active", "authority.state") from None
    if (
        active["holder_ref"] != h_ref
        or active["process_identity"] != proc_id
    ):
        raise ControlError("holder_mismatch", "authority") from None
    return active


class ControlWorkspace:
    """Isolated local SQLite workspace and dual-budget ledger for M."""

    def __init__(
        self,
        db_path: Path,
        *,
        experiment_id: str,
        batch_id: str,
        observation_id: str,
        plan_digest: str,
        authority_registry: ControlAuthorityRegistry,
        grant: Row,
        expected_service_version: str | None = None,
        expected_data_snapshot_version: str | None = None,
        cutoff_ts: str | None = None,
        lock_timeout_seconds: float = 5.0,
    ) -> None:
        self._timeout = _req_timeout(lock_timeout_seconds, "lock_timeout")
        self._exp_id = _req_id(experiment_id, "workspace.experiment_id")
        self._batch_id = _req_id(batch_id, "workspace.batch_id")
        self._obs_id = _req_id(observation_id, "workspace.observation_id")
        self._plan_digest = _req_sha256(plan_digest, "workspace.plan_digest")
        self._registry = authority_registry
        self._grant = freeze_value(grant)
        if expected_service_version is not None and (
            not isinstance(expected_service_version, str)
            or not expected_service_version.strip()
        ):
            raise ControlError(
                "invalid_value", "workspace.expected_service_version"
            ) from None
        if expected_data_snapshot_version is not None and (
            not isinstance(expected_data_snapshot_version, str)
            or not expected_data_snapshot_version.strip()
        ):
            raise ControlError(
                "invalid_value", "workspace.expected_data_snapshot_version"
            ) from None
        self._expected_service_version = (
            expected_service_version.strip()
            if expected_service_version is not None
            else None
        )
        self._expected_snapshot_version = (
            expected_data_snapshot_version.strip()
            if expected_data_snapshot_version is not None
            else None
        )
        self._cutoff_ts = (
            _req_ts(cutoff_ts, "workspace.cutoff_ts")
            if cutoff_ts is not None
            else None
        )
        self._lock = threading.RLock()
        self._closed = True

        verify_holder(
            self._registry,
            self._grant,
            {"experiment_id": self._exp_id, "executor_repo": EXECUTOR_REPO},
        )

        safe_path = _ensure_safe_local_file_path(
            Path(db_path), "workspace.db_path"
        )
        try:
            safe_path.parent.mkdir(parents=True, exist_ok=True)
            self._db_path = safe_path
            self._conn = sqlite3.connect(
                str(safe_path),
                timeout=self._timeout,
                isolation_level=None,
                check_same_thread=False,
            )
            self._conn.row_factory = sqlite3.Row
            self._closed = False
            self._init_schema()
        except ControlError:
            if not self._closed:
                self.close()
            raise
        except (OSError, sqlite3.Error):
            if not self._closed:
                self.close()
            raise ControlError("workspace_io_error", "workspace") from None

    def _init_schema(self) -> None:
        busy_ms = max(100, int(self._timeout * 1000))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute(f"PRAGMA busy_timeout={busy_ms}")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS workspace_meta (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                experiment_id TEXT NOT NULL,
                executor_repo TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                observation_id TEXT NOT NULL,
                plan_digest TEXT NOT NULL,
                sealed INTEGER NOT NULL DEFAULT 0,
                cutoff_ts TEXT
            );
            CREATE TABLE IF NOT EXISTS cells (
                cell_id TEXT PRIMARY KEY,
                scenario_id TEXT NOT NULL,
                question_id TEXT NOT NULL,
                replicate_id TEXT NOT NULL,
                arm_id TEXT NOT NULL,
                input_variant TEXT NOT NULL,
                turn_tool_cap INTEGER NOT NULL,
                scenario_tool_cap INTEGER NOT NULL,
                max_turns INTEGER NOT NULL,
                progress_state TEXT NOT NULL DEFAULT 'not_run',
                terminal_status TEXT,
                stop_or_unrun_reason TEXT,
                paused_flag INTEGER NOT NULL DEFAULT 0,
                drift_reason TEXT
            );
            CREATE TABLE IF NOT EXISTS dispatches (
                dispatch_id TEXT PRIMARY KEY,
                cell_id TEXT NOT NULL REFERENCES cells(cell_id),
                turn_id TEXT NOT NULL,
                turn_seq INTEGER NOT NULL,
                run_id TEXT NOT NULL,
                call_id TEXT NOT NULL,
                attempt_no INTEGER NOT NULL,
                call_category TEXT NOT NULL,
                counts_against_tool_budget INTEGER NOT NULL,
                authority_generation INTEGER NOT NULL,
                status TEXT NOT NULL,
                outcome TEXT NOT NULL,
                charged INTEGER NOT NULL,
                pending INTEGER NOT NULL,
                error_reason TEXT,
                created_ts TEXT NOT NULL,
                settled_ts TEXT,
                UNIQUE(cell_id, run_id, call_id, attempt_no)
            );
            CREATE TABLE IF NOT EXISTS auth_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cell_id TEXT NOT NULL,
                run_id TEXT,
                outcome TEXT NOT NULL,
                ts TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS checkpoints (
                checkpoint_id TEXT PRIMARY KEY,
                cell_id TEXT NOT NULL REFERENCES cells(cell_id),
                run_id TEXT NOT NULL,
                output_version TEXT NOT NULL,
                material_digest TEXT NOT NULL,
                created_ts TEXT NOT NULL
            );
            """
        )
        cur = self._conn.execute(
            "SELECT experiment_id, executor_repo, batch_id, observation_id, "
            "plan_digest FROM workspace_meta WHERE id = 1"
        )
        row = cur.fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO workspace_meta (id, experiment_id, "
                "executor_repo, batch_id, observation_id, plan_digest, "
                "sealed, cutoff_ts) VALUES (1, ?, ?, ?, ?, ?, 0, ?)",
                (
                    self._exp_id,
                    EXECUTOR_REPO,
                    self._batch_id,
                    self._obs_id,
                    self._plan_digest,
                    self._cutoff_ts,
                ),
            )
        elif (
            row["experiment_id"] != self._exp_id
            or row["executor_repo"] != EXECUTOR_REPO
            or row["batch_id"] != self._batch_id
            or row["observation_id"] != self._obs_id
            or row["plan_digest"] != self._plan_digest
        ):
            self.close()
            raise ControlError(
                "workspace_plan_mismatch", "workspace"
            ) from None

    @property
    def experiment_id(self) -> str:
        return self._exp_id

    @property
    def batch_id(self) -> str:
        return self._batch_id

    @property
    def observation_id(self) -> str:
        return self._obs_id

    @property
    def expected_service_version(self) -> str | None:
        return self._expected_service_version

    @property
    def expected_data_snapshot_version(self) -> str | None:
        return self._expected_snapshot_version

    def _require_open(self) -> None:
        if self._closed:
            raise ControlError("workspace_closed", "workspace") from None

    def _verify_active_holder(self) -> Row:
        self._require_open()
        return verify_holder(
            self._registry,
            self._grant,
            {"experiment_id": self._exp_id, "executor_repo": EXECUTOR_REPO},
        )

    def _begin_immediate(self) -> None:
        self._require_open()
        try:
            self._conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError:
            raise ControlError("workspace_lock_timeout", "workspace") from None
        except sqlite3.Error:
            raise ControlError("workspace_io_error", "workspace") from None

    def _safe_rollback(self) -> None:
        try:
            if not self._closed and self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def register_cell(self, cell: Row) -> None:
        if not isinstance(cell, Mapping):
            raise ControlError("invalid_type", "cell") from None
        _reject_forbidden_bot_keys(cell, "cell")
        exp_id = _req_id(cell.get("experiment_id"), "cell.experiment_id")
        if exp_id != self._exp_id:
            raise ControlError(
                "experiment_mismatch", "cell.experiment_id"
            ) from None
        _req_manuscript_executor(
            cell.get("executor_repo", EXECUTOR_REPO), "cell.executor_repo"
        )
        cell_id = _req_id(cell.get("cell_id"), "cell.cell_id")
        scenario_id = _req_id(cell.get("scenario_id"), "cell.scenario_id")
        question_id = _req_id(cell.get("question_id"), "cell.question_id")
        replicate_id = _req_id(cell.get("replicate_id"), "cell.replicate_id")
        arm_id = _req_id(cell.get("arm_id"), "cell.arm_id")
        variant = cell.get("input_variant")
        if variant not in {"original", "rewrite"}:
            raise ControlError(
                "invalid_input_variant", "cell.input_variant"
            ) from None
        bp = cell.get("budget_policy")
        if not isinstance(bp, Mapping):
            raise ControlError("invalid_type", "cell.budget_policy") from None
        if bp.get("unit") != "actual_outbound_attempt":
            raise ControlError(
                "invalid_budget_unit", "cell.budget_policy"
            ) from None
        turn_cap = _req_int(
            bp.get("turn_tool_cap"), "cell.budget_policy.turn_tool_cap"
        )
        scen_cap = _req_int(
            bp.get("scenario_tool_cap"),
            "cell.budget_policy.scenario_tool_cap",
        )
        max_turns = _req_int(
            bp.get("max_turns"), "cell.budget_policy.max_turns", minimum=1
        )

        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            self._verify_active_holder()
            self._begin_immediate()
            try:
                self._conn.execute(
                    "INSERT INTO cells (cell_id, scenario_id, question_id, "
                    "replicate_id, arm_id, input_variant, turn_tool_cap, "
                    "scenario_tool_cap, max_turns) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        cell_id,
                        scenario_id,
                        question_id,
                        replicate_id,
                        arm_id,
                        variant,
                        turn_cap,
                        scen_cap,
                        max_turns,
                    ),
                )
                self._conn.execute("COMMIT")
            except sqlite3.IntegrityError:
                self._safe_rollback()
                raise ControlError(
                    "duplicate_cell_id", "cell.cell_id"
                ) from None
            except sqlite3.Error:
                self._safe_rollback()
                raise ControlError("workspace_io_error", "workspace") from None
            except BaseException:
                self._safe_rollback()
                raise
        finally:
            self._lock.release()

    def _check_dispatch_gates(
        self,
        cell_id: str,
        *,
        check_ts: str | None = None,
    ) -> sqlite3.Row:
        meta = self._conn.execute(
            "SELECT sealed, cutoff_ts FROM workspace_meta WHERE id = 1"
        ).fetchone()
        if meta is not None:
            if meta["sealed"]:
                raise ControlError("cutoff_reached", "workspace") from None
            cutoff_ts = meta["cutoff_ts"]
            if (
                cutoff_ts is not None
                and check_ts is not None
                and check_ts > cutoff_ts
            ):
                raise ControlError("cutoff_reached", "workspace") from None
        if self._registry.is_paused(self._exp_id, cell_id, EXECUTOR_REPO):
            raise ControlError("dispatch_paused", "authority") from None
        cell_row = self._conn.execute(
            "SELECT * FROM cells WHERE cell_id = ?", (cell_id,)
        ).fetchone()
        if cell_row is None:
            raise ControlError("unknown_cell_id", "attempt.cell_id") from None
        if cell_row["drift_reason"]:
            raise ControlError("drift_paused", "cell") from None
        if cell_row["paused_flag"]:
            raise ControlError("cell_paused", "cell") from None
        return cell_row

    def reserve(self, attempt: Row) -> Row:
        """Atomically check dual budget & reserve a single-use permit."""
        if not isinstance(attempt, Mapping):
            raise ControlError("invalid_type", "attempt") from None
        _reject_forbidden_bot_keys(attempt, "attempt")
        cell_id = _req_id(attempt.get("cell_id"), "attempt.cell_id")
        turn_id = _req_id(attempt.get("turn_id"), "attempt.turn_id")
        turn_seq = _req_int(
            attempt.get("turn_seq"), "attempt.turn_seq", minimum=1
        )
        run_id = _req_id(attempt.get("run_id"), "attempt.run_id")
        call_id = _req_id(attempt.get("call_id"), "attempt.call_id")
        attempt_no = _req_int(
            attempt.get("attempt_no"), "attempt.attempt_no", minimum=1
        )
        dispatch_id = _req_id(
            attempt.get("dispatch_id"), "attempt.dispatch_id"
        )
        call_cat = _req_id(
            attempt.get("call_category", "nl2sql"), "attempt.call_category"
        )
        counts_tool = _req_bool(
            attempt.get("counts_against_tool_budget", True),
            "attempt.counts_against_tool_budget",
        )
        created_ts = _req_ts(attempt.get("created_ts"), "attempt.created_ts")

        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            active = self._verify_active_holder()
            gen = active["generation"]
            self._begin_immediate()
            try:
                cell_row = self._check_dispatch_gates(
                    cell_id, check_ts=created_ts
                )
                if turn_seq > cell_row["max_turns"]:
                    raise ControlError(
                        "max_turns_exceeded", "attempt.turn_seq"
                    ) from None

                existing = self._conn.execute(
                    "SELECT * FROM dispatches "
                    "WHERE cell_id = ? AND run_id = ? "
                    "AND call_id = ? AND attempt_no = ?",
                    (cell_id, run_id, call_id, attempt_no),
                ).fetchone()
                if existing is not None:
                    if existing["dispatch_id"] != dispatch_id:
                        raise ControlError(
                            "attempt_conflict", "dispatches"
                        ) from None
                    self._conn.execute("COMMIT")
                    return freeze_value(dict(existing))

                unsettled = self._conn.execute(
                    "SELECT 1 FROM dispatches "
                    "WHERE cell_id = ? AND run_id = ? AND call_id = ? "
                    "AND status IN "
                    "('reserved_unconfirmed', 'in_flight', 'send_unknown')",
                    (cell_id, run_id, call_id),
                ).fetchone()
                if unsettled is not None:
                    raise ControlError(
                        "unsettled_attempt_exists", "dispatches"
                    ) from None

                cell_blocker = self._conn.execute(
                    "SELECT 1 FROM dispatches WHERE cell_id = ? AND ("
                    "status = 'send_unknown' OR "
                    "(status = 'in_flight' AND authority_generation < ?))",
                    (cell_id, gen),
                ).fetchone()
                if cell_blocker is not None:
                    raise ControlError(
                        "pending_dispatch_blocks_reserve", "dispatches"
                    ) from None

                turn_seq_conflict = self._conn.execute(
                    "SELECT turn_id FROM dispatches "
                    "WHERE cell_id = ? AND turn_seq = ? AND turn_id != ? "
                    "LIMIT 1",
                    (cell_id, turn_seq, turn_id),
                ).fetchone()
                if turn_seq_conflict is not None:
                    raise ControlError(
                        "turn_id_conflict", "attempt.turn_id"
                    ) from None

                turn_id_conflict = self._conn.execute(
                    "SELECT turn_seq FROM dispatches "
                    "WHERE cell_id = ? AND turn_id = ? AND turn_seq != ? "
                    "LIMIT 1",
                    (cell_id, turn_id, turn_seq),
                ).fetchone()
                if turn_id_conflict is not None:
                    raise ControlError(
                        "turn_seq_conflict", "attempt.turn_seq"
                    ) from None

                existing_turns = {
                    r["turn_id"]
                    for r in self._conn.execute(
                        "SELECT DISTINCT turn_id FROM dispatches "
                        "WHERE cell_id = ?",
                        (cell_id,),
                    ).fetchall()
                }
                existing_turns.add(turn_id)
                if len(existing_turns) > cell_row["max_turns"]:
                    raise ControlError(
                        "max_turns_exceeded", "attempt.turn_id"
                    ) from None

                dup_disp = self._conn.execute(
                    "SELECT 1 FROM dispatches WHERE dispatch_id = ?",
                    (dispatch_id,),
                ).fetchone()
                if dup_disp is not None:
                    raise ControlError(
                        "duplicate_dispatch_id", "attempt.dispatch_id"
                    ) from None

                if counts_tool:
                    turn_used = self._conn.execute(
                        "SELECT COALESCE(SUM(charged + pending), 0) AS n "
                        "FROM dispatches WHERE cell_id = ? AND turn_id = ? "
                        "AND counts_against_tool_budget = 1",
                        (cell_id, turn_id),
                    ).fetchone()["n"]
                    if (
                        cell_row["turn_tool_cap"] == 0
                        or turn_used >= cell_row["turn_tool_cap"]
                    ):
                        raise ControlError(
                            "turn_budget_exhausted", "budget"
                        ) from None
                    scen_used = self._conn.execute(
                        "SELECT COALESCE(SUM(charged + pending), 0) AS n "
                        "FROM dispatches WHERE cell_id = ? "
                        "AND counts_against_tool_budget = 1",
                        (cell_id,),
                    ).fetchone()["n"]
                    if (
                        cell_row["scenario_tool_cap"] == 0
                        or scen_used >= cell_row["scenario_tool_cap"]
                    ):
                        raise ControlError(
                            "scenario_budget_exhausted", "budget"
                        ) from None

                pending_val = 1 if counts_tool else 0
                self._conn.execute(
                    "INSERT INTO dispatches (dispatch_id, cell_id, turn_id, "
                    "turn_seq, run_id, call_id, attempt_no, call_category, "
                    "counts_against_tool_budget, authority_generation, "
                    "status, outcome, charged, pending, error_reason, "
                    "created_ts, settled_ts) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                    "'reserved_unconfirmed', 'unconfirmed', 0, ?, NULL, ?, "
                    "NULL)",
                    (
                        dispatch_id,
                        cell_id,
                        turn_id,
                        turn_seq,
                        run_id,
                        call_id,
                        attempt_no,
                        call_cat,
                        1 if counts_tool else 0,
                        gen,
                        pending_val,
                        created_ts,
                    ),
                )
                self._conn.execute(
                    "UPDATE cells SET progress_state = 'in_progress' "
                    "WHERE cell_id = ? AND progress_state = 'not_run'",
                    (cell_id,),
                )
                self._conn.execute("COMMIT")
            except ControlError:
                self._safe_rollback()
                raise
            except sqlite3.Error:
                self._safe_rollback()
                raise ControlError("workspace_io_error", "workspace") from None
            except BaseException:
                self._safe_rollback()
                raise

            return freeze_value(
                {
                    "dispatch_id": dispatch_id,
                    "cell_id": cell_id,
                    "turn_id": turn_id,
                    "turn_seq": turn_seq,
                    "run_id": run_id,
                    "call_id": call_id,
                    "attempt_no": attempt_no,
                    "call_category": call_cat,
                    "counts_against_tool_budget": counts_tool,
                    "authority_generation": gen,
                    "status": "reserved_unconfirmed",
                    "outcome": "unconfirmed",
                    "charged": 0,
                    "pending": pending_val,
                }
            )
        finally:
            self._lock.release()

    def consume(self, permit: Row, *, now_ts: str | None = None) -> Row:
        """Final release gate immediately before actual wire transmission."""
        if not isinstance(permit, Mapping):
            raise ControlError("invalid_type", "permit") from None
        dispatch_id = _req_id(permit.get("dispatch_id"), "permit.dispatch_id")
        permit_gen = _req_int(
            permit.get("authority_generation"),
            "permit.authority_generation",
            minimum=1,
        )
        clean_now = (
            _req_ts(now_ts, "permit.now_ts") if now_ts is not None else None
        )

        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            self._begin_immediate()
            try:
                active = self._verify_active_holder()
                if active["generation"] != permit_gen:
                    raise ControlError(
                        "stale_authority_generation",
                        "permit.authority_generation",
                    ) from None
                row = self._conn.execute(
                    "SELECT * FROM dispatches WHERE dispatch_id = ?",
                    (dispatch_id,),
                ).fetchone()
                if row is None:
                    raise ControlError(
                        "unknown_permit", "permit.dispatch_id"
                    ) from None
                eff_ts = clean_now or row["created_ts"]
                self._check_dispatch_gates(row["cell_id"], check_ts=eff_ts)
                if row["authority_generation"] != active["generation"]:
                    raise ControlError(
                        "stale_authority_generation",
                        "permit.authority_generation",
                    ) from None
                if row["status"] != "reserved_unconfirmed":
                    raise ControlError(
                        "permit_not_consumable", "permit.status"
                    ) from None
                self._conn.execute(
                    "UPDATE dispatches SET status = 'in_flight' "
                    "WHERE dispatch_id = ?",
                    (dispatch_id,),
                )
                updated = self._conn.execute(
                    "SELECT * FROM dispatches WHERE dispatch_id = ?",
                    (dispatch_id,),
                ).fetchone()
                self._conn.execute("COMMIT")
                return freeze_value(dict(updated))
            except ControlError:
                self._safe_rollback()
                raise
            except sqlite3.Error:
                self._safe_rollback()
                raise ControlError("workspace_io_error", "workspace") from None
            except BaseException:
                self._safe_rollback()
                raise
        finally:
            self._lock.release()

    def _apply_settlement_in_tx(
        self,
        *,
        dispatch_id: str,
        confirmation: str,
        outcome: str,
        settled_ts: str,
        err_reason: str | None,
        obs_svc: Any,
        obs_snap: Any,
    ) -> str:
        row = self._conn.execute(
            "SELECT * FROM dispatches WHERE dispatch_id = ?",
            (dispatch_id,),
        ).fetchone()
        if row is None:
            raise ControlError(
                "unknown_dispatch_id", "receipt.dispatch_id"
            ) from None
        cur_status = row["status"]
        if cur_status == "reserved_unconfirmed":
            if confirmation != "proved_unsent":
                raise ControlError(
                    "invalid_settlement_transition",
                    "receipt.dispatch_confirmation",
                ) from None
        elif cur_status in {"confirmed_sent", "proved_unsent"}:
            raise ControlError(
                "settlement_conflict", "receipt.dispatch_confirmation"
            ) from None
        elif cur_status not in {"in_flight", "send_unknown"}:
            raise ControlError(
                "invalid_settlement_transition",
                "receipt.dispatch_confirmation",
            ) from None

        counts_tool = bool(row["counts_against_tool_budget"])
        if confirmation == "confirmed_sent":
            charged, pending = (1 if counts_tool else 0), 0
        elif confirmation == "proved_unsent":
            charged, pending = 0, 0
        else:
            charged, pending = 0, (1 if counts_tool else 0)

        self._conn.execute(
            "UPDATE dispatches SET status = ?, outcome = ?, "
            "charged = ?, pending = ?, error_reason = ?, "
            "settled_ts = ? WHERE dispatch_id = ?",
            (
                confirmation,
                outcome,
                charged,
                pending,
                err_reason,
                settled_ts,
                dispatch_id,
            ),
        )
        cell_id = row["cell_id"]
        if confirmation == "send_unknown":
            self._conn.execute(
                "UPDATE cells SET progress_state = "
                "'awaiting_reconciliation', paused_flag = 1, "
                "stop_or_unrun_reason = 'send_unknown_pending' "
                "WHERE cell_id = ?",
                (cell_id,),
            )
        drift = self._detect_version_drift(obs_svc, obs_snap)
        if drift is not None:
            self._conn.execute(
                "UPDATE cells SET progress_state = 'paused', "
                "paused_flag = 1, drift_reason = ?, "
                "stop_or_unrun_reason = ? WHERE cell_id = ?",
                (drift, drift, cell_id),
            )
        return str(cell_id)

    def settle(self, receipt: Row) -> Row:
        """Settle a dispatch enforcing the strict dispatch state machine."""
        if not isinstance(receipt, Mapping):
            raise ControlError("invalid_type", "receipt") from None
        dispatch_id = _req_id(
            receipt.get("dispatch_id"), "receipt.dispatch_id"
        )
        confirmation = receipt.get("dispatch_confirmation")
        if confirmation not in _ALLOWED_CONFIRMATIONS:
            raise ControlError(
                "invalid_confirmation", "receipt.dispatch_confirmation"
            ) from None
        outcome = receipt.get("outcome", "unknown")
        if outcome not in _ALLOWED_OUTCOMES:
            raise ControlError("invalid_outcome", "receipt.outcome") from None
        if confirmation == "proved_unsent" and outcome == "succeeded":
            raise ControlError(
                "invalid_outcome", "receipt.outcome"
            ) from None
        settled_ts = _req_ts(receipt.get("settled_ts"), "receipt.settled_ts")
        raw_err = receipt.get("error_reason")
        if raw_err is not None and not isinstance(raw_err, str):
            raise ControlError(
                "invalid_type", "receipt.error_reason"
            ) from None
        err_reason = _sanitize_error_reason(raw_err)
        obs_svc = receipt.get("observed_service_version")
        obs_snap = receipt.get("observed_data_snapshot_version")

        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            self._begin_immediate()
            try:
                cell_id = self._apply_settlement_in_tx(
                    dispatch_id=dispatch_id,
                    confirmation=confirmation,
                    outcome=outcome,
                    settled_ts=settled_ts,
                    err_reason=err_reason,
                    obs_svc=obs_svc,
                    obs_snap=obs_snap,
                )
                self._conn.execute("COMMIT")
            except ControlError:
                self._safe_rollback()
                raise
            except sqlite3.Error:
                self._safe_rollback()
                raise ControlError("workspace_io_error", "workspace") from None
            except BaseException:
                self._safe_rollback()
                raise
            return self._budget_summary_unlocked(cell_id)
        finally:
            self._lock.release()

    def _detect_version_drift(
        self,
        obs_svc: Any,
        obs_snap: Any,
    ) -> str | None:
        if (
            self._expected_service_version is not None
            and isinstance(obs_svc, str)
            and obs_svc.strip()
            and obs_svc.strip() != self._expected_service_version
        ):
            return "service_version_drift"
        if (
            self._expected_snapshot_version is not None
            and isinstance(obs_snap, str)
            and obs_snap.strip()
            and obs_snap.strip() != self._expected_snapshot_version
        ):
            return "data_snapshot_drift"
        return None

    def pause_cell(self, cell_id: str, *, reason: str) -> None:
        """Atomically pause a cell (e.g. on witness failure)."""
        clean_cell = _req_id(cell_id, "pause.cell_id")
        clean_reason = _req_id(reason, "pause.reason")
        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            self._begin_immediate()
            try:
                self._conn.execute(
                    "UPDATE cells SET progress_state = 'paused', "
                    "paused_flag = 1, stop_or_unrun_reason = ? "
                    "WHERE cell_id = ?",
                    (clean_reason, clean_cell),
                )
                self._conn.execute("COMMIT")
            except sqlite3.Error:
                self._safe_rollback()
                raise ControlError("workspace_io_error", "workspace") from None
            except BaseException:
                self._safe_rollback()
                raise
        finally:
            self._lock.release()

    def reconcile_pending(
        self,
        dispatch_id: str,
        *,
        dispatch_confirmation: str,
        outcome: str,
        settled_ts: str,
        error_reason: str | None = None,
    ) -> Row:
        """Atomically reconcile a pending dispatch under active authority."""
        if dispatch_confirmation not in {"confirmed_sent", "proved_unsent"}:
            raise ControlError(
                "invalid_confirmation", "reconcile.dispatch_confirmation"
            ) from None
        if outcome not in _ALLOWED_OUTCOMES:
            raise ControlError(
                "invalid_outcome", "reconcile.outcome"
            ) from None
        if (
            dispatch_confirmation == "proved_unsent"
            and outcome == "succeeded"
        ):
            raise ControlError(
                "invalid_outcome", "reconcile.outcome"
            ) from None
        clean_id = _req_id(dispatch_id, "reconcile.dispatch_id")
        clean_ts = _req_ts(settled_ts, "reconcile.settled_ts")
        if error_reason is not None and not isinstance(error_reason, str):
            raise ControlError(
                "invalid_type", "reconcile.error_reason"
            ) from None
        clean_err = _sanitize_error_reason(error_reason)

        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            self._verify_active_holder()
            self._begin_immediate()
            try:
                existing = self._conn.execute(
                    "SELECT status, pending FROM dispatches "
                    "WHERE dispatch_id = ?",
                    (clean_id,),
                ).fetchone()
                if existing is None:
                    raise ControlError(
                        "unknown_dispatch_id", "reconcile.dispatch_id"
                    ) from None
                if existing["pending"] == 0 or existing["status"] in {
                    "confirmed_sent",
                    "proved_unsent",
                }:
                    raise ControlError(
                        "dispatch_not_pending", "reconcile.dispatch_id"
                    ) from None

                cell_id = self._apply_settlement_in_tx(
                    dispatch_id=clean_id,
                    confirmation=dispatch_confirmation,
                    outcome=outcome,
                    settled_ts=clean_ts,
                    err_reason=clean_err,
                    obs_svc=None,
                    obs_snap=None,
                )
                still_pending = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM dispatches "
                    "WHERE cell_id = ? AND pending > 0",
                    (cell_id,),
                ).fetchone()["n"]
                if still_pending == 0:
                    self._conn.execute(
                        "UPDATE cells SET paused_flag = 0, "
                        "progress_state = 'in_progress', "
                        "stop_or_unrun_reason = NULL "
                        "WHERE cell_id = ? AND drift_reason IS NULL",
                        (cell_id,),
                    )
                self._conn.execute("COMMIT")
            except ControlError:
                self._safe_rollback()
                raise
            except sqlite3.Error:
                self._safe_rollback()
                raise ControlError("workspace_io_error", "workspace") from None
            except BaseException:
                self._safe_rollback()
                raise
            return self._budget_summary_unlocked(cell_id)
        finally:
            self._lock.release()

    def record_drift(
        self,
        cell_id: str,
        *,
        reason: str,
        observed_service_version: str | None = None,
        observed_data_snapshot_version: str | None = None,
    ) -> Row:
        clean_cell = _req_id(cell_id, "drift.cell_id")
        clean_reason = _req_id(reason, "drift.reason")
        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            self._begin_immediate()
            try:
                row = self._conn.execute(
                    "SELECT cell_id FROM cells WHERE cell_id = ?",
                    (clean_cell,),
                ).fetchone()
                if row is None:
                    raise ControlError(
                        "unknown_cell_id", "drift.cell_id"
                    ) from None
                self._conn.execute(
                    "UPDATE cells SET progress_state = 'paused', "
                    "paused_flag = 1, drift_reason = ?, "
                    "stop_or_unrun_reason = ? WHERE cell_id = ?",
                    (clean_reason, clean_reason, clean_cell),
                )
                self._conn.execute("COMMIT")
            except ControlError:
                self._safe_rollback()
                raise
            except sqlite3.Error:
                self._safe_rollback()
                raise ControlError("workspace_io_error", "workspace") from None
            except BaseException:
                self._safe_rollback()
                raise
            return freeze_value(
                {
                    "cell_id": clean_cell,
                    "drift_reason": clean_reason,
                    "observed_service_version": observed_service_version,
                    "observed_data_snapshot_version": (
                        observed_data_snapshot_version
                    ),
                    "paused": True,
                }
            )
        finally:
            self._lock.release()

    def record_auth_call(
        self,
        cell_id: str,
        run_id: str | None,
        outcome: str,
        ts: str,
    ) -> None:
        clean_cell = _req_id(cell_id, "auth.cell_id")
        clean_run = (
            _req_id(run_id, "auth.run_id") if run_id is not None else None
        )
        if outcome not in _ALLOWED_OUTCOMES:
            raise ControlError("invalid_outcome", "auth.outcome") from None
        clean_ts = _req_ts(ts, "auth.ts")
        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            self._begin_immediate()
            try:
                self._conn.execute(
                    "INSERT INTO auth_observations "
                    "(cell_id, run_id, outcome, ts) VALUES (?, ?, ?, ?)",
                    (clean_cell, clean_run, outcome, clean_ts),
                )
                self._conn.execute("COMMIT")
            except sqlite3.Error:
                self._safe_rollback()
                raise ControlError("workspace_io_error", "workspace") from None
            except BaseException:
                self._safe_rollback()
                raise
        finally:
            self._lock.release()

    def record_observed_overage(self, attempt: Row) -> Row:
        """Record an externally observed over-cap send without clamping."""
        if not isinstance(attempt, Mapping):
            raise ControlError("invalid_type", "attempt") from None
        _reject_forbidden_bot_keys(attempt, "attempt")
        cell_id = _req_id(attempt.get("cell_id"), "attempt.cell_id")
        turn_id = _req_id(attempt.get("turn_id"), "attempt.turn_id")
        turn_seq = _req_int(
            attempt.get("turn_seq"), "attempt.turn_seq", minimum=1
        )
        run_id = _req_id(attempt.get("run_id"), "attempt.run_id")
        call_id = _req_id(attempt.get("call_id"), "attempt.call_id")
        attempt_no = _req_int(
            attempt.get("attempt_no"), "attempt.attempt_no", minimum=1
        )
        dispatch_id = _req_id(
            attempt.get("dispatch_id"), "attempt.dispatch_id"
        )
        call_cat = _req_id(
            attempt.get("call_category", "nl2sql"), "attempt.call_category"
        )
        created_ts = _req_ts(attempt.get("created_ts"), "attempt.created_ts")
        settled_ts = _req_ts(attempt.get("settled_ts"), "attempt.settled_ts")

        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            active = self._verify_active_holder()
            self._begin_immediate()
            try:
                cell_exists = self._conn.execute(
                    "SELECT 1 FROM cells WHERE cell_id = ?", (cell_id,)
                ).fetchone()
                if cell_exists is None:
                    raise ControlError(
                        "unknown_cell_id", "attempt.cell_id"
                    ) from None
                self._conn.execute(
                    "INSERT INTO dispatches (dispatch_id, cell_id, turn_id, "
                    "turn_seq, run_id, call_id, attempt_no, call_category, "
                    "counts_against_tool_budget, authority_generation, "
                    "status, outcome, charged, pending, error_reason, "
                    "created_ts, settled_ts) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, 'confirmed_sent', "
                    "'succeeded', 1, 0, 'observed_over_cap', ?, ?)",
                    (
                        dispatch_id,
                        cell_id,
                        turn_id,
                        turn_seq,
                        run_id,
                        call_id,
                        attempt_no,
                        call_cat,
                        active["generation"],
                        created_ts,
                        settled_ts,
                    ),
                )
                self._conn.execute("COMMIT")
            except ControlError:
                self._safe_rollback()
                raise
            except sqlite3.IntegrityError:
                self._safe_rollback()
                raise ControlError(
                    "duplicate_dispatch_id", "attempt.dispatch_id"
                ) from None
            except sqlite3.Error:
                self._safe_rollback()
                raise ControlError("workspace_io_error", "workspace") from None
            except BaseException:
                self._safe_rollback()
                raise
            return self._budget_summary_unlocked(cell_id)
        finally:
            self._lock.release()

    def commit_checkpoint(self, checkpoint: Row) -> Row:
        if not isinstance(checkpoint, Mapping):
            raise ControlError("invalid_type", "checkpoint") from None
        _reject_forbidden_bot_keys(checkpoint, "checkpoint")
        cp_id = _req_id(
            checkpoint.get("checkpoint_id"), "checkpoint.checkpoint_id"
        )
        cell_id = _req_id(checkpoint.get("cell_id"), "checkpoint.cell_id")
        run_id = _req_id(checkpoint.get("run_id"), "checkpoint.run_id")
        out_ver = _req_id(
            checkpoint.get("output_version"), "checkpoint.output_version"
        )
        mat_dig = _req_sha256(
            checkpoint.get("material_digest"), "checkpoint.material_digest"
        )
        created_ts = _req_ts(
            checkpoint.get("created_ts"), "checkpoint.created_ts"
        )
        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            self._verify_active_holder()
            self._begin_immediate()
            try:
                cell_exists = self._conn.execute(
                    "SELECT 1 FROM cells WHERE cell_id = ?", (cell_id,)
                ).fetchone()
                if cell_exists is None:
                    raise ControlError(
                        "unknown_cell_id", "checkpoint.cell_id"
                    ) from None
                self._conn.execute(
                    "INSERT INTO checkpoints (checkpoint_id, cell_id, run_id, "
                    "output_version, material_digest, created_ts) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (cp_id, cell_id, run_id, out_ver, mat_dig, created_ts),
                )
                self._conn.execute("COMMIT")
            except ControlError:
                self._safe_rollback()
                raise
            except sqlite3.IntegrityError:
                self._safe_rollback()
                raise ControlError(
                    "duplicate_checkpoint_id", "checkpoint.checkpoint_id"
                ) from None
            except sqlite3.Error:
                self._safe_rollback()
                raise ControlError("workspace_io_error", "workspace") from None
            except BaseException:
                self._safe_rollback()
                raise
            return freeze_value(
                {
                    "checkpoint_id": cp_id,
                    "cell_id": cell_id,
                    "run_id": run_id,
                    "output_version": out_ver,
                    "material_digest": mat_dig,
                    "created_ts": created_ts,
                }
            )
        finally:
            self._lock.release()

    def seal_cutoff(self, cutoff_ts: str) -> None:
        clean_ts = _req_ts(cutoff_ts, "workspace.cutoff_ts")
        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            self._begin_immediate()
            try:
                self._conn.execute(
                    "UPDATE workspace_meta SET sealed = 1, cutoff_ts = ? "
                    "WHERE id = 1",
                    (clean_ts,),
                )
                self._conn.execute("COMMIT")
            except sqlite3.Error:
                self._safe_rollback()
                raise ControlError("workspace_io_error", "workspace") from None
            except BaseException:
                self._safe_rollback()
                raise
        finally:
            self._lock.release()

    def _budget_summary_unlocked(self, clean_cell: str) -> Row:
        self._require_open()
        try:
            cell_row = self._conn.execute(
                "SELECT turn_tool_cap, scenario_tool_cap, max_turns "
                "FROM cells WHERE cell_id = ?",
                (clean_cell,),
            ).fetchone()
            if cell_row is None:
                raise ControlError("unknown_cell_id", "cell_id") from None
            agg = self._conn.execute(
                "SELECT COALESCE(SUM(charged), 0) AS charged, "
                "COALESCE(SUM(pending), 0) AS pending "
                "FROM dispatches WHERE cell_id = ? "
                "AND counts_against_tool_budget = 1",
                (clean_cell,),
            ).fetchone()
            max_turn = self._conn.execute(
                "SELECT COALESCE(MAX(t_used), 0) AS m FROM ("
                "SELECT SUM(charged) AS t_used FROM dispatches "
                "WHERE cell_id = ? AND counts_against_tool_budget = 1 "
                "GROUP BY turn_id)",
                (clean_cell,),
            ).fetchone()["m"]
            auth_count = self._conn.execute(
                "SELECT COUNT(*) AS n FROM auth_observations "
                "WHERE cell_id = ?",
                (clean_cell,),
            ).fetchone()["n"]
        except ControlError:
            raise
        except sqlite3.Error:
            raise ControlError("workspace_io_error", "workspace") from None
        charged = int(agg["charged"])
        pending = int(agg["pending"])
        violation = (
            charged > int(cell_row["scenario_tool_cap"])
            or int(max_turn) > int(cell_row["turn_tool_cap"])
        )
        return freeze_value(
            {
                "cell_id": clean_cell,
                "tool_attempts_charged": charged,
                "tool_attempts_pending": pending,
                "auth_calls": int(auth_count),
                "turn_tool_cap": int(cell_row["turn_tool_cap"]),
                "scenario_tool_cap": int(cell_row["scenario_tool_cap"]),
                "max_turns": int(cell_row["max_turns"]),
                "budget_violation": violation,
            }
        )

    def cell_budget_summary(self, cell_id: str) -> Row:
        clean_cell = _req_id(cell_id, "cell_id")
        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            return self._budget_summary_unlocked(clean_cell)
        finally:
            self._lock.release()

    def cell_state(self, cell_id: str) -> Row:
        clean_cell = _req_id(cell_id, "cell_id")
        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            self._require_open()
            try:
                row = self._conn.execute(
                    "SELECT * FROM cells WHERE cell_id = ?", (clean_cell,)
                ).fetchone()
            except sqlite3.Error:
                raise ControlError("workspace_io_error", "workspace") from None
            if row is None:
                raise ControlError("unknown_cell_id", "cell_id") from None
            return freeze_value(dict(row))
        finally:
            self._lock.release()

    def cell_attempts(
        self, cell_id: str, run_id: str | None = None
    ) -> Rows:
        clean_cell = _req_id(cell_id, "cell_id")
        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            self._require_open()
            try:
                if run_id is not None:
                    rows = self._conn.execute(
                        "SELECT * FROM dispatches "
                        "WHERE cell_id = ? AND run_id = ? "
                        "ORDER BY call_id, attempt_no, dispatch_id",
                        (clean_cell, run_id),
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        "SELECT * FROM dispatches WHERE cell_id = ? "
                        "ORDER BY call_id, attempt_no, dispatch_id",
                        (clean_cell,),
                    ).fetchall()
            except sqlite3.Error:
                raise ControlError("workspace_io_error", "workspace") from None
            return tuple(freeze_value(dict(r)) for r in rows)
        finally:
            self._lock.release()

    def pending_dispatches(self, cell_id: str | None = None) -> Rows:
        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            self._require_open()
            try:
                if cell_id is not None:
                    rows = self._conn.execute(
                        "SELECT * FROM dispatches "
                        "WHERE cell_id = ? AND pending > 0 "
                        "ORDER BY dispatch_id",
                        (cell_id,),
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        "SELECT * FROM dispatches WHERE pending > 0 "
                        "ORDER BY dispatch_id"
                    ).fetchall()
            except sqlite3.Error:
                raise ControlError("workspace_io_error", "workspace") from None
            return tuple(freeze_value(dict(r)) for r in rows)
        finally:
            self._lock.release()

    def export_recovery_snapshot(self, dest_db: Path) -> Row:
        """Create a consistent SQLite backup without transferring authority."""
        safe_dest = _ensure_safe_local_file_path(
            Path(dest_db), "snapshot.dest_db"
        )
        if safe_dest.exists():
            raise ControlError(
                "snapshot_destination_exists", "snapshot.dest_db"
            ) from None
        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            self._require_open()
            try:
                safe_dest.parent.mkdir(parents=True, exist_ok=True)
                dst_conn = sqlite3.connect(
                    str(safe_dest), timeout=self._timeout
                )
                try:
                    self._conn.backup(dst_conn)
                finally:
                    dst_conn.close()
                digest = audit_common.sha256_file(safe_dest)
            except (OSError, sqlite3.Error):
                raise ControlError(
                    "snapshot_export_failed", "snapshot.dest_db"
                ) from None
            return freeze_value(
                {
                    "experiment_id": self._exp_id,
                    "executor_repo": EXECUTOR_REPO,
                    "plan_digest": self._plan_digest,
                    "snapshot_sha256": digest,
                    "grants_authority": False,
                }
            )
        finally:
            self._lock.release()

    def build_pause_ack(
        self,
        *,
        recorded_ts: str,
        decision_version: int | None = None,
        scope_digest: str | None = None,
    ) -> Row:
        """Build a blind stop-watermark acknowledgement from local state.

        Read-only over local SQLite dispatches: never deletes or alters
        already-executed records. When authority is unreachable and explicit
        ``decision_version`` + ``scope_digest`` are given, emits a fail-closed
        ``holder_reachable=False`` acknowledgement without a permit watermark.
        """
        clean_ts = _req_ts(recorded_ts, "ack.recorded_ts")
        clean_dec = (
            _req_int(decision_version, "ack.decision_version", minimum=1)
            if decision_version is not None
            else None
        )
        clean_scope = (
            _req_sha256(scope_digest, "ack.scope_digest")
            if scope_digest is not None
            else None
        )

        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            self._require_open()
            try:
                issued_count = int(
                    self._conn.execute(
                        "SELECT COUNT(*) AS n FROM dispatches"
                    ).fetchone()["n"]
                )
                last_row = self._conn.execute(
                    "SELECT dispatch_id FROM dispatches "
                    "ORDER BY rowid DESC LIMIT 1"
                ).fetchone()
                unresolved_count = int(
                    self._conn.execute(
                        "SELECT COUNT(*) AS n FROM dispatches WHERE "
                        "status IN ('reserved_unconfirmed', 'in_flight', "
                        "'send_unknown') OR pending > 0"
                    ).fetchone()["n"]
                )
            except sqlite3.Error:
                raise ControlError("workspace_io_error", "workspace") from None

            try:
                holder = self._verify_active_holder()
                pstate = self._registry.pause_state(
                    self._exp_id, EXECUTOR_REPO
                )
            except ControlError as exc:
                if (
                    exc.code == "authority_unreachable"
                    and clean_dec is not None
                    and clean_scope is not None
                ):
                    lost_body: dict[str, Any] = {
                        "schema_version": PAUSE_SCHEMA_VERSION,
                        "pause_protocol_version": PAUSE_PROTOCOL_VERSION,
                        "experiment_id": self._exp_id,
                        "plan_digest": self._plan_digest,
                        "executor_repo": EXECUTOR_REPO,
                        "holder_ref": str(self._grant["holder_ref"]),
                        "authority_generation": int(self._grant["generation"]),
                        "decision_version": clean_dec,
                        "current_decision_version": clean_dec,
                        "scope_digest": clean_scope,
                        "paused_confirmed": False,
                        "pause_all_applied": False,
                        "paused_cells": [],
                        "holder_reachable": False,
                        "last_permit_watermark": None,
                        "in_flight_reconciled": False,
                        "unresolved_in_flight_count": unresolved_count,
                        "ack_ts": clean_ts,
                    }
                    _reject_forbidden_blind_keys(lost_body, "ack")
                    lost_body["ack_digest"] = (
                        audit_common.canonical_json_digest(lost_body)
                    )
                    return freeze_value(lost_body)
                raise

            if pstate is None:
                if clean_dec is None or clean_scope is None:
                    raise ControlError("no_active_pause", "pause") from None
                ack_dec = clean_dec
                cur_ver = clean_dec
                ack_scope = clean_scope
                paused_confirmed = False
                pause_all_applied = False
                paused_cells: list[str] = []
            else:
                cur_ver = int(pstate["decision_version"])
                ack_dec = cur_ver if clean_dec is None else clean_dec
                raw_scope = (
                    pstate["scope_digest"]
                    if clean_scope is None
                    else clean_scope
                )
                if raw_scope is None:
                    raise ControlError(
                        "missing_scope_digest", "pause.scope_digest"
                    ) from None
                ack_scope = _req_sha256(raw_scope, "pause.scope_digest")
                paused_confirmed = (
                    ack_dec == cur_ver
                    and pstate["scope_digest"] is not None
                    and pstate["scope_digest"] == ack_scope
                    and (
                        pstate.get("plan_digest") is None
                        or pstate.get("plan_digest") == self._plan_digest
                    )
                )
                pause_all_applied = bool(pstate["pause_all"])
                paused_cells = sorted(str(c) for c in pstate["paused_cells"])

            watermark = {
                "authority_generation": int(holder["generation"]),
                "issued_permit_count": issued_count,
                "last_dispatch_id": (
                    str(last_row["dispatch_id"])
                    if last_row is not None
                    else None
                ),
                "unresolved_permit_count": unresolved_count,
                "recorded_ts": clean_ts,
            }
            body: dict[str, Any] = {
                "schema_version": PAUSE_SCHEMA_VERSION,
                "pause_protocol_version": PAUSE_PROTOCOL_VERSION,
                "experiment_id": self._exp_id,
                "plan_digest": self._plan_digest,
                "executor_repo": EXECUTOR_REPO,
                "holder_ref": str(holder["holder_ref"]),
                "authority_generation": int(holder["generation"]),
                "decision_version": ack_dec,
                "current_decision_version": cur_ver,
                "scope_digest": ack_scope,
                "paused_confirmed": paused_confirmed,
                "pause_all_applied": pause_all_applied,
                "paused_cells": paused_cells,
                "holder_reachable": True,
                "last_permit_watermark": watermark,
                "in_flight_reconciled": unresolved_count == 0,
                "unresolved_in_flight_count": unresolved_count,
                "ack_ts": clean_ts,
            }
            _reject_forbidden_blind_keys(body, "ack")
            body["ack_digest"] = audit_common.canonical_json_digest(body)
            return freeze_value(body)
        finally:
            self._lock.release()

    def close(self) -> None:
        _acquire_lock(self._lock, self._timeout, "workspace")
        try:
            if not self._closed:
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                self._closed = True
        finally:
            self._lock.release()


def build_pause_ack(
    workspace: ControlWorkspace,
    *,
    recorded_ts: str,
    decision_version: int | None = None,
    scope_digest: str | None = None,
) -> Row:
    """Build a blind stop-watermark pause acknowledgement for a workspace."""
    if not isinstance(workspace, ControlWorkspace):
        raise ControlError("invalid_type", "workspace") from None
    return workspace.build_pause_ack(
        recorded_ts=recorded_ts,
        decision_version=decision_version,
        scope_digest=scope_digest,
    )


class ControlWitnessCustodian:
    """Independent egress witness custodian separate from batch sealing.

    Delivers ``streams.json``, ``sends.jsonl``, and ``witness.json`` directly
    to a dedicated witness domain. ``seal_controls`` never writes here.
    """

    def __init__(
        self,
        *,
        custodian_id: str,
        experiment_id: str,
        batch_id: str,
        observation_id: str,
        executor_repo: str = EXECUTOR_REPO,
        lock_timeout_seconds: float = 5.0,
    ) -> None:
        self._custodian_id = _req_id(custodian_id, "witness.custodian_id")
        self._exp_id = _req_id(experiment_id, "witness.experiment_id")
        self._batch_id = _req_id(batch_id, "witness.batch_id")
        self._obs_id = _req_id(observation_id, "witness.observation_id")
        self._executor = _req_manuscript_executor(
            executor_repo, "witness.executor_repo"
        )
        self._timeout = _req_timeout(lock_timeout_seconds, "lock_timeout")
        self._lock = threading.RLock()
        self._closed = False
        self._streams: dict[tuple[str, str], dict[str, Any]] = {}
        self._sends: list[dict[str, Any]] = []
        self._seen_dispatches: set[str] = set()

    @property
    def is_closed(self) -> bool:
        _acquire_lock(self._lock, self._timeout, "witness")
        try:
            return self._closed
        finally:
            self._lock.release()

    def assert_writable(self) -> None:
        _acquire_lock(self._lock, self._timeout, "witness")
        try:
            if self._closed:
                raise ControlError("witness_closed", "witness") from None
        finally:
            self._lock.release()

    def register_stream(self, key: Row) -> Row:
        if not isinstance(key, Mapping):
            raise ControlError("invalid_type", "stream") from None
        _reject_forbidden_bot_keys(key, "stream")
        cell_id = _req_id(key.get("cell_id"), "stream.cell_id")
        prod_id = _req_id(key.get("producer_id"), "stream.producer_id")
        stream_id = _req_id(key.get("stream_id"), "stream.stream_id")

        _acquire_lock(self._lock, self._timeout, "witness")
        try:
            if self._closed:
                raise ControlError("witness_closed", "witness") from None
            skey = (prod_id, stream_id)
            existing = self._streams.get(skey)
            if existing is not None:
                if existing["cell_id"] != cell_id:
                    raise ControlError(
                        "cross_cell_stream", "stream.stream_id"
                    ) from None
                return freeze_value(existing)
            entry = {
                "cell_id": cell_id,
                "producer_id": prod_id,
                "stream_id": stream_id,
                "last_seq": 0,
            }
            self._streams[skey] = entry
            return freeze_value(entry)
        finally:
            self._lock.release()

    def record_send(self, entry: Row) -> Row:
        if not isinstance(entry, Mapping):
            raise ControlError("invalid_type", "send") from None
        _reject_forbidden_bot_keys(entry, "send")
        cell_id = _req_id(entry.get("cell_id"), "send.cell_id")
        prod_id = _req_id(entry.get("producer_id"), "send.producer_id")
        stream_id = _req_id(entry.get("stream_id"), "send.stream_id")
        dispatch_id = _req_id(entry.get("dispatch_id"), "send.dispatch_id")
        call_id = _req_id(entry.get("call_id"), "send.call_id")
        attempt_no = _req_int(
            entry.get("attempt_no"), "send.attempt_no", minimum=1
        )
        call_cat = _req_id(
            entry.get("call_category", "nl2sql"), "send.call_category"
        )
        confirmation = entry.get("dispatch_confirmation")
        if confirmation not in _ALLOWED_CONFIRMATIONS:
            raise ControlError(
                "invalid_confirmation", "send.dispatch_confirmation"
            ) from None
        outcome = entry.get("outcome", "unknown")
        if outcome not in _ALLOWED_OUTCOMES:
            raise ControlError("invalid_outcome", "send.outcome") from None
        if confirmation == "proved_unsent" and outcome == "succeeded":
            raise ControlError("invalid_outcome", "send.outcome") from None
        ts = _req_ts(entry.get("ts"), "send.ts")

        _acquire_lock(self._lock, self._timeout, "witness")
        try:
            if self._closed:
                raise ControlError("witness_closed", "witness") from None
            skey = (prod_id, stream_id)
            stream = self._streams.get(skey)
            if stream is None:
                raise ControlError(
                    "unregistered_stream", "send.stream_id"
                ) from None
            if stream["cell_id"] != cell_id:
                raise ControlError(
                    "cross_cell_stream", "send.stream_id"
                ) from None
            if dispatch_id in self._seen_dispatches:
                raise ControlError(
                    "duplicate_dispatch_id", "send.dispatch_id"
                ) from None

            seq = stream["last_seq"] + 1
            stream["last_seq"] = seq
            self._seen_dispatches.add(dispatch_id)
            record = {
                "schema_version": WITNESS_SCHEMA_VERSION,
                "experiment_id": self._exp_id,
                "batch_id": self._batch_id,
                "executor_repo": self._executor,
                "cell_id": cell_id,
                "producer_id": prod_id,
                "stream_id": stream_id,
                "seq": seq,
                "dispatch_id": dispatch_id,
                "call_id": call_id,
                "attempt_no": attempt_no,
                "call_category": call_cat,
                "dispatch_confirmation": confirmation,
                "outcome": outcome,
                "ts": ts,
            }
            self._sends.append(record)
            return freeze_value(record)
        finally:
            self._lock.release()

    def stream_watermarks(self, cell_id: str | None = None) -> Rows:
        _acquire_lock(self._lock, self._timeout, "witness")
        try:
            items = [
                dict(entry)
                for entry in self._streams.values()
                if cell_id is None or entry["cell_id"] == cell_id
            ]
            items.sort(
                key=lambda x: (x["cell_id"], x["producer_id"], x["stream_id"])
            )
            return tuple(freeze_value(item) for item in items)
        finally:
            self._lock.release()

    def close_boundary(
        self,
        cutoff: Row,
        *,
        dest: Path | None = None,
    ) -> Row:
        if not isinstance(cutoff, Mapping):
            raise ControlError("invalid_type", "cutoff") from None
        _reject_forbidden_bot_keys(cutoff, "cutoff")
        witness_ref = _req_id(cutoff.get("witness_ref"), "cutoff.witness_ref")
        cutoff_ts = _req_ts(cutoff.get("cutoff_ts"), "cutoff.cutoff_ts")

        _acquire_lock(self._lock, self._timeout, "witness")
        try:
            out_dir = (
                ensure_fresh_dir(Path(dest), "witness.dest")
                if dest is not None
                else None
            )
            stream_dir = sorted(
                (dict(s) for s in self._streams.values()),
                key=lambda x: (x["cell_id"], x["producer_id"], x["stream_id"]),
            )
            sorted_sends = sorted(
                (dict(s) for s in self._sends),
                key=lambda x: (
                    x["cell_id"],
                    x["producer_id"],
                    x["stream_id"],
                    x["seq"],
                    x["dispatch_id"],
                ),
            )
            sends_by_cell: dict[str, int] = {}
            for s in sorted_sends:
                sends_by_cell[s["cell_id"]] = (
                    sends_by_cell.get(s["cell_id"], 0) + 1
                )
            zero_call_cells = sorted(
                {
                    s["cell_id"]
                    for s in stream_dir
                    if sends_by_cell.get(s["cell_id"], 0) == 0
                }
            )
            observed_dispatches = sorted(
                s["dispatch_id"] for s in sorted_sends
            )

            streams_payload = {
                "schema_version": WITNESS_SCHEMA_VERSION,
                "witness_kind": WITNESS_KIND,
                "custodian_id": self._custodian_id,
                "experiment_id": self._exp_id,
                "batch_id": self._batch_id,
                "observation_id": self._obs_id,
                "executor_repo": self._executor,
                "cutoff_ts": cutoff_ts,
                "stream_directory": stream_dir,
                "zero_call_cells": zero_call_cells,
            }
            streams_bytes = (
                audit_common.canonical_json_bytes(streams_payload) + b"\n"
            )
            streams_sha = audit_common.sha256_bytes(streams_bytes)

            if sorted_sends:
                sends_bytes = b"".join(
                    audit_common.canonical_json_bytes(row) + b"\n"
                    for row in sorted_sends
                )
            else:
                sends_bytes = b""
            sends_sha = audit_common.sha256_bytes(sends_bytes)

            witness_doc = {
                "schema_version": WITNESS_SCHEMA_VERSION,
                "witness_kind": WITNESS_KIND,
                "custodian_id": self._custodian_id,
                "experiment_id": self._exp_id,
                "batch_id": self._batch_id,
                "observation_id": self._obs_id,
                "executor_repo": self._executor,
                "witness_ref": witness_ref,
                "cutoff_ts": cutoff_ts,
                "observed_dispatches": observed_dispatches,
                "stream_directory": stream_dir,
                "zero_call_cells": zero_call_cells,
                "streams_file": {
                    "filename": "streams.json",
                    "byte_length": len(streams_bytes),
                    "sha256": streams_sha,
                },
                "sends_file": {
                    "filename": "sends.jsonl",
                    "row_count": len(sorted_sends),
                    "byte_length": len(sends_bytes),
                    "sha256": sends_sha,
                },
            }
            witness_bytes = (
                audit_common.canonical_json_bytes(witness_doc) + b"\n"
            )
            witness_sha = audit_common.sha256_bytes(witness_bytes)

            if out_dir is not None:
                written: list[Path] = []
                try:
                    for fname, payload in (
                        ("streams.json", streams_bytes),
                        ("sends.jsonl", sends_bytes),
                        ("witness.json", witness_bytes),
                    ):
                        target = out_dir / fname
                        write_new_regular(target, payload)
                        written.append(target)
                except BaseException:
                    for path in written:
                        try:
                            path.unlink()
                        except OSError:
                            pass
                    raise

            self._closed = True
            return freeze_value(
                {
                    "schema_version": WITNESS_SCHEMA_VERSION,
                    "witness_kind": WITNESS_KIND,
                    "custodian_id": self._custodian_id,
                    "experiment_id": self._exp_id,
                    "batch_id": self._batch_id,
                    "observation_id": self._obs_id,
                    "executor_repo": self._executor,
                    "witness_ref": witness_ref,
                    "cutoff_ts": cutoff_ts,
                    "witness_manifest_sha256": witness_sha,
                    "streams_sha256": streams_sha,
                    "sends_sha256": sends_sha,
                    "observed_dispatches": observed_dispatches,
                    "stream_directory": stream_dir,
                    "zero_call_cells": zero_call_cells,
                }
            )
        finally:
            self._lock.release()


class ControlDispatcher:
    """Step-by-step M dispatcher wiring workspace, budget, witness, and A."""

    def __init__(
        self,
        *,
        workspace: ControlWorkspace,
        witness: ControlWitnessCustodian,
        producer_id: str,
    ) -> None:
        self._workspace = workspace
        self._witness = witness
        self._producer_id = _req_id(producer_id, "dispatcher.producer_id")

    @property
    def workspace(self) -> ControlWorkspace:
        return self._workspace

    @property
    def witness(self) -> ControlWitnessCustodian:
        return self._witness

    @property
    def producer_id(self) -> str:
        return self._producer_id

    def make_auth_observer(
        self,
        cell_id: str,
        run_id: str | None,
        *,
        clock_ts: Callable[[], str],
    ) -> Callable[[Row], None]:
        """Observer for IAM auth; records auth_calls with zero tool charge."""
        clean_cell = _req_id(cell_id, "auth.cell_id")
        clean_run = (
            _req_id(run_id, "auth.run_id") if run_id is not None else None
        )

        def _observe(ev: Row) -> None:
            if ev.get("request_kind") != "iam_auth":
                return
            if ev.get("phase") == "after_send":
                outcome = str(ev.get("outcome", "unknown"))
                if outcome not in _ALLOWED_OUTCOMES:
                    outcome = "unknown"
                self._workspace.record_auth_call(
                    clean_cell, clean_run, outcome, clock_ts()
                )

        return _observe

    def _record_witness_or_pause(
        self,
        *,
        cell_id: str,
        entry: Row,
    ) -> None:
        try:
            self._witness.record_send(entry)
        except BaseException:
            self._workspace.pause_cell(cell_id, reason="witness_write_failed")
            raise ControlError("witness_write_failed", "witness") from None

    def make_nl2sql_hooks(
        self,
        attempt: Row,
        *,
        clock_ts: Callable[[], str],
        permit: Row | None = None,
    ) -> tuple[Callable[[Row], Row], Callable[[Row], None]]:
        """Build narrow (authorize_send, observe_event) callbacks for A."""
        cell_id = _req_id(attempt.get("cell_id"), "attempt.cell_id")
        turn_id = _req_id(attempt.get("turn_id"), "attempt.turn_id")
        turn_seq = _req_int(
            attempt.get("turn_seq"), "attempt.turn_seq", minimum=1
        )
        run_id = _req_id(attempt.get("run_id"), "attempt.run_id")
        call_id = _req_id(attempt.get("call_id"), "attempt.call_id")
        attempt_no = _req_int(
            attempt.get("attempt_no"), "attempt.attempt_no", minimum=1
        )
        dispatch_id = _req_id(
            attempt.get("dispatch_id"), "attempt.dispatch_id"
        )
        stream_id = _req_id(
            attempt.get("stream_id", "stream-nl2sql-1"), "attempt.stream_id"
        )
        if permit is not None:
            if (
                not isinstance(permit, Mapping)
                or permit.get("dispatch_id") != dispatch_id
                or permit.get("cell_id") != cell_id
                or permit.get("run_id") != run_id
                or permit.get("call_id") != call_id
                or permit.get("attempt_no") != attempt_no
            ):
                raise ControlError("permit_mismatch", "permit") from None

        self._witness.register_stream(
            {
                "cell_id": cell_id,
                "producer_id": self._producer_id,
                "stream_id": stream_id,
            }
        )
        state: dict[str, Any] = {"consumed": False, "settled": False}

        def _authorize(req_meta: Row) -> Row:
            if req_meta.get("request_kind") == "iam_auth":
                return freeze_value({"authorized": True})
            self._witness.assert_writable()
            now_ts = clock_ts()
            active_permit = (
                permit
                if permit is not None
                else self._workspace.reserve(
                    {
                        "cell_id": cell_id,
                        "turn_id": turn_id,
                        "turn_seq": turn_seq,
                        "run_id": run_id,
                        "call_id": call_id,
                        "attempt_no": attempt_no,
                        "dispatch_id": dispatch_id,
                        "call_category": "nl2sql",
                        "counts_against_tool_budget": True,
                        "created_ts": now_ts,
                    }
                )
            )
            self._workspace.consume(active_permit, now_ts=now_ts)
            state["consumed"] = True
            return freeze_value(
                {
                    "authorized": True,
                    "dispatch_id": dispatch_id,
                }
            )

        def _observe(ev: Row) -> None:
            phase = ev.get("phase")
            if (
                phase == "after_send"
                and state["consumed"]
                and not state["settled"]
            ):
                confirmation = str(
                    ev.get("dispatch_confirmation", "send_unknown")
                )
                outcome = str(ev.get("outcome", "unknown"))
                err_reason = _sanitize_error_reason(ev.get("error_reason"))
                now_ts = clock_ts()
                self._record_witness_or_pause(
                    cell_id=cell_id,
                    entry={
                        "cell_id": cell_id,
                        "producer_id": self._producer_id,
                        "stream_id": stream_id,
                        "dispatch_id": dispatch_id,
                        "call_id": call_id,
                        "attempt_no": attempt_no,
                        "call_category": "nl2sql",
                        "dispatch_confirmation": confirmation,
                        "outcome": outcome,
                        "ts": now_ts,
                    },
                )
                self._workspace.settle(
                    {
                        "dispatch_id": dispatch_id,
                        "dispatch_confirmation": confirmation,
                        "outcome": outcome,
                        "settled_ts": now_ts,
                        "error_reason": err_reason,
                    }
                )
                state["settled"] = True
            elif phase == "response_parsed":
                obs_svc = ev.get("service_version")
                obs_snap = ev.get("data_snapshot_version")
                clean_svc = (
                    obs_svc.strip()
                    if isinstance(obs_svc, str) and obs_svc.strip()
                    else None
                )
                clean_snap = (
                    obs_snap.strip()
                    if isinstance(obs_snap, str) and obs_snap.strip()
                    else None
                )
                if (
                    self._workspace.expected_service_version is not None
                    and clean_svc is not None
                    and clean_svc != self._workspace.expected_service_version
                ):
                    self._workspace.record_drift(
                        cell_id,
                        reason="service_version_drift",
                        observed_service_version=clean_svc,
                    )
                if (
                    self._workspace.expected_data_snapshot_version is not None
                    and clean_snap is not None
                    and clean_snap
                    != self._workspace.expected_data_snapshot_version
                ):
                    self._workspace.record_drift(
                        cell_id,
                        reason="data_snapshot_drift",
                        observed_data_snapshot_version=clean_snap,
                    )

        return _authorize, _observe

    def dispatch(
        self,
        attempt: Row,
        send_fn: Callable[[], Mapping[str, Any]],
        *,
        clock_ts: Callable[[], str],
    ) -> Row:
        """Reserve, consume, send via send_fn, record witness, and settle."""
        cell_id = _req_id(attempt.get("cell_id"), "attempt.cell_id")
        turn_id = _req_id(attempt.get("turn_id"), "attempt.turn_id")
        turn_seq = _req_int(
            attempt.get("turn_seq"), "attempt.turn_seq", minimum=1
        )
        run_id = _req_id(attempt.get("run_id"), "attempt.run_id")
        call_id = _req_id(attempt.get("call_id"), "attempt.call_id")
        attempt_no = _req_int(
            attempt.get("attempt_no"), "attempt.attempt_no", minimum=1
        )
        dispatch_id = _req_id(
            attempt.get("dispatch_id"), "attempt.dispatch_id"
        )
        stream_id = _req_id(
            attempt.get("stream_id", "stream-nl2sql-1"), "attempt.stream_id"
        )
        self._witness.assert_writable()
        self._witness.register_stream(
            {
                "cell_id": cell_id,
                "producer_id": self._producer_id,
                "stream_id": stream_id,
            }
        )
        started_ts = clock_ts()
        permit = self._workspace.reserve(
            {
                "cell_id": cell_id,
                "turn_id": turn_id,
                "turn_seq": turn_seq,
                "run_id": run_id,
                "call_id": call_id,
                "attempt_no": attempt_no,
                "dispatch_id": dispatch_id,
                "call_category": "nl2sql",
                "counts_against_tool_budget": True,
                "created_ts": started_ts,
            }
        )
        self._workspace.consume(permit, now_ts=started_ts)

        response_payload: Mapping[str, Any] | None = None
        confirmation = "confirmed_sent"
        outcome = "succeeded"
        error_reason: str | None = None
        try:
            response_payload = send_fn()
            if not isinstance(response_payload, Mapping):
                outcome = "failed"
                error_reason = "invalid_response_type"
            else:
                st = str(response_payload.get("status", "ok"))
                if st in {"ok", "empty_rows", "header_only"}:
                    outcome = "succeeded"
                elif st in {"timed_out", "timeout"}:
                    confirmation = "send_unknown"
                    outcome = "timed_out"
                    error_reason = (
                        _sanitize_error_reason(
                            response_payload.get("error_reason")
                        )
                        or "timed_out"
                    )
                else:
                    outcome = "failed"
                    raw_err = response_payload.get("error_reason")
                    error_reason = (
                        _sanitize_error_reason(raw_err)
                        if raw_err is not None
                        else (_sanitize_error_reason(st) or "upstream_error")
                    )
        except TimeoutError:
            confirmation = "send_unknown"
            outcome = "timed_out"
            error_reason = "request_error:TimeoutError"
        except Exception as exc:
            confirmation = "send_unknown"
            outcome = "unknown"
            error_reason = _sanitize_error_reason(
                f"request_error:{type(exc).__name__}"
            )

        ended_ts = clock_ts()
        self._record_witness_or_pause(
            cell_id=cell_id,
            entry={
                "cell_id": cell_id,
                "producer_id": self._producer_id,
                "stream_id": stream_id,
                "dispatch_id": dispatch_id,
                "call_id": call_id,
                "attempt_no": attempt_no,
                "call_category": "nl2sql",
                "dispatch_confirmation": confirmation,
                "outcome": outcome,
                "ts": ended_ts,
            },
        )
        obs_svc = (
            response_payload.get("service_version")
            if isinstance(response_payload, Mapping)
            else None
        )
        obs_snap = (
            response_payload.get("data_snapshot_version")
            if isinstance(response_payload, Mapping)
            else None
        )
        summary = self._workspace.settle(
            {
                "dispatch_id": dispatch_id,
                "dispatch_confirmation": confirmation,
                "outcome": outcome,
                "settled_ts": ended_ts,
                "error_reason": error_reason,
                "observed_service_version": obs_svc,
                "observed_data_snapshot_version": obs_snap,
            }
        )
        return freeze_value(
            {
                "dispatch_id": dispatch_id,
                "call_id": call_id,
                "attempt_no": attempt_no,
                "dispatch_confirmation": confirmation,
                "outcome": outcome,
                "error_reason": error_reason,
                "started_ts": started_ts,
                "ended_ts": ended_ts,
                "response": (
                    thaw_value(response_payload)
                    if isinstance(response_payload, Mapping)
                    else None
                ),
                "budget_summary": thaw_value(summary),
            }
        )
