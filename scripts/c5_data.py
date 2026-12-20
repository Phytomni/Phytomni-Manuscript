"""Manuscript independent C5 NL2SQL control records, sealing, & regrading.

Strictly stdlib-only (plus ``scripts.audit_common``, ``scripts.c5_digests``,
and ``scripts.c5_control``) so the module imports cleanly under ``python -S``
without third-party or Bot dependencies. Implements Manuscript's private
control batch (``control-manifest.json`` + ``controls.jsonl``), four-layer
read-only regrading over saved materials, and strict separation from Bot
packs and independent egress witness files.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from decimal import Decimal, InvalidOperation
import errno
import hashlib
import math
import os
from pathlib import Path
import re
import stat
import sys
from types import MappingProxyType
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from scripts import audit_common
from scripts import c5_control
from scripts import c5_digests

Row = Mapping[str, Any]
Rows = tuple[Row, ...]

SCHEMA_VERSION = 1
EXECUTOR_REPO = "manuscript"
CONTROL_ORIGIN = "manuscript_control"
CONTROL_SCHEMA = "manuscript-nl2sql-control-v1"
CONTROL_DELIVERY_KIND = "manuscript_control"
CONTROL_PROTOCOL_VERSION = c5_control.CONTROL_PROTOCOL_VERSION
WITNESS_KIND = c5_control.WITNESS_KIND
EMPTY_SHA256 = (
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)
MAX_FILE_BYTES = 16 * 1024 * 1024

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$", re.ASCII)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$", re.ASCII)
_COMMIT_RE = re.compile(r"^[a-f0-9]{40}$", re.ASCII)
_TS_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$",
    re.ASCII,
)
_SQL_START_RE = re.compile(
    r"^(?:\s*(?:--[^\n]*\n|/\*.*?\*/))*\s*\(?\s*"
    r"(SELECT|WITH|SHOW|DESCRIBE|DESC|EXPLAIN|VALUES)\b",
    re.IGNORECASE | re.DOTALL,
)
_FORBIDDEN_BOT_KEYS = frozenset(
    {
        "bot_run_id",
        "bot_pack",
        "bot_workspace",
        "pack_manifest_sha256",
        "contract_manifest_sha256",
        "scenarios_file",
        "turns_file",
        "runs_file",
    }
)
_ALLOWED_INPUT_VARIANTS = frozenset({"original", "rewrite"})
_ALLOWED_OBS_MODES = frozenset({"observed", "synthetic", "unknown"})
_ALLOWED_PROGRESS = frozenset(
    {"not_run", "in_progress", "paused", "awaiting_reconciliation", "terminal"}
)
_ALLOWED_TERMINAL = frozenset(
    {"succeeded", "failed", "cancelled", "timed_out", "unknown"}
)
_ALLOWED_CONFIRMATIONS = frozenset(
    {"reserved_unconfirmed", "confirmed_sent", "proved_unsent", "send_unknown"}
)
_ALLOWED_OUTCOMES = frozenset(
    {"succeeded", "failed", "cancelled", "timed_out", "unknown", "unconfirmed"}
)
_ALLOWED_DELIVERY_FILES = frozenset(
    {"control-manifest.json", "controls.jsonl"}
)
_ALLOWED_WITNESS_FILES = frozenset(
    {"witness.json", "streams.json", "sends.jsonl"}
)

_CELL_INPUT_REQUIRED = frozenset(
    {
        "experiment_id",
        "cell_id",
        "scenario_id",
        "question_id",
        "replicate_id",
        "arm_id",
        "input_variant",
        "budget_policy",
    }
)
_CELL_INPUT_OPTIONAL = frozenset({"executor_repo"})
_BUDGET_POLICY_KEYS = frozenset(
    {"turn_tool_cap", "scenario_tool_cap", "max_turns", "unit"}
)
_RESULT_INPUT_KEYS = frozenset(
    {
        "executor_repo",
        "observation_mode",
        "progress_state",
        "terminal_status",
        "stop_or_unrun_reason",
        "turn_id",
        "turn_seq",
        "run_id",
        "business_attempt_no",
        "prior_run_id",
        "output_version",
        "output_digest",
        "input_digest",
        "input_variant",
        "service_version",
        "data_snapshot_version",
        "truncated",
        "full_result_verified",
        "auth_calls",
        "budget_violation",
        "attempts",
        "streams",
        "material_refs",
        "saved_result",
        "saved_evaluation_ref",
    }
)
_ATTEMPT_REQUIRED = frozenset(
    {
        "call_id",
        "attempt_no",
        "dispatch_id",
        "dispatch_confirmation",
        "outcome",
        "request_digest",
        "started_ts",
    }
)
_ATTEMPT_OPTIONAL = frozenset(
    {
        "call_category",
        "counts_against_tool_budget",
        "response_digest",
        "error_reason",
        "ended_ts",
    }
)
_ATTEMPT_SEALED_KEYS = _ATTEMPT_REQUIRED | _ATTEMPT_OPTIONAL
_STREAM_KEYS = frozenset({"cell_id", "producer_id", "stream_id", "last_seq"})
_MATERIAL_REF_KEYS = frozenset({"ref_id", "role", "sha256", "byte_length"})
_USAGE_KEYS = frozenset(
    {
        "tool_attempts_charged",
        "tool_attempts_pending",
        "auth_calls",
        "budget_violation",
    }
)
_SEALED_CONTROL_ROW_KEYS = frozenset(
    {
        "schema_version",
        "control_schema",
        "executor_repo",
        "origin",
        "experiment_id",
        "cell_id",
        "scenario_id",
        "question_id",
        "replicate_id",
        "arm_id",
        "input_variant",
        "observation_mode",
        "progress_state",
        "terminal_status",
        "stop_or_unrun_reason",
        "turn_id",
        "turn_seq",
        "run_id",
        "business_attempt_no",
        "prior_run_id",
        "output_version",
        "output_digest",
        "input_digest",
        "service_version",
        "data_snapshot_version",
        "truncated",
        "full_result_verified",
        "budget_policy",
        "usage",
        "attempts",
        "streams",
        "material_refs",
        "saved_evaluation_ref",
        "record_digest",
    }
)
_CONTROLS_FILE_KEYS = frozenset(
    {"filename", "row_count", "byte_length", "sha256"}
)
_MANIFEST_KEYS = frozenset(
    {
        "schema_version",
        "delivery_kind",
        "control_protocol_version",
        "executor_repo",
        "producer_commit_sha",
        "experiment_id",
        "plan_version",
        "plan_digest",
        "projection_digest",
        "observation_id",
        "prior_observation_manifest_sha256",
        "batch_id",
        "batch_revision",
        "prior_manifest_sha256",
        "revision_reason",
        "revision_evidence_refs",
        "changed_cell_ids",
        "authority_generation",
        "holder_ref",
        "cutoff_ts",
        "exported_ts",
        "corrected_ts",
        "assigned_cell_count",
        "assigned_cell_set_digest",
        "record_count",
        "stream_watermarks",
        "external_registration_ref",
        "witness_ref",
        "witness_manifest_sha256",
        "witness_custodian_id",
        "controls_file",
    }
)
_META_ALLOWED_KEYS = frozenset(
    {
        "executor_repo",
        "experiment_id",
        "plan_version",
        "plan_digest",
        "projection_digest",
        "observation_id",
        "prior_observation_manifest_sha256",
        "batch_id",
        "batch_revision",
        "prior_manifest_sha256",
        "revision_reason",
        "revision_evidence_refs",
        "changed_cell_ids",
        "authority_generation",
        "holder_ref",
        "cutoff_ts",
        "exported_ts",
        "corrected_ts",
        "producer_commit_sha",
        "external_registration_ref",
        "assigned_cell_ids",
    }
)
_REGISTRATION_KEYS = frozenset(
    {
        "schema_version",
        "delivery_kind",
        "experiment_id",
        "executor_repo",
        "observation_id",
        "batch_id",
        "batch_revision",
        "external_registration_ref",
        "control_manifest_sha256",
    }
)
_WITNESS_DOC_KEYS = frozenset(
    {
        "schema_version",
        "witness_kind",
        "custodian_id",
        "experiment_id",
        "batch_id",
        "observation_id",
        "executor_repo",
        "witness_ref",
        "cutoff_ts",
        "observed_dispatches",
        "stream_directory",
        "zero_call_cells",
        "streams_file",
        "sends_file",
    }
)
_STREAMS_DOC_KEYS = frozenset(
    {
        "schema_version",
        "witness_kind",
        "custodian_id",
        "experiment_id",
        "batch_id",
        "observation_id",
        "executor_repo",
        "cutoff_ts",
        "stream_directory",
        "zero_call_cells",
    }
)
_STREAMS_FILE_KEYS = frozenset({"filename", "byte_length", "sha256"})
_SENDS_FILE_KEYS = frozenset(
    {"filename", "row_count", "byte_length", "sha256"}
)
_SEND_ROW_KEYS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "batch_id",
        "executor_repo",
        "cell_id",
        "producer_id",
        "stream_id",
        "seq",
        "dispatch_id",
        "call_id",
        "attempt_no",
        "call_category",
        "dispatch_confirmation",
        "outcome",
        "ts",
    }
)

_FINAL_ANSWER_KEYS = (
    "Final_Answer",
    "final_answer",
    "Independent_Final_Answer",
    "independent_final_answer",
    "Agent_Answer",
    "agent_answer",
    "Model_Answer",
    "model_answer",
)
_EMPTY_FINAL_TEXTS = frozenset(
    {
        "[]",
        "()",
        "set()",
        "empty",
        "empty set",
        "no result",
        "no results",
        "none found",
        "0 rows",
    }
)
_MISSING = object()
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


class DataControlError(ValueError):
    """Sanitized control-data violation exposing only safe code and path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


def _freeze(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise DataControlError("invalid_float", "$") from None
        return value
    if isinstance(value, str):
        try:
            value.encode("utf-8", "strict")
        except UnicodeEncodeError:
            raise DataControlError("invalid_string", "$") from None
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise DataControlError("invalid_type", "$") from None
            out[k] = _freeze(v)
        return MappingProxyType(out)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    raise DataControlError("invalid_type", "$") from None


def _thaw(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise DataControlError("invalid_float", "$") from None
        return value
    if isinstance(value, Mapping):
        return {str(k): _thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    raise DataControlError("invalid_type", "$") from None


def _reject_bot_fields(value: Any, path: str) -> None:
    if isinstance(value, Mapping):
        for k, v in value.items():
            if isinstance(k, str):
                low = k.lower()
                if low.startswith("bot_") or low in _FORBIDDEN_BOT_KEYS:
                    raise DataControlError("forbidden_bot_field", path) from (
                        None
                    )
            _reject_bot_fields(v, path)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_bot_fields(item, path)


def _req_closed(
    obj: Any,
    required: frozenset[str],
    path: str,
    *,
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping) or not all(
        isinstance(k, str) for k in obj
    ):
        raise DataControlError("invalid_type", path) from None
    keys = set(obj.keys())
    if keys - (required | optional):
        raise DataControlError("unexpected_field", path) from None
    missing = sorted(required - keys)
    if missing:
        raise DataControlError(
            "missing_field", f"{path}.{missing[0]}"
        ) from None
    return obj


def _req_id(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise DataControlError("invalid_id", path) from None
    return value


def _req_sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise DataControlError("invalid_sha256", path) from None
    return value


def _req_commit(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _COMMIT_RE.fullmatch(value):
        raise DataControlError("invalid_commit_sha", path) from None
    return value


def _req_ts(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _TS_RE.fullmatch(value):
        raise DataControlError("invalid_timestamp", path) from None
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError:
        raise DataControlError("invalid_timestamp", path) from None
    return value


def _req_int(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DataControlError("invalid_type", path) from None
    if value < minimum:
        raise DataControlError("invalid_value", path) from None
    return value


def _req_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise DataControlError("invalid_type", path) from None
    return value


def _req_tol(value: Any, default: float, path: str) -> float:
    val = default if value is None else value
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise DataControlError("invalid_tolerance", path) from None
    num = float(val)
    if not math.isfinite(num) or num < 0.0:
        raise DataControlError("invalid_tolerance", path) from None
    return num


def _req_non_empty_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DataControlError("invalid_value", path) from None
    try:
        value.encode("utf-8", "strict")
    except UnicodeEncodeError:
        raise DataControlError("invalid_string", path) from None
    return value


def _opt_non_empty_str(value: Any, path: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise DataControlError("invalid_value", path) from None
    try:
        value.encode("utf-8", "strict")
    except UnicodeEncodeError:
        raise DataControlError("invalid_string", path) from None
    return value.strip()


# ---------------------------------------------------------------------------
# Pure stdlib read-only four-layer grading (parity with DataAgent judge_saved)
# ---------------------------------------------------------------------------


def _parse_query_data(
    query_data: Any,
) -> tuple[str, list[tuple[Any, ...]], Any]:
    if query_data == "NA":
        return "service_failure", [], "NA"
    if not isinstance(query_data, (list, tuple)):
        return "parse_error", [], "NA"
    if len(query_data) == 0:
        return "header_only", [], "NA"
    if not isinstance(query_data[0], (list, tuple)):
        return "parse_error", [], "NA"
    if len(query_data) == 1:
        return "header_only", [], "NA"
    parsed_rows: list[tuple[Any, ...]] = []
    for row in query_data[1:]:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            return "parse_error", [], "NA"
        row_values: list[Any] = []
        for cell in row:
            if not isinstance(cell, Mapping) or "cell_value" not in cell:
                return "parse_error", [], "NA"
            row_values.append(cell["cell_value"])
        parsed_rows.append(tuple(row_values))
    return "ok", parsed_rows, parsed_rows[0][0]


def _has_sql_text(sql_text: Any) -> bool:
    return (
        isinstance(sql_text, str)
        and bool(sql_text.strip())
        and sql_text.strip() != "Failure"
    )


def _safe_eval_ast(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)
    if isinstance(node, ast.Constant):
        if (
            isinstance(node.value, (str, int, float, bool))
            or node.value is None
        ):
            return node.value
        raise ValueError("unsupported constant")
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub)
    ):
        operand = _safe_eval_ast(node.operand)
        if isinstance(operand, bool) or not isinstance(operand, (int, float)):
            raise ValueError("unsupported unary")
        return operand if isinstance(node.op, ast.UAdd) else -operand
    if isinstance(node, ast.List):
        return [_safe_eval_ast(elt) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_safe_eval_ast(elt) for elt in node.elts)
    if isinstance(node, ast.Set):
        return {_safe_eval_ast(elt) for elt in node.elts}
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Decimal"
    ):
        if len(node.args) != 1 or node.keywords:
            raise ValueError("unsupported decimal call")
        arg = _safe_eval_ast(node.args[0])
        if isinstance(arg, bool) or not isinstance(arg, (str, int, float)):
            raise ValueError("unsupported decimal arg")
        try:
            return Decimal(str(arg))
        except InvalidOperation:
            raise ValueError("invalid decimal") from None
    raise ValueError("unsupported ast")


def _parse_gold_value(raw: Any) -> Any:
    if raw is None:
        return _MISSING
    if isinstance(raw, float) and math.isnan(raw):
        return _MISSING
    if isinstance(
        raw, (list, tuple, set, int, float, Decimal)
    ) and not isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return _MISSING
        if text.startswith(("[", "(", "{", "Decimal(")):
            try:
                return _safe_eval_ast(ast.parse(text, mode="eval"))
            except (SyntaxError, ValueError):
                return text
        return text
    return raw


def _to_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        num = float(val)
        return num if math.isfinite(num) else None
    if isinstance(val, Decimal):
        if not val.is_finite():
            return None
        num = float(val)
        return num if math.isfinite(num) else None
    if isinstance(val, str):
        text = val.strip()
        if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
            text = text[1:-1].strip()
        if not text:
            return None
        try:
            dec = Decimal(text)
        except InvalidOperation:
            return None
        if not dec.is_finite():
            return None
        num = float(dec)
        return num if math.isfinite(num) else None
    return None


def _is_numeric(val: Any) -> bool:
    return _to_finite_float(val) is not None


def _numbers_match(
    actual: Any,
    expected: Any,
    *,
    abs_tol: float = 1e-6,
    rel_tol: float = 1e-4,
) -> bool:
    a_num = _to_finite_float(actual)
    b_num = _to_finite_float(expected)
    if a_num is None or b_num is None:
        return False
    return math.isclose(a_num, b_num, rel_tol=rel_tol, abs_tol=abs_tol)


def _norm_text(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    text = str(val).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()
    return re.sub(r"\s+", " ", text).casefold()


def _cell_matches(
    cell_val: Any,
    expected_val: Any,
    *,
    abs_tol: float = 1e-6,
    rel_tol: float = 1e-4,
) -> bool:
    if expected_val is None:
        return cell_val is None
    if not isinstance(expected_val, str) and _is_numeric(expected_val):
        if _numbers_match(
            cell_val, expected_val, abs_tol=abs_tol, rel_tol=rel_tol
        ):
            return True
    norm_cell = _norm_text(cell_val)
    norm_exp = _norm_text(expected_val)
    if norm_cell is None or norm_exp is None:
        return False
    return norm_cell == norm_exp


def _row_matches(
    actual_row: tuple[Any, ...],
    expected_row: tuple[Any, ...],
    *,
    abs_tol: float = 1e-6,
    rel_tol: float = 1e-4,
) -> bool:
    if len(actual_row) < len(expected_row):
        return False
    if len(expected_row) == 1:
        target = expected_row[0]
        return any(
            _cell_matches(c, target, abs_tol=abs_tol, rel_tol=rel_tol)
            for c in actual_row
        )
    candidates: list[list[int]] = []
    for target in expected_row:
        cols = [
            idx
            for idx, cell in enumerate(actual_row)
            if _cell_matches(cell, target, abs_tol=abs_tol, rel_tol=rel_tol)
        ]
        if not cols:
            return False
        candidates.append(cols)
    order = sorted(range(len(expected_row)), key=lambda i: len(candidates[i]))
    used: set[int] = set()

    def _assign(pos: int) -> bool:
        if pos == len(order):
            return True
        idx = order[pos]
        for col in candidates[idx]:
            if col not in used:
                used.add(col)
                if _assign(pos + 1):
                    return True
                used.remove(col)
        return False

    return _assign(0)


def _token_boundary_match(text: str, candidate: str) -> bool:
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(candidate)}(?![A-Za-z0-9_])"
    return bool(re.search(pattern, text, flags=re.IGNORECASE))


def _build_gold_spec(saved: Row, rule: Row) -> dict[str, Any]:
    raw_gold: Any = _MISSING
    for key in ("expected", "answer", "gold", "standard_answer"):
        if key in rule:
            raw_gold = rule[key]
            break
    final_answer: Any = _MISSING
    for key in _FINAL_ANSWER_KEYS:
        if key in saved:
            val = saved[key]
            if val is None or (isinstance(val, float) and math.isnan(val)):
                continue
            if isinstance(val, str) and not val.strip():
                continue
            final_answer = val
            break

    gold = _parse_gold_value(raw_gold)
    task_norm = str(
        rule.get("rule_type") or rule.get("type") or ""
    ).strip().casefold()
    abs_tol = _req_tol(rule.get("abs_tol"), 1e-6, "rule.abs_tol")
    rel_tol = _req_tol(rule.get("rel_tol"), 1e-4, "rule.rel_tol")
    exact_set = _req_bool(rule.get("exact_set", True), "rule.exact_set")
    allow_multi_row = _req_bool(
        rule.get("allow_multi_row", False), "rule.allow_multi_row"
    )
    raw_aliases = rule.get("aliases", ())
    if isinstance(raw_aliases, (str, bytes)) or not isinstance(
        raw_aliases, Sequence
    ):
        raise DataControlError("invalid_type", "rule.aliases") from None
    aliases = list(raw_aliases)

    if gold is _MISSING and task_norm != "empty_set":
        return {"has_gold": False, "final_answer": final_answer}

    if task_norm == "empty_set" or (
        isinstance(gold, (list, tuple, set)) and len(gold) == 0
    ):
        return {
            "has_gold": True,
            "mode": "empty_set",
            "abs_tol": abs_tol,
            "rel_tol": rel_tol,
            "final_answer": final_answer,
        }

    valid_modes = {"entity", "set", "numeric", "empty_set"}
    mode = task_norm if task_norm in valid_modes else None
    expected_rows: list[tuple[Any, ...]] = []
    scalar: Any = gold

    if isinstance(gold, set):
        mode = mode or "set"
        expected_rows = [
            item if isinstance(item, tuple) else (item,) for item in gold
        ]
    elif isinstance(gold, (list, tuple)):
        items = list(gold)
        if all(isinstance(item, (list, tuple)) for item in items):
            row_tuples = [tuple(item) for item in items]
            if (
                len(row_tuples) == 1
                and len(row_tuples[0]) == 1
                and mode != "set"
            ):
                scalar = row_tuples[0][0]
                if mode is None:
                    is_num = (
                        not isinstance(scalar, str) and _is_numeric(scalar)
                    )
                    mode = "numeric" if is_num else "entity"
                expected_rows = row_tuples
            else:
                mode = mode or "set"
                expected_rows = row_tuples
        elif len(items) == 1 and mode != "set":
            scalar = items[0]
            if mode is None:
                is_num = not isinstance(scalar, str) and _is_numeric(scalar)
                mode = "numeric" if is_num else "entity"
            expected_rows = [(scalar,)]
        else:
            mode = mode or "set"
            expected_rows = [(item,) for item in items]
    else:
        if mode == "set" and isinstance(gold, str):
            parts = [p.strip() for p in re.split(r"[,;|]", gold) if p.strip()]
            expected_rows = [(p,) for p in parts]
        else:
            if mode is None:
                if task_norm in {"sequence length count"} or (
                    not isinstance(gold, str) and _is_numeric(gold)
                ):
                    mode = "numeric"
                else:
                    mode = "entity"
            expected_rows = [(scalar,)]

    return {
        "has_gold": True,
        "mode": mode,
        "scalar": scalar,
        "aliases": aliases,
        "expected_rows": expected_rows,
        "abs_tol": abs_tol,
        "rel_tol": rel_tol,
        "exact_set": exact_set,
        "allow_multi_row": allow_multi_row,
        "final_answer": final_answer,
    }


def _eval_result_spec(
    spec: dict[str, Any],
    parsed_rows: list[tuple[Any, ...]],
    shape_status: str,
) -> bool | None:
    if not spec["has_gold"]:
        return None
    if shape_status == "parse_error":
        return None
    if shape_status == "service_failure":
        return False
    mode = spec["mode"]
    if mode == "empty_set":
        return shape_status == "header_only"
    if shape_status == "header_only":
        return False
    abs_tol = spec["abs_tol"]
    rel_tol = spec["rel_tol"]
    if mode == "entity":
        targets = [spec["scalar"], *spec["aliases"]]
        return any(
            _cell_matches(cell, target, abs_tol=abs_tol, rel_tol=rel_tol)
            for row in parsed_rows
            for cell in row
            for target in targets
        )
    if mode == "numeric":
        target = spec["scalar"]
        if not spec["allow_multi_row"] and len(parsed_rows) != 1:
            return False
        rows = parsed_rows if spec["allow_multi_row"] else parsed_rows[:1]
        return any(
            _numbers_match(cell, target, abs_tol=abs_tol, rel_tol=rel_tol)
            for row in rows
            for cell in row
        )
    expected_rows = spec["expected_rows"]
    if not all(
        any(
            _row_matches(act, exp, abs_tol=abs_tol, rel_tol=rel_tol)
            for act in parsed_rows
        )
        for exp in expected_rows
    ):
        return False
    if spec["exact_set"]:
        return all(
            any(
                _row_matches(act, exp, abs_tol=abs_tol, rel_tol=rel_tol)
                for exp in expected_rows
            )
            for act in parsed_rows
        )
    return True


def _eval_answer_spec(spec: dict[str, Any]) -> bool | None:
    final_answer = spec.get("final_answer", _MISSING)
    if final_answer is _MISSING or not spec["has_gold"]:
        return None
    mode = spec["mode"]
    abs_tol = spec["abs_tol"]
    rel_tol = spec["rel_tol"]
    if mode == "empty_set":
        parsed = _parse_gold_value(final_answer)
        if isinstance(parsed, (list, tuple, set)) and len(parsed) == 0:
            return True
        return _norm_text(final_answer) in _EMPTY_FINAL_TEXTS
    if mode == "numeric":
        if _numbers_match(
            final_answer, spec["scalar"], abs_tol=abs_tol, rel_tol=rel_tol
        ):
            return True
        if isinstance(final_answer, str):
            tokens = re.findall(
                r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", final_answer
            )
            return any(
                _numbers_match(
                    tok, spec["scalar"], abs_tol=abs_tol, rel_tol=rel_tol
                )
                for tok in tokens
            )
        return False
    if mode == "entity":
        targets = [spec["scalar"], *spec["aliases"]]
        for target in targets:
            if _cell_matches(
                final_answer, target, abs_tol=abs_tol, rel_tol=rel_tol
            ):
                return True
            if isinstance(final_answer, str) and target is not None:
                norm_target = str(target).strip()
                if norm_target and _token_boundary_match(
                    final_answer, norm_target
                ):
                    return True
        return False
    parsed = _parse_gold_value(final_answer)
    if isinstance(parsed, (list, tuple, set)):
        parsed_rows = [
            tuple(item) if isinstance(item, (list, tuple)) else (item,)
            for item in parsed
        ]
        status = "ok" if parsed_rows else "header_only"
        return _eval_result_spec(spec, parsed_rows, status)
    if isinstance(final_answer, str):
        for exp_row in spec["expected_rows"]:
            if not all(
                val is not None
                and _token_boundary_match(final_answer, str(val).strip())
                for val in exp_row
            ):
                return False
        return True
    return False


def _judge_sql_validity(
    sql_text: Any,
    raw_status: str,
    sql_validation: Any,
    required_method: str | None,
) -> tuple[int | None, str, str | None, str | None, str | None]:
    if isinstance(sql_text, str):
        try:
            sql_bytes = sql_text.encode("utf-8", "strict")
        except UnicodeEncodeError:
            raise DataControlError(
                "invalid_sql_text", "saved.sql_text"
            ) from None
    else:
        sql_bytes = None
    has_text = _has_sql_text(sql_text)
    if isinstance(sql_validation, Mapping):
        method = sql_validation.get("method")
        verdict = sql_validation.get("verdict")
        ev_digest = sql_validation.get("evidence_digest")
        sql_digest = sql_validation.get("sql_digest")
        reason = sql_validation.get("reason")
        method_ok = isinstance(method, str) and bool(method.strip())
        if required_method is not None:
            method_ok = method_ok and method == required_method
        digest_ok = (
            sql_bytes is not None
            and isinstance(ev_digest, str)
            and bool(_SHA256_RE.fullmatch(ev_digest))
            and isinstance(sql_digest, str)
            and bool(_SHA256_RE.fullmatch(sql_digest))
        )
        if digest_ok and sql_bytes is not None:
            actual = hashlib.sha256(sql_bytes).hexdigest()
            digest_ok = actual == sql_digest
        if method_ok and digest_ok and verdict in {
            "valid",
            "invalid",
            "unknown",
        }:
            if verdict == "valid":
                if not has_text or not _SQL_START_RE.match(sql_text):
                    return (
                        None,
                        "unknown",
                        method,
                        ev_digest,
                        "sql_evidence_text_conflict",
                    )
                return 1, "valid", method, ev_digest, None
            if verdict == "invalid":
                clean_r = (
                    reason
                    if isinstance(reason, str) and reason.strip()
                    else "explicit_invalid_sql"
                )
                return 0, "invalid", method, ev_digest, clean_r
            clean_r = (
                reason
                if isinstance(reason, str) and reason.strip()
                else "sql_validity_unknown"
            )
            return None, "unknown", method, ev_digest, clean_r

    if not has_text:
        if raw_status in {"no_sql", "ok", "empty_rows", "header_only"}:
            return 0, "invalid", None, None, "no_sql"
        return None, "unknown", None, None, f"{raw_status}_no_sql"

    return None, "unknown", None, None, "missing_sql_validity_evidence"


def _judge_saved_pure(saved: Row, rule: Row) -> Row:
    input_variant = saved.get("input_variant")
    if input_variant not in _ALLOWED_INPUT_VARIANTS:
        raise DataControlError(
            "invalid_input_variant", "saved.input_variant"
        ) from None
    expected_variant = rule.get("expected_input_variant")
    if expected_variant is not None and expected_variant != input_variant:
        raise DataControlError(
            "input_variant_mismatch", "rule.expected_input_variant"
        ) from None

    rule_version = _req_non_empty_str(
        rule.get("rule_version", "nl2sql-regrade-v1"), "rule.rule_version"
    )
    raw_method = rule.get("sql_validity_method")
    required_method = (
        raw_method.strip()
        if isinstance(raw_method, str) and raw_method.strip()
        else None
    )
    sql_text = saved.get("sql_text")
    has_text = _has_sql_text(sql_text)
    raw_status = (
        str(saved.get("execution_status") or saved.get("status") or "unknown")
        .strip()
        .lower()
    )
    if raw_status == "timeout":
        raw_status = "timed_out"
    elif raw_status == "service_error":
        raw_status = "service_failure"

    (
        sql_valid,
        sql_valid_status,
        sql_valid_method,
        sql_valid_ev_digest,
        sql_valid_reason,
    ) = _judge_sql_validity(
        sql_text, raw_status, saved.get("sql_validation"), required_method
    )

    parsed_rows: list[tuple[Any, ...]] = []
    shape_status = raw_status
    if raw_status in {"not_run", "unknown", "send_unknown", "unconfirmed"}:
        executed: int | None = None
        executed_status = raw_status
    elif raw_status in {
        "timed_out",
        "service_failure",
        "no_sql",
        "parse_error",
        "authorization_denied",
        "failed",
        "cancelled",
    }:
        executed = 0
        executed_status = raw_status
    elif not has_text:
        executed = 0
        executed_status = "no_sql"
        shape_status = "no_sql"
    elif raw_status in {"ok", "empty_rows", "header_only"}:
        shape_status, parsed_rows, _ = _parse_query_data(
            saved.get("query_data")
        )
        if shape_status in {"ok", "header_only"}:
            executed = 1
            executed_status = (
                "empty_rows" if shape_status == "header_only" else "ok"
            )
        else:
            executed = 0
            executed_status = shape_status
    else:
        executed = None
        executed_status = "unknown"

    spec = _build_gold_spec(saved, rule)
    truncated = _req_bool(saved.get("truncated", False), "saved.truncated")
    full_raw = saved.get("full_result_verified")
    if full_raw is None:
        full_verified = not truncated
    else:
        full_verified = _req_bool(full_raw, "saved.full_result_verified")
    if truncated and full_verified:
        raise DataControlError(
            "conflicting_truncation_flags", "saved"
        ) from None

    result_ok: int | None
    result_status: str
    result_reason: str | None
    if not spec["has_gold"]:
        result_ok, result_status, result_reason = (
            None,
            "unknown",
            "missing_gold",
        )
    elif truncated or not full_verified:
        result_ok, result_status, result_reason = (
            None,
            "unverified",
            "truncated_display_only",
        )
    elif executed is None:
        result_ok, result_status, result_reason = (
            None,
            "unknown",
            executed_status,
        )
    elif executed == 0:
        if executed_status == "parse_error":
            result_ok, result_status, result_reason = (
                None,
                "unknown",
                "parse_error",
            )
        else:
            result_ok, result_status, result_reason = (
                0,
                "incorrect",
                executed_status,
            )
    else:
        verdict = _eval_result_spec(spec, parsed_rows, shape_status)
        if verdict is None:
            result_ok, result_status, result_reason = (
                None,
                "unknown",
                "unscorable",
            )
        elif verdict:
            result_ok, result_status, result_reason = 1, "correct", None
        else:
            result_ok, result_status, result_reason = (
                0,
                "incorrect",
                "result_mismatch",
            )

    answer_ok: int | None
    answer_status: str
    answer_reason: str | None
    if not spec["has_gold"]:
        answer_ok, answer_status, answer_reason = (
            None,
            "unknown",
            "missing_gold",
        )
    elif spec["final_answer"] is _MISSING:
        answer_ok, answer_status, answer_reason = (
            None,
            "unknown",
            "missing_final_answer",
        )
    else:
        ans_verdict = _eval_answer_spec(spec)
        if ans_verdict is None:
            answer_ok, answer_status, answer_reason = (
                None,
                "unknown",
                "unscorable",
            )
        elif ans_verdict:
            answer_ok, answer_status, answer_reason = 1, "correct", None
        else:
            answer_ok, answer_status, answer_reason = (
                0,
                "incorrect",
                "answer_mismatch",
            )

    svc_ver = _opt_non_empty_str(
        saved.get("service_version"), "saved.service_version"
    )
    snap_ver = _opt_non_empty_str(
        saved.get("data_snapshot_version"), "saved.data_snapshot_version"
    )
    reasons: list[str] = []
    if svc_ver is None:
        reasons.append("missing_service_version")
    if snap_ver is None:
        reasons.append("missing_data_snapshot_version")
    if truncated or not full_verified:
        reasons.append("truncated_display_only")
    obs_mode = saved.get("observation_mode")
    if obs_mode is None:
        reasons.append("missing_observation_mode")
    elif obs_mode == "observed":
        pass
    elif obs_mode == "synthetic":
        reasons.append("synthetic_observation")
    elif obs_mode == "unknown":
        reasons.append("unknown_observation_mode")
    else:
        raise DataControlError(
            "invalid_observation_mode", "saved.observation_mode"
        ) from None
    non_attr = tuple(sorted(set(reasons)))

    return _freeze(
        {
            "rule_version": rule_version,
            "input_variant": input_variant,
            "sql_text_present": has_text,
            "sql_valid": sql_valid,
            "sql_valid_status": sql_valid_status,
            "sql_valid_method": sql_valid_method,
            "sql_valid_evidence_digest": sql_valid_ev_digest,
            "sql_valid_reason": sql_valid_reason,
            "executed": executed,
            "executed_status": executed_status,
            "result_ok": result_ok,
            "result_status": result_status,
            "result_reason": result_reason,
            "answer_ok": answer_ok,
            "answer_status": answer_status,
            "answer_reason": answer_reason,
            "truncated": truncated,
            "full_result_verified": full_verified,
            "service_version": svc_ver,
            "data_snapshot_version": snap_ver,
            "attribution_eligible": len(non_attr) == 0,
            "non_attributable_reasons": non_attr,
            "new_dispatches": 0,
        }
    )


# ---------------------------------------------------------------------------
# Public Control Record, Regrade, Sealing, & Reading APIs
# ---------------------------------------------------------------------------


def _validate_attempt(
    raw: Any, path: str, *, require_all_keys: bool = False
) -> dict[str, Any]:
    _reject_bot_fields(raw, path)
    if require_all_keys:
        obj = _req_closed(raw, _ATTEMPT_SEALED_KEYS, path)
    else:
        obj = _req_closed(
            raw, _ATTEMPT_REQUIRED, path, optional=_ATTEMPT_OPTIONAL
        )
    conf = obj.get("dispatch_confirmation")
    if conf not in _ALLOWED_CONFIRMATIONS:
        raise DataControlError(
            "invalid_confirmation", f"{path}.dispatch_confirmation"
        ) from None
    outcome = obj.get("outcome")
    if outcome not in _ALLOWED_OUTCOMES:
        raise DataControlError("invalid_outcome", f"{path}.outcome") from None
    counts = _req_bool(
        obj.get("counts_against_tool_budget", True),
        f"{path}.counts_against_tool_budget",
    )
    if conf == "proved_unsent" and outcome == "succeeded":
        raise DataControlError("invalid_outcome", f"{path}.outcome") from None
    resp_dig = obj.get("response_digest")
    if resp_dig is not None:
        resp_dig = _req_sha256(resp_dig, f"{path}.response_digest")
    ended_ts = obj.get("ended_ts")
    if ended_ts is not None:
        ended_ts = _req_ts(ended_ts, f"{path}.ended_ts")
    return {
        "call_id": _req_id(obj.get("call_id"), f"{path}.call_id"),
        "attempt_no": _req_int(
            obj.get("attempt_no"), f"{path}.attempt_no", minimum=1
        ),
        "dispatch_id": _req_id(obj.get("dispatch_id"), f"{path}.dispatch_id"),
        "call_category": _req_id(
            obj.get("call_category", "nl2sql"), f"{path}.call_category"
        ),
        "counts_against_tool_budget": counts,
        "dispatch_confirmation": conf,
        "outcome": outcome,
        "request_digest": _req_sha256(
            obj.get("request_digest"), f"{path}.request_digest"
        ),
        "response_digest": resp_dig,
        "error_reason": _opt_non_empty_str(
            obj.get("error_reason"), f"{path}.error_reason"
        ),
        "started_ts": _req_ts(obj.get("started_ts"), f"{path}.started_ts"),
        "ended_ts": ended_ts,
    }


def _validate_stream(raw: Any, cell_id: str, path: str) -> dict[str, Any]:
    _reject_bot_fields(raw, path)
    obj = _req_closed(raw, _STREAM_KEYS, path)
    s_cell = _req_id(obj["cell_id"], f"{path}.cell_id")
    if s_cell != cell_id:
        raise DataControlError("cell_mismatch", f"{path}.cell_id") from None
    return {
        "cell_id": s_cell,
        "producer_id": _req_id(obj["producer_id"], f"{path}.producer_id"),
        "stream_id": _req_id(obj["stream_id"], f"{path}.stream_id"),
        "last_seq": _req_int(obj["last_seq"], f"{path}.last_seq"),
    }


def _validate_material_ref(raw: Any, path: str) -> dict[str, Any]:
    _reject_bot_fields(raw, path)
    obj = _req_closed(raw, _MATERIAL_REF_KEYS, path)
    return {
        "ref_id": _req_id(obj["ref_id"], f"{path}.ref_id"),
        "role": _req_id(obj["role"], f"{path}.role"),
        "sha256": _req_sha256(obj["sha256"], f"{path}.sha256"),
        "byte_length": _req_int(obj["byte_length"], f"{path}.byte_length"),
    }


def record_control(cell: Row, result: Row) -> Row:
    """Validate and freeze one Manuscript NL2SQL control record.

    Never accepts or emits ``bot_*`` or Bot-pack fields. Covers both
    executed cells and explicit ``not_run`` dispositions.
    """
    _reject_bot_fields(cell, "cell")
    _reject_bot_fields(result, "result")
    cell_obj = _req_closed(
        cell, _CELL_INPUT_REQUIRED, "cell", optional=_CELL_INPUT_OPTIONAL
    )
    res_obj = _req_closed(
        result, frozenset(), "result", optional=_RESULT_INPUT_KEYS
    )

    exec_repo = cell_obj.get("executor_repo", EXECUTOR_REPO)
    if exec_repo != EXECUTOR_REPO:
        raise DataControlError(
            "invalid_executor", "cell.executor_repo"
        ) from None
    res_exec = res_obj.get("executor_repo", EXECUTOR_REPO)
    if res_exec != EXECUTOR_REPO:
        raise DataControlError(
            "invalid_executor", "result.executor_repo"
        ) from None

    experiment_id = _req_id(cell_obj["experiment_id"], "cell.experiment_id")
    cell_id = _req_id(cell_obj["cell_id"], "cell.cell_id")
    scenario_id = _req_id(cell_obj["scenario_id"], "cell.scenario_id")
    question_id = _req_id(cell_obj["question_id"], "cell.question_id")
    replicate_id = _req_id(cell_obj["replicate_id"], "cell.replicate_id")
    arm_id = _req_id(cell_obj["arm_id"], "cell.arm_id")

    cell_variant = cell_obj["input_variant"]
    if cell_variant not in _ALLOWED_INPUT_VARIANTS:
        raise DataControlError(
            "invalid_input_variant", "cell.input_variant"
        ) from None
    res_variant = res_obj.get("input_variant", cell_variant)
    if res_variant != cell_variant:
        raise DataControlError(
            "input_variant_mismatch", "result.input_variant"
        ) from None

    bp = _req_closed(
        cell_obj["budget_policy"], _BUDGET_POLICY_KEYS, "cell.budget_policy"
    )
    if bp["unit"] != "actual_outbound_attempt":
        raise DataControlError(
            "invalid_budget_unit", "cell.budget_policy.unit"
        ) from None
    budget_policy = {
        "turn_tool_cap": _req_int(
            bp["turn_tool_cap"], "cell.budget_policy.turn_tool_cap"
        ),
        "scenario_tool_cap": _req_int(
            bp["scenario_tool_cap"], "cell.budget_policy.scenario_tool_cap"
        ),
        "max_turns": _req_int(
            bp["max_turns"], "cell.budget_policy.max_turns", minimum=1
        ),
        "unit": "actual_outbound_attempt",
    }

    obs_mode = res_obj.get("observation_mode")
    if obs_mode not in _ALLOWED_OBS_MODES:
        raise DataControlError(
            "invalid_observation_mode", "result.observation_mode"
        ) from None
    progress = res_obj.get("progress_state")
    if progress not in _ALLOWED_PROGRESS:
        raise DataControlError(
            "invalid_progress_state", "result.progress_state"
        ) from None
    term_status = res_obj.get("terminal_status")
    if progress == "terminal":
        if term_status not in _ALLOWED_TERMINAL:
            raise DataControlError(
                "invalid_terminal_status", "result.terminal_status"
            ) from None
    elif term_status is not None:
        raise DataControlError(
            "unexpected_terminal_status", "result.terminal_status"
        ) from None

    stop_reason = _opt_non_empty_str(
        res_obj.get("stop_or_unrun_reason"), "result.stop_or_unrun_reason"
    )

    raw_attempts = res_obj.get("attempts", ())
    if isinstance(raw_attempts, (str, bytes)) or not isinstance(
        raw_attempts, Sequence
    ):
        raise DataControlError("invalid_type", "result.attempts") from None
    attempts_list: list[dict[str, Any]] = []
    seen_disp: set[str] = set()
    seen_call_att: set[tuple[str, int]] = set()
    for idx, item in enumerate(raw_attempts):
        clean_att = _validate_attempt(item, f"result.attempts[{idx}]")
        if clean_att["dispatch_id"] in seen_disp:
            raise DataControlError(
                "duplicate_dispatch_id",
                f"result.attempts[{idx}].dispatch_id",
            ) from None
        ca_key = (clean_att["call_id"], clean_att["attempt_no"])
        if ca_key in seen_call_att:
            raise DataControlError(
                "duplicate_attempt", f"result.attempts[{idx}]"
            ) from None
        seen_disp.add(clean_att["dispatch_id"])
        seen_call_att.add(ca_key)
        attempts_list.append(clean_att)
    attempts = sorted(
        attempts_list,
        key=lambda a: (a["call_id"], a["attempt_no"], a["dispatch_id"]),
    )

    raw_streams = res_obj.get("streams", ())
    if isinstance(raw_streams, (str, bytes)) or not isinstance(
        raw_streams, Sequence
    ):
        raise DataControlError("invalid_type", "result.streams") from None
    streams_list: list[dict[str, Any]] = []
    seen_streams: set[tuple[str, str]] = set()
    for idx, item in enumerate(raw_streams):
        clean_st = _validate_stream(item, cell_id, f"result.streams[{idx}]")
        skey = (clean_st["producer_id"], clean_st["stream_id"])
        if skey in seen_streams:
            raise DataControlError(
                "duplicate_stream", f"result.streams[{idx}]"
            ) from None
        seen_streams.add(skey)
        streams_list.append(clean_st)
    streams = sorted(
        streams_list,
        key=lambda s: (s["producer_id"], s["stream_id"]),
    )

    raw_mats = res_obj.get("material_refs", ())
    if isinstance(raw_mats, (str, bytes)) or not isinstance(
        raw_mats, Sequence
    ):
        raise DataControlError(
            "invalid_type", "result.material_refs"
        ) from None
    material_refs = sorted(
        (
            _validate_material_ref(item, f"result.material_refs[{i}]")
            for i, item in enumerate(raw_mats)
        ),
        key=lambda m: (m["role"], m["ref_id"]),
    )

    auth_calls = _req_int(res_obj.get("auth_calls", 0), "result.auth_calls")
    charged = sum(
        1
        for a in attempts
        if a["counts_against_tool_budget"]
        and a["dispatch_confirmation"] == "confirmed_sent"
    )
    pending = sum(
        1
        for a in attempts
        if a["counts_against_tool_budget"]
        and a["dispatch_confirmation"]
        in {"reserved_unconfirmed", "send_unknown"}
    )
    explicit_violation = _req_bool(
        res_obj.get("budget_violation", False), "result.budget_violation"
    )

    if progress == "not_run":
        if stop_reason is None:
            raise DataControlError(
                "missing_unrun_reason", "result.stop_or_unrun_reason"
            ) from None
        if (
            res_obj.get("run_id") is not None
            or res_obj.get("turn_id") is not None
            or res_obj.get("turn_seq") is not None
            or res_obj.get("business_attempt_no") is not None
            or res_obj.get("prior_run_id") is not None
            or res_obj.get("output_version") is not None
            or res_obj.get("output_digest") is not None
            or res_obj.get("saved_result") is not None
            or res_obj.get("saved_evaluation_ref") is not None
            or attempts
            or charged != 0
            or pending != 0
            or explicit_violation
        ):
            raise DataControlError(
                "not_run_invariant_violation", "result"
            ) from None
        turn_id = None
        turn_seq = None
        run_id = None
        biz_attempt = None
        prior_run_id = None
        output_version = None
        output_digest = None
        violation = False
    else:
        turn_id = _req_id(res_obj.get("turn_id"), "result.turn_id")
        turn_seq = _req_int(
            res_obj.get("turn_seq"), "result.turn_seq", minimum=1
        )
        if turn_seq > budget_policy["max_turns"]:
            raise DataControlError(
                "max_turns_exceeded", "result.turn_seq"
            ) from None
        run_id = _req_id(res_obj.get("run_id"), "result.run_id")
        biz_attempt = _req_int(
            res_obj.get("business_attempt_no"),
            "result.business_attempt_no",
            minimum=1,
        )
        raw_prior = res_obj.get("prior_run_id")
        prior_run_id = (
            _req_id(raw_prior, "result.prior_run_id")
            if raw_prior is not None
            else None
        )
        output_version = _req_id(
            res_obj.get("output_version"), "result.output_version"
        )
        raw_out_dig = res_obj.get("output_digest")
        output_digest = (
            _req_sha256(raw_out_dig, "result.output_digest")
            if raw_out_dig is not None
            else None
        )
        single_turn_over = (
            turn_seq == 1 and charged > budget_policy["turn_tool_cap"]
        )
        violation = (
            explicit_violation
            or charged > budget_policy["scenario_tool_cap"]
            or single_turn_over
        )

    input_digest = _req_sha256(
        res_obj.get("input_digest"), "result.input_digest"
    )
    service_version = _opt_non_empty_str(
        res_obj.get("service_version"), "result.service_version"
    )
    data_snapshot_version = _opt_non_empty_str(
        res_obj.get("data_snapshot_version"), "result.data_snapshot_version"
    )
    truncated = _req_bool(res_obj.get("truncated", False), "result.truncated")
    full_result_verified = _req_bool(
        res_obj.get("full_result_verified", not truncated),
        "result.full_result_verified",
    )
    if truncated and full_result_verified:
        raise DataControlError(
            "conflicting_truncation_flags", "result"
        ) from None

    saved_raw = res_obj.get("saved_result")
    saved_clean: dict[str, Any] | None = None
    saved_eval_ref: str | None = None
    if saved_raw is not None:
        if not isinstance(saved_raw, Mapping):
            raise DataControlError(
                "invalid_type", "result.saved_result"
            ) from None
        _reject_bot_fields(saved_raw, "result.saved_result")
        saved_clean = _thaw(saved_raw)
        saved_clean.setdefault("input_variant", cell_variant)
        saved_clean.setdefault("observation_mode", obs_mode)
        saved_clean.setdefault("service_version", service_version)
        saved_clean.setdefault("data_snapshot_version", data_snapshot_version)
        saved_clean.setdefault("truncated", truncated)
        saved_clean.setdefault("full_result_verified", full_result_verified)
        saved_eval_ref = audit_common.canonical_json_digest(saved_clean)
    elif res_obj.get("saved_evaluation_ref") is not None:
        saved_eval_ref = _req_sha256(
            res_obj.get("saved_evaluation_ref"), "result.saved_evaluation_ref"
        )

    ledger_body = {
        "schema_version": SCHEMA_VERSION,
        "control_schema": CONTROL_SCHEMA,
        "executor_repo": EXECUTOR_REPO,
        "origin": CONTROL_ORIGIN,
        "experiment_id": experiment_id,
        "cell_id": cell_id,
        "scenario_id": scenario_id,
        "question_id": question_id,
        "replicate_id": replicate_id,
        "arm_id": arm_id,
        "input_variant": cell_variant,
        "observation_mode": obs_mode,
        "progress_state": progress,
        "terminal_status": term_status,
        "stop_or_unrun_reason": stop_reason,
        "turn_id": turn_id,
        "turn_seq": turn_seq,
        "run_id": run_id,
        "business_attempt_no": biz_attempt,
        "prior_run_id": prior_run_id,
        "output_version": output_version,
        "output_digest": output_digest,
        "input_digest": input_digest,
        "service_version": service_version,
        "data_snapshot_version": data_snapshot_version,
        "truncated": truncated,
        "full_result_verified": full_result_verified,
        "budget_policy": budget_policy,
        "usage": {
            "tool_attempts_charged": charged,
            "tool_attempts_pending": pending,
            "auth_calls": auth_calls,
            "budget_violation": violation,
        },
        "attempts": attempts,
        "streams": streams,
        "material_refs": material_refs,
        "saved_evaluation_ref": saved_eval_ref,
    }
    record_digest = audit_common.canonical_json_digest(ledger_body)
    full_record = {
        **ledger_body,
        "record_digest": record_digest,
    }
    if saved_clean is not None:
        full_record["saved_result"] = saved_clean
    return _freeze(full_record)


def regrade(
    record: Row,
    rule: Row,
    *,
    judge_fn: Callable[[Row, Row], Row] | None = None,
) -> Row:
    """Pure read-only four-layer regrade over saved control materials only.

    Produces zero new dispatches, never creates a new run, never invokes
    execution/token/transport code, and never executes SQL.
    """
    if not isinstance(record, Mapping):
        raise DataControlError("invalid_type", "record") from None
    if not isinstance(rule, Mapping):
        raise DataControlError("invalid_type", "rule") from None
    _reject_bot_fields(record, "record")
    _reject_bot_fields(rule, "rule")

    if "saved_result" in record and isinstance(
        record["saved_result"], Mapping
    ):
        saved_view = _thaw(record["saved_result"])
        for key in (
            "input_variant",
            "observation_mode",
            "service_version",
            "data_snapshot_version",
            "truncated",
            "full_result_verified",
        ):
            if key not in saved_view and key in record:
                saved_view[key] = _thaw(record[key])
    else:
        saved_view = _thaw(record)

    verdict = (
        judge_fn(_freeze(saved_view), _freeze(rule))
        if judge_fn is not None
        else _judge_saved_pure(_freeze(saved_view), _freeze(rule))
    )
    if not isinstance(verdict, Mapping):
        raise DataControlError("invalid_verdict", "regrade") from None

    source_digest = record.get("record_digest")
    if not isinstance(source_digest, str) or not _SHA256_RE.fullmatch(
        source_digest
    ):
        source_digest = audit_common.canonical_json_digest(saved_view)

    body = {
        "schema_version": SCHEMA_VERSION,
        "record_kind": "control_regrade",
        "experiment_id": record.get("experiment_id"),
        "cell_id": record.get("cell_id"),
        "run_id": record.get("run_id"),
        "output_version": record.get("output_version"),
        "source_record_digest": source_digest,
        "rule_version": verdict["rule_version"],
        "input_variant": verdict["input_variant"],
        "sql_text_present": bool(verdict.get("sql_text_present", False)),
        "sql_valid": verdict["sql_valid"],
        "sql_valid_status": verdict["sql_valid_status"],
        "sql_valid_method": verdict["sql_valid_method"],
        "sql_valid_evidence_digest": verdict["sql_valid_evidence_digest"],
        "sql_valid_reason": verdict["sql_valid_reason"],
        "executed": verdict["executed"],
        "executed_status": verdict["executed_status"],
        "result_ok": verdict["result_ok"],
        "result_status": verdict["result_status"],
        "result_reason": verdict["result_reason"],
        "answer_ok": verdict["answer_ok"],
        "answer_status": verdict["answer_status"],
        "answer_reason": verdict["answer_reason"],
        "truncated": bool(verdict["truncated"]),
        "full_result_verified": bool(verdict["full_result_verified"]),
        "service_version": verdict["service_version"],
        "data_snapshot_version": verdict["data_snapshot_version"],
        "attribution_eligible": bool(verdict["attribution_eligible"]),
        "non_attributable_reasons": list(verdict["non_attributable_reasons"]),
        "new_dispatches": 0,
        "new_run_created": False,
    }
    body["regrade_digest"] = audit_common.canonical_json_digest(body)
    return _freeze(body)


def _validate_sealed_control_row(
    row: Any,
    experiment_id: str,
    path: str,
    *,
    allow_strip_in_memory: bool,
) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise DataControlError("invalid_type", path) from None
    _reject_bot_fields(row, path)
    if not allow_strip_in_memory and "saved_result" in row:
        raise DataControlError(
            "forbidden_private_payload", f"{path}.saved_result"
        ) from None
    plain = _thaw(row)
    if allow_strip_in_memory:
        plain.pop("saved_result", None)
    _req_closed(plain, _SEALED_CONTROL_ROW_KEYS, path)

    if _req_int(plain["schema_version"], f"{path}.schema_version") != (
        SCHEMA_VERSION
    ):
        raise DataControlError(
            "invalid_schema_version", f"{path}.schema_version"
        ) from None
    if plain["control_schema"] != CONTROL_SCHEMA:
        raise DataControlError(
            "invalid_control_schema", f"{path}.control_schema"
        ) from None
    if plain["executor_repo"] != EXECUTOR_REPO:
        raise DataControlError(
            "invalid_executor", f"{path}.executor_repo"
        ) from None
    if plain["origin"] != CONTROL_ORIGIN:
        raise DataControlError("invalid_origin", f"{path}.origin") from None
    if plain["experiment_id"] != experiment_id:
        raise DataControlError(
            "experiment_mismatch", f"{path}.experiment_id"
        ) from None
    cell_id = _req_id(plain["cell_id"], f"{path}.cell_id")
    _req_id(plain["scenario_id"], f"{path}.scenario_id")
    _req_id(plain["question_id"], f"{path}.question_id")
    _req_id(plain["replicate_id"], f"{path}.replicate_id")
    _req_id(plain["arm_id"], f"{path}.arm_id")
    if plain["input_variant"] not in _ALLOWED_INPUT_VARIANTS:
        raise DataControlError(
            "invalid_input_variant", f"{path}.input_variant"
        ) from None
    if plain["observation_mode"] not in _ALLOWED_OBS_MODES:
        raise DataControlError(
            "invalid_observation_mode", f"{path}.observation_mode"
        ) from None
    progress = plain["progress_state"]
    if progress not in _ALLOWED_PROGRESS:
        raise DataControlError(
            "invalid_progress_state", f"{path}.progress_state"
        ) from None
    term_status = plain["terminal_status"]
    if progress == "terminal":
        if term_status not in _ALLOWED_TERMINAL:
            raise DataControlError(
                "invalid_terminal_status", f"{path}.terminal_status"
            ) from None
    elif term_status is not None:
        raise DataControlError(
            "unexpected_terminal_status", f"{path}.terminal_status"
        ) from None
    _opt_non_empty_str(
        plain["stop_or_unrun_reason"], f"{path}.stop_or_unrun_reason"
    )
    _req_sha256(plain["input_digest"], f"{path}.input_digest")
    _opt_non_empty_str(plain["service_version"], f"{path}.service_version")
    _opt_non_empty_str(
        plain["data_snapshot_version"], f"{path}.data_snapshot_version"
    )
    trunc = _req_bool(plain["truncated"], f"{path}.truncated")
    full_v = _req_bool(
        plain["full_result_verified"], f"{path}.full_result_verified"
    )
    if trunc and full_v:
        raise DataControlError("conflicting_truncation_flags", path) from None

    bp = _req_closed(
        plain["budget_policy"], _BUDGET_POLICY_KEYS, f"{path}.budget_policy"
    )
    _req_int(bp["turn_tool_cap"], f"{path}.budget_policy.turn_tool_cap")
    _req_int(
        bp["scenario_tool_cap"], f"{path}.budget_policy.scenario_tool_cap"
    )
    max_turns = _req_int(
        bp["max_turns"], f"{path}.budget_policy.max_turns", minimum=1
    )
    if bp["unit"] != "actual_outbound_attempt":
        raise DataControlError(
            "invalid_budget_unit", f"{path}.budget_policy.unit"
        ) from None

    usage = _req_closed(plain["usage"], _USAGE_KEYS, f"{path}.usage")
    u_charged = _req_int(
        usage["tool_attempts_charged"], f"{path}.usage.tool_attempts_charged"
    )
    u_pending = _req_int(
        usage["tool_attempts_pending"], f"{path}.usage.tool_attempts_pending"
    )
    _req_int(usage["auth_calls"], f"{path}.usage.auth_calls")
    _req_bool(usage["budget_violation"], f"{path}.usage.budget_violation")

    raw_atts = plain["attempts"]
    if not isinstance(raw_atts, list):
        raise DataControlError("invalid_type", f"{path}.attempts") from None
    seen_disp: set[str] = set()
    clean_atts: list[dict[str, Any]] = []
    for idx, att in enumerate(raw_atts):
        c_att = _validate_attempt(
            att, f"{path}.attempts[{idx}]", require_all_keys=True
        )
        if c_att["dispatch_id"] in seen_disp:
            raise DataControlError(
                "duplicate_dispatch_id", f"{path}.attempts[{idx}].dispatch_id"
            ) from None
        seen_disp.add(c_att["dispatch_id"])
        clean_atts.append(c_att)
    expected_charged = sum(
        1
        for a in clean_atts
        if a["counts_against_tool_budget"]
        and a["dispatch_confirmation"] == "confirmed_sent"
    )
    expected_pending = sum(
        1
        for a in clean_atts
        if a["counts_against_tool_budget"]
        and a["dispatch_confirmation"]
        in {"reserved_unconfirmed", "send_unknown"}
    )
    if u_charged != expected_charged or u_pending != expected_pending:
        raise DataControlError("usage_mismatch", f"{path}.usage") from None

    raw_streams = plain["streams"]
    if not isinstance(raw_streams, list):
        raise DataControlError("invalid_type", f"{path}.streams") from None
    for idx, st in enumerate(raw_streams):
        _validate_stream(st, cell_id, f"{path}.streams[{idx}]")

    raw_mats = plain["material_refs"]
    if not isinstance(raw_mats, list):
        raise DataControlError(
            "invalid_type", f"{path}.material_refs"
        ) from None
    for idx, mat in enumerate(raw_mats):
        _validate_material_ref(mat, f"{path}.material_refs[{idx}]")

    if plain["saved_evaluation_ref"] is not None:
        _req_sha256(
            plain["saved_evaluation_ref"], f"{path}.saved_evaluation_ref"
        )

    if progress == "not_run":
        if (
            plain["stop_or_unrun_reason"] is None
            or plain["run_id"] is not None
            or plain["turn_id"] is not None
            or plain["turn_seq"] is not None
            or plain["business_attempt_no"] is not None
            or plain["prior_run_id"] is not None
            or plain["output_version"] is not None
            or plain["output_digest"] is not None
            or plain["saved_evaluation_ref"] is not None
            or clean_atts
            or usage["budget_violation"] is not False
        ):
            raise DataControlError("not_run_invariant_violation", path) from (
                None
            )
    else:
        _req_id(plain["turn_id"], f"{path}.turn_id")
        t_seq = _req_int(plain["turn_seq"], f"{path}.turn_seq", minimum=1)
        if t_seq > max_turns:
            raise DataControlError(
                "max_turns_exceeded", f"{path}.turn_seq"
            ) from None
        _req_id(plain["run_id"], f"{path}.run_id")
        _req_int(
            plain["business_attempt_no"],
            f"{path}.business_attempt_no",
            minimum=1,
        )
        if plain["prior_run_id"] is not None:
            _req_id(plain["prior_run_id"], f"{path}.prior_run_id")
        _req_id(plain["output_version"], f"{path}.output_version")
        if plain["output_digest"] is not None:
            _req_sha256(plain["output_digest"], f"{path}.output_digest")

    rec_digest = _req_sha256(plain["record_digest"], f"{path}.record_digest")
    body = {k: v for k, v in plain.items() if k != "record_digest"}
    if audit_common.canonical_json_digest(body) != rec_digest:
        raise DataControlError(
            "record_digest_mismatch", f"{path}.record_digest"
        ) from None
    return plain


def seal_controls(
    cells: Rows,
    witness_ref: Row,
    *,
    meta: Row | None = None,
    dest: Path | None = None,
) -> Row:
    """Seal Manuscript private ``control-manifest.json`` & ``controls.jsonl``.

    Binds §10.1 version chain, plan/assignment digests, record counts, byte
    digests, and external registration while keeping independent egress
    witness delivery strictly separate and never impersonating a Bot pack.
    """
    if isinstance(cells, (str, bytes)) or not isinstance(cells, Sequence):
        raise DataControlError("invalid_type", "cells") from None
    if not isinstance(witness_ref, Mapping):
        raise DataControlError("invalid_type", "witness_ref") from None
    _reject_bot_fields(witness_ref, "witness_ref")
    if witness_ref.get("executor_repo", EXECUTOR_REPO) != EXECUTOR_REPO:
        raise DataControlError(
            "invalid_executor", "witness_ref.executor_repo"
        ) from None
    if meta is not None:
        _reject_bot_fields(meta, "meta")
        meta_obj = _req_closed(
            meta, frozenset(), "meta", optional=_META_ALLOWED_KEYS
        )
        if (
            "executor_repo" in meta_obj
            and meta_obj["executor_repo"] != EXECUTOR_REPO
        ):
            raise DataControlError(
                "invalid_executor", "meta.executor_repo"
            ) from None
    else:
        meta_obj = None

    src = dict(witness_ref)
    if meta_obj is not None:
        src.update(meta_obj)

    experiment_id = _req_id(
        src.get("experiment_id"), "manifest.experiment_id"
    )
    if witness_ref.get("experiment_id") != experiment_id:
        raise DataControlError(
            "witness_mismatch", "witness_ref.experiment_id"
        ) from None
    batch_id = _req_id(src.get("batch_id"), "manifest.batch_id")
    if witness_ref.get("batch_id") != batch_id:
        raise DataControlError(
            "witness_mismatch", "witness_ref.batch_id"
        ) from None
    observation_id = _req_id(
        src.get("observation_id"), "manifest.observation_id"
    )
    if witness_ref.get("observation_id") != observation_id:
        raise DataControlError(
            "witness_mismatch", "witness_ref.observation_id"
        ) from None

    w_ref = _req_id(witness_ref.get("witness_ref"), "witness_ref.witness_ref")
    w_sha = _req_sha256(
        witness_ref.get("witness_manifest_sha256"),
        "witness_ref.witness_manifest_sha256",
    )
    w_custodian = _req_id(
        witness_ref.get("custodian_id"), "witness_ref.custodian_id"
    )
    w_cutoff = _req_ts(witness_ref.get("cutoff_ts"), "witness_ref.cutoff_ts")

    plan_version = _req_id(src.get("plan_version"), "manifest.plan_version")
    plan_digest = _req_sha256(src.get("plan_digest"), "manifest.plan_digest")
    raw_proj = src.get("projection_digest")
    projection_digest = (
        _req_sha256(raw_proj, "manifest.projection_digest")
        if raw_proj is not None
        else None
    )
    raw_prior_obs = src.get("prior_observation_manifest_sha256")
    prior_obs_sha = (
        _req_sha256(
            raw_prior_obs, "manifest.prior_observation_manifest_sha256"
        )
        if raw_prior_obs is not None
        else None
    )

    batch_revision = _req_int(
        src.get("batch_revision", 1), "manifest.batch_revision", minimum=1
    )
    prior_manifest_sha = src.get("prior_manifest_sha256")
    revision_reason = src.get("revision_reason")
    rev_ev_refs = src.get("revision_evidence_refs", ())
    changed_ids = src.get("changed_cell_ids", ())
    corrected_ts = src.get("corrected_ts")

    if isinstance(rev_ev_refs, (str, bytes)) or not isinstance(
        rev_ev_refs, Sequence
    ):
        raise DataControlError(
            "invalid_type", "manifest.revision_evidence_refs"
        ) from None
    if isinstance(changed_ids, (str, bytes)) or not isinstance(
        changed_ids, Sequence
    ):
        raise DataControlError(
            "invalid_type", "manifest.changed_cell_ids"
        ) from None

    if batch_revision == 1:
        if (
            prior_manifest_sha is not None
            or revision_reason is not None
            or len(rev_ev_refs) != 0
            or len(changed_ids) != 0
            or corrected_ts is not None
        ):
            raise DataControlError(
                "invalid_initial_revision", "manifest"
            ) from None
        clean_prior_sha = None
        clean_rev_reason = None
        clean_rev_refs: list[str] = []
        clean_changed: list[str] = []
        clean_corrected_ts = None
    else:
        clean_prior_sha = _req_sha256(
            prior_manifest_sha, "manifest.prior_manifest_sha256"
        )
        clean_rev_reason = _req_non_empty_str(
            revision_reason, "manifest.revision_reason"
        )
        if not rev_ev_refs:
            raise DataControlError(
                "missing_revision_evidence", "manifest.revision_evidence_refs"
            ) from None
        clean_rev_refs = sorted(
            {
                _req_id(r, "manifest.revision_evidence_refs")
                for r in rev_ev_refs
            }
        )
        if not changed_ids:
            raise DataControlError(
                "missing_changed_cells", "manifest.changed_cell_ids"
            ) from None
        clean_changed = sorted(
            {_req_id(c, "manifest.changed_cell_ids") for c in changed_ids}
        )
        clean_corrected_ts = _req_ts(corrected_ts, "manifest.corrected_ts")

    auth_gen = _req_int(
        src.get("authority_generation", 1),
        "manifest.authority_generation",
        minimum=1,
    )
    holder_ref = _req_id(src.get("holder_ref"), "manifest.holder_ref")
    cutoff_ts = _req_ts(src.get("cutoff_ts"), "manifest.cutoff_ts")
    if cutoff_ts != w_cutoff:
        raise DataControlError(
            "witness_cutoff_mismatch", "manifest.cutoff_ts"
        ) from None
    exported_ts = _req_ts(src.get("exported_ts"), "manifest.exported_ts")
    commit_sha = _req_commit(
        src.get("producer_commit_sha"), "manifest.producer_commit_sha"
    )
    ext_reg_ref = _req_id(
        src.get("external_registration_ref"),
        "manifest.external_registration_ref",
    )

    validated_rows: list[dict[str, Any]] = []
    seen_cells: set[str] = set()
    batch_dispatches: set[str] = set()
    for idx, row in enumerate(cells):
        clean = _validate_sealed_control_row(
            row,
            experiment_id,
            f"cells[{idx}]",
            allow_strip_in_memory=True,
        )
        cid = clean["cell_id"]
        if cid in seen_cells:
            raise DataControlError(
                "duplicate_cell_id", f"cells[{idx}].cell_id"
            ) from None
        seen_cells.add(cid)
        for att in clean["attempts"]:
            if att["dispatch_id"] in batch_dispatches:
                raise DataControlError(
                    "duplicate_dispatch_id", f"cells[{idx}].attempts"
                ) from None
            batch_dispatches.add(att["dispatch_id"])
        validated_rows.append(clean)

    raw_assigned = src.get("assigned_cell_ids")
    if raw_assigned is not None:
        if isinstance(raw_assigned, (str, bytes)) or not isinstance(
            raw_assigned, Sequence
        ):
            raise DataControlError(
                "invalid_type", "manifest.assigned_cell_ids"
            ) from None
        assigned_set = {
            _req_id(cid, "manifest.assigned_cell_ids") for cid in raw_assigned
        }
        if len(assigned_set) != len(raw_assigned):
            raise DataControlError(
                "duplicate_cell_id", "manifest.assigned_cell_ids"
            ) from None
        if assigned_set - seen_cells:
            raise DataControlError("missing_assigned_cell", "cells") from None
        if seen_cells - assigned_set:
            raise DataControlError("unexpected_cell_id", "cells") from None
    else:
        assigned_set = set(seen_cells)

    if any(cid not in assigned_set for cid in clean_changed):
        raise DataControlError(
            "unknown_changed_cell", "manifest.changed_cell_ids"
        ) from None

    validated_rows.sort(key=lambda r: r["cell_id"])
    assigned_sorted = sorted(assigned_set)
    assigned_digest = c5_digests.assigned_cell_set_digest(assigned_sorted)

    watermarks_map: dict[tuple[str, str], dict[str, Any]] = {}
    for row in validated_rows:
        for st in row["streams"]:
            skey = (st["producer_id"], st["stream_id"])
            if skey in watermarks_map:
                raise DataControlError(
                    "duplicate_stream", "manifest.stream_watermarks"
                ) from None
            watermarks_map[skey] = dict(st)
    stream_watermarks = sorted(
        watermarks_map.values(),
        key=lambda s: (s["cell_id"], s["producer_id"], s["stream_id"]),
    )

    if validated_rows:
        controls_bytes = b"".join(
            audit_common.canonical_json_bytes(row) + b"\n"
            for row in validated_rows
        )
    else:
        controls_bytes = b""
    controls_sha = audit_common.sha256_bytes(controls_bytes)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "delivery_kind": CONTROL_DELIVERY_KIND,
        "control_protocol_version": CONTROL_PROTOCOL_VERSION,
        "executor_repo": EXECUTOR_REPO,
        "producer_commit_sha": commit_sha,
        "experiment_id": experiment_id,
        "plan_version": plan_version,
        "plan_digest": plan_digest,
        "projection_digest": projection_digest,
        "observation_id": observation_id,
        "prior_observation_manifest_sha256": prior_obs_sha,
        "batch_id": batch_id,
        "batch_revision": batch_revision,
        "prior_manifest_sha256": clean_prior_sha,
        "revision_reason": clean_rev_reason,
        "revision_evidence_refs": clean_rev_refs,
        "changed_cell_ids": clean_changed,
        "authority_generation": auth_gen,
        "holder_ref": holder_ref,
        "cutoff_ts": cutoff_ts,
        "exported_ts": exported_ts,
        "corrected_ts": clean_corrected_ts,
        "assigned_cell_count": len(assigned_sorted),
        "assigned_cell_set_digest": assigned_digest,
        "record_count": len(validated_rows),
        "stream_watermarks": stream_watermarks,
        "external_registration_ref": ext_reg_ref,
        "witness_ref": w_ref,
        "witness_manifest_sha256": w_sha,
        "witness_custodian_id": w_custodian,
        "controls_file": {
            "filename": "controls.jsonl",
            "row_count": len(validated_rows),
            "byte_length": len(controls_bytes),
            "sha256": controls_sha,
        },
    }
    manifest_bytes = audit_common.canonical_json_bytes(manifest) + b"\n"
    manifest_sha = audit_common.sha256_bytes(manifest_bytes)

    registration = {
        "schema_version": SCHEMA_VERSION,
        "delivery_kind": CONTROL_DELIVERY_KIND,
        "experiment_id": experiment_id,
        "executor_repo": EXECUTOR_REPO,
        "observation_id": observation_id,
        "batch_id": batch_id,
        "batch_revision": batch_revision,
        "external_registration_ref": ext_reg_ref,
        "control_manifest_sha256": manifest_sha,
    }

    if dest is not None:
        written: list[Path] = []
        try:
            out_dir = c5_control.ensure_fresh_dir(Path(dest), "controls.dest")
            for fname, payload in (
                ("controls.jsonl", controls_bytes),
                ("control-manifest.json", manifest_bytes),
            ):
                target = out_dir / fname
                c5_control.write_new_regular(target, payload)
                written.append(target)
        except BaseException as exc:
            for path in written:
                try:
                    path.unlink()
                except OSError:
                    pass
            if isinstance(exc, c5_control.ControlError):
                raise DataControlError(exc.code, exc.path) from None
            raise

    return _freeze(
        {
            "manifest": manifest,
            "manifest_bytes_sha256": manifest_sha,
            "controls_sha256": controls_sha,
            "controls_byte_length": len(controls_bytes),
            "controls_row_count": len(validated_rows),
            "registration": registration,
        }
    )


def _open_dir_nofollow(root: Path, path_label: str) -> int:
    try:
        audit_common.reject_symlink_components(root)
    except (OSError, ValueError):
        raise DataControlError("symlink_forbidden", path_label) from None
    lexical = audit_common.lexical_absolute(root)
    try:
        fd = os.open(os.fspath(lexical), _DIR_OPEN_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise DataControlError("symlink_forbidden", path_label) from None
        raise DataControlError("missing_directory", path_label) from None
    try:
        st = os.fstat(fd)
    except OSError:
        os.close(fd)
        raise DataControlError("directory_read_failed", path_label) from None
    if not stat.S_ISDIR(st.st_mode):
        os.close(fd)
        raise DataControlError("not_a_directory", path_label) from None
    return fd


def _list_dir_entries(dir_fd: int, path_label: str) -> set[str]:
    try:
        return set(os.listdir(dir_fd))
    except OSError:
        raise DataControlError("directory_read_failed", path_label) from None


def _read_regular_in_dir(
    dir_fd: int, filename: str, path_label: str
) -> bytes:
    try:
        fd = os.open(filename, _FILE_READ_FLAGS, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise DataControlError("symlink_forbidden", path_label) from None
        raise DataControlError("missing_file", path_label) from None
    try:
        try:
            st = os.fstat(fd)
        except OSError:
            raise DataControlError("file_read_failed", path_label) from None
        if not stat.S_ISREG(st.st_mode):
            raise DataControlError("not_regular_file", path_label) from None
        if st.st_size > MAX_FILE_BYTES:
            raise DataControlError("file_too_large", path_label) from None
        chunks: list[bytes] = []
        total = 0
        while True:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                raise DataControlError(
                    "file_read_failed", path_label
                ) from None
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_FILE_BYTES:
                raise DataControlError("file_too_large", path_label) from None
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _validate_manifest_schema(manifest: Any) -> dict[str, Any]:
    _reject_bot_fields(manifest, "control-manifest.json")
    m = _req_closed(manifest, _MANIFEST_KEYS, "manifest")
    if _req_int(m["schema_version"], "manifest.schema_version") != (
        SCHEMA_VERSION
    ):
        raise DataControlError(
            "invalid_schema_version", "manifest.schema_version"
        ) from None
    if m["delivery_kind"] != CONTROL_DELIVERY_KIND:
        raise DataControlError(
            "invalid_delivery_kind", "manifest.delivery_kind"
        ) from None
    if m["control_protocol_version"] != CONTROL_PROTOCOL_VERSION:
        raise DataControlError(
            "invalid_protocol_version", "manifest.control_protocol_version"
        ) from None
    if m["executor_repo"] != EXECUTOR_REPO:
        raise DataControlError(
            "invalid_executor", "manifest.executor_repo"
        ) from None
    _req_commit(m["producer_commit_sha"], "manifest.producer_commit_sha")
    _req_id(m["experiment_id"], "manifest.experiment_id")
    _req_id(m["plan_version"], "manifest.plan_version")
    _req_sha256(m["plan_digest"], "manifest.plan_digest")
    if m["projection_digest"] is not None:
        _req_sha256(m["projection_digest"], "manifest.projection_digest")
    _req_id(m["observation_id"], "manifest.observation_id")
    if m["prior_observation_manifest_sha256"] is not None:
        _req_sha256(
            m["prior_observation_manifest_sha256"],
            "manifest.prior_observation_manifest_sha256",
        )
    _req_id(m["batch_id"], "manifest.batch_id")
    rev = _req_int(m["batch_revision"], "manifest.batch_revision", minimum=1)
    if rev == 1:
        if (
            m["prior_manifest_sha256"] is not None
            or m["revision_reason"] is not None
            or m["revision_evidence_refs"] != []
            or m["changed_cell_ids"] != []
            or m["corrected_ts"] is not None
        ):
            raise DataControlError(
                "invalid_initial_revision", "manifest"
            ) from None
    else:
        _req_sha256(
            m["prior_manifest_sha256"], "manifest.prior_manifest_sha256"
        )
        _req_non_empty_str(m["revision_reason"], "manifest.revision_reason")
        if not isinstance(m["revision_evidence_refs"], list) or not m[
            "revision_evidence_refs"
        ]:
            raise DataControlError(
                "missing_revision_evidence", "manifest.revision_evidence_refs"
            ) from None
        if not isinstance(m["changed_cell_ids"], list) or not m[
            "changed_cell_ids"
        ]:
            raise DataControlError(
                "missing_changed_cells", "manifest.changed_cell_ids"
            ) from None
        _req_ts(m["corrected_ts"], "manifest.corrected_ts")
    _req_int(
        m["authority_generation"], "manifest.authority_generation", minimum=1
    )
    _req_id(m["holder_ref"], "manifest.holder_ref")
    _req_ts(m["cutoff_ts"], "manifest.cutoff_ts")
    _req_ts(m["exported_ts"], "manifest.exported_ts")
    _req_int(m["assigned_cell_count"], "manifest.assigned_cell_count")
    _req_sha256(
        m["assigned_cell_set_digest"], "manifest.assigned_cell_set_digest"
    )
    _req_int(m["record_count"], "manifest.record_count")
    _req_id(
        m["external_registration_ref"], "manifest.external_registration_ref"
    )
    _req_id(m["witness_ref"], "manifest.witness_ref")
    _req_sha256(
        m["witness_manifest_sha256"], "manifest.witness_manifest_sha256"
    )
    _req_id(m["witness_custodian_id"], "manifest.witness_custodian_id")
    cf = _req_closed(
        m["controls_file"], _CONTROLS_FILE_KEYS, "manifest.controls_file"
    )
    if cf["filename"] != "controls.jsonl":
        raise DataControlError(
            "invalid_filename", "manifest.controls_file.filename"
        ) from None
    _req_int(cf["row_count"], "manifest.controls_file.row_count")
    _req_int(cf["byte_length"], "manifest.controls_file.byte_length")
    _req_sha256(cf["sha256"], "manifest.controls_file.sha256")
    if not isinstance(m["stream_watermarks"], list):
        raise DataControlError(
            "invalid_type", "manifest.stream_watermarks"
        ) from None
    return _thaw(m)


def validate_control_manifest(manifest: Row) -> dict[str, Any]:
    """Public closed-schema validator for Manuscript control-manifest.json."""
    return _validate_manifest_schema(_thaw(manifest))


def validate_sealed_control_row(
    row: Row,
    experiment_id: str,
    path: str,
    *,
    allow_strip_in_memory: bool = False,
) -> dict[str, Any]:
    """Public closed-schema validator for one sealed Manuscript control row."""
    return _validate_sealed_control_row(
        row,
        experiment_id,
        path,
        allow_strip_in_memory=allow_strip_in_memory,
    )


def _verify_separate_witness(
    witness_root: Path,
    manifest: Row,
    controls: Sequence[Row],
) -> Row:
    w_fd = _open_dir_nofollow(witness_root, "witness_root")
    try:
        entries = _list_dir_entries(w_fd, "witness_root")
        if entries - _ALLOWED_WITNESS_FILES:
            raise DataControlError("unexpected_file", "witness_root") from None
        if _ALLOWED_WITNESS_FILES - entries:
            raise DataControlError("missing_file", "witness_root") from None
        w_bytes = _read_regular_in_dir(
            w_fd, "witness.json", "witness.witness.json"
        )
        s_bytes = _read_regular_in_dir(
            w_fd, "streams.json", "witness.streams.json"
        )
        d_bytes = _read_regular_in_dir(
            w_fd, "sends.jsonl", "witness.sends.jsonl"
        )
    finally:
        os.close(w_fd)

    if audit_common.sha256_bytes(w_bytes) != manifest[
        "witness_manifest_sha256"
    ]:
        raise DataControlError(
            "witness_digest_mismatch", "witness.witness.json"
        ) from None
    try:
        raw_w = audit_common.load_strict_json_bytes(w_bytes)
        raw_s = audit_common.load_strict_json_bytes(s_bytes)
    except audit_common.StrictJsonError:
        raise DataControlError("invalid_json", "witness") from None
    _reject_bot_fields(raw_w, "witness")
    _reject_bot_fields(raw_s, "witness.streams")
    w_doc = _req_closed(raw_w, _WITNESS_DOC_KEYS, "witness")
    s_doc = _req_closed(raw_s, _STREAMS_DOC_KEYS, "witness.streams")

    if (
        _req_int(w_doc["schema_version"], "witness.schema_version")
        != SCHEMA_VERSION
        or w_doc["witness_kind"] != WITNESS_KIND
        or w_doc["executor_repo"] != EXECUTOR_REPO
        or w_doc["witness_ref"] != manifest["witness_ref"]
        or w_doc["experiment_id"] != manifest["experiment_id"]
        or w_doc["batch_id"] != manifest["batch_id"]
        or w_doc["observation_id"] != manifest["observation_id"]
        or w_doc["custodian_id"] != manifest["witness_custodian_id"]
        or w_doc["cutoff_ts"] != manifest["cutoff_ts"]
    ):
        raise DataControlError("witness_mismatch", "witness") from None

    if (
        _req_int(s_doc["schema_version"], "witness.streams.schema_version")
        != SCHEMA_VERSION
        or s_doc["witness_kind"] != WITNESS_KIND
        or s_doc["executor_repo"] != EXECUTOR_REPO
        or s_doc["experiment_id"] != manifest["experiment_id"]
        or s_doc["batch_id"] != manifest["batch_id"]
        or s_doc["observation_id"] != manifest["observation_id"]
        or s_doc["custodian_id"] != manifest["witness_custodian_id"]
        or s_doc["cutoff_ts"] != manifest["cutoff_ts"]
    ):
        raise DataControlError(
            "witness_mismatch", "witness.streams.json"
        ) from None

    sf = _req_closed(
        w_doc["streams_file"], _STREAMS_FILE_KEYS, "witness.streams_file"
    )
    df = _req_closed(
        w_doc["sends_file"], _SENDS_FILE_KEYS, "witness.sends_file"
    )
    if (
        sf["filename"] != "streams.json"
        or _req_int(sf["byte_length"], "witness.streams_file.byte_length")
        != len(s_bytes)
        or sf["sha256"] != audit_common.sha256_bytes(s_bytes)
    ):
        raise DataControlError(
            "witness_digest_mismatch", "witness.streams_file"
        ) from None
    sends_row_count = _req_int(
        df["row_count"], "witness.sends_file.row_count"
    )
    if (
        df["filename"] != "sends.jsonl"
        or _req_int(df["byte_length"], "witness.sends_file.byte_length")
        != len(d_bytes)
        or df["sha256"] != audit_common.sha256_bytes(d_bytes)
    ):
        raise DataControlError(
            "witness_digest_mismatch", "witness.sends_file"
        ) from None

    w_stream_dir = w_doc["stream_directory"]
    if not isinstance(w_stream_dir, list) or s_doc["stream_directory"] != (
        w_stream_dir
    ):
        raise DataControlError(
            "witness_stream_mismatch", "witness.streams.json"
        ) from None
    w_zero = w_doc["zero_call_cells"]
    if not isinstance(w_zero, list) or s_doc["zero_call_cells"] != w_zero:
        raise DataControlError(
            "witness_stream_mismatch", "witness.zero_call_cells"
        ) from None
    witness_streams: dict[tuple[str, str, str], int] = {}
    for idx, st in enumerate(w_stream_dir):
        _req_closed(st, _STREAM_KEYS, f"witness.stream_directory[{idx}]")
        key = (
            _req_id(st["cell_id"], f"witness.stream_directory[{idx}].cell_id"),
            _req_id(
                st["producer_id"],
                f"witness.stream_directory[{idx}].producer_id",
            ),
            _req_id(
                st["stream_id"], f"witness.stream_directory[{idx}].stream_id"
            ),
        )
        if key in witness_streams:
            raise DataControlError(
                "duplicate_stream", f"witness.stream_directory[{idx}]"
            ) from None
        witness_streams[key] = _req_int(
            st["last_seq"], f"witness.stream_directory[{idx}].last_seq"
        )

    sends_by_id: dict[str, tuple[str, str, int, str, str]] = {}
    stream_seqs: dict[tuple[str, str, str], list[int]] = {}
    cells_with_sends: set[str] = set()
    sends_rows_parsed = 0
    if d_bytes:
        if not d_bytes.endswith(b"\n") or b"\r" in d_bytes:
            raise DataControlError(
                "invalid_jsonl_framing", "witness.sends.jsonl"
            ) from None
        for idx, line in enumerate(d_bytes[:-1].split(b"\n")):
            if not line:
                raise DataControlError(
                    "blank_jsonl_line", f"witness.sends[{idx}]"
                ) from None
            try:
                raw_row = audit_common.load_strict_json_bytes(line)
            except audit_common.StrictJsonError:
                raise DataControlError(
                    "invalid_json", f"witness.sends[{idx}]"
                ) from None
            _reject_bot_fields(raw_row, f"witness.sends[{idx}]")
            srow = _req_closed(
                raw_row, _SEND_ROW_KEYS, f"witness.sends[{idx}]"
            )
            if (
                _req_int(
                    srow["schema_version"],
                    f"witness.sends[{idx}].schema_version",
                )
                != SCHEMA_VERSION
                or srow["experiment_id"] != manifest["experiment_id"]
                or srow["batch_id"] != manifest["batch_id"]
                or srow["executor_repo"] != EXECUTOR_REPO
            ):
                raise DataControlError(
                    "witness_mismatch", f"witness.sends[{idx}]"
                ) from None
            did = _req_id(
                srow["dispatch_id"], f"witness.sends[{idx}].dispatch_id"
            )
            if did in sends_by_id:
                raise DataControlError(
                    "duplicate_dispatch_id",
                    f"witness.sends[{idx}].dispatch_id",
                ) from None
            cid = _req_id(srow["cell_id"], f"witness.sends[{idx}].cell_id")
            pid = _req_id(
                srow["producer_id"], f"witness.sends[{idx}].producer_id"
            )
            sid = _req_id(
                srow["stream_id"], f"witness.sends[{idx}].stream_id"
            )
            seq = _req_int(
                srow["seq"], f"witness.sends[{idx}].seq", minimum=1
            )
            call_id = _req_id(
                srow["call_id"], f"witness.sends[{idx}].call_id"
            )
            att_no = _req_int(
                srow["attempt_no"],
                f"witness.sends[{idx}].attempt_no",
                minimum=1,
            )
            _req_id(
                srow["call_category"], f"witness.sends[{idx}].call_category"
            )
            conf = srow["dispatch_confirmation"]
            if conf not in _ALLOWED_CONFIRMATIONS:
                raise DataControlError(
                    "invalid_confirmation",
                    f"witness.sends[{idx}].dispatch_confirmation",
                ) from None
            outcome = srow["outcome"]
            if outcome not in _ALLOWED_OUTCOMES:
                raise DataControlError(
                    "invalid_outcome", f"witness.sends[{idx}].outcome"
                ) from None
            _req_ts(srow["ts"], f"witness.sends[{idx}].ts")
            sends_by_id[did] = (cid, call_id, att_no, conf, outcome)
            stream_seqs.setdefault((cid, pid, sid), []).append(seq)
            cells_with_sends.add(cid)
            sends_rows_parsed += 1

    if sends_rows_parsed != sends_row_count:
        raise DataControlError(
            "row_count_mismatch", "witness.sends.jsonl"
        ) from None
    obs_disps = w_doc["observed_dispatches"]
    if not isinstance(obs_disps, list) or obs_disps != sorted(
        sends_by_id.keys()
    ):
        raise DataControlError(
            "witness_dispatch_mismatch", "witness.observed_dispatches"
        ) from None

    for skey, last_seq in witness_streams.items():
        seqs = sorted(stream_seqs.get(skey, []))
        expected_seqs = list(range(1, last_seq + 1))
        if seqs != expected_seqs:
            raise DataControlError(
                "witness_stream_seq_gap", "witness.sends.jsonl"
            ) from None
    if set(stream_seqs.keys()) - set(witness_streams.keys()):
        raise DataControlError(
            "unregistered_stream", "witness.sends.jsonl"
        ) from None

    expected_zero_cells = sorted(
        {k[0] for k in witness_streams if k[0] not in cells_with_sends}
    )
    if w_zero != expected_zero_cells:
        raise DataControlError(
            "witness_zero_call_mismatch", "witness.zero_call_cells"
        ) from None

    if manifest["stream_watermarks"] != w_stream_dir:
        raise DataControlError(
            "witness_stream_mismatch", "manifest.stream_watermarks"
        ) from None

    control_by_id: dict[str, tuple[str, str, int, str, str]] = {}
    control_streams: dict[tuple[str, str, str], int] = {}
    for row in controls:
        cid = row["cell_id"]
        for att in row["attempts"]:
            control_by_id[att["dispatch_id"]] = (
                cid,
                att["call_id"],
                att["attempt_no"],
                att["dispatch_confirmation"],
                att["outcome"],
            )
        for st in row["streams"]:
            s_key = (st["cell_id"], st["producer_id"], st["stream_id"])
            control_streams[s_key] = st["last_seq"]

    if control_by_id != sends_by_id:
        raise DataControlError(
            "witness_dispatch_mismatch", "witness.sends.jsonl"
        ) from None
    if control_streams != witness_streams:
        raise DataControlError(
            "witness_stream_mismatch", "witness.stream_directory"
        ) from None
    return _freeze(w_doc)


def read_sealed_controls(
    root: Path,
    registration: Row,
    assigned_cell_ids: Sequence[str],
    *,
    witness_root: Path | None = None,
) -> Row:
    """Single-pass verified reader for Manuscript private control batches."""
    _reject_bot_fields(registration, "registration")
    reg_obj = _req_closed(registration, _REGISTRATION_KEYS, "registration")
    if (
        _req_int(reg_obj["schema_version"], "registration.schema_version")
        != SCHEMA_VERSION
        or reg_obj["delivery_kind"] != CONTROL_DELIVERY_KIND
        or reg_obj["executor_repo"] != EXECUTOR_REPO
    ):
        raise DataControlError("invalid_registration", "registration") from (
            None
        )
    reg_sha = _req_sha256(
        reg_obj["control_manifest_sha256"],
        "registration.control_manifest_sha256",
    )
    if isinstance(assigned_cell_ids, (str, bytes)) or not isinstance(
        assigned_cell_ids, Sequence
    ):
        raise DataControlError("invalid_type", "assigned_cell_ids") from None
    assigned_list = [
        _req_id(c, "assigned_cell_ids") for c in assigned_cell_ids
    ]
    if len(set(assigned_list)) != len(assigned_list):
        raise DataControlError(
            "duplicate_cell_id", "assigned_cell_ids"
        ) from None
    expected_ids = sorted(assigned_list)

    dir_fd = _open_dir_nofollow(Path(root), "controls_root")
    try:
        entries = _list_dir_entries(dir_fd, "controls_root")
        if entries - _ALLOWED_DELIVERY_FILES:
            raise DataControlError(
                "unexpected_file", "controls_root"
            ) from None
        if _ALLOWED_DELIVERY_FILES - entries:
            raise DataControlError("missing_file", "controls_root") from None
        m_bytes = _read_regular_in_dir(
            dir_fd, "control-manifest.json", "control-manifest.json"
        )
        c_bytes = _read_regular_in_dir(
            dir_fd, "controls.jsonl", "controls.jsonl"
        )
    finally:
        os.close(dir_fd)

    if audit_common.sha256_bytes(m_bytes) != reg_sha:
        raise DataControlError(
            "manifest_digest_mismatch", "control-manifest.json"
        ) from None
    try:
        raw_manifest = audit_common.load_strict_json_bytes(m_bytes)
    except audit_common.StrictJsonError:
        raise DataControlError(
            "invalid_json", "control-manifest.json"
        ) from None
    manifest = _validate_manifest_schema(raw_manifest)

    for key in (
        "experiment_id",
        "observation_id",
        "batch_id",
        "batch_revision",
        "external_registration_ref",
    ):
        if manifest[key] != reg_obj[key]:
            raise DataControlError(
                "registration_mismatch", f"manifest.{key}"
            ) from None

    cf = manifest["controls_file"]
    if (
        cf["sha256"] != audit_common.sha256_bytes(c_bytes)
        or cf["byte_length"] != len(c_bytes)
    ):
        raise DataControlError(
            "controls_digest_mismatch", "controls.jsonl"
        ) from None

    controls: list[dict[str, Any]] = []
    batch_dispatches: set[str] = set()
    if c_bytes:
        if not c_bytes.endswith(b"\n") or b"\r" in c_bytes:
            raise DataControlError(
                "invalid_jsonl_framing", "controls.jsonl"
            ) from None
        lines = c_bytes[:-1].split(b"\n")
        for idx, line in enumerate(lines):
            if not line:
                raise DataControlError(
                    "blank_jsonl_line", f"controls[{idx}]"
                ) from None
            try:
                row = audit_common.load_strict_json_bytes(line)
            except audit_common.StrictJsonError:
                raise DataControlError(
                    "invalid_json", f"controls[{idx}]"
                ) from None
            clean = _validate_sealed_control_row(
                row,
                manifest["experiment_id"],
                f"controls[{idx}]",
                allow_strip_in_memory=False,
            )
            for att in clean["attempts"]:
                if att["dispatch_id"] in batch_dispatches:
                    raise DataControlError(
                        "duplicate_dispatch_id", f"controls[{idx}].attempts"
                    ) from None
                batch_dispatches.add(att["dispatch_id"])
            controls.append(clean)

    if len(controls) != cf["row_count"] or len(controls) != manifest[
        "record_count"
    ]:
        raise DataControlError(
            "row_count_mismatch", "controls.jsonl"
        ) from None
    if manifest["assigned_cell_count"] != len(expected_ids):
        raise DataControlError(
            "assigned_cell_mismatch", "manifest.assigned_cell_count"
        ) from None

    cell_ids = [r["cell_id"] for r in controls]
    if cell_ids != sorted(set(cell_ids)):
        raise DataControlError(
            "controls_order_invalid", "controls.jsonl"
        ) from None
    if cell_ids != expected_ids:
        raise DataControlError(
            "assigned_cell_mismatch", "controls.jsonl"
        ) from None
    if (
        manifest["assigned_cell_set_digest"]
        != c5_digests.assigned_cell_set_digest(expected_ids)
    ):
        raise DataControlError(
            "assigned_cell_set_digest_mismatch",
            "manifest.assigned_cell_set_digest",
        ) from None

    expected_watermarks = sorted(
        (st for row in controls for st in row["streams"]),
        key=lambda s: (s["cell_id"], s["producer_id"], s["stream_id"]),
    )
    if manifest["stream_watermarks"] != expected_watermarks:
        raise DataControlError(
            "stream_watermarks_mismatch", "manifest.stream_watermarks"
        ) from None

    witness_doc: Row | None = None
    if witness_root is not None:
        if audit_common.lexical_absolute(
            Path(root)
        ) == audit_common.lexical_absolute(Path(witness_root)):
            raise DataControlError(
                "witness_not_separate", "witness_root"
            ) from None
        witness_doc = _verify_separate_witness(
            Path(witness_root), manifest, controls
        )

    return _freeze(
        {
            "manifest": manifest,
            "controls": controls,
            "witness": witness_doc,
        }
    )


def execute_control_run(
    *,
    dispatcher: c5_control.ControlDispatcher,
    cell: Row,
    run_id: str,
    turn_id: str,
    turn_seq: int,
    business_attempt_no: int,
    call_id: str,
    send_fn: Callable[[], Mapping[str, Any]],
    clock_ts: Callable[[], str],
    output_version: str,
    input_digest: str,
    prior_run_id: str | None = None,
    observation_mode: str = "synthetic",
    stream_id: str = "stream-nl2sql-1",
    material_refs: Sequence[Row] = (),
) -> Row:
    """Execute one controlled Manuscript NL2SQL run or explicit rerun."""
    cell_id = _req_id(cell.get("cell_id"), "cell.cell_id")
    clean_run_id = _req_id(run_id, "run_id")
    dispatch_id = f"m-disp-{clean_run_id}-{call_id}-1"
    disp_res = dispatcher.dispatch(
        {
            "cell_id": cell_id,
            "turn_id": turn_id,
            "turn_seq": turn_seq,
            "run_id": clean_run_id,
            "call_id": call_id,
            "attempt_no": 1,
            "dispatch_id": dispatch_id,
            "stream_id": stream_id,
        },
        send_fn,
        clock_ts=clock_ts,
    )
    raw_resp = disp_res["response"]
    resp = raw_resp if isinstance(raw_resp, Mapping) else {}
    status = str(resp.get("status", disp_res["outcome"]))
    if disp_res["outcome"] == "succeeded":
        progress = "terminal"
        terminal: str | None = "succeeded"
    elif disp_res["dispatch_confirmation"] == "send_unknown":
        progress = "awaiting_reconciliation"
        terminal = None
    else:
        progress = "terminal"
        terminal = (
            "timed_out" if disp_res["outcome"] == "timed_out" else "failed"
        )

    resp_digest = (
        audit_common.canonical_json_digest(c5_control.thaw_value(resp))
        if resp
        else None
    )
    attempt_row = {
        "call_id": call_id,
        "attempt_no": 1,
        "dispatch_id": dispatch_id,
        "call_category": "nl2sql",
        "counts_against_tool_budget": True,
        "dispatch_confirmation": disp_res["dispatch_confirmation"],
        "outcome": disp_res["outcome"],
        "request_digest": input_digest,
        "response_digest": resp_digest,
        "error_reason": disp_res["error_reason"],
        "started_ts": disp_res["started_ts"],
        "ended_ts": disp_res["ended_ts"],
    }
    streams = list(dispatcher.witness.stream_watermarks(cell_id))
    budget_sum = disp_res["budget_summary"]
    is_trunc = bool(resp.get("truncated", False))
    saved_result = {
        "input_variant": cell["input_variant"],
        "observation_mode": observation_mode,
        "sql_text": resp.get("sql_text"),
        "query_data": resp.get("query_data", "NA"),
        "execution_status": status,
        "final_answer": resp.get("final_answer"),
        "sql_validation": resp.get("sql_validation"),
        "truncated": is_trunc,
        "full_result_verified": bool(
            resp.get("full_result_verified", not is_trunc)
        ),
        "service_version": resp.get("service_version"),
        "data_snapshot_version": resp.get("data_snapshot_version"),
    }
    return record_control(
        cell,
        {
            "observation_mode": observation_mode,
            "progress_state": progress,
            "terminal_status": terminal,
            "stop_or_unrun_reason": (
                "send_unknown_pending"
                if progress == "awaiting_reconciliation"
                else None
            ),
            "turn_id": turn_id,
            "turn_seq": turn_seq,
            "run_id": clean_run_id,
            "business_attempt_no": business_attempt_no,
            "prior_run_id": prior_run_id,
            "output_version": output_version,
            "output_digest": resp_digest,
            "input_digest": input_digest,
            "input_variant": cell["input_variant"],
            "service_version": resp.get("service_version"),
            "data_snapshot_version": resp.get("data_snapshot_version"),
            "truncated": is_trunc,
            "full_result_verified": saved_result["full_result_verified"],
            "auth_calls": budget_sum["auth_calls"],
            "attempts": [attempt_row],
            "streams": streams,
            "material_refs": list(material_refs),
            "saved_result": saved_result,
        },
    )
