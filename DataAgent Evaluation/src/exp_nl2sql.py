"""Run NL2SQL using rewrite workbooks and provide read-only saved judging."""

from __future__ import annotations

import argparse
import ast
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal, InvalidOperation
import hashlib
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any

import pandas as pd

from nl2sql import NL2SQLAgent
from utils import get_token, run_stage, settings

_MISSING = object()
_FINAL_ANSWER_COLUMNS = (
    "Final_Answer",
    "final_answer",
    "Independent_Final_Answer",
    "independent_final_answer",
    "Agent_Answer",
    "agent_answer",
    "Model_Answer",
    "model_answer",
)
_EMPTY_FINAL_TEXTS = {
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
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$", re.ASCII)
_SQL_START_RE = re.compile(
    r"^(?:\s*(?:--[^\n]*\n|/\*.*?\*/))*\s*\(?\s*"
    r"(SELECT|WITH|SHOW|DESCRIBE|DESC|EXPLAIN|VALUES)\b",
    re.IGNORECASE | re.DOTALL,
)
_ALLOWED_INPUT_VARIANTS = frozenset({"original", "rewrite"})


def parse_query_data(
    query_data: Any,
) -> tuple[str, list[tuple[Any, ...]], Any]:
    """Validate and extract all rows and cells from NL2SQL query_data.

    Returns ``(execution_status, parsed_rows, first_cell_preview)`` where
    ``execution_status`` is one of ``ok``, ``header_only``, ``parse_error``,
    or ``service_failure``.
    """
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


def _safe_eval_ast(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)
    if isinstance(node, ast.Constant):
        if (
            isinstance(node.value, (str, int, float, bool))
            or node.value is None
        ):
            return node.value
        raise ValueError("Unsupported constant")
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub)
    ):
        operand = _safe_eval_ast(node.operand)
        if isinstance(operand, bool) or not isinstance(operand, (int, float)):
            raise ValueError("Unsupported unary operand")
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
            raise ValueError("Unsupported Decimal call")
        arg = _safe_eval_ast(node.args[0])
        if isinstance(arg, bool) or not isinstance(arg, (str, int, float)):
            raise ValueError("Unsupported Decimal argument")
        try:
            return Decimal(str(arg))
        except InvalidOperation:
            raise ValueError("Invalid Decimal literal") from None
    raise ValueError("Unsupported AST node")


def _parse_gold_value(raw: Any) -> Any:
    if raw is None or raw is pd.NA:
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
                parsed = _safe_eval_ast(ast.parse(text, mode="eval"))
                return parsed
            except (SyntaxError, ValueError):
                return text
        return text
    return raw


def _to_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None or val is pd.NA:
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


def _is_numeric_value(val: Any) -> bool:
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


def _normalize_entity_text(val: Any) -> str | None:
    if val is None or val is pd.NA:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    text = str(val).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()
    text = re.sub(r"\s+", " ", text)
    return text.casefold()


def _cell_matches_expected(
    cell_val: Any,
    expected_val: Any,
    *,
    numeric_hint: bool = False,
    abs_tol: float = 1e-6,
    rel_tol: float = 1e-4,
) -> bool:
    if expected_val is None:
        return cell_val is None
    if numeric_hint or (
        not isinstance(expected_val, str) and _is_numeric_value(expected_val)
    ):
        if _numbers_match(
            cell_val, expected_val, abs_tol=abs_tol, rel_tol=rel_tol
        ):
            return True
        if isinstance(expected_val, str):
            return False
    norm_cell = _normalize_entity_text(cell_val)
    norm_exp = _normalize_entity_text(expected_val)
    if norm_cell is None or norm_exp is None:
        return False
    if norm_cell == norm_exp:
        return True
    if (
        not isinstance(expected_val, str)
        and _is_numeric_value(cell_val)
        and _is_numeric_value(expected_val)
    ):
        return _numbers_match(
            cell_val, expected_val, abs_tol=abs_tol, rel_tol=rel_tol
        )
    return False


def _row_matches_expected_row(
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
            _cell_matches_expected(
                cell, target, abs_tol=abs_tol, rel_tol=rel_tol
            )
            for cell in actual_row
        )

    candidates: list[list[int]] = []
    for target in expected_row:
        matched_cols = [
            idx
            for idx, cell in enumerate(actual_row)
            if _cell_matches_expected(
                cell, target, abs_tol=abs_tol, rel_tol=rel_tol
            )
        ]
        if not matched_cols:
            return False
        candidates.append(matched_cols)

    order = sorted(range(len(expected_row)), key=lambda i: len(candidates[i]))
    used: set[int] = set()

    def _assign(pos: int) -> bool:
        if pos == len(order):
            return True
        exp_idx = order[pos]
        for col_idx in candidates[exp_idx]:
            if col_idx not in used:
                used.add(col_idx)
                if _assign(pos + 1):
                    return True
                used.remove(col_idx)
        return False

    return _assign(0)


def _lookup_row_rule(
    row: pd.Series, qix: Any, pos: int, gold_rules: Any
) -> dict[str, Any]:
    if gold_rules is None:
        return {}
    if isinstance(gold_rules, Sequence) and not isinstance(
        gold_rules, (str, bytes)
    ):
        item = gold_rules[pos] if pos < len(gold_rules) else None
        if isinstance(item, Mapping):
            return dict(item)
        return {"expected": item} if item is not None else {}
    if isinstance(gold_rules, Mapping):
        if qix in gold_rules:
            item = gold_rules[qix]
            return (
                dict(item) if isinstance(item, Mapping) else {"expected": item}
            )
        if "Number" in row and row["Number"] in gold_rules:
            item = gold_rules[row["Number"]]
            return (
                dict(item) if isinstance(item, Mapping) else {"expected": item}
            )
        rule_keys = {
            "rule_type",
            "type",
            "expected",
            "answer",
            "gold",
            "aliases",
            "abs_tol",
            "rel_tol",
            "exact_set",
            "final_answer",
            "allow_multi_row",
        }
        if any(k in gold_rules for k in rule_keys):
            return dict(gold_rules)
    return {}


def _clean_final_answer_val(val: Any) -> Any:
    if val is None or val is pd.NA:
        return _MISSING
    if isinstance(val, float) and math.isnan(val):
        return _MISSING
    if isinstance(val, str) and val.strip() == "":
        return _MISSING
    return val


def _extract_final_answer(row: pd.Series, rule: dict[str, Any]) -> Any:
    if "final_answer" in rule:
        cleaned = _clean_final_answer_val(rule["final_answer"])
        if cleaned is not _MISSING:
            return cleaned
    for col in _FINAL_ANSWER_COLUMNS:
        if col in row.index:
            cleaned = _clean_final_answer_val(row[col])
            if cleaned is not _MISSING:
                return cleaned
    return _MISSING


def _strict_tol(value: Any, default: float) -> float:
    val = default if value is None else value
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError("invalid_tolerance") from None
    num = float(val)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError("invalid_tolerance") from None
    return num


def _strict_bool(value: Any, code: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(code) from None
    return value


def _strict_opt_version(value: Any, code: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(code) from None
    try:
        value.encode("utf-8", "strict")
    except UnicodeEncodeError:
        raise ValueError(code) from None
    return value.strip()


def _build_spec_from_values(
    raw_gold: Any,
    raw_task_type: Any,
    rule: Mapping[str, Any],
    final_answer: Any,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    gold = _parse_gold_value(raw_gold)
    task_norm = str(raw_task_type or "").strip().casefold()
    if strict:
        abs_tol = _strict_tol(rule.get("abs_tol"), 1e-6)
        rel_tol = _strict_tol(rule.get("rel_tol"), 1e-4)
        exact_set = _strict_bool(
            rule.get("exact_set", True), "invalid_rule_flag"
        )
        allow_multi_row = _strict_bool(
            rule.get("allow_multi_row", False), "invalid_rule_flag"
        )
        raw_aliases = rule.get("aliases", ())
        if isinstance(raw_aliases, (str, bytes)) or not isinstance(
            raw_aliases, Sequence
        ):
            raise ValueError("invalid_aliases") from None
        aliases = list(raw_aliases)
    else:
        abs_tol = float(rule.get("abs_tol", 1e-6))
        rel_tol = float(rule.get("rel_tol", 1e-4))
        exact_set = bool(rule.get("exact_set", True))
        allow_multi_row = bool(rule.get("allow_multi_row", False))
        aliases = list(rule.get("aliases", ()))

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
    scalar_expected: Any = gold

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
                scalar_expected = row_tuples[0][0]
                if mode is None:
                    is_num = (
                        _is_numeric_value(scalar_expected)
                        and not isinstance(scalar_expected, str)
                    )
                    mode = "numeric" if is_num else "entity"
                expected_rows = row_tuples
            else:
                mode = mode or "set"
                expected_rows = row_tuples
        else:
            if len(items) == 1 and mode != "set":
                scalar_expected = items[0]
                if mode is None:
                    is_num = (
                        _is_numeric_value(scalar_expected)
                        and not isinstance(scalar_expected, str)
                    )
                    mode = "numeric" if is_num else "entity"
                expected_rows = [(scalar_expected,)]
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
                    not isinstance(gold, str) and _is_numeric_value(gold)
                ):
                    mode = "numeric"
                else:
                    mode = "entity"
            expected_rows = [(scalar_expected,)]

    return {
        "has_gold": True,
        "mode": mode,
        "scalar": scalar_expected,
        "aliases": aliases,
        "expected_rows": expected_rows,
        "abs_tol": abs_tol,
        "rel_tol": rel_tol,
        "exact_set": exact_set,
        "allow_multi_row": allow_multi_row,
        "final_answer": final_answer,
    }


def _build_gold_spec(
    row: pd.Series, qix: Any, pos: int, gold_rules: Any
) -> dict[str, Any]:
    rule = _lookup_row_rule(row, qix, pos, gold_rules)
    raw_gold = _MISSING
    for key in ("expected", "answer", "gold"):
        if key in rule:
            raw_gold = rule[key]
            break
    if raw_gold is _MISSING:
        if "Standard_Answer" in row.index:
            raw_gold = row["Standard_Answer"]
        elif "standard_answer" in row.index:
            raw_gold = row["standard_answer"]

    raw_task_type = (
        rule.get("rule_type")
        or rule.get("type")
        or row.get("task_type")
        or row.get("Classification ")
        or row.get("Classification")
        or ""
    )
    return _build_spec_from_values(
        raw_gold,
        raw_task_type,
        rule,
        _extract_final_answer(row, rule),
    )


def _evaluate_result_against_spec(
    spec: dict[str, Any],
    parsed_rows: list[tuple[Any, ...]],
    execution_status: str,
) -> Any:
    if not spec["has_gold"]:
        return pd.NA
    if execution_status == "parse_error":
        return pd.NA
    if execution_status == "service_failure":
        return False

    mode = spec["mode"]
    if mode == "empty_set":
        return execution_status == "header_only"
    if execution_status == "header_only":
        return False

    abs_tol = spec["abs_tol"]
    rel_tol = spec["rel_tol"]

    if mode == "entity":
        targets = [spec["scalar"], *spec["aliases"]]
        return any(
            _cell_matches_expected(
                cell, target, abs_tol=abs_tol, rel_tol=rel_tol
            )
            for row in parsed_rows
            for cell in row
            for target in targets
        )

    if mode == "numeric":
        target = spec["scalar"]
        rows_to_check = (
            parsed_rows if spec["allow_multi_row"] else parsed_rows[:1]
        )
        if not spec["allow_multi_row"] and len(parsed_rows) != 1:
            return False
        return any(
            _numbers_match(cell, target, abs_tol=abs_tol, rel_tol=rel_tol)
            for row in rows_to_check
            for cell in row
        )

    expected_rows = spec["expected_rows"]
    if not all(
        any(
            _row_matches_expected_row(
                act_row, exp_row, abs_tol=abs_tol, rel_tol=rel_tol
            )
            for act_row in parsed_rows
        )
        for exp_row in expected_rows
    ):
        return False

    if spec["exact_set"]:
        return all(
            any(
                _row_matches_expected_row(
                    act_row, exp_row, abs_tol=abs_tol, rel_tol=rel_tol
                )
                for exp_row in expected_rows
            )
            for act_row in parsed_rows
        )
    return True


def _token_boundary_match(text: str, candidate: str) -> bool:
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(candidate)}(?![A-Za-z0-9_])"
    return bool(re.search(pattern, text, flags=re.IGNORECASE))


def _evaluate_final_answer_against_spec(spec: dict[str, Any]) -> Any:
    final_answer = spec.get("final_answer", _MISSING)
    if final_answer is _MISSING or not spec["has_gold"]:
        return pd.NA

    mode = spec["mode"]
    abs_tol = spec["abs_tol"]
    rel_tol = spec["rel_tol"]

    if mode == "empty_set":
        parsed = _parse_gold_value(final_answer)
        if isinstance(parsed, (list, tuple, set)) and len(parsed) == 0:
            return True
        norm = _normalize_entity_text(final_answer)
        return norm in _EMPTY_FINAL_TEXTS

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
            if _cell_matches_expected(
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
        return _evaluate_result_against_spec(spec, parsed_rows, status)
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


def _is_valid_sql(sql_text: Any) -> bool:
    """Legacy text-presence screen only; never proves SQL validity."""
    return (
        isinstance(sql_text, str)
        and bool(sql_text.strip())
        and sql_text.strip() != "Failure"
    )


def _judge_sql_validity(
    sql_text: Any,
    raw_status: str,
    sql_validation: Any,
    required_method: str | None,
) -> tuple[int | None, str, str | None, str | None, str | None]:
    """Judge SQL validity strictly from predetermined method and evidence."""
    if isinstance(sql_text, str):
        try:
            sql_bytes = sql_text.encode("utf-8", "strict")
        except UnicodeEncodeError:
            raise ValueError("invalid_sql_text") from None
    else:
        sql_bytes = None
    has_text = _is_valid_sql(sql_text)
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
            actual_digest = hashlib.sha256(sql_bytes).hexdigest()
            digest_ok = actual_digest == sql_digest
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
                clean_reason = (
                    reason
                    if isinstance(reason, str) and reason.strip()
                    else "explicit_invalid_sql"
                )
                return 0, "invalid", method, ev_digest, clean_reason
            clean_reason = (
                reason
                if isinstance(reason, str) and reason.strip()
                else "sql_validity_unknown"
            )
            return None, "unknown", method, ev_digest, clean_reason

    if not has_text:
        if raw_status in {"no_sql", "ok", "empty_rows", "header_only"}:
            return 0, "invalid", None, None, "no_sql"
        return None, "unknown", None, None, f"{raw_status}_no_sql"

    return None, "unknown", None, None, "missing_sql_validity_evidence"


def judge_saved(
    result: Mapping[str, Any],
    rule: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Read-only four-layer evaluation over saved NL2SQL materials only.

    Never executes SQL, never acquires tokens, and never performs I/O.
    Returns an immutable mapping with ``(sql_valid, executed, result_ok,
    answer_ok)`` where each layer is ``1``, ``0``, or ``None`` (unknown).
    """
    if not isinstance(result, Mapping):
        raise ValueError("invalid_saved_result") from None
    if not isinstance(rule, Mapping):
        raise ValueError("invalid_rule") from None

    input_variant = result.get("input_variant")
    if input_variant not in _ALLOWED_INPUT_VARIANTS:
        raise ValueError("invalid_input_variant") from None
    expected_variant = rule.get("expected_input_variant")
    if expected_variant is not None and expected_variant != input_variant:
        raise ValueError("input_variant_mismatch") from None

    rule_version = rule.get("rule_version", "nl2sql-regrade-v1")
    if not isinstance(rule_version, str) or not rule_version.strip():
        raise ValueError("invalid_rule_version") from None

    raw_method = rule.get("sql_validity_method")
    required_method = (
        raw_method.strip()
        if isinstance(raw_method, str) and raw_method.strip()
        else None
    )

    sql_text = result.get("sql_text")
    sql_text_present = _is_valid_sql(sql_text)
    raw_status = (
        str(
            result.get("execution_status")
            or result.get("status")
            or "unknown"
        )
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
        sql_valid_evidence_digest,
        sql_valid_reason,
    ) = _judge_sql_validity(
        sql_text,
        raw_status,
        result.get("sql_validation"),
        required_method,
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
    elif not sql_text_present:
        executed = 0
        executed_status = "no_sql"
        shape_status = "no_sql"
    elif raw_status in {"ok", "empty_rows", "header_only"}:
        shape_status, parsed_rows, _ = parse_query_data(
            result.get("query_data")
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

    raw_gold = _MISSING
    for key in ("expected", "answer", "gold", "standard_answer"):
        if key in rule:
            raw_gold = rule[key]
            break
    raw_task_type = rule.get("rule_type") or rule.get("type") or ""
    final_answer = _MISSING
    for col in _FINAL_ANSWER_COLUMNS:
        if col in result:
            cleaned = _clean_final_answer_val(result[col])
            if cleaned is not _MISSING:
                final_answer = cleaned
                break
    spec = _build_spec_from_values(
        raw_gold, raw_task_type, rule, final_answer, strict=True
    )

    truncated = _strict_bool(
        result.get("truncated", False), "invalid_truncated"
    )
    full_raw = result.get("full_result_verified")
    if full_raw is None:
        full_result_verified = not truncated
    else:
        full_result_verified = _strict_bool(
            full_raw, "invalid_full_result_verified"
        )
    if truncated and full_result_verified:
        raise ValueError("conflicting_truncation_flags") from None

    result_ok: int | None
    result_status: str
    result_reason: str | None
    if not spec["has_gold"]:
        result_ok = None
        result_status = "unknown"
        result_reason = "missing_gold"
    elif truncated or not full_result_verified:
        result_ok = None
        result_status = "unverified"
        result_reason = "truncated_display_only"
    elif executed is None:
        result_ok = None
        result_status = "unknown"
        result_reason = executed_status
    elif executed == 0:
        if executed_status == "parse_error":
            result_ok = None
            result_status = "unknown"
            result_reason = "parse_error"
        else:
            result_ok = 0
            result_status = "incorrect"
            result_reason = executed_status
    else:
        res_verdict = _evaluate_result_against_spec(
            spec, parsed_rows, shape_status
        )
        if res_verdict is pd.NA:
            result_ok = None
            result_status = "unknown"
            result_reason = "unscorable"
        elif bool(res_verdict):
            result_ok = 1
            result_status = "correct"
            result_reason = None
        else:
            result_ok = 0
            result_status = "incorrect"
            result_reason = "result_mismatch"

    answer_ok: int | None
    answer_status: str
    answer_reason: str | None
    if not spec["has_gold"]:
        answer_ok = None
        answer_status = "unknown"
        answer_reason = "missing_gold"
    elif spec["final_answer"] is _MISSING:
        answer_ok = None
        answer_status = "unknown"
        answer_reason = "missing_final_answer"
    else:
        ans_verdict = _evaluate_final_answer_against_spec(spec)
        if ans_verdict is pd.NA:
            answer_ok = None
            answer_status = "unknown"
            answer_reason = "unscorable"
        elif bool(ans_verdict):
            answer_ok = 1
            answer_status = "correct"
            answer_reason = None
        else:
            answer_ok = 0
            answer_status = "incorrect"
            answer_reason = "answer_mismatch"

    service_version = _strict_opt_version(
        result.get("service_version"), "invalid_service_version"
    )
    data_snapshot_version = _strict_opt_version(
        result.get("data_snapshot_version"), "invalid_data_snapshot_version"
    )
    reasons: list[str] = []
    if service_version is None:
        reasons.append("missing_service_version")
    if data_snapshot_version is None:
        reasons.append("missing_data_snapshot_version")
    if truncated or not full_result_verified:
        reasons.append("truncated_display_only")
    obs_mode = result.get("observation_mode")
    if obs_mode is None:
        reasons.append("missing_observation_mode")
    elif obs_mode == "observed":
        pass
    elif obs_mode == "synthetic":
        reasons.append("synthetic_observation")
    elif obs_mode == "unknown":
        reasons.append("unknown_observation_mode")
    else:
        raise ValueError("invalid_observation_mode") from None
    non_attr = tuple(sorted(set(reasons)))

    return MappingProxyType(
        {
            "rule_version": rule_version,
            "input_variant": input_variant,
            "sql_text_present": sql_text_present,
            "sql_valid": sql_valid,
            "sql_valid_status": sql_valid_status,
            "sql_valid_method": sql_valid_method,
            "sql_valid_evidence_digest": sql_valid_evidence_digest,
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
            "full_result_verified": full_result_verified,
            "service_version": service_version,
            "data_snapshot_version": data_snapshot_version,
            "attribution_eligible": len(non_attr) == 0,
            "non_attributable_reasons": non_attr,
            "new_dispatches": 0,
        }
    )


def _call_agent(
    nlsql_agent: Any, message_content: str, question_index: str
) -> dict[str, Any]:
    custom_call = (
        "call_nl2sql" in getattr(nlsql_agent, "__dict__", {})
        or getattr(type(nlsql_agent), "call_nl2sql", None)
        is not NL2SQLAgent.call_nl2sql
    )
    if not custom_call and hasattr(nlsql_agent, "call_nl2sql_structured"):
        return dict(
            nlsql_agent.call_nl2sql_structured(message_content, question_index)
        )

    sql_text, query_data = nlsql_agent.call_nl2sql(
        message_content, question_index
    )
    if sql_text == "Failure" or query_data == "NA":
        return {
            "sql_text": sql_text,
            "query_data": query_data,
            "status": "service_error",
            "error_reason": "legacy_failure",
        }
    shape_status, _, _ = parse_query_data(query_data)
    mapped_status = (
        "empty_rows" if shape_status == "header_only" else shape_status
    )
    return {
        "sql_text": sql_text,
        "query_data": query_data,
        "status": mapped_status,
        "error_reason": None,
    }


def _iter_progress(
    iterable: Iterable[Any], *, total: int, desc: str
) -> Iterable[Any]:
    try:
        from tqdm import tqdm
    except ModuleNotFoundError:
        return iterable
    return tqdm(iterable, total=total, desc=desc)


def eval_nl2sql(
    data: pd.DataFrame,
    nlsql_agent: Any,
    *,
    result_version: str = "v1",
    gold_rules: Any = None,
) -> pd.DataFrame:
    if result_version not in {"v1", "v2"}:
        raise ValueError("Unsupported result_version") from None

    result_df = data.copy()
    sql_list: list[Any] = []
    query_data_list: list[Any] = []
    cell_value_list: list[Any] = []
    judge_res_list: list[Any] = []

    sql_valid_list: list[Any] = []
    executed_list: list[Any] = []
    result_correct_list: list[Any] = []
    answer_correct_list: list[Any] = []
    execution_status_list: list[str] = []

    rows_iter = _iter_progress(
        result_df.iterrows(), total=len(result_df), desc="NL2SQL Eval"
    )
    for pos, (qix, row) in enumerate(rows_iter):
        call_res = _call_agent(nlsql_agent, row["Rewrite_Result"], str(qix))
        sql = call_res["sql_text"]
        query_data = call_res["query_data"]
        agent_status = call_res["status"]

        if agent_status == "parse_error":
            execution_status = "parse_error"
            parsed_rows: list[tuple[Any, ...]] = []
            cell_value: Any = "NA"
            ans_in_query_data: Any = False
        elif (
            agent_status == "service_error"
            or sql == "Failure"
            or query_data == "NA"
        ):
            execution_status = "service_failure"
            parsed_rows = []
            cell_value = "NA"
            ans_in_query_data = False
        else:
            execution_status, parsed_rows, cell_value = parse_query_data(
                query_data
            )
            ans_in_query_data = (
                False
                if execution_status in {"service_failure", "parse_error"}
                else None
            )

        sql_list.append(sql)
        query_data_list.append(query_data)
        cell_value_list.append(cell_value)
        judge_res_list.append(ans_in_query_data)

        if result_version == "v2":
            sql_valid = (
                False
                if execution_status == "service_failure"
                else _is_valid_sql(sql)
            )
            executed = execution_status in {"ok", "header_only"}
            spec = _build_gold_spec(row, qix, pos, gold_rules)
            result_correct = _evaluate_result_against_spec(
                spec, parsed_rows, execution_status
            )
            answer_correct = _evaluate_final_answer_against_spec(spec)

            sql_valid_list.append(sql_valid)
            executed_list.append(executed)
            result_correct_list.append(result_correct)
            answer_correct_list.append(answer_correct)
            execution_status_list.append(execution_status)

    result_df["insight_sql"] = sql_list
    result_df["insight_answer"] = query_data_list
    result_df["ans_in_query_data"] = judge_res_list
    result_df["cell_value"] = cell_value_list

    if result_version == "v2":
        result_df["sql_valid"] = pd.Series(
            sql_valid_list, index=result_df.index, dtype="boolean"
        )
        result_df["executed"] = pd.Series(
            executed_list, index=result_df.index, dtype="boolean"
        )
        result_df["result_correct"] = pd.Series(
            result_correct_list, index=result_df.index, dtype="boolean"
        )
        result_df["answer_correct"] = pd.Series(
            answer_correct_list, index=result_df.index, dtype="boolean"
        )
        result_df["execution_status"] = execution_status_list

    return result_df


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate local settings and exit offline.",
    )
    parser.add_argument(
        "--with-rag",
        action="store_true",
        help="Use the retrieval-enabled evaluation files.",
    )
    parser.add_argument(
        "--result-version",
        choices=("v1", "v2"),
        default="v1",
        help=(
            "Result schema version ('v1' legacy columns, "
            "'v2' decoupled execution and correctness columns)."
        ),
    )
    return parser.parse_args(argv)


def evaluate(args):
    config = settings(
        "IAM_URL",
        "IAM_USERNAME",
        "IAM_PASSWORD",
        "IAM_DOMAIN",
        "IAM_PROJECT",
        "NL2SQL_URL",
        "WORKSPACE_ID",
        "SUBJECT_ID",
    )
    if args.check_config:
        return
    mode = "with-rag" if args.with_rag else "no-rag"
    result_version = getattr(args, "result_version", "v1")
    for version in ("Optimized", "Raw"):
        in_path = (
            Path("../output/Sheet1") / version / f"MODEL-rewrite-{mode}.xlsx"
        )
        data = pd.read_excel(in_path)
        agent = NL2SQLAgent(config, get_token(config))
        result = eval_nl2sql(data, agent, result_version=result_version)
        folder = Path("../result/Sheet1") / version
        folder.mkdir(parents=True, exist_ok=True)
        result.to_excel(folder / f"MODEL-{mode}-eval.xlsx", index=False)


def main(argv=None):
    args = parse_args(argv)
    base_argv = []
    if args.check_config:
        base_argv.append("--check-config")
    if args.with_rag:
        base_argv.append("--with-rag")
    return run_stage(base_argv, lambda _base_args: evaluate(args))


if __name__ == "__main__":
    raise SystemExit(main())
