"""Run NL2SQL using existing rewrite workbooks; no LLM or prompts needed."""

from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
import math
from pathlib import Path
import re
from typing import Any

import pandas as pd
from tqdm import tqdm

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
_EMPTY_FINAL_TEXTS = {"[]", "()", "set()", "empty", "empty set", "no result", "no results", "none found", "0 rows"}


def parse_query_data(query_data: Any) -> tuple[str, list[tuple[Any, ...]], Any]:
    """Validate and extract all rows and cells from NL2SQL query_data.

    Returns ``(execution_status, parsed_rows, first_cell_preview)`` where
    ``execution_status`` is one of ``ok``, ``header_only``, ``parse_error``,
    or ``service_failure``.
    """
    if query_data == "NA":
        return "service_failure", [], "NA"
    if not isinstance(query_data, list):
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
            if not isinstance(cell, dict) or "cell_value" not in cell:
                return "parse_error", [], "NA"
            row_values.append(cell["cell_value"])
        parsed_rows.append(tuple(row_values))
    return "ok", parsed_rows, parsed_rows[0][0]


def _safe_eval_ast(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (str, int, float, bool)) or node.value is None:
            return node.value
        raise ValueError("Unsupported constant")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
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
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Decimal":
        if len(node.args) != 1 or node.keywords:
            raise ValueError("Unsupported Decimal call")
        arg = _safe_eval_ast(node.args[0])
        if isinstance(arg, bool) or not isinstance(arg, (str, int, float)):
            raise ValueError("Unsupported Decimal argument")
        try:
            return Decimal(str(arg))
        except InvalidOperation as exc:
            raise ValueError("Invalid Decimal literal") from exc
    raise ValueError("Unsupported AST node")


def _parse_gold_value(raw: Any) -> Any:
    if raw is None or raw is pd.NA:
        return _MISSING
    if isinstance(raw, float) and math.isnan(raw):
        return _MISSING
    if isinstance(raw, (list, tuple, set, int, float, Decimal)) and not isinstance(raw, bool):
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


def _numbers_match(actual: Any, expected: Any, *, abs_tol: float = 1e-6, rel_tol: float = 1e-4) -> bool:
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
    if numeric_hint or (not isinstance(expected_val, str) and _is_numeric_value(expected_val)):
        if _numbers_match(cell_val, expected_val, abs_tol=abs_tol, rel_tol=rel_tol):
            return True
        if isinstance(expected_val, str):
            return False
    norm_cell = _normalize_entity_text(cell_val)
    norm_exp = _normalize_entity_text(expected_val)
    if norm_cell is None or norm_exp is None:
        return False
    if norm_cell == norm_exp:
        return True
    if not isinstance(expected_val, str) and _is_numeric_value(cell_val) and _is_numeric_value(expected_val):
        return _numbers_match(cell_val, expected_val, abs_tol=abs_tol, rel_tol=rel_tol)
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
            _cell_matches_expected(cell, target, abs_tol=abs_tol, rel_tol=rel_tol)
            for cell in actual_row
        )

    candidates: list[list[int]] = []
    for target in expected_row:
        matched_cols = [
            idx
            for idx, cell in enumerate(actual_row)
            if _cell_matches_expected(cell, target, abs_tol=abs_tol, rel_tol=rel_tol)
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


def _lookup_row_rule(row: pd.Series, qix: Any, pos: int, gold_rules: Any) -> dict[str, Any]:
    if gold_rules is None:
        return {}
    if isinstance(gold_rules, Sequence) and not isinstance(gold_rules, (str, bytes)):
        item = gold_rules[pos] if pos < len(gold_rules) else None
        return dict(item) if isinstance(item, Mapping) else ({"expected": item} if item is not None else {})
    if isinstance(gold_rules, Mapping):
        if qix in gold_rules:
            item = gold_rules[qix]
            return dict(item) if isinstance(item, Mapping) else {"expected": item}
        if "Number" in row and row["Number"] in gold_rules:
            item = gold_rules[row["Number"]]
            return dict(item) if isinstance(item, Mapping) else {"expected": item}
        rule_keys = {"rule_type", "type", "expected", "answer", "gold", "aliases", "abs_tol", "rel_tol", "exact_set", "final_answer", "allow_multi_row"}
        if any(k in gold_rules for k in rule_keys):
            return dict(gold_rules)
    return {}


def _extract_final_answer(row: pd.Series, rule: dict[str, Any]) -> Any:
    if "final_answer" in rule:
        val = rule["final_answer"]
        if val is not None and val is not pd.NA and not (isinstance(val, float) and math.isnan(val)):
            if not (isinstance(val, str) and val.strip() == ""):
                return val
    for col in _FINAL_ANSWER_COLUMNS:
        if col in row.index:
            val = row[col]
            if val is not None and val is not pd.NA and not (isinstance(val, float) and math.isnan(val)):
                if not (isinstance(val, str) and val.strip() == ""):
                    return val
    return _MISSING


def _build_gold_spec(row: pd.Series, qix: Any, pos: int, gold_rules: Any) -> dict[str, Any]:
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

    gold = _parse_gold_value(raw_gold)
    raw_task_type = (
        rule.get("rule_type")
        or rule.get("type")
        or row.get("task_type")
        or row.get("Classification ")
        or row.get("Classification")
        or ""
    )
    task_norm = str(raw_task_type).strip().casefold()
    abs_tol = float(rule.get("abs_tol", 1e-6))
    rel_tol = float(rule.get("rel_tol", 1e-4))
    exact_set = bool(rule.get("exact_set", True))
    allow_multi_row = bool(rule.get("allow_multi_row", False))
    aliases = list(rule.get("aliases", ()))

    if gold is _MISSING and task_norm != "empty_set":
        return {"has_gold": False, "final_answer": _extract_final_answer(row, rule)}

    if task_norm == "empty_set" or (isinstance(gold, (list, tuple, set)) and len(gold) == 0):
        return {
            "has_gold": True,
            "mode": "empty_set",
            "abs_tol": abs_tol,
            "rel_tol": rel_tol,
            "final_answer": _extract_final_answer(row, rule),
        }

    mode = task_norm if task_norm in {"entity", "set", "numeric", "empty_set"} else None
    expected_rows: list[tuple[Any, ...]] = []
    scalar_expected: Any = gold

    if isinstance(gold, set):
        mode = mode or "set"
        expected_rows = [item if isinstance(item, tuple) else (item,) for item in gold]
    elif isinstance(gold, (list, tuple)):
        items = list(gold)
        if all(isinstance(item, (list, tuple)) for item in items):
            row_tuples = [tuple(item) for item in items]
            if len(row_tuples) == 1 and len(row_tuples[0]) == 1 and mode != "set":
                scalar_expected = row_tuples[0][0]
                if mode is None:
                    mode = "numeric" if (_is_numeric_value(scalar_expected) and not isinstance(scalar_expected, str)) else "entity"
                expected_rows = row_tuples
            else:
                mode = mode or "set"
                expected_rows = row_tuples
        else:
            if len(items) == 1 and mode != "set":
                scalar_expected = items[0]
                if mode is None:
                    mode = "numeric" if (_is_numeric_value(scalar_expected) and not isinstance(scalar_expected, str)) else "entity"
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
        "final_answer": _extract_final_answer(row, rule),
    }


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
            _cell_matches_expected(cell, target, abs_tol=abs_tol, rel_tol=rel_tol)
            for row in parsed_rows
            for cell in row
            for target in targets
        )

    if mode == "numeric":
        target = spec["scalar"]
        rows_to_check = parsed_rows if spec["allow_multi_row"] else parsed_rows[:1]
        if not spec["allow_multi_row"] and len(parsed_rows) != 1:
            return False
        return any(
            _numbers_match(cell, target, abs_tol=abs_tol, rel_tol=rel_tol)
            for row in rows_to_check
            for cell in row
        )

    # mode == "set"
    expected_rows = spec["expected_rows"]
    if not all(
        any(
            _row_matches_expected_row(act_row, exp_row, abs_tol=abs_tol, rel_tol=rel_tol)
            for act_row in parsed_rows
        )
        for exp_row in expected_rows
    ):
        return False

    if spec["exact_set"]:
        return all(
            any(
                _row_matches_expected_row(act_row, exp_row, abs_tol=abs_tol, rel_tol=rel_tol)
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
        if _numbers_match(final_answer, spec["scalar"], abs_tol=abs_tol, rel_tol=rel_tol):
            return True
        if isinstance(final_answer, str):
            tokens = re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", final_answer)
            return any(_numbers_match(tok, spec["scalar"], abs_tol=abs_tol, rel_tol=rel_tol) for tok in tokens)
        return False

    if mode == "entity":
        targets = [spec["scalar"], *spec["aliases"]]
        for target in targets:
            if _cell_matches_expected(final_answer, target, abs_tol=abs_tol, rel_tol=rel_tol):
                return True
            if isinstance(final_answer, str) and target is not None:
                norm_target = str(target).strip()
                if norm_target and _token_boundary_match(final_answer, norm_target):
                    return True
        return False

    # mode == "set"
    parsed = _parse_gold_value(final_answer)
    if isinstance(parsed, (list, tuple, set)):
        parsed_rows = [
            tuple(item) if isinstance(item, (list, tuple)) else (item,)
            for item in parsed
        ]
        return _evaluate_result_against_spec(spec, parsed_rows, "ok" if parsed_rows else "header_only")
    if isinstance(final_answer, str):
        for exp_row in spec["expected_rows"]:
            if not all(
                val is not None and _token_boundary_match(final_answer, str(val).strip())
                for val in exp_row
            ):
                return False
        return True
    return False


def _is_valid_sql(sql_text: Any) -> bool:
    return isinstance(sql_text, str) and bool(sql_text.strip()) and sql_text.strip() != "Failure"


def _call_agent(nlsql_agent: Any, message_content: str, question_index: str) -> dict[str, Any]:
    custom_call = (
        "call_nl2sql" in getattr(nlsql_agent, "__dict__", {})
        or getattr(type(nlsql_agent), "call_nl2sql", None) is not NL2SQLAgent.call_nl2sql
    )
    if not custom_call and hasattr(nlsql_agent, "call_nl2sql_structured"):
        return dict(nlsql_agent.call_nl2sql_structured(message_content, question_index))

    sql_text, query_data = nlsql_agent.call_nl2sql(message_content, question_index)
    if sql_text == "Failure" or query_data == "NA":
        return {
            "sql_text": sql_text,
            "query_data": query_data,
            "status": "service_error",
            "error_reason": "legacy_failure",
        }
    shape_status, _, _ = parse_query_data(query_data)
    mapped_status = "empty_rows" if shape_status == "header_only" else shape_status
    return {
        "sql_text": sql_text,
        "query_data": query_data,
        "status": mapped_status,
        "error_reason": None,
    }


def eval_nl2sql(
    data: pd.DataFrame,
    nlsql_agent: Any,
    *,
    result_version: str = "v1",
    gold_rules: Any = None,
) -> pd.DataFrame:
    if result_version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported result_version: {result_version!r}")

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

    for pos, (qix, row) in enumerate(tqdm(result_df.iterrows(), total=len(result_df), desc="NL2SQL Eval")):
        call_res = _call_agent(nlsql_agent, row["Rewrite_Result"], str(qix))
        sql = call_res["sql_text"]
        query_data = call_res["query_data"]
        agent_status = call_res["status"]

        if agent_status == "parse_error":
            execution_status = "parse_error"
            parsed_rows = []
            cell_value = "NA"
            ans_in_query_data = False
        elif agent_status == "service_error" or sql == "Failure" or query_data == "NA":
            execution_status = "service_failure"
            parsed_rows = []
            cell_value = "NA"
            ans_in_query_data = False
        else:
            execution_status, parsed_rows, cell_value = parse_query_data(query_data)
            ans_in_query_data = False if execution_status in {"service_failure", "parse_error"} else None

        sql_list.append(sql)
        query_data_list.append(query_data)
        cell_value_list.append(cell_value)
        judge_res_list.append(ans_in_query_data)

        if result_version == "v2":
            sql_valid = False if execution_status == "service_failure" else _is_valid_sql(sql)
            executed = execution_status in {"ok", "header_only"}
            spec = _build_gold_spec(row, qix, pos, gold_rules)
            result_correct = _evaluate_result_against_spec(spec, parsed_rows, execution_status)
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
        result_df["sql_valid"] = pd.Series(sql_valid_list, index=result_df.index, dtype="boolean")
        result_df["executed"] = pd.Series(executed_list, index=result_df.index, dtype="boolean")
        result_df["result_correct"] = pd.Series(result_correct_list, index=result_df.index, dtype="boolean")
        result_df["answer_correct"] = pd.Series(answer_correct_list, index=result_df.index, dtype="boolean")
        result_df["execution_status"] = execution_status_list

    return result_df


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-config", action="store_true", help="Validate local settings and exit offline.")
    parser.add_argument("--with-rag", action="store_true", help="Use the retrieval-enabled evaluation files.")
    parser.add_argument(
        "--result-version",
        choices=("v1", "v2"),
        default="v1",
        help="Result schema version ('v1' legacy columns, 'v2' decoupled execution and correctness columns).",
    )
    return parser.parse_args(argv)


def evaluate(args):
    config = settings("IAM_URL", "IAM_USERNAME", "IAM_PASSWORD", "IAM_DOMAIN", "IAM_PROJECT",
                      "NL2SQL_URL", "WORKSPACE_ID", "SUBJECT_ID")
    if args.check_config:
        return
    mode = "with-rag" if args.with_rag else "no-rag"
    result_version = getattr(args, "result_version", "v1")
    for version in ("Optimized", "Raw"):
        data = pd.read_excel(Path("../output/Sheet1") / version / f"MODEL-rewrite-{mode}.xlsx")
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
