"""Freeze reviewed SeedBench summaries or run audited SeedBench recomputation."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, closing
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING, Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import audit_common
from scripts import seedbench_answer_audit

if TYPE_CHECKING:
    import pandas as pd


OUTPUT_FILENAMES = {
    "metrics": "SeedBench-for_plot.tsv",
    "provenance": "SeedBench-for_plot-provenance.json",
}
RECOMPUTE_OUTPUT_FILENAMES = {
    **OUTPUT_FILENAMES,
    "audit": seedbench_answer_audit.AUDIT_OUTPUT_FILENAMES["audit"],
    "excluded": seedbench_answer_audit.AUDIT_OUTPUT_FILENAMES["excluded"],
}
MODEL_ORDER = (
    "Phyto-Reasoner", "GPT-5", "o3", "Gemini-2.5-Pro",
    "Claude-Opus-4.1", "DeepSeek-R1", "DeepSeek-V3", "Grok-3-Beta",
)
SUMMARY_HEADERS = (
    "Phyto-Reasoner", "GPT-5", "o3", "Gemini 2.5 Pro",
    "Claude Opus 4.1", "DeepSeek-R1", "DeepSeek-V3", "Grok-3-Beta",
)
DETAIL_HEADERS = (
    "Phyto_Reasoner", "GPT-5", "o3", "Gemini-2.5-pro",
    "Claude-Opus-4.1", "DeepSeek-R1", "DeepSeek-V3", "Grok-3-Beta",
)
EXPECTED_COUNTS = {"QA-1": 235, "QA-2": 218, "QA-3": 269, "QA-4": 277}
METRICS = {
    "QA-1": "Accuracy", "QA-2": "Macro-F1",
    "QA-3": "ROUGE-L F1", "QA-4": "ROUGE-L F1",
}
ROUGE_PATTERN = re.compile(
    r"ROUGE-L F1 score=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)
SUMMARY_DECIMALS = 4
SUMMARY_ABS_TOLERANCE = 1e-12


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_workbook(path: Path) -> dict[str, list[tuple]]:
    """Read each sheet once per mode; retain no prompts or responses."""
    from openpyxl import load_workbook
    from openpyxl.utils import get_column_letter

    sheets = {}
    with ExitStack() as stack:
        cached = stack.enter_context(closing(load_workbook(path, read_only=True, data_only=True)))
        formulas = stack.enter_context(closing(load_workbook(path, read_only=True, data_only=False)))
        for name in ("summary", *EXPECTED_COUNTS):
            if name not in cached.sheetnames:
                raise ValueError(f"Missing required sheet {name}.")
            width = 10 if name == "summary" else 25
            rows = []
            value_rows = cached[name].iter_rows(max_col=width)
            formula_rows = formulas[name].iter_rows(max_col=width)
            for row_number, (values, expressions) in enumerate(zip(value_rows, formula_rows, strict=True), 1):
                indices = range(width) if name == "summary" or row_number <= 2 else (0, *range(10, 25, 2))
                selected = []
                for index in indices:
                    value = values[index].value
                    if expressions[index].data_type == "f" and value is None:
                        coordinate = f"{get_column_letter(index + 1)}{row_number}"
                        raise ValueError(f"{name}!{coordinate} has no cached formula value.")
                    selected.append(value)
                rows.append(tuple(selected))
            sheets[name] = rows
    return sheets


def _read_workbook_for_recompute(path: Path) -> dict[str, list[tuple]]:
    """Read available SeedBench detail sheets for audited recomputation."""
    from openpyxl import load_workbook
    from openpyxl.utils import get_column_letter

    sheets: dict[str, list[tuple]] = {}
    with ExitStack() as stack:
        cached = stack.enter_context(closing(load_workbook(path, read_only=True, data_only=True)))
        formulas = stack.enter_context(closing(load_workbook(path, read_only=True, data_only=False)))
        task_sheets = [name for name in EXPECTED_COUNTS if name in cached.sheetnames]
        if not task_sheets:
            raise ValueError("Workbook does not contain any SeedBench task sheets (QA-1..QA-4).")
        for name in task_sheets:
            width = 25
            rows = []
            value_rows = cached[name].iter_rows(max_col=width)
            formula_rows = formulas[name].iter_rows(max_col=width)
            for row_number, (values, expressions) in enumerate(zip(value_rows, formula_rows, strict=True), 1):
                indices = range(width) if row_number <= 2 else (0, *range(9, 25))
                selected = []
                for index in indices:
                    value = values[index].value
                    if expressions[index].data_type == "f" and value is None:
                        coordinate = f"{get_column_letter(index + 1)}{row_number}"
                        raise ValueError(f"{name}!{coordinate} has no cached formula value.")
                    selected.append(value)
                rows.append(tuple(selected))
            sheets[name] = rows
    return sheets


def _score(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must contain a finite numeric score in [0, 1].")
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"{label} must contain a finite numeric score in [0, 1].")
    return result


def _validate_detail(task: str, rows: list[tuple], *, require_exact_count: bool = True) -> list[tuple]:
    from openpyxl.utils import get_column_letter

    expected_count = EXPECTED_COUNTS[task]
    if require_exact_count and len(rows) != expected_count + 2:
        raise ValueError(f"{task} requires exactly {expected_count} item rows; found {len(rows) - 2}.")
    if len(rows) < 3:
        raise ValueError(f"{task} requires at least 1 item row.")
    if rows[0][0] != "ID":
        raise ValueError(f"{task}!A1 must be ID.")
    for index, header in enumerate(DETAIL_HEADERS):
        column = 9 + 2 * index
        if rows[0][column] != header:
            raise ValueError(f"{task}!{get_column_letter(column + 1)}1 must be {header!r}.")
        if rows[1][column:column + 2] != ("Response", "Final judgment result"):
            raise ValueError(f"{task} has invalid response/judgment headers for {MODEL_ORDER[index]}.")
    seen = set()
    for row_number, row in enumerate(rows[2:], 3):
        question_id = row[0]
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(f"{task}!A{row_number} has a missing or invalid ID.")
        if question_id in seen:
            raise ValueError(f"{task}!A{row_number} has a duplicate ID.")
        seen.add(question_id)
    return rows[2:]


def freeze_metrics(source_path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    from openpyxl.utils import get_column_letter
    import pandas as pd

    source_path = Path(source_path)
    sheets = _read_workbook(source_path)
    summary = sheets["summary"]
    if len(summary) != 5 or summary[0] != ("task_id", "metric", *SUMMARY_HEADERS):
        raise ValueError("summary must have the current task/metric/model headers and four task rows.")

    records = []
    rouge_aggregation = {}
    for row_index, (task, count) in enumerate(EXPECTED_COUNTS.items(), 1):
        summary_row = summary[row_index]
        if summary_row[:2] != (task, METRICS[task]):
            raise ValueError(f"summary row {row_index + 1} must be {task} with metric {METRICS[task]}.")
        detail = _validate_detail(task, sheets[task], require_exact_count=True)
        if task in ("QA-3", "QA-4"):
            rouge_aggregation[task] = {}
        for model_index, model in enumerate(MODEL_ORDER):
            summary_cell = f"summary!{get_column_letter(model_index + 3)}{row_index + 1}"
            score = _score(summary_row[model_index + 2], summary_cell)
            if task in ("QA-3", "QA-4"):
                scores = []
                column = get_column_letter(11 + 2 * model_index)
                for row_number, row in enumerate(detail, 3):
                    judgment = row[model_index + 1]
                    label = f"{task}!{column}{row_number}"
                    match = ROUGE_PATTERN.fullmatch(judgment.strip()) if isinstance(judgment, str) else None
                    if match is None:
                        raise ValueError(f"{label} must contain exactly one ROUGE-L F1 score log.")
                    scores.append(_score(float(match.group(1)), label))
                mean = math.fsum(scores) / count
                rounded_mean = round(mean, SUMMARY_DECIMALS)
                if not math.isclose(score, rounded_mean, rel_tol=0, abs_tol=SUMMARY_ABS_TOLERANCE):
                    raise ValueError(f"{summary_cell} disagrees with the four-decimal all-item mean for {task}/{model}.")
                score = rounded_mean
                rouge_aggregation[task][model] = {
                    "mean_unrounded": mean,
                    "zero_count": scores.count(0.0),
                }
            records.append({"Task": task, "Metric": METRICS[task], "Model": model, "Score": score, "N": count})

    provenance = {
        "schema_version": 1,
        "source_sha256": _sha256(source_path),
        "source_rows": dict(EXPECTED_COUNTS),
        "model_order": list(MODEL_ORDER),
        "task_order": list(EXPECTED_COUNTS),
        "source_columns": {
            model: {
                "summary_header": SUMMARY_HEADERS[index],
                "summary_column": get_column_letter(index + 3),
                "detail_header": DETAIL_HEADERS[index],
                "judgment_column": get_column_letter(11 + 2 * index),
            }
            for index, model in enumerate(MODEL_ORDER)
        },
        "metric_definitions": {
            "QA-1": "Accuracy; supplied summary values retained unchanged without reevaluation.",
            "QA-2": (
                "Macro-F1; harmonic mean of sample-averaged precision and sample-averaged recall, "
                "not the mean of per-item F1. Supplied summary values retained unchanged without reevaluation."
            ),
            "QA-3": "Arithmetic mean of all existing per-item ROUGE-L F1 logs, including zeros; equal weights, no filtering or reevaluation.",
            "QA-4": "Arithmetic mean of all existing per-item ROUGE-L F1 logs, including zeros; equal weights, no filtering or reevaluation.",
        },
        "summary_reconciliation": {
            "tasks": ["QA-3", "QA-4"],
            "decimal_places": SUMMARY_DECIMALS,
            "rounding": "Round the complete arithmetic mean to four decimals, preserving the supplied summary/plot precision.",
            "absolute_tolerance": SUMMARY_ABS_TOLERANCE,
        },
        "rouge_aggregation": rouge_aggregation,
    }
    return pd.DataFrame(records, columns=("Task", "Metric", "Model", "Score", "N")), provenance


def write_outputs(table: pd.DataFrame, provenance: dict[str, object], output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / OUTPUT_FILENAMES["metrics"]
    table.to_csv(path, sep="\t", index=False, float_format="%.15g", lineterminator="\n")
    finalized = {**provenance, "outputs": {path.name: _sha256(path)}}
    (output_dir / OUTPUT_FILENAMES["provenance"]).write_text(
        json.dumps(finalized, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )


def _extract_workbook_item_score(task: str, judgment: object) -> float | None:
    if task in ("QA-3", "QA-4") and isinstance(judgment, str):
        match = ROUGE_PATTERN.fullmatch(judgment.strip())
        if match is not None:
            val = float(match.group(1))
            if math.isfinite(val) and 0.0 <= val <= 1.0:
                return val
    elif task == "QA-1":
        if isinstance(judgment, bool):
            return 1.0 if judgment else 0.0
        if isinstance(judgment, Real) and not isinstance(judgment, bool):
            val = float(judgment)
            if val in (0.0, 1.0):
                return val
        if isinstance(judgment, str):
            norm = judgment.strip().casefold()
            if norm in {"1", "true", "correct", "yes"}:
                return 1.0
            if norm in {"0", "false", "incorrect", "wrong", "no"}:
                return 0.0
    return None


def _normalize_workbook_preview(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return str(value)


def _merge_workbook_and_audit_records(
    *,
    source_path: Path | None,
    loaded_records: list[seedbench_answer_audit.AnswerAuditRecord],
) -> list[seedbench_answer_audit.AnswerAuditRecord]:
    if source_path is None:
        return loaded_records

    sheets = _read_workbook_for_recompute(source_path)
    by_item: dict[tuple[str, str, str], list[seedbench_answer_audit.AnswerAuditRecord]] = {}
    for record in loaded_records:
        by_item.setdefault((record.task.strip(), record.question_id.strip(), record.model.strip()), []).append(record)

    merged: list[seedbench_answer_audit.AnswerAuditRecord] = []
    seen_item_keys: set[tuple[str, str, str]] = set()
    for task, rows in sheets.items():
        detail = _validate_detail(task, rows, require_exact_count=False)
        for row in detail:
            question_id = str(row[0]).strip()
            for model_index, model in enumerate(MODEL_ORDER):
                response_cell = _normalize_workbook_preview(row[1 + 2 * model_index])
                judgment_cell = row[2 + 2 * model_index]
                wb_score = _extract_workbook_item_score(task, judgment_cell)
                item_key = (task, question_id, model)
                seen_item_keys.add(item_key)
                matching = by_item.get(item_key, [])
                if not matching:
                    merged.append(
                        seedbench_answer_audit.AnswerAuditRecord(
                            task=task,
                            question_id=question_id,
                            model=model,
                            run_id="run-1",
                            raw_full_answer=None,
                            final_answer=None,
                            display_preview=response_cell,
                            tool_log=None,
                            raw_answer_sha256=None,
                            explicit_empty=False,
                            item_score=wb_score,
                        )
                    )
                else:
                    for rec in matching:
                        preview = rec.display_preview
                        if preview is None:
                            preview = response_cell
                        elif response_cell is not None and response_cell != preview:
                            # Prefer exposing workbook display truncation/mismatch rather than hiding it.
                            preview = response_cell
                        merged.append(
                            seedbench_answer_audit.AnswerAuditRecord(
                                task=rec.task,
                                question_id=rec.question_id,
                                model=rec.model,
                                run_id=rec.run_id,
                                raw_full_answer=rec.raw_full_answer,
                                final_answer=rec.final_answer,
                                display_preview=preview,
                                tool_log=rec.tool_log,
                                raw_answer_sha256=rec.raw_answer_sha256,
                                explicit_empty=rec.explicit_empty,
                                item_score=rec.item_score if rec.item_score is not None else wb_score,
                                precision=rec.precision,
                                recall=rec.recall,
                            )
                        )

    for item_key, extras in by_item.items():
        if item_key not in seen_item_keys:
            merged.extend(extras)
    return merged


def _dominant_exclusion_status(items: Sequence[seedbench_answer_audit.AnswerAuditResult]) -> str:
    counts = Counter(item.status for item in items if not item.scorable)
    if not counts:
        return audit_common.STATUS_UNVERIFIED
    if len(counts) == 1:
        return next(iter(counts))
    for preferred in (
        audit_common.STATUS_TRUNCATED,
        audit_common.STATUS_LOG_CONTAMINATED,
        audit_common.STATUS_UNVERIFIED,
        audit_common.STATUS_NOT_MEASURED,
        audit_common.STATUS_INVALID_FORMAT,
    ):
        if counts.get(preferred, 0) > 0:
            return preferred
    return counts.most_common(1)[0][0]


def recompute_metrics(
    *,
    source_path: Path | None = None,
    audit_records_path: Path | None = None,
    audit_records: Sequence[seedbench_answer_audit.AnswerAuditRecord | Mapping[str, Any]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Recompute SeedBench summaries strictly through the answer-audit truncation/contamination gate."""
    import pandas as pd

    if source_path is None and audit_records_path is None and audit_records is None:
        raise ValueError("Recompute mode requires --source and/or --audit-records.")
    if audit_records_path is not None and audit_records is not None:
        raise ValueError("Provide either audit_records_path or audit_records, not both.")

    source_sha256: dict[str, Path | str] = {}
    loaded_records: list[seedbench_answer_audit.AnswerAuditRecord] = []
    if audit_records_path is not None:
        audit_records_path = Path(audit_records_path)
        loaded_records = seedbench_answer_audit.load_audit_records(audit_records_path)
        source_sha256["audit_records"] = audit_records_path
    elif audit_records is not None:
        loaded_records = [
            item if isinstance(item, seedbench_answer_audit.AnswerAuditRecord)
            else seedbench_answer_audit.record_from_mapping(item)
            for item in audit_records
        ]
        source_sha256["audit_records"] = audit_common.canonical_json_digest(
            [
                {
                    "task": r.task,
                    "question_id": r.question_id,
                    "model": r.model,
                    "run_id": r.run_id,
                    "raw_answer_sha256": r.raw_answer_sha256 or "",
                }
                for r in loaded_records
            ]
        )

    if source_path is not None:
        source_path = Path(source_path)
        source_sha256["source_workbook"] = source_path

    merged_records = _merge_workbook_and_audit_records(
        source_path=source_path,
        loaded_records=loaded_records,
    )
    results, audit_summary = seedbench_answer_audit.audit_answer_records(merged_records)
    audit_df, excluded_df = seedbench_answer_audit.results_to_dataframes(results)

    grouped: dict[tuple[str, str], list[seedbench_answer_audit.AnswerAuditResult]] = {}
    for res in results:
        grouped.setdefault((res.task, res.model), []).append(res)

    known_tasks = [t for t in EXPECTED_COUNTS if any(k[0] == t for k in grouped)]
    extra_tasks = sorted({k[0] for k in grouped} - set(EXPECTED_COUNTS))
    ordered_tasks = known_tasks + extra_tasks

    known_models = [m for m in MODEL_ORDER if any(k[1] == m for k in grouped)]
    extra_models = sorted({k[1] for k in grouped} - set(MODEL_ORDER))
    ordered_models = known_models + extra_models

    summary_rows: list[dict[str, object]] = []
    qa2_details: dict[str, dict[str, object]] = {}
    for task in ordered_tasks:
        metric = METRICS.get(task, "Score")
        for model in ordered_models:
            items = grouped.get((task, model))
            if not items:
                continue
            cohort_n = len(items)
            scorable_items = [item for item in items if item.scorable]
            scorable_n = len(scorable_items)
            excluded_n = cohort_n - scorable_n

            score: float = float("nan")
            status: str
            if scorable_n == 0:
                status = _dominant_exclusion_status(items)
            elif task == "QA-2":
                if all(item.precision is not None and item.recall is not None for item in scorable_items):
                    mean_precision = math.fsum(float(item.precision) for item in scorable_items) / scorable_n
                    mean_recall = math.fsum(float(item.recall) for item in scorable_items) / scorable_n
                    if mean_precision + mean_recall == 0.0:
                        score = 0.0
                    else:
                        score = round(
                            (2.0 * mean_precision * mean_recall) / (mean_precision + mean_recall),
                            SUMMARY_DECIMALS,
                        )
                    all_zero = all(item.status == audit_common.STATUS_MEASURED_ZERO for item in scorable_items)
                    status = audit_common.STATUS_MEASURED_ZERO if (score == 0.0 and all_zero) else audit_common.STATUS_MEASURED
                    qa2_details[model] = {
                        "mean_precision": mean_precision,
                        "mean_recall": mean_recall,
                        "scorable_n": scorable_n,
                        "cohort_n": cohort_n,
                    }
                else:
                    status = audit_common.STATUS_UNVERIFIED
            else:
                if all(item.item_score is not None for item in scorable_items):
                    mean_score = math.fsum(float(item.item_score) for item in scorable_items) / scorable_n
                    score = round(mean_score, SUMMARY_DECIMALS)
                    all_zero = all(item.status == audit_common.STATUS_MEASURED_ZERO for item in scorable_items)
                    status = audit_common.STATUS_MEASURED_ZERO if (score == 0.0 and all_zero) else audit_common.STATUS_MEASURED
                else:
                    status = audit_common.STATUS_UNVERIFIED

            summary_rows.append(
                {
                    "Task": task,
                    "Metric": metric,
                    "Model": model,
                    "Score": score,
                    "N": scorable_n,
                    "CohortN": cohort_n,
                    "ScorableN": scorable_n,
                    "ExcludedN": excluded_n,
                    "CohortComplete": excluded_n == 0,
                    "Status": status,
                }
            )

    summary_df = pd.DataFrame(
        summary_rows,
        columns=(
            "Task",
            "Metric",
            "Model",
            "Score",
            "N",
            "CohortN",
            "ScorableN",
            "ExcludedN",
            "CohortComplete",
            "Status",
        ),
    )
    provenance_meta: dict[str, object] = {
        "schema_version": 2,
        "rule_version": seedbench_answer_audit.RULE_VERSION,
        "mode": "recompute",
        "source_sha256": source_sha256,
        "denominators": {
            "total_records": audit_summary["total_records"],
            "scorable_records": audit_summary["scorable_records"],
            "excluded_records": audit_summary["excluded_records"],
        },
        "exclusions": audit_summary["exclusions"],
        "extra": {
            "status_counts": audit_summary["status_counts"],
            "metric_definitions": {
                "QA-1": "Accuracy over verified scorable items only; truncated/log-contaminated/unverified items excluded.",
                "QA-2": (
                    "Macro-F1; harmonic mean of sample-averaged precision and sample-averaged recall over verified "
                    "scorable items only, not the mean of per-item F1."
                ),
                "QA-3": "Arithmetic mean of verified scorable per-item ROUGE-L F1 scores; truncated/contaminated items excluded.",
                "QA-4": "Arithmetic mean of verified scorable per-item ROUGE-L F1 scores; truncated/contaminated items excluded.",
            },
            "qa2_sample_averaged_components": qa2_details,
        },
    }
    return summary_df, audit_df, excluded_df, provenance_meta


def write_recomputed_outputs(
    summary_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    excluded_df: pd.DataFrame,
    provenance_meta: Mapping[str, Any],
    output_dir: Path,
    *,
    input_paths: Sequence[Path] = (),
    repo_root: Path = audit_common.REPO_ROOT,
) -> dict[str, Any]:
    """Write isolated recomputed SeedBench outputs and sanitized provenance sidecar."""
    isolated_dir = audit_common.ensure_isolated_output_dir(
        Path(output_dir),
        topic=seedbench_answer_audit.AUDIT_TOPIC,
        input_paths=input_paths,
        protected_dirs=(repo_root / "Supplementary Fig. 20",),
        repo_root=repo_root,
    )

    metrics_path = isolated_dir / RECOMPUTE_OUTPUT_FILENAMES["metrics"]
    audit_path = isolated_dir / RECOMPUTE_OUTPUT_FILENAMES["audit"]
    excluded_path = isolated_dir / RECOMPUTE_OUTPUT_FILENAMES["excluded"]
    provenance_path = isolated_dir / RECOMPUTE_OUTPUT_FILENAMES["provenance"]

    metrics_sha = audit_common.write_tsv(summary_df, metrics_path)
    audit_sha = audit_common.write_tsv(audit_df, audit_path)
    excluded_sha = audit_common.write_tsv(excluded_df, excluded_path)

    audit_common.write_provenance(
        provenance_path,
        schema_version=int(provenance_meta["schema_version"]),
        rule_version=str(provenance_meta["rule_version"]),
        mode=str(provenance_meta["mode"]),
        source_sha256=provenance_meta["source_sha256"],
        outputs={
            metrics_path.name: metrics_sha,
            audit_path.name: audit_sha,
            excluded_path.name: excluded_sha,
        },
        denominators=provenance_meta.get("denominators"),
        exclusions=provenance_meta.get("exclusions"),
        extra=provenance_meta.get("extra"),
    )
    return json.loads(provenance_path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=False, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("legacy", "recompute"), default="legacy")
    parser.add_argument("--audit-records", type=Path, required=False, default=None)
    args = parser.parse_args(argv)

    if args.mode == "legacy":
        if args.source is None:
            parser.error("--source is required in legacy mode.")
        if args.audit_records is not None:
            parser.error("--audit-records is only supported with --mode recompute.")
        table, provenance = freeze_metrics(args.source)
        write_outputs(table, provenance, args.output_dir)
        return 0

    if args.source is None and args.audit_records is None:
        parser.error("--mode recompute requires --source and/or --audit-records.")

    summary_df, audit_df, excluded_df, provenance_meta = recompute_metrics(
        source_path=args.source,
        audit_records_path=args.audit_records,
    )
    input_paths = [p for p in (args.source, args.audit_records) if p is not None]
    write_recomputed_outputs(
        summary_df,
        audit_df,
        excluded_df,
        provenance_meta,
        args.output_dir,
        input_paths=input_paths,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
