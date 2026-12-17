"""Freeze or recompute Fig. 2a-c benchmark metrics from source workbooks."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

try:
    from scripts.audit_common import (
        REPO_ROOT,
        ensure_isolated_output_dir,
        sha256_file,
        write_provenance,
        write_tsv,
    )
except ModuleNotFoundError:  # pragma: no cover - direct script execution under python -S
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.audit_common import (
        REPO_ROOT,
        ensure_isolated_output_dir,
        sha256_file,
        write_provenance,
        write_tsv,
    )

if TYPE_CHECKING:
    import pandas as pd


OUTPUT_FILENAMES = {
    "knowledge": "PhytoBench-Knowledge-for_plot.tsv",
    "data": "PhytoBench-Data-for_plot.tsv",
    "analysis": "PhytoBench-Analysis-for_plot.tsv",
    "provenance": "PhytoBench-Core-for_plot-provenance.json",
}
RECOMPUTE_SUMMARY_FILENAME = "PhytoBench-Core-recompute-summary.tsv"
RECOMPUTE_DIAGNOSTIC_FILENAME = "candidate_columns.tsv"
RECOMPUTE_TOPIC = "fig2-recompute"
RECOMPUTE_RULE_VERSION = "fig2_core_recompute_v1"

MODEL_ORDER = (
    "Phyto-Reasoner",
    "Phyto-Chatbot",
    "GPT-5",
    "o3",
    "Gemini-2.5-Pro",
    "Claude-Opus-4.1",
    "Grok-3-Beta",
    "Deepseek-V3",
    "Deepseek-R1",
)

PRIMARY_ANALYSIS_SPECIES = "Oryza_sativa"
FIG2A_MANUSCRIPT_SOURCE = {
    "panel": "Fig. 2a",
    "source_document": "2025-11-31329A-Z_Article_File-20260727.working.md",
    "source_sha256": (
        "2e25c9e62d396c22ef764f8f70cccfdb143617de0f73361de80f95e4613ec964"
    ),
}
FIG2A_MANUSCRIPT_VALUES = {
    "Phyto-Chatbot": {
        "IdentificationAccuracy": 0.72,
        "TraceBLEU4": 0.084,
    }
}
ANALYSIS_SCORE_COLUMNS = {
    "PlanScore": "Plan_Score",
    "ToolScore": "Tool_Score",
    "ParameterScore": "Parameter_Score",
    "RateScore": "Rate_Score",
}

SOURCE_COLUMNS = {
    "Phyto-Reasoner": {
        "knowledge_identification": ("Phyto-Reasoner (hybrid + rerank)",),
        "knowledge_trace": ("Phyto-Reasoner (semantic)",),
        "data": ("Phyto-Reasoner (Knowledge Agent)",),
        "analysis": ("Phyto-Reasoner (Knowledge Agent)",),
    },
    "Phyto-Chatbot": {
        "knowledge_identification": ("Phyto-Chatbot (hybrid + rerank)",),
        "knowledge_trace": ("Phyto-Chatbot (semantic)",),
        "data": ("Phyto-Chatbot (Knowledge Agent)",),
        "analysis": ("Phyto-ChatBot (Knowledge Agent)",),
    },
    "GPT-5": {
        "knowledge_identification": ("GPT-5",),
        "knowledge_trace": ("GPT-5",),
        "data": ("GPT-5",),
        "analysis": ("GPT-5",),
    },
    "o3": {
        "knowledge_identification": ("o3",),
        "knowledge_trace": ("o3",),
        "data": ("o3",),
        "analysis": ("o3",),
    },
    "Gemini-2.5-Pro": {
        "knowledge_identification": ("Gemini-2.5-Pro",),
        "knowledge_trace": ("Gemini-2.5-Pro",),
        "data": ("Gemini-2.5-Pro",),
        "analysis": ("Gemini-2.5-Pro",),
    },
    "Claude-Opus-4.1": {
        "knowledge_identification": ("Claude-Opus-4.1",),
        "knowledge_trace": ("Claude-Opus-4.1",),
        "data": ("Claude-Opus-4.1",),
        "analysis": ("Claude-Opus-4.1",),
    },
    "Grok-3-Beta": {
        "knowledge_identification": ("Grok-3-Beta",),
        "knowledge_trace": ("Grok-3-Beta",),
        "data": ("Grok-3-Beta",),
        "analysis": ("Grok-3-Beta",),
    },
    "Deepseek-V3": {
        "knowledge_identification": ("DeepSeek-V3",),
        "knowledge_trace": ("DeepSeek-V3",),
        "data": ("DeepSeek-V3",),
        "analysis": ("DeepSeek-V3",),
    },
    "Deepseek-R1": {
        "knowledge_identification": ("DeepSeek-R1",),
        "knowledge_trace": ("DeepSeek-R1",),
        "data": ("DeepSeek-R1",),
        "analysis": ("DeepSeek-R1",),
    },
}

BENCHMARK_METRICS: dict[str, tuple[str, ...]] = {
    "knowledge_identification": ("Judgment",),
    "knowledge_trace": ("BLEU-4",),
    "data": ("Judgment",),
    "analysis": (*ANALYSIS_SCORE_COLUMNS.values(), "Total_Score"),
}
BENCHMARK_ORDER = (
    "knowledge_identification",
    "knowledge_trace",
    "data",
    "analysis",
)
_RETRIEVAL_TAG_PATTERN = re.compile(r"\((semantic|hybrid\s*\+\s*rerank)\)", re.IGNORECASE)


@dataclass(frozen=True)
class ColumnConfigEntry:
    """Explicit frozen source-column specification for recompute mode."""

    model: str
    benchmark: str
    config_id: str
    retrieval_mode: str
    header: str
    metric: str = "*"
    original_col_index: int | None = None


@dataclass(frozen=True)
class WorkbookColumn:
    """Unmangled workbook column metadata extracted from Excel header rows."""

    col_index: int
    excel_col_letter: str
    header0: str
    header1: str
    non_null_count: int


class ColumnResolutionError(ValueError):
    """Raised when recompute column resolution fails due to ambiguity or missing proof."""

    def __init__(self, message: str, *, candidates: Any = None) -> None:
        super().__init__(message)
        self.candidates = candidates


def _build_default_frozen_config() -> tuple[ColumnConfigEntry, ...]:
    entries: list[ColumnConfigEntry] = []
    for model in MODEL_ORDER:
        slug = model.lower().replace(".", "_")
        for benchmark in BENCHMARK_ORDER:
            header = SOURCE_COLUMNS[model][benchmark][0]
            if model in {"Phyto-Reasoner", "Phyto-Chatbot"}:
                if benchmark == "knowledge_identification":
                    retrieval_mode = "hybrid + rerank"
                    config_id = f"{slug}:{benchmark}:hybrid_rerank"
                elif benchmark == "knowledge_trace":
                    retrieval_mode = "semantic"
                    config_id = f"{slug}:{benchmark}:semantic"
                else:
                    retrieval_mode = "knowledge_agent"
                    config_id = f"{slug}:{benchmark}:knowledge_agent"
            else:
                retrieval_mode = "direct"
                config_id = f"{slug}:{benchmark}:direct"
            metric = "*" if benchmark == "analysis" else BENCHMARK_METRICS[benchmark][0]
            entries.append(
                ColumnConfigEntry(
                    model=model,
                    benchmark=benchmark,
                    config_id=config_id,
                    retrieval_mode=retrieval_mode,
                    header=header,
                    metric=metric,
                    original_col_index=None,
                )
            )
    return tuple(entries)


FROZEN_COLUMN_CONFIG: tuple[ColumnConfigEntry, ...] = _build_default_frozen_config()


def _clean_header(value: object) -> str:
    return " ".join(str(value).strip().split())


def _normalize_retrieval_mode(value: str) -> str:
    cleaned = _clean_header(value).casefold()
    cleaned = re.sub(r"\s*\+\s*", " + ", cleaned)
    return cleaned


def _read_workbook(path: Path) -> pd.DataFrame:
    import pandas as pd

    if not path.is_file():
        raise FileNotFoundError(f"Workbook does not exist: {path}")
    frame = pd.read_excel(path, header=[1, 2])
    if frame.empty:
        raise ValueError(f"Workbook has no data rows: {path}")
    return frame


def _read_workbook_with_columns(path: Path) -> tuple[pd.DataFrame, list[WorkbookColumn]]:
    from openpyxl import load_workbook
    from openpyxl.utils import get_column_letter

    frame = _read_workbook(path)
    columns: list[WorkbookColumn] = []
    with closing(load_workbook(path, read_only=False, data_only=True)) as workbook:
        worksheet = workbook.active
        merged_values: dict[tuple[int, int], object] = {}
        for cell_range in worksheet.merged_cells.ranges:
            if cell_range.min_row <= 3 and cell_range.max_row >= 2:
                top_left = worksheet.cell(
                    row=cell_range.min_row, column=cell_range.min_col
                ).value
                for row_idx in range(
                    max(2, cell_range.min_row), min(3, cell_range.max_row) + 1
                ):
                    for col_idx in range(cell_range.min_col, cell_range.max_col + 1):
                        merged_values[(row_idx, col_idx)] = top_left

        previous_h0 = ""
        for col_index in range(frame.shape[1]):
            excel_col = col_index + 1
            raw_h0 = merged_values.get(
                (2, excel_col), worksheet.cell(row=2, column=excel_col).value
            )
            raw_h1 = merged_values.get(
                (3, excel_col), worksheet.cell(row=3, column=excel_col).value
            )
            h0 = _clean_header(raw_h0) if raw_h0 is not None else ""
            h1 = _clean_header(raw_h1) if raw_h1 is not None else ""
            if h0:
                previous_h0 = h0
            elif h1:
                h0 = previous_h0
            columns.append(
                WorkbookColumn(
                    col_index=col_index,
                    excel_col_letter=get_column_letter(excel_col),
                    header0=h0,
                    header1=h1,
                    non_null_count=int(frame.iloc[:, col_index].notna().sum()),
                )
            )
    return frame, columns


def _matching_columns(
    frame: pd.DataFrame,
    model_aliases: Iterable[str],
    metric: str,
) -> list[tuple[object, object]]:
    aliases = {_clean_header(alias) for alias in model_aliases}
    return [
        column
        for column in frame.columns
        if _clean_header(column[0]) in aliases
        and _clean_header(column[1]) == metric
    ]


def _metric_series(
    frame: pd.DataFrame,
    model_aliases: Iterable[str],
    metric: str,
) -> pd.Series:
    matches = _matching_columns(frame, model_aliases, metric)
    if len(matches) != 1:
        aliases = ", ".join(model_aliases)
        raise ValueError(
            f"Expected one {metric!r} column for {aliases}; found {len(matches)}."
        )
    return frame[matches[0]]


def _base_series(frame: pd.DataFrame, name: str) -> pd.Series:
    matches = [
        column
        for column in frame.columns
        if _clean_header(column[0]) == name
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one base column named {name!r}; found {len(matches)}."
        )
    return frame[matches[0]]


def _base_series_unmangled(
    frame: pd.DataFrame, columns: Sequence[WorkbookColumn], name: str
) -> pd.Series:
    matches = [col for col in columns if col.header0 == name]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one base column named {name!r}; found {len(matches)}."
        )
    return frame.iloc[:, matches[0].col_index]


def _numeric_series(
    series: pd.Series,
    *,
    label: str,
    lower: float,
    upper: float,
) -> pd.Series:
    import numpy as np
    import pandas as pd

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        invalid_count = int(numeric.isna().sum())
        raise ValueError(
            f"{label} contains {invalid_count} missing or nonnumeric values."
        )
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"{label} contains nonfinite values.")
    invalid = ~numeric.between(lower, upper)
    if invalid.any():
        bad = numeric.loc[invalid].head().tolist()
        raise ValueError(
            f"{label} must be within [{lower}, {upper}]; examples: {bad}"
        )
    return numeric.astype(float)


def _judgment_series(series: pd.Series, *, label: str) -> pd.Series:
    import numpy as np

    def normalize(value: object) -> float:
        if isinstance(value, (bool, np.bool_)):
            return float(value)
        if isinstance(value, (int, float, np.integer, np.floating)):
            if value in (0, 1):
                return float(value)
        if isinstance(value, str):
            normalized = value.strip().casefold()
            if normalized in {"true", "1"}:
                return 1.0
            if normalized in {"false", "0"}:
                return 0.0
        return np.nan

    normalized = series.map(normalize)
    if normalized.isna().any():
        raise ValueError(
            f"{label} contains {int(normalized.isna().sum())} invalid judgments."
        )
    return normalized.astype(float)


def _validate_unique_key(
    frame: pd.DataFrame,
    series: pd.Series,
    *,
    label: str,
) -> None:
    if series.isna().any():
        raise ValueError(f"{label} contains missing identifiers.")
    if series.duplicated().any():
        raise ValueError(f"{label} contains duplicate identifiers.")
    if len(series) != len(frame):
        raise ValueError(f"{label} does not align with the workbook rows.")


def _parse_column_config(
    column_config: Any,
) -> dict[tuple[str, str, str], ColumnConfigEntry]:
    raw_entries: list[ColumnConfigEntry] = []
    if column_config is None:
        raw_entries = list(FROZEN_COLUMN_CONFIG)
    else:
        loaded = column_config
        if isinstance(loaded, (str, Path)):
            config_path = Path(loaded)
            if not config_path.is_file():
                raise FileNotFoundError(f"Column config does not exist: {config_path}")
            loaded = json.loads(config_path.read_text(encoding="utf-8"))

        if isinstance(loaded, Mapping):
            for model, benchmarks in loaded.items():
                if not isinstance(benchmarks, Mapping):
                    raise ValueError(
                        f"Column config for model {model!r} must be a mapping."
                    )
                for benchmark, spec in benchmarks.items():
                    if isinstance(spec, ColumnConfigEntry):
                        raw_entries.append(spec)
                        continue
                    if not isinstance(spec, Mapping):
                        raise ValueError(
                            f"Column config for ({model!r}, {benchmark!r}) must be a mapping."
                        )
                    metric_overrides = spec.get("metrics")
                    if isinstance(metric_overrides, Mapping):
                        for metric_name, metric_spec in metric_overrides.items():
                            merged = dict(spec)
                            if isinstance(metric_spec, Mapping):
                                merged.update(metric_spec)
                            raw_entries.append(
                                _entry_from_mapping(
                                    merged,
                                    model=str(model),
                                    benchmark=str(benchmark),
                                    metric=str(metric_name),
                                )
                            )
                    else:
                        default_metric = (
                            "*"
                            if benchmark == "analysis"
                            else BENCHMARK_METRICS.get(str(benchmark), ("*",))[0]
                        )
                        raw_entries.append(
                            _entry_from_mapping(
                                spec,
                                model=str(model),
                                benchmark=str(benchmark),
                                metric=str(spec.get("metric", default_metric)),
                            )
                        )
        elif isinstance(loaded, Sequence) and not isinstance(loaded, (bytes, str)):
            for item in loaded:
                if isinstance(item, ColumnConfigEntry):
                    raw_entries.append(item)
                elif isinstance(item, Mapping):
                    raw_entries.append(_entry_from_mapping(item))
                else:
                    raise ValueError("Column config items must be ColumnConfigEntry or mapping.")
        else:
            raise ValueError("Unsupported column_config format.")

    lookup: dict[tuple[str, str, str], ColumnConfigEntry] = {}
    for entry in raw_entries:
        key = (entry.model, entry.benchmark, entry.metric)
        if key in lookup:
            raise ValueError(f"Duplicate column config entry for {key}.")
        lookup[key] = entry
    return lookup


def _entry_from_mapping(
    mapping: Mapping[str, Any],
    *,
    model: str | None = None,
    benchmark: str | None = None,
    metric: str | None = None,
) -> ColumnConfigEntry:
    resolved_model = str(mapping.get("model", model or "")).strip()
    resolved_benchmark = str(mapping.get("benchmark", benchmark or "")).strip()
    resolved_metric = str(mapping.get("metric", metric or "*")).strip() or "*"
    raw_config_id = mapping.get("config_id", "")
    raw_retrieval_mode = mapping.get("retrieval_mode", "")
    raw_header = mapping.get("header", "")
    raw_col_index = mapping.get("original_col_index")
    if isinstance(raw_col_index, bool):
        raise ValueError("original_col_index cannot be a boolean.")
    col_index: int | None
    if raw_col_index is None or raw_col_index == "":
        col_index = None
    else:
        col_index = int(raw_col_index)
    return ColumnConfigEntry(
        model=resolved_model,
        benchmark=resolved_benchmark,
        config_id="" if raw_config_id is None else str(raw_config_id).strip(),
        retrieval_mode=(
            "" if raw_retrieval_mode is None else str(raw_retrieval_mode).strip()
        ),
        header="" if raw_header is None else _clean_header(raw_header),
        metric=resolved_metric,
        original_col_index=col_index,
    )


def _diagnostic_row(
    *,
    benchmark: str,
    model: str,
    metric: str,
    entry: ColumnConfigEntry | None,
    candidate: WorkbookColumn | None,
    reason: str,
) -> dict[str, object]:
    return {
        "benchmark": benchmark,
        "model": model,
        "metric": metric,
        "expected_config_id": entry.config_id if entry is not None else "",
        "expected_retrieval_mode": entry.retrieval_mode if entry is not None else "",
        "expected_header": entry.header if entry is not None else "",
        "expected_original_col_index": (
            ""
            if entry is None or entry.original_col_index is None
            else entry.original_col_index
        ),
        "candidate_col_index": "" if candidate is None else candidate.col_index,
        "excel_col_letter": "" if candidate is None else candidate.excel_col_letter,
        "raw_header_0": "" if candidate is None else candidate.header0,
        "raw_header_1": "" if candidate is None else candidate.header1,
        "non_null_count": "" if candidate is None else candidate.non_null_count,
        "diagnostic_reason": reason,
    }


def _candidate_columns_for_model(
    columns: Sequence[WorkbookColumn],
    *,
    model: str,
    expected_header: str,
    metric: str,
) -> list[WorkbookColumn]:
    exact = [
        col for col in columns if col.header0 == expected_header and col.header1 == metric
    ]
    if exact:
        return exact
    model_token = model.casefold()
    related = [
        col
        for col in columns
        if col.header1 == metric and model_token in col.header0.casefold()
    ]
    return related


def _resolve_recompute_columns(
    workbooks: Mapping[str, tuple[Any, list[WorkbookColumn]]],
    config_lookup: Mapping[tuple[str, str, str], ColumnConfigEntry],
    *,
    diagnostics_output_dir: Path | None = None,
) -> dict[tuple[str, str, str], tuple[ColumnConfigEntry, WorkbookColumn]]:
    resolved: dict[tuple[str, str, str], tuple[ColumnConfigEntry, WorkbookColumn]] = {}
    diagnostics: list[dict[str, object]] = []
    errors: list[str] = []

    for benchmark in BENCHMARK_ORDER:
        _, columns = workbooks[benchmark]
        for model in MODEL_ORDER:
            for metric in BENCHMARK_METRICS[benchmark]:
                entry = config_lookup.get((model, benchmark, metric))
                if entry is None:
                    entry = config_lookup.get((model, benchmark, "*"))
                if entry is None:
                    reason = "missing_config_entry"
                    errors.append(f"{benchmark}/{model}/{metric}: {reason}")
                    candidates = _candidate_columns_for_model(
                        columns, model=model, expected_header="", metric=metric
                    )
                    if candidates:
                        for cand in candidates:
                            diagnostics.append(
                                _diagnostic_row(
                                    benchmark=benchmark,
                                    model=model,
                                    metric=metric,
                                    entry=None,
                                    candidate=cand,
                                    reason=reason,
                                )
                            )
                    else:
                        diagnostics.append(
                            _diagnostic_row(
                                benchmark=benchmark,
                                model=model,
                                metric=metric,
                                entry=None,
                                candidate=None,
                                reason=reason,
                            )
                        )
                    continue

                proof_reason: str | None = None
                if not entry.config_id:
                    proof_reason = "missing_config_id"
                elif not entry.retrieval_mode:
                    proof_reason = "missing_retrieval_mode"
                elif not entry.header:
                    proof_reason = "missing_header"
                else:
                    tag_match = _RETRIEVAL_TAG_PATTERN.search(entry.header)
                    if tag_match is not None:
                        header_mode = _normalize_retrieval_mode(tag_match.group(1))
                        config_mode = _normalize_retrieval_mode(entry.retrieval_mode)
                        if header_mode != config_mode:
                            proof_reason = "retrieval_mode_header_mismatch"

                if proof_reason is not None:
                    errors.append(f"{benchmark}/{model}/{metric}: {proof_reason}")
                    candidates = _candidate_columns_for_model(
                        columns, model=model, expected_header=entry.header, metric=metric
                    )
                    for cand in candidates or [None]:
                        diagnostics.append(
                            _diagnostic_row(
                                benchmark=benchmark,
                                model=model,
                                metric=metric,
                                entry=entry,
                                candidate=cand,
                                reason=proof_reason,
                            )
                        )
                    continue

                exact_matches = [
                    col
                    for col in columns
                    if col.header0 == entry.header and col.header1 == metric
                ]

                if entry.original_col_index is not None:
                    if entry.original_col_index < 0 or entry.original_col_index >= len(columns):
                        reason = "col_index_out_of_range"
                        errors.append(
                            f"{benchmark}/{model}/{metric}: {reason} ({entry.original_col_index})"
                        )
                        for cand in exact_matches or [None]:
                            diagnostics.append(
                                _diagnostic_row(
                                    benchmark=benchmark,
                                    model=model,
                                    metric=metric,
                                    entry=entry,
                                    candidate=cand,
                                    reason=reason,
                                )
                            )
                        continue
                    indexed_col = columns[entry.original_col_index]
                    if indexed_col.header0 != entry.header or indexed_col.header1 != metric:
                        reason = "col_index_header_mismatch"
                        errors.append(
                            f"{benchmark}/{model}/{metric}: {reason} at index {entry.original_col_index}"
                        )
                        candidates = exact_matches or [indexed_col]
                        if indexed_col not in candidates:
                            candidates = [*candidates, indexed_col]
                        for cand in candidates:
                            diagnostics.append(
                                _diagnostic_row(
                                    benchmark=benchmark,
                                    model=model,
                                    metric=metric,
                                    entry=entry,
                                    candidate=cand,
                                    reason=reason,
                                )
                            )
                        continue
                    resolved[(model, benchmark, metric)] = (entry, indexed_col)
                    continue

                if len(exact_matches) == 1:
                    resolved[(model, benchmark, metric)] = (entry, exact_matches[0])
                    continue

                if len(exact_matches) > 1:
                    reason = "duplicate_header_missing_col_index"
                    cols_desc = ", ".join(
                        f"{col.col_index} ({col.excel_col_letter})" for col in exact_matches
                    )
                    errors.append(
                        f"{benchmark}/{model}/{metric}: {reason}; candidates [{cols_desc}]"
                    )
                    for cand in exact_matches:
                        diagnostics.append(
                            _diagnostic_row(
                                benchmark=benchmark,
                                model=model,
                                metric=metric,
                                entry=entry,
                                candidate=cand,
                                reason=reason,
                            )
                        )
                    continue

                reason = "column_not_found"
                errors.append(
                    f"{benchmark}/{model}/{metric}: {reason} for header {entry.header!r}"
                )
                candidates = _candidate_columns_for_model(
                    columns, model=model, expected_header=entry.header, metric=metric
                )
                for cand in candidates or [None]:
                    diagnostics.append(
                        _diagnostic_row(
                            benchmark=benchmark,
                            model=model,
                            metric=metric,
                            entry=entry,
                            candidate=cand,
                            reason=reason,
                        )
                    )

    if errors:
        import pandas as pd

        diag_frame = pd.DataFrame(diagnostics)
        if diagnostics_output_dir is not None:
            write_tsv(diag_frame, diagnostics_output_dir / RECOMPUTE_DIAGNOSTIC_FILENAME)
        raise ColumnResolutionError(
            "Recompute column resolution failed: " + "; ".join(errors),
            candidates=diag_frame,
        )

    return resolved


def _load_historical_tables(
    historical_dir: Path | None,
) -> tuple[dict[tuple[str, str], float], dict[str, float], dict[tuple[str, str], float], dict[str, float]]:
    import pandas as pd

    knowledge_map: dict[tuple[str, str], float] = {}
    data_map: dict[str, float] = {}
    analysis_obs_map: dict[tuple[str, str], float] = {}
    analysis_mean_map: dict[str, float] = {}

    if historical_dir is not None and not historical_dir.is_dir():
        raise FileNotFoundError(f"Historical directory does not exist: {historical_dir}")

    base_dir = historical_dir if historical_dir is not None else (REPO_ROOT / "Fig. 2")
    knowledge_file = base_dir / OUTPUT_FILENAMES["knowledge"]
    data_file = base_dir / OUTPUT_FILENAMES["data"]
    analysis_file = base_dir / OUTPUT_FILENAMES["analysis"]

    if historical_dir is not None:
        for required_file in (knowledge_file, data_file, analysis_file):
            if not required_file.is_file():
                raise FileNotFoundError(f"Missing historical TSV: {required_file}")

    if knowledge_file.is_file():
        k_df = pd.read_csv(knowledge_file, sep="\t")
        for row in k_df.itertuples(index=False):
            knowledge_map[(str(row.Model), "IdentificationAccuracy")] = float(
                row.IdentificationAccuracy
            )
            knowledge_map[(str(row.Model), "TraceBLEU4")] = float(row.TraceBLEU4)

    if data_file.is_file():
        d_df = pd.read_csv(data_file, sep="\t")
        for row in d_df.itertuples(index=False):
            data_map[str(row.Model)] = float(row.Accuracy)

    if analysis_file.is_file():
        a_df = pd.read_csv(analysis_file, sep="\t")
        for row in a_df.itertuples(index=False):
            analysis_obs_map[(str(row.ObservationID), str(row.Model))] = float(
                row.TotalScore
            )
        for model, mean_val in a_df.groupby("Model", sort=False)["TotalScore"].mean().items():
            analysis_mean_map[str(model)] = float(mean_val)

    return knowledge_map, data_map, analysis_obs_map, analysis_mean_map


def _json_safe_float(value: float | None) -> float | None:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return float(value)


def recompute_core_metrics(
    *,
    knowledge_identification_path: Path,
    knowledge_trace_path: Path,
    data_path: Path,
    analysis_path: Path,
    output_dir: Path | None = None,
    column_config: Any = None,
    historical_dir: Path | None = None,
    diagnostics_dir: Path | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Recompute Fig. 2a-c metrics strictly from workbooks without manuscript overrides."""
    import numpy as np
    import pandas as pd

    input_paths = [
        knowledge_identification_path,
        knowledge_trace_path,
        data_path,
        analysis_path,
    ]
    if historical_dir is not None:
        input_paths.append(historical_dir)

    validated_output_dir: Path | None = None
    if output_dir is not None:
        validated_output_dir = ensure_isolated_output_dir(
            output_dir,
            topic=RECOMPUTE_TOPIC,
            input_paths=input_paths,
            protected_dirs=(REPO_ROOT / "Fig. 2",),
            create=True,
        )

    validated_diag_dir = validated_output_dir
    if validated_diag_dir is None and diagnostics_dir is not None:
        validated_diag_dir = ensure_isolated_output_dir(
            diagnostics_dir,
            topic=RECOMPUTE_TOPIC,
            input_paths=input_paths,
            protected_dirs=(REPO_ROOT / "Fig. 2",),
            create=True,
        )

    config_lookup = _parse_column_config(column_config)

    ki_frame, ki_cols = _read_workbook_with_columns(knowledge_identification_path)
    kt_frame, kt_cols = _read_workbook_with_columns(knowledge_trace_path)
    data_frame, data_cols = _read_workbook_with_columns(data_path)
    analysis_frame, analysis_cols = _read_workbook_with_columns(analysis_path)

    workbooks = {
        "knowledge_identification": (ki_frame, ki_cols),
        "knowledge_trace": (kt_frame, kt_cols),
        "data": (data_frame, data_cols),
        "analysis": (analysis_frame, analysis_cols),
    }

    resolved = _resolve_recompute_columns(
        workbooks,
        config_lookup,
        diagnostics_output_dir=validated_diag_dir,
    )

    _validate_unique_key(
        ki_frame,
        _base_series_unmangled(ki_frame, ki_cols, "ID"),
        label="Knowledge-identification ID",
    )
    _validate_unique_key(
        kt_frame,
        _base_series_unmangled(kt_frame, kt_cols, "ID"),
        label="Knowledge-trace ID",
    )
    _validate_unique_key(
        data_frame,
        _base_series_unmangled(data_frame, data_cols, "Number"),
        label="Data-benchmark Number",
    )

    hist_k, hist_d, hist_a_obs, hist_a_mean = _load_historical_tables(historical_dir)

    knowledge_rows: list[dict[str, object]] = []
    data_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    resolved_column_records: list[dict[str, object]] = []

    for model in MODEL_ORDER:
        ki_entry, ki_col = resolved[(model, "knowledge_identification", "Judgment")]
        kt_entry, kt_col = resolved[(model, "knowledge_trace", "BLEU-4")]
        d_entry, d_col = resolved[(model, "data", "Judgment")]

        identification = _judgment_series(
            ki_frame.iloc[:, ki_col.col_index],
            label=f"{model} knowledge-identification judgment",
        )
        trace_bleu4 = _numeric_series(
            kt_frame.iloc[:, kt_col.col_index],
            label=f"{model} knowledge-trace BLEU-4",
            lower=0,
            upper=1,
        )
        data_judgment = _judgment_series(
            data_frame.iloc[:, d_col.col_index],
            label=f"{model} data judgment",
        )

        id_num = float(identification.sum())
        id_den = int(len(identification))
        id_val = id_num / id_den
        id_hist = hist_k.get((model, "IdentificationAccuracy"))
        id_delta = id_val - id_hist if id_hist is not None else float("nan")

        tr_num = float(trace_bleu4.sum())
        tr_den = int(len(trace_bleu4))
        tr_val = tr_num / tr_den
        tr_hist = hist_k.get((model, "TraceBLEU4"))
        tr_delta = tr_val - tr_hist if tr_hist is not None else float("nan")

        da_num = float(data_judgment.sum())
        da_den = int(len(data_judgment))
        da_val = da_num / da_den
        da_hist = hist_d.get(model)
        da_delta = da_val - da_hist if da_hist is not None else float("nan")

        knowledge_rows.append(
            {
                "Model": model,
                "DisplayLabel": model,
                "IdentificationAccuracy": id_val,
                "IdentificationNumerator": id_num,
                "IdentificationN": id_den,
                "IdentificationHistoricalValue": (
                    id_hist if id_hist is not None else float("nan")
                ),
                "IdentificationDelta": id_delta,
                "TraceBLEU4": tr_val,
                "TraceNumerator": tr_num,
                "TraceN": tr_den,
                "TraceHistoricalValue": (
                    tr_hist if tr_hist is not None else float("nan")
                ),
                "TraceDelta": tr_delta,
                "rule_version": RECOMPUTE_RULE_VERSION,
                "mode": "recompute",
            }
        )
        data_rows.append(
            {
                "Model": model,
                "DisplayLabel": model,
                "Accuracy": da_val,
                "N": da_den,
                "measured_value": da_val,
                "historical_value": da_hist if da_hist is not None else float("nan"),
                "delta": da_delta,
                "numerator": da_num,
                "denominator": da_den,
                "rule_version": RECOMPUTE_RULE_VERSION,
                "mode": "recompute",
            }
        )

        for benchmark_name, metric_name, entry, col, val, hist, delta, num, den in (
            (
                "knowledge_identification",
                "IdentificationAccuracy",
                ki_entry,
                ki_col,
                id_val,
                id_hist,
                id_delta,
                id_num,
                id_den,
            ),
            (
                "knowledge_trace",
                "TraceBLEU4",
                kt_entry,
                kt_col,
                tr_val,
                tr_hist,
                tr_delta,
                tr_num,
                tr_den,
            ),
            (
                "data",
                "Accuracy",
                d_entry,
                d_col,
                da_val,
                da_hist,
                da_delta,
                da_num,
                da_den,
            ),
        ):
            summary_rows.append(
                {
                    "benchmark": benchmark_name,
                    "model": model,
                    "metric": metric_name,
                    "config_id": entry.config_id,
                    "retrieval_mode": entry.retrieval_mode,
                    "header": entry.header,
                    "original_col_index": col.col_index,
                    "measured_value": val,
                    "historical_value": hist if hist is not None else float("nan"),
                    "delta": delta,
                    "numerator": num,
                    "denominator": den,
                    "rule_version": RECOMPUTE_RULE_VERSION,
                    "mode": "recompute",
                }
            )
            resolved_column_records.append(
                {
                    "benchmark": benchmark_name,
                    "model": model,
                    "metric": entry.metric,
                    "config_id": entry.config_id,
                    "retrieval_mode": entry.retrieval_mode,
                    "header": entry.header,
                    "original_col_index": col.col_index,
                    "excel_col_letter": col.excel_col_letter,
                }
            )

    task = _base_series_unmangled(analysis_frame, analysis_cols, "Task").ffill()
    query = _base_series_unmangled(analysis_frame, analysis_cols, "Query").ffill()
    species = _base_series_unmangled(analysis_frame, analysis_cols, "Species")
    rep = _base_series_unmangled(analysis_frame, analysis_cols, "Rep")
    identifiers = (task, query, species, rep)
    if any(series.isna().any() for series in identifiers):
        raise ValueError("Analysis observation identifiers contain missing values.")
    if query.groupby(task, sort=False).nunique().gt(1).any():
        raise ValueError("Each analysis task must map to one query.")

    observation_id = (
        task.astype(str).str.strip()
        + "|"
        + species.astype(str).str.strip()
        + "|"
        + rep.astype(str).str.strip()
    )
    _validate_unique_key(
        analysis_frame,
        observation_id,
        label="Analysis Task-Species-Rep key",
    )

    normalized_species = species.astype(str).str.strip()
    primary_scope = normalized_species.eq(PRIMARY_ANALYSIS_SPECIES)
    primary_task_counts = task.loc[primary_scope].value_counts()
    if (
        int(primary_scope.sum()) != 50
        or len(primary_task_counts) != 10
        or not primary_task_counts.eq(5).all()
    ):
        raise ValueError(
            "The primary Fig. 2c scope must contain 10 tasks with 5 runs each."
        )

    analysis_frames: list[pd.DataFrame] = []
    for model in MODEL_ORDER:
        component_scores: dict[str, pd.Series] = {}
        for output_name, source_name in ANALYSIS_SCORE_COLUMNS.items():
            c_entry, c_col = resolved[(model, "analysis", source_name)]
            component_scores[output_name] = _numeric_series(
                analysis_frame.iloc[:, c_col.col_index],
                label=f"{model} analysis {source_name}",
                lower=0,
                upper=25,
            )
            resolved_column_records.append(
                {
                    "benchmark": "analysis",
                    "model": model,
                    "metric": source_name,
                    "config_id": c_entry.config_id,
                    "retrieval_mode": c_entry.retrieval_mode,
                    "header": c_entry.header,
                    "original_col_index": c_col.col_index,
                    "excel_col_letter": c_col.excel_col_letter,
                }
            )

        t_entry, t_col = resolved[(model, "analysis", "Total_Score")]
        total_score = _numeric_series(
            analysis_frame.iloc[:, t_col.col_index],
            label=f"{model} analysis Total_Score",
            lower=0,
            upper=100,
        )
        resolved_column_records.append(
            {
                "benchmark": "analysis",
                "model": model,
                "metric": "Total_Score",
                "config_id": t_entry.config_id,
                "retrieval_mode": t_entry.retrieval_mode,
                "header": t_entry.header,
                "original_col_index": t_col.col_index,
                "excel_col_letter": t_col.excel_col_letter,
            }
        )

        calculated_total = sum(component_scores.values())
        if not np.allclose(
            total_score.to_numpy(dtype=float),
            calculated_total.to_numpy(dtype=float),
            rtol=0,
            atol=1e-9,
        ):
            raise ValueError(
                f"{model} Total_Score does not equal the four component scores."
            )

        obs_clean = observation_id.loc[primary_scope].reset_index(drop=True)
        primary_totals = total_score.loc[primary_scope].reset_index(drop=True)
        hist_obs_series = pd.Series(
            [
                hist_a_obs.get((str(obs), model), float("nan"))
                for obs in obs_clean
            ],
            dtype=float,
        )
        model_frame = pd.DataFrame(
            {
                "Task": task.loc[primary_scope].astype(str).str.strip().reset_index(drop=True),
                "Species": normalized_species.loc[primary_scope].reset_index(drop=True),
                "Rep": rep.loc[primary_scope].astype(str).str.strip().reset_index(drop=True),
                "ObservationID": obs_clean,
                "Model": model,
                "DisplayLabel": model,
                **{
                    k: v.loc[primary_scope].reset_index(drop=True)
                    for k, v in component_scores.items()
                },
                "TotalScore": primary_totals,
                "measured_value": primary_totals,
                "historical_value": hist_obs_series,
                "delta": primary_totals - hist_obs_series,
                "numerator": primary_totals,
                "denominator": 1,
                "rule_version": RECOMPUTE_RULE_VERSION,
                "mode": "recompute",
            }
        )
        analysis_frames.append(model_frame)

        a_num = float(primary_totals.sum())
        a_den = int(len(primary_totals))
        a_val = a_num / a_den
        a_hist = hist_a_mean.get(model)
        a_delta = a_val - a_hist if a_hist is not None else float("nan")
        summary_rows.append(
            {
                "benchmark": "analysis",
                "model": model,
                "metric": "TotalScore",
                "config_id": t_entry.config_id,
                "retrieval_mode": t_entry.retrieval_mode,
                "header": t_entry.header,
                "original_col_index": t_col.col_index,
                "measured_value": a_val,
                "historical_value": a_hist if a_hist is not None else float("nan"),
                "delta": a_delta,
                "numerator": a_num,
                "denominator": a_den,
                "rule_version": RECOMPUTE_RULE_VERSION,
                "mode": "recompute",
            }
        )

    outputs = {
        "knowledge": pd.DataFrame(knowledge_rows),
        "data": pd.DataFrame(data_rows),
        "analysis": pd.concat(analysis_frames, ignore_index=True),
        "summary": pd.DataFrame(summary_rows),
    }

    source_sha256 = {
        "knowledge_identification": sha256_file(knowledge_identification_path),
        "knowledge_trace": sha256_file(knowledge_trace_path),
        "data": sha256_file(data_path),
        "analysis": sha256_file(analysis_path),
    }
    denominators = {
        "knowledge_identification": int(len(ki_frame)),
        "knowledge_trace": int(len(kt_frame)),
        "data": int(len(data_frame)),
        "analysis_primary": int(primary_scope.sum()),
    }
    exclusions = {
        "analysis_cross_species_rows": int((~primary_scope).sum()),
    }
    json_safe_metrics = [
        {
            "benchmark": row["benchmark"],
            "model": row["model"],
            "metric": row["metric"],
            "config_id": row["config_id"],
            "retrieval_mode": row["retrieval_mode"],
            "header": row["header"],
            "original_col_index": int(row["original_col_index"]),
            "measured_value": _json_safe_float(float(row["measured_value"])),
            "historical_value": _json_safe_float(
                None
                if pd.isna(row["historical_value"])
                else float(row["historical_value"])
            ),
            "delta": _json_safe_float(
                None if pd.isna(row["delta"]) else float(row["delta"])
            ),
            "numerator": _json_safe_float(float(row["numerator"])),
            "denominator": int(row["denominator"]),
            "rule_version": row["rule_version"],
            "mode": row["mode"],
        }
        for row in summary_rows
    ]
    extra_provenance: dict[str, Any] = {
        "manuscript_overrides_applied": False,
        "metric_definitions": {
            "IdentificationAccuracy": "mean binary judgment",
            "TraceBLEU4": "mean BLEU-4",
            "Accuracy": "mean binary judgment",
            "PlanScore": "task planning accuracy, 0-25",
            "ToolScore": "tool selection precision, 0-25",
            "ParameterScore": "parameter-setting rationality, 0-25",
            "RateScore": "overall task execution success, 0-25",
            "TotalScore": (
                "PlanScore + ToolScore + ParameterScore + RateScore, 0-100"
            ),
        },
        "model_order": list(MODEL_ORDER),
        "analysis_scope": {
            "species": PRIMARY_ANALYSIS_SPECIES,
            "tasks": int(len(primary_task_counts)),
            "repeats_per_task": int(primary_task_counts.iloc[0]),
            "rows": int(primary_scope.sum()),
            "excluded_cross_species_rows": int((~primary_scope).sum()),
        },
        "source_rows": {
            "knowledge_identification": int(len(ki_frame)),
            "knowledge_trace": int(len(kt_frame)),
            "data": int(len(data_frame)),
            "analysis": int(len(analysis_frame)),
        },
        "resolved_columns": resolved_column_records,
        "metrics": json_safe_metrics,
    }

    output_hashes: dict[str, str] = {}
    if validated_output_dir is not None:
        output_hashes = {
            OUTPUT_FILENAMES["knowledge"]: write_tsv(
                outputs["knowledge"],
                validated_output_dir / OUTPUT_FILENAMES["knowledge"],
            ),
            OUTPUT_FILENAMES["data"]: write_tsv(
                outputs["data"],
                validated_output_dir / OUTPUT_FILENAMES["data"],
            ),
            OUTPUT_FILENAMES["analysis"]: write_tsv(
                outputs["analysis"],
                validated_output_dir / OUTPUT_FILENAMES["analysis"],
            ),
            RECOMPUTE_SUMMARY_FILENAME: write_tsv(
                outputs["summary"],
                validated_output_dir / RECOMPUTE_SUMMARY_FILENAME,
            ),
        }
        provenance_path = validated_output_dir / OUTPUT_FILENAMES["provenance"]
        write_provenance(
            provenance_path,
            schema_version=2,
            rule_version=RECOMPUTE_RULE_VERSION,
            mode="recompute",
            source_sha256=source_sha256,
            outputs=output_hashes,
            denominators=denominators,
            exclusions=exclusions,
            extra=extra_provenance,
        )

    provenance: dict[str, object] = {
        "schema_version": 2,
        "rule_version": RECOMPUTE_RULE_VERSION,
        "mode": "recompute",
        "source_sha256": source_sha256,
        "outputs": output_hashes,
        "denominators": denominators,
        "exclusions": exclusions,
        **extra_provenance,
    }
    return outputs, provenance


def freeze_core_metrics(
    *,
    knowledge_identification_path: Path,
    knowledge_trace_path: Path,
    data_path: Path,
    analysis_path: Path,
    mode: str = "legacy",
    output_dir: Path | None = None,
    column_config: Any = None,
    historical_dir: Path | None = None,
    diagnostics_dir: Path | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    if mode == "recompute":
        return recompute_core_metrics(
            knowledge_identification_path=knowledge_identification_path,
            knowledge_trace_path=knowledge_trace_path,
            data_path=data_path,
            analysis_path=analysis_path,
            output_dir=output_dir,
            column_config=column_config,
            historical_dir=historical_dir,
            diagnostics_dir=diagnostics_dir,
        )
    if mode != "legacy":
        raise ValueError(f"Unsupported mode: {mode!r}")

    import numpy as np
    import pandas as pd

    knowledge_identification = _read_workbook(knowledge_identification_path)
    knowledge_trace = _read_workbook(knowledge_trace_path)
    data = _read_workbook(data_path)
    analysis = _read_workbook(analysis_path)

    _validate_unique_key(
        knowledge_identification,
        _base_series(knowledge_identification, "ID"),
        label="Knowledge-identification ID",
    )
    _validate_unique_key(
        knowledge_trace,
        _base_series(knowledge_trace, "ID"),
        label="Knowledge-trace ID",
    )
    _validate_unique_key(
        data,
        _base_series(data, "Number"),
        label="Data-benchmark Number",
    )

    knowledge_rows: list[dict[str, object]] = []
    data_rows: list[dict[str, object]] = []
    for model in MODEL_ORDER:
        sources = SOURCE_COLUMNS[model]
        identification = _judgment_series(
            _metric_series(
                knowledge_identification,
                sources["knowledge_identification"],
                "Judgment",
            ),
            label=f"{model} knowledge-identification judgment",
        )
        trace_bleu4 = _numeric_series(
            _metric_series(
                knowledge_trace,
                sources["knowledge_trace"],
                "BLEU-4",
            ),
            label=f"{model} knowledge-trace BLEU-4",
            lower=0,
            upper=1,
        )
        data_judgment = _judgment_series(
            _metric_series(data, sources["data"], "Judgment"),
            label=f"{model} data judgment",
        )
        knowledge_rows.append(
            {
                "Model": model,
                "DisplayLabel": model,
                "IdentificationAccuracy": identification.mean(),
                "IdentificationN": len(identification),
                "TraceBLEU4": trace_bleu4.mean(),
                "TraceN": len(trace_bleu4),
            }
        )
        data_rows.append(
            {
                "Model": model,
                "DisplayLabel": model,
                "Accuracy": data_judgment.mean(),
                "N": len(data_judgment),
            }
        )

    knowledge_output = pd.DataFrame(knowledge_rows)
    alignment_overrides: dict[str, dict[str, dict[str, float]]] = {}
    for model, metrics in FIG2A_MANUSCRIPT_VALUES.items():
        model_rows = knowledge_output["Model"].eq(model)
        if int(model_rows.sum()) != 1:
            raise ValueError(
                f"Expected one Fig. 2a row for manuscript-aligned model {model}."
            )
        alignment_overrides[model] = {}
        for metric, manuscript_value in metrics.items():
            source_value = float(knowledge_output.loc[model_rows, metric].iloc[0])
            alignment_overrides[model][metric] = {
                "source_workbook_value": source_value,
                "manuscript_value": manuscript_value,
            }
            knowledge_output.loc[model_rows, metric] = manuscript_value

    task = _base_series(analysis, "Task").ffill()
    query = _base_series(analysis, "Query").ffill()
    species = _base_series(analysis, "Species")
    rep = _base_series(analysis, "Rep")
    identifiers = (task, query, species, rep)
    if any(series.isna().any() for series in identifiers):
        raise ValueError("Analysis observation identifiers contain missing values.")
    if query.groupby(task, sort=False).nunique().gt(1).any():
        raise ValueError("Each analysis task must map to one query.")

    observation_id = (
        task.astype(str).str.strip()
        + "|"
        + species.astype(str).str.strip()
        + "|"
        + rep.astype(str).str.strip()
    )
    _validate_unique_key(
        analysis,
        observation_id,
        label="Analysis Task-Species-Rep key",
    )

    normalized_species = species.astype(str).str.strip()
    primary_scope = normalized_species.eq(PRIMARY_ANALYSIS_SPECIES)
    primary_task_counts = task.loc[primary_scope].value_counts()
    if (
        int(primary_scope.sum()) != 50
        or len(primary_task_counts) != 10
        or not primary_task_counts.eq(5).all()
    ):
        raise ValueError(
            "The primary Fig. 2c scope must contain 10 tasks with 5 runs each."
        )

    analysis_frames: list[pd.DataFrame] = []
    for model in MODEL_ORDER:
        component_scores = {
            output_name: _numeric_series(
                _metric_series(
                    analysis,
                    SOURCE_COLUMNS[model]["analysis"],
                    source_name,
                ),
                label=f"{model} analysis {source_name}",
                lower=0,
                upper=25,
            )
            for output_name, source_name in ANALYSIS_SCORE_COLUMNS.items()
        }
        total_score = _numeric_series(
            _metric_series(
                analysis,
                SOURCE_COLUMNS[model]["analysis"],
                "Total_Score",
            ),
            label=f"{model} analysis Total_Score",
            lower=0,
            upper=100,
        )
        calculated_total = sum(component_scores.values())
        if not np.allclose(
            total_score.to_numpy(dtype=float),
            calculated_total.to_numpy(dtype=float),
            rtol=0,
            atol=1e-9,
        ):
            raise ValueError(
                f"{model} Total_Score does not equal the four component scores."
            )

        model_frame = pd.DataFrame(
            {
                "Task": task.astype(str).str.strip(),
                "Species": normalized_species,
                "Rep": rep.astype(str).str.strip(),
                "ObservationID": observation_id,
                "Model": model,
                "DisplayLabel": model,
                **component_scores,
                "TotalScore": total_score,
            }
        )
        analysis_frames.append(
            model_frame.loc[primary_scope].reset_index(drop=True)
        )

    outputs = {
        "knowledge": knowledge_output,
        "data": pd.DataFrame(data_rows),
        "analysis": pd.concat(analysis_frames, ignore_index=True),
    }
    provenance: dict[str, object] = {
        "schema_version": 2,
        "metric_definitions": {
            "IdentificationAccuracy": "mean binary judgment",
            "TraceBLEU4": "mean BLEU-4",
            "Accuracy": "mean binary judgment",
            "PlanScore": "task planning accuracy, 0-25",
            "ToolScore": "tool selection precision, 0-25",
            "ParameterScore": "parameter-setting rationality, 0-25",
            "RateScore": "overall task execution success, 0-25",
            "TotalScore": (
                "PlanScore + ToolScore + ParameterScore + RateScore, 0-100"
            ),
        },
        "model_order": list(MODEL_ORDER),
        "analysis_scope": {
            "species": PRIMARY_ANALYSIS_SPECIES,
            "tasks": len(primary_task_counts),
            "repeats_per_task": int(primary_task_counts.iloc[0]),
            "rows": int(primary_scope.sum()),
            "excluded_cross_species_rows": int((~primary_scope).sum()),
        },
        "source_rows": {
            "knowledge_identification": len(knowledge_identification),
            "knowledge_trace": len(knowledge_trace),
            "data": len(data),
            "analysis": len(analysis),
        },
        "source_sha256": {
            "knowledge_identification": _sha256(
                knowledge_identification_path
            ),
            "knowledge_trace": _sha256(knowledge_trace_path),
            "data": _sha256(data_path),
            "analysis": _sha256(analysis_path),
        },
        "source_columns": SOURCE_COLUMNS,
        "manuscript_alignment": {
            **FIG2A_MANUSCRIPT_SOURCE,
            "reason": (
                "Preserve the accepted manuscript values. The reviewed "
                "Supplementary Data 4 now matches identification accuracy; "
                "the Supplementary Data 5 Trace BLEU-4 discrepancy remains "
                "unresolved."
            ),
            "overrides": alignment_overrides,
        },
    }
    return outputs, provenance


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_outputs(
    outputs: dict[str, pd.DataFrame],
    provenance: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths: dict[str, Path] = {}
    for key in ("knowledge", "data", "analysis"):
        path = output_dir / OUTPUT_FILENAMES[key]
        outputs[key].to_csv(
            path,
            sep="\t",
            index=False,
            float_format="%.15g",
            lineterminator="\n",
        )
        output_paths[key] = path

    finalized_provenance = dict(provenance)
    finalized_provenance["outputs"] = {
        path.name: _sha256(path) for path in output_paths.values()
    }
    provenance_path = output_dir / OUTPUT_FILENAMES["provenance"]
    provenance_path.write_text(
        json.dumps(finalized_provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze or recompute the private Fig. 2a-c workbooks into public plot inputs."
    )
    parser.add_argument("--knowledge-id", type=Path, required=True)
    parser.add_argument("--knowledge-trace", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("legacy", "recompute"),
        default="legacy",
        help="Execution mode: 'legacy' (default) preserves manuscript overrides; 'recompute' disables overrides and requires verified column configs.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional frozen column config JSON for recompute mode.",
    )
    parser.add_argument(
        "--historical-dir",
        type=Path,
        default=None,
        help="Optional historical TSV directory for delta calculation in recompute mode.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.mode == "recompute":
        recompute_core_metrics(
            knowledge_identification_path=args.knowledge_id,
            knowledge_trace_path=args.knowledge_trace,
            data_path=args.data,
            analysis_path=args.analysis,
            output_dir=args.output_dir,
            column_config=args.config,
            historical_dir=args.historical_dir,
        )
        return 0
    outputs, provenance = freeze_core_metrics(
        knowledge_identification_path=args.knowledge_id,
        knowledge_trace_path=args.knowledge_trace,
        data_path=args.data,
        analysis_path=args.analysis,
        mode="legacy",
    )
    write_outputs(outputs, provenance, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
