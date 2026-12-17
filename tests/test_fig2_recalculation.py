"""Tests for Fig. 2a-c legacy reproduction vs config-verified recomputation."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import nbformat
import openpyxl
import pandas as pd
import pytest

from scripts import freeze_fig2_core_metrics as freezer


ROOT = Path(__file__).resolve().parents[1]
MODELS = list(freezer.MODEL_ORDER)


def _write_two_row_xlsx(
    path: Path,
    *,
    title: str,
    columns: list[tuple[str, str | None]],
    rows: list[list[object]],
    merged_top_spans: list[tuple[int, int]] = (),
) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append([title])
    ws.append([col[0] for col in columns])
    ws.append([col[1] for col in columns])
    for start_col, end_col in merged_top_spans:
        ws.merge_cells(start_row=2, start_column=start_col, end_row=2, end_column=end_col)
    for row in rows:
        ws.append(row)
    wb.save(path)


def _build_synthetic_workbooks(
    base_dir: Path,
    *,
    chatbot_id_values: list[int] | None = None,
    chatbot_trace_values: list[float] | None = None,
    chatbot_data_values: list[int] | None = None,
    permute_columns: bool = False,
    extra_id_columns: list[tuple[tuple[str, str | None], list[object]]] = (),
    analysis_plan_offset: float = 0.0,
) -> dict[str, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    n_id = 10
    n_trace = 10
    n_data = 10

    if chatbot_id_values is None:
        chatbot_id_values = [1] * 6 + [0] * 4  # 0.60 != legacy override 0.72
    if chatbot_trace_values is None:
        chatbot_trace_values = [0.05] * n_trace  # 0.05 != legacy override 0.084
    if chatbot_data_values is None:
        chatbot_data_values = [1] * 8 + [0] * 2

    # 1. Knowledge identification
    id_model_cols: list[tuple[tuple[str, str | None], list[object]]] = []
    for idx, model in enumerate(MODELS):
        header = freezer.SOURCE_COLUMNS[model]["knowledge_identification"][0]
        if model == "Phyto-Chatbot":
            vals = list(chatbot_id_values)
        else:
            ones = max(1, min(n_id - 1, 9 - idx))
            vals = [1] * ones + [0] * (n_id - ones)
        id_model_cols.append(((header, "Judgment"), vals))
    id_model_cols.extend(extra_id_columns)
    if permute_columns:
        id_model_cols = list(reversed(id_model_cols))

    ki_columns = [("ID", None), *[col for col, _ in id_model_cols]]
    ki_rows = [
        [f"Q-{r + 1}", *[vals[r] for _, vals in id_model_cols]]
        for r in range(n_id)
    ]
    ki_path = base_dir / "knowledge_id.xlsx"
    _write_two_row_xlsx(
        ki_path, title="Knowledge Identification", columns=ki_columns, rows=ki_rows
    )

    # 2. Knowledge trace
    trace_model_cols: list[tuple[tuple[str, str | None], list[object]]] = []
    for idx, model in enumerate(MODELS):
        header = freezer.SOURCE_COLUMNS[model]["knowledge_trace"][0]
        if model == "Phyto-Chatbot":
            vals = list(chatbot_trace_values)
        else:
            vals = [round(0.01 * (idx + 1), 4)] * n_trace
        trace_model_cols.append(((header, "BLEU-4"), vals))
    if permute_columns:
        trace_model_cols = list(reversed(trace_model_cols))

    kt_columns = [("ID", None), *[col for col, _ in trace_model_cols]]
    kt_rows = [
        [f"T-{r + 1}", *[vals[r] for _, vals in trace_model_cols]]
        for r in range(n_trace)
    ]
    kt_path = base_dir / "knowledge_trace.xlsx"
    _write_two_row_xlsx(
        kt_path, title="Knowledge Trace", columns=kt_columns, rows=kt_rows
    )

    # 3. Data benchmark
    data_model_cols: list[tuple[tuple[str, str | None], list[object]]] = []
    for idx, model in enumerate(MODELS):
        header = freezer.SOURCE_COLUMNS[model]["data"][0]
        if model == "Phyto-Chatbot":
            vals = list(chatbot_data_values)
        else:
            ones = max(1, min(n_data - 1, 9 - idx))
            vals = [1] * ones + [0] * (n_data - ones)
        data_model_cols.append(((header, "Judgment"), vals))
    if permute_columns:
        data_model_cols = list(reversed(data_model_cols))

    data_columns = [("Number", None), *[col for col, _ in data_model_cols]]
    data_rows = [
        [f"D-{r + 1}", *[vals[r] for _, vals in data_model_cols]]
        for r in range(n_data)
    ]
    data_path = base_dir / "data.xlsx"
    _write_two_row_xlsx(
        data_path, title="Data Benchmark", columns=data_columns, rows=data_rows
    )

    # 4. Analysis benchmark (50 primary Oryza_sativa + 10 cross-species rows)
    analysis_rows_meta: list[tuple[str, str, str, int]] = []
    for task_idx in range(1, 11):
        for rep_idx in range(1, 6):
            analysis_rows_meta.append(
                (f"Task_{task_idx}", f"Query_{task_idx}", "Oryza_sativa", rep_idx)
            )
    for task_idx in range(1, 3):
        for rep_idx in range(1, 6):
            analysis_rows_meta.append(
                (f"Task_{task_idx}", f"Query_{task_idx}", "Zea_mays", rep_idx)
            )

    analysis_blocks: list[list[tuple[tuple[str, str | None], list[float]]]] = []
    sub_names = ["Plan_Score", "Tool_Score", "Parameter_Score", "Rate_Score", "Total_Score"]
    for idx, model in enumerate(MODELS):
        header = freezer.SOURCE_COLUMNS[model]["analysis"][0]
        block: list[tuple[tuple[str, str | None], list[float]]] = []
        comp_lists: dict[str, list[float]] = {name: [] for name in sub_names}
        for row_i in range(len(analysis_rows_meta)):
            plan = 15.0 + (idx % 3) + (analysis_plan_offset if model == "Phyto-Chatbot" and row_i == 0 else 0.0)
            tool = 16.0
            param = 17.0
            rate = 12.0
            comp_lists["Plan_Score"].append(plan)
            comp_lists["Tool_Score"].append(tool)
            comp_lists["Parameter_Score"].append(param)
            comp_lists["Rate_Score"].append(rate)
            comp_lists["Total_Score"].append(plan + tool + param + rate)
        for sub in sub_names:
            block.append(((header, sub), comp_lists[sub]))
        if permute_columns:
            block = list(reversed(block))
        analysis_blocks.append(block)

    if permute_columns:
        analysis_blocks = list(reversed(analysis_blocks))

    flat_analysis_cols = [item for block in analysis_blocks for item in block]
    analysis_columns = [
        ("Task", None),
        ("Query", None),
        ("Species", None),
        ("Rep", None),
        *[col for col, _ in flat_analysis_cols],
    ]
    analysis_rows = [
        [
            *analysis_rows_meta[r],
            *[vals[r] for _, vals in flat_analysis_cols],
        ]
        for r in range(len(analysis_rows_meta))
    ]
    analysis_path = base_dir / "analysis.xlsx"
    _write_two_row_xlsx(
        analysis_path,
        title="Analysis Benchmark",
        columns=analysis_columns,
        rows=analysis_rows,
    )

    return {
        "knowledge_identification_path": ki_path,
        "knowledge_trace_path": kt_path,
        "data_path": data_path,
        "analysis_path": analysis_path,
    }


def test_recompute_ignores_legacy_override(tmp_path: Path) -> None:
    paths = _build_synthetic_workbooks(tmp_path / "inputs")
    legacy_out = tmp_path / "legacy_out"
    recompute_out = tmp_path / "recompute_out"

    legacy_outputs, legacy_prov = freezer.freeze_core_metrics(**paths)
    freezer.write_outputs(legacy_outputs, legacy_prov, legacy_out)

    recompute_outputs, recompute_prov = freezer.recompute_core_metrics(
        **paths,
        output_dir=recompute_out,
    )

    legacy_chatbot = legacy_outputs["knowledge"].loc[
        legacy_outputs["knowledge"]["Model"].eq("Phyto-Chatbot")
    ].iloc[0]
    assert legacy_chatbot["IdentificationAccuracy"] == pytest.approx(0.72)
    assert legacy_chatbot["TraceBLEU4"] == pytest.approx(0.084)

    rec_k = pd.read_csv(
        recompute_out / freezer.OUTPUT_FILENAMES["knowledge"], sep="\t"
    )
    rec_chatbot = rec_k.loc[rec_k["Model"].eq("Phyto-Chatbot")].iloc[0]
    assert rec_chatbot["IdentificationAccuracy"] == pytest.approx(0.6)
    assert rec_chatbot["IdentificationNumerator"] == pytest.approx(6.0)
    assert rec_chatbot["IdentificationN"] == 10
    assert rec_chatbot["IdentificationHistoricalValue"] == pytest.approx(0.72)
    assert rec_chatbot["IdentificationDelta"] == pytest.approx(0.6 - 0.72)
    assert rec_chatbot["TraceBLEU4"] == pytest.approx(0.05)
    assert rec_chatbot["TraceNumerator"] == pytest.approx(0.5)
    assert rec_chatbot["TraceN"] == 10
    assert rec_chatbot["TraceHistoricalValue"] == pytest.approx(0.084)
    assert rec_chatbot["TraceDelta"] == pytest.approx(0.05 - 0.084)
    assert rec_chatbot["rule_version"] == freezer.RECOMPUTE_RULE_VERSION
    assert rec_chatbot["mode"] == "recompute"

    summary = pd.read_csv(
        recompute_out / freezer.RECOMPUTE_SUMMARY_FILENAME, sep="\t"
    )
    assert len(summary) == len(MODELS) * 4
    assert set(summary["mode"]) == {"recompute"}
    assert set(summary["rule_version"]) == {freezer.RECOMPUTE_RULE_VERSION}
    chatbot_trace_row = summary.loc[
        summary["model"].eq("Phyto-Chatbot")
        & summary["benchmark"].eq("knowledge_trace")
    ].iloc[0]
    assert chatbot_trace_row["measured_value"] == pytest.approx(0.05)
    assert chatbot_trace_row["historical_value"] == pytest.approx(0.084)
    assert chatbot_trace_row["delta"] == pytest.approx(-0.034)
    assert chatbot_trace_row["numerator"] == pytest.approx(0.5)
    assert chatbot_trace_row["denominator"] == 10

    prov = json.loads(
        (recompute_out / freezer.OUTPUT_FILENAMES["provenance"]).read_text(
            encoding="utf-8"
        )
    )
    assert prov["mode"] == "recompute"
    assert prov["rule_version"] == freezer.RECOMPUTE_RULE_VERSION
    assert prov["manuscript_overrides_applied"] is False
    assert set(prov["source_sha256"].keys()) == {
        "knowledge_identification",
        "knowledge_trace",
        "data",
        "analysis",
    }
    assert all(len(v) == 64 for v in prov["source_sha256"].values())
    assert set(prov["outputs"].keys()) == {
        freezer.OUTPUT_FILENAMES["knowledge"],
        freezer.OUTPUT_FILENAMES["data"],
        freezer.OUTPUT_FILENAMES["analysis"],
        freezer.RECOMPUTE_SUMMARY_FILENAME,
    }
    assert recompute_prov["mode"] == "recompute"
    assert len(recompute_outputs["summary"]) == len(MODELS) * 4


def test_single_unit_numerator_mutation_propagation(tmp_path: Path) -> None:
    base_paths = _build_synthetic_workbooks(
        tmp_path / "base_inputs",
        chatbot_id_values=[1] * 6 + [0] * 4,
        chatbot_data_values=[1] * 8 + [0] * 2,
        analysis_plan_offset=0.0,
    )
    mutated_paths = _build_synthetic_workbooks(
        tmp_path / "mutated_inputs",
        chatbot_id_values=[1] * 7 + [0] * 3,  # +1 unit in numerator
        chatbot_data_values=[1] * 9 + [0] * 1,  # +1 unit in numerator
        analysis_plan_offset=1.0,  # +1.0 in one analysis row
    )

    out_base = tmp_path / "out_base"
    out_mut = tmp_path / "out_mut"
    freezer.recompute_core_metrics(**base_paths, output_dir=out_base)
    freezer.recompute_core_metrics(**mutated_paths, output_dir=out_mut)

    k_base = pd.read_csv(out_base / freezer.OUTPUT_FILENAMES["knowledge"], sep="\t")
    k_mut = pd.read_csv(out_mut / freezer.OUTPUT_FILENAMES["knowledge"], sep="\t")
    c_base = k_base.loc[k_base["Model"].eq("Phyto-Chatbot")].iloc[0]
    c_mut = k_mut.loc[k_mut["Model"].eq("Phyto-Chatbot")].iloc[0]
    assert c_mut["IdentificationNumerator"] - c_base["IdentificationNumerator"] == pytest.approx(1.0)
    assert c_mut["IdentificationAccuracy"] - c_base["IdentificationAccuracy"] == pytest.approx(0.1)
    assert c_mut["IdentificationDelta"] - c_base["IdentificationDelta"] == pytest.approx(0.1)

    d_base = pd.read_csv(out_base / freezer.OUTPUT_FILENAMES["data"], sep="\t")
    d_mut = pd.read_csv(out_mut / freezer.OUTPUT_FILENAMES["data"], sep="\t")
    dc_base = d_base.loc[d_base["Model"].eq("Phyto-Chatbot")].iloc[0]
    dc_mut = d_mut.loc[d_mut["Model"].eq("Phyto-Chatbot")].iloc[0]
    assert dc_mut["numerator"] - dc_base["numerator"] == pytest.approx(1.0)
    assert dc_mut["measured_value"] - dc_base["measured_value"] == pytest.approx(0.1)

    s_base = pd.read_csv(out_base / freezer.RECOMPUTE_SUMMARY_FILENAME, sep="\t")
    s_mut = pd.read_csv(out_mut / freezer.RECOMPUTE_SUMMARY_FILENAME, sep="\t")
    ac_base = s_base.loc[
        s_base["model"].eq("Phyto-Chatbot") & s_base["benchmark"].eq("analysis")
    ].iloc[0]
    ac_mut = s_mut.loc[
        s_mut["model"].eq("Phyto-Chatbot") & s_mut["benchmark"].eq("analysis")
    ].iloc[0]
    assert ac_mut["numerator"] - ac_base["numerator"] == pytest.approx(1.0)
    assert ac_mut["measured_value"] - ac_base["measured_value"] == pytest.approx(1.0 / 50.0)


def test_column_order_permutation_invariance(tmp_path: Path) -> None:
    paths_orig = _build_synthetic_workbooks(
        tmp_path / "orig",
        extra_id_columns=[
            (("Phyto-Chatbot (semantic)", "Judgment"), [0] * 10),
        ],
        permute_columns=False,
    )
    paths_perm = _build_synthetic_workbooks(
        tmp_path / "perm",
        extra_id_columns=[
            (("Phyto-Chatbot (semantic)", "Judgment"), [0] * 10),
        ],
        permute_columns=True,
    )

    out_orig = tmp_path / "out_orig"
    out_perm = tmp_path / "out_perm"
    freezer.recompute_core_metrics(**paths_orig, output_dir=out_orig)
    freezer.recompute_core_metrics(**paths_perm, output_dir=out_perm)

    for key in ("knowledge", "data", "analysis"):
        filename = freezer.OUTPUT_FILENAMES[key]
        assert (out_orig / filename).read_bytes() == (out_perm / filename).read_bytes()

    sum_orig = pd.read_csv(out_orig / freezer.RECOMPUTE_SUMMARY_FILENAME, sep="\t")
    sum_perm = pd.read_csv(out_perm / freezer.RECOMPUTE_SUMMARY_FILENAME, sep="\t")
    value_cols = [
        "benchmark",
        "model",
        "metric",
        "config_id",
        "retrieval_mode",
        "header",
        "measured_value",
        "historical_value",
        "delta",
        "numerator",
        "denominator",
    ]
    pd.testing.assert_frame_equal(sum_orig[value_cols], sum_perm[value_cols])
    assert sum_orig["original_col_index"].tolist() != sum_perm["original_col_index"].tolist()


def test_duplicate_header_aborts_and_exports_candidate_diagnostics(tmp_path: Path) -> None:
    # First Phyto-Chatbot (hybrid + rerank) column happens to match legacy 0.72 (7/10=0.7);
    # second duplicate column has 0.30. Recompute MUST abort rather than pick closest to 0.72.
    paths = _build_synthetic_workbooks(
        tmp_path / "dup_inputs",
        chatbot_id_values=[1] * 7 + [0] * 3,
        extra_id_columns=[
            (("Phyto-Chatbot (hybrid + rerank)", "Judgment"), [1] * 3 + [0] * 7),
        ],
    )

    out_abort = tmp_path / "out_abort"
    with pytest.raises(freezer.ColumnResolutionError, match="duplicate_header_missing_col_index"):
        freezer.recompute_core_metrics(**paths, output_dir=out_abort)

    assert not (out_abort / freezer.OUTPUT_FILENAMES["knowledge"]).exists()
    diag_path = out_abort / freezer.RECOMPUTE_DIAGNOSTIC_FILENAME
    assert diag_path.is_file()
    diag = pd.read_csv(diag_path, sep="\t")
    assert len(diag) == 2
    assert set(diag["diagnostic_reason"]) == {"duplicate_header_missing_col_index"}
    assert diag["candidate_col_index"].tolist() == [2, 10]
    assert diag["excel_col_letter"].tolist() == ["C", "K"]

    # Explicit config disambiguating via original_col_index=10 picks the 0.30 column strictly.
    config = [
        (
            freezer.ColumnConfigEntry(
                model=entry.model,
                benchmark=entry.benchmark,
                config_id=entry.config_id,
                retrieval_mode=entry.retrieval_mode,
                header=entry.header,
                metric=entry.metric,
                original_col_index=10,
            )
            if entry.model == "Phyto-Chatbot"
            and entry.benchmark == "knowledge_identification"
            else entry
        )
        for entry in freezer.FROZEN_COLUMN_CONFIG
    ]
    out_resolved = tmp_path / "out_resolved"
    freezer.recompute_core_metrics(
        **paths, output_dir=out_resolved, column_config=config
    )
    rec_k = pd.read_csv(
        out_resolved / freezer.OUTPUT_FILENAMES["knowledge"], sep="\t"
    )
    chatbot_row = rec_k.loc[rec_k["Model"].eq("Phyto-Chatbot")].iloc[0]
    assert chatbot_row["IdentificationAccuracy"] == pytest.approx(0.3)
    assert chatbot_row["IdentificationNumerator"] == pytest.approx(3.0)


def test_retrieval_mode_distinction_and_missing_config_proof_abort(tmp_path: Path) -> None:
    paths = _build_synthetic_workbooks(
        tmp_path / "mode_inputs",
        chatbot_id_values=[1] * 8 + [0] * 2,
        extra_id_columns=[
            (("Phyto-Chatbot (semantic)", "Judgment"), [1] * 2 + [0] * 8),
        ],
    )

    # 1. Missing config proof (empty config_id) aborts with diagnostic export.
    bad_config = [
        (
            freezer.ColumnConfigEntry(
                model=entry.model,
                benchmark=entry.benchmark,
                config_id="",
                retrieval_mode=entry.retrieval_mode,
                header=entry.header,
                metric=entry.metric,
                original_col_index=None,
            )
            if entry.model == "Phyto-Chatbot"
            and entry.benchmark == "knowledge_identification"
            else entry
        )
        for entry in freezer.FROZEN_COLUMN_CONFIG
    ]
    out_missing_proof = tmp_path / "out_missing_proof"
    with pytest.raises(freezer.ColumnResolutionError, match="missing_config_id"):
        freezer.recompute_core_metrics(
            **paths, output_dir=out_missing_proof, column_config=bad_config
        )
    diag = pd.read_csv(
        out_missing_proof / freezer.RECOMPUTE_DIAGNOSTIC_FILENAME, sep="\t"
    )
    assert "missing_config_id" in set(diag["diagnostic_reason"])

    # 2. Contradictory retrieval_mode vs header aborts.
    mismatch_config = [
        (
            freezer.ColumnConfigEntry(
                model=entry.model,
                benchmark=entry.benchmark,
                config_id=entry.config_id,
                retrieval_mode="semantic",
                header="Phyto-Chatbot (hybrid + rerank)",
                metric=entry.metric,
                original_col_index=None,
            )
            if entry.model == "Phyto-Chatbot"
            and entry.benchmark == "knowledge_identification"
            else entry
        )
        for entry in freezer.FROZEN_COLUMN_CONFIG
    ]
    out_mismatch = tmp_path / "out_mismatch"
    with pytest.raises(freezer.ColumnResolutionError, match="retrieval_mode_header_mismatch"):
        freezer.recompute_core_metrics(
            **paths, output_dir=out_mismatch, column_config=mismatch_config
        )

    # 3. Valid explicit semantic config selects the 0.20 column instead of 0.80 hybrid+rerank.
    semantic_config = [
        (
            freezer.ColumnConfigEntry(
                model=entry.model,
                benchmark=entry.benchmark,
                config_id="phyto-chatbot:knowledge_identification:semantic",
                retrieval_mode="semantic",
                header="Phyto-Chatbot (semantic)",
                metric=entry.metric,
                original_col_index=None,
            )
            if entry.model == "Phyto-Chatbot"
            and entry.benchmark == "knowledge_identification"
            else entry
        )
        for entry in freezer.FROZEN_COLUMN_CONFIG
    ]
    out_sem = tmp_path / "out_sem"
    freezer.recompute_core_metrics(
        **paths, output_dir=out_sem, column_config=semantic_config
    )
    rec_k = pd.read_csv(out_sem / freezer.OUTPUT_FILENAMES["knowledge"], sep="\t")
    assert rec_k.loc[rec_k["Model"].eq("Phyto-Chatbot"), "IdentificationAccuracy"].iloc[0] == pytest.approx(0.2)


def test_recompute_rejects_tracked_fig2_output_dir_and_supports_cli(tmp_path: Path) -> None:
    paths = _build_synthetic_workbooks(tmp_path / "cli_inputs")

    with pytest.raises(ValueError):
        freezer.recompute_core_metrics(**paths, output_dir=ROOT / "Fig. 2")

    with pytest.raises(ValueError):
        freezer.recompute_core_metrics(**paths, output_dir=ROOT / "Fig. 2" / "output")

    cli_legacy_out = tmp_path / "cli_legacy_out"
    cli_recompute_out = tmp_path / "cli_recompute_out"

    res_legacy = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.freeze_fig2_core_metrics",
            "--knowledge-id",
            str(paths["knowledge_identification_path"]),
            "--knowledge-trace",
            str(paths["knowledge_trace_path"]),
            "--data",
            str(paths["data_path"]),
            "--analysis",
            str(paths["analysis_path"]),
            "--output-dir",
            str(cli_legacy_out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_legacy.returncode == 0, res_legacy.stderr

    res_recompute = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.freeze_fig2_core_metrics",
            "--mode",
            "recompute",
            "--knowledge-id",
            str(paths["knowledge_identification_path"]),
            "--knowledge-trace",
            str(paths["knowledge_trace_path"]),
            "--data",
            str(paths["data_path"]),
            "--analysis",
            str(paths["analysis_path"]),
            "--output-dir",
            str(cli_recompute_out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_recompute.returncode == 0, res_recompute.stderr

    k_leg = pd.read_csv(cli_legacy_out / freezer.OUTPUT_FILENAMES["knowledge"], sep="\t")
    k_rec = pd.read_csv(cli_recompute_out / freezer.OUTPUT_FILENAMES["knowledge"], sep="\t")
    assert k_leg.loc[k_leg["Model"].eq("Phyto-Chatbot"), "TraceBLEU4"].iloc[0] == pytest.approx(0.084)
    assert k_rec.loc[k_rec["Model"].eq("Phyto-Chatbot"), "TraceBLEU4"].iloc[0] == pytest.approx(0.05)


def test_python_dash_s_import_and_help_succeed() -> None:
    res_import = subprocess.run(
        [sys.executable, "-S", "-c", "import scripts.freeze_fig2_core_metrics"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res_import.returncode == 0, res_import.stderr

    res_help = subprocess.run(
        [sys.executable, "-S", "scripts/freeze_fig2_core_metrics.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res_help.returncode == 0, res_help.stderr
    assert "--mode" in res_help.stdout


def test_fig2_notebook_supports_recompute_dir_without_altering_default(tmp_path: Path) -> None:
    notebook_path = ROOT / "Fig. 2" / "fig. 2.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    code_cells = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    joined = "\n".join(code_cells)
    assert "pio.kaleido.scope.mathjax = None" in joined
    assert "PHYTOMNI_FIG2_CORE_DIR" in joined
    assert "PHYTOMNI_FIG2_OUTPUT_DIR" in joined

    paths = _build_synthetic_workbooks(tmp_path / "nb_inputs")
    core_dir = tmp_path / "recomputed_core"
    freezer.recompute_core_metrics(**paths, output_dir=core_dir)

    # Execute the initialization and Fig. 2a-c cells in an isolated namespace
    # against the recomputed directory without writing into the tracked Fig. 2 folder.
    fig2_abc_cells = code_cells[:9]
    ns: dict[str, object] = {}
    old_env = copy.deepcopy(os.environ)
    try:
        os.environ["PHYTOMNI_SAVE"] = "0"
        os.environ["PHYTOMNI_FIG2_CORE_DIR"] = str(core_dir)
        os.environ["PHYTOMNI_FIG2_OUTPUT_DIR"] = str(tmp_path / "nb_plots")
        for cell_src in fig2_abc_cells:
            # Skip fig.show() browser/renderer launch during headless unit test
            filtered = "\n".join(
                line for line in cell_src.splitlines() if "fig.show()" not in line
            )
            exec(compile(filtered, "fig2_cell", "exec"), ns)
    finally:
        os.environ.clear()
        os.environ.update(old_env)

    kf = ns["knowledge_frame"]
    assert isinstance(kf, pd.DataFrame)
    assert kf.loc[kf["Model"].eq("Phyto-Chatbot"), "TraceBLEU4"].iloc[0] == pytest.approx(0.05)
    assert ns["OUTPUT_DIR"] == tmp_path / "nb_plots"
