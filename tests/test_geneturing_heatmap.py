import csv
import shutil
from pathlib import Path

import matplotlib
from matplotlib.colors import to_hex
import nbformat
import pandas as pd
import pytest
from pypdf import PdfReader
import yaml

from scripts.reproduce_execution import run_targets


ROOT = Path(__file__).resolve().parents[1]
SF21_DIR = ROOT / "Supplementary Fig. 21"
SF21_NOTEBOOK = SF21_DIR / "supplementary_fig. 21.ipynb"
SF21_TSV = SF21_DIR / "geneturing_scores.tsv"

EXPECTED_MODELS = [
    "GPT-5",
    "o3",
    "Gemini-2.5-Pro",
    "Claude-4.1",
    "Grok-3-Beta",
    "DeepSeek-V3",
    "DeepSeek-R1",
    "GeneGPT",
    "Phyto-Reasoner",
]
EXPECTED_TASKS = [
    "Gene alias",
    "Gene name conversion",
    "Gene location",
    "SNP location",
    "Gene SNP association",
    "Protein-coding genes",
    "Human genome DNA aligment",
    "Multi-species DNA aligment",
]


def _load_sf21_helpers(work_dir: Path, monkeypatch) -> dict:
    """Execute SF21 notebook helper definitions in an isolated working directory."""
    monkeypatch.chdir(work_dir)
    monkeypatch.setenv("PHYTOMNI_SAVE", "0")
    matplotlib.use("Agg", force=True)
    nb = nbformat.read(SF21_NOTEBOOK, as_version=4)
    namespace: dict = {}
    # Execute setup and helper definitions without running the final display cell on missing inputs.
    for cell in nb.cells[:-1]:
        if cell.cell_type == "code":
            exec(compile(cell.source, str(SF21_NOTEBOOK), "exec"), namespace)
    return namespace


def _write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = ["model", "task", "accuracy", "status", "evidence_ref"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_measured_zero_renders_as_zero(tmp_path: Path, monkeypatch) -> None:
    ns = _load_sf21_helpers(tmp_path, monkeypatch)

    # 1. Direct numeric DataFrame check with [0.0, 0.5, float("nan")].
    frame = pd.DataFrame(
        [[0.0, 0.5, float("nan")]],
        index=["SyntheticModel"],
        columns=["TaskZero", "TaskHalf", "TaskMissing"],
    )
    status_frame = pd.DataFrame(
        [["measured_zero", "measured", "not_measured"]],
        index=["SyntheticModel"],
        columns=["TaskZero", "TaskHalf", "TaskMissing"],
    )
    pdf_path = tmp_path / "direct.pdf"
    fig, ax, annot = ns["render_geneturing_heatmap"](
        frame,
        status_frame,
        output_path=pdf_path,
        save=True,
        show=False,
    )
    try:
        assert list(annot.iloc[0]) == ["0.00", "0.50", "NA"]
        # Verify the NaN cell receives a distinct #f0f0f0 background patch and explicit NA text.
        gray_patches = [p for p in ax.patches if to_hex(p.get_facecolor()).lower() == "#f0f0f0"]
        assert len(gray_patches) == 1
        assert any(t.get_text() == "NA" for t in ax.texts)
    finally:
        matplotlib.pyplot.close(fig)

    page, = PdfReader(pdf_path, strict=True).pages
    text_tokens = page.extract_text().split()
    assert "0.00" in text_tokens
    assert "0.50" in text_tokens
    assert "NA" in text_tokens

    # 2. End-to-end TSV + notebook execution via run_targets with [0.0, 0.5, ""].
    work_root = tmp_path / "runner_case"
    manifest = yaml.safe_load((ROOT / "reproduce.manifest.yaml").read_text(encoding="utf-8"))
    target = next(t for t in manifest["targets"] if t["id"] == "supp-21")
    source = Path(target["path"])
    (work_root / source.parent).mkdir(parents=True)
    shutil.copyfile(ROOT / source, work_root / source)
    _write_tsv(
        work_root / "Supplementary Fig. 21" / "geneturing_scores.tsv",
        [
            {
                "model": "SyntheticModel",
                "task": "TaskZero",
                "accuracy": "0.00",
                "status": "measured_zero",
                "evidence_ref": "Synthetic measured zero cell.",
            },
            {
                "model": "SyntheticModel",
                "task": "TaskHalf",
                "accuracy": "0.50",
                "status": "measured",
                "evidence_ref": "Synthetic measured 0.50 cell.",
            },
            {
                "model": "SyntheticModel",
                "task": "TaskMissing",
                "accuracy": "",
                "status": "not_measured",
                "evidence_ref": "Synthetic unmeasured cell.",
            },
        ],
    )
    result = run_targets({"version": manifest["version"], "targets": [target]}, work_root)
    assert result.exit_code == 0, result.summary["targets"]
    runner_pdf = work_root / source.parent / "output" / "supplementary_fig.21.pdf"
    runner_page, = PdfReader(runner_pdf, strict=True).pages
    runner_tokens = runner_page.extract_text().split()
    assert "0.00" in runner_tokens
    assert "0.50" in runner_tokens
    assert "NA" in runner_tokens


def test_measured_zero_participates_in_denominator_and_not_measured_is_excluded(
    tmp_path: Path, monkeypatch
) -> None:
    ns = _load_sf21_helpers(tmp_path, monkeypatch)
    frame = pd.DataFrame(
        [[0.0, 0.5, float("nan")]],
        index=["SyntheticModel"],
        columns=["TaskZero", "TaskHalf", "TaskMissing"],
    )
    status_frame = pd.DataFrame(
        [["measured_zero", "measured", "not_measured"]],
        index=["SyntheticModel"],
        columns=["TaskZero", "TaskHalf", "TaskMissing"],
    )
    summary = ns["summarize_measured_coverage"](frame, status_frame)
    assert summary["total_cells"] == 3
    assert summary["measured_count"] == 2
    assert summary["not_measured_count"] == 1
    assert summary["measured_zero_count"] == 1
    assert summary["measured_mean"] == pytest.approx(0.25)


def test_single_cell_mutation_updates_only_target_cell(tmp_path: Path, monkeypatch) -> None:
    ns = _load_sf21_helpers(tmp_path, monkeypatch)
    base_tsv = tmp_path / "base.tsv"
    mutated_tsv = tmp_path / "mutated.tsv"
    shutil.copyfile(SF21_TSV, base_tsv)

    with base_tsv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))

    base_data, base_status, base_annot = ns["build_geneturing_matrices"](
        ns["load_geneturing_scores"](base_tsv)
    )

    mutated_rows = [dict(row) for row in rows]
    changed = 0
    for row in mutated_rows:
        if row["model"] == "GPT-5" and row["task"] == "Gene location":
            assert row["status"] == "measured_zero"
            row["accuracy"] = "0.75"
            row["status"] = "measured"
            changed += 1
    assert changed == 1
    _write_tsv(mutated_tsv, mutated_rows)

    mut_data, mut_status, mut_annot = ns["build_geneturing_matrices"](
        ns["load_geneturing_scores"](mutated_tsv)
    )

    assert mut_annot.loc["GPT-5", "Gene location"] == "0.75"
    assert base_annot.loc["GPT-5", "Gene location"] == "0.00"
    diff_mask = base_annot != mut_annot
    assert int(diff_mask.to_numpy().sum()) == 1
    assert bool(diff_mask.loc["GPT-5", "Gene location"]) is True


def test_sf21_tsv_preserves_order_provenance_and_renders_measured_zeros(
    tmp_path: Path, monkeypatch
) -> None:
    ns = _load_sf21_helpers(tmp_path, monkeypatch)
    df = ns["load_geneturing_scores"](SF21_TSV)
    assert len(df) == 72

    data, status_matrix, annot_data = ns["build_geneturing_matrices"](df)
    assert list(data.index) == EXPECTED_MODELS
    assert list(data.columns) == EXPECTED_TASKS
    assert int((status_matrix == "measured_zero").to_numpy().sum()) == 24
    assert int((annot_data == "0.00").to_numpy().sum()) == 24
    assert int((annot_data == "NA").to_numpy().sum()) == 0

    genegpt_refs = set(df.loc[df["model"] == "GeneGPT", "evidence_ref"])
    assert len(genegpt_refs) == 1
    assert "external" in next(iter(genegpt_refs)).lower()

    pdf_path = tmp_path / "sf21.pdf"
    fig, _, _ = ns["render_geneturing_heatmap"](
        data,
        status_matrix,
        output_path=pdf_path,
        save=True,
        show=False,
    )
    matplotlib.pyplot.close(fig)

    page, = PdfReader(pdf_path, strict=True).pages
    text = page.extract_text()
    tokens = text.split()
    assert tokens.count("0.00") == 24
    assert "NA" not in tokens


def test_sf21_validation_rejects_missing_and_inconsistent_inputs(
    tmp_path: Path, monkeypatch
) -> None:
    ns = _load_sf21_helpers(tmp_path, monkeypatch)

    with pytest.raises(FileNotFoundError):
        ns["load_geneturing_scores"](tmp_path / "missing.tsv")

    bad_missing_cols = tmp_path / "bad_cols.tsv"
    bad_missing_cols.write_text("model\ttask\taccuracy\nGPT-5\tGene alias\t0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required columns"):
        ns["load_geneturing_scores"](bad_missing_cols)

    bad_not_measured = tmp_path / "bad_not_measured.tsv"
    _write_tsv(
        bad_not_measured,
        [
            {
                "model": "GPT-5",
                "task": "Gene alias",
                "accuracy": "0.00",
                "status": "not_measured",
                "evidence_ref": "Invalid numeric accuracy on not_measured row.",
            }
        ],
    )
    with pytest.raises(ValueError, match="not_measured"):
        ns["load_geneturing_scores"](bad_not_measured)

    bad_zero = tmp_path / "bad_zero.tsv"
    _write_tsv(
        bad_zero,
        [
            {
                "model": "GPT-5",
                "task": "Gene alias",
                "accuracy": "0.25",
                "status": "measured_zero",
                "evidence_ref": "Invalid non-zero accuracy on measured_zero row.",
            }
        ],
    )
    with pytest.raises(ValueError, match="measured_zero"):
        ns["load_geneturing_scores"](bad_zero)

    bad_range = tmp_path / "bad_range.tsv"
    _write_tsv(
        bad_range,
        [
            {
                "model": "GPT-5",
                "task": "Gene alias",
                "accuracy": "1.25",
                "status": "measured",
                "evidence_ref": "Out of range accuracy.",
            }
        ],
    )
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ns["load_geneturing_scores"](bad_range)
