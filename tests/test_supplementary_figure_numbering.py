import csv
import shutil
from pathlib import Path

import matplotlib
import nbformat
import pytest
import yaml
from pypdf import PdfReader

from scripts.reproduce_execution import run_targets


ROOT = Path(__file__).resolve().parents[1]


def test_manifest_uses_revision_c_supplementary_figure_numbering() -> None:
    manifest = yaml.safe_load((ROOT / "reproduce.manifest.yaml").read_text())
    targets = {target["id"]: target for target in manifest["targets"]}

    expected_paths = {
        "supp-13-16": (
            "Supp. 13-16",
            "Supplementary Fig. 13-16/supplementary_fig. 13-16.ipynb",
        ),
        "supp-17": (
            "Supp. 17",
            "Supplementary Fig. 17/supplementary_fig. 17.ipynb",
        ),
        "supp-20": (
            "Supp. 20",
            "Supplementary Fig. 20/supplementary_fig. 20.ipynb",
        ),
        "supp-21": (
            "Supp. 21",
            "Supplementary Fig. 21/supplementary_fig. 21.ipynb",
        ),
        "supp-22": (
            "Supp. 22",
            "Supplementary Fig. 22/supplementary_fig. 22.ipynb",
        ),
        "supp-27": (
            "Supp. 27",
            "Supplementary Fig. 27/supplementary_fig. 27.ipynb",
        ),
    }
    removed_target_ids = {
        "supp-8",
        "supp-9",
        "supp-10-13",
        "supp-14",
        "supp-15",
        "supp-12-15",
        "supp-16",
        "supp-19",
        "supp-26",
        "ext-data-7a",
        "ext-data-7b",
        "ext-data-7c",
        "ext-data-7de",
        "supp-24",
        "ext-data-6fg",
        "ext-data-6ab-deprecated",
        "ext-data-6abc",
        "ext-data-6-radar",
        "ext-data-7",
    }

    assert expected_paths.keys() <= targets.keys()
    assert removed_target_ids.isdisjoint(targets)
    for target_id, (label, path) in expected_paths.items():
        assert targets[target_id]["label"] == label
        assert targets[target_id]["path"] == path
        assert (ROOT / path).is_file()

    assert targets["fig-2def"]["path"] == expected_paths["supp-13-16"][1]
    for target_id, panel in {
        "ext-data-6a": "extended_data_fig.6a",
        "ext-data-6b": "extended_data_fig.6b",
        "supp-8a": "supplementary_fig.8a",
        "supp-8b": "supplementary_fig.8b",
    }.items():
        target = targets[target_id]
        assert target["path"] == (
            "Extended Data Fig. 6 and Supplementary Fig. 8/extended_data_fig. 6ab-s8ab.ipynb"
        )
        assert target["expected_artifacts"] == [
            f"Extended Data Fig. 6 and Supplementary Fig. 8/output/{panel}.pdf"
        ]
    assert targets["ext-data-6de"]["path"] == (
        "Extended Data Fig. 6 and Supplementary Fig. 8/extended_data_fig. 6de-s8de.ipynb"
    )
    assert targets["supp-8de"]["path"] == targets["ext-data-6de"]["path"]
    assert targets["supp-8c"]["path"] == (
        "Extended Data Fig. 6 and Supplementary Fig. 8/supplementary_fig. 8c.ipynb"
    )


def test_notebook_sources_and_outputs_use_revision_c_numbers() -> None:
    expected_output_markers = {
        "Supplementary Fig. 13-16/supplementary_fig. 13-16.ipynb": (
            "supplementary_fig.13.phytobench-gene",
            "supplementary_fig.14.expert-panel-and-agreement",
            "supplementary_fig.15.phytobench-gene",
            "supplementary_fig.16.phytobench-gene",
        ),
        "Supplementary Fig. 17/supplementary_fig. 17.ipynb": (
            "supplementary_fig.17",
        ),
        "Supplementary Fig. 20/supplementary_fig. 20.ipynb": (
            "supplementary_fig.20.pdf",
            "supplementary_fig.20b.pdf",
        ),
        "Supplementary Fig. 21/supplementary_fig. 21.ipynb": (
            "supplementary_fig.21.pdf",
        ),
        "Supplementary Fig. 22/supplementary_fig. 22.ipynb": (
            "supplementary_fig.22.pdf",
        ),
        "Supplementary Fig. 27/supplementary_fig. 27.ipynb": (
            "supplementary_fig.27.phytobench-review.polar",
        ),
    }

    for relative_path, markers in expected_output_markers.items():
        source = (ROOT / relative_path).read_text(encoding="utf-8")
        for marker in markers:
            assert marker in source

    assert not (ROOT / "Supplementary Fig. 8").exists()
    assert not (ROOT / "Supplementary Fig. 9").exists()
    assert not (ROOT / "Extended Data Fig. 6").exists()
    assert not (ROOT / "Extended Data Fig. 7").exists()
    assert not (ROOT / "Extended Data Fig. 6 and Supplementary Fig. 8" / "extended_data_fig. 6fg.ipynb").exists()
    assert not (ROOT / "Extended Data Fig. 6 and Supplementary Fig. 8" / "extended_data_fig.6ab.ipynb").exists()

    knowledge = (
        ROOT / "Extended Data Fig. 6 and Supplementary Fig. 8" / "extended_data_fig. 6ab-s8ab.ipynb"
    ).read_text(encoding="utf-8")
    for panel in ("extended_data_fig.6a", "extended_data_fig.6b", "supplementary_fig.8a", "supplementary_fig.8b"):
        assert f"{panel}.pdf" in knowledge

    de = (
        ROOT / "Extended Data Fig. 6 and Supplementary Fig. 8" / "extended_data_fig. 6de-s8de.ipynb"
    ).read_text(encoding="utf-8")
    for panel in ("extended_data_fig.6d", "extended_data_fig.6e", "supplementary_fig.8d", "supplementary_fig.8e"):
        assert f"{panel}.pdf" in de
    assert "model_compare_agent_total.pdf" not in de

    eight_c = (
        ROOT / "Extended Data Fig. 6 and Supplementary Fig. 8" / "supplementary_fig. 8c.ipynb"
    ).read_text(encoding="utf-8")
    assert "supplementary_fig.8c.pdf" in eight_c
    assert "GeneTuring" not in eight_c


@pytest.mark.parametrize(("number", "markers"), [
    pytest.param(21, ("GeneTuring", "GeneGPT", "Gene alias", "Gene SNP association", "0.00"), id="SF21-GeneTuring"),
    pytest.param(22, (
        "Accuracy (%)", "Phyto-Chat (Knowledge Agent)", "Phyto-Reasoner (Knowledge Agent)",
        "70.7%", "72.4%",
    ), id="SF22-BixBench"),
])
def test_supplementary_pdf_shows_the_assigned_benchmark(tmp_path, number, markers):
    manifest = yaml.safe_load((ROOT / "reproduce.manifest.yaml").read_text())
    target = next(t for t in manifest["targets"] if t["id"] == f"supp-{number}")
    source = Path(target["path"])
    (tmp_path / source.parent).mkdir(parents=True)
    shutil.copyfile(ROOT / source, tmp_path / source)
    for rel in target.get("requires_data", []):
        data_path = Path(rel)
        (tmp_path / data_path.parent).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / data_path, tmp_path / data_path)

    result = run_targets({"version": manifest["version"], "targets": [target]}, tmp_path)
    assert result.exit_code == 0, result.summary["targets"]
    pdf = tmp_path / source.parent / "output" / f"supplementary_fig.{number}.pdf"
    page, = PdfReader(pdf, strict=True).pages
    # PDF text extraction can insert spaces between kerned letters.
    text = "".join(page.extract_text().split())
    for marker in markers:
        assert "".join(marker.split()) in text, marker


def _exec_supp22_cells(notebook_path: Path, work_dir: Path, monkeypatch) -> dict:
    monkeypatch.chdir(work_dir)
    monkeypatch.setenv("PHYTOMNI_SAVE", "0")
    matplotlib.use("Agg", force=True)
    nb = nbformat.read(notebook_path, as_version=4)
    namespace: dict = {}
    for cell in nb.cells:
        if cell.cell_type == "code":
            exec(compile(cell.source, str(notebook_path), "exec"), namespace)
    return namespace


def test_supp22_unverified_agent_label(tmp_path, monkeypatch) -> None:
    manifest = yaml.safe_load((ROOT / "reproduce.manifest.yaml").read_text())
    target = next(t for t in manifest["targets"] if t["id"] == "supp-22")
    assert target["requires_data"] == ["Supplementary Fig. 22/bixbench_scores.tsv"]

    tsv_path = ROOT / "Supplementary Fig. 22" / "bixbench_scores.tsv"
    with tsv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))

    assert len(rows) == 9
    expected_cols = {"model_id", "display_label", "agent_id", "accuracy", "status", "evidence_ref"}
    assert expected_cols <= set(rows[0].keys())

    by_model = {row["model_id"]: row for row in rows}
    assert by_model["Phyto-Chat"]["display_label"] == "Phyto-Chat (Knowledge Agent)"
    assert float(by_model["Phyto-Chat"]["accuracy"]) == pytest.approx(0.706897)
    assert by_model["Phyto-Reasoner"]["display_label"] == "Phyto-Reasoner (Knowledge Agent)"
    assert float(by_model["Phyto-Reasoner"]["accuracy"]) == pytest.approx(0.724138)
    for model_id in ("Phyto-Chat", "Phyto-Reasoner"):
        row = by_model[model_id]
        assert row["agent_id"] == "knowledge_agent"
        assert row["status"] == "unverified"
        assert row["evidence_ref"].strip()
        assert "Analyst" not in row["display_label"]

    # Mutate a synthetic TSV copy (moving DeepSeek-R1 to highest accuracy) and add extra cohort column.
    work_root = tmp_path / "mutated"
    source = Path(target["path"])
    (work_root / source.parent).mkdir(parents=True)
    shutil.copyfile(ROOT / source, work_root / source)
    mutated_tsv = work_root / "Supplementary Fig. 22" / "bixbench_scores.tsv"
    mutated_rows = [dict(row, cohort_version="synthetic-v1") for row in rows]
    for row in mutated_rows:
        if row["model_id"] == "DeepSeek-R1":
            row["accuracy"] = "0.850000"
    with mutated_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[*rows[0].keys(), "cohort_version"],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(mutated_rows)

    result = run_targets({"version": manifest["version"], "targets": [target]}, work_root)
    assert result.exit_code == 0, result.summary["targets"]
    pdf = work_root / source.parent / "output" / "supplementary_fig.22.pdf"
    page, = PdfReader(pdf, strict=True).pages
    text = "".join(page.extract_text().split())
    assert "85.0%" in text
    assert "Phyto-Chat(KnowledgeAgent)" in text
    assert "Phyto-Reasoner(KnowledgeAgent)" in text
    assert "Analyst" not in text

    # Verify deterministic color mapping binds to model_id rather than sorted position.
    ns = _exec_supp22_cells(work_root / source, work_root / source.parent, monkeypatch)
    sorted_models = list(ns["df"]["model_id"])
    assert sorted_models[-1] == "DeepSeek-R1"
    assert ns["bar_colors"][-1] == ns["MODEL_COLORS"]["DeepSeek-R1"]

    # Missing TSV must fail both via runner and direct notebook execution.
    missing_root = tmp_path / "missing"
    (missing_root / source.parent).mkdir(parents=True)
    shutil.copyfile(ROOT / source, missing_root / source)
    missing_result = run_targets({"version": manifest["version"], "targets": [target]}, missing_root)
    assert missing_result.exit_code != 0
    with pytest.raises(FileNotFoundError):
        _exec_supp22_cells(missing_root / source, missing_root / source.parent, monkeypatch)

    # Malformed TSVs (out-of-range accuracy, missing column, silent Analyst relabel) must fail loudly.
    bad_dir = tmp_path / "bad_range" / source.parent
    bad_dir.mkdir(parents=True)
    shutil.copyfile(ROOT / source, bad_dir / source.name)
    bad_rows = [dict(row) for row in rows]
    bad_rows[0]["accuracy"] = "1.25"
    with (bad_dir / "bixbench_scores.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(bad_rows)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        _exec_supp22_cells(bad_dir / source.name, bad_dir, monkeypatch)

    relabel_rows = [dict(row) for row in rows]
    for row in relabel_rows:
        if row["model_id"] == "Phyto-Chat":
            row["display_label"] = "Phyto-Chat (Analyst Agent)"
    with (bad_dir / "bixbench_scores.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(relabel_rows)
    with pytest.raises(ValueError, match="Analyst"):
        _exec_supp22_cells(bad_dir / source.name, bad_dir, monkeypatch)

    with (bad_dir / "bixbench_scores.tsv").open("w", encoding="utf-8", newline="") as handle:
        handle.write("model_id\tdisplay_label\taccuracy\nGPT-5\tGPT-5\t0.5\n")
    with pytest.raises(ValueError, match="Missing required columns"):
        _exec_supp22_cells(bad_dir / source.name, bad_dir, monkeypatch)


def test_edf5d_saves_its_populated_figure_before_inline_show() -> None:
    path = ROOT / "Extended Data Fig. 5" / "extended_data_fig. 5d.ipynb"
    notebook = nbformat.read(path, as_version=4)
    source = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
    save = 'fig.savefig("output/extended_data_fig.5d.pdf")'
    assert save in source
    assert source.index(save) < source.index("plt.show()")
