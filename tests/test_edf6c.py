"""31329C p. 82: task-level accuracy, not the SF8c ablation."""
import hashlib
import json
import runpy
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
import yaml
from pypdf import PdfReader

from scripts.reproduce_lib import validate_figure_sources


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = Path("Extended Data Fig. 6 and Supplementary Fig. 8")
SCRIPT = "extended_data_fig. 6c.py"
TABLE = "PhytoBench-Data-tasks-for_plot.tsv"
PROVENANCE = "PhytoBench-Data-tasks-for_plot-provenance.json"
PDF = "output/extended_data_fig.6c.pdf"


def test_shared_directory_rejects_unregistered_scripts(tmp_path):
    directory = tmp_path / DIRECTORY
    directory.mkdir()
    (directory / "unknown.py").touch()
    manifest = yaml.safe_load((ROOT / "reproduce.manifest.yaml").read_text())
    manifest["targets"] = [t for t in manifest["targets"] if t["phase"] != "figure"]
    assert validate_figure_sources(manifest, tmp_path) == [
        f"unregistered figure source: {DIRECTORY}/unknown.py"
    ]


def test_edf6c_public_input_contract():
    manifest = yaml.safe_load((ROOT / "reproduce.manifest.yaml").read_text())
    targets = {t["id"]: t for t in manifest["targets"]}
    panel = targets["ext-data-6c"]
    assert panel["path"] == str(DIRECTORY / SCRIPT)
    assert panel["path"] != targets["supp-8c"]["path"]
    assert panel["expected_artifacts"] == [str(DIRECTORY / PDF)]
    assert set(panel["requires_data"]) == {str(DIRECTORY / name) for name in (TABLE, PROVENANCE)}
    data = pd.read_csv(ROOT / DIRECTORY / TABLE, sep="\t")
    assert data.shape == (22, 11)
    assert data["N"].sum() == 1020
    assert data.iloc[:, 2:].sum().tolist() == [897, 902, 559, 570, 435, 567, 499, 497, 524]


def test_edf6c_matches_all_printed_labels_and_save_gate(tmp_path, monkeypatch):
    for name in (SCRIPT, TABLE, PROVENANCE):
        shutil.copyfile(ROOT / DIRECTORY / name, tmp_path / name)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PHYTOMNI_SAVE", "0")
    monkeypatch.setattr(plt, "show", lambda: None)
    runpy.run_path(SCRIPT, run_name="__main__")
    assert not Path(PDF).exists()
    fig = plt.gcf()
    ax = fig.axes[0]
    assert ax.collections[0].get_clim() == (0, 100)
    models = [label.get_text() for label in ax.get_xticklabels()]
    tasks = [label.get_text() for label in ax.get_yticklabels()]
    cells = {text.get_position(): text.get_text() for text in ax.texts}
    assert len(cells) == 198
    rows = [["task", *models]]
    for i, task in enumerate(tasks):
        rows.append([task, *(cells[j + 0.5, i + 0.5] for j in range(len(models)))])
    # Independent transcription of the printed page, comma-separated with LF.
    rendered = "".join(",".join(row) + "\n" for row in rows)
    assert hashlib.sha256(rendered.encode()).hexdigest() == (
        "1d22ac6999db658056ae904c5c187b45ef4874c2bb5f13c1099c187171e7bd22"
    )
    plt.close(fig)
    monkeypatch.setenv("PHYTOMNI_SAVE", "1")
    runpy.run_path(SCRIPT, run_name="__main__")
    pdf = PdfReader(PDF, strict=True)
    assert len(pdf.pages) == 1
    assert not list(pdf.pages[0].images)
    Path(TABLE).write_bytes(Path(TABLE).read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        runpy.run_path(SCRIPT, run_name="__main__")


@pytest.mark.parametrize("change", ["lineage", "fractional_correct", "fractional_n"])
def test_edf6c_rejects_unreviewed_inputs(tmp_path, monkeypatch, change):
    monkeypatch.chdir(tmp_path)
    provenance = json.loads((ROOT / DIRECTORY / PROVENANCE).read_text())
    table = (ROOT / DIRECTORY / TABLE).read_text()
    if change == "lineage":
        provenance = {"table_sha256": provenance["table_sha256"]}
        Path(TABLE).write_text(table)
        error = "provenance"
    else:
        field = 1 if change == "fractional_n" else 2
        rows = [line.split("\t") for line in table.splitlines()]
        rows[1][field] = str(int(rows[1][field]) - 0.5)
        Path(TABLE).write_text("".join("\t".join(row) + "\n" for row in rows))
        provenance["table_sha256"] = hashlib.sha256(Path(TABLE).read_bytes()).hexdigest()
        error = "integer"
    Path(PROVENANCE).write_text(json.dumps(provenance))
    load_data = runpy.run_path(str(ROOT / DIRECTORY / SCRIPT))["accuracy_by_task"]
    with pytest.raises(ValueError, match=error):
        load_data()
