import shutil
from pathlib import Path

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
    pytest.param(21, ("GeneTuring", "GeneGPT", "Gene alias", "Gene SNP association"), id="SF21-GeneTuring"),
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

    result = run_targets({"version": manifest["version"], "targets": [target]}, tmp_path)
    assert result.exit_code == 0, result.summary["targets"]
    pdf = tmp_path / source.parent / "output" / f"supplementary_fig.{number}.pdf"
    page, = PdfReader(pdf, strict=True).pages
    # PDF text extraction can insert spaces between kerned letters.
    text = "".join(page.extract_text().split())
    for marker in markers:
        assert "".join(marker.split()) in text, marker


def test_edf5d_saves_its_populated_figure_before_inline_show() -> None:
    path = ROOT / "Extended Data Fig. 5" / "extended_data_fig. 5d.ipynb"
    notebook = nbformat.read(path, as_version=4)
    source = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
    save = 'fig.savefig("output/extended_data_fig.5d.pdf")'
    assert save in source
    assert source.index(save) < source.index("plt.show()")
