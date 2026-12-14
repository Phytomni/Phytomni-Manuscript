import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path
from string import Template

import pandas as pd
import pytest
import yaml

from scripts.freeze_deepgenome_rankings import (
    OUTPUT_SCHEMAS,
    OUTPUT_SORT_KEYS,
    OUTPUT_UNIQUE_KEYS,
)


ROOT = Path(__file__).resolve().parents[1]


def bash_lines(document):
    for block in re.findall(r"```bash\n(.*?)```", document, re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            if tokens := shlex.split(line, comments=True):
                yield tokens


def test_reference_setup_matches_ci_and_isolates_evaluation_extras(tmp_path):
    jobs = yaml.safe_load((ROOT / ".github/workflows/reproduce.yml").read_text())["jobs"]
    versions = {
        step["with"]["python-version"]
        for job in jobs.values()
        for step in job["steps"] if "setup-uv" in step.get("uses", "")
    }
    commands = list(bash_lines((ROOT / "README.md").read_text()))
    [sync] = [args for args in commands if args[:2] == ["uv", "sync"]]
    assert "--frozen" in sync and "--extra" not in sync
    assert versions == {sync[sync.index("--python") + 1]}
    assert commands.index(["uv", "lock", "--check"]) < commands.index(sync)
    assert commands.index(sync) < commands.index(["source", ".venv/bin/activate"])

    evaluator = (ROOT / "DeepGenomeAgent Evaluation/README.md").read_text()
    [setup] = [block for block in re.findall(r"```bash\n(.*?)```", evaluator, re.DOTALL)
               if "uv sync" in block]
    variables = {"HOME": str(tmp_path)}
    environment = None
    for line in setup.splitlines():
        args = [Template(word).substitute(variables) for word in shlex.split(line)]
        if len(args) == 1:
            name, value = args[0].split("=", 1)
            variables[name] = value
        elif args[0] == "source":
            assert environment is not None
            assert Path(args[1]) == environment / "bin/activate"
            break
        else:
            assert args[1:3] == ["uv", "sync"] and "--frozen" in args
            name, value = args[0].split("=", 1)
            assert name == "UV_PROJECT_ENVIRONMENT" and value
            environment = Path(value).resolve()
            assert environment.is_relative_to(tmp_path) and environment != tmp_path
            assert versions == {args[args.index("--python") + 1]}
            extra = args[args.index("--extra") + 1]
            project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
            assert extra == "deepgenome-eval" and extra in project["optional-dependencies"]
    else:
        pytest.fail("Activate the dedicated evaluation environment after preparing it")


def guide_requests(path):
    from scripts.reproduce_cli import parse_request

    manifest = yaml.safe_load((ROOT / "reproduce.manifest.yaml").read_text())
    return [
        parse_request(args[1:], manifest)
        for args in bash_lines(path.read_text()) if args[0] == "./reproduce.sh"
    ]


def test_root_guide_covers_inspection_complete_fig2_and_all_figures():
    requests = guide_requests(ROOT / "README.md")
    assert {"list", "validate", "probe"} <= {request.command for request in requests}
    runs = [request for request in requests if request.command == "run"]
    assert any(request.target_ids is None for request in runs)
    assert any(set(request.target_ids or []) == {"fig-2", "fig-2def"} for request in runs)


@pytest.mark.parametrize(("directory", "targets"), [
    ("Fig. 2", {"fig-2", "fig-2def"}),
    ("Extended Data Fig. 6 and Supplementary Fig. 8", {"ext-data-6c"}),
    ("Supplementary Fig. 13-16/PhytoBench-Gene-for_plot", {"fig-2def", "supp-13-16"}),
    ("Supplementary Fig. 20", {"supp-20"}),
])
def test_figure_guides_link_setup_and_select_their_own_targets(directory, targets):
    guide = ROOT / directory / "README.md"
    assert "#reference-environment" in guide.read_text()
    assert not any(args[:2] == ["uv", "sync"] for args in bash_lines(guide.read_text()))
    requests = guide_requests(guide)
    assert requests
    for request in requests:
        assert request.command == "run"
        assert {target["id"] for target in request.targets} == targets


def test_ranking_dictionary_tracks_exact_serialized_fields_and_keys():
    document = (
        ROOT / "Supplementary Fig. 13-16/PhytoBench-Gene-for_plot/DATA_DICTIONARY.md"
    ).read_text()
    for name, columns in OUTPUT_SCHEMAS.items():
        section = document.split(f"### `{name}.tsv`\n", 1)[1].split("\n### ", 1)[0]
        for label, expected in (
            ("Columns", columns),
            ("Unique key", OUTPUT_UNIQUE_KEYS[name]),
            ("Sort keys", OUTPUT_SORT_KEYS[name]),
        ):
            line = next(line for line in section.splitlines() if line.startswith(label + ":"))
            assert tuple(re.findall(r"`([^`]+)`", line)) == expected


def test_fig2_dictionary_names_every_public_metric_field():
    document = (ROOT / "Fig. 2/DATA_DICTIONARY.md").read_text()
    tables = list((ROOT / "Fig. 2").glob("*for_plot.tsv"))
    tables += list((ROOT / "Fig. 2/PhytoBench-Gene-metrics-for_plot").glob("*.tsv"))
    assert len(tables) == 8
    for table in tables:
        assert f"`{table.name}`" in document
        for column in pd.read_csv(table, sep="\t", nrows=0).columns:
            assert f"`{column}`" in document


def test_pairwise_dictionary_describes_blank_self_comparisons():
    root = ROOT / "Supplementary Fig. 13-16/PhytoBench-Gene-for_plot"
    document = (root / "DATA_DICTIONARY.md").read_text()
    point = pd.read_csv(root / "frozen/pl_pairwise.tsv", sep="\t")
    self_rows = point.loc[point["RowModel"] == point["ColumnModel"], "Probability"]
    assert len(self_rows) and self_rows.isna().all()
    assert "blank/NaN" in document
    assert "0.5 diagonal" not in document


@pytest.mark.parametrize("script", ["evaluation_id.py", "evaluation_trace.py", "evaluation_review.py"])
def test_documented_evaluation_help_works_without_runtime_or_input(tmp_path, script):
    result = subprocess.run(
        [sys.executable, "-S", str(ROOT / "Knowledge&ReviewAgent Evaluation" / script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "--input" in result.stdout and "--output-dir" in result.stdout
    assert ".xlsx" in result.stdout and ".csv" in result.stdout
    assert not re.search(r"\.xls\b", result.stdout)
    assert list(tmp_path.iterdir()) == []
