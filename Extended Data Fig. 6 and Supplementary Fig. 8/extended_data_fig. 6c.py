"""Reconstruct 31329C Extended Data Fig. 6c from public task-level counts."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


REVIEWED_PROVENANCE_SHA256 = "e8f5df7b84388c2fa2084b2d7e39cb1fc774313fcf62ab77893da99a3f1abe03"


def accuracy_by_task():
    table = Path("PhytoBench-Data-tasks-for_plot.tsv").read_bytes()
    record = Path("PhytoBench-Data-tasks-for_plot-provenance.json").read_bytes()
    counts = pd.read_csv(BytesIO(table), sep="\t", index_col="Task")
    if not all(pd.api.types.is_integer_dtype(dtype) for dtype in counts.dtypes):
        raise ValueError("Question counts and correct judgments must be integers.")
    if hashlib.sha256(record).hexdigest() != REVIEWED_PROVENANCE_SHA256:
        raise ValueError("The reviewed task count provenance has changed.")
    if hashlib.sha256(table).hexdigest() != json.loads(record)["table_sha256"]:
        raise ValueError("Task count table does not match the reviewed SHA-256.")
    n = counts.pop("N")
    if (
        counts.shape != (22, 9) or not counts.index.is_unique
        or n.sum() != 1020 or not n.gt(0).all()
        or not counts.ge(0).all().all() or not counts.le(n, axis=0).all().all()
    ):
        raise ValueError("Expected valid task counts for 1,020 questions and nine systems.")
    return (100 * counts).div(n, axis=0)


def plot(accuracy):
    fig = plt.figure(figsize=(3.65, 4.85))
    ax = fig.add_axes([0.35, 0.238, 0.543, 0.728])
    scale = fig.add_axes([0.92, 0.784, 0.022, 0.182])
    colors = LinearSegmentedColormap.from_list("accuracy", ["#ffffff", "#C9CDF2", "#7E86D9"])
    grid = ax.pcolormesh(accuracy, cmap=colors, vmin=0, vmax=100, edgecolors="#444444", linewidth=0.25)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(len(accuracy.columns)) + 0.5, accuracy.columns,
                  rotation=55, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(len(accuracy.index)) + 0.5, accuracy.index)
    ax.tick_params(axis="x", length=0, pad=2, labelsize=5.2)
    ax.tick_params(axis="y", length=1.5, width=0.4, pad=0.7, labelsize=5.3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (i, j), value in np.ndenumerate(accuracy.to_numpy()):
        label = str(int(value)) if value in (0, 100) else f"{value:.1f}"
        ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", fontsize=5.3)
    bar = fig.colorbar(grid, cax=scale, ticks=range(0, 101, 20))
    bar.solids.set_rasterized(False)
    bar.outline.set_linewidth(0.3)
    scale.tick_params(labelsize=5.2, length=1.5, width=0.3, pad=1.5)
    fig.text(0.012, 0.974, "c", fontsize=8, weight="bold")
    return fig


if __name__ == "__main__":
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        figure = plot(accuracy_by_task())
        if os.getenv("PHYTOMNI_SAVE") == "1":
            Path("output").mkdir(exist_ok=True)
            figure.savefig("output/extended_data_fig.6c.pdf")
            plt.close(figure)
        else:
            plt.show()
