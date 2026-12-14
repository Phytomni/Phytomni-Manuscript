# Extended Data Fig. 6c: task-level Data Agent accuracy

This panel reconstructs the heatmap on page 82 of the 31329C article from
aggregate counts. The original plotting source is unavailable. Supplementary
Fig. 8c is a separate ablation and supplies neither data nor code for this plot.

Prepare the [reference environment](../README.md#reference-environment), then
run from the repository root:

```bash
./reproduce.sh run --target ext-data-6c --timeout 600
```

The runner writes `output/extended_data_fig.6c.pdf` in this directory.
Standalone execution from here displays the panel unless `PHYTOMNI_SAVE=1`.

## Counts and display

[The public table](PhytoBench-Data-tasks-for_plot.tsv) has one row per
printed task. `Task` is the displayed label, `N` is its question count, and
each system column contains the number of correct judgments. The 22 rows
cover 1,020 questions per system. Each cell uses 100 × correct / N,
with a common 0–100% scale. Labels show one decimal except at 0 and 100.
Do not average the percentages across tasks to obtain overall accuracy.

The [provenance record](PhytoBench-Data-tasks-for_plot-provenance.json)
identifies the 31329B Supplementary Data 6 workbook, judgment columns,
display aliases and 31329C reference page. The display preserves the
22 printed rows and their spelling, including “homlogous gene extraction”.
This reconstruction does not reconcile the separate description of 20
tasks or require access to individual questions or responses.
