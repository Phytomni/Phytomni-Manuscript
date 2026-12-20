# C5 Offline Audit and Unified Research Reporting (`c5-report-v1`)

This document specifies the Manuscript-side offline audit pipeline and unified
reporting entry point implemented in `scripts/c5_report.py` and exposed through
`scripts/paired_ablation.py`.

## 1. Entry Point and CLI Contract

`scripts/paired_ablation.py` is stdlib-only (plus local `scripts.*` modules)
and supports execution and import under `python3 -S`.

```bash
python3 -S scripts/paired_ablation.py \
  --manifest <frozen-plan.json> \
  --deliveries <deliveries-and-selection.json> \
  --evidence <independent-evidence-and-facts.json> \
  --judgments <private-judgments-and-labels.json> \
  --output-dir <empty-or-new-isolated-dir>
```

The CLI accepts **only** these five arguments (plus `-h`/`--help`). Legacy
flags (`--runs`, `--items`, `--comparisons`, `--bootstrap-seed`,
`--bootstrap-reps`), legacy single-file `ablation_manifest` payloads, and
legacy ambiguous field names (`display_name`, `arm_a_run_id`, `score_a`, etc.)
are explicitly rejected.

### Input Responsibilities

1. `--manifest`: Frozen C5 research plan validated by `c5_plan.freeze_plan`
   (planned cells, arms, scenarios, comparisons, retry/output rules,
   evaluation protocol, and stopping rules). All denominators start here;
   missing or unrun cells are never silently dropped.
2. `--deliveries`: Two-party delivery registry (`bot` and `manuscript`,
   including optional on-disk `pack_relpath` packs whose 5 revision metadata
   fields are read authoritatively from `pack.manifest` and cross-checked
   against any wrapper values, with deferred fact extraction strictly after
   `c5_revisions.select_revisions`), source commit SHAs (`bot_source_sha`,
   `manuscript_source_sha`), vendored contract manifest SHA-256 (cross-checked
   against selected Bot deliveries), optional `prior_lock` verified via
   `c5_revisions.verify_analysis_lock_integrity` and
   `c5_revisions.affected_comparisons`, and **explicit** per-partition revision
   selections reconciled via `c5_inventory.reconcile_selected`. Automatic
   `"latest"` selection and silent fork resolution are forbidden.
3. `--evidence`: Independent witnesses and attestations (strictly validated
   and bound to on-disk packs or cross-checked against selected deliveries),
   material digests, score-independent cell facts (`c5_eligibility.compare_facts`,
   cross-checked against selected inventory dispositions), optional
   non-immutable comparison spec fields, optional blind Bot routing
   observations, species mapping, and reporting protocol settings
   (`common_support_protocol`, deterministic bootstrap parameters).
4. `--judgments`: Manuscript-private scoring records (`goal`, `single_answer`,
   `joint_blind`), optional non-immutable `goal_cells` metadata and pair
   envelopes (plan/inventory immutable fields cannot be overridden), optional
   score-reuse pairs (`c5_scoring.reuse_decision`), and blind label-custody
   routing ground-truth labels (`expected_agent`, `acceptable_substitutes`).
   Never exported back to Bot.
5. `--output-dir`: Isolated non-empty path that must not exist or must be an
   empty directory (empty/whitespace strings, `Path("")`, `Path(".")`, `cwd`
   or ancestors of `cwd`, non-empty directories, regular files, symlink
   targets/parents, and overlapping input paths are rejected).

## 2. Atomic Six-File Publication and Analysis Lock

All outputs are staged, verified byte-for-byte, and atomically published into
`--output-dir`. Any failure before atomic publication leaves `--output-dir`
completely untouched with zero partial tables.

| File | Format | Semantics |
| --- | --- | --- |
| `dispositions.jsonl` | Canonical JSONL | One row per planned `cell_id` (sorted): primary disposition, goal outcome, budget verification, real eligibility, valid-zero vs unscored status, legitimate substitute vs unauthorized execution, and reason codes. |
| `pairs.jsonl` | Canonical JSONL | One row per planned comparison cell pair (sorted): eligibility, real eligibility, scores/verdict, unrounded `item_delta`, non-single-factor states, and exclusion codes. |
| `exclusions.jsonl` | Canonical JSONL | Deduplicated, sorted exclusion ledger across `global`, `batch`, `cell`, `pair`, and `unexpected` levels. |
| `budget.jsonl` | Canonical JSONL | One row per planned `cell_id` recording turn/scenario caps, budget status, and real `charged`/`pending`/`charged_lower_bound`/`known_failures`/`zero_call_verified`/`witness_verified` strictly from verified upstream delivery ledgers (`None` and `zero_call_verified: false` when ledger evidence is unavailable; never fabricated zeros). |
| `coverage.json` | Canonical JSON | Full-cohort summaries (`overall`, `by_arm`, `by_section`), strict paired stratified summaries (`SPECIES_GROUPS` + `Overall`), common-support best baselines, blind routing report, and full denominators. |
| `analysis-lock.json` | Canonical JSON | Closed-schema lock binding manifest digest, `bot_source_sha`/`manuscript_source_sha`, contract manifest SHA-256, unique selected revision per partition, `prior_lock_digest`/`impacted_comparisons`, evidence/material digests, scoring/report versions, `report_digest`, and raw-byte SHA-256, byte length, and row count for each of the other five output files. |

### Externalized Lock Digest

`analysis-lock.json` never embeds a self-referential hash field
(`lock_digest_externalized: true`). Its raw-byte SHA-256 is returned
externally in `ExportReceipt.analysis_lock_sha256` and printed in the CLI
JSON receipt on stdout, and verified with
`c5_report.verify_published_outputs(output_dir, expected_lock_sha256=...)`.

## 3. Cohort Denominators and Logical Bounds

Every cohort (`overall`, each arm in `by_arm`, and each section in
`by_section`) reports the exact triple:

- `counts = (completed, known_not_completed, unknown)` over non-synthetic
  planned cells (`real_planned = completed + known_not_completed + unknown`),
  with synthetic drill counts (`synthetic_counts`, `synthetic_rate`,
  `synthetic_bounds`) reported strictly separately.
- `rate = completed / real_planned` **only** when `real_planned > 0` and
  `unknown == 0`; otherwise `rate` is `None`.
- `bounds = (completed / real_planned, (completed + unknown) / real_planned)`
  when `real_planned > 0` (else `None`), explicitly tagged
  `bounds_kind = "logical_bounds_not_ci"` because logical bounds are **not**
  statistical confidence intervals.

Key accounting invariants:

- **Known failure with unverified budget**: preserves `not_completed = True`
  and `budget_verified = False` without pretending budget compliance was
  verified.
- **Completed over budget**: recorded as `budget_violated = True` and
  `not_completed = True`; never counted as within-budget `completed`.
- **Script exit / service success**: `terminal_status == "succeeded"` or clean
  script exit never counts as goal completion without an independent goal
  verdict.
- **Legitimate substitute vs unauthorized execution**: tracked separately;
  unauthorized execution is never excused by answer quality and never counts
  as completed.
- **Valid zero score vs unscored**: `0.0` is tracked as
  `has_valid_score = True, has_valid_zero_score = True, unscored = False`,
  strictly separated from `None` (`unscored = True`).
- **Synthetic gate**: any observation with `observation_mode == "synthetic"`
  always yields `real_eligible = False` (`real_eligible == 0` in release
  counts) and is excluded from primary cohort rates/bounds, primary
  `by_species` deltas/CIs (`synthetic_drill` reported separately),
  `best_baselines`, and official `evaluate_blind_routing` metrics
  (`synthetic_subset` reported separately).
- **Unassigned dispatch owner**: batches carrying `unassigned_dispatch_owner`
  downgrade their cells to `budget_status = "unverified"`.

## 4. Blind Label-Custody Routing Metrics

`c5_report.evaluate_blind_routing` computes routing metrics strictly on the
Manuscript label-custody side against the frozen candidate list (up to 10
canonical agents) without trusting any precomputed Bot verdict fields:

- `agent_correct = (selected_agent == expected_agent)` when labeled, or
  `None` (`status = "unknown"`) when unlabeled.
- `dispatchable = (agent_correct is True) and (schema_valid is True)`.
  Selecting the wrong tool with schema-valid parameters is **strictly
  non-dispatchable** (`dispatchable is False`). When `agent_correct is True`
  and `schema_valid is None`, `dispatchable` remains `None` (counted in
  `unknown_dispatchable_cases`, yielding definite `dispatchable_rate = None`
  and adding to the upper bound of `dispatchable_bounds`).
- Substitute tiers (`strict_preferred`, `acceptable_substitute`,
  `unacceptable_substitute`, `unknown`) are reported in parallel alongside
  strict metrics; acceptable substitutes never inflate strict Top-1,
  Macro F1, or dispatchable rate.
- Authorization and actual dispatch facts (`in_dispatch_scope`,
  `actual_dispatched`, `unauthorized_dispatch`, `downstream_outcome_status`)
  are reported separately from routing classification across all repeats.
- On fully labeled real-observed cohorts, strict `top1_accuracy`,
  `dispatchable_rate`, `macro` (`precision`, `recall`, `f1`), `per_agent`,
  `majority`, and `stability` (`exact`, `modal_agreement`) match the Bot strict
  routing benchmark formulas identically. Only `observation_mode == "observed"`
  labeled cases enter verified real hits and substitute counts; cases with
  missing labels or `observation_mode == "unknown"` remain uncertain in
  `top1_bounds`/`dispatchable_bounds`. Whenever uncertain real cases exist or
  the real cohort is empty, top-level `top1_accuracy`, `dispatchable_rate`,
  `macro`, `per_agent`, `run_level`, `majority`, and `stability` definite
  rates are `None`, with explicit logical bounds and partial `labeled_subset`
  diagnostics (and synthetic drills isolated in `synthetic_subset`).

## 5. Stratified Boundaries and Common-Support-Only Best Baseline

- `by_section` strictly separates `product_baseline`,
  `controlled_experiment`, `direct_agent`, `expert_auto`, `end_to_end`
  (excluding both `single_stage` and `external_nl2sql`), `fixed_evidence`,
  `matched_retrieval_autonomous`, and `no_retrieval`.
- Strict paired comparisons gate eligibility and scoring on verified cell
  budgets, absence of unauthorized execution, and exact consistency across
  inventory dispositions, `EligibilityResult`, and `PairVerdict`. Comparisons
  report `planned_pairs`, `evidence_eligible_pairs`, `real_eligible_pairs`,
  `scored_pairs`, `real_scored_pairs`, and `excluded_pairs`, plus species
  stratification across all six `SPECIES_GROUPS` (`Oryza sativa`,
  `Arabidopsis thaliana`, `Zea mays`, `Glycine max`, `Triticum Aestivum`,
  `Mix`) and `Overall`, with unrounded real-scored rates/deltas, separate
  `synthetic_drill` diagnostics, and deterministic, order-invariant stdlib
  paired bootstrap intervals (`paired_bootstrap_ci`).
- `select_best_baseline` builds paired support keys inside each stratum as
  `(scenario_id, replicate_id, evaluation_unit, target_arm_actual_version)`
  (canonical 64-hex digest in `build_report`) and pre-registers all planned
  candidate baselines including zero-scored arms. Candidate baselines eligible
  on disjoint or unequal supports are never subtracted—even when their
  eligible counts are equal. A `best_baseline` is selected only when candidate
  key sets are identical (`require_identical`), or when a pre-registered
  protocol (`recompute_on_intersection`) authorizes recomputing all candidate
  and target scores from scratch on the non-empty intersection (recording
  `tied_baselines` and breaking ties by lexicographically smallest `arm_id`);
  otherwise `best_baseline` is `None` with an explicit explanation. Every
  revision recomputes from scratch with no stale `scope_key` reuse.

## 6. P2a vs P2b Boundary

P2a establishes auditable execution records, independent evidence
reconciliation, score-independent eligibility, blind routing/scoring
attribution, cohort bounds, and locked report publication. Formal statistical
protocol freezing, hypothesis testing, and publishable scientific inference
are explicitly deferred to P2b (`formal_inference_status = "deferred_to_p2b"`).
