# EDAPT diagnostic experiments

The `revision/` directory contains the diagnostic protocol, independent detector evaluations, PIDSMaker node comparisons, module-level ablations, equal-size calibration controls, and Algorithm 1 runtime benchmarks for Sections 5.5--5.7 (Tables 9--11). Keep the sibling `analysis/alert_transitions.py` in place, and run commands from the repository root containing `revision/` and `analysis/`.

## Reading Algorithm 1

For a specified subset of positive IDs, `protocol.evaluate` returns two distinct results.
The two entries of `allocation` sum to the original grouped AP. The value of
`standalone_ap` is grouped AP after removing that subset and retaining every
negative, including negatives at tied scores. It is `None` when no positive
remains. Both calculations use the same sorted score groups.

On CADETS the encoder and scorer change together. Apply the ranking step to
each configuration separately. The allocation describes which positives account
for the AP difference. This comparison cannot separate encoder and scorer effects.
The test in `test_protocol.py` checks all ten runs against direct recomputation
on the reduced population, including the 58 remaining positives.

On TRACE the row checks cover the processed graphs, embeddings and decisions.
For the pretrained MAGIC encoder on CADETS, alignment relies on the common
stored row order. The two archived score arrays have no embedded node IDs.
PIDSMaker evaluates supplied node scores. Its native evaluator provides a
comparison of decision rules and reporting on the same records.

## Quantile boundaries

The protocol, timing benchmark and sensitivity checks use the same float64 linear interpolation in quantile_deletion.py. The default alert test includes equality. test_protocol.py checks exact equalities, both neighboring floats, duplicate references and endpoint quantiles against exhaustive NumPy replay. For reference scores [0, 2.1, 2.2] and a target score of 2.198 at q99, exactly one of the three deletions changes the decision.

## Reproduction scope

Run `python check_revision.py EDAPT_Code_and_Data.zip` from the repository root to check the archived outputs without modifying them. The individual commands below regenerate JSON files in place. Timings depend on hardware and are excluded from equality checks.

- Table 9 reports the original detector over 100 splits of a shared published checkpoint. Graph IDs are disjoint after encoding in Panel B. The upstream training loader uses all benign graphs, so these splits do not establish independence from encoder pretraining. The separate fixed-partition checks use 20 Wget and 80 StreamSpot reference graphs.
- Table 10 uses the native mean and maximum node rules. The extra operating points use the population standard deviation or a linear reference quantile and strict comparisons. The aggregate-metric controls in `diagnostics.json` consist of one constructed 100-observation example and one positive-score exchange per Wget checkpoint. The latter are deliberate permutations, separate from the measured model changes.
- Table 11 evaluates lost diagnostic information at unchanged detector outputs. In the nearest-score comparison the budget equals the true number of affected targets. Expected flips are counts per deletion. In module_audit.json, missed_flip_counts lists how many deletions flipped each target missed by removing only the maximum. Wget seed 1 has one such target with 18 flips. The 11,494 concealed negative changes on pooled TRACE test3 and test4 count decisions, not pairs. TRACE and the CADETS MAGIC replay rely on aligned archive rows.
- `module_audit.py` checks CADETS inputs and score ties in ten runs, the one full target embedding matrix in the base archive, and the largest exiting group in five primary runs. The original four embedding checks are documented in `analysis/cadets_tie_embeddings.csv` inside the base ZIP. It also checks the fixed-partition MAGIC numbers and compares exhaustive vs. analytic deletion counts and both proxies on Wget and StreamSpot.
- `intermediate_points.py` reconstructs mean plus two or three standard deviations and q99 on THEIA. The native mean/max records are checked separately.

## Verification of Tables 6 and 8–11 and Section 5.7

Python 3.10+, NumPy, and scikit-learn are used for these checks. Use the original, unextracted [EDAPT_Code_and_Data.zip](https://github.com/wjm91447-cpu/EDAPT/releases/download/v1.0.0/EDAPT_Code_and_Data.zip) (SHA-256 `88c8c02bfd6e2a2e819359608da79995e4fd25aa76a39bdd811762ae45379a7d`).

    python revision/paper_19p_controls.py EDAPT_Code_and_Data.zip
    python revision/extended_controls.py EDAPT_Code_and_Data.zip
    python revision/ablation_checks.py EDAPT_Code_and_Data.zip
    python revision/verify_nodes.py EDAPT_Code_and_Data.zip
    python revision/test_protocol.py EDAPT_Code_and_Data.zip
    python revision/module_audit.py EDAPT_Code_and_Data.zip
    python revision/intermediate_points.py EDAPT_Code_and_Data.zip

`paper_19p_controls.py` writes `revision/paper_19p_controls.json` with deterministic seeds and per-checkpoint / per-split / per-repeat records covering:
- CADETS Layer 1 (21,320) vs. Layer 2 (12,811) vs. Layers 1+2 (12,788) equivalence and standalone residual AP on $\mathcal U\setminus\mathcal B$ (`11.13%` on primary EDAPT-distance vs. `0.19%` on warmup-selection teacher--student local-ratio);
- Pretrained CADETS MAGIC (`anchor_cadets-k10.npz` vs. `anchor_cadets-k200.npz`) RQ1--RQ3 diagnostics including common-row-order q99 alert transitions (`70` negative entrants, `0` exits, `D=0`);
- THEIA standardized vs. OAS-whitened reference q99 (`5.307` -> `23.952`), negative 95th percentile (`3.577` -> `21.598`), and FPR (`2.46%` -> `4.73%`);
- TRACE raw-file-disjoint (`test3`, `test4`, `test3-4`) negative turnover (`D=11,494.0`, split `5,032.0` / `6,462.0`) and `test0-3` AP (`82.93%` full / `19.28%` capped);
- Original MAGIC equal-size fitting subsample controls (`seed=42`, 20 repeats/split; `m=12` on Wget and `m=50` on StreamSpot) and unified per-deletion flip-rate bounds (`[|S_{.99}|/m, |S_{.99}|]` vs. exact `sum(d_i)/m`) for Table 9B and Table 11;
- Median combined runtime over three trials for the three operations on stored scores (Section 5.7) was 195.5 ms on TRACE, 23.3 ms on CADETS and 29.4 ms on THEIA. The recorded totals are in [paper_19p_controls.json](paper_19p_controls.json) under `alg1_timings`, field `t_total_ms`. The median of the totals can differ from the sum of the component medians. Runtime depends on the hardware.

### Interpreting the comparisons

- **CADETS (Section 5.2).** Mean grouped AP was 27.89% for EDAPT-distance and 94.90% for the warmup-selected teacher–student encoder with local-ratio scoring. After excluding the 12,788 tied positives from both configurations and keeping all negatives, AP for the remaining 58 positives averaged 11.13% and 0.19%, respectively.
- **Wget (Section 5.4).** Each of 1,000 bootstrap replicates sampled 20 reference graphs with replacement. Within each configuration, all five checkpoints used the same sampled graph IDs. The reported percentiles are computed over the 1,000 replicate means of F1 across checkpoints. See `analysis/wget_bootstrap_cohort_means.csv` in the release archive.
- **MAGIC (Table 9B).** The equal-size control matches the number of calibration scores. Fitting graphs are scored against the other fitting graphs, whereas held-out graphs are scored against the full fitting index. The comparison therefore includes differences in the eligible neighbors as well as graph membership.

`ablation_checks.py` reads `diagnostics.json` and the two stored MAGIC score matrices, recomputes AP, F1, and omission sets, and writes `checks.json`. Its 696 boundary cases enumerate sorted multisets of length 2 through 7 over `{0, 1, 2}` and six quantiles (`0, .25, .5, .75, .99, 1`).

The next two sections require the dependencies of the corresponding pinned upstream repository. Use separate environments for MAGIC and PIDSMaker.

## Regenerate PIDSMaker metric & node evaluations (Table 10 and Table 11)

    git clone https://github.com/ubc-provenance/PIDSMaker.git
    git -C PIDSMaker checkout 438a05a7c55256f639e5b5945cf4828fe3ee078e
    python revision/diagnostic_ablation.py EDAPT_Code_and_Data.zip PIDSMaker
    python revision/pids_nodes.py EDAPT_Code_and_Data.zip PIDSMaker
    python revision/verify_nodes.py EDAPT_Code_and_Data.zip
    python revision/intermediate_points.py EDAPT_Code_and_Data.zip

`diagnostic_ablation.py` reads the upstream metric functions directly. For the node runs, the adapter supplies the known benchmark labels, an empty training-membership tag and a common time-window marker. It leaves thresholding and prediction in the upstream implementation. `pids_nodes.py` runs PIDSMaker's native node evaluator (`mean_val_loss` and `max_val_loss`, unit multiplier, clustering disabled, strict `s_i > tau`) across all 30 CADETS and THEIA evaluations, storing node IDs, labels, and packed decision masks in `pids_decisions.npz` and transitions in `pids_nodes.json`. `verify_nodes.py` independently reconstructs every decision and writes `pids_summary.json`. Intermediate operating points (`mean+2*std`, `mean+3*std`, `q99`) are verified alongside the native rules.

## Regenerate Table 9 from original MAGIC

    git clone https://github.com/FDUDSDE/MAGIC.git
    git -C MAGIC checkout aa0b647eea74b6faa0e52eb444370c4411a32cbe
    python revision/native_magic.py MAGIC wget
    python revision/native_magic.py MAGIC streamspot
    python revision/extended_controls.py EDAPT_Code_and_Data.zip
    python revision/paper_19p_controls.py EDAPT_Code_and_Data.zip

`native_magic.py` runs upstream `eval.py` using MAGIC's published checkpoints and processed graphs across 100 splits on Wget and StreamSpot, saving native scores, target/fitting IDs, and leave-one-out fitting calibration scores to `wget.npz` and `streamspot.npz`. `extended_controls.py` computes disjoint held-out calibration (Table 9B), exact 3-cutoff deletion counts via direct $O(1)$ order-statistic reads (verified against exhaustive deletion on 696 boundary cases and all 6,200 Panel B deletions), nearest-to-q99 and max-only ablations, and writes `extended.json`.

## Algorithm 1 implementation (`protocol.py`)

`protocol.py` provides `evaluate`, `paired`, `calibrated`, and `transfer` for archived scores. `test_protocol.py` verifies ID-aligned matching under row permutations, rejects mismatched IDs/labels/calibration scores, and checks 50 TRACE window TP/FP pairs against the archive.

## Table 5 and Figure 6

Run `python figures/paired_changes/paired_plots.py EDAPT_Code_and_Data.zip` from the repository root. This produces table5_theia.csv from unrounded THEIA results by seed and replays the 91 TRACE reference percentiles on pooled test3 and test4. Script names containing 19p identify the historical analysis revision.

## TRACE alignment and alert transitions (Tables 6 and 8)

Use the original v1.0.0 ZIP as downloaded. From the repository root run

    python revision/check_trace_masks.py EDAPT_Code_and_Data.zip
    python revision/verify_trace_embeddings.py EDAPT_Code_and_Data.zip --out embeddings-replay.json
    python revision/verify_trace_order.py EDAPT_Code_and_Data.zip --out order-replay.json
    python revision/check_trace_masks.py EDAPT_Code_and_Data.zip --report order-replay.json

The first command checks the published masks against the original scores with NumPy alone and is part of check_revision.py. The two recomputations require PyTorch and the repository's model dependencies, including psutil. They use CUDA when available. CPU replay can be slow. The last command checks the new report. All digests use SHA-256. The published run used a GeForce RTX 4060 Ti and PyTorch 2.10.0+cu130. Device-dependent floating-point reductions can affect the last digits.

1. Graph to matrix. verify_trace_embeddings.py checks the graph and checkpoint digests against their manifests. For each of five checkpoints it runs the encoder on test0 through test4 in graph order. Across 16,443,380 target rows the maximum absolute coordinate error relative to the frozen matrices was below 0.000060 (trace_embeddings.json).
2. Matrix to decision. verify_trace_order.py starts from the archived matrices, separately from the encoder check. It refits both normalizations, expands fitting-vector multiplicities up to ten copies for a 10-neighbor mean, scores distinct query vectors in byte order and restores each (window, row) via the inverse map. It recomputes the two reference quantiles for each configuration. The maximum absolute target-score difference was below 0.000002. All 65,773,520 decisions agreed across five checkpoints, two indices and two percentiles. Each of the 50 window digests in trace_order.json hashes the packed two-column decision matrix in row-major order (q99, q99.9), with NumPy packbits defaults. The script also verifies the original score hashes in EDAPT/analysis/trace/crosswindow_results.csv, which supplies per-window confusion counts at q99.9.
3. Negative control. At each checkpoint the script swaps two negative full-index q99 decisions in test3. One node was flagged by both configurations and one by neither. The swap preserves the confusion matrix but increases concealed turnover by two. Table 6 uses only unmodified records. Hidden turnover is computed within each checkpoint before averaging.

The keys are positions in the processed graphs. Identical vectors or decisions can obscure a permutation. These checks support the archived decision pairs and do not recover native event identifiers or measure source-file overlap.

## Paired differences and rounding

Run `python revision/check_rounding.py EDAPT_Code_and_Data.zip` from the repository root. This check also runs in `check_revision.py`. For pooled TRACE test3 and test4 at q99, calculate F1 separately for each index and checkpoint, subtract within each pair, then average the five differences. The unrounded means are 85.4782445% and 75.8748551%. The mean decrease is 9.6033894368 percentage points, reported as **9.60**. Subtracting the two displayed means would introduce a rounding error.

The script also checks the five THEIA AP and F1 pairs, the CADETS AP decomposition and tie convention, the Wget model comparison and matched-size MAGIC calibration control, false-alert ratios, and the concealed shares of turnover. The data release and stored experimental scores are unchanged.
