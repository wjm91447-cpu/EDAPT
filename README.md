# EDAPT: A Diagnostic Framework for Discrepancies Between Ranking and Alerting Performance in Provenance-Based Anomaly Detection

Official codebase, diagnostic scripts, and figure reproduction tools for the paper:

> **EDAPT: A Diagnostic Framework for Discrepancies Between Ranking and Alerting Performance in Provenance-Based Anomaly Detection**
> Jiaming Wang, Qindong Sun, Wei Teng, and Rong Geng

<p align="center">
  <img src="docs/edapt_diagnostic_framework.png" alt="Overview of the EDAPT diagnostic framework" width="100%">
</p>

---

## Reproducing the current manuscript

Download the unchanged [v1.0.0 base archive](https://github.com/wjm91447-cpu/EDAPT/releases/tag/v1.0.0). Keep it zipped and run the following command from this repository with NumPy and scikit-learn installed.

    python check_revision.py /path/to/EDAPT_Code_and_Data.zip

The checker verifies the release digest and runs nine replay and consistency checks in a temporary directory. The rounding check computes paired changes from unrounded values, including the 9.60 percentage point F1 drop on pooled TRACE test3 and test4. The TRACE check compares both saved score series with all 65,773,520 replayed decisions. The [full replay instructions](revision/README.md#trace-alignment-and-alert-transitions-tables-6-and-8) cover graph embeddings, both scoring paths and a within-window swap control. The included [revision records](revision/README.md) contain the per-split MAGIC evaluations, PIDSMaker node decisions and ablations added after v1.0.0. See that directory for the separate commands to rerun the pinned upstream implementations. The original data ZIP retains the table numbers used at release time. Use this README for the current numbering.

| Manuscript | Evidence and entry point |
|---|---|
| Tables 1–3 | Literature comparison, dataset counts and intervention design. See the experimental configuration and the graph manifests in the base archive. |
| Tables 4–8, 12 | Base archive scripts listed below, plus the fixed-partition checks in `revision/module_audit.py`. |
| Table 9 | `native_magic.py`, `extended_controls.py` and `paper_19p_controls.py` under `revision/`. |
| Table 10 | `revision/verify_nodes.py` for the two native rules and `revision/intermediate_points.py` for the three additional rules. |
| Table 11 | `revision/module_audit.py`, `ablation_checks.py`, `extended_controls.py` and `paper_19p_controls.py`. |
| Figures 4–9 | See the plotting commands below. |

## Overview

Provenance-based intrusion detection systems (PIDS) can rank attack-related entities or execution graphs near the top while still producing excessive false alerts or missing attacks under thresholds estimated from normal reference data.

**Evaluation and Diagnostic Analysis of Provenance Thresholds (EDAPT)** is a controlled diagnostic framework for attributing changes in rankings and alerts. It distinguishes three comparisons.

- **Scoring interventions** (representations and reference membership fixed; scoring factors vary, scores and thresholds recomputed),
- **Calibration interventions** (target and reference scores fixed; reference set or threshold rule varies), and
- **Cross-window threshold transfer** (fitted scorer and numerical threshold frozen across target windows).

Across five public provenance benchmarks (**DARPA E3-CADETS**, **E3-THEIA**, **E3-TRACE**, **StreamSpot**, and **UNICORN Wget**) with additional checks on the original **MAGIC** graph detector, its pretrained encoder and the **PIDSMaker** node evaluator, EDAPT addresses three research questions:

1. **RQ1 — Ranking contribution diagnosis**: exact grouped-AP contribution decomposition and input-equivalence verification (on CADETS, a single tied-score group of 12,788/12,846 positives accounts for nearly all grouped AP).
2. **RQ2 — Alert transition attribution**: class-specific entrant/exit tracking (`|I ∩ N|`, `|O ∩ N|`, `|I ∩ P|`, `|O ∩ P|`), score-tail comparison, and crossed controls (on TRACE, expanding the normal fitting index raises mean grouped AP from 98.33% to 99.95% while increasing mean q99 false alerts 8.7-fold; the same direction persists on the raw-file-disjoint target windows).
3. **RQ3 — Reference calibration stability**: leave-one-out omission, bootstrap resampling, percentile sweeps, and cross-window transfer under fixed scores (on Wget, omitting a single normal reference graph raises mean F1 from 30.88% to 79.13% with unchanged target scores).

---

## Diagnostic experiments

[Replication instructions and per-split outputs](revision/README.md) cover original MAGIC graph inference (Table 9), the PIDSMaker node comparison (Table 10) and component ablations (Table 11). These scripts use the v1.0.0 data archive. Use the revision directory together with analysis/alert_transitions.py.

## Repository Contents

```text
.
├── check_revision.py                       # Read-only checks against the unchanged data ZIP
├── revision/                                # Protocol, node decisions, per-split records and ablations
├── docs/
│   └── edapt_diagnostic_framework.png       # Framework overview (Figure 1 / Graphical Abstract)
├── code/                                    # Primary EDAPT-distance, matched MAGIC-style, and control pipelines
│   ├── unified.py                           # Primary training & scoring driver
│   ├── evaluate.py                          # Grouped AP, canonical rank AP, ROC-AUC, P@K, confusion metrics
│   ├── full_index_control.py                # TRACE capped vs. full index & normalization crossed controls
│   ├── oas_geometry.py / normal_geometry_oas.py  # OAS covariance whitening readout
│   ├── research_r33.py / research_r34.py    # Teacher-student development configurations
│   ├── spread_ratio_r33.py / spread_ratio_r34.py         # Duplicate-weighted local-ratio scoring (CADETS)
│   ├── supplied_magic_encoder.py            # Pretrained MAGIC cross-representation evaluation
│   └── legacy_core/src/                     # E-GAT backbone, relation-aware masking, decoders, metrics
├── diagnostics/                             # Additional analysis tools with script-specific inputs
│   └── wget_reference_bootstrap.py          # Reference-pool bootstrap for Wget
├── analysis/                                # Tables 5 and 6 reproduction scripts
│   ├── paired_and_magic.py                  # Paired THEIA readouts (Table 5) & pretrained MAGIC checks
│   └── alert_transitions.py                 # Class-specific alert entrants & exits (Table 6)
├── controls/                                # Tables 7 and 8 and Figure 6 reproduction scripts
│   ├── task1_decoupled_2x2.py               # TRACE 2x2 index/normalization crossed control (Table 7)
│   └── task2_clean_windows.py               # TRACE raw-file-disjoint (Figure 6) & per-window transfer (Table 8)
├── figures/                                 # Plotting data and scripts for Figures 4–9
│   ├── paired/plot_two.py                   # Figure 4 (paired graph scores) & Figure 5 (CADETS equivalence)
│   ├── paired_changes/paired_plots.py        # Table 5 and Figure 6 (pooled test3 and test4)
│   ├── controls/plot.py                     # Figure 7 (TRACE percentile sweep) & Figure 8 (Wget omissions)
│   └── case/plot.py                         # Figure 9 (CADETS investigation)
├── configs/EXPERIMENT_CONFIG.json           # Hyperparameters and benchmark partition configuration
├── licenses/                                # Upstream MIT licenses (MAGIC, RECAL)
├── paper_checks.py                          # End-to-end verification of Tables 4 and 12 and Figure 9
├── verify_integrity.py                      # SHA-256 verification against SHA256SUMS.txt
└── requirements.txt
```

---

## Complete Data & Checkpoints Archive

Download the [experimental code and data archive for v1.0.0](https://github.com/wjm91447-cpu/EDAPT/releases/download/v1.0.0/EDAPT_Code_and_Data.zip). It includes processed graphs, labels, checkpoints, frozen vectors, scores, figure inputs, and an English README. Extract the ZIP, then run `python verify_integrity.py` from its `EDAPT/` directory to verify all 1,386 payload files.

Original upstream benchmarks are publicly available from their respective providers:
- **DARPA Engagement 3 (CADETS, THEIA, TRACE)**: [darpa-i2o/Transparent-Computing](https://github.com/darpa-i2o/Transparent-Computing/blob/master/README-E3.md)
- **StreamSpot**: [Harvard Dataverse (doi:10.7910/DVN/83KYJY)](https://doi.org/10.7910/DVN/83KYJY)
- **UNICORN Wget & pretrained MAGIC weights**: [FDUDSDE/MAGIC](https://github.com/FDUDSDE/MAGIC)

---

## Environment Setup

```bash
conda create -n edapt python=3.10 -y
conda activate edapt
pip install -r requirements.txt
```

- **Training**: tested with Python 3.10, PyTorch 2.3.0+cu121, PyTorch Geometric 2.8.0 (NVIDIA RTX 4060 Ti, 16 GB VRAM).
- **Numerical verification**: tested with `numpy==1.26.4` and `scikit-learn==1.7.2` (use NumPy 1.26.4 for bit-exact `float32` linear quantile replay).
- **Figure plotting**: Matplotlib 3.8.4, NumPy 1.26.4, and Times New Roman for Figures 4–9.

---

## Reproducing Paper Figures & Tables

### 1. Regenerate Empirical Figures (Figures 4–9)

For Table 5 and Figure 6, run `python figures/paired_changes/paired_plots.py EDAPT_Code_and_Data.zip` with the base release ZIP, NumPy, scikit-learn and Matplotlib. For Figures 4, 5, 7, 8 and 9 use the included input CSVs:

```bash
python figures/paired/plot_two.py     # Figures 4 & 5 -> figures/paired/art/
python figures/controls/plot.py       # Figures 7 & 8 -> figures/controls/art/
python figures/case/plot.py           # Figure 9      -> figures/case/art/ (pass --visio on Windows for .vsdx)
```

*(Figures 1–3 are schematic architecture/framework diagrams drawn in Microsoft Visio with native MathType equations.)*

### 2. Reproduce Tables 4–8 and 12 from the Release Archive

After downloading and extracting `EDAPT_Code_and_Data.zip` from **Releases**, run inside `EDAPT/`:

```bash
python verify_integrity.py            # Verify all 1,386 SHA-256 digests
python paper_checks.py                # Verify Table 4, Table 12 (Precision@K), and Figure 9 ranks
python analysis/paired_and_magic.py   # Verify Table 5 (THEIA Std. vs. OAS) & pretrained MAGIC results
python analysis/alert_transitions.py  # Verify Table 6 (THEIA & TRACE class-specific entrants/exits)
python controls/task1_decoupled_2x2.py # Verify Table 7 (TRACE 2x2 index/normalization crossed control)
python controls/task2_clean_windows.py # Verify Figure 6 (TRACE raw-file-disjoint) & Table 8 (window transfer)
python training/diagnostics/wget_reference_bootstrap.py \
  --reference analysis/wget_primary_reference.csv \
  --target analysis/wget_primary_target.csv \
  --out output/wget_primary.json      # Verify Wget 1,000-bootstrap reference sensitivity (Section 5.4)
```

For the Wget teacher–student run, replace both input filename prefixes `wget_primary_` with `wget_teacher_` and write the results to `output/wget_teacher.json`. See the [comparison notes](revision/README.md#interpreting-the-comparisons) for the bootstrap averaging order, CADETS subsets and the equal-size MAGIC control.

The commands above are the entry points for the current manuscript tables. Additional utilities under `diagnostics/` accept the inputs documented in their individual scripts.

### 3. Run Unit Tests

```bash
python -m unittest discover -s code -p "test_*.py"
```

---



## License

This repository is released under the [MIT License](LICENSE). Third-party license notices for upstream components from MAGIC and RECAL are preserved in `licenses/`.
