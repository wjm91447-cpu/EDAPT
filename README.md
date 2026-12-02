# EDAPT: A Diagnostic Framework for Discrepancies Between Ranking and Alerting Performance in Provenance-Based Anomaly Detection

Official codebase, diagnostic scripts, and figure reproduction tools for the paper:

> **EDAPT: A Diagnostic Framework for Discrepancies Between Ranking and Alerting Performance in Provenance-Based Anomaly Detection**  
> Jiaming Wang, Qindong Sun, Wei Teng, and Rong Geng

<p align="center">
  <img src="docs/edapt_diagnostic_framework.png" alt="Overview of the EDAPT diagnostic framework" width="100%">
</p>

---

## Overview

Provenance-based intrusion detection systems (PIDS) can rank attack-related entities or execution graphs near the top while still producing excessive false alerts or missing attacks under thresholds estimated from normal reference data.

**Evaluation and Diagnostic Analysis of Provenance Thresholds (EDAPT)** is a controlled diagnostic framework that compares matched target observations across experimental configurations rather than introducing another black-box detector. It separates:

- **Scoring interventions** (representations and reference membership fixed; scoring factors vary, scores and thresholds recomputed),
- **Calibration interventions** (target and reference scores fixed; reference set or threshold rule varies), and
- **Cross-window threshold transfer** (fitted scorer and numerical threshold frozen across target windows).

Across five public provenance benchmarks (**DARPA E3-CADETS**, **E3-THEIA**, **E3-TRACE**, **StreamSpot**, and **UNICORN Wget**) plus cross-representation checks on pretrained **MAGIC** checkpoints, EDAPT addresses three research questions:

1. **RQ1 — Ranking contribution diagnosis**: exact grouped-AP contribution decomposition and input-equivalence verification (on CADETS, a single tied-score group of 12,788/12,846 positives accounts for nearly all grouped AP).
2. **RQ2 — Alert transition attribution**: class-specific entrant/exit tracking (`|I ∩ N|`, `|O ∩ N|`, `|I ∩ P|`, `|O ∩ P|`), score-tail comparison, and crossed controls (on TRACE, expanding the normal fitting index raises mean grouped AP from 98.33% to 99.95% while increasing mean q99 false alerts 8.7-fold; the same direction persists on the raw-file-disjoint target windows).
3. **RQ3 — Reference calibration stability**: leave-one-out omission, bootstrap resampling, percentile sweeps, and cross-window transfer under fixed scores (on Wget, omitting a single normal reference graph raises mean F1 from 30.88% to 79.13% with unchanged target scores).

---

## Repository Contents

```text
.
├── docs/
│   └── edapt_diagnostic_framework.png       # Framework overview (Figure 1 / Graphical Abstract)
├── code/                                    # Primary EDAPT-distance, matched MAGIC-style, and control pipelines
│   ├── unified.py                           # Primary training & scoring driver
│   ├── evaluate.py                          # Grouped AP, canonical rank AP, ROC-AUC, P@K, confusion metrics
│   ├── full_index_control.py                # TRACE capped vs. full index & normalization crossed controls
│   ├── oas_geometry.py / normal_geometry_oas.py  # OAS covariance whitening readout
│   ├── research_r33.py / research_r34.py    # Teacher-student development configurations
│   ├── spread_ratio_r33.py / r34.py         # Duplicate-weighted local-ratio scoring (CADETS)
│   ├── supplied_magic_encoder.py            # Pretrained MAGIC cross-representation evaluation
│   └── legacy_core/src/                     # E-GAT backbone, relation-aware masking, decoders, metrics
├── diagnostics/                             # Standalone diagnostic & replay scripts
│   ├── run_cadets_ap_attribution.py         # Tied-block grouped-AP decomposition (Eq. 2)
│   ├── run_cadets_threshold_decomposition.py# Sequential threshold-rule controls (Section 5.4)
│   ├── cadets_tie_diagnostics.py            # Input-equivalence and prototype-multiplicity checks
│   ├── wget_reference_bootstrap.py          # Leave-one-out & 1,000-bootstrap sensitivity (Wget)
│   └── score_threshold_distribution_audit.py# Target-negative tail vs. reference threshold audit
├── analysis/                                # Table 4 & Table 5 reproduction scripts
│   ├── paired_and_magic.py                  # Paired THEIA readouts (Table 4) & pretrained MAGIC checks
│   └── alert_transitions.py                 # Class-specific alert entrants & exits (Table 5)
├── controls/                                # Table 6, Table 7 & Table 8 reproduction scripts
│   ├── task1_decoupled_2x2.py               # TRACE 2x2 index/normalization crossed control (Table 6)
│   └── task2_clean_windows.py               # TRACE raw-file-disjoint (Table 7) & per-window transfer (Table 8)
├── figures/                                 # Self-contained plotting data & scripts for Figures 4–8
│   ├── paired/plot_two.py                   # Figure 4 (paired graph scores) & Figure 5 (CADETS equivalence)
│   ├── controls/plot.py                     # Figure 6 (TRACE percentile sweep) & Figure 7 (Wget omissions)
│   └── case/plot.py                         # Figure 8 (CADETS provenance investigation path)
├── configs/EXPERIMENT_CONFIG.json           # Hyperparameters and benchmark partition configuration
├── licenses/                                # Upstream MIT licenses (MAGIC, RECAL)
├── paper_checks.py                          # End-to-end verification of Tables 3 & 9 and Figure 8
├── verify_integrity.py                      # SHA-256 verification against SHA256SUMS.txt
└── requirements.txt
```

---

## Complete Data & Checkpoints Archive

Because the complete experimental archive (processed graphs, labels, trained checkpoints, frozen vectors, and saved scores for all five benchmarks) decompresses to ~7 GB and contains 40 `.npy` vector arrays larger than GitHub's 100 MB per-file limit, the full archive (`EDAPT_Code_and_Data.zip`, ~462 MB, 1,386 SHA-256 verified files) is distributed via **GitHub Releases** (see the **Releases** sidebar on this repository).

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
- **Figure plotting**: Matplotlib + NumPy + Times New Roman.

---

## Reproducing Paper Figures & Tables

### 1. Regenerate Empirical Figures (Figures 4–8, runs immediately from this repo)

All plotting input CSVs are included under `figures/`, so Figures 4–8 can be regenerated directly without downloading the large checkpoint archive:

```bash
python figures/paired/plot_two.py     # Figures 4 & 5 -> figures/paired/art/
python figures/controls/plot.py       # Figures 6 & 7 -> figures/controls/art/
python figures/case/plot.py           # Figure 8      -> figures/case/art/ (pass --visio on Windows for .vsdx)
```

*(Figures 1–3 are schematic architecture/framework diagrams drawn in Microsoft Visio with native MathType equations.)*

### 2. Reproduce Tables 3–9 from the Release Archive

After downloading and extracting `EDAPT_Code_and_Data.zip` from **Releases**, run inside `EDAPT/`:

```bash
python verify_integrity.py            # Verify all 1,386 SHA-256 digests
python paper_checks.py                # Verify Table 3, Table 9 (Precision@K), and Figure 8 ranks
python analysis/paired_and_magic.py   # Verify Table 4 (THEIA Std. vs. OAS) & pretrained MAGIC results
python analysis/alert_transitions.py  # Verify Table 5 (THEIA & TRACE class-specific entrants/exits)
python controls/task1_decoupled_2x2.py# Verify Table 6 (TRACE 2x2 index/normalization crossed control)
python controls/task2_clean_windows.py# Verify Table 7 (TRACE raw-file-disjoint) & Table 8 (window transfer)
python training/diagnostics/wget_reference_bootstrap.py \
  --reference analysis/wget_primary_reference.csv \
  --target analysis/wget_primary_target.csv \
  --out output/wget_primary.json      # Verify Wget 1,000-bootstrap reference sensitivity (Section 5.4)
```

### 3. Run Unit Tests

```bash
python -m unittest discover -s code -p "test_*.py"
```

---

## Citation

If you use EDAPT in your research, please cite:

```bibtex
@article{wang2026edapt,
  title   = {EDAPT: A Diagnostic Framework for Discrepancies Between Ranking and Alerting Performance in Provenance-Based Anomaly Detection},
  author  = {Wang, Jiaming and Sun, Qindong and Teng, Wei and Geng, Rong},
  journal = {Computer Networks},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

## License

This repository is released under the [MIT License](LICENSE). Third-party license notices for upstream components from MAGIC and RECAL are preserved in `licenses/`.
