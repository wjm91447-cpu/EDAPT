"""Compute class-specific alert entrants, exits, and net changes (Table 6)."""
from pathlib import Path
import numpy as np


def transitions(a0: np.ndarray, a1: np.ndarray, y: np.ndarray):
    neg = y == 0
    pos = y == 1
    in_n = int(np.sum((~a0) & a1 & neg))
    out_n = int(np.sum(a0 & (~a1) & neg))
    in_p = int(np.sum((~a0) & a1 & pos))
    out_p = int(np.sum(a0 & (~a1) & pos))
    return in_n, out_n, in_p, out_p, in_n - out_n, in_p - out_p


def summarize(name: str, rows):
    arr = np.asarray(rows, dtype=np.float64)
    m = arr.mean(axis=0)
    print(
        f"{name:40s} | in_N={m[0]:9.1f} | out_N={m[1]:9.1f} | "
        f"in_P={m[2]:5.1f} | out_P={m[3]:5.1f} | dFP={m[4]:+10.1f} | dTP={m[5]:+6.1f}"
    )


def main():
    root = Path(__file__).resolve().parents[1]

    # 1. THEIA: Std. (EDAPT-U-r34) -> OAS (EDAPT-U-r34-oas) at reference q99
    lb_th = np.load(root / "training/data/theia/labels.npz")
    y_th, id_th = lb_th["labels"], lb_th["ids"]
    theia_rows = []
    for s in range(5):
        t0 = np.load(root / f"runs/EDAPT-U-r34/theia/seed{s}/TARGET_SCORES.npz")
        r0 = np.load(root / f"runs/EDAPT-U-r34/theia/seed{s}/REFERENCE_COMPONENTS.npz")
        t1 = np.load(root / f"runs/EDAPT-U-r34-oas/theia/seed{s}/TARGET_SCORES.npz")
        r1 = np.load(root / f"runs/EDAPT-U-r34-oas/theia/seed{s}/REFERENCE_COMPONENTS.npz")
        assert np.array_equal(t0["ids"], id_th) and np.array_equal(t1["ids"], id_th)
        a0 = t0["score"] >= float(r0["threshold"])
        a1 = t1["score"] >= float(r1["threshold"])
        theia_rows.append(transitions(a0, a1, y_th))

    # 2. TRACE: Capped -> Full (q99) and Full q99 -> q99.9 (fixed scores)
    lb_tr = np.load(root / "training/data/trace/labels.npz")
    y_tr = lb_tr["labels"]
    tr_idx_rows, tr_pct_rows = [], []
    for s in range(5):
        cap = np.load(root / f"analysis/trace/EDAPT-full-index-cap-control/seed{s}/scores.npz")
        full = np.load(root / f"analysis/trace/EDAPT-full-index/seed{s}/scores.npz")
        a_cap = cap["target_score"] >= float(cap["threshold"])
        a_full99 = full["target_score"] >= float(full["threshold"])
        tau999 = float(np.quantile(full["reference_score"], 0.999, method="linear"))
        a_full999 = full["target_score"] >= tau999
        tr_idx_rows.append(transitions(a_cap, a_full99, y_tr))
        tr_pct_rows.append(transitions(a_full99, a_full999, y_tr))

    summarize("THEIA: Std. -> OAS (q99)", theia_rows)
    summarize("TRACE: Capped -> Full (q99)", tr_idx_rows)
    summarize("TRACE: Full q99 -> q99.9 (fixed scores)", tr_pct_rows)


if __name__ == "__main__":
    main()
