"""Task 2: TRACE clean-window aggregation.

test0/test1 share raw input files with the two fitting graphs and test2 shares
them with the benign reference graph. The clean target windows are test3+test4.
Everything here is recomputed from the frozen per-window score arrays; no model,
index or threshold is refitted.
"""
from pathlib import Path

import csv
import json
import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "output" / "trace"
WORK.mkdir(parents=True, exist_ok=True)

MANIFEST = ROOT / "training/data/trace/MANIFEST.json"
CROSSWINDOW = ROOT / "analysis/trace" / "crosswindow_results.csv" 

VARIANTS = ["EDAPT-full-index", "EDAPT-full-index-cap-control"]
EXCLUDED = ("test0", "test1", "test2")
CLEAN = ("test3", "test4")


def windows():
    mf = json.loads(MANIFEST.read_text(encoding="utf-8"))
    out, cum = [], 0
    for g in mf["graphs"]:
        if not g["tag"].startswith("test"):
            continue
        out.append((g["tag"], cum, cum + int(g["nodes"])))
        cum += int(g["nodes"])
    return out, cum


def counts(score, y, tau):
    a = score >= tau
    tp = int((a & y).sum())
    fp = int((a & ~y).sum())
    fn = int((~a & y).sum())
    tn = int((~a & ~y).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=100.0 * tp / (tp + fp) if tp + fp else 0.0,
                recall=100.0 * tp / (tp + fn) if tp + fn else 0.0,
                f1=200.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) and (tp + fp) else 0.0,
                fpr=100.0 * fp / (fp + tn) if fp + tn else 0.0,
                n=int(len(score)), positives=int(y.sum()))


def main():
    win, total = windows()
    labels_all = np.load(ROOT / "training/data/trace/labels.npz")["labels"].astype(bool)
    assert len(labels_all) == total, (len(labels_all), total)

    rows, ap_rows = [], []
    for variant in VARIANTS:
        for seed in range(5):
            with np.load(ROOT / "analysis/trace" / variant / f"seed{seed}" / "scores.npz") as a:
                ref, tgt = a["reference_score"], a["target_score"]
            taus = {"q99": float(np.quantile(ref, 0.99)), "q99.9": float(np.quantile(ref, 0.999))}
            groups = {tag: (lo, hi) for tag, lo, hi in win}
            groups["test3+test4"] = (groups["test3"][0], groups["test4"][1])
            groups["test0-4"] = (0, total)
            for gname, (lo, hi) in groups.items():
                ys, ts = labels_all[lo:hi], tgt[lo:hi]
                ap = 100.0 * float(average_precision_score(ys, ts)) if ys.sum() else None
                ap_rows.append(dict(variant=variant, seed=seed, group=gname, n=int(hi - lo),
                                    positives=int(ys.sum()), grouped_ap=ap))
                for qname, tau in taus.items():
                    c = counts(ts, ys, tau)
                    rows.append(dict(variant=variant, seed=seed, group=gname,
                                     threshold_rule=qname, threshold=tau, **c))

    # ---- archive-level validation against the earlier q99.9 window replay ----
    val = []
    if CROSSWINDOW.exists():
        with CROSSWINDOW.open(encoding="utf-8-sig") as f:
            old = {(r["method"], int(r["seed"]), r["window"]): r for r in csv.DictReader(f)}
        for r in rows:
            if r["threshold_rule"] != "q99.9" or r["group"] not in [w[0] for w in win]:
                continue
            o = old.get((r["variant"], r["seed"], r["group"]))
            if o:
                val.append(dict(variant=r["variant"], seed=r["seed"], window=r["group"],
                                f1_new=round(r["f1"], 6), f1_archive=float(o["F1"]),
                                tp_equal=int(r["tp"]) == int(o["TP"]),
                                fp_equal=int(r["fp"]) == int(o["FP"])))

    fields = ["variant", "seed", "group", "threshold_rule", "threshold", "n", "positives",
              "tp", "fp", "fn", "tn", "precision", "recall", "f1", "fpr"]
    with (WORK / "task2_clean_window_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in fields})
    with (WORK / "task2_clean_window_ap.csv").open("w", newline="", encoding="utf-8-sig") as f:
        cols = ["variant", "seed", "group", "n", "positives", "grouped_ap"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in ap_rows:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in cols})

    def agg(variant, group, rule):
        sub = [r for r in rows if r["variant"] == variant and r["group"] == group
               and r["threshold_rule"] == rule]
        out = {}
        for k in ("precision", "recall", "f1", "fpr"):
            v = np.array([r[k] for r in sub])
            out[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), per_seed=v.round(6).tolist())
        for k in ("tp", "fp", "fn", "tn"):
            out[k] = dict(mean=float(np.mean([r[k] for r in sub])),
                          per_seed=[r[k] for r in sub])
        subap = [a for a in ap_rows if a["variant"] == variant and a["group"] == group]
        v = np.array([a["grouped_ap"] for a in subap])
        out["grouped_ap"] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)),
                                 per_seed=v.round(6).tolist())
        out["n"] = sub[0]["n"]
        out["positives"] = sub[0]["positives"]
        return out

    summary = {v: {g: {q: agg(v, g, q) for q in ("q99", "q99.9")}
                   for g in ("test3", "test4", "test3+test4", "test0-4")}
               for v in VARIANTS}

    payload = dict(
        scope=("Clean aggregation excludes test0/test1 (raw-file overlap with the two fitting graphs) "
               "and test2 (raw-file overlap with the benign reference graph)."),
        excluded_windows=list(EXCLUDED),
        clean_windows=list(CLEAN),
        threshold_source="per-run benign reference scores, linear quantile",
        ap_definition="sklearn average_precision_score on the concatenated window score array",
        archive_validation_vs_crosswindow_csv=val,
        summary=summary,
    )
    (WORK / "task2_clean_window_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("== clean-window (test3+test4) summary ==")
    for v in VARIANTS:
        for q in ("q99", "q99.9"):
            s = summary[v]["test3+test4"][q]
            print(f"{v:<38} {q:<6} AP={s['grouped_ap']['mean']:.4f}+-{s['grouped_ap']['sd']:.4f} "
                  f"F1={s['f1']['mean']:.4f}+-{s['f1']['sd']:.4f} R={s['recall']['mean']:.4f} "
                  f"TP={s['tp']['mean']:.1f} FP={s['fp']['mean']:.1f}")
    print(f"\nvalidation rows: {len(val)}, mismatches: "
          f"{sum(1 for c in val if not c['tp_equal'] or not c['fp_equal'])}")


if __name__ == "__main__":
    main()
