"""Verify reported changes before rounding. Read-only, run on the v1.0.0 ZIP."""
import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from sklearn.metrics import average_precision_score


HERE = Path(__file__).resolve().parent


def report(name):
    return json.loads((HERE / (name + ".json")).read_text(encoding="utf-8"))


def expect(label, value, displayed):
    places = len(displayed.partition(".")[2])
    actual = format(value, f".{places}f")
    if actual != displayed:
        raise ValueError(f"{label}: expected {displayed}, got {actual} from {value!r}")


def read(z, path):
    return np.load(io.BytesIO(z.read("EDAPT/" + path)), allow_pickle=False)


def f1(y, alert):
    return 200.0 * np.count_nonzero(y & alert) / (y.sum() + alert.sum())


def trace(z):
    labels = read(z, "training/data/trace/labels.npz")["labels"].astype(bool)
    offset = sum(int(read(z, f"training/data/trace/test{i}.npz")["num_nodes"].item())
                 for i in range(3))
    y = labels[offset:]
    if (len(y), y.sum()) != (1297626, 68081):
        raise ValueError("Unexpected test3 and test4 population")
    records = []
    for seed in range(5):
        paired = []
        for suffix in ("-cap-control", ""):
            root = f"analysis/trace/EDAPT-full-index{suffix}/seed{seed}"
            saved = read(z, root + "/scores.npz")
            alerts = saved["target_score"] >= float(saved["threshold"])
            a = alerts[offset:]
            paired.append((f1(y, a), np.sum(a & ~y), np.sum(alerts & ~labels)))
        records.append(paired)
    capped, full = np.asarray(records).transpose(1, 2, 0)
    drop = (capped[0] - full[0]).mean()
    expect("TRACE capped F1", capped[0].mean(), "85.48")
    expect("TRACE full F1", full[0].mean(), "75.87")
    expect("TRACE mean paired F1 drop", drop, "9.60")
    expect("TRACE FP ratio, test3-4", full[1].mean() / capped[1].mean(), "1.89")
    expect("TRACE FP ratio, test0-4", full[2].mean() / capped[2].mean(), "8.7")
    print(f"TRACE test3-4 F1 drop: {drop:.10f} pp -> {drop:.2f} pp")


def theia(z):
    y = read(z, "training/data/theia/labels.npz")["labels"].astype(bool)
    expected = [("0.26", "-27.96"), ("15.27", "-0.45"), ("0.52", "6.33"),
                ("28.82", "-9.60"), ("0.33", "-6.29")]
    for seed, (ap_delta, f1_delta) in enumerate(expected):
        pair = []
        for model in ("EDAPT-U-r34", "EDAPT-U-r34-oas"):
            root = f"runs/{model}/theia/seed{seed}/"
            s = read(z, root + "TARGET_SCORES.npz")["score"]
            t = float(read(z, root + "REFERENCE_COMPONENTS.npz")["threshold"])
            pair.append((100 * average_precision_score(y, s), f1(y, s >= t)))
        ap, f = np.subtract(pair[1], pair[0])
        expect(f"THEIA {seed} AP", ap, ap_delta)
        expect(f"THEIA {seed} F1", f, f1_delta)


def wget(z):
    pairs = []
    for i in range(5):
        pair = []
        for method in ("EDAPT-distance", "MAGIC-style-matched"):
            raw = json.loads(z.read(f"EDAPT/runs/{method}/wget/seed{i}/METRICS.json"))
            item = next(row for row in raw if row["protocol"] == "reference_q99")
            pair.append([item["grouped_ap"], item["f1"]])
        pairs.append(np.subtract(pair[1], pair[0]))
    ap, f = np.mean(pairs, axis=0)
    expect("Wget AP gap", -ap, "0.58")
    expect("Wget F1 gap", f, "43.58")


def diagnostic_changes():
    controls = report("paper_19p_controls")
    configs = controls["cadets_equivalence_and_residual"]["configs"]
    baseline = configs["primary_EDAPT_distance"]["per_seed"]
    changed = configs["warmup_selection_teacher_student"]["per_seed"]
    for key, shown in [("grouped_tot", "67.01"), ("grouped_sub", "67.04"), ("grouped_rem", "-0.03")]:
        a, b = [{row["seed"]: row[key] for row in runs} for runs in (baseline, changed)]
        if set(a) != set(range(5)) or a.keys() != b.keys():
            raise ValueError("CADETS pairing")
        expect("CADETS " + key, np.mean([b[i] - a[i] for i in a]), shown)
    diag = report("diagnostics")["means"]
    expect("CADETS AP convention", diag["rank"]["grouped"] - diag["rank"]["canonical"], "10.02")
    splits = controls["magic_equal_size_and_bounds"]["wget"]["per_split"]
    expect("MAGIC Wget matched vs held out",
           np.mean([x["f1_fit_matched_mean"] - x["f1_held"] for x in splits]), "1.47")
    counts = report("trace_order")["test34"]
    expect("TRACE concealed share", 100 * counts["hidden"] /
           (counts["negative_in"] + counts["negative_out"]), "35.85")
    expect("THEIA concealed share", 100 * diag["theia"]["hidden"] / diag["theia"]["changed"], "7.46")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    with zipfile.ZipFile(p.parse_args().archive) as source:
        trace(source)
        theia(source)
        wget(source)
    diagnostic_changes()
    print("Verified paired changes and ratios before display rounding.")
