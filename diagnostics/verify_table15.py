"""Recompute Table 15 from the included complete saved scalar scores."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev
import argparse
import csv
import json
import math

import numpy as np

ROOT = Path(__file__).resolve().parent
COUNTS = ("TP", "FP", "FN", "TN")


def check(condition, context):
    if not condition:
        raise ValueError(context)


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def select_keys(records, names):
    indexed = {tuple(row[name] for name in names): row for row in records}
    check(len(indexed) == len(records), f"Duplicate records for {names}")
    return indexed


def compare(expected, actual, context):
    for name, value in actual.items():
        if isinstance(value, bool):
            matches = str(value) == expected[name]
        elif isinstance(value, int):
            matches = int(expected[name]) == value
        else:
            matches = math.isclose(float(expected[name]), value, abs_tol=1e-10, rel_tol=1e-12)
        check(matches, f"{context} {name}: expected {expected[name]}, got {value}")


def ranking(scores, labels):
    order = np.argsort(scores, kind="stable")[::-1]
    descending = scores[order]
    ends = np.flatnonzero(np.r_[descending[:-1] != descending[1:], True])
    tp = np.cumsum(labels[order])[ends]
    fp = ends + 1 - tp
    group_tp = np.diff(np.r_[0, tp])
    ap = np.dot(group_tp, tp / (ends + 1)) / tp[-1]
    max_f1 = np.max(2 * tp / (ends + 1 + tp[-1]))
    auc = np.dot(np.diff(np.r_[0, fp]), tp + np.r_[0, tp[:-1]]) / (2 * tp[-1] * fp[-1])
    return 100 * float(ap), 100 * float(auc), 100 * float(max_f1)


def decision(scores, reference, labels, q):
    threshold = float(np.quantile(reference, q, method="linear"))
    alarms = scores >= threshold
    tp = int(np.count_nonzero(alarms & labels))
    fp = int(np.count_nonzero(alarms & ~labels))
    fn = int(labels.sum()) - tp
    tn = len(labels) - tp - fp - fn
    return dict(TP=tp, FP=fp, FN=fn, TN=tn,
                F1=200 * tp / (2 * tp + fp + fn),
                precision=100 * tp / (tp + fp) if tp + fp else 0.0,
                recall=100 * tp / (tp + fn),
                FPR=100 * fp / (fp + tn), threshold=threshold)


def load_scores(path, labels):
    with np.load(path, allow_pickle=False) as source:
        scores, reference = source["scores"], source["reference"]
    check(scores.shape == labels.shape and reference.ndim == 1 and len(reference) > 0, path.name)
    check(np.isfinite(scores).all() and np.isfinite(reference).all(), path.name)
    return scores, reference


def replay():
    inputs = json.loads((ROOT / "SHA256.json").read_text(encoding="utf-8"))
    for name, digest in inputs.items():
        check(sha256((ROOT / name).read_bytes()).hexdigest() == digest, f"SHA256 mismatch: {name}")
    protocol = json.loads((ROOT / "PROTOCOL.json").read_text(encoding="utf-8"))
    warning_rule = json.loads((ROOT / "ATOM_GUARD_PROTOCOL.json").read_text(encoding="utf-8"))
    conditions = select_keys(rows("ALL_CROSS_CONFIGURATION_RESULTS.csv"), ("dataset", "model", "seed", "q"))
    unsupported = select_keys(rows("UNSUPPORTED_CASES.csv"), ("dataset", "model", "seed"))
    guard_rows = select_keys(rows("ATOM_GUARD_RESULTS.csv"), ("dataset", "model", "seed"))
    stats = defaultdict(list)
    for dataset in ("cadets", "theia", "trace", "streamspot", "wget"):
        labels = np.load(ROOT / "scores" / f"{dataset}_labels.npy", allow_pickle=False)
        for model in protocol["sources"]:
            for seed in range(5):
                key = (dataset, model, str(seed))
                scores, reference = load_scores(ROOT / "scores" / f"{dataset}_{model}_{seed}.npz", labels)
                ap, _, _ = ranking(scores, labels)
                decisions = []
                for q in protocol["quantiles"]:
                    if q == 0.999 and len(reference) < protocol["minimum_reference_n_for_q999"]:
                        compare(unsupported.pop(key), {"n_reference": len(reference)}, key)
                        continue
                    metrics = decision(scores, reference, labels, q)
                    context = key + (str(q),)
                    compare(conditions.pop(context), dict(units=len(labels), n_reference=len(reference),
                                                         AP=ap, **metrics), context)
                    decisions.append(metrics)
                if len(decisions) == 2:
                    base, strict = decisions
                    crossed = scores[(scores >= base["threshold"]) & (scores < strict["threshold"])]
                    atom = int(np.unique(crossed, return_counts=True)[1].max()) if len(crossed) else 0
                    frac = atom / len(scores)
                    flag = frac >= warning_rule["maximum_crossed_atom_fraction"]
                    selected = base if flag else strict
                    compare(guard_rows.pop(key), dict(n_target=len(scores), crossed_units=len(crossed),
                                                      largest_crossed_atom=atom, crossed_atom_fraction=frac,
                                                      review_flag=flag, chosen_q=0.99 if flag else 0.999,
                                                      baseline_F1=base["F1"], unguarded_F1=strict["F1"],
                                                      guarded_F1=selected["F1"], guarded_recall=selected["recall"],
                                                      guarded_FPR=selected["FPR"]), key)
                    stats[(dataset, model)].append((base["F1"], strict["F1"], selected["F1"], flag))
    check(not conditions and not unsupported and not guard_rows, "Unmatched condition records")
    panel_a = []
    for (dataset, model), values in stats.items():
        base, strict, guarded, flags = zip(*values)
        panel_a.append(dict(dataset=dataset, model=model, checkpoints=len(values), q99_mean=mean(base),
                            q99_sd=stdev(base), q999_mean=mean(strict), q999_sd=stdev(strict),
                            guard_mean=mean(guarded), guard_sd=stdev(guarded), flags=sum(flags)))
    panel_b = []
    anchors = select_keys(rows("AUTHOR_CHECKPOINT_ANCHOR.csv"), ("dataset",))
    for name in ("streamspot", "wget", "cadets-k10", "cadets-k200"):
        dataset = name.split("-")[0]
        labels = np.load(ROOT / "scores" / f"{dataset}_labels.npy", allow_pickle=False)
        scores, reference = load_scores(ROOT / "scores" / f"anchor_{name}.npz", labels)
        ap, auc, max_f1 = ranking(scores, labels)
        thresholded = decision(scores, reference, labels, 0.99)
        values = dict(units=len(labels), positives=int(labels.sum()), reference_n=len(reference),
                      AP=ap, AUC=auc, retrospective_max_F1=max_f1,
                      q99_F1=thresholded["F1"], q99=thresholded["threshold"],
                      **{key: thresholded[key] for key in COUNTS})
        compare(anchors.pop((name,)), values, name)
        panel_b.append(dict(dataset=name, **values))
    check(not anchors, "Unmatched anchor records")
    return dict(verified=True, condition_rows=80, unsupported_rows=20, warning_rows=30, anchor_rows=4,
                panel_a=panel_a, panel_b=panel_b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("table15_replay.json"))
    args = parser.parse_args()
    result = replay()
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Matched 80 threshold rows, 20 unsupported cases, 30 warning rows, and 4 author-weight anchors.")
