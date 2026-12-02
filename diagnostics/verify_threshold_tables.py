"""Recompute Tables 14 and 16 diagnostics from the archived score and intervention ZIPs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

import numpy as np


WINDOWS = tuple(f"test{i}" for i in range(5))
QUANTILES = (0.99, 0.999)
COUNTS = ("TP", "FP", "FN", "TN")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(archive, name):
    return list(csv.DictReader(StringIO(archive.read(name).decode("utf-8-sig"))))


def load_score_data(archive, name, hashes):
    blob = archive.read(name)
    require(sha256(blob).hexdigest() == hashes[name], f"Payload SHA256 mismatch: {name}")
    return np.load(BytesIO(blob), allow_pickle=False)


def confusion(scores, labels, threshold):
    alerts = scores >= threshold
    tp = int(np.count_nonzero(alerts & labels))
    fp = int(np.count_nonzero(alerts & ~labels))
    fn = int(labels.sum()) - tp
    tn = len(labels) - tp - fp - fn
    return (tp, fp, fn, tn)


def metrics(counts):
    tp, fp, fn, tn = counts
    positives = tp + fn
    return {
        "precision": 100 * tp / (tp + fp) if tp + fp else 0.0,
        "recall": 100 * tp / positives if positives else None,
        "F1": 200 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
        "FPR": 100 * fp / (fp + tn) if fp + tn else None,
    }


def grouped_ap(scores, labels):
    order = np.argsort(scores, kind="stable")[::-1]
    ordered_scores = scores[order]
    boundaries = np.flatnonzero(np.r_[ordered_scores[:-1] != ordered_scores[1:], True])
    cumulative_tp = np.cumsum(labels[order])[boundaries]
    precision = cumulative_tp / (boundaries + 1)
    group_tp = np.diff(np.r_[0, cumulative_tp])
    return float(100 * np.dot(precision, group_tp) / cumulative_tp[-1])


def verify_row(row, scores, threshold, actual):
    identity = (row["method"], row["seed"], row.get("window", row.get("q")))
    require(sha256(scores.tobytes()).hexdigest() == row["target_score_sha256"],
            f"Target score bytes differ: {identity}")
    require(abs(float(row["threshold"]) - threshold) <= 1e-12,
            f"Reference cutoff differs: {identity}")
    require(tuple(int(row[key]) for key in COUNTS) == actual, f"Counts differ: {identity}")
    observed = metrics(actual)
    for key, value in observed.items():
        if row[key]:
            require(value is not None and abs(float(row[key]) - value) <= 1e-10,
                    f"{key} differs: {identity}")
    return observed


def summarize(records):
    result = {}
    for name in records[0]:
        values = [row[name] for row in records if row[name] is not None]
        result[f"{name}_mean"] = round(mean(values), 8) if values else None
        result[f"{name}_sd"] = round(stdev(values), 8) if len(values) > 1 else None
    return result


def verify(score_bundle, intervention_bundle):
    with ZipFile(intervention_bundle) as archive:
        budgets = read_csv(archive, "reference_budget_20261101/ALL_RESULTS.csv")
        windows = read_csv(archive, "workpoint_sweep_20261102/crosswindow_results.csv")
    budget_rows = {(r["dataset"], r["method"], int(r["seed"]), float(r["q"])): r for r in budgets}
    window_rows = {(r["method"], int(r["seed"]), r["window"]): r for r in windows}
    require(len(budgets) == len(budget_rows) == 40, "Expected 40 unique budget rows")
    require(len(windows) == len(window_rows) == 50, "Expected 50 unique window rows")

    spans = {}
    offset = 0
    for tag in WINDOWS:
        sizes = {int(row["n_nodes"]) for row in windows if row["window"] == tag}
        require(len(sizes) == 1, f"Inconsistent archive window size: {tag}")
        end = offset + sizes.pop()
        spans[tag] = slice(offset, end)
        offset = end

    budget_metrics = defaultdict(list)
    window_metrics = defaultdict(list)
    improved = defaultdict(int)
    positive_counts = {}
    verified_budget_rows = 0
    verified_window_rows = 0
    with ZipFile(score_bundle) as archive:
        hashes = json.loads(archive.read("MANIFEST.json"))["file_sha256"]
        labels_by_dataset = {}
        for dataset in ("theia", "trace"):
            with load_score_data(archive, f"data/{dataset}/labels.npz", hashes) as arrays:
                ids, raw_labels = arrays["ids"], arrays["labels"]
            require(np.array_equal(ids, np.arange(len(ids), dtype=ids.dtype)),
                    f"Expected contiguous converted IDs: {dataset}")
            require(len(ids) == len(raw_labels) and np.isin(raw_labels, [0, 1]).all(),
                    f"Invalid label array: {dataset}")
            labels_by_dataset[dataset] = raw_labels.astype(bool)

        for dataset, method, seed in sorted({key[:3] for key in budget_rows}):
            y = labels_by_dataset[dataset]
            with load_score_data(archive, f"data/{dataset}/{method}/seed{seed}/scores.npz", hashes) as arrays:
                reference, target = arrays["reference_score"], arrays["target_score"]
            require(len(target) == len(y), "Target score and label counts differ")
            computed = {}
            for q in QUANTILES:
                row = budget_rows[dataset, method, seed, q]
                require(len(reference) == int(row["n_reference"]) and len(y) == int(row["n_target"]),
                        f"Population counts differ: {(dataset, method, seed, q)}")
                cutoff = float(np.quantile(reference, q, method="linear"))
                c = confusion(target, y, cutoff)
                computed[q] = verify_row(row, target, cutoff, c)
                budget_metrics[dataset, method, q].append(computed[q])
                verified_budget_rows += 1
            improved[dataset, method] += int(computed[0.999]["F1"] > computed[0.99]["F1"])
            if dataset != "trace":
                continue

            require(len(y) == offset, "Windows do not cover the full TRACE target")
            combined = {}
            for tag, span in spans.items():
                row = window_rows[method, seed, tag]
                ys, ss = y[span], target[span]
                positive_count = int(ys.sum())
                require(positive_count == int(row["n_positive"]), f"Window positive count differs: {tag}")
                positive_counts[tag] = positive_count
                c = confusion(ss, ys, cutoff)
                observed = verify_row(row, ss, cutoff, c)
                if positive_count:
                    local = float(np.quantile(ss[~ys], QUANTILES[-1], method="linear"))
                    observed["grouped_AP"] = grouped_ap(ss, ys)
                    observed["F1_loc"] = metrics(confusion(ss, ys, local))["F1"]
                else:
                    observed["F1"] = observed["grouped_AP"] = observed["F1_loc"] = None
                window_metrics[method, tag].append(observed)
                combined[tag] = c
                verified_window_rows += 1

            for label, tags in [("test0--3", WINDOWS[:4]), ("test0--4", WINDOWS)]:
                counts = tuple(sum(parts) for parts in zip(*(combined[tag] for tag in tags)))
                observed = metrics(counts)
                observed["grouped_AP"] = observed["F1_loc"] = None
                window_metrics[method, label].append(observed)

    require(verified_budget_rows == 40 and verified_window_rows == 50, "Unexpected replay coverage")
    return {
        "passed": True,
        "budget_rows_verified": verified_budget_rows,
        "window_rows_verified": verified_window_rows,
        "units": "percent; sample SD across five checkpoints",
        "table_14": [
            {"dataset": dataset, "condition": method, "quantile": q, "improved": improved[dataset, method],
             **summarize(values)}
            for (dataset, method, q), values in budget_metrics.items()
        ],
        "table_16": [
            {"condition": method, "window": tag,
             "positives": (sum(positive_counts[t] for t in WINDOWS[:4]) if tag == "test0--3"
                           else sum(positive_counts.values()) if tag == "test0--4" else positive_counts[tag]),
             **summarize(values)}
            for (method, tag), values in window_metrics.items()
        ],
        "scope": "Retrospective score-level replay on archived targets. F1_loc uses target labels to set a local cutoff.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score_bundle", type=Path)
    parser.add_argument("intervention_bundle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.score_bundle, args.intervention_bundle)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("passed", "budget_rows_verified", "window_rows_verified")}))


if __name__ == "__main__":
    main()

