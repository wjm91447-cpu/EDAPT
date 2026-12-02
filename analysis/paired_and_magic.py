"""Evaluate THEIA paired readouts and the independent MAGIC encoder."""
from pathlib import Path
import csv
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

root = Path(__file__).resolve().parents[1]


def metrics(y, score, reference):
    cutoff = np.quantile(reference.astype(np.float64), .99)
    alert = score >= cutoff
    tp = np.count_nonzero(alert & y)
    fp = np.count_nonzero(alert & ~y)
    precision, recall, _ = precision_recall_curve(y, score)
    total = precision + recall
    f1 = np.divide(200 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    return np.array([100 * average_precision_score(y, score),
                     200 * tp / (int(y.sum()) + tp + fp), fp, max(f1)])


def main():
    with np.load(root / "training/data/theia/labels.npz") as labels:
        y, ids = labels["labels"].astype(bool), labels["ids"]
    paired = []
    for model in ("EDAPT-U-r34", "EDAPT-U-r34-oas"):
        values = []
        for seed in range(5):
            run = root / "runs" / model / "theia" / f"seed{seed}"
            with np.load(run / "TARGET_SCORES.npz") as target, np.load(run / "REFERENCE_COMPONENTS.npz") as ref:
                np.testing.assert_array_equal(target["ids"], ids)
                values.append(metrics(y, target["score"], ref["score"]))
        paired.append(np.array(values))
    delta = (paired[1] - paired[0]).mean(axis=0)
    np.testing.assert_allclose(delta[:2], [9.04, -7.59], atol=.01)
    print(f"THEIA OAS minus standardized kNN: AP {delta[0]:+.2f} pp, q99 F1 {delta[1]:+.2f} pp")
    directory = root / "analysis/magic"
    with (directory / "AUTHOR_CHECKPOINT_ANCHOR.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = row["dataset"]
            ds = name.split("-")[0]
            with np.load(root / "training/data" / ds / "labels.npz") as labels, np.load(directory / f"anchor_{name}.npz") as data:
                vals = metrics(labels["labels"].astype(bool), data["scores"], data["reference"])
            expected = [float(row[k]) for k in ("AP", "q99_F1", "FP", "retrospective_max_F1")]
            np.testing.assert_allclose(vals, expected, atol=.00001)
            print(f"{name}: AP {vals[0]:.2f}%, q99 F1 {vals[1]:.2f}%")

if __name__ == "__main__":
    main()
