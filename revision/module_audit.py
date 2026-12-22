"""Recompute the matched ablations and the calibration checks from archived scores."""
from pathlib import Path
import json
import sys
import zipfile

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

from diagnostic_ablation import load_array, read_csv, grouped_contributions
from extended_controls import deletion_counts


def cadets(z):
    labels = load_array(z, "training/data/cadets/labels.npz")
    y, ids = labels["labels"].astype(bool), labels["ids"]
    graph = load_array(z, "training/data/cadets/test0.npz")
    x, (src, dst) = graph["x"], graph["edge_index"]
    np.testing.assert_array_equal(ids, np.arange(len(ids)))
    primary = load_array(z, "runs/EDAPT-distance/cadets/seed0/TARGET_SCORES.npz")
    np.testing.assert_array_equal(ids, primary["ids"])
    v, cnt = np.unique(primary["score"][y], return_counts=True)
    group = (primary["score"] == v[cnt.argmax()]) & y
    anchor = np.flatnonzero(group)[0]
    edge, = np.flatnonzero(dst == anchor)
    features = (x == x[anchor]).all(axis=1)
    selected = (src == src[edge]) & (graph["etype"] == graph["etype"][edge])
    structure = np.bincount(dst[selected], minlength=len(y)) == 1
    structure &= np.bincount(dst, minlength=len(y)) == 1
    structure &= np.bincount(src, minlength=len(y)) == 0
    np.testing.assert_array_equal(features & structure, group)
    emb = load_array(z, "runs/Spread-r34/cadets/seed0/frozen_vectors/test0.npy")
    np.testing.assert_array_equal((emb == emb[anchor]).all(axis=1), group)
    # The archived MAGIC vector follows the same row order as the labels.
    magic_scores = load_array(z, "analysis/magic/anchor_cadets-k10.npz")["scores"].ravel()
    np.testing.assert_array_equal(magic_scores == magic_scores[anchor], group)
    order = np.argsort(-magic_scores, kind="stable")
    precision = np.cumsum(y[order]) / np.arange(1, len(y) + 1)
    magic_ap = dict(grouped_pct=100 * average_precision_score(y, magic_scores),
                    grouped_group_pp=100 * grouped_contributions(magic_scores, y, group)[0],
                    rank_pct=100 * precision[y[order]].mean(),
                    rank_group_pp=100 * precision[group[order]].sum() / y.sum())
    rows = []
    for model in ("EDAPT-distance", "Spread-r34-ratio"):
        for seed in range(5):
            folder = f"runs/{model}/cadets/seed{seed}/"
            record = load_array(z, folder + "TARGET_SCORES.npz")
            np.testing.assert_array_equal(record["ids"], ids)
            score = record["score"]
            np.testing.assert_array_equal(score == score[anchor], group)
            c, rem = grouped_contributions(score, y, group)
            order = np.lexsort((ids, -score))
            p = np.cumsum(y[order]) / np.arange(1, len(y) + 1)
            rank_c = p[group[order]].sum() / y.sum()
            row = dict(model=model, seed=seed, grouped_pp=100*c, rank_pp=100*rank_c,
                       residual_pp=100*rem, standalone_pct=100*average_precision_score(y[~group], score[~group]))
            if model == "EDAPT-distance":
                ref = load_array(z, folder + "REFERENCE_COMPONENTS.npz")["score"]
                low, high = np.quantile(ref, [.99, .999])
                exited = (score >= low) & (score < high)
                vals, sizes = np.unique(score[exited], return_counts=True)
                largest = vals[sizes.argmax()]
                row.update(group_exits=int((exited & group).sum()), largest=int(sizes.max()),
                           positives_in_largest=int((y & (score == largest)).sum()),
                           largest_fraction=float(sizes.max()/len(y)))
            rows.append(row)
    return dict(features=int(features.sum()), structure=int(structure.sum()),
                both=int(group.sum()), magic_k10=magic_ap, runs=rows)


def magic(z, task):
    a = load_array(z, "analysis/magic/anchor_" + task + ".npz")
    y = load_array(z, f"training/data/{task}/labels.npz")["labels"]
    s, r = a["scores"], a["reference"]
    return dict(m=len(r), n=len(y), ap=100*average_precision_score(y, s),
                f1=100*f1_score(y, s >= np.quantile(r, .99)))


def sensitivity(r, s, ids):
    cut = np.quantile(r, .99)
    original = s >= cut
    q = np.quantile(np.stack([np.delete(r, i) for i in range(len(r))]), .99, axis=1)
    flips = (s[None, :] >= q[:, None]) != original
    actual = flips.sum(axis=0)
    np.testing.assert_array_equal(actual, deletion_counts(r, s, .99))
    sensitive = actual > 0
    nearest = np.lexsort((ids, np.abs(s-cut)))[:sensitive.sum()]
    missed = sensitive & ~flips[np.argmax(r)]
    return dict(missed_flip_counts=actual[missed].tolist(), affected=int(sensitive.sum()), nearest_hits=int(sensitive[nearest].sum()),
                max_hits=int(flips[np.argmax(r)].sum()), flips=int(actual.sum()),
                active=int(flips.any(axis=1).sum()), deletions=len(r))


def main(path):
    result = {}
    with zipfile.ZipFile(path) as z:
        result["cadets"] = cadets(z)
        result["fixed_magic"] = {task: magic(z, task) for task in ("wget", "streamspot")}
        rows = []
        for seed in range(5):
            def records(name):
                return [a for a in read_csv(z, "wget_primary_"+name)
                        if a["run_id"] == f"EDAPT-distance_seed{seed}"]
            t = records("target")
            rows.append(sensitivity(np.array([float(a["score"]) for a in records("reference")]),
                                    np.array([float(a["score"]) for a in t]),
                                    np.array([a["target_id"] for a in t])))
        result["ED_Wget"] = rows
    folder = Path(__file__).parent
    for task in ("wget", "streamspot"):
        rows = []
        with np.load(folder / (task+".npz")) as archive:
            for s, y, ids in zip(archive["scores"], archive["labels"], archive["ids"]):
                benign = np.flatnonzero(y == 0)
                ref = benign[:len(benign)//2]
                target = np.setdiff1d(np.arange(len(y)), ref)
                rows.append(sensitivity(s[ref].astype(float), s[target], ids[target]))
        result["MAGIC_"+task] = rows
    assert not any(row["missed_flip_counts"] for row in result["MAGIC_streamspot"])
    assert [row["missed_flip_counts"] for row in result["ED_Wget"]] == [[], [18], [], [], []]
    assert sum(len(row["missed_flip_counts"]) for row in result["MAGIC_wget"]) == 3
    # The nearest-score comparator has an oracle budget equal to the true set size.
    for name, expected in zip(("ED_Wget", "MAGIC_wget", "MAGIC_streamspot"),
                              [(13,10.8,12.8), (4.87,2.78,4.84), (2.16,1.71,2.16)]):
        rows = result[name]
        avg = {k:float(np.mean([a[k] for a in rows])) for k in rows[0] if k != "missed_flip_counts"}
        np.testing.assert_allclose([avg[k] for k in ("affected","nearest_hits","max_hits")], expected)
        print(name, avg)
    print("Fixed partitions:", result["fixed_magic"])
    print(json.dumps(result["cadets"]["runs"][:5], indent=1))
    (folder/"module_audit.json").write_text(json.dumps(result, indent=2,
                                                       allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main(sys.argv[1])
