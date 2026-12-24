"""Rebuild TRACE scores from frozen vectors and test positional pairing (Table 6)."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

DIGEST = "88c8c02bfd6e2a2e819359608da79995e4fd25aa76a39bdd811762ae45379a7d"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def unique_vectors(x):
    """Exact byte equality, retaining the key of every original row."""
    x = np.ascontiguousarray(x)
    check(x.dtype == np.float32 and x.shape[1:] == (64,), "unexpected matrix")
    keys = x.view("V256").ravel()
    _, ix, restore, count = np.unique(keys, return_index=True, return_inverse=True,
                                      return_counts=True)
    return x[ix], restore.ravel(), count


@torch.no_grad()
def rescore(index, queries, device):
    # Each query is scored once per distinct vector. Retain up to ten copies
    # of each fitting vector: no further copies can contribute to a 10-NN mean.
    center = index.mean(0, dtype=np.float64)
    scale = index.std(0, dtype=np.float64)
    scale[scale < 1e-6] = 1
    fit, _, count = unique_vectors(index)
    norm = lambda x: torch.as_tensor((x - center) / scale, dtype=torch.float32, device=device)
    train = norm(np.repeat(fit, np.minimum(count, 10), axis=0))
    values = []
    for query in norm(queries).split(1024):
        best = query.new_empty((len(query), 0))
        for block in train.split(16384):
            distance = torch.cdist(query, block, compute_mode="donot_use_mm_for_euclid_dist")
            best = torch.cat((best, distance), 1).topk(10, largest=False).values
        values.append(best.mean(1).cpu().numpy())
    return np.concatenate(values)


def transitions(a, b, labels):
    enter, leave = ~a & b, a & ~b
    i, o, p, q = [int(np.count_nonzero(x)) for x in
                  (enter & ~labels, leave & ~labels, enter & labels, leave & labels)]
    return dict(negative_in=i, negative_out=o, positive_in=p, positive_out=q,
                hidden=i + o - abs(i - o))


def audit_seed(z, seed, labels, records, device):
    def read(name):
        return np.load(io.BytesIO(z.read("EDAPT/" + name)), allow_pickle=False)

    paths = [p for p in z.namelist() if p.startswith(
        f"EDAPT/vector_project/cache/full_index_vectors/trace/seed{seed}_") and p.endswith("/test0.npy")]
    check(len(paths) == 1, "ambiguous embedding directory")
    vector = lambda tag: read(paths[0][6:-9] + tag + ".npy")
    # Reassemble in (window, local row) order after scoring unique query vectors
    # in byte-sorted order, independent of either saved score sequence.
    groups = {}
    for tag in ["train2"] + [f"test{i}" for i in range(5)]:
        distinct, restore, _ = unique_vectors(vector(tag))
        groups[tag] = (distinct, restore)
    queries = np.concatenate([x for x, _ in groups.values()])
    queries, inverse, _ = unique_vectors(queries)
    print("seed", seed, "distinct queries", len(queries), flush=True)
    decisions, report = {}, {"seed": seed, "distinct_queries": len(queries)}
    for mode in ("capped", "full"):
        fit = (read(f"vector_project/results/EDAPT/trace/seed{seed}/FIT_NEIGHBOR_INDEX.npy")
               if mode == "capped" else np.concatenate([vector("train0"), vector("train1")]))
        check(len(fit) == (50000 if mode == "capped" else 1386365), "index size")
        scores = rescore(fit, queries, device)[inverse]
        del fit
        replay, offset = {}, 0
        for tag, (x, restore) in groups.items():
            replay[tag] = scores[offset:offset + len(x)][restore]
            offset += len(x)
        method = "EDAPT-full-index" + ("-cap-control" if mode == "capped" else "")
        stored = read(f"analysis/trace/{method}/seed{seed}/scores.npz")
        ref = replay["train2"]
        oldref, old = stored["reference_score"], stored["target_score"]
        check(len(old) == len(labels) and len(ref) == len(oldref) == 604670, "population")
        pct = [0.99, 0.999]
        cut = np.quantile(ref.astype(float), pct)
        prev = np.quantile(oldref.astype(float), pct)
        result = dict(reference_max_abs=float(np.max(np.abs(ref - oldref))),
                      replay_thresholds=cut.tolist(), archived_thresholds=prev.tolist(), windows={})
        start = 0
        decisions[mode] = []
        for w in range(5):
            tag = f"test{w}"
            r = records[method, str(seed), tag]
            score = replay[tag]
            stop = start + len(score)
            src, y = old[start:stop], labels[start:stop]
            check(len(score) == int(r["n_nodes"]) and y.sum() == int(r["n_positive"]), "window size")
            check(hashlib.sha256(src.tobytes()).hexdigest() == r["target_score_sha256"], "window digest")
            x, saved = score[:, None] >= cut, src[:, None] >= prev
            check(np.array_equal(saved[:, 0], src >= float(stored["threshold"])), "original q99")
            check(np.array_equal(saved[:, 1], src >= float(r["threshold"])), "original q99.9")
            mismatch = np.count_nonzero(x != saved, axis=0)
            result["windows"][tag] = dict(rows=len(y), max_abs=float(np.max(np.abs(src - score))),
                                          mismatches=mismatch.tolist(),
                                          mask_sha256=hashlib.sha256(np.packbits(x)).hexdigest())
            decisions[mode].append(x[:, 0])
            start = stop
        check(start == len(labels), "window coverage")
        report[mode] = result
        print(mode, result["reference_max_abs"], [(x["max_abs"], x["mismatches"])
              for x in result["windows"].values()], flush=True)
    a, b = [np.concatenate(decisions[key]) for key in ("capped", "full")]
    start = sum(map(len, decisions["full"][:3]))
    report["all"] = transitions(a, b, labels)
    report["test34"] = transitions(a[start:], b[start:], labels[start:])
    # Exchange a persistent false alert and a persistent true negative within
    # test3 in just one arm. Marginal label counts are unchanged.
    sl = slice(start, start + len(decisions["full"][3]))
    i = start + int(np.flatnonzero(a[sl] & b[sl] & ~labels[sl])[0])
    j = start + int(np.flatnonzero(~a[sl] & ~b[sl] & ~labels[sl])[0])
    altered = b.copy()
    altered[i], altered[j] = b[j], b[i]
    change = transitions(a, altered, labels)["hidden"] - report["all"]["hidden"]
    check(change == 2 and np.count_nonzero(b ^ altered) == 2 and b.sum() == altered.sum(), "swap")
    report["negative_control"] = dict(swapped_offsets=[i, j], hidden_change=change)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.archive.open("rb") as f:
        check(hashlib.sha256(f.read()).hexdigest() == DIGEST, "unexpected v1.0.0 archive")
    with zipfile.ZipFile(args.archive) as z:
        lab = np.load(io.BytesIO(z.read("EDAPT/training/data/trace/labels.npz")))
        labels = lab["labels"].astype(bool)
        check(np.array_equal(lab["ids"], np.arange(3288676)), "label offsets")
        records = list(csv.DictReader(io.StringIO(z.read(
            "EDAPT/analysis/trace/crosswindow_results.csv").decode("utf-8-sig"))))
        keyed = {(r["method"], r["seed"], r["window"]): r for r in records}
        check(len(records) == len(keyed) == 50, "window manifest")
        runs = [audit_seed(z, i, labels, keyed, args.device) for i in range(5)]
    out = dict(archive_sha256=DIGEST, torch=str(torch.__version__), numpy=np.__version__,
               device=args.device, percentiles=[99, 99.9], runs=runs)
    for name in ("all", "test34"):
        out[name] = {k: float(np.mean([r[name][k] for r in runs])) for k in runs[0][name]}
        print(name, out[name])
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for r in runs:
        for key in ("capped", "full"):
            for x in r[key]["windows"].values():
                check(x["mismatches"] == [0, 0], "decision mismatch")


if __name__ == "__main__":
    main()
