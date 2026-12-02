"""Task 1: decoupled 2x2 re-scoring for TRACE.

Grid: {capped index, full index} x {capped normalisation moments, full normalisation moments}.

All inputs are frozen archive artifacts; no model is trained or re-run.
The scoring kernel replicates code/trace_full_index_control.py exactly:
per-feature standardisation fitted on the chosen index set, duplicate-weighted
exact kNN with k=10, reference q99 threshold, target scores -> grouped AP.
"""
from pathlib import Path
import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"

import argparse
import csv
import hashlib
import json
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score

PROJECT = Path(os.environ.get("EDAPT_VECTOR_PROJECT", Path(__file__).resolve().parents[1] / "vector_project"))
ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "output" / "trace"
WORK.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / "controls" / "crossed_scores"



def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def embedding_dir(seed):
    ds = sorted((PROJECT / "cache" / "full_index_vectors" / "trace").glob(f"seed{seed}_*"))
    if len(ds) != 1:
        raise SystemExit(f"expected one embedding dir for seed {seed}, got {ds}")
    return ds[0]


def load_group(d, tags):
    return np.concatenate([np.load(d / f"{t}.npy") for t in tags], axis=0)


def unique_rows(index):
    """Sorted unique rows plus multiplicities (raw vectors, before normalisation)."""
    return np.unique(index, axis=0, return_counts=True)


def moments(index):
    center = index.mean(0, dtype=np.float64)
    scale = index.std(0, dtype=np.float64)
    scale[scale < 1e-6] = 1.0
    return center, scale


@torch.no_grad()
def weighted_knn(index, counts, query, k, device, query_block=1024, index_block=16384):
    if np.any(counts <= 0):
        raise ValueError("multiplicity must be positive")
    if k > int(counts.sum()) or k < 1:
        raise ValueError("invalid logical neighbour count")
    normal = torch.as_tensor(index, device=device, dtype=torch.float32)
    weights = torch.as_tensor(counts, device=device, dtype=torch.int64)
    out = []
    for start in range(0, len(query), query_block):
        q = torch.as_tensor(query[start:start + query_block], device=device, dtype=torch.float32)
        best = q.new_empty((len(q), 0))
        ident = torch.empty((len(q), 0), dtype=torch.int64, device=device)
        for offset in range(0, len(normal), index_block):
            dist = torch.cdist(q, normal[offset:offset + index_block],
                               compute_mode="donot_use_mm_for_euclid_dist")
            value, which = dist.topk(min(k, dist.shape[1]), largest=False, sorted=True)
            joined = torch.cat((best, value), 1)
            joined_id = torch.cat((ident, which + offset), 1)
            best, order = joined.topk(min(k, joined.shape[1]), largest=False, sorted=True)
            ident = torch.gather(joined_id, 1, order)
        w = weights[ident]
        before = torch.cumsum(w, 1) - w
        used = torch.minimum(w, torch.clamp(k - before, min=0))
        if not torch.all(used.sum(1) == k):
            raise ValueError("lost duplicate multiplicity")
        out.append(((best * used).sum(1) / k).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def metrics(score, ref, y):
    tau = float(np.quantile(ref, 0.99))
    alarm = score >= tau
    tp = int((alarm & y).sum())
    fp = int((alarm & ~y).sum())
    fn = int((~alarm & y).sum())
    tn = int((~alarm & ~y).sum())
    return dict(
        threshold=tau,
        grouped_ap=100.0 * float(average_precision_score(y, score)),
        precision=100.0 * tp / (tp + fp) if tp + fp else 0.0,
        recall=100.0 * tp / (tp + fn) if tp + fn else 0.0,
        f1=200.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) and (tp + fp) else 0.0,
        fpr=100.0 * fp / (fp + tn) if fp + tn else 0.0,
        tp=tp, fp=fp, fn=fn, tn=tn,
    )


def run_seed(seed, reuse=True):
    src = PROJECT / "results" / "EDAPT" / "trace" / f"seed{seed}"
    cells = [(i, n) for i in ("capped", "full") for n in ("capped", "full")]
    todo = [(i, n) for i, n in cells
            if not (reuse and (CACHE / f"seed{seed}_index-{i}_norm-{n}.npz").exists())]
    if not todo:
        print(f"seed{seed}: all cells cached", flush=True)
        fit = ref_raw = test_raw = capped_raw = None
        sets = {}
    else:
        d = embedding_dir(seed)
        fit = load_group(d, ["train0", "train1"])
        ref_raw = load_group(d, ["train2"])
        test_raw = load_group(d, ["test0", "test1", "test2", "test3", "test4"])
        capped_raw = np.load(src / "FIT_NEIGHBOR_INDEX.npy")
        if capped_raw.shape != (50000, 64):
            raise ValueError(f"unexpected capped index shape {capped_raw.shape}")
        sets = {"capped": capped_raw, "full": fit}

    uniq = {name: unique_rows(raw) for name, raw in sets.items()}
    mom = {name: moments(raw) for name, raw in sets.items()}

    labels = np.load(ROOT / "training/data/trace/labels.npz")["labels"].astype(bool)
    if len(labels) != 3288676:
        raise ValueError("label population mismatch")

    rows = []
    for index_name, norm_name in cells:
        cell = f"index-{index_name}_norm-{norm_name}"
        cache_file = CACHE / f"seed{seed}_{cell}.npz"
        t0 = time.time()
        if (index_name, norm_name) in todo:
            center, scale = mom[norm_name]
            idx = ((uniq[index_name][0] - center) / scale).astype(np.float32)
            counts = uniq[index_name][1]
            q_ref = ((ref_raw - center) / scale).astype(np.float32)
            q_test = ((test_raw - center) / scale).astype(np.float32)
            ref = weighted_knn(idx, counts, q_ref, 10, "cuda")
            tgt = weighted_knn(idx, counts, q_test, 10, "cuda")
            np.savez_compressed(cache_file, reference=ref, target=tgt)
            unique_vectors, dup_sum, index_rows, index_bytes = (
                int(len(idx)), int(counts.sum()), int(len(sets[index_name])),
                int(sets[index_name].nbytes))
        else:
            with np.load(cache_file) as a:
                ref, tgt = a["reference"], a["target"]
            index_rows = int(len(sets[index_name])) if sets else (
                50000 if index_name == "capped" else 1386365)
            unique_vectors = 0 if not sets else int(len(uniq[index_name][0]))
            dup_sum = index_rows
            index_bytes = 0 if not sets else int(sets[index_name].nbytes)
        m = metrics(tgt, ref, labels)
        m.update(seed=seed, cell=cell, index=index_name, norm=norm_name,
                 index_rows=index_rows, unique_vectors=unique_vectors,
                 duplicate_weight_sum=dup_sum, index_bytes=index_bytes,
                 seconds=round(time.time() - t0, 1))
        rows.append(m)
        print(f"seed{seed} {cell:<28} AP={m['grouped_ap']:.4f} F1={m['f1']:.4f} "
              f"TP={m['tp']} FP={m['fp']} took {m['seconds']}s", flush=True)
    return rows


def validate(rows):
    """Compare the two archived corners with the frozen score bundles."""
    report = []
    for row in rows:
        if (row["index"], row["norm"]) not in (("capped", "capped"), ("full", "full")):
            continue
        variant = "EDAPT-full-index-cap-control" if row["index"] == "capped" else "EDAPT-full-index"
        f = ROOT / "analysis/trace" / variant / f"seed{row['seed']}" / "scores.npz"
        with np.load(f) as a:
            ref_saved, tgt_saved = a["reference_score"], a["target_score"]
        saved = np.load(CACHE / f"seed{row['seed']}_{row['cell']}.npz")
        report.append(dict(
            seed=row["seed"], cell=row["cell"], reference_archive=str(f.relative_to(ROOT)),
            reference_archive_bytes=int(f.stat().st_size),
            max_abs_diff_reference=float(np.max(np.abs(saved["reference"] - ref_saved))),
            max_abs_diff_target=float(np.max(np.abs(saved["target"] - tgt_saved))),
        ))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="task1_decoupled_2x2_results.csv")
    global CACHE
    ap.add_argument("--from-vectors", action="store_true")
    args = ap.parse_args()
    if args.from_vectors:
        CACHE = WORK / "vector_scores"
    CACHE.mkdir(parents=True, exist_ok=True)

    if not all((CACHE / f"seed{s}_index-{i}_norm-{n}.npz").is_file() for s in args.seeds for i in ("full","capped") for n in ("full","capped")) and not torch.cuda.is_available():
        raise SystemExit("CUDA not available; the replicate kernel requires a GPU")
    torch.set_num_threads(6)

    rows = []
    for seed in args.seeds:
        rows.extend(run_seed(seed))

    checks = validate(rows)
    fields = ["seed", "cell", "index", "norm", "index_rows", "unique_vectors",
              "duplicate_weight_sum", "index_bytes", "threshold", "grouped_ap",
              "precision", "recall", "f1", "fpr", "tp", "fp", "fn", "tn", "seconds"]
    with (WORK / args.out).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for cell in sorted({r["cell"] for r in rows}):
        sub = [r for r in rows if r["cell"] == cell]
        summary[cell] = {
            k: dict(mean=float(np.mean([r[k] for r in sub])),
                    sd=float(np.std([r[k] for r in sub], ddof=1)) if len(sub) > 1 else 0.0)
            for k in ("grouped_ap", "f1", "recall", "fpr", "tp", "fp", "threshold")
        }
        summary[cell]["per_seed"] = {r["seed"]: dict(grouped_ap=r["grouped_ap"], f1=r["f1"],
                                                    recall=r["recall"], tp=r["tp"], fp=r["fp"])
                                     for r in sub}

    payload = dict(
        script_sha256=sha(Path(__file__)),
        cells=sorted(summary),
        seeds=args.seeds,
        kernel="exact duplicate-weighted kNN, k=10, per-feature standardisation from the chosen index, reference q99",
        validation=checks,
        summary=summary,
    )
    (WORK / "task1_decoupled_2x2_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n== 2x2 means ==")
    for cell, s in summary.items():
        print(f"{cell:<28} AP={s['grouped_ap']['mean']:.4f} F1={s['f1']['mean']:.4f} "
              f"TP={s['tp']['mean']:.1f} FP={s['fp']['mean']:.1f}")
    print("\n== validation vs archived scores ==")
    for c in checks:
        print(c)


if __name__ == "__main__":
    main()
