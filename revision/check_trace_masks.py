"""CPU verification of all archived TRACE decision-mask digests and Table 6."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(archive, report):
    check(hashlib.sha256(archive.read_bytes()).hexdigest() == report["archive_sha256"], "archive")
    totals = {"all": [], "test34": []}
    with zipfile.ZipFile(archive) as z:
        def load(path):
            return np.load(io.BytesIO(z.read("EDAPT/" + path)), allow_pickle=False)

        y = load("training/data/trace/labels.npz")["labels"].astype(bool)
        sizes = [int(load(f"training/data/trace/test{w}.npz")["num_nodes"].item()) for w in range(5)]
        check(sum(sizes) == len(y) == 3288676, "graph boundaries")
        check([r["seed"] for r in report["runs"]] == list(range(5)), "checkpoints")
        for r in report["runs"]:
            seed = r["seed"]
            masks = []
            for name, suffix in [("capped", "-cap-control"), ("full", "")]:
                stored = load(f"analysis/trace/EDAPT-full-index{suffix}/seed{seed}/scores.npz")
                cut = np.quantile(stored["reference_score"].astype(float), [0.99, 0.999])
                score = stored["target_score"]
                check(score.shape == y.shape, "length")
                start = 0
                for w, size in enumerate(sizes):
                    item = r[name]["windows"][f"test{w}"]
                    x = score[start:start + size, None] >= cut
                    check(size == item["rows"], "graph size")
                    check(hashlib.sha256(np.packbits(x)).hexdigest() == item["mask_sha256"],
                          f"decision digest: {seed} {name} {w}")
                    start += size
                masks.append(score >= cut[0])
            for part, start in [("all", 0), ("test34", sum(sizes[:3]))]:
                a, b = [m[start:] for m in masks]
                n = ~y[start:]
                counts = [int((d & c).sum()) for c in (n, ~n) for d in (~a & b, a & ~b)]
                counts.append(2 * min(counts[:2]))
                fields = ("negative_in", "negative_out", "positive_in", "positive_out", "hidden")
                check(dict(zip(fields, counts)) == r[part], "turnover")
                totals[part].append(counts)
    for part, expected in [("all", [292240.2, 13170.4, 2.8, 3.4, 26340.8]),
                           ("test34", [26318.4, 5747.0, 1.8, 2.6, 11494.0])]:
        check(np.mean(totals[part], axis=0).tolist() == expected, "Table 6 " + part)
    print("50 window masks (q99 and q99.9), 65,773,520 decisions and Table 6 verified.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--report", type=Path, default=Path(__file__).with_name("trace_order.json"))
    args = p.parse_args()
    verify(args.archive, json.loads(args.report.read_text(encoding="utf-8")))
