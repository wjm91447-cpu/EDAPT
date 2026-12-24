"""Check TRACE graph row -> frozen embedding correspondence from sealed checkpoints."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import sys
import zipfile

import numpy as np
import torch

from verify_trace_order import DIGEST, check

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from unified import make_graph, RECALModel


@torch.inference_mode()
def audit(z, device):
    base = "EDAPT/training/data/trace/"
    meta = json.loads(z.read(base + "MANIFEST.json"))
    manifest = {g["tag"]: g for g in meta["graphs"]}
    results = []
    models = []
    for seed in range(5):
        prefix = f"EDAPT/runs/EDAPT/trace/seed{seed}/"
        raw = z.read(prefix + "checkpoint.pt")
        sha = hashlib.sha256(raw).hexdigest()
        check(sha == json.loads(z.read(prefix + "FROZEN_TRAINING.json"))["checkpoint_sha256"], "checkpoint")
        state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        net = RECALModel(meta["feature_dim"], meta["relations"], state["config"])
        net.load_state_dict(state["model"])
        models.append(net.eval().to(device))
        results.append({"seed": seed, "checkpoint_sha256": sha, "windows": {}})
    for tag in meta["split"]["test"]:
        raw = z.read(base + tag + ".npz")
        check(hashlib.sha256(raw).hexdigest() == manifest[tag]["sha256"], "graph digest")
        with np.load(io.BytesIO(raw)) as g:
            graph = make_graph(tag, g["x"], g["edge_index"], g["etype"], g["ntype"],
                               meta["relations"]).to(torch.device(device))
        for seed, model in enumerate(models):
            emb = model.embed(graph).float().cpu().numpy()
            key = results[seed]["checkpoint_sha256"][:12]
            name = f"EDAPT/vector_project/cache/full_index_vectors/trace/seed{seed}_{key}/{tag}.npy"
            ref = np.load(io.BytesIO(z.read(name)))
            check(emb.shape == ref.shape == (manifest[tag]["nodes"], 64), "dimensions")
            err = np.max(np.abs(emb - ref), axis=1)
            check(np.isfinite(err).all(), "nonfinite embedding")
            record = {"rows": len(err), "max_abs": float(err.max()),
                      "identical_rows": int(np.count_nonzero(err == 0)),
                      "rows_over_1e-4": int(np.count_nonzero(err > 1e-4))}
            print(tag, seed, record, flush=True)
            results[seed]["windows"][tag] = record
            del ref, emb
        del graph
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(6)
    check(hashlib.sha256(args.archive.read_bytes()).hexdigest() == DIGEST, "archive")
    with zipfile.ZipFile(args.archive) as z:
        runs = audit(z, args.device)
    args.out.write_text(json.dumps(dict(archive_sha256=DIGEST, device=args.device,
                                        torch=str(torch.__version__), runs=runs), indent=2) + "\n",
                        encoding="utf-8")
    check(not any(row["rows_over_1e-4"] for r in runs for row in r["windows"].values()),
          "embedding discrepancy above absolute tolerance")
