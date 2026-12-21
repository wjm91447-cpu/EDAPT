"""Recompute EDAPT controls and timing measurements on frozen scores.

Usage:
    python revision/paper_19p_controls.py <path-to-EDAPT_Code_and_Data.zip>

Writes revision/paper_19p_controls.json beside this script with deterministic seeds,
per-checkpoint / per-split / per-repeat records, and exact Algorithm 1 wall-clock timings.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


REV_DIR = Path(__file__).resolve().parent


def load_npz(zf: zipfile.ZipFile, rel_path: str):
    return np.load(io.BytesIO(zf.read("EDAPT/" + rel_path)), allow_pickle=False)


def read_csv(zf: zipfile.ZipFile, rel_path: str):
    return list(csv.DictReader(io.StringIO(zf.read("EDAPT/" + rel_path).decode("utf-8-sig"))))


def grouped_ap_partition(scores: np.ndarray, y: np.ndarray, subset: np.ndarray):
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=bool)
    subset = np.asarray(subset, dtype=bool)
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y[order]
    sub_sorted = subset[order]
    ends = np.r_[np.flatnonzero(np.diff(s_sorted)), len(order) - 1]
    cum_pos = np.cumsum(y_sorted)[ends]
    prec = cum_pos / (ends + 1)
    steps = np.diff(np.r_[0, cum_pos])
    sub_steps = np.diff(np.r_[0, np.cumsum(sub_sorted)[ends]])
    total_pos = int(y.sum())
    c_sub = float((sub_steps @ prec) / total_pos)
    c_rem = float(((steps - sub_steps) @ prec) / total_pos)
    return 100.0 * c_sub, 100.0 * c_rem, 100.0 * (c_sub + c_rem)


def linear_quantile_sorted(r_sorted: np.ndarray, q: float) -> float:
    m = len(r_sorted)
    h = (m - 1) * q
    j = int(np.floor(h))
    if j >= m - 1:
        return float(r_sorted[-1])
    alpha = h - j
    return float((1.0 - alpha) * r_sorted[j] + alpha * r_sorted[j + 1])


def deletion_sensitivity_exact(ref: np.ndarray, scores: np.ndarray, q: float):
    """Exact Theorem 1 evaluation via O(1) indexed reads on sorted reference scores + one O(n) scan."""
    r = np.sort(np.asarray(ref, dtype=np.float64))
    s = np.asarray(scores, dtype=np.float64)
    m = len(r)
    if m < 2:
        raise ValueError("Require at least two reference scores.")
    tau = linear_quantile_sorted(r, q)
    h = (m - 2) * q
    j = int(np.floor(h))
    alpha = h - j

    def cutoff_deleting(rank0: int) -> float:
        def elem(pos: int) -> float:
            return float(r[pos + (1 if rank0 <= pos else 0)])
        if j < m - 2:
            return (1.0 - alpha) * elem(j) + alpha * elem(j + 1)
        return elem(j)

    tau_minus = cutoff_deleting(m - 1)
    tau_plus = cutoff_deleting(0)
    sq = (s >= tau_minus) & (s < tau_plus)
    base = s >= tau
    # Three deletion classes in 0-based indices: [0..j], {j+1}, [j+2..m-1]
    groups = [(0, j + 1), (j + 1, 1), (m - 1, m - j - 2)]
    d = np.zeros(len(s), dtype=np.int64)
    for rep_idx, weight in groups:
        if weight > 0:
            cut = cutoff_deleting(rep_idx)
            d += weight * ((s >= cut) != base)
    return sq, d, tau, tau_minus, tau_plus


def compute_mtie(scores: np.ndarray, ref: np.ndarray, q0: float = 0.99, q1: float = 0.999):
    t0 = float(np.quantile(ref, q0))
    t1 = float(np.quantile(ref, q1))
    mask = (scores >= t0) & (scores < t1)
    if not np.any(mask):
        return 0.0, 0, t0, t1
    _, cnts = np.unique(scores[mask], return_counts=True)
    mx = int(cnts.max())
    return float(mx / len(scores)), mx, t0, t1


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python revision/paper_19p_controls.py <EDAPT_Code_and_Data.zip>")
    zip_path = Path(sys.argv[1])
    out: dict = {"archive": zip_path.name, "magic_subsample_seed": 42, "magic_subsample_repeats": 20}

    with zipfile.ZipFile(zip_path) as z:
        # 1. CADETS primary vs warmup-selection standalone AP on U \ B + structural layers
        cad_lab = load_npz(z, "training/data/cadets/labels.npz")
        cad_ids, cad_y = cad_lab["ids"], cad_lab["labels"].astype(bool)
        cad_graph = load_npz(z, "training/data/cadets/test0.npz")
        x = cad_graph["x"]
        src, dst = cad_graph["edge_index"]
        et = cad_graph["etype"]
        s0 = load_npz(z, "runs/EDAPT-distance/cadets/seed0/TARGET_SCORES.npz")["score"]
        uvals, ucnts = np.unique(s0[cad_y], return_counts=True)
        block12788 = cad_y & (s0 == uvals[ucnts.argmax()])
        assert int(block12788.sum()) == 12788

        # Layer 1 & Layer 2 structural equivalence checks
        anchor = int(np.flatnonzero(block12788)[0])
        feat_match = np.all(x == x[anchor], axis=1)
        in_deg = np.bincount(dst, minlength=len(x))
        out_deg = np.bincount(src, minlength=len(x))
        # Parent & incoming edge type for nodes with in_deg == 1 and out_deg == 0
        inc_edges_anchor = np.flatnonzero(dst == anchor)
        assert len(inc_edges_anchor) == 1 and out_deg[anchor] == 0
        anchor_parent = int(src[inc_edges_anchor[0]])
        anchor_rel = int(et[inc_edges_anchor[0]])
        one_in_zero_out = (in_deg == 1) & (out_deg == 0)
        parent_arr = np.full(len(x), -1, dtype=np.int64)
        rel_arr = np.full(len(x), -1, dtype=np.int64)
        mask_e = one_in_zero_out[dst]
        parent_arr[dst[mask_e]] = src[mask_e]
        rel_arr[dst[mask_e]] = et[mask_e]
        struct_match = one_in_zero_out & (parent_arr == anchor_parent) & (rel_arr == anchor_rel)
        both_match = feat_match & struct_match
        assert np.array_equal(both_match, block12788)

        cadets_cfg = {}
        rem_mask = ~block12788
        for cfg_name, folder in [
            ("primary_EDAPT_distance", "EDAPT-distance"),
            ("warmup_selection_teacher_student", "Spread-r34-ratio"),
        ]:
            per_seed = []
            for seed in range(5):
                s = load_npz(z, f"runs/{folder}/cadets/seed{seed}/TARGET_SCORES.npz")["score"]
                c_sub, c_rem, ap_tot = grouped_ap_partition(s, cad_y, block12788)
                standalone_rem = 100.0 * float(average_precision_score(cad_y[rem_mask], s[rem_mask]))
                per_seed.append(dict(
                    seed=seed,
                    grouped_sub=c_sub,
                    grouped_rem=c_rem,
                    grouped_tot=ap_tot,
                    normalized_rem_prec=100.0 * (c_rem / (100.0 * 58 / 12846)),
                    standalone_rem_ap=standalone_rem,
                ))
            cadets_cfg[cfg_name] = dict(
                per_seed=per_seed,
                means={k: float(np.mean([r[k] for r in per_seed])) for k in per_seed[0] if k != "seed"},
            )
        out["cadets_equivalence_and_residual"] = dict(
            layer1_feature_count=int(feat_match.sum()),
            layer2_struct_count=int(struct_match.sum()),
            layer1_and_2_count=int(both_match.sum()),
            theoretical_rem_ceiling_pp=float(100.0 * 58 / 12846),
            configs=cadets_cfg,
        )

        # 2. Pretrained CADETS MAGIC (k=10 vs k=200): RQ1 + RQ2 (rank inversion & q99 transitions) + RQ3
        d10 = load_npz(z, "analysis/magic/anchor_cadets-k10.npz")
        d200 = load_npz(z, "analysis/magic/anchor_cadets-k200.npz")
        s10, r10 = d10["scores"].astype(np.float64), d10["reference"].astype(np.float64)
        s200, r200 = d200["scores"].astype(np.float64), d200["reference"].astype(np.float64)
        t10, t200 = float(np.quantile(r10, 0.99)), float(np.quantile(r200, 0.99))
        a10, a200 = s10 >= t10, s200 >= t200
        neg_c = ~cad_y
        u_neg_m = int(np.sum((~a10) & a200 & neg_c))
        v_neg_m = int(np.sum(a10 & (~a200) & neg_c))
        u_pos_m = int(np.sum((~a10) & a200 & cad_y))
        v_pos_m = int(np.sum(a10 & (~a200) & cad_y))
        out["pretrained_cadets_magic"] = dict(
            keys_k10=list(d10.keys()),
            keys_k200=list(d200.keys()),
            alignment_note="Common archived CADETS target row order (arrays store scores and reference without embedded IDs).",
            k10=dict(
                tau99=t10,
                tau90=float(np.quantile(r10, 0.90)),
                block_score=float(s10[block12788][0]),
                grouped_sub=grouped_ap_partition(s10, cad_y, block12788)[0],
                grouped_tot=grouped_ap_partition(s10, cad_y, block12788)[2],
                tp_q99=int(np.sum(a10 & cad_y)),
                fp_q99=int(np.sum(a10 & neg_c)),
                ref_frac_above_pos_max=float(np.mean(r10 > s10[cad_y].max())),
            ),
            k200=dict(
                tau99=t200,
                block_score=float(s200[block12788][0]),
                grouped_sub=grouped_ap_partition(s200, cad_y, block12788)[0],
                grouped_tot=grouped_ap_partition(s200, cad_y, block12788)[2],
                tp_q99=int(np.sum(a200 & cad_y)),
                fp_q99=int(np.sum(a200 & neg_c)),
            ),
            transitions_k10_to_k200_q99=dict(
                neg_entrants=u_neg_m,
                neg_exits=v_neg_m,
                pos_entrants=u_pos_m,
                pos_exits=v_pos_m,
                delta_fp=u_neg_m - v_neg_m,
                delta_tp=u_pos_m - v_pos_m,
                hidden_D_neg=2 * min(u_neg_m, v_neg_m),
            ),
        )

        # 3. THEIA Std vs OAS: ref q99, target neg p95, FPR, and multi-operating-point PIDSMaker comparison
        theia_lab = load_npz(z, "training/data/theia/labels.npz")
        ty = theia_lab["labels"].astype(bool)
        theia_dist = []
        for seed in range(5):
            s_std = load_npz(z, f"runs/EDAPT-U-r34/theia/seed{seed}/TARGET_SCORES.npz")["score"].astype(np.float64)
            r_std = load_npz(z, f"runs/EDAPT-U-r34/theia/seed{seed}/REFERENCE_COMPONENTS.npz")["score"].astype(np.float64)
            s_oas = load_npz(z, f"runs/EDAPT-U-r34-oas/theia/seed{seed}/TARGET_SCORES.npz")["score"].astype(np.float64)
            r_oas = load_npz(z, f"runs/EDAPT-U-r34-oas/theia/seed{seed}/REFERENCE_COMPONENTS.npz")["score"].astype(np.float64)
            q_s, q_o = float(np.quantile(r_std, 0.99)), float(np.quantile(r_oas, 0.99))
            p95_s, p95_o = float(np.quantile(s_std[~ty], 0.95)), float(np.quantile(s_oas[~ty], 0.95))
            fpr_s = 100.0 * float(np.mean(s_std[~ty] >= q_s))
            fpr_o = 100.0 * float(np.mean(s_oas[~ty] >= q_o))
            theia_dist.append(dict(
                seed=seed, ref_q99_std=q_s, ref_q99_oas=q_o,
                neg_p95_std=p95_s, neg_p95_oas=p95_o,
                fpr_std=fpr_s, fpr_oas=fpr_o,
            ))
        out["theia_score_scales"] = dict(
            per_seed=theia_dist,
            means={k: float(np.mean([r[k] for r in theia_dist])) for k in theia_dist[0] if k != "seed"},
        )

        # 4. TRACE raw-file-disjoint (test3, test4, test3-4) turnover and test0-3 AP
        trace_lab = load_npz(z, "training/data/trace/labels.npz")
        trace_y = trace_lab["labels"].astype(bool)
        win_names = ["test0", "test1", "test2", "test3", "test4"]
        offset = 0
        win_slices = {}
        for w in win_names:
            n_w = int(load_npz(z, f"training/data/trace/{w}.npz")["x"].shape[0])
            win_slices[w] = slice(offset, offset + n_w)
            offset += n_w
        assert offset == len(trace_y)
        subsets = {}
        for w in win_names:
            m = np.zeros(len(trace_y), dtype=bool); m[win_slices[w]] = True; subsets[w] = m
        subsets["test3-4"] = subsets["test3"] | subsets["test4"]
        subsets["test0-2"] = subsets["test0"] | subsets["test1"] | subsets["test2"]
        subsets["test0-3"] = subsets["test0"] | subsets["test1"] | subsets["test2"] | subsets["test3"]

        trace_res = {k: [] for k in ["test3", "test4", "test3-4", "test0-2", "test0-3"]}
        for seed in range(5):
            cap = load_npz(z, f"analysis/trace/EDAPT-full-index-cap-control/seed{seed}/scores.npz")
            ful = load_npz(z, f"analysis/trace/EDAPT-full-index/seed{seed}/scores.npz")
            sc, tc = cap["target_score"].astype(np.float64), float(cap["threshold"].item())
            sf, tf = ful["target_score"].astype(np.float64), float(ful["threshold"].item())
            ac, af = sc >= tc, sf >= tf
            for name in trace_res:
                msk = subsets[name]
                ym = trace_y[msk]
                neg = ~ym
                u_n = int(np.sum((~ac[msk]) & af[msk] & neg))
                v_n = int(np.sum(ac[msk] & (~af[msk]) & neg))
                u_p = int(np.sum((~ac[msk]) & af[msk] & ym))
                v_p = int(np.sum(ac[msk] & (~af[msk]) & ym))
                rec = dict(
                    seed=seed, u_neg=u_n, v_neg=v_n, T_neg=u_n + v_n, D_neg=2 * min(u_n, v_n),
                    u_pos=u_p, v_pos=v_p, D_pos=2 * min(u_p, v_p),
                    fp_cap=int(np.sum(ac[msk] & neg)), fp_full=int(np.sum(af[msk] & neg)),
                )
                if name == "test0-3":
                    rec["ap_cap"] = 100.0 * float(average_precision_score(ym, sc[msk]))
                    rec["ap_full"] = 100.0 * float(average_precision_score(ym, sf[msk]))
                trace_res[name].append(rec)
        out["trace_subsets"] = {
            name: dict(
                per_seed=rows,
                means={k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "seed"},
            )
            for name, rows in trace_res.items()
        }

        # 5. Wget EDAPT-distance unified flip-rate bounds vs exact Theorem 1
        wt_rows = read_csv(z, "analysis/wget_primary_target.csv")
        wr_rows = read_csv(z, "analysis/wget_primary_reference.csv")
        w_seeds = []
        for seed in range(5):
            rid = f"EDAPT-distance_seed{seed}"
            ts = np.array([float(r["score"]) for r in wt_rows if r["run_id"] == rid])
            rs = np.array([float(r["score"]) for r in wr_rows if r["run_id"] == rid])
            sq, d_cnt, _, _, _ = deletion_sensitivity_exact(rs, ts, 0.99)
            m = len(rs)
            s_sz = int(sq.sum())
            tot_d = int(d_cnt.sum())
            w_seeds.append(dict(
                seed=seed, m=m, sensitive=s_sz, total_flips=tot_d,
                lower_bound_per_del=s_sz / m, upper_bound_per_del=float(s_sz),
                exact_per_del=tot_d / m, max_d=int(d_cnt.max()),
            ))
        out["wget_edapt_flip_bounds"] = dict(
            per_seed=w_seeds,
            means={k: float(np.mean([r[k] for r in w_seeds])) for k in w_seeds[0] if k != "seed"},
        )

        # 6. Algorithm 1 wall-clock timing benchmark (exact O(1) order-statistic lookup + O(n) scan)
        def bench_alg1(s0_a, r0_a, s1_a, r1_a, y_a, subset_a=None):
            t_ap, t_tr, t_del, t_tot = [], [], [], []
            for _ in range(3):
                t_start = time.perf_counter()
                t0 = time.perf_counter()
                sub = subset_a if subset_a is not None else (y_a & (s0_a == s0_a[y_a].max()))
                grouped_ap_partition(s0_a, y_a, sub)
                dt_ap = time.perf_counter() - t0

                t0 = time.perf_counter()
                tau0 = float(np.quantile(r0_a, 0.99))
                tau1 = float(np.quantile(r1_a, 0.99))
                a0 = s0_a >= tau0
                a1 = s1_a >= tau1
                neg = ~y_a
                u = int(np.sum((~a0) & a1 & neg))
                v = int(np.sum(a0 & (~a1) & neg))
                _ = 2 * min(u, v)
                dt_tr = time.perf_counter() - t0

                t0 = time.perf_counter()
                sq_b, d_b, _, _, _ = deletion_sensitivity_exact(r0_a, s0_a, 0.99)
                dt_del = time.perf_counter() - t0

                dt_tot = time.perf_counter() - t_start
                t_ap.append(dt_ap); t_tr.append(dt_tr); t_del.append(dt_del); t_tot.append(dt_tot)
            return dict(
                n=int(len(s0_a)), m=int(len(r0_a)),
                t_ap_ms=1000.0 * float(np.median(t_ap)),
                t_trans_ms=1000.0 * float(np.median(t_tr)),
                t_del_ms=1000.0 * float(np.median(t_del)),
                t_total_ms=1000.0 * float(np.median(t_tot)),
                sensitive=int(sq_b.sum()),
                total_flips=int(d_b.sum()),
            )

        cap0 = load_npz(z, "analysis/trace/EDAPT-full-index-cap-control/seed0/scores.npz")
        ful0 = load_npz(z, "analysis/trace/EDAPT-full-index/seed0/scores.npz")
        cs0 = load_npz(z, "runs/EDAPT-distance/cadets/seed0/TARGET_SCORES.npz")["score"].astype(np.float64)
        cr0 = load_npz(z, "runs/EDAPT-distance/cadets/seed0/REFERENCE_COMPONENTS.npz")["score"].astype(np.float64)
        ts0 = load_npz(z, "runs/EDAPT-U-r34/theia/seed0/TARGET_SCORES.npz")["score"].astype(np.float64)
        tr0 = load_npz(z, "runs/EDAPT-U-r34/theia/seed0/REFERENCE_COMPONENTS.npz")["score"].astype(np.float64)
        ts1 = load_npz(z, "runs/EDAPT-U-r34-oas/theia/seed0/TARGET_SCORES.npz")["score"].astype(np.float64)
        tr1 = load_npz(z, "runs/EDAPT-U-r34-oas/theia/seed0/REFERENCE_COMPONENTS.npz")["score"].astype(np.float64)
        out["alg1_timings"] = dict(
            TRACE=bench_alg1(
                cap0["target_score"].astype(np.float64), cap0["reference_score"].astype(np.float64),
                ful0["target_score"].astype(np.float64), ful0["reference_score"].astype(np.float64),
                trace_y,
            ),
            CADETS=bench_alg1(cs0, cr0, cs0, cr0, cad_y, block12788),
            THEIA=bench_alg1(ts0, tr0, ts1, tr1, ty),
        )

    # 7. Original MAGIC equal-sample-size control (seed=42, 20 repeats/split) + unified flip-rate bounds
    magic_out = {}
    for task, m_sub in [("wget", 12), ("streamspot", 50)]:
        saved = np.load(REV_DIR / f"{task}.npz")
        rng = np.random.default_rng(42)
        split_rows = []
        for split, (ids, y, s, fit_scores) in enumerate(
            zip(saved["ids"], saved["labels"], saved["scores"], saved["normal"])
        ):
            benign = np.flatnonzero(y == 0)
            pool = benign[: len(benign) // 2]
            target = np.setdiff1d(np.arange(len(ids)), pool)
            r_held = s[pool].astype(np.float64)
            st, yt = s[target].astype(np.float64), y[target].astype(bool)
            assert len(r_held) == m_sub

            tau_fit_full = float(np.quantile(fit_scores, 0.99))
            f1_fit_full = 100.0 * float(f1_score(yt, st >= tau_fit_full, zero_division=0))

            rep_taus, rep_f1s = [], []
            for _ in range(20):
                idx = rng.choice(len(fit_scores), size=m_sub, replace=False)
                t_sub = float(np.quantile(fit_scores[idx], 0.99))
                rep_taus.append(t_sub)
                rep_f1s.append(100.0 * float(f1_score(yt, st >= t_sub, zero_division=0)))

            tau_held = float(np.quantile(r_held, 0.99))
            f1_held = 100.0 * float(f1_score(yt, st >= tau_held, zero_division=0))
            sq, d_cnt, _, _, _ = deletion_sensitivity_exact(r_held, st, 0.99)
            s_sz = int(sq.sum())
            split_rows.append(dict(
                split=split,
                tau_fit_full=tau_fit_full,
                f1_fit_full=f1_fit_full,
                tau_fit_matched_mean=float(np.mean(rep_taus)),
                f1_fit_matched_mean=float(np.mean(rep_f1s)),
                repeat_f1s=[round(v, 4) for v in rep_f1s],
                tau_held=tau_held,
                f1_held=f1_held,
                sensitive=s_sz,
                total_flips=int(d_cnt.sum()),
                lower_bound_per_del=s_sz / m_sub,
                upper_bound_per_del=float(s_sz),
                exact_per_del=float(d_cnt.sum() / m_sub),
            ))
        summary_keys = [k for k in split_rows[0] if k not in ("split", "repeat_f1s")]
        magic_out[task] = dict(
            m_held=m_sub,
            n_splits=len(split_rows),
            means={k: float(np.mean([r[k] for r in split_rows])) for k in summary_keys},
            per_split=split_rows,
        )
    out["magic_equal_size_and_bounds"] = magic_out

    out_path = REV_DIR / "paper_19p_controls.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    # Print concise verified summary
    print("=== THEIA SCORE SCALES ===")
    print(json.dumps(out["theia_score_scales"]["means"], indent=2))
    print("=== PRETRAINED CADETS MAGIC ===")
    print(json.dumps(out["pretrained_cadets_magic"], indent=2))
    print("=== WGET EDAPT FLIP BOUNDS ===")
    print(json.dumps(out["wget_edapt_flip_bounds"]["means"], indent=2))
    print("=== MAGIC EQUAL-SIZE & FLIP BOUNDS ===")
    for t in ("wget", "streamspot"):
        print(t, json.dumps(out["magic_equal_size_and_bounds"][t]["means"], indent=2))
    print("=== ALG 1 TIMINGS ===")
    print(json.dumps(out["alg1_timings"], indent=2))
    print(f"WROTE: {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
