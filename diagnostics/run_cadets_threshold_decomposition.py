"""Four prespecified operating rules on the same ten frozen CADETS score pairs.

CPU-only; source scores, official inputs, labels and original seals are read-only.
The input and threshold manifest is written before target label values are loaded.
This is a descriptive development replay, not model selection or new training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

PAPER = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = PAPER.parents[1] / "EDAPT_5DATASET_PAPER"
RULES = (
    "A_target_adjusted_log_q98",
    "B_reference_log_q98",
    "C_reference_raw_q98",
    "D_reference_raw_q99",
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def confusion(scores: np.ndarray, labels: np.ndarray, tau: float) -> dict:
    positive, alert = labels == 1, scores >= tau
    tp = int(np.count_nonzero(positive & alert))
    fp = int(np.count_nonzero(~positive & alert))
    fn = int(np.count_nonzero(positive & ~alert))
    tn = int(np.count_nonzero(~positive & ~alert))
    pct = lambda a, b: 100.0 * a / b if b else 0.0
    return dict(units=len(labels), positives=tp + fn, negatives=tn + fp,
                alerts=tp + fp, tp=tp, fp=fp, fn=fn, tn=tn,
                precision_pct=pct(tp, tp + fp), recall_pct=pct(tp, tp + fn),
                f1_pct=pct(2 * tp, 2 * tp + fp + fn),
                fpr_pct=pct(fp, fp + tn), accuracy_pct=pct(tp + tn, len(labels)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=PAPER / "results/cadets_threshold_decomposition_20261024")
    args = parser.parse_args()
    root = args.archive.resolve(strict=True)
    output = args.output.resolve()
    if not output.is_relative_to(PAPER):
        raise ValueError("Output must remain inside this manuscript project")
    output.mkdir(parents=True, exist_ok=True)
    original_files, pending, provenance = {}, [], []

    def add(path: Path, allowed_root: Path = root) -> Path:
        path = path.resolve(strict=True)
        if not path.is_relative_to(allowed_root):
            raise ValueError(f"Input escaped allowed root: {path}")
        original_files[str(path)] = dict(sha256=sha(path), bytes=path.stat().st_size)
        return path

    add(Path(__file__), PAPER)
    previous_path = add(PAPER / "results/archive/REFERENCE_Q99_CONTROL.csv", PAPER)
    with previous_path.open(encoding="utf-8-sig", newline="") as stream:
        previous = {(r["recipe"], int(r["seed"]), r["rule"]): r for r in csv.DictReader(stream)}
    manifest_path = add(root / "data/cadets/MANIFEST.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    label_path = add(root / "data/cadets/labels.npz")
    # Read identity metadata now; defer the array of target label values.
    with np.load(label_path, allow_pickle=False) as archive:
        label_ids = archive["ids"].copy()
    assert len(label_ids) == len(np.unique(label_ids)) == 357173

    for method, recipe in (("Spread-r33-ratio", "C33"), ("Spread-r34-ratio", "C34")):
        for seed in range(5):
            home = root / "results" / method / "cadets" / f"seed{seed}"
            seal_path = add(home / "SCORE_SEAL.json")
            seal = json.loads(seal_path.read_text(encoding="utf-8"))
            assert seal["dataset"] == "cadets" and seal["seed"] == seed
            assert seal["manifest_sha256"] == sha(manifest_path)
            assert seal["reference_quantile"] == .98 and seal["threshold_domain"] == "log"
            assert seal["lambda_shift"] == 1.0
            for name, expected_sha in seal["score_files"].items():
                assert sha(add(home / name)) == expected_sha
            old_path = add(home / "METRICS.json")
            archived_metrics = json.loads(old_path.read_text(encoding="utf-8"))[0]
            with np.load(home / "TARGET_SCORES.npz", allow_pickle=False) as archive:
                ids, scores = archive["ids"].copy(), archive["score"].copy()
            with np.load(home / "REFERENCE_COMPONENTS.npz", allow_pickle=False) as archive:
                reference = archive["score"].copy()
                archived_tau = float(archive["threshold"])
            assert np.array_equal(ids, label_ids)
            assert reference.ndim == scores.ndim == 1
            assert len(reference) == 275269 and len(scores) == 357173
            assert np.isfinite(reference).all() and np.isfinite(scores).all()
            assert (reference >= 0).all() and (scores >= 0).all()
            assert archived_tau == seal["threshold"] == archived_metrics["threshold"]
            log_ref = np.log(np.maximum(reference, 1e-300))
            log_target = np.log(np.maximum(scores, 1e-300))
            log_q98 = float(np.quantile(log_ref, .98, method="linear"))
            shift = float(np.median(log_target) - np.median(log_ref))
            rebuilt_tau = float(np.exp(log_q98 + shift))
            assert np.isclose(rebuilt_tau, archived_tau, rtol=1e-12, atol=0)
            thresholds = [archived_tau, float(np.exp(log_q98)),
                          float(np.quantile(reference, .98, method="linear")),
                          float(np.quantile(reference, .99, method="linear"))]
            entry = dict(recipe=recipe, method=method, seed=seed,
                         reference_count=len(reference), target_count=len(scores),
                         reference_scores_sha256=array_sha(reference), target_scores_sha256=array_sha(scores),
                         target_ids_sha256=array_sha(ids), label_ids_sha256=array_sha(label_ids),
                         source_score_file=str(home / "TARGET_SCORES.npz"),
                         source_reference_file=str(home / "REFERENCE_COMPONENTS.npz"),
                         original_score_seal_verified=True, log_median_shift=shift,
                         cutoffs=[dict(rule=rule, threshold=tau) for rule, tau in zip(RULES, thresholds)])
            provenance.append(entry)
            pending.append((entry, scores, thresholds, archived_metrics))

    payload = dict(protocol="Four fixed-score operating rules; alert iff score >= threshold",
                   formulas=dict(A="exp(Q_linear(log(max(ref,1e-300)),.98)+median(log(max(target,1e-300)))-median(log(max(ref,1e-300))))",
                                 B="exp(Q_linear(log(max(ref,1e-300)),.98))",
                                 C="Q_linear(ref,.98)", D="Q_linear(ref,.99)"),
                   controlled_transitions=dict(A_to_B="remove unlabeled target-median shift; retain log-q98",
                                               B_to_C="change log to raw linear quantile interpolation; retain q98",
                                               C_to_D="change reference quantile .98 to .99; retain raw interpolation"),
                   cutoffs_use_target_labels=False, no_training_or_score_changes=True,
                   full_target_population_preserved=True, original_files=original_files,
                   reference_graphs=manifest["split"]["reference"], runs=provenance)
    seal_hash = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    input_seal = dict(status="thresholds_and_inputs_sealed_before_loading_target_label_values",
                      sealed_at_utc=datetime.now(timezone.utc).isoformat(), sha256=seal_hash, payload=payload)
    write_json(output / "INPUT_AND_THRESHOLD_SEAL.json", input_seal)

    with np.load(label_path, allow_pickle=False) as archive:
        labels = archive["labels"].copy()
    assert np.isin(labels, [0, 1]).all() and int(labels.sum()) == 12846
    rows = []
    for entry, scores, thresholds, archived_metrics in pending:
        ap = 100.0 * average_precision_score(labels, scores)
        auc = 100.0 * roc_auc_score(labels, scores)
        assert abs(ap - archived_metrics["grouped_ap"]) < 1e-8
        assert abs(auc - archived_metrics["auc"]) < 1e-8
        for rule, tau in zip(RULES, thresholds):
            row = dict(recipe=entry["recipe"], method=entry["method"], seed=entry["seed"],
                       rule=rule, threshold=tau, reference_n=275269,
                       log_median_shift=entry["log_median_shift"], grouped_ap_pct=ap, auc_pct=auc,
                       **confusion(scores, labels, tau))
            if rule == RULES[0]:
                for key in ("tp", "fp", "fn", "tn"):
                    assert row[key] == archived_metrics[key]
            if rule in (RULES[0], RULES[-1]):
                old_rule = "declared_target_adjusted_q98" if rule == RULES[0] else "raw_reference_linear_q99"
                old = previous[(entry["recipe"], entry["seed"], old_rule)]
                assert tau == float(old["threshold"])
                for key in ("tp", "fp", "fn", "tn", "alerts"):
                    assert row[key] == int(old[key])
            rows.append(row)
    assert len(rows) == 40
    for path_string, expected in original_files.items():
        assert sha(Path(path_string)) == expected["sha256"], f"Source changed: {path_string}"
    summary_rows = []
    summaries = {}
    for recipe in ("C33", "C34"):
        summaries[recipe] = {}
        for rule in RULES:
            group = [row for row in rows if row["recipe"] == recipe and row["rule"] == rule]
            assert len(group) == 5
            item = dict(recipe=recipe, rule=rule, n=5)
            for key in ("grouped_ap_pct", "auc_pct", "precision_pct", "recall_pct", "f1_pct", "fpr_pct", "alerts", "tp", "fp"):
                values = np.array([row[key] for row in group])
                item[key + "_mean"] = float(values.mean())
                item[key + "_sample_sd"] = float(values.std(ddof=1))
            summary_rows.append(item)
            summaries[recipe][rule] = dict(item, zero_alert_seeds=[row["seed"] for row in group if not row["alerts"]])
    write_csv(output / "CADETS_THRESHOLD_DECOMPOSITION.csv", rows)
    write_csv(output / "CADETS_THRESHOLD_SUMMARY.csv", summary_rows)
    report = dict(status="complete", input_seal_sha256=seal_hash, rows=len(rows),
                  all_original_hashes_unchanged=True, archived_A_and_D_results_reproduced=True,
                  full_targets_and_labels_preserved=True, labels_loaded_after_threshold_seal=True,
                  summaries=summaries, limitation="Descriptive controls on previously observed development targets; no cutoff chosen by target-label optimization.",
                  outputs={name: sha(output / name) for name in ("CADETS_THRESHOLD_DECOMPOSITION.csv", "CADETS_THRESHOLD_SUMMARY.csv")})
    write_json(output / "REPORT.json", report)
    print(json.dumps(dict(rows=len(rows), summaries=summaries, output=str(output)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
