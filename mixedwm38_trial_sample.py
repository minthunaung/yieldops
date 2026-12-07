"""Build a REAL trial dataset for the MixedWM38 multi-label arm of the
YieldOps demo, in the same style as the CNN trial (cnn_test_trial_cases.json).

Re-runs the EXACT split/model from mixedwm38_diagnose.py (RandomForest,
150 trees, class_weight=balanced_subsample, stratified-by-combo 80/20,
seed 42) and samples real test wafers — no new split, no new model, no
synthetic data. Sample: 144 cases, balanced across single-pattern (36) vs
mixed-pattern (102) vs no-label (6) wafers, spread across label
combinations by round-robin within each (group, outcome) bucket, and
across outcomes (exact / partial / missed_all).

Per case: case_id, wafer_id (original MixedWM38 row index 0..38014),
test_row, true/predicted label sets, per-label probabilities in
MIXED_LABELS order, exact/partial/missed status, missed/extra label
counts, fail_fraction, and map13 (13x13 fail-count downsample of the
52x52 map for display, same 4x4 blocks as the model's features).

CPU only. Run: .venv/bin/python mixedwm38_trial_sample.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, hamming_loss
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from demo_extended import MIXED_LABELS, load_mixedwm38  # noqa: E402

OUT = BASE / "results"
DATA = BASE / "data"
RNG = np.random.default_rng(123)

# (group, outcome) -> quota. Totals: single 36, mixed 102, no-label 6 = 144.
QUOTAS = {
    ("single", "exact"): 26,
    ("single", "partial"): 4,
    ("single", "missed_all"): 6,
    ("mixed", "exact"): 56,
    ("mixed", "partial"): 42,
    ("mixed", "missed_all"): 4,
    ("none", "exact"): 6,
}


def combo_str(row):
    labs = [MIXED_LABELS[i] for i, v in enumerate(row) if v]
    return "+".join(labs) if labs else "none"


def outcome_of(yt, pr):
    if (yt == pr).all():
        return "exact"
    if not np.any(yt & pr):
        return "missed_all"
    return "partial"


def round_robin_sample(cands_by_combo, quota, rng):
    """Take up to `quota` candidates, cycling through combos so the sample
    spreads across label combinations instead of following combo size."""
    combos = sorted(cands_by_combo)
    pools = {c: list(rng.permutation(cands_by_combo[c])) for c in combos}
    picked, i = [], 0
    while len(picked) < quota and any(pools.values()):
        c = combos[i % len(combos)]
        if pools[c]:
            picked.append(pools[c].pop())
        i += 1
    return picked


def main():
    X, Y = load_mixedwm38()
    print(f"maps={len(Y)} label_dims={Y.shape[1]}")
    combo = np.array(["".join(map(str, row)) for row in Y])
    Xtr, Xte, Ytr, Yte = train_test_split(
        X, Y, test_size=0.20, random_state=42, stratify=combo)
    idx = np.arange(len(Y))
    _, ite = train_test_split(idx, test_size=0.20, random_state=42,
                               stratify=combo)
    print(f"train={len(Ytr)} test={len(Yte)}")
    clf = RandomForestClassifier(n_estimators=150,
                                 class_weight="balanced_subsample",
                                 random_state=42, n_jobs=-1)
    clf.fit(Xtr, Ytr)
    pred = clf.predict(Xte)
    proba = clf.predict_proba(Xte)  # list of 8 (n,2) arrays, P(label=1)
    # sanity: reproduce the headline full-run numbers from the diagnose file
    full = json.loads((OUT / "mixedwm38_diagnose.json").read_text())
    assert len(Yte) == full["n_test"] == 7603
    assert abs(float((Yte == pred).all(axis=1).mean())
               - full["overall"]["subset_accuracy"]) < 1e-9
    assert abs(float(f1_score(Yte, pred, average="macro", zero_division=0))
               - full["overall"]["macro_f1"]) < 1e-9
    print("full-test reproduction OK: subset_acc=%.4f macro_f1=%.4f"
          % (full["overall"]["subset_accuracy"], full["overall"]["macro_f1"]))

    n_lab = Yte.sum(axis=1)
    combos_test = [combo_str(r) for r in Yte]
    # bucket test rows by (group, outcome), then by combo
    buckets = defaultdict(lambda: defaultdict(list))
    for k in range(len(Yte)):
        grp = "none" if n_lab[k] == 0 else ("single" if n_lab[k] == 1 else "mixed")
        buckets[(grp, outcome_of(Yte[k], pred[k]))][combos_test[k]].append(k)
    for key, q in QUOTAS.items():
        avail = sum(len(v) for v in buckets[key].values())
        print(f"bucket {key}: quota={q} available={avail} "
              f"combos={len(buckets[key])}")

    picked = []
    for key, quota in QUOTAS.items():
        got = round_robin_sample(buckets[key], quota, RNG)
        print(f"  picked {len(got)} for {key}")
        picked.extend(got)
    picked = list(RNG.permutation(picked))
    print(f"sample n={len(picked)}")

    # images for the sampled wafers only (fail fraction + 13x13 display map)
    dfs = [pd.read_parquet(DATA / "mixedwm38" / f"train-0000{i}.parquet")
           for i in (0, 1)]
    df = pd.concat(dfs, ignore_index=True)

    cases = []
    for j, k in enumerate(picked):
        yt, pr = Yte[k], pred[k]
        orig = int(ite[k])
        img = np.vstack(np.asarray(df["image"].iloc[orig])).astype(np.float32)
        fail = (img >= 2)
        # 13x13 fail-count downsample: 4x4 blocks of the 52x52 map, 0..16
        map13 = fail.reshape(13, 4, 13, 4).sum(axis=(1, 3)).astype(int).tolist()
        probs = [round(float(proba[i][k, 1]), 4) for i in range(8)]
        missed = [MIXED_LABELS[i] for i in range(8) if yt[i] and not pr[i]]
        extra = [MIXED_LABELS[i] for i in range(8) if pr[i] and not yt[i]]
        grp = "none" if n_lab[k] == 0 else ("single" if n_lab[k] == 1 else "mixed")
        cases.append({
            "case_id": f"C{j + 1:03d}",
            "wafer_id": orig,
            "test_row": int(k),
            "group": grp,
            "combo": combos_test[k],
            "true_labels": [MIXED_LABELS[i] for i in range(8) if yt[i]],
            "true_binary": [int(v) for v in yt],
            "predicted_labels": [MIXED_LABELS[i] for i in range(8) if pr[i]],
            "predicted_binary": [int(v) for v in pr],
            "per_label_prob": probs,
            "status": outcome_of(yt, pr),
            "n_true_labels_missed": len(missed),
            "missed_labels": missed,
            "n_extra_predicted": len(extra),
            "extra_labels": extra,
            "fail_fraction": round(float(fail.mean()), 4),
            "map13": map13,
        })

    # ---- sample metrics (measured on the sample only) ----
    Ys = np.array([c["true_binary"] for c in cases])
    Ps = np.array([c["predicted_binary"] for c in cases])
    exact = (Ys == Ps).all(axis=1)
    sample_metrics = {
        "n": len(cases),
        "n_single": sum(c["group"] == "single" for c in cases),
        "n_mixed": sum(c["group"] == "mixed" for c in cases),
        "n_no_label": sum(c["group"] == "none" for c in cases),
        "n_exact": int(exact.sum()),
        "n_partial": sum(c["status"] == "partial" for c in cases),
        "n_missed_all": sum(c["status"] == "missed_all" for c in cases),
        "subset_accuracy": float(exact.mean()),
        "hamming_accuracy": float((Ys == Ps).mean()),
        "hamming_loss": float(hamming_loss(Ys, Ps)),
        "macro_f1": float(f1_score(Ys, Ps, average="macro", zero_division=0)),
        "mean_true_labels_missed": float(
            np.mean([c["n_true_labels_missed"] for c in cases])),
        "mean_extra_predicted": float(
            np.mean([c["n_extra_predicted"] for c in cases])),
        "per_label_support_sample": {
            lab: int(Ys[:, i].sum()) for i, lab in enumerate(MIXED_LABELS)},
        "per_label_f1_sample": {
            lab: float(f1_score(Ys[:, i], Ps[:, i], zero_division=0))
            for i, lab in enumerate(MIXED_LABELS)},
        "combos_covered": len({c["combo"] for c in cases}),
    }
    print(json.dumps(sample_metrics, indent=2))

    meta = {
        "source": "MixedWM38 (HF mirror oliversinn/waferguard-dataset, "
                  "38,015 maps, 52x52, 8 label dims; Wang et al., IEEE TSM 2020)",
        "model": "RandomForest 150 trees, class_weight=balanced_subsample, "
                 "seed 42; 184 features (13x13 block-max fail mask + fail "
                 "frac + 4 radial rings + 8 sectors + max row/col fail rates) "
                 "— EXACT model/split from mixedwm38_diagnose.py",
        "label_order": MIXED_LABELS,
        "split": "stratified by label combination, 80/20, seed 42; "
                 "train 30,412 / test 7,603; sample drawn from that test set "
                 "(seed 123, round-robin across combos within each "
                 "(group, outcome) bucket)",
        "sample_n": len(cases),
        "sample_metrics": sample_metrics,
        "full_run_reference": {
            "subset_accuracy": full["overall"]["subset_accuracy"],
            "hamming_accuracy": full["overall"]["hamming_accuracy"],
            "macro_f1": full["overall"]["macro_f1"],
            "n_test": full["n_test"],
            "note": "Full-run numbers are the model's measured performance. "
                    "Sample metrics are biased by the balanced sample "
                    "(mixed 102/144 vs 79% of test; single 36/144 vs 18%; "
                    "rare combos over-represented). Quote the full-run "
                    "0.620 / 0.931 / 0.894 as headline, not the sample.",
        },
        "map13_note": "map13 is a 13x13 downsample of the 52x52 wafer map: "
                      "each cell = fail count (value>=2) in its 4x4 block, "
                      "0..16. Values in original map: 0=background, 1=pass, "
                      "2=fail. Draw as SVG: 0 = background, >0 = fail "
                      "shading scaled by value/16. Display only — do not "
                      "reconstruct the full 52x52 from this.",
        "note": "True labels are the MixedWM38 wafer-map patterns only. "
                "No Test/Product/Technology ground truth exists for these "
                "wafers; do not present a pattern prediction as a bucket label.",
    }
    out = {"meta": meta, "cases": cases}
    path = OUT / "mixedwm38_trial_cases.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
    return out


if __name__ == "__main__":
    main()
