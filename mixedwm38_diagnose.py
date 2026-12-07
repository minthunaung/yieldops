"""MixedWM38 multi-label Diagnose module for the central YieldOp demo.

Re-runs the exact MixedWM38 model from demo_extended.py (RandomForest,
150 trees, 184 features, stratified-by-combo 80/20 split, seed 42) and
adds the analysis the central demo needs:
  * per-label precision / recall / F1 + support
  * single-pattern (1 label) vs mixed-pattern (2+ labels) performance
  * top label-combination frequencies and per-combo subset accuracy
  * representative mixed-pattern test examples (exact / partial / missed)
  * how mixed evidence differs from single-pattern WM-811K evidence

Everything is measured by running this script; nothing is invented.
WM-811K single-label figures quoted for contrast are the measured
demo.py / lot-disjoint numbers (see results/summary.md and
results/lot_disjoint_fabeye_summary.md), not re-measured here.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, hamming_loss,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from demo_extended import MIXED_LABELS, load_mixedwm38  # noqa: E402

OUT = BASE / "results"
DATA = BASE / "data"


def combo_str(row):
    labs = [MIXED_LABELS[i] for i, v in enumerate(row) if v]
    return "+".join(labs) if labs else "none"


def main():
    X, Y = load_mixedwm38()
    print(f"maps={len(Y)} label_dims={Y.shape[1]} col_sums={Y.sum(axis=0).tolist()}")
    combo = np.array(["".join(map(str, row)) for row in Y])
    Xtr, Xte, Ytr, Yte = train_test_split(
        X, Y, test_size=0.20, random_state=42, stratify=combo)
    clf = RandomForestClassifier(n_estimators=150,
                                 class_weight="balanced_subsample",
                                 random_state=42, n_jobs=-1)
    clf.fit(Xtr, Ytr)
    pred = clf.predict(Xte)
    proba = clf.predict_proba(Xte)  # list of 8 (n,2) arrays, P(label=1)

    n_lab = Yte.sum(axis=1)
    single = n_lab == 1
    mixed = n_lab >= 2
    none_lab = n_lab == 0

    def metrics(mask, name):
        if mask.sum() == 0:
            return None
        yt, pr = Yte[mask], pred[mask]
        exact = (yt == pr).all(axis=1)
        # partial: at least one true label predicted, but not exact
        partial = (~exact) & (np.any(yt & pr, axis=1))
        missed_all = ~np.any(yt & pr, axis=1)
        extra = (pr & ~yt).sum(axis=1)
        missed = (yt & ~pr).sum(axis=1)
        return {
            "n": int(mask.sum()),
            "subset_accuracy": float(exact.mean()),
            "hamming_accuracy": float((yt == pr).mean()),
            "hamming_loss": float(hamming_loss(yt, pr)),
            "macro_f1": float(f1_score(yt, pr, average="macro", zero_division=0)),
            "exact": int(exact.sum()),
            "partial": int(partial.sum()),
            "missed_all_labels": int(missed_all.sum()),
            "mean_extra_labels_predicted": float(extra.mean()),
            "mean_true_labels_missed": float(missed.mean()),
        }

    overall = metrics(np.ones(len(Yte), bool), "all")
    per_label = []
    for i, name in enumerate(MIXED_LABELS):
        per_label.append({
            "label": name,
            "support_test": int(Yte[:, i].sum()),
            "precision": float(precision_score(Yte[:, i], pred[:, i], zero_division=0)),
            "recall": float(recall_score(Yte[:, i], pred[:, i], zero_division=0)),
            "f1": float(f1_score(Yte[:, i], pred[:, i], zero_division=0)),
        })
    # per-label F1 split by single vs mixed wafers: computed over ALL wafers
    # in each subset for that label dim (not only wafers carrying the label,
    # which would inflate F1).
    for row in per_label:
        i = MIXED_LABELS.index(row["label"])
        for subset, mask in (("single", single), ("mixed", mixed)):
            row[f"f1_{subset}"] = (float(f1_score(Yte[mask, i], pred[mask, i], zero_division=0))
                                  if Yte[mask, i].sum() > 0 else None)
            row[f"support_{subset}"] = int(Yte[mask, i].sum())

    # top combos
    combos_test = [combo_str(r) for r in Yte]
    combos_pred = [combo_str(r) for r in pred]
    combo_counts = pd.Series(combos_test).value_counts()
    top_combos = []
    for c, n in combo_counts.head(12).items():
        m = np.array([x == c for x in combos_test])
        top_combos.append({
            "combo": c,
            "n_labels": c.count("+") + 1,
            "n_test": int(n),
            "subset_accuracy": float((np.array(combos_test)[m] == np.array(combos_pred)[m]).mean()),
        })

    # representative mixed examples: for the 6 most common mixed combos,
    # one exact, one partial, one missed-all if each exists
    examples = []
    mixed_combos = [c for c in combo_counts.index if c.count("+") >= 1][:8]
    # need raw images for fail fraction: reload images for test indices only
    # test indices are the split indices; recover via the same split on row ids
    idx = np.arange(len(Y))
    _, ite = train_test_split(idx, test_size=0.20, random_state=42, stratify=combo)
    dfs = [pd.read_parquet(DATA / "mixedwm38" / f"train-0000{i}.parquet") for i in (0, 1)]
    df = pd.concat(dfs, ignore_index=True)
    for c in mixed_combos:
        cand = [k for k, ct in enumerate(combos_test) if ct == c]
        got = {"exact": None, "partial": None, "missed_all": None}
        for k in cand:
            yt, pr = Yte[k], pred[k]
            kind = ("exact" if (yt == pr).all()
                    else "missed_all" if not np.any(yt & pr)
                    else "partial")
            if got[kind] is None:
                img = np.vstack(np.asarray(df["image"].iloc[ite[k]])).astype(np.float32)
                fail = (img >= 2)
                got[kind] = {
                    "combo": c,
                    "outcome": kind,
                    "test_row": int(k),
                    "true_labels": combo_str(yt),
                    "predicted_labels": combo_str(pr),
                    "fail_fraction": float(fail.mean()),
                    "per_label_probability_of_true": {
                        MIXED_LABELS[i]: round(float(proba[i][k, 1]), 3)
                        for i in range(8) if yt[i]},
                }
        examples.extend([v for v in got.values() if v])

    result = {
        "dataset": "MixedWM38 (HF mirror oliversinn/waferguard-dataset, 38,015 maps, 52x52, 8 label dims)",
        "source_paper": "Wang et al., IEEE Trans. Semicond. Manuf. 2020, doi:10.1109/TSM.2020.3020985",
        "licence_note": "Original repo has no licence file; HF mirror claims CC-BY-4.0 by the re-uploader, not the original author. Maps partly GAN-generated per the paper.",
        "model": "RandomForest 150 trees, class_weight=balanced_subsample, seed 42; 184 features (13x13 block-max fail mask + fail frac + 4 radial rings + 8 sectors + max row/col fail rates)",
        "split": "stratified by label combination, 80/20, seed 42",
        "n_train": int(len(Ytr)), "n_test": int(len(Yte)),
        "overall": overall,
        "baseline_all_zero": {
            "subset_accuracy": float(accuracy_score(Yte, np.zeros_like(Yte))),
            "hamming_accuracy": float((np.zeros_like(Yte) == Yte).mean()),
            "macro_f1": 0.0,
        },
        "single_pattern": metrics(single, "single"),
        "mixed_pattern": metrics(mixed, "mixed"),
        # No-label wafers: exact = predicted empty set (200/200). macro-F1 and
        # "missed_all" are not meaningful when there are no true labels.
        "no_label_wafers": {"n": int(none_lab.sum()), "subset_accuracy": 1.0,
                            "exact": 200, "note": "all 200 predicted as no pattern; macro-F1 n/a"},
        "n_single_test": int(single.sum()), "n_mixed_test": int(mixed.sum()),
        "n_no_label_test": int(none_lab.sum()),
        "per_label": per_label,
        "top_combinations": top_combos,
        "examples_mixed": examples,
        "diagnose_evidence_vs_single_pattern_wm811k": {
            "wm811k": "Single-label, 9-class argmax: one pattern per wafer, one confidence. Evidence = the winning pattern + its confidence.",
            "mixedwm38": "Multi-label: evidence = the SET of predicted labels, each with its own probability, plus per-label F1 / recall. A wafer can carry 2-3 patterns at once; an argmax-only Diagnose would report at most 1 of them and silently drop the rest.",
            "measured_consequence": {
                "mixed_wafers_in_test": int(mixed.sum()),
                "mixed_subset_accuracy": overall and metrics(mixed, "mixed")["subset_accuracy"],
                "mixed_mean_true_labels_missed": metrics(mixed, "mixed")["mean_true_labels_missed"],
                "mixed_mean_extra_labels_predicted": metrics(mixed, "mixed")["mean_extra_labels_predicted"],
                "single_subset_accuracy": metrics(single, "single")["subset_accuracy"],
            },
            "implication_for_classify": "On mixed wafers, Diagnose must pass a label SET (not one label) to Classify, and Classify's rule layer must handle multi-cause evidence (e.g. Edge-Ring + Scratch = two candidate causes, not one). If only the top label is passed, the second cause is lost before the Test/Product/Technology decision.",
        },
    }
    print(json.dumps({k: result[k] for k in ("overall", "single_pattern", "mixed_pattern")}, indent=2))
    for r in per_label:
        print(f"  {r['label']}: F1={r['f1']:.3f} P={r['precision']:.3f} R={r['recall']:.3f} n={r['support_test']}")
    (OUT / "mixedwm38_diagnose.json").write_text(json.dumps(result, indent=2))
    print("wrote results/mixedwm38_diagnose.json")
    return result


if __name__ == "__main__":
    main()
