"""MixedWM38 per-label threshold tuning (CPU only, local).

Method (chosen: held-out validation split of TRAIN, never test):
  1. Exact v1 pipeline: load_mixedwm38() -> 184 features, stratified-by-combo
     80/20 split, seed 42 (train 30,412 / test 7,603).
  2. Split TRAIN further 85/15, stratified by combo, seed 43
     (sub-train 25,850 / validation 4,562). Train a RandomForest
     (150 trees, class_weight=balanced_subsample, seed 42) on sub-train only.
  3. Grid-search per-label thresholds 0.30-0.70 step 0.05 on VALIDATION
     probabilities, maximising that label's F1 (thresholds are independent
     per label, so this also maximises validation macro-F1).
     Tie-break: highest F1, then threshold closest to 0.50, then lower.
  4. Re-train the v1 model on the FULL train set (30,412, seed 42) and
     evaluate on the held-out test set twice: default 0.50 (v1) and the
     tuned thresholds. Test is never used for tuning.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, hamming_loss,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from demo_extended import MIXED_LABELS, load_mixedwm38  # noqa: E402

OUT = BASE / "results"
GRID = [round(0.30 + 0.05 * i, 2) for i in range(9)]  # 0.30..0.70


def make_clf():
    return RandomForestClassifier(n_estimators=150,
                                  class_weight="balanced_subsample",
                                  random_state=42, n_jobs=-1)


def proba_matrix(clf, X):
    # clf.predict_proba returns list of 8 (n,2); take P(label=1) per label
    return np.column_stack([p[:, 1] for p in clf.predict_proba(X)])


def apply_thresholds(P, thresholds):
    return (P >= np.asarray(thresholds)[None, :]).astype(int)


def metrics(Y, pred):
    return {
        "subset_accuracy": float(accuracy_score(Y, pred)),
        "hamming_accuracy": float((Y == pred).mean()),
        "hamming_loss": float(hamming_loss(Y, pred)),
        "macro_f1": float(f1_score(Y, pred, average="macro", zero_division=0)),
    }


def per_label(Y, pred):
    rows = []
    for i, name in enumerate(MIXED_LABELS):
        rows.append({
            "label": name,
            "support": int(Y[:, i].sum()),
            "precision": float(precision_score(Y[:, i], pred[:, i], zero_division=0)),
            "recall": float(recall_score(Y[:, i], pred[:, i], zero_division=0)),
            "f1": float(f1_score(Y[:, i], pred[:, i], zero_division=0)),
        })
    return rows


def main():
    t0 = time.time()
    X, Y = load_mixedwm38()
    print(f"loaded: n={len(Y)} X={X.shape} Y={Y.shape}", flush=True)
    combo = np.array(["".join(map(str, row)) for row in Y])
    Xtr, Xte, Ytr, Yte = train_test_split(
        X, Y, test_size=0.20, random_state=42, stratify=combo)
    print(f"v1 split: train={len(Ytr)} test={len(Yte)}", flush=True)
    assert len(Ytr) == 30412 and len(Yte) == 7603, (len(Ytr), len(Yte))

    # --- validation split of TRAIN only ---
    combo_tr = np.array(["".join(map(str, row)) for row in Ytr])
    Xsub, Xval, Ysub, Yval = train_test_split(
        Xtr, Ytr, test_size=0.15, random_state=43, stratify=combo_tr)
    print(f"validation split of train: sub-train={len(Ysub)} val={len(Yval)}", flush=True)
    assert len(Ysub) == 25850 and len(Yval) == 4562, (len(Ysub), len(Yval))

    # --- tune on validation (sub-train model) ---
    sub = make_clf()
    sub.fit(Xsub, Ysub)
    print(f"sub-train model fitted ({time.time()-t0:.0f}s)", flush=True)
    Pval = proba_matrix(sub, Xval)
    val_default = metrics(Yval, apply_thresholds(Pval, [0.5] * 8))
    print(f"validation @0.50 (sub-model): {val_default}", flush=True)

    thresholds = {}
    val_per_label = {}
    for i, name in enumerate(MIXED_LABELS):
        best_f1, best_t = -1.0, 0.5
        for t in GRID:
            f1 = float(f1_score(Yval[:, i], (Pval[:, i] >= t).astype(int), zero_division=0))
            # tie-break: higher F1, then closer to 0.50, then lower threshold
            if (f1 > best_f1 + 1e-12
                    or (abs(f1 - best_f1) <= 1e-12
                        and (abs(t - 0.5), t) < (abs(best_t - 0.5), best_t))):
                best_f1, best_t = f1, t
        thresholds[name] = best_t
        val_per_label[name] = {"threshold": best_t, "validation_f1": best_f1,
                               "validation_support": int(Yval[:, i].sum())}
        print(f"  tune {name}: threshold={best_t} val-F1={best_f1:.3f} "
              f"(support {int(Yval[:, i].sum())})", flush=True)
    tuned_list = [thresholds[n] for n in MIXED_LABELS]
    val_tuned = metrics(Yval, apply_thresholds(Pval, tuned_list))
    print(f"validation @tuned (sub-model): {val_tuned}", flush=True)
    print(f"tuned thresholds: {thresholds}", flush=True)

    # --- v1 full-train model; evaluate on held-out TEST only ---
    clf = make_clf()
    clf.fit(Xtr, Ytr)
    print(f"full-train (v1) model fitted ({time.time()-t0:.0f}s)", flush=True)
    Pte = proba_matrix(clf, Xte)
    pred_v1 = apply_thresholds(Pte, [0.5] * 8)
    pred_tuned = apply_thresholds(Pte, tuned_list)
    m_v1 = metrics(Yte, pred_v1)
    m_tuned = metrics(Yte, pred_tuned)
    print(f"TEST v1 @0.50: {m_v1}", flush=True)
    print(f"TEST tuned:    {m_tuned}", flush=True)
    pl_v1 = per_label(Yte, pred_v1)
    pl_tuned = per_label(Yte, pred_tuned)
    for a, b in zip(pl_v1, pl_tuned):
        print(f"  {a['label']}: v1 F1={a['f1']:.3f} (P={a['precision']:.3f} R={a['recall']:.3f}) "
              f"-> tuned F1={b['f1']:.3f} (P={b['precision']:.3f} R={b['recall']:.3f}) "
              f"thr={thresholds[a['label']]} n={a['support']}", flush=True)

    result = {
        "method": ("Held-out validation split of TRAIN only: train 30,412 split "
                   "85/15 stratified by label combination, seed 43 "
                   "(sub-train 25,850 / validation 4,562). RandomForest 150 trees, "
                   "class_weight=balanced_subsample, seed 42, 184 features. "
                   "Grid 0.30-0.70 step 0.05 per label, maximising that label's F1 "
                   "on validation (tie-break: closest to 0.50, then lower). "
                   "Thresholds then applied to a model re-trained on the FULL train "
                   "set (30,412, seed 42) and evaluated on the held-out test set "
                   "(7,603). Test was never used for tuning."),
        "grid": GRID,
        "thresholds": thresholds,
        "validation": {
            "n": int(len(Yval)), "sub_train_n": int(len(Ysub)),
            "macro_f1_at_0.50": val_default["macro_f1"],
            "macro_f1_tuned": val_tuned["macro_f1"],
            "subset_accuracy_at_0.50": val_default["subset_accuracy"],
            "subset_accuracy_tuned": val_tuned["subset_accuracy"],
            "hamming_accuracy_at_0.50": val_default["hamming_accuracy"],
            "hamming_accuracy_tuned": val_tuned["hamming_accuracy"],
            "per_label": val_per_label,
        },
        "test": {
            "n": int(len(Yte)),
            "v1_at_0.50": {**m_v1, "per_label": pl_v1},
            "tuned": {**m_tuned, "per_label": pl_tuned},
        },
        "model": "RandomForest 150 trees, class_weight=balanced_subsample, seed 42; 184 features",
        "split": "stratified by label combination, 80/20, seed 42; train 30,412 / test 7,603",
    }
    (OUT / "mixedwm38_thresholds.json").write_text(json.dumps(result, indent=2))
    print(f"wrote results/mixedwm38_thresholds.json ({time.time()-t0:.0f}s total)", flush=True)
    return result


if __name__ == "__main__":
    main()
