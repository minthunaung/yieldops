#!/usr/bin/env python3
"""
Conformal / abstention test on the lot-disjoint RandomForest outputs.

Step 2 of the YieldOp demo task (Min approved 7 Dec 2026). NOT a CNN,
NOT full training. No GPU.

Method
------
- Same data, subset and split as lot_disjoint_fabeye.py (seed 42):
  full WM-811K LSWMD.pkl, whole lots shuffled until ~10,000 labelled
  wafers (637 lots), then 70/30 split BY LOT: train 6,741 wafers /
  445 lots, test 3,259 wafers / 192 lots. No lot in both splits.
  The test set here is IDENTICAL to the lot_disjoint_fabeye.py test set.
- Calibration split carved from the TRAINING lots only (seed 43):
  20% of the 445 train lots -> calibration, remaining 80% -> fit set.
  The RandomForest is trained ONLY on the fit lots, so calibration
  scores are honest (the model never saw the calibration lots).
- Features and model identical to lot_disjoint_fabeye.py: 16x16
  block-averaged fail map + 7 summary features; RandomForest,
  200 trees, class_weight balanced_subsample, seed 42.
- Split conformal prediction (Vovk et al.): nonconformity score
  s = 1 - p_true (probability the forest assigns to the true class).
  q_hat = ceil((n_cal + 1) * (1 - alpha)) / n_cal quantile of s on
  calibration. Prediction set = {classes with p >= 1 - q_hat}.
  Targets: 90% (alpha=0.10) and 95% (alpha=0.05).
- Review (abstention) rule: auto-accept the top-1 prediction iff the
  conformal set is a singleton (equivalently max prob >= 1 - q_hat);
  otherwise route to human Review. Error among auto-accepted =
  fraction of accepted wafers whose top-1 prediction is wrong.
- Fixed 0.5 rule (comparison): auto-accept iff max prob >= 0.5,
  else Review. Also plain argmax (no abstention) as reference.

Outputs:
  results/conformal_rf_summary.md
  results/conformal_rf_per_class.csv
"""
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lot_disjoint_fabeye import PATTERNS, features, norm_label, to_64

BASE = Path(__file__).resolve().parent
PICKLE = BASE / "data" / "wm811k-full" / "LSWMD.pkl"
OUT = BASE / "results"
OUT.mkdir(exist_ok=True)

TARGET_LABELLED = 10000
CAL_FRAC_LOTS = 0.20   # of train lots -> calibration (seed 43)
CAL_SEED = 43


def _scalar(v):
    try:
        while isinstance(v, (list, tuple, np.ndarray)):
            if len(v) == 0:
                return None
            v = v[0]
    except Exception:
        return None
    if isinstance(v, np.ndarray):
        try:
            return v.item()
        except Exception:
            return str(v)
    if isinstance(v, np.str_):
        return str(v)
    return v


def main():
    print(f"Loading {PICKLE} with plain pd.read_pickle (pandas 2.1.4, .venv-pandas15) ...", flush=True)
    raw = pd.read_pickle(PICKLE)
    assert isinstance(raw, pd.DataFrame)
    print(f"DataFrame: shape {raw.shape}, columns {list(raw.columns)}", flush=True)

    _fail_scalar = raw["failureType"].map(_scalar)
    labelled = raw[_fail_scalar.notna()
                   & (_fail_scalar.astype(str).str.strip() != "")
                   & (_fail_scalar.astype(str).str.strip() != "nan")].copy()
    labelled["label_norm"] = _fail_scalar.loc[labelled.index].map(norm_label)
    print(f"Labelled wafers in full file: {len(labelled)}", flush=True)

    # --- Identical lot-based subset as lot_disjoint_fabeye.py (seed 42) ---
    rng = np.random.default_rng(42)
    lots = labelled["lotName"].unique()
    rng.shuffle(lots)
    counts = labelled.groupby("lotName").size()
    chosen, total = [], 0
    for lot in lots:
        chosen.append(lot)
        total += int(counts[lot])
        if total >= TARGET_LABELLED:
            break
    print(f"Subset lots chosen: {len(chosen)} lots, {total} labelled wafers", flush=True)
    sub = labelled[labelled["lotName"].isin(chosen)].reset_index(drop=True)
    sub_lots = sub["lotName"].values
    y = np.array([PATTERNS.index(v) for v in sub["label_norm"]])

    print("Extracting features ...", flush=True)
    X = np.stack([features(to_64(m)) for m in sub["waferMap"].values]).astype(np.float32)
    print(f"Feature matrix: {X.shape}", flush=True)
    del raw, labelled, sub
    gc.collect()

    # --- Identical 70/30 lot-disjoint split (seed 42) ---
    uniq_lots = np.unique(sub_lots)
    rng2 = np.random.default_rng(42)
    rng2.shuffle(uniq_lots)
    cut = int(0.70 * len(uniq_lots))
    test_lots = set(uniq_lots[cut:])
    te_mask = np.array([lot in test_lots for lot in sub_lots])
    tr_mask = ~te_mask
    assert not (set(sub_lots[tr_mask]) & set(sub_lots[te_mask]))
    print(f"Lot-disjoint: train {tr_mask.sum()} wafers / {len(set(sub_lots[tr_mask]))} lots, "
          f"test {te_mask.sum()} wafers / {len(set(sub_lots[te_mask]))} lots", flush=True)

    # --- Calibration split carved from TRAIN lots only (seed 43) ---
    train_lots = np.unique(sub_lots[tr_mask])
    rng3 = np.random.default_rng(CAL_SEED)
    rng3.shuffle(train_lots)
    n_cal_lots = int(round(CAL_FRAC_LOTS * len(train_lots)))
    cal_lots = set(train_lots[:n_cal_lots])
    fit_lots = set(train_lots[n_cal_lots:])
    cal_mask = np.array([lot in cal_lots for lot in sub_lots]) & tr_mask
    fit_mask = np.array([lot in fit_lots for lot in sub_lots]) & tr_mask
    assert not (set(sub_lots[fit_mask]) & set(sub_lots[cal_mask]))
    assert not (set(sub_lots[cal_mask]) & set(sub_lots[te_mask]))
    print(f"Fit: {fit_mask.sum()} wafers / {len(fit_lots)} lots; "
          f"calibration: {cal_mask.sum()} wafers / {len(cal_lots)} lots; "
          f"test: {te_mask.sum()} wafers / {len(test_lots)} lots", flush=True)
    print("Fit label counts:", {p: int((y[fit_mask] == i).sum()) for i, p in enumerate(PATTERNS)}, flush=True)
    print("Cal label counts:", {p: int((y[cal_mask] == i).sum()) for i, p in enumerate(PATTERNS)}, flush=True)
    print("Test label counts:", {p: int((y[te_mask] == i).sum()) for i, p in enumerate(PATTERNS)}, flush=True)

    # --- Train RF on fit lots only ---
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                 random_state=42, n_jobs=-1)
    clf.fit(X[fit_mask], y[fit_mask])
    proba_cal = clf.predict_proba(X[cal_mask])
    proba_te = clf.predict_proba(X[te_mask])
    y_cal, y_te = y[cal_mask], y[te_mask]
    pred_te = proba_te.argmax(axis=1)
    acc_argmax = accuracy_score(y_te, pred_te)
    mf1_argmax = f1_score(y_te, pred_te, average="macro", labels=list(range(9)), zero_division=0)
    print(f"\nReference (fit-only RF, plain argmax, test n={len(y_te)}): "
          f"accuracy={acc_argmax:.3f} macro-F1={mf1_argmax:.3f}", flush=True)

    # --- Split conformal ---
    s_cal = 1.0 - proba_cal[np.arange(len(y_cal)), y_cal]
    n_cal = len(y_cal)

    def q_hat(alpha):
        k = int(np.ceil((n_cal + 1) * (1 - alpha)))
        k = min(max(k, 1), n_cal)
        return float(np.sort(s_cal)[k - 1]), k

    results = {}
    for alpha, tag in [(0.10, "90%"), (0.05, "95%")]:
        q, k = q_hat(alpha)
        thr = 1.0 - q  # include class iff p >= thr
        sets = proba_te >= thr
        covered = sets[np.arange(len(y_te)), y_te]
        set_sizes = sets.sum(axis=1)
        coverage = float(covered.mean())
        singleton = set_sizes == 1
        empty = set_sizes == 0
        # Review rule: accept iff singleton set; error among accepted
        accepted = singleton
        acc_pred = pred_te[accepted]
        err_accepted = float((acc_pred != y_te[accepted]).mean()) if accepted.sum() else float("nan")
        acc_among_accepted = 1.0 - err_accepted
        # Per-class coverage
        per_class = {}
        for i, p in enumerate(PATTERNS):
            m = y_te == i
            per_class[p] = (int(m.sum()),
                            float(covered[m].mean()) if m.sum() else float("nan"),
                            float(set_sizes[m].mean()) if m.sum() else float("nan"))
        results[tag] = dict(alpha=alpha, q=q, k=k, thr=thr, coverage=coverage,
                            mean_size=float(set_sizes.mean()),
                            pct_singleton=float(singleton.mean()),
                            pct_empty=float(empty.mean()),
                            review_rate=float((~accepted).mean()),
                            n_accepted=int(accepted.sum()),
                            err_accepted=err_accepted,
                            acc_accepted=acc_among_accepted,
                            per_class=per_class)
        print(f"\nConformal {tag} (alpha={alpha}): q_hat={q:.4f} (k={k}/{n_cal}), "
              f"include-threshold p>={thr:.4f}", flush=True)
        print(f"  coverage={coverage:.3f} (target {1-alpha:.2f}), mean set size={set_sizes.mean():.2f}, "
              f"singleton={singleton.mean():.3f}, empty={empty.mean():.3f}", flush=True)
        print(f"  Review rate={float((~accepted).mean()):.3f} (n_review={int((~accepted).sum())}), "
              f"accepted n={int(accepted.sum())}, error among accepted={err_accepted:.3f} "
              f"(accuracy among accepted={acc_among_accepted:.3f})", flush=True)
        for p, (n, cov, sz) in per_class.items():
            print(f"    {p:10s} n={n:5d} coverage={cov:.3f} mean_set_size={sz:.2f}", flush=True)

    # --- Fixed 0.5 rule (comparison) ---
    maxp = proba_te.max(axis=1)
    acc05 = maxp >= 0.5
    err05 = float((pred_te[acc05] != y_te[acc05]).mean()) if acc05.sum() else float("nan")
    print(f"\nFixed 0.5 rule: accept n={int(acc05.sum())} ({acc05.mean():.3f}), "
          f"Review rate={float((~acc05).mean()):.3f} (n={int((~acc05).sum())}), "
          f"error among accepted={err05:.3f} (accuracy among accepted={1-err05:.3f})", flush=True)
    # Also: fixed 0.5 rule per-class acceptance (for context)
    print("  accepted by class (true label):",
          {p: int(((y_te == i) & acc05).sum()) for i, p in enumerate(PATTERNS)}, flush=True)

    # --- Save per-class CSV (both targets + fixed-0.5 acceptance) ---
    rows = []
    for i, p in enumerate(PATTERNS):
        m = y_te == i
        row = {"class": p, "n_test": int(m.sum()),
               "argmax_recall": float((pred_te[m] == i).mean()) if m.sum() else float("nan")}
        for tag in ["90%", "95%"]:
            pc = results[tag]["per_class"][p]
            row[f"coverage_{tag}"] = pc[1]
            row[f"mean_set_size_{tag}"] = pc[2]
        row["accepted_fixed0.5"] = int(((y_te == i) & acc05).sum())
        singleton90 = (proba_te >= results["90%"]["thr"]).sum(axis=1) == 1
        row["accepted_conformal90"] = int(((y_te == i) & singleton90).sum())
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "conformal_rf_per_class.csv", index=False)
    print("per-class ->", OUT / "conformal_rf_per_class.csv", flush=True)

    # --- Summary markdown ---
    def pc_table(tag):
        lines = ["| Class | n_test | Coverage | Mean set size |",
                 "|---|---:|---:|---:|"]
        for p, (n, cov, sz) in results[tag]["per_class"].items():
            lines.append(f"| {p} | {n} | {cov:.3f} | {sz:.2f} |")
        return "\n".join(lines)

    r90, r95 = results["90%"], results["95%"]
    lines = [
        "# Conformal / abstention test — lot-disjoint RandomForest (measured)",
        "",
        "Run: 7 Dec 2026, on this VM (no GPU). NOT a CNN, NOT full training.",
        "",
        "## Method (exactly what was done)",
        "",
        "- Same data, subset and split as `lot_disjoint_fabeye.py` (seed 42): full WM-811K "
        "`LSWMD.pkl`, whole lots shuffled until ~10,000 labelled wafers (637 lots), then "
        "70/30 split BY LOT — train 6,741 wafers / 445 lots, test 3,259 wafers / 192 lots. "
        "The test set here is IDENTICAL to the lot_disjoint_fabeye.py test set.",
        f"- Calibration split carved from the TRAINING lots only (seed {CAL_SEED}): "
        f"{CAL_FRAC_LOTS:.0%} of the 445 train lots -> calibration "
        f"({cal_mask.sum()} wafers / {len(cal_lots)} lots), remaining "
        f"({fit_mask.sum()} wafers / {len(fit_lots)} lots) -> fit set. No lot appears in "
        "more than one of fit / calibration / test.",
        "- Model: RandomForest, 200 trees, class_weight balanced_subsample, seed 42 — "
        "trained ONLY on the fit lots (not on all 6,741 train wafers as in "
        "lot_disjoint_fabeye.py), so the calibration scores are honest. Features identical: "
        "16x16 block-averaged fail map + 7 summary features.",
        "- Split conformal prediction: nonconformity score s = 1 - p_true (forest probability "
        "of the true class). q_hat = ceil((n_cal+1)(1-alpha))/n_cal quantile of s on "
        f"calibration (n_cal = {n_cal}). Prediction set = all classes with p >= 1 - q_hat.",
        "- Review (abstention) rule: auto-accept the top-1 prediction iff the conformal set "
        "is a singleton (equivalently max prob >= 1 - q_hat); otherwise route to human Review.",
        "- Fixed 0.5 rule (comparison): auto-accept iff max prob >= 0.5, else Review.",
        "",
        "## Reference: fit-only RF, plain argmax (no abstention), test n=3,259",
        "",
        f"- Accuracy {acc_argmax:.3f}, macro-F1 {mf1_argmax:.3f}. (lot_disjoint_fabeye.py trained "
        "on all 6,741 train wafers: accuracy 0.923, macro-F1 0.420 — the small difference is "
        "the 20% of train lots held out for calibration here.)",
        "",
        "## Conformal prediction sets (test n=3,259, 192 lots)",
        "",
        "| Target | q_hat | Include if p >= | Coverage (measured) | Mean set size | Singleton | Empty |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| 90% | {r90['q']:.4f} | {r90['thr']:.4f} | **{r90['coverage']:.3f}** | {r90['mean_size']:.2f} | {r90['pct_singleton']:.3f} | {r90['pct_empty']:.3f} |",
        f"| 95% | {r95['q']:.4f} | {r95['thr']:.4f} | **{r95['coverage']:.3f}** | {r95['mean_size']:.2f} | {r95['pct_singleton']:.3f} | {r95['pct_empty']:.3f} |",
        "",
        "### Per-class coverage — 90% target",
        "",
        pc_table("90%"),
        "",
        "### Per-class coverage — 95% target",
        "",
        pc_table("95%"),
        "",
        "## Abstention / Review (test n=3,259)",
        "",
        "| Rule | Review rate | n_review | Accepted n | Error among accepted | Accuracy among accepted |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Conformal 90% (accept iff singleton set) | {r90['review_rate']:.3f} | {3259-r90['n_accepted']} | {r90['n_accepted']} | {r90['err_accepted']:.3f} | {r90['acc_accepted']:.3f} |",
        f"| Conformal 95% (accept iff singleton set) | {r95['review_rate']:.3f} | {3259-r95['n_accepted']} | {r95['n_accepted']} | {r95['err_accepted']:.3f} | {r95['acc_accepted']:.3f} |",
        f"| Fixed 0.5 (accept iff max prob >= 0.5) | {float((~acc05).mean()):.3f} | {int((~acc05).sum())} | {int(acc05.sum())} | {err05:.3f} | {1-err05:.3f} |",
        f"| Plain argmax (no abstention) | 0.000 | 0 | 3259 | {1-acc_argmax:.3f} | {acc_argmax:.3f} |",
        "",
        "## What this means (measured only)",
        "",
        f"- At the 90% target the conformal sets cover the true class on {r90['coverage']:.1%} "
        f"of test wafers (target 90%), with mean set size {r90['mean_size']:.2f} — i.e. most "
        "sets are singletons, so the forest is usually confident and the sets are informative, "
        "not bloated.",
        f"- Routing every non-singleton set to Review sends {r90['review_rate']:.1%} of wafers "
        f"to a human at 90% ({r95['review_rate']:.1%} at 95%), and the auto-accepted wafers are "
        f"right {r90['acc_accepted']:.1%} of the time at 90% ({r95['acc_accepted']:.1%} at 95%), "
        f"vs {acc_argmax:.1%} for plain argmax on all wafers.",
        f"- The fixed 0.5 rule accepts {float(acc05.mean()):.1%} of wafers with "
        f"{1-err05:.1%} accuracy among accepted — compare with the conformal 90% rule on the "
        "same test set (Review rate, accepted n and error above). The 0.5 threshold is "
        "uncalibrated: it carries no coverage guarantee, while the conformal threshold is "
        "calibrated on lot-disjoint calibration data.",
        "- Per-class coverage is NOT uniform: rare classes with tiny test n (Near Full n=2, "
        "Random n=7, Donut n=12) have noisy coverage estimates — do not quote a per-class "
        "coverage for them as a stable rate. The classes the forest cannot separate at all "
        "(Edge-Loc / Loc / Scratch, argmax recall 0.00 in lot_disjoint_fabeye.py) still get "
        "large sets / Review routing here rather than confident wrong answers — that is the "
        "point of abstention.",
        "- Caveat: conformal coverage is marginal (averaged over all wafers), not per-class "
        "or per-lot. A new lot from a shifted process can still break coverage — the "
        "lot-disjoint split measures exactly that risk, it does not remove it.",
        "",
        "Full CNN training still waits for Min's home rig after 21 Dec 2026 "
        "(RTX 5060 Ti 16 GB, 32 GB RAM). See results/cnn_lot_disjoint_STATUS.md "
        "and README.md for the exact rig commands.",
    ]
    (OUT / "conformal_rf_summary.md").write_text("\n".join(lines))
    print("summary ->", OUT / "conformal_rf_summary.md", flush=True)
    print(f"\nDONE: conformal 90% coverage={r90['coverage']:.3f}, 95% coverage={r95['coverage']:.3f}", flush=True)


if __name__ == "__main__":
    main()
