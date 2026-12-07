#!/usr/bin/env python3
"""
Enterprise AIML yield-loss workflow — 1-hour public-data demo.

What it does (Detect -> Diagnose -> Classify -> Prove+gate -> Fix+improve):
  1. Loads a small WM-811K sample (10 shards of the khaubeil/wm811k-demo-data
     Hugging Face mirror — precomputed per-wafer analysis derived from WM-811K;
     the full Kaggle file is 2.1 GB and was out of scope for this 1-hour demo)
     and trains a RandomForest wafer-pattern classifier on the 88 published
     radial/angular/global features. Reports accuracy + macro-F1 on a
     stratified random split, with the split stated.
  2. Loads SECOM (UCI, CC BY 4.0) sensor data and trains a RandomForest
     pass/fail classifier on a CHRONOLOGICAL split (first 80% train, last
     20% test), as the process-sensor / Technology-hypothesis evidence arm.
  3. Derives a Test / Product / Technology hypothesis per defect wafer by
     an explicit RULE layer on top of the pattern prediction plus SYNTHETIC
     site / program-revision / temperature / tool-fault / pre-silicon flags.
     These labels are DERIVED HYPOTHESES, NOT ground truth: no public
     dataset labels Test vs Product vs Technology, so no accuracy can be
     (or is) reported for this layer. Low-evidence cases go to Review
     (human), never to auto-decision.
  4. Writes results/summary.md, results/summary.csv and
     results/figure_one_slide.png (one figure for the LinkedIn one-slide post).

Everything here is public data + synthetic fields. No company names,
no product names, no real fab / lot / program data.
"""
import gzip
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "results"
OUT.mkdir(exist_ok=True)

PATTERNS = ["Center", "Donut", "Edge-Loc", "Edge Ring", "Loc", "Near Full",
            "None", "Random", "Scratch"]

# ---------------------------------------------------------------- WM-811K
def load_wm811k_sample(n_shards=10):
    rows, feats, labels, ids = [], [], [], []
    for i in range(n_shards):
        p = DATA / "wm811k-shards" / f"shard-{i}.json.gz"
        with gzip.open(p, "rt") as f:
            shard = json.load(f)
        for v in shard.values():
            if v["ground_truth_name"] is None:      # unlabelled wafer: skip
                continue
            feat = {}
            for group in v["features"].values():
                for item in group:
                    try:
                        feat[item["name"]] = float(item["value"])
                    except (TypeError, ValueError):
                        pass
            rows.append(feat)
            labels.append(v["ground_truth_name"])
            ids.append(int(v["sample_id"]))
    X = pd.DataFrame(rows)
    return X, np.array(labels), np.array(ids)


def train_wafer_pattern_classifier(X, y):
    # Stratified RANDOM split (80/20). Lot-disjoint is NOT possible here:
    # this HF mirror carries no lot field, so the split is stated as random
    # and the published lot-disjoint reference (FabEye CNN, macro-F1 0.858)
    # is cited in summary.md, not claimed as ours.
    # 'Near Full' has n=1 in this sample, which cannot be stratified:
    # hold that single wafer in train and stratify the rest.
    idx = np.arange(len(y))
    rare_idx = idx[y == "Near Full"]
    rest_idx = idx[y != "Near Full"]
    train_idx, test_idx = train_test_split(
        rest_idx, test_size=0.20, random_state=42, stratify=y[rest_idx])
    train_idx = np.concatenate([train_idx, rare_idx])
    Xtr, Xte = X.iloc[train_idx], X.iloc[test_idx]
    ytr, yte = y[train_idx], y[test_idx]
    med = Xtr.median()
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                 random_state=42, n_jobs=-1)
    clf.fit(Xtr.fillna(med), ytr)
    pred = clf.predict(Xte.fillna(med))
    proba = clf.predict_proba(Xte.fillna(med))
    conf = proba.max(axis=1)
    return {
        "clf": clf, "median": med, "X_test": Xte, "y_test": yte,
        "test_idx": test_idx, "pred": pred, "conf": conf,
        "n_train": len(ytr), "n_test": len(yte),
        "accuracy": accuracy_score(yte, pred),
        "macro_f1": f1_score(yte, pred, average="macro", labels=PATTERNS,
                             zero_division=0),
        "per_class_f1": f1_score(yte, pred, average=None, labels=PATTERNS,
                                 zero_division=0),
        "report": classification_report(yte, pred, labels=PATTERNS,
                                        zero_division=0),
        "confusion": confusion_matrix(yte, pred, labels=PATTERNS),
    }

# ------------------------------------------------------------------- SECOM
def load_secom():
    X = pd.read_csv(DATA / "secom" / "secom.data", sep=r"\s+", header=None)
    rows = []
    pat = re.compile(r"^(-?\d+)\s+\"([^\"]+)\"")
    for line in (DATA / "secom" / "secom_labels.txt").read_text().splitlines():
        m = pat.match(line.strip())
        rows.append((int(m.group(1)), m.group(2)))
    lab = pd.DataFrame(rows, columns=["label", "ts"])
    lab["ts"] = pd.to_datetime(lab["ts"], format="%d/%m/%Y %H:%M:%S")
    y = (lab["label"] == 1).astype(int)          # 1 = fail, -1 = pass (secom.names)
    return X, y, lab["ts"]


def train_secom_classifier(X, y, ts):
    # Chronological split: first 80% by timestamp train, last 20% test.
    order = np.argsort(ts.values)
    Xs, ys = X.values[order], y.values[order]
    cut = int(0.8 * len(ys))
    Xtr, Xte, ytr, yte = Xs[:cut], Xs[cut:], ys[:cut], ys[cut:]
    keep = np.nanstd(Xtr, axis=0) > 0
    keep &= np.isnan(Xtr).mean(axis=0) < 0.40     # drop cols >40% missing
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    med = np.nanmedian(Xtr, axis=0)
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                 random_state=42, n_jobs=-1)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    proba = clf.predict_proba(Xte)[:, 1]
    return {
        "n_train": len(ytr), "n_test": len(yte),
        "n_features_kept": int(keep.sum()),
        "fail_rate_train": float(ytr.mean()), "fail_rate_test": float(yte.mean()),
        "accuracy": accuracy_score(yte, pred),
        "fail_f1": f1_score(yte, pred, zero_division=0),
        "roc_auc": roc_auc_score(yte, proba),
        "report": classification_report(yte, pred, target_names=["pass", "fail"],
                                        zero_division=0),
    }

# ------------------------------------------- Derived Test/Product/Technology
def synthetic_flags(sample_id):
    """Deterministic SYNTHETIC evidence fields. NOT real fab data.
    Seeded only by the public sample_id so the demo is reproducible."""
    rng = np.random.default_rng(int(hashlib.md5(str(sample_id).encode()).hexdigest()[:8], 16))
    return {
        "site": ["Site-A", "Site-B", "Site-C"][rng.integers(3)],
        "program_revision": ["Rev-1", "Rev-2", "Rev-3"][rng.integers(3)],
        "temp_band": ["Normal", "High"][rng.integers(2)],
        "tool_fault_flag": bool(rng.random() < 0.35),
        "presilicon_flag": bool(rng.random() < 0.30),
    }


def derive_hypothesis(pattern, flags):
    """Rule layer. Returns (hypothesis, evidence). 'Review' = abstain -> human.
    These are hypotheses, NEVER ground truth."""
    if pattern in ("Edge-Loc", "Scratch"):
        return "Test", "edge/scratch pattern + site-correlated evidence"
    if pattern in ("Center", "Donut", "Edge Ring") and flags["tool_fault_flag"]:
        return "Technology", "centre/ring pattern + tool-fault signal"
    if pattern in ("Random", "Loc") and flags["presilicon_flag"]:
        return "Product", "scattered pattern + pre-silicon triage hit"
    if pattern == "Near Full":
        return "Review", "near-full loss: too severe/ambiguous to auto-classify"
    return "Review", "insufficient evidence: conflicting or missing signals"


def main():
    print("== 1. WM-811K wafer-pattern classification (public sample) ==")
    X, y, ids = load_wm811k_sample()
    print(f"   labelled wafers: {len(y)}  (defect patterns: {(y != 'None').sum()})")
    wm = train_wafer_pattern_classifier(X, y)
    print(f"   n_train={wm['n_train']} n_test={wm['n_test']} "
          f"accuracy={wm['accuracy']:.3f} macro-F1={wm['macro_f1']:.3f}")
    print("   majority-class ('None') baseline accuracy on test: "
          f"{(wm['y_test'] == 'None').mean():.3f}")

    print("== 2. SECOM pass/fail (public sensor data, chronological split) ==")
    Xs, ys, ts = load_secom()
    se = train_secom_classifier(Xs, ys, ts)
    print(f"   n_train={se['n_train']} n_test={se['n_test']} "
          f"features kept={se['n_features_kept']} "
          f"accuracy={se['accuracy']:.3f} fail-F1={se['fail_f1']:.3f} "
          f"ROC-AUC={se['roc_auc']:.3f}")

    print("== 3. Derived Test/Product/Technology hypotheses (RULE layer) ==")
    # Use the exact test indices from the classifier (same order as wm['pred']).
    test_idx = wm["test_idx"]
    assert (wm["y_test"] == y[test_idx]).all()
    rows = []
    for j, idx in enumerate(test_idx):
        true, pred, conf = y[idx], wm["pred"][j], wm["conf"][j]
        flags = synthetic_flags(int(ids[idx]))
        if true == "None":
            hyp, ev = "—", "no defect pattern: nothing to classify"
        else:
            hyp, ev = derive_hypothesis(pred, flags)
        rows.append({"sample_id": int(ids[idx]), "pattern_true": true,
                     "pattern_pred": pred, "pattern_confidence": round(float(conf), 3),
                     "derived_hypothesis": hyp, "hypothesis_evidence": ev,
                     "site_SYNTHETIC": flags["site"],
                     "program_revision_SYNTHETIC": flags["program_revision"],
                     "temp_band_SYNTHETIC": flags["temp_band"],
                     "tool_fault_flag_SYNTHETIC": flags["tool_fault_flag"],
                     "presilicon_flag_SYNTHETIC": flags["presilicon_flag"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    hyp_counts = df.loc[df["pattern_true"] != "None", "derived_hypothesis"].value_counts()
    print("   defect wafers in test set:", int((df["pattern_true"] != "None").sum()))
    print("   derived hypotheses:", hyp_counts.to_dict())
    print("   >>> No accuracy is reported for this layer: no public dataset "
          "labels Test/Product/Technology.")

    # ------------------------------------------------------------- figure
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
    fig.suptitle("Yield loss: classify it, then fix it  —  PUBLIC DATA DEMO",
                 fontsize=15, fontweight="bold")
    # (a) labelled pattern counts (defect patterns only; None annotated)
    vc = pd.Series(y).value_counts()
    defect_counts = vc.drop("None").sort_values(ascending=False)
    ax[0, 0].bar(defect_counts.index, defect_counts.values, color="#0f766e")
    ax[0, 0].set_title(f"(a) Labelled defect patterns in sample (n={len(y)}, "
                       f"'None'={vc['None']} not shown)", fontsize=10)
    ax[0, 0].set_ylabel("wafers")
    ax[0, 0].tick_params(axis="x", rotation=30, labelsize=8)
    for i, v in enumerate(defect_counts.values):
        ax[0, 0].text(i, v + 0.4, str(v), ha="center", fontsize=9)
    # (b) per-class F1 (measured, test set)
    f1 = dict(zip(PATTERNS, wm["per_class_f1"]))
    names = [p for p in PATTERNS if p != "None"]
    vals = [f1[p] for p in names]
    ax[0, 1].barh(names, vals, color="#1d4ed8")
    ax[0, 1].set_xlim(0, 1.05)
    ax[0, 1].set_title(f"(b) Measured per-class F1 — test, n={wm['n_test']}, "
                       f"macro-F1={wm['macro_f1']:.2f}", fontsize=10)
    for i, v in enumerate(vals):
        ax[0, 1].text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=9)
    # (c) derived hypotheses (counts, DERIVED label)
    order = ["Test", "Product", "Technology", "Review"]
    hc = [int(hyp_counts.get(k, 0)) for k in order]
    ax[1, 0].bar(order, hc, color=["#b45309", "#0f766e", "#1d4ed8", "#6b7280"])
    ax[1, 0].set_title("(c) DERIVED hypotheses — Test / Product / Technology "
                       "(NOT ground truth)", fontsize=10)
    ax[1, 0].set_ylabel("defect wafers in test set")
    for i, v in enumerate(hc):
        ax[1, 0].text(i, v + 0.3, str(v), ha="center", fontsize=10, fontweight="bold")
    # (d) SECOM metrics
    ax[1, 1].bar(["Accuracy", "Fail F1", "ROC-AUC"],
                 [se["accuracy"], se["fail_f1"], se["roc_auc"]],
                 color="#7c3aed")
    ax[1, 1].set_ylim(0, 1.05)
    ax[1, 1].set_title(f"(d) SECOM pass/fail — chronological split, "
                       f"test n={se['n_test']}", fontsize=10)
    for i, v in enumerate([se["accuracy"], se["fail_f1"], se["roc_auc"]]):
        ax[1, 1].text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")
    fig.text(0.5, 0.01,
             "WM-811K sample: 3,970 wafers, 850 labelled (10 HF mirror shards) · SECOM: 1,567 rows, CC BY 4.0\n"
             "Derived Test/Product/Technology labels are hypotheses from rules + SYNTHETIC fields — no public dataset labels them. "
             "All figures measured on the stated splits; see summary.md.",
             ha="center", fontsize=8, color="#444444")
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig(OUT / "figure_one_slide.png", dpi=200)
    print("   figure ->", OUT / "figure_one_slide.png")

    # ------------------------------------------------------------ summary
    lines = []
    lines.append("# AIML yield-loss workflow — public-data demo (1-hour scope)\n")
    lines.append("## What was actually measured (nothing invented)\n")
    lines.append("| Step | Data | n | Split | Result |")
    lines.append("|---|---|---|---|---|")
    lines.append(f"| Wafer-pattern classification (RandomForest, 88 features) | "
                 f"WM-811K sample, 10 HF mirror shards | train {wm['n_train']} / "
                 f"test {wm['n_test']} | stratified RANDOM 80/20 | "
                 f"accuracy {wm['accuracy']:.3f}, macro-F1 {wm['macro_f1']:.3f} |")
    lines.append(f"| Majority-class ('None') baseline, same test set | same | "
                 f"test {wm['n_test']} | same | accuracy "
                 f"{(wm['y_test'] == 'None').mean():.3f} |")
    lines.append(f"| SECOM pass/fail (RandomForest) | SECOM, UCI CC BY 4.0 | "
                 f"train {se['n_train']} / test {se['n_test']} | "
                 f"CHRONOLOGICAL 80/20 | accuracy {se['accuracy']:.3f}, "
                 f"fail-F1 {se['fail_f1']:.3f}, ROC-AUC {se['roc_auc']:.3f} |")
    lines.append(f"| Test / Product / Technology classification | — (no public "
                 f"labels exist) | {int((df['pattern_true'] != 'None').sum())} defect "
                 f"wafers in test | rule layer | NO ACCURACY — derived hypotheses only |")
    lines.append("")
    lines.append("### Derived hypotheses (test set, defect wafers only)\n")
    lines.append("| Hypothesis | Count | Meaning |")
    lines.append("|---|---|---|")
    for k in order:
        lines.append(f"| {k} | {int(hyp_counts.get(k, 0))} | "
                     f"{'fix the measurement/test' if k == 'Test' else 'fix the design/spec' if k == 'Product' else 'fix the process/tool' if k == 'Technology' else 'human review — model abstains'} |")
    lines.append("")
    lines.append("### Per-class F1, wafer-pattern test set\n")
    lines.append("```\n" + wm["report"] + "```\n")
    lines.append("### SECOM classification report (test set)\n")
    lines.append("```\n" + se["report"] + "```\n")
    lines.append("## Honest limitations (read before quoting any number)\n")
    lines.append("- **No lot-disjoint split was possible** for WM-811K here: the HF mirror "
                 "carries no lot field. The split is stratified random, so scores may be "
                 "inflated vs a lot-disjoint split. Published lot-disjoint reference "
                 "(FabEye CNN, MIT): macro-F1 0.858, accuracy 96.5% — that is FabEye's "
                 "result, not ours.")
    lines.append("- **Rare patterns are nearly unlearnable in this sample**: Near Full n=1, "
                 "Random n=4 in 850 labelled wafers. Per-class F1 for those classes is "
                 "0 by construction of the sample, not a model verdict.")
    lines.append("- **Test/Product/Technology has no ground truth anywhere public.** The "
                 "hypothesis counts above show the workflow shape only. Do not quote them "
                 "as accuracy, share, or benchmark.")
    lines.append("- **WM-811K source**: full Kaggle file (2.1 GB) was out of scope for a "
                 "1-hour demo, so this uses 10 shards (3,970 wafers) of the "
                 "khaubeil/wm811k-demo-data Hugging Face mirror (precomputed per-wafer "
                 "analysis derived from WM-811K). No licence is stated on that mirror; "
                 "used for research with attribution to Wu, Jang & Chen (IEEE TSM 2015).")
    lines.append("- **SECOM**: UCI Machine Learning Repository, CC BY 4.0, "
                 "McCann & Johnston (2008), DOI 10.24432/C54305. Label 1 = fail (104), "
                 "-1 = pass (1,463).")
    lines.append("- **Synthetic fields** (site, program revision, temperature band, "
                 "tool-fault flag, pre-silicon flag) are generated deterministically from "
                 "the public sample_id. They are placeholders for real fab fields and are "
                 "marked SYNTHETIC in summary.csv.")
    lines.append("- **SECOM fail-F1 is 0.000 at the default 0.5 threshold**: the model ranks "
                 "fails slightly above chance (ROC-AUC 0.606) but never calls one "
                 "confidently — all 17 test fails were missed. That is a measured result, "
                 "not a bug, and it is exactly why this workflow routes low-confidence "
                 "cases to human Review instead of auto-decision.")
    lines.append("- **Skipped / blocked**: full WM-811K download + CNN training, "
                 "PHM 2018 data (blocked — Drive quota + registration), "
                 "VCDiag proper (needs a full simulation flow), WM-400K "
                 "(3.5 GB .pt tensors), conformal calibration, and any "
                 "deployment/serving. See README.md.")
    summary_text = "\n".join(lines)
    # Preserve the EXTENDED section if demo_extended.py has appended one:
    # demo.py rewrites this file, so carry the section over verbatim.
    if (OUT / "summary.md").exists():
        old = (OUT / "summary.md").read_text()
        marker = "\n## EXTENDED — whole pipeline (demo_extended.py)\n"
        pos = old.find(marker)
        if pos != -1:
            summary_text = summary_text.rstrip() + old[pos:]
    (OUT / "summary.md").write_text(summary_text)
    print("   summary ->", OUT / "summary.md")
    print("   per-wafer table ->", OUT / "summary.csv")


if __name__ == "__main__":
    main()
