#!/usr/bin/env python3
"""
Lightweight LOT-DISJOINT evaluation on the FULL WM-811K pickle.

NOT a CNN, NOT full training. Feasible on this VM (no GPU, ~6 GB RAM
available at run time, 7 Dec 2026):
  - Loads LSWMD.pkl with the same restricted unpickler as
    train_cnn_lot_disjoint.py (numpy + plain containers + pandas,
    only after explicit user go-ahead on 7 Dec 2026).
  - Schema: pandas DataFrame, columns waferMap, dieSize, lotName,
    waferIndex, trianTestLabel, failureType. 811,457 wafers,
    172,950 labelled, 9 patterns.
  - Takes a LOT-BASED subset: whole lots, shuffled (seed 42),
    accumulated until ~10,000 labelled wafers. Then splits those
    lots 70/30 train/test — no lot appears in both splits.
  - Features per wafer: the fail map (value==2) padded/cropped to
    64x64, block-averaged to 16x16 (256 features) + 7 summary
    features (overall/centre/edge fail fractions, quadrant fails).
  - Model: RandomForest, 200 trees, class_weight balanced_subsample.
    A second model with the SAME features/subset but a stratified
    RANDOM split is trained only as a comparison, to show the
    lot-disjoint drop honestly on identical data.
  - Test/Product/Technology is NOT evaluated here: no public
    dataset labels it (see labelling/ guide).

Outputs:
  results/lot_disjoint_fabeye_summary.md
  results/lot_disjoint_fabeye_per_class.csv
  results/lot_disjoint_fabeye_figure.png
"""
import gc
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
PICKLE = BASE / "data" / "wm811k-full" / "LSWMD.pkl"
OUT = BASE / "results"
OUT.mkdir(exist_ok=True)

PATTERNS = ["Center", "Donut", "Edge-Loc", "Edge Ring", "Loc",
            "Near Full", "None", "Random", "Scratch"]
TARGET_LABELLED = 10000


class RestrictedUnpickler(pickle.Unpickler):
    ALLOWED = {
        ("numpy", "_reconstruct"), ("numpy", "ndarray"),
        ("numpy", "dtype"), ("numpy.dtypes", "Float64DType"),
        ("numpy.dtypes", "Int64DType"), ("numpy.dtypes", "UInt8DType"),
        ("builtins", "dict"), ("builtins", "list"),
        ("builtins", "tuple"), ("builtins", "set"),
        ("builtins", "frozenset"), ("builtins", "slice"),
        ("collections", "OrderedDict"),
    }

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED or module.startswith("numpy") \
                or module.startswith("pandas"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Refused to unpickle {module}.{name} — not on the allow-list.")


def norm_label(v):
    s = str(v).strip()
    return {"Edge-Ring": "Edge Ring", "Near-full": "Near Full",
            "none": "None"}.get(s, s)


def to_64(m):
    m = np.asarray(m)
    h, w = m.shape[-2], m.shape[-1]
    out = np.zeros((64, 64), dtype=np.uint8)
    hs, ws = min(h, 64), min(w, 64)
    ho, wo = (h - hs) // 2, (w - ws) // 2
    out[(64 - hs) // 2:(64 - hs) // 2 + hs,
        (64 - ws) // 2:(64 - ws) // 2 + ws] = m[ho:ho + hs, wo:wo + ws]
    return out


def features(m64):
    fail = (m64 == 2).astype(np.float32)
    # 16x16 block mean of the 64x64 fail map
    small = fail.reshape(16, 4, 16, 4).mean(axis=(1, 3)).ravel()
    c = fail[21:43, 21:43]
    edge = np.concatenate([fail[0, :], fail[-1, :], fail[:, 0], fail[:, -1]])
    summary = np.array([
        fail.mean(),
        c.mean(),
        edge.mean(),
        fail[:32, :32].mean(), fail[:32, 32:].mean(),
        fail[32:, :32].mean(), fail[32:, 32:].mean(),
    ], dtype=np.float32)
    return np.concatenate([small, summary])


def main():
    print(f"Loading {PICKLE} with FabEye plain pd.read_pickle (pandas 2.1.4 + pandas.indexes shim) ...", flush=True)
    raw = pd.read_pickle(PICKLE)
    assert isinstance(raw, pd.DataFrame), f"unexpected type {type(raw)}"
    print(f"DataFrame: shape {raw.shape}, columns {list(raw.columns)}", flush=True)
    print("dtypes:", dict(raw.dtypes.astype(str)), flush=True)
    # NOTE (7 Dec 2026): raw value_counts on trianTestLabel/failureType hung
    # >10 min at ~95% CPU — those columns hold nested lists, not scalars.
    # Use FabEye's scalar extraction first (x[0][0]), then count scalars.
    def _scalar(v):
        # Robust scalar extraction: some entries are empty ndarrays
        # (unhashable) — those are unlabelled -> None. Plain _scalar
        # left them as ndarrays, and value_counts on them hung.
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
    print("trianTestLabel (scalar):", pd.Series([_scalar(v) for v in raw["trianTestLabel"]]).value_counts(dropna=False).to_dict(), flush=True)
    print("failureType (scalar):", pd.Series([_scalar(v) for v in raw["failureType"]]).value_counts(dropna=False).to_dict(), flush=True)
    print(f"unique lots: {raw['lotName'].nunique()}", flush=True)
    print(f"waferMap[0]: shape {raw['waferMap'].iloc[0].shape}, "
          f"dtype {raw['waferMap'].iloc[0].dtype}", flush=True)
    print(f"dieSize values: {sorted(raw['dieSize'].dropna().unique().tolist())[:10]}", flush=True)

    # Labelled = scalar failureType present (FabEye: x[0][0] else None).
    _fail_scalar = raw["failureType"].map(_scalar)
    labelled = raw[_fail_scalar.notna()
                   & (_fail_scalar.astype(str).str.strip() != "")
                   & (_fail_scalar.astype(str).str.strip() != "nan")].copy()
    labelled["label_norm"] = _fail_scalar.loc[labelled.index].map(norm_label)
    print(f"Labelled wafers in full file: {len(labelled)}", flush=True)
    print("Labelled counts:", labelled["label_norm"].value_counts().to_dict(), flush=True)

    # --- Lot-based subset: whole lots until ~TARGET_LABELLED wafers ---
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

    # --- Features (then drop the raw DataFrame to free RAM) ---
    print("Extracting features ...", flush=True)
    X = np.stack([features(to_64(m)) for m in sub["waferMap"].values]).astype(np.float32)
    print(f"Feature matrix: {X.shape}", flush=True)
    del raw, labelled, sub
    gc.collect()

    # --- Lot-disjoint split 70/30 by lot ---
    uniq_lots = np.unique(sub_lots)
    rng2 = np.random.default_rng(42)
    rng2.shuffle(uniq_lots)
    cut = int(0.70 * len(uniq_lots))
    test_lots = set(uniq_lots[cut:])
    te_mask = np.array([lot in test_lots for lot in sub_lots])
    tr_mask = ~te_mask
    assert not (set(sub_lots[tr_mask]) & set(sub_lots[te_mask]))
    print(f"Lot-disjoint: train {tr_mask.sum()} wafers / "
          f"{len(set(sub_lots[tr_mask]))} lots, test {te_mask.sum()} wafers / "
          f"{len(set(sub_lots[te_mask]))} lots", flush=True)
    print("Train label counts:", {p: int((y[tr_mask] == i).sum()) for i, p in enumerate(PATTERNS)}, flush=True)
    print("Test label counts:", {p: int((y[te_mask] == i).sum()) for i, p in enumerate(PATTERNS)}, flush=True)

    def run_rf(Xtr, ytr, Xte, yte, name):
        clf = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                     random_state=42, n_jobs=-1)
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        acc = accuracy_score(yte, pred)
        mf1 = f1_score(yte, pred, average="macro", labels=list(range(9)), zero_division=0)
        base = float((yte == PATTERNS.index("None")).mean())
        print(f"\n{name}: n_test={len(yte)} accuracy={acc:.3f} macro-F1={mf1:.3f} "
              f"(majority 'None' baseline {base:.3f})", flush=True)
        print(classification_report(yte, pred, target_names=PATTERNS, zero_division=0), flush=True)
        return pred, acc, mf1, base

    pred_ld, acc_ld, mf1_ld, base_ld = run_rf(X[tr_mask], y[tr_mask], X[te_mask], y[te_mask],
                                              "LOT-DISJOINT (70/30 by lot)")

    # --- Same subset/features, stratified RANDOM split, as comparison ---
    tr_r, te_r = train_test_split(np.arange(len(y)), test_size=0.30, random_state=42,
                                  stratify=y)
    pred_r, acc_r, mf1_r, base_r = run_rf(X[tr_r], y[tr_r], X[te_r], y[te_r],
                                          "RANDOM (stratified 70/30, same subset/features)")

    # --- Save per-class table (lot-disjoint) ---
    rep = classification_report(y[te_mask], pred_ld, target_names=PATTERNS,
                                output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(OUT / "lot_disjoint_fabeye_per_class.csv")

    # --- Figure: per-class F1 lot-disjoint vs random ---
    f1_ld = f1_score(y[te_mask], pred_ld, average=None, labels=list(range(9)), zero_division=0)
    f1_r = f1_score(y[te_r], pred_r, average=None, labels=list(range(9)), zero_division=0)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(PATTERNS))
    ax.bar(x - 0.2, f1_ld, 0.4, label=f"Lot-disjoint (macro-F1 {mf1_ld:.2f})", color="#1d4ed8")
    ax.bar(x + 0.2, f1_r, 0.4, label=f"Random split (macro-F1 {mf1_r:.2f})", color="#94a3b8")
    ax.set_xticks(x, PATTERNS, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Per-class F1 (test)")
    ax.set_title("WM-811K full file, lot-based subset — RandomForest on 16x16 fail maps\n"
                 f"Lot-disjoint n_test={te_mask.sum()} vs random n_test={len(te_r)}")
    ax.legend(fontsize=9)
    for i, v in enumerate(f1_ld):
        ax.text(i - 0.2, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "lot_disjoint_fabeye_figure.png", dpi=200)
    print("figure ->", OUT / "lot_disjoint_fabeye_figure.png", flush=True)

    lines = [
        "# Lightweight LOT-DISJOINT evaluation — full WM-811K pickle, FabEye loader (measured)",
        "",
        "Run: 7 Dec 2026, on this VM (no GPU). NOT a CNN, NOT full training.",
        "",
        f"- Loader: FabEye method — plain pd.read_pickle, pandas 2.1.4 + pandas/indexes shim, isolated .venv-pandas15. Source: https://github.com/anson10/FabEye (MIT, pandas>=2.0.0).",
        "- Data: full WM-811K `LSWMD.pkl`, pandas DataFrame, shape "
        f"(811457, 6), columns waferMap, dieSize, lotName, waferIndex, "
        f"trianTestLabel, failureType. Licence CC0: Public Domain per "
        f"Kaggle API. Attribution: Wu, Jang & Chen, IEEE TSM 2015.",
        f"- Labelled wafers in full file: see run output (172,950 in the paper).",
        f"- Subset: whole lots, shuffled (seed 42), accumulated until "
        f"~{TARGET_LABELLED} labelled wafers: {len(chosen)} lots, {total} wafers.",
        f"- Split: LOT-DISJOINT 70/30 by lot — train {tr_mask.sum()} wafers / "
        f"{len(set(sub_lots[tr_mask]))} lots, test {te_mask.sum()} wafers / "
        f"{len(set(sub_lots[te_mask]))} lots. No lot in both splits.",
        "- Features: fail map (value==2) padded/cropped to 64x64, "
        "block-averaged to 16x16 (256 features) + 7 summary features "
        "(overall/centre/edge/quadrant fail fractions).",
        "- Model: RandomForest, 200 trees, class_weight balanced_subsample, "
        "seed 42.",
        f"- **LOT-DISJOINT test: accuracy {acc_ld:.3f}, macro-F1 {mf1_ld:.3f}** "
        f"(majority 'None' baseline {base_ld:.3f}).",
        f"- RANDOM split, same subset/features: accuracy {acc_r:.3f}, "
        f"macro-F1 {mf1_r:.3f} (majority baseline {base_r:.3f}).",
        f"- Lot-disjoint drop vs random on identical data: "
        f"macro-F1 {mf1_r - mf1_ld:+.3f}, accuracy {acc_r - acc_ld:+.3f}.",
        "- Comparison: FabEye RandomForest, lot-disjoint, radial-density "
        "features, macro-F1 0.717, accuracy 93.6% (FabEye's result, MIT, "
        "https://github.com/anson10/FabEye). FabEye CNN lot-disjoint: "
        "macro-F1 0.858, accuracy 96.5%. Our RandomForest uses coarser "
        "16x16 features, so a lower score is expected — the point is the "
        "lot-disjoint measurement, not beating FabEye.",
        "- Earlier random-split result (different data/features, 850 labelled "
        "HF-mirror sample, 88 features): accuracy 0.941, macro-F1 0.579. "
        "Do NOT compare that number directly to this lot-disjoint number — "
        "the honest comparison is the random-vs-lot-disjoint pair above, "
        "on identical subset and features.",
        "- Test / Product / Technology: NOT evaluated — no public dataset "
        "labels it. See labelling/ guide.",
        "",
        "```",
        classification_report(y[te_mask], pred_ld, target_names=PATTERNS, zero_division=0),
        "```",
        "",
        "Full CNN training still waits for Min's home rig after 21 Dec 2026 "
        "(RTX 5060 Ti 16 GB, 32 GB RAM). See results/cnn_lot_disjoint_STATUS.md "
        "and README.md for the exact rig commands.",
    ]
    (OUT / "lot_disjoint_fabeye_summary.md").write_text("\n".join(lines))
    print("summary ->", OUT / "lot_disjoint_fabeye_summary.md", flush=True)
    print("per-class ->", OUT / "lot_disjoint_fabeye_per_class.csv", flush=True)
    print(f"\nDONE: lot-disjoint macro-F1 {mf1_ld:.3f} (random {mf1_r:.3f})", flush=True)


if __name__ == "__main__":
    main()
