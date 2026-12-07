#!/usr/bin/env python3
"""
RF — LOT-DISJOINT evaluation on the FULL WM-811K pickle, FabEye-style features.

Reuses lot_disjoint_fabeye.py EXACTLY for:
  - loader: plain pd.read_pickle, pandas 2.1.4 venv (.venv-pandas15)
  - scalar label extraction (_scalar, norm_label), PATTERNS order
  - LOT-BASED subset: whole lots shuffled seed 42 until ~10,000 labelled
    wafers (637 lots), then 70/30 split of those lots (seed 42)
    -> train 6,741 / 445 lots, test 3,259 / 192 lots, no lot in both
  - to_64() padding/cropping and the v1 feature block (16x16 block-averaged
    fail map, 256, + 7 summary features)

Upgrades features (v2), all computed from the 64x64 fail map (value==2):
  - radial profile: fail fraction in 8 concentric rings (radius 0-32 px,
    4 px per ring), denominator = wafer pixels (value != 0) in the ring
  - angular profile: fail fraction in 8 sectors (45 deg each) around the
    wafer centre, denominator = wafer pixels in the sector
  - spatial stats (10): centre fail (r<=8), edge fail (r>26),
    mid-annulus fail (20<r<=28), corner fail (four 12x12 corners),
    max 16x16 block mean, std of block means, number of connected fail
    clusters (4-connectivity on 16x16 blocks with mean > 0.25),
    largest-cluster share of failing blocks, radial contrast
    (ring max - ring min), angular contrast (sector max - sector min)

Model: RandomForest, 300 trees, class_weight balanced_subsample, seed 42.

Outputs:
  results/wm811k_rf.joblib
  results/wm811k_rf.txt
  results/rf_summary.md
  results/rf_per_class.csv
"""
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             f1_score)
import joblib

BASE = Path(__file__).resolve().parent
PICKLE = BASE / "data" / "wm811k-full" / "LSWMD.pkl"
OUT = BASE / "results"
OUT.mkdir(exist_ok=True)

PATTERNS = ["Center", "Donut", "Edge-Loc", "Edge Ring", "Loc",
            "Near Full", "None", "Random", "Scratch"]
TARGET_LABELLED = 10000

# ---- geometry grids, built once (64x64) ----
_yy, _xx = np.mgrid[0:64, 0:64].astype(np.float64)
_cx = _cy = 31.5
_dx, _dy = _xx - _cx, _yy - _cy
_R = np.hypot(_dx, _dy)
_RING = np.clip((_R / 4.0).astype(np.int64), 0, 7)          # 8 rings, 4 px each
_ANG = np.arctan2(_dy, _dx)                                  # -pi..pi
_SECTOR = np.clip((((_ANG + np.pi) / (2 * np.pi)) * 8).astype(np.int64), 0, 7)
_CENTRE = _R <= 8
_EDGE = _R > 26
_MIDANN = (_R > 20) & (_R <= 28)
_CORNER = np.zeros((64, 64), dtype=bool)
_CORNER[:12, :12] = True
_CORNER[:12, -12:] = True
_CORNER[-12:, :12] = True
_CORNER[-12:, -12:] = True
_RING_F = _RING.ravel()
_SECTOR_F = _SECTOR.ravel()
_CENTRE_F = _CENTRE.ravel()
_EDGE_F = _EDGE.ravel()
_MIDANN_F = _MIDANN.ravel()
_CORNER_F = _CORNER.ravel()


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


def _frac(mask, fail_f, wafer_f):
    d = wafer_f[mask].sum()
    return float(fail_f[mask].sum() / d) if d > 0 else 0.0


def _n_clusters(blocks, thresh=0.25):
    """4-connected components of blocks with mean > thresh (16x16 grid)."""
    hot = blocks > thresh
    if not hot.any():
        return 0, 0.0
    seen = np.zeros((16, 16), dtype=bool)
    n = 0
    largest = 0
    for i in range(16):
        for j in range(16):
            if hot[i, j] and not seen[i, j]:
                n += 1
                size = 0
                stack = [(i, j)]
                seen[i, j] = True
                while stack:
                    a, b = stack.pop()
                    size += 1
                    for na, nb in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)):
                        if 0 <= na < 16 and 0 <= nb < 16 and hot[na, nb] and not seen[na, nb]:
                            seen[na, nb] = True
                            stack.append((na, nb))
                largest = max(largest, size)
    return n, largest / float(hot.sum())


def features(m64):
    fail = (m64 == 2).astype(np.float32)
    wafer = (m64 != 0).astype(np.float32)
    fail_f, wafer_f = fail.ravel(), wafer.ravel()
    # --- v1 block: 16x16 block means (256) ---
    small = fail.reshape(16, 4, 16, 4).mean(axis=(1, 3))
    small_f = small.ravel()
    # --- v1 summary (7) ---
    c = fail[21:43, 21:43]
    edge = np.concatenate([fail[0, :], fail[-1, :], fail[:, 0], fail[:, -1]])
    summary = np.array([
        fail.mean(),
        c.mean(),
        edge.mean(),
        fail[:32, :32].mean(), fail[:32, 32:].mean(),
        fail[32:, :32].mean(), fail[32:, 32:].mean(),
    ], dtype=np.float32)
    # --- radial profile (8): fail fraction per ring, wafer-masked ---
    ring_fail = np.bincount(_RING_F, weights=fail_f, minlength=8)
    ring_tot = np.bincount(_RING_F, weights=wafer_f, minlength=8)
    radial = np.where(ring_tot > 0, ring_fail / np.maximum(ring_tot, 1), 0.0)
    # --- angular profile (8): fail fraction per sector, wafer-masked ---
    sec_fail = np.bincount(_SECTOR_F, weights=fail_f, minlength=8)
    sec_tot = np.bincount(_SECTOR_F, weights=wafer_f, minlength=8)
    angular = np.where(sec_tot > 0, sec_fail / np.maximum(sec_tot, 1), 0.0)
    # --- spatial stats (10) ---
    n_cl, largest_share = _n_clusters(small)
    stats = np.array([
        _frac(_CENTRE_F, fail_f, wafer_f),      # centre fail r<=8
        _frac(_EDGE_F, fail_f, wafer_f),        # edge fail r>26
        _frac(_MIDANN_F, fail_f, wafer_f),      # mid-annulus 20<r<=28
        _frac(_CORNER_F, fail_f, wafer_f),      # corner fail (4x 12x12)
        float(small_f.max()),                   # max block fail
        float(small_f.std()),                   # std of block means
        float(n_cl),                            # connected fail clusters
        float(largest_share),                   # largest cluster share
        float(radial.max() - radial.min()),     # radial contrast
        float(angular.max() - angular.min()),   # angular contrast
    ], dtype=np.float32)
    return np.concatenate([small_f, summary, radial.astype(np.float32),
                           angular.astype(np.float32), stats])


FEATURE_NAMES = (
    [f"block_{r:02d}_{c:02d}" for r in range(16) for c in range(16)]
    + ["fail_overall", "fail_centre22", "fail_edge", "fail_q_tl", "fail_q_tr",
       "fail_q_bl", "fail_q_br"]
    + [f"radial_ring{i}" for i in range(8)]
    + [f"angular_sector{i}" for i in range(8)]
    + ["centre_r8", "edge_r26", "mid_annulus_20_28", "corner_12x12",
       "max_block", "std_block", "n_clusters", "largest_cluster_share",
       "radial_contrast", "angular_contrast"]
)
assert len(FEATURE_NAMES) == 256 + 7 + 8 + 8 + 10 == 289


def main():
    print(f"Loading {PICKLE} with pd.read_pickle (pandas 2.1.4 venv) ...", flush=True)
    raw = pd.read_pickle(PICKLE)
    assert isinstance(raw, pd.DataFrame), f"unexpected type {type(raw)}"
    print(f"DataFrame: shape {raw.shape}, columns {list(raw.columns)}", flush=True)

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

    _fail_scalar = raw["failureType"].map(_scalar)
    labelled = raw[_fail_scalar.notna()
                   & (_fail_scalar.astype(str).str.strip() != "")
                   & (_fail_scalar.astype(str).str.strip() != "nan")].copy()
    labelled["label_norm"] = _fail_scalar.loc[labelled.index].map(norm_label)
    print(f"Labelled wafers in full file: {len(labelled)}", flush=True)
    print("Labelled counts:", labelled["label_norm"].value_counts().to_dict(), flush=True)

    # --- Lot-based subset: identical to v1 (seed 42, ~10,000) ---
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

    print("Extracting v2 features ...", flush=True)
    X = np.stack([features(to_64(m)) for m in sub["waferMap"].values]).astype(np.float32)
    print(f"Feature matrix: {X.shape} (expected (10000, 289))", flush=True)
    del raw, labelled, sub
    gc.collect()

    # --- Lot-disjoint split 70/30 by lot, identical to v1 (seed 42) ---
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

    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                 random_state=42, n_jobs=-1)
    clf.fit(X[tr_mask], y[tr_mask])
    pred = clf.predict(X[te_mask])
    acc = accuracy_score(y[te_mask], pred)
    mf1 = f1_score(y[te_mask], pred, average="macro", labels=list(range(9)), zero_division=0)
    base = float((y[te_mask] == PATTERNS.index("None")).mean())
    print(f"\nRF LOT-DISJOINT: n_test={len(y[te_mask])} accuracy={acc:.3f} "
          f"macro-F1={mf1:.3f} (majority 'None' baseline {base:.3f})", flush=True)
    report = classification_report(y[te_mask], pred, target_names=PATTERNS, zero_division=0)
    print(report, flush=True)

    # --- Save model + per-class table ---
    joblib.dump(clf, OUT / "wm811k_rf.joblib")
    rep = classification_report(y[te_mask], pred, target_names=PATTERNS,
                                output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(OUT / "rf_per_class.csv")
    f1 = f1_score(y[te_mask], pred, average=None, labels=list(range(9)), zero_division=0)

    # v1 numbers (measured 7 Dec 2026, results/lot_disjoint_fabeye_summary.md)
    v1 = {"acc": 0.923, "mf1": 0.420,
          "f1": {"Center": 0.69, "Donut": 0.29, "Edge-Loc": 0.00, "Edge Ring": 0.85,
                 "Loc": 0.00, "Near Full": 0.33, "None": 0.96, "Random": 0.67,
                 "Scratch": 0.00}}
    import sklearn
    txt = (
        "wm811k_rf.joblib\n"
        "Model: RandomForestClassifier, 300 trees, class_weight=balanced_subsample, random_state=42\n"
        "Dataset: WM-811K wafer maps (Kaggle qingyi/wm811k-wafer-map, CC0 Public Domain), 811,457 maps / 172,950 labelled / 9 patterns; subset 637 whole lots, 10,000 labelled wafers\n"
        f"Split: lot-disjoint 70/30 by lot, seed 42 (train {tr_mask.sum()} wafers / {len(set(sub_lots[tr_mask]))} lots, test {te_mask.sum()} / {len(set(sub_lots[te_mask]))} lots)\n"
        f"Headline metric (full measured run): lot-disjoint accuracy {acc:.3f}, macro-F1 {mf1:.3f} (majority 'None' baseline {base:.3f}); v1 (200 trees, 263 features): accuracy 0.923, macro-F1 0.420\n"
        "Features: 289 features: fail map (value==2) padded/cropped to 64x64, block-averaged to 16x16 (256) + 7 summary (overall/centre/edge/quadrant fail fractions) + 8 radial rings (fail fraction by distance from centre, wafer-masked) + 8 angular sectors (45 deg each, wafer-masked) + 10 spatial stats (centre r<=8, edge r>26, mid-annulus 20<r<=28, corner 12x12, max block, std block, connected fail clusters >0.25, largest-cluster share, radial contrast, angular contrast). Build with rf_lot_disjoint.features(to_64(waferMap)). Classes in order: Center, Donut, Edge-Loc, Edge Ring, Loc, Near Full, None, Random, Scratch.\n"
        f"Load: joblib.load('wm811k_rf.joblib') — scikit-learn {sklearn.__version__}, joblib {joblib.__version__}, numpy {np.__version__}. Single-label: clf.predict(X) = class index into the class order above; clf.predict_proba(X) per-class probabilities.\n"
    )
    (OUT / "wm811k_rf.txt").write_text(txt)
    print(txt, flush=True)

    rows = ["| Pattern | F1 | test support |",
            "|---|---|---|---|---|"]
    for i, p in enumerate(PATTERNS):
        rows.append(f"| {p} | {f1[i]:.2f} | {v1['f1'][p]:.2f} | {f1[i] - v1['f1'][p]:+.2f} | {int((y[te_mask] == i).sum())} |")
    lines = [
        "# RF — WM-811K lot-disjoint, FabEye-style features (measured)",
        "",
        "Run: 8 Dec 2026, on this VM (no GPU, CPU only, local). Same subset/split as v1.",
        "",
        "- Loader: plain pd.read_pickle, pandas 2.1.4 venv (.venv-pandas15), same as lot_disjoint_fabeye.py.",
        "- Data: full WM-811K `LSWMD.pkl`, DataFrame (811457, 6), columns waferMap, dieSize, lotName, waferIndex, trianTestLabel, failureType. Licence CC0 Public Domain. Attribution: Wu, Jang & Chen, IEEE TSM 2015.",
        f"- Subset: whole lots, shuffled (seed 42), accumulated until ~{TARGET_LABELLED} labelled wafers: {len(chosen)} lots, {total} wafers.",
        f"- Split: LOT-DISJOINT 70/30 by lot — train {tr_mask.sum()} wafers / {len(set(sub_lots[tr_mask]))} lots, test {te_mask.sum()} wafers / {len(set(sub_lots[te_mask]))} lots. No lot in both splits. Identical lots/wafer counts to v1.",
        "- Features (289 total):",
        "  - 256: 16x16 block-averaged fail map (value==2, padded/cropped to 64x64) — same as v1.",
        "  - 7: summary — overall, centre 22x22, edge, 4 quadrants — same as v1.",
        "  - 8 radial: fail fraction in concentric rings (radius 0-32 px, 4 px/ring); denominator = wafer pixels (value != 0) in the ring, 0 if none.",
        "  - 8 angular: fail fraction in 45-degree sectors around the wafer centre; denominator = wafer pixels in the sector, 0 if none.",
        "  - 10 spatial stats: centre fail (r<=8), edge fail (r>26), mid-annulus fail (20<r<=28), corner fail (four 12x12 corners), max 16x16 block mean, std of block means, connected fail clusters (4-connectivity on 16x16 blocks with mean > 0.25), largest-cluster share of failing blocks, radial contrast (ring max - min), angular contrast (sector max - min).",
        "- Model: RandomForest, 300 trees, class_weight balanced_subsample, seed 42, n_jobs=-1.",
        f"- **RF LOT-DISJOINT test: accuracy {acc:.3f}, macro-F1 {mf1:.3f}** (majority 'None' baseline {base:.3f}).",
        f"- v1 (200 trees, 263 features, same subset/split): accuracy 0.923, macro-F1 0.420.",
        f"- Change vs v1: accuracy {acc - v1['acc']:+.3f}, macro-F1 {mf1 - v1['mf1']:+.3f}.",
        "- Comparison: FabEye RandomForest, lot-disjoint, radial-density features, macro-F1 0.717, accuracy 93.6% (FabEye's result, MIT, https://github.com/anson10/FabEye). FabEye CNN lot-disjoint: macro-F1 0.858, accuracy 96.5%.",
        "- Test / Product / Technology: NOT evaluated — no public dataset labels it. See labelling/ guide.",
        "",
        "## Per-class F1 (test, n=3259)",
        "",
    ] + rows + [
        "",
        "```",
        report,
        "```",
        "",
        "Model file: results/wm811k_rf.joblib (see results/wm811k_rf.txt for load line and versions). Script: rf_lot_disjoint.py.",
    ]
    (OUT / "rf_summary.md").write_text("\n".join(lines))
    print("summary ->", OUT / "rf_summary.md", flush=True)
    print(f"\nDONE: RF lot-disjoint accuracy {acc:.3f}, macro-F1 {mf1:.3f}", flush=True)


if __name__ == "__main__":
    main()
