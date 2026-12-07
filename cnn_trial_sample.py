#!/usr/bin/env python3
"""Extract a balanced lot-disjoint TEST sample from WM-811K, reproducing the
Kaggle notebook split exactly (SEED=42, GroupShuffleSplit search seeds 0-19).
Outputs: results/cnn_trial_sample.npz + results/cnn_trial_sample.csv
Uses only the pandas venv (no torch here)."""
import time, json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PICKLE = "/home/hatch/workspace/aiml-yield-public-demo/data/wm811k-full/LSWMD.pkl"
OUT = "/home/hatch/workspace/aiml-yield-public-demo/results"
SEED = 42
PATTERNS = ["Center", "Donut", "Edge-Loc", "Edge Ring", "Loc", "Near Full", "None", "Random", "Scratch"]

def _scalar(v):
    try:
        while isinstance(v, (list, tuple, np.ndarray)):
            if len(v) == 0:
                return None
            v = v[0]
    except Exception:
        return None
    if isinstance(v, np.ndarray):
        try: return v.item()
        except Exception: return str(v)
    if isinstance(v, np.str_): return str(v)
    return v

def norm_label(s):
    return {"Edge-Ring": "Edge Ring", "Near-full": "Near Full", "none": "None"}.get(str(s).strip(), str(s).strip())

def to_64(m):
    m = np.asarray(m); h, w = m.shape[-2], m.shape[-1]
    out = np.zeros((64, 64), dtype=np.uint8)
    hs, ws = min(h, 64), min(w, 64); ho, wo = (h - hs)//2, (w - ws)//2
    out[(64-hs)//2:(64-hs)//2+hs, (64-ws)//2:(64-ws)//2+ws] = m[ho:ho+hs, wo:wo+ws]
    return out

t0 = time.time()
raw = pd.read_pickle(PICKLE)
print(f"loaded {raw.shape} in {time.time()-t0:.0f}s", flush=True)
fail = raw["failureType"].map(_scalar)
lots_raw = raw["lotName"].map(_scalar)
wafer_idx = raw["waferIndex"].map(_scalar)
mask = fail.notna() & (fail.astype(str).str.strip() != "") & (fail.astype(str).str.strip() != "nan")
lab = raw[mask].copy()
lab["label_norm"] = fail[mask].map(norm_label)
lab["lot_str"] = lots_raw[mask].astype(str)
lab["wafer_idx"] = wafer_idx[mask]
print("labelled:", len(lab), lab["label_norm"].value_counts().to_dict(), flush=True)
print("waferMap value counts (first 1000):", np.unique(np.concatenate([np.asarray(m).ravel() for m in lab["waferMap"].values[:1000]]), return_counts=True), flush=True)

X = np.stack([to_64(m) for m in lab["waferMap"].values])
y = np.array([PATTERNS.index(v) for v in lab["label_norm"]])
lots = lab["lot_str"].values
orig_idx = lab.index.values
widx = lab["wafer_idx"].values
del raw, lab
import gc; gc.collect()

rng = np.random.default_rng(SEED); overall = np.bincount(y, minlength=9)/len(y)
def split_score(tr, te):
    return float(np.abs(np.bincount(y[tr], minlength=9)/len(tr)-overall).max() + np.abs(np.bincount(y[te], minlength=9)/len(te)-overall).max())
best = None
for seed in range(20):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr, rest = next(gss.split(X, y, groups=lots))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va, te = next(gss2.split(X[rest], y[rest], groups=lots[rest])); va, te = rest[va], rest[te]
    s = split_score(tr, te)
    if best is None or s < best[0]: best = (s, tr, va, te)
score, tr_idx, va_idx, te_idx = best
print(f"split score {score:.4f} train {len(tr_idx)}/{len(set(lots[tr_idx]))} lots, val {len(va_idx)}/{len(set(lots[va_idx]))}, test {len(te_idx)}/{len(set(lots[te_idx]))}", flush=True)
print("test per-class:", {PATTERNS[i]: int((y[te_idx]==i).sum()) for i in range(9)}, flush=True)
assert not (set(lots[tr_idx]) & set(lots[te_idx]))

# Balanced sample: 20 per class from TEST, random seed 42, Near Full capped at available
rng = np.random.default_rng(123)
chosen = []
for c in range(9):
    pool = te_idx[y[te_idx] == c]
    n = min(20, len(pool))
    chosen.extend(rng.choice(pool, size=n, replace=False).tolist())
    print(f"class {PATTERNS[c]}: pool {len(pool)}, sampled {n}", flush=True)
chosen = np.array(sorted(chosen))
print(f"sample total {len(chosen)}", flush=True)

# 16x16 downsample: for each 4x4 block of the 64x64 map, fraction of fail cells (value==2)
# stored as int 0..16 (fail count per block) — compact and drawable as SVG.
def down16(m64):
    b = (m64 == 2).reshape(16, 4, 16, 4).sum(axis=(1, 3))  # 0..16
    return b.astype(np.uint8)

maps16 = np.stack([down16(X[i]) for i in chosen])
np.savez_compressed(f"{OUT}/cnn_trial_sample.npz",
    X64=X[chosen], maps16=maps16, y=y[chosen],
    lots=lots[chosen], orig_idx=orig_idx[chosen], wafer_idx=np.array([str(v) for v in widx[chosen]]))
pd.DataFrame({
    "case_id": [f"C{i+1:03d}" for i in range(len(chosen))],
    "wafer_index": orig_idx[chosen],
    "lot": lots[chosen],
    "wafer_idx_in_lot": [str(v) for v in widx[chosen]],
    "true_label": [PATTERNS[v] for v in y[chosen]],
    "true_class": y[chosen],
}).to_csv(f"{OUT}/cnn_trial_sample.csv", index=False)
print(f"saved sample npz+csv, elapsed {time.time()-t0:.0f}s", flush=True)
