#!/usr/bin/env python3
# Standalone version of the Kaggle notebook. Set SMOKE_TEST below, run with a GPU.

# --- Config: flip SMOKE_TEST to False for the full run ---
SMOKE_TEST = True          # True: ~5,000 wafers, 2 epochs (a few minutes) -- run this FIRST
EPOCHS = 2 if SMOKE_TEST else 10
BATCH = 128
MAX_WAFERS_SMOKE = 5000
SEED = 42

import os, glob, time, json, gc, sys
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit

print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| count:", torch.cuda.device_count(), flush=True)
print("pandas", pd.__version__, flush=True)


# --- Locate the pickle ---
candidates = sorted(glob.glob("/kaggle/input/**/LSWMD.pkl", recursive=True)) + \
    sorted(glob.glob("/content/**/LSWMD.pkl", recursive=True)) + \
    ["/kaggle/input/wm811k-wafer-map/LSWMD.pkl", "/content/data/LSWMD.pkl"]
PICKLE = next((p for p in candidates if os.path.exists(p)), None)
assert PICKLE, f"LSWMD.pkl not found. Tried: {candidates}. Attach dataset qingyi/wm811k-wafer-map (Kaggle) or download it (Colab)."
print("Loading", PICKLE, flush=True)
t0 = time.time()
raw = pd.read_pickle(PICKLE)   # FabEye method: plain pd.read_pickle, pandas >= 2.0. Proven 7 Dec 2026: ~57 s on this file.
print(f"Loaded in {time.time()-t0:.0f}s: DataFrame shape {raw.shape}, columns {list(raw.columns)}", flush=True)
print("trianTestLabel / failureType are nested 1x1 arrays -- use _scalar() below, never raw value_counts (it hangs).", flush=True)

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

fail = raw["failureType"].map(_scalar)
lots_raw = raw["lotName"].map(_scalar)
print("failureType (scalar):", pd.Series(fail).value_counts(dropna=False).to_dict(), flush=True)
print("unique lots:", lots_raw.nunique(), flush=True)
print("waferMap[0]:", raw["waferMap"].iloc[0].shape, raw["waferMap"].iloc[0].dtype, flush=True)

PATTERNS = ["Center", "Donut", "Edge-Loc", "Edge Ring", "Loc", "Near Full", "None", "Random", "Scratch"]
def norm_label(s):
    return {"Edge-Ring": "Edge Ring", "Near-full": "Near Full", "none": "None"}.get(str(s).strip(), str(s).strip())

mask = fail.notna() & (fail.astype(str).str.strip() != "") & (fail.astype(str).str.strip() != "nan")
lab = raw[mask].copy()
lab["label_norm"] = fail[mask].map(norm_label)
lab["lot_str"] = lots_raw[mask].astype(str)
print(f"Labelled wafers: {len(lab)}", lab["label_norm"].value_counts().to_dict(), flush=True)


# --- Smoke subset (whole lots only) / full set, then lot-disjoint 70/15/15 ---
def to_64(m):
    m = np.asarray(m); h, w = m.shape[-2], m.shape[-1]
    out = np.zeros((64, 64), dtype=np.uint8)
    hs, ws = min(h, 64), min(w, 64); ho, wo = (h - hs)//2, (w - ws)//2
    out[(64-hs)//2:(64-hs)//2+hs, (64-ws)//2:(64-ws)//2+ws] = m[ho:ho+hs, wo:wo+ws]
    return out

if SMOKE_TEST:
    rng = np.random.default_rng(SEED); lots_u = lab["lot_str"].unique(); rng.shuffle(lots_u)
    counts = lab.groupby("lot_str").size(); chosen, total = [], 0
    for lot in lots_u:
        chosen.append(lot); total += int(counts[lot])
        if total >= MAX_WAFERS_SMOKE: break
    lab = lab[lab["lot_str"].isin(chosen)].reset_index(drop=True)
    print(f"SMOKE subset: {len(chosen)} lots, {len(lab)} labelled wafers", flush=True)

X = np.stack([to_64(m) for m in lab["waferMap"].values])
y = np.array([PATTERNS.index(v) for v in lab["label_norm"]])
lots = lab["lot_str"].values
print(f"X {X.shape} (uint8, {X.nbytes/1e6:.0f} MB)  label counts:", {p: int((y==i).sum()) for i,p in enumerate(PATTERNS)}, flush=True)
del raw, lab; gc.collect()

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
_, tr_idx, va_idx, te_idx = best
assert not (set(lots[tr_idx]) & set(lots[te_idx])) and not (set(lots[tr_idx]) & set(lots[va_idx])), "lot leak!"
print(f"Lot-disjoint split: train {len(tr_idx)} wafers / {len(set(lots[tr_idx]))} lots, "
      f"val {len(va_idx)} / {len(set(lots[va_idx]))} lots, test {len(te_idx)} / {len(set(lots[te_idx]))} lots", flush=True)


# --- CNN: 4 blocks, 64x64, 3-channel one-hot, class-weighted loss ---
class WaferDS(Dataset):
    def __init__(self, X, y): self.X, self.y = X, y
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        arr = self.X[i].astype(np.int64)
        return torch.from_numpy(np.eye(3, dtype=np.float32)[arr].transpose(2,0,1)), int(self.y[i])

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3,32), block(32,64), block(64,128), block(128,128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 9))
    def forward(self, x): return self.head(self.features(x))

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, flush=True)
counts = np.bincount(y[tr_idx], minlength=9).astype(np.float32)
weights = torch.tensor(len(tr_idx)/(9*np.maximum(counts,1)), dtype=torch.float32)
model = CNN().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
tr_dl = DataLoader(WaferDS(X[tr_idx], y[tr_idx]), batch_size=BATCH, shuffle=True, num_workers=2, pin_memory=True)
va_dl = DataLoader(WaferDS(X[va_idx], y[va_idx]), batch_size=BATCH, shuffle=False, num_workers=2)

t0 = time.time()
for epoch in range(EPOCHS):
    model.train(); tot, n = 0.0, 0
    for xb, yb in tr_dl:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step()
        tot += loss.item()*len(yb); n += len(yb)
    model.eval(); pv = []
    with torch.no_grad():
        for xb, _ in va_dl: pv.extend(model(xb.to(device)).argmax(1).cpu().numpy())
    print(f"epoch {epoch+1}/{EPOCHS} train loss {tot/n:.4f} val macro-F1 {f1_score(y[va_idx], np.array(pv), average='macro', zero_division=0):.3f}  ({time.time()-t0:.0f}s)", flush=True)
print(f"Training done in {(time.time()-t0)/60:.1f} min", flush=True)


# --- Evaluate on lot-disjoint test set; save everything to /kaggle/working (or /content) ---
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
os.makedirs(OUT, exist_ok=True)
te_dl = DataLoader(WaferDS(X[te_idx], y[te_idx]), batch_size=BATCH, shuffle=False, num_workers=2)
model.eval(); pred = []
with torch.no_grad():
    for xb, _ in te_dl: pred.extend(model(xb.to(device)).argmax(1).cpu().numpy())
pred = np.array(pred); y_true = y[te_idx]
acc = accuracy_score(y_true, pred)
mf1 = f1_score(y_true, pred, average="macro", labels=list(range(9)), zero_division=0)
base = float((y_true == PATTERNS.index("None")).mean())
print(f"\nLOT-DISJOINT TEST ({'SMOKE' if SMOKE_TEST else 'FULL'}): n={len(y_true)} wafers, {len(set(lots[te_idx]))} lots", flush=True)
print(f"accuracy={acc:.3f} macro-F1={mf1:.3f} (majority 'None' baseline accuracy={base:.3f})", flush=True)
print(classification_report(y_true, pred, labels=list(range(9)), target_names=PATTERNS, zero_division=0), flush=True)
print("Confusion matrix (rows=true, cols=pred):\n", confusion_matrix(y_true, pred, labels=list(range(9))), flush=True)
print("Comparison (cited, not ours until this run): FabEye CNN lot-disjoint macro-F1 0.858, accuracy 0.965 -- https://github.com/anson10/FabEye", flush=True)
rep = classification_report(y_true, pred, labels=list(range(9)), target_names=PATTERNS, output_dict=True, zero_division=0)
pd.DataFrame(rep).T.to_csv(os.path.join(OUT, "cnn_lot_disjoint_per_class.csv"))
torch.save(model.state_dict(), os.path.join(OUT, "cnn_lot_disjoint.pt"))
summary = [
 "# Full WM-811K lot-disjoint CNN -- measured run (Kaggle free GPU)",
 "", f"- Smoke test: {SMOKE_TEST} | Epochs: {EPOCHS} | Batch: {BATCH} | Device: {device} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
 f"- Data: WM-811K LSWMD.pkl, labelled wafers used: {len(y)} from {len(set(lots))} lots (CC0, Wu, Jang & Chen, IEEE TSM 2015)",
 f"- Split: LOT-DISJOINT 70/15/15 by lot -- train {len(tr_idx)} / {len(set(lots[tr_idx]))} lots, val {len(va_idx)} / {len(set(lots[va_idx]))} lots, test {len(te_idx)} / {len(set(lots[te_idx]))} lots. No lot in two splits.",
 f"- **Test: accuracy {acc:.3f}, macro-F1 {mf1:.3f}** (majority 'None' baseline {base:.3f}).",
 "- Comparison: FabEye CNN lot-disjoint macro-F1 0.858, accuracy 0.965 (FabEye's result, https://github.com/anson10/FabEye).",
 "", "```", classification_report(y_true, pred, labels=list(range(9)), target_names=PATTERNS, zero_division=0), "```",
]
open(os.path.join(OUT, "cnn_lot_disjoint_summary.md"), "w").write("\n".join(summary))
print("Saved to", OUT, ": cnn_lot_disjoint_summary.md, cnn_lot_disjoint_per_class.csv, cnn_lot_disjoint.pt", flush=True)
