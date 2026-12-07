#!/usr/bin/env python3
# CNN -- WM-811K lot-disjoint, Kaggle free GPU (T4 x2).
# Changes vs the earlier run (accuracy 0.924, macro-F1 0.740, 10 epochs, 4-block CNN, no augmentation):
#  - augmentation: random 90-degree rotations + horizontal/vertical flips, training wafers only
#    (wafer patterns are rotation-invariant)
#  - class-balanced sampling (WeightedRandomSampler) + class-weighted loss (rare classes
#    Scratch, Donut, Near Full)
#  - deeper network: 5-block CNN (3->32->64->128->256->256) vs the earlier 4-block
#  - 25 epochs, AdamW, cosine LR, early stopping on val macro-F1 (patience 5), best checkpoint saved
# Split is IDENTICAL to the earlier run (SEED=42, best of GroupShuffleSplit seeds 0-19 by the same
# split_score) so scores are directly comparable.
# Run smoke first: SMOKE_TEST=True (~5,000 wafers, 2 epochs). Full: SMOKE_TEST=False (25 epochs).

# --- Config: flip SMOKE_TEST to False for the full run ---
SMOKE_TEST = True          # True: ~5,000 wafers, 2 epochs -- run this FIRST
EPOCHS = 2 if SMOKE_TEST else 25
BATCH = 128
MAX_WAFERS_SMOKE = 5000
SEED = 42
PATIENCE = 5               # early stopping on val macro-F1

import os, glob, time, json, gc, sys
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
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
# NOTE: identical to the earlier run -- same SEED, same best-of-20 split_score, same train/val/test.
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


# --- CNN: 5 blocks, augmentation, balanced sampler, AdamW + cosine, early stopping ---
class WaferDS(Dataset):
    def __init__(self, X, y, augment=False):
        self.X, self.y, self.augment = X, y, augment
        self.rng = np.random.default_rng(SEED)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        arr = self.X[i].astype(np.int64)
        t = torch.from_numpy(np.eye(3, dtype=np.float32)[arr].transpose(2, 0, 1))
        if self.augment:
            k = int(self.rng.integers(0, 4))
            if k: t = torch.rot90(t, k, dims=(1, 2))
            if self.rng.random() < 0.5: t = torch.flip(t, dims=(2,))
            if self.rng.random() < 0.5: t = torch.flip(t, dims=(1,))
        return t, int(self.y[i])

class CNNv2(nn.Module):
    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        # 64 -> 32 -> 16 -> 8 -> 4 -> 2 after 5 pools; AdaptiveAvgPool makes head size-free
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256), block(256, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, 9))
    def forward(self, x): return self.head(self.features(x))

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, flush=True)
counts = np.bincount(y[tr_idx], minlength=9).astype(np.float32)
weights = torch.tensor(len(tr_idx) / (9 * np.maximum(counts, 1)), dtype=torch.float32)
print("train class counts:", {p: int(c) for p, c in zip(PATTERNS, counts)}, flush=True)
model = CNNv2().to(device)
print(f"model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M (earlier 4-block was ~0.9M)", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
# Balanced sampler: each training wafer sampled with prob ~ 1 / count of its class
sample_weights = 1.0 / np.maximum(counts[y[tr_idx]], 1)
sampler = WeightedRandomSampler(torch.tensor(sample_weights, dtype=torch.float64),
                                num_samples=len(tr_idx), replacement=True)
tr_dl = DataLoader(WaferDS(X[tr_idx], y[tr_idx], augment=True), batch_size=BATCH,
                   sampler=sampler, num_workers=2, pin_memory=True)
va_dl = DataLoader(WaferDS(X[va_idx], y[va_idx]), batch_size=BATCH, shuffle=False, num_workers=2)

OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
os.makedirs(OUT, exist_ok=True)
BEST_PT = os.path.join(OUT, "cnn_lot_disjoint_best.pt")

t0 = time.time(); best_f1, best_epoch, stale = -1.0, -1, 0
for epoch in range(EPOCHS):
    model.train(); tot, n = 0.0, 0
    for xb, yb in tr_dl:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step()
        tot += loss.item() * len(yb); n += len(yb)
    sched.step()
    model.eval(); pv = []
    with torch.no_grad():
        for xb, _ in va_dl: pv.extend(model(xb.to(device)).argmax(1).cpu().numpy())
    vf1 = f1_score(y[va_idx], np.array(pv), average="macro", labels=list(range(9)), zero_division=0)
    print(f"epoch {epoch+1}/{EPOCHS} train loss {tot/n:.4f} val macro-F1 {vf1:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    if vf1 > best_f1:
        best_f1, best_epoch, stale = vf1, epoch + 1, 0
        torch.save(model.state_dict(), BEST_PT)
        print(f"  new best val macro-F1 {best_f1:.3f} (epoch {best_epoch}) -- checkpoint saved", flush=True)
    else:
        stale += 1
        if stale >= PATIENCE:
            print(f"Early stopping: no val improvement for {PATIENCE} epochs (best {best_f1:.3f} at epoch {best_epoch})", flush=True)
            break
print(f"Training done in {(time.time()-t0)/60:.1f} min; best val macro-F1 {best_f1:.3f} at epoch {best_epoch}", flush=True)
model.load_state_dict(torch.load(BEST_PT, map_location=device, weights_only=True))
print("Restored best checkpoint for test evaluation.", flush=True)


# --- Evaluate on lot-disjoint test set; save everything to /kaggle/working (or /content) ---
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
print(f"Earlier run comparison (same split): accuracy 0.924, macro-F1 0.740", flush=True)
print(classification_report(y_true, pred, labels=list(range(9)), target_names=PATTERNS, zero_division=0), flush=True)
print("Confusion matrix (rows=true, cols=pred):\n", confusion_matrix(y_true, pred, labels=list(range(9))), flush=True)
print("Comparison (cited, not ours until this run): FabEye CNN lot-disjoint macro-F1 0.858, accuracy 0.965 -- https://github.com/anson10/FabEye", flush=True)
rep = classification_report(y_true, pred, labels=list(range(9)), target_names=PATTERNS, output_dict=True, zero_division=0)
pd.DataFrame(rep).T.to_csv(os.path.join(OUT, "cnn_lot_disjoint_per_class.csv"))
np.save(os.path.join(OUT, "cnn_lot_disjoint_confusion.npy"),
        confusion_matrix(y_true, pred, labels=list(range(9))))
torch.save(model.state_dict(), os.path.join(OUT, "cnn_lot_disjoint.pt"))
summary = [
 "# WM-811K lot-disjoint CNN -- measured run (Kaggle free GPU)",
 "",
 "- Changes vs the earlier run (accuracy 0.924, macro-F1 0.740, same lot-disjoint split):",
 "  - augmentation: random 90-degree rotations + horizontal/vertical flips, training only",
 "  - class-balanced sampling (WeightedRandomSampler) + class-weighted loss",
 "  - deeper network: 5-block CNN (3->32->64->128->256->256) vs the earlier 4-block",
 "  - 25 epochs, AdamW, cosine LR, early stopping on val macro-F1 (patience 5), best checkpoint restored",
 f"- Smoke test: {SMOKE_TEST} | Epochs run: {EPOCHS} (best epoch {best_epoch}) | Batch: {BATCH} | Device: {device} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
 f"- Data: WM-811K LSWMD.pkl, labelled wafers used: {len(y)} from {len(set(lots))} lots (CC0, Wu, Jang & Chen, IEEE TSM 2015)",
 f"- Split: LOT-DISJOINT 70/15/15 by lot -- train {len(tr_idx)} / {len(set(lots[tr_idx]))} lots, val {len(va_idx)} / {len(set(lots[va_idx]))} lots, test {len(te_idx)} / {len(set(lots[te_idx]))} lots. No lot in two splits. Identical to the earlier run.",
 f"- Best val macro-F1: {best_f1:.3f} (epoch {best_epoch})",
 f"- **Test: accuracy {acc:.3f}, macro-F1 {mf1:.3f}** (majority 'None' baseline {base:.3f}).",
 "- Comparison: earlier run accuracy 0.924, macro-F1 0.740 (same split); FabEye CNN lot-disjoint macro-F1 0.858, accuracy 0.965 (FabEye's result, https://github.com/anson10/FabEye).",
 "", "```", classification_report(y_true, pred, labels=list(range(9)), target_names=PATTERNS, zero_division=0), "```",
]
open(os.path.join(OUT, "cnn_lot_disjoint_summary.md"), "w").write("\n".join(summary))
print("Saved to", OUT, ": cnn_lot_disjoint_summary.md, cnn_lot_disjoint_per_class.csv, cnn_lot_disjoint_confusion.npy, cnn_lot_disjoint.pt", flush=True)
