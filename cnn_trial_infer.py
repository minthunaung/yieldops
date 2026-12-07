#!/usr/bin/env python3
"""Run the Kaggle-trained CNN (state_dict, loaded with weights_only=True)
on the balanced lot-disjoint test sample extracted by cnn_trial_sample.py.
Writes results/cnn_test_trial_cases.json + prints measured metrics."""
import time, json
import numpy as np
import torch, torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score

BASE = "/home/hatch/workspace/aiml-yield-public-demo"
PATTERNS = ["Center", "Donut", "Edge-Loc", "Edge Ring", "Loc", "Near Full", "None", "Random", "Scratch"]

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3,32), block(32,64), block(64,128), block(128,128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 9))
    def forward(self, x): return self.head(self.features(x))

t0 = time.time()
d = np.load(f"{BASE}/results/cnn_trial_sample.npz", allow_pickle=True)
X, maps16, y = d["X64"], d["maps16"], d["y"]
lots, orig_idx = d["lots"], d["orig_idx"]
wafer_idx = d["wafer_idx"]
print(f"sample: {len(y)} wafers, X {X.shape}", flush=True)

model = CNN()
sd = torch.load(f"{BASE}/results/cnn_lot_disjoint.pt", map_location="cpu", weights_only=True)
print("state_dict keys:", sorted(sd.keys()), flush=True)
model.load_state_dict(sd)
model.eval()

# one-hot 3-channel, batched
probs = []
with torch.no_grad():
    for i in range(0, len(X), 32):
        xb = torch.from_numpy(np.eye(3, dtype=np.float32)[X[i:i+32].astype(np.int64)].transpose(0, 3, 1, 2))
        probs.append(torch.softmax(model(xb), dim=1).numpy())
probs = np.concatenate(probs)
pred = probs.argmax(1)
print(f"inference done in {time.time()-t0:.1f}s", flush=True)

acc = accuracy_score(y, pred)
mf1 = f1_score(y, pred, average="macro", labels=list(range(9)), zero_division=0)
print(f"SAMPLE: n={len(y)} accuracy={acc:.3f} macro-F1={mf1:.3f}", flush=True)
print(classification_report(y, pred, labels=list(range(9)), target_names=PATTERNS, zero_division=0), flush=True)
for c in range(9):
    m = y == c
    print(f"  {PATTERNS[c]}: n={int(m.sum())} acc={float((pred[m]==c).mean()):.3f}", flush=True)

cases = []
for i in range(len(y)):
    top3 = probs[i].argsort()[::-1][:3]
    cases.append({
        "case_id": f"C{i+1:03d}",
        "wafer_id": int(orig_idx[i]),
        "lot": str(lots[i]),
        "wafer_idx_in_lot": str(wafer_idx[i]),
        "true_label": PATTERNS[int(y[i])],
        "true_class": int(y[i]),
        "pred_label": PATTERNS[int(pred[i])],
        "pred_class": int(pred[i]),
        "confidence": round(float(probs[i][pred[i]]), 4),
        "correct": bool(pred[i] == y[i]),
        "top3": [{"label": PATTERNS[int(j)], "prob": round(float(probs[i][j]), 4)} for j in top3],
        "map16": maps16[i].tolist(),  # 16x16 fail counts 0..16 per 4x4 block
    })

out = {
    "meta": {
        "source": "WM-811K (CC0, Wu, Jang & Chen, IEEE TSM 2015), real public data",
        "model": "4-block CNN, trained on Kaggle free GPU (2x T4, 10 epochs), lot-disjoint",
        "class_order": PATTERNS,
        "split": "lot-disjoint 70/15/15 by lot, reproduced exactly from gpu/train_cnn_kaggle.py (SEED=42, best of seeds 0-19); test 25,518 wafers / 1,615 lots; sample is 20/class from that test set (Near Full 20 of 21 available)",
        "sample_n": len(y),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(mf1), 4),
        "full_run_reference": "Kaggle full run: accuracy 0.924, macro-F1 0.740, n=25,518",
        "map16_note": "map16 is a 16x16 downsample of the 64x64 wafer map: each cell = fail count (value==2) in its 4x4 block, 0..16. Values in original map: 0=background, 1=pass, 2=fail.",
        "note": "True label is the WM-811K wafer-map pattern only. No Test/Product/Technology ground truth exists for these wafers; do not present pattern prediction as a bucket label.",
    },
    "cases": cases,
}
with open(f"{BASE}/results/cnn_test_trial_cases.json", "w") as f:
    json.dump(out, f, separators=(",", ":"))
import os
print("wrote results/cnn_test_trial_cases.json", os.path.getsize(f"{BASE}/results/cnn_test_trial_cases.json"), "bytes", flush=True)
