"""VCDiag LightGBM experiments — parameterized trainer for the
"beat the paper" attempts (baseline: top-1 0.8559 / top-3 0.9626,
test n=2,138; paper cited AES: 0.869 / 0.970).

Usage:
  .venv-vcdiag/bin/python vcdiag_train_lgbm_exp.py --out-dir results/vcdiag_train/exp_nocap \
      [--cap 0] [--n-estimators 100] [--learning-rate 0.1] \
      [--num-leaves 31] [--feature-fraction 1.0] [--min-data-in-leaf 20] \
      [--max-bin 255] [--class-weight balanced|none]

- Loads packaged final_data/train + test (float32), drops "instances",
  maps labels via opentitan.json label_mapping (7 classes).
- --cap 3000 reproduces the baseline (groupby head(3000)); --cap 0 = all rows.
- Saves model (.txt + .joblib), metrics JSON, classification report CSV,
  confusion matrix CSV + PNG into --out-dir.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, top_k_accuracy_score)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import class_weight

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "vcdiag-reference", "data", "final_data")

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True)
ap.add_argument("--cap", type=int, default=3000)
ap.add_argument("--n-estimators", type=int, default=100)
ap.add_argument("--learning-rate", type=float, default=0.1)
ap.add_argument("--num-leaves", type=int, default=31)
ap.add_argument("--feature-fraction", type=float, default=1.0)
ap.add_argument("--min-data-in-leaf", type=int, default=20)
ap.add_argument("--max-bin", type=int, default=255)
ap.add_argument("--class-weight", choices=["balanced", "none"],
                default="balanced")
args = ap.parse_args()

OUT = args.out_dir
os.makedirs(OUT, exist_ok=True)
t0 = time.time()


def load(split):
    X = pd.read_csv(os.path.join(DATA, split, "data.csv"),
                    index_col=0, dtype=np.float32)
    y = pd.read_csv(os.path.join(DATA, split, "label.csv"),
                    index_col=0, header=None).to_numpy().flatten()
    if "instances" in X.columns:
        X = X.drop(columns=["instances"])
    return X, y


with open(os.path.join(BASE, "vcdiag-reference", "code", "configs",
                       "opentitan.json")) as f:
    label_mapping = json.load(f)["general"]["label_mapping"]

X_train, y_train_raw = load("train")
X_test, y_test_raw = load("test")
print(f"train {X_train.shape}  test {X_test.shape}", flush=True)

y_train = np.array([label_mapping[v] for v in y_train_raw])
y_test = np.array([label_mapping[v] for v in y_test_raw])

if args.cap and args.cap > 0:
    df = X_train.copy()
    df["label"] = y_train
    df = df.groupby("label", sort=False).head(args.cap)
    y_train = df["label"].to_numpy()
    X_train = df.drop(columns=["label"])
print(f"train after cap={args.cap}: {X_train.shape}", flush=True)

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)
classes = np.unique(y_train_enc)
n_classes = len(classes)
assert n_classes == 7

if args.class_weight == "balanced":
    cw = class_weight.compute_class_weight("balanced", classes=classes,
                                           y=y_train_enc)
    cw_dict = {int(i): float(w) for i, w in zip(classes, cw)}
else:
    cw_dict = None
print("class_weight:", cw_dict, flush=True)

from lightgbm import LGBMClassifier  # noqa: E402

model = LGBMClassifier(objective="multiclass", boosting_type="gbdt",
                       num_class=n_classes, verbose=-1,
                       metric="multi_logloss", n_jobs=4,
                       n_estimators=args.n_estimators,
                       learning_rate=args.learning_rate,
                       num_leaves=args.num_leaves,
                       feature_fraction=args.feature_fraction,
                       min_child_samples=args.min_data_in_leaf,
                       max_bin=args.max_bin,
                       class_weight=cw_dict)
model.fit(X_train, y_train_enc)
print(f"fit done in {(time.time() - t0) / 60:.1f} min", flush=True)

y_pred_enc = model.predict(X_test)
y_proba = model.predict_proba(X_test)
y_pred = le.inverse_transform(y_pred_enc)

acc = accuracy_score(y_test, y_pred)
top3 = top_k_accuracy_score(y_test_enc, y_proba, k=3)
report = classification_report(y_test, y_pred, digits=4, output_dict=True)
print(f"TOP-1: {acc:.4f}  TOP-3: {top3:.4f}  macro-F1: "
      f"{report['macro avg']['f1-score']:.4f}", flush=True)
print(pd.DataFrame(report).transpose().round(4).to_string(), flush=True)

cm = confusion_matrix(y_test, y_pred, labels=list(le.classes_))
pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_csv(
    os.path.join(OUT, "confusion_matrix.csv"))
pd.DataFrame(report).transpose().round(4).to_csv(
    os.path.join(OUT, "classification_report.csv"))

model.booster_.save_model(os.path.join(OUT, "model.txt"))
import joblib  # noqa: E402
joblib.dump({"model": model, "label_encoder_classes": list(le.classes_)},
            os.path.join(OUT, "model.joblib"))

try:
    import matplotlib  # noqa: E402
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402
    import seaborn as sns  # noqa: E402
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
    plt.figure(figsize=(10, 7))
    ax = sns.heatmap(cm_norm, annot=True, fmt=".1f", cmap="Blues",
                     xticklabels=le.classes_, yticklabels=le.classes_)
    for t in ax.texts:
        t.set_text(t.get_text() + "%")
    plt.xticks(rotation=25)
    plt.yticks(rotation=25)
    plt.xlabel("Predicted")
    plt.ylabel("Truth")
    plt.title(f"VCDiag LightGBM — top-1 {acc:.3f}, top-3 {top3:.3f}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "confusion_matrix.png"),
                bbox_inches="tight", dpi=150)
    print("plot saved", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"WARNING: plot failed ({e})", flush=True)

summary = {
    "config": vars(args),
    "train_rows": int(X_train.shape[0]),
    "test_rows": int(X_test.shape[0]),
    "n_features": int(X_train.shape[1]),
    "classes": list(le.classes_),
    "top1_accuracy": round(float(acc), 4),
    "top3_accuracy": round(float(top3), 4),
    "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
    "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
    "per_class": {
        c: {"precision": round(float(report[c]["precision"]), 4),
            "recall": round(float(report[c]["recall"]), 4),
            "f1": round(float(report[c]["f1-score"]), 4),
            "support": int(report[c]["support"])}
        for c in le.classes_},
    "elapsed_min": round((time.time() - t0) / 60, 1),
}
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2), flush=True)
print(f"TOTAL {(time.time() - t0) / 60:.1f} min", flush=True)
