"""VCDiag Path A — LightGBM training (mirrors the repo notebook
vcdiag-reference/code/b_data_process_ml_env/ml_models/ml_lightgbm.ipynb).

- Reads packaged final_data/train + test data.csv / label.csv
- Drops the "instances" column, maps raw labels via the opentitan.json
  label_mapping (7 classes), caps train at 3000/class (notebook groupby
  head(3000)), LabelEncoder, balanced class weights (computed as in the
  notebook; the notebook computes them but never passes them to the model
  -- we DO pass class_weight, documented here as the one deliberate
  deviation, because the classes are imbalanced).
- LightGBM multiclass gbdt, defaults (n_estimators=100), CPU, float32
  reads to fit the 7.7 GiB VM.
- Reports top-1 (accuracy), top-3, per-class precision/recall/F1,
  confusion matrix, and saves model + report + confusion-matrix PNG.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, top_k_accuracy_score)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import class_weight

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "vcdiag-reference", "data", "final_data")
OUT = os.path.join(BASE, "results", "vcdiag_train")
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
    config = json.load(f)
label_mapping = config["general"]["label_mapping"]

X_train, y_train_raw = load("train")
X_test, y_test_raw = load("test")
print(f"train {X_train.shape}  test {X_test.shape}", flush=True)

y_train = np.array([label_mapping[v] for v in y_train_raw])
y_test = np.array([label_mapping[v] for v in y_test_raw])

# Cap train at 3000/class (notebook: groupby("label").head(3000))
df = X_train.copy()
df["label"] = y_train
df = df.groupby("label", sort=False).head(3000)
y_train = df["label"].to_numpy()
X_train = df.drop(columns=["label"])
print(f"train after 3000/class cap: {X_train.shape}", flush=True)
print("train label counts:", pd.Series(y_train).value_counts().to_dict(),
      flush=True)
print("test label counts:", pd.Series(y_test).value_counts().to_dict(),
      flush=True)

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)
classes = np.unique(y_train_enc)
n_classes = len(classes)
print(f"classes ({n_classes}): {list(le.classes_)}", flush=True)
assert n_classes == 7, f"expected 7 classes, got {n_classes}"

cw = class_weight.compute_class_weight("balanced", classes=classes,
                                       y=y_train_enc)
cw_dict = {int(i): float(w) for i, w in zip(classes, cw)}
print("balanced class weights:", cw_dict, flush=True)

from lightgbm import LGBMClassifier  # noqa: E402

model = LGBMClassifier(objective="multiclass", boosting_type="gbdt",
                       num_class=n_classes, verbose=-1,
                       metric="multi_logloss", n_jobs=4,
                       class_weight=cw_dict)
model.fit(X_train, y_train_enc)
print(f"fit done in {(time.time() - t0) / 60:.1f} min", flush=True)

y_pred_enc = model.predict(X_test)
y_proba = model.predict_proba(X_test)
y_pred = le.inverse_transform(y_pred_enc)

acc = accuracy_score(y_test, y_pred)
top3 = top_k_accuracy_score(y_test_enc, y_proba, k=3)
print(f"TOP-1 (accuracy): {acc:.4f}", flush=True)
print(f"TOP-3: {top3:.4f}", flush=True)

report = classification_report(y_test, y_pred, digits=4, output_dict=True)
cr_df = pd.DataFrame(report).transpose().round(4)
print(cr_df.to_string(), flush=True)
cr_df.to_csv(os.path.join(OUT, "vcdiag_lgbm_classification_report.csv"))

cm = confusion_matrix(y_test, y_pred, labels=list(le.classes_))
cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
cm_df.to_csv(os.path.join(OUT, "vcdiag_lgbm_confusion_matrix.csv"))
print("confusion matrix (rows=true, cols=pred):", flush=True)
print(cm_df.to_string(), flush=True)

# Save the model FIRST (plotting must never be able to lose it again).
model.booster_.save_model(os.path.join(OUT, "vcdiag_lgbm.txt"))
import joblib  # noqa: E402
joblib.dump({"model": model, "label_encoder_classes": list(le.classes_)},
            os.path.join(OUT, "vcdiag_lgbm.joblib"))
print("model saved", flush=True)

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
    plt.title(f"VCDiag OpenTitan AES LightGBM — top-1 {acc:.3f}, top-3 {top3:.3f}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "vcdiag_lgbm_confusion_matrix.png"),
                bbox_inches="tight", dpi=150)
    print("confusion-matrix plot saved", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"WARNING: plot failed ({e}); metrics/model already saved",
          flush=True)

summary = {
    "design": "opentitan_aes",
    "split": "repo final_data: train folders (no 'T' in name), "
             "test folders (name contains 'T'); train capped 3000/class",
    "train_rows": int(X_train.shape[0]),
    "test_rows": int(X_test.shape[0]),
    "n_features": int(X_train.shape[1]),
    "n_classes": n_classes,
    "classes": list(le.classes_),
    "train_label_counts": {str(k): int(v) for k, v in
                           pd.Series(y_train).value_counts().items()},
    "test_label_counts": {str(k): int(v) for k, v in
                          pd.Series(y_test).value_counts().items()},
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
    "class_weight_balanced": cw_dict,
    "model": "LightGBM multiclass gbdt, n_estimators=100 (default), "
             "CPU, float32, class_weight=balanced",
    "paper_cited_aes_lgbm": {"top1": 0.869, "top3": 0.970},
    "elapsed_min": round((time.time() - t0) / 60, 1),
}
with open(os.path.join(OUT, "vcdiag_lgbm_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2), flush=True)
print(f"TOTAL {(time.time() - t0) / 60:.1f} min", flush=True)
