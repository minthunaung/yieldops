"""VCDiag XGBoost attempt — same data prep as the LightGBM experiments
(cap 3000/class, label mapping, float32), XGBoost hist, 100 trees,
lr 0.1, max_depth 6, subsample 0.8, colsample_bytree 0.8,
sample_weight = balanced class weights. Reports top-1/top-3/macro-F1
on the same test split (n=2,138) and saves the model + summary.
"""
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
OUT = os.path.join(BASE, "results", "vcdiag_train", "exp_xgb")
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
y_train = np.array([label_mapping[v] for v in y_train_raw])
y_test = np.array([label_mapping[v] for v in y_test_raw])

df = X_train.copy()
df["label"] = y_train
df = df.groupby("label", sort=False).head(3000)
y_train = df["label"].to_numpy()
X_train = df.drop(columns=["label"])
print(f"train {X_train.shape}  test {X_test.shape}", flush=True)

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)
n_classes = len(le.classes_)
cw = class_weight.compute_class_weight("balanced",
                                       classes=np.unique(y_train_enc),
                                       y=y_train_enc)
cw_dict = {int(i): float(w) for i, w in zip(np.unique(y_train_enc), cw)}
sample_weight = np.array([cw_dict[c] for c in y_train_enc])

import xgboost as xgb  # noqa: E402
model = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1,
                          max_depth=6, subsample=0.8,
                          colsample_bytree=0.8, tree_method="hist",
                          n_jobs=4, eval_metric="mlogloss")
model.fit(X_train, y_train_enc, sample_weight=sample_weight)
print(f"fit done in {(time.time() - t0) / 60:.1f} min", flush=True)

y_pred_enc = model.predict(X_test)
y_proba = model.predict_proba(X_test)
y_pred = le.inverse_transform(y_pred_enc)
acc = accuracy_score(y_test, y_pred)
top3 = top_k_accuracy_score(y_test_enc, y_proba, k=3)
report = classification_report(y_test, y_pred, digits=4, output_dict=True)
print(f"TOP-1: {acc:.4f}  TOP-3: {top3:.4f}  macro-F1: "
      f"{report['macro avg']['f1-score']:.4f}", flush=True)

cm = confusion_matrix(y_test, y_pred, labels=list(le.classes_))
pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_csv(
    os.path.join(OUT, "confusion_matrix.csv"))
pd.DataFrame(report).transpose().round(4).to_csv(
    os.path.join(OUT, "classification_report.csv"))
model.save_model(os.path.join(OUT, "model.json"))
import joblib  # noqa: E402
joblib.dump({"model": model, "label_encoder_classes": list(le.classes_)},
            os.path.join(OUT, "model.joblib"))

summary = {
    "model": "XGBoost hist, n_estimators=100, lr=0.1, max_depth=6, "
             "subsample=0.8, colsample=0.8, sample_weight=balanced",
    "train_rows": int(X_train.shape[0]),
    "test_rows": int(X_test.shape[0]),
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
