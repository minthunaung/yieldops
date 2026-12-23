"""Soft-voting ensemble of the three saved LightGBM models (inference only,
no refit): exp_p1 (50 trees, leaves 31, bin 128), exp_p2 (50 trees, leaves
63, ff 0.8, bin 128), exp_p2_lr05 (100 trees, lr 0.05, leaves 63, ff 0.8,
bin 128). Equal-weight average of predicted probabilities on the same
test split (n=2,138). Reports top-1/top-3/macro-F1.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             top_k_accuracy_score)
from sklearn.preprocessing import LabelEncoder

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "vcdiag-reference", "data", "final_data")
MODELS = ["exp_p1", "exp_p2", "exp_p2_lr05"]

with open(os.path.join(BASE, "vcdiag-reference", "code", "configs",
                       "opentitan.json")) as f:
    label_mapping = json.load(f)["general"]["label_mapping"]

X_test = pd.read_csv(os.path.join(DATA, "test", "data.csv"),
                     index_col=0, dtype=np.float32)
y_test_raw = pd.read_csv(os.path.join(DATA, "test", "label.csv"),
                         index_col=0, header=None).to_numpy().flatten()
if "instances" in X_test.columns:
    X_test = X_test.drop(columns=["instances"])
y_test = np.array([label_mapping[v] for v in y_test_raw])

le = LabelEncoder()
y_test_enc = le.fit_transform(y_test)

probas = []
for m in MODELS:
    bundle = joblib.load(os.path.join(
        BASE, "results", "vcdiag_train", m, "model.joblib"))
    model = bundle["model"]
    assert list(bundle["label_encoder_classes"]) == list(le.classes_)
    p = model.predict_proba(X_test)
    probas.append(p)
    acc = accuracy_score(y_test_enc, p.argmax(axis=1))
    print(f"{m}: solo top-1 {acc:.4f}", flush=True)

avg = np.mean(probas, axis=0)
y_pred_enc = avg.argmax(axis=1)
y_pred = le.inverse_transform(y_pred_enc)
acc = accuracy_score(y_test, y_pred)
top3 = top_k_accuracy_score(y_test_enc, avg, k=3)
report = classification_report(y_test, y_pred, digits=4, output_dict=True)
print(f"ENSEMBLE ({' + '.join(MODELS)}): TOP-1 {acc:.4f}  TOP-3 {top3:.4f}  "
      f"macro-F1 {report['macro avg']['f1-score']:.4f}", flush=True)
print(pd.DataFrame(report).transpose().round(4).to_string(), flush=True)

out = {"ensemble": MODELS,
       "top1_accuracy": round(float(acc), 4),
       "top3_accuracy": round(float(top3), 4),
       "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
       "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
       "per_class": {
           c: {"precision": round(float(report[c]["precision"]), 4),
               "recall": round(float(report[c]["recall"]), 4),
               "f1": round(float(report[c]["f1-score"]), 4),
               "support": int(report[c]["support"])}
           for c in le.classes_}}
os.makedirs(os.path.join(BASE, "results", "vcdiag_train", "exp_ensemble"),
            exist_ok=True)
with open(os.path.join(BASE, "results", "vcdiag_train", "exp_ensemble",
                       "summary.json"), "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2), flush=True)
