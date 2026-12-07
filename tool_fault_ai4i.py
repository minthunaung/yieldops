#!/usr/bin/env python3
"""Tool-fault replacement arm for the YieldOp demo (Step 5, 7 Dec 2026).

Replaces the BLOCKED PHM 2018 ion-mill arm with AI4I 2020 (UCI, CC BY 4.0):
a 10,000-row predictive-maintenance table with a literal tool-wear failure
label (TWF) plus four other failure modes. Full file is only ~0.5 MB, so the
whole dataset is stored, not a sample: data/ai4i/ai4i2020.csv.

Usage:
    python3 tool_fault_ai4i.py            # prints the measured baseline
    python3 tool_fault_ai4i.py --check    # load + schema check only

Rules (do not break these):
- The five subtype flags (TWF/HDF/PWF/OSF/RNF) are LABELS, never features:
  using them as inputs leaks the target.
- TWF has only 46 positives in 10,000 rows (9 in a 20% test split). Report
  ROC-AUC alongside F1; a 0.5-threshold F1 of 0.000 with ROC-AUC 0.95 means
  "ranks well, never calls one" -- route to human Review, as with SECOM.
- The data are SYNTHETIC (UCI: generated to reflect real milling-machine
  data). Say so whenever the numbers are quoted.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
CSV = BASE / "data" / "ai4i" / "ai4i2020.csv"
URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
UCI_PAGE = "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"
SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"

FEATURES = ["Air temperature [K]", "Process temperature [K]",
            "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def load_ai4i(path: Path = CSV) -> pd.DataFrame:
    """Load AI4I 2020. Raises FileNotFoundError with the download URL if absent."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download {URL} and unzip ai4i2020.csv into data/ai4i/")
    df = pd.read_csv(path, encoding="utf-8-sig")
    assert list(df.columns) == ["UDI", "Product ID", "Type"] + FEATURES + \
        ["Machine failure"] + MODES, f"unexpected columns: {list(df.columns)}"
    assert len(df) == 10_000 and df.isna().sum().sum() == 0
    return df


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Sensor features + product Type one-hot. Subtype flags deliberately excluded."""
    return pd.get_dummies(df[["Type"] + FEATURES], columns=["Type"], drop_first=True)


def baseline(df: pd.DataFrame, target: str = "Machine failure", seed: int = 42) -> dict:
    X, y = features(df), df[target]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1,
                                 class_weight="balanced_subsample")
    clf.fit(Xtr, ytr)
    p, prob = clf.predict(Xte), clf.predict_proba(Xte)[:, 1]
    return {"target": target, "n_train": len(ytr), "n_test": len(yte),
            "positives_test": int(yte.sum()),
            "accuracy": round(accuracy_score(yte, p), 3),
            "majority_baseline": round(max(yte.mean(), 1 - yte.mean()), 3),
            "fail_f1": round(f1_score(yte, p, zero_division=0), 3),
            "roc_auc": round(roc_auc_score(yte, prob), 3),
            "confusion_TN_FP_FN_TP": confusion_matrix(yte, p).ravel().tolist()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="load + schema check only")
    args = ap.parse_args()
    df = load_ai4i()
    print(f"AI4I 2020: {df.shape[0]} rows x {df.shape[1]} cols, "
          f"failures {int(df['Machine failure'].sum())} "
          f"(TWF {int(df['TWF'].sum())}, HDF {int(df['HDF'].sum())}, "
          f"PWF {int(df['PWF'].sum())}, OSF {int(df['OSF'].sum())}, "
          f"RNF {int(df['RNF'].sum())})")
    if args.check:
        print("schema OK")
        return 0
    for target in ["Machine failure", "TWF"]:
        print(baseline(df, target))
    return 0


if __name__ == "__main__":
    sys.exit(main())
