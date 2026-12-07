#!/usr/bin/env python3
"""C-MAPSS FD001 secondary baseline for the YieldOp demo (7 Dec 2026).

Engine-disjoint split (80 train engines / 20 test engines, seed 42) so no
engine appears in both splits — the run-to-failure analogue of lot-disjoint.
Features: 3 settings + 21 sensors. RUL is the target, never a feature.

Usage:
    .venv/bin/python cmapss_baseline.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, roc_auc_score)

BASE = Path(__file__).resolve().parent
PARQUET = BASE / "data" / "cmapss" / "train_FD001.parquet"


def main() -> int:
    df = pd.read_parquet(PARQUET)
    feats = [c for c in df.columns
             if c not in ("unit_id", "cycle", "RUL", "dataset", "split")]
    rng = np.random.default_rng(42)
    units = np.sort(df.unit_id.unique())
    rng.shuffle(units)
    tr, te = set(units[:80]), set(units[80:])
    dtr, dte = df[df.unit_id.isin(tr)], df[df.unit_id.isin(te)]
    print(f"engines train {len(tr)} test {len(te)} rows {len(dtr)}/{len(dte)}")
    m = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    m.fit(dtr[feats], dtr["RUL"])
    p = m.predict(dte[feats])
    print(f"RUL regression MAE {mean_absolute_error(dte['RUL'], p):.2f} "
          f"cycles, RMSE {float(np.sqrt(np.mean((dte['RUL'] - p) ** 2))):.2f}")
    ytr = (dtr["RUL"] <= 30).astype(int)
    yte = (dte["RUL"] <= 30).astype(int)
    c = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1,
                               class_weight="balanced_subsample")
    c.fit(dtr[feats], ytr)
    pp = c.predict(dte[feats])
    prob = c.predict_proba(dte[feats])[:, 1]
    print(f"imminent RUL<=30: positives {int(yte.sum())}/{len(yte)}, "
          f"acc {accuracy_score(yte, pp):.3f} "
          f"(majority {max(yte.mean(), 1 - yte.mean()):.3f}), "
          f"F1 {f1_score(yte, pp, zero_division=0):.3f}, "
          f"ROC-AUC {roc_auc_score(yte, prob):.3f}, "
          f"confusion {confusion_matrix(yte, pp).ravel().tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
