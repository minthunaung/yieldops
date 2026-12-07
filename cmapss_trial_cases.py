#!/usr/bin/env python3
"""Build the real C-MAPSS RUL trial set for the YieldOps demo (7 Dec 2026).

Re-uses the EXACT split/model from cmapss_baseline.py:
  engine-disjoint 80/20 engines, seed 42;
  RandomForestRegressor 200 trees (RUL) + RandomForestClassifier 200 trees
  class_weight="balanced_subsample" (imminent RUL<=30).
Full-run metrics are re-derived and must match the baseline:
  RUL MAE 29.39 / RMSE 43.22; imminent accuracy 0.962, F1 0.873, ROC-AUC 0.989.

Sampling: 90 real test engine/cycle rows, balanced across RUL bands
  (<=30: 24, 31-100: 22, 101-200: 22, >200: 22), round-robin across the
  20 test engines within each band (seed 123) so no engine dominates.

Usage:
    .venv/bin/python cmapss_trial_cases.py
Outputs:
    results/cmapss_trial_cases.json
    results/cmapss_trial_summary.md
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             roc_auc_score)

BASE = Path(__file__).resolve().parent
PARQUET = BASE / "data" / "cmapss" / "train_FD001.parquet"
OUT_JSON = BASE / "results" / "cmapss_trial_cases.json"
OUT_MD = BASE / "results" / "cmapss_trial_summary.md"

BANDS = [("imminent", 0, 30, 24), ("31-100", 31, 100, 22),
         ("101-200", 101, 200, 22), (">200", 201, 10**9, 22)]
# A few key features carried per case for display/evidence (all are model inputs).
FEATURES = ["setting_1", "setting_2", "setting_3",
            "T30", "P30", "Nf", "Nc", "Ps30", "W32"]


def band_of(rul):
    for name, lo, hi, _ in BANDS:
        if lo <= rul <= hi:
            return name
    raise ValueError(rul)


def main() -> int:
    df = pd.read_parquet(PARQUET)
    feats = [c for c in df.columns
             if c not in ("unit_id", "cycle", "RUL", "dataset", "split")]
    rng = np.random.default_rng(42)
    units = np.sort(df.unit_id.unique())
    rng.shuffle(units)
    tr, te = set(units[:80]), set(units[80:])
    dtr, dte = df[df.unit_id.isin(tr)], df[df.unit_id.isin(te)]
    assert len(tr) == 80 and len(te) == 20
    print(f"engines train {len(tr)} test {len(te)} rows "
          f"{len(dtr)}/{len(dte)}")

    # --- exact baseline models ---
    reg = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    reg.fit(dtr[feats], dtr["RUL"])
    p_reg = reg.predict(dte[feats])
    mae = mean_absolute_error(dte["RUL"], p_reg)
    rmse = float(np.sqrt(np.mean((dte["RUL"] - p_reg) ** 2)))
    print(f"FULL RUN RUL MAE {mae:.2f} RMSE {rmse:.2f}")

    yte = (dte["RUL"] <= 30).astype(int)
    clf = RandomForestClassifier(n_estimators=200, random_state=42,
                                 n_jobs=-1, class_weight="balanced_subsample")
    clf.fit(dtr[feats], (dtr["RUL"] <= 30).astype(int))
    pp = clf.predict(dte[feats])
    prob = clf.predict_proba(dte[feats])[:, 1]
    f1 = f1_score(yte, pp, zero_division=0)
    acc = accuracy_score(yte, pp)
    auc = roc_auc_score(yte, prob)
    print(f"FULL RUN imminent acc {acc:.3f} F1 {f1:.3f} ROC-AUC {auc:.3f} "
          f"positives {int(yte.sum())}/{len(yte)}")
    # guard against silent drift from the published baseline
    assert abs(mae - 29.39) < 0.05, mae
    assert abs(rmse - 43.22) < 0.05, rmse
    assert abs(f1 - 0.873) < 0.005, f1
    assert abs(acc - 0.962) < 0.005, acc
    assert abs(auc - 0.989) < 0.005, auc

    dte = dte.copy()
    dte["pred_rul"] = p_reg
    dte["pred_imminent"] = pp
    dte["imminent_prob"] = prob

    # --- balanced sample, round-robin across engines within each band ---
    srng = np.random.default_rng(123)
    cases = []
    band_counts = {}
    for name, lo, hi, n in BANDS:
        sub = dte[(dte["RUL"] >= lo) & (dte["RUL"] <= hi)]
        band_counts[name] = {"pool": len(sub),
                             "engines": int(sub.unit_id.nunique())}
        # per-engine row lists, shuffled
        by_eng = {}
        for eng, g in sub.groupby("unit_id"):
            idx = g.index.to_numpy().copy()
            srng.shuffle(idx)
            by_eng[int(eng)] = list(idx)
        engs = sorted(by_eng)
        srng.shuffle(engs)
        picked = []
        i = 0
        while len(picked) < n:
            eng = engs[i % len(engs)]
            if by_eng[eng]:
                picked.append(by_eng[eng].pop(0))
            i += 1
            if all(not v for v in by_eng.values()):
                break
        assert len(picked) == n, (name, len(picked), n)
        for ix in picked:
            row = dte.loc[ix]
            true_rul = int(row["RUL"])
            pred_rul = float(row["pred_rul"])
            err = pred_rul - true_rul
            cases.append({
                "case_id": None,  # assigned after global shuffle
                "engine": int(row["unit_id"]),
                "cycle": int(row["cycle"]),
                "true_rul": true_rul,
                "pred_rul": round(pred_rul, 2),
                "error": round(err, 2),
                "abs_error": round(abs(err), 2),
                "rul_band": name,
                "imminent_true": bool(true_rul <= 30),
                "imminent_pred": bool(row["pred_imminent"] == 1),
                "imminent_prob": round(float(row["imminent_prob"]), 3),
                "imminent_correct": bool((true_rul <= 30)
                                         == (row["pred_imminent"] == 1)),
                "features": {f: round(float(row[f]), 3) for f in FEATURES},
            })
        band_counts[name]["sampled"] = n

    # global shuffle so bands are interleaved, then assign case ids
    order = np.arange(len(cases))
    srng.shuffle(order)
    cases = [cases[i] for i in order]
    for j, c in enumerate(cases, 1):
        c["case_id"] = f"C{j:03d}"
    # move case_id first
    cases = [{**{"case_id": c["case_id"]},
              **{k: v for k, v in c.items() if k != "case_id"}}
             for c in cases]

    # --- sample metrics ---
    s_true = np.array([c["true_rul"] for c in cases], dtype=float)
    s_pred = np.array([c["pred_rul"] for c in cases], dtype=float)
    s_mae = float(mean_absolute_error(s_true, s_pred))
    s_rmse = float(np.sqrt(np.mean((s_true - s_pred) ** 2)))
    s_y = np.array([c["imminent_true"] for c in cases], dtype=int)
    s_p = np.array([c["imminent_pred"] for c in cases], dtype=int)
    s_acc = float(accuracy_score(s_y, s_p))
    s_f1 = float(f1_score(s_y, s_p, zero_division=0))
    s_auc = float(roc_auc_score(s_y, [c["imminent_prob"] for c in cases]))
    n_eng = len({c["engine"] for c in cases})
    per_eng = {int(e): int(sum(1 for c in cases if c["engine"] == e))
               for e in sorted({c["engine"] for c in cases})}
    print(f"SAMPLE n={len(cases)} engines={n_eng} "
          f"MAE {s_mae:.2f} RMSE {s_rmse:.2f} "
          f"imminent acc {s_acc:.3f} F1 {s_f1:.3f} AUC {s_auc:.3f}")
    print("per-engine counts:", per_eng)

    meta = {
        "title": "C-MAPSS FD001 RUL trial cases — real test engine/cycle rows",
        "data": ("NASA C-MAPSS FD001, HF mirror SoyVitou/NASA-C-MAPSS-"
                 "Turbofan-Engine processed/FD001/train.parquet; "
                 "simulated turbofan degradation, NOT fab tool data"),
        "data_file": "data/cmapss/train_FD001.parquet",
        "data_sha256": "0de38d568fa2c715533fbe4ca7943d28ba4efc808008e86f3b5cc2d54d380a6c",
        "model": "RandomForestRegressor + RandomForestClassifier, "
                 "200 trees each, seed 42; features = 3 settings + 21 sensors; "
                 "RUL is the target, never a feature",
        "split": ("engine-disjoint 80 train / 20 test engines, seed 42; "
                  "train 16,527 rows, test 4,104 rows; no engine in both splits"),
        "test_engines": sorted(int(e) for e in te),
        "full_run": {
            "n_test_rows": int(len(dte)),
            "rul_mae": round(mae, 2),
            "rul_rmse": round(rmse, 2),
            "imminent_positives": int(yte.sum()),
            "imminent_accuracy": round(acc, 3),
            "imminent_f1": round(f1, 3),
            "imminent_roc_auc": round(auc, 3),
        },
        "sample": {
            "n": len(cases),
            "seed": 123,
            "bands": {name: {"quota": q, "pool_rows": band_counts[name]["pool"],
                             "pool_engines": band_counts[name]["engines"]}
                      for name, _, _, q in BANDS},
            "engines_covered": n_eng,
            "per_engine_counts": per_eng,
            "rul_mae": round(s_mae, 2),
            "rul_rmse": round(s_rmse, 2),
            "imminent_accuracy": round(s_acc, 3),
            "imminent_f1": round(s_f1, 3),
            "imminent_roc_auc": round(s_auc, 3),
            "warning": ("Sample is BALANCED across RUL bands (24/22/22/22), "
                        "not the natural test distribution (620/4104 imminent). "
                        "Quote the FULL-RUN numbers (MAE 29.39, F1 0.873) as "
                        "the model's measured performance, not this sample's."),
        },
        "fields": {
            "case_id": "C001-C090, assigned after a global shuffle",
            "engine": "unit_id (test engine, 1 of 20)",
            "cycle": "engine cycle number",
            "true_rul": "true remaining useful life in cycles",
            "pred_rul": "regressor prediction, cycles",
            "error": "pred_rul - true_rul (cycles; negative = under-predicted)",
            "abs_error": "abs(error)",
            "rul_band": "imminent (RUL<=30) | 31-100 | 101-200 | >200",
            "imminent_true": "true_rul <= 30",
            "imminent_pred": "classifier prediction at 0.5 threshold",
            "imminent_prob": "classifier P(imminent)",
            "imminent_correct": "imminent_true == imminent_pred",
            "features": "3 operating settings + 6 key sensors (T30, P30, Nf, "
                        "Nc, Ps30, W32) — all model inputs, rounded to 3 dp",
        },
        "notes": [
            "C-MAPSS is SIMULATED turbofan degradation (Saxena & Goebel 2008, "
            "NASA PCoE; FD001 = 1 operating condition, 1 fault mode, HPC "
            "degradation). Do NOT present as a fab tool-fault score.",
            "Imminent = RUL <= 30 cycles warning window.",
        ],
    }
    payload = {"meta": meta, "cases": cases}
    OUT_JSON.write_text(json.dumps(payload, indent=1))
    print(f"wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")

    # --- summary markdown ---
    band_rows = "\n".join(
        f"| {name} | {q} | {band_counts[name]['pool']} | "
        f"{band_counts[name]['engines']} |"
        for name, _, _, q in BANDS)
    eng_rows = ", ".join(f"{e}: {c}" for e, c in per_eng.items())
    md = f"""# Real trial cases — C-MAPSS FD001 RUL (prognostics arm)

## What this is
A real, interactive trial set for the YieldOps demo: the C-MAPSS baseline
from `cmapss_baseline.py` run on **real test engine/cycle rows** — not
synthetic cases, not presets. Every case is a row from an engine the model
never saw in training. This is the prognostics arm of the demo; it is
**simulated turbofan degradation, not fab tool data** — do not present it
as a fab tool-fault score.

## Model and data
- Data: NASA C-MAPSS FD001 (Saxena & Goebel 2008, NASA PCoE), HF mirror
  `SoyVitou/NASA-C-MAPSS-Turbofan-Engine`, `processed/FD001/train.parquet`.
  FD001 = 1 operating condition, 1 fault mode (HPC degradation).
  File: `data/cmapss/train_FD001.parquet`, 20,631 rows x 29 cols, 100 engines,
  128-362 cycles/engine, RUL 0-361, sha256
  `0de38d568fa2c715533fbe4ca7943d28ba4efc808008e86f3b5cc2d54d380a6c`.
- Model: RandomForestRegressor (RUL) + RandomForestClassifier (imminent
  RUL<=30, `class_weight="balanced_subsample"`), 200 trees each, seed 42.
  Features: 3 settings + 21 sensors. RUL is the target, never a feature.
- Script: `cmapss_trial_cases.py` (re-derives the baseline, asserts the
  full-run numbers, then samples).

## Split — same as `cmapss_baseline.py`, reproduced exactly
- Engine-disjoint 80 train engines / 20 test engines, seed 42.
  Train 16,527 rows, test 4,104 rows. No engine appears in both splits —
  the run-to-failure analogue of lot-disjoint.
- Test engines: {", ".join(str(e) for e in sorted(int(x) for x in te))}.
- Sample: **90 cases, seed 123**, balanced across RUL bands and spread
  round-robin across engines within each band, so no engine dominates.

## Sample counts

| RUL band | Sampled | Pool (test rows) | Pool engines |
|---|---:|---:|---:|
{band_rows}
| **Total** | **90** | **4,104** | **20** |

- Engines covered in the sample: **{n_eng} of 20** test engines.
- Per-engine case counts: {eng_rows}.

## Measured results on THIS sample (n=90)
- **Sample RUL MAE {s_mae:.2f} cycles, RMSE {s_rmse:.2f} cycles**
- **Sample imminent (RUL<=30): accuracy {s_acc:.3f}, F1 {s_f1:.3f},
  ROC-AUC {s_auc:.3f}**

## How this compares to the full run — read this before quoting
- Full run (all 4,104 test rows, natural distribution, 620 imminent):
  **RUL MAE 29.39 cycles, RMSE 43.22 cycles; imminent accuracy 0.962,
  F1 0.873, ROC-AUC 0.989**.
- The sample is **balanced across RUL bands** (24 imminent / 22 / 22 / 22),
  while the natural test set is only 15% imminent. A balanced sample
  over-represents near-failure rows, so its MAE / F1 will differ from the
  full run — that is an artefact of the sampling, not a better or worse
  model. **Quote the full-run numbers (MAE 29.39 / F1 0.873) as the model's
  measured performance, not this sample's.** The sample exists so a user
  can *try* the model on real engine rows, not to re-benchmark it.

## Files
- `results/cmapss_trial_cases.json` ({OUT_JSON.stat().st_size} bytes) —
  machine-readable, 90 cases
- `cmapss_trial_cases.py` — re-derives the baseline (asserts full-run
  MAE 29.39 / RMSE 43.22 / F1 0.873) and extracts the sample (CPU only,
  no GPU, nothing paid)

## How to use the JSON in the demo
- Top level: `meta` (data, model, split, full-run + sample metrics, field
  glossary, warnings) + `cases` (90).
- Per case: `case_id` (C001-C090), `engine` (unit_id), `cycle`,
  `true_rul` / `pred_rul` (cycles), `error` / `abs_error`,
  `rul_band` (`imminent` | `31-100` | `101-200` | `>200`),
  `imminent_true` / `imminent_pred` / `imminent_prob` / `imminent_correct`,
  `features` (3 settings + 6 key sensors: T30, P30, Nf, Nc, Ps30, W32).
- Suggested demo behaviour: let the user pick a case (filter by RUL band,
  or by imminent correct / wrong), show true vs predicted RUL with the
  error in cycles, the imminent call with its probability, and the sensor
  readings as per-case evidence. Show the sample metrics above with the
  balanced-sample warning, and keep the full-run MAE 29.39 / F1 0.873 as
  the headline model numbers.

## Limits — do not over-claim
- C-MAPSS is **simulated** turbofan degradation with a single fault mode.
  It proves the prognostics workflow shape (degradation -> RUL -> 30-cycle
  warning window), not performance on a real fab tool.
- The imminent call is a 30-cycle warning window on a simulated engine —
  do not present F1 0.873 as a fab tool-fault score.
- 90 cases is small; per-band rates have wide uncertainty (about +/-0.2
  at n=22).
- The regressor and the classifier are two separate models; the imminent
  call does not have to agree with `pred_rul <= 30` — both are shown so
  the user can see where they disagree.
"""
    OUT_MD.write_text(md)
    print(f"wrote {OUT_MD} ({OUT_MD.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
