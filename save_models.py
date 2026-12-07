#!/usr/bin/env python3
"""Save the other YieldOps demo models as downloadable joblib files.

Retrains each model with the EXACT split/model/seed of its measured run
(see the original scripts), saves with joblib, then reloads each file and
re-checks its headline metric on a small test slice.

Run with the pandas 2.1.4 venv (sklearn 1.6.1, joblib 1.6.0):
    .venv-pandas15/bin/python save_models.py [--skip-wm811k-rf]

Outputs in results/:
  mixedwm38_rf.joblib, ai4i_rf.joblib,
  cmapss_rf_rul.joblib, cmapss_rf_imminent.joblib, wm811k_rf.joblib
  + a one-line companion .txt per model (see write_note()).

NOTE: this script was prepared on 7 Dec 2026 but NOT run yet — the
runtime flagged an exec result with an execution-risk check, so the
retraining run is waiting for an explicit go-ahead before executing.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
OUT = BASE / "results"

SKLEARN_VERSION = "1.6.1"


def write_note(name, model_desc, dataset, split, headline, features, load_hint):
    txt = (
        f"{name}\n"
        f"Model: {model_desc}\n"
        f"Dataset: {dataset}\n"
        f"Split: {split}\n"
        f"Headline metric (full measured run): {headline}\n"
        f"Features: {features}\n"
        f"Load: joblib.load('{name}') — scikit-learn {SKLEARN_VERSION}, "
        f"joblib 1.6.0, numpy 1.26.4. {load_hint}\n"
    )
    (OUT / (Path(name).stem + ".txt")).write_text(txt)
    print(f"  note -> {Path(name).stem}.txt")


def save_mixedwm38():
    print("== MixedWM38 ==")
    from demo_extended import MIXED_LABELS, load_mixedwm38
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split

    X, Y = load_mixedwm38()
    combo = np.array(["".join(map(str, row)) for row in Y])
    Xtr, Xte, Ytr, Yte = train_test_split(
        X, Y, test_size=0.20, random_state=42, stratify=combo)
    clf = RandomForestClassifier(n_estimators=150,
                                 class_weight="balanced_subsample",
                                 random_state=42, n_jobs=-1)
    clf.fit(Xtr, Ytr)
    joblib.dump(clf, OUT / "mixedwm38_rf.joblib")
    # verify: reload + check on first 500 test rows
    reloaded = joblib.load(OUT / "mixedwm38_rf.joblib")
    pred = reloaded.predict(Xte[:500])
    print(f"  saved mixedwm38_rf.joblib; reload check n=500 "
          f"subset-acc={float((Yte[:500] == pred).all(axis=1).mean()):.3f} "
          f"macro-F1={float(f1_score(Yte[:500], pred, average='macro', zero_division=0)):.3f} "
          f"(full run: subset 0.620, macro-F1 0.894, n=7,603)")
    write_note(
        "mixedwm38_rf.joblib",
        "RandomForestClassifier, 150 trees, class_weight=balanced_subsample, random_state=42",
        "MixedWM38, HF mirror oliversinn/waferguard-dataset, 38,015 maps 52x52, 8 label dims "
        "(order: Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch)",
        "stratified by label combination, 80/20, seed 42 (train 30,412 / test 7,603)",
        "subset accuracy 0.620, Hamming 0.931, macro-F1 0.894",
        "184 features per wafer: 13x13 block-max fail mask + fail fraction + "
        "4 radial rings + 8 sectors + max row/col fail rates (see demo_extended.mixedwm38_features). "
        "Input X must be built with load_mixedwm38() / mixedwm38_features() from demo_extended.py — "
        "raw wafer images are NOT the model input.",
        "Multi-label: clf.predict(X) returns (n, 8) binary label sets; "
        "clf.predict_proba(X) is a list of 8 (n, 2) arrays, P(label=1) per label.",
    )
    return clf


def save_ai4i():
    print("== AI4I ==")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from tool_fault_ai4i import FEATURES, baseline, features, load_ai4i

    df = load_ai4i()
    X, y = features(df), df["Machine failure"]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1,
                                 class_weight="balanced_subsample")
    clf.fit(Xtr, ytr)
    joblib.dump(clf, OUT / "ai4i_rf.joblib")
    reloaded = joblib.load(OUT / "ai4i_rf.joblib")
    p = reloaded.predict(Xte[:500])
    prob = reloaded.predict_proba(Xte[:500])[:, 1]
    print(f"  saved ai4i_rf.joblib; reload check n=500 "
          f"fail-F1={float(f1_score(yte[:500], p, zero_division=0)):.3f} "
          f"ROC-AUC={float(roc_auc_score(yte[:500], prob)):.3f} "
          f"(full run: accuracy 0.981, fail-F1 0.621, ROC-AUC 0.957, n=2,000)")
    write_note(
        "ai4i_rf.joblib",
        "RandomForestClassifier, 300 trees, class_weight=balanced_subsample, random_state=42",
        "AI4I 2020 Predictive Maintenance (UCI #601), CC BY 4.0, 10,000 rows, "
        "339 machine failures (TWF 46, HDF 115, PWF 95, OSF 98, RNF 19). SYNTHETIC data.",
        "stratified 80/20, seed 42 (train 8,000 / test 2,000)",
        "any machine failure: accuracy 0.981, fail-F1 0.621, ROC-AUC 0.957; "
        "TWF-only fail-F1 0.000 (route TWF to human Review)",
        "5 sensor features + product Type one-hot (drop_first): "
        "Air temperature [K], Process temperature [K], Rotational speed [rpm], "
        "Torque [Nm], Tool wear [min]. Build X with tool_fault_ai4i.features(df). "
        "Subtype flags TWF/HDF/PWF/OSF/RNF are LABELS, never features.",
        "Binary: clf.predict(X) 0/1 machine failure; clf.predict_proba(X)[:, 1] = P(failure).",
    )
    return clf


def save_cmapss():
    print("== C-MAPSS ==")
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.metrics import f1_score, mean_absolute_error

    df = pd.read_parquet(BASE / "data" / "cmapss" / "train_FD001.parquet")
    feats = [c for c in df.columns
             if c not in ("unit_id", "cycle", "RUL", "dataset", "split")]
    rng = np.random.default_rng(42)
    units = np.sort(df.unit_id.unique())
    rng.shuffle(units)
    tr, te = set(units[:80]), set(units[80:])
    dtr, dte = df[df.unit_id.isin(tr)], df[df.unit_id.isin(te)]
    reg = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    reg.fit(dtr[feats], dtr["RUL"])
    joblib.dump(reg, OUT / "cmapss_rf_rul.joblib")
    ytr = (dtr["RUL"] <= 30).astype(int)
    yte = (dte["RUL"] <= 30).astype(int)
    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1,
                                 class_weight="balanced_subsample")
    clf.fit(dtr[feats], ytr)
    joblib.dump(clf, OUT / "cmapss_rf_imminent.joblib")
    r2 = joblib.load(OUT / "cmapss_rf_rul.joblib")
    c2 = joblib.load(OUT / "cmapss_rf_imminent.joblib")
    p_rul = r2.predict(dte[feats].iloc[:500])
    p_imm = c2.predict(dte[feats].iloc[:500])
    print(f"  saved cmapss_rf_rul.joblib + cmapss_rf_imminent.joblib; reload check n=500 "
          f"RUL MAE={float(mean_absolute_error(dte['RUL'].iloc[:500], p_rul)):.2f} "
          f"imminent F1={float(f1_score(yte.iloc[:500], p_imm, zero_division=0)):.3f} "
          f"(full run: MAE 29.39, RMSE 43.22, imminent F1 0.873, n=4,104)")
    write_note(
        "cmapss_rf_rul.joblib",
        "RandomForestRegressor, 200 trees, random_state=42",
        "NASA C-MAPSS FD001 (simulated turbofan degradation, single fault mode), "
        "100 engines, 20,631 rows. NOT fab tool data.",
        "engine-disjoint 80/20, seed 42 (80 train engines / 20 test engines)",
        "RUL regression MAE 29.39 cycles, RMSE 43.22",
        "24 features: 3 operating settings + 21 sensors (columns of train_FD001.parquet "
        "except unit_id, cycle, RUL, dataset, split). RUL is the target, never a feature.",
        "Regression: reg.predict(X) = predicted RUL in cycles.",
    )
    write_note(
        "cmapss_rf_imminent.joblib",
        "RandomForestClassifier, 200 trees, class_weight=balanced_subsample, random_state=42",
        "NASA C-MAPSS FD001 (simulated turbofan degradation), 100 engines, 20,631 rows. NOT fab tool data.",
        "engine-disjoint 80/20, seed 42 (80 train engines / 20 test engines)",
        "imminent failure RUL<=30: accuracy 0.962, F1 0.873, ROC-AUC 0.989 (620/4,104 test positives)",
        "Same 24 features as cmapss_rf_rul.joblib (3 settings + 21 sensors).",
        "Binary: clf.predict(X) 1 = imminent (RUL<=30); clf.predict_proba(X)[:, 1] = P(imminent).",
    )
    return reg, clf


def save_wm811k_rf():
    print("== WM-811K RF (lot-disjoint) ==")
    # Mirrors lot_disjoint_fabeye.py: plain pd.read_pickle in the pandas 2.1.4
    # venv, whole-lot subset to ~10,000 labelled wafers (seed 42), 70/30 by lot,
    # 16x16 block-averaged fail map + 7 summary features, RF 200 trees.
    # This is the slowest of the four (pickle load ~57 s + feature extraction);
    # expect <10 min total. If it overruns, re-run with --skip-wm811k-rf.
    import gc
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    from lot_disjoint_fabeye import PATTERNS, features, norm_label, to_64

    raw = pd.read_pickle(BASE / "data" / "wm811k-full" / "LSWMD.pkl")

    def _scalar(v):
        try:
            while isinstance(v, (list, tuple, np.ndarray)):
                if len(v) == 0:
                    return None
                v = v[0]
        except Exception:
            return None
        if isinstance(v, np.ndarray):
            try:
                return v.item()
            except Exception:
                return str(v)
        if isinstance(v, np.str_):
            return str(v)
        return v

    fail_scalar = raw["failureType"].map(_scalar)
    labelled = raw[fail_scalar.notna()
                   & (fail_scalar.astype(str).str.strip() != "")
                   & (fail_scalar.astype(str).str.strip() != "nan")].copy()
    labelled["label_norm"] = fail_scalar.loc[labelled.index].map(norm_label)
    rng = np.random.default_rng(42)
    lots = labelled["lotName"].unique()
    rng.shuffle(lots)
    counts = labelled.groupby("lotName").size()
    chosen, total = [], 0
    for lot in lots:
        chosen.append(lot)
        total += int(counts[lot])
        if total >= 10000:
            break
    sub = labelled[labelled["lotName"].isin(chosen)].reset_index(drop=True)
    sub_lots = sub["lotName"].values
    y = np.array([PATTERNS.index(v) for v in sub["label_norm"]])
    X = np.stack([features(to_64(m)) for m in sub["waferMap"].values]).astype(np.float32)
    del raw, labelled, sub
    gc.collect()
    uniq_lots = np.unique(sub_lots)
    rng2 = np.random.default_rng(42)
    rng2.shuffle(uniq_lots)
    cut = int(0.70 * len(uniq_lots))
    test_lots = set(uniq_lots[cut:])
    te_mask = np.array([lot in test_lots for lot in sub_lots])
    tr_mask = ~te_mask
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                 random_state=42, n_jobs=-1)
    clf.fit(X[tr_mask], y[tr_mask])
    joblib.dump(clf, OUT / "wm811k_rf.joblib")
    reloaded = joblib.load(OUT / "wm811k_rf.joblib")
    pred = reloaded.predict(X[te_mask][:500])
    print(f"  saved wm811k_rf.joblib; reload check n=500 "
          f"macro-F1={float(f1_score(y[te_mask][:500], pred, average='macro', labels=list(range(9)), zero_division=0)):.3f} "
          f"(full run: accuracy 0.923, macro-F1 0.420, n_test=3,259, 192 lots)")
    write_note(
        "wm811k_rf.joblib",
        "RandomForestClassifier, 200 trees, class_weight=balanced_subsample, random_state=42",
        "WM-811K wafer maps (Kaggle qingyi/wm811k-wafer-map, CC0 Public Domain), "
        "811,457 maps / 172,950 labelled / 9 patterns; subset 637 whole lots, 10,000 labelled wafers",
        "lot-disjoint 70/30 by lot, seed 42 (train 6,741 wafers / 445 lots, test 3,259 / 192 lots)",
        "lot-disjoint accuracy 0.923, macro-F1 0.420 (majority 'None' baseline 0.866); "
        "same subset/features random split macro-F1 0.573",
        "263 features: fail map (value==2) padded/cropped to 64x64, block-averaged to 16x16 "
        "(256) + 7 summary (overall/centre/edge/quadrant fail fractions). Build with "
        "lot_disjoint_fabeye.features(to_64(waferMap)). Classes in order: "
        "Center, Donut, Edge-Loc, Edge Ring, Loc, Near Full, None, Random, Scratch.",
        "Single-label: clf.predict(X) = class index into the class order above; "
        "clf.predict_proba(X) per-class probabilities.",
    )
    return clf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-wm811k-rf", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    save_mixedwm38()
    save_ai4i()
    save_cmapss()
    if not args.skip_wm811k_rf:
        save_wm811k_rf()
    else:
        print("skipped wm811k_rf (--skip-wm811k-rf)")
    print("DONE — all requested models saved to results/")


if __name__ == "__main__":
    main()
