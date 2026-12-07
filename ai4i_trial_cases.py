#!/usr/bin/env python3
"""Real trial cases for the AI4I tool-fault arm of the YieldOps demo.

Reuses the EXACT split/model from tool_fault_ai4i.py (do not change):
stratified 80/20, seed 42, RandomForest 300 trees, class_weight
balanced_subsample, subtype flags excluded (leakage). Samples ~90 real
test rows, failure-enriched, and writes results/ai4i_trial_cases.json
plus the sample metrics printed for results/ai4i_trial_summary.md.

CPU only, no downloads: data/ai4i/ai4i2020.csv already on disk.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
sys_path = BASE
import sys
sys.path.insert(0, str(BASE))
from tool_fault_ai4i import FEATURES, MODES, load_ai4i, features

SEED = 42
SAMPLE_SEED = 123
N_FAIL = 40          # failures in the trial sample
N_OK = 50            # non-failures in the trial sample


def failure_types(row) -> list:
    """All subtype flags set on this row. Flags overlap: 24/10,000 rows
    carry >1 flag, and 18 rows carry a flag with Machine failure == 0,
    so a single 'type' would mislabel some rows."""
    return [m for m in MODES if int(row[m]) == 1]


def main() -> None:
    df = load_ai4i()
    X, y = features(df), df["Machine failure"]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, random_state=SEED,
                                 n_jobs=-1, class_weight="balanced_subsample")
    clf.fit(Xtr, ytr)
    prob = clf.predict_proba(Xte)[:, 1]
    pred = (prob >= 0.5).astype(int)

    te = df.loc[Xte.index].copy()
    te["pred"] = pred
    te["prob_failure"] = prob
    # Full-test headline numbers (reproduced, must match tool_fault_ai4i.py)
    print("FULL TEST n=%d acc=%.3f fail_f1=%.3f roc_auc=%.3f" % (
        len(yte), accuracy_score(yte, pred), f1_score(yte, pred, zero_division=0),
        roc_auc_score(yte, prob)))
    print("test failures by type:",
          {m: int(te.loc[te["Machine failure"] == 1, m].sum()) for m in MODES},
          "total", int(yte.sum()))

    rng = np.random.default_rng(SAMPLE_SEED)
    fail_idx = te.index[te["Machine failure"] == 1].to_numpy()
    ok_idx = te.index[te["Machine failure"] == 0].to_numpy()

    # Failures: take ALL TWF (only 10 in this test split — the literal
    # tool-wear label), then fill the rest across HDF/PWF/OSF.
    # RNF cannot be included as a failure: the test split contains ZERO
    # RNF failures — all 4 RNF-flagged test rows have Machine failure == 0
    # (in the full data 18 of 19 RNF rows are non-failures; the single RNF
    # failure, UDI 3611, also carries TWF and sits in train). Include one
    # RNF-flagged non-failure instead, as evidence of that label quirk.
    twf_idx = te.index[(te["Machine failure"] == 1) & (te["TWF"] == 1)].to_numpy()
    rest_fail = np.setdiff1d(fail_idx, twf_idx)
    chosen_fail = np.concatenate(
        [twf_idx, rng.choice(rest_fail, size=N_FAIL - len(twf_idx), replace=False)])
    rnf_ok_idx = te.index[(te["Machine failure"] == 0) & (te["RNF"] == 1)].to_numpy()
    plain_ok = np.setdiff1d(ok_idx, rnf_ok_idx)
    chosen_ok = np.concatenate(
        [rng.choice(rnf_ok_idx, size=1, replace=False),
         rng.choice(plain_ok, size=N_OK - 1, replace=False)])
    chosen = np.concatenate([chosen_fail, chosen_ok])
    rng.shuffle(chosen)

    cases = []
    for i, idx in enumerate(chosen, start=1):
        r = te.loc[idx]
        ftypes = failure_types(r)
        cases.append({
            "case_id": f"A{i:03d}",
            "row_id": int(r["UDI"]),
            "product_id": str(r["Product ID"]),
            "product_type": str(r["Type"]),
            "true_failure": bool(r["Machine failure"]),
            "true_label": "+".join(ftypes) if ftypes and r["Machine failure"] else "No failure",
            "failure_type": ftypes[0] if ftypes else None,
            "failure_types": ftypes,
            "pred_failure": bool(r["pred"]),
            "pred_label": "Failure" if r["pred"] else "No failure",
            "prob_failure": round(float(r["prob_failure"]), 4),
            "confidence": round(float(max(r["prob_failure"], 1 - r["prob_failure"])), 4),
            "correct": bool(r["pred"] == r["Machine failure"]),
            "features": {
                "air_temperature_K": float(r["Air temperature [K]"]),
                "process_temperature_K": float(r["Process temperature [K]"]),
                "rotational_speed_rpm": float(r["Rotational speed [rpm]"]),
                "torque_Nm": float(r["Torque [Nm]"]),
                "tool_wear_min": float(r["Tool wear [min]"]),
            },
        })

    ys = np.array([c["true_failure"] for c in cases], dtype=int)
    ps = np.array([c["pred_failure"] for c in cases], dtype=int)
    pr = np.array([c["prob_failure"] for c in cases])
    acc = accuracy_score(ys, ps)
    f1 = f1_score(ys, ps, zero_division=0)
    auc = roc_auc_score(ys, pr)
    n_fail = int(ys.sum())
    by_type = {m: int(sum(1 for c in cases if m in c["failure_types"] and c["true_failure"]))
               for m in MODES}
    multi_flag = int(sum(1 for c in cases if len(c["failure_types"]) > 1))
    flagged_ok = int(sum(1 for c in cases
                         if not c["true_failure"] and c["failure_types"]))
    print(f"SAMPLE n={len(cases)} failures={n_fail} by_type={by_type} "
          f"non_failures={len(cases) - n_fail}")
    print(f"SAMPLE acc={acc:.4f} fail_f1={f1:.4f} roc_auc={auc:.4f} "
          f"correct={int(sum(c['correct'] for c in cases))} "
          f"wrong={int(sum(not c['correct'] for c in cases))}")
    tp = int(((ys == 1) & (ps == 1)).sum()); fp = int(((ys == 0) & (ps == 1)).sum())
    fn = int(((ys == 1) & (ps == 0)).sum()); tn = int(((ys == 0) & (ps == 0)).sum())
    print(f"SAMPLE confusion [TN, FP, FN, TP] = [{tn}, {fp}, {fn}, {tp}]")
    print(f"multi-flag failure rows in sample: {multi_flag}; "
          f"non-failure rows carrying a subtype flag: {flagged_ok}")
    print("sample failure recall (TP/failures):", round(tp / n_fail, 3) if n_fail else None)

    meta = {
        "source": "AI4I 2020 Predictive Maintenance Dataset (UCI #601, CC BY 4.0, Matzka 2020). SYNTHETIC data generated to reflect real milling-machine data — proves the workflow shape, not performance on a real tool.",
        "model": "RandomForestClassifier, 300 trees, seed 42, class_weight balanced_subsample — identical to tool_fault_ai4i.py baseline()",
        "split": "Stratified 80/20 on Machine failure, seed 42: train 8,000 / test 2,000 rows; test has 68 failures. Flag counts among test failures (flags overlap, sum 72): TWF 10, HDF 29, PWF 13, OSF 16, RNF 0. Sample drawn from that test set (sample seed 123): all 10 TWF test rows included, remaining failures sampled across HDF/PWF/OSF, 49 non-failures sampled at random + 1 RNF-flagged non-failure included deliberately (see RNF note). (The TWF-only baseline in tool_fault_ai4i.py stratifies on TWF instead, so it has 9 TWF test positives — a different split of the same data, not a contradiction.)",
        "rnf_note": "RNF is effectively a broken label in AI4I 2020: 18 of its 19 rows have Machine failure == 0, and the single RNF failure (UDI 3611, also TWF) is in train, so the test split contains ZERO RNF failures. The 4 RNF-flagged test rows are all true non-failures; one is included in this sample as a non-failure case with its RNF flag visible. Do not present RNF as a triable failure mode.",
        "failure_type_note": "failure_types lists EVERY subtype flag set on the row; true_label joins them with '+'. Flags overlap: 24/10,000 rows carry >1 flag, and 18 rows carry a flag with Machine failure == 0 — those are kept as true 'No failure' with their flags visible, because the model predicts Machine failure, not the flags.",
        "sample_multi_flag_rows": multi_flag,
        "sample_flagged_non_failures": flagged_ok,
        "features": FEATURES + ["Type one-hot (L/M/H, drop_first)"],
        "leakage_note": "Subtype flags TWF/HDF/PWF/OSF/RNF are labels, never features.",
        "sample_n": len(cases),
        "sample_failures": n_fail,
        "sample_failures_by_type": by_type,
        "sample_non_failures": len(cases) - n_fail,
        "sample_accuracy": round(float(acc), 4),
        "sample_fail_f1": round(float(f1), 4),
        "sample_roc_auc": round(float(auc), 4),
        "sample_confusion_TN_FP_FN_TP": [tn, fp, fn, tp],
        "full_run_reference": "Full test (n=2,000, natural distribution): accuracy 0.981, fail-F1 0.621, ROC-AUC 0.957, confusion [1929, 3, 36, 32]. Quote these as the model's measured performance, NOT the sample metrics.",
        "balanced_sample_warning": "This sample is failure-enriched (~44% failures vs 3.4% in the full data), so its accuracy/F1/AUC are NOT comparable to the full-run numbers and must not be quoted as model performance. The sample exists so a user can try the model on real test rows.",
        "twf_limitation": "TWF-only model on the full test: F1 0.000 (9 test positives, none called at the 0.5 threshold) despite ROC-AUC 0.954 — ranks well, never calls one. Not presented as a trial; TWF cases in this sample are scored by the any-failure model and route to human Review in the workflow.",
        "note": "prob_failure is the any-failure model's P(Machine failure). confidence is max(prob, 1-prob). correct compares the 0.5-threshold prediction with the true Machine failure label.",
    }
    out = BASE / "results" / "ai4i_trial_cases.json"
    out.write_text(json.dumps({"meta": meta, "cases": cases}, indent=1))
    print("wrote", out, f"({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
