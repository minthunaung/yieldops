"""SYNTHETIC smoke test of the VCDiag *idea* only (Step 6).

What this is:
  - Generates small VCD files (real VCD text format) for 3 fake modules
    (ModuleA/B/C -- NOT OpenTitan, NOT AES/UART, no RTL, no simulator).
  - Parses them, applies VCDiag-style statistical compression
    (mean / std / min / max / q25 / q75 per signal, cf. the paper's
    SummaryTransformer step), and trains a RandomForest classifier
    (one of the four models in the VCDiag paper) to predict the
    faulty module. Reports top-1 / top-3 accuracy.

What this is NOT:
  - NOT a VCDiag run, NOT OpenTitan, NOT a reproduction of the
    paper's 77% top-1 / 94% top-3. Those numbers are cited, not
    reproduced. No simulator, RTL, UVM testbench or bug injection
    is involved. The class signal here is deliberately planted, so
    a high score only proves the *pipeline plumbing* (VCD text ->
    parse -> compress -> classify) works on this VM, nothing more.

Run: .venv/bin/python vcdiag_synthetic_smoke.py
Writes: results/vcdiag_synthetic_smoke.csv (one row per test waveform)
"""
import os
import random

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "vcdiag_synthetic_smoke.csv")
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

rng = np.random.default_rng(7)
random.seed(7)

MODULES = ["ModuleA", "ModuleB", "ModuleC"]
N_SIGNALS = 12
N_TICKS = 200
# Each module leaves its fingerprint on a different subset of signals.
FINGERPRINT = {"ModuleA": [0, 1, 2], "ModuleB": [4, 5, 6], "ModuleC": [8, 9, 10]}


def gen_waveform(module):
    """Return (T, d) int array: random walk + class shift on fingerprint signals."""
    x = rng.normal(0, 1, size=(N_TICKS, N_SIGNALS)).cumsum(axis=0) * 0.3
    for s in FINGERPRINT[module]:
        x[:, s] += 2.0  # planted class signal
    return np.round(x).astype(int)


def to_vcd(x, module):
    """Serialise an int array to minimal VCD text (1-bit-ish values as b-vectors)."""
    lines = ["$timescale 1ns $end", "$scope module top $end"]
    ids = [f"s{i}" for i in range(x.shape[1])]
    for i, sid in enumerate(ids):
        lines.append(f"$var wire 8 {sid} sig{i} $end")
    lines.append("$upscope $end")
    lines.append("$enddefinitions $end")
    lines.append("#0")
    lines.append("$dumpvars")
    for i, sid in enumerate(ids):
        lines.append(f"b{int(x[0, i] + 128) & 0xFF:08b} {sid}")
    lines.append("$end")
    for t in range(1, x.shape[0]):
        lines.append(f"#{t}")
        for i, sid in enumerate(ids):
            if x[t, i] != x[t - 1, i]:
                lines.append(f"b{int(x[t, i] + 128) & 0xFF:08b} {sid}")
    return "\n".join(lines) + "\n"


def parse_vcd(text, n_signals=N_SIGNALS, n_ticks=N_TICKS):
    """Minimal VCD parser back to a (T, d) array. Only handles our own format."""
    cur = np.zeros(n_signals, dtype=int)
    rows = []
    tick = -1
    for line in text.splitlines():
        if line.startswith("#"):
            if tick >= 0:
                rows.append(cur.copy())
            tick = int(line[1:])
        elif line.startswith("b"):
            bits, sid = line[1:].split()
            cur[int(sid[1:])] = int(bits, 2) - 128
    if tick >= 0:
        rows.append(cur.copy())
    arr = np.array(rows)
    assert arr.shape == (n_ticks, n_signals), arr.shape
    return arr


def compress(arr):
    """VCDiag-style statistical compression: 6 stats per signal -> 1 row."""
    feats = []
    for s in range(arr.shape[1]):
        col = arr[:, s].astype(float)
        feats += [col.mean(), col.std(), col.min(), col.max(),
                  np.quantile(col, 0.25), np.quantile(col, 0.75)]
    return feats


def main():
    rows, labels, raw_bytes = [], [], 0
    for module in MODULES:
        for _ in range(40):  # 40 waveforms per module = 120 total
            arr = gen_waveform(module)
            vcd = to_vcd(arr, module)
            raw_bytes += len(vcd.encode())
            back = parse_vcd(vcd)
            assert np.array_equal(back, arr), "VCD round-trip failed"
            rows.append(compress(back))
            labels.append(module)
    X = np.array(rows)
    y = np.array(labels)
    idx = rng.permutation(len(y))
    tr, te = idx[:90], idx[90:]
    clf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=4)
    clf.fit(X[tr], y[tr])
    proba = clf.predict_proba(X[te])
    classes = list(clf.classes_)
    top1 = np.mean([classes[i] == t for i, t in zip(proba.argmax(1), y[te])])
    top3 = np.mean([t in [classes[j] for j in np.argsort(p)[-3:]]
                    for p, t in zip(proba, y[te])])
    comp_bytes = X.nbytes
    print(f"waveforms: {len(y)} (train 90 / test 30), signals: {N_SIGNALS}, "
          f"ticks: {N_TICKS}, features/waveform: {X.shape[1]}")
    print(f"raw VCD text: {raw_bytes/1024:.1f} KiB -> compressed array: "
          f"{comp_bytes/1024:.1f} KiB ({raw_bytes/max(comp_bytes,1):.1f}x)")
    print(f"SYNTHETIC top-1: {top1:.3f}  top-3: {top3:.3f}  (planted signal; NOT VCDiag)")
    pd.DataFrame({
        "true_module": y[te],
        "pred_top1": [classes[i] for i in proba.argmax(1)],
        "pred_top2": [classes[i] for i in np.argsort(proba, axis=1)[:, -2]],
        "pred_top3": [classes[i] for i in np.argsort(proba, axis=1)[:, -3]],
        "p_top1": proba.max(1),
    }).to_csv(OUT, index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
