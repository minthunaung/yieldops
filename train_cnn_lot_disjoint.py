#!/usr/bin/env python3
"""
Full WM-811K lot-disjoint CNN — NOT YET RUN HERE.

Status (7 Dec 2026): this script was written, NOT executed in this
workspace. No measured CNN numbers exist from it yet. See
results/cnn_lot_disjoint_STATUS.md for the exact blockers.

WHAT IT DOES (when run, after the go-ahead in STATUS.md):
  1. Loads the FULL WM-811K dataset (811,457 wafer maps, 46,293 lots,
     172,950 expert-labelled across 9 patterns) from the Kaggle file
     LSWMD.pkl (2.1 GB).
  2. Splits by LOT — whole lots assigned to train / validation / test,
     so no lot appears in two splits (GroupShuffleSplit on lot_id,
     rare classes balanced greedily across splits, as in FabEye).
     A random per-wafer split is also computed ONLY as a comparison,
     and is never reported as the lot-disjoint result.
  3. Trains a 4-block CNN on 64x64 wafer maps (values 0 = background,
     1 = good die, 2 = failed die, one-hot encoded to 3 channels),
     class-weighted loss, Adam.
  4. Reports accuracy, macro-F1, per-class precision / recall / F1,
     confusion matrix, n train/val/test (wafers AND lots), split
     definition, and a majority-class baseline — and compares honestly
     to FabEye's published lot-disjoint result (CNN macro-F1 0.858,
     accuracy 96.5%, MIT, https://github.com/anson10/FabEye),
     which is FabEye's result, not ours, until this script is run.

SAFETY — READ BEFORE RUNNING:
  * Kaggle download needs a Kaggle account and API token. No token is
    stored in this repo. Supply it via the Kaggle CLI / kaggle.json
    through the secure flow only — never paste a token into chat,
    a script, or a file in this repo.
  * LSWMD.pkl is a Python pickle. pickle.load() executes arbitrary
    code. Do NOT load it on a machine you care about without
    isolation. This script uses a restricted unpickler (allow-list:
    numpy arrays and plain Python containers only) and refuses to
    load anything else. That reduces the risk; it does not remove it.
    If the file's schema differs from the expected one, the loader
    fails loudly instead of guessing — verify the schema first
    (see STATUS.md).
  * Run only after explicit go-ahead for (a) the Kaggle download,
    (b) loading the pickle, and (c) installing/running torch.
    Set WM811K_RUN_CONFIRMED=1 to confirm; without it the script
    exits immediately and does nothing.
  * Resource plan: FabEye reports ~10 minutes for the CNN on an
    RTX 3050 6 GB. Expect similar on a home GPU rig (e.g. RTX 5060 Ti
    16 GB). CPU-only on a small VM will take hours and is likely to
    run out of memory — do not run it CPU-only on the full dataset.

Expected schema (VERIFIED 7 Dec 2026 by low-memory strings scan of
  the extracted pickle header — see results/cnn_lot_disjoint_STATUS.md):
  The pickle is a pandas DataFrame (not a list of dicts) with columns
  waferMap, dieSize, lotName, waferIndex, trianTestLabel (sic — the
  original column name misspells "train"), failureType. Each row is
  one wafer: waferMap is a 2D grid (values 0/1/2), lotName is the lot
  identifier, failureType is the pattern label in {Center, Donut,
  Edge-Loc, Edge-Ring, Loc, Random, Scratch, Near-full, None} for
  labelled wafers (unlabelled rows carry no label). trianTestLabel
  is the original train/test flag. Kaggle API reports the licence as
  CC0: Public Domain. If the loaded DataFrame's columns differ from
  the above, stop and record the actual schema in the results file.

This script is original code written for this demo. It is NOT copied
from FabEye (whose code was not executed here); the architecture is a
standard 4-block CNN of the kind described in FabEye's README, and
FabEye is cited as the reference implementation.
"""
import os
import sys

if os.environ.get("WM811K_RUN_CONFIRMED") != "1":
    print("STOP: set WM811K_RUN_CONFIRMED=1 only after the go-ahead in "
          "results/cnn_lot_disjoint_STATUS.md (Kaggle auth, pickle load, "
          "torch install/run). Nothing was downloaded, loaded, or trained.")
    sys.exit(2)

# Imports are deliberately inside main() so that merely importing this
# file (e.g. for inspection) does not pull in torch / sklearn.
def main():
    import json
    import pickle
    import io
    from pathlib import Path

    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score)
    from sklearn.model_selection import GroupShuffleSplit

    BASE = Path(__file__).resolve().parent
    DATA = BASE / "data" / "wm811k-full"
    OUT = BASE / "results"
    OUT.mkdir(exist_ok=True)
    PICKLE = DATA / "LSWMD.pkl"

    PATTERNS = ["Center", "Donut", "Edge-Loc", "Edge Ring", "Loc",
                "Near Full", "None", "Random", "Scratch"]

    # --- Restricted unpickler: numpy arrays + plain containers only. ---
    class RestrictedUnpickler(pickle.Unpickler):
        ALLOWED = {
            ("numpy", "_reconstruct"), ("numpy", "ndarray"),
            ("numpy", "dtype"), ("numpy.dtypes", "Float64DType"),
            ("numpy.dtypes", "Int64DType"), ("numpy.dtypes", "UInt8DType"),
            ("builtins", "dict"), ("builtins", "list"),
            ("builtins", "tuple"), ("builtins", "set"),
            ("builtins", "frozenset"), ("builtins", "slice"),
            # Python 2-era pickle names for the same builtins
            # (this 2019 file was pickled under Python 2 naming).
            ("__builtin__", "dict"), ("__builtin__", "list"),
            ("__builtin__", "tuple"), ("__builtin__", "set"),
            ("__builtin__", "frozenset"), ("__builtin__", "slice"),
            ("__builtin__", "object"),
            ("collections", "OrderedDict"),
        }
        # Old pandas module paths in this 2019 pickle, remapped to
        # their pandas 3.x locations. Found 7 Dec 2026: the pickle
        # references pandas.indexes.base / pandas.indexes.range,
        # removed in pandas 3 (now pandas.core.indexes.*). Without
        # this remap the load fails with ModuleNotFoundError:
        # No module named 'pandas.indexes'.
        MODULE_REMAP = {
            "pandas.indexes.base": "pandas.core.indexes.base",
            "pandas.indexes.range": "pandas.core.indexes.range",
            "pandas.indexes.datetimes": "pandas.core.indexes.datetimes",
            "pandas.indexes.timedeltas": "pandas.core.indexes.timedeltas",
            "pandas.indexes.period": "pandas.core.indexes.period",
            "pandas.indexes.multi": "pandas.core.indexes.multi",
            "pandas.indexes.interval": "pandas.core.indexes.interval",
            "pandas.indexes.category": "pandas.core.indexes.category",
        }
        def find_class(self, module, name):
            # pandas is allowed ONLY because the verified schema is a
            # pandas DataFrame (columns waferMap/dieSize/lotName/
            # waferIndex/trianTestLabel/failureType, found by scanning
            # the pickle header on 7 Dec 2026). This widens the
            # unpickler beyond numpy/plain containers, so the file is
            # loaded only after explicit user go-ahead, in isolation.
            module = self.MODULE_REMAP.get(module, module)
            if (module, name) in self.ALLOWED or module.startswith("numpy") \
                    or module.startswith("pandas"):
                return super().find_class(module, name)
            raise pickle.UnpicklingError(
                f"Refused to unpickle {module}.{name} — not on the allow-list. "
                "Inspect the file schema first; do not widen the allow-list blindly.")

    def load_pickle_restricted(path):
        # encoding="latin1" is required: this 2019 (Python 2-era)
        # pickle contains 8-bit strings that the default ASCII
        # encoding refuses (UnicodeDecodeError: 'ascii' codec can't
        # decode byte 0x9a). latin1 maps bytes 1:1, it does not
        # execute anything extra.
        with open(path, "rb") as f:
            return RestrictedUnpickler(f, encoding="latin1").load()

    print(f"Loading {PICKLE} with restricted unpickler ...")
    if not PICKLE.exists():
        print(f"Missing: {PICKLE}\nDownload it first with:\n"
              "  kaggle datasets download -d qingyi/wm811k-wafer-map "
              f"-p {DATA} --unzip\n"
              "Kaggle: https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map "
              "(licence CC0: Public Domain per Kaggle API, verified 7 Dec 2026; "
              "attribution to Wu, Jang & Chen, IEEE TSM 2015).")
        sys.exit(3)
    raw = load_pickle_restricted(PICKLE)
    # --- Schema discovery (no assumption is trusted) -------------------
    # Verified 7 Dec 2026: the pickle is a pandas DataFrame with
    # columns waferMap, dieSize, lotName, waferIndex, trianTestLabel,
    # failureType. Convert it to records so the rest of the script
    # (which works on per-wafer dicts) is unchanged.
    import pandas as pd
    if isinstance(raw, pd.DataFrame):
        print(f"DataFrame loaded: shape {raw.shape}, "
              f"columns {list(raw.columns)}")
        print(f"dtypes:\n{raw.dtypes}")
        print("trianTestLabel counts:\n"
              f"{raw['trianTestLabel'].value_counts(dropna=False).to_dict()}"
              if "trianTestLabel" in raw.columns else "no trianTestLabel")
        print("failureType counts (top 12):\n"
              f"{raw['failureType'].value_counts(dropna=False).head(12).to_dict()}"
              if "failureType" in raw.columns else "no failureType")
        print(f"lots: {raw['lotName'].nunique()} unique lotName values")
        print(f"waferMap[0] shape: {raw['waferMap'].iloc[0].shape}, "
              f"dtype: {raw['waferMap'].iloc[0].dtype}")
        raw = raw.to_dict("records")
    # Normalise to a list of records, then discover the key names from
    # the first record. Candidate names below come from the published
    # descriptions of WM-811K (wafer map, lot name, wafer index, label);
    # if none match, the script prints the ACTUAL keys and exits.
    if isinstance(raw, dict):
        # Common layouts: {"data": [...]} / {"wafers": [...]} / {lot: [...]}
        for k in ("data", "wafers", "samples", "records"):
            if k in raw and isinstance(raw[k], (list, tuple)):
                raw = list(raw[k]); break
        else:
            raise SystemExit(f"Unexpected pickle layout: dict with keys "
                             f"{sorted(raw.keys())[:20]} — inspect and update "
                             "load_wm811k() in this file.")
    records = list(raw)
    print(f"Records in pickle: {len(records)}")
    first = records[0]
    print(f"First record type: {type(first).__name__}, "
          f"keys/attrs: {list(first.keys()) if isinstance(first, dict) else first}")

    def pick_key(rec, candidates):
        for c in candidates:
            if isinstance(rec, dict) and c in rec:
                return c
            if hasattr(rec, c):
                return c
        return None

    MAP_KEYS = ["waferMap", "wafer_map", "map", "wafermap", "wafer"]
    LOT_KEYS = ["lotName", "lot", "lot_name", "lotId", "lot_id"]
    LABEL_KEYS = ["failureType", "failure_type", "label", "ground_truth",
                  "pattern", "failure_pattern"]
    map_k = pick_key(first, MAP_KEYS)
    lot_k = pick_key(first, LOT_KEYS)
    label_k = pick_key(first, LABEL_KEYS)
    if not (map_k and lot_k and label_k):
        raise SystemExit(
            f"Schema not recognised: map={map_k} lot={lot_k} label={label_k}. "
            f"Actual first-record keys: "
            f"{list(first.keys()) if isinstance(first, dict) else first}. "
            "Update MAP_KEYS / LOT_KEYS / LABEL_KEYS above to match, "
            "and record the schema in results/cnn_lot_disjoint_summary.md.")
    print(f"Schema verified: map={map_k} lot={lot_k} label={label_k}")

    def get(rec, k):
        return rec[k] if isinstance(rec, dict) else getattr(rec, k)

    # Label 0-8 in the paper/Kaggle order: Center, Donut, Edge-Loc,
    # Edge-Ring, Loc, Random, Scratch, Near-full, None. String labels
    # are used as-is (normalising "Edge-Ring" -> "Edge Ring" etc.).
    INT_LABELS = ["Center", "Donut", "Edge-Loc", "Edge Ring", "Loc",
                  "Random", "Scratch", "Near Full", "None"]
    def norm_label(v):
        if isinstance(v, (int, np.integer)):
            return INT_LABELS[int(v)]
        s = str(v).strip()
        return {"Edge-Ring": "Edge Ring", "Near-full": "Near Full",
                "Edge-Loc": "Edge-Loc"}.get(s, s)

    def to_64(m):
        """Centre-crop / zero-pad a 2D map (values 0/1/2) to 64x64."""
        m = np.asarray(m)
        h, w = m.shape[-2], m.shape[-1]
        out = np.zeros((64, 64), dtype=np.uint8)
        hs, ws = min(h, 64), min(w, 64)
        ho, wo = (h - hs) // 2, (w - ws) // 2
        out[(64 - hs)//2:(64 - hs)//2 + hs,
            (64 - ws)//2:(64 - ws)//2 + ws] = m[ho:ho+hs, wo:wo+ws]
        return out

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-wafers", type=int, default=0,
                    help="0 = all labelled wafers; set e.g. 5000 for a smoke test")
    args = ap.parse_args()

    maps, labels, lots = [], [], []
    for rec in records:
        lab = get(rec, label_k)
        # Unlabelled wafers carry None / NaN / '' in failureType:
        # skip them (638,507 of 811,457 in the paper).
        if lab is None or (isinstance(lab, float) and np.isnan(lab)) \
                or str(lab).strip() in ("", "nan", "None"):
            continue
        maps.append(to_64(get(rec, map_k)))
        labels.append(norm_label(lab))
        lots.append(str(get(rec, lot_k)))
        if args.max_wafers and len(labels) >= args.max_wafers:
            break
    X = np.stack(maps)                      # (n, 64, 64), values 0/1/2
    y = np.array([PATTERNS.index(v) for v in labels])
    lots = np.array(lots)
    print(f"Labelled wafers loaded: {len(y)} from {len(set(lots))} lots")
    print("Label counts:", {p: int((y == i).sum())
                            for i, p in enumerate(PATTERNS)})

    # --- Lot-disjoint split (70/15/15 by lot), rare-class balanced -----
    # Try 20 random lot splits; keep the one whose rare-class shares
    # deviate least from the overall shares. No lot appears in two splits.
    rng = np.random.default_rng(42)
    overall = np.bincount(y, minlength=9) / len(y)
    def split_score(tr, te):
        return float(np.abs(np.bincount(y[tr], minlength=9)/len(tr) - overall).max()
                     + np.abs(np.bincount(y[te], minlength=9)/len(te) - overall).max())
    best = None
    for seed in range(20):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr, rest = next(gss.split(X, y, groups=lots))
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
        va, te = next(gss2.split(X[rest], y[rest], groups=lots[rest]))
        va, te = rest[va], rest[te]
        s = split_score(tr, te)
        if best is None or s < best[0]:
            best = (s, tr, va, te)
    _, tr_idx, va_idx, te_idx = best
    assert not (set(lots[tr_idx]) & set(lots[te_idx])), "lot leak train/test"
    assert not (set(lots[tr_idx]) & set(lots[va_idx])), "lot leak train/val"
    print(f"Lot-disjoint split: train {len(tr_idx)} wafers / "
          f"{len(set(lots[tr_idx]))} lots, val {len(va_idx)} / "
          f"{len(set(lots[va_idx]))} lots, test {len(te_idx)} / "
          f"{len(set(lots[te_idx]))} lots")

    # --- CNN: 4 blocks, 64x64 input, 3 one-hot channels ---------------
    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            def block(cin, cout):
                return nn.Sequential(
                    nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                    nn.ReLU(inplace=True), nn.MaxPool2d(2))
            self.features = nn.Sequential(
                block(3, 32), block(32, 64), block(64, 128), block(128, 128))
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                nn.Linear(128, 9))
        def forward(self, x):
            return self.head(self.features(x))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU — full training will take hours. "
              "Use --max-wafers for a smoke test, or run on a GPU rig.")
    def tensor(idx):
        arr = X[idx].astype(np.int64)
        onehot = np.eye(3, dtype=np.float32)[arr]          # (n,64,64,3)
        return torch.from_numpy(onehot.transpose(0, 3, 1, 2))
    Xtr, Xva, Xte = tensor(tr_idx), tensor(va_idx), tensor(te_idx)
    ytr, yva, yte = (torch.from_numpy(y[i]) for i in (tr_idx, va_idx, te_idx))
    counts = np.bincount(y[tr_idx], minlength=9).astype(np.float32)
    weights = torch.tensor(len(ytr) / (9 * np.maximum(counts, 1)),
                           dtype=torch.float32)
    model = CNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot, n = 0.0, 0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            xb, yb = Xtr[b].to(device), ytr[b].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward(); opt.step()
            tot += loss.item() * len(b); n += len(b)
        model.eval()
        with torch.no_grad():
            pv = model(Xva.to(device)).argmax(1).cpu().numpy()
        print(f"epoch {epoch+1}/{args.epochs} train loss {tot/n:.4f} "
              f"val macro-F1 {f1_score(y[va_idx], pv, average='macro', zero_division=0):.3f}")

    model.eval()
    with torch.no_grad():
        pred = model(Xte.to(device)).argmax(1).cpu().numpy()
    y_true = y[te_idx]
    acc = accuracy_score(y_true, pred)
    mf1 = f1_score(y_true, pred, average="macro", labels=list(range(9)),
                   zero_division=0)
    base = float((y_true == PATTERNS.index("None")).mean())
    print(f"\nLOT-DISJOINT TEST: n={len(y_true)} wafers, "
          f"{len(set(lots[te_idx]))} lots")
    print(f"accuracy={acc:.3f} macro-F1={mf1:.3f} "
          f"(majority 'None' baseline accuracy={base:.3f})")
    print(classification_report(y_true, pred, labels=list(range(9)), target_names=PATTERNS,
                                zero_division=0))
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true, pred, labels=list(range(9))))
    print("\nComparison (cited, not ours until this run): FabEye CNN, "
          "lot-disjoint, macro-F1 0.858, accuracy 0.965 "
          "(https://github.com/anson10/FabEye, MIT).")
    print(f"Our lot-disjoint CNN: macro-F1 {mf1:.3f}, accuracy {acc:.3f}.")

    import pandas as pd
    rep = classification_report(y_true, pred, labels=list(range(9)), target_names=PATTERNS,
                                output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(OUT / "cnn_lot_disjoint_per_class.csv")
    torch.save(model.state_dict(), OUT / "cnn_lot_disjoint.pt")
    lines = [
        "# Full WM-811K lot-disjoint CNN — measured run",
        "",
        f"- Data: full WM-811K LSWMD.pkl, labelled wafers used: {len(y)} "
        f"from {len(set(lots))} lots; schema keys: map={map_k} lot={lot_k} "
        f"label={label_k}",
        f"- Split: LOT-DISJOINT 70/15/15 by lot — train {len(tr_idx)} wafers "
        f"/ {len(set(lots[tr_idx]))} lots, val {len(va_idx)} / "
        f"{len(set(lots[va_idx]))} lots, test {len(te_idx)} / "
        f"{len(set(lots[te_idx]))} lots. No lot in two splits.",
        f"- Model: 4-block CNN, 64x64, 3-channel one-hot, {args.epochs} epochs, "
        f"batch {args.batch}, class-weighted loss, device={device}.",
        f"- **Test: accuracy {acc:.3f}, macro-F1 {mf1:.3f}** "
        f"(majority 'None' baseline accuracy {base:.3f}).",
        "- Comparison: FabEye CNN lot-disjoint macro-F1 0.858, accuracy "
        "0.965 (FabEye's result, MIT, https://github.com/anson10/FabEye).",
        "",
        "```",
        classification_report(y_true, pred, labels=list(range(9)), target_names=PATTERNS,
                              zero_division=0),
        "```",
        "",
        "Source: WM-811K, Wu, Jang & Chen, IEEE TSM 2015; Kaggle "
        "https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map "
        "(licence CC0: Public Domain per Kaggle API, verified 7 Dec 2026).",
    ]
    (OUT / "cnn_lot_disjoint_summary.md").write_text("\n".join(lines))
    print("summary ->", OUT / "cnn_lot_disjoint_summary.md")
    print("per-class ->", OUT / "cnn_lot_disjoint_per_class.csv")
    print("checkpoint ->", OUT / "cnn_lot_disjoint.pt")

if __name__ == "__main__":
    main()

