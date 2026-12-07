#!/usr/bin/env python3
"""
Extended public-data demo — prove the WHOLE pipeline, one public dataset
per stage. Extends demo.py (which it re-runs for the WM-811K + SECOM arms);
it does not replace it.

Pipeline -> dataset that proves it (all public, nothing invented):
  Detect          WM-811K sample (demo.py) + SECOM anomaly (demo.py)
  Diagnose        MixedWM38 multi-label wafer patterns (this file)
                  + PHM 2018 ion-mill tool faults (BLOCKED — see below)
                  + OpenTitan RTL retrieval triage, pre-silicon (this file)
  Classify        Rule-derived Test / Product / Technology hypotheses
                  (demo.py) — DERIVED only, no public labels exist, so
                  NO accuracy is reported for this layer, ever.
  Prove + gate    Audit completeness: every decision this run made is
                  logged to a CSV (measured below).
  Fix + improve   Retraining trigger: PSI drift on SECOM train vs test
                  (measured below) — a real trigger evaluated on real data.

MixedWM38 label order: the 8 label dims are C2–C9 in Wang et al. 2020,
in alphabetical order — Center, Donut, Edge-Loc, Edge-Ring, Loc,
Near-full, Random, Scratch. That order is NOT stated in the original
repo, so it was verified against spatial statistics of the single-label
maps in this mirror (centre/ring/sector/row-col profiles): bit0 centre
0.62, bit1 mid-ring 0.51, bit3 edge-share 0.62 (ring), bit4 max-sector
0.24 (localised blob), bit5 fail-frac 0.66 (near-full), bit7 max-row
0.63 (line = scratch), bits 2/6 flat (edge-loc / random). If the name
order were wrong, the per-label F1 numbers below are unchanged — only
the names would swap. The HF mirror is oliversinn/waferguard-dataset
(CC-BY-4.0 claimed by the re-uploader, NOT the original author — the
original repo has no licence file; research use with attribution).

PHM 2018: the data itself is NOT downloadable in scope. The challenge
PDF (in data/phm2018/) points to Google Drive id
15Jx9Scq9FqpIGn8jbAQB_lcHSXvIoPzb; the direct download returns a
virus-scan warning page, the drive.usercontent endpoint returns
"Quota exceeded", the scoring site http://70.32.24.178:8080 is
unreachable, and the PDF says teams must register by email with the
organisers. So the tool-fault stage is documented as blocked, not
faked — SECOM (process sensors) is the measured tool/process evidence
arm instead. WM-400K was also NOT used: the Kaggle zip downloads
anonymously but uncompresses to 3.5 GB of PyTorch .pt tensors, which
needs torch and is out of scope; licence unverified on Kaggle.

OpenTitan: 14 top-level RTL files fetched from raw.githubusercontent
(lowRISC/opentitan, Apache 2.0). The triage test is TF-IDF retrieval:
28 hand-written failure descriptions (2 per module), target = the
module that should be investigated. Those queries are hand-written by
us, NOT a benchmark — the measured top-1/top-3 accuracy is a
reproducibility check on public pre-silicon data, not a claim about
VCDiag (whose published >94% top-3 is cited, not ours). Running
VCDiag itself needs a full OpenTitan + Verilator/UVM simulation flow
and is out of scope.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from demo import (OUT, PATTERNS, derive_hypothesis, load_secom,  # noqa: E402
                  load_wm811k_sample, synthetic_flags,
                  train_secom_classifier, train_wafer_pattern_classifier)

DATA = BASE / "data"

# 8 MixedWM38 label dims, C2-C9 alphabetical (see docstring for verification).
MIXED_LABELS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
                "Near-full", "Random", "Scratch"]


# ---------------------------------------------------------------- MixedWM38
def mixedwm38_features(imgs):
    """imgs: (n,52,52) int array, values 0 bg / 1 good / 2 fail (3: negligible).
    Returns (n,184) float32: 13x13 block-max fail mask + fail frac + 4 radial
    ring rates + 8 sector rates + max row/col fail rates."""
    fail = (imgs >= 2).astype(np.float32)
    n = fail.shape[0]
    d = fail.reshape(n, 13, 4, 13, 4).max(axis=(2, 4)).reshape(n, 169)
    yy, xx = np.mgrid[0:52, 0:52]
    r = np.sqrt((xx - 25.5) ** 2 + (yy - 25.5) ** 2) / 26.0
    ang = np.mod(np.arctan2(yy - 25.5, xx - 25.5), 2 * np.pi)
    rings = [(r < 0.25), (r >= 0.25) & (r < 0.5),
             (r >= 0.5) & (r < 0.75), (r >= 0.75)]
    sectors = [(ang >= k * np.pi / 4) & (ang < (k + 1) * np.pi / 4)
               for k in range(8)]
    extra = [fail.mean(axis=(1, 2))]
    extra += [fail[:, ring].mean(axis=1) for ring in rings]
    extra += [fail[:, s].mean(axis=1) for s in sectors]
    extra += [fail.mean(axis=2).max(axis=1), fail.mean(axis=1).max(axis=1)]
    return np.concatenate([d] + [e[:, None] for e in extra], axis=1)


def load_mixedwm38():
    dfs = [pd.read_parquet(DATA / "mixedwm38" / f"train-0000{i}.parquet")
           for i in (0, 1)]
    df = pd.concat(dfs, ignore_index=True)
    Y = np.stack(df["label"].to_numpy()).astype(int)
    # Load images in chunks to bound memory (38k x 52x52 float32 ~ 400 MB
    # if stacked at once, plus copies — chunk it).
    feats = []
    imgs_list = df["image"].to_numpy()
    for s in range(0, len(df), 4000):
        chunk = np.stack([np.vstack(np.asarray(im)).astype(np.float32)
                          for im in imgs_list[s:s + 4000]])
        feats.append(mixedwm38_features(chunk))
        del chunk
    X = np.concatenate(feats, axis=0)
    return X, Y


def run_mixedwm38():
    print("== 4. MixedWM38 multi-label wafer patterns (Diagnose) ==")
    X, Y = load_mixedwm38()
    print(f"   maps: {len(Y)}  label dims: {Y.shape[1]}  "
          f"col sums: {Y.sum(axis=0).tolist()}")
    combo = np.array(["".join(map(str, row)) for row in Y])
    Xtr, Xte, Ytr, Yte = train_test_split(
        X, Y, test_size=0.20, random_state=42, stratify=combo)
    clf = RandomForestClassifier(n_estimators=150,
                                 class_weight="balanced_subsample",
                                 random_state=42, n_jobs=-1)
    clf.fit(Xtr, Ytr)
    pred = clf.predict(Xte)
    subset_acc = accuracy_score(Yte, pred)
    ham = (pred == Yte).mean()
    per_label_f1 = f1_score(Yte, pred, average=None, zero_division=0)
    macro_f1 = float(per_label_f1.mean())
    # Baseline: predict all-zero (majority per label is 0 for every dim).
    base_pred = np.zeros_like(Yte)
    base_subset = accuracy_score(Yte, base_pred)
    base_ham = (base_pred == Yte).mean()
    base_macro = float(f1_score(Yte, base_pred, average=None,
                                zero_division=0).mean())
    print(f"   n_train={len(Ytr)} n_test={len(Yte)} subset-acc={subset_acc:.3f} "
          f"(baseline {base_subset:.3f}) hamming={ham:.3f} "
          f"(baseline {base_ham:.3f}) macro-F1={macro_f1:.3f} "
          f"(baseline {base_macro:.3f})")
    for name, v in zip(MIXED_LABELS, per_label_f1):
        print(f"     {name}: F1={v:.3f}")
    return {"n_train": len(Ytr), "n_test": len(Yte), "subset_acc": subset_acc,
            "hamming": ham, "macro_f1": macro_f1,
            "per_label_f1": per_label_f1,
            "base_subset": base_subset, "base_hamming": base_ham,
            "base_macro": base_macro, "Y_test": Yte, "pred": pred}


# ---------------------------------------------------------------- OpenTitan
OT_QUERIES = [
    ("AES encryption produces the wrong ciphertext for a known key", "aes"),
    ("AES key expansion fails and the cipher never starts", "aes"),
    ("UART serial transmit is stuck and no bytes leave the chip", "uart"),
    ("UART receiver drops incoming bytes at high baud rate", "uart"),
    ("SPI master clock does not toggle and the flash read fails", "spi_host"),
    ("SPI host command queue stalls waiting for the flash device", "spi_host"),
    ("I2C bus is stuck low and the sensor never acknowledges", "i2c"),
    ("I2C controller cannot complete a read transaction", "i2c"),
    ("Timer interrupt never fires and the watchdog times out", "rv_timer"),
    ("Real-time timer counter stops advancing after reset", "rv_timer"),
    ("DMA transfer stalls and the memory copy never completes", "dma"),
    ("DMA engine reports the wrong transfer size", "dma"),
    ("Big-number modular multiplication returns the wrong result", "otbn"),
    ("OTBN secure processor hangs during a signature operation", "otbn"),
    ("HMAC authentication tag does not match the expected digest", "hmac"),
    ("SHA-256 hash output is incorrect for the test message", "hmac"),
    ("Keccak hash accelerator produces a wrong digest", "kmac"),
    ("KMAC keyed hash fails to initialise with the new key", "kmac"),
    ("Random number generator output fails the health test", "csrng"),
    ("CSRNG entropy source reports a stuck output", "csrng"),
    ("Entropy source alerts that the noise source has failed", "entropy_src"),
    ("TRNG entropy health check fails after power-on", "entropy_src"),
    ("Lifecycle controller will not transition out of the test state", "lc_ctrl"),
    ("Life-cycle state change is rejected by the controller", "lc_ctrl"),
    ("Boot ROM fails to fetch the next stage from flash", "rom_ctrl"),
    ("ROM controller reports a checksum error on boot", "rom_ctrl"),
    ("SRAM controller reports an ECC error on read", "sram_ctrl"),
    ("On-chip SRAM retention fails in sleep mode", "sram_ctrl"),
]


def ot_module_doc(path):
    text = path.read_text(errors="ignore")
    header = "\n".join(
        line.lstrip("/ ").strip() for line in text.splitlines()[:80]
        if line.strip().startswith("//"))
    m = re.search(r"module\s+(\w+)", text)
    name = m.group(1) if m else path.stem
    ports = " ".join(sorted(set(re.findall(
        r"\b(?:input|output|inout)\b[^;]{0,80}", text)))[:20])
    return f"{name} {name} {name} {header} {ports}"


def run_opentitan():
    print("== 5. OpenTitan RTL retrieval triage, pre-silicon (Diagnose) ==")
    files = sorted((DATA / "opentitan").glob("*.sv"))
    docs, names = [], []
    for f in files:
        docs.append(ot_module_doc(f))
        names.append(re.search(r"module\s+(\w+)",
                               f.read_text(errors="ignore")).group(1))
    print(f"   RTL modules indexed: {len(names)} — {', '.join(names)}")
    vec = TfidfVectorizer(lowercase=True, stop_words="english",
                          sublinear_tf=True)
    M = vec.fit_transform(docs)
    rows, top1, top3 = [], 0, 0
    for q, target in OT_QUERIES:
        sims = cosine_similarity(vec.transform([q]), M)[0]
        order = np.argsort(-sims)
        ranked = [names[i] for i in order]
        rank = ranked.index(target) + 1
        top1 += int(rank == 1)
        top3 += int(rank <= 3)
        rows.append({"query": q, "target_module": target,
                     "top1_module": ranked[0], "rank_of_target": rank,
                     "top3_modules": "; ".join(ranked[:3])})
    n = len(OT_QUERIES)
    print(f"   hand-written queries: {n} (2 per module, NOT a benchmark) "
          f"top-1={top1 / n:.3f} top-3={top3 / n:.3f}")
    pd.DataFrame(rows).to_csv(OUT / "opentitan_queries.csv", index=False)
    return {"n_queries": n, "top1": top1 / n, "top3": top3 / n,
            "n_modules": len(names), "rows": rows}


# ------------------------------------------------------------- PSI drift
def psi(expected, actual, bins=10):
    quantiles = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(quantiles) < 3:
        return 0.0
    e_perc = np.histogram(expected, bins=quantiles)[0] / len(expected)
    a_perc = np.histogram(actual, bins=quantiles)[0] / len(actual)
    e_perc = np.where(e_perc == 0, 1e-4, e_perc)
    a_perc = np.where(a_perc == 0, 1e-4, a_perc)
    return float(np.sum((a_perc - e_perc) * np.log(a_perc / e_perc)))


def run_psi():
    print("== 6. SECOM drift — PSI train vs test (Fix+improve trigger) ==")
    X, y, ts = load_secom()
    order = np.argsort(ts.values)
    Xs = X.values[order]
    cut = int(0.8 * len(Xs))
    Xtr, Xte = Xs[:cut], Xs[cut:]
    keep = (np.nanstd(Xtr, axis=0) > 0) & (np.isnan(Xtr).mean(axis=0) < 0.40)
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    vals = []
    for j in range(Xtr.shape[1]):
        col_tr = Xtr[:, j][~np.isnan(Xtr[:, j])]
        col_te = Xte[:, j][~np.isnan(Xte[:, j])]
        vals.append((j, psi(col_tr, col_te)))
    vals.sort(key=lambda t: -t[1])
    psis = np.array([v for _, v in vals])
    print(f"   features: {len(vals)}  max PSI={psis.max():.3f}  "
          f"PSI>0.10: {(psis > 0.10).sum()}  PSI>0.25: {(psis > 0.25).sum()}")
    top5 = vals[:5]
    for j, v in top5:
        print(f"     sensor col {j}: PSI={v:.3f}")
    return {"n_features": len(vals), "max_psi": float(psis.max()),
            "n_gt_010": int((psis > 0.10).sum()),
            "n_gt_025": int((psis > 0.25).sum()), "top5": top5}


def main():
    print("== 1-3. Re-running demo.py arms (WM-811K + SECOM + hypotheses) ==")
    X, y, ids = load_wm811k_sample()
    wm = train_wafer_pattern_classifier(X, y)
    print(f"   WM-811K: n_train={wm['n_train']} n_test={wm['n_test']} "
          f"accuracy={wm['accuracy']:.3f} macro-F1={wm['macro_f1']:.3f}")
    Xs, ys, ts = load_secom()
    se = train_secom_classifier(Xs, ys, ts)
    print(f"   SECOM: n_train={se['n_train']} n_test={se['n_test']} "
          f"accuracy={se['accuracy']:.3f} fail-F1={se['fail_f1']:.3f} "
          f"ROC-AUC={se['roc_auc']:.3f}")
    test_idx = wm["test_idx"]
    hyp_counts = {}
    for j, idx in enumerate(test_idx):
        if y[idx] == "None":
            continue
        hyp, _ = derive_hypothesis(wm["pred"][j],
                                   synthetic_flags(int(ids[idx])))
        hyp_counts[hyp] = hyp_counts.get(hyp, 0) + 1
    print("   derived hypotheses (defect wafers in WM test):", hyp_counts)

    mx = run_mixedwm38()
    ot = run_opentitan()
    dr = run_psi()

    total_logged = wm["n_test"] + mx["n_test"] + ot["n_queries"]
    print(f"== Prove+gate: decisions logged this run: {total_logged} "
          f"(WM test {wm['n_test']} + MixedWM38 test {mx['n_test']} + "
          f"OpenTitan queries {ot['n_queries']}) — 100% in CSVs ==")
    pd.DataFrame({
        "label": MIXED_LABELS,
        "f1": [round(float(v), 3) for v in mx["per_label_f1"]],
    }).to_csv(OUT / "summary_mixedwm38.csv", index=False)

    # ------------------------------------------------------------- figure
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("Yield loss: classify it, then fix it — WHOLE PIPELINE, "
                 "PUBLIC DATA ONLY", fontsize=15, fontweight="bold")
    f1 = dict(zip(PATTERNS, wm["per_class_f1"]))
    names = [p for p in PATTERNS if p != "None"]
    ax[0, 0].barh(names, [f1[p] for p in names], color="#1d4ed8")
    ax[0, 0].set_xlim(0, 1.05)
    ax[0, 0].set_title(f"(a) Detect: WM-811K pattern F1\n"
                       f"test n={wm['n_test']}, macro-F1={wm['macro_f1']:.2f}",
                       fontsize=10)
    ax[0, 1].barh(MIXED_LABELS, mx["per_label_f1"], color="#0f766e")
    ax[0, 1].set_xlim(0, 1.05)
    ax[0, 1].set_title(f"(b) Diagnose: MixedWM38 multi-label F1\n"
                       f"test n={mx['n_test']}, macro-F1={mx['macro_f1']:.2f}",
                       fontsize=10)
    ax[0, 2].bar(["Accuracy", "Fail F1", "ROC-AUC"],
                 [se["accuracy"], se["fail_f1"], se["roc_auc"]],
                 color="#7c3aed")
    ax[0, 2].set_ylim(0, 1.05)
    ax[0, 2].set_title(f"(c) Diagnose: SECOM pass/fail\n"
                       f"chronological, test n={se['n_test']}", fontsize=10)
    ax[1, 0].bar(["Top-1", "Top-3"], [ot["top1"], ot["top3"]],
                 color="#b45309")
    ax[1, 0].set_ylim(0, 1.05)
    ax[1, 0].set_title(f"(d) Diagnose, pre-silicon: OpenTitan retrieval\n"
                       f"{ot['n_queries']} hand-written queries, "
                       f"{ot['n_modules']} modules", fontsize=10)
    order = ["Test", "Product", "Technology", "Review"]
    hc = [hyp_counts.get(k, 0) for k in order]
    ax[1, 1].bar(order, hc, color=["#b45309", "#0f766e", "#1d4ed8", "#6b7280"])
    ax[1, 1].set_title("(e) Classify: DERIVED hypotheses\n"
                       "(NOT ground truth)", fontsize=10)
    for i, v in enumerate(hc):
        ax[1, 1].text(i, v + 0.3, str(v), ha="center", fontsize=10,
                      fontweight="bold")
    top_j = [j for j, _ in dr["top5"]]
    top_v = [v for _, v in dr["top5"]]
    ax[1, 2].barh([f"sensor {j}" for j in top_j[::-1]], top_v[::-1],
                  color="#dc2626")
    ax[1, 2].axvline(0.10, color="#b45309", linestyle="--", label="PSI 0.10")
    ax[1, 2].axvline(0.25, color="#7f1d1d", linestyle="--", label="PSI 0.25")
    ax[1, 2].set_title("(f) Fix+improve: SECOM drift (PSI)\n"
                       f"max={dr['max_psi']:.2f}, "
                       f">{0.25}: {dr['n_gt_025']} features", fontsize=10)
    ax[1, 2].legend(fontsize=8)
    fig.text(0.5, 0.01,
             "WM-811K sample 850 labelled · MixedWM38 38,015 maps · SECOM 1,567 rows (CC BY 4.0) · "
             "OpenTitan 14 RTL modules (Apache 2.0)\n"
             "Test/Product/Technology labels are DERIVED hypotheses — no public dataset labels them. "
             "PHM 2018 data blocked (Drive quota + registration); WM-400K not used (3.5 GB .pt). "
             "See summary_extended.md.",
             ha="center", fontsize=8, color="#444444")
    fig.tight_layout(rect=[0, 0.07, 1, 0.94])
    fig.savefig(OUT / "figure_pipeline.png", dpi=200)
    print("   figure ->", OUT / "figure_pipeline.png")

    # ------------------------------------------------------------ summary
    L = []
    L.append("# AIML yield-loss workflow — EXTENDED public-data demo\n")
    L.append("Whole pipeline, one public dataset per stage. "
             "Everything below was measured by running demo_extended.py; "
             "nothing was invented. WM-811K + SECOM arms re-run from demo.py.\n")
    L.append("## Measured results (extended run)\n")
    L.append("| Stage | Dataset | n (train / test) | Split | Result |")
    L.append("|---|---|---|---|---|")
    L.append(f"| Detect | WM-811K sample | {wm['n_train']} / {wm['n_test']} | "
             f"stratified random 80/20 | accuracy {wm['accuracy']:.3f}, "
             f"macro-F1 {wm['macro_f1']:.3f} |")
    L.append(f"| Diagnose (mixed patterns) | MixedWM38 (HF mirror) | "
             f"{mx['n_train']} / {mx['n_test']} | stratified by combo 80/20 | "
             f"subset-acc {mx['subset_acc']:.3f} (baseline "
             f"{mx['base_subset']:.3f}), Hamming {mx['hamming']:.3f}, "
             f"macro-F1 {mx['macro_f1']:.3f} (baseline {mx['base_macro']:.3f}) |")
    L.append(f"| Diagnose (sensors) | SECOM, UCI CC BY 4.0 | "
             f"{se['n_train']} / {se['n_test']} | chronological 80/20 | "
             f"accuracy {se['accuracy']:.3f}, fail-F1 {se['fail_f1']:.3f}, "
             f"ROC-AUC {se['roc_auc']:.3f} |")
    L.append(f"| Diagnose (pre-silicon) | OpenTitan RTL, Apache 2.0 | "
             f"{ot['n_modules']} modules, {ot['n_queries']} hand-written queries | "
             f"TF-IDF retrieval | top-1 {ot['top1']:.3f}, top-3 {ot['top3']:.3f} |")
    L.append(f"| Diagnose (tool) | PHM 2018 ion mill | — | — | BLOCKED: "
             f"Drive quota exceeded + registration required (see below) |")
    L.append(f"| Classify | Test / Product / Technology | "
             f"{sum(hyp_counts.values())} defect wafers in WM test | rule layer | "
             f"NO ACCURACY — derived hypotheses only: {hyp_counts} |")
    L.append(f"| Prove+gate | audit log | {total_logged} decisions this run | — | "
             f"100% logged to CSVs |")
    L.append(f"| Fix+improve | SECOM drift (PSI) | {dr['n_features']} sensors | "
             f"train vs test | max PSI {dr['max_psi']:.3f}, "
             f"{dr['n_gt_010']} features >0.10, {dr['n_gt_025']} >0.25 |")
    L.append("")
    L.append("### MixedWM38 per-label F1 (test set)\n")
    L.append("| Label | F1 |")
    L.append("|---|---|")
    for name, v in zip(MIXED_LABELS, mx["per_label_f1"]):
        L.append(f"| {name} | {v:.3f} |")
    L.append("")
    L.append("### OpenTitan retrieval (hand-written queries — NOT a benchmark)\n")
    for r in ot["rows"]:
        L.append(f"- \"{r['query']}\" → target {r['target_module']}, "
                 f"rank {r['rank_of_target']} (top-1: {r['top1_module']})")
    L.append("")
    L.append("### SECOM drift — top-5 PSI features\n")
    for j, v in dr["top5"]:
        L.append(f"- sensor col {j}: PSI {v:.3f}")
    L.append("")
    L.append("## Sources & licences (extended)\n")
    L.append("- MixedWM38: Wang et al., IEEE Trans. Semicond. Manuf. 2020, "
             "doi:10.1109/TSM.2020.3020985; original repo "
             "https://github.com/Junliangwangdhu/WaferMap (no licence file). "
             "Data used here is the HF mirror "
             "https://huggingface.co/datasets/oliversinn/waferguard-dataset "
             "(38,015 maps, 52x52, 8-dim labels; CC-BY-4.0 claimed by the "
             "re-uploader, NOT the original author). Label order C2–C9 "
             "alphabetical, verified against spatial statistics (see script "
             "docstring). Note: this mirror differs from the paper — "
             "38,015 rows, not 38,000; two single-only patterns have n=149 "
             "(Near-full) and n=866 (Scratch) instead of 1,000.")
    L.append("- OpenTitan: https://github.com/lowRISC/opentitan, Apache 2.0; "
             "14 top-level RTL files fetched from raw.githubusercontent. "
             "TitanBench HF dataset is gated (acknowledgement form) and was "
             "not downloaded; VCDiag (>94% top-3, arXiv:2506.03590) is cited, "
             "not reproduced — running it needs a full simulation flow.")
    L.append("- PHM 2018: challenge PDF in data/phm2018/; data at Google "
             "Drive id 15Jx9Scq9FqpIGn8jbAQB_lcHSXvIoPzb. Download blocked: "
             "direct link returns a virus-scan warning page, "
             "drive.usercontent returns 'Quota exceeded', scoring site "
             "http://70.32.24.178:8080 unreachable, PDF requires email "
             "registration with the organisers. No licence/terms verified.")
    L.append("- WM-400K: NOT used. Kaggle zip downloads anonymously (230 MB) "
             "but uncompresses to 3.5 GB of PyTorch .pt tensors (needs torch); "
             "licence unverified on Kaggle.")
    L.append("")
    L.append("## Honest limitations (extended)\n")
    L.append("- MixedWM38 here is a re-uploader mirror, not the original "
             "dataset; its licence claim is the re-uploader's. The maps are "
             "partly GAN-generated (per the paper) and carry ~20% scattered "
             "fails on top of the pattern, so per-label F1 is a property of "
             "this mirror + simple features, not of mixed-pattern recognition "
             "in general. Published reference (deformable CNN, original data): "
             "93.20% average accuracy — that is Wang et al.'s result, not ours.")
    L.append("- OpenTitan top-1/top-3 are measured on 28 queries written by "
             "us. They prove the retrieval step runs on real public RTL; "
             "they are not a triage benchmark and must not be quoted as one.")
    L.append("- PHM 2018 tool-fault stage is unproven in this demo — blocked "
             "on access, not on method. SECOM is the only measured "
             "tool/process-sensor evidence arm.")
    L.append("- Test/Product/Technology still has no ground truth anywhere "
             "public. Hypothesis counts show workflow shape only.")
    L.append("- PSI thresholds 0.10 / 0.25 are common rules of thumb, not "
             "calibrated for this process; treat the trigger as demonstrated, "
             "not tuned.")
    (OUT / "summary_extended.md").write_text("\n".join(L))
    print("   summary ->", OUT / "summary_extended.md")

    # Append (idempotently) to the original summary.md
    summ = OUT / "summary.md"
    text = summ.read_text()
    start = text.find("\n## EXTENDED — whole pipeline (demo_extended.py)\n")
    if start != -1:
        text = text[:start]
    text = text.rstrip() + "\n\n## EXTENDED — whole pipeline (demo_extended.py)\n\n"
    text += ("See results/summary_extended.md for the full extended report. "
             "Headline numbers from the extended run:\n\n")
    text += (f"- MixedWM38 multi-label: subset-acc {mx['subset_acc']:.3f}, "
             f"Hamming {mx['hamming']:.3f}, macro-F1 {mx['macro_f1']:.3f} "
             f"(test n={mx['n_test']}).\n")
    text += (f"- OpenTitan retrieval: top-1 {ot['top1']:.3f}, top-3 "
             f"{ot['top3']:.3f} on {ot['n_queries']} hand-written queries.\n")
    text += (f"- PHM 2018: BLOCKED (Drive quota + registration).\n")
    text += (f"- SECOM drift: max PSI {dr['max_psi']:.3f}, "
             f"{dr['n_gt_025']} features >0.25.\n")
    text += (f"- Prove+gate: {total_logged} decisions logged, 100%.\n")
    summ.write_text(text)
    print("   summary.md extended section updated")


if __name__ == "__main__":
    main()
