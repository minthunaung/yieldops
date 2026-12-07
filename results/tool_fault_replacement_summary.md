# Tool-fault replacement for blocked PHM 2018 — summary, 7 Dec 2026

Workstream 4 of the parallel step-by-step run. This file is the
integrator-facing summary; the full candidate table and method notes live in
`results/tool_fault_replacement.md` (Step 5, same day). Numbers below were
**re-run and reproduced in this workstream** — nothing is copied on trust.

## Verdict

**PHM 2018 ion mill stays BLOCKED — do not fake it.** Drive virus-scan
warning, quota exceeded, scoring site unreachable (documented in
`results/summary_extended.md`; not re-attempted here — a re-attempt would
not change the access outcome and the data was never downloaded).

**Adopted replacement for the Diagnose (tool) stage: AI4I 2020 Predictive
Maintenance (UCI #601).** It is the only candidate with all four: a verified
direct download, a clear CC BY 4.0 licence, a literal tool-wear failure
label (TWF), and a file small enough to run here.

## What was independently verified in this workstream

| Check | Result |
|---|---|
| AI4I download URL | `https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip` — HTTP 200, re-checked 7 Dec 2026 |
| AI4I licence | **CC BY 4.0**, DOI 10.24432/C5HS5C (UCI repository record; also confirmed by UCI beta page). Cite: Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C |
| AI4I file on disk | `data/ai4i/ai4i2020.csv`, 522,048 bytes, sha256 `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e` — matches the Step 5 hash |
| AI4I contents | 10,000 rows × 14 cols, 0 missing values. Failures 339 (3.4%): TWF 46, HDF 115, PWF 95, OSF 98, RNF 19 |
| AI4I baseline re-run | `.venv/bin/python tool_fault_ai4i.py` — exit 0, **identical** to Step 5 (see table below) |
| C-MAPSS file on disk | `data/cmapss/train_FD001.parquet`, 535,186 bytes, sha256 `0de38d568fa2c715533fbe4ca7943d28ba4efc808008e86f3b5cc2d54d380a6c` |
| C-MAPSS contents | 20,631 rows × 29 cols, 100 engines, 128–362 cycles/engine, RUL 0–361, exactly 100 rows with RUL == 0, 0 missing values |
| C-MAPSS baseline | **New in this workstream** — run with `cmapss_baseline.py`, engine-disjoint split (see below) |

## Measured baselines (reproduced / new, 7 Dec 2026)

### AI4I 2020 — primary tool-fault arm (reproduced exactly)

Loader + baseline: `tool_fault_ai4i.py`. Features: 5 sensor readings
(air/process temperature, rotational speed, torque, tool wear) + Type
one-hot. **The five subtype flags (TWF/HDF/PWF/OSF/RNF) are labels, never
features** — using them would leak the target. Stratified 80/20, seed 42,
RandomForest 300 trees.

| Target | n train / test | Positives in test | Accuracy (majority) | Fail-F1 | ROC-AUC | Confusion [TN, FP, FN, TP] |
|---|---|---|---|---|---|---|
| Machine failure (any) | 8,000 / 2,000 | 68 | **0.981** (0.966) | **0.621** | **0.957** | [1929, 3, 36, 32] |
| TWF only (tool-wear failure) | 8,000 / 2,000 | 9 | 0.996 (0.996) | **0.000** | **0.954** | [1991, 0, 9, 0] |

### NASA C-MAPSS FD001 — secondary, prognostics arm (new baseline)

Script: `cmapss_baseline.py`. **Engine-disjoint** split, 80 train engines /
20 test engines, seed 42 (no engine in both splits — the run-to-failure
analogue of lot-disjoint). Features: 3 settings + 21 sensors. RUL is the
target, never a feature. RandomForest 200 trees.

| Task | n train / test rows | Result |
|---|---|---|
| RUL regression | 16,527 / 4,104 | **MAE 29.39 cycles, RMSE 43.22 cycles** |
| Imminent failure (RUL ≤ 30) | 4,104 test rows, 620 positives | **accuracy 0.962** (majority 0.849), **F1 0.873, ROC-AUC 0.989**, confusion [3421, 63, 91, 529] |

Source: Saxena & Goebel (2008), NASA PCoE; FD001 = 1 operating condition,
1 fault mode (HPC degradation). File used here is the HF mirror
`SoyVitou/NASA-C-MAPSS-Turbofan-Engine`, `processed/FD001/train.parquet`.
Licence on the mirror is "other"; the NASA source carries no licence
statement — use with attribution, do not redistribute without checking terms.

## Candidates considered

| Candidate | Verdict | Why |
|---|---|---|
| **AI4I 2020 (UCI #601)** | **ADOPTED — primary** | Direct download, CC BY 4.0, literal TWF label, 0.5 MB |
| **NASA C-MAPSS FD001** | **Secondary — adopted for prognostics** | Verified + now baselined above; degradation/RUL, not a tool-fault label, so it fills the prognostics slot, not the PHM 2018 slot |
| PHM 2010 CNC milling | Not adopted | Challenge page loads but ~800 MB per cutter, DataPort copy account-gated (checked in Step 5, not re-verified here) |
| NASA Milling (S3 mirror) | Not adopted | Mirror returns 403 Forbidden (Step 5) |
| CWRU bearing (Zenodo mirror) | Not adopted — future option | 195 MB `.mat` vibration files; feature engineering out of demo scope (Step 5) |
| Bosch Production Line | Not adopted | Kaggle auth-gated, no tool-fault label as such (Step 5) |

## What the numbers honestly mean

- The tool-fault stage is now **proven in shape**: sensor readings →
  failure call, with a per-mode label available. The any-failure model
  genuinely beats baseline (F1 0.621 vs SECOM's 0.000 on the same kind of
  task).
- The TWF-only result is the honest caveat and mirrors SECOM exactly:
  46 positives in 10,000 rows (9 in test), so at the 0.5 threshold the
  model calls none (F1 0.000) even though it ranks them well (ROC-AUC
  0.954). Do not quote TWF accuracy (0.996) — it equals the majority
  baseline. In the workflow this routes to human **Review**, not
  auto-decision.
- **AI4I is synthetic** (UCI: "generated to reflect real predictive
  maintenance data"). Say so whenever the numbers are quoted — it proves
  the workflow shape, not performance on a real tool. It does **not**
  replace PHM 2018 like-for-like: PHM 2018 is real ion-mill sensor data
  with a scored RUL task; AI4I is synthetic, tabular, and contemporaneous
  (failure in this row, not remaining life). The RUL/prognostics slot is
  now covered in shape by C-MAPSS (MAE 29.39 cycles, engine-disjoint),
  which is simulated turbofan degradation, not a fab tool.
- C-MAPSS imminent-failure F1 0.873 looks strong, but it is a 30-cycle
  warning window on a simulated engine with a single fault mode — do not
  present it as a fab tool-fault score.

## For the central integrator (demo assembly)

- Diagnose (tool) stage: **PHM 2018 BLOCKED → AI4I 2020 adopted**.
  Display: any-failure F1 0.621 / ROC-AUC 0.957; TWF-only ROC-AUC 0.954,
  F1 0.000 on 9 test positives — Review-routed. Label the data
  **SYNTHETIC** on the figure.
- Prognostics / Fix+improve slot (optional): C-MAPSS FD001, engine-disjoint
  RUL MAE 29.39 cycles, imminent-failure F1 0.873 — label as simulated
  turbofan degradation, not fab data.
- SECOM remains the tool/process-sensor anomaly arm (fail-F1 0.000,
  ROC-AUC 0.606, chronological split).
- Files: `data/ai4i/ai4i2020.csv`, `tool_fault_ai4i.py`,
  `data/cmapss/train_FD001.parquet`, `cmapss_baseline.py`,
  `results/tool_fault_replacement.md` (full candidate table),
  `results/tool_fault_replacement_summary.md` (this file).
- Nothing was posted or shared externally.
