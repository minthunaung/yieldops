# Drift threshold calibration — summary (SECOM PSI)

Measured by re-running `drift_calibration.py` (seed 42, `.venv-pandas15`,
pandas 2.1.4) on the SECOM data already in `data/secom/`; the re-run
reproduced `results/drift_calibration.md` exactly. Full analysis in that
file; this is the short, integrator-ready summary. Nothing invented.

## Method

- Data: SECOM, 1,567 rows, 590 sensors; 440 kept (std > 0 in train,
  < 40% missing). Chronological 80/20 split: train 1,253 rows, test 314.
- PSI per sensor, 10 quantile bins, NaN-dropped per column — same
  `psi()` as `demo_extended.py`.
- Two baselines: (a) permutation null — pooled rows shuffled, re-split
  1,253 vs 314, 100 reps; (b) the process's own baseline — 5 consecutive
  windows of ~313 rows, PSI between each pair, plus first vs last window.

## Measured PSI distribution (train vs test)

| Statistic | PSI |
|---|---|
| max | 3.623 |
| mean | 0.415 |
| median (p50) | 0.238 |
| p75 / p90 / p95 / p99 | 0.546 / 0.940 / 1.271 / 2.372 |
| PSI > 0.10 | 350 / 440 (79.5%) |
| PSI > 0.25 | 211 / 440 (48.0%) |

Top-10 sensors by PSI (column index within the 440 kept columns):
col 102: 3.623, col 118: 3.378, col 370: 3.138, col 396: 2.820,
col 71: 2.485, col 53: 2.195, col 38: 2.137, col 108: 1.998,
col 398: 1.970, col 115: 1.941. Top-10 mean 2.569, top-5 mean 3.089.

A naive 0.10 / 0.25 trigger fires on nearly everything: 79.5% of sensors
above 0.10, 48.0% above 0.25 in the main split — it cannot be a retraining
trigger on this process.

## Is the drift real? (permutation null, 100 reps)

| Null statistic | PSI |
|---|---|
| per-feature PSI p50 / p95 / p99 / p99.9 | 0.033 / 0.070 / 0.092 / 0.126 |
| per-feature PSI max over all reps | 0.216 |
| max PSI per rep, p50 / p95 / p99 / max | 0.118 / 0.169 / 0.186 / 0.216 |
| fraction of features > 0.25 per rep | 0.0% throughout |
| top-10 mean PSI per rep, p50 / p95 / p99 / max | 0.093 / 0.108 / 0.117 / 0.119 |

The drift is real, not sampling noise: measured median PSI (0.238) alone
exceeds the largest per-feature PSI in any null rep (0.216), and 48.0% of
sensors exceed 0.25 where the null never exceeds 0.0%. But thresholds
calibrated on this null still fail in practice: a null-calibrated combined
trigger (per-feature alert at 0.126, fraction rule at 0.0%, top-10 rule at
0.117) fires on the main split and on 4/4 window pairs — i.e. on
everything, every time. The null is the wrong baseline for this process.

## The process's own baseline (chronological windows)

| Comparison | max PSI | mean PSI | frac > 0.25 | top-10 mean PSI |
|---|---|---|---|---|
| W1 → W2 | 2.398 | 0.323 | 40.7% | 1.693 |
| W2 → W3 | 4.373 | 0.303 | 40.9% | 2.155 |
| W3 → W4 | 2.839 | 0.313 | 44.5% | 2.055 |
| W4 → W5 | 5.559 | 0.379 | 43.0% | 2.889 |
| W1 → W5 (long horizon) | 4.900 | 0.707 | 63.2% | 4.446 |
| Main train/test split | 3.623 | 0.415 | 48.0% | 2.569 |

This process drifts continuously: every consecutive window already has
40.7–44.5% of sensors above 0.25 (mean 42.3%) and a top-10 mean PSI of
1.69–2.89 (mean 2.20). The main split (48.0%, 2.569) sits just above the
normal window-to-window band; only the long-horizon W1 → W5 comparison
(63.2%, 4.446) is clearly outside it.

Recurring drifters: col 108 in the top-10 of all 4 window pairs, col 118
in 3 of 4; cols 53, 71, 113, 115 recur. Overlap of each window's top-10
with the main split's top-10 is 2–4 sensors (6/10 for W1 → W5) — the drift
signature is partly stable, partly rotating, so a fixed per-sensor list is
not the trigger.

Note on grouping: SECOM ships no sensor-group metadata (columns are
anonymous), so thresholds cannot be split by physical sensor group.
Grouping used here is by PSI quantile (below) and by recurrence across
windows (above).

## Proposed thresholds (calibrated per process — recommended)

Calibrated against the process's own window-to-window drift, not the
0.10/0.25 rules of thumb and not the statistical null:

| Rule | Threshold | What it flags (main train/test split) |
|---|---|---|
| Per-feature alert (investigate) | PSI > **1.271** (observed PSI p95) | 22 / 440 sensors (5.0%) — investigate, do not retrain |
| Per-feature alert (urgent) | PSI > **2.372** (observed PSI p99) | 5 / 440 sensors (1.1%) — top of the list |
| Fraction rule | fraction of features with PSI > 0.25 exceeds **49.5%** (worst normal window 44.5% + 5 pp) | 48.0% — below threshold |
| Top-k rule | mean PSI of worst 10 sensors exceeds **2.989** (worst normal window 2.889 + 0.10) | 2.569 — below threshold |
| **Combined retrain trigger** | **FIRE iff fraction rule AND top-k rule both exceed** | **does NOT fire** |

Quantile tiers for the per-feature alert: p90 = 0.940 (watch, 44 sensors),
p95 = 1.271 (investigate, 22 sensors), p99 = 2.372 (urgent, 5 sensors).
Sensors flagged for investigation at PSI > 1.271 in the main split:
cols 102, 118, 370, 396, 71, 53, 38, 108, 398, 115 (top 10) plus 12 more
above 1.271.

## Trigger rate (process-relative combined trigger)

| Comparison | Fraction > 0.25 | Top-10 mean PSI | Alerts (> 1.271) | Combined trigger |
|---|---|---|---|---|
| W1 → W2 | 40.7% | 1.693 | 14 | no fire |
| W2 → W3 | 40.9% | 2.155 | 14 | no fire |
| W3 → W4 | 44.5% | 2.055 | 16 | no fire |
| W4 → W5 | 43.0% | 2.889 | 19 | no fire |
| Main train/test split | 48.0% | 2.569 | 22 | **no fire** |
| W1 → W5 (long horizon) | 63.2% | 4.446 | 61 | **FIRE** |
| Permutation null (100 reps) | 0.0% | ≤ 0.119 | 0 | 0 / 100 fire |

Trigger rate: **0/4 consecutive window pairs, 0/1 main split, 1/1
long-horizon comparison, 0/100 null reps.** The naive rule (any feature
PSI > 0.25) fires on 211/440 features in the main split and on 4/4 window
pairs. The calibrated combined trigger fires only when drift accumulates
clearly beyond the process's normal window-to-window drift.

## Honest limitation

The main train/test split does **not** fire the calibrated retrain trigger,
yet the SECOM model trained on the earlier period scores fail-F1 0.000 and
ROC-AUC 0.606 on the later period. PSI alone is therefore not a sufficient
retraining gate on this process: drift is the process's normal state, and
the retrain decision needs a performance signal (labelled fail rate /
model metric on recent lots) alongside PSI. PSI here is best used as (a) a
per-feature investigation list (top 5% of sensors) and (b) a long-horizon
accumulation alarm — not as a standalone retrain trigger. These thresholds
are calibrated on one public dataset with 5 windows; a production process
would re-estimate the window baseline from its own history and re-check the
trigger against labelled outcomes.

## Files

- Script: `drift_calibration.py` (re-run verified 7 Dec 2026, exit 0,
  ~91 s; log `/tmp/drift_calib_verify.log`)
- Full analysis: `results/drift_calibration.md`
- This summary: `results/drift_calibration_summary.md`
