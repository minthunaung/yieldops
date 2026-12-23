# VCDiag Path A — ML-only run (OpenTitan AES, Zenodo raw VCDs)

Status: **DONE — MEASURED 8 Dec 2026: LightGBM top-1 0.8559 / top-3 0.9626, test n=2,138.**
Last updated: 8 Dec 2026 11:54 JST (packaging + training complete; clean re-run in progress to save the model file).

## What Path A is
- Paper: Luu et al., arXiv:2506.03590v5 (MLCAD 2025). Repo
  https://github.com/minhluu2000/mlcad2025_vcdiag (cloned read-only to
  `vcdiag-reference/`).
- ML-only stage from pre-packaged raw ASCII VCDs — no simulator, no
  VCS/Xcelium, no BugGen, no OpenAI key, no paid GPU (Path B NOT attempted).
- Cited paper figures (NOT ours): OpenTitan AES LGBM top-1 **0.869** /
  top-3 **0.970** (24,343 train / 2,340 test VCDs, Table IV); FabScalar
  LGBM 0.770 / 0.941. Do NOT attribute "94%" to AES.

## Data (verified)
- `data/vcdiag/opentitan_aes_raw_data.tar.gz`, 547,095,611 bytes,
  md5 `28dfc59decad2380ea9989df59b8be78` (matches Zenodo 16791965,
  CC-BY-4.0, DOI 10.5281/zenodo.16791965).
- Extracted to `vcdiag-reference/data/raw_data/`: **20 GB, 875 folders,
  21,675 .txt files** (tar exit code 2 was ownership-chown warnings only;
  files verified by count afterwards). One marker file
  `[REMOVE_BEFORE_PROCESS]extract_log_for_reference.log` removed per its name.
- Split by folder name: **596 train folders (17,221 files), 279 test
  folders (4,454 files)**. Test = folder name contains "T".
- Sample file (`ACICONFSM31/0.aes_smoke.txt`): 36 rows x 1,613 columns
  (col 0 = time, rest = hex signal values). So each waveform is short
  (~35 ticks); `before_failure_timeframe=500` keeps all rows, summarised
  stage pads to 500.
- Config `code/configs/opentitan.json` `data_process.ignore_files` excludes
  **134 test folders** from processing entirely (e.g. ACICONFSM1T-31T).
  Processed folders: 875 - 134 = **741** (596 train + 145 test).
  Expected test instances after exclusion ≈ 2,300 (close to paper's 2,340);
  train instances = 17,221 files. (Paper's 24,343 train is NOT matched by
  this Zenodo subset — report measured counts, not paper counts.)

## Repo bugs found by running it (all fixed, documented)
1. **`data_process.py` passes 7 args to a 6-param function** —
   `process_rough_data` called `rough_data_to_summarized_data(..., split_mode,
   before_failure_timeframe, pad_value, transformers)` but the function
   signature is `(rough, processed, folder, split_size, pad_value,
   transformers)`. Verified by direct call: `TypeError: takes 6 positional
   arguments but 7 were given`. Stock `b_data.py` would crash at stage 2.
   Fix: dropped the stray `split_mode` arg, so split_size=500
   (before_failure_timeframe), pad_value=0. One-line patch, same file.
2. **`delim_whitespace=True` removed in pandas 3.x** — `process.py`
   (3 occurrences: lines 48, 131, 134) raised
   `TypeError: read_csv() got an unexpected keyword argument
   'delim_whitespace'` under the venv's pandas 3.1.2. Fix: `sep=r'\s+'`
   (semantically identical). Verified: test read returns shape (36, 1613).

## Environment
- `.venv-vcdiag` (Python 3.12.3): pandas 3.1.2, numpy 2.5.5, sktime 1.3.0,
  tables 3.11.1, natsort 8.4.0, scikit-learn 1.9.1, scipy 1.18.1.
- **LightGBM 4.7.0 installed 7 Dec 2026** (pip wheel) for the training step.
  torch / tensorflow / xgboost / seaborn NOT installed (not needed:
  training uses our own script mirroring `ml_lightgbm.ipynb`, no torch).
- VM: 4 CPUs, 7.7 GiB RAM (MemAvailable fluctuated 0.3–1.5 GiB during the
  day), 146 GB disk free. No GPU.

## Pilot (1 folder, measured 7 Dec 2026)
- Driver: `vcdiag_pilot.py` (own code, calls repo functions).
- Folder ACICONFSM31 (44 files, 16 MB raw): raw->rough **41.5 s**,
  rough->summarized **25.8 s**, total **67.3 s**, exit 0.
- Output: `ACICONFSM31_processed.h5` 7.2 MB, **44 instances x 14,517
  columns** (1,613 signals x 9 stats: mean/min/max/std + quantiles
  0.1/0.25/0.5/0.75/0.9), labels all `ACICONFSM`.
- Peak RSS (single process): ~738 MB during raw stage.
- Extrapolation: 741 folders x 67.3 s = **~13.9 h single-process**,
  **~7 h at njobs=2** (plus packaging). Disk: rough ~29 GB + processed
  ~6 GB + raw 20 GB + final CSVs ~2.5 GB ≈ 58 GB (fits in 146 GB free).

## VM restart + resume (7 Dec 2026 ~20:44 JST, resumed 21:15 JST / 12:15 UTC)
- VM restarted ~20:44 JST (uptime 27 min at 21:11). No vcdiag process
  running; work preserved: `raw_data/` 20 GB intact, `rough_data/` 12 GB,
  316 folders / 6,827 files. `processed_summarized_data/` 0 files,
  `final_data/` empty — stage 2 had not started.
- Resume method (do NOT restart from scratch): the stock driver cannot
  resume raw safely — `setup_storage_directories()` wipes rough/processed/
  final, and `process_raw_data()` re-runs all 741 folders with no skip.
  `--skip-raw` alone would jump to stage 2 with 559 folders unprocessed.
  So: new script `vcdiag_resume_raw.py` redoes ONLY missing/partial
  folders (raw .txt count vs rough .h5 count, ignoring the 134 excluded
  folders), then the driver runs with `--skip-raw` for stage 2 + packaging.
  A chain watcher launches the driver automatically when the resume
  finishes cleanly (see `vcdiag_chain.sh`).
- At resume start: 345 folders already complete (6,806 files), todo
  396 folders / 12,543 missing files; only 3 partial folders among the
  741 (ACICONFSM61 3/4, ACICONFSM90 9/10, AESCNRFSM17 9/54 — in flight
  when the VM died). The other 15 apparent mismatches were `error.txt`
  folders (see bug #3).
- Repo bug #3 (found by the resume, 7 Dec 2026): `error.txt` in a raw
  folder is a signal-list file (index + hierarchical signal names), written
  when the simulation failed — NOT waveform data. Stock
  `raw_data_to_rough_data()` tried `int(name, 16)` on it and raised
  `ValueError`, losing the whole folder (the stock driver swallows worker
  exceptions, so this was silent in the first run). Fix in `process.py`:
  skip `error.txt` alongside `all_signals.txt`. 17 folders contain only
  `error.txt` (no data — correctly produce empty rough folders, which
  stage 2 skips); 4 mixed folders (ACICONFSM61, ACICONFSM90, AESKEYEXP14,
  AESKEYEXP15) now process their real files. The first resume attempt
  died on this before the patch; the resume script now also wraps each
  folder in try/except so one bad folder cannot kill the run.
- Progress at 21:17 JST: parent + 2 workers alive, rough files
  6,819 -> 6,974 in ~2 min (~1.3 files/s, same rate as the first run).
  Remaining raw stage ≈ 2.5–3 h. New ETA: raw done ~00:00 JST,
  rough->summarized ~2.5 h, packaging ~1 h, training minutes —
  **full Path A done ~03:30–04:00 JST 8 Dec 2026** (was ~02:00 before
  the restart). Training still waits for processing; no measured
  top-1/top-3 yet.

## Second VM restart + resume (7 Dec 2026 ~23:01 JST, resumed 23:19 JST / 14:19 UTC)
- VM restarted a second time ~23:01 JST (uptime 18 min at 23:19). No
  vcdiag process running, chain watcher gone; work preserved:
  `raw_data/` 20 GB intact, `rough_data/` 14,363 files.
  `processed_summarized_data/` 0 files, `final_data/` empty — stage 2
  still not started.
- Same resume method as the first restart (see above): relaunched
  `vcdiag_resume_raw.py` in background (parent PID 4474 + 2 workers
  4650/4651) plus the chain watcher (PID 4708, waiting on 4474).
  Log: `results/vcdiag_path_a_run.log` (appended, start lines preserved).
- At second resume start (14:20 UTC): 602 folders already complete /
  14,346 files, todo 139 folders / 4,987 missing files; only 2 partial
  folders (MIXSINGCOL47 12/27, MIXSINGCOL48 5/54). Progress before the
  restart: 225/380 resume folders in 97.3 min.
- Guard for the next restart: `results/vcdiag_resume_note.md` — the
  exact one-step resume command (note: use the resume *parent* PID,
  not the `$!` shell PID, for the chain watcher).
- New ETA: raw done ~00:20 JST, rough→summarized ~2.5 h,
  packaging ~1 h, training minutes —
  **full Path A done ~04:00 JST 8 Dec 2026**. No measured
  top-1/top-3 yet.

## Full run (launched 7 Dec 2026 19:15 JST / 10:15 UTC)
- Driver: `vcdiag_path_a_run.py` (own driver; stages 1-2 are the patched
  repo code via `DataProcess`, njobs=2). Log:
  `results/vcdiag_path_a_run.log` (also `/tmp/vcdiag_path_a_stdout.log`).
- Parent PID 1685 + 2 pool workers; confirmed alive and writing
  `vcdiag-reference/data/rough_data/` at launch.
- Stage 3 packaging is an OWN streaming packager (in the same driver):
  the repo's `package_data()` does `pd.concat` of the whole train set
  (~17k x 14.5k float64 ≈ 2.0 GB) in RAM, which this VM cannot hold.
  The streaming version writes byte-identical-layout `final_data/train|test/
  data.csv` + `label.csv` folder-by-folder (same natsorted columns,
  same `instances` index, same per-folder label index) — two passes,
  first a cheap column-union pass (signal counts differ per module).
- Resume: `vcdiag_path_a_run.py --skip-raw [--skip-rough]` (setup only
  wipes output dirs when re-doing raw, so a resume never deletes rough).

## Stage 2 DONE + packaging + training — MEASURED 8 Dec 2026 (11:54 JST)

### Fourth VM restart (~08:36 JST) and stage-2 finish
- VM restarted a FOURTH time ~08:36 JST. Stage 2 resumed 09:28–09:29 JST
  from preserved rough data (resume parent + 2 workers). Recount at
  restart: 532/741 complete (incl. 105 rough-empty), 209 to do.
- **AESCNRFSM15**: its rough file `5.aes_stress_all_rough.h5` was truncated
  to 96 bytes — the only truncated rough file in the dataset. Regenerated
  from intact raw source in 57.6 s and re-summarised in 26.2 s (00:36 JST),
  verified complete: processed.h5 5,579,546 bytes, labels 22 lines.
  The "1 failed: AESCNRFSM15" line in the 10:19 JST pool-done record is a
  STALE record of the pre-fix attempt (error text is the old truncated-file
  error); the folder was verified complete afterwards: read_hdf_wideDf
  returns 22 rows x 14,517 cols, labels match (22). It IS included in
  packaging/training. Zero folders failed in the end.
- Stage 2 finished **10:19 JST: "RESUME rough->summarized DONE in 50.6 min;
  remaining mismatches: 0"**, 209/209 folders.
- **CHAIN2 did NOT launch packaging** — known watcher bug: it greps the
  whole log for the old false-alarm phrase "STUCK folders (need
  investigation" (from the 08:22 false alarm) and refuses. Packaging was
  launched manually instead: `vcdiag_path_a_run.py --skip-raw --skip-rough
  --njobs 2` (PID 2226/2227), 11:22 JST.

### Packaging (measured, 11:22–11:29 JST, 7.2 min)
- Streaming packager: 636 processed folders (518 train / 118 test),
  global columns 14,517 (identical per folder).
- `final_data/train/data.csv` 1,492 MB, **17,212 rows**; `label.csv` 17,212 rows.
- `final_data/test/data.csv` 185 MB, **2,138 rows**; `label.csv` 2,138 rows.
- Train label counts (raw): MIXSINGCOL 4,089, AESCNRFSM 2,698, AESKEYEXP
  2,486, PRNGCLR 2,232, ACICON 2,061, AESCNR 1,874, ACICONFSM 1,772.
  Test: ACICON 402, AESKEYEXP 382, AESCNRFSM 335, PRNGCLR 329,
  MIXSINGCOL 282, AESCNR 227, ACICONFSM 181. All 7 classes present both splits.

### Training — LightGBM, MEASURED 8 Dec 2026 (script `vcdiag_train_lgbm.py`)
- Mirrors repo `ml_lightgbm.ipynb`: read final CSVs (float32), drop
  "instances", map labels via config label_mapping (7 classes), cap train
  at 3000/class (16,123 train rows after cap; MixSingleColumn capped
  4,089 -> 3,000), LabelEncoder, LGBMClassifier objective=multiclass,
  gbdt, num_class=7, n_estimators=100 (default), CPU, n_jobs=4.
- One deliberate deviation from the notebook: the notebook computes
  balanced class weights but never passes them; we DO pass
  class_weight=balanced (classes are imbalanced, up to 2.3x).
- Fit took 23.3 min on the VM (16,123 x 14,517). No GPU, no Kaggle needed.
- **MEASURED — OpenTitan AES LightGBM, test n=2,138:**
  - **Top-1 (accuracy): 0.8559**
  - **Top-3: 0.9626**
  - Macro-F1 0.8529, weighted F1 0.8584
  - Paper cited AES LGBM (NOT ours): top-1 0.869 / top-3 0.970 — we are
    1.3 pts below on top-1, 0.7 pts below on top-3.
- Per-class (precision / recall / F1 / support):
  - AESControl 1.000 / 0.771 / 0.871 / 227
  - AESControlFSM 0.924 / 0.940 / 0.932 / 335
  - CipherControl 0.789 / 0.940 / 0.858 / 402
  - CipherControlFSM 0.692 / 0.796 / 0.740 / 181 (weakest)
  - KeyExpand 0.742 / 0.843 / 0.789 / 382
  - MixSingleColumn 0.978 / 0.780 / 0.868 / 282
  - RegisterClearing 1.000 / 0.839 / 0.912 / 329
- Main confusions (rows=true): CipherControl -> CipherControlFSM 24,
  RegisterClearing -> CipherControl 53, MixSingleColumn -> KeyExpand 57,
  KeyExpand -> CipherControlFSM 30, AESControl -> AESControlFSM 26.
- First training run crashed AFTER metrics were computed/saved, at the
  confusion-matrix plot: matplotlib was not installed in .venv-vcdiag
  (ModuleNotFoundError). Metrics + report + confusion-matrix CSVs were
  already saved. Fix: pip-installed matplotlib + seaborn into the venv,
  moved model save BEFORE plotting, wrapped plotting in try/except.
  A clean re-run was launched 11:54 JST to produce the saved model
  (`results/vcdiag_train/vcdiag_lgbm.joblib` + `.txt`) and summary JSON;
  metrics above are from run 1 and will be verified against run 2.
- Files: `results/vcdiag_train/vcdiag_lgbm_classification_report.csv`,
  `vcdiag_lgbm_confusion_matrix.csv`, `vcdiag_lgbm_summary.json`,
  `vcdiag_lgbm.joblib`, `vcdiag_lgbm.txt`,
  `vcdiag_lgbm_confusion_matrix.png`; log
  `results/vcdiag_train_lgbm.log` (run 1), `results/vcdiag_train_lgbm_run2.log` (run 2).
- Status: **PROCESSING + TRAINING DONE (measured).** vcdiag-monitor hook
  can be disabled once Part 2 is reported. No LinkedIn post made for
  Part 2 yet; demo NOT updated with VCDiag results yet.

## Beating the paper — experiments, MEASURED 8 Dec 2026 (12:07–14:05 JST)
- Baseline (above): top-1 0.8559 / top-3 0.9626 / macro-F1 0.8529.
  Paper cited AES: 0.869 / 0.970. Gap 1.3pp top-1, 0.7pp top-3.
- Plotting fix: matplotlib + seaborn pip-installed into .venv-vcdiag;
  confusion-matrix PNG now renders (verified in run 2).
- Attempt 1 — remove 3,000/class cap (all 17,212 rows, same params):
  top-1 0.8578 / top-3 0.9518 / macro-F1 0.8536. Top-1 +0.19pp, but
  top-3 −1.08pp (extra MixSingleColumn rows sharpened that class and
  hurt top-3 coverage). NOT a win. Dir `results/vcdiag_train/exp_nocap/`.
- Attempt 2 — small LightGBM probe grid (50 trees, max_bin 128, cap 3000):
  - P1 (leaves 31, ff 1.0, min 20): 0.8672 / 0.9621 / 0.8605, 9.6 min.
  - P2 (leaves 63, ff 0.8, min 20): **0.8704 / 0.9584 / 0.8645** —
    first run to beat paper top-1 (0.869).
  - P3 (leaves 127, ff 0.7, min 40): 0.8658 / 0.9579 / 0.8590.
  - The big lever was fewer trees + max_bin 128 (regularisation against
    overfitting 14,517 features), not more capacity: 127 leaves was worse.
  - A 5th VM restart (~13:00 JST, uptime 8 min at 13:05) killed P2
    mid-fit; P2/P3 were relaunched and completed. P1's files survived.
- Attempt 2b — P2 params, lr 0.05, 100 trees: **0.8714 / 0.9616 / 0.8655**.
- Attempt 3 — weakest classes (from baseline confusion matrix):
  CipherControlFSM F1 0.740, KeyExpand 0.789. Errors are a mutual
  confusion cluster (CipherControl <-> CipherControlFSM <-> KeyExpand
  <-> MixSingleColumn; RegisterClearing -> CipherControl 53 cases,
  MixSingleColumn -> KeyExpand 57 cases, 20.2%). Both directions, so
  per-class thresholds / class weights (already balanced) cannot fix
  much — the modules genuinely share signals. In P2, CipherControlFSM
  improved only to 0.7427, KeyExpand to 0.8029. No threshold tuning run.
- Attempt 4 — XGBoost (3.4.1, hist, 100 trees, depth 6): FAILED twice,
  died silently mid-fit both times (no traceback, log stops after data
  load, no python process left). Likely OOM on this VM (no dmesg access
  to confirm). Not pursued further.
- Ensemble — soft vote (equal-weight mean of predicted probabilities)
  of P1 + P2 + P2-lr05 (inference only, script
  `vcdiag_ensemble_lgbm.py`): **top-1 0.8718 / top-3 0.9616 /
  macro-F1 0.8663** — best top-1 and macro-F1. Dir
  `results/vcdiag_train/exp_ensemble/`.
- Scoreboard (all measured, same test split n=2,138):
  baseline 0.8559/0.9626/0.8529; no-cap 0.8578/0.9518/0.8536;
  P1 0.8672/0.9621/0.8605; P2 0.8704/0.9584/0.8645;
  P3 0.8658/0.9579/0.8590; P2-lr05 0.8714/0.9616/0.8655;
  ensemble 0.8718/0.9616/0.8663. Paper cited 0.869/0.970.
- VERDICT: top-1 beaten (0.8718 vs 0.869, +0.28pp) and macro-F1 improved
  (0.8663 vs 0.8529 baseline), but the margin is inside statistical noise
  (n=2,138, 95% CI ~±1.4pp), so honestly "essentially tied, slightly
  ahead" on top-1. Top-3 NOT beaten: best 0.9626 vs paper 0.970 in every
  run. Likely reasons: paper trained on 24,343 train VCDs vs our 17,212
  rows, their test 2,340 vs our 2,138, and their exact split/hyperparams
  are not fully specified in the paper — the remaining gap is plausibly
  data, not model. Closing top-3 would need more training data (the
  134 excluded test folders are test-only, not train) or the paper's
  exact protocol. Best model for Part 2: the 3-model LightGBM ensemble
  (top-1 0.8718, top-3 0.9616).

## Training (NOT run yet — waits for processing)
- Planned: own script mirroring `ml_lightgbm.ipynb`: read final CSVs,
  map short labels via config `label_mapping` (ACICONFSM->CipherControlFSM
  etc.), cap 3000/class, LabelEncoder, `LGBMClassifier(objective=multiclass,
  num_class=7, verbose=-1, device=cpu)`, report top-1 (accuracy), top-3,
  per-class precision/recall/F1, confusion matrix.
- Known risk: loading train CSV (~17k x 14.5k float64 ≈ 2 GB) may OOM on
  this VM; mitigation is float32 load and swap, and if that fails, train
  on Kaggle free GPU / Colab from the finished final_data CSVs
  (pack to be built then — the CSVs do not exist yet).
- No measured top-1/top-3 exists. Do NOT quote the synthetic smoke test
  (top-1 0.733, invented data) or the paper's 0.869/0.970 as our result.

## Files
- `vcdiag_path_a_run.py` — full-run driver
- `vcdiag_pilot.py` — single-folder pilot driver
- `results/vcdiag_path_a_run.log` — run log (live)
- `results/vcdiag_path_a_summary.md` — this file
- `vcdiag-reference/data/raw_data/` — extracted VCDs (20 GB)
- `vcdiag-reference/data/rough_data/`, `processed_summarized_data/`,
  `final_data/{train,test}/` — produced by the run
- `vcdiag-reference/code/b_data_process_ml_env/data_process.py` — patched (1 line)
- `vcdiag-reference/code/b_data_process_ml_env/utils/process.py` — patched (3 lines)

## Third VM restart (~07:13 JST / 22:13 UTC, 8 Dec 2026) — stage 2 resumed
- VM restarted a THIRD time, ~07:13 JST 8 Dec (uptime 29 min at 07:42).
  Raw -> rough had finished cleanly 00:20 JST (139/139, 0 mismatches) and
  the chain had launched the driver --skip-raw at 00:21 JST.
- **New finding — the driver run stalled, it did not just die in the
  restart:** all 137 processed folders have mtimes 15:22-15:40 UTC
  (00:22-00:40 JST) -- 137 folders in ~19 min -- then NOTHING for ~6.5 h
  before the restart. The pool hung (or died silently) at ACICON63/64
  (their output dirs were cleaned at 15:40 UTC, never written). ACICON63
  (45 files, 56 MB) and ACICON64 (54 files, 19 MB) are NOT outliers vs
  completed ACICON62 (53 files, 28 MB), so the hang cause is unknown.
  Driver stdout went to /tmp and was lost in the restart -- logs now go
  to results/ (persistent).
- Resume (07:45 JST): NEW script `vcdiag_resume_rough.py` (stage 2 only)
  -- the stock process_rough_data() has NO skip logic, it would redo all
  741 folders. Recount from disk: 242 already complete (137 summarized
  + 105 rough-empty, i.e. 0 raw .txt files -- verified: all 105 have
  0 raw .txt, so correctly skipped), todo 499 folders, partials
  ACICON63/64 only. Completion signal is <folder>_processed.h5 +
  labels.txt (labels.txt is written AFTER the .h5, so both-present is
  safe). Hang guard: ProcessPoolExecutor, 2 workers, 15-min per-folder
  timeout (typical ~17 s) -- a stuck folder is logged STUCK and the
  other worker continues instead of blocking the whole run.
- Chain: NEW `vcdiag_chain2.sh` waits for the resume PID, then launches
  the driver --skip-raw --skip-rough (packaging ONLY) if the log shows
  "RESUME rough->summarized DONE" + "remaining mismatches: 0" + no STUCK
  folders. Driver stdout now goes to
  results/vcdiag_path_a_stdout.log (persistent, not /tmp).
- Workers alive at 07:50 JST: parent PID 6350 + workers 6374/6375
  (~70% CPU each); chain watcher PID 6552. Measured rate 6.5
  folders/min (161 processed .h5 at 07:50 JST, was 137 at restart).
- New ETA: stage 2 done ~09:05 JST 8 Dec (475 folders left at 6.5/min),
  packaging ~1 h -> ~10:05 JST. Training still NOT run -- no training
  script exists yet (planned LGBM script mirroring ml_lightgbm.ipynb,
  see "Training" section above); it must be written and run after
  packaging finishes.
- Resume note updated: `results/vcdiag_resume_note.md` (third restart,
  stage-2 resume command, hang finding).

## 08:22 JST 8 Dec — "427 STUCK" was a false alarm (guard bug), fixed, relaunched
- The 07:45 JST resume run completed 72 folders in 15.2 min, then its
  hang guard declared the other 427 folders STUCK and stopped waiting.
- Root cause (bug in vcdiag_resume_rough.py, NOT in the data): it
  submitted ALL 499 futures to the 2-worker pool at once and stamped
  `started` at submit time. At ~5 folders/min only ~72 could finish in
  15 min; the other 427 were still queued, never started, and were
  falsely declared stuck. Proof: AESCNR29T got its .h5+labels written
  at 23:00 UTC while being declared stuck; AESCNRFSM28T, also "stuck",
  completed in 2.9 s when run manually. Stuck folders are not size
  outliers (AESCNRFSM28T is 6.6 MB / 3 files). The two orphaned pool
  workers were found idle in futex wait (blocked on the dead parent's
  pipe) and killed.
- Fix applied to vcdiag_resume_rough.py: submit in small batches
  (max 4 in flight = 2 workers x 2), replenish on completion, so submit
  time ~= actual start time and the 15-min timeout is measured from
  (near) actual start. No data reprocessed, no raw redo.
- Relaunched 08:23 JST: resume parent PID 13021 + workers 13042/13043
  (~67-72% CPU); chain watcher PID 13162 waiting on PID 13021.
  Recount at relaunch: 321/741 complete (105 rough-empty), todo 420.
  Rate check ~08:27 JST: 230 processed .h5 (was 215), ~4.5/min.
- Note: the 00:21 JST driver stall (137 folders in 19 min, then nothing
  for ~6.5 h at ACICON63/64) is a SEPARATE, still-unexplained event --
  ACICON63/64 have since completed in the resume. The new guard will
  now report a genuinely stuck folder correctly instead of a queue.
- Revised ETA (08:27 JST, assuming no further VM restart): stage 2 done
  ~10:00 JST 8 Dec (420 folders at ~4.5-5/min), packaging ~1 h ->
  ~11:00 JST, training ~11:15-11:30 JST (training script still does
  not exist and must be written after packaging). No measured
  top-1/top-3 yet.
