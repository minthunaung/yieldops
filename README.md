# YieldOps — public-data yield workflow (code)

Classify yield loss as **Test / Product / Technology**, then improve — with
honest, lot-disjoint benchmarks on public data only. No company data, no
Infineon data anywhere. Synthetic labelling is marked synthetic wherever used.

## Latest scores (measured, 8 Dec 2026)

| Model | Headline |
|---|---|---|
| CNN, WM-811K | test accuracy **98.3%**, macro-F1 **0.906** (n=25,518 wafers / 1,615 lots, lot-disjoint). 5-block CNN, 25 epochs, rotation/flip augmentation, no balanced sampler — removing the sampler was the fix; an earlier run with a balanced sampler scored 84.8% / 0.707 |
| RF, WM-811K | lot-disjoint accuracy **93.3%**, macro-F1 **0.545** (300 trees, 289 features: + radial/angular profiles + spatial stats) |
| MixedWM38 RF | subset accuracy **61.9%**, Hamming **93.2%**, macro-F1 **0.900** (per-label thresholds tuned on validation only: Scratch 0.30, Donut/Edge-Loc/Edge-Ring/Loc 0.45, others 0.50) |
| AI4I RF | fail-F1 **0.621**, ROC-AUC **0.957** (TWF-only F1 0.000 — route to Review) |
| C-MAPSS RF | RUL MAE **29.39** cycles, imminent F1 **0.873** |

Units rule used everywhere in this repo and the demo: **F1 always a decimal,
accuracy always a percentage**, metric labelled in every cell.

## Models (trained weights — on Kaggle, not here)

The trained models live on Kaggle, because the two largest files (625 MB,
268 MB) exceed GitHub's 100 MB per-file limit:

**https://www.kaggle.com/datasets/minthunaung/yieldops-models**

| File | Model | Headline, measured |
|---|---|---|
| `cnn_lot_disjoint.pt` | 5-block CNN (3→32→64→128→256→256), WM-811K, 25 epochs, Tesla T4 on Kaggle | test accuracy **98.3%**, macro-F1 **0.906** (n=25,518 wafers / 1,615 lots, lot-disjoint) |
| `wm811k_rf.joblib` | RandomForest 300 trees, WM-811K, 289 features | lot-disjoint accuracy **93.3%**, macro-F1 **0.545** (Edge-Loc 0.33, Loc 0.11; Scratch still 0.00) |
| `mixedwm38_rf.joblib` | RandomForest 150 trees, multi-label, MixedWM38 | subset accuracy **61.9%**, Hamming **93.2%**, macro-F1 **0.900** (with per-label thresholds in `mixedwm38_thresholds.json`) |
| `ai4i_rf.joblib` | RandomForest 300 trees, AI4I | fail-F1 **0.621**, ROC-AUC **0.957** (TWF-only F1 0.000 — route to Review) |
| `cmapss_rf_rul.joblib` | RandomForest regressor, C-MAPSS RUL | MAE **29.39** cycles |
| `cmapss_rf_imminent.joblib` | RandomForest, C-MAPSS imminent failure | F1 **0.873**, ROC-AUC **0.989** |

Load with `torch.load(..., weights_only=True)` for the `.pt`, and
`joblib.load(...)` for the `.joblib` files (scikit-learn 1.6.1, joblib 1.6.0,
numpy 1.26.4). See each model's companion `.txt` on Kaggle for exact features
and input format.

**Safety:** `.joblib` files are pickle-based and can execute code when loaded.
Load them only from the trusted Kaggle source above, never from a re-uploaded
copy elsewhere.

## Benchmarks (cited, not ours)

- FabEye (https://github.com/anson10/FabEye): lot-disjoint CNN macro-F1 0.858 /
  accuracy 0.965; RF macro-F1 0.717. Code only, no public weights.
- Wang et al., MixedWM38 deformable CNN: 93.20% accuracy (their number).
- VCDiag (Luu et al., MLCAD 2025): OpenTitan AES LightGBM top-1 0.869 /
  top-3 0.970; FabScalar 0.770 / 0.941. Cited, not reproduced here.
- VCDiag, our reproduction (same paper, OpenTitan AES): LightGBM ensemble
  top-1 0.8718 / top-3 0.9616 (n=2,138 test cases); paper LightGBM 0.869 / 0.970.
  Architecture: LightGBM ensemble (3 runs, soft vote), CPU only.

Our numbers are honest lot-disjoint / chronological / engine-disjoint baselines
with simple models; the gap to the benchmarks is the gap the workflow is meant
to close, not hide. No published benchmark exists for the exact
Test / Product / Technology task, and no public dataset labels it.

## Public data used

| Dataset | Source | Licence |
|---|---|---|
| WM-811K wafer maps | https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map | CC0 Public Domain |
| MixedWM38 | https://github.com/Junliangwangdhu/WaferMap | no licence file in source repo |
| SECOM | https://archive.ics.uci.edu/dataset/179/secom | CC BY 4.0 |
| AI4I 2020 | https://archive.ics.uci.edu/dataset/601/ai4i-2020-predictive-maintenance-dataset | CC BY 4.0 |
| C-MAPSS FD001 | NASA turbofan (Hugging Face mirror) | no licence stated by NASA |
| VCDiag / OpenTitan waveforms | https://zenodo.org/records/16791965 | CC BY 4.0 |

`download_data.py` fetches the public datasets. WM-811K needs pandas 2.1.4
(the pickle was made with pandas pre-2.0; pandas 3.x cannot load it) — see
`requirements.txt`.

## Code map

- `train_cnn_kaggle.py` / `gpu/wm811k-lot-disjoint-cnn.ipynb` — CNN
  training with augmentation, 5-block CNN, 25 epochs, no balanced sampler,
  lot-disjoint split, seed 42 — measured 8 Dec 2026: accuracy 98.3%,
  macro-F1 0.906. Colab variant alongside.
- `lot_disjoint_fabeye.py` — WM-811K lot-disjoint RandomForest baseline.
- `rf_lot_disjoint.py` — WM-811K lot-disjoint RandomForest
  (radial/angular profiles + spatial stats, macro-F1 0.545).
- `mixedwm38_diagnose.py` — MixedWM38 multi-label RF.
- `mixedwm38_threshold_tune.py` — MixedWM38 per-label threshold tuning
  (macro-F1 0.900, tuned on validation only).
- `tool_fault_ai4i.py` — AI4I tool-fault RF (replacement for blocked PHM 2018).
- `cmapss_baseline.py` — C-MAPSS RUL + imminent RF.
- `conformal_rf.py` — split-conformal gate on the WM-811K RF
  (90% target: coverage 0.898, Review 5.4%; 95%: coverage 0.953, Review 11.5%).
- `drift_calibration.py` — SECOM PSI drift calibration (naive thresholds fire
  everywhere; calibrated combined trigger does not fire on the main split).
- `synthetic_labelling.py` — synthetic Test/Product/Technology labelling
  (600 cases, RF 0.956 on scenario-disjoint test — synthetic only, not real
  Classify accuracy; no human labelling manpower was available).
- `demo.py`, `demo_extended.py` — the first 1-hour public-data demo
  (WM-811K sample RF 0.579, SECOM fail-F1 0.000, OpenTitan TF-IDF 0.750/0.893).
- `*_trial_*.py` — trial-case generators for the interactive demo
  (CNN 180 cases, MixedWM38 144, AI4I 90, C-MAPSS 90, in `results/`).
- `save_models.py` — retrains all RF baselines exactly and saves `.joblib`.
- `kaggle_upload_models.py` — uploads the models to the Kaggle dataset above.
- `labelling/` — Test/Product/Technology labelling guide + agreement method
  (human labelling: 2 blind reviewers, Cohen's kappa — not yet done, no
  manpower; synthetic labelling used instead).
- `results/*.md` — measured summaries for every run above.

## Reproduce

```bash
python3 -m venv .venv-pandas15   # pandas 2.1.4 is REQUIRED for the WM-811K pickle
pip install -r requirements.txt
python3 download_data.py
python3 lot_disjoint_fabeye.py   # ~1 min, CPU
python3 mixedwm38_diagnose.py    # ~2.5 min, CPU
```

The CNN needs a GPU: run `gpu/wm811k-lot-disjoint-cnn.ipynb` on free Kaggle
(2x T4) or Colab. VCDiag (pre-silicon arm) is now measured — ensemble top-1
0.8718 / top-3 0.9616 on OpenTitan AES (n=2,138); see LinkedIn Part 2.

## Licence

Code: MIT. Data and models: see the Kaggle dataset page and the table above.
