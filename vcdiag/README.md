# VCDiag reproduction scripts

These scripts reproduce the VCDiag OpenTitan AES result reported in the YieldOps README: LightGBM ensemble **top-1 0.8718 / top-3 0.9616 / macro-F1 0.8663** on n=2,138 test cases.

They are reproduction drivers, not a standalone package. They expect the original VCDiag reference code and public waveform data to be available locally:

- Original paper repo: https://github.com/minhluu2000/mlcad2025_vcdiag
- Public data: https://zenodo.org/records/16791965

Scripts:

- `vcdiag_path_a_run.py` — raw → rough → summarized → packaged data driver.
- `vcdiag_train_lgbm.py` — baseline LightGBM training.
- `vcdiag_train_lgbm_exp.py` — parameterized LightGBM experiments.
- `vcdiag_ensemble_lgbm.py` — soft-voting ensemble evaluation.
- `vcdiag_train_xgb.py` — XGBoost comparison attempt.
- `vcdiag_synthetic_smoke.py` — small synthetic smoke test of the idea.
- `results/vcdiag_path_a_summary.md` — run summary and documented deviations.

No company data is used. Public/synthetic data only.
