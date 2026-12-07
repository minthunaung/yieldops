# WM-811K lot-disjoint CNN — MEASURED on free Kaggle GPU, 7 Dec 2026

- Notebook: https://www.kaggle.com/code/minthunaung/notebook5154093edf/edit (draft, not saved/published)
- GPU: 2x Tesla T4, torch 2.11.0+cu130, CUDA available, 30 free GPU hours remaining that week
- Data: (811,457, 6), 172,950 labelled, 46,293 lots; pickle load ~38-39 s
- Split lot-disjoint: train 121,065 wafers / 32,406 lots, test 25,518 wafers / 1,615 lots

## Smoke (SMOKE_TEST=True, 2 epochs)
- n=712 wafers, 48 lots, accuracy 0.910, macro-F1 0.373 (majority 'None' baseline 0.868)
- Fix needed: classification_report failed with 8 classes in smoke set vs 9 target_names; fixed in Kaggle draft and copied back to local files with labels=list(range(9))

## Full (SMOKE_TEST=False, 10 epochs, 4.5 min training)
- **LOT-DISJOINT TEST (FULL): n=25,518 wafers, 1,615 lots, accuracy 0.924, macro-F1 0.740** (majority baseline 0.849)
- Val macro-F1: epoch 1 0.536, epoch 5 0.746, epoch 9 0.783 (best), epoch 10 0.755
- Per-class F1: Center 0.88, Donut 0.72, Edge-Loc 0.63, Edge Ring 0.95, Loc 0.64, Near Full 0.89, None 0.96, Random 0.57, Scratch 0.41; macro precision 0.68, recall 0.89
- FabEye cited (not ours): CNN lot-disjoint macro-F1 0.858, accuracy 0.965
- Outputs in /kaggle/working: cnn_lot_disjoint.pt, cnn_lot_disjoint_per_class.csv, cnn_lot_disjoint_summary.md
- No payment, nothing posted/shared.
