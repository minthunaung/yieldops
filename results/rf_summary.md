# RF — WM-811K lot-disjoint, FabEye-style features (measured)

Run: 8 Dec 2026, on this VM (no GPU, CPU only, local). Same subset/split as the earlier RF run.

- Loader: plain pd.read_pickle, pandas 2.1.4 venv (.venv-pandas15), same as lot_disjoint_fabeye.py.
- Data: full WM-811K `LSWMD.pkl`, DataFrame (811457, 6), columns waferMap, dieSize, lotName, waferIndex, trianTestLabel, failureType. Licence CC0 Public Domain. Attribution: Wu, Jang & Chen, IEEE TSM 2015.
- Subset: whole lots, shuffled (seed 42), accumulated until ~10000 labelled wafers: 637 lots, 10000 wafers.
- Split: LOT-DISJOINT 70/30 by lot — train 6741 wafers / 445 lots, test 3259 wafers / 192 lots. No lot in both splits. Identical lots/wafer counts to the earlier run.
- Features (289 total):
  - 256: 16x16 block-averaged fail map (value==2, padded/cropped to 64x64) — same as before.
  - 7: summary — overall, centre 22x22, edge, 4 quadrants — same as before.
  - 8 radial: fail fraction in concentric rings (radius 0-32 px, 4 px/ring); denominator = wafer pixels (value != 0) in the ring, 0 if none.
  - 8 angular: fail fraction in 45-degree sectors around the wafer centre; denominator = wafer pixels in the sector, 0 if none.
  - 10 spatial stats: centre fail (r<=8), edge fail (r>26), mid-annulus fail (20<r<=28), corner fail (four 12x12 corners), max 16x16 block mean, std of block means, connected fail clusters (4-connectivity on 16x16 blocks with mean > 0.25), largest-cluster share of failing blocks, radial contrast (ring max - min), angular contrast (sector max - min).
- Model: RandomForest, 300 trees, class_weight balanced_subsample, seed 42, n_jobs=-1.
- **RF LOT-DISJOINT test: accuracy 0.933, macro-F1 0.545** (majority 'None' baseline 0.866).
- Change vs the earlier run: accuracy +0.010, macro-F1 +0.125.
- Comparison: FabEye RandomForest, lot-disjoint, radial-density features, macro-F1 0.717, accuracy 93.6% (FabEye's result, MIT, https://github.com/anson10/FabEye). FabEye CNN lot-disjoint: macro-F1 0.858, accuracy 96.5%.
- Test / Product / Technology: NOT evaluated — no public dataset labels it. See labelling/ guide.

## Per-class F1 (test, n=3259)

| Pattern | F1 | test support |
|---|---|---|---|---|
| Center | 0.73 | 54 |
| Donut | 0.50 | 12 |
| Edge-Loc | 0.33 | 79 |
| Edge Ring | 0.87 | 197 |
| Loc | 0.11 | 62 |
| Near Full | 0.67 | 2 |
| None | 0.97 | 2821 |
| Random | 0.73 | 7 |
| Scratch | 0.00 | 25 |

```
              precision    recall  f1-score   support

      Center       0.82      0.67      0.73        54
       Donut       1.00      0.33      0.50        12
    Edge-Loc       0.68      0.22      0.33        79
   Edge Ring       0.97      0.79      0.87       197
         Loc       0.50      0.06      0.11        62
   Near Full       0.50      1.00      0.67         2
        None       0.94      1.00      0.97      2821
      Random       1.00      0.57      0.73         7
     Scratch       0.00      0.00      0.00        25

    accuracy                           0.93      3259
   macro avg       0.71      0.52      0.55      3259
weighted avg       0.92      0.93      0.92      3259

```

Model file: results/wm811k_rf.joblib (see results/wm811k_rf.txt for load line and versions). Script: rf_lot_disjoint.py.
