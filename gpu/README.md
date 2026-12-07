# Free GPU — WM-811K lot-disjoint CNN

**Status 7 Dec 2026: NO measured CNN numbers yet. The notebooks below are built, validated (nbformat valid, all Python code compiles), and ready to run — but the Kaggle push from this VM FAILED at authentication (see "Push attempt" below), so no training has run yet. Nothing here is a result. Do not quote any CNN number as ours until a run completes.**

## Free GPU — verified limits (checked 7 Dec 2026)

Kaggle free GPU is now **GPU T4 x2 — two NVIDIA T4, 16 GB each**. The P100 was retired 15 Sep 2026; a notebook asking for P100 now runs on T4 x2.
- Weekly quota: **~30 GPU-hours/week** ("30 hours or sometimes higher"), resets Saturday 00:00 UTC
- Max session: **12 hours**; Save & Run All runs in the background, tab can be closed
- Session: 4 CPU cores, ~29 GB RAM, 20 GB saved disk (`/kaggle/working`)
- This run needs ~10–30 min (FabEye: ~10 min on RTX 3050 6 GB), i.e. <1 GPU-hour — well inside the free quota. **No payment needed, nothing paid.**

Colab free (fallback): T4, GPU not guaranteed, no published quota, runs stop soon after you stop interacting. Kaggle first.

## Files

| File | What it is |
|---|---|
| `wm811k-lot-disjoint-cnn.ipynb` | **Kaggle notebook — use this first.** GPU T4 x2, dataset attached. |
| `wm811k-lot-disjoint-cnn-colab.ipynb` | Colab fallback (T4), downloads the dataset from Kaggle. |
| `train_cnn_kaggle.py` | Same training code as a standalone script (Kaggle script kernel / home rig). |
| `kernel-metadata.json` | Kaggle kernel metadata template — replace `<KAGGLE_USERNAME>` with Min's Kaggle username. |
| `build_notebooks.py` | Generator that built the two notebooks (nbformat). Re-run to rebuild. |
| `.venv-kaggle/` | Isolated venv used to build/validate the notebooks (kaggle CLI 2.2.5, kagglehub, nbformat). Not part of the run. |

## Training code — what is in the notebook

Adapted from `../train_cnn_lot_disjoint.py`, with the fixes proven 7 Dec 2026 on this VM:
- **Plain `pd.read_pickle`** (FabEye method, pandas >= 2.0) — NOT the restricted unpickler in `train_cnn_lot_disjoint.py`, which took 41 min and was killed. Plain load took ~57 s on the full file.
- **`_scalar()` unwrapping** for `failureType` / `lotName` (1×1 ndarrays; empty arrays = unlabelled). Raw `value_counts` on those columns hangs — never do it.
- **`none` → `None`** label mapping.
- **DataLoader with on-the-fly one-hot** — do NOT materialise all 172,950 × 64×64×3 float32 tensors (8.5 GB).
- 4-block CNN, 64×64, 3-channel one-hot, class-weighted loss, Adam 1e-3, batch 128, lot-disjoint 70/15/15 by lot (GroupShuffleSplit, best of 20 seeds by rare-class balance, no lot in two splits).
- `SMOKE_TEST = True` by default: ~5,000 wafers (whole lots), 2 epochs — run this FIRST. If it passes, set `SMOKE_TEST = False` and Run All again for the full run (172,950 labelled wafers, 10 epochs).
- Outputs (to `/kaggle/working` on Kaggle, `/content` on Colab): `cnn_lot_disjoint_summary.md`, `cnn_lot_disjoint_per_class.csv`, `cnn_lot_disjoint.pt`.
- Comparison (cited, not ours): FabEye CNN lot-disjoint macro-F1 0.858, accuracy 0.965 — https://github.com/anson10/FabEye

## Run it on Kaggle — exact steps (Min, 3 clicks + upload)

1. Go to https://www.kaggle.com/code — **New Notebook > Upload** this file: `wm811k-lot-disjoint-cnn.ipynb` (or use the CLI below, with your Kaggle username in `kernel-metadata.json`).
2. **Settings (right panel) > Accelerator > GPU T4 x2.** Check it says T4 x2, not CPU.
3. **Add Data (right panel) > Datasets > search `wm811k-wafer-map` > Add** (`qingyi/wm811k-wafer-map`, 2.1 GB, CC0). It mounts read-only at `/kaggle/input/wm811k-wafer-map/LSWMD.pkl`.
4. **Save & Run All** (top right). You can close the tab — it runs in the background, up to 12 h, and uses <1 h of the ~30 h weekly quota.
5. Smoke test first: the notebook ships with `SMOKE_TEST = True` (~5,000 wafers, 2 epochs). Check the log shows a lot-disjoint split and a test accuracy / macro-F1. Then set `SMOKE_TEST = False`, Save & Run All again for the full run.
6. When it finishes: open the notebook's **Output** tab, download `cnn_lot_disjoint_summary.md` and `cnn_lot_disjoint_per_class.csv`, and send them back here — those are the measured numbers to record.

CLI alternative (same notebook, from a machine with the Kaggle CLI):
```bash
# in kernel-metadata.json, replace <KAGGLE_USERNAME> with your Kaggle username
# title must equal the slug: wm811k-lot-disjoint-cnn
kaggle kernels push -p . --accelerator NvidiaTeslaT4
kaggle kernels status <KAGGLE_USERNAME>/wm811k-lot-disjoint-cnn
kaggle kernels output <KAGGLE_USERNAME>/wm811k-lot-disjoint-cnn -p ./output/
```

## Run it on Colab — fallback only

1. Upload `wm811k-lot-disjoint-cnn-colab.ipynb` to Google Colab.
2. **Runtime > Change runtime type > T4 GPU.**
3. Kaggle auth: click the key icon (Secrets, left panel) and add `KAGGLE_USERNAME` and `KAGGLE_KEY` from https://www.kaggle.com/settings/api (or upload `kaggle.json`).
4. Run All — the download cell fetches `qingyi/wm811k-wafer-map` (2.1 GB) to `/content/data`, then the same smoke-then-full flow as above. Outputs land in `/content`.

## Push attempt from this VM — FAILED, no kernel created (7 Dec 2026)

Attempted via the official Kaggle CLI 2.2.5 (`kaggle kernels push -p gpu --no-run`) using the registered `custom.kaggle` YieldOp API token. It failed **before any push**, at authentication:
- `KaggleApi.authenticate()` calls token introspection (`security.OAuthService/IntrospectToken`), which puts the token in the JSON request body. The Muse credential surrogate (`hsurr:…`) is not swapped inside a JSON body, so Kaggle returned 400/404 for the introspection and the CLI reported "Authentication required to call the Kaggle API" (exit 1).
- **Username resolved 7 Dec 2026 (second attempt):** Min's Kaggle username is verified as **`minthunaung`** — his login email is minthunaung@gmail.com, and the public profile page https://www.kaggle.com/minthunaung returns title "min thu naung | Kaggle" (a nonexistent username returns the generic "Kaggle: Your Home for Data Science" title). `kernel-metadata.json` now has id `minthunaung/wm811k-lot-disjoint-cnn`. The username is no longer a blocker.
- **Re-attempt with the verified username failed identically** (same "Authentication required" error, same introspection cause). A direct REST push was also checked: there is no `POST /api/v1/kernels/push` route on www.kaggle.com (404, same as a nonsense route) — kernel push only exists via the kagglesdk RPC on api.kaggle.com, which needs the token in the JSON body. The `~/.kaggle/access_token` surrogate file used for the attempt has been deleted.
- The connector doc (`~/workspace/custom-connectors/custom.kaggle/CONNECTOR.md`) already states kernel operations are untested — this confirms it: only `view` and `download` are verified for `custom.kaggle`.
- **What unblocks a push from here:** either (a) Min supplies a way to authenticate the CLI that does not rely on body introspection (e.g. legacy `kaggle.json` username+key via the secure flow — the old API-key auth uses Basic auth in the header, which the surrogate mechanism can swap), or (b) Min uploads/runs the notebook in the Kaggle web UI himself (3 steps above, no CLI needed). Log in to Kaggle with minthunaung@gmail.com, upload `wm811k-lot-disjoint-cnn.ipynb`, Settings > Accelerator > GPU T4 x2, Add Data > `qingyi/wm811k-wafer-map`, Save & Run All (smoke test first, then flip `SMOKE_TEST = False` for the full run).

No money was spent, no account was created, nothing was posted or shared externally.
