"""VCDiag Path A full-run driver (own driver; repo stages via patched repo code).

Stages:
  1. raw -> rough        (repo b_data_process_ml_env.utils.process)
  2. rough -> summarized (repo, SummaryTransformer mean/min/max/std + 5 quantiles)
  3. package             (OWN streaming packager -- the repo's package_data()
                          pd.concat()s the whole train set (~17k x 14.5k float64,
                          ~2 GB) in RAM, which this 7.7 GiB VM cannot hold;
                          the streaming version writes identical final_data
                          CSVs folder-by-folder, same columns/index/labels)

Repo patches applied beforehand (documented in results/vcdiag_path_a_summary.md):
  - data_process.py: dropped stray `split_mode` arg (7 args -> 6-param fn)
  - process.py: delim_whitespace=True -> sep=r'\\s+' (removed in pandas 3.x)

Usage:
  .venv-vcdiag/bin/python vcdiag_path_a_run.py [--skip-raw] [--skip-rough]
      [--skip-package] [--njobs 2]
Logs to stdout AND results/vcdiag_path_a_run.log (timestamps).
Resume: re-run with --skip-raw / --skip-rough for stages already complete.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "vcdiag-reference", "code"))

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "vcdiag-reference", "data")
LOG = os.path.join(BASE, "results", "vcdiag_path_a_run.log")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def stream_package():
    """Streaming equivalent of repo package_data(): same final_data CSVs,
    written folder-by-folder (no whole-set concat)."""
    import pandas as pd
    from natsort import natsorted
    from b_data_process_ml_env.utils.hdf_store import read_hdf_wideDf

    processed = os.path.join(DATA, "processed_summarized_data")
    final_train = os.path.join(DATA, "final_data", "train")
    final_test = os.path.join(DATA, "final_data", "test")
    os.makedirs(final_train, exist_ok=True)
    os.makedirs(final_test, exist_ok=True)

    folders = sorted(f for f in os.listdir(processed)
                     if os.path.isdir(os.path.join(processed, f)))
    log(f"packaging {len(folders)} processed folders")
    test_folders = [f for f in folders if "T" in f]
    train_folders = [f for f in folders if "T" not in f]
    log(f"train folders={len(train_folders)} test folders={len(test_folders)}")

    # Pass 1: global column union (cheap -- read only the colsTabNum index)
    all_cols = set()
    usable = {}
    for folder in folders:
        h5 = os.path.join(processed, folder, f"{folder}_processed.h5")
        lab = os.path.join(processed, folder, "labels.txt")
        if not (os.path.exists(h5) and os.path.exists(lab)):
            log(f"  SKIP {folder}: missing h5/labels")
            continue
        try:
            store = pd.HDFStore(h5, mode="r")
            try:
                cols = store.select("colsTabNum").index.tolist()
            except KeyError:
                cols = store.select("data").columns.tolist()
            store.close()
        except Exception as e:  # noqa: BLE001
            log(f"  SKIP {folder}: cannot read h5 header: {e}")
            continue
        usable[folder] = cols
        all_cols.update(cols)
    global_cols = natsorted(all_cols)
    log(f"global columns: {len(global_cols)} "
        f"(per-folder range {min(len(v) for v in usable.values())}"
        f"-{max(len(v) for v in usable.values())})")

    # Pass 2: append folder-by-folder, identical layout to repo package_data
    for split, split_folders, outdir in (
            ("train", train_folders, final_train),
            ("test", test_folders, final_test)):
        data_csv = os.path.join(outdir, "data.csv")
        label_csv = os.path.join(outdir, "label.csv")
        for p in (data_csv, label_csv):
            if os.path.exists(p):
                os.remove(p)
        rows = 0
        first = True
        for folder in split_folders:
            if folder not in usable:
                continue
            h5 = os.path.join(processed, folder, f"{folder}_processed.h5")
            lab = os.path.join(processed, folder, "labels.txt")
            df = read_hdf_wideDf(h5)
            df = df.reindex(columns=global_cols)
            labels = pd.read_csv(lab, header=None)
            if len(labels) != len(df):
                log(f"  WARN {folder}: labels={len(labels)} rows={len(df)}")
            df.to_csv(data_csv, mode="a", header=first, index=True)
            labels.to_csv(label_csv, mode="a", header=False, index=True)
            first = False
            rows += len(df)
        log(f"{split}: wrote {rows} rows -> {data_csv} "
            f"({os.path.getsize(data_csv) / 1e6:.0f} MB), "
            f"{label_csv} ({os.path.getsize(label_csv) / 1e3:.0f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-raw", action="store_true")
    ap.add_argument("--skip-rough", action="store_true")
    ap.add_argument("--skip-package", action="store_true")
    ap.add_argument("--njobs", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    t_start = time.time()
    log(f"VCDiag Path A full run started njobs={args.njobs} "
        f"skip_raw={args.skip_raw} skip_rough={args.skip_rough} "
        f"skip_package={args.skip_package}")

    from b_data_process_ml_env.data_process import DataProcess
    with open(os.path.join(BASE, "vcdiag-reference", "code",
                           "configs", "opentitan.json")) as f:
        config = json.load(f)

    dp = DataProcess(data_storage_path=DATA,
                     data_process_config=config["data_process"],
                     njobs=args.njobs)
    log(f"raw folders: {len(dp.raw_folders_list) if hasattr(dp, 'raw_folders_list') else 'n/a'} "
        f"(counted in process_raw_data)")
    if not args.skip_raw:
        # setup wipes rough/processed/final: only safe when (re)doing raw.
        dp.setup_storage_directories()
        log("storage directories (re)created; raw_data kept")
    if not args.skip_raw:
        t0 = time.time()
        dp.process_raw_data()
        log(f"STAGE raw->rough done in {(time.time() - t0) / 60:.1f} min")
    if not args.skip_rough:
        # process_rough_data needs raw_folders_list from process_raw_data;
        # rebuild it when resuming.
        if args.skip_raw:
            dp.raw_folders_list = [
                f for f in os.listdir(dp.raw_data_path)
                if os.path.isdir(os.path.join(dp.raw_data_path, f))
                and not f.startswith(".")]
            dp.raw_folders_list = [
                f for f in dp.raw_folders_list
                if f not in dp.ignore_files_list]
        t0 = time.time()
        dp.process_rough_data()
        log(f"STAGE rough->summarized done in {(time.time() - t0) / 60:.1f} min")
    if not args.skip_package:
        t0 = time.time()
        stream_package()
        log(f"STAGE package done in {(time.time() - t0) / 60:.1f} min")

    log(f"VCDiag Path A full run finished in "
        f"{(time.time() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
