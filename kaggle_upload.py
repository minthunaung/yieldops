#!/usr/bin/env python3
"""Upload YieldOps trained models to Kaggle as a public dataset.

Flow (Kaggle API v1, same bearer credential as the verified view/download
helper in ~/workspace/custom-connectors/custom.kaggle/bin/kaggle.py):
  1. POST /api/v1/datasets/upload/file/{size}/{mtime}  -> {token, createUrl}
  2. PUT createUrl (signed, no auth) with the file bytes (via curl, streams)
  3. POST /api/v1/datasets/create/new with the file tokens
     (or /api/v1/datasets/create/version/{owner}/{slug} if it already exists)

Run:  python3 kaggle_upload_models.py [--dry-run]
State (upload tokens) is kept in kaggle_upload_state.json next to this script
so a re-run skips files already uploaded. Tokens are never printed.

Min approved this run at 08:27 JST 8 Dec 2026, including running upload code despite the execution-risk flag.
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request

BASE = "https://www.kaggle.com"
OWNER = "minthunaung"
SLUG = "yieldops-models"
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
STATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "kaggle_upload_state.json")

FILES = [
    ("cnn_lot_disjoint.pt", "4-block CNN, WM-811K lot-disjoint, test acc 0.924 / macro-F1 0.740"),
    ("cnn_lot_disjoint_per_class.csv", "CNN per-class precision/recall/F1, full lot-disjoint test n=25,518"),
    ("cnn_lot_disjoint_summary.md", "CNN run details: smoke + full 10-epoch run on Kaggle 2x T4"),
    ("mixedwm38_rf.joblib", "RandomForest 150 trees, MixedWM38 multi-label, macro-F1 0.894"),
    ("mixedwm38_rf.txt", "MixedWM38 RF: features, split, load line"),
    ("ai4i_rf.joblib", "RandomForest 300 trees, AI4I any-failure, fail-F1 0.621"),
    ("ai4i_rf.txt", "AI4I RF: features, split, load line"),
    ("cmapss_rf_rul.joblib", "RandomForest regressor 200 trees, C-MAPSS RUL, MAE 29.39"),
    ("cmapss_rf_rul.txt", "C-MAPSS RUL RF: features, split, load line"),
    ("cmapss_rf_imminent.joblib", "RandomForest 200 trees, C-MAPSS imminent failure, F1 0.873"),
    ("cmapss_rf_imminent.txt", "C-MAPSS imminent RF: features, split, load line"),
    ("wm811k_rf.joblib", "RandomForest 200 trees, WM-811K lot-disjoint, macro-F1 0.420"),
    ("wm811k_rf.txt", "WM-811K RF: features, split, load line"),
    ("wm811k_rf.joblib", "RandomForest 300 trees, WM-811K lot-disjoint, macro-F1 0.545"),
    ("wm811k_rf.txt", "WM-811K RF: features, split, load line"),
    ("rf_summary.md", "RF run details: radial/angular features, per-class F1"),
    ("rf_per_class.csv", "RF per-class precision/recall/F1, lot-disjoint test n=3,259"),
    ("mixedwm38_thresholds.json", "MixedWM38 per-label thresholds, tuned on validation only"),
    ("mixedwm38_threshold_summary.md", "MixedWM38 threshold tuning details, macro-F1 0.900"),
    ("README.md", "Dataset README: models, metrics, benchmarks, load instructions, safety, licence"),
]

DESCRIPTION = (
    "Trained models for the YieldOps public-data yield workflow: classify yield "
    "loss as Test / Product / Technology, then improve. CNN (WM-811K, lot-disjoint, "
    "test accuracy 0.924 / macro-F1 0.740) plus WM-811K RF (macro-F1 0.545) and MixedWM38 tuned thresholds (macro-F1 0.900), plus RandomForest baselines for WM-811K, "
    "MixedWM38 (macro-F1 0.894), AI4I tool-fault (fail-F1 0.621) and NASA C-MAPSS "
    "RUL (MAE 29.39). All trained only on public data; no company data. "
    "Code that trains these models is on GitHub; this dataset holds the model "
    "files. Benchmarks cited, not ours: FabEye CNN 0.858, Wang et al. MixedWM38 "
    "93.20%, VCDiag AES top-1 0.869 / top-3 0.970."
)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused, verify the endpoint")


def authed_request(url, data=None, method=None, content_type="application/json"):
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", content_type)
    add_surrogate_to_request(req, "custom.kaggle",
                             allowed_hosts=["www.kaggle.com", "kaggle.com"])
    return req


def api_json(method, path, payload=None, timeout=120):
    data = json.dumps(payload).encode() if payload is not None else None
    req = authed_request(BASE + path, data=data, method=method)
    try:
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=timeout) as r:
            body = r.read()
            return r.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:2000].decode(errors="replace")


def dataset_exists():
    status, body = api_json("GET", f"/api/v1/datasets/view/{OWNER}/{SLUG}")
    print(f"view {OWNER}/{SLUG}: status={status}", flush=True)
    if status == 200:
        print(f"  exists: id={body.get('id')} title={body.get('title')!r} "
              f"files={len(body.get('files', []))}", flush=True)
        return True
    print(f"  body={str(body)[:500]}", flush=True)
    return False


def upload_file(name, dry_run=False):
    path = os.path.join(RESULTS, name)
    size = os.path.getsize(path)
    mtime = int(os.path.getmtime(path))
    print(f"upload {name} ({size} bytes)...", flush=True)
    if dry_run:
        return "DRYRUN-TOKEN"
    # Current Blob API (ApiStartBlobUploadRequest, POST /api/v1/blobs/upload).
    # The deprecated /datasets/upload/file endpoint ignored the JSON fileName
    # and stored every blob as "filename.ext", which made create/new fail
    # with "Path must be non-null". The blob API takes the name explicitly.
    status, body = api_json(
        "POST", "/api/v1/blobs/upload",
        {"type": "DATASET", "name": name, "contentLength": size,
         "lastModifiedEpochSeconds": mtime}, timeout=120)
    if status != 200 or not isinstance(body, dict) or "token" not in body:
        raise RuntimeError(f"upload/file failed for {name}: status={status} body={str(body)[:500]}")
    create_url = body.get("createUrl") or body.get("create_url")
    token = body["token"]
    if not create_url:
        raise RuntimeError(f"upload/file returned no createUrl for {name}: {str(body)[:300]}")
    # PUT the bytes to the signed URL (no auth). curl streams from disk.
    # Google resumable-upload sessions REQUIRE a Content-Range header;
    # without it the PUT hangs indefinitely (observed: 962 KB file stalled
    # >2 min, status query also timed out; with the header a 4 KB file
    # uploaded in <1 s, HTTP 200).
    t0 = time.time()
    cp = subprocess.run(
        ["curl", "-sS", "-X", "PUT",
         "-H", f"Content-Range: bytes 0-{size - 1}/{size}",
         "--upload-file", path, create_url],
        capture_output=True, text=True, timeout=3600)
    if cp.returncode != 0:
        raise RuntimeError(f"PUT failed for {name}: rc={cp.returncode} err={cp.stderr[:500]}")
    print(f"  done in {time.time() - t0:.0f}s", flush=True)
    return token


def main():
    dry_run = "--dry-run" in sys.argv
    state = {}
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH) as f:
            state = json.load(f)
    tokens = state.get("tokens", {})

    exists = dataset_exists()
    if dry_run:
        print("dry-run: stopping after view check", flush=True)
        return 0

    for name, desc in FILES:
        if name in tokens:
            print(f"skip {name} (already uploaded, token on file)", flush=True)
            continue
        tokens[name] = upload_file(name)
        state["tokens"] = tokens
        with open(STATE_PATH, "w") as f:
            json.dump(state, f)

    files_payload = [{"token": tokens[name], "description": desc}
                     for name, desc in FILES]
    if exists:
        payload = {"versionNotes": "WM-811K RF (macro-F1 0.545) + MixedWM38 tuned thresholds (macro-F1 0.900); CNN with augmentation still running",
                   "files": files_payload,
                   "description": DESCRIPTION}
        status, body = api_json(
            "POST", f"/api/v1/datasets/create/version/{OWNER}/{SLUG}",
            payload, timeout=300)
        action = "create/version"
    else:
        payload = {"ownerSlug": OWNER, "slug": SLUG,
                   "title": "YieldOps trained models — WM-811K CNN + RF",
                   "licenseName": "CC-BY-4.0", "isPrivate": False,
                   "subtitle": "Trained models for the YieldOps public-data yield workflow",
                   "description": DESCRIPTION,
                   "files": files_payload, "categoryIds": []}
        status, body = api_json("POST", "/api/v1/datasets/create/new",
                                payload, timeout=300)
        action = "create/new"
    print(f"{action}: status={status} body={json.dumps(body)[:1000]}", flush=True)
    if status != 200:
        print("CREATE FAILED — tokens saved in kaggle_upload_state.json for retry", flush=True)
        return 1
    if body.get("error"):
        print(f"CREATE ERROR: {body.get('error')}", flush=True)
        return 1
    ref = body.get("ref") or f"{OWNER}/{SLUG}"
    url = body.get("url") or f"https://www.kaggle.com/datasets/{OWNER}/{SLUG}"
    print(f"CREATED ref={ref} url={url} status={body.get('status')}", flush=True)

    # Verify: view the dataset and list files
    for attempt in range(6):
        time.sleep(15)
        status, body = api_json("GET", f"/api/v1/datasets/view/{OWNER}/{SLUG}")
        if status == 200:
            files = body.get("files", [])
            print(f"VERIFY view status=200 totalBytes={body.get('totalBytes')} "
                  f"files={len(files)}", flush=True)
            for f in files:
                print(f"  {f.get('name')} {f.get('totalBytes')} bytes", flush=True)
            names = {f.get("name") for f in files}
            missing = [n for n, _ in FILES if n not in names]
            if missing:
                print(f"VERIFY MISSING: {missing}", flush=True)
                return 1
            print(f"VERIFY OK: all {len(FILES)} files present. "
                  f"URL: https://www.kaggle.com/datasets/{OWNER}/{SLUG}", flush=True)
            return 0
        print(f"verify attempt {attempt}: status={status}", flush=True)
    print("VERIFY FAILED: dataset view did not return 200", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
