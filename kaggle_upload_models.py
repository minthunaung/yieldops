#!/usr/bin/env python3
"""Upload YieldOps trained models to Kaggle as a public dataset.

Flow:
  1. POST /api/v1/blobs/upload  -> {token, createUrl}
  2. PUT createUrl (signed, no auth) with the file bytes (via curl, streams)
  3. POST /api/v1/datasets/create/version/{owner}/{slug}

Run:  python3 kaggle_upload_models.py [--dry-run]
State (upload tokens) is kept in kaggle_upload_state.json next to this script
so a re-run skips files already uploaded. Tokens are never printed.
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
    ("cnn_lot_disjoint.pt", "5-block CNN, WM-811K lot-disjoint, test acc 98.3% / macro-F1 0.906"),
    ("cnn_lot_disjoint_per_class.csv", "CNN per-class precision/recall/F1, full lot-disjoint test n=25,518"),
    ("cnn_lot_disjoint_summary.md", "CNN run details: 5-block model, Kaggle free Tesla T4"),
    ("mixedwm38_rf.joblib", "RandomForest, MixedWM38 multi-label wafer patterns"),
    ("mixedwm38_rf.txt", "MixedWM38 RF: features, split, load line"),
    ("mixedwm38_threshold_summary.md", "MixedWM38 tuned thresholds: subset acc 61.9%, Hamming 93.2%, macro-F1 0.900"),
    ("mixedwm38_thresholds.json", "MixedWM38 tuned per-label thresholds"),
    ("ai4i_rf.joblib", "RandomForest 300 trees, AI4I any-failure, fail-F1 0.621"),
    ("ai4i_rf.txt", "AI4I RF: features, split, load line"),
    ("cmapss_rf_rul.joblib", "RandomForest regressor 200 trees, C-MAPSS RUL, MAE 29.39"),
    ("cmapss_rf_rul.txt", "C-MAPSS RUL RF: features, split, load line"),
    ("cmapss_rf_imminent.joblib", "RandomForest 200 trees, C-MAPSS imminent failure, F1 0.873"),
    ("cmapss_rf_imminent.txt", "C-MAPSS imminent RF: features, split, load line"),
    ("wm811k_rf.joblib", "WM-811K RandomForest, test acc 93.3% / macro-F1 0.545"),
    ("wm811k_rf.txt", "WM-811K RF: features, split, load line"),
    ("rf_per_class.csv", "RF per-class precision/recall/F1, lot-disjoint subset n=3,259"),
    ("rf_summary.md", "RF run details: radial/angular features, lot-disjoint subset"),
    ("README.md", "Dataset README: models, metrics, benchmarks, load instructions, licence"),
]

DESCRIPTION = (
    "Trained models for the YieldOps public-data yield workflow: classify yield "
    "loss as Test / Product / Technology, then improve. CNN (WM-811K, lot-disjoint, "
    "test accuracy 98.3% / macro-F1 0.906, n=25,518) plus WM-811K RandomForest "
    "(93.3% / 0.545) and MixedWM38 tuned thresholds (subset accuracy 61.9%, "
    "Hamming 93.2%, macro-F1 0.900), plus RandomForest baselines for AI4I tool-fault "
    "(fail-F1 0.621, ROC-AUC 0.957) and NASA C-MAPSS RUL (MAE 29.39, imminent-failure "
    "F1 0.873). All trained only on public data; no company data. "
    "Code: https://github.com/minthunaung/yieldops. "
    "Benchmarks cited, not ours: FabEye CNN 96.5% / 0.858, Wang et al. MixedWM38 93.20%."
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
        payload = {"versionNotes": "Shorter description with current model scores; same 18 files",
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

    # Verify: list files (the view endpoint returns an empty files array)
    # and check the description + version on the view endpoint.
    for attempt in range(6):
        time.sleep(15)
        status, body = api_json("GET", f"/api/v1/datasets/list/{OWNER}/{SLUG}")
        if status == 200 and isinstance(body, dict):
            live = {f.get("name") for f in body.get("datasetFiles", [])}
            print(f"VERIFY list status=200 files={len(live)}", flush=True)
            missing = [n for n, _ in FILES if n not in live]
            if missing:
                print(f"VERIFY MISSING: {missing}", flush=True)
                return 1
            vstatus, vbody = api_json("GET", f"/api/v1/datasets/view/{OWNER}/{SLUG}")
            if vstatus == 200:
                print(f"VERIFY view status=200 version={vbody.get('currentVersionNumber')} "
                      f"totalBytes={vbody.get('totalBytes')}", flush=True)
                if vbody.get("description") != DESCRIPTION:
                    print("VERIFY FAILED: live description does not match", flush=True)
                    return 1
                print(f"VERIFY OK: all {len(FILES)} files present, description matches. "
                      f"URL: https://www.kaggle.com/datasets/{OWNER}/{SLUG}", flush=True)
                return 0
        print(f"verify attempt {attempt}: status={status}", flush=True)
    print("VERIFY FAILED: dataset did not verify", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
