#!/usr/bin/env python3
"""Re-download the public data used by demo.py (already downloaded in this
folder; run again only if you deleted data/).

Sources:
- WM-811K sample: 10 shards of khaubeil/wm811k-demo-data (Hugging Face),
  precomputed per-wafer analysis derived from WM-811K (Wu, Jang & Chen,
  IEEE Trans. Semicond. Manuf. 28(1), 2015; Kaggle qingyi/wm811k-wafer-map).
  No licence is stated on that mirror — research use with attribution.
  The full Kaggle file is 2.1 GB; these 10 shards (~6 MB) are the 1-hour
  timebox sample. To use the full dataset instead, download it from Kaggle
  and adapt load_wm811k_sample() — the feature schema is the same idea
  (radial/angular/global features per wafer).
- SECOM: UCI Machine Learning Repository, CC BY 4.0,
  https://archive.ics.uci.edu/dataset/179/secom , DOI 10.24432/C54305.
- MixedWM38: HF mirror oliversinn/waferguard-dataset (CC-BY-4.0 claimed
  by the re-uploader, not the original author); original repo
  https://github.com/Junliangwangdhu/WaferMap (no licence file),
  Wang et al. 2020, doi:10.1109/TSM.2020.3020985.
- OpenTitan RTL: lowRISC/opentitan on GitHub, Apache 2.0 — 14 top-level
  RTL files fetched from raw.githubusercontent (see demo_extended.py).
- PHM 2018: challenge PDF only. The DATA is not downloadable in scope:
  Google Drive id 15Jx9Scq9FqpIGn8jbAQB_lcHSXvIoPzb returns a virus-scan
  warning, drive.usercontent returns "Quota exceeded", the scoring site
  is unreachable, and the PDF requires email registration.
- WM-400K: NOT used — Kaggle zip uncompresses to 3.5 GB of .pt tensors.
"""
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent

FILES = [
    ("https://huggingface.co/datasets/khaubeil/wm811k-demo-data/resolve/main/analysis/shard-%d.json.gz" % i,
     BASE / "data" / "wm811k-shards" / f"shard-{i}.json.gz")
    for i in range(10)
] + [
    ("https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom.data",
     BASE / "data" / "secom" / "secom.data"),
    ("https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom_labels.data",
     BASE / "data" / "secom" / "secom_labels.txt"),
    ("https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom.names",
     BASE / "data" / "secom" / "secom.names"),
    ("https://huggingface.co/datasets/oliversinn/waferguard-dataset/resolve/main/data/train-00000-of-00002.parquet",
     BASE / "data" / "mixedwm38" / "train-00000.parquet"),
    ("https://huggingface.co/datasets/oliversinn/waferguard-dataset/resolve/main/data/train-00001-of-00002.parquet",
     BASE / "data" / "mixedwm38" / "train-00001.parquet"),
    ("https://phmsociety.org/wp-content/uploads/2018/05/PHM-Data-Challenge-2018-vFinal-v2_0.pdf",
     BASE / "data" / "phm2018" / "PHM-Data-Challenge-2018.pdf"),
]

OPENTITAN = [
    ("aes", "hw/ip/aes/rtl/aes.sv"),
    ("uart", "hw/ip/uart/rtl/uart.sv"),
    ("spi_host", "hw/ip/spi_host/rtl/spi_host.sv"),
    ("i2c", "hw/ip/i2c/rtl/i2c.sv"),
    ("rv_timer", "hw/ip/rv_timer/rtl/rv_timer.sv"),
    ("otbn", "hw/ip/otbn/rtl/otbn.sv"),
    ("dma", "hw/ip/dma/rtl/dma.sv"),
    ("hmac", "hw/ip/hmac/rtl/hmac.sv"),
    ("kmac", "hw/ip/kmac/rtl/kmac.sv"),
    ("entropy_src", "hw/ip/entropy_src/rtl/entropy_src.sv"),
    ("csrng", "hw/ip/csrng/rtl/csrng.sv"),
    ("rom_ctrl", "hw/ip/rom_ctrl/rtl/rom_ctrl.sv"),
    ("sram_ctrl", "hw/ip/sram_ctrl/rtl/sram_ctrl.sv"),
    ("lc_ctrl", "hw/ip/lc_ctrl/rtl/lc_ctrl.sv"),
]
FILES += [
    (f"https://raw.githubusercontent.com/lowRISC/opentitan/master/{path}",
     BASE / "data" / "opentitan" / f"{name}.sv")
    for name, path in OPENTITAN
]

for url, dest in FILES:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", url, "->", dest)
    urllib.request.urlretrieve(url, dest)
print("done.")
