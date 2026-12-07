# AIML yield-loss workflow — EXTENDED public-data demo

Whole pipeline, one public dataset per stage. Everything below was measured by running demo_extended.py; nothing was invented. WM-811K + SECOM arms re-run from demo.py.

## Measured results (extended run)

| Stage | Dataset | n (train / test) | Split | Result |
|---|---|---|---|---|
| Detect | WM-811K sample | 680 / 170 | stratified random 80/20 | accuracy 0.941, macro-F1 0.579 |
| Diagnose (mixed patterns) | MixedWM38 (HF mirror) | 30412 / 7603 | stratified by combo 80/20 | subset-acc 0.620 (baseline 0.026), Hamming 0.931, macro-F1 0.894 (baseline 0.000) |
| Diagnose (sensors) | SECOM, UCI CC BY 4.0 | 1253 / 314 | chronological 80/20 | accuracy 0.946, fail-F1 0.000, ROC-AUC 0.606 |
| Diagnose (pre-silicon) | OpenTitan RTL, Apache 2.0 | 14 modules, 28 hand-written queries | TF-IDF retrieval | top-1 0.750, top-3 0.893 |
| Diagnose (tool) | PHM 2018 ion mill | — | — | BLOCKED: Drive quota exceeded + registration required (see below) |
| Classify | Test / Product / Technology | 23 defect wafers in WM test | rule layer | NO ACCURACY — derived hypotheses only: {'Test': 3, 'Review': 17, 'Product': 1, 'Technology': 2} |
| Prove+gate | audit log | 7801 decisions this run | — | 100% logged to CSVs |
| Fix+improve | SECOM drift (PSI) | 440 sensors | train vs test | max PSI 3.623, 350 features >0.10, 211 >0.25 |

### MixedWM38 per-label F1 (test set)

| Label | F1 |
|---|---|
| Center | 0.921 |
| Donut | 0.918 |
| Edge-Loc | 0.868 |
| Edge-Ring | 0.942 |
| Loc | 0.904 |
| Near-full | 0.967 |
| Random | 0.783 |
| Scratch | 0.849 |

### OpenTitan retrieval (hand-written queries — NOT a benchmark)

- "AES encryption produces the wrong ciphertext for a known key" → target aes, rank 1 (top-1: aes)
- "AES key expansion fails and the cipher never starts" → target aes, rank 1 (top-1: aes)
- "UART serial transmit is stuck and no bytes leave the chip" → target uart, rank 1 (top-1: uart)
- "UART receiver drops incoming bytes at high baud rate" → target uart, rank 1 (top-1: uart)
- "SPI master clock does not toggle and the flash read fails" → target spi_host, rank 1 (top-1: spi_host)
- "SPI host command queue stalls waiting for the flash device" → target spi_host, rank 1 (top-1: spi_host)
- "I2C bus is stuck low and the sensor never acknowledges" → target i2c, rank 1 (top-1: i2c)
- "I2C controller cannot complete a read transaction" → target i2c, rank 1 (top-1: i2c)
- "Timer interrupt never fires and the watchdog times out" → target rv_timer, rank 11 (top-1: entropy_src)
- "Real-time timer counter stops advancing after reset" → target rv_timer, rank 11 (top-1: rom_ctrl)
- "DMA transfer stalls and the memory copy never completes" → target dma, rank 1 (top-1: dma)
- "DMA engine reports the wrong transfer size" → target dma, rank 1 (top-1: dma)
- "Big-number modular multiplication returns the wrong result" → target otbn, rank 2 (top-1: kmac)
- "OTBN secure processor hangs during a signature operation" → target otbn, rank 1 (top-1: otbn)
- "HMAC authentication tag does not match the expected digest" → target hmac, rank 1 (top-1: hmac)
- "SHA-256 hash output is incorrect for the test message" → target hmac, rank 2 (top-1: entropy_src)
- "Keccak hash accelerator produces a wrong digest" → target kmac, rank 2 (top-1: otbn)
- "KMAC keyed hash fails to initialise with the new key" → target kmac, rank 1 (top-1: kmac)
- "Random number generator output fails the health test" → target csrng, rank 9 (top-1: entropy_src)
- "CSRNG entropy source reports a stuck output" → target csrng, rank 1 (top-1: csrng)
- "Entropy source alerts that the noise source has failed" → target entropy_src, rank 2 (top-1: csrng)
- "TRNG entropy health check fails after power-on" → target entropy_src, rank 1 (top-1: entropy_src)
- "Lifecycle controller will not transition out of the test state" → target lc_ctrl, rank 1 (top-1: lc_ctrl)
- "Life-cycle state change is rejected by the controller" → target lc_ctrl, rank 1 (top-1: lc_ctrl)
- "Boot ROM fails to fetch the next stage from flash" → target rom_ctrl, rank 1 (top-1: rom_ctrl)
- "ROM controller reports a checksum error on boot" → target rom_ctrl, rank 1 (top-1: rom_ctrl)
- "SRAM controller reports an ECC error on read" → target sram_ctrl, rank 1 (top-1: sram_ctrl)
- "On-chip SRAM retention fails in sleep mode" → target sram_ctrl, rank 1 (top-1: sram_ctrl)

### SECOM drift — top-5 PSI features

- sensor col 102: PSI 3.623
- sensor col 118: PSI 3.378
- sensor col 370: PSI 3.138
- sensor col 396: PSI 2.820
- sensor col 71: PSI 2.485

## Sources & licences (extended)

- MixedWM38: Wang et al., IEEE Trans. Semicond. Manuf. 2020, doi:10.1109/TSM.2020.3020985; original repo https://github.com/Junliangwangdhu/WaferMap (no licence file). Data used here is the HF mirror https://huggingface.co/datasets/oliversinn/waferguard-dataset (38,015 maps, 52x52, 8-dim labels; CC-BY-4.0 claimed by the re-uploader, NOT the original author). Label order C2–C9 alphabetical, verified against spatial statistics (see script docstring). Note: this mirror differs from the paper — 38,015 rows, not 38,000; two single-only patterns have n=149 (Near-full) and n=866 (Scratch) instead of 1,000.
- OpenTitan: https://github.com/lowRISC/opentitan, Apache 2.0; 14 top-level RTL files fetched from raw.githubusercontent. TitanBench HF dataset is gated (acknowledgement form) and was not downloaded; VCDiag (>94% top-3, arXiv:2506.03590) is cited, not reproduced — running it needs a full simulation flow.
- PHM 2018: challenge PDF in data/phm2018/; data at Google Drive id 15Jx9Scq9FqpIGn8jbAQB_lcHSXvIoPzb. Download blocked: direct link returns a virus-scan warning page, drive.usercontent returns 'Quota exceeded', scoring site http://70.32.24.178:8080 unreachable, PDF requires email registration with the organisers. No licence/terms verified.
- WM-400K: NOT used. Kaggle zip downloads anonymously (230 MB) but uncompresses to 3.5 GB of PyTorch .pt tensors (needs torch); licence unverified on Kaggle.

## Honest limitations (extended)

- MixedWM38 here is a re-uploader mirror, not the original dataset; its licence claim is the re-uploader's. The maps are partly GAN-generated (per the paper) and carry ~20% scattered fails on top of the pattern, so per-label F1 is a property of this mirror + simple features, not of mixed-pattern recognition in general. Published reference (deformable CNN, original data): 93.20% average accuracy — that is Wang et al.'s result, not ours.
- OpenTitan top-1/top-3 are measured on 28 queries written by us. They prove the retrieval step runs on real public RTL; they are not a triage benchmark and must not be quoted as one.
- PHM 2018 tool-fault stage is unproven in this demo — blocked on access, not on method. SECOM is the only measured tool/process-sensor evidence arm.
- Test/Product/Technology still has no ground truth anywhere public. Hypothesis counts show workflow shape only.
- PSI thresholds 0.10 / 0.25 are common rules of thumb, not calibrated for this process; treat the trigger as demonstrated, not tuned.