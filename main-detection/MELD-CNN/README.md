# MELD-CNN

Binary 1D residual CNN trained on causal multiscale MMD, energy-distance, and lagged-MMD features extracted from all 13 GPVS-Faults channels. The detector takes **130 mask-free channels** (`52` adjacent Gaussian MMD + `39` short energy distance + `39` lagged Gaussian MMD; `226,818` parameters) over `32` consecutive `10 ms` steps (`warmup_seconds: 0.025` skips the `20 ms` virtual-PMU startup hold, giving the first decision at `0.36 s`). Internal validity masks are used strictly for masked standardization and zero-filling and are never fed to the CNN.

## Software & Hardware Environment (MDPI Standard)

- **OS:** Microsoft Windows 11 Pro (`Version 10.0.26300`, `Build 26300`, 64-bit)
- **CPU:** 13th Gen Intel(R) Core(TM) i7-13650HX (`14` physical cores / `20` logical processors, `2.60 GHz` base clock, `23.73 GB` RAM)
- **Execution mode:** 100% CPU (`--device cpu`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, `0 MB` VRAM)
- **Python & packages:** `Python 3.11.9`, `PyTorch 2.14.1+cu126` (CPU, `MKL=True`, `OpenMP=True`), `NumPy 2.4.6`, `SciPy 1.17.1`, `Pandas 3.0.6`, `scikit-learn 1.9.1`, `LightGBM 4.7.0`, `ruptures 1.1.10`, `PyYAML 6.0.3`, `tqdm 4.70.1`, `pytest 9.2.0`

## Training and scenario evaluation

Prepare onsets with `python -m mmd_onset.run`, then run from the repository root:

```sh
# Train MELD-CNN on CPU (130ch default, adj-FD feature dropout preserving clean Lag channels):
python main-detection/MELD-CNN/train.py --device cpu

# Create the shared 68-piece primary scenario suite (or 78-piece supplementary suite with onset_after_3 & pre_existing):
python main-detection/make_scenarios.py --suite primary
python main-detection/make_scenarios.py --suite supplementary --output outputs/scenarios/scenarios_supplementary.csv

# Score saved checkpoints on the generated scenarios:
python main-detection/MELD-CNN/scenarios.py --device cpu
```

`train.py` writes checkpoints, histories, predictions, and `summary.csv` under `outputs/MELD-CNN/` (overridable via `--output-dir`, `--data-dir`, `--onset-dir`, `--device {auto,cpu,cuda}`). Direct component, score-family, and regularization flags:

```sh
python main-detection/MELD-CNN/train.py --components gaussian energy --output-dir outputs/ablation/GE
python main-detection/MELD-CNN/train.py --drop-lag --output-dir outputs/ablation/sym_fd
python main-detection/MELD-CNN/train.py --feature-dropout 0 --output-dir outputs/ablation/no_fd
python main-detection/MELD-CNN/train.py --score-kind simple_diff --output-dir outputs/controls/SimpleDiff
python main-detection/MELD-CNN/train.py --score-kind zero_pattern --output-dir outputs/controls/ZeroPattern
```

`scenarios.py` automatically restores `components`, `score_kind`, and `warmup_seconds` from each saved checkpoint while keeping `time_since_start` anchored at `0.0 s`.

## Component ablation, matched-CNN controls, and baseline suites

```sh
# Full 9-variant MELD-CNN ablation + matched-CNN SimpleDiff & ZeroPattern controls (130ch, 226,818 params):
python main-detection/MELD-CNN/ablation.py --include-controls --device cpu

# Onset / change-point detection baselines:
python -m mmd_onset.baselines

# Additional cross-mode baselines (unified 60-epoch deep-sequence training + shared >=0.36 s / >=3.0 s summaries):
python main-detection/baselines.py --device cpu
```

## Canonical cross-mode & ablation results (100% CPU, 5 seeds `0..4`, 68-piece primary suite)

| Model / Variant (CPU, 5 seeds) | Ch / Params | Orig F1 (`L→M / M→L`) | F1 `≥ 3 s` (`L→M / M→L`) | Healthy FPR (18) | AUROC (`L→M / M→L`) | Early ≤ 2 s Missed | Early Clean Det | Early Confirm Delay `s` (Clean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MELD-CNN` (`G+E+L`, `adj-FD`)** | `130` / `226,818` | **0.9452 / 0.9262** | **0.9452 / 0.9420** | 1.35% / 1.13% | 0.980 / 0.984 | **16.7% / 4.4%** | **83.3% / 84.4%** | **0.55 / 0.38** (0.55 / 0.35) |
| `G+E+L_sym_fd` (drop Lag too) | `130` / `226,818` | 0.9488 / 0.8915 | 0.9495 / 0.9092 | 1.85% / 1.74% | 0.988 / 0.974 | 16.7% / 14.4% | 81.1% / 77.8% | 0.63 / 0.33 (0.63 / 0.33) |
| `G+E+L_no_fd` (no FD) | `130` / `226,818` | 0.9420 / 0.9226 | 0.9424 / 0.9473 | 0.85% / 2.16% | 0.971 / 0.988 | 16.7% / 0.0% | 80.0% / 66.7% | 0.67 / 0.43 (0.67 / 0.34) |
| `G+E` (`−L`) | `91` / `214,338` | 0.8606 / 0.8225 | 0.8654 / 0.8582 | 6.68% / 6.04% | 0.964 / 0.930 | 4.4% / 3.3% | 70.0% / 77.8% | 0.20 / 0.29 (0.19 / 0.25) |
| `G+L` (`−E`) | `91` / `214,338` | **0.9616 / 0.9339** | **0.9616 / 0.9487** | **0.65% / 0.97%** | 0.981 / 0.983 | 20.0% / 1.1% | 80.0% / 90.0% | 0.72 / 0.65 (0.72 / 0.63) |
| `E+L` (`−G`) | `78` / `210,178` | 0.9548 / 0.9207 | 0.9548 / 0.9207 | 1.70% / 0.00% | 0.993 / 0.989 | 16.7% / 12.2% | 83.3% / 87.8% | 1.63 / 1.21 (1.63 / 1.21) |
| `G` (Gaussian MMD only) | `52` / `201,858` | 0.9001 / 0.7725 | 0.9032 / 0.8160 | 4.33% / 10.84% | 0.978 / 0.907 | 15.6% / 15.6% | 74.4% / 64.4% | 0.42 / 0.35 (0.41 / 0.35) |
| `E` (Energy Dist. only) | `39` / `197,698` | 0.6165 / 0.4566 | 0.6612 / 0.5029 | 16.95% / 36.54% | 0.839 / 0.658 | 0.0% / 23.3% | 38.9% / 1.1% | 0.08 / 0.31 (0.07 / 0.05) |
| `L` (Lag MMD only) | `39` / `197,698` | 0.9024 / 0.9680 | 0.9024 / 0.9680 | 4.72% / 0.00% | 0.997 / 0.999 | 16.7% / 11.1% | 83.3% / 88.9% | 1.57 / 1.57 (1.57 / 1.57) |
| **`SimpleDiff` (matched `130ch` CNN)** | **`130` / `226,818`** | 0.9464 / **0.8243** | 0.9464 / 0.8256 | 1.65% / 0.21% | 0.980 / 0.951 | **44.4% / 33.3%** | **55.6% / 63.3%** | 0.39 / 0.14 (0.39 / 0.15) |
| **`ZeroPattern` (zero-fill diagnostic)** | **`130` / `226,818`** | **0.4613 / 0.4514** | 0.4613 / 0.4514 | 9.47% / 9.29% | 0.829 / 0.814 | **82.2% / 85.6%** | **17.8% / 14.4%** | **5.68 / 6.25** (5.68 / 6.25) |
| Hoque (Delta) | `13` / `26,050` | 0.8724 / 0.6040 | 0.8724 / 0.6040 | 0.73% / 32.42% | 0.976 / 0.721 | 51.1% / 36.7% | 48.9% / 63.3% | 1.55 / 1.55 (1.55 / 1.55) |
| Hoque (Raw) | `13` / `26,050` | 0.4106 / 0.4446 | 0.5169 / 0.5409 | 80.77% / 66.53% | 0.771 / 0.746 | 70.0% / 50.0% | 0.0% / 1.1% | 0.07 / 0.07 (— / 0.21) |

- **78-piece supplementary suite (`--suite supplementary`):** `MELD-CNN` reaches `0.27% / 0.06%` Healthy FPR on the `6` pure `F0` crops, `90.0% / 93.3%` detection (`86.7% / 83.3%` clean, `0.41 s / 0.36 s` delay) on `onset_after_3`, and `40.0% / 48.0%` (`1.42 s / 0.69 s`) on `pre_existing` faults.
- **Independent Hoque onsets (CPU):** `MELD-CNN` achieves `0.9570 ± 0.0129 / 0.9332 ± 0.0273` (`Early ≤ 2 s` Detected `82.2% / 98.9%`) vs `SimpleDiff` `0.9428 ± 0.0127 / 0.8498 ± 0.0183` (`58.9% / 66.7%`).
- **Additional cross-mode baselines (CPU, shared `≥ 0.36 s` / `≥ 3.0 s`):** `MELD_LogReg` `0.902 / 0.915` (`≥3s: 0.902 / 0.953`, vs Standalone `0.681 / 0.648`), unified 60-epoch `MELD_PatchTST` `0.937 / 0.851` (`≥3s: 0.939 / 0.868`, vs Standalone `0.534 / 0.393`), `MELD_LightGBM` `1.000 / 0.978` (collapsing to `57% / 76%` Clean Det at `3.07 / 1.31 s` on early faults due to zero-fill clock splits), and unsupervised `F0-only` `MELD_PCA-T²+SPE` / `MELD_1D-CAE` (`AUROC 0.999–1.000` `L→M`, `0.884–0.938` `M→L`). See [full baseline & Solo CPU efficiency tables](../../README.md#additional-cross-mode-baselines-on-shared-windows--036-s-and--30-s).
- **Solo CPU runtime (`i7-13650HX`, 4 threads, zero contention):** CSV load `158.9 ms/file`, F0 bank fit `3.23 s`, MELD feature extraction **`3.239 ms / 20 ms window`** (`2.156 s/file` — `6.2×` faster than real time on CPU), training `0.564 s/epoch` (`33.8 s / 60 epochs`), inference **`0.0288 ms/window`** (`20.26 ms/file`).

Verify the full test suite from the repository root (`92 passed, 0 failed, 0 skipped`):

```sh
python -m pytest -q
```

[Config](config.yaml) · [Model design](../docs.md) · [Full CPU results](../RESULTS_MMD.md) · [Preprocessing diagrams](detail.md)
