# GPVS Anomaly Detection

[Tiếng Việt](README.vi.md)

## Abstract

This repository estimates fault onsets and evaluates cross-mode binary fault detection between IPPT (`L`) and MPPT (`M`) on the 13-channel GPVS-Faults dataset. A retrospective change-point estimator (`mmd_onset`, calibrated strictly on the aligned F0 search domain `t ≥ 0.5 s`) supplies labels for binary cross-mode detectors: **MELD-CNN** (`130` mask-free causal multiscale Gaussian MMD, Energy Distance, and Lagged MMD channels; `226,818` parameters; `warmup_seconds = 0.025 s`, first decision at `0.36 s`), matched-CNN controls (`SimpleDiff` and `ZeroPattern`), Hoque CNN baselines (`Delta` and `Raw`), and paired cross-mode baselines (`Standalone` vs `MELD` features).

All canonical results reported below are verified **100% on CPU (`--device cpu`, 5 seeds `0..4`)**. On the original target recordings, **MELD-CNN** (`130ch`, default feature dropout on adjacent `G+E` branches preserving `Lag`, abbreviated `adj-FD`) reaches fault-class F1 **`0.9452 ± 0.0155`** (`IPPT → MPPT`) and **`0.9262 ± 0.0233`** (`MPPT → IPPT`, **`0.9420`** on shared `≥ 3 s` windows), with **`1.35% / 1.13%`** Healthy FPR on the 18 healthy crops (`0.27% / 0.06%` on the 6 pure F0 crops) and **`16.7% / 4.4%`** missed rate on early faults (`≤ 2 s`, median confirmation delay `0.55 s / 0.38 s`). Against the matched-CNN **`SimpleDiff`** control (`130ch`, identical `226,818` parameters and `0.36 s` horizon), MELD-CNN gains **`+10.2` F1 points** on `MPPT → IPPT` (`0.9262` vs `0.8243`) and **`+27.8 / +28.9` percentage points** on early-fault detection (`83.3% / 95.6%` vs `55.6% / 66.7%`).

## Software and Hardware Environment (MDPI Reproducibility Specification)

All canonical experiments, ablation studies, baselines, unit tests (`92/92 pytest` passing), and solo runtime measurements were executed on CPU with the exact configuration below:

| Component | Specification |
|---|---|
| Operating system | Microsoft Windows 11 Pro (`Version 10.0.26300`, `Build 26300`, 64-bit) |
| Processor (CPU) | 13th Gen Intel(R) Core(TM) i7-13650HX (`14` physical cores, `20` logical processors, `2.60 GHz` base clock) |
| System memory / GPU VRAM | `23.73 GB` RAM · `0 MB` GPU VRAM (`--device cpu` for all canonical runs) |
| CPU thread configuration | `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, `torch.set_num_threads(4)` |
| Python runtime | Python `3.11.9` (`MSC v.1938 64 bit AMD64`) |
| Core libraries | `PyTorch 2.14.1+cu126` (CPU backend, `MKL=True`, `OpenMP=True`), `NumPy 2.4.6`, `SciPy 1.17.1`, `Pandas 3.0.6`, `scikit-learn 1.9.1`, `LightGBM 4.7.0`, `ruptures 1.1.10`, `PyYAML 6.0.3`, `tqdm 4.70.1`, `pytest 9.2.0` |
| Evaluation protocol | 5 fixed seeds (`0, 1, 2, 3, 4`) × 2 cross-mode transfers (`L→M`, `M→L`); `±0.5 s` onset guard excluded from window metrics; decided windows only; gap-safe `K = 3` confirmation on 3rd window with straddle rejection and post-reset recovery |

### Environment setup

```bash
git clone https://github.com/lmhtung/gpvs-anomaly-detection.git
cd gpvs-anomaly-detection
python -m venv .venv
source .venv/bin/activate          # PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download `CSV_Files.zip` and extract it under `data/` so recordings reside at paths such as `data/CSV_Files/F0L.csv`. [GPVS-Faults v1 dataset (CC BY 4.0)](https://data.mendeley.com/datasets/n76t439f65/1)

Verify the complete unit and regression suite from the repository root (`92 passed, 0 failed, 0 skipped`):

```bash
python -m pytest -q
```

---

## Onset Estimation (`mmd_onset`), Sensitivity, and Change-Point Baselines

`mmd_onset` estimates one retrospective fault boundary per recording using the same-mode healthy recording `F0`. The shared `_search_window()` helper aligns F0 reference calibration (`_reference_max`, `fit`, `joint._columns`) with `onset.search_start_seconds: 0.5`, eliminating the `20 ms` virtual-PMU startup-hold distortion (`224.28× / 243.93×` on `Vabc`).

```bash
python -m mmd_onset.run
python -m mmd_onset.sensitivity --baseline-run outputs/mmd_onset/gpvs_13ch_no_warmup
python -m mmd_onset.baselines
```

### Confirmed onset table (elapsed seconds from sample 0)

| Fault | MMD IPPT (s) | Hoque IPPT (s) | MMD MPPT (s) | Hoque MPPT (s) |
|---|---:|---:|---:|---:|
| F1 | 8.658944 | 8.669143 | 8.464054 | 8.469153 |
| F2 | 8.886397 | 8.901983 | 8.709326 | 8.729124 |
| F3 | 8.915716 | 8.929115 | 6.736324 | 6.469350 |
| F4 | — | — | — | — |
| F5 | 7.146661 | 7.169259 | 7.389519 | 7.409317 |
| F6 | 11.168875 | 11.208871 | 11.568810 | 11.588808 |
| F7 | 9.309017 | 9.329015 | 11.158790 | 11.168789 |

- **Parameter sensitivity (`15/15` verified configurations):** Across all 15 sweeps (`strong_peak_ratio ∈ [4.5, 8]`, `max_local_ratio ∈ [1.5, 2.5]`, `early_fraction ∈ [90%, 99%]`), `mmd_onset` confirms the exact same `12/12` fault recordings, triggers **`0/8`** healthy control false alarms, adds/loses `0` onsets, and exhibits a maximum shift of **`49.995 ms`**. [MMD method & onset comparison details](mmd_onset/README.md) · [Hoque onset estimates](https://github.com/KhandokerSamiulHoque/gpvs-fault-detection/blob/fefea5a9caee329a17832448c32818b03782b09d/results/onsets.csv)

### Change-point detection baselines (CPU, 16 recordings)

*Time differences relative to `mmd_onset` or Hoque's published onsets measure cross-method agreement (sample-level Simulink injection timestamps are not published).*

| Onset / CPD Method (CPU) | Faults (`/12`) | F0 FA (`/2`) | F4 Flags (`/2`) | Median Δ vs MMD (`ms`) | Max Δ (`ms`) | Within `≤ 50 ms` | Median Δ vs Hoque (`ms`) | Runtime (`s/file`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`mmd_onset` (Full)** | **12/12** | **0/2** | **0/2** | 0.00 | 0.00 | **12/12** | 19.80 | 5.281 |
| `mmd_onset` (ED / Gaussian / Joint only) | 8 / 11 / 11 | 0/2 | 0/2 | 0.0 / 10.2 / 40.0 | 0 / 1875 / 3432 | 8 / 10 / 7 | 17.7 / 30.0 / 70.0 | 5.281 |
| `mmd_onset` (No sample refinement) | 12/12 | 0/2 | 0/2 | 18.40 | 34.90 | 12/12 | 39.98 | 5.281 |
| Hoque onset (`onsets.csv`) | 12/12 | 0/2 | 0/2 | 19.80 | 266.97 | 11/12 | 0.00 | — |
| KernelCPD-RBF (`ruptures`) | 11/12 | 0/2 | 0/2 | 10.20 | 30.00 | 11/12 | 10.00 | 0.395 |
| PELT-L2 (`ruptures`) | 9/12 | 0/2 | 1/2 | 20.00 | 43.00 | 9/12 | 20.00 | 1.720 |
| Multivariate CUSUM / PCA Hotelling T²+SPE | 12/12 | 0/2 | 2/2 | 8768 / 8174 | 11539 / 11059 | 0 / 1 | 8786 / 8189 | 0.285 |

---

## Cross-Mode Binary Fault Detection (100% CPU, 5 Seeds)

### Training, scenarios, and scoring commands

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

# Train core models on CPU:
python main-detection/MELD-CNN/train.py --device cpu
python main-detection/Hoque/binary_delta.py --input delta --device cpu
python main-detection/Hoque/binary_delta.py --input raw --raw-from-start --device cpu

# Generate shared scenarios (68-piece primary default, or 78-piece supplementary):
python main-detection/make_scenarios.py --suite primary
python main-detection/make_scenarios.py --suite supplementary --output outputs/scenarios/scenarios_supplementary.csv

# Score checkpoints on scenarios and build comparison summaries:
python main-detection/MELD-CNN/scenarios.py --device cpu
python main-detection/Hoque/binary_delta.py --input delta --device cpu --evaluate-only
python main-detection/Hoque/binary_delta.py --input raw --raw-from-start --device cpu --evaluate-only
python main-detection/compare_starts.py
```

### Original recordings & early-fault scenarios (`primary` 68-piece suite, CPU)

All window metrics evaluate **decided windows only** (`p_fault ≥ 0.5`, excluding `±0.5 s` around onset). Event metrics require `K = 3` contiguous fault predictions (`stride = 200` samples), reject pre-onset false alarms latched across onset while accepting independent post-reset confirmations (`first_valid_fault_alarm`), and report confirmation delay to the 3rd window (`Clean` restricts to trials with zero pre-onset false alarms).

| Model (CPU, 5 seeds) | Transfer | F1 (own start) | F1 (shared ≥ 3 s) | Orig FPR | Healthy FPR (18 crops) | AUROC | Early ≤ 2 s Missed | Early Clean Det | Early Confirm Delay (Clean) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MELD-CNN (`130ch`, `adj-FD`)** | `L→M` | **0.9452 ± 0.0155** | **0.9452** | **1.61%** | 1.35% | **0.9799** | **16.7%** | **83.3%** | 0.55 s (0.55 s) |
| **MELD-CNN (`130ch`, `adj-FD`)** | `M→L` | **0.9262 ± 0.0233** | **0.9420** | 1.34% | 1.13% | **0.9839** | **4.4%** | **84.4%** | **0.38 s (0.35 s)** |
| `SimpleDiff` (matched `130ch` CNN) | `L→M` | 0.9464 ± 0.0078 | 0.9464 | 1.98% | 1.65% | 0.9795 | 44.4% | 55.6% | 0.39 s (0.39 s) |
| `SimpleDiff` (matched `130ch` CNN) | `M→L` | 0.8243 ± 0.0496 | 0.8256 | **0.23%** | **0.21%** | 0.9514 | 33.3% | 63.3% | 0.14 s (0.15 s) |
| `ZeroPattern` (zero-fill diagnostic) | `L→M` | 0.4613 ± 0.0179 | 0.4613 | 10.83% | 9.47% | 0.8286 | 82.2% | 17.8% | 5.68 s (5.68 s) |
| `ZeroPattern` (zero-fill diagnostic) | `M→L` | 0.4514 ± 0.0426 | 0.4514 | 10.92% | 9.29% | 0.8141 | 85.6% | 14.4% | 6.25 s (6.25 s) |
| Hoque (Delta) | `L→M` | 0.8724 ± 0.0727 | 0.8724 | 6.23% | **0.73%** | 0.9758 | 51.1% | 48.9% | 1.55 s (1.55 s) |
| Hoque (Delta) | `M→L` | 0.6040 ± 0.0674 | 0.6040 | 30.65% | 32.42% | 0.7211 | 36.7% | 63.3% | 1.55 s (1.55 s) |
| Hoque (Raw) | `L→M` | 0.4106 ± 0.0206 | 0.5169 | 89.26% | 80.77% | 0.7712 | 70.0% | 0.0% | 0.07 s (—) |
| Hoque (Raw) | `M→L` | 0.4446 ± 0.0457 | 0.5409 | 72.85% | 66.53% | 0.7462 | 50.0% | 1.1% | 0.07 s (0.21 s) |

### Early-crop window F1 & supplementary 78-piece suite (`--suite supplementary`, CPU)

| Scenario | Metric | L→M MELD-CNN | L→M SimpleDiff | L→M Delta | L→M Raw | M→L MELD-CNN | M→L SimpleDiff | M→L Delta | M→L Raw |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `onset_after_1` (68 & 78) | F1 | 0.732 | 0.700 | 0.711 | 0.913 | 0.675 | 0.495 | 0.825 | 0.874 |
| `onset_after_1.5` (68 & 78) | F1 | 0.847 | 0.777 | 0.757 | 0.861 | 0.786 | 0.565 | 0.808 | 0.833 |
| `onset_after_2` (68 & 78) | F1 | **0.904** | 0.814 | 0.767 | 0.812 | **0.842** | 0.616 | 0.797 | 0.795 |
| `onset_after_3` (78-piece) | F1 / Det | **0.956** / 90.0% | 0.884 / 93.3% | 0.858 / 80.0% | 0.731 / 30.0% | **0.893** / **93.3%** | 0.674 / 80.0% | 0.814 / 63.3% | 0.730 / 53.3% |
| `pre_existing` `+1 s` (78-piece) | F1 / Det | 0.582 / 40.0% | 0.489 / 40.0% | 0.840 / 40.0% | 0.975 / 92.0% | 0.458 / 48.0% | 0.203 / 28.0% | 0.910 / 56.0% | 0.910 / 96.0% |
| `healthy_start` (6 F0, 78-piece) | FPR | 0.27% | **0.00%** | 0.02% | 50.48% | 0.06% | **0.04%** | 41.01% | 39.50% |

### Independent Hoque-onset cross-check (CPU, 5 seeds)

Replacing `mmd_onset` labels with Hoque's published `onsets.csv` confirms the same MELD-CNN advantage over the matched-CNN `SimpleDiff` control:
- **MELD-CNN (`130ch`, `adj-FD`):** `L→M` F1 **`0.9570 ± 0.0129`** (`FPR 1.29%`, Early `≤ 2 s` Detected **`82.2%`**, Delay `0.62 s`) · `M→L` F1 **`0.9332 ± 0.0273`** (`FPR 0.78%`, Early `≤ 2 s` Detected **`98.9%`**, Delay `0.39 s`).
- **`SimpleDiff` (matched `130ch` CNN):** `L→M` F1 `0.9428 ± 0.0127` (`FPR 1.87%`, Early `≤ 2 s` Detected `58.9%`, Delay `0.27 s`) · `M→L` F1 `0.8498 ± 0.0183` (`−8.34` pts, Early `≤ 2 s` Detected `66.7%`, Delay `0.16 s`).

---

## Component Ablation & Matched-CNN Controls (11 Variants on CPU)

```bash
python main-detection/MELD-CNN/ablation.py --include-controls --device cpu
```

| Variant (CPU, 5 seeds, `primary` 68 pieces) | Ch / Params | Orig F1 (`L→M / M→L`) | Orig FPR (`L→M / M→L`) | Healthy FPR (18) | AUROC (`L→M / M→L`) | Early F1 (`≤ 2 s`) | Early Det (`≤ 2 s`) | Early Clean (`≤ 2 s`) | Early Med Delay `s` (Clean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MELD-CNN` (`G+E+L`, `adj-FD`)** | `130` / `226,818` | **0.945 / 0.926** | 1.6% / 1.3% | 1.4% / 1.1% | 0.980 / 0.984 | **0.832 / 0.772** | **83% / 96%** | **83% / 84%** | **0.55 / 0.38** (0.55 / 0.35) |
| `G+E+L_sym_fd` (drop Lag too) | `130` / `226,818` | 0.949 / 0.892 | 2.2% / 2.1% | 1.9% / 1.7% | 0.988 / 0.974 | 0.847 / 0.760 | 83% / 86% | 81% / 78% | 0.63 / 0.33 (0.63 / 0.33) |
| `G+E+L_no_fd` (no FD) | `130` / `226,818` | 0.942 / 0.923 | 1.0% / 2.0% | 0.9% / 2.2% | 0.971 / 0.988 | 0.833 / 0.763 | 83% / 100% | 80% / 67% | 0.67 / 0.43 (0.67 / 0.34) |
| `G+E` (`−L`) | `91` / `214,338` | 0.861 / 0.823 | 7.6% / 6.6% | 6.7% / 6.0% | 0.964 / 0.930 | 0.890 / 0.821 | 96% / 97% | 70% / 78% | 0.20 / 0.29 (0.19 / 0.25) |
| `G+L` (`−E`) | `91` / `214,338` | **0.962 / 0.934** | **0.8% / 1.1%** | **0.7% / 1.0%** | 0.981 / 0.983 | 0.831 / 0.770 | 80% / 99% | 80% / 90% | 0.72 / 0.65 (0.72 / 0.63) |
| `E+L` (`−G`) | `78` / `210,178` | 0.955 / 0.921 | 2.0% / 0.0% | 1.7% / 0.0% | 0.993 / 0.989 | 0.743 / 0.560 | 83% / 88% | 83% / 88% | 1.63 / 1.21 (1.63 / 1.21) |
| `G` (Gaussian MMD only) | `52` / `201,858` | 0.900 / 0.773 | 4.8% / 12.9% | 4.3% / 10.8% | 0.978 / 0.907 | 0.896 / 0.847 | 84% / 84% | 74% / 64% | 0.42 / 0.35 (0.41 / 0.35) |
| `E` (Energy Dist. only) | `39` / `197,698` | 0.617 / 0.457 | 19.0% / 34.4% | 17.0% / 36.5% | 0.839 / 0.658 | 0.798 / 0.710 | 100% / 77% | 39% / 1% | 0.08 / 0.31 (0.07 / 0.05) |
| `L` (Lag MMD only) | `39` / `197,698` | 0.902 / 0.968 | 6.7% / 0.0% | 4.7% / 0.0% | 0.997 / 0.999 | 0.812 / 0.646 | 83% / 89% | 83% / 89% | 1.57 / 1.57 (1.57 / 1.57) |
| **Control 1: `SimpleDiff`** | **`130` / `226,818`** | 0.946 / **0.824** | 2.0% / 0.2% | 1.7% / 0.2% | 0.980 / 0.951 | 0.766 / 0.561 | **56% / 67%** | **56% / 63%** | 0.39 / 0.14 (0.39 / 0.15) |
| **Control 2: `ZeroPattern`** | **`130` / `226,818`** | **0.461 / 0.451** | 10.8% / 10.9% | 9.5% / 9.3% | 0.829 / 0.814 | **0.072 / 0.074** | **18% / 14%** | **18% / 14%** | **5.68 / 6.25** (5.68 / 6.25) |

Key takeaways: (1) At matched `130ch` / `226,818` params, `MELD-CNN` outperforms `SimpleDiff` by `+10.2` F1 pts on `M→L` and `+27.8/+28.9` pct pts on early detection (`F6L: 0.962 vs 0.717`, `F7L: 0.789 vs 0.539`); (2) `ZeroPattern` confirms residual zero-fill boundary signal (`AUROC ~0.82` on full recordings) collapses completely on early faults (`14–18%` detected at `~6 s`); (3) Removing `E` (`G+L`) improves original-recording smoothness slightly (`0.962/0.934`) at the cost of `+170/+270 ms` slower early-fault response (`0.72/0.65 s` vs `0.55/0.38 s`); removing `L` (`G+E`) inflates Healthy FPR `5×`; and `adj-FD` reduces `M→L` early pre-onset FA from `33.3%` (`no-FD`) to `13.3%` while avoiding `sym-FD`'s `M→L` recall drop.

---

## Additional Cross-Mode Baselines on Shared Windows (`≥ 0.36 s` and `≥ 3.0 s`)

```bash
python main-detection/baselines.py --device cpu
```

All 12 paired CPU baselines — spanning **Tabular** (`LogReg`, `LightGBM`), **Deep Sequence** (unified 60-epoch `PatchTST`), and **Unsupervised F0-only** (`PCA`, `iForest`, `1D-CAE`) families across `Standalone` and `130ch MELD` inputs — are evaluated on both own-start and shared windows (`baselines_common_window_summary.csv`). (`1D-TCN` and `BiGRU` are also supported by the `baselines.py` CLI and omitted from this CPU-only table because `13×200` standalone waveform training requires ~100–140 min/10-seeds on CPU; no CUDA results are mixed in.)

| Family | Model (100% CPU, 5 seeds) | Shared F1 `≥ 0.36 s` (`L→M / M→L`) | Shared F1 `≥ 3.0 s` (`L→M / M→L`) | AUROC (`L→M / M→L`) | Orig FPR (`L→M / M→L`) | Healthy FPR (18) | Early F1 `≥ 0.36 s` | Early Clean Det (`≤ 2 s`) | Early Clean Delay `s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tabular | Standalone `LogReg` | 0.681 / 0.648 | 0.681 / 0.673 | 0.956 / 0.751 | 0.0% / 8.8% | 0.0% / 7.3% | 0.680 / 0.729 | 50% / 17% | 0.09 / 0.05 |
| Tabular | **MELD `LogReg`** | **0.902 / 0.915** | **0.902 / 0.953** | 0.913 / 0.993 | 0.8% / 3.5% | 0.7% / 2.9% | 0.796 / 0.743 | **89% / 83%** | 0.57 / 0.51 |
| Tabular | Standalone `LightGBM` | 0.333 / 0.421 | 0.408 / 0.506 | 0.538 / 0.603 | 99.3% / 100.0% | 98.3% / 100.0% | 0.792 / 0.915 | 0% / 0% | — / — |
| Tabular | MELD `LightGBM` *(clock split)* | 1.000 / 0.978 | 1.000 / 0.978 | 1.000 / 1.000 | 0.0% / 0.0% | 0.0% / 0.0% | 0.551 / 0.465 | 57% / 76% | 3.07 / 1.31 |
| Deep Seq | Standalone `PatchTST` (60 ep) | 0.534 / 0.393 | 0.554 / 0.473 | 0.792 / 0.258 | 13.2% / 98.6% | 11.0% / 98.8% | 0.596 / 0.863 | 50% / 0% | 0.05 / — |
| Deep Seq | **MELD `PatchTST` (60 ep)** | **0.937 / 0.851** | **0.939 / 0.868** | 0.993 / 0.975 | 3.1% / 3.2% | 2.6% / 2.7% | **0.834 / 0.738** | **97% / 70%** | **0.29 / 0.33** |
| Unsup (F0) | Standalone `PCA-KDE-KLD` | 0.409 / 0.427 | 0.496 / 0.513 | 0.818 / 0.828 | 100.0% / 100.0% | 100.0% / 100.0% | 0.919 / 0.924 | 0% / 0% | — / — |
| Unsup (F0) | MELD `PCA-T²+SPE` | 0.409 / 0.427 | 0.496 / 0.513 | **0.999 / 0.938** | 100.0% / 100.0% | 100.0% / 100.0% | 0.919 / 0.924 | 0% / 0% | — / — |
| Unsup (F0) | Standalone `iForest` | 0.409 / 0.427 | 0.496 / 0.513 | 0.745 / 0.689 | 99.9% / 100.0% | 99.9% / 100.0% | 0.919 / 0.924 | 0% / 0% | — / — |
| Unsup (F0) | MELD `iForest` | 0.549 / 0.461 | 0.726 / 0.620 | 0.881 / 0.669 | 53.6% / 51.1% | 55.2% / 52.1% | 0.915 / 0.866 | 0% / 0% | — / — |
| Unsup (F0) | Standalone `1D-CAE` | 0.409 / 0.427 | 0.496 / 0.513 | 0.577 / 0.868 | 100.0% / 100.0% | 100.0% / 100.0% | 0.919 / 0.924 | 0% / 0% | — / — |
| Unsup (F0) | MELD `1D-CAE` | 0.409 / 0.427 | 0.496 / 0.513 | **1.000 / 0.884** | 100.0% / 100.0% | 100.0% / 100.0% | 0.919 / 0.924 | 0% / 0% | — / — |
| Reference | **`MELD-CNN` (`130ch`, `adj-FD`)** | **0.945 / 0.926** | **0.945 / 0.942** | **0.980 / 0.984** | **1.6% / 1.3%** | **1.4% / 1.1%** | **0.832 / 0.772** | **83% / 84%** | **0.55 / 0.35** |

---

## Solo CPU Runtime & Inference Efficiency (`i7-13650HX`, 4 Threads, `0 MB` VRAM)

Measured in isolated single-process CPU execution with zero background contention (solo CSV load: **`158.9 ms/file`**). MELD feature extraction runs at **`3.239 ms` per `20 ms` window** (`2.156 s/file` — **`6.2×` faster than the `20 ms` real-time budget purely on CPU**), and `MELD-CNN` CPU inference adds only **`0.0288 ms/window`**.

| Model (Solo CPU, 4 threads) | # Params | F0 Fit (`s`) | Feature Extract (`ms/20ms win`) | Train (`s/epoch`) | Train (`s/seed`) | Inference (`ms/20ms win`) | Inference (`ms/file`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`MELD-CNN` (`130ch`, `adj-FD`)** | 226,818 | 3.23 | **3.239** | 0.564 | 33.8 (60 ep) | **0.0288** | 20.26 |
| `SimpleDiff` (`130ch` control) | 226,818 | 0.19 | 0.108 | 0.564 | 33.8 (60 ep) | 0.0288 | 20.26 |
| Hoque (Delta) | 26,050 | 0.00 | 0.020 | 0.354 | 5.3 (15 ep) | 0.0407 | 29.32 |
| Hoque (Raw) | 26,050 | 0.00 | 0.015 | 0.467 | 7.0 (15 ep) | 0.0322 | 23.21 |
| Standalone `LogReg` | 105 | 0.00 | 0.151* | 0.044 | 0.04 | 0.0005 | 0.29 |
| **MELD `LogReg`** | 391 | 3.23 | 3.239 | 0.015 | 0.02 | 0.0007 | 0.42 |
| Standalone `LightGBM` | 9,300 | 0.00 | 0.151* | 0.403 | 0.40 | 0.0021 | 1.33 |
| MELD `LightGBM` | 9,300 | 3.23 | 3.239 | 1.510 | 1.51 | 0.0069 | 4.46 |
| Standalone `PatchTST` (60 ep) | 83,906 | 0.00 | 0.056* | 1.326 | 79.56 (60 ep) | 0.0240 | 15.80 |
| **MELD `PatchTST` (60 ep)** | 100,546 | 3.23 | 3.239 | 0.632 | 37.92 (60 ep) | 0.0244 | 15.71 |
| Standalone `PCA-KDE-KLD` (F0) | 364 | 0.00 | 0.151* | 0.609 | 0.61 | 0.3358 | 216.32 |
| MELD `PCA-T²+SPE` (F0) | 5,850 | 3.23 | 3.239 | 0.006 | 0.01 | 0.0021 | 1.36 |
| Standalone `iForest` (F0) | 31,090 | 0.00 | 0.151* | 0.184 | 0.18 | 0.0077 | 4.94 |
| MELD `iForest` (F0) | 34,552 | 3.23 | 3.239 | 0.185 | 0.19 | 0.0093 | 6.00 |
| Standalone `1D-CAE` (F0, 40 ep) | 38,349 | 0.00 | 0.056* | 0.126 | 5.05 (40 ep) | 0.0614 | 40.48 |
| MELD `1D-CAE` (F0, 40 ep) | 90,882 | 3.23 | 3.239 | 0.103 | 4.10 (40 ep) | 0.0400 | 25.78 |

*\*Standalone baseline extraction reflects bundle preparation across source + scenario pieces in `baselines.py`; all `MELD_*` baselines reuse the identical `3.239 ms/window` solo MELD feature extractor.*

---

## Source code & detailed reports

- [MMD onset estimation & change-point baselines](mmd_onset/README.md) · [config](mmd_onset/config.yaml)
- [Full CPU detection, per-recording, ablation & baseline report](main-detection/RESULTS_MMD.md)
- [MELD-CNN guide](main-detection/MELD-CNN/README.md) · [model design](main-detection/docs.md) · [preprocessing diagrams](main-detection/MELD-CNN/detail.md)
- [Hoque baselines](main-detection/Hoque/README.md) · [data leakage audit](leakage/README.md)
- [Full experiment runner](main-detection/retrain.py) · [scenarios](main-detection/make_scenarios.py) · [ablation](main-detection/MELD-CNN/ablation.py) · [cross-mode baselines](main-detection/baselines.py)

The source code uses the MIT License. The adapted Hoque CNN includes its original copyright notice. [Project license](LICENSE) · [Hoque CNN license](main-detection/Hoque/LICENSE)
