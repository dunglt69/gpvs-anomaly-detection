# GPVS Anomaly Detection

[Tiếng Việt](README.vi.md)

## Abstract

This project estimates fault onsets and evaluates binary fault detection across IPPT and MPPT on the 13-channel GPVS-Faults dataset. An onset estimator based on maximum mean discrepancy (MMD) supplies labels for two retrained Hoque CNN baselines and MELD-CNN, which learns from causal MMD, energy-distance, and lag features. When each model is scored from its first available prediction on the original recordings, MELD-CNN reaches a fault-class F1 of 0.948 for IPPT → MPPT and 0.925 for MPPT → IPPT.

## mmd_onset

`mmd_onset` estimates one fault boundary per recording using the healthy reference from the same operating mode. The default configuration keeps the signal from the first sample. After setting up the environment and dataset below, run this command from the repository root.

```bash
python -m mmd_onset.run
```

The default run generates onset CSVs, scores, and figures under `outputs/mmd_onset/gpvs_13ch_no_warmup/`. The binary experiments use the `Time` column in the onset CSVs. The table uses seconds elapsed from the first sample of each recording. Hoque's `onset_t` is converted to the same time origin. [MMD method and output files](mmd_onset/README.md) · [Hoque onset estimates](https://github.com/KhandokerSamiulHoque/gpvs-fault-detection/blob/fefea5a9caee329a17832448c32818b03782b09d/results/onsets.csv)

| Fault | MMD IPPT (s) | Hoque IPPT (s) | MMD MPPT (s) | Hoque MPPT (s) |
|---|---:|---:|---:|---:|
| F1 | 8.658944 | 8.669143 | 8.464054 | 8.469153 |
| F2 | 8.886397 | 8.901983 | 8.709326 | 8.729124 |
| F3 | 8.915716 | 8.929115 | 6.736324 | 6.469350 |
| F4 | — | — | — | — |
| F5 | 7.146661 | 7.169259 | 7.389519 | 7.409317 |
| F6 | 11.168875 | 11.208871 | 11.568810 | 11.588808 |
| F7 | 9.309017 | 9.329015 | 11.158790 | 11.168789 |

MMD confirms 12 onsets. F4 has no confirmed onset in either mode, and F0 is the healthy reference.

## Environment setup

The Bash commands below were tested with Python 3.12.

```bash
git clone https://github.com/lmhtung/gpvs-anomaly-detection.git
cd gpvs-anomaly-detection
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In PowerShell, use `.\.venv\Scripts\Activate.ps1` to activate the environment. Download `CSV_Files.zip` and extract it under `data/` so that the recordings are at paths such as `data/CSV_Files/F0L.csv`. [GPVS-Faults v1 dataset and CC BY 4.0 license](https://data.mendeley.com/datasets/n76t439f65/1)

## Baseline reproduction

Hoque (Raw) takes the raw 13-channel waveforms and applies normalization fitted on the source mode. Hoque (Delta) first subtracts the per-channel mean from the first 3 seconds of each recording or test piece. Both variants use the same CNN architecture and train for 15 epochs on the binary task. Raw predicts from the first complete 20 ms window. Delta predicts after its 3-second reference interval. [Hoque baseline details](main-detection/Hoque/README.md)

All three models train on one operating mode and test on the other, in both directions with seeds 0–4. F0 and windows centered before onset are healthy. Windows centered at or after onset are faulty. Training and scoring exclude windows centered less than 0.5 seconds from onset. A window is classified as faulty when its predicted probability is at least 0.5. F4 is left out of this benchmark because it has no confirmed onset.

### Training and evaluation

After running `mmd_onset`, train either baseline independently. Training uses source/target recordings and saved onsets; it does not require or create scenarios. Results go to separate folders at the repository root: `outputs/Hoque-Raw/` and `outputs/Hoque-Delta/`.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

python main-detection/Hoque/binary_delta.py --input raw --raw-from-start
python main-detection/Hoque/binary_delta.py --input delta

# Create the scenario list independently in outputs/scenarios/:
python main-detection/make_scenarios.py

# Evaluate saved checkpoints without training:
python main-detection/Hoque/binary_delta.py --input raw --raw-from-start --evaluate-only
python main-detection/Hoque/binary_delta.py --input delta --evaluate-only
```

Scenario predictions stay under each model's `scenarios/` folder. The scenario list contains 14 original recordings, 36 crops with onset 1, 1.5, or 2 seconds into the crop, and 18 healthy pieces. Use `--output-dir` for a separate model run; training and scenario generation accept `--data-dir` and `--onset-dir`. For another MMD run, select its `onsets/` folder explicitly. [Independent commands and directory layout](main-detection/README.md#cài-đặt-và-chạy-lại)

### Scenario results

Scores start at each model's first available prediction and are averaged over five seeds. Fault scenarios report window-level fault-class F1. The healthy set pools six F0 pieces and twelve healthy prefixes from held-out fault recordings. Each prefix keeps the data from the first sample up to 0.5 seconds before onset. The healthy row reports the false-positive rate (FPR). Bold marks the higher F1 or lower FPR among the baselines in each direction. L is IPPT and M is MPPT.

| Scenario | Metric | L→M Raw | L→M Delta | M→L Raw | M→L Delta |
|---|---|---:|---:|---:|---:|
| Onset after 1 s | F1 | **0.934** | 0.730 | **0.861** | 0.721 |
| Onset after 1.5 s | F1 | **0.877** | 0.724 | **0.830** | 0.738 |
| Onset after 2 s | F1 | **0.827** | 0.747 | **0.803** | 0.740 |
| Healthy segments | FPR | 97.0% | **0.7%** | 55.0% | **32.3%** |

## MELD-CNN

MELD-CNN uses a residual 1D CNN with 140 features over 32 time steps. The causal features compare adjacent and lagged segments. Calibration uses the healthy source recording, and the scaler is fitted on the source training set. The first prediction is available at approximately 0.34 seconds on the 20 ms evaluation grid. [Model design](main-detection/docs.md) · [Preprocessing diagrams](main-detection/MELD-CNN/detail.md)

### Training and evaluation

MELD-CNN trains independently and writes to `outputs/MELD-CNN/`. The training script saves a checkpoint after 60 epochs for each seed and needs no scenario file. The separate scenario script reads `outputs/scenarios/scenarios.csv` and scores the target pieces with saved checkpoints.

```bash
python main-detection/MELD-CNN/train.py

python main-detection/MELD-CNN/scenarios.py
```

### Scenario results

| Scenario | Metric | IPPT → MPPT | MPPT → IPPT |
|---|---|---:|---:|
| Onset after 1 s | F1 | 0.740 | 0.744 |
| Onset after 1.5 s | F1 | 0.866 | 0.830 |
| Onset after 2 s | F1 | 0.920 | 0.866 |
| Healthy segments | FPR | 2.0% | 1.9% |

## Comparison and conclusion

After all three models have scenario predictions, generate the report and per-seed and per-scenario CSVs in `outputs/comparison/`. With onsets and scenarios already prepared, `python main-detection/retrain.py` optionally runs all three independent models and evaluation commands, keeping each model's outputs and logs in its own folder.

```bash
python main-detection/compare_starts.py
cat outputs/RESULTS.md
```

The table reports mean fault-class F1 on the original target recordings. The first-prediction column scores the windows available to each model. The shared column scores the same windows for all three models, with centers at or after 3 seconds and a prediction from every model. [Full results with precision, recall, and FPR](main-detection/RESULTS_MMD.md)

| Train → test | Model | F1 from first prediction | F1 on shared windows from 3 s |
|---|---|---:|---:|
| IPPT → MPPT | MELD-CNN | **0.948** | **0.948** |
| IPPT → MPPT | Hoque (Raw) | 0.402 | 0.499 |
| IPPT → MPPT | Hoque (Delta) | 0.894 | 0.894 |
| MPPT → IPPT | MELD-CNN | **0.925** | **0.949** |
| MPPT → IPPT | Hoque (Raw) | 0.509 | 0.591 |
| MPPT → IPPT | Hoque (Delta) | 0.592 | 0.592 |

MELD-CNN reaches the highest fault-class F1 on the original recordings in both directions under both scoring rules. On the pooled healthy pieces, Hoque (Delta) has the lowest FPR for IPPT → MPPT, and MELD-CNN has the lowest FPR for MPPT → IPPT.

## Source code

- [MMD onset estimation](mmd_onset/) and its [configuration](mmd_onset/config.yaml).
- [Hoque baselines](main-detection/Hoque/) and [binary training script](main-detection/Hoque/binary_delta.py).
- [MELD-CNN](main-detection/MELD-CNN/), [training](main-detection/MELD-CNN/train.py), and [scenario evaluation](main-detection/MELD-CNN/scenarios.py).
- [Full experiment runner](main-detection/retrain.py), [scenario generation](main-detection/make_scenarios.py), and [comparison](main-detection/compare_starts.py).

The source code uses the MIT License. The adapted Hoque CNN includes its original copyright notice. [Project license](LICENSE) · [Hoque CNN license](main-detection/Hoque/LICENSE)
