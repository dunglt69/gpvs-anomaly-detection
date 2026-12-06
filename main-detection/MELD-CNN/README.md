# MELD-CNN

Binary 1D residual CNN trained on causal multiscale MMD, energy-distance, and lagged-MMD features extracted from all 13 GPVS-Faults channels. The detector takes **130 mask-free channels** (`52` adjacent Gaussian MMD + `39` short energy distance + `39` lagged Gaussian MMD; `226,818` parameters) over `32` consecutive `10 ms` steps (`warmup_seconds: 0.025` skips the `20 ms` virtual-PMU startup hold, giving the first decision at `0.36 s`). Internal validity masks are used strictly for masked standardization and zero-filling and are never fed to the CNN.

## Training and scenario evaluation

Prepare onsets with `python -m mmd_onset.run`, then run from the repository root:

```sh
# Train MELD-CNN (130ch default, adj-FD feature dropout preserving clean Lag channels):
python main-detection/MELD-CNN/train.py

# Create the shared 68-piece scenario list and score saved checkpoints:
python main-detection/make_scenarios.py
python main-detection/MELD-CNN/scenarios.py
```

`train.py` writes checkpoints, histories, predictions, and `summary.csv` under `outputs/MELD-CNN/` (overridable via `--output-dir`, `--data-dir`, `--onset-dir`, `--device {auto,cpu,cuda}`). It also exposes direct component and regularization flags for single-config runs:

```sh
python main-detection/MELD-CNN/train.py --components gaussian energy --output-dir outputs/ablation/GE
python main-detection/MELD-CNN/train.py --drop-lag --output-dir outputs/ablation/sym_fd
python main-detection/MELD-CNN/train.py --feature-dropout 0 --output-dir outputs/ablation/no_fd
```

`scenarios.py` automatically restores `components` and `warmup_seconds` from each saved checkpoint while keeping `time_since_start` anchored at `0.0 s`.

## Component ablation and baseline suites

Run the full 9-variant MELD-CNN component/regularization ablation (reusing raw feature extraction once per direction) and the Stage 1 / Stage 3 baseline benchmarks from the repository root:

```sh
# Full 9-variant MELD-CNN ablation (G+E+L, sym-FD, no-FD, G+E, G+L, E+L, G, E, L):
python main-detection/MELD-CNN/ablation.py

# Stage 1 onset / CPD baselines (mmd_onset branch ablations + KernelCPD-RBF, PELT-L2, M-CUSUM, PCA T2+SPE):
python -m mmd_onset.baselines

# Stage 3 baselines: 8 families (LogReg, LightGBM, 1D-TCN, BiGRU, PatchTST, PCA, iForest, 1D-CAE)
# across paired Standalone and 130ch MELD representations:
python main-detection/baselines.py
```

## Canonical cross-mode results (130ch, adj-FD, 5 seeds on CUDA)

| Transfer | MELD-CNN F1 (own start) | MELD-CNN F1 (shared ≥ 3 s) | Healthy FPR | AUROC | Early Clean Delay |
|---|---:|---:|---:|---:|---:|
| IPPT → MPPT (`L→M`) | **0.9646 ± 0.0087** | **0.9646** | **0.92%** | **0.9879** | 0.65 s |
| MPPT → IPPT (`M→L`) | **0.9243 ± 0.0347** | **0.9408** | **1.54%** | **0.9815** | **0.25 s** |

Verify the full test suite from the repository root with:

```sh
python -m pytest -q
```

[Config](config.yaml) · [Model design](../docs.md) · [Preprocessing diagrams](detail.md)
