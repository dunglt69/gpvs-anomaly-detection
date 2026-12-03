# Audit Bug Fixes, Bit-Exact Feature Acceleration & Formal Verification Changelog

Rebased cleanly onto `lmhtung/gpvs-anomaly-detection@35d4bfc` (`ver 2`) while **preserving upstream's independent workflow architecture, `<repo>/outputs/` directory layout, `warmup_seconds: 0.0` protocol, `device: auto` default (`resolve_device()`), `tqdm` progress reporting, `precision_normal` metrics, 68-piece scenario suite, `retrain.py`, `compare_starts.py`, `test_independent_workflows.py`, and bilingual documentation**.

All model architectures (`MELD-CNN/model.py`, `Hoque/repo_cnn.py`), hyperparameters, seeds, configs, and data splits remain untouched; all three models (`MELD-CNN`, `Hoque-Delta`, `Hoque-Raw`) match upstream `35d4bfc` to `0.000e+00` across original recordings, 68 scenarios, and 60-epoch loss histories on both CUDA GPU and CPU.

## Summary of Changes

### 1. `mmd_onset/` — Align Search-Window Mask in F0 Calibration (`detector.py`, `joint.py`)
- **Root cause:** `mmd_onset/config.yaml` sets `warmup_seconds: 0.0` (retaining raw samples from `t = 0.0 s`) and `onset.search_start_seconds: 0.5` (evaluating splits only for `t >= 0.5 s`). While `aggregate()` already applied `times >= search_start_seconds`, `_reference_max()` (in `detector.py`) and `_columns()` (in `joint.py`) took `.max()` over *all* valid `F0` splits including `[0.0, 0.5 s)` outside the search window. Because `F0` contains the Simulink PMU/PLL startup step at `t ≈ 0.04 s`, the F0 short-context denominator was inflated by `224.28×` (`F0L`) / `243.93×` (`F0M`) on `Vabc` (`372.34` vs `1.66`), `45.8×` on `Vf`, and `11.4×` on `Iabc`.
- **Fix:** Factored the existing search-window predicate from `aggregate()` into `_search_window(recording, frames, config)` and applied the exact same window uniformly across all 13 channels in `aggregate()`, `_reference_max()`, and `joint._columns()` (operating exclusively on healthy reference `F0L`/`F0M`).
- **Impact:** All 12 confirmed GPVS onsets match upstream `gpvs_13ch_no_warmup` to **`0.0000 ms`**, while removing the `224×–244×` out-of-window startup distortion in F0 calibration.
- **Tests:** 3 regression tests added to `mmd_onset/tests/test_mmd.py` (15 total).

### 2. `main-detection/MELD-CNN/` — Bit-Exact Single-Pass Feature Acceleration & Guards (`features.py`, `train.py`, `scenarios.py`)
- **Root cause:** For every recording and every channel (`13 channels × 82 recordings/scenarios`), upstream `raw_sequences()` called `descriptors()` twice, computed `[N, N]` pairwise squared distances 3 times (`gaussian_kernel`, `energy_kernel`, `lag_raw`), computed `gaussian_kernel` twice, and recomputed 2D prefix sums (`np.cumsum`) 10 times instead of 2.
- **Fix in `MELD-CNN/features.py`:**
  - Added single-pass `_all_profiles()` reusing one `descriptors()` pass, one `squared_distances(x)` matrix, one `gaussian_kernel` + 2D integral image (shared across 4 adjacent + 3 lagged contexts), and one `energy_kernel` + 2D integral image (shared across 3 energy contexts).
  - Kept `fit_bank()` on the exact same `raw_profiles` + `lag_raw` prefix-sum grid as upstream so `bank['lag_maxima']` has `0.000e+00` float64 drift (ensuring bit-for-bit identical FP32 inputs and identical SGD trajectories on both CPU and GPU).
  - Added `_kernel_integral()` / `_integral_scores()` finiteness and negative-tolerance guard (`1e-8 * max(1, max|K|)`) matching `mmd_onset/detector.py`.
  - Standardized elapsed-time bounds (`rec.times - rec.times[0]`) while keeping `onset` comparisons in original `rec.times` coordinates; added finite-timestamp validation and empty-crop `ValueError` guard.
- **Fix in `MELD-CNN/train.py` & `scenarios.py`:** Added optional `--device {auto,cpu,cuda}` CLI override passing directly into upstream's `resolve_device()` (defaulting to `config.yaml`'s `auto`).
- **Impact:** **2.68× faster** MELD-CNN feature preparation (`196 s → 73 s` on GPU run; `36–37 s` per direction) and **2.55× faster** 68-scenario scoring on GPU (`183.3 s → 71.9 s`; `3.44×` on CPU: `399.2 s → 116.2 s`), reducing full sequential `ver 2` pipeline runtime from **`561.3 s` (`9m 21s`) → `340.1 s` (`5m 40s`)** on GPU (`1.65×`) and **`1434.4 s` (`23m 54s`) → `1053.9 s` (`17m 34s`)** on CPU (`1.36×`), with **`0.000e+00` bit-exact parity** across all 3 models (`MELD-CNN`, `Hoque-Delta`, `Hoque-Raw`) on both GPU and CPU.

### 3. `main-detection/compare.py` & `compare_common.py` — Unified Gap-Safe Event Confirmation & FPR Transparency
- **Root causes:**
  1. `compare.py:first_run()` returned `i - K + 1` (1st window) while `compare_common.py:confirmations()` returned `i` (3rd confirming window), producing a **`40 ms` delay mismatch** on identical predictions.
  2. `compare.py:first_run()` did not verify `right_sample_index` contiguity (`WINDOW_STRIDE = 200`), allowing a confirmation run to bridge a timestamp gap.
  3. Both scripts counted a detector already latched in a `>= K` pre-onset false alarm across the onset as `detected = True, delay = 0`.
  4. `window_metrics()` and `write_healthy_window_metrics()` reported only all-cohort `false_alarm` without exporting decided-only rates and `decision_coverage` alongside.
- **Fix:** Unified gap-safe `confirmations()` and `straddles_pre_onset_alarm()` in `compare.py` (reused by `compare_common.py`), aligned both on `confirmation_delay_s` + `first_flag_delay_s`, added `straddled_false_alarm` and `clean_detected`, and exported `false_alarm_decided`, `recall_decided`, and `decision_coverage` while preserving `ver 2`'s `<repo>/outputs/` paths, legacy folder fallback, and full compatibility with `compare_starts.py`.
- **Tests:** 8 regression & end-to-end tests in `main-detection/tests/test_compare.py`.

### 4. `main-detection/Hoque/` & `make_scenarios.py` — Input Validation, Gap Safety & Edge-Case Guards
- **Fix in `Hoque/binary_delta.py` & `binary_delta_healthy_probe.py`:**
  - Added `_validate_and_segment()` (finite/strictly-increasing timestamp validation + gap-free windowing compatible with both 10 kHz GPVS recordings and synthetic unit-test rates).
  - Guarded empty `base_rows` in delta mode (preventing silent `NaN` propagation), empty crops in `waveform_windows()` / `score_scenarios()`, and single-class `roc_auc_score` in `metrics()` while preserving `ver 2`'s `precision`, `precision_normal`, decoupled train/evaluate-only CLI, and module-level `DEVICE` patching.
  - Added optional `--device {auto,cpu,cuda}` CLI override via `resolve_device()`.
- **Fix in `make_scenarios.py`:** Added defensive `start < 0.0` guard alongside `end - start < 1.0` and empty-table print guard.
- **Tests:** 12 regression tests in `main-detection/tests/test_features_and_hoque.py` (plus upstream's 9 parametrized tests in `test_independent_workflows.py`).

### 5. `leakage/` — Repair Broken Default Paths, Zero-Onset & Gap-Safe Windowing
- **Fix in `leakage/core/e_b.py` & `g.py`:** Updated default paths to `data/CSV_Files` and `outputs/mmd_onset/gpvs_13ch_no_warmup`, replaced falsy `if on:` with `if on is not None:`, and added gap-safe `_feats_segmented()`.
- **Tests:** 3 regression tests added to `leakage/tests/test_g.py` (15 total).

### 6. Automated Verification & Machine-Checked Lean 4.16.0 Proofs
- Added `run_tests.py` executing all repository test suites (runs `pytest -v` across all 5 test files when `pytest` is installed, with a stdlib fallback for the 4 zero-dependency suites).
- Added `formal_verification/` containing 60 machine-checked Lean 4.16.0 theorems (`28` pre-fix counterexamples + `32` post-fix invariant proofs; 0 warnings, 0 `sorryAx`, 0 `native_decide`).
