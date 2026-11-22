# Leakage checks on GPVS-Faults

The checks justify the evaluation protocol of the cross-mode detectors (recording-disjoint split by operating
mode) and the design of their inputs. They are **not** claimed as a new contribution on leakage: the recording-
identity shortcut on GPVS-Faults was reported before. Code is therefore split by origin.

All labels use the boundaries exported by our onset estimator (`output/mmd_onset/gpvs_13ch/onsets/`); F4 has no
boundary and is excluded. Windows: non-overlapping 0.1 s, after the 0.5 s warm-up cut. Classifier: random forest.

## Layout

| Folder | Content |
|---|---|
| `core/` | Unchanged engines: `e_b.py` (E/B), `g.py` and `g_calibration.py` (G); `entry.py` (paths, G runner) |
| `replication/` | Checks that prior work already performed; re-implemented on our boundaries |
| `extension/` | Checks added by this work |
| `archive/` | Checks kept for reference but not reported in the paper (reason in each script) |
| `results/{replication,extension,archive}/` | Outputs of the corresponding scripts |
| `docs/` | Plan written before the runs (`plan_ebg.md`) and earlier result notes and overlap review |
| `tests/` | Tests of the G window grid, guard bands and F0 blocks |

## Origin of each check and what to cite

| Script | Check | Origin | Cite |
|---|---|---|---|
| `replication/prefault_identity.py` | Record identity from pre-onset windows, all descriptors, random and time-blocked splits | Hoque, experiment E2; Raszka & Grycz, probe S1 | `hoque_2026_24170184`, `raszka_2026_23646443` |
| `replication/onset_sensitivity.py` | Identity under onset shifts and guard bands | Principle of Hoque `code/07_sensitivity.py` (applied there to cross-mode classification) | `hoque_2026_24170184` |
| `replication/f0_heldout_calibration.py` | Thresholds from held-out F0 blocks, checked on another block | Principle of Hoque `code/12_detection_heldout.py` (here for the onset estimator) | `hoque_2026_24170184` |
| `extension/feature_group_ablation.py` | Identity with feature groups removed or isolated, and per single feature | This work | |
| `extension/feature_group_onset_sensitivity.py` | Robustness of the ablation to onset shift and guard band | This work | |
| `extension/record_partition_null.py` | Arbitrary binary labels constant within each recording (1-vs-6, 3-vs-4), random split | This work; differs from window-label shuffling (Hoque H1) | |
| `archive/prefix_identity.py` | Identity from fixed prefixes chosen without the onset | Raszka & Grycz, probe S1 (cited instead) | `raszka_2026_23646443` |
| `archive/b_loro.py` | Partition null scored leave-one-record-out | Not reported: different metric; 1-vs-6 can lose a training class | |
| `archive/e_control.py`, `archive/loro_detection.py` | LORO normal/fault detection by feature group | Not reported: holding out a recording also holds out its fault type | |

Also relevant to the positioning: the fuzzy k-NN study on GPVS-Faults that compares random and recording-grouped
splits (bibliographic entry still to be added).

"Level channels" in the paper = `Ipv`, `Vpv`, `Vdc`, `Iabc`, `If`, `Vabc`, `Vf` (called `DC` in the code; they include
PMU magnitudes and frequencies).

## Run

From `anomaly-detection/leakage/`, environment `anomaly` (Python 3.11, scikit-learn 1.9.1):
```
python replication/prefault_identity.py
python replication/onset_sensitivity.py
python replication/f0_heldout_calibration.py
python extension/feature_group_ablation.py
python extension/feature_group_onset_sensitivity.py
python extension/record_partition_null.py
python -m pytest -q tests
```
The G scripts write a new numbered folder (`_v2`, ...) instead of overwriting an existing one.

## Results before the split

`results/archive/pre_split/` holds the outputs of the single-folder code (`E_identity.csv`, `E_control.csv`,
`B_partitions.csv`, `G/gpvs_g/`; the notes in `docs/` refer to them by their old paths `results/...`). The split did
not change any number: re-running the old and the new code in the same environment gives identical tables for E, B,
E_control and all G parts, and the stored G run (Python 3.13, scikit-learn 1.8) differs from the re-run by at most
2.2e-16.
