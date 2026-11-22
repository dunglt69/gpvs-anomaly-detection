"""REPLICATION (principle). Thresholds set on held-out F0 blocks and checked on a separate F0 block.

Prior work: held-out threshold setting on the fault-free run, Hoque (2026), code/12_detection_heldout.py
[hoque_2026_24170184]. Here the principle is applied to our onset estimator (three F0 blocks, plus a deliberate
test-tuned negative control). Engine: core/g.py + core/g_calibration.py.
Output: results/replication/f0_heldout_calibration/
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import entry  # noqa: E402

if __name__ == '__main__':
    entry.run_g('replication', 'f0_heldout_calibration', ['calibration'], ['all'], [])
