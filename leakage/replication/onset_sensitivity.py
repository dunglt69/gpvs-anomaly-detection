"""REPLICATION. Sensitivity of the record-identity result to the onset (shift) and guard band, all descriptors.

Prior work: the onset-shift and guard-band sweep of Hoque (2026), code/07_sensitivity.py [hoque_2026_24170184],
applied there to cross-mode classification. Here the same principle is applied to record identity.
Engine: core/g.py (sensitivity section, identity part only). Output: results/replication/onset_sensitivity/
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import entry  # noqa: E402

if __name__ == '__main__':
    entry.run_g('replication', 'onset_sensitivity', ['sensitivity'], ['all'], [])
