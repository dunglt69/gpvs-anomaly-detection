"""REPLICATION. Record identity from physically normal pre-onset windows, all 20 descriptors, random and
time-blocked splits.

Prior work: Hoque (2026), experiment E2 [hoque_2026_24170184]; Raszka & Grycz (2026), probe S1
[raszka_2026_23646443]. Re-implemented here on the boundaries of our onset estimator.
Engine: core/e_b.py. Output: results/replication/prefault_identity.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import entry  # noqa: E402
import e_b  # noqa: E402

if __name__ == '__main__':
    frame = e_b.exp_E_identity(e_b.load(), {'all': e_b.SETS['all']}, single_features=False)
    frame.to_csv(entry.RESULTS / 'replication/prefault_identity.csv', index=False)
    print(frame.round(3).to_string(index=False))
