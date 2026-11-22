"""ARCHIVE (not used in the paper). Leave-one-record-out normal/fault detection with and without level-channel
means. Not reported: holding out a recording also holds out its fault type (one recording per type and mode).
Engine: core/e_b.py. Output: results/archive/e_control.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import entry  # noqa: E402
import e_b  # noqa: E402

if __name__ == '__main__':
    e_b.exp_E_control(e_b.load()).to_csv(entry.RESULTS / 'archive/e_control.csv', index=False)
