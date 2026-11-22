"""ARCHIVE (not used in the paper). Onset-shift/guard-band sweep of the LORO normal/fault detection control.
Not reported for the same reason as archive/e_control.py. Engine: core/g.py (sensitivity, detection part only).
Output: results/archive/loro_detection/
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import entry  # noqa: E402
import g  # noqa: E402

if __name__ == '__main__':
    entry.run_g('archive', 'loro_detection', ['sensitivity'], [], list(g.CONTROL_SETS))
