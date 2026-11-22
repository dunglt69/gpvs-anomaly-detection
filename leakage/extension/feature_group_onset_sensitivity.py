"""EXTENSION (this work). Onset-shift/guard-band robustness of the feature-group ablation (identity part).

Engine: core/g.py (sensitivity section, identity only, feature groups other than 'all').
Output: results/extension/feature_group_onset_sensitivity/
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import entry  # noqa: E402
import g  # noqa: E402

if __name__ == '__main__':
    entry.run_g('extension', 'feature_group_onset_sensitivity', ['sensitivity'],
                [s for s in g.FEATURE_SETS if s != 'all'], [])
