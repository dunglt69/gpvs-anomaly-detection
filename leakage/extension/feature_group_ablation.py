"""EXTENSION (this work). Where the record identity lives: identity from pre-onset windows with feature groups
removed or isolated (mean Vpv only, without mean Vpv/Ipv, without the means of the seven level channels,
level-channel means only, level-channel standard deviations only, AC RMS only) and with every single feature.

Level channels: Ipv, Vpv, Vdc, Iabc, If, Vabc, Vf (named "DC" in the code; they include PMU magnitudes and
frequencies). Engine: core/e_b.py. Output: results/extension/feature_group_ablation.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import entry  # noqa: E402
import e_b  # noqa: E402

if __name__ == '__main__':
    sets = {k: v for k, v in e_b.SETS.items() if k != 'all'}
    frame = e_b.exp_E_identity(e_b.load(), sets, single_features=True)
    frame.to_csv(entry.RESULTS / 'extension/feature_group_ablation.csv', index=False)
    print(frame[~frame.feature_set.str.startswith('single:')].round(3).to_string(index=False))
