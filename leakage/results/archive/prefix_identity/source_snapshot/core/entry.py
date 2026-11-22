"""Helpers shared by the entry scripts: paths and a G runner with fixed section/feature choices."""
from pathlib import Path
import sys

LEAKAGE = Path(__file__).resolve().parents[1]
CORE = LEAKAGE / 'core'
RESULTS = LEAKAGE / 'results'
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))


def run_g(group, run_name, sections, feature_sets, control_feature_sets):
    """Run the unchanged G engine; empty feature lists switch the identity or LORO part off."""
    import g
    args = g.parse_args(['--output-root', str(RESULTS / group), '--run-name', run_name, '--sections', *sections])
    args.feature_sets = list(feature_sets)
    args.control_feature_sets = list(control_feature_sets)
    return g.run(args)
