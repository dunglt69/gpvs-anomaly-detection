"""ARCHIVE (not reported as own result). Record identity from fixed recording prefixes, chosen without the onset.
Already shown by Raszka & Grycz (2026), probe S1 [raszka_2026_23646443]; the paper cites it instead.
Engine: core/g.py (prefix section). Output: results/archive/prefix_identity/
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import entry  # noqa: E402
import g  # noqa: E402

if __name__ == '__main__':
    entry.run_g('archive', 'prefix_identity', ['prefix'], list(g.FEATURE_SETS), [])
