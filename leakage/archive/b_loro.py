"""ARCHIVE (not used in the paper). Record-partition null with the leave-one-record-out score.

Not reported: LORO accuracy is not on the same scale as the random-split balanced accuracy, and in one-vs-six
partitions the training set can lose a class when its only recording is held out.
Engine: core/e_b.py. Output: results/archive/b_partitions_with_loro.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import entry  # noqa: E402
import e_b  # noqa: E402

if __name__ == '__main__':
    e_b.exp_B(e_b.load(), loro_eval=True).to_csv(entry.RESULTS / 'archive/b_partitions_with_loro.csv', index=False)
