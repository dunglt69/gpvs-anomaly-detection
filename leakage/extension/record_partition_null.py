"""EXTENSION (this work). Record-partition null: every recording of a mode gets an arbitrary binary label that is
constant within the recording (all 7 one-vs-six and 35 three-vs-four partitions); a random forest is trained and
tested on a random split of the physically normal pre-onset windows. Only the random-split balanced accuracy is
reported; the leave-one-record-out score is archived (archive/b_loro.py).

Different from label shuffling (Hoque H1 shuffles window labels). Engine: core/e_b.py.
Output: results/extension/record_partition_null.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import entry  # noqa: E402
import e_b  # noqa: E402

if __name__ == '__main__':
    frame = e_b.exp_B(e_b.load(), loro_eval=False).drop(columns='loro_acc')
    frame.to_csv(entry.RESULTS / 'extension/record_partition_null.csv', index=False)
    print(frame.groupby(['mode', 'kind']).random_split_bal_acc.agg(['mean', 'min', 'max']).round(3))
