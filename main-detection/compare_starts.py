"""Compare available predictions at each model's start and on shared windows from 3 s."""
import argparse
from pathlib import Path

import compare
from compare_common import common_windows

GROUPS = ['direction', 'scenario', 'model']
METRICS = {
    'f1': 'F1 lớp lỗi',
    'precision': 'Precision',
    'recall': 'Recall',
    'false_alarm': 'FPR',
}
DIRECTIONS = {'L_to_M': 'IPPT → MPPT', 'M_to_L': 'MPPT → IPPT'}


def summarize(windows, output, name):
    scores = compare.window_metrics(windows)
    keys = [*GROUPS, 'seed']
    counts = windows.loc[~windows.near_onset].groupby(keys).label.agg(
        windows='size', fault_windows='sum',
    )
    scores = scores.merge(counts.reset_index(), on=keys, validate='one_to_one')
    scores.to_csv(output / f'{name}_windows_per_seed.csv', index=False)
    means = scores.groupby(GROUPS)[[*compare.WINDOW_METRIC_COLS, 'windows', 'fault_windows']].mean()
    stds = scores.groupby(GROUPS)[compare.WINDOW_METRIC_COLS].std().add_suffix('_std')
    summary = means.join(stds)
    summary.to_csv(output / f'{name}_window_summary.csv')
    return summary.reset_index()


def table(summary):
    original = summary.loc[summary.scenario.eq('original')]
    columns = ['Hướng train → test', 'Mô hình', 'Số cửa sổ', *METRICS.values()]
    rows = [columns, ['---', '---', *['---:'] * (len(columns) - 2)]]
    for direction, label in DIRECTIONS.items():
        group = original.loc[original.direction.eq(direction)].set_index('model')
        best = group[list(METRICS)].max()
        best['false_alarm'] = group.false_alarm.min()
        for model in compare.MODELS:
            result = group.loc[model]
            cells = [label, model, f'{result.windows:.0f}']
            for metric in METRICS:
                value = result[metric]
                formatted = f'{value:.1%}' if metric == 'false_alarm' else f'{value:.3f}'
                text = formatted.replace('.', ',')
                cells.append(f'**{text}**' if value == best[metric] else text)
            rows.append(cells)
    return '\n'.join(f'| {" | ".join(row)} |' for row in rows)


def healthy_table(own_start, from_three):
    rows = [
        ['Hướng train → test', 'Mô hình', 'FPR từ lúc có dự đoán', 'FPR chung từ 3 s'],
        ['---', '---', '---:', '---:'],
    ]
    summaries = [frame.loc[frame.scenario.eq('healthy_start')] for frame in (own_start, from_three)]
    for direction, label in DIRECTIONS.items():
        rates = [frame.loc[frame.direction.eq(direction)].set_index('model').false_alarm
                 for frame in summaries]
        for model in compare.MODELS:
            cells = [label, model]
            for rate in rates:
                if model not in rate:
                    cells.append('—')
                    continue
                formatted = f'{rate[model]:.1%}'.replace('.', ',')
                cells.append(f'**{formatted}**' if rate[model] == rate.min() else formatted)
            rows.append(cells)
    return '\n'.join(f'| {" | ".join(row)} |' for row in rows)


def write_comparison(run_dir):
    predictions = compare.load(compare.model_paths(run_dir))
    raw = predictions.loc[predictions.model.eq('Hoque (Raw)')]
    if not raw.decided.all() or raw.p_fault.isna().any():
        raise ValueError('Hoque (Raw) must have a prediction from the first complete window. '
                         'Train and evaluate Raw with --raw-from-start, or run retrain.py.')
    available = predictions.loc[predictions.decided & predictions.p_fault.notna()]
    shared = common_windows(predictions)
    output = run_dir / 'comparison'
    output.mkdir(parents=True, exist_ok=True)
    own_start = summarize(available, output, 'model_start')
    from_three = summarize(shared, output, 'from_3s')
    healthy_pieces = predictions.loc[predictions.scenario.eq('healthy_start'),
                                     ['direction', 'piece', 'recording']].drop_duplicates()
    n_f0 = healthy_pieces.recording.str.startswith('F0').sum()
    n_prefault = len(healthy_pieces) - n_f0

    report = run_dir / 'RESULTS.md'
    report.write_text(
        '# So sánh MELD-CNN, Hoque (Delta) và Hoque (Raw)\n\n'
        'Hai bảng tổng hợp trên các bản ghi đích gốc qua seed 0–4 ở mỗi hướng. '
        'Mỗi mô hình huấn luyện trên một chế độ và kiểm tra trên chế độ còn lại. '
        'Nhãn dùng onset MMD từ dữ liệu giữ từ mẫu đầu. Mốc của mỗi đoạn được tính '
        'theo timestamp của mẫu đầu tiên trong đoạn. Cửa sổ có tâm cách onset dưới '
        '0,5 giây được loại khi huấn luyện và chấm điểm. Ngưỡng xác suất lỗi là 0,5. '
        'Số in đậm là kết quả tốt nhất theo hướng và chỉ số. FPR càng thấp càng tốt.\n\n'
        '## Từ cửa sổ đầu tiên có dự đoán\n\n'
        'Hoque (Raw) bắt đầu sau cửa sổ 20 ms đầu tiên, MELD-CNN sau khoảng 0,36 giây '
        'trên lưới 20 ms khi có đủ 32 bước đặc trưng. Hoque (Delta) dự đoán ở cửa sổ '
        'đầu tiên sau 3 giây tham chiếu. '
        'Mỗi mô hình được huấn luyện và chấm trên các cửa sổ đáp ứng điều kiện của mình.\n\n'
        f'{table(own_start)}\n\n'
        '## Cùng chấm từ giây thứ 3\n\n'
        'Bảng dùng cùng các mô hình đã huấn luyện. Cửa sổ được chấm nếu tâm nằm từ giây '
        'thứ 3 và cả ba mô hình có dự đoán trên cửa sổ đó.\n\n'
        f'{table(from_three)}\n\n'
        '## Tỷ lệ báo nhầm trên các đoạn khỏe\n\n'
        f'Tập đánh giá gồm {n_f0} đoạn F0 và {n_prefault} đoạn khỏe trước onset '
        'từ các bản ghi đích.\n\n'
        f'{healthy_table(own_start, from_three)}\n\n'
        '[Từng kịch bản từ lúc có dự đoán](comparison/model_start_window_summary.csv) · '
        '[Từng kịch bản từ giây thứ 3](comparison/from_3s_window_summary.csv)\n',
        encoding='utf-8',
    )
    print(f'Comparison: {report}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, nargs='?', default=compare.RUN_DIR)
    write_comparison(parser.parse_args().run_dir)
