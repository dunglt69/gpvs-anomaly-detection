# Phát hiện lỗi nhị phân giữa IPPT và MPPT

MELD-CNN dùng đủ 13 tín hiệu GPVS-Faults với **130 kênh đặc trưng nhân quả không mask** (`warmup_seconds = 0,025 s`, dự đoán đầu tiên ở **0,36 s**) và dùng onset từ `mmd_onset` để gán nhãn. L là IPPT và M là MPPT. Mỗi hướng huấn luyện trên một chế độ và kiểm tra trên chế độ còn lại, với seed 0–4 trên **CPU (`--device cpu`)**. Tập dữ liệu gồm F0, F1, F2, F3, F5, F6 và F7 của mỗi chế độ.

## Kết quả chuẩn hóa trên CPU (5 seeds `0..4`, 68 đoạn primary)

F1 lớp lỗi được tính trên các cửa sổ 20 ms **đã ra quyết định** của bản ghi đích gốc (loại vùng guard ±0,5 s quanh onset, ngưỡng `p_fault ≥ 0,5`, trung bình `mean ± std` qua 5 seed). Số in đậm là tốt nhất ở từng hướng.

| Hướng train → test | MELD-CNN (`130ch`, `adj-FD`) | `SimpleDiff` *(cùng CNN `130ch`)* | `ZeroPattern` *(chẩn đoán zero-fill)* | Hoque (Delta) | Hoque (Raw) |
|---|---:|---:|---:|---:|---:|
| **L→M (F1 gốc)** | **0,9452 ± 0,0155** | 0,9464 ± 0,0078 | 0,4613 ± 0,0179 | 0,8724 ± 0,0727 | 0,4106 ± 0,0206 |
| **M→L (F1 gốc)** | **0,9262 ± 0,0233** | 0,8243 ± 0,0496 | 0,4514 ± 0,0426 | 0,6040 ± 0,0674 | 0,4446 ± 0,0457 |
| **L→M (Early ≤ 2 s Missed)** | **16,7%** *(0,55 s)* | 44,4% *(0,39 s)* | 82,2% *(5,68 s)* | 51,1% *(1,55 s)* | 70,0% *(0,07 s, 0% clean)* |
| **M→L (Early ≤ 2 s Missed)** | **4,4%** *(0,38 s)* | 33,3% *(0,14 s)* | 85,6% *(6,25 s)* | 36,7% *(1,55 s)* | 50,0% *(0,07 s, 1,1% clean)* |

[Báo cáo CPU đầy đủ: kết quả chính, 78 đoạn bổ sung, Hoque onsets, 11 cấu hình ablation/control, các baseline bổ sung & hiệu năng](RESULTS_MMD.md) · [Chi tiết kiến trúc](docs.md)

## Cài đặt và chạy lại

Cài thư viện và đặt dữ liệu theo [README tiếng Việt](../README.vi.md#môi-trường-thực-nghiệm-chuẩn-mdpi--cài-đặt). Chạy các lệnh dưới đây từ thư mục gốc của repo. Mỗi bước là một lệnh độc lập và lưu vào thư mục riêng trong `outputs/` ở gốc repo.

| Thành phần | Đầu ra mặc định |
|---|---|
| MMD onset & các baseline CPD | `outputs/mmd_onset/gpvs_13ch_no_warmup/`, `outputs/mmd_onset/baselines/` |
| Tạo danh sách scenarios (`68` hoặc `78` đoạn) | `outputs/scenarios/scenarios.csv` |
| MELD-CNN (`130ch`, `adj-FD`) | `outputs/MELD-CNN/` |
| Hoque Delta / Hoque Raw | `outputs/Hoque-Delta/`, `outputs/Hoque-Raw/` |
| Component ablation + `SimpleDiff` / `ZeroPattern` | `outputs/ablation/` |
| Các baseline đối chứng bổ sung (`Standalone` vs `MELD`) | `outputs/baselines/` |
| So sánh các mô hình | `outputs/comparison/`, `outputs/RESULTS.md` |

### Tạo onset độc lập

```sh
python -m mmd_onset.run
python -m mmd_onset.sensitivity --baseline-run outputs/mmd_onset/gpvs_13ch_no_warmup
python -m mmd_onset.baselines
```

MMD chỉ đọc CSV gốc và ghi onset, điểm số, chẩn đoán và hình vào thư mục của mình. Lượt trùng tên nhận hậu tố `_v2`, `_v3`… Để dùng lượt đó cho các bước sau, truyền `--onset-dir outputs/mmd_onset/<tên-lượt>/onsets`.

### Huấn luyện từng mô hình độc lập (CPU)

Chỉ cần CSV gốc và các onset đã tạo. Các lệnh training không đọc hoặc tạo scenarios và không chạy mô hình khác. Mỗi mô hình lưu checkpoint, dự đoán trên bản ghi gốc, `metrics.json` theo hướng/seed và `summary.csv` trong thư mục riêng.

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

python main-detection/MELD-CNN/train.py --device cpu
python main-detection/Hoque/binary_delta.py --input delta --device cpu
python main-detection/Hoque/binary_delta.py --input raw --raw-from-start --device cpu
```

`--raw-from-start` cho Raw dự đoán từ cửa sổ 20 ms đầu tiên; bỏ cờ này để dùng mốc 3 giây. MELD-CNN dùng `warmup_seconds: 0.025` và dự đoán lần đầu ở **0,36 giây**; Hoque (Delta) dự đoán sau **3 giây** tham chiếu. `train.py` cũng hỗ trợ `--components`, `--drop-lag`, `--feature-dropout`, và `--score-kind {meld,simple_diff,zero_pattern}`.

Mỗi lệnh hỗ trợ `--output-dir`, `--data-dir`, `--onset-dir`, `--device {auto,cpu,cuda}`. Ví dụ chạy đối chứng `SimpleDiff`:

```sh
python main-detection/MELD-CNN/train.py --score-kind simple_diff --device cpu \
  --output-dir outputs/controls/SimpleDiff
```

### Tạo scenarios độc lập (`--suite primary` 68 đoạn hoặc `--suite supplementary` 78 đoạn)

```sh
# Bộ chính 68 đoạn (14 gốc, 36 lỗi sớm {1, 1.5, 2 s}, 18 đoạn khỏe):
python main-detection/make_scenarios.py --suite primary

# Bộ bổ sung 78 đoạn (14 gốc, 48 lỗi sớm {1, 1.5, 2, 3 s}, 10 pre_existing, 6 F0 khỏe):
python main-detection/make_scenarios.py --suite supplementary \
  --output outputs/scenarios/scenarios_supplementary.csv
```

### Chấm scenarios bằng checkpoint của từng mô hình

```sh
python main-detection/MELD-CNN/scenarios.py --device cpu
python main-detection/Hoque/binary_delta.py --input delta --device cpu --evaluate-only
python main-detection/Hoque/binary_delta.py --input raw --raw-from-start --device cpu --evaluate-only
```

`MELD-CNN/scenarios.py` tự khôi phục `components`, `score_kind`, và `warmup_seconds` từ checkpoint đã lưu trong khi neo trục `time_since_start` tại `0,0 s`.

### Chạy full Ablation, đối chứng cùng CNN & Các baseline bổ sung

```sh
# Full 9 biến thể MELD-CNN + 2 đối chứng cùng CNN (SimpleDiff, ZeroPattern):
python main-detection/MELD-CNN/ablation.py --include-controls --device cpu

# Các baseline đối chứng ghép cặp (LogReg, LightGBM, 1D-TCN, BiGRU, PatchTST, PCA, iForest, 1D-CAE)
# thống nhất 60 epoch cho các mạng học sâu chuỗi và xuất thêm baselines_common_window_summary.csv (>=0.36 s, >=3.0 s):
python main-detection/baselines.py --device cpu
```

## Huấn luyện lại trọn gói và so sánh theo thời điểm dự đoán

```sh
python main-detection/retrain.py --device cpu
python main-detection/compare_starts.py
```

`compare_starts.py` (gọi `compare.py` và `compare_common.py`) xuất `RESULTS.md` cùng các bảng CSV chi tiết trong `comparison/` (kèm `decision_coverage`, `clean_detected`, `straddled_false_alarm`, `first_flag_delay_s` và phục hồi xác nhận hậu-onset sau reset). [Báo cáo kết quả CPU đầy đủ](RESULTS_MMD.md)
