# Phát hiện lỗi nhị phân giữa IPPT và MPPT

MELD-CNN dùng đủ 13 tín hiệu GPVS-Faults từ mẫu đầu tiên và dùng onset từ `mmd_onset` để gán nhãn. L là IPPT và M là MPPT. Mỗi hướng huấn luyện trên một chế độ và kiểm tra trên chế độ còn lại, với seed 0–4. Tập dữ liệu gồm F0, F1, F2, F3, F5, F6 và F7 của mỗi chế độ.

## Kết quả

F1 lớp lỗi được tính trên các cửa sổ 20 ms của bản ghi đích gốc rồi lấy trung bình qua năm seed. Huấn luyện và bảng này loại cửa sổ có tâm cách onset dưới 0,5 giây. Một cửa sổ có xác suất lỗi từ 0,5 trở lên được tính là báo lỗi. Số in đậm là F1 cao nhất của từng hướng.

| Huấn luyện → kiểm tra | MELD-CNN | Houqe (Delta) | Houqe (Raw) |
|---|---:|---:|---:|
| L→M | **0,948** | 0,920 | 0,522 |
| M→L | **0,925** | 0,592 | 0,491 |

Mười checkpoint MELD-CNN được lưu cùng dự đoán và chỉ số từng seed. [Checkpoint MELD-CNN](outputs/mmd_no_warmup/E1/) · [Báo cáo đầy đủ](RESULTS_MMD.md) · [Chi tiết mô hình](docs.md)

## Cài đặt và chạy lại

Cài thư viện và đặt dữ liệu theo [README chính](../README.md). Để chuẩn bị dữ liệu của lượt này từ đầu, chạy các lệnh sau từ thư mục gốc của repo.

```sh
python -m mmd_onset.run --warmup-seconds 0 --output-dir main-detection/outputs/mmd_no_warmup
python main-detection/make_scenarios.py
```

Cấu hình MELD-CNN dùng CPU. `train.py` huấn luyện các seed còn thiếu checkpoint. `scenarios.py` chấm 89 đoạn đích bằng các checkpoint đã lưu.

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python main-detection/E1/train.py
python main-detection/E1/scenarios.py
```

Dùng `python main-detection/compare.py` để tính lại các bảng chính từ dự đoán đã lưu. [Hướng dẫn chạy Houqe (Delta) và Houqe (Raw)](Hoque/README.md)

| Đầu ra trong `outputs/mmd_no_warmup/` | Nội dung |
|---|---|
| `E1/` | Checkpoint, lịch sử huấn luyện, dự đoán và chỉ số từng seed của MELD-CNN |
| `Hoque/binary_delta/` | Dự đoán và chỉ số của Houqe (Delta) |
| `Hoque/binary_raw/` | Dự đoán và chỉ số của Houqe (Raw) |
| `comparison/` | Chỉ số tổng hợp và bảng báo nhầm |
| `scenarios.csv` | Danh sách 89 đoạn kiểm tra |
| `mmd_onset/gpvs_13ch/onsets/` | Mốc onset cho từng bản ghi |
