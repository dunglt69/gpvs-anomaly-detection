# Phát hiện lỗi nhị phân giữa IPPT và MPPT

MELD-CNN dùng đủ 13 tín hiệu GPVS-Faults từ mẫu đầu tiên và dùng onset từ `mmd_onset` để gán nhãn. L là IPPT và M là MPPT. Mỗi hướng huấn luyện trên một chế độ và kiểm tra trên chế độ còn lại, với seed 0–4. Tập dữ liệu gồm F0, F1, F2, F3, F5, F6 và F7 của mỗi chế độ.

## Kết quả lượt đối chiếu trước

F1 lớp lỗi được tính trên các cửa sổ 20 ms của bản ghi đích gốc rồi lấy trung bình qua năm seed. Huấn luyện và bảng này loại cửa sổ có tâm cách onset dưới 0,5 giây. Một cửa sổ có xác suất lỗi từ 0,5 trở lên được tính là báo lỗi. Số in đậm là F1 cao nhất của từng hướng.

| Huấn luyện → kiểm tra | MELD-CNN | Hoque (Delta) | Hoque (Raw) |
|---|---:|---:|---:|
| L→M | **0,948** | 0,920 | 0,522 |
| M→L | **0,925** | 0,592 | 0,491 |

Mười checkpoint MELD-CNN được lưu cục bộ cùng dự đoán và chỉ số từng seed trong `main-detection/outputs/mmd_no_warmup/E1/`. [Báo cáo đầy đủ](RESULTS_MMD.md) · [Chi tiết mô hình](docs.md)

## Huấn luyện lại và so sánh theo thời điểm dự đoán

Với dữ liệu và mốc MMD đã chuẩn bị, chạy từ thư mục gốc của repo.

```sh
python main-detection/retrain.py
```

Lệnh huấn luyện MELD-CNN, Hoque (Raw) và Hoque (Delta) trên CPU theo hai hướng IPPT ↔ MPPT, với seed 0–4. Hoque (Raw) dùng từ cửa sổ 20 ms hoàn chỉnh đầu tiên. MELD-CNN cần đủ 32 bước đặc trưng và dự đoán lần đầu ở khoảng 0,34 giây trên lưới 20 ms. Hoque (Delta) dự đoán ở cửa sổ đầu tiên sau 3 giây tham chiếu.

`RESULTS.md` trong thư mục kết quả có bảng chấm từ cửa sổ đầu tiên từng mô hình có dự đoán và bảng chấm trên cùng các cửa sổ có tâm từ giây thứ 3. Hai bảng dùng onset MMD và vùng loại trừ 0,5 giây mỗi phía. CSV lưu chỉ số từng seed và từng kịch bản.

Lượt đầu ghi vào `main-detection/outputs/mmd_model_start/`. Các lượt sau tự thêm hậu tố `_v2`, `_v3` hoặc dùng thư mục mới qua `--output-dir`. [Mã huấn luyện lại](retrain.py) · [Mã tạo bảng](compare_starts.py) · [Hai bảng kết quả](RESULTS_MMD.md#lượt-huấn-luyện-lại-theo-thời-điểm-có-dự-đoán)

## Cài đặt và chạy lại

Cài thư viện và đặt dữ liệu theo [README chính](../README.md). MELD-CNN và hai baseline cùng đọc mốc của lượt MMD giữ dữ liệu từ mẫu đầu tại `outputs/mmd_onset/gpvs_13ch_no_warmup/onsets/`.

Để chuẩn bị dữ liệu từ đầu, chạy các lệnh sau từ thư mục gốc của repo.

```sh
python -m mmd_onset.run
python main-detection/make_scenarios.py
```

Cấu hình MELD-CNN dùng CPU. `train.py` huấn luyện các seed còn thiếu checkpoint. `scenarios.py` chấm 89 đoạn đích bằng các checkpoint đã lưu.

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python main-detection/E1/train.py
python main-detection/E1/scenarios.py
```

Dùng `python main-detection/compare.py` để tính lại các bảng chính từ dự đoán đã lưu. [Hướng dẫn chạy Hoque (Delta) và Hoque (Raw)](Hoque/README.md)

| Đầu ra trong `outputs/mmd_no_warmup/` | Nội dung |
|---|---|
| `E1/` | Checkpoint, lịch sử huấn luyện, dự đoán và chỉ số từng seed của MELD-CNN |
| `Hoque/binary_delta/` | Dự đoán và chỉ số của Hoque (Delta) |
| `Hoque/binary_raw/` | Dự đoán và chỉ số của Hoque (Raw) |
| `comparison/` | Chỉ số tổng hợp và bảng báo nhầm |
| `scenarios.csv` | Danh sách 89 đoạn kiểm tra |
