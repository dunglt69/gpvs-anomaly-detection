# Phát hiện lỗi nhị phân giữa IPPT và MPPT

MELD-CNN dùng đủ 13 tín hiệu GPVS-Faults từ mẫu đầu tiên và dùng onset từ `mmd_onset` để gán nhãn. L là IPPT và M là MPPT. Mỗi hướng huấn luyện trên một chế độ và kiểm tra trên chế độ còn lại, với seed 0–4. Tập dữ liệu gồm F0, F1, F2, F3, F5, F6 và F7 của mỗi chế độ.

## Kết quả lượt đối chiếu trước

F1 lớp lỗi được tính trên các cửa sổ 20 ms của bản ghi đích gốc rồi lấy trung bình qua năm seed. Huấn luyện và bảng này loại cửa sổ có tâm cách onset dưới 0,5 giây. Một cửa sổ có xác suất lỗi từ 0,5 trở lên được tính là báo lỗi. Số in đậm là F1 cao nhất của từng hướng.

| Huấn luyện → kiểm tra | MELD-CNN | Hoque (Delta) | Hoque (Raw) |
|---|---:|---:|---:|
| L→M | **0,948** | 0,920 | 0,522 |
| M→L | **0,925** | 0,592 | 0,491 |

Mười checkpoint MELD-CNN được lưu cục bộ cùng dự đoán và chỉ số từng seed trong `main-detection/outputs/mmd_no_warmup/MELD-CNN/`. [Báo cáo đầy đủ](RESULTS_MMD.md) · [Chi tiết mô hình](docs.md)

## Cài đặt và chạy lại

Cài thư viện và đặt dữ liệu theo [README tiếng Việt](../README.vi.md#cài-đặt-môi-trường). Chạy các lệnh dưới đây từ thư mục gốc của repo. Mỗi bước là một lệnh độc lập và lưu vào thư mục riêng trong `outputs/` ở gốc repo.

| Thành phần | Đầu ra mặc định |
|---|---|
| MMD onset | `outputs/mmd_onset/gpvs_13ch_no_warmup/` |
| Tạo danh sách scenarios | `outputs/scenarios/scenarios.csv` |
| MELD-CNN | `outputs/MELD-CNN/` |
| Hoque Delta | `outputs/Hoque-Delta/` |
| Hoque Raw | `outputs/Hoque-Raw/` |
| So sánh các mô hình | `outputs/comparison/`, `outputs/RESULTS.md` |

### Tạo onset độc lập

```sh
python -m mmd_onset.run
```

MMD chỉ đọc CSV gốc và ghi onset, điểm số, chẩn đoán và hình vào thư mục của mình. Lượt trùng tên nhận hậu tố `_v2`, `_v3`… Để dùng lượt đó cho các bước sau, truyền `--onset-dir outputs/mmd_onset/<tên-lượt>/onsets`.

### Huấn luyện từng mô hình độc lập

Chỉ cần CSV gốc và các onset đã tạo. Các lệnh training không đọc hoặc tạo scenarios và không chạy mô hình khác. Mỗi mô hình lưu checkpoint, dự đoán trên bản ghi gốc, `metrics.json` theo hướng/seed và `summary.csv` trong thư mục riêng.

```sh
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

python main-detection/MELD-CNN/train.py
python main-detection/Hoque/binary_delta.py --input delta
python main-detection/Hoque/binary_delta.py --input raw --raw-from-start
```

Các lệnh tự dùng CUDA GPU 0 khi có, còn bước tính đặc trưng MELD-CNN chạy trên CPU. Terminal hiển thị epoch/batch, loss, learning rate và thời gian còn lại. Bảng cuối gồm F1 mean, macro F1 mean, recall mean, precision mean (lớp lỗi) và precision normal mean (lớp khỏe), lấy trung bình theo seed ở từng hướng.

`--raw-from-start` cho Raw dự đoán từ cửa sổ 20 ms đầu tiên; bỏ cờ này để dùng mốc 3 giây như lượt đối chiếu cũ. Dùng cùng cờ khi chấm checkpoint. MELD-CNN cần đủ 32 bước đặc trưng và dự đoán lần đầu khoảng 0,34 giây; Delta dự đoán sau 3 giây tham chiếu.

Mỗi lệnh hỗ trợ `--output-dir`, `--data-dir`, `--onset-dir`. Đường dẫn CLI tương đối tính từ thư mục đang chạy; mặc định luôn tính từ vị trí repo. Ví dụ chạy Delta vào thư mục khác:

```sh
python main-detection/Hoque/binary_delta.py --input delta \
  --output-dir outputs/Hoque-Delta/run_2 \
  --onset-dir outputs/mmd_onset/gpvs_13ch_no_warmup_v2/onsets
```

MELD-CNN bỏ qua seed đã có checkpoint. Hoque huấn luyện lại và ghi vào thư mục đã chọn; dùng `--output-dir` mới để giữ kết quả lượt trước. Checkpoint cũ trong `main-detection/outputs/` vẫn có thể được chọn bằng `--output-dir`.

### Tạo scenarios độc lập

Bước này chỉ đọc CSV gốc và onset, không cần checkpoint hay chạy training. Tập mặc định có 68 đoạn: 14 bản ghi gốc, 36 đoạn có onset ở giây thứ 1, 1,5 hoặc 2 và 18 đoạn khỏe.

```sh
python main-detection/make_scenarios.py

# Tạo một tập khác trong thư mục riêng:
python main-detection/make_scenarios.py --output-dir outputs/scenarios/run_2 \
  --onset-dir outputs/mmd_onset/gpvs_13ch_no_warmup_v2/onsets
```

Lệnh hỗ trợ `--data-dir` và `--onset-dir`; `--output` ghi vào đường dẫn CSV chính xác thay cho `--output-dir`.

### Chấm scenarios bằng checkpoint của từng mô hình

```sh
python main-detection/MELD-CNN/scenarios.py
python main-detection/Hoque/binary_delta.py --input delta --evaluate-only
python main-detection/Hoque/binary_delta.py --input raw --raw-from-start --evaluate-only
```

Các lệnh chỉ đọc checkpoint và file `outputs/scenarios/scenarios.csv`, rồi lưu dự đoán vào `scenarios/` bên trong thư mục của từng mô hình. Không có training hoặc tạo scenarios tự động. Chọn checkpoint khác bằng `--output-dir`, danh sách đoạn khác bằng `--scenario-file`, CSV gốc khác bằng `--data-dir`.

## Huấn luyện lại và so sánh theo thời điểm dự đoán

Sau khi đã tạo onset và scenarios, có thể dùng lệnh tiện ích chạy cả ba mô hình, chấm scenarios rồi so sánh:

```sh
python main-detection/retrain.py
```

Lệnh vẫn lưu riêng từng mô hình như bảng trên; log nằm trong `logs/` của mỗi mô hình. Nó chỉ đọc onset và scenarios đã chuẩn bị, không tạo lại chúng. Chọn một gốc đầu ra khác bằng `--output-dir outputs/experiment_2`; các thư mục `MELD-CNN/`, `Hoque-Delta/`, `Hoque-Raw/` và `comparison/` nằm trong gốc đó. `--scenario-file`, `--onset-dir` và `--data-dir` chọn đầu vào.

Để tạo báo cáo từ các dự đoán đã lưu mà không training lại:

```sh
python main-detection/compare_starts.py
# Hoặc chọn gốc đầu ra khác:
python main-detection/compare_starts.py outputs/experiment_2
```

`RESULTS.md` có bảng chấm từ cửa sổ đầu tiên có dự đoán và bảng chấm trên cùng cửa sổ từ giây thứ 3. CSV chi tiết nằm trong `comparison/`. Lệnh so sánh cũng hỗ trợ cấu trúc thư mục lượt cũ khi truyền đường dẫn của lượt đó. [Hai bảng kết quả trước](RESULTS_MMD.md#lượt-huấn-luyện-lại-theo-thời-điểm-có-dự-đoán)
