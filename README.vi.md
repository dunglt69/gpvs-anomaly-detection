# Phát hiện bất thường trên GPVS-Faults

[English](README.md)

## Tóm tắt

Repo ước lượng thời điểm bắt đầu lỗi và đánh giá phát hiện lỗi nhị phân giữa IPPT và MPPT trên bộ dữ liệu GPVS-Faults gồm 13 kênh. Phương pháp maximum mean discrepancy (MMD) tạo mốc gán nhãn cho hai biến thể CNN của Hoque và MELD-CNN. MELD-CNN dùng đặc trưng nhân quả từ MMD, energy distance và so sánh với các đoạn trước đó. Khi chấm từ dự đoán đầu tiên của từng mô hình trên bản ghi gốc, MELD-CNN đạt F1 lớp lỗi 0,948 ở hướng IPPT → MPPT và 0,925 ở hướng MPPT → IPPT.

## mmd_onset

`mmd_onset` ước lượng một mốc bắt đầu lỗi cho từng bản ghi dựa trên tín hiệu khỏe cùng chế độ. Cấu hình mặc định giữ tín hiệu từ mẫu đầu tiên. Sau khi cài môi trường và chuẩn bị dữ liệu ở phần tiếp theo, chạy lệnh từ thư mục gốc của repo.

```bash
python -m mmd_onset.run
```

Lượt mặc định tạo CSV onset, bảng điểm và hình trong `outputs/mmd_onset/gpvs_13ch_no_warmup/`. Thí nghiệm nhị phân dùng cột `Time` trong CSV onset. Các mốc trong bảng tính bằng giây kể từ mẫu đầu của từng bản ghi. Cột `onset_t` của Hoque được quy đổi về cùng mốc thời gian. [Phương pháp MMD và đầu ra](mmd_onset/README.md) · [Mốc onset của Hoque](https://github.com/KhandokerSamiulHoque/gpvs-fault-detection/blob/fefea5a9caee329a17832448c32818b03782b09d/results/onsets.csv)

| Lỗi | MMD IPPT (s) | Hoque IPPT (s) | MMD MPPT (s) | Hoque MPPT (s) |
|---|---:|---:|---:|---:|
| F1 | 8,658944 | 8,669143 | 8,464054 | 8,469153 |
| F2 | 8,886397 | 8,901983 | 8,709326 | 8,729124 |
| F3 | 8,915716 | 8,929115 | 6,736324 | 6,469350 |
| F4 | — | — | — | — |
| F5 | 7,146661 | 7,169259 | 7,389519 | 7,409317 |
| F6 | 11,168875 | 11,208871 | 11,568810 | 11,588808 |
| F7 | 9,309017 | 9,329015 | 11,158790 | 11,168789 |

MMD xác nhận 12 mốc onset. F4 chưa có mốc được xác nhận ở cả hai chế độ, còn F0 là bản ghi tham chiếu khỏe.

## Cài đặt môi trường

Các lệnh Bash dưới đây đã được kiểm tra với Python 3.12.

```bash
git clone https://github.com/lmhtung/gpvs-anomaly-detection.git
cd gpvs-anomaly-detection
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Trong PowerShell, dùng `.\.venv\Scripts\Activate.ps1` để kích hoạt môi trường. Tải `CSV_Files.zip` và giải nén vào `data/` để các bản ghi nằm ở những đường dẫn như `data/CSV_Files/F0L.csv`. [Bộ dữ liệu GPVS-Faults v1 và giấy phép CC BY 4.0](https://data.mendeley.com/datasets/n76t439f65/1)

## Tái lập các baseline

Hoque (Raw) đưa dạng sóng 13 kênh vào CNN sau khi chuẩn hóa theo tập nguồn. Hoque (Delta) trừ thêm trung bình theo kênh của 3 giây đầu mỗi bản ghi hoặc đoạn test trước bước chuẩn hóa. Hai biến thể dùng chung kiến trúc CNN và được huấn luyện 15 epoch cho bài toán nhị phân. Raw dự đoán từ cửa sổ hoàn chỉnh 20 ms đầu tiên. Delta dự đoán sau khi có đủ 3 giây tham chiếu. [Chi tiết baseline Hoque](main-detection/Hoque/README.md)

Cả ba mô hình huấn luyện trên một chế độ và kiểm tra trên chế độ còn lại, theo cả hai hướng với seed 0–4. F0 và các cửa sổ có tâm trước onset mang nhãn khỏe. Cửa sổ có tâm từ onset trở đi mang nhãn lỗi. Huấn luyện và chấm điểm loại các cửa sổ có tâm cách onset dưới 0,5 giây. Cửa sổ được dự đoán có lỗi khi xác suất lỗi đạt ít nhất 0,5. F4 nằm ngoài tập đánh giá vì chưa có onset được xác nhận.

### Huấn luyện và đánh giá

Sau khi chạy `mmd_onset`, có thể huấn luyện từng baseline độc lập. Training chỉ dùng bản ghi gốc và onset đã lưu, không đọc hoặc tạo scenarios. Kết quả nằm riêng tại `outputs/Hoque-Raw/` và `outputs/Hoque-Delta/` ở gốc repo.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

python main-detection/Hoque/binary_delta.py --input raw --raw-from-start
python main-detection/Hoque/binary_delta.py --input delta

# Tạo danh sách đoạn độc lập, lưu vào outputs/scenarios/:
python main-detection/make_scenarios.py

# Chấm checkpoint đã lưu, không training lại:
python main-detection/Hoque/binary_delta.py --input raw --raw-from-start --evaluate-only
python main-detection/Hoque/binary_delta.py --input delta --evaluate-only
```

Tập scenarios có 14 bản ghi gốc, 36 đoạn có onset ở giây thứ 1, 1,5 hoặc 2 và 18 đoạn khỏe. Dự đoán được lưu vào `scenarios/` bên trong thư mục từng mô hình. Dùng `--output-dir` để chọn lượt khác; training và tạo scenarios hỗ trợ `--data-dir`, `--onset-dir`. Khi dùng lượt MMD khác, chỉ rõ thư mục `onsets/` của lượt đó. [Lệnh độc lập và cấu trúc đầu ra](main-detection/README.md#cài-đặt-và-chạy-lại)

### Kết quả trên các kịch bản

Các chỉ số được chấm từ dự đoán đầu tiên của từng mô hình rồi lấy trung bình qua năm seed. Kịch bản có lỗi ghi F1 lớp lỗi theo cửa sổ. Tập đoạn khỏe gộp 6 đoạn F0 và 12 đoạn trước onset của các bản ghi lỗi đích. Mỗi đoạn trước onset giữ dữ liệu từ mẫu đầu đến trước mốc cách onset 0,5 giây. Hàng đoạn khỏe ghi tỷ lệ báo nhầm (FPR). Số in đậm đánh dấu baseline có F1 cao hơn hoặc FPR thấp hơn trong từng hướng. L là IPPT và M là MPPT.

| Kịch bản | Chỉ số | L→M Raw | L→M Delta | M→L Raw | M→L Delta |
|---|---|---:|---:|---:|---:|
| Onset sau 1 s | F1 | **0,934** | 0,730 | **0,861** | 0,721 |
| Onset sau 1,5 s | F1 | **0,877** | 0,724 | **0,830** | 0,738 |
| Onset sau 2 s | F1 | **0,827** | 0,747 | **0,803** | 0,740 |
| Đoạn khỏe | FPR | 97,0% | **0,7%** | 55,0% | **32,3%** |

## MELD-CNN

MELD-CNN dùng CNN residual 1D với 140 đặc trưng qua 32 bước thời gian. Các đặc trưng nhân quả so sánh những đoạn kề nhau và những đoạn lùi về quá khứ. Mô hình hiệu chỉnh trên bản ghi khỏe của chế độ nguồn và chuẩn hóa theo tập huấn luyện nguồn. Dự đoán đầu tiên có ở khoảng 0,34 giây trên lưới đánh giá 20 ms. [Thiết kế mô hình](main-detection/docs.md) · [Sơ đồ tiền xử lý](main-detection/MELD-CNN/detail.md)

### Huấn luyện và đánh giá

MELD-CNN huấn luyện độc lập, lưu vào `outputs/MELD-CNN/`. Lệnh training lưu checkpoint sau 60 epoch cho từng seed và không cần scenarios. Lệnh chấm riêng đọc `outputs/scenarios/scenarios.csv` và checkpoint đã lưu.

```bash
python main-detection/MELD-CNN/train.py

python main-detection/MELD-CNN/scenarios.py
```

### Kết quả trên các kịch bản

| Kịch bản | Chỉ số | IPPT → MPPT | MPPT → IPPT |
|---|---|---:|---:|
| Onset sau 1 s | F1 | 0,740 | 0,744 |
| Onset sau 1,5 s | F1 | 0,866 | 0,830 |
| Onset sau 2 s | F1 | 0,920 | 0,866 |
| Đoạn khỏe | FPR | 2,0% | 1,9% |

## So sánh kết quả và kết luận

Sau khi cả ba mô hình đã có dự đoán scenarios, tạo báo cáo và CSV theo seed/kịch bản trong `outputs/comparison/`. Khi đã có onset và scenarios, có thể dùng `python main-detection/retrain.py` để chạy cả ba mô hình và đánh giá bằng một lệnh; đầu ra và log vẫn nằm riêng trong thư mục từng mô hình.

```bash
python main-detection/compare_starts.py
cat outputs/RESULTS.md
```

Bảng ghi F1 lớp lỗi trung bình trên bản ghi đích gốc. Cột đầu chấm từ cửa sổ đầu tiên từng mô hình có dự đoán. Cột dùng chung chấm trên cùng các cửa sổ có tâm từ giây thứ 3 và có dự đoán của cả ba mô hình. [Báo cáo có precision, recall và FPR](main-detection/RESULTS_MMD.md)

| Train → test | Mô hình | F1 từ dự đoán đầu tiên | F1 trên cửa sổ chung từ 3 s |
|---|---|---:|---:|
| IPPT → MPPT | MELD-CNN | **0,948** | **0,948** |
| IPPT → MPPT | Hoque (Raw) | 0,402 | 0,499 |
| IPPT → MPPT | Hoque (Delta) | 0,894 | 0,894 |
| MPPT → IPPT | MELD-CNN | **0,925** | **0,949** |
| MPPT → IPPT | Hoque (Raw) | 0,509 | 0,591 |
| MPPT → IPPT | Hoque (Delta) | 0,592 | 0,592 |

Trên các bản ghi gốc, MELD-CNN đạt F1 lớp lỗi cao nhất ở cả hai hướng với cả hai cách chấm. Trên tập đoạn khỏe gộp, Hoque (Delta) có FPR thấp nhất ở hướng IPPT → MPPT, còn MELD-CNN có FPR thấp nhất ở hướng MPPT → IPPT.

## Mã nguồn

- [Định vị onset bằng MMD](mmd_onset/) và [cấu hình](mmd_onset/config.yaml).
- [Các baseline Hoque](main-detection/Hoque/) và [mã huấn luyện nhị phân](main-detection/Hoque/binary_delta.py).
- [MELD-CNN](main-detection/MELD-CNN/), [huấn luyện](main-detection/MELD-CNN/train.py) và [chấm kịch bản](main-detection/MELD-CNN/scenarios.py).
- [Chạy toàn bộ thí nghiệm](main-detection/retrain.py), [tạo kịch bản](main-detection/make_scenarios.py) và [so sánh](main-detection/compare_starts.py).

Mã nguồn dùng giấy phép MIT. Mã CNN chuyển thể từ Hoque đi kèm thông báo bản quyền gốc. [Giấy phép của repo](LICENSE) · [Giấy phép CNN của Hoque](main-detection/Hoque/LICENSE)
