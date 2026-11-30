# Kết quả phát hiện lỗi GPVS với onset MMD

Trên bản ghi gốc, MELD-CNN đạt F1 lớp lỗi cao nhất ở cả hai hướng kiểm tra. Khi gộp toàn bộ cửa sổ khỏe, MELD-CNN báo nhầm 2,52%, Houqe (Delta) báo nhầm 14,32% và Houqe (Raw) báo nhầm 54,21%.

Các bảng in đậm giá trị tốt nhất trong cùng hướng và kịch bản. F1, precision và recall lấy giá trị cao nhất. Tỷ lệ báo nhầm (FPR) lấy giá trị thấp nhất.

## Dữ liệu và cách chấm

L là chế độ IPPT và M là chế độ MPPT. Mỗi hướng dùng một chế độ để huấn luyện và chế độ còn lại để kiểm tra. Dữ liệu GPVS-Faults có 13 tín hiệu ở 10 kHz. Tập đánh giá gồm F0, F1, F2, F3, F5, F6 và F7 của mỗi chế độ. Dữ liệu được giữ từ mẫu đầu. Nhãn dùng cột `Time` của 12 mốc do `mmd_onset` tìm được. [Mốc onset](outputs/mmd_no_warmup/onsets.csv) · [Cấu hình MMD](outputs/mmd_no_warmup/mmd_onset_config.yaml)

Cửa sổ đánh giá dài 20 ms, bước 20 ms. Nhãn khỏe áp dụng cho F0 và các cửa sổ có tâm trước onset. Mỗi cửa sổ có xác suất lỗi từ 0,5 trở lên được tính là báo lỗi. Cách chấm tính cửa sổ chưa có quyết định là khỏe. MELD-CNN cần đủ 32 bước đặc trưng. Hai biến thể Houqe cùng bắt đầu huấn luyện và dự đoán trên cửa sổ có tâm từ giây thứ 3.

Các lượt huấn luyện và kiểm thử chạy trên CPU với seed 0–4 ở cả hai hướng. MELD-CNN dùng 60 epoch và hiệu chỉnh đặc trưng từ F0 của chế độ nguồn. Hai biến thể Houqe dùng cùng CNN nhị phân, 15 epoch và chuẩn hóa theo tập huấn luyện nguồn. Houqe (Raw) dùng trực tiếp dạng sóng. Houqe (Delta) trừ tham chiếu theo kênh từ ba giây đầu của từng đoạn trước khi chuẩn hóa. [Log Houqe (Raw)](outputs/mmd_no_warmup/logs/Houqe_Raw.log)

## Kết quả trên bản ghi gốc

Huấn luyện và bảng chỉ số này loại các cửa sổ có tâm cách onset dưới 0,5 giây. F1, precision, recall và tỷ lệ báo nhầm cửa sổ khỏe (FPR) được tính theo từng seed rồi lấy trung bình. [Chỉ số từng seed](outputs/mmd_no_warmup/comparison/windows_per_seed.csv)

| Train → test | Mô hình | F1 lớp lỗi | Precision | Recall | FPR |
|---|---|---:|---:|---:|---:|
| L→M | MELD-CNN | **0,948** | **0,933** | **0,965** | **2,4%** |
| L→M | Houqe (Delta) | 0,920 | 0,925 | 0,933 | 3,2% |
| L→M | Houqe (Raw) | 0,522 | 0,363 | 0,950 | 57,1% |
| M→L | MELD-CNN | **0,925** | **0,942** | **0,910** | **2,1%** |
| M→L | Houqe (Delta) | 0,592 | 0,589 | 0,678 | 24,7% |
| M→L | Houqe (Raw) | 0,491 | 0,471 | 0,778 | 49,2% |

Các checkpoint MELD-CNN và dự đoán của ba mô hình được lưu theo hướng và seed. [MELD-CNN](outputs/mmd_no_warmup/E1/) · [Houqe (Delta)](outputs/mmd_no_warmup/Hoque/binary_delta/) · [Houqe (Raw)](outputs/mmd_no_warmup/Hoque/binary_raw/)

## Báo nhầm trên F0 và phần khỏe trước onset

Phép đo này dùng toàn bộ cửa sổ F0 và toàn bộ cửa sổ có tâm trước onset của F1, F2, F3, F5, F6 và F7 trên bản ghi gốc. Mỗi ô ghi số báo nhầm trên số cửa sổ khỏe, gộp theo 5 seed dùng cùng tập test. [Bảng tổng hợp](outputs/mmd_no_warmup/comparison/healthy_fp_summary.csv) · [Từng bản ghi và seed](outputs/mmd_no_warmup/comparison/healthy_fp_by_recording_and_seed.csv)

| Train → test | Mô hình | F0 | Phần khỏe trước onset | Tổng |
|---|---|---:|---:|---:|
| L→M | MELD-CNN | **47/3.525 (1,33%)** | 468/13.515 (3,46%) | **515/17.040 (3,02%)** |
| L→M | Houqe (Delta) | 383/3.525 (10,87%) | **196/13.515 (1,45%)** | 579/17.040 (3,40%) |
| L→M | Houqe (Raw) | 1.675/3.525 (47,52%) | 8.224/13.515 (60,85%) | 9.899/17.040 (58,09%) |
| M→L | MELD-CNN | **0/3.590 (0,00%)** | **346/13.530 (2,56%)** | **346/17.120 (2,02%)** |
| M→L | Houqe (Delta) | 976/3.590 (27,19%) | 3.336/13.530 (24,66%) | 4.312/17.120 (25,19%) |
| M→L | Houqe (Raw) | 1.771/3.590 (49,33%) | 6.849/13.530 (50,62%) | 8.620/17.120 (50,35%) |
| Gộp | MELD-CNN | **47/7.115 (0,66%)** | **814/27.045 (3,01%)** | **861/34.160 (2,52%)** |
| Gộp | Houqe (Delta) | 1.359/7.115 (19,10%) | 3.532/27.045 (13,06%) | 4.891/34.160 (14,32%) |
| Gộp | Houqe (Raw) | 3.446/7.115 (48,43%) | 15.073/27.045 (55,73%) | 18.519/34.160 (54,21%) |

Trên F0, MELD-CNN có FPR thấp nhất ở cả hai hướng. Houqe (Delta) có FPR thấp nhất ở phần khỏe trước onset theo hướng L→M, với 1,45%. Khi loại vùng ±0,5 giây quanh onset, FPR gộp là 2,24% với MELD-CNN, 14,00% với Houqe (Delta) và 53,15% với Houqe (Raw).

## Kịch bản cắt đoạn trên chế độ đích

Có 89 đoạn test, gồm bản ghi gốc và các đoạn cắt có ít nhất 1 giây dữ liệu. Các đoạn có lỗi được cắt để onset xuất hiện sau 0,5 đến 3 giây hoặc để lỗi đã xuất hiện khi đoạn bắt đầu (`faulty_start`). Các đoạn khỏe (`healthy_start`) lấy từ F0, bắt đầu ở giây 2, 5 hoặc 8. [Danh sách đoạn](outputs/mmd_no_warmup/scenarios.csv)

Bảng ghi recall trên các kịch bản có lỗi và FPR của kịch bản bắt đầu khỏe. Chỉ số được tính theo cửa sổ, lấy trung bình qua các seed và áp dụng vùng loại trừ ±0,5 giây quanh onset. [Chỉ số theo mọi kịch bản](outputs/mmd_no_warmup/comparison/window_summary.csv)

| Kịch bản | L→M MELD-CNN | L→M Houqe (Delta) | L→M Houqe (Raw) | M→L MELD-CNN | M→L Houqe (Delta) | M→L Houqe (Raw) |
|---|---:|---:|---:|---:|---:|---:|
| Onset sau 0,5 s | 46,4% | 32,6% | **52,4%** | **45,1%** | 31,2% | 43,0% |
| Onset sau 1 s | 58,7% | 38,1% | **63,1%** | **59,8%** | 36,7% | 51,3% |
| Onset sau 1,5 s | **76,5%** | 48,6% | 73,7% | **71,7%** | 44,2% | 59,8% |
| Onset sau 2 s | **85,3%** | 60,8% | 84,3% | **77,8%** | 51,9% | 68,5% |
| Onset sau 3 s | 94,8% | 73,0% | **95,0%** | **86,0%** | 61,7% | 77,8% |
| Lỗi có sẵn khi bắt đầu | **36,9%** | 23,1% | 31,8% | **30,9%** | 21,3% | 24,4% |
| Bắt đầu khỏe (FPR) | 0,7% | **0,0%** | 39,4% | **0,3%** | 16,4% | 42,0% |
