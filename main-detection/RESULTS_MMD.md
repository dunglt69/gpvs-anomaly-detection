# Kết quả phát hiện lỗi GPVS với onset MMD

Trên bản ghi gốc, MELD-CNN đạt F1 lớp lỗi cao nhất ở cả hai hướng kiểm tra. Khi gộp toàn bộ cửa sổ khỏe, MELD-CNN báo nhầm 2,52%, Hoque (Delta) báo nhầm 14,32% và Hoque (Raw) báo nhầm 54,21%.

Các bảng in đậm giá trị tốt nhất trong cùng hướng và kịch bản. F1, precision và recall lấy giá trị cao nhất. Tỷ lệ báo nhầm (FPR) lấy giá trị thấp nhất.

## Dữ liệu và cách chấm

L là chế độ IPPT và M là chế độ MPPT. Mỗi hướng dùng một chế độ để huấn luyện và chế độ còn lại để kiểm tra. Dữ liệu GPVS-Faults có 13 tín hiệu ở 10 kHz. Tập đánh giá gồm F0, F1, F2, F3, F5, F6 và F7 của mỗi chế độ. Dữ liệu được giữ từ mẫu đầu. Nhãn dùng cột `Time` của 12 mốc do `mmd_onset` tìm được. [Mốc onset và cách chạy MMD](../mmd_onset/README.md)

Cửa sổ đánh giá dài 20 ms, bước 20 ms. Nhãn khỏe áp dụng cho F0 và các cửa sổ có tâm trước onset. Mỗi cửa sổ có xác suất lỗi từ 0,5 trở lên được tính là báo lỗi. Cách chấm tính cửa sổ chưa có quyết định là khỏe. MELD-CNN cần đủ 32 bước đặc trưng. Hai biến thể Hoque cùng bắt đầu huấn luyện và dự đoán trên cửa sổ có tâm từ giây thứ 3.

Các lượt huấn luyện và kiểm thử chạy trên CPU với seed 0–4 ở cả hai hướng. MELD-CNN dùng 60 epoch và hiệu chỉnh đặc trưng từ F0 của chế độ nguồn. Hai biến thể Hoque dùng cùng CNN nhị phân, 15 epoch và chuẩn hóa theo tập huấn luyện nguồn. Hoque (Raw) dùng trực tiếp dạng sóng. Hoque (Delta) trừ tham chiếu theo kênh từ ba giây đầu của từng đoạn trước khi chuẩn hóa.

## Kết quả trên bản ghi gốc

Huấn luyện và bảng chỉ số này loại các cửa sổ có tâm cách onset dưới 0,5 giây. F1, precision, recall và tỷ lệ báo nhầm cửa sổ khỏe (FPR) được tính theo từng seed rồi lấy trung bình.

| Train → test | Mô hình | F1 lớp lỗi | Precision | Recall | FPR |
|---|---|---:|---:|---:|---:|
| L→M | MELD-CNN | **0,948** | **0,933** | **0,965** | **2,4%** |
| L→M | Hoque (Delta) | 0,920 | 0,925 | 0,933 | 3,2% |
| L→M | Hoque (Raw) | 0,522 | 0,363 | 0,950 | 57,1% |
| M→L | MELD-CNN | **0,925** | **0,942** | **0,910** | **2,1%** |
| M→L | Hoque (Delta) | 0,592 | 0,589 | 0,678 | 24,7% |
| M→L | Hoque (Raw) | 0,491 | 0,471 | 0,778 | 49,2% |

Checkpoint, dự đoán và chỉ số từng seed của lượt này được lưu cục bộ trong `main-detection/outputs/mmd_no_warmup/`.

## Báo nhầm trên F0 và phần khỏe trước onset

Phép đo này dùng toàn bộ cửa sổ F0 và toàn bộ cửa sổ có tâm trước onset của F1, F2, F3, F5, F6 và F7 trên bản ghi gốc. Mỗi ô ghi số báo nhầm trên số cửa sổ khỏe, gộp theo 5 seed dùng cùng tập test.

| Train → test | Mô hình | F0 | Phần khỏe trước onset | Tổng |
|---|---|---:|---:|---:|
| L→M | MELD-CNN | **47/3.525 (1,33%)** | 468/13.515 (3,46%) | **515/17.040 (3,02%)** |
| L→M | Hoque (Delta) | 383/3.525 (10,87%) | **196/13.515 (1,45%)** | 579/17.040 (3,40%) |
| L→M | Hoque (Raw) | 1.675/3.525 (47,52%) | 8.224/13.515 (60,85%) | 9.899/17.040 (58,09%) |
| M→L | MELD-CNN | **0/3.590 (0,00%)** | **346/13.530 (2,56%)** | **346/17.120 (2,02%)** |
| M→L | Hoque (Delta) | 976/3.590 (27,19%) | 3.336/13.530 (24,66%) | 4.312/17.120 (25,19%) |
| M→L | Hoque (Raw) | 1.771/3.590 (49,33%) | 6.849/13.530 (50,62%) | 8.620/17.120 (50,35%) |
| Gộp | MELD-CNN | **47/7.115 (0,66%)** | **814/27.045 (3,01%)** | **861/34.160 (2,52%)** |
| Gộp | Hoque (Delta) | 1.359/7.115 (19,10%) | 3.532/27.045 (13,06%) | 4.891/34.160 (14,32%) |
| Gộp | Hoque (Raw) | 3.446/7.115 (48,43%) | 15.073/27.045 (55,73%) | 18.519/34.160 (54,21%) |

Trên F0, MELD-CNN có FPR thấp nhất ở cả hai hướng. Hoque (Delta) có FPR thấp nhất ở phần khỏe trước onset theo hướng L→M, với 1,45%. Khi loại vùng ±0,5 giây quanh onset, FPR gộp là 2,24% với MELD-CNN, 14,00% với Hoque (Delta) và 53,15% với Hoque (Raw).

## Kịch bản cắt đoạn trên chế độ đích

Có 89 đoạn test, gồm bản ghi gốc và các đoạn cắt có ít nhất 1 giây dữ liệu. Các đoạn có lỗi được cắt để onset xuất hiện sau 0,5 đến 3 giây hoặc để lỗi đã xuất hiện khi đoạn bắt đầu (`faulty_start`). Các đoạn khỏe (`healthy_start`) lấy từ F0, bắt đầu ở giây 2, 5 hoặc 8.

Bảng ghi recall trên các kịch bản có lỗi và FPR của kịch bản bắt đầu khỏe. Chỉ số được tính theo cửa sổ, lấy trung bình qua các seed và áp dụng vùng loại trừ ±0,5 giây quanh onset.

| Kịch bản | L→M MELD-CNN | L→M Hoque (Delta) | L→M Hoque (Raw) | M→L MELD-CNN | M→L Hoque (Delta) | M→L Hoque (Raw) |
|---|---:|---:|---:|---:|---:|---:|
| Onset sau 0,5 s | 46,4% | 32,6% | **52,4%** | **45,1%** | 31,2% | 43,0% |
| Onset sau 1 s | 58,7% | 38,1% | **63,1%** | **59,8%** | 36,7% | 51,3% |
| Onset sau 1,5 s | **76,5%** | 48,6% | 73,7% | **71,7%** | 44,2% | 59,8% |
| Onset sau 2 s | **85,3%** | 60,8% | 84,3% | **77,8%** | 51,9% | 68,5% |
| Onset sau 3 s | 94,8% | 73,0% | **95,0%** | **86,0%** | 61,7% | 77,8% |
| Lỗi có sẵn khi bắt đầu | **36,9%** | 23,1% | 31,8% | **30,9%** | 21,3% | 24,4% |
| Bắt đầu khỏe (FPR) | 0,7% | **0,0%** | 39,4% | **0,3%** | 16,4% | 42,0% |

## Lượt huấn luyện lại theo thời điểm có dự đoán

Hai bảng dùng kết quả kiểm tra trên bản ghi đích gốc, lấy trung bình qua seed 0–4 ở mỗi hướng. Các mô hình dùng onset MMD từ dữ liệu giữ từ mẫu đầu. Mốc onset của mỗi đoạn được tính theo timestamp của mẫu đầu tiên trong đoạn. Huấn luyện và chấm chỉ số loại cửa sổ có tâm cách onset dưới 0,5 giây. Ngưỡng xác suất lỗi là 0,5.

### Từ cửa sổ đầu tiên có dự đoán

Hoque (Raw) bắt đầu sau cửa sổ 20 ms đầu tiên, MELD-CNN sau khoảng 0,34 giây trên lưới 20 ms khi có đủ 32 bước đặc trưng. Hoque (Delta) dự đoán ở cửa sổ đầu tiên sau 3 giây tham chiếu. Mỗi mô hình được huấn luyện và chấm trên các cửa sổ đáp ứng điều kiện của mình.

| Hướng train → test | Mô hình | Số cửa sổ | F1 lớp lỗi | Precision | Recall | FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| IPPT → MPPT | MELD-CNN | 4229 | **0,948** | 0,933 | 0,965 | 2,5% |
| IPPT → MPPT | Hoque (Delta) | 3291 | 0,894 | **0,956** | 0,855 | **2,3%** |
| IPPT → MPPT | Hoque (Raw) | 4341 | 0,402 | 0,252 | **0,997** | 98,4% |
| MPPT → IPPT | MELD-CNN | 4331 | **0,925** | **0,942** | **0,910** | **2,2%** |
| MPPT → IPPT | Hoque (Delta) | 3393 | 0,592 | 0,589 | 0,678 | 36,4% |
| MPPT → IPPT | Hoque (Raw) | 4443 | 0,509 | 0,425 | 0,819 | 58,1% |

### Cùng chấm từ giây thứ 3

Bảng dùng cùng các mô hình đã huấn luyện. Cửa sổ được chấm nếu tâm nằm từ giây thứ 3 và cả ba mô hình có dự đoán trên cửa sổ đó.

| Hướng train → test | Mô hình | Số cửa sổ | F1 lớp lỗi | Precision | Recall | FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| IPPT → MPPT | MELD-CNN | 3291 | **0,948** | 0,933 | 0,965 | 3,5% |
| IPPT → MPPT | Hoque (Delta) | 3291 | 0,894 | **0,956** | 0,855 | **2,3%** |
| IPPT → MPPT | Hoque (Raw) | 3291 | 0,499 | 0,332 | **0,997** | 98,3% |
| MPPT → IPPT | MELD-CNN | 3393 | **0,949** | **0,992** | **0,910** | **0,4%** |
| MPPT → IPPT | Hoque (Delta) | 3393 | 0,592 | 0,589 | 0,678 | 36,4% |
| MPPT → IPPT | Hoque (Raw) | 3393 | 0,591 | 0,522 | 0,819 | 56,2% |

Khi chạy lại, bảng theo seed và theo kịch bản được tạo trong `main-detection/outputs/mmd_model_start/comparison/`. [Mã huấn luyện lại](retrain.py)
