# Mô hình phát hiện lỗi MELD-CNN

MELD-CNN phân loại từng cửa sổ 20 ms thành khỏe hoặc lỗi. Thí nghiệm dùng đủ 13 tín hiệu ở 10 kHz của GPVS-Faults. Mỗi chế độ IPPT (L) hoặc MPPT (M) lần lượt làm nguồn huấn luyện, với chế độ còn lại làm đích kiểm tra. [Cấu hình MELD-CNN](MELD-CNN/config.yaml) · [Kết quả CPU, ablation & baselines](RESULTS_MMD.md)

## Dữ liệu và nhãn

- Dùng F0, F1, F2, F3, F5, F6 và F7 của mỗi chế độ. Các mốc gán nhãn là cột `Time` do `mmd_onset` xuất sau khi đồng bộ miền hiệu chuẩn F0 `_search_window()` (`t ≥ 0,5 s`).
- Cửa sổ đánh giá rộng 200 mẫu (20 ms), bước 200 mẫu. F0 và các cửa sổ có tâm trước onset mang nhãn 0. Cửa sổ có tâm từ onset trở đi mang nhãn 1.
- Cấu hình mặc định đặt `warmup_seconds: 0.025` để bỏ đúng `20 ms` đóng băng khởi tạo của virtual PMU đầu bản ghi/đoạn cắt, đồng thời giữ trục `time_since_start` neo tại `0,0 s`. Khi huấn luyện và tính F1 trên bản ghi gốc, loại các cửa sổ có tâm cách onset dưới 0,5 giây.

## Đặc trưng nhân quả (130 kênh sạch, không mask)

Mỗi descriptor lấy từ 200 mẫu, với bước 100 mẫu (10 ms). Với Ipv, Vpv, Vdc, Iabc, If, Vabc và Vf, descriptor gồm mean và std. Sáu tín hiệu pha ia, ib, ic, va, vb và vc dùng RMS và mean có dấu (tổng 26 chiều).

Các tham số chuẩn hóa descriptor, băng thông RBF và giá trị MMD cực đại được tính từ F0 nguồn kể từ giây 3. Chuẩn hóa theo median và 1,4826 × MAD, với sàn theo biên độ từng tín hiệu. Băng thông là trung vị khoảng cách giữa tối đa 512 descriptor đã chuẩn hóa.

Ở mỗi bước, MMD/Energy so sánh hai đoạn kề nhau kết thúc tại mép phải của descriptor. MMD trễ so sánh đoạn 1 giây hiện tại với đoạn 1 giây lùi về quá khứ. Các đặc trưng chỉ dùng mẫu đã quan sát tới mép phải của cửa sổ dự đoán.

| Nhóm đặc trưng | Ngữ cảnh | Số kênh | Thời điểm bắt đầu hợp lệ |
|---|---|---:|---|
| Gaussian MMD (`G`), trung bình ba băng thông RBF | 0,2 / 0,5 / 1 / 2 s mỗi phía | 52 | 0,4 / 1,0 / 2,0 / 4,0 s |
| Energy distance (`E`) | 0,04 / 0,08 / 0,16 s mỗi phía | 39 | 0,08 / 0,16 / 0,32 s |
| Gaussian MMD trễ (`L`) | Trễ 2 / 4 / 6 s (cửa sổ 1 s) | 39 | 3,0 / 5,0 / 7,0 s |
| **Tổng đầu vào CNN** | **Không đưa 10 kênh mask vào CNN** | **130** | Mask chỉ dùng nội bộ để chuẩn hóa và điền `0` |

Điểm MMD/Energy dùng V-statistic, sau đó lấy `log1p` của tỷ lệ với cực đại trên F0 nguồn. Scaler chuẩn hóa z-score chỉ tính trên các bước hợp lệ trong tập huấn luyện nguồn (có guard `count == 0`), dùng sàn std 0,1 và cắt về khoảng ±10. Đặc trưng thiếu ngữ cảnh được điền `0.0`; **10 mask tính hợp lệ không được nối vào đầu vào CNN** để triệt tiêu đường tắt đồng hồ tường minh. Mỗi đầu vào xếp **130 kênh qua 32 bước liên tiếp** trong cùng phân đoạn.

Ngoài mặc định `score_kind: meld`, `features.py` hỗ trợ hai đối chứng cùng kích thước `130ch` (`226.818` tham số):
- `simple_diff`: thay MMD/Energy bằng sai khác trung bình + độ lệch chuẩn `‖μ_R − μ_L‖² + ‖σ_R − σ_L‖²` tính $O(n)$ qua tổng tiền tố trên đúng 10 cặp cửa sổ/lag.
- `zero_pattern`: giữ đúng mẫu điền `0.0` thiếu lịch sử và thay các vị trí hợp lệ bằng nhiễu Gaussian $N(0, 1)$ độc lập để định lượng tín hiệu thời gian còn sót từ ranh giới điền `0`.

## Kiến trúc

Encoder CNN 1D (`BinaryCNN1D`) nhận tensor `[batch, 130, 32]` (hoặc số kênh tương ứng khi chạy ablation con qua `--components`). Các lớp tích chập dùng GroupNorm với 8 nhóm. Head phân loại nhận vector 128 chiều và trả về hai logit khỏe, lỗi.

| Phần | Cấu hình |
|---|---|
| Stem | Conv1d 130→64, kernel 5, GroupNorm, ReLU |
| Residual | Ba block 64→64, 64→96, 96→128 với stride 1, 2, 2 |
| Pooling | AdaptiveAvgPool1d(1) |
| Head | Linear 128→64, ReLU, dropout 0,1, Linear 64→2 |

Mỗi residual block dùng hai convolution kernel 3 và một nhánh tắt. Mô hình chuẩn `130ch` có **226.818 tham số**. Suy luận dùng softmax và ngưỡng xác suất lỗi 0,5. Với `warmup_seconds: 0.025` và yêu cầu đủ 32 bước đặc trưng 10 ms, quyết định đầu tiên có ở **0,36 giây** tính theo mép phải cửa sổ (`right_sample_index = 3599`).

## Huấn luyện và kiểm tra

| Hướng | Chuỗi huấn luyện nguồn (bỏ guard ±0,5 s) | Chuỗi kiểm tra đích có đủ đặc trưng |
|---|---:|---:|
| L→M | 4.324 | 4.222 |
| M→L | 4.222 | 4.324 |

Mỗi hướng chạy trên **CPU (`--device cpu`)** với seed 0–4, 60 epoch và batch size 128. MELD-CNN dùng cross-entropy với trọng số nghịch tần suất lớp, AdamW với learning rate 0,0003 và weight decay 0,0001, lịch cosine, và cắt norm gradient ở 1,0. Mặc định (`drop_lag_in_feature_dropout: false`, gọi là **`adj-FD`**), feature dropout xác suất 0,1 áp dụng đồng bộ theo từng cảm biến lên nhóm kề `G+E` (`91` kênh) và giữ nguyên `39` kênh `Lag` sạch để bảo vệ các lỗi trôi chậm PI (`F6L/F7L`); cờ `--drop-lag` cho phép chạy đối chứng `sym-FD` và `--feature-dropout 0` cho `no-FD`.

Tham số hiệu chỉnh và scaler được cố định sau khi fit trên chế độ nguồn. Mỗi seed lưu checkpoint ở epoch 60 (kèm siêu dữ liệu `components`, `score_kind`, `warmup_seconds` để `scenarios.py` tự khôi phục). Bộ chấm `compare.py` chỉ tính metrics cửa sổ trên các cửa sổ **đã ra quyết định** (kèm `decision_coverage`), yêu cầu chuỗi `K = 3` xác nhận liên tục không đứt khe ở cấp sự kiện, chặn báo nhầm vắt ngang biên nhưng vẫn ghi nhận cảnh báo độc lập sau reset (`first_valid_fault_alarm`). [Mã mô hình](MELD-CNN/model.py) · [Hướng dẫn chạy](README.md#cài-đặt-và-chạy-lại)
