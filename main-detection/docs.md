# Mô hình phát hiện lỗi MELD-CNN

MELD-CNN phân loại từng cửa sổ thành khỏe hoặc lỗi. Thí nghiệm dùng đủ 13 tín hiệu ở 10 kHz của GPVS-Faults. Mỗi chế độ IPPT (L) hoặc MPPT (M) lần lượt làm nguồn huấn luyện, với chế độ còn lại làm đích kiểm tra. [Cấu hình MELD-CNN](MELD-CNN/config.yaml) · [Kết quả và kịch bản](RESULTS_MMD.md)

## Dữ liệu và nhãn

- Dùng F0, F1, F2, F3, F5, F6 và F7 của mỗi chế độ. Các mốc gán nhãn là cột `Time` do `mmd_onset` xuất khi xử lý từ mẫu đầu.
- Cửa sổ đánh giá rộng 200 mẫu (20 ms), bước 200 mẫu. F0 và các cửa sổ có tâm trước onset mang nhãn 0. Cửa sổ có tâm từ onset trở đi mang nhãn 1.
- Dùng dữ liệu từ mẫu đầu mỗi bản ghi hoặc đoạn cắt. Khi huấn luyện và tính F1 trên bản ghi gốc, loại các cửa sổ có tâm cách onset dưới 0,5 giây. Mốc onset được dùng để gán nhãn và xây dựng kịch bản kiểm tra.

## Đặc trưng nhân quả

Mỗi descriptor lấy từ 200 mẫu, với bước 100 mẫu (10 ms). Với Ipv, Vpv, Vdc, Iabc, If, Vabc và Vf, descriptor gồm mean và std. Sáu tín hiệu pha ia, ib, ic, va, vb và vc dùng RMS và mean có dấu.

Các tham số chuẩn hóa descriptor, băng thông RBF và giá trị MMD cực đại được tính từ F0 nguồn kể từ giây 3. Chuẩn hóa theo median và 1,4826 × MAD, với sàn theo biên độ từng tín hiệu. Băng thông là trung vị khoảng cách giữa tối đa 512 descriptor đã chuẩn hóa.

Ở mỗi bước, MMD/Energy so sánh hai đoạn kề nhau kết thúc tại mép phải của descriptor. MMD trễ so sánh đoạn 1 giây hiện tại với đoạn 1 giây lùi về quá khứ. Các đặc trưng chỉ dùng mẫu đã quan sát tới mép phải của cửa sổ dự đoán.

| Nhóm đặc trưng | Ngữ cảnh | Số điểm |
|---|---|---:|
| Gaussian MMD, trung bình ba băng thông RBF | 0,2 / 0,5 / 1 / 2 s mỗi phía | 52 |
| Energy distance | 0,04 / 0,08 / 0,16 s mỗi phía | 39 |
| Gaussian MMD trễ | Trễ 2 / 4 / 6 s | 39 |
| Mask | Báo đủ lịch sử cho từng ngữ cảnh | 10 |

Điểm MMD/Energy dùng V-statistic, sau đó lấy `log1p` của tỷ lệ với cực đại trên F0 nguồn. Scaler chuẩn hóa z-score từ các bước hợp lệ trong tập huấn luyện nguồn, dùng sàn std 0,1 và cắt về khoảng ±10. Đặc trưng thiếu ngữ cảnh có giá trị 0 và mask 0. Mỗi đầu vào xếp 140 giá trị qua 32 bước liên tiếp trong cùng phân đoạn.

## Kiến trúc

Encoder CNN 1D nhận tensor `[batch, 140, 32]`. Các lớp tích chập dùng GroupNorm với 8 nhóm. Head phân loại nhận vector 128 chiều và trả về hai logit khỏe, lỗi.

| Phần | Cấu hình |
|---|---|
| Stem | Conv1d 140→64, kernel 5, GroupNorm, ReLU |
| Residual | Ba block 64→64, 64→96, 96→128 với stride 1, 2, 2 |
| Pooling | AdaptiveAvgPool1d(1) |
| Head | Linear 128→64, ReLU, dropout 0,1, Linear 64→2 |

Mỗi residual block dùng hai convolution kernel 3 và một nhánh tắt. Mô hình có 230.018 tham số. Suy luận dùng softmax và ngưỡng xác suất lỗi 0,5. MELD-CNN cần đủ 32 bước đặc trưng, nên quyết định đầu tiên có ở khoảng 0,34 giây tính theo mép phải cửa sổ.

## Huấn luyện và kiểm tra

| Hướng | Chuỗi huấn luyện nguồn | Chuỗi kiểm tra đích có đủ đặc trưng |
|---|---:|---:|
| L→M | 4.331 | 4.229 |
| M→L | 4.229 | 4.331 |

Mỗi hướng chạy trên CPU với seed 0–4, 60 epoch và batch size 128. MELD-CNN dùng cross-entropy với trọng số nghịch tần suất lớp, AdamW với learning rate 0,0003 và weight decay 0,0001, lịch cosine, và cắt norm gradient ở 1,0. Feature dropout xác suất 0,1 áp dụng đồng thời lên nhóm bảy điểm MMD/Energy của từng tín hiệu trong 32 bước.

Tham số hiệu chỉnh và scaler được cố định sau khi fit trên chế độ nguồn. Mỗi seed lưu checkpoint ở epoch 60. Lượt đối chiếu trước tính cửa sổ chưa đủ lịch sử để dự đoán là khỏe. Lượt chấm theo thời điểm có dự đoán lấy các cửa sổ đã có đầu ra của mô hình. [Mã mô hình](MELD-CNN/model.py) · [Hướng dẫn chạy](README.md#cài-đặt-và-chạy-lại)

Mỗi loại lỗi có một bản ghi trong mỗi chế độ. Các kịch bản lỗi xuất hiện sớm lấy từ bản ghi cắt, nên phản ánh lịch sử quan sát ngắn tại điểm bắt đầu đoạn. Lệnh chạy lưu danh sách kịch bản trong `scenarios.csv` của từng lượt.
