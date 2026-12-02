# MELD-CNN

CNN 1D nhị phân dùng đặc trưng MMD/Energy nhân quả và MMD với các cửa sổ tham chiếu trễ. Mô hình đọc 140 đặc trưng qua 32 bước liên tiếp, trích xuất từ đủ 13 tín hiệu. Cấu hình bắt đầu từ mẫu đầu và cho quyết định đầu tiên khoảng 0,34 giây vào bản ghi.

Chuẩn bị onset MMD và các kịch bản theo [hướng dẫn chung](../README.md#cài-đặt-và-chạy-lại). Chạy từ thư mục gốc của repo.

```sh
python main-detection/MELD-CNN/train.py
python main-detection/MELD-CNN/scenarios.py
```

`train.py` lưu checkpoint, lịch sử, dự đoán và chỉ số theo hướng và seed. `scenarios.py` dùng các checkpoint đã lưu để chấm các đoạn cắt. F1 lớp lỗi trung bình trên bản ghi gốc là 0,948 ở L→M và 0,925 ở M→L. [Cấu hình](config.yaml) · [Kiến trúc](../docs.md#kiến-trúc) · [Hình minh họa tiền xử lý](detail.md) · [Kết quả](../RESULTS_MMD.md)
