# MELD-CNN

CNN 1D nhị phân dùng đặc trưng MMD/Energy nhân quả và MMD với các cửa sổ tham chiếu trễ. Mô hình đọc 140 đặc trưng qua 32 bước liên tiếp, trích xuất từ đủ 13 tín hiệu. Cấu hình bắt đầu từ mẫu đầu và cho quyết định đầu tiên khoảng 0,34 giây vào bản ghi.

Chuẩn bị onset MMD theo [hướng dẫn chung](../README.md#cài-đặt-và-chạy-lại). Training chạy độc lập, chỉ đọc CSV gốc và onset rồi lưu vào `outputs/MELD-CNN/` ở gốc repo. Chạy từ thư mục gốc của repo.

```sh
python main-detection/MELD-CNN/train.py

# Tạo danh sách đoạn độc lập khi cần đánh giá scenarios:
python main-detection/make_scenarios.py
python main-detection/MELD-CNN/scenarios.py
```

`make_scenarios.py` lưu danh sách tại `outputs/scenarios/scenarios.csv`. `scenarios.py` chỉ đọc danh sách và checkpoint MELD-CNN, rồi ghi dự đoán vào `outputs/MELD-CNN/scenarios/`. Không có training hoặc tạo scenarios tự động bên trong lệnh đánh giá.

Các đường dẫn mặc định trong `config.yaml` tính từ thư mục chứa file. Training hỗ trợ `--output-dir`, `--data-dir`, `--onset-dir`; đánh giá hỗ trợ `--output-dir`, `--data-dir`, `--scenario-file`. Đường dẫn CLI tương đối tính từ thư mục đang chạy. Với một lượt MMD khác, dùng `--onset-dir outputs/mmd_onset/<tên-lượt>/onsets`.

`train.device: auto` trong `config.yaml` tự chọn CUDA GPU 0 (`cuda:0`) khi PyTorch nhận được CUDA; nếu không, chương trình dùng CPU. Có thể đặt `device: cpu` để chạy trên CPU. Khi khởi động, chương trình in thiết bị và tên GPU đang dùng. Bước đọc CSV và tính đặc trưng MMD/Energy vẫn chạy trên CPU.

`train.py` và `scenarios.py` hỗ trợ `--device auto`, `--device cpu` hoặc `--device cuda` để ghi đè thiết bị cho lượt chạy. Khi không truyền cờ, cấu hình thiết bị hiện tại được giữ nguyên. Khi đối chiếu kết quả, dùng cùng dữ liệu, seed và thiết bị.

Phần tạo đặc trưng dùng chung descriptor, ma trận khoảng cách, Gaussian kernel và bảng tổng tích lũy giữa các context và lag. Bank/scaler vẫn được fit theo cách cũ trên dữ liệu nguồn; ranh giới cửa sổ, tọa độ thời gian, mask, thứ tự 140 kênh và cách chấm metric được giữ nguyên. Dữ liệu hoặc timestamp không hợp lệ và đoạn cắt rỗng được báo lỗi, không tự lọc mẫu để tiếp tục. Kiểm tra tương đương với đường tính cũ bằng `python -m pytest main-detection/tests/test_feature_reuse.py -q`.

Kiểm chứng ngày 2026-12-03 trên CPU: 47 test qua với `python -m pytest main-detection/tests mmd_onset/tests leakage/tests -q`; đặc trưng và metadata khớp trên 28 trường hợp bản ghi/bank và 68 đoạn kịch bản. Train mới M→L, seed 0, đủ 60 epoch cho cùng 31 tensor trọng số, lịch sử loss, dự đoán và metric như bản đối chiếu trước tối ưu. Đây là kiểm tra tương đương một seed, không phải lượt huấn luyện mới đủ năm seed.

Chấm lại cùng 10 checkpoint đã có (seed 0–4, hai hướng) trên 68 đoạn cho nhãn dự đoán, metric cửa sổ và metric sự kiện giống trước tối ưu; sai khác xác suất lớn nhất là `2.3e-7`. F1 lớp lỗi trung bình trên bản ghi gốc: L→M `0.968491`, M→L `0.944942`. Đo riêng `raw_sequences` cho `F1M` với bank F0L, trung vị ba lượt trên CPU: `11.332 s → 3.651 s` (khoảng `3.10×`); phép đo không gồm đọc CSV, fit bank hoặc train CNN và không suy ra thời gian toàn pipeline/GPU. Onset giữ `warmup_seconds: 0.0`, `search_start_seconds: 0.5` và cách hiệu chuẩn hiện tại.

Terminal hiển thị tiến trình đọc dữ liệu, trích xuất đặc trưng và từng epoch/batch, gồm loss, learning rate, tốc độ và thời gian còn lại của epoch. Cài thư viện bổ sung bằng `python -m pip install -r requirements.txt` từ thư mục gốc của repo.

Bảng kết quả cuối gồm F1 mean, macro F1 mean, recall mean, precision mean (lớp lỗi) và precision normal mean (lớp khỏe), lấy trung bình qua các seed theo từng hướng. Precision lớp khỏe là `TN / (TN + FN)`; nếu không có dự đoán khỏe thì tính bằng 0. `summary.csv` cũng lưu hai precision này cùng các thống kê chi tiết.

Nếu terminal báo `CUDA unavailable`, kiểm tra `nvidia-smi` và `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"` trong đúng môi trường chạy training. PyTorch cần bản hỗ trợ CUDA và driver NVIDIA hoạt động. Biến `CUDA_VISIBLE_DEVICES` rỗng sẽ ẩn GPU; dùng `CUDA_VISIBLE_DEVICES=0` để chỉ cho phép GPU vật lý số 0.

Checkpoint đã tồn tại sẽ được bỏ qua. Để bắt đầu lượt training mới, dùng thư mục đầu ra mới, ví dụ `python main-detection/MELD-CNN/train.py --directions L --seeds 0 --output-dir outputs/MELD-CNN/run_2`. Khi chấm lượt đó, truyền cùng `--output-dir` cho `scenarios.py`. Checkpoint cũ vẫn có thể được chọn bằng đường dẫn thư mục cũ.

`train.py` lưu checkpoint, lịch sử, dự đoán và chỉ số theo hướng và seed. `scenarios.py` dùng các checkpoint đã lưu để chấm các đoạn cắt. F1 lớp lỗi trung bình trên bản ghi gốc là 0,948 ở L→M và 0,925 ở M→L. [Cấu hình](config.yaml) · [Kiến trúc](../docs.md#kiến-trúc) · [Hình minh họa tiền xử lý](detail.md) · [Kết quả](../RESULTS_MMD.md)
