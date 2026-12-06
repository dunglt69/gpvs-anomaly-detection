# Baseline CNN của Hoque

`repo_cnn.py` chuyển thể CNN 1D của Hoque và trả về mô hình cùng tham số chuẩn hóa để xuất xác suất từng lớp. [Mã E3b gốc](https://github.com/KhandokerSamiulHoque/gpvs-fault-detection/blob/fefea5a9caee329a17832448c32818b03782b09d/code/11_cnn.py) · [Giấy phép MIT và thông báo bản quyền](LICENSE)

## Hoque (Delta) và Hoque (Raw) nhị phân

`binary_delta.py` huấn luyện CNN với hai lớp khỏe và lỗi, cùng onset MMD và kịch bản đánh giá như MELD-CNN. Hoque (Raw) dùng trực tiếp dạng sóng 13 tín hiệu. Hoque (Delta) trừ giá trị tham chiếu theo kênh tính từ ba giây đầu của từng đoạn. Cả hai biến thể chuẩn hóa theo thống kê tập nguồn và huấn luyện 15 epoch.

Các lệnh dưới đây dùng các cửa sổ có tâm từ giây thứ 3 để huấn luyện và dự đoán cả hai biến thể (hoặc từ cửa sổ 20 ms đầu tiên cho Raw khi truyền `--raw-from-start`). Bộ chấm `compare.py` chỉ tính metrics cửa sổ trên các cửa sổ **đã ra quyết định** kèm `decision_coverage` (không ép cửa sổ chưa quyết định thành nhãn khỏe).

Chuẩn bị dữ liệu và onset theo [hướng dẫn chung](../README.md#cài-đặt-và-chạy-lại). Training chỉ cần CSV gốc và onset, không đọc hoặc tạo scenarios. Delta và Raw chạy độc lập, lần lượt ghi vào `outputs/Hoque-Delta/` và `outputs/Hoque-Raw/` ở gốc repo.

Để huấn luyện và kiểm tra chuẩn hóa trên CPU (khớp toàn bộ bảng kết quả CPU trong [RESULTS_MMD.md](../RESULTS_MMD.md)), chạy từ thư mục gốc của repo:

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python main-detection/Hoque/binary_delta.py --input delta --device cpu
python main-detection/Hoque/binary_delta.py --input raw --raw-from-start --device cpu
```

Dự đoán trên bản ghi gốc, checkpoint và chỉ số được lưu theo hướng và seed trong thư mục riêng của mỗi mô hình. `--output-dir` chọn thư mục đầu ra khác; `--data-dir` và `--onset-dir` chọn CSV gốc và thư mục `onsets/` của lượt MMD. Training ghi lại kết quả khi dùng cùng thư mục; chọn thư mục mới để giữ lượt trước. [Báo cáo đối chiếu](../RESULTS_MMD.md)

`binary_delta.py` và `binary_delta_healthy_probe.py` hỗ trợ `--device auto`, `--device cpu` hoặc `--device cuda`. Không truyền cờ sẽ giữ cách chọn thiết bị hiện tại. Timestamp không hữu hạn, không tăng, giá trị NaN/Inf và đoạn cắt không có cửa sổ hoàn chỉnh được báo lỗi; các kiểm tra này không tự lọc dữ liệu hoặc thay đổi tập cửa sổ đánh giá.

Bảng kết quả cuối của cả Delta và Raw gồm F1 mean, macro F1 mean, recall mean, precision mean (lớp lỗi) và precision normal mean (lớp khỏe), lấy trung bình qua các seed theo từng hướng. Precision lớp khỏe là `TN / (TN + FN)`; nếu không có dự đoán khỏe thì tính bằng 0. `summary.csv` cũng lưu hai precision này cùng các thống kê chi tiết.

Lượt huấn luyện lại dùng `--raw-from-start` cho Hoque (Raw) để đưa cửa sổ hoàn chỉnh đầu tiên vào train và suy luận. Hoque (Delta) dùng mốc 3 giây. [Lệnh chạy cả ba mô hình](../README.md#huấn-luyện-lại-và-so-sánh-theo-thời-điểm-dự-đoán)

Để chấm kịch bản bằng checkpoint đã lưu, tạo danh sách đoạn bằng lệnh riêng rồi dùng `--evaluate-only`. File mặc định là `outputs/scenarios/scenarios.csv`. Các lệnh đánh giá chỉ đọc checkpoint, không huấn luyện lại và không tự tạo scenarios.

```sh
python main-detection/make_scenarios.py
CUDA_VISIBLE_DEVICES=0 python main-detection/Hoque/binary_delta.py --input delta --evaluate-only
CUDA_VISIBLE_DEVICES=0 python main-detection/Hoque/binary_delta.py --input raw --evaluate-only
```

Dùng cùng cờ `--raw-from-start` ở training và đánh giá nếu muốn Raw dự đoán từ cửa sổ đầu tiên. Kết quả chấm nằm trong `scenarios/` của từng mô hình. `--output-dir` chọn thư mục chứa checkpoint; `--scenario-file` chọn danh sách đoạn khác. Tạo danh sách riêng bằng `python main-detection/make_scenarios.py --output-dir outputs/scenarios/run_2 --onset-dir outputs/mmd_onset/<tên-lượt>/onsets`.

## Tái lập E3b

`reproduce_e3b.py` tái lập phép phân loại đa lớp của Hoque trên CPU với đầu vào raw và delta. Script đối chiếu với `results/cnn_results_seeds.csv` ở bản mã tham chiếu.

```sh
git clone https://github.com/KhandokerSamiulHoque/gpvs-fault-detection.git main-detection/gpvs-fault-detection
git -C main-detection/gpvs-fault-detection checkout fefea5a9caee329a17832448c32818b03782b09d
python main-detection/Hoque/reproduce_e3b.py
```

Kết quả ghi vào `main-detection/outputs/Hoque/reproduction_summary.csv`.
