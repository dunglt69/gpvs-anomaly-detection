# Baseline CNN của Hoque

`repo_cnn.py` chuyển thể CNN 1D của Hoque và trả về mô hình cùng tham số chuẩn hóa để xuất xác suất từng lớp. [Mã E3b gốc](https://github.com/KhandokerSamiulHoque/gpvs-fault-detection/blob/fefea5a9caee329a17832448c32818b03782b09d/code/11_cnn.py) · [Giấy phép MIT và thông báo bản quyền](LICENSE)

## Hoque (Delta) và Hoque (Raw) nhị phân

`binary_delta.py` huấn luyện CNN với hai lớp khỏe và lỗi, cùng onset MMD và kịch bản đánh giá như MELD-CNN. Hoque (Raw) dùng trực tiếp dạng sóng 13 tín hiệu. Hoque (Delta) trừ giá trị tham chiếu theo kênh tính từ ba giây đầu của từng đoạn. Cả hai biến thể chuẩn hóa theo thống kê tập nguồn và huấn luyện 15 epoch.

Các lệnh dưới đây dùng các cửa sổ có tâm từ giây thứ 3 để huấn luyện và dự đoán cả hai biến thể. Bảng điểm của lượt này tính cửa sổ chưa có quyết định là khỏe.

Chuẩn bị onset và kịch bản theo [hướng dẫn chung](../README.md#cài-đặt-và-chạy-lại). Để huấn luyện và kiểm tra trên CPU như lượt đã báo cáo, chạy từ thư mục gốc của repo.

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" python main-detection/Hoque/binary_delta.py --input delta
CUDA_VISIBLE_DEVICES="" python main-detection/Hoque/binary_delta.py --input raw
```

Dự đoán và chỉ số được lưu theo hướng và seed trong `main-detection/outputs/mmd_no_warmup/Hoque/`. [Báo cáo đối chiếu](../RESULTS_MMD.md)

Lượt huấn luyện lại dùng `--raw-from-start` cho Hoque (Raw) để đưa cửa sổ hoàn chỉnh đầu tiên vào train và suy luận. Hoque (Delta) dùng mốc 3 giây. [Lệnh chạy cả ba mô hình](../README.md#huấn-luyện-lại-và-so-sánh-theo-thời-điểm-dự-đoán)

Để chấm kịch bản bằng checkpoint đã lưu, thêm `--evaluate-only` vào lệnh chạy của biến thể tương ứng. Cờ `--output-dir` chỉ đến thư mục chứa checkpoint và `--scenario-file` chỉ đến danh sách đoạn cần chấm.

## Tái lập E3b

`reproduce_e3b.py` tái lập phép phân loại đa lớp của Hoque trên CPU với đầu vào raw và delta. Script đối chiếu với `results/cnn_results_seeds.csv` ở bản mã tham chiếu.

```sh
git clone https://github.com/KhandokerSamiulHoque/gpvs-fault-detection.git main-detection/gpvs-fault-detection
git -C main-detection/gpvs-fault-detection checkout fefea5a9caee329a17832448c32818b03782b09d
python main-detection/Hoque/reproduce_e3b.py
```

Kết quả ghi vào `main-detection/outputs/Hoque/reproduction_summary.csv`.
