# Kết quả phát hiện lỗi GPVS chuẩn hóa trên CPU (`MELD-CNN 130ch`, Ablation & Baselines)

Báo cáo này tổng hợp trọn vẹn kết quả chạy **100% trên CPU (`--device cpu`, 5 seeds `0..4`)** sau toàn bộ các cập nhật kỹ thuật (đồng bộ miền hiệu chuẩn F0 `_search_window()` trong `mmd_onset`, loại bỏ 10 kênh mask đồng hồ xuống `130ch`, `warmup_seconds = 0,025 s` bỏ cú nhảy virtual PMU `20 ms`, bộ chấm sự kiện `K = 3` hợp lệ nhân quả trên cửa sổ thứ 3 có chặn straddle và phục hồi sau reset, cùng bộ đối chứng cùng CNN `SimpleDiff` / `ZeroPattern` và các mô hình đối chứng bổ sung trên cửa sổ chung).

Trên toàn bộ cửa sổ khỏe đã ra quyết định của bản ghi gốc (`all_pre_onset`, gộp 2 hướng × 5 seeds), tỷ lệ báo nhầm là **`1,62%`** với **MELD-CNN** (`533/32.955`), **`18,13%`** với **Hoque (Delta)** (`4.288/23.645`) và **`81,06%`** với **Hoque (Raw)** (`27.679/34.145`).

---

## 1. Môi trường thực nghiệm đầy đủ (Chuẩn MDPI) & Quy tắc chấm

| Thành phần | Cấu hình thực tế (100% CPU) |
|---|---|
| Hệ điều hành | Microsoft Windows 11 Pro (`Version 10.0.26300`, `Build 26300`, 64-bit) |
| CPU | 13th Gen Intel(R) Core(TM) i7-13650HX (`14` nhân / `20` luồng, `2,60 GHz`) |
| RAM / VRAM | `23,73 GB` RAM · `0 MB` GPU VRAM (`--device cpu`) |
| Luồng CPU | `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, `torch.set_num_threads(4)` |
| Python & Thư viện | Python `3.11.9` · `PyTorch 2.14.1+cu126` (CPU, `MKL=True`, `OpenMP=True`), `NumPy 2.4.6`, `SciPy 1.17.1`, `Pandas 3.0.6`, `scikit-learn 1.9.1`, `LightGBM 4.7.0`, `ruptures 1.1.10`, `PyYAML 6.0.3`, `tqdm 4.70.1`, `pytest 9.2.0` |
| Dữ liệu & Nhãn | GPVS-Faults 13 tín hiệu @ `10 kHz`, gồm `F0, F1, F2, F3, F5, F6, F7` ở hai chế độ IPPT (`L`) và MPPT (`M`), mốc `Time` từ `mmd_onset` (và kiểm chứng chéo bằng `onsets.csv` của Hoque) |
| Quy tắc chấm | Cửa sổ `20 ms`, bước `20 ms`, loại vùng guard `±0,5 s` quanh onset, ngưỡng `p_fault ≥ 0,5`, chỉ chấm trên cửa sổ **đã ra quyết định** (kèm `decision_coverage`). Mức sự kiện yêu cầu `K = 3` cửa sổ liên tục (`stride = 200`), đo trễ tới cửa sổ thứ 3, chặn báo nhầm vắt ngang biên và ghi nhận cảnh báo mới độc lập sau reset (`first_valid_fault_alarm`). |

---

## 2. Kết quả trên bản ghi đích gốc (Từ lúc có dự đoán & Chung từ giây thứ 3)

### 2.1. Từ cửa sổ đầu tiên có dự đoán (CPU, 5 seeds `0..4`)

Hoque (Raw) bắt đầu từ cửa sổ `20 ms` đầu tiên (`4.341 / 4.443` cửa sổ), MELD-CNN và các đối chứng `130ch` từ **`0,36 giây`** (`4.222 / 4.324` cửa sổ), và Hoque (Delta) từ sau **`3,0 giây`** tham chiếu (`3.291 / 3.393` cửa sổ).

| Hướng train → test | Mô hình | Số cửa sổ | F1 lớp lỗi (`mean ± std`) | Macro-F1 | Precision | Recall | Orig FPR | Coverage | AUROC | AUPRC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IPPT → MPPT | **MELD-CNN (`130ch`, `adj-FD`)** | 4.222 | **0,9452 ± 0,0155** | **0,9632** | **0,9545** | 0,9376 | **1,61%** | 97,26% | **0,9799** | 0,9755 |
| IPPT → MPPT | `SimpleDiff` *(cùng CNN `130ch`)* | 4.222 | 0,9464 ± 0,0078 | 0,9639 | 0,9431 | **0,9498** | 1,98% | 97,26% | 0,9795 | **0,9776** |
| IPPT → MPPT | `ZeroPattern` *(zero-fill)* | 4.222 | 0,4613 ± 0,0179 | 0,6551 | 0,5579 | 0,3939 | 10,83% | 97,26% | 0,8286 | 0,5379 |
| IPPT → MPPT | Hoque (Delta) | 3.291 | 0,8724 ± 0,0727 | 0,9056 | 0,8849 | 0,8769 | 6,23% | 75,81% | 0,9758 | 0,9647 |
| IPPT → MPPT | Hoque (Raw) | 4.341 | 0,4106 ± 0,0206 | 0,2936 | 0,2624 | 0,9493 | 89,26% | 100,00% | 0,7712 | 0,6806 |
| MPPT → IPPT | **MELD-CNN (`130ch`, `adj-FD`)** | 4.324 | **0,9262 ± 0,0233** | **0,9500** | 0,9631 | **0,8934** | 1,34% | 97,32% | **0,9839** | **0,9770** |
| MPPT → IPPT | `SimpleDiff` *(cùng CNN `130ch`)* | 4.324 | 0,8243 ± 0,0496 | 0,8860 | **0,9922** | 0,7083 | **0,23%** | 97,32% | 0,9514 | 0,9343 |
| MPPT → IPPT | `ZeroPattern` *(zero-fill)* | 4.324 | 0,4514 ± 0,0426 | 0,6456 | 0,5614 | 0,3787 | 10,92% | 97,32% | 0,8141 | 0,5362 |
| MPPT → IPPT | Hoque (Delta) | 3.393 | 0,6040 ± 0,0674 | 0,6724 | 0,5531 | 0,6801 | 30,65% | 76,37% | 0,7211 | 0,7265 |
| MPPT → IPPT | Hoque (Raw) | 4.443 | 0,4446 ± 0,0457 | 0,4016 | 0,3077 | 0,8519 | 72,85% | 100,00% | 0,7462 | 0,7117 |

### 2.2. Cùng chấm trên tập giao cửa sổ từ giây thứ 3 (CPU, 5 seeds)

| Hướng train → test | Mô hình | Số cửa sổ | F1 lớp lỗi | Macro-F1 | Precision | Recall | FPR (`≥ 3 s`) | Healthy FPR 18 đoạn (`own / ≥ 3 s`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| IPPT → MPPT | **MELD-CNN** | 3.291 | **0,9452 ± 0,0155** | **0,9592** | **0,9545** | 0,9376 | **2,29%** | 1,35% / 1,97% |
| IPPT → MPPT | Hoque (Delta) | 3.291 | 0,8724 ± 0,0727 | 0,9056 | 0,8849 | 0,8769 | 6,23% | **0,73% / 0,73%** |
| IPPT → MPPT | Hoque (Raw) | 3.291 | 0,5169 ± 0,0321 | 0,3710 | 0,3567 | **0,9493** | 85,27% | 80,77% / 77,91% |
| MPPT → IPPT | **MELD-CNN** | 3.393 | **0,9420 ± 0,0187** | **0,9570** | **0,9968** | **0,8934** | **0,15%** | **1,13% / 0,13%** |
| MPPT → IPPT | Hoque (Delta) | 3.393 | 0,6040 ± 0,0674 | 0,6724 | 0,5531 | 0,6801 | 30,65% | 32,42% / 32,42% |
| MPPT → IPPT | Hoque (Raw) | 3.393 | 0,5409 ± 0,0453 | 0,4570 | 0,4074 | 0,8519 | 70,22% | 66,53% / 64,92% |

---

## 3. Báo nhầm trên cửa sổ khỏe đã ra quyết định (Bản ghi gốc, 5 seeds)

Mỗi ô ghi `số báo nhầm / số cửa sổ khỏe đã ra quyết định (FPR %)` trên toàn bộ cửa sổ khỏe trước onset (`all_pre_onset`).

| Train → test | Mô hình | F0 | Phần khỏe trước onset (`F1–F3, F5–F7`) | Tổng (`all_pre_onset`) | Tổng bỏ vùng guard `±0,5 s` |
|---|---|---:|---:|---:|---:|
| L→M | **MELD-CNN** | **18 / 3.440 (0,52%)** | 304 / 13.000 (2,34%) | **322 / 16.440 (1,96%)** | **253 / 15.690 (1,61%)** |
| L→M | Hoque (Delta) | 595 / 2.775 (21,44%) | **128 / 9.010 (1,42%)** | 723 / 11.785 (6,13%) | 688 / 11.035 (6,23%) |
| L→M | Hoque (Raw) | 2.160 / 3.525 (61,28%) | 13.032 / 13.510 (96,46%) | 15.192 / 17.035 (89,18%) | 14.536 / 16.285 (89,26%) |
| M→L | **MELD-CNN** | **0 / 3.505 (0,00%)** | **211 / 13.010 (1,62%)** | **211 / 16.515 (1,28%)** | **211 / 15.765 (1,34%)** |
| M→L | Hoque (Delta) | 1.138 / 2.840 (40,07%) | 2.427 / 9.020 (26,91%) | 3.565 / 11.860 (30,06%) | 3.405 / 11.110 (30,65%) |
| M→L | Hoque (Raw) | 1.521 / 3.590 (42,37%) | 10.966 / 13.520 (81,11%) | 12.487 / 17.110 (72,98%) | 11.918 / 16.360 (72,85%) |
| **Gộp 2 hướng** | **MELD-CNN** | **18 / 6.945 (0,26%)** | **515 / 26.010 (1,98%)** | **533 / 32.955 (1,62%)** | **464 / 31.455 (1,48%)** |
| Gộp 2 hướng | Hoque (Delta) | 1.733 / 5.615 (30,86%) | 2.555 / 18.030 (14,17%) | 4.288 / 23.645 (18,13%) | 4.093 / 22.145 (18,48%) |
| Gộp 2 hướng | Hoque (Raw) | 3.681 / 7.115 (51,74%) | 23.998 / 27.030 (88,78%) | 27.679 / 34.145 (81,06%) | 26.454 / 32.645 (81,04%) |

---

## 4. Phân tích chi tiết từng loại lỗi (`F0–F7`, gồm Zero-Shot `F3L` & PI chậm `F6L/F7L`)

*Do `F3M` kết thúc chỉ `0,26 s` sau onset (nằm trọn trong guard `0,5 s`), `F3L` ở chiều `M→L` là lớp lỗi **chưa từng xuất hiện trong tập huấn luyện**.*

| Hướng | File | `MELD-CNN` F1 | `MELD-CNN` Recall | `MELD-CNN` FPR | `SimpleDiff` F1 | `SimpleDiff` Recall | `SimpleDiff` FPR | `Hoque-Delta` F1 | `Hoque-Delta` FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L→M` | `F0M` | — | — | 0,52% | — | — | 0,00% | — | 21,44% |
| `L→M` | `F1M` | 0,9992 ± 0,0018 | 1,0000 | 0,10% | 1,0000 ± 0,0000 | 1,0000 | 0,00% | 1,0000 ± 0,0000 | 0,00% |
| `L→M` | `F2M` | 0,8494 ± 0,0689 | 0,7452 | 0,15% | 0,8984 ± 0,0237 | 0,8162 | 0,00% | 0,6938 ± 0,4303 | 0,31% |
| `L→M` | `F3M` | — | — | 0,00% | — | — | 0,00% | — | 0,00% |
| `L→M` | `F5M` | 0,9975 ± 0,0056 | 0,9951 | 0,00% | 1,0000 ± 0,0000 | 1,0000 | 0,00% | 0,9982 ± 0,0025 | 0,62% |
| `L→M` | `F6M` | 0,8705 ± 0,0736 | 1,0000 | 6,75% | 0,9733 ± 0,0160 | 0,9483 | 0,00% | 0,6631 ± 0,3891 | 1,74% |
| `L→M` | `F7M` | 0,9667 ± 0,0380 | 1,0000 | 1,90% | 0,8131 ± 0,0270 | 0,9942 | 12,05% | 0,9583 ± 0,0408 | 2,51% |
| `M→L` | `F0L` | — | — | **0,00%** | — | — | 0,00% | — | 40,07% |
| `M→L` | `F1L` | **1,0000 ± 0,0000** | 1,0000 | 0,00% | 1,0000 ± 0,0000 | 1,0000 | 0,00% | 0,1104 ± 0,2469 | 3,88% |
| `M→L` | `F2L` | 0,9077 ± 0,0667 | 0,9658 | 10,47% | 0,7865 ± 0,1073 | 0,6708 | 0,79% | 0,9006 ± 0,1320 | 6,15% |
| `M→L` | **`F3L` *(zero-shot)*** | **1,0000 ± 0,0000** | **1,0000** | **0,00%** | 1,0000 ± 0,0000 | 1,0000 | 0,00% | 0,2000 ± 0,4472 | 3,76% |
| `M→L` | `F5L` | **0,9559 ± 0,0168** | 0,9159 | 0,00% | 0,8934 ± 0,0443 | 0,8096 | 0,00% | 0,9689 ± 0,0273 | 11,98% |
| `M→L` | **`F6L` *(PI chậm)*** | **0,9616 ± 0,0156** | **0,9265** | **0,00%** | 0,7166 ± 0,0930 | 0,5706 | 0,31% | 0,3347 ± 0,0746 | 90,76% |
| `M→L` | **`F7L` *(PI chậm)*** | **0,7894 ± 0,0715** | **0,6568** | **0,00%** | 0,5392 ± 0,1433 | 0,3852 | 0,57% | 0,5638 ± 0,2612 | 16,28% |

---

## 5. Đánh giá mức sự kiện (`primary` 68 đoạn, `supplementary` 78 đoạn & Nhãn Hoque)

| Bộ kịch bản / Nhãn | Hướng | Mô hình (CPU) | Detected | Missed | Clean Detected | Straddled FA | Pre-Onset FA (Decided) | Med Confirm Delay (s) | Clean Delay (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `early_le_2s` (90 phiên, MMD onsets) | `L→M` | **MELD-CNN (`130ch`)** | **83,33%** | **16,67%** | **83,33%** | 0,00% | **0,00%** | 0,550 | 0,550 |
| `early_le_2s` (90 phiên, MMD onsets) | `L→M` | `SimpleDiff` (`130ch`) | 55,56% | 44,44% | 55,56% | 0,00% | 0,00% | 0,390 | 0,390 |
| `early_le_2s` (90 phiên, MMD onsets) | `L→M` | `ZeroPattern` (`130ch`) | 17,78% | 82,22% | 17,78% | 0,00% | 0,00% | 5,679 | 5,679 |
| `early_le_2s` (90 phiên, MMD onsets) | `L→M` | Hoque (Delta) | 48,89% | 51,11% | 48,89% | 0,00% | — | 1,550 | 1,550 |
| `early_le_2s` (90 phiên, MMD onsets) | `L→M` | Hoque (Raw) | 30,00% | 70,00% | 0,00% | 66,67% | 100,00% | 0,070 | — |
| `early_le_2s` (90 phiên, MMD onsets) | `M→L` | **MELD-CNN (`130ch`)** | **95,56%** | **4,44%** | **84,44%** | 7,78% | 13,33% | **0,380** | **0,350** |
| `early_le_2s` (90 phiên, MMD onsets) | `M→L` | `SimpleDiff` (`130ch`) | 66,67% | 33,33% | 63,33% | 1,11% | 3,33% | 0,140 | 0,150 |
| `early_le_2s` (90 phiên, MMD onsets) | `M→L` | `ZeroPattern` (`130ch`) | 14,44% | 85,56% | 14,44% | 0,00% | 0,00% | 6,249 | 6,249 |
| `early_le_2s` (90 phiên, MMD onsets) | `M→L` | Hoque (Delta) | 63,33% | 36,67% | 63,33% | 0,00% | — | 1,550 | 1,550 |
| `early_le_2s` (90 phiên, MMD onsets) | `M→L` | Hoque (Raw) | 50,00% | 50,00% | 1,11% | 53,33% | 98,89% | 0,070 | 0,209 |
| `original` (30/35 phiên, MMD onsets) | `L→M` | **MELD-CNN (`130ch`)** | 83,33% | 16,67% | 46,67% | 16,67% | 34,29% | 0,430 | 0,420 |
| `original` (30/35 phiên, MMD onsets) | `M→L` | **MELD-CNN (`130ch`)** | **100,00%** | **0,00%** | **90,00%** | **0,00%** | **8,57%** | 0,422 | 0,430 |
| `onset_after_3` (78 đoạn, MMD onsets) | `L→M / M→L` | **MELD-CNN (`130ch`)** | 90,0% / 93,3% | 10,0% / 6,7% | 86,7% / 83,3% | 0,0% / 6,7% | 3,3% / 16,7% | 0,410 / 0,360 | — |
| `pre_existing` (78 đoạn, MMD onsets) | `L→M / M→L` | **MELD-CNN (`130ch`)** | 40,0% / 48,0% | 60,0% / 52,0% | 40,0% / 48,0% | 0,0% / 0,0% | — | 1,420 / 0,689 | — |
| **Nhãn Hoque** (`early_le_2s`) | `L→M / M→L` | **MELD-CNN (`130ch`)** | **82,2% / 98,9%** | **17,8% / 1,1%** | **80,0% / 86,7%** | 2,2% / 5,6% | 2,2% / 13,3% | 0,620 / 0,390 | 0,640 / 0,330 |
| **Nhãn Hoque** (`early_le_2s`) | `L→M / M→L` | `SimpleDiff` (`130ch`) | 58,9% / 66,7% | 41,1% / 33,3% | 58,9% / 63,3% | 0,0% / 0,0% | 0,0% / 4,4% | 0,270 / 0,159 | 0,270 / 0,130 |

*Trên bộ mốc độc lập Hoque (`onsets.csv`), F1 file gốc CPU của `MELD-CNN` đạt **`0,9570 ± 0,0129 / 0,9332 ± 0,0273`** (`Orig FPR 1,29% / 0,78%`), vượt `SimpleDiff` (`0,9428 ± 0,0127 / 0,8498 ± 0,0183`).*

---

## 6. Full Ablation (9 biến thể MELD-CNN) + Đối chứng cùng CNN + Các baseline bổ sung & Hiệu năng

Chi tiết toàn bộ bảng **11 biến thể Ablation/Controls**, **12 mô hình đối chứng bổ sung trên cửa sổ chung `≥ 0,36 s` và `≥ 3,0 s`**, và **bảng đo thời gian Solo CPU không nhiễu nền** được trình bày đầy đủ tại [README.vi.md](../README.vi.md#ablation-thành-phần--đối-chứng-cùng-cnn-11-cấu-hình-trên-cpu) và [MELD-CNN/README.md](MELD-CNN/README.md).
