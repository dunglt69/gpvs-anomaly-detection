# Phát hiện bất thường trên GPVS-Faults

[English](README.md)

## Tóm tắt

Repo này ước lượng thời điểm bắt đầu lỗi và đánh giá phát hiện lỗi nhị phân chuyển chế độ giữa IPPT (`L`) và MPPT (`M`) trên bộ dữ liệu GPVS-Faults gồm 13 kênh. Bộ định vị điểm gãy hồi cứu `mmd_onset` (hiệu chuẩn F0 đồng bộ miền tìm kiếm `t ≥ 0,5 s` qua `_search_window()`) cung cấp mốc gán nhãn cho các bộ phát hiện cross-mode: **MELD-CNN** (**130 kênh nhân quả không mask** từ Gaussian MMD, Energy Distance và Lagged MMD; **`226.818` tham số**; `warmup_seconds = 0,025 s`, quyết định đầu tiên ở **`0,36 s`**), hai đối chứng cùng CNN (`SimpleDiff` và `ZeroPattern`), hai baseline CNN của Hoque (`Delta` và `Raw`), và các họ mô hình đối chứng ghép cặp (`Standalone` vs đặc trưng `MELD`).

Toàn bộ kết quả chuẩn hóa dưới đây được xác minh **100% trên CPU (`--device cpu`, 5 seeds `0..4`)**. Trên bản ghi đích gốc, **MELD-CNN** (`130ch`, mặc định áp feature dropout lên nhánh kề `G+E` và giữ sạch nhánh `Lag`, viết tắt `adj-FD`) đạt F1 lớp lỗi **`0,9452 ± 0,0155`** (`IPPT → MPPT`) và **`0,9262 ± 0,0233`** (`MPPT → IPPT`, **`0,9420`** trên cửa sổ chung `≥ 3 s`), với Healthy FPR chỉ **`1,35% / 1,13%`** trên 18 đoạn khỏe (`0,27% / 0,06%` trên 6 đoạn F0 thuần) và tỷ lệ bỏ sót lỗi sớm `≤ 2 s` chỉ **`16,7% / 4,4%`** (độ trễ xác nhận trung vị `0,55 s / 0,38 s`). So với đối chứng cùng kích thước **`SimpleDiff`** (`130ch`, cùng `226.818` tham số và mốc `0,36 s`), MELD-CNN vượt **`+10,2` điểm F1** ở chiều `MPPT → IPPT` (`0,9262` vs `0,8243`) và vượt **`+27,8 / +28,9` điểm phần trăm** tỷ lệ bắt lỗi sớm (`83,3% / 95,6%` vs `55,6% / 66,7%`).

## Môi trường thực nghiệm chuẩn MDPI & Cài đặt

Toàn bộ thực nghiệm chính, ablation, baselines, kiểm thử tự động (**`92/92 pytest` PASS**) và đo thời gian đơn tiến trình (solo) được chạy 100% trên CPU với cấu hình chính xác như sau:

| Thành phần môi trường | Cấu hình thực tế (100% CPU, tái lập hoàn toàn) |
|---|---|
| Hệ điều hành | Microsoft Windows 11 Pro (`Version 10.0.26300`, `Build 26300`, 64-bit) |
| Bộ xử lý (CPU) | 13th Gen Intel(R) Core(TM) i7-13650HX (`14` nhân vật lý, `20` luồng logic, xung cơ sở `2,60 GHz`) |
| RAM hệ thống / GPU VRAM | `23,73 GB` RAM · `0 MB` GPU VRAM (`--device cpu` cho mọi lượt chạy chuẩn) |
| Cấu hình luồng CPU | `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, `torch.set_num_threads(4)` |
| Phiên bản Python | Python `3.11.9` (`MSC v.1938 64 bit AMD64`) |
| Thư viện lõi | `PyTorch 2.14.1+cu126` (CPU backend, `MKL=True`, `OpenMP=True`), `NumPy 2.4.6`, `SciPy 1.17.1`, `Pandas 3.0.6`, `scikit-learn 1.9.1`, `LightGBM 4.7.0`, `ruptures 1.1.10`, `PyYAML 6.0.3`, `tqdm 4.70.1`, `pytest 9.2.0` |
| Giao thức đánh giá | 5 seeds cố định (`0, 1, 2, 3, 4`) × 2 hướng (`L→M`, `M→L`); loại vùng guard `±0,5 s` quanh onset khi tính metrics cửa sổ; chỉ tính trên cửa sổ đã quyết định; xác nhận `K = 3` liên tục (cửa sổ thứ 3), chặn báo nhầm vắt ngang biên và cho phép phục hồi cảnh báo sau reset |

### Cài đặt môi trường

```bash
git clone https://github.com/lmhtung/gpvs-anomaly-detection.git
cd gpvs-anomaly-detection
python -m venv .venv
source .venv/bin/activate          # PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Tải `CSV_Files.zip` và giải nén vào `data/` để các bản ghi nằm ở những đường dẫn như `data/CSV_Files/F0L.csv`. [Bộ dữ liệu GPVS-Faults v1 (CC BY 4.0)](https://data.mendeley.com/datasets/n76t439f65/1)

Kiểm chứng toàn bộ bộ test từ thư mục gốc (`92 passed, 0 failed, 0 skipped`):

```bash
python -m pytest -q
```

---

## Định vị mốc lỗi (`mmd_onset`), Độ nhạy & Các phương pháp phát hiện điểm gãy (CPD)

`mmd_onset` ước lượng một mốc bắt đầu lỗi cho mỗi bản ghi dựa trên `F0` cùng chế độ. Hàm dùng chung `_search_window()` đồng bộ miền hiệu chuẩn cực đại `F0` với `onset.search_start_seconds: 0.5`, xóa hoàn toàn méo hiệu chuẩn do cú nhảy khởi tạo virtual PMU `20 ms` đầu bản ghi (`224,28× / 243,93×` trên `Vabc`).

```bash
python -m mmd_onset.run
python -m mmd_onset.sensitivity --baseline-run outputs/mmd_onset/gpvs_13ch_no_warmup
python -m mmd_onset.baselines
```

### Bảng 12 mốc onset xác nhận (giây kể từ mẫu đầu tiên)

| Lỗi | MMD IPPT (s) | Hoque IPPT (s) | MMD MPPT (s) | Hoque MPPT (s) |
|---|---:|---:|---:|---:|
| F1 | 8,658944 | 8,669143 | 8,464054 | 8,469153 |
| F2 | 8,886397 | 8,901983 | 8,709326 | 8,729124 |
| F3 | 8,915716 | 8,929115 | 6,736324 | 6,469350 |
| F4 | — | — | — | — |
| F5 | 7,146661 | 7,169259 | 7,389519 | 7,409317 |
| F6 | 11,168875 | 11,208871 | 11,568810 | 11,588808 |
| F7 | 9,309017 | 9,329015 | 11,158790 | 11,168789 |

- **Kiểm tra độ nhạy (`15/15` cấu hình xác minh):** Trên đủ 15 cấu hình quét (`strong_peak_ratio ∈ [4.5, 8]`, `max_local_ratio ∈ [1.5, 2.5]`, `early_fraction ∈ [90%, 99%]`), cả 15 vẫn chọn đúng `12/12` bản ghi lỗi, **`0/8`** đoạn đối chứng khỏe báo nhầm, `0` onset thêm/mất và độ dịch lớn nhất là **`49,995 ms`**. [Chi tiết phương pháp MMD & đối chiếu onset](mmd_onset/README.md) · [Mốc onset của Hoque](https://github.com/KhandokerSamiulHoque/gpvs-fault-detection/blob/fefea5a9caee329a17832448c32818b03782b09d/results/onsets.csv)

### Đối chiếu các phương pháp phát hiện điểm gãy (CPU, 16 bản ghi)

*Độ lệch thời gian so với `mmd_onset` hay bảng mốc của Hoque đo mức độ nhất quán giữa các thuật toán định vị mốc lỗi.*

| Phương pháp định vị onset / CPD (CPU) | Bắt lỗi (`/12`) | Báo nhầm F0 (`/2`) | Cờ F4 (`/2`) | Lệch trung vị vs MMD (`ms`) | Lệch tối đa (`ms`) | Trong `≤ 50 ms` | Lệch trung vị vs Hoque (`ms`) | Thời gian (`s/file`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`mmd_onset` (Full)** | **12/12** | **0/2** | **0/2** | 0,00 | 0,00 | **12/12** | 19,80 | 5,281 |
| `mmd_onset` (Chỉ ED / Gaussian / Joint) | 8 / 11 / 11 | 0/2 | 0/2 | 0,0 / 10,2 / 40,0 | 0 / 1875 / 3432 | 8 / 10 / 7 | 17,7 / 30,0 / 70,0 | 5,281 |
| `mmd_onset` (Bỏ tinh chỉnh mẫu) | 12/12 | 0/2 | 0/2 | 18,40 | 34,90 | 12/12 | 39,98 | 5,281 |
| Mốc Hoque (`onsets.csv`) | 12/12 | 0/2 | 0/2 | 19,80 | 266,97 | 11/12 | 0,00 | — |
| KernelCPD-RBF (`ruptures`) | 11/12 | 0/2 | 0/2 | 10,20 | 30,00 | 11/12 | 10,00 | 0,395 |
| PELT-L2 (`ruptures`) | 9/12 | 0/2 | 1/2 | 20,00 | 43,00 | 9/12 | 20,00 | 1,720 |
| Multivariate CUSUM / PCA Hotelling T²+SPE | 12/12 | 0/2 | 2/2 | 8768 / 8174 | 11539 / 11059 | 0 / 1 | 8786 / 8189 | 0,285 |

---

## Phát hiện lỗi nhị phân cross-mode (100% CPU, 5 seeds)

### Lệnh huấn luyện, tạo kịch bản và chấm điểm

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

# Huấn luyện các mô hình chính trên CPU:
python main-detection/MELD-CNN/train.py --device cpu
python main-detection/Hoque/binary_delta.py --input delta --device cpu
python main-detection/Hoque/binary_delta.py --input raw --raw-from-start --device cpu

# Tạo bộ kịch bản chuẩn 68 đoạn (primary) hoặc bộ bổ sung 78 đoạn (supplementary):
python main-detection/make_scenarios.py --suite primary
python main-detection/make_scenarios.py --suite supplementary --output outputs/scenarios/scenarios_supplementary.csv

# Chấm checkpoint trên các kịch bản và xuất bảng so sánh:
python main-detection/MELD-CNN/scenarios.py --device cpu
python main-detection/Hoque/binary_delta.py --input delta --device cpu --evaluate-only
python main-detection/Hoque/binary_delta.py --input raw --raw-from-start --device cpu --evaluate-only
python main-detection/compare_starts.py
```

### Kết quả chính trên bản ghi gốc & lỗi sớm (`primary` 68 đoạn, CPU)

| Mô hình (CPU, 5 seeds) | Hướng | F1 (từ lúc dự đoán) | F1 (chung ≥ 3 s) | Orig FPR | Healthy FPR (18 đoạn) | AUROC | Early ≤ 2 s Missed | Early Clean Det | Early Confirm Delay (Clean) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MELD-CNN (`130ch`, `adj-FD`)** | `L→M` | **0,9452 ± 0,0155** | **0,9452** | **1,61%** | 1,35% | **0,9799** | **16,7%** | **83,3%** | 0,55 s (0,55 s) |
| **MELD-CNN (`130ch`, `adj-FD`)** | `M→L` | **0,9262 ± 0,0233** | **0,9420** | 1,34% | 1,13% | **0,9839** | **4,4%** | **84,4%** | **0,38 s (0,35 s)** |
| `SimpleDiff` (cùng CNN `130ch`) | `L→M` | 0,9464 ± 0,0078 | 0,9464 | 1,98% | 1,65% | 0,9795 | 44,4% | 55,6% | 0,39 s (0,39 s) |
| `SimpleDiff` (cùng CNN `130ch`) | `M→L` | 0,8243 ± 0,0496 | 0,8256 | **0,23%** | **0,21%** | 0,9514 | 33,3% | 63,3% | 0,14 s (0,15 s) |
| `ZeroPattern` (chẩn đoán zero-fill) | `L→M` | 0,4613 ± 0,0179 | 0,4613 | 10,83% | 9,47% | 0,8286 | 82,2% | 17,8% | 5,68 s (5,68 s) |
| `ZeroPattern` (chẩn đoán zero-fill) | `M→L` | 0,4514 ± 0,0426 | 0,4514 | 10,92% | 9,29% | 0,8141 | 85,6% | 14,4% | 6,25 s (6,25 s) |
| Hoque (Delta) | `L→M` | 0,8724 ± 0,0727 | 0,8724 | 6,23% | **0,73%** | 0,9758 | 51,1% | 48,9% | 1,55 s (1,55 s) |
| Hoque (Delta) | `M→L` | 0,6040 ± 0,0674 | 0,6040 | 30,65% | 32,42% | 0,7211 | 36,7% | 63,3% | 1,55 s (1,55 s) |
| Hoque (Raw) | `L→M` | 0,4106 ± 0,0206 | 0,5169 | 89,26% | 80,77% | 0,7712 | 70,0% | 0,0% | 0,07 s (—) |
| Hoque (Raw) | `M→L` | 0,4446 ± 0,0457 | 0,5409 | 72,85% | 66,53% | 0,7462 | 50,0% | 1,1% | 0,07 s (0,21 s) |

### Kết quả theo kịch bản cắt đoạn & bộ bổ sung 78 đoạn (`--suite supplementary`, CPU)

| Kịch bản | Chỉ số | L→M MELD-CNN | L→M SimpleDiff | L→M Delta | L→M Raw | M→L MELD-CNN | M→L SimpleDiff | M→L Delta | M→L Raw |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `onset_after_1` (68 & 78) | F1 | 0,732 | 0,700 | 0,711 | 0,913 | 0,675 | 0,495 | 0,825 | 0,874 |
| `onset_after_1.5` (68 & 78) | F1 | 0,847 | 0,777 | 0,757 | 0,861 | 0,786 | 0,565 | 0,808 | 0,833 |
| `onset_after_2` (68 & 78) | F1 | **0,904** | 0,814 | 0,767 | 0,812 | **0,842** | 0,616 | 0,797 | 0,795 |
| `onset_after_3` (78 đoạn) | F1 / Det | **0,956** / 90,0% | 0,884 / 93,3% | 0,858 / 80,0% | 0,731 / 30,0% | **0,893** / **93,3%** | 0,674 / 80,0% | 0,814 / 63,3% | 0,730 / 53,3% |
| `pre_existing` `+1 s` (78 đoạn) | F1 / Det | 0,582 / 40,0% | 0,489 / 40,0% | 0,840 / 40,0% | 0,975 / 92,0% | 0,458 / 48,0% | 0,203 / 28,0% | 0,910 / 56,0% | 0,910 / 96,0% |
| `healthy_start` (6 F0, 78 đoạn) | FPR | 0,27% | **0,00%** | 0,02% | 50,48% | 0,06% | **0,04%** | 41,01% | 39,50% |

### Kiểm chứng chéo trên bộ mốc onset độc lập của Hoque (`onsets.csv`, CPU)

- **MELD-CNN (`130ch`, `adj-FD`):** `L→M` F1 **`0,9570 ± 0,0129`** (`FPR 1,29%`, Early `≤ 2 s` Detected **`82,2%`**, Delay `0,62 s`) · `M→L` F1 **`0,9332 ± 0,0273`** (`FPR 0,78%`, Early `≤ 2 s` Detected **`98,9%`**, Delay `0,39 s`).
- **`SimpleDiff` (cùng CNN `130ch`):** `L→M` F1 `0,9428 ± 0,0127` (`FPR 1,87%`, Early `≤ 2 s` Detected `58,9%`, Delay `0,27 s`) · `M→L` F1 `0,8498 ± 0,0183` (`−8,34` điểm, Early `≤ 2 s` Detected `66,7%`, Delay `0,16 s`).

---

## Ablation thành phần & Đối chứng cùng CNN (11 cấu hình trên CPU)

```bash
python main-detection/MELD-CNN/ablation.py --include-controls --device cpu
```

| Biến thể (CPU, 5 seeds, `primary` 68 đoạn) | Kênh / Tham số | F1 gốc (`L→M / M→L`) | Orig FPR (`L→M / M→L`) | Healthy FPR (18) | AUROC (`L→M / M→L`) | Early F1 (`≤ 2 s`) | Early Det (`≤ 2 s`) | Early Clean (`≤ 2 s`) | Early Med Delay `s` (Clean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MELD-CNN` (`G+E+L`, `adj-FD`)** | `130` / `226.818` | **0,945 / 0,926** | 1,6% / 1,3% | 1,4% / 1,1% | 0,980 / 0,984 | **0,832 / 0,772** | **83% / 96%** | **83% / 84%** | **0,55 / 0,38** (0,55 / 0,35) |
| `G+E+L_sym_fd` (drop cả Lag) | `130` / `226.818` | 0,949 / 0,892 | 2,2% / 2,1% | 1,9% / 1,7% | 0,988 / 0,974 | 0,847 / 0,760 | 83% / 86% | 81% / 78% | 0,63 / 0,33 (0,63 / 0,33) |
| `G+E+L_no_fd` (không FD) | `130` / `226.818` | 0,942 / 0,923 | 1,0% / 2,0% | 0,9% / 2,2% | 0,971 / 0,988 | 0,833 / 0,763 | 83% / 100% | 80% / 67% | 0,67 / 0,43 (0,67 / 0,34) |
| `G+E` (`−L`) | `91` / `214.338` | 0,861 / 0,823 | 7,6% / 6,6% | 6,7% / 6,0% | 0,964 / 0,930 | 0,890 / 0,821 | 96% / 97% | 70% / 78% | 0,20 / 0,29 (0,19 / 0,25) |
| `G+L` (`−E`) | `91` / `214.338` | **0,962 / 0,934** | **0,8% / 1,1%** | **0,7% / 1,0%** | 0,981 / 0,983 | 0,831 / 0,770 | 80% / 99% | 80% / 90% | 0,72 / 0,65 (0,72 / 0,63) |
| `E+L` (`−G`) | `78` / `210.178` | 0,955 / 0,921 | 2,0% / 0,0% | 1,7% / 0,0% | 0,993 / 0,989 | 0,743 / 0,560 | 83% / 88% | 83% / 88% | 1,63 / 1,21 (1,63 / 1,21) |
| `G` (chỉ Gaussian MMD) | `52` / `201.858` | 0,900 / 0,773 | 4,8% / 12,9% | 4,3% / 10,8% | 0,978 / 0,907 | 0,896 / 0,847 | 84% / 84% | 74% / 64% | 0,42 / 0,35 (0,41 / 0,35) |
| `E` (chỉ Energy Dist.) | `39` / `197.698` | 0,617 / 0,457 | 19,0% / 34,4% | 17,0% / 36,5% | 0,839 / 0,658 | 0,798 / 0,710 | 100% / 77% | 39% / 1% | 0,08 / 0,31 (0,07 / 0,05) |
| `L` (chỉ Lag MMD) | `39` / `197.698` | 0,902 / 0,968 | 6,7% / 0,0% | 4,7% / 0,0% | 0,997 / 0,999 | 0,812 / 0,646 | 83% / 89% | 83% / 89% | 1,57 / 1,57 (1,57 / 1,57) |
| **Control 1: `SimpleDiff`** | **`130` / `226.818`** | 0,946 / **0,824** | 2,0% / 0,2% | 1,7% / 0,2% | 0,980 / 0,951 | 0,766 / 0,561 | **56% / 67%** | **56% / 63%** | 0,39 / 0,14 (0,39 / 0,15) |
| **Control 2: `ZeroPattern`** | **`130` / `226.818`** | **0,461 / 0,451** | 10,8% / 10,9% | 9,5% / 9,3% | 0,829 / 0,814 | **0,072 / 0,074** | **18% / 14%** | **18% / 14%** | **5,68 / 6,25** (5,68 / 6,25) |

---

## Các mô hình đối chứng bổ sung trên cửa sổ chung (`≥ 0,36 s` và `≥ 3,0 s`)

```bash
python main-detection/baselines.py --device cpu
```

Toàn bộ 12 mô hình đối chứng ghép cặp trên CPU — gồm nhóm **Dạng bảng** (`LogReg`, `LightGBM`), **Học sâu chuỗi** (`PatchTST` thống nhất `60` epoch) và **Không giám sát chỉ F0** (`PCA`, `iForest`, `1D-CAE`) trên cả đầu vào `Standalone` và đặc trưng `130ch MELD` — được chấm trên cả cửa sổ riêng lẫn cửa sổ chung (`baselines_common_window_summary.csv`). (`1D-TCN` và `BiGRU` vẫn được hỗ trợ đầy đủ trong CLI `baselines.py`, không trộn số CUDA cũ vào bảng chuẩn CPU này.)

| Họ mô hình | Mô hình (100% CPU, 5 seeds) | F1 chung `≥ 0,36 s` (`L→M / M→L`) | F1 chung `≥ 3,0 s` (`L→M / M→L`) | AUROC (`L→M / M→L`) | Orig FPR (`L→M / M→L`) | Healthy FPR (18) | Early F1 `≥ 0,36 s` | Early Clean Det (`≤ 2 s`) | Early Clean Delay `s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dạng bảng | Standalone `LogReg` | 0,681 / 0,648 | 0,681 / 0,673 | 0,956 / 0,751 | 0,0% / 8,8% | 0,0% / 7,3% | 0,680 / 0,729 | 50% / 17% | 0,09 / 0,05 |
| Dạng bảng | **MELD `LogReg`** | **0,902 / 0,915** | **0,902 / 0,953** | 0,913 / 0,993 | 0,8% / 3,5% | 0,7% / 2,9% | 0,796 / 0,743 | **89% / 83%** | 0,57 / 0,51 |
| Dạng bảng | Standalone `LightGBM` | 0,333 / 0,421 | 0,408 / 0,506 | 0,538 / 0,603 | 99,3% / 100,0% | 98,3% / 100,0% | 0,792 / 0,915 | 0% / 0% | — / — |
| Dạng bảng | MELD `LightGBM` *(clock split)* | 1,000 / 0,978 | 1,000 / 0,978 | 1,000 / 1,000 | 0,0% / 0,0% | 0,0% / 0,0% | 0,551 / 0,465 | 57% / 76% | 3,07 / 1,31 |
| Học sâu chuỗi | Standalone `PatchTST` (60 ep) | 0,534 / 0,393 | 0,554 / 0,473 | 0,792 / 0,258 | 13,2% / 98,6% | 11,0% / 98,8% | 0,596 / 0,863 | 50% / 0% | 0,05 / — |
| Học sâu chuỗi | **MELD `PatchTST` (60 ep)** | **0,937 / 0,851** | **0,939 / 0,868** | 0,993 / 0,975 | 3,1% / 3,2% | 2,6% / 2,7% | **0,834 / 0,738** | **97% / 70%** | **0,29 / 0,33** |
| Không giám sát | Standalone `PCA-KDE-KLD` (F0) | 0,409 / 0,427 | 0,496 / 0,513 | 0,818 / 0,828 | 100,0% / 100,0% | 100,0% / 100,0% | 0,919 / 0,924 | 0% / 0% | — / — |
| Không giám sát | MELD `PCA-T²+SPE` (F0) | 0,409 / 0,427 | 0,496 / 0,513 | **0,999 / 0,938** | 100,0% / 100,0% | 100,0% / 100,0% | 0,919 / 0,924 | 0% / 0% | — / — |
| Không giám sát | Standalone `iForest` (F0) | 0,409 / 0,427 | 0,496 / 0,513 | 0,745 / 0,689 | 99,9% / 100,0% | 99,9% / 100,0% | 0,919 / 0,924 | 0% / 0% | — / — |
| Không giám sát | MELD `iForest` (F0) | 0,549 / 0,461 | 0,726 / 0,620 | 0,881 / 0,669 | 53,6% / 51,1% | 55,2% / 52,1% | 0,915 / 0,866 | 0% / 0% | — / — |
| Không giám sát | Standalone `1D-CAE` (F0) | 0,409 / 0,427 | 0,496 / 0,513 | 0,577 / 0,868 | 100,0% / 100,0% | 100,0% / 100,0% | 0,919 / 0,924 | 0% / 0% | — / — |
| Không giám sát | MELD `1D-CAE` (F0) | 0,409 / 0,427 | 0,496 / 0,513 | **1,000 / 0,884** | 100,0% / 100,0% | 100,0% / 100,0% | 0,919 / 0,924 | 0% / 0% | — / — |
| Đối chiếu | **`MELD-CNN` (`130ch`, `adj-FD`)** | **0,945 / 0,926** | **0,945 / 0,942** | **0,980 / 0,984** | **1,6% / 1,3%** | **1,4% / 1,1%** | **0,832 / 0,772** | **83% / 84%** | **0,55 / 0,35** |

---

## Hiệu năng & Thời gian suy luận Solo CPU (`i7-13650HX`, 4 luồng, `0 MB` VRAM)

Đo đơn tiến trình (solo CPU, không có tác vụ nền cạnh tranh; tốc độ đọc CSV: **`158,9 ms/file`**). Bộ trích xuất đặc trưng MELD đạt **`3,239 ms` / cửa sổ `20 ms`** (`2,156 s/file` — **nhanh hơn `6,2×` ngân sách thời gian thực `20 ms` thuần trên CPU**), và suy luận `MELD-CNN` chỉ thêm **`0,0288 ms/cửa sổ`**.

| Mô hình (Solo CPU, 4 luồng) | # Tham số | Fit F0 (`s`) | Trích xuất (`ms/cửa sổ 20 ms`) | Train (`s/epoch`) | Train (`s/seed`) | Inference (`ms/cửa sổ 20 ms`) | Inference (`ms/file`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`MELD-CNN` (`130ch`, `adj-FD`)** | 226.818 | 3,23 | **3,239** | 0,564 | 33,8 (60 ep) | **0,0288** | 20,26 |
| `SimpleDiff` (`130ch` control) | 226.818 | 0,19 | 0,108 | 0,564 | 33,8 (60 ep) | 0,0288 | 20,26 |
| Hoque (Delta) | 26.050 | 0,00 | 0,020 | 0,354 | 5,3 (15 ep) | 0,0407 | 29,32 |
| Hoque (Raw) | 26.050 | 0,00 | 0,015 | 0,467 | 7,0 (15 ep) | 0,0322 | 23,21 |
| Standalone `LogReg` | 105 | 0,00 | 0,151* | 0,044 | 0,04 | 0,0005 | 0,29 |
| **MELD `LogReg`** | 391 | 3,23 | 3,239 | 0,015 | 0,02 | 0,0007 | 0,42 |
| Standalone `LightGBM` | 9.300 | 0,00 | 0,151* | 0,403 | 0,40 | 0,0021 | 1,33 |
| MELD `LightGBM` | 9.300 | 3,23 | 3,239 | 1,510 | 1,51 | 0,0069 | 4,46 |
| Standalone `PatchTST` (60 ep) | 83.906 | 0,00 | 0,056* | 1,326 | 79,56 (60 ep) | 0,0240 | 15,80 |
| **MELD `PatchTST` (60 ep)** | 100.546 | 3,23 | 3,239 | 0,632 | 37,92 (60 ep) | 0,0244 | 15,71 |
| Standalone `PCA-KDE-KLD` (F0) | 364 | 0,00 | 0,151* | 0,609 | 0,61 | 0,3358 | 216,32 |
| MELD `PCA-T²+SPE` (F0) | 5.850 | 3,23 | 3,239 | 0,006 | 0,01 | 0,0021 | 1,36 |
| Standalone `iForest` (F0) | 31.090 | 0,00 | 0,151* | 0,184 | 0,18 | 0,0077 | 4,94 |
| MELD `iForest` (F0) | 34.552 | 3,23 | 3,239 | 0,185 | 0,19 | 0,0093 | 6,00 |
| Standalone `1D-CAE` (F0, 40 ep) | 38.349 | 0,00 | 0,056* | 0,126 | 5,05 (40 ep) | 0,0614 | 40,48 |
| MELD `1D-CAE` (F0, 40 ep) | 90.882 | 3,23 | 3,239 | 0,103 | 4,10 (40 ep) | 0,0400 | 25,78 |

*\*Thời gian trích xuất các baseline Standalone đo trên bundle nguồn + kịch bản của `baselines.py`; toàn bộ `MELD_*` dùng chung bộ trích xuất MELD solo `3,239 ms/cửa sổ`.*

---

## Mã nguồn & Báo cáo chi tiết

- [Định vị onset bằng MMD & các phương pháp CPD](mmd_onset/README.md) · [cấu hình](mmd_onset/config.yaml)
- [Báo cáo CPU đầy đủ (theo bản ghi, ablation, baselines, hiệu năng)](main-detection/RESULTS_MMD.md)
- [Hướng dẫn MELD-CNN](main-detection/MELD-CNN/README.md) · [thiết kế mô hình](main-detection/docs.md) · [sơ đồ tiền xử lý](main-detection/MELD-CNN/detail.md)
- [Các baseline Hoque](main-detection/Hoque/README.md) · [kiểm toán rò rỉ dữ liệu](leakage/README.md)
- [Chạy toàn bộ thí nghiệm](main-detection/retrain.py) · [tạo kịch bản](main-detection/make_scenarios.py) · [ablation](main-detection/MELD-CNN/ablation.py) · [các baseline bổ sung](main-detection/baselines.py)

Mã nguồn dùng giấy phép MIT. Mã CNN chuyển thể từ Hoque đi kèm thông báo bản quyền gốc. [Giấy phép của repo](LICENSE) · [Giấy phép CNN của Hoque](main-detection/Hoque/LICENSE)
