# Kết quả thí nghiệm E và B (GPVS-Faults, đoạn trước onset)

Script: [e_b_experiments.py](e_b_experiments.py). Bảng gốc: `results/E_identity.csv`, `results/E_control.csv`, `results/B_partitions.csv`.

**Thiết lập.** Cửa sổ 0,1 s không chồng lấn, bỏ 0,5 s đầu. Đoạn "trước onset" kết thúc 0,5 s trước onset của `mmd_onset`. F0 lấy từ 0,5 đến 8,0 s. F4 bị loại vì không có onset. Mỗi mode có 7 bản ghi (F0, F1, F2, F3, F5, F6, F7). Đặc trưng gồm 20 thành phần: mean và std của 7 kênh DC, rms của 6 kênh AC. Mô hình là Random Forest. Khoảng tin cậy (CI) là bootstrap theo bản ghi (n = 7), nên rất rộng.

## Điều chỉnh so với kế hoạch
Hoán vị nhãn 1–1 giữa các bản ghi (7 lớp) không đổi phân hoạch dữ liệu, nên điểm không đổi và phép thử vô nghĩa. B được đổi thành: so phân hoạch nhị phân thật (F0 và các bản ghi lỗi) với mọi phân hoạch bản ghi ngẫu nhiên (7 phân hoạch 1-vs-6 và 35 phân hoạch 3-vs-4).

## E — định vị lối tắt (nhận diện bản ghi, 7 lớp, chance 0,143)

| Tập đặc trưng | L, random | M, random |
|---|---:|---:|
| Tất cả 20 | 0,988 | 0,998 |
| Chỉ `mean_Vpv` | 0,843 | **1,000** |
| Bỏ `mean_Vpv`, `mean_Ipv` | 0,902 | 0,718 |
| Bỏ toàn bộ mean DC | 0,850 | 0,705 |
| Chỉ mean DC | 0,968 | 0,997 |
| Chỉ std DC | 0,356 | 0,275 |
| Chỉ rms AC | 0,853 | 0,684 |

Kiểm soát (leave-one-record-out, normal trước onset và fault sau onset, balanced accuracy trung bình, 5–6 bản ghi): L: tất cả 0,752; bỏ Vpv/Ipv 0,736; bỏ mean DC 0,735. M: tất cả 0,798; bỏ Vpv/Ipv 0,798; bỏ mean DC 0,735. F6 và F7 (đổi tham số PI) luôn ≈ 0,5 với mọi tập đặc trưng.

**Đối chiếu tiêu chí:**
- **M — đúng một phần.** `mean_Vpv` một mình đạt 1,000 (≥ 0,9, đạt). Nhưng bỏ mean DC chỉ giảm 0,29 (cần ≥ 0,5, không đạt). Danh tính còn lại nằm ở rms AC (0,684).
- **L — không đạt.** `mean_Vpv` một mình 0,843 (< 0,9). Bỏ mean DC chỉ giảm 0,14. Lối tắt phân tán: rms AC một mình đã đạt 0,853.
- **Kiểm soát:** bỏ Vpv/Ipv không làm giảm phát hiện rõ (≤ 0,016). Bỏ toàn bộ mean DC giảm 0,063 ở M, vượt ngưỡng 0,05.
- **Kết luận E:** giả thuyết "lối tắt nằm ở mức DC" chỉ đúng với mode M và chỉ ở mức "chiếm ưu thế", không phải "duy nhất". Kênh `Vpv` là nguồn rõ nhất, nhưng nguồn thứ hai (biên độ AC theo điểm làm việc) vẫn đủ để nhận diện bản ghi ở mức 0,68–0,85.

## B — phân hoạch bản ghi (độ chính xác cân bằng, chia ngẫu nhiên cửa sổ)

| Mode | Phân hoạch thật (F0 vs lỗi) | 1-vs-6 ngẫu nhiên (n=7) | 3-vs-4 ngẫu nhiên (n=35) |
|---|---:|---:|---:|
| L | 1,000 | trung bình 0,929 (0,690–1,000) | trung bình 0,971 (0,891–1,000) |
| M | 0,929 | trung bình 0,960 (0,895–1,000) | trung bình 0,978 (0,939–1,000) |

Mọi cửa sổ ở đây đều thuộc đoạn trước onset, tức là bình thường về vật lý. Phân hoạch thật không tách khỏi phân hoạch ngẫu nhiên: ở M, 100% phân hoạch 3-vs-4 đạt ≥ điểm của phân hoạch thật. Ở L, 3% đạt ≥ điểm thật (vì 1,000 là trần).

Khi giữ lại bản ghi (LORO), accuracy của phân hoạch thật là 0,857 (L) và 0,721 (M). Mức 0,857 bằng đúng baseline "luôn đoán lỗi" (6/7). Với 3-vs-4, trung bình LORO chỉ 0,41, dưới 0,5.

**Kết luận B:** đúng. Điểm cao dưới random split không phụ thuộc phân hoạch có ý nghĩa vật lý hay không, và biến mất khi giữ lại bản ghi.

## Hạn chế
- Chỉ 7 bản ghi mỗi mode, một mô hình (RF), một bộ đặc trưng thô. CI theo bản ghi rất rộng.
- Phép kiểm soát phát hiện có 5–6 bản ghi và F3M không có cửa sổ sau onset. Kết quả chỉ mang tính định hướng, không dùng để so mô hình.
- Script đã được dọn một dòng mã thừa sau khi chạy (không đổi hành vi). Kết quả chưa chạy lại.
