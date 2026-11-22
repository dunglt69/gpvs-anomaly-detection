# Đối chiếu G với gpvs-fault-detection

Đối chiếu trực tiếp mã và kết quả trong `../gpvs-fault-detection/`, gồm các
script 03, 04, 07, 12, 13 và README. Đây là đánh giá phạm vi trùng với bản
repo cục bộ, chưa phải kết luận novelty so với toàn bộ tài liệu nghiên cứu.
Không chạy lại pipeline của repo tham chiếu trong lần đối chiếu này.

**Kết luận:** G hiện phù hợp làm bộ kiểm tra độ tin cậy cho `mmd_onset` và
thí nghiệm nhận diện bản ghi. Phần lớn ý tưởng kiểm tra đã có tiền lệ trong
repo Hoque; chưa đủ cơ sở trình bày G như một đóng góp phương pháp độc lập.

## G1 — độ nhạy theo onset và guard band: trùng ý tưởng cốt lõi

Trong [07_sensitivity.py](../gpvs-fault-detection/code/07_sensitivity.py),
`run()` xây lại nhãn từ onset đã dịch, bỏ vùng đệm, tính lại đặc trưng delta,
rồi train/test RF và LightGBM theo hai hướng cross-mode. Các vòng lặp cuối
file đã quét:

- onset shift −1/−0,5/−0,25/0/+0,25/+0,5/+1 s;
- guard band 0,25/0,5/1 s;
- baseline length 2/3/4 s.

Có kết quả thực nghiệm trong
[sensitivity.csv](../gpvs-fault-detection/results/sensitivity.csv), không chỉ
là mô tả dự kiến. Vì vậy nhận định cũ rằng chưa có kiểm tra sai số onset là sai.

G1 của nghiên cứu này thay đối tượng đánh giá: identity trong từng mode và
phát hiện pre/post nhị phân LORO, thay vì phân loại normal/loại lỗi cross-mode.
G1 còn dùng common cohort trên toàn lưới, phân công random cố định cho từng
raw window, vùng đệm pre/post riêng và quét tích Descartes. Đây là những khác
biệt thiết kế giúp diễn giải độ nhạy chặt hơn; chúng chưa tạo thành phương
pháp sensitivity mới. Hoque đã cố định tập sáu nhãn khi báo `macro_f1_six`,
nhưng tập nhãn cố định không đồng nghĩa cùng tập bản ghi và hỗ trợ dữ liệu
được giữ cố định trên toàn lưới.

## G2 — prefix cố định: khác vai trò, đóng góp bổ trợ

Cần phân biệt hai phép dùng đoạn đầu:

- Trong `07_sensitivity.py`, các prefix 2/3/4 s dùng để tính baseline của
  đặc trưng delta. Train/test được lấy từ sau prefix và ngoài vùng đệm onset.
- Trong G2, chính các cửa sổ prefix là đầu vào classifier nhận diện bản ghi;
  bước chọn cửa sổ không đọc onset. G2 khớp số cửa sổ giữa các bản ghi và có
  thêm cohort chứa F4.

Do đó G2 không tái lập đúng phép quét baseline length. Tuy nhiên câu hỏi
"đoạn được coi là tiền lỗi có mang danh tính bản ghi không?" đã được E2 của
[04_experiments.py](../gpvs-fault-detection/code/04_experiments.py) kiểm tra
bằng random và blocked split. G2 nên là đối chứng bổ sung cho E: bằng chứng
identity còn tồn tại khi bỏ phụ thuộc vào onset trong bước chọn mẫu. Không
tuyên bố đây là phát hiện đầu tiên về shortcut trên GPVS-Faults.

## G3 — F0 calibration/test: nguyên tắc cũng đã có

[12_detection_heldout.py](../gpvs-fault-detection/code/12_detection_heldout.py)
đã tách việc đặt ngưỡng khỏi đánh giá báo động giả:

- ngưỡng là percentile 99,5 của điểm trên F0 trong đoạn 4–9 s;
- báo động giả của F0 được chấm từ 9 s đến cuối;
- kiểm tra thêm vùng pre-onset của các fault recording;
- giữ lại kết quả phiên bản cũ lấy ngưỡng từ toàn bộ F0.

Các kết quả nằm trong
[detection_results.csv](../gpvs-fault-detection/results/detection_results.csv).
README báo static detector có false-alarm rate F0 held-out 97,3% ở M và 79,9%
ở L, trong khi sliding detector đạt 0 trên các đoạn F0 đó. Không đối chiếu
trực tiếp những tỷ lệ này với G3: detector, support và tiêu chí báo động khác nhau.

G3 triển khai kiểm tra trên MMD thay cho Hotelling T²/sliding baseline. G3
tách ba khối raw fit/calibration/test có embargo, giữ cùng điểm test cho các
cách đặt ngưỡng, và có đối chứng cố ý dùng test_peak. Những chi tiết này khác
repo Hoque, nhưng nguyên tắc không đặt ngưỡng trên chính dữ liệu đánh giá đã
có tiền lệ trực tiếp.

Với ngưỡng `m × max(minimum, fit_peak, test_peak)`, peak ratio trên test bị
chặn bởi `1/m`. Đây là hệ quả đại số, không tự nó là phát hiện thực nghiệm
mới. Run G hiện tại không có onset giả cuối cùng ở cả nhánh calibration giữ
riêng lẫn test-tuned; vì vậy chưa chứng minh cách dùng F0 làm thay đổi quyết
định onset cuối cùng. Ngoài ra G3 mới kiểm tra F0, chưa tính lại toàn bộ onset
của các fault recording dưới từng chế độ calibration để đo tác động xuống E/B.

## Định vị lại trong nghiên cứu

Giữ G như robustness/validation của MMD và E; mức đóng góp độc lập hiện tại
thấp so với repo đã đối chiếu. Common cohort, fixed-window assignment và
embargo là cách tổ chức kiểm tra, không nên tự gán thành novelty cao.

Một câu hỏi cụ thể hơn cho E là: **sau khi trừ baseline từng bản ghi, thông
tin danh tính còn nằm ở kênh/đặc trưng nào?** H4 trong
[13_checks.py](../gpvs-fault-detection/code/13_checks.py) đã so raw và delta trên
E2, nên chỉ thêm phép trừ baseline cũng chưa đủ tạo khác biệt. Nhưng
[README](../gpvs-fault-detection/README.md) ghi rõ việc định vị đặc trưng mang
shortcut còn lại sau referencing chưa được kiểm tra trong repo này. E hiện
mới ablation trên raw descriptors, chưa trả lời đầy đủ câu hỏi đó.

Nếu tiếp tục B, cần nêu rõ khác biệt với H1 của `13_checks.py`: H1 xáo nhãn
từng cửa sổ trong train và chấm theo nhãn thật; B gán nhãn tùy ý một cách
nhất quán theo bản ghi ở cả train và test. Hai đối chứng kiểm tra hai cơ chế
khác nhau, dù đều thuộc họ label randomization chuẩn.
