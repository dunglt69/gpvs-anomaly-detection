# Kết quả G — onset sensitivity và kiểm tra F0

Run mặc định đã hoàn tất: [results/G/gpvs_g/manifest.json](results/G/gpvs_g/manifest.json).
Thiết kế và cách chạy lại: [README_G.md](README_G.md).

**Định vị nghiên cứu:** các kết quả này là kiểm tra độ tin cậy cho MMD/E.
Quét onset và tách F0 calibration/test đã có tiền lệ trong repo Hoque, nên
không dùng G hiện tại để khẳng định novelty phương pháp độc lập. Xem
[G_OVERLAP_REVIEW.md](G_OVERLAP_REVIEW.md).

RF 100 cây, ba seed 0/1/2. Quét 15 cấu hình: dịch onset −0,25/−0,10/0/+0,10/+0,25 s,
đệm pre 0,2/0,5/1,0 s và đệm post 0,2 s. Dùng cùng 7 bản ghi mỗi mode cho
identity; detection có 6 bản ghi L và 5 bản ghi M. F3M không đủ post trong
toàn bộ lưới và chỉ cung cấp dữ liệu pre khi là nguồn normal. F4 không tham
gia G1 vì không có onset. Số mẫu, trạng thái và cohort nằm trong
[G_coverage.csv](results/G/gpvs_g/G_coverage.csv) và
[G_cohorts.csv](results/G/gpvs_g/G_cohorts.csv).

## G1 — bằng chứng nhận diện bản ghi bền trong lưới đã quét

Khoảng dưới đây là **min–max của macro recall trung bình ba seed qua 15
cấu hình**, không phải CI:

| Đặc trưng | L random | M random | L blocked | M blocked |
|---|---:|---:|---:|---:|
| Tất cả | 0,982–0,997 | 0,968–0,981 | 0,995–1,000 | 0,993–1,000 |
| Chỉ mean Vpv | 0,852–0,867 | 1,000–1,000 | 0,835–0,853 | 0,995–1,000 |
| Bỏ toàn bộ mean DC | 0,847–0,875 | 0,631–0,684 | 0,940–0,969 | 0,827–0,873 |
| Chỉ RMS AC | 0,851–0,878 | 0,629–0,689 | 0,918–0,953 | 0,836–0,862 |

Chance của identity là 1/7. Kết quả hỗ trợ sự tồn tại của thông tin nhận diện
bản ghi dưới các thay đổi onset/buffer đã thử. Mean Vpv đặc biệt mạnh ở M;
bỏ mean DC vẫn còn nhiều thông tin, nhất là ở blocked split.

Với detection dùng tất cả đặc trưng, macro balanced accuracy nằm trong
0,726–0,749 ở L và 0,798–0,800 ở M. FPR trung bình trên pre là 0,041–0,060
ở L và 0–0,004 ở M; recall trên post là 0,503–0,557 ở L và 0,600 ở M.
Đây là đánh giá bằng nhãn proxy theo onset đã dịch, không phải độ chính xác
so với ground truth vật lý. Cần đọc từng bản ghi để tránh trung bình che
khuất các loại lỗi yếu.

Chi tiết: [G_identity_summary.csv](results/G/gpvs_g/G_identity_summary.csv),
[G_detection_summary.csv](results/G/gpvs_g/G_detection_summary.csv).

## G2 — prefix cố định vẫn cho phép nhận diện bản ghi

Ví dụ prefix từ sau 0,5 s đến trước 3 s, 25 cửa sổ mỗi bản ghi, cohort 7 bản
ghi như E/B, random split, trung bình ba seed:

| Đặc trưng | L | M |
|---|---:|---:|
| Tất cả | 0,912 | 0,895 |
| Chỉ mean Vpv | 0,815 | 1,000 |
| Bỏ toàn bộ mean DC | 0,555 | 0,353 |

Phần này không dùng onset để chọn cửa sổ. Nó củng cố rằng kết quả identity
không chỉ xuất hiện nhờ cách cắt theo onset hiện tại. Prefix vẫn chưa được
xác nhận khỏe độc lập; việc rút ngắn đoạn dữ liệu cũng giảm số mẫu, nên
không quy mức giảm so với G1 hoàn toàn cho sai số onset.

Cả prefix 2/3/4 s và cohort có thêm F4 nằm trong
[G_prefix_summary.csv](results/G/gpvs_g/G_prefix_summary.csv).

## G3 — tách vượt ngưỡng nhánh khỏi onset giả cuối cùng

Mỗi F0 được chia thành fit/calibration/test theo thứ tự thời gian, bỏ 0,1 s
quanh hai ranh giới. Ba giao thức dưới đây chấm trên cùng điểm test:

| Giao thức | F0L: điểm vượt ngưỡng Gaussian dài | F0M: điểm vượt ngưỡng Gaussian dài | Có onset giả cuối cùng L/M |
|---|---:|---:|---|
| Fit-only | 12/358 (3,35%) | 0/349 | Không / Không |
| Calibration giữ riêng | 1/358 (0,28%) | 0/349 | Không / Không |
| Test-tuned, đối chứng vòng tròn | 0/358 | 0/349 | Không / Không |

Energy và joint không có điểm test vượt ngưỡng trong ba giao thức này.
Điểm vượt ngưỡng Gaussian chưa đủ sinh onset vì còn quy tắc chọn nhánh và
xác nhận. Resubstitution trên toàn bộ F0 cũng không sinh onset giả, nhưng
test đã tham gia hiệu chỉnh nên đây không phải kiểm chứng độc lập.

Đối chứng test-tuned chặn peak ratio trên test ở tối đa 1/1,2 theo cấu trúc
đặt ngưỡng. Tuy nhiên **hai khối test hiện tại không cho thấy vòng tròn làm
thay đổi quyết định có/không onset**: giao thức calibration giữ riêng cũng
không có onset giả. Không suy từ hai khối cùng F0 ra false-alarm rate trên
các lần chạy mới, và không loại được ảnh hưởng của việc chọn cấu hình bằng
cách xem dữ liệu trước đó.

Chi tiết: [G_f0_calibration.csv](results/G/gpvs_g/G_f0_calibration.csv),
[G_f0_blocks.csv](results/G/gpvs_g/G_f0_blocks.csv),
[f0_evidence/](results/G/gpvs_g/f0_evidence/).

## Kiểm chứng triển khai

- 24 kiểm thử G/MMD pass, gồm gap, tọa độ onset, split cố định, common cohort,
  CSV rỗng có schema và phép hiệu chỉnh không dùng test.
- Trên run thật, đã xác nhận các vai trò F0 không giao raw samples và cả ba
  giao thức có chính xác cùng điểm MMD test trước khi chia ngưỡng.
- Run lưu 6.300 dòng identity, 1.485 dòng detection và 2.700 dòng prefix theo
  bản ghi/seed; manifest và source snapshot xác định dữ liệu/mã của lượt chạy.

G hiện chưa chạy lại toàn bộ phân hoạch B. Các số không phải phép tái lập
chính xác CSV E/B cũ vì G dùng lưới cửa sổ và split cố định riêng.
