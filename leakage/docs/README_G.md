# Thí nghiệm G — độ nhạy và tính vòng tròn của onset

G là bộ kiểm tra robustness/validation cho MMD và phép nhận diện bản ghi.
Repo Hoque đã có quét onset/guard/baseline (`07_sensitivity.py`) và tách F0
calibration/test (`12_detection_heldout.py`). G hiện chưa được xem là đóng
góp phương pháp độc lập; xem [đối chiếu trực tiếp](G_OVERLAP_REVIEW.md).

Chạy từ thư mục gốc workspace, trong môi trường có các thư viện ở
`anomaly-detection/mmd_onset/requirements.txt`:

```bash
python anomaly-detection/leakage/g_experiments.py
```

Đầu vào mặc định là `CSV_Files/`, cấu hình `mmd_onset/config.yaml` và onset
đã lưu trong `output/mmd_onset/gpvs_13ch/onsets/`. Đầu ra nằm trong
`leakage/results/G/gpvs_g/`; lượt tiếp theo tự nhận hậu tố `_v2`, `_v3`…
Script không chạy lại hoặc thay đổi onset gốc, và không ghi đè CSV kết quả E/B.

## G1 — dịch onset và thay vùng đệm

Mặc định quét tích Descartes của:

| Tham số | Giá trị, giây |
|---|---|
| Dịch onset | −0,25; −0,10; 0; +0,10; +0,25 |
| Đệm trước onset | 0,2; 0,5; 1,0 |
| Đệm sau onset | 0,2 |

Cấu hình tham chiếu `(shift=0, pre_guard=0.5, post_guard=0.2)` luôn được thêm
vào, kể cả khi không nằm trong lưới truyền qua CLI. Dịch onset dương nghĩa là
giả định chuyển tiếp xảy ra muộn hơn. F0 vẫn lấy từ sau warmup đến 8 s.
F4 thiếu onset nên không tham gia G1; không tự gán nó là khỏe hoặc lỗi.

Mỗi bản ghi có một lưới cửa sổ không chồng lấn 0,1 s, neo sau warmup 0,5 s
trong từng phân đoạn timestamp liên tục. Cửa sổ được giữ ở phía pre khi **mẫu
cuối** nằm trước `onset + shift − pre_guard`, ở phía post khi **mẫu đầu** nằm
từ `onset + shift + post_guard` trở đi. Cửa sổ không được di chuyển khi đổi
onset, không băng qua gap và không tràn vùng đệm. Thời gian tính từ timestamp
đầu CSV. Đặc trưng là cùng 20 mean/std/RMS của E/B; độ dài theo mẫu được suy
ra từ dt thay vì cố định 1.000 mẫu.

G1 chạy hai phép thử:

- **Nhận diện bản ghi:** random split và blocked split 60% đầu train, bỏ 5%,
  35% cuối test. Random split phân công từng cửa sổ bằng số ngẫu nhiên cố định
  theo bản ghi và seed; phân công đó được giữ nguyên qua mọi cấu hình onset.
  Do đó tỷ lệ thực tế có thể hơi khác 50/50. Báo macro recall và recall từng
  bản ghi cho các tập đặc trưng `all`, `Vpv_mean_only`, `drop_Vpv_Ipv_mean`,
  `drop_all_DC_mean`, `AC_rms_only`.
- **Phát hiện trạng thái theo onset ước lượng:** LORO, train bằng normal của
  các bản ghi nguồn và post của các fault recording nguồn. Báo FPR trên pre,
  recall trên post, balanced accuracy và AUC. Ngưỡng RF cố định ở 0,5, không
  chọn theo bản ghi test. Chạy `all`, `drop_Vpv_Ipv_mean`, `drop_all_DC_mean`.

Tập bản ghi được giữ cố định trên **toàn bộ lưới**. Một bản ghi chỉ vào tập
identity nếu mọi cấu hình đều có đủ pre cho tất cả split/seed. Tập positive
cho detection còn cần ít nhất một cửa sổ post trong mọi cấu hình. Các bản
ghi có đủ pre nhưng thiếu post vẫn được dùng làm nguồn normal; không đột
nhiên thêm post của chúng ở một cấu hình khác. Nếu còn dưới hai positive
source, detection được để trống. `G_coverage.csv` và `G_cohorts.csv` ghi rõ
việc loại bản ghi; onset giả định nằm ngoài bản ghi được ghi là không hợp lệ.

Delta được ghép theo cùng mode, bản ghi, feature set, split và seed với cấu
hình tham chiếu. Summary lấy trung bình đều các bản ghi trong mỗi seed rồi
mới tổng hợp các seed. Std/min/max mô tả độ biến thiên qua seed, không phải
khoảng tin cậy cho bản ghi mới. Nhãn pre/post là proxy từ onset, chưa phải
ground truth vật lý. LORO cũng giữ lại loại lỗi vì mỗi mode chỉ có một lần
chạy cho mỗi loại; nó không cô lập riêng chuyển giao giữa các lần chạy cùng lỗi.

Mặc định RF dùng 100 cây và ba seed `0, 1, 2`; đổi bằng `--trees` và
`--seeds`. Cấu hình tham chiếu giữ cùng onset/buffer của E/B, nhưng lưới cửa
sổ và random split đã được cố định lại, nên không kỳ vọng khớp điểm CSV E/B
cũ. Đọc delta trong cùng run G thay vì trừ trực tiếp hai giao thức khác nhau.

Ví dụ mở rộng cả vùng đệm sau onset:

```bash
python anomaly-detection/leakage/g_experiments.py \
  --sections sensitivity \
  --shifts -0.5 -0.25 0 0.25 0.5 \
  --pre-guards 0.2 0.5 1.0 --post-guards 0 0.2 0.5 \
  --run-name g_wide
```

Lưới rộng có thể loại thêm bản ghi khỏi common cohort. Khi so hai lượt chạy,
cần kiểm tra cohort trước khi diễn giải chênh lệch điểm.

## G2 — đoạn đầu cố định, không dùng onset để chọn mẫu

Chạy cùng phép nhận diện bản ghi trên các prefix kết thúc ở 2, 3 và 4 s.
Mỗi prefix bắt đầu sau warmup. Trong một cấu hình, mọi bản ghi được lấy bằng
nhau số cửa sổ, giữ các cửa sổ sớm nhất. Có hai cohort: bỏ F4 như E/B và thêm
cả F4. Cơ hội ngẫu nhiên tương ứng là 1/7 và 1/8 khi có đủ tám CSV mỗi mode.

Phần này không đọc onset nếu chạy riêng, và không tuyên bố prefix đã được
xác nhận khỏe. Nó kiểm tra bằng chứng nhận diện bản ghi có còn xuất hiện khi
bỏ sự phụ thuộc vào onset trong bước chọn cửa sổ hay không. Các prefix dài
khác nhau cũng thay đổi số mẫu; không quy mọi chênh lệch cho độ dài tiền lỗi.

```bash
python anomaly-detection/leakage/g_experiments.py \
  --sections prefix --prefix-ends 2 3 4 --run-name g_prefix
```

## G3 — F0 fit/calibration/test và đối chứng vòng tròn

F0 của từng mode được chia theo thời gian thành ba khối gần bằng nhau, bỏ
0,1 s quanh mỗi ranh giới. Mặc định khối đầu để fit, khối giữa để chọn ngưỡng,
khối cuối để test. Tất cả descriptor, kernel, scale và context maxima được
fit trên khối đầu. Cửa sổ MMD cũng được tạo riêng trong từng khối, nên không
chia sẻ raw samples qua ranh giới. Không tự rút ngắn context khi thiếu hỗ trợ;
script báo lỗi để người chạy quyết định cấu hình trước khi đánh giá.

Ba giao thức chấm trên **cùng điểm MMD của cùng khối test**:

| Giao thức | Dữ liệu đặt ngưỡng |
|---|---|
| `fit_only` | Khối fit |
| `heldout_calibration` | Khối fit và calibration; khóa trước khi chấm test |
| `test_tuned_negative_control` | Khối fit và **test**, cố ý tạo đối chứng vòng tròn |

Ngưỡng mỗi nhánh là `threshold_multiplier × max(min_threshold, fit_peak,
calibration_peak)`; nhánh fit-only bỏ thành phần calibration. Đối chứng test-tuned
thay calibration_peak bằng test_peak. Vì vậy tỷ số đỉnh trên test bị chặn
trên bởi `1 / threshold_multiplier`; kết quả đẹp ở nhánh này là hệ quả của
quy tắc đặt ngưỡng, không chứng minh detector tổng quát hóa.

Thêm dòng `full_f0_resubstitution` cho quy trình hiện tại fit/chấm cùng toàn
bộ F0, bao gồm hiệu chỉnh hai nửa theo cấu hình MMD. Dòng này không có test
độc lập và không dùng để so trực tiếp tỷ lệ vượt ngưỡng với các khối ngắn hơn.

`G_f0_calibration.csv` phân biệt:

- `exceedance_fraction`: tỷ lệ điểm cắt hợp lệ vượt ngưỡng của một nhánh;
- `any_false_onset`: có onset giả theo **quy tắc chọn cuối cùng** hay không;
- các cờ cho biết test có tham gia fit transform hoặc đặt ngưỡng hay không.

Vượt ngưỡng một nhánh chưa đồng nghĩa có onset: vẫn cần peak/confirmation/gate
của MMD. G3 dùng nguyên các quy tắc này. Bằng chứng của cả ba nhánh luôn
được tính để so ngưỡng; chỉ bước chọn onset áp dụng gate như detector gốc.
Không dùng tinh chỉnh raw-sample vì việc đó không đổi quyết định có/không onset.

Đây là kiểm tra trên các khối của **cùng một F0**, chưa phải ước lượng false
alarm trên các lần chạy khỏe độc lập. `--rotate-f0-blocks` thêm hai phép xoay
vai trò khối để kiểm tra hồi cứu; các fold đó không mô phỏng dự đoán online
theo thời gian và không phải các thí nghiệm độc lập.

Cờ `independent_test` chỉ nói test không tham gia fit hoặc chọn ngưỡng trong
lượt này. Nếu cấu hình detector đã từng được chọn bằng cách xem toàn bộ F0,
phép chia hiện tại không xóa được ảnh hưởng của lần chọn cấu hình trước đó.

```bash
python anomaly-detection/leakage/g_experiments.py \
  --sections calibration --rotate-f0-blocks --run-name g_f0
```

## Artifact và kiểm thử

| File/thư mục | Nội dung |
|---|---|
| `manifest.json` | Tham số, cấu hình MMD, trạng thái hoàn tất, phiên bản thư viện và SHA-256 đầu vào |
| `source_snapshot/` | Mã G, E/B dùng chung định nghĩa đặc trưng, và mã MMD tại lúc chạy |
| `onset_config_used.yaml` | Cấu hình của run đã sinh onset, nếu có |
| `windows.csv` | 20 đặc trưng, chỉ số mẫu gốc và thời gian của từng cửa sổ |
| `G_coverage.csv`, `G_cohorts.csv` | Hỗ trợ dữ liệu và common cohort của G1 |
| `G_identity*.csv`, `G_detection*.csv` | Điểm từng bản ghi/seed, delta và summary của G1 |
| `G_prefix*.csv` | Coverage, điểm từng bản ghi/seed và summary của G2 |
| `G_f0_blocks.csv`, `G_f0_calibration.csv` | Vai trò khối, tọa độ mẫu và kết quả G3 |
| `f0_evidence/` | Điểm MMD fit/cal/test, thresholds và snapshot các model F0 |

Run thất bại giữ `status=failed` cùng lý do trong manifest; chỉ đọc một run
như kết quả hoàn chỉnh khi `status=complete`. Đường dẫn output được kiểm tra
để không chồng với dữ liệu thô hoặc run onset đầu vào.

```bash
python -m pytest anomaly-detection/leakage/tests/test_g.py \
  anomaly-detection/mmd_onset/tests -q
```

Để thử nhanh toàn bộ đường chạy trước một lượt lớn:

```bash
python anomaly-detection/leakage/g_experiments.py \
  --shifts -0.1 0 0.1 --pre-guards 0.5 --post-guards 0.2 \
  --prefix-ends 3 --feature-sets all Vpv_mean_only drop_all_DC_mean \
  --control-feature-sets all drop_all_DC_mean --seeds 0 --trees 30 \
  --run-name g_smoke
```

G hiện triển khai độ nhạy của phép nhận diện bản ghi và kiểm soát phát hiện,
cùng kiểm tra độc lập của onset/F0. Nó chưa chạy lại toàn bộ phân hoạch B;
không dùng LORO 1-vs-6 một lớp để khẳng định về generalization.
