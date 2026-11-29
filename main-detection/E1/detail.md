# E1: xử lý dữ liệu đầu vào, từng bước

![Kiến trúc xử lý dữ liệu đầu vào E1: hai nhánh đặc trưng, hiệu chỉnh nguồn và kích thước tensor](assets/preprocessing/00-architecture.png)

*Đọc hình từ trên xuống. Mũi tên liền là dữ liệu chính; mũi tên đứt là bank/scaler nguồn đi kèm. Hai nhánh MMD/Energy và lag xử lý riêng rồi mới ghép; metadata được giữ riêng khỏi tensor đầu vào CNN.*

Tài liệu này chỉ giải thích cách E1 biến dữ liệu cảm biến thành đầu vào cho mô hình. Chưa bàn đến kiến trúc CNN hoặc cách huấn luyện mạng.

**Đích cuối cùng:** một mẫu đầu vào là bảng **140 hàng đặc trưng × 32 cột thời gian**, viết là `[140,32]`.

## Đọc kích thước dữ liệu như thế nào?

`[100000,13]` nghĩa là một bảng **100.000 hàng và 13 cột**.

`[949,13,2]` nghĩa là có **949 bảng nhỏ**, mỗi bảng có **13 hàng và 2 cột**. Đây là dữ liệu có ba trục, không còn là một bảng hai chiều thông thường.

Các ký hiệu kích thước được dùng:

| Ký hiệu | Nghĩa | Ví dụ |
|---|---|---:|
| `R` | Số hàng cảm biến trong CSV | 100.000 |
| `D` | Số cửa sổ được tóm tắt, gọi là descriptor | 949 |
| `Q` | Số cửa sổ đánh giá trước khi lọc thiếu lịch sử | 475 |
| `N` | Số chuỗi đầu vào sẵn sàng cho mô hình | 459 |
| `B` | Số chuỗi lấy ra trong một batch | 128 |

**Ví dụ xuyên suốt:** giả sử CSV có đúng 100.000 hàng, thời gian `0; 0,0001; ...; 9,9999 s`, không có khoảng trống. Tần số lấy mẫu là 10.000 Hz. Các số 949 và 459 dưới đây được tính theo ví dụ này, không phải số cố định của mọi file. Chưa loại cửa sổ gần onset trong ví dụ.

Các ví dụ giá trị cảm biến và điểm số đều là số minh họa, không phải kết quả đo thực tế. Bank hiệu chỉnh đã được chuẩn bị riêng từ bản ghi khỏe F0 nguồn.

## Phân biệt bước giải thích và hàm chạy thật

**Tám bước dưới đây tách theo phép xử lý để dễ hiểu, không phải tám hàm độc lập nối tiếp nhau.** Đặc biệt:

- Bước 3 giải thích phép chuẩn hóa descriptor. Trong code, phép này nằm **bên trong** các hàm tính score ở bước 4 và 5; không có hàm riêng trả về toàn bộ descriptor đã chuẩn hóa.
- Bước 4 nhận descriptor gốc `[D,13,2]` cùng bank; hàm tự chuẩn hóa trước khi tính MMD/Energy.
- Bước 5, nếu xét phép tính, cũng sử dụng descriptor `[D,13,2]`. Nhưng hàm `lag_raw()` thực sự nhận `rec`, tự gọi lại `descriptors()` rồi mới chuẩn hóa và tính score.
- Bước 6–7 nằm trong `raw_sequences()`. Khi hàm này trả kết quả, dữ liệu đã có trục 32 bước.

Các bảng dùng ba vai trò: **đầu vào**, **trung gian** và **đầu ra**. Trung gian là dữ liệu được tạo trong quá trình tính, không nhất thiết được hàm trả về.

`cfg` là dictionary cấu hình: 10 kHz, cửa sổ 200 mẫu, hop 100 mẫu, các h/lag, chuỗi 32 bước và các sàn chuẩn hóa. Nó không có shape tensor. Bank/scaler là các dictionary hằng số đã chuẩn bị từ nguồn, không phải các kênh cảm biến mới.

| Dữ liệu đi kèm | Các phần có shape cụ thể | Dùng ở đâu? |
|---|---|---|
| `bank` | `center [13,2]`, `scale [13,2]`, `bandwidth [13]`, `maxima [91]`, `lag_maxima [39]` | Chuẩn hóa descriptor, kernel, log score |
| `scaler` | `base_mean [91]`, `base_std [91]`, `lag_mean [39]`, `lag_std [39]` | Z-score cuối cùng |
| `ends` | `[D]`, số nguyên | Endpoint của mỗi descriptor, theo chỉ số mẫu thô |
| `seg` | `[D]`, số nguyên | Segment của mỗi descriptor, để không ghép qua gap |

Khi fit nguồn, `fit_bank(F0_nguon,cfg)` tạo bank và `fit_scaler(base_train,lag_train)` tạo scaler. Khi suy luận, dùng lại chúng từ checkpoint. Không tạo bank/scaler mới từ file đích.

## Bước 1. Đọc CSV và tách cột thời gian

**Phương pháp:** đọc bảng CSV, chọn đúng 13 tín hiệu, tách `Time` để kiểm tra thời gian và căn cửa sổ.

### Đầu vào và đầu ra

**Đầu vào chính:** file CSV. **Đầu vào đi kèm:** đường dẫn file và `cfg`. **Đầu ra thực tế:** một đối tượng `rec` chứa tín hiệu, thời gian, segment và tên bản ghi.

| Vai trò | Dữ liệu | Shape / kiểu | Ý nghĩa |
|---|---|---|---|
| Đầu vào | CSV | `[R,14]` nếu chỉ có 14 cột bắt buộc | R thời điểm × 14 cột |
| Đi kèm | `csv_path`, `cfg` | Đường dẫn, dictionary | Chọn file và tần số lấy mẫu |
| Đầu ra | `rec.values` | `[R,13]`, float64 | R thời điểm × 13 tín hiệu |
| Đầu ra | `rec.times` | `[R]`, float64 | Một thời gian cho mỗi hàng |
| Đầu ra | `rec.segments` | `[R]`, int64 | Mã segment của mỗi mẫu thô |
| Đầu ra | `rec.name` | Chuỗi | Tên bản ghi, không phải kênh CNN |

Hàm thật: `rec = read_recording(csv_path, cfg)`. Các phần trong `rec` được chuyển cùng nhau sang bước 2, không chỉ riêng bảng `[R,13]`.

14 cột là:

```text
Time, Ipv, Vpv, Vdc, ia, ib, ic, va, vb, vc, Iabc, If, Vabc, Vf
```

- `Time`: thời điểm đo, không đưa trực tiếp vào mô hình.
- `Ipv, Vpv, Vdc`: dòng/áp phía PV và DC.
- `ia, ib, ic, va, vb, vc`: dòng/áp ba pha.
- `Iabc, Vabc`: biên độ dòng/áp ước lượng.
- `If, Vf`: tần số dòng/áp ước lượng, không phải nhãn lỗi.

### Ví dụ tính

Lấy mẫu 10.000 Hz nghĩa là mỗi giây ghi 10.000 hàng:

```text
10 giây × 10.000 hàng/giây = 100.000 hàng

CSV:      [100000,14]
Tín hiệu: [100000,13]
Time:     [100000]
```

Code kiểm tra thời gian tăng, khoảng cách mẫu trung vị phù hợp 10 kHz và 13 tín hiệu không có NaN/Infinity. Nếu khoảng trống thời gian lớn hơn hai chu kỳ lấy mẫu, code tách segment; các cửa sổ không được bắc qua khoảng trống. Không tự nội suy dữ liệu thiếu.

![Bước 1: tách bảng CSV thành tín hiệu và thời gian](assets/preprocessing/01-csv.png)

**Kết quả cần nhớ:** mới tách cột, chưa tính đặc trưng; vẫn giữ số hàng cảm biến. Code: `read_recording()`.

## Bước 2. Tóm tắt cửa sổ 200 mẫu thành descriptor

**Phương pháp:** lấy cửa sổ trượt dài 200 mẫu; mỗi cửa sổ tính hai thống kê cho từng tín hiệu.

### Đầu vào và đầu ra

**Đầu vào chính:** `rec.values [R,13]`. **Đi kèm:** `rec.times [R]`, `rec.segments [R]` và cấu hình. **Đầu ra:** ba mảng `ends`, `desc`, `seg`.

| Vai trò | Dữ liệu | Shape | Ý nghĩa |
|---|---|---|---|
| Đầu vào | `rec.values` | `[R,13]` | Tín hiệu từ bước 1 |
| Đi kèm | `rec.times`, `rec.segments` | Mỗi mảng `[R]` | Lọc warm-up và tránh cửa sổ qua gap |
| Đi kèm | `cfg` | Dictionary | W=200, hop=100, warm-up=0,5 s |
| Trung gian | Cửa sổ tín hiệu `raw` | `[D,200,13]` | D cửa sổ × 200 mẫu × 13 tín hiệu |
| Đầu ra | `desc` | `[D,13,2]` | Hai thống kê mỗi tín hiệu trong mỗi cửa sổ |
| Đầu ra | `ends` | `[D]` | Chỉ số ngay sau mép phải mỗi cửa sổ |
| Đầu ra | `seg` | `[D]` | Segment của mỗi descriptor |

Hàm thật: `ends, desc, seg = descriptors(rec, cfg)`. Mảng `[D,200,13]` là trung gian, không được hàm trả về. `ends` và `seg` đi cùng `desc` sang các phép tính tiếp theo.

**Descriptor chỉ có nghĩa là bản tóm tắt của một cửa sổ.**

### Hai thống kê là gì?

| Tín hiệu | Thống kê 1 | Thống kê 2 |
|---|---|---|
| Ipv, Vpv, Vdc, Iabc, If, Vabc, Vf | Mean: trung bình | Std: độ lệch chuẩn |
| ia, ib, ic, va, vb, vc | RMS: độ lớn hiệu dụng | Mean có dấu |

Với một tín hiệu có W giá trị trong cửa sổ:

```text
mean = tổng các giá trị / W
std  = căn(trung bình của (giá trị − mean)²)
RMS  = căn(trung bình của giá trị²)
```

Code dùng `W=200`; std dùng mẫu số 200, không phải 199.

### Ví dụ tính

Ví dụ nhỏ dùng 4 số để dễ tính, còn code thực dùng 200 số:

```text
Ipv = [1, 1, 3, 3]
mean = (1+1+3+3)/4 = 2
std  = căn((1+1+1+1)/4) = 1
Descriptor của Ipv: [2,1]

ia = [−2, 2, −2, 2]
RMS  = căn((4+4+4+4)/4) = 2
mean = 0
Descriptor của ia: [2,0]
```

Làm cho cả 13 tín hiệu, một cửa sổ có `13 × 2 = 26` số, nhưng giữ dưới dạng bảng `[13,2]`. **Mỗi thống kê chỉ là một số.** Với Ipv chỉ lấy `[mean,std]`; với ia chỉ lấy `[RMS,mean]`. Không tính cả hai cặp cho cùng một tín hiệu.

### Vì sao D = 949 trong ví dụ 10 giây?

- Bỏ phần warm-up đầu 0,5 giây.
- Cửa sổ rộng 200 mẫu = 20 ms.
- Mỗi lần dịch 100 mẫu = 10 ms, nên chồng lấn 50%.

Với lưới thời gian lý tưởng của ví dụ:

```text
Cửa sổ đầu:  mẫu 5000 ... 5199
Cửa sổ sau:  mẫu 5100 ... 5299
...
Cửa sổ cuối: mẫu 99800 ... 99999

D = (99800 − 5000)/100 + 1 = 949

[100000,13] → [949,200,13] → [949,13,2]
```

Timestamp thực tế và khoảng trống có thể làm D khác con số này.

![Bước 2: cửa sổ trượt và hai thống kê của mỗi tín hiệu](assets/preprocessing/02-descriptors.png)

**Kết quả cần nhớ:** 200 mẫu được tóm tắt, không giữ nguyên để đưa vào CNN. Code: `descriptors()`.

## Bước 3. Chuẩn hóa descriptor bằng dữ liệu khỏe nguồn

**Phương pháp:** trừ giá trị trung tâm và chia thang đo. Mục tiêu là đưa các thống kê có đơn vị/độ lớn khác nhau về thang dễ so sánh hơn.

### Đầu vào và đầu ra

**Đầu vào chính về mặt phép tính:** `desc [D,13,2]` từ bước 2. **Đi kèm:** `bank.center` và `bank.scale`. **Đầu ra về mặt phép tính:** descriptor cùng shape nhưng giá trị đã chuẩn hóa.

| Vai trò | Dữ liệu | Shape | Ý nghĩa |
|---|---|---|---|
| Đầu vào | `desc` | `[D,13,2]` | Descriptor gốc, chưa đổi thang |
| Đi kèm | `bank['center']` | `[13,2]` | Trung tâm từng thống kê |
| Đi kèm | `bank['scale']` | `[13,2]` | Thang đo từng thống kê |
| Đầu ra của phép tính | Descriptor đã chuẩn hóa | `[D,13,2]` về mặt khái niệm | Giữ nguyên các trục |

**Trong code không có lời gọi `normalized_desc = ...` riêng cho cả bản ghi.** `raw_profiles()` và `lag_raw()` lặp theo segment và tín hiệu j, tính `x = (desc[sel,j] - center[j]) / scale[j]`. Mỗi `x` có hai cột và một hàng cho mỗi descriptor được chọn, rồi được dùng ngay để tính kernel. Các hàm này vẫn nhận hoặc tự tạo **descriptor gốc**; không truyền descriptor đã chuẩn hóa vào để chuẩn hóa lần hai.

Hai bộ số `center` và `scale` được chuẩn bị trước từ **F0 khỏe của mode nguồn, từ giây 3 trở đi**. Tập các hằng số này được gọi là **bank**. Khi xử lý file đích, không tính lại chúng từ file đích.

```text
descriptor_mới = (descriptor − center) / scale
```

### Ví dụ tính

Giả sử descriptor Ipv của một cửa sổ và bank có:

```text
Descriptor: [2,4 ; 0,3]  ← [mean, std] của cửa sổ
center:     [2,0 ; 0,1]
scale:      [0,2 ; 0,1]

Sau chuẩn hóa:
[(2,4−2,0)/0,2 ; (0,3−0,1)/0,1] = [2 ; 2]
```

Lặp cho mọi cửa sổ và mọi tín hiệu:

```text
[949,13,2] → [949,13,2]
```

**Bank tính thế nào?** `center` là median; `scale` dựa trên `1,4826 × MAD` và có sàn chống chia cho số quá nhỏ. MAD là median của độ lệch tuyệt đối so với median. Ví dụ `[1,2,3]` có median 2, độ lệch `[1,0,1]`, nên MAD bằng 1. Scale ở đây là hằng số chuẩn hóa, khác với std tính trên mỗi cửa sổ ở bước 2.

Bank còn chứa băng thông kernel và các giá trị score lớn nhất trên F0; chúng sẽ được dùng ở bước 4–6.

![Bước 3: chuẩn hóa bằng center và scale từ nguồn](assets/preprocessing/03-scaling.png)

**Kết quả cần nhớ:** chỉ thay đổi giá trị, không biến 13 kênh thành 140 ở bước này. Code: `fit_bank()` và phần chuẩn hóa trong `raw_profiles()`/`lag_raw()`.

## Bước 4. So hai đoạn kề nhau để tạo 91 điểm đặc trưng

**Phương pháp:** so sánh phân phối descriptor của hai đoạn thời gian kề nhau. Dùng Gaussian MMD cho bốn độ dài đoạn và Energy distance cho ba độ dài đoạn.

Mỗi phép so sánh trả về **một điểm số — score**. Score không phải xác suất lỗi; nó đo mức khác nhau giữa hai tập descriptor.

### Đầu vào và đầu ra

**Đầu vào chính của hàm thật:** `desc [D,13,2]` từ bước 2. **Đi kèm:** `ends [D]`, `seg [D]`, `bank`, `cfg`. Hàm thực hiện phép chuẩn hóa bước 3 ở bên trong. **Đầu ra:** score `[D,91]` và mask `[D,7]`.

| Vai trò | Dữ liệu | Shape | Ý nghĩa |
|---|---|---|---|
| Đầu vào | `desc` | `[D,13,2]` | Descriptor gốc của 13 tín hiệu |
| Đi kèm | `ends`, `seg` | Mỗi mảng `[D]` | Xác định hai đoạn và segment của chúng |
| Đi kèm | `bank`, `cfg` | Dictionary | Center, scale, bandwidth, các h |
| Trung gian | Descriptor của một tín hiệu j | `[D,2]` nếu xét cả bản ghi | Chọn hai thống kê của riêng tín hiệu đó |
| Trung gian | Hai tập đã chuẩn hóa | `[n_trước,2]`, `[n_sau,2]` | Chỉ descriptor trong hai đoạn được so |
| Trung gian | Một phép MMD/Energy | Một số | Một tín hiệu, một h, một endpoint |
| Trung gian | Gaussian score, Energy score | `[D,52]`, `[D,39]` | Hai phần trong mảng score |
| Đầu ra | `raw` | `[D,91]` | Gộp 52 Gaussian và 39 Energy |
| Đầu ra | `masks` | `[D,7]` | Ngữ cảnh nào có đủ lịch sử |

Hàm thật: `raw, masks = raw_profiles(ends, desc, seg, bank, cfg)`. Hai đầu ra cùng có D hàng, tương ứng đúng thứ tự descriptor. `ends` và `seg` vẫn được giữ để dùng tiếp. Mask được **tạo ở đây**; bước 6 chỉ ghép nó với score.

Đường đi của riêng một phép tính:

```text
desc [949,13,2]
  → chọn Ipv: [949,2]
  → chuẩn hóa và chọn hai đoạn: [19,2] và [19,2]
  → 1 score tại một endpoint, h=0,2 s
  → lặp 13 tín hiệu, nhiều h, mọi endpoint
  → raw [949,91] và masks [949,7]
```

### Hai đoạn được chọn ra sao?

Gọi `e` là thời điểm kết thúc và `h` là độ dài mỗi đoạn:

```text
Đoạn trước: [e−2h, e−h)
Đoạn sau:   [e−h,  e)
```

Ví dụ `e=5 s`, `h=0,2 s`:

```text
Đoạn trước: [4,6 ; 4,8) s
Đoạn sau:   [4,8 ; 5,0) s
```

### “Đoạn sau” có phải dữ liệu tương lai không?

**Không. “Đoạn sau” nghĩa là đoạn gần hiện tại hơn so với “đoạn trước”. Cả hai đều phải được nhận đủ trước khi tính score.** Trong ví dụ trên, `e=5,0 s` là thời điểm kết thúc dữ liệu dùng cho phép tính, không phải mốc 4,8 s ở giữa hai đoạn.

```text
Quá khứ                                        Hiện tại
4,6 s                  4,8 s                     5,0 s
  |---- Đoạn trước ------|---- Đoạn sau ------------|
                                                    ↑
                                   Có đủ dữ liệu để tính lúc này
```

Nếu hệ thống mới chạy đến **4,8 s**, nó chưa thể dùng đoạn `[4,8;5,0)` cho quyết định hiện tại. Thay vào đó, hai cửa sổ được dịch lùi:

| Dữ liệu đã nhận đến | Đoạn trước, h=0,2 s | Đoạn sau, h=0,2 s | Có cần dữ liệu sau mốc hiện tại không? |
|---|---|---|---|
| 4,8 s | `[4,4;4,6)` | `[4,6;4,8)` | Không |
| 5,0 s | `[4,6;4,8)` | `[4,8;5,0)` | Không |

Nói cách khác, hệ thống **liên tục dịch hai cửa sổ theo dữ liệu mới đến**, thay vì đứng ở 4,8 s và dùng trước dữ liệu tương lai đến 5,0 s. Trong giao thức mặc định, đầu ra mô hình được chọn mỗi 20 ms; bảng trên chỉ minh họa hai mốc để dễ nhìn.

![Hai cửa sổ đều nằm trong quá khứ tính đến thời điểm quyết định](assets/preprocessing/04b-causal-window.png)

### Vậy E1 có độ trễ so với realtime không?

Cần phân biệt bốn việc:

| Loại chờ/trễ | E1 thực hiện thế nào? |
|---|---|
| Chờ dữ liệu tương lai sau endpoint `e` | Không. Đặc trưng ở `e` chỉ dùng dữ liệu trước `e`. |
| Chờ tích lũy đủ lịch sử lúc bắt đầu hoặc sau gap | Có. E1 cần đủ 32 descriptor cho một chuỗi. Score cần lịch sử dài hơn thì dùng mask cho đến khi hợp lệ. |
| Chờ cửa sổ đánh giá hoàn tất | Có. Cửa sổ dài 20 ms phải được nhận hết mới tính được dự đoán của cửa sổ đó. |
| Thời gian máy tính xử lý | Có. Phải đo thời gian tính đặc trưng và CNN để biết triển khai có theo kịp luồng dữ liệu hay không. |

Ví dụ cửa sổ đánh giá `[4,98;5,00)` có tâm **4,99 s** nhưng chỉ hoàn tất gần **5,00 s**. Nếu kết quả được ghi theo tâm cửa sổ, thời điểm có thể phát kết quả muộn hơn mốc ghi đó khoảng **10 ms**, cộng thời gian xử lý. Đây không phải phép nhìn trước tương lai: dữ liệu đã được nhận đến mép phải khi kết quả được tính.

Ngoài ra, **độ trễ phát hiện một lỗi** là khoảng từ lúc lỗi xuất hiện đến lúc mô hình phát hiện. Đại lượng này còn phụ thuộc tín hiệu lỗi, ngữ cảnh và quyết định của mô hình; không thể kết luận luôn bằng 10 ms hay 20 ms chỉ từ độ rộng cửa sổ.

**Code hiện xử lý CSV offline, chưa có vòng nhận dữ liệu streaming.** Thiết kế đặc trưng không cần nhìn trước tương lai, nhưng điều đó chưa chứng minh toàn bộ chương trình chạy kịp realtime. Muốn khẳng định cần triển khai bộ đệm dữ liệu và đo tốc độ xử lý thực tế. Tương tự, lag ở bước 5 cũng chỉ tham chiếu các đoạn quá khứ.

### Mỗi phía chứa bao nhiêu descriptor?

Chỉ lấy descriptor có toàn bộ cửa sổ 200 mẫu nằm trong đoạn. Mỗi phía của ví dụ có:

```text
0,2 s × 10.000 = 2.000 mẫu
Số descriptor = (2000−200)/100 + 1 = 19
```

Với riêng Ipv, mỗi phía là bảng `[19,2]`. Hai cột vẫn là mean và std đã chuẩn hóa. So hai bảng này cho **một score**, không phải hai score.

### Vì sao có 52 + 39 = 91 kênh?

| Phương pháp | Các h được dùng | Descriptor mỗi phía nếu đủ và thẳng lưới | Số score mỗi thời điểm |
|---|---|---|---:|
| Gaussian MMD | 0,2 / 0,5 / 1 / 2 s | 19 / 49 / 99 / 199 | 13 × 4 = 52 |
| Energy | 0,04 / 0,08 / 0,16 s | 3 / 7 / 15 | 13 × 3 = 39 |

Do đó, trong ví dụ:

```text
[949,13,2] → Gaussian [949,52]
             Energy   [949,39]
             Gộp      [949,91]
```

### Ví dụ score được tính từ đâu?

**Gaussian MMD:** tính độ giống nhau giữa các cặp descriptor bằng Gaussian kernel, rồi so mức giống nhau trong từng nhóm với mức giống nhau giữa hai nhóm.

Code lấy trung bình ba Gaussian kernel có băng thông `0,5b; b; 2b`, với b từ bank nguồn. Ba kernel được trung bình thành một; **không nhân thêm ba số kênh**.

Ví dụ minh họa đơn giản: mọi vector phía trước đều `[0,0]`, mọi vector phía sau đều `[1,0]`, b bằng 1. Khi đó:

```text
Kernel trong mỗi nhóm = 1 vì các vector giống nhau.
Kernel giữa hai nhóm = (exp(−2) + exp(−0,5) + exp(−0,125))/3
                     ≈ 0,54145
MMD² = 1 + 1 − 2×0,54145 ≈ 0,91709
```

**Energy:** so khoảng cách giữa hai nhóm với khoảng cách nội bộ mỗi nhóm. Trong cùng ví dụ, khoảng cách chéo là 1, khoảng cách nội bộ là 0:

```text
Energy = 2×khoảng cách chéo − khoảng cách nội bộ trước − khoảng cách nội bộ sau
       = 2×1 − 0 − 0 = 2
```

Hai cách có thang score khác nhau; đây là lý do còn cần chuẩn hóa ở các bước sau.

![Bước 4: hai đoạn kề nhau tạo score MMD và Energy](assets/preprocessing/04-adjacent.png)

**Kết quả cần nhớ:** đây là nơi descriptor của mỗi tín hiệu được biến thành nhiều điểm theo ngữ cảnh. Code: `raw_profiles()` và `_kernel_scores()`.

## Bước 5. So với quá khứ xa để thêm 39 điểm lag

**Phương pháp:** vẫn dùng Gaussian MMD, nhưng so đoạn hiện tại với đoạn cũ dịch lùi 2, 4 hoặc 6 giây. Mỗi đoạn dài 1 giây.

### Đầu vào và đầu ra

**Đầu vào chính của hàm thật:** `rec` từ bước 1, không phải score `[D,91]` của bước 4. **Đi kèm:** `bank`, `cfg`, `start_seconds`. Hàm tự tạo lại descriptor rồi thực hiện phép chuẩn hóa bước 3. **Đầu ra:** endpoint, lag score, lag mask và segment.

| Vai trò | Dữ liệu | Shape / kiểu | Ý nghĩa |
|---|---|---|---|
| Đầu vào | `rec.values` | `[R,13]` | Tín hiệu gốc |
| Đi kèm | `rec.times`, `rec.segments` | Mỗi mảng `[R]` | Căn thời gian và tránh gap |
| Đi kèm | `bank`, `cfg`, `start_seconds` | Dictionary, số giây | Chuẩn hóa, kernel, lag và giới hạn tham chiếu |
| Trung gian | `desc` được gọi lại trong hàm | `[D,13,2]` | Cùng kiểu descriptor của bước 2 |
| Trung gian | Hai tập của một tín hiệu, một lag | `[99,2]`, `[99,2]` nếu đủ và thẳng lưới | Hai cửa sổ dài 1 giây đã chuẩn hóa |
| Đầu ra | `lag_ends` | `[D]` | Endpoint các lag score |
| Đầu ra | `lraw` | `[D,39]` | 13 tín hiệu × 3 lag |
| Đầu ra | `lmask` | `[D,3]` | Ba ngữ cảnh lag hợp lệ hay không |
| Đầu ra | Segment | `[D]` | Segment của mỗi hàng |

Hàm thật: `lag_ends, lraw, lmask, lag_seg = lag_raw(rec, bank, cfg, cfg['start_seconds'])`.

**Bước 4 và 5 là hai nhánh cùng xuất phát từ bản ghi/descriptor, không phải bước 5 biến đổi đầu ra bước 4.** Khi ghép, code kiểm tra `lag_ends` bằng `ends` để bảo đảm các hàng cùng thời điểm. Không đưa `[D,91]` vào để tính lag.

### Ví dụ tính

Tại `e=8 s`:

| Đoạn hiện tại | Lag | Đoạn tham chiếu |
|---|---:|---|
| `[7,8)` s | 2 s | `[5,6)` s |
| `[7,8)` s | 4 s | `[3,4)` s |
| `[7,8)` s | 6 s | `[1,2)` s |

Với mỗi lag, cả hai phía có `(10000−200)/100+1 = 99` descriptor nếu lưới thẳng hàng. Công thức MMD giống bước 4; chỉ thay tập tham chiếu.

```text
Một tín hiệu × 3 lag = 3 score
13 tín hiệu × 3 lag = 39 score

[949,13,2] → [949,39]
```

**Vì sao cần bước này?** Hai đoạn kề nhau có thể cùng mang trạng thái lỗi kéo dài và trở nên giống nhau. Đoạn xa hơn có thể vẫn khác, giúp giữ thông tin thay đổi. Điều đó không bảo đảm mọi lỗi đều được phát hiện.

![Bước 5: ba cửa sổ tham chiếu trễ](assets/preprocessing/05-lag.png)

**Kết quả cần nhớ:** đến đây mỗi thời điểm có `91 + 39 = 130` score. Code: `lag_raw()`.

## Bước 6. Thêm mask và biến đổi log

**Phương pháp:** đánh dấu score nào đã đủ lịch sử để tính, rồi nén thang giá trị score bằng `log1p`.

### Đầu vào và đầu ra

**Đầu vào chính:** bốn mảng score/mask do bước 4–5 trả về. **Đi kèm:** hai bộ maxima trong bank. **Đầu ra của phép ghép:** hai mảng `base` và `lag` chưa có trục chuỗi 32 bước.

| Vai trò | Dữ liệu | Shape | Từ đâu / dùng làm gì? |
|---|---|---|---|
| Đầu vào | `raw` | `[D,91]` | Score kề nhau, từ bước 4 |
| Đầu vào | `masks` | `[D,7]` | Mask từ bước 4, không tính lại ở đây |
| Đầu vào | `lraw` | `[D,39]` | Score lag từ bước 5 |
| Đầu vào | `lmask` | `[D,3]` | Mask lag từ bước 5 |
| Đi kèm | `bank['maxima']` | `[91]` | Mẫu số log của từng score base |
| Đi kèm | `bank['lag_maxima']` | `[39]` | Mẫu số log của từng score lag |
| Đầu ra của phép ghép | `base` | `[D,98]` | 91 log score rồi 7 mask |
| Đầu ra của phép ghép | `lag` | `[D,42]` | 39 log score rồi 3 mask |

Hai phép tính sau nằm trong `raw_sequences()`, không có hàm riêng cho bước 6:

```python
base = np.concatenate([np.log1p(raw / bank['maxima']), masks], axis=1)
lag = np.concatenate([np.log1p(lraw / bank['lag_maxima']), lmask], axis=1)
```

`ends [D]` và `seg [D]` vẫn đi cùng để chọn chuỗi ở bước 7, không được ghép vào 98 hoặc 42 cột.

### Mask là gì? Ví dụ thiếu lịch sử

Mask là cờ 0/1:

```text
1: đủ lịch sử và đủ ít nhất hai descriptor mỗi phía.
0: chưa tính được; score tương ứng đặt về 0.
```

Ví dụ vừa tích lũy khoảng 0,2 s sau warm-up:

- Energy h=0,04 cần khoảng 0,08 s lịch sử: có thể đã hợp lệ.
- Gaussian h=2 cần khoảng 4 s lịch sử: chưa hợp lệ.
- Lag 6 s, đoạn dài 1 s, cần khoảng 7 s lịch sử: chưa hợp lệ.

Mask của một ngữ cảnh dùng chung cho cả 13 tín hiệu. Vì vậy chỉ thêm **7 + 3 = 10 kênh**, không thêm 130 kênh mask.

### Log được tính như thế nào?

Với từng score hợp lệ:

```text
u = ln(1 + score / max_F0)
```

`max_F0` là score lớn nhất của **chính kênh đó** trên F0 nguồn; đã được chuẩn bị trong bank và có sàn 0,000001 chống chia cho 0. Không lấy cực đại của file đích.

Ví dụ:

```text
score = 0,004; max_F0 = 0,001
u = ln(1 + 0,004/0,001) = ln(5) ≈ 1,60944
```

Log chỉ đổi giá trị, không thay số kênh. **Mask không được lấy log**, vẫn giữ 0/1.

Trong ví dụ xuyên suốt:

```text
base: [949,91+7] = [949,98]
lag:  [949,39+3] = [949,42]
```

![Bước 6: score, mask và biến đổi log](assets/preprocessing/06-masks-log.png)

**Kết quả cần nhớ:** đang lưu thành hai phần 98 và 42 cột; tổng là 140 nhưng chưa xếp thành chuỗi thời gian. Code: `raw_sequences()`.

## Bước 7. Lấy 32 thời điểm đặc trưng liên tiếp

**Phương pháp:** tại mỗi thời điểm cần dự đoán, lấy thời điểm hiện tại và 31 thời điểm đặc trưng trước nó. Sau đó đổi thứ tự trục để kênh đứng trước thời gian.

### Đầu vào và đầu ra

**Đầu vào chính:** `base [D,98]` và `lag [D,42]` từ bước 6. **Đi kèm:** endpoint/segment của descriptor và danh sách cửa sổ cần dự đoán. **Đầu ra:** hai tensor chuỗi và metadata của N hàng được giữ.

| Vai trò | Dữ liệu | Shape | Ý nghĩa |
|---|---|---|---|
| Đầu vào | `base`, `lag` | `[D,98]`, `[D,42]` | Các đặc trưng theo endpoint |
| Đi kèm | `ends`, `seg` | Mỗi mảng `[D]` | Tìm đúng 32 descriptor trong cùng segment |
| Đi kèm | Metadata cửa sổ đánh giá | `[Q,5]` | Q cửa sổ ứng viên; các cột tên file, mép phải, tâm, nhãn, near_onset |
| Đi kèm | Endpoint cần dự đoán | `[Q]` | `right_sample_index + 1` từ metadata |
| Trung gian | `grid` | `[N,32]` | Chỉ số 32 descriptor cho mỗi chuỗi |
| Trung gian | `keep` | `[Q]`, bool | Cửa sổ nào đủ lịch sử để giữ |
| Trung gian | `base[grid]`, `lag[grid]` | `[N,32,98]`, `[N,32,42]` | Chưa đổi thứ tự trục |
| Đầu ra | `base_seq` | `[N,98,32]` | Base sau transpose |
| Đầu ra | `lag_seq` | `[N,42,32]` | Lag sau transpose |
| Đầu ra | `meta` | `[N,5]` | Chỉ metadata của N chuỗi được giữ |

`window_metadata(rec,cfg,onset)` tạo các cửa sổ ứng viên; `_grid(ends,seg,endpoints,32)` tạo `grid` và `keep`. Tên `base_seq`, `lag_seq` ở đây dùng để phân biệt dữ liệu trước/sau lấy chuỗi.

**Lời gọi ngoài cùng thực sự là** `base_seq, lag_seq, meta = raw_sequences(rec, bank, cfg, onset)`. Nó bao gồm cả tạo descriptor, hai nhánh score, log/mask và lấy chuỗi, tức phần lớn bước 2–7; không phải chỉ thực hiện riêng bước 7. `onset` là tùy chọn để gắn nhãn, không phải đầu vào tính score.

`transpose(0,2,1)` chỉ đổi vị trí hai trục cuối. Ví dụ `[459,32,98] → [459,98,32]`; không thêm dữ liệu.

### Ví dụ tính 32 bước

Descriptor xuất hiện mỗi 10 ms. Tại endpoint `e`, một chuỗi lấy:

```text
e−310 ms, e−300 ms, ..., e−10 ms, e
   bước 0       bước 1                bước 31
```

Vì vậy:

- 32 bước = 32 thời điểm đặc trưng, không phải 32 hàng CSV.
- Từ endpoint đầu đến cuối là `31×10 = 310 ms`.
- Tính cả 20 ms để tạo descriptor đầu tiên, phần descriptor phủ 330 ms.
- Nhưng score ở mỗi bước có thể nhìn về lịch sử xa hơn, tới khoảng 7 s ở lag lớn nhất.

### Vì sao N = 459 trong ví dụ?

Cửa sổ đánh giá có stride 200 mẫu, nên chỉ chọn một đầu ra mỗi 20 ms. Cần đủ 32 descriptor, trong cùng segment.

Với ví dụ lý tưởng 10 s:

```text
Endpoint descriptor đầu: 5200
Endpoint đầu đủ 32 descriptor: 5200 + 31×100 = 8300

Endpoint đánh giá phải nằm trên lưới 200 mẫu:
endpoint đầu dùng được = 8400
endpoint cuối = 100000

Q = (100000−5200)/200 + 1 = 475 cửa sổ ứng viên
N = (100000−8400)/200 + 1 = 459
```

Kết quả:

```text
base: [949,98] → [459,32,98] → [459,98,32]
lag:  [949,42] → [459,32,42] → [459,42,32]
```

Code loại chuỗi thiếu 32 descriptor hoặc bắc qua gap. **Không yêu cầu mọi score trong chuỗi đã hợp lệ**: score thiếu lịch sử được xử lý bằng mask ở bước 6.

![Bước 7: ghép 32 thời điểm thành một chuỗi](assets/preprocessing/07-sequence.png)

**Kết quả cần nhớ:** số 32 xuất hiện do lấy lịch sử các thời điểm đặc trưng. Code: `_grid()` và `raw_sequences()`.

## Bước 8. Z-score và ghép thành `[N,140,32]`

**Phương pháp:** dùng mean/std đã tính trên train nguồn để chuẩn hóa từng kênh score, chặn giá trị quá lớn và ghép các nhóm theo đúng thứ tự.

### Đầu vào và đầu ra

**Đầu vào chính:** hai tensor chuỗi từ bước 7. **Đi kèm:** `scaler` nguồn và `cfg`. **Đầu ra thực sự:** duy nhất tensor `X [N,140,32]`. Metadata vẫn được giữ riêng, không nằm trong X.

| Vai trò | Dữ liệu | Shape / kiểu | Ý nghĩa |
|---|---|---|---|
| Đầu vào | `base_seq` | `[N,98,32]` | 91 log score và 7 mask |
| Đầu vào | `lag_seq` | `[N,42,32]` | 39 log score và 3 mask |
| Đi kèm | `scaler['base_mean']`, `scaler['base_std']` | Mỗi mảng `[91]` | Chuẩn hóa score base |
| Đi kèm | `scaler['lag_mean']`, `scaler['lag_std']` | Mỗi mảng `[39]` | Chuẩn hóa score lag |
| Đi kèm | `cfg` | Dictionary | Sàn std 0,1; clip ±10 |
| Trung gian | Base score sau z-score | `[N,91,32]` | Tách khỏi 7 mask |
| Trung gian | Lag score sau z-score | `[N,39,32]` | Tách khỏi 3 mask |
| Đầu ra | `X` | `[N,140,32]`, float32 | Score đã chuẩn hóa và mask theo đúng thứ tự |

Hàm thật: `X = assemble(base_seq, lag_seq, scaler, cfg)`. Hàm này không fit scaler, không trả nhãn và không thêm `ends`/`seg`/`Time` thành kênh mới.

`scaler = fit_scaler(base_train, lag_train)` chỉ được gọi ở giai đoạn chuẩn bị train nguồn. Khi xử lý file mới, lấy scaler đã lưu rồi gọi `assemble()`. Nếu train bỏ các hàng gần onset giữa bước 7–8, cả hai tensor và metadata phải được lọc cùng hàng; N lúc đó là số hàng còn lại.

### Ví dụ chuẩn hóa một score

```text
z = (u − mean_train) / max(std_train, 0.1)
z được chặn trong [−10,10]
Nếu mask = 0, đặt kết quả cuối về 0.
```

Dùng giá trị log ở bước 6 và các số giả định:

```text
u = ln(5) ≈ 1,60944
mean_train = 0,4; std_train = 0,2
z = (1,60944−0,4)/0,2 ≈ 6,04719

Nếu z = 15 thì chỉ giữ 10.
Nếu mask = 0 thì giữ 0, dù phép z-score có thể cho một số khác.
```

Mean/std là hằng số theo **kênh**, tính từ các vị trí hợp lệ trong tập train nguồn, gồm cả normal và fault. Không tính riêng theo mỗi chuỗi và không fit lại trên file đích. Tập hằng số này gọi là **scaler**.

### Vì sao số kênh cuối bằng 140?

```text
52 Gaussian + 39 Energy + 39 lag + 7 mask + 3 mask
= 91 score base + 39 score lag + 10 mask
= 140 kênh
```

Code sắp theo thứ tự sau:

| Chỉ số hàng/kênh trong một mẫu | Nội dung | Số hàng |
|---|---|---:|
| 0–51 | Gaussian MMD | 52 |
| 52–90 | Energy | 39 |
| 91–129 | Lag MMD | 39 |
| 130–136 | Mask ngữ cảnh | 7 |
| 137–139 | Mask lag | 3 |

**Không ghép nguyên base 98 rồi lag 42**, vì như vậy bảy mask sẽ đứng giữa hai nhóm score. `assemble()` tách và sắp lại đúng thứ tự trong bảng.

Trong ví dụ:

```text
base [459,98,32] + lag [459,42,32]
                 ↓ chuẩn hóa và sắp lại
X = [459,140,32]
```

![Bước 8: z-score và thứ tự 140 kênh đầu vào](assets/preprocessing/08-final.png)

**Kết quả cần nhớ:** đây mới là tensor đưa vào mô hình. Code: `fit_scaler()`, `_z()` và `assemble()`.

## Nhìn lại đúng một mẫu đầu vào

Lấy mẫu thứ n từ X:

```text
X[n].shape = [140,32]
```

- Mỗi **hàng** là một đặc trưng cụ thể, chẳng hạn Gaussian MMD của Ipv ở h=0,2 s.
- Mỗi **cột** là một thời điểm, từ cũ đến mới, cách nhau 10 ms.
- Một ô là một score đã chuẩn hóa hoặc một mask 0/1; không phải một phép đo cảm biến thô.

Ví dụ: `X[n,0,31]` là score Gaussian MMD của Ipv, h=0,2 s, ở thời điểm mới nhất của chuỗi. `X[n,130,31]` cho biết phép tính đó có đủ lịch sử hay chưa.

```text
Một mẫu:     [140,32]        → 4.480 giá trị
459 mẫu:     [459,140,32]
Batch 128:   [128,140,32]    → lấy 128 mẫu từ tập X
```

| Bước trong ví dụ 10 s | Kích thước đầu ra |
|---|---|
| CSV | `[100000,14]` |
| Tách Time | `[100000,13]` |
| Lấy cửa sổ | `[949,200,13]` |
| Tính descriptor | `[949,13,2]` |
| Chuẩn hóa descriptor | `[949,13,2]` |
| Score kề nhau | `[949,91]` |
| Score lag | `[949,39]` |
| Thêm mask và log | `[949,98]` và `[949,42]` |
| Lấy chuỗi 32 bước | `[459,98,32]` và `[459,42,32]` |
| Z-score và assemble | **`[459,140,32]`** |

Số N thực tế còn phụ thuộc độ dài file, timestamp, gap và việc bỏ các cửa sổ gần onset khi chuẩn bị tập train/đánh giá. Nhãn `y` nằm riêng, không phải kênh thứ 141. Bank và scaler phải được dùng đúng với checkpoint; không thay đổi thứ tự tín hiệu hoặc kênh khi suy luận.

## Đối chiếu mã nguồn

### Các hàm thật nhận và trả gì?

| Hàm | Đầu vào chính | Đầu vào đi kèm | Giá trị trả về |
|---|---|---|---|
| `read_recording` | Đường dẫn CSV | `cfg` | `rec`: values `[R,13]`, times `[R]`, segments `[R]`, name |
| `descriptors` | `rec` | `cfg`, `minimum_time` tùy chọn | `ends [D]`, `desc [D,13,2]`, `seg [D]` |
| `fit_bank` | `rec` của F0 nguồn | `cfg` | Bank: center/scale `[13,2]`, bandwidth `[13]`, maxima `[91]`, lag_maxima `[39]`, tên nguồn |
| `raw_profiles` | `desc [D,13,2]` gốc | `ends [D]`, `seg [D]`, bank, cfg | `raw [D,91]`, `masks [D,7]` |
| `lag_raw` | `rec` | bank, cfg, start_seconds | `ends [D]`, `lraw [D,39]`, `lmask [D,3]`, `seg [D]` |
| `window_metadata` | `rec` | cfg, onset tùy chọn | DataFrame `[Q,5]` |
| `_grid` | `ends [D]`, `seg [D]`, endpoints `[Q]` | length=32 | `grid [N,32]`, `keep [Q]` |
| `raw_sequences` | `rec` | bank, cfg, onset tùy chọn | `base_seq [N,98,32]`, `lag_seq [N,42,32]`, metadata `[N,5]` |
| `fit_scaler` | Base và lag của train nguồn | Mask đã nằm trong hai tensor | Scaler với hai mảng `[91]` và hai mảng `[39]` |
| `assemble` | `base_seq [N,98,32]`, `lag_seq [N,42,32]` | scaler, cfg | `X [N,140,32]` |

Đường đi khi xử lý một bản ghi mới, sau khi đã có bank/scaler:

```text
CSV + cfg
  → read_recording → rec
  → raw_sequences(rec, bank, cfg)
      ├─ descriptors → ends, desc, seg
      ├─ raw_profiles → raw [D,91], masks [D,7]
      │    └─ tự chuẩn hóa descriptor bên trong
      ├─ lag_raw(rec, ...) → lraw [D,39], lmask [D,3]
      │    └─ tự tạo descriptor và chuẩn hóa bên trong
      ├─ log và ghép mask → base [D,98], lag [D,42]
      └─ chọn grid và transpose
  → base_seq [N,98,32], lag_seq [N,42,32], meta [N,5]
  → assemble(..., scaler, cfg)
  → X [N,140,32]; metadata vẫn để riêng
```

Nội dung trên mô tả cấu hình mặc định trong [config.yaml](config.yaml), các hàm ở [features.py](features.py) và cách chuẩn bị dữ liệu nguồn/đích ở [train.py](train.py). Các hình là sơ đồ giải thích, không phải đồ thị dữ liệu đo. Có thể tái tạo hình bằng [generate_figures.ps1](assets/preprocessing/generate_figures.ps1).
