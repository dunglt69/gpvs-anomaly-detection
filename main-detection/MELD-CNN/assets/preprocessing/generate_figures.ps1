$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

$script:outDir = $PSScriptRoot
$script:ink = '#17243B'
$script:muted = '#52627A'
$script:blue = '#E8F1FF'
$script:purple = '#F0EAFF'
$script:green = '#E4F5EE'
$script:orange = '#FFF0D8'
$script:measurements = [System.Collections.Generic.List[object]]::new()

function Brush($color) { return [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml($color)) }
function Txt([string]$value, [single]$x, [single]$y, [single]$w = 1250, [single]$h = 90, [single]$size = 25, [string]$color = $script:ink, [bool]$bold = $false) {
    $style = if ($bold) { [System.Drawing.FontStyle]::Bold } else { [System.Drawing.FontStyle]::Regular }
    $font = [System.Drawing.Font]::new('Segoe UI', $size, $style, [System.Drawing.GraphicsUnit]::Pixel)
    $brush = Brush $color
    $format = [System.Drawing.StringFormat]::new()
    $format.Trimming = [System.Drawing.StringTrimming]::None
    $measured = $script:g.MeasureString($value, $font, [System.Drawing.SizeF]::new($w, 10000), $format)
    if ($measured.Height -gt $h + 2) { throw "Text exceeds box: $value ($($measured.Height) > $h)" }
    $script:g.DrawString($value, $font, $brush, [System.Drawing.RectangleF]::new($x, $y, $w, $h), $format)
    $font.Dispose(); $brush.Dispose(); $format.Dispose()
}
function Box([single]$x, [single]$y, [single]$w, [single]$h, [string]$fill = '#F3F6FA') {
    $brush = Brush $fill
    $script:g.FillRectangle($brush, $x, $y, $w, $h)
    $brush.Dispose()
}
function Arrow([single]$x1, [single]$y1, [single]$x2, [single]$y2) {
    $pen = [System.Drawing.Pen]::new([System.Drawing.ColorTranslator]::FromHtml('#65758C'), 3)
    $cap = [System.Drawing.Drawing2D.AdjustableArrowCap]::new(5, 6)
    $pen.CustomEndCap = $cap
    $script:g.DrawLine($pen, $x1, $y1, $x2, $y2)
    $pen.Dispose(); $cap.Dispose()
}
function Route([array]$coordinates, [bool]$dashed = $false) {
    $color = if ($dashed) { '#AD7626' } else { '#65758C' }
    $pen = [System.Drawing.Pen]::new([System.Drawing.ColorTranslator]::FromHtml($color), 3)
    if ($dashed) { $pen.DashStyle = [System.Drawing.Drawing2D.DashStyle]::Dash }
    $cap = [System.Drawing.Drawing2D.AdjustableArrowCap]::new(5, 6)
    $pen.CustomEndCap = $cap
    $points = [System.Collections.Generic.List[System.Drawing.PointF]]::new()
    for ($i=0; $i -lt $coordinates.Count; $i+=2) {
        $points.Add([System.Drawing.PointF]::new($coordinates[$i], $coordinates[$i+1]))
    }
    $script:g.DrawLines($pen, $points.ToArray())
    $pen.Dispose(); $cap.Dispose()
}
function Start-Figure([string]$title, [string]$subtitle, [int]$height = 720) {
    $script:bmp = [System.Drawing.Bitmap]::new(1400, $height)
    $script:bmp.SetResolution(144, 144)
    $script:g = [System.Drawing.Graphics]::FromImage($script:bmp)
    $script:g.Clear([System.Drawing.Color]::White)
    $script:g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $script:g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
    Box 0 0 1400 9 '#247F75'
    Txt $title 48 32 1300 55 36 $script:ink $true
    Txt $subtitle 48 97 1300 65 24 $script:muted
}
function End-Figure([string]$filename, [string]$note) {
    Txt $note 48 ($script:bmp.Height - 61) 1300 50 21 $script:muted
    $path = Join-Path $script:outDir $filename
    $script:bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
    $script:measurements.Add([pscustomobject]@{File=$filename; Width=$script:bmp.Width; Height=$script:bmp.Height})
    $script:g.Dispose(); $script:bmp.Dispose()
}

Start-Figure 'Kiến trúc xử lý dữ liệu đầu vào E1' 'Mũi tên liền: luồng dữ liệu. Mũi tên đứt: hằng số hiệu chỉnh đi kèm từ nguồn.' 1840
Box 48 175 800 100 $script:blue
Txt 'CSV [R,14] = Time + 13 tín hiệu' 72 194 750 52 32 $script:ink $true
Arrow 448 275 448 320
Box 48 320 800 115 $script:blue
Txt 'read_recording → rec' 72 335 750 48 31 $script:ink $true
Txt 'values [R,13]  |  times [R]  |  segments [R]' 72 387 750 40 25
Box 950 175 394 260 $script:orange
Txt 'Bank + scaler nguồn' 969 192 355 48 28 $script:ink $true
Txt "bank: center, scale, bandwidth,`nmaxima của score trên F0`nscaler: mean/std score train`nDùng lại từ checkpoint" 969 260 350 165 24

Route @(448,435,448,475,353,475,353,535)
Route @(448,435,448,475,1039,475,1039,535)
Route @(1140,435,1140,503,600,503,600,535) $true
Route @(1250,435,1250,535) $true

Box 48 535 610 285 $script:green
Txt 'NHÁNH A — Hai đoạn kề nhau' 72 550 565 48 29 $script:ink $true
Txt 'descriptors (200 mẫu, hop 100) → raw_profiles' 72 603 565 40 23 $script:muted
Txt "desc [D,13,2] + ends [D], seg [D]`nChuẩn hóa bằng bank bên trong hàm`n52 Gaussian MMD + 39 Energy`nĐầu ra: raw [D,91], masks [D,7]" 72 655 565 150 25

Box 734 535 610 285 $script:purple
Txt 'NHÁNH B — Tham chiếu trễ' 758 550 565 48 29 $script:ink $true
Txt 'lag_raw(rec, bank, cfg, start_seconds)' 758 603 565 40 23 $script:muted
Txt "Tự tạo desc [D,13,2], W=200, hop=100`nChuẩn hóa; cửa sổ 1 s; lag 2 / 4 / 6 s`nĐầu ra: score [D,39], mask [D,3]`nKèm ends [D] và segment [D]" 758 655 565 150 25

Route @(353,820,353,855,696,855,696,895)
Route @(1039,820,1039,855,696,855,696,895)
Route @(1344,330,1374,330,1374,960,1344,960) $true
Box 48 895 1296 140 $script:green
Txt 'Log score bằng maxima F0 + ghép mask' 72 912 1248 50 31 $script:ink $true
Txt 'base [D,98] = 91 score + 7 mask     |     lag [D,42] = 39 score + 3 mask' 72 974 1248 45 27

Arrow 696 1035 696 1090
Box 48 1090 1296 170 $script:blue
Txt 'Chọn endpoint đánh giá → lấy 32 bước → transpose' 72 1108 1248 50 31 $script:ink $true
Txt 'Đi kèm: ends [D], seg [D], metadata ứng viên [Q,5]. Bỏ chuỗi thiếu lịch sử hoặc qua gap.' 72 1165 1248 45 24
Txt 'Đầu ra: base_seq [N,98,32] + lag_seq [N,42,32]; giữ metadata [N,5] riêng.' 72 1211 1248 45 27

Arrow 696 1260 696 1315
Route @(1344,375,1374,375,1374,1390,1344,1390) $true
Box 48 1315 1296 155 $script:purple
Txt 'assemble: Z-score → clip → đặt score thiếu lịch sử về 0' 72 1331 1248 50 31 $script:ink $true
Txt 'Dùng scaler nguồn. Mask giữ 0/1; không ghép Time, nhãn hoặc metadata vào tensor.' 72 1391 1248 50 25

Arrow 696 1470 696 1525
Box 48 1525 1296 145 $script:green
Txt 'ĐẦU RA CHO CNN: X [N,140,32], float32' 72 1540 1248 55 37 $script:ink $true
Txt 'Thứ tự kênh: 91 score base | 39 score lag | 7 mask base | 3 mask lag' 72 1607 1248 45 28
Txt 'R: hàng CSV     D: descriptor     Q: cửa sổ ứng viên     N: chuỗi hợp lệ' 48 1710 1300 45 25
End-Figure '00-architecture.png' '32 là số thời điểm đặc trưng cách nhau 10 ms. Mỗi score chỉ dùng dữ liệu đã nhận đến endpoint.'

Start-Figure 'E1: dữ liệu đầu vào đi qua 8 bước' 'Đọc theo số thứ tự. Mỗi shape cho biết số lượng phần tử trên từng trục.' 800
$steps = @(
    @('1. Đọc CSV', '[R, 14] → [R, 13]', 'Tách cột thời gian', $script:blue),
    @('2. Tóm tắt cửa sổ', '[D, 200, 13]', '→ [D, 13, 2]', $script:purple),
    @('3. Đổi thang đo', '[D, 13, 2]', 'Giữ nguyên shape', $script:purple),
    @('4. So hai đoạn kề', '52 Gaussian + 39 Energy', '= 91 score mỗi bước', $script:green),
    @('5. So với quá khứ xa', '13 tín hiệu × 3 lag', '= 39 score mỗi bước', $script:green),
    @('6. Mask + log', '130 score + 10 mask', 'base: 98  |  lag: 42', $script:orange),
    @('7. Lấy chuỗi', '[N, 98, 32]', 'và [N, 42, 32]', $script:blue),
    @('8. Chuẩn hóa, ghép', '[N, 140, 32]', 'Sẵn sàng đưa vào CNN', $script:green)
)
for ($i=0; $i -lt 8; $i++) {
    $x = 48 + ($i % 4)*334; $y = 190 + [math]::Floor($i/4)*224
    Box $x $y 310 188 $steps[$i][3]
    Txt $steps[$i][0] ($x+16) ($y+17) 280 43 24 $script:ink $true
    Txt $steps[$i][1] ($x+16) ($y+76) 280 55 22
    Txt $steps[$i][2] ($x+16) ($y+132) 280 48 21 $script:muted
}
Txt 'R = hàng CSV     D = cửa sổ tóm tắt     N = chuỗi đầu vào     32 = bước thời gian' 48 665 1300 55 25
End-Figure '00-overview.png' 'Chỉ minh họa tiền xử lý. Chưa thực hiện phân loại normal/fault trong các bước này.'

Start-Figure 'Bước 1 — Tách thời gian khỏi tín hiệu' 'Ví dụ giả định: bản ghi 10 giây, 10.000 hàng mỗi giây → R = 100.000 hàng.'
Box 48 190 550 290 $script:blue
Txt 'Bảng CSV' 72 210 500 45 29 $script:ink $true
Txt '[100.000, 14]' 72 265 500 60 38
Txt "Time | Ipv | Vpv | ... | Vf`n0,0000 | ...`n0,0001 | ...`n0,0002 | ..." 72 345 500 130 24
Arrow 625 330 735 330
Box 768 190 582 150 $script:green
Txt '13 tín hiệu → [100.000, 13]' 790 212 540 55 31 $script:ink $true
Txt 'Dùng cho các bước tạo đặc trưng' 790 278 540 45 23
Box 768 372 582 108 $script:orange
Txt 'Time → [100.000]' 790 385 540 45 29 $script:ink $true
Txt 'Dùng kiểm tra thời gian và căn cửa sổ' 790 431 540 42 23
Txt 'Mỗi hàng là 13 giá trị được ghi ở cùng một thời điểm.' 48 535 1300 65 30
End-Figure '01-csv.png' 'Hàm trả rec: còn có segments [R] và tên bản ghi. Time và segment không phải kênh CNN.'

Start-Figure 'Bước 2 — Tóm tắt 200 mẫu thành 13 × 2 số' 'Cửa sổ dài 20 ms; mỗi 10 ms dịch sang một cửa sổ mới.'
$ticks = @('0,50 s','0,51 s','0,52 s','0,53 s','0,54 s')
for ($i=0; $i -lt 5; $i++) { Txt $ticks[$i] (58+$i*130) 185 125 45 23 }
Box 70 245 260 58 $script:blue; Txt '200 mẫu: [200,13]' 82 252 245 45 23
Box 200 322 260 58 $script:purple; Txt '200 mẫu: [200,13]' 212 329 245 45 23
Box 330 399 260 58 $script:blue; Txt '200 mẫu: [200,13]' 342 406 245 45 23
Arrow 635 330 735 330
Box 775 218 575 265 $script:green
Txt 'Mỗi cửa sổ → [13,2]' 799 240 525 55 31 $script:ink $true
Txt "7 biến mức: [mean, std]`n6 biến pha: [RMS, mean]`n13 × 2 = 26 số" 799 316 525 145 28
Txt '[D,200,13] → [D,13,2]' 48 530 1300 75 37 $script:ink $true
End-Figure '02-descriptors.png' 'Đầu ra hàm descriptors: ends [D], desc [D,13,2] và seg [D]. Cửa sổ [D,200,13] là trung gian.'

Start-Figure 'Bước 3 — Đưa descriptor về thang đo chung' 'Median và scale được chuẩn bị từ F0 khỏe của mode nguồn; không fit lại trên mode đích.'
Box 48 190 380 250 $script:purple
Txt 'Bank đã chuẩn bị' 72 212 335 50 29 $script:ink $true
Txt "center: [13,2]`nscale:  [13,2]`nTính từ F0, t ≥ 3 s" 72 290 335 130 27
Arrow 455 310 565 310
Box 600 190 750 250 $script:green
Txt 'Ví dụ một descriptor của Ipv' 626 212 700 50 30 $script:ink $true
Txt "Ban đầu:  [2,4 ; 0,3]`ncenter:    [2,0 ; 0,1]    scale: [0,2 ; 0,1]`nKết quả:  [(2,4−2,0)/0,2 ; (0,3−0,1)/0,1] = [2 ; 2]" 626 286 695 142 25
Txt '(descriptor − center) / scale' 48 490 1300 65 34 $script:ink $true
Txt '[D,13,2] → [D,13,2] : chỉ đổi giá trị, không thêm hoặc bớt trục.' 48 570 1300 55 27
End-Figure '03-scaling.png' 'Bước giải thích: phép đổi thang nằm bên trong raw_profiles và lag_raw, không phải hàm độc lập.'

Start-Figure 'Bước 4 — So sánh hai đoạn kề nhau' 'raw_profiles nhận desc [D,13,2] gốc, ends [D], seg [D], bank và cfg; tự chuẩn hóa bên trong.'
Box 70 205 490 98 $script:blue; Txt 'Đoạn trước: [4,6 ; 4,8) s' 92 230 455 50 30 $script:ink $true
Box 585 205 490 98 $script:purple; Txt 'Đoạn sau: [4,8 ; 5,0) s' 607 230 455 50 30 $script:ink $true
Arrow 1102 254 1320 254
Txt 'e = 5 s' 1160 185 180 48 27
Box 70 340 490 88 $script:blue; Txt 'Riêng Ipv: U có shape [19,2]' 92 363 455 45 27
Box 585 340 490 88 $script:purple; Txt 'Riêng Ipv: V có shape [19,2]' 607 363 455 45 27
Txt 'U và V → một phép MMD → 1 score cho Ipv ở h = 0,2 s' 70 458 1260 55 29 $script:ink $true
Box 70 540 610 85 $script:green; Txt 'Gaussian: 13 biến × 4 h = 52 score' 92 563 570 45 27
Box 710 540 620 85 $script:green; Txt 'Energy: 13 biến × 3 h = 39 score' 732 563 580 45 27
End-Figure '04-adjacent.png' 'Đầu ra: raw [D,91] và masks [D,7]. Ví dụ hình: e=5 s, h=0,2 s; hai thống kê cho một score.'

Start-Figure 'Đoạn sau vẫn là dữ liệu đã nhận' 'Hai cửa sổ dịch theo thời điểm hiện tại. Vùng xám là dữ liệu tương lai, không được dùng.' 800
$ticks = @('4,4 s','4,6 s','4,8 s','5,0 s','5,2 s')
for ($i=0; $i -lt 5; $i++) { Txt $ticks[$i] (210+$i*240) 180 140 45 25 }
Txt "Đang ở`n4,8 s" 48 260 145 100 29 $script:ink $true
Box 220 250 240 110 $script:blue
Box 460 250 240 110 $script:green
Box 700 250 480 110 '#EFF1F4'
Txt 'Đoạn trước' 244 282 210 50 28 $script:ink $true
Txt 'Đoạn sau' 486 282 205 50 28 $script:ink $true
Txt 'Chưa nhận: không dùng' 726 284 435 50 27 $script:muted
Box 698 238 4 135 '#247F75'
Txt 'Hiện tại: 4,8 s' 610 375 320 45 26 '#247F75' $true
Txt "Đang ở`n5,0 s" 48 490 145 100 29 $script:ink $true
Box 220 480 240 110 '#F6F8FA'
Box 460 480 240 110 $script:blue
Box 700 480 240 110 $script:green
Box 940 480 240 110 '#EFF1F4'
Txt 'Đoạn trước' 484 512 210 50 28 $script:ink $true
Txt 'Đoạn sau' 726 512 205 50 28 $script:ink $true
Txt 'Chưa nhận' 964 512 210 50 27 $script:muted
Box 938 468 4 135 '#247F75'
Txt 'Hiện tại: 5,0 s' 850 605 320 45 26 '#247F75' $true
Txt 'Kết quả tại e chỉ dùng dữ liệu đến e; không cần lấy trước phần sau e.' 48 674 1300 50 28 $script:ink $true
End-Figure '04b-causal-window.png' 'Sơ đồ minh họa h = 0,2 s. Tốc độ xử lý realtime thực tế vẫn cần được đo riêng.'

Start-Figure 'Bước 5 — So với đoạn quá khứ xa' 'lag_raw nhận rec gốc, bank, cfg và start_seconds; tự tạo descriptor. Không nhận score bước 4.'
for ($i=0; $i -le 8; $i++) { Txt "$i s" (76+$i*144) 208 100 40 24 }
$bars = @(@(1,2,'Lag 6 s',$script:blue),@(3,4,'Lag 4 s',$script:purple),@(5,6,'Lag 2 s',$script:blue),@(7,8,'Hiện tại',$script:green))
foreach ($bar in $bars) {
    $x = 90 + $bar[0]*144
    Box $x 280 144 105 $bar[3]
    Txt $bar[2] ($x+8) 298 134 70 24 $script:ink $true
}
Txt 'Ví dụ e = 8 s: hiện tại [7,8) so với [5,6), [3,4), [1,2).' 70 432 1260 75 28
Box 70 530 1260 88 $script:green
Txt '13 tín hiệu × 3 lag × 1 score = 39 kênh → [D,39]' 95 550 1210 55 33 $script:ink $true
End-Figure '05-lag.png' 'Đầu ra hàm: ends [D], lag score [D,39], lag mask [D,3] và segment [D].'

Start-Figure 'Bước 6 — Đánh dấu thiếu lịch sử và lấy log' 'Nhận score/mask của hai nhánh và maxima của bank. Mask đã được tạo ở bước 4 và 5.'
Box 48 190 625 220 $script:orange
Txt '130 score + 10 mask' 70 211 580 50 32 $script:ink $true
Txt "91 score base + 7 mask = 98 cột`n39 score lag + 3 mask = 42 cột`nMask = 1: tính được   |   0: thiếu lịch sử" 70 290 580 115 25
Box 710 190 640 220 $script:green
Txt 'Biến đổi từng score hợp lệ' 732 211 595 50 30 $script:ink $true
Txt "u = ln(1 + score / max_F0)`nVí dụ: ln(1 + 0,004 / 0,001)`n         = ln(5) ≈ 1,609" 732 283 595 120 27
Box 48 470 1302 125 $script:blue
Txt 'Đầu ra tạm: base [D,98] và lag [D,42]' 72 490 1250 58 35 $script:ink $true
Txt 'Mask giữ 0/1. Không lấy log của mask.' 72 551 1250 40 25
End-Figure '06-masks-log.png' 'max_F0 được chuẩn bị riêng cho từng score từ dữ liệu khỏe nguồn; ví dụ số là giả định.'

Start-Figure 'Bước 7 — Lấy 32 thời điểm liên tiếp' 'Mỗi cột là một thời điểm đặc trưng; các thời điểm cách nhau 10 ms.'
Txt 'base: 98 kênh' 48 220 290 55 28 $script:ink $true
Txt 'lag: 42 kênh' 48 390 290 55 28 $script:ink $true
for ($col=0; $col -lt 32; $col++) {
    $x = 375 + $col*28
    Box $x 235 24 112 $script:blue
    Box $x 400 24 86 $script:green
}
Txt 'Cũ nhất: e − 310 ms' 375 175 380 45 25
Txt 'Mới nhất: e' 1060 175 230 45 25
foreach ($col in @(0,1,2,30,31)) { Txt ([string]$col) (375+$col*28) 510 50 45 23 }
Txt '...' 790 510 100 45 24
Txt '[D,98] → [N,32,98] → transpose → [N,98,32]' 48 568 1300 50 29 $script:ink $true
Txt 'Tương tự: [D,42] → [N,42,32]' 48 617 1300 45 27
End-Figure '07-sequence.png' 'Nhận thêm ends, seg và endpoint đánh giá. Trả hai tensor chuỗi và metadata [N,5].'

Start-Figure 'Bước 8 — Chuẩn hóa score và ghép đầu vào' 'assemble nhận base [N,98,32], lag [N,42,32], scaler và cfg. Trả X; metadata vẫn để riêng.'
Box 48 184 1302 150 $script:purple
Txt 'z = clip((u − mean_train) / max(std_train, 0.1), −10, 10)' 72 204 1250 55 31 $script:ink $true
Txt 'Ví dụ: u = ln(5); mean = 0,4; std = 0,2 → z ≈ 6,047. Thiếu lịch sử → đặt 0.' 72 274 1250 48 25
$groups = @(@(48,575,'91 score base',$script:green),@(637,345,'39 score lag',$script:blue),@(996,175,'7 mask',$script:orange),@(1185,165,'3 mask',$script:orange))
foreach ($group in $groups) {
    Box $group[0] 395 $group[1] 94 $group[3]
    Txt $group[2] ($group[0]+12) 419 ($group[1]-20) 55 26 $script:ink $true
}
Txt '91 + 39 + 7 + 3 = 140 kênh' 48 524 1300 60 36 $script:ink $true
Txt '[N,140,32]     Một mẫu: [140,32]     Một batch 128: [128,140,32]' 48 594 1300 55 29
End-Figure '08-final.png' 'Các khối màu biểu diễn nhóm kênh. Số 32 là trục thời gian, không phải số mẫu cảm biến thô.'

$script:measurements | ConvertTo-Json
