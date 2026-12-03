# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO trong `ultralytics 8.4.215`), giữ cố định qua `baseline`, `round0`, `round1`, `round2`; cấu hình train cố định `50 epoch`, `imgsz=640`, `batch=8`, `freeze=23` trên Google Colab Tesla T4 GPU.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) `30` ảnh test lấy từ 3 đoạn ghi (`R04`, `R05`, `R06` × 10 ảnh), tổng `95` box gồm **`77 car`**, **`8 truck`**, **`10 pedestrian`** (`labels/test.sha256`: `0ca8d3f7410293351369ba82854789afa6c52f3bb31690d0a2b48ec12383caad`).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** dùng `python tools/al.py init --seed 42` để chọn `20` ảnh trải đều cả 7 đoạn ghi của pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09`: 3 ảnh/đoạn; `R10`: 2 ảnh), đảm bảo hai ảnh cùng đoạn cách nhau ít nhất 3 giây để bộ train đầu đa dạng khung cảnh đường, ánh sáng và tình huống giao thông (`46` box: `35 car`, `5 truck`, `6 pedestrian`).
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có):
  - Với xe tải / đầu kéo container liền khối (semi-truck, ví dụ `d19_024.jpg`), gộp cả cabin đầu kéo và thùng phía sau thành **1 box `truck`** cho thống nhất giữa bộ test và mọi vòng train.
  - Với xe kéo rơ-moóc khung lưới rời che gần kín xe kéo (như `d19_007.jpg`), bỏ hẳn phần rơ-moóc và không gán xe kéo bị che khuất vì không nhận rõ thân xe.
  - Với vật thể bị cột đèn hoặc cây cắt ngang chia đôi phần nhìn thấy, vẽ **1 box duy nhất** bao cả hai phần thay vì tách 2 box rời.
  - Tuân thủ chặt ngưỡng chiều cao box `≥ 16 px` (480×300), bỏ nắp ca-pô sát đáy ảnh và bỏ người đang đạp xe (`d19_253.jpg`).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.652 | 0.776 | 0.800 | 0.788 | 0.878 | 0.338 | 0.741 |
| round0 | 20 | 0.705 | 0.780 | 0.821 | 0.800 | 0.921 | 0.513 | 0.682 |
| round1 | 35 | 0.742 | 0.781 | 0.863 | 0.820 | 0.935 | 0.556 | 0.735 |
| round2 | 50 | 0.744 | 0.812 | 0.863 | 0.837 | 0.951 | 0.529 | 0.753 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 44 / 11 / 2 / 10 / 8 | `d19_085.jpg` (`uncertainty = 0.9170`, 11 box): ngã tư có xe tải thùng trắng bị SUV che một phần ở bên phải, nhiều xe nhỏ chồng lấn phía xa bên trái và người đi bộ gần cột đèn khiến model phân vân giữa `car`/`truck` và ranh giới box. |
| round2 | 15/15 | 31 / 13 / 1 / 4 / 6 | `d19_177.jpg` (`uncertainty = 0.8566`, 5 box): hàng xe đỗ sát nhau khuất sau cột biển báo và người đi bộ đứng trong vùng bóng râm tối bên phải; ngoài ra có 2 ảnh 0-box (`d19_048.jpg`, `d19_061.jpg`, `uncertainty = 0.5000`) được chọn để kiểm tra khả năng sót vật trên đường vắng. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): So với `baseline` COCO chưa train (`mAP50 = 0.652`, `Precision = 0.776`, `Recall = 0.800`, `F1 = 0.788`), model sau vòng cuối `round2` (`50` ảnh train) đạt **`mAP50 = 0.744` (`+0.092`)**, `Precision = 0.812` (`+0.036`), `Recall = 0.863` (`+0.063`) và `F1 = 0.837` (`+0.049`). Theo từng lớp: **`car AP50`** tăng đều qua từng vòng từ `0.878 → 0.921 → 0.935 → 0.951` (`+0.073`); **`truck AP50`** tăng mạnh nhất từ `0.338 → 0.513 → 0.556` ở `round1` rồi ổn định ở `0.529` ở `round2` (`+0.191` so với baseline); **`pedestrian AP50`** giảm tạm ở `round0` (`0.741 → 0.682` do chỉ có 6 nhãn ban đầu) nhưng hồi phục dần qua `round1` (`0.735`) và vượt baseline ở `round2` (`0.753`, `+0.012`).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?
  - **Cải thiện nhiều nhất:** `truck` (`+0.191` AP50 so với baseline, và `car` ổn định nhất lên `0.951`). Trên COCO gốc, YOLO26n thường xếp xe bán tải (`pickup`) và một số SUV lớn vào lớp `truck`, gây nhiều dự đoán giả `truck` (`baseline` có `FP truck = 10`, `Precision = 0.333`). Sau khi học theo guideline của lab (chỉ xem `d19_184.jpg` giữa `results/baseline/preview.jpg` và `results/round2/preview.jpg`: `baseline` đoán nhầm bán tải đen thành `truck 0.77`, còn `round2` sửa đúng thành `car 0.88`), độ chính xác phân biệt `pickup`/`car` với `truck` cải thiện rõ rệt.
  - **Kém nhất:** `truck` vẫn là lớp thấp nhất (`AP50 = 0.529`, `TP = 4`, `FP = 3`, `FN = 4`) vì cả 50 ảnh train chỉ có đúng **`10` mẫu `truck`** (`5` ở `round0`, `3` ở `round1`, `2` ở `round2`) và bộ test cũng chỉ có **`8` nhãn `truck`**, nên model chưa đủ mẫu đa dạng cho các biến thể van chở hàng thân kín và xe tải xa.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi):
  - **Ví dụ bỏ sót (`FN = 13` ở ngưỡng `0.25`):** Trong `results/round2/test_predictions.csv` và `results/round2/preview.jpg`, ở **`d19_253.jpg`** model bỏ sót `pedestrian` `[258, 146, 267, 174]` đứng bên lề phải (và ở **`d19_266.jpg`** sót `3` `pedestrian` đi sát nhau) — giả thuyết là người có bề ngang hẹp (`~9 px`), đứng cạnh cột/bóng râm tối và tập train mới chỉ có `14` mẫu `pedestrian` (`6 + 5 + 3`). Ngoài ra ở **`d19_024.jpg`**, model bỏ sót `2` `truck` gồm xe van chở hàng trắng `[39, 145, 83, 173]` ở rìa trái do ít gặp mẫu van chở hàng thân kín khi train.
  - **Ví dụ nhận nhầm (`FP = 19` ở ngưỡng `0.25`):** Ở **`d19_253.jpg`** (góc dưới phải `preview.jpg`), model vẫn dự đoán nhầm người đang **đạp xe đạp** sát mép phải là `pedestrian` (do trọng số COCO khởi tạo vốn gán người trên xe đạp là `person`, trong khi 50 ảnh train hầu như chưa đủ mẫu âm cho người đi xe đạp); ở **`d19_024.jpg`**, model dự đoán nhầm xe tải trắng bên trái thành `car` (`conf = 0.673`) và tạo box chồng (`truck 0.333` / `car 0.480`) lên phần cabin đầu kéo.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?
  - Tập `round0` (`20` ảnh từ `--seed 42`) được chia đều toàn pool (`7` đoạn ghi, trung bình **`2,30` box/ảnh**) với nhiều cảnh đường thoáng, còn `round1` và `round2` ưu tiên các khung hình bất định tập trung vào ngã tư đông xe, che khuất và bóng râm đậm ở đoạn `R03`, `R07`, `R08` — mật độ tăng lên **`4,47` box/ảnh** (`round1`) và **`3,27` box/ảnh** (`round2`), kèm 2 ảnh `0-box` (`d19_048.jpg`, `d19_061.jpg`) để model kiểm chứng vùng khó nhận diện. Nhờ vậy mỗi ảnh gán ở vòng 1–2 mang lại nhiều box sửa lỗi (`11–13` box chỉnh, `4–10` box thêm mỗi vòng) và cải thiện mạnh `Recall` (`0.821 → 0.863`).

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test chỉ có **`30` ảnh** thuộc **3 đoạn ghi ban ngày** (`R04`, `R05`, `R06` × 10 ảnh), đặc biệt số nhãn lớp **`truck` (`8` box)** và **`pedestrian` (`10` box)** rất nhỏ nên chỉ 1–2 dự đoán thay đổi đã làm AP50 của riêng hai lớp này dao động `5–12%`; đồng thời các đoạn ghi trong cùng ngày nắng không kiểm tra được khả năng tổng quát sang trời tối, mưa hay bối cảnh đường phố khác.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở **`round2`** (`50` ảnh train: `20 + 15 + 15`, đã duyệt đủ 100% ảnh model chọn ở cả 2 vòng bắt buộc) vì đường `mAP50` đã bắt đầu chững (`0.742` → `0.744`) với `freeze=23` và thời lượng nộp bài sắp tới hạn; nếu có thêm 2 giờ, tôi sẽ tiếp tục chạy `round3` từ `selections/round3.txt`, chủ động bổ sung thêm các khung hình chứa **xe tải/van (`truck`)**, **người đi bộ vùng tối (`pedestrian`)** và **mẫu âm người đi xe đạp**, đồng thời thử mở khóa sâu hơn backbone hoặc so sánh thêm `yolo26s.pt` trên một tập validation độc lập để đánh giá độ ổn định.

