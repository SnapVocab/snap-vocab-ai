# SnapVocab AI Service · Từ ảnh đến danh sách từ vựng

Tài liệu mô tả đầu vào và đầu ra của từng bước xử lý một ảnh bàn học. Trong ví dụ, Florence-2 tìm thấy laptop và sách khi quét toàn ảnh, chuột máy tính khi quét từng vùng và cốc khi đối chiếu ảnh với mô tả do chính model tạo ra.

> Các nhãn, tọa độ, điểm CLIP và thời gian xử lý là **dữ liệu minh họa**. Các đoạn JSON ở giữa pipeline mô tả dữ liệu trong bộ nhớ. Chỉ request, phản hồi `QUEUED` và webhook cuối cùng đi qua HTTP trong luồng bất đồng bộ này.

## Cấu hình dùng trong ví dụ

Luồng chính theo cấu hình `.env.serverless` trong repo. Biến môi trường trên máy chạy có thể ghi đè các giá trị này. Kiểm tra `GET /health` để biết `model_version`, `florence_loaded` và `clip_loaded` của service đang chạy.

| Thành phần | Serverless | GPU local theo `.env.gpu` |
|---|---|---|
| Model chính | `microsoft/Florence-2-large` | `microsoft/Florence-2-large` |
| Quét toàn ảnh và 4 vùng | Bật | Bật |
| Tự tạo mô tả và định vị cụm từ | Bật | Bật |
| Mô tả từng vùng chi tiết | Tắt | Tắt |
| Quét bộ từ vựng nền | Tắt | Bật |
| `openai/clip-vit-base-patch32` | Tắt | Kiểm chứng các nhãn từ bộ từ vựng nền |

## Sơ đồ xử lý

```mermaid
flowchart TD
    A["1. Nhận yêu cầu và tải ảnh"] --> B["2. Xoay ảnh, đổi RGB, thu nhỏ"]
    B --> C["3. Phát hiện trên toàn ảnh"]
    B --> D["4. Phát hiện trên 4 vùng"]
    B --> E["5. Sinh mô tả"]
    B --> F["6. Định vị cụm từ"]
    E --> F
    C --> G["7. Chuẩn hóa nhãn bằng NLTK và WordNet"]
    D --> G
    F --> G
    G --> H{"8. Quét từ vựng nền?"}
    H -->|Có| I["Tìm thêm vật thể bằng Florence-2"]
    H -->|Không| J["9. Lọc diện tích và từ điển"]
    I --> J
    J --> K["10. Loại trùng và chọn một vùng mỗi nhãn"]
    K --> L{"11. Có nhãn base và CLIP đã nạp?"}
    L -->|Có| M["CLIP kiểm chứng riêng các nhãn base"]
    L -->|Không| N["12. Gán headword và reliability"]
    M --> N
    N --> O["13. Gửi webhook về backend"]
```

Các nhánh trong sơ đồ thể hiện quan hệ dữ liệu. Trong [FlorenceEngine.detect](app/pipeline/florence.py), service gọi từng tác vụ theo thứ tự và chuẩn hóa nhãn ngay khi nhận kết quả. Bước 7 giải thích chung cách chuẩn hóa đó.

## 1. Nhận yêu cầu và tải ảnh

**Đầu vào** của `POST /api/v1/detect-async` gồm mã yêu cầu, URL tải ảnh và URL nhận kết quả. Khi tích hợp thật, `image_url` là URL có chữ ký và còn hiệu lực.

```json
{
  "request_id": "scan-001",
  "image_url": "https://storage.example.com/desk.jpg",
  "callback_url": "https://api.example.com/scan/webhook"
}
```

**Đầu ra tức thời** xác nhận service đã tiếp nhận yêu cầu.

```json
{"request_id": "scan-001", "status": "QUEUED"}
```

Tác vụ nền tải dữ liệu nhị phân của ảnh và giải mã thành đối tượng `PIL.Image`. Backend dùng `request_id` để ghép webhook ở bước 13 với yêu cầu này.

## 2. Chuẩn hóa ảnh bằng Pillow

| Thuộc tính | Đầu vào | Đầu ra |
|---|---|---|
| Ảnh | `desk.jpg` đã giải mã | `PIL.Image` ở chế độ RGB |
| Kích thước | 4032 × 3024 px | 1400 × 1050 px |
| Hướng | Theo dữ liệu EXIF | Đúng chiều hiển thị |

Service áp dụng hướng EXIF trước, đổi sang RGB rồi giới hạn cạnh dài nhất theo `MAX_INPUT_SIZE` (mặc định 1400 px). Ảnh nhỏ hơn giới hạn được giữ nguyên kích thước.

**Quy ước tọa độ** trong các bước sau là `[x1, y1, x2, y2]` tính bằng pixel. Gốc tọa độ ở góc trên trái, trục x hướng sang phải, trục y hướng xuống dưới. Ngoại trừ tọa độ cục bộ ở bước 4, mọi khung đều thuộc ảnh **1400 × 1050**.

## 3. Phát hiện vật thể trên toàn ảnh

**Đầu vào** là ảnh RGB và prompt `<OD>` của Florence-2.

**Đầu ra** sau khi giải mã kết quả model gồm hai danh sách cùng thứ tự. Nhãn thứ i ứng với khung thứ i.

```json
{
  "bboxes": [[200, 150, 950, 750], [50, 650, 350, 950]],
  "labels": ["laptop", "book"]
}
```

Sau khi chuẩn hóa nhãn, service thêm nguồn phát hiện và điểm xếp hạng.

```json
[
  {"label": "laptop", "score": 0.90, "box": [200, 150, 950, 750], "source": "od"},
  {"label": "book", "score": 0.90, "box": [50, 650, 350, 950], "source": "od"}
]
```

## 4. Phát hiện vật thể nhỏ trên 4 vùng chồng lấn

**Đầu vào** là bốn ảnh cắt từ ảnh đã chuẩn hóa. Mỗi ảnh có kích thước 840 × 630 px và dùng cùng prompt `<OD>`.

| Vùng | Khung cắt trên ảnh toàn phần |
|---|---|
| Trên trái | `[0, 0, 840, 630]` |
| Trên phải | `[560, 0, 1400, 630]` |
| Dưới trái | `[0, 420, 840, 1050]` |
| Dưới phải | `[560, 420, 1400, 1050]` |

**Đầu ra cục bộ** của vùng dưới phải trong ví dụ này là một con chuột máy tính.

```json
{"bboxes": [[450, 180, 600, 300]], "labels": ["computer mouse"]}
```

Service bỏ các khung cách mép cắt bên trong dưới 8 px để hạn chế vật thể bị cắt dở. Với khung còn lại, cộng 560 vào hai tọa độ x và 420 vào hai tọa độ y.

```json
{"label": "computer mouse", "score": 0.88, "box": [1010, 600, 1160, 720], "source": "od_tile"}
```

## 5. Sinh mô tả chi tiết

**Đầu vào** là toàn ảnh và prompt `<MORE_DETAILED_CAPTION>`.

**Đầu ra** là văn bản tiếng Anh chưa có tọa độ.

```text
A laptop is sitting on a wooden desk. There are two books on the left
side of the laptop. A blue mug and a computer mouse are on the right.
```

## 6. Định vị các cụm từ trong mô tả

**Đầu vào** gồm ảnh ở bước 2, prompt `<CAPTION_TO_PHRASE_GROUNDING>` và nguyên văn mô tả ở bước 5. Hai bước này kết hợp thành kỹ thuật *self-grounding*.

**Đầu ra** liên kết từng cụm từ với một vùng ảnh.

```json
{
  "labels": ["a laptop", "two books", "a blue mug", "a computer mouse"],
  "bboxes": [
    [205, 155, 945, 745],
    [55, 655, 345, 945],
    [1050, 200, 1250, 450],
    [1015, 605, 1155, 715]
  ]
}
```

Cụm `a blue mug` bổ sung một vật thể mới. Ba khung còn lại trùng với các vật thể đã phát hiện ở bước 3 và 4.

## 7. Chuẩn hóa nhãn bằng NLTK và WordNet

Hàm [clean_label](app/pipeline/labels.py) tách từ, xác định từ loại, chọn cụm danh từ, đưa danh từ về dạng gốc và loại nhãn không phù hợp. Bảng dưới đây dùng các ví dụ đã kiểm tra bằng hàm này.

| Đầu vào | Đầu ra | Cách xử lý |
|---|---|---|
| `a laptop` | `laptop` | Bỏ mạo từ |
| `two books` | `book` | Bỏ số lượng, đưa về số ít |
| `a blue mug` | `mug` | Giữ danh từ chính |
| `a computer mouse` | `computer mouse` | Giữ danh từ ghép có trong WordNet |
| `background` | `None` | Loại nhãn chỉ nền ảnh |

Ví dụ đầu ra nội bộ cho chiếc cốc sau khi gắn nguồn phát hiện:

```json
{"label": "mug", "score": 0.80, "box": [1050, 200, 1250, 450], "source": "self"}
```

Nếu bật `ENABLE_DENSE_CAPTION`, Florence-2 còn nhận toàn ảnh với prompt `<DENSE_REGION_CAPTION>` và trả về các mô tả vùng cùng khung tương ứng. Service cũng chuẩn hóa các mô tả này và gắn nguồn `dense`.

## 8. Quét bộ từ vựng nền khi được bật

**Serverless bỏ qua bước này.** Hai ví dụ `bottle` và `banana` dưới đây chỉ minh họa nhánh GPU local và được dùng tiếp tại bước 11.

**Đầu vào** là ảnh và bộ từ vựng sau khi bỏ những từ đã khớp với nhãn hiện có. Service chia thành nhóm tối đa 12 từ rồi gọi Florence-2.

```text
Prompt: <CAPTION_TO_PHRASE_GROUNDING>
Text: bottle. cup. fork. knife. spoon. bowl. banana. apple. sandwich. orange.
```

**Đầu ra minh họa** gồm hai nhãn khớp chính xác với từ trong nhóm. Bước này loại ngay những khung chiếm hơn 85% diện tích ảnh.

```json
[
  {"label": "bottle", "score": 0.70, "box": [1200, 500, 1350, 850], "source": "base"},
  {"label": "banana", "score": 0.70, "box": [400, 800, 600, 900], "source": "base"}
]
```

## 9. Lọc theo diện tích và từ điển

**Đầu vào** là danh sách phát hiện từ các bước đang bật. Tỷ lệ diện tích được tính bằng `((x2 - x1) × (y2 - y1)) / (W × H)` với các khung hợp lệ.

Mặc định, service giữ khung chiếm từ **0,4% đến 85%** diện tích ảnh. Hai dòng cuối là tình huống kiểm tra riêng cho bộ lọc.

| Nhãn đầu vào | Khung | Tỷ lệ | Đầu ra |
|---|---|---:|---|
| laptop | `[200, 150, 950, 750]` | 30,61% | Giữ |
| pencil | `[10, 10, 15, 15]` | 0,0017% | Loại vì quá nhỏ |
| desk | `[0, 0, 1400, 1050]` | 100% | Loại vì quá lớn |

Khi `REQUIRE_DICTIONARY_LABELS=true`, từ cuối của nhãn phải hợp lệ theo bộ kiểm tra từ điển. Ví dụ, service kiểm tra `mouse` cho nhãn `computer mouse`.

## 10. Loại khung trùng và chọn một khung cho mỗi nhãn

**Đầu vào** minh họa hai lần phát hiện cùng một laptop.

```json
[
  {"label": "laptop", "score": 0.90, "source": "od", "box": [200, 150, 950, 750]},
  {"label": "laptop", "score": 0.80, "source": "self", "box": [205, 155, 945, 745]}
]
```

Thuật toán NMS xét khung có điểm cao trước. IoU là diện tích phần giao chia cho diện tích phần hợp của hai khung.

- Hai nhãn giống nhau có ngưỡng IoU từ 0,5.
- Hai nhãn liên quan theo `labels_match` có ngưỡng IoU từ 0,7.

Hai khung laptop có IoU xấp xỉ 0,9702. **Đầu ra** giữ khung từ nguồn `od`.

```json
{"label": "laptop", "score": 0.90, "source": "od", "box": [200, 150, 950, 750]}
```

Sau NMS, `_unique_by_label` chỉ giữ một khung có điểm cao nhất cho mỗi nhãn, kể cả khi hai vật thể cùng loại nằm ở hai vị trí khác nhau. Vì vậy, danh sách từ vựng cuối không thể dùng để đếm số đồ vật trong ảnh.

## 11. Kiểm chứng nhãn nền bằng CLIP khi được bật

**Serverless bỏ qua bước này.** Khi CLIP đã được nạp, service chỉ kiểm chứng các khung có `source = base` còn lại sau bước 10.

**Đầu vào** gồm ảnh cắt theo từng khung và danh sách nhãn ứng viên. CLIP mã hóa ảnh và văn bản thành các vector, chuẩn hóa rồi tính độ tương đồng cosine.

| Nhãn cần kiểm tra | Điểm với nhãn đó | Điểm cao nhất trong các ứng viên | Đầu ra |
|---|---:|---:|---|
| bottle | 0,32 | 0,32 | Giữ |
| banana | 0,14 | 0,29 | Loại |

Theo ngưỡng mặc định, điểm của nhãn phải đạt ít nhất 0,23 và cách điểm tốt nhất không quá 0,02. Khung `bottle` được giữ với `score` xếp hạng ban đầu là 0,70. Điểm cosine 0,32 chỉ dùng để kiểm chứng.

## 12. Gán từ tra cứu và mức tin cậy

**Đầu vào** là các phát hiện còn lại. Service lấy từ cuối của nhãn, chuẩn hóa về danh từ số ít và lưu vào `headword` để backend có thể tra cứu dự phòng.

**Đầu ra** cho chuột máy tính:

```json
{
  "label": "computer mouse",
  "headword": "mouse",
  "score": 0.88,
  "source": "od_tile",
  "reliability": "HIGH",
  "box": [1010, 600, 1160, 720]
}
```

| Nguồn | Tác vụ | Điểm xếp hạng | Mức tin cậy mặc định |
|---|---|---:|---|
| `od` | Quét toàn ảnh | 0,90 | HIGH |
| `od_tile` | Quét từng vùng | 0,88 | HIGH |
| `self` | Định vị theo mô tả | 0,80 | MEDIUM |
| `dense` | Mô tả vùng chi tiết | 0,75 | MEDIUM |
| `base` | Quét từ vựng nền | 0,70 | LOW |

**Điểm `score` là hằng số theo nguồn phát hiện.** Giá trị 0,90 dùng để xếp hạng và loại trùng. Không thể suy ra xác suất nhận diện đúng là 90%.

## 13. Trả kết quả về backend

**Đầu vào** của bước đóng gói là bốn phát hiện trong luồng Serverless. Service chuyển mảng tọa độ thành đối tượng có bốn trường và gửi webhook đến `callback_url` đã nhận ở bước 1.

**Đầu ra khi thành công** có dạng sau.

```json
{
  "request_id": "scan-001",
  "status": "DONE",
  "model_version": "Florence-2-large/od+tiled+self",
  "processing_time_ms": 2850,
  "image_width": 1400,
  "image_height": 1050,
  "detections": [
    {
      "label": "laptop",
      "headword": "laptop",
      "score": 0.90,
      "source": "od",
      "reliability": "HIGH",
      "box": {"x1": 200, "y1": 150, "x2": 950, "y2": 750}
    },
    {
      "label": "book",
      "headword": "book",
      "score": 0.90,
      "source": "od",
      "reliability": "HIGH",
      "box": {"x1": 50, "y1": 650, "x2": 350, "y2": 950}
    },
    {
      "label": "computer mouse",
      "headword": "mouse",
      "score": 0.88,
      "source": "od_tile",
      "reliability": "HIGH",
      "box": {"x1": 1010, "y1": 600, "x2": 1160, "y2": 720}
    },
    {
      "label": "mug",
      "headword": "mug",
      "score": 0.80,
      "source": "self",
      "reliability": "MEDIUM",
      "box": {"x1": 1050, "y1": 200, "x2": 1250, "y2": 450}
    }
  ]
}
```

Thời gian 2850 ms chỉ là ví dụ. Trường `processing_time_ms` không bao gồm thời gian chờ trong hàng đợi.

Các endpoint đồng bộ `POST /api/v1/detect` và `POST /api/v1/detect-url` trả trực tiếp `DetectResponse`. Phản hồi đồng bộ còn có `labels`, `annotated_image_base64` và `annotated_image_mime`. Khi `RETURN_ANNOTATED_IMAGE=false`, hai trường ảnh nhận giá trị `null`. Webhook ở trên chỉ gửi dữ liệu để phía nhận tự vẽ khung.

## Tổng hợp input/output từng bước

| Bước | Model hoặc thuật toán | Input | Output |
|---|---|---|---|
| 1 | FastAPI | URL ảnh | Dữ liệu ảnh |
| 2 | Pillow | Dữ liệu ảnh | Ảnh RGB |
| 3 | Florence-2 OD | Ảnh | Nhãn và khung |
| 4 | Florence-2 Tiled OD | 4 ảnh cắt | Nhãn và khung trên ảnh toàn phần |
| 5 | Florence-2 Caption | Ảnh | Đoạn mô tả |
| 6 | Florence-2 Grounding | Ảnh và mô tả | Cụm từ và khung |
| 7 | NLTK và WordNet | Cụm từ | Từ vựng chuẩn hóa |
| 8 | Florence-2 Base Vocabulary | Ảnh và từ vựng nền | Vật thể bổ sung |
| 9 | Bộ lọc diện tích và từ điển | Danh sách phát hiện | Các khung và nhãn hợp lệ |
| 10 | NMS và IoU | Các khung hợp lệ | Danh sách đã loại trùng |
| 11 | CLIP | Ảnh cắt và nhãn | Các phát hiện đã kiểm chứng |
| 12 | Quy tắc theo nguồn | Danh sách phát hiện | Từ tra cứu và mức tin cậy |
| 13 | FastAPI Webhook | Kết quả xử lý | JSON gửi backend |

## Đối chiếu mã nguồn

| Tệp | Nội dung cần xem |
|---|---|
| [app/routers/detect.py](app/routers/detect.py) | Nhận yêu cầu, tải ảnh, đóng gói kết quả và gọi webhook |
| [app/schemas.py](app/schemas.py) | Cấu trúc request, phản hồi và bounding box |
| [app/pipeline/pipeline.py](app/pipeline/pipeline.py) | Thứ tự xử lý, lọc diện tích, chọn nhãn và gán mức tin cậy |
| [app/pipeline/florence.py](app/pipeline/florence.py) | Prompt, cách chia ảnh, điểm nguồn và NMS |
| [app/pipeline/labels.py](app/pipeline/labels.py) | NLTK, WordNet, từ vựng nền và chuẩn hóa nhãn |
| [app/pipeline/clip.py](app/pipeline/clip.py) | Mã hóa ảnh và văn bản, điều kiện giữ khung |
| [app/pipeline/annotate.py](app/pipeline/annotate.py) | Thu nhỏ ảnh và vẽ khung khi được bật |
| [app/config.py](app/config.py) | Giá trị mặc định, cờ tính năng và cách tạo `model_version` |
