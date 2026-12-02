# Topic 6 – Phân loại chủ đề tin tức với AG News và DistilBERT

Notebook Jupyter nhận tiêu đề và mô tả ngắn của một bản tin tiếng Anh, sau đó dự đoán một trong bốn chủ đề **World**, **Sports**, **Business** và **Sci/Tech**. Bài thực nghiệm so sánh hai cách huấn luyện DistilBERT và có phần demo dùng mô hình đã lưu.

## Coursework trực tuyến

[Mở coursework Topic 6 – AG News và DistilBERT](https://ag-news-distilbert-coursework.clayoatmeal16.chatgpt.site)

Trang trình bày kết quả thực nghiệm, ma trận nhầm lẫn và demo chạy cả hai cấu hình. Quyền truy cập được quản lý qua tài khoản đã được cấp quyền xem.

## Hướng dẫn chạy từ đầu trong VS Code

1. Cài hai extension **Python** và **Jupyter** của Microsoft trong VS Code.
2. Giải nén gói nộp bài. Thư mục `data` đã chứa `train.csv` và `test.csv`.
3. Trong VS Code, chọn **File → Open Folder** và mở thư mục dự án. Mở `Topic6_AGNews_DistilBERT.ipynb`. Bấm **Select Kernel** ở góc trên bên phải và chọn môi trường Python 3.10–3.12.
4. Bấm **▶** ở ô `%pip install ...` đầu tiên. Nếu vừa thay thư viện hoặc được yêu cầu khởi động lại kernel, hãy khởi động lại rồi tiếp tục từ mục 1.
5. Chạy lần lượt **mục 1 → 2 → 3 → 4 → 5 → 6**. Ở mục 2, kiểm tra notebook đọc được **120.000 mẫu train gốc** và **7.600 mẫu test** nếu dùng bộ AG News chuẩn. Lần đầu cần Internet để tải tokenizer và trọng số DistilBERT.
6. Đợi **mục 5** hoàn tất cả **Frozen Encoder** và **Full Fine-Tuning**. Mỗi cách chạy 3 epoch. Nếu ô còn hiện nút Stop hoặc bộ đếm thời gian còn tăng, để VS Code mở và tránh cho máy vào chế độ ngủ. Dòng `LOAD REPORT` khi bắt đầu huấn luyện có thể hiện `MISSING` cho bộ phân loại mới khởi tạo.
7. Chạy **mục 6** để xem bảng so sánh. Notebook lưu bảng vào `comparison.csv` và in đường dẫn checkpoint dùng cho demo. Tiếp tục **mục 7** để tải checkpoint và **mục 8** để thử tin từ tập test.

```text
Topic 6/
├── README.md
├── Topic6_AGNews_DistilBERT.ipynb
├── data/
│   ├── train.csv
│   └── test.csv
└── topic6_outputs/  (kết quả và hai checkpoint đã huấn luyện)
```

CSV có mã lớp từ 1 đến 4 theo thứ tự World, Sports, Business, Sci/Tech. Notebook chuyển mã thành 0–3 và ghép tiêu đề với mô tả trước khi token hóa. Lần chạy báo cáo lấy 12.000 mẫu có phân tầng từ 120.000 mẫu train gốc, chia thành **10.800 train** và **1.200 validation**. Tập test giữ đủ **7.600 mẫu**. Đặt `TRAIN_LIMIT = None` để dùng toàn bộ tập train gốc trước khi tách validation.

## Huấn luyện và kết quả

- **Frozen Encoder** giữ nguyên trọng số encoder và huấn luyện bộ phân loại.
- **Full Fine-Tuning** cập nhật trọng số của cả encoder lẫn bộ phân loại.

Hai cách dùng cùng checkpoint ban đầu, cùng các tập dữ liệu và 3 epoch. Learning rate của Frozen Encoder là `1e-3`, còn Full Fine-Tuning là `2e-5`. Mỗi cách lưu checkpoint có Macro F1 cao nhất trên validation rồi đánh giá checkpoint đó trên test.

| Cách huấn luyện | Accuracy trên test | Macro F1 trên test | Thời gian trên CPU |
|---|---:|---:|---:|
| Frozen Encoder | 89,45% | 89,49% | Khoảng 1 giờ 20 phút |
| Full Fine-Tuning | 92,41% | 92,40% | Khoảng 2 giờ 26 phút |

Trong lần chạy này, Full Fine-Tuning tăng Accuracy khoảng **2,96 điểm phần trăm** và mất khoảng **1,83 lần** thời gian chạy. Thời gian ghi nhận gồm huấn luyện, validation và lưu checkpoint. Notebook chọn Full Fine-Tuning cho demo vì Macro F1 trên validation đạt **92,97%**, so với **89,60%** của Frozen Encoder.

## Chạy demo bằng checkpoint đi kèm

1. Mở thư mục `Topic 6` trong VS Code và mở notebook. Chọn môi trường Python đã cài các thư viện ở ô đầu.
2. Chạy **mục 1** để nạp thư viện, sau đó chạy **mục 7** để tải checkpoint Full Fine-Tuning. Mục 7 có đường dẫn mặc định trỏ tới checkpoint đi kèm gói nộp bài.
3. Chạy **mục 9** để nhập tiêu đề và mô tả bằng tiếng Anh. Mục 8 là phần thử trên các mẫu test có nhãn gốc. Các checkpoint đã được huấn luyện nên có thể chạy demo trực tiếp sau khi nạp.

Mã nhập bản tin trong mục 9

```python
tieu_de = input("Nhập tiêu đề tiếng Anh: ")
mo_ta = input("Nhập mô tả (có thể bỏ trống): ")
display(predict_news(tieu_de, mo_ta))
```

Để thử Frozen Encoder, đặt dòng sau ở đầu ô code mục 7 rồi chạy lại mục 7 và mục 9.

```python
MODEL_DIR = Path("topic6_outputs/20261118_153613_766279/frozen_encoder")
```

## Các tệp kết quả

| Tệp | Nội dung |
|---|---|
| `comparison.csv` | Accuracy, Macro F1 và thời gian của hai cách huấn luyện |
| `training_comparison.png` | Biểu đồ so sánh kết quả và chỉ số theo epoch |
| `run_config.json` | Cấu hình và kích thước các tập dữ liệu của lần chạy |
| `confusion_matrix.png` | Ma trận nhầm lẫn trong thư mục của từng cách huấn luyện |
| `classification_report.csv` | Precision, Recall và F1 theo từng chủ đề |
| `history.csv` | Kết quả train và validation theo epoch |
| `test_predictions.csv` | Nhãn gốc và nhãn dự đoán của từng mẫu test |

Để demo lại, giữ cả thư mục checkpoint gồm `model.safetensors`, `config.json` và các tệp tokenizer.

## Tài liệu tham khảo

- [AG News Classification Dataset – Kaggle](https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset)
- [DistilBERT Base Uncased – Hugging Face](https://huggingface.co/distilbert/distilbert-base-uncased)
- [Text Classification – Hugging Face](https://huggingface.co/docs/transformers/tasks/sequence_classification)
