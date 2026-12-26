# Smart Waste Classification — Đồ án môn Máy học

## Kết quả thực nghiệm (379 ảnh test)

| Mô hình | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| HOG + SVM | 68,60% | 65,42% |
| HOG + Random Forest | 66,23% | 66,02% |
| Custom CNN | 59,63% | 57,31% |
| **MobileNetV3-Small** | **81,53%** | **78,31%** |

Mô hình được chọn bằng Macro-F1 trên validation (81,66%), không dựa vào test.
Xem số liệu chi tiết và biểu đồ trong thư mục `results/`.

## Chạy nhanh

Python 3.11+ (khuyến nghị 3.12). Từ thư mục gốc:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Demo với checkpoint có sẵn:** cả bốn mô hình đã huấn luyện (SVM, Random Forest, Custom CNN và MobileNetV3). Hai checkpoint joblib được nén lossless để phân phối; không cần tải dataset hoặc huấn luyện lại khi demo. Chỉ tải checkpoint đáng tin cậy từ repository này.

```bash
python predict.py path/to/photo.jpg
python predict.py path/to/photo.jpg --model Custom_CNN
streamlit run app.py
```

**Huấn luyện/tái tạo toàn bộ 4 mô hình:**

```bash
python train.py --cpu
```

Có GPU NVIDIA và cài đúng bộ PyTorch/CUDA thì bỏ `--cpu`. Lần đầu script tải bộ ảnh 41 MB từ kho chính thức của TrashNet, và trọng số MobileNetV3-Small từ PyTorch. Có thể tải tay `dataset-resized.zip` từ https://github.com/garythung/trashnet vào thư mục data/ rồi giải nén để có `data/dataset-resized/{cardboard,glass,metal,paper,plastic,trash}`. Không phân phối lại toàn bộ ảnh. Các ảnh minh họa trong biểu đồ thực nghiệm thuộc TrashNet (Thung & Yang, 2016); nguồn: https://github.com/garythung/trashnet.


## AI Playground

- Một ô chọn ảnh JPEG/PNG/WebP; có thể copy ảnh rồi dán bằng Ctrl+V / Cmd+V trực tiếp ở tab Kiểm thử ảnh (tối đa 15 MB, 25 megapixel).
- Phân loại đồng thời bốn mô hình, so sánh nhãn, điểm và thời gian xử lý.
- Grad-CAM cho CNN và MobileNetV3, hiển thị trên ảnh thực sự đi vào mô hình.
- Dashboard: metrics test, phân bố lớp, confusion matrix và learning curves.
- Cảnh báo điểm thấp minh họa; không bảo đảm nhận diện ảnh ngoài sáu lớp.

## Hosting

### Streamlit Community Cloud (demo đồ án)

1. Đăng nhập https://share.streamlit.io/ bằng GitHub.
2. Create app → dùng repo `dinhdatthong1809/smart-waste-classification`, branch `main`, main file `app.py`.
3. Nếu phần Advanced settings cho phép chọn Python, dùng 3.12.
4. Deploy. Chờ cài các thư viện CPU và mở URL do Streamlit cung cấp. Không cần biến môi trường riêng.
5. Kiểm thử upload ảnh, chọn cả bốn model và Grad-CAM.

### VPS / Dokploy / Docker

```bash
docker compose up -d --build
```

Mở cổng 8501 trên host, hoặc cấu hình reverse proxy HTTPS. Với Dokploy, tạo Application từ GitHub repo, chọn Dockerfile trong thư mục gốc, internal port 8501, cấu hình domain HTTPS. Đề xuất VPS ít nhất 2 vCPU và 2–4 GB RAM cho demo; nhu cầu còn phụ thuộc lượng truy cập. Không công khai cổng quản trị máy chủ.

## Ý nghĩa các tệp

- train.py: tải, EDA, kiểm tra ảnh, chia stratified, trích HOG + histogram màu, train SVM/RF, Custom CNN, MobileNetV3; tạo mọi metrics, manifest, đồ thị, checkpoint.
- predict.py: tải checkpoint của lần chạy và phân loại ảnh đơn.
- app.py: AI Playground Streamlit.
- gradcam.py: trực quan hóa vùng ảnh đóng góp vào dự đoán CNN.
- TrashNet_Experiment.ipynb: trình tự chạy trong Jupyter/Colab, giải thích và hiển thị kết quả.
- results/: kết quả thực nghiệm, confusion matrices, phân tích từng lớp, lịch sử epoch, test prediction, robustness, manifest, model weights.
- summary.json: chọn model bằng validation macro-F1, không chọn theo kết quả test.

## Thí nghiệm

Dữ liệu gốc: 2.527 ảnh; 6 ảnh có nội dung RGB trùng nhưng nhãn khác nhau (3 cặp). Loại toàn bộ 6 ảnh rồi chia 1.764/378/379 train/val/test bằng seed 42. Cùng split cho tất cả. Resize 96×96 cho HOG và CNN; MobileNet dùng transform ImageNet chuẩn. Class weight chỉ từ train; augmentation chỉ train Custom CNN. Mô hình MobileNet dùng backbone frozen, train head 6 lớp, không phải fine-tune toàn bộ.

Baseline SVM/RF chọn tham số bằng validation macro-F1; CNN và MobileNet chọn checkpoint bằng cùng metric. Test để đánh giá cuối. Không tuyên bố kết quả generalize cho ảnh ngoài phân phối: nguồn có nền tương đối đơn giản, chưa có split theo vật thể/chụp, chưa kiểm tra near-duplicates.

## Tái tạo

Kết quả có thể chênh nhỏ do version và phần cứng. Từng checkpoint chỉ nên tải khi tin cậy nguồn (joblib/pickle có thể thực thi code khi load). Repository chứa đủ checkpoint của 4 mô hình, kể cả backbone MobileNetV3. Có thể dự đoán offline sau khi cài dependencies; chạy train cần mạng lần đầu. Hai checkpoint HOG được nén lossless (joblib) mà không sửa tham số. Kết quả được tạo trên CPU với 4 threads. Xem versions trong results/summary.json. UI Streamlit chạy nếu cài phụ thuộc; CLI dùng cùng predict pipeline.
