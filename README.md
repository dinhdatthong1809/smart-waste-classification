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

**Demo với checkpoint có sẵn:** MobileNetV3 (head đã huấn luyện; backbone ImageNet tải tự động từ torchvision khi chưa có cache) và Custom CNN. Không cần tải toàn bộ dataset để dự đoán.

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


## Ý nghĩa các tệp

- train.py: tải, EDA, kiểm tra ảnh, chia stratified, trích HOG + histogram màu, train SVM/RF, Custom CNN, MobileNetV3; tạo mọi metrics, manifest, đồ thị, checkpoint.
- predict.py: tải checkpoint của lần chạy và phân loại ảnh đơn.
- app.py: UI demo Streamlit tùy chọn.
- TrashNet_Experiment.ipynb: trình tự chạy trong Jupyter/Colab, giải thích và hiển thị kết quả.
- results/: kết quả thực nghiệm, confusion matrices, phân tích từng lớp, lịch sử epoch, test prediction, robustness, manifest, model weights.
- summary.json: chọn model bằng validation macro-F1, không chọn theo kết quả test.

## Thí nghiệm

Dữ liệu gốc: 2.527 ảnh; 6 ảnh có nội dung RGB trùng nhưng nhãn khác nhau (3 cặp). Loại toàn bộ 6 ảnh rồi chia 1.764/378/379 train/val/test bằng seed 42. Cùng split cho tất cả. Resize 96×96 cho HOG và CNN; MobileNet dùng transform ImageNet chuẩn. Class weight chỉ từ train; augmentation chỉ train Custom CNN. Mô hình MobileNet dùng backbone frozen, train head 6 lớp, không phải fine-tune toàn bộ.

Baseline SVM/RF chọn tham số bằng validation macro-F1; CNN và MobileNet chọn checkpoint bằng cùng metric. Test để đánh giá cuối. Không tuyên bố kết quả generalize cho ảnh ngoài phân phối: nguồn có nền tương đối đơn giản, chưa có split theo vật thể/chụp, chưa kiểm tra near-duplicates.

## Tái tạo

Kết quả có thể chênh nhỏ do version và phần cứng. Từng checkpoint chỉ nên tải khi tin cậy nguồn (joblib/pickle có thể thực thi code khi load). Repository không chứa hai file joblib HOG lớn hoặc cache backbone ImageNet; hãy chạy train để tái tạo, hoặc copy từ thư mục results/ của ZIP đầy đủ của đồ án. MobileNet tải backbone ImageNet1K_V1 khi cache chưa có; lần đầu cần mạng. Custom CNN dùng checkpoint có sẵn. Kết quả được tạo trên CPU với 4 threads. Xem versions trong results/summary.json. UI Streamlit chạy nếu cài phụ thuộc; CLI dùng cùng predict pipeline.
