# Vietnamese Text Summarization

Project này xây dựng hệ thống tóm tắt văn bản tiếng Việt theo hướng **abstractive summarization**. Mặc định repo sử dụng pretrained model `VietAI/vit5-base` và fine-tune trên dataset `nam194/vietnews` bằng HuggingFace Transformers.

## Cấu trúc thư mục

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── pretrained_vit5_base.yaml
├── src/
│   ├── __init__.py
│   ├── train_pretrained.py
│   ├── infer_pretrained.py
│   ├── dataset_utils.py
│   ├── metrics.py
│   └── utils.py
├── app/
│   └── streamlit_app.py
├── notebooks/
│   └── kaggle_run_example.ipynb
├── scripts/
│   ├── train_kaggle.sh
│   └── infer_example.sh
├── outputs/
│   └── .gitkeep
├── checkpoints/
│   └── .gitkeep
└── results/
    └── .gitkeep
```

- `configs/`: cấu hình train mặc định.
- `src/`: code load dữ liệu, train, đánh giá và inference.
- `app/`: demo Streamlit.
- `notebooks/`: ví dụ chạy trên Kaggle/Colab.
- `scripts/`: lệnh shell mẫu.
- `outputs/`: model cuối cùng sau khi fine-tune.
- `checkpoints/`: checkpoint trong quá trình train.
- `results/`: metric và sample prediction.

## Cài đặt

```bash
git clone <repo-url>
cd vietnamese-text-summarization
pip install -r requirements.txt
```

Trên Windows nếu lệnh `python` không chạy được, dùng `py` thay thế:

```bash
py -m pip install -r requirements.txt
```

Nếu `py` mặc định trỏ tới Python quá mới hoặc môi trường chưa có thư viện ML, hãy chỉ định bản Python ổn định hơn. Trên máy local đã kiểm thử, lệnh chạy được là:

```bash
py -3.12 -m pip install -r requirements.txt
py -3.12 -m src.train_pretrained --config configs/pretrained_vit5_base.yaml
```

## Chạy trên Kaggle

1. Tạo Kaggle Notebook.
2. Bật GPU trong phần Accelerator.
3. Clone repo:

```bash
!git clone <repo-url>
%cd vietnamese-text-summarization
```

4. Cài thư viện:

```bash
!pip install -r requirements.txt
```

5. Train:

```bash
!bash scripts/train_kaggle.sh
```

Nếu script chưa có quyền chạy trên Linux:

```bash
!chmod +x scripts/train_kaggle.sh scripts/infer_example.sh
```

## Chạy train bằng Python

```bash
python -m src.train_pretrained --config configs/pretrained_vit5_base.yaml
```

Ví dụ chạy nhanh với subset nhỏ:

```bash
python -m src.train_pretrained \
  --config configs/pretrained_vit5_base.yaml \
  --train_subset_size 50 \
  --eval_subset_size 10 \
  --test_subset_size 10 \
  --num_train_epochs 1
```

Trên Windows có thể dùng:

```bash
py -m src.train_pretrained --config configs/pretrained_vit5_base.yaml
```

Nếu `py -m` dùng sai môi trường, chạy:

```bash
py -3.12 -m src.train_pretrained --config configs/pretrained_vit5_base.yaml
```

Các tham số dòng lệnh sẽ override giá trị trong YAML, ví dụ:

```bash
python -m src.train_pretrained \
  --config configs/pretrained_vit5_base.yaml \
  --model_name VietAI/vit5-base \
  --dataset_name nam194/vietnews \
  --train_subset_size 10000 \
  --eval_subset_size 1000 \
  --test_subset_size 1000 \
  --max_source_length 512 \
  --max_target_length 128 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 3e-5 \
  --num_train_epochs 3 \
  --output_dir checkpoints/vit5-summarization \
  --final_model_dir outputs/vit5-summarization-final
```

## Chạy inference

```bash
python -m src.infer_pretrained \
  --model_dir outputs/vit5-summarization-final \
  --text "Văn bản dài cần tóm tắt..."
```

Hoặc đọc từ file:

```bash
python -m src.infer_pretrained \
  --model_dir outputs/vit5-summarization-final \
  --input_file data/input.txt
```

## Chạy demo Streamlit

```bash
streamlit run app/streamlit_app.py
```

## Kết quả đầu ra

- Checkpoint trong quá trình train: `checkpoints/`
- Final model: `outputs/vit5-summarization-final`
- Test metrics: `results/test_metrics.json`
- Sample predictions: `results/sample_predictions.csv`

## Metric

Repo dùng ROUGE để đánh giá chất lượng tóm tắt:

- **ROUGE-1**: mức độ trùng khớp unigram giữa bản sinh và bản tham chiếu.
- **ROUGE-2**: mức độ trùng khớp bigram.
- **ROUGE-L**: đo chuỗi con chung dài nhất, thường phản ánh tốt cấu trúc nội dung.

## Xử lý lỗi thường gặp

Nếu CUDA out of memory:

- Giảm `per_device_train_batch_size` xuống `1`.
- Giảm `max_source_length` xuống `384` hoặc `256`.
- Tăng `gradient_accumulation_steps`.

Nếu gặp lỗi `eval_strategy` hoặc `evaluation_strategy`, script đã có fallback theo version Transformers. Nếu vẫn lỗi, hãy cập nhật Transformers:

```bash
pip install -U transformers
```

Nếu dataset không tự nhận diện đúng cột văn bản hoặc cột tóm tắt:

```bash
python -m src.train_pretrained \
  --config configs/pretrained_vit5_base.yaml \
  --document_column article \
  --summary_column summary
```

Nếu train quá lâu, giảm:

```bash
--train_subset_size 1000 --eval_subset_size 100 --test_subset_size 100
```

## Ghi chú cho báo cáo

```text
Trong phương pháp sử dụng mô hình pretrained, nhóm lựa chọn VietAI/vit5-base, một mô hình encoder-decoder đã được huấn luyện trước cho tiếng Việt. Mô hình được fine-tune trên bộ dữ liệu VietNews cho bài toán tóm tắt văn bản tự động. Đầu vào của mô hình là văn bản gốc, đầu ra là bản tóm tắt tham chiếu. Quá trình huấn luyện sử dụng Seq2SeqTrainer, tokenization với độ dài tối đa 512 token cho văn bản đầu vào và 128 token cho bản tóm tắt. Chỉ số ROUGE-1, ROUGE-2 và ROUGE-L được sử dụng để đánh giá chất lượng tóm tắt.
```
