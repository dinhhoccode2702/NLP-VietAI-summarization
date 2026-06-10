# NLP-VietAI-summarization

Repo này dùng cho bài tập NLP về tóm tắt văn bản tiếng Việt theo hướng **abstractive summarization**. Nhánh pretrained fine-tune sử dụng `VietAI/vit5-base` với HuggingFace `Seq2SeqTrainer`.

Repo hỗ trợ 2 cách load dữ liệu:

- Load từ HuggingFace dataset bằng `dataset_name`, ví dụ `nam194/vietnews`.
- Load từ file local trên Kaggle bằng `train_file`, `validation_file`, `test_file`, đặc biệt là `train.parquet` và `valid.parquet`.

## Cấu Trúc Repo

```text
.
├── app/
├── checkpoints/
├── configs/
│   ├── pretrained_vit5_base.yaml
│   └── pretrained_vit5_parquet.yaml
├── notebooks/
├── outputs/
├── results/
├── scripts/
│   ├── infer_example.sh
│   ├── train_kaggle.sh
│   └── train_kaggle_parquet.sh
├── src/
│   ├── dataset_utils.py
│   ├── infer_pretrained.py
│   ├── metrics.py
│   ├── plot_training_loss.py
│   ├── train_pretrained.py
│   └── utils.py
├── .gitignore
├── README.md
└── requirements.txt
```

Không tạo thêm thư mục cha như `vietnamese-text-summarization` ở bên trong repo này. Nếu đang mở sẵn repo bằng VSCode/Codex và đang đứng ở root repo, chạy lệnh trực tiếp tại đây.

## Cài Đặt

Nếu clone từ GitHub:

```bash
git clone https://github.com/dinhhoccode2702/NLP-VietAI-summarization.git
cd NLP-VietAI-summarization
pip install -r requirements.txt
```

Trên Windows, nếu `python` không chạy được, có thể dùng:

```bash
py -3.12 -m pip install -r requirements.txt
```

## Chạy Trên Kaggle

### A. Clone repo

Trong Kaggle Notebook:

```python
!git clone https://github.com/dinhhoccode2702/NLP-VietAI-summarization.git
%cd NLP-VietAI-summarization
```

Sau khi `git clone`, Git tạo thư mục `NLP-VietAI-summarization`, nên cần `%cd` vào thư mục này để thấy `requirements.txt`, `configs/`, `src/`, `scripts/`. Nếu bạn đã mở sẵn repo bằng VSCode/Codex và đang ở root repo thì không cần `cd` thêm.

### B. Cài thư viện

```python
!pip install -q -r requirements.txt
```

Nếu môi trường thiếu `pyarrow`:

```python
!pip install -q pyarrow
```

### C. Upload data

- Không push file Parquet lên GitHub.
- Tải dữ liệu từ Google Drive của đề bài.
- Đổi tên file thành:
  - `train.parquet`
  - `valid.parquet`
- Upload 2 file Parquet thành Kaggle Dataset.
- Trong Kaggle Notebook, bấm **Add Input** để gắn dataset.
- Kiểm tra path:

```python
!find /kaggle/input -maxdepth 3 -type f
```

Path đang dùng trong config:

```text
/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/train.parquet
/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/valid.parquet
```

Repo sẽ dùng `valid.parquet` làm validation, và tự tách một phần nhỏ từ validation để làm test nếu không truyền `test_file`.

### D. Kiểm tra columns

```python
import pandas as pd

train_path = "/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/train.parquet"
df = pd.read_parquet(train_path)

print(df.shape)
print(df.columns)
df.head()
```

Nếu cột văn bản là `original` và cột tóm tắt là `summary`, khi train hãy truyền:

```bash
--document_column original --summary_column summary
```

Nếu để `document_column: null` và `summary_column: null`, code sẽ auto-detect các tên phổ biến như `article`, `content`, `document`, `text`, `body`, `input`, `source` cho source và `summary`, `abstract`, `title`, `headline`, `target` cho summary.

### E. Chạy thử nhỏ

```python
!python -m src.train_pretrained \
  --config configs/pretrained_vit5_parquet.yaml \
  --train_file "/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/train.parquet" \
  --validation_file "/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/valid.parquet" \
  --document_column <source_column> \
  --summary_column <summary_column> \
  --train_subset_size 50 \
  --eval_subset_size 10 \
  --test_subset_size 10 \
  --num_train_epochs 1 \
  --fp16 true
```

### F. Chạy thật

```python
!python -m src.train_pretrained \
  --config configs/pretrained_vit5_parquet.yaml \
  --train_file "/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/train.parquet" \
  --validation_file "/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/valid.parquet" \
  --document_column <source_column> \
  --summary_column <summary_column>
```

Hoặc chạy script đã điền sẵn path Kaggle:

```python
!chmod +x scripts/train_kaggle_parquet.sh
!bash scripts/train_kaggle_parquet.sh
```

### G. Xem kết quả

```python
!cat results/test_metrics.json
```

```python
import pandas as pd
pd.read_csv("results/sample_predictions.csv").head()
```

Sau khi train xong sẽ có:

- `outputs/vit5-summarization-final/`
- `results/test_metrics.json`
- `results/sample_predictions.csv`

### H. Vẽ loss curve

```python
!python -m src.plot_training_loss \
  --trainer_state checkpoints/vit5-summarization/trainer_state.json \
  --output results/loss_curve.png
```

Nếu `trainer_state.json` có log loss, script sẽ tạo `results/loss_curve.png`. Nếu chưa đủ dữ liệu loss, script chỉ in warning.

### I. Inference sau train

```python
!python -m src.infer_pretrained \
  --model_dir outputs/vit5-summarization-final \
  --text "Nhập một văn bản dài tiếng Việt ở đây để mô hình tóm tắt."
```

## Chạy Với HuggingFace Dataset Cũ

Flow cũ vẫn dùng được:

```bash
python -m src.train_pretrained --config configs/pretrained_vit5_base.yaml
```

Chạy nhanh:

```bash
python -m src.train_pretrained \
  --config configs/pretrained_vit5_base.yaml \
  --train_subset_size 50 \
  --eval_subset_size 10 \
  --test_subset_size 10 \
  --num_train_epochs 1
```

## Config Parquet

File chính cho Kaggle Parquet:

```text
configs/pretrained_vit5_parquet.yaml
```

Nội dung quan trọng:

```yaml
dataset_name: null
train_file: "/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/train.parquet"
validation_file: "/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/valid.parquet"
test_file: null

document_column: null
summary_column: null
```

Trong repo này config đã được thay bằng path thật:

```yaml
train_file: "/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/train.parquet"
validation_file: "/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/valid.parquet"
test_file: null
```

Nếu đổi dataset Kaggle khác, sửa path trong YAML hoặc truyền `--train_file` và `--validation_file` bằng CLI.

## Chạy Nhiều Thí Nghiệm Fine-tune

Để phục vụ báo cáo, repo có thêm nhiều cấu hình fine-tune trong:

```text
configs/experiments/
```

Các cấu hình này thay đổi learning rate, batch size, số epoch, độ dài input/output và beam search để so sánh ảnh hưởng đến ROUGE/loss.

Chạy một experiment:

```bash
bash scripts/train_kaggle_one_experiment.sh configs/experiments/vit5_exp02_batch2_stable.yaml
```

Chạy toàn bộ experiment:

```bash
bash scripts/run_kaggle_experiments.sh
```

Gom kết quả thành bảng:

```bash
python -m src.collect_experiment_results \
  --results_root results \
  --output results/experiment_summary.csv
```

Notebook riêng cho phần thí nghiệm:

```text
notebooks/kaggle_experiments.ipynb
```

Tài liệu giải thích ý nghĩa từng cấu hình:

```text
docs/finetune_experiment_plan.md
```

## Kết Quả Và Metric

Repo lưu:

- Checkpoint: `checkpoints/vit5-summarization/`
- Final model: `outputs/vit5-summarization-final/`
- Test metrics: `results/test_metrics.json`
- Sample predictions: `results/sample_predictions.csv`
- Loss curve: `results/loss_curve.png`

Metric gồm:

- `rouge1`
- `rouge2`
- `rougeL`
- `gen_len`

## Lỗi Thường Gặp

Nếu CUDA out of memory:

- Giảm `per_device_train_batch_size` xuống `1`.
- Giảm `max_source_length` xuống `384` hoặc `256`.
- Tăng `gradient_accumulation_steps`.

Nếu không detect được cột:

```bash
python -m src.train_pretrained \
  --config configs/pretrained_vit5_parquet.yaml \
  --document_column <source_column> \
  --summary_column <summary_column>
```

Nếu train quá lâu:

```bash
--train_subset_size 1000 --eval_subset_size 100 --test_subset_size 100
```

## Ghi Chú Cho Báo Cáo

```text
Trong phương pháp sử dụng mô hình pretrained, nhóm lựa chọn VietAI/vit5-base, một mô hình encoder-decoder đã được huấn luyện trước cho tiếng Việt. Mô hình được fine-tune cho bài toán tóm tắt văn bản tự động. Đầu vào của mô hình là văn bản gốc, đầu ra là bản tóm tắt tham chiếu. Quá trình huấn luyện sử dụng Seq2SeqTrainer, tokenization với độ dài tối đa 512 token cho văn bản đầu vào và 128 token cho bản tóm tắt. Chỉ số ROUGE-1, ROUGE-2 và ROUGE-L được sử dụng để đánh giá chất lượng tóm tắt.
```
