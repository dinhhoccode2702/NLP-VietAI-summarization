# NLP-VietAI-summarization

Repo này dùng để fine-tune mô hình `VietAI/vit5-base` cho bài toán tóm tắt văn bản tiếng Việt. Bản hiện tại được làm gọn để chạy 2 cấu hình cuối trên Kaggle với toàn bộ dữ liệu train, validation và test của giáo viên.

## Cấu Trúc Chính

```text
.
├── configs/final/
│   ├── vit5_final_a_regularized.yaml
│   └── vit5_final_b_long_context.yaml
├── notebooks/
│   ├── final_a_regularized_full_data.ipynb
│   └── final_b_long_context_full_data.ipynb
├── src/
│   ├── dataset_utils.py
│   ├── infer_pretrained.py
│   ├── metrics.py
│   ├── plot_training_loss.py
│   ├── train_pretrained.py
│   └── utils.py
├── requirements.txt
└── requirements-kaggle.txt
```

Không đưa file dữ liệu, checkpoint, model đã train hoặc kết quả chạy lên GitHub. Các thư mục `checkpoints/`, `outputs/`, `results/` chỉ được sinh ra sau khi chạy notebook.

## Dữ Liệu Kaggle

Notebook đang mặc định dùng các path:

```text
/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/train.parquet
/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/valid.parquet
/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/test.parquet
```

Nếu file test của giáo viên nằm ở folder khác, sửa biến `TEST_FILE` trong cell đầu tiên của notebook. Notebook cũng tự tìm file dạng `test*.parquet` trong `/kaggle/input` nếu path mặc định không tồn tại.

Tên cột mặc định:

```text
document_column: article
summary_column: summary
```

Nếu dữ liệu dùng tên cột khác, sửa `DOCUMENT_COLUMN` và `SUMMARY_COLUMN` trong cell đầu tiên.

## Cách Chạy

Trên Kaggle:

1. Bật GPU, ưu tiên `T4 x2` hoặc `T4`.
2. Add Input dataset chứa `train.parquet`, `valid.parquet`, `test.parquet`.
3. Upload một trong hai notebook trong thư mục `notebooks/`.
4. Chạy `Run All` hoặc `Save Version`.

Không chạy `pip install -U torch` trên Kaggle. Notebook dùng `requirements-kaggle.txt` để tránh thay PyTorch có sẵn của Kaggle.

## Hai Bản Fine-tune Cuối

| Bản | Notebook | Config | Ý tưởng cải tiến |
|---|---|---|---|
| Final A | `notebooks/final_a_regularized_full_data.ipynb` | `configs/final/vit5_final_a_regularized.yaml` | Fine-tune ổn định bằng label smoothing, warmup, early stopping và giảm lặp khi sinh summary. |
| Final B | `notebooks/final_b_long_context_full_data.ipynb` | `configs/final/vit5_final_b_long_context.yaml` | Tăng độ dài input lên 768 token, tăng output lên 160 token, beam search lớn hơn và chống lặp n-gram mạnh hơn. |

## So Sánh Hai Bản

### Final A: Regularized Fine-tuning

Các tham số chính:

```yaml
max_source_length: 512
max_target_length: 128
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 2e-5
num_train_epochs: 5
label_smoothing_factor: 0.1
warmup_ratio: 0.06
early_stopping_patience: 2
num_beams: 4
no_repeat_ngram_size: 3
```

Ý nghĩa:

- `label_smoothing_factor: 0.1` làm mô hình bớt quá tự tin vào một token duy nhất, giúp giảm học vẹt.
- `warmup_ratio: 0.06` tăng learning rate từ từ ở đầu quá trình train, giúp fine-tune ổn định hơn.
- `early_stopping_patience: 2` dừng sớm nếu ROUGE-L validation không cải thiện sau 2 lần đánh giá.
- `no_repeat_ngram_size: 3` hạn chế việc mô hình lặp lại cụm 3 từ.

Bản này thường là lựa chọn an toàn nếu test của giáo viên gần giống phân phối train/valid.

### Final B: Long Context + Decoding Control

Các tham số chính:

```yaml
max_source_length: 768
max_target_length: 160
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
learning_rate: 1.5e-5
num_train_epochs: 4
label_smoothing_factor: 0.05
warmup_ratio: 0.08
num_beams: 5
no_repeat_ngram_size: 4
length_penalty: 0.9
repetition_penalty: 1.08
```

Ý nghĩa:

- `max_source_length: 768` cho phép mô hình đọc nhiều nội dung đầu vào hơn, hữu ích khi bài test có văn bản dài.
- `max_target_length: 160` cho phép sinh summary dài hơn khi văn bản có nhiều ý chính.
- `num_beams: 5` tìm kiếm nhiều phương án sinh hơn so với beam 4.
- `no_repeat_ngram_size: 4` và `repetition_penalty: 1.08` hạn chế lặp câu/cụm từ.
- `learning_rate: 1.5e-5` thấp hơn để tránh làm lệch mạnh trọng số pretrained khi input dài hơn.

Bản này phù hợp nếu test của giáo viên có bài dài, nhiều chi tiết, hoặc summary chuẩn dài hơn.

## Dùng Toàn Bộ Dữ Liệu

Trong cả 2 config:

```yaml
train_subset_size: 0
eval_subset_size: 0
test_subset_size: 0
```

Quy ước trong code:

- `0` nghĩa là không lấy mẫu nhỏ.
- Train dùng toàn bộ `train.parquet`.
- Validation dùng toàn bộ `valid.parquet`.
- Test dùng toàn bộ `test.parquet` của giáo viên.

File test được giữ nguyên thứ tự khi đánh giá để dễ đối chiếu với dữ liệu gốc.

## Kết Quả Sinh Ra

Sau khi chạy Final A:

```text
checkpoints/final_a_regularized/
outputs/final_a_regularized/
results/final_a_regularized/test_metrics.json
results/final_a_regularized/sample_predictions.csv
results/final_a_regularized/loss_curve.png
results/final_a_regularized/training_config.json
```

Sau khi chạy Final B:

```text
checkpoints/final_b_long_context/
outputs/final_b_long_context/
results/final_b_long_context/test_metrics.json
results/final_b_long_context/sample_predictions.csv
results/final_b_long_context/loss_curve.png
results/final_b_long_context/training_config.json
```

## Cách Đánh Giá

Chỉ số chính:

- `test_rouge1`: mức trùng unigram giữa summary sinh ra và summary chuẩn.
- `test_rouge2`: mức trùng bigram, phản ánh tốt hơn về cụm từ và mạch diễn đạt.
- `test_rougeL`: đo chuỗi con chung dài nhất, thường dùng làm chỉ số tổng quát để chọn bản tốt.
- `test_loss`: loss trên tập test, càng thấp càng tốt nhưng nên xem cùng ROUGE.
- `test_gen_len`: độ dài trung bình của summary sinh ra.

Cách chọn model:

1. Ưu tiên bản có `test_rougeL` cao hơn.
2. Nếu ROUGE-L gần bằng nhau, xem `test_rouge2`.
3. Nếu ROUGE gần bằng nhau, đọc `sample_predictions.csv` để kiểm tra summary có ngắn gọn, đúng ý, ít lặp không.
4. Nếu Final B dài dòng hơn nhưng ROUGE cao hơn nhẹ, cân nhắc yêu cầu đề bài: tóm tắt nên đủ ý nhưng không lan man.

Mẫu bảng báo cáo sau khi chạy:

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Test loss | Nhận xét |
|---|---:|---:|---:|---:|---|
| Final A - Regularized | điền từ `results/final_a_regularized/test_metrics.json` | điền | điền | điền | Ổn định, ít lặp, summary gọn hơn. |
| Final B - Long Context | điền từ `results/final_b_long_context/test_metrics.json` | điền | điền | điền | Đọc văn bản dài tốt hơn, có thể sinh dài hơn. |

## Nội Dung Giải Thích Trong Báo Cáo

Nhóm sử dụng mô hình `VietAI/vit5-base`, một mô hình encoder-decoder đã được pretrained cho tiếng Việt. Quá trình fine-tune biến bài toán tóm tắt thành bài toán sinh chuỗi: đầu vào là văn bản gốc, đầu ra là bản tóm tắt chuẩn.

Nhóm thử hai hướng cải tiến. Hướng thứ nhất tập trung vào ổn định huấn luyện bằng label smoothing, warmup và early stopping để giảm overfitting. Hướng thứ hai tập trung vào khả năng xử lý văn bản dài và kiểm soát quá trình sinh bằng cách tăng độ dài input, tăng beam search và thêm ràng buộc chống lặp. Hai hướng này được so sánh trên cùng tập test của giáo viên bằng ROUGE-1, ROUGE-2, ROUGE-L, test loss và quan sát trực tiếp các sample prediction.
