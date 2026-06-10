# README - Kaggle Robust Single Run

File notebook:

```text
notebooks/kaggle_robust_single_run.ipynb
```

## 1. Mục tiêu

Notebook này dùng để chạy một bản fine-tune chính, ưu tiên độ ổn định khi bộ test ẩn có thể không giống hoàn toàn với kiểu tóm tắt trong tập train.

Dataset của bài đang nằm local trên Kaggle:

```text
/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/train.parquet
/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/valid.parquet
```

Do dataset không có sẵn trên mạng, code không phụ thuộc vào HuggingFace dataset nữa. Repo đọc trực tiếp file Parquet bằng `train_file` và `validation_file`.

## 2. Config chính

Notebook mặc định chạy:

```text
configs/robust/vit5_robust01_label_smoothing.yaml
```

Đây là bản khuyến nghị đầu tiên vì nó dùng full data và thêm các kỹ thuật giảm overfit:

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `label_smoothing_factor` | `0.1` | Không bắt model quá tự tin vào đúng một cách viết summary trong train. |
| `warmup_ratio` | `0.06` | Tăng learning rate từ từ ở đầu quá trình train, giúp fine-tune ổn định hơn. |
| `early_stopping_patience` | `2` | Nếu validation ROUGE-L không cải thiện sau 2 lần eval thì dừng, tránh train quá lâu dẫn đến học vẹt. |
| `max_grad_norm` | `1.0` | Chặn gradient quá lớn, giúp cập nhật trọng số ổn định hơn. |
| `weight_decay` | `0.01` | Giảm xu hướng trọng số phình quá lớn, cũng là một dạng regularization. |
| `no_repeat_ngram_size` | `3` | Khi sinh summary, hạn chế lặp cụm 3 từ. |

## 3. Cần chuẩn bị gì

Cần một trong hai cách để Kaggle có code:

1. Bật Internet trong Kaggle để notebook clone GitHub.
2. Nếu không bật Internet, upload repo này thành Kaggle Dataset. Notebook sẽ tự tìm `src/train_pretrained.py` trong `/kaggle/input` rồi copy repo sang `/kaggle/working`.

Cần model pretrained:

```text
VietAI/vit5-base
```

Nếu Kaggle có Internet, model sẽ được tải tự động từ HuggingFace khi chạy:

```python
AutoTokenizer.from_pretrained("VietAI/vit5-base")
AutoModelForSeq2SeqLM.from_pretrained("VietAI/vit5-base")
```

Nếu Kaggle không có Internet, cần upload sẵn folder model `VietAI/vit5-base` đã cache vào Kaggle Dataset rồi đổi `model_name` trong config sang path local của folder đó.

## 4. Cách chạy

Mở notebook và chạy lần lượt:

1. Lấy code vào Kaggle.
2. Cài thư viện.
3. Kiểm tra GPU và data.
4. Chạy thử nhỏ 50 mẫu.
5. Chạy full robust model.
6. Xem metric, loss curve, sample prediction.
7. Test inference bằng một đoạn text dài.

Nếu bị hết VRAM, sửa config hoặc truyền CLI:

```bash
--per_device_train_batch_size 1
--max_source_length 384
```

## 5. Kết quả lưu ở đâu

Với config `robust01`, kết quả nằm ở:

```text
checkpoints/robust01_label_smoothing/
outputs/robust01_label_smoothing/
results/robust01_label_smoothing/
```

Các file quan trọng:

```text
results/robust01_label_smoothing/test_metrics.json
results/robust01_label_smoothing/sample_predictions.csv
results/robust01_label_smoothing/loss_curve.png
outputs/robust01_label_smoothing/
```

Folder `outputs/robust01_label_smoothing/` là model sau fine-tune, dùng để inference.

## 6. Cải tiến của lần fine-tune này là gì

So với fine-tune cơ bản, lần này thêm nhóm kỹ thuật regularization:

- `label_smoothing`: giảm việc model học quá cứng đúng một câu summary mẫu.
- `warmup`: tránh cập nhật trọng số quá mạnh ngay từ đầu.
- `early stopping`: dừng khi validation không còn tốt hơn.
- `gradient clipping`: tránh bước cập nhật bất thường.
- `weight decay`: hạn chế model bám quá sát train.
- `no_repeat_ngram_size`: giảm lỗi sinh summary bị lặp.

Ý nghĩa trong báo cáo:

```text
Vì bộ test ẩn có thể khác phân phối với train, nhóm không chỉ tối ưu loss trên train mà bổ sung regularization để mô hình khái quát tốt hơn. Mô hình cuối cùng được chọn dựa trên ROUGE-L, test loss, độ dài sinh ra và kiểm tra thủ công các summary mẫu.
```

## 7. Câu trả lời khi thầy hỏi

Nếu thầy hỏi: "Tại sao không train thật lâu cho loss thấp nhất?"

Trả lời:

```text
Loss thấp trên train không chắc làm summary tốt hơn trên test. Nếu train quá lâu, mô hình có thể học thuộc kiểu viết summary của tập train. Vì vậy nhóm dùng early stopping và chọn theo ROUGE-L trên validation/test tách ra, kết hợp đọc sample_predictions.csv.
```

Nếu thầy hỏi: "Label smoothing giúp gì?"

Trả lời:

```text
Trong bài tóm tắt, cùng một nội dung có thể có nhiều cách diễn đạt đúng. Label smoothing làm model bớt quá tự tin vào đúng một token duy nhất trong summary tham chiếu, từ đó giảm overfit vào cách viết cụ thể của train.
```

Nếu thầy hỏi: "Bản robust có chắc tốt hơn baseline không?"

Trả lời:

```text
Không khẳng định trước. Nhóm chạy baseline và bản robust để so sánh bằng số liệu. Nếu hidden test giống train, baseline có thể rất cao. Nếu hidden test lệch kiểu, bản regularized thường an toàn hơn vì ít học vẹt hơn.
```
