# README - Kaggle Robust Experiments

File notebook:

```text
notebooks/kaggle_robust_experiments.ipynb
```

## 1. Mục tiêu

Notebook này dùng để fine-tune nhiều lần với các cấu hình khác nhau, sau đó tạo bảng so sánh cho báo cáo.

Yêu cầu của giảng viên không chỉ là chạy một mô hình pretrained, mà còn cần chứng minh nhóm đã thử nghiệm và cải tiến phương pháp. Vì vậy notebook này tạo nhiều lần train có kiểm soát.

## 2. Danh sách experiment

| Experiment | Config | Ý tưởng chính |
|---|---|---|
| `robust00` | `configs/robust/vit5_robust00_baseline_full.yaml` | Mốc so sánh: full data, chưa thêm regularization mới. |
| `robust01` | `configs/robust/vit5_robust01_label_smoothing.yaml` | Thêm label smoothing, warmup, early stopping. |
| `robust02` | `configs/robust/vit5_robust02_conservative_lr.yaml` | Learning rate nhỏ hơn để cập nhật trọng số chậm và an toàn hơn. |
| `robust03` | `configs/robust/vit5_robust03_short_source_regularized.yaml` | Giảm `max_source_length` xuống 384 để kiểm tra ảnh hưởng độ dài input và tiết kiệm VRAM. |
| `robust04` | `configs/robust/vit5_robust04_decoding_control.yaml` | Điều chỉnh sinh summary: ngắn hơn, beam lớn hơn, hạn chế lặp cụm từ dài hơn. |

## 3. Cách chạy trên Kaggle

Mở:

```text
notebooks/kaggle_robust_experiments.ipynb
```

Chạy các cell:

1. Lấy code vào Kaggle.
2. Cài thư viện.
3. Kiểm tra GPU và data.
4. Chọn một config trong `EXPERIMENT_CONFIG`.
5. Chạy train.
6. Gom kết quả bằng `collect_experiment_results`.

Chạy một experiment bằng notebook hoặc terminal:

```bash
bash scripts/train_kaggle_robust_one.sh configs/robust/vit5_robust01_label_smoothing.yaml
```

Chạy tất cả experiment:

```bash
bash scripts/run_kaggle_robust_experiments.sh
```

Chạy tất cả sẽ tốn nhiều GPU time. Nếu thời gian ít, nên chạy tối thiểu 3 bản:

```text
robust00_baseline_full
robust01_label_smoothing
robust02_conservative_lr
```

Nếu còn thời gian, chạy thêm:

```text
robust03_short_source_regularized
robust04_decoding_control
```

## 4. Bảng kết quả

Sau khi train, chạy:

```bash
python -m src.collect_experiment_results \
  --results_root results \
  --output results/robust_experiment_summary.csv
```

File sinh ra:

```text
results/robust_experiment_summary.csv
```

Bảng nên đưa vào báo cáo:

| Experiment | test_loss | ROUGE-1 | ROUGE-2 | ROUGE-L | gen_len | Nhận xét |
|---|---:|---:|---:|---:|---:|---|
| robust00 | ... | ... | ... | ... | ... | Baseline full data |
| robust01 | ... | ... | ... | ... | ... | Regularization |
| robust02 | ... | ... | ... | ... | ... | Conservative learning rate |
| robust03 | ... | ... | ... | ... | ... | Shorter source |
| robust04 | ... | ... | ... | ... | ... | Decoding control |

## 5. Ý nghĩa từng chỉ số

`test_loss`:

Model dự đoán summary tham chiếu tốt đến đâu theo hàm mất mát. Loss thấp thường tốt, nhưng không đủ để chọn model vì loss đo theo token, không trực tiếp đo chất lượng tóm tắt.

`ROUGE-1`:

Đo độ trùng từ đơn giữa summary sinh ra và summary tham chiếu. Cao nghĩa là model bắt được nhiều từ khóa quan trọng.

`ROUGE-2`:

Đo độ trùng cụm 2 từ liên tiếp. Chỉ số này khó hơn ROUGE-1, phản ánh model có giữ được cụm ý đúng hay không.

`ROUGE-L`:

Đo chuỗi con chung dài nhất, phản ánh sự giống nhau về trình tự ý. Đây là chỉ số nên ưu tiên khi chọn model tóm tắt.

`gen_len`:

Độ dài trung bình của summary sinh ra. Nếu quá dài, model có thể đang diễn giải lan man. Nếu quá ngắn, model có thể bỏ sót ý.

## 6. Cách diễn giải nếu kết quả bị ngược

Trường hợp hay gặp:

```text
Model A có loss thấp hơn nhưng ROUGE thấp hơn model B.
```

Cách giải thích:

```text
Loss đo khả năng dự đoán token theo summary tham chiếu, còn ROUGE đo mức độ giống giữa bản tóm tắt sinh ra và bản tham chiếu sau khi generate. Trong bài tóm tắt, một model có thể học rất tốt pattern của train nhưng khi sinh ra lại dài, lệch ý hoặc khác cách diễn đạt, làm ROUGE giảm. Vì vậy nhóm không chọn model chỉ theo loss mà ưu tiên ROUGE-L và kiểm tra sample prediction.
```

Trường hợp:

```text
Train nhiều epoch hơn nhưng kết quả thấp hơn.
```

Cách giải thích:

```text
Train lâu hơn không chắc tốt hơn. Khi dữ liệu có một kiểu summary lặp lại, model có thể overfit vào kiểu đó. Nếu validation/test khác một chút, chất lượng giảm. Vì vậy nhóm thêm early stopping và label smoothing.
```

## 7. Cải tiến đưa vào báo cáo

Có thể viết:

```text
Bên cạnh fine-tune cơ bản với VietAI/vit5-base, nhóm thực hiện thêm các cải tiến nhằm giảm overfitting và tăng khả năng khái quát cho bộ test ẩn. Cụ thể, nhóm thử label smoothing để giảm sự quá tự tin vào một cách diễn đạt duy nhất, warmup learning rate để ổn định giai đoạn đầu fine-tune, early stopping để tránh train quá lâu khi validation không cải thiện, gradient clipping để tránh cập nhật trọng số bất thường, và điều chỉnh decoding để hạn chế lặp cụm từ khi sinh summary. Các cấu hình được so sánh bằng ROUGE-1, ROUGE-2, ROUGE-L, test loss, gen_len và quan sát thủ công các bản tóm tắt mẫu.
```

## 8. Khi nào cần thêm model hoặc data

Nếu muốn báo cáo mạnh hơn nữa, có thể thêm một pretrained model thứ hai để so sánh với `VietAI/vit5-base`. Tuy nhiên việc này tốn GPU và cần kiểm tra model có hỗ trợ tiếng Việt tốt hay không.

Ưu tiên hiện tại:

1. Chạy đủ `robust00`, `robust01`, `robust02`.
2. Chọn model theo ROUGE-L và sample prediction.
3. Nếu còn GPU time, chạy thêm `robust03`, `robust04`.
4. Nếu thầy yêu cầu so sánh model, lúc đó mới thêm model thứ hai.

Nếu Kaggle không có Internet, cần upload sẵn:

```text
repo code
VietAI/vit5-base model folder
train.parquet
valid.parquet
```
