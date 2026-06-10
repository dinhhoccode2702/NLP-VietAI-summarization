# Kế Hoạch Thực Nghiệm Fine-tune VietAI/vit5-base

Tài liệu này dùng để giải thích với giảng viên rằng nhóm không chỉ fine-tune một lần, mà có nhiều lần thử nghiệm với các cấu hình khác nhau để đánh giá ảnh hưởng của tham số và lựa chọn mô hình tốt nhất.

## 1. Mục Tiêu

Mục tiêu của các thí nghiệm là đánh giá mô hình pretrained `VietAI/vit5-base` trên bài toán tóm tắt văn bản tiếng Việt. Nhóm thay đổi có kiểm soát các yếu tố:

- số lượng mẫu train
- batch size hiệu dụng
- learning rate
- số epoch
- độ dài văn bản đầu vào
- độ dài summary đầu ra
- số beam khi sinh tóm tắt

Các kết quả được so sánh bằng:

- `test_loss`
- `test_rouge1`
- `test_rouge2`
- `test_rougeL`
- `test_gen_len`
- quan sát thủ công `sample_predictions.csv`

Trong đó, `ROUGE-L` được ưu tiên khi chọn mô hình vì nó phản ánh mức độ giống nhau về thứ tự và cấu trúc giữa bản tóm tắt sinh ra và bản tóm tắt tham chiếu.

## 2. Các Cấu Hình Thí Nghiệm

### Experiment 01: Baseline 10k

File config:

```text
configs/experiments/vit5_exp01_baseline_10k.yaml
```

Ý tưởng:

Đây là cấu hình cơ sở. Mô hình dùng 10,000 mẫu train, learning rate `3e-5`, batch size `1`, gradient accumulation `8`, và train trong `3 epoch`.

Ý nghĩa:

Cấu hình này dùng để làm mốc so sánh. Các cải tiến phía sau sẽ được so với baseline này.

Điểm cần quan sát:

- ROUGE có đủ tốt không
- loss có giảm đều không
- summary sinh ra có bị dài, lặp, hoặc lệch ý không

### Experiment 02: Batch 2 Stable

File config:

```text
configs/experiments/vit5_exp02_batch2_stable.yaml
```

Thay đổi so với baseline:

```text
per_device_train_batch_size: 1 -> 2
learning_rate: 3e-5 -> 2e-5
```

Ý nghĩa:

Batch size lớn hơn giúp gradient ổn định hơn. Learning rate nhỏ hơn giúp fine-tune an toàn hơn, hạn chế làm thay đổi quá mạnh các trọng số pretrained.

Kỳ vọng:

Cấu hình này có thể cho summary ổn định hơn, ít bị nhiễu hơn. Tuy nhiên, nếu batch lớn làm số bước cập nhật ít hơn, mô hình có thể học chậm hơn một chút.

### Experiment 03: Full Data 4 Epoch

File config:

```text
configs/experiments/vit5_exp03_full_4epoch.yaml
```

Thay đổi:

```text
train_subset_size: 0
eval_subset_size: 0
test_subset_size: 0
num_train_epochs: 4
```

Trong code hiện tại, subset size bằng `0` nghĩa là dùng toàn bộ split.

Ý nghĩa:

Cấu hình này kiểm tra xem việc dùng toàn bộ dữ liệu và train lâu hơn có giúp mô hình học tốt hơn không.

Điểm cần chú ý:

Nếu train loss tiếp tục giảm nhưng eval loss hoặc ROUGE không cải thiện, có thể mô hình bắt đầu overfit.

### Experiment 04: Shorter Source

File config:

```text
configs/experiments/vit5_exp04_shorter_source.yaml
```

Thay đổi:

```text
max_source_length: 512 -> 384
per_device_train_batch_size: 2
learning_rate: 2e-5
```

Ý nghĩa:

Giảm độ dài input giúp tiết kiệm VRAM và tăng tốc train. Với nhiều bài báo, ý chính thường nằm ở phần đầu, nên cắt ở 384 token đôi khi vẫn giữ đủ thông tin quan trọng và giảm nhiễu từ phần sau.

Rủi ro:

Nếu ý chính nằm ở cuối văn bản, mô hình có thể mất thông tin và ROUGE giảm.

### Experiment 05: Longer Summary + Beam 5

File config:

```text
configs/experiments/vit5_exp05_longer_summary_beam5.yaml
```

Thay đổi:

```text
max_target_length: 128 -> 160
num_beams: 4 -> 5
learning_rate: 2e-5
```

Ý nghĩa:

Tăng `max_target_length` cho phép mô hình sinh bản tóm tắt dài hơn. Tăng `num_beams` giúp mô hình thử nhiều hướng sinh văn bản hơn trước khi chọn kết quả cuối.

Rủi ro:

Summary có thể dài hơn cần thiết, làm `gen_len` tăng và ROUGE giảm nếu bản tham chiếu ngắn.

## 3. Cách Chạy Trên Kaggle

Chạy một experiment:

```bash
bash scripts/train_kaggle_one_experiment.sh configs/experiments/vit5_exp02_batch2_stable.yaml
```

Chạy toàn bộ experiment:

```bash
bash scripts/run_kaggle_experiments.sh
```

Lưu ý: chạy toàn bộ có thể mất nhiều thời gian. Nếu thời gian Kaggle hạn chế, nên chạy tối thiểu 3 bản:

```text
exp01_baseline_10k
exp02_batch2_stable
exp04_shorter_source
```

Sau khi chạy nhiều experiment, gom kết quả:

```bash
python -m src.collect_experiment_results \
  --results_root results \
  --output results/experiment_summary.csv
```

## 4. Bảng So Sánh Đưa Vào Báo Cáo

| Experiment | Thay đổi chính | test_loss | ROUGE-1 | ROUGE-2 | ROUGE-L | gen_len | Nhận xét |
|---|---|---:|---:|---:|---:|---:|---|
| Exp01 | Baseline 10k, lr 3e-5, batch 1 | ... | ... | ... | ... | ... | Mốc so sánh |
| Exp02 | Batch 2, lr 2e-5 | ... | ... | ... | ... | ... | Kiểm tra batch ổn định |
| Exp03 | Full data, 4 epoch | ... | ... | ... | ... | ... | Kiểm tra thêm data/epoch |
| Exp04 | Source 384 | ... | ... | ... | ... | ... | Kiểm tra giảm input length |
| Exp05 | Target 160, beam 5 | ... | ... | ... | ... | ... | Kiểm tra decoding dài hơn |

## 5. Cách Giải Thích Với Giảng Viên

Nhóm không chỉ fine-tune một cấu hình duy nhất mà tiến hành nhiều thí nghiệm có kiểm soát. Mỗi thí nghiệm thay đổi một hoặc một nhóm tham số để đánh giá ảnh hưởng đến chất lượng tóm tắt.

Nếu một cấu hình có loss thấp hơn nhưng ROUGE thấp hơn, nhóm không chọn cấu hình đó làm tốt nhất vì mục tiêu cuối cùng của bài toán là sinh bản tóm tắt tốt, không chỉ giảm loss. Do đó, nhóm ưu tiên ROUGE-L và quan sát thủ công các summary sinh ra.

Nếu cấu hình dùng nhiều dữ liệu hơn nhưng kết quả không tăng, có thể do dữ liệu nhiễu, overfitting hoặc summary sinh ra không khớp với cách diễn đạt của reference. Điều này cho thấy việc tăng dữ liệu hoặc tăng epoch không luôn đảm bảo mô hình tốt hơn.

## 6. Kết Luận Nên Viết

Thông qua các thí nghiệm, nhóm nhận thấy chất lượng mô hình phụ thuộc mạnh vào cấu hình fine-tune. Các yếu tố như learning rate, batch size hiệu dụng, số epoch, độ dài input và chiến lược sinh summary đều ảnh hưởng đến kết quả ROUGE.

Cấu hình tốt nhất được lựa chọn dựa trên ROUGE-L, test loss và kiểm tra thủ công file `sample_predictions.csv`. Điều này giúp đảm bảo mô hình không chỉ có chỉ số tốt mà còn sinh ra bản tóm tắt hợp lý về mặt nội dung.
