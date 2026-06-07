#!/bin/bash

python -m src.infer_pretrained \
  --model_dir outputs/vit5-summarization-final \
  --text "Trí tuệ nhân tạo đang được ứng dụng rộng rãi trong nhiều lĩnh vực như giáo dục, y tế, tài chính và giao thông. Trong giáo dục, AI có thể hỗ trợ cá nhân hóa lộ trình học tập cho từng sinh viên. Trong y tế, AI giúp phân tích ảnh y khoa và hỗ trợ bác sĩ đưa ra chẩn đoán. Tuy nhiên, việc triển khai AI cũng đặt ra nhiều thách thức liên quan đến quyền riêng tư dữ liệu, độ tin cậy của mô hình và trách nhiệm khi hệ thống đưa ra quyết định sai."
