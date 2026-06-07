from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.infer_pretrained import summarize


@st.cache_resource
def load_model(model_dir: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device)
    return tokenizer, model, device


def main() -> None:
    st.set_page_config(page_title="Tóm tắt văn bản tiếng Việt", layout="wide")
    st.title("Hệ thống tóm tắt văn bản tiếng Việt")

    with st.sidebar:
        model_dir = st.text_input("Thư mục model", "outputs/vit5-summarization-final")
        max_source_length = st.number_input("Độ dài nguồn tối đa", 128, 2048, 512, 64)
        max_target_length = st.number_input("Độ dài tóm tắt tối đa", 32, 512, 128, 16)
        min_target_length = st.number_input("Độ dài tóm tắt tối thiểu", 1, 256, 20, 1)
        num_beams = st.slider("Số beam", 1, 8, 4)

    text = st.text_area("Văn bản", height=320)
    summarize_clicked = st.button("Tóm tắt", type="primary")

    if summarize_clicked:
        if not text.strip():
            st.warning("Vui lòng nhập văn bản cần tóm tắt.")
            return

        try:
            tokenizer, model, device = load_model(model_dir)
            summary = summarize(
                text=text,
                tokenizer=tokenizer,
                model=model,
                device=device,
                max_source_length=int(max_source_length),
                max_target_length=int(max_target_length),
                min_target_length=int(min_target_length),
                num_beams=int(num_beams),
            )
            st.subheader("Bản tóm tắt")
            st.write(summary)
        except Exception as error:
            st.error(f"Không thể sinh tóm tắt: {error}")


if __name__ == "__main__":
    main()
