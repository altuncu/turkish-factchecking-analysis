"""Benchmark CPU options for the XLM-R sentiment model (run in ../.venv).

Usage: python tools/bench_sentiment.py <texts.parquet> <mode> [threads] [n]
mode: fp32 | int8
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"


def main():
    path, mode = sys.argv[1], sys.argv[2]
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    torch.set_num_threads(threads)
    texts = pd.read_parquet(path)["text"].tolist()[:n]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    if mode == "int8":
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    # length-sorted batching reduces padding
    order = np.argsort([len(t) for t in texts])
    probs = np.zeros((len(texts), 3))
    with torch.inference_mode():
        model(**tok(texts[:4], truncation=True, max_length=128, padding=True, return_tensors="pt"))  # warm-up
        t0 = time.time()
        for s in range(0, len(texts), 16):
            idx = order[s:s + 16]
            enc = tok([texts[i] for i in idx], truncation=True, max_length=128, padding=True, return_tensors="pt")
            probs[idx] = torch.softmax(model(**enc).logits, dim=-1).numpy()
        el = time.time() - t0
    np.save(f"{path}.{mode}.{threads}.npy", probs)
    print(f"{mode} threads={threads}: {len(texts) / el:.2f} docs/s")


if __name__ == "__main__":
    main()
