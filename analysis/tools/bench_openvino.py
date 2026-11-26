"""Benchmark the XLM-R sentiment model with OpenVINO on CPU and the integrated GPU (run in ../.venv).

Usage: python tools/bench_openvino.py <texts.parquet> <reference_fp32.npy> <device> [precision]
"""
import sys
import time
from pathlib import Path

import numpy as np
import openvino as ov
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
BATCH, LEN = 16, 128


def load_compiled(device: str, precision: str | None, cache: Path):
    core = ov.Core()
    xml = cache / "xlmr_sentiment.xml"
    if not xml.exists():
        tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
        ex = tok(["example"] * BATCH, padding="max_length", max_length=LEN, return_tensors="pt")
        ovm = ov.convert_model(model, example_input={"input_ids": ex["input_ids"], "attention_mask": ex["attention_mask"]})
        ovm.reshape({"input_ids": [BATCH, LEN], "attention_mask": [BATCH, LEN]})
        ov.save_model(ovm, xml)  # weights stored in fp16 by default; inference precision set below
    cfg = {"INFERENCE_PRECISION_HINT": precision} if precision else {}
    cfg["PERFORMANCE_HINT"] = "THROUGHPUT"
    return core.compile_model(core.read_model(xml), device, cfg)


def main():
    path, ref, device = sys.argv[1], sys.argv[2], sys.argv[3]
    precision = sys.argv[4] if len(sys.argv) > 4 else None
    cache = Path("outputs_v3/cache/openvino")
    cache.mkdir(parents=True, exist_ok=True)
    texts = pd.read_parquet(path)["text"].tolist()
    tok = AutoTokenizer.from_pretrained(MODEL)
    t0 = time.time()
    compiled = load_compiled(device, precision, cache)
    print(f"compile {time.time() - t0:.0f}s")
    order = np.argsort([len(t) for t in texts])
    probs = np.zeros((len(texts), 3))
    queue = ov.AsyncInferQueue(compiled)
    results = {}
    queue.set_callback(lambda req, idx: results.__setitem__(idx, req.get_output_tensor(0).data.copy()))
    batches = [order[s:s + BATCH] for s in range(0, len(texts), BATCH)]
    t0 = time.time()
    for b, idx in enumerate(batches):
        enc = tok([texts[i] for i in idx], truncation=True, max_length=LEN, padding="max_length", return_tensors="np")
        ids, mask = enc["input_ids"], enc["attention_mask"]
        if len(idx) < BATCH:  # pad the last batch to the static shape
            pad = BATCH - len(idx)
            ids = np.vstack([ids, np.ones((pad, LEN), ids.dtype)])
            mask = np.vstack([mask, np.zeros((pad, LEN), mask.dtype)])
        queue.start_async({"input_ids": ids, "attention_mask": mask}, b)
    queue.wait_all()
    el = time.time() - t0
    for b, idx in enumerate(batches):
        logits = torch.tensor(results[b][: len(idx)])
        probs[idx] = torch.softmax(logits, dim=-1).numpy()
    refp = np.load(ref)
    pa, pb = refp[:, 2] - refp[:, 0], probs[:, 2] - probs[:, 0]
    print(f"{device} {precision or 'default'}: {len(texts) / el:.2f} docs/s | label agreement with torch fp32 "
          f"{(probs.argmax(1) == refp.argmax(1)).mean():.3f} | polarity r {np.corrcoef(pa, pb)[0, 1]:.4f} | "
          f"mean abs diff {np.abs(pa - pb).mean():.4f}")


if __name__ == "__main__":
    main()
