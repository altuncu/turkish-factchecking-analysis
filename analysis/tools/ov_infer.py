"""Transformer inference with OpenVINO on the integrated Intel GPU (run in ../.venv).

The Hugging Face model is converted once to OpenVINO IR with a static input shape and run in fp32 on the GPU,
which reproduces the PyTorch fp32 outputs (benchmarked with tools/bench_openvino.py) at about five times the CPU
throughput. Results are written in chunks (<output>.parts/), so an interrupted run resumes where it stopped.

    python tools/ov_infer.py sentiment <in.parquet> <out.parquet>   # columns: id, text -> p_negative, p_neutral, p_positive
    python tools/ov_infer.py ner-en    <in.parquet> <out.parquet>   # columns: id, text -> id, label, word, score
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import openvino as ov
import pandas as pd
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

TASKS = {
    "sentiment": {"model": "cardiffnlp/twitter-xlm-roberta-base-sentiment", "batch": 16, "len": 128, "cls": AutoModelForSequenceClassification},
    "ner-en": {"model": "dslim/bert-base-NER", "batch": 32, "len": 64, "cls": AutoModelForTokenClassification},
}
CACHE = Path("outputs_v3/cache/openvino")


def compile_model(task: str, device: str = "GPU"):
    cfg = TASKS[task]
    CACHE.mkdir(parents=True, exist_ok=True)
    xml = CACHE / f"{task}_{cfg['batch']}x{cfg['len']}.xml"
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if not xml.exists():
        import torch

        model = cfg["cls"].from_pretrained(cfg["model"]).eval()
        ex = tok(["example"] * cfg["batch"], padding="max_length", max_length=cfg["len"], return_tensors="pt")
        inputs = {k: ex[k] for k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            ovm = ov.convert_model(model, example_input=inputs)
        ovm.reshape({k: [cfg["batch"], cfg["len"]] for k in inputs})
        ov.save_model(ovm, xml)
    core = ov.Core()
    compiled = core.compile_model(core.read_model(xml), device,
                                  {"INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": "THROUGHPUT"})
    return compiled, tok, cfg


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def run_batches(compiled, tok, cfg, texts: list[str], offsets: bool = False):
    """Yield (batch indices, logits, offset mappings) in input order, using an asynchronous inference queue."""
    B, L = cfg["batch"], cfg["len"]
    order = np.argsort([len(t) for t in texts])
    batches = [order[s:s + B] for s in range(0, len(texts), B)]
    queue = ov.AsyncInferQueue(compiled)
    results = {}
    queue.set_callback(lambda req, b: results.__setitem__(b, req.get_output_tensor(0).data.copy()))
    offs = {}
    for b, idx in enumerate(batches):
        enc = tok([texts[i] for i in idx], truncation=True, max_length=L, padding="max_length",
                  return_tensors="np", return_offsets_mapping=offsets)
        if offsets:
            offs[b] = enc["offset_mapping"]
        ids, mask = enc["input_ids"], enc["attention_mask"]
        if len(idx) < B:
            pad = B - len(idx)
            ids = np.vstack([ids, np.full((pad, L), tok.pad_token_id, ids.dtype)])
            mask = np.vstack([mask, np.zeros((pad, L), mask.dtype)])
        queue.start_async({"input_ids": ids, "attention_mask": mask}, b)
    queue.wait_all()
    for b, idx in enumerate(batches):
        yield idx, results[b][: len(idx)], offs.get(b)


def decode_bio(text: str, offs, labels, scores, id2label) -> list[dict]:
    """BIO decoding into character spans; subword continuations extend the current entity."""
    ents, cur = [], None
    for (st, en), lab, sc in zip(offs, labels, scores):
        if st == en:
            continue
        tag = id2label[int(lab)]
        cont = cur is not None and st == cur["end"]
        if tag == "O" and not cont:
            if cur:
                ents.append(cur)
            cur = None
            continue
        typ = tag.split("-", 1)[1] if tag != "O" else cur["type"]
        if cur is not None and (cont or (tag.startswith("I-") and typ == cur["type"])):
            cur["end"] = int(en)
            cur["scores"].append(float(sc))
        else:
            if cur:
                ents.append(cur)
            cur = {"type": typ, "start": int(st), "end": int(en), "scores": [float(sc)]}
    if cur:
        ents.append(cur)
    return [{"label": e["type"], "word": text[e["start"]:e["end"]], "score": float(np.mean(e["scores"]))} for e in ents]


def main() -> None:
    task, inp, outp = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    df = pd.read_parquet(inp)
    parts = outp.with_suffix(".parts")
    parts.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in parts.glob("*.parquet"):
        done.update(pd.read_parquet(f, columns=["id"])["id"])
    todo = df[~df["id"].isin(done)].reset_index(drop=True)
    compiled, tok, cfg = compile_model(task)
    id2label = AutoConfig.from_pretrained(cfg["model"]).id2label
    chunk, t0, n_done = 20000, time.time(), 0
    for s in range(0, len(todo), chunk):
        sub = todo.iloc[s:s + chunk]
        texts = sub["text"].fillna("").astype(str).tolist()
        ids = sub["id"].tolist()
        rows = []
        if task == "sentiment":
            labels = [id2label[i].lower() for i in range(len(id2label))]
            order = [labels.index(k) for k in ("negative", "neutral", "positive")]
            probs = np.zeros((len(texts), 3))
            for idx, logits, _ in run_batches(compiled, tok, cfg, texts):
                probs[idx] = _softmax(logits)[:, order]
            out = pd.DataFrame({"id": ids, "p_negative": probs[:, 0], "p_neutral": probs[:, 1], "p_positive": probs[:, 2]})
        else:
            for idx, logits, offs in run_batches(compiled, tok, cfg, texts, offsets=True):
                p = _softmax(logits)
                lab, sc = p.argmax(-1), p.max(-1)
                for k, i in enumerate(idx):
                    for e in decode_bio(texts[i], offs[k], lab[k], sc[k], id2label):
                        rows.append({"id": ids[i], **e})
            # keep a marker row for texts without entities so that resumption skips them
            seen = {r["id"] for r in rows}
            rows += [{"id": i, "label": None, "word": None, "score": None} for i in ids if i not in seen]
            out = pd.DataFrame(rows)
        out.to_parquet(parts / f"part_{len(done) + s:07d}.parquet")
        n_done += len(sub)
        rate = n_done / (time.time() - t0)
        print(f"[{task}] {len(done) + n_done}/{len(df)} texts, {rate:.1f}/s, ETA {(len(todo) - n_done) / rate / 60:.0f} min", flush=True)
    res = pd.concat([pd.read_parquet(f) for f in sorted(parts.glob("*.parquet"))], ignore_index=True)
    res.to_parquet(outp)
    print(f"[{task}] done -> {outp} ({len(res)} rows)")


if __name__ == "__main__":
    main()
