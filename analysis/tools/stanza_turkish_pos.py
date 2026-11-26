"""Turkish part-of-speech tagging and passive-voice detection with stanza.

Runs in the project's own virtual environment (../.venv), which provides stanza with a torch/NumPy combination
that is compatible with each other:

    ../.venv/Scripts/python.exe tools/stanza_turkish_pos.py <input.parquet> <output.parquet> [package] [threads]

Input: parquet with columns doc_id, full_text (Turkish documents).
Output: one row per document with the shares of coarse POS classes among non-punctuation words (UD UPOS mapped as
in src/language_analysis.py) and the share of sentences containing a verb with the feature Voice=Pass.
Results are written in chunks (output.parts/), so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

TR_COARSE = {"NOUN": "NOUN", "PROPN": "PROPN", "VERB": "VERB", "AUX": "VERB", "ADJ": "ADJ", "ADV": "ADV",
             "PRON": "PRON", "ADP": "ADP", "DET": "DET", "NUM": "NUM", "CCONJ": "CONJ", "SCONJ": "CONJ"}
POS_CLASSES = ["NOUN", "PROPN", "VERB", "ADJ", "ADV", "PRON", "ADP", "DET", "NUM", "CONJ", "OTHER"]


def features(doc) -> dict:
    cnt, passive, ns = Counter(), 0, 0
    for sent in doc.sentences:
        ns += 1
        has_pass = False
        for w in sent.words:
            if w.upos == "PUNCT":
                continue
            cnt[TR_COARSE.get(w.upos, "OTHER")] += 1
            if w.upos == "VERB" and w.feats and "Voice=Pass" in w.feats:
                has_pass = True
        passive += has_pass
    tot = sum(cnt.values())
    out = {f"pos_{k}": (cnt[k] / tot if tot else float("nan")) for k in POS_CLASSES}
    out["passive_sentence_share"] = passive / ns if ns else float("nan")
    out["n_pos_words"] = tot
    return out


def main() -> None:
    inp, outp = Path(sys.argv[1]), Path(sys.argv[2])
    package = sys.argv[3] if len(sys.argv) > 3 else "boun"
    threads = int(sys.argv[4]) if len(sys.argv) > 4 else 4

    import stanza
    import torch

    torch.set_num_threads(threads)
    stanza.download("tr", package=package, processors="tokenize,mwt,pos", verbose=False)
    nlp = stanza.Pipeline("tr", package=package, processors="tokenize,mwt,pos", use_gpu=False, verbose=False,
                          pos_batch_size=3000)

    docs = pd.read_parquet(inp)
    parts = outp.with_suffix(".parts")
    parts.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in parts.glob("*.parquet"):
        done.update(pd.read_parquet(f, columns=["doc_id"])["doc_id"])
    todo = docs[~docs["doc_id"].isin(done)]
    chunk, t0 = 200, time.time()
    for s in range(0, len(todo), chunk):
        sub = todo.iloc[s:s + chunk]
        in_docs = [stanza.Document([], text=str(t)) for t in sub["full_text"]]
        out_docs = nlp(in_docs)
        rows = [{"doc_id": d, **features(od)} for d, od in zip(sub["doc_id"], out_docs)]
        pd.DataFrame(rows).to_parquet(parts / f"part_{len(done) + s:06d}.parquet")
        n = s + len(sub)
        rate = n / (time.time() - t0)
        print(f"[stanza] {len(done) + n}/{len(docs)} documents, {rate:.2f} docs/s, "
              f"ETA {(len(todo) - n) / rate / 60:.0f} min", flush=True)
    res = pd.concat([pd.read_parquet(f) for f in sorted(parts.glob("*.parquet"))], ignore_index=True)
    res.drop_duplicates("doc_id").to_parquet(outp)
    print("[stanza] done:", len(res), "documents ->", outp)


if __name__ == "__main__":
    main()
