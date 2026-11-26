"""Sentiment and actor-directed tone (2.5). Descriptive proxies only, not measures of political bias."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .entity_analysis import load_actor_patterns
from .language_analysis import sentences
from .metadata_analysis import turkish_lower
from .stats_utils import compare_groups, fisher_or_chi2


def classify(texts: list[str], model_name: str, max_len: int, batch_size: int = 16) -> np.ndarray:
    """Class probabilities (negative, neutral, positive) from the logits; tensors are converted via tolist()
    because torch.Tensor.numpy() is unavailable when torch was built against NumPy 1.x."""
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    order = [labels.index(k) for k in ("negative", "neutral", "positive")]
    out = []
    for s in tqdm(range(0, len(texts), batch_size), desc="sentiment"):
        enc = tok(texts[s:s + batch_size], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        with torch.no_grad():
            p = torch.softmax(model(**enc).logits, dim=-1)[:, order]
        out.extend(p.tolist())
    return np.asarray(out, dtype=float)


def actor_candidate_sentences(docs: pd.DataFrame, actor_flags: pd.DataFrame, actors_csv: Path) -> pd.DataFrame:
    """All sentences of Turkish documents that mention actors of exactly one political bloc."""
    actors = load_actor_patterns(actors_csv)
    flagged = docs.merge(actor_flags, on="doc_id")
    rows = []
    for r in flagged[flagged["gov"] | flagged["opp"]][["doc_id", "group", "text"]].itertuples(index=False):
        for k, s in enumerate(sentences(r.text)):
            low = turkish_lower(s)  # same length as s, so match positions carry over
            # names must be capitalised in the original sentence (e.g. "Soylu", not the adjective "soylu")
            blocs = {a.bloc for a in actors.itertuples()
                     if any(s[m.start()].isupper() for m in a.regex.finditer(low))}
            if len(blocs) == 1:  # sentences mentioning a single bloc only
                rows.append({"id": f"{r.doc_id}#{k}", "doc_id": r.doc_id, "group": r.group, "bloc": blocs.pop(),
                             "sentence": s[:500]})
    return pd.DataFrame(rows)


def run_sentiment_analysis(docs: pd.DataFrame, actor_flags: pd.DataFrame, settings: dict, actors_csv: Path,
                           cache_dir: Path) -> dict[str, pd.DataFrame]:
    cfg = settings["text"]
    seed = settings["random_seed"]
    base = Path(cfg.get("_base_dir", "."))
    full_docs = base / cfg.get("sentiment_docs_output", "")
    if cfg.get("sentiment_docs_output") and full_docs.exists():
        # all documents, classified with OpenVINO on the GPU (tools/ov_infer.py sentiment; identical to PyTorch fp32)
        probs = pd.read_parquet(full_docs).rename(columns={"id": "doc_id"})
        sd = docs[["doc_id", "group", "organisation", "year", "language"]].merge(probs, on="doc_id")
    else:
        n = int(cfg["sentiment_docs_per_group"])
        cache = cache_dir / "sentiment_docs.parquet"
        if cache.exists():
            sd = pd.read_parquet(cache)
        else:
            smp = pd.concat([g.sample(n=min(n, len(g)), random_state=seed) for _, g in docs.groupby("group")])
            p = classify(smp["text"].tolist(), cfg["sentiment_model"], int(cfg["sentiment_window_tokens"]))
            sd = smp[["doc_id", "group", "organisation", "year", "language"]].copy()
            sd[["p_negative", "p_neutral", "p_positive"]] = p
            sd.to_parquet(cache)
    sd["label"] = np.array(["negative", "neutral", "positive"])[sd[["p_negative", "p_neutral", "p_positive"]].to_numpy().argmax(1)]
    sd["polarity"] = sd["p_positive"] - sd["p_negative"]
    sd["intensity"] = 1 - sd["p_neutral"]

    props = sd.groupby(["group", "label"]).size().rename("n").reset_index()
    props["share"] = props["n"] / props.groupby("group")["n"].transform("sum")
    summary = sd.groupby("group")[["polarity", "intensity", "p_negative", "p_neutral", "p_positive"]].agg(["mean", "median"])
    summary.columns = ["_".join(c) for c in summary.columns]
    tests, pairs = compare_groups(sd, ["polarity", "intensity"])
    lab_test = fisher_or_chi2(pd.crosstab(sd["group"], sd["label"]))
    org = sd.groupby(["group", "organisation"])[["polarity", "intensity"]].mean().reset_index()

    # Actor-directed tone: sentences of Turkish documents that mention a government- or opposition-bloc actor.
    full_act = base / cfg.get("sentiment_actor_output", "")
    if cfg.get("sentiment_actor_output") and full_act.exists():
        # all candidate sentences (exported by actor_candidate_sentences), classified with OpenVINO on the GPU
        cand = pd.read_parquet(cache_dir / "actor_candidate_sentences.parquet")
        asent = cand.merge(pd.read_parquet(full_act), on="id")
    else:
        acache = cache_dir / "sentiment_actor_sentences.parquet"
        if acache.exists():
            asent = pd.read_parquet(acache)
        else:
            cand = actor_candidate_sentences(docs, actor_flags, actors_csv)
            k = int(cfg["actor_sentences_per_cell"])
            asent = pd.concat([g.sample(n=min(k, len(g)), random_state=seed) for _, g in cand.groupby(["group", "bloc"])])
            p = classify(asent["sentence"].tolist(), cfg["sentiment_model"], 128)
            asent[["p_negative", "p_neutral", "p_positive"]] = p
            asent.to_parquet(acache)
    asent["polarity"] = asent["p_positive"] - asent["p_negative"]
    actor_summary = asent.groupby(["group", "bloc"]).agg(n_sentences=("polarity", "size"), polarity_mean=("polarity", "mean"),
                                                         polarity_median=("polarity", "median"),
                                                         share_negative=("p_negative", lambda s: float((s > 0.5).mean()))).reset_index()
    a_tests = []
    for g, sub in asent.groupby("group"):
        from scipy import stats
        a, b = sub.loc[sub["bloc"] == "government", "polarity"], sub.loc[sub["bloc"] == "opposition", "polarity"]
        if len(a) >= 3 and len(b) >= 3:
            u, pv = stats.mannwhitneyu(a, b, alternative="two-sided")
            a_tests.append({"group": g, "U": float(u), "p_value": float(pv), "cliffs_delta_gov_minus_opp": float(2 * u / (len(a) * len(b)) - 1),
                            "n_gov": len(a), "n_opp": len(b)})
    return {
        "sentiment_docs": sd,
        "sentiment_label_shares": props,
        "sentiment_summary": summary.reset_index(),
        "sentiment_tests": pd.concat([tests, pd.DataFrame([{"metric": "label", **lab_test}])], ignore_index=True),
        "sentiment_pairwise": pairs,
        "sentiment_org": org,
        "sentiment_actor_sentences": asent,
        "sentiment_actor_summary": actor_summary,
        "sentiment_actor_tests": pd.DataFrame(a_tests),
    }
