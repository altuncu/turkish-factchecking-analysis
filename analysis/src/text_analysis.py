from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .semantic_analysis import embed_claims
from .stats_utils import jensen_shannon, kruskal_test, pairwise_mannwhitney

# Function words and claim-framing boilerplate removed from topic representations only
# (NLTK Turkish stop-word list is extended with suffix fragments produced by apostrophe splitting).
TR_EXTRA_STOPWORDS = {
    "ın", "in", "un", "ün", "nın", "nin", "nun", "nün", "da", "de", "ta", "te", "dan", "den", "tan", "ten",
    "a", "e", "ya", "ye", "yı", "yi", "yu", "yü", "ı", "i", "u", "ü", "la", "le", "dır", "dir", "olduğu",
    "olduğunu", "iddiası", "iddia", "iddiasıyla", "ait", "olarak", "ile", "için", "bu", "bir", "ve",
    # templated phrasing of claim descriptions
    "bazı", "sosyal", "medya", "medyada", "paylaşılan", "hesaplarından", "değildir", "yer", "alan",
    "edildi", "edilen", "tarafından", "gösterdiği", "olmadığı",
}


def turkish_lower(text: str) -> str:
    return str(text).replace("I", "ı").replace("İ", "i").lower()


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", turkish_lower(text), flags=re.UNICODE)


def _sentences(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    return [s for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if s.strip()]


def _mattr(tokens: list[str], window: int) -> float:
    # Moving-average type-token ratio (Covington & McFall, 2010).
    n = len(tokens)
    if n == 0:
        return np.nan
    if n <= window:
        return len(set(tokens)) / n
    counts: dict[str, int] = {}
    for t in tokens[:window]:
        counts[t] = counts.get(t, 0) + 1
    ttrs = [len(counts) / window]
    for i in range(window, n):
        out_t, in_t = tokens[i - window], tokens[i]
        counts[out_t] -= 1
        if counts[out_t] == 0:
            del counts[out_t]
        counts[in_t] = counts.get(in_t, 0) + 1
        ttrs.append(len(counts) / window)
    return float(np.mean(ttrs))


def _stub_spacy_if_broken() -> None:
    # BERTopic imports spaCy at module level only for its optional PartOfSpeech representation,
    # which is not used here. If spaCy cannot be imported (e.g. thinc built against NumPy 1.x),
    # register placeholder modules so that BERTopic itself can be imported.
    import sys
    import types

    try:
        import spacy  # noqa: F401
    except Exception:
        for name in ["spacy", "spacy.matcher", "spacy.language"]:
            sys.modules.pop(name, None)
        spacy_stub = types.ModuleType("spacy")
        matcher = types.ModuleType("spacy.matcher")
        matcher.Matcher = object
        language = types.ModuleType("spacy.language")
        language.Language = object
        spacy_stub.matcher, spacy_stub.language = matcher, language
        sys.modules.update({"spacy": spacy_stub, "spacy.matcher": matcher, "spacy.language": language})


def topic_modelling(x: pd.DataFrame, emb: np.ndarray, settings: dict) -> dict[str, pd.DataFrame]:
    _stub_spacy_if_broken()
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from nltk.corpus import stopwords
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    cfg = settings["text"]
    seed = settings["random_seed"]
    stop = sorted(set(stopwords.words("turkish")) | TR_EXTRA_STOPWORDS)
    vectorizer = CountVectorizer(preprocessor=turkish_lower, stop_words=stop, min_df=5, ngram_range=(1, 2))
    model = BERTopic(
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
        hdbscan_model=HDBSCAN(min_cluster_size=int(cfg["bertopic_min_topic_size"]), metric="euclidean",
                              cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=vectorizer,
        language="multilingual",  # the "english" default strips all non-ASCII characters
        nr_topics=int(cfg["bertopic_nr_topics"]),
        calculate_probabilities=False,
    )
    topics, _ = model.fit_transform(x["claim"].tolist(), embeddings=emb)
    x = x.assign(topic=topics)

    info = model.get_topic_info()
    terms = pd.DataFrame([
        {"topic": t, "size": int(info.loc[info["Topic"] == t, "Count"].iloc[0]),
         "top_terms": ", ".join(w for w, _ in model.get_topic(t)[:10])}
        for t in info["Topic"] if t != -1
    ])

    outliers = x.groupby("group", as_index=False).agg(n_docs=("topic", "size"),
                                                      outlier_share=("topic", lambda s: float((s == -1).mean())))
    xt = x[x["topic"] != -1]
    dist = xt.groupby(["group", "topic"], as_index=False).size().rename(columns={"size": "n"})
    dist["share"] = dist["n"] / dist.groupby("group")["n"].transform("sum")
    org_dist = xt.groupby(["organisation", "topic"], as_index=False).size().rename(columns={"size": "n"})
    org_dist["share"] = org_dist["n"] / org_dist.groupby("organisation")["n"].transform("sum")

    all_topics = sorted(xt["topic"].unique())

    def _jsd_table(frame: pd.DataFrame, key: str) -> pd.DataFrame:
        piv = frame.pivot_table(index=key, columns="topic", values="n", fill_value=0).reindex(columns=all_topics, fill_value=0)
        rows = []
        for a, b in combinations(piv.index, 2):
            rows.append({f"{key}_a": a, f"{key}_b": b, "jsd": jensen_shannon(piv.loc[a].to_numpy(), piv.loc[b].to_numpy())})
        return pd.DataFrame(rows)

    drift_rows = []
    dated = xt.dropna(subset=["year"])
    for g, sub in dated.groupby("group"):
        yc = sub.groupby(["year", "topic"]).size().unstack(fill_value=0).reindex(columns=all_topics, fill_value=0)
        yc = yc[yc.sum(axis=1) >= int(cfg["topic_drift_min_docs_per_year"])]
        years = list(yc.index)
        for y0, y1 in zip(years[:-1], years[1:]):
            drift_rows.append({"group": g, "year_from": int(y0), "year_to": int(y1),
                               "n_from": int(yc.loc[y0].sum()), "n_to": int(yc.loc[y1].sum()),
                               "jsd": jensen_shannon(yc.loc[y0].to_numpy(), yc.loc[y1].to_numpy())})

    yearly_topic = dated.groupby(["group", "year", "topic"], as_index=False).size().rename(columns={"size": "n"})
    yearly_topic["share"] = yearly_topic["n"] / yearly_topic.groupby(["group", "year"])["n"].transform("sum")

    return {
        "topic_terms": terms,
        "topic_outliers": outliers,
        "topic_group_distribution": dist,
        "topic_org_distribution": org_dist,
        "topic_group_jsd": _jsd_table(dist, "group"),
        "topic_org_jsd": _jsd_table(org_dist, "organisation"),
        "topic_yearly_distribution": yearly_topic,
        "topic_drift": pd.DataFrame(drift_rows),
        "topic_document_assignments": x[["record_id", "group", "organisation", "topic"]],
    }


def _normalise_entity(text: str) -> str:
    t = text.replace("##", "").strip(" \"'“”‘’.,:;()")
    t = re.split(r"[’']", t)[0]  # drop Turkish case suffixes separated by an apostrophe
    return re.sub(r"\s+", " ", t).strip()


def _run_ner(texts: list[str], model_name: str, batch_size: int) -> list[list[dict]]:
    """Token classification with BIO decoding into character spans.

    Implemented directly on the model logits (instead of the transformers pipeline) because
    torch.Tensor.numpy() is unavailable when torch was built against NumPy 1.x.
    """
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name).eval()
    id2label = model.config.id2label

    results = []
    for s in tqdm(range(0, len(texts), batch_size), desc="NER"):
        batch = texts[s:s + batch_size]
        enc = tok(batch, truncation=True, max_length=256, padding=True, return_offsets_mapping=True,
                  return_tensors="pt")
        offsets = enc.pop("offset_mapping").tolist()
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1)
        conf, pred = probs.max(dim=-1)
        conf, pred = conf.tolist(), pred.tolist()

        for text, offs, labs, scs in zip(batch, offsets, pred, conf):
            ents, cur = [], None
            for (st, en), lab, sc in zip(offs, labs, scs):
                if st == en:  # special or padding token
                    continue
                tag = id2label[lab]
                continues_word = cur is not None and st == cur["end"]
                if tag == "O" and not continues_word:
                    if cur:
                        ents.append(cur)
                    cur = None
                    continue
                typ = tag.split("-", 1)[1] if tag != "O" else cur["type"]
                if cur is not None and (continues_word or (tag.startswith("I-") and typ == cur["type"])):
                    cur["end"] = en
                    cur["scores"].append(sc)
                else:
                    if cur:
                        ents.append(cur)
                    cur = {"type": typ, "start": st, "end": en, "scores": [sc]}
            if cur:
                ents.append(cur)
            results.append([{"entity_group": e["type"], "word": text[e["start"]:e["end"]],
                             "score": float(np.mean(e["scores"]))} for e in ents])
    return results


def entity_analysis(x: pd.DataFrame, settings: dict) -> dict[str, pd.DataFrame]:
    cfg = settings["text"]
    outputs = _run_ner(x["claim"].tolist(), cfg["ner_model"], int(cfg["ner_batch_size"]))

    rows = []
    for rid, grp, org, ents in zip(x["record_id"], x["group"], x["organisation"], outputs):
        for e in ents:
            name = _normalise_entity(e["word"])
            if len(name) < 2:
                continue
            rows.append({"record_id": rid, "group": grp, "organisation": org, "label": e["entity_group"],
                         "entity": name, "entity_key": turkish_lower(name), "score": float(e["score"])})
    ent = pd.DataFrame(rows)

    n_docs = x.groupby("group").size()
    cover = (
        ent.drop_duplicates(["record_id", "label"]).groupby(["group", "label"]).size().unstack(fill_value=0)
        .div(n_docs, axis=0).reset_index()
    )
    cover.columns = ["group"] + [f"share_with_{c}" for c in cover.columns[1:]]
    any_ent = ent.groupby("group")["record_id"].nunique().div(n_docs).rename("share_with_any").reset_index()
    cover = cover.merge(any_ent, on="group").merge(n_docs.rename("n_docs").reset_index(), on="group")

    canon = ent.groupby("entity_key")["entity"].agg(lambda s: s.value_counts().index[0])
    top = (
        ent.drop_duplicates(["record_id", "label", "entity_key"])
        .groupby(["group", "label", "entity_key"], as_index=False).size().rename(columns={"size": "n_claims"})
    )
    top["entity"] = top["entity_key"].map(canon)
    top["share_of_group_claims"] = top["n_claims"] / top["group"].map(n_docs)
    top = top.sort_values(["group", "label", "n_claims"], ascending=[True, True, False]).groupby(["group", "label"]).head(15)

    div = ent.groupby("group", as_index=False).agg(unique_entities=("entity_key", "nunique"), mentions=("entity_key", "size"))
    div["unique_per_100_mentions"] = 100 * div["unique_entities"] / div["mentions"]

    return {
        "entity_coverage": cover,
        "entity_top": top[["group", "label", "entity", "n_claims", "share_of_group_claims"]],
        "entity_diversity": div,
        "entity_mentions": ent,
    }


def complexity_analysis(x: pd.DataFrame, settings: dict) -> dict[str, pd.DataFrame]:
    window = int(settings["text"]["mattr_window"])
    rows = []
    for rid, grp, org, txt in zip(x["record_id"], x["group"], x["organisation"], x["full_text"]):
        toks = _tokens(txt)
        sents = _sentences(txt)
        lens = [len(_tokens(s)) for s in sents]
        rows.append({
            "record_id": rid, "group": grp, "organisation": org,
            "n_words": len(toks),
            "n_sentences": len(sents),
            "mean_sentence_len": float(np.mean(lens)) if lens else np.nan,
            "mattr": _mattr(toks, window),
        })
    detail = pd.DataFrame(rows)
    metrics = ["n_words", "n_sentences", "mean_sentence_len", "mattr"]
    summary = detail.groupby("group")[metrics].median().add_suffix("_median").reset_index()
    summary["n_docs"] = summary["group"].map(detail.groupby("group").size())
    org_summary = detail.groupby(["group", "organisation"])[metrics].median().add_suffix("_median").reset_index()

    tests = [t for m in metrics if (t := kruskal_test(detail, m, "group"))]
    pairs = pd.concat([pairwise_mannwhitney(detail, m, "group") for m in metrics], ignore_index=True)
    return {
        "complexity_detail": detail,
        "complexity_summary": summary,
        "complexity_org_summary": org_summary,
        "complexity_tests": pd.DataFrame(tests),
        "complexity_pairwise": pairs,
    }


def run_text_layer(df: pd.DataFrame, settings: dict, cache_dir: Path) -> dict[str, pd.DataFrame]:
    turkish = settings["text"]["turkish_groups"]
    x = df[df["group"].isin(turkish) & (df["claim_quality_flag"] == "ok") & (df["claim"].str.len() > 0)].reset_index(drop=True)

    tables = {}
    emb = embed_claims(x, settings["overlap"], cache_dir)
    tables.update(topic_modelling(x, emb, settings))
    tables.update(complexity_analysis(x[x["full_text"].str.len() > 0], settings))
    tables.update(entity_analysis(x, settings))
    return tables
