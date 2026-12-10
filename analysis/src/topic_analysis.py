"""Topic analysis (2.1) and temporal topic drift (2.8) on title + full text."""
from __future__ import annotations

import sys
import types
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from .metadata_analysis import turkish_lower
from .stats_utils import hhi, jensen_shannon, shannon_entropy

TR_EXTRA_STOPWORDS = {
    "ın", "in", "un", "ün", "nın", "nin", "nun", "nün", "da", "de", "ta", "te", "dan", "den", "tan", "ten",
    "a", "e", "ya", "ye", "yı", "yi", "yu", "yü", "ı", "i", "u", "ü", "la", "le", "dır", "dir", "olduğu",
    "olduğunu", "iddiası", "iddia", "iddiasıyla", "iddia edildi", "ait", "olarak", "ile", "için", "bu", "bir", "ve",
    "bazı", "sosyal", "medya", "medyada", "paylaşılan", "hesaplarından", "değildir", "yer", "alan",
    "edildi", "edilen", "tarafından", "gösterdiği", "olmadığı", "olan", "daha", "nda", "nde", "deki", "daki",
}
EN_EXTRA_STOPWORDS = {"said", "says", "claim", "claims", "false", "fact", "check", "according", "also", "would",
                      "one", "post", "posts", "shared", "image", "video", "photo"}


def _stub_spacy_if_broken() -> None:
    # BERTopic imports spaCy at module level only for its optional PartOfSpeech representation,
    # which is not used here. If spaCy cannot be imported (e.g. thinc built against NumPy 1.x),
    # register placeholder modules so that BERTopic itself can be imported.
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
        import importlib.machinery
        for mod in (spacy_stub, matcher, language):  # importlib.util.find_spec() requires a spec
            mod.__spec__ = importlib.machinery.ModuleSpec(mod.__name__, loader=None)
        sys.modules.update({"spacy": spacy_stub, "spacy.matcher": matcher, "spacy.language": language})


def _make_model(seed: int, cfg: dict):
    _stub_spacy_if_broken()
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from nltk.corpus import stopwords
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    stop = sorted(set(stopwords.words("turkish")) | set(stopwords.words("english")) | TR_EXTRA_STOPWORDS | EN_EXTRA_STOPWORDS)
    # documents are lower-cased per language beforehand (Turkish dotted/dotless i must not be applied to English)
    vectorizer = CountVectorizer(lowercase=False, stop_words=stop, min_df=10, max_df=0.5, ngram_range=(1, 2))
    return BERTopic(
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
        # min_samples defaults to min_cluster_size in HDBSCAN; lower values leave fewer documents as outliers
        hdbscan_model=HDBSCAN(min_cluster_size=int(cfg["bertopic_min_topic_size"]), metric="euclidean",
                              min_samples=cfg.get("hdbscan_min_samples"),
                              cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=vectorizer,
        language="multilingual",  # the "english" default strips all non-ASCII characters
        nr_topics=cfg["bertopic_nr_topics"],  # None: keep the HDBSCAN topics (no merging of distinct events)
        calculate_probabilities=False,
    )


def _weighted_dist(frame: pd.DataFrame, keys: list[str], col: str = "topic") -> pd.DataFrame:
    d = frame.groupby(keys + [col], as_index=False)["sample_weight"].sum().rename(columns={"sample_weight": "n_weighted"})
    raw = frame.groupby(keys + [col]).size().rename("n").reset_index()
    d = d.merge(raw, on=keys + [col])
    d["share"] = d["n_weighted"] / d.groupby(keys)["n_weighted"].transform("sum")
    return d


def _jsd_matrix(dist: pd.DataFrame, key: str, topics: list[int]) -> pd.DataFrame:
    piv = dist.pivot_table(index=key, columns="topic", values="n_weighted", fill_value=0).reindex(columns=topics, fill_value=0)
    rows = []
    for a, b in combinations(piv.index, 2):
        rows.append({f"{key}_a": a, f"{key}_b": b, "jsd": jensen_shannon(piv.loc[a].to_numpy(), piv.loc[b].to_numpy())})
    return pd.DataFrame(rows)


def run_topic_analysis(docs: pd.DataFrame, emb: np.ndarray, settings: dict) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    cfg = settings["text"]
    seed = settings["random_seed"]
    x = docs.reset_index(drop=True).copy()
    model = _make_model(seed, cfg)
    texts = [turkish_lower(t) if lang == "tr" else str(t).lower() for t, lang in zip(x["text"], x["language"])]
    # The model is fitted on a balanced corpus (all Turkish documents and the stratified EN-IFCN sample) so that
    # the far larger number of English documents does not dominate the density structure; all other documents
    # are then assigned to the fitted topics (HDBSCAN approximate prediction via BERTopic.transform).
    if cfg.get("topic_fit_on_sample", False) and "in_en_sample" in x.columns:
        fit = x["in_en_sample"].to_numpy(dtype=bool)
    else:
        fit = np.ones(len(x), dtype=bool)
    fit_idx, rest_idx = np.flatnonzero(fit), np.flatnonzero(~fit)
    fit_texts = [texts[i] for i in fit_idx]
    topics = np.full(len(x), -1, dtype=int)
    t_fit, _ = model.fit_transform(fit_texts, embeddings=emb[fit_idx])
    topics[fit_idx] = t_fit
    for s in range(0, len(rest_idx), 20000):
        idx = rest_idx[s:s + 20000]
        t_rest, _ = model.transform([texts[i] for i in idx], embeddings=emb[idx])
        topics[idx] = t_rest
    if cfg.get("topic_reduce_outliers"):
        # Robustness variant: assign outlier documents to the most similar topic (BERTopic reduce_outliers).
        topics = np.asarray(model.reduce_outliers(texts, topics.tolist(), strategy=cfg["topic_reduce_outliers"],
                                                  embeddings=emb), dtype=int)
    x["topic"] = topics
    x["topic_fitted"] = fit

    info = model.get_topic_info()
    terms = []
    for t in info["Topic"]:
        if t == -1:
            continue
        sub = x[x["topic"] == t]
        terms.append({"topic": int(t), "size": len(sub), "share_en_docs": float((sub["language"] == "en").mean()),
                      "top_terms": ", ".join(w for w, _ in model.get_topic(t)[:12])})
    terms = pd.DataFrame(terms)
    terms["cross_lingual"] = terms["share_en_docs"].between(0.1, 0.9)
    rep = []
    for t, docs_t in model.get_representative_docs().items():
        if t == -1:
            continue
        for d in docs_t[:3]:
            rep.append({"topic": int(t), "representative_doc": d[:300]})

    # Stability: refit with alternative UMAP seeds and compare assignments and topic terms.
    stab = []
    main_terms = {int(t): set(w for w, _ in model.get_topic(t)[:10]) for t in info["Topic"] if t != -1}
    for s in cfg["stability_seeds"]:
        m2 = _make_model(int(s), cfg)
        t2, _ = m2.fit_transform(fit_texts, embeddings=emb[fit_idx])  # stability assessed on the fitting corpus
        t2 = np.asarray(t2)
        main = x["topic"].to_numpy()[fit_idx]
        mask = (main != -1) & (t2 != -1)
        alt_terms = [set(w for w, _ in m2.get_topic(t)[:10]) for t in m2.get_topic_info()["Topic"] if t != -1]
        best = [max((len(a & b) / len(a | b) for b in alt_terms), default=0) for a in main_terms.values()]
        stab.append({"seed": s, "ari_non_outliers": adjusted_rand_score(main[mask], t2[mask]),
                     "nmi_non_outliers": normalized_mutual_info_score(main[mask], t2[mask]),
                     "ari_all": adjusted_rand_score(main, t2),
                     "outlier_share": float((t2 == -1).mean()),
                     "mean_best_term_jaccard": float(np.mean(best)),
                     "share_topics_jaccard_ge_0_5": float(np.mean(np.array(best) >= 0.5))})

    tables = {"topic_terms": terms, "topic_representative_docs": pd.DataFrame(rep), "topic_stability": pd.DataFrame(stab)}
    tables.update(assignment_tables(x, terms, settings))
    return tables, x[["doc_id", "topic"]]


def assignment_tables(x: pd.DataFrame, terms: pd.DataFrame, settings: dict) -> dict[str, pd.DataFrame]:
    """Topic distributions, diversity, divergences, drift, and event windows from the document assignments."""
    cfg = settings["text"]
    seed = settings["random_seed"]
    xt = x[x["topic"] != -1]
    all_topics = sorted(xt["topic"].unique())
    outliers = x.groupby("group").apply(lambda g: pd.Series({
        "n_docs": len(g), "outlier_share": float(np.average(g["topic"] == -1, weights=g["sample_weight"]))})).reset_index()
    gdist = _weighted_dist(xt, ["group"])
    odist = _weighted_dist(xt, ["group", "organisation"])
    overall = _weighted_dist(xt.assign(all="all"), ["all"]).drop(columns="all")

    div = []
    for level, frame, keys in [("group", gdist, ["group"]), ("organisation", odist, ["group", "organisation"])]:
        for k, sub in frame.groupby(keys):
            w = sub["n_weighted"].to_numpy()
            ent = shannon_entropy(w)
            div.append({"level": level, "group": k[0] if isinstance(k, tuple) else k,
                        "organisation": k[1] if isinstance(k, tuple) and len(k) > 1 else "",
                        "n_docs": int(sub["n"].sum()), "n_topics_present": int((sub["n"] > 0).sum()),
                        "topic_entropy": ent, "topic_entropy_norm": ent / np.log2(len(all_topics)),
                        "topic_hhi": hhi(w), "top3_share": float(np.sort(w)[::-1][:3].sum() / w.sum())})
    diversity = pd.DataFrame(div)

    # Bootstrap CIs for group-level JSD.
    rng = np.random.default_rng(seed)
    jsd_g = _jsd_matrix(gdist, "group", all_topics)
    boots = {(r.group_a, r.group_b): [] for r in jsd_g.itertuples()}
    by_group = {g: s for g, s in xt.groupby("group")}
    for _ in range(int(cfg.get("jsd_bootstrap", 200))):
        res = pd.concat([s.sample(n=len(s), replace=True, random_state=int(rng.integers(1e9))) for s in by_group.values()])
        bd = _weighted_dist(res, ["group"])
        for r in _jsd_matrix(bd, "group", all_topics).itertuples():
            boots[(r.group_a, r.group_b)].append(r.jsd)
    jsd_g["ci_low"] = [np.percentile(boots[(a, b)], 2.5) for a, b in zip(jsd_g["group_a"], jsd_g["group_b"])]
    jsd_g["ci_high"] = [np.percentile(boots[(a, b)], 97.5) for a, b in zip(jsd_g["group_a"], jsd_g["group_b"])]

    tables = {
        "topic_outliers": outliers,
        "topic_overall_prevalence": overall,
        "topic_group_distribution": gdist,
        "topic_org_distribution": odist,
        "topic_diversity": diversity,
        "topic_group_jsd": jsd_g,
        "topic_org_jsd": _jsd_matrix(odist.rename(columns={}), "organisation", all_topics),
    }
    tables.update(_drift(xt, all_topics, terms, settings))
    return tables


def _drift(xt: pd.DataFrame, all_topics: list[int], terms: pd.DataFrame, settings: dict) -> dict[str, pd.DataFrame]:
    cfg = settings["text"]
    dated = xt.dropna(subset=["year"]).copy()
    dated["year"] = dated["year"].astype(int)
    yearly = _weighted_dist(dated, ["group", "year"])
    monthly = _weighted_dist(dated, ["group", "month"])

    drift_rows, emerge = [], []
    for g, sub in yearly.groupby("group"):
        tot = sub.groupby("year")["n"].sum()
        years = [y for y in sorted(tot.index) if tot[y] >= int(cfg["topic_drift_min_docs_per_year"])]
        piv = sub.pivot_table(index="year", columns="topic", values="n_weighted", fill_value=0).reindex(
            index=years, columns=all_topics, fill_value=0)
        for y0, y1 in zip(years[:-1], years[1:]):
            drift_rows.append({"group": g, "year_from": y0, "year_to": y1, "n_from": int(tot[y0]), "n_to": int(tot[y1]),
                               "jsd": jensen_shannon(piv.loc[y0].to_numpy(), piv.loc[y1].to_numpy())})
        shares = piv.div(piv.sum(axis=1), axis=0)
        thr = float(cfg["topic_emergence_share"])
        for t in all_topics:
            s = shares[t]
            above = s[s >= thr]
            emerge.append({"group": g, "topic": t, "first_year_above": int(above.index.min()) if len(above) else np.nan,
                           "last_year_above": int(above.index.max()) if len(above) else np.nan,
                           "peak_year": int(s.idxmax()) if len(s) else np.nan, "peak_share": float(s.max()) if len(s) else np.nan,
                           "years_above": int(len(above))})

    return {
        "topic_yearly_distribution": yearly,
        "topic_monthly_distribution": monthly,
        "topic_drift": pd.DataFrame(drift_rows),
        "topic_emergence": pd.DataFrame(emerge),
        **event_windows(monthly, terms, cfg),
    }


def event_windows(monthly: pd.DataFrame, terms: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Monthly share of the event-related topic(s) around each event month."""
    # Topics whose top terms match event keywords only incidentally (e.g. contributor boilerplate) are excluded.
    # They are identified by terms (stable across refits) and, optionally, by topic number.
    exclude = set(int(t) for t in cfg.get("event_exclude_topics", []))
    ex_terms = [w.lower() for w in cfg.get("event_exclude_terms", [])]
    exclude |= set(int(t) for t, s in zip(terms["topic"], terms["top_terms"])
                   if any(w in [x.strip() for x in s.split(",")] for w in ex_terms))
    ev_rows, ev_summary = [], []
    for ev in cfg["events"]:
        kws = [k.lower() for k in ev["keywords"]]
        # a topic is event-related if a keyword occurs as a word within one of its top-10 terms
        hits = terms[terms["top_terms"].map(
            lambda s: any(k in w.split() for w in [w.strip() for w in s.split(",")][:10] for k in kws))]
        ev_topics = [t for t in hits["topic"].tolist() if int(t) not in exclude]
        if not ev_topics:
            continue
        centre = pd.Period(ev["month"], freq="M")
        months = pd.period_range(centre - int(cfg["event_window_before"]), centre + int(cfg["event_window_after"]), freq="M")
        for g, sub in monthly.groupby("group"):
            m = sub.assign(is_ev=sub["topic"].isin(ev_topics))
            tot = m.groupby("month")["n_weighted"].sum()
            evs = m[m["is_ev"]].groupby("month")["n_weighted"].sum()
            series = []
            for p in months:
                key = p.strftime("%Y-%m")
                share = float(evs.get(key, 0.0) / tot[key]) if key in tot.index and tot[key] > 0 else np.nan
                series.append(share)
                ev_rows.append({"event": ev["name"], "group": g, "month": key, "offset": int((p - centre).n),
                                "event_topic_share": share, "n_docs_month": float(tot.get(key, 0.0))})
            arr = np.array(series, dtype=float)
            pre = arr[: int(cfg["event_window_before"])]
            post = arr[int(cfg["event_window_before"]):]
            if np.all(np.isnan(post)):
                continue
            pk = int(np.nanargmax(post))
            ev_summary.append({"event": ev["name"], "event_topics": ";".join(map(str, ev_topics)), "group": g,
                               "pre_mean_share": float(np.nanmean(pre)) if not np.all(np.isnan(pre)) else np.nan,
                               "post_peak_share": float(post[pk]), "peak_offset_months": pk,
                               "post_mean_share": float(np.nanmean(post))})

    return {"topic_event_windows": pd.DataFrame(ev_rows), "topic_event_summary": pd.DataFrame(ev_summary)}
