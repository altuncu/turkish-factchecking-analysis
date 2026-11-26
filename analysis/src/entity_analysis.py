"""Named entity analysis (2.2) on title + full text."""
from __future__ import annotations

import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .metadata_analysis import turkish_lower
from .stats_utils import hhi

LABEL_MAP = {"PER": "PERSON", "ORG": "ORGANISATION", "LOC": "LOCATION"}


def _windows(tok, text: str, size: int, max_windows: int) -> list[tuple[int, int]]:
    """Character spans of consecutive token windows covering the start of a text."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    offs = enc["offset_mapping"]
    spans = []
    for w in range(max_windows):
        chunk = offs[w * (size - 2):(w + 1) * (size - 2)]
        if not chunk:
            break
        spans.append((chunk[0][0], chunk[-1][1]))
    return spans


def run_ner(texts: list[str], model_name: str, batch_size: int, window: int, max_windows: int) -> list[list[dict]]:
    """Token classification with BIO decoding into character spans, over up to `max_windows` windows per text.

    Implemented on the model logits (instead of the transformers pipeline) because torch.Tensor.numpy()
    is unavailable when torch was built against NumPy 1.x.
    """
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name).eval()
    id2label = model.config.id2label

    segs = []  # (doc index, segment text)
    for i, t in enumerate(texts):
        for s, e in _windows(tok, t, window, max_windows):
            segs.append((i, t[s:e]))
    results: list[list[dict]] = [[] for _ in texts]
    for s in tqdm(range(0, len(segs), batch_size), desc=f"NER {model_name.split('/')[0]}"):
        batch = segs[s:s + batch_size]
        texts_b = [b[1] for b in batch]
        enc = tok(texts_b, truncation=True, max_length=window, padding=True, return_offsets_mapping=True,
                  return_tensors="pt")
        offsets = enc.pop("offset_mapping").tolist()
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1)
        conf, pred = probs.max(dim=-1)
        conf, pred = conf.tolist(), pred.tolist()
        for (doc_i, text), offs, labs, scs in zip(batch, offsets, pred, conf):
            cur = None
            for (st, en), lab, sc in zip(offs, labs, scs):
                if st == en:
                    continue
                tag = id2label[lab]
                continues_word = cur is not None and st == cur["end"]
                if tag == "O" and not continues_word:
                    if cur:
                        results[doc_i].append(cur)
                    cur = None
                    continue
                typ = tag.split("-", 1)[1] if tag != "O" else cur["type"]
                if cur is not None and (continues_word or (tag.startswith("I-") and typ == cur["type"])):
                    cur["end"] = en
                    cur["scores"].append(sc)
                else:
                    if cur:
                        results[doc_i].append(cur)
                    cur = {"type": typ, "start": st, "end": en, "scores": [sc], "text": text}
            if cur:
                results[doc_i].append(cur)
    return [[{"label": e["type"], "word": e["text"][e["start"]:e["end"]], "score": float(np.mean(e["scores"]))}
             for e in r] for r in results]


_LEADING_ARTICLE = re.compile(r"^(?:the)\s+", flags=re.IGNORECASE)
_HYPHEN_SUFFIX = re.compile(r"-(?:led|based|backed|era|run|style|linked|owned|born|made|era)$", flags=re.IGNORECASE)


def _normalise_entity(text: str) -> str:
    t = text.replace("##", "").strip(" \"'“”‘’.,:;()")
    t = re.split(r"[’']", t)[0]  # drop Turkish case suffixes / English possessives separated by an apostrophe
    t = _LEADING_ARTICLE.sub("", t)  # "The White House" -> "White House"
    t = _HYPHEN_SUFFIX.sub("", t)  # "Narendra Modi-led" -> "Narendra Modi"
    return re.sub(r"\s+", " ", t).strip()


def claim_level_entities(docs: pd.DataFrame, settings: dict, base_dir: Path, cache_dir: Path) -> pd.DataFrame:
    """Transformer NER on the short claim texts: Turkish (cached from the claim-level run of the previous
    pipeline version, on identical claim texts) and English (all EN-IFCN claims if the OpenVINO output exists,
    otherwise the stratified sample)."""
    cfg = settings["text"]
    cache = cache_dir / "entity_claim_mentions.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    tr = pd.read_csv(base_dir / cfg["ner_tr_cache"])
    # DMM claim texts were re-extracted after that run (table-of-contents removal), so DMM claims are tagged anew
    tr = tr[tr["record_id"].isin(set(docs.loc[(docs["language"] == "tr") & (docs["source_dataset"] != "DMM"), "record_id"]))]
    tr = tr.rename(columns={"record_id": "doc_id"})[["doc_id", "label", "entity", "entity_key", "score"]]
    tr["label"] = tr["label"].map(LABEL_MAP)
    dmm = docs[docs["source_dataset"] == "DMM"]
    dmm_out = run_ner(dmm["claim"].fillna("").tolist(), cfg["ner_models"]["tr"], int(cfg["ner_batch_size"]), 64, 1)
    full = cfg.get("ner_en_full_output")
    if full and (base_dir / full).exists():
        # NER on all EN-IFCN claims, run with OpenVINO on the GPU (tools/ov_infer.py ner-en), identical to the
        # PyTorch output of run_ner on a validation sample
        en_raw = pd.read_parquet(base_dir / full).dropna(subset=["label"])
        en_raw = en_raw[en_raw["id"].isin(set(docs.loc[docs["language"] == "en", "doc_id"]))]
        out_pairs = [(did, g.to_dict("records")) for did, g in en_raw.groupby("id")]
    else:
        en_docs = docs[(docs["language"] == "en") & docs["in_en_sample"]]
        out = run_ner(en_docs["claim"].fillna("").tolist(), cfg["ner_models"]["en"], int(cfg["ner_batch_size"]), 64, 1)
        out_pairs = list(zip(en_docs["doc_id"], out))
    rows = []
    for did, ents in out_pairs + list(zip(dmm["doc_id"], dmm_out)):
        for e in ents:
            if e["label"] not in LABEL_MAP:
                continue
            name = _normalise_entity(e["word"])
            if len(name) >= 2:
                rows.append({"doc_id": did, "label": LABEL_MAP[e["label"]], "entity": name,
                             "entity_key": turkish_lower(name), "score": e["score"]})
    ent = pd.concat([tr, pd.DataFrame(rows)], ignore_index=True).dropna(subset=["label"])
    ent.to_parquet(cache)
    return ent


_TOKEN = re.compile(r"\w+", flags=re.UNICODE)
_URL = re.compile(r"https?://\S+|www\.\S+|\S+\.(?:com|org|net|tr|gov)\S*", flags=re.IGNORECASE)


def gazetteer_entities(docs: pd.DataFrame, claim_ent: pd.DataFrame, settings: dict, cache_dir: Path) -> pd.DataFrame:
    """Full-text entity mentions by matching a gazetteer built from the claim-level NER output.

    Each language has its own gazetteer of entity forms recognised in at least `gazetteer_min_doc_freq`
    claims (label = most frequent label). Full texts are tokenised and n-grams of up to four tokens are
    looked up. Single-token entries must be capitalised in the original text, which prevents surnames that
    are also common words (e.g. Yavaş, Özel, Soylu) from matching their lower-case use.
    """
    cache = cache_dir / "entity_fulltext_mentions.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    from nltk.corpus import stopwords

    minf = int(settings["text"]["gazetteer_min_doc_freq"])
    lang_of = docs.set_index("doc_id")["language"]
    ce = claim_ent.assign(language=claim_ent["doc_id"].map(lang_of)).dropna(subset=["language"])
    ce = ce.assign(entity_key=ce["entity_key"].str.strip(" ?!.,;:-"))
    ce = ce[ce["entity_key"].str.len() >= 3]
    # Documented NER errors: COVID-19 tagged as a person/organisation is not an actor.
    ce = ce[~ce["entity_key"].str.contains("covid|korona|corona", regex=True)]
    stop = set(stopwords.words("turkish")) | set(stopwords.words("english"))
    # self-references of the fact-checking organisations in the corpus are not actors
    stop |= {turkish_lower(o) for o in docs["organisation"].unique()} | {"doğruluk payı", "günün yalanları", "malumatfuruş"}
    rows, gaz_rows = [], []
    for lang, sub in ce.groupby("language"):
        texts = docs.loc[docs["language"] == lang, ["doc_id", "text"]]
        # URLs are removed first (e.g. "twitter.com" would otherwise count as a lower-case use of "Twitter")
        tok_docs = [(did, _TOKEN.findall(_URL.sub(" ", str(t)))) for did, t in texts.itertuples(index=False)]
        # Case profile of single tokens across the corpus: a word written in lower case more often than
        # capitalised is a common word (e.g. "the", "news", "dünya") rather than a name.
        cap, lowc = Counter(), Counter()
        for _, toks in tok_docs:
            for t in toks:
                (cap if t[:1].isupper() else lowc)[turkish_lower(t)] += 1
        freq = sub.groupby("entity_key")["doc_id"].nunique()
        # Entity forms recognised with a low median NER confidence are mostly mis-tagged generic phrases (e.g. "of the",
        # "Social Media", "Fact Check"), which appear when NER is run on all English claims. Language-specific minimum
        # median confidences are applied separately to single- and multi-token forms (none for Turkish).
        thr = settings["text"].get("gazetteer_min_median_score", {}).get(lang, {"single": 0.0, "multi": 0.0})
        med_score = sub.groupby("entity_key")["score"].median().reindex(freq.index)
        multi = pd.Series([len(_TOKEN.findall(k)) > 1 for k in freq.index], index=freq.index)
        freq = freq[med_score >= np.where(multi, thr["multi"], thr["single"])]
        label = sub.groupby("entity_key")["label"].agg(lambda s: s.value_counts().index[0])
        canon = sub.groupby("entity_key")["entity"].agg(lambda s: s.value_counts().index[0])
        gaz = {}
        for k in freq[freq >= minf].index:
            toks = tuple(_TOKEN.findall(k))
            if not toks or k in stop:
                continue
            # proper names are rarely written in lower case; drop words used in lower case at least half as
            # often as capitalised (title-case headlines inflate the capitalised counts of common words)
            if len(toks) == 1 and 2 * lowc[toks[0]] >= cap[toks[0]]:
                continue
            gaz[toks] = k
        # Person-name aliases. Single tokens that open a multi-token person name are given names
        # (e.g. "Ali", "Kemal") and are dropped as ambiguous. Other partial names that form the end or the
        # beginning of a longer person name (e.g. "Erdoğan", "Mustafa Kemal") are merged into the most frequent
        # such name (e.g. "Recep Tayyip Erdoğan", "Mustafa Kemal Atatürk").
        persons = [t for t, k in gaz.items() if label[k] == "PERSON"]
        first_counts = Counter(t[0] for t in persons if len(t) > 1)
        alias, drop = {}, set()
        for toks in persons:
            k = gaz[toks]
            if len(toks) == 1 and first_counts[toks[0]] >= 1:
                drop.add(toks)
                continue
            # generational suffixes do not extend a name ("Donald Trump" is not "Donald Trump Jr")
            longer = [o for o in persons if len(o) > len(toks) and o[-1] not in {"jr", "sr", "ii", "iii"}
                      and (o[-len(toks):] == toks or o[:len(toks)] == toks)]
            if longer:
                alias[k] = gaz[max(longer, key=lambda o: freq[gaz[o]])]
        for toks in drop:
            gaz.pop(toks)
        gaz_rows += [{"language": lang, "entity_key": k, "label": label[k], "entity": canon[k],
                      "alias_of": alias.get(k, ""), "claim_doc_freq": int(freq[k])} for k in gaz.values()]
        gaz = {toks: alias.get(k, k) for toks, k in gaz.items()}
        maxn = max(len(t) for t in gaz)
        for did, toks in tok_docs:
            low = [turkish_lower(t) for t in toks]
            found, i = set(), 0
            while i < len(low):  # greedy longest match; a matched name consumes its tokens
                for n in range(min(maxn, len(low) - i), 0, -1):
                    key = gaz.get(tuple(low[i:i + n]))
                    if key is not None and (n > 1 or toks[i][:1].isupper()):
                        found.add(key)
                        i += n
                        break
                else:
                    i += 1
            for k in found:
                rows.append({"doc_id": did, "label": label[k], "entity": canon[k], "entity_key": k})
    ent = pd.DataFrame(rows)
    ent.to_parquet(cache)
    pd.DataFrame(gaz_rows).to_csv(cache_dir / "entity_gazetteer.csv", index=False, encoding="utf-8")
    return ent


def _log_odds(counts_a: Counter, counts_b: Counter, prior: Counter, alpha0: float) -> pd.DataFrame:
    """Weighted log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi & Quinn, 2008)."""
    na, nb = sum(counts_a.values()), sum(counts_b.values())
    n0 = sum(prior.values())
    rows = []
    for w in set(counts_a) | set(counts_b):
        aw = alpha0 * prior[w] / n0
        ya, yb = counts_a[w], counts_b[w]
        d = np.log((ya + aw) / (na + alpha0 - ya - aw)) - np.log((yb + aw) / (nb + alpha0 - yb - aw))
        var = 1 / (ya + aw) + 1 / (yb + aw)
        rows.append({"entity_key": w, "count_a": ya, "count_b": yb, "log_odds": d, "z": d / np.sqrt(var)})
    return pd.DataFrame(rows)


def run_entity_analysis(docs: pd.DataFrame, ent: pd.DataFrame, topics: pd.DataFrame, settings: dict,
                        actors_csv: Path) -> dict[str, pd.DataFrame]:
    d = docs[["doc_id", "group", "organisation", "sample_weight", "year", "verdict_normalized"]]
    e = ent.merge(d, on="doc_id")
    canon = e.groupby("entity_key")["entity"].agg(lambda s: s.value_counts().index[0])
    doc_ent = e.drop_duplicates(["doc_id", "label", "entity_key"])  # document frequency
    n_docs = docs.groupby("group")["sample_weight"].sum()
    n_docs_raw = docs.groupby("group").size()

    # Entity-type coverage (share of documents mentioning at least one entity of a type).
    cov = (doc_ent.drop_duplicates(["doc_id", "label"]).groupby(["group", "label"])["sample_weight"].sum()
           .div(n_docs, level="group").rename("share_docs").reset_index())
    mentions_per_doc = e.groupby("doc_id").size().reindex(docs["doc_id"], fill_value=0)
    mpd = docs.assign(mentions=mentions_per_doc.to_numpy(),
                      unique_entities=doc_ent.groupby("doc_id").size().reindex(docs["doc_id"], fill_value=0).to_numpy())

    # Frequency, diversity and concentration.
    div = []
    for (g, lab), sub in list(doc_ent.groupby(["group", "label"])) + [((g, "ALL"), s) for g, s in doc_ent.groupby("group")]:
        df_counts = sub.groupby("entity_key")["sample_weight"].sum().sort_values(ascending=False)
        div.append({"group": g, "label": lab, "n_docs": int(n_docs_raw[g]), "doc_mentions": float(df_counts.sum()),
                    "unique_entities": int(len(df_counts)),
                    "unique_per_100_doc_mentions": 100 * len(sub["entity_key"].unique()) / len(sub),
                    "hhi": hhi(df_counts.to_numpy()), "top10_share": float(df_counts.head(10).sum() / df_counts.sum())})
    diversity = pd.DataFrame(div)

    top = doc_ent.groupby(["group", "label", "entity_key"], as_index=False)["sample_weight"].sum()
    top["share_of_group_docs"] = top["sample_weight"] / top["group"].map(n_docs)
    top["entity"] = top["entity_key"].map(canon)
    top = top.sort_values(["group", "label", "share_of_group_docs"], ascending=[True, True, False])
    top_n = top.groupby(["group", "label"]).head(15)[["group", "label", "entity", "share_of_group_docs"]]

    org_n = docs.groupby("organisation").size()
    tr_orgs = doc_ent[doc_ent["group"] != "EN-IFCN"]
    key_top = tr_orgs.groupby("entity_key")["doc_id"].nunique().sort_values(ascending=False).head(30).index
    org_matrix = (tr_orgs[tr_orgs["entity_key"].isin(key_top)].groupby(["organisation", "entity_key"])["doc_id"].nunique()
                  .div(org_n, level="organisation").rename("share_docs").reset_index())
    org_matrix["entity"] = org_matrix["entity_key"].map(canon)

    # Entities by topic.
    et = doc_ent.merge(topics, on="doc_id")
    et = et[et["topic"] != -1]
    by_topic = et.groupby(["topic", "label", "entity_key"]).size().rename("n_docs").reset_index()
    by_topic["entity"] = by_topic["entity_key"].map(canon)
    by_topic = by_topic.sort_values(["topic", "n_docs"], ascending=[True, False]).groupby(["topic"]).head(8)

    # Co-occurrence of PERSON/ORGANISATION entities within documents.
    co = []
    for g, sub in doc_ent[doc_ent["label"].isin(["PERSON", "ORGANISATION"])].groupby("group"):
        keep = set(sub["entity_key"].value_counts().head(200).index)
        cnt = Counter()
        for _, ks in sub[sub["entity_key"].isin(keep)].groupby("doc_id")["entity_key"]:
            for a, b in combinations(sorted(set(ks)), 2):
                cnt[(a, b)] += 1
        freq = sub.groupby("entity_key")["doc_id"].nunique()
        nd = n_docs_raw[g]
        for (a, b), c in cnt.most_common(25):
            pmi = np.log2((c / nd) / ((freq[a] / nd) * (freq[b] / nd)))
            co.append({"group": g, "entity_a": canon[a], "entity_b": canon[b], "n_docs": c, "pmi": float(pmi)})

    # Disproportionately represented entities between Turkish groups (weighted log-odds, prior = all Turkish docs).
    tr = doc_ent[doc_ent["group"] != "EN-IFCN"]
    prior = Counter(tr["entity_key"])
    lo = []
    gs = ["TR-IFCN", "TR-nonIFCN", "TR-State"]
    for a, b in combinations(gs, 2):
        r = _log_odds(Counter(tr[tr["group"] == a]["entity_key"]), Counter(tr[tr["group"] == b]["entity_key"]), prior, 1000.0)
        r = r[(r["count_a"] + r["count_b"]) >= 20]
        r["entity"] = r["entity_key"].map(canon)
        r = pd.concat([r.nlargest(12, "z").assign(favours=a), r.nsmallest(12, "z").assign(favours=b)])
        lo.append(r.assign(group_a=a, group_b=b))
    log_odds = pd.concat(lo, ignore_index=True)

    tables = {
        "entity_type_coverage": cov,
        "entity_doc_level": mpd[["doc_id", "group", "organisation", "mentions", "unique_entities"]],
        "entity_diversity": diversity,
        "entity_top": top_n,
        "entity_org_matrix": org_matrix,
        "entity_by_topic": by_topic,
        "entity_cooccurrence": pd.DataFrame(co),
        "entity_log_odds": log_odds,
    }
    tables.update(actor_attention(docs, doc_ent, actors_csv))
    return tables


def load_actor_patterns(actors_csv: Path) -> pd.DataFrame:
    a = pd.read_csv(actors_csv)
    a["regex"] = a["pattern"].map(lambda p: re.compile(r"\b(?:" + "|".join(re.escape(x) for x in p.split("|")) + r")"))
    return a


def actor_attention(docs: pd.DataFrame, doc_ent: pd.DataFrame, actors_csv: Path) -> dict[str, pd.DataFrame]:
    """Share of Turkish documents whose recognised entities refer to government- or opposition-bloc actors."""
    actors = load_actor_patterns(actors_csv)
    tr_ent = doc_ent[doc_ent["group"] != "EN-IFCN"][["doc_id", "entity_key"]].drop_duplicates()
    keys = tr_ent["entity_key"].unique()
    key_bloc = {}
    for k in keys:
        for r in actors.itertuples():
            if r.regex.search(k):
                key_bloc.setdefault(k, set()).add(r.bloc)
    tr_ent["blocs"] = tr_ent["entity_key"].map(lambda k: key_bloc.get(k, set()))
    doc_blocs = tr_ent.groupby("doc_id")["blocs"].agg(lambda s: set().union(*s))
    tr_docs = docs[docs["group"] != "EN-IFCN"].copy()
    b = tr_docs["doc_id"].map(doc_blocs).map(lambda s: s if isinstance(s, set) else set())
    tr_docs["gov"] = b.map(lambda s: "government" in s)
    tr_docs["opp"] = b.map(lambda s: "opposition" in s)
    summary = tr_docs.groupby("group").agg(n_docs=("doc_id", "size"), share_government=("gov", "mean"),
                                           share_opposition=("opp", "mean")).reset_index()
    summary["gov_to_opp_ratio"] = summary["share_government"] / summary["share_opposition"]
    by_org = tr_docs.groupby(["group", "organisation"]).agg(n_docs=("doc_id", "size"), share_government=("gov", "mean"),
                                                            share_opposition=("opp", "mean")).reset_index()
    by_year = tr_docs.dropna(subset=["year"]).groupby(["group", "year"]).agg(
        n_docs=("doc_id", "size"), share_government=("gov", "mean"), share_opposition=("opp", "mean")).reset_index()
    # Verdicts of claims whose reports mention each bloc (descriptive; not a measure of bias).
    vrows = []
    for bloc in ["gov", "opp"]:
        for g, sub in tr_docs[tr_docs[bloc]].groupby("group"):
            s = sub[sub["verdict_normalized"].isin(["true", "mixed", "misleading", "false", "unverifiable"])]
            vrows.append({"group": g, "bloc": "government" if bloc == "gov" else "opposition", "n_docs": len(s),
                          "share_false": float((s["verdict_normalized"] == "false").mean()) if len(s) else np.nan,
                          "share_rejected": float(s["verdict_normalized"].isin(["false", "misleading"]).mean()) if len(s) else np.nan})
    return {"actor_attention_group": summary, "actor_attention_org": by_org, "actor_attention_year": by_year,
            "actor_bloc_verdicts": pd.DataFrame(vrows), "_actor_doc_flags": tr_docs[["doc_id", "gov", "opp"]]}
