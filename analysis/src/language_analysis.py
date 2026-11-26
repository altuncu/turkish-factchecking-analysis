"""Linguistic complexity and readability (2.3) and explanation/verification depth (2.7), on full texts."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

from .metadata_analysis import turkish_lower
from .stats_utils import compare_groups

_WORD = re.compile(r"[^\W\d_]+", flags=re.UNICODE)       # alphabetic word tokens
_TOKEN = re.compile(r"\w+", flags=re.UNICODE)
_SENT = re.compile(r"(?<=[.!?…])\s+")
_TR_VOWELS = re.compile(r"[aeıioöuüâîû]", flags=re.IGNORECASE)
_BE = {"am", "is", "are", "was", "were", "be", "been", "being"}


def sentences(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    return [s for s in _SENT.split(text.strip()) if _WORD.search(s)]


def mattr(tokens: list[str], window: int) -> float:
    # Moving-average type-token ratio (Covington & McFall, 2010); equals the plain TTR below the window size.
    n = len(tokens)
    if n == 0:
        return np.nan
    if n <= window:
        return len(set(tokens)) / n
    counts: dict[str, int] = {}
    for t in tokens[:window]:
        counts[t] = counts.get(t, 0) + 1
    total = len(counts)
    for i in range(window, n):
        out_t, in_t = tokens[i - window], tokens[i]
        counts[out_t] -= 1
        if counts[out_t] == 0:
            del counts[out_t]
        counts[in_t] = counts.get(in_t, 0) + 1
        total += len(counts)
    return total / ((n - window + 1) * window)


def yules_k(tokens: list[str]) -> float:
    # Yule's characteristic K (vocabulary richness; lower = richer), largely independent of text length.
    n = len(tokens)
    if n < 2:
        return np.nan
    freq_of_freq = Counter(Counter(tokens).values())
    s2 = sum(m * m * vm for m, vm in freq_of_freq.items())
    return 1e4 * (s2 - n) / (n * n)


def tr_syllables(word: str) -> int:
    return max(1, len(_TR_VOWELS.findall(word)))


def turkish_readability(sents: list[list[str]]) -> dict:
    """Ateşman (1997) and Bezirci-Yılmaz (2010) readability formulas for Turkish."""
    words = [w for s in sents for w in s]
    if not words or not sents:
        return {"atesman": np.nan, "bezirci_yilmaz": np.nan}
    syl = [tr_syllables(w) for w in words]
    n_s, n_w = len(sents), len(words)
    atesman = 198.825 - 40.175 * (sum(syl) / n_w) - 2.610 * (n_w / n_s)
    oks = n_w / n_s
    h = {k: sum(1 for x in syl if (x == k if k < 6 else x >= 6)) / n_s for k in (3, 4, 5, 6)}
    yod = math.sqrt(oks * (h[3] * 0.84 + h[4] * 1.5 + h[5] * 3.5 + h[6] * 26.25))
    return {"atesman": atesman, "bezirci_yilmaz": yod}


def english_readability(text: str) -> dict:
    import textstat
    textstat.set_lang("en")
    return {"flesch_reading_ease": textstat.flesch_reading_ease(text),
            "flesch_kincaid_grade": textstat.flesch_kincaid_grade(text),
            "gunning_fog": textstat.gunning_fog(text)}


EN_COARSE = {"NN": "NOUN", "NNS": "NOUN", "NNP": "PROPN", "NNPS": "PROPN", "VB": "VERB", "VBD": "VERB", "VBG": "VERB",
             "VBN": "VERB", "VBP": "VERB", "VBZ": "VERB", "MD": "VERB", "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ",
             "RB": "ADV", "RBR": "ADV", "RBS": "ADV", "PRP": "PRON", "PRP$": "PRON", "WP": "PRON", "WP$": "PRON",
             "IN": "ADP", "DT": "DET", "PDT": "DET", "WDT": "DET", "CD": "NUM", "CC": "CONJ"}
# UD UPOS (stanza, Turkish) mapped onto the same coarse classes
TR_COARSE = {"NOUN": "NOUN", "PROPN": "PROPN", "VERB": "VERB", "AUX": "VERB", "ADJ": "ADJ", "ADV": "ADV",
             "PRON": "PRON", "ADP": "ADP", "DET": "DET", "NUM": "NUM", "CCONJ": "CONJ", "SCONJ": "CONJ"}
POS_CLASSES = ["NOUN", "PROPN", "VERB", "ADJ", "ADV", "PRON", "ADP", "DET", "NUM", "CONJ", "OTHER"]
_EN_TOK = re.compile(r"\w+(?:'\w+)?|[^\w\s]", flags=re.UNICODE)


def _english_pos_features(sents: list[str], tagger) -> dict:
    """Coarse POS shares (punctuation excluded) and the share of sentences with a passive construction, using
    NLTK's pretrained perceptron tagger; passive = a form of "be" followed by a past participle (VBN) within two
    tokens. Turkish POS features are computed separately with stanza (tools/stanza_turkish_pos.py)."""
    cnt, passive, ns = Counter(), 0, 0
    for s in sents:
        toks = _EN_TOK.findall(s)
        if not toks:
            continue
        tags = tagger.tag(toks)
        ns += 1
        for w, tg in tags:
            if w[:1].isalnum():
                cnt[EN_COARSE.get(tg, "OTHER")] += 1
        low = [w.lower() for w, _ in tags]
        if any(low[i] in _BE and any(tags[j][1] == "VBN" for j in range(i + 1, min(i + 3, len(tags))))
               for i in range(len(tags))):
            passive += 1
    tot = sum(cnt.values())
    out = {f"pos_{k}": (cnt[k] / tot if tot else np.nan) for k in POS_CLASSES}
    out["passive_sentence_share"] = passive / ns if ns else np.nan
    return out


def text_metrics(docs: pd.DataFrame, settings: dict, base_dir=None) -> pd.DataFrame:
    from pathlib import Path

    from nltk.tag.perceptron import PerceptronTagger

    tcfg = settings["text"]
    window = int(tcfg["mattr_window"])
    en_tagger = PerceptronTagger()  # loaded once (nltk.pos_tag would reload the model on every call)
    rows = []
    cols = ["doc_id", "group", "organisation", "language", "full_text", "claim", "title", "year"]
    for n, r in enumerate(docs[cols].itertuples(index=False)):
        if n and n % 10000 == 0:
            print(f"[language] {n}/{len(docs)} documents", flush=True)
        body = str(r.full_text)
        sents = sentences(body)
        sent_words = [_WORD.findall(s) for s in sents]
        words = [w for s in sent_words for w in s]
        low = [turkish_lower(w) for w in words]
        lens = [len(s) for s in sent_words if s]
        all_tokens = _TOKEN.findall(body)
        claim_words = len(_WORD.findall(str(r.claim)))
        row = {
            "doc_id": r.doc_id, "group": r.group, "organisation": r.organisation, "language": r.language, "year": r.year,
            # verification depth proxies
            "n_chars": len(body), "n_words": len(words), "n_sentences": len(sents),
            "claim_words": claim_words,
            "claim_to_text_ratio": claim_words / len(words) if words else np.nan,
            "numeric_per_100_words": 100 * sum(1 for t in all_tokens if any(c.isdigit() for c in t)) / len(words) if words else np.nan,
            # complexity
            "mean_sentence_len": float(np.mean(lens)) if lens else np.nan,
            "median_sentence_len": float(np.median(lens)) if lens else np.nan,
            "mean_word_len": float(np.mean([len(w) for w in words])) if words else np.nan,
            "ttr": len(set(low)) / len(low) if low else np.nan,
            "mattr": mattr(low, window),
            "yules_k": yules_k(low),
        }
        if r.language == "tr":
            row.update(turkish_readability(sent_words))
        else:
            row.update(english_readability(body) if words else {})
        if r.language == "en":
            row.update(_english_pos_features(sents, en_tagger))
        rows.append(row)
    return pd.DataFrame(rows)


def run_language_analysis(docs: pd.DataFrame, settings: dict, base_dir=None, cache_path=None) -> dict[str, pd.DataFrame]:
    # per-document metrics are cached by document id, so only new or changed documents are processed
    known = pd.read_parquet(cache_path) if cache_path is not None and cache_path.exists() else None
    if known is not None:
        meta = ["group", "organisation", "language", "year"]
        known = known.drop(columns=meta).merge(docs[["doc_id"] + meta], on="doc_id")
        todo = docs[~docs["doc_id"].isin(set(known["doc_id"]))]
        m = pd.concat([known, text_metrics(todo, settings, base_dir)], ignore_index=True) if len(todo) else known
    else:
        m = text_metrics(docs, settings, base_dir)
    if cache_path is not None:
        m.to_parquet(cache_path)
    complexity = ["mean_sentence_len", "median_sentence_len", "mean_word_len", "ttr", "mattr", "yules_k"]
    depth = ["n_words", "n_chars", "n_sentences", "claim_to_text_ratio", "numeric_per_100_words"]
    tr_read = ["atesman", "bezirci_yilmaz"]
    en_read = ["flesch_reading_ease", "flesch_kincaid_grade", "gunning_fog"]
    med = lambda cols: m.groupby("group")[cols].median().reset_index()  # noqa: E731
    tr = m[m["language"] == "tr"]

    t_cx, p_cx = compare_groups(tr, complexity + tr_read)
    t_dp, p_dp = compare_groups(m, depth)

    # Within-language standardised profile (z-scores of group medians relative to the Turkish groups' doc-level
    # distribution) used for the profile chart; EN-IFCN is shown against its own language only.
    prof = []
    for col in complexity + depth:
        mu, sd = tr[col].mean(), tr[col].std()
        for g, sub in m.groupby("group"):
            prof.append({"metric": col, "group": g, "median": float(sub[col].median()),
                         "z_vs_turkish": float((sub[col].median() - mu) / sd) if sd else np.nan})
    return {
        "language_doc_metrics": m,
        "language_complexity_summary": med(complexity),
        "language_readability_tr": tr.groupby("group")[tr_read].median().reset_index(),
        "language_readability_en": m[m["language"] == "en"][en_read].describe().T.reset_index(),
        "language_complexity_tests": t_cx,
        "language_complexity_pairwise": p_cx,
        "language_org_summary": m.groupby(["group", "organisation"])[complexity + depth + tr_read].median().reset_index(),
        "language_profile": pd.DataFrame(prof),
        "depth_summary": med(depth),
        "depth_tests": t_dp,
        "depth_pairwise": p_dp,

    }


def pos_tables(m: pd.DataFrame, tr_pos: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """POS shares and passive-voice frequency by group: English from NLTK (in `m`), Turkish from stanza (`tr_pos`).
    POS distributions are compared within each language only."""
    cols = [f"pos_{k}" for k in POS_CLASSES] + ["passive_sentence_share"]
    en = m[m["language"] == "en"][["doc_id", "group"] + [c for c in cols if c in m.columns]]
    tr = tr_pos.merge(m[["doc_id", "group"]], on="doc_id")
    allp = pd.concat([tr, en], ignore_index=True)
    t_pos, p_pos = compare_groups(tr, ["passive_sentence_share", "pos_NOUN", "pos_VERB", "pos_ADJ", "pos_PROPN"])
    return {"language_pos_doc": allp, "language_pos_summary": allp.groupby("group")[cols].mean().reset_index(),
            "language_pos_tests_tr": t_pos, "language_pos_pairwise_tr": p_pos}
