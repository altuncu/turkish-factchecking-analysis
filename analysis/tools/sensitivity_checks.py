"""Sensitivity checks for the main results (run from the analysis directory after the pipeline).

    python tools/sensitivity_checks.py

Writes outputs_v3/tables/sensitivity_*.csv:
  sensitivity_polarity_length      polarity contrasts (Turkish documents) with and without log(1 + words) as a control
  sensitivity_topic_reassigned     topic-adjusted contrasts with every topic outlier assigned to its nearest topic
  sensitivity_length_measures      MATTR for documents of at least 50 words; person mentions per 100 words
  sensitivity_period_*             TR-State against the dated groups restricted to 2022 onwards (the DMM period)
  sensitivity_response_090         responsiveness to claims with claim clusters built at a similarity of 0.90
  sensitivity_agreement_090        verdict agreement on group-level MNN pairs built at a similarity of 0.90
  sensitivity_actors_claims        political-actor shares from the entities recognised in the claims only
  sensitivity_kismen_*             FACTurk's original mapping of Doğruluk Payı's "Kısmen Yanlış" (false instead of mixed)
  sensitivity_turkish_only_models  verdict and length models estimated on Turkish documents only
"""
from __future__ import annotations

import copy
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "tools"))

from src.documents import build_documents  # noqa: E402
from src.entity_analysis import actor_attention  # noqa: E402
from src.semantic_analysis import semantic_overlap_analysis  # noqa: E402
from src.harmonize import harmonize_all  # noqa: E402
from src.institutional_models import build_model_frame, run_models  # noqa: E402
from src.io_utils import load_settings, read_sources, resolve_path  # noqa: E402
from src.overlap_analysis import node_overlap_analysis  # noqa: E402
from src.reporting import export_tables  # noqa: E402
from src.semantic_analysis import embed_documents  # noqa: E402
from src.topic_analysis import assignment_tables  # noqa: E402
from topic_outlier_sensitivity import reassign  # noqa: E402

PERIOD_START = 2022
SUBSTANTIVE = ["true", "mixed", "misleading", "false", "unverifiable"]


def load(cache: Path, name: str):
    with (cache / f"stage_{name}.pkl").open("rb") as f:
        return pickle.load(f)


def effects(tables: dict, label: str, specs=("M0 group only", "M1 + topic", "M2 + topic + year")) -> pd.DataFrame:
    e = tables["models_group_effects"]
    return e[e.spec.isin(specs)].assign(variant=label)


def main() -> None:
    s = load_settings(BASE)
    cache = resolve_path(BASE, s["output"]["cache_dir"])
    canon, _ = harmonize_all(read_sources(s, BASE), resolve_path(BASE, s["input"]["group_mapping_csv"]))
    canon["group"] = canon["group"].map(s["groups"]["codes"])
    docs = build_documents(canon, s)
    msd = docs[docs["in_model_sample"]].reset_index(drop=True)
    _, assign = load(cache, "topics")
    lang = load(cache, "language")["language_doc_metrics"]
    sent = load(cache, "sentiment")["sentiment_docs"]
    frame = build_model_frame(msd, assign, lang, sent)
    out = {}

    # 1. Polarity: length control (Turkish documents)
    base = effects(run_models(frame), "main")
    base = base[base.outcome == "sentiment_polarity"]
    import src.institutional_models as im
    saved = im.OUTCOMES
    im.OUTCOMES = [("sentiment_polarity", "polarity", "turkish", "polarity, controlling for log(1 + words)")]
    f2 = frame.assign(polarity=frame["polarity"])
    orig_fit = im._fit
    im._fit = lambda data, y, rhs: orig_fit(data, y, rhs + " + log_words")
    ctrl = effects(run_models(f2), "controlling for log(1 + words)")
    im._fit, im.OUTCOMES = orig_fit, saved
    out["sensitivity_polarity_length"] = pd.concat([base, ctrl], ignore_index=True)

    # 2. Topic fixed effects with outliers reassigned to their nearest topic
    emb = embed_documents(msd["doc_id"].tolist(), msd["text"].tolist(), s["overlap"]["embedding_model"],
                          int(s["text"]["doc_embedding_max_seq_length"]), cache / "doc_embedding_store")
    a2 = msd[["doc_id"]].merge(assign, on="doc_id", how="left")
    a2["topic"] = reassign(a2["topic"].to_numpy(dtype=int), emb)
    main_e = effects(load(cache, "models"), "main", ("M1 + topic", "M2 + topic + year"))
    re_e = effects(run_models(build_model_frame(msd, a2, lang, sent)), "outliers reassigned",
                   ("M1 + topic", "M2 + topic + year"))
    out["sensitivity_topic_reassigned"] = pd.concat([main_e, re_e], ignore_index=True)

    # 3. Length-sensitive measures
    tr = frame[frame["language"] == "tr"].merge(lang[["doc_id", "n_words"]].rename(columns={"n_words": "nw"}), on="doc_id")
    rows = []
    for g, d in tr.groupby("group"):
        long = d[d["nw"] >= int(s["text"].get("mattr_window", 50))]
        rows.append({"measure": "median MATTR, all documents", "group": g, "value": d["mattr"].median(), "n": len(d)})
        rows.append({"measure": "median MATTR, documents >= 50 words", "group": g, "value": long["mattr"].median(),
                     "n": len(long)})
    ment = pd.read_parquet(cache / "entity_fulltext_mentions.parquet")
    per = ment[ment["label"] == "PERSON"].groupby("doc_id").size().rename("persons")
    allg = frame.merge(lang[["doc_id", "n_words"]].rename(columns={"n_words": "nw"}), on="doc_id").merge(
        per, left_on="doc_id", right_index=True, how="left").fillna({"persons": 0})
    allg["per100"] = 100 * allg["persons"] / allg["nw"].clip(lower=1)
    for g, d in allg.groupby("group"):
        rows.append({"measure": "share of documents mentioning a person", "group": g, "value": (d["persons"] > 0).mean(),
                     "n": len(d)})
        rows.append({"measure": "person mentions per 100 words (mean)", "group": g, "value": d["per100"].mean(), "n": len(d)})
    out["sensitivity_length_measures"] = pd.DataFrame(rows)

    # 4. Period: dated groups restricted to 2022 onwards, TR-State (2022-2026, undated) unchanged
    keep = lambda d: d[(d["group"] == "TR-State") | (d["year"] >= PERIOD_START)]
    claims = keep(canon[canon["verdict_normalized"].isin(SUBSTANTIVE)])
    vd = claims.groupby(["group", "verdict_normalized"]).size().rename("n").reset_index()
    vd["share"] = vd["n"] / vd.groupby("group")["n"].transform("sum")
    full = canon[canon["verdict_normalized"].isin(SUBSTANTIVE)].groupby(["group", "verdict_normalized"]).size()
    vd["share_full_period"] = vd.set_index(["group", "verdict_normalized"]).index.map(
        (full / full.groupby(level=0).transform("sum")).to_dict())
    out["sensitivity_period_verdicts"] = vd

    x = msd.merge(assign, on="doc_id", how="left")
    xp = keep(x)
    tp = assignment_tables(xp, load(cache, "topics")[0]["topic_terms"], s)
    out["sensitivity_period_topic_jsd"] = tp["topic_group_jsd"]
    out["sensitivity_period_topic_diversity"] = tp["topic_diversity"].query("level == 'group'")

    flags = load(cache, "entities")["_actor_doc_flags"].merge(msd[["doc_id", "group", "year"]], on="doc_id")
    act = []
    for label, d in (("full period", flags), (f"{PERIOD_START} onwards", keep(flags))):
        for g, sub in d.groupby("group"):
            act.append({"period": label, "group": g, "n_docs": len(sub), "share_government": sub["gov"].mean(),
                        "share_opposition": sub["opp"].mean(), "gov_to_opp_ratio": sub["gov"].mean() / sub["opp"].mean()})
    out["sensitivity_period_actors"] = pd.DataFrame(act)

    out["sensitivity_period_models"] = pd.concat(
        [effects(load(cache, "models"), "full period", ("M0 group only", "M1 + topic")),
         effects(run_models(keep(frame)), f"{PERIOD_START} onwards", ("M0 group only", "M1 + topic"))], ignore_index=True)

    # 5. Responsiveness to claims with clusters built at 0.90 (the 0.86 clusters remain the main, validated result)
    s90 = copy.deepcopy(s)
    s90["overlap"]["primary_threshold"] = 0.90
    node = node_overlap_analysis(canon, s90, resolve_path(BASE, s["output"]["embedding_cache_dir"]))
    out["sensitivity_response_090"] = node["response_summary"].assign(threshold=0.90)
    out["sensitivity_response_090_tests"] = node["response_tests"].assign(threshold=0.90)

    # 6. Verdict agreement on group-level MNN pairs at 0.90 (main: 0.86)
    grp90 = semantic_overlap_analysis(canon, s90, resolve_path(BASE, s["output"]["embedding_cache_dir"]))
    out["sensitivity_agreement_090"] = grp90["verdict_agreement"].assign(threshold=0.90)

    # 7. Political-actor ratios from the entities recognised in the claims only (main: full texts)
    claim_ent = pd.read_parquet(cache / "entity_claim_mentions.parquet").merge(msd[["doc_id", "group"]], on="doc_id")
    ca = actor_attention(msd, claim_ent, BASE / "config" / "political_actors.csv")
    out["sensitivity_actors_claims"] = ca["actor_attention_group"]

    # 8. FACTurk's original mapping of Doğruluk Payı's "Kısmen Yanlış" (false instead of mixed)
    kis = msd["verdict_original"].fillna("").str.strip().str.lower().eq("kısmen yanlış")
    alt = msd.assign(verdict_normalized=np.where(kis, "false", msd["verdict_normalized"]))
    out["sensitivity_kismen_models"] = pd.concat(
        [effects(load(cache, "models"), "main (mixed)"),
         effects(run_models(build_model_frame(alt, assign, lang, sent)), "FACTurk mapping (false)")],
        ignore_index=True).query("outcome in ['false_verdict', 'rejected_verdict']")
    c_alt = canon.copy()
    kc = c_alt["verdict_original"].fillna("").str.strip().str.lower().eq("kısmen yanlış")
    c_alt.loc[kc, "verdict_normalized"] = "false"
    rows = []
    for label, c in (("main (mixed)", canon), ("FACTurk mapping (false)", c_alt)):
        sub = c[c["verdict_normalized"].isin(SUBSTANTIVE)]
        for (g, o), d in sub.groupby(["group", "organisation"]):
            if g in ("TR-IFCN", "TR-nonIFCN"):
                rows.append({"mapping": label, "group": g, "organisation": o,
                             "share_false": (d["verdict_normalized"] == "false").mean()})
        for g, d in sub.groupby("group"):
            p = d["verdict_normalized"].value_counts(normalize=True)
            rows.append({"mapping": label, "group": g, "organisation": "(group)",
                         "share_false": p.get("false", 0.0), "entropy_bits": float(-(p * np.log2(p)).sum())})
    out["sensitivity_kismen_verdicts"] = pd.DataFrame(rows)

    # 9. Verdict and length models on Turkish documents only (main: all groups with shared fixed effects)
    tr = run_models(frame[frame["language"] == "tr"])
    out["sensitivity_turkish_only_models"] = pd.concat(
        [effects(load(cache, "models"), "all groups"), effects(tr, "Turkish documents only")], ignore_index=True
    ).query("outcome in ['false_verdict', 'rejected_verdict', 'log_words']")

    export_tables(out, resolve_path(BASE, s["output"]["tables_dir"]))
    for k, v in out.items():
        print(f"== {k}\n{v.round(3).to_string(index=False)[:3000]}\n")


if __name__ == "__main__":
    main()
