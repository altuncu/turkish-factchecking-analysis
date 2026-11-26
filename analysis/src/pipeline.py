from __future__ import annotations

import os
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .documents import build_documents
from .entity_analysis import claim_level_entities, gazetteer_entities, run_entity_analysis
from .harmonize import harmonize_all
from .institutional_models import build_model_frame, run_models
from .io_utils import ensure_output_dirs, load_settings, read_sources, resolve_path
from .language_analysis import pos_tables, run_language_analysis
from .metadata_analysis import run_metadata_layer
from .overlap_analysis import node_overlap_analysis
from .reporting import export_tables, write_run_manifest
from .semantic_analysis import embed_documents, semantic_overlap_analysis
from .semantic_clustering import run_semantic_clustering
from .sentiment_analysis import actor_candidate_sentences, run_sentiment_analysis
from .topic_analysis import run_topic_analysis


def _schema_assertions(raw: dict) -> None:
    req = {
        "facturk": ["report_id", "claim", "content", "date_published", "organisation", "author", "title",
                    "original_verdict", "normalised_rating", "claim_id_highconf"],
        "factors": ["row_id", "article_id", "claim", "content", "date_published", "organisation", "author", "title",
                    "original_verdict", "normalised_rating"],
        "dmm": ["id", "bulletin_number", "claim", "fact_check", "author", "rating_label"],
    }
    for ds, cols in req.items():
        missing = [c for c in cols if c not in raw[ds].columns]
        if missing:
            raise ValueError(f"Missing required columns in {ds}: {missing}")


def _integrity_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, grp), sub in df.groupby(["source_dataset", "group"]):
        for c in ["claim", "full_text", "date", "verdict_normalized"]:
            missing = sub[c].isna() | (sub[c].astype(str).str.len() == 0)
            if c == "verdict_normalized":
                missing = sub[c] == "unlabelled"
            rows.append({"source_dataset": ds, "group": grp, "field": c, "n_missing": int(missing.sum()),
                         "missing_rate": float(missing.mean())})
        flagged = int((sub["claim_quality_flag"] != "ok").sum())
        rows.append({"source_dataset": ds, "group": grp, "field": "claim_quality_flag", "n_missing": flagged,
                     "missing_rate": flagged / len(sub)})
    return pd.DataFrame(rows)


def _stage(cache: Path, name: str, fn):
    """Run a pipeline stage once and cache its output tables; delete the pickle to recompute."""
    path = cache / f"stage_{name}.pkl"
    if path.exists():
        print(f"[{name}] loaded from cache")
        with path.open("rb") as f:
            return pickle.load(f)
    t0 = time.time()
    print(f"[{name}] running...", flush=True)
    out = fn()
    with path.open("wb") as f:
        pickle.dump(out, f)
    print(f"[{name}] done in {time.time() - t0:.0f}s", flush=True)
    return out


def run_pipeline(precompute: str | None = None) -> None:
    """precompute: "embeddings", "language", "export_tr" or "export_sentiment" runs only that step."""
    base_dir = Path(__file__).resolve().parents[1]
    settings = load_settings(base_dir)
    np.random.seed(settings["random_seed"])
    try:
        import torch
        torch.set_num_threads(int(os.environ.get("TORCH_THREADS", settings["text"].get("torch_threads", 10))))
    except Exception:
        pass

    outs = ensure_output_dirs(settings, base_dir)
    cache = outs["cache"]
    emb_cache = resolve_path(base_dir, settings["output"]["embedding_cache_dir"])
    raw = read_sources(settings, base_dir)
    _schema_assertions(raw)

    canonical, unmapped = harmonize_all(raw, resolve_path(base_dir, settings["input"]["group_mapping_csv"]))
    if not unmapped.empty:
        raise ValueError(f"Unmapped organisations: {unmapped.to_dict('records')}")
    canonical["group"] = canonical["group"].map(settings["groups"]["codes"])

    tables = {
        "corpus_summary": canonical.groupby("group").agg(
            n_organisations=("organisation", "nunique"), n_records=("record_id", "count"),
            n_reports=("report_id", "nunique"), first_date=("date", "min"), last_date=("date", "max"),
            n_dated=("date", "count")).reset_index(),
        "integrity_summary": _integrity_summary(canonical),
    }

    # ---- Metadata layer -------------------------------------------------------------------------
    docs = build_documents(canonical, settings)
    msd = docs[docs["in_model_sample"]].reset_index(drop=True)
    tcfg = settings["text"]
    store = cache / "doc_embedding_store"
    stanza_out = base_dir / tcfg["stanza_pos_output"]
    if precompute == "export_tr":
        out = cache / "tr_docs_for_pos.parquet"
        msd[msd["language"] == "tr"][["doc_id", "full_text"]].to_parquet(out)
        print("exported", out)
        return
    if precompute == "embeddings":
        embed_documents(msd["doc_id"].tolist(), msd["text"].tolist(), settings["overlap"]["embedding_model"],
                        int(tcfg["doc_embedding_max_seq_length"]), store)
        print("embeddings done")
        return
    if precompute == "language":
        _stage(cache, "language", lambda: run_language_analysis(msd, settings, base_dir, cache / "language_doc_metrics.parquet"))
        return

    # ---- Metadata layer -------------------------------------------------------------------------
    tables.update(_stage(cache, "metadata", lambda: run_metadata_layer(canonical, settings)))
    tables.update(_stage(cache, "overlap_group", lambda: semantic_overlap_analysis(canonical, settings, emb_cache)))
    tables.update(_stage(cache, "overlap_node", lambda: node_overlap_analysis(canonical, settings, emb_cache)))

    # ---- Full-text layer ------------------------------------------------------------------------
    tables["documents_summary"] = docs.groupby("group").agg(
        n_docs=("doc_id", "size"), n_model_sample=("in_model_sample", "sum")).reset_index()
    emb = embed_documents(msd["doc_id"].tolist(), msd["text"].tolist(), settings["overlap"]["embedding_model"],
                          int(tcfg["doc_embedding_max_seq_length"]), store)

    topic_tables, topic_assign = _stage(cache, "topics", lambda: run_topic_analysis(msd, emb, settings))
    tables.update(topic_tables)
    tables["topic_document_assignments"] = topic_assign.merge(msd[["doc_id", "group", "organisation"]], on="doc_id")

    def _entities():
        ce = claim_level_entities(msd, settings, base_dir, cache)
        fe = gazetteer_entities(msd, ce, settings, cache)
        out = run_entity_analysis(msd, fe, topic_assign, settings, base_dir / "config" / "political_actors.csv")
        out["entity_claim_level_coverage"] = (ce.merge(msd[["doc_id", "group"]], on="doc_id")
                                              .drop_duplicates(["doc_id", "label"]).groupby(["group", "label"]).size()
                                              .div(msd.groupby("group").size(), level="group").rename("share_docs").reset_index())
        return out
    ent_tables = _stage(cache, "entities", _entities)
    actor_flags = ent_tables.pop("_actor_doc_flags")
    tables.update(ent_tables)
    tcfg["_base_dir"] = str(base_dir)
    if precompute == "export_sentiment":
        # inputs for GPU sentiment inference (tools/ov_infer.py sentiment)
        msd[["doc_id", "text"]].rename(columns={"doc_id": "id"}).to_parquet(cache / "sentiment_docs_input.parquet")
        cand = actor_candidate_sentences(msd, actor_flags, base_dir / "config" / "political_actors.csv")
        cand.to_parquet(cache / "actor_candidate_sentences.parquet")
        cand[["id", "sentence"]].rename(columns={"sentence": "text"}).to_parquet(cache / "sentiment_actor_input.parquet")
        print("exported", len(msd), "documents and", len(cand), "actor sentences")
        return

    lang_tables = _stage(cache, "language", lambda: run_language_analysis(msd, settings, base_dir, cache / "language_doc_metrics.parquet"))
    tables.update(lang_tables)
    if not stanza_out.exists():
        raise FileNotFoundError(f"Turkish POS output missing: run tools/stanza_turkish_pos.py to create {stanza_out}")
    tables.update(pos_tables(lang_tables["language_doc_metrics"], pd.read_parquet(stanza_out)))
    sent_tables = _stage(cache, "sentiment", lambda: run_sentiment_analysis(
        msd, actor_flags, settings, base_dir / "config" / "political_actors.csv", cache))
    tables.update(sent_tables)
    tables.update(_stage(cache, "semantic", lambda: run_semantic_clustering(msd, emb, settings)))

    frame = build_model_frame(msd, topic_assign, lang_tables["language_doc_metrics"], sent_tables["sentiment_docs"])
    tables.update(_stage(cache, "models", lambda: run_models(frame)))

    export_tables({k: v for k, v in tables.items() if not k.startswith("_")}, outs["tables"])
    write_run_manifest({
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": settings["random_seed"],
        "n_total_records": len(canonical),
        "n_documents": len(docs),
        "n_model_sample_documents": len(msd),
        "embedding_model": settings["overlap"]["embedding_model"],
        "ner_models": str(tcfg["ner_models"]),
        "sentiment_model": tcfg["sentiment_model"],
    }, outs["logs"])
    print("Pipeline completed.")
