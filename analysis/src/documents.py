"""Document-level corpus for the full-text layer (title + full text)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_documents(df: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """One row per document: a report for FACTurk/FACTors (FACTors claims are de-duplicated by report),
    a refuted-claim entry for the DMM bulletins. Records with flagged claim extraction are excluded.

    `in_model_sample` marks the documents used by the model-based analyses (embeddings, topics, NER,
    sentiment): all Turkish documents and a stratified random sample of EN-IFCN reports (proportional
    to organisation size, with a per-organisation minimum) to limit volume imbalance and compute.
    """
    tcfg = settings["text"]
    x = df[df["claim_quality_flag"] == "ok"].copy()
    x["doc_id"] = np.where(x["source_dataset"] == "FACTors", x["report_id"], x["record_id"])
    docs = x.drop_duplicates("doc_id").copy()
    docs["language"] = np.where(docs["group"] == "EN-IFCN", "en", "tr")
    title = docs["title"].fillna("").astype(str).str.strip()
    body = docs["full_text"].fillna("").astype(str).str.strip()
    docs["text"] = np.where(title.str.len() > 0, title + ". " + body, body)
    docs = docs[body.str.len() > 0]

    rng = np.random.default_rng(settings["random_seed"])
    en = docs[docs["group"] == "EN-IFCN"]
    target, floor = int(tcfg["en_sample_size"]), int(tcfg["en_sample_min_per_org"])
    keep = []
    for org, sub in en.groupby("organisation"):
        n = max(min(len(sub), floor), int(round(len(sub) * target / len(en))))
        n = min(n, len(sub))
        keep.extend(rng.choice(sub["doc_id"].to_numpy(), size=n, replace=False).tolist())
    # The stratified EN sample is kept as `in_en_sample`; it is still used for the EN claim-level NER that
    # builds the entity gazetteer. With `en_full_text`, all EN-IFCN reports enter the full-text layer.
    docs["in_en_sample"] = (docs["group"] != "EN-IFCN") | docs["doc_id"].isin(set(keep))
    if tcfg.get("en_full_text", False):
        docs["in_model_sample"] = True
        docs["sample_weight"] = 1.0
    else:
        docs["in_model_sample"] = docs["in_en_sample"]
        # weight to re-project the EN sample onto the EN population of each organisation
        pop = en.groupby("organisation").size()
        smp = docs[docs["in_model_sample"] & (docs["group"] == "EN-IFCN")].groupby("organisation").size()
        w = (pop / smp).to_dict()
        docs["sample_weight"] = np.where(docs["group"] == "EN-IFCN", docs["organisation"].map(w).fillna(1.0), 1.0)
    cols = ["doc_id", "record_id", "report_id", "source_dataset", "group", "organisation", "language", "date", "year",
            "month", "title", "claim", "full_text", "text", "verdict_original", "verdict_normalized",
            "in_en_sample", "in_model_sample", "sample_weight"]
    return docs[cols].reset_index(drop=True)
