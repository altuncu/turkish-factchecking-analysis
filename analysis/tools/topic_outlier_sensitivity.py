"""Robustness of the topic results to the documents that HDBSCAN leaves unassigned (outliers).

Every outlier document is assigned to the topic whose centroid (mean normalised document embedding of the topic's
documents) is most similar to it, as in BERTopic's reduce_outliers with the "embeddings" strategy, but applied to the
fitted topic assignments of the main model so that no refit is needed. The topic tables are then recomputed and the
key results compared with the main model.

Run from the analysis directory after the pipeline:
    python tools/topic_outlier_sensitivity.py
Writes outputs_v3/tables/topic_outlier_sensitivity.csv.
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

from src.documents import build_documents  # noqa: E402
from src.harmonize import harmonize_all  # noqa: E402
from src.io_utils import load_settings, read_sources, resolve_path  # noqa: E402
from src.reporting import export_tables  # noqa: E402
from src.semantic_analysis import embed_documents  # noqa: E402
from src.topic_analysis import assignment_tables, event_windows  # noqa: E402


def reassign(topics: np.ndarray, emb: np.ndarray) -> np.ndarray:
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    ids = np.array(sorted(t for t in set(topics.tolist()) if t != -1))
    cent = np.vstack([emb[topics == t].mean(axis=0) for t in ids])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    out = topics.copy()
    idx = np.flatnonzero(topics == -1)
    for s in range(0, len(idx), 20000):
        chunk = idx[s:s + 20000]
        out[chunk] = ids[np.argmax(emb[chunk] @ cent.T, axis=1)]
    return out


def summary(tables: dict, variant: str) -> list[dict]:
    rows = []
    for r in tables["topic_outliers"].itertuples():
        rows.append({"variant": variant, "measure": "outlier_share", "item": r.group, "value": r.outlier_share})
    for r in tables["topic_group_jsd"].itertuples():
        rows.append({"variant": variant, "measure": "jsd", "item": f"{r.group_a} / {r.group_b}", "value": r.jsd,
                     "ci_low": r.ci_low, "ci_high": r.ci_high})
    for r in tables["topic_diversity"].query("level == 'group'").itertuples():
        rows.append({"variant": variant, "measure": "topic_entropy_norm", "item": r.group, "value": r.topic_entropy_norm})
    for r in tables["topic_event_summary"].itertuples():
        rows.append({"variant": variant, "measure": "event_peak_share", "item": f"{r.event} / {r.group}",
                     "value": r.post_peak_share, "pre_mean_share": r.pre_mean_share, "peak_offset_months": r.peak_offset_months})
    return rows


def main() -> None:
    settings = load_settings(BASE)
    cache = resolve_path(BASE, settings["output"]["cache_dir"])
    with (cache / "stage_topics.pkl").open("rb") as f:
        tables, assign = pickle.load(f)

    canon, _ = harmonize_all(read_sources(settings, BASE), resolve_path(BASE, settings["input"]["group_mapping_csv"]))
    canon["group"] = canon["group"].map(settings["groups"]["codes"])
    docs = build_documents(canon, settings)
    msd = docs[docs["in_model_sample"]].reset_index(drop=True)
    emb = embed_documents(msd["doc_id"].tolist(), msd["text"].tolist(), settings["overlap"]["embedding_model"],
                          int(settings["text"]["doc_embedding_max_seq_length"]), cache / "doc_embedding_store")

    x = msd.merge(assign, on="doc_id", how="left", validate="one_to_one")
    assert len(x) == len(msd) and x["topic"].notna().all()
    x["topic"] = reassign(x["topic"].to_numpy(dtype=int), emb)
    alt = assignment_tables(x, tables["topic_terms"], settings)
    alt.update(event_windows(alt["topic_monthly_distribution"], tables["topic_terms"], settings["text"]))

    out = pd.DataFrame(summary(tables, "main") + summary(alt, "outliers_reassigned"))
    export_tables({"topic_outlier_sensitivity": out}, resolve_path(BASE, settings["output"]["tables_dir"]))
    print(out.pivot_table(index=["measure", "item"], columns="variant", values="value").round(3).to_string())


if __name__ == "__main__":
    main()
