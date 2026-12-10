from __future__ import annotations

import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from .metadata_analysis import SUBSTANTIVE_VERDICTS

REJECTED = {"false", "misleading"}
NOT_REJECTED = {"true", "mixed"}


def claim_texts_for_matching(df: pd.DataFrame, lowercase: bool) -> list[str]:
    """Claim texts as encoded for semantic matching.

    The embedding model is case-sensitive and the sources differ in capitalisation (e.g. Malumatfuruş and the DMM
    headings use title case), so claims are lower-cased before encoding: with Turkish rules (I -> ı, İ -> i) for
    FACTurk and DMM claims and standard rules for the English FACTors claims.
    """
    texts = df["claim"].fillna("").astype(str)
    if not lowercase:
        return texts.tolist()
    turkish = df["source_dataset"].isin(["FACTurk", "DMM"]).to_numpy()
    return [t.replace("I", "ı").replace("İ", "i").lower() if tr else t.lower() for t, tr in zip(texts, turkish)]


def embed_claims(df: pd.DataFrame, cfg: dict, cache_dir: Path) -> np.ndarray:
    return embed_texts(claim_texts_for_matching(df, bool(cfg.get("lowercase_claims", False))), cfg["embedding_model"],
                       int(cfg["embedding_batch_size"]), cache_dir, prefix="claim_embeddings")


def embed_texts(texts: list[str], model_name: str, batch_size: int, cache_dir: Path, prefix: str,
                max_seq_length: int | None = None, chunk: int = 20000) -> np.ndarray:
    tag = model_name + (f"|{max_seq_length}" if max_seq_length else "")

    def _key(items: list[str]) -> str:
        return hashlib.sha1((tag + "\n" + "\n".join(items)).encode("utf-8")).hexdigest()[:16]

    cache = cache_dir / f"{prefix}_{_key(texts)}.npy"
    if cache.exists():
        return np.load(cache)

    from sentence_transformers import SentenceTransformer

    model = None
    # Encoded in chunks with per-chunk caching keyed on the chunk's texts; tensors are converted
    # via tolist() because torch.Tensor.numpy() is unavailable when torch was built against NumPy 1.x.
    parts = []
    for s in range(0, len(texts), chunk):
        part_cache = cache_dir / f"{prefix}_chunk_{_key(texts[s:s + chunk])}.npy"
        if part_cache.exists():
            parts.append(np.load(part_cache))
            continue
        if model is None:
            model = SentenceTransformer(model_name, device="cpu")
            if max_seq_length:
                model.max_seq_length = max_seq_length
        t = model.encode(texts[s:s + chunk], batch_size=batch_size, show_progress_bar=True,
                         normalize_embeddings=True, convert_to_tensor=True)
        part = np.asarray(t.tolist(), dtype=np.float32)
        np.save(part_cache, part)
        parts.append(part)
    emb = np.vstack(parts)
    np.save(cache, emb)
    return emb


def embed_documents(doc_ids: list[str], texts: list[str], model_name: str, max_seq_length: int, store_dir: Path,
                    batch_size: int = 64, chunk: int = 2000) -> np.ndarray:
    """Document embeddings with a persistent store keyed by document id.

    Embeddings already in the store are reused; missing documents are encoded in chunks, and each chunk is
    saved as a separate part file immediately, so that a long run can be interrupted and resumed.
    """
    store_dir.mkdir(parents=True, exist_ok=True)
    known: dict[str, np.ndarray] = {}
    for part in sorted(store_dir.glob("part_*.npy")):
        ids = (store_dir / part.name.replace(".npy", ".ids")).read_text(encoding="utf-8").split("\n")
        arr = np.load(part)
        known.update(zip(ids, arr))
    missing = [i for i, d in enumerate(doc_ids) if d not in known]
    if missing:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device="cpu")
        model.max_seq_length = max_seq_length
        n_parts = len(list(store_dir.glob("part_*.npy")))
        for s in range(0, len(missing), chunk):
            idx = missing[s:s + chunk]
            t = model.encode([texts[i] for i in idx], batch_size=batch_size, show_progress_bar=False,
                             normalize_embeddings=True, convert_to_tensor=True)
            arr = np.asarray(t.tolist(), dtype=np.float32)
            name = f"part_{n_parts:05d}"
            np.save(store_dir / f"{name}.npy", arr)
            (store_dir / f"{name}.ids").write_text("\n".join(doc_ids[i] for i in idx), encoding="utf-8")
            n_parts += 1
            known.update(zip((doc_ids[i] for i in idx), arr))
            print(f"[embeddings] {min(s + chunk, len(missing))}/{len(missing)} new documents encoded", flush=True)
    return np.vstack([known[d] for d in doc_ids])


def _pair_search(ea: np.ndarray, eb: np.ndarray, chunk: int = 1024):
    """Best match in B for every row of A and best match in A for every row of B (cosine on unit vectors)."""
    row_max = np.full(len(ea), -1.0, dtype=np.float32)
    row_arg = np.zeros(len(ea), dtype=np.int64)
    col_max = np.full(len(eb), -1.0, dtype=np.float32)
    col_arg = np.zeros(len(eb), dtype=np.int64)
    for s in range(0, len(ea), chunk):
        sim = ea[s:s + chunk] @ eb.T
        row_arg[s:s + chunk] = sim.argmax(axis=1)
        row_max[s:s + chunk] = sim.max(axis=1)
        cm = sim.max(axis=0)
        ca = sim.argmax(axis=0) + s
        upd = cm > col_max
        col_max[upd] = cm[upd]
        col_arg[upd] = ca[upd]
    return row_max, row_arg, col_max, col_arg


def _verdict_agreement(pairs: pd.DataFrame) -> dict:
    p = pairs[pairs["verdict_a"].isin(SUBSTANTIVE_VERDICTS) & pairs["verdict_b"].isin(SUBSTANTIVE_VERDICTS)]
    out = {"n_pairs_verdict": len(p)}
    if p.empty:
        return out
    out["exact_agreement"] = float((p["verdict_a"] == p["verdict_b"]).mean())
    out["kappa_categorical"] = (
        float(cohen_kappa_score(p["verdict_a"], p["verdict_b"]))
        if p["verdict_a"].nunique() > 1 or p["verdict_b"].nunique() > 1 else np.nan
    )
    binary = p[p["verdict_a"].isin(REJECTED | NOT_REJECTED) & p["verdict_b"].isin(REJECTED | NOT_REJECTED)]
    out["n_pairs_binary"] = len(binary)
    if not binary.empty:
        ra = binary["verdict_a"].isin(REJECTED)
        rb = binary["verdict_b"].isin(REJECTED)
        out["binary_agreement"] = float((ra == rb).mean())
        out["share_a_rejected"] = float(ra.mean())
        out["share_b_rejected"] = float(rb.mean())
        out["kappa_binary"] = float(cohen_kappa_score(ra, rb)) if ra.nunique() > 1 and rb.nunique() > 1 else np.nan
    return out


def _timing(pairs: pd.DataFrame, window_days: int) -> dict:
    p = pairs.dropna(subset=["date_a", "date_b"])
    out = {"n_pairs_dated": len(p)}
    if p.empty:
        return out
    diff = (p["date_a"].dt.normalize() - p["date_b"].dt.normalize()).dt.days.to_numpy()
    out.update({
        "share_a_first": float((diff < 0).mean()),
        "share_b_first": float((diff > 0).mean()),
        "share_same_day": float((diff == 0).mean()),
        "median_diff_days_a_minus_b": float(np.median(diff)),
        "median_abs_diff_days": float(np.median(np.abs(diff))),
        "share_within_window": float((np.abs(diff) <= window_days).mean()),
    })
    nz = diff[diff != 0]
    if len(nz) >= 10:
        w = stats.wilcoxon(nz)
        out["wilcoxon_stat"] = float(w.statistic)
        out["wilcoxon_p"] = float(w.pvalue)
    ep = diff[np.abs(diff) <= window_days]
    out["n_pairs_episode"] = len(ep)
    if len(ep):
        out["episode_share_a_first"] = float((ep < 0).mean())
        out["episode_share_b_first"] = float((ep > 0).mean())
        out["episode_share_same_day"] = float((ep == 0).mean())
        out["episode_median_abs_diff_days"] = float(np.median(np.abs(ep)))
    return out


def semantic_overlap_analysis(df: pd.DataFrame, settings: dict, cache_dir: Path) -> dict[str, pd.DataFrame]:
    cfg = settings["overlap"]
    turkish = set(settings["groups"]["turkish"])
    x = df[(df["claim_quality_flag"] == "ok") & (df["claim"].fillna("").str.len() > 0)].reset_index(drop=True)
    emb = embed_claims(x, cfg, cache_dir)

    thresholds = sorted({float(cfg["primary_threshold"]), *map(float, cfg["sensitivity_thresholds"])})
    primary = float(cfg["primary_threshold"])
    rng = np.random.default_rng(settings["random_seed"])

    coverage_rows, pair_frames, timing_rows, agreement_rows = [], [], [], []
    groups = sorted(x["group"].unique())
    for a, b in combinations(groups, 2):
        if a not in turkish and b not in turkish:
            continue
        ia = np.flatnonzero(x["group"].to_numpy() == a)
        ib = np.flatnonzero(x["group"].to_numpy() == b)
        row_max, row_arg, col_max, col_arg = _pair_search(emb[ia], emb[ib])
        mutual = col_arg[row_arg] == np.arange(len(ia))

        for thr in thresholds:
            coverage_rows.append({
                "group_a": a, "group_b": b, "threshold": thr,
                "n_a": len(ia), "n_a_matched": int((row_max >= thr).sum()), "share_a_matched": float((row_max >= thr).mean()),
                "n_b": len(ib), "n_b_matched": int((col_max >= thr).sum()), "share_b_matched": float((col_max >= thr).mean()),
                "n_mutual_pairs": int((mutual & (row_max >= thr)).sum()),
            })

        sel = np.flatnonzero(mutual & (row_max >= primary))
        ra = x.iloc[ia[sel]].reset_index(drop=True)
        rb = x.iloc[ib[row_arg[sel]]].reset_index(drop=True)
        pairs = pd.DataFrame({
            "group_a": a, "group_b": b,
            "record_id_a": ra["record_id"], "record_id_b": rb["record_id"],
            "org_a": ra["organisation"], "org_b": rb["organisation"],
            "similarity": row_max[sel],
            "claim_a": ra["claim"], "claim_b": rb["claim"],
            "date_a": ra["date"], "date_b": rb["date"],
            "verdict_a": ra["verdict_normalized"], "verdict_b": rb["verdict_normalized"],
        })
        pair_frames.append(pairs)

        timing_rows.append({"group_a": a, "group_b": b, **_timing(pairs, int(cfg["episode_window_days"]))})
        agreement_rows.append({"group_a": a, "group_b": b, **_verdict_agreement(pairs)})

    all_pairs = pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame()
    k = int(cfg["validation_sample_per_pair"])
    sample = (
        all_pairs.groupby(["group_a", "group_b"], group_keys=False)
        .apply(lambda g: g.sample(n=min(k, len(g)), random_state=int(rng.integers(1e9))))
        if not all_pairs.empty else all_pairs
    )
    sim_summary = (
        all_pairs.groupby(["group_a", "group_b"], as_index=False)["similarity"].describe()
        if not all_pairs.empty else pd.DataFrame()
    )

    return {
        "semantic_overlap_coverage": pd.DataFrame(coverage_rows),
        "semantic_mutual_pairs": all_pairs,
        "semantic_pair_similarity": sim_summary,
        "semantic_validation_sample": sample,
        "response_timing": pd.DataFrame(timing_rows),
        "verdict_agreement": pd.DataFrame(agreement_rows),
    }
