"""Semantic similarity and institutional clustering (2.6) on document embeddings (title + lead)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage, leaves_list
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def exact_cosine_silhouette(emb: np.ndarray, labels: np.ndarray) -> float:
    """Exact mean silhouette (cosine distance) over all documents, in O(n x groups).

    For unit vectors, the mean cosine distance of x to the documents of group g is 1 - x . s_g / n_g, where s_g is
    the sum of the group's vectors; the document itself is excluded from its own group's mean.
    """
    groups = np.unique(labels)
    sums = {g: emb[labels == g].sum(axis=0) for g in groups}
    counts = {g: int((labels == g).sum()) for g in groups}
    sil = np.empty(len(emb))
    for g in groups:
        idx = np.flatnonzero(labels == g)
        X = emb[idx]
        n = counts[g]
        a = (n - 1 - (X @ sums[g] - (X * X).sum(axis=1))) / max(n - 1, 1)  # exclude self (distance 0)
        b = np.min(np.vstack([1 - X @ sums[h] / counts[h] for h in groups if h != g]), axis=0)
        sil[idx] = (b - a) / np.maximum(a, b)
    return float(sil.mean())


def run_semantic_clustering(docs: pd.DataFrame, emb: np.ndarray, settings: dict) -> dict[str, pd.DataFrame]:
    cfg = settings["text"]
    seed = settings["random_seed"]
    rng = np.random.default_rng(seed)
    x = docs.reset_index(drop=True)

    # Organisation-level embeddings (centroids) and pairwise cosine similarity.
    orgs = x.groupby(["group", "organisation"]).indices
    names = list(orgs.keys())
    cent = _unit(np.vstack([emb[idx].mean(axis=0) for idx in orgs.values()]))
    sim = cent @ cent.T
    labels = [g for g, _ in names]
    org_names = [o for _, o in names]
    sim_df = pd.DataFrame(sim, index=org_names, columns=org_names)
    sim_long = sim_df.stack().rename("cosine").reset_index().rename(columns={"level_0": "org_a", "level_1": "org_b"})
    og = dict(zip(org_names, labels))
    sim_long["group_a"], sim_long["group_b"] = sim_long["org_a"].map(og), sim_long["org_b"].map(og)

    dist = np.clip(1 - sim, 0, None)
    np.fill_diagonal(dist, 0)
    Z = linkage(squareform(dist, checks=False), method="average")
    order = leaves_list(Z)
    clusters = fcluster(Z, t=int(cfg["semantic_n_clusters"]), criterion="maxclust")
    org_table = pd.DataFrame({"group": labels, "organisation": org_names, "n_docs": [len(i) for i in orgs.values()],
                              "hclust_cluster": clusters, "dendrogram_order": np.argsort(order)})
    composition = org_table.groupby(["hclust_cluster", "group"]).size().rename("n_orgs").reset_index()
    linkage_df = pd.DataFrame(Z, columns=["left", "right", "distance", "size"])
    linkage_df["leaf_labels"] = ""  # labels are org_table order
    sil_org = silhouette_score(dist, labels, metric="precomputed")
    tr_mask = np.array([g != "EN-IFCN" for g in labels])
    sil_org_tr = silhouette_score(dist[np.ix_(tr_mask, tr_mask)], np.array(labels)[tr_mask], metric="precomputed")

    # Group-level similarity: centroid cosine and mean org-pair similarity.
    gcent = {g: _unit(emb[idx].mean(axis=0)) for g, idx in x.groupby("group").indices.items()}
    gl = []
    groups = settings["groups"]["order"]
    for i, a in enumerate(groups):
        for b in groups[i:]:
            pairs = sim_long[(sim_long["group_a"] == a) & (sim_long["group_b"] == b) & (sim_long["org_a"] != sim_long["org_b"])]
            gl.append({"group_a": a, "group_b": b, "centroid_cosine": float(gcent[a] @ gcent[b]),
                       "mean_org_pair_cosine": float(pairs["cosine"].mean()) if len(pairs) else np.nan,
                       "n_org_pairs": len(pairs) // (1 if a != b else 2)})
    group_sim = pd.DataFrame(gl)

    # Balanced document sample for document-level measures and the 2D map.
    k = int(cfg["semantic_umap_docs_per_group"])
    smp_idx = np.concatenate([rng.choice(idx, size=min(k, len(idx)), replace=False) for idx in x.groupby("group").indices.values()])
    se = emb[smp_idx]
    sg = x.loc[smp_idx, "group"].to_numpy()
    # Document-level measures on all documents: exact silhouette and k-nearest-neighbour group composition.
    all_g = x["group"].to_numpy()
    sil_doc = exact_cosine_silhouette(emb, all_g)
    trm = all_g != "EN-IFCN"
    sil_doc_tr = exact_cosine_silhouette(emb[trm], all_g[trm])

    # k-nearest-neighbour group composition (cosine), excluding the document itself; computed in chunks.
    kn = int(cfg["semantic_knn"])
    nn = np.empty((len(emb), kn), dtype=np.int64)
    for s in range(0, len(emb), 500):
        S = emb[s:s + 500] @ emb.T
        S[np.arange(len(S)), np.arange(s, s + len(S))] = -np.inf
        nn[s:s + 500] = np.argpartition(-S, kn, axis=1)[:, :kn]
    nb_groups = all_g[nn]
    comp = []
    for g in groups:
        rows = nb_groups[all_g == g]
        if not len(rows):
            continue
        for h in groups:
            comp.append({"group": g, "neighbour_group": h, "share": float((rows == h).mean()),
                         "baseline_share": float((all_g == h).mean())})
    knn = pd.DataFrame(comp)
    knn["ratio_to_baseline"] = knn["share"] / knn["baseline_share"]

    # Is TR-State closer to TR-IFCN or TR-nonIFCN? Bootstrap the difference in centroid cosine.
    idx_g = x.groupby("group").indices
    boot = []
    for _ in range(int(cfg["semantic_bootstrap"])):
        c = {g: _unit(emb[rng.choice(idx_g[g], size=len(idx_g[g]), replace=True)].mean(axis=0))
             for g in ["TR-State", "TR-IFCN", "TR-nonIFCN"]}
        boot.append((float(c["TR-State"] @ c["TR-IFCN"]), float(c["TR-State"] @ c["TR-nonIFCN"])))
    boot = np.array(boot)
    diff = boot[:, 0] - boot[:, 1]
    state_close = pd.DataFrame([{
        "cos_state_ifcn": float(gcent["TR-State"] @ gcent["TR-IFCN"]),
        "cos_state_nonifcn": float(gcent["TR-State"] @ gcent["TR-nonIFCN"]),
        "diff_ifcn_minus_nonifcn": float(gcent["TR-State"] @ gcent["TR-IFCN"] - gcent["TR-State"] @ gcent["TR-nonIFCN"]),
        "diff_ci_low": float(np.percentile(diff, 2.5)), "diff_ci_high": float(np.percentile(diff, 97.5)),
    }])

    from umap import UMAP
    xy = UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=seed).fit_transform(se)
    umap_df = pd.DataFrame({"doc_id": x.loc[smp_idx, "doc_id"].to_numpy(), "group": sg,
                            "organisation": x.loc[smp_idx, "organisation"].to_numpy(), "x": xy[:, 0], "y": xy[:, 1]})

    sil = pd.DataFrame([
        {"level": "organisation centroids", "groups": "all four", "silhouette": float(sil_org)},
        {"level": "organisation centroids", "groups": "Turkish only", "silhouette": float(sil_org_tr)},
        {"level": "documents (all)", "groups": "all four", "silhouette": float(sil_doc)},
        {"level": "documents (all)", "groups": "Turkish only", "silhouette": float(sil_doc_tr)},
    ])
    return {
        "semantic_org_similarity": sim_long,
        "semantic_org_table": org_table,
        "semantic_cluster_composition": composition,
        "semantic_linkage": linkage_df,
        "semantic_group_similarity": group_sim,
        "semantic_silhouette": sil,
        "semantic_knn_composition": knn,
        "semantic_state_closeness": state_close,
        "semantic_umap": umap_df,
    }
