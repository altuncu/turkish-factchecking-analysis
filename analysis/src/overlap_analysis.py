"""Claim overlap (1.3) and temporal response (1.4) at organisation level.

Nodes are the Turkish organisations (including TR-State) and the English reference group as a single
aggregated node (EN-IFCN), so that overlap within and across the Turkish groups can be resolved by organisation.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .metadata_analysis import clean_claim
from .semantic_analysis import _pair_search, _timing, _verdict_agreement, embed_claims
from .stats_utils import kruskal_test, pairwise_mannwhitney


class _UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _nodes(x: pd.DataFrame) -> pd.Series:
    return np.where(x["group"] == "EN-IFCN", "EN-IFCN", x["organisation"])


def node_overlap_analysis(df: pd.DataFrame, settings: dict, emb_cache: Path) -> dict[str, pd.DataFrame]:
    cfg = settings["overlap"]
    x = df[(df["claim_quality_flag"] == "ok") & (df["claim"].fillna("").str.len() > 0)].reset_index(drop=True)
    emb = embed_claims(x, cfg, emb_cache)
    x["node"] = _nodes(x)
    x["claim_raw"] = x["claim"].fillna("").str.strip()
    x["claim_norm"] = x["claim"].map(clean_claim)
    thresholds = sorted({float(cfg["primary_threshold"]), *map(float, cfg["sensitivity_thresholds"])})
    primary = float(cfg["primary_threshold"])
    min_len = int(cfg["exact_min_len"])

    node_group = x.drop_duplicates("node").set_index("node")["group"]
    nodes = sorted(x["node"].unique(), key=lambda n: (settings["groups"]["order"].index(node_group[n]), n))
    idx = {n: np.flatnonzero(x["node"].to_numpy() == n) for n in nodes}

    cov_rows, pair_frames, exact_rows = [], [], []
    uf = _UnionFind(len(x))
    for a, b in combinations(nodes, 2):
        ia, ib = idx[a], idx[b]
        # exact (raw) and normalised exact matches
        for kind, col in [("raw", "claim_raw"), ("normalised", "claim_norm")]:
            sa = set(t for t in x.loc[ia, col] if len(t) >= min_len)
            sb = set(t for t in x.loc[ib, col] if len(t) >= min_len)
            exact_rows.append({"node_a": a, "node_b": b, "match_type": kind, "shared_claims": len(sa & sb),
                               "jaccard": len(sa & sb) / len(sa | sb) if sa | sb else np.nan})
        row_max, row_arg, col_max, col_arg = _pair_search(emb[ia], emb[ib])
        mutual = col_arg[row_arg] == np.arange(len(ia))
        for thr in thresholds:
            cov_rows.append({
                "node_a": a, "group_a": node_group[a], "node_b": b, "group_b": node_group[b], "threshold": thr,
                "n_a": len(ia), "share_a_matched": float((row_max >= thr).mean()),
                "n_b": len(ib), "share_b_matched": float((col_max >= thr).mean()),
                "n_mutual_pairs": int((mutual & (row_max >= thr)).sum()),
                "overlap_coefficient": int((mutual & (row_max >= thr)).sum()) / min(len(ia), len(ib)),
            })
        sel = np.flatnonzero(mutual & (row_max >= primary))
        ga, gb = ia[sel], ib[row_arg[sel]]
        for i, j in zip(ga, gb):
            uf.union(int(i), int(j))
        ra, rb = x.iloc[ga].reset_index(drop=True), x.iloc[gb].reset_index(drop=True)
        pair_frames.append(pd.DataFrame({
            "node_a": a, "node_b": b, "group_a": node_group[a], "group_b": node_group[b],
            "record_id_a": ra["record_id"], "record_id_b": rb["record_id"], "similarity": row_max[sel],
            "claim_a": ra["claim"], "claim_b": rb["claim"], "date_a": ra["date"], "date_b": rb["date"],
            "verdict_a": ra["verdict_normalized"], "verdict_b": rb["verdict_normalized"],
        }))
    pairs = pd.concat(pair_frames, ignore_index=True)
    coverage = pd.DataFrame(cov_rows)

    # Agreement per node pair with enough pairs.
    agr = []
    for (a, b), s in pairs.groupby(["node_a", "node_b"]):
        if len(s) >= int(cfg["min_pairs_for_agreement"]):
            agr.append({"node_a": a, "node_b": b, **_verdict_agreement(s)})
    agreement = pd.DataFrame(agr)

    # Claim clusters: connected components of MNN edges across nodes.
    x["cluster"] = [uf.find(i) for i in range(len(x))]
    csize = x.groupby("cluster").agg(n_records=("record_id", "size"), n_nodes=("node", "nunique"),
                                     n_groups=("group", "nunique"))
    x = x.merge(csize, left_on="cluster", right_index=True)
    multi = x[x["n_nodes"] >= 2]
    node_multi = x.groupby(["group", "node"], as_index=False).agg(
        n_claims=("record_id", "size"), n_multi=("n_nodes", lambda s: int((s >= 2).sum())))
    node_multi["share_multi_investigated"] = node_multi["n_multi"] / node_multi["n_claims"]
    group_multi = x.groupby("group", as_index=False).agg(n_claims=("record_id", "size"),
                                                         n_multi=("n_nodes", lambda s: int((s >= 2).sum())),
                                                         n_multi_group=("n_groups", lambda s: int((s >= 2).sum())))
    group_multi["share_multi_investigated"] = group_multi["n_multi"] / group_multi["n_claims"]
    group_multi["share_cross_group"] = group_multi["n_multi_group"] / group_multi["n_claims"]
    cluster_dist = (
        csize[csize["n_nodes"] >= 2].groupby("n_nodes").size().rename("n_clusters").reset_index()
    )
    cluster_records = multi[["cluster", "n_nodes", "n_records", "record_id", "node", "group", "date", "claim",
                             "verdict_normalized"]]

    # Temporal response on clusters (dated records only; TR-State has no dates).
    resp = temporal_response(multi, int(cfg["episode_window_days"]))

    k = int(cfg["validation_sample_per_pair"])
    sample = pairs.groupby(["node_a", "node_b"], group_keys=False).apply(
        lambda g: g.sample(n=min(k, len(g)), random_state=settings["random_seed"]))

    exact = pd.DataFrame(exact_rows)
    return {
        "overlap_node_coverage": coverage,
        "overlap_node_exact": exact,
        "overlap_node_pairs": pairs,
        "overlap_node_agreement": agreement,
        "overlap_multi_by_node": node_multi,
        "overlap_multi_by_group": group_multi,
        "overlap_cluster_size": cluster_dist,
        "overlap_cluster_records": cluster_records,
        "overlap_validation_sample": sample,
        **resp,
    }


def temporal_response(multi: pd.DataFrame, window_days: int) -> dict[str, pd.DataFrame]:
    d = multi.dropna(subset=["date"]).copy()
    d["day"] = d["date"].dt.tz_convert(None).dt.normalize()
    # keep clusters with at least two dated nodes
    nn = d.groupby("cluster")["node"].nunique()
    d = d[d["cluster"].isin(nn[nn >= 2].index)]
    # one record per node and cluster: the node's earliest verification
    d = d.sort_values("day").drop_duplicates(["cluster", "node"])
    first = d.groupby("cluster")["day"].transform("min")
    span = d.groupby("cluster")["day"].transform("max") - first
    d["lag_days"] = (d["day"] - first).dt.days
    d["is_first"] = d["lag_days"] == 0
    n_first = d.groupby("cluster")["is_first"].transform("sum")
    d["first_credit"] = np.where(d["is_first"], 1.0 / n_first, 0.0)
    d["episode"] = span.dt.days <= window_days

    def _summ(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        out = frame.groupby(keys).agg(
            n_clusters=("cluster", "nunique"),
            first_share=("first_credit", "mean"),
            n_follow=("is_first", lambda s: int((~s).sum())),
        ).reset_index()
        fol = frame[~frame["is_first"]].groupby(keys)["lag_days"].agg(
            follow_lag_median="median", follow_lag_mean="mean",
            follow_within_1d=lambda s: float((s <= 1).mean()),
            follow_within_7d=lambda s: float((s <= 7).mean()),
            follow_within_30d=lambda s: float((s <= 30).mean())).reset_index()
        return out.merge(fol, on=keys, how="left")

    rows = []
    for scope, frame in [("all", d), ("episode", d[d["episode"]])]:
        for level, keys in [("group", ["group"]), ("node", ["group", "node"])]:
            s = _summ(frame, keys)
            s.insert(0, "scope", scope)
            s.insert(1, "level", level)
            rows.append(s)
    summary = pd.concat(rows, ignore_index=True)

    follow = d[~d["is_first"]]
    tests = []
    for scope, frame in [("all", follow), ("episode", follow[follow["episode"]])]:
        t = kruskal_test(frame, "lag_days", "group")
        if t:
            tests.append({"scope": scope, **t})
    pw = pd.concat([pairwise_mannwhitney(follow, "lag_days", "group").assign(scope="all"),
                    pairwise_mannwhitney(follow[follow["episode"]], "lag_days", "group").assign(scope="episode")],
                   ignore_index=True)
    return {
        "response_cluster_records": d[["cluster", "node", "group", "day", "lag_days", "is_first", "first_credit", "episode"]],
        "response_summary": summary,
        "response_tests": pd.DataFrame(tests),
        "response_pairwise": pw,
    }
