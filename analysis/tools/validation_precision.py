"""Precision of the semantic claim matches from the manual validation annotations.

Run from the analysis directory after the pipeline (and after annotating the top-up sample, tools/validation_topup.py):
    python tools/validation_precision.py
Uses the annotations in ../validation/overlap_validation_annotation.csv and, if present,
../validation/overlap_validation_annotation_topup.csv, restricted to pairs that are node-level MNN pairs in the current
pipeline output. The same-claim judgements do not depend on how claims are encoded, so earlier annotations are reused.

Within each combination of groups, precision is the stratum-weighted share of decidable pairs referring to the same
claim, with the strata (pairs retained from the earlier encoding and newly matched pairs) taken from
../validation/overlap_validation_strata.csv; the 95% interval is the Wilson interval of the pooled annotated pairs,
which are allocated to the strata approximately in proportion to their sizes. The overall precision weights the
combinations by their current number of node-level MNN pairs.

Writes ../validation/overlap_validation_precision.csv and ../validation/overlap_validation_precision_by_similarity.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from src.io_utils import load_settings, resolve_path  # noqa: E402

VALIDATION = BASE.parent / "validation"
BANDS = [(0.86, 0.88), (0.88, 0.90), (0.90, 0.95), (0.95, 1.0001)]


def wilson(k: int, n: int) -> tuple[float, float]:
    return proportion_confint(k, n, method="wilson") if n else (np.nan, np.nan)


def key(df: pd.DataFrame) -> list[frozenset]:
    return [frozenset(p) for p in zip(df.record_id_a, df.record_id_b)]


def main() -> None:
    settings = load_settings(BASE)
    pairs = pd.read_csv(resolve_path(BASE, settings["output"]["tables_dir"]) / "overlap_node_pairs.csv")
    pairs["k"] = key(pairs)
    pairs["combo"] = [" / ".join(sorted(p)) for p in zip(pairs.group_a, pairs.group_b)]

    files = [VALIDATION / "overlap_validation_annotation.csv", VALIDATION / "overlap_validation_annotation_topup.csv"]
    ann = pd.concat([pd.read_csv(f, encoding="utf-8-sig", dtype={"same_claim": str}) for f in files if f.exists()],
                    ignore_index=True)
    ann["k"] = key(ann)
    ann = ann.drop_duplicates("k")
    cur = pairs[["k", "combo", "similarity"]].merge(ann[["k", "same_claim"]], on="k", how="inner")
    cur["same_claim"] = cur.same_claim.fillna("").astype(str).str.strip()
    missing = int((cur.same_claim == "").sum())
    if missing:
        print(f"WARNING: {missing} sampled pairs are not annotated yet")

    strata_path = VALIDATION / "overlap_validation_strata.csv"
    strata = pd.read_csv(strata_path) if strata_path.exists() else None
    old_keys = set()
    prev = VALIDATION / "overlap_node_pairs_before_lowercasing.csv"
    if prev.exists():
        old_keys = set(key(pd.read_csv(prev)))
    cur["stratum"] = np.where(cur.k.isin(old_keys), "retained", "new")

    # Stratified bootstrap: resample the annotated pairs within each stratum of each combination and recompute the
    # stratum-weighted precision, so that the intervals match the weighted estimator.
    rng = np.random.default_rng(int(settings["random_seed"]))
    B = 10000
    rows, boots = [], {}
    n_pairs = pairs.groupby("combo").size()
    for combo, g in cur.groupby("combo"):
        d = g[g.same_claim.isin(["0", "1"])]
        y = (d.same_claim == "1").astype(int).to_numpy()
        st = d.stratum.to_numpy()
        k, n = int(y.sum()), len(d)
        w = (strata[strata.combo == combo].set_index("stratum").n_pairs if strata is not None
             else pd.Series({"retained": 1.0, "new": 0.0}))
        present = [s for s in ("retained", "new") if (st == s).any()]
        ws = np.array([float(w.get(s, 0)) for s in present])
        ws = ws / ws.sum() if ws.sum() > 0 else np.full(len(present), 1 / len(present))
        p = float(sum(wi * y[st == s].mean() for wi, s in zip(ws, present)))
        draws = np.zeros(B)
        for wi, s in zip(ws, present):
            ys = y[st == s]
            draws += wi * rng.choice(ys, size=(B, len(ys)), replace=True).mean(axis=1)
        boots[combo] = draws
        lo, hi = np.percentile(draws, [2.5, 97.5])
        a, b = combo.split(" / ")
        rows.append({"group_a": a, "group_b": b, "n_annotated": n, "n_same": k, "n_unsure": int((g.same_claim == "?").sum()),
                     "n_mnn_pairs": int(n_pairs[combo]), "precision": p, "ci_low": lo, "ci_high": hi})
    prec = pd.DataFrame(rows)
    dec = cur[cur.same_claim.isin(["0", "1"])]
    k, n = int((dec.same_claim == "1").sum()), len(dec)
    lo, hi = wilson(k, n)
    v = prec.dropna(subset=["precision"])
    weighted = float((v.precision * v.n_mnn_pairs).sum() / v.n_mnn_pairs.sum())
    wsum = sum(n_pairs[c] for c in boots)
    wdraws = sum(boots[c] * n_pairs[c] for c in boots) / wsum
    wlo, whi = np.percentile(wdraws, [2.5, 97.5])
    prec = pd.concat([prec, pd.DataFrame([{"group_a": "All", "group_b": "unweighted / weighted", "n_annotated": n,
                                           "n_same": k, "n_unsure": int((cur.same_claim == "?").sum()), "n_mnn_pairs": int(len(pairs)),
                                           "precision": k / n, "ci_low": lo, "ci_high": hi,
                                           "precision_weighted": weighted, "weighted_ci_low": wlo,
                                           "weighted_ci_high": whi}])], ignore_index=True)
    prec.to_csv(VALIDATION / "overlap_validation_precision.csv", index=False)
    print(prec.round(3).to_string(index=False))

    d = dec.copy()
    d["y"] = (d.same_claim == "1").astype(int)
    state = d.combo.str.contains("TR-State")
    brows = []
    for lo_b, hi_b in BANDS:
        row = {"band": f"{lo_b:.2f}-{min(hi_b, 1):.2f}"}
        for label, sub in (("all", d), ("excl_state", d[~state])):
            s = sub[(sub.similarity >= lo_b) & (sub.similarity < hi_b)]
            kk, nn = int(s.y.sum()), len(s)
            l2, h2 = wilson(kk, nn)
            row.update({f"n_{label}": nn, f"precision_{label}": kk / nn if nn else np.nan,
                        f"ci_low_{label}": l2, f"ci_high_{label}": h2})
        brows.append(row)
    bands = pd.DataFrame(brows)
    bands.to_csv(VALIDATION / "overlap_validation_precision_by_similarity.csv", index=False)
    print(bands.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
