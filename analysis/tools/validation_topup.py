"""Draw a top-up sample of node-level MNN claim pairs for manual validation after a change of the claim encoding.

The current pairs of each combination of groups are split into pairs that were already matched before the change
(retained; the earlier validation sample is a random sample of the earlier pairs and hence of the retained ones) and
newly matched pairs. Each combination receives about 25 annotated pairs, allocated to the two strata in proportion to
their sizes; existing annotations of retained pairs are reused, and the remainder is drawn at random. Combinations
with at most 25 pairs are annotated in full.

Run from the analysis directory:
    python tools/validation_topup.py <earlier overlap_node_pairs.csv>
Writes ../validation/overlap_validation_annotation_topup.csv (same columns as the main annotation file; fill in
`same_claim` with 1, 0, or ?) and ../validation/overlap_validation_strata.csv (stratum sizes used for weighting).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from src.io_utils import load_settings, resolve_path  # noqa: E402

VALIDATION = BASE.parent / "validation"
TARGET = 25
COLUMNS = ["pair_id", "group_a", "group_b", "similarity", "claim_a", "claim_b", "verdict_a", "verdict_b",
           "record_id_a", "record_id_b", "same_claim", "note"]


def key(df: pd.DataFrame) -> list[frozenset]:
    return [frozenset(p) for p in zip(df.record_id_a, df.record_id_b)]


def main(earlier_pairs: Path) -> None:
    settings = load_settings(BASE)
    rng = np.random.default_rng(int(settings["random_seed"]))
    cur = pd.read_csv(resolve_path(BASE, settings["output"]["tables_dir"]) / "overlap_node_pairs.csv")
    old = pd.read_csv(earlier_pairs)
    ann = pd.read_csv(VALIDATION / "overlap_validation_annotation.csv", encoding="utf-8-sig", dtype=str)

    cur["k"] = key(cur)
    cur["combo"] = [" / ".join(sorted(p)) for p in zip(cur.group_a, cur.group_b)]
    cur["stratum"] = np.where(cur.k.isin(set(key(old))), "retained", "new")
    annotated = set(key(ann))
    cur["annotated"] = cur.k.isin(annotated)

    picks, strata = [], []
    for combo, g in cur.groupby("combo", sort=True):
        n_total = len(g)
        for stratum, s in g.groupby("stratum"):
            target = len(s) if n_total <= TARGET else int(round(TARGET * len(s) / n_total))
            have = int(s.annotated.sum())
            pool = s[~s.annotated]
            need = min(max(target - have, 0), len(pool))
            if need:
                picks.append(pool.iloc[rng.choice(len(pool), size=need, replace=False)])
            strata.append({"combo": combo, "stratum": stratum, "n_pairs": len(s), "n_annotated_before": have,
                           "n_topup": need})
    top = pd.concat(picks).sort_values(["combo", "stratum", "similarity"], ascending=[True, True, False])
    start = int(pd.to_numeric(ann.pair_id).max()) + 1
    top = top.assign(pair_id=range(start, start + len(top)), same_claim="", note="",
                     similarity=top.similarity.round(3))[COLUMNS]
    top.to_csv(VALIDATION / "overlap_validation_annotation_topup.csv", index=False, encoding="utf-8-sig")
    st = pd.DataFrame(strata)
    st.to_csv(VALIDATION / "overlap_validation_strata.csv", index=False)
    print(st.to_string(index=False))
    print(f"\n{len(top)} pairs to annotate in validation/overlap_validation_annotation_topup.csv")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
