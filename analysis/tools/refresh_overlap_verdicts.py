"""Re-attach the current normalised verdicts to the cached overlap stages without repeating the pair search.

The MNN pair search does not depend on verdicts, but recomputing it can swap a few near-tied pairs (similarities
differ by ~1e-7 between runs because of floating-point summation order), which would detach the published pairs
from the manual validation annotations. After a change to the verdict normalisation, run from the analysis directory:
    python tools/refresh_overlap_verdicts.py
and then `python run_pipeline.py` to export the tables. The stage pickles `stage_overlap_group.pkl` and
`stage_overlap_node.pkl` are updated in place; their pairs, clusters, and samples are kept unchanged.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from src.harmonize import harmonize_all  # noqa: E402
from src.io_utils import load_settings, read_sources, resolve_path  # noqa: E402
from src.semantic_analysis import _verdict_agreement  # noqa: E402

PAIR_TABLES = ["semantic_mutual_pairs", "semantic_validation_sample", "overlap_node_pairs", "overlap_validation_sample"]


def _remap_pairs(df: pd.DataFrame, verdict: pd.Series) -> int:
    changed = 0
    for side in ("a", "b"):
        new = df[f"record_id_{side}"].map(verdict)
        if new.isna().any():
            raise KeyError(f"{int(new.isna().sum())} record ids not found in the harmonised data")
        changed += int((new != df[f"verdict_{side}"]).sum())
        df[f"verdict_{side}"] = new.to_numpy()
    return changed


def _agreement(old: pd.DataFrame, pairs: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for _, r in old.iterrows():
        sel = pairs
        for k in keys:
            sel = sel[sel[k] == r[k]]
        rows.append({**{k: r[k] for k in keys}, **_verdict_agreement(sel)})
    return pd.DataFrame(rows)


def main() -> None:
    settings = load_settings(BASE)
    cache = resolve_path(BASE, settings["output"]["cache_dir"])
    raw = read_sources(settings, BASE)
    canonical, _ = harmonize_all(raw, resolve_path(BASE, settings["input"]["group_mapping_csv"]))
    verdict = canonical.set_index("record_id")["verdict_normalized"]

    for name, keys, agr in [("overlap_group", ["group_a", "group_b"], "verdict_agreement"),
                            ("overlap_node", ["node_a", "node_b"], "overlap_node_agreement")]:
        path = cache / f"stage_{name}.pkl"
        with path.open("rb") as f:
            tables = pickle.load(f)
        for t in PAIR_TABLES:
            if t in tables:
                print(f"{name}/{t}: {_remap_pairs(tables[t], verdict)} verdicts changed")
        if "overlap_cluster_records" in tables:
            cr = tables["overlap_cluster_records"]
            new = cr["record_id"].map(verdict)
            print(f"{name}/overlap_cluster_records: {int((new != cr['verdict_normalized']).sum())} verdicts changed")
            cr["verdict_normalized"] = new.to_numpy()
        pairs = tables["semantic_mutual_pairs" if name == "overlap_group" else "overlap_node_pairs"]
        tables[agr] = _agreement(tables[agr], pairs, keys)
        with path.open("wb") as f:
            pickle.dump(tables, f)


if __name__ == "__main__":
    main()
