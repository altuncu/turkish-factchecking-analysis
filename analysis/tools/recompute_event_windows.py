"""Recompute the event-window tables from the cached topics stage without refitting the topic model.

Run from the analysis directory after changing the event settings (keywords, months, `event_exclude_topics`):
    python tools/recompute_event_windows.py
The cached stage pickle and the exported tables are updated in place.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from src.io_utils import load_settings, resolve_path  # noqa: E402
from src.reporting import export_tables  # noqa: E402
from src.topic_analysis import event_windows  # noqa: E402


def main() -> None:
    settings = load_settings(BASE)
    cache = resolve_path(BASE, settings["output"]["cache_dir"])
    tables_dir = resolve_path(BASE, settings["output"]["tables_dir"])
    stage = cache / "stage_topics.pkl"
    with stage.open("rb") as f:
        tables, assign = pickle.load(f)
    new = event_windows(tables["topic_monthly_distribution"], tables["topic_terms"], settings["text"])
    tables.update(new)
    with stage.open("wb") as f:
        pickle.dump((tables, assign), f)
    export_tables(new, tables_dir)
    print(new["topic_event_summary"].to_string(index=False))


if __name__ == "__main__":
    main()
