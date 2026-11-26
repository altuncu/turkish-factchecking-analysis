import json
from pathlib import Path

import pandas as pd


def load_settings(base_dir: Path) -> dict:
    settings_path = base_dir / "config" / "settings.json"
    with settings_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(base_dir: Path, rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return (base_dir / rel_or_abs).resolve()


def ensure_output_dirs(settings: dict, base_dir: Path) -> dict:
    out = settings["output"]
    tables = resolve_path(base_dir, out["tables_dir"])
    logs = resolve_path(base_dir, out["logs_dir"])
    cache = resolve_path(base_dir, out["cache_dir"])
    tables.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    return {"tables": tables, "logs": logs, "cache": cache}


def read_sources(settings: dict, base_dir: Path) -> dict:
    inp = settings["input"]
    facturk_path = resolve_path(base_dir, inp["facturk_csv"])
    factors_path = resolve_path(base_dir, inp["factors_csv"])
    dmm_path = resolve_path(base_dir, inp["dmm_parquet"])

    facturk = pd.read_csv(facturk_path)
    factors = pd.read_csv(factors_path)
    dmm = pd.read_parquet(dmm_path)

    # Publication dates of Doğrula reports recovered from the report pages (tools/fetch_dogrula_dates.py)
    dates_path = resolve_path(base_dir, inp["dogrula_dates_csv"]) if inp.get("dogrula_dates_csv") else None
    dogrula_dates = pd.read_csv(dates_path) if dates_path is not None and dates_path.exists() else None

    return {
        "dogrula_dates": dogrula_dates,
        "facturk": facturk,
        "factors": factors,
        "dmm": dmm,
        "paths": {
            "facturk": facturk_path,
            "factors": factors_path,
            "dmm": dmm_path,
        },
    }
