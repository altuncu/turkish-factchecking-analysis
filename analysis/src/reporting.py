from __future__ import annotations

from pathlib import Path

import pandas as pd


def export_tables(tables: dict[str, pd.DataFrame], tables_dir: Path) -> None:
    for name, df in tables.items():
        csv_path = tables_dir / f"{name}.csv"
        tex_path = tables_dir / f"{name}.tex"

        if df is None:
            continue
        if not isinstance(df, pd.DataFrame):
            continue

        df.to_csv(csv_path, index=False, encoding="utf-8")

        # Keep latex compact and paper-friendly.
        if len(df) == 0:
            latex_df = pd.DataFrame({"note": ["No rows for this table in current run."]})
        else:
            latex_df = df.copy()
            if len(latex_df.columns) > 14:
                keep = list(latex_df.columns[:14])
                latex_df = latex_df[keep]
            if len(latex_df) > 120:
                latex_df = latex_df.head(120)

        with tex_path.open("w", encoding="utf-8") as f:
            try:
                f.write(latex_df.to_latex(index=False, escape=True))
            except Exception as exc:
                fallback = pd.DataFrame(
                    {
                        "note": [
                            "LaTeX export skipped due to environment dependency. See CSV table for full content."
                        ],
                        "error": [str(exc)],
                    }
                )
                f.write(fallback.to_string(index=False))


def write_run_manifest(manifest: dict, logs_dir: Path) -> None:
    out = logs_dir / "run_manifest.csv"
    pd.DataFrame([manifest]).to_csv(out, index=False, encoding="utf-8")
