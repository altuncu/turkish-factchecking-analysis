"""Recover the publication dates of Doğrula reports.

For Doğrula, the FACTurk date field holds the date of the last modification of a report (it equals the page's
schema.org "dateModified" / "article:modified_time"), and 380 reports have no date. The publication date is read from the schema.org "datePublished" field of each report page (one request per second).
Results are written to a supplementary CSV (url, date_published), which harmonize.py merges into FACTurk;
FACTurk.csv itself is not modified.

Usage:
    python tools/fetch_dogrula_dates.py all      <FACTurk.csv> <out.csv>   # all Doğrula reports
    python tools/fetch_dogrula_dates.py missing  <FACTurk.csv> <out.csv>   # reports without a date
    python tools/fetch_dogrula_dates.py validate <FACTurk.csv> <out.csv> [n] # dated reports, for comparison
"""
import re
import sys
import time

import pandas as pd
import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (academic research; completing missing publication dates of the FACTurk dataset)"}
PATTERN = re.compile(r'"datePublished"\s*:\s*"([^"]+)"')


def fetch(url: str) -> tuple[str | None, int | None]:
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
    except requests.RequestException as e:
        return None, None
    m = PATTERN.search(r.text) if r.ok else None
    return (m.group(1) if m else None), r.status_code


def main() -> None:
    mode, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
    df = pd.read_csv(src, usecols=["organisation", "url", "date_published"])
    d = df[df["organisation"] == "Doğrula"]
    if mode == "all":
        targets = d
    elif mode == "missing":
        targets = d[d["date_published"].isna()]
    else:
        n = int(sys.argv[4]) if len(sys.argv) > 4 else 15
        targets = d[d["date_published"].notna()].sample(n=n, random_state=42)
    rows = []
    for i, r in enumerate(targets.itertuples(index=False)):
        date, status = fetch(r.url)
        rows.append({"url": r.url, "date_published": date, "http_status": status,
                     "facturk_date": r.date_published})
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(targets)}", flush=True)
        time.sleep(1.0)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
    res = pd.DataFrame(rows)
    print(f"done: {res['date_published'].notna().sum()}/{len(res)} dates found -> {out}")


if __name__ == "__main__":
    main()
