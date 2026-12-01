from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

CANONICAL_COLUMNS = [
    "record_id",
    "report_id",
    "source_dataset",
    "organisation",
    "group",
    "author",
    "date",
    "year",
    "month",
    "title",
    "claim",
    "full_text",
    "verdict_original",
    "verdict_normalized",
    "claim_cluster",
    "claim_quality_flag",
]

# Harmonised verdict scheme shared by all three datasets.
# FACTurk and FACTors ship a dataset-level normalised rating; it is kept as given and only
# mapped onto the shared label set (including encoding variants such as "Yanliş"/"Yanliþ").
VERDICT_MAP = {
    "true": "true",
    "doğru": "true",
    "dogru": "true",
    "mixed": "mixed",
    "partially true": "mixed",
    "misleading": "misleading",
    "false": "false",
    "yanlış": "false",
    "yanliş": "false",
    "yanliþ": "false",
    "yanlis": "false",
    "unverifiable": "unverifiable",
    "other": "other",
}

# Study-level corrections of the dataset-level normalisation, keyed by the lower-cased original verdict.
# Doğruluk Payı's "Kısmen Yanlış" (partly false) is a graded label like FACTors' "partially true" and is
# therefore normalised as "mixed" (FACTurk assigns "False").
ORIGINAL_VERDICT_OVERRIDES = {
    "kısmen yanlış": "mixed",
}


def _normalize_verdict(rating, original) -> str:
    """Map the normalised ratings of FACTurk and FACTors, which share the same six-value scheme, onto common labels.

    FACTurk's "Mixed" corresponds to FACTors' "partially true" and its "Unknown" to "unverifiable" or "other"; orthographic or
    encoding variants of FACTurk labels (e.g. "Yanliş", "Dogru", lower-case "false") are mapped onto their values.
    """
    if pd.isna(rating) or str(rating).strip() == "":
        # a missing normalised value is filled from the original verdict (one FACTurk record)
        if pd.isna(original) or str(original).strip() == "":
            return "unlabelled"
        rating = original
    o = str(original).strip().lower() if not pd.isna(original) else ""
    if o in ORIGINAL_VERDICT_OVERRIDES:
        return ORIGINAL_VERDICT_OVERRIDES[o]
    t = str(rating).strip().lower()
    if t == "unknown":
        # "Unknown" is the counterpart of "unverifiable" when the organisation itself could not reach a verdict
        # (e.g. Teyit's "Sonuçlandırılamadı"); when the original verdict is the scraper's placeholder "Unknown",
        # no verdict was published and the record is "other" (cf. FACTors' "no rating found").
        o = str(original).strip().lower() if not pd.isna(original) else ""
        return "other" if o in ("", "unknown") else "unverifiable"
    return VERDICT_MAP.get(t, "other")


def _clean_text(text) -> str:
    if pd.isna(text):
        return ""
    t = str(text).replace("˿", " ")
    t = re.sub(r"\b\d+\s*—", " ", t)  # page-number artefacts in PDF-extracted bulletins
    t = re.sub(r"\s+", " ", t)
    return t.strip()


_DMM_HEADING = re.compile(r"“([^“”]{3,})”\s*(?:İddia|iddia|Şeklinde|Vaad|Paylaşım|Görüntü|Haber|İddialar)")


def _dmm_claim_heading(text: str) -> str:
    # DMM claim fields combine a quoted claim heading (e.g. “...” İddiası) with a templated
    # refutation; the heading alone is comparable to the headline-style claims of FACTurk.
    m = _DMM_HEADING.search(text)
    if m:
        return m.group(1).strip()
    first_sentence = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    return first_sentence[:300].strip()


def _dmm_entry_body(text: str) -> str:
    # The claim field continues after the heading with the verdict statement of the entry
    # (e.g. "... iddiası doğru değildir."), which belongs to the refutation text.
    m = _DMM_HEADING.search(text)
    if m:
        return re.sub(r"^\S*", "", text[m.end():]).strip()
    head = _dmm_claim_heading(text)
    return text[len(head):].strip() if text.startswith(head) else text


_DMM_TOC_SEPARATOR = re.compile(r"Bülteni|˿|\d+\s*—")
_DMM_TRAILING_PAGE = re.compile(r"(\s*\d+\s*—)+\s*$")
_DMM_HEADING_WORD = r"İddias[ıi]|İddiaları|İddialar\b"


def _strip_dmm_toc(text: str) -> str:
    # The record's own claim follows the last masthead, placeholder glyph, or page number.
    text = _DMM_TRAILING_PAGE.sub("", re.sub(r"\s+", " ", text))
    seps = list(_DMM_TOC_SEPARATOR.finditer(text))
    return text[seps[-1].end():].strip() if seps else text


def _standardize_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True, format="ISO8601")


def _add_time_columns(out: pd.DataFrame) -> pd.DataFrame:
    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.strftime("%Y-%m")
    return out


def _harmonize_facturk(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["record_id"] = "facturk-" + df["report_id"].astype(str)
    out["report_id"] = out["record_id"]
    out["source_dataset"] = "FACTurk"
    out["organisation"] = df["organisation"]
    out["author"] = df["author"]
    out["date"] = _standardize_dates(df["date_published"])
    out = _add_time_columns(out)
    out["title"] = df["title"].map(_clean_text)
    out["claim"] = df["claim"].map(_clean_text)
    out["full_text"] = df["content"].map(_clean_text)
    out["verdict_original"] = df["original_verdict"]
    out["verdict_normalized"] = [_normalize_verdict(r, o) for r, o in zip(df["normalised_rating"], df["original_verdict"])]
    out["claim_cluster"] = "facturk-" + df["claim_id_highconf"].astype(str)
    out["claim_quality_flag"] = "ok"
    return out


def _harmonize_factors(df: pd.DataFrame) -> pd.DataFrame:
    # FACTors is claim-level: one report (article_id) may contain several claims.
    out = pd.DataFrame()
    out["record_id"] = "factors-" + df["row_id"].astype(str)
    out["report_id"] = "factors-" + df["article_id"].astype(str)
    out["source_dataset"] = "FACTors"
    out["organisation"] = df["organisation"]
    out["author"] = df["author"]
    out["date"] = _standardize_dates(df["date_published"])
    out = _add_time_columns(out)
    out["title"] = df["title"].map(_clean_text)
    out["claim"] = df["claim"].map(_clean_text)
    out["full_text"] = df["content"].map(_clean_text)
    out["verdict_original"] = df["original_verdict"]
    out["verdict_normalized"] = [_normalize_verdict(r, o) for r, o in zip(df["normalised_rating"], df["original_verdict"])]
    out["claim_cluster"] = pd.NA
    out["claim_quality_flag"] = "ok"
    return out


def _harmonize_dmm(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["record_id"] = df["id"].astype(str)
    out["report_id"] = "dmm-bulletin-" + df["bulletin_number"].astype(str)
    out["source_dataset"] = "DMM"
    out["organisation"] = "T.C. Cumhurbaşkanlığı İletişim Başkanlığı - DMM"
    out["author"] = df["author"]
    # date_published in the DMM release reflects the collection date (March-April 2026),
    # not the bulletin publication date, so it is not usable for temporal analysis.
    out["date"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    out = _add_time_columns(out)
    # In the first record of some bulletin issues, the PDF-extracted claim field also contains the
    # issue's table of contents (the headings of the claims that follow as separate records).
    has_toc = df["claim"].fillna("").str.count("İddiası") > 1
    claim_raw = df["claim"].fillna("").where(~has_toc, df["claim"].fillna("").map(_strip_dmm_toc))
    entry = claim_raw.map(_clean_text)
    out["claim"] = entry.map(_dmm_claim_heading)
    out["title"] = out["claim"]
    out["full_text"] = (entry.map(_dmm_entry_body) + " " + df["fact_check"].map(_clean_text)).str.strip()
    out["verdict_original"] = df["rating_label"]
    out["verdict_normalized"] = [_normalize_verdict(r, r) for r in df["rating_label"]]
    out["claim_cluster"] = pd.NA
    unresolved = has_toc & ((claim_raw.str.count(_DMM_HEADING_WORD) > 1) | (claim_raw.str.len() < 15))
    out["claim_quality_flag"] = np.where(unresolved, "multi_claim_extraction", "ok")
    return out


def apply_group_mapping(df: pd.DataFrame, group_mapping_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    gm = pd.read_csv(group_mapping_csv)
    gm["organisation"] = gm["organisation"].astype(str).str.strip()
    gm["group"] = gm["group"].astype(str).str.strip()
    gm = gm.drop_duplicates(subset=["organisation"])

    out = df.copy()
    out["organisation"] = out["organisation"].astype(str).str.strip()
    out = out.merge(gm, on="organisation", how="left")

    unmapped = out[out["group"].isna()][["organisation", "source_dataset"]].drop_duplicates()
    return out, unmapped


def _correct_dogrula_dates(df: pd.DataFrame, raw_facturk: pd.DataFrame, dates: pd.DataFrame | None) -> pd.DataFrame:
    """Replace Doğrula dates by the publication dates read from the report pages.

    In FACTurk, the Doğrula date field holds the date of the last modification of a report (the page's
    schema.org dateModified), and 380 reports have no date; the schema.org datePublished is used instead.
    """
    if dates is None:
        return df
    pub = _standardize_dates(dates.dropna(subset=["date_published"]).set_index("url")["date_published"])
    urls = raw_facturk["url"].reset_index(drop=True)
    is_dogrula = (df["organisation"] == "Doğrula").to_numpy()
    new = urls.map(pub)
    mask = is_dogrula & new.notna().to_numpy()
    df = df.copy()
    df.loc[mask, "date"] = new[mask].to_numpy()
    df = _add_time_columns(df)
    return df


def harmonize_all(raw: dict, group_mapping_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    facturk = _harmonize_facturk(raw["facturk"])
    facturk = _correct_dogrula_dates(facturk, raw["facturk"], raw.get("dogrula_dates"))
    factors = _harmonize_factors(raw["factors"])
    dmm = _harmonize_dmm(raw["dmm"])

    all_df = pd.concat([facturk, factors, dmm], ignore_index=True)
    all_df, unmapped = apply_group_mapping(all_df, group_mapping_csv)

    for c in CANONICAL_COLUMNS:
        if c not in all_df.columns:
            all_df[c] = pd.NA

    all_df = all_df[CANONICAL_COLUMNS]
    return all_df, unmapped
