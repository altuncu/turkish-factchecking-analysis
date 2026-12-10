"""Institutional differences after controlling for topic and period (RQ9).

Each outcome is regressed on the comparison group (reference: TR-IFCN), first without controls (M0), then with
topic fixed effects (M1) and with topic and publication-year fixed effects (M2). M2 excludes TR-State, which has
no publication dates; M1 is additionally estimated on the M2 sample (M1*) so that the effect of adding year can be
separated from the change of sample. Binary outcomes use linear probability models, which remain estimable under
the (quasi-)complete separation present in the data (e.g. TR-State rates every claim as false). Standard errors are
heteroskedasticity-robust (HC3). With few organisations per group, clustering by organisation is not reliable, so
group coefficients should be read as descriptive contrasts conditional on topic and year, not as causal effects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

OUTCOMES = [
    # name, column, sample restriction, description
    ("false_verdict", "is_false", "substantive", "P(verdict = false), percentage points"),
    ("rejected_verdict", "is_rejected", "substantive", "P(verdict = false or misleading), percentage points"),
    ("log_words", "log_words", "all", "log(1 + words in full text)"),
    # Turkish only: sentiment scores of the multilingual model are not comparable across languages
    ("sentiment_polarity", "polarity", "turkish", "sentiment polarity (p_pos - p_neg; Turkish only)"),
    ("atesman", "atesman", "turkish", "Ateşman readability (Turkish only)"),
    ("mattr", "mattr", "turkish", "MATTR (Turkish only)"),
]


def _fit(frame: pd.DataFrame, y: str, rhs: str):
    return smf.ols(f"{y} ~ {rhs}", data=frame).fit(cov_type="HC3")


def run_models(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    f = frame.copy()
    f["group"] = pd.Categorical(f["group"], categories=["TR-IFCN", "TR-nonIFCN", "TR-State", "EN-IFCN"])
    f["topic"] = f["topic"].astype("Int64").astype(str)
    f["year_c"] = f["year"].astype("Int64").astype(str)
    rows, fit_rows = [], []
    for name, col, restriction, desc in OUTCOMES:
        d = f.dropna(subset=[col])
        if restriction == "substantive":
            d = d[d["verdict_normalized"].isin(["true", "mixed", "misleading", "false", "unverifiable"])]
        elif restriction == "turkish":
            d = d[d["language"] == "tr"]
        scale = 100.0 if col in ("is_false", "is_rejected") else 1.0
        d = d.assign(_y=d[col] * scale)
        dated = d[d["year"].notna()]
        specs = [
            ("M0 group only", d, "C(group, Treatment('TR-IFCN'))"),
            ("M1 + topic", d, "C(group, Treatment('TR-IFCN')) + C(topic)"),
            ("M1* + topic (dated sample)", dated, "C(group, Treatment('TR-IFCN')) + C(topic)"),
            ("M2 + topic + year", dated, "C(group, Treatment('TR-IFCN')) + C(topic) + C(year_c)"),
        ]
        for spec, data, rhs in specs:
            if data["group"].nunique() < 2:
                continue
            m = _fit(data, "_y", rhs)
            ci = m.conf_int()
            for term in m.params.index:
                if not term.startswith("C(group"):
                    continue
                g = term.split("[T.")[-1].rstrip("]")
                if g not in set(data["group"].dropna().astype(str)):  # empty dummy of an absent group
                    continue
                rows.append({"outcome": name, "description": desc, "spec": spec, "group": g,
                             "coef": float(m.params[term]), "ci_low": float(ci.loc[term, 0]), "ci_high": float(ci.loc[term, 1]),
                             "p_value": float(m.pvalues[term]), "n": int(m.nobs)})
            fit_rows.append({"outcome": name, "spec": spec, "n": int(m.nobs), "r2": float(m.rsquared),
                             "groups": ",".join(sorted(data["group"].dropna().unique().astype(str)))})
    return {"models_group_effects": pd.DataFrame(rows), "models_fit": pd.DataFrame(fit_rows)}


def build_model_frame(docs: pd.DataFrame, topics: pd.DataFrame, lang: pd.DataFrame, sent: pd.DataFrame) -> pd.DataFrame:
    f = docs[docs["in_model_sample"]][["doc_id", "group", "organisation", "language", "year", "verdict_normalized"]]
    f = f.merge(topics, on="doc_id", how="left")
    f = f.merge(lang[["doc_id", "n_words", "atesman", "mattr"]], on="doc_id", how="left")
    f = f.merge(sent[["doc_id", "polarity"]], on="doc_id", how="left")
    f["is_false"] = (f["verdict_normalized"] == "false").astype(float)
    f["is_rejected"] = f["verdict_normalized"].isin(["false", "misleading"]).astype(float)
    f["log_words"] = np.log1p(f["n_words"])
    return f
