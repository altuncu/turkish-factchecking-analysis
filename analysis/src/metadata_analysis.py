"""Metadata layer: production/activity (1.1) and verdict distribution (1.2). Structured fields only."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .stats_utils import (chi2_independence, fisher_or_chi2, kruskal_test, pairwise_chi2, pairwise_mannwhitney,
                          robust_z, shannon_entropy, trend_test, wilson_ci)

# Verdict categories that carry a substantive judgement; "other" and "unlabelled" are reported
# in the distribution tables but excluded from tests, entropy and severity.
SUBSTANTIVE_VERDICTS = ["true", "mixed", "misleading", "false", "unverifiable"]

# Ordinal severity: higher = stronger rejection of the claim. "unverifiable" is not ordinal.
VERDICT_SEVERITY = {"true": 0, "mixed": 1, "misleading": 2, "false": 3}


def turkish_lower(text: str) -> str:
    return str(text).replace("I", "ı").replace("İ", "i").lower()


def clean_claim(text: str) -> str:
    if pd.isna(text):
        return ""
    t = turkish_lower(str(text)).strip()
    t = re.sub(r"[^\w\s]", "", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def _runs_of_zeros(series: pd.Series) -> list[int]:
    runs, cur = [], 0
    for v in series.to_numpy():
        if v == 0:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return runs


def production_analysis(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    # Production is counted in reports; TR-State has no usable publication dates and drops out of all
    # time-based measures (its volume is reported in the corpus summary).
    reports = df.dropna(subset=["date"]).drop_duplicates(subset=["report_id"])

    # Organisation-level volume and share of group production (all records, dated or not).
    vol = (
        df.groupby(["group", "organisation"], as_index=False)
        .agg(n_records=("record_id", "count"), n_reports=("report_id", "nunique"))
    )
    vol["share_of_group_records"] = vol["n_records"] / vol.groupby("group")["n_records"].transform("sum")
    vol["share_of_corpus_records"] = vol["n_records"] / vol["n_records"].sum()

    yearly = reports.groupby(["group", "year"], as_index=False).size().rename(columns={"size": "n_reports"})
    yearly["year"] = yearly["year"].astype(int)
    org_yearly = reports.groupby(["group", "organisation", "year"], as_index=False).size().rename(columns={"size": "n_reports"})
    org_yearly["year"] = org_yearly["year"].astype(int)
    active_orgs = reports.groupby(["group", "year"], as_index=False)["organisation"].nunique().rename(
        columns={"organisation": "n_active_orgs"})
    active_orgs["year"] = active_orgs["year"].astype(int)
    monthly = reports.groupby(["group", "month"]).size().rename("n_reports").reset_index().sort_values(["group", "month"])
    org_monthly_rows = []

    # Organisation activity: zero-filled monthly series between first and last publication month.
    rows, peaks, gaps = [], [], []
    for (grp, org), sub in reports.groupby(["group", "organisation"]):
        counts = sub.groupby("month").size()
        span = pd.period_range(counts.index.min(), counts.index.max(), freq="M").strftime("%Y-%m")
        s = counts.reindex(span, fill_value=0)
        for m, v in s.items():
            org_monthly_rows.append({"group": grp, "organisation": org, "month": m, "n_reports": int(v)})
        zero_runs = _runs_of_zeros(s)
        dormant = [r for r in zero_runs if r >= cfg["dormant_min_months"]]
        years_active = sub["year"].dropna().astype(int)
        rz = robust_z(s.to_numpy())
        for m, v, z in zip(s.index, s.to_numpy(), rz):
            if z >= cfg["peak_robust_z"] and v > 0:
                peaks.append({"level": "organisation", "group": grp, "organisation": org, "month": m,
                              "n_reports": int(v), "robust_z": float(z), "median_monthly": float(s.median())})
        # dormant spells with their start/end months
        cur_start, cur_len = None, 0
        for m, v in list(s.items()) + [("END", 1)]:
            if v == 0:
                cur_start = cur_start or m
                cur_len += 1
            else:
                if cur_len >= cfg["dormant_min_months"]:
                    gaps.append({"group": grp, "organisation": org, "start": cur_start, "months": cur_len})
                cur_start, cur_len = None, 0
        mean = s.mean()
        rows.append({
            "group": grp, "organisation": org, "first_month": span[0], "last_month": span[-1],
            "span_months": len(s), "n_reports": int(s.sum()),
            "active_years": int(years_active.nunique()), "first_year": int(years_active.min()), "last_year": int(years_active.max()),
            "mean_monthly": float(mean), "median_monthly": float(s.median()),
            "std_monthly": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
            "cv_monthly": float(s.std(ddof=1) / mean) if len(s) > 1 and mean > 0 else np.nan,
            "active_month_ratio": float((s > 0).mean()),
            "longest_gap_months": int(max(zero_runs)) if zero_runs else 0,
            "n_dormant_spells": len(dormant),
            "max_month": s.idxmax(), "max_month_reports": int(s.max()),
            "max_month_share": float(s.max() / s.sum()),
        })
    stability = pd.DataFrame(rows)

    # Group-level peaks (robust z on the zero-filled group monthly series) and trends on complete years.
    trend_rows = []
    for grp, sub in monthly.groupby("group"):
        span = pd.period_range(sub["month"].min(), sub["month"].max(), freq="M").strftime("%Y-%m")
        s = sub.set_index("month")["n_reports"].reindex(span, fill_value=0)
        for m, v, z in zip(s.index, s.to_numpy(), robust_z(s.to_numpy())):
            if z >= cfg["peak_robust_z"]:
                peaks.append({"level": "group", "group": grp, "organisation": "", "month": m, "n_reports": int(v),
                              "robust_z": float(z), "median_monthly": float(s.median())})
    last_complete = cfg["last_complete_year"]
    for (grp, org), sub in pd.concat([yearly.assign(organisation="(group)"), org_yearly]).groupby(["group", "organisation"]):
        lim = last_complete.get(grp, sub["year"].max())
        sub = sub[sub["year"] <= lim]
        # zero-fill years inside the span
        yrs = np.arange(sub["year"].min(), sub["year"].max() + 1) if len(sub) else np.array([])
        cnt = sub.set_index("year")["n_reports"].reindex(yrs, fill_value=0)
        trend_rows.append({"group": grp, "organisation": org, "from_year": int(yrs.min()) if len(yrs) else np.nan,
                           "to_year": int(yrs.max()) if len(yrs) else np.nan, **trend_test(yrs, cnt.to_numpy())})
        # recent trend: last five complete years
        rec = cnt[cnt.index > lim - 5]
        r = trend_test(rec.index.to_numpy(), rec.to_numpy())
        trend_rows[-1].update({"recent5_tau": r["kendall_tau"], "recent5_p": r["p_value"], "recent5_slope": r["theil_sen_slope"]})

    window = pd.period_range(cfg["common_window_start"], cfg["common_window_end"], freq="M").strftime("%Y-%m")
    win_rows, win_series = [], []
    for grp, sub in monthly.groupby("group"):
        s = sub.set_index("month")["n_reports"].reindex(window, fill_value=0)
        win_series.append(pd.DataFrame({"group": grp, "month": window, "n_reports": s.to_numpy()}))
        win_rows.append({
            "group": grp, "window": f"{window[0]} to {window[-1]}", "total_reports": int(s.sum()),
            "mean_monthly": float(s.mean()), "median_monthly": float(s.median()),
            "cv_monthly": float(s.std(ddof=1) / s.mean()) if s.mean() > 0 else np.nan,
            "zero_months": int((s == 0).sum()),
        })
    win_long = pd.concat(win_series, ignore_index=True)
    # Organisation-level monthly output within the window, comparable across groups of different size.
    org_m = pd.DataFrame(org_monthly_rows)
    org_win = org_m[org_m["month"].isin(window)]
    org_mean = org_win.groupby(["group", "organisation"], as_index=False)["n_reports"].mean().rename(
        columns={"n_reports": "mean_monthly_in_window"})
    test = kruskal_test(org_win, "n_reports", "group")
    pw = pairwise_mannwhitney(org_win, "n_reports", "group")

    return {
        "production_org_volume": vol,
        "production_yearly": yearly,
        "production_org_yearly": org_yearly,
        "production_active_orgs": active_orgs,
        "production_monthly": monthly,
        "production_org_monthly": org_m,
        "production_group_window": pd.DataFrame(win_rows),
        "production_org_window_mean": org_mean,
        "production_window_tests": pd.DataFrame([test] if test else []),
        "production_window_pairwise": pw,
        "production_trends": pd.DataFrame(trend_rows),
        "production_peaks": pd.DataFrame(peaks),
        "production_dormant_spells": pd.DataFrame(gaps),
        "organisation_stability": stability,
    }


def verdict_analysis(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    x = df.copy()

    dist = x.groupby(["group", "verdict_normalized"], as_index=False).size().rename(columns={"size": "n"})
    dist["share"] = dist["n"] / dist.groupby("group")["n"].transform("sum")
    org_dist = x.groupby(["group", "organisation", "verdict_normalized"], as_index=False).size().rename(columns={"size": "n"})
    org_dist["share"] = org_dist["n"] / org_dist.groupby("organisation")["n"].transform("sum")
    original = x.groupby(["source_dataset", "group", "organisation", "verdict_original", "verdict_normalized"],
                         dropna=False, as_index=False).size()

    subst = x[x["verdict_normalized"].isin(SUBSTANTIVE_VERDICTS)].copy()
    sub_dist = subst.groupby(["group", "verdict_normalized"], as_index=False).size().rename(columns={"size": "n"})
    sub_dist["share"] = sub_dist["n"] / sub_dist.groupby("group")["n"].transform("sum")

    ent_rows = []
    for g, sub in subst.groupby("group"):
        ent_rows.append({"level": "group", "group": g, "organisation": "", "n": len(sub),
                         "verdict_entropy": shannon_entropy(sub["verdict_normalized"].value_counts().to_numpy())})
    for (g, o), sub in subst.groupby(["group", "organisation"]):
        ent_rows.append({"level": "organisation", "group": g, "organisation": o, "n": len(sub),
                         "verdict_entropy": shannon_entropy(sub["verdict_normalized"].value_counts().to_numpy())})
    entropy = pd.DataFrame(ent_rows)

    # Propensity to classify claims as false, per organisation and group, with Wilson intervals.
    fr = []
    for keys, sub in list(subst.groupby(["group", "organisation"])) + [((g, "(group)"), s) for g, s in subst.groupby("group")]:
        k, n = int((sub["verdict_normalized"] == "false").sum()), len(sub)
        kr = int(sub["verdict_normalized"].isin(["false", "misleading"]).sum())
        lo, hi = wilson_ci(k, n)
        lor, hir = wilson_ci(kr, n)
        fr.append({"group": keys[0], "organisation": keys[1], "n": n, "share_false": k / n, "false_ci_low": lo,
                   "false_ci_high": hi, "share_rejected": kr / n, "rejected_ci_low": lor, "rejected_ci_high": hir})
    false_rates = pd.DataFrame(fr)

    omni = chi2_independence(subst, "group", "verdict_normalized")
    omni.update({"metric": "verdict_category", "test": "chi-square independence", "level": "group"})
    tr = subst[subst["group"].str.startswith("TR")]
    omni_org = chi2_independence(tr, "organisation", "verdict_normalized")
    omni_org.update({"metric": "verdict_category", "test": "chi-square independence", "level": "Turkish organisations"})
    pair_chi = pairwise_chi2(subst, "group", "verdict_normalized")
    # Fisher's exact test on false vs. not false where expected counts are small.
    fis = []
    groups = sorted(subst["group"].unique())
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            s2 = subst[subst["group"].isin([a, b])]
            tab = pd.crosstab(s2["group"], s2["verdict_normalized"] == "false")
            fis.append({"group_a": a, "group_b": b, "outcome": "false vs not false", **fisher_or_chi2(tab)})
    fisher = pd.DataFrame(fis)

    sev = subst[subst["verdict_normalized"].isin(VERDICT_SEVERITY)].copy()
    sev["severity"] = sev["verdict_normalized"].map(VERDICT_SEVERITY).astype(float)
    sev_summary = sev.groupby("group", as_index=False).agg(severity_mean=("severity", "mean"),
                                                          severity_median=("severity", "median"),
                                                          severity_std=("severity", "std"), n=("severity", "count"))
    sev_test = kruskal_test(sev, "severity", "group")
    sev_pairs = pairwise_mannwhitney(sev, "severity", "group")

    # Verdict composition by year (dated groups only), to separate group differences from period effects.
    by_year = subst.dropna(subset=["year"]).groupby(["group", "year", "verdict_normalized"], as_index=False).size()
    by_year["share"] = by_year["size"] / by_year.groupby(["group", "year"])["size"].transform("sum")
    by_year["year"] = by_year["year"].astype(int)

    tests = [omni, omni_org] + ([sev_test] if sev_test else [])
    return {
        "verdict_distribution": dist,
        "verdict_distribution_org": org_dist,
        "verdict_original_mapping": original,
        "verdict_distribution_substantive": sub_dist,
        "verdict_entropy": entropy,
        "verdict_false_rates": false_rates,
        "verdict_severity": sev_summary,
        "verdict_tests": pd.DataFrame(tests),
        "verdict_pairwise_chi2": pair_chi,
        "verdict_pairwise_false_fisher": fisher,
        "verdict_severity_pairwise": sev_pairs,
        "verdict_by_year": by_year,
    }


def run_metadata_layer(df: pd.DataFrame, settings: dict) -> dict[str, pd.DataFrame]:
    tables = {}
    tables.update(production_analysis(df, settings["production"]))
    tables.update(verdict_analysis(df))
    return tables
