from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def epsilon_squared_kruskal(h_stat: float, n: int) -> float:
    # Tomczak & Tomczak (2014) formulation: H / ((n^2 - 1) / (n + 1)) = H / (n - 1)
    return float(h_stat / (n - 1)) if n > 1 else np.nan


def cliffs_delta_from_u(u: float, n_a: int, n_b: int) -> float:
    # delta = P(X > Y) - P(X < Y) = 2U / (n_a n_b) - 1, with U the Mann-Whitney statistic of sample a.
    return float(2.0 * u / (n_a * n_b) - 1.0)


def kruskal_test(df: pd.DataFrame, value_col: str, group_col: str) -> dict | None:
    subset = df[[value_col, group_col]].dropna()
    groups = [g[value_col].to_numpy() for _, g in subset.groupby(group_col)]
    groups = [g for g in groups if len(g) >= 3]
    if len(groups) < 2:
        return None
    h_stat, p_val = stats.kruskal(*groups)
    n = int(sum(len(g) for g in groups))
    return {
        "metric": value_col,
        "test": "Kruskal-Wallis",
        "statistic": float(h_stat),
        "df": len(groups) - 1,
        "p_value": float(p_val),
        "effect_size": epsilon_squared_kruskal(float(h_stat), n),
        "effect_name": "epsilon_squared",
        "n": n,
    }


def pairwise_mannwhitney(df: pd.DataFrame, value_col: str, group_col: str) -> pd.DataFrame:
    rows = []
    for a, b in combinations(sorted(df[group_col].dropna().unique()), 2):
        xa = df.loc[df[group_col] == a, value_col].dropna().to_numpy()
        xb = df.loc[df[group_col] == b, value_col].dropna().to_numpy()
        if len(xa) < 3 or len(xb) < 3:
            continue
        u, p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
        rows.append({
            "metric": value_col,
            "group_a": a,
            "group_b": b,
            "median_a": float(np.median(xa)),
            "median_b": float(np.median(xb)),
            "U": float(u),
            "p_value": float(p),
            "cliffs_delta": cliffs_delta_from_u(u, len(xa), len(xb)),
            "n_a": len(xa),
            "n_b": len(xb),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = multipletests(out["p_value"], method="holm")[1]
    return out


def chi2_independence(df: pd.DataFrame, row_col: str, col_col: str) -> dict:
    tab = pd.crosstab(df[row_col], df[col_col])
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    n = tab.to_numpy().sum()
    k = min(tab.shape) - 1
    v = float(np.sqrt(chi2 / (n * k))) if k > 0 else np.nan
    return {"statistic": float(chi2), "df": int(dof), "p_value": float(p), "cramers_v": v, "n": int(n)}


def pairwise_chi2(df: pd.DataFrame, group_col: str, cat_col: str) -> pd.DataFrame:
    rows = []
    for a, b in combinations(sorted(df[group_col].dropna().unique()), 2):
        sub = df[df[group_col].isin([a, b])]
        tab = pd.crosstab(sub[group_col], sub[cat_col])
        tab = tab.loc[:, tab.sum(axis=0) > 0]
        if tab.shape[1] < 2:
            rows.append({"group_a": a, "group_b": b, "chi2": np.nan, "df": 0, "p_value": np.nan, "cramers_v": np.nan, "n": int(tab.to_numpy().sum())})
            continue
        r = chi2_independence(sub, group_col, cat_col)
        rows.append({"group_a": a, "group_b": b, "chi2": r["statistic"], "df": r["df"], "p_value": r["p_value"], "cramers_v": r["cramers_v"], "n": r["n"]})
    out = pd.DataFrame(rows)
    valid = out["p_value"].notna()
    out["p_holm"] = np.nan
    if valid.any():
        out.loc[valid, "p_holm"] = multipletests(out.loc[valid, "p_value"], method="holm")[1]
    return out


def anova_test(df: pd.DataFrame, value_col: str, group_col: str) -> dict | None:
    subset = df[[value_col, group_col]].dropna()
    groups = [g[value_col].to_numpy(dtype=float) for _, g in subset.groupby(group_col)]
    groups = [g for g in groups if len(g) >= 3]
    if len(groups) < 2:
        return None
    f_stat, p_val = stats.f_oneway(*groups)
    allv = np.concatenate(groups)
    ss_between = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups)
    ss_total = float(((allv - allv.mean()) ** 2).sum())
    return {"metric": value_col, "test": "ANOVA", "statistic": float(f_stat), "df": len(groups) - 1,
            "p_value": float(p_val), "effect_size": ss_between / ss_total if ss_total else np.nan,
            "effect_name": "eta_squared", "n": len(allv)}


def compare_groups(df: pd.DataFrame, metrics: list[str], group_col: str = "group") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Omnibus (ANOVA + Kruskal-Wallis) and Holm-adjusted pairwise Mann-Whitney tests for several metrics."""
    tests, pairs = [], []
    for m in metrics:
        for fn in (anova_test, kruskal_test):
            r = fn(df, m, group_col)
            if r:
                tests.append(r)
        pw = pairwise_mannwhitney(df, m, group_col)
        if not pw.empty:
            pw["rank_biserial"] = pw["cliffs_delta"]  # identical for two independent samples
            pairs.append(pw)
    return pd.DataFrame(tests), (pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame())


def fisher_or_chi2(tab: pd.DataFrame) -> dict:
    """Fisher's exact test for 2x2 tables with an expected count below 5, chi-square otherwise."""
    tab = tab.loc[tab.sum(axis=1) > 0, tab.sum(axis=0) > 0]
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return {"test": "none", "statistic": np.nan, "p_value": np.nan, "cramers_v": np.nan, "low_expected": False}
    chi2, p, dof, expected = stats.chi2_contingency(tab)
    n = tab.to_numpy().sum()
    v = float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))
    low = bool((expected < 5).any())
    if low and tab.shape == (2, 2):
        odds, p_f = stats.fisher_exact(tab.to_numpy())
        return {"test": "Fisher exact", "statistic": float(odds), "p_value": float(p_f), "cramers_v": v, "low_expected": low}
    return {"test": "chi-square", "statistic": float(chi2), "p_value": float(p), "cramers_v": v, "low_expected": low}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (centre - half, centre + half)


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    if mad == 0:
        return np.zeros_like(x)
    return 0.6745 * (x - med) / mad


def trend_test(years: np.ndarray, counts: np.ndarray) -> dict:
    """Mann-Kendall-type trend (Kendall's tau between year and count) and Theil-Sen slope."""
    if len(years) < 4:
        return {"kendall_tau": np.nan, "p_value": np.nan, "theil_sen_slope": np.nan, "n_years": len(years)}
    tau, p = stats.kendalltau(years, counts)
    slope = stats.theilslopes(counts, years)[0]
    return {"kendall_tau": float(tau), "p_value": float(p), "theil_sen_slope": float(slope), "n_years": len(years)}


def shannon_entropy(counts: np.ndarray) -> float:
    p = np.asarray(counts, dtype=float)
    p = p[p > 0]
    if p.sum() == 0:
        return np.nan
    p = p / p.sum()
    return float(-np.sum(p * np.log2(p)))


def hhi(counts: np.ndarray) -> float:
    p = np.asarray(counts, dtype=float)
    if p.sum() == 0:
        return np.nan
    p = p / p.sum()
    return float((p ** 2).sum())


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    # Base-2 Jensen-Shannon divergence (bounded in [0, 1]).
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def _kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
