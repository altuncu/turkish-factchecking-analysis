"""Figures for the paper, generated from the exported result tables (outputs_v3/tables).

Usage: python make_figures.py   (writes PDF + PNG files to ../figures)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

BASE = Path(__file__).resolve().parent
SET = json.load(open(BASE / "config" / "settings.json", encoding="utf-8"))
SET["production"]["last_complete_year"]["EN-FCN"] = SET["production"]["last_complete_year"]["EN-IFCN"]
T = BASE / SET["output"]["tables_dir"]
OUT = (BASE / SET["output"]["figures_dir"]).resolve()
OUT.mkdir(parents=True, exist_ok=True)

ORDER = ["TR-IFCN", "TR-nonIFCN", "TR-State", "EN-FCN"]
# Fixed group encoding (validated palette: first three categorical slots + neutral reference grey).
COLOR = {"TR-IFCN": "#2a78d6", "TR-nonIFCN": "#eb6834", "TR-State": "#1baf7a", "EN-FCN": "#8a8984"}
MARKER = {"TR-IFCN": "o", "TR-nonIFCN": "s", "TR-State": "^", "EN-FCN": "D"}
LS = {"TR-IFCN": "-", "TR-nonIFCN": "-", "TR-State": "-", "EN-FCN": "--"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#d03b3b", "#f0efec", "#2a78d6"])

# Journal requirements: Times New Roman inside figures, editable (TrueType-embedded) PDF, at most 16 x 20 cm.
MAX_W_CM, MAX_H_CM = 16.0, 20.0
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7.5, "lines.linewidth": 1.6,
    "lines.markersize": 4.5, "savefig.dpi": 200, "figure.dpi": 110,
})


def read(name: str) -> pd.DataFrame:
    # the English-language reference group comprises IFCN and/or EFCSN members; it is labelled EN-FCN in the paper
    d = pd.read_csv(T / f"{name}.csv")
    return d.replace({c: {"EN-IFCN": "EN-FCN"} for c in d.columns if not pd.api.types.is_numeric_dtype(d[c])})


def _fit_pdf(path: Path) -> None:
    """Scale a saved PDF (vector content included) down to the journal's maximum figure size."""
    from pypdf import PdfWriter

    writer = PdfWriter(clone_from=str(path))
    page = writer.pages[0]
    w_cm, h_cm = float(page.mediabox.width) / 72 * 2.54, float(page.mediabox.height) / 72 * 2.54
    factor = min(1.0, MAX_W_CM / w_cm, MAX_H_CM / h_cm)
    if factor < 1.0:
        page.scale_by(factor)
        with open(path, "wb") as f:
            writer.write(f)


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    _fit_pdf(OUT / f"{name}.pdf")
    print("saved", name)


def group_line(ax, x, y, g, label=True, **kw):
    ax.plot(x, y, color=COLOR[g], marker=MARKER[g], linestyle=LS[g], label=g if label else None,
            markeredgecolor="white", markeredgewidth=0.6, **kw)


def end_label(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", va="center", fontsize=7, color=INK2)


def short_org(o: str) -> str:
    return "TR-State (DMM)" if o.startswith("T.C.") else o


# ---------------------------------------------------------------------------------------------- RQ1
def fig_production():
    oy = read("production_org_yearly")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    panel_group_production(axes[0])
    axes[0].set_title("(a) Reports per year by group")
    for ax, g, title in [(axes[1], "TR-IFCN", "(b) TR-IFCN organisations"), (axes[2], "TR-nonIFCN", "(c) TR-nonIFCN organisations")]:
        s = oy[(oy.group == g) & (oy.year <= SET["production"]["last_complete_year"][g])]
        styles = ["-", "--", ":"]
        for i, (org, so) in enumerate(s.groupby("organisation")):
            ax.plot(so.year, so.n_reports, color=COLOR[g], linestyle=styles[i % 3], marker=MARKER[g],
                    markeredgecolor="white", markeredgewidth=0.6, label=org)
        ax.set_title(title)
        ax.legend(loc="upper left")
        ax.set_ylabel("Reports")
    for a in axes:
        a.set_xlabel("Year")
    fig.tight_layout()
    save(fig, "fig_production_yearly")


def fig_activity_heatmap():
    m = read("production_org_monthly")
    m = m[m.group != "EN-FCN"]
    m["month"] = pd.PeriodIndex(m["month"], freq="M")
    months = pd.period_range("2009-11", m["month"].max(), freq="M")
    orgs = (m.groupby(["group", "organisation"]).size().reset_index()
            .assign(o=lambda d: d.group.map(ORDER.index)).sort_values(["o", "organisation"]))
    mat = np.full((len(orgs), len(months)), np.nan)
    for i, (g, o) in enumerate(zip(orgs.group, orgs.organisation)):
        s = m[(m.organisation == o)].set_index("month")["n_reports"]
        for p, v in s.items():
            mat[i, months.get_loc(p)] = v
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    cmap = SEQ.copy()
    cmap.set_bad("#ffffff")
    shown = np.where(mat == 0, np.nan, mat)
    im = ax.imshow(shown, aspect="auto", cmap=cmap, norm=LogNorm(vmin=1, vmax=np.nanmax(mat)), interpolation="nearest")
    # dormant months inside an organisation's span: light grey
    zero = np.where(mat == 0, 1.0, np.nan)
    ax.imshow(zero, aspect="auto", cmap=LinearSegmentedColormap.from_list("z", ["#d9d8d3", "#d9d8d3"]), interpolation="nearest")
    ax.set_yticks(range(len(orgs)))
    ax.set_yticklabels([f"{o} ({g})" for g, o in zip(orgs.group, orgs.organisation)])
    yrs = [i for i, p in enumerate(months) if p.month == 1]
    ax.set_xticks(yrs)
    ax.set_xticklabels([months[i].year for i in yrs], rotation=90)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
    cb.set_label("Reports per month (log)")
    ax.set_title("Monthly reports of Turkish independent organisations (grey: no report in a month within the active span)", loc="left")
    fig.tight_layout()
    save(fig, "fig_activity_heatmap")


# ---------------------------------------------------------------------------------------------- RQ2




def fig_verdict_years():
    v = read("verdict_by_year")
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for g in ["TR-IFCN", "TR-nonIFCN", "EN-FCN"]:
        s = v[(v.group == g) & (v.verdict_normalized == "false")]
        tot = v[v.group == g].groupby("year")["size"].sum()
        s = s[(s.year.map(tot) >= 50) & (s.year <= SET["production"]["last_complete_year"][g])]
        group_line(ax, s.year, s.share * 100, g)
    ax.set_ylabel("Rated false (%)")
    ax.set_xlabel("Year")
    ax.set_title("Share of claims rated false by year")
    ax.legend(loc="lower right")
    ax.set_xlim(2011, None)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.tight_layout()
    save(fig, "fig_verdict_years")


# ---------------------------------------------------------------------------------------------- RQ3 overlap


# ---------------------------------------------------------------------------------------------- RQ3 topics




def fig_topic_jsd():
    j = read("topic_org_jsd")
    orgs_tab = read("topic_org_distribution")[["group", "organisation"]].drop_duplicates()
    orgs_tab["o"] = orgs_tab.group.map(ORDER.index)
    orgs = orgs_tab.sort_values(["o", "organisation"]).organisation.tolist()
    M = pd.DataFrame(0.0, index=orgs, columns=orgs)
    for r in j.itertuples():
        M.loc[r.organisation_a, r.organisation_b] = r.jsd
        M.loc[r.organisation_b, r.organisation_a] = r.jsd
    tr = [o for o in orgs if orgs_tab.set_index("organisation").loc[o, "group"] != "EN-FCN"]
    en = [o for o in orgs if o not in tr]
    # Turkish organisations individually; EN-FCN organisations summarised by their median distance.
    rows = tr + ["EN-FCN (median org.)"]
    S = pd.DataFrame(index=rows, columns=rows, dtype=float)
    for a in tr:
        for b in tr:
            S.loc[a, b] = M.loc[a, b]
        S.loc[a, rows[-1]] = S.loc[rows[-1], a] = M.loc[a, en].median()
    S.loc[rows[-1], rows[-1]] = np.median([M.loc[a, b] for a in en for b in en if a != b])
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    im = ax.imshow(S.to_numpy(dtype=float), cmap=SEQ, vmin=0)
    for i in range(len(rows)):
        for k in range(len(rows)):
            v = S.iloc[i, k]
            ax.text(k, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if v > np.nanmax(S.to_numpy(dtype=float)) * 0.55 else INK)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([short_org(o) for o in rows], rotation=55, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([short_org(o) for o in rows])
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="Jensen–Shannon divergence")
    ax.set_title("Topic divergence between organisations")
    fig.tight_layout()
    save(fig, "fig_topic_jsd")




def fig_topic_drift():
    d = read("topic_drift")
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for g in ["TR-IFCN", "TR-nonIFCN", "EN-FCN"]:
        s = d[(d.group == g) & (d.year_to <= SET["production"]["last_complete_year"][g])]
        group_line(ax, s.year_to, s.jsd, g)
    ax.set_xlabel("Year (compared with previous year)")
    ax.set_ylabel("Jensen–Shannon divergence")
    ax.set_title("Year-on-year topic drift")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig_topic_drift")


# ---------------------------------------------------------------------------------------------- RQ3 entities
def fig_entities():
    cov = read("entity_type_coverage")
    top = read("entity_top")
    att = read("actor_attention_group")
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.35])
    ax = fig.add_subplot(gs[0, 0])
    types = ["PERSON", "ORGANISATION", "LOCATION"]
    for g in ORDER:
        s = cov[cov.group == g].set_index("label")["share_docs"].reindex(types) * 100
        group_line(ax, range(3), s.values, g)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Person", "Org.", "Location"])
    ax.set_ylabel("Documents mentioning (%)")
    ax.set_title("(a) Entity types")
    ax.legend(fontsize=6.5, loc="lower left")
    ax = fig.add_subplot(gs[0, 1:])
    x = np.arange(3)
    w = 0.36
    a = att.set_index("group").reindex(["TR-IFCN", "TR-nonIFCN", "TR-State"])
    ax.bar(x - w / 2, a.share_government * 100, w, color=[COLOR[g] for g in a.index], label="government bloc")
    ax.bar(x + w / 2, a.share_opposition * 100, w, color="white", edgecolor=[COLOR[g] for g in a.index], hatch="////",
           linewidth=1, label="opposition bloc")
    for i, g in enumerate(a.index):
        ax.text(i - w / 2, a.loc[g, "share_government"] * 100 + 0.5, f"{a.loc[g, 'share_government'] * 100:.1f}", ha="center", fontsize=6.5)
        ax.text(i + w / 2, a.loc[g, "share_opposition"] * 100 + 0.5, f"{a.loc[g, 'share_opposition'] * 100:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(a.index)
    ax.set_ylabel("Documents mentioning (%)")
    ax.set_title("(b) Political blocs (filled: government; hatched: opposition)")
    for i, g in enumerate(["TR-IFCN", "TR-nonIFCN", "TR-State"]):
        ax2 = fig.add_subplot(gs[1, i])
        s = top[(top.group == g) & (top.label == "PERSON")].head(10).iloc[::-1]
        ax2.barh(range(len(s)), s.share_of_group_docs * 100, color=COLOR[g], height=0.6)
        ax2.set_yticks(range(len(s)))
        ax2.set_yticklabels(s.entity, fontsize=6.5)
        ax2.set_title(f"({'cde'[i]}) Top persons: {g}")
        ax2.set_xlabel("Documents (%)")
    fig.tight_layout()
    save(fig, "fig_entities")


# ---------------------------------------------------------------------------------------------- RQ4 language
def fig_language():
    prof = read("language_profile")
    met = read("language_doc_metrics")
    metrics = ["mean_sentence_len", "median_sentence_len", "mean_word_len", "mattr", "yules_k",
               "n_words", "n_sentences", "claim_to_text_ratio", "numeric_per_100_words"]
    names = ["Mean sent. len.", "Median sent. len.", "Word length", "MATTR", "Yule's K", "Words", "Sentences",
             "Claim/text ratio", "Numbers per 100 w."]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    ax = axes[0]
    for g in ["TR-IFCN", "TR-nonIFCN", "TR-State"]:
        s = prof[prof.group == g].set_index("metric").reindex(metrics)["z_vs_turkish"]
        group_line(ax, range(len(metrics)), s.values, g)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(names, rotation=50, ha="right")
    ax.set_ylabel("Group median (z, Turkish docs)")
    ax.set_title("(a) Complexity and depth profile (Turkish groups)")
    ax.legend(loc="upper left", fontsize=6.5)
    tr = met[met.language == "tr"]
    for ax, col, title in [(axes[1], "atesman", "(b) Ateşman readability"), (axes[2], "bezirci_yilmaz", "(c) Bezirci–Yılmaz")]:
        data = [tr[tr.group == g][col].dropna().clip(*tr[col].quantile([0.01, 0.99])) for g in ["TR-IFCN", "TR-nonIFCN", "TR-State"]]
        bp = ax.boxplot(data, widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color=INK))
        for patch, g in zip(bp["boxes"], ["TR-IFCN", "TR-nonIFCN", "TR-State"]):
            patch.set_facecolor(COLOR[g])
            patch.set_alpha(0.75)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["TR-IFCN", "TR-nonIFCN", "TR-State"], rotation=20)
        ax.set_title(title)
    axes[1].set_ylabel("Score (higher = easier)")
    axes[2].set_ylabel("Score (higher = harder)")
    fig.tight_layout()
    save(fig, "fig_language")


def fig_depth():
    met = read("language_doc_metrics")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for ax, col, title, log in [(axes[0], "n_chars", "(a) Full-text length (characters)", True),
                                (axes[1], "n_sentences", "(b) Sentences", True),
                                (axes[2], "numeric_per_100_words", "(c) Numeric tokens per 100 words", False)]:
        data = [met[met.group == g][col].dropna().clip(lower=1 if log else None) for g in ORDER]
        bp = ax.boxplot(data, widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color=INK))
        for patch, g in zip(bp["boxes"], ORDER):
            patch.set_facecolor(COLOR[g])
            patch.set_alpha(0.75)
        if log:
            ax.set_yscale("log")
        ax.set_xticks(range(1, 5))
        ax.set_xticklabels(ORDER, rotation=25)
        ax.set_title(title)
    fig.tight_layout()
    save(fig, "fig_depth")


def fig_pos():
    s = read("language_pos_summary").set_index("group")
    classes = ["NOUN", "PROPN", "VERB", "ADJ", "ADV", "PRON", "ADP", "DET", "NUM", "CONJ"]
    names = ["Noun", "Proper n.", "Verb", "Adj.", "Adv.", "Pron.", "Adp.", "Det.", "Num.", "Conj."]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [2.1, 1]})
    ax = axes[0]
    for g in ORDER:
        if g in s.index:
            group_line(ax, range(len(classes)), s.loc[g, [f"pos_{c}" for c in classes]].to_numpy() * 100, g)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(names, rotation=30)
    ax.set_ylabel("Share of words (%)")
    ax.set_title("(a) Part-of-speech profile (compare within language)")
    ax.legend(loc="upper right", fontsize=6.5)
    ax = axes[1]
    gs = [g for g in ORDER if g in s.index]
    vals = s.loc[gs, "passive_sentence_share"] * 100
    ax.bar(range(len(gs)), vals, color=[COLOR[g] for g in gs], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.8, f"{v:.0f}", ha="center", fontsize=6.5)
    ax.axvline(2.5, color=INK2, lw=0.6, ls=":")
    ax.set_xticks(range(len(gs)))
    ax.set_xticklabels(gs, rotation=25)
    ax.set_ylabel("Sentences with passive (%)")
    ax.set_title("(b) Passive voice")
    fig.tight_layout()
    save(fig, "fig_pos")


# ---------------------------------------------------------------------------------------------- RQ4 sentiment
def fig_sentiment():
    sh = read("sentiment_label_shares")
    act = read("sentiment_actor_sentences")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    cols = {"negative": "#d03b3b", "neutral": "#c9c8c2", "positive": "#2a78d6"}
    for i, g in enumerate(ORDER[::-1]):
        s = sh[sh.group == g].set_index("label")["share"].reindex(["negative", "neutral", "positive"], fill_value=0) * 100
        left = 0
        for lab in ["negative", "neutral", "positive"]:
            ax.barh(i, s[lab], left=left, color=cols[lab], height=0.6, edgecolor="white", linewidth=1,
                    label=lab if i == 0 else None)
            if s[lab] >= 6:
                ax.text(left + s[lab] / 2, i, f"{s[lab]:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if lab != "neutral" else INK)
            left += s[lab]
    ax.set_yticks(range(4))
    ax.set_yticklabels(ORDER[::-1])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Documents (%)")
    ax.set_title("(a) Document sentiment (title + lead)")
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="lower left", bbox_to_anchor=(0.12, -0.02), fontsize=7)
    ax = axes[1]
    act["polarity"] = act["p_positive"] - act["p_negative"]
    for i, g in enumerate(["TR-IFCN", "TR-nonIFCN", "TR-State"]):
        for j, (bloc, off, mk) in enumerate([("government", -0.12, MARKER[g]), ("opposition", 0.12, "o")]):
            v = act[(act.group == g) & (act.bloc == bloc)]["polarity"]
            if not len(v):
                continue
            m, se = v.mean(), v.std() / np.sqrt(len(v))
            ax.plot([m - 1.96 * se, m + 1.96 * se], [i + off] * 2, color=COLOR[g], lw=1)
            ax.plot(m, i + off, marker=mk, color=COLOR[g] if bloc == "government" else "white",
                    markeredgecolor=COLOR[g], ms=5)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(range(3))
    ax.set_yticklabels(["TR-IFCN", "TR-nonIFCN", "TR-State"])
    ax.set_xlabel("Mean polarity (pos − neg), 95% CI")
    ax.set_title("(b) Sentences on gov. (filled) vs opp. (open) actors")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "fig_sentiment")


# ---------------------------------------------------------------------------------------------- RQ5 semantic
def fig_semantic():
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform

    sim = read("semantic_org_similarity")
    orgt = read("semantic_org_table")
    orgs = orgt.organisation.tolist()
    S = sim.pivot(index="org_a", columns="org_b", values="cosine").reindex(index=orgs, columns=orgs)
    D = np.clip(1 - S.to_numpy(), 0, None)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method="average")
    fig = plt.figure(figsize=(7.2, 7.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.22, 1], hspace=0.02)
    axd = fig.add_subplot(gs[0])
    dn = dendrogram(Z, ax=axd, no_labels=True, color_threshold=0, above_threshold_color=INK2)
    axd.axis("off")
    order = dn["leaves"]
    ax = fig.add_subplot(gs[1])
    So = S.iloc[order, order]
    im = ax.imshow(So.to_numpy(), cmap=SEQ, aspect="auto")
    gmap = dict(zip(orgt.organisation, orgt.group))
    ax.set_xticks(range(len(order)))
    ax.set_yticks(range(len(order)))
    ax.set_xticklabels([short_org(o) for o in So.columns], rotation=90, fontsize=5.5)
    ax.set_yticklabels([short_org(o) for o in So.index], fontsize=5.5)
    for t, o in zip(ax.get_xticklabels(), So.columns):
        t.set_color(COLOR[gmap[o]] if gmap[o] != "EN-FCN" else INK2)
    for t, o in zip(ax.get_yticklabels(), So.index):
        t.set_color(COLOR[gmap[o]] if gmap[o] != "EN-FCN" else INK2)
        if gmap[o] != "EN-FCN":
            t.set_fontweight("bold")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label="Cosine similarity of organisation centroids")
    ax.set_xlabel("Organisations ordered by average-linkage clustering (Turkish organisations in bold/colour)")
    save(fig, "fig_semantic_similarity")

    u = read("semantic_umap")
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0), sharex=True, sharey=True)
    for ax, g in zip(axes, ORDER):
        ax.scatter(u.x, u.y, s=0.6, color="#d9d8d3", rasterized=True)
        s = u[u.group == g]
        ax.scatter(s.x, s.y, s=0.8, color=COLOR[g] if g != "EN-FCN" else "#52514e", rasterized=True)
        ax.set_title(g)
        ax.set_xlim(*u.x.quantile([0.005, 0.995]))
        ax.set_ylim(*u.y.quantile([0.005, 0.995]))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle("UMAP projection of document embeddings (balanced sample; each panel highlights one group)", fontsize=8, y=1.03)
    fig.tight_layout()
    save(fig, "fig_semantic_umap")


# ---------------------------------------------------------------------------------------------- RQ9 models



# ---------------------------------------------------------------------------------------------- panels
# Each panel draws onto a given axes, so that the composite figures of the paper and the single figures of the
# supplement share the same drawing code.
def panel_group_production(ax):
    y = read("production_yearly")
    last = SET["production"]["last_complete_year"]  # partial final years are omitted
    for g in ["TR-IFCN", "TR-nonIFCN", "EN-FCN"]:
        s = y[(y.group == g) & (y.year >= 2009) & (y.year <= last[g])]
        group_line(ax, s.year, s.n_reports, g)
    ax.set_yscale("log")
    ax.set_ylabel("Reports (log scale)")
    ax.set_xlabel("Year")
    ax.legend(loc="lower right")


def panel_first_verifier(ax):
    s = read("response_summary")
    n = s[(s.scope == "episode") & (s.level == "node")].copy()
    n["o"] = n.group.map(ORDER.index)
    n = n.sort_values(["o", "first_share"])
    for i, r in enumerate(n.itertuples()):
        ax.barh(i, r.first_share * 100, color=COLOR[r.group], height=0.6)
        ax.text(r.first_share * 100 + 1, i, f"{r.first_share * 100:.0f}% (n={r.n_clusters})", va="center", fontsize=6.5, color=INK2)
    ax.set_yticks(range(len(n)))
    ax.set_yticklabels([short_org(x) for x in n.node])
    ax.set_xlabel("Shared claims verified first (%)")
    ax.set_xlim(0, 100)


def panel_follow_lag(ax):
    rec = read("response_cluster_records")
    f = rec[(~rec.is_first) & rec.episode]
    for g in ["TR-IFCN", "TR-nonIFCN", "EN-FCN"]:
        v = np.sort(f[f.group == g].lag_days.to_numpy())
        if len(v):
            ax.step(v, np.arange(1, len(v) + 1) / len(v) * 100, where="post", color=COLOR[g], linestyle=LS[g],
                    label=f"{g} (n={len(v)})")
    ax.set_xlabel("Days after first verification")
    ax.set_ylabel("Cumulative share of follow-ups (%)")
    ax.legend(loc="lower right")


def topic_labels() -> dict[int, str]:
    t = read("topic_terms")
    lab = {}
    for r in t.itertuples():
        words = [w.strip() for w in r.top_terms.split(",") if " " not in w.strip()][:3]
        text = ", ".join(words)
        lab[r.topic] = f"{r.topic}: " + (text if len(text) <= 24 else text[:23] + "…")
    return lab


def panel_topic_profile(ax, n_topics=20):
    gd = read("topic_group_distribution")
    lab = topic_labels()
    piv = gd.pivot_table(index="topic", columns="group", values="share", fill_value=0).reindex(columns=ORDER)
    top = piv.max(axis=1).sort_values(ascending=False).head(n_topics).index
    piv = piv.loc[top]
    piv = piv.loc[piv.idxmax(axis=1).map(ORDER.index).sort_values(kind="stable").index]
    x = np.arange(len(piv))
    for g in ORDER:
        group_line(ax, x, piv[g].values * 100, g, lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([lab[t] for t in piv.index], rotation=60, ha="right", fontsize=6.5)
    ax.set_ylabel("Share of group's documents (%)")
    ax.legend(loc="upper right", ncol=4)


EVENT_SHORT = {"COVID-19 pandemic": "COVID-19 (03/2020)", "Russian invasion of Ukraine": "Ukraine war (02/2022)",
               "Kahramanmaraş earthquakes": "Earthquakes (02/2023)", "Türkiye general elections": "Elections (05/2023)",
               "Israel-Gaza war": "Israel–Gaza (10/2023)"}


def panel_events(axes, letters=None):
    ev = read("topic_event_windows")
    events = ev.event.unique().tolist()
    for k, (ax, e) in enumerate(zip(axes, events)):
        s = ev[ev.event == e]
        for g in ["TR-IFCN", "TR-nonIFCN", "EN-FCN"]:
            sg = s[s.group == g]
            ax.plot(sg.offset, sg.event_topic_share * 100, color=COLOR[g], linestyle=LS[g], lw=1.3,
                    label=g if k == 0 else None)
        ax.axvline(0, color=INK2, lw=0.6, ls=":")
        title = EVENT_SHORT.get(e, e)
        ax.set_title(f"({letters[k]}) {title}" if letters else title, fontsize=7.5)
        ax.set_xlabel("Months from event")
    axes[0].set_ylabel("Share of documents (%)")
    axes[0].legend(loc="upper left", fontsize=6.5)


VERDICTS = ["true", "mixed", "misleading", "false", "unverifiable"]


def panel_verdict_profile(ax):
    d = read("verdict_distribution_substantive")
    for g in ORDER:
        s = d[d.group == g].set_index("verdict_normalized")["share"].reindex(VERDICTS, fill_value=0) * 100
        group_line(ax, range(len(VERDICTS)), s.values, g)
    ax.set_xticks(range(len(VERDICTS)))
    ax.set_xticklabels(VERDICTS)
    ax.set_ylabel("Share of substantive verdicts (%)")
    ax.legend(loc="upper left", ncol=2, fontsize=6.5)
    ax.annotate("TR-nonIFCN and TR-State\nlines coincide", (3, 98), xytext=(0.1, 52), fontsize=6.5, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))


def panel_false_rates(ax):
    fr = read("verdict_false_rates")
    fr = fr[(fr.organisation != "(group)") & (fr.group != "EN-FCN")].copy()
    fr = pd.concat([fr, read("verdict_false_rates").query("organisation == '(group)' and group == 'EN-FCN'")
                    .assign(organisation="EN-FCN (all)")])
    fr["o"] = fr.group.map(ORDER.index)
    fr = fr.sort_values(["o", "share_false"])
    for i, r in enumerate(fr.itertuples()):
        ax.plot([r.false_ci_low * 100, r.false_ci_high * 100], [i, i], color=COLOR[r.group], lw=1)
        ax.plot(r.share_false * 100, i, marker=MARKER[r.group], color=COLOR[r.group], ms=5, markeredgecolor="white")
        ax.plot(r.share_rejected * 100, i, marker="|", color=INK2, ms=8)
    ax.set_yticks(np.arange(len(fr)))
    ax.set_yticklabels([short_org(o) for o in fr.organisation])
    ax.set_xlabel("Share of substantive verdicts (%)")
    ax.set_xlim(0, 102)


MODEL_OUTCOMES = [("false_verdict", "Rated false (pp)"), ("log_words", "log(1 + words)"),
                  ("sentiment_polarity", "Sentiment polarity"), ("atesman", "Ateşman (TR only)")]
MODEL_SPECS = [("M0 group only", "unadjusted", "o", "white"), ("M1 + topic", "+ topic", "s", None),
               ("M2 + topic + year", "+ topic + year", "D", None)]


def panel_models(axes, letters=None):
    m = read("models_group_effects")
    groups = ["TR-nonIFCN", "TR-State", "EN-FCN"]
    for k, (ax, (o, title)) in enumerate(zip(axes, MODEL_OUTCOMES)):
        s = m[m.outcome == o]
        for gi, g in enumerate(groups):
            for si, (spec, lab, mk, fc) in enumerate(MODEL_SPECS):
                r = s[(s.group == g) & (s.spec == spec)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = gi + (si - 1) * 0.22
                ax.plot([r.ci_low, r.ci_high], [y, y], color=COLOR[g], lw=1)
                ax.plot(r.coef, y, marker=mk, color=COLOR[g], markerfacecolor=fc or COLOR[g], markeredgecolor=COLOR[g], ms=4.5)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_title(f"({letters[k]}) {title}" if letters else title)
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels(groups if k == 0 else [])
        ax.set_ylim(len(groups) - 0.5, -0.5)
    from matplotlib.lines import Line2D
    return [Line2D([], [], marker=mk, color=INK2, markerfacecolor=fc or INK2, linestyle="-", lw=1, ms=4.5, label=lab)
            for _, lab, mk, fc in MODEL_SPECS]


def _node_label(n):
    return short_org(n)


def _annotated_matrix(ax, M, labels, fmt, cbar_label, fig, vmin=None, vmax=None, cmap=SEQ, fontsize=6, colorbar=True):
    cm = cmap.copy()
    cm.set_bad("#ffffff")
    arr = M.to_numpy(dtype=float)
    im = ax.imshow(arr, cmap=cm, vmin=vmin, vmax=vmax)
    hi = np.nanmax(arr) if vmax is None else vmax
    lo = np.nanmin(arr) if vmin is None else vmin
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            if not np.isnan(v):
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=fontsize,
                        color="white" if (v - lo) > (hi - lo) * 0.55 else INK)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=55, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.grid(False)
    if colorbar:
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label=cbar_label)


def panel_overlap(ax, fig):
    cov = read("overlap_node_coverage")
    cov = cov[cov.threshold == SET["overlap"]["primary_threshold"]]
    nodes = list(dict.fromkeys(list(cov.node_a) + list(cov.node_b)))
    grp = dict(zip(cov.node_a, cov.group_a)) | dict(zip(cov.node_b, cov.group_b))
    nodes.sort(key=lambda n: (ORDER.index(grp[n]), n))
    M = pd.DataFrame(np.nan, index=nodes, columns=nodes)
    for r in cov.itertuples():
        M.loc[r.node_a, r.node_b] = r.share_a_matched * 100
        M.loc[r.node_b, r.node_a] = r.share_b_matched * 100
    _annotated_matrix(ax, M, [_node_label(n) for n in nodes], lambda v: f"{v:.1f}", "% matched", fig, vmin=0)


def panel_group_similarity(ax, fig):
    g = read("semantic_group_similarity")
    M = g.pivot(index="group_a", columns="group_b", values="centroid_cosine")
    M = M.combine_first(M.T).reindex(index=ORDER, columns=ORDER)
    _annotated_matrix(ax, M, ORDER, lambda v: f"{v:.2f}", "Cosine similarity of group centroids", fig, fontsize=6.5,
                      colorbar=False)


def panel_knn(ax, fig):
    k = read("semantic_knn_composition")
    M = k.pivot(index="group", columns="neighbour_group", values="ratio_to_baseline").reindex(index=ORDER, columns=ORDER)
    _annotated_matrix(ax, M, ORDER, lambda v: f"{v:.1f}", "Neighbours relative to corpus share", fig, fontsize=6.5,
                      colorbar=False)
    ax.set_xlabel("Group of the neighbours")


# ---------------------------------------------------------------------------------------------- paper figures
def fig_production_response():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.15, 1]})
    panel_group_production(axes[0])
    axes[0].set_title("(a) Reports per year by group")
    panel_first_verifier(axes[1])
    axes[1].set_title("(b) First verifier (30-day episodes)")
    panel_follow_lag(axes[2])
    axes[2].set_title("(c) Lag of follow-up verifications")
    fig.tight_layout()
    save(fig, "fig_production_response")


def fig_topics_events():
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.55, 1], hspace=1.0)
    ax = fig.add_subplot(gs[0, :])
    panel_topic_profile(ax)
    ax.set_title("(a) Topic profiles (20 most prominent topics; ordered by the group with the highest share)")
    panel_events([fig.add_subplot(gs[1, i]) for i in range(5)], letters="bcdef")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.95, bottom=0.08, wspace=0.45)
    save(fig, "fig_topics_events")


def fig_verdicts_models():
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.2, 1], hspace=0.55, wspace=0.35)
    ax = fig.add_subplot(gs[0, :2])
    panel_verdict_profile(ax)
    ax.set_title("(a) Verdict profile by group")
    ax = fig.add_subplot(gs[0, 2:])
    panel_false_rates(ax)
    ax.set_title("(b) Rated false (marker, 95% CI); false or misleading (|)")
    handles = panel_models([fig.add_subplot(gs[1, i]) for i in range(4)], letters="cdef")
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), title="Difference from TR-IFCN (95% CI):",
               title_fontsize=7)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.95, bottom=0.17)
    save(fig, "fig_verdicts_models")


def fig_overlap_semantic():
    fig = plt.figure(figsize=(7.2, 3.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1, 1], wspace=0.95)
    ax = fig.add_subplot(gs[0])
    panel_overlap(ax, fig)
    ax.set_title("(a) Claim overlap (threshold 0.86)")
    ax = fig.add_subplot(gs[1])
    panel_group_similarity(ax, fig)
    ax.set_title("(b) Similarity of group centroids")
    ax = fig.add_subplot(gs[2])
    panel_knn(ax, fig)
    ax.set_title("(c) Neighbours vs. corpus share")
    fig.subplots_adjust(left=0.13, right=0.99, top=0.92, bottom=0.27)
    save(fig, "fig_overlap_semantic")


if __name__ == "__main__":
    for f in [fig_production_response, fig_topics_events, fig_verdicts_models, fig_overlap_semantic, fig_depth,
              fig_production, fig_semantic]:  # the last two are supplementary figures
        try:
            f()
        except FileNotFoundError as e:
            print("skipped", f.__name__, "(missing table)", e.filename)
