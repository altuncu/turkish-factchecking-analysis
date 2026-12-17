"""Figures for the paper, generated from the exported result tables (outputs_v3/tables).

Usage: python make_figures.py   (writes PDF + PNG files to ../figures)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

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


def short_org(o: str) -> str:
    return "TR-State (DMM)" if o.startswith("T.C.") else o


# ---------------------------------------------------------------------------------------------- panels
# Each panel draws onto a given axes, so that the composite figures of the paper can combine them freely.
def panel_group_production(ax, per_org: bool = False):
    """Yearly reports per group; with per_org, divided by the number of organisations active in that year."""
    y = read("production_yearly")
    if per_org:
        y = y.merge(read("production_active_orgs"), on=["group", "year"])
        y["n_reports"] = y["n_reports"] / y["n_active_orgs"]
    last = SET["production"]["last_complete_year"]  # partial final years are omitted
    for g in ["TR-IFCN", "TR-nonIFCN", "EN-FCN"]:
        s = y[(y.group == g) & (y.year >= 2009) & (y.year <= last[g])]
        group_line(ax, s.year, s.n_reports, g)
    ax.set_yscale("log")
    ax.set_ylabel("Reports per active organisation (log scale)" if per_org else "Reports (log scale)")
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
    # no legend: the event panels use the group colours and line styles of the topic-profile panel above them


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
                  ("sentiment_polarity", "Sentiment polarity (TR only)"), ("atesman", "Ateşman (TR only)")]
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
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.25), gridspec_kw={"width_ratios": [1, 1.1]})
    panel_group_production(axes[0], per_org=True)
    axes[0].set_title("(a) Reports per organisation and year")
    panel_first_verifier(axes[1])
    axes[1].set_title("(b) First verifier (30-day episodes)")
    fig.tight_layout()
    save(fig, "fig_production_response")


def fig_topics_events():
    fig = plt.figure(figsize=(7.2, 4.8))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.55, 1], hspace=1.0)
    ax = fig.add_subplot(gs[0, :])
    panel_topic_profile(ax)
    ax.set_title("(a) Topic profiles (20 most prominent topics; ordered by the group with the highest share)")
    panel_events([fig.add_subplot(gs[1, i]) for i in range(5)], letters="bcdef")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.94, bottom=0.09, wspace=0.45)
    save(fig, "fig_topics_events")


def fig_verdicts_models():
    fig = plt.figure(figsize=(7.2, 4.35))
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
    fig.subplots_adjust(left=0.12, right=0.99, top=0.94, bottom=0.195)
    save(fig, "fig_verdicts_models")


def fig_overlap_semantic():
    fig = plt.figure(figsize=(7.2, 2.9))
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
    fig.subplots_adjust(left=0.13, right=0.99, top=0.91, bottom=0.31)
    save(fig, "fig_overlap_semantic")


def fig_depth():
    met = read("language_doc_metrics")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.0))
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


if __name__ == "__main__":
    for f in [fig_production_response, fig_topics_events, fig_verdicts_models, fig_overlap_semantic, fig_depth]:
        try:
            f()
        except FileNotFoundError as e:
            print("skipped", f.__name__, "(missing table)", e.filename)
