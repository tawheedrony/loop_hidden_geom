"""House style, data loading and panel helpers shared by all figures."""
import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator

from loopgeom.paths import FIGURES, METRICS

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # Arial if installed, else a fallback

BLUE, GREEN, RED, TEAL, VIOLET, GREY = COLORS = ["#0F4D92", "#8BCF8B", "#B64342", "#42949E", "#9A4D8E", "#CFCECE"]
GOLD = "#FFD700"
PRELUDE, CODA, LOOP = "#CFE0F3", "#F6CFCB", ("#F1F1F1", "#DCDCDC")  # loop shade alternates by pass
LW = 3
REF = dict(color="black", alpha=0.3, lw=LW, ls="--")

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"], "font.size": 16, "axes.linewidth": 2,
    "axes.spines.right": False, "axes.spines.top": False, "legend.frameon": False, "pdf.fonttype": 42,
})

# ------------------------------------------------------------------------------------------------------------- data

DATASETS = {"fineweb": "FineWeb documents", "wikitext": "WikiText passages"}
NAMES = dict(muse="Muse Glimmer 1.5", qwen35="Qwen3.5 4B", nanbeige42="Nanbeige 4.2 3B", nanbeige43="Nanbeige 4.3 3B",
             inkling="Inkling 2 Mini", inkling_base="Inkling 2 Mini Base", dory="Dory 2.0 4B", huginn="Huginn 3.5B")
MODELS = list(NAMES)  # columns: no loop first, then by released pass count


def read(name):
    return json.load(open(METRICS / f"{name}.json"))


def arrays(key, ds, what):
    return np.load(METRICS / f"{key}_{ds}_{what}.npz")


META = {k: read(f"{k}_meta") for k in MODELS}


def n_passes(key):
    return META[key]["loop"]["passes"] if "loop" in META[key] else 0


def title(key, sep="\n"):
    return NAMES[key] + sep + (f"({n_passes(key)} passes)" if n_passes(key) else "(not looped)")


def entering(d, ds):
    """Metrics of the state entering each application. Residual streams hold one more state, the final one."""
    if "input" in d[ds]:
        return d[ds]["input"]
    s = d[ds]["stream"]
    return dict(states=s["states"][:-1], cka=np.array(s["cka"])[:-1, :-1])


def skip_first(y):
    """Blank the embedding: last tokens repeat between texts, which breaks TwoNN and PCA."""
    return np.r_[np.nan, np.asarray(y, float)[1:]]


def metric(states, name):
    return np.array([s.get(name, np.nan) for s in states], float)


# ----------------------------------------------------------------------------------------------------------- layout


def panels(rows, cols, w, h, strip=0.9):
    """Data panels plus one legend-only axis along the bottom."""
    fig = plt.figure(figsize=(w * cols, h * rows + strip))
    grid = fig.add_gridspec(rows + 1, cols, height_ratios=[h] * rows + [strip * 0.5])
    ax = np.array([[fig.add_subplot(grid[r, c]) for c in range(cols)] for r in range(rows)], object)
    return fig, ax, legend_axis(fig, grid[rows, :])


def legend_axis(fig, cell):
    leg = fig.add_subplot(cell)
    leg.set_axis_off()
    return leg


def legend(leg, handles, labels, ncol=None, fontsize=18):
    leg.legend(handles, labels, loc="center", ncol=ncol or len(labels), fontsize=fontsize,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})


def line(color, **kw):
    return Line2D([0], [0], color=color, lw=LW, **kw)


REF_KEY = Line2D([0], [0], **REF)


def save(fig, name, formats=("png", "pdf"), dpi=300):
    fig.tight_layout(pad=2)
    out = FIGURES / name
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(f"{out}.{ext}", dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------- axes


def trend(ax, x, series, colors=COLORS):
    for y, c in zip(series, colors):
        ax.plot(x, y, color=c, lw=LW)


def fit_y(axes, margin=0.06):
    """Same limits for all axes, from everything drawn in them, reference lines included."""
    v = np.concatenate([np.asarray(ln.get_ydata(), float) for a in axes for ln in a.lines])
    lo, hi = np.nanmin(v), np.nanmax(v)
    for a in axes:
        a.set_ylim(lo - margin * (hi - lo), hi + margin * (hi - lo))


def log_y(ax, ticks, limits=None):
    ax.set_yscale("log")
    if limits:
        ax.set_ylim(*limits)
    plain_ticks(ax.yaxis, ticks)


def plain_ticks(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter("{x:g}")
    axis.set_minor_locator(NullLocator())


def pass_axis(ax, longest=64):
    ticks = [2 ** i for i in range(int(np.log2(longest)) + 1)]
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, ticks)  # also widens the axis to start at pass 1
    ax.xaxis.set_minor_locator(NullLocator())


def integer_ticks(*axes):
    for axis in axes:
        axis.set_major_locator(MaxNLocator(5, integer=True))


# --------------------------------------------------------------------------------------------- prelude, loop, coda


def sections(key, n):
    """[(start, end, colour, pass or None)] over n layer applications; empty without a loop."""
    if not n_passes(key):
        return []
    loop, passes = META[key]["loop"], n_passes(key)
    s, L = loop["start"], loop["end"] - loop["start"]
    out = [(0, s, PRELUDE, None)]
    out += [(s + p * L, s + (p + 1) * L, LOOP[p % 2], p + 1) for p in range(passes)]
    out += [(s + passes * L, n, CODA, None)]
    return [q for q in out if q[1] > q[0]]


def shade(ax, key, n, label=False, offset=0):
    """Background by section, with pass numbers above the panel."""
    parts = sections(key, n)
    for a, b, color, _ in parts:
        ax.axvspan(a - 0.5 + offset, b - 0.5 + offset, color=color, lw=0, zorder=0)
    loops = [(a, b, p) for a, b, _, p in parts if p]
    if not label or not loops:
        return
    if len(loops) > 6:
        loops = [(loops[0][0], loops[-1][1], None)]
    for a, b, p in loops:
        ax.text((a + b - 1) / 2 + offset, 1.01, f"pass {p}" if p else f"{n_passes(key)} passes",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=12)


def section_keys():
    patch = lambda c: Patch(facecolor=c, edgecolor="none")
    return ([patch(PRELUDE), tuple(map(patch, LOOP)), patch(CODA)],
            ["Prelude (before loop)", "Loop (shade alternates by pass)", "Coda (after loop)"])


def heatmap(ax, Z):
    Z = np.clip(np.array(Z, float), 0, 1)
    return ax.imshow(Z, cmap="magma", vmin=0, vmax=1, origin="lower", interpolation="nearest")


def layer_heatmap(ax, key, Z, offset=-0.5, lw=1.5, alpha=1.0):
    """Layer x layer map with white lines at pass boundaries and section strips on the top and right edges."""
    image, n = heatmap(ax, Z), len(Z)
    if n_passes(key):
        loop, passes = META[key]["loop"], n_passes(key)
        for p in (0, passes) if passes > 6 else range(passes + 1):
            x = loop["start"] + p * (loop["end"] - loop["start"]) + offset
            if max(offset, 0) < x < n - 1:
                ax.axhline(x, color="white", lw=lw, alpha=alpha)
                ax.axvline(x, color="white", lw=lw, alpha=alpha)
    for a, b, color, _ in sections(key, n):
        kw = dict(facecolor=color, edgecolor="none", clip_on=False)
        ax.add_patch(Rectangle((a - 0.5, 1.015), b - a, 0.045, transform=ax.get_xaxis_transform(), **kw))
        ax.add_patch(Rectangle((1.015, a - 0.5), 0.045, b - a, transform=ax.get_yaxis_transform(), **kw))
    integer_ticks(ax.xaxis, ax.yaxis)
    return image


def colorbar(fig, image, cell, label):
    bar = fig.colorbar(image, cax=fig.add_subplot(cell))
    bar.set_label(label)
    bar.outline.set_visible(False)


# ------------------------------------------------------------------------------- panels used by both figure sets

ALPHAS = (0, 0.25, 0.5, 0.75, 1.0)
EDITS = [("v1", "Dominant direction removed", RED), ("rand", "Random direction removed", BLUE),
         ("match_dir", "Same size, random direction", TEAL), ("match_noise", "Same size, random per token", GREEN)]
REMOVED = ("0", "1", "2", "5", "10")
REMOVED_COLORS = ["black", BLUE, TEAL, GREEN, RED]
REMOVED_LABELS = ["No PC removed", "Top 1", "Top 2", "Top 5", "Top 10 removed"]


def edit_style(kind):
    """The random-direction line is wider, because the dominant-direction line lies on top of it at zero."""
    wide = kind == "rand"
    return dict(lw=LW * (2.4 if wide else 1), marker="o", ms=13 if wide else 7)


def edit_curve(z, site, kind, reps=2000):
    """alpha, mean change in loss, and its 95% bootstrap CI over documents"""
    cond = z[f"cond_{site}"].tolist()
    alphas = [x for x in ALPHAS[1:] if f"{kind}@{x}" in cond]
    d = np.stack([z[f"nll_{site}"][cond.index(f"{kind}@{x}")] - z["base"] for x in alphas])
    sample = np.random.default_rng(0).integers(0, d.shape[1], (reps, d.shape[1]))
    lo, hi = np.percentile(d[:, sample].mean(-1), [2.5, 97.5], axis=-1)
    return [np.r_[0, v] for v in (alphas, d.mean(1), lo, hi)]


def ablation_panel(ax, key, ds, site):
    z = arrays(key, ds, "ablate")
    ax.axhline(0, **REF)
    for kind, _, color in EDITS[1:] + EDITS[:1]:
        x, y, lo, hi = edit_curve(z, site, kind)
        ax.fill_between(x, lo, hi, color=color, alpha=0.2, lw=0)
        ax.plot(x, y, color=color, **edit_style(kind))
    ax.set_yscale("symlog", linthresh=0.1, linscale=0.6)
    ax.set_ylim(-0.12, 14)
    plain_ticks(ax.yaxis, [-0.1, 0, 0.1, 1, 10])
    plain_ticks(ax.xaxis, ALPHAS)
    share = float(arrays(key, ds, "directions")[f"share_{site}"])
    ax.text(0.04, 0.95, f"top PC = {share:.0%} of variance", transform=ax.transAxes, va="top", fontsize=13)


def edit_legend(leg, **kw):
    legend(leg, [Line2D([0], [0], color=c, **edit_style(k)) for k, _, c in EDITS], [e[1] for e in EDITS], **kw)


def update_map(ax, u):
    """CKA between the updates of pass 1 (y) and pass 2 (x)."""
    image = heatmap(ax, u["fineweb"]["update"]["first_map"])
    ax.set_xlabel("Layer in pass 2" if u["looped"] else "Layer in second half")
    ax.set_ylabel("Layer in pass 1" if u["looped"] else "Layer in first half")
    integer_ticks(ax.xaxis, ax.yaxis)
    return image


def update_bars(ax, u, width=0.38):
    """Same vs different layers, averaged over consecutive passes. Returns [(x, dataset, kind)]."""
    ticks = []
    for i, (ds, kind) in enumerate((ds, kind) for ds in DATASETS for kind in ("update", "state")):
        x = i + 0.35 * (i > 1)
        ticks.append((x, ds, kind))
        for j, (which, color) in enumerate((("matched", RED), ("unmatched", GREY))):
            y = np.mean([s[which] for s in u[ds][kind]["stats"]])
            ax.bar(x + (j - 0.5) * width, y, width, color=color, edgecolor="black", lw=1.5)
    ax.set_ylim(0, 1.04)
    return ticks


BAR_KEYS = [Rectangle((0, 0), 1, 1, fc=c, ec="black", lw=1.5) for c in (RED, GREY)]
