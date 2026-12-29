"""Narrow figures for the blog post: six representative models, at most three panels per row -> figures/blog/*.png

    python -m plots.blog [name ...]
"""
import sys

from PIL import Image

from . import style as s
from .style import COLORS, DATASETS, FIGURES, REF, plt

SIX = ["muse", "qwen35", "nanbeige42", "inkling", "dory", "huginn"]
WIDTH = 1632  # twice the width of the page
SMOOTH = ("cka", "update_similarity")  # heatmaps would show bands with 256 colours


def save(fig, name):
    s.save(fig, f"blog/{name}", ["png"], dpi=200)
    path = FIGURES / "blog" / f"{name}.png"
    im = Image.open(path).convert("RGB")
    im = im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.LANCZOS)
    if name not in SMOOTH:
        im = im.quantize(256, dither=Image.Dither.NONE)
    im.save(path, optimize=True)


def _layers(name, get, label, ylim=None, log=None, offset=0, colors=COLORS, labels=None, models=SIX, cols=3):
    """One panel per model; get(model) returns the lines."""
    rows = -(-len(models) // cols)
    fig, ax, leg = s.panels(rows, cols, 4.6 if cols == 3 else 6.6, 3.6, strip=1.5)
    for i, (a, k) in enumerate(zip(ax.flat, models)):
        n, y = s.META[k]["n_applications"], get(k)
        s.shade(a, k, n, label=True, offset=offset)
        s.trend(a, range(len(y[0])), y, colors)
        a.set_xlim(0, n)
        s.integer_ticks(a.xaxis)
        a.set_title(s.title(k, " "), pad=24 if s.n_passes(k) else 8)
        if i % cols == 0:
            a.set_ylabel(label)
        if i >= len(models) - cols:
            a.set_xlabel("Layer application")
        if log:
            s.log_y(a, *log)
        else:
            a.set_ylim(*ylim)
    names = labels or [*DATASETS.values()]
    handles, sections = s.section_keys()
    s.legend(leg, [s.line(c) for c in colors[:len(names)]] + handles, names + sections, ncol=4 if labels else 3,
             fontsize=15)
    save(fig, name)


def _states(metric):
    def get(k):
        d = s.read(k)
        return [s.skip_first(s.metric(s.entering(d, ds)["states"], metric)) for ds in DATASETS]
    return get


def rankme():
    _layers("rankme", _states("rankme"), "RankMe (effective rank)", ylim=(0, 640))


def twonn():
    _layers("twonn", _states("twonn"), "TwoNN dimension (log)", log=([10, 20, 40, 100, 300], (10, 350)))


def nll():
    _layers("nll", lambda k: [s.arrays(k, ds, "lens_nll")["nll"].mean(0) for ds in DATASETS],
            "NLL read out at layer (log)", log=([2, 5, 10, 20, 50], (2, 120)), offset=1)


def top_direction():
    def get(k):
        d = s.read(f"{k}_direction")
        return [s.skip_first(d[ds]["top1"]) for ds in DATASETS]
    _layers("top_direction", get, "Top PC share of variance", ylim=(0, 0.85))


def pc_removal():
    def get(k):
        d = s.read(f"{k}_direction")["fineweb"]["removal"]
        return [s.skip_first(s.metric(d[q], "rankme")) for q in s.REMOVED]
    _layers("pc_removal", get, "RankMe (effective rank)", ylim=(0, 780), colors=s.REMOVED_COLORS,
            labels=s.REMOVED_LABELS, models=["nanbeige42", "dory", "inkling", "qwen35"], cols=2)


def direction_alignment():
    """|cos| of every layer's top PC with the top PC at the first pass boundary."""
    boundary = dict(nanbeige42=22, dory=38)

    def get(k):
        d = s.read(f"{k}_direction")
        return [s.skip_first(d[ds]["align"][boundary[k]]) for ds in DATASETS]
    _layers("direction_alignment", get, "|cos| with top PC at\nend of pass 1", ylim=(0, 1.05), models=[*boundary],
            cols=2)


def cka():
    fig = plt.figure(figsize=(14.4, 10.6))
    grid = fig.add_gridspec(3, 4, width_ratios=[1] * 3 + [0.05], height_ratios=[5, 5, 0.45])
    for i, k in enumerate(SIX):
        r, c = divmod(i, 3)
        a = fig.add_subplot(grid[r, c])
        image = s.layer_heatmap(a, k, s.entering(s.read(k), "fineweb")["cka"], lw=1.2)
        a.set_title(s.title(k, " "), pad=20 if s.n_passes(k) else 8)
        if c == 0:
            a.set_ylabel("Layer application")
        if r == 1:
            a.set_xlabel("Layer application")
    s.colorbar(fig, image, grid[:2, 3], "Debiased CKA")
    s.legend(s.legend_axis(fig, grid[2, :]), *s.section_keys(), ncol=3, fontsize=15)
    save(fig, "cka")


def similarity():
    rows = [("cka", "Linear CKA"), ("cca_r2", "CCA R² (top 50 PCs)"), ("svcca_r2", "SVCCA R² (99% var.)")]
    fig, ax, leg = s.panels(3, 3, 4.6, 3.1, strip=1)
    for c, k in enumerate(["nanbeige42", "inkling", "dory"]):
        d = s.read(f"{k}_similarity")["fineweb"]
        pairs = [d["cross_pass"][f"{i + 1}-{i + 2}"] for i in range(s.n_passes(k) - 1)]
        for r, (m, label) in enumerate(rows):
            a = ax[r, c]
            a.axhline(d["chance"][m], **REF)
            s.trend(a, range(len(pairs[0])), [[q[m] for q in pair] for pair in pairs])
            a.set_ylim(0, 1.04)
            s.integer_ticks(a.xaxis)
            if c == 0:
                a.set_ylabel(label)
        ax[0, c].set_title(s.title(k, " "))
        ax[-1, c].set_xlabel("Layer within the loop")
    fig.align_ylabels(ax[:, 0])
    s.legend(leg, [s.line(c) for c in COLORS[:3]] + [s.REF_KEY],
             ["Pass 1 vs 2", "Pass 2 vs 3", "Pass 3 vs 4", "Chance (shuffled texts)"], fontsize=15)
    save(fig, "similarity")


def pass_sweep():
    fig, ax, leg = s.panels(2, 2, 6.6, 3.6, strip=1)
    for i, (a, k) in enumerate(zip(ax.flat, ["nanbeige42", "inkling", "dory", "huginn"])):
        d = s.read(k)
        for c, ds in zip(COLORS, DATASETS):
            q = d[f"sweep_{ds}"]
            a.plot(q["passes"], q["nll"], color=c, lw=s.LW, marker="o", ms=7)
        a.axvline(s.n_passes(k), **REF)
        a.set_title(s.title(k, " "))
        a.margins(y=0.1)
        if k == "huginn":
            s.pass_axis(a)
        if i % 2 == 0:
            a.set_ylabel("Final NLL (nats/token)")
        if i > 1:
            a.set_xlabel("Passes run")
    s.legend(leg, [s.line(c) for c in COLORS[:2]] + [s.REF_KEY], [*DATASETS.values(), "Released pass count"])
    save(fig, "pass_sweep")


def huginn_convergence():
    t, precision, start = s.read("huginn_traj"), s.read("huginn_precision"), s.read("huginn_start")
    fig, ax, leg = s.panels(2, 2, 6.6, 3.8, strip=1.6)
    step, gap, rounding, dimension = ax.flat
    s.trend(step, range(2, 65), [t[ds]["step"] for ds in DATASETS])
    s.trend(gap, range(1, 65), [t[ds]["seed_gap"] for ds in DATASETS])
    s.trend(rounding, range(2, 65), [precision["fineweb"][p] for p in ("bfloat16", "float32")], COLORS[3:5])
    starts = [s.RED, "black", s.GREY]
    s.trend(dimension, range(1, 17), [start["wikitext"][k]["twonn"] for k in ("own", "shared", "zero")], starts)
    labels = ["Change per pass (relative)", "Gap between random starts", "Change per pass, FineWeb", "TwoNN, WikiText"]
    for a, label in zip(ax.flat, labels):
        if a is not dimension:
            a.axvline(32, **REF)
            a.set_yscale("log")
        s.pass_axis(a, 16 if a is dimension else 64)
        a.set_ylabel(label)
        a.set_xlabel("Pass")
    s.legend(leg, [s.line(c) for c in COLORS[:2]] + [s.REF_KEY] + [s.line(c) for c in COLORS[3:5] + starts],
             [*DATASETS.values(), "Released pass count", "16-bit", "32-bit", "Own random start", "Shared random start",
              "Zero start"], ncol=4, fontsize=14)
    save(fig, "huginn_convergence")


def direction_ablation():
    fig, ax, leg = s.panels(2, 3, 4.6, 3.6, strip=1.5)
    columns = [("nanbeige42", 22, 11, 1), ("dory", 38, 26, 1), ("dory", 110, 98, 4)]
    for c, (k, boundary, middle, p) in enumerate(columns):
        for r, (site, where) in enumerate(((boundary, "end"), (middle, "middle"))):
            s.ablation_panel(ax[r, c], k, "fineweb", site)
            ax[r, c].set_title(f"{s.NAMES[k]}, {where} of pass {p}", fontsize=15)
        ax[1, c].set_xlabel(r"Edit strength $\alpha$")
    ax[0, 0].set_ylabel("At the boundary\nchange in NLL")
    ax[1, 0].set_ylabel("Mid-pass\nchange in NLL")
    fig.align_ylabels(ax[:, 0])
    s.edit_legend(leg, ncol=2, fontsize=15)
    save(fig, "boundary_direction_ablation")


def update_similarity():
    fig = plt.figure(figsize=(14.4, 9.6))
    grid = fig.add_gridspec(3, 4, width_ratios=[1] * 3 + [0.05], height_ratios=[5, 3.6, 0.5])
    for c, k in enumerate(["qwen35", "inkling", "dory"]):
        u, a, b = s.read(f"{k}_updates"), fig.add_subplot(grid[0, c]), fig.add_subplot(grid[1, c])
        image = s.update_map(a, u)
        a.set_title(s.title(k, " "))
        ticks = s.update_bars(b, u)
        b.set_xticks([x for x, *_ in ticks], [f"{kind}s" for *_, kind in ticks], fontsize=12)
        for x, name in ((0.5, "FineWeb"), (2.85, "WikiText")):
            b.text(x, -0.17, name, transform=b.get_xaxis_transform(), ha="center", va="top", fontsize=14)
        if c == 0:
            b.set_ylabel("Mean CKA")
    s.colorbar(fig, image, grid[0, 3], "Debiased CKA")
    s.legend(s.legend_axis(fig, grid[2, :]), s.BAR_KEYS, ["Same layer position", "Different layers"])
    save(fig, "update_similarity")


ALL = [rankme, twonn, nll, top_direction, cka, similarity, huginn_convergence, pass_sweep, direction_alignment,
       pc_removal, direction_ablation, update_similarity]

if __name__ == "__main__":
    for f in ALL:
        if len(sys.argv) == 1 or f.__name__ in sys.argv[1:]:
            f()
            print(f.__name__, "done", flush=True)
