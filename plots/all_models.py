"""Full figures with all eight models -> figures/*.{png,pdf}

    python -m plots.all_models [name ...]
"""
import sys

import numpy as np
from matplotlib.ticker import FixedLocator

from . import style as s
from .style import COLORS, DATASETS, MODELS, REF, plt


def geometry_profile():
    """RankMe and TwoNN at the last token of 1024 texts; loss read out at every layer on 256 texts."""
    rows = [("rankme", "RankMe\n(effective rank)"), ("twonn", "TwoNN intrinsic\ndimension (log)"),
            ("nll", "NLL read out at layer\n(nats/token, log)")]
    fig, ax, leg = s.panels(3, len(MODELS), 4.6, 3.7)
    for c, k in enumerate(MODELS):
        d, n = s.read(k), s.META[k]["n_applications"]
        for r, (m, label) in enumerate(rows):
            a = ax[r, c]
            s.shade(a, k, n, label=r == 0, offset=int(m == "nll"))
            if m == "nll":
                y = [s.arrays(k, ds, "lens_nll")["nll"].mean(0) for ds in DATASETS]
                a.set_xlabel("Layer application")
            else:
                y = [s.metric(s.entering(d, ds)["states"], m) for ds in DATASETS]
            if m == "twonn":
                y = [s.skip_first(v) for v in y]
            s.trend(a, range(len(y[0])), y)
            a.set_xlim(0, n)
            s.integer_ticks(a.xaxis)
            if c == 0:
                a.set_ylabel(label)
        ax[0, c].set_title(s.title(k), pad=26 if s.n_passes(k) else 8)
    s.fit_y(ax[0])
    for a in ax[1]:  # log: Huginn starts from noise, near 300
        s.log_y(a, [10, 20, 40, 100, 300], (10, 350))
    for a in ax[2]:  # log: Qwen and Huginn embeddings read out near 100 and 70
        s.log_y(a, [2, 5, 10, 20, 50], (2, 120))
    fig.align_ylabels(ax[:, 0])
    handles, labels = s.section_keys()
    s.legend(leg, [s.line(c) for c in COLORS[:2]] + handles, [*DATASETS.values()] + labels)
    s.save(fig, "geometry_profile")


def _map_grid(name, rows, get, bar, **kw):
    """One row of layer x layer maps per entry of rows {row key: label}."""
    n, nr = len(MODELS), len(rows)
    height = 4.9 * nr + (0.9 if nr > 1 else 1.0)
    fig = plt.figure(figsize=(4.6 * n + 1, height))
    grid = fig.add_gridspec(nr + 1, n + 1, width_ratios=[1] * n + [0.05], height_ratios=[5] * nr + [0.45])
    for r, (row, label) in enumerate(rows.items()):
        for c, k in enumerate(MODELS):
            a = fig.add_subplot(grid[r, c])
            image = s.layer_heatmap(a, k, get(k, row), **kw)
            if r == 0:
                a.set_title(s.title(k), pad=20 if s.n_passes(k) else 8)
            if r == nr - 1:
                a.set_xlabel("Layer application")
            if c == 0:
                a.set_ylabel((label + "\n" if label else "") + "Layer application")
        s.colorbar(fig, image, grid[r, n], bar)
    s.legend(s.legend_axis(fig, grid[nr, :]), *s.section_keys())
    s.save(fig, name)


def cka():
    data = {k: s.read(k) for k in MODELS}
    for ds in DATASETS:
        _map_grid(f"cka_{ds}", {ds: ""}, lambda k, row: s.entering(data[k], row)["cka"], "Debiased CKA")


def similarity():
    """Same layer in consecutive passes, each index against its own chance level. Huginn: first 4 of 32 passes."""
    rows = [("cca_r2", "CCA R²\n(top 50 PCs)"), ("pwcca", "PWCCA\n(top 50 PCs)"),
            ("svcca_r2", "SVCCA R²\n(99% variance)"), ("cka", "Linear CKA")]
    looped = [k for k in MODELS if s.n_passes(k)]
    data = {k: s.read(f"{k}_similarity") for k in looped}
    for ds in DATASETS:
        fig, ax, leg = s.panels(len(rows), len(looped), 4.6, 3.3)
        for c, k in enumerate(looped):
            d, loop = data[k][ds], s.META[k]["loop"]
            L = loop["end"] - loop["start"]
            pairs = [d["cross_pass"][f"{i + 1}-{i + 2}"] for i in range(min(loop["passes"] - 1, 3))]
            for r, (m, label) in enumerate(rows):
                a = ax[r, c]
                a.axhline(d["chance"][m], **REF)
                s.trend(a, range(L), [[np.nan if q is None else q[m] for q in pair] for pair in pairs])
                a.xaxis.set_major_locator(FixedLocator(range(0, L, 1 if L < 6 else 3 if L < 15 else 5)))
                if c == 0:
                    a.set_ylabel(label)
            ax[-1, c].set_xlabel("Layer within the loop")
            ax[0, c].set_title(s.title(k))
        for row in ax:
            s.fit_y(row)
        fig.align_ylabels(ax[:, 0])
        s.legend(leg, [s.line(c) for c in COLORS[:3]] + [s.REF_KEY],
                 ["Pass 1 vs 2", "Pass 2 vs 3", "Pass 3 vs 4", "Chance (shuffled prompts)"])
        s.save(fig, f"similarity_{ds}")


def pass_sweep():
    looped = [k for k in MODELS if s.n_passes(k)]
    data = {k: s.read(k) for k in looped}
    fig, ax, leg = s.panels(2, len(looped), 4.6, 3.8)
    bar = dict(color=s.BLUE, lw=s.LW, marker="o", ms=8, elinewidth=2, capsize=5, capthick=2)
    star = dict(ls="", marker="o", ms=14, mfc=s.GOLD, mec="black", mew=2)
    for c, k in enumerate(looped):
        for r, (ds, label) in enumerate((("fineweb", "FineWeb"), ("wikitext", "WikiText"))):
            a, d = ax[r, c], data[k][f"sweep_{ds}"]
            x, y = d["passes"], np.array(d["nll"])
            released = x.index(s.n_passes(k))
            ci = np.array(d["nll_diff_ci"]) + y[released]
            a.errorbar(x, y, yerr=np.abs(ci.T - y), **bar)
            a.plot(x[released], y[released], zorder=5, **star)
            if max(x) > 6:
                s.pass_axis(a)
            else:
                a.set_xticks(x)
            s.log_y(a, [2, 3, 5, 10, 20])
            if c == 0:
                a.set_ylabel(f"{label} NLL\n(nats/token, log)")
        ax[0, c].set_title(s.title(k))
        ax[1, c].set_xlabel("Passes through the loop")
    values = np.concatenate([d[f"sweep_{ds}"]["nll"] for d in data.values() for ds in DATASETS])
    for a in ax.flat:
        a.set_ylim(values.min() / 1.12, values.max() * 1.12)
    fig.align_ylabels(ax[:, 0])
    s.legend(leg, [s.Line2D([0], [0], **star), leg.errorbar([], [], yerr=[], **bar)],
             ["Pass count the model ships with", "Other counts (95% CI of paired difference)"])
    s.save(fig, "pass_sweep")


def huginn_convergence():
    t = s.read("huginn_traj")
    fig, ax, leg = s.panels(2, 3, 5.6, 4.2)
    plots = [("Change per pass\n(relative, log)", lambda q: [np.nan] + q["step"]),
             ("Gap between random starts\n(1 = gap between prompts, log)", lambda q: q["seed_gap"]),
             ("Debiased CKA\nwith pass 64", lambda q: q["cka_final"]),
             ("RankMe\n(effective rank)", lambda q: s.metric(q["states"], "rankme")),
             ("TwoNN\nintrinsic dimension", lambda q: s.metric(q["states"], "twonn")),
             ("Debiased CKA between\nrandom starts", lambda q: q["cka_seed"])]
    for i, (a, (label, get)) in enumerate(zip(ax.flat, plots)):
        s.trend(a, range(1, 65), [get(t[ds]) for ds in DATASETS])
        if i < 2:
            a.set_yscale("log")
        else:
            s.fit_y([a])
        a.axvline(32, **REF)
        a.set_ylabel(label)
        a.set_xlabel("Pass")
        s.pass_axis(a)
    s.legend(leg, [s.line(c) for c in COLORS[:2]] + [s.REF_KEY], [*DATASETS.values(), "Default pass count (32)"])
    s.save(fig, "huginn_convergence")


def huginn_controls():
    """Left: 16-bit rounding sets the plateau. Right: the early dimension is the random start."""
    precision, start = s.read("huginn_precision"), s.read("huginn_start")
    fig, ax, leg = s.panels(2, 2, 7, 4.2, strip=1.5)
    for (a, b), (ds, label) in zip(ax, (("fineweb", "FineWeb"), ("wikitext", "WikiText"))):
        s.trend(a, range(2, 65), [precision[ds][p] for p in ("bfloat16", "float32")], COLORS[3:5])
        a.set_yscale("log")
        a.set_ylim(2e-4, 2)
        a.set_ylabel(f"{label}\nChange per pass (log)")
        s.trend(b, range(1, 17), [start[ds][k]["twonn"] for k in ("own", "shared", "zero")])
        s.fit_y([b])
        b.set_ylabel(f"{label}\nTwoNN intrinsic dim.")
        s.pass_axis(a)
        s.pass_axis(b, 16)
        a.set_xlabel("Pass")
        b.set_xlabel("Pass")
    fig.align_ylabels()
    s.legend(leg, [s.line(COLORS[i]) for i in (3, 4, 0, 1, 2)],
             ["16-bit (bfloat16)", "32-bit (float32)", "Random start per prompt", "Same random start", "Zero start"],
             ncol=3, fontsize=16)
    s.save(fig, "huginn_controls")


def inkling_block_artifact():
    """Raw layer outputs restart every six layers; what each layer reads does not."""
    d, n = s.read("inkling")["wikitext"], s.META["inkling"]["n_applications"]
    fig, ax, leg = s.panels(1, 2, 7, 4.4, strip=1.5)
    for a, m, label in zip(ax[0], ("norm", "twonn"), ("Mean norm (log)", "TwoNN intrinsic dimension")):
        s.shade(a, "inkling", n, label=True, offset=1)
        for i, view in enumerate(("input", "stream")):
            y = s.metric(d[view]["states"], m)
            s.trend(a, np.arange(len(y)) + (view == "input"), [s.skip_first(y) if m == "twonn" else y], [COLORS[i]])
        a.set_ylabel(label)
        a.set_xlabel("Layer application")
        a.set_xlim(0, n + 1)
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_ylim(9, 600)
    s.fit_y([ax[0, 1]])
    handles, labels = s.section_keys()
    s.legend(leg, [s.line(c) for c in COLORS[:2]] + handles, ["Layer input (used here)", "Raw layer output"] + labels,
             ncol=3)
    s.save(fig, "inkling_block_artifact")


# --------------------------------------------------------------------------------------------- dominant direction


def _direction_frame(a, k, n, c, top, label):
    s.shade(a, k, n, label=top)
    a.set_xlim(0, n - 1)
    s.integer_ticks(a.xaxis)
    if c == 0:
        a.set_ylabel(label)
    if top:
        a.set_title(s.title(k), pad=26 if s.n_passes(k) else 8)


def direction_profile():
    fig, ax, leg = s.panels(3, len(MODELS), 4.6, 3.5)
    labels = ["Top-1 PC share\nof variance", "Top-1 share, highest-\nnorm 10% removed",
              "|cos| of top PC,\nFineWeb vs WikiText"]
    for c, k in enumerate(MODELS):
        d = s.read(f"{k}_direction")
        n = len(d["fineweb"]["top1"])
        s.trend(ax[0, c], range(n), [s.skip_first(d[ds]["top1"]) for ds in DATASETS])
        s.trend(ax[1, c], range(n), [s.skip_first(s.metric(d[ds]["trimmed"], "top1")) for ds in DATASETS])
        s.trend(ax[2, c], range(n), [s.skip_first(d["align_cross"])], [s.VIOLET])
        for r in range(3):
            _direction_frame(ax[r, c], k, n, c, r == 0, labels[r])
            ax[r, c].set_ylim(0, 1.04 if r == 2 else 0.85)
        ax[2, c].set_xlabel("Layer application")
    fig.align_ylabels(ax[:, 0])
    handles, names = s.section_keys()
    s.legend(leg, [s.line(c) for c in (s.BLUE, s.GREEN, s.VIOLET)] + handles,
             [*DATASETS.values(), "Between datasets"] + names)
    s.save(fig, "boundary_direction_profile")


def direction_alignment():
    data = {k: s.read(f"{k}_direction") for k in MODELS}
    _map_grid("boundary_direction_alignment", DATASETS, lambda k, ds: data[k][ds]["align"], "|cos| between top PCs",
              offset=0.5, lw=0.8, alpha=0.7)


def pc_removal():
    data = {k: s.read(f"{k}_direction") for k in MODELS}
    labels = ["RankMe\n(effective rank)", "TwoNN intrinsic\ndimension (log)", "CKA with\nprevious layer"]
    for ds in DATASETS:
        fig, ax, leg = s.panels(3, len(MODELS), 4.6, 3.6)
        for c, k in enumerate(MODELS):
            d = data[k][ds]
            n = len(d["top1"])
            for r, m in enumerate(("rankme", "twonn")):
                y = [s.skip_first(s.metric(d["removal"][q], m)) for q in s.REMOVED]
                s.trend(ax[r, c], range(n), y, s.REMOVED_COLORS)
            previous = [np.r_[np.nan, np.nan, np.diag(np.array(d["cka"][q]), 1)[1:]] for q in s.REMOVED]
            s.trend(ax[2, c], range(n), previous, s.REMOVED_COLORS)
            for r in range(3):
                _direction_frame(ax[r, c], k, n, c, r == 0, labels[r])
            ax[0, c].set_ylim(0, 780)
            s.log_y(ax[1, c], [10, 20, 40, 100, 300], (8, 400))
            ax[2, c].set_ylim(0, 1.04)
            ax[2, c].set_xlabel("Layer application")
        fig.align_ylabels(ax[:, 0])
        handles, names = s.section_keys()
        s.legend(leg, [s.line(c) for c in s.REMOVED_COLORS] + handles, s.REMOVED_LABELS + names)
        s.save(fig, f"pc_removal_{ds}")


def pc_removal_cka():
    data = {k: s.read(f"{k}_direction") for k in MODELS}
    rows = {"0": "All components", "1": "Top PC removed", "10": "Top 10 PCs removed"}
    for ds in DATASETS:
        _map_grid(f"pc_removal_cka_{ds}", rows, lambda k, q: data[k][ds]["cka"][q], "Debiased CKA",
                  offset=0.5, lw=0.8, alpha=0.7)


def direction_ablation():
    """Row 1: at the pass boundary (Qwen: its own spike). Row 2: same edit mid-pass, with that layer's own top PC."""
    columns = [("nanbeige42", 22, 11, 1), ("nanbeige43", 22, 11, 1), ("dory", 38, 26, 1), ("dory", 62, 50, 2),
               ("dory", 86, 74, 3), ("dory", 110, 98, 4), ("qwen35", 27, 14, 0)]
    for ds in DATASETS:
        fig, ax, leg = s.panels(2, len(columns), 4.3, 3.7)
        for c, (k, boundary, middle, p) in enumerate(columns):
            s.ablation_panel(ax[0, c], k, ds, boundary)
            s.ablation_panel(ax[1, c], k, ds, middle)
            at, away = (f"end of pass {p}", f"mid-pass {p}") if p else ("own spike, no loop", "mid-network")
            ax[0, c].set_title(f"{s.NAMES[k]}\n{at} (layer {boundary})", fontsize=16)
            ax[1, c].set_title(f"{away} (layer {middle})", fontsize=16)
            ax[1, c].set_xlabel(r"Edit strength $\alpha$")
        ax[0, 0].set_ylabel("At the boundary\nchange in NLL (nats/token)")
        ax[1, 0].set_ylabel("Away from it\nchange in NLL (nats/token)")
        fig.align_ylabels(ax[:, 0])
        s.edit_legend(leg)
        s.save(fig, "boundary_direction_ablation" + ("" if ds == "fineweb" else f"_{ds}"))


def update_similarity():
    n = len(MODELS)
    fig = plt.figure(figsize=(4.6 * n + 1, 9.6))
    grid = fig.add_gridspec(3, n + 1, width_ratios=[1] * n + [0.05], height_ratios=[5, 4, 0.5])
    for c, k in enumerate(MODELS):
        u, a, b = s.read(f"{k}_updates"), fig.add_subplot(grid[0, c]), fig.add_subplot(grid[1, c])
        image = s.update_map(a, u)
        a.set_title(s.title(k))
        ticks = s.update_bars(b, u)
        names = dict(fineweb="FineWeb", wikitext="WikiText")
        b.set_xticks([x for x, *_ in ticks], [f"{names[ds]}\n{kind}s" for _, ds, kind in ticks], fontsize=12)
        if c == 0:
            b.set_ylabel("Mean CKA between\nconsecutive passes")
    s.colorbar(fig, image, grid[0, n], "Debiased CKA")
    s.legend(s.legend_axis(fig, grid[2, :]), s.BAR_KEYS, ["Same layer in both passes", "Different layers"])
    s.save(fig, "update_similarity")


FIGURES = [geometry_profile, cka, similarity, pass_sweep, huginn_convergence, huginn_controls, inkling_block_artifact,
           direction_profile, direction_alignment, pc_removal, pc_removal_cka, direction_ablation, update_similarity]

if __name__ == "__main__":
    for f in FIGURES:
        if len(sys.argv) == 1 or f.__name__ in sys.argv[1:]:
            f()
            print(f.__name__, "done", flush=True)
