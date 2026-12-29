"""Remove the dominant direction while the model runs, at pass boundaries and away from them (GPU).

    python -m loopgeom.ablate MODEL calibrate ablate [all_boundaries] [inputs] [check]

A *site* i is the raw residual state after i layer applications, before any norm or gated update between passes.

calibrate       mean and top 2 PCs at every site, from held-out documents -> metrics/{model}_{dataset}_directions.npz
ablate          h' = h - alpha ((h - mean) . v1) v1 at every token, then the rest of the model runs as usual
                -> metrics/{model}_{dataset}_ablate.npz: nll_{site} [conditions, documents], cond_{site}, base
  v1            the dominant direction
  rand          same formula with a random direction (one per document); removes almost no variance
  match_dir     same per-token size as the v1 edit, along a random direction (one per document)
  match_noise   same per-token size, a new random direction for every token
  full          also removes the mean along v1: h - alpha (h . v1) v1
  pc2           the second PC instead of the first
  v1_nosink     leaves the first token and tokens with extreme norm ("sinks") alone
  *_keepgain    the norm between passes divides by the RMS of the unedited state
  boundary_v1   (mid-pass sites) the direction of the nearest boundary
  noise_bfrac   (mid-pass sites) noise with the variance share that v1 has at the nearest boundary
all_boundaries  the same edit at every boundary in one run -> metrics/{model}_{dataset}_all_boundaries.npz
inputs          what the first layer of every pass, and of the coda, reads -> acts/{model}_{dataset}_passinput.npz
check           replayed model against the real one
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import batches, load_texts
from .models import last_token, load
from .paths import ACTS, DATASETS, METRICS

ALPHAS = (0.25, 0.5, 0.75, 1.0)
SINK_FACTOR = 5  # a token is a sink if its norm exceeds 5x the median at the first site
MAX_LEN = 256

# model: (boundary sites, mid-pass sites). Qwen has no loop; its "boundary" is its own variance spike at layer 27.
SITES = {
    "nanbeige42": ([22], [6, 11, 16, 28, 33, 38, 44]),
    "nanbeige43": ([22], [6, 11, 16, 28, 33, 38, 44]),
    "dory": ([38, 62, 86, 110], [26, 50, 74, 98]),
    "qwen35": ([27], [8, 14, 20, 24, 30]),
}


class Stepper:
    """The model as a list of layer applications acting on a dict of tensors S, so that any suffix of the network can
    be replayed from an edited state. S["h"] is the residual state; Dory also carries its loop state."""

    def __init__(self, key):
        self.p = load(key)
        self.key, self.text, self.n = key, self.p.text, self.p.meta["n_applications"]
        self.order = self.p.meta.get("order") or list(range(self.n))
        loop = self.p.meta.get("loop")
        self.start = loop["start"] if loop else None
        length = loop["end"] - loop["start"] if loop else 0
        self.ends = [loop["start"] + (q + 1) * length for q in range(loop["passes"])] if loop else []
        self.boundaries, self.midpass = SITES[key]
        self.sites = sorted(self.boundaries + self.midpass)

    def embed(self, ids):
        h = self.text.embed_tokens(ids)
        return dict(h=h, state=h, h_in=h) if self.key == "dory" else dict(h=h)

    def position_args(self, h):
        if self.key == "dory":
            return {}
        pos = torch.arange(h.shape[1], device=h.device)[None]
        if self.key == "qwen35":
            rotary = self.text.rotary_emb(h, pos[None].expand(3, h.shape[0], -1))
            return dict(position_embeddings=rotary, position_ids=pos.expand(h.shape[0], -1))
        return dict(position_ids=pos, cache_position=pos[0])

    def between(self, S, i, gain=None):
        """What the model does to the state between applications i - 1 and i. `gain` replaces the RMS that the norm
        at a pass boundary divides by."""
        if self.key.startswith("nanbeige") and i in self.ends and i < self.n:
            norm, h = self.text.norm, S["h"]
            S["h"] = norm(h) if gain is None else (norm.weight.float() * h.float() / gain).to(h.dtype)
        if self.key == "dory":
            self._dory_between(S, i, gain)
        return S

    def _dory_between(self, S, i, gain):
        """Gated state update and loop entry, as in Dory2Model.forward."""
        m, seam, passes = self.text, self.text.loop_seam, len(self.ends)
        if i == self.start:
            S["state"] = S["h_in"] = S["h"]
        if i in self.ends:
            j = self.ends.index(i)
            beta = torch.sigmoid(m.state_update.proj(S["x"])) * F.softplus(m.state_update.base_alpha_raw)
            new = S["state"] + beta * (S["h"] - S["state"])
            S["state"] = S["state"] + (float(j == 0) + seam.exit_gate(m.cond(j, passes))) * (new - S["state"])
        if i == self.ends[-1]:
            S["h"] = S["state"]
        elif i == self.start or i in self.ends:
            j = 0 if i == self.start else self.ends.index(i) + 1
            x = S["h"] = S["x"] = S["state"] + S["h_in"]
            if j:
                c = m.cond(j, passes)
                norm = seam.entry_norm
                nx = norm(x) if gain is None else (x.float() / gain * norm.weight.float()).to(x.dtype)
                S["h"] = (1 + seam.entry_gamma(c)) * nx + seam.entry_beta(c) + seam.input_mix(c) * S["h_in"]

    def gain(self, S, i):
        """RMS used by the norm at boundary i for the unedited state."""
        if self.key == "dory":
            x, eps = self.between(dict(S), i)["x"], self.text.loop_seam.entry_norm.eps
        else:
            x, eps = S["h"], self.text.norm.variance_epsilon
        return (x.float().pow(2).mean(-1, keepdim=True) + eps).sqrt()

    def layer(self, S, i, position):
        block = self.text.layers[self.order[i]]
        if self.key == "dory":
            step = None if i < self.start else sum(i >= e for e in self.ends)
            return block(S["h"], None if step is None else self.text.cond(step, len(self.ends)))
        extra = dict(loop_idx=i // self.p.meta["n_layers"]) if self.key == "nanbeige43" else {}
        out = block(S["h"], attention_mask=None, use_cache=False, **position, **extra)
        return out[0] if isinstance(out, tuple) else out

    def replay(self, S, i0=0, on_site=None, gain=None):
        """Run applications i0.. from the raw state at site i0; returns the normalized final state.
        on_site(i, S) is called at every later site and may edit S."""
        S = dict(S)
        position = self.position_args(S["h"])
        for i in range(i0, self.n):
            S = self.between(S, i, gain if i == i0 else None)
            S["h"] = self.layer(S, i, position)
            if on_site:
                on_site(i + 1, S)
        return self.p.lens(S["h"])

    def loss(self, z, ids, mask):
        return self.p.text_loss(z, ids, mask, chunk=4096)


# ------------------------------------------------------------------------------------------------------ calibration


def top_components(x, k=2):
    """-> mean, top k PCs as columns, all variances in descending order"""
    mean = x.mean(0)
    c = x - mean
    w, V = torch.linalg.eigh(c.T @ c / len(x))
    return mean, V[:, -k:].flip(1), w.flip(0)


@torch.no_grad()
def calibrate(st, ds, a, n_docs=512, tokens_per_doc=64):
    """Uses odd rows of the data file; evaluation and analysis use even rows. The first token and sink tokens are left
    out, because their few huge coordinates would otherwise define v1."""
    texts, rng = load_texts(ds)[1::2][:n_docs], np.random.default_rng(0)
    states = {i: [] for i in st.sites}
    for _, ids, mask in batches(st.p.tok, texts, MAX_LEN, 16384):
        lens = mask.sum(1).tolist()
        pick = [(r, q) for r, n in enumerate(lens) for q in rng.permutation(np.arange(1, n))[:tokens_per_doc]]
        row, col = torch.tensor(pick, device="cuda").T

        def collect(i, S):
            if i in states:
                states[i].append(S["h"][row, col].float())

        st.replay(st.embed(ids), on_site=collect)
    norm = torch.cat(states[st.sites[0]]).norm(dim=-1)
    median = float(norm.median())
    ok, out = norm < SINK_FACTOR * median, dict(median_norm=median)
    for i in st.sites:
        mean, V, w = top_components(torch.cat(states[i])[ok])
        out |= {f"mean_{i}": mean.cpu().numpy(), f"v1_{i}": V[:, 0].cpu().numpy(), f"v2_{i}": V[:, 1].cpu().numpy(),
                f"share_{i}": float(w[0] / w.sum())}
        print(f"{st.key} {ds} site {i}: top PC holds {w[0] / w.sum():.2f} of the variance", flush=True)
    np.savez(METRICS / f"{st.key}_{ds}_directions.npz", **out)


# --------------------------------------------------------------------------------------------------------- ablation


def eval_texts(ds, n):
    texts = load_texts(ds, 256)
    return [texts[i] for i in np.linspace(0, len(texts) - 1, n).round().astype(int)]


def conditions(st, i):
    """[(edit, alpha)] for site i"""
    if i not in st.boundaries:
        return ([("v1", x) for x in ALPHAS]
                + [(k, x) for k in ("rand", "match_dir", "match_noise") for x in (0.5, 1.0)]
                + [(k, 1.0) for k in ("full", "pc2", "v1_nosink", "boundary_v1", "noise_bfrac")])
    c = [(k, x) for k in ("v1", "rand", "match_dir", "match_noise") for x in ALPHAS]
    c += [("full", 0.5), ("full", 1.0), ("pc2", 1.0), ("v1_nosink", 1.0)]
    if i in st.ends[:-1]:  # a norm follows
        c += [("v1_keepgain", 1.0), ("full_keepgain", 1.0)]
    return c


def build_edits(st, i, h, sink, z, rows):
    """{edit: tensor subtracted from h at alpha = 1}"""
    get = lambda name, site: torch.from_numpy(z[f"{name}_{site}"]).cuda()
    generators = [torch.Generator("cuda").manual_seed(10_000 * i + int(r)) for r in rows]

    def random_directions(n):
        x = torch.stack([torch.randn(n, h.shape[-1], device="cuda", generator=g) for g in generators])
        return F.normalize(x, dim=-1)

    v1, v2, c = get("v1", i), get("v2", i), h - get("mean", i)
    per_doc, per_token = random_directions(1), random_directions(h.shape[1])
    size = (c @ v1)[..., None]
    nearest = min(st.boundaries, key=lambda b: abs(b - i))
    v_boundary = get("v1", nearest)
    boundary_size = c.norm(dim=-1, keepdim=True) * float(z[f"share_{nearest}"]) ** 0.5
    keep = ~sink[..., None]
    return dict(v1=size * v1, rand=(c * per_doc).sum(-1, keepdim=True) * per_doc, match_dir=size * per_doc,
                match_noise=size * per_token, full=(h @ v1)[..., None] * v1, pc2=(c @ v2)[..., None] * v2,
                boundary_v1=(c @ v_boundary)[..., None] * v_boundary, noise_bfrac=boundary_size * per_token * keep,
                v1_nosink=size * v1 * keep)


@torch.no_grad()
def ablate(st, ds, a, parallel=6):
    z, texts = np.load(METRICS / f"{st.key}_{ds}_directions.npz"), eval_texts(ds, a.docs)
    cond = {i: conditions(st, i) for i in st.sites}
    nll = {i: np.zeros((len(cond[i]), len(texts)), np.float32) for i in st.sites}
    base = np.zeros(len(texts), np.float32)
    for rows, ids, mask in batches(st.p.tok, texts, MAX_LEN, 8192):
        saved = {}

        def keep_state(i, S):
            if i in st.sites:
                saved[i] = {k: v.clone() for k, v in S.items()}

        base[rows] = st.loss(st.replay(st.embed(ids), on_site=keep_state), ids, mask)
        sink = saved[st.sites[0]]["h"].float().norm(dim=-1) > SINK_FACTOR * float(z["median_norm"])
        sink[:, 0] = True
        for i in st.sites:
            S = saved.pop(i)
            h = S["h"].float()
            edits = build_edits(st, i, h, sink, z, rows)

            def evaluate(js, gain=None):
                """Several conditions as one batch."""
                n = len(js)
                edited = [h - cond[i][j][1] * edits[cond[i][j][0].removesuffix("_keepgain")] for j in js]
                T = {k: v.repeat(n, *[1] * (v.ndim - 1)) for k, v in S.items()}
                T["h"] = torch.cat(edited).to(S["h"].dtype)
                final = st.replay(T, i, gain=None if gain is None else gain.repeat(n, 1, 1))
                for j, loss in zip(js, st.loss(final, ids.repeat(n, 1), mask.repeat(n, 1)).reshape(n, -1)):
                    nll[i][j, rows] = loss

            gained = [j for j, (kind, _) in enumerate(cond[i]) if kind.endswith("_keepgain")]
            plain = [j for j in range(len(cond[i])) if j not in gained]
            for q in range(0, len(plain), parallel):
                evaluate(plain[q:q + parallel])
            if gained:
                evaluate(gained, st.gain(S, i))
    out = {f"nll_{i}": nll[i] for i in st.sites}
    out |= {f"cond_{i}": np.array([f"{kind}@{alpha}" for kind, alpha in cond[i]]) for i in st.sites}
    np.savez(METRICS / f"{st.key}_{ds}_ablate.npz", base=base, sites=st.sites, boundary=st.boundaries, **out)
    for i in st.sites:
        change = " ".join(f"{k}:{nll[i][j].mean() - base.mean():+.3f}" for j, (k, x) in enumerate(cond[i]) if x == 1)
        where = "boundary" if i in st.boundaries else "mid-pass"
        print(f"{st.key} {ds} site {i} ({where}) base {base.mean():.3f} | {change}", flush=True)


@torch.no_grad()
def all_boundaries(st, ds, a):
    kinds = ("none", "v1", "match_dir", "match_noise")
    z, texts = np.load(METRICS / f"{st.key}_{ds}_directions.npz"), eval_texts(ds, a.docs)
    nll = np.zeros((len(kinds), len(texts)), np.float32)
    for rows, ids, mask in batches(st.p.tok, texts, MAX_LEN, 8192):
        g = torch.Generator("cuda").manual_seed(int(rows[0]))
        for q, kind in enumerate(kinds):

            def edit(i, S):
                if i not in st.boundaries or kind == "none":
                    return
                h, v1 = S["h"].float(), torch.from_numpy(z[f"v1_{i}"]).cuda()
                size = ((h - torch.from_numpy(z[f"mean_{i}"]).cuda()) @ v1)[..., None]
                direction = v1
                if kind != "v1":
                    n = 1 if kind == "match_dir" else h.shape[1]
                    direction = F.normalize(torch.randn(len(rows), n, h.shape[-1], device="cuda", generator=g), dim=-1)
                S["h"] = (h - size * direction).to(S["h"].dtype)

            nll[q, rows] = st.loss(st.replay(st.embed(ids), on_site=edit), ids, mask)
    np.savez(METRICS / f"{st.key}_{ds}_all_boundaries.npz", nll=nll, kinds=kinds, boundary=st.boundaries)
    print(st.key, ds, "all boundaries:", {k: f"{v:.3f}" for k, v in zip(kinds, nll.mean(1))}, flush=True)


# ------------------------------------------------------------------------------------------------- inputs and check


@torch.no_grad()
def inputs(st, ds, a):
    """Last token of the 1024 analysis texts; used by updates.py."""
    points = [st.start, *(e for e in st.ends if e < st.n)]
    texts = load_texts(ds, 1024)
    X = np.zeros((len(texts), len(points), st.p.meta["d_model"]), np.float32)
    for rows, ids, mask in batches(st.p.tok, texts, 512, 8192):
        S, idx = st.embed(ids), mask.sum(1) - 1
        position = st.position_args(S["h"])
        for i in range(points[-1] + 1):
            S = st.between(S, i)
            if i in points:
                X[rows, points.index(i)] = last_token(S["h"], idx).cpu().numpy()
            if i < points[-1]:
                S["h"] = st.layer(S, i, position)
    np.savez(ACTS / f"{st.key}_{ds}_passinput.npz", points=points, x=X)


@torch.no_grad()
def check(st, ds, a):
    site = st.boundaries[0]
    for rows, ids, mask in batches(st.p.tok, load_texts(ds, 8), 512, 2048):
        saved, real = {}, st.p.run(ids, mask, rows)

        def keep_state(i, S):
            if i == site:
                saved.update({k: v.clone() for k, v in S.items()})

        replayed = st.replay(st.embed(ids), on_site=keep_state)
        resumed = st.replay(saved, site)
        m = mask.bool()
        error = lambda x: float((x[m].float() - real[m].float()).norm() / real[m].float().norm())
        print(f"{st.key} {ds}: relative error of the replay {error(replayed):.5f}, resumed at site {site} "
              f"{error(resumed):.5f}", flush=True)


if __name__ == "__main__":
    tasks = dict(calibrate=calibrate, ablate=ablate, all_boundaries=all_boundaries, inputs=inputs, check=check)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=list(SITES))
    ap.add_argument("tasks", nargs="+", choices=list(tasks))
    ap.add_argument("--dataset", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--docs", type=int, default=96)
    args = ap.parse_args()
    stepper = Stepper(args.model)
    for task in args.tasks:
        for dataset in args.dataset:
            t = time.time()
            tasks[task](stepper, dataset, args)
            print(f"[{args.model}/{dataset}] {task} {time.time() - t:.0f}s", flush=True)
