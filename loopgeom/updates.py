"""Does a shared layer write similar updates in consecutive passes? (CPU)

    python -m loopgeom.updates MODEL [MODEL ...]      -> metrics/{model}_updates.json

The update of layer l in pass t is U[t, l] = output - input. For passes t and t + 1 we take the debiased CKA between
all pairs U[t, l], U[t + 1, m] and compare matched (l = m) with unmatched (l != m) layers, and do the same for the
layer outputs ("state"). Models without a loop are cut into two halves of equal depth, whose weights differ.

A layer's input is the state below it, with two exceptions: where the model changes the state between passes (saved by
`python -m loopgeom.ablate MODEL inputs`), and at Inkling's block starts, where the residual sum restarts at zero.
"""
import sys

import numpy as np
import torch

from .geometry import cka_vector, gram, layer, load_meta, load_states, save_json
from .paths import ACTS, DATASETS

HANDOFF = ("nanbeige42", "nanbeige43", "dory")
INKLING_BLOCK = 6


def updates_and_states(key, ds, meta):
    """Two lists [pass][layer] of [N, D] tensors."""
    n, loop, stream = meta["n_applications"], meta.get("loop"), load_states(key, ds, "stream")
    order = meta.get("order") or list(range(n))
    inputs = load_states(key, ds, "input") if key == "huginn" else None
    if key in HANDOFF:
        z = np.load(ACTS / f"{key}_{ds}_passinput.npz")
        handoff = dict(zip(z["points"].tolist(), z["x"].swapaxes(0, 1)))

    def update(i):
        out = layer(stream, i + 1)
        if key.startswith("inkling") and order[i] % INKLING_BLOCK == 0:
            return out
        if inputs is not None:
            return out - layer(inputs, i)
        if key in HANDOFF and i in handoff:
            return out - torch.from_numpy(handoff[i])
        return out - layer(stream, i)

    if loop:
        L = loop["end"] - loop["start"]
        passes = [range(loop["start"] + q * L, loop["start"] + (q + 1) * L) for q in range(loop["passes"])]
    else:
        passes = [range(n // 2), range(n // 2, 2 * (n // 2))]
    return [[update(i) for i in p] for p in passes], [[layer(stream, i + 1) for i in p] for p in passes]


def matched_vs_unmatched(M, rng, reps=10000):
    """`best`: how often a layer's most similar partner is itself. `p`: permutation test of the layer matching."""
    L = len(M)
    index, matched = np.arange(L), float(np.diag(M).mean())
    res = dict(matched=matched, unmatched=float(M[~np.eye(L, dtype=bool)].mean()),
               best=float(((M.argmax(1) == index).mean() + (M.argmax(0) == index).mean()) / 2), p=None)
    if L > 4:
        shuffled = np.array([M[index, rng.permutation(L)].mean() for _ in range(reps)])
        res["p"] = float((1 + (shuffled >= matched).sum()) / (1 + reps))
    return res


def analyze(key):
    meta = load_meta(key)
    res = dict(meta=meta, looped="loop" in meta)
    for ds in DATASETS:
        rng, res[ds] = np.random.default_rng(0), {}
        for kind, Z in zip(("update", "state"), updates_and_states(key, ds, meta)):
            V = [torch.stack([cka_vector(gram(x)) for x in p]) for p in Z]
            maps = [(a @ b.T).numpy() for a, b in zip(V, V[1:])]
            stats = [matched_vs_unmatched(m, rng) for m in maps]
            res[ds][kind] = dict(first_map=maps[0].round(4).tolist(), stats=stats)
        mean = {kind: {q: round(float(np.mean([s[q] for s in res[ds][kind]["stats"]])), 3)
                       for q in ("matched", "unmatched", "best")} for kind in ("update", "state")}
        print(key, ds, mean, flush=True)
    save_json(f"{key}_updates", res)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        analyze(name)
