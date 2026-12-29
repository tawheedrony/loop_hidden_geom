"""Rank, dimension and CKA for every layer application, and the pass-count sweep with confidence intervals (CPU).

    python -m loopgeom.analyze MODEL [MODEL ...]      -> metrics/{model}.json
"""
import sys

import numpy as np
import torch

from .geometry import analysis_view, cka_vector, gram, layer, load_meta, load_states, save_json, state_metrics
from .paths import DATASETS, METRICS


def profile(A):
    """Metrics of every state and the CKA between all pairs."""
    states, vectors = [], []
    for i in range(A.shape[1]):
        X = layer(A, i)
        states.append(state_metrics(X))
        same = len(states[-1]) == 1  # only the norm: all texts share this state, CKA is undefined
        vectors.append(torch.zeros(len(X) ** 2) if same else cka_vector(gram(X)))
    V = torch.stack(vectors)
    return dict(states=states, cka=(V @ V.T).numpy().round(4).tolist())


def loss_sweep(key, dataset, released, reps=2000):
    """Loss per pass count, with paired bootstrap CIs of the difference to the released count."""
    z, rng = np.load(METRICS / f"{key}_{dataset}_sweep.npz"), np.random.default_rng(0)
    nll, passes = z["nll"], z["passes"].tolist()
    sample = rng.integers(0, nll.shape[1], (reps, nll.shape[1]))
    diff = (nll - nll[passes.index(released)])[:, sample].mean(-1)
    return dict(passes=passes, nll=nll.mean(1).tolist(),
                nll_diff_ci=np.percentile(diff, [2.5, 97.5], axis=-1).T.tolist())


def analyze(key):
    meta = load_meta(key)
    res = dict(meta=meta)
    for ds in DATASETS:
        views = {analysis_view(key)} | ({"stream"} if key == "inkling" else set())  # stream: to show the block artifact
        res[ds] = {v: profile(load_states(key, ds, v)) for v in sorted(views)}
        if "loop" in meta:
            res[f"sweep_{ds}"] = loss_sweep(key, ds, meta["loop"]["passes"])
        print(key, ds, "done", flush=True)
    save_json(key, res)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        analyze(name)
