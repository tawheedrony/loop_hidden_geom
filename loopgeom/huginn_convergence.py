"""Does Huginn's loop converge, and does the random start matter?

    python -m loopgeom.huginn_convergence trajectory     # CPU, after `extract huginn` -> metrics/huginn_traj.json
    python -m loopgeom.huginn_convergence precision      # GPU -> metrics/huginn_precision.json
    python -m loopgeom.huginn_convergence start          # GPU -> metrics/huginn_start.json

trajectory : states after passes 1..64, two random starts per text.
  step      mean |x_k - x_{k-1}| / |x_{k-1}|
  seed_gap  distance between the two starts of a text / mean distance between texts (0 = same end state)
  cka_final, cka_seed   debiased CKA with pass 64, and with the other start at the same pass
precision  : is the plateau in step size 16-bit rounding? (8 texts per dataset)
start      : is the high early dimension just the per-text noise? (512 texts; own, shared or zero start)
"""
import sys

import numpy as np
import torch

from .data import batches, load_texts
from .geometry import cka_vector, gram, save_json, state_metrics
from .paths import ACTS, DATASETS


def step_size(X):
    """X [N, passes, D] -> relative change per pass [N, passes - 1]."""
    return (X[:, 1:] - X[:, :-1]).norm(dim=-1) / X[:, :-1].norm(dim=-1)


def trajectory():
    res = {}
    for ds in DATASETS:
        a, b = torch.from_numpy(np.load(ACTS / f"huginn_{ds}_traj.npz")["states"])
        n, T = a.shape[:2]
        gap, states, Va, Vb = [], [], [], []
        for k in range(T):
            d = torch.cdist(a[:, k], b[:, k])
            between = (d.sum() - d.diag().sum()) / (n * (n - 1))
            gap.append(float((d.diag() / between).mean()))
            states.append(state_metrics(a[:, k]))
            Va.append(cka_vector(gram(a[:, k])))
            Vb.append(cka_vector(gram(b[:, k])))
        Va, Vb = torch.stack(Va), torch.stack(Vb)
        res[ds] = dict(step=step_size(a).mean(0).tolist(), seed_gap=gap, states=states,
                       cka_final=(Va @ Va[-1]).tolist(), cka_seed=(Va * Vb).sum(1).tolist())
    save_json("huginn_traj", res)


@torch.no_grad()
def run_passes(p, texts, stride, passes, seed=0, **start):
    from .models import last_token

    X = torch.zeros(len(texts), passes, p.meta["d_model"])
    for rows, ids, mask in batches(p.tok, texts, 512, 8192):
        idx, steps = mask.sum(1) - 1, []
        p.runner.run(ids, rows * stride, passes, seed, on_step=lambda k, x: steps.append(last_token(x, idx)), **start)
        X[rows] = torch.stack(steps, 1).cpu()
    return X


def precision(p):
    res = {ds: {} for ds in DATASETS}
    for name, dtype in (("bfloat16", torch.bfloat16), ("float32", torch.float32)):
        p.model.to(dtype)
        for ds in DATASETS:
            texts = load_texts(ds, 1024)[::128]
            res[ds][name] = step_size(run_passes(p, texts, 1, 64)).mean(0).tolist()
    save_json("huginn_precision", res)


def start(p):
    res = {ds: {} for ds in DATASETS}
    for ds in DATASETS:
        texts = load_texts(ds, 512)
        for name, kw in (("own", {}), ("shared", dict(shared=True)), ("zero", dict(scale=0.0))):
            X = run_passes(p, texts, 2, 16, **kw)
            metrics = [state_metrics(X[:, k]) for k in range(X.shape[1])]
            res[ds][name] = {m: [s.get(m) for s in metrics] for m in ("rankme", "twonn")}
    save_json("huginn_start", res)


if __name__ == "__main__":
    for task in sys.argv[1:]:
        if task == "trajectory":
            trajectory()
        else:
            from .models import load

            dict(precision=precision, start=start)[task](load("huginn"))
        print(task, "done", flush=True)
