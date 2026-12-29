"""CCA, PWCCA, SVCCA and CKA of the same looped layer in different passes (CPU).

    python -m loopgeom.similarity MODEL [MODEL ...]      -> metrics/{model}_similarity.json

  cca_r2    mean squared canonical correlation on the top 50 PCs. Without truncation CCA is always 1 when D >= N - 1.
  pwcca     projection-weighted CCA (Morcos et al., 2018) on the same PCs
  svcca_r2  SVCCA (Raghu et al., 2017): PCs holding 99% of the variance
  cka, cka_debiased   linear CKA (Kornblith et al., 2019)
`chance` holds the same indices after shuffling the texts of one state.
"""
import sys

import numpy as np
import torch

from .geometry import layer, load_meta, load_states, save_json, u_center
from .paths import DATASETS

TOP_K, VARIANCE = 50, 0.99


def decompose(X):
    X = X.double()
    X = X - X.mean(0)
    G = X @ X.T
    ev, U = torch.linalg.eigh(G)
    ev, U = ev.flip(0).clamp(min=0), U.flip(1)
    if ev[0] <= 1e-9 * max(1.0, float(X.pow(2).sum())):
        return None  # all texts share one state
    rank = int((ev > ev[0] * 1e-10).sum())
    n_var = min(rank, int((ev.cumsum(0) / ev.sum() < VARIANCE).sum()) + 1)
    C, top = u_center(G), U[:, :min(TOP_K, rank)]
    return dict(top=top, proj=top.T @ X, sv=U[:, :n_var], gram=G / G.norm(), centered=C / C.norm())


def compare(a, b, perm=None):
    rows = slice(None) if perm is None else perm
    W, rho, _ = torch.linalg.svd(a["top"].T @ b["top"][rows], full_matrices=False)
    rho = rho.clamp(0, 1)
    weight = (W.T @ a["proj"]).abs().sum(1)
    sv = torch.linalg.svdvals(a["sv"].T @ b["sv"][rows]).clamp(0, 1)
    return dict(cca_r2=float((rho ** 2).mean()), pwcca=float((weight * rho).sum() / weight.sum()),
                svcca_r2=float((sv ** 2).mean()), cka=float((a["gram"] * b["gram"][rows][:, rows]).sum()),
                cka_debiased=float((a["centered"] * b["centered"][rows][:, rows]).sum()))


def analyze(key):
    loop, res = load_meta(key).get("loop"), {}
    if not loop:
        return print(key, "has no loop, skipped")
    start, L, passes = loop["start"], loop["end"] - loop["start"], loop["passes"]
    for ds in DATASETS:
        A = load_states(key, ds)
        dec = {i: decompose(layer(A, i)) for i in range(start, start + passes * L)}  # i = state entering application i
        cross = {f"{p + 1}-{q + 1}": [(start + p * L + j, start + q * L + j) for j in range(L)]
                 for p in range(passes) for q in range(p + 1, passes)}
        perm = torch.from_numpy(np.random.default_rng(0).permutation(A.shape[0]))
        valid = [(i, j) for i, j in cross["1-2"] if dec[i] is not None]
        chance = [compare(dec[i], dec[j], perm) for i, j in valid[::max(1, len(valid) // 6)]]
        res[ds] = dict(
            cross_pass={name: [None if dec[i] is None or dec[j] is None else compare(dec[i], dec[j]) for i, j in pairs]
                        for name, pairs in cross.items()},
            chance={m: float(np.mean([c[m] for c in chance])) for m in chance[0]})
        print(key, ds, "done", flush=True)
    save_json(f"{key}_similarity", res)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        analyze(name)
