"""Geometry of a cloud of states X [N, D], and similarity between two clouds of the same N texts."""
import json

import numpy as np
import torch

from .paths import ACTS, METRICS


def gram(X):
    X = X.double()
    X = X - X.mean(0)
    return X @ X.T


def u_center(K):
    """U-centered Gram matrix (Szekely & Rizzo, 2014): <A, B> becomes an unbiased HSIC up to a constant.
    Plain linear CKA is inflated when D > N, which holds for every model here."""
    n, K = K.shape[0], K.clone()
    K.fill_diagonal_(0)
    s = K.sum(0) / (n - 2)
    K = K - s[None] - s[:, None] + K.sum() / ((n - 1) * (n - 2))
    return K.fill_diagonal_(0)


def cka_vector(K):
    """Gram matrix -> unit vector; the dot product of two of them is their debiased linear CKA."""
    U = u_center(K).flatten()
    return (U / U.norm()).float()


def rankme(eigenvalues):
    """Exponential of the entropy of the normalized spectrum (Garrido et al., 2023)."""
    p = eigenvalues / eigenvalues.sum() + 1e-7
    return float(np.exp(-(p * np.log(p)).sum()))


def twonn(X, discard=0.1):
    """TwoNN intrinsic dimension (Facco et al., 2017): slope of -log(1 - F(mu)) against log(mu), where mu is the ratio
    of the distances to the second and first neighbour. The largest 10% of ratios are discarded."""
    X = X.float()
    d = torch.cdist(X, X)
    d.fill_diagonal_(float("inf"))
    d = d.topk(2, largest=False).values
    d = d[d[:, 0] > 1e-6 * float(X.norm(dim=-1).mean())]  # drop exact duplicates
    n = len(d)
    mu = (d[:, 1] / (d[:, 0] + 1e-10)).sort().values[:int(n * (1 - discard))]
    x, y = torch.log(mu + 1e-8), -torch.log(1 - torch.arange(len(mu)) / n + 1e-8)
    return float((x * y).sum() / (x * x).sum())  # NaN if all ratios are 1, as for embeddings of repeated tokens


def state_metrics(X):
    X = X.float()
    norm = float(X.norm(dim=-1).mean())
    if (X - X[0]).abs().max() == 0:
        return dict(norm=norm)  # all texts share one state
    ev = torch.linalg.eigvalsh(gram(X)).flip(0).clamp(min=0)[:-1].numpy()
    return dict(rankme=rankme(ev), twonn=twonn(X), top1=float(ev[0] / ev.sum()), norm=norm)


def analysis_view(key):
    """Layer inputs where layer outputs are only partial (see extract.py), else the residual stream."""
    return "input" if key.startswith("inkling") or key == "huginn" else "stream"


def load_meta(key):
    return json.load(open(METRICS / f"{key}_meta.json"))


def load_states(key, dataset, view=None):
    return np.load(ACTS / f"{key}_{dataset}_{view or analysis_view(key)}.npy", mmap_mode="r")


def layer(A, i):
    """State i of a memory-mapped [N, L, D] array."""
    return torch.from_numpy(np.array(A[:, i]))


def save_json(name, data):
    json.dump(data, open(METRICS / f"{name}.json", "w"))
