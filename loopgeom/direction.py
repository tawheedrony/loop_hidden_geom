"""The dominant direction (top principal component) of every layer state, and the geometry without it (CPU).

    python -m loopgeom.direction MODEL [MODEL ...]      -> metrics/{model}_direction.json

  top1         share of the variance on the top PC;  coord : its largest coordinate [index, |value|]
  align        |cos| between the top PCs of all layer pairs;  align_cross : FineWeb vs WikiText, per layer
  trimmed      share, and |cos| with the full top PC, without the 10% of texts with the largest norm
  removal[k]   RankMe and TwoNN after removing the top k PCs;  cka[k] : debiased CKA after the same removal
"""
import sys

import torch

from .geometry import cka_vector, layer, load_meta, load_states, rankme, save_json, twonn
from .paths import DATASETS

REMOVED = (0, 1, 2, 5, 10)
TRIM = 0.10


def principal_components(X):
    X = X.double()
    X = X - X.mean(0)
    w, U = torch.linalg.eigh(X @ X.T)
    w, U = w.flip(0).clamp(min=0), U.flip(1)
    top = X.T @ U[:, 0]
    return w, U, top / top.norm()


def analyze(key):
    res, directions = dict(meta=load_meta(key)), {}
    for ds in DATASETS:
        A = load_states(key, ds)
        r = res[ds] = dict(top1=[], coord=[], trimmed=[], removal={k: [] for k in REMOVED}, cka={})
        tops, vectors = [], {k: [] for k in REMOVED}
        for i in range(A.shape[1]):
            X = layer(A, i)
            w, U, top = principal_components(X)
            tops.append(top)
            r["top1"].append(float(w[0] / w.sum()))
            j = int(top.abs().argmax())
            r["coord"].append([j, float(top[j].abs())])
            keep = X.double().norm(dim=1).argsort()[:round(len(X) * (1 - TRIM))]
            w_trim, _, top_trim = principal_components(X[keep])
            r["trimmed"].append(dict(top1=float(w_trim[0] / w_trim.sum()), cos=float((top_trim @ top).abs())))
            scores = U * w.sqrt()  # same distances and Gram matrix as X
            for k in REMOVED:
                S = scores.clone()
                S[:, :k] = 0
                spectrum = w.clone()
                spectrum[:k] = 0
                spectrum = spectrum.sort(descending=True).values[:-1].numpy()
                r["removal"][k].append(dict(rankme=rankme(spectrum), twonn=twonn(S)))
                vectors[k].append(cka_vector(S @ S.T))
        directions[ds] = V = torch.stack(tops)
        r["align"] = (V @ V.T).abs().numpy().round(4).tolist()
        for k in REMOVED:
            G = torch.stack(vectors.pop(k))
            r["cka"][k] = (G @ G.T).numpy().round(4).tolist()
        print(key, ds, "done", flush=True)
    a, b = (directions[ds] for ds in DATASETS)
    res["align_cross"] = (a * b).sum(1).abs().tolist()
    save_json(f"{key}_direction", res)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        analyze(name)
