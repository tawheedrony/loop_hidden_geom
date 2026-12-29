"""Run a model once per dataset and save what the analysis needs (GPU).

    python -m loopgeom.extract MODEL [--dataset fineweb wikitext] [--tasks lens sweep states] [--limit 64]

lens   : next-token loss when the model's own output head is applied after every layer application (256 texts)
         -> metrics/{model}_{dataset}_lens_nll.npz, nll [texts, 1 + L], index 0 = embedding
sweep  : final loss for each number of loop passes (same 256 texts) -> metrics/{model}_{dataset}_sweep.npz
         Huginn also saves the state after passes 1..64 for two random starts -> acts/huginn_{dataset}_traj.npz
states : last-token hidden state at every layer application (1024 texts) -> acts/{model}_{dataset}_{view}.npy
         stream [N, 1 + L, D] : layer outputs, index 0 = embedding
         input  [N, L, D]     : what each layer reads (Inkling and Huginn only)

Why `input`: an Inkling layer outputs a partial sum that restarts at layers 0, 6, 12 and 18, with earlier blocks kept
separately. Raw outputs therefore jump every six layers for reasons unrelated to looping. In Huginn the input includes
the prompt re-injection at the start of each pass.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import batches, load_texts
from .models import MODELS, last_token, load
from .paths import ACTS, DATASETS, METRICS

MAX_LEN = 512
N_NOISE_KEYS = 1024  # Huginn: a text gets the same random start whether 256 or 1024 texts are used


def _first(out):
    return out[0] if isinstance(out, tuple) else out


def _arg(args, kwargs, i, name):
    return args[i] if len(args) > i else kwargs[name]


# ---------------------------------------------------------------------------------------------------------- states


class Recorder:
    """Last-token state at every layer application, collected with forward hooks."""

    def __init__(self, probe):
        self.probe, self.idx, self.stream, self.input = probe, None, [], []
        self.views = {"stream": probe.meta["n_applications"] + 1}
        if probe.inkling or probe.key == "huginn":
            self.views["input"] = probe.meta["n_applications"]
        self.hooks = [b.register_forward_hook(self._on_layer, with_kwargs=True) for b in probe.blocks]
        if probe.inkling:
            self.hooks += [b.attention_input.register_forward_hook(self._on_attention_input)
                           for b in probe.blocks if b.attention_input is not None]

    def reset(self, idx):
        self.idx, self.stream, self.input = idx, [], []

    def _on_layer(self, module, args, kwargs, out):
        h_in = _arg(args, kwargs, 0, "hidden_states")
        if self.probe.key == "huginn" or (self.probe.inkling and not self.stream):  # layer 0 reads the embedding
            self.input.append(last_token(h_in, self.idx))
        if not self.stream:
            self.stream.append(last_token(h_in, self.idx))
        self.stream.append(last_token(_first(out), self.idx))

    def _on_attention_input(self, module, args, out):
        self.input.append(last_token(out[0], self.idx))

    def remove(self):
        for h in self.hooks:
            h.remove()


@torch.no_grad()
def save_states(p, dataset, limit=1024):
    texts, rec = load_texts(dataset, limit), Recorder(p)
    files = {v: np.lib.format.open_memmap(ACTS / f"{p.key}_{dataset}_{v}.npy", "w+", np.float32,
                                          (len(texts), n, p.meta["d_model"])) for v, n in rec.views.items()}
    for rows, ids, mask in batches(p.tok, texts, MAX_LEN, 8192):
        rec.reset(mask.sum(1) - 1)
        final = last_token(p.run(ids, mask, rows * (N_NOISE_KEYS // len(texts))), rec.idx)
        for view, n in rec.views.items():
            got = getattr(rec, view)
            assert len(got) == n, (view, len(got), n)
            files[view][rows] = torch.stack(got, 1).cpu().numpy()
        if not p.inkling:  # Inkling's last state still has to go through its block mixer
            error = (p.lens(rec.stream[-1].to(torch.bfloat16)).float() - final).norm(dim=-1) / final.norm(dim=-1)
            assert error.max() < 0.05, f"last recorded layer does not give the model's output ({error.max():.3f})"
    for f in files.values():
        f.flush()
    rec.remove()


# --------------------------------------------------------------------------------------------- loss at every layer


@torch.no_grad()
def save_lens_loss(p, dataset, limit=256, stride=4):
    """To save time the lens scores position 0 and every `stride`-th later position, weighted to estimate the mean over
    all tokens. `final` is the true output on the same tokens, `final_full` on all tokens."""
    texts, n_app, batch = load_texts(dataset, limit), p.meta["n_applications"], {}

    def text_mean(loss, row, weight):
        total = torch.zeros(batch["size"], device="cuda")
        return (total.index_add(0, row, loss * weight) / total.index_add(0, row, weight)).cpu().numpy()

    def score(h, blocks=None):
        h = h[batch["sel"]]
        if p.inkling:  # the model's own mixer over the residual blocks comes before its final norm
            h = p.text.final_input(blocks[:, None], h.float()[:, None])[0][:, 0]
        else:
            h = h.to(torch.bfloat16)
        batch["losses"].append(text_mean(p.token_loss(p.lens(h), batch["targets"]), batch["row"], batch["weight"]))

    def on_layer(module, args, kwargs, out):
        h_in, out, first = _arg(args, kwargs, 0, "hidden_states"), _first(out), not batch["losses"]
        blocks = None
        if p.inkling:
            blocks = _arg(args, kwargs, 1, "block_states")[batch["sel"]].float()
        if first:
            score(h_in, blocks)
        if p.inkling and module.is_block_boundary:
            blocks = torch.cat([blocks, h_in[batch["sel"]].float()[:, None]], 1)
        score(out, blocks)

    hooks = [b.register_forward_hook(on_layer, with_kwargs=True) for b in p.blocks]
    nll = np.zeros((len(texts), n_app + 1), np.float32)
    final, final_full = np.zeros(len(texts), np.float32), np.zeros(len(texts), np.float32)
    for rows, ids, mask in batches(p.tok, texts, MAX_LEN, 4096):
        has_next = torch.zeros_like(mask, dtype=torch.bool)
        has_next[:, :-1] = mask[:, 1:].bool()
        pos = torch.arange(ids.shape[1], device="cuda").expand_as(ids)
        sel = has_next & ((pos == 0) | (pos % stride == stride // 2))
        nxt = F.pad(ids[:, 1:], (0, 1))
        batch.update(size=len(rows), sel=sel, row=sel.nonzero()[:, 0], targets=nxt[sel], losses=[],
                     weight=torch.where(pos[sel] == 0, 1.0, float(stride)))
        out = p.run(ids, mask, rows * (N_NOISE_KEYS // len(texts)))
        assert len(batch["losses"]) == n_app + 1
        nll[rows] = np.stack(batch["losses"], 1)
        final[rows] = text_mean(p.token_loss(out[sel], nxt[sel]), batch["row"], batch["weight"])
        final_full[rows] = p.text_loss(out, ids, mask)
    for h in hooks:
        h.remove()
    print(f"[{p.key}/{dataset}] loss at last layer {nll[:, -1].mean():.4f}, true output on the same tokens "
          f"{final.mean():.4f}, on all tokens {final_full.mean():.4f}", flush=True)
    np.savez(METRICS / f"{p.key}_{dataset}_lens_nll.npz", nll=nll, final=final, final_full=final_full, stride=stride)


# ---------------------------------------------------------------------------------------------- loss per pass count


@torch.no_grad()
def save_pass_sweep(p, dataset, limit=256, passes=(1, 2, 3, 4, 5, 6)):
    texts = load_texts(dataset, limit)
    if p.runner:
        return _save_huginn_sweep(p, dataset, texts)
    config, attribute = p.passes_config
    released, nll = getattr(config, attribute), np.zeros((len(passes), len(texts)), np.float32)
    try:
        for i, n in enumerate(passes):
            setattr(config, attribute, n)
            for rows, ids, mask in batches(p.tok, texts, MAX_LEN, 4096):
                nll[i, rows] = p.text_loss(p.run(ids, mask, rows), ids, mask)
    finally:
        setattr(config, attribute, released)
    _save_sweep(p, dataset, passes, nll)


def _save_huginn_sweep(p, dataset, texts, seeds=(0, 1)):
    from .huginn import PASSES

    longest = max(PASSES)
    nll = np.zeros((len(seeds), len(PASSES), len(texts)), np.float32)
    traj = np.zeros((len(seeds), len(texts), longest, p.meta["d_model"]), np.float32)
    for seed in seeds:
        for rows, ids, mask in batches(p.tok, texts, MAX_LEN, 4096):
            idx, steps = mask.sum(1) - 1, []

            def on_exit(k, h):
                nll[seed, PASSES.index(k), rows] = p.text_loss(h, ids, mask)

            p.runner.run(ids, rows * (N_NOISE_KEYS // len(texts)), longest, seed, PASSES, on_exit,
                         lambda k, x: steps.append(last_token(x, idx)))
            traj[seed, rows] = torch.stack(steps, 1).cpu().numpy()
    np.savez(ACTS / f"huginn_{dataset}_traj.npz", states=traj)
    _save_sweep(p, dataset, PASSES, nll[0], nll_seed1=nll[1])


def _save_sweep(p, dataset, passes, nll, **extra):
    print(f"[{p.key}/{dataset}] loss per pass count", {k: f"{v:.3f}" for k, v in zip(passes, nll.mean(1))}, flush=True)
    np.savez(METRICS / f"{p.key}_{dataset}_sweep.npz", passes=passes, nll=nll, **extra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--dataset", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--tasks", nargs="+", default=["lens", "sweep", "states"], choices=["lens", "sweep", "states"])
    ap.add_argument("--limit", type=int, help="use fewer texts, for a quick test (a power of two up to 256)")
    a = ap.parse_args()
    ACTS.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    start = time.time()
    probe = load(a.model)
    json.dump(probe.meta, open(METRICS / f"{a.model}_meta.json", "w"))
    print(f"[{a.model}] loaded in {time.time() - start:.0f}s", flush=True)
    todo = dict(lens=save_lens_loss, sweep=save_pass_sweep, states=save_states)
    for ds in a.dataset:
        for task in a.tasks:
            if task == "sweep" and "loop" not in probe.meta:
                continue
            todo[task](probe, ds, **(dict(limit=a.limit) if a.limit else {}))
            print(f"[{a.model}/{ds}] {task} done at {time.time() - start:.0f}s", flush=True)
