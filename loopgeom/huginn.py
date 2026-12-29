"""Huginn-0125 (Geiping et al., 2025): 2 prelude layers, 4 core layers x 32 passes, 2 coda layers.

The core state starts from random noise. Here the noise is seeded per prompt, so results do not depend on batching.
"""
import torch
from transformers.dynamic_module_utils import get_class_from_dynamic_module

PASSES = (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64)


def load_model(path):
    cls = get_class_from_dynamic_module("raven_modeling_minimal.RavenForCausalLM", path)
    cls._tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}  # transformers 5 wants a dict
    return cls.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()


class Runner:
    """Same computation as RavenForCausalLM.forward, with a seeded start and access to every pass."""

    def __init__(self, model):
        self.model, self.t = model, model.transformer

    def noise(self, like, rows, seed, shared=False, scale=1.0):
        """The model's own truncated-normal initial state: one draw per prompt, or one for all if `shared`."""
        std = self.model.config.init_values["std"]
        x = torch.empty(len(rows), 512, like.shape[-1], device="cuda")
        for j, row in enumerate(rows):
            g = torch.Generator("cuda").manual_seed(seed * 1_000_003 + (7 if shared else int(row)))
            torch.nn.init.trunc_normal_(x[j], 0.0, std, -3 * std, 3 * std, generator=g)
        return (x[:, :like.shape[1]] * self.model.emb_scale).to(like.dtype) * scale

    def coda(self, x, freqs):
        x = self.t.ln_f(x)
        for i, block in enumerate(self.t.coda):
            x = block(x, freqs, torch.tensor(-1 - i))
        return self.t.ln_f(x)

    def run(self, ids, rows, passes, seed=0, exits=(), on_exit=None, on_step=None, **start):
        """Final state after `passes` passes.

        on_step(k, state) is called after every pass. on_exit(k, final) is called for k in `exits` with the output of
        the k-pass model: stopping after pass k is exactly that model, so one long run covers all pass counts.
        """
        freqs, h = self.model.freqs_cis[:, :ids.shape[1]], self.t.wte(ids) * self.model.emb_scale
        for i, block in enumerate(self.t.prelude):
            h = block(h, freqs, torch.tensor(i))
        x = self.noise(h, rows, seed, **start)
        for k in range(1, passes + 1):
            x, _ = self.model.core_block_forward(x, h, freqs, None, None, torch.tensor(1), k - 1)
            if on_step:
                on_step(k, x)
            if k in exits:
                on_exit(k, self.coda(x, freqs))
        return None if exits or on_step else self.coda(x, freqs)
