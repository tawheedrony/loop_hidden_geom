"""Model registry. `load(key)` hides how each model is wired behind one `Probe` interface.

Terms: a *layer application* is one execution of a layer. A looped layer is applied once per pass, so Inkling's 24
layers give 48 applications. `prelude` = layers before the loop, `coda` = layers after it.
"""
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, PreTrainedTokenizerFast

# key: (display name, Hugging Face repo, revision used for the published results)
MODELS = {
    "muse": ("Muse Glimmer 1.5", "meta-models/Muse-Glimmer-1.5-30B", "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"),
    "qwen35": ("Qwen3.5 4B", "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "nanbeige42": ("Nanbeige 4.2 3B", "Nanbeige/Nanbeige4.2-3B", "b82e54bd609793562a75cbf9337970a93369eab5"),
    "nanbeige43": ("Nanbeige 4.3 3B", "Nanbeige/Nanbeige4.3-3B", "2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12"),
    "inkling": ("Inkling 2 Mini", "thinkingmachines/Inkling-2-Mini", "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"),
    "inkling_base": ("Inkling 2 Mini Base", "thinkingmachines/Inkling-2-Mini-Base",
                     "b733a3f3232b24bf3f8015d80ca16705d972d40a"),
    "dory": ("Dory 2.0 4B", "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16", "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"),
    "huginn": ("Huginn 3.5B", "tomg-group-umd/huginn-0125", "bb6621b65e90b6a4b9b29ef88dc83866d450470c"),
}
NEEDED = ["config.json", "generation_config.json", "tokenizer*", "special_tokens_map.json", "added_tokens.json",
          "chat_template*", "*.py", "*.safetensors", "*.safetensors.index.json"]


@dataclass
class Probe:
    key: str
    model: torch.nn.Module
    tok: object
    text: torch.nn.Module  # the text decoder
    blocks: list  # layers, in weight order
    lens: Callable  # the model's final norm, applied to any state for the logit lens
    meta: dict = field(default_factory=dict)  # n_layers, n_applications, d_model, order, loop=dict(start, end, passes)
    passes_config: tuple = None  # (config object, attribute) that sets the number of passes
    runner: object = None  # Huginn only

    @property
    def inkling(self):
        return self.key.startswith("inkling")

    def run(self, ids, mask, rows):
        """Normalized final hidden state. `rows` identifies the prompts (it seeds Huginn's random start)."""
        if self.runner:
            return self.runner.run(ids, rows, self.meta["loop"]["passes"])
        return self.model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state

    def logits(self, z):
        """Normalized state -> logits, including the model's own scaling and softcap (they change the loss)."""
        logits = self.model.get_output_embeddings()(z.to(torch.bfloat16)).float()
        if self.key == "muse":
            c = self.model.config.text_config
            cap = c.final_logit_softcapping
            return torch.tanh(logits * c.output_multiplier / cap) * cap
        return self.model.logit_softcap(logits) if hasattr(self.model, "logit_softcap") else logits

    def token_loss(self, z, targets, chunk=2048):
        """Cross-entropy of normalized states z [n, d] against targets [n]."""
        return torch.cat([F.cross_entropy(self.logits(z[i:i + chunk]), targets[i:i + chunk], reduction="none")
                          for i in range(0, len(z), chunk)])

    def text_loss(self, h, ids, mask, chunk=2048):
        """Mean next-token loss of every text in the batch."""
        ok = mask[:, 1:].bool()
        loss = self.token_loss(h[:, :-1][ok], ids[:, 1:][ok], chunk)
        total = torch.zeros(len(ids), device=loss.device).index_add(0, ok.nonzero()[:, 0], loss)
        return (total / mask[:, 1:].sum(1)).cpu().numpy()


def last_token(h, idx):
    """h [B, T, ...] -> the state at position idx of every row, in float32."""
    return h[torch.arange(h.shape[0], device=h.device), idx].float()


def snapshot(key):
    _, repo, revision = MODELS[key]
    return snapshot_download(repo, revision=revision, allow_patterns=NEEDED)


def loop_meta(n_layers, d_model, start=None, end=None, passes=None, layer_types=None):
    if passes is None:
        return dict(n_layers=n_layers, n_applications=n_layers, d_model=d_model)
    order = [*range(start), *list(range(start, end)) * passes, *range(end, n_layers)]
    return dict(n_layers=n_layers, n_applications=len(order), d_model=d_model, order=order, layer_types=layer_types,
                loop=dict(start=start, end=end, passes=passes))


def _load_multimodal(key):
    """Muse, Qwen and Inkling: supported by transformers. Only the text decoder is used."""
    path = snapshot(key)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    text, c = model.model.language_model, model.config.text_config
    loop = {}
    if key.startswith("inkling"):
        loop = dict(start=c.loop_layer_index_start, end=c.loop_layer_index_end, passes=c.loop_num_passes)
    meta = loop_meta(c.num_hidden_layers, c.hidden_size, **loop)
    return Probe(key, model, AutoTokenizer.from_pretrained(path), text, list(text.layers), text.norm, meta,
                 (text.config, "loop_num_passes") if loop else None)


def _load_nanbeige(key):
    """All 22 layers run twice; norm(output of pass 1) is fed straight back in."""
    path = snapshot(key)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    # Nanbeige 4.2 fills its non-persistent rotary buffer in __init__, which transformers 5 leaves uninitialised after
    # loading. Recompute it (a no-op for 4.3).
    rotary = [m for m in model.modules() if hasattr(m, "inv_freq")]
    for m in rotary:
        if hasattr(m, "base"):
            m.inv_freq = 1 / (m.base ** (torch.arange(0, m.dim, 2, device="cuda").float() / m.dim))
    assert rotary and all(m.inv_freq[0] == 1 and (m.inv_freq.diff() < 0).all() for m in rotary), "bad rotary buffer"
    model, c = model.eval(), model.config
    meta = loop_meta(c.num_hidden_layers, c.hidden_size, 0, c.num_hidden_layers, c.num_loops,
                     getattr(c, "layer_types", None))
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return Probe(key, model, tok, model.model, list(model.model.layers), model.model.norm, meta, (c, "num_loops"))


def _load_dory(key):
    """14 + 24 x 4 + 14 sublayers; an attention, recurrent or MLP sublayer counts as one layer."""
    from .dory2 import Dory2ForCausalLM

    path = snapshot(key)
    model = Dory2ForCausalLM.from_pretrained(path)
    c, text = model.config, model.model
    meta = loop_meta(c.num_hidden_layers, c.hidden_size, c.n_input_layers, c.n_input_layers + c.n_recurrent_layers,
                     c.n_recurrent_loops, c.layer_types)
    # AutoTokenizer validates config.json, whose "mlp" layer type transformers rejects
    tok = PreTrainedTokenizerFast(tokenizer_file=f"{path}/tokenizer.json")
    tok.pad_token = tok.convert_ids_to_tokens(c.pad_token_id)
    return Probe(key, model, tok, text, list(text.layers), text.norm_f, meta, (c, "n_recurrent_loops"))


def _load_huginn(key):
    from .huginn import Runner, load_model

    path = snapshot(key)
    model = load_model(path)
    c, t = model.config, model.transformer
    start, end = c.n_layers_in_prelude, c.n_layers_in_prelude + c.n_layers_in_recurrent_block
    meta = loop_meta(end + c.n_layers_in_coda, c.n_embd, start, end, c.mean_recurrence)
    return Probe(key, model, AutoTokenizer.from_pretrained(path), t, [*t.prelude, *t.core_block, *t.coda], t.ln_f, meta,
                 runner=Runner(model))


def load(key):
    if key not in MODELS:
        raise SystemExit(f"unknown model {key!r}; choose from {', '.join(MODELS)}")
    special = dict(nanbeige42=_load_nanbeige, nanbeige43=_load_nanbeige, dory=_load_dory, huginn=_load_huginn)
    return special.get(key, _load_multimodal)(key)
