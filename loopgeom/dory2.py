"""Inference-only PyTorch port of NVIDIA Dory2.0 (full-sequence, no cache).

transformers 5.27.1 has no `dory2` model. Semantics follow NVIDIA's reference in vLLM PR #69214
(vllm/model_executor/models/dory2.py and layers/mamba/gdn/gated_delta_product.py).

    h_in = input_block(emb);  state = h_in
    loop i: x = state + h_in;  h = x if i == 0 else entry_scale*norm(x) + entry_shift + mix*h_in
            h = 24 shared layers(h | c_i);  new = state + beta(x)*(h - state)
            state = state + exit_gate_i*(new - state)
    out = output_block(state | c_final)
c_i depends on (progress, loop budget), so the same weights act differently in every pass.
"""

import json
import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


def l2n(x):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def gated_delta_product(v, k, q, beta, g, chunk=8):
    """Recurrent layer over v [B,T,m,H,Dv], k [B,T,m,G,Dk], q [B,T,G,Dk] (k, q normalized), beta [B,T,m,H] and
    g [B,T,H] (log-decay). Groups of H/G value heads share one key.

    Per token: h *= exp(g); then m times h += beta (v - h k) k^T; then read h q. Solved exactly in chunks: the errors
    before each update satisfy a unit lower-triangular system."""
    B, T, m, H, Dv = v.shape
    G, Dk = k.shape[3:]
    r = H // G
    V = v.reshape(B, T * m, G, r * Dv).transpose(1, 2).contiguous()  # B G S r*Dv
    K = k.reshape(B, T * m, G, Dk).transpose(1, 2).contiguous()
    Q = q.transpose(1, 2).contiguous()
    be = beta.reshape(B, T * m, G, r).permute(0, 2, 3, 1).contiguous()
    gg = g.view(B, T, G, r).permute(0, 2, 3, 1).contiguous()
    h, outs = v.new_zeros(B, G, Dk, r * Dv), []  # transposed memory
    for t0 in range(0, T, chunk):
        Qc = Q[:, :, t0 : t0 + chunk]
        n = Qc.shape[2]
        S = n * m
        s = slice(t0 * m, t0 * m + S)
        Kc, b = K[:, :, s], be[..., s]
        Kt = Kc.transpose(-1, -2)
        c = gg[..., t0 : t0 + n].cumsum(-1)
        cs = c.repeat_interleave(m, -1)  # B G r n|S
        L = torch.tril(
            (cs[..., :, None] - cs[..., None, :]).clamp(max=0).exp() * b[..., None, :] * (Kc @ Kt)[:, :, None], -1
        )
        rhs = V[:, :, s].view(B, G, S, r, Dv) - cs.exp().transpose(-1, -2)[..., None] * (Kc @ h).view(B, G, S, r, Dv)
        w = torch.linalg.solve_triangular(
            L + torch.eye(S, device=v.device), rhs.transpose(2, 3), upper=False, unitriangular=True
        )
        Gq = (c[..., :, None] - cs[..., None, :]).clamp(max=0).exp() * b[..., None, :]
        vis = torch.arange(n, device=v.device)[:, None] >= torch.arange(S, device=v.device)[None] // m
        o = (Gq * vis * (Qc @ Kt)[:, :, None]) @ w  # B G r n Dv
        outs.append(c.exp().transpose(-1, -2)[..., None] * (Qc @ h).view(B, G, n, r, Dv) + o.transpose(2, 3))
        h = (c[..., -1].exp()[:, :, None, :, None] * h.view(B, G, Dk, r, Dv)).view(B, G, Dk, r * Dv) + Kt @ (
            w * Gq[..., -1, :, None]
        ).transpose(2, 3).reshape(B, G, S, r * Dv)
    return torch.cat(outs, 2).transpose(1, 2).reshape(B, T, H, Dv)


class GDP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.H, self.G, self.m = c.linear_num_value_heads, c.linear_num_key_heads, c.linear_num_householder
        self.Dv, self.Dk, m, d = c.linear_value_head_dim, c.linear_key_head_dim, c.linear_num_householder, c.hidden_size
        self.vd, self.kd, self.eps = self.H * self.Dv, self.G * self.Dk, c.rms_norm_eps
        for n, w in dict(z=self.vd, v=m * self.vd, k=m * self.kd, q=self.kd, b=m * self.H, a=self.H).items():
            setattr(self, f"{n}_proj", nn.Linear(d, w, bias=False))
        ch = m * self.vd + (m + 1) * self.kd
        self.conv1d = nn.Conv1d(ch, ch, c.linear_conv_kernel_dim, groups=ch, bias=False)
        self.dt_bias, self.A_log = nn.Parameter(torch.ones(self.H)), nn.Parameter(torch.zeros(self.H))
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.ones(self.vd))
        self.out_proj = nn.Linear(self.vd, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        m, H, G = self.m, self.H, self.G
        u = torch.cat([self.v_proj(x), self.k_proj(x), self.q_proj(x)], -1).float()
        w = self.conv1d.weight.float()[:, 0]  # causal depthwise conv as shifted sums
        K = w.shape[1]
        y = u * w[:, -1]
        for j in range(1, min(K, T)):
            y[:, j:].addcmul_(u[:, :-j], w[:, K - 1 - j])
        y = F.silu(y)
        v, k, q = y.split([m * self.vd, m * self.kd, self.kd], -1)
        v = v.view(B, T, m, H, self.Dv)
        k = l2n(k.view(B, T, m, G, self.Dk))
        q = l2n(q.view(B, T, G, self.Dk))
        beta = self.b_proj(x).float().view(B, T, m, H).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
        o = gated_delta_product(v, k, q, beta, g).reshape(B, T, self.vd) * self.Dk**-0.5
        o = (o * F.silu(self.z_proj(x).float())).view(B, T, G, -1)  # RMSNormGated: norm(x * silu(z)), per key group
        o = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + self.eps)).view(B, T, -1) * self.norm.weight.float()
        return self.out_proj(o.to(x.dtype))


class Attn(nn.Module):
    """Grouped-query attention, no positional embedding."""

    def __init__(self, c):
        super().__init__()
        self.h, self.kv, self.d = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.q_proj = nn.Linear(c.hidden_size, self.h * self.d, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, self.kv * self.d, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, self.kv * self.d, bias=False)
        self.o_proj = nn.Linear(self.h * self.d, c.hidden_size, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.h, self.d).transpose(1, 2)
        k, v = (
            p(x).view(B, T, self.kv, self.d).transpose(1, 2).repeat_interleave(self.h // self.kv, 1)
            for p in (self.k_proj, self.v_proj)
        )
        return self.o_proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.relu(self.up_proj(x)).square())


class Conditioning(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, k, r = c.hidden_size, c.loop_conditioning_hidden_size, c.loop_adapter_rank
        self.gamma_head, self.beta_head, self.gate_head = (nn.Linear(k, d) for _ in range(3))
        self.adapter_gate, self.up_proj, self.down_proj = (
            nn.Linear(k, r),
            nn.Linear(r, d, bias=False),
            nn.Linear(d, r, bias=False),
        )


class Layer(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.mixer = {"linear_attention": GDP, "full_attention": Attn, "mlp": MLP}[c.layer_types[i]](c)
        self.loop_conditioning = Conditioning(c) if i >= c.n_input_layers else None

    def forward(self, x, cond=None):
        h, lc = self.norm(x), self.loop_conditioning
        if lc is None:
            return x + self.mixer(h)
        h = (1 + lc.gamma_head(cond)) * h + lc.beta_head(cond)
        h = h + lc.up_proj(lc.adapter_gate(cond) * lc.down_proj(h))
        return x + self.mixer(h) * (1 + lc.gate_head(cond))


class Dory2Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, k = c.hidden_size, c.loop_conditioning_hidden_size
        self.config = c
        self.embed_tokens = nn.Embedding(c.vocab_size, d)
        self.layers = nn.ModuleList(Layer(c, i) for i in range(c.num_hidden_layers))
        self.norm_f = RMSNorm(d, c.rms_norm_eps)
        self.loop_conditioner = nn.Module()
        self.loop_conditioner.mlp = nn.Sequential(nn.Linear(2 * k, k), nn.SiLU(), nn.Linear(k, k))
        s = self.loop_seam = nn.Module()
        s.entry_norm = RMSNorm(d, c.rms_norm_eps)
        s.entry_gamma, s.entry_beta, s.exit_gate, s.input_mix = (nn.Linear(k, d) for _ in range(4))
        self.state_update = nn.Module()
        self.state_update.proj = nn.Linear(d, d)
        self.state_update.base_alpha_raw = nn.Parameter(torch.zeros(d))
        self.loop_states = []

    def cond(self, step, count):
        k, mx = self.config.loop_conditioning_hidden_size, self.config.loop_conditioning_max_loops
        like = self.loop_conditioner.mlp[0].bias
        fr = (
            torch.exp(-math.log(100.0) * torch.arange(k // 2, device=like.device, dtype=torch.float32) / (k // 2))
            * 100.0
        )
        vals = (min((step + 1) / count, 1.0), min(count, mx) / mx)
        return self.loop_conditioner.mlp(
            torch.cat([f(x * fr) for x in vals for f in (torch.cos, torch.sin)]).to(like.dtype)
        )

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        """Right-padded input only: every operation is causal, so the mask is not needed."""
        c, seam, upd = self.config, self.loop_seam, self.state_update
        a, b, n = c.n_input_layers, c.n_input_layers + c.n_recurrent_layers, c.n_recurrent_loops
        h = self.embed_tokens(input_ids)
        for l in self.layers[:a]:
            h = l(h)
        h_in = state = h
        self.loop_states = []
        for i in range(n):
            ci = self.cond(i, n)
            x = h = state + h_in
            if i:
                h = (1 + seam.entry_gamma(ci)) * seam.entry_norm(x) + seam.entry_beta(ci) + seam.input_mix(ci) * h_in
            for l in self.layers[a:b]:
                h = l(h, ci)
            new = state + torch.sigmoid(upd.proj(x)) * F.softplus(upd.base_alpha_raw) * (h - state)
            state = state + (float(i == 0) + seam.exit_gate(ci)) * (new - state)
            self.loop_states.append(state)
        cf, h = self.cond(n, n), state
        for l in self.layers[b:]:
            h = l(h, cf)
        return SimpleNamespace(last_hidden_state=self.norm_f(h))


class Dory2ForCausalLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config, self.model = c, Dory2Model(c)
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, **kw):
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids, **kw).last_hidden_state))

    @classmethod
    def from_pretrained(cls, path, device="cuda"):
        with torch.device("meta"):
            m = cls(SimpleNamespace(**json.load(open(f"{path}/config.json"))))
        sd = {}
        for f in sorted(set(json.load(open(f"{path}/model.safetensors.index.json"))["weight_map"].values())):
            with safe_open(f"{path}/{f}", "pt", device=device) as sf:
                sd.update({k: sf.get_tensor(k) for k in sf.keys()})
        m.load_state_dict(sd, strict=True, assign=True)  # strict: every tensor must be used and none missing
        return m.eval()
