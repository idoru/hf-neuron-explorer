"""Attention-head geometry and effective token mixing on the loaded decoder."""

from dataclasses import dataclass
from importlib import import_module

import torch
from torch.nn import functional as F

from .architecture import UnsupportedArchitecture, rms_gain


@dataclass
class Attention:
    module: object
    output: object
    heads: int
    dim: int
    kind: str
    input_scale: torch.Tensor

    @classmethod
    def inspect(cls, layer):
        block = layer.block
        att = getattr(block, "self_attn", None)
        if att is not None and hasattr(att, "o_proj") and hasattr(att, "q_proj"):
            output = att.o_proj
            dim = att.head_dim
            kind = "softmax"
        elif hasattr(block, "linear_attn"):
            att = block.linear_attn
            output = att.out_proj
            dim = att.head_v_dim
            kind = "gated-delta"
        else:
            raise UnsupportedArchitecture(
                f"Attention inspection is unavailable for {type(block).__name__}"
            )
        scale = rms_gain(layer.attention_input_norm)
        return cls(att, output, output.in_features // dim, dim, kind, scale)

    def weight_spaces(self, h):
        if not 0 <= h < self.heads:
            raise ValueError("Head index outside layer")
        a = self.module
        d = self.dim
        if self.kind == "gated-delta":
            group = h // (a.num_v_heads // a.num_k_heads)
            q, k, v = a.in_proj_qkv.weight.split([a.key_dim, a.key_dim, a.value_dim])
            hd = a.head_k_dim
            q = q[group * hd : (group + 1) * hd]
            k = k[group * hd : (group + 1) * hd]
            v = v[h * d : (h + 1) * d]
        else:
            group = h // (self.heads // (a.k_proj.out_features // d))
            q = a.q_proj.weight.reshape(self.heads, -1, a.q_proj.in_features)[h, :d]
            k = a.k_proj.weight[group * d : (group + 1) * d]
            v = a.v_proj.weight[group * d : (group + 1) * d]
        o = self.output.weight[:, h * d : (h + 1) * d].float()
        if self.kind == "gated-delta":
            o = o * a.norm.weight.float()
        return {
            role: m.float().T * self.input_scale[:, None]
            for role, m in (("q", q), ("k", k), ("v", v))
        } | {"o": o}

    def components(self, x, kwargs, h):
        a = self.module
        d = self.dim
        t = x.shape[1]
        if self.kind == "softmax":
            group = h // (self.heads // (a.k_proj.out_features // d))
            q = a.q_proj(x).reshape(1, t, self.heads, -1)[:, :, h : h + 1]
            gate = q[..., d:].sigmoid()[0, :, 0] if q.shape[-1] > d else 1.0
            q = q[..., :d]
            k = a.k_proj(x).reshape(1, t, -1, d)[:, :, group : group + 1]
            q = getattr(a, "q_norm", lambda v: v)(q).transpose(1, 2)
            k = getattr(a, "k_norm", lambda v: v)(k).transpose(1, 2)
            rotary = getattr(
                import_module(type(a).__module__), "apply_rotary_pos_emb", None
            )
            if rotary is None or "position_embeddings" not in kwargs:
                raise UnsupportedArchitecture("Unknown attention position encoding")
            q, k = rotary(q, k, *kwargs["position_embeddings"])
            score = q[0, 0].float() @ k[0, 0].float().T * a.scaling
            mask = kwargs.get("attention_mask")
            if mask is not None and mask.ndim == 4:
                allowed = mask[0, 0]
                score = (
                    score.masked_fill(~allowed, -torch.inf)
                    if allowed.dtype == torch.bool
                    else score + allowed
                )
            score = score.masked_fill(
                torch.ones_like(score, dtype=torch.bool).triu(1), -torch.inf
            )
            window = getattr(a, "sliding_window", None)
            if window:
                score = score.masked_fill(
                    torch.ones_like(score, dtype=torch.bool).tril(-window), -torch.inf
                )
            cap = getattr(a.config, "attn_logit_softcapping", None)
            if cap:
                valid = score.isfinite() & (score > -1e20)
                score = (cap * (score / cap).tanh()).masked_fill(~valid, -torch.inf)
            v = a.v_proj(x).reshape(t, -1, d)[:, group]
            return score.softmax(-1), v.float(), gate
        qkv = a.in_proj_qkv(x).transpose(1, 2)
        filtered = F.conv1d(
            F.pad(qkv, (a.conv1d.kernel_size[0] - 1, 0)),
            a.conv1d.weight,
            a.conv1d.bias,
            groups=a.conv_dim,
        )
        q, k, v = F.silu(filtered[0].T).split(
            [a.key_dim, a.key_dim, a.value_dim], dim=-1
        )
        group = h // (a.num_v_heads // a.num_k_heads)
        q = (
            F.normalize(q.reshape(t, -1, a.head_k_dim)[:, group].float(), dim=-1)
            / a.head_k_dim**0.5
        )
        k = F.normalize(k.reshape(t, -1, a.head_k_dim)[:, group].float(), dim=-1)
        beta = a.in_proj_b(x)[0, :, h].sigmoid().float()
        decay = (
            -a.A_log[h].float().exp()
            * F.softplus(a.in_proj_a(x)[0, :, h].float() + a.dt_bias[h])
        ).exp()
        weights = delta_weights(q, k, beta, decay)
        v = v.reshape(t, self.heads, d)[:, h].float()
        core = weights @ v
        z = a.in_proj_z(x).reshape(t, self.heads, d)[:, h].float()
        scale = (
            F.silu(z)
            * a.norm.weight.float()
            * torch.rsqrt(
                core.square().mean(-1, keepdim=True) + a.norm.variance_epsilon
            )
        )
        return weights, v, scale


def delta_weights(query, key, beta, decay):
    """Replay the delta rule with one independent unit value per source token."""
    t, d = key.shape
    state = key.new_zeros(d, t)
    result = key.new_zeros(t, t)
    for pos in range(t):
        state *= decay[pos]
        correction = -(key[pos] @ state)
        correction[pos] += 1
        state += torch.outer(key[pos] * beta[pos], correction)
        result[pos] = query[pos] @ state
    return result


def standard_ranks(rows, k, field):
    if not rows:
        return []
    scores = torch.cat([s.flatten() for _, s in rows])
    z = (scores - scores.mean()) / scores.std(correction=0).clamp_min(1e-12)
    indices = z.topk(min(k, len(z))).indices.tolist()
    labels = [(l, i) for l, s in rows for i in range(s.numel())]
    return [
        {"layer": labels[j][0], field: labels[j][1], "z": float(z[j])} for j in indices
    ]


class HeadGeometry:
    def __init__(self, engine):
        self.arch = engine.arch
        self.modules = [Attention.inspect(l) for l in self.arch.layers]
        self.bases = {}

    @torch.inference_mode()
    def basis(self, l, h):
        if (l, h) not in self.bases:
            self.bases[l, h] = {
                role: torch.linalg.qr(m).Q.to(torch.float16)
                for role, m in self.modules[l].weight_spaces(h).items()
            }
        return self.bases[l, h]

    @torch.inference_mode()
    def neurons(self, l, h, k=24):
        basis = self.basis(l, h)
        rows = {r: [] for r in basis}
        for i, layer in enumerate(self.arch.layers):
            if i < l:
                d = F.normalize(layer.writes.float(), dim=0)
                for role in ("q", "k", "v"):
                    rows[role].append((i, (basis[role].float().T @ d).norm(dim=0)))
            else:
                g, u, s = layer.gated_reads()
                shares = [
                    (F.normalize(m.float() * s, dim=-1) @ basis["o"].float()).norm(
                        dim=-1
                    )
                    for m in (g, u)
                ]
                rows["o"].append((i, shares[0] * shares[1]))
        return {r: standard_ranks(vals, k, "neuron") for r, vals in rows.items()}

    @torch.inference_mode()
    def heads(self, l, n, k=8, all_heads=False):
        layer = self.arch.layer(l)
        g, u, s = layer.gated_reads()
        reads = [F.normalize(m[n].float() * s, dim=0) for m in (g, u)]
        write = F.normalize(layer.direction(n).float(), dim=0)
        rows = {r: [] for r in ("q", "k", "v", "o")}
        for i, a in enumerate(self.modules):
            block = {r: [] for r in (("o",) if i <= l else ("q", "k", "v"))}
            for h in range(a.heads):
                basis = self.basis(i, h)
                for r, values in block.items():
                    b = basis[r].float()
                    expected = (b.shape[1] / b.shape[0]) ** 0.5
                    values.append(
                        ((b.T @ write).norm() / expected)
                        if r != "o"
                        else (
                            (b.T @ reads[0]).norm()
                            * (b.T @ reads[1]).norm()
                            / expected**2
                        )
                    )
            for r, v in block.items():
                rows[r].append((i, torch.stack(v)))
        roles = {r: standard_ranks(vals, k, "head") for r, vals in rows.items()}
        if not all_heads:
            return roles
        layers = {}
        for role in ("v", "o"):
            for row in standard_ranks(
                rows[role], sum(a.heads for a in self.modules), "head"
            ):
                layer = row["layer"]
                if layer not in layers:
                    layers[layer] = [0.0] * self.modules[layer].heads
                layers[layer][row["head"]] = row["z"]
        return {"roles": roles, "layers": layers}
