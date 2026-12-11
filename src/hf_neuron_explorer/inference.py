"""Scoped interventions and per-prompt captures. Each capture belongs to its caller."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Literal

import torch
from pydantic import BaseModel, Field

from .architecture import UnsupportedArchitecture, rms_epsilon
from .attention import Attention
from .design import question
from .engine import inject, normalized_push


class Change(BaseModel):
    kind: Literal["neuron", "mlp", "head", "attention"]
    layer: int = Field(ge=0)
    index: int | None = Field(default=None, ge=0)
    mode: Literal["add", "scale"] = "scale"
    value: float = Field(default=0, ge=-10, le=10, allow_inf_nan=False)


class Probe(BaseModel):
    text: str = Field(min_length=1, max_length=8192)
    chat: bool = False
    prefix: str = Field(default="", max_length=2048)
    changes: list[Change] = Field(default_factory=list, max_length=32)


def input_ids(e, req, limit=1024):
    ids = (
        question(e.tokenizer, req.text)
        if req.chat
        else e.tokenizer(req.text, add_special_tokens=False).input_ids
    )
    if req.prefix:
        ids += e.tokenizer(req.prefix, add_special_tokens=False).input_ids
    if not 0 < len(ids) <= limit:
        raise ValueError(f"Enter 1–{limit} tokens including prompt formatting")
    return ids


@contextmanager
def intervene(e, changes, median):
    with ExitStack() as stack:
        for c in changes:
            layer = e.arch.layer(c.layer)
            if c.kind in ("neuron", "head") and c.index is None:
                raise ValueError("Select a neuron or head index")
            if c.kind in ("mlp", "attention") and c.index is not None:
                raise ValueError("Whole-layer changes take no index")
            if c.kind == "neuron":
                layer.direction(c.index)
            if c.mode == "add":
                if c.kind != "neuron":
                    raise ValueError("Relative additive steering requires a neuron")
                push = normalized_push(
                    layer.direction(c.index), c.value, median(c.layer)
                ).unsqueeze(0)
                stack.enter_context(inject(layer, push))
                continue
            head = c.kind in ("head", "attention")
            att = Attention.inspect(layer) if head else None
            if c.kind == "head" and c.index >= att.heads:
                raise ValueError("Unknown head")

            def scale(_mod, args, c=c, att=att):
                x = args[0].clone()
                if c.index is None:
                    x.mul_(c.value)
                elif att:
                    x[..., c.index * att.dim : (c.index + 1) * att.dim] *= c.value
                else:
                    x[..., c.index] *= c.value
                return (x, *args[1:])

            mod = att.output if att else layer.down_projection
            stack.callback(mod.register_forward_pre_hook(scale).remove)
        yield


def scaled_values(values, positive, negative):
    return values / torch.where(
        values >= 0,
        torch.maximum(positive, negative * 0.1),
        torch.maximum(negative, positive * 0.1),
    ).clamp_min(1e-3)


@dataclass
class Capture:
    ids: list
    tokens: list
    neurons: list
    heads: dict
    logits: torch.Tensor

    def signed(self, layer, pos, sign, scales=None):
        values = self.neurons[layer].float()
        if pos is not None:
            values = values[pos : pos + 1]
        signed = values
        if scales is not None:
            positive, negative = scales[0][layer], scales[1][layer]
            signed = scaled_values(values, positive, negative)
            if len(self.ids) > 1 and pos in (None, 0):
                signed[0] = 0
        index = (
            signed
            if sign == "positive"
            else -signed
            if sign == "negative"
            else signed.abs()
        ).argmax(0)
        return signed.gather(0, index[None])[0], values.gather(0, index[None])[0], index

    def active(self, pos, lo, hi, sign, limit, scales=None, masks=None, minimum=0):
        out = []
        for i in range(lo, hi + 1):
            signed, values, at = self.signed(i, pos, sign, scales)
            keep = signed.abs() >= minimum
            if sign != "both":
                keep &= signed > 0 if sign == "positive" else signed < 0
            if masks:
                keep &= torch.where(
                    signed >= 0,
                    masks["up"][i][: len(signed)],
                    masks["down"][i][: len(signed)],
                )
            peak = signed.abs().masked_fill(~keep, -torch.inf)
            vals, idx = peak.topk(min(limit, int(keep.sum())))
            out.extend(
                {
                    "layer": i,
                    "neuron": n,
                    "position": j if pos is None else pos,
                    "value": v,
                    "score": s,
                }
                for n, j, v, s in zip(
                    idx.tolist(),
                    at[idx].tolist(),
                    values[idx].tolist(),
                    vals.tolist(),
                    strict=True,
                )
            )
        return sorted(out, key=lambda r: -r["score"])[:limit]


@torch.inference_mode()
def capture(e, ids, changes=(), median=None, include_heads=True):
    neurons = []
    heads = {}
    with ExitStack() as stack:
        stack.enter_context(intervene(e, changes, median))
        for i, layer in enumerate(e.arch.layers):

            def record(_mod, args):
                neurons.append(
                    args[0][0].detach().to(device="cpu", dtype=torch.float16)
                )

            stack.callback(
                layer.down_projection.register_forward_pre_hook(
                    record, prepend=True
                ).remove
            )
            if not include_heads:
                continue
            try:
                att = Attention.inspect(layer)
            except UnsupportedArchitecture:
                continue
            slot = {}
            heads[i] = slot

            def read(_mod, args, kwargs, slot=slot):
                x = kwargs.get("hidden_states", args[0] if args else None)
                slot["x"] = x.detach().cpu()
                slot["rope"] = tuple(
                    t.detach().cpu() for t in kwargs.get("position_embeddings", ())
                )

            def write(_mod, args, att=att, slot=slot):
                y = args[0][0].reshape(len(ids), att.heads, att.dim)
                slot["out"] = y.detach().cpu()
                w = att.output.weight.reshape(-1, att.heads, att.dim)
                # Tile the token dimension to bound transient head/residual projections.
                slot["norm"] = torch.cat(
                    [
                        torch.einsum("thd,ohd->tho", p, w).float().norm(dim=-1).cpu()
                        for p in y.split(16)
                    ]
                )

            stack.callback(
                att.module.register_forward_pre_hook(read, with_kwargs=True).remove
            )
            stack.callback(att.output.register_forward_pre_hook(write).remove)

            def normed(mod, args, out, slot=slot):
                slot["mlp_in"] = out[0].detach().cpu()
                slot["rms"] = (
                    (args[0][0].float().square().mean(-1) + rms_epsilon(mod))
                    .sqrt()
                    .cpu()
                )

            stack.callback(layer.input_norm.register_forward_hook(normed).remove)
        lp = e._forward(e.batch([ids]))[0].log_softmax(-1).cpu()
    return Capture(ids, [e.tokenizer.decode([i]) for i in ids], neurons, heads, lp)


def display_units(tokenizer, ids):
    """Join incomplete Unicode byte sequences and combining emoji into readable chips."""
    units = []
    start = 0
    for end in range(1, len(ids) + 1):
        piece = tokenizer.decode(ids[start:end], clean_up_tokenization_spaces=False)
        if piece.endswith("\ufffd") and end < len(ids):
            continue
        if (
            units
            and piece
            and (
                piece[0] in "\u200d\ufe0e\ufe0f\u20e3"
                or "\U0001f3fb" <= piece[0] <= "\U0001f3ff"
                or units[-1][0].endswith("\u200d")
            )
        ):
            units[-1] = (units[-1][0] + piece, units[-1][1], end)
        else:
            units.append((piece, start, end))
        start = end
    return units


def components(e, c, l, h):
    a = Attention.inspect(e.arch.layer(l))
    if l not in c.heads or not 0 <= h < a.heads:
        raise ValueError("Head unavailable in capture")
    slot = c.heads[l]
    device = a.output.weight.device
    kwargs = (
        {"position_embeddings": tuple(t.to(device) for t in slot["rope"])}
        if slot["rope"]
        else {}
    )
    return a.components(slot["x"].to(device), kwargs, h)


@torch.inference_mode()
def head_pattern(e, c, l, h, grouped=False):
    a = Attention.inspect(e.arch.layer(l))
    raw, values, scale = components(e, c, l, h)
    actual = c.heads[l]["out"][:, h].float().to(values.device)
    predicted = (raw @ values) * scale
    relative_error = (predicted - actual).norm() / actual.norm().clamp_min(1e-10)
    units = (
        display_units(e.tokenizer, c.ids)
        if grouped
        else [(token, i, i + 1) for i, token in enumerate(c.tokens)]
    )
    queries = [end - 1 for _, _, end in units]
    if grouped and len(units) < len(c.ids):
        selected = raw[queries]
        raw = torch.stack([selected[:, start:end].sum(1) for _, start, end in units], 1)
    display = (
        raw
        if a.kind == "softmax"
        else raw / raw.abs().sum(-1, keepdim=True).clamp_min(1e-12)
    )
    return {
        "kind": a.kind,
        "weights": display.tolist(),
        "tokens": [word for word, _, _ in units],
        "positions": queries,
        "writes": c.heads[l]["norm"][queries, h].tolist(),
        "relative_reconstruction_error": relative_error.item(),
    }


@torch.inference_mode()
def head_drive(e, c, l, n, pos):
    layer = e.arch.layer(l)
    _ = layer.direction(n)
    gate, up, scale = layer.gated_reads()
    slot = c.heads[l]
    x = slot["mlp_in"][pos].float().to(gate.device)
    g = gate[n].float() @ x
    u = up[n].float() @ x
    # Autograd through the actual gate nonlinearity handles SiLU and GELU families.
    with torch.inference_mode(False), torch.enable_grad():
        gv = g.detach().clone().requires_grad_(True)
        f = layer.gate_activation(gv)
        df = torch.autograd.grad(f, gv)[0].item()
    gradient = (
        (df * u * gate[n].float() + f.item() * up[n].float())
        * scale
        / slot["rms"][pos].item()
    )
    ranked = []
    directions = {}
    for i in sorted(c.heads):
        if i > l:
            break
        a = Attention.inspect(e.arch.layer(i))
        read = (gradient @ a.output.weight.float()).reshape(a.heads, a.dim)
        directions[i] = read
        by_head = (read * c.heads[i]["out"][pos].to(read)).sum(-1)
        ranked.extend(
            {"layer": i, "head": h, "value": v} for h, v in enumerate(by_head.tolist())
        )
    ranked.sort(key=lambda r: -abs(r["value"]))
    for row in ranked[:6]:
        i, h = row["layer"], row["head"]
        raw, v, s = components(e, c, i, h)
        gain = s[pos] if isinstance(s, torch.Tensor) else s
        row["source"] = (
            raw[pos, : pos + 1] * (v[: pos + 1] @ (gain * directions[i][h]))
        ).tolist()
    return {
        "activation": c.neurons[l][pos, n].item(),
        "linearized_total": float((df * g + f.item()) * u),
        "heads": ranked,
        "tokens": c.tokens,
    }
