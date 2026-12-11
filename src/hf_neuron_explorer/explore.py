"""Cross-layer weight geometry, checkpoint-specific published data and live activations."""

import json
from collections import deque
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

REFERENCE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def model_identity(config):
    model, revision = config["model"], config["revision"]
    metadata = Path(model) / ".cache/huggingface/download/config.json.metadata"
    if not revision and metadata.is_file():
        revision = metadata.read_text().splitlines()[0]
    return model, revision


def same_checkpoint(first, second):
    model_a, rev_a = model_identity(first)
    model_b, rev_b = model_identity(second)
    return first["widths"] == second["widths"] and (
        rev_a == rev_b if rev_a and rev_b else (model_a, rev_a) == (model_b, rev_b)
    )


@torch.inference_mode()
def direct_links(arch, layer, neuron, limit=24):
    """Standardize |gate·write × up·write| within each opposite layer."""
    selected = arch.layer(layer)
    result = {"up": [], "down": []}
    for index, other in enumerate(arch.layers):
        if index == layer:
            continue
        if index < layer:
            product = selected.read_alignment(other.writes, neuron)
            side = "up"
        else:
            product = other.read_alignment(selected.direction(neuron))
            side = "down"
        magnitude = product.abs()
        z = (magnitude - magnitude.mean()) / (
            magnitude.std(correction=int(magnitude.numel() > 1)) + 1e-8
        )
        scores, ids = z.topk(min(limit, other.width))
        for n, score, sign in zip(
            ids.tolist(), scores.tolist(), product[ids].sign().tolist(), strict=True
        ):
            result[side].append(
                {"layer": index, "neuron": n, "z": score, "sign": int(sign)}
            )
    for side in result:
        result[side] = sorted(result[side], key=lambda item: -item["z"])[:limit]
    return result


def connection_web(links, layer, neuron, hops, fanout):
    edges = []
    for side in ("up", "down"):
        todo = deque([(layer, neuron, 0)])
        expanded = set()
        while todo:
            l, n, depth = todo.popleft()
            if depth >= hops or (l, n) in expanded:
                continue
            expanded.add((l, n))
            for item in links(l, n)[side][:fanout]:
                peer = (item["layer"], item["neuron"])
                a, b = ((l, n), peer) if side == "down" else (peer, (l, n))
                edges.append(
                    {
                        "source": a,
                        "target": b,
                        "sign": item["sign"],
                        "z": item["z"],
                        "hop": depth + 1,
                    }
                )
                todo.append((*peer, depth + 1))
    return edges


@torch.inference_mode()
def write_layout(arch):
    cells = []
    for layer in arch.layers:
        writes = torch.nn.functional.normalize(layer.writes.T.float(), dim=1)
        centered = writes - writes.mean(0)
        # Deterministic subspace iteration on the leading two write components.
        gen = torch.Generator(device=writes.device).manual_seed(0)
        sketch = torch.randn(
            writes.shape[1], min(8, *writes.shape), device=writes.device, generator=gen
        )
        for _ in range(3):
            sketch = torch.linalg.qr(centered.T @ (centered @ sketch)).Q
        projected = centered @ sketch
        _, basis = torch.linalg.eigh(projected.T @ projected)
        xy = (projected @ basis[:, -2:]).cpu().numpy()
        cells.append(grid_cells(xy))
    return np.concatenate(cells)


def grid_cells(xy):
    """Map every neuron to a unique square-grid cell near its projected neighbors."""
    order = np.argsort(xy[:, -1], kind="stable")
    width = int(np.ceil(np.sqrt(len(xy))))
    for start in range(0, len(order), width):
        row = order[start : start + width]
        order[start : start + width] = row[np.argsort(xy[row, 0], kind="stable")]
    return np.argsort(order).astype("<i4")


class PublishedAtlas:
    def __init__(self, path, config):
        self.path = Path(path)
        model, revision = model_identity(config)
        self.model_identity = model, revision
        self.widths = config["widths"]
        manifest = self.path / "atlas.json"
        self.local = manifest.is_file()
        if self.local:
            info = json.loads(manifest.read_text())
            if info["widths"] != config["widths"] or (
                revision != info["revision"]
                or (not revision and model != info["model"])
            ):
                raise ValueError("Local atlas and run describe different checkpoints")
        elif revision != REFERENCE_REVISION or config["widths"] != [9216] * 32:
            raise ValueError(
                "Lyra's atlas requires the verified Qwen3.5-4B checkpoint revision"
            )

    @cached_property
    def activation_scales(self):
        path = self.path / "act_scale.npz"
        if path.is_file():
            with np.load(path) as data:
                if "model" in data:
                    model, revision = model_identity(
                        {
                            "model": str(data["model"]),
                            "revision": str(data["revision"]) or None,
                        }
                    )
                    if revision != self.model_identity[1] or (
                        not revision and model != self.model_identity[0]
                    ):
                        raise ValueError(
                            "Activation scales belong to a different checkpoint"
                        )
                pos, neg = (data[k] for k in ("pos", "neg"))
                shape = (len(self.widths), max(self.widths))
                if (
                    pos.shape != shape
                    or neg.shape != shape
                    or not np.isfinite(pos).all()
                    or not np.isfinite(neg).all()
                ):
                    raise ValueError("Invalid per-neuron activation scales")
                return torch.from_numpy(pos), torch.from_numpy(neg).abs()
        return None

    @cached_property
    def connections(self):
        with np.load(self.path / "connections.npz") as data:
            return dict(data)

    def links(self, layer, neuron):
        a = self.connections
        result = {}
        for side in ("up", "down"):
            fields = [
                a[f"{side}_{k}"][layer, neuron] for k in ("layer", "n", "z", "sign")
            ]
            result[side] = [
                {"layer": int(l), "neuron": int(n), "z": float(z), "sign": int(s)}
                for l, n, z, s in zip(*fields, strict=True)
                if z > -1000
            ]
        return result

    @cached_property
    def token_rates(self):
        signs = self.indexes["Steer"]
        up, down = signs["up"], signs["down"]
        rates = []
        for a, b in zip(up, down, strict=True):
            ids = np.concatenate((a[:, :8].ravel(), b[:, :8].ravel()))
            counts = np.bincount(ids[ids >= 0], minlength=len(self.vocab))
            rates.append((counts + 1) / max(1, 2 * int((a[:, 0] >= 0).sum())))
        return rates

    def summarize(self, nodes):
        groups = {}
        if "Steer" not in self.indexes:
            return groups
        for direction, entries in nodes.items():
            for flip in (1, -1):
                words = {}
                for (l, n), (sign, z, hop) in entries.items():
                    for tid in self.indexes["Steer"][
                        "up" if sign * flip > 0 else "down"
                    ][l, n, :8]:
                        if tid < 0:
                            continue
                        text = self.vocab[tid].strip().casefold()
                        if not text or "\ufffd" in text:
                            continue
                        count, weight, base = words.get(text, (0, 0, 0))
                        words[text] = (
                            count + 1,
                            weight + z * 0.8 ** (hop - 1),
                            base + self.token_rates[l][tid],
                        )
                scored = []
                for text, (count, weight, base) in words.items():
                    lift = count**2 / (max(1, len(entries)) * base)
                    if lift > 1:
                        scored.append((weight * np.log(lift), text))
                groups[direction + (" +" if flip == 1 else " −")] = [
                    t for _, t in sorted(scored, reverse=True)[:16]
                ]
        return groups

    def extended_cone(self, layer, neuron, first, k, zmin, cap=20000, links=None):
        links = links or self.links
        edges = []
        nodes = {}
        for side in ("up", "down"):
            seen = {(layer, neuron)}
            queue = deque([(layer, neuron, 1, 1)])
            reached = {}
            start = len(edges)
            while queue and len(edges) - start < cap // 2:
                l, n, sign, hop = queue.popleft()
                for item in links(l, n)[side][: (first if hop == 1 else k)]:
                    if hop > 1 and item["z"] < zmin:
                        break
                    peer = (item["layer"], item["neuron"])
                    a, b = ((l, n), peer) if side == "down" else (peer, (l, n))
                    edges.append(
                        {
                            "source": a,
                            "target": b,
                            "sign": item["sign"],
                            "z": item["z"],
                            "hop": hop,
                        }
                    )
                    if peer not in seen:
                        seen.add(peer)
                        signed = sign * item["sign"]
                        reached[peer] = (signed, item["z"], hop)
                        queue.append((*peer, signed, hop + 1))
                    if len(edges) - start >= cap // 2:
                        break
            nodes[side] = reached
        return {"edges": edges, "summary": self.summarize(nodes)}

    def layout(self, kind="writes"):
        if kind not in ("writes", "reads"):
            raise ValueError("Choose a writes or reads layout")
        with np.load(self.path / f"layout_{kind}.npz") as data:
            return data["cell"].astype("<i4").ravel()

    @cached_property
    def vocab(self):
        return json.loads((self.path / "vocab.json").read_text())

    @cached_property
    def indexes(self):
        result = {}
        for name, stem in [
            ("Steer", "steer"),
            ("Logit", "lens"),
            ("S", "s"),
            ("R", "r"),
            ("J++", "jpp"),
        ]:
            path = self.path / f"{stem}_index.npz"
            if self.local and not path.exists():
                continue
            with np.load(path) as data:
                result[name] = {key: data[key] for key in ("up", "down")}
        return result

    def tokens(self, layer, neuron):
        return {
            name: {
                side: [
                    self.vocab[i]
                    for i in array[layer, neuron]
                    if i >= 0 and self.vocab[i]
                ]
                for side, array in signs.items()
            }
            for name, signs in self.indexes.items()
        }

    def search(self, text, name, side, layer=None, limit=300):
        term = text.strip().casefold()
        if not term or not self.indexes:
            return {"total": 0, "hits": []}
        words = (w.strip().casefold() for w in self.vocab)
        tiers = np.fromiter(
            (
                0 if w == term else 1 if w.startswith(term) else 2 if term in w else 3
                for w in words
            ),
            dtype=np.int8,
        )
        best = {}
        for lens in ("Steer", "Logit", "R") if name == "All" else (name,):
            if lens not in self.indexes:
                continue
            for pole in ("up", "down") if side == "both" else (side,):
                arrays = self.indexes[lens][pole]
                for i in range(len(arrays)) if layer is None else (layer,):
                    token_ids = arrays[i]
                    tier = np.where(token_ids >= 0, tiers[token_ids], 3)
                    matches = (tier < 3).sum(axis=1)
                    score = tier.astype(np.int32) * 1000 + np.arange(token_ids.shape[1])
                    ranks = score.argmin(axis=1)
                    for n in np.flatnonzero(matches):
                        position = int(ranks[n])
                        key = (i, int(n), pole)
                        candidate = (
                            int(tier[n, position]),
                            position,
                            -int(matches[n]),
                            lens,
                            int(token_ids[n, position]),
                        )
                        if key not in best or candidate < best[key]:
                            best[key] = candidate
        ordered = sorted(best.items(), key=lambda pair: (pair[1][:3], pair[0]))
        return {
            "total": len(best),
            "hits": [
                {
                    "layer": l,
                    "neuron": n,
                    "side": s,
                    "rank": rank + 1,
                    "lens": lens,
                    "token": self.vocab[t],
                }
                for (l, n, s), (_, rank, _, lens, t) in ordered[:limit]
            ],
        }


@torch.inference_mode()
def activation_search(engine, text, layer=None, limit=32, scales=None, chat=False):
    from .design import question

    ids = (
        question(engine.tokenizer, text)
        if chat
        else engine.tokenizer(text, add_special_tokens=False).input_ids
    )
    if not 1 <= len(ids) <= 1024:
        raise ValueError("Enter between 1 and 1024 tokens")
    candidates = []
    handles = []

    def collect(index):
        def observe(_module, args):
            values = args[0][0].detach().float()
            for side, sign in enumerate((1, -1)):
                peak, pos = (sign * values).max(0)
                score = (
                    peak / scales[side][index].to(peak).clamp_min(1e-3)
                    if scales
                    else peak
                )
                vals, neurons = score.topk(min(limit, len(peak)))
                positions = pos[neurons]
                for n, p, s, v in zip(
                    neurons.tolist(),
                    positions.tolist(),
                    vals.tolist(),
                    values[positions, neurons].tolist(),
                    strict=True,
                ):
                    if s > 0:
                        candidates.append(
                            {
                                "layer": index,
                                "neuron": n,
                                "position": p,
                                "value": v,
                                "score": s,
                                "sign": sign,
                                "scaled": scales is not None,
                                "token": engine.tokenizer.decode([ids[p]]),
                            }
                        )

        return observe

    try:
        for index, block in enumerate(engine.arch.layers):
            if layer is None or index == layer:
                handles.append(
                    block.down_projection.register_forward_pre_hook(collect(index))
                )
        engine._forward(engine.batch([ids]))
    finally:
        for handle in handles:
            handle.remove()
    return sorted(candidates, key=lambda row: -row["score"])[:limit]
