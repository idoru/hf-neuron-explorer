"""Build signed per-neuron lenses, calibrated activation statistics, and steered MLP input captures."""

import argparse
import hashlib
import itertools
import json
import tempfile
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import torch

from .cli import positive
from .engine import Engine, inject, normalized_push
from .store import Store
from .sweep import control_vectors, neurons


def save_npz(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".npz", delete=False
    ) as fp:
        np.savez_compressed(fp, **data)
        scratch = Path(fp.name)
    scratch.replace(path)


@torch.inference_mode()
def steer_index(engine, layer, indices, batch_size=16, k=12):
    block = engine.arch.layer(layer)
    contexts = engine.contexts
    median = engine.median_norm(layer, contexts)
    baseline = engine._forward(engine.batch(contexts)).log_softmax(-1)
    rows = {
        key: []
        for key in (
            "up",
            "down",
            "up_delta",
            "down_delta",
            "up_kl",
            "down_kl",
            "logit_up",
            "logit_down",
        )
    }
    for ids in itertools.batched(indices, batch_size):
        dirs = block.writes[:, list(ids)].T.contiguous()
        raw = engine.arch.unembed(dirs).float()
        for sign, side in ((1, "up"), (-1, "down")):
            rows["logit_" + side].append(
                (raw * sign).topk(k).indices.int().cpu().numpy()
            )
            pushes = normalized_push(dirs, sign * 0.8, median).repeat_interleave(
                len(contexts), dim=0
            )
            with inject(block, pushes):
                lp = engine._forward(engine.batch(contexts * len(ids))).log_softmax(-1)
            lp = lp.reshape(len(ids), len(contexts), -1)
            delta = lp - baseline
            values, tokens = delta.mean(1).topk(k)
            rows[side].append(tokens.int().cpu().numpy())
            rows[side + "_delta"].append(values.cpu().numpy())
            rows[side + "_kl"].append((lp.exp() * delta).sum(-1).mean(-1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in rows.items()} | {
        "neurons": indices,
        "median": median,
        "dose": 0.8,
        "layer": layer,
    }


@torch.inference_mode()
def prefill(engine, store, layers, batch_size, out):
    cfg = store.config
    block = engine.arch.layer(cfg["layer"])
    rows = store.db.execute(
        "select rowid,kind,neuron,prompt,dose from rollouts order by rowid"
    ).fetchall()
    if len(rows) != cfg["jobs"]:
        raise ValueError("Complete the sweep before exporting captures")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    controls = torch.as_tensor(
        control_vectors(
            cfg["control_rng"],
            cfg["seed"],
            cfg["layer"],
            cfg["controls"],
            block.width,
            block.writes.size(0),
        ),
        device=block.writes.device,
    )
    with tempfile.TemporaryDirectory(dir=out.parent) as temp, ExitStack() as hooks:
        target = Path(temp) / "capture"
        target.mkdir()
        capture = np.lib.format.open_memmap(
            target / "mlp_in.npy",
            mode="w+",
            dtype=np.float16,
            shape=(len(rows), len(layers), block.writes.size(0)),
        )
        measured = {}

        def record(layer):
            def hook(_module, args):
                measured[layer] = (
                    args[0][:, -1].detach().to(device="cpu", dtype=torch.float16)
                )

            return hook

        for layer in layers:
            hooks.callback(
                engine.arch.layer(layer)
                .mlp_input.register_forward_pre_hook(record(layer))
                .remove
            )
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            seqs = [cfg["prompt_ids"][r["prompt"]] for r in chunk]
            dirs = torch.stack(
                [
                    block.direction(r["neuron"])
                    if r["kind"] == "neuron"
                    else controls[r["neuron"]]
                    if r["kind"] == "random"
                    else torch.ones_like(block.direction(0))
                    for r in chunk
                ]
            )
            with inject(
                block, normalized_push(dirs, [r["dose"] for r in chunk], cfg["median"])
            ):
                engine._forward(engine.batch(seqs))
            capture[start : start + len(chunk)] = torch.stack(
                [measured[layer] for layer in layers], dim=1
            ).numpy()
        capture.flush()
        del capture
        np.save(target / "row_ids.npy", [r["rowid"] for r in rows])
        (target / "manifest.json").write_text(
            json.dumps(
                {
                    "config": cfg,
                    "capture_layers": layers,
                    "position": "last_prompt_token",
                }
            )
        )
        target.rename(out)


@torch.inference_mode()
def stats(engine, layer, sequences):
    block = engine.arch.layer(layer)
    gate, up = block.gate_projections
    extrema = {
        k: torch.zeros(block.width, device=block.writes.device)
        for k in ("pp_max", "nn_max", "pn_min", "np_min")
    }
    signs = {}
    norms = []

    def remember(which):
        def observe(_module, _args, value):
            signs[which] = value[:, 1:, :] > 0

        return observe

    def measure(_module, args):
        x = args[0][:, 1:, :].float()
        for name, previous in extrema.items():
            a, b = name[:2]
            keep = (signs["gate"] == (a == "p")) & (signs["up"] == (b == "p"))
            valid = torch.where(keep, x, 0)
            if name.endswith("max"):
                extrema[name] = torch.maximum(previous, valid.amax((0, 1)))
            else:
                extrema[name] = torch.minimum(previous, valid.amin((0, 1)))

    def residual(_module, _args, h):
        if isinstance(h, tuple):
            h = h[0]
        norms.append(h[:, 1:].float().norm(dim=-1).flatten().cpu().numpy())

    with ExitStack() as stack:
        stack.callback(gate.register_forward_hook(remember("gate")).remove)
        stack.callback(up.register_forward_hook(remember("up")).remove)
        stack.callback(block.down_projection.register_forward_pre_hook(measure).remove)
        stack.callback(block.block.register_forward_hook(residual).remove)
        for ids in sequences:
            if len(ids) > 1:
                engine._forward(engine.batch([ids]))
    if not norms:
        raise ValueError("Calibration needs contexts of at least two tokens")
    norms = np.concatenate(norms)
    result = {k: v.cpu().numpy() for k, v in extrema.items()}
    return result | {
        "abs_max": np.maximum.reduce([abs(x) for x in result.values()]),
        "w_down": block.writes.T.to(device="cpu", dtype=torch.float16).numpy(),
        "resid_norm_q10_50_90": np.quantile(norms, [0.1, 0.5, 0.9]),
        "tokens": len(norms),
        "layer": layer,
    }


@torch.inference_mode()
def activation_scale(engine, sequences, max_tokens=10000, seq_len=512):
    """Measure each neuron's signed extrema on noninitial calibration positions."""
    if seq_len < 2 or max_tokens < 1:
        raise ValueError(
            "Activation calibration needs positive token coverage and chunks of at least two positions"
        )
    layers = engine.arch.layers
    width = max(layer.width for layer in layers)
    low, high = (
        [layer.writes.new_zeros(layer.width) for layer in layers] for _ in range(2)
    )
    positions = contexts = 0
    digest = hashlib.sha256()
    with ExitStack() as stack:
        for i, layer in enumerate(layers):

            def observe(_module, args, i=i):
                values = args[0][0, 1:]
                minima, maxima = torch.aminmax(values, dim=0)
                torch.minimum(low[i], minima, out=low[i])
                torch.maximum(high[i], maxima, out=high[i])

            stack.callback(
                layer.down_projection.register_forward_pre_hook(observe).remove
            )
        for ids in sequences:
            for start in range(0, len(ids), seq_len):
                chunk = ids[start : start + min(seq_len, max_tokens - positions + 1)]
                if len(chunk) < 2:
                    continue
                digest.update(np.asarray([len(chunk), *chunk], dtype="<i8").tobytes())
                engine._forward(engine.batch([chunk]))
                positions += len(chunk) - 1
                contexts += 1
                if positions == max_tokens:
                    break
            if positions == max_tokens:
                break
    if not positions:
        raise ValueError(
            "Activation calibration needs a context with at least two tokens"
        )

    def export(rows):
        values = np.zeros((len(layers), width), dtype=np.float32)
        for i, row in enumerate(rows):
            values[i, : len(row)] = row.float().cpu().numpy()
        return values

    return {
        "pos": export(high),
        "neg": export(low),
        "tokens": positions,
        "contexts": contexts,
        "input_sha256": digest.hexdigest(),
        "widths": [layer.width for layer in layers],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="command")
    for name in ("steer-index", "capture-prefill", "stats", "act-scale"):
        cmd = sub.add_parser(name)
        cmd.add_argument("db", type=Path)
        cmd.add_argument("--out", type=Path, required=True)
        if name in ("steer-index", "capture-prefill"):
            cmd.add_argument("--batch-size", type=positive, default=16)
        if name == "capture-prefill":
            cmd.add_argument("--layers", required=True)
        elif name != "act-scale":
            cmd.add_argument("--layer", type=int)
        if name == "steer-index":
            cmd.add_argument("--neurons", default="all")
            cmd.add_argument("--k", type=positive, default=12)
        if name in ("stats", "act-scale"):
            cmd.add_argument(
                "--corpus", type=Path, help="Plain text, one context per line"
            )
        if name == "act-scale":
            cmd.add_argument("--tokens", type=positive, default=10000)
            cmd.add_argument("--seq-len", type=positive, default=512)
    args = p.parse_args()
    with closing(Store(args.db)) as store:
        cfg = store.config
        engine = Engine.load(cfg["model"], cfg["revision"])
        if args.command == "capture-prefill":
            prefill(
                engine,
                store,
                neurons(args.layers, len(engine.arch.layers)),
                args.batch_size,
                args.out,
            )
            return
        layer = cfg["layer"] if getattr(args, "layer", None) is None else args.layer
        if args.command == "steer-index":
            data = steer_index(
                engine,
                layer,
                neurons(args.neurons, engine.arch.layer(layer).width),
                args.batch_size,
                args.k,
            )
        else:
            with ExitStack() as stack:
                sequences = cfg["prompt_ids"].values()
                if args.corpus:
                    lines = stack.enter_context(args.corpus.open(encoding="utf-8"))
                    sequences = (
                        engine.tokenizer(
                            line.strip(), add_special_tokens=False
                        ).input_ids
                        for line in lines
                        if line.strip()
                    )
                data = (
                    activation_scale(engine, sequences, args.tokens, args.seq_len)
                    if args.command == "act-scale"
                    else stats(engine, layer, sequences)
                )
        save_npz(args.out, **data, model=cfg["model"], revision=cfg["revision"] or "")


if __name__ == "__main__":
    main()
