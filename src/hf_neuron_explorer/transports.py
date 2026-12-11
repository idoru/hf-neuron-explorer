"""Fit input-side read maps and rebuild R, J++ and S token rankings from supplied maps."""

import argparse
import hashlib
import json
import tempfile
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.autograd import forward_ad

from .architecture import UnsupportedArchitecture, rms_epsilon, rms_gain
from .cli import positive
from .engine import Engine
from .measure import save_npz
from .store import Store
from .sweep import neurons


@contextmanager
def relevance_rules(engine, mode):
    """Preserve primal values and substitute the nominated linearization."""
    with ExitStack() as hooks:
        if mode == "relp":

            def norm(mod, args, value):
                x = args[0].float()
                epsilon = rms_epsilon(mod)
                gain = rms_gain(mod)
                linear = (
                    x
                    * gain
                    * torch.rsqrt(x.detach().square().mean(-1, keepdim=True) + epsilon)
                ).to(value.dtype)
                return value.detach() + (linear - linear.detach())

            for layer in engine.arch.layers:
                layer.gated_reads()
                gate, up = layer.gate_projections
                activation = layer.gate_activation
                if "silu" not in type(activation).__name__.lower():
                    raise UnsupportedArchitecture(
                        "RelP fitting requires a SiLU gated MLP"
                    )

                def read(
                    _mlp,
                    args,
                    value,
                    gate=gate,
                    up=up,
                    act=activation,
                    down=layer.down_projection,
                ):
                    g, u = gate(args[0]), up(args[0])
                    # Freeze the SiLU gate and split relevance equally across the product.
                    linear = down(
                        (g * g.detach().sigmoid() * u.detach() + act(g).detach() * u)
                        * 0.5
                    )
                    return value.detach() + (linear - linear.detach())

                for mod in (layer.attention_input_norm, layer.input_norm):
                    hooks.callback(mod.register_forward_hook(norm).remove)
                hooks.callback(layer.mlp_input.register_forward_hook(read).remove)
        yield


class CapturedLayers(Exception):
    """Stop a private derivative pass once the deepest requested residual has been read."""


@torch.no_grad()
def fit_prompt(engine, ids, layers, skip, batch):
    e = engine.model.get_input_embeddings()
    ids = torch.as_tensor(ids, device=e.weight.device, dtype=torch.long)[None, :]
    base = e(ids)
    width = base.shape[-1]
    kept = slice(skip, -1)
    count = base[:, kept].shape[1]
    if not count:
        raise ValueError(
            "A fit prompt has no positions between skip and the final token"
        )
    measured = {
        layer: torch.empty(width, width, device="cpu", dtype=torch.float32)
        for layer in layers
    }
    with ExitStack() as stack:

        def record(layer):
            def hook(_mod, args):
                tangent = forward_ad.unpack_dual(args[0]).tangent
                if tangent is None:
                    raise ValueError("Model discarded the embedding tangent")
                measured[layer][:, start:end] = tangent[:, kept].float().mean(1).T.cpu()
                if layer == max(layers):
                    raise CapturedLayers()

            return hook

        for layer in layers:
            stack.callback(
                engine.arch.layer(layer)
                .input_norm.register_forward_pre_hook(record(layer))
                .remove
            )
        for start in range(0, width, batch):
            end = min(start + batch, width)
            vectors = base.new_zeros(end - start, base.shape[1], width)
            row = torch.arange(end - start, device=base.device)
            vectors[row, kept, start + row] = 1
            with forward_ad.dual_level():
                inputs = forward_ad.make_dual(
                    base.expand(end - start, -1, -1).contiguous(), vectors
                )
                try:
                    engine.model(inputs_embeds=inputs, use_cache=False)
                except CapturedLayers:
                    pass
    return measured, count


def save_maps(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        torch.save(data, f)
        scratch = Path(f.name)
    scratch.replace(path)


def fit(engine, texts, layers, skip, max_len, batch, mode, out, identity, shard=(0, 1)):
    part, parts = shard
    indices = list(range(part, len(texts), parts))
    signature = {
        "checkpoint": identity,
        "mode": mode,
        "skip": skip,
        "max_len": max_len,
        "layers": layers,
        "prompts": hashlib.sha256(
            json.dumps(texts, ensure_ascii=False).encode()
        ).hexdigest(),
        "prompt_indices": indices,
    }
    texts = [texts[i] for i in indices]
    partial = out.with_suffix(out.suffix + ".partial")
    state = (
        torch.load(partial, map_location="cpu", weights_only=True)
        if partial.exists()
        else {"signature": signature, "done": 0, "positions": 0, "sums": {}}
    )
    if state["signature"] != signature:
        raise ValueError("Saved fitting state belongs to different inputs")
    with relevance_rules(engine, mode):
        for i, text in enumerate(texts[state["done"] :], state["done"]):
            ids = engine.tokenizer(text, truncation=True, max_length=max_len).input_ids
            estimate, count = fit_prompt(engine, ids, layers, skip, batch)
            for layer, mat in estimate.items():
                if layer in state["sums"]:
                    state["sums"][layer] += mat
                else:
                    state["sums"][layer] = mat
            state["done"] = i + 1
            state["positions"] += count
            save_maps(partial, state)
    if not state["done"]:
        raise ValueError("Provide at least one fit prompt")
    save_maps(
        out,
        dict(
            maps={k: v / state["done"] for k, v in state["sums"].items()},
            num_prompts=state["done"],
            positions=state["positions"],
            **signature,
        ),
    )


def merge_fits(paths, out):
    signature = None
    seen = set()
    total = 0
    positions = 0
    sums = {}
    for path in paths:
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        options = {
            k: data[k]
            for k in ("prompts", "checkpoint", "layers", "mode", "skip", "max_len")
        }
        if signature is not None and signature != options:
            raise ValueError("Input lenses used different prompts or fitting settings")
        signature = options
        ids = set(data["prompt_indices"])
        n = data["num_prompts"]
        if len(ids) != n or ids & seen:
            raise ValueError("Input lens shards contain overlapping prompts")
        seen.update(ids)
        total += n
        positions += data["positions"]
        for layer, mat in data["maps"].items():
            if layer not in sums:
                sums[layer] = mat * n
            else:
                sums[layer].add_(mat, alpha=n)
    save_maps(
        out,
        dict(
            maps={l: m / total for l, m in sums.items()},
            num_prompts=total,
            positions=positions,
            prompt_indices=sorted(seen),
            **signature,
        ),
    )


@torch.inference_mode()
def indexed(engine, layer, indices, kind, mat, exclude, k, batch, *, with_scores=False):
    block = engine.arch.layer(layer)
    device = block.writes.device
    matrix = mat.to(device=device, dtype=torch.float32) if mat is not None else None
    if kind == "s":
        gate, up, gain = block.gated_reads()
        gate = F.normalize(gate.float() * gain, dim=1)
        up = F.normalize(up.float() * gain, dim=1)
        vocabulary = engine.model.get_input_embeddings().weight.float()
    else:
        vocabulary = engine.arch.head.weight.float()
    if (
        any(i < 0 or i >= len(vocabulary) for i in exclude)
        or len(vocabulary) - len(set(exclude)) < k
    ):
        raise ValueError("Invalid vocabulary exclusion filter or top-k")
    output = {}
    for sign, side in ((1, "up"), (-1, "down")):
        pieces = []
        values = []
        if kind == "s":
            directions = gate + sign * up
            directions -= directions.mean(0)
        for off in range(0, len(indices), batch):
            ids = indices[off : off + batch]
            if kind == "s":
                features = directions[ids] @ matrix
            else:
                features = block.writes[:, ids].T.float() * sign
                if matrix is not None:
                    features = features @ matrix.T
                norm = engine.arch.final_norm
                features = torch.func.functional_call(
                    norm, {n: w.float() for n, w in norm.named_parameters()}, features
                )
                if engine.arch.output_projection is not None:
                    features = F.linear(
                        features, engine.arch.output_projection.weight.float()
                    )
            scores = features @ vocabulary.T
            if exclude:
                scores[:, exclude] = -torch.inf
            top = scores.topk(k)
            pieces.append(top.indices.to(device="cpu", dtype=torch.int32))
            if with_scores:
                values.append(top.values.cpu())
        output[side] = torch.cat(pieces).numpy()
        if with_scores:
            output[side + "_scores"] = torch.cat(values).numpy()
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    fit_cmd = sub.add_parser("fit-input")
    fit_cmd.add_argument("prompts", type=Path)
    fit_cmd.add_argument("--mode", choices=("grad", "relp"), default="relp")
    fit_cmd.add_argument("--layers", default="all")
    fit_cmd.add_argument("--skip", type=int, default=16)
    fit_cmd.add_argument("--max-len", type=positive, default=128)
    fit_cmd.add_argument("--shard", default="0/1")
    merge = sub.add_parser("merge-input")
    merge.add_argument("shards", nargs="+", type=Path)
    merge.add_argument("--out", type=Path, required=True)
    build = sub.add_parser("index")
    build.add_argument("--kind", choices=("s", "r", "jpp"), required=True)
    build.add_argument("--maps", type=Path, required=True)
    build.add_argument("--exclude", type=Path)
    build.add_argument("--layer", type=int, required=True)
    build.add_argument("--neurons", default="all")
    build.add_argument("--k", type=positive, default=12)
    for cmd in (fit_cmd, build):
        cmd.add_argument("--db", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--batch", type=positive, default=16)
    a = p.parse_args()
    if a.cmd == "merge-input":
        merge_fits(a.shards, a.out)
        return
    with closing(Store(a.db)) as s:
        cfg = s.config
    e = Engine.load(cfg["model"], cfg["revision"])
    if a.cmd == "fit-input":
        if a.skip < 0:
            p.error("--skip must be nonnegative")
        # Fused inference primitives have no forward-AD rule. Only this offline derivative fit uses the float32 math forwards.
        e.model.reset_kernels()
        e.model.set_attn_implementation("eager")
        e.model.float().requires_grad_(False)
        part, parts = map(int, a.shard.split("/"))
        if not 0 <= part < parts:
            p.error("Specify a zero-based shard such as 1/4")
        texts = json.loads(a.prompts.read_text())
        fit(
            e,
            texts,
            neurons(a.layers, len(e.arch.layers)),
            a.skip,
            a.max_len,
            a.batch,
            a.mode,
            a.out,
            [cfg["model"], cfg["revision"]],
            (part, parts),
        )
    else:
        data = torch.load(a.maps, map_location="cpu", weights_only=True, mmap=True)
        if data.get("checkpoint") and data["checkpoint"] != [
            cfg["model"],
            cfg["revision"],
        ]:
            raise ValueError("Fitted map and sweep belong to different checkpoints")
        release_name = data.get("config", {}).get("hf_model_name")
        if release_name and Path(cfg["model"]).name != release_name.split("/")[-1]:
            raise ValueError("Release map targets another checkpoint")
        matrices = data["maps"] if a.kind == "s" else data["parameters"]["jacobians"]
        last = len(e.arch.layers) - 1
        mat = matrices[a.layer] if a.kind == "s" or a.layer != last else None
        excluded = json.loads(a.exclude.read_text()) if a.exclude else []
        ids = neurons(a.neurons, e.arch.layer(a.layer).width)
        save_npz(
            a.out,
            **indexed(e, a.layer, ids, a.kind, mat, excluded, a.k, a.batch),
            neurons=ids,
            layer=a.layer,
            kind=a.kind,
            model=cfg["model"],
            revision=cfg["revision"] or "",
        )


if __name__ == "__main__":
    main()
