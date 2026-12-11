import itertools
import math
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .design import DESIGN, PROMPTS, question
from .engine import Engine, normalized_push
from .rank import rank
from .store import Store


def neurons(spec, width):
    if spec == "all":
        return list(range(width))
    chosen = set()
    for part in spec.split(","):
        lo, dash, hi = part.partition("-")
        start, end = int(lo), int(hi) if dash else int(lo)
        if not 0 <= start <= end < width:
            raise ValueError(f"Neuron range must lie within 0..{width - 1}: {part}")
        chosen.update(range(start, end + 1))
    return sorted(chosen)


def control_vectors(profile, seed, layer, count, width, hidden):
    if profile == "lyra":
        rng = np.random.default_rng(seed)
        # Lyra first samples reference neuron IDs to match raw column lengths.
        # Relative normalization cancels those lengths, but the draws advance PCG64.
        rng.integers(width, size=count)
        return rng.standard_normal((count, hidden)).astype("float32")
    return np.stack(
        [
            np.random.default_rng([seed * 100003 + n, layer]).standard_normal(hidden)
            for n in range(count)
        ]
    ).astype("float32")


def run(args, engine=None):
    model_id = (
        str(Path(args.model).resolve()) if Path(args.model).is_dir() else args.model
    )
    if engine is None:
        engine = Engine.load(model_id, args.revision)
    layer = engine.arch.layer(args.layer)
    selected = neurons(args.neurons, layer.width)
    prompts = {k: question(engine.tokenizer, v) for k, v in PROMPTS.items()}
    median = args.median
    if median is None:
        if args.corpus:
            with open(args.corpus) as corpus:
                sequences = (
                    engine.tokenizer(line.strip()).input_ids
                    for line in corpus
                    if line.strip()
                )
                median = engine.median_norm(args.layer, sequences)
        else:
            median = engine.median_norm(args.layer, prompts.values())
    if not math.isfinite(median) or median <= 0:
        raise ValueError("Calibration requires a finite positive median")
    random_vectors = control_vectors(
        args.control_rng,
        args.seed,
        args.layer,
        args.controls,
        layer.width,
        layer.writes.size(0),
    )
    controls = torch.as_tensor(random_vectors, device=layer.writes.device)
    units = [("neuron", n) for n in selected] + [
        ("random", n) for n in range(args.controls)
    ]
    jobs = [("baseline", -1, p, 0.0) for p in prompts]
    jobs.extend((kind, n, p, d) for kind, n in units for p, d in DESIGN)
    config = {
        "format": 2,
        "model": model_id,
        "revision": getattr(engine.model.config, "_commit_hash", None) or args.revision,
        "layer": args.layer,
        "widths": [x.width for x in engine.arch.layers],
        "neurons": selected,
        "controls": args.controls,
        "seed": args.seed,
        "control_rng": args.control_rng,
        "median": median,
        "calibration": "explicit"
        if args.median is not None
        else str(args.corpus or "sweep prompts"),
        "prompts": PROMPTS,
        "prompt_ids": prompts,
        "design": DESIGN,
        "max_tokens": args.max_tokens,
        "top_k": args.top_k,
        "jobs": len(jobs),
        "kernels": True,
        "kernel_profile": engine.kernel_profile,
        "packages": {p: version(p) for p in ("torch", "transformers", "kernels")},
    }
    store = Store(args.out, create=True)
    try:
        store.initialize(config)
        done = set(
            map(tuple, store.db.execute("select kind,neuron,prompt,dose from rollouts"))
        )
        pending = (j for j in jobs if j not in done)
        total_tokens = 0
        finished = len(done)
        start = time.monotonic()
        for group in itertools.batched(pending, args.batch_size):
            # Gather a batch of columns in a single device operation.
            idx = torch.tensor(
                [max(0, j[1]) if j[0] == "neuron" else 0 for j in group],
                device=layer.writes.device,
            )
            directions = layer.writes.index_select(1, idx).T.float()
            rows = [i for i, j in enumerate(group) if j[0] == "random"]
            if rows:
                directions[rows] = controls[[group[i][1] for i in rows]]
            for i, job in enumerate(group):
                if job[0] == "baseline":
                    directions[i].fill_(1)
            pushes = normalized_push(directions, [j[3] for j in group], median)
            outputs = engine.generate(
                args.layer,
                [prompts[j[2]] for j in group],
                pushes,
                args.max_tokens,
                args.top_k,
            )
            store.write_batch(group, outputs)
            total_tokens += sum(len(o["token_ids"]) for o in outputs)
            finished += len(group)
            rate = total_tokens / (time.monotonic() - start)
            print(
                f"{finished}/{len(jobs)} rollouts committed · {rate:.1f} generated tokens/s",
                flush=True,
            )
        rank(store)
    finally:
        store.close()
