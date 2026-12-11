"""Head read-distance and token preference across the eight published comparison texts."""

import json
from collections import defaultdict
from importlib.resources import files

import numpy as np
import torch

from .attention import Attention
from .inference import display_units


@torch.inference_mode()
def profile_head(engine, layer, head):
    attention = Attention.inspect(engine.arch.layer(layer))
    if not 0 <= head < attention.heads:
        raise ValueError("Head index outside layer")
    texts = json.loads(
        files("hf_neuron_explorer").joinpath("data/head_prompts.json").read_text()
    )["texts"]
    distances = np.zeros(5)
    negative = 0.0
    queries = 0
    sources = defaultdict(lambda: np.zeros(3))
    pairs = []
    for text in texts:
        ids = engine.tokenizer(text).input_ids
        units = display_units(engine.tokenizer, ids)
        if len(units) < 4:
            continue
        observed = []

        def observe(_module, args, kwargs, observed=observed):
            x = kwargs.get("hidden_states", args[0] if args else None)
            raw, _, _ = attention.components(x, kwargs, head)
            observed.append(raw.cpu().numpy())

        hook = attention.module.register_forward_pre_hook(observe, with_kwargs=True)
        try:
            engine._forward(engine.batch([ids]))
        finally:
            hook.remove()
        raw = observed[0]
        rows = [end - 1 for _, _, end in units[3:]]
        weights = np.stack(
            [raw[rows, start:end].sum(axis=1) for _, start, end in units], axis=1
        )
        weights /= np.maximum(1e-12, np.abs(weights).sum(axis=1, keepdims=True))
        share = np.abs(weights)
        keys = np.arange(len(units))
        query = keys[3:, None]
        lag = query - keys
        for i, mask in enumerate(
            (
                lag == 0,
                lag == 1,
                (lag >= 2) & (lag <= 5) & (keys > 0),
                (lag > 5) & (keys > 0),
                keys == 0,
            )
        ):
            distances[i] += (share * mask).sum()
        negative += np.maximum(-weights, 0).sum()
        queries += len(rows)
        earlier = (lag > 0) & (keys > 0)
        received = (share * earlier).sum(axis=0)
        expected = (earlier / (query + 1)).sum(axis=0)
        for i, (word, _, _) in enumerate(units[1:-1], 1):
            sources[word.strip() or word] += [received[i], expected[i], 1]
        long_range = np.where((lag > 1) & (keys > 0), weights, 0)
        for index in np.argsort(-abs(long_range), axis=None)[:8]:
            row, col = np.unravel_index(index, long_range.shape)
            value = float(long_range[row, col])
            if value:
                pairs.append(
                    {
                        "query": units[row + 3][0],
                        "source": units[col][0],
                        "value": value,
                        "text": text,
                    }
                )
    preferred = sorted(
        (
            (r - e, word, r / e)
            for word, (r, e, n) in sources.items()
            if n >= 2 and r > e > 0
        ),
        reverse=True,
    )
    return {
        "texts": len(texts),
        "queries": queries,
        "distance": dict(
            zip(
                ("self", "previous", "2–5 back", "further back", "first"),
                (distances / queries).tolist(),
                strict=True,
            )
        ),
        "negative": float(negative / queries),
        "sources": [{"token": w, "lift": v} for _, w, v in preferred[:10]],
        "pairs": sorted(pairs, key=lambda pair: -abs(pair["value"]))[:8],
    }
