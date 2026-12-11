"""Opt-in regression for GB10 GDN batch isolation, using an actual loaded checkpoint."""

import os

import pytest
import torch

from hf_neuron_explorer.design import PROMPTS, question
from hf_neuron_explorer.engine import Engine, inject, normalized_push


@pytest.mark.skipif(
    "HFNE_SPARK_MODEL" not in os.environ,
    reason="set HFNE_SPARK_MODEL for the CUDA checkpoint test",
)
@torch.inference_mode()
def test_mixed_batch_agrees_with_single_requests():
    engine = Engine.load(os.environ["HFNE_SPARK_MODEL"])
    layer = engine.arch.layer(22)
    prompts = [question(engine.tokenizer, v) for v in PROMPTS.values()]
    writes = torch.stack([layer.direction(n) for n in [2742, 3103, 4957, 5344]])
    pushes = normalized_push(writes, [0.0, 0.8, -0.7, 0.5], 25.4)
    with inject(layer, pushes):
        batched = engine._forward(engine.batch(prompts)).log_softmax(-1)
    for i, p in enumerate(prompts):
        with inject(layer, pushes[i : i + 1]):
            single = engine._forward(engine.batch([p])).log_softmax(-1)
        kl = (single.exp() * (single - batched[i])).sum().item()
        assert kl < 0.02, (i, kl)
