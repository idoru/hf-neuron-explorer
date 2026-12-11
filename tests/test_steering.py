from dataclasses import replace

import pytest
import torch
from transformers import (
    GemmaConfig,
    GemmaForCausalLM,
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from hf_neuron_explorer.architecture import get_down_projection_direction, inspect_model
from hf_neuron_explorer.engine import Engine, inject, normalized_push
from hf_neuron_explorer.explore import connection_web, direct_links, write_layout
from hf_neuron_explorer.geometry import connection_index


def tiny(model_class, config_class):
    if config_class is GPT2Config:
        config = config_class(vocab_size=48, n_embd=16, n_layer=2, n_head=2, n_inner=24)
    else:
        config = config_class(
            vocab_size=48,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        )
    return model_class(config).eval()


@pytest.mark.parametrize(
    "cls,cfg",
    [
        (LlamaForCausalLM, LlamaConfig),
        (Qwen2ForCausalLM, Qwen2Config),
        (GemmaForCausalLM, GemmaConfig),
        (GPT2LMHeadModel, GPT2Config),
    ],
)
def test_direction_is_single_neuron_write(cls, cfg):
    model = tiny(cls, cfg)
    block = inspect_model(model).layer(1)
    assert block.width == 24
    proj = block.block.mlp.c_proj if cfg is GPT2Config else block.block.mlp.down_proj
    activation = torch.randn(3, block.width)
    shifted = activation.clone()
    shifted[:, 17] += 1.5
    expected = get_down_projection_direction(model, 1, 17).expand(3, -1)
    torch.testing.assert_close(proj(shifted) - proj(activation), 1.5 * expected)
    mlp = block.block.mlp
    features = (
        mlp.c_fc.weight[:, 17]
        if cfg is GPT2Config
        else torch.cat((mlp.gate_proj.weight[17], mlp.up_proj.weight[17]))
    )
    torch.testing.assert_close(block.read_features()[17], features)
    with pytest.raises(IndexError):
        block.direction(-1)


def test_residual_intervention_matches_activation_perturbation_and_cached_decode():
    torch.manual_seed(12)
    model = tiny(LlamaForCausalLM, LlamaConfig)
    layer = inspect_model(model).layer(0)
    direction = layer.direction(9)
    doses = torch.tensor([-0.7, 0.8])
    median = 2.5
    offsets = normalized_push(direction.expand(2, -1), doses, median)
    torch.testing.assert_close(offsets.norm(dim=-1), doses.abs() * median)
    prompts = torch.tensor([[1, 2, 3], [3, 5, 7]])
    coefficient = doses * median / direction.norm()

    def shift(_module, inputs):
        h = inputs[0].clone()
        h[:, :, 9] += coefficient[:, None]
        return (h,)

    with torch.inference_mode():
        base = model(prompts).logits
        handle = layer.block.mlp.down_proj.register_forward_pre_hook(shift)
        try:
            reference = model(prompts).logits
        finally:
            handle.remove()
        with inject(layer, offsets):
            result = model(prompts, use_cache=True)
            torch.testing.assert_close(result.logits, reference)
            token = result.logits[:, -1].argmax(-1)[:, None]
            cached = model(token, cache=result.past_key_values).logits[:, -1]
            torch.testing.assert_close(
                cached, model(torch.cat([prompts, token], dim=1)).logits[:, -1]
            )
        torch.testing.assert_close(model(prompts).logits, base)


def test_zero_and_negative_scale():
    with pytest.raises(ValueError, match="zero"):
        normalized_push(torch.zeros(3), 1.0, 1.0)
    with pytest.raises(ValueError, match="median"):
        normalized_push(torch.ones(3), -1.0, 0.0)


def test_signed_links_match_dense_pair_and_layout_is_invertible():
    torch.manual_seed(17)
    model = tiny(Qwen2ForCausalLM, Qwen2Config)
    arch = inspect_model(model)
    first, second = arch.layers
    scale = torch.linspace(0.4, 1.8, first.writes.shape[0])
    with torch.no_grad():
        second.block.post_attention_layernorm.weight.copy_(scale)
    writes = first.writes * scale[:, None]
    pair = (second.block.mlp.up_proj.weight @ writes) * (
        second.block.mlp.gate_proj.weight @ writes
    )
    for layer, side, vec in [(0, "down", pair[:, 5]), (1, "up", pair[5])]:
        links = direct_links(arch, layer, 5, limit=4)[side]
        z = (vec.abs() - vec.abs().mean()) / (vec.abs().std() + 1e-8)
        for r, idx in zip(links, z.topk(4).indices.tolist(), strict=True):
            assert r["layer"] == 1 - layer and r["neuron"] == idx
            assert r["z"] == pytest.approx(z[idx].item(), abs=1e-5)
            assert r["sign"] == vec[idx].sign().item()
    edges = connection_web(lambda l, n: direct_links(arch, l, n), 0, 5, 3, 2)
    assert len(edges) == 2 and all(
        e["source"] == (0, 5) and e["hop"] == 1 for e in edges
    )
    layout = write_layout(arch).reshape(2, 24)
    assert all(sorted(row) == list(range(24)) for row in layout)


@pytest.mark.parametrize(
    "cls,cfg", [(Qwen2ForCausalLM, Qwen2Config), (GPT2LMHeadModel, GPT2Config)]
)
@pytest.mark.parametrize("max_elements", [48, 2048])
def test_cached_connections_match_live_connections_across_three_layers(
    cls, cfg, max_elements
):
    torch.manual_seed(33)
    arch = inspect_model(tiny(cls, cfg))
    third = inspect_model(tiny(cls, cfg)).layer(1)
    arch = replace(arch, layers=(*arch.layers, third))
    table = connection_index(arch, limit=5, max_elements=max_elements)
    for layer in range(3):
        for neuron in (0, 15, 23):
            expected = direct_links(arch, layer, neuron, limit=5)
            for side, rows in expected.items():
                z, peers, ns, signs = (
                    table[side + "_" + key][layer, neuron]
                    for key in ("z", "layer", "n", "sign")
                )
                assert sum(z > -1000) == len(rows)
                for i, row in enumerate(rows):
                    assert (peers[i], ns[i], signs[i]) == (
                        row["layer"],
                        row["neuron"],
                        row["sign"],
                    )
                    assert z[i] == pytest.approx(row["z"], abs=0.005)


def test_plain_mlp_read_alignment_centers_the_write():
    model = tiny(GPT2LMHeadModel, GPT2Config)
    arch = inspect_model(model)
    writer, reader = arch.layers
    vector = writer.direction(7)
    expected = (
        (vector - vector.mean()) * reader.block.ln_2.weight
    ) @ reader.block.mlp.c_fc.weight
    torch.testing.assert_close(reader.read_alignment(vector), expected)
    torch.testing.assert_close(reader.read_alignment(writer.writes, 3)[7], expected[3])


def test_generate_uses_raw_greedy_logits():
    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def decode(self, ids, **kwargs):
            return " ".join(map(str, ids))

    model = tiny(Qwen2ForCausalLM, Qwen2Config)
    model.generation_config.repetition_penalty = 5.0
    model.generation_config.forced_eos_token_id = 2
    e = Engine(model, Tokenizer())
    ids = [[1, 6, 6, 6, 7]]
    with torch.inference_mode():
        expected = e._forward(e.batch(ids)).log_softmax(-1)
    row = e.generate(0, ids, None, max_tokens=1)[0]
    assert row["token_ids"] == [expected.argmax().item()]
    assert row["logprob"][0] == pytest.approx(expected.max().item(), abs=1e-5)
    # A fixed-length timing arm may encounter EOS in its first step.
    e.eos = expected.argmax().item()
    assert e.generate(0, ids, None, max_tokens=3)[0]["finish"] == "stop"
    fixed = e.generate(0, ids, None, max_tokens=3, top_k=0, ignore_eos=True)[0]
    assert fixed["finish"] == "length" and len(fixed["token_ids"]) == 3
    assert fixed["token_ids"][0] == e.eos and fixed["logprob"] == []


def test_corpus_calibration_excludes_first_token_and_interpolates_even_p50():
    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 2

    model = tiny(LlamaForCausalLM, LlamaConfig)
    engine = Engine(model, Tokenizer())
    sequences = [[8], [1, 4, 6], [3, 5, 9]]
    medians = engine.corpus_medians([0, 1], sequences)
    for layer in (0, 1):
        rows = []

        def collect(_module, _args, output, rows=rows):
            h = output[0] if isinstance(output, tuple) else output
            rows.extend(h[0, 1:].norm(dim=1).tolist())

        handle = engine.arch.layer(layer).block.register_forward_hook(collect)
        try:
            with torch.inference_mode():
                for ids in sequences:
                    engine._forward(engine.batch([ids]))
        finally:
            handle.remove()
        assert len(rows) == 4
        assert medians[layer] == pytest.approx(sum(sorted(rows)[1:3]) / 2)
    with pytest.raises(ValueError, match="noninitial"):
        engine.corpus_medians([1], [[2]])
