"""All model layout assumptions live here. We intervene on the block's outgoing residual."""

from dataclasses import dataclass

import torch
from torch import nn
from transformers.pytorch_utils import Conv1D


class UnsupportedArchitecture(ValueError):
    pass


def rms_epsilon(module):
    return getattr(module, "variance_epsilon", getattr(module, "eps", 1e-6))


def rms_gain(module):
    if module is None or "RMSNorm" not in type(module).__name__:
        raise UnsupportedArchitecture("This readout requires residual RMSNorm")
    weight = module.weight.detach().float()
    if type(module).__name__.startswith(("Gemma", "Qwen3_5")):
        return 1 + weight
    return weight


@dataclass(frozen=True)
class Layer:
    block: nn.Module
    # A view in [hidden, intermediate] order, including for fan-in/fan-out weights.
    writes: torch.Tensor
    down_projection: nn.Module

    @property
    def width(self):
        return self.writes.size(1)

    def direction(self, neuron: int):
        if not 0 <= neuron < self.width:
            raise IndexError(f"Neuron {neuron} outside [0, {self.width})")
        return self.writes[:, neuron].detach()

    @property
    def mlp_input(self):
        return _first(self.block, ("mlp", "fc1"))

    @property
    def attention_input_norm(self):
        return _first(self.block, ("input_layernorm", "ln_1", "self_attn_layer_norm"))

    @property
    def gate_activation(self):
        return _first(self.block, ("mlp.act_fn",))

    @property
    def input_norm(self):
        return _first(
            self.block,
            (
                "pre_feedforward_layernorm",
                "post_attention_layernorm",
                "ln_2",
                "final_layer_norm",
            ),
        )

    @property
    def gate_projections(self):
        return _first(self.block, ("mlp.gate_proj",)), _first(
            self.block, ("mlp.up_proj",)
        )

    def gated_reads(self):
        gate, up = self.gate_projections
        norm = self.input_norm
        kind = type(norm).__name__
        if (
            "RMSNorm" not in kind
            or not isinstance(gate, nn.Linear)
            or not isinstance(up, nn.Linear)
        ):
            raise UnsupportedArchitecture(
                "Direct-path links require dense gated reads and pre-MLP RMSNorm"
            )
        scale = rms_gain(norm).to(norm.weight)
        return gate.weight.detach(), up.weight.detach(), scale

    def plain_read_weights(self):
        reader = _first(self.block, ("mlp.c_fc", "mlp.dense_h_to_4h", "fc1"))
        return reader.weight.T if isinstance(reader, Conv1D) else reader.weight

    def read_features(self):
        """One row per neuron in the input coordinates of its MLP."""
        if hasattr(getattr(self.block, "mlp", None), "gate_proj"):
            gate, up = self.gate_projections
            return torch.cat((gate.weight.detach(), up.weight.detach()), dim=1)
        return self.plain_read_weights().detach()

    def read_alignment(self, writes, neuron=None):
        """Signed read score for one writer or one reader against all writers."""
        mlp = getattr(self.block, "mlp", None)
        if hasattr(mlp, "gate_proj"):
            gate, up, scale = self.gated_reads()
            weighted = writes.to(scale.device) * (
                scale if writes.ndim == 1 else scale[:, None]
            )
            if neuron is None:
                return (gate @ weighted).float() * (up @ weighted).float()
            pair = torch.stack([gate[neuron], up[neuron]]) @ weighted
            return pair[0].float() * pair[1].float()
        rows = self.plain_read_weights()
        writes = writes.to(rows.device)
        if getattr(self.block, "do_layer_norm_before", True):
            norm = _first(
                self.block, ("ln_2", "post_attention_layernorm", "final_layer_norm")
            )
            if not isinstance(norm, nn.LayerNorm):
                raise UnsupportedArchitecture(
                    "Plain-MLP read alignment requires LayerNorm"
                )
            writes = writes - writes.mean(dim=0, keepdim=True)
            scale = norm.weight
            writes = writes * (scale if writes.ndim == 1 else scale[:, None])
        return ((rows if neuron is None else rows[neuron]) @ writes).float()


@dataclass(frozen=True)
class Architecture:
    layers: tuple[Layer, ...]
    final_norm: nn.Module
    head: nn.Module
    output_projection: nn.Module | None

    def layer(self, index):
        if not 0 <= index < len(self.layers):
            raise IndexError(f"Layer {index} outside [0, {len(self.layers)})")
        return self.layers[index]

    def unembed(self, direction):
        h = self.final_norm(direction)
        if self.output_projection is not None:
            h = self.output_projection(h)
        return self.head(h)


def _first(module, paths):
    for path in paths:
        try:
            return module.get_submodule(path)
        except AttributeError:
            continue
    raise UnsupportedArchitecture(
        f"{type(module).__name__}: expected one of {', '.join(paths)}"
    )


def inspect_model(model) -> Architecture:
    base = model.base_model
    blocks = _first(base, ("layers", "language_model.layers", "h", "decoder.layers"))
    norm = _first(
        base,
        (
            "norm",
            "language_model.norm",
            "ln_f",
            "final_layer_norm",
            "decoder.final_layer_norm",
        ),
    )
    hidden = model.config.get_text_config().hidden_size
    layers = []
    for block in blocks:
        proj = _first(
            block, ("mlp.down_proj", "mlp.c_proj", "mlp.dense_4h_to_h", "fc2")
        )
        if isinstance(proj, nn.Linear):
            writes = proj.weight
        elif isinstance(proj, Conv1D):
            writes = proj.weight.T
        else:
            raise UnsupportedArchitecture(
                f"Unsupported dense projection {type(proj).__name__}"
            )
        if writes.is_meta:
            raise UnsupportedArchitecture(
                "Direction extraction needs resident projection weights. "
                "Choose a checkpoint that fits on the Spark without disk offload."
            )
        if (
            writes.ndim != 2
            or writes.size(0) != hidden
            or not writes.is_floating_point()
        ):
            raise UnsupportedArchitecture(
                f"Expected a dense residual-write matrix with {hidden} rows"
            )
        layers.append(Layer(block, writes.detach(), proj))
    if not layers:
        raise UnsupportedArchitecture("No decoder blocks found")
    projection = getattr(getattr(base, "decoder", None), "project_out", None)
    return Architecture(tuple(layers), norm, model.get_output_embeddings(), projection)


def get_down_projection_direction(model, layer: int, neuron: int) -> torch.Tensor:
    """Return the neuron's unnormalized down-projection column in residual coordinates."""
    return inspect_model(model).layer(layer).direction(neuron)
