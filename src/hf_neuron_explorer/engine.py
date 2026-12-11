import inspect
import math
from contextlib import ExitStack, contextmanager
from functools import cached_property

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    KernelConfig,
)

from .architecture import inspect_model
from .design import lens_inputs


def normalized_push(direction, dose, median_residual_norm):
    direction = direction.float()
    norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    if not torch.all(torch.isfinite(norm) & (norm > 0)):
        raise ValueError("Cannot normalize a zero or nonfinite direction")
    if not math.isfinite(median_residual_norm) or median_residual_norm <= 0:
        raise ValueError("Residual median must be finite and positive")
    scales = torch.as_tensor(dose, device=direction.device, dtype=torch.float32)
    offset = direction * (scales.unsqueeze(-1) * median_residual_norm / norm)
    if not torch.isfinite(offset).all():
        raise ValueError("Relative dose produced a nonfinite residual push")
    return offset


@contextmanager
def inject(layer, pushes):
    """One [batch, hidden] offset, broadcast to every prefill and decode position."""
    if pushes is None:
        yield
        return

    def add(_module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if pushes.shape != (h.size(0), h.size(-1)):
            raise ValueError(f"Push {pushes.shape} does not match residual {h.shape}")
        h = h + pushes.to(h)[:, None, :]
        return (h, *output[1:]) if isinstance(output, tuple) else h

    handle = layer.block.register_forward_hook(add)
    try:
        yield
    finally:
        handle.remove()


class Engine:
    def __init__(self, model, tokenizer):
        self.model = model.eval()
        self.kernel_profile = "transformers-default"
        self.tokenizer = tokenizer
        self.arch = inspect_model(model)
        self.device = model.get_input_embeddings().weight.device
        self.pad = tokenizer.pad_token_id
        if self.pad is None:
            self.pad = tokenizer.eos_token_id or 0
        self.eos = model.generation_config.eos_token_id
        if self.eos is None:
            self.eos = tokenizer.eos_token_id
        # Transformers fills unspecified generation options from the checkpoint.
        # Experiments own this model and require raw greedy logits (including
        # for checkpoints such as Qwen2.5-Instruct with a repetition penalty).
        self.model.generation_config = GenerationConfig(
            bos_token_id=model.generation_config.bos_token_id,
            eos_token_id=self.eos,
            pad_token_id=self.pad,
        )
        self.last_only = (
            {"logits_to_keep": 1}
            if "logits_to_keep" in inspect.signature(model.forward).parameters
            else {}
        )

    @classmethod
    def load(cls, model_id, revision=None):
        config = AutoConfig.from_pretrained(model_id, revision=revision)
        options = {}
        if config.get_text_config().model_type == "qwen3_5_text":
            # The GB10 whole-GDN kernel's prefill is single-sequence. Select
            # its batch-aware operator equivalents for sweeps, lenses and chat.
            operators = {
                "chunk_gated_delta_rule": "chunk_gated_delta_rule",
                "fused_recurrent_gated_delta_rule": "recurrent_gated_delta_rule",
                "RMSNormGated": "FusedRMSNormGated",
            }
            options["kernel_config"] = KernelConfig(
                inherit_mapping=False,
                kernel_mapping={
                    name: ("kernels-community/fla:" + target, {"version": 3})
                    for name, target in operators.items()
                },
            )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            use_kernels=True,
            **options,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        if not model.use_kernels:
            raise RuntimeError(
                "Transformers disabled Hub Kernels. Set USE_HUB_KERNELS=YES and retry."
            )
        engine = cls(model, AutoTokenizer.from_pretrained(model_id, revision=revision))
        if options:
            engine.kernel_profile = "batched-fla-v3"
        return engine

    def batch(self, sequences):
        width = max(map(len, sequences))
        if any(not seq for seq in sequences):
            raise ValueError("Every input must contain at least one token")
        ids = [[self.pad] * (width - len(seq)) + list(seq) for seq in sequences]
        masks = [[0] * (width - len(seq)) + [1] * len(seq) for seq in sequences]
        return {
            "input_ids": torch.tensor(ids, device=self.device),
            "attention_mask": torch.tensor(masks, device=self.device),
        }

    def _forward(self, batch):
        # Supply padding-independent positions for models that accept explicit position IDs.
        extra = {}
        if "position_ids" in inspect.signature(self.model.forward).parameters:
            extra["position_ids"] = (batch["attention_mask"].cumsum(-1) - 1).clamp_min(
                0
            )
        return (
            self.model(**batch, **extra, **self.last_only, use_cache=False)
            .logits[:, -1]
            .float()
        )

    @torch.inference_mode()
    def sample_text(self, ids, limit, temperature, min_p, repetition_penalty, seed):
        """Use the same draw sequence for each arm of a paired causal experiment."""
        config = GenerationConfig(
            max_new_tokens=limit,
            do_sample=temperature > 0,
            num_beams=1,
            top_k=0,
            temperature=temperature if temperature > 0 else None,
            min_p=min_p if temperature > 0 else None,
            repetition_penalty=repetition_penalty,
            pad_token_id=self.pad,
            eos_token_id=self.eos,
            use_cache=True,
        )
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            output = self.model.generate(**self.batch([ids]), generation_config=config)
        tokens = output[0, len(ids) :].tolist()
        return {
            "text": self.tokenizer.decode(tokens, skip_special_tokens=True),
            "token_ids": tokens,
        }

    @torch.inference_mode()
    def median_norm(self, layer, sequences):
        norms = []

        def measure(_module, _inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            norms.append(h.float().norm(dim=-1).flatten().cpu())

        handle = self.arch.layer(layer).block.register_forward_hook(measure)
        try:
            for ids in sequences:
                self._forward(self.batch([ids]))
        finally:
            handle.remove()
        if not norms:
            raise ValueError("Calibration corpus contains no tokens")
        return torch.cat(norms).median().item()

    @torch.inference_mode()
    def corpus_medians(self, layers, sequences):
        """Reference corpus P50 of noninitial post-block norms, measured in one pass."""
        values = {layer: [] for layer in layers}
        with ExitStack() as stack:
            for layer, collected in values.items():

                def observe(_module, _inputs, output, collected=collected):
                    h = output[0] if isinstance(output, tuple) else output
                    collected.append(
                        h[:, 1:].float().norm(dim=-1).flatten().cpu().numpy()
                    )

                stack.callback(
                    self.arch.layer(layer).block.register_forward_hook(observe).remove
                )
            for ids in sequences:
                if len(ids) > 1:
                    self._forward(self.batch([ids]))
        if not all(values.values()):
            raise ValueError(
                "Corpus calibration requires at least one noninitial token"
            )
        return {
            layer: float(np.quantile(np.concatenate(chunks), 0.5))
            for layer, chunks in values.items()
        }

    @cached_property
    def contexts(self):
        return lens_inputs(self.tokenizer)

    @torch.inference_mode()
    def lens(self, layer, neuron, contexts=None, median=None, dose=0.8, k=12):
        contexts = self.contexts if contexts is None else contexts
        median = self.median_norm(layer, contexts) if median is None else median
        block = self.arch.layer(layer)
        direction = block.direction(neuron)
        logits = self.arch.unembed(direction[None, None])[0, 0].float()
        k = min(k, logits.numel())

        def tokens(scores):
            values, indices = scores.topk(k)
            return [
                {"id": i, "token": self.tokenizer.decode([i]), "score": v}
                for i, v in zip(indices.tolist(), values.tolist(), strict=True)
            ]

        batch = self.batch(contexts)
        base = self._forward(batch).log_softmax(-1)
        signed = normalized_push(direction, dose, median).expand(len(contexts), -1)
        result = {
            "median": median,
            "dose": dose,
            "logit": {"positive": tokens(logits), "negative": tokens(-logits)},
        }
        for sign, name in [(1, "positive"), (-1, "negative")]:
            with inject(block, sign * signed):
                lp = self._forward(batch).log_softmax(-1)
            delta = lp - base
            result[name] = {
                "tokens": tokens(delta.mean(0)),
                "kl": (lp.exp() * delta).sum(-1).mean().item(),
            }
        return result

    @torch.inference_mode()
    def generate(
        self,
        layer,
        prompts,
        pushes,
        max_tokens,
        top_k=5,
        *,
        on_tokens=None,
        cancel=None,
        ignore_eos=False,
    ):
        batch = self.batch(prompts)
        # Only retain the k most likely tokens per step. generate(output_scores=True)
        # retains a full [batch, vocab] tensor for every generated token.
        alternatives, probabilities = [], []

        def capture(input_ids, scores):
            lps, ids = scores.float().log_softmax(-1).topk(min(top_k, scores.size(-1)))
            probabilities.append(lps)
            alternatives.append(ids)
            return scores

        config = GenerationConfig(
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_tokens,
            eos_token_id=[] if ignore_eos else self.eos,
            pad_token_id=self.pad,
            use_cache=True,
        )
        options = {}
        if on_tokens:

            class Stream:
                prefill = True

                def put(stream, ids):
                    if stream.prefill:
                        stream.prefill = False
                    else:
                        on_tokens(ids.tolist())

                def end(stream):
                    pass

            options["streamer"] = Stream()
        if cancel:
            options["stopping_criteria"] = [lambda *args, **kwargs: cancel.is_set()]
        with inject(self.arch.layer(layer), pushes):
            full = self.model.generate(
                **batch,
                generation_config=config,
                logits_processor=[capture] if top_k else None,
                **options,
            )
        generated = full[:, batch["input_ids"].size(1) :].tolist()
        ids = (
            torch.stack(alternatives, 1).tolist()
            if alternatives
            else [[] for _ in generated]
        )
        lps = (
            torch.stack(probabilities, 1).tolist()
            if probabilities
            else [[] for _ in generated]
        )
        stops = set(
            config.eos_token_id
            if isinstance(config.eos_token_id, list)
            else [config.eos_token_id]
        )
        rows = []
        for seq, choices, scores in zip(generated, ids, lps, strict=True):
            stop = next((i for i, token in enumerate(seq) if token in stops), None)
            end = stop + 1 if stop is not None else len(seq)
            seq, choices, scores = seq[:end], choices[:end], scores[:end]
            # Argmax and topk may break a logit tie differently. Both values coincide.
            rows.append(
                {
                    "text": self.tokenizer.decode(seq, skip_special_tokens=True),
                    "token_ids": seq,
                    "finish": "stop" if stop is not None else "length",
                    "logprob": [v[0] for v in scores],
                    "top_ids": choices,
                    "top_lps": scores,
                }
            )
        return rows
