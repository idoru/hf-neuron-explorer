"""Compare the throughput of the explorer's steering, trace and capture paths."""

import argparse
import itertools
import json
import time
from contextlib import ExitStack, closing
from pathlib import Path

import torch

from hf_neuron_explorer.cli import positive
from hf_neuron_explorer.engine import Engine, normalized_push
from hf_neuron_explorer.store import Store

CONDITIONS = {
    # per-request steering, record last prompt input, number of top logprobs, fixed length
    "unsteered": (False, False, 0, True),
    "steered": (True, False, 0, True),
    "steered+capture": (True, True, 0, True),
    "steered+logprobs5": (True, False, 5, True),
    "sweep-varlen": (True, True, 5, False),
    "sweep-fixed": (True, True, 5, True),
}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "db", type=Path, help="Checkpoint, layer, prompt and median from a sweep"
    )
    parser.add_argument("--requests", type=positive, default=256)
    parser.add_argument("--batch-size", type=positive, default=64)
    parser.add_argument("--tokens", type=positive, default=256)
    parser.add_argument(
        "--only", choices=CONDITIONS, nargs="+", default=list(CONDITIONS)
    )
    args = parser.parse_args()
    with closing(Store(args.db)) as store:
        cfg = store.config
    engine = Engine.load(cfg["model"], cfg["revision"])
    layer = cfg["layer"]
    block = engine.arch.layer(layer)
    prompt = cfg["prompt_ids"].get("orange") or next(iter(cfg["prompt_ids"].values()))
    layers = [layer + i for i in (0, 1, 4, 8) if layer + i < len(engine.arch.layers)]
    end_markers = set(engine.eos if isinstance(engine.eos, list) else [engine.eos])
    end_markers.add(engine.tokenizer.get_vocab().get("<|im_end|>"))
    warmup = min(args.requests, args.batch_size, 32)
    engine.generate(layer, [prompt] * warmup, None, min(4, args.tokens), 5)
    for condition in args.only:
        steer, capture, top_k, fixed = CONDITIONS[condition]
        generated = before_end = captured = 0
        start = time.perf_counter()
        for batch in itertools.batched(range(args.requests), args.batch_size):
            push = None
            if steer:
                units = [n % block.width for n in batch]
                push = normalized_push(block.writes[:, units].T, 0.5, cfg["median"])
            with ExitStack() as hooks:
                captures = {}
                if capture:
                    for i in layers:

                        def observe(_module, inputs, i=i, captures=captures):
                            if i not in captures:
                                captures[i] = inputs[0][:, -1].to(
                                    device="cpu", dtype=torch.float16, copy=True
                                )

                        hooks.callback(
                            engine.arch.layer(i)
                            .mlp_input.register_forward_pre_hook(observe)
                            .remove
                        )
                rows = engine.generate(
                    layer,
                    [prompt] * len(batch),
                    push,
                    args.tokens,
                    top_k,
                    ignore_eos=fixed,
                )
                if len(captures) != (len(layers) if capture else 0):
                    raise RuntimeError("Missing last-prompt MLP capture")
                captured += sum(value.nbytes for value in captures.values())
            for row in rows:
                ids = row["token_ids"]
                if fixed and len(ids) != args.tokens:
                    raise RuntimeError("A fixed-length request stopped early")
                generated += len(ids)
                before_end += next(
                    (i for i, token in enumerate(ids) if token in end_markers), len(ids)
                )
        elapsed = time.perf_counter() - start
        print(
            json.dumps(
                {
                    "condition": condition,
                    "model": cfg["model"],
                    "layer": layer,
                    "requests": args.requests,
                    "batch_size": args.batch_size,
                    "max_tokens": args.tokens,
                    "elapsed_seconds": elapsed,
                    "generated_tokens": generated,
                    "tokens_per_second": generated / elapsed,
                    "tokens_before_end_marker": before_end,
                    "requests_per_second": args.requests / elapsed,
                    "prefill_capture_bytes": captured,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
