"""Pack reproducible public web/chat token windows for Lyra-style depth calibration."""

import argparse
import hashlib
import itertools
import json
import os
import tempfile
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoTokenizer

from hf_neuron_explorer.cli import positive
from hf_neuron_explorer.explore import model_identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--web-revision")
    p.add_argument("--chat-revision")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--window", type=positive, default=1024)
    p.add_argument(
        "--windows",
        type=positive,
        default=208,
        help="13 reference batches of 16 windows by default",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.suffix != ".jsonl" or args.out.exists():
        p.error("Choose a new .jsonl output for the packed token arrays")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tokenizer.eos_token_id is None or not tokenizer.chat_template:
        p.error("This reference sampler needs a tokenizer with EOS and a chat template")
    sources = {}

    def stream(name, subset, split, revision):
        sha = HfApi(token=False).dataset_info(name, revision=revision).sha
        sources[name] = sha
        rows = load_dataset(
            name, subset, split=split, revision=sha, streaming=True, token=False
        )
        return iter(rows.shuffle(seed=args.seed))

    web = stream("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", args.web_revision)
    chat = stream("HuggingFaceH4/ultrachat_200k", None, "train_sft", args.chat_revision)

    def token_stream():
        for article, conversation in zip(web, chat):
            dialogue = tokenizer.apply_chat_template(
                conversation["messages"], tokenize=False, enable_thinking=False
            )
            for text in (article["text"], dialogue):
                yield from tokenizer(text, add_special_tokens=False).input_ids
                yield tokenizer.eos_token_id

    tokens = token_stream()
    digest = hashlib.sha256()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
        packed = Path(scratch) / "packed"
        with packed.open("wb") as f:
            for _ in range(args.windows):
                ids = list(itertools.islice(tokens, args.window))
                if len(ids) != args.window:
                    raise ValueError(
                        "Public source ended before all requested windows were packed"
                    )
                line = (json.dumps(ids, separators=(",", ":")) + "\n").encode()
                f.write(line)
                digest.update(line)
        _, revision = model_identity({"model": args.model, "revision": args.revision})
        receipt = {
            "model": args.model,
            "tokenizer_revision": revision or tokenizer.init_kwargs.get("_commit_hash"),
            "sources": sources,
            "seed": args.seed,
            "windows": args.windows,
            "tokens_per_window": args.window,
            "sha256": digest.hexdigest(),
        }
        metadata = Path(scratch) / "metadata"
        metadata.write_text(json.dumps(receipt, indent=2))
        sidecar = args.out.with_suffix(".sources.json")
        os.link(metadata, sidecar)
        try:
            os.link(packed, args.out)
        except OSError:
            sidecar.unlink()
            raise
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
