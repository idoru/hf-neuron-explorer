"""Sample FineFineWeb and index signed MLP activations per domain and neuron."""

import argparse
import fcntl
import json
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import httpx
import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_url
from transformers import AutoTokenizer

from .engine import Engine
from .explore import model_identity
from .store import Store

DATASET = "m-a-p/FineFineWeb"
REVISION = "7fd92dc825a75cbff271a5a52eea0eda91a2c112"


def prefix_lines(url):
    for attempt in range(5):
        try:
            with httpx.stream(
                "GET",
                url,
                headers={"Range": "bytes=0-3999999"},
                follow_redirects=True,
                timeout=90,
            ) as response:
                response.raise_for_status()
                data = bytearray()
                for chunk in response.iter_bytes(65536):
                    data.extend(chunk)
                    if len(data) >= 4_000_000:
                        break
                return bytes(data).split(b"\n")[:-1]
        except httpx.HTTPError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def sample(root, tokenizer, domains, target):
    def fetch(item):
        name, shards = item
        dest = root / (name + ".npz")
        if dest.is_file():
            return
        tokens = []
        starts = []
        urls = []
        length = 0
        for shard in shards:
            url = hf_hub_url(DATASET, shard, repo_type="dataset", revision=REVISION)
            taken = 0
            for line in prefix_lines(url):
                record = json.loads(line)
                ids = tokenizer(
                    record["text"],
                    add_special_tokens=False,
                    truncation=True,
                    max_length=512,
                ).input_ids
                if len(ids) < 32:
                    continue
                starts.append(length)
                tokens.extend(ids)
                urls.append(record.get("url") or "")
                taken += len(ids)
                length += len(ids)
                if taken >= target // len(shards) + 1:
                    break
        if not starts:
            raise ValueError(f"No documents sampled for {name}")
        starts.append(length)
        with tempfile.NamedTemporaryFile(dir=root, suffix=".npz", delete=False) as f:
            np.savez_compressed(
                f, tokens=np.asarray(tokens, np.int32), starts=starts, urls=urls
            )
            Path(f.name).replace(dest)
        print(f"Sampled {name}: {len(urls)} documents, {length} tokens", flush=True)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, domains.items()))


@torch.inference_mode()
def index_domain(engine, root, name, k, batch_tokens):
    dest = root / name
    if dest.is_dir():
        return
    with np.load(root / (name + ".npz")) as doc:
        tokens, starts = doc["tokens"], doc["starts"]
    state = []
    for layer in engine.arch.layers:
        shape = (layer.width, k)
        state.append(
            {
                "best": torch.full((2, *shape), -torch.inf, device=engine.device),
                "positions": torch.full(
                    (2, *shape), -1, device=engine.device, dtype=torch.int32
                ),
                "sums": torch.zeros(
                    4, layer.width, device=engine.device, dtype=torch.float64
                ),
            }
        )
    count = 0

    def collect(i):
        def observe(_mod, args):
            x = args[0].flatten(0, 1).index_select(0, real_rows)
            st = state[i]
            if x.is_cuda:
                from .corpus_moments import moments

                st["sums"] += moments(x)
            else:
                f = x.float()
                st["sums"] += torch.stack(
                    (
                        f.clamp_min(0).sum(0),
                        (-f).clamp_min(0).sum(0),
                        f.sum(0),
                        f.square().sum(0),
                    )
                )
            features = x.T.contiguous()
            for pole, sign in enumerate((1, -1)):
                val, where = features.topk(
                    min(k, len(x)), dim=1, largest=sign == 1, sorted=False
                )
                merged = torch.cat([st["best"][pole], sign * val.float()], dim=1)
                idx = torch.cat([st["positions"][pole], positions[where]], dim=1)
                st["best"][pole], take = merged.topk(k, dim=1)
                st["positions"][pole] = idx.gather(1, take)

        return observe

    with ExitStack() as stack:
        for i, layer in enumerate(engine.arch.layers):
            stack.callback(
                layer.down_projection.register_forward_pre_hook(collect(i)).remove
            )
        first = 0
        while first < len(starts) - 1:
            last = first + 1
            while (
                last < len(starts) - 1
                and starts[last + 1] - starts[first] <= batch_tokens
            ):
                last += 1
            seqs = [
                tokens[starts[j] : starts[j + 1]].tolist() for j in range(first, last)
            ]
            batch = engine.batch(seqs)
            valid = batch["attention_mask"].bool()
            mask = valid & (valid.cumsum(1) > 1)
            real_rows = mask.flatten().nonzero().flatten()
            absolute = (
                torch.as_tensor(starts[first:last], device=engine.device)[:, None]
                + valid.cumsum(1)
                - 1
            )
            positions = absolute[mask].to(torch.int32)
            engine._forward(batch)
            count += positions.numel()
            first = last
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        tmp = Path(scratch) / name
        tmp.mkdir()
        for key in ("best", "positions", "sums"):
            arrays = [st[key].cpu().numpy() for st in state]
            if key == "best":
                arrays = [a.astype(np.float16) for a in arrays]
            np.save(tmp / (key + ".npy"), np.concatenate(arrays, axis=1))
        (tmp / "count").write_text(str(count))
        tmp.rename(dest)
    print(f"Indexed {name}: {count} noninitial tokens", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tokens-per-domain", type=int, default=300000)
    p.add_argument("--k", type=int, default=48)
    p.add_argument("--batch-tokens", type=int, default=4096)
    p.add_argument("--sample-only", action="store_true")
    a = p.parse_args()
    if min(a.tokens_per_domain, a.k, a.batch_tokens) < 1:
        p.error("Counts must be positive")
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / ".builder.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        run(a)


def shard_sample():
    listing = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=REVISION)
    groups = {}
    for file in sorted(listing):
        if file.count("/") == 1 and file.endswith(".jsonl"):
            groups.setdefault(file.split("/")[0], []).append(file)
    rng = random.Random(0)
    return {
        domain: rng.sample(files, min(3, len(files)))
        for domain, files in groups.items()
    }


def run(a):
    store = Store(a.db)
    cfg = store.config
    store.close()
    model, revision = model_identity(cfg)
    path = a.out / "manifest.json"
    existing = json.loads(path.read_text()) if path.exists() else None
    domains = existing["shards"] if existing else shard_sample()
    manifest = {
        "dataset": DATASET,
        "dataset_revision": REVISION,
        "model": model,
        "revision": revision,
        "widths": cfg["widths"],
        "k": a.k,
        "tokens_per_domain": a.tokens_per_domain,
        "shards": domains,
    }
    if existing is not None and existing != manifest:
        raise ValueError("Corpus settings differ")
    if not existing:
        with tempfile.NamedTemporaryFile(mode="w", dir=a.out, delete=False) as f:
            json.dump(manifest, f)
            scratch = Path(f.name)
        scratch.replace(path)
    if any(not (a.out / (name + ".npz")).is_file() for name in domains):
        sample(
            a.out,
            AutoTokenizer.from_pretrained(model, revision=revision),
            domains,
            a.tokens_per_domain,
        )
    pending = [name for name in domains if not (a.out / name / "count").is_file()]
    if not a.sample_only and pending:
        engine = Engine.load(model, revision)
        for name in pending:
            index_domain(engine, a.out, name, a.k, a.batch_tokens)


if __name__ == "__main__":
    main()
