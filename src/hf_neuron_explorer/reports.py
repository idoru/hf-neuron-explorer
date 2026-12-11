"""Depth and word-shift analyses, and verified assembly of per-layer shards."""

import argparse
import json
import math
import os
import random
import tempfile
import zlib
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np

from .cli import positive
from .rank import cluster_scores, rank, ranked_words, word_counts, word_set
from .store import Store


def require_complete(store):
    if (
        store.db.execute("select count(*) from rollouts").fetchone()[0]
        != store.config["jobs"]
    ):
        raise ValueError("Finish each input sweep before computing a report")


def rollout_quality(trace):
    ids = trace["token_ids"]
    grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
    return (
        len(set(grams)) / len(grams) if grams else 1.0,
        trace["finish"] == "length",
        np.mean(trace["logprob"]) if trace["logprob"] else 0.0,
    )


def peek(store, args):
    if args.words:
        require_complete(store)
        rankings = [
            (words[0][0] if words else 0.0, kind, n, words[: args.top])
            for kind, n, words in ranked_words(word_counts(store, args.max_rel))
            if (args.kind is None or kind == args.kind)
            and (args.neuron is None or n == args.neuron)
        ]
        print("kind neuron  word (rollouts, z)")
        for _, kind, n, words in sorted(
            rankings, key=lambda row: (-row[0], row[1], row[2])
        ):
            shown = ", ".join(f"{word} ({count}, {z:.2f})" for z, word, count in words)
            print(f"{kind:6} {n:5}  {shown}")
        return
    baseline = {
        p: (text, json.loads(zlib.decompress(blob))["token_ids"])
        for p, text, blob in store.db.execute(
            "select prompt,text,trace from rollouts where kind='baseline'"
        )
    }
    query = (
        "select kind,neuron,prompt,dose,text,trace from rollouts where kind!='baseline'"
    )
    params = []
    if args.kind is not None:
        query += " and kind=?"
        params.append(args.kind)
    if args.neuron is not None:
        query += " and neuron=?"
        params.append(args.neuron)
    previous = None
    curves = defaultdict(list)
    for kind, n, prompt, dose, text, blob in store.db.execute(
        query + " order by kind,neuron,prompt,dose", params
    ):
        trace = json.loads(zlib.decompress(blob))
        ids = trace["token_ids"]
        if prompt not in baseline:
            raise ValueError(f"Waiting for a saved baseline for {prompt}")
        base_text, base_ids = baseline[prompt]
        shared = next(
            (i for i, pair in enumerate(zip(ids, base_ids)) if pair[0] != pair[1]),
            min(len(ids), len(base_ids)),
        )
        changed = shared < max(len(ids), len(base_ids))
        distinct, capped, lp = rollout_quality(trace)
        if args.curves:
            curves[dose, kind].append((changed, shared, capped, distinct, lp))
        else:
            if previous != (kind, n, prompt):
                print(f"\n{kind} {n} · {prompt} · baseline {base_text[: args.width]!r}")
                previous = kind, n, prompt
            departure = str(shared) if changed else "="
            print(
                f"  {dose:+4g}  departure {departure:>3}  {trace['finish']:6}  distinct4 {distinct:.2f}  logprob {lp:.3f}  {text[: args.width]!r}"
            )
    if args.curves:
        print(
            " dose  kind        n  diverged  median shared tokens  capped  distinct4  mean logprob"
        )
        for (dose, kind), rows in sorted(curves.items()):
            moved, shared, capped, distinct, lp = np.asarray(rows).T
            print(
                f"{dose:+5g}  {kind:6} {len(rows):6}  {moved.mean():8.1%}  {np.median(shared):20g}  {capped.mean():6.1%}  {distinct.mean():9.3f}  {lp.mean():12.3f}"
            )


def word_shift(store, k=5):
    require_complete(store)
    presence = defaultdict(Counter)
    for kind, n, text in store.db.execute(
        "select kind,neuron,text from rollouts where kind!='baseline' and abs(dose)<=1.6"
    ):
        presence[kind, n].update(word_set(text))
    controls = [c for (kind, _), c in presence.items() if kind == "random"]
    if len(controls) < 2:
        raise ValueError(
            "Word shift needs at least two controls for leave-one-out scoring"
        )
    pool = Counter()
    for control in controls:
        pool.update(control)
    result = []
    for (kind, n), words in presence.items():
        control = kind == "random"
        scores = []
        for w in pool.keys() | words.keys():
            count = words[w]
            mu = (pool[w] - (count if control else 0)) / (len(controls) - int(control))
            if mu or count >= 2:
                scores.append(((count - mu) / math.sqrt(mu + 0.5), w))
        scores.sort()
        high = [(w, round(z, 2)) for z, w in scores[-k:][::-1] if z > 0]
        low = [(w, round(z, 2)) for z, w in scores[:k] if z < 0]
        result.append(
            {
                "kind": kind,
                "neuron": n,
                "shift": round(sum(abs(z) for _, z in high + low), 3),
                "up": high,
                "down": low,
            }
        )
    return sorted(result, key=lambda row: -row["shift"])


def depth_report(store, n_neurons, n_controls):
    require_complete(store)
    cfg = store.config
    rng = random.Random(cfg["layer"])
    sample = {("neuron", n) for n in rng.sample(sorted(cfg["neurons"]), n_neurons)}
    sample.update(("random", n) for n in rng.sample(range(cfg["controls"]), n_controls))
    baseline = set()
    for (text,) in store.db.execute("select text from rollouts where kind='baseline'"):
        baseline.update(word_set(text))
    counts = defaultdict(Counter)
    quality = defaultdict(list)
    for kind, n, dose, text, blob in store.db.execute(
        "select kind,neuron,dose,text,trace from rollouts"
    ):
        if (kind, n) not in sample:
            continue
        if abs(dose) <= 1.6:
            counts[kind, n].update(word_set(text) - baseline)
        tr = json.loads(zlib.decompress(blob))
        quality[kind, dose].append(rollout_quality(tr))
    scores = cluster_scores(counts)
    summary = depth_scores(cfg, scores)
    summary["coherence"] = {
        f"{kind} {dose:+g}": dict(
            zip(
                ("distinct4", "capped", "logprob"),
                np.mean(rows, axis=0).tolist(),
                strict=True,
            )
        )
        for (kind, dose), rows in quality.items()
    }
    return summary


def depth_scores(cfg, scores):
    real = [s for s in scores if s["kind"] == "neuron"]
    null = [s["mass"] for s in scores if s["kind"] == "random"]
    masses = np.array([s["mass"] for s in real])
    p95 = np.percentile(null, 95)
    return {
        "layer": cfg["layer"],
        "neurons": len(real),
        "controls": len(null),
        "max_tokens": cfg["max_tokens"],
        "median": cfg["median"],
        "null_p50": float(np.median(null)),
        "null_p95": float(p95),
        "null_max": max(null),
        "neuron_p50": float(np.median(masses)),
        "neuron_p90": float(np.percentile(masses, 90)),
        "above_p95": float((masses > p95).mean()),
        "above_max": float((masses > max(null)).mean()),
        "top": real[:5],
    }


def merge(inputs, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with ExitStack() as stack, tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        stores = [stack.enter_context(closing(Store(path))) for path in inputs]
        settings = [s.config for s in stores]

        def shared(cfg):
            return {k: v for k, v in cfg.items() if k not in ("neurons", "jobs")}

        if any(shared(c) != shared(settings[0]) for c in settings[1:]):
            raise ValueError("Shard experiments or their random controls differ")
        cfg = settings[0].copy()
        cfg["neurons"] = sorted(set().union(*(c["neurons"] for c in settings)))
        cfg["jobs"] = len(cfg["prompt_ids"]) + (
            len(cfg["neurons"]) + cfg["controls"]
        ) * len(cfg["design"])
        path = Path(scratch) / "merged.db"
        with closing(Store(path, create=True)) as dst:
            dst.initialize(cfg)
            with dst.db:
                for src in stores:
                    for row in src.db.execute("select * from rollouts"):
                        args = tuple(row)
                        old = dst.db.execute(
                            "select text,trace from rollouts where kind=? and neuron=? and prompt=? and dose=?",
                            args[:4],
                        ).fetchone()
                        if old is None:
                            dst.db.execute(
                                "insert into rollouts values(?,?,?,?,?,?)", args
                            )
                        elif old[0] != row["text"] or zlib.decompress(
                            old[1]
                        ) != zlib.decompress(row["trace"]):
                            raise ValueError(
                                f"Conflicting duplicate rollout {args[:4]}"
                            )
            rank(dst)
            dst.db.execute("pragma wal_checkpoint(truncate)")
        os.link(path, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser(
        "peek",
        help="Inspect saved texts, dose curves and distinctive words in the terminal",
    )
    inspect.add_argument("db", type=Path)
    inspect.add_argument("--kind", choices=("neuron", "random"))
    inspect.add_argument("--neuron", type=int)
    inspect.add_argument(
        "--width",
        type=positive,
        default=110,
        help="Characters of text shown per condition",
    )
    mode = inspect.add_mutually_exclusive_group()
    mode.add_argument(
        "--curves",
        action="store_true",
        help="Compare coherence and departure from baseline by dose",
    )
    mode.add_argument(
        "--words", action="store_true", help="Sort units by their most distinctive word"
    )
    inspect.add_argument("--top", type=positive, default=6, help="Words shown per unit")
    inspect.add_argument(
        "--max-rel",
        type=float,
        default=1.6,
        help="Maximum absolute dose for word counts",
    )
    for command in ("depth", "shift", "merge"):
        q = sub.add_parser(command)
        q.add_argument("databases", type=Path, nargs="+" if command != "shift" else 1)
        q.add_argument("--out", type=Path, required=True)
        if command == "depth":
            q.add_argument("--neurons", type=int)
            q.add_argument("--controls", type=int)
    args = p.parse_args()
    if args.command == "peek":
        if args.max_rel < 0 or not math.isfinite(args.max_rel):
            p.error("--max-rel must be finite and nonnegative")
        with closing(Store(args.db)) as store:
            peek(store, args)
        return
    if args.command == "merge":
        merge(args.databases, args.out)
        return
    with ExitStack() as stack:
        stores = [stack.enter_context(closing(Store(path))) for path in args.databases]
        if args.command == "depth":
            cfg = stores[0].config
            for store in stores[1:]:
                if any(
                    store.config[k] != cfg[k]
                    for k in (
                        "model",
                        "revision",
                        "widths",
                        "max_tokens",
                        "prompt_ids",
                        "design",
                        "control_rng",
                    )
                ):
                    p.error(
                        "Depth runs must share checkpoint, prompts, design, control RNG and token cap"
                    )
            ns = args.neurons or min(len(s.config["neurons"]) for s in stores)
            cs = args.controls or min(s.config["controls"] for s in stores)
            data = sorted(
                (depth_report(s, ns, cs) for s in stores), key=lambda row: row["layer"]
            )
        else:
            data = word_shift(stores[0])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", dir=args.out.parent, delete=False
        ) as f:
            json.dump(data, f, indent=2)
            scratch = Path(f.name)
        scratch.replace(args.out)


if __name__ == "__main__":
    main()
