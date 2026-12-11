"""Compare measured word-cluster rankings under two generation length caps."""

import argparse
import json
import zlib
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from hf_neuron_explorer.explore import same_checkpoint
from hf_neuron_explorer.store import Store


def ranks(values):
    """Average one-based descending ranks across ties."""
    _, inverse, counts = np.unique(-values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def shared_prefixes(short, long):
    """Count exact short-run token prefixes separately for neurons, controls and baselines."""
    query = "select kind,neuron,prompt,dose,trace from rollouts order by kind,neuron,prompt,dose"
    counts = {}
    for a, b in zip(short.db.execute(query), long.db.execute(query), strict=True):
        if a[:4] != b[:4]:
            raise ValueError("The two runs contain different prompt/dose conditions")
        head, full = (
            json.loads(zlib.decompress(row[4]))["token_ids"] for row in (a, b)
        )
        group = counts.setdefault(a[0], Counter())
        group["rollouts"] += 1
        group["exact_short_prefix"] += int(head == full[: len(head)])
    return counts


def compare(short, long, inspect):
    with closing(Store(short)) as a, closing(Store(long)) as b:
        first, second = a.config, b.config
        fields = (
            "layer",
            "neurons",
            "controls",
            "seed",
            "control_rng",
            "design",
            "prompt_ids",
            "median",
            "kernel_profile",
        )
        if not same_checkpoint(first, second) or any(
            first[f] != second[f] for f in fields
        ):
            raise ValueError(
                "Compare the same checkpoint, calibration, conditions, neurons and controls"
            )
        if first["max_tokens"] >= second["max_tokens"]:
            raise ValueError("Pass the shorter run first")
        ids = first["neurons"]
        arrays, leaders = [], []
        for store in (a, b):
            rows = store.ranked()
            lookup = {item["neuron"]: item["mass"] for item in rows}
            if set(lookup) != set(ids):
                raise ValueError("Finish ranking both experiments")
            arrays.append(ranks(np.asarray([lookup[n] for n in ids])))
            leaders.append([row["neuron"] for row in rows])
        prefixes = shared_prefixes(a, b)
    scores = (
        float(np.corrcoef(*arrays)[0, 1]) if all(np.ptp(it) for it in arrays) else None
    )
    return {
        "short_cap": first["max_tokens"],
        "long_cap": second["max_tokens"],
        "layer": first["layer"],
        "neurons": len(ids),
        "spearman": scores,
        "prefixes": prefixes,
        "top_overlap": {
            k: len(set(leaders[0][:k]) & set(leaders[1][:k]))
            for k in (1, 5, 10, 50, 100)
            if k <= len(ids)
        },
        "rank_of": {
            n: [float(x[ids.index(n)]) for x in arrays] for n in inspect if n in ids
        },
        "short_top_ten": leaders[0][:10],
        "long_top_ten": leaders[1][:10],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("short", type=Path)
    p.add_argument("long", type=Path)
    p.add_argument("--inspect", nargs="*", type=int, default=[])
    args = p.parse_args()
    print(json.dumps(compare(args.short, args.long, args.inspect), indent=2))
