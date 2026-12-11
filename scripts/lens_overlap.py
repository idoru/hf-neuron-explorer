"""Measure signed top-k token-ID overlap against a published Lyra or gne lens NPZ."""

import argparse
import json
from pathlib import Path

import numpy as np

from hf_neuron_explorer.design import question
from hf_neuron_explorer.engine import Engine
from hf_neuron_explorer.store import Store


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["lyra", "gne"])
    p.add_argument("db", type=Path)
    p.add_argument("index", type=Path)
    a = p.parse_args()
    store = Store(a.db)
    config = store.config
    store.close()
    engine = Engine.load(config["model"], config["revision"])
    layer = config["layer"]
    with np.load(a.index, allow_pickle=False) as ref:
        if a.backend == "gne":
            spec = json.loads(ref["config"].item())
            if ref["layer"].item() != layer:
                raise ValueError("Reference layer differs from run")
            contexts = [
                question(engine.tokenizer, c["user"])
                if c["kind"] == "chat"
                else engine.tokenizer(c["text"]).input_ids
                for c in spec["contexts"]
            ]
            median, dose = spec["rho"], spec["dose"]
        else:
            contexts, dose = engine.contexts, ref["dose"].item()
            median = engine.median_norm(layer, contexts)
        for n in config["neurons"]:
            if a.backend == "gne" and not ref["done"][n]:
                raise ValueError(f"gne has no measurement for N{n}")
            result = engine.lens(layer, n, contexts, median, dose)
            for name, key in (("positive", "up"), ("negative", "down")):
                expected = (
                    ref[key][layer, n] if a.backend == "lyra" else ref[key + "_ids"][n]
                )
                tokens = result[name]["tokens"]
                overlap = len({t["id"] for t in tokens} & set(expected))
                print(
                    json.dumps(
                        {
                            "neuron": n,
                            "sign": name,
                            "overlap": overlap,
                            "k": len(expected),
                            "median": median,
                            "hf_kl": result[name]["kl"],
                            "hf_top": [t["token"] for t in tokens[:5]],
                            "reference_top": [
                                engine.tokenizer.decode([int(i)]) for i in expected[:5]
                            ],
                        },
                        ensure_ascii=False,
                    )
                )


if __name__ == "__main__":
    main()
