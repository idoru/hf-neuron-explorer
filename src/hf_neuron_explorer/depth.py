"""Run matched random-subset layer sweeps while keeping one checkpoint resident."""

import argparse
import random
from pathlib import Path

from .cli import positive
from .engine import Engine
from .sweep import neurons, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--layers", default="all")
    p.add_argument("--neurons", type=positive, default=384)
    p.add_argument("--controls", type=positive, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", type=positive, default=256)
    p.add_argument("--top-k", type=positive, default=5)
    p.add_argument("--batch-size", type=positive, default=128)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    engine = Engine.load(args.model, args.revision)
    for layer in neurons(args.layers, len(engine.arch.layers)):
        width = engine.arch.layer(layer).width
        rng = random.Random(f"{args.seed}/{layer}")
        selected = sorted(rng.sample(range(width), min(args.neurons, width)))
        opts = vars(args) | {
            "layer": layer,
            "neurons": ",".join(map(str, selected)),
            "control_rng": "lyra",
            "median": None,
            "corpus": None,
            "out": args.out_dir / f"L{layer:02}.db",
        }
        print(f"Layer {layer} · {len(selected)} sampled neurons", flush=True)
        run(argparse.Namespace(**opts), engine)


if __name__ == "__main__":
    main()
