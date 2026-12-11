"""Assemble portable, checkpoint-checked layer lens exports into a searchable atlas."""

import argparse
import json
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
from transformers import AutoConfig, AutoTokenizer

from .explore import PublishedAtlas, model_identity
from .store import Store


def assemble(cfg, files, out):
    model, revision = model_identity(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    widths = cfg["widths"]
    config = AutoConfig.from_pretrained(
        cfg["model"], revision=cfg["revision"]
    ).get_text_config()
    token_ids = set(tokenizer.get_vocab().values())
    size = max(config.vocab_size, max(token_ids) + 1)
    # Some checkpoints pad the output head past the last tokenizer ID. Keep
    # those indices representable even though no text can be assigned to them.
    vocab = [tokenizer.decode([i]) if i in token_ids else "" for i in range(size)]
    indexes = {}
    for file in files:
        with np.load(file, allow_pickle=False) as d:
            src, rev = model_identity(
                {"model": str(d["model"]), "revision": str(d["revision"]) or None}
            )
            if rev != revision or (not revision and src != model):
                raise ValueError(f"{file} belongs to another checkpoint")
            layer = int(d["layer"])
            ids = d["neurons"]
            if (
                not 0 <= layer < len(widths)
                or len(set(ids.tolist())) != len(ids)
                or np.any((ids < 0) | (ids >= widths[layer]))
            ):
                raise ValueError(f"Invalid neurons in {file}")
            groups = (
                {str(d["kind"]): ""} if "kind" in d else {"steer": "", "lens": "logit_"}
            )
            for name, prefix in groups.items():
                if name not in ("steer", "lens", "r", "s", "jpp"):
                    raise ValueError(f"Unknown exported lens {name}")
                for side in ("up", "down"):
                    tokens = d[prefix + side]
                    if (
                        tokens.ndim != 2
                        or len(tokens) != len(ids)
                        or not np.issubdtype(tokens.dtype, np.integer)
                        or np.any((tokens < 0) | (tokens >= len(vocab)))
                    ):
                        raise ValueError(f"Invalid token IDs in {file}")
                    shape = (len(widths), max(widths), tokens.shape[1])
                    if (name, side) not in indexes:
                        indexes[name, side] = np.full(shape, -1, dtype=np.int32)
                    arr = indexes[name, side]
                    if arr.shape != shape:
                        raise ValueError(f"Top-k differs within {name}")
                    old = arr[layer, ids]
                    if np.any((old >= 0) & (tokens != old)):
                        raise ValueError(f"Conflicting {name} measurements in {file}")
                    arr[layer, ids] = tokens
    if ("steer", "up") not in indexes:
        raise ValueError("Include a steer-index export for this checkpoint")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        target = Path(scratch) / "atlas"
        target.mkdir()
        for name in {key[0] for key in indexes}:
            np.savez_compressed(
                target / f"{name}_index.npz",
                up=indexes[name, "up"],
                down=indexes[name, "down"],
            )
        (target / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
        (target / "atlas.json").write_text(
            json.dumps(
                {
                    "model": model,
                    "revision": revision,
                    "widths": widths,
                    "files": [str(f) for f in files],
                }
            )
        )
        target.rename(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db", type=Path)
    p.add_argument("indexes", nargs="*", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--geometry",
        choices=("both", "connections", "writes"),
        help="Build checkpoint geometry when assembling or updating a local atlas",
    )
    args = p.parse_args()
    with closing(Store(args.db)) as store:
        cfg = store.config
    if args.indexes:
        assemble(cfg, args.indexes, args.out)
    elif not args.geometry:
        p.error("Provide lens indexes or select --geometry")
    if args.geometry:
        from .engine import Engine
        from .geometry import build_geometry

        if args.out.exists():
            if not (args.out / "atlas.json").is_file():
                p.error("Choose a new directory or an existing local atlas")
            PublishedAtlas(args.out, cfg)
        engine = Engine.load(cfg["model"], cfg["revision"])
        if args.out.exists():
            build_geometry(engine, args.out, args.geometry)
        else:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
                target = Path(scratch) / "atlas"
                target.mkdir()
                build_geometry(engine, target, args.geometry)
                model, revision = model_identity(cfg)
                (target / "atlas.json").write_text(
                    json.dumps(
                        {"model": model, "revision": revision, "widths": cfg["widths"]}
                    )
                )
                target.rename(args.out)


if __name__ == "__main__":
    main()
