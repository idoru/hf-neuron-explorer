"""Verify saved rollouts, their embedding row IDs, or completed FineFineWeb domains."""

import argparse
import json
import sqlite3
import zlib
from contextlib import closing
from pathlib import Path

import numpy as np


def check_rollouts(path, with_embeddings):
    generated = 0
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        cfg = json.loads(db.execute("select config from settings").fetchone()[0])
        expected = {
            (kind, n, prompt, dose)
            for kind, indices in (
                ("neuron", cfg["neurons"]),
                ("random", range(cfg["controls"])),
            )
            for n in indices
            for prompt, dose in cfg["design"]
        }
        expected.update(("baseline", -1, p, 0) for p in cfg["prompt_ids"])
        rows = []
        for row_id, kind, neuron, prompt, dose, blob in db.execute(
            "select rowid,kind,neuron,prompt,dose,trace from rollouts order by rowid"
        ):
            expected.remove((kind, neuron, prompt, dose))
            tr = json.loads(zlib.decompress(blob))
            length = len(tr["token_ids"])
            assert 0 < length <= cfg["max_tokens"]
            assert tr["finish"] == "stop" or (
                tr["finish"] == "length" and length == cfg["max_tokens"]
            )
            assert (
                len(tr["logprob"]) == len(tr["top_ids"]) == len(tr["top_lps"]) == length
            )
            assert all(
                len(ids) == len(values) == cfg["top_k"]
                for ids, values in zip(tr["top_ids"], tr["top_lps"], strict=True)
            )
            generated += length
            rows.append(row_id)
        assert not expected and len(rows) == cfg["jobs"]
        assert dict(db.execute("select kind,count(*) from scores group by kind")) == {
            "neuron": len(cfg["neurons"]),
            "random": cfg["controls"],
        }
    if with_embeddings:
        with np.load(path.with_suffix(".umap.npz")) as emb:
            assert json.loads(str(emb["config"])) == cfg and np.array_equal(
                emb["row"], rows
            )
            xy = emb["xy"]
            assert xy.shape == (len(rows), 2) and np.isfinite(xy).all()
            assert xy.min() >= 0 and xy.max() <= 1
    return {
        "layer": cfg["layer"],
        "neurons": len(cfg["neurons"]),
        "controls": cfg["controls"],
        "rollouts": len(rows),
        "tokens": generated,
        "cap": cfg["max_tokens"],
    }


def check_corpus(root):
    manifest = json.loads((root / "manifest.json").read_text())
    width, k = sum(manifest["widths"]), manifest["k"]
    sampled = documents = noninitial = 0
    rng = np.random.default_rng(0)
    for name in manifest["shards"]:
        domain = root / name
        with np.load(root / (name + ".npz")) as sample:
            starts = sample["starts"]
            tokens = len(sample["tokens"])
            count_docs = len(sample["urls"])
        assert len(starts) == count_docs + 1 and starts[0] == 0 and starts[-1] == tokens
        assert ((np.diff(starts) >= 32) & (np.diff(starts) <= 512)).all()
        seen = int((domain / "count").read_text())
        assert seen == tokens - count_docs
        extrema, positions, sums = (
            np.load(domain / (f + ".npy"), mmap_mode="r")
            for f in ("best", "positions", "sums")
        )
        assert extrema.shape == positions.shape == (2, width, k)
        assert sums.shape == (4, width)
        assert np.isfinite(sums).all()
        np.testing.assert_allclose(sums[0] - sums[1], sums[2], atol=0.02, rtol=2e-5)
        # Check both signs in every layer, including edge neurons and random interior columns.
        indices = []
        offset = 0
        for layer_width in manifest["widths"]:
            indices.extend(
                (
                    offset,
                    offset + layer_width - 1,
                    offset + int(rng.integers(layer_width)),
                )
            )
            offset += layer_width
        peaks, pos = extrema[:, indices], positions[:, indices]
        assert (
            np.isfinite(peaks).all()
            and (np.diff(peaks.astype(np.float32), axis=-1) <= 0).all()
        )
        assert ((pos >= 0) & (pos < tokens)).all() and not np.isin(pos, starts).any()
        assert (np.diff(np.sort(pos, axis=-1), axis=-1) > 0).all()
        sampled += tokens
        documents += count_docs
        noninitial += seen
    return {
        "domains": len(manifest["shards"]),
        "documents": documents,
        "sampled_tokens": sampled,
        "indexed_noninitial_tokens": noninitial,
        "neurons_per_domain": width,
        "extrema_per_sign": k,
        "revision": manifest["dataset_revision"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--embeddings", action="store_true")
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    if not args.runs and not args.corpus:
        parser.error("Select at least one run or corpus")
    result = {str(p): check_rollouts(p.resolve(), args.embeddings) for p in args.runs}
    if args.corpus:
        result["corpus"] = check_corpus(args.corpus)
    print(json.dumps(result, indent=2))
