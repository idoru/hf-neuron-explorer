"""Build a deterministic sentence-embedding UMAP keyed to actual SQLite rollout IDs."""

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ENCODER = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


def build(dbfile, encoder, revision):
    import umap

    with sqlite3.connect(f"{dbfile.resolve().as_uri()}?mode=ro", uri=True) as db:
        config = db.execute("select config from settings").fetchone()[0]
        rows = db.execute(
            "select rowid,substr(text,1,600) from rollouts order by rowid"
        ).fetchall()
    if len(rows) != json.loads(config)["jobs"]:
        raise ValueError("Finish the sweep before embedding the rollouts")
    texts = list(dict.fromkeys(text for _, text in rows))
    lookup = {text: i for i, text in enumerate(texts)}
    tokenizer = AutoTokenizer.from_pretrained(encoder, revision=revision)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(encoder, revision=revision).eval().to(device)
    vectors = []
    with torch.inference_mode():
        for off in range(0, len(texts), 128):
            batch = tokenizer(
                texts[off : off + 128],
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            ).to(device)
            cls = model(**batch).last_hidden_state[:, 0].float()
            vectors.append(torch.nn.functional.normalize(cls, dim=-1).cpu().numpy())
    del model
    embs = np.concatenate(vectors)[[lookup[text] for _, text in rows]]
    if len(rows) < 3:
        raise ValueError("UMAP needs at least three rollouts")
    xy = umap.UMAP(
        n_neighbors=min(15, len(rows) - 1),
        min_dist=0.08,
        metric="cosine",
        random_state=0,
        init="random" if len(rows) < 5 else "spectral",
    ).fit_transform(embs)
    xy = (xy - xy.min(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1e-12)
    target = dbfile.with_suffix(".umap.npz")
    import tempfile

    with tempfile.NamedTemporaryFile(
        dir=target.parent, suffix=".npz", delete=False
    ) as fp:
        np.savez_compressed(
            fp,
            row=[i for i, _ in rows],
            xy=xy.astype(np.float32),
            config=config,
            encoder=encoder,
            revision=revision or "",
        )
        Path(fp.name).replace(target)
    print(f"{target}: {len(rows)} rollouts, {len(texts)} distinct texts", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("databases", nargs="+", type=Path)
    p.add_argument("--encoder", default=ENCODER)
    p.add_argument("--revision", default=REVISION)
    args = p.parse_args()
    for db in args.databases:
        build(db, args.encoder, args.revision)


if __name__ == "__main__":
    main()
