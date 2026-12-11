"""Compare a completed HF run with a Lyra/gne JSONL sweep and its units.jsonl."""

import argparse
import json
import sqlite3
import statistics
import tempfile
import zlib
from pathlib import Path

import numpy as np


def ranks(values):
    costs = -np.asarray(values)
    ordered = np.sort(costs)
    return (
        ordered.searchsorted(costs, "left") + ordered.searchsorted(costs, "right") + 1
    ) / 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("units", type=Path)
    p.add_argument(
        "--attach",
        metavar="ENGINE",
        help="Attach paired reference texts and ranks to the local sweep for browsing",
    )
    a = p.parse_args()
    db = sqlite3.connect(a.db)
    cfg = json.loads(db.execute("select config from settings").fetchone()[0])
    meta = json.loads(a.reference.with_suffix(".meta.json").read_text())
    for field in ("layer", "prompt_ids", "max_tokens"):
        if cfg[field] != meta[field]:
            raise ValueError(f"Different {field} in the two experiments")
    if cfg["design"] != meta.get("pairs", meta["design"]):
        raise ValueError("Different prompt-dose designs")
    if not np.isclose(
        cfg["median"], meta.get("resid_norm_p50", meta.get("resid_p50")), atol=1e-6
    ):
        raise ValueError("Different calibration medians")
    hf = dict(db.execute("select neuron,mass from scores where kind='neuron'"))
    with a.units.open() as units:
        reference = {
            r["neuron"]: r["mass"]
            for r in map(json.loads, units)
            if r["kind"] == "neuron"
        }
    if not hf or hf.keys() != reference.keys():
        raise ValueError("Both experiments must contain rankings for the same neurons")
    ns = sorted(hf)
    left = ranks([hf[i] for i in ns])
    right = ranks([reference[i] for i in ns])
    rho = np.corrcoef(left, right)[0, 1] if np.ptp(left) and np.ptp(right) else None
    print("Spearman rho", rho)
    for k in np.argsort(left, kind="stable"):
        i = ns[k]
        print(
            f"N{i} HF {left[k]:g} ({hf[i]:.3f}) reference {right[k]:g} ({reference[i]:.3f})"
        )
    groups = {name: [] for name in ("baseline", "neuron", "random")}
    seen = set()
    generated = 0
    paired = []
    with a.reference.open() as f:
        for other in map(json.loads, f):
            group = other["kind"]
            n = -1 if group == "baseline" else other["neuron"]
            key = (group, n, other["prompt"], other["dose"])
            if key in seen:  # gne can save a baseline for each batch layout.
                continue
            seen.add(key)
            result = db.execute(
                "select trace from rollouts where kind=? and neuron=? and prompt=? and dose=?",
                key,
            ).fetchone()
            if result is None:
                raise ValueError(f"Missing HF rollout for {key}")
            row = json.loads(zlib.decompress(result[0]))
            ids, ids_ref = row["token_ids"], other["token_ids"]
            length = next(
                (i for i, (x, y) in enumerate(zip(ids, ids_ref)) if x != y),
                min(len(ids), len(ids_ref)),
            )
            difference = (
                abs(row["logprob"][0] - other["logprob"][0]) if length else None
            )
            groups[group].append((length, ids == ids_ref, difference))
            if a.attach:
                paired.append(
                    {
                        "kind": group,
                        "neuron": n,
                        "prompt": other["prompt"],
                        "dose": other["dose"],
                        "text": other["text"],
                        "length": len(ids_ref),
                        "finish": other["finish"],
                        "shared_prefix": length,
                        "identical": ids == ids_ref,
                    }
                )
            generated += len(ids)
    if len(seen) != cfg["jobs"]:
        raise ValueError("The reference sweep is incomplete")
    for group, measurements in groups.items():
        prefixes, exact, delta = zip(*measurements)
        differences = [d for d in delta if d is not None]
        print(
            group,
            "count",
            len(prefixes),
            "first token matches",
            len(differences),
            "exact ID sequences",
            sum(exact),
            "median shared prefix",
            statistics.median(prefixes),
            "mean |first logprob difference| on matches",
            statistics.mean(differences) if differences else None,
        )
    print("Generated tokens", generated, "cap", cfg["max_tokens"])
    if a.attach:
        out = a.db.with_suffix(".comparison.json")
        data = {
            "config": cfg,
            "engine": a.attach,
            "rho": rho,
            "rank": {
                n: {
                    "hf_rank": float(l),
                    "reference_rank": float(r),
                    "hf_mass": hf[n],
                    "reference_mass": reference[n],
                }
                for n, l, r in zip(ns, left, right, strict=True)
            },
            "rows": paired,
        }
        with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False)
            scratch = Path(f.name)
        scratch.replace(out)
    db.close()


if __name__ == "__main__":
    main()
