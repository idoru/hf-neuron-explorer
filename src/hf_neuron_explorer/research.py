"""HTTP surfaces for saved evidence, experiments on text, and attention heads."""

import hashlib
import json
import sqlite3
import uuid
import zlib
from collections import OrderedDict
from contextlib import ExitStack, closing
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field

from .architecture import UnsupportedArchitecture
from .attention import HeadGeometry
from .explore import model_identity, same_checkpoint
from .inference import (
    Probe,
    capture,
    display_units,
    head_drive,
    head_pattern,
    input_ids,
    intervene,
    scaled_values,
)
from .profiles import profile_head


class Label(BaseModel):
    name: str = Field(max_length=160)


class Unit(BaseModel):
    layer: int = Field(ge=0)
    neuron: int = Field(ge=0)


class TextComparison(BaseModel):
    neurons: list[Unit] = Field(min_length=1, max_length=300)
    texts: list[str] = Field(min_length=1, max_length=24)
    chat: bool = False


class Experiment(Probe):
    token_ids: list[int] = Field(default_factory=list, max_length=32)
    targets: list[str] = Field(default_factory=list, max_length=32)
    k: int = Field(default=12, ge=1, le=100)
    max_tokens: int = Field(default=0, ge=0, le=256)
    layer: int | None = None
    neuron: int | None = None
    temperature: float = Field(default=0, ge=0, le=5, allow_inf_nan=False)
    min_p: float = Field(default=0, ge=0, le=1, allow_inf_nan=False)
    repetition_penalty: float = Field(default=1, gt=0, le=5, allow_inf_nan=False)
    seed: int = Field(default=0, ge=0, le=2147483647)


def evidence_router(
    runs,
    configs,
    engine,
    lock,
    median,
    validate,
    atlas,
    links,
    corpus_dir=None,
    state_parent=None,
    live_lenses=None,
    cone_reader=None,
):
    router = APIRouter(prefix="/api")
    primary = next(iter(configs.values()))
    signature = hashlib.sha256(
        json.dumps(model_identity(primary)).encode()
    ).hexdigest()[:20]
    state = (
        Path(state_parent or Path(next(iter(runs.values()))).parent)
        / ".hfne"
        / signature
    )
    state.mkdir(exist_ok=True, parents=True)
    corpus = (
        Path(corpus_dir)
        if corpus_dir
        else atlas.path / "finefineweb"
        if atlas
        else None
    )
    if corpus and (corpus / "manifest.json").is_file():
        identity = json.loads((corpus / "manifest.json").read_text())
        if not same_checkpoint(primary, identity):
            raise ValueError("Corpus index and checkpoint differ")
    with closing(sqlite3.connect(state / "annotations.db")) as db:
        db.execute(
            "create table if not exists names(layer integer, neuron integer, name text, primary key(layer,neuron))"
        )
        db.commit()
    captures = OrderedDict()

    def get_capture(key):
        try:
            return captures[key]
        except KeyError as ex:
            raise HTTPException(404, "Capture expired. Run the text again.") from ex

    @lru_cache(maxsize=1)
    def geometry():
        return HeadGeometry(engine())

    @lru_cache(maxsize=1)
    def act_scales():
        return atlas.activation_scales if atlas else None

    @lru_cache(maxsize=1)
    def attention_specs():
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(
            primary["model"], revision=primary["revision"]
        ).get_text_config()
        kinds = getattr(cfg, "layer_types", None) or ["full_attention"] * len(
            primary["widths"]
        )
        supported = cfg.model_type.startswith(("llama", "qwen", "gemma"))
        return (
            [
                {
                    "kind": "gated-delta" if k == "linear_attention" else "softmax",
                    "count": getattr(cfg, "linear_num_value_heads", 0)
                    if k == "linear_attention"
                    else cfg.num_attention_heads,
                }
                for k in kinds
            ]
            if supported
            else []
        )

    @router.get("/research")
    def catalogue():
        return {
            "embedding_layers": [
                i for i, p in list(runs.items()) if p.with_suffix(".umap.npz").is_file()
            ],
            "corpus_domains": len(list(corpus.glob("*/count"))) if corpus else 0,
            "attention": attention_specs(),
            "scaled_activations": act_scales() is not None,
        }

    @router.get("/names")
    def names():
        with closing(sqlite3.connect(state / "annotations.db")) as db:
            return {
                f"{l}/{n}": label
                for l, n, label in db.execute("select layer,neuron,name from names")
            }

    @router.put("/names/{layer}/{neuron}")
    def set_name(layer: int, neuron: int, body: Label):
        validate(layer, neuron)
        with closing(sqlite3.connect(state / "annotations.db")) as db, db:
            if body.name.strip():
                db.execute(
                    "insert or replace into names values(?,?,?)",
                    (layer, neuron, body.name.strip()),
                )
            else:
                db.execute(
                    "delete from names where layer=? and neuron=?", (layer, neuron)
                )
        return {"name": body.name.strip()}

    @router.get("/embeddings/{layer}")
    def embeddings(layer: int):
        if layer not in runs or not runs[layer].with_suffix(".umap.npz").exists():
            raise HTTPException(404, "Build rollout embeddings for this layer first")
        with (
            np.load(runs[layer].with_suffix(".umap.npz")) as m,
            closing(sqlite3.connect(runs[layer])) as db,
        ):
            if json.loads(str(m["config"])) != configs[layer]:
                raise HTTPException(409, "Embedding manifest differs from this sweep")
            rows = db.execute(
                "select rowid,kind,neuron,prompt,dose from rollouts order by rowid"
            ).fetchall()
            if not np.array_equal(m["row"], [row[0] for row in rows]):
                raise HTTPException(409, "Rollout IDs have changed")
            return {
                "xy": m["xy"].round(5).tolist(),
                "rows": rows,
                "encoder": str(m["encoder"]),
                "revision": str(m["revision"]),
            }

    @router.get("/rollout/{layer}/{row}")
    def rollout(layer: int, row: int):
        if layer not in runs:
            raise HTTPException(404, "Unswept layer")
        with closing(sqlite3.connect(runs[layer])) as db:
            db.row_factory = sqlite3.Row
            item = db.execute("select * from rollouts where rowid=?", (row,)).fetchone()
            if item is None:
                raise HTTPException(404, "Unknown rollout")
            return {**dict(item), "trace": json.loads(zlib.decompress(item["trace"]))}

    @router.get("/controls/{layer}")
    def controls(layer: int):
        if layer not in runs:
            return []
        with closing(sqlite3.connect(runs[layer])) as db:
            return [
                json.loads(r[0])
                for r in db.execute(
                    "select data from scores where kind='random' order by mass desc,neuron"
                )
            ]

    @router.get("/ranking/{layer}")
    def ranked(layer: int, kind: str = "neuron", limit: int = Query(25, ge=1, le=500)):
        if layer not in runs:
            return []
        if kind not in ("neuron", "random", "all"):
            raise HTTPException(422, "Choose neuron, random or all")
        with closing(sqlite3.connect(runs[layer])) as db:
            return [
                json.loads(r[0])
                for r in db.execute(
                    "select data from scores where (?='all' or kind=?) order by mass desc,kind,neuron limit ?",
                    (kind, kind, limit),
                )
            ]

    @router.get("/control/{layer}/{index}")
    def control(layer: int, index: int):
        if layer not in runs:
            raise HTTPException(404, "Unswept layer")
        with closing(sqlite3.connect(runs[layer])) as db:
            db.row_factory = sqlite3.Row
            return [
                dict(r)
                for r in db.execute(
                    "select rowid as id,kind,prompt,dose,text from rollouts where kind='baseline' or (kind='random' and neuron=?) order by prompt,dose",
                    (index,),
                )
            ]

    @router.post("/infer")
    def infer(req: Probe):
        with lock:
            e = engine()
            ids = input_ids(e, req)
            c = capture(e, ids, req.changes, median)
            key = uuid.uuid4().hex
            captures[key] = c
            while len(captures) > 4:
                captures.popitem(last=False)
        return {
            "capture": key,
            "tokens": c.tokens,
            "units": display_units(e.tokenizer, ids),
            "ids": c.ids,
            "heads": {l: slot["norm"].shape[1] for l, slot in c.heads.items()},
        }

    @router.post("/read/{layer}/{neuron}")
    def read(layer: int, neuron: int, req: Probe):
        validate(layer, neuron)
        with lock, torch.inference_mode(), ExitStack() as stack:
            e = engine()
            ids = input_ids(e, req)
            values = []

            def record(_module, args):
                values.extend(args[0][0, :, neuron].float().tolist())

            stack.callback(
                e.arch.layer(layer)
                .down_projection.register_forward_pre_hook(record)
                .remove
            )
            stack.enter_context(intervene(e, req.changes, median))
            e._forward(e.batch([ids]))
            return {
                "units": [
                    {
                        "text": t,
                        "values": values[start:end],
                        "peak": max(values[start:end], key=abs),
                    }
                    for t, start, end in display_units(e.tokenizer, ids)
                ]
            }

    @router.post("/compare")
    def compare_texts(req: TextComparison):
        by_layer = {}
        for unit in req.neurons:
            validate(unit.layer, unit.neuron)
            by_layer.setdefault(unit.layer, set()).add(unit.neuron)
        selected = {l: sorted(ns) for l, ns in by_layer.items()}
        prompts = [Probe(text=text, chat=req.chat) for text in req.texts]
        scales = act_scales()
        result = []
        with lock, torch.inference_mode(), ExitStack() as stack:
            e = engine()
            values = {}
            for l, ns in selected.items():

                def collect(_module, args, l=l, ns=ns):
                    values[l] = args[0][0, :, ns].float().cpu()

                stack.callback(
                    e.arch.layer(l)
                    .down_projection.register_forward_pre_hook(collect)
                    .remove
                )
            for prompt in prompts:
                ids = input_ids(e, prompt)
                e._forward(e.batch([ids]))
                words = [e.tokenizer.decode([token]) for token in ids]
                offset = int(len(ids) > 1)
                observations = []
                for l, ns in selected.items():
                    raw = values[l][offset:]
                    score = (
                        scaled_values(raw, scales[0][l, ns], scales[1][l, ns])
                        if scales
                        else raw
                    )
                    maxima, minima = raw.argmax(0).tolist(), raw.argmin(0).tolist()
                    peaks = score.abs().argmax(0).tolist()
                    for i, neuron in enumerate(ns):
                        row = {"layer": l, "neuron": neuron}
                        for name, t in (
                            ("max", maxima[i]),
                            ("min", minima[i]),
                            ("peak", peaks[i]),
                        ):
                            row[name] = {
                                "position": t + offset,
                                "token": words[t + offset],
                                "value": float(raw[t, i]),
                                "score": float(score[t, i]),
                            }
                        observations.append(row)
                result.append({"text": prompt.text, "neurons": observations})
        return {"scaled": bool(scales), "texts": result}

    @router.get("/infer/{key}")
    def view(
        key: str,
        position: int = -1,
        lo: int = 0,
        hi: int | None = None,
        sign: str = "both",
        minimum: float = 0,
        q: str = "",
        limit: int = Query(100, ge=1, le=1000),
    ):
        c = get_capture(key)
        hi = len(c.neurons) - 1 if hi is None else hi
        if not 0 <= lo <= hi < len(c.neurons) or not -1 <= position < len(c.ids):
            raise HTTPException(422, "Invalid token or layer interval")
        masks = None
        if q and atlas and "Logit" in atlas.indexes:
            matching = [
                i for i, w in enumerate(atlas.vocab) if q.casefold() in w.casefold()
            ]
            masks = {
                s: torch.from_numpy(np.isin(a[:, :, :6], matching).any(-1))
                for s, a in atlas.indexes["Logit"].items()
            }
        elif q:
            raise HTTPException(422, "A token filter requires a lens index")
        selected = c.active(
            None if position == -1 else position,
            lo,
            hi,
            sign,
            limit,
            act_scales(),
            masks,
            minimum,
        )
        heads = {}
        if position >= 0:
            for l, slot in c.heads.items():
                norm = slot["norm"]
                denom = norm[1:].max() if len(norm) > 1 else norm.max()
                heads[l] = (norm[position] / denom.clamp_min(1e-8)).tolist()
        return {"neurons": selected, "heads": heads, "scaled": act_scales() is not None}

    @router.get("/infer/{key}/colors")
    def colors(
        key: str,
        position: int = -1,
        sign: str = "both",
        lo: int = 0,
        hi: int | None = None,
        minimum: float = 0,
        q: str = "",
    ):
        c = get_capture(key)
        if not -1 <= position < len(c.ids):
            raise HTTPException(422, "Invalid token")
        if q and (not atlas or "Logit" not in atlas.indexes):
            raise HTTPException(422, "A token filter requires a logit lens index")
        colors = []
        match = (
            [i for i, t in enumerate(atlas.vocab) if q.casefold() in t.casefold()]
            if q and atlas
            else []
        )
        for i, values in enumerate(c.neurons):
            v, _, _ = c.signed(
                i, None if position < 0 else position, sign, act_scales()
            )
            valid = v.abs() >= minimum
            if sign != "both":
                valid &= v > 0 if sign == "positive" else v < 0
            if q and atlas:
                masks = [
                    torch.from_numpy(
                        np.isin(atlas.indexes["Logit"][s][i, :, :6], match).any(-1)
                    )
                    for s in ("up", "down")
                ]
                valid &= torch.where(v >= 0, *(mask[: len(v)] for mask in masks))
            if i < lo or (hi is not None and i > hi):
                valid.zero_()
            colors.append(v.masked_fill(~valid, 0).numpy().astype("<f4"))
        return Response(
            b"".join(x.tobytes() for x in colors), media_type="application/octet-stream"
        )

    @router.get("/infer/{key}/paths")
    def paths(
        key: str,
        position: int = 0,
        limit: int = Query(300, ge=1, le=1000),
        minimum: float = Query(1, ge=0),
    ):
        c = get_capture(key)
        if not 0 <= position < len(c.ids):
            raise HTTPException(422, "Unknown token")
        active = c.active(
            position,
            0,
            len(c.neurons) - 1,
            "both",
            limit,
            act_scales(),
            minimum=minimum,
        )
        nodes = {(r["layer"], r["neuron"]): r for r in active}
        edges = []
        for a in active:
            for b in links(a["layer"], a["neuron"])["down"]:
                k = (b["layer"], b["neuron"])
                if k in nodes:
                    edges.append(
                        {
                            "source": [a["layer"], a["neuron"]],
                            "target": k,
                            "z": b["z"],
                            "sign": b["sign"] * (1 if a["value"] > 0 else -1),
                            "hop": 1,
                        }
                    )
        return {"neurons": active, "edges": edges}

    @router.get("/infer/{key}/trace/{layer}/{neuron}")
    def trace(key: str, layer: int, neuron: int):
        validate(layer, neuron)
        c = get_capture(key)
        return {"tokens": c.tokens, "activation": c.neurons[layer][:, neuron].tolist()}

    @router.get("/infer/{key}/head/{layer}/{head}")
    def pattern(key: str, layer: int, head: int, grouped: bool = False):
        c = get_capture(key)
        validate(layer, 0)
        with lock:
            return head_pattern(engine(), c, layer, head, grouped)

    @router.get("/infer/{key}/drive/{layer}/{neuron}")
    def drive(key: str, layer: int, neuron: int, position: int):
        validate(layer, neuron)
        c = get_capture(key)
        if not 0 <= position < len(c.ids):
            raise HTTPException(422, "Unknown token")
        with lock:
            return head_drive(engine(), c, layer, neuron, position)

    @router.get("/head/{layer}/{head}/links")
    @lru_cache(maxsize=96)
    def head_links(layer: int, head: int):
        validate(layer, 0)
        with lock:
            return geometry().neurons(layer, head)

    @router.get("/head/{layer}/{head}/summary")
    @lru_cache(maxsize=96)
    def summary(layer: int, head: int):
        roles = head_links(layer, head)
        if not atlas:
            return {}
        pools = atlas.summarize(
            {
                role: {(r["layer"], r["neuron"]): (1, r["z"], 1) for r in rows}
                for role, rows in roles.items()
            }
        )
        return {role: pools.get(role + " +", []) for role in roles}

    @router.get("/head/{layer}/{head}/profile")
    @lru_cache(maxsize=128)
    def profile(layer: int, head: int):
        validate(layer, 0)
        with lock:
            return profile_head(engine(), layer, head)

    @router.get("/neuron/{layer}/{neuron}/heads")
    @lru_cache(maxsize=128)
    def neuron_heads(layer: int, neuron: int, all_heads: bool = False):
        validate(layer, neuron)
        with lock:
            return geometry().heads(layer, neuron, all_heads=all_heads)

    @router.post("/experiment")
    def experiment(req: Experiment):
        import torch.nn.functional as F

        with lock, torch.inference_mode():
            e = engine()
            ids = input_ids(e, req)

            def run(changes):
                if req.layer is not None:
                    validate(req.layer, req.neuron if req.neuron is not None else -1)
                    cap = capture(e, ids, changes, median, False)
                    lp = cap.logits
                    trace = cap.neurons[req.layer][:, req.neuron].tolist()
                else:
                    with intervene(e, changes, median):
                        lp = e._forward(e.batch([ids]))[0].log_softmax(-1).cpu()
                    trace = None
                seq = None
                if req.max_tokens:
                    with intervene(e, changes, median):
                        if req.temperature or req.repetition_penalty != 1:
                            seq = e.sample_text(
                                ids,
                                req.max_tokens,
                                req.temperature,
                                req.min_p,
                                req.repetition_penalty,
                                req.seed,
                            )
                        else:
                            seq = e.generate(0, [ids], None, req.max_tokens, 5)[0]
                return lp, trace, seq

            base, first, base_row = run([])
            lp, second, row = (
                run(req.changes) if req.changes else (base, first, base_row)
            )
            if any(i < 0 or i >= len(lp) for i in req.token_ids):
                raise HTTPException(422, "Unknown token ID")

            probability_change = lp.exp() - base.exp()
            k = min(req.k, len(lp))

            def top(value):
                return [
                    {
                        "id": i,
                        "token": e.tokenizer.decode([i]),
                        "base": base[i].item(),
                        "logprob": lp[i].item(),
                        "delta": (lp[i] - base[i]).item(),
                        "delta_probability": probability_change[i].item(),
                    }
                    for i in value
                ]

            targets = top(req.token_ids)
            for text in req.targets:
                if len(text) > 512:
                    raise HTTPException(422, "Target text exceeds 512 characters")
                encoded = e.tokenizer(text, add_special_tokens=False).input_ids
                if encoded:
                    targets.append(
                        top(encoded[:1])[0]
                        | {"text": text, "first_token_only": len(encoded) > 1}
                    )
            return {
                "tokens": [e.tokenizer.decode([i]) for i in ids],
                "base": top(base.topk(k).indices.tolist()),
                "changed": top(lp.topk(k).indices.tolist()),
                "raised": top(probability_change.topk(k).indices.tolist()),
                "lowered": top((-probability_change).topk(k).indices.tolist()),
                "targets": targets,
                "kl": F.kl_div(base, lp, log_target=True, reduction="sum").item(),
                "kl_baseline_to_intervention": F.kl_div(
                    lp, base, log_target=True, reduction="sum"
                ).item(),
                "baseline_trace": first,
                "trace": second,
                "baseline_rollout": base_row,
                "rollout": row,
            }

    @lru_cache(maxsize=200)
    def mmap(domain, field):
        return np.load(corpus / domain / (field + ".npy"), mmap_mode="r")

    @lru_cache(maxsize=8)
    def documents(domain):
        with np.load(corpus / (domain + ".npz")) as file:
            return file["starts"], file["tokens"], file["urls"]

    @router.get("/corpus/{layer}/{neuron}")
    def examples(
        layer: int,
        neuron: int,
        k: int = Query(8, ge=1, le=24),
        trace: bool = True,
        before: int = Query(24, ge=0, le=512),
        after: int = Query(8, ge=0, le=512),
    ):
        validate(layer, neuron)
        counts = sorted(corpus.glob("*/count")) if corpus else []
        if not counts:
            raise HTTPException(404, "No indexed corpus domains")
        ix = sum(primary["widths"][:layer]) + neuron
        results = []
        domain_counts = {p.parent.name: int(p.read_text()) for p in counts}
        total = sum(domain_counts.values())
        moments = sum(mmap(domain, "sums")[2:4, ix] for domain in domain_counts) / total
        bounds = []
        for side in range(2):
            matches = []
            profile = []
            for domain, count in domain_counts.items():
                best = mmap(domain, "best")[side, ix]
                pos = mmap(domain, "positions")[side, ix]
                matches.extend(
                    (float(v), domain, int(p))
                    for v, p in zip(best, pos, strict=True)
                    if p >= 0 and v > 0
                )
                profile.append(
                    (
                        domain,
                        float(mmap(domain, "sums")[side, ix]),
                        count,
                        float(best[0]),
                    )
                )
            rate = sum(v for _, v, _, _ in profile) / total
            bounds.append(max(ext for _, _, _, ext in profile) * (1 - 2 * side))
            domains = sorted(
                [
                    {
                        "domain": d,
                        "lift": v / n / rate if rate else 0,
                        "extreme": ext * (1 - 2 * side),
                    }
                    for d, v, n, ext in profile
                ],
                key=lambda r: -r["lift"],
            )
            items = []
            used = set()
            with lock, torch.inference_mode():
                e = engine()
                for val, name, p in sorted(matches, reverse=True):
                    starts, tokens, urls = documents(name)
                    j = int(starts.searchsorted(p, "right") - 1)
                    if (name, j) in used:
                        continue
                    used.add((name, j))
                    ids = tokens[starts[j] : starts[j + 1]].tolist()
                    url = str(urls[j])
                    center = p - int(starts[j])
                    low = max(0, center - before)
                    high = min(len(ids), center + after + 1)
                    values = []
                    if trace:

                        def read(_mod, args, values=values, low=low, high=high):
                            values.extend(args[0][0, low:high, neuron].float().tolist())

                        handle = e.arch.layer(
                            layer
                        ).down_projection.register_forward_pre_hook(read)
                        try:
                            e._forward(e.batch([ids]))
                        finally:
                            handle.remove()
                    items.append(
                        {
                            "domain": name,
                            "document": j,
                            "position": center,
                            "url": url,
                            "peak": val * (1 - 2 * side),
                            "center": center - low,
                            "tokens": [e.tokenizer.decode([i]) for i in ids[low:high]],
                            "activation": values,
                        }
                    )
                    if len(items) >= k:
                        break
            results.append({"examples": items, "domains": domains})
        return {
            "tokens": total,
            "domains": len(counts),
            "range": {
                "max": bounds[0],
                "min": bounds[1],
                "mean": float(moments[0]),
                "std": float(np.sqrt(max(0, moments[1] - moments[0] ** 2))),
            },
            "positive": results[0],
            "negative": results[1],
        }

    @router.get("/readouts/{layer}/{neuron}")
    def readouts(layer: int, neuron: int, trace: bool = False, with_heads: bool = True):
        from .readouts import blocks

        validate(layer, neuron)
        tokens = atlas.tokens(layer, neuron) if atlas else {}
        missing = {
            name
            for name in ("Logit", "Steer")
            if not any(tokens.get(name, {}).values())
        }
        if missing and live_lenses:
            with lock:
                data = live_lenses(layer, neuron)
            tokens.update({name: {} for name in missing})
            for pole, side in (("positive", "up"), ("negative", "down")):
                if "Logit" in missing:
                    tokens["Logit"][side] = [
                        [t["token"], t["score"]] for t in data["logit"][pole]
                    ]
                if "Steer" in missing:
                    tokens["Steer"][side] = [
                        [t["token"], t["score"]] for t in data[pole]["tokens"]
                    ]
        measured = (
            examples(layer, neuron, k=8, trace=trace, before=24, after=8)
            if corpus and any(corpus.glob("*/count"))
            else None
        )
        cone = cone_reader(layer, neuron, 5, 2, 15.0) if atlas and cone_reader else {}
        heads = {}
        if with_heads and attention_specs():
            try:
                heads = neuron_heads(layer, neuron, False)
            except UnsupportedArchitecture:
                pass
        return {
            "model": Path(primary["model"]).name,
            "layer": layer,
            "neuron": neuron,
            "revision": model_identity(primary)[1],
            "fields": blocks(tokens, measured, cone, heads),
        }

    return router, state, attention_specs
