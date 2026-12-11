import asyncio
import json
import math
from contextlib import ExitStack, closing
from functools import lru_cache
from pathlib import Path
from threading import Event, Lock
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .architecture import UnsupportedArchitecture
from .design import dialogue
from .explore import (
    REFERENCE_REVISION,
    PublishedAtlas,
    activation_search,
    connection_web,
    direct_links,
    model_identity,
    same_checkpoint,
    write_layout,
)
from .store import Store


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8192)


class Chat(BaseModel):
    layer: int
    neuron: int
    dose: float = Field(gt=0, le=5, allow_inf_nan=False)
    mode: Literal["add", "scale"] = "add"
    histories: Annotated[list[list[Message]], Field(min_length=3, max_length=3)]
    max_tokens: int = Field(default=96, ge=1, le=1024)


class ActivationQuery(BaseModel):
    text: str = Field(min_length=1, max_length=8192)
    layer: int | None = None
    chat: bool = False
    limit: int = Field(default=300, ge=1, le=1000)


def create_app(
    path: Path,
    extra_runs=(),
    atlas_path=None,
    corpus_dir=None,
    port=8791,
    depth_dir=None,
    transport_dir=None,
    geometry_dir=None,
    *,
    runtime=None,
    studies=None,
    study_path="",
    depth_study_path="/studies/matched-depth",
    state_parent=None,
):
    from .engine import Engine, normalized_push

    app = FastAPI()

    @app.get("/reports/{report}")
    def report_file(report: Literal["verification.md", "parity.md"]):
        filename = {"verification.md": "VERIFICATION.md", "parity.md": "PARITY.md"}[
            report
        ]
        source = Path(__file__).with_name("data") / filename
        if not source.is_file():  # Editable installation uses the repository's report.
            source = Path(__file__).resolve().parents[2] / filename
        return FileResponse(source, media_type="text/markdown", filename=filename)

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if (
            request.method not in ("GET", "HEAD", "OPTIONS")
            and origin
            and urlsplit(origin).netloc != request.headers.get("host")
        ):
            return JSONResponse(
                {"detail": "Cross-origin writes are disabled"}, status_code=403
            )
        return await call_next(request)

    @app.exception_handler(UnsupportedArchitecture)
    @app.exception_handler(ValueError)
    @app.exception_handler(IndexError)
    async def invalid_analysis(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    runs = {}
    configs = {}
    for source in [path, *extra_runs]:
        store = Store(source)
        try:
            cfg = store.config
        finally:
            store.close()
        if cfg is None:
            raise ValueError(f"No experiment settings in {source}")
        if not configs:
            config = cfg
        elif not same_checkpoint(cfg, config):
            raise ValueError("All runs must share a checkpoint and layer widths")
        if cfg["layer"] in runs:
            raise ValueError("Select a single sweep per layer")
        runs[cfg["layer"]] = source
        configs[cfg["layer"]] = cfg
    primary_atlas_path = atlas_path or geometry_dir
    atlas = PublishedAtlas(primary_atlas_path, config) if primary_atlas_path else None
    geometry_atlas = None
    if geometry_dir:
        geometry_atlas = (
            atlas
            if Path(geometry_dir) == atlas.path
            else PublishedAtlas(geometry_dir, config)
        )

    def geometry_index(name):
        return next(
            (
                source
                for source in (geometry_atlas, atlas)
                if source and (source.path / name).is_file()
            ),
            None,
        )

    link_index = geometry_index("connections.npz")
    layout_index = geometry_index("layout_writes.npz")
    if geometry_atlas and not any(
        (geometry_atlas.path / name).is_file()
        for name in ("connections.npz", "layout_writes.npz", "layout_reads.npz")
    ):
        raise ValueError(
            "The geometry directory has no saved connections or neuron layouts"
        )
    if transport_dir is None and atlas and (atlas.path / "rjpp/lenses/r.pt").is_file():
        transport_dir = atlas.path / "rjpp"
    if transport_dir:
        if model_identity(config)[1] != REFERENCE_REVISION:
            raise ValueError(
                "The R/J++ release requires the pinned Qwen3.5-4B checkpoint"
            )
        for file in ("lenses/r.pt", "lenses/jpp.pt", "excluded_token_ids.json"):
            if not (Path(transport_dir) / file).is_file():
                raise FileNotFoundError(Path(transport_dir) / file)
    lock = runtime[0] if runtime else Lock()
    seen_files = set(runs.values())
    discovery = Lock()

    def discover():
        if depth_dir is None:
            return
        with discovery:
            for source in sorted(Path(depth_dir).glob("L*.db")):
                if source in seen_files:
                    continue
                with closing(Store(source)) as saved:
                    if not saved.db.execute(
                        "select 1 from sqlite_master where name='settings'"
                    ).fetchone():
                        continue
                    cfg = saved.config
                    if not cfg:
                        continue
                    if not same_checkpoint(cfg, config):
                        raise ValueError(f"Incompatible checkpoint in {source}")
                    if cfg["layer"] not in runs:
                        actual = saved.db.execute(
                            "select count(*) from scores"
                        ).fetchone()[0]
                        if actual != len(cfg["neurons"]) + cfg["controls"]:
                            continue
                        configs[cfg["layer"]] = cfg
                        runs[cfg["layer"]] = source
                    seen_files.add(source)

    discover()

    @app.get("/api/layers")
    def coverage():
        discover()
        return sorted(runs)

    @lru_cache(maxsize=1)
    def engine():
        return (
            runtime[1]()
            if runtime
            else Engine.load(config["model"], config["revision"])
        )

    @app.get("/api/studies")
    def study_list():
        return studies() if studies else []

    @lru_cache(maxsize=256)
    def survey_row(source, stamp, coherence):
        from .reports import depth_report, depth_scores

        with closing(Store(source)) as saved:
            if not saved.db.execute(
                "select 1 from sqlite_master where name='scores'"
            ).fetchone():
                return None
            cfg = saved.config
            if not cfg or not same_checkpoint(cfg, config):
                return None
            if (
                saved.db.execute("select count(*) from scores").fetchone()[0]
                != len(cfg["neurons"]) + cfg["controls"]
            ):
                return None
            if coherence:
                return depth_report(saved, len(cfg["neurons"]), cfg["controls"])
            scores = [
                json.loads(r[0])
                for r in saved.db.execute(
                    "select data from scores order by mass desc,neuron"
                )
            ]
            return depth_scores(cfg, scores)

    @app.get("/api/depth")
    def depth_summary(coherence: bool = False):
        rows = []
        if depth_dir:
            for file in sorted(Path(depth_dir).glob("L*.db")):
                wal = Path(str(file) + "-wal")
                try:
                    modified = max(file.stat().st_mtime_ns, wal.stat().st_mtime_ns)
                except FileNotFoundError:
                    modified = file.stat().st_mtime_ns
                row = survey_row(file, modified, coherence)
                if row is not None:
                    rows.append(row)
        return rows

    @lru_cache(maxsize=64)
    def lens_median(layer):
        e = engine()
        return e.median_norm(layer, e.contexts)

    @lru_cache(maxsize=512)
    def lenses(layer, neuron):
        return engine().lens(layer, neuron, median=lens_median(layer))

    def validate(layer, neuron):
        if (
            not 0 <= layer < len(config["widths"])
            or not 0 <= neuron < config["widths"][layer]
        ):
            raise HTTPException(404, "Unknown layer or neuron")

    def read_run(layer):
        s = Store(runs[layer])
        try:
            s.db.execute("begin")
            data = {
                "config": configs[layer],
                "ranking": s.ranked(),
                "completed": s.db.execute("select count(*) from rollouts").fetchone()[
                    0
                ],
            }
            if not data["ranking"]:
                data["saved_conditions"] = [
                    {"neuron": n, "conditions": count}
                    for n, count in s.db.execute(
                        "select neuron,count(*) from rollouts where kind='neuron' group by neuron order by neuron"
                    )
                ]
            return data
        finally:
            s.close()

    @app.get("/api/run")
    def run():
        discover()
        primary = config["layer"]
        return {
            **read_run(primary),
            "layers": {l: read_run(l) for l in list(runs) if l != primary},
            "published_atlas": bool(atlas and atlas.indexes),
            "indexed_layout": bool(layout_index),
            "read_layout": bool(geometry_index("layout_reads.npz")),
            "write_layout_source": (
                "Local PCA / UMAP" if layout_index.local else "Lyra published UMAP"
            )
            if layout_index
            else "Live HF write PCA",
            "depth_discovery": depth_dir is not None,
            "depth_study_path": depth_study_path,
            "study_path": study_path or "/",
            "studies": study_list(),
            "live_transports": bool(transport_dir),
            "atlas_label": "local index"
            if atlas and atlas.local
            else "published index",
            "available_lenses": list(atlas.indexes) if atlas else [],
        }

    @lru_cache(maxsize=16)
    def reference_study(path, modified, layer):
        comparison = json.loads(path.read_text())
        if comparison.pop("config") != configs[layer]:
            raise ValueError("Reference comparison belongs to another sweep")
        rows = comparison.pop("rows")
        return comparison, {
            (r["kind"], r["neuron"], r["prompt"], r["dose"]): r for r in rows
        }

    @app.get("/api/neuron/{layer}/{neuron}")
    def detail(layer: int, neuron: int):
        validate(layer, neuron)
        if layer not in runs:
            return {"rollouts": []}
        s = Store(runs[layer])
        try:
            rollouts = s.detail(neuron)
            out = {"rollouts": rollouts}
            path = runs[layer].with_suffix(".comparison.json")
            if path.is_file():
                meta, paired = reference_study(path, path.stat().st_mtime_ns, layer)
                for row in rollouts:
                    n = -1 if row["kind"] == "baseline" else neuron
                    row["reference"] = paired[
                        (row["kind"], n, row["prompt"], row["dose"])
                    ]
                out["comparison"] = {
                    "engine": meta["engine"],
                    "rho": meta["rho"],
                    "rank": meta["rank"].get(str(neuron)),
                }
            return out
        finally:
            s.close()

    @app.get("/api/lens/{layer}/{neuron}")
    def lens(layer: int, neuron: int):
        validate(layer, neuron)
        with lock:
            return lenses(layer, neuron)

    @lru_cache(maxsize=2)
    def transport_maps(kind):
        import torch

        return torch.load(
            Path(transport_dir) / "lenses" / (kind + ".pt"),
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )["parameters"]["jacobians"]

    @lru_cache(maxsize=256)
    def project_transport(layer, neuron, k, filtered):
        from .transports import indexed

        e = engine()
        excluded = (
            json.loads((Path(transport_dir) / "excluded_token_ids.json").read_text())
            if filtered
            else []
        )
        out = {}
        for kind in ("r", "jpp"):
            maps = transport_maps(kind)
            matrix = maps[layer] if layer < len(config["widths"]) - 1 else None
            data = indexed(
                e, layer, [neuron], kind, matrix, excluded, k, 1, with_scores=True
            )
            out[kind] = {
                side: [
                    {
                        "id": int(tid),
                        "token": e.tokenizer.decode([int(tid)]),
                        "score": float(score),
                    }
                    for tid, score in zip(
                        data[side][0], data[side + "_scores"][0], strict=True
                    )
                ]
                for side in ("up", "down")
            }
        return out

    @app.get("/api/transport/{layer}/{neuron}")
    def transport(
        layer: int, neuron: int, k: int = Query(12, ge=1, le=100), filtered: bool = True
    ):
        validate(layer, neuron)
        if not transport_dir:
            raise HTTPException(404, "No live transport release configured")
        with lock:
            return project_transport(layer, neuron, k, filtered)

    @lru_cache(maxsize=512)
    def links(layer, neuron):
        if link_index:
            return link_index.links(layer, neuron)
        try:
            with lock:
                return direct_links(engine().arch, layer, neuron)
        except UnsupportedArchitecture as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/connections/{layer}/{neuron}")
    def connections(
        layer: int,
        neuron: int,
        hops: int = Query(1, ge=1, le=3),
        fanout: int = Query(3, ge=1, le=4),
    ):
        validate(layer, neuron)
        return {
            **links(layer, neuron),
            "edges": connection_web(links, layer, neuron, hops, fanout),
            "source": (
                "Locally computed HF weight index"
                if link_index.local
                else "Lyra published weight index"
            )
            if link_index
            else "HF checkpoint weights",
        }

    @lru_cache(maxsize=1)
    def layout_bytes():
        if layout_index:
            return layout_index.layout().tobytes()
        with lock:
            return write_layout(engine().arch).tobytes()

    @app.get("/api/layout/writes")
    def layout():
        return Response(content=layout_bytes(), media_type="application/octet-stream")

    @app.get("/api/layout/reads")
    def read_layout():
        index = geometry_index("layout_reads.npz")
        if not index:
            raise HTTPException(
                404, "Build the input-weight layout with hfne-atlas --geometry reads"
            )
        return Response(
            content=index.layout("reads").tobytes(),
            media_type="application/octet-stream",
        )

    @app.get("/api/published/{layer}/{neuron}")
    def published(layer: int, neuron: int):
        validate(layer, neuron)
        if not atlas:
            raise HTTPException(404, "No published lens atlas for this model")
        return atlas.tokens(layer, neuron)

    @app.get("/api/cone/{layer}/{neuron}")
    def cone(
        layer: int,
        neuron: int,
        first: int = Query(5, ge=1, le=24),
        k: int = Query(2, ge=1, le=8),
        zmin: float = Query(15, ge=0, le=100),
    ):
        validate(layer, neuron)
        if atlas:
            return atlas.extended_cone(layer, neuron, first, k, zmin, links=links)
        from collections import deque

        edges = []
        for side in ("up", "down"):
            queue = deque([(layer, neuron, 1)])
            seen = {(layer, neuron)}
            while queue and len(edges) < 20000:
                l, n, hop = queue.popleft()
                for link in links(l, n)[side][: (first if hop == 1 else k)]:
                    if hop > 1 and link["z"] < zmin:
                        break
                    peer = (link["layer"], link["neuron"])
                    a, b = ((l, n), peer) if side == "down" else (peer, (l, n))
                    edges.append(
                        {
                            "source": a,
                            "target": b,
                            "sign": link["sign"],
                            "z": link["z"],
                            "hop": hop,
                        }
                    )
                    if peer not in seen:
                        seen.add(peer)
                        queue.append((*peer, hop + 1))
        return {"edges": edges, "summary": {}}

    @app.get("/api/search")
    def search(
        q: str = Query(min_length=1, max_length=80),
        lens: Literal["All", "Steer", "Logit", "R", "S", "J++"] = "Steer",
        side: Literal["both", "up", "down"] = "up",
        layer: int | None = None,
    ):
        if not atlas:
            raise HTTPException(404, "No published lens index for this model")
        if layer is not None:
            validate(layer, 0)
        return atlas.search(q, lens, side, layer)

    @app.post("/api/activations")
    def activations(req: ActivationQuery):
        if req.layer is not None:
            validate(req.layer, 0)
        with lock:
            try:
                return activation_search(
                    engine(),
                    req.text,
                    req.layer,
                    limit=req.limit,
                    scales=atlas.activation_scales if atlas else None,
                    chat=req.chat,
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

    def run_chat(req: Chat, progress=None, cancel=None):
        validate(req.layer, req.neuron)
        for history in req.histories:
            if (
                not history
                or len(history) > 63
                or history[-1].role != "user"
                or any(
                    m.role != ("assistant" if i % 2 else "user")
                    for i, m in enumerate(history)
                )
            ):
                raise HTTPException(
                    422,
                    "Expected alternating user/assistant turns ending with a user prompt",
                )
        with lock:
            e = engine()
            direction = e.arch.layer(req.layer).direction(req.neuron)
            median = (
                configs[req.layer]["median"]
                if req.layer in configs
                else lens_median(req.layer)
            )
            pushes = normalized_push(
                direction.expand(3, -1), [-req.dose, 0, req.dose], median
            )
            ids = [
                dialogue(e.tokenizer, [m.model_dump() for m in h])
                for h in req.histories
            ]
            limit = getattr(
                e.model.config.get_text_config(), "max_position_embeddings", math.inf
            )
            if max(map(len, ids)) + req.max_tokens > limit:
                raise HTTPException(
                    422, "Conversation exceeds this model's context length"
                )
            with ExitStack() as stack:
                if req.mode == "scale":

                    def multiply(_mod, args):
                        x = args[0].clone()
                        factor = x.new_tensor([-req.dose, 1.0, req.dose])
                        x[..., req.neuron] *= factor[:, None]
                        return (x, *args[1:])

                    handle = e.arch.layer(
                        req.layer
                    ).down_projection.register_forward_pre_hook(multiply)
                    stack.callback(handle.remove)
                    pushes = None
                generated = [[], [], []]

                def update(tokens):
                    for series, t in zip(generated, tokens, strict=True):
                        series.append(t)
                    progress(
                        {
                            "replies": e.tokenizer.batch_decode(
                                generated, skip_special_tokens=True
                            )
                        }
                    )

                texts = e.generate(
                    req.layer,
                    ids,
                    pushes,
                    req.max_tokens,
                    top_k=1,
                    on_tokens=update if progress else None,
                    cancel=cancel,
                )
        return {"replies": [r["text"] for r in texts], "median": median}

    @app.post("/api/chat")
    def chat(req: Chat):
        return run_chat(req)

    @app.post("/api/chat/stream")
    async def stream_chat(req: Chat):
        queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        cancel = Event()

        def write(event):
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def produce():
            try:
                write({**run_chat(req, write, cancel), "done": True})
            except Exception as exc:  # noqa: BLE001 - finish the client stream on any backend exception
                write({"error": str(exc), "done": True})

        async def events():
            task = asyncio.create_task(asyncio.to_thread(produce))
            try:
                while True:
                    ev = await queue.get()
                    yield json.dumps(ev) + "\n"
                    if ev.get("done"):
                        break
            finally:
                cancel.set()
                await task

        return StreamingResponse(events(), media_type="application/x-ndjson")

    from .agent import agent_router
    from .recipes import recipe_router
    from .research import evidence_router

    extra, state, attention_specs = evidence_router(
        runs,
        configs,
        engine,
        lock,
        lambda i: configs[i]["median"] if i in configs else lens_median(i),
        validate,
        atlas,
        links,
        corpus_dir,
        state_parent,
        live_lenses=lenses,
        cone_reader=cone,
    )
    app.include_router(extra)
    app.include_router(recipe_router(validate))
    app.include_router(
        agent_router(state, configs, validate, attention_specs, port, study_path)
    )
    app.mount(
        "/",
        StaticFiles(directory=Path(__file__).with_name("static"), html=True),
        name="explorer",
    )
    return app
