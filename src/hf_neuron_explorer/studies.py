"""Serve multiple saved experiments at stable URLs with a single resident model."""

import asyncio
import re
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from threading import Lock

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .engine import Engine
from .explore import same_checkpoint
from .server import create_app
from .store import Store


def study_arg(value):
    name, sep, filename = value.partition("=")
    if not sep or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or not filename:
        raise ValueError("A study uses a lowercase-name=path.db")
    return name, Path(filename)


def survey_app(
    primary,
    extra_runs=(),
    atlas_path=None,
    corpus_dir=None,
    port=8791,
    depth_dir=None,
    transport_dir=None,
    geometry_dir=None,
    *,
    variants=(),
):
    settings = (atlas_path, corpus_dir, port, depth_dir, transport_dir, geometry_dir)
    if not variants and not depth_dir:
        return create_app(primary, extra_runs, *settings)
    files = {"/": Path(primary)}
    for name, path in variants:
        url = f"/studies/{name}"
        if url in files:
            raise ValueError(f"Duplicate study name {name}")
        files[url] = Path(path)
    with closing(Store(primary)) as db:
        main = db.config
    if not main:
        raise ValueError(f"Missing settings in {primary}")
    depth_path = "/studies/matched-depth"
    if depth_dir:
        preferred = Path(depth_dir) / f"L{main['layer']:02}.db"
        sample = (
            preferred
            if preferred.is_file()
            else next(iter(sorted(Path(depth_dir).glob("L*.db"))), preferred)
        )
        if depth_path in files:
            raise ValueError("matched-depth is reserved for the depth survey")
        files[depth_path] = sample

    @lru_cache(maxsize=1)
    def engine():
        return Engine.load(main["model"], main["revision"])

    runtime = Lock(), engine
    # A child replaces the explicitly loaded sweep on its own layer. Other
    # targeted sweeps and dynamically discovered depth samples remain usable.
    layers = {}
    for file in [primary, *extra_runs]:
        with closing(Store(file)) as db:
            layers[db.config["layer"]] = file

    def describe(url):
        file = files[url]
        info = {
            "path": url,
            "name": "Primary study"
            if url == "/"
            else url.rsplit("/", 1)[1].replace("-", " "),
            "status": "queued",
            "completed": 0,
        }
        if not file.is_file():
            return info
        with closing(Store(file)) as saved:
            if not saved.db.execute(
                "select 1 from sqlite_master where name='settings'"
            ).fetchone():
                return info
            cfg = saved.config
            if cfg is None:
                return info
            if not same_checkpoint(cfg, main):
                return info | {"status": "incompatible"}
            done = saved.db.execute("select count(*) from rollouts").fetchone()[0]
            ranked = saved.db.execute("select count(*) from scores").fetchone()[0]
        complete = (
            done == cfg["jobs"] and ranked == len(cfg["neurons"]) + cfg["controls"]
        )
        return info | {
            "status": "ready" if complete else "measuring",
            "completed": done,
            "jobs": cfg["jobs"],
            "neurons": len(cfg["neurons"]),
            "layer": cfg["layer"],
            "max_tokens": cfg["max_tokens"],
        }

    def catalogue():
        return [describe(url) for url in files]

    def mount_study(url):
        build_lock = Lock()
        application = None

        def build():
            nonlocal application
            with build_lock:
                if application is None:
                    info = describe(url)
                    if info["status"] != "ready" and not (
                        info["status"] == "measuring" and info["completed"]
                    ):
                        return None, info
                    companions = [
                        file
                        for layer, file in layers.items()
                        if url != depth_path and layer != info["layer"]
                    ]
                    application = create_app(
                        files[url],
                        companions,
                        *settings,
                        runtime=runtime,
                        studies=catalogue,
                        study_path=url,
                        state_parent=Path(primary).parent,
                    )
                return application, None

        async def serve(scope, receive, send):
            app = application
            if app is None:
                app, info = await asyncio.to_thread(build)
                if app is None:
                    await JSONResponse(info, status_code=409)(scope, receive, send)
                    return
            await app(scope, receive, send)

        return serve

    root = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    for url in list(files)[1:]:
        root.mount(url, mount_study(url))
    root.mount(
        "/",
        create_app(primary, extra_runs, *settings, runtime=runtime, studies=catalogue),
    )
    return root
