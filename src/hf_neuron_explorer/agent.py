"""Browser-scoped investigations driven by the installed Claude print-mode CLI."""

import asyncio
import base64
import json
import os
import secrets
import shutil
import sqlite3
import sys
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from .recipes import Contribution


class Attachment(BaseModel):
    name: str = Field(max_length=180)
    mime: str
    data: str = Field(max_length=6_000_000)


class Turn(BaseModel):
    prompt: str = Field(min_length=1, max_length=24000)
    layer: int = Field(ge=0)
    neuron: int = Field(ge=0)
    attachments: list[Attachment] = Field(default_factory=list, max_length=3)


class Highlight(BaseModel):
    layer: int = Field(ge=0)
    neuron: int = Field(ge=0)
    value: float = Field(default=1.0, allow_inf_nan=False)


class Navigation(BaseModel):
    layer: int = Field(ge=0)
    neuron: int | None = Field(default=None, ge=0)
    head: int | None = Field(default=None, ge=0)
    tab: (
        Literal[
            "rollouts", "chat", "lenses", "corpus", "experiment", "connections", "agent"
        ]
        | None
    ) = None
    view: Literal["layers", "embeddings"] | None = None
    camera: Literal["overview", "layer", "neuron"] | None = None
    filter: str | None = Field(default=None, max_length=256)
    lens_query: str | None = Field(default=None, max_length=256)
    highlights: list[Highlight] | None = Field(default=None, max_length=512)


def agent_router(directory, configs, validate, attention_specs, port, study_path=""):
    router = APIRouter(prefix="/api/agent")
    directory = Path(directory) / "agent"
    directory.mkdir(exist_ok=True)
    sessions = directory / "sessions.sqlite"
    with closing(sqlite3.connect(sessions)) as db, db:
        db.executescript("""create table if not exists chats(id text primary key, owner text, title text, created real default(unixepoch()));
        create table if not exists turns(id text primary key, chat text, prompt text, reply text, status text, detail text, events text);
        create table if not exists active(chat text primary key, turn text, pid integer, started text, stop integer default 0);
        create index if not exists by_chat on turns(chat);""")
    processes = {}
    keys = {}
    tasks = set()
    stopping = set()
    cookie = "hfne_browser"

    def connect():
        db = sqlite3.connect(sessions, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def started(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
        except (FileNotFoundError, ProcessLookupError):
            return None

    def cleanup(db, cid):
        lease = db.execute(
            "select turn,pid,started from active where chat=?", (cid,)
        ).fetchone()
        if lease and lease["started"] and started(lease["pid"]) == lease["started"]:
            return True
        db.execute("delete from active where chat=?", (cid,))
        db.execute(
            "update turns set status='stopped',detail='Explorer worker exited' where chat=? and status='running'",
            (cid,),
        )
        return False

    def owned(request, cid):
        with closing(connect()) as db:
            row = db.execute(
                "select 1 from chats where id=? and owner=?",
                (cid, request.cookies.get(cookie)),
            ).fetchone()
        if not row:
            raise HTTPException(404, "Investigation not found")

    def save(tid, reply, status, detail, events):
        with closing(connect()) as db, db:
            db.execute(
                "update turns set reply=?,status=?,detail=?,events=? where id=?",
                (reply, status, detail, json.dumps(events), tid),
            )

    @router.get("/overview")
    def overview():
        return {
            "model": next(iter(configs.values()))["model"].split("/")[-1],
            "runs": [
                {k: v[k] for k in ("layer", "jobs", "controls", "max_tokens", "median")}
                for v in list(configs.values())
            ],
        }

    @router.get("/chats")
    def chats(request: Request, response: Response):
        owner = request.cookies.get(cookie)
        if not owner:
            owner = secrets.token_urlsafe(32)
            response.set_cookie(
                cookie, owner, httponly=True, samesite="strict", max_age=365 * 86400
            )
        with closing(connect()) as db:
            return {
                "available": shutil.which("claude") is not None,
                "chats": [
                    dict(r)
                    for r in db.execute(
                        "select id,title from chats where owner=? order by created desc",
                        (owner,),
                    )
                ],
            }

    @router.post("/chats")
    def new(request: Request):
        owner = request.cookies.get(cookie)
        if not owner:
            raise HTTPException(409, "Open investigations first")
        cid = uuid.uuid4().hex
        with closing(connect()) as db, db:
            db.execute(
                "insert into chats(id,owner,title) values(?,?,?)",
                (cid, owner, "New investigation"),
            )
        return {"id": cid}

    @router.get("/chats/{cid}")
    def history(cid: str, request: Request):
        owned(request, cid)
        with closing(connect()) as db, db:
            db.execute("begin immediate")
            cleanup(db, cid)
            rows = [
                dict(r)
                for r in db.execute(
                    "select * from turns where chat=? order by rowid", (cid,)
                )
            ]
        for r in rows:
            r["events"] = json.loads(r["events"])
        return rows

    async def execute(cid, tid, resume, content, key):
        events = keys[key]
        reply = ""
        partial = ""
        detail = ""
        status = "failed"
        config = {
            "mcpServers": {
                "hfne": {
                    "command": sys.executable,
                    "args": ["-m", "hf_neuron_explorer.mcp"],
                    "env": {
                        "HFNE_AGENT_URL": f"http://127.0.0.1:{port}{study_path}",
                        "HFNE_AGENT_KEY": key,
                    },
                }
            }
        }
        args = [
            "claude",
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--strict-mcp-config",
            "--mcp-config",
            json.dumps(config),
            "--tools",
            "",
            "--allowedTools",
            "mcp__hfne__*",
            "--permission-mode",
            "dontAsk",
            "--session-id",
            tid,
            "--setting-sources",
            "",
            "--append-system-prompt",
            Path(__file__).with_name("data").joinpath("investigation.md").read_text(),
        ]
        if resume:
            args += ["--resume", resume, "--fork-session"]
        if os.environ.get("EXPLORER_CLAUDE_MODEL"):
            args += ["--model", os.environ["EXPLORER_CLAUDE_MODEL"]]
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                cwd=directory,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=16 * 1024 * 1024,
            )
            processes[cid] = proc
            if cid in stopping:
                proc.terminate()
            error_log = asyncio.create_task(proc.stderr.read())

            async def watch_stop():
                while proc.returncode is None:
                    await asyncio.sleep(0.5)
                    with closing(connect()) as db:
                        row = db.execute(
                            "select stop from active where chat=?", (cid,)
                        ).fetchone()
                    if row and row[0] and proc.returncode is None:
                        stopping.add(cid)
                        proc.terminate()
                        return

            monitor = asyncio.create_task(watch_stop())
            last_write = 0.0
            proc.stdin.write(
                (
                    json.dumps(
                        {
                            "type": "user",
                            "message": {"role": "user", "content": content},
                        }
                    )
                    + "\n"
                ).encode()
            )
            await proc.stdin.drain()
            proc.stdin.close()
            async for line in proc.stdout:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") == "stream_event":
                    event = ev.get("event", {})
                    if event.get("type") == "message_start":
                        partial = ""
                    elif event.get("type") == "content_block_delta":
                        partial += event.get("delta", {}).get("text", "")
                        if time.monotonic() - last_write > 0.25:
                            save(
                                tid,
                                reply + partial,
                                "running",
                                "",
                                events,
                            )
                            last_write = time.monotonic()
                elif ev.get("type") == "assistant":
                    for part in ev.get("message", {}).get("content", []):
                        if part.get("type") == "tool_use":
                            events.append(
                                {"tool": part["name"], "input": part.get("input", {})}
                            )
                        elif part.get("type") == "text":
                            reply += part["text"] + "\n"
                    partial = ""
                    save(tid, reply, "running", "", events)
                elif ev.get("type") == "result":
                    if ev.get("is_error"):
                        detail = ev.get("result", "CLI returned an error")
                    else:
                        reply = ev.get("result") or reply
                        status = "complete"
            rc = await proc.wait()
            stderr = (await error_log).decode(errors="replace").strip()
            if rc or status != "complete":
                status = "failed"
                detail = detail or stderr[-1200:] or f"CLI exited {rc}"
        except (OSError, ValueError) as ex:
            detail = str(ex)
        finally:
            proc = processes.get(cid)
            if proc is not None and proc.returncode is None:
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
                await proc.wait()
            if "monitor" in locals():
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)
            if cid in stopping:
                status = "stopped"
                detail = "Stopped by user"
                stopping.discard(cid)
            if status != "complete" and partial:
                reply += partial
            save(tid, reply, status, detail, events)
            with closing(connect()) as db, db:
                db.execute("delete from active where chat=? and turn=?", (cid, tid))
            processes.pop(cid, None)
            keys.pop(key, None)

    @router.post("/chats/{cid}")
    async def send(cid: str, req: Turn, request: Request):
        owned(request, cid)
        validate(req.layer, req.neuron)
        if not shutil.which("claude"):
            raise HTTPException(503, "Install and sign in to the Claude CLI")
        if cid in processes:
            raise HTTPException(409, "A turn is already running")
        content = [
            {
                "type": "text",
                "text": f"Currently selected L{req.layer} N{req.neuron}. Study {study_path or 'primary'}.\n{req.prompt}",
            }
        ]
        for file in req.attachments:
            try:
                raw = base64.b64decode(file.data, validate=True)
            except ValueError as ex:
                raise HTTPException(422, "Invalid attachment encoding") from ex
            if file.mime in ("image/jpeg", "image/png", "image/webp", "image/gif"):
                content.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": file.mime,
                            "data": file.data,
                        },
                    }
                )
            elif file.mime.startswith("text/") or file.mime == "application/json":
                content.append(
                    {
                        "type": "text",
                        "text": file.name + "\n" + raw.decode(errors="replace"),
                    }
                )
            else:
                raise HTTPException(422, "Attach an image, text or JSON file")
        tid = str(uuid.uuid4())
        with closing(connect()) as db, db:
            db.execute("begin immediate")
            if cleanup(db, cid):
                raise HTTPException(409, "A turn is already running")
            db.execute(
                "insert into active(chat,turn,pid,started) values(?,?,?,?)",
                (cid, tid, os.getpid(), started(os.getpid())),
            )
            last = db.execute(
                "select id from turns where chat=? and status='complete' order by rowid desc limit 1",
                (cid,),
            ).fetchone()
            db.execute(
                "insert into turns values(?,?,?,'','running','','[]')",
                (tid, cid, req.prompt),
            )
            db.execute(
                "update chats set title=? where id=? and title='New investigation'",
                (req.prompt[:72], cid),
            )
        key = secrets.token_urlsafe(32)
        keys[key] = []
        processes[cid] = None
        task = asyncio.create_task(
            execute(cid, tid, last["id"] if last else None, content, key)
        )
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return {"turn": tid}

    @router.post("/chats/{cid}/stop")
    async def stop(cid: str, request: Request):
        owned(request, cid)
        proc = processes.get(cid)
        if cid in processes:
            stopping.add(cid)
        if proc and proc.returncode is None:
            proc.terminate()
        with closing(connect()) as db, db:
            changed = db.execute(
                "update active set stop=1 where chat=?", (cid,)
            ).rowcount
        return {"stopping": bool(changed)}

    @router.post("/chats/{cid}/rewind/{tid}")
    def rewind(cid: str, tid: str, request: Request):
        owned(request, cid)
        if cid in processes:
            raise HTTPException(409, "Stop the current turn first")
        with closing(connect()) as db, db:
            db.execute("begin immediate")
            if cleanup(db, cid):
                raise HTTPException(409, "Stop the current turn first")
            row = db.execute(
                "select rowid from turns where id=? and chat=?", (tid, cid)
            ).fetchone()
            if not row:
                raise HTTPException(404, "Unknown turn")
            db.execute("delete from turns where chat=? and rowid>=?", (cid, row[0]))
        return {"rewound": True}

    @router.post("/action")
    async def action(request: Request):
        key = request.headers.get("X-HFNE-Agent")
        if key not in keys:
            raise HTTPException(403, "An active investigation tool session is required")
        try:
            action = Navigation.model_validate(await request.json())
        except ValueError as ex:
            raise HTTPException(422, "Invalid map navigation") from ex
        validate(action.layer, action.neuron or 0)
        if action.head is not None:
            specs = attention_specs()
            if (
                action.layer >= len(specs)
                or action.head >= specs[action.layer]["count"]
            ):
                raise HTTPException(422, "Unknown attention head")
        for item in action.highlights or ():
            validate(item.layer, item.neuron)
        keys[key].append({"navigate": action.model_dump(exclude_none=True)})
        return {"accepted": True}

    @router.post("/contribution")
    async def contribution(request: Request):
        key = request.headers.get("X-HFNE-Agent")
        if key not in keys:
            raise HTTPException(403, "An active investigation tool session is required")
        try:
            draft = Contribution.model_validate(await request.json()).preview(validate)
        except (TypeError, ValueError, KeyError) as ex:
            raise HTTPException(422, str(ex)) from ex
        keys[key].append({"contribution": draft})
        return {"status": "draft", "operation": draft["operation"]}

    return router
