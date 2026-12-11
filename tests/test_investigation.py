"""Exercise the installed CLI's stream protocol offline using a local subprocess."""

import asyncio
import json
import queue
import sqlite3
import sys
import time

from fastapi.testclient import TestClient
from test_research import tiny_run

from hf_neuron_explorer.server import create_app


def until(fn):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        value = fn()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("Investigation transition timed out")


def test_stream_resume_rewind_and_stop_across_workers(tmp_path, monkeypatch):
    db = tmp_path / "run.db"
    tiny_run(db)
    release = tmp_path / "finish"
    # Emit well-defined protocol records, with time for a second worker to
    # inspect the persisted partial answer or request cancellation.
    fixture = """
import json, sys, time
from pathlib import Path
request = json.loads(sys.stdin.readline())
assert request["message"]["role"] == "user"
def emit(record):
    print(json.dumps(record), flush=True)
emit({"type":"stream_event","event":{"type":"content_block_delta","delta":{"text":"Partial"}}})
emit({"type":"assistant","message":{"content":[{"type":"tool_use","name":"mcp__hfne__overview","input":{}}]}})
while not Path(sys.argv[1]).exists():
    time.sleep(0.02)
emit({"type":"assistant","message":{"content":[{"type":"text","text":"Stored answer"}]}})
emit({"type":"result","is_error":False,"result":"Stored answer"})
"""
    spawned = queue.Queue()
    launch = asyncio.create_subprocess_exec

    async def fixture_process(*args, **kwargs):
        assert args[:2] == ("claude", "-p")
        assert args[args.index("--tools") + 1] == ""
        assert args[args.index("--allowedTools") + 1] == "mcp__hfne__*"
        assert "--strict-mcp-config" in args and "--include-partial-messages" in args
        spawned.put(args)
        return await launch(sys.executable, "-u", "-c", fixture, str(release), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fixture_process)
    monkeypatch.setattr("hf_neuron_explorer.agent.shutil.which", lambda _: "claude")
    with TestClient(create_app(db)) as origin, TestClient(create_app(db)) as other:
        origin.get("/api/agent/chats")
        other.cookies.update(origin.cookies)
        cid = origin.post("/api/agent/chats").json()["id"]
        path = f"/api/agent/chats/{cid}"
        payload = {"layer": 0, "neuron": 7, "prompt": "Inspect the measured neuron"}

        def send():
            response = origin.post(path, json=payload)
            response.raise_for_status()
            return response.json()["turn"], spawned.get(timeout=10)

        def last():
            return other.get(path).json()[-1]

        first, args = send()
        assert "--resume" not in args
        assert args[args.index("--session-id") + 1] == first
        until(lambda: last()["events"])
        assert other.post(path, json=payload).status_code == 409
        assert other.post(path + "/rewind/" + first).status_code == 409
        config = json.loads(args[args.index("--mcp-config") + 1])
        headers = {
            "X-HFNE-Agent": config["mcpServers"]["hfne"]["env"]["HFNE_AGENT_KEY"]
        }
        nav = {"layer": 0, "neuron": 7, "tab": "rollouts"}
        assert (
            origin.post(
                "/api/agent/action", json={**nav, "tab": "bad"}, headers=headers
            ).status_code
            == 422
        )
        assert origin.post("/api/agent/action", json=nav, headers=headers).is_success
        draft = {
            "operation": "vote",
            "recipe_id": "sample-recipe",
            "payload": {"value": 1},
        }
        assert (
            origin.post("/api/agent/contribution", json=draft, headers=headers).json()[
                "status"
            ]
            == "draft"
        )
        release.touch()
        until(lambda: last()["status"] == "complete")
        assert last()["reply"] == "Stored answer"
        assert last()["events"] == [
            {"tool": "mcp__hfne__overview", "input": {}},
            {"navigate": nav},
            {
                "contribution": {
                    "operation": "vote",
                    "method": "POST",
                    "path": "/recipes/sample-recipe/vote",
                    "body": {"value": 1},
                }
            },
        ]
        assert (
            origin.post("/api/agent/action", json=nav, headers=headers).status_code
            == 403
        )
        second, args = send()
        assert args[args.index("--resume") + 1] == first and "--fork-session" in args
        until(lambda: last()["status"] == "complete")
        assert other.post(path + "/rewind/" + second).is_success
        assert [row["id"] for row in other.get(path).json()] == [first]
        release.unlink()
        _, args = send()
        assert args[args.index("--resume") + 1] == first
        until(lambda: last()["events"])
        assert other.post(path + "/stop").json() == {"stopping": True}
        until(lambda: last()["status"] == "stopped")
        with sqlite3.connect(next(tmp_path.rglob("sessions.sqlite"))) as saved:
            saved.execute(
                "insert into active values(?,?,?, ?,0)", (cid, "obsolete", -1, "gone")
            )
            saved.execute(
                "insert into turns values(?,?,?,'','running','','[]')",
                ("obsolete", cid, "old"),
            )
        assert last()["detail"] == "Explorer worker exited"
