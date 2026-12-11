import io
import json
import sqlite3
from contextlib import closing
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from test_steering import tiny
from transformers import (
    GemmaConfig,
    GemmaForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from hf_neuron_explorer.architecture import inspect_model
from hf_neuron_explorer.attention import delta_weights
from hf_neuron_explorer.engine import Engine
from hf_neuron_explorer.geometry import connection_index
from hf_neuron_explorer.inference import (
    Capture,
    Change,
    capture,
    head_pattern,
    intervene,
)
from hf_neuron_explorer.mcp import main as mcp
from hf_neuron_explorer.measure import activation_scale
from hf_neuron_explorer.rank import rank
from hf_neuron_explorer.server import create_app
from hf_neuron_explorer.store import Store
from hf_neuron_explorer.studies import survey_app
from hf_neuron_explorer.transports import fit_prompt, relevance_rules


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def decode(self, ids, **kwargs):
        return "".join(chr(65 + int(i)) for i in ids)


def test_activation_scale_matches_individual_noninitial_captures():
    engine = Engine(tiny(Qwen2ForCausalLM, Qwen2Config), Tokenizer())
    scale = activation_scale(
        engine, [[5], [2, 3, 4, 5, 6, 7], [8, 9, 10]], max_tokens=5, seq_len=3
    )
    assert (scale["tokens"], scale["contexts"]) == (5, 3)
    recorded = [
        capture(engine, ids, include_heads=False)
        for ids in ([2, 3, 4], [5, 6, 7], [8, 9])
    ]
    for l in range(2):
        rows = torch.cat([one.neurons[l][1:].float() for one in recorded])
        torch.testing.assert_close(
            torch.from_numpy(scale["pos"][l]),
            rows.amax(0).clamp_min(0),
            rtol=0.001,
            atol=1e-6,
        )
        torch.testing.assert_close(
            torch.from_numpy(scale["neg"][l]),
            rows.amin(0).clamp_max(0),
            rtol=0.001,
            atol=1e-6,
        )


def test_delta_matrix_replays_independent_value_recurrence():
    torch.manual_seed(7)
    q, k, v = torch.randn(3, 9, 6)
    beta, decay = torch.rand(2, 9)
    A = delta_weights(q, k, beta, decay)
    memory = torch.zeros(6, 6)
    output = []
    for i in range(len(q)):
        prior = decay[i] * memory
        memory = prior + beta[i] * torch.outer(v[i] - prior @ k[i], k[i])
        output.append(memory @ q[i])
    torch.testing.assert_close(A @ v, torch.stack(output), atol=1e-4, rtol=1e-4)
    assert not A.triu(1).count_nonzero()


@pytest.mark.parametrize(
    "cls,cfg",
    [
        (LlamaForCausalLM, LlamaConfig),
        (Qwen2ForCausalLM, Qwen2Config),
        (GemmaForCausalLM, GemmaConfig),
    ],
)
def test_attention_reconstruction_and_removable_interventions(cls, cfg):
    torch.manual_seed(5)
    e = Engine(tiny(cls, cfg), Tokenizer())
    ids = [1, 5, 7, 8]
    c = capture(e, ids)
    for h in (0, 1):
        d = head_pattern(e, c, 0, h)
        torch.testing.assert_close(
            torch.tensor(d["weights"]).sum(1), torch.ones(len(ids))
        )
        assert d["relative_reconstruction_error"] < 0.004
    zero = Change(kind="head", layer=0, index=0, value=0.0)
    ablated = capture(e, ids, [zero])
    assert not ablated.heads[0]["out"][:, 0].count_nonzero()
    assert not torch.equal(c.logits, ablated.logits)
    with (
        pytest.raises(ValueError),
        intervene(e, [zero, Change(kind="head", layer=0, index=10)], None),
    ):
        pass
    torch.testing.assert_close(capture(e, ids).logits, c.logits)


def test_signed_scales_ignore_sink_and_floor_each_pole():
    c = Capture(
        [0, 1, 2],
        [],
        [torch.tensor([[100.0, -100.0], [-0.1, 1.0], [0.04, -2.0]])],
        {},
        torch.tensor([]),
    )
    scales = torch.tensor([[0.01, 2.0]]), torch.tensor([[1.0, 1.0]])
    signed, _raw, pos = c.signed(0, None, "both", scales)
    torch.testing.assert_close(signed, torch.tensor([0.4, -2.0]))
    assert pos.tolist() == [2, 2]
    assert c.active(0, 0, 0, "positive", 10, scales) == []


def test_head_pattern_groups_unicode_sources_and_uses_last_query_token():
    class ByteTokenizer(Tokenizer):
        def decode(self, ids, **kwargs):
            return bytes(
                {2: b"A", 3: b"\xc3", 4: b"\xa9", 5: b"B"}[int(i)][0] for i in ids
            ).decode(errors="replace")

    e = Engine(tiny(LlamaForCausalLM, LlamaConfig), ByteTokenizer())
    captured = capture(e, [2, 3, 4, 5])
    raw = torch.tensor(head_pattern(e, captured, 0, 0)["weights"])
    grouped = head_pattern(e, captured, 0, 0, grouped=True)
    assert grouped["tokens"] == ["A", "é", "B"]
    assert grouped["positions"] == [0, 2, 3]
    selected = raw[[0, 2, 3]]
    expected = torch.stack([selected[:, 0], selected[:, 1:3].sum(1), selected[:, 3]], 1)
    torch.testing.assert_close(torch.tensor(grouped["weights"]), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA corpus reducer")
def test_corpus_moments_include_partial_token_and_neuron_tiles():
    from hf_neuron_explorer.corpus_moments import moments

    x = torch.randn(291, 79, device="cuda", dtype=torch.bfloat16)
    v = x.double()
    expected = torch.stack(
        [v.clamp_min(0).sum(0), (-v).clamp_min(0).sum(0), v.sum(0), v.square().sum(0)]
    )
    torch.testing.assert_close(moments(x), expected, atol=2e-4, rtol=1e-6)


@pytest.mark.parametrize("mode", ["grad", "relp"])
def test_input_lens_matches_independent_reverse_derivative(mode):
    torch.manual_seed(42)
    engine = Engine(tiny(LlamaForCausalLM, LlamaConfig), Tokenizer())
    engine.model.set_attn_implementation("eager")
    ids = [2, 6, 7, 8, 9]
    select = slice(1, -1)
    with relevance_rules(engine, mode):
        maps, count = fit_prompt(engine, ids, [0, 1], 1, 5)
        emb = (
            engine.model.get_input_embeddings()(torch.tensor([ids]))
            .detach()
            .requires_grad_()
        )
        captured = []

        def record(_mod, args):
            captured.append(args[0])

        handle = engine.arch.layer(1).input_norm.register_forward_pre_hook(record)
        try:
            engine.model(inputs_embeds=emb, use_cache=False)
        finally:
            handle.remove()
        u = torch.randn(16)
        target = (captured[0][0, select] @ u).mean()
        derivative = torch.autograd.grad(target, emb)[0][0, select].sum(0)
    assert count == 3
    torch.testing.assert_close(u @ maps[1], derivative, atol=1e-5, rtol=1e-4)


def tiny_run(path):
    s = Store(path, create=True)
    cfg = {
        "model": "local-test",
        "revision": "123",
        "format": 2,
        "widths": [24, 24],
        "layer": 0,
        "neurons": [7],
        "controls": 1,
        "design": [["who", 0.8]],
        "prompt_ids": {"who": [1, 2]},
        "median": 2.0,
        "max_tokens": 2,
        "jobs": 3,
    }
    s.initialize(cfg)
    s.write_batch(
        [
            ("baseline", -1, "who", 0.0),
            ("random", 0, "who", 0.8),
            ("neuron", 7, "who", 0.8),
        ],
        [
            {"text": t, "token_ids": [1], "finish": "stop", "logprob": [0.0]}
            for t in ("base", "foo", "bar")
        ],
    )
    rank(s)
    s.close()
    return cfg


def test_browser_ownership_names_and_rollout_sources(tmp_path):
    path = tmp_path / "r.db"
    tiny_run(path)
    app = create_app(path)
    with TestClient(app) as alice, TestClient(app) as bob:
        for client in (alice, bob):
            assert client.get("/api/agent/chats").is_success
        cid = alice.post("/api/agent/chats").json()["id"]
        assert bob.get(f"/api/agent/chats/{cid}").status_code == 404
        assert bob.post(f"/api/agent/chats/{cid}/stop").status_code == 404
        assert alice.get(f"/api/agent/chats/{cid}").json() == []
        assert (
            alice.post("/api/agent/action", json={"layer": 0, "neuron": 7}).status_code
            == 403
        )
        assert alice.put("/api/names/0/7", json={"name": "violet"}).is_success
        assert bob.get("/api/names").json() == {"0/7": "violet"}
        assert (
            alice.put(
                "/api/names/0/7",
                headers={"Origin": "https://other.invalid"},
                json={"name": "red"},
            ).status_code
            == 403
        )
        assert alice.get("/api/rollout/0/3").json()["trace"]["token_ids"] == [1]
        assert alice.get("/api/controls/0").json()[0]["kind"] == "random"


def test_experiment_reports_actual_probability_mass_changes_and_text_targets(tmp_path):
    class TestTokenizer(Tokenizer):
        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=[ord(char) % 17 + 2 for char in text])

    path = tmp_path / "study.db"
    tiny_run(path)
    torch.manual_seed(10)
    e = Engine(tiny(LlamaForCausalLM, LlamaConfig), TestTokenizer())
    change = Change(kind="neuron", layer=0, index=7, mode="add", value=1.2)
    tokens = e.batch([e.tokenizer("abc").input_ids])
    with torch.inference_mode():
        before = e._forward(tokens).softmax(-1)[0]
        with intervene(e, [change], lambda _: 2.0):
            after = e._forward(tokens).softmax(-1)[0]
    with TestClient(create_app(path, runtime=(Lock(), lambda: e))) as c:
        r = c.post(
            "/api/experiment",
            json={
                "text": "abc",
                "targets": ["ab"],
                "changes": [change.model_dump()],
                "k": 4,
            },
        )
        r.raise_for_status()
        d = r.json()
    assert [row["id"] for row in d["raised"]] == (after - before).topk(
        4
    ).indices.tolist()
    assert [row["id"] for row in d["lowered"]] == (before - after).topk(
        4
    ).indices.tolist()
    assert d["targets"][0]["first_token_only"]
    tid = e.tokenizer("a").input_ids[0]
    assert d["targets"][0]["id"] == tid
    assert d["targets"][0]["delta_probability"] == pytest.approx(
        float(after[tid] - before[tid]), abs=1e-6
    )


def test_stdio_tools_respond_to_a_real_mcp_handshake(monkeypatch, capsys):
    req = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(map(json.dumps, req))))
    mcp()
    init, tools = map(json.loads, capsys.readouterr().out.splitlines())
    assert init["result"]["capabilities"] == {"tools": {}}
    assert {"cone", "attention", "experiment", "navigate", "profile"} <= {
        tool["name"] for tool in tools["result"]["tools"]
    }


def test_study_mount_becomes_available_when_its_run_finishes(tmp_path):
    primary, later = tmp_path / "first.db", tmp_path / "long.db"
    tiny_run(primary)
    with TestClient(survey_app(primary, variants=[("long", later)])) as browser:
        assert browser.get("/api/studies").json()[1]["status"] == "queued"
        assert browser.get("/studies/long/api/run").status_code == 409
        with sqlite3.connect(later):
            assert browser.get("/api/studies").json()[1]["status"] == "queued"
        cfg = tiny_run(later)
        cfg["max_tokens"] = 16
        with sqlite3.connect(later) as saved:
            saved.execute("update settings set config=?", (json.dumps(cfg),))
            saved.execute("delete from scores")
            control = saved.execute(
                "select * from rollouts where kind='random'"
            ).fetchone()
            saved.execute("delete from rollouts where kind='random'")
        assert browser.get("/api/studies").json()[1]["status"] == "measuring"
        partial = browser.get("/studies/long/api/run").json()
        assert partial["ranking"] == [] and partial["completed"] == 2
        assert partial["saved_conditions"] == [{"neuron": 7, "conditions": 1}]
        rows = browser.get("/studies/long/api/neuron/0/7").json()["rollouts"]
        assert {row["text"] for row in rows} == {"base", "bar"}
        with closing(Store(later)) as saved:
            with saved.db:
                saved.db.execute("insert into rollouts values(?,?,?,?,?,?)", control)
            rank(saved)
        assert browser.get("/api/studies").json()[1]["status"] == "ready"
        assert browser.get("/api/run").json()["config"]["max_tokens"] == 2
        data = browser.get("/studies/long/api/run").json()
        assert "saved_conditions" not in data and data["ranking"][0]["neuron"] == 7
        assert (
            data["config"]["max_tokens"] == 16 and data["study_path"] == "/studies/long"
        )
        assert browser.get("/studies/long/urls.js").is_success
        assert 'src="./app.js"' in browser.get("/studies/long/").text
        owned = browser.get("/studies/long/api/agent/overview").json()
        assert owned["runs"][0]["max_tokens"] == 16


def test_standalone_geometry_mount_without_lens_files(tmp_path):
    run = tmp_path / "study.db"
    cfg = tiny_run(run)
    atlas = tmp_path / "geometry"
    atlas.mkdir()
    (atlas / "atlas.json").write_text(json.dumps(cfg))
    cells = np.tile(np.arange(24, dtype="<i4"), 2)
    np.savez(atlas / "layout_writes.npz", cell=cells)
    arch = inspect_model(tiny(Qwen2ForCausalLM, Qwen2Config))
    np.savez(atlas / "connections.npz", **connection_index(arch, limit=3))
    with TestClient(create_app(run, geometry_dir=atlas)) as browser:
        data = browser.get("/api/run").json()
        assert (
            data["indexed_layout"]
            and not data["published_atlas"]
            and not data["available_lenses"]
        )
        assert browser.get("/api/layout/writes").content == cells.tobytes()
        assert not data["read_layout"]
        assert browser.get("/api/layout/reads").status_code == 404
        np.savez(atlas / "layout_reads.npz", cell=cells[::-1])
        assert browser.get("/api/run").json()["read_layout"]
        assert browser.get("/api/layout/reads").content == cells[::-1].tobytes()
        links = browser.get("/api/connections/0/7").json()
        assert (
            links["source"] == "Locally computed HF weight index"
            and len(links["down"]) == 3
        )
        assert browser.get("/api/cone/0/7").json()["summary"] == {}


def test_depth_study_exposes_even_the_sample_on_the_targeted_layer(tmp_path):
    primary = tmp_path / "targeted.db"
    tiny_run(primary)
    depth = tmp_path / "depth"
    depth.mkdir()
    path = depth / "L00.db"
    cfg = tiny_run(path)
    cfg["max_tokens"] = 8
    with sqlite3.connect(path) as db:
        db.execute("update settings set config=?", (json.dumps(cfg),))
    independent = tmp_path / "another"
    named_path = "/studies/another"
    with TestClient(
        survey_app(primary, depth_dir=depth, surveys=[("another", independent)])
    ) as browser:
        report = browser.get("/api/depth").json()
        assert report[0]["layer"] == 0 and report[0]["top"][0]["neuron"] == 7
        assert (
            browser.get("/studies/matched-depth/api/run").json()["config"]["max_tokens"]
            == 8
        )
        browser.put("/api/names/0/7", json={"name": "shared"})
        assert browser.get("/studies/matched-depth/api/names").json() == {
            "0/7": "shared"
        }
        assert browser.get(named_path + "/api/run").status_code == 409
        independent.mkdir()
        result = independent / "L01.db"
        other = tiny_run(result)
        other["layer"] = 1
        with sqlite3.connect(result) as db:
            db.execute("update settings set config=?", (json.dumps(other),))
        named = browser.get(named_path + "/api/run").json()
        assert named["config"]["layer"] == 1 and named["depth_study_path"] == named_path
        assert [
            row["layer"] for row in browser.get(named_path + "/api/depth").json()
        ] == [1]
