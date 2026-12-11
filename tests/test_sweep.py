import math

import pytest

from hf_neuron_explorer.rank import rank
from hf_neuron_explorer.store import Store
from hf_neuron_explorer.sweep import neurons


def test_ranking_resume_and_rollout_trace(tmp_path):
    s = Store(tmp_path / "run.db", create=True)
    jobs = [
        ("baseline", -1, "a", 0.0),
        ("neuron", 7, "a", 0.8),
        ("neuron", 7, "b", -0.7),
        ("neuron", 7, "c", 3.0),
        ("random", 0, "a", 0.8),
        ("random", 0, "b", -0.7),
        ("random", 0, "c", 3.0),
        ("random", 1, "a", 0.8),
        ("random", 1, "b", -0.7),
        ("random", 1, "c", 3.0),
    ]
    texts = [
        "baseline",
        "alien alien baseline",
        "alien planet",
        "planet alien",
        "tree",
        "lake",
        "lake",
        "some",
        "other",
        "other",
    ]
    rows = [
        {"text": text, "token_ids": [11, 14], "logprob": [-0.1, -0.2]} for text in texts
    ]
    config = {"jobs": len(jobs)}
    s.initialize(config)
    s.write_batch(jobs[:3], rows[:3])
    with pytest.raises(ValueError, match="Incomplete"):
        rank(s)
    with pytest.raises(ValueError, match="settings"):
        s.initialize({"jobs": 0})
    s.initialize(config)
    s.write_batch(jobs, rows)
    unit, *others = rank(s)
    z = (2 - 2 / 3) / math.sqrt(2 / 3 + 0.5)
    assert unit["words"] == [["alien", 2, round(z, 2)]]
    assert unit["mass"] == round(z, 3)
    assert unit["null_pct"] == 1
    assert all(r["null_pct"] == 0 for r in others)
    assert s.detail(7)[0]["trace"]["token_ids"] == [11, 14]
    s.close()


def test_neuron_selection():
    assert neurons("all", 7) == list(range(7))
    assert neurons("2-4,1,4", 7) == [1, 2, 3, 4]
    with pytest.raises(ValueError):
        neurons("7", 7)
