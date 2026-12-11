import json
import math
import re
from bisect import bisect_left
from collections import Counter, defaultdict

WORD = re.compile(r"[^\W\d_]{3,}")


def word_set(text):
    return set(WORD.findall(text.lower()))


def rank(store):
    expected = store.config["jobs"]
    count = store.db.execute("select count(*) from rollouts").fetchone()[0]
    if count != expected:
        raise ValueError(
            f"Incomplete experiment ({count}/{expected} rollouts). Resume the sweep before ranking."
        )
    scores = cluster_scores(word_counts(store))
    with store.db:
        for s in scores:
            store.db.execute(
                "insert or replace into scores values(?,?,?,?)",
                (s["kind"], s["neuron"], s["mass"], json.dumps(s)),
            )
    return scores


def word_counts(store, max_rel=1.6):
    base = set()
    for row in store.db.execute("select text from rollouts where kind='baseline'"):
        base.update(word_set(row[0]))
    counts = defaultdict(Counter)
    for kind, neuron, dose, text in store.db.execute(
        "select kind,neuron,dose,text from rollouts where kind!='baseline'"
    ):
        cnt = counts[kind, neuron]
        if abs(dose) <= max_rel:
            cnt.update(word_set(text) - base)
    return counts


def ranked_words(counts):
    total = Counter()
    for cnt in counts.values():
        total.update(cnt)
    means = {w: n / len(counts) for w, n in total.items()}
    for (kind, n), cnt in counts.items():
        words = sorted(
            (
                ((v - means[w]) / math.sqrt(means[w] + 0.5), w, v)
                for w, v in cnt.items()
                if v >= 2
            ),
            reverse=True,
        )
        yield kind, n, words


def cluster_scores(counts):
    scores = []
    for kind, n, words in ranked_words(counts):
        mass = round(sum(max(0, z) for z, _, _ in words[:5]), 3)
        scores.append(
            {
                "kind": kind,
                "neuron": n,
                "mass": mass,
                "words": [[w, v, round(z, 2)] for z, w, v in words[:12]],
            }
        )
    null = sorted(s["mass"] for s in scores if s["kind"] == "random")
    for s in scores:
        s["null_pct"] = bisect_left(null, s["mass"]) / len(null) if null else None
    return sorted(scores, key=lambda s: (-s["mass"], s["neuron"]))
