"""Format measured neuron evidence as typed blocks for export and recipe drafts."""


def context_block(corpus):
    rows, tags = {}, {}
    for name, side in (("positive", "+"), ("negative", "-")):
        pole = corpus[name]
        tags[side] = [[d["domain"], d["lift"]] for d in pole["domains"][:6]]
        rows[side] = []
        for item in pole["examples"]:
            words = []
            for i, word in enumerate(item["tokens"]):
                if i == item["center"]:
                    words.append("⟦" + word + "⟧")
                elif item["activation"] and item["peak"]:
                    share = item["activation"][i] / item["peak"]
                    words.append(
                        "⟦" + word + "|" + format(min(1.0, share), ".2f") + "⟧"
                        if share >= 1 / 3
                        else word
                    )
                else:
                    words.append(word)
            rows[side].append(
                {
                    "text": "".join(words),
                    "tag": item["domain"],
                    "value": item["peak"],
                    "url": item["url"],
                }
            )
    return {
        "type": "contexts",
        "name": "activations",
        "rows": rows,
        "tags": tags,
        "note": f"FineFineWeb, {corpus['tokens']:,} indexed tokens in {corpus['domains']} domains",
    }


def blocks(tokens, corpus, cone, heads):
    fields = [
        {
            "type": "tokens",
            "name": name + " lens",
            "rows": {"+": poles["up"], "-": poles["down"]},
        }
        for name, poles in tokens.items()
        if poles["up"] or poles["down"]
    ]
    if corpus:
        fields.append(
            {
                "type": "stats",
                "name": "activation range",
                "items": list(corpus["range"].items())
                + [["over tokens", corpus["tokens"]], ["source", "FineFineWeb"]],
            }
        )
        fields.append(context_block(corpus))
    if cone.get("summary"):
        groups = [
            {"label": key, "sign": key[-1], "items": [[token] for token in tokens]}
            for key, tokens in cone["summary"].items()
            if tokens
        ]
        fields.append(
            {
                "type": "units",
                "name": "net",
                "note": f"{len(cone['edges'])} signed weight links",
                "groups": groups,
            }
        )
    if heads:
        rows = {
            role: [f"L{r['layer']} H{r['head']} · z {r['z']:.2f}" for r in links]
            for role, links in heads.items()
        }
        fields.append({"type": "heads", "name": "heads", "rows": rows})
    return fields
