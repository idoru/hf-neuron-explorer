"""Stdio MCP server for scientific investigation via the local explorer."""

import json
import os
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen

TOOLS = {
    "readout_bundle": (
        "Gather measured lenses, activation range, signed corpus contexts, cone and head readouts into structured fields for an export or contribution draft.",
        "GET",
        "/api/readouts/{layer}/{neuron}",
        {
            "layer": "integer",
            "neuron": "integer",
            "trace?": "boolean",
            "with_heads?": "boolean",
        },
    ),
    "depth": (
        "Compare completed depth sweeps, control percentiles, top sampled neurons and coherence by dose.",
        "GET",
        "/api/depth",
        {"coherence?": "boolean"},
    ),
    "compare_texts": (
        "Read up to 300 neurons across up to 24 texts, one pass per text. Each returns maximum, minimum and strongest scaled activation and their tokens.",
        "POST",
        "/api/compare",
        {"neurons": "array", "texts": "strings", "chat?": "boolean"},
    ),
    "set_name": (
        "Save a short name for a neuron when the person asks.",
        "PUT",
        "/api/names/{layer}/{neuron}",
        {"layer": "integer", "neuron": "integer", "name": "string"},
    ),
    "transport_lenses": (
        "Project a neuron's write through both live FP32 transport maps. Return top IDs and signed-pole logits with the optional vocabulary filter.",
        "GET",
        "/api/transport/{layer}/{neuron}",
        {
            "layer": "integer",
            "neuron": "integer",
            "k?": "integer",
            "filtered?": "boolean",
        },
    ),
    "indexed_lenses": (
        "Read both poles of every indexed lens available for this neuron.",
        "GET",
        "/api/published/{layer}/{neuron}",
        {"layer": "integer", "neuron": "integer"},
    ),
    "neuronary_search": (
        "Search the public Neuronary recipe dictionary by name, neuron, tag or author.",
        "GET",
        "/api/neuronary/recipes",
        {
            "q?": "string",
            "author?": "string",
            "tag?": "string",
            "sort?": "string",
            "limit?": "integer",
        },
    ),
    "neuronary_get": (
        "Read a public recipe, including its model, doses and sampling settings.",
        "GET",
        "/api/neuronary/recipe",
        {"id": "string"},
    ),
    "neuronary_neuron": (
        "Read publicly shared interpretations and recipes for a model's neuron. Use the public repository ID for model.",
        "GET",
        "/api/neuronary/neuron/{layer}/{neuron}",
        {"layer": "integer", "neuron": "integer", "model": "string"},
    ),
    "draft_contribution": (
        "Prepare a Neuronary contribution for the person to review and submit from their browser. Operations are publish, update, comment, reproduce, vote, interpret and readouts. Include recipe_id for an existing recipe. A draft stays local.",
        "POST",
        "/api/agent/contribution",
        {"operation": "string", "recipe_id?": "string", "payload": "object"},
    ),
    "ranking": (
        "Rank neurons, random controls or both by word-cluster mass.",
        "GET",
        "/api/ranking/{layer}",
        {"layer": "integer", "kind?": "string", "limit?": "integer"},
    ),
    "control": (
        "Read a random direction's stored rollouts and corresponding baselines.",
        "GET",
        "/api/control/{layer}/{index}",
        {"layer": "integer", "index": "integer"},
    ),
    "read": (
        "Read token-grouped signed neuron activations for text, with optional interventions.",
        "POST",
        "/api/read/{layer}/{neuron}",
        {
            "layer": "integer",
            "neuron": "integer",
            "text": "string",
            "chat?": "boolean",
            "changes?": "array",
        },
    ),
    "cone": (
        "Follow the signed connection cone to the model boundary and read its pooled lens summaries.",
        "GET",
        "/api/cone/{layer}/{neuron}",
        {
            "layer": "integer",
            "neuron": "integer",
            "first?": "integer",
            "k?": "integer",
            "zmin?": "number",
        },
    ),
    "profile": (
        "Measure the attention head on the eight reference texts.",
        "GET",
        "/api/head/{layer}/{head}/profile",
        {"layer": "integer", "head": "integer"},
    ),
    "trace": (
        "Read a neuron's activation at every raw token of a capture.",
        "GET",
        "/api/infer/{key}/trace/{layer}/{neuron}",
        {"key": "string", "layer": "integer", "neuron": "integer"},
    ),
    "paths": (
        "Find signed weight paths whose endpoints fired at one captured token.",
        "GET",
        "/api/infer/{key}/paths",
        {
            "key": "string",
            "position": "integer",
            "limit?": "integer",
            "minimum?": "number",
        },
    ),
    "overview": (
        "Inspect the active checkpoint, layers and saved coverage.",
        "GET",
        "/api/agent/overview",
        {},
    ),
    "neuron": (
        "Read a neuron's saved steered and baseline rollouts.",
        "GET",
        "/api/neuron/{layer}/{neuron}",
        {"layer": "integer", "neuron": "integer"},
    ),
    "lens": (
        "Read live signed steer and logit lenses.",
        "GET",
        "/api/lens/{layer}/{neuron}",
        {"layer": "integer", "neuron": "integer"},
    ),
    "connections": (
        "Inspect a neuron's signed connection web.",
        "GET",
        "/api/connections/{layer}/{neuron}",
        {"layer": "integer", "neuron": "integer", "hops?": "integer"},
    ),
    "examples": (
        "Read signed corpus exemplars and domain lifts.",
        "GET",
        "/api/corpus/{layer}/{neuron}",
        {"layer": "integer", "neuron": "integer", "k?": "integer"},
    ),
    "search": (
        "Find neurons by a lens token.",
        "GET",
        "/api/search",
        {"q": "string", "layer?": "integer", "lens?": "string", "side?": "string"},
    ),
    "names": ("Read user-authored neuron names.", "GET", "/api/names", {}),
    "activations": (
        "Find neurons active on supplied text.",
        "POST",
        "/api/activations",
        {
            "text": "string",
            "layer?": "integer",
            "chat?": "boolean",
            "limit?": "integer",
        },
    ),
    "capture": (
        "Capture token activations and attention for a supplied prompt.",
        "POST",
        "/api/infer",
        {"text": "string", "chat?": "boolean", "changes?": "array"},
    ),
    "at_token": (
        "Read active neurons and head writes at a captured token.",
        "GET",
        "/api/infer/{key}",
        {
            "key": "string",
            "position?": "integer",
            "limit?": "integer",
            "lo?": "integer",
            "hi?": "integer",
            "sign?": "string",
            "minimum?": "number",
            "q?": "string",
        },
    ),
    "attention": (
        "Read a head's token mixing matrix.",
        "GET",
        "/api/infer/{key}/head/{layer}/{head}",
        {"key": "string", "layer": "integer", "head": "integer", "grouped?": "boolean"},
    ),
    "drive": (
        "Trace head and source-token contributions to a neuron.",
        "GET",
        "/api/infer/{key}/drive/{layer}/{neuron}",
        {
            "key": "string",
            "layer": "integer",
            "neuron": "integer",
            "position": "integer",
        },
    ),
    "head_links": (
        "Find a head's Q/K/V writers and output readers.",
        "GET",
        "/api/head/{layer}/{head}/links",
        {"layer": "integer", "head": "integer"},
    ),
    "neuron_heads": (
        "Find attention heads linked to a neuron by role.",
        "GET",
        "/api/neuron/{layer}/{neuron}/heads",
        {"layer": "integer", "neuron": "integer"},
    ),
    "experiment": (
        "Compare baseline and intervened log probabilities, per-token neuron activation and generations. Each change has kind neuron/mlp/head/attention, layer, optional index, mode add/scale, and value. Zero scale ablates.",
        "POST",
        "/api/experiment",
        {
            "text": "string",
            "chat?": "boolean",
            "prefix?": "string",
            "changes?": "array",
            "token_ids?": "integers",
            "targets?": "strings",
            "k?": "integer",
            "max_tokens?": "integer",
            "temperature?": "number",
            "min_p?": "number",
            "seed?": "integer",
            "repetition_penalty?": "number",
            "layer?": "integer",
            "neuron?": "integer",
        },
    ),
    "navigate": (
        "Focus the browser on a neuron or head, highlight a list, or change its tab.",
        "POST",
        "/api/agent/action",
        {
            "layer": "integer",
            "neuron?": "integer",
            "head?": "integer",
            "tab?": "string",
            "view?": "string",
            "filter?": "string",
            "lens_query?": "string",
            "camera?": "string",
            "highlights?": "array",
        },
    ),
}


def descriptor(name, spec):
    desc, _, _, args = spec
    props = {}
    for key, typ in args.items():
        if typ in ("array", "integers", "strings"):
            props[key.rstrip("?")] = {
                "type": "array",
                "items": {
                    "type": {
                        "integers": "integer",
                        "strings": "string",
                        "array": "object",
                    }[typ]
                },
            }
        else:
            props[key.rstrip("?")] = {"type": typ}
    return {
        "name": name,
        "description": desc,
        "inputSchema": {
            "type": "object",
            "properties": props,
            "required": [k for k in args if not k.endswith("?")],
            "additionalProperties": False,
        },
    }


def call(name, args):
    _, method, path, schema = TOOLS[name]
    args = dict(args)
    for key in schema:
        k = key.rstrip("?")
        if "{" + k + "}" in path:
            val = str(args.pop(k))
            if not val.isalnum():
                raise ValueError("Invalid path component")
            path = path.replace("{" + k + "}", val)
    data = None
    if method == "GET":
        path += "?" + urlencode(args)
    else:
        data = json.dumps(args).encode()
    headers = {
        "Content-Type": "application/json",
        "X-HFNE-Agent": os.environ["HFNE_AGENT_KEY"],
    }
    req = Request(
        os.environ["HFNE_AGENT_URL"] + path, data=data, method=method, headers=headers
    )
    with urlopen(req, timeout=240) as stream:
        value = json.load(stream)
    if name == "neuron":
        for row in value.get("rollouts", []):
            row.pop("trace", None)
    return json.dumps(value, ensure_ascii=False)


def main():
    for line in sys.stdin:
        try:
            msg = json.loads(line)
            if "id" not in msg:
                continue
            method = msg.get("method")
            params = msg.get("params", {})
            if method == "initialize":
                result = {
                    "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "hf-neuron-explorer", "version": "1"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": [descriptor(n, v) for n, v in TOOLS.items()]}
            elif method == "tools/call":
                try:
                    result = {
                        "content": [
                            {
                                "type": "text",
                                "text": call(
                                    params["name"], params.get("arguments", {})
                                ),
                            }
                        ]
                    }
                except (OSError, KeyError, TypeError, ValueError) as ex:
                    result = {
                        "isError": True,
                        "content": [{"type": "text", "text": str(ex)}],
                    }
            else:
                print(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "error": {"code": -32601, "message": "Unknown method"},
                        }
                    ),
                    flush=True,
                )
                continue
            print(
                json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}),
                flush=True,
            )
        except (KeyError, ValueError) as ex:
            print(str(ex), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
