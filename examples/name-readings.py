"""Reproduce the Hope, Patience and Solace worked example on the local checkpoint."""

import argparse
import json
import random
from contextlib import ExitStack
from pathlib import Path

import torch

from hf_neuron_explorer.design import question
from hf_neuron_explorer.engine import Engine
from hf_neuron_explorer.inference import Change, intervene


words = ("Hope", "Patience", "Solace")
layer = 22
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", default="Qwen/Qwen3.5-4B", help="Qwen3.5-4B Hub ID or local checkpoint directory")
parser.add_argument("--output", type=Path, default=Path("runs/name-readings.json"))
args = parser.parse_args()
out = args.output
out.parent.mkdir(parents=True, exist_ok=True)
e = Engine.load(args.model)
tok = e.tokenizer


def ids(text):
    return tok.encode(text, add_special_tokens=False)


def one_id(text):
    values = ids(text)
    assert len(values) == 1, (text, values)
    return values[0]


@torch.inference_mode()
def capture(text, residuals=False):
    states = {}
    acts = {}
    inputs = ids(text)
    with ExitStack() as stack:
        def collect_mlp(module, args):
            acts["mlp"] = args[0][0].float().cpu()
        stack.callback(e.arch.layer(layer).down_projection.register_forward_pre_hook(collect_mlp).remove)
        if residuals:
            for i, spec in enumerate(e.arch.layers):
                def collect_block(module, args, output, i=i):
                    h = output[0] if isinstance(output, tuple) else output
                    states[i] = h[0].float().cpu()
                stack.callback(spec.block.register_forward_hook(collect_block).remove)
        e._forward(e.batch([inputs]))
    return [tok.decode([i]) for i in inputs], acts["mlp"], states


def frames(word):
    return {
        "person_thing": [f"{word} was the only {noun} we had left. {word}" for noun in ("person", "thing")],
        "nurse_virtue": [f"{word} was the {noun} they remembered. {word}" for noun in ("nurse", "virtue")],
    }


def compare_residuals(traces):
    (pieces_p, _, states_p), (pieces_n, _, states_n) = traces
    assert len(pieces_p) == len(pieces_n)
    rows = []
    for t, (piece_p, piece_n) in enumerate(zip(pieces_p, pieces_n)):
        row = {"position": t, "person_token": piece_p, "abstract_token": piece_n, "layers": {}}
        for i in states_p:
            p, n = states_p[i][t], states_n[i][t]
            row["layers"][i] = {
                "max_abs_difference": (p - n).abs().max().item(),
                "cosine": torch.nn.functional.cosine_similarity(p, n, dim=0).item(),
            }
        rows.append(row)
    return rows


@torch.inference_mode()
def forced_choice(word, text, neuron=None):
    name, noun = "a person's name", "an ordinary word for an abstract idea"
    labels = [one_id("A"), one_id("B")]
    rows = []
    header, scope = ("Passage", "the last sentence") if ". " in text else ("Sentence", "this sentence")
    for order in ((name, noun), (noun, name)):
        prompt = (f'{header}: "{text}"\nIn {scope}, how is "{word}" used?\n'
                  f'A. {order[0]}\nB. {order[1]}\nReply with just A or B.')
        seq = question(tok, prompt)
        changes = [] if neuron is None else [Change(kind="neuron", layer=layer, index=neuron, value=0)]
        with intervene(e, changes, None):
            logits = e._forward(e.batch([seq]))[0]
        choice_logits = logits[labels]
        p = order.index(name)
        rows.append({
            "prompt": prompt, "name_label": "AB"[p],
            "log_odds_name_over_noun": (choice_logits[p] - choice_logits[1-p]).item(),
            "p_name_given_A_or_B": choice_logits.softmax(0)[p].item(),
            "mass_A_and_B": logits.softmax(0)[labels].sum().item(),
        })
    return {"orders": rows, "mean_name": sum(x["p_name_given_A_or_B"] for x in rows)/2}


@torch.inference_mode()
def pronouns(text, neuron=None):
    prefix = text + " We all relied on"
    tokens = [" her", " him", " them", " it"]
    indices = [one_id(t) for t in tokens]
    changes = [] if neuron is None else [Change(kind="neuron", layer=layer, index=neuron, value=0)]
    with intervene(e, changes, None):
        probabilities = e._forward(e.batch([ids(prefix)]))[0].softmax(0)
    return {"text": prefix, "p_next": dict(zip(tokens, probabilities[indices].tolist()))}


examples = {
    "original_thing": "Hope is the only thing we have left.",
    "original_person": "Hope was the only person who could understand him.",
}
results = {
    "model": "Qwen/Qwen3.5-4B", "kernel_profile": e.kernel_profile,
    "answer_tokens": {c: one_id(c) for c in "AB"},
    "pronoun_tokens": {t: one_id(t) for t in (" her", " him", " them", " it")},
    "traces": {}, "behavior": {}, "continuations": {},
}
reference = [capture(s, True) for s in frames("Hope")["person_thing"]]
results["residuals"] = compare_residuals(reference)
discovery_diff = reference[0][1][-1] - reference[1][1][-1]
candidate = int(discovery_diff.abs().argmax())
control = random.Random(42).choice([n for n in range(len(discovery_diff)) if n != candidate])
results.update(layer=layer, candidate=candidate, random_control=control)
print("candidate", candidate, "control", control, flush=True)
for word in words:
    results["traces"][word] = {}
    for frame, pair in frames(word).items():
        traces = reference if (word,frame) == ("Hope","person_thing") else [capture(s) for s in pair]
        results["traces"][word][frame] = [
            {"text": text, "tokens": pieces, "candidate_activation": a[:, candidate].tolist(),
             "control_activation": a[:, control].tolist()} for text, (pieces, a, _) in zip(pair,traces)]
    stimuli = {
        "weak": f"{word} returned.",
        "sister_context": f"Their sister had been away for months. {word} returned.",
        "despair_context": f"They had felt nothing but despair for months. {word} returned.",
        "phone": f"{word} answered the phone.",
        "fading": f"{word} was fading.",
        "person": f"{word} was the only person we had left.",
        "thing": f"{word} was the only thing we had left.",
    }
    if word == "Hope":
        stimuli.update(examples)
    results["behavior"][word] = {k: forced_choice(word, s) for k,s in stimuli.items()}
    results["continuations"][word] = {}
    for key in ("thing", "person"):
        results["continuations"][word][key] = {
            label: pronouns(stimuli[key], n) for label, n in (
                ("baseline", None), ("candidate_zero", candidate), ("control_zero", control))
        }
    print(word, {k: round(v["mean_name"], 4) for k,v in results["behavior"][word].items()}, flush=True)
out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
print(out, flush=True)
