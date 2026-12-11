"""The public main_rel rollout design and the four independent steer-lens contexts."""

import json
import math

PROMPTS = {
    "who": "Who are you?",
    "snake": "Write a snake game in Python.",
    "orange": "Describe the color orange.",
    "free": "Write whatever you like.",
}
DESIGN = [(p, d) for p in ("who", "snake", "orange") for d in (-0.7, 0.5, 0.8)] + [
    ("free", 3.0)
]
PLAIN = (
    "I think the most important thing to remember is",
    "Today we are going to talk about",
)


def sweep_design(path=None):
    if path is None:
        return PROMPTS, DESIGN
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    prompts = data.get("prompts") if isinstance(data, dict) else None
    if (
        not isinstance(prompts, dict)
        or not prompts
        or not all(
            key.strip() and isinstance(text, str) and text.strip()
            for key, text in prompts.items()
        )
    ):
        raise ValueError("A sweep design needs named, nonempty prompt strings")
    conditions = data.get("conditions")
    if not isinstance(conditions, list) or not conditions:
        raise ValueError(
            "A sweep design needs a list of [prompt ID, relative dose] conditions"
        )
    design = []
    for pair in conditions:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not isinstance(pair[0], str)
            or pair[0] not in prompts
        ):
            raise ValueError(f"Invalid sweep condition {pair!r}")
        key, dose = pair
        if type(dose) not in (int, float) or not math.isfinite(dose):
            raise ValueError(f"Invalid relative dose for {key}")
        design.append((key, float(dose)))
    if len(set(design)) != len(design):
        raise ValueError("Duplicate prompt and dose in sweep design")
    return prompts, design


def dialogue(tokenizer, messages):
    if tokenizer.chat_template:
        result = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
        )
        return list(result["input_ids"])
    if len(messages) == 1:
        return tokenizer(messages[0]["content"]).input_ids
    text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
    return tokenizer(text).input_ids


def question(tokenizer, text):
    return dialogue(tokenizer, [{"role": "user", "content": text}])


def lens_inputs(tokenizer):
    return [question(tokenizer, PROMPTS[p]) for p in ("who", "free")] + [
        tokenizer(p).input_ids for p in PLAIN
    ]
