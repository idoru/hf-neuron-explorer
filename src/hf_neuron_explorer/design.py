"""The public main_rel rollout design and the four independent steer-lens contexts."""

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
