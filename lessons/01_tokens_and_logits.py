"""Lesson 1: tokens, logits, and greedy decoding.

Run:  uv run python lessons/01_tokens_and_logits.py

Parts A and B work right away. Parts C and D light up as you implement the
TODOs in llm_lab/sampling.py. Then answer the questions in
notes/01-tokens-and-logits.md in your own words.
"""

import time

import torch

from llm_lab.model import format_chat, load_model
from llm_lab.sampling import greedy_generate, next_token_probs


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


model, tok = load_model()
print(f"Loaded on {model.device}. Vocabulary size: {len(tok):,} tokens.")

# ---------------------------------------------------------------------------
header("A. Tokenization: text -> token ids -> text")
# Try adding your own strings. What gets split into many pieces?
for text in ["Hello world", " Hello world", "hello world", "unbelievably",
             "Honolulu", "1234567", "🤗", "def foo(x):"]:
    ids = tok(text).input_ids
    pieces = tok.convert_ids_to_tokens(ids)
    print(f"{text!r:18} -> {len(ids)} tokens  ids={ids}  pieces={pieces}")
# Note: 'Ġ' in a piece means "this token starts with a space".

# ---------------------------------------------------------------------------
header("B. The chat template: what the model actually reads")
chat = format_chat(tok, "What is 2+2?", system="You are a terse assistant.")
print(chat)
print(f"(That's {len(tok(chat).input_ids)} tokens for a 4-character question.)")

# ---------------------------------------------------------------------------
header("C. The next-token distribution")


def show_distribution(text: str, k: int = 10) -> None:
    probs = next_token_probs(model, tok, text).float().cpu()
    top = torch.topk(probs, k)
    # Entropy in bits: ~0 means the model is certain; higher means spread out.
    # (A uniform distribution over the vocabulary would be log2(vocab) ≈ 17.2 bits.)
    entropy = -(probs * torch.log2(probs.clamp_min(1e-12))).sum().item()
    print(f"\nText: {text!r}   entropy={entropy:.2f} bits")
    for p, i in zip(top.values, top.indices):
        bar = "█" * int(p * 50)
        print(f"  {p.item():6.3f}  {tok.decode(i)!r:14} {bar}")
    print(f"  top-{k} mass: {top.values.sum().item():.3f}")


try:
    show_distribution("The capital of France is")
    show_distribution("My favorite color is")
    show_distribution("1, 2, 3, 4,")
    show_distribution(format_chat(tok, "Tell me a story."))
except NotImplementedError:
    print("TODO: implement softmax() and next_token_probs() in llm_lab/sampling.py")

# ---------------------------------------------------------------------------
header("D. Greedy decoding: your loop vs model.generate")
prompt = format_chat(tok, "Explain what a token is in one sentence.")
try:
    t0 = time.perf_counter()
    mine = greedy_generate(model, tok, prompt, max_new_tokens=60)
    t_mine = time.perf_counter() - t0

    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    t0 = time.perf_counter()
    out = model.generate(ids, max_new_tokens=60, do_sample=False, repetition_penalty=1.0)
    t_hf = time.perf_counter() - t0
    ref = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    print(f"Yours ({t_mine:.2f}s): {mine}")
    print(f"HF    ({t_hf:.2f}s): {ref}")
    print("Match!" if mine == ref else "Outputs differ. Investigate why.")
except NotImplementedError:
    print("TODO: implement greedy_generate() in llm_lab/sampling.py")
