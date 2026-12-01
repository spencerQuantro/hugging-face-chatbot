"""Checks for lesson 1. Run: uv run pytest tests/test_lesson01.py -v

Softmax tests run instantly. Model tests load the 0.5B model once on CPU.
"""

import pytest
import torch

from llm_lab.model import format_chat, load_model
from llm_lab.sampling import greedy_generate, next_token_probs, softmax


# ---------- softmax ----------

def test_softmax_matches_torch():
    x = torch.randn(50)
    assert torch.allclose(softmax(x), torch.softmax(x, dim=-1), atol=1e-6)


def test_softmax_sums_to_one_and_nonnegative():
    p = softmax(torch.randn(1000) * 10)
    assert torch.all(p >= 0)
    assert torch.isclose(p.sum(), torch.tensor(1.0), atol=1e-5)


def test_softmax_is_numerically_stable():
    p = softmax(torch.tensor([1000.0, 1001.0, 1002.0]))
    assert not torch.isnan(p).any(), "Got nan. Did you subtract the max first?"
    assert torch.allclose(p, torch.softmax(torch.tensor([0.0, 1.0, 2.0]), dim=-1), atol=1e-6)


def test_softmax_shift_invariance():
    x = torch.randn(20)
    assert torch.allclose(softmax(x), softmax(x + 123.0), atol=1e-6)


# ---------- model-based ----------

@pytest.fixture(scope="module")
def model_and_tok():
    # CPU keeps results deterministic across machines.
    return load_model(device="cpu")


def test_next_token_probs_matches_reference(model_and_tok):
    model, tok = model_and_tok
    text = "The capital of France is"
    probs = next_token_probs(model, tok, text).cpu()

    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        ref = torch.softmax(model(ids).logits[0, -1], dim=-1)

    assert probs.ndim == 1, f"Expected a 1-D tensor, got shape {tuple(probs.shape)}"
    assert probs.shape == ref.shape
    # Relative tolerance: summing exp() over ~150k vocab entries in float32
    # gives ~1e-4 relative rounding differences vs torch's fused softmax kernel.
    assert torch.allclose(probs, ref, rtol=1e-3, atol=1e-7)


def test_greedy_matches_hf_generate(model_and_tok):
    model, tok = model_and_tok
    prompt = format_chat(tok, "Name three primary colors.")
    n = 20

    mine = greedy_generate(model, tok, prompt, max_new_tokens=n)

    ids = tok(prompt, return_tensors="pt").input_ids
    # The model ships a generation_config.json with its own defaults (including
    # repetition_penalty=1.05). Turn that off so HF does plain greedy decoding.
    out = model.generate(ids, max_new_tokens=n, do_sample=False, repetition_penalty=1.0)
    ref = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    assert not mine.startswith(prompt[:20]), "Return only the NEW text, not the prompt."
    assert mine == ref
