"""Decoding a language model by hand.

This file grows with you:
  Lesson 1 (now):  softmax, next_token_probs, greedy_generate
  Lesson 2 (next): temperature, top-k, top-p, stop sequences

Rule for this repo: in the TODO functions, don't call torch.softmax,
F.softmax, or model.generate. The point is to build them yourself. Everything
else in torch is fair game (torch.exp, torch.argmax, torch.cat, ...).

Check your work with:  uv run pytest tests/test_lesson01.py -v
"""

import torch


def softmax(logits: torch.Tensor) -> torch.Tensor:
    """Turn a 1-D tensor of raw scores (logits) into probabilities.

    Example: softmax(tensor([2.0, 1.0, 0.1])) ≈ tensor([0.659, 0.242, 0.099])

    TODO(you):
      - softmax(x)_i = exp(x_i) / sum_j exp(x_j)
      - The output must be non-negative and sum to 1.
      - Watch out: logits can be big. torch.exp(torch.tensor(1000.)) is inf,
        and inf / inf is nan. Subtracting max(x) from every element first
        avoids the overflow without changing the answer. Work out why on paper.
    """
    raise NotImplementedError


@torch.no_grad()
def next_token_probs(model, tokenizer, text: str) -> torch.Tensor:
    """Return the model's probability distribution over the NEXT token after `text`.

    Output: a 1-D tensor of length vocab_size (on any device), summing to 1.

    TODO(you):
      1. Tokenize: tokenizer(text, return_tensors="pt") gives a dict with
         "input_ids" of shape [1, seq_len]. Move it to model.device.
      2. Forward pass: model(input_ids).logits has shape [1, seq_len, vocab_size].
         Print that shape the first time and make sure you understand each axis.
      3. Logits at position i are the model's guess for token i+1. Which
         position holds the guess for the token *after* the whole text?
      4. Use your softmax() on that 1-D slice.
    """
    raise NotImplementedError


@torch.no_grad()
def greedy_generate(model, tokenizer, prompt: str, max_new_tokens: int = 30) -> str:
    """Generate text by always picking the single most likely next token.

    Return ONLY the newly generated text, not the prompt.

    TODO(you): write the autoregressive loop yourself:
        ids = tokenize(prompt)
        repeat max_new_tokens times:
            logits = model(ids).logits
            take the logits for the last position
            next_id = argmax  (softmax isn't needed here. Why not?)
            stop if next_id == tokenizer.eos_token_id
            append next_id to ids          (torch.cat along dim=1)
        decode only the new ids (tokenizer.decode(..., skip_special_tokens=True))

    Note: this re-runs the model over the WHOLE sequence every step. That's
    deliberately slow. Lesson 1's last question asks you to time it against
    model.generate and explain the difference.
    """
    raise NotImplementedError
