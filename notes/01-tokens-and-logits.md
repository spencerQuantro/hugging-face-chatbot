# Lesson 1: Tokens, logits, greedy decoding

**Read first:** HF LLM Course
[Chapter 1](https://huggingface.co/learn/llm-course/chapter1/1) (skim: what transformers and LLMs are),
[Chapter 2](https://huggingface.co/learn/llm-course/chapter2/1): "Behind the pipeline", "Models", "Tokenizers".

**Do:** implement the three TODOs in `llm_lab/sampling.py`, run
`uv run pytest tests/test_lesson01.py -v` until it's green, then run
`uv run python lessons/01_tokens_and_logits.py`.

**Answer below in your own words.** Short is fine. If you can't explain it, that's the part to dig into.

---

1. `"Hello world"` and `" Hello world"` tokenize differently. Why would a tokenizer
   treat a leading space as part of the token? What does this mean for how you
   end a prompt (e.g. `"Answer:"` vs `"Answer: "`)?

   >

2. In Part B, list the special tokens you see. What job does each one do? What
   would happen if you sent a raw question to an instruct model without the template?
   Then look at the "Tell me a story." prompt in Part C, where no system message
   was passed. What appeared anyway, and why might that matter for your chatbot later?

   >

2b. Part A splits `"1234567"` into one token per digit. Use that to explain Part C's
    top prediction for `"1, 2, 3, 4,"`. Why might digit-level tokens make arithmetic
    easier or harder for a model?

   >

3. `model(ids).logits` has shape `[1, seq_len, vocab_size]`. What does the vector
   at position `i` represent? Why does generation only use the last position?

   >

4. Why does subtracting `max(x)` from the logits leave softmax unchanged? (Show the algebra.)

   >

5. Compare Part C's distributions for "The capital of France is" and
   "My favorite color is". Write down the top-1 probability and the entropy for each.
   What do the two numbers tell you about the model's uncertainty?

   >

6. In `greedy_generate`, why don't you need softmax before `argmax`?

   >

7. Run Part D twice. Is the output identical? Why is greedy decoding deterministic,
   and what failure mode would you expect from it on long outputs?

   >

8. Your loop was slower than `model.generate`. Your loop re-runs the model over the
   whole sequence at every step. What does HF avoid recomputing? (Look up "KV cache".)

   >
