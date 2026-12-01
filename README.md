# hugging-face-chatbot

A build-to-learn repo for LLM foundations and prompting. Everything runs locally
with a small open model (`Qwen/Qwen2.5-0.5B-Instruct`) through Hugging Face `transformers`.

**Goal:** be able to explain what each inference parameter does to the
next-token probability distribution.

## How this repo works

- `llm_lab/`: a small library you build up across lessons. Functions marked
  `TODO(you)` are yours to write. `model.py` is provided.
- `lessons/NN_*.py`: runnable scripts that use your code and print what's happening.
- `tests/test_lessonNN.py`: checks your implementation against PyTorch and HF references.
- `notes/NN-*.md`: questions to answer in your own words. Explaining it is the real test.

```bash
uv sync                                    # install deps
uv run pytest tests/test_lesson01.py -v    # check your TODOs
uv run python lessons/01_tokens_and_logits.py
```

## Roadmap

| # | Lesson | You build | Read |
|---|--------|-----------|------|
| 1 | Tokens, logits, greedy decoding | `softmax`, `next_token_probs`, a hand-written generation loop matched against `model.generate` | HF course ch. 1, ch. 2 |
| 2 | Sampling knobs | temperature, top-k, top-p, max tokens, and stop sequences implemented yourself; sweep them on one prompt, log outputs plus distribution stats (entropy, how many tokens survive the cut) | HF `generate` docs, *The Curious Case of Neural Text Degeneration* (top-p paper, skim) |
| 3 | Zero-shot vs few-shot classification | a sentiment classifier on 200 labeled examples; compare accuracy, and compare "generate the label" with "compare P(positive) vs P(negative)" | a provider prompting guide (examples / few-shot sections) |
| 4 | Structured extraction | a role-based prompt and a chain-of-thought version that output JSON, validated with Pydantic; measure the parse-failure rate | prompting guide (roles, CoT, output formatting) |
| 5 | Stateful chatbot | a chat loop that manages message history, roles, and the context-window budget itself | HF chat templates docs |
| later | API model | rerun lessons 2–4 against a hosted model and compare | |

## Progress

- [ ] Lesson 1
- [ ] Lesson 2
- [ ] Lesson 3
- [ ] Lesson 4
- [ ] Lesson 5
