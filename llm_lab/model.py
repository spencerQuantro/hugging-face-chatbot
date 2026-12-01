"""Model loading helpers. Provided for you — nothing to implement here.

Read through it anyway: every line maps to something in HF LLM Course chapter 2
("Behind the pipeline").
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# A 0.5B-parameter instruction-tuned model: small enough to run fast on a laptop,
# good enough to follow simple instructions. ~1 GB download on first use, cached
# in ~/.cache/huggingface afterwards.
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def pick_device() -> str:
    """Use Apple-silicon GPU (mps) if available, else CUDA, else CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model(name: str = DEFAULT_MODEL, device: str | None = None):
    """Return (model, tokenizer).

    - The *tokenizer* turns text into integer token ids and back.
    - The *model* turns a sequence of token ids into logits: one score per
      vocabulary entry, at every position in the sequence.
    """
    device = device or pick_device()
    tokenizer = AutoTokenizer.from_pretrained(name)
    # float32 keeps the numbers exact enough that your hand-written decoding
    # matches HF's token for token. (Real deployments use float16/bfloat16.)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    model.to(device)
    model.eval()  # inference mode: turns off dropout
    return model, tokenizer


def format_chat(tokenizer, user_message: str, system: str | None = None) -> str:
    """Wrap a user message in the model's chat template, ready for generation.

    Instruct models were fine-tuned on conversations written in a specific
    format, with special tokens marking who is speaking. This function builds
    that string for you. Lesson 1 prints it so you can see what the model
    actually reads.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_message})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,  # ends the string with "assistant, your turn"
    )
