"""Same weights, two storage dtypes: how different are the next-token predictions? (generation chapter)

Loads the chain's pre-trained model into an fp32 model and a bf16 model, prints the top-5 next tokens
after "Once upon a time there was a pumpkin. It was", the probability outside the top 50, and the KL
divergence between the two distributions.

Run from the repository root::

    .venv/bin/python tutorial/code/generation/bf16_vs_fp32.py [--size small] [--device auto]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, pick_device, require, size_parser, stage_output

import tiktoken
import torch

from architecture import Gemma3Model, load_model_config

PROMPT = "Once upon a time there was a pumpkin. It was"


def next_token_probs(state: dict, model_config: dict, dtype: torch.dtype, ids: torch.Tensor) -> torch.Tensor:
    """The next-token distribution of the weights stored in ``dtype``.

    Args:
        state: The pre-trained state dict.
        model_config: The model shape.
        dtype: Storage dtype of the weights.
        ids: ``(1, T)`` prompt ids on the target device.

    Returns:
        ``(vocab,)`` float32 probabilities.
    """
    model = Gemma3Model({**model_config, "dtype": dtype})
    model.load_state_dict(state)
    model = model.to(ids.device).eval()
    with torch.no_grad():
        return torch.softmax(model(ids)[0][0, -1].float(), -1)


def main() -> None:
    """Prints both distributions' top tokens and their KL divergence."""
    args = size_parser(__doc__.splitlines()[0]).parse_args()
    device = pick_device(args.device)
    enc = tiktoken.get_encoding("gpt2")
    state = torch.load(require(stage_output(args.size, "pretrain")), map_location=device)
    model_config = load_model_config(config_file(args.size, "model_config"))
    x = torch.tensor([enc.encode_ordinary(PROMPT)], device=device)
    p32 = next_token_probs(state, model_config, torch.float32, x)
    p16 = next_token_probs(state, model_config, torch.bfloat16, x)
    for name, p in (("fp32 weights", p32), ("bf16 weights", p16)):
        top = torch.topk(p, 5)
        print(f"{name}: top-5 " + ", ".join(f"{enc.decode([i])!r} {v:.3f}"
                                            for v, i in zip(top.values.tolist(), top.indices.tolist(), strict=True)))
        print(f"   probability mass outside the top 50 tokens: {1 - torch.topk(p, 50).values.sum().item():.2f}")
    print(f"KL(fp32 || bf16) = {(p32 * (p32.log() - p16.log())).sum().item():.4f} nats")


if __name__ == "__main__":
    main()
