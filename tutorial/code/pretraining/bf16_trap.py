"""Why the master weights stay float32: ten small AdamW steps on four weights in fp32 and in bf16.

Pre-training chapter. With learning rate 1e-4 every update of a weight near 1.0 is smaller than the gap
between 1.0 and the next bfloat16 number, so the bf16 weights do not move at all.

Run from the repository root::

    .venv/bin/python tutorial/code/pretraining/bf16_trap.py
"""

import torch

STEPS = 10


def train_four_weights(dtype: torch.dtype) -> list[float]:
    """Runs ``STEPS`` AdamW steps (pre-training's settings) on four weights that start at 1.0.

    Args:
        dtype: Storage dtype of the weights.

    Returns:
        The weights afterwards, as Python floats.
    """
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.full((4,), 1.0, dtype=dtype))
    opt = torch.optim.AdamW([w], lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1, eps=1e-9)
    for _ in range(STEPS):
        opt.zero_grad()
        (w * torch.randn(4, dtype=dtype)).sum().backward()   # any gradient will do
        opt.step()
    return w.detach().float().tolist()


def main() -> None:
    """Prints the weights for both dtypes and the spacing of numbers near 1.0."""
    for dtype in (torch.float32, torch.bfloat16):
        print(f"{str(dtype):15s} after {STEPS} AdamW steps: {train_four_weights(dtype)}")
    one, two = torch.tensor(1.0, dtype=torch.bfloat16), torch.tensor(2.0, dtype=torch.bfloat16)
    print("gap between 1.0 and the next bf16 number:", (torch.nextafter(one, two) - 1).item())
    print("gap between 1.0 and the next fp32 number:", torch.finfo(torch.float32).eps)
    print("1.0 + 1e-4 in bf16:", (one + 1e-4).item())


if __name__ == "__main__":
    main()
