"""Top-k routing, the load-balancing loss and the z-loss on a handful of toy tokens (MoE chapter).

Routes 6 random "tokens" of width 8 to 4 experts with a ``TopKRouter`` (top-2), prints each token's
choice and mixing weights, then evaluates ``load_balancing_loss`` and ``router_z_loss`` on three
routings: the router's own, a perfectly even one and a collapsed one (every token to experts 0 and 1).

Run from the repository root::

    .venv/bin/python tutorial/code/moe/router_demo.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import torch

from moe import TopKRouter, expert_load, load_balancing_loss, load_imbalance, router_z_loss

N_TOKENS, WIDTH, N_EXPERTS, TOP_K = 6, 8, 4, 2


def show_losses(label: str, logits: torch.Tensor) -> None:
    """Prints the load, imbalance, load-balancing loss and z-loss of routing by ``logits``.

    Args:
        label: Row label.
        logits: ``(N, n_experts)`` router logits.
    """
    indices = torch.topk(logits, TOP_K, dim=-1).indices
    load = expert_load(indices, N_EXPERTS)
    aux = load_balancing_loss(torch.softmax(logits, dim=-1), indices, N_EXPERTS)
    print(f"{label:28s} load {[round(x, 3) for x in load.tolist()]}  imbalance {load_imbalance(load):.2f}  "
          f"aux loss {aux.item():.3f}  z-loss {router_z_loss(logits).item():.2f}")


def main() -> None:
    """Routes the toy tokens and compares the losses of three routings."""
    torch.manual_seed(0)
    router = TopKRouter(WIDTH, N_EXPERTS, TOP_K, torch.float32)
    tokens = torch.randn(N_TOKENS, WIDTH)
    with torch.no_grad():
        route = router(tokens)
    for i in range(N_TOKENS):
        probs = ", ".join(f"{p:.2f}" for p in route.probs[i].tolist())
        print(f"token {i}: probs [{probs}] -> experts {route.indices[i].tolist()} "
              f"weights {[round(w, 2) for w in route.weights[i].tolist()]}")
    even = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]] * (N_TOKENS // 2))
    collapsed = torch.tensor([[2.0, 1.0, 0.0, 0.0]] * N_TOKENS)
    show_losses("this router", route.logits)
    show_losses("even split", even)
    show_losses("collapsed onto experts 0, 1", collapsed)
    show_losses("collapsed, logits x 10", collapsed * 10)


if __name__ == "__main__":
    main()
