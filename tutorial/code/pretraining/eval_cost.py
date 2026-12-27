"""What ``eval_iters`` costs: evaluation forward passes over the whole 150,000-micro-batch run.

Pre-training chapter, experiment 3. ``eval_iters`` is both the evaluation interval and the number of
batches per split, so the total is about 2 x ``max_iters`` whatever its value.

Run from the repository root::

    .venv/bin/python tutorial/code/pretraining/eval_cost.py
"""

MAX_ITERS = 150_000


def main() -> None:
    """Prints the number of evaluations and forward passes for three values of ``eval_iters``."""
    for eval_iters in (100, 500, 2000):
        n_evals = sum(1 for e in range(MAX_ITERS) if e % eval_iters == 0 and e != 0)
        print(f"eval_iters {eval_iters:>5}: {n_evals:>5} evaluations x {2 * eval_iters:>5} forward passes "
              f"= {n_evals * 2 * eval_iters:,}")


if __name__ == "__main__":
    main()
