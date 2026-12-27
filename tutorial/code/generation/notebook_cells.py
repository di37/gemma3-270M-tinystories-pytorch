"""The inference notebook's cells 0 and 2-5, as one script, on the chain's pre-trained model (generation chapter).

``03_inference.ipynb`` reads ``config/model_config.json`` and ``data/models/best_model_params.pt`` (the
real run). This script runs the same cells unchanged except for those two paths, which point at a size
preset and its pre-training output (``runs/tutorial/<size>/pretrain/best_model_params.pt``): bf16
weights, ``load_state_dict``, then ``model.generate(context, 200)`` with no top-k and no stop.

Run from the repository root::

    .venv/bin/python tutorial/code/generation/notebook_cells.py [--size small]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, require, size_parser, stage_output

import tiktoken
import torch

from architecture import Gemma3Model, load_model_config


def main() -> None:
    """Runs the notebook's cells on the chosen preset."""
    args = size_parser(__doc__.splitlines()[0], device=False).parse_args()
    model_config = load_model_config(config_file(args.size, "model_config"))   # the notebook: from architecture
    best_model_params_path = str(require(stage_output(args.size, "pretrain")))  # the notebook: data/models/...

    model_config["dtype"] = torch.bfloat16
    torch.manual_seed(123)
    model = Gemma3Model(model_config)
    enc = tiktoken.get_encoding("gpt2")
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(model.load_state_dict(torch.load(best_model_params_path, map_location=torch.device(device))))
    model = model.to(device)
    sentence = "Once upon a time there was a pumpkin."
    context = (torch.tensor(enc.encode_ordinary(sentence)).unsqueeze(dim=0)).to(device)
    y = model.generate(context, 200)
    print(enc.decode(y.squeeze().tolist()))


if __name__ == "__main__":
    main()
