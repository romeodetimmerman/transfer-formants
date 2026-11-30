"""
learned layer weights of trained runs (frozen and lora), for comparing where each condition draws its formant information from
"""

from pathlib import Path

import torch


def layer_weights(run_dir):
    """
    softmax layer weights of one run as a list, or None if it used a single layer
    """
    ckpt = torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=False)
    state = ckpt["formant"] if ckpt.get("kind") == "finetune" else ckpt["state_dict"]
    logits = state.get("input.layer_logits")
    if logits is None:
        return None
    return torch.softmax(logits.float(), dim=0).tolist()
