"""Select prompt positions for KV cache recomputation."""

import torch


def prefill_selection_layers(config):
    """Return the zero-based layers that select positions during KV reuse."""
    if config.get("decode", False):
        return ()
    if config.get("reuse") == "epic":
        return (0,)
    if config.get("reuse") == "blend":
        return (int(config.get("blend_layer", 1)),)
    if config.get("reuse") == "try":
        return (1, int(config.get("try_layer", 7)))
    return ()


def select_recompute_indices(config, values, cached_values):
    """Return sorted context positions, including the required final prompt token."""
    if config.get("reuse") == "epic":
        return torch.as_tensor(config["sink_pos"], device=values.device, dtype=torch.long)
    length = values.shape[2]
    ratio = float(config.get("recomp_ratio", 0.2))
    if not 0 < ratio <= 1:
        raise ValueError(f"Recompute ratio must be in (0, 1], got {ratio}.")
    if config.get("importance_metric", "l2") != "l2" or config.get("importance_source", "v") != "v":
        raise ValueError("Recompute selection requires the L2 distance between value vectors.")
    start, end = int(config["prefix_len"]), length - 1
    if not 0 <= start < end <= length:
        raise ValueError(f"Invalid selection span [{start}, {end}) for prompt length {length}.")

    difference = values[:, :, start:end, :] - cached_values[:, :, start:end, :]
    scores = torch.sum(difference ** 2, dim=[0, 1, 3]).float()
    count = max(1, int((end - start) * ratio))
    positions = torch.sort(torch.topk(scores, k=count).indices + start).values
    final_token = positions.new_tensor([length - 1])
    return torch.cat([positions, final_token])
