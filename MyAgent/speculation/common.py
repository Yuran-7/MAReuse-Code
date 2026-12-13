"""Shared model and KV-cache operations for speculative verification."""
import time
from typing import Any, Dict, Iterable, Optional, Tuple

import torch


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def model_input_device(model: Any) -> torch.device:
    embeddings = model.get_input_embeddings()
    if embeddings is not None and hasattr(embeddings, "weight"):
        return embeddings.weight.device
    return next(model.parameters()).device


def model_dtype(model: Any) -> torch.dtype:
    embeddings = model.get_input_embeddings()
    if embeddings is not None and hasattr(embeddings, "weight"):
        return embeddings.weight.dtype
    return next(model.parameters()).dtype


def set_spec_tree_mask(model: Any, tree_mask: Optional[torch.Tensor]) -> None:
    decoder = getattr(model, "model", None)
    if decoder is None:
        raise TypeError("Tree decoding requires a model with a .model decoder.")
    setattr(decoder, "spec_tree_mask", tree_mask)


def is_stop_token(token_id: int, stop_list: Iterable[int]) -> bool:
    return int(token_id) in {int(item) for item in stop_list if item is not None}


def truncate_at_stop(tokens: torch.Tensor, stop_list: Iterable[int]) -> torch.Tensor:
    for index, token_id in enumerate(tokens.detach().cpu().tolist()):
        if is_stop_token(int(token_id), stop_list):
            return tokens[: index + 1]
    return tokens


def prefill(
    *,
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    past_key_values: Any,
    position_ids: Optional[torch.Tensor],
    reuse_config: Optional[Dict[str, Any]],
) -> Tuple[torch.Tensor, Any, float]:
    model_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "past_key_values": past_key_values,
        "position_ids": position_ids,
        "use_cache": True,
        "return_dict": True,
        "logits_to_keep": 0,
    }
    model_kwargs = {key: value for key, value in model_kwargs.items() if value is not None}
    if reuse_config is not None:
        model_kwargs["reuse_config"] = reuse_config

    sync_cuda()
    start = time.perf_counter()
    outputs = model(**model_kwargs)
    sync_cuda()
    elapsed = time.perf_counter() - start

    if reuse_config is not None:
        reuse_config["decode"] = True
        reuse_config["check"] = None
        reuse_config["mask"] = None
        reuse_config.pop("_captured_try_hidden_states", None)

    return outputs.logits, outputs.past_key_values, elapsed


def select_cache_for_acceptance(
    *,
    past_key_values: Any,
    previous_length: int,
    accepted_indices: Optional[torch.Tensor],
    accept_length: int,
    device: torch.device,
) -> None:
    if accept_length <= 0:
        return
    if accepted_indices is None:
        accepted_positions = torch.arange(
            previous_length,
            previous_length + accept_length,
            device=device,
            dtype=torch.long,
        )
    else:
        accepted_positions = accepted_indices.to(device=device, dtype=torch.long) + previous_length
    keep_positions = torch.cat(
        [
            torch.arange(previous_length, device=device, dtype=torch.long),
            accepted_positions,
        ],
        dim=0,
    )
    if not hasattr(past_key_values, "select_positions_"):
        raise TypeError("DynamicCache is missing select_positions_; call install_dynamic_cache_extensions() first.")
    past_key_values.select_positions_(keep_positions)


def prefill_logit_tokens(input_ids, logits, reuse_config):
    logit_tokens = input_ids.squeeze(0)
    # A sparse prefill returns one logit row per selected prompt position.
    if logits.shape[1] != logit_tokens.numel():
        indices = reuse_config.get("imp_indices") if reuse_config is not None else None
        if indices is None or indices.numel() != logits.shape[1]:
            raise ValueError("Prefill logits must align with selected prompt positions.")
        logit_tokens = logit_tokens.index_select(0, indices.to(logit_tokens.device))
    return logit_tokens
