"""Attention masks shared by the Llama and Qwen2 forward passes."""
from typing import Optional

import torch
from transformers.cache_utils import Cache


def create_new_mask(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    imp_indices: torch.Tensor,
) -> torch.Tensor:
    batch_size = query_states.shape[0]
    q_len = query_states.shape[2]
    k_len = key_states.shape[2]
    device = query_states.device
    dtype = query_states.dtype

    imp_indices = imp_indices.to(device=device, dtype=torch.long).view(-1)
    if imp_indices.numel() != q_len:
        raise ValueError(
            f"imp_indices length ({imp_indices.numel()}) must match query length ({q_len})."
        )

    key_positions = torch.arange(k_len, device=device).view(1, 1, 1, k_len)
    visible = key_positions <= imp_indices.view(1, 1, q_len, 1)

    mask = torch.full(
        (batch_size, 1, q_len, k_len),
        torch.finfo(dtype).min,
        dtype=dtype,
        device=device,
    )
    mask.masked_fill_(visible, 0)
    return mask


def build_spec_tree_causal_mask(
    *,
    attention_mask: Optional[torch.Tensor],
    inputs_embeds: torch.Tensor,
    cache_position: torch.Tensor,
    past_key_values: Optional[Cache],
    tree_mask: torch.Tensor,
) -> torch.Tensor:
    if tree_mask.dim() != 4:
        raise ValueError("Speculative tree_mask must be 4D.")

    batch_size = inputs_embeds.shape[0]
    sequence_length = inputs_embeds.shape[1]
    tree_len = tree_mask.shape[-1]
    if sequence_length != tree_len or tree_mask.shape[-2] != tree_len:
        raise ValueError(
            f"Speculative tree_mask shape {tuple(tree_mask.shape)} must match query length {sequence_length}."
        )

    past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
    target_length = past_seen_tokens + sequence_length
    dtype = inputs_embeds.dtype
    device = inputs_embeds.device
    min_dtype = torch.finfo(dtype).min

    causal_mask = torch.full(
        (sequence_length, target_length),
        fill_value=min_dtype,
        dtype=dtype,
        device=device,
    )
    if sequence_length != 1:
        causal_mask = torch.triu(causal_mask, diagonal=1)
    causal_mask *= torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
    causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)

    if attention_mask is not None:
        if attention_mask.dim() == 4:
            causal_mask = attention_mask.to(device=device, dtype=dtype).clone()
        else:
            causal_mask = causal_mask.clone()
            mask_length = min(attention_mask.shape[-1], target_length)
            padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[
                :, None, None, :mask_length
            ].to(device=device)
            padding_mask = padding_mask == 0
            causal_mask[:, :, :, :mask_length] = causal_mask[
                :, :, :, :mask_length
            ].masked_fill(padding_mask, min_dtype)

    tree_mask = tree_mask.to(device=device)
    causal_mask = causal_mask.clone()
    tree_region = causal_mask[:, :, :, past_seen_tokens:target_length]
    tree_region.masked_fill_(tree_mask == 0, min_dtype)
    return causal_mask
