from __future__ import annotations

from typing import Any, Iterable, List, Tuple

import torch
import torch.nn.functional as F
from ..common import is_stop_token


def pad_path(path: List[int], length: int, pad_value: int = -2) -> List[int]:
    return path + [pad_value] * (length - len(path))


def top_p_filtering(logits: torch.Tensor, top_p: float = 0.0, filter_value: float = float("-inf")) -> torch.Tensor:
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0
    indices_to_remove = sorted_indices_to_remove.scatter(
        dim=1,
        index=sorted_indices,
        src=sorted_indices_to_remove,
    )
    logits[indices_to_remove] = filter_value
    return logits


def generate_draft_tree(
    logits: torch.Tensor,
    ac: Any,
    pad_token_id: int,
    *,
    top_p: float = 0.0,
    temperature: float = 0.0,
    max_num_draft: int = 64,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    next_token_logits = logits[:, -1, :]
    if top_p == 0:
        next_token = torch.argmax(next_token_logits, dim=-1)
    else:
        if not 0 < top_p < 1:
            raise ValueError("top_p should be between 0.0 and 1.0")
        next_token_logits = next_token_logits / (temperature if temperature > 0 else 1.0)
        filtered_logits = top_p_filtering(next_token_logits, top_p=top_p)
        next_token = torch.multinomial(F.softmax(filtered_logits, dim=-1), num_samples=1).squeeze(0)

    buf = ac.retrieve(int(next_token.item()), max_num_draft, False)
    candidates = buf.candidates
    tree_candidates = buf.tree_candidates
    tree_attn_mask = buf.attn_mask
    tree_position_ids = buf.position_ids
    retrieve_indices = buf.retrieve_indices
    if len(tree_candidates) <= 1:
        candidates = [[int(next_token.item()), int(pad_token_id)]]
        tree_candidates = [int(next_token.item()), int(pad_token_id)]
        tree_attn_mask = [[1, 0], [1, 1]]
        tree_position_ids = [0, 1]
        retrieve_indices = [[0, 1]]

    max_depth = max(len(candidate) for candidate in candidates)
    candidates = [pad_path(candidate, max_depth, -1) for candidate in candidates]

    seq_len = max(len(indices) for indices in retrieve_indices)
    retrieve_indices = [pad_path(indices, seq_len, -1) for indices in retrieve_indices]

    return (
        torch.tensor(candidates, device=device, dtype=torch.long),
        torch.tensor(tree_candidates, device=device, dtype=torch.long),
        torch.tensor(tree_attn_mask, device=device, dtype=torch.long),
        torch.tensor(tree_position_ids, device=device, dtype=torch.long),
        torch.tensor(retrieve_indices, device="cpu", dtype=torch.long),
    )


def get_nucleus_posterior_mask(
    logits: torch.Tensor,
    candidates: torch.Tensor,
    temperature: float,
    top_p: float,
) -> torch.Tensor:
    logits = logits[:, :-1] / temperature
    n_samples, n_tokens = logits.shape[0], logits.shape[1]
    logits = logits.reshape(n_samples * n_tokens, -1)

    probs = F.softmax(logits, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    sorted_indices_to_remove = cum_probs > top_p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0
    indices_to_remove = sorted_indices_to_remove.scatter(
        dim=1,
        index=sorted_indices,
        src=sorted_indices_to_remove,
    )
    logits[indices_to_remove] = float("-inf")
    sampled_tokens = torch.multinomial(F.softmax(logits, dim=-1), 1).to(device=candidates.device)
    sampled_tokens = sampled_tokens.view(n_samples, n_tokens)
    return (candidates[:, 1:] == sampled_tokens).int()


def evaluate_posterior(
    logits: torch.Tensor,
    candidates: torch.Tensor,
    temperature: float,
    top_p: float = 0.8,
) -> Tuple[torch.Tensor, int]:
    if temperature <= 0:
        posterior_mask = (candidates[:, 1:] == torch.argmax(logits[:, :-1], dim=-1).to(candidates.device)).int()
    elif top_p > 0:
        if not 0 < top_p < 1:
            raise ValueError("top_p should be between 0.0 and 1.0")
        posterior_mask = get_nucleus_posterior_mask(logits, candidates, temperature, top_p)
    else:
        raise NotImplementedError("RACER sampling requires top_p > 0 when temperature > 0")

    candidates_accept_length = torch.cumprod(posterior_mask, dim=1).sum(dim=1)
    accept_length = int(candidates_accept_length.max().item())
    if accept_length == 0:
        best_candidate = torch.tensor(0, dtype=torch.long, device=candidates.device)
    else:
        best_candidate = torch.argmax(candidates_accept_length).to(torch.long)
    return best_candidate, accept_length


def truncate_accept_length_at_stop(
    candidates: torch.Tensor,
    best_candidate: torch.Tensor,
    accept_length: int,
    stop_list: Iterable[int],
) -> int:
    best_candidate_idx = int(best_candidate.item())
    candidate_prefix = candidates[best_candidate_idx, : accept_length + 1]
    for index, token_id in enumerate(candidate_prefix):
        if is_stop_token(int(token_id.item()), stop_list):
            return index
    return int(accept_length)


def update_dynamic_cache_for_acceptance(
    *,
    input_ids: torch.Tensor,
    past_key_values: Any,
    candidates: torch.Tensor,
    best_candidate: torch.Tensor,
    accept_length: int,
    retrieve_indices: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prev_input_len = int(input_ids.shape[1])
    best_candidate_idx = int(best_candidate.item())
    accepted_tokens = candidates[best_candidate_idx, : accept_length + 1].to(input_ids.device)
    selected_tree_indices = retrieve_indices[best_candidate_idx, : accept_length + 1].to(device=input_ids.device)
    selected_tree_indices = selected_tree_indices[selected_tree_indices >= 0]
    keep_positions = torch.cat(
        [
            torch.arange(prev_input_len, device=input_ids.device, dtype=torch.long),
            selected_tree_indices.to(torch.long) + prev_input_len,
        ],
        dim=0,
    )

    if not hasattr(past_key_values, "select_positions_"):
        raise TypeError("DynamicCache is missing select_positions_; call install_dynamic_cache_extensions() first.")
    past_key_values.select_positions_(keep_positions)

    input_ids = torch.cat([input_ids, accepted_tokens.view(1, -1)], dim=-1)
    return input_ids, accepted_tokens, keep_positions
