from __future__ import annotations

from typing import Any, Iterable, List, Tuple

import torch
from ..common import is_stop_token


def prepare_tree_data(
    template: List[List[int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
    tree_len = len(template) + 1
    tree_attn_mask = torch.zeros((tree_len, tree_len), dtype=torch.long, device=device)
    tree_position_ids = torch.zeros((tree_len,), dtype=torch.long, device=device)
    tree_attn_mask[:, 0] = 1
    search_path: List[List[int]] = []
    father_index = [-1]
    candidate_index = [-1]
    deep_split: List[int] = []

    for node_pos, node in enumerate(template):
        tree_depth = len(node)
        tree_index = int(node[-1])
        father_index.append(0 if tree_depth == 1 else template.index(node[:-1]) + 1)
        candidate_index.append(tree_index)
        tree_position_ids[node_pos + 1] = tree_depth
        if tree_depth != int(tree_position_ids[node_pos].item()):
            deep_split.append(node_pos + 1)

        current_path = [0]
        tree_attn_mask[node_pos + 1, node_pos + 1] = 1
        for prev_pos in range(node_pos):
            if template[prev_pos] == node[: len(template[prev_pos])]:
                tree_attn_mask[node_pos + 1, prev_pos + 1] = 1
                current_path.append(prev_pos + 1)
        current_path.append(node_pos + 1)

        for path_len in range(1, len(current_path)):
            prefix = current_path[:path_len]
            if prefix in search_path:
                search_path.remove(prefix)
        search_path.append(current_path)

    deep_split.append(tree_len)
    pad_len = len(template[-1]) + 1
    padded_search_path = [path + [-1] * (pad_len - len(path)) for path in search_path]
    return (
        tree_attn_mask,
        tree_position_ids,
        torch.tensor(padded_search_path, dtype=torch.long, device=device),
        torch.tensor(father_index, dtype=torch.long, device=device),
        torch.tensor(candidate_index, dtype=torch.long, device=device),
        deep_split,
    )


def prepare_tree_input_ids(
    root_token: torch.Tensor,
    adj_matrix: torch.Tensor,
    father_index: torch.Tensor,
    candidate_index: torch.Tensor,
    deep_split: List[int],
    output_id_topk: int,
) -> torch.Tensor:
    tree_input_ids = torch.zeros_like(father_index, dtype=torch.long, device=root_token.device)
    tree_input_ids[0] = root_token.view(-1)[0]
    flat_adj_matrix = adj_matrix.view(-1)
    for layer in range(len(deep_split) - 1):
        start = deep_split[layer]
        end = deep_split[layer + 1]
        parent_tokens = tree_input_ids[father_index[start:end]]
        flat_indices = parent_tokens * output_id_topk + candidate_index[start:end]
        tree_input_ids[start:end] = flat_adj_matrix[flat_indices]
    return tree_input_ids.unsqueeze(0)


def ensure_recycling_adj_matrix(
    model: Any,
    *,
    vocab_size: int,
    output_id_topk: int,
    device: torch.device,
) -> torch.Tensor:
    adj_matrix = getattr(model, "recycling_adj_matrix", None)
    if (
        not isinstance(adj_matrix, torch.Tensor)
        or adj_matrix.shape != (int(vocab_size), int(output_id_topk))
        or adj_matrix.device != device
    ):
        adj_matrix = torch.zeros(
            (int(vocab_size), int(output_id_topk)),
            dtype=torch.long,
            device=device,
            requires_grad=False,
        )
        setattr(model, "recycling_adj_matrix", adj_matrix)
    return adj_matrix


def select_best_path(
    *,
    tree_input_ids: torch.Tensor,
    tree_logits: torch.Tensor,
    search_path: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    input_paths = tree_input_ids[0][search_path]
    input_paths = input_paths.clone()
    input_paths[search_path == -1] = -100
    model_tokens = torch.argmax(tree_logits, dim=-1)
    output_paths = model_tokens[0][search_path]
    reward = torch.cumprod(input_paths[:, 1:].eq(output_paths[:, :-1]), dim=-1).sum(dim=-1)
    accept_len = int(1 + reward.max().item())
    best_path_index = torch.argmax(reward, dim=-1).to(torch.long)
    return search_path[best_path_index][:accept_len], accept_len


def truncate_positions_at_stop(
    *,
    positions: torch.Tensor,
    tree_input_ids: torch.Tensor,
    stop_list: Iterable[int],
    max_tokens: int,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    positions = positions[:max_tokens]
    accepted_tokens = torch.index_select(tree_input_ids, dim=1, index=positions).view(-1)
    stopped = False
    for idx, token_id in enumerate(accepted_tokens.detach().cpu().tolist()):
        if is_stop_token(int(token_id), stop_list):
            accepted_tokens = accepted_tokens[: idx + 1]
            positions = positions[: idx + 1]
            stopped = True
            break
    return positions, accepted_tokens, stopped
