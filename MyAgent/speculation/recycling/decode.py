from __future__ import annotations

import time
from typing import Any, Dict, Iterable, Optional, Tuple

import torch

from .config import OUTPUT_ID_TOPK, TREE_VERSION
from .utils import (
    ensure_recycling_adj_matrix,
    prepare_tree_data,
    prepare_tree_input_ids,
    select_best_path,
    truncate_positions_at_stop,
)
from ..common import model_input_device, prefill, set_spec_tree_mask, sync_cuda
from ..collab.tree_template import choose_tree_template


@torch.no_grad()
def recycling_decode(
    model: Any,
    tokenizer: Any,
    input: Dict[str, Any],
    stop_list: Iterable[int],
    max_new_tokens: int,
    reuse_config: Optional[Dict[str, Any]] = None,
    temperature: float = 0.0,
) -> Tuple[str, torch.Tensor, Dict[str, Any], Optional[torch.Tensor], Dict[str, Any]]:
    if temperature is not None and float(temperature) > 1e-5:
        raise NotImplementedError("Recycling supports only greedy decoding.")

    input_ids = input["input_ids"].clone()
    if input_ids.shape[0] != 1:
        raise ValueError("Recycling currently only supports batch size 1")
    reuse_mode = "" if reuse_config is None else str(reuse_config.get("reuse", "")).strip().lower()
    if reuse_mode not in {"", "epic", "blend", "try"}:
        raise NotImplementedError(f"Unsupported Recycling execution mode: {reuse_mode}")

    device = model_input_device(model)
    input_ids = input_ids.to(device)
    prompt_len = int(input_ids.shape[1])
    model_input = dict(input)
    model_input["input_ids"] = input_ids
    if model_input.get("attention_mask") is not None:
        model_input["attention_mask"] = model_input["attention_mask"].to(device)
    if model_input.get("position_ids") is None:
        model_input["position_ids"] = torch.arange(prompt_len, dtype=torch.long, device=device).unsqueeze(0)
    else:
        model_input["position_ids"] = model_input["position_ids"].to(device)

    tree_template = choose_tree_template(TREE_VERSION)
    tree_attn_mask, tree_position_ids, search_path, father_index, candidate_index, deep_split = prepare_tree_data(
        tree_template,
        device,
    )
    tree_mask = tree_attn_mask.view(1, 1, tree_attn_mask.shape[0], tree_attn_mask.shape[1])
    vocab_size = int(getattr(model.config, "vocab_size", getattr(tokenizer, "vocab_size", 0)))
    adj_matrix = ensure_recycling_adj_matrix(
        model,
        vocab_size=vocab_size,
        output_id_topk=OUTPUT_ID_TOPK,
        device=device,
    )

    timing: Dict[str, Any] = {"ttft": 0.0, "decode_time": 0.0}
    logits, past_key_values, prefill_time = prefill(
        model=model,
        input_ids=input_ids, attention_mask=model_input.get("attention_mask"),
        position_ids=model_input["position_ids"], past_key_values=model_input.get("past_key_values"),
        reuse_config=reuse_config,
    )
    timing["ttft"] = prefill_time
    timing["decode_time"] += prefill_time

    next_token_logits = logits[:, -1, :]
    generated_tokens = []
    returned_token_count = 0
    accept_lengths = []
    captured_hidden_state_steps = []
    stopped_by_stop_token = False
    root_token = torch.argmax(next_token_logits, dim=-1).to(device=device)

    while returned_token_count < max_new_tokens:
        previous_length = int(input_ids.shape[1])
        remaining_tokens = max_new_tokens - returned_token_count
        if remaining_tokens <= 0:
            break

        tree_input_ids = prepare_tree_input_ids(
            root_token,
            adj_matrix,
            father_index,
            candidate_index,
            deep_split,
            OUTPUT_ID_TOPK,
        )
        decode_position_ids = (tree_position_ids + previous_length).view(1, -1)

        set_spec_tree_mask(model, tree_mask)
        sync_cuda()
        step_start = time.perf_counter()
        try:
            outputs = model(
                input_ids=tree_input_ids,
                position_ids=decode_position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
                logits_to_keep=0,
                reuse_config=reuse_config,
                speculative_verify=True,
            )
        finally:
            set_spec_tree_mask(model, None)
        sync_cuda()
        timing["decode_time"] += time.perf_counter() - step_start

        tree_logits = outputs.logits
        index_path, _ = select_best_path(
            tree_input_ids=tree_input_ids,
            tree_logits=tree_logits,
            search_path=search_path,
        )
        index_path, accepted_tokens, stopped_by_stop_token = truncate_positions_at_stop(
            positions=index_path.to(device=device, dtype=torch.long),
            tree_input_ids=tree_input_ids,
            stop_list=stop_list,
            max_tokens=remaining_tokens,
        )
        accept_length = int(accepted_tokens.numel())
        if accept_length <= 0:
            break

        captured_hidden_states = None
        if reuse_config is not None and reuse_config.get("_capture_try_hidden_states"):
            captured_hidden_states = reuse_config.pop("_captured_try_hidden_states", None)

        past_key_values = outputs.past_key_values
        keep_positions = torch.cat(
            [
                torch.arange(previous_length, dtype=torch.long, device=device),
                index_path + previous_length,
            ],
            dim=0,
        )
        if not hasattr(past_key_values, "select_positions_"):
            raise TypeError("DynamicCache is missing select_positions_; call install_dynamic_cache_extensions() first.")
        past_key_values.select_positions_(keep_positions)
        input_ids = torch.cat([input_ids, accepted_tokens.view(1, -1).to(device)], dim=-1)
        accept_lengths.append(accept_length)

        if captured_hidden_states is not None:
            captured_hidden_state_steps.append(
                captured_hidden_states.index_select(1, index_path.to(captured_hidden_states.device))
            )

        topk = torch.topk(tree_logits, k=OUTPUT_ID_TOPK, dim=-1)[1][0]
        adj_matrix[tree_input_ids.squeeze(0)] = topk

        for token_id in accepted_tokens.detach().cpu().tolist():
            returned_token_count += 1
            if int(token_id) in {int(item) for item in stop_list if item is not None}:
                stopped_by_stop_token = True
                break
            generated_tokens.append(int(token_id))

        if stopped_by_stop_token or returned_token_count >= max_new_tokens:
            break
        actual_cache_length = int(past_key_values.get_seq_length())
        if actual_cache_length != int(input_ids.shape[1]):
            raise RuntimeError(
                "Recycling cache length mismatch: "
                f"cache={actual_cache_length}, input_ids={int(input_ids.shape[1])}"
            )

        next_root_pos = int(index_path[-1].item())
        next_root_logits = tree_logits[:, next_root_pos, :]
        root_token = torch.argmax(next_root_logits, dim=-1).to(device=device)

    output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    token_ids = torch.tensor([generated_tokens], dtype=torch.long, device=device)
    response_hidden_states = None
    if captured_hidden_state_steps:
        kept_length = token_ids.shape[-1]
        response_hidden_states = torch.cat(captured_hidden_state_steps, dim=1)[:, :kept_length, :].contiguous()

    timing["recycling_step_count"] = len(accept_lengths)
    timing["accept_lengths"] = accept_lengths
    decode_state = {
        "input_ids": input_ids[:, -1:],
        "past_key_values": past_key_values,
        "position_ids": torch.tensor([[input_ids.shape[-1]]], dtype=torch.long, device=device),
    }
    return output_text, token_ids, decode_state, response_hidden_states, timing
