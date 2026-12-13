from __future__ import annotations

import threading
import time
from typing import Any, Dict, Iterable, Optional, Tuple

import torch

from .config import MAX_BREADTH, MAX_NODES, MAX_NUM_DRAFT, NGRAM, SAMPLING_TOP_P
from .utils import (
    evaluate_posterior,
    generate_draft_tree,
    is_stop_token,
    truncate_accept_length_at_stop,
    update_dynamic_cache_for_acceptance,
)
from ..common import model_input_device, prefill, prefill_logit_tokens, set_spec_tree_mask, sync_cuda
from .automaton import Automaton

_AUTOMATON_LOCK = threading.Lock()


def _get_automaton(model):
    with _AUTOMATON_LOCK:
        ac = getattr(model, "_racer_automaton", None)
        if ac is None:
            ac = Automaton(MAX_NODES)
            ac.init_logits(model.config.vocab_size, MAX_BREADTH)
            model._racer_automaton = ac
        return ac


def _update_automaton_from_prompt(
    ac: Any, input_ids: torch.Tensor, logits: torch.Tensor, reuse_config: Optional[Dict[str, Any]] = None
) -> None:
    with _AUTOMATON_LOCK:
        if MAX_BREADTH > 0:
            adj_topk = torch.topk(logits, k=MAX_BREADTH, dim=-1)[1][0].detach().cpu().tolist()
            logit_tokens = prefill_logit_tokens(input_ids, logits, reuse_config)
            ac.update(logit_tokens.detach().cpu().tolist(), adj_topk)

        if NGRAM > 0:
            prompt_len = int(input_ids.shape[1])
            prompt_tokens = input_ids[0].detach().cpu().tolist()
            for start in range(prompt_len):
                end = start + NGRAM
                if end > prompt_len:
                    break
                ac.insert(prompt_tokens[start:end])
            ac.build()


def _update_automaton_after_accept(
    ac: Any,
    *,
    input_ids: torch.Tensor,
    tree_candidates: torch.Tensor,
    tree_logits: torch.Tensor,
    accept_length: int,
) -> None:
    with _AUTOMATON_LOCK:
        if MAX_BREADTH > 0: # 更新邻接矩阵
            adj_topk = torch.topk(tree_logits, k=MAX_BREADTH, dim=-1)[1][0].detach().cpu().tolist()
            ac.update(tree_candidates.detach().cpu().tolist(), adj_topk)

        if NGRAM > 0:   # 更新ac自动机
            for offset in range(1 + int(accept_length)):
                start = -NGRAM - offset
                end = -offset if offset != 0 else None
                if abs(start) > int(input_ids.shape[1]):
                    break
                ac.insert(input_ids[0, start:end].detach().cpu().tolist())
            if accept_length > 0:
                ac.trans_tokens(input_ids[0, -accept_length:].detach().cpu().tolist())


@torch.no_grad()
def racer_decode(
    model: Any,
    tokenizer: Any,
    input: Dict[str, Any],
    stop_list: Iterable[int],
    max_new_tokens: int,
    reuse_config: Optional[Dict[str, Any]] = None,
    temperature: float = 0.0,
) -> Tuple[str, torch.Tensor, Dict[str, Any], Optional[torch.Tensor], Dict[str, Any]]:
    input_ids = input["input_ids"].clone()
    if input_ids.shape[0] != 1:
        raise ValueError("RACER currently only supports batch size 1")

    device = model_input_device(model)
    input_ids = input_ids.to(device)
    model_input = dict(input)
    model_input["input_ids"] = input_ids
    if model_input.get("position_ids") is None:
        model_input["position_ids"] = torch.arange(
            input_ids.shape[-1],
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)

    runtime_temperature = 0.0 if temperature is None or temperature <= 1e-5 else float(temperature)
    top_p = 0.0 if runtime_temperature <= 0 else SAMPLING_TOP_P
    stop_list = [int(item) for item in stop_list if item is not None]
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_token_id is None:
        pad_token_id = 0

    timing = {"ttft": 0.0, "decode_time": 0.0}
    logits, past_key_values, prefill_time = prefill(
        model=model,
        input_ids=input_ids, attention_mask=model_input.get("attention_mask"),
        position_ids=model_input["position_ids"], past_key_values=model_input.get("past_key_values"),
        reuse_config=reuse_config,
    )
    timing["ttft"] = prefill_time
    timing["decode_time"] += prefill_time

    ac = _get_automaton(model)
    _update_automaton_from_prompt(ac, input_ids, logits, reuse_config)

    generated_tokens = []
    returned_token_count = 0
    stopped_by_stop_token = False
    captured_hidden_state_steps = []
    accept_lengths = []

    while returned_token_count < max_new_tokens:
        current_max_num_draft = MAX_NUM_DRAFT
        if current_max_num_draft <= 0:
            break

        with _AUTOMATON_LOCK:
            (
                candidates,
                tree_candidates,
                tree_attn_mask,
                tree_position_ids,
                retrieve_indices,
            ) = generate_draft_tree(
                logits=logits,
                ac=ac,
                pad_token_id=int(pad_token_id),
                top_p=top_p,
                temperature=runtime_temperature,
                max_num_draft=current_max_num_draft,
                device=device,
            )

        tree_input_ids = tree_candidates.view(1, -1)
        tree_position_ids = (tree_position_ids + input_ids.shape[1]).view(1, -1)
        tree_mask = tree_attn_mask.view(1, 1, tree_attn_mask.shape[0], tree_attn_mask.shape[1])

        set_spec_tree_mask(model, tree_mask)
        sync_cuda()
        step_start = time.perf_counter()
        try:
            tree_outputs = model(
                input_ids=tree_input_ids,
                past_key_values=past_key_values,
                position_ids=tree_position_ids,
                use_cache=True,
                return_dict=True,
                logits_to_keep=0,
                reuse_config=reuse_config,
                speculative_verify=True,
            )
        finally:
            set_spec_tree_mask(model, None)
        sync_cuda()
        step_time = time.perf_counter() - step_start
        timing["decode_time"] += step_time

        tree_logits = tree_outputs.logits
        path_logits = tree_logits[0, retrieve_indices.to(tree_logits.device)]
        best_candidate, accept_length = evaluate_posterior(
            path_logits,
            candidates,
            runtime_temperature,
            top_p,
        )
        # accept_length counts tokens after the root, which is also committed.
        accept_length = min(accept_length, max_new_tokens - returned_token_count - 1)
        accept_length = truncate_accept_length_at_stop(
            candidates,
            best_candidate,
            accept_length,
            stop_list,
        )
        captured_hidden_states = None
        if reuse_config is not None and reuse_config.get("_capture_try_hidden_states"):
            captured_hidden_states = reuse_config.pop("_captured_try_hidden_states", None)

        past_key_values = tree_outputs.past_key_values
        previous_length = int(input_ids.shape[1])
        input_ids, accepted_tokens, _ = update_dynamic_cache_for_acceptance(
            input_ids=input_ids,
            past_key_values=past_key_values,
            candidates=candidates,
            best_candidate=best_candidate,
            accept_length=accept_length,
            retrieve_indices=retrieve_indices,
        )
        accepted_token_count = int(accepted_tokens.numel())
        accept_lengths.append(accepted_token_count)
        if captured_hidden_states is not None:
            selected_indices = retrieve_indices[int(best_candidate.item()), : accept_length + 1]
            selected_indices = selected_indices[selected_indices >= 0].to(captured_hidden_states.device)
            captured_hidden_state_steps.append(captured_hidden_states.index_select(1, selected_indices))

        for token_id in accepted_tokens.detach().cpu().tolist():
            returned_token_count += 1
            if is_stop_token(int(token_id), stop_list):
                stopped_by_stop_token = True
                break
            generated_tokens.append(int(token_id))

        expected_cache_length = int(input_ids.shape[1])
        actual_cache_length = int(past_key_values.get_seq_length())
        if actual_cache_length != expected_cache_length and not stopped_by_stop_token:
            raise RuntimeError(
                f"RACER cache length mismatch: cache={actual_cache_length}, input_ids={expected_cache_length}"
            )

        _update_automaton_after_accept(
            ac,
            input_ids=input_ids,
            tree_candidates=tree_candidates,
            tree_logits=tree_logits,
            accept_length=accept_length,
        )

        if actual_cache_length != expected_cache_length:
            input_ids = input_ids[:, :actual_cache_length]
            break

        logits = path_logits[None, int(best_candidate.item()), accept_length : accept_length + 1]
        if stopped_by_stop_token:
            break
        if input_ids.shape[1] <= previous_length:
            break

    output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    token_ids = torch.tensor([generated_tokens], dtype=torch.long, device=input_ids.device)
    timing["racer_step_count"] = len(accept_lengths)
    timing["accept_lengths"] = accept_lengths

    response_hidden_states = None
    if captured_hidden_state_steps:
        kept_length = token_ids.shape[-1]
        response_hidden_states = torch.cat(captured_hidden_state_steps, dim=1)[:, :kept_length, :].contiguous()

    decode_state = {
        "input_ids": input_ids[:, -1:],
        "past_key_values": past_key_values,
        "position_ids": torch.tensor(
            [[input_ids.shape[-1]]],
            dtype=torch.long,
            device=input_ids.device,
        ),
    }
    return output_text, token_ids, decode_state, response_hidden_states, timing
