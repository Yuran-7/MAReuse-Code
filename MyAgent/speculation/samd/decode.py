from __future__ import annotations

import threading
import time
from typing import Any, Dict, Iterable, Optional, Tuple

import torch

from ..common import (
    is_stop_token, model_dtype, model_input_device, prefill, prefill_logit_tokens,
    select_cache_for_acceptance, set_spec_tree_mask, sync_cuda, truncate_at_stop,
)
from ..collab.automaton import CandidateType
from ..collab.utils import OptionalTensor, SamdGenerationConfig, eval_posterior, gen_candidates
from .automaton import Automaton
from .config import LEN_THRESHOLD, N_PREDICTS, TOP_P, TREE_PATH

_AUTOMATA: Dict[Tuple[int, torch.device, torch.dtype, int, int, str], Automaton] = {}
_AUTOMATON_LOCK = threading.Lock()


def _get_automaton(model: Any, device: torch.device, dtype: torch.dtype) -> Automaton:
    tree_key = "" if TREE_PATH is None else str(TREE_PATH)
    key = (id(model), device, dtype, N_PREDICTS, LEN_THRESHOLD, tree_key)
    with _AUTOMATON_LOCK:
        ac = _AUTOMATA.get(key)
        if ac is None:
            ac = Automaton(
                n_predicts=N_PREDICTS,
                len_threshold=LEN_THRESHOLD,
                tree_path=TREE_PATH,
                dtype=dtype,
                device=str(device),
            )
            _AUTOMATA[key] = ac
        return ac


@torch.no_grad()
def samd_decode(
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
        raise ValueError("SAMD currently only supports batch size 1")
    reuse_mode = "" if reuse_config is None else str(reuse_config.get("reuse", "")).strip().lower()
    if reuse_mode not in {"", "epic", "try", "blend"}:
        raise NotImplementedError(f"Unsupported SAMD execution mode: {reuse_mode}")

    device = model_input_device(model)
    dtype = model_dtype(model)
    input_ids = input_ids.to(device)
    prompt_len = int(input_ids.shape[1])
    attention_mask = input.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    position_ids = input.get("position_ids")
    if position_ids is None:
        position_ids = torch.arange(prompt_len, dtype=torch.long, device=device).unsqueeze(0)
    else:
        position_ids = position_ids.to(device)

    runtime_temperature = 0.0 if temperature is None or temperature <= 1e-5 else float(temperature)
    gen_config = SamdGenerationConfig(
        max_steps=max_new_tokens,
        max_new_tokens=max_new_tokens,
        max_cache_len=prompt_len + max_new_tokens + N_PREDICTS + 4,
        greedy=runtime_temperature <= 0,
        temperature=runtime_temperature,
        top_p=TOP_P if runtime_temperature > 0 else 0.0,
    )
    initial_past_key_values = input.get("past_key_values")
    ac = _get_automaton(model, device, dtype)
    ac.reset()
    tree_attn_mask = ac.tree_attn_mask.to(device)
    tree_position_ids = ac.tree_position_ids.to(device)
    tree_retrieve_indices = ac.tree_retrieve_indices.to(device)
    gen_config.max_cache_len = prompt_len + max_new_tokens + ac.max_num_draft + 4

    timing: Dict[str, Any] = {"ttft": 0.0, "decode_time": 0.0}
    logits, past_key_values, prefill_time = prefill(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        past_key_values=initial_past_key_values,
        position_ids=position_ids,
        reuse_config=reuse_config,
    )
    timing["ttft"] = prefill_time
    timing["decode_time"] += prefill_time
    ac.update_retrieval(input_ids.squeeze(0))
    logit_tokens = prefill_logit_tokens(input_ids, logits, reuse_config)
    ac.update_logits(logit_tokens, logits.squeeze(0))

    next_token_logits = logits[:, -1, :]
    sample_p = next_token_logits if gen_config.greedy else torch.softmax(next_token_logits, dim=-1)
    generated_tokens = []
    returned_token_count = 0
    accept_lengths = []
    captured_hidden_state_steps = []
    stopped_by_stop_token = False

    while returned_token_count < max_new_tokens:
        if int(input_ids.shape[1]) + ac.max_num_draft >= gen_config.max_cache_len:
            break

        candidates = gen_candidates(
            sample_p,
            tree_retrieve_indices,
            ac,
            gen_config,
            device,
        )
        previous_length = int(input_ids.shape[1])
        if candidates.type == CandidateType.sequence:
            decode_position_ids = torch.arange(
                0,
                candidates.tokens.shape[1],
                dtype=torch.long,
                device=device,
            ).unsqueeze(0) + previous_length
            tree_mask_for_forward = None
        else:
            decode_position_ids = tree_position_ids + previous_length
            tree_mask_for_forward = tree_attn_mask

        set_spec_tree_mask(model, tree_mask_for_forward)
        sync_cuda()
        step_start = time.perf_counter()
        try:
            outputs = model(
                input_ids=candidates.tokens,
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
        if candidates.type == CandidateType.sequence:
            candidate_logits = tree_logits
            candidate_indices = OptionalTensor(None)
        else:
            candidate_logits = tree_logits.squeeze(0)[tree_retrieve_indices]
            candidate_indices = OptionalTensor(tree_retrieve_indices)

        best_candidate, accept_length, sample_p = eval_posterior(
            candidate_logits,
            candidates.candidate_tokens,
            gen_config,
        )
        accept_length_int = int(accept_length.item() if hasattr(accept_length, "item") else accept_length)
        if candidates.type == CandidateType.tree:
            valid_index_count = int(
                (tree_retrieve_indices[int(best_candidate.item())] >= 0).sum().item()
            )
            accept_length_int = min(accept_length_int, valid_index_count)
        candidate_tokens = candidates.candidate_tokens[int(best_candidate.item())][:accept_length_int]
        remaining_tokens = max_new_tokens - returned_token_count
        candidate_tokens = candidate_tokens[:remaining_tokens]
        accepted_tokens = truncate_at_stop(candidate_tokens, stop_list)
        accept_length_int = int(accepted_tokens.numel())
        if accept_length_int <= 0:
            break

        captured_hidden_states = None
        if reuse_config is not None and reuse_config.get("_capture_try_hidden_states"):
            captured_hidden_states = reuse_config.pop("_captured_try_hidden_states", None)

        selected_indices = candidate_indices.apply(
            lambda item: item[int(best_candidate.item())][:accept_length_int]
        ).data
        if selected_indices is not None:
            selected_indices = selected_indices[selected_indices >= 0]

        past_key_values = outputs.past_key_values
        select_cache_for_acceptance(
            past_key_values=past_key_values,
            previous_length=previous_length,
            accepted_indices=selected_indices,
            accept_length=accept_length_int,
            device=device,
        )
        input_ids = torch.cat([input_ids, accepted_tokens.view(1, -1).to(device)], dim=-1)
        ac.update_retrieval(accepted_tokens)
        ac.update_logits(candidates.tokens.squeeze(0), tree_logits.squeeze(0))
        accept_lengths.append(accept_length_int)

        if captured_hidden_states is not None:
            if selected_indices is None:
                hidden_indices = torch.arange(accept_length_int, device=captured_hidden_states.device)
            else:
                hidden_indices = selected_indices.to(captured_hidden_states.device)
            captured_hidden_state_steps.append(captured_hidden_states.index_select(1, hidden_indices))

        for token_id in accepted_tokens.detach().cpu().tolist():
            returned_token_count += 1
            if is_stop_token(int(token_id), stop_list):
                stopped_by_stop_token = True
                break
            generated_tokens.append(int(token_id))

        if stopped_by_stop_token:
            break
        if int(past_key_values.get_seq_length()) != int(input_ids.shape[1]):
            raise RuntimeError(
                "SAMD cache length mismatch: "
                f"cache={int(past_key_values.get_seq_length())}, input_ids={int(input_ids.shape[1])}"
            )
        if returned_token_count >= max_new_tokens:
            break

    output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    token_ids = torch.tensor([generated_tokens], dtype=torch.long, device=device)
    response_hidden_states = None
    if captured_hidden_state_steps:
        kept_length = token_ids.shape[-1]
        response_hidden_states = torch.cat(captured_hidden_state_steps, dim=1)[:, :kept_length, :].contiguous()

    timing["samd_step_count"] = len(accept_lengths)
    timing["accept_lengths"] = accept_lengths
    decode_state = {
        "input_ids": input_ids[:, -1:],
        "past_key_values": past_key_values,
        "position_ids": torch.tensor([[input_ids.shape[-1]]], dtype=torch.long, device=device),
    }
    return output_text, token_ids, decode_state, response_hidden_states, timing
