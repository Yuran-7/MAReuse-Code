from __future__ import annotations

import threading
import time
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import torch

from ..common import (
    is_stop_token, model_dtype, model_input_device, prefill, prefill_logit_tokens,
    select_cache_for_acceptance, set_spec_tree_mask, sync_cuda, truncate_at_stop,
)
from .config import (
    ENABLE_TOKEN_RECYCLE,
    FIXED_LOCAL_ANCHOR_LEN,
    FIXED_LOCAL_CANDIDATE_BUDGET,
    GLOBAL_RETRIEVER,
    LEN_THRESHOLD,
    LOCAL_RETRIEVER,
    N_PREDICTS,
    RECORD_GLOBAL_HISTORY,
    TOP_P,
    TRACE_DRAFT,
    TREE_PATH,
)
from .automaton import Automaton, CandidateType
from .utils import OptionalTensor, SamdGenerationConfig, eval_posterior, gen_candidates

_AUTOMATA: Dict[Tuple[int, torch.device, torch.dtype, int, int, str, str, str, int, int, bool], Automaton] = {}
_AUTOMATON_LOCK = threading.Lock()


def _get_automaton(model: Any, device: torch.device, dtype: torch.dtype) -> Automaton:
    tree_key = "" if TREE_PATH is None else str(TREE_PATH)
    key = (
        id(model),
        device,
        dtype,
        N_PREDICTS,
        LEN_THRESHOLD,
        tree_key,
        str(GLOBAL_RETRIEVER),
        str(LOCAL_RETRIEVER),
        FIXED_LOCAL_ANCHOR_LEN,
        FIXED_LOCAL_CANDIDATE_BUDGET,
        ENABLE_TOKEN_RECYCLE,
    )
    with _AUTOMATON_LOCK:
        ac = _AUTOMATA.get(key)
        if ac is None:
            ac = Automaton(
                n_predicts=N_PREDICTS,
                len_threshold=LEN_THRESHOLD,
                tree_path=TREE_PATH,
                dtype=dtype,
                device=str(device),
                global_retriever=str(GLOBAL_RETRIEVER),
                local_retriever=str(LOCAL_RETRIEVER),
                fixed_local_anchor_len=FIXED_LOCAL_ANCHOR_LEN,
                fixed_local_candidate_budget=FIXED_LOCAL_CANDIDATE_BUDGET,
                enable_token_recycle=ENABLE_TOKEN_RECYCLE,
            )
            _AUTOMATA[key] = ac
        return ac


def set_cached_default_tree_template(tree_template, *, label: str = "online") -> int:
    with _AUTOMATON_LOCK:
        automata = list(_AUTOMATA.values())
    for ac in automata:
        ac.set_default_token_recycle_template(tree_template, label=label)
    return len(automata)


def seed_global_few_shot_texts(
    model: Any,
    tokenizer: Any,
    role_texts: Mapping[str, str],
) -> None:
    if not role_texts:
        return

    device = model_input_device(model)
    dtype = model_dtype(model)
    ac = _get_automaton(model, device, dtype)
    seeded_roles = getattr(ac, "_msalab_seeded_global_roles", None)
    if seeded_roles is None:
        seeded_roles = set()
        setattr(ac, "_msalab_seeded_global_roles", seeded_roles)

    for role, text in role_texts.items():
        normalized_role = str(role).strip()
        if not normalized_role or normalized_role in seeded_roles:
            continue
        few_shot_text = str(text)
        if not few_shot_text.strip():
            seeded_roles.add(normalized_role)
            continue
        seed_ids = tokenizer(
            few_shot_text,
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids.squeeze(0).to(device)
        ac.seed_global(seed_ids, role=normalized_role)
        seeded_roles.add(normalized_role)


def prepare_local_question_seed(
    model: Any,
    tokenizer: Any,
    task: Any,
    prefix: str,
) -> None:
    task_text = str(task)
    device = model_input_device(model)
    dtype = model_dtype(model)
    ac = _get_automaton(model, device, dtype)
    local_key = (str(prefix), task_text)
    if getattr(ac, "_msalab_local_seed_key", None) == local_key:
        return

    ac.reset_local()
    question_ids = tokenizer(
        f"{prefix}{task_text}",
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids.squeeze(0).to(device)
    ac.seed_local(question_ids)
    setattr(ac, "_msalab_local_seed_key", local_key)


def normalize_global_role(role: Optional[str], agent_name: Optional[str] = None) -> str:
    if str(agent_name or "").strip() == "FinalDecision":
        return "final"
    role_text = str(role or "").strip()
    if role_text == "Top Decision-Maker":
        return "final"
    return role_text or "default"


def stage_global_history_tokens(
    model: Any,
    tokens: Any,
    role: Optional[str],
    agent_name: Optional[str] = None,
) -> None:
    if not RECORD_GLOBAL_HISTORY:
        return
    tokens_list = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens or [])
    if not tokens_list:
        return
    device = model_input_device(model)
    dtype = model_dtype(model)
    ac = _get_automaton(model, device, dtype)
    ac.stage_global(tokens_list, role=normalize_global_role(role, agent_name))


def commit_global_history(model: Any) -> float:
    device = model_input_device(model)
    dtype = model_dtype(model)
    ac = _get_automaton(model, device, dtype)
    sync_cuda()
    start = time.perf_counter()
    ac.commit_global()
    sync_cuda()
    return max(0.0, time.perf_counter() - start)


@torch.no_grad()
def collab_decode(
    model: Any,
    tokenizer: Any,
    input: Dict[str, Any],
    stop_list: Iterable[int],
    max_new_tokens: int,
    reuse_config: Optional[Dict[str, Any]] = None,
    temperature: float = 0.0,
    global_role: Optional[str] = None,
) -> Tuple[str, torch.Tensor, Dict[str, Any], Optional[torch.Tensor], Dict[str, Any]]:
    input_ids = input["input_ids"].clone()
    if input_ids.shape[0] != 1:
        raise ValueError("COLLAB currently only supports batch size 1")
    reuse_mode = "" if reuse_config is None else str(reuse_config.get("reuse", "")).strip().lower()
    if reuse_mode not in {"", "try", "blend", "epic"}:
        raise NotImplementedError(f"Unsupported COLLAB execution mode: {reuse_mode}")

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
    if global_role is not None:
        ac.set_global_role(global_role)
    ac.reset()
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
    ac.observe_retrieval(input_ids.squeeze(0))
    logit_tokens = prefill_logit_tokens(input_ids, logits, reuse_config)
    ac.update_logits(logit_tokens, logits.squeeze(0))

    next_token_logits = logits[:, -1, :]
    sample_p = next_token_logits if gen_config.greedy else torch.softmax(next_token_logits, dim=-1)
    generated_tokens = []
    global_history_tokens = []
    returned_token_count = 0
    accept_lengths = []
    draft_trace = []
    collab_global_lookup_time = 0.0
    collab_global_lookup_count = 0
    captured_hidden_state_steps = []
    stopped_by_stop_token = False
    step = 0

    while returned_token_count < max_new_tokens:
        if int(input_ids.shape[1]) + ac.max_num_draft >= gen_config.max_cache_len:
            break

        candidates = gen_candidates(
            sample_p,
            ac.active_tree_retrieve_indices().to(device),
            ac,
            gen_config,
            device,
        )
        draft_info = dict(getattr(ac, "last_lookup_info", None) or {})
        collab_global_lookup_time += float(
            draft_info.get("global_lookup_time", 0.0) or 0.0
        )
        collab_global_lookup_count += int(
            draft_info.get("global_lookup_count", 0) or 0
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
            tree_attn_mask = ac.active_tree_attn_mask().to(device)
            tree_position_ids = ac.active_tree_position_ids().to(device)
            tree_retrieve_indices = ac.active_tree_retrieve_indices().to(device)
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
            tree_retrieve_indices = ac.active_tree_retrieve_indices().to(device)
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
        retrieval_tokens = candidates.candidate_tokens[int(best_candidate.item())][:accept_length_int]
        candidate_tokens = retrieval_tokens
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
        ac.update_retrieval(retrieval_tokens)
        ac.update_logits(candidates.tokens.squeeze(0), tree_logits.squeeze(0))
        ac.record_token_recycle_acceptance(accept_length_int)
        accept_lengths.append(accept_length_int)
        if TRACE_DRAFT and selected_indices is not None:
            source = draft_info.get("source", "")
            if source.startswith("token_recycle"):
                draft_trace.append({
                    "source": source,
                    "selected_path_indices": selected_indices.detach().cpu().tolist(),
                })

        if captured_hidden_states is not None:
            if selected_indices is None:
                hidden_indices = torch.arange(accept_length_int, device=captured_hidden_states.device)
            else:
                hidden_indices = selected_indices.to(captured_hidden_states.device)
            captured_hidden_state_steps.append(captured_hidden_states.index_select(1, hidden_indices))

        for token_id in accepted_tokens.detach().cpu().tolist():
            returned_token_count += 1
            global_history_tokens.append(int(token_id))
            if is_stop_token(int(token_id), stop_list):
                stopped_by_stop_token = True
                break
            generated_tokens.append(int(token_id))

        if stopped_by_stop_token:
            break
        if int(past_key_values.get_seq_length()) != int(input_ids.shape[1]):
            raise RuntimeError(
                "COLLAB cache length mismatch: "
                f"cache={int(past_key_values.get_seq_length())}, input_ids={int(input_ids.shape[1])}"
            )
        if returned_token_count >= max_new_tokens:
            break
        step += 1

    output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    token_ids = torch.tensor([generated_tokens], dtype=torch.long, device=device)
    response_hidden_states = None
    if captured_hidden_state_steps:
        kept_length = token_ids.shape[-1]
        response_hidden_states = torch.cat(captured_hidden_state_steps, dim=1)[:, :kept_length, :].contiguous()

    timing["collab_step_count"] = len(accept_lengths)
    timing["collab_global_lookup_time"] = collab_global_lookup_time
    timing["collab_global_lookup_count"] = collab_global_lookup_count
    timing["accept_lengths"] = accept_lengths
    if TRACE_DRAFT:
        timing["collab_draft_trace"] = draft_trace
    timing["global_history_token_ids"] = global_history_tokens
    decode_state = {
        "input_ids": input_ids[:, -1:],
        "past_key_values": past_key_values,
        "position_ids": torch.tensor([[input_ids.shape[-1]]], dtype=torch.long, device=device),
    }
    return output_text, token_ids, decode_state, response_hidden_states, timing
