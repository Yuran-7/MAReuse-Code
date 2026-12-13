"""Token configuration and history helpers for local generation."""

from __future__ import annotations

from typing import Any, List, Optional

from MyAgent.settings import settings
from .utils import should_use_collab


def build_stop_list(model: Any, tokenizer: Any, *, standard_decode: bool = False) -> List[int]:
    if not standard_decode and settings.spec_decode != "none":
        # tokenizer的eos_token_id只有一个token: 128009，也即<|eot_id|>，对于qwen，eos_token_id是151645，也即<|im_end|>
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        return [] if eos_token_id is None else [int(eos_token_id)]

    stop_list: List[int] = []
    if hasattr(model, "generation_config") and hasattr(model.generation_config, "eos_token_id"):
        eos_ids = model.generation_config.eos_token_id  # llama是[128001, 128008, 128009]，qwen是[151645, 151643]
        if isinstance(eos_ids, int):
            stop_list.append(eos_ids)
        elif isinstance(eos_ids, list):
            stop_list.extend(eos_ids)
    if not stop_list:   # stop_list为[]，会进入
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if eos_token_id is not None:
            stop_list.append(int(eos_token_id))
    return stop_list


def get_pad_token_id(tokenizer: Any) -> Optional[int]:
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    return pad_token_id if pad_token_id is not None else getattr(tokenizer, "eos_token_id", None)


def stage_collab_global_history(
    *,
    model: Any,
    tokens: Any,
    agent_role: Optional[str],
    agent_name: Optional[str],
) -> None:
    if not should_use_collab():
        return

    from MyAgent.speculation.collab import stage_global_history_tokens

    stage_global_history_tokens(model, tokens, agent_role, agent_name)
