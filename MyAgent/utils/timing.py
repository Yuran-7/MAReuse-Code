"""Timing helpers for local decoding and Hugging Face generation."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Dict, Tuple

import torch



def run_decode_with_wall_time(decode_func: Any, **kwargs: Any) -> Tuple[Any, Any, Any, Any, Dict[str, Any]]:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    decode_start = perf_counter()
    response, token_ids, decode_state, hidden_states, generation_timing = decode_func(**kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    generation_timing = dict(generation_timing)
    generation_timing["decode_time"] = perf_counter() - decode_start
    return response, token_ids, decode_state, hidden_states, generation_timing
