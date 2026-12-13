from __future__ import annotations

import copy
from typing import Any, Optional


def install_model_patch(model_type: str) -> None:
    import transformers
    from packaging.version import Version

    if Version(transformers.__version__).release != (4, 57, 1):
        raise RuntimeError(
            f"MAReuse model patches require transformers 4.57.1 (installed {transformers.__version__})."
        )
    if model_type == "llama":
        from transformers.models.llama import modeling_llama
        from .llama import llama_457 as patch

        modeling_llama.LlamaAttention.forward = patch.LlamaAttention_Forward
        modeling_llama.LlamaForCausalLM.forward = patch.LlamaForCausalLM_Forward
        modeling_llama.LlamaModel.forward = patch.LlamaModel_Forward
        modeling_llama.LlamaDecoderLayer.forward = patch.LlamaDecoderLayer_Forward
    elif model_type == "qwen2":
        from transformers.models.qwen2 import modeling_qwen2
        from .qwen2 import qwen2_457 as patch

        modeling_qwen2.Qwen2Attention.forward = patch.Qwen2Attention_Forward
        modeling_qwen2.Qwen2ForCausalLM.forward = patch.Qwen2ForCausalLM_Forward
        modeling_qwen2.Qwen2Model.forward = patch.Qwen2Model_Forward
        modeling_qwen2.Qwen2DecoderLayer.forward = patch.Qwen2DecoderLayer_Forward
    else:
        raise ValueError(f"Unsupported model_type {model_type!r}. Use a Llama or Qwen2/Qwen2.5 checkpoint.")


def install_dynamic_cache_extensions() -> None:
    from transformers.cache_utils import DynamicCache
    import torch

    if getattr(DynamicCache, "_msalab_extensions_installed", False):
        return

    class _LayerTensorList:
        def __init__(self, cache: DynamicCache, attr: str):
            self.cache = cache
            self.attr = attr

        def __len__(self) -> int:
            return len(getattr(self.cache, "layers", []))

        def __iter__(self):
            for idx in range(len(self)):
                yield self[idx]

        def __getitem__(self, idx: int):
            return getattr(self.cache.layers[idx], self.attr, None)

        def __setitem__(self, idx: int, value: Any) -> None:
            layer = self.cache.layers[idx]
            setattr(layer, self.attr, value)
            if hasattr(layer, "is_initialized"):
                layer.is_initialized = bool(isinstance(value, torch.Tensor) and value.numel() > 0)
            if hasattr(layer, "dtype") and isinstance(value, torch.Tensor):
                layer.dtype = value.dtype
            if hasattr(layer, "device") and isinstance(value, torch.Tensor):
                layer.device = value.device
            if hasattr(layer, "cumulative_length") and isinstance(value, torch.Tensor):
                layer.cumulative_length = value.shape[-2]

    def _get_key_cache_compat(cache: DynamicCache):
        if hasattr(cache, "layers"):
            return _LayerTensorList(cache, "keys")
        return getattr(cache, "_msalab_key_cache", [])

    def _set_key_cache_compat(cache: DynamicCache, values: Any) -> None:
        if hasattr(cache, "layers"):
            for idx, value in enumerate(values):
                if idx >= len(cache.layers):
                    break
                _LayerTensorList(cache, "keys")[idx] = value
            return
        cache._msalab_key_cache = values

    def _get_value_cache_compat(cache: DynamicCache):
        if hasattr(cache, "layers"):
            return _LayerTensorList(cache, "values")
        return getattr(cache, "_msalab_value_cache", [])

    def _set_value_cache_compat(cache: DynamicCache, values: Any) -> None:
        if hasattr(cache, "layers"):
            for idx, value in enumerate(values):
                if idx >= len(cache.layers):
                    break
                _LayerTensorList(cache, "values")[idx] = value
            return
        cache._msalab_value_cache = values

    def _is_layered_cache(cache: DynamicCache) -> bool:
        return hasattr(cache, "layers")

    def _get_layer_count(cache: DynamicCache) -> int:
        if _is_layered_cache(cache):
            return len(cache.layers)
        return len(getattr(cache, "key_cache", []))

    def _get_layer_kv(cache: DynamicCache, idx: int):
        if _is_layered_cache(cache):
            layer = cache.layers[idx]
            return getattr(layer, "keys", None), getattr(layer, "values", None)
        key_cache = getattr(cache, "key_cache", [])
        value_cache = getattr(cache, "value_cache", [])
        key = key_cache[idx] if idx < len(key_cache) else None
        value = value_cache[idx] if idx < len(value_cache) else None
        return key, value

    def _set_layer_kv(cache: DynamicCache, idx: int, key: Any, value: Any) -> None:
        if _is_layered_cache(cache):
            layer = cache.layers[idx]
            layer.keys = key
            layer.values = value
            if hasattr(layer, "is_initialized"):
                layer.is_initialized = bool(isinstance(key, torch.Tensor) and key.numel() > 0)
            if hasattr(layer, "dtype") and isinstance(key, torch.Tensor):
                layer.dtype = key.dtype
            if hasattr(layer, "device") and isinstance(key, torch.Tensor):
                layer.device = key.device
            if hasattr(layer, "cumulative_length") and isinstance(key, torch.Tensor):
                layer.cumulative_length = key.shape[-2]
            return
        cache.key_cache[idx] = key
        cache.value_cache[idx] = value

    def _layer_is_empty(tensor: Any) -> bool:
        if tensor is None:
            return True
        if isinstance(tensor, list):
            return len(tensor) == 0
        if isinstance(tensor, torch.Tensor):
            return tensor.numel() == 0 or tensor.shape[-2] == 0
        return False

    def _layer_length(tensor: Any) -> int:
        if isinstance(tensor, torch.Tensor) and tensor.ndim >= 2:
            return int(tensor.shape[-2])
        return 0

    def _stack_cache_tensors(cache: DynamicCache):
        layer_count = _get_layer_count(cache)
        if layer_count == 0:
            return None
        keys = []
        values = []
        for idx in range(layer_count):
            key, value = _get_layer_kv(cache, idx)
            if not isinstance(key, torch.Tensor) or not isinstance(value, torch.Tensor):
                return None
            keys.append(key)
            values.append(value)
        if not keys:
            return None
        try:
            return torch.stack(keys), torch.stack(values)
        except RuntimeError:
            return None

    def _assign_stack_to_cache(cache: DynamicCache, key_stack: torch.Tensor, value_stack: torch.Tensor) -> None:
        layer_count = _get_layer_count(cache)
        if _is_layered_cache(cache):
            if layer_count != key_stack.shape[0]:
                raise ValueError("Layer count mismatch while assigning stacked cache tensors.")
            for idx in range(layer_count):
                layer = cache.layers[idx]
                layer.keys = key_stack[idx]
                layer.values = value_stack[idx]
                if hasattr(layer, "is_initialized"):
                    layer.is_initialized = key_stack[idx].shape[-2] > 0
                if hasattr(layer, "dtype"):
                    layer.dtype = key_stack[idx].dtype
                if hasattr(layer, "device"):
                    layer.device = key_stack[idx].device
                if hasattr(layer, "cumulative_length"):
                    layer.cumulative_length = key_stack[idx].shape[-2]
            return
        cache.key_cache = list(key_stack)
        cache.value_cache = list(value_stack)

    def _safe_seq_len(cache: DynamicCache) -> int:
        getter = getattr(cache, "get_seq_length", None)
        if callable(getter):
            try:
                length = getter()
            except TypeError:
                length = getter(0)
            if length is not None:
                return int(length)
        for idx in range(_get_layer_count(cache)):
            key, _ = _get_layer_kv(cache, idx)
            if not _layer_is_empty(key):
                return _layer_length(key)
        return 0

    def _set_seen_tokens(cache: DynamicCache, length: int) -> None:
        try:
            setattr(cache, "_seen_tokens", int(length))
        except Exception:
            pass

    def _copy_cache(cache: DynamicCache) -> DynamicCache:
        new_cache = type(cache)()
        if _is_layered_cache(cache):
            new_cache.layers = []
            for idx in range(len(cache.layers)):
                original_layer = cache.layers[idx]
                cloned_layer = copy.deepcopy(original_layer)
                if hasattr(cloned_layer, "keys") and isinstance(cloned_layer.keys, torch.Tensor):
                    cloned_layer.keys = cloned_layer.keys.clone()
                if hasattr(cloned_layer, "values") and isinstance(cloned_layer.values, torch.Tensor):
                    cloned_layer.values = cloned_layer.values.clone()
                new_cache.layers.append(cloned_layer)
        else:
            new_cache.key_cache = []
            new_cache.value_cache = []
            for idx in range(len(cache.key_cache)):
                key, value = cache.key_cache[idx], cache.value_cache[idx]
                new_cache.key_cache.append(key.clone() if isinstance(key, torch.Tensor) else key)
                new_cache.value_cache.append(value.clone() if isinstance(value, torch.Tensor) else value)
        if hasattr(cache, "_seen_tokens"):
            _set_seen_tokens(new_cache, getattr(cache, "_seen_tokens"))
        return new_cache

    def _normalize_indices(cache: DynamicCache, start: Optional[int], end: Optional[int]):
        seq_len = _safe_seq_len(cache)
        if start is None:
            start = 0
        elif start < 0:
            start = seq_len + start
        if end is None:
            end = seq_len
        elif end < 0:
            end = seq_len + end
        start = max(0, min(seq_len, start))
        end = max(0, min(seq_len, end))
        return start, end

    def _slice_inplace(cache: DynamicCache, start: Optional[int], end: Optional[int]) -> DynamicCache:
        start, end = _normalize_indices(cache, start, end)
        if start >= end:
            for idx in range(_get_layer_count(cache)):
                key, value = _get_layer_kv(cache, idx)
                empty_key = key[..., :0, :].clone() if isinstance(key, torch.Tensor) else key
                empty_value = value[..., :0, :].clone() if isinstance(value, torch.Tensor) else value
                _set_layer_kv(cache, idx, empty_key, empty_value)
            _set_seen_tokens(cache, 0)
            return cache

        stacked = _stack_cache_tensors(cache)
        if stacked is not None:
            key_stack, value_stack = stacked
            slice_start = min(start, key_stack.shape[-2])
            slice_end = min(end, key_stack.shape[-2])
            if slice_end <= slice_start:
                new_key_stack = key_stack[..., :0, :].clone()
                new_value_stack = value_stack[..., :0, :].clone()
            else:
                new_key_stack = key_stack[..., slice_start:slice_end, :].clone()
                new_value_stack = value_stack[..., slice_start:slice_end, :].clone()
            _assign_stack_to_cache(cache, new_key_stack, new_value_stack)
        else:
            for idx in range(_get_layer_count(cache)):
                key, value = _get_layer_kv(cache, idx)
                if _layer_is_empty(key):
                    continue
                current_len = _layer_length(key)
                slice_start = min(start, current_len)
                slice_end = min(end, current_len)
                if slice_end <= slice_start:
                    new_key = key[..., :0, :].clone()
                    new_value = value[..., :0, :].clone()
                else:
                    new_key = key[..., slice_start:slice_end, :].clone()
                    new_value = value[..., slice_start:slice_end, :].clone()
                _set_layer_kv(cache, idx, new_key, new_value)
        _set_seen_tokens(cache, end - start)
        return cache

    def _slice_functional(cache: DynamicCache, start: Optional[int], end: Optional[int]) -> DynamicCache:
        return _slice_inplace(_copy_cache(cache), start, end)

    def _concat_inplace(cache: DynamicCache, others: Any) -> DynamicCache:
        if others is None:
            return cache
        if not isinstance(others, list):
            others = [others]
        valid_others = [other for other in others if other is not None]
        if not valid_others:
            return cache

        if _safe_seq_len(cache) == 0:
            base = valid_others[0]
            remainder = valid_others[1:]
            copied_base = _copy_cache(base)
            if _is_layered_cache(cache):
                cache.layers = copied_base.layers
            else:
                cache.key_cache = copied_base.key_cache
                cache.value_cache = copied_base.value_cache
            _set_seen_tokens(cache, _safe_seq_len(copied_base))
            valid_others = remainder
            if not valid_others:
                return cache

        layer_count = _get_layer_count(cache)
        for other in valid_others:
            if _get_layer_count(other) != layer_count:
                raise ValueError("Layer count mismatch while concatenating KV cache tensors.")
            for idx in range(layer_count):
                base_key, base_value = _get_layer_kv(cache, idx)
                other_key, other_value = _get_layer_kv(other, idx)
                if _layer_is_empty(other_key):
                    continue
                if _layer_is_empty(base_key):
                    new_key = other_key.clone() if isinstance(other_key, torch.Tensor) else other_key
                    new_value = other_value.clone() if isinstance(other_value, torch.Tensor) else other_value
                else:
                    new_key = torch.cat([base_key, other_key], dim=-2)
                    new_value = torch.cat([base_value, other_value], dim=-2)
                _set_layer_kv(cache, idx, new_key, new_value)
        _set_seen_tokens(cache, _safe_seq_len(cache))
        return cache

    def _select_positions_inplace(cache: DynamicCache, positions: Any) -> DynamicCache:
        if not isinstance(positions, torch.Tensor):
            positions = torch.as_tensor(positions, dtype=torch.long)
        positions = positions.to(dtype=torch.long)
        new_length = int(positions.numel())
        if new_length == 0:
            return _slice_inplace(cache, 0, 0)

        for idx in range(_get_layer_count(cache)):
            key, value = _get_layer_kv(cache, idx)
            if _layer_is_empty(key):
                continue
            layer_positions = positions.to(device=key.device)
            new_key = key.index_select(-2, layer_positions).clone()
            new_value = value.index_select(-2, layer_positions.to(device=value.device)).clone()
            _set_layer_kv(cache, idx, new_key, new_value)
        _set_seen_tokens(cache, new_length)
        return cache

    DynamicCache.copy = lambda self: _copy_cache(self)
    DynamicCache.slice_ = lambda self, start=None, end=None: _slice_inplace(self, start, end)
    DynamicCache.slice = lambda self, start=None, end=None: _slice_functional(self, start, end)
    DynamicCache.concat_ = lambda self, others=None: _concat_inplace(self, others)
    DynamicCache.select_positions_ = lambda self, positions: _select_positions_inplace(self, positions)
    DynamicCache.key_cache = property(_get_key_cache_compat, _set_key_cache_compat)
    DynamicCache.value_cache = property(_get_value_cache_compat, _set_value_cache_compat)
    DynamicCache._msalab_extensions_installed = True
