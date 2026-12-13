"""Qwen2 monkey patch for Transformers 4.57.x."""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple, Union

import torch
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.utils import logging
from transformers.models.qwen2.modeling_qwen2 import (
    ALL_ATTENTION_FUNCTIONS,
    apply_rotary_pos_emb,
    eager_attention_forward,
    create_causal_mask,
    create_sliding_window_causal_mask,
)

from MyAgent.models.reuse_masks import build_spec_tree_causal_mask, create_new_mask
from MyAgent.models.reuse_utils import prefill_selection_layers, select_recompute_indices

logger = logging.get_logger(__name__)


def Qwen2ForCausalLM_Forward(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
    logits_to_keep: Union[int, torch.Tensor] = 0,
    reuse_config: Optional[dict] = None,
    **kwargs,
) -> Union[Tuple, CausalLMOutputWithPast]:
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=return_dict,
        cache_position=cache_position,
        reuse_config=reuse_config,
        **kwargs,
    )

    hidden_states = outputs[0]
    slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    logits = self.lm_head(hidden_states[:, slice_indices, :])

    loss = None
    if labels is not None:
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

    if not return_dict:
        output = (logits,) + outputs[1:]
        return (loss,) + output if loss is not None else output

    return CausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
    )


def Qwen2Model_Forward(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
    reuse_config: Optional[dict] = None,
    **flash_attn_kwargs,
) -> Union[Tuple, BaseModelOutputWithPast]:
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    use_cache = use_cache if use_cache is not None else self.config.use_cache
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if self.gradient_checkpointing and self.training and use_cache:
        logger.warning_once(
            "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
        )
        use_cache = False

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if use_cache and past_key_values is None:
        past_key_values = DynamicCache(config=self.config)

    if cache_position is None:
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
        )

    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)

    sliding_mask = None
    speculative_verify = flash_attn_kwargs.pop("speculative_verify", False)
    spec_tree_mask = getattr(self, "spec_tree_mask", None)
    if spec_tree_mask is not None:
        causal_mask = build_spec_tree_causal_mask(
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            past_key_values=past_key_values,
            tree_mask=spec_tree_mask,
        )
    elif speculative_verify and self.config._attn_implementation == "sdpa":
        # A sequence is a single-branch tree. Keep an explicit suffix-aligned
        # mask for cached multi-token verification, never upper-left causal.
        length = inputs_embeds.shape[1]
        linear_tree = torch.ones((1, 1, length, length), device=inputs_embeds.device,
                                 dtype=torch.bool).tril()
        causal_mask = build_spec_tree_causal_mask(
            attention_mask=attention_mask, inputs_embeds=inputs_embeds,
            cache_position=cache_position, past_key_values=past_key_values,
            tree_mask=linear_tree,
        )
    elif (
        self.config._attn_implementation == "eager"
        and reuse_config is not None
        and reuse_config.get("decode", False) is False
    ):
        sequence_length = inputs_embeds.shape[1]
        min_dtype = torch.finfo(inputs_embeds.dtype).min
        causal_mask = torch.full(
            (sequence_length, sequence_length),
            fill_value=min_dtype,
            dtype=inputs_embeds.dtype,
            device=inputs_embeds.device,
        )
        causal_mask = torch.triu(causal_mask, diagonal=1)
        causal_mask = causal_mask[None, None, :, :].expand(inputs_embeds.shape[0], 1, -1, -1)
    elif isinstance(attention_mask, dict):
        causal_mask = attention_mask["full_attention"]
        sliding_mask = attention_mask.get("sliding_attention")
    else:
        mask_kwargs = {
            "config": self.config,
            "input_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache_position": cache_position,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }
        causal_mask = create_causal_mask(**mask_kwargs)
        if self.has_sliding_layers:
            sliding_mask = create_sliding_window_causal_mask(**mask_kwargs)

    hidden_states = inputs_embeds
    full_position_ids = position_ids.clone()
    position_embeddings = self.rotary_emb(hidden_states, full_position_ids)

    self.reuse_config = reuse_config
    config = reuse_config or {}
    filter_layer = int(config.get("try_layer", 7))
    capture_layer = filter_layer - 2 if config.get("_capture_try_hidden_states") else None
    selection_layers = prefill_selection_layers(config)

    all_hidden_states = () if output_hidden_states else None
    all_self_attns = () if output_attentions else None

    for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
        if selection_layers:
            if i in selection_layers:
                config["check"] = "checking"
                config["mask"] = None
            elif i > selection_layers[0]:
                config["check"] = "postchecking"
            else:
                config["check"] = None

        # Restore the full sequence before the deeper selection pass.
        if (
            selection_layers
            and config.get("reuse") == "try"
            and i == filter_layer - 1
            and config.get("try_input_hidden_states") is not None
        ):
            important_hidden_states = hidden_states
            hidden_states = self.reuse_config["try_input_hidden_states"].clone()
            imp_indices = self.reuse_config.get("imp_indices")
            if (
                hidden_states.shape[0] != important_hidden_states.shape[0]
                or hidden_states.shape[-1] != important_hidden_states.shape[-1]
            ):
                raise ValueError(
                    "try_input_hidden_states must match the current hidden_states batch and hidden dimensions."
                )
            if imp_indices is not None:
                if important_hidden_states.shape[1] != imp_indices.numel():
                    raise ValueError(
                        "Reduced hidden_states length must match the number of important indices."
                    )
                hidden_states[:, imp_indices, :] = important_hidden_states
            position_ids = full_position_ids
            config["check"] = None
            self.reuse_config["mask"] = None

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        layer_mask = (
            sliding_mask
            if sliding_mask is not None and decoder_layer.attention_type == "sliding_attention"
            else causal_mask
        )
        if self.gradient_checkpointing and self.training:
            layer_outputs, self.reuse_config = self._gradient_checkpointing_func(
                decoder_layer.__call__,
                hidden_states,
                layer_mask,
                position_ids,
                past_key_values,
                output_attentions,
                use_cache,
                cache_position,
                position_embeddings,
                self.reuse_config,
            )
        else:
            layer_outputs, self.reuse_config = decoder_layer(
                hidden_states,
                attention_mask=layer_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                reuse_config=self.reuse_config,
                **flash_attn_kwargs,
            )

        hidden_states = layer_outputs[0]
        if i == capture_layer:
            config["_captured_try_hidden_states"] = hidden_states.detach().clone()
        if i in selection_layers:
            position_ids = config["imp_indices"].unsqueeze(0)

        if output_attentions:
            all_self_attns += (layer_outputs[1],)

    hidden_states = self.norm(hidden_states)

    if output_hidden_states:
        all_hidden_states += (hidden_states,)

    output = BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=past_key_values if use_cache else None,
        hidden_states=all_hidden_states,
        attentions=all_self_attns,
    )
    return output if return_dict else output.to_tuple()


def Qwen2DecoderLayer_Forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    output_attentions: Optional[bool] = False,
    use_cache: Optional[bool] = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    reuse_config: Optional[dict] = None,
    **kwargs,
):
    residual = hidden_states

    hidden_states = self.input_layernorm(hidden_states)

    hidden_states, self_attn_weights = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        output_attentions=output_attentions,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        reuse_config=reuse_config,
        **kwargs,
    )
    if reuse_config and reuse_config.get("decode", False) is False:
        check_state = reuse_config.get("check")
        if check_state == "checking":
            residual = residual[:, reuse_config["imp_indices"], :]
    hidden_states = residual + hidden_states

    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states

    outputs = (hidden_states,)
    if output_attentions:
        outputs += (self_attn_weights,)

    return outputs, reuse_config


def Qwen2Attention_Forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    cache_position: Optional[torch.LongTensor] = None,
    reuse_config: Optional[dict] = None,
    **kwargs,
):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    reuse_prefill = (
        reuse_config is not None
        and reuse_config.get("reuse") in {"try", "blend", "epic"}
        and not reuse_config.get("decode", False)
    )
    if reuse_prefill and position_ids is not None:
        gather_index = position_ids.unsqueeze(-1).expand(-1, -1, cos.shape[-1])
        cos = torch.gather(cos, dim=1, index=gather_index)
        sin = torch.gather(sin, dim=1, index=gather_index)

    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    key_old = None
    value_old = None

    if reuse_prefill:
        check_state = reuse_config.get("check")

        if check_state and past_key_values is not None:
            if self.layer_idx < len(past_key_values.key_cache):
                key_old = past_key_values.key_cache[self.layer_idx]
                value_old = past_key_values.value_cache[self.layer_idx]
            if isinstance(key_old, torch.Tensor):
                key_old = key_old.clone()
            if isinstance(value_old, torch.Tensor):
                value_old = value_old.clone()

        if (
            check_state == "checking"
            and isinstance(value_old, torch.Tensor)
            and isinstance(key_old, torch.Tensor)
        ):
            top_indices = select_recompute_indices(reuse_config, value_states, value_old)
            query_states = query_states[:, :, top_indices, :]
            reuse_config["imp_indices"] = top_indices

        if (
            check_state == "postchecking"
            and isinstance(key_old, torch.Tensor)
            and isinstance(value_old, torch.Tensor)
            and reuse_config.get("imp_indices") is not None
        ):
            imp_indices = reuse_config["imp_indices"]
            key_old[:, :, imp_indices, :] = key_states
            value_old[:, :, imp_indices, :] = value_states
            key_states = key_old
            value_states = value_old

    if not reuse_prefill:
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)
    else:
        if past_key_values is None:
            raise ValueError("KV reuse requires past_key_values; set use_cache=True.")
        past_key_values.key_cache[self.layer_idx] = key_states
        past_key_values.value_cache[self.layer_idx] = value_states

    attention_interface: Callable = eager_attention_forward
    if self.config._attn_implementation != "eager":
        if self.config._attn_implementation == "sdpa" and kwargs.get("output_attentions", False):
            logger.warning_once(
                "`torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. "
                'Falling back to eager attention. This warning can be removed using the argument '
                '`attn_implementation="eager"` when loading the model.'
            )
        else:
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

    if reuse_prefill:
        check_state = reuse_config.get("check")
        if check_state:
            if reuse_config["mask"] is None:
                reuse_config["mask"] = create_new_mask(
                    query_states,
                    key_states,
                    reuse_config["imp_indices"],
                )
            attention_mask = reuse_config["mask"]

    sliding_window = self.sliding_window

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=sliding_window,
        **kwargs,
    )
    if reuse_config is None or reuse_config.get("decode", False):
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    else:
        attn_output = attn_output.reshape(attn_output.shape[0], attn_output.shape[1], -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights
