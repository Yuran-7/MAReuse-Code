from __future__ import annotations

import re
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

import torch

from .llm import LLM
from ..models import install_dynamic_cache_extensions
from ..settings import settings
from ..speculation import decoder_options, load_decoder
from ..utils import append_latency_record, decode, should_use_collab
from ..utils.generation import build_stop_list, get_pad_token_id, stage_collab_global_history
from ..utils.timing import run_decode_with_wall_time


@dataclass
class MergedReusePrompt:
    input_ids: Any
    kv: Any
    hidden_states: Optional[Any]
    placeholder_ids: List[str]
    prompt_token_count: int
    preprocess_latency: float


@dataclass
class ReuseGenerationResult:
    response: str
    response_token_ids: Any
    response_kv: Any
    response_hidden_states: Optional[Any]
    model_ttft: float
    decode_time: float
    generated_token_count: int
    collab_step_count: Optional[Any]
    collab_global_lookup_time: Optional[Any]
    collab_global_lookup_count: Optional[Any]
    accept_lengths: Optional[Any]
    collab_draft_trace: Optional[Any]
    global_history_token_ids: Optional[Any]
    backend_metrics: Dict[str, int]


class LLMChat(LLM):
    _shared_clients: Dict[str, Dict[str, Any]] = {}
    _shared_kv_cache_memory: Optional[Dict[str, Any]] = None
    _initialization: Dict[str, bool] = {}

    def __init__(
        self,
        model_name: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        recomp_ratio: float = 0.2,
        importance_metric: str = "l2",
        importance_source: str = "v",
        try_layer: int = 6,
        enable_thinking: Optional[bool] = None,
        blend_layer: int = 1,
        blend_agent1_full: bool = False,
        epic_sink_token_count: int = 16,
        agent1_full: bool = False,
    ):
        self.model_name = model_name
        self.max_tokens = max_tokens if max_tokens is not None else self.DEFAULT_MAX_TOKENS
        self.temperature = (
            temperature if temperature is not None else self.DEFAULT_TEMPERATURE
        )
        self.enable_thinking = enable_thinking
        self.recomp_ratio = float(recomp_ratio)
        self.importance_metric = str(importance_metric).strip().lower()
        self.importance_source = str(importance_source).strip().lower()
        if self.importance_source not in {"k", "v"}:
            raise ValueError(f"importance_source must be 'k' or 'v', got {importance_source!r}.")
        self.try_layer = int(try_layer)
        self.blend_layer = int(blend_layer)
        self.blend_agent1_full = blend_agent1_full or agent1_full
        self.epic_agent1_full = agent1_full
        self.epic_sink_token_count = epic_sink_token_count
        if self.epic_sink_token_count < 0:
            raise ValueError("EPIC sink token count must be nonnegative.")
        self.local_client = self._get_or_create_client(self.model_name) # 初始化的时候会加载模型

    @staticmethod
    def _backend_metrics(timing):
        return {key: timing[key] for key in ("recycling_step_count", "racer_step_count", "samd_step_count")
                if key in timing}

    def _capture_config(self, execution_mode: str) -> Dict[str, Any]:
        if execution_mode in {"blend", "epic"}:
            return {}
        return {
            "check": None,
            "_capture_try_hidden_states": True,
            "_captured_try_hidden_states": None,
            "try_layer": self.try_layer,
            "try_hidden_state_source": "try_layer-2",
        }

    @torch.inference_mode()
    def gen(
        self,
        messages: List[Dict[str, str]], # messages格式为[{"role": "system", "content": "xxx"}, {"role": "user", "content": "xxx"}]
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        execution_mode: str = "no",
        agent_id: Optional[Any] = None,
        task: Optional[Any] = None,
        input_prefix: str = "",
        include_assistant_answer_prefix: bool = False,
        output_dir: Optional[str] = None,
        agent_name: Optional[str] = None,
        agent_role: Optional[str] = None,
        standard_full_prefill: bool = False,
    ) -> str:
        client = self.local_client
        torch = client["torch"]
        tokenizer = client["tokenizer"]
        model = client["model"]
        pad_token_id = get_pad_token_id(tokenizer)
        agent1_full = (
            execution_mode == "try"
            or (execution_mode == "blend" and self.blend_agent1_full)
            or (execution_mode == "epic" and self.epic_agent1_full)
        )
        agent_full_recompute = (agent1_full and str(agent_id) == "1") or (
            standard_full_prefill and execution_mode in {"try", "blend", "epic"}
        )
        use_collab = not standard_full_prefill and should_use_collab()
        if use_collab:
            from MyAgent.prompt.gsm8k_prompt import GSM8K_FEW_SHOT_DATA
            from MyAgent.speculation.collab import (
                prepare_local_question_seed,
                seed_global_few_shot_texts,
            )

            if agent_name != "FinalDecision" and agent_role in GSM8K_FEW_SHOT_DATA:
                seed_global_few_shot_texts(
                    model,
                    tokenizer,
                    {str(agent_role): GSM8K_FEW_SHOT_DATA.get(str(agent_role), "")},
                )
            prepare_local_question_seed(model, tokenizer, task, input_prefix)

        if execution_mode != "no" and not agent_full_recompute:
            return self._gen_with_kv_reuse(
                tokenizer=tokenizer,
                model=model,
                agent_id=str(agent_id),
                task=str(task),
                input_prefix=input_prefix,
                max_tokens=max_tokens,
                temperature=temperature,
                output_dir=output_dir,
                agent_name=agent_name,
                agent_role=agent_role,
                reuse_config=self._build_reuse_config(execution_mode=execution_mode),
            )

        model_inputs = self._build_model_inputs(
            tokenizer,
            messages,
            include_assistant_answer_prefix=include_assistant_answer_prefix,
        )
        model_inputs = {key: value.to(model.device) for key, value in model_inputs.items()}
        prompt_token_count = model_inputs["input_ids"].shape[-1]

        runtime_temperature = (
            temperature if temperature is not None else self.temperature
        )
        stop_list = build_stop_list(model, tokenizer, standard_decode=standard_full_prefill)

        method = "none" if standard_full_prefill else settings.spec_decode
        decode_func = load_decoder(method)
        decode_kwargs = decoder_options(method, runtime_temperature, agent_role, agent_name)

        response, generated_token_ids, decode_state, _, generation_timing = run_decode_with_wall_time(
            decode_func,
            model=model,
            tokenizer=tokenizer,
            input={
                "input_ids": model_inputs["input_ids"],
                "attention_mask": model_inputs.get("attention_mask"),
                "past_key_values": None,
                "position_ids": torch.arange(
                    prompt_token_count,
                    dtype=torch.long,
                    device=model.device,
                ).unsqueeze(0),
                "pad_token_id": pad_token_id,
                "do_sample": runtime_temperature is not None and runtime_temperature > 1e-5,
                "temperature": runtime_temperature,
            },
            stop_list=stop_list,
            max_new_tokens=max_tokens if max_tokens is not None else self.max_tokens,
            **decode_kwargs,
        )
        ttft = float(generation_timing.get("ttft", 0.0))
        decode_time = float(generation_timing.get("decode_time", 0.0))
        generated_token_count = int(generated_token_ids.shape[-1])
        collab_step_count = generation_timing.get("collab_step_count")
        collab_global_lookup_time = generation_timing.get(
            "collab_global_lookup_time"
        )
        collab_global_lookup_count = generation_timing.get(
            "collab_global_lookup_count"
        )
        accept_lengths = generation_timing.get("accept_lengths")
        collab_draft_trace = generation_timing.get("collab_draft_trace")
        if should_use_collab():
            stage_collab_global_history(
                model=model,
                tokens=generation_timing.get("global_history_token_ids", generated_token_ids),
                agent_role=agent_role,
                agent_name=agent_name,
            )

        response = response.strip()
        response_cache_latency = 0.0
        if agent_full_recompute:
            if task is None:
                raise ValueError("Agent 1 full recompute requires a task for response KV caching.")
            cache_start = perf_counter()
            self.cache_response_text(task, agent_id, response, execution_mode=execution_mode)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            response_cache_latency = perf_counter() - cache_start

        latency_record = {
            "mode": execution_mode, "spec_decode": method,
            **self._backend_metrics(generation_timing),
            "agent_id": agent_id,
            "agent_name": agent_name,
            "agent_role": agent_role,
            "message": str(task) if task is not None else None,
            "ttft": float(ttft),
            "generation_ttft": float(ttft),
            "preprocess_latency": 0.0,
            "decode_time": decode_time,
            "generated_token_count": generated_token_count,
            "collab_step_count": collab_step_count,
            "collab_global_lookup_time": collab_global_lookup_time,
            "collab_global_lookup_count": collab_global_lookup_count,
            "accept_lengths": accept_lengths,
            "collab_draft_trace": collab_draft_trace,
            "tokens_per_second": (
                None if decode_time is None or float(decode_time) <= 0
                else generated_token_count / float(decode_time)
            ),
        }
        if agent_full_recompute:
            latency_record.update({
                "effective_mode": "no",
                "agent_full_recompute": True,
                "response_cache_latency": float(response_cache_latency),
            })
        append_latency_record(output_dir, latency_record)
        reported_token_count = generated_token_count
        if decode_func is decode:
            # Plain decode excludes the final uncached token from generated_token_ids.
            reported_token_count = int(decode_state["position_ids"][0, -1]) - (prompt_token_count - 1)
        self.last_generation_record = {
            **latency_record, "prompt_token_count": prompt_token_count,
            "generated_token_count": reported_token_count,
        }
        return response

    def _build_reuse_config(
        self,
        *,
        execution_mode: str,
    ) -> Optional[Dict[str, Any]]:
        mode_name = str(execution_mode).strip().lower()
        if mode_name in {"", "no"}:
            return None
        if mode_name == "epic":
            return {"reuse": mode_name, "epic_sink_token_count": self.epic_sink_token_count}
        if mode_name not in {"try", "blend"}:
            raise ValueError(f"Unsupported execution mode: {execution_mode}")
        config = {
            "reuse": mode_name, "check": None, "imp_indices": None, "mask": None,
            "recomp_ratio": self.recomp_ratio,
            "importance_metric": self.importance_metric,
            "importance_source": self.importance_source,
        }
        if mode_name == "blend":
            config["blend_layer"] = self.blend_layer
        else:
            config["try_layer"] = self.try_layer
            config["try_hidden_state_source"] = "try_layer-2"
        return config

    def commit_collab_global_history(self) -> float:
        if not should_use_collab():
            return 0.0
        client = self.local_client
        if client is None:
            return 0.0
        from MyAgent.speculation.collab import commit_global_history

        return commit_global_history(client["model"])

    def has_prefix_initialized(self, node_id: str) -> bool:
        return bool(self.__class__._initialization.get(node_id, False))

    def prepare_prefix_kv_segments(
        self,
        node_id: str,
        system_prompt: str,
        user_prompt: str,
        *,
        include_assistant_answer_prefix: bool = False,
        execution_mode: str = "try",
    ) -> None:
        agent_memory = self._ensure_agent_memory(node_id)
        client = self.local_client
        if client is None:
            raise RuntimeError("Local model is not initialized.")
        torch = client["torch"]
        tokenizer = client["tokenizer"]
        model = client["model"]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        prompt_text = self._render_prompt_text(
            tokenizer,
            messages,
            include_assistant_answer_prefix=include_assistant_answer_prefix,
        )
        placeholder_info, model_inputs, segments = self.locate_placeholder(
            prompt_text,
            return_segments=True,
        )
        token_ids = model_inputs["input_ids"]

        prefix_hidden_state_list = []
        with torch.no_grad():
            capture_config = self._capture_config(execution_mode)
            outputs = model(
                input_ids=token_ids,
                position_ids=torch.arange(
                    token_ids.shape[-1],
                    dtype=torch.long,
                    device=model.device,
                ).unsqueeze(0),
                use_cache=True,
                return_dict=True,
                logits_to_keep=1,
                reuse_config=capture_config,
            )
            decode_state = {
                "past_key_values": outputs.past_key_values,
            }
            captured_hidden_states = capture_config.get("_captured_try_hidden_states")
        base_kv = decode_state["past_key_values"].copy().slice_(
            start=0,
            end=int(token_ids.shape[-1]),
        )
        segment_kv_list = []
        segment_token_ids = []
        for segment_type, segment_content, segment_inputs, token_start, token_end in segments:
            if segment_type == "text" and token_end > token_start:
                seg_kv = base_kv.slice(start=token_start, end=token_end)
                segment_kv_list.append(seg_kv)
                segment_token_ids.append(segment_inputs["input_ids"])
                if captured_hidden_states is not None:
                    prefix_hidden_state_list.append(captured_hidden_states[:, token_start:token_end, :].clone())

        agent_memory["prefix"] = segment_kv_list
        agent_memory["prefix_hidden_states"] = prefix_hidden_state_list
        agent_memory["placeholder_info"] = placeholder_info
        agent_memory["token_ids"] = segment_token_ids
        self.__class__._initialization[node_id] = True

    def _get_or_create_client(self, model_path: str) -> Dict[str, Any]:
        if model_path in self.__class__._shared_clients:
            return self.__class__._shared_clients[model_path]

        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        install_dynamic_cache_extensions()


        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        is_llama_model = config.model_type == "llama"
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        if (
            is_llama_model
            and settings.spec_decode != "none"
            and tokenizer.pad_token_id is None
        ):
            tokenizer.pad_token = tokenizer.eos_token
        model_load_kwargs = {
            "pretrained_model_name_or_path": model_path,
            "config": config,
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
            "torch_dtype": torch.bfloat16,
            "device_map": "auto",
        }
        model_load_kwargs["attn_implementation"] = "eager"

        if is_llama_model:
            from transformers import LlamaForCausalLM

            model = LlamaForCausalLM.from_pretrained(**model_load_kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(**model_load_kwargs)
        model.eval()

        client = {
            "torch": torch,
            "tokenizer": tokenizer,
            "model": model,
        }
        self.__class__._shared_clients[model_path] = client
        return client

    def _build_model_inputs(
        self,
        tokenizer: Any,
        messages: List[Dict[str, str]],
        *,
        include_assistant_answer_prefix: bool = False,
    ) -> Any:
        prompt_text = self._render_prompt_text(
            tokenizer,
            messages,
            include_assistant_answer_prefix=include_assistant_answer_prefix,
        )
        return tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)

    def _render_prompt_text(
        self,
        tokenizer: Any,
        messages: List[Dict[str, str]],
        *,
        include_assistant_answer_prefix: bool = False,
    ) -> str:
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
            rendered_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **(
                    {"enable_thinking": self.enable_thinking}
                    if self.enable_thinking is not None else {}
                ),
            )
            if include_assistant_answer_prefix:
                rendered_prompt += "A: "
            return rendered_prompt

    def locate_placeholder(
        self,
        original_text: str,
        return_segments: bool = False,
    ) -> Tuple[Dict[str, List[int]], Dict[str, Any], List[Tuple[str, str, Dict[str, Any], int, int]]] | Tuple[Dict[str, List[int]], Dict[str, Any]]:
        client = self.local_client
        if client is None:
            raise RuntimeError("Local model is not initialized.")
        torch = client["torch"]
        tokenizer = client["tokenizer"]
        model = client["model"]

        placeholder_pattern = r"\{((?:agent|condition)_\w+_(?:current|history)|user_question)\}"
        matches = list(re.finditer(placeholder_pattern, original_text))

        placeholder_info: Dict[str, List[int]] = {}
        segments: List[Tuple[str, str, Dict[str, Any], int, int]] = []
        last_pos = 0
        token_num = 0
        idx_count = 0

        for match in matches:
            start, end = match.span()
            placeholder_name = match.group(1)

            if last_pos < start:
                text = original_text[last_pos:start]
                token_id = tokenizer(text, add_special_tokens=False)["input_ids"]
                encoding = {}
                encoding["input_ids"] = torch.tensor(token_id).unsqueeze(0).to(model.device)
                encoding["attention_mask"] = torch.ones_like(encoding["input_ids"]).to(model.device)
                if token_id:
                    segments.append(("text", text, encoding, token_num, token_num + len(token_id)))
                    idx_count += 1
                token_num += len(token_id)

            # {placeholder_name} 是一个set，如果placeholder_text真的想变成"{user_question} "，应该写成 f"{{{placeholder_name}}} "
            placeholder_text = f"{ {placeholder_name}} "    # placeholder_name是字符串比如 "user_question"，placeholder_text也是字符串"{'user_question'} "
            token_id = tokenizer(placeholder_text, add_special_tokens=False)["input_ids"]
            encoding = {}
            encoding["input_ids"] = torch.tensor(token_id).unsqueeze(0).to(model.device)
            encoding["attention_mask"] = torch.ones_like(encoding["input_ids"]).to(model.device)
            segments.append(("placeholder", placeholder_name, encoding, token_num, token_num + len(token_id)))
            placeholder_info[placeholder_name] = [token_num, token_num + len(token_id)]
            token_num += len(token_id)
            idx_count += 1
            last_pos = end

        text = original_text[last_pos:]
        token_id = tokenizer(text, add_special_tokens=False)["input_ids"]
        encoding = {}
        encoding["input_ids"] = torch.tensor(token_id).unsqueeze(0).to(model.device)
        encoding["attention_mask"] = torch.ones_like(encoding["input_ids"]).to(model.device)
        if token_id:
            segments.append(("text", text, encoding, token_num, token_num + len(token_id)))
            token_num += len(token_id)

        segments.sort(key=lambda segment: segment[-1])
        if segments:
            input_ids = torch.cat([segment[2]["input_ids"] for segment in segments], dim=1)
        else:
            input_ids = torch.empty((1, 0), dtype=torch.long, device=model.device)
        encoding = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids).to(model.device),
        }

        placeholder_info = dict(
            sorted(placeholder_info.items(), key=lambda item: item[1][0], reverse=True)
        )
        if return_segments:
            return placeholder_info, encoding, segments
        return placeholder_info, encoding

    def _ensure_shared_kv_cache_memory(self) -> Dict[str, Any]:
        if self.__class__._shared_kv_cache_memory is None:
            self.__class__._shared_kv_cache_memory = {}
        return self.__class__._shared_kv_cache_memory

    def _ensure_agent_memory(self, node_id: str) -> Dict[str, Any]:
        shared_memory = self._ensure_shared_kv_cache_memory()
        return shared_memory.setdefault(node_id, {})

    def clear_request_kv_cache(self, task: Any) -> None:
        message = str(task)
        shared_memory = self._ensure_shared_kv_cache_memory()
        removed_any = False
        for bucket_key in ("input", "input_ids", "input_drop_num"):
            bucket = shared_memory.get(bucket_key)
            if isinstance(bucket, dict):
                removed_any = bucket.pop(message, None) is not None or removed_any
        input_hidden_state_bucket = shared_memory.get("input_hidden_states")
        if isinstance(input_hidden_state_bucket, dict):
            removed_any = input_hidden_state_bucket.pop(message, None) is not None or removed_any
        for node_key, node_memory in list(shared_memory.items()):
            if node_key in {"input", "input_ids", "input_drop_num", "input_hidden_states"}:
                continue
            if not isinstance(node_memory, dict):
                continue
            for bucket_key in (
                "response",
                "response_ids",
                "response_drop_num",
                "response_hidden_states",
                "condition",
                "condition_ids",
                "condition_drop_num",
                "condition_hidden_states",
            ):
                bucket = node_memory.get(bucket_key)
                if isinstance(bucket, dict):
                    removed_any = bucket.pop(message, None)

    def condition_cache(
        self,
        task: Any,
        placeholder_name: str,
        text: Any,
        *,
        condition_prefix: str = "The answer is:\n",
        execution_mode: str = "try",
    ) -> None:
        message = str(task)
        condition_text = str(text)
        condition_match = re.fullmatch(
            r"condition_([a-zA-Z0-9]+)_(current|history)",
            placeholder_name,
        )
        if condition_match is None:
            raise ValueError(f"Unsupported placeholder cache write: {placeholder_name}")

        agent_id, _ = condition_match.groups()
        agent_memory = self._ensure_agent_memory(agent_id)
        tokenizer = self.local_client["tokenizer"]
        model = self.local_client["model"]
        torch = self.local_client["torch"]
        header_text = (
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n"
            f"{condition_prefix}"
        )
        placeholder_text = f"{header_text}{condition_text}"
        input_ids = tokenizer(
            placeholder_text,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"].to(model.device)
        drop_num = len(tokenizer(header_text, add_special_tokens=False)["input_ids"])
        with torch.no_grad():
            capture_config = self._capture_config(execution_mode)
            outputs = model(
                input_ids=input_ids,
                use_cache=True,
                return_dict=True,
                reuse_config=capture_config,
            )
        agent_memory.setdefault("condition", {}).setdefault(message, []).append(outputs.past_key_values)
        agent_memory.setdefault("condition_ids", {}).setdefault(message, []).append(input_ids)
        agent_memory.setdefault("condition_drop_num", {}).setdefault(message, []).append(drop_num)
        agent_memory.setdefault("condition_hidden_states", {}).setdefault(message, []).append(
            capture_config.get("_captured_try_hidden_states")
        )

    def cache_response_text(
        self,
        task: Any,
        agent_id: Any,
        text: Any,
        *,
        execution_mode: str = "try",
    ) -> None:
        message = str(task)
        response_text = str(text)
        agent_memory = self._ensure_agent_memory(str(agent_id))
        tokenizer = self.local_client["tokenizer"]
        model = self.local_client["model"]
        torch = self.local_client["torch"]
        input_ids = tokenizer(
            response_text,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"].to(model.device)
        response_kv = None
        capture_config = self._capture_config(execution_mode)
        # An immediate stop or a whitespace-only reply leaves an empty placeholder downstream.
        if input_ids.shape[-1]:
            with torch.no_grad():
                response_kv = model(
                    input_ids=input_ids,
                    use_cache=True,
                    return_dict=True,
                    logits_to_keep=1,
                    reuse_config=capture_config,
                ).past_key_values
        agent_memory.setdefault("response", {}).setdefault(message, []).append(response_kv)
        agent_memory.setdefault("response_ids", {}).setdefault(message, []).append(input_ids)
        agent_memory.setdefault("response_drop_num", {}).setdefault(message, []).append(0)
        agent_memory.setdefault("response_hidden_states", {}).setdefault(message, []).append(
            capture_config.get("_captured_try_hidden_states")
        )

    def _fetch_shared_cache(  # 根据message(task)和占位符的名称，取占位符对应的kv、input_ids和需要丢弃的token数量drop_num
        self,
        placeholder_name: str,
        message: str,
    ) -> Tuple[Any, Any, int]:
        shared_memory = self._ensure_shared_kv_cache_memory()

        if placeholder_name == "user_question":
            cache_values = shared_memory.get("input", {}).get(message)
            ids_values = shared_memory.get("input_ids", {}).get(message)
            drop_values = shared_memory.get("input_drop_num", {}).get(message)
            if not cache_values or not ids_values or drop_values is None:
                raise KeyError(f"Missing cached placeholder '{placeholder_name}' for message '{message}'.")
            return cache_values[-1], ids_values[-1], drop_values[-1]  # cache_values和ids_values都包含需要drop的前缀

        placeholder_match = re.fullmatch(
            r"(agent|condition)_([a-zA-Z0-9]+)_(current|history)",
            placeholder_name,
        )
        if placeholder_match is None:
            raise KeyError(f"Unsupported placeholder '{placeholder_name}'.")

        placeholder_type, node_id, suffix = placeholder_match.groups()
        node_memory = shared_memory.get(node_id)
        if not isinstance(node_memory, dict):
            raise KeyError(f"Missing node memory for placeholder '{placeholder_name}'.")
        key_prefix = "condition" if placeholder_type == "condition" else "response"
        cache_values = node_memory.get(key_prefix, {}).get(message)
        ids_values = node_memory.get(f"{key_prefix}_ids", {}).get(message)
        drop_values = node_memory.get(f"{key_prefix}_drop_num", {}).get(message)
        if not cache_values or not ids_values or drop_values is None:
            raise KeyError(f"Missing cached placeholder '{placeholder_name}' for message '{message}'.")
        
        return cache_values[-1], ids_values[-1], drop_values[-1]

    def _fetch_shared_hidden_states(
        self,
        placeholder_name: str,
        message: str,
    ) -> Any:
        shared_memory = self._ensure_shared_kv_cache_memory()

        if placeholder_name == "user_question":
            hidden_state_values = shared_memory.get("input_hidden_states", {}).get(message)
            if not hidden_state_values:
                raise KeyError(f"Missing cached hidden states for placeholder '{placeholder_name}' and message '{message}'.")
            return hidden_state_values[-1]

        placeholder_match = re.fullmatch(
            r"(agent|condition)_([a-zA-Z0-9]+)_(current|history)",
            placeholder_name,
        )
        if placeholder_match is None:
            raise KeyError(f"Unsupported placeholder '{placeholder_name}'.")

        placeholder_type, node_id, _ = placeholder_match.groups()
        node_memory = shared_memory.get(node_id)
        if not isinstance(node_memory, dict):
            raise KeyError(f"Missing node memory for placeholder '{placeholder_name}'.")
        key_prefix = "condition_hidden_states" if placeholder_type == "condition" else "response_hidden_states"
        hidden_state_values = node_memory.get(key_prefix, {}).get(message)
        if not hidden_state_values:
            raise KeyError(f"Missing cached hidden states for placeholder '{placeholder_name}' and message '{message}'.")
        return hidden_state_values[-1]

    def _ensure_input_cache(
        self,
        *,
        message: str,
        prefix_text: str = "",
        tokenizer: Any,
        model: Any,
        execution_mode: str = "try",
    ) -> float:
        shared_memory = self._ensure_shared_kv_cache_memory()
        input_bucket = shared_memory.setdefault("input", {})
        input_ids_bucket = shared_memory.setdefault("input_ids", {})
        input_drop_bucket = shared_memory.setdefault("input_drop_num", {})
        input_hidden_state_bucket = shared_memory.setdefault("input_hidden_states", {})
        if input_bucket.get(message):
            return 0.0
        torch = self.local_client["torch"]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        cache_start = perf_counter()
        user_content = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n{prefix_text}{message}"
        input_ids = tokenizer(
            user_content,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"].to(model.device)
        drop_num = 7
        with torch.no_grad():
            capture_config = self._capture_config(execution_mode)
            outputs = model(
                input_ids=input_ids,
                use_cache=True,
                return_dict=True,
                logits_to_keep=1,
                reuse_config=capture_config,
            )
        input_bucket.setdefault(message, []).append(outputs.past_key_values)
        input_ids_bucket.setdefault(message, []).append(input_ids)
        input_drop_bucket.setdefault(message, []).append(drop_num)
        input_hidden_state_bucket.setdefault(message, []).append(capture_config.get("_captured_try_hidden_states"))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return perf_counter() - cache_start

    def _concat_input_ids(self, parts: List[Any], torch_module: Any, device: Any) -> Any:
        valid_parts = [part for part in parts if part is not None and part.shape[-1] > 0]
        if not valid_parts:
            return torch_module.empty((1, 0), dtype=torch_module.long, device=device)
        return torch_module.cat(valid_parts, dim=-1)

    def _rotate_half(self, tensor: Any) -> Any:
        half = tensor.shape[-1] // 2
        return self.local_client["torch"].cat(
            (-tensor[..., half:], tensor[..., :half]),
            dim=-1,
        )

    def _rotate_tensor(
        self,
        tensor: Any,
        cos: Any,
        sin: Any,
        unsqueeze_dim: int = 1,
    ) -> Any:
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        return (tensor * cos) + (self._rotate_half(tensor) * sin)

    def _apply_rotary_pos_emb(
        self,
        past_key_values: Any,
        offset: int,
    ) -> Any:
        if offset == 0:
            return past_key_values.copy()
        if not (hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache")):
            raise TypeError(
                f"Unsupported past_key_values type for rotary embedding: {type(past_key_values)!r}"
            )
        rotate_emb = self.local_client["model"].model.rotary_emb
        new_cache = past_key_values.copy()

        position_ids = torch.full(
            (1, new_cache.get_seq_length()), offset, device=new_cache.key_cache[0].device, dtype=torch.long
        )
        cos, sin = rotate_emb(new_cache.key_cache[0], position_ids)
        key_stack = self.local_client["torch"].stack(list(new_cache.key_cache), dim=0)
        rotated_keys = self._rotate_tensor(key_stack, cos, sin)
        new_cache.key_cache = list(rotated_keys)
        return new_cache

    def _cache_seq_length(self, cache: Any, fallback_length: int) -> int:
        if hasattr(cache, "get_seq_length"):
            return int(cache.get_seq_length())
        return int(fallback_length)

    def _assert_cache_token_alignment(
        self,
        *,
        kv: Any,
        token_length: int,
        context: str,
        hidden_states: Optional[Any] = None,
    ) -> None:
        kv_length = self._cache_seq_length(kv, token_length)
        if kv_length != token_length:
            raise ValueError(
                f"Merged KV/token length mismatch after {context}: "
                f"kv={kv_length}, tokens={token_length}."
            )
        if hidden_states is not None:
            hidden_length = int(hidden_states.shape[1])
            if hidden_length != token_length:
                raise ValueError(
                    f"Merged try hidden-state/token length mismatch after {context}: "
                    f"hidden={hidden_length}, tokens={token_length}."
                )

    def _finalize_reuse_prompt(
        self,
        *,
        input_ids: Any,
        kv: Any,
        hidden_states: Optional[Any],
        placeholder_ids: List[str],
        preprocess_latency: float,
    ) -> MergedReusePrompt:
        prompt_token_count = int(input_ids.shape[-1])
        kv_length = self._cache_seq_length(kv, prompt_token_count)
        if kv_length > prompt_token_count:
            kv = kv.slice(start=0, end=prompt_token_count)
        elif kv_length < prompt_token_count:
            raise ValueError(
                f"Merged KV cache length ({kv_length}) is shorter than prompt length "
                f"({prompt_token_count})."
            )

        if hidden_states is not None:
            hidden_length = int(hidden_states.shape[1])
            if hidden_length > prompt_token_count:
                hidden_states = hidden_states[:, :prompt_token_count, :].contiguous()
            elif hidden_length < prompt_token_count:
                raise ValueError(
                    "Merged try hidden-state length "
                    f"({hidden_length}) is shorter than prompt length ({prompt_token_count})."
                )

        self._assert_cache_token_alignment(
            kv=kv,
            token_length=prompt_token_count,
            hidden_states=hidden_states,
            context="final prompt assembly",
        )
        return MergedReusePrompt(
            input_ids=input_ids,
            kv=kv,
            hidden_states=hidden_states,
            placeholder_ids=placeholder_ids,
            prompt_token_count=prompt_token_count,
            preprocess_latency=preprocess_latency,
        )

    def _build_reuse_prompt(
        self,
        *,
        agent_memory: Dict[str, Any],
        task: str,
        model: Any,
        reuse_config: Optional[Dict[str, Any]],
    ) -> MergedReusePrompt:
        torch = self.local_client["torch"]
        prefix_kv_list = agent_memory.get("prefix", [])
        prefix_hidden_state_list = agent_memory.get("prefix_hidden_states", [])
        prefix_token_ids = agent_memory.get("token_ids", [])
        placeholder_info_map = agent_memory.get("placeholder_info")

        reuse_mode = "" if reuse_config is None else str(reuse_config.get("reuse", "")).strip().lower()
        merged_kv = prefix_kv_list[0].copy()
        merged_hidden_states = (
            prefix_hidden_state_list[0].clone()
            if reuse_mode == "try" and prefix_hidden_state_list
            else None
        )
        merged_input_ids = prefix_token_ids[0].clone()
        current_length = int(merged_input_ids.shape[-1])
        if reuse_config:
            reuse_config["prefix_len"] = current_length

        placeholder_entries = list(placeholder_info_map.items())[::-1]
        placeholder_ids: List[str] = []
        sink_positions: List[int] = []

        preprocess_start = perf_counter()
        self._assert_cache_token_alignment(
            kv=merged_kv,
            token_length=int(merged_input_ids.shape[-1]),
            hidden_states=merged_hidden_states,
            context="prefix initialization",
        )
        for (placeholder_name, (_, end)), pf_kv, pf_token_id in zip(
            placeholder_entries,
            prefix_kv_list[1:],
            prefix_token_ids[1:],
        ):
            placeholder_ids.append(placeholder_name)
            placeholder_kv, placeholder_token_ids, placeholder_drop_num = self._fetch_shared_cache(
                placeholder_name,
                task,
            )
            trimmed_placeholder_token_ids = placeholder_token_ids[:, placeholder_drop_num:]
            trimmed_placeholder_length = int(trimmed_placeholder_token_ids.shape[-1])
            if trimmed_placeholder_length:
                if placeholder_drop_num:
                    placeholder_kv = placeholder_kv.copy().slice_(start=placeholder_drop_num)
                placeholder_offset = current_length - placeholder_drop_num
                merged_kv.concat_([self._apply_rotary_pos_emb(placeholder_kv, placeholder_offset)])
                if merged_hidden_states is not None:
                    hidden = self._fetch_shared_hidden_states(placeholder_name, task)
                    merged_hidden_states = torch.cat([merged_hidden_states, hidden[:, placeholder_drop_num:, :]], dim=1)
            merged_input_ids = self._concat_input_ids(
                [merged_input_ids, trimmed_placeholder_token_ids],
                torch,
                model.device,
            )
            if reuse_mode == "epic":
                count = min(trimmed_placeholder_length, reuse_config["epic_sink_token_count"])
                sink_positions.extend(range(current_length, current_length + count))
            current_length += trimmed_placeholder_length
            self._assert_cache_token_alignment(
                kv=merged_kv,
                token_length=int(merged_input_ids.shape[-1]),
                hidden_states=merged_hidden_states,
                context=f"placeholder {placeholder_name}",
            )

            prefix_offset = current_length - int(end)
            merged_kv.concat_([self._apply_rotary_pos_emb(pf_kv, prefix_offset)])
            prefix_token_length = int(pf_token_id.shape[-1])
            if merged_hidden_states is not None and prefix_hidden_state_list:
                merged_hidden_states = torch.cat(
                    [merged_hidden_states, prefix_hidden_state_list[len(placeholder_ids)]],
                    dim=1,
                )
            merged_input_ids = self._concat_input_ids(
                [merged_input_ids, pf_token_id],
                torch,
                model.device,
            )
            if reuse_mode == "epic":
                count = min(prefix_token_length, reuse_config["epic_sink_token_count"])
                sink_positions.extend(range(current_length, current_length + count))
            current_length += prefix_token_length
            self._assert_cache_token_alignment(
                kv=merged_kv,
                token_length=int(merged_input_ids.shape[-1]),
                hidden_states=merged_hidden_states,
                context=f"prefix suffix {placeholder_name}",
            )

        if reuse_mode == "epic":
            final_position = current_length - 1
            if not sink_positions or sink_positions[-1] != final_position:
                sink_positions.append(final_position)
            reuse_config["sink_pos"] = sink_positions
        return self._finalize_reuse_prompt(
            input_ids=merged_input_ids,
            kv=merged_kv,
            hidden_states=merged_hidden_states,
            placeholder_ids=placeholder_ids,
            preprocess_latency=max(0.0, perf_counter() - preprocess_start),
        )

    def _generate_with_reuse_prompt(
        self,
        *,
        tokenizer: Any,
        model: Any,
        merged_prompt: MergedReusePrompt,
        max_tokens: Optional[int],
        temperature: Optional[float],
        reuse_config: Optional[Dict[str, Any]],
        agent_name: Optional[str] = None,
        agent_role: Optional[str] = None,
    ) -> ReuseGenerationResult:
        torch = self.local_client["torch"]
        prompt_token_count = merged_prompt.prompt_token_count
        runtime_temperature = temperature if temperature is not None else self.temperature
        reuse_mode = "" if reuse_config is None else str(reuse_config.get("reuse", "")).strip().lower()


        if (
            reuse_config is not None
            and reuse_mode == "try"
            and merged_prompt.hidden_states is not None
        ):
            reuse_config["try_input_hidden_states"] = merged_prompt.hidden_states
            reuse_config["_capture_try_hidden_states"] = True

        method = settings.spec_decode
        decode_func = load_decoder(method)
        decode_kwargs = decoder_options(method, runtime_temperature, agent_role, agent_name)

        response, response_token_ids, decode_state, response_hidden_states, generation_timing = run_decode_with_wall_time(
            decode_func,
            model=model,
            tokenizer=tokenizer,
            input={
                "input_ids": merged_prompt.input_ids,
                "past_key_values": merged_prompt.kv,
                "position_ids": torch.arange(
                    prompt_token_count,
                    dtype=torch.long,
                    device=model.device,
                ).unsqueeze(0),
            },
            stop_list=build_stop_list(model, tokenizer),
            max_new_tokens=max_tokens if max_tokens is not None else self.max_tokens,
            reuse_config=reuse_config,
            **decode_kwargs,
        )
        model_ttft = float(generation_timing.get("ttft", 0.0))
        decode_time = float(generation_timing.get("decode_time", 0.0))
        generated_token_count = int(response_token_ids.shape[-1])
        collab_step_count = generation_timing.get("collab_step_count")
        collab_global_lookup_time = generation_timing.get(
            "collab_global_lookup_time"
        )
        collab_global_lookup_count = generation_timing.get(
            "collab_global_lookup_count"
        )
        accept_lengths = generation_timing.get("accept_lengths")
        collab_draft_trace = generation_timing.get("collab_draft_trace")
        global_history_token_ids = generation_timing.get("global_history_token_ids")
        response_cache_end = prompt_token_count + generated_token_count
        decode_cache_length = int(decode_state["past_key_values"].get_seq_length())
        if response_cache_end > decode_cache_length:
            raise ValueError(
                "Decode cache is shorter than the cacheable generated tokens: "
                f"cache={decode_cache_length}, required={response_cache_end}."
            )
        response_kv = decode_state["past_key_values"].copy().slice_(
            start=prompt_token_count,
            end=response_cache_end,
        )

        if generated_token_count:
            response_kv = self._apply_rotary_pos_emb(response_kv, offset=-prompt_token_count)
        return ReuseGenerationResult(
            response=response,
            response_token_ids=response_token_ids,
            response_kv=response_kv,
            response_hidden_states=response_hidden_states,
            model_ttft=model_ttft,
            decode_time=decode_time,
            generated_token_count=generated_token_count,
            collab_step_count=collab_step_count,
            collab_global_lookup_time=collab_global_lookup_time,
            collab_global_lookup_count=collab_global_lookup_count,
            accept_lengths=accept_lengths,
            collab_draft_trace=collab_draft_trace,
            global_history_token_ids=global_history_token_ids,
            backend_metrics=self._backend_metrics(generation_timing),
        )

    def _store_reuse_response(
        self,
        *,
        agent_memory: Dict[str, Any],
        task: str,
        generation_result: ReuseGenerationResult,
    ) -> None:
        response_token_length = int(generation_result.response_token_ids.shape[-1])
        response_kv_length = self._cache_seq_length(
            generation_result.response_kv,
            response_token_length,
        )
        if response_kv_length != response_token_length:
            raise ValueError(
                f"Response KV/token length mismatch: kv={response_kv_length}, "
                f"tokens={response_token_length}."
            )

        response_hidden_states = generation_result.response_hidden_states
        if response_hidden_states is not None:
            response_hidden_length = int(response_hidden_states.shape[1])
            if response_hidden_length > response_token_length:
                response_hidden_states = response_hidden_states[:, :response_token_length, :].contiguous()
            elif response_hidden_length < response_token_length:
                raise ValueError(
                    "Response hidden-state/token length mismatch: "
                    f"hidden={response_hidden_length}, tokens={response_token_length}."
                )


        agent_memory.setdefault("response", {}).setdefault(task, []).append(generation_result.response_kv)
        agent_memory.setdefault("response_ids", {}).setdefault(task, []).append(generation_result.response_token_ids)
        agent_memory.setdefault("response_drop_num", {}).setdefault(task, []).append(0)
        if response_hidden_states is not None:
            agent_memory.setdefault("response_hidden_states", {}).setdefault(task, []).append(response_hidden_states)

    def _gen_with_kv_reuse(
        self,
        *,
        tokenizer: Any,
        model: Any,
        agent_id: str,
        task: str,
        input_prefix: str,
        max_tokens: Optional[int],
        temperature: Optional[float],
        output_dir: Optional[str] = None,
        agent_name: Optional[str] = None,
        agent_role: Optional[str] = None,
        reuse_config: Optional[Dict[str, Any]] = None,
    ) -> str:
        agent_memory = self._ensure_agent_memory(agent_id)
        input_cache_latency = self._ensure_input_cache(
            message=task,
            prefix_text=input_prefix,
            tokenizer=tokenizer,
            model=model,
            execution_mode="" if reuse_config is None else str(reuse_config.get("reuse", "")),
        )

        merged_prompt = self._build_reuse_prompt(
            agent_memory=agent_memory,
            task=task,
            model=model,
            reuse_config=reuse_config,
        )
        generation_result = self._generate_with_reuse_prompt(
            tokenizer=tokenizer,
            model=model,
            merged_prompt=merged_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            reuse_config=reuse_config,
            agent_name=agent_name,
            agent_role=agent_role,
        )
        if should_use_collab():
            stage_collab_global_history(
                model=model,
                tokens=(
                    generation_result.global_history_token_ids
                    if generation_result.global_history_token_ids is not None
                    else generation_result.response_token_ids
                ),
                agent_role=agent_role,
                agent_name=agent_name,
            )
        self._store_reuse_response(
            agent_memory=agent_memory,
            task=task,
            generation_result=generation_result,
        )
        append_latency_record(
            output_dir,
            {
                "mode": reuse_config.get("reuse") if reuse_config is not None else "no",
                "agent_id": agent_id,
                "agent_name": agent_name,
                "agent_role": agent_role,
                "message": task,
                "placeholder_ids": merged_prompt.placeholder_ids,
                "spec_decode": settings.spec_decode,
                **generation_result.backend_metrics,
                "ttft": float(input_cache_latency + generation_result.model_ttft + merged_prompt.preprocess_latency),
                "generation_ttft": float(input_cache_latency + generation_result.model_ttft),
                "input_cache_latency": float(input_cache_latency),
                "preprocess_latency": float(merged_prompt.preprocess_latency),
                "decode_time": generation_result.decode_time,
                "generated_token_count": generation_result.generated_token_count,
                "collab_step_count": generation_result.collab_step_count,
                "collab_global_lookup_time": generation_result.collab_global_lookup_time,
                "collab_global_lookup_count": generation_result.collab_global_lookup_count,
                "accept_lengths": generation_result.accept_lengths,
                "collab_draft_trace": generation_result.collab_draft_trace,
                "tokens_per_second": (
                    None
                    if generation_result.decode_time is None or float(generation_result.decode_time) <= 0
                    else generation_result.generated_token_count / float(generation_result.decode_time)
                ),
            },
            model_ttft=generation_result.model_ttft,
        )
        return generation_result.response
