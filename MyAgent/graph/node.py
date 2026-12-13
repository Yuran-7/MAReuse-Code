from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class RunContext:
    task: str
    execution_mode: str = "no"
    prefix: str = ""
    output_path: Optional[str] = None
    sample_index: Optional[int] = None
    sample_subject: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "execution_mode", str(self.execution_mode).strip().lower())

    @property
    def use_kv_reuse(self) -> bool:
        return self.execution_mode != "no"


class Node(ABC):
    def __init__(
        self,
        id: Optional[str] = None,   # 1，2，3，4，0
        agent_name: str = "",   # name 都一样比如都是 MathAgent 或者都是 AnalyzeAgent
        domain: str = "",
        llm_name: str = "",
        role: str = "",
        llm: Any = None,
    ):
        self.id: str = id if id is not None else ""
        self.agent_name: str = agent_name
        self.domain: str = domain
        self.llm_name: str = llm_name
        self.role: str = role
        self.llm: Any = llm
        self.outputs: List[Any] = []
        self.execution_time: float = 0.0

    def reset_runtime_state(self) -> None:
        self.outputs = []
        self.execution_time = 0.0

    def needs_prefix_initialization(self) -> bool:
        return (
            self.llm is not None
            and hasattr(self.llm, "has_prefix_initialized")
            and not self.llm.has_prefix_initialized(self.id)
        )

    def _include_assistant_answer_prefix(self) -> bool:
        return False

    @abstractmethod
    def _build_system_prompt(
        self,
        spatial_info: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> str:
        pass

    @abstractmethod
    def _build_prefix_user_prompt(
        self,
        spatial_info: Dict[str, Dict[str, Any]],
        prefix: str = "",
    ) -> str:
        pass

    def _prepare_prefix_inputs(
        self,
        ctx: RunContext,
        spatial_info: Dict[str, Dict[str, Any]],
    ) -> None:
        if self.llm is None:
            raise ValueError(f"{self.__class__.__name__} requires an 'llm' object.")
        if not hasattr(self.llm, "prepare_prefix_kv_segments"):
            return
        self.llm.prepare_prefix_kv_segments(
            self.id,
            self._build_system_prompt(spatial_info=spatial_info),
            self._build_prefix_user_prompt(spatial_info, prefix=ctx.prefix),
            include_assistant_answer_prefix=self._include_assistant_answer_prefix(),
            execution_mode=ctx.execution_mode,
        )

    def _generate(
        self,
        ctx: RunContext,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: Optional[int] = None,
        **extra_kwargs: Any,
    ) -> str:
        if self.llm is None:
            raise ValueError(f"{self.__class__.__name__} requires an 'llm' object.")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        gen_kwargs: Dict[str, Any] = {
            "execution_mode": ctx.execution_mode,
            "agent_id": self.id,
            "task": ctx.task,
            "input_prefix": ctx.prefix,
            "include_assistant_answer_prefix": self._include_assistant_answer_prefix(),
            "output_dir": ctx.output_path,
            "agent_name": self.agent_name,
            "agent_role": self.role,
            **extra_kwargs,
        }
        if max_tokens is not None:
            gen_kwargs["max_tokens"] = max_tokens
        return self.llm.gen(messages, **gen_kwargs)

    def initialize(
        self,
        ctx: RunContext,
        spatial_info: Dict[str, Dict[str, Any]],
    ) -> None:
        if not self.needs_prefix_initialization():
            return
        start_time = time.perf_counter()
        self._prepare_prefix_inputs(ctx, spatial_info)
        self.execution_time = time.perf_counter() - start_time

    def run(
        self,
        ctx: RunContext,
        spatial_info: Dict[str, Dict[str, Any]],
    ) -> None:
        self.outputs = []
        start_time = time.perf_counter()
        result = self._execute(ctx, spatial_info)  # 带上spatial_info，去agent中拼接prompt
        self.execution_time = time.perf_counter() - start_time

        if isinstance(result, list):
            self.outputs.extend(result) # 关键，要把当前node的回答存储在自己的outputs里面
        else:
            self.outputs.append(result)

    @abstractmethod
    def _execute(
        self,
        ctx: RunContext,
        spatial_info: Dict[str, Dict[str, Any]],
    ) -> Any:
        pass
