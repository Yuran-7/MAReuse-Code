from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class LLM(ABC):
    DEFAULT_MAX_TOKENS = 512
    DEFAULT_TEMPERATURE = 0

    @abstractmethod
    def gen(
        self,
        messages: List[Dict[str, str]],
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
    ) -> str:
        pass
