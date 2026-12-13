from __future__ import annotations

from typing import Any, Dict, Optional

from MyAgent.agents.agent_registry import AgentRegistry
from MyAgent.graph.node import Node, RunContext
from MyAgent.prompt.gsm8k_prompt import (
    GSM8K_FEW_SHOT_DATA,
    GSM8K_ROLE_PROMPTS,
)
from MyAgent.tools.coding.python_executor import execute_code_get_return


def append_math_agent_responses(prompt: str, spatial_info: Dict[str, Dict[str, Any]]) -> str:
    if spatial_info:
        prompt += "\nAt the same time, there are the following responses to the same question for your reference:\n\n"
        for agent_id, info in spatial_info.items():
            role = info.get("role", "Unknown")
            output = str(info.get("output", ""))
            prompt += (
                f"Agent {agent_id} as a {role} his answer to this question is:\n\n"
                f"{output}\n\n"
            )
    return prompt


@AgentRegistry.register("MathAgent")
class MathAgent(Node):
    """GSM8K worker with role-specific prompts."""
    def __init__(
        self,
        *,
        role: str,
        id: Optional[str] = None,
        domain: str = "gsm8k",
        llm_name: str = "",
        llm: Any = None,
        max_new_tokens: Optional[int] = None,
    ):
        super().__init__(
            id=id,
            agent_name="MathAgent",
            domain=domain,
            llm_name=llm_name,
            role=role,
            llm=llm,
        )
        self.max_new_tokens = max_new_tokens

    def _include_assistant_answer_prefix(self) -> bool:
        return self.domain.lower() == "gsm8k"

    def build_prompt(
        self,
        raw_input: str,
        spatial_info: Dict[str, Dict[str, Any]],
        prefix: str = "Q:",
    ) -> Dict[str, str]:
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_runtime_user_prompt(raw_input, spatial_info, prefix=prefix)
        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }

    def _build_system_prompt(
        self,
        spatial_info: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> str:
        del spatial_info
        if self.domain.lower() == "gsm8k":
            return GSM8K_ROLE_PROMPTS[self.role]
        raise NotImplementedError(f"Unsupported domain for MathAgent: {self.domain}")

    def _build_runtime_user_prompt(
        self,
        task: str,
        spatial_info: Dict[str, Dict[str, Any]],
        prefix: str = "Q:",
    ) -> str:
        if self.domain.lower() != "gsm8k":
            raise NotImplementedError(f"Unsupported domain for MathAgent: {self.domain}")
        few_shot = GSM8K_FEW_SHOT_DATA.get(self.role, "")
        prompt = f"{few_shot}\n\n{prefix}{task}" if few_shot else f"{prefix}{task}"
        prompt = append_math_agent_responses(prompt, spatial_info)
        return prompt.strip()

    def _build_prefix_user_prompt(
        self,
        spatial_info: Dict[str, Dict[str, Any]],
        prefix: str = "Q:",
    ) -> str:
        if self.domain.lower() != "gsm8k":
            raise NotImplementedError(f"Unsupported domain for MathAgent: {self.domain}")

        few_shot = GSM8K_FEW_SHOT_DATA.get(self.role, "")
        task_placeholder = "{user_question}"
        prompt = (
            f"{few_shot}\n\n{prefix}{task_placeholder}"
            if few_shot
            else f"{prefix}{task_placeholder}"
        )

        placeholders = {}
        for agent_id, info in spatial_info.items():
            output = f"{{agent_{agent_id}_current}}"
            if info.get("role") == "Programming Expert":
                output += f"\n the answer is {{condition_{agent_id}_current}}"
            placeholders[agent_id] = {**info, "output": output}
        prompt = append_math_agent_responses(prompt, placeholders)

        return prompt.strip()

    def _execute(
        self,
        ctx: RunContext,
        spatial_info: Dict[str, Dict[str, Any]],
    ) -> str:
        prompts = self.build_prompt(ctx.task, spatial_info, prefix=ctx.prefix)
        result = self._generate(
            ctx,
            prompts["system_prompt"],
            prompts["user_prompt"],
            max_tokens=self.max_new_tokens,
        )
        if self.role == "Programming Expert":
            answer = execute_code_get_return(result.split("```python\n")[-1].split("\n```")[0])
            result += f"\nthe answer is {answer}"
            if hasattr(self.llm, "condition_cache"):
                self.llm.condition_cache(
                    ctx.task,
                    f"condition_{self.id}_current",
                    answer,
                    execution_mode=ctx.execution_mode,
                )
        return result
