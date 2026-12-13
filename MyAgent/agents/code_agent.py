from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from MyAgent.agents.agent_registry import AgentRegistry
from MyAgent.graph.node import Node, RunContext
from MyAgent.prompt.humaneval_prompt import (
    FEW_SHOT_DATA,
    HUMANEVAL_ROLE_SEQUENCE,
    ROLE_DESCRIPTION,
)
from MyAgent.tools.coding.python_executor import PyExecutor


def extract_python_code_block(text: str) -> Optional[str]:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    stripped = text.strip()
    if stripped.startswith(("def ", "from ", "import ")):
        return stripped
    return None


def extract_docstring_tests(prompt: str) -> List[str]:
    lines = [line.strip() for line in prompt.splitlines() if line.strip()]
    tests: List[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(">>>") and index + 1 < len(lines):
            function_call = line[3:].strip()
            expected_output = lines[index + 1].strip()
            if function_call and expected_output:
                tests.append(f"assert {function_call} == {expected_output}")
            index += 2
            continue
        index += 1
    return tests


@AgentRegistry.register("CodeAgent")
class CodeAgent(Node):
    def __init__(
        self,
        id: Optional[str] = None,
        role: Optional[str] = None,
        domain: str = "humaneval",
        llm_name: str = "",
        llm: Any = None,
    ):
        super().__init__(
            id=id,
            agent_name="CodeAgent",
            domain=domain,
            llm_name=llm_name,
            role=role if role is not None else HUMANEVAL_ROLE_SEQUENCE[0],
            llm=llm,
        )
        self._executor = PyExecutor()

    @classmethod
    def get_role(cls, domain: str, index: int) -> str:
        if domain.lower() != "humaneval":
            raise NotImplementedError(f"Unsupported domain for CodeAgent: {domain}")
        return HUMANEVAL_ROLE_SEQUENCE[index % len(HUMANEVAL_ROLE_SEQUENCE)]

    def build_prompt(
        self,
        raw_input: str,
        spatial_info: Dict[str, Dict[str, Any]],
        prefix: str = "The task is:\n\n",
    ) -> Dict[str, str]:
        return {
            "system_prompt": self._build_system_prompt(),
            "user_prompt": self._build_runtime_user_prompt(raw_input, spatial_info, prefix=prefix),
        }

    def _build_system_prompt(
        self,
        spatial_info: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> str:
        del spatial_info
        if self.domain.lower() != "humaneval":
            raise NotImplementedError(f"Unsupported domain for CodeAgent: {self.domain}")
        return ROLE_DESCRIPTION[self.role]

    def _format_peer_output(
        self,
        task: str,
        agent_id: str,
        info: Dict[str, Any],
        *,
        is_initialization: bool = False,
        execution_mode: str = "no",
    ) -> str:
        role = str(info.get("role", "Unknown"))
        output = f"{{agent_{agent_id}_current}}" if is_initialization else str(info.get("output", ""))

        if is_initialization and role not in {"Algorithm Designer", "Test Analyst"}:
            condition = f"{{condition_{agent_id}_current}}"
            return (
                f"Agent {agent_id} as a {role}:\n\n"
                f"The code written by the agent is:\n\n{output}\n\n"
                f" Whether it passes internal testing?\n{condition}\n\n"
            )

        if not is_initialization and role not in {"Algorithm Designer", "Test Analyst"}:
            code = extract_python_code_block(output)
            if code is not None:
                is_solved, test_feedback, _ = self._executor.execute(
                    code,
                    extract_docstring_tests(task),
                    timeout=10,
                )
            else:
                is_solved = False
                test_feedback = "No executable Python code block was found, so internal tests were not run"
            feedback = f"{is_solved}.\n\nThe feedback is:\n\n {test_feedback}."
            if hasattr(self.llm, "condition_cache"):
                self.llm.condition_cache(
                    task,
                    f"condition_{agent_id}_current",
                    f"Whether it passes internal testing?\n{feedback}",
                    execution_mode=execution_mode,
                )
            return (
                f"Agent {agent_id} as a {role}:\n\n"
                f"The code written by the agent is:\n\n{output}\n\n"
                f" Whether it passes internal testing?\n{feedback}\n\n"
            )

        return f"Agent {agent_id} as a {role} provides the following info: {output}\n\n"

    def _format_no_mode_peer_output(
        self,
        task: str,
        agent_id: str,
        info: Dict[str, Any],
    ) -> str:
        role = str(info.get("role", "Unknown"))
        output = str(info.get("output", ""))
        if (
            role not in {"Algorithm Designer", "Test Analyst"}  # no 策略比较严格
            and output.startswith("```python")
            and output.endswith("```")  
        ):
            code = output.split("```python\n")[-1].split("\n```")[0]
            is_solved, feedback, _ = self._executor.execute(
                code,
                extract_docstring_tests(task),
                timeout=10,
            )
            return (
                f"Agent {agent_id} as a {role}:\n\n"
                f"The code written by the agent is:\n\n{output}\n\n"
                f" Whether it passes internal testing?\n{is_solved}.\n\n"
                f"The feedback is:\n\n {feedback}.\n\n"
            )
        return f"Agent {agent_id} as a {role} provides the following info: {output}\n\n"

    def _build_runtime_user_prompt( # 除了初始化以外的两个阶段都会调用这个函数
        self,
        task: str,
        spatial_info: Dict[str, Dict[str, Any]],
        prefix: str = "The task is:\n\n",
        execution_mode: str = "no",
    ) -> str:
        few_shot = FEW_SHOT_DATA.get(self.role, "")
        prompt = f"{few_shot}\n\n{prefix}{task}\n" if few_shot else f"{prefix}{task}\n"
        if spatial_info:
            prompt += "At the same time, the outputs and feedbacks of other agents are as follows:\n\n"
            for agent_id, info in spatial_info.items():
                if execution_mode == "no":
                    prompt += self._format_no_mode_peer_output(task, agent_id, info)
                else:
                    prompt += self._format_peer_output(
                        task,
                        agent_id,
                        info,
                        execution_mode=execution_mode,
                    )
            prompt += " \n\n"
        return prompt

    def _build_prefix_user_prompt(
        self,
        spatial_info: Dict[str, Dict[str, Any]],
        prefix: str = "The task is:\n\n",
    ) -> str:
        few_shot = FEW_SHOT_DATA.get(self.role, "")
        prompt = (
            f"{few_shot}\n\n{prefix}{{user_question}}\n"
            if few_shot
            else f"{prefix}{{user_question}}\n"
        )
        if spatial_info:
            prompt += "At the same time, the outputs and feedbacks of other agents are as follows:\n\n"
            for agent_id, info in spatial_info.items():
                prompt += self._format_peer_output(
                    "{user_question}",
                    agent_id,
                    info,
                    is_initialization=True,
                )
            prompt += " \n\n"
        return prompt

    def _execute(
        self,
        ctx: RunContext,
        spatial_info: Dict[str, Dict[str, Any]],
    ) -> str:
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_runtime_user_prompt(
            ctx.task,
            spatial_info,
            prefix=ctx.prefix,
            execution_mode=ctx.execution_mode,
        )
        return self._generate(ctx, system_prompt, user_prompt)
