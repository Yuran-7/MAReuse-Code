from __future__ import annotations

from typing import Any, Dict, List, Optional

from MyAgent.agents.agent_registry import AgentRegistry
from MyAgent.graph.node import Node, RunContext
from MyAgent.prompt.gsm8k_prompt import (
    GSM8K_SINGLE_AGENT_TEXT_DECISION_PROMPT,
    GSM8K_ROLE_PROMPTS,
)
from MyAgent.prompt.humaneval_prompt import (
    HUMANEVAL_DECISION_CONSTRAINT,
    HUMANEVAL_DECISION_ROLE,
)
from MyAgent.prompt.mmlu_prompt import MMLU_DECISION_CONSTRAINT, MMLU_DECISION_ROLE
from MyAgent.tools.coding.python_executor import PyExecutor, execute_code_get_return


def _extract_humaneval_tests(prompt: str) -> List[str]:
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


def _extract_kvcomm_python_code(text: str) -> str:
    return text.split("```python\n")[-1].split("\n```")[0]


@AgentRegistry.register("FinalDecision")
class FinalDecision(Node):
    def __init__(
        self,
        id: Optional[str] = None,
        role: str = "Top Decision-Maker",
        domain: str = "gsm8k",
        llm_name: str = "",
        llm: Any = None,
        max_new_tokens: Optional[int] = None,
    ):
        super().__init__(
            id=id,
            agent_name="FinalDecision",
            domain=domain,
            llm_name=llm_name,
            role=role,
            llm=llm,
        )
        self.max_new_tokens: Optional[int] = max_new_tokens
        self._humaneval_executor = PyExecutor()

    def build_prompt(
        self,
        raw_input: str,
        spatial_info: Dict[str, Dict[str, Any]],
        prefix: str = "",
    ) -> Dict[str, str]:
        system_prompt = self._build_system_prompt(spatial_info=spatial_info)
        user_prompt = self._build_runtime_user_prompt(raw_input, spatial_info, prefix=prefix)
        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }

    def _execute(
        self,
        ctx: RunContext,
        spatial_info: Dict[str, Dict[str, Any]],
    ) -> str:
        if self.domain.lower() == "humaneval":
            self.internal_tests = _extract_humaneval_tests(ctx.task)
            prompts = {
                "system_prompt": self._build_system_prompt(),
                "user_prompt": self._build_runtime_user_prompt(
                    ctx.task,
                    spatial_info,
                    prefix=ctx.prefix,
                    execution_mode=ctx.execution_mode,
                ),
            }
        else:
            prompts = self.build_prompt(ctx.task, spatial_info, prefix=ctx.prefix)

        result = self._generate(
            ctx,
            prompts["system_prompt"],
            prompts["user_prompt"],
            max_tokens=self.max_new_tokens,
        )
        if (
            self.domain.lower() == "gsm8k"
            and self.role == "Programming Expert"
            and hasattr(self.llm, "condition_cache")
        ):
            answer = self._execute_python_answer(result)
            if answer is not None:
                self.llm.condition_cache(
                    ctx.task,
                    f"condition_{self.id}_current",
                    answer,
                    execution_mode=ctx.execution_mode,
                )
        return result

    def _build_system_prompt(
        self,
        spatial_info: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> str:
        domain = self.domain.lower()
        if domain == "gsm8k":
            if self.role == "Top Decision-Maker" and self._has_single_worker(spatial_info):
                return GSM8K_SINGLE_AGENT_TEXT_DECISION_PROMPT
            constraint = GSM8K_ROLE_PROMPTS[self.role].strip()
            return f"{constraint}"
        if domain == "mmlu":
            return f"{MMLU_DECISION_ROLE}\n {MMLU_DECISION_CONSTRAINT}"
        if domain == "humaneval":
            return f"{HUMANEVAL_DECISION_ROLE}.\n {HUMANEVAL_DECISION_CONSTRAINT}"
        raise NotImplementedError(f"Unsupported domain for FinalDecision: {self.domain}")

    def _has_single_worker(
        self,
        spatial_info: Optional[Dict[str, Dict[str, Any]]],
    ) -> bool:
        return len(spatial_info) == 1 if spatial_info is not None else False

    def _build_runtime_user_prompt(
        self,
        task: str,
        spatial_info: Dict[str, Dict[str, Any]],
        prefix: str = "",
        execution_mode: str = "no",
    ) -> str:
        domain = self.domain.lower()
        if domain == "mmlu":
            prompt = f"{prefix}{task}\n"

            if spatial_info:
                prompt += " At the same time, the output of other agents is as follows:\n\n"
                for agent_id, info in spatial_info.items():
                    role = info.get("role", "Unknown")
                    output = str(info.get("output", ""))
                    prompt += (
                        f"Agent {agent_id}, role is {role}, output is:\n\n"
                        f" {output}\n\n"
                    )

            return prompt

        if domain == "humaneval":
            if execution_mode == "no":
                return self._build_humaneval_no_mode_prompt(task, spatial_info, prefix=prefix)

            spatial_str = ""
            internal_tests = _extract_humaneval_tests(task)
            for agent_id, info in spatial_info.items():
                role = str(info.get("role", "Unknown"))
                output = str(info.get("output", ""))
                if role not in {"Algorithm Designer", "Test Analyst"}:
                    code = _extract_kvcomm_python_code(output)
                    is_solved, feedback, _ = self._humaneval_executor.execute(
                        code,
                        internal_tests,
                        timeout=10,
                    )
                    condition_text = (
                        "Whether it passes internal testing?\n"
                        f"{is_solved}.\n\nThe feedback is:\n\n {feedback}."
                    )
                    if hasattr(self.llm, "condition_cache"):
                        self.llm.condition_cache(
                            task,
                            f"condition_{agent_id}_current",
                            condition_text,
                            execution_mode=execution_mode,
                        )
                    spatial_str += (
                        f"Agent {agent_id} as a {role}:\n\nThe code written by the agent is:\n\n"
                        f"{output}\n\n Whether it passes internal testing?\n{is_solved}.\n\n"
                        f"The feedback is:\n\n {feedback}.\n\n"
                    )
                else:
                    spatial_str += (
                        f"Agent {agent_id} as a {role} provides the following info: {output}\n\n"
                    )
            decision_few_shot = ""
            prefix_text = prefix if prefix else "The task is:\n\n"
            prompt = (
                f"{decision_few_shot}{prefix_text}{task}\n At the same time, the output of other agents is as follows:\n\n"
                f"{spatial_str}\n\n"
            )
            return prompt

        decision_few_shot = ""
        prefix_text = prefix
        if self.role == "Top Decision-Maker" and self._has_single_worker(spatial_info):
            agent_id, info = next(iter(spatial_info.items()))
            role = info.get("role", "Unknown")
            output = str(info.get("output", ""))
            return (
                f"{decision_few_shot}{prefix_text} {task}\n\n"
                f"Agent {agent_id} ({role}) proposed this solution:\n\n"
                f"{output}\n\n"
                "Verify only this Agent 1 solution. Do not refer to additional agents. "
                "Return a concise verification and the required final answer line."
            )

        prompt = f"{decision_few_shot} {prefix_text} {task}\n"

        if spatial_info:
            prompt += " At the same time, the output of other agents is as follows:\n\n"
            for agent_id, info in spatial_info.items():
                role = info.get("role", "Unknown")
                output = str(info.get("output", ""))
                if role == "Programming Expert":
                    execution_result = self._execute_python_answer(output)
                    if execution_result is not None:
                        output = f"{output}\n the answer is {execution_result}"
                prompt += (
                    f"Agent {agent_id}, role is {role}, output is:\n\n"
                    f" {output}\n\n"
                )

        return prompt

    def _build_humaneval_no_mode_prompt(
        self,
        task: str,
        spatial_info: Dict[str, Dict[str, Any]],
        prefix: str = "",
    ) -> str:
        spatial_str = ""
        internal_tests = getattr(self, "internal_tests", [])
        for agent_id, info in spatial_info.items():
            role = str(info.get("role", "Unknown"))
            agent_output = str(info.get("output", ""))
            if role not in {"Algorithm Designer", "Test Analyst"}:
                code = agent_output.split("```python\n")[-1].split("\n```")[0]
                is_solved, feedback, _ = self._humaneval_executor.execute(
                    code,
                    internal_tests,
                    timeout=10,
                )
                spatial_str += (
                    f"Agent {agent_id} as a {role}:\n\nThe code written by the agent is:\n\n"
                    f"{agent_output}\n\n Whether it passes internal testing?\n{is_solved}.\n\n"
                    f"The feedback is:\n\n {feedback}.\n\n"
                )
            else:
                spatial_str += (
                    f"Agent {agent_id} as a {role} provides the following info: {agent_output}\n\n"
                )

        decision_few_shot = ""
        prefix_text = prefix if prefix else "The task is:\n\n"
        prompt = (
            f"{decision_few_shot} {prefix_text}{task}\n At the same time, the output of other agents is as follows:\n\n"
            f"{spatial_str}\n\n"
        )
        return prompt

    def _build_prefix_user_prompt(
        self,
        spatial_info: Dict[str, Dict[str, Any]],
        prefix: str = "",
    ) -> str:
        domain = self.domain.lower()
        if domain == "mmlu":
            task_placeholder = "{user_question}"
            prompt = f"{prefix}{task_placeholder}\n"

            if spatial_info:
                prompt += " At the same time, the output of other agents is as follows:\n\n"
                for agent_id, info in spatial_info.items():
                    role = info.get("role", "Unknown")
                    prompt += (
                        f"Agent {agent_id}, role is {role}, output is:\n\n"
                        f" {{agent_{agent_id}_current}}\n\n"
                    )

            return prompt

        if domain == "humaneval":
            task_placeholder = "{user_question}"
            spatial_str = ""
            for agent_id, info in spatial_info.items():
                role = str(info.get("role", "Unknown"))
                output = f"{{agent_{agent_id}_current}}"
                if role not in {"Algorithm Designer", "Test Analyst"}:
                    condition = f"{{condition_{agent_id}_current}}"
                    spatial_str += (
                        f"Agent {agent_id} as a {role}:\n\nThe code written by the agent is:\n\n"
                        f"{output}\n\n Whether it passes internal testing?\n{condition}\n\n"
                    )
                else:
                    spatial_str += (
                        f"Agent {agent_id} as a {role} provides the following info: {output}\n\n"
                    )
            decision_few_shot = ""
            prefix_text = prefix if prefix else "The task is:\n\n"
            prompt = (
                f"{decision_few_shot}{prefix_text}{task_placeholder}\n At the same time, the output of other agents is as follows:\n\n"
                f"{spatial_str}\n\n"
            )
            return prompt

        task_placeholder = "{user_question}"
        decision_few_shot = ""
        prefix_text = prefix
        prompt = f"{decision_few_shot} {prefix_text} {task_placeholder}\n"

        if spatial_info:
            prompt += " At the same time, the output of other agents is as follows:\n\n"
            for agent_id, info in spatial_info.items():
                role = info.get("role", "Unknown")
                output = f"{{agent_{agent_id}_current}}"
                if role == "Programming Expert":
                    output += f"\n the answer is {{condition_{agent_id}_current}}"
                prompt += (
                    f"Agent {agent_id}, role is {role}, output is:\n\n"
                    f" {output}\n\n"
                )

        return prompt

    def _execute_python_answer(self, output: str) -> Any:
        code = self._extract_python_code(output)
        if code is None:
            return None

        return execute_code_get_return(code)

    def _extract_python_code(self, output: str) -> Optional[str]:
        text = output.strip()
        if not text.startswith("```python"):
            return None
        content = text[len("```python") :].strip()
        if content.endswith("```"):
            content = content[:-3].strip()
        return content
