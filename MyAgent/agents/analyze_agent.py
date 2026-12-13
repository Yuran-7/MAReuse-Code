from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from MyAgent.agents.agent_registry import AgentRegistry
from MyAgent.settings import settings
from MyAgent.graph.node import Node, RunContext
from MyAgent.prompt.mmlu_prompt import MMLU_ROLE_SEQUENCE, ROLE_DESCRIPTION
from MyAgent.tools.search.wiki import search_wiki_main


WIKI_TOKEN_LENGTH = 1024
NO_WIKI_SUBJECTS = {
    "high_school_mathematics",
    "elementary_mathematics",
    "high_school_statistics",
    "formal_logic",
    "logical_fallacies",
    "college_computer_science",
    "high_school_computer_science",
    "high_school_physics",
    "conceptual_physics",
    "electrical_engineering",
    "high_school_chemistry",
    "college_chemistry",
    "machine_learning",
    "jurisprudence",
    "moral_scenarios",
    "high_school_microeconomics",
    "professional_accounting",
}
NO_WIKI_MESSAGE = (
    "This problem belongs to {subject}. It should be solved directly from the "
    "question and options; no Wikipedia entity lookup or entity explanation is needed."
)


def find_strings_between_pluses(text: str):
    return re.findall(r"@+([^@]+?)@+", text)


def _normalize_subject(subject: Any) -> str:
    return str(subject or "").strip().lower()


def _read_wiki_replay(directory: Path, index: int, queries: List[str]) -> List[str]:
    path = directory / f"index_{index}.jsonl"
    entries = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                entries.setdefault(row["query"].strip().casefold(), row)
    summaries = []
    for query in queries:
        row = entries.get(query.strip().casefold())
        if row is None:
            raise ValueError(f"No Wiki replay for query {query!r} in {path}")
        if row.get("title") and row.get("summary"):
            summaries.append(f"The summary of {row['title']} in Wikipedia is: {row['summary']}\n")
    return summaries


@AgentRegistry.register("AnalyzeAgent")
class AnalyzeAgent(Node):
    def __init__(
        self,
        id: Optional[str] = None,
        role: Optional[str] = None,
        domain: str = "mmlu",
        llm_name: str = "",
        llm: Any = None,
    ):
        super().__init__(
            id=id,
            agent_name="AnalyzeAgent",
            domain=domain,
            llm_name=llm_name,
            role=role if role is not None else MMLU_ROLE_SEQUENCE[0],
            llm=llm,
        )
        self.wiki_summary = ""

    @classmethod
    def get_role(cls, domain: str, index: int) -> str:
        if domain.lower() != "mmlu":
            raise NotImplementedError(f"Unsupported domain for AnalyzeAgent: {domain}")
        return MMLU_ROLE_SEQUENCE[index % len(MMLU_ROLE_SEQUENCE)]

    def _build_system_prompt(
        self,
        spatial_info: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> str:
        del spatial_info
        if self.domain.lower() != "mmlu":
            raise NotImplementedError(f"Unsupported domain for AnalyzeAgent: {self.domain}")
        return ROLE_DESCRIPTION.get(self.role, "")

    def _limit_wiki_summary(self, text: str) -> str:
        if not text or self.llm is None or not hasattr(self.llm, "local_client"):
            return text
        client = getattr(self.llm, "local_client", None)
        if not client:
            return text
        tokenizer = client["tokenizer"]
        model = client["model"]
        token_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        input_ids = token_ids["input_ids"][:, :WIKI_TOKEN_LENGTH].to(model.device)
        return tokenizer.decode(input_ids[0], skip_special_tokens=True)

    def _limit_wiki_entries(self, entries: List[str]) -> List[str]:
        if not entries or self.llm is None or not hasattr(self.llm, "local_client"):
            return entries
        client = getattr(self.llm, "local_client", None)
        if not client:
            return entries
        tokenizer = client["tokenizer"]
        kept: List[str] = []
        for entry in entries:
            candidate = "".join([*kept, entry])
            token_count = len(tokenizer(candidate, add_special_tokens=False)["input_ids"])
            kept.append(entry)
            if token_count > WIKI_TOKEN_LENGTH:
                break
        return kept

    def _fetch_wiki_summary(
        self,
        task: str,
        spatial_info: Dict[str, Dict[str, Any]],
        output_path: Optional[str] = None,
        sample_index: Optional[int] = None,
        execution_mode: str = "no",
    ) -> Dict[str, str]:
        del output_path
        summaries: Dict[str, str] = {}
        if self.role != "Wiki Searcher":
            return summaries
        cache_conditions = str(execution_mode).strip().lower() != "no"

        for agent_id, info in spatial_info.items():
            if info.get("role") != "Knowledgeable Expert":
                continue
            queries = find_strings_between_pluses(str(info.get("output", "")))
            if not queries:
                wiki = []
            elif settings.wiki_replay_dir is not None:
                if sample_index is None:
                    raise ValueError("MMLU replay requires a dataset row index")
                entries = _read_wiki_replay(settings.wiki_replay_dir, sample_index, queries)
                wiki = self._limit_wiki_entries(entries)
            else:
                wiki = asyncio.run(search_wiki_main(queries))
                if wiki:
                    wiki = [self._limit_wiki_summary("\n".join(wiki))]
            summary_body = "\n".join(wiki).rstrip() if wiki else "No available information."
            summary = (
                "The key entities of the problem are explained in Wikipedia as follows: "
                + summary_body
            )
            summaries[agent_id] = summary
            if cache_conditions and hasattr(self.llm, "condition_cache"):
                self.llm.condition_cache(
                    task,
                    f"condition_{agent_id}_current",
                    summary_body,
                    condition_prefix="",
                    execution_mode=execution_mode,
                )
        return summaries

    def _build_runtime_user_prompt(
        self,
        task: str,
        spatial_info: Dict[str, Dict[str, Any]],
        output_path: Optional[str] = None,
        sample_index: Optional[int] = None,
        execution_mode: str = "no",
    ) -> str:
        prompt = f"The task is: {task}\n"
        spatial_str = ""
        wiki_summaries = self._fetch_wiki_summary(  # 会把condition_{agent_id}_current缓存到llm.condition_cache中
            task,
            spatial_info,
            output_path,
            sample_index,
            execution_mode,
        )

        for agent_id, info in spatial_info.items():
            if self.role == "Wiki Searcher" and info.get("role") == "Knowledgeable Expert":
                summary = wiki_summaries.get(agent_id)
                if summary:
                    self.wiki_summary = summary
                    prompt += summary
            spatial_str += (
                f"Agent {agent_id}, role is {info.get('role', 'Unknown')}, output is:\n\n"
                f" {info.get('output', '')}\n\n"
            )

        if spatial_str:
            prompt += (
                "\n\nAt the same time, the outputs of other agents are as follows:\n\n"
                f"{spatial_str} \n\n"
            )
        return prompt

    def _build_prefix_user_prompt(
        self,
        spatial_info: Dict[str, Dict[str, Any]],
        *, prefix: Optional[str] = None,  # Joint DAGs pass the runtime prefix when comparing worker templates.
    ) -> str:
        task_placeholder = "{user_question}"
        prompt = f"The task is: {task_placeholder}\n"
        spatial_str = ""
        for agent_id, info in spatial_info.items():
            if self.role == "Wiki Searcher" and info.get("role") == "Knowledgeable Expert":
                prompt += (
                    "The key entities of the problem are explained in Wikipedia as follows: "
                    f"{{condition_{agent_id}_current}}"
                )
            spatial_str += (
                f"Agent {agent_id}, role is {info.get('role', 'Unknown')}, output is:\n\n"
                f" {{agent_{agent_id}_current}}\n\n"
            )
        if spatial_str:
            prompt += (
                "\n\nAt the same time, the outputs of other agents are as follows:\n\n"
                f"{spatial_str} \n\n"
            )
        return prompt

    def _execute(
        self,
        ctx: RunContext,
        spatial_info: Dict[str, Dict[str, Any]],
    ) -> str:
        if self.llm is None:
            raise ValueError("AnalyzeAgent requires an 'llm' object.")

        subject = _normalize_subject(ctx.sample_subject)
        if self.role == "Knowledgeable Expert" and subject in NO_WIKI_SUBJECTS:
            result = NO_WIKI_MESSAGE.format(subject=subject)
            if ctx.use_kv_reuse and hasattr(self.llm, "cache_response_text"):
                self.llm.cache_response_text(
                    ctx.task,
                    self.id,
                    result,
                    execution_mode=ctx.execution_mode,
                )    # 专门创建的处理不需要wiki的subject的接口
            return result

        system_prompt = self._build_system_prompt()
        user_prompt = self._build_runtime_user_prompt(
            ctx.task,
            spatial_info,
            output_path=ctx.output_path,
            sample_index=ctx.sample_index,
            execution_mode=ctx.execution_mode,
        )
        result = self._generate(
            ctx,
            system_prompt,
            user_prompt,
        )
        if self.wiki_summary:
            self.wiki_summary = ""
        return result
