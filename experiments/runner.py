"""Shared graph execution, scoring output and online tree calibration."""

import json
import time
from pathlib import Path

from MyAgent.agents import AgentRegistry
from MyAgent.graph import Graph
from MyAgent.models import load_model
from MyAgent.settings import settings
from MyAgent.speculation import load_decoder
from MyAgent.utils.records import (
    collect_sample_latency, downstream_ttft, sample_tokens_per_second,
)


def sample_count(dataset, limit):
    count = len(dataset) if limit is None else min(limit, len(dataset))
    if count < 1:
        raise ValueError("Evaluation requires at least one sample.")
    return count


def reserve_outputs(path, public_config):
    path = Path(path)
    if path.suffix != ".jsonl":
        raise ValueError("Use a results filename ending in .jsonl.")
    config = path.with_name(f"{path.stem}_config.json")
    tree = path.with_name(f"{path.stem}_tree.json")
    for candidate in (path, config, tree):
        if candidate.exists() or candidate.is_symlink():
            raise FileExistsError(f"Choose a fresh output path; {candidate} already exists.")
    contents = json.dumps(public_config, ensure_ascii=False, allow_nan=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The API reserves the result stem before loading the model.
    with path.open("x", encoding="utf-8"):
        pass
    try:
        with config.open("x", encoding="utf-8") as handle:
            handle.write(contents + "\n")
    except Exception:
        path.unlink()
        raise
    return path


def configure_warmup(enabled):
    from MyAgent.speculation.collab import config, decode

    if enabled:
        config.TREE_PATH = decode.TREE_PATH = "full81"
    config.TRACE_DRAFT = decode.TRACE_DRAFT = enabled


def finish_warmup(output_path, warmup_samples, paths):
    from MyAgent.speculation.collab.decode import set_cached_default_tree_template
    from MyAgent.speculation.collab.online_tree_optimizer import optimize_template_from_selected_paths

    if not paths:
        raise ValueError("Warmup produced no token-recycle traces for tree optimization.")
    template = optimize_template_from_selected_paths(paths, target_nodes=61)
    updated = set_cached_default_tree_template(template, label=f"online_opt61_after_{warmup_samples}")
    if not updated:
        raise RuntimeError("No active collaborative decoder received the learned tree.")
    tree_path = output_path.with_name(f"{output_path.stem}_tree.json")
    with tree_path.open("x", encoding="utf-8") as handle:
        json.dump({"warmup_samples": warmup_samples, "target_nodes": 61,
                   "selected_path_rows": len(paths), "template": template}, handle, indent=2)
        handle.write("\n")
    configure_warmup(False)


class Evaluation:
    def __init__(self, args, domain, agent_name, count):
        self.args = args
        self.count = count
        self.completed = 0
        self.correct = 0
        self.warmup = args.online_opt61_warmup_samples
        self.warmup_paths = []
        if len(args.agent_nums) != 1 or args.agent_nums[0] < 1:
            raise ValueError("The worker count must be a positive integer.")
        load_decoder(settings.spec_decode)
        self.path = reserve_outputs(args.output_path, args.public_config)
        if self.warmup:
            configure_warmup(True)
        self.llm = load_model(args)
        common = {"domain": domain, "llm_name": args.model_name, "llm": self.llm}
        agent_class = AgentRegistry.get_class(agent_name)
        math_roles = ("Math Solver", "Mathematical Analyst", "Programming Expert", "Inspector")
        workers = []
        for i in range(args.agent_nums[0]):
            role = math_roles[min(i, len(math_roles) - 1)] if domain == "gsm8k" else agent_class.get_role(domain, i)
            workers.append(AgentRegistry.get(agent_name, role=role, **common))
        decision = AgentRegistry.get(args.decision_method, **common) if args.decision_method else None
        self.graph = Graph(workers=workers, decision_node=decision, graph_mode=getattr(args, "mode", "DAG"),
                           llm=self.llm)

    def infer(self, task, index, subject=None):
        output_path = str(self.path)
        with collect_sample_latency(output_path, task, index) as latency_records:
            start = time.perf_counter()
            self.graph.run(
                task, execution_mode=self.args.execution_mode, prefix=self.args.prefix,
                output_path=output_path, sample_index=index, sample_subject=subject,
            )
            elapsed = time.perf_counter() - start
        if self.completed < self.warmup:
            from MyAgent.speculation.collab.online_tree_optimizer import collect_full81_selected_paths_from_latency_records

            self.warmup_paths.extend(collect_full81_selected_paths_from_latency_records(latency_records))
        nodes = {
            str(node_id): {"role": node.role, "output": node.outputs[-1] if node.outputs else "",
                           "execution_time": round(node.execution_time, 4)}
            for node_id, node in self.graph.nodes.items()
        }
        # The decision node has ID 0. Without one, the first worker's output is scored.
        answer = str(nodes[min(nodes, key=int)]["output"])
        return answer, {
            "node_outputs": nodes,
            "tokens_per_second": sample_tokens_per_second(latency_records),
            "ttft": downstream_ttft(latency_records, self.args.execution_mode),
            "inference_time": round(elapsed, 4),
        }

    def save(self, record):
        self.completed += 1
        self.correct += int(record["is_correct"])
        record["accuracy"] = self.correct / self.completed
        if self.warmup:
            record["online_opt61_phase"] = "warmup_full81" if self.completed <= self.warmup else "learned"
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        if self.completed == self.warmup:
            finish_warmup(self.path, self.warmup, self.warmup_paths)
            self.warmup_paths.clear()
        print(f"[{self.completed}/{self.count}] accuracy={self.correct}/{self.completed}", flush=True)
