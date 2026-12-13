from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Sequence

from MyAgent.utils import update_latency_record

from .node import Node, RunContext


class Graph:
    def __init__(
        self,
        workers: Sequence[Node],
        decision_node: Optional[Node] = None,
        *,
        graph_mode: str = "DAG",
        fixed_spatial_masks: Optional[List[List[int]]] = None,
        llm: Any = None,
    ):
        self.nodes: Dict[str, Node] = {}
        self.decision_node: Optional[Node] = decision_node

        for index, node in enumerate(workers, start=1):
            if not node.id:
                node.id = str(index)
            if node.llm is None and llm is not None:
                node.llm = llm
            self.add_node(node)

        if decision_node is not None:
            if not decision_node.id:
                decision_node.id = "0"
            if decision_node.llm is None and llm is not None:
                decision_node.llm = llm
            self.add_node(decision_node)

        self.llm = llm
        # 按拓扑执行顺序排列的有序字典：{节点ID: [前置依赖的上游节点ID列表]}
        # 例（3 worker + 1 decision 默认 DAG）：
        # {"1": [], "2": ["1"], "3": ["1", "2"], "0": ["1", "2", "3"]}
        self.topology: Dict[str, List[str]] = self._build_topology(
            graph_mode, fixed_spatial_masks
        )

    def add_node(self, node: Node) -> None:
        if node.id in self.nodes:
            raise ValueError(f"Duplicate node id: {node.id}")
        self.nodes[node.id] = node

    def reset_runtime_state(self) -> None:
        for node in self.nodes.values():
            node.reset_runtime_state()

    def get_worker_nodes(self) -> List[Node]:
        return [
            node
            for node_id, node in self.nodes.items()
            if self.decision_node is None or node_id != self.decision_node.id
        ]

    def _build_topology(
        self,
        graph_mode: str,
        fixed_spatial_masks: Optional[List[List[int]]],
    ) -> Dict[str, List[str]]:
        if graph_mode not in {"DAG", "Debate"}:
            raise ValueError("Unsupported mode. Expected DAG or Debate.")

        worker_ids = [node.id for node in self.get_worker_nodes()]
        num_workers = len(worker_ids)
        if fixed_spatial_masks is not None:
            spatial_masks = fixed_spatial_masks
        elif graph_mode == "DAG":
            # 严格上三角 0/1 邻接矩阵
            spatial_masks = [[1 if i < j else 0 for j in range(num_workers)] for i in range(num_workers)]
        else:
            spatial_masks = [[0] * num_workers for _ in range(num_workers)]

        if len(spatial_masks) != num_workers or any(len(row) != num_workers for row in spatial_masks):
            raise ValueError("The fixed_spatial_masks doesn't match the number of agents.")

        predecessors: Dict[str, List[str]] = {node_id: [] for node_id in self.nodes}
        successors: Dict[str, List[str]] = {node_id: [] for node_id in self.nodes}

        for i, src_id in enumerate(worker_ids):
            for j, dst_id in enumerate(worker_ids):
                if spatial_masks[i][j] and dst_id not in successors[src_id]:
                    successors[src_id].append(dst_id)
                    predecessors[dst_id].append(src_id)

        if self.decision_node is not None:
            decision_id = self.decision_node.id
            for node_id in self.nodes:
                if node_id != decision_id and decision_id not in successors[node_id]:
                    successors[node_id].append(decision_id)
                    predecessors[decision_id].append(node_id)

        in_degree = {node_id: len(preds) for node_id, preds in predecessors.items()}
        queue = deque(node_id for node_id, deg in in_degree.items() if deg == 0)
        order: List[str] = []   # 拓扑排序要收集的节点结果
        while queue:
            current_id = queue.popleft()
            order.append(current_id)
            for succ_id in successors[current_id]:
                in_degree[succ_id] -= 1
                if in_degree[succ_id] == 0:
                    queue.append(succ_id)

        if len(order) != len(self.nodes):
            raise ValueError("Graph execution failed because the graph is not a DAG.")

        return {node_id: predecessors[node_id] for node_id in order}

    def get_spatial_info(
        self,
        node_id: str,
        *,
        include_empty: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        '''收集 node_id 所有上游节点的角色与最新输出，格式：{上游ID: {"role": 角色名, "output": 输出文本}}

        例（默认 DAG，node_id="3"，前驱为 ["1", "2"]）：
        - 运行阶段 (include_empty=False):
          {"1": {"role": "Math Solver", "output": "Agent 1 的回答..."},
           "2": {"role": "Mathematical Analyst", "output": "Agent 2 的回答..."}}
        - 前缀初始化阶段 (include_empty=True，尚无输出):
          {"1": {"role": "Math Solver", "output": ""},
           "2": {"role": "Mathematical Analyst", "output": ""}}
        '''
        spatial_info: Dict[str, Dict[str, Any]] = {}
        for pred_id in self.topology.get(node_id, ()):
            predecessor = self.nodes[pred_id]
            predecessor_outputs = predecessor.outputs
            if isinstance(predecessor_outputs, list):
                if not predecessor_outputs and not include_empty:
                    continue
                predecessor_output = predecessor_outputs[-1] if predecessor_outputs else ""
            else:
                predecessor_output = predecessor_outputs
            spatial_info[pred_id] = {
                "role": predecessor.role,
                "output": predecessor_output,
            }
        return spatial_info

    def needs_prefix_initialization(self) -> bool:
        return any(node.needs_prefix_initialization() for node in self.nodes.values())

    def initialize_prefixes(self, ctx: RunContext) -> None:
        if not self.needs_prefix_initialization():
            return
        for node_id in self.topology:
            try:
                self.nodes[node_id].initialize(
                    ctx,
                    self.get_spatial_info(node_id, include_empty=True),
                )
            except Exception as exc:
                print(
                    f"[Graph.initialize_prefixes] node_id={node_id}, "
                    f"error={type(exc).__name__}: {exc}"
                )
                raise

    def run_node(self, node_id: str, ctx: RunContext) -> None:
        try:
            self.nodes[node_id].run(ctx, self.get_spatial_info(node_id))
        except Exception as exc:
            print(
                f"[Graph.run_node] node_id={node_id}, "
                f"error={type(exc).__name__}: {exc}"
            )
            raise

    def run(
        self,
        inputs: str,
        execution_mode: str = "no",
        prefix: str = "",
        output_path: Optional[str] = None,
        sample_index: Optional[int] = None,
        sample_subject: Optional[str] = None,
    ) -> None:
        ctx = RunContext(
            task=inputs,
            execution_mode=execution_mode,
            prefix=prefix,
            output_path=output_path,
            sample_index=sample_index,
            sample_subject=sample_subject,
        )
        self.reset_runtime_state()
        try:
            if ctx.use_kv_reuse:
                self.initialize_prefixes(ctx)
            for node_id in self.topology:
                self.run_node(node_id, ctx)

            if self.llm is not None and hasattr(self.llm, "commit_collab_global_history"):
                commit_time = self.llm.commit_collab_global_history()
                if commit_time and commit_time > 0:
                    update_latency_record(
                        ctx.output_path,
                        message=ctx.task,
                        agent_id=0,
                        updates={"collab_commit_global_time": float(commit_time)},
                    )
        finally:
            if self.llm is not None and hasattr(self.llm, "clear_request_kv_cache"):
                self.llm.clear_request_kv_cache(ctx.task)
