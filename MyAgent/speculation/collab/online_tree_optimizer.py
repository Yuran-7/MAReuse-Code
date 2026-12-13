from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, List, Sequence

from .tree_template import choose_tree_template


ROOT = 0


def _full81_paths() -> List[tuple[int, ...]]:
    return [()] + [tuple(path) for path in choose_tree_template("full81")]


PATHS = _full81_paths()
PATH_TO_NODE = {path: node for node, path in enumerate(PATHS)}
PARENT = {ROOT: -1}
for node, path in enumerate(PATHS[1:], start=1):
    PARENT[node] = PATH_TO_NODE[path[:-1]]


def _replay_value(selected_path: Sequence[int], nodes: set[int]) -> int:
    value = 0
    for node in selected_path:
        if int(node) not in nodes:
            break
        value += 1
    return value


def optimize_template_from_selected_paths(
    selected_paths: Iterable[Sequence[int]],
    *,
    target_nodes: int = 61,
) -> List[List[int]]:
    rows = [tuple(int(node) for node in path) for path in selected_paths if path]
    selected = {ROOT}
    target_nodes = max(1, min(int(target_nodes), len(PATHS)))

    while len(selected) < target_nodes:
        current_values = [_replay_value(row, selected) for row in rows]
        gains = Counter()
        for row, current in zip(rows, current_values):
            if current >= len(row):
                continue
            next_node = row[current]
            if next_node in selected:
                continue
            if PARENT.get(next_node) in selected:
                gains[next_node] += 1

        candidates = [
            node
            for node in range(1, len(PATHS))
            if node not in selected and PARENT[node] in selected
        ]
        if not candidates:
            break
        if gains:
            best = max(
                candidates,
                key=lambda node: (
                    gains[node],
                    -len(PATHS[node]),
                    tuple(-part for part in PATHS[node]),
                ),
            )
        else:
            best = min(candidates, key=lambda node: (len(PATHS[node]), PATHS[node]))
        selected.add(best)

    return [list(path) for node, path in enumerate(PATHS) if node in selected and node != ROOT]


def collect_full81_selected_paths_from_latency_records(
    latency_records: Iterable[dict[str, Any]],
    *,
    max_index: int | None = None,
) -> List[tuple[int, ...]]:
    selected_paths: List[tuple[int, ...]] = []
    for record in latency_records:
        if max_index is not None:
            try:
                if int(record.get("index")) > int(max_index):
                    continue
            except (TypeError, ValueError):
                continue
        for step in record.get("collab_draft_trace") or []:
            source = str(step.get("source", ""))
            if not source.startswith("token_recycle"):
                continue
            selected = step.get("selected_path_indices") or []
            if selected:
                selected_paths.append(tuple(int(item) for item in selected))
    return selected_paths
