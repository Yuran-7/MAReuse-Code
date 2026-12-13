from __future__ import annotations

from typing import List, Optional

import torch

from ..tree_template import choose_tree_template


TOPK = 8


def tree_template_to_adj(tree_template: List[List[int]]) -> List[List[int]]:
    path_to_node = {(): 0}
    tree: List[List[int]] = [[]]

    for path in tree_template:
        path_key = tuple(path)
        parent_key = path_key[:-1]
        if parent_key not in path_to_node:
            raise ValueError(f"Tree template parent path is missing: {list(parent_key)}")
        if path_key in path_to_node:
            raise ValueError(f"Duplicate tree template path: {path}")

        node_id = len(tree)
        path_to_node[path_key] = node_id
        tree.append([])
        tree[path_to_node[parent_key]].append(node_id)

    return tree


def load_token_recycle_tree(
    tree_path: Optional[str] = None,
) -> List[List[int]]:  # 得到tree这个数据结构
    default_version = "fixed61"
    version = default_version if tree_path is None else tree_path
    if version.endswith(".json"):
        version = default_version

    tree_template = choose_tree_template(version)
    tree = tree_template_to_adj(tree_template)
    print("tree_template:", version)
    print("len_tree:", len(tree))
    return tree


class TokenRecycle(torch.nn.Module):
    def __init__(
        self,
        tree: Optional[List[List[int]]] = None,
        tree_path: Optional[str] = None,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.dtype = dtype
        self.device = device
        self.tree = tree if tree is not None else load_token_recycle_tree(tree_path)
        self.tree_variants = {}
        self.cache = {} # 邻接矩阵

    def add_tree_variant(self, name: str, tree_path: Optional[str]):
        normalized_name = str(name).strip()
        if not normalized_name:
            return
        self.tree_variants[normalized_name] = load_token_recycle_tree(tree_path)

    def logits_to_topk(self, logits: torch.Tensor) -> List[List[int]]:  # 传入的logits形状[num_tokens, vocab_size]
        topk_nest = logits.topk(k=TOPK).indices.tolist()
        return topk_nest    # topk_nest的形状[num_tokens, topk]，元素是真正的token id

    def update(
        self,
        tree_tokens: torch.Tensor,
        tree_logits: torch.Tensor,
    ):
        tree_tokens = tree_tokens.tolist()
        topk_nest = self.logits_to_topk(tree_logits)
        for token, topk in zip(tree_tokens, topk_nest):
            self.cache[token] = topk

    def gen_draft(self, start_token: int, tree_name: Optional[str] = None) -> List[int]:
        tree = self.tree_variants.get(str(tree_name or "").strip(), self.tree)
        tree_tokens = [start_token] + [0] * (len(tree) - 1)    # len(self.tree) 是 61
        for node_id, childs in enumerate(tree):
            token = tree_tokens[node_id]
            if token not in self.cache:
                continue
            topk = self.cache[token]
            for child_id, child in enumerate(childs):
                tree_tokens[child] = topk[child_id]
        return tree_tokens  # 按宽度优先 / 层序排列的一维数组
