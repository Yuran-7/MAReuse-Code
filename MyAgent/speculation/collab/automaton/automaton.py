from collections import namedtuple
from enum import Enum
from time import perf_counter
from typing import Dict, List, Optional

import torch

from .dynsam import DynSAM
from .dynamic_global_span_index import DynamicGlobalSpanIndex
from .fixed_local_ngram_index import FixedLocalNgramIndex
from .static_ngram_index import StaticNgramIndex
from .tokenrecycle import TokenRecycle, tree_template_to_adj


class CandidateType(str, Enum):
    sequence = "sequence"
    tree = "tree"


Candidates = namedtuple("Candidates", ["type", "tokens", "candidate_tokens"])


class _NullGlobalRetriever:
    max_num_draft = 0

    def reset(self):
        pass

    def reset_cursor(self):
        pass

    def discard_pending(self):
        pass

    def set_role(self, role: Optional[str]):
        del role

    def seed_tokens(self, tokens: List[int], *, role: str = "default", source: str = "few_shot"):
        del tokens, role, source

    def stage_tokens(self, tokens: List[int], *, role: str = "default", source: str = "history"):
        del tokens, role, source

    def commit_pending(self):
        pass

    def observe_tokens(self, tokens: List[int]):
        del tokens

    def lookup(self, token: int, role: Optional[str] = None):
        del token, role
        return None, 0

    def gen_draft(self, match, start_token: int):
        del match
        return [int(start_token)]


def _pad_path(path, length, pad_value=-1):
    return path + [pad_value] * (length - len(path))


def _build_tree_buffers(
    tree: List[List[int]],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    num_nodes = len(tree)

    anc_dict = {0: -1}
    for node_id, childs in enumerate(tree):
        for child in childs:
            anc_dict[child] = node_id

    level_dict = {0: 0}
    for node_id in range(1, num_nodes):
        level_dict[node_id] = level_dict[anc_dict[node_id]] + 1

    tree_attn_mask = torch.eye(num_nodes, num_nodes)
    for node_id in range(num_nodes):
        ancs = [node_id]
        x = node_id
        while x != -1:
            ancs.append(x)
            x = anc_dict[x]
        ancs = torch.tensor(ancs, dtype=torch.long)
        tree_attn_mask[node_id, ancs] = True
    tree_attn_mask = tree_attn_mask.view(1, 1, num_nodes, num_nodes)

    tree_position_ids = torch.zeros((1, num_nodes), dtype=torch.long)
    for i in range(num_nodes):
        tree_position_ids[:, i] = level_dict[i]

    max_level = max(level_dict.values()) + 1
    retrieve_indices_nest = []
    for node_id, childs in enumerate(tree):
        if len(childs) != 0:
            continue
        retrieve_indices = [node_id]
        while retrieve_indices[-1] != 0:
            retrieve_indices.append(anc_dict[retrieve_indices[-1]])
        retrieve_indices_nest.append(list(reversed(retrieve_indices)))

    retrieve_indices_nest = reversed(retrieve_indices_nest)
    retrieve_indices_nest = [_pad_path(x, max_level) for x in retrieve_indices_nest]
    tree_retrieve_indices = torch.tensor(retrieve_indices_nest, dtype=torch.long)

    tree_buffers = {
        "tree_attn_mask": tree_attn_mask,
        "tree_position_ids": tree_position_ids,
        "tree_retrieve_indices": tree_retrieve_indices,
    }
    return {k: (v.to(device) if v is not None else v) for k, v in tree_buffers.items()}


class Automaton(torch.nn.Module):
    def __init__(
        self,
        n_predicts: int = 40,
        len_threshold: int = 5,
        token_recycle: TokenRecycle = None,
        tree_path: Optional[str] = None,
        tree: Optional[List[List[int]]] = None,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
        global_retriever: str = "dynamic",
        local_retriever: str = "sam",
        fixed_local_anchor_len: int = 5,
        fixed_local_candidate_budget: int = 8,
        enable_token_recycle: bool = True,
    ) -> None:
        super().__init__()
        self.n_predicts = n_predicts
        self.device = device
        self.global_retriever_type = str(global_retriever or "dynamic").strip().lower()
        if self.global_retriever_type in {"dynamic", "dynamic_span"}:
            self.global_retriever = DynamicGlobalSpanIndex(device=device)
        elif self.global_retriever_type in {"static_ngram", "static"}:
            self.global_retriever = StaticNgramIndex(device=device)
        elif self.global_retriever_type in {"none", "off", "disabled"}:
            self.global_retriever = _NullGlobalRetriever()
        else:
            raise ValueError(f"Unknown global retriever: {self.global_retriever_type}")
        self.local_retriever_type = local_retriever
        self.local_sam = DynSAM(n_predicts, device=device)
        self.fixed_local = FixedLocalNgramIndex(
            n_predicts,
            anchor_len=fixed_local_anchor_len,
            candidate_budget=fixed_local_candidate_budget,
            device=device,
        )
        self.enable_token_recycle = enable_token_recycle
        self._active_tree_variant = "default"
        if enable_token_recycle:
            self.token_recycle = token_recycle if token_recycle is not None else TokenRecycle(
                tree=tree,
                tree_path=tree_path,
                dtype=dtype,
                device=device,
            )
            tree_for_buffers = self.token_recycle.tree
        else:
            self.token_recycle = None
            tree_for_buffers = [[]]

        self.local_sam.n_predicts = n_predicts
        self.fixed_local.n_predicts = n_predicts
        self.len_threshold = len_threshold
        self.max_num_draft = max(
            n_predicts,
            len(tree_for_buffers),
            int(getattr(self.global_retriever, "max_num_draft", n_predicts)),
        )
        self.tree_buffers = _build_tree_buffers(tree_for_buffers, device)
        self.tree_buffer_variants = {"default": self.tree_buffers}
        self.max_num_draft = max(
            self.max_num_draft,
            *(int(buffers["tree_position_ids"].shape[-1]) for buffers in self.tree_buffer_variants.values()),
        )
        self.tree_attn_mask = self.tree_buffers["tree_attn_mask"]
        self.tree_position_ids = self.tree_buffers["tree_position_ids"]
        self.tree_retrieve_indices = self.tree_buffers["tree_retrieve_indices"]
        self.last_lookup_info = None

    def active_tree_buffers(self):
        return self.tree_buffer_variants.get(self._active_tree_variant, self.tree_buffers)

    def active_tree_attn_mask(self):
        return self.active_tree_buffers()["tree_attn_mask"]

    def active_tree_position_ids(self):
        return self.active_tree_buffers()["tree_position_ids"]

    def active_tree_retrieve_indices(self):
        return self.active_tree_buffers()["tree_retrieve_indices"]

    def set_default_token_recycle_template(
        self,
        tree_template: List[List[int]],
        *,
        label: str = "online",
    ) -> None:
        if not self.enable_token_recycle or self.token_recycle is None:
            return
        tree = tree_template_to_adj(tree_template)
        self.token_recycle.tree = tree
        self.tree_buffers = _build_tree_buffers(tree, torch.device(self.device))
        self.tree_buffer_variants["default"] = self.tree_buffers
        self.tree_attn_mask = self.tree_buffers["tree_attn_mask"]
        self.tree_position_ids = self.tree_buffers["tree_position_ids"]
        self.tree_retrieve_indices = self.tree_buffers["tree_retrieve_indices"]
        self.max_num_draft = max(
            self.n_predicts,
            len(tree),
            int(getattr(self.global_retriever, "max_num_draft", self.n_predicts)),
            *(int(buffers["tree_position_ids"].shape[-1]) for buffers in self.tree_buffer_variants.values()),
        )
        self._active_tree_variant = "default"
        self.last_lookup_info = None
        self.online_tree_label = str(label)

    def reset(self):
        self.global_retriever.reset_cursor()
        self.local_sam.reset_cursor()
        self.fixed_local.reset_cursor()

    def reset_local(self):
        self.local_sam.reset()
        self.fixed_local.reset()
        self.global_retriever.discard_pending()
        self._active_tree_variant = "default"

    def set_global_role(self, role: str):
        self.global_retriever.set_role(role)

    def seed_local(self, tokens: torch.Tensor):
        self.local_sam.add_tokens(tokens.tolist())
        self.fixed_local.add_tokens(tokens.tolist())
        self.local_sam.reset_cursor()
        self.fixed_local.reset_cursor()

    def seed_global(self, tokens: torch.Tensor, role: str = "default"):
        self.global_retriever.seed_tokens(tokens.tolist(), role=role, source="few_shot")
        self.global_retriever.reset_cursor()    # _context = []

    def stage_global(self, tokens, role: str):
        tokens_list = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
        self.global_retriever.stage_tokens(tokens_list, role=role, source="history")

    def commit_global(self):
        self.global_retriever.commit_pending()

    def observe_retrieval(self, tokens: torch.Tensor):
        tokens_list = tokens.tolist()
        self.global_retriever.observe_tokens(tokens_list)
        self.local_sam.observe_tokens(tokens_list)
        self.fixed_local.observe_tokens(tokens_list)

    def lookup(self, start_token: int):
        self._active_tree_variant = "default"
        info = {
            "start_token": int(start_token),
            "local_retriever": str(self.local_retriever_type),
            "global_retriever": str(self.global_retriever_type),
            "local_match_length": 0,
            "global_match_length": 0,
        }
        if self.local_retriever_type == "sam":
            index, match_length = self.local_sam.lookup(start_token)
            info["local_match_length"] = int(match_length)
            if match_length >= self.len_threshold:
                seq = self.local_sam.gen_draft(index, start_token)
                info.update(
                    {
                        "source": "local_sam",
                        "candidate_type": CandidateType.sequence.value,
                        "draft_length": len(seq),
                    }
                )
                self.last_lookup_info = info
                return CandidateType.sequence, seq
        elif self.local_retriever_type == "fixed_ngram":
            index, match_length = self.fixed_local.lookup(start_token)
            info["local_match_length"] = int(match_length)
            if match_length >= self.len_threshold:
                seq = self.fixed_local.gen_draft(index, start_token)
                info.update(
                    {
                        "source": "local_fixed_ngram",
                        "candidate_type": CandidateType.sequence.value,
                        "draft_length": len(seq),
                    }
                )
                self.last_lookup_info = info
                return CandidateType.sequence, seq
        elif self.local_retriever_type != "none":
            raise ValueError(f"Unknown local retriever: {self.local_retriever_type}")

        if isinstance(self.global_retriever, _NullGlobalRetriever):
            index, match_length = self.global_retriever.lookup(start_token)
            global_lookup_time = 0.0
            global_lookup_count = 0
        else:
            global_lookup_start = perf_counter()
            index, match_length = self.global_retriever.lookup(start_token)
            global_lookup_time = perf_counter() - global_lookup_start
            global_lookup_count = 1
        info["global_lookup_time"] = float(global_lookup_time)
        info["global_lookup_count"] = int(global_lookup_count)
        info["global_match_length"] = int(match_length)
        if index is not None:
            seq = self.global_retriever.gen_draft(index, start_token)
            info.update(
                {
                    "source": f"global_{self.global_retriever_type}",
                    "candidate_type": CandidateType.sequence.value,
                    "draft_length": len(seq),
                }
            )
            self.last_lookup_info = info
            return CandidateType.sequence, seq

        if not self.enable_token_recycle:
            info.update(
                {
                    "source": "single_token_fallback",
                    "candidate_type": CandidateType.sequence.value,
                    "draft_length": 1,
                }
            )
            self.last_lookup_info = info
            return CandidateType.sequence, [start_token]

        self._active_tree_variant = "default"
        tree_tokens = self.token_recycle.gen_draft(start_token)
        info.update(
            {
                "source": "token_recycle",
                "candidate_type": CandidateType.tree.value,
                "tree_variant": "default",
                "draft_length": len(tree_tokens),
            }
        )
        self.last_lookup_info = info
        return CandidateType.tree, tree_tokens

    def record_token_recycle_acceptance(self, accepted_tokens: int):
        del accepted_tokens

    def update(
        self,
        tokens: Optional[torch.Tensor] = None,
        tree_tokens: Optional[torch.Tensor] = None,
        tree_logits: Optional[torch.Tensor] = None,
    ):
        self.update_retrieval(tokens)
        self.update_logits(tree_tokens, tree_logits)

    def update_retrieval(self, tokens: torch.Tensor):
        tokens_list = tokens.tolist()
        self.global_retriever.observe_tokens(tokens_list)
        self.local_sam.add_tokens(tokens_list)
        self.fixed_local.add_tokens(tokens_list)

    def update_logits(
        self,
        tree_tokens: torch.Tensor,
        tree_logits: torch.Tensor,
    ):
        if not self.enable_token_recycle:
            return
        self.token_recycle.update(
            tree_tokens=tree_tokens,
            tree_logits=tree_logits,
        )
