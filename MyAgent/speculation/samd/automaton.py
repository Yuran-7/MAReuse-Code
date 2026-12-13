from typing import List, Optional

import torch

from ..collab.automaton import CandidateType, DynSAM, TokenRecycle
from ..collab.automaton.automaton import _build_tree_buffers


class Automaton(torch.nn.Module):
    def __init__(
        self,
        n_predicts: int = 40,
        len_threshold: int = 5,
        sam: Optional[DynSAM] = None,
        token_recycle: Optional[TokenRecycle] = None,
        tree_path: Optional[str] = None,
        tree: Optional[List[List[int]]] = None,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.n_predicts = n_predicts
        self.sam = sam if sam is not None else DynSAM(n_predicts, device=device)
        self.token_recycle = token_recycle if token_recycle is not None else TokenRecycle(
            tree=tree,
            tree_path=tree_path,
            dtype=dtype,
            device=device,
        )

        self.sam.n_predicts = n_predicts
        self.len_threshold = len_threshold
        self.max_num_draft = max(n_predicts, len(self.token_recycle.tree))
        self.tree_buffers = _build_tree_buffers(self.token_recycle.tree, torch.device(device))
        self.tree_attn_mask = self.tree_buffers["tree_attn_mask"]
        self.tree_position_ids = self.tree_buffers["tree_position_ids"]
        self.tree_retrieve_indices = self.tree_buffers["tree_retrieve_indices"]

    def reset(self) -> None:
        self.sam.reset()

    def active_tree_retrieve_indices(self):
        return self.tree_retrieve_indices

    def lookup(self, start_token: int):
        index, match_length = self.sam.lookup(start_token)
        if match_length >= self.len_threshold:
            seq = self.sam.gen_draft(index, start_token)
            return CandidateType.sequence, seq
        tree_tokens = self.token_recycle.gen_draft(start_token)
        return CandidateType.tree, tree_tokens

    def update_retrieval(self, tokens: torch.Tensor) -> None:
        self.sam.add_tokens(tokens.tolist())

    def update_logits(
        self,
        tree_tokens: torch.Tensor,
        tree_logits: torch.Tensor,
    ) -> None:
        self.token_recycle.update(
            tree_tokens=tree_tokens,
            tree_logits=tree_logits,
        )
