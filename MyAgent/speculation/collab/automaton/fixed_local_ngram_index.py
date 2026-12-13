from __future__ import annotations

from collections import defaultdict
from typing import DefaultDict, List, Optional, Tuple


class FixedLocalNgramIndex:
    """Online local fixed-anchor continuation index.

    This mirrors the Local SAM interface used by Automaton, but only matches a
    single fixed anchor length.  It is meant for online ablations rather than as
    a general replacement for SAM.
    """

    def __init__(
        self,
        n_predicts: int = 40,
        anchor_len: int = 5,
        candidate_budget: int = 8,
        device: str = "cuda",
    ) -> None:
        self.n_predicts = n_predicts
        self.anchor_len = anchor_len
        self.candidate_budget = candidate_budget
        self.device = device
        self.input_ids: List[int] = []
        self._index: DefaultDict[Tuple[int, ...], List[int]] = defaultdict(list)
        self._context: List[int] = []

    def reset(self):
        self.input_ids = []
        self._index = defaultdict(list)
        self.reset_cursor()

    def reset_cursor(self):
        self._context = []

    def token_count(self):
        return len(self.input_ids)

    def add_tokens(self, tokens: List[int]):
        if not tokens:
            return
        self.observe_tokens(tokens)
        start = len(self.input_ids)
        self.input_ids.extend(int(token) for token in tokens)
        self._index_new_positions(max(0, start - self.anchor_len))

    def observe_tokens(self, tokens: List[int]):
        if not tokens:
            return
        self._context.extend(int(token) for token in tokens)
        keep = max(0, self.anchor_len - 1)
        if keep and len(self._context) > keep:
            self._context = self._context[-keep:]
        elif keep == 0:
            self._context = []

    def lookup(self, token: int):
        query = self._context + [int(token)]
        if len(query) < self.anchor_len:
            return None, 0
        anchor = tuple(query[-self.anchor_len :])
        positions = self._index.get(anchor, [])
        if not positions:
            return None, 0
        return positions[: max(1, self.candidate_budget)], self.anchor_len

    def gen_draft(self, positions: Optional[List[int]], start_token: int):
        if not positions:
            return self._pad([int(start_token)], self.n_predicts)

        # Match the online non-oracle setting: choose the most recent local
        # occurrence, not the future-best continuation.
        pos = positions[0]
        continuation_start = pos + self.anchor_len
        pred_ids = [int(start_token)]
        pred_ids.extend(self.input_ids[continuation_start : continuation_start + self.n_predicts - 1])
        return self._pad(pred_ids, self.n_predicts)

    def _index_new_positions(self, start_pos: int):
        if self.anchor_len <= 0:
            return
        max_start = len(self.input_ids) - self.anchor_len
        for pos in range(start_pos, max_start):
            anchor = tuple(self.input_ids[pos : pos + self.anchor_len])
            positions = self._index[anchor]
            if pos in positions:
                continue
            positions.insert(0, pos)

    @staticmethod
    def _pad(tokens: List[int], length: int, pad_value: int = 0) -> List[int]:
        if len(tokens) >= length:
            return tokens[:length]
        return tokens + [pad_value] * (length - len(tokens))
