from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


class StaticNgramIndex:
    """Static token n-gram continuation index for global few-shot retrieval.

    The source tokens are fixed after seeding, but lookup state follows the
    generated stream through ``observe_tokens``.  At lookup time we match the
    longest suffix of the observed context plus the proposed start token against
    indexed static n-grams, then return the source continuation as a sequence draft.
    """

    @dataclass(frozen=True)
    class Match:
        source_pos: int
        anchor_len: int
        draft_len: int

    def __init__(
        self,
        *,
        min_anchor: Optional[int] = None,
        max_anchor: Optional[int] = None,
        candidate_budget: Optional[int] = None,
        draft_schedule: Optional[Tuple[Tuple[int, int], ...]] = None,
        device: str = "cuda",
    ) -> None:
        self.min_anchor = min_anchor if min_anchor is not None else 5
        self.max_anchor = max_anchor if max_anchor is not None else 32
        self.candidate_budget = candidate_budget if candidate_budget is not None else 8
        self.draft_schedule = draft_schedule or ((5, 64), (12, 128))
        self.max_num_draft = max(draft_len for _, draft_len in self.draft_schedule)
        self.device = device

        self.input_ids: List[int] = []
        self._index: Dict[int, Dict[Tuple[int, ...], List[int]]] = {}
        self._context: List[int] = []
        self._pending: List[List[int]] = []

    def reset(self):
        self.input_ids = []
        self._index = {}
        self._pending = []
        self.reset_cursor()

    def reset_cursor(self):
        self._context = []

    def token_count(self):
        return len(self.input_ids)

    def set_role(self, role: Optional[str]):
        del role

    def seed_tokens(self, tokens: List[int], *, role: str = "default", source: str = "few_shot"):
        del role, source
        self.add_tokens(tokens)

    def stage_tokens(self, tokens: List[int], *, role: str = "default", source: str = "history"):
        del role, source
        if not tokens:
            return
        self._pending.append([int(token) for token in tokens])

    def commit_pending(self):
        if not self._pending:
            return
        pending = self._pending
        self._pending = []
        for tokens in pending:
            self.input_ids.extend(int(token) for token in tokens)
        self._rebuild_index()

    def discard_pending(self):
        self._pending = []

    def add_tokens(self, tokens: List[int]):
        if not tokens:
            return
        self.input_ids.extend(int(token) for token in tokens)
        self._rebuild_index()   # 根据self.input_ids，构建_index
        self.observe_tokens(tokens)

    def observe_tokens(self, tokens: List[int]):
        if not tokens:
            return
        self._context.extend(int(token) for token in tokens)
        keep = max(0, self.max_anchor - 1)
        if keep and len(self._context) > keep:
            self._context = self._context[-keep:]
        elif keep == 0:
            self._context = []

    def lookup(self, token: int):
        if not self.input_ids or self.min_anchor <= 0:
            return None, 0

        query = self._context + [int(token)]
        max_anchor = min(self.max_anchor, len(query), len(self.input_ids))
        for anchor_len in range(max_anchor, self.min_anchor - 1, -1):   # min_anchor目前是5
            anchor = tuple(query[-anchor_len:])
            positions = self._index.get(anchor_len, {}).get(anchor)
            if not positions:
                continue
            match = self._select_match(positions, anchor_len)
            return match, anchor_len
        return None, 0

    def gen_draft(self, match: Match, start_token: int):
        if match is None:
            return self._pad([int(start_token)], self.max_num_draft)

        continuation_start = match.source_pos + match.anchor_len
        tokens = [int(start_token)]
        tokens.extend(self.input_ids[continuation_start : continuation_start + max(0, match.draft_len - 1)])
        return self._pad(tokens, match.draft_len)

    def _rebuild_index(self):
        self._index = {anchor_len: {} for anchor_len in range(self.min_anchor, self.max_anchor + 1)}
        source_len = len(self.input_ids)
        for anchor_len in range(self.min_anchor, self.max_anchor + 1):
            if anchor_len > source_len:
                break
            index_for_len: Dict[Tuple[int, ...], List[int]] = {}
            # Need at least one continuation token after the anchor.
            for pos in range(0, source_len - anchor_len):
                anchor = tuple(self.input_ids[pos : pos + anchor_len])
                index_for_len.setdefault(anchor, []).append(pos)
            for positions in index_for_len.values():
                positions.reverse()
            self._index[anchor_len] = index_for_len

    def _select_match(self, positions: List[int], anchor_len: int) -> Match:
        best_pos = positions[0]
        best_remaining = -1
        for pos in positions[: max(1, self.candidate_budget)]:
            remaining = len(self.input_ids) - (pos + anchor_len)
            if remaining > best_remaining:
                best_pos = pos
                best_remaining = remaining
        return StaticNgramIndex.Match(
            source_pos=best_pos,
            anchor_len=anchor_len,
            draft_len=self._draft_len_for_anchor(anchor_len),
        )

    def _draft_len_for_anchor(self, anchor_len: int) -> int:
        draft_len = self.max_num_draft
        for min_anchor, scheduled_draft_len in self.draft_schedule:
            if anchor_len >= min_anchor:
                draft_len = scheduled_draft_len
        return draft_len

    @staticmethod
    def _pad(tokens: List[int], length: int, pad_value: int = 0) -> List[int]:
        if len(tokens) >= length:
            return tokens[:length]
        return tokens + [pad_value] * (length - len(tokens))
