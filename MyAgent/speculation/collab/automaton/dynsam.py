from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import List


class DynSAM:
    @dataclass
    class SAMState:
        next: dict[int, int]    # key是token id，value下一个 SAM state 的 index
        link: int
        length: int
        min_endpos: int

    def __init__(self, n_predicts: int = 40, alpha: float = 4.0, device: str = "cuda"):
        self.alpha = alpha
        self.n_predicts = n_predicts
        self.states: List[DynSAM.SAMState] = [
            DynSAM.SAMState(next={}, link=-1, length=0, min_endpos=0)
        ]
        self.input_ids: List[int] = [-1]
        self.last = 0   # last不会是clone出来的状态
        self.max_length = 0
        self.device = device
        self.cur_index = 0
        self.cur_length = 0

    def reset(self):
        self.states: List[DynSAM.SAMState] = [
            DynSAM.SAMState(next={}, link=-1, length=0, min_endpos=0)
        ]
        self.input_ids: List[int] = [-1]
        self.last = 0
        self.max_length = 0
        self.reset_cursor()

    def reset_cursor(self):
        self.cur_index = 0
        self.cur_length = 0

    def _expand_state(self, state: SAMState):
        new_index = len(self.states)
        self.states.append(state)
        return new_index

    def _add_state(self, token: int):
        self.max_length += 1
        cur = self._expand_state(
            DynSAM.SAMState(
                next={},
                link=-1,
                length=self.max_length,
                min_endpos=self.max_length,
            )
        )
        p = self.last
        while p != -1 and token not in self.states[p].next:
            self.states[p].next[token] = cur
            p = self.states[p].link
        if p == -1:
            self.states[cur].link = 0
        else:
            q = self.states[p].next[token]
            if self.states[p].length + 1 == self.states[q].length:
                self.states[cur].link = q
            else:
                clone = self._expand_state(deepcopy(self.states[q]))
                self.states[clone].length = self.states[p].length + 1
                while p != -1 and self.states[p].next[token] == q:
                    self.states[p].next[token] = clone
                    p = self.states[p].link
                self.states[q].link = self.states[cur].link = clone
        self.last = cur

    def _transfer_state(self, index: int, length: int, token: int):
        while index != 0 and token not in self.states[index].next:
            index = self.states[index].link
            length = self.states[index].length
        if token in self.states[index].next:
            index = self.states[index].next[token]
            length += 1
        else:
            index = length = 0
        return index, length

    def add_tokens(self, tokens: List[int]):
        for token in tokens:
            self.cur_index, self.cur_length = self._transfer_state(
                self.cur_index,
                self.cur_length,
                token,
            )
            self._add_state(token)
        self.input_ids.extend(tokens)

    def observe_tokens(self, tokens: List[int]):
        for token in tokens:
            self.cur_index, self.cur_length = self._transfer_state(
                self.cur_index,
                self.cur_length,
                token,
            )

    def token_count(self):
        return max(0, len(self.input_ids) - 1)

    def lookup(self, token: int):
        index, length = self._transfer_state(self.cur_index, self.cur_length, token)
        return index, length

    def _to_anc(self, index: int):
        if index != 0:
            length_to_end = self.max_length - self.states[index].min_endpos
            while self.states[index].link != 0 and self.n_predicts > length_to_end:
                index = self.states[index].link
                length_to_end = self.max_length - self.states[index].min_endpos
        return index

    def gen_draft(self, index: int, start_token: int):
        index = self._to_anc(index)
        endpos = self.states[index].min_endpos
        pred_ids = [start_token] + self.input_ids[endpos + 1:endpos + self.n_predicts]
        if len(pred_ids) < self.n_predicts:
            pred_ids.extend([0] * (self.n_predicts - len(pred_ids)))
        return pred_ids
