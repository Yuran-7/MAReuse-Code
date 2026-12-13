from __future__ import annotations

import struct
from array import array
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union


class DynamicGlobalSpanIndex:
    """Role-aware global span memory for cross-sample continuation retrieval.

    This index deliberately does not learn from the current sample immediately.
    Generated outputs should be staged with ``stage_tokens`` and committed only
    after the sample finishes, so current-sample agent outputs stay in local SAM
    rather than leaking into global memory.
    """

    @dataclass(frozen=True, slots=True)
    class SourceHistory:
        token_offset: int
        token_length: int
        role: str
        source: str

    @dataclass(slots=True)
    class Entry:
        source_id: int
        begin: int
        end: int
        created_step: int
        created_commit: int = 0
        hit_count: int = 0

    @dataclass(frozen=True)
    class Match:
        entry: "DynamicGlobalSpanIndex.Entry"
        anchor_len: int
        draft_len: int

    def __init__(
        self,
        *,
        anchor_lengths: Optional[Tuple[int, ...]] = None,
        candidate_budget: Optional[int] = None,
        max_entries_per_anchor: Optional[int] = None,
        max_continuation: Optional[int] = None,
        draft_schedule: Optional[Tuple[Tuple[int, int], ...]] = None,
        prune_every: Optional[int] = None,
        singleton_ttl_commits: Optional[int] = None,
        device: str = "cuda",
    ) -> None:
        self.anchor_lengths = anchor_lengths or (8, 12, 24)
        self.min_anchor = min(self.anchor_lengths)
        self.max_anchor = max(self.anchor_lengths)
        self.candidate_budget = candidate_budget if candidate_budget is not None else 8
        self.max_entries_per_anchor = max_entries_per_anchor if max_entries_per_anchor is not None else 8
        self.max_continuation = max_continuation if max_continuation is not None else 256
        self.draft_schedule = draft_schedule or ((8, 64), (12, 128), (24, 256))
        self.max_num_draft = max(draft_len for _, draft_len in self.draft_schedule) # 64，128，256中的最大值，也即256
        self.prune_every = prune_every if prune_every is not None else 10
        self.singleton_ttl_commits = (
            singleton_ttl_commits
            if singleton_ttl_commits is not None
            else 0
        )
        self.device = device

        self.storage_representation = (
            "source_offsets_slots_list_token_arena_packed_hash"
        )
        self._packed_structs = {
            anchor_len: struct.Struct(f"<{anchor_len}I")
            for anchor_len in self.anchor_lengths
        }
        # G[role][anchor_len][packed_anchor] stores a singleton Entry directly,
        # then upgrades to a bounded list when the anchor has multiple candidates.
        self._banks: Dict[
            str,
            Dict[
                int,
                Dict[
                    bytes,
                    Union[
                        DynamicGlobalSpanIndex.Entry,
                        List[DynamicGlobalSpanIndex.Entry],
                    ],
                ],
            ],
        ] = {}
        self._token_arena = array("I")
        self._sources: List[DynamicGlobalSpanIndex.SourceHistory] = []
        self._context: List[int] = []   # 当前 decode 已观察到的尾部上下文，只保留 max_anchor - 1 个 token，用来和 start_token 拼 query
        self._pending: List[Tuple[str, List[int], str]] = []    # 存的是 (role, tokens, source)，source 是 "few_shot" 还是 "history"，用来影响 entry 的优先级
        self._commit_count = 0  # 已经 commit 过多少次 pending，用来触发 prune
        self._step = 0  # entry 创建序号，用于排序时偏向更新的候选
        self.current_role = "default"
        self._prune_calls = 0
        self._anchors_pruned = 0
        self._entries_pruned = 0
        self._anchors_pruned_by_len: Dict[int, int] = {}

    def reset(self):
        self._banks = {}
        self._token_arena = array("I")
        self._sources = []
        self._pending = []
        self._commit_count = 0
        self._step = 0
        self._prune_calls = 0
        self._anchors_pruned = 0
        self._entries_pruned = 0
        self._anchors_pruned_by_len = {}
        self.reset_cursor()

    def reset_cursor(self):
        self._context = []

    def token_count(self):
        return sum(
            1 if isinstance(value, DynamicGlobalSpanIndex.Entry) else len(value)
            for bank in self._banks.values()
            for index_for_len in bank.values()
            for value in index_for_len.values()
        )

    def set_role(self, role: Optional[str]):
        self.current_role = self._normalize_role(role)

    def observe_tokens(self, tokens: List[int]):
        if not tokens:
            return
        self._context.extend(int(token) for token in tokens)
        keep = max(0, self.max_anchor - 1)
        if keep and len(self._context) > keep:
            self._context = self._context[-keep:]
        elif keep == 0:
            self._context = []

    def seed_tokens(self, tokens: List[int], *, role: str, source: str = "few_shot"):
        self.add_tokens(tokens, role=role, source=source)
        self.observe_tokens(tokens)

    def stage_tokens(self, tokens: List[int], *, role: str, source: str = "history"):
        if not tokens:
            return
        self._pending.append((self._normalize_role(role), [int(token) for token in tokens], source))

    def commit_pending(self):
        if not self._pending:
            return
        pending = self._pending
        self._pending = []
        for role, tokens, source in pending:
            self.add_tokens(tokens, role=role, source=source)
        self._commit_count += 1
        if self.prune_every > 0 and self._commit_count % self.prune_every == 0:
            self.prune()

    def discard_pending(self):
        self._pending = []

    def add_tokens(self, tokens: List[int], *, role: str, source: str = "history"):
        tokens = tuple(int(token) for token in tokens)
        if not tokens:
            return
        if any(token < 0 or token > 0xFFFFFFFF for token in tokens):
            raise ValueError("Global index token IDs must fit in uint32")
        role = self._normalize_role(role)
        bank = self._bank_for_role(role)
        source_id = len(self._sources)
        token_offset = len(self._token_arena)
        self._token_arena.extend(tokens)
        self._sources.append(
            DynamicGlobalSpanIndex.SourceHistory(
                token_offset=token_offset,
                token_length=len(tokens),
                role=role,
                source=str(source),
            )
        )
        for anchor_len in self.anchor_lengths:
            if len(tokens) <= anchor_len:
                continue
            for pos in range(0, len(tokens) - anchor_len):
                anchor = tuple(tokens[pos : pos + anchor_len])
                anchor_key = self._pack_anchor(anchor, anchor_len)
                begin = pos + anchor_len
                entry = DynamicGlobalSpanIndex.Entry(
                    source_id=source_id,
                    begin=begin,
                    end=min(len(tokens), begin + self.max_continuation),
                    created_step=self._step,
                    created_commit=self._commit_count,
                )
                if self.max_entries_per_anchor > 0:
                    existing = bank[anchor_len].get(anchor_key)
                    if existing is None:
                        bank[anchor_len][anchor_key] = entry
                    elif isinstance(existing, DynamicGlobalSpanIndex.Entry):
                        entries = [entry, existing]
                        bank[anchor_len][anchor_key] = entries
                        self._trim_entries(entries)
                    else:
                        existing.insert(0, entry)
                        self._trim_entries(existing)
                self._step += 1

    def lookup(self, token: int, role: Optional[str] = None):
        role = self._normalize_role(role or self.current_role)
        bank = self._banks.get(role)
        if not bank:
            return None, 0

        query = self._context + [int(token)]
        max_anchor = min(self.max_anchor, len(query))
        for anchor_len in sorted((x for x in self.anchor_lengths if x <= max_anchor), reverse=True):
            anchor = tuple(query[-anchor_len:])
            value = bank.get(anchor_len, {}).get(
                self._pack_anchor(anchor, anchor_len)
            )
            if value is None:
                continue
            if isinstance(value, DynamicGlobalSpanIndex.Entry):
                entry = value
            else:
                if not value:
                    continue
                entry = self._select_entry(value)
            entry.hit_count += 1
            match = DynamicGlobalSpanIndex.Match(
                entry=entry,
                anchor_len=anchor_len,
                draft_len=self._draft_len_for_anchor(anchor_len),
            )
            return match, anchor_len
        return None, 0

    def gen_draft(self, match: Match, start_token: int):
        if match is None:
            return self._pad([int(start_token)], self.max_num_draft)

        source_history = self._sources[match.entry.source_id]
        continuation_end = min(
            match.entry.end,
            match.entry.begin + max(0, match.draft_len - 1),
        )
        arena_begin = source_history.token_offset + match.entry.begin
        arena_end = source_history.token_offset + continuation_end
        tokens = [int(start_token)]
        tokens.extend(self._token_arena[arena_begin:arena_end])
        return self._pad(tokens, match.draft_len)

    def prune(self):
        self._prune_calls += 1
        ttl = int(self.singleton_ttl_commits)
        if ttl <= 0:
            return

        for bank in self._banks.values():
            for anchor_len, anchor_map in bank.items():
                pruned_for_len = 0
                for anchor_key, value in list(anchor_map.items()):
                    if not isinstance(value, DynamicGlobalSpanIndex.Entry):
                        continue
                    if not self._is_prunable_singleton(value, ttl):
                        continue
                    del anchor_map[anchor_key]
                    pruned_for_len += 1
                if pruned_for_len:
                    self._anchors_pruned += pruned_for_len
                    self._entries_pruned += pruned_for_len
                    self._anchors_pruned_by_len[anchor_len] = (
                        self._anchors_pruned_by_len.get(anchor_len, 0)
                        + pruned_for_len
                    )

    def pruning_stats(self) -> Dict[str, object]:
        return {
            "singleton_ttl_commits": int(self.singleton_ttl_commits),
            "prune_every": int(self.prune_every),
            "prune_calls": int(self._prune_calls),
            "anchors_pruned": int(self._anchors_pruned),
            "entries_pruned": int(self._entries_pruned),
            "anchors_pruned_by_len": {
                str(anchor_len): int(count)
                for anchor_len, count in sorted(self._anchors_pruned_by_len.items())
            },
        }

    def _is_prunable_singleton(self, entry: Entry, ttl: int) -> bool:
        source_history = self._sources[entry.source_id]
        if source_history.source == "few_shot":
            return False
        if entry.hit_count > 0:
            return False
        return (self._commit_count - entry.created_commit) >= ttl

    def _bank_for_role(
        self,
        role: str,
    ) -> Dict[int, Dict[bytes, Union[Entry, List[Entry]]]]:
        if role not in self._banks:
            self._banks[role] = {
                anchor_len: {}
                for anchor_len in self.anchor_lengths
            }
        return self._banks[role]

    def _select_entry(self, entries: Sequence[Entry]) -> Entry:
        candidates = list(entries)[: max(1, self.candidate_budget)]
        return max(candidates, key=self._entry_score)

    def _entry_score(self, entry: Entry):
        source_history = self._sources[entry.source_id]
        source_priority = 2 if source_history.source == "few_shot" else 1
        return (
            source_priority,
            entry.hit_count,
            entry.created_step,
            max(0, entry.end - entry.begin),
        )

    def _trim_entries(self, entries: List[Entry]):
        if self.max_entries_per_anchor <= 0:
            entries.clear()
            return
        if len(entries) <= self.max_entries_per_anchor:
            return
        kept = sorted(entries, key=self._entry_score, reverse=True)[: self.max_entries_per_anchor]
        entries.clear()
        entries.extend(kept)

    def source_tokens(self, source_id: int):
        source_history = self._sources[source_id]
        begin = source_history.token_offset
        end = begin + source_history.token_length
        return self._token_arena[begin:end]

    def iter_index_records(self):
        for role, bank in self._banks.items():
            for anchor_len, anchor_map in bank.items():
                for anchor_key, value in anchor_map.items():
                    entries = (
                        [value]
                        if isinstance(value, DynamicGlobalSpanIndex.Entry)
                        else list(value)
                    )
                    yield (
                        role,
                        anchor_len,
                        self._unpack_anchor(anchor_key, anchor_len),
                        entries,
                    )

    def iter_source_histories(self):
        return iter(self._sources)

    def _pack_anchor(self, anchor: Tuple[int, ...], anchor_len: int) -> bytes:
        return self._packed_structs[anchor_len].pack(*anchor)

    def _unpack_anchor(self, anchor_key: bytes, anchor_len: int) -> Tuple[int, ...]:
        return tuple(self._packed_structs[anchor_len].unpack(anchor_key))

    def _draft_len_for_anchor(self, anchor_len: int) -> int:
        draft_len = self.max_num_draft
        for min_anchor, scheduled_draft_len in self.draft_schedule:
            if anchor_len >= min_anchor:
                draft_len = scheduled_draft_len
        return min(draft_len, self.max_continuation + 1)

    @staticmethod
    def _normalize_role(role: Optional[str]) -> str:
        if role is None:
            return "default"
        role = str(role).strip()
        return role if role else "default"

    @staticmethod
    def _pad(tokens: List[int], length: int, pad_value: int = 0) -> List[int]:
        if len(tokens) >= length:
            return tokens[:length]
        return tokens + [pad_value] * (length - len(tokens))
