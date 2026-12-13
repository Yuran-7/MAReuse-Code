# distutils: language = c++
# cython: language_level=3

from libcpp.vector cimport vector
from libcpp.string cimport string
from libcpp cimport bool

import json

cdef extern from "src/automaton.cpp":
    cdef cppclass DraftBufferCPP "DraftBuffer":
        vector[int] tree_candidates
        vector[int] position_ids
        vector[vector[int]] candidates
        vector[vector[int]] attn_mask
        vector[vector[int]] retrieve_indices
        int ac_selected_count
        int tokenbin_budget
        int tokenbin_candidate_count
        bool fallback_used

    cdef cppclass AutomatonCPP "Automaton":
        AutomatonCPP(int max_nodes)
        void init_logits(int vocab_size, int top_k) except +
        void update(const vector[int]& tokens, const vector[vector[int]]& adj_vectors) except +
        void insert(const vector[int]& pattern, int freq) except +
        void build() except +
        void trans_tokens(const vector[int]& tokens) except +
        DraftBufferCPP retrieve(int next_token, int max_num_draft, bool is_chain) except +
        string dump_summary_json(int top_k) except +
        string dump_subtree_json(int node_id, int depth, int child_top_k) except +

# --- DraftBuffer Python Wrapper ---

cdef class DraftBuffer:
    cdef public list tree_candidates
    cdef public list position_ids
    cdef public list candidates
    cdef public list attn_mask
    cdef public list retrieve_indices
    cdef public int ac_selected_count
    cdef public int tokenbin_budget
    cdef public int tokenbin_candidate_count
    cdef public object fallback_used

    def __init__(self):
        pass

    @staticmethod
    cdef DraftBuffer from_cpp(DraftBufferCPP cppbuf):
        cdef DraftBuffer buf = DraftBuffer()
        buf.tree_candidates = cppbuf.tree_candidates
        buf.position_ids = cppbuf.position_ids
        buf.candidates = [[item for item in inner] for inner in cppbuf.candidates]
        buf.attn_mask = [[item for item in inner] for inner in cppbuf.attn_mask]
        buf.retrieve_indices = [[item for item in inner] for inner in cppbuf.retrieve_indices]
        buf.ac_selected_count = cppbuf.ac_selected_count
        buf.tokenbin_budget = cppbuf.tokenbin_budget
        buf.tokenbin_candidate_count = cppbuf.tokenbin_candidate_count
        buf.fallback_used = True if cppbuf.fallback_used else False
        return buf

    def __repr__(self):
        return (f"<DraftBuffer tree_candidates={self.tree_candidates}, position_ids={self.position_ids}, "
                f"candidates={self.candidates}, attn_mask={self.attn_mask}, retrieve_indices={self.retrieve_indices}>")

# --- Automaton Python Interface ---

cdef class Automaton:
    cdef AutomatonCPP* _cpp

    def __cinit__(self, max_nodes=1000):
        self._cpp = new AutomatonCPP(max_nodes)

    def __dealloc__(self):
        del self._cpp

    def init_logits(self, vocab_size, top_k):
        self._cpp.init_logits(vocab_size, top_k)

    def update(self, tokens, adj_vectors):
        self._cpp.update(tokens, adj_vectors)

    def insert(self, pattern, freq=1):
        self._cpp.insert(pattern, freq)

    def build(self):
        self._cpp.build()

    def trans_tokens(self, tokens):
        self._cpp.trans_tokens(tokens)

    def retrieve(self, next_token, max_num_draft=64, is_chain=False):
        cdef DraftBufferCPP cppbuf = self._cpp.retrieve(<int>next_token, max_num_draft, is_chain)
        return DraftBuffer.from_cpp(cppbuf)

    def dump_summary(self, top_k=64):
        cdef string raw = self._cpp.dump_summary_json(<int>top_k)
        return json.loads(raw.decode("utf-8"))

    def dump_subtree(self, node_id=-1, depth=2, child_top_k=64):
        cdef string raw = self._cpp.dump_subtree_json(<int>node_id, <int>depth, <int>child_top_k)
        return json.loads(raw.decode("utf-8"))
