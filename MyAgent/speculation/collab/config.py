"""Collaborative decoding defaults shared by the paper benchmark runners."""

from pathlib import Path


N_PREDICTS = 40
LEN_THRESHOLD = 5
TOP_P = 0.8
TREE_PATH = "fixed61"
LOCAL_RETRIEVER = "sam"
GLOBAL_RETRIEVER = "dynamic"
RECORD_GLOBAL_HISTORY = True
FIXED_LOCAL_ANCHOR_LEN = 5
FIXED_LOCAL_CANDIDATE_BUDGET = 8
ENABLE_TOKEN_RECYCLE = True
TRACE_DRAFT = False
COLLAB_DIR = Path(__file__).resolve().parent
