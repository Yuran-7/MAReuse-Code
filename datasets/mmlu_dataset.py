from __future__ import annotations

import glob
import re
from abc import ABC
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd


EXPLICIT_ANSWER_RE = re.compile(
    r"(?:"
    r"(?:the\s+)?(?:final\s+)?(?:correct\s+)?answer\s*(?:(?:is\s*)?[:：]|is)"
    r"|(?:the\s+)?correct\s+option\s*(?:(?:is\s*)?[:：]|is)"
    r"|(?:i\s+would\s+)?choose\s+"
    r")\s*\(?\s*([ABCD])\s*\)?",
    re.I,
)
STANDALONE_OPTION_RE = re.compile(r"^\s*\(?\s*([ABCD])\s*\)?\s*[\.,]?\s*$", re.I)
OPTION_LABEL_RE = re.compile(r"\boption\s+([ABCD])\s*[:：]", re.I)


def extract_mmlu_answer(text: Any, default: str = "A") -> str:
    """Extract an MMLU option from common final-decision output formats."""
    value = "" if text is None else str(text).strip()
    if not value:
        return default

    exact = STANDALONE_OPTION_RE.fullmatch(value)
    if exact:
        return exact.group(1).upper()

    explicit_matches = list(EXPLICIT_ANSWER_RE.finditer(value))
    if explicit_matches:
        return explicit_matches[-1].group(1).upper()

    nonempty_lines = [line.strip() for line in value.splitlines() if line.strip()]
    if nonempty_lines:
        last_line = STANDALONE_OPTION_RE.fullmatch(nonempty_lines[-1])
        if last_line:
            return last_line.group(1).upper()

        first_line = STANDALONE_OPTION_RE.fullmatch(nonempty_lines[0])
        if first_line:
            return first_line.group(1).upper()

    option_labels = {match.group(1).upper() for match in OPTION_LABEL_RE.finditer(value)}
    if len(option_labels) == 1:
        return next(iter(option_labels))

    return default


class MMLUDataset(ABC):
    def __init__(
        self,
        split: Union[Literal["dev"], Literal["val"], Literal["test"]],
        sample_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self._split = split
        if sample_path is not None:
            self._total_df = self._load_sample_file(Path(sample_path))
        else:
            data_path = Path(__file__).resolve().parent / "MMLU" / "data" / self._split
            self._total_df = self._load_data(data_path)

    @staticmethod
    def get_domain() -> str:
        return "mmlu"

    @staticmethod
    def _load_data(data_path: Path) -> pd.DataFrame:
        if not data_path.exists():
            raise FileNotFoundError(
                f"MMLU data directory not found: {data_path}. "
                "Pass an MMLU JSONL file as sample_path."
            )

        rng = np.random.default_rng(888)
        csv_paths = sorted(glob.glob(str(data_path / "*.csv")))
        if not csv_paths:
            raise FileNotFoundError(f"No CSV files found under {data_path}")

        names = ["question", "A", "B", "C", "D", "correct_answer"]
        total_df = pd.DataFrame(columns=[*names, "subject"])
        split_name = data_path.name.rstrip("/")
        for path_str in csv_paths:
            path = Path(path_str)
            single_df = pd.read_csv(path, header=None, names=names, encoding="utf-8")
            single_df["subject"] = path.stem.rsplit(f"_{split_name}", 1)[0]
            total_df = pd.concat([total_df, single_df], ignore_index=True)

        total_df = total_df.reset_index(drop=True)
        total_df = total_df.reindex(rng.permutation(total_df.index)).reset_index(drop=True)
        return total_df

    @staticmethod
    def _load_sample_file(sample_path: Path) -> pd.DataFrame:
        if not sample_path.exists():
            raise FileNotFoundError(f"MMLU sample file not found: {sample_path}")
        if sample_path.suffix == ".jsonl":
            total_df = pd.read_json(sample_path, lines=True)
        elif sample_path.suffix == ".json":
            total_df = pd.read_json(sample_path)
        else:
            raise ValueError(f"Unsupported MMLU sample file extension: {sample_path.suffix}")

        required_columns = ["question", "A", "B", "C", "D", "correct_answer", "subject"]
        missing_columns = [name for name in required_columns if name not in total_df.columns]
        if missing_columns:
            raise ValueError(
                f"MMLU sample file {sample_path} is missing columns: {missing_columns}"
            )
        return total_df.reset_index(drop=True)

    @property
    def split(self) -> str:
        return self._split

    def __len__(self) -> int:
        return len(self._total_df)

    def __getitem__(self, index: int) -> pd.Series:
        record = self._total_df.iloc[index]
        assert isinstance(record, pd.Series)
        return record

    @staticmethod
    def record_to_input(record: pd.Series) -> Dict[str, Any]:
        task = (
            f"{record['question']}\n"
            f"Option A: {record['A']}\n"
            f"Option B: {record['B']}\n"
            f"Option C: {record['C']}\n"
            f"Option D: {record['D']}\n"
        )
        return {"task": task}

    async def postprocess_answer(self, answer: Union[str, List[str]]) -> str:
        if isinstance(answer, list):
            answer_text = answer[0] if answer else ""
        elif isinstance(answer, str):
            answer_text = answer
        else:
            raise TypeError(f"Expected a string or list of strings, got {type(answer)}")

        return extract_mmlu_answer(answer_text)

    @staticmethod
    def record_to_target_answer(record: pd.Series) -> str:
        correct_answer = str(record["correct_answer"]).strip().upper()
        if correct_answer not in {"A", "B", "C", "D"}:
            raise ValueError(f"Unexpected MMLU answer label: {correct_answer!r}")
        return correct_answer
