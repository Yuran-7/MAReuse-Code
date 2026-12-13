from __future__ import annotations

import ast
import json
import keyword
from json import JSONDecoder
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set


def prepare_humaneval_record(record: dict) -> dict:
    """Adapt official check(candidate) tests and preserve self-running local tests."""
    key = record.get("task_id") or record.get("name")
    entry = record.get("entry_point")
    if not isinstance(key, str) or not key.strip():
        raise ValueError("HumanEval requires a task_id or name")
    if not isinstance(entry, str) or not entry.isidentifier() or keyword.iskeyword(entry):
        raise ValueError(f"{key}: expected a Python identifier in entry_point")
    for field in ("prompt", "test"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f"{key}: missing {field}")

    test = record["test"]
    try:
        statements = ast.parse(test).body
    except SyntaxError as exc:
        raise ValueError(f"{key}: invalid Python test") from exc
    has_check = any(isinstance(stmt, ast.FunctionDef) and stmt.name == "check" for stmt in statements)
    self_running = any(
        isinstance(stmt, ast.Assert)
        or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name) and stmt.value.func.id in {"test_check", "check"})
        for stmt in statements
    )
    if not self_running:
        if not has_check:
            raise ValueError(f"{key}: expected check(candidate) or a self-running test")
        test = f"{test.rstrip()}\n\ncheck({entry})\n"
    return {**record, "test": test}


class HumanEvalDataset:
    def __init__(self, path: str | Path | None = None) -> None:
        default_path = Path(__file__).resolve().parent / "humaneval" / "humaneval-py.jsonl"
        self.path = Path(path) if path is not None else default_path
        self.records = self._load_jsonl(self.path)

    @staticmethod
    def get_domain() -> str:
        return "humaneval"

    @staticmethod
    def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
        if not path.exists():
            raise FileNotFoundError(f"HumanEval data file not found: {path}")

        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return []

        decoder = JSONDecoder()
        records: List[Dict[str, Any]] = []
        cursor = 0
        while cursor < len(text):
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            if cursor >= len(text):
                break
            record, cursor = decoder.raw_decode(text, cursor)
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object in {path}, got {type(record)!r}")
            records.append(prepare_humaneval_record(record))
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.records[index]

    @staticmethod
    def get_record_key(record: Dict[str, Any]) -> str:
        return str(record.get("task_id") or record.get("name") or record.get("prompt") or "")

    @staticmethod
    def record_to_input(record: Dict[str, Any]) -> Dict[str, Any]:
        return {"task": record["prompt"]}

    @staticmethod
    def record_to_test(record: Dict[str, Any]) -> str:
        return str(record.get("test", ""))

    @staticmethod
    def processed_indices(existing_results: Iterable[Dict[str, Any]]) -> Set[int]:
        indices: Set[int] = set()
        for item in existing_results:
            index = item.get("index", item.get("dataset_index"))
            if isinstance(index, int):
                indices.add(index)
        return indices

    @staticmethod
    def processed_keys(existing_results: Iterable[Dict[str, Any]]) -> Set[str]:
        keys: Set[str] = set()
        for item in existing_results:
            key = item.get("task_id") or item.get("name")
            if key:
                keys.add(str(key))
        return keys

