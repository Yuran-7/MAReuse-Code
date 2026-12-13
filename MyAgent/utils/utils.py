import json

from MyAgent.settings import settings


def should_use_collab() -> bool:
    return settings.collaborative


def read_jsonl_records(file_name):
    records = []
    with open(file_name, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL record at {file_name}:{line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"JSONL record at {file_name}:{line_number} must be an object"
                )
            records.append(record)
    return records
