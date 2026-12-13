from contextlib import contextmanager
from contextvars import ContextVar


_sample_latency_records = ContextVar("sample_latency_records", default=None)


@contextmanager
def collect_sample_latency(target, message, index):
    """Keep per-agent timings in memory for one graph invocation."""
    records = []
    token = _sample_latency_records.set((target, str(message), index, records))
    try:
        yield records
    finally:
        _sample_latency_records.reset(token)


def _active_sample(target, message):
    sample = _sample_latency_records.get()
    if sample is None or sample[:2] != (target, str(message)):
        return None
    return sample[2:]


def append_latency_record(target, record, *, model_ttft=None):
    sample = _active_sample(target, record.get("message"))
    if sample is None:
        return
    index, records = sample
    timing = {"index": index, **record}
    if model_ttft is not None:
        timing["model_ttft"] = model_ttft
    records.append(timing)


def update_latency_record(target, *, message, agent_id, updates):
    sample = _active_sample(target, message)
    if sample is None:
        return False
    _, records = sample
    for record in reversed(records):
        if str(record["agent_id"]) == str(agent_id):
            record.update(updates)
            return True
    return False


def downstream_ttft(records, execution_mode):
    """Sum TTFT in seconds for generations after Agent 1."""
    total = 0.0
    for record in records:
        if str(record["agent_id"]) == "1":
            continue
        if execution_mode == "try" and "model_ttft" in record:
            total += record["model_ttft"] + record["preprocess_latency"]
        elif execution_mode == "try" and "input_cache_latency" in record:
            # Saved detail files contain only the inclusive TTFT.
            total += record["ttft"] - record["input_cache_latency"]
        else:
            total += record["ttft"]
    return total


def sample_tokens_per_second(records):
    """Compute throughput across all agents, including collaborative commit time."""
    decode_times = [record.get("decode_time") for record in records]
    if not decode_times or not all(value is not None and value > 0 for value in decode_times):
        return None
    tokens = sum(record["generated_token_count"] for record in records)
    seconds = sum(decode_times) + sum(record.get("collab_commit_global_time", 0.0) for record in records)
    return tokens / seconds if seconds else None
