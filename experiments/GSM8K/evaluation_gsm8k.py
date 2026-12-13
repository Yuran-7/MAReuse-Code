import asyncio
import re

import torch


from MyAgent.llm import LLMChat


NUMBER_PATTERN = r"-?(?:\d+\s*/\s*\d+|\d+(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)"
NUM_RE = re.compile(NUMBER_PATTERN)

ANSWER_PATTERNS = [
    (
        "answer_is",
        re.compile(
            rf"(?:^|[\s:*\-\d.])(?:the\s+)?answer\s+is\s*[:：]?\s*(?:indeed\s+)?\$?\s*({NUMBER_PATTERN})\b",
            re.I,
        ),
    ),
    (
        "final_answer_is",
        re.compile(
            rf"(?:^|[\s:*\-\d.])(?:the\s+)?final\s+answer\s+is\s*[:：]?\s*(?:indeed\s+)?\$?\s*({NUMBER_PATTERN})\b",
            re.I,
        ),
    ),
    (
        "final_result_is",
        re.compile(
            rf"(?:^|[\s:*\-\d.])(?:the\s+)?final\s+result\s+is\s*[:：]?\s*\$?\s*({NUMBER_PATTERN})\b",
            re.I,
        ),
    ),
    (
        "most_reliable_answer_is",
        re.compile(
            rf"(?:the\s+)?most\s+reliable\s+answer(?:\s+based\s+on[^.]+?)?\s+is\s*[:：]?\s*\$?\s*({NUMBER_PATTERN})\b",
            re.I,
        ),
    ),
    (
        "number_most_reliable_answer",
        re.compile(rf"\$?\s*({NUMBER_PATTERN})\b\s+the\s+most\s+reliable\s+answer\b", re.I),
    ),
    (
        "correct_answer_is",
        re.compile(
            rf"(?:the\s+)?correct\s+answer(?:\s+to\s+the\s+problem)?\s+is\s*[:：]?\s*(?:indeed\s+)?\$?\s*({NUMBER_PATTERN})\b",
            re.I,
        ),
    ),
    (
        "correct_answer_fuzzy_is",
        re.compile(
            rf"(?:the\s+)?correct\s+answer[^.]*?\s+is\s*[:：]?\s*(?:indeed\s+)?\$?\s*({NUMBER_PATTERN})\b",
            re.I,
        ),
    ),
    (
        "conclusion_line",
        re.compile(
            rf"\b(?:conclude|confirm|decide|determined|confident)\b[^.]*?\b(?:is|are|equals?)\s+(?:indeed\s+)?\$?\s*({NUMBER_PATTERN})[.]?\s*$",
            re.I,
        ),
    ),
    (
        "conclusion_last_number",
        re.compile(
            rf"\b(?:conclude|confirm|decide|determined|confident|agree)\b.*?\$?\s*({NUMBER_PATTERN})\b(?:\s+[A-Za-z]+){{0,3}}[.]?\s*$",
            re.I,
        ),
    ),
    ("answer_comma_number", re.compile(rf"\banswer,\s+\$?\s*({NUMBER_PATTERN})\b", re.I)),
    ("gsm8k_hash_answer", re.compile(rf"####\s*\$?\s*({NUMBER_PATTERN})\b", re.I)),
]

INCOMPLETE_TRAILING_RE = re.compile(
    r"(?:=|-|,|\b(?:to|for|because|since|therefore|and|or|the|a|an|not|of|in|with|that|needs|spend|breaks|thrown))\s*$",
    re.I,
)
NEGATION_RE = re.compile(
    r"\b(?:not\s+the\s+(?:correct\s+)?answer|not\s+an?\s+answer|incorrect\s+because|is\s+incorrect|still\s+incorrect)\b",
    re.I,
)
PLACEHOLDER_RE = re.compile(r"\{[^{}]+\}")
CODE_OR_FORMULA_RE = re.compile(r"```|`{3,}|(?:\b[a-zA-Z_]\w*\s*=)|(?:\b\d+\s*[a-zA-Z]\s*=)")


def _normalise_ruler_number(value):
    value = str(value).strip().replace("$", "").replace(",", "")
    value = re.sub(r"\s*/\s*", "/", value)
    return value.rstrip(".")


def _last_nonempty_line(text):
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _looks_repeated(line):
    if len(line) < 240:
        return False
    parts = re.findall(r"[^,.;]+(?:[,.;]|$)", line)
    normalised = [part.strip().lower() for part in parts if len(part.strip()) >= 12]
    if not normalised:
        return False
    return len(normalised) - len(set(normalised)) >= 3


def _should_reject_ruler_line(line):
    stripped = line.strip()
    if not stripped:
        return "empty_last_line"
    if stripped.lower() in {"final", "the"}:
        return "unfinished_last_line"
    if PLACEHOLDER_RE.search(stripped):
        return "placeholder"
    if NEGATION_RE.search(stripped):
        return "negated_answer"
    if _looks_repeated(stripped):
        return "repeated_output"
    if CODE_OR_FORMULA_RE.search(stripped) and not re.search(r"\banswer\s+is\b", stripped, re.I):
        return "code_or_formula"
    if INCOMPLETE_TRAILING_RE.search(stripped):
        return "incomplete_trailing"
    if not NUM_RE.search(stripped):
        return "no_number_in_last_line"
    return None


async def extract_pred_by_model(pred_str, llm=None):
    if isinstance(pred_str, list):
        answer = pred_str[0] if pred_str else ""
    else:
        answer = pred_str
    if not isinstance(answer, str):
        answer = str(answer)
    answer = answer.split("A: ", 1)[-1]

    client = None
    if llm is not None:
        client = getattr(llm, "local_client", None)
    if client is None:
        shared_clients = getattr(LLMChat, "_shared_clients", {})
        if shared_clients:
            client = next(iter(shared_clients.values()))
    if client is None:
        raise RuntimeError("Shared LLM resources not initialised before calling extract_pred_by_model.")

    tokenizer = client["tokenizer"]
    model = client["model"]

    messages = [
        {
            "role": "system",
            "content": (
                "You are professional in extracting the exact value from the user response. "
                "Given the following user response, you should only output the value that is argued "
                "as the most correct answer by the user for evaluation, i.e., only an integer or "
                "float-type value in one line."
            ),
        },
        {"role": "user", "content": answer},
    ]

    enable_thinking = getattr(llm, "enable_thinking", None)
    token_inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        **({"enable_thinking": enable_thinking} if enable_thinking is not None else {}),
    )
    inputs = {
        "input_ids": token_inputs.to(model.device),
        "attention_mask": torch.ones_like(token_inputs).to(model.device),
    }

    prompt_length = inputs["input_ids"].shape[-1]
    outputs = await asyncio.to_thread(
        model.generate,
        **inputs,
        max_new_tokens=128,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        return_dict_in_generate=True,
        return_legacy_cache=False,
    )
    generated = outputs.sequences[:, prompt_length:]
    response_message = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
    return response_message


def extract_gt_answer(text):
    match = re.search(r"####\s*(.+)", str(text))
    if not match:
        return None
    number_match = re.search(r"-?\d[\d,]*(?:\.\d+)?", match.group(1))
    return None if number_match is None else number_match.group(0).replace(",", "")


def extract_pred_by_ruler(text):
    line = _last_nonempty_line(text)
    reject_reason = _should_reject_ruler_line(line)
    if reject_reason is not None:
        return None, f"reject:{reject_reason}"

    for name, pattern in ANSWER_PATTERNS:
        matches = list(pattern.finditer(line))
        if matches:
            return _normalise_ruler_number(matches[-1].group(1)), f"pattern:{name}"

    return None, "no_supported_pattern"
