"""Score a final-decision response using the benchmark's option-extraction rules."""

from datasets.mmlu_dataset import extract_mmlu_answer


def score_answer(output, expected):
    answer = extract_mmlu_answer(output, default="A")
    return answer, answer == expected
