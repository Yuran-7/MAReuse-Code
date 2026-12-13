import ast
import re
from typing import Iterable, Optional

from MyAgent.tools.coding.python_executor import PyExecutor, strip_python_fence


def extract_first_code_block(text: str) -> Optional[str]:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    stripped = strip_python_fence(text).strip()
    if stripped:
        return stripped
    return None


def first_stop_index(text: str, stop_tokens: Iterable[str]) -> Optional[int]:
    positions = [text.find(token) for token in stop_tokens if token and text.find(token) != -1]
    return min(positions) if positions else None


def clean_completion(raw_answer: str, stop_tokens: Iterable[str]) -> str:
    completion = extract_first_code_block(raw_answer) or ""
    if looks_like_full_code(completion):
        return completion.rstrip()
    stop_at = first_stop_index(completion, stop_tokens)
    if stop_at is not None:
        completion = completion[:stop_at]
    return completion.rstrip()


def looks_like_full_code(code: str) -> bool:
    stripped = code.lstrip()
    return stripped.startswith(("def ", "from ", "import ")) or "\ndef " in code


def build_full_code(problem_prompt: str, candidate: str) -> str:
    if not candidate.strip():
        return problem_prompt
    if looks_like_full_code(candidate):
        # A complete target function may still need helpers supplied by the prompt.
        try:
            prompt_tree = ast.parse(problem_prompt)
            candidate_tree = ast.parse(candidate)
        except SyntaxError:
            return candidate
        prompt_functions = [
            node for node in prompt_tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        if prompt_functions:
            target = prompt_functions[-1]
            candidate_names = {
                node.name for node in candidate_tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            if any(node.name not in candidate_names for node in prompt_functions[:-1]):
                prelude = "".join(problem_prompt.splitlines(keepends=True)[: target.lineno - 1])
                return f"{prelude.rstrip()}\n\n{candidate}"
        return candidate

    first_code_line = next((line for line in candidate.splitlines() if line.strip()), "")
    if first_code_line.startswith((" ", "\t")):
        indented_completion = candidate
    else:
        indented_completion = "\n".join(
            f"    {line}" if line.strip() else line for line in candidate.splitlines()
        )
    return f"{problem_prompt}{indented_completion}"


def run(args):
    from datasets.humaneval_dataset import HumanEvalDataset
    from experiments.runner import Evaluation, sample_count

    dataset = HumanEvalDataset(args.dataset_path)
    count = sample_count(dataset, args.max_test_samples)
    evaluation = Evaluation(args, dataset.get_domain(), "CodeAgent", count)
    executor = PyExecutor()
    for index in range(count):
        sample = dataset[index]
        task = dataset.record_to_input(sample)["task"]
        output, metrics = evaluation.infer(task, index)
        stops = sample.get("stop_tokens") or ["\ndef", "\n#", "\nif", "\nclass"]
        attempt = clean_completion(output, stops)
        full_code = build_full_code(task, attempt)
        result = executor.evaluate_humaneval(
            full_code, dataset.record_to_test(sample), timeout=getattr(args, "eval_timeout", 100),
        )
        evaluation.save({
            "index": index, "task_id": sample.get("task_id") or sample.get("name", ""),
            "prompt": task, "raw_answer": output, "attempt_answer": attempt,
            "full_code": full_code, "is_correct": bool(result["passed"]),
            "eval_error_type": result.get("error_type", ""), "eval_error": result.get("error", ""),
            **metrics,
        })


if __name__ == "__main__":
    from experiments.arguments import parse_run_args

    run(parse_run_args("humaneval", "humaneval/humaneval-py.jsonl", default_try_layer=7))
