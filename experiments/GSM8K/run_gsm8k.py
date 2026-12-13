import asyncio


def equal_number(prediction, expected):
    try:
        return float(prediction) == float(expected)
    except (ValueError, TypeError):
        return False


def run(args):
    from experiments.GSM8K.evaluation_gsm8k import extract_gt_answer, extract_pred_by_model, extract_pred_by_ruler
    from experiments.runner import Evaluation, sample_count
    from MyAgent.utils import read_jsonl_records

    dataset = read_jsonl_records(args.dataset_path)
    count = sample_count(dataset, args.max_test_samples)
    evaluation = Evaluation(args, "gsm8k", "MathAgent", count)
    model_correct = 0
    for index, sample in enumerate(dataset[:count], start=1):
        output, metrics = evaluation.infer(sample["query"], index)
        expected = extract_gt_answer(sample["gt"])
        model_answer = asyncio.run(extract_pred_by_model(output, llm=evaluation.llm)) if output else None
        ruler_answer, method = extract_pred_by_ruler(output)
        model_correct += int(equal_number(model_answer, expected))
        correct = equal_number(ruler_answer, expected)
        record = {
            "index": index, "query": sample["query"], "gt": sample["gt"], "gt_answer": expected,
            "model_answer": model_answer, "model_accuracy": model_correct / index,
            "ruler_answer": ruler_answer, "ruler_accuracy": (evaluation.correct + int(correct)) / index,
            "extract_method": method, "is_correct": correct, **metrics,
        }
        evaluation.save(record)


if __name__ == "__main__":
    from experiments.arguments import parse_run_args

    run(parse_run_args("gsm8k", "gsm8k/gsm8k_all.jsonl", default_try_layer=6))
