def run(args):
    from datasets.mmlu_dataset import MMLUDataset
    from experiments.MMLU.evaluation_mmlu import score_answer
    from experiments.runner import Evaluation, sample_count

    dataset = MMLUDataset("val", sample_path=args.dataset_path)
    count = sample_count(dataset, args.max_test_samples)
    evaluation = Evaluation(args, dataset.get_domain(), "AnalyzeAgent", count)
    for index in range(count):
        sample = dataset[index]
        task = dataset.record_to_input(sample)["task"]
        expected = dataset.record_to_target_answer(sample)
        output, metrics = evaluation.infer(task, index, subject=sample["subject"])
        answer, correct = score_answer(output, expected)
        evaluation.save({
            "index": index, "subject": sample["subject"], "question": sample["question"],
            "correct_answer": expected, "raw_answer": output, "model_answer": answer,
            "is_correct": correct, **metrics,
        })


if __name__ == "__main__":
    from experiments.arguments import parse_run_args

    run(parse_run_args("mmlu", "MMLU/mmlu_val_153.jsonl", default_try_layer=6))
