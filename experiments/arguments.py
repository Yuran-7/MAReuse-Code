"""Run one MAReuse workflow with a local instruction-tuned checkpoint."""

import argparse
from pathlib import Path

from MyAgent.settings import settings
from MyAgent.speculation import DECODERS


ROOT = Path(__file__).resolve().parents[1]
KV_REUSE_MODES = {"none": "no", "blend": "blend", "epic": "epic", "mareuse-p": "try"}


def parse_run_args(benchmark, data_file, default_try_layer, argv=None):
    parser = argparse.ArgumentParser(description=f"Run the {benchmark} benchmark with a local checkpoint.")
    parser.add_argument("--kv-reuse", choices=KV_REUSE_MODES, default="none",
                        help="Prompt KV reuse strategy (default: none)")
    parser.add_argument("--spec-decode", choices=DECODERS, default="none",
                        help="Speculative decoding strategy (default: none, greedy autoregressive decoding)")
    parser.add_argument("--model", required=True, type=Path, help="Local Llama or Qwen2/Qwen2.5 checkpoint")
    parser.add_argument("--data", type=Path, help="Override the bundled benchmark JSONL")
    parser.add_argument("--output", type=Path, help="New .jsonl file for scored predictions")
    parser.add_argument("--agents", type=int, choices=range(2, 6), default=5,
                        help="Total agents, including the final decision-maker (default: %(default)s)")
    parser.add_argument("--limit", type=int, help="Evaluate the first N rows, in file order")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Generation limit per agent")
    parser.add_argument("--filter-layer", type=int, help="Zero-based selection layer for blend or reselection layer for MAReuse-P")
    parser.add_argument("--recompute-ratio", type=float, help="Fraction of candidate tokens corrected by prefill reuse (default: 0.2)")
    parser.add_argument("--epic-sink-token-count", type=int,
                        help="Leading tokens to recompute per appended chunk with EPIC (default: 16)")
    parser.add_argument("--agent1-full", action="store_true",
                        help="Use full prefill for Agent 1 with blend or EPIC (always enabled for MAReuse-P)")
    parser.set_defaults(wiki_replay=None)
    if benchmark == "mmlu":
        parser.add_argument("--wiki-replay", type=Path, help="MMLU directory of index_<row>.jsonl Wikipedia summaries")
    args = parser.parse_args(argv)
    mode = KV_REUSE_MODES[args.kv_reuse]
    if (args.limit is not None and args.limit < 1) or args.max_new_tokens < 1:
        parser.error("--limit and --max-new-tokens must be positive")
    if args.epic_sink_token_count is not None:
        if mode != "epic" or args.epic_sink_token_count < 0:
            parser.error("--epic-sink-token-count requires --kv-reuse epic and a nonnegative integer")
    else:
        args.epic_sink_token_count = 16
    if mode not in {"try", "blend"} and (args.filter_layer is not None or args.recompute_ratio is not None):
        parser.error("--filter-layer and --recompute-ratio require --kv-reuse blend or mareuse-p")
    if args.agent1_full and mode == "no":
        parser.error("--agent1-full applies only to a prefill reuse method")
    args.agent1_full = args.agent1_full or mode == "try"
    min_layer = 0 if mode == "blend" else 3
    if args.filter_layer is not None and args.filter_layer < min_layer:
        parser.error(f"--filter-layer must be at least {min_layer} for --kv-reuse {args.kv_reuse}")
    if args.recompute_ratio is not None and not 0 < args.recompute_ratio <= 1:
        parser.error("--recompute-ratio must be in (0, 1]")
    if args.wiki_replay is not None and not args.wiki_replay.is_dir():
        parser.error("--wiki-replay requires an existing directory")
    if not (args.model / "config.json").is_file():
        parser.error(f"No checkpoint config.json in {args.model}")
    args.data = args.data or ROOT / "datasets" / data_file
    if not args.data.is_file():
        parser.error(f"Missing dataset {args.data}. Supply an existing JSONL with --data.")
    if args.filter_layer is None:
        args.filter_layer = 1 if mode == "blend" else default_try_layer
    args.recompute_ratio = args.recompute_ratio if args.recompute_ratio is not None else 0.2
    output_name = f"kv-{args.kv_reuse}_spec-{args.spec_decode}_{args.agents}agents.jsonl"
    args.output = args.output or Path("outputs") / benchmark / f"{args.agents}Agent" / output_name
    if args.output.suffix != ".jsonl":
        parser.error("--output must be a .jsonl path")

    settings.spec_decode = args.spec_decode
    settings.wiki_replay_dir = args.wiki_replay

    public_config = {
        "benchmark": benchmark, "kv_reuse": args.kv_reuse, "spec_decode": args.spec_decode,
        "model": args.model.resolve().name,
        "data": args.data.name, "agents": args.agents, "limit": args.limit,
        "max_new_tokens": args.max_new_tokens, "temperature": 0,
    }
    if mode == "epic":
        public_config.update(epic_sink_token_count=args.epic_sink_token_count)
    elif mode in {"try", "blend"}:
        public_config.update(filter_layer=args.filter_layer, recompute_ratio=args.recompute_ratio,
                             selection="l2_value")
    if settings.collaborative:
        public_config.update(initial_tree_nodes=81, learned_tree_nodes=61, warmup_samples=50)
    if benchmark == "mmlu":
        public_config["wiki"] = "replay" if args.wiki_replay else "live"

    return argparse.Namespace(
        model_name=str(args.model.resolve()), dataset_path=args.data, output_path=args.output,
        execution_mode=mode, agent_nums=[args.agents - 1],
        decision_method="FinalDecision", mode="DAG", model_temperature=0,
        model_max_tokens=args.max_new_tokens, recomp_ratio=args.recompute_ratio,
        try_layer=args.filter_layer if mode == "try" else default_try_layer,
        blend_layer=args.filter_layer if mode == "blend" else 1,
        epic_sink_token_count=args.epic_sink_token_count, agent1_full=args.agent1_full,
        importance_metric="l2", importance_source="v",
        prefix="Q:" if benchmark == "gsm8k" else "The task is:\n\n",
        max_test_samples=args.limit, online_opt61_warmup_samples=50 if settings.collaborative else 0,
        public_config=public_config,
    )
