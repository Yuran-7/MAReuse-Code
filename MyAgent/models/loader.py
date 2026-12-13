"""Select the forward implementation from the checkpoint architecture."""

from transformers import AutoConfig

from MyAgent.models.monkeypatch import install_model_patch


def load_model(args):
    from MyAgent.llm import LLMChat

    config = AutoConfig.from_pretrained(args.model_name, local_files_only=True)
    if args.execution_mode == "try" and not 2 < args.try_layer < config.num_hidden_layers:
        raise ValueError(
            f"Filter layer must be between 3 and {config.num_hidden_layers - 1} "
            f"for this checkpoint; received {args.try_layer}"
        )
    if args.execution_mode == "blend" and not 0 <= args.blend_layer < config.num_hidden_layers:
        raise ValueError(
            f"Blend layer must be between 0 and {config.num_hidden_layers - 1} "
            f"for this checkpoint; received {args.blend_layer}"
        )
    install_model_patch(config.model_type)
    return LLMChat(
        model_name=args.model_name,
        max_tokens=args.model_max_tokens,
        temperature=args.model_temperature,
        recomp_ratio=args.recomp_ratio,
        importance_metric=args.importance_metric,
        importance_source=args.importance_source,
        try_layer=args.try_layer,
        blend_layer=args.blend_layer if args.execution_mode == "blend" else 1,
        agent1_full=getattr(args, "agent1_full", False),
        epic_sink_token_count=getattr(args, "epic_sink_token_count", 16),
    )
