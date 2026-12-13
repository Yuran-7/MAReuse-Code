import time

import torch


def _next_position_ids(position_ids):
    return torch.tensor([[position_ids[0, -1].item() + 1]], device=position_ids.device)


def decode_step(
    model,
    input,
    stop_list,
    step,
    reuse_config=None,
):
    model_kwargs = {
        "input_ids": input["input_ids"],
        "past_key_values": input["past_key_values"],
        "position_ids": input["position_ids"],
        "use_cache": True,
        "return_dict": True,
        "logits_to_keep": 1, # 减小显存占用
    }
    if reuse_config is not None:
        model_kwargs["reuse_config"] = reuse_config

    with torch.no_grad():
        outputs = model(**model_kwargs)
    if reuse_config is not None and reuse_config.get("_capture_try_hidden_states"):
        captured_hidden_states = reuse_config.pop("_captured_try_hidden_states", None)
        if captured_hidden_states is not None and step > 0:
            reuse_config.setdefault("_captured_try_hidden_state_steps", []).append(captured_hidden_states)
    logits = outputs.logits
    next_token = torch.argmax(logits[:, -1, :], dim=-1)
    input["input_ids"] = next_token.unsqueeze(0)
    input["past_key_values"] = outputs.past_key_values  # 确定可以拿到 past_key_values
    input["position_ids"] = _next_position_ids(input["position_ids"])
    stop = next_token.item() in stop_list
    return input, next_token, stop


def decode(model, tokenizer, input, stop_list, max_new_tokens, reuse_config=None):
    new_token_list = []
    if reuse_config is not None and reuse_config.get("_capture_try_hidden_states"):
        reuse_config["_captured_try_hidden_state_steps"] = []
    timing = {
        "ttft": 0.0,
        "decode_time": 0.0,
    }
    stopped_by_stop_token = False

    with torch.no_grad():
        for step in range(max_new_tokens):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            step_start = time.perf_counter()
            input, next_token, stop = decode_step(
                model=model,
                input=input,
                stop_list=stop_list,
                step=step,
                reuse_config=reuse_config,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            step_time = time.perf_counter() - step_start
            timing["decode_time"] += step_time
            if step == 0:
                timing["ttft"] = step_time
                if reuse_config is not None:
                    reuse_config['decode'] = True 
                    reuse_config['check'] = None
            if stop:
                stopped_by_stop_token = True
                break
            new_token_list.append(next_token.item())

    output_text = tokenizer.decode(new_token_list, skip_special_tokens=True)
    cached_token_list = new_token_list
    if (
        not stopped_by_stop_token
        and len(new_token_list) == max_new_tokens
        and len(new_token_list) > 0
    ):
        cached_token_list = new_token_list[:-1]
    token_ids = torch.tensor([cached_token_list], dtype=torch.long, device=input["input_ids"].device)
    captured_hidden_states = None
    if reuse_config is not None and reuse_config.get("_capture_try_hidden_states"):
        captured_hidden_state_steps = reuse_config.pop("_captured_try_hidden_state_steps", [])
        kept_hidden_state_steps = captured_hidden_state_steps[: token_ids.shape[-1]]
        if kept_hidden_state_steps:
            captured_hidden_states = torch.cat(kept_hidden_state_steps, dim=1)
    return output_text, token_ids, input, captured_hidden_states, timing
