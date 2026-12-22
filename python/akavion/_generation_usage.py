"""Reduce known generation outputs to scalar counts without reading token IDs.

Only generation results belong here. Training minibatches, cached replay and
optimizer steps must never invoke these reducers as fresh inference work.
Cache/prefill/reasoning work cannot be inferred from attention or loss masks.
"""
from ._token_usage import MAX_COUNTER


def vllm_generation_counters(results):
    """Reduce completed decoder-only vLLM RequestOutputs, never token values.

    This boundary is qualified for the pinned TRL n=1 request shape only.
    Prefix hits come from num_cached_tokens, not a loss mask.
    Cache writes and recomputation after preemption are not observable here.
    """
    if type(results) not in (list, tuple) or not results:
        return {}
    inputs = outputs = cached = 0
    complete_cache = True
    for result in results:
        if getattr(result, 'finished', None) is not True:
            return {}
        if getattr(result, 'encoder_prompt_token_ids', None) is not None:
            return {}  # Decoder-only accounting; encoder work has separate units.
        prompt = getattr(result, 'prompt_token_ids', None)
        completions = getattr(result, 'outputs', None)
        if prompt is None or type(completions) not in (list, tuple) or len(completions) != 1:
            return {}
        prompt_count = len(prompt)
        inputs += prompt_count
        for completion in completions:
            tokens = getattr(completion, 'token_ids', None)
            if tokens is None:
                return {}
            outputs += len(tokens)
        hits = getattr(result, 'num_cached_tokens', None)
        if hits is None:
            complete_cache = False
        elif type(hits) is not int or not 0 <= hits <= prompt_count:
            raise ValueError('invalid_engine_cache_count')
        else:
            cached += hits
    from ._token_usage import validated_counters
    counters = dict(input_tokens=inputs, output_tokens=outputs, requests=len(results))
    if complete_cache:
        counters['cache_read_tokens'] = cached
        # Initial uncached prompt positions, not executed kernel/recompute work.
        counters['prefill_tokens'] = inputs - cached
    return validated_counters(counters)


def _mask_count(value):
    if isinstance(value, (list, tuple)):
        if not value or not all(isinstance(row, (list, tuple)) for row in value):
            raise ValueError('usage_mask_invalid')
        width = len(value[0])
        total = 0
        for row in value:
            if len(row) != width:
                raise ValueError('usage_mask_invalid')
            for bit in row:
                if type(bit) not in (bool, int, float) or bit not in (0, 1):
                    raise ValueError('usage_mask_invalid')
                total += int(bit)
        if total > MAX_COUNTER:
            raise ValueError('usage_counter_overflow')
        return total, (len(value), width)
    # Import the customer's existing Torch only when handed a tensor. The base
    # package/CLI needs no ML dependency. No tensor data is returned or retained.
    import torch
    if (not isinstance(value, torch.Tensor) or value.ndim != 2
            or value.layout != torch.strided or value.device.type not in ('cpu', 'cuda')
            or value.numel() > MAX_COUNTER):
        raise ValueError('usage_mask_invalid')
    value = value.detach()
    if not bool(((value == 0) | (value == 1)).all().item()):
        raise ValueError('usage_mask_invalid')
    return int(value.sum(dtype=torch.int64).item()), tuple(value.shape)


def trl_generation_counters(output, *, unmodified_generation_masks=False):
    """Count one fresh, single-turn TRL generation result, never a loss batch.

Tool/environment continuation makes the assembled prompt and completion masks
insufficient to reconstruct engine request counts and repeated input work. Omit
those observations rather than present incomplete engine work as exact usage.
"""
    # TRL can zero completion masks for truncated responses. Such loss masks
    # cannot measure inference consumption. Admission must establish this fact.
    if unmodified_generation_masks is not True or type(output) is not dict or 'tool_mask' in output:
        return {}
    if not {'prompt_mask', 'completion_mask'} <= output.keys():
        return {}
    prompts, prompt_shape = _mask_count(output['prompt_mask'])
    completions, completion_shape = _mask_count(output['completion_mask'])
    if prompt_shape[0] != completion_shape[0]:
        raise ValueError('usage_batch_invalid')
    return dict(input_tokens=prompts, output_tokens=completions,
                requests=prompt_shape[0])


def rollout_length_counters(output, *, single_turn):
    """Reduce unpadded complete rollout lengths on an owning generation worker.

The caller must establish single-turn generation and unique DP ownership;
TP/CP replicas and training replays are not independent requests. Length-only
facts establish no cache, prefill or reasoning work.
"""
    if single_turn is not True or type(output) is not dict:
        return {}
    totals, responses = output.get('total_lengths'), output.get('response_lengths')
    if (not isinstance(totals, (list, tuple)) or not isinstance(responses, (list, tuple))
            or len(totals) != len(responses)):
        return {}
    inputs = outputs = 0
    for total, response in zip(totals, responses):
        if type(total) is not int or type(response) is not int or not 0 <= response <= total <= MAX_COUNTER:
            raise ValueError('usage_length_invalid')
        inputs += total - response
        outputs += response
    if max(inputs, outputs, len(totals)) > MAX_COUNTER:
        raise ValueError('usage_counter_overflow')
    return dict(input_tokens=inputs, output_tokens=outputs, requests=len(totals))
