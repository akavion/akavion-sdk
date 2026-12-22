"""Explicit aggregate consumption reporting for engine/framework integrations.

Call ``record`` once per measured inference request or aggregate delta, with an
observation ID unique within the run. Repeating an ID with the same counters is
idempotent. Input tokens include cache hits and writes; output tokens include
reasoning tokens. Prefill counts describe newly computed prompt work, when the
engine measures it. Do not infer cache/prefill/reasoning counts from lengths.
Only integer aggregate counts enter telemetry; content is never accepted.
"""
from ._token_usage import COUNTERS, validated_counters


def record(counters, *, observation_id):
    """Durably record observed deltas on the active run, with explicit usage consent.

    Returns the event UUID, or None when usage reporting is disabled. Integrations
    should supply actual globally aggregated engine counts on the coordinator;
    replica counts and trainer token visits are not inference consumption.
    """
    from . import ACTIVE
    validated_counters(counters)
    context = ACTIVE.get()
    from ._token_usage import ACTIVE_MONITOR
    monitor = getattr(context, 'monitor', None) or ACTIVE_MONITOR.get()
    try:
        if monitor is not None:
            return monitor.record_usage(counters, observation_id=observation_id)
        telemetry = getattr(context, 'telemetry', None)
        if telemetry is None:
            return None
        # Generic entrypoints have no trainer start callback. Explicit consumption
        # reporting establishes their minimal registration before durable recording.
        if telemetry.registration_bytes is None:
            from ._token_usage import usage_consent
            register = getattr(context, 'register_telemetry', None)
            if not usage_consent() or register is None:
                return None
            register(getattr(context, 'telemetry_framework', None) or 'unknown')
        return telemetry.record_usage(counters, observation_id=observation_id)
    except Exception:
        target = monitor or getattr(context, 'telemetry', None)
        if target is not None:
            target.errors += 1
        return None


def from_openai(usage):
    """Normalize OpenAI Chat Completions or Responses aggregate usage dictionaries.

    Cached tokens are already included in input; reasoning tokens are already
    included in output. Missing detail counters remain absent.
    """
    if type(usage) is not dict:
        raise ValueError('invalid_provider_usage')
    result = {}
    for target, names in (('input_tokens', ('input_tokens', 'prompt_tokens')),
                          ('output_tokens', ('output_tokens', 'completion_tokens'))):
        values = [usage[name] for name in names if name in usage and usage[name] is not None]
        if values:
            if len(values) == 2 and values[0] != values[1]:
                raise ValueError('conflicting_provider_usage')
            result[target] = values[0]
    for names, key, target in (
        (('input_tokens_details', 'prompt_tokens_details'), 'cached_tokens', 'cache_read_tokens'),
        (('output_tokens_details', 'completion_tokens_details'), 'reasoning_tokens', 'reasoning_tokens'),
    ):
        for name in names:
            details = usage.get(name)
            if type(details) is dict and key in details and details[key] is not None:
                if target in result and result[target] != details[key]:
                    raise ValueError('conflicting_provider_usage')
                result[target] = details[key]
    return validated_counters(result)


def from_anthropic(usage):
    """Normalize Claude input (uncached + cache read + cache creation) and output.

    Claude's input_tokens excludes its separately reported cache counts. The
    normalized input total includes them, matching OpenAI's inclusive definition.
    """
    if type(usage) is not dict:
        raise ValueError('invalid_provider_usage')
    result = {}
    for source, target in (('input_tokens', 'input_tokens'), ('output_tokens', 'output_tokens'),
                           ('cache_read_input_tokens', 'cache_read_tokens'),
                           ('cache_creation_input_tokens', 'cache_write_tokens')):
        if source in usage and usage[source] is not None:
            result[target] = usage[source]
    for name, value in result.items():
        validated_counters({name: value})
    if 'input_tokens' in result:
        result['input_tokens'] += sum(result.get(name, 0) for name in ('cache_read_tokens', 'cache_write_tokens'))
    return validated_counters(result)
