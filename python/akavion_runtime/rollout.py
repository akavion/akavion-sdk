"""Hardened async rollout interface flags and opt-in workload-gated upstream ngram (k = 4).

This module configures and audits zero-overhead upstream inference-engine flags
across supported Akavion SDK adapters (``trl``, ``verl``, ``skyrl``, ``miles``,
``slime``) for ``vLLM`` and ``SGLang`` without monkey-patching private engine
internals or adding third-party dependencies.

Two capabilities are provided:

1. **Hardened async rollout interface flags** (token-ID / logprob path):
   - ``detokenize=False`` and ``flat_logprobs=True`` (where token IDs and flat
     sampled logprobs are consumed directly without incremental detokenization
     or per-token dict boxing),
   - ``enable_prefix_caching=True`` on ``vLLM`` (``disable_radix_cache=False``
     on ``SGLang``; ``skip_tokenizer_init=True`` is opt-in via
     ``token_only_rewards=True`` so text-based rewards never receive empty
     strings),
   - async per-trajectory rollout continuation and out-of-process environment
     RPC overlap without wave-lockstep subturn barriers.
   - Customer algorithm parameters (including ``logprobs_mode``, sampling
     temperature/top-p/top-k/min-p, and seed) are never silently overwritten.
   - If the target config object does not expose the required upstream config
     surface, nothing is mutated and the result is refused or honestly labelled
     ``baseline`` (never labelled optimized).

2. **Opt-in experimental workload-gated upstream ``ngram`` speculation
   (``k = 4``, Semantic Class D)**:
   - ``vLLM``: ``speculative_config = {"method": "ngram",
     "num_speculative_tokens": 4, "prompt_lookup_min": 3,
     "prompt_lookup_max": 5}``
   - ``SGLang``: ``speculative_algorithm = "NGRAM"``,
     ``speculative_num_draft_tokens = 4`` (experimental opt-in; target-engine
     verification of ``return_logprob`` and ``temperature > 0`` remains
     required on Linux GPU hosts).
   - Evaluated solely by the C++23 ``akavion::runtime::decide("ngram_speculation")``
     predicate (no Python fallback copy). Admitted only when sampling/logprob
     parameters are compatible (including explicit ``logprobs_mode`` when
     logprobs are requested) and the workload is in the structured
     ``tool_use``/``sql``/``code`` regime on Dense ``>= 4B`` models or
     ``SGLang`` fine-grained ``>= 30B`` MoEs (``V >= 100k``,
     ``num_experts >= 128``, low per-expert fan-out).
   - Disabled (fail-closed or unchanged ``baseline`` with zero config mutations;
     never labelled optimized) on excluded regimes, unknown facts, or
     unsupported config surfaces.

Private research modules are never imported here. CPU/C++23 tests establish no
GPU speedup, numerical parity, or held-out outcome claim.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from . import native
from .status import invalid, require, unsupported

ADAPTERS = ('trl', 'verl', 'skyrl', 'miles', 'slime')
ENGINES = ('vllm', 'sglang')
ADAPTER_ENGINES = {
    'trl': ('vllm',),
    'verl': ('vllm', 'sglang'),
    'skyrl': ('vllm', 'sglang'),
    'miles': ('sglang',),
    'slime': ('sglang',),
}
ARCHITECTURES = ('dense', 'moe')
POSITIVE_WORKLOAD_REGIMES = ('tool_use', 'sql', 'code')
EXCLUDED_WORKLOAD_REGIMES = ('cot_math', 'free_form', 'gsm8k', 'unknown')
WORKLOAD_REGIMES = POSITIVE_WORKLOAD_REGIMES + EXCLUDED_WORKLOAD_REGIMES

NGRAM_DRAFT_TOKENS = 4
NGRAM_PROMPT_LOOKUP_MIN = 3
NGRAM_PROMPT_LOOKUP_MAX = 5

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1

VLLM_NGRAM_SPECULATIVE_CONFIG = {
    'method': 'ngram',
    'num_speculative_tokens': NGRAM_DRAFT_TOKENS,
    'prompt_lookup_min': NGRAM_PROMPT_LOOKUP_MIN,
    'prompt_lookup_max': NGRAM_PROMPT_LOOKUP_MAX,
}
SGLANG_NGRAM_ENGINE_FLAGS = {
    'speculative_algorithm': 'NGRAM',
    'speculative_num_draft_tokens': NGRAM_DRAFT_TOKENS,
}

_TASK_TO_REGIME = {
    'tool_use': 'tool_use',
    'tool-use': 'tool_use',
    'bfcl': 'tool_use',
    'bfcl_v3': 'tool_use',
    'bfcl_v3_multi_turn': 'tool_use',
    'function_calling': 'tool_use',
    'sql': 'sql',
    'sql_sqlite': 'sql',
    'sql_sqlite_multiturn': 'sql',
    'text2sql': 'sql',
    'spider': 'sql',
    'bird_sql': 'sql',
    'code': 'code',
    'swe': 'code',
    'swe_bench': 'code',
    'livecodebench': 'code',
    'gsm8k': 'gsm8k',
    'math': 'cot_math',
    'cot_math': 'cot_math',
    'aime': 'cot_math',
    'hendrycks_math': 'cot_math',
    'free_form': 'free_form',
    'free-form': 'free_form',
    'chat': 'free_form',
    'alfworld': 'free_form',
    'alfworld_multiturn': 'free_form',
}


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_int64(value: Any) -> bool:
    return type(value) is int and _INT64_MIN <= value <= _INT64_MAX


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def parse_finite_float(value: Any, *, field_name: str = 'value') -> float:
    """Parse a finite real number or raise ``INVALID rollout_sampling_param_invalid``."""
    if type(value) is bool or value is None:
        raise invalid('rollout_sampling_param_invalid', field_name)
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise invalid('rollout_sampling_param_invalid', field_name) from exc
    if not math.isfinite(parsed):
        raise invalid('rollout_sampling_param_invalid', field_name)
    return parsed


def parse_nonneg_int(value: Any, *, field_name: str = 'value') -> int:
    """Parse a non-negative int64 or raise ``INVALID rollout_sampling_param_invalid``."""
    if type(value) is bool or value is None:
        raise invalid('rollout_sampling_param_invalid', field_name)
    if type(value) is int:
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = int(value)
        except ValueError as exc:
            raise invalid('rollout_sampling_param_invalid', field_name) from exc
    else:
        raise invalid('rollout_sampling_param_invalid', field_name)
    if parsed < 0 or parsed > _INT64_MAX:
        raise invalid('rollout_sampling_param_invalid', field_name)
    return parsed


def infer_workload_regime(task_or_env: str | None) -> str:
    """Map a declared dataset/environment identifier to a closed workload regime.

    Unrecognized or empty identifiers fail closed as ``'unknown'``.
    """
    if not isinstance(task_or_env, str):
        return 'unknown'
    normalized = task_or_env.strip().lower()
    if not normalized:
        return 'unknown'
    return _TASK_TO_REGIME.get(normalized, 'unknown')


def estimate_params_billions(model_config: dict[str, Any]) -> float:
    """Deterministically estimate total parameter count (in billions) from HF ``config.json``."""
    require(isinstance(model_config, dict), invalid('rollout_model_config_invalid'))
    explicit = model_config.get('num_parameters') or model_config.get('total_params')
    if _is_number(explicit) and float(explicit) > 0.0:
        val = float(explicit)
        return val / 1e9 if val > 1e5 else val

    layers = model_config.get('num_hidden_layers')
    hidden = model_config.get('hidden_size')
    vocab = model_config.get('vocab_size')
    if not (_is_int(layers) and layers > 0 and _is_int(hidden) and hidden > 0 and _is_int(vocab) and vocab > 0):
        return 0.0

    num_heads = model_config.get('num_attention_heads') or 1
    num_kv_heads = model_config.get('num_key_value_heads') or num_heads
    head_dim = model_config.get('head_dim') or (hidden // max(1, int(num_heads)))
    q_dim = int(num_heads) * int(head_dim)
    kv_dim = int(num_kv_heads) * int(head_dim)
    # Q, K, V, O projections per layer.
    attn_params = hidden * (q_dim + 2 * kv_dim) + q_dim * hidden

    num_experts = (
        model_config.get('num_experts')
        or model_config.get('num_local_experts')
        or model_config.get('n_routed_experts')
        or 0
    )
    if _is_int(num_experts) and num_experts > 0:
        inter = model_config.get('moe_intermediate_size') or model_config.get('intermediate_size') or (4 * hidden)
        # Gate/up/down SwiGLU projections per expert + router gate.
        mlp_params = int(num_experts) * 3 * hidden * int(inter) + hidden * int(num_experts)
        shared_inter = model_config.get('shared_expert_intermediate_size') or 0
        if _is_int(shared_inter) and shared_inter > 0:
            mlp_params += 3 * hidden * shared_inter
    else:
        inter = model_config.get('intermediate_size') or (4 * hidden)
        mlp_params = 3 * hidden * int(inter)

    tie = bool(model_config.get('tie_word_embeddings', False))
    embed_params = vocab * hidden * (1 if tie else 2)
    total = embed_params + layers * (attn_params + mlp_params)
    return total / 1e9


@dataclass(frozen=True)
class NgramRegimeFacts:
    """Closed structured facts evaluated by the C++23 upstream ``ngram`` (``k = 4``) predicate."""

    engine: str
    architecture: str
    workload_regime: str
    model_params_billions: float
    vocab_size: int
    num_experts: int = 0
    num_experts_per_tok: int = 0
    batch_pool_size: int = 0
    temperature: float = 0.8
    num_logprobs: int = 0
    logprobs_requested: bool = True
    logprobs_mode: str = 'unknown'
    beam_search: bool = False
    custom_logits_processor: bool = False
    structured_outputs: bool = False

    def to_native_dict(self) -> dict[str, Any]:
        return {
            'engine': self.engine,
            'architecture': self.architecture,
            'workload_regime': self.workload_regime,
            'model_params_billions': float(self.model_params_billions),
            'vocab_size': int(self.vocab_size),
            'num_experts': int(self.num_experts),
            'num_experts_per_tok': int(self.num_experts_per_tok),
            'batch_pool_size': int(self.batch_pool_size),
            'temperature': float(self.temperature),
            'num_logprobs': int(self.num_logprobs),
            'logprobs_requested': bool(self.logprobs_requested),
            'logprobs_mode': self.logprobs_mode,
            'beam_search': bool(self.beam_search),
            'custom_logits_processor': bool(self.custom_logits_processor),
            'structured_outputs': bool(self.structured_outputs),
        }


def facts_from_model_config(
    model_config: dict[str, Any],
    *,
    engine: str,
    workload_regime: str,
    model_params_billions: float | None = None,
    batch_pool_size: int = 0,
    temperature: float = 0.8,
    num_logprobs: int = 0,
    logprobs_requested: bool = True,
    logprobs_mode: str | None = None,
    beam_search: bool = False,
    custom_logits_processor: bool = False,
    structured_outputs: bool = False,
) -> NgramRegimeFacts:
    """Construct ``NgramRegimeFacts`` from a HuggingFace ``config.json`` dict.

    Absent ``logprobs_mode`` fails closed as ``'unknown'`` when ``vllm`` requests
    logprobs (never silently assumed to be ``'processed_logprobs'``).
    """
    require(isinstance(model_config, dict), invalid('rollout_model_config_invalid'))
    raw_experts = (
        model_config.get('num_experts')
        or model_config.get('num_local_experts')
        or model_config.get('n_routed_experts')
        or 0
    )
    num_experts = int(raw_experts) if _is_int(raw_experts) and raw_experts > 0 else 0
    architecture = 'moe' if num_experts > 0 else 'dense'
    raw_topk = model_config.get('num_experts_per_tok') or model_config.get('top_k') or 0
    num_experts_per_tok = int(raw_topk) if _is_int(raw_topk) and raw_topk > 0 else 0
    raw_vocab = model_config.get('vocab_size', 0)
    vocab_size = int(raw_vocab) if _is_int(raw_vocab) else 0
    params_b = (
        parse_finite_float(model_params_billions, field_name='model_params_billions')
        if model_params_billions is not None
        else estimate_params_billions(model_config)
    )
    temp = parse_finite_float(temperature, field_name='temperature')
    pool = parse_nonneg_int(batch_pool_size, field_name='batch_pool_size')
    n_lp = parse_nonneg_int(num_logprobs, field_name='num_logprobs')
    if isinstance(logprobs_mode, str) and logprobs_mode.strip():
        resolved_lp_mode = logprobs_mode.strip()
    elif engine == 'vllm' and logprobs_requested:
        # Fail closed: vLLM defaults to raw_logprobs, which is incompatible with
        # processed-logprob speculative verification. Require explicit mode.
        resolved_lp_mode = 'unknown'
    else:
        resolved_lp_mode = ''
    return NgramRegimeFacts(
        engine=engine,
        architecture=architecture,
        workload_regime=workload_regime,
        model_params_billions=params_b,
        vocab_size=vocab_size,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        batch_pool_size=pool,
        temperature=temp,
        num_logprobs=n_lp,
        logprobs_requested=logprobs_requested,
        logprobs_mode=resolved_lp_mode,
        beam_search=beam_search,
        custom_logits_processor=custom_logits_processor,
        structured_outputs=structured_outputs,
    )


@dataclass(frozen=True)
class NgramDecision:
    """Result of the C++23 workload-gated upstream ``ngram`` (``k = 4``) admission check."""

    admitted: bool
    semantic_class: str
    effective_strategy: str
    reasons: tuple[str, ...]
    engine: str
    engine_config: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_facts_types(facts: NgramRegimeFacts) -> None:
    require(isinstance(facts, NgramRegimeFacts), invalid('ngram_facts_invalid'))
    for field_name in ('engine', 'architecture', 'workload_regime', 'logprobs_mode'):
        require(type(getattr(facts, field_name)) is str, invalid('ngram_facts_invalid', field_name))
    for field_name in ('vocab_size', 'num_experts', 'num_experts_per_tok', 'batch_pool_size', 'num_logprobs'):
        require(_is_int64(getattr(facts, field_name)), invalid('ngram_facts_invalid', field_name))
    for field_name in ('logprobs_requested', 'beam_search', 'custom_logits_processor', 'structured_outputs'):
        require(type(getattr(facts, field_name)) is bool, invalid('ngram_facts_invalid', field_name))
    for field_name in ('model_params_billions', 'temperature'):
        value = getattr(facts, field_name)
        require(_is_number(value), invalid('ngram_facts_invalid', field_name))


def _admitted_engine_config(engine: str) -> dict[str, Any]:
    if engine == 'vllm':
        return {'speculative_config': dict(VLLM_NGRAM_SPECULATIVE_CONFIG)}
    if engine == 'sglang':
        return dict(SGLANG_NGRAM_ENGINE_FLAGS)
    raise invalid('unsupported_engine', engine)


def evaluate_ngram_regime(
    facts: NgramRegimeFacts,
    *,
    on_unavailable: str = 'baseline',
) -> NgramDecision:
    """Evaluate the opt-in upstream ``ngram`` (``k = 4``) regime guard via C++23 ``native.decision``.

    There is no Python fallback copy: C++23 ``akavion::runtime::decide`` is the
    sole predicate implementation.

    When refused:
    - ``on_unavailable='refuse'`` raises ``UNSUPPORTED ngram_regime_refused``.
    - ``on_unavailable='baseline'`` returns an explicit Baseline-labelled
      decision (``admitted=False, effective_strategy='baseline',
      semantic_class='unchanged', engine_config={}``). A refused/disabled ngram
      plan is never labelled optimized.
    """
    require(on_unavailable in ('baseline', 'refuse'), invalid('rollout_policy_invalid', on_unavailable))
    _validate_facts_types(facts)
    native_verdict = native.decision('ngram_speculation', **facts.to_native_dict())
    admitted = bool(native_verdict['admitted'])
    reasons = tuple(str(r) for r in native_verdict['reasons'])
    semantic_class = str(native_verdict['semantic_class'])
    effective_strategy = str(native_verdict['effective_strategy'])

    if not admitted:
        if on_unavailable == 'refuse':
            raise unsupported('ngram_regime_refused', ','.join(reasons))
        return NgramDecision(
            admitted=False,
            semantic_class='unchanged',
            effective_strategy='baseline',
            reasons=reasons,
            engine=facts.engine,
            engine_config={},
        )
    return NgramDecision(
        admitted=True,
        semantic_class=semantic_class,
        effective_strategy=effective_strategy,
        reasons=(),
        engine=facts.engine,
        engine_config=_admitted_engine_config(facts.engine),
    )


@dataclass(frozen=True)
class HardenedRolloutConfig:
    """Zero-overhead upstream rollout configuration for one supported Akavion adapter."""

    adapter: str
    engine: str
    engine_flags: dict[str, Any]
    sampling_flags: dict[str, Any]
    async_continuation: dict[str, Any]
    ngram: NgramDecision | None
    effective_strategy: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _baseline_rollout_config(
    adapter: str,
    engine: str,
    ngram_decision: NgramDecision | None,
) -> HardenedRolloutConfig:
    """Construct a true no-op Baseline config that mutates zero target fields."""
    return HardenedRolloutConfig(
        adapter=adapter,
        engine=engine,
        engine_flags={},
        sampling_flags={},
        async_continuation={},
        ngram=ngram_decision,
        effective_strategy='baseline',
    )


def build_rollout_config(
    adapter: str,
    engine: str | None = None,
    *,
    logprobs_requested: bool = True,
    multi_turn: bool = True,
    token_only_rewards: bool = False,
    ngram_facts: NgramRegimeFacts | None = None,
    on_ngram_unavailable: str = 'baseline',
) -> HardenedRolloutConfig:
    """Build hardened async rollout interface flags and optional opt-in ``ngram`` config.

    - Never modifies customer algorithm parameters (including ``logprobs_mode``).
    - When ``ngram_facts`` is supplied and refused under ``on_ngram_unavailable='baseline'``,
      returns a true no-op Baseline config (empty flag tables, zero mutations).
    - SGLang ``skip_tokenizer_init=True`` is opt-in via ``token_only_rewards=True``
      so text-based reward functions never receive empty strings.
    """
    require(adapter in ADAPTERS, unsupported('rollout_adapter_unsupported', str(adapter)))
    allowed_engines = ADAPTER_ENGINES[adapter]
    resolved_engine = allowed_engines[0] if engine is None else engine
    require(
        resolved_engine in allowed_engines,
        unsupported('rollout_engine_unsupported', f'{adapter}:{resolved_engine}'),
    )
    require(
        type(logprobs_requested) is bool and type(multi_turn) is bool and type(token_only_rewards) is bool,
        invalid('rollout_options_invalid'),
    )

    ngram_decision: NgramDecision | None = None
    if ngram_facts is not None:
        require(
            ngram_facts.engine == resolved_engine,
            invalid('rollout_engine_mismatch', f'{ngram_facts.engine}!={resolved_engine}'),
        )
        ngram_decision = evaluate_ngram_regime(
            ngram_facts,
            on_unavailable=on_ngram_unavailable,
        )
        if not ngram_decision.admitted:
            # Refused ngram under 'baseline' policy: true no-op baseline, zero mutations.
            return _baseline_rollout_config(adapter, resolved_engine, ngram_decision)

    ngram_admitted = ngram_decision is not None and ngram_decision.admitted

    if adapter == 'trl':
        engine_flags: dict[str, Any] = {'vllm_enable_prefix_caching': True}
        if ngram_admitted:
            engine_flags['vllm_speculative_config'] = dict(VLLM_NGRAM_SPECULATIVE_CONFIG)
        sampling_flags: dict[str, Any] = {'detokenize': False, 'flat_logprobs': True}
        async_continuation: dict[str, Any] = {
            'per_trajectory_continuation': bool(multi_turn),
            'wave_lockstep_barrier': False,
        }
    elif adapter == 'verl':
        if resolved_engine == 'vllm':
            vllm_kwargs: dict[str, Any] = {'enable_prefix_caching': True}
            if ngram_admitted:
                vllm_kwargs['speculative_config'] = dict(VLLM_NGRAM_SPECULATIVE_CONFIG)
            engine_flags = {'enable_prefix_caching': True, 'engine_kwargs': {'vllm': vllm_kwargs}}
            sampling_flags = {'detokenize': False, 'flat_logprobs': True}
        else:
            sgl_kwargs: dict[str, Any] = {'disable_radix_cache': False}
            if token_only_rewards:
                sgl_kwargs['skip_tokenizer_init'] = True
            if ngram_admitted:
                sgl_kwargs.update(SGLANG_NGRAM_ENGINE_FLAGS)
            engine_flags = {'engine_kwargs': {'sglang': sgl_kwargs}}
            sampling_flags = {'detokenize': False}
        async_continuation = {
            'mode': 'async',
            'per_trajectory_continuation': True,
            'wave_lockstep_barrier': False,
            'out_of_process_env_overlap': True,
        }
    elif adapter == 'skyrl':
        if resolved_engine == 'vllm':
            init_kwargs: dict[str, Any] = {'enable_prefix_caching': True}
            if ngram_admitted:
                init_kwargs['speculative_config'] = dict(VLLM_NGRAM_SPECULATIVE_CONFIG)
            engine_flags = {'engine_init_kwargs': init_kwargs}
            sampling_flags = {'detokenize': False, 'flat_logprobs': True}
        else:
            init_kwargs = {'disable_radix_cache': False}
            if token_only_rewards:
                init_kwargs['skip_tokenizer_init'] = True
            if ngram_admitted:
                init_kwargs.update(SGLANG_NGRAM_ENGINE_FLAGS)
            engine_flags = {'engine_init_kwargs': init_kwargs}
            sampling_flags = {'detokenize': False}
        async_continuation = {
            'batched': False,
            'async_engine': True,
            'wave_lockstep_barrier': False,
            'out_of_process_env_overlap': True,
        }
    else:
        # Miles and Slime configure SGLang rollout engines via ``sglang_*`` flags.
        engine_flags = {'sglang_disable_radix_cache': False}
        if token_only_rewards:
            engine_flags['sglang_skip_tokenizer_init'] = True
        if ngram_admitted:
            engine_flags['sglang_speculative_algorithm'] = 'NGRAM'
            engine_flags['sglang_speculative_num_draft_tokens'] = NGRAM_DRAFT_TOKENS
        sampling_flags = {'detokenize': False}
        async_continuation = {
            'per_trajectory_continuation': True,
            'wave_lockstep_barrier': False,
            'out_of_process_env_overlap': True,
        }

    effective_strategy = (
        'hardened_async_rollout+ngram_speculation' if ngram_admitted else 'hardened_async_rollout'
    )

    return HardenedRolloutConfig(
        adapter=adapter,
        engine=resolved_engine,
        engine_flags=engine_flags,
        sampling_flags=sampling_flags,
        async_continuation=async_continuation,
        ngram=ngram_decision,
        effective_strategy=effective_strategy,
    )


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return getattr(obj, key, default)
    except Exception:
        return default


def _has_field(obj: Any, key: str) -> bool:
    if obj is None:
        return False
    if isinstance(obj, dict):
        return True
    try:
        return hasattr(obj, key)
    except Exception:
        return False


def _is_mapping_like(obj: Any) -> bool:
    return isinstance(obj, dict) or (hasattr(obj, '__getitem__') and hasattr(obj, '__setitem__'))


def _set_checked(obj: Any, key: str, value: Any) -> None:
    try:
        if isinstance(obj, dict) or (hasattr(obj, '__setitem__') and not hasattr(obj, key)):
            obj[key] = value
        else:
            setattr(obj, key, value)
    except Exception as exc:
        raise unsupported('rollout_config_surface_unsupported', f'{key}:{type(exc).__name__}') from exc


def _check_surface_support(target: Any, config: HardenedRolloutConfig) -> list[str]:
    """Return missing required config surface keys BEFORE mutating ``target``."""
    missing: list[str] = []
    adapter = config.adapter

    if adapter == 'trl':
        for key in config.engine_flags:
            if not _has_field(target, key):
                missing.append(key)
        if config.sampling_flags and not _has_field(target, 'vllm_sampling_params'):
            missing.append('vllm_sampling_params')
        return missing

    if adapter == 'verl':
        arr = _get(target, 'actor_rollout_ref', target)
        rollout = _get(arr, 'rollout', arr)
        if rollout is None:
            return ['actor_rollout_ref.rollout']
        if config.engine == 'vllm':
            if not _has_field(rollout, 'enable_prefix_caching'):
                missing.append('rollout.enable_prefix_caching')
        if not _has_field(rollout, 'engine_kwargs'):
            missing.append('rollout.engine_kwargs')
        else:
            ek = _get(rollout, 'engine_kwargs', None)
            if ek is not None:
                if not _has_field(ek, config.engine):
                    missing.append(f'rollout.engine_kwargs.{config.engine}')
                else:
                    sub_ek = _get(ek, config.engine, None)
                    if sub_ek is not None and not isinstance(sub_ek, dict):
                        for k in config.engine_flags['engine_kwargs'][config.engine]:
                            if not _has_field(sub_ek, k):
                                missing.append(f'rollout.engine_kwargs.{config.engine}.{k}')
        if not _has_field(rollout, 'mode'):
            missing.append('rollout.mode')
        return missing

    if adapter == 'skyrl':
        gen = _get(target, 'generator', target)
        ie = _get(gen, 'inference_engine', gen)
        if ie is None:
            return ['generator.inference_engine']
        if not _has_field(ie, 'engine_init_kwargs'):
            missing.append('inference_engine.engine_init_kwargs')
        else:
            init_kw = _get(ie, 'engine_init_kwargs', None)
            if init_kw is not None and not isinstance(init_kw, dict):
                for k in config.engine_flags['engine_init_kwargs']:
                    if not _has_field(init_kw, k):
                        missing.append(f'inference_engine.engine_init_kwargs.{k}')
        if not _has_field(gen, 'batched'):
            missing.append('generator.batched')
        if not _has_field(ie, 'async_engine'):
            missing.append('inference_engine.async_engine')
        return missing

    # Miles & Slime (SGLang).
    for key in config.engine_flags:
        if not _has_field(target, key):
            missing.append(key)
    return missing


def _downgrade_surface_unsupported(
    config: HardenedRolloutConfig,
    missing: list[str],
    on_unavailable: str,
) -> tuple[HardenedRolloutConfig, dict[str, Any]]:
    detail = ','.join(missing)
    if on_unavailable == 'refuse':
        raise unsupported('rollout_config_surface_unsupported', detail)
    downgraded_ngram = None
    if config.ngram is not None:
        downgraded_ngram = NgramDecision(
            admitted=False,
            semantic_class='unchanged',
            effective_strategy='baseline',
            reasons=tuple(dict.fromkeys((*config.ngram.reasons, 'config_surface_unsupported'))),
            engine=config.engine,
            engine_config={},
        )
    return _baseline_rollout_config(config.adapter, config.engine, downgraded_ngram), {}


def apply_and_finalize_rollout_config(
    target: Any,
    config: HardenedRolloutConfig,
    *,
    on_unavailable: str = 'baseline',
) -> tuple[HardenedRolloutConfig, dict[str, Any]]:
    """Atomically apply ``config`` to ``target`` and return ``(final_config, applied_keys)``.

    - If ``config.effective_strategy == 'baseline'``, performs ZERO mutations
      and returns ``(config, {})``.
    - Pre-checks that ``target`` exposes every required upstream field BEFORE
      writing any key. If a required surface is missing or rejects writes (e.g.,
      a real TRL ``GRPOConfig`` without ``vllm_speculative_config`` or a strict
      struct-mode OmegaConf ``DictConfig``), leaves ``target`` unchanged and
      either refuses or returns an honestly labelled ``baseline`` config.
    - Never labels an unapplied/no-op config as optimized.
    """
    require(isinstance(config, HardenedRolloutConfig), invalid('rollout_config_invalid'))
    require(on_unavailable in ('baseline', 'refuse'), invalid('rollout_policy_invalid', on_unavailable))

    if config.effective_strategy == 'baseline':
        return config, {}

    missing = _check_surface_support(target, config)
    if missing:
        return _downgrade_surface_unsupported(config, missing, on_unavailable)

    applied: dict[str, Any] = {}
    adapter = config.adapter
    undo: list[tuple[Any, str, bool, Any, bool]] = []

    def _set_tx(obj: Any, key: str, value: Any) -> None:
        use_item = isinstance(obj, dict) or (hasattr(obj, '__setitem__') and not hasattr(obj, key))
        if use_item:
            try:
                existed = key in obj
                old = obj[key] if existed else None
            except Exception:
                existed, old = False, None
        else:
            existed = hasattr(obj, key)
            old = getattr(obj, key, None) if existed else None
        _set_checked(obj, key, value)
        undo.append((obj, key, existed, old, use_item))

    def _rollback() -> bool:
        ok = True
        for obj, key, existed, old, use_item in reversed(undo):
            try:
                if use_item:
                    if existed:
                        obj[key] = old
                    else:
                        del obj[key]
                else:
                    if existed:
                        setattr(obj, key, old)
                    else:
                        delattr(obj, key)
            except Exception:
                ok = False
        return ok

    try:
        if adapter == 'trl':
            for key, value in config.engine_flags.items():
                _set_tx(target, key, value)
                applied[key] = value
            if config.sampling_flags:
                extra_sampling = _get(target, 'vllm_sampling_params', None)
                if isinstance(extra_sampling, dict):
                    for sk, sv in config.sampling_flags.items():
                        _set_tx(extra_sampling, sk, sv)
                    applied['vllm_sampling_params'] = dict(extra_sampling)
                else:
                    _set_tx(target, 'vllm_sampling_params', dict(config.sampling_flags))
                    applied['vllm_sampling_params'] = dict(config.sampling_flags)
            return config, applied

        if adapter == 'verl':
            arr = _get(target, 'actor_rollout_ref', target)
            rollout = _get(arr, 'rollout', arr)
            sub_key = config.engine
            sub_flags = dict(config.engine_flags['engine_kwargs'][sub_key])
            ek = _get(rollout, 'engine_kwargs', None)
            if ek is None:
                _set_tx(rollout, 'engine_kwargs', {sub_key: sub_flags})
            else:
                sub_ek = _get(ek, sub_key, None)
                if sub_ek is None:
                    _set_tx(ek, sub_key, sub_flags)
                else:
                    for k, v in sub_flags.items():
                        _set_tx(sub_ek, k, v)
            applied[f'engine_kwargs.{sub_key}'] = sub_flags
            if config.engine == 'vllm':
                _set_tx(rollout, 'enable_prefix_caching', True)
                applied['enable_prefix_caching'] = True
            _set_tx(rollout, 'mode', config.async_continuation['mode'])
            applied['mode'] = config.async_continuation['mode']
            val_kwargs = _get(rollout, 'sampling_kwargs', None)
            if isinstance(val_kwargs, dict):
                for sk, sv in config.sampling_flags.items():
                    _set_tx(val_kwargs, sk, sv)
                applied['sampling_kwargs'] = dict(val_kwargs)
            elif _has_field(rollout, 'sampling_kwargs'):
                _set_tx(rollout, 'sampling_kwargs', dict(config.sampling_flags))
                applied['sampling_kwargs'] = dict(config.sampling_flags)
            return config, applied

        if adapter == 'skyrl':
            gen = _get(target, 'generator', target)
            ie = _get(gen, 'inference_engine', gen)
            init_flags = dict(config.engine_flags['engine_init_kwargs'])
            init_kw = _get(ie, 'engine_init_kwargs', None)
            if init_kw is None:
                _set_tx(ie, 'engine_init_kwargs', init_flags)
            else:
                for k, v in init_flags.items():
                    _set_tx(init_kw, k, v)
            applied['engine_init_kwargs'] = init_flags
            _set_tx(gen, 'batched', False)
            applied['batched'] = False
            _set_tx(ie, 'async_engine', True)
            applied['async_engine'] = True
            sp = _get(gen, 'sampling_params', None)
            if sp is not None:
                for k, v in config.sampling_flags.items():
                    if _has_field(sp, k):
                        _set_tx(sp, k, v)
                        applied[f'sampling_params.{k}'] = v
            return config, applied

        # Miles and Slime (SGLang).
        for key, value in config.engine_flags.items():
            _set_tx(target, key, value)
            applied[key] = value
        if _has_field(target, 'rollout_detokenize'):
            _set_tx(target, 'rollout_detokenize', False)
            applied['rollout_detokenize'] = False
        return config, applied
    except Exception as exc:
        from .status import Refusal
        restored = _rollback()
        if isinstance(exc, Refusal) and exc.reason == 'rollout_config_surface_unsupported':
            if not restored:
                raise unsupported('rollout_config_surface_unsupported', 'partial_write_rollback_failed') from exc
            if on_unavailable == 'refuse':
                raise
            return _downgrade_surface_unsupported(config, [exc.detail or 'write_rejected'], 'baseline')
        raise


def apply_rollout_config(
    target: Any,
    config: HardenedRolloutConfig,
    *,
    on_unavailable: str = 'refuse',
) -> dict[str, Any]:
    """Apply ``config`` to ``target``; fails closed on unsupported config surfaces."""
    _final, applied = apply_and_finalize_rollout_config(target, config, on_unavailable=on_unavailable)
    return applied


def _extract_ngram_config(adapter: str, target: Any) -> tuple[str, dict[str, Any] | None]:
    """Detect whether upstream ngram speculation is configured on ``target``."""
    if adapter == 'trl':
        spec = _get(target, 'vllm_speculative_config', None)
        if isinstance(spec, dict) and str(spec.get('method', '')).lower() == 'ngram':
            return 'vllm', dict(spec)
        return 'vllm', None

    if adapter == 'verl':
        arr = _get(target, 'actor_rollout_ref', target)
        rollout = _get(arr, 'rollout', arr)
        engine = str(_get(rollout, 'name', 'vllm') or 'vllm').lower()
        ek = _get(rollout, 'engine_kwargs', None)
        if engine == 'vllm':
            vllm_ek = _get(ek, 'vllm', None)
            spec = _get(vllm_ek, 'speculative_config', None) or _get(rollout, 'speculative_config', None)
            if isinstance(spec, dict) and str(spec.get('method', '')).lower() == 'ngram':
                return 'vllm', dict(spec)
            return 'vllm', None
        sgl_ek = _get(ek, 'sglang', None)
        algo = _get(sgl_ek, 'speculative_algorithm', None) or _get(rollout, 'speculative_algorithm', None)
        if isinstance(algo, str) and algo.upper() == 'NGRAM':
            drafts = _get(sgl_ek, 'speculative_num_draft_tokens', None)
            if drafts is None:
                drafts = _get(rollout, 'speculative_num_draft_tokens', None)
            return 'sglang', {'speculative_algorithm': algo.upper(), 'speculative_num_draft_tokens': drafts}
        return 'sglang', None

    if adapter == 'skyrl':
        gen = _get(target, 'generator', target)
        ie = _get(gen, 'inference_engine', gen)
        engine = str(_get(ie, 'backend', 'vllm') or 'vllm').lower()
        init_kw = _get(ie, 'engine_init_kwargs', None)
        if engine == 'vllm':
            spec = _get(init_kw, 'speculative_config', None)
            if isinstance(spec, dict) and str(spec.get('method', '')).lower() == 'ngram':
                return 'vllm', dict(spec)
            return 'vllm', None
        algo = _get(init_kw, 'speculative_algorithm', None)
        if isinstance(algo, str) and algo.upper() == 'NGRAM':
            return 'sglang', {
                'speculative_algorithm': algo.upper(),
                'speculative_num_draft_tokens': _get(init_kw, 'speculative_num_draft_tokens', None),
            }
        return 'sglang', None

    # Miles & Slime (SGLang).
    algo = _get(target, 'sglang_speculative_algorithm', None)
    if isinstance(algo, str) and algo.upper() == 'NGRAM':
        return 'sglang', {
            'speculative_algorithm': algo.upper(),
            'speculative_num_draft_tokens': _get(target, 'sglang_speculative_num_draft_tokens', None),
        }
    return 'sglang', None


def _collect_decoding_surfaces(adapter: str, target: Any) -> list[Any]:
    surfaces: list[Any] = [target]
    if adapter == 'trl':
        surfaces.append(_get(target, 'vllm_sampling_params', None))
        surfaces.append(_get(target, 'generation_kwargs', None))
    elif adapter == 'verl':
        arr = _get(target, 'actor_rollout_ref', target)
        rollout = _get(arr, 'rollout', arr)
        ek = _get(rollout, 'engine_kwargs', None)
        surfaces.extend([
            rollout,
            _get(rollout, 'sampling_kwargs', None),
            _get(rollout, 'val_kwargs', None),
            _get(rollout, 'override_generation_config', None),
            _get(ek, 'vllm', None),
            _get(ek, 'sglang', None),
        ])
    elif adapter == 'skyrl':
        gen = _get(target, 'generator', target)
        ie = _get(gen, 'inference_engine', gen)
        surfaces.extend([
            gen,
            ie,
            _get(gen, 'sampling_params', None),
            _get(ie, 'engine_init_kwargs', None),
        ])
    else:
        # Miles / Slime.
        surfaces.append(_get(target, 'sampling_params', None))
    return [s for s in surfaces if s is not None]


def _extract_decoding_guards(adapter: str, target: Any) -> dict[str, Any]:
    """Read beam search, custom logits processors, structured outputs, and logprobs_mode from target."""
    surfaces = _collect_decoding_surfaces(adapter, target)
    beam_search = False
    custom_logits_processor = False
    structured_outputs = False
    logprobs_mode: str | None = None

    for s in surfaces:
        if bool(_get(s, 'use_beam_search', False)) or bool(_get(s, 'beam_search', False)):
            beam_search = True
        for beam_key in ('num_beams', 'best_of'):
            val = _get(s, beam_key, None)
            if type(val) is int and val > 1:
                beam_search = True
        for lp_key in ('logits_processors', 'custom_logits_processor'):
            val = _get(s, lp_key, None)
            if val:
                custom_logits_processor = True
        for so_key in (
            'guided_decoding', 'guided_decoding_backend', 'structured_outputs',
            'response_format', 'grammar', 'regex', 'json_schema',
        ):
            val = _get(s, so_key, None)
            if val:
                structured_outputs = True
        if logprobs_mode is None:
            for mode_key in ('vllm_logprobs_mode', 'logprobs_mode'):
                val = _get(s, mode_key, None)
                if isinstance(val, str) and val.strip():
                    logprobs_mode = val.strip()
                    break

    return {
        'beam_search': beam_search,
        'custom_logits_processor': custom_logits_processor,
        'structured_outputs': structured_outputs,
        'logprobs_mode': logprobs_mode,
    }


def _check_ngram_params(engine: str, spec: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    if engine == 'vllm':
        if spec.get('num_speculative_tokens') != NGRAM_DRAFT_TOKENS:
            issues.append('ngram_draft_tokens_mismatch')
        if spec.get('prompt_lookup_min') != NGRAM_PROMPT_LOOKUP_MIN:
            issues.append('ngram_prompt_lookup_min_mismatch')
        if spec.get('prompt_lookup_max') != NGRAM_PROMPT_LOOKUP_MAX:
            issues.append('ngram_prompt_lookup_max_mismatch')
    elif engine == 'sglang':
        if spec.get('speculative_num_draft_tokens') != NGRAM_DRAFT_TOKENS:
            issues.append('ngram_draft_tokens_mismatch')
    else:
        issues.append('unsupported_engine')
    return issues


def audit_rollout_config(
    adapter: str,
    target: Any,
    *,
    ngram_facts: NgramRegimeFacts | None = None,
    require_hardened: bool = False,
    on_ngram_violation: str = 'refuse',
) -> dict[str, Any]:
    """Audit a framework config for hardened async rollout flags and fail-closed ``ngram`` guards.

    If ``target`` configures upstream ``ngram`` speculation:
    - Exact ``k = 4`` parameters are verified.
    - If ``ngram_facts`` is absent or fails the C++23 regime guard, this fails
      closed (raises ``UNSUPPORTED ngram_regime_refused`` when
      ``on_ngram_violation='refuse'`` or reports ``effective_strategy='baseline'``
      with violations when ``on_ngram_violation='baseline'``).
    """
    require(adapter in ADAPTERS, unsupported('rollout_adapter_unsupported', str(adapter)))
    require(on_ngram_violation in ('refuse', 'baseline'), invalid('rollout_policy_invalid', on_ngram_violation))

    engine, ngram_spec = _extract_ngram_config(adapter, target)
    violations: list[str] = []

    if adapter == 'trl':
        if _get(target, 'vllm_enable_prefix_caching', None) is False:
            violations.append('prefix_caching_disabled')
        sp = _get(target, 'vllm_sampling_params', None)
        if isinstance(sp, dict):
            if sp.get('detokenize') is True:
                violations.append('detokenize_enabled')
            if sp.get('flat_logprobs') is False:
                violations.append('flat_logprobs_disabled')
    elif adapter == 'verl':
        arr = _get(target, 'actor_rollout_ref', target)
        rollout = _get(arr, 'rollout', arr)
        ek = _get(rollout, 'engine_kwargs', None)
        if engine == 'vllm':
            vllm_ek = _get(ek, 'vllm', None)
            if _get(rollout, 'enable_prefix_caching', None) is False or _get(vllm_ek, 'enable_prefix_caching', None) is False:
                violations.append('prefix_caching_disabled')
        elif engine == 'sglang':
            sgl_ek = _get(ek, 'sglang', None)
            if _get(sgl_ek, 'disable_radix_cache', None) is True:
                violations.append('radix_cache_disabled')
        if require_hardened and _get(rollout, 'mode', None) == 'sync':
            violations.append('wave_lockstep_sync_rollout')
    elif adapter == 'skyrl':
        gen = _get(target, 'generator', target)
        ie = _get(gen, 'inference_engine', gen)
        init_kw = _get(ie, 'engine_init_kwargs', None)
        if engine == 'vllm':
            if _get(init_kw, 'enable_prefix_caching', None) is False:
                violations.append('prefix_caching_disabled')
        elif engine == 'sglang':
            if _get(init_kw, 'disable_radix_cache', None) is True:
                violations.append('radix_cache_disabled')
        if _get(gen, 'batched', None) is True:
            violations.append('wave_lockstep_batched_generator')
        sp = _get(gen, 'sampling_params', None)
        if sp is not None:
            if _get(sp, 'detokenize', None) is True:
                violations.append('detokenize_enabled')
            if engine == 'vllm' and _get(sp, 'flat_logprobs', None) is False:
                violations.append('flat_logprobs_disabled')
    else:
        # Miles / Slime (SGLang).
        if _get(target, 'sglang_disable_radix_cache', None) is True:
            violations.append('radix_cache_disabled')
        if _get(target, 'rollout_detokenize', None) is True:
            violations.append('detokenize_enabled')

    ngram_decision: NgramDecision | None = None
    ngram_violations: list[str] = []
    if ngram_spec is not None:
        ngram_violations.extend(_check_ngram_params(engine, ngram_spec))
        if ngram_facts is None:
            ngram_violations.append('ngram_regime_unverified')
        else:
            if ngram_facts.engine != engine:
                ngram_violations.append('rollout_engine_mismatch')
            else:
                ngram_decision = evaluate_ngram_regime(
                    ngram_facts,
                    on_unavailable='baseline',
                )
                if not ngram_decision.admitted:
                    ngram_violations.extend(ngram_decision.reasons)
        if ngram_violations and on_ngram_violation == 'refuse':
            raise unsupported('ngram_regime_refused', ','.join(ngram_violations))

    if require_hardened and violations:
        raise unsupported('rollout_interface_not_hardened', ','.join(violations))

    effective_strategy = 'baseline'
    if ngram_spec is not None and not ngram_violations and not violations:
        effective_strategy = 'hardened_async_rollout+ngram_speculation'
    elif not violations and not ngram_violations:
        effective_strategy = 'hardened_async_rollout'

    return {
        'adapter': adapter,
        'engine': engine,
        'ngram_configured': ngram_spec is not None,
        'ngram_admitted': ngram_spec is not None and not ngram_violations,
        'ngram_decision': ngram_decision.as_dict() if ngram_decision is not None else None,
        'violations': tuple(violations),
        'ngram_violations': tuple(ngram_violations),
        'effective_strategy': effective_strategy,
    }


def enforce_vllm_sampling_flags(sampling_params: Any) -> Any:
    """Enforce zero-overhead ``detokenize=False`` and ``flat_logprobs=True`` on vLLM SamplingParams.

    Only sets supported public fields on an existing ``SamplingParams`` or dict;
    never patches private vLLM verifier internals or changes customer sampling
    distributions (temperature, top_p, top_k, max_tokens, seed).
    """
    if isinstance(sampling_params, dict):
        sampling_params['detokenize'] = False
        sampling_params['flat_logprobs'] = True
        return sampling_params
    if hasattr(sampling_params, 'detokenize'):
        sampling_params.detokenize = False
    if hasattr(sampling_params, 'flat_logprobs'):
        sampling_params.flat_logprobs = True
    return sampling_params


def extract_sampled_logprobs(raw_logprobs: Any, token_ids: Any) -> list[float]:
    """Consume flat sampled logprobs (``flat_logprobs=True``) or legacy per-token dict logprobs.

    Avoids per-token dict boxing on the hardened flat-logprobs path while
    remaining compatible with stock ``list[dict[int, Logprob]]`` outputs.
    Fails closed on shape mismatch, missing token IDs, or non-finite values.
    """
    if token_ids is None:
        raise invalid('rollout_logprobs_token_ids_missing')
    ids = list(token_ids)
    if raw_logprobs is None:
        raise invalid('rollout_logprobs_missing')

    # vLLM FlatLogprobs exposes parallel ``logprobs`` / ``token_ids`` / ``start_indices`` arrays.
    if hasattr(raw_logprobs, 'start_indices') and hasattr(raw_logprobs, 'logprobs'):
        starts = raw_logprobs.start_indices
        ends = getattr(raw_logprobs, 'end_indices', None)
        flat_lps = raw_logprobs.logprobs
        flat_ids = getattr(raw_logprobs, 'token_ids', None)
        require(flat_ids is not None, invalid('rollout_logprobs_token_ids_missing'))
        require(len(starts) == len(ids), invalid('rollout_logprobs_length_mismatch'))
        out: list[float] = []
        for idx, tid in enumerate(ids):
            s = int(starts[idx])
            e = int(ends[idx]) if ends is not None else (int(starts[idx + 1]) if idx + 1 < len(starts) else len(flat_lps))
            require(0 <= s < e <= len(flat_lps) and e <= len(flat_ids), invalid('rollout_logprobs_malformed'))
            chosen = None
            for pos in range(s, e):
                if int(flat_ids[pos]) == int(tid):
                    chosen = float(flat_lps[pos])
                    break
            require(chosen is not None, invalid('rollout_logprobs_token_missing'))
            require(math.isfinite(chosen), invalid('rollout_logprobs_nonfinite'))
            out.append(chosen)
        return out

    items = list(raw_logprobs)
    require(len(items) == len(ids), invalid('rollout_logprobs_length_mismatch'))
    out = []
    for entry, tid in zip(items, ids, strict=True):
        if type(entry) in (int, float):
            val = float(entry)
        elif isinstance(entry, dict):
            require(tid in entry, invalid('rollout_logprobs_token_missing'))
            lp_obj = entry[tid]
            val = float(lp_obj.logprob if hasattr(lp_obj, 'logprob') else lp_obj)
        elif hasattr(entry, 'logprob'):
            val = float(entry.logprob)
        else:
            raise invalid('rollout_logprobs_malformed')
        require(math.isfinite(val), invalid('rollout_logprobs_nonfinite'))
        out.append(val)
    return out


def audit_adapter_ngram_if_configured(
    adapter: str,
    target: Any,
    *,
    model_config: dict[str, Any] | None = None,
    workload_regime: str | None = None,
    temperature: Any = None,
    logprobs_requested: bool = True,
    logprobs_mode: str | None = None,
    batch_pool_size: int = 0,
    num_logprobs: int = 0,
    on_ngram_violation: str = 'refuse',
) -> dict[str, Any]:
    """Fail-closed admission check invoked by SDK adapters when upstream ngram is configured.

    When upstream ngram is NOT configured on ``target``, returns an ordinary
    non-ngram audit record without rejecting existing recipes or requiring the
    C++23 ngram predicate.
    When upstream ngram IS configured on ``target``, reads all decoding guards
    (beam search, custom logits processors, structured outputs, explicit
    ``logprobs_mode``, finite ``temperature``) directly from ``target``, invokes
    the C++23 predicate, and fails closed on any missing or incompatible fact.
    """
    engine, ngram_spec = _extract_ngram_config(adapter, target)
    if ngram_spec is None:
        return audit_rollout_config(
            adapter,
            target,
            ngram_facts=None,
            require_hardened=False,
            on_ngram_violation=on_ngram_violation,
        )

    guards = _extract_decoding_guards(adapter, target)
    resolved_lp_mode = logprobs_mode if (isinstance(logprobs_mode, str) and logprobs_mode.strip()) else guards['logprobs_mode']
    if temperature is None:
        if on_ngram_violation == 'refuse':
            raise unsupported('ngram_regime_refused', 'temperature_missing')
        return {
            'adapter': adapter,
            'engine': engine,
            'ngram_configured': True,
            'ngram_admitted': False,
            'ngram_decision': None,
            'violations': (),
            'ngram_violations': ('temperature_missing',),
            'effective_strategy': 'baseline',
        }
    parsed_temp = parse_finite_float(temperature, field_name='temperature')

    facts: NgramRegimeFacts | None = None
    if isinstance(model_config, dict):
        facts = facts_from_model_config(
            model_config,
            engine=engine,
            workload_regime=workload_regime if workload_regime is not None else 'unknown',
            batch_pool_size=batch_pool_size,
            temperature=parsed_temp,
            num_logprobs=num_logprobs,
            logprobs_requested=logprobs_requested,
            logprobs_mode=resolved_lp_mode,
            beam_search=guards['beam_search'],
            custom_logits_processor=guards['custom_logits_processor'],
            structured_outputs=guards['structured_outputs'],
        )
    return audit_rollout_config(
        adapter,
        target,
        ngram_facts=facts,
        require_hardened=False,
        on_ngram_violation=on_ngram_violation,
    )
