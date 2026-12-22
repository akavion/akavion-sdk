"""Slime (Megatron) worker-side 4-toggle execution schedule.

The worker class is built lazily so this module imports without Slime,
Megatron or torch. Every hook keeps Slime's own normalizers: packed
microbatches never change ``global_batch_sizes`` or the scheduler increment.
"""
from contextlib import ExitStack

from akavion_runtime.status import invalid, require, unsupported

from ._miles_slime_common import (
    check_optimizer_momentum_finite,
    check_params_finite,
    check_zero_grads,
    decode_worker_env,
    digest_and_finite,
    empty_counters,
    install_attr,
    iter_megatron_offloaded_cpu_buffers,
    iter_megatron_trainable_params,
    iter_sub_optimizers,
    local_tensor,
    plan_packed_microbatches,
    plan_unpacked_microbatches,
    sample_is_zero_advantage,
    should_run_probe,
    verify_module,
    worker_gpu_descriptor,
)

ENV_PREFIX = 'AKAVION_SLIME'

# Slime 8ec3d9edd9d19ac08e989770dad502f9e3d4db89.
ACTOR_SHA = '9f0e0cd3119c8354cd76c1972c908143b7f933b2653a1f53a2a898b1f8b13739'
MODEL_SHA = '54c636d4e23dd4f33e9fa957a8c30923789885b1b37121a552f2d79ab4537219'
LOSS_SHA = '3d6a9017788a61086e27dab7b931b18aa9defd30994d4a68d8e700e69092cc0a'
DATA_SHA = '4ad54bbd49045b60006a91807b92539086055785fec4d284c09ef0acaa855cff'

# Per-sample fields consumed by Slime's train/forward batches (model.py get_batch keys).
_SAMPLE_KEYS = (
    'tokens', 'multimodal_train_inputs', 'total_lengths', 'response_lengths', 'loss_masks',
    'log_probs', 'ref_log_probs', 'values', 'advantages', 'returns', 'rollout_log_probs',
    'rollout_topk_token_ids', 'rollout_topk_log_probs',
    'rollout_top_p_token_ids', 'rollout_top_p_token_offsets', 'rollout_top_p_log_probs',
    'teacher_log_probs', 'rollout_mask_sums', 'partition',
)
_ACTOR_CLASS = None


def _mismatch(**kwargs):
    return dict(mismatch_reason='slime_source_mismatch', method_reason='slime_loaded_method_mismatch', **kwargs)


def verify_worker_modules():
    """Verify pinned worker module bytes and live function bodies once before training."""
    try:
        from slime.backends.megatron_utils import actor, data, loss, model
    except ImportError:
        raise unsupported('slime_framework_unavailable') from None
    verify_module(actor, ACTOR_SHA, (
        'MegatronTrainRayActor.train_actor', 'MegatronTrainRayActor.compute_log_prob',
        'MegatronTrainRayActor.train', 'MegatronTrainRayActor._get_rollout_data'), **_mismatch())
    # forward_only carries @torch.no_grad(); its bytes are covered by the module digest.
    verify_module(model, MODEL_SHA, ('train', 'train_one_step'), **_mismatch())
    verify_module(loss, LOSS_SHA, ('compute_advantages_and_returns', 'policy_loss_function', 'loss_function'),
                  **_mismatch())
    verify_module(data, DATA_SHA, ('get_batch', 'DataIterator.get_next', 'get_data_iterator'), **_mismatch())
    require(actor.train is model.train and actor.forward_only is model.forward_only
            and actor.compute_advantages_and_returns is loss.compute_advantages_and_returns
            and actor.DataIterator is data.DataIterator and model.loss_function is loss.loss_function,
            unsupported('slime_loaded_method_mismatch'))
    return actor, model


def admit_worker():
    """Decode the immutable plan and bind this worker to the coordinator's native artifact."""
    from akavion_runtime import native
    from ._profile import check_sources

    plan, expected = decode_worker_env(env_prefix=ENV_PREFIX, reason='slime_schedule_worker')
    check_sources()
    require(native.binding()['artifact_sha256'] == expected, unsupported('slime_schedule_worker_artifact'))
    verify_worker_modules()
    return plan


# ---------------------------------------------------------------------------
# Upstream predicate and fusion eligibility (rescore_fusion)
# ---------------------------------------------------------------------------

def upstream_can_reuse(args, num_microbatches):
    """Exact copy of MegatronTrainRayActor.train_actor's can_reuse_log_probs_in_loss."""
    return (
        len(num_microbatches) == 1
        and args.loss_type == 'policy_loss'
        and args.kl_coef == 0
        and not args.use_rollout_logprobs
        and not args.get_mismatch_metrics
        and not args.use_critic
        and not args.use_opd
        and (not args.use_routing_replay or args.use_rollout_routing_replay)
        and args.advantage_estimator != 'gspo'
    )


def fusion_eligible(args, num_microbatches):
    """Algebraic eligibility: one update per rollout and old log-probs equal to current ones."""
    return (
        len(num_microbatches) == 1
        and args.advantage_estimator == 'grpo'
        and args.loss_type == 'policy_loss'
        and args.kl_coef == 0
        and not args.use_rollout_logprobs
        and not args.get_mismatch_metrics
        and not args.use_critic
        and not args.use_opd
        and (not args.use_routing_replay or args.use_rollout_routing_replay)
    )


# ---------------------------------------------------------------------------
# Rank-collective helpers (every training rank participates, so verdicts agree)
# ---------------------------------------------------------------------------

def _all_ranks(values, op):
    """Reduce small integer vectors over the default training group (MAX or MIN)."""
    values = [int(v) for v in values]
    try:
        import torch
        import torch.distributed as dist
    except ImportError:
        return values
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1:
        return values
    device = torch.device('cuda', torch.cuda.current_device()) if torch.cuda.is_available() else torch.device('cpu')
    tensor = torch.tensor(values, dtype=torch.int64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX if op == 'max' else dist.ReduceOp.MIN)
    return [int(v) for v in tensor.tolist()]


def _all_ok(ok):
    return bool(_all_ranks([1 if ok else 0], 'min')[0])


def _tp_row_owner():
    """Count logical rows once per DP replica (TP/CP ranks hold the same samples)."""
    try:
        from megatron.core import mpu
        return mpu.get_tensor_model_parallel_rank() == 0 and mpu.get_context_parallel_rank() == 0
    except Exception:
        return True


# ---------------------------------------------------------------------------
# Rollout views (never mutate the upstream rollout dict)
# ---------------------------------------------------------------------------

def _sample_count(rollout_data):
    tokens = rollout_data.get('tokens')
    require(isinstance(tokens, list) and tokens, invalid('slime_schedule_geometry'))
    return len(tokens)


def select_view(rollout_data, indices):
    """Return a compact per-sample view re-indexed 0..len(indices)-1."""
    n = _sample_count(rollout_data)
    view = {}
    for key in _SAMPLE_KEYS:
        value = rollout_data.get(key)
        if value is None:
            continue
        require(len(value) == n, invalid('slime_schedule_geometry'))
        if isinstance(value, list):
            view[key] = [value[i] for i in indices]
        else:
            view[key] = value[list(indices)]
    return view


def view_with_zero_pad(rollout_data, source):
    """Append one synthetic copy of ``source`` with an exact-zero advantage.

    Used only for DP-count padding and probes on ranks without a local
    zero-advantage sample, so no active sample is ever counted twice.
    """
    import torch

    n = _sample_count(rollout_data)
    view = dict(rollout_data)
    for key in _SAMPLE_KEYS:
        value = rollout_data.get(key)
        if value is None:
            continue
        require(len(value) == n, invalid('slime_schedule_geometry'))
        if isinstance(value, list):
            view[key] = [*value, value[source]]
        else:
            view[key] = torch.cat([value, value[source:source + 1]])
    advantages = view.get('advantages')
    require(isinstance(advantages, list), invalid('slime_schedule_geometry'))
    advantages[-1] = torch.zeros_like(advantages[-1])
    return view, n


def _momentum_all_zero(optimizer):
    import torch

    for opt in iter_sub_optimizers(optimizer):
        state = getattr(opt, 'state', None)
        if not isinstance(state, dict):
            continue
        for entry in state.values():
            exp_avg = entry.get('exp_avg') if isinstance(entry, dict) else None
            if exp_avg is not None and bool(torch.count_nonzero(local_tensor(exp_avg)).item()):
                return False
    return True


def _weight_decay_zero(optimizer):
    groups = getattr(optimizer, 'param_groups', None) or ()
    return all(float(group.get('weight_decay', 0.0)) == 0.0 for group in groups)


def _finite_outputs(outputs):
    import torch

    for values in outputs.values():
        for value in values if isinstance(values, list) else (values,):
            if hasattr(value, 'numel') and value.numel() and not bool(torch.isfinite(value).all().item()):
                return False
    return True


class _ProbeOptimizer:
    """Delegate a probe's forward/backward bookkeeping but replace the update with a zero-grad check."""

    def __init__(self, optimizer, params, verdict):
        self._optimizer, self._params, self._verdict = optimizer, params, verdict

    def __getattr__(self, name):
        return getattr(self._optimizer, name)

    def step(self):
        self._verdict.append(check_zero_grads(self._params))
        return True, 0.0, 0


class _NoStepScheduler:
    def step(self, increment=None):
        return None


# ---------------------------------------------------------------------------
# One scheduled train_actor call
# ---------------------------------------------------------------------------

class _Step:
    def __init__(self, rollout_id, rollout_data):
        self.rollout_id, self.rollout_data = rollout_id, rollout_data
        self.rf_pending = False
        self.is_zero = None
        self.trained = False


def scheduled_train_actor(actor, upstream, rollout_id, rollout_data, external_data=None):
    """Run Slime's own train_actor with this worker's configured schedule hooks."""
    plan = actor._akavion_plan
    rf, rp, we = (bool(plan.get(k)) for k in ('rescore_fusion', 'zero_advantage_row_packing', 'witness_elision'))
    state = actor._akavion_state
    state['last_step_stationary'] = False
    state['last_rollout_id'] = None
    if not (rf or rp or we):
        result = upstream(rollout_id, rollout_data, external_data=external_data)
        state['last_rollout_id'] = rollout_id
        return result
    require(actor.role == 'actor', unsupported('slime_schedule_worker'))
    for name in ('hidden_dropout', 'attention_dropout'):
        value = getattr(actor.args, name, 0.0)
        require(type(value) is not bool and value in (None, 0, 0.0), unsupported('slime_recipe_unsupported'))
    num_microbatches = rollout_data.get('num_microbatches')
    global_batch_sizes = rollout_data.get('global_batch_sizes')
    require(isinstance(num_microbatches, list) and isinstance(global_batch_sizes, list)
            and len(num_microbatches) == len(global_batch_sizes) == 1, invalid('slime_schedule_geometry'))
    counters = actor._akavion_counters
    step = _Step(rollout_id, rollout_data)
    from slime.backends.megatron_utils import actor as actor_module

    with ExitStack() as stack:
        if rf:
            if upstream_can_reuse(actor.args, num_microbatches):
                # Slime already skips the standalone forward; never claim it as Akavion's saving.
                counters['rescore_forwards_already_absent'] += 1
            else:
                require(fusion_eligible(actor.args, num_microbatches), invalid('slime_schedule_geometry'))
                step.rf_pending = True
                actor._akavion_rf_step = step
                stack.callback(setattr, actor, '_akavion_rf_step', None)
        if rp or we:
            original_cadv = actor_module.compute_advantages_and_returns
            original_train = actor_module.train

            def classified_advantages(args, data):
                original_cadv(args, data)
                require(data is step.rollout_data and step.is_zero is None, invalid('slime_schedule_owner'))
                step.is_zero = sample_is_zero_advantage(
                    data.get('advantages'), data.get('loss_masks'), invalid_reason='slime_nonfinite_advantages')

            def scheduled_train(rid, model, optimizer, scheduler, data_iterator, nmb, gbs):
                require(rid == step.rollout_id and not step.trained, invalid('slime_schedule_owner'))
                step.trained = True
                return _scheduled_update(actor, step, original_train, rid, model, optimizer, scheduler,
                                         data_iterator, nmb, gbs, rp=rp, we=we)

            install_attr(stack, actor_module, 'compute_advantages_and_returns', classified_advantages)
            install_attr(stack, actor_module, 'train', scheduled_train)
        result = upstream(rollout_id, rollout_data, external_data=external_data)
    require(not step.rf_pending, invalid('slime_schedule_unused'))
    require(not (rp or we) or step.trained, invalid('slime_schedule_unused'))
    state['last_rollout_id'] = rollout_id
    return result


def _scheduled_update(actor, step, original_train, rollout_id, model, optimizer, scheduler,
                      data_iterator, num_microbatches, global_batch_sizes, *, rp, we):
    from slime.backends.megatron_utils.data import DataIterator

    args = actor.args
    counters, state = actor._akavion_counters, actor._akavion_state
    is_zero = step.is_zero
    require(isinstance(is_zero, list) and data_iterator and data_iterator[0].rollout_data is step.rollout_data,
            invalid('slime_schedule_owner'))
    rollout_data = step.rollout_data
    original = data_iterator[0].micro_batch_indices
    n = len(is_zero)
    require(len(num_microbatches) == len(global_batch_sizes) == 1 and num_microbatches[0] == len(original)
            and sorted(i for mb in original for i in mb) == list(range(n)), invalid('slime_schedule_geometry'))
    gbs = global_batch_sizes[0]
    if rp:
        dynamic = bool(getattr(args, 'use_dynamic_batch_size', False))
        mbs, zero_rows, active_rows = plan_packed_microbatches(
            is_zero, original, lengths=rollout_data.get('total_lengths'),
            max_tokens=getattr(args, 'max_tokens_per_gpu', None) if dynamic else None,
            micro_batch_size=None if dynamic else args.micro_batch_size)
    else:
        mbs, zero_rows, active_rows = plan_unpacked_microbatches(is_zero, original)
    max_mbs, any_zero = _all_ranks([len(mbs), 1 if zero_rows else 0], 'max')
    owner = _tp_row_owner()
    counters['policy_steps'] += 1
    if owner:
        counters['gradient_rows'] += len(active_rows)
        counters['witness_rows'] += len(zero_rows)
    params = list(iter_megatron_trainable_params(actor))

    if any_zero:
        state['windows_with_zero_rows'] += 1
        if should_run_probe(state['windows_with_zero_rows']):
            _probe(actor, model, optimizer, rollout_id, rollout_data, zero_rows, original, gbs, params, owner)
        if not we:
            ok = True
            if zero_rows:
                from slime.backends.megatron_utils.loss import get_log_probs_and_entropy
                from slime.backends.megatron_utils.model import forward_only

                view = select_view(rollout_data, zero_rows)
                witness_mbs, _, _ = plan_packed_microbatches(
                    [False] * len(zero_rows), [list(range(len(zero_rows)))],
                    lengths=view.get('total_lengths'),
                    max_tokens=getattr(args, 'max_tokens_per_gpu', None)
                    if getattr(args, 'use_dynamic_batch_size', False) else None,
                    micro_batch_size=args.micro_batch_size)
                iterators = [DataIterator(view, witness_mbs) for _ in data_iterator]
                outputs = forward_only(get_log_probs_and_entropy, args, model, iterators, [len(witness_mbs)],
                                       store_prefix='akavion_witness_')
                ok = _finite_outputs(outputs)
                counters['witness_forwards'] += 1
            require(_all_ok(ok), invalid('slime_nonfinite_witness'))
        else:
            ok = check_params_finite(params, megatron_offloaded_buffers=iter_megatron_offloaded_cpu_buffers(actor))
            require(_all_ok(ok), invalid('slime_nonfinite_parameters'))
            if owner:
                counters['elided_witness_rows'] += len(zero_rows)
            counters['witness_metrics_surrogate'] = True

    if max_mbs == 0:
        _all_zero_update(actor, model, optimizer, scheduler, gbs, params)
        counters['all_zero_windows'] += 1
        counters['witness_metrics_surrogate'] = True
        return None

    view = rollout_data
    aligned = [list(mb) for mb in mbs]
    pad_index = zero_rows[0] if zero_rows else None
    while len(aligned) < max_mbs:
        if pad_index is None:
            view, pad_index = view_with_zero_pad(rollout_data, original[0][0])
        aligned.append([pad_index])
        if owner:
            counters['dp_padded_microbatches'] += 1
    iterators = [DataIterator(view, aligned) for _ in data_iterator]
    # Slime's own normalizer and scheduler increment stay global_batch_sizes; only the
    # microbatch partition (and its count, which Megatron and loss_function cancel) changes.
    return original_train(rollout_id, model, optimizer, scheduler, iterators, [len(aligned)],
                          list(global_batch_sizes))


def _probe(actor, model, optimizer, rollout_id, rollout_data, zero_rows, original, gbs, params, owner):
    """Sampled zero-advantage backward: loss must be exactly 0.0 and every gradient exactly zero."""
    from megatron.training.global_vars import get_args
    from slime.backends.megatron_utils import model as model_module
    from slime.backends.megatron_utils.data import DataIterator

    counters = actor._akavion_counters
    if zero_rows:
        view, sample = rollout_data, zero_rows[:max(1, int(actor.args.micro_batch_size))]
    else:
        view, pad = view_with_zero_pad(rollout_data, original[0][0])
        sample = [pad]
    verdict = []
    loss_ok = False
    vpp = len(getattr(actor, 'model', None) or ()) or 1
    try:
        reduced, _ = model_module.train_one_step(
            get_args(), rollout_id, 0, [DataIterator(view, [sample]) for _ in range(vpp)], model,
            _ProbeOptimizer(optimizer, params, verdict), _NoStepScheduler(), 1, gbs, microbatch_pbar=None)
        loss = reduced.get('loss') if isinstance(reduced, dict) else None
        if loss is not None:
            value = float(loss.mean().item() if hasattr(loss, 'mean') else loss)
            loss_ok = value == 0.0
    finally:
        for chunk in model:
            chunk.zero_grad_buffer()
        optimizer.zero_grad()
    ok = loss_ok and verdict == [True]
    if not ok:
        counters['probe_failures'] += 1
    require(_all_ok(ok), invalid('slime_probe_failed'))
    counters['probe_windows'] += 1
    if owner:
        counters['probe_rows'] += len(sample)


def _all_zero_update(actor, model, optimizer, scheduler, gbs, params):
    """Exact zero-gradient optimizer + scheduler step, matching Baseline's all-zero update."""
    ok = (check_params_finite(params, megatron_offloaded_buffers=iter_megatron_offloaded_cpu_buffers(actor))
          and check_optimizer_momentum_finite(optimizer))
    require(_all_ok(ok), invalid('slime_nonfinite_parameters'))
    for chunk in model:
        chunk.zero_grad_buffer()
    optimizer.zero_grad()
    candidate = _weight_decay_zero(optimizer) and _momentum_all_zero(optimizer)
    before = digest_and_finite(params)[1] if candidate else None
    update_successful, _grad_norm, _zeros = optimizer.step()
    require(bool(update_successful), invalid('slime_zero_step_failed'))
    scheduler.step(increment=gbs)
    for chunk in model:
        chunk.zero_grad_buffer()
    optimizer.zero_grad()
    # Slime's train_actor backs up the actor weights unconditionally after train() returns.
    if candidate:
        finite, after = digest_and_finite(params)
        actor._akavion_state['last_step_stationary'] = bool(finite and after == before)


def worker_status(actor, *, check_finite=True, digest=False):
    """Return ``(rank, counters, params_finite, param_digest, gpu_descriptor)`` for this worker."""
    params = list(iter_megatron_trainable_params(actor))
    finite, param_digest = None, None
    if digest:
        finite, param_digest = digest_and_finite(
            params, megatron_offloaded_buffers=iter_megatron_offloaded_cpu_buffers(actor))
    elif check_finite:
        finite = check_params_finite(params, megatron_offloaded_buffers=iter_megatron_offloaded_cpu_buffers(actor))
    return (int(getattr(actor, '_rank', -1)), dict(actor._akavion_counters), finite, param_digest,
            worker_gpu_descriptor())


def build_slime_actor_class():
    """Build (once) the MegatronTrainRayActor subclass carrying the configured schedule."""
    global _ACTOR_CLASS
    if _ACTOR_CLASS is not None:
        return _ACTOR_CLASS
    try:
        from slime.backends.megatron_utils.actor import MegatronTrainRayActor
    except ImportError:
        raise unsupported('slime_framework_unavailable') from None

    class AkavionSlimeTrainRayActor(MegatronTrainRayActor):
        def init(self, args, role, with_ref=False, with_opd_teacher=False):
            self._akavion_plan = admit_worker()
            self._akavion_counters = empty_counters()
            self._akavion_state = dict(windows_with_zero_rows=0, last_step_stationary=False, last_rollout_id=None)
            self._akavion_rf_step = None
            return super().init(args, role, with_ref, with_opd_teacher)

        def compute_log_prob(self, data_iterator, num_microbatches, store_prefix='', use_rollout_top_p_replay=True):
            step = getattr(self, '_akavion_rf_step', None)
            if step is not None and store_prefix == '' and step.rf_pending:
                # The training forward computes current log-probs; policy_loss_function then uses
                # their detached values as the old-log-prob operand (no 'log_probs' key present).
                step.rf_pending = False
                self._akavion_counters['rescore_forwards_elided'] += 1
                return {}
            return super().compute_log_prob(data_iterator, num_microbatches, store_prefix=store_prefix,
                                            use_rollout_top_p_replay=use_rollout_top_p_replay)

        def train_actor(self, rollout_id, rollout_data, external_data=None):
            return scheduled_train_actor(self, super().train_actor, rollout_id, rollout_data, external_data)

        def akavion_schedule_status(self, check_finite=True, digest=False):
            return worker_status(self, check_finite=check_finite, digest=digest)

        def akavion_sync_status(self):
            state = self._akavion_state
            return (int(getattr(self, '_rank', -1)), state.get('last_rollout_id'),
                    bool(state.get('last_step_stationary')))

    # Ray/cloudpickle transports this importable identity. Compiled local method
    # closures are never serialized as plaintext or reconstructed bytecode.
    AkavionSlimeTrainRayActor.__module__ = __name__
    AkavionSlimeTrainRayActor.__qualname__ = 'AkavionSlimeTrainRayActor'
    for method_name, method in vars(AkavionSlimeTrainRayActor).items():
        if callable(method) and getattr(method, '__module__', None) == __name__:
            alias = '_AkavionSlimeTrainRayActor_' + method_name
            method.__qualname__ = alias
            globals()[alias] = method
    globals()['AkavionSlimeTrainRayActor'] = AkavionSlimeTrainRayActor
    _ACTOR_CLASS = AkavionSlimeTrainRayActor
    return AkavionSlimeTrainRayActor


def worker_env(plan, artifact_sha256):
    from ._miles_slime_common import encode_worker_env
    return encode_worker_env(plan, artifact_sha256, env_prefix=ENV_PREFIX)



def __getattr__(name):
    if name == 'AkavionSlimeTrainRayActor' or name.startswith('_AkavionSlimeTrainRayActor_'):
        build_slime_actor_class()
        if name in globals():
            return globals()[name]
    raise AttributeError(name)
