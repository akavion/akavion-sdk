"""Miles 4-toggle execution schedule workers for synchronous Megatron and FSDP GRPO.

``akavion.miles`` routes the actor ``TrainerSpec.worker_class`` to one of the two
classes below and passes the immutable plan through ``AKAVION_MILES_PLAN`` and
``AKAVION_MILES_ARTIFACT_SHA256``. Importing this module never imports Miles:
``AkavionMilesMegatronActor`` and ``AkavionMilesFSDPActor`` are built on first
attribute access inside a worker process (PEP 562), so Miles' ``load_function``
and Ray's by-reference pickling resolve the same cached class object.

Transformations (all admitted per step on a single optimizer step per rollout):

* ``rescore_fusion`` (E): the standalone actor old-log-prob forward is omitted
  and Miles' own ``skip_actor_forward_only`` loss path uses the detached
  training log-probs as the old-policy operand.
* ``zero_advantage_row_packing`` / ``witness_elision`` (E): samples whose
  advantages are identically zero (after Miles' own advantage computation and
  any whitening) contribute an identically zero loss term. They are removed
  from the gradient microbatches while the full-batch loss normaliser
  (``num_rollouts`` for Megatron, ``num_step_tokens``/global batch for FSDP) is
  computed and locked from the original batch first.
* ``fast_weight_sync``: workers track whether their trainable parameters may
  differ from the last published weights; the coordinator elides a broadcast
  only when every worker reports a verified bitwise-stationary state.
"""
from contextlib import ExitStack
from functools import partial
import math
import sys

from akavion_runtime.status import Refusal, invalid, require, unsupported

from ._miles_slime_common import (
    as_bool,
    align_microbatch_counts_dp,
    check_optimizer_momentum_finite,
    check_params_finite,
    check_zero_grads,
    decode_worker_env,
    digest_and_finite,
    empty_counters,
    install_attr,
    iter_fsdp_trainable_params,
    iter_megatron_offloaded_cpu_buffers,
    iter_megatron_trainable_params,
    plan_packed_microbatches,
    plan_unpacked_microbatches,
    sample_is_zero_advantage,
    should_run_probe,
    verify_module,
    worker_gpu_descriptor,
)

SOURCE_COMMIT = 'eeff042b41e91243a815320e44dc720f1c844587'
ENV_PREFIX = 'AKAVION_MILES'
WORKER_CLASS_PATHS = {
    'megatron': 'akavion._miles_schedule.AkavionMilesMegatronActor',
    'fsdp': 'akavion._miles_schedule.AkavionMilesFSDPActor',
}
UPSTREAM_ACTOR_PATHS = {
    'megatron': 'miles.backends.megatron_utils.actor.MegatronTrainRayActor',
    'fsdp': 'miles.backends.fsdp_utils.actor.FSDPTrainRayActor',
}

# Miles eeff042b41e91243a815320e44dc720f1c844587.
WORKER_DIGESTS = {
    'miles.ray.train_actor': 'd114540d8bbeb630d8654ce8c1a5f3ced196d1cb66073b4d4e908e27126bf809',
    'miles.backends.training_utils.loss.objective':
        'e573f7eeb14ac9fc7cc0f150332a0ae3f9ee272d5dbc4205853d9530eca0818e',
    'miles.backends.training_utils.loss.hub.losses':
        'aa683dd7dcb72e1aa8a3581468bee6dca882ab50efdb9db46595e70b2f14c58f',
    'miles.backends.training_utils.data.rollout':
        '886f289015520b757544c5a89d7e1d1af71c93abfbf12a32982a3ececeb54e31',
    'miles.backends.megatron_utils.actor': '15facd90151cc6c58decaf8e6a3bdd02947484f93487390edb8c19c1062fa79a',
    'miles.backends.megatron_utils.model': '61f5e75a33b10306e4cccc99b83a6c0775624147c95397dc9e59b04a8928b9fb',
    'miles.backends.fsdp_utils.actor': 'd2c6f0d71975be67ea585ebfc26f581d57f9d93f7c2e2cf501e495e470b8db52',
    'miles.backends.training_utils.torch_native.actor':
        '25a1159eb9c32e6ff9f6a764d2e8bfa9bd703323a23a56d44f5bfbfea4de1aeb',
    'miles.backends.training_utils.torch_native.step_runner':
        '42b002937d417389163260c28697843c6f439f972255b1c25e44323bc9871b37',
}
_SHARED_METHODS = {
    'miles.ray.train_actor': (),
    'miles.backends.training_utils.loss.objective': (
        'compute_advantages_and_returns', 'loss_function', 'count_loss_tokens'),
    'miles.backends.training_utils.loss.hub.losses': ('policy_loss_function', 'get_loss_function'),
    'miles.backends.training_utils.data.rollout': (
        'DataIterator.get_next', 'DataIterator.microbatch_indices', 'DataIterator._rows_at',
        'DataIterator.reset', 'get_data_iterator', 'get_num_rollouts'),
}
_BACKEND_METHODS = {
    'megatron': {
        'miles.backends.megatron_utils.actor': (
            'MegatronTrainRayActor.train', 'MegatronTrainRayActor._train_actor',
            'MegatronTrainRayActor._compute_log_prob', 'MegatronTrainRayActor.update_weights'),
        'miles.backends.megatron_utils.model': (
            'train', 'train_one_step', 'run_forward_backward_pass', 'setup_train_iteration_config',
            '_zero_grads', 'should_disable_forward_pre_hook', 'forward_only'),
    },
    'fsdp': {
        'miles.backends.fsdp_utils.actor': (
            'FSDPTrainRayActor._apply_step', 'FSDPTrainRayActor._zero_grad', 'FSDPTrainRayActor._step_runner'),
        'miles.backends.training_utils.torch_native.actor': (
            'TorchNativeTrainRayActor.train', 'TorchNativeTrainRayActor._train_core',
            'TorchNativeTrainRayActor._score_rollout', 'TorchNativeTrainRayActor._log_probs',
            'TorchNativeTrainRayActor._optimizer_steps', 'TorchNativeTrainRayActor._forward_backward_steps',
            'TorchNativeTrainRayActor._fetch_batches', 'TorchNativeTrainRayActor.update_weights',
            '_count_step_loss_tokens', '_step_loss'),
        'miles.backends.training_utils.torch_native.step_runner': (
            'LinearStepRunner.forward_backward_step', 'LinearStepRunner.forward_only_step',
            'LinearStepRunner.zero_grad', 'LinearStepRunner.apply_step'),
    },
}
WORKER_REFUSALS = frozenset({
    'miles_schedule_worker',
    'miles_schedule_worker_artifact',
    'miles_source_mismatch',
    'miles_loaded_method_mismatch',
    'miles_recipe_unsupported',
    'miles_actor_topology',
    'miles_kl_or_entropy_blocks_elision',
    'runtime_source_changed',
})
# Keys of a Miles rollout dict that are per-step (not per-sample) even when the
# lengths coincide; they are never row-selected.
_NON_SAMPLE_KEYS = frozenset({'num_rollouts', 'num_microbatches', 'micro_batch_indices', 'dynamic_global_batch_size'})
_PROBE_ROW_LIMIT = 8
_WITNESS_PREFIX = 'akavion_witness_'
_MAX_UNWRAP = 4


# ---------------------------------------------------------------------------
# Admission
# ---------------------------------------------------------------------------

def live_function(module, name):
    """Return the innermost live function named ``name`` (unwrapping functools.wraps chains)."""
    parts = name.split('.')
    owner = module
    for part in parts[:-1]:
        owner = getattr(owner, part, None)
    if isinstance(owner, type):
        raw = vars(owner).get(parts[-1])
    else:
        raw = getattr(owner, parts[-1], None)
    if isinstance(raw, (classmethod, staticmethod)):
        raw = raw.__func__
    depth = 0
    while hasattr(raw, '__wrapped__'):
        depth += 1
        require(depth <= _MAX_UNWRAP, unsupported('miles_loaded_method_mismatch'))
        raw = raw.__wrapped__
    return raw


def verify_miles_module(module, expected_digest, methods=()):
    """Verify installed bytes and the named live bodies of one Miles module once."""
    verify_module(
        module, expected_digest, methods,
        mismatch_reason='miles_source_mismatch', method_reason='miles_loaded_method_mismatch',
        function_overrides={name: live_function(module, name) for name in methods},
    )


def admit_worker_modules(backend):
    """Import and verify the pinned worker-side Miles modules for ``backend`` once."""
    import importlib

    require(backend in _BACKEND_METHODS, unsupported('miles_schedule_worker'))
    tables = {**_SHARED_METHODS, **_BACKEND_METHODS[backend]}
    try:
        modules = {name: importlib.import_module(name) for name in tables}
    except ImportError:
        raise unsupported('miles_schedule_worker') from None
    for name, methods in tables.items():
        verify_miles_module(modules[name], WORKER_DIGESTS[name], methods)
    objective = modules['miles.backends.training_utils.loss.objective']
    rollout = modules['miles.backends.training_utils.data.rollout']
    # The names the schedule rebinds or calls must be the verified functions.
    if backend == 'megatron':
        actor = modules['miles.backends.megatron_utils.actor']
        model = modules['miles.backends.megatron_utils.model']
        aliases = ((actor.train, model.train), (actor.compute_advantages_and_returns,
                                                objective.compute_advantages_and_returns),
                   (actor.get_data_iterator, rollout.get_data_iterator),
                   (model.loss_function, objective.loss_function), (model.DataIterator, rollout.DataIterator))
    else:
        native_actor = modules['miles.backends.training_utils.torch_native.actor']
        aliases = ((native_actor.compute_advantages_and_returns, objective.compute_advantages_and_returns),
                   (native_actor.get_data_iterator, rollout.get_data_iterator),
                   (native_actor.loss_function, objective.loss_function))
    require(all(left is right for left, right in aliases), unsupported('miles_loaded_method_mismatch'))
    return modules


def admit_worker_args(args, role, plan, backend):
    """Admit the worker's realized TrainerConfig for the configured toggles once."""
    rf = bool(plan.get('rescore_fusion'))
    rp = bool(plan.get('zero_advantage_row_packing'))
    we = bool(plan.get('witness_elision'))
    try:
        b = args.backend
        require(role == 'actor' and args.train_backend == backend and not args.use_critic
                and args.advantage_estimator == 'grpo' and args.loss_type == 'policy_loss'
                and args.compute_advantages_and_returns and not args.indep_dp
                and not args.debug_rollout_only and not args.debug_train_only
                and not args.use_opd and not (args.lora_rank or 0),
                unsupported('miles_schedule_worker'))
        if backend == 'megatron':
            require(getattr(b, 'pipeline_model_parallel_size', 1) == 1
                    and getattr(b, 'context_parallel_size', 1) == 1
                    and getattr(b, 'expert_model_parallel_size', 1) == 1
                    and getattr(b, 'virtual_pipeline_model_parallel_size', None) in (None, 1),
                    unsupported('miles_actor_topology'))
        if rf or rp or we:
            if backend == 'megatron':
                missing = object()
                for name in ('hidden_dropout', 'attention_dropout'):
                    value = getattr(b, name, missing)
                    require(value is not missing and type(value) is not bool and value in (None, 0, 0.0),
                            unsupported('miles_recipe_unsupported'))
        if rf:
            require(args.kl_coef == 0 and not args.use_rollout_logprobs and not args.get_mismatch_metrics
                    and not args.keep_old_actor and not args.use_tis
                    and not (args.use_routing_replay and not args.use_rollout_routing_replay)
                    and not args.use_rollout_entropy and not args.true_on_policy_mode,
                    unsupported('miles_recipe_unsupported'))
        if rp or we:
            require(not args.use_kl_loss and args.kl_coef == 0 and args.entropy_coef == 0,
                    unsupported('miles_kl_or_entropy_blocks_elision'))
            require(not args.use_tis and not args.use_opsm and not args.enable_mtp_training
                    and getattr(args, 'custom_tis_function_path', None) is None
                    and args.custom_pg_loss_reducer_function_path is None
                    and not args.use_sampling_support_replay and not args.use_dynamic_global_batch_size
                    and not args.enable_witness and not args.enable_sample_ownership_checker
                    and not args.debug_disable_optimizer and not args.reset_optimizer_states,
                    unsupported('miles_recipe_unsupported'))
            if backend == 'megatron':
                from miles.backends.megatron_utils.optimizer_utils import is_chunked_optimizer_state_offload_enabled
                # Megatron's finalize_model_grads divides per-token losses by the
                # microbatch token sum, which packing would shrink: refuse it.
                require(not getattr(b, 'calculate_per_token_loss', False)
                        and not (getattr(b, 'use_distributed_optimizer', False)
                                 and getattr(b, 'overlap_param_gather', False))
                        and args.qkv_format == 'thd'
                        and args.custom_megatron_before_train_step_hook_path is None
                        and not is_chunked_optimizer_state_offload_enabled(args),
                        unsupported('miles_recipe_unsupported'))
    except AttributeError:
        raise unsupported('miles_recipe_unsupported') from None


# ---------------------------------------------------------------------------
# Row views over a Miles rollout dict
# ---------------------------------------------------------------------------

class _RowView:
    """Shallow per-sample view of a rollout dict with optional synthetic zero-advantage rows.

    The synthetic row is a copy of an existing sample whose advantages are
    replaced by exact zeros; it is used only to keep collective microbatch
    counts aligned on a rank without natural zero-advantage rows, and it
    contributes an identically zero loss term. The customer's rollout dict is
    never mutated.
    """

    def __init__(self, rollout_data):
        self.source = rollout_data
        lengths = rollout_data.get('total_lengths')
        require(isinstance(lengths, (list, tuple)) and len(lengths) > 0, invalid('miles_schedule_geometry'))
        self.size = len(lengths)
        self.data = dict(rollout_data)
        self._sample_keys = [
            key for key, value in rollout_data.items()
            if key not in _NON_SAMPLE_KEYS and isinstance(value, (list, tuple)) and len(value) == self.size
        ]
        self._tensor_sample_keys = [
            key for key, value in rollout_data.items()
            if key not in _NON_SAMPLE_KEYS
            and not isinstance(value, (list, tuple))
            and hasattr(value, 'shape')
            and len(value.shape) >= 1
            and int(value.shape[0]) == self.size
        ]
        for key in self._sample_keys:
            self.data[key] = list(rollout_data[key])
        self._synthetic = None

    def synthetic_zero(self):
        if self._synthetic is None:
            import torch

            index = len(self.data['total_lengths'])
            for key in self._sample_keys:
                value = self.data[key][0]
                if key == 'advantages':
                    value = torch.zeros_like(value)
                self.data[key].append(value)
            for key in self._tensor_sample_keys:
                value = self.data[key]
                self.data[key] = torch.cat([value, value[:1]], dim=0)
            self._synthetic = index
        return self._synthetic

    def compact(self, rows):
        """Return a rollout dict containing only ``rows`` (re-indexed from zero)."""
        out = dict(self.data)
        for key in self._sample_keys:
            values = self.data[key]
            out[key] = [values[i] for i in rows]
        if self._tensor_sample_keys:
            import torch

            for key in self._tensor_sample_keys:
                values = self.data[key]
                dev = getattr(values, 'device', None)
                idx = torch.tensor(list(rows), dtype=torch.long, device=dev) if dev is not None else list(rows)
                out[key] = values[idx]
        return out


def _chunk_rows(rows, lengths, *, micro_batch_size, max_tokens):
    """Split ``rows`` into microbatches bounded like the original schedule."""
    if max_tokens is not None and max_tokens > 0:
        out, current, tokens = [], [], 0
        for idx in rows:
            seq = int(lengths[idx])
            if current and tokens + seq > max_tokens:
                out.append(current)
                current, tokens = [], 0
            current.append(idx)
            tokens += seq
        if current:
            out.append(current)
        return out
    cap = micro_batch_size if type(micro_batch_size) is int and micro_batch_size > 0 else 1
    return [rows[i:i + cap] for i in range(0, len(rows), cap)]


def _gloo_group_or_default():
    try:
        from miles.utils.distributed_utils import get_gloo_group
        return get_gloo_group(), True
    except Exception:
        return None, False


def _world_reduce_bool(flag, *, op_name):
    """Reduce a boolean verdict across all ranks, preferring Miles' Gloo group."""
    try:
        import torch
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            group, is_gloo = _gloo_group_or_default()
            device = torch.device('cpu') if is_gloo else (
                torch.cuda.current_device() if torch.cuda.is_available() else torch.device('cpu')
            )
            value = torch.tensor([1 if flag else 0], dtype=torch.int64, device=device)
            op = dist.ReduceOp.MAX if op_name == 'max' else dist.ReduceOp.MIN
            if group is not None:
                dist.all_reduce(value, op=op, group=group)
            else:
                dist.all_reduce(value, op=op)
            return bool(int(value.item()))
    except (ImportError, AttributeError):
        pass
    return bool(flag)


def _world_any(flag):
    """True when ``flag`` holds on any rank."""
    return _world_reduce_bool(flag, op_name='max')


def _world_all(flag):
    """True only when ``flag`` holds on every rank (prevents single-rank NCCL hangs)."""
    return _world_reduce_bool(flag, op_name='min')


def _loss_from_logs(logs):
    """Sum the reported per-microbatch ``loss`` metric from Miles loss log dicts."""
    total = 0.0
    found = False
    for log in logs or ():
        if not isinstance(log, dict) or 'keys' not in log or 'values' not in log:
            continue
        keys = list(log['keys'])
        if 'loss' not in keys:
            continue
        values = log['values']
        raw = values[1 + keys.index('loss')]
        total += float(raw.item() if hasattr(raw, 'item') else raw)
        found = True
    return total if found else None


def _require_finite_outputs(outputs, reason):
    import torch

    require(isinstance(outputs, list) and outputs, invalid(reason))
    for value in outputs:
        if value is None:
            continue
        if hasattr(value, 'numel'):
            if value.numel():
                require(as_bool(torch.isfinite(value).all()), invalid(reason))
        else:
            require(all(isinstance(v, (int, float)) and math.isfinite(v) for v in value), invalid(reason))


# ---------------------------------------------------------------------------
# Worker mixins
# ---------------------------------------------------------------------------

class _WorkerState:
    def __init__(self):
        self.plan = None
        self.refusal = 'miles_schedule_worker'
        self.artifact = None
        self.counters = empty_counters()
        self.poisoned = False
        self.steps = 0
        self.windows_with_zero_rows = 0
        self.dirty = True
        self.initial_matches = False
        self.rank = None
        self.world = None
        self.step = None
        self.modules = {}

    def toggles(self):
        plan = self.plan or {}
        return (bool(plan.get('rescore_fusion')), bool(plan.get('zero_advantage_row_packing')),
                bool(plan.get('witness_elision')), bool(plan.get('fast_weight_sync')))


class _StepState:
    def __init__(self, rollout_id):
        self.rollout_id = rollout_id
        self.rescore = None
        self.actor_rescore_calls = 0
        self.packed_runs = 0
        self.stationary = False


class _ScheduleMixin:
    """Backend-neutral schedule bookkeeping; backends implement the tensor paths."""

    _akavion_backend = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._akavion = _WorkerState()

    # --- lifecycle -------------------------------------------------------

    def init(self, args, role, **kwargs):
        st = self._akavion
        try:
            st.plan, expected = decode_worker_env(env_prefix=ENV_PREFIX, reason='miles_schedule_worker')
            from akavion_runtime import native
            from ._profile import check_sources

            check_sources()
            st.artifact = native.binding()['artifact_sha256']
            require(st.artifact == expected, unsupported('miles_schedule_worker_artifact'))
            st.modules = admit_worker_modules(self._akavion_backend)
            admit_worker_args(args, role, st.plan, self._akavion_backend)
            st.refusal = None
        except Refusal as error:
            st.refusal = error.reason if error.reason in WORKER_REFUSALS else 'miles_schedule_worker'
        except Exception:
            st.refusal = 'miles_schedule_worker'
        result = super().init(args, role, **kwargs)
        if st.refusal is None:
            import torch.distributed as dist

            st.rank, st.world = dist.get_rank(), dist.get_world_size()
            st.initial_matches = self._akavion_initial_matches(result)
            st.dirty = not st.initial_matches
        return result

    def _akavion_initial_matches(self, start_rollout_id):
        return False

    def train(self, rollout_id, rollout_data_ref, witness_info=None, attempt=0, external_data=None):
        st = self._akavion
        require(st.refusal is None, unsupported(st.refusal or 'miles_schedule_worker'))
        require(not st.poisoned, invalid('miles_schedule_poisoned'))
        require(type(rollout_id) is int and rollout_id == st.steps and external_data is None
                and getattr(self, 'role', None) == 'actor', invalid('miles_schedule_step_order'))
        rf, rp, we, fws = st.toggles()
        st.step = step = _StepState(rollout_id)
        try:
            with ExitStack() as stack:
                if rf:
                    self._akavion_install_rescore(stack, step)
                if rp or we:
                    self._akavion_install_packing(stack, step)
                result = super().train(rollout_id, rollout_data_ref, witness_info=witness_info,
                                       attempt=attempt, external_data=external_data)
            require(str(getattr(result, 'outcome', '')) == 'normal', invalid('miles_train_step_outcome'))
            if rf:
                require(step.actor_rescore_calls == 0 and step.rescore in ('elided', 'already_absent'),
                        invalid('miles_schedule_unused'))
                key = 'rescore_forwards_elided' if step.rescore == 'elided' else 'rescore_forwards_already_absent'
                st.counters[key] += 1
            if rp or we:
                require(step.packed_runs == 1, invalid('miles_schedule_unused'))
                st.counters['policy_steps'] += 1
            if fws:
                st.dirty = st.dirty or not step.stationary
            st.steps += 1
            return result
        except BaseException:
            st.poisoned = True
            raise
        finally:
            st.step = None

    def update_weights(self, info, debug_weight_update_id, rollout_id):
        st = self._akavion
        require(st.refusal is None and not st.poisoned, invalid('miles_schedule_poisoned'))
        result = super().update_weights(info, debug_weight_update_id, rollout_id)
        if not getattr(result, 'failed_cell_ids', ()):
            st.dirty = False
        return result

    # --- coordinator queries ----------------------------------------------

    def akavion_worker_facts(self, *, version=False):
        st = self._akavion
        return dict(
            rank=st.rank, world=st.world, backend=self._akavion_backend, refusal=st.refusal,
            artifact_sha256=st.artifact, poisoned=st.poisoned, steps=st.steps, dirty=bool(st.dirty),
            initial_matches=bool(st.initial_matches),
            weight_version=self._akavion_weight_version() if version and st.refusal is None else None,
        )

    def akavion_schedule_status(self, *, finite=False, digest=False):
        st = self._akavion
        params_finite = param_digest = None
        if st.refusal is None and (finite or digest):
            if digest:
                params_finite, param_digest = self._akavion_digest()
            else:
                params_finite = self._akavion_params_finite()
        return (st.rank, dict(st.counters), params_finite, param_digest, worker_gpu_descriptor())

    # --- rescore fusion ---------------------------------------------------

    def _akavion_install_rescore(self, stack, step):
        if self.args.skip_actor_forward_only:
            # Miles already omits the standalone forward: never double-claim it.
            step.rescore = 'already_absent'
        else:
            fused = self.args.model_copy(update={'skip_actor_forward_only': True})
            install_attr(stack, self, 'args', fused)
            step.rescore = 'elided'
        self._akavion_count_actor_rescoring(stack, step)

    # --- zero-advantage packing / witness elision ---------------------------

    def _akavion_plan(self, view, orig_mbs, *, lengths, micro_batch_size, max_tokens):
        """Partition this rank's rows and align the microbatch count across all ranks."""
        st = self._akavion
        rp = bool(st.plan.get('zero_advantage_row_packing'))
        ordered = sorted(idx for mb in orig_mbs for idx in mb)
        require(ordered == list(range(view.size)), invalid('miles_schedule_geometry'))
        advantages = view.source.get('advantages')
        loss_masks = view.source.get('loss_masks')
        require(isinstance(advantages, (list, tuple)) and isinstance(loss_masks, (list, tuple)),
                invalid('miles_nonfinite_advantages'))
        is_zero = sample_is_zero_advantage(list(advantages), list(loss_masks),
                                           invalid_reason='miles_nonfinite_advantages')
        if rp:
            mbs, zero, active = plan_packed_microbatches(
                is_zero, orig_mbs, lengths=lengths, max_tokens=max_tokens, micro_batch_size=micro_batch_size)
        else:
            mbs, zero, active = plan_unpacked_microbatches(is_zero, orig_mbs)
        fallback = zero[0] if zero else view.synthetic_zero()
        aligned, all_zero, padded = align_microbatch_counts_dp(mbs, [fallback], dp_group=None)
        return dict(mbs=aligned, zero=zero, active=active, all_zero=all_zero, padded=padded,
                    any_zero=_world_any(bool(zero)))

    def _akavion_zero_windows(self, view, plan, rollout_id, probe, witness, *, micro_batch_size=None, max_tokens=None):
        """Probe and witness handling shared by both backends."""
        st = self._akavion
        we = bool(st.plan.get('witness_elision'))
        counters = st.counters
        zero = plan['zero']
        if not plan['any_zero']:
            return
        st.windows_with_zero_rows += 1
        if should_run_probe(st.windows_with_zero_rows):
            if zero:
                probe_chunks = _chunk_rows(
                    zero[:_PROBE_ROW_LIMIT], view.source['total_lengths'],
                    micro_batch_size=micro_batch_size, max_tokens=max_tokens)
                rows = probe_chunks[0] if probe_chunks else [zero[0]]
            else:
                rows = [view.synthetic_zero()]
            try:
                probe(view, rows)
            except BaseException:
                counters['probe_failures'] += 1
                raise
            counters['probe_windows'] += 1
            counters['probe_rows'] += len(rows)
        counters['witness_rows'] += len(zero)
        if we:
            require(_world_all(self._akavion_params_finite()), invalid('miles_nonfinite_parameters'))
            counters['elided_witness_rows'] += len(zero)
            counters['witness_metrics_surrogate'] = True
        else:
            witness(view, zero if zero else [view.synthetic_zero()], rollout_id)
            counters['witness_forwards'] += 1

    def _akavion_all_zero_prelude(self):
        st = self._akavion
        local_ok = self._akavion_params_finite() and check_optimizer_momentum_finite(self._akavion_optimizer())
        before = None
        if st.plan.get('fast_weight_sync'):
            finite, before = self._akavion_digest()
            local_ok = local_ok and finite
        require(_world_all(local_ok), invalid('miles_nonfinite_parameters'))
        return before

    def _akavion_all_zero_epilogue(self, step, before):
        st = self._akavion
        st.counters['all_zero_windows'] += 1
        st.counters['witness_metrics_surrogate'] = True
        if before is not None:
            finite, after = self._akavion_digest()
            require(_world_all(finite), invalid('miles_nonfinite_parameters'))
            step.stationary = after == before

    def _akavion_probe_check(self, loss, params):
        ok = loss is not None and math.isfinite(loss) and abs(loss) == 0.0 and check_zero_grads(params)
        require(_world_all(ok), invalid('miles_probe_failed'))


class _MegatronSchedule(_ScheduleMixin):
    _akavion_backend = 'megatron'

    def _akavion_params(self):
        return iter_megatron_trainable_params(self)

    def _akavion_optimizer(self):
        return getattr(self, 'optimizer', None)

    def _akavion_params_finite(self):
        return check_params_finite(self._akavion_params(),
                                   megatron_offloaded_buffers=iter_megatron_offloaded_cpu_buffers(self))

    def _akavion_digest(self):
        return digest_and_finite(self._akavion_params(),
                                 megatron_offloaded_buffers=iter_megatron_offloaded_cpu_buffers(self))

    def _akavion_weight_version(self):
        return self._get_actor_weight_version()

    def _akavion_count_actor_rescoring(self, stack, step):
        original = self._compute_log_prob

        def counted(data_iterator, num_microbatches, rollout_id, store_prefix=''):
            if store_prefix == '':
                step.actor_rescore_calls += 1
            return original(data_iterator, num_microbatches, rollout_id=rollout_id, store_prefix=store_prefix)

        install_attr(stack, self, '_compute_log_prob', counted)

    def _akavion_install_packing(self, stack, step):
        actor_module = sys.modules['miles.backends.megatron_utils.actor']
        original = actor_module.train
        install_attr(stack, actor_module, 'train', partial(self._akavion_packed_train, original, step))

    def _akavion_packed_train(self, original, step, args, rollout_id, model, optimizer, opt_param_scheduler,
                              data_iterator, num_microbatches, num_rollouts, witness_info=None, attempt=0):
        from miles.backends.training_utils.data.rollout import DataIterator

        st = self._akavion
        require(step.packed_runs == 0 and step.rollout_id == rollout_id, invalid('miles_schedule_step_order'))
        require(len(data_iterator) == 1 and len(num_microbatches) == 1 and len(num_rollouts) == 1,
                invalid('miles_schedule_single_step'))
        # E-class invariant: num_rollouts is the original full-batch normaliser and is
        # forwarded unchanged; packing never recomputes it from the packed subset.
        locked_num_rollouts = list(num_rollouts)
        it = data_iterator[0]
        view = _RowView(it.rollout_data)
        orig_mbs = it.microbatch_indices(num_microbatches[0])
        dynamic = bool(args.use_dynamic_batch_size)
        plan = self._akavion_plan(
            view, orig_mbs, lengths=view.source['total_lengths'],
            micro_batch_size=args.backend.micro_batch_size,
            max_tokens=args.max_tokens_per_gpu if dynamic else None)

        def probe(view_, rows):
            model_module = sys.modules['miles.backends.megatron_utils.model']
            for chunk in model:
                chunk.train()
            model_module.setup_train_iteration_config(args, model, optimizer, False)
            model_module._zero_grads(model, optimizer, False)
            try:
                dumper = model_module.DumperMegatronUtil(args, model, model_module.DumperPhase.FWD_BWD,
                                                         rollout_id=rollout_id)
                logs = model_module.run_forward_backward_pass(
                    args, dumper, [DataIterator(view_.data, micro_batch_indices=[list(rows)])],
                    model, 1, locked_num_rollouts[0])
                self._akavion_probe_check(_loss_from_logs(logs), self._akavion_params())
            finally:
                model_module._zero_grads(model, optimizer, False)

        def witness(view_, rows, rid):
            compact = view_.compact(rows)
            chunks = _chunk_rows(list(range(len(rows))), compact['total_lengths'],
                                 micro_batch_size=args.backend.micro_batch_size,
                                 max_tokens=args.max_tokens_per_gpu if dynamic else None)
            chunks, _, _ = align_microbatch_counts_dp(chunks, [0], dp_group=None)
            out = self._compute_log_prob([DataIterator(compact, micro_batch_indices=chunks)], [len(chunks)],
                                         rollout_id=rid, store_prefix=_WITNESS_PREFIX)
            _require_finite_outputs(out.get(f'{_WITNESS_PREFIX}log_probs'), 'miles_nonfinite_witness_logprobs')

        self._akavion_zero_windows(
            view, plan, rollout_id, probe, witness,
            micro_batch_size=args.backend.micro_batch_size,
            max_tokens=args.max_tokens_per_gpu if dynamic else None)
        st.counters['gradient_rows'] += len(plan['active'])
        st.counters['dp_padded_microbatches'] += plan['padded']
        if plan['all_zero']:
            # Every rank holds only zero-advantage rows. One exact-zero microbatch runs
            # through Miles' own train(): the optimizer step, weight-version bump and
            # scheduler increment (num_rollouts) are identical to Baseline, without
            # replicating Megatron's DDP/param-sync internals.
            before = self._akavion_all_zero_prelude()
            mbs = [[plan['zero'][0]]]
            result = original(args, rollout_id, model, optimizer, opt_param_scheduler,
                              [DataIterator(view.data, micro_batch_indices=mbs)], [1], locked_num_rollouts,
                              witness_info=witness_info, attempt=attempt)
            self._akavion_all_zero_epilogue(step, before)
        else:
            mbs = plan['mbs']
            result = original(args, rollout_id, model, optimizer, opt_param_scheduler,
                              [DataIterator(view.data, micro_batch_indices=mbs)], [len(mbs)], locked_num_rollouts,
                              witness_info=witness_info, attempt=attempt)
        step.packed_runs += 1
        return result


class _FSDPSchedule(_ScheduleMixin):
    _akavion_backend = 'fsdp'

    def _akavion_params(self):
        return iter_fsdp_trainable_params(self)

    def _akavion_optimizer(self):
        return getattr(self, 'optimizer', None)

    def _akavion_params_finite(self):
        return check_params_finite(self._akavion_params())

    def _akavion_digest(self):
        return digest_and_finite(self._akavion_params())

    def _akavion_weight_version(self):
        return self._published_weight_version

    def _akavion_initial_matches(self, start_rollout_id):
        # Miles rejects SGLang's initial "default" weight version in
        # assert_samples_weight_version_sane, so step-0 sync must run.
        return False

    def _akavion_count_actor_rescoring(self, stack, step):
        original = self._log_probs

        def counted(runner, data_iterator, num_microbatches, store_prefix=''):
            if store_prefix == '' and runner is not getattr(self, 'ref_runner', None):
                step.actor_rescore_calls += 1
            return original(runner, data_iterator, num_microbatches, store_prefix)

        install_attr(stack, self, '_log_probs', counted)

    def _akavion_install_packing(self, stack, step):
        """FSDP packing runs through the ``_optimizer_steps`` override below."""

    def _score_rollout(self, runner, rollout_data):
        st = self._akavion
        step = st.step
        if step is None or not st.plan.get('rescore_fusion'):
            return super()._score_rollout(runner, rollout_data)
        mod = sys.modules['miles.backends.training_utils.torch_native.actor']
        require(self.args.skip_actor_forward_only, invalid('miles_schedule_unused'))
        # Upstream _score_rollout with the standalone actor log-prob pass omitted; the
        # ref pass (if any) and advantage computation are unchanged. Miles derives
        # zero-KL shapes from the loss masks under skip_actor_forward_only.
        data_iterators, num_microbatches = mod.get_data_iterator(
            self.args, self.model_parts, rollout_data, max_samples_per_microbatch=self.max_samples_per_microbatch)
        require(num_microbatches, invalid('miles_schedule_geometry'))
        require(len(num_microbatches) == 1, invalid('miles_schedule_single_step'))
        mod.routing_replay.attach(self.args, data_iterators, num_microbatches, rollout_data,
                                  output_store=self.output_store, align=self.align_token_side_channel)
        data_iterator = data_iterators[0]
        if self.ref_runner is not None:
            with mod.routing_replay.stage(mod.routing_replay.FALLTHROUGH), self._ref_context():
                rollout_data.update(self._log_probs(self.ref_runner, data_iterator, num_microbatches, 'ref_'))
        mod.routing_replay.rewind()
        on_host = mod.response_layout_type(self.args).sample_device is not None
        whiten_group = mod.get_parallel_state().effective_dp.gloo_group if on_host else None
        mod.compute_advantages_and_returns(self.args, rollout_data, whiten_group=whiten_group)
        return data_iterator, num_microbatches

    def _optimizer_steps(self, runner, data_iterator, num_microbatches, rollout_id):
        st = self._akavion
        step = st.step
        if step is None or not (st.plan.get('zero_advantage_row_packing') or st.plan.get('witness_elision')):
            return super()._optimizer_steps(runner, data_iterator, num_microbatches, rollout_id)
        from miles.backends.training_utils.data.rollout import DataIterator

        mod = sys.modules['miles.backends.training_utils.torch_native.actor']
        require(step.packed_runs == 0 and step.rollout_id == rollout_id, invalid('miles_schedule_step_order'))
        require(len(num_microbatches) == 1 and self.max_samples_per_microbatch is None,
                invalid('miles_schedule_single_step'))
        require(mod.get_parallel_state().cp.size == 1, unsupported('miles_actor_topology'))
        args = self.args
        # E-class invariant: lock the original full-batch, DP-summed loss-token count
        # before any row is removed (the non-per-token normaliser is the configured
        # global batch size, which packing never changes).
        locked_tokens = mod._count_step_loss_tokens(data_iterator, num_microbatches)
        view = _RowView(data_iterator.rollout_data)
        orig_mbs = data_iterator.reset().microbatch_indices(num_microbatches[0])
        dynamic = bool(args.use_dynamic_batch_size)
        max_tokens = self.max_tokens_per_gpu if dynamic else None
        plan = self._akavion_plan(view, orig_mbs, lengths=view.source['total_lengths'],
                                  micro_batch_size=args.backend.micro_batch_size, max_tokens=max_tokens)
        keys = list(mod.TRAIN_KEYS)

        def probe(view_, rows):
            runner.zero_grad()
            try:
                it = DataIterator(view_.data, micro_batch_indices=[list(rows)])
                batches = self._fetch_batches(range(1), it, keys)
                logs = runner.forward_backward_step(batches, partial(mod._step_loss, args, 1, locked_tokens[0]))
                self._akavion_probe_check(_loss_from_logs(logs), self._akavion_params())
            finally:
                runner.zero_grad()

        def witness(view_, rows, rid):
            compact = view_.compact(rows)
            chunks = _chunk_rows(list(range(len(rows))), compact['total_lengths'],
                                 micro_batch_size=args.backend.micro_batch_size, max_tokens=max_tokens)
            chunks, _, _ = align_microbatch_counts_dp(chunks, [0], dp_group=None)
            out = self._log_probs(runner, DataIterator(compact, micro_batch_indices=chunks), [len(chunks)],
                                  _WITNESS_PREFIX)
            _require_finite_outputs(out.get(f'{_WITNESS_PREFIX}log_probs'), 'miles_nonfinite_witness_logprobs')

        self._akavion_zero_windows(
            view, plan, rollout_id, probe, witness,
            micro_batch_size=args.backend.micro_batch_size,
            max_tokens=max_tokens)
        st.counters['gradient_rows'] += len(plan['active'])
        st.counters['dp_padded_microbatches'] += plan['padded']
        if plan['all_zero']:
            import torch

            before = self._akavion_all_zero_prelude()
            runner.zero_grad()
            try:
                for param in self._akavion_params():
                    param.grad = torch.zeros_like(param)
                # Exact optimizer + LR-scheduler step on exact zero gradients: AdamW's step
                # count, bias correction, decoupled weight decay and momentum decay match
                # the Baseline step whose gradients are identically zero.
                runner.apply_step()
            finally:
                runner.zero_grad()
            self._akavion_all_zero_epilogue(step, before)
        else:
            mbs = plan['mbs']
            with ExitStack() as stack:
                install_attr(stack, mod, '_count_step_loss_tokens', lambda _it, _n: locked_tokens)
                super()._optimizer_steps(runner, DataIterator(view.data, micro_batch_indices=mbs),
                                         [len(mbs)], rollout_id)
        step.packed_runs += 1


# ---------------------------------------------------------------------------
# Lazy class construction (PEP 562)
# ---------------------------------------------------------------------------

_BUILT = {}
_FACTORY = {
    'AkavionMilesMegatronActor': ('megatron', _MegatronSchedule),
    'AkavionMilesFSDPActor': ('fsdp', _FSDPSchedule),
}


def build_actor_class(name):
    """Build (once) the Akavion worker subclass named ``name`` over the pinned Miles actor."""
    if name in _BUILT:
        return _BUILT[name]
    backend, mixin = _FACTORY[name]
    import importlib

    module_name, _, class_name = UPSTREAM_ACTOR_PATHS[backend].rpartition('.')
    base = getattr(importlib.import_module(module_name), class_name)
    cls = type(name, (mixin, base), {'__module__': __name__, '__qualname__': name,
                                      '__doc__': f'Akavion schedule worker over {class_name}.'})
    _BUILT[name] = cls
    globals()[name] = cls
    return cls


def __getattr__(name):
    if name in _FACTORY:
        return build_actor_class(name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
