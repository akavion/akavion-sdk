"""Explicit construction entry point for the pinned TRL GRPO trainer."""
from contextlib import contextmanager
import os
from pathlib import Path
import time
import weakref
from uuid import uuid4

from akavion_runtime import native, profile, rescore_fusion, composed, rollout, weight_sync
from akavion_runtime.checked_train import monitor_binding
from akavion_runtime.status import Refusal, invalid, require, unsupported

from . import _context
from . import _profile
from ._files import checked_dir, decoded, encoded, entrypoint_hash, read, write
from ._telemetry import metric_values
from ._transport import TransportError

FALLBACK_REASONS = {'planning_consent_missing', 'authorization_unavailable', 'authorization_expired',
                    'authorization_invalid', 'strategy_not_approved', 'planner_unavailable',
                    'planner_timeout', 'planner_busy', 'unsupported_stack', 'local_admission_failed',
                    'static_fusion_refused', 'static_composed_refused', 'composed_exact_guard_failed'}
NO_EVIDENCE = b'{"start":"fresh_only_no_resume","forecast":"none","live":null,"costs":null}'


def GRPOTrainer(*args, **kwargs):
    """Construct exactly one fresh trainer in the active decorated invocation."""
    context = _context()
    if args:
        import inspect
        from trl.trainer.grpo_trainer import GRPOTrainer as original
        bound = inspect.signature(original.__init__).bind(None, *args, **kwargs)
        kwargs = {key: value for key, value in bound.arguments.items() if key != 'self'}
    if context.constructed:
        raise invalid('akavion_multiple_trainers')
    context.constructed = True
    if hasattr(context, 'consume'):
        return context.consume(kwargs)

    # Importing this wrapper is cheap. TRL is imported only when the customer constructs it.
    from trl import GRPOTrainer as upstream
    construct, guarded = None, None
    if getattr(kwargs.get('args'), 'dataloader_num_workers', 0) != 0:
        context.suppress_observation('dataloader_workers_unsupported')
    if context.mode == 'profile':
        if context.setup_error is None and context.unsupported_scope is None:
            try:
                root, snapshot = _profile.pinned_root()
                construct, _ = _profile.prepare_observer(context, root, snapshot, kwargs)
            except Exception as err:
                if getattr(context, 'weight_sync', weight_sync.UPSTREAM) == weight_sync.OUT_OF_PLACE:
                    raise
                context.profile_status = 'not_observed:' + _safe_profile_reason(err)
    else:
        if context.setup_error is not None and context.on_unavailable == 'refuse':
            raise invalid(context.setup_error)
        try:
            require(context.unsupported_scope is None, unsupported('unsupported_stack'))
            root, snapshot = _profile.pinned_root()
            if not os.environ.get('AKAVION_PROFILE_DIR'):
                return _direct_trainer(context, root, snapshot, kwargs)
            guarded = _authorize(context, root, snapshot, kwargs)
            construct = guarded['class']
        except (TransportError, Refusal, OSError, ValueError, KeyError, TypeError) as err:
            if (getattr(context, 'weight_sync', weight_sync.UPSTREAM) == weight_sync.OUT_OF_PLACE
                    or getattr(context, 'direct_constructed', False)):
                raise
            reason = getattr(err, 'code', None) or getattr(err, 'reason', None)
            if isinstance(err, ValueError) and str(err) in FALLBACK_REASONS:
                reason = str(err)
            context.allow_fallback(reason if reason in FALLBACK_REASONS else 'local_admission_failed')
    # Constructor exceptions are customer/framework exceptions and are never retried.
    if getattr(context, 'weight_sync', weight_sync.UPSTREAM) == weight_sync.OUT_OF_PLACE:
        require(construct is not None, unsupported('weight_sync_execution_unsupported'))
    trainer = construct() if context.mode == 'profile' and construct is not None else (construct or upstream)(**kwargs)
    if context.mode != 'profile':
        weight_sync.install(trainer, getattr(context, 'weight_sync', weight_sync.UPSTREAM))
    context.trainer = trainer
    if getattr(getattr(trainer, 'accelerator', None), 'num_processes', None) != 1:
        context.suppress_observation('unsupported_world_size')
    if context.mode == 'profile':
        context.exec_strategy = 'baseline'
    if guarded is not None:
        require(context.unsupported_scope is None, unsupported('unsupported_stack'))
        _profile.check_realized(guarded['guards'], trainer, guarded['construction'],
                                strict=context.exec_strategy == 'composed_exact')
        if context.exec_strategy == 'composed_exact':
            _check_composed(trainer, root, guarded['guards'])
        if context.exec_strategy == 'rescore_fusion':
            facts = guarded['guards']['realized_semantics']
            require(not facts['custom_forward_semantics'] and not facts['stochastic_forward']
                    and facts['architecture'] == 'dense' and not rescore_fusion.static_reasons(trainer, root),
                    unsupported('rescore_fusion_guard_failed'))
        require(_profile.callback_facts(trainer) == guarded['guards']['callbacks'],
                invalid('callback_binding_mismatch'))
        guard = _guard(context, trainer, snapshot, guarded)
        trainer.add_callback(guard)
        trainer._akavion_guard = guard
    if context.telemetry is not None:
        try:
            trainer.add_callback(_callback(context))
        except Exception:
            # Monitoring cannot stop the customer's authorized training.
            context.telemetry.errors += 1
    return trainer


def _safe_profile_reason(err):
    return err.reason if isinstance(err, Refusal) else 'observer_setup_failed'


def _model_config_dict(model):
    cfg = getattr(model, 'config', None)
    if hasattr(cfg, 'to_dict'):
        try:
            data = cfg.to_dict()
            if isinstance(data, dict):
                return data
        except Exception:
            return None
    return None


def _audit_trl_rollout(args, model):
    if not getattr(args, 'use_vllm', False):
        return None
    if rollout._extract_ngram_config('trl', args)[1] is None:
        return None
    model_cfg = _model_config_dict(model)
    regime = rollout.infer_workload_regime(getattr(args, 'workload_regime', None))
    raw_bsz = getattr(args, 'generation_batch_size', 0)
    bsz = rollout.parse_nonneg_int(0 if raw_bsz is None else raw_bsz, field_name='generation_batch_size')
    return rollout.audit_adapter_ngram_if_configured(
        'trl',
        args,
        model_config=model_cfg,
        workload_regime=regime,
        temperature=getattr(args, 'temperature', None),
        logprobs_requested=bool(getattr(args, 'vllm_importance_sampling_correction', False)),
        logprobs_mode=getattr(args, 'vllm_logprobs_mode', None),
        batch_pool_size=bsz,
        on_ngram_violation='refuse',
    )


def configure_rollout(
    args,
    *,
    model_config=None,
    workload_regime=None,
    enable_ngram=False,
    batch_pool_size=0,
    on_ngram_unavailable='baseline',
):
    """Apply hardened vLLM rollout flags and optional opt-in ngram (k = 4) to TRL GRPOConfig.

    Never mutates ``args`` when ``ngram`` is refused or when ``args`` does not
    expose the required upstream vLLM config fields; returns an honestly
    labelled ``baseline`` config in those cases.
    """
    logprobs_req = bool(getattr(args, 'vllm_importance_sampling_correction', True))
    guards = rollout._extract_decoding_guards('trl', args)
    ngram_facts = None
    if enable_ngram:
        require(isinstance(model_config, dict), invalid('rollout_model_config_invalid'))
        raw_temp = getattr(args, 'temperature', None)
        require(raw_temp is not None, invalid('rollout_sampling_param_invalid', 'temperature'))
        temp = rollout.parse_finite_float(raw_temp, field_name='temperature')
        raw_bsz = batch_pool_size if batch_pool_size else (getattr(args, 'generation_batch_size', 0) or 0)
        bsz = rollout.parse_nonneg_int(raw_bsz, field_name='batch_pool_size')
        ngram_facts = rollout.facts_from_model_config(
            model_config,
            engine='vllm',
            workload_regime=rollout.infer_workload_regime(workload_regime),
            batch_pool_size=bsz,
            temperature=temp,
            logprobs_requested=logprobs_req,
            logprobs_mode=guards['logprobs_mode'],
            beam_search=guards['beam_search'],
            custom_logits_processor=guards['custom_logits_processor'],
            structured_outputs=guards['structured_outputs'],
        )
    cfg = rollout.build_rollout_config(
        'trl',
        'vllm',
        logprobs_requested=logprobs_req,
        multi_turn=True,
        ngram_facts=ngram_facts,
        on_ngram_unavailable=on_ngram_unavailable,
    )
    final_cfg, _applied = rollout.apply_and_finalize_rollout_config(
        args, cfg, on_unavailable=on_ngram_unavailable
    )
    return final_cfg


def _authorize(context, root, snapshot, kwargs):
    if context.setup_error is not None:
        raise invalid(context.setup_error)
    if 'planning' not in context.categories:
        raise invalid('planning_consent_missing')
    if context.client is None or context.telemetry is None:
        raise invalid('authorization_unavailable')
    args = _profile.kwargs_and_config(root, kwargs)
    if args.world_size != 1 or args.dataloader_num_workers != 0:
        raise unsupported('unsupported_stack')
    _audit_trl_rollout(args, kwargs.get('model'))
    directory = checked_dir(os.environ.get('AKAVION_PROFILE_DIR', ''))
    local, candidate, guards = _profile.load(directory)
    sync_mode = getattr(context, 'weight_sync', weight_sync.UPSTREAM)
    construction = _profile.preconstruction(args, kwargs['model'], snapshot, context.source_sha, sync_mode)
    _profile.check_construction(guards, construction)
    require(entrypoint_hash(context.source) == context.source_sha, invalid('entrypoint_source_changed'))
    _, _, version = native.module().parse_selector(context.selector)
    strategy, config = context.client.resolve(context.selector, version)
    resolved = decoded(config)
    modern = resolved.get('schema') == 'akavion.strategy-config.v3'
    context.requested_composition = resolved.get('composition') if modern else None
    context.strategy_ref = strategy
    horizon = args.max_steps if args.max_steps > 0 else None
    metadata = context.telemetry.registration(mode='optimize', framework='trl_grpo', strategy=strategy,
                                                horizon=horizon if context.categories - {'planning'} else None)
    report_path = os.environ.get('AKAVION_QUALIFICATION_REPORT')
    intent_path = os.environ.get('AKAVION_RUN_INTENT')
    intent = read(intent_path, 16384, private=False) if intent_path else (_config_intent(resolved) if modern else NO_EVIDENCE)
    request = bytes(native.module().pilot_request(dict(nonce=uuid4().hex, registration=metadata, strategy=config,
        profile=candidate, report=read(report_path, 8192, private=False) if report_path else None,
        intent=intent)))
    # Registration is a synchronous prerequisite, including with planning-only consent.
    context.client.register(context.telemetry.run_id, metadata)
    response, identifier = context.client.authorize(context.telemetry.run_id, strategy, request)
    require(entrypoint_hash(context.source) == context.source_sha, invalid('entrypoint_source_changed'))
    activation = max(1, context.started // 1000)
    session, manifest, _audit = native.module().admit_in_process(dict(
        request=request, response=response, local_profile=local, candidate=candidate,
        entrypoint_sha256=context.source_sha, artifact_sha256=native.binding()['artifact_sha256'],
        run_dir=str(context.directory), profile_dir=str(directory), activation_start_uptime_us=activation))
    write(context.directory / 'request.json', request, 128 << 10)
    write(context.directory / 'response.json', response, 16 << 10)
    strategy = session.strategy()
    context.session, context.exec_strategy = session, strategy
    if strategy == 'composed_exact':
        profile.capture_model_forwards(kwargs['model'])
        _preflight_composed(args, kwargs['model'], guards, root)
    if context.requested_composition == 'composed_exact' and strategy != 'composed_exact':
        # Refuse a C arm which was admitted as Baseline before constructing anything.
        context.session = session
        context.exec_strategy = strategy
        if context.on_unavailable == 'refuse':
            raise invalid('composed_exact_guard_failed')
    cls = _selected_trainer(root, strategy, owner=context)
    if sync_mode == weight_sync.OUT_OF_PLACE:
        cls = weight_sync.trainer_class(cls)
    result = dict(construction=construction, guards=guards, activation=activation, manifest=decoded(bytes(manifest)),
                  **{'class': _guarded_trainer(cls, strategy)})
    context.authorization_id = identifier
    context.exec_strategy = strategy
    context.session = session
    return result


def _direct_trainer(context, root, snapshot, kwargs):
    """Resolve and apply the strategy to one fresh construction, before any train step."""
    from . import _configuration
    from ._files import digest
    if context.setup_error is not None:
        raise invalid(context.setup_error)
    require('planning' in context.categories, invalid('planning_consent_missing'))
    require(context.client is not None and context.telemetry is not None, invalid('authorization_unavailable'))
    args = _profile.kwargs_and_config(root, kwargs)
    require(args.world_size == 1 and args.dataloader_num_workers == 0, unsupported('unsupported_stack'))
    _audit_trl_rollout(args, kwargs.get('model'))
    _, _, version = native.module().parse_selector(context.selector)
    strategy_ref, config = context.client.resolve(context.selector, version)
    resolved = decoded(config)
    require(resolved.get('schema') == 'akavion.strategy-config.v3', invalid('authorization_invalid'))
    requested = resolved['composition']
    context.strategy_ref, context.requested_composition = strategy_ref, requested
    sync_mode = getattr(context, 'weight_sync', weight_sync.UPSTREAM)
    construction = _profile.preconstruction(args, kwargs['model'], snapshot, context.source_sha, sync_mode,
                                           strict=requested == 'composed_exact')
    cls = _selected_trainer(root, requested, owner=context)
    if sync_mode == weight_sync.OUT_OF_PLACE:
        cls = weight_sync.trainer_class(cls)
    # This is the only framework constructor. Errors after it must never cause
    # the caller to construct another trainer or execute an unlabelled fallback.
    context.direct_constructed = True
    trainer = _guarded_trainer(cls, requested)(**kwargs)
    context.trainer = trainer
    weight_sync.install(trainer, sync_mode)
    require(getattr(trainer, '_akavion_weight_sync_mode', weight_sync.UPSTREAM) == sync_mode,
            invalid('weight_sync_mode_mismatch'))
    require(trainer.accelerator.num_processes == 1, unsupported('unsupported_stack'))
    # Semantic facts describe the customer's model as supplied, read before
    # construction, exactly as on the profile path (_profile.realized). The
    # pinned framework's own construction-time attachments (for example the
    # enable_input_require_grads embedding hook under gradient checkpointing)
    # are not customer forward semantics; stochastic forward and architecture
    # are still re-read from the constructed model.
    value, facts = _configuration.snapshot(trainer, root,
        _profile.realized(trainer, construction, strict=requested == 'composed_exact'))
    construction['effective_config'] = _profile.config(trainer.args)
    _configuration.capabilities(resolved, value, trainer)
    guards = dict(construction=construction, realized_semantics=facts, callbacks=_profile.callback_facts(trainer))
    if requested == 'composed_exact':
        _check_composed(trainer, root, guards)
    candidate = encoded(value)
    local = encoded(dict(schema='akavion.profile-local.v3', status='COMPLETE', runtime_version='0.8.0',
        profile_id=value['profile_id'], candidate_sha256=digest(candidate), entrypoint_sha256=context.source_sha,
        native=native.binding()))
    metadata = context.telemetry.registration(mode='optimize', framework='trl_grpo', strategy=strategy_ref,
        horizon=value['lifecycle']['horizon_steps'] if context.categories - {'planning'} else None)
    request = bytes(native.module().pilot_request(dict(nonce=uuid4().hex, registration=metadata,
        strategy=config, profile=candidate,
        report=read(os.environ['AKAVION_QUALIFICATION_REPORT'],8192,private=False) if os.environ.get('AKAVION_QUALIFICATION_REPORT') else None,
        intent=_config_intent(resolved))))
    context.client.register(context.telemetry.run_id, metadata)
    response, identifier = context.client.authorize(context.telemetry.run_id, strategy_ref, request)
    require(entrypoint_hash(context.source) == context.source_sha, invalid('entrypoint_source_changed'))
    activation = max(1, context.started // 1000)
    session, manifest, _audit = native.module().admit_in_process(dict(request=request, response=response,
        local_profile=local, candidate=candidate, entrypoint_sha256=context.source_sha,
        artifact_sha256=native.binding()['artifact_sha256'], run_dir=str(context.directory),
        profile_dir=str(context.directory), activation_start_uptime_us=activation))
    context.session, context.exec_strategy = session, session.strategy()
    # A private planner may choose Baseline. Never run an already-constructed C
    # trainer under a Baseline authorization, and never retry its constructor.
    require(context.exec_strategy == requested, invalid('composed_exact_guard_failed'))
    context.authorization_id = identifier
    write(context.directory / 'configuration.json', candidate, 8192)
    write(context.directory / 'configuration-local.json', local, 8192)
    write(context.directory / 'request.json', request, 128 << 10)
    write(context.directory / 'response.json', response, 16 << 10)
    guard = _guard(context, trainer, snapshot, dict(guards=guards, construction=construction,
        activation=activation, manifest=decoded(bytes(manifest)), direct=True, weight_sync=sync_mode))
    trainer.add_callback(guard)
    trainer._akavion_guard = guard
    trainer.add_callback(_callback(context))
    return trainer


def _config_intent(config):
    """The immutable customer acknowledgment is the only default opt-in source."""
    requested = config.get('composition')
    ack = config.get('no_benefit_forecast_acknowledged')
    require(requested in ('baseline', 'composed_exact') and type(ack) is bool
            and ack == (requested == 'composed_exact'), invalid('authorization_invalid'))
    live_path = os.environ.get('AKAVION_LIVE_COVERAGE')
    live = decoded(read(live_path,16384,private=False)) if live_path else None
    return encoded(dict(schema='akavion.run-intent.v2', start='fresh_only_no_resume',
        forecast='customer_requested_composition_no_benefit_forecast_acknowledged' if ack else 'none',
        live_coverage=live, costs=None))


def _selected_trainer(root, strategy, *, owner=None):
    execution_base = root
    if owner is not None:
        from ._token_usage import observed_trainer_class
        execution_base = observed_trainer_class(root, owner)
    if strategy == 'composed_exact':
        return composed.trainer_class(execution_base, source=root)
    if strategy == 'rescore_fusion':
        return rescore_fusion.trainer_class(execution_base, source=root)
    require(strategy == 'baseline', invalid('authorization_invalid'))
    return execution_base


def _preflight_composed(args, model, guards, root):
    facts = guards['realized_semantics']
    ok = (facts['architecture'] == 'dense' and not facts['custom_forward_semantics']
          and not facts['stochastic_forward'] and not rescore_fusion.stochastic_forward(model)
          and args.loss_type == 'dr_grpo' and args.beta == 0 and args.entropy_coef == 0
          and not args.use_adaptive_entropy and args.top_entropy_quantile == 1
          and args.num_iterations == 1 and args.importance_sampling_level == 'token'
          and args.steps_per_generation == args.gradient_accumulation_steps > 1
          and args.use_vllm and args.vllm_importance_sampling_correction
          and (not args.gradient_checkpointing
               or (args.gradient_checkpointing_kwargs or {}).get('use_reentrant') is False))
    require(ok, unsupported('static_composed_refused'))
    require(_held_static_composed_reason(args, model, guards, root) is None,
            unsupported('static_composed_refused'))


def _held_static_composed_reason(args, model, guards, root):
    # Reuse the hook's full static union against held realized fields, before
    # constructing a trainer or consuming model RNG. The fresh construction is
    # checked against these fields again; this is ordinary binding, not attestation.
    from types import SimpleNamespace
    from accelerate.utils import DistributedType
    fields = dict(guards['realized']['live_fields'])
    accelerator = SimpleNamespace(num_processes=fields['accelerator_num_processes'],
        mixed_precision=fields['accelerator_mixed_precision'],
        distributed_type=DistributedType(fields['accelerator_distributed_type']),
        scaler=object() if fields['grad_scaler_present'] else None)
    fields.update(args=args, model=model, accelerator=accelerator, use_vllm=args.use_vllm,
                  vllm_importance_sampling_correction=args.vllm_importance_sampling_correction,
                  tools=(object(),) if fields['tools_present'] else ())
    return composed.static_reason(SimpleNamespace(**fields), root)


def _check_composed(trainer, root, guards):
    facts = guards['realized_semantics']
    require(facts['architecture'] == 'dense' and not facts['custom_forward_semantics']
            and not facts['stochastic_forward'] and getattr(trainer, 'composed_exact', None) is not None
            and composed.static_reason(trainer, root) is None, unsupported('composed_exact_guard_failed'))


# trainer -> weakref to its guard's _Held closures. Kept outside the trainer, so
# customer code clearing trainer attributes cannot drop the failure latch, and weak at
# both ends: the invocation owns the _Held object, so a finished run's trainer, model and
# optimizer are not retained by the SDK.
_HELD = weakref.WeakKeyDictionary()


class _Held:
    __slots__ = ('guarding', 'final', 'validated', 'cleanup', '__weakref__')

    def __init__(self, guarding, final, validated):
        self.guarding, self.final, self.validated = guarding, final, validated


class LatchedFailure(Exception):
    """Detached record of a non-Refusal guard-section failure (type name only)."""


def _detached(failure):
    # The latch keeps classification only: no traceback, cause, context or payload, so
    # a retained trainer never pins customer frames or their objects. The original
    # exception still propagates unchanged.
    if isinstance(failure, Refusal):
        return Refusal(failure.status, failure.reason, failure.detail)
    if isinstance(failure, KeyboardInterrupt):
        return KeyboardInterrupt()
    if isinstance(failure, SystemExit):
        return SystemExit()
    return LatchedFailure(type(failure).__name__)


def _hold(trainer, owner, guarding, final, validated, cleanup=None):
    held = _Held(guarding, final, validated)
    held.cleanup = cleanup
    owner._akavion_held = held  # lives exactly as long as the invocation that owns the run
    _HELD[trainer] = weakref.ref(held)
    return held


def _guarded_trainer(base, expected_strategy=None):
    held_methods = tuple((name, method, getattr(method, '__code__', None))
        for name in ('compute_loss', 'training_step', '_generate_and_score_completions',
                     '_compute_loss', '_get_per_token_logps_and_entropies')
        if (method := getattr(base, name, None)) is not None) if expected_strategy in (
            'composed_exact', 'configured_schedule') else ()

    class CheckedGRPOTrainer(base):
        _akavion_guard = None
        _akavion_training_started = False

        def train(self, *args, **kwargs):
            ref = _HELD.get(self)
            held = ref() if ref is not None else None
            require(held is not None, invalid('runtime_guard_drift'))  # no guard installed for this run
            # Held before any customer callback can run: replacing or removing the guard
            # during training cannot skip latching or the final validation.
            guarding, final, validated = held.guarding, held.final, held.validated
            cleanup = held.cleanup
            guard = self._akavion_guard
            with guarding():
                require(guard is not None and any(cb is guard for cb in self.callback_handler.callbacks),
                        invalid('runtime_guard_drift'))
                require(not self._akavion_training_started, invalid('fresh_horizon_required'))
                require((not args or args[0] is None) and kwargs.get('resume_from_checkpoint') is None
                        and getattr(self.args, 'resume_from_checkpoint', None) is None,
                        invalid('fresh_horizon_required'))
                if expected_strategy in ('composed_exact', 'configured_schedule'):
                    guard_reason = ('composed_exact_guard_failed'
                                    if expected_strategy == 'composed_exact' else 'schedule_guard_failed')
                    for name, method, code in held_methods:
                        actual = getattr(getattr(self, name, None), '__func__', None)
                        require(actual is method and getattr(actual, '__code__', None) is code,
                                invalid(guard_reason))
                    if expected_strategy == 'composed_exact':
                        require(getattr(self, 'composed_exact', None) is not None
                                and any(cls.__name__ == 'ComposedExactGRPOTrainer' for cls in type(self).__mro__),
                                invalid('composed_exact_guard_failed'))
                    else:
                        require(getattr(self, 'akavion_schedule', None) is not None,
                                invalid('schedule_guard_failed'))
            self._akavion_training_started = True

            def intact():
                return (self._akavion_guard is guard and any(cb is guard for cb in self.callback_handler.callbacks)
                        and guard.last_step == self.state.global_step)
            # Check execution ownership after each OUTERMOST on_train_end dispatch, after
            # every callback (customer ones included) and before upstream cleanup such as
            # NEFTune hook removal. Nested dispatches do not validate; an early dispatch
            # cannot stand in for a later one, because every guard step_end invalidates
            # earlier completion and every outermost dispatch checks ownership again.
            depth = [0]

            def on_train_end(*event, **details):
                depth[0] += 1
                try:
                    control = dispatch(*event, **details)
                finally:
                    depth[0] -= 1
                if depth[0] == 0:
                    final(intact)
                return control
            with guarding():
                handler = self.callback_handler
                dispatch = handler.on_train_end
                shadowed = vars(handler).get('on_train_end')  # instance attribute, if any
                handler.on_train_end = on_train_end
            try:
                with guarding(timed=False):  # anything escaping training is latched
                    result = super().train(*args, **kwargs)
                # Trust an earlier validation only if upstream's final dispatch still went
                # through the held hook; otherwise check execution ownership now.
                hooked = self.callback_handler is handler and vars(handler).get('on_train_end') is on_train_end
                if not (validated() and hooked):
                    final(intact)
                else:
                    with guarding():
                        require(intact(), invalid('runtime_guard_drift'))
                if cleanup is not None:
                    cleanup()
            finally:
                with guarding():
                    if vars(handler).get('on_train_end') is on_train_end:
                        if shadowed is None:
                            del handler.on_train_end
                        else:
                            handler.on_train_end = shadowed
            return result

    return CheckedGRPOTrainer


def _has_loader_workers(args, loader):
    return getattr(args, 'dataloader_num_workers', None) != 0 or getattr(loader, 'num_workers', 0) != 0


def _guard(context, trainer, snapshot, admission):
    from transformers import TrainerCallback
    session = context.session
    guards, manifest = admission['guards'], admission['manifest']
    strict = getattr(context, 'exec_strategy', 'baseline') == 'composed_exact'
    neftune_cleanup = []  # populated only after the active registration passes admission

    @contextmanager
    def guarding(timed=True):
        # Every guard section latches any failure, including KeyboardInterrupt/SystemExit:
        # customer code catching it cannot turn the run into a completion (finish() uses
        # the first latched failure). Timed sections count toward monitor_overhead_ns.
        started = time.monotonic_ns()
        try:
            yield
        except BaseException as failure:
            if context.guard_failure is None:
                context.guard_failure = _detached(failure)
            raise
        finally:
            if timed:
                context.monitor_overhead_ns += time.monotonic_ns() - started

    class Guard(TrainerCallback):
        binding = None
        last_step = None

        def check_startup(self):
            profile.check_snapshot(snapshot)
            if admission.get('direct'):
                require(getattr(trainer, '_akavion_weight_sync_mode', weight_sync.UPSTREAM) == admission['weight_sync'],
                        invalid('weight_sync_mode_mismatch'))
            require(_profile.check_sources() == guards['construction']['sdk_files_sha256'],
                    invalid('runtime_source_changed'))
            require(monitor_binding(trainer, strict=strict) == self.binding, invalid('runtime_guard_drift'))

        def on_train_begin(self, args, state, control, train_dataloader=None, **_):
            with guarding():
                profile.check_model_attachments(trainer.model, trainer=trainer, strict=strict)
                if strict and getattr(trainer.args, 'neftune_noise_alpha', None) is not None:
                    from transformers.trainer_utils import neftune_post_forward_hook
                    neftune_cleanup[:] = [(trainer.model.get_input_embeddings(), neftune_post_forward_hook)]
                require(not _has_loader_workers(args, train_dataloader), unsupported('unsupported_stack'))
                require(entrypoint_hash(context.source) == context.source_sha, invalid('entrypoint_source_changed'))
                require(_profile.check_sources() == guards['construction']['sdk_files_sha256']
                        and native.binding() == guards['construction']['native'], invalid('runtime_source_changed'))
                if admission.get('direct'):
                    require(_profile.config(args) == admission['construction']['effective_config']
                            and _profile.realized(trainer, admission['construction'], strict=strict) == guards['realized_semantics'],
                            invalid('realized_binding_mismatch'))
                else:
                    _profile.check_realized(guards, trainer, admission['construction'], 'realized_train_begin', strict=strict)
                self.binding = monitor_binding(trainer, strict=strict)
                uptime = time.monotonic_ns() // 1000
                require(uptime >= admission['activation'], invalid('activation_cost_bound_exceeded'))
                startup = uptime - admission['activation']
                require(startup < manifest['activation_upper_us'], invalid('activation_cost_bound_exceeded'))
                if context.exec_strategy == 'composed_exact':
                    _check_composed(trainer, _profile.pinned_root()[0], guards)
                native.transition(session.begin(encoded(dict(global_step=state.global_step, horizon=state.max_steps,
                    configured_horizon=state.max_steps if args.max_steps <= 0 else args.max_steps,
                    startup_us=startup, prefix=None)).decode()))
                require(state.max_steps == manifest['horizon_steps'], invalid('fresh_horizon_required'))
                self.check_startup()
                self.last_step = state.global_step
                context.checked_begin = True

        def on_step_begin(self, args, state, control, **_):
            with guarding():
                native.transition(session.step_begin(state.global_step))

        def on_pre_optimizer_step(self, args, state, control, **_):
            with guarding():
                # Static compatibility is admitted at startup.
                native.transition(session.pre_optimizer(state.global_step))

        def on_step_end(self, args, state, control, **_):
            with guarding():
                native.transition(session.step_end(state.global_step))
                self.last_step = state.global_step
                context.final_validated = False  # a later step needs a later final validation

    guard = Guard()

    def final(intact):
        # Check execution ownership after customer callbacks; static compatibility was
        # admitted at startup. Completion still requires this terminal check.
        context.final_validated = False  # true only while the latest validation succeeded
        with guarding():
            require(intact(), invalid('runtime_guard_drift'))
            context.final_validated = True

    guard.guarding, guard.final = guarding, final

    def cleanup():
        # Transformers cleans up AFTER on_train_end. Check the narrow cleanup
        # postcondition on the admitted embedding,
        # even if the trainer's cleanup method was replaced or its model changed.
        if neftune_cleanup:
            validated = context.final_validated
            context.final_validated = False
            with guarding():
                from collections import OrderedDict
                for embedding, hook in neftune_cleanup:
                    for slot in profile.MODEL_HOOK_SLOTS + profile.MODEL_HOOK_OPTION_SLOTS:
                        registry = getattr(embedding, slot, None)
                        require(type(registry) is OrderedDict and all(value is not hook for value in registry.values()),
                                invalid('runtime_guard_drift'))
                context.final_validated = validated

    _hold(trainer, context, guarding, final, lambda: context.final_validated, cleanup)
    return guard


def _callback(context):
    from transformers import TrainerCallback
    telemetry = context.telemetry

    class Reporter(TrainerCallback):
        def on_train_begin(self, args, state, control, train_dataloader=None, **_):
            if _has_loader_workers(args, train_dataloader):
                context.suppress_observation('dataloader_workers_unsupported')
            if context.unsupported_scope is None:
                try:
                    context.register_telemetry('trl_grpo', state.max_steps if state.max_steps > 0 else None)
                    if context.telemetry_framework == 'trl_grpo':
                        telemetry.bind_gpu(context.trainer.accelerator.device)
                except Exception:
                    telemetry.errors += 1
            telemetry.set_phase('generation')

        def on_step_begin(self, args, state, control, **_):
            telemetry.set_phase('generation')

        def on_pre_optimizer_step(self, args, state, control, **_):
            telemetry.set_phase('update')

        def on_step_end(self, args, state, control, **_):
            tokens = getattr(state, 'num_input_tokens_seen', 0)
            context.record_step(state.global_step, tokens if tokens > 0 else None)
            telemetry.set_phase('checkpoint' if control.should_save else 'eval' if control.should_evaluate else 'idle')

        def on_log(self, args, state, control, logs=None, **_):
            if logs and 'metrics' in context.categories:
                logged = dict(logs)
                if 'reward' in logged and 'reward_mean' not in logged:
                    logged['reward_mean'] = logged['reward']
                values = metric_values(logged, context.metric_ids)
                if values:
                    telemetry.metrics = values

        def on_evaluate(self, args, state, control, metrics=None, **_):
            if metrics and 'eval' in context.eval_ids:
                values = metric_values({k.removeprefix('eval_'): v for k, v in metrics.items()}, context.metric_ids)
                if values:
                    telemetry.emit('eval', dict(eval_id='eval', step=state.global_step, values=values))

    return Reporter()
