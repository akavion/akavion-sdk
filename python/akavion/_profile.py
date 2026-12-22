"""Entrypoint observation and private fresh-construction bindings."""
from copy import deepcopy
import marshal
import time
from uuid import uuid4

from akavion_runtime import native, pins, profile, qualify, rescore_fusion, weight_sync
from akavion_runtime.checked_train import config, run_binding, runtime_sources
from akavion_runtime.events import sanitize
from akavion_runtime.grpo import fused_lm_head_installed
from akavion_runtime.observe import Observation, observed_trainer_class
from akavion_runtime.status import invalid, require, unsupported
from ._files import decoded, digest, encoded, entrypoint_hash, read, write
from . import _rng


def pinned_root():
    import torch
    import trl
    from transformers import Trainer
    from trl.trainer.grpo_trainer import GRPOTrainer
    require(trl.GRPOTrainer is GRPOTrainer, unsupported('live_backend_modified'))
    return GRPOTrainer, profile.live_snapshot(trl, torch, Trainer)


def check_sources():
    return native.source_files()


def entrypoint_sources():
    sdk = {name: sha for name, sha in check_sources().items() if name.startswith('akavion/')}
    return runtime_sources() | sdk


def kwargs_and_config(root, kwargs):
    import inspect
    from trl import GRPOConfig
    inspect.signature(root.__init__).bind(None, **kwargs)
    args = kwargs.get('args')
    require(type(args) is GRPOConfig, unsupported('explicit_grpo_config_required'))
    require(not args.use_vllm or args.vllm_mode == 'colocate', unsupported('vllm_server_mode_unsupported'))
    return args


def preconstruction(args, model, snapshot, entry_digest, sync_mode=weight_sync.UPSTREAM, *, strict=False):
    if strict:
        profile.capture_model_forwards(model)
    return dict(entrypoint_sha256=entry_digest, runtime_files_sha256=runtime_sources(), sdk_files_sha256=check_sources(),
                environment=pins.verify_environment(bool(args.use_vllm)), live_sites=qualify.source_bindings(snapshot),
                effective_config=config(args), preconstruction_semantics=profile.semantic_facts(model, strict=strict),
                native=native.binding(), **weight_sync.declaration(sync_mode))


def realized(trainer, before, *, strict=False):
    facts = dict(before['preconstruction_semantics'])
    facts['stochastic_forward'] |= rescore_fusion.stochastic_forward(trainer.model)
    # Transformers activates NEFTune only inside train(). Bind the configured
    # stochastic operation before activation too, including zero-alpha RNG use.
    if strict:
        facts['stochastic_forward'] |= getattr(getattr(trainer, 'args', None), 'neftune_noise_alpha', None) is not None
    facts['architecture'] = profile.semantic_facts(trainer.model, strict=strict)['architecture']
    return facts


def callback_facts(trainer):
    """Bind the callbacks in the fresh construction before adding the SDK's own."""
    facts = []
    for callback in trainer.callback_handler.callbacks:
        cls = type(callback)
        sites = {}
        for name in dir(cls):
            if name.startswith('on_'):
                code = getattr(getattr(cls, name), '__code__', None)
                sites[name] = digest(marshal.dumps(code, 2)) if code is not None else None
        facts.append(dict(module=cls.__module__, name=cls.__qualname__, sites=sites))
    return facts


def prepare_observer(context, root, snapshot, kwargs, *, disposable_id=None):
    args = kwargs_and_config(root, kwargs)
    sync_mode = getattr(context, 'weight_sync', weight_sync.UPSTREAM)
    before = preconstruction(args, kwargs['model'], snapshot, context.source_sha, sync_mode)
    original_kwargs = sanitize(args.to_dict())
    productive = disposable_id is None
    profile_id = uuid4().hex if productive else disposable_id
    kwargs = dict(kwargs)
    if not productive:
        owned = deepcopy(args)
        output_dir = str(context.directory / 'trainer-output')
        logging_dir = str(context.directory / 'trainer-output' / 'logs')
        owned.output_dir, owned.logging_dir = output_dir, logging_dir
        kwargs['args'] = owned
    start = time.perf_counter_ns()
    setup = dict(runtime_import_us=0, factory_us=0, trainer_init_us=0, warmup_wall_us=0, unattributed_launch_us=0)

    admitted_sources = entrypoint_sources()

    def publish(observer):
        observer.validate()
        if not productive:
            require(trainer.state.max_steps == observer.original_horizon, invalid('profile_binding_mismatch'))
        setup['warmup_wall_us'] = observer.warmup_ns // 1000
        summary = profile.candidate(trainer, observer, facts, profile_id, setup)
        summary['schema'] = 'akavion.profile-summary.v2'
        life = summary['lifecycle']
        summary['lifecycle'] = dict(mode='productive_observation' if productive else 'entrypoint_disposable',
            start='entrypoint_fresh_trainer_state',
            warmup_steps=life['warmup_steps'], window_steps=life['window_steps'], horizon_steps=life['horizon_steps'],
            cycle_steps=life['cycle_steps'], observed_steps=life['discarded_steps'], stopped_at='cycle_boundary',
            observation_wall_us=max(1, observer.observation_wall_ns // 1000))
        raw = encoded(summary)
        require(rng_capture is not None and rng_capture.sha256 is not None, invalid('profile_binding_mismatch'))
        require(train_begin is not None and train_begin_facts == facts, invalid('profile_binding_mismatch'))
        local = encoded(dict(schema='akavion.profile-local.v3', status='COMPLETE', runtime_version='0.8.0',
            profile_id=profile_id, candidate_sha256=digest(raw), entrypoint_sha256=context.source_sha,
            native=before['native'], rng_snapshot_sha256=rng_capture.sha256))
        _rng.load(context.directory, decoded(local), prefix='' if productive else '.')
        native.module().check_profile(local, raw)
        prefix = '' if productive else '.'
        candidate_sha256 = write(context.directory / (prefix + 'summary.candidate.json'), raw, 8192)
        guards_sha256 = write(context.directory / (prefix + 'profile-guards.json'), dict(
            schema='akavion.profile-guards.v1', profile_binding_sha256=digest(local),
            construction=before, realized=initial, realized_train_begin=train_begin,
            realized_semantics=facts, callbacks=callbacks))
        trial = dict(before)
        trial.pop('sdk_files_sha256')
        trial.pop('entrypoint_sha256')
        trial['runtime_files_sha256'] = admitted_sources
        trial.update(factory_sha256=context.source_sha, realized_semantics=facts,
                     original_kwargs=original_kwargs, effective_config={'values': before['effective_config']},
                     run_binding=initial)
        trial_sha256 = write(context.directory / (prefix + 'profile-trial.json'), dict(schema='akavion.profile-trial-local.v1',
            status='COMPLETE', runtime_version='0.8.0', profile_id=profile_id, candidate_sha256=digest(raw),
            profile_binding_sha256=digest(local), record=trial))
        local_sha256 = write(context.directory / (prefix + 'profile-local.json'), local, 8192)
        if productive:
            context.profile_status = 'complete'
        return dict(candidate_sha256=candidate_sha256, guards_sha256=guards_sha256,
                    trial_sha256=trial_sha256, local_sha256=local_sha256)

    observer = Observation(*context.observe_steps, 'host_async', productive=productive,
                           on_window=publish if productive else None)
    cls = observed_trainer_class(root)
    if sync_mode == weight_sync.OUT_OF_PLACE:
        cls = weight_sync.trainer_class(cls)
    def construct():
        nonlocal trainer, facts, initial, callbacks, rng_capture
        trainer = cls(**kwargs, observer=observer)  # Exactly one framework constructor.
        weight_sync.install(trainer, sync_mode)
        setup['trainer_init_us'] = (time.perf_counter_ns() - start) // 1000
        context.observer = observer

        def attach():
            nonlocal facts, initial, callbacks, expected_callbacks, rng_capture
            require(fused_lm_head_installed(trainer), unsupported('fused_lm_head_not_installed'))
            if not productive:
                profile.check_callbacks(callback_policy, trainer)
            facts = realized(trainer, before)
            initial = run_binding(trainer, facts)
            callbacks = callback_facts(trainer)
            observer.attach(trainer)
            observer.static_profile = profile.candidate_startup(trainer, observer, facts, profile_id, setup)
            trainer.add_callback(observer.callback())
            trainer.add_callback(train_begin_binding())
            rng_capture = _rng.callback(trainer, context.directory, profile_id=profile_id,
                entrypoint_sha256=context.source_sha, native=before['native'], productive=productive)
            trainer.add_callback(rng_capture)
            expected_callbacks = tuple(trainer.callback_handler.callbacks)
        observer.measure(attach)
        return trainer

    def train_begin_binding():
        from transformers import TrainerCallback

        class Binding(TrainerCallback):
            def on_train_begin(self, args, state, control, **_):
                # Trainer.train() may align model.config special tokens before on_train_begin,
                # so the runtime's train-begin check needs a binding observed at that boundary.
                nonlocal train_begin, train_begin_facts
                require(state.global_step == 0, invalid('profile_binding_mismatch'))
                train_begin_facts = realized(trainer, before)
                train_begin = run_binding(trainer, train_begin_facts)
        return Binding()

    callback_policy = None if productive else profile.callback_policy()
    trainer = facts = initial = callbacks = expected_callbacks = rng_capture = None
    train_begin = train_begin_facts = None
    return construct, lambda: publish(observer)


def load(directory):
    local = read(directory / 'profile-local.json', 8192)
    candidate = read(directory / 'summary.candidate.json', 8192)
    native.module().check_profile(local, candidate)
    _rng.load(directory, decoded(local))
    guards = decoded(read(directory / 'profile-guards.json', 16 << 20))
    require(guards['schema'] == 'akavion.profile-guards.v1' and
            guards['profile_binding_sha256'] == digest(local), invalid('profile_binding_mismatch'))
    return local, candidate, guards


def check_construction(guards, actual):
    require(actual == guards['construction'], invalid('profile_binding_mismatch'))


def check_realized(guards, trainer, construction, boundary='realized', *, strict=False):
    facts = realized(trainer, construction, strict=strict)
    require(boundary in ('realized', 'realized_train_begin') and boundary in guards
            and facts == guards['realized_semantics'] and run_binding(trainer, facts) == guards[boundary],
            invalid('realized_binding_mismatch'))
    return facts
