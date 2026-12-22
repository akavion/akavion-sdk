"""Private bridge from a supervised script invocation to the existing collectors."""
from copy import deepcopy
import os
from pathlib import Path
import re
import sys

from akavion_runtime import live_trial, native, profile, qualify, rescore_fusion, composed, weight_sync
from akavion_runtime.checked_train import runtime_sources
from akavion_runtime.events import sanitize
from akavion_runtime.grpo import fused_lm_head_installed
from akavion_runtime.status import Refusal, invalid, require, unsupported
from . import ACTIVE, _distributed_launch
from . import _profile
from ._files import checked_dir, decoded, encoded, entrypoint_hash, read, write


TRIAL_STATUS_FD = None
ALLOWED_KWARGS = {'args', 'model', 'processing_class', 'train_dataset', 'reward_funcs', 'peft_config', 'eval_dataset'}
PROFILE_REASONS = {'entrypoint_trial_contract', 'trial_side_effects_unsupported', 'trial_trainer_kwargs_unsupported',
                   'profile_exceeds_horizon', 'save_or_eval_in_profile_range', 'partial_window',
                   'profile_binding_mismatch', 'runtime_source_changed', 'entrypoint_source_changed',
                   'unsupported_stack', 'trainer_checkpoint_resume_unsupported', 'window_not_cycle_aligned',
                   'profile_callbacks_unsupported', 'fused_lm_head_not_installed', 'explicit_grpo_config_required',
                   'vllm_server_mode_unsupported', 'multi_process_unsupported', 'artifact_io',
                   'weight_sync_mode_unsupported', 'weight_sync_source_changed',
                   'weight_sync_adapter_unsupported', 'weight_sync_layer_unsupported',
                   'weight_sync_tied_storage_unsupported', 'weight_sync_execution_unsupported',
                   'weight_sync_frozen_drift', 'weight_sync_mode_mismatch'}


def _private_error_class(directory, error):
    """Opt-in local classification only; never an exception message or traceback."""
    if os.environ.get('AKAVION_PRIVATE_DIAGNOSTICS') != 'class_only_v1':
        return
    try:
        cls = type(error)
        label = lambda value: re.sub(r'[^A-Za-z0-9_.<>]', '?', str(value))[:128]
        write(directory / '.profile-error-class.json', dict(
            schema='akavion.profile-error-class.v1', exception_module=label(cls.__module__),
            exception_type=label(cls.__qualname__)), 1024)
    except Exception:
        # Diagnostics cannot replace the original refusal or make it successful.
        pass


def invoke_trial(function, args, kwargs, contract_path, metric_ids, eval_ids, *, weight_sync=weight_sync.UPSTREAM):
    raw = read(contract_path, 16384)
    contract = decoded(raw)
    if (set(contract) != {'schema', 'kind', 'entrypoint_sha256', 'profile_dir', 'args'}
            or TRIAL_STATUS_FD is None
            or contract['schema'] != 'akavion.entrypoint-trial.v1'
            or contract['kind'] not in ('profile', 'qualify', 'live')):
        raise invalid('entrypoint_trial_contract')
    source = Path(function.__code__.co_filename).absolute()
    require(entrypoint_hash(source) == contract['entrypoint_sha256'], invalid('entrypoint_source_changed'))
    cls = ProfileTrial if contract['kind'] == 'profile' else Trial
    worker = cls(contract, source, metric_ids, eval_ids)
    worker.weight_sync = weight_sync
    token = ACTIVE.set(worker)
    try:
        from ._routing import entrypoint
        with entrypoint(function, "trl") as routed:
            routed(*args, **kwargs)
        raise invalid('akavion_trial_trainer_missing')
    finally:
        ACTIVE.reset(token)


class TrialContext:
    def __init__(self, contract, source, metric_ids, eval_ids):
        self.contract, self.source = contract, source
        self.source_sha = contract['entrypoint_sha256']
        self.metric_ids, self.eval_ids = metric_ids, eval_ids
        self.completed = 0
        self.constructed = False
        self.directory = checked_dir(contract['profile_dir'])

    def record_step(self, completed):
        self.completed = max(self.completed, completed)

    def record_eval(self, _item):
        """Validate explicit pre-construction eval calls without exporting them from a trial."""

    def consume(self, kwargs):
        try:
            code = self.collect(kwargs)
        except BaseException:
            code = 4
        # The collectors have published their owned records and flushed their
        # status. The customer function cannot catch this or continue after train.
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(code)

    @staticmethod
    def inputs_from(args, kwargs):
        require(not (kwargs.keys() - ALLOWED_KWARGS), unsupported('trial_trainer_kwargs_unsupported'))
        require(not args.report_to and not args.push_to_hub, unsupported('trial_side_effects_unsupported'))
        rewards = kwargs['reward_funcs']
        if not isinstance(rewards, (list, tuple)):
            rewards = (rewards,)
        return profile.ProfileInputs(model=kwargs['model'], processing_class=kwargs.get('processing_class'),
            train_dataset=kwargs['train_dataset'], reward_funcs=tuple(rewards), grpo_config=sanitize(args.to_dict()),
            peft_config=kwargs.get('peft_config'), eval_dataset=kwargs.get('eval_dataset'))


class ProfileTrial(TrialContext):
    def collect(self, kwargs):
        status = dict(schema='akavion.entrypoint-profile-status.v1', status='incomplete',
                      reason='backend_exception', records=None)
        try:
            profile_id, warmup, window, timing, argv_sha = self.contract['args']
            self.observe_steps = int(warmup), int(window)
            require(re.fullmatch('[0-9a-f]{32}', profile_id) and re.fullmatch('[0-9a-f]{64}', argv_sha)
                    and 1 <= self.observe_steps[0] <= 16 and 1 <= self.observe_steps[1] <= 64
                    and timing == 'host-async', invalid('entrypoint_trial_contract'))
            require(not _distributed_launch(), unsupported('unsupported_stack'))
            root, snapshot = _profile.pinned_root()
            args = _profile.kwargs_and_config(root, kwargs)
            inputs = self.inputs_from(args, kwargs)
            profile.validate_inputs(inputs)
            require(args.world_size == 1 and args.dataloader_num_workers == 0, unsupported('unsupported_stack'))
            require(args.resume_from_checkpoint is None, unsupported('trainer_checkpoint_resume_unsupported'))
            construct, publish = _profile.prepare_observer(self, root, snapshot, kwargs, disposable_id=profile_id)
            trainer = construct()
            trainer.train()
            status.update(status='complete', reason=None, records=publish())
        except Refusal as error:
            if error.reason in PROFILE_REASONS:
                status['reason'] = error.reason
        except Exception as error:
            _private_error_class(self.directory, error)
        os.write(TRIAL_STATUS_FD, encoded(status) + b'\n')
        os.close(TRIAL_STATUS_FD)
        return 0 if status['status'] == 'complete' else 4


class Trial(TrialContext):
    def __init__(self, contract, source, metric_ids, eval_ids):
        super().__init__(contract, source, metric_ids, eval_ids)
        self.local, self.candidate, self.guards = _profile.load(self.directory)
        self.kwargs = None

    def collect(self, kwargs):
        self.kwargs = kwargs
        handler = qualify.main if self.contract['kind'] == 'qualify' else live_trial.main
        return handler(self.contract['args'], entrypoint=self, status_fd=TRIAL_STATUS_FD)

    def inputs(self):
        root, snapshot = _profile.pinned_root()
        args = _profile.kwargs_and_config(root, self.kwargs)
        inputs = self.inputs_from(args, self.kwargs)
        before = _profile.preconstruction(args, self.kwargs['model'], snapshot, self.contract['entrypoint_sha256'],
                                         getattr(self, 'weight_sync', weight_sync.UPSTREAM))
        _profile.check_construction(self.guards, before)
        return inputs

    def arguments(self, values):
        args = deepcopy(self.kwargs['args'])
        for name in ('use_vllm', 'output_dir'):
            if name in values:
                setattr(args, name, values[name])
        # Explicit operations that could write outside the disposable arm.
        args.logging_dir = str(Path(args.output_dir) / 'logs')
        return args

    def sources(self):
        return _profile.entrypoint_sources()

    def live_session(self, options, raw):
        return native.module().pilot_live_session(self.local, self.candidate, raw, options.strategy,
            self.contract['entrypoint_sha256'], native.binding()['artifact_sha256'])

    def live_construct(self, options, wrap, session):
        inputs = self.inputs()
        profile.validate_inputs(inputs)
        root, snapshot = _profile.pinned_root()
        policy = profile.callback_policy()
        args = self.arguments(dict(output_dir=str(options.run_dir / 'trainer-output')))
        from .trl import _selected_trainer
        cls = _selected_trainer(root, session.strategy())
        sync_mode = getattr(self, 'weight_sync', weight_sync.UPSTREAM)
        if sync_mode == weight_sync.OUT_OF_PLACE:
            cls = weight_sync.trainer_class(cls)
        trainer = wrap(cls)(model=inputs.model, processing_class=inputs.processing_class,
            train_dataset=inputs.train_dataset, reward_funcs=list(inputs.reward_funcs), args=args,
            peft_config=inputs.peft_config, eval_dataset=inputs.eval_dataset)
        weight_sync.install(trainer, sync_mode)
        profile.check_snapshot(snapshot)
        profile.check_callbacks(policy, trainer)
        require(fused_lm_head_installed(trainer) and trainer.accelerator.num_processes == 1,
                unsupported('unsupported_stack'))
        _profile.check_realized(self.guards, trainer, self.guards['construction'])
        if session.strategy() == 'composed_exact':
            from .trl import _check_composed
            _check_composed(trainer, root, self.guards)
        if session.strategy() == 'rescore_fusion':
            require(not rescore_fusion.static_reasons(trainer, root), unsupported('rescore_fusion_guard_failed'))
        return trainer, snapshot, policy, runtime_sources(), 'runtime_observation'
