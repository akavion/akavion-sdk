"""Internal Slice A worker: records produced != qualification.

Invoke only as ``python -P -m akavion_runtime.qualify`` with explicit role,
arm, kernels and timed arguments. No customer command, admission, selection,
export or PASS evaluator exists here. Slice B must supply the native boundary.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import marshal
import os
from pathlib import Path
import re
import signal
import time

from . import __version__, composed, pins, profile, replay, rescore_fusion as fusion, row_packing, weight_sync
from .events import sanitize
from .grpo import OFFLINE_ENV, fused_lm_head_installed
from .replay_io import Store, JSON_LIMIT, bounded_json, canonical, fields, read_json, sha
from .status import Refusal, invalid, require, unsupported

EXCLUDED_CONFIG = frozenset({'output_dir', 'logging_dir', 'report_to', 'push_to_hub', 'use_vllm'})
# Audited reductions in pinned TRL def29c3 _compute_loss: equal-size
# microbatches preserve these objectives over the reals when rows move.
PERMUTATION_INVARIANT_LOSSES = ('grpo', 'dr_grpo', 'dapo', 'luspo')
LOG_LIMIT = 65536
LIVE_FIELDS = ('num_iterations', 'beta', 'loss_type', 'temperature', 'epsilon_low', 'epsilon_high',
               'importance_sampling_level', 'vllm_importance_sampling_mode',
               'vllm_importance_sampling_clip_min', 'vllm_importance_sampling_clip_max',
               '_entropy_bonus_enabled', 'entropy_coef', 'use_adaptive_entropy', 'top_entropy_quantile',
               'aux_loss_enabled', 'off_policy_mask_threshold')
SCOPE = dict(region='local_fixed_work_update_region', generation='recorded_tokens_not_reexecuted',
             rewards='advantages_recorded_rewards_not_reexecuted', rollout_hook='not_exercised_by_replay',
             long_horizon='not_evaluated', outcome='not_evaluated', implementation_validation='cpu_tested_only',
             weight_sync='peft_merge_unmerge_mirror_only_no_engine_sync')


def contract(data):
    # v2 has unsigned integer tokens only. Preserve opaque customer JSON elsewhere.
    # In particular JSON -0 must not be normalized into a permitted allowance.
    def integer(token):
        require(not token.startswith('-'), invalid('contract_integer'))
        return int(token)
    def floating(_):
        raise invalid('contract_integer')
    value = fields(bounded_json(data, 4096), ('schema','bundle','experimental_opt_in','numerics',
        'timing_pairs','warmup_steps','window_steps','factory_reexecution','max_private_bytes','retain_private_replay'))
    require(value['schema'] == 'akavion.qualification-contract.v2', invalid('contract_schema'))
    json.loads(data, parse_int=integer, parse_float=floating)
    bundle = value['bundle']
    require(bundle in ('controls_only','rescore_fusion','row_packing','composed')
            and type(value['experimental_opt_in']) is bool
            and value['experimental_opt_in'] == (bundle in ('row_packing','composed')), invalid('contract_bundle'))
    n = fields(value['numerics'], ('method','floor_factor_milli','allowance_ppb'))
    require(n['method'] in ('deterministic_replay','native_floor','bitwise'), invalid('contract_numerics'))
    if n['method'] == 'bitwise':
        require(n['floor_factor_milli'] is None and n['allowance_ppb'] is None, invalid('contract_numerics'))
    else:
        require(type(n['floor_factor_milli']) is int and 1000 <= n['floor_factor_milli'] <= 10000
                and type(n['allowance_ppb']) is int and 0 <= n['allowance_ppb'] <= 100_000_000, invalid('contract_numerics'))
    for key,lo,hi in (('warmup_steps',1,16),('window_steps',1,64),('max_private_bytes',2**20,256*2**30)):
        require(type(value[key]) is int and lo <= value[key] <= hi, invalid('contract_bounds'))
    pairs = value['timing_pairs']
    require(type(pairs) is int and (pairs == 0 or 3 <= pairs <= 8)
            and (bundle != 'controls_only' or pairs == 0), invalid('contract_timing'))
    require(value['factory_reexecution'] == 'acknowledged' and type(value['retain_private_replay']) is bool,
            invalid('contract_factory_ack'))
    return value


def effective(args):
    return sanitize({k:v for k,v in args.to_dict().items() if k not in EXCLUDED_CONFIG})


def envelope(args, facts, inputs, trainer=None):
    require(args.loss_type in PERMUTATION_INVARIANT_LOSSES and args.top_entropy_quantile == 1.0
            and args.entropy_coef == 0 and not args.use_adaptive_entropy
            and (trainer is None or (not trainer._entropy_bonus_enabled
                 and trainer.top_entropy_quantile == 1.0
                 and trainer.loss_type in PERMUTATION_INVARIANT_LOSSES)),
            unsupported('qualification_envelope_permutation_variant_objective'))
    checks = [(args.beta == 0, 'beta'), (not args.sync_ref_model,'sync_ref_model'),
        (args.num_iterations == 1,'num_iterations'),
        (args.steps_per_generation == args.gradient_accumulation_steps,'generation_geometry'),
        (not args.fp16,'fp16'), (args.optim in ('adamw_torch','adamw_torch_fused'),'optimizer'),
        (not args.use_vllm or args.vllm_mode == 'colocate','engine_mode'),
        (not facts['custom_forward_semantics'],'custom_forward'),
        (not facts['stochastic_forward'],'stochastic_forward'), (facts['architecture'] == 'dense','routed_architecture'),
        (inputs.eval_dataset is None,'evaluation'), (not args.use_liger_kernel,'custom_loss'),
        (not args.torch_compile and not args.use_transformers_paged
         and not args.use_transformers_continuous_batching,'custom_execution'),
        (args.neftune_noise_alpha is None,'stochastic_forward'),
        (not args.use_vllm or args.vllm_tensor_parallel_size == 1,'engine_multi_device')]
    model = inputs.model.get_base_model() if hasattr(inputs.model, 'get_base_model') else inputs.model
    checks += [(model.config.model_type in ('qwen2','qwen3','llama','mistral','gemma'),'model_family')]
    if trainer is not None:
        checks += [(trainer.accelerator.num_processes == 1,'multi_process'),
            (trainer.accelerator.device.type in ('cpu','cuda'),'device'),
            (getattr(trainer.accelerator,'scaler',None) is None,'grad_scaler'),
            (not getattr(trainer,'tools',None),'tools'),
            (not getattr(trainer,'forward_kwargs',{}),'forward_kwargs')]
    for ok, reason in checks:
        require(ok, unsupported('qualification_envelope_'+reason))


def applicability(trainer, bundle, root):
    if bundle == 'controls_only':
        return None
    reasons = fusion.static_reasons(trainer, root)
    if reasons:
        return reasons[0]
    if bundle in ('row_packing','composed'):
        try:
            row_packing.check_trainer(trainer)
        except Refusal as refusal:
            return refusal.detail or refusal.reason
        if bundle == 'composed':
            return composed.static_reason(trainer, root)
    return None


def binding_mismatches(binding, expected, *, entrypoint=False):
    """Compare raw bindings, projecting only the entrypoint worker's two local paths.

    Raw records/carriers and generic factory comparison remain unchanged.
    Field presence, types and all other binding values remain exact.
    """
    mismatches = {key for key in binding if binding[key] != expected[key]}
    if entrypoint:
        actual, held = binding.get('original_kwargs'), expected.get('original_kwargs')
        paths = ('output_dir', 'logging_dir')
        if (not isinstance(actual, dict) or not isinstance(held, dict) or actual.keys() != held.keys()
                or not all(type(value.get(key)) is str for value in (actual, held) for key in paths)):
            mismatches.add('original_kwargs')
        elif ({key: val for key, val in actual.items() if key not in paths}
              == {key: val for key, val in held.items() if key not in paths}):
            mismatches.discard('original_kwargs')
    return mismatches


def sentinel_reward(completions, **kwargs):
    raise unsupported('replay_rewards_called')


def source_bindings(snapshot):
    return {f'{getattr(obj,"__name__",type(obj).__name__)}.{name}':
            [sha(marshal.dumps(code, 2)) if code is not None else 'native' for _,code in chain]
            for obj,name,chain in snapshot}


def typed_config(value):
    """Normalize known set-valued PEFT configuration fields without object reprs."""
    if isinstance(value,dict):
        require(all(isinstance(k,str) for k in value), unsupported('configuration_type_unsupported'))
        return {k:typed_config(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,set,frozenset)):
        items = sorted(value) if isinstance(value,(set,frozenset)) else value
        return [typed_config(v) for v in items]
    require(value is None or isinstance(value,(str,bool,int,float)), unsupported('configuration_type_unsupported'))
    canonical(value)  # refuses nonfinite configuration values
    return value


def realized(trainer, facts):
    import torch
    from peft import PeftModel
    model = trainer.model
    return dict(config=effective(trainer.args), semantics=facts,
        live_fields=sanitize(dict({k:getattr(trainer,k,None) for k in LIVE_FIELDS},
            accelerator_num_processes=trainer.accelerator.num_processes,
            grad_scaler_present=getattr(trainer.accelerator,'scaler',None) is not None,
            tools_present=bool(getattr(trainer,'tools',None)),
            forward_kwargs_present=bool(getattr(trainer,'forward_kwargs',{})),
            use_apex=bool(getattr(trainer,'use_apex',False)),
            is_deepspeed_enabled=bool(getattr(trainer,'is_deepspeed_enabled',False)),
            is_fsdp_enabled=bool(getattr(trainer,'is_fsdp_enabled',False)),
            accelerator_mixed_precision=trainer.accelerator.mixed_precision,
            accelerator_distributed_type=trainer.accelerator.distributed_type.value)),
        model_config=sanitize(model.config.to_dict()),
        adapters=dict(configs=typed_config({k:v.to_dict() for k,v in getattr(model,'peft_config',{}).items()}),
                      active=typed_config(model.active_adapters) if isinstance(model,PeftModel) else None,
                      module_state=typed_config({n:{k:getattr(m,k) for k in
                        ('_disable_adapters','merged_adapters','active_adapter','scaling','use_dora') if hasattr(m,k)}
                        for n,m in model.named_modules() if hasattr(m,'lora_A')})),
        initial_state=replay.model_identity(model), threads=torch.get_num_threads(),
        device=dict(kind=trainer.accelerator.device.type,training_device=str(trainer.accelerator.device),
                    visible_devices=torch.cuda.device_count() if trainer.accelerator.device.type == 'cuda' else 0,
                    physical_identity='not_observed',coverage='single_process_single_training_device',
                    model=torch.cuda.get_device_name(trainer.accelerator.device) if trainer.accelerator.device.type == 'cuda' else 'cpu'))


class Lifecycle:
    def __init__(self, trainer, c, timed, capture, before_train):
        self.trainer, self.c, self.timed, self.capture = trainer,c,timed,capture
        self.before_train = before_train
        self.initial = self.started = self.elapsed = None
        self.steps, self.rng_checks, self.schedule = 0,0,[]
        self.window_kinds, self.measured_packed = [], None
        self.packed_before_step = self.packed_before_window = 0

    def packed(self):
        if self.capture:
            return None
        counters = getattr(self.trainer,'akavion_row_packing',None)
        if counters is None:
            counters = getattr(self.trainer,'composed_exact',None)
        return None if counters is None else counters.packed_windows

    def callback(self):
        from transformers import TrainerCallback
        life = self
        total = life.c['warmup_steps']+life.c['window_steps']
        def fence():
            if life.trainer.accelerator.device.type == 'cuda':
                import torch
                torch.cuda.synchronize(life.trainer.accelerator.device)
        class Guard(TrainerCallback):
            def refuse_activity(self,state,control):
                require(not (control.should_save or control.should_evaluate), unsupported('save_or_eval_in_replay_range'))
            def on_train_begin(self,args,state,control,**kwargs):
                require(total < state.max_steps, unsupported('qualification_exceeds_horizon'))
                require(not args.eval_on_start, unsupported('save_or_eval_in_replay_range'))
                for strategy,interval in ((args.save_strategy,state.save_steps),(args.eval_strategy,state.eval_steps)):
                    require(strategy != 'epoch' and not (strategy == 'steps' and 0 < interval <= total),
                            unsupported('save_or_eval_in_replay_range'))
                life.before_train()
            def on_step_begin(self,args,state,control,**kwargs):
                require(state.global_step == life.steps, invalid('replay_policy_step'))
                if not life.capture and not life.timed:
                    life.initial = replay.rng_digest(life.trainer.accelerator.device)
                    life.packed_before_step = life.packed()
                if state.global_step == life.c['warmup_steps']:
                    life.packed_before_window = life.packed()
                if life.timed and state.global_step == life.c['warmup_steps']:
                    fence(); life.started = time.perf_counter_ns()
            def on_step_end(self,args,state,control,**kwargs):
                if life.timed and state.global_step == total:
                    fence(); life.elapsed = time.perf_counter_ns()-life.started
                # Boundary counters are read before/after the measured interval,
                # with per-window observations only in untimed numerical arms.
                packed = life.packed() if not life.timed or state.global_step == total else None
                if state.global_step == total and packed is not None:
                    life.measured_packed = packed-life.packed_before_window
                if not life.timed and packed is not None:
                    delta = packed-life.packed_before_step
                    require(delta in (0,1), invalid('packing_window_count'))
                    life.window_kinds.append('packed' if delta else 'ordinary')
                if not life.capture and not life.timed:
                    require(life.initial == replay.rng_digest(life.trainer.accelerator.device),
                            unsupported('update_path_consumes_rng'))
                    life.rng_checks += 1
                # Timed workers intentionally have no per-step observers/state reads.
                if not life.timed:
                    life.schedule.append(dict(step=state.global_step, lr=life.trainer.lr_scheduler.get_last_lr()))
                life.steps += 1
                self.refuse_activity(state,control)
                if state.global_step == total:
                    control.should_training_stop = True
            def on_epoch_end(self,args,state,control,**kwargs):
                self.refuse_activity(state,control)
        return Guard()


def validate_options(o,c):
    require(o.role in ('capture','reference','repeat','permuted','candidate','timing'), invalid('worker_role'))
    require(re.fullmatch('[a-z0-9-]{1,40}',o.arm) and o.factory.is_absolute(), invalid('worker_arguments'))
    require((o.arm == 'capture') == (o.role == 'capture')
            and (o.arm == 'reference') == (o.role == 'reference')
            and o.arm != 'origin', invalid('worker_arm'))
    require(o.kernels in ('deterministic','native') and type(o.timed) is bool, invalid('worker_arguments'))
    expected = 'native' if c['numerics']['method'] == 'native_floor' else 'deterministic'
    require(o.kernels == ('native' if o.timed else expected), invalid('worker_kernels'))
    require((o.role == 'timing') == o.timed and (not o.timed or c['timing_pairs'] > 0), invalid('worker_timing'))
    require((o.role == 'permuted') == (o.seed is not None)
            and (o.seed is None or 0 <= o.seed < 2**63), invalid('worker_permutation'))
    require(o.arm_kind in ('baseline','candidate') and (o.role not in ('capture','reference','repeat','permuted') or o.arm_kind == 'baseline')
            and (o.role != 'candidate' or o.arm_kind == 'candidate')
            and (c['bundle'] != 'controls_only' or (o.arm_kind == 'baseline' and not o.timed)), invalid('worker_arm'))
    for value in (o.expect_contract_sha256,o.expect_profile_sha256,o.expect_factory_sha256):
        require(re.fullmatch('[0-9a-f]{64}',value or ''), invalid('worker_hash'))


WORKER_FIELDS = frozenset(('schema','runtime_version','role','arm','status','reason','scope','qualification','exportable',
    'source','factory_reexecution','factory_builds','optimizer_steps','kernels','timed','arm_kind',
    'contract_sha256','profile_sha256','profile_id','runtime_files_sha256','factory_us','trainer_init_us',
    'cuda_free_before_init','uses_engine','correction','binding','realized_semantics','applicability','initial',
    'origin','startup_us','training_us','final_identity','state','scalars','schedule','rng_checks','diagnostics',
    'coverage','timing','state_identity','obligations','final_state_health','manifest_sha256','fidelity','comparison','capture_sha256',
    'reference_sha256','kernel_state','kernel_state_after','permutation_seed','window_kinds',
    'primary_reason','record_error','exception_type','worker_wall_us','qualification_packages'))


def worker_record(value, role):
    require(type(value) is dict and set(value) <= WORKER_FIELDS
            and value.get('schema') == 'akavion.runtime.qualify-worker.v0'
            and value.get('runtime_version') == __version__ and value.get('role') == role
            and value.get('arm') == role and value.get('status') == 'COMPLETE'
            and value.get('qualification') is False and value.get('exportable') is False
            and value.get('source') in ('runtime_observation','test_scaffold'), invalid('worker_record_schema'))
    required = {'initial','state','scalars','contract_sha256','profile_sha256','applicability','final_identity'}
    required |= {'origin','manifest_sha256','uses_engine','correction'} if role == 'capture' else {'capture_sha256','fidelity'}
    require(required <= set(value), invalid('worker_record_schema'))
    fields(value['scalars'], ('global_step','learning_rates','optimizer_steps'))
    fields(value['initial'], ('config','semantics','live_fields','model_config','adapters','initial_state','threads','device'))
    fields(value['applicability'], ('status','reason'))
    return value


def execute(o, base=None, *, entrypoint=None):
    """One worker only. ``base`` is a Python-test seam, never a CLI/env option.

    Source comes from the ROOT identity before any controlled wrappers/factory.
    Unknown roots always record test_scaffold and are never exportable later.
    """
    started = time.perf_counter_ns()
    record = dict(schema='akavion.runtime.qualify-worker.v0', runtime_version=__version__,
        role=o.role, arm=o.arm, status='INCOMPLETE', reason=None, scope=SCOPE,
        qualification=False, exportable=False, source='test_scaffold',
        factory_reexecution='acknowledged', factory_builds=0, optimizer_steps=0,
        kernels=o.kernels, timed=o.timed, arm_kind=o.arm_kind)
    store = None
    try:
        sync_mode = getattr(entrypoint, 'weight_sync', weight_sync.UPSTREAM)
        sync_binding = weight_sync.declaration(sync_mode)
        if sync_mode == weight_sync.OUT_OF_PLACE:
            record['scope'] = dict(SCOPE, weight_sync=weight_sync.MIRROR_SCOPE)
        os.umask(0o077)
        require(o.contract.is_file() and o.contract.stat().st_size <= 4096, invalid('contract_size'))
        raw = o.contract.read_bytes()
        require(sha(raw) == o.expect_contract_sha256, invalid('artifact_hash_mismatch'))
        c = contract(raw)
        record['obligations'] = dict(finite_backward='sampled_by_probe_not_proved'
            if c['bundle'] in ('row_packing','composed') else 'not_applicable')
        validate_options(o,c)
        store = Store(o.run_dir,c['max_private_bytes'],reserved=JSON_LIMIT+LOG_LIMIT)
        store.mkdir('workers'); store.mkdir('states')
        require(not store.path(f'workers/{o.arm}.json').exists(), invalid('worker_not_fresh'))
        # Contract is frozen before capture; later workers consume these exact bytes.
        if o.role == 'capture':
            store.write('contract.json',raw)
        else:
            require(store.path('contract.json').read_bytes() == raw, invalid('contract_changed'))
        os.environ.update(OFFLINE_ENV)
        if o.kernels == 'deterministic':
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        environment = pins.verify_environment(False)
        for package,version in (('safetensors','0.8.0'),('numpy','2.3.5')):
            require(pins.installed_version(package) == version, unsupported('qualification_dependency_pin'))
        record['qualification_packages'] = {name:pins.installed_version(name) for name in ('safetensors','numpy')}
        import torch, trl
        from transformers import Trainer
        from trl.trainer.grpo_trainer import GRPOTrainer as pinned_root
        root = base or trl.GRPOTrainer
        record['source'] = 'runtime_observation' if root is pinned_root else 'test_scaffold'
        if o.kernels == 'deterministic':
            torch.use_deterministic_algorithms(True)
        snapshot = profile.live_snapshot(trl,torch,Trainer)
        callbacks = profile.callback_policy()

        def sources():
            if entrypoint is not None:
                return entrypoint.sources()
            return {p.name:sha(p.read_bytes()) for p in sorted(Path(__file__).parent.glob('*.py'))}

        runtime = sources()
        prof = read_json(o.profile_local, o.expect_profile_sha256,16*2**20)
        expected_profile_schema = 'akavion.profile-local.v1' if entrypoint is None else 'akavion.profile-trial-local.v1'
        require(prof['schema'] == expected_profile_schema and prof['status'] == 'COMPLETE'
                and prof['runtime_version'] == __version__, invalid('profile_binding_mismatch'))
        record.update(contract_sha256=o.expect_contract_sha256, profile_sha256=o.expect_profile_sha256,
                      profile_id=prof['profile_id'], runtime_files_sha256=runtime)
        from . import native
        native.checked_profile(prof)
        before = time.perf_counter_ns()
        inputs = profile.load_factory(o.factory,o.expect_factory_sha256) if entrypoint is None else entrypoint.inputs()
        record['factory_builds'] = 1
        profile.check_snapshot(snapshot); profile.check_callbacks(callbacks); profile.validate_inputs(inputs)
        record['factory_us'] = (time.perf_counter_ns()-before)//1000
        pre = profile.semantic_facts(inputs.model)
        kwargs = dict(inputs.grpo_config)
        require('resume_from_checkpoint' not in kwargs or
                (entrypoint is not None and kwargs['resume_from_checkpoint'] is None),
                unsupported('trainer_checkpoint_resume_unsupported'))
        kwargs.update(output_dir=str(store.path(f'out-{o.arm}')),report_to=[],push_to_hub=False)
        original_args = trl.GRPOConfig(**kwargs) if entrypoint is None else entrypoint.arguments(kwargs)
        envelope(original_args,pre,inputs)
        if original_args.use_vllm:
            environment = pins.verify_environment(True)
        binding = dict(factory_sha256=o.expect_factory_sha256, original_kwargs=sanitize(dict(inputs.grpo_config)),
            effective_config=effective(original_args), environment=environment, runtime_files_sha256=runtime, native=native.binding(),
            live_sites=source_bindings(snapshot), preconstruction_semantics=pre)
        binding.update(sync_binding)
        pr = prof['record']
        expected_profile = {k: pr[k] for k in binding if k != 'effective_config'}
        expected_profile['effective_config'] = {k:v for k,v in pr['effective_config']['values'].items() if k not in EXCLUDED_CONFIG}
        mismatches = binding_mismatches(binding, expected_profile, entrypoint=entrypoint is not None)
        reason = 'stale_config' if o.role != 'capture' and mismatches and mismatches <= {'original_kwargs','effective_config'} else 'profile_binding_mismatch'
        require(not mismatches, invalid(reason))
        capture = None
        reference = None
        manifest = []
        diagnostics = dict(windows=0, rows_moved=0, nonzero_advantage_rows=0, first_rescore_max_abs=None)
        if o.role == 'capture':
            store.mkdir('capture')
            cls = replay.recorder_class(root,store,manifest)
            args = original_args
            rewards = list(inputs.reward_funcs)
        else:
            require(o.expect_capture_sha256 is not None, invalid('capture_binding_required'))
            capture = worker_record(read_json(store.path('workers/capture.json'),o.expect_capture_sha256),'capture')
            require(capture['status'] == 'COMPLETE' and capture['applicability']['status'] == 'applicable'
                    and capture['contract_sha256'] == o.expect_contract_sha256
                    and capture['profile_sha256'] == o.expect_profile_sha256
                    and capture['source'] == record['source'], invalid('capture_binding_mismatch'))
            record['capture_sha256'] = o.expect_capture_sha256
            if o.role not in ('reference','timing'):
                require(o.expect_reference_sha256 is not None, invalid('reference_binding_required'))
                reference = worker_record(read_json(store.path('workers/reference.json'),o.expect_reference_sha256),'reference')
                require(reference['contract_sha256'] == record['contract_sha256']
                        and reference['capture_sha256'] == o.expect_capture_sha256
                        and reference['profile_sha256'] == o.expect_profile_sha256
                        and reference['initial'] == capture['initial']
                        and reference['source'] == record['source'], invalid('inconsistent_reference'))
                record['reference_sha256'] = o.expect_reference_sha256
            manifest_record = read_json(store.path('capture/manifest.json'), capture['manifest_sha256'])
            fields(manifest_record,('schema','steps'))
            require(manifest_record['schema'] == 'akavion.capture.v0', invalid('private_schema'))
            manifest = manifest_record['steps']
            require(type(manifest) is list and len(manifest) == c['warmup_steps']+c['window_steps'], invalid('partial_capture'))
            args = (trl.GRPOConfig(**dict(kwargs,use_vllm=False)) if entrypoint is None else
                    entrypoint.arguments(dict(kwargs,use_vllm=False)))
            bundle = c['bundle'] if o.arm_kind == 'candidate' else 'controls_only'
            cls = replay.replaying_class(root,store,manifest,capture,bundle,o.seed,diagnostics)
            if bundle == 'rescore_fusion': cls = fusion.trainer_class(cls,source=pinned_root)
            elif bundle == 'row_packing': cls = row_packing.trainer_class(cls)
            elif bundle == 'composed': cls = composed.trainer_class(cls,source=pinned_root)
            rewards = [sentinel_reward for _ in inputs.reward_funcs]
        # No CUDA call for CPU factories. Untested pre-init CUDA guard only.
        if not args.use_cpu and torch.cuda.is_available():
            free,_ = torch.cuda.mem_get_info()
            record['cuda_free_before_init'] = free
            if capture and capture.get('cuda_free_before_init') is not None:
                require(free >= .9*capture['cuda_free_before_init'], unsupported('device_memory_not_released'))
        before = time.perf_counter_ns()
        if sync_mode == weight_sync.OUT_OF_PLACE:
            cls = weight_sync.trainer_class(cls)
        trainer = cls(model=inputs.model,processing_class=inputs.processing_class,train_dataset=inputs.train_dataset,
            reward_funcs=rewards,args=args,peft_config=inputs.peft_config,eval_dataset=inputs.eval_dataset)
        weight_sync.install(trainer, sync_mode, replay=o.role != 'capture')
        record['trainer_init_us'] = (time.perf_counter_ns()-before)//1000
        require(fused_lm_head_installed(trainer), unsupported('fused_lm_head_not_installed'))
        profile.check_snapshot(snapshot); profile.check_callbacks(callbacks,trainer)
        facts = dict(pre)
        facts['stochastic_forward'] |= fusion.stochastic_forward(trainer.model)
        facts['architecture'] = profile.semantic_facts(trainer.model)['architecture']
        require(facts == pr['realized_semantics'], invalid('profile_binding_mismatch'))
        envelope(original_args,facts,inputs,trainer)
        record.update(uses_engine=trainer.use_vllm,correction=trainer.vllm_importance_sampling_correction,
                      binding=binding, realized_semantics=facts)
        reason = applicability(trainer,c['bundle'],pinned_root)
        record['applicability'] = dict(status='not_applicable' if reason else 'applicable', reason=reason)
        if reason:
            record['status'] = 'COMPLETE'
            return record
        initial = realized(trainer,facts)
        record['initial'] = initial
        if capture:
            previous = capture['initial']
            require(initial['config'] == previous['config'] and initial['live_fields'] == previous['live_fields']
                    and initial['model_config'] == previous['model_config'] and initial['adapters'] == previous['adapters'], invalid('stale_config'))
            require(initial['initial_state'] == previous['initial_state'], invalid('stale_state'))
            require(initial['threads'] == previous['threads'], invalid('thread_count_changed'))
            require(initial['device'] == previous['device'], invalid('device_changed'))
        def at_begin():
            # Optimizer/scheduler exist, no update yet. Full-state work is startup cost.
            require(replay.model_identity(trainer.model) == initial['initial_state'], invalid('stale_state'))
            record['startup_us'] = (time.perf_counter_ns()-started)//1000
        life = Lifecycle(trainer,c,o.timed,o.role == 'capture',at_begin)
        trainer.add_callback(life.callback())
        record['kernel_state'] = dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                                      cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
        record['permutation_seed'] = o.seed
        require(o.kernels != 'deterministic' or record['kernel_state']['deterministic_algorithms'],
                unsupported('deterministic_kernels_disabled'))
        require(o.kernels != 'native' or not record['kernel_state']['deterministic_algorithms'],
                unsupported('native_kernels_enabled_determinism'))
        if o.role == 'capture':
            origin,_ = replay.state_tensors(trainer,initial=True)
            record['origin'] = store.tensors('states/origin.safetensors',origin)
        record['startup_us'] = (time.perf_counter_ns()-started)//1000
        before = time.perf_counter_ns()
        trainer.train()
        record['kernel_state_after'] = dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                                            cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
        require(record['kernel_state_after'] == record['kernel_state'], unsupported('kernel_state_changed'))
        record['training_us'] = (time.perf_counter_ns()-before)//1000
        record['optimizer_steps'] = int(trainer.state.global_step)
        require(life.steps == c['warmup_steps']+c['window_steps'] == trainer.state.global_step, unsupported('partial_replay'))
        native.checked_profile(prof)
        record['final_identity'] = replay.model_identity(trainer.model)
        if sync_mode == weight_sync.OUT_OF_PLACE:
            require(record['final_identity']['frozen'] == initial['initial_state']['frozen'],
                    invalid('weight_sync_frozen_drift'))
        tensors,scalars = replay.state_tensors(trainer)
        record['state_identity'] = replay.state_identity(tensors)
        record['final_state_health'] = dict(finite=all(bool(torch.isfinite(t).all()) for t in tensors.values()),
            trainable_digest=record['final_identity']['trainable'],
            observed='after_window',used_as_rng_guarded_numerics=not o.timed)
        record.update(state=store.tensors(f'states/{o.arm}.safetensors',tensors), scalars=scalars,
            schedule=life.schedule, rng_checks=life.rng_checks, diagnostics=diagnostics,
            window_kinds=life.window_kinds,
            coverage=replay.candidate_coverage(trainer,c['bundle'] if o.arm_kind == 'candidate' else 'controls_only',life.steps,life.measured_packed),
            timing=dict(window_ns=life.elapsed, clock='host_monotonic', fence='cuda_window_boundaries' if trainer.accelerator.device.type == 'cuda' else 'none_cpu',
                        gpu_time='not_measured', region='prelude_mirror_updates', rng_guarded_numerics=not o.timed))
        if o.role == 'capture':
            require(len(manifest) == life.steps, unsupported('partial_capture'))
            record['manifest_sha256'] = store.json('capture/manifest.json',dict(schema='akavion.capture.v0',steps=manifest))
        elif o.role == 'reference':
            record['fidelity'] = replay.compare(store,record['state'],capture['state'],capture['origin'],scalars,capture['scalars'],
                reference_file='states/reference.safetensors',other_file='states/capture.safetensors',origin_file='states/origin.safetensors')
            record['fidelity']['frozen_and_buffers_equal'] = all(record['final_identity'][k] == capture['final_identity'][k] for k in ('frozen','buffers'))
        elif not o.timed:
            record['comparison'] = replay.compare(store,reference['state'],record['state'],capture['origin'],reference['scalars'],scalars,
                reference_file='states/reference.safetensors',other_file=f'states/{o.arm}.safetensors',origin_file='states/origin.safetensors')
        if capture: record['capture_sha256'] = o.expect_capture_sha256
        record['status'] = 'COMPLETE'
    except Refusal as refusal:
        record['reason'] = refusal.reason
    except BaseException as exc:
        record['reason'] = ('interrupted' if isinstance(exc,(KeyboardInterrupt,SystemExit)) else
                            'deterministic_kernels_unavailable' if o.kernels == 'deterministic'
                            and isinstance(exc,RuntimeError) and 'deterministic' in str(exc).lower() else 'backend_exception')
        # No raw exception messages or customer data on the status channel.
        record['exception_type'] = type(exc).__name__
    finally:
        record['worker_wall_us'] = (time.perf_counter_ns()-started)//1000
        if store:
            try:
                store.reserved = LOG_LIMIT
                store.json(f'workers/{o.arm}.json',record)
            except BaseException:
                record['primary_reason'] = record['reason']
                record['record_error'] = 'worker_record_write_failed'
                record['status'],record['reason'] = 'INCOMPLETE','worker_record_write_failed'
    return record


class PrivateLog(io.TextIOBase):
    """Bound Python prints; native descriptor writes go only to the null device."""
    def __init__(self,path,store,limit=LOG_LIMIT):
        super().__init__()
        self.path,self.store,self.limit = path,store,limit
        self.written = 0
        self.buffer = bytearray()
        # vLLM temporarily dup/dup2s sys.stdout.fileno(). Never expose the saved
        # status pipe or an unbounded disk log through that interface.
        self._sink = open(os.devnull,'wb')
    def fileno(self):
        return self._sink.fileno()
    def close(self):
        try:
            sink = getattr(self,'_sink',None)
            if sink is not None: sink.close()
        finally:
            super().close()
    def write(self,text):
        self._checkClosed()
        data = str(text).encode(errors='replace')[:max(0,self.limit-self.written)]
        if data:
            self.buffer.extend(data)
            self.written += len(data)
        return len(text)
    def flush(self): pass
    def finish(self):
        self.store.reserved = 0
        self.store.write(str(self.path.relative_to(self.store.root)),bytes(self.buffer))
        self.buffer.clear()


def main(argv=None, *, entrypoint=None, status_fd=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('factory','contract','profile-local','run-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('factory','contract','profile','capture','reference'):
        parser.add_argument('--expect-'+name+'-sha256',required=name in ('factory','contract','profile'))
    parser.add_argument('--role',required=True,choices=('capture','reference','repeat','permuted','candidate','timing'))
    parser.add_argument('--arm',required=True)
    parser.add_argument('--arm-kind',required=True,choices=('baseline','candidate'))
    parser.add_argument('--kernels',required=True,choices=('native','deterministic'))
    parser.add_argument('--timed',required=True,choices=('yes','no'))
    parser.add_argument('--seed',type=int)
    o = parser.parse_args(argv); o.timed = o.timed == 'yes'
    for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGQUIT):
        signal.signal(sig,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        require(o.contract.stat().st_size <= 4096, invalid('contract_size'))
        c = contract(o.contract.read_bytes())
        store = Store(o.run_dir,c['max_private_bytes'],reserved=LOG_LIMIT); store.mkdir('workers')
        with PrivateLog(store.path(f'workers/{o.arm}.stderr'),store) as log:
            if status_fd is None:
                status_fd = os.dup(1)
            # Leave native descriptors on the sink through process exit, so delayed
            # libc/sys.__stdout__ flushes cannot reach the saved status pipe.
            with open(os.devnull,'wb') as sink:
                os.dup2(sink.fileno(),1); os.dup2(sink.fileno(),2)
            with redirect_stdout(log),redirect_stderr(log):
                record = execute(o) if entrypoint is None else execute(o, entrypoint=entrypoint)
            log.finish()
        status = {k:record.get(k) for k in ('status','reason','primary_reason','record_error','role','arm')}
        if not re.fullmatch('[a-z0-9-]{1,40}',str(status['arm'])): status['arm'] = None
    except BaseException:
        status = dict(status='INCOMPLETE',reason='worker_log_write_failed' if 'record' in locals() else 'worker_input_invalid',
                      primary_reason=(record.get('primary_reason') or record.get('reason')) if 'record' in locals() else None,
                      role=o.role,arm=None)
    line=canonical(dict(schema='akavion.runtime.qualify-status.v0',runtime_version=__version__,**status))+b'\n'
    if status_fd is not None:
        os.write(status_fd,line); os.close(status_fd)
    else:
        os.write(1,line)
    return 0 if status['status'] == 'COMPLETE' else 4


if __name__ == '__main__':
    raise SystemExit(main())
