"""Fresh factory-built productive training and shared live-prefix guards.

No planner, network client, resume or server-supplied code. Customer Python is
trusted, transitive imports are unbound. Static compatibility is checked at
startup; execution sequencing remains monitored. This is not a sandbox or
continuous mutation detection.
"""
import argparse
import os
from pathlib import Path
import signal
import time

from . import __version__, pins, profile, qualify, replay, rescore_fusion as fusion
from .events import EventLog, sanitize
from . import native
from .grpo import OFFLINE_ENV, fused_lm_head_installed
from .replay_io import bounded_json, canonical, fields, read_bytes, read_json, sha
from .status import Refusal, invalid, require, unsupported

OPERATIONAL = frozenset(('output_dir', 'logging_dir', 'report_to', 'push_to_hub'))


def runtime_sources():
    return {name.split('/', 1)[1]: digest for name, digest in native.source_files().items()
            if name.startswith('akavion_runtime/')}


def config(args):
    # Unlike replay, use_vllm is correctness relevant and is NOT excluded.
    return sanitize({k:v for k,v in args.to_dict().items() if k not in OPERATIONAL})


def run_binding(trainer, facts):
    result = qualify.realized(trainer, facts)
    result['config'] = config(trainer.args)
    return result


def monitor_binding(trainer, *, strict=False):
    result = dict(config=config(trainer.args),
        live_fields=sanitize({k:getattr(trainer,k,None) for k in (*qualify.LIVE_FIELDS,'use_vllm','vllm_importance_sampling_correction')}),
        model_config=sanitize(trainer.model.config.to_dict()),
        semantics=profile.semantic_facts(trainer.model, strict=strict),
        adapter_configs=qualify.typed_config({k:v.to_dict() for k,v in getattr(trainer.model,'peft_config',{}).items()}),
        active_adapters=qualify.typed_config(getattr(trainer.model,'active_adapters',None))
            if getattr(trainer.model,'peft_config',{}) else None)
    # Hooks on the constructed trainer/model, not just the pinned ROOT.
    result['hooks'] = [(name, getattr(type(trainer), name), getattr(getattr(type(trainer),name),'__code__',None))
        for name in ('compute_loss','training_step','_generate_and_score_completions','_compute_loss','_get_per_token_logps_and_entropies')]
    result['instance_hooks'] = tuple((name,getattr(trainer,name),getattr(getattr(trainer,name),'__code__',None)) for name in
        ('compute_loss','training_step','_generate_and_score_completions','_compute_loss','_get_per_token_logps_and_entropies'))
    # Baseline preserves main's four-registry binding. Only composed requires
    # the stricter deterministic/microbatch-invariant attachment contract.
    hook_slots = profile.MODEL_HOOK_SLOTS + profile.MODEL_HOOK_OPTION_SLOTS if strict else profile.BASELINE_HOOK_SLOTS
    result['model_hooks'] = tuple((name,type(module),getattr(module,'forward'),
        getattr(getattr(module,'forward'),'__code__',None),
        (profile.hook_registry_binding(module, hook_slots),
         profile.execution_binding(getattr(module, '_is_full_backward_hook', None))) if strict else
        tuple((slot, tuple((key, value, getattr(value, '__code__', None))
                         for key, value in getattr(module, slot, {}).items())) for slot in hook_slots))
        for name,module in trainer.model.named_modules())
    if strict:
        modules = tuple(trainer.model.named_modules())
        classes = dict.fromkeys(type(module) for _, module in modules)
        names = {cls: profile.callable_class_names(cls) for cls in classes}
        result['model_execution'] = tuple((name, profile.execution_binding(module.forward),
            profile.module_shadow_binding(module, names[type(module)]),
            id(getattr(module, '_compiled_call_impl', None))) for name, module in modules)
        result['call_paths'] = tuple((cls, profile.module_call_binding(cls)) for cls in classes)
        result['tensors'] = profile.tensor_attachment_binding(trainer.model)
        result['global_hooks'] = profile.global_hook_binding()
        result['neftune'] = profile.neftune_binding(trainer)
    result['rewards'] = tuple((f,getattr(f,'__code__',None)) for f in trainer.reward_funcs)
    result['callbacks'] = tuple((cb,type(cb),tuple((name,getattr(type(cb),name),getattr(getattr(type(cb),name),'__code__',None))
        for name in dir(type(cb)) if name.startswith('on_'))) for cb in trainer.callback_handler.callbacks)
    return result


def construct(o, strategy, output, base=None, wrap=None, *, disposable=False, session=None):
    """Pins/source checks precede factory/model load. No live __class__ assignment."""
    native.module()
    if session is not None: strategy = session.strategy()
    prof = read_json(o.profile_local,o.expect_profile_sha256,16*2**20)
    native.checked_profile(prof)
    os.environ.update(OFFLINE_ENV)
    pins.verify_environment(False)
    import torch, trl
    from transformers import Trainer
    from trl.trainer.grpo_trainer import GRPOTrainer as pinned
    root = base or trl.GRPOTrainer
    source = 'runtime_observation' if root is pinned else 'test_scaffold'
    snapshot = profile.live_snapshot(trl,torch,Trainer)
    callbacks = profile.callback_policy()
    runtime = runtime_sources()
    prof = read_json(o.profile_local,o.expect_profile_sha256,16*2**20)
    require(prof['schema']=='akavion.profile-local.v1' and prof['status']=='COMPLETE'
            and prof['runtime_version']==__version__, invalid('profile_binding_mismatch'))
    pr=prof['record']
    require(runtime==pr['runtime_files_sha256'], invalid('runtime_source_changed'))
    require(o.expect_factory_sha256==pr['factory_sha256'], invalid('factory_source_changed'))
    inputs=profile.load_factory(o.factory,o.expect_factory_sha256)
    profile.check_snapshot(snapshot); profile.check_callbacks(callbacks); profile.validate_inputs(inputs)
    original=dict(inputs.grpo_config)
    require('resume_from_checkpoint' not in original, unsupported('trainer_checkpoint_resume_unsupported'))
    require(sanitize(original)==pr['original_kwargs'], invalid('stale_config'))
    kwargs=dict(original,output_dir=str(output))
    if disposable:
        kwargs.update(report_to=[],push_to_hub=False)
    args=trl.GRPOConfig(**kwargs)
    require(config(args)=={k:v for k,v in pr['effective_config']['values'].items() if k not in OPERATIONAL}, invalid('stale_config'))
    environment=pins.verify_environment(bool(args.use_vllm))
    require(environment==pr['environment'], invalid('environment_binding_mismatch'))
    require(qualify.source_bindings(snapshot)==pr['live_sites'], invalid('live_backend_modified'))
    require(not args.use_vllm or args.vllm_mode=='colocate', unsupported('vllm_server_mode_unsupported'))
    facts=profile.semantic_facts(inputs.model)
    require(facts==pr['preconstruction_semantics'], invalid('profile_binding_mismatch'))
    cls = fusion.trainer_class(root, source=pinned) if strategy=='rescore_fusion' else root
    if wrap: cls=wrap(cls)
    trainer=cls(model=inputs.model,processing_class=inputs.processing_class,train_dataset=inputs.train_dataset,
        reward_funcs=list(inputs.reward_funcs),args=args,peft_config=inputs.peft_config,eval_dataset=inputs.eval_dataset)
    require(fused_lm_head_installed(trainer), unsupported('fused_lm_head_not_installed'))
    profile.check_snapshot(snapshot); profile.check_callbacks(callbacks,trainer)
    facts['stochastic_forward'] |= fusion.stochastic_forward(trainer.model)
    facts['architecture']=profile.semantic_facts(trainer.model)['architecture']
    require(facts==pr['realized_semantics'], invalid('profile_binding_mismatch'))
    require(trainer.accelerator.num_processes==1 and trainer.accelerator.device.type in ('cpu','cuda'), unsupported('multi_process_unsupported'))
    require(run_binding(trainer,facts)==pr.get('run_binding'), invalid('realized_binding_mismatch'))
    if strategy=='rescore_fusion':
        require(not facts['custom_forward_semantics'] and not facts['stochastic_forward'] and facts['architecture']=='dense',
                unsupported('rescore_fusion_guard_failed'))
        require(not fusion.static_reasons(trainer,pinned), unsupported('rescore_fusion_guard_failed'))
    return trainer,snapshot,callbacks,runtime,source


class Monitor:
    def __init__(self,trainer,o,snapshot,callbacks,runtime,session,events=None):
        self.trainer,self.o,self.snapshot,self.callbacks,self.runtime,self.events=trainer,o,snapshot,callbacks,runtime,events
        self.session=session
        self.overhead_ns=0
        self.binding=None
        self.startup_us=0

    @property
    def completed(self): return self.session.snapshot()[0]

    @property
    def partial(self): return self.session.snapshot()[1]

    def check_startup(self):
        before=time.perf_counter_ns()
        try:
            profile.check_snapshot(self.snapshot); profile.check_callbacks(self.callbacks)
            with self.o.factory.open('rb') as factory:
                data=factory.read(2**20+1)
            require(len(data)<=2**20 and sha(data)==self.o.expect_factory_sha256, invalid('factory_source_changed'))
            require(runtime_sources()==self.runtime, invalid('runtime_source_changed'))
            native.checked_profile(read_json(self.o.profile_local,self.o.expect_profile_sha256,16*2**20))
            require(monitor_binding(self.trainer)==self.binding, invalid('runtime_guard_drift'))
        finally:
            self.overhead_ns+=time.perf_counter_ns()-before

    def callback(self,started,activation_upper_us,prefix=None,step_observer=None,activation_start_uptime_us=None):
        from transformers import TrainerCallback
        m=self
        class Guard(TrainerCallback):
            def on_train_begin(self,args,state,control,**kwargs):
                m.binding=monitor_binding(m.trainer)
                m.startup_us=((time.clock_gettime_ns(getattr(time,'CLOCK_BOOTTIME',time.CLOCK_MONOTONIC))//1000-activation_start_uptime_us)
                    if activation_start_uptime_us is not None else (time.perf_counter_ns()-started)//1000)
                facts=dict(global_step=state.global_step,horizon=state.max_steps,configured_horizon=args.max_steps,startup_us=m.startup_us,prefix=None)
                if prefix:
                    facts['prefix']=dict(warmup_steps=prefix['warmup_steps'],window_steps=prefix['window_steps'],
                        eval_on_start=args.eval_on_start,save_strategy=args.save_strategy,eval_strategy=args.eval_strategy,
                        save_steps=state.save_steps,eval_steps=state.eval_steps)
                native.transition(m.session.begin(__import__('json').dumps(facts)))
                m.check_startup()
            def on_step_begin(self,args,state,control,**kwargs):
                native.transition(m.session.step_begin(state.global_step))
                if prefix and state.global_step==prefix['warmup_steps']:
                    fence(m.trainer); prefix['started']=time.perf_counter_ns(); prefix['guard_start_ns']=m.overhead_ns
            def on_pre_optimizer_step(self,args,state,control,**kwargs):
                native.transition(m.session.pre_optimizer(state.global_step))
            def on_step_end(self,args,state,control,**kwargs):
                native.transition(m.session.step_end(state.global_step))
                if step_observer: step_observer(m.trainer)
                if m.events: m.events.emit('optimizer_step',completed=m.completed)
                if prefix and m.completed==prefix['warmup_steps']+prefix['window_steps']:
                    fence(m.trainer); prefix['elapsed_ns']=time.perf_counter_ns()-prefix['started']
                    prefix['guard_window_ns']=m.overhead_ns-prefix['guard_start_ns']
                    require(not(control.should_save or control.should_evaluate),unsupported('save_or_eval_in_live_prefix'))
                    control.should_training_stop=True
        return Guard()


def fence(trainer):
    if trainer.accelerator.device.type=='cuda':
        import torch
        torch.cuda.synchronize(trainer.accelerator.device)


def execute(o,base=None):
    started=time.perf_counter_ns()
    os.umask(0o077)
    monitor=events=session=None
    success=False; reason='backend_exception'; source='test_scaffold'
    # No native authority was obtained on this failure path; the supervisor refuses
    # absent/malformed typed records conservatively. Never run a Python control fallback.
    record=dict(status='refused_before_update',reason=reason,last_completed_optimizer_step=0,partial_state=False)
    try:
        manifest_bytes=read_bytes(o.manifest,o.expect_manifest_sha256,8192)
        manifest=bounded_json(manifest_bytes,8192)
        profile_bytes=read_bytes(o.profile_local,o.expect_profile_sha256,16*2**20)
        prof=bounded_json(profile_bytes,16*2**20)
        session=native.admit(o,prof,manifest_bytes,profile_bytes)
        require(manifest['strategy']==o.strategy and manifest['profile_sha256']==o.expect_profile_sha256
                and manifest['factory_sha256']==o.expect_factory_sha256,invalid('training_manifest'))
        events=EventLog(o.run_dir/'events.jsonl',max_bytes=8*2**20,overflow='truncate')
        trainer,snapshot,callbacks,runtime,source=construct(o,o.strategy,o.run_dir/'trainer-output',base,session=session)
        require(trainer.args.max_steps==manifest['horizon_steps'],invalid('stale_horizon'))
        monitor=Monitor(trainer,o,snapshot,callbacks,runtime,session,events)
        trainer.add_callback(monitor.callback(started,manifest['activation_upper_us'],activation_start_uptime_us=manifest['activation_start_uptime_us']))
        trainer.train()
        success=True;reason=None
    except Refusal as e: reason=e.reason
    except BaseException as e:
        reason='interrupted' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'backend_exception'
    finally:
        if session is not None:
            metadata=dict(source=source,monitor_overhead_ns=monitor.overhead_ns if monitor else 0,
                fallback_batches=getattr(getattr(monitor.trainer,'rescore_fusion',None),'fallback_batches',0) if monitor else 0,
                event_log_dropped_events=events.dropped_events if events else 0,event_log_dropped_bytes=events.dropped_bytes if events else 0,
                all_in_host_wall_us=(time.perf_counter_ns()-started)//1000)
            try:
                if events: events.close()
                record=native.finalize(session,success,reason,metadata,o.run_dir/'training-local.json')
            except BaseException:
                # Record failure/panic terminates, never resumes. No forged successful snapshot.
                record=dict(status='failed_partial',reason='native_record_failed_unknown_partial',last_completed_optimizer_step=0,partial_state=True)
        else:
            record['reason']=reason
    return record


def options(parser):
    for name in ('factory','profile-local','run-dir','candidate'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('factory','profile'):
        parser.add_argument('--expect-'+name+'-sha256',required=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument('--request',type=Path,required=True)
    parser.add_argument('--response',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--expect-manifest-sha256',required=True)
    parser.add_argument('--strategy',choices=('baseline','rescore_fusion'),required=True)
    o=parser.parse_args(argv)
    for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGQUIT):
        signal.signal(sig,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    status_fd=os.dup(1)
    os.dup2(2,1)
    try:
        record=execute(o)
        status={k:record[k] for k in ('status','last_completed_optimizer_step','partial_state')}
        os.write(status_fd,canonical(status)+b'\n')
        return 0 if record['status']=='complete' else 4
    finally: os.close(status_fd)

if __name__=='__main__': raise SystemExit(main())
