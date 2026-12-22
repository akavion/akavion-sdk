"""One actual live-prefix arm. Tokens/rewards/state hashes remain private.

Generation and reward functions are reexecuted. Each arm uses original horizon
and fresh factory. Local comparisons cover observed work AND all-step state;
seeds alone are never treated as work parity. Test roots remain test_scaffold.
"""
import argparse
import os
from pathlib import Path
import signal
import time

from . import __version__, checked_train as train, profile, qualify, replay
from .replay_io import Store, bounded_json, canonical, fields, read_bytes, read_json, sha
from .status import Refusal, invalid, require, unsupported


def contract(value, *, entrypoint=False):
    if entrypoint and value.get('schema') == 'akavion.live-contract.v3':
        fields(value, ('schema', 'trial_id', 'worker_id', 'profile_sha256', 'report_sha256',
                       'warmup_steps', 'window_steps', 'entrypoint_reexecution', 'max_private_bytes'))
        require(value['entrypoint_reexecution'] == 'acknowledged', invalid('live_contract'))
        for key in ('trial_id', 'worker_id'):
            require(type(value[key]) is str and len(value[key]) == 32
                    and all(c in '0123456789abcdef' for c in value[key]), invalid('live_contract'))
        for key, lo, hi in (('warmup_steps', 1, 16), ('window_steps', 1, 64),
                            ('max_private_bytes', 2**20, 256*2**20)):
            require(type(value[key]) is int and lo <= value[key] <= hi, invalid('live_contract'))
        return value
    ack = 'entrypoint_reexecution' if entrypoint else 'factory_reward_reexecution'
    schema = 'akavion.live-contract.v2' if entrypoint else 'akavion.live-contract.v1'
    fields(value,('schema','trial_id','profile_sha256','report_sha256','warmup_steps','window_steps',
                  'pairs',ack,'max_private_bytes'))
    require(value['schema']==schema and value[ack]=='acknowledged',invalid('live_contract'))
    for key,lo,hi in (('warmup_steps',1,16),('window_steps',1,64),('pairs',3,8),('max_private_bytes',2**20,256*2**20)):
        require(type(value[key]) is int and lo<=value[key]<=hi,invalid('live_contract'))
    return value


def fingerprint(value):
    """Local-only identity, never included in a public artifact."""
    import torch
    if isinstance(value,torch.Tensor):
        return [str(value.dtype),list(value.shape),sha(replay.tensor_bytes(value))]
    if isinstance(value,dict): return {k:fingerprint(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [fingerprint(v) for v in value]
    require(value is None or type(value) in (str,bool,int,float),unsupported('live_work_type'))
    return value


def compact_scalars(scalars):
    """Preserve every optimizer step in a bounded local-only identity."""
    return dict(global_step=scalars['global_step'],learning_rates=scalars['learning_rates'],
                optimizer_steps_sha256=sha(canonical(scalars['optimizer_steps'])))


def execute(o,base=None, *, entrypoint=None):
    if o.strategy == 'composed_exact':
        require(entrypoint is not None, invalid('live_contract'))
        return execute_composed(o, entrypoint)
    started=time.perf_counter_ns()
    os.umask(0o077)
    record=dict(schema='akavion.live-arm-local.v1',runtime_version=__version__,status='incomplete',source='test_scaffold',
        reason='backend_exception',strategy=o.strategy,work=[],trajectory=[],fused_batches=0,fused_forwards=0,fallback_batches=0,observer_ns=0,observer_total_ns=0)
    session=m=None
    try:
        contract_bytes=read_bytes(o.contract,o.expect_contract_sha256,4096)
        c=contract(bounded_json(contract_bytes,4096), entrypoint=entrypoint is not None)
        from . import native
        profile_bytes=read_bytes(o.profile_local,o.expect_profile_sha256,16*2**20)
        prof=bounded_json(profile_bytes,16*2**20)
        public= o.public_profile.read_bytes()
        session=(native.live_session(o,prof,public,profile_bytes,contract_bytes) if entrypoint is None
                 else entrypoint.live_session(o, contract_bytes))
        sources = train.runtime_sources() if entrypoint is None else entrypoint.sources()
        if entrypoint is not None:
            require(sources == prof['record']['runtime_files_sha256'], invalid('runtime_source_changed'))
        record.update(contract_sha256=o.expect_contract_sha256,profile_local_sha256=o.expect_profile_sha256,
            factory_sha256=o.expect_factory_sha256,runtime_files_sha256=sources)
        # The native runtime owns the parent trial root; charge every arm, copied profile,
        # bounded launcher log and record against ONE campaign byte budget.
        store=Store(o.run_dir.parent,c['max_private_bytes'],reserved=2**20)
        total=c['warmup_steps']+c['window_steps']
        prefix=dict(warmup_steps=c['warmup_steps'],window_steps=c['window_steps'])
        def observed_since(before):
            elapsed=time.perf_counter_ns()-before
            record['observer_total_ns']+=elapsed
            if 'started' in prefix and 'elapsed_ns' not in prefix:
                record['observer_ns']+=elapsed
        def wrap(root):
            class Work(root):
                def _calculate_rewards(self,*args,**kwargs):
                    result=super()._calculate_rewards(*args,**kwargs)
                    before=time.perf_counter_ns()
                    record['work'].append(dict(rewards=fingerprint(result)))
                    observed_since(before)
                    return result
                def _generate_and_score_completions(self,*args,**kwargs):
                    result=super()._generate_and_score_completions(*args,**kwargs)
                    keys=('prompt_ids','prompt_mask','completion_ids','completion_mask','advantages','sampling_per_token_logps','num_items_in_batch')
                    before=time.perf_counter_ns()
                    record['work'].append({k:fingerprint(result[k]) for k in keys if k in result})
                    observed_since(before)
                    return result
            return Work
        if entrypoint is None:
            trainer,snapshot,callbacks,runtime,source=train.construct(o,o.strategy,o.run_dir/'trainer-output',base,wrap=wrap,disposable=True,session=session)
        else:
            trainer,snapshot,callbacks,runtime,source=entrypoint.live_construct(o, wrap, session)
        record['source']=source
        record['initial']=replay.model_identity(trainer.model)
        def at_step(t):
            before=time.perf_counter_ns()
            try:
                store.check_budget()
                import torch
                tensors,scalars=replay.state_tensors(t)
                require(all(bool(torch.isfinite(v).all()) for v in (*tensors.values(),*t.model.parameters(),*t.model.buffers())),unsupported('live_nonfinite_state'))
                record['trajectory'].append(dict(model=replay.model_identity(t.model),optimizer=replay.state_identity(tensors),scalars=compact_scalars(scalars)))
            finally:
                observed_since(before)
        m=train.Monitor(trainer,o,snapshot,callbacks,runtime,session)
        trainer.add_callback(m.callback(started,86_400_000_000,prefix=prefix,step_observer=at_step))
        trainer.train()
        m.check()
        if entrypoint is not None:
            require(entrypoint.sources() == sources, invalid('runtime_source_changed'))
        require(m.completed==total and not m.partial and prefix.get('elapsed_ns',0)>0,unsupported('partial_live_prefix'))
        counters=getattr(trainer,'rescore_fusion',None)
        if counters:
            expected_forwards=total*trainer.args.gradient_accumulation_steps
            expected_batches=expected_forwards//trainer.args.steps_per_generation
            record['hook_coverage_complete']=(counters.fused_forwards==expected_forwards
                and counters.fused_batches==expected_batches and counters.metric_batches==expected_batches
                and counters.rollout_batches==expected_batches and counters.fallback_batches==0)
            record.update(fused_batches=counters.fused_batches,fused_forwards=counters.fused_forwards,
                          fallback_batches=counters.fallback_batches)
        store.check_budget()
        record.update(status='complete',reason=None,window_ns=prefix['elapsed_ns'],steps=m.completed,
            monitor_overhead_ns=m.overhead_ns,horizon_steps=trainer.args.max_steps)
        record['observer_ns']+=prefix['guard_window_ns']
        record['observer_total_ns']+=m.overhead_ns
    except Refusal as e: record['reason']=e.reason
    except BaseException as e: record['reason']='interrupted' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'backend_exception'
    finally:
        if session is not None:
            metadata=dict(source=record['source'],monitor_overhead_ns=m.overhead_ns if m else 0,
                fallback_batches=record['fallback_batches'],event_log_dropped_events=0,event_log_dropped_bytes=0,
                all_in_host_wall_us=(time.perf_counter_ns()-started)//1000)
            try:
                terminal=native.finalize(session,record['status']=='complete',record['reason'],metadata,o.run_dir/'training-local.json')
                record['native_state']=terminal
                if terminal['status']!='complete': record['status']='incomplete'
            except BaseException:
                record['status']='incomplete'
                record['native_record_error']='native_record_failed_unknown_partial'
                if record['reason'] is None: record['reason']='native_record_failed_unknown_partial'
        record['all_in_host_wall_us']=(time.perf_counter_ns()-started)//1000
        profile.write_private(o.run_dir/'live-arm-local.json',record,limit=2**20)
    return record


def execute_composed(o, entrypoint):
    """One candidate-only prefix, including FIRST_WINDOW and actual generated rewards."""
    from . import native
    from akavion import _coverage
    started = time.perf_counter_ns()
    os.umask(0o077)
    session = monitor = trainer = None
    reason, success, nonfinite, source = 'backend_exception', False, False, 'test_scaffold'
    coverage = None
    terminal = None
    try:
        raw = read_bytes(o.contract, o.expect_contract_sha256, 4096)
        c = contract(bounded_json(raw, 4096), entrypoint=True)
        require(c['schema'] == 'akavion.live-contract.v3', invalid('live_contract'))
        local = read_bytes(o.profile_local, o.expect_profile_sha256, 16 * 2**20)
        prof = bounded_json(local, 16 * 2**20)
        native.checked_profile(prof)
        public_raw = read_bytes(o.public_profile, c['profile_sha256'], 8192)
        public = bounded_json(public_raw, 8192)
        sources = entrypoint.sources()
        require(sources == prof['record']['runtime_files_sha256'], invalid('runtime_source_changed'))
        session = entrypoint.live_session(o, raw)
        store = Store(o.run_dir.parent, c['max_private_bytes'], reserved=2**20)
        trainer, snapshot, callbacks, runtime, source = entrypoint.live_construct(o, lambda cls: cls, session)
        total = c['warmup_steps'] + c['window_steps']
        prefix = dict(warmup_steps=c['warmup_steps'], window_steps=c['window_steps'])
        def finite(t):
            nonlocal nonfinite
            store.check_budget()
            import torch
            tensors, _ = replay.state_tensors(t)
            observed = all(bool(torch.isfinite(v).all())
                           for v in (*tensors.values(), *t.model.parameters(), *t.model.buffers()))
            nonfinite |= not observed
            require(observed, unsupported('live_nonfinite_state'))
        monitor = train.Monitor(trainer, o, snapshot, callbacks, runtime, session)
        trainer.add_callback(monitor.callback(started, 3_600_000_000, prefix=prefix, step_observer=finite))
        trainer.train()
        monitor.check()
        require(entrypoint.sources() == sources, invalid('runtime_source_changed'))
        require(monitor.completed == total and not monitor.partial and prefix.get('elapsed_ns', 0) > 0,
                unsupported('partial_live_prefix'))
        success, reason = True, None
    except Refusal as error:
        reason = error.reason
    except BaseException as error:
        reason = 'interrupted' if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'backend_exception'
    finally:
        if session is not None:
            completed, partial = session.snapshot()
            coverage = _coverage.snapshot(trainer, completed, finished=success and not partial, nonfinite=nonfinite)
            try:
                coverage_complete = _coverage.publish(o.run_dir, coverage)
                terminal = native.finalize(session, success, reason, dict(source=source,
                    composed_counters_complete=coverage_complete, monitor_overhead_ns=monitor.overhead_ns if monitor else 0,
                    fallback_batches=(sum(coverage['counts']['pinned_batches'].values())
                                      + sum(coverage['counts']['pinned_windows'].values())) if coverage['counts'] else 0,
                    event_log_dropped_events=0, event_log_dropped_bytes=0,
                    all_in_host_wall_us=max(1, (time.perf_counter_ns() - started) // 1000)),
                    o.run_dir / 'training-local.json')
            except BaseException:
                success, reason = False, 'native_record_failed_unknown_partial'
        complete = (success and terminal is not None and terminal['status'] == 'complete'
                    and coverage is not None and coverage['status'] == 'complete')
        if complete:
            evidence = dict(schema='akavion.live-prefix.v2', trial_id=c['trial_id'],
                profile_sha256=c['profile_sha256'], report_sha256=c['report_sha256'], created_at=int(time.time()),
                source=source, scope='actual_generation_rewards_and_runtime_composed_hook_prefix_candidate_only',
                validation='cpu_tested_only_cuda_vllm_unvalidated_no_outcome', attestation='self_reported',
                runtime=__version__, stack=public['stack'], device=public['device'],
                gradient_checkpointing=public['method']['gradient_checkpointing'], warmup_steps=c['warmup_steps'],
                window_steps=c['window_steps'], horizon_steps=public['lifecycle']['horizon_steps'],
                all_in_host_wall_us=max(1, (time.perf_counter_ns() - started) // 1000), complete=True,
                counters=_coverage.public_counts(coverage))
            record = dict(schema='akavion.live-arm-local.v2', runtime_version=__version__,
                          worker_id=c['worker_id'], native=native.binding(), evidence=evidence)
        else:
            # Failed workers have no public evidence projection. The supervisor keeps
            # this terminal refusal and never substitutes synthetic observations.
            record = dict(schema='akavion.live-arm-failure-local.v1', status='incomplete',
                          reason='composed_prefix_incomplete', terminal_recorded=terminal is not None)
        profile.write_private(o.run_dir / 'live-arm-local.json', record, limit=16384)
    return record


def main(argv=None, *, entrypoint=None, status_fd=None):
    parser=argparse.ArgumentParser(description=__doc__)
    train.options(parser)
    parser.add_argument('--public-profile',type=Path,required=True)
    parser.add_argument('--contract',type=Path,required=True)
    parser.add_argument('--expect-contract-sha256',required=True)
    parser.add_argument('--strategy',choices=('baseline','rescore_fusion','composed_exact'),required=True)
    o=parser.parse_args(argv)
    for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGQUIT): signal.signal(sig,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    if status_fd is None:
        status_fd=os.dup(1)
    os.dup2(2,1)
    try:
        r=execute(o, entrypoint=entrypoint)
        complete = r.get('status') == 'complete' or r.get('evidence', {}).get('complete') is True
        os.write(status_fd,canonical(dict(status='complete' if complete else r.get('status', 'incomplete')))+b'\n')
        return 0 if complete else 4
    finally: os.close(status_fd)

if __name__=='__main__': raise SystemExit(main())
