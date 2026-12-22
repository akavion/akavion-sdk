"""Owner batching, replay and observation boundaries without an ML dependency."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'python'))
from akavion import _owner_usage as owner
from akavion._usage_aggregate import get_batcher, flush_local


class OwnerUsage(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.root.chmod(0o700)
        self.consent=patch('akavion._token_usage.export_consent',return_value=True)
        self.consent.start();self.addCleanup(self.consent.stop)
        self.inbox=owner.OwnerInbox(self.root,str(uuid4()),'slime_grpo',single_node=True)
        self.addCleanup(self.inbox.close)
        self.inbox.bind_origins(['http://127.0.0.1:1234'])

    def value(self,id='provider'):
        return dict(text='SECRET',meta_info=dict(id=id,prompt_tokens=10,completion_tokens=3,cached_tokens=7))

    def response(self,url='http://127.0.0.1:1234/generate'):
        return SimpleNamespace(request=SimpleNamespace(method='POST',url=url),status_code=200)

    def collect(self):
        events=[]
        self.inbox.drain(lambda counters,**kw: events.append((counters,kw)) or str(uuid4()))
        return events

    def test_high_volume_steps_remain_bounded_and_complete(self):
        records=[]
        for step in range(14):
            owner._observe_response(self.response(),[self.value(f'{step}:{i}') for i in range(1024)],self.inbox.descriptor)
            self.inbox.drain(lambda c,**kw: records.append(c) or str(uuid4()))
        self.assertEqual(sum(c['requests'] for c in records),14336)
        self.assertEqual(sum(c['input_tokens'] for c in records),143360)
        self.assertLess(len(records),200)
        self.assertFalse(list(self.inbox.pending.glob('*.json')))
        self.assertEqual(self.inbox.errors,0)

    def test_overlap_reordering_and_delivery_retries_do_not_recount(self):
        for ids in (('a','b'),('b','c'),('c','a','b')):
            owner._observe_response(self.response(),[self.value(i) for i in ids],self.inbox.descriptor)
        events=self.collect()
        self.assertEqual(sum(c['requests'] for c,_ in events),3)
        self.assertNotIn('SECRET',repr(events));self.assertNotIn('provider',repr(events))
        owner._observe_response(self.response(),self.value('a'),self.inbox.descriptor)
        self.assertEqual(self.collect(),[])

    def test_sealed_outage_batches_retry_identical_prepared_payload(self):
        batcher=get_batcher(self.inbox.descriptor)
        for i in range(11000): batcher.record({'input_tokens':2,'requests':1},identity=str(i),observed_at_unix_ms=1234)
        self.assertTrue(batcher.flush())
        before=list(self.inbox.pending.glob('*.json'))
        self.assertLess(len(before),100)
        attempted=[]
        self.inbox.drain(lambda c,**kw: attempted.append((c,kw)))
        delivered=self.collect()
        self.assertEqual(delivered[0],attempted[0])
        self.assertEqual(sum(c['requests'] for c,_ in delivered),11000)
        self.assertTrue(all(kw['observed_at_unix_ms']==1234 for _,kw in delivered))

    def test_corrupt_record_does_not_block_good_batch(self):
        p=self.inbox.pending/('0'*36+'.json');p.write_text('{');p.chmod(0o600)
        get_batcher(self.inbox.descriptor).record({'requests':1})
        events=self.collect()
        self.assertEqual(sum(c['requests'] for c,_ in events),1)
        self.assertEqual(len(list((self.inbox.directory/'quarantine').glob('*.json'))),1)
        self.assertGreater(self.inbox.errors,0)

    def test_unrelated_routes_skip_consent_and_descriptor_reads(self):
        with patch.object(owner,'read',side_effect=AssertionError('unrelated read')):
            owner._observe_response(self.response('http://elsewhere/status'),self.value(),self.inbox.descriptor)
        owner._observe_response(self.response('http://elsewhere/generate'),self.value(),self.inbox.descriptor)
        self.assertEqual(self.collect(),[])

    def test_consent_withdrawal_and_tombstone_stop_new_capture(self):
        with patch('akavion._token_usage.export_consent',return_value=False):
            owner._observe_response(self.response(),self.value(),self.inbox.descriptor)
        self.assertEqual(self.collect(),[])
        self.inbox.close()
        owner._observe_response(self.response(),self.value(),self.inbox.descriptor)
        self.assertFalse(list(self.inbox.pending.glob('*.json')))

    def test_string_setup_hook_resolves_and_calls_function(self):
        calls=[];mod=ModuleType('synthetic_owner_hook');mod.setup=lambda:calls.append('previous')
        with patch.dict(sys.modules,{'synthetic_owner_hook':mod}),patch.object(owner,'install_worker') as install:
            owner._setup(str(self.inbox.descriptor),'synthetic_owner_hook.setup')
        self.assertEqual(calls,['previous']);install.assert_called_once()

    def test_ray_setup_preserves_environment_and_named_callable(self):
        calls=[]
        def original(**kw):calls.append(kw)
        ray=SimpleNamespace(init=original)
        supplied={'worker_process_setup_hook':lambda:None,'env_vars':{'CUSTOM':'preserved'}}
        with owner.ray_owner_setup(ray,self.inbox):ray.init(runtime_env=supplied)
        hook=calls[0]['runtime_env']['worker_process_setup_hook']
        self.assertEqual(hook.__name__,'akavion_owner_usage_setup')
        self.assertEqual(calls[0]['runtime_env']['env_vars']['CUSTOM'],'preserved')
        self.assertIs(ray.init,original)
        self.assertIsNot(hook,supplied['worker_process_setup_hook'])

    def test_router_metadata_and_binding_failure_are_visible(self):
        actor=SimpleNamespace(servers={'default':SimpleNamespace(router_ip='127.0.0.1',router_port=4567)})
        monitor=SimpleNamespace(errors=0)
        ctx=SimpleNamespace(owner_usage=self.inbox,monitor=monitor)
        owner.bind_router(ctx,SimpleNamespace(sglang_router_ip=None,sglang_router_port=None),routers=owner.router_receipt(actor))
        self.assertIn('http://127.0.0.1:4567',json.loads(self.inbox.descriptor.read_bytes())['origins'])
        owner.bind_router(ctx,SimpleNamespace(sglang_router_ip=None,sglang_router_port=None))
        self.assertEqual(monitor.errors,1)
        self.assertEqual(monitor.setup_error,'engine_router_unavailable')

    def test_close_barrier_seals_memory_and_ledger_is_private(self):
        batcher=get_batcher(self.inbox.descriptor)
        batcher.record({'requests':1})
        self.inbox.close()
        self.assertFalse(list(self.inbox.directory.glob('worker-*.live')))
        events=self.collect()
        self.assertEqual(sum(c['requests'] for c,_ in events),1)
        self.assertEqual((self.inbox.directory/'identities.sqlite3').stat().st_mode&0o777,0o600)
        self.assertFalse(json.loads(self.inbox.descriptor.read_bytes())['active'])

    def test_original_timestamp_and_destination_recovery(self):
        from akavion._token_usage import pending_usage_records
        batcher=get_batcher(self.inbox.descriptor);batcher.record({'requests':1},observed_at_unix_ms=4444)
        self.assertTrue(batcher.flush())
        registration=self.root/'registration.json';registration.write_text(json.dumps(dict(framework='slime_grpo',emitter_id=str(uuid4()),consent_categories=['lifecycle','accounting'])));registration.chmod(0o600)
        client=SimpleNamespace(origin='https://api.example:443',org=str(uuid4()))
        pins=dict(endpoint_origin=client.origin,org_id=client.org)
        descriptor=self.inbox.descriptor.read_bytes()
        with patch('akavion._spool.upload_metadata',return_value=(self.inbox.base['run_id'],pins)):
            self.assertEqual(owner.recover_pending(self.root,client),1)
            self.assertEqual(owner.recover_pending(self.root,client),0)
        self.assertEqual(self.inbox.descriptor.read_bytes(),descriptor)
        event,=(self.root/'usage'/'pending').glob('*.json')
        self.assertEqual(json.loads(event.read_bytes())['observed_at_unix_ms'],4444)
        self.inbox.close()
        self.assertEqual(pending_usage_records(self.root),1)

    def test_capacity_failure_is_durable_and_visible(self):
        import time
        from akavion import _usage_aggregate as aggregate
        batcher=get_batcher(self.inbox.descriptor)
        with patch.object(aggregate,'MAX_MEMORY',0):
            self.assertFalse(batcher.record({'requests':1}))
        end=time.monotonic()+2
        while not list(self.inbox.directory.glob('loss-*.json')) and time.monotonic()<end: time.sleep(.01)
        self.assertTrue(list(self.inbox.directory.glob('loss-*.json')))
        self.collect()
        self.assertGreater(self.inbox.errors,0)

    def test_concurrent_coordinators_retire_each_prepared_batch_once(self):
        import threading
        batcher=get_batcher(self.inbox.descriptor)
        for i in range(1024): batcher.record({'requests':1},identity=str(i))
        self.assertTrue(batcher.flush())
        counts={};lock=threading.Lock()
        def accept(counters,**kwargs):
            with lock: counts[kwargs['observation_id']]=counters
            return str(uuid4())
        failures=[]
        def drain():
            try:self.inbox.drain(accept)
            except Exception as error:failures.append(error)
        threads=[threading.Thread(target=drain) for _ in range(2)]
        for thread in threads:thread.start()
        for thread in threads:thread.join()
        self.assertFalse(failures)
        self.assertEqual(sum(c['requests'] for c in counts.values()),1024)
        self.assertFalse(list(self.inbox.pending.glob('*.json')))

    def test_first_ledger_creation_is_private_before_competing_validation(self):
        import threading
        batcher = get_batcher(self.inbox.descriptor)
        batcher.record({'requests':1}, identity='creation-race')
        self.assertTrue(batcher.flush())
        connected, release, competitor_progress = (threading.Event() for _ in range(3))
        first_connect = owner.sqlite3.connect
        registration_lock = owner.registration_lock
        modes, failures, observations = [], [], {}
        lock = threading.Lock()

        def connect(*args, **kwargs):
            connection = first_connect(*args, **kwargs)
            modes.append(Path(args[0]).stat().st_mode & 0o777)
            if threading.current_thread().name == 'ledger-creator':
                connected.set()
                if not release.wait(3):
                    connection.close()
                    raise AssertionError('fixture did not release SQLite creation')
            return connection

        @contextmanager
        def setup_lock(root):
            if threading.current_thread().name == 'ledger-competitor':
                competitor_progress.set()
            with registration_lock(root):
                yield

        def accept(counters, **kwargs):
            with lock:
                observations[kwargs['observation_id']] = counters
            return str(uuid4())

        def drain():
            try:
                self.inbox.drain(accept)
            except BaseException as error:
                failures.append(error)
            finally:
                if threading.current_thread().name == 'ledger-competitor':
                    competitor_progress.set()

        # Deliberately exercise a normal permissive umask. Restore it before
        # returning, even when a fixture assertion fails. The production code
        # must create a private file rather than relying on process settings.
        previous_mask = os.umask(0o022)
        creator = threading.Thread(target=drain, name='ledger-creator')
        competitor = threading.Thread(target=drain, name='ledger-competitor')
        try:
            with patch.object(owner.sqlite3, 'connect', connect), patch.object(owner, 'registration_lock', setup_lock):
                creator.start()
                try:
                    self.assertTrue(connected.wait(2))
                    competitor.start()
                    self.assertTrue(competitor_progress.wait(2))
                finally:
                    release.set()
                    creator.join(5)
                    if competitor.ident is not None:
                        competitor.join(5)
                self.assertFalse(creator.is_alive())
                self.assertFalse(competitor.is_alive())
        finally:
            release.set()
            os.umask(previous_mask)
        self.assertFalse(failures)
        self.assertEqual(modes, [0o600, 0o600])
        self.assertEqual(sum(item['requests'] for item in observations.values()), 1)
        self.assertFalse(list(self.inbox.pending.glob('*.json')))

    def test_sqlite_sidecar_unlink_during_setup_is_benign(self):
        self.collect()
        original = Path.lstat
        seen = []
        def stat_with_checkpoint(path, *args, **kwargs):
            if path == Path(str(self.inbox.directory / 'identities.sqlite3') + '-wal'):
                seen.append(path)
                raise FileNotFoundError('synthetic SQLite checkpoint removed WAL')
            return original(path, *args, **kwargs)
        with patch.object(Path, 'lstat', stat_with_checkpoint):
            self.assertEqual(self.collect(), [])
        self.assertTrue(seen)

    def test_insecure_sqlite_sidecar_is_refused(self):
        sidecar = self.inbox.directory / 'identities.sqlite3-shm'
        sidecar.write_bytes(b'unsafe-fixture')
        sidecar.chmod(0o644)
        with self.assertRaisesRegex(ValueError, 'invalid_owner_ledger'):
            self.collect()

    def test_ledger_symlink_is_refused(self):
        (self.inbox.directory/'identities.sqlite3').symlink_to(self.root/'outside')
        with self.assertRaisesRegex(ValueError,'invalid_owner_ledger'):self.collect()

    def test_legacy_individual_identity_is_preserved(self):
        payload=dict(run_id=self.inbox.base['run_id'],source='slime_grpo',identity='owner:legacy',
                     observed_at_unix_ms=123,counters={'requests':1})
        owner._publish(self.inbox.pending/'legacy.json',payload)
        events=self.collect()
        self.assertEqual(events[0][1]['observation_id'],'owner:legacy')
        self.assertEqual(events[0][1]['observed_at_unix_ms'],123)

    def test_spread_sealed_arrivals_coalesce_across_eight_workers(self):
        # 20-request time windows across eight workers mirror spread arrivals,
        # rather than relying on a single large response to form each batch.
        for window in range(90):
            for worker in range(8):
                items=[dict(identity=f'{worker}:{window}:{i}',observed_at_unix_ms=window*1000+i,
                            counters={'requests':1,'input_tokens':2}) for i in range(20)]
                owner._publish(self.inbox.pending/(str(uuid4())+'.json'),dict(schema='akavion.owner-batch.v1',
                    run_id=self.inbox.base['run_id'],source='slime_grpo',items=items),cap=1<<20)
        with patch.object(owner,'sync_dir',wraps=owner.sync_dir) as sync:
            events=self.collect()
        self.assertEqual(sum(c['requests'] for c,_ in events),14400)
        self.assertEqual(len(events),1)
        self.assertLessEqual(sync.call_count,5)

    def test_interrupted_bulk_retirement_retries_immutable_aggregate(self):
        for i in range(10):
            owner._publish(self.inbox.pending/(str(uuid4())+'.json'),dict(schema='akavion.owner-batch.v1',
                run_id=self.inbox.base['run_id'],source='slime_grpo',items=[dict(identity=str(i),
                    observed_at_unix_ms=123,counters={'requests':1})]))
        accepted=[]
        def accept(c,**kw):accepted.append((c,kw));return str(uuid4())
        original=owner.os.replace
        moved=[0]
        def fail_second(src,dst):
            if Path(src).parent==self.inbox.pending:
                moved[0]+=1
                if moved[0]==2:raise OSError('interrupted retirement')
            return original(src,dst)
        with patch.object(owner.os,'replace',side_effect=fail_second):
            with self.assertRaises(OSError):self.inbox.drain(accept)
        self.inbox.drain(accept)
        self.assertEqual(len(accepted),2)
        self.assertEqual(accepted[0],accepted[1])
        self.assertEqual(accepted[0][0]['requests'],10)
        self.assertFalse(list(self.inbox.pending.glob('*.json')))

    def test_permanent_usage_quarantine_does_not_block_later_groups(self):
        get_batcher(self.inbox.descriptor).record({'requests':1},identity='first')
        attempted=[]
        self.inbox.drain(lambda c,**kw:attempted.append(kw))
        import hashlib
        key=hashlib.sha256(owner.encoded(['slime_grpo',attempted[0]['observation_id']])).hexdigest()
        target=self.root/'usage'/'quarantine'/key[:2]
        target.mkdir(parents=True,mode=0o700)
        (target/(key+'.json')).write_text('{}')
        get_batcher(self.inbox.descriptor).record({'requests':2},identity='second')
        events=[]
        def accept(c,**kw):
            if kw['observation_id']==attempted[0]['observation_id']:return None
            events.append(c);return str(uuid4())
        self.inbox.drain(accept)
        self.assertEqual(events,[{'requests':2}])
        self.assertEqual(len(list((self.inbox.directory/'quarantine').glob('*.json'))),1)

    def test_diagnostic_marker_is_counted_once(self):
        owner._publish(self.inbox.directory/'error-test.json',{'error':'test'})
        self.collect();first=self.inbox.errors
        self.collect()
        self.assertEqual(self.inbox.errors,first)

    def test_recovered_backpressure_does_not_become_permanent_loss(self):
        import time
        batcher=get_batcher(self.inbox.descriptor)
        with patch.object(owner,'MAX_PENDING',0):
            batcher.record({'requests':1})
            self.assertFalse(batcher.flush(timeout=.15))
        self.assertTrue(batcher.flush())
        self.assertFalse(list(self.inbox.directory.glob('retry-*.json')))
        self.assertFalse(list(self.inbox.directory.glob('loss-*.json')))
        self.assertEqual(self.collect()[0][0],{'requests':1})
        self.assertEqual(self.inbox.errors,0)

    def test_timed_small_arrivals_use_floor_and_coalesce(self):
        import time
        from akavion import _usage_aggregate as aggregate
        batcher=get_batcher(self.inbox.descriptor)
        with patch.object(aggregate,'SEAL_INTERVAL',.02):
            batcher.next_seal=time.monotonic()+.02
            for i in range(60):
                batcher.record({'requests':1},identity=str(i))
                time.sleep(.001)
            self.assertTrue(batcher.flush())
        self.assertLess(len(list(self.inbox.pending.glob('*.json'))),20)
        events=self.collect()
        self.assertEqual(len(events),1)
        self.assertEqual(events[0][0]['requests'],60)

    def test_large_valid_deltas_split_groups_before_overflow(self):
        from akavion._token_usage import MAX_COUNTER
        for index,count in enumerate((MAX_COUNTER,1)):
            owner._publish(self.inbox.pending/(str(index)+'.json'),dict(schema='akavion.owner-batch.v1',
                run_id=self.inbox.base['run_id'],source='slime_grpo',items=[dict(identity=str(index),
                    observed_at_unix_ms=1,counters={'input_tokens':count})]))
        events=self.collect()
        self.assertEqual(len(events),2)
        self.assertEqual(sum(c['input_tokens'] for c,_ in events),MAX_COUNTER+1)
        self.assertEqual(self.inbox.errors,0)

    def test_dead_local_worker_becomes_crash_diagnostic(self):
        import subprocess
        child=subprocess.Popen([sys.executable,'-c','pass'])
        child.wait()
        live=self.inbox.directory/('worker-'+str(uuid4())+'.live')
        owner._publish(live,{'pid':child.pid})
        self.collect()
        self.assertFalse(live.exists())
        self.assertTrue(list(self.inbox.directory.glob('error-crashed-*.json')))

    def test_failed_close_records_unsealed_queue_loss_and_stops_thread(self):
        batcher=get_batcher(self.inbox.descriptor)
        with patch.object(owner,'MAX_PENDING',0):
            batcher.record({'requests':1})
            self.assertFalse(batcher.close(timeout=.15))
        batcher.thread.join(1)
        self.assertFalse(batcher.thread.is_alive())
        markers=list(self.inbox.directory.glob('loss-*.json'))
        self.assertEqual(len(markers),1)
        self.assertGreaterEqual(json.loads(markers[0].read_bytes())['lost_at_least'],1)

    def test_alternating_coverage_uses_bounded_window_partition(self):
        batcher=get_batcher(self.inbox.descriptor)
        with batcher.condition:
            for i in range(2000):
                counters={'requests':1} if i%2 else {'requests':1,'input_tokens':1}
                batcher.record(counters,identity=str(i))
        self.assertTrue(batcher.flush())
        self.assertLess(len(list(self.inbox.pending.glob('*.json'))),32)
        retained={}
        def accept(c,**kw):
            retained[kw['observation_id']]=c
            return str(uuid4()) if len(c)==1 else None
        self.inbox.drain(accept)
        self.inbox.drain(lambda c,**kw:retained.setdefault(kw['observation_id'],c) and str(uuid4()))
        self.assertEqual(len(retained),2)
        self.assertEqual(sum(c['requests'] for c in retained.values()),2000)
        self.assertEqual(sum(c.get('input_tokens',0) for c in retained.values()),1000)
        self.assertEqual(sum(c['requests'] for c in retained.values() if 'input_tokens' in c),1000)

    def test_membership_sql_failure_does_not_leak_into_group_totals(self):
        for name,count in (('a',3),('b',5),('c',7)):
            owner._publish(self.inbox.pending/(name+'.json'),dict(schema='akavion.owner-batch.v1',
                run_id=self.inbox.base['run_id'],source='slime_grpo',items=[dict(identity=name,
                    observed_at_unix_ms=1,counters={'requests':count})]))
        connect=owner.sqlite3.connect
        class Connection:
            def __init__(self,*a,**kw):self.connection=connect(*a,**kw)
            def execute(self,sql,args=()):
                if sql.startswith('INSERT INTO aggregate_members') and args[0]=='b.json':
                    raise sqlite3.OperationalError('injected membership failure')
                return self.connection.execute(sql,args)
            def __getattr__(self,key):return getattr(self.connection,key)
        with patch.object(owner.sqlite3,'connect',Connection):events=self.collect()
        self.assertEqual(sum(c['requests'] for c,_ in events),10)
        self.assertTrue((self.inbox.directory/'quarantine'/'b.json').exists())

    def test_permanent_accept_exception_quarantines_and_continues(self):
        for name,count in (('a',1),('b',2)):
            owner._publish(self.inbox.pending/(name+'.json'),dict(run_id=self.inbox.base['run_id'],
                source='slime_grpo',identity=name,observed_at_unix_ms=1,counters={'requests':count}))
        accepted=[]
        def accept(c,**kw):
            if c['requests']==1:raise ValueError('permanent conflict')
            accepted.append(c);return str(uuid4())
        self.inbox.drain(accept)
        self.assertEqual(accepted,[{'requests':2}])
        self.assertTrue((self.inbox.directory/'quarantine'/'a.json').exists())

    def test_transient_group_does_not_block_a_later_acceptable_group(self):
        for name,count in (('a',1),('b',2)):
            owner._publish(self.inbox.pending/(name+'.json'),dict(run_id=self.inbox.base['run_id'],
                source='slime_grpo',identity=name,observed_at_unix_ms=1,counters={'requests':count}))
        accepted=[]
        def accept(c,**kw):
            if c['requests']==1:return None
            accepted.append(c);return str(uuid4())
        self.inbox.drain(accept)
        self.assertEqual(accepted,[{'requests':2}])
        self.assertTrue((self.inbox.pending/'a.json').exists())

    def test_reaper_handles_corrupt_live_and_publish_races(self):
        path=self.inbox.directory/('worker-'+str(uuid4())+'.live')
        path.write_text('{');path.chmod(0o600)
        original=owner._publish
        def competing(path,value,**kw):
            original(path,value,**kw)
            raise FileExistsError('another drainer won')
        with patch.object(owner,'_publish',side_effect=competing):self.inbox._reap_dead_workers()
        self.assertFalse(path.exists())
        self.assertTrue((self.inbox.directory/'quarantine'/(path.name+'.json')).exists())
        self.inbox.close()

    def test_inflight_close_reports_uncertainty_without_zero_loss(self):
        batcher=get_batcher(self.inbox.descriptor)
        with batcher.condition:
            batcher.writing=True
            with patch.object(batcher,'flush',return_value=False):self.assertFalse(batcher.close(timeout=.01))
        batcher.thread.join(1)
        self.assertFalse(list(self.inbox.directory.glob('loss-*.json')))
        self.assertEqual(len(list(self.inbox.directory.glob('error-*.json'))),1)

    @unittest.skipUnless(hasattr(os,'fork'),'requires POSIX fork')
    def test_forked_child_does_not_close_parent_batcher(self):
        import warnings,time,signal
        batcher=get_batcher(self.inbox.descriptor)
        read_fd,write_fd=os.pipe()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',DeprecationWarning)
            child=os.fork()
        if child==0:
            os.close(read_fd)
            os.write(write_fd,b'pass' if batcher.close(timeout=.01) is False else b'fail')
            os._exit(0)
        os.close(write_fd)
        end=time.monotonic()+3
        while True:
            waited,_=os.waitpid(child,os.WNOHANG)
            if waited:break
            if time.monotonic()>=end:
                os.kill(child,signal.SIGKILL);os.waitpid(child,0)
                self.fail('fork child touched inherited lock')
            time.sleep(.01)
        self.assertEqual(os.read(read_fd,4),b'pass');os.close(read_fd)
        self.assertFalse(batcher.closed)
        self.assertTrue(batcher.live.exists())

    def test_two_reapers_can_retire_same_corrupt_registration(self):
        import threading
        path=self.inbox.directory/('worker-'+str(uuid4())+'.live')
        path.write_text('{');path.chmod(0o600)
        barrier=threading.Barrier(2)
        original=owner.read
        def read_together(target,cap,*args,**kwargs):
            data=original(target,cap,*args,**kwargs)
            if Path(target)==path:barrier.wait(timeout=3)
            return data
        failures=[]
        def reap():
            try:self.inbox._reap_dead_workers()
            except Exception as error:failures.append(error)
        with patch.object(owner,'read',side_effect=read_together):
            threads=[threading.Thread(target=reap) for _ in range(2)]
            for thread in threads:thread.start()
            for thread in threads:thread.join(4)
        self.assertFalse(failures)
        self.assertFalse(path.exists())
        self.assertEqual(len(list(self.inbox.directory.glob('error-crashed-*.json'))),1)


if __name__=='__main__':unittest.main()
