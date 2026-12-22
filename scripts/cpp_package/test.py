"""Installed C++ package contract checks. No legacy module or reference process."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile
import unittest


class Package(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from akavion_runtime import native
        cls.native=native
        cls.m=native.module()

    def test_cpp_module_and_manifest(self):
        self.assertEqual(self.m.implementation(),'cpp23')
        self.assertTrue(self.m.identity().startswith('akavion-native-0.8.0:'))
        self.assertTrue(Path(self.m.__file__).name.startswith('_native.'))
        import akavion,akavion_runtime
        import hashlib
        actual={name+'/'+f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                for name,module in [('akavion',akavion),('akavion_runtime',akavion_runtime)]
                for f in Path(module.__file__).parent.glob('*.py')}
        compiled_manifest=Path(akavion_runtime.__file__).parent/'compiled-manifest.json'
        if compiled_manifest.exists():
            actual['akavion_runtime/compiled-manifest.json']=hashlib.sha256(compiled_manifest.read_bytes()).hexdigest()
            bridge=Path(akavion_runtime.__file__).parent.parent/'akavion_verl_bridge.py'
            if bridge.exists():
                self.assertFalse(bridge.is_symlink())
                actual['akavion_verl_bridge.py']=hashlib.sha256(bridge.read_bytes()).hexdigest()
        self.assertEqual(actual,dict(row.rsplit(':',1) for row in self.m.source_manifest().split(',')))
        checked=self.native.source_files()
        self.assertIn('akavion_runtime/composed.py',checked)
        self.assertIn('akavion_runtime/rescore_fusion.py',checked)
        self.assertIn('akavion/_skyrl_schedule.py',checked)
        version=importlib.metadata.version('akavion')
        if version == '0.8.0':
            receipt=json.loads((Path(self.m.__file__).parent/'cpp-build.json').read_bytes())
            self.assertEqual(receipt['wheel_tag'],'cp312-cp312-manylinux_2_39_x86_64')
        else:
            self.assertIn('+cpp',version)

    def test_missing_or_mixed_artifact_refuses_before_import(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            module=folder/'_native.so'
            module.write_bytes(b'sanitized-not-a-library')
            with self.assertRaisesRegex(Exception,'cpp_native_required'):
                self.native._cpp_package(module)
            receipt=dict(schema='akavion.cpp-build.v1',implementation='cpp23',module='_native.so',
                sha256='0'*64,wheel_tag='cp312-cp312-linux_x86_64')
            (folder/'cpp-build.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(Exception,'cpp_native_required'):
                self.native._cpp_package(module)
            receipt['sha256']=hashlib.sha256(module.read_bytes()).hexdigest()
            receipt['implementation']='old_runtime'
            (folder/'cpp-build.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(Exception,'cpp_native_required'):
                self.native._cpp_package(module)

    def test_closed_strategies(self):
        for selector, expected in [
            ('local/baseline@1', ('baseline', False, False, False, False, 'baseline')),
            ('local/composed-exact@1', ('composed_exact', True, True, False, False, 'runtime_checked_unverified')),
            ('local/witness-sync@1', ('configured_schedule', False, False, True, True, 'runtime_checked_unverified')),
            ('local/all-optimizations@1', ('configured_schedule', True, True, True, True, 'runtime_checked_unverified')),
        ]:
            composition, rf, rp, we, fws, verification = expected
            plan = json.loads(self.m.local_strategy(selector))
            self.assertEqual(plan['schema'], 'akavion.local-strategy.v1')
            self.assertEqual(plan['composition'], composition)
            self.assertIs(plan['rescore_fusion'], rf)
            self.assertIs(plan['zero_advantage_row_packing'], rp)
            self.assertIs(plan['witness_elision'], we)
            self.assertIs(plan['fast_weight_sync'], fws)
            self.assertEqual(plan['authority'], 'local_selection')
            self.assertEqual(plan['verification'], verification)
        projection = 'local/policy-input-projection@1'
        plan = json.loads(self.m.local_strategy(projection))
        self.assertEqual(plan['composition'], 'policy_input_projection')
        self.assertFalse(plan['rescore_fusion'] or plan['zero_advantage_row_packing']
                         or plan['witness_elision'] or plan['fast_weight_sync'])
        with self.assertRaisesRegex(ValueError, 'invalid_local_strategy'):
            self.session(projection)
        for selector in ['baseline', 'local/composed-exact@2', 'local/rescore-only@1', 'x' * 4096]:
            with self.assertRaisesRegex(ValueError, 'invalid_local_strategy'):
                self.m.local_strategy(selector)

    def test_public_default_resolves_all_four_with_native_parser(self):
        import akavion
        from akavion.cpp import _normalize_selector
        from unittest.mock import patch
        captured = []
        def select(strategy, **options):
            captured.append(strategy)
            return lambda function: function
        with patch('akavion.cpp.local_optimize', select):
            self.assertTrue(callable(akavion.optimize()))
        self.assertEqual(len(captured), 1)
        plan = json.loads(self.m.local_strategy(_normalize_selector(captured[0])))
        self.assertEqual(plan['composition'], 'configured_schedule')
        for key in ('rescore_fusion', 'zero_advantage_row_packing',
                    'witness_elision', 'fast_weight_sync'):
            self.assertIs(plan[key], True)

    def test_strategy_config_v4_json(self):
        cases = [
            ('B', (False, False, False, False), 'baseline', 'baseline', 'baseline', 'akavion.training-local.v3'),
            ('C', (True, True, False, False), 'composed_exact', 'runtime_checked_unverified', 'composed_exact', 'akavion.training-local.v3'),
            ('D', (False, False, True, True), 'configured_schedule', 'runtime_checked_unverified', 'configured_schedule', 'akavion.training-local.v4'),
            ('E', (True, True, True, True), 'configured_schedule', 'runtime_checked_unverified', 'configured_schedule', 'akavion.training-local.v4'),
        ]
        for arm, (rf, rp, we, fws), composition, verification, session_strategy, record_schema in cases:
            payload = json.dumps({
                'schema': 'akavion.strategy-config.v4',
                'optimizations': {
                    'rescore_fusion': rf,
                    'zero_advantage_row_packing': rp,
                    'witness_elision': we,
                    'fast_weight_sync': fws,
                },
            })
            with self.subTest(arm=arm):
                plan = json.loads(self.m.local_strategy(payload))
                self.assertEqual(plan['schema'], 'akavion.local-strategy.v1')
                self.assertEqual(plan['composition'], composition)
                self.assertIs(plan['rescore_fusion'], rf)
                self.assertIs(plan['zero_advantage_row_packing'], rp)
                self.assertIs(plan['witness_elision'], we)
                self.assertIs(plan['fast_weight_sync'], fws)
                self.assertEqual(plan['authority'], 'local_selection')
                self.assertEqual(plan['verification'], verification)
                session = self.session(payload)
                self.assertEqual(session.strategy(), session_strategy)
                self.assertIsNone(self.begin(session))
                for step in range(2):
                    self.assertIsNone(session.step_begin(step))
                    self.assertIsNone(session.pre_optimizer(step))
                    self.assertIsNone(session.step_end(step + 1))
                meta = json.dumps({
                    'source': 'runtime_observation',
                    'composed_counters_complete': arm != 'B',
                    'monitor_overhead_ns': 0,
                    'fallback_batches': 0,
                    'event_log_dropped_events': 0,
                    'event_log_dropped_bytes': 0,
                    'all_in_host_wall_us': 10,
                })
                raw_record, err = session.finalize(True, None, meta)
                self.assertIsNone(err)
                rec = json.loads(raw_record)
                self.assertEqual(rec['schema'], record_schema)
                self.assertEqual(rec['composition'], session_strategy)
                if record_schema == 'akavion.training-local.v4':
                    self.assertEqual(rec['optimizations'], {
                        'rescore_fusion': rf,
                        'zero_advantage_row_packing': rp,
                        'witness_elision': we,
                        'fast_weight_sync': fws,
                    })

        invalid_payloads = [
            # Unknown top-level key
            '{"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false},"extra":true}',
            # Unknown nested key
            '{"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false,"extra":true}}',
            # Duplicate top-level key
            '{"schema":"akavion.strategy-config.v4","schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}}',
            # Duplicate nested key
            '{"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"rescore_fusion":true,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}}',
            # Unicode-escaped duplicate nested key
            '{"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":false,"\\u0072escore_fusion":true,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}}',
            # Non-boolean literal
            '{"schema":"akavion.strategy-config.v4","optimizations":{"rescore_fusion":1,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}}',
            # Wrong schema
            '{"schema":"akavion.strategy-config.v3","optimizations":{"rescore_fusion":false,"zero_advantage_row_packing":false,"witness_elision":false,"fast_weight_sync":false}}',
        ]
        for bad in invalid_payloads:
            with self.assertRaisesRegex(ValueError, 'invalid_local_strategy'):
                self.m.local_strategy(bad)
            with self.assertRaisesRegex(ValueError, 'invalid_local_strategy'):
                self.session(bad)

    def test_both_native_adapters_are_installed(self):
        import _akavion_verl_cpp as verl
        import akavion_verl_bridge as bridge
        self.assertTrue(Path(verl.__file__).is_file())
        self.assertTrue(callable(bridge.forward_backward))
        self.assertTrue(verl.packing_plan([False,True,True,True],2,False)['packed'])

    def session(self,selector='local/composed-exact@1',horizon=2):
        return self.m.local_session(selector,horizon,self.native.binding()['artifact_sha256'])

    def begin(self,s,horizon=2):
        return s.begin(json.dumps(dict(global_step=0,horizon=horizon,configured_horizon=horizon,startup_us=0,prefix=None)))

    def test_complete_local_cpp_lifecycle(self):
        for selector in ['local/baseline@1','local/composed-exact@1']:
            s=self.session(selector)
            self.assertIsNone(self.begin(s))
            for step in range(2):
                self.assertIsNone(s.step_begin(step))
                self.assertIsNone(s.pre_optimizer(step))
                self.assertIsNone(s.step_end(step+1))
            self.assertEqual(s.snapshot(),(2,False))
            with tempfile.TemporaryDirectory() as directory:
                p=Path(directory)/'training.json'
                record=self.native.finalize(s,True,None,dict(source='runtime_observation',composed_counters_complete=selector.endswith('composed-exact@1'),
                    monitor_overhead_ns=0,fallback_batches=0,event_log_dropped_events=0,event_log_dropped_bytes=0,all_in_host_wall_us=1),p)
                self.assertEqual(record['status'],'complete')
                self.assertEqual(json.loads(p.read_bytes()),record)
                self.assertEqual(p.stat().st_mode&0o777,0o600)

    def test_misordered_update_is_terminal(self):
        s=self.session()
        self.assertIsNone(self.begin(s))
        self.assertIsNotNone(s.pre_optimizer(0))
        self.assertIsNotNone(s.step_begin(0))
        self.assertIsNotNone(s.step_end(1))
        self.assertEqual(s.snapshot()[0],0)

    def test_zero_horizon_and_bad_identity_refuse(self):
        with self.assertRaisesRegex(ValueError,'fresh_horizon_required'):self.session(horizon=0)
        for identity in ['','a'*63,'g'*64]:
            with self.assertRaisesRegex(ValueError,'native_build_mismatch'):
                self.m.local_session('local/baseline@1',2,identity)

    def test_public_predicates_are_cpp(self):
        self.assertFalse(self.native.decision('source_shape',rollout='',loss=''))
        self.assertTrue(self.native.decision('random',fact={'kind':'mapping','value':[
            ['attention_dropout',{'kind':'finite','value':0.1}]]}))
        self.assertFalse(self.native.decision('random',fact={'kind':'mapping','value':[
            ['attention_dropout',{'kind':'finite','value':0.0}]]}))


if __name__=='__main__':unittest.main()
