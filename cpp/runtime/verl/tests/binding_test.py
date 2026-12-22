"""Real C++ nanobind module; synthetic facts, no veRL/Ray/GPU imports."""
import copy
import importlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, sys.argv.pop(1))
native = importlib.import_module('_akavion_verl_cpp')


def fixture():
    return {
        'schema': 'akavion.verl-facts.v1', 'framework': 'verl_ppo',
        'source_commit': '1876b06d0a3e4e71e06230be10af14492ca8a75b',
        'source_verified': True, 'source_blobs': native.source_pins(),
        'python_version': '3.12.15', 'torch_version': '2.11.0', 'verl_version': '0.9.1',
        'mode': 'optimize', 'requested_strategy': 'old_logprob_reuse', 'on_unavailable': 'refuse',
        'config': {
            'use_v1': True, 'trainer_mode': 'sync', 'adv_estimator': 'grpo',
            'ppo_epochs': 1, 'train_batch_size': 8, 'ppo_mini_batch_size': 8, 'rollout_n': 4,
            'use_critic': False, 'use_kl_in_reward': False, 'use_kl_loss':False,
            'loss_agg_mode':'token-mean','loss_scale_factor':0.0,'rollout_correction_none': True,
            'loss_mode': 'vanilla', 'distillation_enabled': False,
            'calculate_sum_pi_squared': False, 'router_replay': False,
            'stochastic_forward': False, 'model_dense': True, 'custom_model': False,
            'custom_sampler': False, 'parameter_sync_step': 1, 'actor_strategy': 'fsdp',
            'use_dynamic_bsz': False, 'use_remove_padding': False, 'use_fused_kernels': False,
            'use_torch_compile': False, 'entropy_coeff': 0.0, 'calculate_entropy': False,
        },
        'capabilities': {
            'trainer_hook': True, 'worker_loss_hook': True, 'model_facts_verified': True,
            'batch_custody_supported': True,
        },
    }


def decide(facts):
    return json.loads(native.verl_admit(json.dumps(facts)))


class BindingContracts(unittest.TestCase):
    def test_composed_selection_and_owned_packing_plan(self):
        facts = fixture()
        facts['requested_strategy'] = 'composed_exact'
        self.assertEqual(decide(facts)['strategy'], 'composed_exact')
        facts['config']['use_kl_loss']=True
        self.assertEqual(decide(facts)['reasons'], ['packing_kl_loss'])
        facts['config']['use_kl_loss']=False
        facts['config']['loss_agg_mode']='seq-mean-token-sum-norm'
        self.assertEqual(decide(facts)['reasons'], ['packing_loss_denominator'])
        facts['config']['loss_scale_factor']=512
        self.assertEqual(decide(facts)['strategy'], 'composed_exact')
        plan = native.packing_plan([False, True, True, True], 2, False)
        self.assertTrue(plan['packed'])
        self.assertEqual(plan['gradient'], [[0]])
        self.assertEqual(plan['witness'], [[1, 2], [3]])
        self.assertFalse(native.packing_plan([True]*4, 2, True)['packed'])
        for flags, micro in [([], 2), ([True]*3, 2), ([True]*4, 0), ([2]*4, 2)]:
            with self.assertRaises(ValueError):
                native.packing_plan(flags, micro, False)

    def test_callable_and_ownership(self):
        facts = fixture()
        original = copy.deepcopy(facts)
        result = decide(facts)
        self.assertEqual(facts, original)
        facts['config']['ppo_epochs'] = 100
        self.assertEqual(result['status'], 'configuration_admitted')
        self.assertEqual(result['strategy'], 'old_logprob_reuse')
        self.assertTrue(result['admitted'])
        self.assertFalse(result['caller_facts_authenticated'])
        self.assertEqual(result['scope'], 'configuration_only')
        pins = native.source_pins()
        pins.clear()
        self.assertGreater(len(native.source_pins()), 18)

    def test_megatron_and_configured_schedule_admission(self):
        for strategy in ('old_logprob_reuse', 'composed_exact', 'configured_schedule'):
            facts = fixture()
            facts['requested_strategy'] = strategy
            facts['config']['actor_strategy'] = 'megatron'
            result = decide(facts)
            self.assertTrue(result['admitted'])
            self.assertEqual(result['status'], 'configuration_admitted')
            self.assertEqual(result['reasons'], [])
        facts = fixture()
        facts['requested_strategy'] = 'configured_schedule'
        facts['config']['use_kl_loss'] = True
        self.assertTrue(decide(facts)['admitted'])
        facts['config']['actor_strategy'] = 'deepspeed'
        refused = decide(facts)
        self.assertFalse(refused['admitted'])
        self.assertEqual(refused['reasons'], ['execution_path'])
        mpins = native.megatron_source_pins()
        self.assertEqual(len(mpins), 7)
        self.assertIn('verl/workers/engine/megatron/transformer_impl.py', mpins)
        for digest in mpins.values():
            self.assertEqual(len(digest), 40)
        mpins.clear()
        self.assertEqual(len(native.megatron_source_pins()), 7)

    def test_refusal_matrix(self):
        cases = [
            ('use_v1', False, 'trainer'), ('trainer_mode', 'async', 'trainer'),
            ('adv_estimator', 'gae', 'adv_estimator'), ('ppo_epochs', 2, 'ppo_epochs'),
            ('train_batch_size', 0, 'one_full_rollout_minibatch'),
            ('ppo_mini_batch_size', 4, 'one_full_rollout_minibatch'),
            ('rollout_n', 0, 'one_full_rollout_minibatch'),
            ('rollout_n', 65537, 'one_full_rollout_minibatch'),
            ('use_critic', True, 'critic'), ('use_kl_in_reward', True, 'kl_in_reward'),
            ('rollout_correction_none', False, 'rollout_correction'),
            ('loss_mode', 'bypass_mode', 'policy_loss'),
            ('distillation_enabled', True, 'distillation'),
            ('calculate_sum_pi_squared', True, 'sum_pi_squared'),
            ('router_replay', True, 'router_replay'), ('stochastic_forward', True, 'stochastic_forward'),
            ('model_dense', False, 'dense_model_required'), ('custom_model', True, 'custom_code'),
            ('custom_sampler', True, 'custom_code'), ('parameter_sync_step', 2, 'parameter_sync'),
            ('actor_strategy', 'deepspeed', 'execution_path'), ('use_dynamic_bsz', True, 'execution_path'),
            ('use_remove_padding', True, 'execution_path'), ('use_fused_kernels', True, 'execution_path'),
            ('use_torch_compile', True, 'execution_path'), ('entropy_coeff', 0.1, 'entropy'),
            ('calculate_entropy', True, 'entropy'),
        ]
        for key, value, reason in cases:
            with self.subTest(key=key):
                facts = fixture()
                facts['config'][key] = value
                result = decide(facts)
                self.assertFalse(result['admitted'])
                self.assertEqual(result['strategy'], 'baseline')
                self.assertEqual(result['reasons'], [reason])
                facts['on_unavailable'] = 'baseline'
                result = decide(facts)
                self.assertEqual(result['status'], 'baseline')
                self.assertEqual(result['strategy'], 'baseline')
                self.assertEqual(result['reasons'], [reason])
        for key in fixture()['capabilities']:
            facts = fixture()
            facts['capabilities'][key] = False
            self.assertEqual(decide(facts)['reasons'], ['capability_custody'])

    def test_missing_unknown_and_types(self):
        base = fixture()
        for path in [(), ('config',), ('capabilities',)]:
            obj = base
            for key in path:
                obj = obj[key]
            for key in obj:
                with self.subTest(path=path, key=key):
                    facts = copy.deepcopy(base)
                    target = facts
                    for part in path:
                        target = target[part]
                    del target[key]
                    self.assertEqual(decide(facts)['reasons'], ['invalid_facts'])
            facts = copy.deepcopy(base)
            target = facts
            for part in path:
                target = target[part]
            target['unexpected'] = 1
            self.assertEqual(decide(facts)['reasons'], ['invalid_facts'])
        for key, original in base['config'].items():
            values = [None, [], {}]
            if isinstance(original, bool):
                values += [0, 1, 'true']
            elif isinstance(original, int):
                values += [True, False, 1.0, -1, 2**64]
            elif isinstance(original, str):
                values += [True, 1]
            else:
                values += [True, '0', float('nan'), float('inf')]
            for value in values:
                with self.subTest(key=key, value=value):
                    facts = fixture()
                    facts['config'][key] = value
                    self.assertEqual(decide(facts)['reasons'], ['invalid_facts'])

    def test_strict_json_and_sanitized_errors(self):
        raw = json.dumps(fixture(), separators=(',', ':'))
        cases = ['', '{}', 'null', raw + 'false', raw[:-1] + ',}',
                 raw.replace('"use_v1":true', '"use_v1":true,"use_v\\u0031":true'),
                 raw.replace('"schema":', '"secret_customer_prompt":"x","schema":'),
                 raw.replace('"ppo_epochs":1', '"ppo_epochs":1e0'),
                 raw.replace('"ppo_epochs":1', '"ppo_epochs":01'),
                 raw.replace('"ppo_epochs":1', '"ppo_epochs":-0'),
                 raw.replace('"use_v1":true,', '"use_v1":true '),
                 '[' * 10000 + '0' + ']' * 10000, ' ' * 32769, '\U0001F600' * 9000, '\ud800']
        for item in cases:
            with self.subTest(size=len(item)):
                result = json.loads(native.verl_admit(item))
                self.assertEqual(result['reasons'], ['invalid_facts'])
                self.assertNotIn('secret_customer_prompt', json.dumps(result))
        for bad in [None, 1, True, {}, []]:
            with self.assertRaises(TypeError):
                native.verl_admit(bad)

    def test_identity_and_modes(self):
        for key, value, reason in [
            ('framework', 'trl', 'framework_identity'), ('verl_version', '0.9.2', 'framework_identity'),
            ('source_commit', '0'*40, 'source_identity'), ('source_verified', False, 'source_identity'),
            ('python_version', '3.13.0', 'stack_identity'), ('torch_version', '2.9.1', 'stack_identity'),
            ('requested_strategy', 'forged', 'strategy'),
        ]:
            facts = fixture()
            facts[key] = value
            self.assertEqual(decide(facts)['reasons'], [reason])
        for action, expected, strategy in [('observe', 'observe', 'baseline'), ('baseline', 'baseline', 'baseline')]:
            facts = fixture()
            facts['mode'] = action
            result = decide(facts)
            self.assertEqual(result['status'], expected)
            self.assertEqual(result['strategy'], strategy)
        facts = fixture()
        facts['source_blobs'][next(iter(facts['source_blobs']))] = '0'*40
        self.assertEqual(decide(facts)['reasons'], ['source_identity'])
        raw = json.dumps(fixture(), separators=(',', ':'))
        key = next(iter(fixture()['source_blobs']))
        old = '"'+key+'":"'+fixture()['source_blobs'][key]+'"'
        self.assertEqual(json.loads(native.verl_admit(raw.replace(old, old+','+old)))['reasons'], ['invalid_facts'])


if __name__ == '__main__':
    unittest.main()
