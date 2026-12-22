"""Scalar reduction contract checks without ML dependencies or customer content."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from akavion._generation_usage import rollout_length_counters, trl_generation_counters, vllm_generation_counters
from akavion._token_usage import MAX_COUNTER

def generation_counts(value):
    return trl_generation_counters(value, unmodified_generation_masks=True)


class GenerationCounters(unittest.TestCase):
    def test_vllm_actual_request_counts_and_prefix_hits_without_token_reads(self):
        class Tokens:
            def __init__(self, length): self.length = length
            def __len__(self): return self.length
            def __iter__(self): raise AssertionError('must not inspect token IDs')
        result = SimpleNamespace(finished=True, prompt_token_ids=Tokens(8),
            outputs=[SimpleNamespace(token_ids=Tokens(3))],
            num_cached_tokens=6)
        self.assertEqual(vllm_generation_counters([result]),
                         dict(input_tokens=8, output_tokens=3, requests=1, cache_read_tokens=6, prefill_tokens=2))
        result.outputs.append(SimpleNamespace(token_ids=Tokens(5)))
        self.assertEqual(vllm_generation_counters([result]), {})
        result.outputs.pop()
        result.num_cached_tokens = None
        self.assertNotIn('cache_read_tokens', vllm_generation_counters([result]))
        result.num_cached_tokens = 9
        with self.assertRaises(ValueError): vllm_generation_counters([result])
        result.finished = False
        self.assertEqual(vllm_generation_counters([result]), {})

    def test_owned_vllm_observer_supersedes_loss_masks_and_preserves_results(self):
        from akavion._token_usage import observed_trainer_class
        calls = []
        monitor = SimpleNamespace(usage=SimpleNamespace(explicit_only=False), errors=0,
            record_usage=lambda counters, **kw: calls.append((counters, kw)))
        class Owner: pass
        owner = Owner()
        owner.monitor, owner.trainer = monitor, None
        output = [SimpleNamespace(finished=True, prompt_token_ids=[9, 8], num_cached_tokens=1,
                                  outputs=[SimpleNamespace(token_ids=[7])])]
        failure = RuntimeError('original engine failure')
        class Engine:
            def generate(self, value):
                if value == 'raise':
                    raise failure
                self.value = value
                return output
        engine = Engine()
        class Pinned:
            def __init__(self):
                self.use_vllm, self.vllm_mode, self._is_vlm = True, 'colocate', False
                self.vllm_generation = SimpleNamespace(llm=engine)
            def _generate_and_score_completions(self):
                engine.generate('unchanged input')
                return {'prompt_mask': [[1, 1]], 'completion_mask': [[1]]}
        trainer = owner.trainer = observed_trainer_class(Pinned, owner)()
        result = trainer._generate_and_score_completions()
        self.assertEqual(engine.value, 'unchanged input')
        self.assertEqual(result, {'prompt_mask': [[1, 1]], 'completion_mask': [[1]]})
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], dict(input_tokens=2, output_tokens=1, requests=1, cache_read_tokens=1, prefill_tokens=1))
        self.assertEqual(calls[0][1]['producer'], 'automatic')
        monitor.record_usage = lambda *_, **__: (_ for _ in ()).throw(OSError('synthetic'))
        self.assertIs(engine.generate(None), output)
        self.assertEqual(monitor.errors, 1)
        with self.assertRaises(RuntimeError) as raised:
            engine.generate('raise')
        self.assertIs(raised.exception, failure)
        self.assertEqual(monitor.errors, 1)

    def test_engine_modes_and_missing_engine_mask_fallback(self):
        from akavion._token_usage import observed_trainer_class
        for mode in ('server', 'vision', 'missing'):
            calls = []
            class Owner: pass
            owner = Owner()
            owner.monitor = SimpleNamespace(usage=SimpleNamespace(explicit_only=False), errors=0,
                record_usage=lambda counters, **kw: calls.append(counters))
            engine = SimpleNamespace(generate=lambda: None)
            original = engine.generate
            class Pinned:
                def __init__(self):
                    self.use_vllm, self.vllm_mode, self._is_vlm = True, 'colocate', False
                    self.args = SimpleNamespace(mask_truncated_completions=False)
                    self.mask_truncated_completions, self.rollout_func = False, None
                    if mode != 'missing': self.vllm_generation = SimpleNamespace(llm=engine)
                    if mode == 'server': self.vllm_mode = 'server'
                    if mode == 'vision': self._is_vlm = True
                def _generate_and_score_completions(self):
                    return dict(prompt_mask=[[1, 1]], completion_mask=[[1]])
            trainer = owner.trainer = observed_trainer_class(Pinned, owner)()
            self.assertIs(engine.generate, original)
            trainer._generate_and_score_completions()
            self.assertEqual(calls, [dict(input_tokens=2, output_tokens=1, requests=1)]
                             if mode == 'missing' else [])

    def test_padding_not_token_ids_defines_counts(self):
        value = dict(prompt_mask=[[0, 1, 1], [1, 1, 1]],
                     completion_mask=[[1, 1, 0], [1, 0, 0]],
                     prompt_ids=object(), completion_ids=object())
        masks = deepcopy({k: v for k, v in value.items() if k.endswith('_mask')})
        self.assertEqual(generation_counts(value), dict(input_tokens=5, output_tokens=3, requests=2))
        self.assertEqual({k: v for k, v in value.items() if k.endswith('_mask')}, masks)

    def test_no_inferred_cache_or_multiturn_consumption(self):
        self.assertEqual(generation_counts(dict(tool_mask=None)), {})
        self.assertEqual(generation_counts(dict(prompt_ids=object())), {})
        self.assertEqual(trl_generation_counters(dict(prompt_mask=[[1]], completion_mask=[[1]])), {})
        self.assertEqual(rollout_length_counters(dict(total_lengths=[5], response_lengths=[2]), single_turn=False), {})

    def test_nonbinary_and_bad_geometry_refuse(self):
        for mask in ([[1, -1]], [[1, 0.5]], [[float('nan')]], [[1], [1, 0]]):
            with self.assertRaisesRegex(ValueError, 'usage_mask_invalid'):
                generation_counts(dict(prompt_mask=mask, completion_mask=[[1]]))
        with self.assertRaisesRegex(ValueError, 'usage_batch_invalid'):
            generation_counts(dict(prompt_mask=[[1]], completion_mask=[[1], [1]]))

    def test_unpadded_worker_lengths(self):
        self.assertEqual(rollout_length_counters(dict(total_lengths=[9, 4], response_lengths=[3, 0]), single_turn=True),
                         dict(input_tokens=10, output_tokens=3, requests=2))
        for lengths in (([1], [2]), ([True], [0]), ([-1], [0])):
            with self.assertRaisesRegex(ValueError, 'usage_length_invalid'):
                rollout_length_counters(dict(total_lengths=lengths[0], response_lengths=lengths[1]), single_turn=True)
        with self.assertRaisesRegex(ValueError, 'usage_counter_overflow'):
            rollout_length_counters(dict(total_lengths=[MAX_COUNTER, MAX_COUNTER], response_lengths=[0, 0]), single_turn=True)


if __name__ == '__main__':
    unittest.main()
