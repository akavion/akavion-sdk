"""Scoped hook tests. Run with SKYRL_PROJECTION_REAL=1 on the pinned SkyRL stack."""
import dataclasses
import os
import pickle
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from akavion import _skyrl_megatron as adapter


class Dispatch:
    def __init__(self, policy):
        self._actor_groups = {'policy': policy}
        self.seen = []
        self.fail = False

    def stage_data(self, model, data, bounds):
        if self.fail:
            raise RuntimeError('fixture stage failed')
        self.seen.append((model, tuple(data), tuple(bounds)))
        return len(self.seen)


class Trainer:
    def __init__(self):
        self.policy_model = object()
        self.dispatch = Dispatch(self.policy_model)

    def _execute_training_step(self, model, data, bounds):
        return self.dispatch.stage_data(model, data, bounds)


class Tensor:
    def __init__(self, rows, cols):
        self.shape = (rows, cols)
        self.ndim = 2
        self.device = SimpleNamespace(type='cpu')

    def numel(self):
        return self.shape[0] * self.shape[1]


class Batch(dict):
    def __len__(self):
        return self['advantages'].shape[0]

    def select(self, keys):
        selected = Batch({key: self[key] for key in keys})
        selected.metadata = self.metadata
        return selected


class ProjectionHookTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(adapter, '_admit_dispatch'))
        self.enterContext(patch.dict(sys.modules, {
            'torch': SimpleNamespace(Tensor=Tensor),
            'skyrl.backends.skyrl_train.training_batch': SimpleNamespace(TrainingInputBatch=Batch),
        }))
        self.trainer = Trainer()
        self.data = Batch(advantages=Tensor(5, 32), returns=Tensor(5, 32))
        self.data.metadata = {'response_length': 32}

    def test_only_owner_policy_training_projects_and_accounts_for_staged_rows(self):
        trainer = self.trainer
        bounds = [(0, 2), (2, 4)]
        with adapter.policy_input_projection(trainer) as counts:
            trainer.dispatch.stage_data('policy', self.data, bounds)  # scoring forward
            trainer._execute_training_step('critic', self.data, bounds)
            other = Trainer()
            other.dispatch = trainer.dispatch
            other._execute_training_step('policy', self.data, bounds)
            trainer._execute_training_step('policy', self.data, bounds)
            self.assertEqual(counts, {'policy_batches_projected': 1, 'return_elements_omitted': 128})
        seen = [fields for _, fields, _ in trainer.dispatch.seen]
        self.assertEqual(seen[:3], [('advantages', 'returns')] * 3)
        self.assertEqual(seen[3], ('advantages',))
        self.assertNotIn('stage_data', vars(trainer.dispatch))
        view = adapter.project_policy_batch(self.data)
        self.assertIs(view.metadata, self.data.metadata)
        self.assertIs(view['advantages'], self.data['advantages'])
        self.assertIn('returns', self.data)

    def test_stage_failure_preserves_source_and_count(self):
        self.trainer.dispatch.fail = True
        with self.assertRaisesRegex(RuntimeError, 'fixture stage failed'):
            with adapter.policy_input_projection(self.trainer) as counts:
                self.trainer._execute_training_step('policy', self.data, [(0, 1)])
        self.assertEqual(counts['policy_batches_projected'], 0)
        self.assertNotIn('stage_data', vars(self.trainer.dispatch))
        self.assertIn('returns', self.data)

    def test_invalid_geometry_and_changed_owner_refuse_before_staging(self):
        with adapter.policy_input_projection(self.trainer):
            with self.assertRaisesRegex(Exception, 'skyrl_projection_boundaries'):
                self.trainer._execute_training_step('policy', self.data, [(0, 6)])
            self.data['returns'] = Tensor(5, 7)
            with self.assertRaisesRegex(Exception, 'skyrl_projection_returns'):
                self.trainer._execute_training_step('policy', self.data, [(0, 5)])
            self.trainer.policy_model = object()
            with self.assertRaisesRegex(Exception, 'skyrl_projection_owner'):
                self.trainer._execute_training_step('policy', self.data, [(0, 5)])
        self.assertFalse(self.trainer.dispatch.seen)


class WorkerAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.ray = SimpleNamespace(get=Mock(), exceptions=SimpleNamespace(GetTimeoutError=TimeoutError))
        self.enterContext(patch.dict(sys.modules, {'ray': self.ray}))
        self.actors = [SimpleNamespace(handle=SimpleNamespace(__ray_call__=Mock()), rank=SimpleNamespace(tp=rank))
                       for rank in (1, 0)]

    def test_deadline_and_sanitized_remote_failure(self):
        for error, reason in [(TimeoutError, 'timeout'), (RuntimeError, 'admission')]:
            with self.subTest(error=error):
                self.ray.get.side_effect = error('private worker exception')
                with self.assertRaisesRegex(Exception, '^UNSUPPORTED:skyrl_projection_worker_' + reason + '$'):
                    adapter._check_policy_workers(self.actors, 'frozen', 8)
                self.assertGreater(self.ray.get.call_args.kwargs['timeout'], 0)
                self.assertLessEqual(self.ray.get.call_args.kwargs['timeout'], 8)

    def test_every_rank_must_match_the_coordinator_artifact(self):
        self.ray.get.return_value = [(1, 2, 'frozen'), (0, 2, 'frozen')]
        adapter._check_policy_workers(self.actors, 'frozen', 8)
        self.ray.get.return_value.reverse()
        with self.assertRaisesRegex(Exception, '^UNSUPPORTED:skyrl_projection_worker_ranks$'):
            adapter._check_policy_workers(self.actors, 'frozen', 8)
        for reply, reason in [((0, 2, 'different'), 'artifact'), ((1, 2, 'frozen'), 'ranks'),
                              (None, 'admission'), ('private actor text', 'admission')]:
            self.ray.get.return_value = [(1, 2, 'frozen'), reply]
            with self.assertRaisesRegex(Exception, '^UNSUPPORTED:skyrl_projection_worker_' + reason + '$'):
                adapter._check_policy_workers(self.actors, 'frozen', 8)

    def test_worker_receipt_returns_only_public_reason_without_details(self):
        from akavion_runtime.status import unsupported
        for reason in ('skyrl_projection_worker_stack', 'skyrl_projection_worker_method',
                       'skyrl_source_mismatch', 'skyrl_loaded_method_mismatch', 'runtime_source_changed',
                       'unrecognized_private_reason'):
            with self.subTest(reason=reason), patch('akavion._profile.check_sources',
                    side_effect=unsupported(reason, 'private detail')):
                receipt = adapter._worker_receipt(None)
                known = reason != 'unrecognized_private_reason'
                self.assertEqual(receipt, reason if known else None)
                self.ray.get.return_value = [receipt, (0, 2, 'frozen')]
                expected = reason if known else 'skyrl_projection_worker_admission'
                with self.assertRaisesRegex(Exception, '^UNSUPPORTED:' + expected + '$'):
                    adapter._check_policy_workers(self.actors, 'frozen', 8)
        with patch('akavion._profile.check_sources', side_effect=ImportError('private path')):
            self.assertEqual(adapter._worker_receipt(None), 'skyrl_projection_worker_stack')

    def test_modified_worker_sources_refuse_without_payload(self):
        with patch('akavion._profile.check_sources', side_effect=ValueError('private worker exception')):
            self.assertIsNone(adapter._worker_receipt(None))


@unittest.skipUnless(os.environ.get('SKYRL_PROJECTION_REAL') == '1', 'requires pinned SkyRL Megatron environment')
class SkyRLBatchTests(unittest.TestCase):
    def test_pinned_worker_admission_without_loading_model_weights(self):
        from skyrl.backends.skyrl_train.workers.megatron.megatron_worker import PolicyWorker

        # Exercise the actual Ray and SkyRL wrappers. Training on live
        # actors supplies the distributed rank, world size and weights.
        actor = object.__new__(PolicyWorker.__ray_metadata__.modified_class)
        actor.cfg = SimpleNamespace(strategy='megatron')
        actor._rank, actor._world_size = 0, 1
        from akavion_runtime import native
        self.assertEqual(adapter._worker_receipt(actor), (0, 1, native.binding()['artifact_sha256']))

    def test_pickle_and_real_host_loss_inputs_after_projection(self):
        import torch
        from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch
        from skyrl.backends.skyrl_train.workers.megatron.megatron_worker import MegatronWorker
        from skyrl.backends.skyrl_train.workers.worker_utils import BaseBatchIterator

        # GRPO returns and advantages start equal. Normalized policy advantages
        # have separate storage by the time _execute_training_step stages them.
        returns = torch.arange(128, dtype=torch.float32).reshape(4, 32)
        batch = TrainingInputBatch({
            'sequences': torch.arange(144).reshape(4, 36),
            'attention_mask': torch.ones(4, 36, dtype=torch.int64),
            'action_log_probs': torch.zeros_like(returns),
            'advantages': returns / 64,
            'returns': returns,
            'loss_mask': torch.ones_like(returns),
            'response_mask': torch.ones_like(returns),
        })
        batch.metadata = {'response_length': 32}
        projected = adapter.project_policy_batch(batch)
        wire = [pickle.dumps(item, protocol=5) for item in (batch, projected)]
        self.assertLess(len(wire[1]), len(wire[0]))
        self.assertIn('returns', batch)
        self.assertNotIn('returns', projected)
        self.assertIs(projected.metadata, batch.metadata)
        self.assertTrue(all(projected[key] is batch[key] for key in projected))
        worker = SimpleNamespace(enable_router_replay=False, enable_sample_support_replay=False)
        normalization = object()
        inputs = []
        for payload in wire:
            restored = pickle.loads(payload)
            experience = BaseBatchIterator.batch_to_experience(restored)
            host = MegatronWorker._host_microbatch(worker, experience, normalization)
            inputs.append(host)
        self.assertEqual(type(inputs[0]), type(inputs[1]))

        def compare(a, b):
            if dataclasses.is_dataclass(a):
                self.assertIs(type(a), type(b))
                for field in dataclasses.fields(a):
                    compare(getattr(a, field.name), getattr(b, field.name))
            elif isinstance(a, torch.Tensor):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            else:
                self.assertEqual(a, b)

        compare(*inputs)


if __name__ == '__main__':
    unittest.main()
