"""Engine-boundary guards independent of GPU imports or filesystem timing."""
import asyncio
import inspect
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'python'))
from akavion import _verl_usage as usage

class VerlUsage(unittest.TestCase):
    def test_scalar_batches_and_rejected_empty_abort(self):
        calls=[]
        aggregate=ModuleType('akavion._usage_aggregate')
        aggregate.get_batcher=lambda _: SimpleNamespace(record=lambda counters,**kw:calls.append(counters))
        with patch.dict(sys.modules, {'akavion._usage_aggregate':aggregate}):
            usage._publish_result('unused',5,SimpleNamespace(token_ids=[1,2],extra_fields={'num_cached_tokens':3}))
            usage._publish_result('unused',5,SimpleNamespace(token_ids=[],stop_reason='aborted'))
            usage._publish_result('unused',5,SimpleNamespace(token_ids=[1],stop_reason='aborted',extra_fields={}))
        self.assertEqual(calls,[dict(input_tokens=5,output_tokens=2,requests=1,cache_read_tokens=3,prefill_tokens=2),
                                dict(input_tokens=5,output_tokens=1,requests=1)])

    def test_signature_errors_cancellation_and_return_identity(self):
        result=object()
        async def original(server,prompt_ids,sampling_params,request_id): return result
        module=SimpleNamespace(vLLMHttpServer=type('Server',(),{'generate':original}))
        usage._install(module)
        self.assertEqual(inspect.signature(module.vLLMHttpServer.generate),inspect.signature(original))
        with self.assertRaises(TypeError): inspect.signature(module.vLLMHttpServer.generate).bind(object(),[])
        usage._DESCRIPTOR='unused'
        with patch.object(usage,'_owned_server',return_value=False):
            self.assertIs(asyncio.run(module.vLLMHttpServer().generate([],{},'id')),result)
        for failure in (RuntimeError('original'),asyncio.CancelledError()):
            async def failed(*args,**kwargs): raise failure
            usage._ORIGINAL=failed
            with self.assertRaises(type(failure)) as caught: asyncio.run(usage._generate(object(),prompt_ids=[]))
            self.assertIs(caught.exception,failure)

    def test_policy_server_scope_excludes_pd_reward_teacher_and_vlm(self):
        ray=ModuleType('ray')
        name=['vllm_server_0_0']
        ray.get_runtime_context=lambda:SimpleNamespace(get_actor_name=lambda:name[0])
        server=SimpleNamespace(_disaggregation_role='null',model_config=SimpleNamespace(processor=None))
        with patch.dict(sys.modules,{'ray':ray}):
            self.assertTrue(usage._owned_server(server))
            for actor in ('vllm_server_reward_0_0','vllm_server_teacher_0_0','unrelated','vllm_server_0_0_suffix'):
                name[0]=actor
                self.assertFalse(usage._owned_server(server))
            name[0]='vllm_server_0_0'
            server._disaggregation_role='prefill'; self.assertFalse(usage._owned_server(server))
            server._disaggregation_role='null';server.model_config.processor=object()
            self.assertFalse(usage._owned_server(server))

    def test_normalized_lengths_without_reading_token_values(self):
        self.assertEqual(usage._prompt_count({'input_ids':((1,2,3),)}),3)
        class Tensor:
            shape=(1,7)
            def tolist(self): raise AssertionError('no token materialization')
        self.assertEqual(usage._prompt_count(Tensor()),7)
        self.assertIsNone(usage._prompt_count(SimpleNamespace(shape=(2,7))))

    def test_setup_is_lazy_and_preserves_customer_dotted_hook(self):
        module_name='verl.workers.rollout.vllm_rollout.vllm_async_server'
        previous=ModuleType('akavion_test_previous_hook'); calls=[]
        previous.setup=lambda:calls.append('previous')
        old=list(sys.meta_path)
        try:
            with patch.dict(sys.modules,{'akavion_test_previous_hook':previous}),patch.object(usage.importlib,'import_module',wraps=usage.importlib.import_module) as imports:
                usage._worker_setup('descriptor','akavion_test_previous_hook.setup')
                self.assertEqual(calls,['previous'])
                self.assertNotIn(module_name,[call.args[0] for call in imports.call_args_list])
        finally: sys.meta_path[:]=old

    def test_pd_configuration_does_not_install_hook(self):
        ray=SimpleNamespace(is_initialized=lambda:False,init=object())
        config=SimpleNamespace(trainer=SimpleNamespace(nnodes=1),actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(name='vllm',disaggregation=SimpleNamespace(enabled=True))))
        with usage.prepare(ray,SimpleNamespace(),config) as descriptor: self.assertIsNone(descriptor)

if __name__=='__main__': unittest.main()
