"""Opt-in source-executed veRL control-flow comparison, not tensor/Ray evidence.

Requires an existing native module and a local copy of the exact public pin.
Reads/verifies the compiled pin set before executing selected upstream functions;
strips annotations/decorators only. Framework communication/tensors are doubles.
No dependency installation, network, framework package import, or GPU work.
"""
import argparse
import ast
from contextlib import nullcontext
import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys


def method(root, path, class_name, method_name):
    tree = ast.parse((root / path).read_bytes())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    node.decorator_list = []
    node.returns = None
    for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
        arg.annotation = None
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {}
    exec(compile(module, str(root / path), 'exec'), namespace)
    return node, namespace


class Batch:
    def __init__(self, rows, **options):
        self.shape = (rows,)
        self.options = options

    def __contains__(self, key):
        return False  # No physical input_ids/collectives in this control-flow double.


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--module-dir', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.module_dir.resolve()))
    native = importlib.import_module('_akavion_verl_cpp')
    root = args.source_root.resolve(strict=True)
    for path, expected in native.source_pins().items():
        data = (root / path).read_bytes()
        actual = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if actual != expected:
            raise ValueError('pinned_public_source_mismatch')
    engine_node, engine_globals = method(root, 'verl/workers/engine/base.py', 'BaseEngine', 'train_batch')
    engine_globals['maybe_fix_3d_position_ids'] = lambda data: None
    engine_train = engine_globals['train_batch']
    worker_node, worker_globals = method(root, 'verl/workers/engine_workers.py', 'TrainingWorker', 'train_mini_batch')
    # Names resolve only when the function is called; selected source remains unchanged.
    worker_globals.update({
        'maybe_fix_3d_position_ids': lambda data: None,
        'Timer': lambda **kwargs: nullcontext(), 'NonTensorData': lambda value: value,
        'torch': SimpleNamespace(profiler=SimpleNamespace(record_function=lambda *args: nullcontext())),
    })

    def iterator(data, mini_batch_size, epochs, seed, dataloader_kwargs):
        assert data.shape[0] % mini_batch_size == 0
        return (Batch(mini_batch_size) for _ in range(data.shape[0] // mini_batch_size * epochs))

    worker_globals['tu'] = SimpleNamespace(
        pop=lambda data, key, default=None: data.options.pop(key, default),
        assign_non_tensor=lambda data, **kwargs: data.options.update(kwargs), make_iterator=iterator)
    worker_train = worker_globals['train_mini_batch']

    class Engine:
        def __init__(self, dp):
            self.dp = dp
            self.events = []

        def get_data_parallel_size(self): return self.dp
        def get_data_parallel_rank(self): return 0
        def train_mode(self, **kwargs): return nullcontext()
        def is_mp_src_rank_with_outputs(self): return False
        def optimizer_zero_grad(self): self.events.append('zero_grad')
        def optimizer_step(self): self.events.append('optimizer_step')
        def forward_backward_batch(self, data, loss, forward_only):
            assert not forward_only
            self.events.append('forward_backward')
            return {'metrics': {}}

    fixture_source = Path(__file__).resolve().parents[2] / 'cpp/runtime/verl/tests/binding_test.py'
    fixture_node = next(n for n in ast.parse(fixture_source.read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'fixture')
    fixture_globals = {'native': native}
    exec(compile(ast.Module(body=[fixture_node], type_ignores=[]), str(fixture_source), 'exec'), fixture_globals)
    counts = []
    # Prompt batch8 x rollout4 ->32 trajectories. Native same mini-batch policy
    # admits only the first geometry; genuine upstream worker + BaseEngine
    # source executes 1, 2, 2 optimizer updates respectively in this double.
    for prompt_mini_batch, epochs in [(8, 1), (4, 1), (8, 2)]:
        engine = Engine(4)
        worker = SimpleNamespace(engine=engine, profiler=SimpleNamespace(step=lambda: None))
        worker.train_batch = lambda batch: engine_train(engine, batch, lambda *args: None)
        worker_train(worker, Batch(8, mini_batch_size=prompt_mini_batch * 4, epochs=epochs))
        steps = engine.events.count('optimizer_step')
        assert engine.events == ['zero_grad', 'forward_backward', 'optimizer_step'] * steps
        facts = fixture_globals['fixture']()
        facts['config']['ppo_mini_batch_size'] = prompt_mini_batch
        facts['config']['ppo_epochs'] = epochs
        decision = json.loads(native.verl_admit(json.dumps(facts)))
        assert decision['admitted'] == (steps == 1)
        assert decision['scope'] == 'configuration_only'
        counts.append(steps)
    assert counts == [1, 2, 2]
    # Verify the actual source driver computes mini_batch = config mini_batch*n,
    # passes ppo_epochs and contains no old-logprob recomputation in actor update.
    update_node, _ = method(root, 'verl/trainer/ppo/v1/trainer_base.py', 'PPOTrainer', '_update_actor')
    expressions = ast.unparse(update_node)
    assert 'ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n' in expressions
    assert "'epochs': self.config.actor_rollout_ref.actor.ppo_epochs" in expressions
    assert '_compute_old_log_prob' not in expressions
    assert sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and
               n.func.attr == 'optimizer_step' for n in ast.walk(engine_node)) == 1
    assert any(isinstance(n, ast.For) for n in ast.walk(worker_node))
    print(json.dumps({'evidence': 'source_executed_control_flow_with_framework_doubles',
                      'optimizer_step_counts': counts, 'tensor_ray_gpu_execution': False}))


if __name__ == '__main__':
    main()
