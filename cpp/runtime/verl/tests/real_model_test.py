"""Native custody over real pinned Transformers/Torch objects, CPU only.

This exercises the same model_facts path as worker admission, without fabricating
an engine or worker. It establishes no Ray, FSDP, GPU, or optimization acceptance.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--module-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.module_dir.resolve()), str(Path(__file__).resolve().parents[1])]
    import _akavion_verl_cpp as native
    import torch
    import transformers
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaModel, LlamaRotaryEmbedding
    import transformers.activations as activations
    assert transformers.__version__ == '5.9.0'
    assert torch.__version__.split('+')[0] == '2.11.0'
    torch.set_num_threads(1)
    torch.manual_seed(7)
    config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         attention_dropout=0.0, attn_implementation='sdpa')
    model = LlamaForCausalLM(config)
    observations = []

    def inspect():
        started = time.perf_counter_ns()
        result = native.inspect_model(model, config)
        observations.append({'kind': 'accepted', 'sha256': result['sha256'],
                             'inspect_wall_ns': time.perf_counter_ns() - started})
        return result

    def refused(label, expected):
        try:
            native.inspect_model(model, config)
        except ValueError as error:
            assert str(error) == expected, (label, str(error), expected)
            observations.append({'kind': 'refused', 'case': label, 'reason': str(error)})
        else:
            raise AssertionError(label + ' unexpectedly admitted')

    @contextmanager
    def altered_cell(function, name, value):
        index = function.__code__.co_freevars.index(name)
        cell = function.__closure__[index]
        previous = cell.cell_contents
        cell.cell_contents = value
        try:
            yield
        finally:
            cell.cell_contents = previous

    stack = native.inspect_stack()
    from verl.trainer.main_ppo import TaskRunnerV1
    traced = TaskRunnerV1.__ray_metadata__.modified_class.run
    prior = traced.__wrapped__
    traced.__wrapped__ = lambda *args, **kwargs: None
    try:
        try:
            native.inspect_stack()
        except ValueError as error:
            assert str(error) == 'verl_wrapper_closure'
            observations.append({'kind': 'refused', 'case': 'ray_tracing_target', 'reason': str(error)})
        else:
            raise AssertionError('Ray tracing target change admitted')
    finally:
        traced.__wrapped__ = prior
    before = inspect()
    inputs = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])
    result = model(input_ids=inputs, labels=inputs)
    result.loss.backward()
    grad_norm = sum(float(p.grad.float().square().sum()) for p in model.parameters() if p.grad is not None) ** 0.5
    assert grad_norm > 0
    after = inspect()
    assert before['sha256'] == after['sha256'], 'model custody changed after a genuine forward/backward'
    wrappers = [LlamaForCausalLM.forward, LlamaModel.forward,
                LlamaModel.forward.__wrapped__, LlamaRotaryEmbedding.forward,
                LlamaRotaryEmbedding.forward.__wrapped__]
    for number, function in enumerate(wrappers):
        previous = function.__wrapped__
        function.__wrapped__ = lambda *args, **kwargs: None
        try:
            refused('wrapped_target_' + str(number), 'verl_wrapper_closure')
        finally:
            function.__wrapped__ = previous
    with altered_cell(LlamaModel.forward.__wrapped__, 'tie_last_hidden_states', False):
        refused('capturing_tie_false', 'verl_wrapper_closure')
    with altered_cell(LlamaRotaryEmbedding.forward, 'ctx_factory', torch.enable_grad().clone):
        refused('grad_context_changed', 'verl_wrapper_closure')
    rope = LlamaRotaryEmbedding.forward.__wrapped__
    for name in ['dynamic_frequency_update', 'longrope_frequency_update', 'rope_forward']:
        with altered_cell(rope, name, lambda *args, **kwargs: None):
            refused('rope_' + name, 'verl_wrapper_closure' if name == 'rope_forward' else 'verl_loaded_method')
    prior = LlamaDecoderLayer.forward
    LlamaDecoderLayer.forward = torch.no_grad()(prior)
    try:
        refused('known_wrapper_on_wrong_class', 'verl_model_wrapper_order')
    finally:
        LlamaDecoderLayer.forward = prior
    prior = activations.SiLUActivation
    activations.SiLUActivation = type('SiLUActivation', (torch.nn.Module,), {})
    try:
        refused('canonical_activation_replaced', 'verl_custom_model')
    finally:
        activations.SiLUActivation = prior
    layer = model.model.layers[0].mlp
    prior = layer.act_fn
    layer.act_fn = torch.nn.RReLU()
    try:
        refused('unsupported_stochastic_module', 'verl_custom_model')
    finally:
        layer.act_fn = prior
    layer = model.model.layers[0].self_attn
    layer.forward = lambda *args, **kwargs: None
    try:
        refused('instance_forward_override', 'verl_custom_model')
    finally:
        del layer.forward
    prior = torch.nn.Linear.forward
    torch.nn.Linear.forward = torch.nn.Identity.forward
    try:
        refused('same_source_file_class_forward_substitution', 'verl_custom_model')
    finally:
        torch.nn.Linear.forward = prior
    original_rope = config.rope_parameters
    for rope_type in ['dynamic', 'longrope']:
        config.rope_parameters = {**original_rope, 'rope_type': rope_type, 'factor': 2.0}
        try:
            refused('stateful_config_rope_' + rope_type, 'verl_rope_type')
        finally:
            config.rope_parameters = original_rope
    rotary = model.model.rotary_emb
    original_rope = rotary.rope_type
    rotary.rope_type = 'dynamic'
    try:
        refused('stateful_rotary_instance', 'verl_rope_type')
    finally:
        rotary.rope_type = original_rope
    from verl.single_controller.base.decorator import register, Dispatch
    prior = LlamaDecoderLayer.forward
    LlamaDecoderLayer.forward = register(dispatch_mode=Dispatch.ONE_TO_ALL)(prior)
    try:
        refused('verl_wrapper_on_model_forward', 'verl_unknown_wrapper')
    finally:
        LlamaDecoderLayer.forward = prior
    assert inspect()['sha256'] == before['sha256']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'torch': torch.__version__, 'transformers': transformers.__version__,
                          'module_sha256': hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                          'loss': float(result.loss.detach()), 'gradient_norm': grad_norm,
                          'stack': stack, 'observations': observations, 'facts': before['facts']}, indent=2) + '\n')
    print('REAL_MODEL_NATIVE_CUSTODY_PASS', len(observations))


if __name__ == '__main__':
    main()
