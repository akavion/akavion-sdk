"""Opt-in, source-bound, nonmutating PEFT weight materialization for the pilot.

E over reals; numerically different from upstream after a nonzero-delta sync.
No engine execution, outcome or performance guarantee follows from CPU parity.
"""
import hashlib
import importlib.util
from pathlib import Path
from types import MethodType

from . import pins
from .status import invalid, require, unsupported

UPSTREAM = 'upstream_peft_merge_unmerge'
OUT_OF_PLACE = 'peft_out_of_place'
MIRROR_SCOPE = 'peft_out_of_place_mirror_only_no_engine_sync'
PEFT_SOURCES = {
    'peft_model.py': '2307ebeb101baff53b19ce5a0f109885d99b64ab147d67cba19719b6097c3e10',
    'tuners/lora/layer.py': '39e2f6908c9f3faf4d2de2b6ecfdf44c96d2cae67b8155ed1b51bc67fb25b734',
    'tuners/lora/model.py': '9eec396e506134e50afa41ff21b2608a3307f8f07207f460506d2da33d7bc2f7',
    'tuners/tuners_utils.py': 'd5b6a92d8f0b5325951519e81d2ed9debcba6ace1028e887958dd5e5188be66a',
    'utils/other.py': '9b0cdf3c607d1ffc679f17af2e8b977307b36857b8410bb06ce44bff719e0bdd',
}
PROJECTIONS = frozenset(('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'))


def validate_mode(mode):
    require(mode in (UPSTREAM, OUT_OF_PLACE), unsupported('weight_sync_mode_unsupported'))
    return mode


def declaration(mode):
    """Verify the sources before opting in; the default adds no artifact fields."""
    validate_mode(mode)
    if mode == UPSTREAM:
        return {}
    spec = importlib.util.find_spec('peft')
    require(spec is not None and spec.submodule_search_locations, unsupported('weight_sync_source_changed'))
    root = Path(next(iter(spec.submodule_search_locations)))
    require(pins.public_version(pins.installed_version('peft')) == '0.17.1',
            unsupported('weight_sync_source_changed'))
    for directory, sources in ((root, PEFT_SOURCES), (pins.trl_root(), pins.TRL_VLLM_SOURCES)):
        for name, expected in sources.items():
            path = directory / name
            require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                    unsupported('weight_sync_source_changed'))
    return dict(weight_sync=dict(mode=OUT_OF_PLACE, peft_sources=dict(PEFT_SOURCES)))


def layers(model):
    """Refuse everything outside the single-adapter, dense bf16 pilot scope."""
    import torch
    from peft import LoraConfig, PeftModel, PeftModelForCausalLM
    from peft.tuners.lora.layer import Linear, LoraLayer
    from transformers import Qwen2ForCausalLM, Qwen3ForCausalLM
    require(type(model) in (PeftModel, PeftModelForCausalLM)
            and list(model.peft_config) == ['default'] and model.active_adapters == ['default']
            and model.prefix == 'lora_' and not getattr(model, 'modules_to_save', None),
            unsupported('weight_sync_adapter_unsupported'))
    require(type(model.get_base_model()) in (Qwen2ForCausalLM, Qwen3ForCausalLM),
            unsupported('weight_sync_layer_unsupported'))
    config = model.peft_config['default']
    require(type(config) is LoraConfig and config.r == 16 and config.lora_alpha == 32
            and config.lora_dropout == 0 and config.bias == 'none' and config.init_lora_weights is True
            and set(config.target_modules) == PROJECTIONS
            and all(not getattr(config, name, None) for name in (
                'use_dora', 'lora_bias', 'modules_to_save', 'fan_in_fan_out', 'use_rslora',
                'rank_pattern', 'alpha_pattern', 'layer_replication', 'target_parameters',
                'layers_to_transform', 'layers_pattern',
                'trainable_token_indices', 'megatron_config', 'loftq_config', 'eva_config',
                'corda_config', 'alora_invocation_tokens')),
            unsupported('weight_sync_adapter_unsupported'))
    require(not any(getattr(model, name, False) for name in ('is_loaded_in_4bit', 'is_loaded_in_8bit')),
            unsupported('weight_sync_layer_unsupported'))
    result = {}
    adapter_params = set()
    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        require(type(module) is Linear and type(module.base_layer) is torch.nn.Linear
                and not module.fan_in_fan_out and not module.disable_adapters and not module.merged
                and module.active_adapters == ['default'] and not module.lora_variant
                and not any(module.use_dora.values()) and not any(module.lora_bias.values())
                and list(module.lora_A) == list(module.lora_B) == ['default']
                and module.scaling == {'default': 2.0}
                and not module.base_layer.weight.requires_grad
                and module.base_layer.weight.dtype == torch.bfloat16
                and name.rsplit('.', 1)[-1] in PROJECTIONS,
                unsupported('weight_sync_layer_unsupported'))
        a, b = module.lora_A['default'], module.lora_B['default']
        require(type(a) is torch.nn.Linear and type(b) is torch.nn.Linear
                and a.bias is None and b.bias is None
                and a.weight.dtype == b.weight.dtype and a.weight.dtype in (torch.bfloat16, torch.float32)
                and a.weight.device == b.weight.device == module.base_layer.weight.device
                and a.weight.shape == (16, module.base_layer.in_features)
                and b.weight.shape == (module.base_layer.out_features, 16),
                unsupported('weight_sync_layer_unsupported'))
        adapter_params.update((id(a.weight), id(b.weight)))
        result[name + '.base_layer.weight'] = module
    require(result and {name.rsplit('.', 2)[0].rsplit('.', 1)[-1] for name in result} == PROJECTIONS
            and len(result) == 7 * model.config.num_hidden_layers
            and all(not p.requires_grad or id(p) in adapter_params for p in model.parameters()),
            unsupported('weight_sync_layer_unsupported'))
    # named_parameters() normally hides aliases of the same Parameter. Inspect
    # every name before allowing upstream's deduplicated materialization order.
    storage = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        storage.setdefault((p.device, p.untyped_storage().data_ptr()), []).append((name, p))
    for aliases in storage.values():
        # Qwen3-4B's untouched embedding/lm_head tie is upstream-supported. Any
        # alias involving adapted weights would change merge semantics and refuses.
        ordinary_tie = ({name for name, _p in aliases} == {
            'base_model.model.model.embed_tokens.weight', 'base_model.model.lm_head.weight'}
            and len({id(p) for _name, p in aliases}) == 1
            and all(not p.requires_grad for _name, p in aliases))
        require(len(aliases) == 1 or ordinary_tie, unsupported('weight_sync_tied_storage_unsupported'))
    require(all(not any(part in name for part in ('original_module', 'modules_to_save.', '_checkpoint_wrapped_module.'))
                for name, _p in model.named_parameters()), unsupported('weight_sync_layer_unsupported'))
    return result


def named_parameters(model):
    """Yield pinned TRL names/order and PEFT merged bytes without any model writes."""
    import torch
    wrapped = layers(model)
    for name, parameter in model.named_parameters():
        original = name
        name = name.removeprefix('base_model.model.').replace('.base_layer', '')
        if model.prefix in name:
            continue
        # modules_to_save and wrappers are refused, rather than partially emulated.
        require('original_module' not in name and 'modules_to_save.' not in name
                and '_checkpoint_wrapped_module.' not in name,
                unsupported('weight_sync_layer_unsupported'))
        with torch.no_grad():
            if original in wrapped:
                layer = wrapped[original]
                a = layer.lora_A['default'].weight.detach()
                b = layer.lora_B['default'].weight.detach()
                # Exact pinned PEFT CPU bf16 arithmetic, without its adapter .data reassignment.
                cast = b.device.type == 'cpu' and b.dtype == torch.bfloat16
                delta = (b.float() @ a.float() if cast else b @ a) * layer.scaling['default']
                if cast:
                    delta = delta.to(b.dtype)
                # add_ on owned storage preserves the upstream destination-dtype rounding
                # even when LoRA is fp32 and the frozen base weight is bf16.
                value = parameter.detach().clone()
                value.add_(delta)
            else:
                value = parameter.detach()
        yield name, value


def frozen_digest(model):
    from .replay import tensor_bytes
    from .replay_io import canonical
    hasher = hashlib.sha256()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            hasher.update(canonical([name, str(p.dtype), list(p.shape)]))
            hasher.update(tensor_bytes(p))
    return hasher.hexdigest()


def check_frozen(trainer, *, constructed=False):
    guard = getattr(trainer, '_akavion_weight_sync_guard', None)
    mode = getattr(trainer, '_akavion_weight_sync_mode', UPSTREAM)
    if mode == OUT_OF_PLACE or getattr(trainer, '_akavion_required_weight_sync', None) == OUT_OF_PLACE:
        require(guard is not None and mode == OUT_OF_PLACE, invalid('weight_sync_mode_mismatch'))
    if guard is not None:
        execution_scope(trainer, constructed=constructed)
        require(frozen_digest(trainer.model) == guard['frozen'], invalid('weight_sync_frozen_drift'))
        engine = guard['engine']
        if engine is not None:
            engine_scope(engine)
            require(getattr(engine._iter_named_params, '__func__', None) is _iter_named_params
                    and engine.model is trainer.model and engine.accelerator is trainer.accelerator,
                    invalid('weight_sync_mode_mismatch'))


def _iter_named_params(engine):
    # Source and engine compatibility were admitted before training. Placement
    # and shape checks below concern the tensors being materialized.
    placement(engine.model, engine.accelerator.device)
    yield from named_parameters(engine.model)


def engine_scope(engine):
    require(engine.mode == 'colocate' and not engine._dist.is_fsdp
            and engine.accelerator.num_processes == 1
            and getattr(engine.accelerator.distributed_type, 'value', None) == 'NO'
            and engine.tensor_parallel_size == 1, unsupported('weight_sync_execution_unsupported'))


def _current_cuda_index():
    import torch
    return torch.cuda.current_device()


def device_key(device):
    """Resolve the device a tensor or accelerator actually means.

    Accelerate reports a single GPU as unindexed ``cuda`` while parameters
    live on ``cuda:N``; ``torch.device('cuda') != torch.device('cuda:0')``.
    An unindexed CUDA device means the current CUDA device, so it is resolved
    to that index. A parameter on any other index still differs. CPU has one
    device. Other device types keep their exact identity.
    """
    if device.type == 'cuda':
        return 'cuda', _current_cuda_index() if device.index is None else device.index
    if device.type == 'cpu':
        return 'cpu', None
    return device.type, device.index


def placement(model, device, *, constructed=False):
    """Require every parameter on the training device.

    At construction (``constructed=True``) HF Trainer may still hold a model
    loaded on CPU; it moves to the training device before the first step. Then
    all parameters must share one device, which is CPU or the training device.
    At the first engine sync and at every later check they must all be on the
    training device, so the engine never receives bytes from another device.
    """
    target = device_key(device)
    keys = {device_key(p.device) for p in model.parameters()}
    allowed = {target, ('cpu', None)} if constructed else {target}
    require(len(keys) == 1 and keys <= allowed, unsupported('weight_sync_execution_unsupported'))


def execution_scope(trainer, *, constructed=False):
    accelerator = trainer.accelerator.device
    require(trainer.accelerator.num_processes == 1
            and getattr(trainer.accelerator.distributed_type, 'value', None) == 'NO'
            and not getattr(trainer, 'is_fsdp_enabled', False)
            and not getattr(trainer, 'is_deepspeed_enabled', False)
            and trainer.use_vllm and trainer.args.vllm_mode == 'colocate'
            and trainer.args.vllm_tensor_parallel_size == 1
            and trainer.args.bf16 and not trainer.args.fp16
            and accelerator.type in ('cpu', 'cuda'),
            unsupported('weight_sync_execution_unsupported'))
    placement(trainer.model, accelerator, constructed=constructed)


def install(trainer, mode, *, replay=False):
    """Install on this engine instance only; unsupported explicit modes never fall back."""
    validate_mode(mode)
    if mode == UPSTREAM:
        return
    declaration(mode)
    execution_scope(trainer, constructed=True)
    layers(trainer.model)
    engine = None
    if not replay:
        from trl.generation.vllm_generation import VLLMGeneration
        engine = trainer.vllm_generation
        require(type(engine) is VLLMGeneration and engine.model is trainer.model
                and engine.accelerator is trainer.accelerator
                and '_iter_named_params' not in vars(engine), unsupported('weight_sync_execution_unsupported'))
        engine_scope(engine)
        engine._iter_named_params = MethodType(_iter_named_params, engine)
    trainer._akavion_weight_sync_mode = mode
    trainer._akavion_weight_sync_guard = dict(frozen=frozen_digest(trainer.model), engine=engine)


def trainer_class(base):
    class WeightSyncTrainer(base):
        _akavion_required_weight_sync = OUT_OF_PLACE
        _akavion_weight_sync_failed = False

        def train(self, *args, **kwargs):
            try:
                # The model may still be on CPU until HF Trainer prepares it.
                check_frozen(self, constructed=True)
                result = super().train(*args, **kwargs)
                return result
            except BaseException:
                self._akavion_weight_sync_failed = True
                raise
    return WeightSyncTrainer


def finish(trainer):
    """A caught training/guard failure cannot produce a clean decorated terminal."""
    require(trainer is not None and not getattr(trainer, '_akavion_weight_sync_failed', False),
            invalid('weight_sync_run_failed'))
    require(getattr(trainer, '_akavion_weight_sync_mode', None) == OUT_OF_PLACE,
            invalid('weight_sync_mode_mismatch'))
