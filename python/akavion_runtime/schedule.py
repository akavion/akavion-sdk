"""Production 4-toggle schedule runtime for pinned TRL GRPOTrainer.

Supports all 16 boolean combinations of:
  - rescore_fusion (rf)
  - zero_advantage_row_packing (rp)
  - witness_elision (we)
  - fast_weight_sync (fws)

Supports multi-turn GRPO batches with optional binary ``tool_mask``
(``effective_loss_mask = completion_mask * tool_mask``). Zero-row witness
finiteness checks on ``old_per_token_logps`` and ``importance_sampling_ratio``
cover the entire row (including masked tool positions where IEEE-754
``NaN * 0`` would still produce ``NaN`` in baseline), while sampler logprob
finiteness and entropy surrogates evaluate over ``effective_loss_mask``.

Heavy framework packages (`torch`, `trl`, `peft`, `transformers`, `accelerate`) are
imported lazily inside functions/classes so importing this module never imports
them. Private research modules are never imported here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
import time
from types import MethodType
import weakref

from . import composed, elision, row_packing, weight_sync
from . import rescore_fusion as fusion
from .status import Refusal, invalid, require, unsupported

_SMALL_MODEL_DIGEST_BYTES = 64 * 1024 * 1024
_DIGEST_CHUNK_BYTES = 4 * 1024 * 1024
_UNFUSED_RP_REQUIRED_KEYS = (
    'prompt_ids',
    'prompt_mask',
    'completion_ids',
    'completion_mask',
    'advantages',
    'old_per_token_logps',
    'importance_sampling_ratio',
)
_UNFUSED_RP_OPTIONAL_ROW_KEYS = (
    'sampling_per_token_logps',
    'tool_mask',
    row_packing.SCORED_ENTROPY,
)
_UNFUSED_RP_ROW_KEYS = _UNFUSED_RP_REQUIRED_KEYS + _UNFUSED_RP_OPTIONAL_ROW_KEYS
_LORA_FORBIDDEN_CONFIG_FIELDS = (
    'use_dora',
    'lora_bias',
    'modules_to_save',
    'fan_in_fan_out',
    'use_rslora',
    'rank_pattern',
    'alpha_pattern',
    'layer_replication',
    'target_parameters',
    'layers_to_transform',
    'layers_pattern',
    'trainable_token_indices',
    'megatron_config',
    'loftq_config',
    'eva_config',
    'corda_config',
    'alora_invocation_tokens',
)


@dataclass
class ScheduleCounters:
    """Runtime counters attached as `trainer.akavion_schedule`."""

    rescore_fusion: bool = False
    zero_advantage_row_packing: bool = False
    witness_elision: bool = False
    fast_weight_sync: bool = False

    elided_witness_windows: int = 0
    elided_witness_microbatches: int = 0
    elided_witness_rows: int = 0
    elided_witness_tokens: int = 0
    witness_metrics_surrogate: bool = False
    guard_fallback_windows: dict = field(default_factory=dict)
    unpacked_probes: int = 0
    unpacked_probe_failures: int = 0
    unpacked_probe_rows: int = 0
    unpacked_zero_filled_gradients: int = 0
    witness_guard_seconds: float = 0.0

    sync_calls: int = 0
    initial_full_syncs: int = 0
    direct_lora_syncs: int = 0
    batched_full_syncs: int = 0
    stationary_sync_skips: int = 0
    synced_tensors: int = 0
    skipped_frozen_tensors: int = 0
    sync_seconds: float = 0.0
    frozen_verified_end: bool = False

    def _bind(self, owner):
        try:
            self._owner_ref = weakref.ref(owner)
            self._owner = None
        except TypeError:
            self._owner_ref = None
            self._owner = owner
        return self

    def count_fallback(self, reason):
        self.guard_fallback_windows[reason] = self.guard_fallback_windows.get(reason, 0) + 1

    def as_dict(self):
        data = asdict(self)
        owner_ref = getattr(self, '_owner_ref', None)
        owner = owner_ref() if owner_ref is not None else getattr(self, '_owner', None)
        composed_counters = getattr(owner, 'composed_exact', None) if owner is not None else None
        if composed_counters is not None:
            composed_dict = composed_counters.as_dict()
            data.setdefault('pinned_windows', dict(composed_dict.get('pinned_windows') or {}))
        else:
            if owner is not None:
                rf_counters = getattr(owner, 'rescore_fusion', None)
                if rf_counters is not None and hasattr(rf_counters, 'as_dict'):
                    rf_dict = rf_counters.as_dict()
                    data['rescore_fusion_counters'] = rf_dict
                    for key, value in rf_dict.items():
                        data.setdefault(key, value)
                rp_counters = getattr(owner, 'akavion_row_packing', None)
                if rp_counters is not None and hasattr(rp_counters, 'as_dict'):
                    rp_dict = rp_counters.as_dict()
                    data['row_packing_counters'] = rp_dict
                    for key, value in rp_dict.items():
                        data.setdefault(key, value)
            data.setdefault('pinned_windows', {})
        return data


def _trainable_finite(model):
    import torch

    trainable = [p.detach() for p in model.parameters() if p.requires_grad]
    if not trainable:
        return True
    with torch.no_grad():
        return bool(torch.isfinite(torch.stack([p.float().sum() for p in trainable])).all())


def _witness_elision_static_reason(trainer, *, allow_single_step):
    args = trainer.args
    loss_type = getattr(trainer, 'loss_type', getattr(args, 'loss_type', None))
    if loss_type != 'dr_grpo':
        return 'loss_type'
    beta = float(getattr(trainer, 'beta', getattr(args, 'beta', 0.0)))
    args_beta = float(getattr(args, 'beta', 0.0))
    if beta != 0.0 or args_beta != 0.0:
        return 'beta'
    if float(getattr(args, 'entropy_coef', 0.0)) != 0.0:
        return 'entropy_coef'
    if bool(getattr(args, 'use_adaptive_entropy', False)) or bool(getattr(trainer, '_entropy_bonus_enabled', False)):
        return 'entropy_bonus'
    top_q = float(getattr(trainer, 'top_entropy_quantile', getattr(args, 'top_entropy_quantile', 1.0)))
    if top_q != 1.0:
        return 'top_entropy_quantile'
    num_iter = int(getattr(trainer, 'num_iterations', getattr(args, 'num_iterations', 1)))
    if num_iter != 1:
        return 'num_iterations'
    is_level = getattr(trainer, 'importance_sampling_level', getattr(args, 'importance_sampling_level', 'token'))
    if is_level != 'token':
        return 'importance_sampling_level'
    spg = int(getattr(args, 'steps_per_generation', 0))
    gas = int(getattr(args, 'gradient_accumulation_steps', 0))
    min_steps = 1 if allow_single_step else 2
    if spg != gas or gas < min_steps:
        return 'accumulation_window'
    if bool(getattr(trainer, 'aux_loss_enabled', False)):
        return 'router_aux_loss'
    if getattr(trainer, 'off_policy_mask_threshold', None) is not None:
        return 'off_policy_mask'
    if getattr(args, 'delta', None) is not None:
        return 'two_sided_clip_delta'
    acc = getattr(trainer, 'accelerator', None)
    if acc is not None:
        if getattr(acc, 'num_processes', 1) != 1:
            return 'single_process'
        if getattr(acc, 'scaler', None) is not None:
            return 'grad_scaler'
    if getattr(trainer, 'is_deepspeed_enabled', False) or getattr(trainer, 'is_fsdp_enabled', False):
        return 'sharded_engine'
    optim = getattr(args, 'optim', 'adamw_torch')
    if str(getattr(optim, 'value', optim)) not in elision.OPTIMIZERS:
        return 'optim'
    if (bool(getattr(args, 'gradient_checkpointing', False))
            and (getattr(args, 'gradient_checkpointing_kwargs', None) or {}).get('use_reentrant') is not False):
        return 'reentrant_checkpointing'
    if fusion.stochastic_forward(trainer.model):
        return 'stochastic_forward'
    return None


def _row_packing_static_reason(trainer):
    try:
        row_packing.check_trainer(trainer)
    except Refusal as refusal:
        named = refusal.detail and ' ' not in refusal.detail
        return f'{refusal.reason}:{refusal.detail}' if named else refusal.reason
    return row_packing.static_reason(trainer)


def _unfused_rp_ordinary_reason(batches, steps):
    import torch

    if len(batches) != steps:
        return 'microbatch_count'
    first = batches[0]
    if any(key not in first for key in _UNFUSED_RP_REQUIRED_KEYS):
        return 'missing_key'
    known = set(_UNFUSED_RP_ROW_KEYS) | set(row_packing.WINDOW_KEYS)
    for batch in batches:
        if set(batch) != set(first) or any(key not in known for key in batch):
            return 'unknown_key'
        present_rows = tuple(key for key in _UNFUSED_RP_ROW_KEYS if key in batch)
        if any(not isinstance(batch[key], torch.Tensor) for key in present_rows):
            if 'tool_mask' in batch and not isinstance(batch['tool_mask'], torch.Tensor):
                return 'invalid_tool_mask'
            return 'row_shape'
        if (
            batch['advantages'].dim() != 1
            or batch['completion_mask'].dim() != 2
            or batch['completion_mask'].shape != batch['completion_ids'].shape
            or any(batch[key].shape != first[key].shape for key in present_rows)
        ):
            return 'row_shape'
        if 'tool_mask' in batch:
            tm_reason = fusion.tool_mask_reason(batch['completion_mask'], batch['tool_mask'])
            if tm_reason is not None:
                return tm_reason
    advantages = torch.cat([batch['advantages'] for batch in batches])
    if not bool(torch.isfinite(advantages).all()):
        return 'nonfinite_advantage'
    zero = row_packing.zero_rows(advantages)
    nonzero = int((~zero).sum())
    if nonzero == zero.numel():
        return 'no_zero_row'
    if math.ceil(nonzero / first['advantages'].size(0)) >= steps:
        return 'no_microstep_saved'
    return None


class _ElidedRowPackingWindow(row_packing.Window):
    """Row-packing window whose zero-row entropy is populated from a logprob surrogate."""

    def __init__(self, batches, size):
        import torch

        self.merged = {
            key: torch.cat([batch[key] for batch in batches]) if key in _UNFUSED_RP_ROW_KEYS else value
            for key, value in batches[0].items()
        }
        self.sizes = [batch['advantages'].size(0) for batch in batches]
        self.size = size
        self.zero = row_packing.zero_rows(self.merged['advantages'])
        self.packs = row_packing.pack_rows(self.zero, size)
        self.entropy = torch.zeros(self.zero.numel(), dtype=torch.float64, device=self.zero.device)
        self.clipped = torch.zeros(3, self.zero.numel(), dtype=torch.float64, device=self.zero.device)


def _snapshot_fusion_state(trainer):
    rf_counters = getattr(trainer, 'rescore_fusion', None)
    window = getattr(trainer, '_fusion_window', None)
    counters_snap = None
    if rf_counters is not None:
        counters_snap = (rf_counters.fused_forwards, rf_counters.metric_batches)
    window_snap = None
    if window is not None:
        window_snap = (
            window.forwards,
            window.difference_sum,
            window.difference_count,
            window.difference_max,
            window.ratio_sum,
            window.ratio_count,
            window.ratio_min,
            window.ratio_max,
        )
    return counters_snap, window_snap


def _restore_fusion_state(trainer, snapshot):
    counters_snap, window_snap = snapshot
    rf_counters = getattr(trainer, 'rescore_fusion', None)
    if rf_counters is not None and counters_snap is not None:
        rf_counters.fused_forwards, rf_counters.metric_batches = counters_snap
    window = getattr(trainer, '_fusion_window', None)
    if window is not None and window_snap is not None:
        (
            window.forwards,
            window.difference_sum,
            window.difference_count,
            window.difference_max,
            window.ratio_sum,
            window.ratio_count,
            window.ratio_min,
            window.ratio_max,
        ) = window_snap


def _lora_layers(model):
    """Validate single-'default' dense bf16 PEFT LoRA adapter for any valid r > 0, lora_alpha > 0."""
    import torch
    from peft import LoraConfig, PeftModel, PeftModelForCausalLM
    from peft.tuners.lora.layer import Linear, LoraLayer
    from transformers import Qwen2ForCausalLM, Qwen3ForCausalLM

    require(
        isinstance(model, (PeftModel, PeftModelForCausalLM))
        and list(model.peft_config) == ['default']
        and model.active_adapters == ['default']
        and model.prefix == 'lora_'
        and not getattr(model, 'modules_to_save', None),
        unsupported('weight_sync_adapter_unsupported'),
    )
    require(
        type(model.get_base_model()) in (Qwen2ForCausalLM, Qwen3ForCausalLM),
        unsupported('weight_sync_layer_unsupported'),
    )
    config = model.peft_config['default']
    raw_targets = getattr(config, 'target_modules', None)
    if isinstance(raw_targets, str):
        targets = {raw_targets}
    elif isinstance(raw_targets, (set, frozenset, list, tuple)):
        targets = set(raw_targets)
    else:
        targets = set()
    require(
        type(config) is LoraConfig
        and type(config.r) is int
        and config.r > 0
        and isinstance(config.lora_alpha, (int, float))
        and not isinstance(config.lora_alpha, bool)
        and math.isfinite(float(config.lora_alpha))
        and float(config.lora_alpha) > 0.0
        and float(config.lora_dropout) == 0.0
        and config.bias == 'none'
        and bool(targets)
        and targets <= weight_sync.PROJECTIONS
        and all(not getattr(config, name, None) for name in _LORA_FORBIDDEN_CONFIG_FIELDS),
        unsupported('weight_sync_adapter_unsupported'),
    )
    require(
        not any(getattr(model, name, False) for name in ('is_loaded_in_4bit', 'is_loaded_in_8bit')),
        unsupported('weight_sync_layer_unsupported'),
    )
    expected_scaling = float(config.lora_alpha) / float(config.r)
    result = {}
    adapter_params = set()
    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        require(
            type(module) is Linear
            and type(module.base_layer) is torch.nn.Linear
            and not module.fan_in_fan_out
            and not module.disable_adapters
            and not module.merged
            and module.active_adapters == ['default']
            and not module.lora_variant
            and not any(module.use_dora.values())
            and not any(module.lora_bias.values())
            and list(module.lora_A) == list(module.lora_B) == ['default']
            and list(module.scaling) == ['default']
            and math.isclose(float(module.scaling['default']), expected_scaling, rel_tol=0.0, abs_tol=1e-12)
            and not module.base_layer.weight.requires_grad
            and module.base_layer.weight.dtype == torch.bfloat16
            and name.rsplit('.', 1)[-1] in targets,
            unsupported('weight_sync_layer_unsupported'),
        )
        a, b = module.lora_A['default'], module.lora_B['default']
        require(
            type(a) is torch.nn.Linear
            and type(b) is torch.nn.Linear
            and a.bias is None
            and b.bias is None
            and a.weight.dtype == b.weight.dtype
            and a.weight.dtype in (torch.bfloat16, torch.float32)
            and a.weight.device == b.weight.device == module.base_layer.weight.device
            and a.weight.shape == (config.r, module.base_layer.in_features)
            and b.weight.shape == (module.base_layer.out_features, config.r),
            unsupported('weight_sync_layer_unsupported'),
        )
        adapter_params.update((id(a.weight), id(b.weight)))
        result[name + '.base_layer.weight'] = module
    require(
        bool(result)
        and {name.rsplit('.', 2)[0].rsplit('.', 1)[-1] for name in result} == targets
        and len(result) == len(targets) * model.config.num_hidden_layers
        and all(not p.requires_grad or id(p) in adapter_params for p in model.parameters()),
        unsupported('weight_sync_layer_unsupported'),
    )
    storage = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        storage.setdefault((p.device, p.untyped_storage().data_ptr()), []).append((name, p))
    for aliases in storage.values():
        ordinary_tie = (
            {name for name, _p in aliases}
            == {'base_model.model.model.embed_tokens.weight', 'base_model.model.lm_head.weight'}
            and len({id(p) for _name, p in aliases}) == 1
            and all(not p.requires_grad for _name, p in aliases)
        )
        require(len(aliases) == 1 or ordinary_tie, unsupported('weight_sync_tied_storage_unsupported'))
    require(
        all(
            not any(part in name for part in ('original_module', 'modules_to_save.', '_checkpoint_wrapped_module.'))
            for name, _p in model.named_parameters()
        ),
        unsupported('weight_sync_layer_unsupported'),
    )
    return result


def _adapted_specs(model, wrapped):
    specs = []
    frozen_non_adapted = 0
    for name, _parameter in model.named_parameters():
        clean = name.removeprefix('base_model.model.').replace('.base_layer', '')
        if model.prefix in clean:
            continue
        require(
            'original_module' not in clean
            and 'modules_to_save.' not in clean
            and '_checkpoint_wrapped_module.' not in clean,
            unsupported('weight_sync_layer_unsupported'),
        )
        if name in wrapped:
            specs.append((clean, wrapped[name]))
        else:
            frozen_non_adapted += 1
    require(specs and len(specs) == len(wrapped), unsupported('weight_sync_layer_unsupported'))
    return tuple(specs), frozen_non_adapted


def _merge_lora_weight(base_weight, layer):
    import torch

    a = layer.lora_A['default'].weight.detach()
    b = layer.lora_B['default'].weight.detach()
    cast = b.device.type == 'cpu' and b.dtype == torch.bfloat16
    delta = (b.float() @ a.float() if cast else b @ a) * layer.scaling['default']
    if cast:
        delta = delta.to(b.dtype)
    merged = base_weight.detach().clone()
    merged.add_(delta)
    return merged


def _lora_all_named_parameters(model, wrapped):
    import torch

    with torch.no_grad():
        for name, parameter in model.named_parameters():
            clean = name.removeprefix('base_model.model.').replace('.base_layer', '')
            if model.prefix in clean:
                continue
            require(
                'original_module' not in clean
                and 'modules_to_save.' not in clean
                and '_checkpoint_wrapped_module.' not in clean,
                unsupported('weight_sync_layer_unsupported'),
            )
            if name in wrapped:
                yield clean, _merge_lora_weight(parameter, wrapped[name])
            else:
                yield clean, parameter.detach()


def _lora_trainable_bytes_and_finite(specs):
    import torch

    parts_bytes = []
    sums = []
    with torch.no_grad():
        for _name, layer in specs:
            for weight in (layer.lora_A['default'].weight, layer.lora_B['default'].weight):
                detached = weight.detach().contiguous()
                sums.append(detached.float().sum())
                parts_bytes.append(detached.view(torch.uint8).reshape(-1))
        finite = bool(torch.isfinite(torch.stack(sums)).all()) if sums else True
        raw = torch.cat(parts_bytes, dim=0) if parts_bytes else torch.empty(0, dtype=torch.uint8)
    return raw, finite


def _validate_dense_full_ft(model):
    require(
        not any(getattr(model, name, False) for name in ('is_loaded_in_4bit', 'is_loaded_in_8bit')),
        unsupported('weight_sync_layer_unsupported'),
    )
    require(
        all(
            not any(part in name for part in ('original_module', 'modules_to_save.', '_checkpoint_wrapped_module.'))
            for name, _p in model.named_parameters()
        ),
        unsupported('weight_sync_layer_unsupported'),
    )
    storage = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        storage.setdefault((p.device, p.untyped_storage().data_ptr()), []).append((name, p))
    for aliases in storage.values():
        ordinary_tie = (
            {name for name, _p in aliases} == {'model.embed_tokens.weight', 'lm_head.weight'}
            and len({id(p) for _name, p in aliases}) == 1
        )
        require(len(aliases) == 1 or ordinary_tie, unsupported('weight_sync_tied_storage_unsupported'))


def _full_ft_fingerprint_and_finite(model):
    import torch

    fp_parts = []
    sums = []
    count = 0
    total_bytes = 0
    with torch.no_grad():
        for _name, p in model.named_parameters():
            count += 1
            detached = p.detach().contiguous()
            fsum = detached.float().sum()
            sums.append(fsum)
            u8 = detached.view(torch.uint8).reshape(-1)
            total_bytes += u8.numel()
            fp_parts.append(u8.sum(dtype=torch.int64))
            fp_parts.append(fsum.view(torch.int32).to(torch.int64))
        finite = bool(torch.isfinite(torch.stack(sums)).all()) if sums else True
        fp = torch.stack(fp_parts) if fp_parts else torch.empty(0, dtype=torch.int64)
    return fp, finite, count, total_bytes


def _streaming_params_digest(model, chunk_bytes=_DIGEST_CHUNK_BYTES):
    import torch

    hasher = hashlib.sha256()
    with torch.no_grad():
        for name, p in model.named_parameters():
            detached = p.detach().contiguous()
            hasher.update(name.encode('utf-8'))
            hasher.update(b'\0')
            hasher.update(str(detached.dtype).encode('utf-8'))
            hasher.update(b'\0')
            hasher.update(str(tuple(detached.shape)).encode('utf-8'))
            hasher.update(b'\0')
            flat = detached.view(torch.uint8).reshape(-1)
            nbytes = flat.numel()
            for start in range(0, nbytes, chunk_bytes):
                chunk = flat[start:start + chunk_bytes].cpu().contiguous().clone()
                hasher.update(bytes(chunk.untyped_storage())[:chunk.numel()])
    return hasher.hexdigest()


def _install_fast_weight_sync(trainer):
    """Install single-call batched / adapted-only / stationary-skipping vLLM weight sync."""
    from trl.generation.vllm_generation import VLLMGeneration
    from transformers import Qwen2ForCausalLM, Qwen3ForCausalLM

    acc = trainer.accelerator
    args = trainer.args
    require(
        acc.num_processes == 1
        and getattr(acc.distributed_type, 'value', None) == 'NO'
        and not getattr(trainer, 'is_fsdp_enabled', False)
        and not getattr(trainer, 'is_deepspeed_enabled', False)
        and bool(getattr(trainer, 'use_vllm', False))
        and getattr(args, 'vllm_mode', None) == 'colocate'
        and getattr(args, 'vllm_tensor_parallel_size', None) == 1
        and not bool(getattr(args, 'fp16', False))
        and acc.device.type in ('cpu', 'cuda'),
        unsupported('weight_sync_execution_unsupported'),
    )
    require(
        not bool(getattr(args, 'vllm_enable_sleep_mode', False)),
        unsupported('fast_weight_sync_sleep_mode_unsupported'),
    )
    weight_sync.placement(trainer.model, acc.device, constructed=True)

    engine = getattr(trainer, 'vllm_generation', None)
    require(
        type(engine) is VLLMGeneration
        and engine.model is trainer.model
        and engine.accelerator is trainer.accelerator
        and not bool(getattr(engine, 'enable_sleep_mode', False))
        and 'sync_weights' not in vars(engine)
        and '_iter_named_params' not in vars(engine),
        unsupported('weight_sync_execution_unsupported'),
    )
    weight_sync.engine_scope(engine)

    peft_types = ()
    try:
        from peft import PeftModel, PeftModelForCausalLM
        peft_types = (PeftModel, PeftModelForCausalLM)
    except ImportError:
        pass

    model = trainer.model
    if peft_types and isinstance(model, peft_types):
        trainer._fws_weight_sync_declaration = weight_sync.declaration(weight_sync.OUT_OF_PLACE)
        wrapped = _lora_layers(model)
        specs, frozen_count = _adapted_specs(model, wrapped)
        trainer._fws_mode = 'lora'
        trainer._fws_specs = specs
        trainer._fws_frozen_count = frozen_count
        trainer._fws_frozen_sha256 = weight_sync.frozen_digest(model)
        trainer._fws_frozen_synced = False
        trainer._fws_last_bytes = None

        def _sync_lora(eng):
            import torch

            t0 = time.perf_counter()
            counters = trainer.akavion_schedule
            counters.sync_calls += 1
            require(
                eng.mode == 'colocate'
                and not bool(getattr(eng, 'enable_sleep_mode', False))
                and not bool(getattr(eng, '_llm_weights_sleeping', False)),
                invalid('fast_weight_sync_engine_state_invalid'),
            )
            weight_sync.placement(eng.model, eng.accelerator.device)
            raw, finite = _lora_trainable_bytes_and_finite(specs)
            require(finite, invalid('fast_weight_sync_nonfinite_trainable_parameter'))
            vllm_model = eng.llm.llm_engine.model_executor.driver_worker.model_runner.model

            if not getattr(trainer, '_fws_frozen_synced', False):
                require(
                    weight_sync.frozen_digest(eng.model) == trainer._fws_frozen_sha256,
                    invalid('weight_sync_frozen_drift'),
                )
                vllm_model.load_weights(_lora_all_named_parameters(eng.model, wrapped))
                eng.llm.reset_prefix_cache()
                trainer._fws_frozen_synced = True
                trainer._fws_last_bytes = raw.clone()
                counters.initial_full_syncs += 1
                counters.synced_tensors += len(specs) + frozen_count
                counters.sync_seconds += time.perf_counter() - t0
                return

            last_bytes = trainer._fws_last_bytes
            if last_bytes is not None and raw.numel() == last_bytes.numel() and bool(torch.equal(raw, last_bytes)):
                counters.stationary_sync_skips += 1
                counters.skipped_frozen_tensors += frozen_count
                counters.sync_seconds += time.perf_counter() - t0
                return

            def _adapted_iter():
                with torch.no_grad():
                    for clean_name, layer in specs:
                        yield clean_name, _merge_lora_weight(layer.base_layer.weight, layer)

            vllm_model.load_weights(_adapted_iter())
            eng.llm.reset_prefix_cache()
            if trainer._fws_last_bytes is None or trainer._fws_last_bytes.shape != raw.shape or trainer._fws_last_bytes.device != raw.device:
                trainer._fws_last_bytes = raw.clone()
            else:
                trainer._fws_last_bytes.copy_(raw)
            counters.direct_lora_syncs += 1
            counters.synced_tensors += len(specs)
            counters.skipped_frozen_tensors += frozen_count
            counters.sync_seconds += time.perf_counter() - t0

        engine.sync_weights = MethodType(_sync_lora, engine)
        return

    if type(model) in (Qwen2ForCausalLM, Qwen3ForCausalLM):
        _validate_dense_full_ft(model)
        trainer._fws_mode = 'full_ft'
        trainer._fws_specs = ()
        trainer._fws_frozen_count = 0
        trainer._fws_frozen_sha256 = None
        trainer._fws_initial_synced = False
        trainer._fws_last_fp = None
        trainer._fws_last_digest = None

        def _sync_full_ft(eng):
            import torch

            t0 = time.perf_counter()
            counters = trainer.akavion_schedule
            counters.sync_calls += 1
            require(
                eng.mode == 'colocate'
                and not bool(getattr(eng, 'enable_sleep_mode', False))
                and not bool(getattr(eng, '_llm_weights_sleeping', False)),
                invalid('fast_weight_sync_engine_state_invalid'),
            )
            weight_sync.placement(eng.model, eng.accelerator.device)
            fp, finite, param_count, total_bytes = _full_ft_fingerprint_and_finite(eng.model)
            require(finite, invalid('fast_weight_sync_nonfinite_trainable_parameter'))
            vllm_model = eng.llm.llm_engine.model_executor.driver_worker.model_runner.model

            if not getattr(trainer, '_fws_initial_synced', False):
                digest = _streaming_params_digest(eng.model)
                vllm_model.load_weights((n, p.detach()) for n, p in eng.model.named_parameters())
                eng.llm.reset_prefix_cache()
                trainer._fws_initial_synced = True
                trainer._fws_last_fp = fp
                trainer._fws_last_digest = digest
                counters.initial_full_syncs += 1
                counters.synced_tensors += param_count
                counters.sync_seconds += time.perf_counter() - t0
                return

            last_fp = trainer._fws_last_fp
            digest = None
            if last_fp is not None and fp.shape == last_fp.shape and bool(torch.equal(fp, last_fp)):
                digest = _streaming_params_digest(eng.model)
                if trainer._fws_last_digest is not None and digest == trainer._fws_last_digest:
                    counters.stationary_sync_skips += 1
                    counters.sync_seconds += time.perf_counter() - t0
                    return
            elif total_bytes <= _SMALL_MODEL_DIGEST_BYTES:
                digest = _streaming_params_digest(eng.model)

            vllm_model.load_weights((n, p.detach()) for n, p in eng.model.named_parameters())
            eng.llm.reset_prefix_cache()
            trainer._fws_last_fp = fp
            trainer._fws_last_digest = digest
            counters.batched_full_syncs += 1
            counters.synced_tensors += param_count
            counters.sync_seconds += time.perf_counter() - t0

        engine.sync_weights = MethodType(_sync_full_ft, engine)
        return

    raise unsupported('weight_sync_layer_unsupported')


def _composed_witness_elision_class(base, source_cls):
    """(rf=True, rp=True, we=True): composed_exact with sampler-anchored zero-row witness elision."""
    composed_base = composed.trainer_class(base, source=source_cls)

    class ComposedWitnessElisionGRPOTrainer(composed_base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            reason = _witness_elision_static_reason(self, allow_single_step=False)
            if reason is not None:
                raise unsupported('schedule_guard_failed', reason)

        def _witness(self, model, window):
            import torch

            t0 = time.perf_counter()
            sc = self.akavion_schedule
            rows = window.zero.nonzero().squeeze(-1)
            zero = composed.take(window.merged, rows)
            if 'tool_mask' in zero:
                tm_reason = fusion.tool_mask_reason(zero['completion_mask'], zero['tool_mask'])
                if tm_reason is not None:
                    sc.count_fallback(tm_reason)
                    sc.witness_guard_seconds += time.perf_counter() - t0
                    return tm_reason
            mask = fusion.effective_loss_mask(zero)
            keep = mask.bool()
            sampling_logps = zero['sampling_per_token_logps']
            if not _trainable_finite(model):
                sc.count_fallback('nonfinite_trainable_parameter')
                sc.witness_guard_seconds += time.perf_counter() - t0
                return 'nonfinite_trainable_parameter'
            masked_sampler = sampling_logps[keep]
            if not bool(torch.isfinite(masked_sampler).all()):
                sc.count_fallback('nonfinite_zero_row_sampler')
                sc.witness_guard_seconds += time.perf_counter() - t0
                return 'nonfinite_zero_row_sampler'
            with torch.no_grad():
                anchored_logps = torch.where(keep, sampling_logps, torch.zeros_like(sampling_logps))
                batch = self._composed_batch
                ratio = composed.mismatch_ratio(self, anchored_logps, zero, batch.rows)
                surprisal_entropy = ((-anchored_logps.double()).clamp(min=0.0) * mask).sum(-1)
                if not bool(torch.isfinite(surprisal_entropy).all() & torch.isfinite(ratio).all()):
                    sc.count_fallback('nonfinite_zero_row_surrogate')
                    sc.witness_guard_seconds += time.perf_counter() - t0
                    return 'nonfinite_zero_row_surrogate'
                window.entropy[rows] = surprisal_entropy
                batch.add(
                    anchored_logps,
                    sampling_logps,
                    mask,
                    ratio,
                    self.vllm_importance_sampling_mode in fusion.SEQUENCE_MODES,
                )
                self._composed_seen[zero[fusion.ROLLOUT_ROW]] += 1
                self._composed_tally[1] += rows.numel()
                sc.elided_witness_windows += 1
                sc.elided_witness_rows += int(rows.numel())
                sc.elided_witness_tokens += int(keep.sum().item())
                sc.witness_metrics_surrogate = True
            sc.witness_guard_seconds += time.perf_counter() - t0
            return None

    return ComposedWitnessElisionGRPOTrainer


def _row_packing_witness_elision_class(base):
    """(rf=False, rp=True, we=True): unfused row packing with zero-row entropy witness elision."""
    if not any('_akavion_scored_entropy' in vars(cls) for cls in base.__mro__):
        class _UnfusedEntropyMarker(base):
            _akavion_scored_entropy = None

        rp_base = row_packing.trainer_class(_UnfusedEntropyMarker)
    else:
        rp_base = row_packing.trainer_class(base)

    class RowPackingWitnessElisionGRPOTrainer(rp_base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            reason = _witness_elision_static_reason(self, allow_single_step=False)
            if reason is not None:
                raise unsupported('schedule_guard_failed', reason)

        def _probe(self, model, window):
            import torch

            rows = window.zero.nonzero().squeeze(-1)[:window.size]
            pack = {
                key: value[rows] if key in _UNFUSED_RP_ROW_KEYS else value
                for key, value in window.merged.items()
            }
            loss, (entropy, _) = self._pack_loss(model, pack)
            trainable = [p for p in model.parameters() if p.requires_grad]
            grads = torch.autograd.grad(loss, trainable, allow_unused=True)
            reached = {id(p) for p, g in zip(trainable, grads) if g is not None}
            deviation = (entropy - window.entropy[rows]).abs().max().item()
            counters = self.akavion_row_packing
            counters.probe_entropy_max_abs = max(counters.probe_entropy_max_abs, deviation)
            return (
                bool(torch.isfinite(loss))
                and bool(loss == 0)
                and reached == {id(p) for p in self._akavion_participating}
                and all(g is None or (bool(torch.isfinite(g).all()) and bool((g == 0).all())) for g in grads)
            )

        def _open_window(self, model, inputs):
            import torch

            counters = self.akavion_row_packing
            sc = self.akavion_schedule
            counters.windows += 1
            batches = self._buffered_inputs
            steps = self.args.steps_per_generation
            if counters.disabled:
                reason = 'disabled'
            elif self._akavion_participating is None:
                reason = 'first_window'
            elif (
                not self._akavion_synced
                or elision.sync_step(self, model)
                or self.current_gradient_accumulation_steps != steps
            ):
                reason = 'accumulation_window'
            elif batches is None or len(batches) != steps or inputs is not batches[0]:
                reason = 'inputs_not_buffered'
            else:
                reason = _unfused_rp_ordinary_reason(batches, steps)
            window = None
            if reason is None:
                t0 = time.perf_counter()
                window = _ElidedRowPackingWindow(batches, batches[0]['advantages'].size(0))
                rows = window.zero.nonzero().squeeze(-1)
                mask = fusion.effective_loss_mask(window.merged)[rows]
                keep = mask.bool()
                if not _trainable_finite(model):
                    reason = 'nonfinite_trainable_parameter'
                    sc.count_fallback(reason)
                else:
                    old_logps = window.merged['old_per_token_logps'][rows]
                    ratio = window.merged['importance_sampling_ratio'][rows]
                    sampling_logps = (
                        window.merged['sampling_per_token_logps'][rows]
                        if 'sampling_per_token_logps' in window.merged
                        else None
                    )
                    if not bool(torch.isfinite(old_logps).all()):
                        reason = 'nonfinite_old_per_token_logps'
                        sc.count_fallback(reason)
                    elif sampling_logps is not None and not bool(torch.isfinite(sampling_logps[keep]).all()):
                        reason = 'nonfinite_zero_row_sampler'
                        sc.count_fallback(reason)
                    elif not bool(torch.isfinite(ratio).all()):
                        reason = 'nonfinite_importance_sampling_ratio'
                        sc.count_fallback(reason)
                    else:
                        with torch.no_grad():
                            anchored = torch.where(keep, old_logps, torch.zeros_like(old_logps))
                            surprisal = ((-anchored.double()).clamp(min=0.0) * mask).sum(-1)
                            if not bool(torch.isfinite(surprisal).all()):
                                reason = 'nonfinite_zero_row_surrogate'
                                sc.count_fallback(reason)
                            else:
                                window.entropy[rows] = surprisal
                                sc.witness_metrics_surrogate = True
                sc.witness_guard_seconds += time.perf_counter() - t0
                if reason is None and counters.probe_due():
                    counters.probes += 1
                    started = time.perf_counter()
                    passed = self._probe(model, window)
                    counters.probe_seconds += time.perf_counter() - started
                    if not passed:
                        counters.probe_failures += 1
                        counters.disabled = True
                        reason = 'probe_failed'
                if reason is None:
                    sc.elided_witness_windows += 1
                    sc.elided_witness_rows += int(rows.numel())
                    sc.elided_witness_tokens += int(keep.sum().item())
            if reason is not None:
                counters.ordinary(reason)
                return None
            counters.packed_windows += 1
            counters.all_zero_windows += not window.packs
            counters.rows += window.zero.numel()
            counters.rows_not_run += int(window.zero.sum())
            return window

    return RowPackingWitnessElisionGRPOTrainer


def _unpacked_witness_elision_class(inner):
    """(rf=False|True, rp=False, we=True): unpacked all-zero microbatch witness elision."""

    class UnpackedWitnessElisionGRPOTrainer(inner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._uwe_participating = None
            self._uwe_disabled = False
            reason = _witness_elision_static_reason(self, allow_single_step=True)
            if reason is not None:
                raise unsupported('schedule_guard_failed', reason)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            import torch

            if (
                not model.training
                or return_outputs
                or self._uwe_disabled
                or self._uwe_participating is None
            ):
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )
            adv = inputs.get('advantages')
            if adv is None:
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )
            sc = self.akavion_schedule
            if not bool(torch.isfinite(adv).all()):
                sc.count_fallback('nonfinite_advantage')
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )
            if not bool((adv == 0).all()):
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )

            t0 = time.perf_counter()
            if not _trainable_finite(model):
                sc.count_fallback('nonfinite_trainable_parameter')
                sc.witness_guard_seconds += time.perf_counter() - t0
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )
            if 'completion_mask' not in inputs:
                sc.count_fallback('missing_completion_mask')
                sc.witness_guard_seconds += time.perf_counter() - t0
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )
            if 'tool_mask' in inputs:
                tm_reason = fusion.tool_mask_reason(inputs['completion_mask'], inputs['tool_mask'])
                if tm_reason is not None:
                    sc.count_fallback(tm_reason)
                    sc.witness_guard_seconds += time.perf_counter() - t0
                    return super().compute_loss(
                        model,
                        inputs,
                        return_outputs=return_outputs,
                        num_items_in_batch=num_items_in_batch,
                    )
            mask = fusion.effective_loss_mask(inputs)
            keep = mask.bool()
            if 'sampling_per_token_logps' in inputs:
                if not bool(torch.isfinite(inputs['sampling_per_token_logps'][keep]).all()):
                    sc.count_fallback('nonfinite_zero_row_sampler')
                    sc.witness_guard_seconds += time.perf_counter() - t0
                    return super().compute_loss(
                        model,
                        inputs,
                        return_outputs=return_outputs,
                        num_items_in_batch=num_items_in_batch,
                    )
            if 'old_per_token_logps' in inputs:
                if not bool(torch.isfinite(inputs['old_per_token_logps']).all()):
                    sc.count_fallback('nonfinite_zero_row_old_logps')
                    sc.witness_guard_seconds += time.perf_counter() - t0
                    return super().compute_loss(
                        model,
                        inputs,
                        return_outputs=return_outputs,
                        num_items_in_batch=num_items_in_batch,
                    )
            if 'importance_sampling_ratio' in inputs:
                if not bool(torch.isfinite(inputs['importance_sampling_ratio']).all()):
                    sc.count_fallback('nonfinite_zero_row_ratio')
                    sc.witness_guard_seconds += time.perf_counter() - t0
                    return super().compute_loss(
                        model,
                        inputs,
                        return_outputs=return_outputs,
                        num_items_in_batch=num_items_in_batch,
                    )

            candidates = sc.elided_witness_microbatches + 1
            if candidates <= row_packing.PROBE_FIRST or candidates % row_packing.PROBE_EVERY == 0:
                sc.unpacked_probes += 1
                metrics = self._metrics['train'] if hasattr(self, '_metrics') and 'train' in self._metrics else None
                metric_before = {k: len(v) for k, v in metrics.items()} if metrics is not None else None
                fusion_snap = _snapshot_fusion_state(self)
                try:
                    probe_loss = super().compute_loss(
                        model,
                        dict(inputs),
                        return_outputs=False,
                        num_items_in_batch=num_items_in_batch,
                    )
                finally:
                    _restore_fusion_state(self, fusion_snap)
                    if metrics is not None and metric_before is not None:
                        for key in list(metrics.keys()):
                            if key not in metric_before:
                                del metrics[key]
                            else:
                                del metrics[key][metric_before[key]:]
                trainable = [p for p in model.parameters() if p.requires_grad]
                if trainable and probe_loss.requires_grad:
                    grads = torch.autograd.grad(probe_loss, trainable, allow_unused=True)
                else:
                    grads = ()
                reached = {id(p) for p, g in zip(trainable, grads) if g is not None}
                participating_ids = {id(p) for p in self._uwe_participating}
                sc.unpacked_probe_rows += int(adv.numel())
                passed = (
                    (not trainable or bool(probe_loss.requires_grad))
                    and bool(torch.isfinite(probe_loss))
                    and float(probe_loss.detach()) == 0.0
                    and reached <= participating_ids
                    and all(g is None or (bool(torch.isfinite(g).all()) and bool((g == 0).all())) for g in grads)
                )
                if not passed:
                    sc.unpacked_probe_failures += 1
                    self._uwe_disabled = True
                    sc.witness_guard_seconds += time.perf_counter() - t0
                    return super().compute_loss(
                        model,
                        inputs,
                        return_outputs=return_outputs,
                        num_items_in_batch=num_items_in_batch,
                    )

            with torch.no_grad():
                source_logps = (
                    inputs['old_per_token_logps']
                    if 'old_per_token_logps' in inputs
                    else inputs.get('sampling_per_token_logps')
                )
                if source_logps is not None:
                    anchored = torch.where(keep, source_logps, torch.zeros_like(source_logps))
                    surprisal_rows = ((-anchored.double()).clamp(min=0.0) * mask).sum(-1)
                    if not bool(torch.isfinite(surprisal_rows).all()):
                        sc.count_fallback('nonfinite_zero_row_surrogate')
                        sc.witness_guard_seconds += time.perf_counter() - t0
                        return super().compute_loss(
                            model,
                            inputs,
                            return_outputs=return_outputs,
                            num_items_in_batch=num_items_in_batch,
                        )
                    mean_entropy = (surprisal_rows.sum() / mask.sum().double().clamp(min=1.0)).item()
                else:
                    mean_entropy = 0.0

                rf_window = getattr(self, '_fusion_window', None)
                if rf_window is not None:
                    if not fusion.reused_logprob_eligible(
                        int(self.state.global_step), rf_window.policy_step, self.model.training
                    ):
                        raise RuntimeError(
                            'rescore fusion: an optimizer step ran between rollout generation and this '
                            'update forward, so the fused old log-probabilities would be stale'
                        )
                    eff_mask = mask
                    sampling_logps = inputs['sampling_per_token_logps']
                    anchored_rf = torch.where(eff_mask.bool(), sampling_logps, torch.zeros_like(sampling_logps))
                    mode = self.vllm_importance_sampling_mode
                    ratio = fusion.engine_mismatch_ratio(
                        anchored_rf,
                        sampling_logps,
                        eff_mask,
                        mode,
                        self.vllm_importance_sampling_clip_min,
                        self.vllm_importance_sampling_clip_max,
                        rf_window.rows,
                        inputs[fusion.ROLLOUT_ROW],
                    )
                    if not bool(torch.isfinite(ratio).all()):
                        sc.count_fallback('nonfinite_zero_row_surrogate')
                        sc.witness_guard_seconds += time.perf_counter() - t0
                        return super().compute_loss(
                            model,
                            inputs,
                            return_outputs=return_outputs,
                            num_items_in_batch=num_items_in_batch,
                        )
                    rf_counters = self.rescore_fusion
                    rf_counters.fused_forwards += 1
                    if rf_window.forwards < self.args.steps_per_generation:
                        rf_window.add(anchored_rf, sampling_logps, eff_mask, ratio, mode in fusion.SEQUENCE_MODES)
                        if rf_window.forwards == self.args.steps_per_generation:
                            for name, value in rf_window.metrics().items():
                                self._metrics['train'][name].append(value)
                            rf_counters.metric_batches += 1

                if hasattr(self, '_metrics') and 'train' in self._metrics:
                    train_metrics = self._metrics['train']
                    diag_values = {
                        'entropy': mean_entropy,
                        'clip_ratio/low_mean': 0.0,
                        'clip_ratio/high_mean': 0.0,
                        'clip_ratio/region_mean': 0.0,
                        'clip_ratio/low_min': 0.0,
                        'clip_ratio/high_max': 0.0,
                    }
                    for key in row_packing.DIAGNOSTICS:
                        train_metrics[key].append(diag_values[key])

                sc.elided_witness_microbatches += 1
                sc.elided_witness_rows += int(adv.numel())
                sc.elided_witness_tokens += int(keep.sum().item())
                sc.witness_metrics_surrogate = True
            sc.witness_guard_seconds += time.perf_counter() - t0
            return torch.zeros((), device=adv.device, dtype=torch.float32, requires_grad=True)

        def training_step(self, model, inputs, num_items_in_batch=None):
            import torch

            output = super().training_step(model, inputs, num_items_in_batch)
            if not self.accelerator.sync_gradients:
                return output
            if self._uwe_participating is None:
                self._uwe_participating = [
                    p for p in model.parameters() if p.requires_grad and p.grad is not None
                ] or None
            else:
                for p in self._uwe_participating:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                        self.akavion_schedule.unpacked_zero_filled_gradients += 1
            return output

    return UnpackedWitnessElisionGRPOTrainer


def trainer_class(base, plan, source=None):
    """Build the trainer class for any of the 16 `(rf, rp, we, fws)` combinations in `plan`."""
    source_cls = source or base
    rf = bool(plan['rescore_fusion'])
    rp = bool(plan['zero_advantage_row_packing'])
    we = bool(plan['witness_elision'])
    fws = bool(plan['fast_weight_sync'])

    if (rf, rp, we) == (False, False, False):
        sched_base = base
    elif (rf, rp, we) == (True, False, False):
        sched_base = fusion.trainer_class(base, source=source_cls)
    elif (rf, rp, we) == (False, True, False):
        rp_input = (
            base
            if any('_akavion_scored_entropy' in vars(cls) for cls in base.__mro__)
            else row_packing.scored_entropy_trainer_class(base)
        )
        sched_base = row_packing.trainer_class(rp_input)
    elif (rf, rp, we) == (True, True, False):
        sched_base = composed.trainer_class(base, source=source_cls)
    elif (rf, rp, we) == (True, True, True):
        sched_base = _composed_witness_elision_class(base, source_cls)
    elif (rf, rp, we) == (False, True, True):
        sched_base = _row_packing_witness_elision_class(base)
    else:
        inner = fusion.trainer_class(base, source=source_cls) if rf else base
        sched_base = _unpacked_witness_elision_class(inner)

    class ConfiguredScheduleGRPOTrainer(sched_base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.akavion_schedule = ScheduleCounters(
                rescore_fusion=rf,
                zero_advantage_row_packing=rp,
                witness_elision=we,
                fast_weight_sync=fws,
            )._bind(self)
            self._fws_mode = None
            self._fws_specs = ()
            self._fws_frozen_count = 0
            self._fws_frozen_sha256 = None
            self._fws_frozen_synced = False
            self._fws_last_bytes = None
            self._fws_initial_synced = False
            self._fws_last_fp = None
            self._fws_last_digest = None
            self._fws_in_train = False
            if fws:
                require(
                    bool(getattr(self, 'use_vllm', False)),
                    unsupported('schedule_guard_failed', 'fast_weight_sync_requires_vllm'),
                )
                _install_fast_weight_sync(self)

        def train(self, *args, **kwargs):
            if self._fws_frozen_sha256 is not None:
                require(
                    weight_sync.frozen_digest(self.model) == self._fws_frozen_sha256,
                    invalid('weight_sync_frozen_drift'),
                )
            self._fws_in_train = True
            try:
                result = super().train(*args, **kwargs)
            finally:
                self._fws_in_train = False
            if self._fws_frozen_sha256 is not None:
                require(
                    weight_sync.frozen_digest(self.model) == self._fws_frozen_sha256,
                    invalid('weight_sync_frozen_drift'),
                )
                self.akavion_schedule.frozen_verified_end = True
            return result

    return ConfiguredScheduleGRPOTrainer


def check_constructed(trainer, root, guards, plan):
    """Verify static schedule invariants on the freshly constructed trainer."""
    facts = guards['realized_semantics']
    sched = getattr(trainer, 'akavion_schedule', None)
    rf = bool(plan['rescore_fusion'])
    rp = bool(plan['zero_advantage_row_packing'])
    we = bool(plan['witness_elision'])
    fws = bool(plan['fast_weight_sync'])
    require(
        facts['architecture'] == 'dense'
        and not facts['custom_forward_semantics']
        and not facts['stochastic_forward']
        and sched is not None
        and sched.rescore_fusion == rf
        and sched.zero_advantage_row_packing == rp
        and sched.witness_elision == we
        and sched.fast_weight_sync == fws,
        unsupported('schedule_guard_failed'),
    )
    if rf and rp:
        require(
            getattr(trainer, 'composed_exact', None) is not None
            and composed.static_reason(trainer, root) is None,
            unsupported('schedule_guard_failed', 'composed_static'),
        )
    elif rf:
        require(
            getattr(trainer, 'rescore_fusion', None) is not None
            and fusion.static_reason(trainer, root) is None,
            unsupported('schedule_guard_failed', 'rescore_fusion_static'),
        )
    elif rp:
        require(
            getattr(trainer, 'akavion_row_packing', None) is not None
            and _row_packing_static_reason(trainer) is None,
            unsupported('schedule_guard_failed', 'row_packing_static'),
        )
    if we:
        reason = _witness_elision_static_reason(trainer, allow_single_step=not rp)
        require(reason is None, unsupported('schedule_guard_failed', reason or 'witness_elision_static'))
    if fws:
        require(
            bool(getattr(trainer, 'use_vllm', False))
            and getattr(trainer, '_fws_mode', None) in ('lora', 'full_ft')
            and getattr(getattr(trainer, 'vllm_generation', None), 'sync_weights', None) is not None
            and not bool(getattr(trainer.args, 'vllm_enable_sleep_mode', False)),
            unsupported('schedule_guard_failed', 'fast_weight_sync_static'),
        )


def validate_final(trainer, plan):
    """Verify terminal schedule integrity at the end of training."""
    sched = getattr(trainer, 'akavion_schedule', None)
    require(sched is not None, invalid('schedule_counters_missing'))
    require(
        sched.unpacked_probe_failures == 0,
        unsupported('schedule_execution_incomplete', 'unpacked_probe_failed'),
    )
    require(
        not getattr(trainer, '_uwe_disabled', False),
        unsupported('schedule_execution_incomplete', 'unpacked_disabled'),
    )
    composed_counters = getattr(trainer, 'composed_exact', None)
    if composed_counters is not None:
        counts = composed_counters.as_dict()
        require(
            not counts['pinned_windows']
            and not counts['disabled']
            and not counts['probe_failures']
            and counts['late_rescoring_passes'] == 0,
            unsupported('schedule_execution_incomplete', 'composed_incomplete'),
        )
    rp_counters = getattr(trainer, 'akavion_row_packing', None)
    if rp_counters is not None:
        counts = rp_counters.as_dict()
        require(
            not counts['disabled'] and not counts['probe_failures'],
            unsupported('schedule_execution_incomplete', 'row_packing_incomplete'),
        )
    if bool(plan['fast_weight_sync']):
        require(
            bool(getattr(trainer, 'use_vllm', False)) and sched.sync_calls > 0,
            unsupported('schedule_execution_incomplete', 'fast_weight_sync_unused'),
        )
        if getattr(trainer, '_fws_mode', None) == 'lora':
            if not sched.frozen_verified_end and getattr(trainer, '_fws_in_train', False):
                expected_sha = getattr(trainer, '_fws_frozen_sha256', None)
                require(
                    expected_sha is not None and weight_sync.frozen_digest(trainer.model) == expected_sha,
                    invalid('weight_sync_frozen_drift'),
                )
                sched.frozen_verified_end = True
            require(sched.frozen_verified_end is True, invalid('weight_sync_frozen_drift'))
