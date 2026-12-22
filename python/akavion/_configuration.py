"""Current trainer configuration; no observation, qualification or numerical check."""
import math
import time
from uuid import uuid4

from akavion_runtime import profile, rescore_fusion, weight_sync
from akavion_runtime.grpo import fused_lm_head_installed
from akavion_runtime.status import require, unsupported


def snapshot(trainer, root, realized):
    """`realized` is _profile.realized(trainer, construction): pre-construction semantics of the
    supplied model, with stochastic forward and architecture re-read after construction."""
    import torch
    from peft import PeftModel
    from akavion_runtime import __version__
    a, model = trainer.args, trainer.model
    facts = dict(realized)
    facts['stochastic_forward'] |= rescore_fusion.stochastic_forward(model)
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    family = getattr(base.config, 'model_type', 'other')
    if family not in ('qwen2', 'qwen3', 'llama', 'mistral', 'gemma'):
        family = 'other'
    peft, rank = 'none', None
    if isinstance(model, PeftModel):
        peft = 'preloaded'
        ranks = [getattr(c, 'r', None) for c in getattr(model, 'peft_config', {}).values()]
        if ranks and all(type(r) is int and r > 0 for r in ranks):
            peft, rank = 'lora', profile.bucket(max(ranks))
    reasons = rescore_fusion.static_reasons(trainer, root)
    blockers = {name: name in reasons for name in ('unrecognized_trainer_source', 'stochastic_forward',
        'no_engine_mismatch_correction', 'misaligned_generation', 'unsupported_loss_type', 'unknown_ratio_mode', 'multi_process')}
    blockers['stochastic_forward'] |= facts['stochastic_forward']
    device = trainer.accelerator.device
    require(device.type in ('cpu', 'cuda'), unsupported('unsupported_stack'))
    cuda_model, visible = 'not_applicable', 0
    if device.type == 'cuda':
        visible = torch.cuda.device_count()
        name = torch.cuda.get_device_name(device).lower().replace('-', '_').replace(' ', '_')
        cuda_model = {'nvidia_a100_sxm4_40gb': 'a100_sxm4_40gb', 'nvidia_a100_sxm4_80gb': 'a100_sxm4_80gb',
                      'nvidia_h100_80gb_hbm3': 'h100_sxm5_80gb', 'nvidia_l4': 'l4'}.get(name, 'other')
    horizon = a.max_steps
    if horizon <= 0:
        # Use the framework's own horizon calculation for epoch-based scripts.
        loader = trainer.get_train_dataloader()
        horizon = trainer.set_initial_training_values(a, loader, a.train_batch_size * a.gradient_accumulation_steps * a.world_size)[6]
    cycle = a.steps_per_generation * a.num_iterations
    cycle //= math.gcd(cycle, a.gradient_accumulation_steps)
    value = dict(schema='akavion.run-configuration.v1', profile_id=uuid4().hex, created_at=int(time.time()),
        framework='trl_grpo', stack=dict(python='3.12', trl='def29c3', torch='2.11.0', transformers='4.56.2',
            peft='0.17.1', accelerate='1.11.0', vllm='0.23.0' if a.use_vllm else 'absent', runtime=__version__),
        device=dict(kind=device.type, cuda_model=cuda_model, visible_devices=visible, physical_identity='not_observed'),
        lifecycle=dict(horizon_steps=horizon, cycle_steps=cycle),
        geometry={k: getattr(a, k) for k in ('num_generations', 'per_device_train_batch_size',
            'gradient_accumulation_steps', 'steps_per_generation', 'num_iterations', 'generation_batch_size',
            'max_completion_length')} | dict(max_prompt_length_set=getattr(a, 'max_prompt_length', None) is not None),
        method=dict(loss_type=a.loss_type, beta_zero=a.beta == 0, use_vllm=a.use_vllm,
            vllm_mode='colocate' if a.use_vllm else 'none', is_correction=bool(a.vllm_importance_sampling_correction),
            is_mode=a.vllm_importance_sampling_mode if a.use_vllm else 'not_applicable',
            is_level=a.importance_sampling_level, entropy_bonus=bool(a.entropy_coef != 0 or a.use_adaptive_entropy),
            precision='bf16' if a.bf16 else 'fp16' if a.fp16 else 'fp32', peft=peft, lora_rank_log2=rank,
            gradient_checkpointing=a.gradient_checkpointing, loss_kernel='liger' if a.use_liger_kernel else 'trl_default',
            **({'weight_sync': weight_sync.OUT_OF_PLACE}
               if getattr(trainer, '_akavion_weight_sync_mode', None) == weight_sync.OUT_OF_PLACE else {})),
        model=dict(architecture=facts['architecture'], family=family,
            params_log2=profile.bucket(sum(p.numel() for p in model.parameters())),
            trainable_params_log2=profile.bucket(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            **{'class': 'transformers_builtin' if facts['builtin'] else 'custom'}),
        observed=dict(fused_lm_head_installed=fused_lm_head_installed(trainer),
            custom_forward_semantics=facts['custom_forward_semantics'], rescore_pass_ran=False,
            reference_pass_ran=False, rescore_fusion_blockers=blockers))
    return value, facts


def capabilities(config, value, trainer):
    """Recheck the resolved capability scope against this process and training device."""
    c, d = config['capabilities'], value['device']
    memory = {'not_applicable': 0, 'a100_sxm4_40gb': 40, 'a100_sxm4_80gb': 80,
              'h100_sxm5_80gb': 80, 'l4': 24}.get(d['cuda_model'])
    require(memory is not None and c['gpu_count'] == d['visible_devices']
            and c['memory_gib_per_gpu'] == memory
            and c['dense_model'] == (value['model']['architecture'] == 'dense')
            and c['single_process'] == (trainer.accelerator.num_processes == 1)
            and c['vllm'] == value['method']['use_vllm'], unsupported('unsupported_stack'))
    if d['kind'] == 'cuda':
        import torch
        free, total = torch.cuda.mem_get_info(trainer.accelerator.device)
        # Nominal SKU capacity can exceed driver-visible memory. The engine has
        # already allocated its cache; guard real availability, never invent it.
        require(total > 0 and free > 0 and abs(total / 2**30 - memory) < 2,
                unsupported('unsupported_stack'))
