"""SDK hooks for pinned synchronous and partial/full-async SkyRL coordinators."""
from contextlib import ExitStack, contextmanager
import inspect
import json
from pathlib import Path
import threading
from types import CodeType, FunctionType

from akavion_runtime import rollout as rollout_cfg
from akavion_runtime.status import invalid, require, unsupported

from ._files import digest, read
from ._local_telemetry import LocalMonitor


SOURCE_COMMIT = '0c1a0f02cd5726ffe28f41cb8f1e75f14c573a95'
_COORDINATOR_LOCK = threading.Lock()
_QWEN3_06B_CONFIG_SHA = '660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd'
_ASYNC_TRAINER_SHA = '07f6f4ed21e0eaba597737b8fd29aa2bf4d6e48864f1fc6002af29024390dc51'
_PARTIAL_TRAINER_SHA = '02226ccea33bc7ff9906487bdf47e487eca951e299f8d400e67860cffbe15c5f'
_ASYNC_ENTRY_SHA = '11961976299c7b5cdbe172f6196d50ec7909ea684d21de7e6c267db660dc1ebf'
_MEGATRON_GPU_COUNTS = (1, 2, 4)
_FSDP_GPU_COUNTS = (1, 2, 4, 8)
_MULTITURN_ENVS = ('alfworld', 'webshop', 'r2egym')
_SCHEDULE_TOGGLES = (
    'rescore_fusion',
    'zero_advantage_row_packing',
    'witness_elision',
    'fast_weight_sync',
)


def _worker_gpu_descriptor(_actor):
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
        return None
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    gpu_uuid = str(getattr(props, 'uuid', '') or '').strip()
    if not gpu_uuid:
        return None
    return (gpu_uuid, str(props.name), int(props.total_memory))


def _discover_policy_worker_gpus(trainer, world):
    from ._usage import deduplicate_gpu_descriptors, descriptors_from_nvidia_smi
    try:
        ranks = getattr(getattr(trainer, 'policy_model', None), 'actor_infos', None) or ()
        handles = [getattr(info, 'handle', None) for info in ranks]
        if handles and all(hasattr(h, '__ray_call__') for h in handles):
            import ray
            raw = ray.get([h.__ray_call__.remote(_worker_gpu_descriptor) for h in handles])
            found = deduplicate_gpu_descriptors([item for item in raw if item is not None], max_gpus=world)
            if found:
                return found
    except Exception:
        pass
    return descriptors_from_nvidia_smi(max_gpus=world)


def _worker_visible_gpu_descriptors(_actor):
    """Probe inference actors' complete visible GPU set, including TP workers."""
    from ._usage import descriptors_from_torch_devices
    return descriptors_from_torch_devices(max_gpus=8)


def _discover_training_gpus(trainer, world, inference_groups):
    """Attribute both disaggregated pools once by physical UUID on one node."""
    from ._usage import deduplicate_gpu_descriptors
    found = _discover_policy_worker_gpus(trainer, world)
    placement = trainer.cfg.trainer.placement
    if placement.colocate_all:
        return world, found
    inference = trainer.cfg.generator.inference_engine
    total = world + inference.num_engines * inference.tensor_parallel_size
    require(len(found) == world, unsupported('skyrl_accounting_gpu_coverage'))
    handles = [actor for group in inference_groups for actor in group.get_actors()]
    require(handles, unsupported('skyrl_accounting_gpu_coverage'))
    try:
        import ray
        replies = ray.get([h.__ray_call__.remote(_worker_visible_gpu_descriptors) for h in handles], timeout=10)
    except Exception:
        raise unsupported('skyrl_accounting_gpu_coverage') from None
    require(isinstance(replies, (tuple, list))
            and all(isinstance(reply, (tuple, list)) for reply in replies),
            unsupported('skyrl_accounting_gpu_coverage'))
    all_gpus = deduplicate_gpu_descriptors(found + [item for reply in replies for item in reply])
    require(len(all_gpus) == total, unsupported('skyrl_accounting_gpu_coverage'))
    return total, all_gpus


def _verify_module(module, expected_digest, methods=(), *, function_overrides=None):
    """Check installed bytes and the named live bodies once, before training."""
    path = Path(module.__file__).resolve()
    source = read(path, 1 << 20, private=False)
    require(digest(source) == expected_digest, unsupported('skyrl_source_mismatch'))
    if not methods:
        return
    pending = [compile(source, str(path), 'exec', dont_inherit=True)]
    expected = {}
    while pending:
        code = pending.pop()
        if code.co_qualname in methods:
            expected[code.co_qualname] = code
        pending.extend(value for value in code.co_consts if type(value) is CodeType)
    for name in methods:
        fn = module
        for part in name.split('.'):
            fn = getattr(fn, part, None)
        if function_overrides is not None and name in function_overrides:
            fn = function_overrides[name]
        require(type(fn) is FunctionType and fn.__globals__ is vars(module)
                and fn.__qualname__ == name and fn.__code__ == expected.get(name),
                unsupported('skyrl_loaded_method_mismatch'))


def _unwrap_no_grad(torch_mod, wrapped):
    inner = getattr(wrapped, '__wrapped__', None)
    require(type(wrapped) is FunctionType and type(inner) is FunctionType, unsupported('skyrl_loaded_method_mismatch'))
    no_grad = torch_mod.no_grad()(inner)
    closure = inspect.getclosurevars(wrapped).nonlocals
    factory = closure.get('ctx_factory')
    require(wrapped.__code__ is no_grad.__code__ and wrapped.__globals__ is no_grad.__globals__
            and closure.get('func') is inner and type(getattr(factory, '__self__', None)) is torch_mod.no_grad
            and getattr(factory, '__func__', None) is torch_mod.no_grad.clone,
            unsupported('skyrl_loaded_method_mismatch'))
    return inner


def _coordinator_types():
    try:
        import torch
        from skyrl import __version__
        from skyrl.train import trainer
        from skyrl.train.config import SkyRLTrainConfig, config as config_module
        from skyrl.train.entrypoints import main_base
        from skyrl.train.utils import callbacks
    except ImportError:
        raise unsupported('skyrl_framework_unavailable') from None

    require(__version__ == '0.6.0.dev0', unsupported('skyrl_version_mismatch'))
    _verify_module(config_module, 'd476a28ea9c71e5bd8598a751a95f43002734e9ad06bbc2e0befac094cf7370e')
    _verify_module(main_base, 'ca2874ab1fc6fc4c844a7d86b7943a23fdcc7d0e95ffadc079849d8b7c1bf937',
                   ('BasePPOExp.run', 'BasePPOExp._setup_trainer', 'BasePPOExp.get_trainer'))
    no_grad_overrides = {
        'RayPPOTrainer.compute_advantages_and_returns': _unwrap_no_grad(
            torch, trainer.RayPPOTrainer.compute_advantages_and_returns),
        'RayPPOTrainer.fwd_logprobs_values_reward': _unwrap_no_grad(
            torch, trainer.RayPPOTrainer.fwd_logprobs_values_reward),
        'RayPPOTrainer._normalize_advantages': _unwrap_no_grad(
            torch, trainer.RayPPOTrainer._normalize_advantages),
    }
    _verify_module(trainer, '725ccd2b82f86c425251a257a93d7179e350f07aacd5165476f08261fded2cb7',
                   ('RayPPOTrainer.train', 'RayPPOTrainer.build_models', 'RayPPOTrainer.add_callback',
                    'RayPPOTrainer._fire', 'RayPPOTrainer._build_callback_input',
                    'RayPPOTrainer.compute_advantages_and_returns', 'RayPPOTrainer.train_critic_and_policy',
                    'RayPPOTrainer._execute_training_step', 'RayPPOTrainer._skip_policy_forward',
                    'RayPPOTrainer.fwd_logprobs_values_reward', 'RayPPOTrainer._normalize_advantages'),
                   function_overrides=no_grad_overrides)
    _verify_module(callbacks, '9eb22e00abb89431e603ad6f68579b573b7ae113c760cfdd397b55a2d2b708c2',
                   ('CallbackHandler.add', 'CallbackHandler._dispatch'))
    require(main_base.RayPPOTrainer is trainer.RayPPOTrainer
            and SkyRLTrainConfig is config_module.SkyRLTrainConfig
            and trainer.CallbackHandler is callbacks.CallbackHandler, unsupported('skyrl_loaded_method_mismatch'))
    return main_base.BasePPOExp, trainer.RayPPOTrainer, SkyRLTrainConfig, callbacks.TrainingCallback


def _async_coordinator_types(colocated):
    """Admit only the upstream example's exact async experiment and trainer."""
    import importlib
    from skyrl.train import fully_async_trainer, partial_rollout_trainer
    from skyrl.train.entrypoints import main_base
    entry = importlib.import_module('examples.train.fully_async.main_fully_async')
    _verify_module(entry, _ASYNC_ENTRY_SHA, ('FullyAsyncPPOExp.get_trainer',))
    _verify_module(fully_async_trainer, _ASYNC_TRAINER_SHA,
                   ('FullyAsyncRayPPOTrainer.__init__', 'FullyAsyncRayPPOTrainer.train',
                    'FullyAsyncRayPPOTrainer._run_training', 'FullyAsyncRayPPOTrainer._sync_weights_after_training_step',
                    'FullyAsyncRayPPOTrainer._build_callback_input'))
    _verify_module(partial_rollout_trainer, _PARTIAL_TRAINER_SHA,
                   ('PartialRolloutRayPPOTrainer._before_training_step',
                    'PartialRolloutRayPPOTrainer._after_training_loop',
                    'PartialRolloutRayPPOTrainer._validate_placement_and_capacity'))
    require(entry.BasePPOExp is main_base.BasePPOExp
            and entry.FullyAsyncRayPPOTrainer is fully_async_trainer.FullyAsyncRayPPOTrainer
            and entry.PartialRolloutRayPPOTrainer is partial_rollout_trainer.PartialRolloutRayPPOTrainer
            and entry.FullyAsyncPPOExp.__bases__ == (main_base.BasePPOExp,),
            unsupported('skyrl_loaded_method_mismatch'))
    trainer_type = (partial_rollout_trainer.PartialRolloutRayPPOTrainer if colocated
                    else fully_async_trainer.FullyAsyncRayPPOTrainer)
    return entry.FullyAsyncPPOExp, trainer_type


def _admit_model_config(data):
    if digest(data) == _QWEN3_06B_CONFIG_SHA:
        return None
    try:
        parsed = json.loads(data.decode('utf-8'))
    except (UnicodeDecodeError, ValueError):
        raise unsupported('skyrl_model_config_unsupported') from None
    require(type(parsed) is dict, unsupported('skyrl_model_config_unsupported'))
    model_type = parsed.get('model_type')
    hybrid_kind = False
    moe_text_node = None
    if model_type == 'qwen3_5':
        text_config = parsed.get('text_config')
        require(parsed.get('architectures') == ['Qwen3_5ForConditionalGeneration']
                and type(text_config) is dict and text_config.get('model_type') == 'qwen3_5_text',
                unsupported('skyrl_model_config_unsupported'))
        layers = text_config.get('layer_types')
        count = text_config.get('num_hidden_layers')
        require(type(count) is int and 0 < count <= 256 and type(layers) is list
                and len(layers) == count and all(v in ('linear_attention', 'full_attention') for v in layers),
                unsupported('skyrl_model_config_unsupported'))
        hybrid_kind = 'qwen3_5'
    elif model_type in ('qwen3_5_moe', 'qwen3_5_moe_text'):
        if model_type == 'qwen3_5_moe':
            text_config = parsed.get('text_config')
            require(parsed.get('architectures') == ['Qwen3_5MoeForConditionalGeneration']
                    and type(text_config) is dict and text_config.get('model_type') == 'qwen3_5_moe_text',
                    unsupported('skyrl_model_config_unsupported'))
        else:
            text_config = parsed
            require(parsed.get('architectures') == ['Qwen3_5MoeForCausalLM'],
                    unsupported('skyrl_model_config_unsupported'))
        layers = text_config.get('layer_types')
        count = text_config.get('num_hidden_layers')
        num_experts = text_config.get('num_experts')
        experts_per_tok = text_config.get('num_experts_per_tok')
        require(type(count) is int and 0 < count <= 256 and type(layers) is list
                and len(layers) == count and all(v in ('linear_attention', 'full_attention') for v in layers)
                and type(num_experts) is int and 0 < num_experts <= 1024
                and (experts_per_tok is None
                     or (type(experts_per_tok) is int and 0 < experts_per_tok <= num_experts)),
                unsupported('skyrl_model_config_unsupported'))
        hybrid_kind = model_type
        moe_text_node = text_config
    else:
        require((model_type, parsed.get('architectures')) in (
                    ('qwen3', ['Qwen3ForCausalLM']), ('llama', ['LlamaForCausalLM'])),
                unsupported('skyrl_model_config_unsupported'))
    pending = [parsed]
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(v for v in node if isinstance(v, (dict, list)))
            continue
        require(not node.get('auto_map')
                and (node is moe_text_node or node.get('num_experts') is None)
                and node.get('num_local_experts') is None,
            unsupported('skyrl_model_config_unsupported'))
        for key, value in node.items():
            if isinstance(value, (dict, list)):
                pending.append(value)
            if 'dropout' in key.lower() or 'jitter' in key.lower():
                require(type(value) is not bool and value in (None, 0, 0.0),
                        unsupported('skyrl_model_config_unsupported'))
    return hybrid_kind


def _async_enabled(cfg):
    return getattr(cfg.trainer.fully_async, 'enabled', False) is True


def _admit_weight_only_correction(algorithm):
    """Weights may depend on proximal/behavior logprobs; loss masks cannot change."""
    correction = getattr(algorithm, 'off_policy_correction', None)
    require(not getattr(algorithm, 'use_tis', False)
            and getattr(correction, 'tis_ratio_type', None) in (None, 'token', 'sequence')
            and all(getattr(correction, key, None) is None for key in (
                'sequence_mask_metric', 'outlier_token_is_threshold_low', 'outlier_token_is_threshold_high',
                'token_mask_is_threshold_low', 'token_mask_is_threshold_high')),
            unsupported('skyrl_recipe_unsupported'))
    ratio = getattr(correction, 'tis_ratio_type', None)
    if ratio is not None:
        import math
        cap = getattr(correction, ratio + '_tis_ratio_clip_high', None)
        require(type(cap) in (int, float) and math.isfinite(cap) and cap > 0,
                unsupported('skyrl_recipe_unsupported'))


def _hybrid_single_trajectory_unpadding(trainer):
    """Permit unpadding only where one independent recurrent sequence is forwarded."""
    remove_padding = getattr(trainer, 'remove_microbatch_padding', True)
    require(type(remove_padding) is bool, unsupported('skyrl_hybrid_model_path_unsupported'))
    if remove_padding:
        train_rows = getattr(trainer, 'micro_train_batch_size_per_gpu', None)
        forward_rows = getattr(trainer, 'micro_forward_batch_size_per_gpu', None)
        token_budget = getattr(trainer, 'max_tokens_per_microbatch', -1)
        require(type(train_rows) is int and train_rows == 1
                and type(forward_rows) is int and forward_rows == 1
                and type(token_budget) is int and token_budget <= 0
                and getattr(trainer.policy, 'sequence_parallel_size', 1) == 1,
                unsupported('skyrl_hybrid_model_path_unsupported'))
    return remove_padding


def _gpu_counts_for_strategy(strategy):
    return _FSDP_GPU_COUNTS if strategy == 'fsdp' else _MEGATRON_GPU_COUNTS


def _admit_recipe(cfg, plan=None):
    trainer = cfg.trainer
    placement = trainer.placement
    inference = cfg.generator.inference_engine
    composition = plan.get('composition') if isinstance(plan, dict) else None
    lora = trainer.policy.model.lora
    require(trainer.strategy in ('megatron', 'fsdp')
            and trainer.algorithm.advantage_estimator == 'grpo'
            and trainer.resume_mode in (None, 'none') and trainer.fully_async.simulate_training is False
            and cfg.environment.env_class in ('gsm8k', *_MULTITURN_ENVS) and not trainer.critic.model.path
            and trainer.mtp.enabled is False
            and type(lora.rank) is int and lora.rank >= 0
            and (lora.rank == 0 or getattr(lora, 'dropout', 0.0) == 0.0),
            unsupported('skyrl_recipe_unsupported'))
    if composition == 'policy_input_projection':
        require(trainer.strategy == 'megatron' and lora.rank == 0,
                unsupported('skyrl_recipe_unsupported'))

    uses_ref = bool(trainer.algorithm.use_kl_loss or trainer.algorithm.use_kl_in_reward)
    async_run = _async_enabled(cfg)
    gpu_counts = _gpu_counts_for_strategy(trainer.strategy)
    max_gpus = max(gpu_counts)
    require((placement.colocate_all or async_run) and placement.policy_num_nodes == 1
            and type(placement.policy_num_gpus_per_node) is int
            and placement.policy_num_gpus_per_node in gpu_counts
            and (not uses_ref or (placement.ref_num_nodes == 1
                                  and placement.ref_num_gpus_per_node == placement.policy_num_gpus_per_node))
            and inference.backend == 'vllm'
            and inference.pipeline_parallel_size == 1 and inference.data_parallel_size == 1
            and type(inference.tensor_parallel_size) is int
            and inference.tensor_parallel_size in gpu_counts
            and type(inference.num_engines) is int and 0 < inference.num_engines <= max_gpus
            and (not placement.colocate_all
                 or inference.num_engines * inference.tensor_parallel_size == placement.policy_num_gpus_per_node)
            and inference.num_engines * inference.tensor_parallel_size <= max_gpus
            and (placement.colocate_all
                 or placement.policy_num_gpus_per_node + inference.num_engines * inference.tensor_parallel_size <= max_gpus)
            and inference.run_engines_locally and inference.weight_sync_backend == 'nccl',
            unsupported('skyrl_placement_unsupported'))

    if async_run:
        require(trainer.strategy == 'fsdp' and not getattr(cfg.generator, 'batched', True)
                and not getattr(trainer.fully_async, 'sample_full_batch', False)
                and trainer.algorithm.policy_loss_type in ('rollout_is', 'reinforce')
                and not getattr(trainer.algorithm, 'enable_sample_support_replay', False)
                and not getattr(trainer.algorithm, 'enable_score_centering', False),
                unsupported('skyrl_async_recipe_unsupported'))
    if cfg.environment.env_class in _MULTITURN_ENVS:
        require(not getattr(cfg.generator, 'batched', True)
                and not getattr(cfg.generator, 'step_wise_trajectories', False),
                unsupported('skyrl_multiturn_recipe_unsupported'))

    if trainer.strategy == 'megatron':
        engines = (trainer.policy.megatron_config, trainer.ref.megatron_config) if uses_ref else (
            trainer.policy.megatron_config,)
        for engine in engines:
            require(engine.tensor_model_parallel_size in (1, 2)
                    and engine.pipeline_model_parallel_size == 1
                    and engine.context_parallel_size == 1
                    and engine.expert_model_parallel_size == 1
                    and placement.policy_num_gpus_per_node % engine.tensor_model_parallel_size == 0,
                    unsupported('skyrl_actor_topology'))
    else:
        require(getattr(trainer.policy, 'sequence_parallel_size', 1) == 1
                and not getattr(trainer.policy, 'use_torch_compile', False)
                and (not uses_ref or getattr(trainer.ref, 'sequence_parallel_size', 1) == 1),
                unsupported('skyrl_actor_topology'))

    if isinstance(plan, dict):
        rf = bool(plan.get('rescore_fusion'))
        rp = bool(plan.get('zero_advantage_row_packing'))
        we = bool(plan.get('witness_elision'))
        if rf or rp or we:
            train_bsz = getattr(trainer, 'train_batch_size', None)
            mini_bsz = getattr(trainer, 'policy_mini_batch_size', train_bsz)
            require(getattr(trainer, 'update_epochs_per_batch', 1) == 1
                    and mini_bsz == train_bsz
                    and not getattr(cfg.generator, 'step_wise_trajectories', False),
                    unsupported('skyrl_recipe_unsupported'))
        if rf:
            require(not trainer.algorithm.use_kl_in_reward
                    and getattr(trainer.algorithm, 'policy_loss_type', 'regular') in (
                        ('rollout_is', 'reinforce') if async_run else ('regular', 'dual_clip')),
                    unsupported('skyrl_recipe_unsupported'))
            _admit_weight_only_correction(trainer.algorithm)
        if rp or we:
            require(not trainer.algorithm.use_kl_loss
                    and not getattr(trainer.algorithm, 'use_entropy_loss', False),
                    unsupported('skyrl_kl_or_entropy_blocks_elision'))
            require(not getattr(trainer.algorithm, 'enable_score_centering', False)
                    and not getattr(trainer.algorithm, 'enable_sample_support_replay', False),
                    unsupported('skyrl_recipe_unsupported'))

    model = trainer.policy.model.path
    # TrainerConfig.__post_init__ resolves the default to the policy path.
    # build_models uses ref.model.path only when a KL term creates a ref worker.
    if uses_ref:
        require(trainer.ref.model.path == model, unsupported('skyrl_reference_model_unsupported'))
    try:
        if model == 'Qwen/Qwen3-0.6B':
            from transformers.utils.hub import cached_file
            config = cached_file(model, 'config.json', local_files_only=True)
        else:
            config = Path(model) / 'config.json'
        data = read(Path(config).resolve(), 1 << 20, private=False)
    except ImportError:
        raise unsupported('skyrl_framework_unavailable') from None
    except (TypeError, OSError):
        raise unsupported('skyrl_model_config_unsupported') from None
    hybrid = _admit_model_config(data)
    if hybrid:
        # Independent rows retain recurrent history. Unpadding one row removes
        # padding without concatenating independent recurrent sequences.
        overrides = getattr(trainer.policy, 'model_config_kwargs', {})
        if hybrid == 'qwen3_5_moe':
            allowed_overrides = {'use_cache', 'text_config'}
        elif hybrid == 'qwen3_5_moe_text':
            allowed_overrides = {'use_cache', 'router_aux_loss_coef'}
        else:
            allowed_overrides = {'use_cache'}
        require(type(overrides) is dict and set(overrides) <= allowed_overrides
                and overrides.get('use_cache', False) is False,
                unsupported('skyrl_hybrid_model_overrides_unsupported'))
        if hybrid == 'qwen3_5_moe':
            if 'text_config' in overrides:
                text_overrides = overrides['text_config']
                require(type(text_overrides) is dict
                        and set(text_overrides) <= {'use_cache', 'router_aux_loss_coef'}
                        and text_overrides.get('use_cache', False) is False,
                        unsupported('skyrl_hybrid_model_overrides_unsupported'))
            else:
                text_overrides = {}
            aux_coef = text_overrides.get('router_aux_loss_coef')
            require('router_aux_loss_coef' in text_overrides
                    and type(aux_coef) in (int, float) and aux_coef == 0.0,
                    unsupported('skyrl_moe_aux_loss_unsupported'))
        elif hybrid == 'qwen3_5_moe_text':
            aux_coef = overrides.get('router_aux_loss_coef')
            require('router_aux_loss_coef' in overrides
                    and type(aux_coef) in (int, float) and aux_coef == 0.0,
                    unsupported('skyrl_moe_aux_loss_unsupported'))
        require(trainer.strategy == 'fsdp' and getattr(trainer.policy, 'language_model_only', False)
                and getattr(inference, 'language_model_only', False),
                unsupported('skyrl_hybrid_model_path_unsupported'))
        _hybrid_single_trajectory_unpadding(trainer)
    try:
        model_cfg = json.loads(data.decode('utf-8'))
    except (UnicodeDecodeError, ValueError):
        model_cfg = None
    if rollout_cfg._extract_ngram_config('skyrl', cfg)[1] is not None:
        sp = getattr(cfg.generator, 'sampling_params', None)
        raw_temp = getattr(sp, 'temperature', None) if sp is not None else None
        raw_n = getattr(cfg.generator, 'n_samples_per_prompt', 1)
        raw_bsz = getattr(trainer, 'train_batch_size', 0)
        n_samples = rollout_cfg.parse_nonneg_int(1 if raw_n is None else raw_n, field_name='n_samples_per_prompt')
        train_bsz = rollout_cfg.parse_nonneg_int(0 if raw_bsz is None else raw_bsz, field_name='train_batch_size')
        rollout_cfg.audit_adapter_ngram_if_configured(
            'skyrl',
            cfg,
            model_config=model_cfg,
            workload_regime=rollout_cfg.infer_workload_regime(getattr(cfg.environment, 'env_class', None)),
            temperature=raw_temp,
            logprobs_requested=True,
            logprobs_mode=None,
            batch_pool_size=train_bsz * n_samples,
            on_ngram_violation='refuse',
        )


def configure_rollout(
    cfg,
    *,
    engine=None,
    model_config=None,
    workload_regime=None,
    enable_ngram=False,
    batch_pool_size=0,
    token_only_rewards=False,
    on_ngram_unavailable='baseline',
):
    """Apply hardened async rollout flags and optional opt-in ngram (k = 4) to SkyRL config."""
    ie = cfg.generator.inference_engine
    resolved_engine = engine or str(getattr(ie, 'backend', 'vllm') or 'vllm').lower()
    sp = getattr(cfg.generator, 'sampling_params', None)
    guards = rollout_cfg._extract_decoding_guards('skyrl', cfg)
    regime = rollout_cfg.infer_workload_regime(
        workload_regime if workload_regime is not None else getattr(getattr(cfg, 'environment', None), 'env_class', None)
    )
    ngram_facts = None
    if enable_ngram:
        require(isinstance(model_config, dict), invalid('rollout_model_config_invalid'))
        raw_temp = getattr(sp, 'temperature', None) if sp is not None else None
        require(raw_temp is not None, invalid('rollout_sampling_param_invalid', 'temperature'))
        temp = rollout_cfg.parse_finite_float(raw_temp, field_name='temperature')
        bsz = rollout_cfg.parse_nonneg_int(batch_pool_size or 0, field_name='batch_pool_size')
        ngram_facts = rollout_cfg.facts_from_model_config(
            model_config,
            engine=resolved_engine,
            workload_regime=regime,
            batch_pool_size=bsz,
            temperature=temp,
            logprobs_requested=True,
            logprobs_mode=guards['logprobs_mode'],
            beam_search=guards['beam_search'],
            custom_logits_processor=guards['custom_logits_processor'],
            structured_outputs=guards['structured_outputs'],
        )
    built = rollout_cfg.build_rollout_config(
        'skyrl',
        resolved_engine,
        logprobs_requested=True,
        multi_turn=True,
        token_only_rewards=token_only_rewards,
        ngram_facts=ngram_facts,
        on_ngram_unavailable=on_ngram_unavailable,
    )
    final_cfg, _applied = rollout_cfg.apply_and_finalize_rollout_config(
        cfg, built, on_unavailable=on_ngram_unavailable
    )
    return final_cfg


def _observe(trainer, callback_type, context, world, *, inference_groups=(), resources=None):
    horizon = trainer.total_training_steps
    require(type(horizon) is int and 0 < horizon <= (1 << 63) - 1 and trainer.global_step == 0,
            unsupported('fresh_horizon_required'))
    if getattr(getattr(trainer, 'cfg', None), 'trainer', None) is not None:
        accounting_world, worker_gpus = _discover_training_gpus(trainer, world, inference_groups)
    else:
        accounting_world, worker_gpus = world, _discover_policy_worker_gpus(trainer, world)
    monitor = context.monitor = LocalMonitor(
        context.directory, context.plan['composition'], context.report_interval,
        run_id=context.telemetry_id, persistent=context.telemetry_persistent,
        state_fallback=context.telemetry_state_fallback, client=context.verified_client,
    )

    class Observer(callback_type):
        started = ended = False
        completed = 0

        def on_train_start(self, owner, state, control):
            require(not self.started and owner is trainer and state.global_step == 0 and state.total_steps == horizon,
                    invalid('skyrl_train_start'))
            self.started = True
            monitor.start('skyrl_grpo', horizon, world_size=accounting_world, gpus=worker_gpus)
            from ._engine_usage import observe_skyrl
            self.engine_usage = observe_skyrl(trainer, monitor)
            self.engine_usage.__enter__()
            if resources is not None:
                resources.callback(self.engine_usage.__exit__, None, None, None)

        def on_log(self, owner, state, control):
            logs = state.logs
            # SkyRL also logs eval-before-train. Count only the post-update
            # event after sampler weight sync, using the trainer's own marker.
            if 'trainer/global_step' not in logs:
                return
            step = state.global_step
            require(self.started and not self.ended and owner is trainer and type(step) is int
                    and step == self.completed + 1 and step <= horizon and logs['trainer/global_step'] == step,
                    invalid('skyrl_update_order'))
            self.completed = context.completed = step
            monitor.step(step, logs)

        def on_train_end(self, owner, state, control):
            require(self.started and not self.ended and owner is trainer
                    and self.completed == state.global_step == horizon, invalid('skyrl_incomplete_training'))
            self.ended = True

    observer = Observer()
    trainer.add_callback(observer)
    return observer


def run(function, args, kwargs, context):
    """Route one BasePPOExp.run on the decorated coordinator's own thread."""
    from . import ACTIVE
    from ._profile import check_sources
    check_sources()
    with _coordinator_lease():
        exp_type, trainer_type, cfg_type, callback_type = _coordinator_types()
        binding = inspect.signature(function).bind(*args, **kwargs)
        configs = [value for value in binding.arguments.values() if type(value) is cfg_type]
        require(len(configs) == 1, unsupported('skyrl_config_argument_required'))
        cfg = configs[0]
        _admit_recipe(cfg, context.plan)
        if cfg.environment.env_class in _MULTITURN_ENVS:
            from skyrl.train.generators import skyrl_gym_generator
            _verify_module(skyrl_gym_generator,
                           '02bf277c1eb7becc557e909e79922ac43c00fe2b81ae29e9acc8904830e81db5',
                           ('SkyRLGymGenerator.agent_loop', 'SkyRLGymGenerator.generate'))
        if _async_enabled(cfg):
            exp_type, trainer_type = _async_coordinator_types(cfg.trainer.placement.colocate_all)
        inherited_run = 'run' not in vars(exp_type)
        original = exp_type.run
        thread = threading.get_ident()

        def routed(exp):
            # Ray runs the synchronous trainer in its own task. An unrelated
            # invocation in this process keeps the original SkyRL behavior.
            if ACTIVE.get() is not context or threading.get_ident() != thread:
                return original(exp)
            try:
                require(type(exp) is exp_type, unsupported('skyrl_custom_experiment_unsupported'))
                require(not context.constructed and exp.cfg is cfg,
                        invalid('skyrl_experiment_owner'))
                context.constructed = True
                return _run_experiment(exp, original, trainer_type, callback_type, context)
            except BaseException as error:
                context.guard_failure = error
                raise

        exp_type.run = routed
        try:
            result = function(*args, **kwargs)
            if context.guard_failure is not None:
                raise context.guard_failure
            require(context.constructed, unsupported('skyrl_entrypoint_requires_base_experiment_run'))
            require(context.final_validated, invalid('skyrl_incomplete_training'))
            return result
        finally:
            if inherited_run:
                del exp_type.run
            else:
                exp_type.run = original


@contextmanager
def _coordinator_lease():
    require(_COORDINATOR_LOCK.acquire(blocking=False), invalid('skyrl_coordinator_busy'))
    try:
        yield
    finally:
        _COORDINATOR_LOCK.release()


def _run_experiment(exp, original_run, trainer_type, callback_type, context):
    setup = exp._setup_trainer
    require('_setup_trainer' not in vars(exp) and setup.__func__ is type(exp)._setup_trainer,
            unsupported('skyrl_experiment_modified'))
    observer = counts = None
    schedule_active = False
    world = 0
    with ExitStack() as resources:
        def observed_setup():
            nonlocal observer, counts, schedule_active, world
            require(observer is None, invalid('akavion_multiple_trainers'))
            trainer = setup()
            require(type(trainer) is trainer_type and trainer.cfg is exp.cfg and
                    trainer.train.__func__ is trainer_type.train, unsupported('skyrl_trainer_modified'))
            ranks = trainer.policy_model.actor_infos
            world = len(ranks)
            strategy = exp.cfg.trainer.strategy
            expected_gpus = exp.cfg.trainer.placement.policy_num_gpus_per_node
            require(world == trainer._num_training_gpus == expected_gpus
                    and world in _gpu_counts_for_strategy(strategy),
                    unsupported('skyrl_actor_topology'))
            observed = {
                (a.rank.world_size, a.rank.dp_size, a.rank.pp_size, a.rank.dp, a.rank.pp, a.rank.sp, a.rank.tp)
                for a in ranks
            }
            if strategy == 'megatron':
                tp_size = exp.cfg.trainer.policy.megatron_config.tensor_model_parallel_size
                require(tp_size in (1, 2) and world % tp_size == 0, unsupported('skyrl_actor_topology'))
                dp_size = world // tp_size
                expected_ranks = {
                    (world, dp_size, 1, dp, 0, 0, tp)
                    for dp in range(dp_size) for tp in range(tp_size)
                }
                require(observed == expected_ranks, unsupported('skyrl_actor_topology'))
            elif strategy == 'fsdp':
                expected_ranks = {(world, world, 1, dp, 0, 0, 0) for dp in range(world)}
                require(observed == expected_ranks, unsupported('skyrl_actor_topology'))
            else:
                raise unsupported('skyrl_actor_topology')
            if context.plan['composition'] == 'policy_input_projection':
                from ._skyrl_megatron import policy_input_projection
                counts = resources.enter_context(policy_input_projection(trainer))
            elif any(context.plan.get(k) for k in _SCHEDULE_TOGGLES):
                from ._skyrl_schedule import configured_schedule
                counts = resources.enter_context(configured_schedule(trainer, context.plan))
                schedule_active = True
            observer = _observe(trainer, callback_type, context, world,
                                inference_groups=getattr(exp, '_server_groups', None) or (), resources=resources)
            # Keep the backend's own scalar counters through cleanup, including
            # when a failure occurs after staging but before an update completes.
            context.skyrl_report = dict(source_commit=SOURCE_COMMIT, backend=strategy, world_size=world,
                                        completed_steps=0, counters=counts if counts is not None else {})
            if _async_enabled(exp.cfg):
                context.skyrl_report['training_mode'] = (
                    'partial_rollout' if exp.cfg.trainer.placement.colocate_all else 'fully_async')
                context.skyrl_report['staleness_contract'] = 'upstream_capacity_control_not_hard_per_trajectory_bound'
            resources.callback(trainer._callback_handler.callbacks.remove, observer)
            return trainer

        exp._setup_trainer = observed_setup
        try:
            result = original_run(exp)
        finally:
            del exp._setup_trainer
            if observer is not None:
                context.skyrl_report['completed_steps'] = observer.completed
    require(observer is not None and observer.ended, invalid('skyrl_incomplete_training'))
    if schedule_active:
        from ._skyrl_schedule import validate_schedule_completion
        validate_schedule_completion(counts, observer.completed, context.plan)
    elif counts is not None:
        require(counts['policy_batches_projected'] == observer.completed > 0 and counts['return_elements_omitted'] > 0,
                invalid('skyrl_projection_unused'))
    context.final_validated = True
    return result
