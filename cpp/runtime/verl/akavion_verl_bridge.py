"""Thin veRL registration/serialization glue. Policy and hook control are C++."""
import math
import _akavion_verl_cpp as _cpp

_REGISTERED = None


def loss(model_output, data, dp_group=None, *, lease_id):
    # A Python module function can be pickled by name; nanobind nb_func cannot.
    return _cpp.worker_loss(model_output, data, dp_group, lease_id)


def _is_lora_adapter_config(model_cfg):
    if model_cfg is None:
        return False
    lora_rank = int(model_cfg.get('lora_rank', 0) or 0)
    lora_cfg = model_cfg.get('lora', None)
    if lora_rank <= 0 and lora_cfg is not None:
        lora_rank = int(lora_cfg.get('rank', 0) or 0)
    lora_merge = bool(lora_cfg.get('merge', False)) if lora_cfg is not None else False
    return lora_rank > 0 and not lora_merge


def register():
    """Register the explicit experimental trainer; imports frameworks lazily."""
    global _REGISTERED
    if _REGISTERED is not None:
        return _REGISTERED
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
    from verl.workers.engine_workers import ActorRolloutRefWorker
    from verl.single_controller.base.decorator import (
        Dispatch, register as remote_method, make_nd_compute_dataproto_dispatch_fn,
    )

    @remote_method(dispatch_mode=Dispatch.ONE_TO_ALL)
    def prepare(self, contract):
        return _cpp.prepare_worker(self, contract)
    @remote_method(dispatch_mode=Dispatch.ONE_TO_ALL)
    def arm(self, lease_id, generation, rows):
        return _cpp.arm_worker(self, lease_id, generation, rows)
    @remote_method(dispatch_mode=Dispatch.ONE_TO_ALL)
    def release(self, lease_id):
        return _cpp.release_worker(self, lease_id)
    @remote_method(dispatch_mode=Dispatch.ONE_TO_ALL)
    def weight_digest(self, skip_hash=False):
        import hashlib
        import torch
        engine = self.actor.engine
        modules = engine.module if isinstance(engine.module, list) else [engine.module]
        hasher = hashlib.sha256()
        finite = True
        offloaded_ddp = False
        chunk_limit = 32 * 1024 * 1024
        staged_headers = []
        staged_views = []
        staged_bytes = 0
        finite_checks = []

        def _flush_staged():
            nonlocal staged_bytes
            if not staged_views:
                return
            combined = torch.cat(staged_views).cpu().numpy().tobytes()
            offset = 0
            for hdr, nbytes in staged_headers:
                hasher.update(hdr)
                hasher.update(memoryview(combined)[offset:offset + nbytes])
                offset += nbytes
            staged_headers.clear()
            staged_views.clear()
            staged_bytes = 0

        with torch.no_grad():
            for chunk_idx, mod in enumerate(modules):
                for name, param in mod.named_parameters():
                    if not param.requires_grad:
                        continue
                    tensor = param.detach()
                    if hasattr(tensor, 'to_local'):
                        tensor = tensor.to_local()
                    if tensor.numel() == 0:
                        if not skip_hash:
                            _flush_staged()
                            hasher.update(f'{chunk_idx}:{name}:empty:{tensor.dtype}'.encode())
                        continue
                    if tensor.untyped_storage().size() == 0:
                        offloaded_ddp = True
                        continue
                    finite_checks.append(torch.isfinite(tensor).all().reshape(1))
                    if skip_hash:
                        continue
                    flat_u8 = tensor.contiguous().view(-1).view(torch.uint8)
                    nbytes = int(flat_u8.numel())
                    hdr = f'{chunk_idx}:{name}:{tuple(tensor.shape)}:{tensor.dtype}:'.encode()
                    if staged_views and (
                        staged_views[0].device != flat_u8.device
                        or staged_bytes + nbytes > chunk_limit
                    ):
                        _flush_staged()
                    staged_headers.append((hdr, nbytes))
                    staged_views.append(flat_u8)
                    staged_bytes += nbytes
            if not skip_hash:
                _flush_staged()
            if finite_checks:
                first_dev = getattr(finite_checks[0], 'device', None)
                if first_dev is not None and all(getattr(c, 'device', None) == first_dev for c in finite_checks):
                    if not bool(torch.cat(finite_checks).all()):
                        finite = False
                elif not bool(torch.cat([c.cpu() for c in finite_checks]).all()):
                    finite = False
            if offloaded_ddp:
                hashed_buffers = 0
                for chunk_idx, mod in enumerate(modules):
                    for buf_group in (getattr(mod, 'buffers', ()), getattr(mod, 'expert_parallel_buffers', ())):
                        for buf_idx, buf in enumerate(buf_group):
                            cpu_data = getattr(buf, 'param_data_cpu', None)
                            if cpu_data is None:
                                cpu_data = getattr(getattr(buf, 'param_data', None), 'cpu_data', None)
                            if cpu_data is None:
                                continue
                            if not bool(torch.isfinite(cpu_data).all()):
                                finite = False
                            if not skip_hash:
                                raw = cpu_data.contiguous().view(-1).view(torch.uint8).numpy().tobytes()
                                hasher.update(f'offload:{chunk_idx}:{buf_idx}:{tuple(cpu_data.shape)}:{cpu_data.dtype}:'.encode())
                                hasher.update(raw)
                            hashed_buffers += 1
                if hashed_buffers == 0:
                    finite = False
        lora_adapter_mode = _is_lora_adapter_config(self.config.model)
        free_cache_engine = bool(self.config.rollout.get('free_cache_engine', True))
        return (finite, '' if skip_hash else hasher.hexdigest(), lora_adapter_mode, free_cache_engine)
    @remote_method(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name='actor'))
    def update(self, data):
        return _cpp.update_worker(self, data, super(AkavionWorker, self).update_actor)

    class AkavionWorker(ActorRolloutRefWorker):
        akavion_prepare = prepare
        akavion_arm = arm
        akavion_release = release
        akavion_weight_digest = weight_digest
        update_actor = update

    class AkavionSync(PPOTrainerSync):
        def __init__(self, config):
            super().__init__(config)
            _cpp.trainer_construct(self)

        def _init_resource_pool_mgr(self):
            super()._init_resource_pool_mgr()
            _cpp.configure_workers(self, AkavionWorker)

        def init(self):
            super().init()
            _cpp.initialize_trainer(self)

        def on_init_end(self):
            if not _cpp.fast_weight_sync_enabled(self):
                return super().on_init_end()
            model_cfg = self.config.actor_rollout_ref.model
            cfg_lora = _is_lora_adapter_config(model_cfg)
            digests = self.actor_rollout_wg.akavion_weight_digest(not cfg_lora)
            if not digests or not all(item[0] for item in digests):
                raise ValueError('verl_weight_sync_nonfinite')
            self._akv_lora_adapter_mode = all(item[2] for item in digests)
            self._akv_last_digests = (
                [item[1] for item in digests]
                if (cfg_lora and self._akv_lora_adapter_mode)
                else None
            )
            self._akv_free_cache_engine = any(item[3] for item in digests)
            self._akv_kv_only_sleep = False
            resume_mode = str(self.config.trainer.get('resume_mode', 'disable'))
            load_format = str(self.config.actor_rollout_ref.rollout.get('load_format', 'auto'))
            lora_cfg = model_cfg.get('lora', None)
            has_adapter_ckpt = bool(
                model_cfg.get('lora_adapter_path', None)
                or (lora_cfg.get('adapter_path', None) if lora_cfg is not None else None)
            )
            rollout_name = str(self.config.actor_rollout_ref.rollout.get('name', 'vllm'))
            actor_cfg = self.config.actor_rollout_ref.actor
            meg_cfg = actor_cfg.get('megatron', None)
            uses_dist_ckpt = bool(
                meg_cfg is not None
                and (meg_cfg.get('use_dist_checkpointing', False) or meg_cfg.get('dist_checkpointing_path', None))
            )
            # PPOTrainer._setup() already called sleep_replicas() before on_init_end().
            # Elide initial sync only when rollout weights were not discarded by level-2 sleep
            # and actor weights were initialized from the same HF model.path as rollout.
            can_elide_init = (
                resume_mode == 'disable'
                and 'dummy' not in load_format
                and not has_adapter_ckpt
                and not uses_dist_ckpt
                and (not self._akv_free_cache_engine or self._akv_lora_adapter_mode)
            )
            if can_elide_init:
                if self._akv_free_cache_engine:
                    if rollout_name == 'sglang':
                        self.checkpoint_manager.resume_kv_cache_replicas()
                    else:
                        self.checkpoint_manager.wake_up_replicas()
                _cpp.record_weight_sync(self, 'initial_elided')
                return None
            result = super().on_init_end()
            _cpp.record_weight_sync(self, 'executed')
            return result

        def on_sample_end(self):
            if not _cpp.fast_weight_sync_enabled(self):
                return super().on_sample_end()
            self._akv_kv_only_sleep = False
            rollout_name = str(self.config.actor_rollout_ref.rollout.get('name', 'vllm'))
            free_cache = getattr(
                self, '_akv_free_cache_engine',
                bool(self.config.actor_rollout_ref.rollout.get('free_cache_engine', True)),
            )
            lora_adapter = getattr(self, '_akv_lora_adapter_mode', False)
            actor_cfg = self.config.actor_rollout_ref.actor
            strategy = str(actor_cfg.get('strategy', 'fsdp'))
            if strategy == 'megatron':
                engine_cfg = actor_cfg.get('megatron', None)
            else:
                engine_cfg = actor_cfg.get('fsdp_config', None)
            param_offload = bool(engine_cfg.get('param_offload', False)) if engine_cfg is not None else False
            gpu_util = float(self.config.actor_rollout_ref.rollout.get('gpu_memory_utilization', 0.5))
            ckpt_mgr = getattr(self, 'checkpoint_manager', None)
            backend = getattr(ckpt_mgr, 'backend', 'naive')
            # In pinned verl 0.9.1, vLLM's release_kv_cache() calls sleep(level=2) when
            # not lora_adapter (discarding weights). Only SGLang supports true KV-only
            # release without discarding Full-FT weights (and non-naive backend).
            if (ckpt_mgr is not None and not lora_adapter and free_cache and not param_offload
                    and gpu_util <= 0.45 and rollout_name == 'sglang' and backend != 'naive'):
                ckpt_mgr.release_kv_cache_replicas()
                self._akv_kv_only_sleep = True
                if getattr(self, 'curr_step_profile', False):
                    self._stop_rollout_profiling()
                return None
            return super().on_sample_end()

        def on_step_end(self):
            if not _cpp.fast_weight_sync_enabled(self):
                return super().on_step_end()
            from verl.utils.debug import marked_timer
            with marked_timer('update_weights', self.timing_raw, color='red'):
                known_mutated = bool(getattr(self, '_akv_step_known_mutated', False))
                self._akv_step_known_mutated = False
                kv_only = getattr(self, '_akv_kv_only_sleep', False)
                self._akv_kv_only_sleep = False
                prev_lora = getattr(self, '_akv_lora_adapter_mode', False)
                prev_free = getattr(
                    self, '_akv_free_cache_engine',
                    bool(self.config.actor_rollout_ref.rollout.get('free_cache_engine', True)),
                )
                must_sync_sleep2 = (not prev_lora) and prev_free and (not kv_only)
                # Full-FT parameter hashing copies 1.2+ GiB D2H for CPU SHA-256,
                # costing several times more than an ordinary GPU weight broadcast
                # while AdamW momentum still mutates weights on zero-gradient steps.
                # Only hash when in LoRA adapter mode and not known mutated.
                skip_hash = (not prev_lora) or known_mutated or must_sync_sleep2
                digests = self.actor_rollout_wg.akavion_weight_digest(skip_hash)
                if not digests or not all(item[0] for item in digests):
                    raise ValueError('verl_weight_sync_nonfinite')
                hashes = None if skip_hash else [item[1] for item in digests]
                lora_adapter = all(item[2] for item in digests)
                free_cache = any(item[3] for item in digests)
                self._akv_lora_adapter_mode = lora_adapter
                self._akv_free_cache_engine = free_cache
                rollout_name = str(self.config.actor_rollout_ref.rollout.get('name', 'vllm'))
                last = getattr(self, '_akv_last_digests', None)
                if not skip_hash and last is not None and hashes == last:
                    if kv_only:
                        self.checkpoint_manager.resume_kv_cache_replicas()
                        _cpp.record_weight_sync(self, 'stationary_skipped')
                        return None
                    if lora_adapter:
                        if free_cache:
                            if rollout_name == 'sglang':
                                self.checkpoint_manager.resume_kv_cache_replicas()
                            else:
                                self.checkpoint_manager.wake_up_replicas()
                        _cpp.record_weight_sync(self, 'stationary_skipped')
                        return None
                    if not free_cache:
                        _cpp.record_weight_sync(self, 'stationary_skipped')
                        return None
                    # Level-2 sleep discarded weights; must run update_weights.
                self.checkpoint_manager.update_weights(self.global_steps)
                self._akv_last_digests = hashes
                _cpp.record_weight_sync(self, 'executed')

        def _compute_old_log_prob(self, batch, metrics):
            return _cpp.old_log_prob(self, batch, metrics, super()._compute_old_log_prob)

        def _update_actor(self, batch, metrics):
            result = _cpp.update_trainer(self, batch, metrics, super()._update_actor)
            grad_norm = metrics.get('actor/grad_norm', None) if isinstance(metrics, dict) else None
            try:
                gn_val = float(grad_norm) if grad_norm is not None else 0.0
            except (TypeError, ValueError):
                gn_val = 0.0
            self._akv_step_known_mutated = bool(math.isfinite(gn_val) and gn_val > 0.0)
            return result

        def fit(self, *args, **kwargs):
            try:
                result = super().fit(*args, **kwargs)
            except BaseException as error:
                _cpp.release_trainer(self, error)
                raise
            _cpp.release_trainer(self)
            return result

    for cls in (AkavionWorker, AkavionSync):
        cls.__module__ = __name__
        cls.__qualname__ = cls.__name__
        for method_name, method in vars(cls).items():
            if callable(method) and getattr(method, '__module__', None) == __name__:
                # Ray may wrap the class attribute for tracing. Keep the original
                # callable importable through an independent stable name.
                alias = '_' + cls.__name__ + '_' + method_name
                method.__qualname__ = alias
                globals()[alias] = method
        globals()[cls.__name__] = cls
    _REGISTERED = AkavionSync
    return AkavionSync


class Runner:
    def run(self, config):
        return _cpp.run_task_runner(config, register())


# Ray's tracing shim may replace Runner.run on the class. Its captured
# callable keeps this independent importable identity.
_Runner_run = Runner.run
_Runner_run.__qualname__ = '_Runner_run'


def task_runner():
    """Return the importable Ray wrapper passed to the pinned veRL entrypoint."""
    import ray
    return ray.remote(Runner)


def __getattr__(name):
    if name in ('AkavionWorker', 'AkavionSync') or name.startswith(('_AkavionWorker_', '_AkavionSync_')):
        register()
        if name in globals():
            return globals()[name]
    raise AttributeError(name)


def status(trainer):
    """Read terminal/mixed native history without relabeling prior optimized work."""
    return _cpp.runtime_status(trainer)


def forward_backward(data, loss_function, forward_only=False, *, lease_id):
    """Name-picklable trampoline; native lease selects and owns execution."""
    return _cpp.engine_batch(data, loss_function, forward_only, lease_id)


def advantage_facts(tensors):
    """Batch tensor predicates; the native planner interprets their booleans.

    Keep ragged rows ragged to avoid padding-driven memory expansion. Only the
    final boolean matrix moves to the host, avoiding two synchronizing scalar
    reads for every row. Reductions remain exact predicates, not tolerances.
    """
    import torch
    with torch.no_grad():
        facts = torch.stack([
            torch.stack((torch.isfinite(row).all(), row.eq(0).all()))
            for row in tensors])
        return facts.cpu().tolist()


def _check_witness_finiteness(data, witness_batches, participating, *, check_old_log_probs):
    import torch
    with torch.no_grad():
        for _, param in participating:
            if not bool(torch.isfinite(param.detach()).all()):
                raise ValueError('verl_packing_witness')
        if check_old_log_probs and 'old_log_probs' in data.keys():
            old_lp = data['old_log_probs']
            rows_list = old_lp.unbind() if old_lp.is_nested else old_lp
            for batch_rows in witness_batches:
                for row_idx in batch_rows:
                    if not bool(torch.isfinite(rows_list[row_idx]).all()):
                        raise ValueError('verl_packing_witness')
        for field in ('loss_mask', 'response_mask'):
            if field in data.keys():
                tensor = data[field]
                vals = tensor.values() if tensor.is_nested else tensor
                if vals.is_floating_point() and not bool(torch.isfinite(vals).all()):
                    raise ValueError('verl_packing_witness')


def execute_packing(engine, original, data, loss_function, plan, participating, probe,
                    *, elide_witness=False, fused_old_log_probs=True):
    """Execute a native row plan under the original train_batch optimizer boundary.

    The scheduling follows FSDPEngine.forward_backward_batch at the pinned veRL
    revision (Bytedance, Apache-2.0). Forward/loss, synchronization, aggregation,
    optimizer and scheduler implementations remain upstream. Whole-batch loss
    denominators are retained. This packing path supports one DP rank, no scaler
    and no returned per-row model output.
    """
    import torch
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.utils import postprocess_batch_func

    counts = dict(packed_windows=0, unpacked_windows=0, gradient_rows=0,
                  witness_rows=0, elided_witness_rows=0, probe_rows=0,
                  probe_windows=0, zero_filled_gradients=0)
    if participating is not None:
        # Membership is captured by the first ordinary update. Structural
        # parameter replacement requires a new run; do not walk the whole model
        # on every update. Retained objects also preserve native ownership.
        if any(not param.requires_grad for _, param in participating):
            raise ValueError('verl_packing_parameters')
    if not plan['packed']:
        output = original(data, loss_function, forward_only=False)
        if participating is None:
            participating = [(name, param) for name, param in engine.module.named_parameters()
                             if param.requires_grad and param.grad is not None]
            if not participating:
                raise ValueError('verl_packing_participation')
        counts.update(unpacked_windows=1, gradient_rows=len(data))
        return dict(output=output, participating=participating, counters=counts)
    if (engine.get_data_parallel_size() != 1 or getattr(engine, 'scaler', None) is not None
            or tu.get(data, 'return_model_output', False) or participating is None):
        raise ValueError('verl_packing_capability')
    tu.assign_non_tensor(data, sp_size=1)
    device = participating[0][1].device
    tokens = data['loss_mask'].sum().to(device)
    torch.distributed.all_reduce(tokens, op=torch.distributed.ReduceOp.SUM,
                                 group=engine.get_data_parallel_group())
    tu.assign_non_tensor(data, batch_num_tokens=tokens.item(), dp_size=1)

    def selected(rows):
        return tu.index_select_tensor_dict(data, rows)

    def backward(loss):
        loss.backward()

    # Probe before accumulating the update, so only zero gradients are cleared.
    # This is the existing first-eight/every-32 sampled finite-backward policy,
    # with ordinary backward to exercise FSDP's gradient hooks as well.
    if probe:
        rows = plan['witness'][0]
        with engine._gradient_sync_context(is_last_micro_batch=True):
            loss, _ = engine.forward_step(selected(rows), loss_function=loss_function, forward_only=False)
            if not bool(torch.isfinite(loss)) or float(loss.detach()) != 0.0:
                raise ValueError('verl_packing_probe')
            backward(loss)
        if any(param.grad is None or not bool(torch.isfinite(param.grad).all())
               or bool((param.grad != 0).any()) for _, param in participating):
            raise ValueError('verl_packing_probe')
        engine.optimizer_zero_grad()
        counts.update(probe_windows=1, probe_rows=len(rows))

    output = []
    if elide_witness:
        _check_witness_finiteness(data, plan['witness'], participating,
                                  check_old_log_probs=not fused_old_log_probs)
        for rows in plan['witness']:
            output.append({'loss': 0.0, 'metrics': {}})
            counts['witness_rows'] += len(rows)
            counts['elided_witness_rows'] += len(rows)
    else:
        for rows in plan['witness']:
            with torch.no_grad():
                loss, info = engine.forward_step(selected(rows), loss_function=loss_function, forward_only=False)
                if not bool(torch.isfinite(loss)) or float(loss) != 0.0:
                    raise ValueError('verl_packing_witness')
            info.pop('model_output', None)
            output.append(info)
            counts['witness_rows'] += len(rows)
    batches = plan['gradient']
    for index, rows in enumerate(batches):
        with engine._gradient_sync_context(is_last_micro_batch=index+1 == len(batches)), \
                torch.profiler.record_function(f'akavion_packed_micro_batch{index}'):
            loss, info = engine.forward_step(selected(rows), loss_function=loss_function, forward_only=False)
            backward(loss)
        info.pop('model_output', None)
        output.append(info)
        counts['gradient_rows'] += len(rows)
    # Zero gradients keep AdamW momentum/decay behavior on all-zero updates.
    # Only parameters observed to participate in the initial ordinary update
    # may receive a fill; unrelated unused/frozen parameters stay untouched.
    for _, param in participating:
        if param.grad is None:
            param.grad = torch.zeros_like(param)
            counts['zero_filled_gradients'] += 1
    counts['packed_windows'] = 1
    return dict(output=postprocess_batch_func(output, None, data),
                participating=participating, counters=counts)


def execute_megatron_packing(engine, original, data, loss_function, plan, participating, probe,
                             *, elide_witness=False, fused_old_log_probs=True):
    """Execute a native row plan under MegatronEngine's train_batch boundary.

    Preserves exact whole-batch denominators (batch_num_tokens / global_batch_size)
    and TP-rank lockstep across pure-TP (DP=1, PP=1, CP=1) Megatron engines.
    """
    from functools import partial
    import math
    import torch
    from megatron.core import parallel_state as mpu
    from megatron.core.distributed import finalize_model_grads
    from megatron.core.pipeline_parallel import get_forward_backward_func
    from verl.utils import tensordict_utils as tu
    from verl.utils.device import get_device_id
    from verl.utils.megatron.pipeline_parallel import make_batch_generator
    from verl.workers.engine.utils import postprocess_batch_func

    def _tp_all_ok(local_ok: bool) -> bool:
        if not torch.distributed.is_initialized():
            return local_ok
        tp_size = int(mpu.get_tensor_model_parallel_world_size())
        if tp_size <= 1:
            return local_ok
        flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device=get_device_id())
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=mpu.get_tensor_model_parallel_group()
        )
        return bool(int(flag.item()) == 1)

    counts = dict(packed_windows=0, unpacked_windows=0, gradient_rows=0,
                  witness_rows=0, elided_witness_rows=0, probe_rows=0,
                  probe_windows=0, zero_filled_gradients=0)

    def _param_grads(param):
        grads = []
        main_grad = getattr(param, 'main_grad', None)
        if main_grad is not None:
            grads.append(main_grad)
        if param.grad is not None:
            grads.append(param.grad)
        return grads

    if participating is not None:
        if any(not param.requires_grad for _, param in participating):
            raise ValueError('verl_packing_parameters')
    if not plan['packed']:
        output = original(data, loss_function, forward_only=False)
        if participating is None:
            participating = [
                (f'{idx}.{name}', param)
                for idx, chunk in enumerate(engine.module)
                for name, param in chunk.named_parameters()
                if param.requires_grad and _param_grads(param)
            ]
            if not participating:
                raise ValueError('verl_packing_participation')
        counts.update(unpacked_windows=1, gradient_rows=len(data))
        return dict(output=output, participating=participating, counters=counts)
    if (engine.get_data_parallel_size() != 1
            or tu.get(data, 'return_model_output', False)
            or participating is None
            or getattr(getattr(engine, 'tf_config', None), 'calculate_per_token_loss', False)):
        raise ValueError('verl_packing_capability')

    engine._distillation_use_topk_active = tu.get_non_tensor_data(
        data, key='distillation_use_topk', default=False)
    tu.assign_non_tensor(data, sp_size=1)
    loss_mask = data['loss_mask']
    tokens = (loss_mask.values().sum() if loss_mask.is_nested else loss_mask.sum()).to(get_device_id())
    torch.distributed.all_reduce(tokens, op=torch.distributed.ReduceOp.SUM,
                                 group=engine.get_data_parallel_group())
    tu.assign_non_tensor(data, batch_num_tokens=tokens.item(), dp_size=1)

    global_max_seqlen = None
    if (getattr(engine.engine_config, 'pad_bshd_to_minibatch_max', False)
            and not engine.engine_config.use_remove_padding
            and 'input_ids' in data.keys()):
        input_ids_for_max = data['input_ids']
        if input_ids_for_max.is_nested:
            global_max_seqlen = int(input_ids_for_max.offsets().diff().max().item())

    forward_backward_func = get_forward_backward_func()

    def selected(rows):
        return tu.index_select_tensor_dict(data, rows)

    def _run_mcore(mbs, *, forward_only):
        n_mb = len(mbs)
        for mb in mbs:
            tu.assign_non_tensor(mb, num_micro_batch=n_mb, record_r2_routes=False)
            if global_max_seqlen is not None:
                tu.assign_non_tensor(mb, forced_max_seqlen=global_max_seqlen)
        postprocess_mb = partial(
            engine.postprocess_micro_batch_func,
            forward_only=forward_only,
            loss_function=loss_function,
        )
        fwd_step = partial(
            engine.forward_step,
            logits_processor_func=loss_function,
            postprocess_micro_batch_func=postprocess_mb,
        )
        batch_gen = make_batch_generator(mbs, vpp_size=len(engine.module))
        return forward_backward_func(
            forward_step_func=fwd_step,
            data_iterator=batch_gen,
            model=engine.module,
            num_microbatches=n_mb,
            seq_length=1,
            micro_batch_size=1,
            forward_only=forward_only,
        )

    if probe:
        rows = plan['witness'][0]
        probe_out = _run_mcore([selected(rows)], forward_only=False)
        local_probe_ok = (
            bool(probe_out)
            and len(probe_out) == 1
            and math.isfinite(float(probe_out[0]['loss']))
            and float(probe_out[0]['loss']) == 0.0
        )
        if local_probe_ok:
            for _, param in participating:
                grads = _param_grads(param)
                if not grads or any(
                    not bool(torch.isfinite(g).all()) or bool((g != 0).any()) for g in grads
                ):
                    local_probe_ok = False
                    break
        all_probe_ok = _tp_all_ok(local_probe_ok)
        engine.optimizer_zero_grad()
        if not all_probe_ok:
            raise ValueError('verl_packing_probe')
        counts.update(probe_windows=1, probe_rows=len(rows))

    output_lst = []
    if elide_witness:
        local_witness_ok = True
        try:
            _check_witness_finiteness(data, plan['witness'], participating,
                                      check_old_log_probs=not fused_old_log_probs)
        except ValueError:
            local_witness_ok = False
        if not _tp_all_ok(local_witness_ok):
            raise ValueError('verl_packing_witness')
        for rows in plan['witness']:
            output_lst.append({'loss': 0.0, 'metrics': {}})
            counts['witness_rows'] += len(rows)
            counts['elided_witness_rows'] += len(rows)
    else:
        if not plan['witness']:
            raise ValueError('verl_packing_witness')
        witness_mbs = [selected(rows) for rows in plan['witness']]
        with torch.no_grad():
            witness_out = _run_mcore(witness_mbs, forward_only=True)
        if not witness_out or len(witness_out) != len(witness_mbs):
            raise ValueError('verl_packing_witness')
        for info, rows in zip(witness_out, plan['witness']):
            if not math.isfinite(float(info['loss'])) or float(info['loss']) != 0.0:
                raise ValueError('verl_packing_witness')
            info.pop('model_output', None)
            output_lst.append(info)
            counts['witness_rows'] += len(rows)

    batches = plan['gradient']
    if batches:
        grad_mbs = [selected(rows) for rows in batches]
        grad_out = _run_mcore(grad_mbs, forward_only=False)
        if not grad_out or len(grad_out) != len(grad_mbs):
            raise ValueError('verl_packing_report')
        for info, rows in zip(grad_out, batches):
            info.pop('model_output', None)
            output_lst.append(info)
            counts['gradient_rows'] += len(rows)
    else:
        # All-zero window: zero-fill any participating parameter without a DDP
        # main_grad buffer, then finalize Megatron grads on all TP ranks so
        # engine.optimizer_step() sees finalized exact-zero gradients.
        for _, param in participating:
            if getattr(param, 'main_grad', None) is None and param.grad is None:
                param.grad = torch.zeros_like(param)
                counts['zero_filled_gradients'] += 1
        finalize_model_grads(engine.module)

    counts['packed_windows'] = 1
    tu.assign_non_tensor(data, num_micro_batch=len(output_lst))
    return dict(output=postprocess_batch_func(output_lst=output_lst, indices=None, data=data),
                participating=participating, counters=counts)
