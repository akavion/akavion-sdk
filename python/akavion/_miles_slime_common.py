"""Shared admission, schedule planning, and numerical guard helpers for Miles and Slime.

Both Miles (Megatron / FSDP2) and Slime (Megatron) operate on per-sample
``RolloutBatch`` lists indexed by ``DataIterator.micro_batch_indices``, use
Ray actors with SGLang rollout engines, and share the same four V4 E-class
execution toggles: ``rescore_fusion``, ``zero_advantage_row_packing``,
``witness_elision``, and ``fast_weight_sync``.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
from types import CodeType, FunctionType

from akavion_runtime.status import invalid, require, unsupported

from ._files import digest, read

SCHEDULE_TOGGLES = (
    'rescore_fusion',
    'zero_advantage_row_packing',
    'witness_elision',
    'fast_weight_sync',
)
PROBE_FIRST = 8
PROBE_EVERY = 32
ALLOWED_GPU_COUNTS = (1, 2, 4, 8)
_ALLOWED_DENSE_ARCHS = frozenset({
    ('qwen3', ('Qwen3ForCausalLM',)),
    ('qwen2', ('Qwen2ForCausalLM',)),
    ('llama', ('LlamaForCausalLM',)),
})


def verify_module(module, expected_digest, methods=(), *, mismatch_reason, method_reason, function_overrides=None):
    """Check installed bytes and named live function bodies once before training."""
    path = Path(module.__file__).resolve()
    source = read(path, 2 << 20, private=False)
    require(digest(source) == expected_digest, unsupported(mismatch_reason))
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
        require(
            type(fn) is FunctionType
            and fn.__globals__ is vars(module)
            and fn.__qualname__ == name
            and fn.__code__ == expected.get(name),
            unsupported(method_reason),
        )


def load_model_config_bytes(model_path, *, unavailable_reason, unsupported_reason):
    """Load local or offline-cached HuggingFace ``config.json`` bytes."""
    require(isinstance(model_path, str) and bool(model_path.strip()), unsupported(unsupported_reason))
    local_candidate = Path(model_path) / 'config.json'
    if local_candidate.is_file():
        try:
            return read(local_candidate.resolve(), 1 << 20, private=False)
        except OSError:
            raise unsupported(unsupported_reason) from None
    try:
        from transformers.utils.hub import cached_file
        resolved = cached_file(model_path, 'config.json', local_files_only=True)
    except ImportError:
        raise unsupported(unavailable_reason) from None
    except Exception:
        raise unsupported(unsupported_reason) from None
    try:
        return read(Path(resolved).resolve(), 1 << 20, private=False)
    except (TypeError, OSError):
        raise unsupported(unsupported_reason) from None


def admit_dense_model_config(data, *, reason):
    """Admit only deterministic dense causal-LM model configs without MoE or dropout."""
    try:
        parsed = json.loads(data.decode('utf-8'))
    except (UnicodeDecodeError, ValueError):
        raise unsupported(reason) from None
    require(type(parsed) is dict, unsupported(reason))
    archs = parsed.get('architectures')
    require(
        isinstance(archs, list)
        and all(isinstance(a, str) for a in archs)
        and (parsed.get('model_type'), tuple(archs)) in _ALLOWED_DENSE_ARCHS,
        unsupported(reason),
    )
    pending = [parsed]
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(v for v in node if isinstance(v, (dict, list)))
            continue
        require(
            not node.get('auto_map')
            and node.get('num_experts') is None
            and node.get('num_local_experts') is None,
            unsupported(reason),
        )
        for key, value in node.items():
            if isinstance(value, (dict, list)):
                pending.append(value)
            if type(key) is str and ('dropout' in key.lower() or 'jitter' in key.lower()):
                require(type(value) is not bool and value in (None, 0, 0.0), unsupported(reason))


def install_attr(stack: ExitStack, obj, name: str, replacement):
    """Patch ``obj.<name>`` and guarantee restoration on ExitStack exit."""
    had_own = name in vars(obj)
    prev = vars(obj).get(name)
    setattr(obj, name, replacement)

    def restore():
        if vars(obj).get(name) is replacement:
            if had_own:
                setattr(obj, name, prev)
            else:
                delattr(obj, name)

    stack.callback(restore)


def as_bool(value) -> bool:
    return bool(value.item() if hasattr(value, 'item') else value)


def is_zero_storage(tensor) -> bool:
    return hasattr(tensor, 'untyped_storage') and tensor.untyped_storage().size() == 0


def local_tensor(tensor):
    """Return rank-local tensor shard (avoids FSDP2 DTensor collectives)."""
    return tensor.to_local() if hasattr(tensor, 'to_local') else tensor


def iter_megatron_trainable_params(actor):
    """Yield trainable parameter tensors for a Megatron model chunk list."""
    modules = getattr(actor, 'model', None)
    if modules is None:
        return
    if not isinstance(modules, (list, tuple)):
        modules = (modules,)
    for chunk in modules:
        for param in chunk.parameters():
            if getattr(param, 'requires_grad', True):
                yield param


def iter_fsdp_trainable_params(actor):
    """Yield trainable parameter tensors for an FSDP2 actor."""
    model = getattr(actor, 'model', None)
    if model is None:
        return
    for param in model.parameters():
        if getattr(param, 'requires_grad', True):
            yield param


def iter_megatron_offloaded_cpu_buffers(actor):
    """Yield offloaded Megatron DDP CPU parameter buffers."""
    modules = getattr(actor, 'model', None) or ()
    if not isinstance(modules, (list, tuple)):
        modules = (modules,)
    for chunk_idx, chunk in enumerate(modules):
        for group_idx, buf_group in enumerate((
            getattr(chunk, 'buffers', None) or (),
            getattr(chunk, 'expert_parallel_buffers', None) or (),
        )):
            for buf_idx, buf in enumerate(buf_group):
                cpu_data = getattr(buf, 'param_data_cpu', None)
                if cpu_data is None:
                    cpu_data = getattr(getattr(buf, 'param_data', None), 'cpu_data', None)
                if cpu_data is not None:
                    yield chunk_idx, group_idx, buf_idx, cpu_data


def iter_sub_optimizers(optimizer):
    """Yield all underlying optimizer objects (handles Chained/Distributed wrappers)."""
    if optimizer is None:
        return
    seen = set()
    stack = [optimizer]
    while stack:
        opt = stack.pop()
        if opt is None or id(opt) in seen:
            continue
        seen.add(id(opt))
        yield opt
        chained = getattr(opt, 'chained_optimizers', None)
        if chained:
            stack.extend(chained)
        inner = getattr(opt, 'optimizer', None)
        if inner is not None and inner is not opt:
            stack.append(inner)
        subs = getattr(opt, 'sub_optimizers', None)
        if subs:
            stack.extend(subs)


def check_params_finite(params, *, megatron_offloaded_buffers=()):
    """Verify finiteness of all trainable parameters (handling offloaded Megatron DDP)."""
    import torch

    saw_offloaded = False
    checks = []
    for param in params:
        local = local_tensor(param)
        if getattr(local, 'numel', lambda: 1)() == 0:
            continue
        if is_zero_storage(local):
            saw_offloaded = True
            continue
        if hasattr(torch, 'isfinite'):
            checks.append(torch.isfinite(local).all())
        else:
            vals = local.tolist() if hasattr(local, 'tolist') else local
            if not _nested_all_finite(vals):
                return False
    if checks:
        if hasattr(torch, 'stack'):
            first_dev = getattr(checks[0], 'device', None)
            if first_dev is not None and all(getattr(c, 'device', None) == first_dev for c in checks):
                if not bool(torch.stack(checks).all().item()):
                    return False
            elif not all(as_bool(c) for c in checks):
                return False
        elif not all(as_bool(c) for c in checks):
            return False
    if saw_offloaded:
        found_cpu = 0
        for _c, _g, _b, cpu_data in megatron_offloaded_buffers:
            found_cpu += 1
            if not as_bool(torch.isfinite(cpu_data).all()):
                return False
        if found_cpu == 0:
            return False
    return True


def _nested_all_finite(value) -> bool:
    if isinstance(value, (list, tuple)):
        return all(_nested_all_finite(item) for item in value)
    return isinstance(value, (int, float)) and math.isfinite(value)


def check_optimizer_momentum_finite(optimizer) -> bool:
    """Verify AdamW ``exp_avg`` states are finite across all sub-optimizers."""
    import torch

    for opt in iter_sub_optimizers(optimizer):
        state = getattr(opt, 'state', None)
        if not isinstance(state, dict):
            continue
        for entry in state.values():
            if not isinstance(entry, dict):
                continue
            exp_avg = entry.get('exp_avg')
            if exp_avg is None:
                continue
            local = local_tensor(exp_avg)
            if is_zero_storage(local):
                continue
            if hasattr(torch, 'isfinite'):
                if not as_bool(torch.isfinite(local).all()):
                    return False
            elif not _nested_all_finite(local.tolist() if hasattr(local, 'tolist') else local):
                return False
    return True


def check_zero_grads(params) -> bool:
    """Verify every attached trainable parameter gradient is finite and identically zero."""
    import torch

    for param in params:
        grads = []
        main_grad = getattr(param, 'main_grad', None)
        if main_grad is not None:
            grads.append(local_tensor(main_grad))
        grad = getattr(param, 'grad', None)
        if grad is not None:
            grads.append(local_tensor(grad))
        for g in grads:
            if is_zero_storage(g):
                continue
            if hasattr(torch, 'isfinite'):
                if not as_bool(torch.isfinite(g).all()) or as_bool((g != 0).any()):
                    return False
            else:
                vals = g.tolist() if hasattr(g, 'tolist') else g
                if not _nested_all_zero(vals):
                    return False
    return True


def _nested_all_zero(value) -> bool:
    if isinstance(value, (list, tuple)):
        return all(_nested_all_zero(item) for item in value)
    return isinstance(value, (int, float)) and math.isfinite(value) and value == 0


def digest_and_finite(params, *, megatron_offloaded_buffers=()) -> tuple[bool, str]:
    """Return ``(params_finite, sha256_digest)`` of rank-local trainable parameter bytes."""
    import torch

    hasher = hashlib.sha256()
    if hasattr(torch, 'cat') and hasattr(torch, 'uint8'):
        chunk_limit = 32 * 1024 * 1024
        staged_views = []
        staged_bytes = 0
        finite_checks = []
        used_fallback = False
        saw_offloaded = False

        def _flush():
            nonlocal staged_bytes
            if not staged_views:
                return
            combined = torch.cat(staged_views).cpu().numpy().tobytes()
            hasher.update(combined)
            staged_views.clear()
            staged_bytes = 0

        with torch.no_grad() if hasattr(torch, 'no_grad') else ExitStack():
            for param in params:
                local = local_tensor(param).detach()
                if not hasattr(local, 'view') or not hasattr(local, 'contiguous'):
                    used_fallback = True
                    break
                n_elem = int(local.numel()) if hasattr(local, 'numel') else 1
                if n_elem == 0:
                    continue
                if is_zero_storage(local):
                    saw_offloaded = True
                    continue
                finite_checks.append(torch.isfinite(local).all().reshape(1))
                flat_u8 = local.contiguous().view(-1).view(torch.uint8)
                nbytes = int(flat_u8.numel())
                if staged_views and (
                    staged_views[0].device != flat_u8.device or staged_bytes + nbytes > chunk_limit
                ):
                    _flush()
                staged_views.append(flat_u8)
                staged_bytes += nbytes
            if not used_fallback:
                _flush()
                finite = bool(torch.cat([c.cpu() for c in finite_checks]).all()) if finite_checks else True
                if saw_offloaded:
                    found_cpu = 0
                    for c_idx, g_idx, b_idx, cpu_data in megatron_offloaded_buffers:
                        found_cpu += 1
                        if not as_bool(torch.isfinite(cpu_data).all()):
                            finite = False
                        raw = cpu_data.contiguous().view(-1).view(torch.uint8).numpy().tobytes()
                        hasher.update(f'offload:{c_idx}:{g_idx}:{b_idx}:'.encode())
                        hasher.update(raw)
                    if found_cpu == 0:
                        finite = False
                return finite, hasher.hexdigest()

    finite = True
    saw_offloaded = False
    hasher = hashlib.sha256()
    for param in params:
        local = local_tensor(param)
        if hasattr(local, 'detach'):
            local = local.detach()
        if is_zero_storage(local):
            saw_offloaded = True
            continue
        if hasattr(torch, 'isfinite') and hasattr(local, 'all'):
            if not as_bool(torch.isfinite(local).all()):
                finite = False
        else:
            vals = local.tolist() if hasattr(local, 'tolist') else local
            if not _nested_all_finite(vals):
                finite = False
        cpu_local = local.contiguous().cpu() if hasattr(local, 'contiguous') else local
        if hasattr(cpu_local, 'view') and hasattr(torch, 'uint8'):
            raw = cpu_local.view(torch.uint8).numpy().tobytes()
        elif hasattr(cpu_local, 'tobytes'):
            raw = cpu_local.tobytes()
        else:
            raw = repr(cpu_local.tolist() if hasattr(cpu_local, 'tolist') else cpu_local).encode('utf-8')
        hasher.update(raw)
    if saw_offloaded:
        found_cpu = 0
        for c_idx, g_idx, b_idx, cpu_data in megatron_offloaded_buffers:
            found_cpu += 1
            if not as_bool(torch.isfinite(cpu_data).all()):
                finite = False
            raw = (
                cpu_data.view(torch.uint8).numpy().tobytes()
                if hasattr(cpu_data, 'view') and hasattr(torch, 'uint8')
                else repr(cpu_data.tolist()).encode('utf-8')
            )
            hasher.update(f'offload:{c_idx}:{g_idx}:{b_idx}:'.encode())
            hasher.update(raw)
        if found_cpu == 0:
            finite = False
    return finite, hasher.hexdigest()


def sample_is_zero_advantage(advantages, loss_masks, *, invalid_reason: str) -> list[bool]:
    """Validate finiteness and classify each per-sample advantage as identically zero."""
    require(
        isinstance(advantages, (list, tuple))
        and isinstance(loss_masks, (list, tuple))
        and len(advantages) == len(loss_masks)
        and len(advantages) > 0,
        invalid(invalid_reason),
    )
    import torch

    result: list[bool] = []
    for adv, mask in zip(advantages, loss_masks, strict=True):
        if hasattr(torch, 'isfinite') and hasattr(adv, 'numel') and hasattr(mask, 'numel'):
            require(as_bool(torch.isfinite(adv).all()), invalid(invalid_reason))
            require(as_bool(torch.isfinite(mask).all()), invalid(invalid_reason))
            require(adv.shape == mask.shape, invalid(invalid_reason))
            if adv.numel() == 0:
                result.append(True)
            else:
                result.append(as_bool(((adv == 0) | (mask == 0)).all()))
        else:
            adv_list = adv.tolist() if hasattr(adv, 'tolist') else list(adv)
            mask_list = mask.tolist() if hasattr(mask, 'tolist') else list(mask)
            require(len(adv_list) == len(mask_list), invalid(invalid_reason))
            all_zero = True
            for a, m in zip(adv_list, mask_list, strict=True):
                require(
                    isinstance(a, (int, float)) and math.isfinite(a)
                    and isinstance(m, (int, float)) and math.isfinite(m),
                    invalid(invalid_reason),
                )
                if m != 0 and a != 0:
                    all_zero = False
            result.append(all_zero)
    return result


def plan_packed_microbatches(
    is_zero: list[bool],
    orig_microbatches: list[list[int]],
    *,
    lengths: list[int] | None = None,
    max_tokens: int | None = None,
    micro_batch_size: int | None = None,
) -> tuple[list[list[int]], list[int], list[int]]:
    """Pack nonzero-advantage samples into minimal microbatches preserving sample order."""
    ordered_indices = [idx for mb in orig_microbatches for idx in mb]
    active_indices = [idx for idx in ordered_indices if not is_zero[idx]]
    zero_indices = [idx for idx in ordered_indices if is_zero[idx]]
    if not active_indices:
        return [], zero_indices, active_indices

    if max_tokens is not None and lengths is not None and max_tokens > 0:
        packed: list[list[int]] = []
        current: list[int] = []
        current_tokens = 0
        for idx in active_indices:
            seq_len = int(lengths[idx])
            if current and current_tokens + seq_len > max_tokens:
                packed.append(current)
                current = [idx]
                current_tokens = seq_len
            else:
                current.append(idx)
                current_tokens += seq_len
        if current:
            packed.append(current)
        return packed, zero_indices, active_indices

    cap = micro_batch_size if (isinstance(micro_batch_size, int) and micro_batch_size > 0) else max(
        (len(mb) for mb in orig_microbatches), default=1
    )
    packed = [active_indices[i : i + cap] for i in range(0, len(active_indices), cap)]
    return packed, zero_indices, active_indices


def plan_unpacked_microbatches(
    is_zero: list[bool],
    orig_microbatches: list[list[int]],
) -> tuple[list[list[int]], list[int], list[int]]:
    """Retain mixed microbatches unchanged; isolate all-zero microbatches for elision."""
    kept_mbs: list[list[int]] = []
    zero_indices: list[int] = []
    active_indices: list[int] = []
    for mb in orig_microbatches:
        if all(is_zero[idx] for idx in mb):
            zero_indices.extend(mb)
        else:
            kept_mbs.append(list(mb))
            active_indices.extend(mb)
    return kept_mbs, zero_indices, active_indices


def align_microbatch_counts_dp(
    local_mbs: list[list[int]],
    fallback_zero_indices: list[int],
    dp_group=None,
    *,
    synthetic_zero_index: int | None = None,
) -> tuple[list[list[int]], bool, int]:
    """Synchronize microbatch count across DP ranks so collectives never deadlock.

    Returns ``(aligned_mbs, all_zero_step, dp_padded_mbs)``.
    If every DP rank has 0 active microbatches, ``all_zero_step`` is True and
    ``aligned_mbs`` is empty. Otherwise, ranks with fewer microbatches than the
    DP maximum pad strictly with a zero-advantage sample index (never an active
    sample, which would duplicate its gradient). Fails closed on collective error.
    """
    local_count = len(local_mbs)
    max_count = local_count
    try:
        import torch
        import torch.distributed as dist
    except ImportError:
        torch = dist = None

    if dist is not None and dist.is_available() and dist.is_initialized():
        try:
            group_size = dist.get_world_size(dp_group) if dp_group is not None else dist.get_world_size()
            if group_size > 1:
                device = torch.cuda.current_device() if torch.cuda.is_available() else torch.device('cpu')
                t = torch.tensor([local_count], dtype=torch.int64, device=device)
                dist.all_reduce(t, op=dist.ReduceOp.MAX, group=dp_group)
                max_count = int(t.item())
        except Exception:
            raise invalid('dp_alignment_failed') from None

    if max_count == 0:
        return [], True, 0

    aligned = [list(mb) for mb in local_mbs]
    padded = 0
    if len(aligned) < max_count:
        pad_source = (
            fallback_zero_indices[0]
            if fallback_zero_indices
            else synthetic_zero_index
        )
        require(pad_source is not None, invalid('dp_padding_zero_sample_missing'))
        while len(aligned) < max_count:
            aligned.append([pad_source])
            padded += 1
    return aligned, False, padded


def should_run_probe(windows_with_zero_rows: int) -> bool:
    return windows_with_zero_rows > 0 and (
        windows_with_zero_rows <= PROBE_FIRST or windows_with_zero_rows % PROBE_EVERY == 0
    )


def worker_gpu_descriptor():
    """Return physical ``(gpu_uuid, name, total_memory)`` on the current CUDA worker."""
    try:
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
            return None
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        gpu_uuid = str(getattr(props, 'uuid', '') or '').strip()
        if not gpu_uuid:
            return None
        return (gpu_uuid, str(props.name), int(props.total_memory))
    except Exception:
        return None


def empty_counters() -> dict:
    return {
        'policy_steps': 0,
        'rescore_forwards_elided': 0,
        'rescore_forwards_already_absent': 0,
        'gradient_rows': 0,
        'dp_padded_microbatches': 0,
        'witness_rows': 0,
        'witness_forwards': 0,
        'elided_witness_rows': 0,
        'witness_metrics_surrogate': False,
        'all_zero_windows': 0,
        'probe_windows': 0,
        'probe_rows': 0,
        'probe_failures': 0,
        'sync_calls': 0,
        'initial_syncs_elided': 0,
        'stationary_sync_skips': 0,
        'mutated_syncs': 0,
    }


def merge_worker_counters(worker_counters_list: list[dict], *, sync_counters: dict | None = None) -> dict:
    """Aggregate per-worker schedule counters cleanly into one run-level summary."""
    merged = empty_counters()
    if not worker_counters_list:
        if sync_counters:
            for k in ('sync_calls', 'initial_syncs_elided', 'stationary_sync_skips', 'mutated_syncs'):
                merged[k] = int(sync_counters.get(k, 0))
        return merged

    # Step-level counts agree across ranks; take rank-0 (or max) and sum row-level counts across DP.
    step_keys = (
        'policy_steps',
        'rescore_forwards_elided',
        'rescore_forwards_already_absent',
        'witness_forwards',
        'all_zero_windows',
        'probe_windows',
        'probe_failures',
    )
    row_keys = (
        'gradient_rows',
        'dp_padded_microbatches',
        'witness_rows',
        'elided_witness_rows',
        'probe_rows',
    )
    for k in step_keys:
        merged[k] = max(int(c.get(k, 0)) for c in worker_counters_list)
    for k in row_keys:
        merged[k] = sum(int(c.get(k, 0)) for c in worker_counters_list)
    merged['witness_metrics_surrogate'] = any(bool(c.get('witness_metrics_surrogate', False)) for c in worker_counters_list)
    if sync_counters:
        for k in ('sync_calls', 'initial_syncs_elided', 'stationary_sync_skips', 'mutated_syncs'):
            merged[k] = int(sync_counters.get(k, 0))
    return merged


def validate_schedule_completion(
    counts: dict,
    completed_steps: int,
    plan: dict,
    *,
    unused_reason: str,
    probe_reason: str,
) -> None:
    """Verify configured schedule hooks executed faithfully across all completed steps."""
    require(
        type(completed_steps) is int and completed_steps > 0 and isinstance(counts, dict),
        invalid(unused_reason),
    )
    rf = bool(plan.get('rescore_fusion'))
    rp = bool(plan.get('zero_advantage_row_packing'))
    we = bool(plan.get('witness_elision'))
    fws = bool(plan.get('fast_weight_sync'))

    if rf:
        require(
            counts.get('rescore_forwards_elided', 0) + counts.get('rescore_forwards_already_absent', 0)
            == completed_steps,
            invalid(unused_reason),
        )
    if rp or we:
        require(counts.get('policy_steps', 0) == completed_steps, invalid(unused_reason))
        require(counts.get('probe_failures', 0) == 0, invalid(probe_reason))
        if counts.get('witness_rows', 0) > 0:
            require(counts.get('probe_windows', 0) > 0, invalid(unused_reason))
            if we:
                require(
                    counts.get('elided_witness_rows', 0) == counts.get('witness_rows', 0)
                    and counts.get('witness_forwards', 0) == 0,
                    invalid(unused_reason),
                )
            else:
                require(
                    counts.get('elided_witness_rows', 0) == 0
                    and counts.get('witness_forwards', 0) > 0,
                    invalid(unused_reason),
                )
    if fws:
        sync_calls = counts.get('sync_calls', 0)
        require(
            sync_calls >= completed_steps
            and counts.get('initial_syncs_elided', 0)
            + counts.get('stationary_sync_skips', 0)
            + counts.get('mutated_syncs', 0)
            == sync_calls,
            invalid(unused_reason),
        )


def encode_worker_env(plan: dict, artifact_sha256: str, *, env_prefix: str) -> dict[str, str]:
    """Encode immutable schedule plan and native artifact digest for worker env vars."""
    payload = {
        'composition': plan['composition'],
        **{k: bool(plan.get(k)) for k in SCHEDULE_TOGGLES},
    }
    return {
        f'{env_prefix}_PLAN': json.dumps(payload, sort_keys=True, separators=(',', ':')),
        f'{env_prefix}_ARTIFACT_SHA256': str(artifact_sha256),
    }


def decode_worker_env(*, env_prefix: str, reason: str) -> tuple[dict, str]:
    """Decode and validate worker schedule plan and expected native artifact digest."""
    raw_plan = os.environ.get(f'{env_prefix}_PLAN')
    expected_sha = os.environ.get(f'{env_prefix}_ARTIFACT_SHA256')
    require(isinstance(raw_plan, str) and len(raw_plan) <= 1024 and isinstance(expected_sha, str) and len(expected_sha) == 64,
            unsupported(reason))
    try:
        parsed = json.loads(raw_plan)
    except ValueError:
        raise unsupported(reason) from None
    require(
        isinstance(parsed, dict)
        and parsed.get('composition') in ('baseline', 'composed_exact', 'configured_schedule')
        and all(type(parsed.get(k)) is bool for k in SCHEDULE_TOGGLES),
        unsupported(reason),
    )
    return parsed, expected_sha
