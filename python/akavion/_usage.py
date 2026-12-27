"""Shared hosted access verification and optional GPU-only metering.

Applies across TRL, veRL (FSDP/Megatron), SkyRL (FSDP/Megatron), and future adapters:
1. Hosted entry points verify access with a bounded timeout before installing hooks;
   failed verification warns and executes the original training function. Local
   strategies, including the default exact schedule, do not require authentication.
2. GPU-hours-only export filtering: keeps only minimum lifecycle start/close attribution
   and GPU accounting categories (`accounting`, `lifecycle`), disabling `progress`,
   `heartbeat`, `metrics`, and `evals` exports.
3. Deduplicated physical GPU attribution across single-GPU and distributed runs.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from akavion_runtime.status import Refusal
from ._files import decoded
from ._telemetry import consent
from ._transport import Client, TransportError, endpoint_origin, uuid4

GPU_USAGE_CATEGORIES = frozenset({'accounting', 'lifecycle'})
STARTUP_VERIFY_SECONDS = 5.0
_ANSI_RED = '\033[31m'
_ANSI_RESET = '\033[0m'
_RANK_ENV_VARS = ('RANK', 'PMI_RANK', 'OMPI_COMM_WORLD_RANK', 'MV2_COMM_WORLD_RANK')


def is_non_coordinator_rank() -> bool:
    """Return True when executing in a non-zero multi-process worker rank."""
    for name in _RANK_ENV_VARS:
        raw = os.environ.get(name)
        if raw is None or raw == '':
            continue
        try:
            if int(raw) != 0:
                return True
        except ValueError:
            return True
    return False


def gpu_usage_consent(path=None) -> frozenset[str]:
    """Filter explicit consent to GPU accounting + minimum lifecycle attribution only."""
    from ._telemetry_config import dashboard_configured
    if not dashboard_configured():
        return frozenset()
    raw = consent(path)
    if {'accounting', 'lifecycle'} <= raw:
        return GPU_USAGE_CATEGORIES
    if raw and not is_non_coordinator_rank():
        try:
            print(
                'akavion: telemetry disabled (consent file requires "accounting" and "lifecycle" categories)',
                file=sys.stderr,
                flush=True,
            )
        except OSError:
            pass
    return frozenset()


def format_red_warning(reason: str) -> str:
    return (
        f'{_ANSI_RED}akavion: warning: startup access verification failed ({reason}); '
        f'executing original training function with Akavion optimizations disabled.{_ANSI_RESET}'
    )


def emit_startup_fallback_warning(reason: str) -> None:
    if is_non_coordinator_rank():
        return
    try:
        print(format_red_warning(reason), file=sys.stderr, flush=True)
    except OSError:
        pass


def _diagnose_environment_config() -> str | None:
    from ._credentials import CredentialError, connection_environment
    try:
        environment = connection_environment()
    except CredentialError:
        return 'credential_profile_invalid'
    missing = [
        name
        for name in ('AKAVION_ENDPOINT', 'AKAVION_ORG_ID', 'AKAVION_TOKEN_FILE')
        if not environment.get(name)
    ]
    if missing:
        return 'missing_credentials:' + ','.join(missing)
    dev_loopback = os.environ.get('AKAVION_DEV_LOOPBACK') == '1'
    try:
        endpoint_origin(environment['AKAVION_ENDPOINT'], dev_loopback)
    except TransportError:
        return 'endpoint_invalid'
    try:
        uuid4(environment['AKAVION_ORG_ID'])
    except ValueError:
        return 'org_id_invalid'
    return None


def _classify_transport_error(err: TransportError) -> str:
    if err.code == 'token_file_invalid':
        return 'token_file_invalid'
    if err.status == 401:
        return 'api_key_rejected_http_401'
    if err.status == 403:
        return 'organization_access_denied_http_403'
    if err.code == 'request_deadline':
        return 'verification_timeout'
    if err.code in ('telemetry_transport_failure', 'authorization_unavailable'):
        return 'backend_unreachable'
    if err.status is not None:
        return f'{err.code}_http_{err.status}'
    return str(err.code or 'verification_failed')


def verify_startup_access(*, timeout_s: float = STARTUP_VERIFY_SECONDS) -> tuple[bool, Client | None, str | None]:
    """Verify API key with the platform using a bounded timeout before trainer modification.

    On any failure, prints one ANSI red warning with the specific reason and returns
    `(False, None, reason)` so callers invoke the unmodified training function.
    """
    env_problem = _diagnose_environment_config()
    if env_problem is not None:
        emit_startup_fallback_warning(env_problem)
        return False, None, env_problem
    try:
        client = Client.environment()
        client.verify_access(timeout_s=timeout_s)
        return True, client, None
    except TransportError as err:
        reason = _classify_transport_error(err)
    except Exception:
        reason = 'verification_failed'
    emit_startup_fallback_warning(reason)
    return False, None, reason


def deduplicate_gpu_descriptors(
    descriptors,
    *,
    max_gpus: int | None = None,
) -> list[tuple[str, str, int]]:
    """Deduplicate `(uuid, model_name, total_memory_bytes)` strictly by physical GPU UUID."""
    seen: set[str] = set()
    unique: list[tuple[str, str, int]] = []
    limit = 4096 if max_gpus is None else max(0, min(4096, int(max_gpus)))
    if limit == 0:
        return unique
    for item in descriptors or ():
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            continue
        raw_uuid, raw_name, raw_mem = item
        gpu_uuid = str(raw_uuid or '').strip()
        model_name = str(raw_name or '').strip() or 'other'
        try:
            mem_bytes = int(raw_mem)
        except (TypeError, ValueError):
            continue
        if not gpu_uuid or mem_bytes <= 0 or gpu_uuid in seen:
            continue
        seen.add(gpu_uuid)
        unique.append((gpu_uuid, model_name, mem_bytes))
        if len(unique) >= limit:
            break
    return unique


def descriptors_from_torch_devices(devices=None, *, max_gpus: int = 1) -> list[tuple[str, str, int]]:
    """Collect physical GPU descriptors from local `torch.cuda` without duplicating UUIDs."""
    try:
        import torch
    except ImportError:
        return []
    try:
        if not torch.cuda.is_available():
            return []
        count = int(torch.cuda.device_count())
        if count <= 0:
            return []
        raw: list[tuple[str, str, int]] = []
        if devices is not None:
            targets = list(devices)
        else:
            targets = [torch.device('cuda', idx) for idx in range(min(count, max(1, int(max_gpus))))]
        for dev in targets:
            device = dev if isinstance(dev, torch.device) else torch.device(dev)
            if device.type != 'cuda':
                continue
            props = torch.cuda.get_device_properties(device)
            gpu_uuid = str(getattr(props, 'uuid', '') or '').strip()
            if gpu_uuid:
                raw.append((gpu_uuid, str(props.name), int(props.total_memory)))
        return deduplicate_gpu_descriptors(raw, max_gpus=max_gpus)
    except Exception:
        return []


def descriptors_from_nvidia_smi(*, max_gpus: int = 1) -> list[tuple[str, str, int]]:
    """Fallback physical GPU probe respecting CUDA_VISIBLE_DEVICES when local torch sees 0 GPUs."""
    visible_env = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible_env is not None and visible_env.strip() in ('', '-1', 'NoDevFiles'):
        return []
    try:
        proc = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,uuid,name,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout:
        return []
    rows_by_index: dict[int, tuple[str, str, int]] = {}
    rows_by_uuid: dict[str, tuple[str, str, int]] = {}
    ordered: list[tuple[str, str, int]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) != 4:
            continue
        try:
            idx = int(parts[0])
            mem_mib = float(parts[3])
        except ValueError:
            continue
        gpu_uuid, name = parts[1], parts[2]
        if not gpu_uuid or mem_mib <= 0:
            continue
        desc = (gpu_uuid, name, int(mem_mib * (1 << 20)))
        rows_by_index[idx] = desc
        rows_by_uuid[gpu_uuid] = desc
        ordered.append(desc)
    if visible_env:
        selected: list[tuple[str, str, int]] = []
        for token in (t.strip() for t in visible_env.split(',') if t.strip()):
            if token in rows_by_uuid:
                selected.append(rows_by_uuid[token])
            else:
                try:
                    idx = int(token)
                except ValueError:
                    continue
                if idx in rows_by_index:
                    selected.append(rows_by_index[idx])
        return deduplicate_gpu_descriptors(selected, max_gpus=max_gpus)
    return deduplicate_gpu_descriptors(ordered, max_gpus=max_gpus)


def discover_gpus(*, world_size: int = 1, devices=None, descriptors=None) -> list[tuple[str, str, int]]:
    """Discover and deduplicate physical GPUs for single-process or distributed runs."""
    if type(world_size) is not int or world_size < 1:
        return []
    if descriptors:
        found = deduplicate_gpu_descriptors(descriptors, max_gpus=world_size)
        if found:
            return found
    found = descriptors_from_torch_devices(devices, max_gpus=world_size)
    if found:
        return found
    return descriptors_from_nvidia_smi(max_gpus=world_size)
