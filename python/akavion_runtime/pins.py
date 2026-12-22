"""Installed-stack identity: package versions and the pinned TRL source files.

Verification reads package metadata and hashes source files; it imports none
of the heavy packages, so `check` stays cheap and side-effect free. A
mismatch is UNSUPPORTED: the runtime's guards were validated against this
exact source, so a different TRL or transformers is a different backend.
"""
import hashlib
import importlib.metadata
import importlib.util
from pathlib import Path
import sys

from .plan import SUPPORTED_STACK
from .status import require, unsupported

PYTHON = (3, 12)
PACKAGES = {
    'transformers': SUPPORTED_STACK['transformers_version'],
    'torch': SUPPORTED_STACK['torch_version'],
    'peft': SUPPORTED_STACK['peft_version'],
    'accelerate': SUPPORTED_STACK['accelerate_version'],
}
VLLM_VERSION = '0.23.0'
# sha256 of the files in the TRL def29c3 archive (archive sha256 7aafbf75…761b); the same values the
# outcome-efficiency recipe binds. grpo_trainer.py is where add_fused_lm_head is applied unconditionally,
# and where compute_loss / _compute_loss / training_step have the shape the elision guard relies on.
TRL_SOURCES = {
    'trainer/grpo_trainer.py': 'fac1644ff1fc326fcf7f4d6d912ea6e7109ff518a8fdd758cf3c3079e2103eba',
    'trainer/grpo_config.py': '22ac8001c808987b2e4c6ee93fa0a66b2a2c267d9671dad84f4d27a0daa2d692',
    'trainer/utils.py': 'ceef7b8d4aa21ee1bd5f2e334959343d68c30c0fca89157060260ce14bc58b2c',
}
TRL_VLLM_SOURCES = {
    'generation/vllm_generation.py': '5513f65712852cd0f9ca15fc2478dba780885639f39ff73c8f278a941006f9a2',
}


def installed_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def public_version(version):
    """`2.11.0+cu130` -> `2.11.0`: CUDA wheels carry a local tag; the release is what is pinned."""
    return version.split('+', 1)[0] if version else version


def trl_root():
    spec = importlib.util.find_spec('trl')
    require(spec is not None and spec.submodule_search_locations, unsupported('env_trl_missing'))
    return Path(list(spec.submodule_search_locations)[0])


def verify_environment(use_vllm):
    """Return the observed identity, or raise UNSUPPORTED naming the first mismatch."""
    require(sys.version_info[:2] == PYTHON,
            unsupported('env_python_mismatch', f'{sys.version_info[0]}.{sys.version_info[1]} (pinned 3.12)'))
    observed = {'python': '.'.join(map(str, sys.version_info[:3])), 'packages': {}, 'trl_sources': {}}
    for name, pin in PACKAGES.items():
        version = installed_version(name)
        require(version is not None, unsupported('env_package_missing', name))
        require(public_version(version) == pin, unsupported('env_package_mismatch', f'{name}={version} (pinned {pin})'))
        observed['packages'][name] = version
    if use_vllm:
        version = installed_version('vllm')
        require(version is not None, unsupported('env_package_missing', 'vllm (use_vllm = true)'))
        require(public_version(version) == VLLM_VERSION,
                unsupported('env_package_mismatch', f'vllm={version} (pinned {VLLM_VERSION})'))
        observed['packages']['vllm'] = version
    root = trl_root()
    for relative, pin in dict(TRL_SOURCES, **(TRL_VLLM_SOURCES if use_vllm else {})).items():
        path = root / relative
        require(path.is_file(), unsupported('env_trl_source_missing', relative))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest == pin, unsupported('env_trl_source_mismatch', f'{relative} sha256 {digest}'))
        observed['trl_sources'][relative] = digest
    observed['trl_commit'] = SUPPORTED_STACK['trl_commit']
    return observed
