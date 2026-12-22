"""Thin owned-fact bridge to the required installed native extension.

Local disk/build integrity is not authentication of loaded memory or attestation.
Source PYTHONPATH shadowing refuses: install this checkout's wheel to test it.
"""
import importlib
import importlib.machinery
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import sys
import sysconfig
from .status import invalid, require
from .replay_io import bounded_json, read_bytes, sha

_CPP_MODULE = None


def _cpp_package(path):
    """Check the wheel's C++ artifact receipt before any extension import.

    This catches mixed/old installations; a writable local owner is trusted.
    The runtime's normal source/binding guards still check productive use.
    """
    import hashlib
    receipt=path.parent/'cpp-build.json'
    try:
        fd=os.open(receipt,os.O_RDONLY|os.O_NOFOLLOW)
        with os.fdopen(fd,'rb') as stream:
            info=os.fstat(stream.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_size<=4096,invalid('cpp_native_required'))
            value=bounded_json(stream.read(4097),4096)
        require(type(value) is dict and set(value)=={'schema','implementation','module','sha256','wheel_tag'}
                and value['schema']=='akavion.cpp-build.v1' and value['implementation']=='cpp23'
                and value['module']==path.name and value['wheel_tag'] in
                    ('cp312-cp312-linux_x86_64','cp312-cp312-manylinux_2_39_x86_64'),
                invalid('cpp_native_required'))
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
        with os.fdopen(fd,'rb') as stream:
            info=os.fstat(stream.fileno())
            require(stat.S_ISREG(info.st_mode) and 0<info.st_size<=128<<20,invalid('cpp_native_required'))
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        require(digest==value['sha256'],invalid('cpp_native_required'))
    except (OSError,ValueError,TypeError):
        raise invalid('cpp_native_required') from None


def module():
    global _CPP_MODULE
    require(sys.implementation.name == 'cpython' and sys.version_info >= (3, 11)
            and not sysconfig.get_config_var('Py_GIL_DISABLED'), invalid('native_interpreter_unsupported'))
    try:
        import _xxsubinterpreters as interpreters
    except ImportError:
        try:
            import _interpreters as interpreters
        except ImportError:
            raise invalid('native_interpreter_unsupported') from None
    require(interpreters.get_current() == interpreters.get_main(), invalid('native_interpreter_unsupported'))
    if _CPP_MODULE is not None:
        require(sys.modules.get('akavion_runtime._native') is _CPP_MODULE,invalid('native_module_wrong_package'))
        return _CPP_MODULE
    spec=importlib.util.find_spec('akavion_runtime._native')
    require(spec is not None and spec.origin is not None,invalid('cpp_native_required'))
    path=Path(spec.origin).resolve()
    require(path.parent==Path(__file__).resolve().parent
            and any(str(path).endswith(s) for s in importlib.machinery.EXTENSION_SUFFIXES),invalid('native_module_wrong_package'))
    _cpp_package(path)
    try:
        result = importlib.import_module('akavion_runtime._native')
    except (ImportError, OSError):
        raise invalid('native_module_missing_or_corrupt') from None
    path = Path(result.__file__).resolve()
    require(path.parent == Path(__file__).resolve().parent
            and any(str(path).endswith(s) for s in importlib.machinery.EXTENSION_SUFFIXES), invalid('native_module_wrong_package'))
    require(callable(getattr(result,'implementation',None)) and result.implementation()=='cpp23',invalid('cpp_native_required'))
    _CPP_MODULE=result
    return result


def with_caller_identity(function, code, owner):
    """Capture a direct Python caller for a compiled callback without frame guessing.

    Cython callbacks have no Python execution frame. This minimal trampoline
    retains the original exact code/self ownership test at the call boundary.
    """
    def call(*args, **kwargs):
        frame = sys._getframe(1)
        owned = frame.f_code is code and frame.f_locals.get('self') is owner
        del frame
        return function(owned, *args, **kwargs)
    return call


def source_files():
    """Verify exact installed glue and derived extensions against the core anchor.

    Logical .py keys remain stable for protocol consumers. In a compiled wheel
    their values identify the delivered extensions, never an empty source set.
    """
    import hashlib
    import re
    root = Path(__file__).resolve().parent.parent
    for package in ('akavion', 'akavion_runtime'):
        loaded = importlib.import_module(package)
        origin = getattr(loaded, '__file__', None)
        require(isinstance(origin, str) and Path(origin).resolve() == root/package/'__init__.py',
                invalid('runtime_source_changed'))
        package_paths = tuple(getattr(loaded, '__path__', ()))
        require(len(package_paths) == 1 and isinstance(package_paths[0], str)
                and Path(package_paths[0]).resolve() == root/package,
                invalid('runtime_source_changed'))
    manifest = dict(entry.rsplit(':', 1) for entry in module().source_manifest().split(','))
    def checked(name, expected, limit=128 << 20):
        path = root/name
        require(not path.is_symlink(), invalid('runtime_source_changed'))
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, 'rb') as stream:
                info = os.fstat(stream.fileno())
                require(stat.S_ISREG(info.st_mode) and info.st_size <= limit,
                        invalid('runtime_source_changed'))
                raw = stream.read(limit + 1)
            require(len(raw) <= limit and hashlib.sha256(raw).hexdigest() == expected,
                    invalid('runtime_source_changed'))
            return raw
        except OSError:
            raise invalid('runtime_source_changed') from None
    anchor = 'akavion_runtime/compiled-manifest.json'
    entries = {}; result = {}
    expected_paths = set(manifest)
    loaded_paths = {}
    for name, expected in manifest.items():
        require(name == 'akavion_verl_bridge.py' or
                re.fullmatch(r'(akavion|akavion_runtime)/[A-Za-z0-9_.-]+', name) is not None,
                invalid('runtime_source_changed'))
        raw = checked(name, expected, 1 << 20)
        if name == anchor:
            value = bounded_json(raw, 1 << 20)
            require(type(value) is dict and set(value) == {'schema', 'entries'}
                    and value['schema'] == 'akavion.compiled-bridges.v1'
                    and type(value['entries']) is dict and value['entries'],
                    invalid('runtime_source_changed'))
            entries = value['entries']
        else:
            result[name] = expected
            if name.endswith('.py'):
                module_name = name[:-3].replace('/', '.')
                if module_name.endswith('.__init__'):
                    module_name = module_name[:-9]
                loaded_paths[module_name] = root/name
    for logical, record in entries.items():
        require(type(logical) is str and type(record) is dict
                and set(record) == {'path', 'sha256'}
                and type(record['path']) is str and type(record['sha256']) is str
                and re.fullmatch(r'[0-9a-f]{64}', record['sha256']) is not None,
                invalid('runtime_source_changed'))
        path = record['path']
        package = logical.split('/')[0] if '/' in logical else None
        if package in ('akavion', 'akavion_runtime'):
            require(re.fullmatch(r'(akavion|akavion_runtime)/[A-Za-z0-9_]+\.py', logical) is not None
                    and path.startswith(logical[:-3] + '.') and path.endswith('.so')
                    and '/' not in path[len(package) + 1:] and logical not in manifest,
                    invalid('runtime_source_changed'))
            result[logical] = record['sha256']
        else:
            require(logical in ('akavion_verl_bridge.py', '_akavion_verl_cpp.so', '_akavion_verl_bridge_impl.py')
                    and '/' not in path and path.endswith('.so')
                    and path.startswith(logical.split('.')[0] + '.'),
                    invalid('runtime_source_changed'))
            if logical == 'akavion_verl_bridge.py':
                require(logical not in manifest and not (root/logical).exists(), invalid('runtime_source_changed'))
            if logical == '_akavion_verl_bridge_impl.py':
                require('akavion_verl_bridge.py' in manifest, invalid('runtime_source_changed'))
        require(path not in expected_paths, invalid('runtime_source_changed'))
        checked(path, record['sha256'])
        expected_paths.add(path)
        loaded_paths[logical.rsplit('.', 1)[0].replace('/', '.')] = root/path
    if 'akavion_verl_bridge.py' in manifest:
        require('_akavion_verl_bridge_impl.py' in entries and 'akavion_verl_bridge.py' not in entries,
                invalid('runtime_source_changed'))
        for path in (*root.glob('akavion_verl_bridge*'), *root.glob('_akavion_verl_bridge_impl*')):
            if path.suffix in ('.py', '.so'):
                require(path.name in expected_paths, invalid('runtime_source_changed'))
    for module_name, expected_path in loaded_paths.items():
        loaded = sys.modules.get(module_name)
        if loaded is None and '.' not in module_name:
            spec = importlib.util.find_spec(module_name)
            require(spec is not None and isinstance(spec.origin, str)
                    and Path(spec.origin).resolve() == expected_path,
                    invalid('runtime_source_changed'))
        if loaded is not None:
            origin = getattr(loaded, '__file__', None)
            require(isinstance(origin, str) and Path(origin).resolve() == expected_path,
                    invalid('runtime_source_changed'))
    actual = set()
    for package in ('akavion', 'akavion_runtime'):
        for path in (root/package).iterdir():
            if path.suffix in ('.py', '.so') or path.name == 'compiled-manifest.json':
                if path.name != '_native.so':
                    actual.add(package + '/' + path.name)
    require(actual == {name for name in expected_paths if '/' in name}, invalid('runtime_source_changed'))
    return result


def binding():
    m = module()
    return dict(artifact_sha256=sha(Path(m.__file__).read_bytes()), build_identity=m.identity(), abi='abi3-py311')


def checked_profile(prof):
    from . import __version__
    require(prof['runtime_version'] == __version__, invalid('profile_binding_mismatch'))
    require(binding() == prof['record'].get('native'), invalid('native_build_mismatch'))


def decision(operation, **facts):
    try:
        payload = json.dumps(dict(operation=operation, **facts), allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        raise invalid('native_facts_invalid') from None
    result = json.loads(module().decide(payload))
    require(result['ok'], invalid(result.get('reason', 'native_facts_invalid')))
    return result['value']


def fact(value):
    # Extraction preserves dict traversal/order, str(integer-key), bool exclusion,
    # numpy.float32 exclusion, and no traversal into lists. No sanitize() here.
    if isinstance(value, dict):
        return mapping_fact(value)
    if isinstance(value, bool): return dict(kind='bool', value=value)
    if isinstance(value, int):
        try: return dict(kind='int', value=str(value))
        except ValueError: raise invalid('native_facts_invalid') from None
    if isinstance(value, float):
        if math.isnan(value): return dict(kind='nan')
        if math.isinf(value): return dict(kind='positive_infinity' if value > 0 else 'negative_infinity')
        return dict(kind='finite', value=value)
    return dict(kind='other')


def mapping_fact(values):
    # The original root accepts any .items() mapping; only nested dicts recurse.
    try:
        return dict(kind='mapping', value=[(str(k), fact(v)) for k, v in values.items()])
    except (ValueError, RecursionError):
        raise invalid('native_facts_invalid') from None


def configuration(trainer):
    def text(value):
        return dict(kind='value', value=value) if isinstance(value, str) else dict(kind='other')
    return dict(gradient_accumulation_steps=trainer.args.gradient_accumulation_steps,
        steps_per_generation=trainer.args.steps_per_generation, num_iterations=trainer.num_iterations,
        loss_type=text(trainer.loss_type), mode=text(trainer.vllm_importance_sampling_mode),
        processes=trainer.accelerator.num_processes, use_vllm=bool(trainer.use_vllm),
        correction=bool(trainer.vllm_importance_sampling_correction), training=bool(trainer.model.training))


def admit(o, prof, manifest_bytes, profile_bytes):
    checked_profile(prof)
    manifest = bounded_json(manifest_bytes, 8192)
    session, reason = module().admit(manifest_bytes, o.expect_manifest_sha256,
        read_bytes(o.request, manifest.get('request_sha256'), 128*2**10),
        read_bytes(o.response, manifest.get('response_sha256'), 16*2**10), profile_bytes,
        read_bytes(o.candidate, prof.get('candidate_sha256'), 8192))
    require(session is not None, invalid(reason or 'training_manifest'))
    return session


def live_session(o, prof, public, profile_bytes, contract_bytes):
    checked_profile(prof)
    session, reason = module().live_session(profile_bytes, contract_bytes, public,
        read_bytes(o.candidate, prof.get('candidate_sha256'), 8192), o.strategy)
    require(session is not None, invalid(reason or 'live_contract'))
    return session


def transition(reason):
    require(reason is None, invalid(reason or 'native_state_invalid'))


def finalize(session, success, reason, metadata, path=None):
    record, error = session.finalize(success, reason, json.dumps(metadata, allow_nan=False))
    transition(error)
    if path is not None: transition(session.write_record(str(path), record))
    return json.loads(record)
