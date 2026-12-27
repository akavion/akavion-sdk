"""Pinned build-only Cython translation, driven by the existing CMake toolchain.

Generated C/C++ stays build-only; public custody trampolines remain readable.
Python arithmetic and annotations retain Python semantics; no runtime dependency.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import textwrap

CYTHON_VERSION = '3.3.2'
DIRECTIVES = ('infer_types=False,annotation_typing=False,binding=True,'
              'embedsignature=False,cdivision=False,boundscheck=True,wraparound=True')
# Public API, account management and integrity/serialization contracts only.
READABLE_MODULES = frozenset({
    'akavion/__init__.py', 'akavion/__main__.py',
    'akavion/_auth_cli.py', 'akavion/_control_cli.py', 'akavion/_anonymous_telemetry.py',
    'akavion/_telemetry_config.py', 'akavion/telemetry.py',
    'akavion/_credentials.py', 'akavion/_files.py', 'akavion/_transport.py',
    'akavion_runtime/__init__.py', 'akavion_runtime/__main__.py',
    'akavion_runtime/native.py', 'akavion_runtime/status.py',
    'akavion_runtime/replay_io.py',
    'akavion_verl_bridge.py',
})

VERL_HELPER = '_akavion_verl_bridge_impl.py'


def verl_helper_source(root):
    """Translate the one authoritative Python body into private Cython bindings.

    No duplicate packing/weight-sync implementation is maintained. The public
    dispatcher is an immutable Cython extension type; private C globals retain
    the original helpers independently of mutable module attributes.
    """
    source = (root/'cpp/runtime/verl/akavion_verl_bridge.py').read_text()
    tree = ast.parse(source)
    functions = {n.name:n for n in tree.body if isinstance(n, ast.FunctionDef)}
    register = functions['register']
    weight = next(n for n in register.body if isinstance(n, ast.FunctionDef) and n.name == 'weight_digest')
    sync = next(n for n in register.body if isinstance(n, ast.ClassDef) and n.name == 'AkavionSync')
    methods = {n.name:n for n in sync.body if isinstance(n, ast.FunctionDef)}
    def segment(node):
        return textwrap.dedent('\n'.join(source.splitlines()[node.lineno-1:node.end_lineno]))
    parts = ['import math\nimport _akavion_verl_cpp as _cpp\n'
             'cdef object _CPP = _cpp\ncdef object _IS_LORA\ncdef object _CHECK_WITNESS']
    for name in ('_is_lora_adapter_config', 'advantage_facts', '_check_witness_finiteness',
                 'execute_packing', 'execute_megatron_packing'):
        text = segment(functions[name]).replace('_cpp.', '_CPP.')
        if name != '_is_lora_adapter_config': text = text.replace('_is_lora_adapter_config(', '_IS_LORA(')
        if name != '_check_witness_finiteness': text = text.replace('_check_witness_finiteness(', '_CHECK_WITNESS(')
        parts.append(text)
    parts.append(segment(weight).replace('def weight_digest(', 'def _weight_digest(', 1)
                 .replace('_is_lora_adapter_config(', '_IS_LORA('))
    for name in ('on_init_end', 'on_sample_end', 'on_step_end', '_update_actor'):
        text = segment(methods[name]).replace('def '+name+'(self', 'def _helper_'+name+'(self, upstream', 1)
        # Keep attribute lookup in the authoritative branch, including paths
        # that never need the base callback (for example fast weight sync).
        text = text.replace('super().', 'upstream.')
        parts.append(text.replace('_is_lora_adapter_config(', '_IS_LORA(').replace('_cpp.', '_CPP.'))
    names = ('_weight_digest', 'advantage_facts', 'execute_packing', 'execute_megatron_packing',
             '_helper_on_init_end', '_helper_on_sample_end', '_helper_on_step_end', '_helper__update_actor')
    parts.extend(f'cdef object _BINDING_{i} = {name}' for i,name in enumerate(names))
    parts.extend(['_IS_LORA = _is_lora_adapter_config', '_CHECK_WITNESS = _check_witness_finiteness', '''
cdef class _BridgeDispatch:
    def worker_weight_digest(self, worker, skip_hash=False):
        return _BINDING_0(worker, skip_hash)
    def advantage_facts(self, tensors):
        return _BINDING_1(tensors)
    def execute_packing(self, engine, original, data, loss_function, plan, participating, probe, *, elide_witness=False, fused_old_log_probs=True):
        return _BINDING_2(engine, original, data, loss_function, plan, participating, probe, elide_witness=elide_witness, fused_old_log_probs=fused_old_log_probs)
    def execute_megatron_packing(self, engine, original, data, loss_function, plan, participating, probe, *, elide_witness=False, fused_old_log_probs=True):
        return _BINDING_3(engine, original, data, loss_function, plan, participating, probe, elide_witness=elide_witness, fused_old_log_probs=fused_old_log_probs)
    def on_init_end(self, trainer, upstream):
        return _BINDING_4(trainer, upstream)
    def on_sample_end(self, trainer, upstream):
        return _BINDING_5(trainer, upstream)
    def on_step_end(self, trainer, upstream):
        return _BINDING_6(trainer, upstream)
    def update_actor(self, trainer, upstream, batch, metrics):
        return _BINDING_7(trainer, upstream, batch, metrics)
'''])
    return '\n\n'.join(parts)+'\n'


def render_verl_bridge(root, helper_sha256):
    if len(helper_sha256) != 64 or any(c not in '0123456789abcdef' for c in helper_sha256):
        raise ValueError('invalid_verl_helper_digest')
    template = (root/'cpp/runtime/verl/akavion_verl_bridge_public.py').read_bytes()
    placeholder = b'@AKAVION_VERL_HELPER_SHA256@'
    if template.count(placeholder) != 1: raise ValueError('invalid_verl_bridge_template')
    return template.replace(placeholder, helper_sha256.encode())


def build_bridges(root, out, sources, cython_python, compiler, reserve, configuration):
    """Return logical source -> built extension, including the veRL RPC shim."""
    probe = '''import Cython,hashlib,json,sys
from pathlib import Path
root=Path(Cython.__file__).resolve().parent
files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
       for p in sorted(root.rglob('*')) if p.is_file()
       and '__pycache__' not in p.parts and p.suffix != '.pyc'}
print(json.dumps(dict(version=Cython.__version__,package_files_sha256=files,
    package_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
    python_version=sys.version,python_executable_sha256=hashlib.sha256(
        Path(sys.executable).resolve().read_bytes()).hexdigest()),sort_keys=True))'''
    tool = json.loads(subprocess.run([str(cython_python), '-c', probe], check=True,
                     capture_output=True, text=True).stdout)
    version = tool['version']
    if version != CYTHON_VERSION:
        raise ValueError('compiled_bridges_require_approved_cython_3_3_2')
    generated = out / 'bridges-source'
    generated.mkdir(parents=True, exist_ok=True)
    selected = {name: root / 'python' / name for name in sources if name not in READABLE_MODULES}
    helper = generated/'_akavion_verl_bridge_impl.pyx'
    helper.write_text(verl_helper_source(root))
    selected[VERL_HELPER] = helper
    targets = {}
    # Preserve established logical module identities across an incremental build.
    # A newly admitted module appends a target instead of renumbering all objects.
    known = {}
    for stamp in generated.glob('bridge_*.inputs.json'):
        prior = json.loads(stamp.read_text())
        name = prior.get('inputs', {}).get('module')
        target = stamp.name.removesuffix('.inputs.json')
        if isinstance(name, str) and target.removeprefix('bridge_').isdigit():
            known[name] = target
    next_target = max((int(value.removeprefix('bridge_')) for value in known.values()), default=-1) + 1
    cmake = ['cmake_minimum_required(VERSION 3.31)',
             'project(AkavionCompiledBridges LANGUAGES CXX)',
             'set(CMAKE_CXX_STANDARD 23)', 'set(CMAKE_CXX_STANDARD_REQUIRED ON)',
             'set(CMAKE_CXX_EXTENSIONS OFF)',
             'find_package(Python 3.12 EXACT COMPONENTS Interpreter Development.Module REQUIRED)']
    for logical, source in sorted(selected.items()):
        module = logical[:-3].replace('/', '.')
        target = known.get(module)
        if target is None:
            target = 'bridge_' + str(next_target)
            next_target += 1
        cpp = generated / (target + '.cpp')
        stamp = cpp.with_suffix('.inputs.json')
        fingerprint = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                           module=module, version=version, directives=DIRECTIVES,
                           cython_package_sha256=tool['package_sha256'],
                           cython_python_sha256=tool['python_executable_sha256'],
                           docstrings=False, language_level=3)
        previous = json.loads(stamp.read_text()) if stamp.is_file() else {}
        digest = hashlib.sha256(cpp.read_bytes()).hexdigest() if cpp.is_file() else None
        if previous.get('inputs') != fingerprint or previous.get('generated_sha256') != digest:
            old_bytes = cpp.read_bytes() if cpp.is_file() else None
            old_stat = cpp.stat() if cpp.is_file() else None
            subprocess.run([str(cython_python), '-m', 'cython', '-3', '--cplus', '-D',
                '-X', DIRECTIVES, '--module-name', module, '-o', str(cpp), str(source)],
                check=True, cwd=root)
            if old_stat is not None and cpp.read_bytes() == old_bytes:
                os.utime(cpp, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
            stamp.write_text(json.dumps(dict(inputs=fingerprint,
                generated_sha256=hashlib.sha256(cpp.read_bytes()).hexdigest()), sort_keys=True)+'\n')
        name = module.rsplit('.', 1)[-1]
        cmake.extend([
            f'Python_add_library({target} MODULE WITH_SOABI {cpp.name})',
            f'set_target_properties({target} PROPERTIES OUTPUT_NAME "{name}" PREFIX "" '
            f'LIBRARY_OUTPUT_DIRECTORY "${{CMAKE_BINARY_DIR}}/{target}" '
            f'BUILD_RPATH "{compiler.parent}/../lib" '
            'CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)',
            f'target_compile_definitions({target} PRIVATE CYTHON_CLINE_IN_TRACEBACK=0)',
            f'target_compile_options({target} PRIVATE -Wall -Wextra -Werror -Wconversion '
            '-Wsign-conversion -fstack-protector-strong -ftrivial-auto-var-init=zero '
            f'"-ffile-prefix-map={root}=akavion-source")',
        ])
        targets[logical] = target
    (generated / 'CMakeLists.txt').write_text('\n'.join(cmake) + '\n')
    build = out / 'bridges'
    reserve('cmake', '-S', generated, '-B', build, '-G', 'Ninja',
            '-DCMAKE_CXX_COMPILER=' + str(compiler), '-DCMAKE_BUILD_TYPE=' + configuration,
            '-DPython_EXECUTABLE=' + str(cython_python))
    # Record the headers CMake actually selected for the bridge interpreter.
    # They can differ from the interpreter driving build.py.
    cache = (build/'CMakeCache.txt').read_text().splitlines()
    include_dirs = {line.partition('=')[2] for line in cache
                    if line.startswith(('Python_INCLUDE_DIR:','_Python_INCLUDE_DIR:'))}
    if not include_dirs:
        raise RuntimeError('compiled_bridge_python_headers_unresolved')
    tool['python_include_dirs'] = sorted(include_dirs)
    tool['python_headers_sha256'] = {str(path):hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in sorted(include_dirs) for path in sorted(Path(folder).rglob('*.h'))}
    if not tool['python_headers_sha256']:
        raise RuntimeError('compiled_bridge_python_headers_missing')
    reserve('cmake', '--build', build, '--parallel', '1')
    result = {}
    for logical, target in targets.items():
        matches = list((build / target).glob('*.so'))
        if len(matches) != 1:
            raise RuntimeError('compiled_bridge_missing')
        result[logical] = matches[0]
    (out / 'compiled-tool.json').write_text(json.dumps(dict(
        version=version, directives=DIRECTIVES, language_level=3,
        tool_identity=tool,
        generated_cpp_sha256={name:hashlib.sha256((generated/(target+'.cpp')).read_bytes()).hexdigest()
                              for name,target in sorted(targets.items())},
        source_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for name, path in sorted(selected.items())}), sort_keys=True) + '\n')
    return result
