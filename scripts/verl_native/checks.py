"""Focused offline C++ veRL extension checks; no dependency installation."""
import argparse
import importlib.util
import json
import os
import platform
import shutil
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'cpp/runtime/verl'


def run(*args, **kwargs):
    return subprocess.run([str(arg) for arg in args], cwd=ROOT, check=True, **kwargs)


def tool(name):
    return Path(run('mise', 'where', name, capture_output=True, text=True).stdout.strip())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('action', choices=['fmt', 'fmt-check', 'check', 'linux-check', 'real-model', 'real-qwen-lora', 'real-packing', 'lint', 'sanitize'])
    parser.add_argument('--deps', type=Path, help='existing audited nanobind/header-only Conan generator directory; read only')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--only', choices=['admission', 'c_api', 'bindings', 'hooks', 'packing'], help='lint only one changed product TU')
    parser.add_argument('--source-root', type=Path, help='existing exact public veRL source copy for source-shaped tests')
    parser.add_argument('--bridge-source', type=Path, help='Exact rendered custody trampoline for compiled packaging')
    parser.add_argument('--bridge-helper', type=Path, help='Exact derived Cython helper staged beside the native extension')
    parser.add_argument('--framework-python', type=Path, help='existing pinned real Torch/Transformers interpreter; no installation')
    parser.add_argument('--result', type=Path, help='real-model JSON receipt')
    parser.add_argument('--config', type=Path, help='Pinned full Qwen config for meta-device guard check')
    parser.add_argument('--build-type', choices=['Debug', 'Release'], default='Debug',
                        help='Product compiler configuration; dependency graph identities are unchanged')
    args = parser.parse_args()
    if args.action in {'real-model','real-qwen-lora','real-packing'}:
        out = (args.out or ROOT / 'build/cpp/verl-native').resolve(strict=True)
        if ROOT not in out.parents or args.framework_python is None or args.result is None:
            parser.error('real-model requires a worktree build, --framework-python and --result')
        qwen=args.action in {'real-qwen-lora','real-packing'}
        script = {'real-model':'real_model_test.py', 'real-qwen-lora':'real_qwen_lora_test.py', 'real-packing':'real_packing_test.py'}[args.action]
        run('mbx', 'reserve', '--cpus', '1', '--memory', '1GiB', '--',
            args.framework_python.absolute(), '-I', SOURCE / 'tests' / script,
            '--module-dir', out, '--out' if qwen else '--output', args.result,
            *(['--config',args.config] if args.config is not None else []))
        return
    compiler = tool('conda:clangxx')
    sources = sorted(p for p in SOURCE.rglob('*') if p.suffix in {'.h', '.cc'})
    if args.action in {'fmt', 'fmt-check'}:
        tools = tool('conda:clang-tools')
        run(tools / 'bin/clang-format', *(['--dry-run', '--Werror'] if args.action == 'fmt-check' else ['-i']), *sources)
        return
    if args.deps is None:
        parser.error('--deps must name an existing reviewed Python-probe graph; no install fallback')
    deps = args.deps.resolve(strict=True)
    spec = importlib.util.spec_from_file_location('cpp_foundation', ROOT / 'scripts/dev/cpp.py')
    foundation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(foundation)
    graph_document = json.loads((deps / 'installed-graph.json').read_text())
    graph = graph_document['graph']['nodes']
    if args.action == 'linux-check' or platform.system() == 'Linux':
        if platform.system() != 'Linux' or platform.machine() != 'x86_64':
            raise ValueError('linux-check requires native Linux x86_64')
        settings = {'os': 'Linux', 'arch': 'x86_64', 'compiler': 'clang',
                    'compiler.version': '21', 'compiler.libcxx': 'libstdc++11',
                    'compiler.cppstd': '23', 'build_type': 'Debug'}
        consumer = graph['0']
        if (graph_document['graph'].get('error') or consumer.get('recipe') != 'Consumer'
                or consumer.get('settings') != settings or consumer.get('options')):
            raise ValueError('wrong native consumer graph')
        version = run(compiler / 'bin/clang++', '--version', capture_output=True, text=True).stdout
        if 'clang version 21.1.8' not in version:
            raise ValueError('wrong native compiler binary version')
        expected = {
            'glaze/9.1.0#499f57f3bf67cbc8c8970420edb658a0': '32ae1e3e5a5a662cc802bb4c47090ecb',
            'nanobind/3.1.0#ddce13232d5071369030cb3d42a79b03': '97fb3736767bbfc25a164577913bd531',
            'tsl-robin-map/1.4.0#5589ce7c75f1036d5dde91b744817cd5': 'ce16df71f15c672e4d26dc3741a08604',
        }
        found = set()
        for key, node in graph.items():
            if key == '0':
                continue
            ref = (node.get('ref') or '').split('%')[0]
            if (ref == 'cmake/3.31.12#mise' and node.get('recipe') == 'Platform'
                    and node.get('context') == 'build' and not node.get('package_folder')):
                continue  # Tool requirement is supplied by the pinned Mise CMake.
            if ref not in expected or node.get('prev') != expected[ref] or node.get('package_id') != 'da39a3ee5e6b4b0d3255bfef95601890afd80709':
                raise ValueError('unapproved header-only dependency identity')
            found.add(ref)
        if found != set(expected):
            raise ValueError('incomplete header-only graph')
    else:
        foundation.audit_graph(deps / 'installed-graph.json', expected_python_probe=True)
    nanobind = next(Path(n['package_folder']) / 'nanobind/cmake' for n in graph.values()
                    if (n.get('ref') or '').startswith('nanobind/'))
    sanitized = args.action == 'sanitize'
    output_name = 'verl-sanitize' if sanitized else 'verl-native'
    out = (args.out or ROOT / 'build/cpp' / output_name).resolve()
    if ROOT not in out.parents or SOURCE in out.parents or out == SOURCE:
        parser.error('--out must be an isolated generated directory inside this worktree')
    env = dict(os.environ)
    env['PATH'] = str(compiler / 'bin') + os.pathsep + env['PATH']

    def reserve(*command):
        run('mbx', 'reserve', '--cpus', '1', '--memory', '1GiB', '--', *command, env=env)

    if args.action == 'lint':
        tools = tool('conda:clang-tools')
        selected = [args.only] if args.only else ['admission', 'c_api', 'bindings', 'hooks', 'packing']
        for name in selected:
            source = SOURCE / (name + '.cc')
            reserve(tools / 'bin/clang-tidy', source, '-p', out,
                    '--extra-arg=-resource-dir=' + str(compiler / 'lib/clang/21'))
        return
    source_options = ['-DAKAVION_VERL_SOURCE_ROOT=' + str(args.source_root.resolve())] if args.source_root else []
    bridge_source = args.bridge_source or SOURCE/'akavion_verl_bridge.py'
    source_options += ['-DAKAVION_VERL_BRIDGE_SOURCE=' + str(bridge_source.resolve(strict=True))]
    if args.bridge_helper is not None:
        helper = args.bridge_helper.resolve(strict=True)
        if not helper.name.startswith('_akavion_verl_bridge_impl.') or helper.suffix != '.so':
            raise ValueError('unexpected compiled veRL helper')
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(helper, out/helper.name)
    if args.build_type == 'Release':
        source_options += ['-DCMAKE_MAP_IMPORTED_CONFIG_RELEASE=Debug']
    selected_compiler = compiler / 'bin/clang++'
    toolchain = deps / 'conan_toolchain.cmake'
    reserve('cmake', '-S', SOURCE, '-B', out, '-G', 'Ninja',
            '-DCMAKE_TOOLCHAIN_FILE=' + str(toolchain),
            '-DCMAKE_CXX_COMPILER=' + str(selected_compiler),
            '-DCMAKE_BUILD_TYPE=' + args.build_type, '-Dnanobind_DIR=' + str(nanobind),
            '-DPython_EXECUTABLE=' + sys.executable,
            '-DAKAVION_VERL_PYTHON=' + ('OFF' if args.action == 'sanitize' else 'ON'),
            '-DAKAVION_VERL_SANITIZERS=' + ('ON' if sanitized else 'OFF'), *source_options)
    reserve('cmake', '--build', out, '--parallel', '1')
    reserve('ctest', '--test-dir', out, '--output-on-failure', '--no-tests=error', '--parallel', '1')


if __name__ == '__main__':
    main()
