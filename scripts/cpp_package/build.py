"""Build the C++ SDK wheel. No alternate native binary or PEP517 backend.

The wheel container uses the standard library; CMake builds the extension.
A newly built approved Crypto target stops at an audit receipt before use.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from elf import runtime_path
from distribution import control_sources, python_sources, source_receipt, write_wheel, TOOL_INPUTS
from manylinux import PUBLIC_TAG, audit_customer_strings, audit_public_elf
from compiled import READABLE_MODULES, VERL_HELPER, build_bridges, render_verl_bridge

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('cpp_foundation', ROOT/'scripts/dev/cpp.py')
CPP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CPP)


def run(*args, **kw):
    return subprocess.run([str(x) for x in args], cwd=ROOT, check=True, **kw)


def reserve(*args):
    run('mbx', 'reserve', '--cpus', '1', '--memory', '1GiB', '--', *args)


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def audit_module(path, configuration='Debug'):
    symbols=run('readelf','--dyn-syms','--wide',path,capture_output=True,text=True).stdout
    versions=run('readelf','--version-info','--wide',path,capture_output=True,text=True).stdout
    needed=run('readelf','--dynamic','--wide',path,capture_output=True,text=True).stdout
    # Release uses basic_string::_M_replace_cold (GCC 13 runtime). The actual
    # supported Ubuntu 24 GPU image provides GLIBCXX 3.4.33; no older Linux claim.
    floors={'GLIBC':(2,36),'GLIBCXX':(3,4,31) if configuration=='Release' else (3,4,30),
            'CXXABI':(1,3,13)}
    found={key:set() for key in floors}
    for name,version in re.findall(r'\b(GLIBCXX|GLIBC|CXXABI)_([0-9.]+)\b',symbols+versions):
        parsed=tuple(int(n) for n in version.split('.'))
        if parsed>floors[name]:raise RuntimeError('native system ABI floor exceeded: '+name+'_'+version)
        found[name].add(version)
    # Any referenced dynstr suffix sharing the RPATH's terminating NUL must
    # itself be a suffix of that path. Reject even an unexpected symbol named
    # "lib" rather than assuming linker tail merging cannot occur.
    names=set(re.findall(r'Name:\s*(\S+)|File:\s*(\S+)',versions))
    references={value for pair in names for value in pair if value}
    for line in symbols.splitlines():
        parts=line.split()
        if len(parts)>=8 and parts[0].rstrip(':').isdigit():references.add(parts[7].split('@')[0])
    for line in needed.splitlines():
        if '(RPATH)' not in line and '(RUNPATH)' not in line:
            references.update(re.findall(r'\[(.*?)\]',line))
    return dict(source_sha256=sha(path),required_versions={k:sorted(v) for k,v in found.items()},
                tested_floor={k:'.'.join(map(str,v)) for k,v in floors.items()},
                dynamic=needed,referenced_strings=sorted(references))


def customer_module(out, original, compiler, configuration, public_native, *, prefix, source=None):
    strip_tool = shutil.which('strip')
    if strip_tool is None:
        raise RuntimeError('existing ELF strip tool required')
    copies = out/'customer-bridges'; copies.mkdir(exist_ok=True)
    target = copies/(prefix+'.so')
    shutil.copy2(original, target)
    before = run('readelf','--dyn-syms','--wide',target,capture_output=True,text=True).stdout
    run(strip_tool,'--strip-unneeded',target)
    if before != run('readelf','--dyn-syms','--wide',target,capture_output=True,text=True).stdout:
        raise RuntimeError('customer strip changed dynamic symbols')
    sections=run('readelf','--sections','--wide',target,capture_output=True,text=True).stdout
    if re.search(r'\s\.(?:debug_\S*|symtab|strtab)\s',sections):
        raise RuntimeError('customer module retains debug or local symbols')
    exports = []
    for line in before.splitlines():
        columns = line.split()
        if len(columns) >= 8 and columns[0].rstrip(':').isdigit() and columns[6] != 'UND' and columns[4] in ('GLOBAL', 'WEAK'):
            exports.append(columns[7])
    if exports != ['PyInit_' + original.name.split('.')[0]]:
        raise RuntimeError('compiled bridge has unexpected dynamic exports: '+repr(exports))
    abi = audit_module(target,configuration)
    build_path = str(compiler.parent/'../lib')
    if any(name and build_path.endswith(name) for name in abi['referenced_strings']):
        raise RuntimeError('shared runtime path string')
    raw, repair = runtime_path(target.read_bytes(),build_path)
    docstrings = []
    if source is not None:
        import ast
        tree = ast.parse(source.read_bytes())
        docstrings = [value for node in ast.walk(tree)
                      if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                      for value in (ast.get_docstring(node, clean=False),) if value]
    strings = audit_customer_strings(raw, ROOT, compiler.parent, docstrings)
    target.write_bytes(raw)
    public = None
    if public_native:
        public = audit_public_elf(
            run('readelf','--dyn-syms','--wide',target,capture_output=True,text=True).stdout,
            run('readelf','--dynamic','--wide',target,capture_output=True,text=True).stdout,
            run('readelf','--file-header',target,capture_output=True,text=True).stdout,
            run('readelf','--notes',target,capture_output=True,text=True).stdout,
            run('readelf','--program-headers','--wide',target,capture_output=True,text=True).stdout)
    return raw, dict(original_sha256=sha(original), final_sha256=hashlib.sha256(raw).hexdigest(),
                     abi=abi, repair=repair, public=public, strings=strings)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('action', choices=['deps', 'build', 'test'])
    p.add_argument('--out', type=Path, default=ROOT/'build/cpp/package')
    p.add_argument('--conan', type=Path)
    p.add_argument('--python', type=Path, help='Installed C++ wheel interpreter for tests')
    p.add_argument('--verl-source', type=Path, help='Existing pinned upstream veRL checkout, required only for native source contract tests and notices')
    p.add_argument('--verl-deps', type=Path, help='Existing pinned veRL header-only Conan graph')
    p.add_argument('--core-deps', type=Path, help='Read-only existing audited core dependency generators')
    p.add_argument('--configuration', choices=['Debug', 'Release'], default='Release',
                   help='Product compilation configuration; audited dependency binaries remain pinned')
    p.add_argument('--version', help='Native +cpp artifact identity; portable wheel uses 0.8.0')
    p.add_argument('--release', action='store_true',
                   help='Require all package/build inputs to be committed and clean')
    p.add_argument('--universal', action='store_true',
                   help='Build the portable SDK/CLI wheel, without a native execution binary')
    p.add_argument('--public-native', action='store_true',
                   help='Build a clean-source public native candidate with conservative manylinux audit')
    p.add_argument('--compiled-bridges', action='store_true', help='Compile execution mechanisms with approved build-only Cython')
    p.add_argument('--cython-python', type=Path, help='Build-only interpreter with exactly Cython 3.3.2')
    p.add_argument('--build-approved-crypto', action='store_true')
    a = p.parse_args()
    a.compiled_bridges = a.compiled_bridges or a.public_native
    if a.compiled_bridges and (a.universal or a.cython_python is None):
        p.error('compiled bridges require --cython-python and a native build')
    a.version = a.version or ('0.8.0' if a.universal or a.public_native else '0.8.0+cpp20261212.mt6')
    if a.public_native and (a.universal or not a.release or a.action != 'build' or a.version != '0.8.0'):
        p.error('--public-native requires build --release and public version 0.8.0')
    if a.universal:
        if a.action != 'build' or a.version != '0.8.0':
            p.error('--universal requires build and the public API version 0.8.0')
        out = a.out.resolve()
        if ROOT not in out.parents:
            p.error('output must remain inside the assigned checkout')
        files = control_sources(ROOT)
        inputs = ['python/' + name for name in files if name not in
                  ('akavion/__init__.py', 'akavion/__main__.py', 'akavion_runtime/__init__.py')]
        try:
            receipt = source_receipt(ROOT, files, release=a.release, inputs=inputs)
        except ValueError as error:
            p.error(str(error))
        path = write_wheel(out, files, a.version, 'py3-none-any', pure=True, receipt=receipt)
        print(json.dumps(dict(wheel=str(path), sha256=sha(path),
                              identity_policy='portable SDK/CLI only; native optimization requires a qualified platform wheel')))
        return
    if a.release and not a.public_native:
        p.error('--release gates the portable control wheel; native delivery uses its exact-artifact qualification pipeline')
    if a.action == 'test':
        if a.python is None:
            p.error('test requires --python pointing to an installed C++ SDK')
        reserve(a.python.absolute(), '-I', ROOT/'scripts/cpp_package/test.py')
        reserve(a.python.absolute(), '-I', ROOT/'scripts/cpp_package/test_local_telemetry.py')
        reserve(a.python.absolute(), '-I', ROOT/'scripts/cpp_package/test_skyrl.py')
        reserve(a.python.absolute(), '-I', ROOT/'scripts/cpp_package/test_skyrl_projection.py')
        reserve(a.python.absolute(), '-I', ROOT/'scripts/cpp_package/test_miles.py')
        reserve(a.python.absolute(), '-I', ROOT/'scripts/cpp_package/test_slime.py')
        deps=a.core_deps.resolve(strict=True) if a.core_deps else a.out.resolve()/'conan'
        CPP.audit_graph(deps/'installed-graph.json','linux-x86_64',expected_python_probe=False)
        reserve(sys.executable, ROOT/'scripts/cpp_package/test_build.py','--deps',deps)
        return
    if a.conan is None:
        p.error('dependency/build actions require the reviewed --conan executable')
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        p.error('this first experiment targets native Linux x86_64 only')
    os.environ['PATH'] = str(CPP.tool_dir('conda:clangxx')/'bin') + os.pathsep + os.environ['PATH']
    out = a.out.resolve();out.mkdir(parents=True, exist_ok=True)
    if ROOT not in out.parents:
        p.error('output must remain inside the assigned checkout')
    if not a.public_native and not re.fullmatch(r'0\.8\.0\+cpp[a-z0-9]+(?:\.[a-z0-9]+)*', a.version):
        p.error('native wheels require the 0.8.0 API with a C++ local-version identifier; not a PyPI release')
    deps=a.core_deps.resolve(strict=True) if a.core_deps else out/'conan'
    if a.action=='deps' and a.core_deps:
        p.error('dependency resolution cannot write a read-only --core-deps tree')
    if a.core_deps is None:deps.mkdir(exist_ok=True)
    profile=ROOT/'cpp/conan/profiles/linux-x86_64'
    common=['.', '-pr:h', profile, '-pr:b', profile, '--lockfile', ROOT/'cpp/conan/locks/linux-x86_64.lock']
    if a.action=='deps':
        graph=deps/'graph.json'
        run(a.conan,'graph','info',*common,'--format=json','--out-file',graph)
        CPP.audit_graph(graph,'linux-x86_64',recipe_metadata=True,expected_python_probe=False)
        reserve(a.conan,'install',*common,'-of',deps,
                '--build=openssl/3.5.9' if a.build_approved_crypto else '--build=never',
                '--format=json','--out-file',deps/'installed-graph.json')
        print('Dependency build receipt ready. Audit and pin the target revision before build.',flush=True)
        return
    graph=deps/'installed-graph.json'
    CPP.audit_graph(graph,'linux-x86_64',expected_python_probe=False)
    if a.verl_deps is None or a.verl_source is None:
        p.error('native builds require --verl-deps and an existing pinned --verl-source checkout')
    verl_deps=a.verl_deps.resolve(strict=True)
    compiler=CPP.tool_dir('conda:clangxx')/'bin/clang++'
    bridges = {}; prepared_helper = None
    bridge_source = ROOT/'cpp/runtime/verl/akavion_verl_bridge.py'
    bridge_options = []
    if a.compiled_bridges:
        bridges = build_bridges(ROOT, out, python_sources(ROOT), a.cython_python.absolute(), compiler, reserve, a.configuration)
        original = bridges[VERL_HELPER]
        prepared_helper = customer_module(out, original, compiler, a.configuration, a.public_native,
            prefix='bridge-' + VERL_HELPER, source=bridge_source)
        admission = out/'bridge-admission'; admission.mkdir(exist_ok=True)
        helper = admission/original.name; helper.write_bytes(prepared_helper[0])
        bridge_source = admission/'akavion_verl_bridge.py'
        bridge_source.write_bytes(render_verl_bridge(ROOT, hashlib.sha256(prepared_helper[0]).hexdigest()))
        bridge_options = ['--bridge-source', bridge_source, '--bridge-helper', helper]
    # The reviewed task audits every consumed package revision and builds only
    # the extension's changed objects, reusing its existing nanobind backend.
    run(sys.executable,ROOT/'scripts/verl_native/checks.py','linux-check',
        '--deps',verl_deps,'--source-root',a.verl_source.resolve(strict=True),
        '--build-type',a.configuration,'--out',out/'verl', *bridge_options)
    verl=out/'verl'
    verl_modules=list(verl.glob('_akavion_verl_cpp.cpython-312-*.so'))
    if len(verl_modules)!=1:raise RuntimeError('missing veRL extension')
    nodes=json.loads(graph.read_text())['graph']['nodes']
    crypto=next(Path(v['package_folder'])/'lib/libcrypto.a' for v in nodes.values() if str(v.get('ref','')).startswith('openssl/'))
    # Dependency binaries and header properties retain their audited Debug
    # identities even when the product code is compiled in Release.
    imported_config=['-DCMAKE_MAP_IMPORTED_CONFIG_RELEASE=Debug',
                     '-DAKAVION_CPP_RELEASE_DEBUG_DEPS=ON'] if a.configuration=='Release' else []
    core=out/'core'
    reserve('cmake','-S',ROOT,'-B',core,'-G','Ninja',
            '-DCMAKE_TOOLCHAIN_FILE='+str(deps/'conan_toolchain.cmake'),
            '-DCMAKE_CXX_COMPILER='+str(compiler),'-DCMAKE_BUILD_TYPE='+a.configuration,'-DBUILD_TESTING=OFF',
            *imported_config)
    reserve('cmake','--build',core,'--target','akavion_cpp_runtime','--parallel','1')
    identity=out/'identity';identity.mkdir(exist_ok=True)
    py=sorted(ROOT/'python'/name for name in python_sources(ROOT))
    bridge_files = {}; bridge_manifest = None
    if a.compiled_bridges:
        entries = {}
        bridge_audits = {}
        for logical, original in sorted(bridges.items()):
            raw, receipt = (prepared_helper if logical == VERL_HELPER else customer_module(
                out, original, compiler, a.configuration, a.public_native,
                prefix='bridge-' + logical.replace('/', '-'),
                source=ROOT/'python'/logical))
            physical = str(Path(logical).parent / original.name)
            bridge_files[physical] = raw
            entries[logical] = dict(path=physical, sha256=hashlib.sha256(raw).hexdigest())
            bridge_audits[logical] = receipt
        bridge_files['akavion_verl_bridge.py'] = bridge_source.read_bytes()
        # The separately built veRL extension is also part of the anchored receipt.
        raw, receipt = customer_module(out, verl_modules[0], compiler, a.configuration,
                                       a.public_native, prefix='bridge-verl')
        bridge_files[verl_modules[0].name] = raw
        entries['_akavion_verl_cpp.so'] = dict(path=verl_modules[0].name,
                                              sha256=hashlib.sha256(raw).hexdigest())
        bridge_audits['_akavion_verl_cpp.so'] = receipt
        bridge_manifest = json.dumps(dict(schema='akavion.compiled-bridges.v1',
            entries=entries), sort_keys=True, separators=(',', ':')).encode()
        bridge_files['akavion_runtime/compiled-manifest.json'] = bridge_manifest
        (out/'compiled-bridge-audit.json').write_text(json.dumps(bridge_audits, indent=2)+'\n')
    manifest_entries = {str(f.relative_to(ROOT/'python')): sha(f) for f in py
                        if bridge_manifest is None or str(f.relative_to(ROOT/'python')) in READABLE_MODULES}
    if bridge_manifest is not None:
        manifest_entries['akavion_runtime/compiled-manifest.json'] = hashlib.sha256(bridge_manifest).hexdigest()
        manifest_entries['akavion_verl_bridge.py'] = hashlib.sha256(bridge_source.read_bytes()).hexdigest()
    manifest=','.join(name+':'+value for name,value in sorted(manifest_entries.items()))
    sources=sorted(f for folder in ['cpp/runtime','cpp/protocol'] for f in (ROOT/folder).rglob('*') if f.suffix in {'.h','.cc'})
    binding=ROOT/'cpp/runtime/python_abi3/binding.cc'
    inputs={'sources':{str(f.relative_to(ROOT)):sha(f) for f in sources},
            'python_sources':{str(f.relative_to(ROOT/'python')):sha(f) for f in py},'compiler_sha256':sha(compiler),
            'build_sources':{str(f.relative_to(ROOT)):sha(f) for f in [
                *(ROOT/name for name in TOOL_INPUTS),
                ROOT/'scripts/cpp_package/build.py', ROOT/'scripts/cpp_package/elf.py',
                ROOT/'scripts/cpp_package/distribution.py',
                ROOT/'scripts/cpp_package/manylinux.py', ROOT/'scripts/cpp_package/compiled.py',
                ROOT/'CMakeLists.txt', ROOT/'cpp/CMakeLists.txt', ROOT/'cpp/runtime/CMakeLists.txt',
                ROOT/'cpp/protocol/CMakeLists.txt', ROOT/'cpp/cmake/CustomerBoundary.cmake',
                ROOT/'cpp/runtime/python_abi3/CMakeLists.txt',
                ROOT/'cpp/runtime/verl/CMakeLists.txt', ROOT/'cpp/dependencies.json',
                ROOT/'cpp/runtime/verl/akavion_verl_bridge.py',
                ROOT/'cpp/runtime/verl/akavion_verl_bridge_public.py',
                ROOT/'scripts/verl_native/checks.py',
                ROOT/'conanfile.py', profile, ROOT/'cpp/conan/locks/linux-x86_64.lock',
                *(ROOT/'scripts/cpp_package/licenses/cython').glob('*')]},
            'python_headers':{str(f):sha(f) for f in Path(sysconfig.get_path('include')).rglob('*.h')},
            'crypto_sha256':sha(crypto),'graph_sha256':sha(graph),
            'verl_graph_sha256':sha(verl_deps/'installed-graph.json'),
            'verl_module_sha256':sha(verl_modules[0]),
            'module':'_native','cppstd':23,'profile':a.configuration,
            'dependency_profile':'Debug (unchanged audited binary identities)', 'distribution_version':a.version}
    if bridge_manifest is not None:
        inputs['compiled_bridge_manifest_sha256'] = hashlib.sha256(bridge_manifest).hexdigest()
        inputs['cython'] = json.loads((out/'compiled-tool.json').read_text())
    # This versioned wire token names the native API, independent of language.
    # Its digest binds C++ sources, compiler, headers and package adapters.
    target=run(compiler,'-dumpmachine',capture_output=True,text=True).stdout.strip()
    if (not 1<=len(target)<=64 or any(not (c.isascii() and (c.isalnum() or c in '_.-')) for c in target)):
        raise RuntimeError('invalid compiler target identity')
    inputs['compiler_target']=target
    ident='akavion-native-0.8.0:'+target+':abi3-py311:'+hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    (identity/'identity.h').write_text('#pragma once\n#define AKAVION_M7_IDENTITY '+json.dumps(ident)+'\n#define AKAVION_M7_PYTHON_SOURCES '+json.dumps(manifest)+'\n')
    (out/'inputs.json').write_text(json.dumps(inputs,indent=2)+'\n')
    module=out/'module'
    reserve('cmake','-S',ROOT/'cpp/runtime/python_abi3','-B',module,'-G','Ninja',
            '-DCMAKE_CXX_COMPILER='+str(compiler),'-DCMAKE_BUILD_TYPE='+a.configuration,
            '-DAKAVION_M7_PACKAGE_MODULE=ON','-DAKAVION_CORE_SOURCE='+str(ROOT),
            '-DAKAVION_RUNTIME_ARCHIVE='+str(core/'cpp/libakavion_cpp_runtime.a'),
            '-DAKAVION_PROTOCOL_ARCHIVE='+str(core/'cpp/libakavion_cpp_protocol.a'),
            '-DAKAVION_CRYPTO_ARCHIVE='+str(crypto),'-DAKAVION_M7_IDENTITY_DIR='+str(identity),
            '-DPython_EXECUTABLE='+sys.executable)
    reserve('cmake','--build',module,'--target','_akavion_runtime_cpp','--parallel','1')
    licenses={}
    upstream=a.verl_source.resolve(strict=True)
    licenses['verl/LICENSE']=(upstream/'LICENSE').read_bytes()
    if (upstream/'NOTICE').is_file():licenses['verl/NOTICE']=(upstream/'NOTICE').read_bytes()
    licenses['verl/AKAVION-ATTRIBUTION.txt']=(
        'Akavion execute_packing and execute_megatron_packing adapt FSDPEngine\n'
        'and MegatronEngine forward_backward_batch from veRL\n'
        '1876b06d0a3e4e71e06230be10af14492ca8a75b, Copyright Bytedance Ltd.\n'
        'and/or its affiliates, licensed under Apache-2.0. Changes: native-owned\n'
        'zero-advantage row scheduling, witness elision, sampled backward probes\n'
        'and participating-gradient fills; upstream optimizer boundary retained.\n').encode()
    all_nodes=list(nodes.values())+list(json.loads((verl_deps/'installed-graph.json').read_text())['graph']['nodes'].values())
    for node in all_nodes:
        folder=node.get('package_folder')
        if not folder:continue
        directory=Path(folder)/'licenses'
        if not directory.is_dir():raise RuntimeError('dependency licenses missing')
        package=node['ref'].split('/')[0]
        for f in directory.rglob('*'):
            if f.is_file():licenses[package+'/'+str(f.relative_to(directory))]=f.read_bytes()
    if bridge_manifest is not None:
        for path in (ROOT/'scripts/cpp_package/licenses/cython').iterdir():
            if path.is_file(): licenses['cython/'+path.name] = path.read_bytes()
    wheel(out,module/'_native.so',verl_modules[0],compiler,licenses,a.version,a.configuration,a.release,a.public_native,bridge_files)


def wheel(out,module,verl_module,compiler,licenses,version,configuration,release=False,public_native=False,bridge_files=None):
    tag=PUBLIC_TAG if public_native else 'cp312-cp312-linux_x86_64'
    if sys.version_info[:2]!=(3,12):raise RuntimeError('exact tested interpreter required')
    files=python_sources(ROOT)
    if bridge_files:
        files={name: raw for name,raw in files.items() if name in READABLE_MODULES}
        files.update(bridge_files)
    # Keep build/evidence binaries intact. A static Debug Crypto dependency may
    # carry DWARF source directories into a Release link; omit those sections
    # from the derived customer copies before repairing their runtime paths.
    strip_tool=shutil.which('strip')
    if strip_tool is None:raise RuntimeError('existing ELF strip tool required')
    copies=out/'customer-modules';copies.mkdir(exist_ok=True)
    stripped=[];strip_records=[]
    for original in [module,verl_module]:
        target=copies/original.name
        shutil.copy2(original,target)
        dynamic_symbols=run('readelf','--dyn-syms','--wide',target,capture_output=True,text=True).stdout
        run(strip_tool,'--strip-unneeded',target)
        if dynamic_symbols != run('readelf','--dyn-syms','--wide',target,capture_output=True,text=True).stdout:
            raise RuntimeError('customer strip changed dynamic symbols')
        sections=run('readelf','--sections','--wide',target,capture_output=True,text=True).stdout
        if re.search(r'\s\.(?:debug_\S*|symtab|strtab)\s',sections):
            raise RuntimeError('customer module retains debug or local symbols')
        strip_records.append(dict(original_sha256=sha(original),customer_sha256=sha(target),module=original.name))
        stripped.append(target)
    (out/'customer-strip.json').write_text(json.dumps(dict(tool=str(Path(strip_tool).resolve()),
        tool_sha256=sha(Path(strip_tool).resolve()),
        tool_version=run(strip_tool,'--version',capture_output=True,text=True).stdout.splitlines()[0],
        modules=strip_records),indent=2)+'\n')
    module,verl_module=stripped
    audits={p.name:audit_module(p,configuration) for p in [module,verl_module]}
    build_path=str(compiler.parent/'../lib')
    for audit in audits.values():
        if any(name and build_path.endswith(name) for name in audit['referenced_strings']):
            raise RuntimeError('shared runtime path string')
    (out/'module-abi-audit.json').write_text(json.dumps(audits,indent=2)+'\n')
    repaired,repair=runtime_path(module.read_bytes(),build_path)
    audit_customer_strings(repaired, ROOT, compiler.parent)
    files['akavion_runtime/_native.so']=repaired
    files['akavion_runtime/cpp-build.json']=json.dumps(dict(schema='akavion.cpp-build.v1',implementation='cpp23',
        module='_native.so',sha256=hashlib.sha256(repaired).hexdigest(),wheel_tag=tag),sort_keys=True).encode()
    verl_repaired,verl_repair=runtime_path(verl_module.read_bytes(),str(compiler.parent/'../lib'))
    audit_customer_strings(verl_repaired, ROOT, compiler.parent)
    if public_native:
        public_audits={}
        for name,raw in [(module.name,repaired),(verl_module.name,verl_repaired)]:
            target=copies/('public-'+name)
            target.write_bytes(raw)
            public_audits[name]=audit_public_elf(
                run('readelf','--dyn-syms','--wide',target,capture_output=True,text=True).stdout,
                run('readelf','--dynamic','--wide',target,capture_output=True,text=True).stdout,
                run('readelf','--file-header',target,capture_output=True,text=True).stdout,
                run('readelf','--notes',target,capture_output=True,text=True).stdout,
                run('readelf','--program-headers','--wide',target,capture_output=True,text=True).stdout)
        (out/'public-elf-audit.json').write_text(json.dumps(public_audits,indent=2)+'\n')
    if bridge_files and bridge_files.get(verl_module.name) != verl_repaired:
        raise RuntimeError('shipped veRL module differs from repair receipt')
    if not bridge_files:
        files[verl_module.name]=verl_repaired
        files['akavion_verl_bridge.py']=(ROOT/'cpp/runtime/verl/akavion_verl_bridge.py').read_bytes()
    (out/'wheel-repair.json').write_text(json.dumps(dict(repair=repair,source_module_sha256=sha(module),
        wheel_module_sha256=hashlib.sha256(repaired).hexdigest(),
        verl_repair=verl_repair,verl_source_module_sha256=sha(verl_module),
        verl_wheel_module_sha256=hashlib.sha256(verl_repaired).hexdigest()),indent=2)+'\n')
    info='akavion-'+version+'.dist-info'
    for name,raw in licenses.items():files[info+'/licenses/'+name]=raw
    extras={} if public_native else tomllib.loads((ROOT/'python/pyproject.toml').read_text())['project']['optional-dependencies']
    receipt=source_receipt(ROOT,files,release=release,
                           inputs=['python/'+name for name in python_sources(ROOT)]+
                           (list(json.loads((out/'inputs.json').read_text())['sources'])+
                            list(json.loads((out/'inputs.json').read_text())['build_sources'])+
                            ['cpp/runtime/verl/akavion_verl_bridge.py'] if public_native else []))
    path=write_wheel(out,files,version,tag,pure=False,extras=extras,receipt=receipt)
    print(json.dumps({'wheel':str(path),'sha256':sha(path),'identity_policy':'experimental cp312, no abi3 or production-wheel acceptance claim'}),flush=True)


if __name__=='__main__':main()
