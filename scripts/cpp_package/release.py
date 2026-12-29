"""Offline release-wheel verification and exact artifact manifest; never uploads."""
import argparse
import base64
import csv
from email import policy
from email.parser import BytesParser
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tomllib
import zipfile

if __package__:
    from .distribution import PUBLIC_MODULES, TOOL_INPUTS, control_sources
    from .compiled import READABLE_MODULES
else:
    from distribution import PUBLIC_MODULES, TOOL_INPUTS, control_sources
    from compiled import READABLE_MODULES

TAGS = {'py3-none-any', 'cp312-cp312-manylinux_2_39_x86_64'}
MAX_EXPANDED = 512 << 20
ROOT = Path(__file__).resolve().parents[2]
ROOT_NATIVE = {'akavion_verl_bridge.py', '_akavion_verl_cpp.cpython-312-x86_64-linux-gnu.so',
               '_akavion_verl_bridge_impl.cpython-312-x86_64-linux-gnu.so'}


def require(condition, code):
    if not condition:
        raise ValueError(code)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def verify_source_inputs(inputs, commit):
    """Verify receipt claims against repository objects, independent of checkout HEAD."""
    required = set(TOOL_INPUTS) | {'README.md', 'LICENSE', 'NOTICE', 'pyproject.toml',
                                'python/pyproject.toml', 'scripts/cpp_package/build.py',
                                'scripts/cpp_package/distribution.py'}
    require(type(inputs) is dict and required <= set(inputs) and len(inputs) <= 4096,
            'invalid_source_inputs')
    for name, digest in inputs.items():
        require(type(name) is str and 0 < len(name) <= 512
                and '\n' not in name and '\r' not in name and '\0' not in name
                and not PurePosixPath(name).is_absolute() and '..' not in PurePosixPath(name).parts
                and str(PurePosixPath(name)) == name and '\\' not in name
                and type(digest) is str and re.fullmatch('[a-f0-9]{64}', digest), 'invalid_source_inputs')
    object_type = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-t', commit], capture_output=True)
    require(object_type.returncode == 0 and object_type.stdout == b'commit\n', 'source_commit_unavailable')
    query = ''.join(commit + ':' + name + '\n' for name in inputs).encode()
    result = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '--batch'], input=query, capture_output=True)
    require(result.returncode == 0, 'source_commit_unavailable')
    stream = io.BytesIO(result.stdout)
    blobs = {}
    for name, digest in inputs.items():
        header = stream.readline().split()
        require(len(header) == 3 and header[1] == b'blob' and header[2].isdigit(), 'source_input_missing')
        raw = stream.read(int(header[2]))
        require(stream.read(1) == b'\n' and sha(raw) == digest, 'source_input_commit_mismatch')
        blobs[name] = raw
    require(not stream.read(1), 'invalid_source_object_response')
    return blobs


def _verify(wheel, commit, version='0.8.0'):
    wheel = Path(wheel)
    require(re.fullmatch('[0-9a-f]{40}', commit) is not None, 'invalid_source_commit')
    require(wheel.is_file() and not wheel.is_symlink() and wheel.stat().st_size <= MAX_EXPANDED,
            'invalid_wheel_file')
    with wheel.open('rb') as stream:
        artifact = stream.read(MAX_EXPANDED + 1)
    require(len(artifact) <= MAX_EXPANDED, 'wheel_expansion_limit')
    require(artifact.startswith(b'PK\x03\x04'), 'noncanonical_archive')
    prefix = 'akavion-' + version + '-'
    require(wheel.name.startswith(prefix) and wheel.name.endswith('.whl'), 'invalid_wheel_name')
    tag = wheel.name[len(prefix):-4]
    require(tag in TAGS, 'unsupported_public_tag')
    info = 'akavion-' + version + '.dist-info'
    with zipfile.ZipFile(io.BytesIO(artifact)) as archive:
        entries = archive.infolist()
        require(len(entries) <= 2048 and not archive.comment, 'noncanonical_archive')
        names = [entry.filename for entry in entries]
        require(len(names) == len(set(names)) == len({name.casefold() for name in names}), 'duplicate_member')
        require(sum(entry.file_size for entry in entries) <= MAX_EXPANDED, 'wheel_expansion_limit')
        for entry in entries:
            name = entry.filename
            path = PurePosixPath(name)
            require(bool(path.parts) and not path.is_absolute() and str(path) == name and '..' not in path.parts
                    and '\\' not in name and not (entry.flag_bits & 1)
                    and not stat.S_ISLNK(entry.external_attr >> 16), 'unsafe_member')
            require(path.parts[0] in ('akavion', 'akavion_runtime', info)
                    or len(path.parts) == 1 and name in ROOT_NATIVE, 'unexpected_package')
            require(not any(part in ('research', 'research_tracks', 'experiments', 'private', '__pycache__')
                            for part in path.parts)
                    and path.suffix not in ('.pyc', '.cc', '.h', '.whl', '.pth'), 'forbidden_payload')
        require(info + '/RECORD' in names, 'missing_record')
        rows = list(csv.reader(io.StringIO(archive.read(info + '/RECORD').decode('utf-8'))))
        require(all(len(row) == 3 for row in rows), 'invalid_record')
        require(len(rows) == len(names) and len({row[0] for row in rows}) == len(rows)
                and {row[0] for row in rows} == set(names), 'record_members_mismatch')
        for name, digest, size in rows:
            if name == info + '/RECORD':
                require(digest == size == '', 'record_self_hash')
                continue
            raw = archive.read(name)
            expected = 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip('=')
            require(digest == expected and size == str(len(raw)), 'record_integrity_failed')
        raw_metadata = archive.read(info + '/METADATA')
        metadata = BytesParser(policy=policy.default).parsebytes(raw_metadata)
        for key, expected in (('Metadata-Version', '2.4'), ('Name', 'akavion'), ('Version', version),
                              ('Summary', 'Akavion SDK and command line'),
                              ('License-Expression', 'Apache-2.0'), ('Requires-Python', '>=3.11,<3.15')):
            require(metadata.get_all(key) == [expected], 'metadata_identity_mismatch')
        require(metadata.get_all('Project-URL') == [
            'Homepage, https://github.com/akavion/akavion-sdk',
            'Documentation, https://github.com/akavion/akavion-sdk/tree/main/docs',
            'Issues, https://github.com/akavion/akavion-sdk/issues'], 'metadata_identity_mismatch')
        require(metadata.get_all('Description-Content-Type') == ['text/markdown; charset=UTF-8']
                and len(raw_metadata.partition(b'\n\n')[2]) > 100, 'missing_long_description')
        dependencies = metadata.get_all('Requires-Dist') or []
        require(not any('@' in dep or '://' in dep for dep in dependencies), 'public_direct_url_dependency')
        require(metadata.get_all('License-File') == ['LICENSE', 'NOTICE'], 'license_metadata_mismatch')
        def json_member(name):
            require(name in names, 'missing_required_member')
            try:
                value = json.loads(archive.read(name))
            except (ValueError, UnicodeError):
                raise ValueError('invalid_json_member') from None
            require(type(value) is dict, 'invalid_json_member')
            return value
        receipt = json_member(info + '/source-receipt.json')
        require(receipt.get('schema') == 'akavion.distribution-source.v1' and receipt.get('commit') == commit
                and receipt.get('release_checked') is True and receipt.get('development') is False,
                'unqualified_source_receipt')
        inputs = receipt.get('input_sha256', {})
        require(type(inputs) is dict, 'invalid_source_inputs')
        input_blobs = verify_source_inputs(inputs, commit)
        project = tomllib.loads(input_blobs['python/pyproject.toml'].decode('utf-8'))['project']
        expected_dependencies = list(project['dependencies']) + [requirement + ' ; extra == "otlp"'
                                   for requirement in project['optional-dependencies']['otlp']]
        require(dependencies == expected_dependencies and metadata.get_all('Provides-Extra') == ['otlp'],
                'public_dependency_contract_mismatch')
        for name in ('LICENSE', 'NOTICE'):
            require(inputs.get(name) == sha(archive.read(info + '/licenses/' + name)), 'license_source_mismatch')
        require(all(name in inputs for name in ('README.md', 'pyproject.toml', 'python/pyproject.toml')),
                'missing_metadata_source_inputs')
        require(inputs.get('README.md') == sha(raw_metadata.partition(b'\n\n')[2]), 'readme_source_mismatch')
        payload = receipt.get('payload_sha256', {})
        require(type(payload) is dict and all(type(k) is str and type(v) is str
                and re.fullmatch('[a-f0-9]{64}', v) for k, v in payload.items()), 'invalid_source_payload')
        generated = {info + '/' + part for part in ('METADATA','WHEEL','RECORD','entry_points.txt',
                    'source-receipt.json','licenses/LICENSE','licenses/NOTICE')}
        require(not (set(payload) & generated) and set(names) == set(payload) | generated, 'unreceipted_payload')
        require(bool(payload) and all(name in names and sha(archive.read(name)) == digest
                                     for name, digest in payload.items()), 'source_payload_mismatch')
        header = archive.read(info + '/WHEEL').decode('ascii')
        require('Tag: ' + tag + '\n' in header, 'wheel_tag_mismatch')
        portable = tag == 'py3-none-any'
        generated_python = {'akavion/__init__.py', 'akavion/__main__.py', 'akavion_runtime/__init__.py'} if portable else set()
        for name in payload:
            if name.endswith('.py') and name.startswith(('akavion/', 'akavion_runtime/')) and name not in generated_python:
                require(inputs.get('python/' + name) == sha(archive.read(name)), 'readable_source_mismatch')
        require('Root-Is-Purelib: ' + str(portable).lower() + '\n' in header, 'wheel_purity_mismatch')
        require(header == 'Wheel-Version: 1.0\nGenerator: akavion-cmake\nRoot-Is-Purelib: '
                + str(portable).lower() + '\nTag: ' + tag + '\n', 'wheel_header_mismatch')
        require(archive.read(info + '/entry_points.txt') == b'[console_scripts]\nakavion = akavion.__main__:main\n',
                'entry_points_mismatch')
        native = 'akavion_runtime/_native.so'
        require((native not in names) if portable else native in names, 'native_payload_mismatch')
        binaries = [name for name in names if name.endswith(('.so', '.dll', '.dylib'))]
        require(not binaries if portable else bool(binaries), 'binary_platform_mismatch')
        if portable:
            require(not (set(names) & ROOT_NATIVE), 'unexpected_portable_root_module')
            portable_sources = control_sources(ROOT)
            require(set(payload) == set(portable_sources), 'incomplete_portable_payload')
            require(all(payload[name] == sha(portable_sources[name]) for name in generated_python),
                    'portable_stub_mismatch')
        if not portable:
            build = json_member('akavion_runtime/cpp-build.json')
            require(build.get('wheel_tag') == tag and build.get('sha256') == sha(archive.read(native)),
                    'native_receipt_mismatch')
            compiled = json_member('akavion_runtime/compiled-manifest.json')
            require(compiled.get('schema') == 'akavion.compiled-bridges.v1' and bool(compiled.get('entries')),
                    'missing_compiled_bridges')
            compiled_entries = compiled['entries']
            require(type(compiled_entries) is dict, 'invalid_compiled_manifest')
            readable = set(PUBLIC_MODULES) & set(payload)
            require(readable == set(PUBLIC_MODULES) & READABLE_MODULES, 'native_readable_split_mismatch')
            require(set(compiled_entries) == (set(PUBLIC_MODULES) - readable) |
                    {'_akavion_verl_cpp.so','_akavion_verl_bridge_impl.py'}, 'incomplete_native_payload')
            for logical, record in compiled_entries.items():
                require(type(record) is dict and set(record) == {'path','sha256'}
                        and type(record['path']) is str and type(record['sha256']) is str, 'invalid_compiled_manifest')
                expected_prefix = logical[:-3]
                require(record['path'] == expected_prefix + '.cpython-312-x86_64-linux-gnu.so', 'invalid_compiled_path')
                require(record['path'] in names and sha(archive.read(record['path'])) == record['sha256'],
                        'compiled_bridge_mismatch')
            allowed_payload = readable | {record['path'] for record in compiled_entries.values()} | {
                'akavion_runtime/_native.so', 'akavion_runtime/cpp-build.json',
                'akavion_runtime/compiled-manifest.json', 'akavion_verl_bridge.py'}
            require({name for name in payload if not name.startswith(info + '/licenses/')} == allowed_payload, 'unexpected_native_payload')
            for name in binaries:
                header = archive.read(name)[:64]
                require(len(header) == 64 and header[:6] == b'\x7fELF\x02\x01'
                        and header[18:20] == b'\x3e\x00', 'native_elf_platform_mismatch')
    return {'filename': wheel.name, 'sha256': sha(artifact), 'bytes': len(artifact),
            'tag': tag, 'version': version, 'source_commit': commit, 'kind': 'portable' if portable else 'native'}


def verify(wheel, commit, version='0.8.0'):
    try:
        return _verify(wheel, commit, version)
    except (KeyError, TypeError, AttributeError, UnicodeError, zipfile.BadZipFile) as error:
        raise ValueError('invalid_artifact_structure') from None


def manifest(wheels, commit, *, portable_only=False):
    results = [verify(path, commit) for path in wheels]
    tags = [result['tag'] for result in results]
    expected = {'py3-none-any'} if portable_only else TAGS
    require(len(tags) == len(set(tags)) and set(tags) == expected, 'incomplete_or_duplicate_artifact_set')
    return {'schema': 'akavion.release-artifacts.v1', 'source_commit': commit,
            'artifact_set_complete': not portable_only, 'artifacts': sorted(results, key=lambda result: result['filename']),
            'scope': 'Metadata and exact byte integrity only. Runtime/GPU qualification, PyPI ownership and publication authorization are separate gates.'}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--wheel', type=Path, action='append', required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--portable-only', action='store_true', help='Diagnostic only; incomplete for an optimized SDK release')
    args = parser.parse_args()
    report = manifest(args.wheel, args.commit, portable_only=args.portable_only)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'status': 'DIAGNOSTIC_INCOMPLETE' if args.portable_only else 'PASS', 'manifest': str(args.out), 'artifact_set_complete': report['artifact_set_complete']}))


if __name__ == '__main__':
    main()
