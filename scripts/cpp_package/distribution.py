"""Dependency-free wheel assembly shared by the control and native SDK builds."""
import base64
import csv
import hashlib
import io
import json
import subprocess
import tomllib
from pathlib import Path
import zipfile

TOOL_INPUTS = ('mise.toml', 'mise.lock', '.mise/locks/conan/2.35.0/pyproject.toml',
               '.mise/locks/conan/2.35.0/uv.lock')

# Updating this explicit public surface requires review; directory contents are
# never package selection authority.
PUBLIC_MODULES = (
    'akavion/__init__.py',
    'akavion/__main__.py',
    'akavion/_auth_cli.py',
    'akavion/_anonymous_telemetry.py',
    'akavion/_configuration.py',
    'akavion/_control_cli.py',
    'akavion/_coverage.py',
    'akavion/_credentials.py',
    'akavion/_engine_usage.py',
    'akavion/_files.py',
    'akavion/_generation_usage.py',
    'akavion/_local_telemetry.py',
    'akavion/_miles_schedule.py',
    'akavion/_miles_slime_common.py',
    'akavion/_owner_usage.py',
    'akavion/_usage_aggregate.py',
    'akavion/_profile.py',
    'akavion/_rng.py',
    'akavion/_routing.py',
    'akavion/_skyrl_megatron.py',
    'akavion/_skyrl_schedule.py',
    'akavion/_slime_schedule.py',
    'akavion/_spool.py',
    'akavion/_telemetry.py',
    'akavion/_telemetry_config.py',
    'akavion/telemetry.py',
    'akavion/_token_usage.py',
    'akavion/_transport.py',
    'akavion/_trial.py',
    'akavion/_trial_bootstrap.py',
    'akavion/_usage.py',
    'akavion/_verl_usage.py',
    'akavion/cpp.py',
    'akavion/miles.py',
    'akavion/skyrl.py',
    'akavion/slime.py',
    'akavion/trl.py',
    'akavion/usage.py',
    'akavion/verl.py',
    'akavion_runtime/__init__.py',
    'akavion_runtime/__main__.py',
    'akavion_runtime/checked_train.py',
    'akavion_runtime/cli.py',
    'akavion_runtime/composed.py',
    'akavion_runtime/elision.py',
    'akavion_runtime/events.py',
    'akavion_runtime/grpo.py',
    'akavion_runtime/live_trial.py',
    'akavion_runtime/native.py',
    'akavion_runtime/observe.py',
    'akavion_runtime/pins.py',
    'akavion_runtime/plan.py',
    'akavion_runtime/profile.py',
    'akavion_runtime/qualify.py',
    'akavion_runtime/replay.py',
    'akavion_runtime/replay_io.py',
    'akavion_runtime/rescore_fusion.py',
    'akavion_runtime/reward.py',
    'akavion_runtime/rollout.py',
    'akavion_runtime/row_packing.py',
    'akavion_runtime/schedule.py',
    'akavion_runtime/status.py',
    'akavion_runtime/weight_sync.py',
)


def python_sources(root):
    files = {}
    for name in PUBLIC_MODULES:
        source = root / 'python' / name
        if source.is_symlink():
            raise ValueError('package source must not be a symlink')
        files[name] = source.read_bytes()
    return files


def source_receipt(root, files, *, release=False, inputs=None):
    """Bind captured wheel bytes to a commit; publication requires clean inputs."""
    root = Path(root)
    def git(*args):
        return subprocess.run(['git', '-C', str(root), *args], check=True,
                              capture_output=True, text=True).stdout.strip()
    commit = git('rev-parse', 'HEAD')
    paths = sorted(set(inputs or ()) | set(TOOL_INPUTS) | {
        'scripts/cpp_package/build.py', 'scripts/cpp_package/distribution.py',
        'python/pyproject.toml', 'pyproject.toml', 'LICENSE', 'NOTICE', 'README.md',
    })
    changed = git('status', '--porcelain=v1', '--untracked-files=all', '--', *paths)
    tracked = set(git('ls-files', '--', *paths).splitlines())
    dirty = bool(changed) or set(paths) != tracked
    if release and dirty:
        raise ValueError('release_requires_committed_clean_package_inputs')
    return dict(schema='akavion.distribution-source.v1', commit=commit,
                development=dirty, release_checked=release,
                input_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths},
                payload_sha256={name: hashlib.sha256(raw).hexdigest() for name, raw in sorted(files.items())})


def control_sources(root):
    """Portable account management contains no optimization implementation."""
    allowed = ('akavion/_anonymous_telemetry.py', 'akavion/_control_cli.py', 'akavion/_auth_cli.py',
               'akavion/_credentials.py', 'akavion/_transport.py', 'akavion/_files.py',
               'akavion_runtime/status.py', 'akavion/_telemetry_config.py', 'akavion/telemetry.py')
    files = {}
    for name in allowed:
        path = root / 'python' / name
        if path.is_symlink():
            raise ValueError('package source must not be a symlink')
        files[name] = path.read_bytes()
    files['akavion/__init__.py'] = b'''"""Portable Akavion account setup. Training requires a qualified native wheel."""
__version__ = '0.8.0'
from akavion_runtime.status import Refusal, unsupported

def _native_required(*args, **kwargs):
    raise unsupported('cpp_native_required')

optimize = profile = run = step = eval = _native_required
__all__ = ['Refusal', 'optimize', 'profile', 'run', 'step', 'eval']
'''
    files['akavion/__main__.py'] = b'''"""Installed portable account command."""
from ._control_cli import main

if __name__ == '__main__':
    raise SystemExit(main())
'''
    files['akavion_runtime/__init__.py'] = b'"""Portable status contract; native execution is unavailable in this wheel."""\n__version__ = "0.8.0"\n'
    return files


def write_wheel(out, files, version, tag, *, pure, extras=None, receipt=None):
    root = Path(__file__).resolve().parents[2]
    project = tomllib.loads((root / 'python/pyproject.toml').read_text(encoding='utf-8'))['project']
    info = 'akavion-' + version + '.dist-info'
    # Public wheels share package compatibility; cp312 still pins the native ABI.
    python_requirement = '>=3.11,<3.15' if pure or version == '0.8.0' else '>=3.12,<3.13'
    metadata = ('Metadata-Version: 2.4\nName: akavion\nVersion: ' + version
                + '\nSummary: Akavion SDK and command line\nRequires-Python: '
                + python_requirement + '\n')
    metadata += ('License-Expression: Apache-2.0\n'
                 'License-File: LICENSE\nLicense-File: NOTICE\n'
                 'Project-URL: Homepage, https://github.com/akavion/akavion-sdk\n'
                 'Project-URL: Documentation, https://github.com/akavion/akavion-sdk/tree/main/docs\n'
                 'Project-URL: Issues, https://github.com/akavion/akavion-sdk/issues\n')
    for requirement in project['dependencies']:
        metadata += 'Requires-Dist: ' + requirement + '\n'
    extras = {**(extras or {}), 'otlp': project['optional-dependencies']['otlp']}
    for extra, requirements in extras.items():
        metadata += 'Provides-Extra: ' + extra + '\n'
        for requirement in requirements:
            metadata += 'Requires-Dist: ' + requirement + ' ; extra == "' + extra + '"\n'
    files = dict(files)
    metadata += 'Description-Content-Type: text/markdown; charset=UTF-8\n\n' + (root / 'README.md').read_bytes().decode('utf-8')
    for license_file in ('LICENSE', 'NOTICE'):
        files[info + '/licenses/' + license_file] = (root / license_file).read_bytes()
    if receipt is not None:
        files[info + '/source-receipt.json'] = (json.dumps(receipt, sort_keys=True) + '\n').encode()
    files[info + '/METADATA'] = metadata.encode()
    files[info + '/WHEEL'] = ('Wheel-Version: 1.0\nGenerator: akavion-cmake\nRoot-Is-Purelib: '
                            + str(pure).lower() + '\nTag: ' + tag + '\n').encode()
    files[info + '/entry_points.txt'] = b'[console_scripts]\nakavion = akavion.__main__:main\n'
    record = io.StringIO()
    writer = csv.writer(record, lineterminator='\n')
    for name, raw in sorted(files.items()):
        writer.writerow([name, 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip('='), len(raw)])
    writer.writerow([info + '/RECORD', '', ''])
    files[info + '/RECORD'] = record.getvalue().encode()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ('akavion-' + version + '-' + tag + '.whl')
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, raw in sorted(files.items()):
            entry = zipfile.ZipInfo(name, (2026, 12, 4, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, raw)
    return path
