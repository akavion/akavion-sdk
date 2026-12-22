"""Offline fresh-environment distribution and wheel-integrity checks; no GPU."""
import base64
import csv
import email
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import venv
import zipfile

from .distribution import TOOL_INPUTS, control_sources, python_sources, source_receipt, write_wheel

ROOT = Path(__file__).resolve().parents[2]


class DistributionTests(unittest.TestCase):
    def test_public_python_metadata_is_uniform_with_exact_native_abi_tag(self):
        with tempfile.TemporaryDirectory() as temporary:
            requirements = []
            for tag, pure in (('py3-none-any', True), ('cp312-cp312-manylinux_2_39_x86_64', False)):
                wheel = write_wheel(temporary, {}, '0.8.0', tag, pure=pure)
                with zipfile.ZipFile(wheel) as archive:
                    metadata = archive.read('akavion-0.8.0.dist-info/METADATA').decode()
                    requirements.append(next(line for line in metadata.splitlines() if line.startswith('Requires-Python:')))
                    self.assertIn('Tag: ' + tag, archive.read('akavion-0.8.0.dist-info/WHEEL').decode())
            self.assertEqual(requirements, ['Requires-Python: >=3.11,<3.15'] * 2)

    def test_unlisted_adjacent_source_is_never_distributed(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Path(temporary)
            originals = python_sources(ROOT)
            for name, raw in originals.items():
                path = fixture / 'python' / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
            (fixture / 'python/akavion/secret_untracked.py').write_text('secret')
            self.assertEqual(python_sources(fixture), originals)
            self.assertNotIn('akavion/secret_untracked.py', control_sources(fixture))

    def test_release_requires_committed_inputs_and_binds_captured_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Path(temporary)
            subprocess.run(['git', 'init', '-q', str(fixture)], check=True)
            inputs = ('scripts/cpp_package/build.py', 'scripts/cpp_package/distribution.py',
                      'python/pyproject.toml', 'pyproject.toml', 'README.md', 'LICENSE', 'NOTICE', *TOOL_INPUTS)
            for name in inputs:
                path = fixture / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('fixture')
            subprocess.run(['git', '-C', str(fixture), 'add', '.'], check=True)
            subprocess.run(['git', '-C', str(fixture), '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                            '-c', 'commit.gpgsign=false', 'commit', '-qm', 'Fixture'], check=True)
            files = {'akavion/__init__.py': b'captured'}
            receipt = source_receipt(fixture, files, release=True)
            self.assertFalse(receipt['development'])
            self.assertTrue(receipt['release_checked'])
            self.assertEqual(set(receipt['input_sha256']), set(inputs))
            self.assertEqual(receipt['payload_sha256']['akavion/__init__.py'], hashlib.sha256(b'captured').hexdigest())
            wheel = write_wheel(fixture, files, '0.8.0', 'py3-none-any', pure=True, receipt=receipt)
            with zipfile.ZipFile(wheel) as archive:
                self.assertEqual(json.loads(archive.read('akavion-0.8.0.dist-info/source-receipt.json')), receipt)
            for metadata_input in ('README.md', 'LICENSE', 'NOTICE', 'pyproject.toml', *TOOL_INPUTS):
                path = fixture / metadata_input
                path.write_text('changed metadata')
                with self.assertRaisesRegex(ValueError, 'release_requires_committed'):
                    source_receipt(fixture, files, release=True)
                path.write_text('fixture')
            (fixture / inputs[0]).write_text('modified')
            self.assertTrue(source_receipt(fixture, files)['development'])
            with self.assertRaisesRegex(ValueError, 'release_requires_committed'):
                source_receipt(fixture, files, release=True)

    def test_wheel_integrity_and_disclosure_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            wheel = write_wheel(temporary, control_sources(ROOT), '0.8.0', 'py3-none-any', pure=True)
            first = wheel.read_bytes()
            self.assertEqual(first, write_wheel(temporary, control_sources(ROOT), '0.8.0', 'py3-none-any', pure=True).read_bytes())
            with zipfile.ZipFile(wheel) as archive:
                names = archive.namelist()
                self.assertFalse(any('/research/' in name or name.endswith(('.so', '.cc', '.h', '.pyc')) for name in names))
                self.assertNotIn('akavion_runtime/composed.py', names)
                self.assertNotIn('akavion_runtime/rescore_fusion.py', names)
                self.assertNotIn('akavion/trl.py', names)
                self.assertEqual(sum(name.endswith('.py') for name in names), 11)
                metadata = archive.read('akavion-0.8.0.dist-info/METADATA').decode()
                self.assertIn('Requires-Dist: opentelemetry-api>=1.42.1,<=1.46.2', metadata)
                self.assertIn('Requires-Dist: opentelemetry-sdk>=1.42.1,<=1.46.2', metadata)
                self.assertIn('Provides-Extra: otlp', metadata)
                self.assertNotIn('Requires-Dist: torch', metadata)
                self.assertIn('License-Expression: Apache-2.0', metadata)
                parsed = email.message_from_string(metadata)
                self.assertEqual(parsed['Metadata-Version'], '2.4')
                self.assertEqual(parsed.get_all('License-File'), ['LICENSE', 'NOTICE'])
                self.assertEqual(parsed['Description-Content-Type'], 'text/markdown; charset=UTF-8')
                self.assertEqual(metadata.split('\n\n', 1)[1], (ROOT / 'README.md').read_bytes().decode('utf-8'))
                self.assertIn('akavion-0.8.0.dist-info/licenses/LICENSE', names)
                self.assertIn('akavion-0.8.0.dist-info/licenses/NOTICE', names)
                self.assertIn('Requires-Python: >=3.11,<3.15', metadata)
                self.assertIn(b'akavion = akavion.__main__:main', archive.read('akavion-0.8.0.dist-info/entry_points.txt'))
                rows = list(csv.reader(io.StringIO(archive.read('akavion-0.8.0.dist-info/RECORD').decode())))
                self.assertEqual({row[0] for row in rows}, set(names))
                for name, digest, size in rows[:-1]:
                    raw = archive.read(name)
                    self.assertEqual(int(size), len(raw))
                    self.assertEqual(digest, 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip('='))

    def test_fresh_offline_install_and_cli_without_ml_stack(self):
        wheelhouse = Path(os.environ.get('AKAVION_TEST_WHEELHOUSE', ROOT / 'build/otel-wheels'))
        if not all(list(wheelhouse.glob(name + '-*.whl')) for name in
                   ('opentelemetry_api', 'opentelemetry_sdk', 'opentelemetry_semantic_conventions', 'typing_extensions')):
            self.skipTest('offline test requires approved OTel dependency wheelhouse; no implicit download')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            wheel = write_wheel(root, control_sources(ROOT), '0.8.0', 'py3-none-any', pure=True)
            environment = root / 'environment'
            venv.EnvBuilder(with_pip=True).create(environment)
            scripts = environment / ('Scripts' if sys.platform == 'win32' else 'bin')
            python = scripts / ('python.exe' if sys.platform == 'win32' else 'python')
            subprocess.run([str(python), '-I', '-m', 'pip', 'install', '--no-index', '--find-links', str(wheelhouse), str(wheel)], check=True, capture_output=True)
            subprocess.run([str(python), '-I', '-m', 'pip', 'check'], check=True, capture_output=True)
            subprocess.run([str(python), '-I', str(ROOT / 'scripts/cpp_package/control_smoke.py')],
                           check=True, capture_output=True)
            probe = subprocess.run([str(python), '-I', '-c',
                'import akavion, sys; '
                'assert "torch" not in sys.modules; '
                'assert "transformers" not in sys.modules; '
                'assert "akavion_runtime._native" not in sys.modules; '
                'print(akavion.__version__)'], check=True, capture_output=True, text=True)
            self.assertEqual(probe.stdout.strip(), '0.8.0')
            command = scripts / ('akavion.exe' if sys.platform == 'win32' else 'akavion')
            subprocess.run([str(command), '--help'], check=True, capture_output=True)
            subprocess.run([str(python), '-I', '-m', 'akavion', '--help'], check=True, capture_output=True)
            refusal = subprocess.run([str(python), '-I', '-c',
                'import akavion; from akavion_runtime.status import Refusal\n'
                'try: akavion.optimize()\n'
                'except Refusal as error: print(error.reason)\n'
                'else: raise AssertionError("universal wheel must not claim native execution")'],
                check=True, capture_output=True, text=True)
            self.assertIn(refusal.stdout.strip(), ('cpp_native_required', 'native_interpreter_unsupported'))


if __name__ == '__main__':
    unittest.main()
