"""Release-manifest tamper and platform/source-mixing controls; no native execution."""
import csv
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest import mock
import zipfile

from .distribution import PUBLIC_MODULES, control_sources, source_receipt, write_wheel
from .compiled import READABLE_MODULES
from .release import manifest, sha, verify, verify_source_inputs

ROOT = Path(__file__).resolve().parents[2]
COMMIT = 'a' * 40


class Artifacts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # These tiny ELF fixtures intentionally use a fictional commit. Real Git
        # object binding is exercised separately, without mocking that helper.
        source_check = mock.patch('scripts.cpp_package.release.verify_source_inputs',
            side_effect=lambda inputs, commit: {name:(ROOT/name).read_bytes() for name in inputs})
        source_check.start()
        self.addCleanup(source_check.stop)

    def wheel(self, *, portable=True, commit=COMMIT, release=True):
        files = control_sources(ROOT)
        tag = 'py3-none-any'
        if not portable:
            tag = 'cp312-cp312-manylinux_2_39_x86_64'
            binary = b'\x7fELF\x02\x01' + b'\0' * 12 + b'\x3e\0' + b'\0' * 44
            files = {name:(ROOT/'python'/name).read_bytes() for name in PUBLIC_MODULES if name in READABLE_MODULES}
            entries = {}
            for logical in set(PUBLIC_MODULES) - set(files):
                physical = logical[:-3] + '.cpython-312-x86_64-linux-gnu.so'
                files[physical] = binary
                entries[logical] = {'path':physical,'sha256':sha(binary)}
            for logical, physical in (
                ('_akavion_verl_cpp.so','_akavion_verl_cpp.cpython-312-x86_64-linux-gnu.so'),
                ('_akavion_verl_bridge_impl.py','_akavion_verl_bridge_impl.cpython-312-x86_64-linux-gnu.so')):
                files[physical] = binary
                entries[logical] = {'path':physical,'sha256':sha(binary)}
            files['akavion_verl_bridge.py'] = b'# synthetic readable RPC shim\n'
            files['akavion_runtime/_native.so'] = binary
            files['akavion_runtime/cpp-build.json'] = json.dumps({'wheel_tag':tag, 'sha256':sha(binary)}).encode()
            files['akavion_runtime/compiled-manifest.json'] = json.dumps({'schema':'akavion.compiled-bridges.v1',
                'entries':entries}).encode()
        receipt = source_receipt(ROOT, files, inputs=['python/' + name for name in set(files) | set(PUBLIC_MODULES)
                                                    if (ROOT/'python'/name).is_file()])
        # Synthetic source qualification fixture; no real native/GPU qualification implied.
        receipt.update(commit=commit, release_checked=release, development=not release)
        return write_wheel(self.root, files, '0.8.0', tag, pure=portable, receipt=receipt)

    def members(self, wheel):
        with zipfile.ZipFile(wheel) as archive:
            return {name:archive.read(name) for name in archive.namelist()}

    def repack(self, wheel, files, *, rebind=False):
        info = 'akavion-0.8.0.dist-info/'
        if rebind:
            receipt = json.loads(files[info+'source-receipt.json'])
            receipt['payload_sha256'] = {name:sha(files[name]) for name in receipt['payload_sha256'] if name in files}
            files[info+'source-receipt.json'] = json.dumps(receipt).encode()
        out = io.StringIO(); writer = csv.writer(out)
        for name,raw in files.items():
            if name != info+'RECORD':
                writer.writerow([name,'sha256='+base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip('='),str(len(raw))])
        writer.writerow([info+'RECORD','','']);files[info+'RECORD'] = out.getvalue().encode()
        with zipfile.ZipFile(wheel,'w') as archive:
            for name,raw in files.items():archive.writestr(name,raw)

    def test_matching_pair_has_one_source_and_diagnostic_portable_is_incomplete(self):
        portable = self.wheel()
        native = self.wheel(portable=False)
        report = manifest([portable,native],COMMIT)
        self.assertTrue(report['artifact_set_complete'])
        self.assertEqual({a['kind'] for a in report['artifacts']},{'portable','native'})
        self.assertFalse(manifest([portable],COMMIT,portable_only=True)['artifact_set_complete'])
        for wheels in ([portable], [portable,portable], [native]):
            with self.assertRaisesRegex(ValueError,'artifact_set'):
                manifest(wheels,COMMIT)

    def test_mixed_source_and_development_wheels_are_refused(self):
        wheel = self.wheel(commit='b'*40)
        with self.assertRaisesRegex(ValueError,'source_receipt'):
            verify(wheel,COMMIT)
        wheel = self.wheel(release=False)
        with self.assertRaisesRegex(ValueError,'source_receipt'):
            verify(wheel,COMMIT)

    def test_source_receipt_claims_are_bound_to_real_git_objects(self):
        commit = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
        names = source_receipt(ROOT, {})['input_sha256']
        blobs = {name:subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+name]) for name in names}
        inputs = {name:sha(raw) for name,raw in blobs.items()}
        self.assertEqual(verify_source_inputs(inputs,commit),blobs)
        changed = dict(inputs);changed['README.md'] = '0'*64
        with self.assertRaisesRegex(ValueError,'source_input_commit_mismatch'):
            verify_source_inputs(changed,commit)
        del changed['mise.lock']
        with self.assertRaisesRegex(ValueError,'invalid_source_inputs'):
            verify_source_inputs(changed,commit)
        with self.assertRaisesRegex(ValueError,'source_commit_unavailable'):
            verify_source_inputs(inputs,COMMIT)

    def test_changed_payload_duplicate_record_and_unsafe_members_are_refused(self):
        wheel = self.wheel()
        with zipfile.ZipFile(wheel) as archive:
            original = {name:archive.read(name) for name in archive.namelist()}
        for corruption in ('payload','record','traversal'):
            files = dict(original)
            if corruption == 'payload':
                files['akavion/__init__.py'] = b'changed'
            elif corruption == 'record':
                name = 'akavion-0.8.0.dist-info/RECORD'
                rows = list(csv.reader(io.StringIO(files[name].decode())))
                output = io.StringIO(); writer = csv.writer(output);writer.writerows(rows+[rows[0]])
                files[name] = output.getvalue().encode()
            else:
                files['akavion/../private.py'] = b'forbidden'
            with zipfile.ZipFile(wheel,'w') as archive:
                for name,raw in files.items():archive.writestr(name,raw)
            with self.subTest(corruption=corruption), self.assertRaisesRegex(ValueError, {
                'payload':'record_integrity_failed','record':'record_members_mismatch','traversal':'unsafe_member'}[corruption]):
                verify(wheel,COMMIT)


    def test_record_consistent_mutations_cannot_bypass_release_contracts(self):
        info = 'akavion-0.8.0.dist-info/'
        cases = {'extra':'unreceipted_payload', 'pth':'forbidden_payload',
                 'purity':'wheel_purity_mismatch','direct_url':'public_direct_url_dependency',
                 'body':'missing_long_description','readme':'readme_source_mismatch',
                 'missing_module':'incomplete_portable_payload', 'readable':'readable_source_mismatch',
                 'stub':'portable_stub_mismatch', 'deps_wrong':'public_dependency_contract_mismatch',
                 'unconditional_extra':'public_dependency_contract_mismatch',
                 'extra_torch':'public_dependency_contract_mismatch', 'extra_name':'public_dependency_contract_mismatch',
                 'entrypoints':'entry_points_mismatch', 'wheel_extra':'wheel_header_mismatch',
                 'summary':'metadata_identity_mismatch'}
        for case,code in cases.items():
            wheel = self.wheel(); files = self.members(wheel)
            original = dict(files)
            if case == 'extra':files['akavion/extra.py'] = b'undesired'
            elif case == 'pth':files['akavion/hooks.pth'] = b'import unwanted'
            elif case == 'purity':files[info+'WHEEL'] = files[info+'WHEEL'].replace(b'Purelib: true',b'Purelib: false')
            elif case == 'direct_url':files[info+'METADATA'] = files[info+'METADATA'].replace(b'\n\n',b'\nRequires-Dist: other @ https://example.invalid/pkg.whl\n\n',1)
            elif case == 'body':files[info+'METADATA'] = files[info+'METADATA'].split(b'\n\n',1)[0]+b'\n\n'
            elif case == 'readme':files[info+'METADATA'] += b'changed description'
            elif case == 'missing_module':del files['akavion/_auth_cli.py']
            elif case == 'readable':files['akavion/_auth_cli.py'] += b'\n# changed source\n'
            elif case == 'stub':files['akavion/__init__.py'] += b'\n# changed generated stub\n'
            elif case == 'deps_wrong':files[info+'METADATA'] = re.sub(
                rb'opentelemetry-exporter-otlp-proto-http[^;\n]+',
                b'opentelemetry-exporter-otlp-proto-http==0.0.0 ',files[info+'METADATA'])
            elif case == 'unconditional_extra':files[info+'METADATA'] = files[info+'METADATA'].replace(b' ; extra == "otlp"',b'')
            elif case == 'extra_torch':files[info+'METADATA'] = files[info+'METADATA'].replace(b'\n\n',b'\nRequires-Dist: torch==2.11.0\n\n',1)
            elif case == 'extra_name':files[info+'METADATA'] = files[info+'METADATA'].replace(b'Provides-Extra: otlp',b'Provides-Extra: otlp\nProvides-Extra: extra')
            elif case == 'entrypoints':files[info+'entry_points.txt'] = b'[console_scripts]\nakavion = os:system\n'
            elif case == 'wheel_extra':files[info+'WHEEL'] += b'Tag: py3-none-win_amd64\n'
            elif case == 'summary':files[info+'METADATA'] = files[info+'METADATA'].replace(b'Summary: Akavion SDK and command line',b'Summary: Other library')
            self.assertNotEqual(files, original, 'mutation must change its fixture: ' + case)
            self.repack(wheel,files,rebind=case in ('missing_module','readable','stub'))
            with self.subTest(case=case), self.assertRaisesRegex(ValueError,code):verify(wheel,COMMIT)

    def test_native_receipts_architecture_and_completeness(self):
        for case,code in (('hash','native_receipt_mismatch'),('architecture','native_elf_platform_mismatch'),
                           ('missing','incomplete_native_payload'),('malformed','invalid_json_member'),
                           ('abi','invalid_compiled_path'),('readable','native_readable_split_mismatch')):
            wheel=self.wheel(portable=False);files=self.members(wheel)
            if case=='hash':files['akavion_runtime/_native.so'] += b'altered'
            elif case=='architecture':
                for name in files:
                    if name.endswith('.so'):
                        files[name]=files[name][:18]+b'\xb7\x00'+files[name][20:]
                build=json.loads(files['akavion_runtime/cpp-build.json']);build['sha256']=sha(files['akavion_runtime/_native.so'])
                files['akavion_runtime/cpp-build.json']=json.dumps(build).encode()
                compiled=json.loads(files['akavion_runtime/compiled-manifest.json'])
                for record in compiled['entries'].values():record['sha256']=sha(files[record['path']])
                files['akavion_runtime/compiled-manifest.json']=json.dumps(compiled).encode()
            elif case=='missing':
                compiled=json.loads(files['akavion_runtime/compiled-manifest.json']);record=compiled['entries'].pop('akavion/trl.py')
                del files[record['path']];files['akavion_runtime/compiled-manifest.json']=json.dumps(compiled).encode()
            elif case in ('abi','readable'):
                compiled=json.loads(files['akavion_runtime/compiled-manifest.json'])
                record=compiled['entries'].pop('akavion/trl.py');raw=files.pop(record['path'])
                if case=='abi':
                    record['path']='akavion/trl.cpython-311-x86_64-linux-gnu.so'
                    compiled['entries']['akavion/trl.py']=record;files[record['path']]=raw
                    added=record['path']
                else:
                    files['akavion/trl.py']=(ROOT/'python/akavion/trl.py').read_bytes();added='akavion/trl.py'
                receipt=json.loads(files['akavion-0.8.0.dist-info/source-receipt.json'])
                receipt['payload_sha256'][added]=sha(files[added])
                files['akavion-0.8.0.dist-info/source-receipt.json']=json.dumps(receipt).encode()
                files['akavion_runtime/compiled-manifest.json']=json.dumps(compiled).encode()
            else:files['akavion_runtime/cpp-build.json']=b'[]'
            self.repack(wheel,files,rebind=True)
            with self.subTest(case=case), self.assertRaisesRegex(ValueError,code):verify(wheel,COMMIT)


if __name__ == '__main__':
    unittest.main()
