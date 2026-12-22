"""Derived bridge receipt integrity and explicit disclosure-boundary fixtures."""
import ast
import builtins
import copy
import hashlib
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import symtable
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .compiled import DIRECTIVES, READABLE_MODULES, VERL_HELPER, render_verl_bridge, verl_helper_source

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'python'))
from akavion_runtime import native
from akavion_runtime.status import Refusal


def assert_helper_equivalence(test, source, generated):
    """Compare actual derived bodies and signatures under explicit bindings."""
    original = ast.parse(source)
    functions = {n.name: n for n in original.body if isinstance(n, ast.FunctionDef)}
    register = functions['register']
    weight = next(n for n in register.body if isinstance(n, ast.FunctionDef) and n.name == 'weight_digest')
    sync = next(n for n in register.body if isinstance(n, ast.ClassDef) and n.name == 'AkavionSync')
    methods = {n.name: n for n in sync.body if isinstance(n, ast.FunctionDef)}
    python_part = generated.split('cdef object _BINDING_0', 1)[0]
    python_part = '\n'.join(line for line in python_part.splitlines() if not line.startswith('cdef '))
    derived = {n.name: n for n in ast.parse(python_part).body if isinstance(n, ast.FunctionDef)}
    renames = {'_CPP': '_cpp', '_IS_LORA': '_is_lora_adapter_config',
               '_CHECK_WITNESS': '_check_witness_finiteness'}
    class OriginalBindings(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.copy_location(ast.Name(id=renames.get(node.id, node.id), ctx=node.ctx), node)
        def visit_Attribute(self, node):
            node = self.generic_visit(node)
            if isinstance(node.value, ast.Name) and node.value.id == 'upstream':
                node.value = ast.Call(func=ast.Name(id='super', ctx=ast.Load()), args=[], keywords=[])
            return node
    pairs = [(name, functions[name]) for name in ('_is_lora_adapter_config', 'advantage_facts',
             '_check_witness_finiteness', 'execute_packing', 'execute_megatron_packing')]
    pairs += [('_weight_digest', weight)]
    pairs += [('_helper_' + name, methods[name]) for name in
              ('on_init_end', 'on_sample_end', 'on_step_end', '_update_actor')]
    test.assertEqual(set(derived), {name for name, _ in pairs})
    for name, expected in pairs:
        actual = OriginalBindings().visit(copy.deepcopy(derived[name]))
        actual.args.args = [a for a in actual.args.args if a.arg != 'upstream']
        test.assertEqual(ast.dump(actual.args), ast.dump(expected.args), name + ' signature')
        test.assertEqual(ast.dump(ast.Module(body=actual.body, type_ignores=[])),
                         ast.dump(ast.Module(body=expected.body, type_ignores=[])), name + ' body')
        test.assertEqual(ast.dump(actual.returns) if actual.returns else None,
                         ast.dump(expected.returns) if expected.returns else None, name + ' return annotation')
    table = symtable.symtable(python_part, 'derived_helper.py', 'exec')
    declared = {s.get_name() for s in table.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
    referenced = set()
    def collect(scope):
        referenced.update(s.get_name() for s in scope.get_symbols() if s.is_global() and s.is_referenced())
        for child in scope.get_children(): collect(child)
    collect(table)
    test.assertFalse(referenced - declared - set(vars(builtins)) - set(renames),
                     'unbound globals in derived helpers')


class CompiledManifestTests(unittest.TestCase):
    @contextmanager
    def installed(self, root, pinned, **extra):
        modules = {'akavion': SimpleNamespace(__file__=str(root/'akavion/__init__.py'),
                                             __path__=[str(root/'akavion')]),
                   'akavion_runtime': SimpleNamespace(__file__=str(root/'akavion_runtime/__init__.py'),
                                                     __path__=[str(root/'akavion_runtime')]),
                   'akavion_runtime.row_packing': SimpleNamespace(__file__=str(
                       root/'akavion_runtime/row_packing.cpython-312-x86_64-linux-gnu.so')),
                   **extra}
        with patch.dict(sys.modules, modules), \
                patch.object(native, '__file__', str(root/'akavion_runtime/native.py')), \
                patch.object(native, 'module', return_value=SimpleNamespace(source_manifest=lambda: pinned)):
            yield

    def fixture(self, root):
        blobs = {'akavion/__init__.py': b'API', 'akavion_runtime/native.py': b'loader'}
        extension = 'akavion_runtime/row_packing.cpython-312-x86_64-linux-gnu.so'
        blobs[extension] = b'compiled fixture bytes; never imported'
        sha = lambda raw: hashlib.sha256(raw).hexdigest()
        manifest = {'schema': 'akavion.compiled-bridges.v1', 'entries': {
            'akavion_runtime/row_packing.py': {'path': extension, 'sha256': sha(blobs[extension])}}}
        anchor = 'akavion_runtime/compiled-manifest.json'
        blobs[anchor] = json.dumps(manifest).encode()
        for name, raw in blobs.items():
            path = root/name; path.parent.mkdir(exist_ok=True); path.write_bytes(raw)
        pinned = ','.join(name+':'+sha(raw) for name, raw in blobs.items() if name != extension)
        return extension, pinned

    def test_exact_derived_bytes_keep_logical_source_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); extension, pinned = self.fixture(root)
            with self.installed(root, pinned):
                sources = native.source_files()
                self.assertIn('akavion_runtime/row_packing.py', sources)
                self.assertEqual(sources['akavion_runtime/row_packing.py'],
                                 hashlib.sha256((root/extension).read_bytes()).hexdigest())
                for mutation in ('changed_extension', 'extra_source', 'changed_receipt'):
                    with self.subTest(mutation=mutation):
                        old = (root/extension).read_bytes()
                        receipt = root/'akavion_runtime/compiled-manifest.json'
                        old_receipt = receipt.read_bytes()
                        extra = root/'akavion_runtime/row_packing.py'
                        if mutation == 'changed_extension': (root/extension).write_bytes(b'changed')
                        elif mutation == 'extra_source': extra.write_text('leaked')
                        else: receipt.write_text('{}')
                        with self.assertRaises(Refusal): native.source_files()
                        (root/extension).write_bytes(old); receipt.write_bytes(old_receipt)
                        extra.unlink(missing_ok=True)

    def test_shadow_package_and_loaded_extension_origins_refuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); extension,pinned=self.fixture(root)
            with self.installed(root,pinned):
                for name in ('akavion','akavion_runtime','akavion_runtime.row_packing'):
                    with self.subTest(name=name), patch.dict(sys.modules, {
                            name: SimpleNamespace(__file__=str(root/'shadow.py'))}):
                        with self.assertRaises(Refusal): native.source_files()
                with patch.dict(sys.modules, {'akavion': SimpleNamespace(
                        __file__=str(root/'akavion/__init__.py'),
                        __path__=[str(root/'akavion'), str(root/'shadow')])}):
                    with self.assertRaises(Refusal): native.source_files()
            with self.installed(root,pinned, **{'akavion_runtime.row_packing':
                    SimpleNamespace(__file__=str(root/extension))}):
                native.source_files()

    def test_top_level_compiled_bridge_origin_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); _,pinned=self.fixture(root)
            anchor=root/'akavion_runtime/compiled-manifest.json'
            receipt=json.loads(anchor.read_bytes())
            path='akavion_verl_bridge.cpython-312-x86_64-linux-gnu.so'
            raw=b'bridge'; (root/path).write_bytes(raw)
            receipt['entries']['akavion_verl_bridge.py']={'path':path,
                'sha256':hashlib.sha256(raw).hexdigest()}
            anchor.write_text(json.dumps(receipt))
            entries=dict(entry.rsplit(':',1) for entry in pinned.split(','))
            entries['akavion_runtime/compiled-manifest.json']=hashlib.sha256(anchor.read_bytes()).hexdigest()
            pinned=','.join(name+':'+value for name,value in entries.items())
            with self.installed(root,pinned, akavion_verl_bridge=SimpleNamespace(__file__=str(root/'shadow.so'))):
                with self.assertRaises(Refusal): native.source_files()
            with self.installed(root,pinned, akavion_verl_bridge=SimpleNamespace(__file__=str(root/path))):
                native.source_files()
            with self.installed(root,pinned), patch.dict(sys.modules, {'akavion_verl_bridge': None}), \
                    patch.object(native.importlib.util, 'find_spec', return_value=SimpleNamespace(origin=str(root/'shadow.py'))):
                with self.assertRaises(Refusal): native.source_files()
            with self.installed(root,pinned), patch.dict(sys.modules, {'akavion_verl_bridge': None}), \
                    patch.object(native.importlib.util, 'find_spec', return_value=SimpleNamespace(origin=str(root/path))):
                native.source_files()

    def test_readable_custody_bridge_and_private_helper_are_both_anchored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); _,pinned=self.fixture(root)
            anchor=root/'akavion_runtime/compiled-manifest.json'
            receipt=json.loads(anchor.read_bytes())
            helper='_akavion_verl_bridge_impl.cpython-312-x86_64-linux-gnu.so'
            (root/helper).write_bytes(b'compiled helper fixture, not executable')
            receipt['entries'][VERL_HELPER]={'path':helper,
                'sha256':hashlib.sha256((root/helper).read_bytes()).hexdigest()}
            bridge=root/'akavion_verl_bridge.py'; bridge.write_bytes(b'custody trampolines')
            anchor.write_text(json.dumps(receipt))
            entries=dict(entry.rsplit(':',1) for entry in pinned.split(','))
            entries['akavion_runtime/compiled-manifest.json']=hashlib.sha256(anchor.read_bytes()).hexdigest()
            entries[bridge.name]=hashlib.sha256(bridge.read_bytes()).hexdigest()
            pinned=','.join(name+':'+value for name,value in entries.items())
            modules={'akavion_verl_bridge':SimpleNamespace(__file__=str(bridge)),
                     '_akavion_verl_bridge_impl':SimpleNamespace(__file__=str(root/helper))}
            with self.installed(root,pinned,**modules):
                self.assertIn(bridge.name,native.source_files())
                for name in (bridge.name,helper):
                    old=(root/name).read_bytes(); (root/name).write_bytes(b'changed')
                    with self.assertRaises(Refusal): native.source_files()
                    (root/name).write_bytes(old)
                for name in ('akavion_verl_bridge.cpython-312-x86_64-linux-gnu.so',
                             '_akavion_verl_bridge_impl.other.so'):
                    shadow=root/name; shadow.write_bytes(b'shadow')
                    with self.assertRaises(Refusal): native.source_files()
                    shadow.unlink()
                with patch.dict(sys.modules, {'_akavion_verl_bridge_impl':
                        SimpleNamespace(__file__=str(root/'shadow.so'))}):
                    with self.assertRaises(Refusal): native.source_files()

    def test_public_custody_qualnames_and_single_authoritative_helper_body(self):
        rendered=render_verl_bridge(ROOT,'a'*64)
        self.assertNotIn(b'@AKAVION_VERL_HELPER_SHA256@',rendered)
        self.assertLess(len(rendered),65536)
        code=compile(rendered,'installed/akavion_verl_bridge.py','exec',dont_inherit=True)
        def names(node):
            result={node.co_qualname}
            for child in node.co_consts:
                if isinstance(child,type(code)): result.update(names(child))
            return result
        qualified=names(code)
        for name in ('prepare','arm','release','weight_digest','update'):
            self.assertIn('register.<locals>.'+name,qualified)
        for name in ('__init__','_init_resource_pool_mgr','init','on_init_end',
                     'on_sample_end','on_step_end','_compute_old_log_prob','_update_actor','fit'):
            self.assertIn('register.<locals>.AkavionSync.'+name,qualified)
        private=verl_helper_source(ROOT)
        self.assertIn('cdef class _BridgeDispatch:',private)
        self.assertIn('cdef object _BINDING_0 = _weight_digest',private)
        self.assertIn('return _BINDING_3(',private)
        self.assertIn('hasher.update(raw)',private)
        self.assertNotIn(b'hasher.update(raw)',rendered)
        self.assertNotIn(b'optimizer',rendered)
        # A super proxy preserves lazy base-method lookup in the original body;
        # zero-arg super cannot move out of the original class body.
        self.assertNotIn('super()',private)
        for bad in ('A'*64,'a'*63,'../'):
            with self.assertRaises(ValueError): render_verl_bridge(ROOT,bad)

    def test_derived_helpers_preserve_bodies_signatures_and_bound_globals(self):
        source = (ROOT/'cpp/runtime/verl/akavion_verl_bridge.py').read_text()
        assert_helper_equivalence(self, source, verl_helper_source(ROOT))

    def test_helper_equivalence_rejects_literal_rewrites_and_missing_globals(self):
        source = (ROOT/'cpp/runtime/verl/akavion_verl_bridge.py').read_text()
        for expression in (ast.Constant(value='_cpp.literal_must_not_change'),
                           ast.Call(func=ast.Name(id='_new_unbound_helper', ctx=ast.Load()), args=[], keywords=[])):
            tree = ast.parse(source)
            target = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'execute_packing')
            target.body.insert(0, ast.Expr(value=expression))
            changed = ast.unparse(ast.fix_missing_locations(tree))
            with patch.object(Path, 'read_text', return_value=changed):
                generated = verl_helper_source(ROOT)
            with self.assertRaises(AssertionError):
                assert_helper_equivalence(self, changed, generated)

    def test_public_callbacks_do_not_eagerly_resolve_base_attributes(self):
        tree = ast.parse((ROOT/'cpp/runtime/verl/akavion_verl_bridge_public.py').read_text())
        register = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'register')
        sync = next(n for n in register.body if isinstance(n, ast.ClassDef) and n.name == 'AkavionSync')
        methods = {n.name: n for n in sync.body if isinstance(n, ast.FunctionDef)}
        for name in ('on_init_end', 'on_sample_end', 'on_step_end', '_update_actor'):
            with self.subTest(method=name):
                base = type('BaseWithoutCallbacks', (), {})
                dispatch_name = 'update_actor' if name == '_update_actor' else name
                observed = []
                def callback(owner, upstream, *args):
                    observed.append(upstream)
                    return 'fast-path-without-base-callback'
                dispatcher = SimpleNamespace(**{dispatch_name: callback})
                child = ast.ClassDef(name='Child', bases=[ast.Name(id='Base', ctx=ast.Load())],
                    keywords=[], body=[copy.deepcopy(methods[name])], decorator_list=[])
                namespace = dict(Base=base, _dispatch=lambda: dispatcher, __name__='callback_regression')
                exec(compile(ast.fix_missing_locations(ast.Module(body=[child], type_ignores=[])),
                             'public_callback.py', 'exec'), namespace)
                owner = namespace['Child']()
                args = ({}, {}) if name == '_update_actor' else ()
                self.assertEqual(getattr(owner, name)(*args), 'fast-path-without-base-callback')
                self.assertEqual(len(observed), 1)
                self.assertIsInstance(observed[0], super)

    def test_direct_caller_identity_keeps_code_and_instance_ownership(self):
        class Owner:
            def invoke(self, callback):
                return callback('value')
        owner = Owner()
        call = native.with_caller_identity(lambda owned, value: (owned, value),
                                           Owner.invoke.__code__, owner)
        self.assertEqual(owner.invoke(call), (True, 'value'))
        self.assertEqual(Owner().invoke(call), (False, 'value'))
        self.assertEqual(call('value'), (False, 'value'))

    def test_python_semantics_directives_and_readable_surface(self):
        self.assertIn('annotation_typing=False', DIRECTIVES)
        self.assertIn('infer_types=False', DIRECTIVES)
        self.assertIn('cdivision=False', DIRECTIVES)
        self.assertNotIn('akavion_runtime/composed.py', READABLE_MODULES)
        self.assertNotIn('akavion_runtime/rescore_fusion.py', READABLE_MODULES)
        self.assertNotIn('akavion/_skyrl_schedule.py', READABLE_MODULES)
        self.assertNotIn('akavion/_owner_usage.py', READABLE_MODULES)


if __name__ == '__main__':
    unittest.main()
