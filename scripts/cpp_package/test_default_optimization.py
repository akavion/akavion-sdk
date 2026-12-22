"""Public decorator selection/ownership contracts, without ML or native binaries.

Routing is replaced at the framework boundary; existing adapter/native suites
remain responsible for actual trainer compatibility and numerical behavior.
"""
from contextlib import ExitStack, contextmanager, redirect_stderr
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))

import akavion
from akavion import cpp
from akavion_runtime import native


TOGGLES = ('rescore_fusion', 'zero_advantage_row_packing',
           'witness_elision', 'fast_weight_sync')


class Selector:
    @staticmethod
    def implementation():
        return 'cpp23'

    @staticmethod
    def local_strategy(selector):
        if selector.lstrip().startswith('{'):
            obj = json.loads(selector)
            assert obj['schema'] == 'akavion.strategy-config.v4'
            options = obj['optimizations']
            assert set(options) == set(TOGGLES)
            assert all(type(value) is bool for value in options.values())
            composition = 'configured_schedule'
        else:
            assert selector in ('local/baseline@1', 'local/composed-exact@1')
            composition = 'baseline' if selector == 'local/baseline@1' else 'composed_exact'
            options = dict(zip(TOGGLES, (False,) * 4 if composition == 'baseline'
                               else (True, True, False, False)))
        return json.dumps(dict(composition=composition, **options))


class Defaults(unittest.TestCase):
    @contextmanager
    def routing(self, adapter):
        """Leave invocation/context selection real; isolate framework installation."""
        @contextmanager
        def route(function, *_args, **_kwargs):
            yield function

        with ExitStack() as stack:
            stack.enter_context(patch.object(native, 'module', return_value=Selector))
            stack.enter_context(patch.object(cpp._Local, 'finish'))
            if adapter in ('auto', 'trl'):
                stack.enter_context(patch('akavion._routing.entrypoint', route))
            elif adapter == 'verl':
                stack.enter_context(patch('akavion.verl.entrypoint', route))
            else:
                stack.enter_context(patch('akavion.' + adapter + '.run',
                                          lambda function, args, kwargs, context: function(*args, **kwargs)))
            yield

    def test_no_strategy_selects_all_four_for_each_adapter_without_credentials(self):
        for adapter in ('auto', 'trl', 'verl', 'skyrl', 'miles', 'slime'):
            with self.subTest(adapter=adapter), tempfile.TemporaryDirectory() as root, \
                    patch.dict(os.environ, {'AKAVION_CONFIG_DIR': root + '/unsigned'}, clear=True), \
                    self.routing(adapter), patch('akavion._transport.Client.verify_access') as verify:
                seen = []

                @akavion.optimize(adapter=adapter, run_dir=Path(root) / 'run')
                def training(value, *, extra):
                    context = akavion.ACTIVE.get()
                    self.assertIsInstance(context, cpp._Local)
                    seen.append(dict(context.plan))
                    return value + extra

                with redirect_stderr(io.StringIO()) as output:
                    self.assertEqual(training(3, extra=4), 7)
                self.assertEqual(len(seen), 1)
                self.assertEqual(seen[0]['composition'], 'configured_schedule')
                self.assertEqual({key: seen[0][key] for key in TOGGLES},
                                 dict.fromkeys(TOGGLES, True))
                self.assertIsNone(akavion.ACTIVE.get())
                verify.assert_not_called()
                self.assertNotIn('optimizations disabled', output.getvalue())

    def test_explicit_local_selection_is_preserved_without_credentials(self):
        custom = dict(schema='akavion.strategy-config.v4', optimizations=dict(
            rescore_fusion=False, zero_advantage_row_packing=True,
            witness_elision=False, fast_weight_sync=False))
        for strategy, expected in (('local/baseline@1', dict.fromkeys(TOGGLES, False)),
                                   ('local/composed-exact@1', dict(zip(TOGGLES, (True, True, False, False)))),
                                   (custom, custom['optimizations'])):
            with self.subTest(strategy=strategy), tempfile.TemporaryDirectory() as root, \
                    patch.dict(os.environ, {'AKAVION_CONFIG_DIR': root + '/unsigned'}, clear=True), \
                    self.routing('trl'):
                @akavion.optimize(strategy=strategy, run_dir=Path(root) / 'run')
                def training():
                    return dict(akavion.ACTIVE.get().plan)

                plan = training()
                self.assertEqual({key: plan[key] for key in TOGGLES}, expected)

    def test_bare_decorator_uses_the_same_default_and_preserves_function_metadata(self):
        with tempfile.TemporaryDirectory() as root, \
                patch.dict(os.environ, {'AKAVION_CONFIG_DIR': root + '/unsigned',
                                        'AKAVION_RUN_DIR': root + '/run'}, clear=True), \
                self.routing('auto'):
            @akavion.optimize
            def training():
                """Customer training entrypoint."""
                return {key: akavion.ACTIVE.get().plan[key] for key in TOGGLES}

            self.assertEqual(training(), dict.fromkeys(TOGGLES, True))
            self.assertEqual(training.__name__, 'training')
            self.assertEqual(training.__doc__, 'Customer training entrypoint.')

    def test_auth_failure_does_not_bypass_selected_local_route(self):
        for adapter in ('trl', 'verl', 'skyrl', 'miles', 'slime'):
            with self.subTest(adapter=adapter), tempfile.TemporaryDirectory() as root, \
                    patch.dict(os.environ, {'AKAVION_CONFIG_DIR': root + '/broken'}, clear=True), \
                    self.routing(adapter), patch('akavion._usage.verify_startup_access',
                        return_value=(False, None, 'api_key_rejected_http_401')):
                @akavion.optimize(strategy='local/composed-exact@1', adapter=adapter,
                                  run_dir=Path(root) / 'run')
                def training():
                    return akavion.ACTIVE.get().plan['composition']

                self.assertEqual(training(), 'composed_exact')


if __name__ == '__main__':
    unittest.main()
