"""Route the decorated entrypoint's TRL constructor without patching TRL classes."""
from contextlib import contextmanager
import builtins
import threading
from types import FunctionType

_LOCK = threading.RLock()


class _Module:
    def __init__(self, module, constructor):
        self._module, self._constructor = module, constructor

    def __getattr__(self, name):
        if name == 'GRPOTrainer':
            return self._constructor
        return getattr(self._module, name)


@contextmanager
def entrypoint(function, adapter, constructor=None):
    """Scope imported aliases and imports in this function to the SDK constructor.

    TRL itself and its class methods remain unchanged, so pin and source guards
    continue checking the upstream implementation. Globals writes and closures
    retain the customer's original namespace. Concurrent decorated invocations
    serialize their small constructor-routing scope.
    """
    if adapter not in ('auto', 'trl'):
        yield function
        return
    # Generic decorated functions remain usable without installing TRL.
    try:
        import trl
        from trl.trainer import grpo_trainer
    except ImportError:
        yield function
        return
    if constructor is None:
        from .trl import GRPOTrainer
    else:
        GRPOTrainer = constructor
    root = grpo_trainer.GRPOTrainer
    namespace = function.__globals__
    original_import = function.__builtins__['__import__']

    def routed_import(name, globals=None, locals=None, fromlist=(), level=0):
        module = original_import(name, globals, locals, fromlist, level)
        if level == 0 and name in ('trl', 'trl.trainer.grpo_trainer'):
            return _Module(module, GRPOTrainer)
        return module

    with _LOCK:
        replaced = {name: value for name, value in namespace.items() if value is root or value is trl
                    or value is grpo_trainer}
        original_builtins = namespace.get('__builtins__', builtins)
        try:
            namespace.update({name: GRPOTrainer if value is root else _Module(value, GRPOTrainer)
                              for name, value in replaced.items()})
            namespace['__builtins__'] = dict(function.__builtins__, __import__=routed_import)
            routed = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
            routed.__kwdefaults__ = function.__kwdefaults__
            namespace['__builtins__'] = original_builtins
            yield routed
        finally:
            namespace['__builtins__'] = original_builtins
            namespace.update(replaced)
