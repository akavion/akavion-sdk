"""Customer-run, disposable baseline calibration. No optimization or qualification.

The trusted customer factory runs ordinary Python: this is not a sandbox.
Known-site live snapshots and a single factory-file binding detect limited drift;
transitive imports are not bound. Nothing is uploaded.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import inspect
import json
import marshal
import os
from pathlib import Path
import re
import stat
import time
import traceback

from . import __version__, pins, rescore_fusion
from .events import EventLog, sanitize
from .grpo import config_record, fused_lm_head_installed, OFFLINE_ENV
from .observe import Observation, SITES, observed_trainer_class
from .status import Refusal, invalid, require, unsupported


@dataclass(frozen=True)
class ProfileInputs:
    """Fresh components and GRPOConfig kwargs. Akavion owns trainer construction."""
    model: object
    processing_class: object
    train_dataset: object
    reward_funcs: tuple
    grpo_config: Mapping
    peft_config: object = None
    eval_dataset: object = None


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_private(path, value, limit=16 * 2**20):
    data = json.dumps(sanitize(value), sort_keys=True, separators=(',', ':'),
                      allow_nan=False, default=str).encode()
    require(len(data) <= limit, unsupported('profile_local_budget_exceeded'))
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise
    return digest(data)


def live_snapshot(trl, torch, Trainer):
    """Function and code identities at known sites only; no transitive attestation."""
    targets = [(trl, 'GRPOTrainer'), (trl, 'GRPOConfig')]
    targets += [(trl.GRPOTrainer, name) for name in ('__init__', *SITES)]
    targets += [(Trainer, name) for name in ('__init__', 'train', '_inner_training_loop', 'training_step',
                                            '_maybe_log_save_evaluate', '_save_checkpoint')]
    targets += [(torch, name) for name in ('is_grad_enabled', 'isfinite', 'stack')]
    targets += [(torch.cuda, name) for name in ('synchronize', 'reset_peak_memory_stats',
                                               'max_memory_allocated', 'max_memory_reserved')]
    targets += [(torch.nn.Module, '__call__')]
    from accelerate import Accelerator
    targets += [(Accelerator, 'clip_grad_norm_')]
    if pins.installed_version('vllm') is not None:
        from trl.generation.vllm_generation import VLLMGeneration
        targets += [(VLLMGeneration, name) for name in ('__init__', 'generate', 'sync_weights')]
    snapshot = []
    for obj, name in targets:
        value = getattr(obj, name)
        chain = []
        while value is not None:
            chain.append((value, getattr(value, '__code__', None)))
            value = getattr(value, '__wrapped__', None)
        snapshot.append((obj, name, tuple(chain)))
    return snapshot


def check_snapshot(snapshot):
    for obj, name, chain in snapshot:
        value = getattr(obj, name)
        for function, code in chain:
            require(value is function and getattr(value, '__code__', None) is code,
                    unsupported('live_backend_modified', f'{getattr(obj, "__name__", type(obj).__name__)}.{name}'))
            value = getattr(value, '__wrapped__', None)
        require(value is None, unsupported('live_backend_modified', f'{getattr(obj, "__name__", type(obj).__name__)}.{name}'))


def load_factory(path, expected):
    data = path.read_bytes()
    require(len(data) <= 2**20 and digest(data) == expected, invalid('factory_source_changed'))
    namespace = {'__name__': 'akavion_customer_factory', '__file__': str(path), '__builtins__': __builtins__}
    try:
        exec(compile(data, str(path), 'exec'), namespace)
        build = namespace.get('build')
        require(inspect.isfunction(build) and not inspect.signature(build).parameters, invalid('factory_contract'))
        return build()
    except Refusal:
        raise
    except BaseException:
        traceback.print_exc()
        raise invalid('factory_exception') from None


def validate_inputs(inputs):
    from peft import PeftConfig, PeftModel
    from transformers import PreTrainedModel, PreTrainedTokenizerBase
    require(type(inputs) is ProfileInputs, invalid('factory_contract'))
    require(isinstance(inputs.model, (PreTrainedModel, PeftModel))
            and isinstance(inputs.processing_class, PreTrainedTokenizerBase)
            and type(inputs.reward_funcs) is tuple and 1 <= len(inputs.reward_funcs) <= 16
            and all(inspect.isfunction(f) for f in inputs.reward_funcs)
            and isinstance(inputs.grpo_config, Mapping)
            and (inputs.peft_config is None or isinstance(inputs.peft_config, PeftConfig)),
            invalid('factory_contract'))
    require(all(isinstance(k, str) for k in inputs.grpo_config), invalid('factory_contract'))
    devices = set(str(v) for v in getattr(inputs.model, 'hf_device_map', {}).values())
    require(len(devices) <= 1, unsupported('model_dispatch_unsupported'))


def callback_policy():
    """Capture known default bindings before loading customer code; not a sandbox."""
    from transformers import trainer as backend
    from transformers.trainer_callback import DefaultFlowCallback, ProgressCallback, PrinterCallback
    from trl.trainer.callbacks import SyncRefModelCallback
    return dict(backend=backend, defaults=backend.DEFAULT_CALLBACKS,
                contents=tuple(backend.DEFAULT_CALLBACKS), progress=backend.DEFAULT_PROGRESS_CALLBACK,
                allowed=frozenset((DefaultFlowCallback, ProgressCallback, PrinterCallback, SyncRefModelCallback)))


def check_callbacks(policy, trainer=None):
    backend = policy['backend']
    require(backend.DEFAULT_CALLBACKS is policy['defaults']
            and tuple(backend.DEFAULT_CALLBACKS) == policy['contents']
            and backend.DEFAULT_PROGRESS_CALLBACK is policy['progress'], unsupported('live_backend_modified'))
    if trainer is not None:
        require(all(type(cb) in policy['allowed'] for cb in trainer.callback_handler.callbacks),
                unsupported('profile_callbacks_unsupported'))


def custom_module_forward(module, roots, provenance=None):
    """Conservative provenance of each resolved forward, including decorator chains.

    A trusted factory can forge Python metadata. These observations are limited
    drift checks, never authentication of a module's implementation.
    """
    def supported(name):
        return name.startswith(('transformers.models.', 'torch.nn.', 'peft.'))
    if not supported(type(module).__module__):
        return True
    owner = next((cls for cls in type(module).__mro__ if 'forward' in vars(cls)), None)
    forward = getattr(type(module), 'forward', None)
    seen = set()
    while forward is not None:
        if (id(forward) in seen or owner is None
                or getattr(forward, '__module__', '') != owner.__module__
                or not supported(getattr(forward, '__module__', ''))):
            return True
        seen.add(id(forward))
        code = getattr(forward, '__code__', None)
        if code is None:
            return True
        # `provenance` memoizes the filesystem verdict per co_filename for ONE
        # scan with fixed roots (semantic_facts); every scan re-resolves, so a
        # file retargeted between checks is seen by the next check.
        inside = None if provenance is None else provenance.get(code.co_filename)
        if inside is None:
            inside = any(Path(code.co_filename).resolve().is_relative_to(root) for root in roots)
            if provenance is not None:
                provenance[code.co_filename] = inside
        if not inside:
            return True
        forward = getattr(forward, '__wrapped__', None)
    return False


def semantic_facts(model, *, strict=False):
    import peft, torch, transformers
    from peft import PeftModel
    from torch.nn.modules import module as module_globals
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    builtin = type(base).__module__.startswith('transformers.models.')
    custom = not builtin or (isinstance(model, PeftModel) and not type(model).__module__.startswith('peft.'))
    roots = tuple(Path(package.__file__).resolve().parent for package in (transformers, torch, peft))
    provenance = {}  # per-scan only; see custom_module_forward
    hook_slots = BASELINE_HOOK_SLOTS
    for module in model.modules():
        custom |= (custom_module_forward(module, roots, provenance) or 'forward' in module.__dict__
                   or any(bool(getattr(module, name, {})) for name in
                    hook_slots))
    custom |= any(bool(value) for name, value in vars(module_globals).items()
                  if name.startswith('_global_') and 'hook' in name and isinstance(value, dict))
    # Baseline preserves main's config reads too. Composed serializes a shared
    # object once per scan; a later check still reads its current contents.
    if strict:
        configs, seen_configs = [], set()
        for module in model.modules():
            config = getattr(module, 'config', None)
            if hasattr(config, 'to_dict') and id(config) not in seen_configs:
                seen_configs.add(id(config))
                configs.append(config.to_dict())
    else:
        values = [getattr(module, 'config', None) for module in model.modules()]
        configs = [config.to_dict() for config in values if hasattr(config, 'to_dict')]
    def routing(value):
        if isinstance(value, dict):
            return any((('expert' in str(k) or 'router' in str(k)) and isinstance(v, (bool, int, float)) and v > 0)
                       or routing(v) for k, v in value.items())
        return False
    return dict(custom_forward_semantics=bool(custom), builtin=builtin,
                architecture='moe' if any(routing(c) for c in configs) else 'dense',
                stochastic_forward=rescore_fusion.stochastic_forward(model)
                or any(rescore_fusion.random_config_values(c) for c in configs))


BASELINE_HOOK_SLOTS = ('_forward_hooks', '_forward_pre_hooks', '_backward_hooks', '_backward_pre_hooks')
MODEL_HOOK_OPTION_SLOTS = ('_forward_hooks_with_kwargs', '_forward_hooks_always_called',
                           '_forward_pre_hooks_with_kwargs')

MODEL_HOOK_SLOTS = ('_forward_hooks', '_forward_pre_hooks', '_backward_hooks', '_backward_pre_hooks',
                    '_state_dict_pre_hooks', '_state_dict_hooks',
                    '_load_state_dict_pre_hooks', '_load_state_dict_post_hooks')

# These caches contain package code/classes only, never customer models. Source is
# compiled, not executed, to validate a canonical callable before capturing its
# live identity. This also rejects an already patched class on the first scan.
_PACKAGE_CODE = {}
_CANONICAL_FORWARDS = {}
_CANONICAL_CALLS = {}
MODULE_CALL_METHODS = ('__call__', '_wrapped_call_impl', '_call_impl')


def execution_binding(value, seen=None):
    """Detached, comparable execution identities; never retain mutable closure cells.

    Unknown objects bind by identity. Model/config contents have their separate
    existing bindings. Autocast's transient enter/exit bookkeeping is excluded.
    """
    from types import FunctionType, MethodType
    if seen is None:
        seen = set()
    if type(value) in (type(None), bool, int, float, str):
        return (type(value), repr(value))
    if id(value) in seen:
        return ('reference', id(value))
    seen.add(id(value))
    if type(value) is MethodType:
        return ('method', id(value.__self__), execution_binding(value.__func__, seen))
    if type(value) is FunctionType:
        closure = []
        for cell in value.__closure__ or ():
            try:
                item = execution_binding(cell.cell_contents, seen)
            except ValueError:
                item = ('empty_cell',)
            closure.append(item)
        return ('function', id(value), id(value.__code__), id(value.__globals__),
                execution_binding(value.__defaults__, seen), execution_binding(value.__kwdefaults__, seen),
                tuple(closure), execution_binding(getattr(value, '__wrapped__', None), seen))
    if type(value) in (tuple, list):
        return (type(value), tuple(execution_binding(v, seen) for v in value))
    if type(value) is dict:
        return ('dict', tuple((execution_binding(k, seen), execution_binding(v, seen)) for k, v in value.items()))
    # Avoid importing heavy packages on synthetic cadence tests. These objects
    # occur only inside an already imported Accelerate/PyTorch wrapper chain.
    import sys
    operations = sys.modules.get('accelerate.utils.operations')
    amp = sys.modules.get('torch.amp.autocast_mode')
    if operations is not None and type(value) is operations.ConvertOutputsToFp32:
        return ('convert', id(value), execution_binding(value.model_forward, seen),
                execution_binding(value.__wrapped__, seen), execution_binding(type(value).__call__, seen))
    if amp is not None and type(value) is amp.autocast:
        return ('autocast', id(value), tuple((name, execution_binding(getattr(value, name, None), seen))
                for name in ('device', 'fast_dtype', '_enabled', '_cache_enabled')),
                execution_binding(type(value).__enter__, seen), execution_binding(type(value).__exit__, seen))
    return ('object', id(type(value)), id(value))


def global_hook_binding():
    from collections import OrderedDict
    import sys
    module_globals = sys.modules.get('torch.nn.modules.module')
    if module_globals is None:
        return ()
    return tuple((name, id(type(value)), id(value),
                  tuple((key, execution_binding(hook)) for key, hook in value.items())
                  if type(value) in (dict, OrderedDict) else execution_binding(value))
                 for name, value in vars(module_globals).items()
                 if name.startswith('_global_') and 'hook' in name)


def package_function(function):
    import importlib
    from types import CodeType, FunctionType
    if type(function) is not FunctionType:
        return False
    namespace = function.__globals__
    name = namespace.get('__name__', '')
    if not name.startswith(('transformers.', 'torch.', 'peft.', 'trl.', 'accelerate.')):
        return False
    defining = importlib.import_module(name)
    if namespace is not vars(defining):
        return False
    root = Path(importlib.import_module(name.split('.')[0]).__file__).resolve().parent
    path = Path(function.__code__.co_filename).resolve()
    if not path.is_relative_to(root) or path != Path(defining.__file__).resolve():
        return False
    if path not in _PACKAGE_CODE:
        # Validate against the installed source, not a filename asserted by
        # customer code. All nested code objects are indexed, not executed.
        compiled = compile(path.read_bytes(), function.__code__.co_filename, 'exec', dont_inherit=True)
        codes = []
        def collect(code):
            codes.append(code)
            for child in code.co_consts:
                if isinstance(child, CodeType):
                    collect(child)
        collect(compiled)
        _PACKAGE_CODE[path] = tuple(codes)
    if not any(function.__code__ == code for code in _PACKAGE_CODE[path]):
        return False
    return True


def canonical_package_class(value):
    name = value.__module__
    if not name.startswith(('transformers.models.', 'transformers.modeling_layers', 'torch.nn.', 'peft.')):
        return False
    import sys
    current = sys.modules.get(name)
    for part in value.__qualname__.split('.'):
        current = getattr(current, part, None)
    return current is value


def canonical_model_forward(cls):
    """Resolve canonical package classes and bind their original forward execution.

    A forged class or function cannot authorize itself with its filename/module.
    The imported canonical object, its defining globals and original source code
    must agree before its immutable execution description is cached.
    """
    from types import FunctionType

    if not canonical_package_class(cls):
        return None
    owner = next((base for base in cls.__mro__ if 'forward' in vars(base)), None)
    if owner is None or not canonical_package_class(owner):
        return None
    fn = vars(owner)['forward']
    if cls in _CANONICAL_FORWARDS:
        expected, binding = _CANONICAL_FORWARDS[cls]
        return fn if fn is expected and execution_binding(fn) == binding else None
    current, seen = fn, set()
    while current is not None:
        if type(current) is not FunctionType or id(current) in seen:
            return None
        seen.add(id(current))
        if not package_function(current):
            return None
        current = getattr(current, '__wrapped__', None)
    _CANONICAL_FORWARDS[cls] = fn, execution_binding(fn)
    return fn


def module_call_binding(cls):
    """Resolve each special call method once per class, not once per module."""
    return tuple((name, next((base for base in cls.__mro__ if name in vars(base)), None),
                  execution_binding(getattr(cls, name, None))) for name in MODULE_CALL_METHODS)


def canonical_model_calls(cls):
    from types import FunctionType
    from torch.nn import Module
    if not canonical_package_class(cls):
        return False
    binding = module_call_binding(cls)
    if cls in _CANONICAL_CALLS:
        return binding == _CANONICAL_CALLS[cls]
    for name, owner, _ in binding:
        fn = getattr(cls, name, None)
        # Module.__call__ is the pinned alias of _wrapped_call_impl. Other
        # overrides must come from that owner's own source definition.
        expected = '_wrapped_call_impl' if owner is Module and name == '__call__' else name
        if (owner is None or not canonical_package_class(owner) or type(fn) is not FunctionType
                or fn.__code__.co_qualname != owner.__qualname__ + '.' + expected
                or fn.__defaults__ is not None or fn.__kwdefaults__ is not None
                or not package_function(fn)):
            return False
        if fn.__code__.co_freevars:
            if (fn.__code__.co_freevars != ('__class__',) or fn.__closure__ is None
                    or len(fn.__closure__) != 1 or fn.__closure__[0].cell_contents is not owner):
                return False
    _CANONICAL_CALLS[cls] = binding
    return True


def module_shadow_binding(module, class_names):
    return tuple((name, id(value), getattr(value, '__code__', None))
                 for name, value in vars(module).items() if name != 'forward' and name in class_names)


def callable_class_names(cls):
    return frozenset(name for base in cls.__mro__ for name, value in vars(base).items() if callable(value))


def tensor_attachment_binding(model):
    """Registered tensor identities and hook counts; no tensor data or deep copies."""
    def hooks(tensor, slot):
        registry = getattr(tensor, slot, None)
        return (id(type(registry)), id(registry), len(registry) if registry is not None else 0)
    return tuple((kind, name, type(tensor), id(tensor), hooks(tensor, '_backward_hooks'),
                  hooks(tensor, '_post_accumulate_grad_hooks'))
                 for kind, tensors in (('parameter', model.named_parameters()), ('buffer', model.named_buffers()))
                 for name, tensor in tensors)


def check_tensor_attachments(model):
    from collections import OrderedDict
    import torch
    for kind, name, cls, identity, backward, post in tensor_attachment_binding(model):
        require(cls is (torch.nn.Parameter if kind == 'parameter' else torch.Tensor)
                and all(type_id in (id(type(None)), id(dict), id(OrderedDict)) and count == 0
                        for type_id, _, count in (backward, post)),
                unsupported('model_attachment_unsupported'))


def capture_model_forwards(model):
    # Called before trainer construction; later class-method edits cannot become
    # the authority for their own train-begin admission.
    for module in model.modules():
        canonical_model_forward(type(module))
        canonical_model_calls(type(module))


def hook_registry_binding(module, slots):
    """Snapshot registry identity and ordered entries without retaining mappings."""
    result = []
    for slot in slots:
        registry = getattr(module, slot, None)
        entries = tuple((key, value, getattr(value, '__code__', None))
                        for key, value in registry.items()) if registry else ()
        result.append((slot, id(type(registry)), id(registry), entries))
    return tuple(result)


def removable_handle_binding(handle):
    """Authenticate forward-hook removal and detach its executable/control state."""
    import weakref
    from types import MethodType
    from torch.utils.hooks import RemovableHandle
    remove = getattr(handle, 'remove', None)
    primary = getattr(handle, 'hooks_dict_ref', None)
    extras = getattr(handle, 'extra_dict_ref', None)
    refs = (primary, *extras) if type(extras) is tuple else (primary, extras)
    valid_refs = (type(extras) is tuple and len(extras) == 2
                  and all(type(ref) is weakref.ReferenceType and ref.__callback__ is None for ref in refs))
    valid = (type(handle) is RemovableHandle and type(getattr(handle, 'id', None)) is int
             and type(remove) is MethodType
             and remove.__self__ is handle and remove.__func__ is RemovableHandle.remove and valid_refs)
    state = (valid, id(type(handle)), execution_binding(getattr(handle, 'id', None)),
             execution_binding(remove), tuple((id(ref), id(ref())) if type(ref) is weakref.ReferenceType
             else ('invalid', execution_binding(ref)) for ref in refs))
    return valid, state


def neftune_binding(trainer):
    """Bind NEFTune's embedding, registration and noise configuration in memory."""
    configured = getattr(trainer.args, 'neftune_noise_alpha', None)
    actual = getattr(trainer, 'neftune_noise_alpha', None)
    handle = getattr(trainer, 'neftune_hook_handle', None)
    if configured is None and actual is None and handle is None:
        return None
    embedding = trainer.model.get_input_embeddings()
    registry = getattr(handle, 'hooks_dict_ref', lambda: None)()
    return (id(embedding), execution_binding(configured), execution_binding(actual),
            execution_binding(getattr(embedding, 'neftune_noise_alpha', None)),
            id(handle), getattr(handle, 'id', None), id(registry),
            execution_binding(registry.get(handle.id)) if registry is not None else None,
            removable_handle_binding(handle)[1])


def check_model_attachments(model, *, trainer=None, strict=True):
    """Admit only the pinned construction wrappers, including their actual callees.

    This is a narrow Python provenance check, not a sandbox against a process
    owner modifying installed packages or constructing arbitrary code objects.
    Run at train begin, after framework preparation and customer init callbacks.
    """
    # Baseline executes the customer's algorithm and retains main's admission
    # policy. Composed needs deterministic, microbatch-invariant model execution.
    if not strict:
        return
    import accelerate, peft, torch, transformers, trl
    from types import CodeType, FunctionType, MethodType
    from accelerate.utils.operations import ConvertOutputsToFp32, convert_outputs_to_fp32
    from torch.amp.autocast_mode import autocast, autocast_decorator
    from transformers import PreTrainedModel
    from trl.trainer.utils import add_fused_lm_head
    from torch.nn.modules import module as module_globals

    def pinned_code(parent, package, relative, qualname):
        require(package_function(parent), unsupported('model_attachment_unsupported'))
        code = parent.__code__
        root = Path(package.__file__).resolve().parent
        path = (root / relative).resolve()
        require(path.is_relative_to(root) and Path(code.co_filename).resolve() == path
                and code.co_qualname == qualname,
                unsupported('model_attachment_unsupported'))
        return code

    def nested_code(parent, package, relative, qualname, child):
        code = pinned_code(parent, package, relative, qualname)
        matches = [c for c in code.co_consts if isinstance(c, CodeType) and c.co_name == child]
        require(len(matches) == 1, unsupported('model_attachment_unsupported'))
        return matches[0]

    fused = nested_code(add_fused_lm_head, trl, 'trainer/utils.py', 'add_fused_lm_head', '_fused_forward')
    grad = nested_code(PreTrainedModel.enable_input_require_grads, transformers, 'modeling_utils.py',
                       'PreTrainedModel.enable_input_require_grads', 'make_inputs_require_grads')
    convert = nested_code(convert_outputs_to_fp32, accelerate, 'utils/operations.py',
                          'convert_outputs_to_fp32', 'forward')
    cast = nested_code(autocast_decorator, torch, 'amp/autocast_mode.py',
                       'autocast_decorator', 'decorate_autocast')

    neftune_registration = None
    if trainer is not None:
        import math
        from transformers import Trainer
        from transformers.trainer_utils import neftune_post_forward_hook
        from torch.utils.hooks import RemovableHandle
        configured = getattr(trainer.args, 'neftune_noise_alpha', None)
        actual = getattr(trainer, 'neftune_noise_alpha', None)
        if configured is not None or actual is not None:
            require(type(configured) in (int, float) and type(actual) in (int, float)
                    and math.isfinite(configured) and configured >= 0 and actual == configured,
                    unsupported('model_attachment_unsupported'))
            embedding = model.get_input_embeddings()
            alpha = getattr(embedding, 'neftune_noise_alpha', None)
            handle = getattr(trainer, 'neftune_hook_handle', None)
            pinned_code(neftune_post_forward_hook, transformers, 'trainer_utils.py', 'neftune_post_forward_hook')
            pinned_code(RemovableHandle.remove, torch, 'utils/hooks.py', 'RemovableHandle.remove')
            require(Trainer._activate_neftune.__globals__['neftune_post_forward_hook'] is neftune_post_forward_hook
                    and neftune_post_forward_hook.__defaults__ is None
                    and neftune_post_forward_hook.__kwdefaults__ is None
                    and neftune_post_forward_hook.__closure__ is None
                    and type(handle) is RemovableHandle
                    and removable_handle_binding(handle)[0]
                    and RemovableHandle.remove.__defaults__ is None
                    and RemovableHandle.remove.__kwdefaults__ is None
                    and RemovableHandle.remove.__closure__ is None
                    and handle.hooks_dict_ref() is embedding._forward_hooks
                    and all(ref() is registry for ref, registry in zip(handle.extra_dict_ref,
                        (embedding._forward_hooks_with_kwargs, embedding._forward_hooks_always_called)))
                    and embedding._forward_hooks.get(handle.id) is neftune_post_forward_hook
                    and type(alpha) in (int, float) and alpha == configured,
                    unsupported('model_attachment_unsupported'))
            neftune_registration = (embedding, handle.id, neftune_post_forward_hook)

    def cells(function):
        return dict(zip(function.__code__.co_freevars,
                        (c.cell_contents for c in function.__closure__ or ())))

    def function(value, bound, module):
        if bound:
            if type(value) is not MethodType or value.__self__ is not module:
                return None
            value = value.__func__
        return value if type(value) is FunctionType else None

    def original(value, bound, module):
        fn = function(value, bound, module)
        base = canonical_model_forward(type(module))
        if base is None:
            return False
        if fn is base:
            return True
        # TRL's __wrapped__ points at the CLASS forward, but its executable
        # closure calls original_forward. Check both; unwrap alone misses hooks.
        return (fn is not None and fn.__code__ is fused
                and fn.__globals__ is add_fused_lm_head.__globals__
                and fn.__defaults__ is None
                and type(fn.__kwdefaults__) is dict
                and set(fn.__kwdefaults__) == {'fused_lm_head', 'labels', 'shift_labels',
                                               'num_items_in_batch', 'support_ids', 'score_ids'}
                and all(type(name) is str and value is (False if name == 'fused_lm_head' else None)
                        for name, value in fn.__kwdefaults__.items())
                and valid_fused_cells(fn, module)
                and getattr(fn, '__wrapped__', None) is base
                and function(cells(fn).get('original_forward'), True, module) is base)

    def valid_fused_cells(fn, module):
        values = cells(fn)
        text = module.config.get_text_config()
        scale = getattr(text, 'logit_scale', None)
        if scale is None:
            scale = getattr(text, 'output_multiplier', None)
        if scale is None:
            scale = getattr(text, 'lm_head_multiplier', None)
        if scale is None and getattr(text, 'logits_scaling', None) is not None:
            scale = text.logits_scaling if text.model_type == 'hyperclovax' else 1 / text.logits_scaling
        scale = 1.0 if scale is None else scale
        softcap = getattr(text, 'final_logit_softcapping', None)
        outputs = values.get('outputs')
        expected = (trainer is None or (values.get('temperature') == trainer.temperature
                    and values.get('cast_lm_head_to_fp32') is trainer.args.cast_lm_head_to_fp32
                    and outputs == ('log_probs', 'entropy')))
        return (expected and values.get('text_config') is text
                and type(values.get('backbone_attr')) is str
                and values.get('backbone_attr') == ('model' if text is not module.config else 'base_model')
                and type(values.get('cast_lm_head_to_fp32')) is bool
                and type(values.get('temperature')) in (int, float) and values['temperature'] > 0
                and type(values.get('logit_scale')) in (int, float) and values['logit_scale'] == scale
                and type(values.get('final_logit_softcapping')) in (type(None), int, float)
                and values['final_logit_softcapping'] == softcap
                and type(outputs) is tuple and all(type(v) is str and v in
                    ('log_probs', 'entropy', 'log_sum_sq_probs', 'mean_logits', 'is_top1') for v in outputs))

    def allowed_forward(module):
        value = module.forward
        if original(value, True, module):
            return True
        fn = function(value, True, module)
        if (fn is None or fn.__code__ is not convert
                or fn.__globals__ is not convert_outputs_to_fp32.__globals__
                or fn.__defaults__ is not None or fn.__kwdefaults__ is not None):
            return False
        converter = cells(fn).get('model_forward')
        if (type(converter) is not ConvertOutputsToFp32
                or getattr(fn, '__wrapped__', None) is not converter):
            return False
        pinned_code(ConvertOutputsToFp32.__call__, accelerate, 'utils/operations.py', 'ConvertOutputsToFp32.__call__')
        for name in ('__enter__', '__exit__'):
            pinned_code(getattr(autocast, name), torch, 'amp/autocast_mode.py', 'autocast.' + name)
        inner = converter.model_forward
        if (type(inner) is not FunctionType or inner.__code__ is not cast
                or inner.__globals__ is not autocast_decorator.__globals__
                or inner.__defaults__ is not None or inner.__kwdefaults__ is not None
                or getattr(converter, '__wrapped__', None) is not inner):
            return False
        closure = cells(inner)
        target = closure.get('func')
        return (type(closure.get('autocast_instance')) is autocast
                and getattr(inner, '__wrapped__', None) is target
                and original(target, False, module))

    modules = tuple(model.modules())
    # Repeated pinned registrations are legitimate (PEFT and TRL can each add
    # one). Transformers retains only the most recent removable handle.
    grad_hooks = set()
    for module in modules:
        if isinstance(module, PreTrainedModel):
            grad_hooks.add(id(module.get_input_embeddings()))
    roots = tuple(Path(p.__file__).resolve().parent for p in (transformers, torch, peft))
    provenance = {}
    calls, class_names = {}, {}
    hook_slots = MODEL_HOOK_SLOTS + MODEL_HOOK_OPTION_SLOTS
    from collections import OrderedDict
    for module in modules:
        cls = type(module)
        if cls not in calls:
            calls[cls] = canonical_model_calls(cls)
            class_names[cls] = callable_class_names(cls)
        require(calls[cls] and getattr(module, '_compiled_call_impl', None) is None
                and not module_shadow_binding(module, class_names[cls]),
                unsupported('model_attachment_unsupported'))
        require(all(type(getattr(module, slot, None)) is OrderedDict for slot in hook_slots)
                and type(getattr(module, '_is_full_backward_hook', None)) in (type(None), bool),
                unsupported('model_attachment_unsupported'))
        require(not custom_module_forward(module, roots, provenance) and allowed_forward(module),
                unsupported('model_attachment_unsupported'))
        for slot in hook_slots:
            for key, hook in getattr(module, slot, {}).items():
                neftune = (neftune_registration is not None and module is neftune_registration[0]
                           and slot == '_forward_hooks' and key == neftune_registration[1]
                           and hook is neftune_registration[2])
                require(neftune or (slot == '_forward_hooks' and id(module) in grad_hooks
                        and type(hook) is FunctionType and hook.__code__ is grad
                        and hook.__globals__ is PreTrainedModel.enable_input_require_grads.__globals__
                        and hook.__defaults__ is None and hook.__kwdefaults__ is None
                        and hook.__closure__ is None and not hasattr(hook, '__wrapped__')),
                        unsupported('model_attachment_unsupported'))
    require(all((type(value) in (type(None), bool) if name == '_global_is_full_backward_hook'
                 else type(value) is OrderedDict and not value)
                for name, value in vars(module_globals).items()
                if name.startswith('_global_') and 'hook' in name),
            unsupported('model_attachment_unsupported'))
    check_tensor_attachments(model)


def bucket(count):
    return max(0, int(count).bit_length() - 1)


def candidate_startup(trainer, observation, facts, profile_id, setup):
    import torch
    from peft import PeftModel
    a, model = trainer.args, trainer.model
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    family = getattr(base.config, 'model_type', 'other')
    if family not in ('qwen2', 'qwen3', 'llama', 'mistral', 'gemma'):
        family = 'other'
    peft = 'none'
    rank = None
    if isinstance(model, PeftModel):
        peft = 'preloaded'
        configs = getattr(model, 'peft_config', {})
        ranks = [getattr(c, 'r', None) for c in configs.values()]
        if ranks and all(isinstance(r, int) and r > 0 for r in ranks):
            peft, rank = 'lora', bucket(max(ranks))
    reasons = rescore_fusion.static_reasons(trainer, type(trainer).__mro__[1])
    blockers = {name: name in reasons for name in ('unrecognized_trainer_source', 'stochastic_forward',
        'no_engine_mismatch_correction', 'misaligned_generation', 'unsupported_loss_type', 'unknown_ratio_mode', 'multi_process')}
    blockers['stochastic_forward'] |= facts['stochastic_forward']
    kind = 'cuda' if observation.cuda else 'cpu'
    cuda_model = 'not_applicable'
    visible = 0
    if observation.cuda:
        visible = torch.cuda.device_count()
        name = torch.cuda.get_device_name(trainer.accelerator.device).lower().replace('-', '_').replace(' ', '_')
        cuda_model = {'nvidia_a100_sxm4_40gb': 'a100_sxm4_40gb', 'nvidia_a100_sxm4_80gb': 'a100_sxm4_80gb',
                      'nvidia_h100_80gb_hbm3': 'h100_sxm5_80gb', 'nvidia_l4': 'l4'}.get(name, 'other')
    return dict(schema='akavion.profile-summary.v1', profile_id=profile_id, created_at=int(time.time()),
        source='runtime_observation', evidence='baseline_prefix_observed', attestation='self_reported', framework='trl_grpo',
        stack=dict(python='3.12', trl='def29c3', torch='2.11.0', transformers='4.56.2', peft='0.17.1',
                   accelerate='1.11.0', vllm='0.23.0' if a.use_vllm else 'absent', runtime=__version__),
        device=dict(kind=kind, cuda_model=cuda_model, visible_devices=visible, physical_identity='not_observed'),
        lifecycle=dict(mode='disposable_calibration', start='factory_inputs_fresh_trainer_state',
            warmup_steps=observation.warmup, window_steps=observation.window, horizon_steps=trainer.state.max_steps,
            cycle_steps=observation.cycle, stopped_at='cycle_boundary', model_saved=False, resumable=False,
            discarded_steps=observation.warmup+observation.window, child_wall_us=0, exit='complete',
            cleanup=dict(scope='process_group_only', term_attempted=False, term_result='not_attempted', kill_attempted=False,
                         kill_result='not_attempted', forwarded_signal='none', forwarded_result='not_attempted')),
        geometry={k: getattr(a, k) for k in ('num_generations', 'per_device_train_batch_size',
            'gradient_accumulation_steps', 'steps_per_generation', 'num_iterations', 'generation_batch_size',
            'max_completion_length')} | dict(max_prompt_length_set=getattr(a, 'max_prompt_length', None) is not None),
        method=dict(loss_type=a.loss_type, beta_zero=a.beta == 0, use_vllm=a.use_vllm,
            vllm_mode='colocate' if a.use_vllm else 'none', is_correction=bool(a.vllm_importance_sampling_correction),
            is_mode=a.vllm_importance_sampling_mode if a.use_vllm else 'not_applicable',
            is_level=a.importance_sampling_level, entropy_bonus=bool(a.entropy_coef != 0 or a.use_adaptive_entropy),
            precision='bf16' if a.bf16 else 'fp16' if a.fp16 else 'fp32', peft=peft, lora_rank_log2=rank,
            gradient_checkpointing=a.gradient_checkpointing, loss_kernel='liger' if a.use_liger_kernel else 'trl_default',
            **({'weight_sync': 'peft_out_of_place'}
               if getattr(trainer, '_akavion_weight_sync_mode', None) == 'peft_out_of_place' else {})),
        model=dict(architecture=facts['architecture'], family=family,
            params_log2=bucket(sum(p.numel() for p in model.parameters())),
            trainable_params_log2=bucket(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            **{'class': 'transformers_builtin' if facts['builtin'] else 'custom'}),
        observed=dict(fused_lm_head_installed=fused_lm_head_installed(trainer),
            custom_forward_semantics=facts['custom_forward_semantics'], rescore_pass_ran=observation.census.rescore,
            reference_pass_ran=observation.census.reference, rescore_fusion_blockers=blockers),
        timing={}, memory={}, rows={}, lengths={})



def candidate(trainer, observation, facts, profile_id, setup):
    # Static metadata and source-derived reasons were captured before training.
    from copy import deepcopy
    result = deepcopy(observation.static_profile)
    timing = observation.clock.report(unavailable=() if result['method']['use_vllm'] else ('weight_sync',))
    steps = sorted(x // 1000 for x in observation.steps)
    timing.update(mode=observation.mode, clock='host_monotonic', gpu_time='not_measured',
                  overhead_control='not_measured', stats_materialization='window_end',
                  step_wall_us=dict(min=steps[0], median=steps[len(steps)//2], max=steps[-1]),
                  setup=setup, scoring_split='unknown')
    rows, lengths = observation.census.report()
    result.update(created_at=int(time.time()), timing=timing, memory=observation.memory, rows=rows, lengths=lengths)
    result['observed'].update(rescore_pass_ran=observation.census.rescore,
                              reference_pass_ran=observation.census.reference)
    result['lifecycle']['horizon_steps'] = trainer.state.max_steps
    return result


def execute(options, started=None):
    """Return only fixed status fields; private details stay in the private run directory."""
    started = started or time.perf_counter_ns()
    status, reason, candidate_hash = 'FAILED', 'backend_exception', None
    record = {'transitive_imports': 'not_bound', 'overhead_control': 'not_measured'}
    events = None
    local_allowed = False
    run_dir = options.run_dir
    try:
        os.umask(0o077)
        require(run_dir.is_absolute() and run_dir.is_dir() and not run_dir.is_symlink()
                and stat.S_IMODE(run_dir.stat().st_mode) & 0o077 == 0, invalid('run_dir_not_private'))
        require(options.factory.is_absolute() and re.fullmatch('[0-9a-f]{64}', options.expect_factory_sha256)
                and re.fullmatch('[0-9a-f]{32}', options.profile_id), invalid('factory_contract'))
        require(1 <= options.warmup_steps <= 16 and 1 <= options.window_steps <= 64, invalid('profile_window_bounds'))
        require(not any((run_dir / name).exists() or (run_dir / name).is_symlink() for name in
                        ('events.jsonl', 'profile-local.json', 'summary.candidate.json', 'trainer-output')),
                invalid('run_dir_not_fresh'))
        local_allowed = True
        # Offline defaults before importing the stack. A trusted customer factory is
        # still ordinary code and can perform its own I/O; this is not an egress sandbox.
        os.environ.update(OFFLINE_ENV)
        events = EventLog(run_dir / 'events.jsonl', max_bytes=8*2**20)
        from . import native
        record['native'] = native.binding()
        record['runtime_files_sha256'] = {p.name: digest(p.read_bytes()) for p in sorted(Path(__file__).parent.glob('*.py'))}
        record['environment'] = pins.verify_environment(False)
        import torch
        import trl
        from transformers import Trainer
        snapshot = live_snapshot(trl, torch, Trainer)
        callbacks = callback_policy()
        record['live_sites'] = {f'{getattr(obj, "__name__", type(obj).__name__)}.{name}':
            [digest(marshal.dumps(code, 2)) if code is not None else 'native' for _, code in chain]
            for obj, name, chain in snapshot}
        setup = dict(runtime_import_us=(time.perf_counter_ns()-started)//1000, factory_us=0,
                     trainer_init_us=0, warmup_wall_us=0, unattributed_launch_us=0)
        before = time.perf_counter_ns()
        inputs = load_factory(options.factory, options.expect_factory_sha256)
        check_snapshot(snapshot)
        check_callbacks(callbacks)
        validate_inputs(inputs)
        setup['factory_us'] = (time.perf_counter_ns()-before)//1000
        record.update(factory_path=str(options.factory), factory_sha256=options.expect_factory_sha256,
                      original_kwargs=dict(inputs.grpo_config), rewards=[f.__qualname__ for f in inputs.reward_funcs])
        require('resume_from_checkpoint' not in inputs.grpo_config, unsupported('trainer_checkpoint_resume_unsupported'))
        kwargs = dict(inputs.grpo_config)
        overrides = dict(output_dir=str(run_dir / 'trainer-output'), report_to=[], push_to_hub=False)
        kwargs.update(overrides)
        sources = {k: 'factory' for k in inputs.grpo_config} | {k: 'profile_operational' for k in overrides}
        try:
            args = trl.GRPOConfig(**kwargs)
        except (TypeError, ValueError):
            traceback.print_exc()
            raise unsupported('backend_config_rejected') from None
        require(not args.use_vllm or args.vllm_mode == 'colocate', unsupported('vllm_server_mode_unsupported'))
        if args.use_vllm:
            record['environment'] = pins.verify_environment(True)
        record['effective_config'] = config_record(args, sources)
        record['config_sha256'] = digest(json.dumps(sanitize(args.to_dict()), sort_keys=True, default=str, allow_nan=False).encode())
        facts = semantic_facts(inputs.model)
        record['preconstruction_semantics'] = facts
        observer = Observation(options.warmup_steps, options.window_steps, options.timing)
        before = time.perf_counter_ns()
        try:
            trainer = observed_trainer_class(trl.GRPOTrainer)(model=inputs.model,
                processing_class=inputs.processing_class, train_dataset=inputs.train_dataset,
                reward_funcs=list(inputs.reward_funcs), args=args, peft_config=inputs.peft_config,
                eval_dataset=inputs.eval_dataset, observer=observer)
        except Refusal:
            raise
        except BaseException:
            traceback.print_exc()
            raise unsupported('backend_construction_failed') from None
        require(fused_lm_head_installed(trainer), unsupported('fused_lm_head_not_installed'))
        check_snapshot(snapshot)
        check_callbacks(callbacks, trainer)
        # Include realized PEFT dropout/base config, while retaining the preconstruction
        # custom-forward flag so TRL's ordinary fused-head wrapper is not misclassified.
        facts['stochastic_forward'] |= rescore_fusion.stochastic_forward(trainer.model)
        facts['architecture'] = semantic_facts(trainer.model)['architecture']
        record['realized_semantics'] = facts
        from .checked_train import run_binding
        record['run_binding'] = run_binding(trainer, facts)
        observer.attach(trainer)
        trainer.add_callback(observer.callback())
        setup['trainer_init_us'] = (time.perf_counter_ns()-before)//1000
        events.emit('profile_start', mode='disposable_calibration', profile_id=options.profile_id)
        observer.train_started = time.perf_counter_ns()
        observer.static_profile = candidate_startup(trainer, observer, facts, options.profile_id, setup)
        trainer.train()
        observer.validate()
        setup['warmup_wall_us'] = observer.warmup_ns//1000
        summary = candidate(trainer, observer, facts, options.profile_id, setup)
        events.emit('profile_end', status='COMPLETE', discarded_steps=options.warmup_steps+options.window_steps)
        candidate_hash = write_private(run_dir / 'summary.candidate.json', summary, limit=8192)
        status, reason = 'COMPLETE', None
    except Refusal as refusal:
        status, reason = refusal.status, refusal.reason
        record['refusal'] = dict(reason=reason, detail=refusal.detail)
        traceback.print_exc()
    except BaseException as exc:
        reason = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'backend_exception'
        record['exception'] = f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
    finally:
        if events is not None:
            events.close()
    try:
        if not local_allowed:
            return dict(schema='akavion.runtime.profile-status.v0', status=status, reason=reason,
                        profile_id=options.profile_id, runtime_version=__version__)
        write_private(run_dir / 'profile-local.json', dict(schema='akavion.profile-local.v1',
            profile_id=options.profile_id, runtime_version=__version__, status=status,
            candidate_sha256=candidate_hash, record=record))
    except BaseException:
        traceback.print_exc()
        status, reason = 'FAILED', 'profile_local_write_failed'
    if status != 'COMPLETE' and candidate_hash is not None:
        (run_dir / 'summary.candidate.json').unlink(missing_ok=True)
    return dict(schema='akavion.runtime.profile-status.v0', status=status, reason=reason,
                profile_id=options.profile_id, runtime_version=__version__)
