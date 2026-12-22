"""Pinned veRL/Ray custody trampolines; execution helpers remain compiled."""
import hashlib
import importlib.util
import os
import stat
from pathlib import Path
import _akavion_verl_cpp as _cpp

# Build renderer binds this literal to the exact delivered helper bytes.
_HELPER_SHA256 = '@AKAVION_VERL_HELPER_SHA256@'
_spec = importlib.util.find_spec('_akavion_verl_bridge_impl')
if _spec is None or not isinstance(_spec.origin, str):
    raise ValueError('verl_bridge_implementation')
_path = Path(_spec.origin)
if (_path.is_symlink() or _path.resolve().parent != Path(__file__).resolve().parent
        or not _path.name.startswith('_akavion_verl_bridge_impl.') or not _path.name.endswith('.so')):
    raise ValueError('verl_bridge_implementation')
try:
    _fd = os.open(_path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(_fd, 'rb') as _stream:
        _info = os.fstat(_stream.fileno())
        if not stat.S_ISREG(_info.st_mode) or not 0 < _info.st_size <= 128 << 20:
            raise ValueError('verl_bridge_implementation')
        if hashlib.file_digest(_stream, 'sha256').hexdigest() != _HELPER_SHA256:
            raise ValueError('verl_bridge_implementation')
except OSError:
    raise ValueError('verl_bridge_implementation') from None
import _akavion_verl_bridge_impl as _impl
if Path(_impl.__file__).resolve() != _path.resolve():
    raise ValueError('verl_bridge_implementation')
_cls = _impl._BridgeDispatch
if (type(_cls) is not type or _cls.__module__ != '_akavion_verl_bridge_impl'
        or _cls.__name__ != '_BridgeDispatch' or not _cls.__flags__ & (1 << 8)):
    raise ValueError('verl_compiled_bridge_dispatch')
_DISPATCH = _cls()
_REGISTERED = None


def _dispatch():
    cls = type(_DISPATCH)
    if (type(cls) is not type or cls.__module__ != '_akavion_verl_bridge_impl'
            or cls.__name__ != '_BridgeDispatch' or not cls.__flags__ & (1 << 8)
            or hasattr(_DISPATCH, '__dict__')):
        raise ValueError('verl_compiled_bridge_dispatch')
    return _DISPATCH


def loss(model_output, data, dp_group=None, *, lease_id):
    # A Python module function can be pickled by name; nanobind nb_func cannot.
    return _cpp.worker_loss(model_output, data, dp_group, lease_id)

def register():
    """Register the explicit experimental trainer; imports frameworks lazily."""
    global _REGISTERED
    if _REGISTERED is not None:
        return _REGISTERED
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
    from verl.workers.engine_workers import ActorRolloutRefWorker
    from verl.single_controller.base.decorator import Dispatch, register as remote_method, make_nd_compute_dataproto_dispatch_fn

    @remote_method(dispatch_mode=Dispatch.ONE_TO_ALL)
    def prepare(self, contract):
        return _cpp.prepare_worker(self, contract)

    @remote_method(dispatch_mode=Dispatch.ONE_TO_ALL)
    def arm(self, lease_id, generation, rows):
        return _cpp.arm_worker(self, lease_id, generation, rows)

    @remote_method(dispatch_mode=Dispatch.ONE_TO_ALL)
    def release(self, lease_id):
        return _cpp.release_worker(self, lease_id)

    @remote_method(dispatch_mode=Dispatch.ONE_TO_ALL)
    def weight_digest(self, skip_hash=False):
        return _dispatch().worker_weight_digest(self, skip_hash)

    @remote_method(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name='actor'))
    def update(self, data):
        return _cpp.update_worker(self, data, super(AkavionWorker, self).update_actor)

    class AkavionWorker(ActorRolloutRefWorker):
        akavion_prepare = prepare
        akavion_arm = arm
        akavion_release = release
        akavion_weight_digest = weight_digest
        update_actor = update

    class AkavionSync(PPOTrainerSync):

        def __init__(self, config):
            super().__init__(config)
            _cpp.trainer_construct(self)

        def _init_resource_pool_mgr(self):
            super()._init_resource_pool_mgr()
            _cpp.configure_workers(self, AkavionWorker)

        def init(self):
            super().init()
            _cpp.initialize_trainer(self)

        def on_init_end(self):
            return _dispatch().on_init_end(self, super())

        def on_sample_end(self):
            return _dispatch().on_sample_end(self, super())

        def on_step_end(self):
            return _dispatch().on_step_end(self, super())

        def _compute_old_log_prob(self, batch, metrics):
            return _cpp.old_log_prob(self, batch, metrics, super()._compute_old_log_prob)

        def _update_actor(self, batch, metrics):
            return _dispatch().update_actor(self, super(), batch, metrics)

        def fit(self, *args, **kwargs):
            try:
                result = super().fit(*args, **kwargs)
            except BaseException as error:
                _cpp.release_trainer(self, error)
                raise
            _cpp.release_trainer(self)
            return result
    for cls in (AkavionWorker, AkavionSync):
        cls.__module__ = __name__
        cls.__qualname__ = cls.__name__
        for method_name, method in vars(cls).items():
            if callable(method) and getattr(method, '__module__', None) == __name__:
                alias = '_' + cls.__name__ + '_' + method_name
                method.__qualname__ = alias
                globals()[alias] = method
        globals()[cls.__name__] = cls
    _REGISTERED = AkavionSync
    return AkavionSync

class Runner:
    def run(self, config):
        return _cpp.run_task_runner(config, register())

_Runner_run = Runner.run

_Runner_run.__qualname__ = '_Runner_run'

def task_runner():
    """Return the importable Ray wrapper passed to the pinned veRL entrypoint."""
    import ray
    return ray.remote(Runner)

def __getattr__(name):
    if name in ('AkavionWorker', 'AkavionSync') or name.startswith(('_AkavionWorker_', '_AkavionSync_')):
        register()
        if name in globals():
            return globals()[name]
    raise AttributeError(name)

def status(trainer):
    """Read terminal/mixed native history without relabeling prior optimized work."""
    return _cpp.runtime_status(trainer)

def forward_backward(data, loss_function, forward_only=False, *, lease_id):
    """Name-picklable trampoline; native lease selects and owns execution."""
    return _cpp.engine_batch(data, loss_function, forward_only, lease_id)

def advantage_facts(tensors):
    return _dispatch().advantage_facts(tensors)


def execute_packing(engine, original, data, loss_function, plan, participating, probe, *, elide_witness=False, fused_old_log_probs=True):
    return _dispatch().execute_packing(engine, original, data, loss_function, plan, participating, probe, elide_witness=elide_witness, fused_old_log_probs=fused_old_log_probs)


def execute_megatron_packing(engine, original, data, loss_function, plan, participating, probe, *, elide_witness=False, fused_old_log_probs=True):
    return _dispatch().execute_megatron_packing(engine, original, data, loss_function, plan, participating, probe, elide_witness=elide_witness, fused_old_log_probs=fused_old_log_probs)
