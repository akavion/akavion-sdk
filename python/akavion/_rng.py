"""Private train-begin RNG digests. No random draws, restoration or public export."""
import hashlib
import json
import random

from akavion_runtime.status import invalid, require
from ._files import decoded, digest, read, write

SCHEMA = 'akavion.profile-rng-snapshot.v1'
NAME = 'profile-rng-snapshot.json'
BOUNDARY = 'on_train_begin_before_first_update'
FIELDS = frozenset(('schema source capture_boundary completed_steps profile_id entrypoint_sha256 native '
                    'engine cpu_rng cuda_rng_descriptive').split())


def _canonical_digest(value):
    # Exact component format used by the neutral runner's common.rng_snapshot.
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return digest(raw)


def _tensor_bytes(value):
    import torch
    return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def snapshot():
    import numpy as np
    import torch
    state = np.random.get_state()
    numpy = hashlib.sha256(state[1].tobytes() + repr((state[0], *state[2:])).encode()).hexdigest()
    return dict(python=_canonical_digest(random.getstate()), numpy=numpy,
                torch_cpu=digest(_tensor_bytes(torch.get_rng_state())),
                torch_cuda=[digest(_tensor_bytes(value)) for value in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available() else [])


def check(raw, *, profile_id, entrypoint_sha256, native):
    value = decoded(raw)
    hex64 = lambda item: type(item) is str and len(item) == 64 and all(c in '0123456789abcdef' for c in item)
    require(type(value) is dict and set(value) == FIELDS and value['schema'] == SCHEMA
            and value['source'] == 'runtime_observation' and value['capture_boundary'] == BOUNDARY
            and type(value['completed_steps']) is int and value['completed_steps'] == 0
            and value['profile_id'] == profile_id and value['entrypoint_sha256'] == entrypoint_sha256
            and value['native'] == native, invalid('profile_binding_mismatch'))
    cpu, cuda, engine = value['cpu_rng'], value['cuda_rng_descriptive'], value['engine']
    require(type(cpu) is dict and set(cpu) == {'python', 'numpy', 'torch_cpu'} and all(hex64(v) for v in cpu.values())
            and type(cuda) is list and len(cuda) <= 64 and all(hex64(v) for v in cuda)
            and type(engine) is dict and set(engine) == {'use_vllm', 'mode', 'process_index', 'tensor_parallel_size', 'seed'}
            and type(engine['use_vllm']) is bool and engine['mode'] == ('colocate' if engine['use_vllm'] else 'disabled')
            and type(engine['process_index']) is int and engine['process_index'] == 0
            and type(engine['tensor_parallel_size']) is int and engine['tensor_parallel_size'] == 1
            and (type(engine['seed']) is int and engine['seed'] == 0 if engine['use_vllm'] else engine['seed'] is None),
            invalid('profile_binding_mismatch'))
    return value


def load(directory, binding, *, prefix=''):
    expected = binding.get('rng_snapshot_sha256')
    if expected is None:
        return None  # Historical080 local bindings; ABC refuses these as references.
    raw = read(directory / (prefix + NAME), 16384)
    require(digest(raw) == expected, invalid('profile_binding_mismatch'))
    return check(raw, profile_id=binding['profile_id'], entrypoint_sha256=binding['entrypoint_sha256'], native=binding['native'])


def callback(trainer, directory, *, profile_id, entrypoint_sha256, native, productive):
    from transformers import TrainerCallback

    class Capture(TrainerCallback):
        sha256 = None

        def on_train_begin(self, args, state, control, **_):
            require(self.sha256 is None and type(state.global_step) is int and state.global_step == 0,
                    invalid('profile_binding_mismatch'))
            values = snapshot()
            use_vllm = bool(trainer.use_vllm)
            index = trainer.accelerator.process_index
            parallel = args.vllm_tensor_parallel_size if use_vllm else 1
            engine = dict(use_vllm=use_vllm, mode=args.vllm_mode if use_vllm else 'disabled',
                          process_index=index, tensor_parallel_size=parallel, seed=index // parallel if use_vllm else None)
            value = dict(schema=SCHEMA, source='runtime_observation', capture_boundary=BOUNDARY, completed_steps=0,
                         profile_id=profile_id, entrypoint_sha256=entrypoint_sha256, native=native, engine=engine,
                         cpu_rng={k: values[k] for k in ('python', 'numpy', 'torch_cpu')},
                         cuda_rng_descriptive=values['torch_cuda'])
            from ._files import encoded
            check(encoded(value), profile_id=profile_id, entrypoint_sha256=entrypoint_sha256, native=native)
            self.sha256 = write(directory / (('' if productive else '.') + NAME), value, 16384)

    return Capture()
