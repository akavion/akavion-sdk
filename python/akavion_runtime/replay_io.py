"""Bounded, private, tensors-only storage for the internal fixed-work workers.

Custody checks detect accidental artifact mixing, not a malicious local owner.
No pickle, arbitrary deserialization, or paths taken from tensor manifests.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from .status import invalid, require, unsupported

JSON_LIMIT = 2**20
DTYPES = {'torch.int64': 'I64', 'torch.bool': 'BOOL', 'torch.float32': 'F32', 'torch.bfloat16': 'BF16'}
NAME = re.compile(r'[a-zA-Z0-9_.-]{1,240}')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def fields(value, expected):
    require(type(value) is dict and set(value) == set(expected), invalid('private_schema'))
    return value


def bounded_json(data, limit=JSON_LIMIT):
    require(len(data) <= limit, invalid('private_json_budget'))
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, invalid('duplicate_key'))
            result[key] = value
        return result
    def constant(_):
        raise invalid('nonfinite_json')
    try:
        value = json.loads(data, object_pairs_hook=pairs, parse_constant=constant)
        # json.loads accepts overflow such as 1e999.
        canonical(value)
        return value
    except (ValueError, UnicodeError, RecursionError):
        raise invalid('private_json_invalid') from None


def private_file(path):
    require(not path.is_symlink() and path.is_file()
            and stat.S_IMODE(path.stat().st_mode) & 0o077 == 0, invalid('private_file_custody'))


def read_bytes(path, expected=None, limit=JSON_LIMIT):
    private_file(path)
    require(path.stat().st_size <= limit, invalid('private_json_budget'))
    data = path.read_bytes()
    require(len(data) <= limit, invalid('private_json_budget'))
    require(expected is None or sha(data) == expected, invalid('artifact_hash_mismatch'))
    return data


def read_json(path, expected=None, limit=JSON_LIMIT):
    return bounded_json(read_bytes(path, expected, limit), limit)


class Store:
    def __init__(self, root, budget, reserved=0):
        self.root, self.budget, self.reserved = Path(root), budget, reserved
        require(self.root.is_absolute() and self.root.is_dir() and not self.root.is_symlink()
                and stat.S_IMODE(self.root.stat().st_mode) & 0o077 == 0, invalid('run_dir_not_private'))
        self.check_budget()

    def path(self, relative):
        parts = Path(relative).parts
        require(parts and not Path(relative).is_absolute()
                and all(NAME.fullmatch(p) and p not in ('.', '..') for p in parts), invalid('private_path'))
        path = self.root
        for part in parts:
            path = path / part
            require(not path.is_symlink(), invalid('private_path'))
        return path

    def used(self):
        size = 0
        for directory, dirs, files in os.walk(self.root, followlinks=False):
            for name in dirs:
                path = Path(directory)/name
                require(not path.is_symlink() and stat.S_IMODE(path.stat().st_mode) & 0o077 == 0,
                        invalid('private_directory_custody'))
            for name in files:
                path = Path(directory)/name
                private_file(path)
                size += path.stat().st_size
        return size

    def check_budget(self, extra=0):
        require(self.used() + extra + self.reserved <= self.budget, unsupported('private_byte_budget_exceeded'))

    def mkdir(self, relative):
        self.path(relative).mkdir(mode=0o700, parents=True, exist_ok=True)

    def write(self, relative, data):
        self.check_budget(len(data))
        path = self.path(relative)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(fd, 'wb') as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return sha(data)

    def json(self, relative, value):
        data = canonical(value)
        require(len(data) <= JSON_LIMIT, unsupported('private_json_budget'))
        return self.write(relative, data)

    def tensors(self, relative, tensors):
        from safetensors.torch import save
        require(tensors and all(NAME.fullmatch(k) for k in tensors), invalid('tensor_key'))
        spec = {}
        for key, tensor in tensors.items():
            require(str(tensor.dtype) in DTYPES and tensor.layout.__str__() == 'torch.strided', invalid('tensor_dtype'))
            spec[key] = dict(shape=list(tensor.shape), dtype=DTYPES[str(tensor.dtype)])
        # Reserve payload plus a conservative bounded header BEFORE serialization.
        header = canonical({k: dict(v, data_offsets=[0, 0]) for k, v in spec.items()})
        require(len(header) <= JSON_LIMIT//2, invalid('tensor_header_budget'))
        self.check_budget(sum(t.numel()*t.element_size() for t in tensors.values()) + 2*len(header)+16)
        data = save({k: t.detach().cpu().contiguous().clone() for k, t in tensors.items()})
        digest = self.write(relative, data)
        return dict(file=relative, sha256=digest, bytes=len(data), tensors=spec)

    def verified(self, descriptor, expected_file):
        from safetensors import safe_open
        fields(descriptor, ('file', 'sha256', 'bytes', 'tensors'))
        require(descriptor['file'] == expected_file and expected_file.endswith('.safetensors')
                and type(descriptor['bytes']) is int and 0 < descriptor['bytes'] <= self.budget
                and type(descriptor['sha256']) is str and re.fullmatch('[a-f0-9]{64}', descriptor['sha256']),
                invalid('tensor_manifest'))
        path = self.path(expected_file)
        private_file(path)
        require(path.stat().st_size == descriptor['bytes'], invalid('tensor_size'))
        hasher = hashlib.sha256()
        with path.open('rb') as handle:
            header_size = int.from_bytes(handle.read(8), 'little')
            require(0 < header_size <= JSON_LIMIT, invalid('tensor_header_budget'))
            handle.seek(0)
            for chunk in iter(lambda: handle.read(2**20), b''):
                hasher.update(chunk)
        require(hasher.hexdigest() == descriptor['sha256'], invalid('artifact_hash_mismatch'))
        require(type(descriptor['tensors']) is dict and descriptor['tensors'], invalid('tensor_manifest'))
        try:
            with safe_open(path, framework='pt', device='cpu') as handle:
                require(set(handle.keys()) == set(descriptor['tensors']), invalid('tensor_keys'))
                for key, spec in descriptor['tensors'].items():
                    require(NAME.fullmatch(key), invalid('tensor_key'))
                    fields(spec, ('shape', 'dtype'))
                    require(type(spec['shape']) is list and len(spec['shape']) <= 8
                            and all(type(x) is int and 0 <= x <= 2**31 for x in spec['shape'])
                            and spec['dtype'] in DTYPES.values(), invalid('tensor_spec'))
                    view = handle.get_slice(key)
                    require(view.get_shape() == spec['shape'] and view.get_dtype() == spec['dtype'], invalid('tensor_spec'))
        except (ValueError, RuntimeError, OSError):
            raise invalid('tensor_file_invalid') from None
        return path

    def load(self, descriptor, expected_file):
        from safetensors.torch import load_file
        return load_file(self.verified(descriptor, expected_file), device='cpu')


def purge_raw(root):
    """Idempotent unlink, not secure erase; refuses links and foreign path traversal."""
    import shutil
    root = Path(root)
    require(root.is_absolute() and root.is_dir() and not root.is_symlink()
            and stat.S_IMODE(root.stat().st_mode) & 0o077 == 0, invalid('run_dir_not_private'))
    require(not (root/'workers').is_symlink(), invalid('private_path'))
    paths = [root/name for name in ('capture','states')]
    paths += list(root.glob('out-*')) + list((root/'workers').glob('*.stderr'))
    for path in paths:
        require(not path.is_symlink(), invalid('private_path'))
        if path.exists():
            require(all(not p.is_symlink() for p in path.rglob('*')), invalid('private_path'))
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
