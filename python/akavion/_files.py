"""Private bounded custody for SDK artifacts."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat

from akavion_runtime.status import invalid

MAX_SOURCE = 1 << 20
_SNAPSHOT_STAGING = {
    'outbox-health.json': '.outbox-health.json.tmp',
    '.health-acked': '.health-acked.tmp',
    '.health-rejected': '.health-rejected.tmp',
}


def checked_dir(path):
    path = Path(path).absolute()
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.geteuid():
        raise invalid('run_dir_not_private')
    return path


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def new_dir(path):
    path = Path(path).absolute()
    path.mkdir(mode=0o700)
    sync_dir(path.parent)
    return checked_dir(path)


def read(path, cap, *, private=True):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as f:
        info = os.fstat(f.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_size > cap
                or private and (info.st_mode & 0o077 or info.st_uid != os.geteuid())):
            raise invalid('artifact_io')
        data = f.read(cap + 1)
    if not data or len(data) > cap:
        raise invalid('artifact_io')
    return data


def write(path, value, cap=16 << 20):
    data = value if isinstance(value, bytes) else encoded(value)
    if not data or len(data) > cap:
        raise invalid('artifact_io')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    sync_dir(Path(path).parent)
    return digest(data)


def replace_write(directory, name, data, cap):
    """Replace one private snapshot entry in its writer-owned directory."""
    staging = _SNAPSHOT_STAGING.get(name)
    if staging is None or not isinstance(data, bytes) or not data or len(data) > cap:
        raise invalid('artifact_io')
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        info = os.fstat(directory_fd)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise invalid('run_dir_not_private')
        try:
            os.unlink(staging, dir_fd=directory_fd)
        except FileNotFoundError:
            pass
        fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                     0o600, dir_fd=directory_fd)
        try:
            try:
                if stat.S_IMODE(os.fstat(fd).st_mode) != 0o600:
                    raise invalid('artifact_io')
                pending = memoryview(data)
                while pending:
                    count = os.write(fd, pending)
                    if count == 0:
                        raise invalid('artifact_io')
                    pending = pending[count:]
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(staging, name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
        except BaseException:
            try:
                os.unlink(staging, dir_fd=directory_fd)
            except OSError:
                pass
            raise
        # After replace, failure leaves a complete new snapshot visible.
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def encoded(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False, ensure_ascii=True).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def entrypoint_hash(path):
    return digest(read(path, MAX_SOURCE, private=False))


def decoded(raw):
    def pairs(values):
        result = dict(values)
        if len(result) != len(values):
            raise ValueError('duplicate_key')
        return result
    def constant(_):
        raise ValueError('invalid_json')
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


@contextmanager
def upload_lock(directory):
    import fcntl
    path = directory / '.upload.lock'
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, 'rb') as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.geteuid():
            raise invalid('outbox_lock_invalid')
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
