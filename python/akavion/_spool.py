"""Local spool discovery and export gates. This module never makes requests."""
from itertools import islice
import os
from pathlib import Path
import stat
import sys

from ._files import checked_dir, decoded, read
from ._transport import TransportError, destination, endpoint_origin, uuid4

BINDING = 'akavion.upload-binding.v1'
SCAN_LIMIT = 4096
DIR_LIMIT = 64
ALL_SECONDS = 120

DIRECTORY_COUNTS = ('sent', 'held_unbound', 'held_legacy_unbound', 'held_destination_mismatch',
                    'held_consent_withdrawn', 'held_registration_consent_withdrawn',
                    'busy', 'invalid', 'refused', 'scan_truncated')
HEALTH_COUNTS = ('sent', 'unchanged', 'rejected', 'unsupported', 'retry', 'invalid', 'held')
health_unsupported_origins = set()


def state_root():
    for variable, suffix in (('AKAVION_STATE_DIR', ''), ('XDG_STATE_HOME', 'akavion')):
        path = Path(os.environ.get(variable, ''))
        if path.is_absolute():
            return path / suffix
    return Path.home() / '.local/state/akavion'


def _private_state(path):
    path = checked_dir(path)
    if stat.S_IMODE(path.lstat().st_mode) != 0o700:
        raise ValueError('state_dir_unavailable')
    return path


def _mkdir_private(path):
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass
    except FileNotFoundError:
        _mkdir_private(path.parent)
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            pass


def runs_dir(*, create=False):
    root = state_root()
    if create:
        _mkdir_private(root)
    runs = _private_state(root) / 'runs'
    if create:
        _mkdir_private(runs)
    return _private_state(runs)


def persistent_directory(run_id):
    directory = runs_dir(create=True) / run_id
    # The daemon syncs the parent entries after startup.
    directory.mkdir(mode=0o700)
    return _private_state(directory)


def binding():
    origin, org = destination()
    return dict(schema=BINDING, endpoint_origin=origin, org_id=org)


def upload_metadata(directory):
    row = decoded(read(directory / 'upload-run.json', 512))
    if (not isinstance(row, dict) or set(row) not in ({'run_id'}, {'run_id', 'binding'})
            or not isinstance(row['run_id'], str)):
        raise ValueError('outbox_metadata_invalid')
    pins = row.get('binding')
    if 'binding' in row:
        if (not isinstance(pins, dict) or set(pins) != {'schema', 'endpoint_origin', 'org_id'}
                or pins['schema'] != BINDING):
            raise ValueError('outbox_metadata_invalid')
        if pins['endpoint_origin'] is not None:
            try:
                if endpoint_origin(pins['endpoint_origin'], True) != pins['endpoint_origin']:
                    raise ValueError('outbox_metadata_invalid')
            except TransportError:
                raise ValueError('outbox_metadata_invalid') from None
        if pins['org_id'] is not None:
            if not isinstance(pins['org_id'], str):
                raise ValueError('outbox_metadata_invalid')
            uuid4(pins['org_id'])
    return uuid4(row['run_id']), pins


def destination_gate(pins, client, mode):
    if pins is None:
        return ('held_legacy_unbound', None) if mode != 'explicit' else (None, 'legacy_unbound')
    origin, org = pins['endpoint_origin'], pins['org_id']
    if (origin is not None and origin != client.origin) or (org is not None and org != client.org):
        return 'held_destination_mismatch', None
    if origin is None or org is None:
        return ('held_unbound', None) if mode != 'explicit' else (None, 'unbound_destination')
    return None, None


def consent_gate(registration, current):
    effective = set(registration['consent_categories']).intersection(current) - {'planning'}
    if not effective:
        return effective, 'held_consent_withdrawn'
    if ((registration['declared_metric_ids'] and not effective.intersection({'metrics', 'evals'}))
            or (registration['declared_eval_ids'] and 'evals' not in effective)):
        return effective, 'held_registration_consent_withdrawn'
    return effective, None


def notice(directory, pins, *, persistent, error, fallback, unsupported):
    if unsupported:
        message = 'telemetry unavailable (unsupported_world_size)'
    elif fallback:
        message = f'state_dir_unavailable; telemetry spool {str(directory)!r}; send with flush --dir'
    elif pins['endpoint_origin'] is None or pins['org_id'] is None:
        field, env = ('endpoint', 'AKAVION_ENDPOINT') if pins['endpoint_origin'] is None else ('org', 'AKAVION_ORG_ID')
        code = field + ('_invalid' if os.environ.get(env) else '_missing')
        message = f'telemetry kept locally in {str(directory)!r}; destination not bound ({code}); only flush --dir can send it'
    elif error:
        message = f'telemetry upload unavailable in this process ({error}); records stay in {str(directory)!r}'
    elif persistent:
        message = f"telemetry spool {str(directory)!r}; send later with 'python -m akavion flush --all'"
    else:
        return
    try:
        print('akavion: ' + message, file=sys.stderr)
    except OSError:
        pass


def scan_runs():
    try:
        runs = runs_dir()
    except FileNotFoundError:
        return [], False
    with os.scandir(runs) as entries:
        names = [entry.name for entry in islice(entries, SCAN_LIMIT + 1)]
    return [runs / name for name in sorted(names[:SCAN_LIMIT]) if run_name(name)], len(names) > SCAN_LIMIT


def run_name(name):
    try:
        uuid4(name)
    except ValueError:
        return False
    return True


class PriorSpools:
    def __init__(self):
        self.entries = None

    def close(self):
        if self.entries is not None:
            self.entries.close()
            self.entries = None

    def candidates(self):
        if self.entries is None:
            try:
                self.entries = os.scandir(runs_dir())
            except FileNotFoundError:
                return
        for _ in range(DIR_LIMIT):
            entry = next(self.entries, None)
            if entry is None:
                self.close()
                break
            if run_name(entry.name):
                yield Path(entry.path)
