"""Installed SDK companion commands."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

from akavion_runtime import native, pins
from . import __version__
from ._auth_cli import account_command, add_commands
from ._credentials import CredentialError, connection_environment, read_token_file
from ._files import checked_dir, read
from ._profile import check_sources, load
from ._spool import HEALTH_COUNTS
from ._telemetry import DEFAULT_BATCHES, _flush_report, consent, flush_all, requeue
from ._transport import Client, TransportError


def doctor(directory=None, backend=False):
    results = {'python': 'ok' if sys.implementation.name == 'cpython' and sys.version_info[:2] == (3, 12)
               else 'unsupported_interpreter', 'platform': 'linux_x86_64' if sys.platform == 'linux' and platform.machine() == 'x86_64'
               else 'development_only'}
    try:
        native.module()
        check_sources()
        version = importlib.metadata.version('akavion')
        results['wheel'] = 'ok' if version == __version__ or version.startswith(__version__+'+cpp') else 'wheel_version_mismatch'
    except Exception:
        results['wheel'] = 'wheel_integrity_failed'
    try:
        pins.verify_environment(False)
        results['trl'] = 'ok'
    except Exception:
        results['trl'] = 'unsupported_stack'
    try:
        environment = connection_environment()
    except CredentialError:
        environment = {}
        results['consent'] = results['token'] = 'credential_profile_invalid'
    token = environment.get('AKAVION_TOKEN_FILE')
    if 'consent' not in results:
        try:
            from ._telemetry_config import categories, usage_enabled
            results['consent'] = 'ok' if categories(strict=True) else 'no_consent'
            results['usage_consent'] = usage_enabled(strict=True)
        except Exception:
            results['consent'] = 'invalid_consent'
    try:
        if token:
            read_token_file(token)
        results.setdefault('token', 'ok' if token else 'not_configured')
    except Exception:
        results['token'] = 'token_file_invalid'
    if directory:
        try:
            directory = checked_dir(directory)
            if (directory / 'outbox').exists():
                checked_dir(directory / 'outbox')
            results['outbox'] = 'ok'
        except Exception:
            results['outbox'] = 'outbox_dir_invalid'
    if backend:
        try:
            Client.environment().call('GET', '/training-runs?limit=1', None, 16384)
            results['backend'] = 'ok'
        except Exception:
            results['backend'] = 'backend_unavailable'
    print(json.dumps(results, sort_keys=True))
    return 0 if results['wheel'] == 'ok' else 3


def main(argv=None):
    parser = argparse.ArgumentParser(prog='akavion')
    parser.add_argument('--version', action='version', version=__version__)
    commands = parser.add_subparsers(dest='command', required=True)
    add_commands(commands)
    from ._anonymous_telemetry import add_commands as telemetry_commands
    telemetry_commands(commands)
    check = commands.add_parser('doctor')
    check.add_argument('--dir', type=Path)
    check.add_argument('--backend', action='store_true')
    upload = commands.add_parser('upload-profile')
    upload.add_argument('--dir', type=Path, required=True)
    drain = commands.add_parser('flush')
    spool = drain.add_mutually_exclusive_group(required=True)
    spool.add_argument('--dir', type=Path)
    spool.add_argument('--all', action='store_true')
    drain.add_argument('--max-batches', type=int, default=DEFAULT_BATCHES,
                       help='event POST budget; the last POST sends one record to ensure progress')
    drain.add_argument('--strict', action='store_true',
                       help='exit 4 if this pass quarantines, holds or leaves pending records')
    restore = commands.add_parser('requeue')
    restore.add_argument('--dir', type=Path, required=True)
    restore.add_argument('--reason')
    options = parser.parse_args(argv)
    from ._anonymous_telemetry import command as telemetry_command
    telemetry_result = telemetry_command(options)
    if telemetry_result is not None:
        return telemetry_result
    account_result = account_command(options)
    if account_result is not None:
        return account_result
    if options.command == 'doctor':
        return doctor(options.dir, options.backend)
    try:
        if options.command == 'upload-profile':
            if 'planning' not in consent():
                print('planning_consent_missing', file=sys.stderr)
                return 3
            _, candidate, _ = load(checked_dir(options.dir))
            Client.environment().upload_profile(candidate)
            print('profile_uploaded')
        elif options.command == 'requeue':
            print(f'outbox_requeued records={requeue(options.dir, reason=options.reason)}')
        else:
            client = Client.environment()
            if options.all:
                counts, directories, health = flush_all(client, max_batches=options.max_batches)
            else:
                report = _flush_report(options.dir, client, max_batches=options.max_batches)
                counts = report.counts
                directories = {}
                health = {report.health: 1}
            from ._token_usage import pending_usage_records, quarantined_usage_records
            if options.all:
                from . import _spool
                candidates, usage_scan_truncated = _spool.scan_runs()
                usage_pending = 0
                usage_quarantined = 0
                for directory in candidates[:_spool.DIR_LIMIT]:
                    try:
                        usage_pending += pending_usage_records(directory)
                        usage_quarantined += quarantined_usage_records(directory)
                    except Exception:
                        usage_scan_truncated = True
                usage_scan_truncated |= len(candidates) > _spool.DIR_LIMIT
            else:
                usage_pending = pending_usage_records(options.dir)
                usage_quarantined = quarantined_usage_records(options.dir)
                usage_scan_truncated = False
            print(f'outbox_flushed records={counts["accepted"] + counts["duplicate"]}')
            print('outbox_summary ' + ' '.join(f'{key}={value}' for key, value in counts.items()),
                  file=sys.stderr)
            if directories:
                print('outbox_dirs ' + ' '.join(f'{key}={value}' for key, value in directories.items()), file=sys.stderr)
            print('outbox_health ' + ' '.join(f'{key}={health.get(key, 0)}' for key in HEALTH_COUNTS), file=sys.stderr)
            print(f'usage_pending records={usage_pending} quarantined={usage_quarantined} '
                  f'scan_truncated={int(usage_scan_truncated)}', file=sys.stderr)
            if options.strict and (counts['quarantined'] or counts['held'] or counts['retained']
                                   or usage_pending or usage_quarantined or usage_scan_truncated
                                   or any(directories.get(key) for key in ('busy', 'invalid', 'refused', 'scan_truncated'))):
                return 4
        return 0
    except TransportError as err:
        print(err.code, file=sys.stderr)
        return 3
    except Exception:
        print('local_artifact_invalid', file=sys.stderr)
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
