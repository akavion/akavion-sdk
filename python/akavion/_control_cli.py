"""Portable account CLI; execution support is checked independently."""
import argparse
import importlib.metadata
import json
import platform
import sys

from . import __version__
from ._auth_cli import account_command, add_commands


def main(argv=None):
    parser = argparse.ArgumentParser(prog='akavion')
    parser.add_argument('--version', action='version', version=__version__)
    commands = parser.add_subparsers(dest='command', required=True)
    add_commands(commands)
    from ._anonymous_telemetry import add_commands as telemetry_commands
    telemetry_commands(commands)
    commands.add_parser('doctor', help='Check this portable CLI installation')
    options = parser.parse_args(argv)
    from ._anonymous_telemetry import command as telemetry_command
    telemetry_result = telemetry_command(options)
    if telemetry_result is not None:
        return telemetry_result
    result = account_command(options)
    if result is not None:
        return result
    try:
        valid = importlib.metadata.version('akavion') == __version__
    except importlib.metadata.PackageNotFoundError:
        valid = False
    print(json.dumps(dict(package='ok' if valid else 'version_mismatch',
                          python=platform.python_version(), platform=sys.platform,
                          execution='native_runtime_not_installed',
                          next_step='Install the qualified native wheel for your training environment.'),
                     sort_keys=True))
    return 0 if valid else 3


if __name__ == '__main__':
    raise SystemExit(main())
