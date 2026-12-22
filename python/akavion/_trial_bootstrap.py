"""Launch one explicitly acknowledged disposable script in its own Python process."""
import os
from pathlib import Path
import runpy
import sys

from akavion_runtime.grpo import OFFLINE_ENV
from ._files import decoded, entrypoint_hash, read
from . import _trial


def main():
    os.umask(0o077)
    status_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        raw_path = Path(os.environ['AKAVION_TRIAL_CONTRACT'])
        contract = decoded(read(raw_path, 16384))
        if set(contract) != {'schema', 'kind', 'entrypoint_sha256', 'profile_dir', 'args'}:
            return 4
        script_argument = sys.argv[1]
        script = Path(script_argument).absolute()
        if entrypoint_hash(script) != contract['entrypoint_sha256']:
            return 4
        _trial.TRIAL_STATUS_FD = status_fd
        os.environ.update(OFFLINE_ENV)
        sys.argv = [script_argument, *sys.argv[2:]]
        sys.path.insert(0, str(script.parent))
        runpy.run_path(script_argument, run_name='__main__')
        return 4
    except BaseException:
        # Customer exception text, argv and traceback stay off the status pipe.
        return 4


if __name__ == '__main__':
    sys.exit(main())
