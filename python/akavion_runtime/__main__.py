import json
import sys


def too_old():
    """Python < 3.11 has no tomllib; answer the contract with one status line instead of an ImportError."""
    argv = sys.argv[1:]
    expected = argv[argv.index('--expect-sha256') + 1] if '--expect-sha256' in argv[:-1] else None
    print(json.dumps({'schema': 'akavion.runtime.status.v0', 'status': 'UNSUPPORTED', 'plan_sha256': expected,
                      'reason': 'env_python_mismatch', 'applied': {}}, sort_keys=True, separators=(',', ':')))
    print('akavion_runtime: Python %d.%d is not supported; the pinned stack is Python 3.12' % sys.version_info[:2],
          file=sys.stderr)
    return 3


if sys.version_info < (3, 11):
    raise SystemExit(too_old())
if {'-h', '--help'} & set(sys.argv[1:]):
    from .cli import parser
    parser().parse_args(sys.argv[1:])   # prints help and exits 0; not a contract invocation

from .cli import main  # noqa: E402

raise SystemExit(main())
