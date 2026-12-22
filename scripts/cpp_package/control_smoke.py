"""Check an installed account wheel, including actual OS credential protection.

Run with the installed environment's interpreter and -I. Authentication is the
only mocked boundary; file custody, DPAPI, rotation and CLI execute normally.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from unittest.mock import patch


def main():
    import akavion
    from akavion import _credentials
    from akavion._transport import Client, TransportError
    from akavion.__main__ import main as cli

    assert 'torch' not in sys.modules and 'transformers' not in sys.modules
    organization = '11111111-2222-4333-8444-555555555555'
    environment = {key: value for key, value in os.environ.items() if not key.startswith('AKAVION_')}
    with tempfile.TemporaryDirectory(prefix='akavion-control-smoke-') as temporary:
        root = Path(temporary) / 'account'
        environment['AKAVION_CONFIG_DIR'] = str(root)
        with patch.dict(os.environ, environment, clear=True), patch.object(Client, 'verify_access', return_value={}):
            _credentials.sign_in('https://app.akavion.com', organization, 'synthetic-token-first',
                                 gpu_accounting=True, usage=True)
            client = Client.environment()
            assert client._read_token() == 'synthetic-token-first'
            profile = _credentials.saved_connection()
            token_file = Path(profile['AKAVION_TOKEN_FILE'])
            if os.name == 'nt':
                assert token_file.read_bytes().startswith(b'AKAVION-DPAPI-v1\n')
                assert (root / 'config.json').read_bytes().startswith(b'AKAVION-DPAPI-v1\n')
            else:
                assert token_file.stat().st_mode & 0o777 == 0o600
                assert root.stat().st_mode & 0o777 == 0o700
            _credentials.sign_in('https://app.akavion.com', organization, 'synthetic-token-second',
                                 gpu_accounting=True, usage=True)
            assert client._read_token() == 'synthetic-token-second'
            assert not token_file.exists()
            output = io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                assert cli(['status', '--verify']) == 0
                assert cli(['doctor']) == 0
                assert cli(['logout']) == 0
                assert cli(['status']) == 3
            assert 'synthetic-token' not in output.getvalue()
            assert list(root.glob('*/token')) == []
            try:
                client._read_token()
            except TransportError:
                pass
            else:
                raise AssertionError('signed-out credential remained readable')
    print(json.dumps(dict(platform=platform.platform(), python=platform.python_version(),
                          package=akavion.__version__, credential_protection='dpapi' if os.name == 'nt' else 'posix',
                          account_rotation_logout='passed', ml_imports=False), sort_keys=True))


if __name__ == '__main__':
    main()
