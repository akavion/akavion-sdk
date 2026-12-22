"""The adapter's status contract with `akavion run` (`akavion.runtime.status.v0`).

stdout carries exactly one line: the final JSON status. Everything else goes to
stderr or the run directory. Exit codes map 1:1 onto the CLI's.
"""
import json

SCHEMA = 'akavion.runtime.status.v0'
EXIT_CODES = {'OK': 0, 'DRY_RUN_OK': 0, 'INVALID': 1, 'REJECTED': 2, 'UNSUPPORTED': 3, 'FAILED': 4}


class Refusal(Exception):
    """A fail-closed stop with a contract status and a snake_case reason code."""

    def __init__(self, status, reason, detail=''):
        assert status in ('INVALID', 'REJECTED', 'UNSUPPORTED', 'FAILED'), status
        super().__init__(f'{status}:{reason}' + (f': {detail}' if detail else ''))
        self.status, self.reason, self.detail = status, reason, detail


def invalid(reason, detail=''):
    return Refusal('INVALID', reason, detail)


def rejected(reason, detail=''):
    return Refusal('REJECTED', reason, detail)


def unsupported(reason, detail=''):
    return Refusal('UNSUPPORTED', reason, detail)


def require(condition, refusal):
    if not condition:
        raise refusal


def status_line(status, plan_sha256, reason=None, applied=None):
    assert status in EXIT_CODES, status
    return json.dumps({'schema': SCHEMA, 'status': status, 'plan_sha256': plan_sha256, 'reason': reason,
                       'applied': applied or {}}, sort_keys=True, allow_nan=False, separators=(',', ':'))
