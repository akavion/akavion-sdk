"""`python -m akavion_runtime {check,run}`: the argv contract with `akavion run`.

  <python> -P -m akavion_runtime check --plan <abs plan.toml> --expect-sha256 <hex>
  <python> -P -m akavion_runtime run   --plan <abs plan.toml> --expect-sha256 <hex> --run-dir <abs dir> [--dry-run]

`akavion run` spawns the run form with cwd = the run directory (0700). `-P` keeps a
stray module in that cwd from shadowing this package.

stdout carries exactly one line, the final status. File descriptor 1 is
pointed at stderr for the whole command, so nothing a library prints (TRL,
transformers, vLLM, C extensions) can land on stdout.
"""
import argparse
import os
from pathlib import Path
import sys
import traceback
import json
import time

from . import __version__, grpo, pins
from .events import EventLog
from .plan import read_plan
from .status import EXIT_CODES, Refusal, invalid, require, status_line, unsupported


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise invalid('usage', message)


def parser():
    root = Parser(prog='python -m akavion_runtime', description=__doc__,
                  formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = root.add_subparsers(dest='command', required=True, parser_class=Parser)
    check = commands.add_parser('check', help='validate a plan and the installed backend; no model is loaded')
    run = commands.add_parser('run', help='execute a plan with the trl_grpo backend')
    for command in (check, run):
        command.add_argument('--plan', type=Path, required=True)
        command.add_argument('--expect-sha256', required=True)
    run.add_argument('--run-dir', type=Path, required=True)
    run.add_argument('--dry-run', action='store_true', help='validate and build GRPOConfig; load no model')
    profile = commands.add_parser('profile', help='disposable customer baseline calibration')
    profile.add_argument('--factory', type=Path, required=True)
    profile.add_argument('--expect-factory-sha256', required=True)
    profile.add_argument('--run-dir', type=Path, required=True)
    profile.add_argument('--warmup-steps', type=int, required=True)
    profile.add_argument('--window-steps', type=int, required=True)
    profile.add_argument('--profile-id', required=True)
    profile.add_argument('--timing', choices=('host_async', 'host_synchronized_diagnostic'), required=True)
    return root


def absolute(path, name):
    require(path.is_absolute(), invalid('path_not_absolute', name))
    return path


def plan_applied(plan):
    return {'plan': 'valid',
            'rollout_allocation': grpo.allocation_applied(plan),
            'zero_advantage_elision': grpo.elision_applied(plan, None),
            'fused_lm_head': {'mode': 'native_trl', 'verified': 'not_loaded'},
            'rescore_fusion': grpo.exact_update_applied(plan, 'rescore_fusion'),
            'zero_advantage_row_packing': grpo.exact_update_applied(plan, 'zero_advantage_row_packing')}


def dispatch(argv):
    """Return (status, plan_sha256, reason, applied). Never raises."""
    expected, applied, events = None, {}, None
    try:
        options = parser().parse_args(argv)
        expected = options.expect_sha256
        plan = read_plan(absolute(options.plan, '--plan'), expected)
        applied.update(plan_applied(plan))
        if options.command == 'check':
            require(not plan.multi_process, unsupported('multi_process_launch_not_in_v0'))
            applied['environment'] = pins.verify_environment(plan.training['use_vllm'])
            return 'OK', expected, None, applied
        run_dir = absolute(options.run_dir, '--run-dir')
        require(run_dir.is_dir(), invalid('run_dir_missing', str(run_dir)))
        os.umask(0o077)   # everything this run creates (events, trainer output, final model) is owner-only
        events = EventLog(run_dir / 'events.jsonl')
        events.emit('start', adapter_version=__version__, command='run', dry_run=options.dry_run,
                    plan_sha256=plan.sha256, plan_class=plan.data['plan_class'],
                    experimental=plan.data['experimental'])
        grpo.execute(plan, run_dir, events, options.dry_run, applied)
        status = 'DRY_RUN_OK' if options.dry_run else 'OK'
        events.emit('end', status=status, reason=None, applied=applied)
        return status, expected, None, applied
    except Refusal as refusal:
        print(f'akavion_runtime: {refusal}', file=sys.stderr)
        if events is not None:
            events.emit('end', status=refusal.status, reason=refusal.reason, detail=refusal.detail, applied=applied)
        return refusal.status, expected, refusal.reason, applied
    except BaseException as exc:   # backend failure, including KeyboardInterrupt: always one status line
        traceback.print_exc(file=sys.stderr)
        reason = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'backend_exception'
        if events is not None:
            events.emit('end', status='FAILED', reason=reason, detail=f'{type(exc).__name__}: {str(exc)[:300]}',
                        applied=applied)
        return 'FAILED', expected, reason, applied
    finally:
        if events is not None:
            events.close()


def main(argv=None):
    status_fd = os.dup(1)
    sys.stdout.flush()
    os.dup2(2, 1)
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] == 'profile':
        started = time.perf_counter_ns()
        from .profile import execute
        try:
            result = execute(parser().parse_args(arguments), started)
        except BaseException:
            traceback.print_exc()
            result = dict(schema='akavion.runtime.profile-status.v0', status='INVALID', reason='usage',
                          profile_id=None, runtime_version=__version__)
        sys.stdout.flush()
        os.write(status_fd, (json.dumps(result, sort_keys=True, separators=(',', ':')) + '\n').encode())
        os.close(status_fd)
        return 0 if result['status'] == 'COMPLETE' else EXIT_CODES[result['status']]
    status, sha256, reason, applied = dispatch(arguments)
    sys.stdout.flush()
    try:
        line = status_line(status, sha256, reason, applied)
    except ValueError:   # a non-finite value in `applied`; the status itself must still be reported
        line = status_line(status, sha256, reason, {'applied_not_serializable': True})
    os.write(status_fd, (line + '\n').encode())
    os.close(status_fd)
    return EXIT_CODES[status]
