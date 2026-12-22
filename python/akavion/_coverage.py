"""Closed integer projection of the existing composed hook. Local records only."""
from pathlib import Path
import os
import tempfile

from ._files import write, sync_dir

COUNTS = ('rollout_batches', 'one_forward_batches', 'windows', 'packed_windows', 'all_zero_windows',
          'rows', 'gradient_rows', 'witness_rows', 'probes', 'probe_failures', 'late_rescoring_passes')
REASONS = frozenset(('first_window', 'no_zero_row', 'no_microstep_saved', 'nonfinite_advantage',
    'nonfinite_zero_row_forward', 'probe_failed', 'accumulation_window', 'inputs_not_buffered',
    'unexpected_batch_keys', 'row_shape', 'unrecognized_trainer_source', 'tools', 'stochastic_forward',
    'no_engine_mismatch_correction', 'misaligned_generation', 'unsupported_loss_type', 'unknown_ratio_mode',
    'multi_process', 'disabled'))
TABLES = ('pinned_batches', 'unpacked_windows', 'pinned_windows')
LOCAL_COUNTS = ('metric_batches', 'microsteps', 'pack_microsteps', 'empty_microsteps',
                'unpacked_microsteps', 'zero_filled_gradients', 'probe_rows')
PUBLIC_COUNTS = frozenset((*COUNTS, *TABLES, 'nonfinite_state', 'disabled', 'complete'))


def public_counts(record):
    return {key: value for key, value in record['counts'].items() if key in PUBLIC_COUNTS}


def count(value):
    return type(value) is int and 0 <= value <= 1_000_000_000


def snapshot(trainer, completed, *, finished, nonfinite=False):
    """Never copy as_dict(): it includes floats and an open-ended hook vocabulary."""
    result = dict(schema='akavion.composed-coverage-local.v1', status='incomplete',
                  reason='counters_unavailable', completed_steps=completed if count(completed) else 0,
                  counts=None, prefix='warmup_and_window_or_productive_prefix')
    hook = getattr(trainer, 'composed_exact', None)
    if hook is None:
        return result
    values = {key: getattr(hook, key, None) for key in (*COUNTS, *LOCAL_COUNTS)}
    if not all(count(n) for n in values.values()) or type(getattr(hook, 'disabled', None)) is not bool:
        return dict(result, reason='invalid_counters')
    for key in TABLES:
        table = getattr(hook, key, None)
        if (type(table) is not dict or not table.keys() <= REASONS
                or not all(count(n) and n > 0 for n in table.values())):
            return dict(result, reason='invalid_counters')
        values[key] = dict(sorted(table.items()))
    values.update(disabled=hook.disabled, nonfinite_state=bool(nonfinite), complete=False)
    result['counts'] = values
    c = values
    pinned, unpacked, late = (sum(c[key].values()) for key in TABLES)
    if (not count(completed) or c['one_forward_batches'] + pinned != c['rollout_batches']
            or c['windows'] != c['one_forward_batches']
            or c['packed_windows'] + unpacked + late != c['windows']
            or c['all_zero_windows'] > c['packed_windows']
            or c['rows'] != c['gradient_rows'] + c['witness_rows']
            or c['late_rescoring_passes'] != late or c['probe_failures'] > c['probes']
            or c['probes'] > c['packed_windows'] + c['probe_failures']
            or c['probe_failures'] > 0 and not c['disabled']
            or (c['disabled'] or 'probe_failed' in c['pinned_batches'] or 'probe_failed' in c['pinned_windows'])
               and c['probe_failures'] == 0
            or c['pinned_windows'].get('probe_failed', 0) != c['probe_failures']
            or not c['unpacked_windows'].keys() <= {'first_window', 'no_zero_row', 'no_microstep_saved'}
            or not c['pinned_windows'].keys() <= {'nonfinite_advantage', 'nonfinite_zero_row_forward', 'probe_failed'}):
        return dict(result, reason='counter_partition_mismatch')
    args = trainer.args
    size = args.per_device_train_batch_size * args.steps_per_generation
    geometry = (count(size) and size > 0 and args.steps_per_generation == args.gradient_accumulation_steps
                and args.gradient_accumulation_steps > 1)
    if not geometry:
        return dict(result, reason='invalid_geometry')
    if (c['rollout_batches'] != completed or c['rows'] != (c['windows'] - late) * size
            or c['metric_batches'] != c['windows'] - late
            or c['microsteps'] != completed * args.gradient_accumulation_steps
            or c['pack_microsteps'] + c['empty_microsteps'] + c['unpacked_microsteps'] > c['microsteps']):
        return dict(result, reason='coverage_mismatch')
    if not finished:
        return dict(result, reason='training_incomplete')
    values['complete'] = True
    # Complete means every observed optimizer window is accounted for. Disabled,
    # pinned and nonfinite are still explicit facts, not full-method success.
    return dict(result, status='complete', reason=None)


def publish(directory, record):
    with tempfile.TemporaryDirectory(prefix='.composed-coverage-', dir=directory) as staging:
        staged = Path(staging) / 'record.json'
        write(staged, record, 8192)
        os.link(staged, directory / 'composed-coverage-local.json', follow_symlinks=False)
        sync_dir(directory)
    return record['status'] == 'complete'
