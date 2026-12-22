"""Fixed-work SDK replay diagnostics; no numerical admission or product verdict.

Replays initial state and every update with strict source/shape checks, typed
JSON and tensor serialization. Candidate paths rescore at their own weights.
Byte signed-zero and finite/undefined metric comparisons are diagnostics, not
proofs of numerical correctness or authorization for a production strategy.
"""
import hashlib
import math
import random

from . import composed, rescore_fusion as fusion, row_packing, pins
from .replay_io import canonical, fields
from .status import invalid, require, unsupported

BATCH_KEYS = {'prompt_ids', 'prompt_mask', 'completion_ids', 'completion_mask', 'advantages',
              'num_items_in_batch', 'rollout_row', 'sampling_per_token_logps',
              'old_per_token_logps', 'importance_sampling_ratio'}
RECOMPUTED = ('old_per_token_logps', 'importance_sampling_ratio', row_packing.SCORED_ENTROPY)


def tensor_bytes(tensor):
    import torch
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def model_identity(model):
    """Hash ALL trainable/frozen parameters and buffers, including dtype/shape."""
    result = {}
    for kind, values in (('trainable', [(n, p) for n,p in model.named_parameters() if p.requires_grad]),
                         ('frozen', [(n, p) for n,p in model.named_parameters() if not p.requires_grad]),
                         ('buffers', list(model.named_buffers()))):
        hasher = hashlib.sha256()
        for name, tensor in values:
            hasher.update(canonical([name, str(tensor.dtype), list(tensor.shape)]))
            hasher.update(tensor_bytes(tensor))
        result[kind] = hasher.hexdigest()
    return result


def state_tensors(trainer, initial=False):
    result, steps = {}, {}
    optimizer = getattr(trainer.optimizer, 'optimizer', trainer.optimizer)
    for name, parameter in trainer.model.named_parameters():
        if not parameter.requires_grad:
            continue
        result['params.'+name] = parameter.detach()
        if not initial:
            state = optimizer.state.get(parameter, {})
            require(set(state) == {'step', 'exp_avg', 'exp_avg_sq'}, unsupported('adamw_state_unsupported'))
            for slot, prefix in (('exp_avg', 'm1'), ('exp_avg_sq', 'm2')):
                result[prefix+'.'+name] = state[slot].detach()
            steps[name] = float(state['step'])
    require(result, unsupported('no_trainable_parameters'))
    return result, dict(global_step=trainer.state.global_step,
                        learning_rates=[] if initial else trainer.lr_scheduler.get_last_lr(), optimizer_steps=steps)


def state_identity(tensors):
    """Canonical logical byte digests, independent of safetensors header ordering.

    Slice B can establish A/A and candidate A/B byte identity after raw purge,
    including both moments, without pretending equal P statistics imply equality.
    """
    result = {}
    for group in ('params','m1','m2'):
        hasher = hashlib.sha256()
        for name in sorted(k for k in tensors if k.startswith(group+'.')):
            tensor = tensors[name]
            hasher.update(canonical([name,str(tensor.dtype),list(tensor.shape)]))
            hasher.update(tensor_bytes(tensor))
        result[group] = hasher.hexdigest()
    return result


def ratio(numerator, denominator):
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        return dict(value=None, undefined='nonfinite_norm')
    if denominator == 0:
        return dict(value=0.0 if numerator == 0 else None,
                    undefined=None if numerator == 0 else 'nonzero_over_zero')
    value = numerator/denominator
    return dict(value=value if math.isfinite(value) else None,
                undefined=None if math.isfinite(value) else 'nonfinite_ratio')


def compare(store, reference, other, origin, reference_scalars, other_scalars, *, reference_file, other_file, origin_file):
    """Stream one tensor at a time; all subtractions occur AFTER conversion to f64."""
    import torch
    from safetensors import safe_open
    paths = [store.verified(d, name) for d,name in zip((reference,other,origin),(reference_file,other_file,origin_file))]
    sums = {k: [0.0, 0.0] for k in ('params', 'm1', 'm2')}
    bitwise = value_equal = finite = True
    with safe_open(paths[0], framework='pt') as ref, safe_open(paths[1], framework='pt') as arm, \
            safe_open(paths[2], framework='pt') as start:
        require(set(ref.keys()) == set(arm.keys()), invalid('state_keys'))
        require(set(start.keys()) == {k for k in ref.keys() if k.startswith('params.')}, invalid('origin_keys'))
        for key in ref.keys():
            group = key.split('.', 1)[0]
            require(group in sums, invalid('state_keys'))
            r, a = ref.get_tensor(key), arm.get_tensor(key)
            require(r.shape == a.shape and r.dtype == a.dtype, invalid('state_shape'))
            bitwise &= tensor_bytes(r) == tensor_bytes(a)
            value_equal &= bool(torch.eq(r, a).all())
            finite &= bool(torch.isfinite(r).all() and torch.isfinite(a).all())
            rd, ad = r.double(), a.double()
            sums[group][0] += float((rd-ad).square().sum())
            if group == 'params':
                o = start.get_tensor(key)
                require(o.shape == r.shape and o.dtype == r.dtype, invalid('origin_shape'))
                finite &= bool(torch.isfinite(o).all())
                denominator = rd-o.double()
            else:
                denominator = rd
            sums[group][1] += float(denominator.square().sum())
    movement = math.sqrt(sums['params'][1])
    return dict(bitwise=bitwise, value_equal=value_equal, finite=finite,
                scalar_equal=reference_scalars == other_scalars,
                movement_norm=movement if math.isfinite(movement) else None,
                denominators={k: math.sqrt(d) if math.isfinite(d) else None for k,(_,d) in sums.items()},
                metrics={k: ratio(math.sqrt(n), math.sqrt(d)) for k,(n,d) in sums.items()},
                reference_sha256=reference['sha256'], origin_sha256=origin['sha256'])


def validate_batches(batches, size, steps, corrected):
    import torch
    require(type(batches) is list and len(batches) == steps, invalid('capture_microbatch_count'))
    required = {'prompt_ids', 'prompt_mask', 'completion_ids', 'completion_mask', 'advantages', 'rollout_row',
                'num_items_in_batch'}
    if corrected:
        required |= {'sampling_per_token_logps', 'old_per_token_logps', 'importance_sampling_ratio'}
    keys = set(batches[0])
    require(required <= keys <= BATCH_KEYS, unsupported('capture_batch_key_unsupported'))
    for batch in batches:
        require(set(batch) == keys and all(isinstance(t, torch.Tensor) for t in batch.values()), invalid('capture_batch_shape'))
        for key,tensor in batch.items():
            require(str(tensor.dtype) in ('torch.int64', 'torch.bool', 'torch.float32', 'torch.bfloat16'),
                    invalid('tensor_dtype'))
            if key == 'num_items_in_batch':
                require(tensor.numel() == 1 and tensor.dtype == torch.int64, invalid('capture_batch_shape'))
                continue
            shape = tensor.shape
            if key in ('advantages', 'rollout_row'):
                require(shape == (size,), invalid('capture_batch_shape'))
            else:
                width = batch['prompt_ids'].shape[1] if key.startswith('prompt') else batch['completion_ids'].shape[1]
                expected = (size, 1) if key == 'importance_sampling_ratio' and shape == (size,1) else (size, width)
                require(shape == expected and width > 0, invalid('capture_batch_shape'))
            if key.endswith('_ids') or key == 'rollout_row':
                require(tensor.dtype == torch.int64, invalid('capture_batch_dtype'))
            elif key.endswith('_mask'):
                require(tensor.dtype in (torch.int64, torch.bool) and bool(((tensor == 0)|(tensor == 1)).all()), invalid('capture_batch_mask'))
            else:
                require(tensor.dtype in (torch.float32, torch.bfloat16), invalid('capture_batch_dtype'))
    rows = torch.cat([b['rollout_row'] for b in batches]).cpu()
    require(torch.equal(rows.sort().values, torch.arange(size*steps)), invalid('capture_row_identity'))


def permuted(batches, seed):
    import torch
    sizes = [b['advantages'].size(0) for b in batches]
    order = torch.randperm(sum(sizes), generator=torch.Generator().manual_seed(seed))
    moved = int((order != torch.arange(sum(sizes))).sum())
    merged = {k: torch.cat([b[k] for b in batches])[order] if k != 'num_items_in_batch' else v
              for k,v in batches[0].items()}
    result, start = [], 0
    for size in sizes:
        result.append({k: v[start:start+size] if k != 'num_items_in_batch' else v for k,v in merged.items()})
        start += size
    return result, moved


def permutation_seed(seed, step):
    """Domain-separated window seeds; adjacent arm seeds cannot share a stream by addition."""
    return int.from_bytes(hashlib.sha256(canonical([seed,step])).digest()[:8],'little')


def rng_digest(device):
    import numpy as np
    import torch
    hasher = hashlib.sha256()
    hasher.update(tensor_bytes(torch.get_rng_state()))
    hasher.update(repr(random.getstate()).encode())
    state = np.random.get_state()
    hasher.update(state[0].encode()+state[1].tobytes()+repr(state[2:]).encode())
    if device.type == 'cuda':
        # v1 owns one training device; do not initialize contexts/RNG on
        # unrelated visible GPUs while checking this update path.
        hasher.update(tensor_bytes(torch.cuda.get_rng_state(device)))
    return hasher.hexdigest()


def mirror_weight_sync(model, mode='upstream_peft_merge_unmerge'):
    from . import weight_sync
    weight_sync.validate_mode(mode)
    if mode == weight_sync.OUT_OF_PLACE:
        weight_sync.declaration(mode)
        for _name, _value in weight_sync.named_parameters(model):
            pass  # Materialize the same per-weight arithmetic; no resident engine exists.
        return
    from peft import PeftModel
    if not isinstance(model, PeftModel):
        return
    source = pins.trl_root()/'generation/vllm_generation.py'
    require(hashlib.sha256(source.read_bytes()).hexdigest() == pins.TRL_VLLM_SOURCES['generation/vllm_generation.py'],
            unsupported('weight_sync_source_changed'))
    model.merge_adapter()
    model.unmerge_adapter()


def candidate_coverage(trainer, bundle, steps, measured_packed=None):
    if bundle == 'controls_only':
        return dict(status='not_requested', reason=None, counters={})
    attr = {'rescore_fusion': 'rescore_fusion', 'row_packing': 'akavion_row_packing', 'composed': 'composed_exact'}[bundle]
    counters = getattr(trainer, attr).as_dict()
    reason = None
    if bundle == 'rescore_fusion':
        if any(counters[k] != n for k,n in (('fused_batches',steps),('rollout_batches',steps),
                ('fused_forwards',steps*trainer.args.steps_per_generation),('metric_batches',steps),('fallback_batches',0))):
            reason = 'fusion_not_exercised'
    else:
        microsteps = steps*trainer.args.steps_per_generation
        if counters['microsteps'] != microsteps:
            reason = 'microstep_coverage'
        elif counters['windows'] != steps or counters['packed_windows'] < 1:
            reason = 'packing_not_exercised'
        elif measured_packed is None or measured_packed < 1:
            reason = 'no_measured_packing'
        elif counters['probes'] < 1 or counters['probe_failures'] or counters['disabled']:
            reason = 'probe_not_exercised_or_failed'
        elif bundle == 'row_packing' and (set(counters['ordinary_windows']) - {'first_window','no_zero_row','no_microstep_saved'}
                or sum(counters['ordinary_windows'].values())+counters['packed_windows'] != steps):
            reason = 'ordinary_window_unsupported'
        elif bundle == 'composed' and (counters['rollout_batches'] != steps or counters['one_forward_batches'] != steps
                or counters['metric_batches'] != steps or counters['pinned_batches'] or counters['pinned_windows']
                or counters['late_rescoring_passes'] or set(counters['unpacked_windows']) - {'first_window','no_zero_row','no_microstep_saved'}):
            reason = 'composed_not_exercised'
        elif bundle == 'composed' and (counters['rows'] != counters['gradient_rows']+counters['witness_rows']
                or counters['rows'] != microsteps*trainer.args.per_device_train_batch_size
                or counters['unpacked_microsteps']+counters['pack_microsteps']+counters['empty_microsteps'] != microsteps):
            reason = 'row_coverage'
    return dict(status='insufficient_coverage' if reason else 'observed', reason=reason,
                measured_packed_windows=measured_packed, counters=counters)


def packing_rescore(trainer, batches):
    """Pinned rescore with entropy from the SAME scoring forward, in rollout order."""
    import torch
    merged = composed.merged_rows(batches)
    place = merged['rollout_row']
    order = torch.argsort(place)
    require(torch.equal(place[order],torch.arange(place.numel(),device=place.device)), invalid('capture_row_identity'))
    rows = composed.take(merged,order)
    logps,entropy = composed.score_rows(trainer,trainer.model,rows,compute_entropy=True)
    ratio = composed.mismatch_ratio(trainer,logps,rows,place.numel())
    metrics = fusion.MismatchWindow(policy_step=int(trainer.state.global_step),rows=place.numel())
    metrics.add(logps,rows['sampling_per_token_logps'],rows['completion_mask'],ratio,
                trainer.vllm_importance_sampling_mode in fusion.SEQUENCE_MODES)
    for name,value in metrics.metrics().items():
        trainer._metrics['train'][name].append(value)
    for batch in batches:
        index = batch['rollout_row']
        batch['old_per_token_logps'] = logps[index]
        batch['importance_sampling_ratio'] = ratio[index]
        batch[row_packing.SCORED_ENTROPY] = (entropy[index]*batch['completion_mask']).sum(-1)


def prelude(trainer, batches, bundle, corrected, diagnostic=True):
    """Always discard captured policy values. Never set eligibility to enable a hook."""
    recorded = [b.get('old_per_token_logps') for b in batches]
    for batch in batches:
        for key in RECOMPUTED:
            batch.pop(key, None)
    if not corrected:
        require(bundle == 'controls_only', unsupported('no_engine_mismatch_correction'))
        return None
    rows = sum(b['advantages'].size(0) for b in batches)
    if bundle == 'rescore_fusion':
        trainer.begin_replayed_batch(rows)
    elif bundle == 'composed':
        trainer.composed_exact.rollout_batches += 1
        trainer._composed_batch = None
        reason = trainer.rollout_reason()
        if reason is None:
            trainer.begin_batch(rows)
        else:
            trainer.composed_exact.count(trainer.composed_exact.pinned_batches, reason)
            composed.pinned_rescore(trainer, trainer.model, batches)
    elif bundle == 'row_packing':
        packing_rescore(trainer,batches)
        for batch in batches:
            batch.pop('rollout_row')
    else:
        composed.pinned_rescore(trainer, trainer.model, batches)
    if diagnostic and all(x is not None for x in recorded) and 'old_per_token_logps' in batches[0]:
        return max(float((b['old_per_token_logps']-old).abs()[b['completion_mask'].bool()].max())
                   if bool(b['completion_mask'].any()) else 0.0 for b,old in zip(batches,recorded))
    return None


def recorder_class(base, store, manifest):
    import torch
    class Recorder(base):
        def _generate_and_score_completions(self, *args, **kwargs):
            output = super()._generate_and_score_completions(*args, **kwargs)
            require(set(output) <= BATCH_KEYS-{'rollout_row'}, unsupported('capture_batch_key_unsupported'))
            output['rollout_row'] = torch.arange(output['completion_ids'].size(0), device=output['completion_ids'].device)
            return output

        def _prepare_inputs(self, inputs):
            output = super()._prepare_inputs(inputs)
            if self._step % self.args.steps_per_generation == 0:
                step = int(self.state.global_step)
                batches = self._buffered_inputs
                validate_batches(batches, self.args.per_device_train_batch_size, self.args.steps_per_generation,
                                 self.use_vllm and self.vllm_importance_sampling_correction)
                require(step == len(manifest), invalid('capture_policy_step'))
                descriptor = store.tensors(f'capture/step-{step:05d}.safetensors',
                    {f'mb{j}.{k}':v for j,b in enumerate(batches) for k,v in b.items()})
                manifest.append(dict(step=step, microbatches=len(batches), artifact=descriptor))
            return output
    return Recorder


def replaying_class(base, store, manifest, capture, bundle, seed, diagnostics):
    # Verify/read/permutation/device staging BEFORE train; timing excludes state I/O.
    # Entire bounded fixed-work capture is preloaded; v1 refuses over-budget files.
    import torch
    prepared = []
    for step, item in enumerate(manifest):
        fields(item, ('step','microbatches','artifact'))
        require(item['step'] == step and type(item['microbatches']) is int
                and 1 <= item['microbatches'] <= 65536, invalid('capture_policy_step'))
        values = store.load(item['artifact'], f'capture/step-{step:05d}.safetensors')
        batches = [{} for _ in range(item['microbatches'])]
        for key,value in values.items():
            parts = key.split('.',1)
            require(len(parts) == 2 and parts[0] in {f'mb{j}' for j in range(len(batches))}, invalid('tensor_key'))
            batches[int(parts[0][2:])][parts[1]] = value
        if seed is not None:
            batches, moved = permuted(batches, permutation_seed(seed,step))
            diagnostics['rows_moved'] += moved
        diagnostics['nonzero_advantage_rows'] += sum(int((b['advantages'] != 0).sum()) for b in batches)
        prepared.append(batches)
    class Replaying(base):
        _akavion_scored_entropy = None  # replay prelude supplies the scoring entropy for packing
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.use_vllm = capture['uses_engine']
            self.vllm_importance_sampling_correction = capture['correction']
            self._replay_prepared = []
            for batches in prepared:
                validate_batches(batches, self.args.per_device_train_batch_size, self.args.steps_per_generation,
                                 self.use_vllm and self.vllm_importance_sampling_correction)
                self._replay_prepared.append([{k:v.to(self.accelerator.device) for k,v in b.items()} for b in batches])

        def _prepare_inputs(self, generation_batch):
            require(self.model.training, unsupported('replay_training_only'))
            index = self._step % self.args.steps_per_generation
            step = int(self.state.global_step)
            if index == 0:
                require(step == diagnostics['windows'], invalid('replay_policy_step'))
                self._buffered_inputs = self._replay_prepared[step]
                if self.use_vllm:
                    mirror_weight_sync(self.model, getattr(self, '_akavion_weight_sync_mode', 'upstream_peft_merge_unmerge'))
                fidelity = prelude(self, self._buffered_inputs, bundle, self.use_vllm and self.vllm_importance_sampling_correction, diagnostic=step == 0)
                if step == 0:
                    diagnostics['first_rescore_max_abs'] = fidelity
                diagnostics['windows'] += 1
            return self._buffered_inputs[index]

        def _generate_and_score_completions(self, *args, **kwargs):
            raise unsupported('replay_generation_called')

        def _calculate_rewards(self, *args, **kwargs):
            raise unsupported('replay_rewards_called')
    return Replaying
