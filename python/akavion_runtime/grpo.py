"""The `trl_grpo` backend: a validated plan -> pinned TRL GRPOTrainer (def29c3) -> train.

The adapter maps the plan onto GRPOConfig and changes nothing else:
- `[training]` values go to GRPOConfig verbatim. The only strategy-driven
  values (num_generations, generation_batch_size) already equal the plan's
  rollout_allocation.resolved; the plan check enforces this;
- adapter-owned operational fields (output_dir, no reporting integrations,
  no intermediate checkpoints, per-step logging) affect neither the
  algorithm nor the numerics;
- every other GRPOConfig field is the pinned TRL default, and is recorded
  with its source in events.jsonl;
- the fused LM head is TRL's own unconditional add_fused_lm_head. The
  adapter verifies it is installed on the constructed model; it adds no
  kernel.

Trainer selection. One subclass of the pinned GRPOTrainer, or the class
itself: experimental elision (elision.py); rescore fusion alone
(rescore_fusion.py); zero-advantage row packing alone over the scoring-entropy
class (row_packing.py); both of those at once, the composed exact plan
(composed.py), which is one implementation, not the two stacked. The plan
check refuses elision together with either exact-update strategy.
"""
import hashlib
import os
from pathlib import Path

from . import composed, elision, pins, rescore_fusion, row_packing
from .plan import ELISION_OBLIGATIONS
from .reward import REWARDS
from .status import rejected, require, unsupported

OPERATIONAL = {'report_to': [], 'save_strategy': 'no', 'logging_steps': 1, 'disable_tqdm': True}
OFFLINE_ENV = {'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
               'HF_HUB_DISABLE_TELEMETRY': '1', 'DO_NOT_TRACK': '1',
               'VLLM_NO_USAGE_STATS': '1', 'TOKENIZERS_PARALLELISM': 'false'}


def effective_kwargs(plan, output_dir):
    """GRPOConfig kwargs and the source of every explicitly set key."""
    kwargs = dict(plan.training)
    sources = {k: 'plan' for k in kwargs}
    for key, value in dict(OPERATIONAL, output_dir=str(output_dir)).items():
        require(key not in kwargs, rejected('operational_field_in_training', key))
        kwargs[key] = value
        sources[key] = 'adapter_operational'
    return kwargs, sources


def config_record(args, sources):
    """Every effective GRPOConfig value with its source: plan, adapter_operational or backend_default."""
    values = args.to_dict()
    return {'values': values, 'sources': {k: sources.get(k, 'backend_default') for k in sorted(values)}}


def allocation_applied(plan):
    entry = plan.data['strategies']['rollout_allocation']
    return dict(entry['resolved'], status=entry['status'], **{'class': entry['class']})


def fused_lm_head_installed(trainer):
    """TRL's add_fused_lm_head replaces the base model's forward with a functools.wraps wrapper of the class
    forward, bound on the instance. Check exactly that, on the model the trainer optimizes."""
    model = trainer.model
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    forward = base.__dict__.get('forward')
    function = getattr(forward, '__func__', None)
    return function is not None and getattr(function, '__wrapped__', None) is type(base).forward


def file_digests(paths, root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def load_rows(dataset):
    """GSM8K-shaped rows (question, answer) -> conversational prompts. A local absolute directory is read as a
    Hub-layout snapshot: <dir>/<config>/<split>-*.parquet. A Hub id is read from the local cache only."""
    suffix = dataset.get('prompt_suffix', '')
    source = Path(dataset['id'])
    if source.is_absolute():
        files = sorted((source / dataset['config']).glob(f"{dataset['split']}-*.parquet"))
        require(files, unsupported('dataset_files_missing', f"{dataset['config']}/{dataset['split']}-*.parquet"))
        import pyarrow.parquet as pq
        rows = [r for f in files for r in pq.read_table(f, columns=['question', 'answer']).to_pylist()]
        provenance = {'kind': 'local_directory', 'revision_check': 'not_verifiable_local_path',
                      'files_sha256': file_digests(files, source)}
    else:
        from datasets import load_dataset
        table = load_dataset(dataset['id'], dataset['config'], split=dataset['split'], revision=dataset['revision'])
        require({'question', 'answer'} <= set(table.column_names), unsupported('dataset_columns', 'question, answer'))
        rows = table.select_columns(['question', 'answer']).to_list()
        provenance = {'kind': 'hub_cache', 'revision_check': 'hub_revision_argument'}
    require(rows, unsupported('dataset_empty'))
    prompts = [{'prompt': [{'role': 'user', 'content': r['question'] + suffix}], 'answer': r['answer']} for r in rows]
    return prompts, dict(provenance, rows=len(prompts))


def load_model(plan):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_spec = plan.data['model']
    source = Path(model_spec['id'])
    options = dict(local_files_only=True, trust_remote_code=False)
    if not source.is_absolute():
        options['revision'] = model_spec['revision']
    tokenizer = AutoTokenizer.from_pretrained(model_spec['id'], **options)
    require(tokenizer.chat_template is not None, unsupported('tokenizer_chat_template_missing'))
    dtype = torch.bfloat16 if plan.training['bf16'] else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_spec['id'], dtype=dtype, **options)
    text = model.config.get_text_config()
    routed = any(getattr(text, k, None) for k in ('num_experts', 'num_local_experts', 'n_routed_experts'))
    require(routed == (model_spec['architecture'] == 'moe'),
            rejected('model_architecture_mismatch', f"plan says {model_spec['architecture']}"))
    provenance = {'kind': 'local_directory' if source.is_absolute() else 'hub_cache',
                  'revision_check': 'not_verifiable_local_path' if source.is_absolute() else 'hub_revision_argument',
                  'model_type': model.config.model_type, 'dtype': str(dtype)}
    return tokenizer, model, provenance


def lora_config(plan):
    if plan.lora is None:
        return None
    from peft import LoraConfig
    return LoraConfig(task_type='CAUSAL_LM', **plan.lora)


# The counters each exact-update hook keeps on its trainer: (event key, trainer attribute).
HOOK_COUNTERS = (('rescore_fusion', 'rescore_fusion'), ('row_packing', 'akavion_row_packing'),
                 ('composed_exact', 'composed_exact'))


def hook_counters(trainer):
    """The exact-update hook counters present on `trainer`, by event key."""
    found = {}
    for key, attribute in HOOK_COUNTERS:
        counters = getattr(trainer, attribute, None)
        if counters is not None:
            found[key] = counters.as_dict()
    return found


def callback(events, trainer):
    from transformers import TrainerCallback

    class EventsCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **_):
            counters = getattr(trainer, 'akavion_elision', None)
            events.emit('log', global_step=state.global_step, metrics=logs or {},
                        elision=counters.as_dict() if counters else None, **hook_counters(trainer))

    return EventsCallback()


def elision_applied(plan, counters):
    if not plan.elision_enabled:
        return {'enabled': False}
    record = {'enabled': True, 'experimental': True, 'verification': elision.VERIFICATION,
              'evidence_obligations': ELISION_OBLIGATIONS}
    return dict(record, **counters.as_dict()) if counters else dict(record, run='not_run')


def exact_update_applied(plan, name, trainer=None):
    """`applied` entry of rescore_fusion or zero_advantage_row_packing; `trainer` is the constructed one, if any."""
    enabled = {'rescore_fusion': plan.rescore_fusion_enabled,
               'zero_advantage_row_packing': plan.row_packing_enabled}[name]
    if not enabled:
        return {'enabled': False}
    entry = plan.data['strategies'][name]
    hook = 'composed_exact' if plan.composition == 'composed_exact' else (
        'rescore_fusion' if name == 'rescore_fusion' else 'row_packing')
    # The label of the hook that ran: the composed plan carries row packing's sampled probe, so it is unverified
    # for both entries.
    verification = rescore_fusion.VERIFICATION if hook == 'rescore_fusion' else row_packing.VERIFICATION
    record = {'enabled': True, 'class': entry['class'], 'verification': verification,
              'composition': plan.composition, 'evidence_obligations': entry['evidence_obligations'], 'hook': hook}
    counters = hook_counters(trainer).get(hook) if trainer is not None else None
    return dict(record, counters=counters) if counters is not None else dict(record, run='not_run')


def select_trainer(plan, base, events):
    """(trainer class, extra constructor arguments) for the plan's strategies over `base`, the pinned GRPOTrainer."""
    fusion, packing = plan.rescore_fusion_enabled, plan.row_packing_enabled
    require(not (plan.elision_enabled and (fusion or packing)),
            unsupported('strategy_combination_unsupported', 'strategies.zero_advantage_elision'))
    if plan.elision_enabled:
        return elision.trainer_class(base), {'akavion_events': events}
    if fusion and packing:
        return composed.trainer_class(base), {}
    if fusion:
        return rescore_fusion.trainer_class(base), {}
    if packing:
        return row_packing.trainer_class(row_packing.scored_entropy_trainer_class(base)), {}
    return base, {}


def check_source_shapes(plan, base):
    """The pinned source shapes the selected hooks rely on, checked before any model is loaded (also on --dry-run)."""
    if plan.elision_enabled or plan.row_packing_enabled:
        elision.check_training_step_shape()
    if plan.rescore_fusion_enabled:
        require(rescore_fusion.trainer_shape_ok(base),
                unsupported('rescore_fusion_guard_failed', 'unrecognized_trainer_source'))


def execute(plan, run_dir, events, dry_run, applied):
    """Fill `applied` (the caller keeps it, so a failed run still reports what ran); raise Refusal for anything
    this runtime does not support."""
    require(not plan.multi_process, unsupported('multi_process_launch_not_in_v0',
                                                'world_size > 1 / ddp: the v0 adapter is one process'))
    from . import native
    native.module()
    environment = pins.verify_environment(plan.training['use_vllm'])
    events.emit('environment', **environment)
    os.environ.update(OFFLINE_ENV)
    applied.update(rollout_allocation=allocation_applied(plan), zero_advantage_elision=elision_applied(plan, None),
                   fused_lm_head={'mode': 'native_trl', 'verified': 'not_loaded'},
                   rescore_fusion=exact_update_applied(plan, 'rescore_fusion'),
                   zero_advantage_row_packing=exact_update_applied(plan, 'zero_advantage_row_packing'))

    from trl import GRPOConfig, GRPOTrainer
    from trl.trainer import utils as trl_utils
    require(callable(getattr(trl_utils, 'add_fused_lm_head', None)), unsupported('fused_lm_head_not_present'))
    kwargs, sources = effective_kwargs(plan, run_dir / 'trainer-output')
    try:
        args = GRPOConfig(**kwargs)
    except (ValueError, TypeError) as exc:
        raise unsupported('backend_config_rejected', str(exc)[:300]) from None
    require(args.steps_per_generation == args.gradient_accumulation_steps,
            rejected('steps_per_generation_drift', 'one generation batch per optimizer step is required'))
    check_source_shapes(plan, GRPOTrainer)
    events.emit('effective_config', phase='constructed', **config_record(args, sources))
    if dry_run:
        return

    import transformers
    from datasets import Dataset
    transformers.set_seed(plan.training['seed'])
    tokenizer, model, model_provenance = load_model(plan)
    rows, dataset_provenance = load_rows(plan.data['dataset'])
    events.emit('inputs', model=model_provenance, dataset=dataset_provenance)
    trainer_class, extra = select_trainer(plan, GRPOTrainer, events)
    trainer = trainer_class(model=model, args=args, reward_funcs=REWARDS[plan.data['dataset']['reward']],
                            train_dataset=Dataset.from_list(rows), processing_class=tokenizer,
                            peft_config=lora_config(plan), **extra)
    require(fused_lm_head_installed(trainer), unsupported('fused_lm_head_not_installed'))
    applied['fused_lm_head']['verified'] = True
    events.emit('effective_config', phase='trainer_initialized', **config_record(trainer.args, sources))
    trainer.add_callback(callback(events, trainer))
    try:
        result = trainer.train()
    finally:
        applied['zero_advantage_elision'] = elision_applied(plan, getattr(trainer, 'akavion_elision', None))
        for name in ('rescore_fusion', 'zero_advantage_row_packing'):
            applied[name] = exact_update_applied(plan, name, trainer)
    trainer.save_model(str(run_dir / 'final-model'))
    events.emit('train_end', global_step=trainer.state.global_step, metrics=result.metrics, applied=applied)
