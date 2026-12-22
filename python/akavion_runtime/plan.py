"""Strict, independent re-validation of an `akavion.strategy-plan.v0` plan.

The planner (`akavion plan --strategy`) is not trusted here: the adapter
re-checks the plan's identity (sha256 of the exact file bytes), its shape (no
unknown keys, exact types, no nan/inf) and its semantics (every claimed
resolution follows from the inputs, every algorithm change is declared, every
guarded strategy is inside the runtime's supported envelope). Every check
fails closed with a contract status:

- INVALID: unreadable bytes, TOML syntax, unknown or missing keys, wrong types;
- REJECTED: digest mismatch, internal inconsistency, undeclared relaxation;
- UNSUPPORTED: a well-formed request this runtime does not implement.
"""
from dataclasses import dataclass
import hashlib
import math
import re
import tomllib

from .rescore_fusion import RATIO_AT_LOSS_ONLY
from .status import invalid, rejected, require, unsupported

PLAN_SCHEMA = 'akavion.strategy-plan.v0'
STRATEGY_SCHEMA = 'akavion.strategy.v0'
BACKEND = 'trl_grpo'
ADAPTER_MODULE = 'akavion_runtime'
ADAPTER_INTERFACE = 'akavion.runtime.status.v0'
SUPPORTED_STACK = {
    'trl_commit': 'def29c3fac07df25698a7b4aed8b1dcaf85457ce',
    'transformers_version': '4.56.2',
    'torch_version': '2.11.0',
    'peft_version': '0.17.1',
    'accelerate_version': '1.11.0',
}
REWARDS = ('gsm8k_final_answer',)
FIXED_ALLOCATIONS = ((4, 8), (8, 4))
STRATEGIES = ('rollout_allocation', 'zero_advantage_elision', 'fused_lm_head', 'rescore_fusion',
              'zero_advantage_row_packing')
# Only a changed rollout allocation changes the algorithm; every other strategy keeps it, so it can never be a
# declared relaxation (the planner refuses the same).
RELAXABLE = ('rollout_allocation',)
# Strategy classes in precedence order; plan_class is the highest one present.
CLASSES = ('unchanged', 'E', 'experimental_guarded', 'R')
# Loss types implemented by the pinned TRL def29c3 _compute_loss; anything else would fail only after the model
# is loaded and the first batch generated.
LOSS_TYPES = ('grpo', 'bnpo', 'dr_grpo', 'dapo', 'luspo', 'cispo', 'sapo', 'vespo')
ELISION_OPTIMIZERS = ('adamw_torch', 'adamw_torch_fused')
ELISION_RESOLUTION = {
    'enabled': True,
    'trigger': 'all_advantages_finite_and_exactly_zero',
    'forward': 'always',
    'nonfinite_loss_fallback': 'ordinary_backward',
    'loss_denominator': 'unchanged',
    'sync_microstep': 'never_elided',
    'optimizer_transition': 'unchanged',
    'grad_scaler': 'not_used',
}
# Experimental opt-in only (Opus zero-signal native review v1): a finite forward loss does not certify a
# finite backward (0 * f' at a singularity), and the native evidence is operator-level, not training_step.
ELISION_OBLIGATIONS = ['runtime_guard_counts', 'native_training_step_a_a', 'finite_backward_unverified',
                       'numerics_measurement', 'outcome_evaluation']
ALLOCATION_OBLIGATIONS = ['outcome_evaluation']
FUSED_RESOLUTION = {'mode': 'native_trl', 'source': 'trl_add_fused_lm_head'}
# Exact-update SDK strategies (rescore_fusion.py, row_packing.py,
# composed.py). Every resolved rule is one fixed value, so a plan cannot weaken it; only `composition` varies, and
# it is derived: "composed_exact" when both are applied, else "alone".
COMPOSITIONS = ('alone', 'composed_exact')
FUSION_RESOLUTION = {
    'enabled': True,
    'rescoring_pass': 'skipped_when_aligned',
    'old_logprobs': 'update_forward_detached',
    'engine_mismatch_ratio': 'fused_into_loss_forward',
    'ratio_summation_layout': 'whole_rollout_batch',
    'fallback': 'pinned_path_per_rollout_batch',
    'stale_policy': 'refuse',
}
FUSION_OBLIGATIONS = ['runtime_guard_counts', 'numerics_measurement']
PACKING_RESOLUTION = {
    'enabled': True,
    'trigger': 'row_advantage_finite_and_exactly_zero',
    'packing': 'nonzero_rows_in_window_order',
    'partial_pack': 'scaled_to_nominal_denominator',
    'leftover_microsteps': 'zero_loss_no_graph',
    'zero_row_witness': 'finite_forward_required',
    'backward_probe': 'sampled_first_8_every_32',   # elision.PROBE_FIRST, elision.PROBE_EVERY
    'probe_failure': 'disable_for_run',
    'optimizer_transition': 'unchanged',
}
# Exact over the reals only given a finite backward of the zero rows, which the probe samples and nothing certifies.
PACKING_OBLIGATIONS = ['runtime_guard_counts', 'finite_backward_unverified', 'numerics_measurement']

HEX64 = re.compile(r'[0-9a-f]{64}')
INT, FLOAT, BOOL, STR = 'int', 'float', 'bool', 'str'

# Customer-owned GRPOConfig values, copied verbatim into GRPOConfig. Only the
# rollout_allocation resolution may differ from the strategy input, and only
# when it is declared.
TRAINING_REQUIRED = {
    'max_steps': INT, 'seed': INT, 'learning_rate': FLOAT, 'per_device_train_batch_size': INT,
    'gradient_accumulation_steps': INT, 'generation_batch_size': INT, 'num_generations': INT,
    'max_completion_length': INT, 'temperature': FLOAT, 'loss_type': STR, 'scale_rewards': BOOL, 'beta': FLOAT,
    'epsilon': FLOAT, 'entropy_coef': FLOAT, 'use_adaptive_entropy': BOOL, 'top_entropy_quantile': FLOAT,
    'max_grad_norm': FLOAT, 'weight_decay': FLOAT, 'optim': STR, 'lr_scheduler_type': STR, 'bf16': BOOL,
    'fp16': BOOL, 'gradient_checkpointing': BOOL, 'use_vllm': BOOL,
}
TRAINING_OPTIONAL = {
    'vllm_mode': STR, 'vllm_gpu_memory_utilization': FLOAT, 'vllm_max_model_length': INT,
    'vllm_enable_sleep_mode': BOOL, 'vllm_importance_sampling_correction': BOOL,
}


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def kind_of(value):
    # bool is a subclass of int in Python; TOML keeps them distinct, and so do we.
    if type(value) is bool:
        return BOOL
    if type(value) is int:
        return INT
    if type(value) is float:
        return FLOAT
    if type(value) is str:
        return STR
    if type(value) is list:
        return 'list'
    if type(value) is dict:
        return 'table'
    return type(value).__name__


def table(parent, key, path, required=True):
    value = parent.get(key)
    if value is None and not required:
        return None
    require(value is not None, invalid('missing_key', f'{path}.{key}'.lstrip('.')))
    require(kind_of(value) == 'table', invalid('wrong_type', f'{path}.{key} must be a table'.lstrip('.')))
    return value


def fields(data, path, required, optional=None):
    """Exact key set with exact scalar kinds. Returns `data` unchanged."""
    optional = optional or {}
    for key in data:
        require(key in required or key in optional, invalid('unknown_key', f'{path}.{key}'))
    for key, kind in required.items():
        require(key in data, invalid('missing_key', f'{path}.{key}'))
    for key, value in data.items():
        kind = required.get(key, optional.get(key))
        if kind == 'strings':
            require(kind_of(value) == 'list' and all(kind_of(v) == STR for v in value),
                    invalid('wrong_type', f'{path}.{key} must be an array of strings'))
        elif kind == 'table':
            require(kind_of(value) == 'table', invalid('wrong_type', f'{path}.{key} must be a table'))
        elif kind is not None:
            require(kind_of(value) == kind, invalid('wrong_type', f'{path}.{key} must be {kind}'))
            if kind == FLOAT:
                require(math.isfinite(value), invalid('nonfinite_float', f'{path}.{key}'))
    return data


@dataclass(frozen=True)
class Plan:
    """A validated plan. `data` is the parsed TOML; derived values are explicit."""
    data: dict
    sha256: str
    allocation_applied: bool
    elision_enabled: bool
    rescore_fusion_enabled: bool
    row_packing_enabled: bool

    @property
    def composition(self):
        """How the two exact-update strategies run: one hook for both, or each alone."""
        return 'composed_exact' if self.rescore_fusion_enabled and self.row_packing_enabled else 'alone'

    @property
    def training(self):
        return self.data['training']

    @property
    def lora(self):
        return self.data.get('lora')

    @property
    def multi_process(self):
        launch = self.data['launch']
        return launch['world_size'] != 1 or launch['distributed'] != 'none'


def read_plan(path, expect_sha256):
    """Identity first, then shape, then semantics."""
    require(isinstance(expect_sha256, str) and HEX64.fullmatch(expect_sha256) is not None,
            invalid('expect_sha256_malformed', 'expected 64 lowercase hex characters'))
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise invalid('plan_unreadable', f'{type(exc).__name__}') from None
    observed = sha256_hex(data)
    require(observed == expect_sha256, rejected('plan_digest_mismatch', f'observed {observed}'))
    return parse_plan(data, observed)


def parse_plan(data, sha256):
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError:
        raise invalid('plan_not_utf8') from None
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise invalid('plan_toml_syntax', str(exc)[:200]) from None
    return validate(doc, sha256)


def validate(doc, sha256):
    require(doc.get('schema_version') == PLAN_SCHEMA, invalid('schema_version', repr(doc.get('schema_version'))[:80]))
    top = {'schema_version': STR, 'evidence': STR, 'plan_class': STR, 'algorithm_changed': BOOL, 'experimental': BOOL,
           'provenance': 'table', 'backend': 'table', 'model': 'table', 'dataset': 'table', 'launch': 'table',
           'training': 'table', 'contract': 'table', 'strategies': 'table'}
    fields(doc, '', top, {'lora': 'table'})
    require(doc['evidence'] == 'planned_not_executed', invalid('evidence_value', doc['evidence']))

    provenance = fields(table(doc, 'provenance', ''), 'provenance',
                        {'planner': STR, 'planner_version': STR, 'strategy_schema_version': STR, 'strategy_sha256': STR})
    require(provenance['strategy_schema_version'] == STRATEGY_SCHEMA, invalid('strategy_schema_version'))
    require(HEX64.fullmatch(provenance['strategy_sha256']) is not None, invalid('strategy_sha256_malformed'))

    backend = fields(table(doc, 'backend', ''), 'backend',
                     dict({'name': STR, 'adapter_module': STR, 'adapter_interface': STR},
                          **{k: STR for k in SUPPORTED_STACK}))
    require(backend['name'] == BACKEND, unsupported('backend_unsupported', backend['name']))
    require(backend['adapter_module'] == ADAPTER_MODULE, rejected('adapter_module_mismatch', backend['adapter_module']))
    require(backend['adapter_interface'] == ADAPTER_INTERFACE, rejected('adapter_interface_mismatch'))
    for key, pin in SUPPORTED_STACK.items():
        require(backend[key] == pin, unsupported('backend_stack_unsupported', f'{key}={backend[key]} (supported {pin})'))

    model = fields(table(doc, 'model', ''), 'model', {'id': STR, 'revision': STR, 'architecture': STR})
    require(model['id'] != '' and model['revision'] != '', invalid('model_identity_empty'))
    require(model['architecture'] in ('dense', 'moe'), invalid('model_architecture', model['architecture']))

    dataset = fields(table(doc, 'dataset', ''), 'dataset',
                     {'id': STR, 'config': STR, 'split': STR, 'revision': STR, 'reward': STR}, {'prompt_suffix': STR})
    require(all(dataset[k] != '' for k in ('id', 'config', 'split', 'revision')), invalid('dataset_identity_empty'))
    require(dataset['reward'] in REWARDS, unsupported('reward_unsupported', dataset['reward']))

    launch = fields(table(doc, 'launch', ''), 'launch', {'world_size': INT, 'distributed': STR})
    require(launch['world_size'] >= 1, invalid('world_size'))
    require(launch['distributed'] in ('none', 'ddp', 'deepspeed', 'fsdp'), invalid('distributed', launch['distributed']))
    require(launch['distributed'] in ('none', 'ddp'), unsupported('distributed_unsupported', launch['distributed']))
    require(launch['distributed'] != 'none' or launch['world_size'] == 1, rejected('world_size_without_distributed'))

    lora = table(doc, 'lora', '', required=False)
    if lora is not None:
        fields(lora, 'lora', {'r': INT, 'lora_alpha': INT, 'lora_dropout': FLOAT, 'target_modules': 'strings',
                              'bias': STR})
        require(lora['r'] >= 1 and lora['lora_alpha'] >= 1, invalid('lora_rank_or_alpha'))
        require(0.0 <= lora['lora_dropout'] < 1.0, invalid('lora_dropout'))
        require(lora['target_modules'] and all(lora['target_modules']), invalid('lora_target_modules'))
        require(lora['bias'] == 'none', unsupported('lora_bias', lora['bias']))

    training = fields(table(doc, 'training', ''), 'training', TRAINING_REQUIRED, TRAINING_OPTIONAL)
    positive = ('max_steps', 'per_device_train_batch_size', 'gradient_accumulation_steps', 'generation_batch_size',
                'num_generations', 'max_completion_length')
    require(all(training[k] >= 1 for k in positive), invalid('training_nonpositive'))
    require(training['seed'] >= 0, invalid('training_seed'))
    require(training['learning_rate'] > 0.0 and training['temperature'] > 0.0, invalid('training_nonpositive'))
    require(training['max_grad_norm'] >= 0.0 and training['weight_decay'] >= 0.0 and training['beta'] >= 0.0
            and training['epsilon'] >= 0.0, invalid('training_negative'))
    require(not (training['bf16'] and training['fp16']), invalid('training_bf16_and_fp16'))
    require(training['loss_type'] in LOSS_TYPES, unsupported('loss_type_unsupported', training['loss_type']))
    if 'vllm_mode' in training:
        require(training['vllm_mode'] in ('colocate', 'server'), invalid('vllm_mode', training['vllm_mode']))
    require(training['generation_batch_size'] == training['per_device_train_batch_size'] *
            training['gradient_accumulation_steps'] * launch['world_size'],
            rejected('generation_batch_not_learner_batch',
                     'generation_batch_size must equal per_device_train_batch_size * gradient_accumulation_steps '
                     '* world_size'))
    require(training['generation_batch_size'] % training['num_generations'] == 0,
            rejected('generation_batch_not_divisible'))

    contract = fields(table(doc, 'contract', ''), 'contract', {'declared_relaxations': 'strings'})
    relaxations = contract['declared_relaxations']
    require(len(set(relaxations)) == len(relaxations) and set(relaxations) <= set(RELAXABLE),
            invalid('declared_relaxations', repr(relaxations)[:120]))

    strategies = fields(table(doc, 'strategies', ''), 'strategies', {k: 'table' for k in STRATEGIES})
    allocation_class, applied = rollout_allocation(strategies['rollout_allocation'], training, relaxations)
    elision_class, enabled = zero_advantage_elision(strategies['zero_advantage_elision'], training, model, launch)
    fused_lm_head(strategies['fused_lm_head'])
    fusion_class, fusion = rescore_fusion(strategies['rescore_fusion'], training, model, launch, lora)
    packing_class, packing = zero_advantage_row_packing(strategies['zero_advantage_row_packing'], training, model,
                                                        launch, lora)
    # Elision and the two exact-update strategies both rewrite the zero-advantage backward or the loss forward;
    # no composition of them is implemented or measured.
    require(not (enabled and (fusion or packing)),
            unsupported('strategy_combination_unsupported', 'strategies.zero_advantage_elision'))
    composition = 'composed_exact' if fusion and packing else 'alone'
    for name, applied_here in (('rescore_fusion', fusion), ('zero_advantage_row_packing', packing)):
        if applied_here:
            require(strategies[name]['resolved']['composition'] == composition,
                    rejected('composition_mismatch', f'strategies.{name}.resolved.composition must be {composition}'))

    expected_class = max((allocation_class, elision_class, 'unchanged', fusion_class, packing_class),
                         key=CLASSES.index)
    require(doc['plan_class'] == expected_class, rejected('plan_class_mismatch',
                                                          f"{doc['plan_class']} != {expected_class}"))
    require(doc['algorithm_changed'] is (expected_class == 'R'), rejected('algorithm_changed_mismatch'))
    # An R plan must not hide an experimental strategy behind its higher-precedence class.
    require(doc['experimental'] is (enabled or packing), rejected('experimental_flag_mismatch'))
    return Plan(data=doc, sha256=sha256, allocation_applied=applied, elision_enabled=enabled,
                rescore_fusion_enabled=fusion, row_packing_enabled=packing)


def strategy_head(entry, path, statuses, classes, lists, tables, optional_tables=()):
    keys = {'status': STR, 'class': STR}
    keys.update({k: 'strings' for k in lists})
    keys.update({k: 'table' for k in tables})
    fields(entry, path, keys, {k: 'table' for k in optional_tables})
    require(entry['status'] in statuses, invalid('strategy_status', f"{path}.status={entry['status']}"))
    require(entry['class'] in classes, invalid('strategy_class', f"{path}.class={entry['class']}"))
    return entry


def rollout_allocation(entry, training, relaxations):
    """Fixed allocation only. A change of group shape is an algorithm change (class R), never exact scheduling:
    the group-mean baseline is taken over a different number of samples and each prompt's weight in the
    Dr.GRPO sum is completions_per_prompt / generation_batch_size."""
    path = 'strategies.rollout_allocation'
    head = {k: entry[k] for k in entry if k != 'quality_guarantee'}
    strategy_head(head, path, ('applied', 'baseline'), ('R', 'unchanged'),
                  ('changed_training_fields', 'evidence_obligations'), ('baseline', 'resolved'), ('requested',))
    pair = {'prompts_per_batch': INT, 'completions_per_prompt': INT}
    requested = entry.get('requested')
    if requested is not None:
        fields(requested, f'{path}.requested', dict(pair, mode=STR))
        require(requested['mode'] in ('fixed', 'adaptive'), invalid('allocation_mode', requested['mode']))
        require(requested['mode'] == 'fixed', unsupported('adaptive_allocation_unsupported',
                                                          'only fixed allocations are implemented'))
    baseline = fields(entry['baseline'], f'{path}.baseline', pair)
    resolved = fields(entry['resolved'], f'{path}.resolved',
                      dict(pair, num_generations=INT, generation_batch_size=INT))
    shape = lambda t: (t['prompts_per_batch'], t['completions_per_prompt'])
    require(all(v >= 1 for v in shape(baseline) + shape(resolved)), invalid('allocation_nonpositive'))
    require(resolved['num_generations'] == resolved['completions_per_prompt'] and
            resolved['generation_batch_size'] == resolved['prompts_per_batch'] * resolved['completions_per_prompt'],
            rejected('allocation_resolution_inconsistent'))
    require(requested is None or shape(requested) == shape(resolved), rejected('allocation_request_not_resolved'))
    require(training['num_generations'] == resolved['num_generations'] and
            training['generation_batch_size'] == resolved['generation_batch_size'],
            rejected('resolved_training_mismatch', 'training table must equal the resolved allocation'))
    baseline_batch = baseline['prompts_per_batch'] * baseline['completions_per_prompt']
    # The strategy never changes the learner batch: only how one generation batch splits into groups.
    require(baseline_batch == resolved['generation_batch_size'], rejected('allocation_changes_generation_batch'))
    changed = sorted(k for k, base in (('num_generations', baseline['completions_per_prompt']),
                                       ('generation_batch_size', baseline_batch)) if resolved[k] != base)
    applied = shape(resolved) != shape(baseline)
    require(entry['status'] == ('applied' if applied else 'baseline'), rejected('allocation_status_mismatch'))
    require(entry['class'] == ('R' if applied else 'unchanged'),
            rejected('allocation_class_mismatch', 'a changed group shape is an algorithm change (R)'))
    require(sorted(entry['changed_training_fields']) == changed, rejected('allocation_changed_fields_mismatch'))
    # An applied allocation carries no quality guarantee: the S1 H2 8x4 arm had held-out deficits on all three
    # confirmation seeds. Admission is the declared relaxation; quality is an outcome to evaluate.
    require(entry.get('quality_guarantee') == ('none' if applied else None),
            rejected('allocation_quality_guarantee', 'applied allocations must state quality_guarantee = "none"'))
    require(entry['evidence_obligations'] == (ALLOCATION_OBLIGATIONS if applied else []),
            rejected('allocation_obligations'))
    if applied:
        require(requested is not None, rejected('allocation_not_requested',
                                                'a changed allocation must echo the request that caused it'))
        require(shape(resolved) in FIXED_ALLOCATIONS,
                unsupported('allocation_shape_unsupported', f'{shape(resolved)} not in {FIXED_ALLOCATIONS}'))
        require('rollout_allocation' in relaxations, rejected('undeclared_relaxation', 'rollout_allocation'))
    return entry['class'], applied


def zero_advantage_elision(entry, training, model, launch):
    path = 'strategies.zero_advantage_elision'
    strategy_head(entry, path, ('applied', 'disabled'), ('experimental_guarded', 'unchanged'), ('evidence_obligations',),
                  ('resolved',), ('requested',))
    requested = entry.get('requested')
    if requested is not None:
        fields(requested, f'{path}.requested', {'enabled': BOOL}, {'experimental': BOOL})
    resolved = entry['resolved']
    enabled = resolved.get('enabled')
    require(kind_of(enabled) == BOOL, invalid('wrong_type', f'{path}.resolved.enabled must be bool'))
    require(requested is None or requested['enabled'] is enabled, rejected('elision_request_not_resolved'))
    if not enabled:
        fields(resolved, f'{path}.resolved', {'enabled': BOOL})
        require(entry['status'] == 'disabled' and entry['class'] == 'unchanged' and entry['evidence_obligations'] == [],
                rejected('elision_disabled_inconsistent'))
        return 'unchanged', False
    require(requested is not None and requested.get('experimental') is True,
            rejected('experimental_opt_in_required', 'elision is an experimental, runtime-checked, unverified option'))
    fields(resolved, f'{path}.resolved', {k: (BOOL if k == 'enabled' else STR) for k in ELISION_RESOLUTION})
    require(resolved == ELISION_RESOLUTION, unsupported('elision_semantics_unsupported',
                                                        'the runtime implements exactly one elision rule'))
    require(entry['status'] == 'applied' and entry['class'] == 'experimental_guarded',
            rejected('elision_status_or_class'))
    require(entry['evidence_obligations'] == ELISION_OBLIGATIONS, rejected('elision_obligations'))
    # Static envelope: each of these adds a gradient source that is not multiplied by the advantage, or a
    # gradient path (fp16 GradScaler, sharded engines, MoE routing) the equivalence evidence does not cover.
    guards = (
        (training['loss_type'] == 'dr_grpo', 'loss_type'),
        (training['beta'] == 0.0, 'beta'),
        (training['entropy_coef'] == 0.0, 'entropy_coef'),
        (training['use_adaptive_entropy'] is False, 'use_adaptive_entropy'),
        (training['top_entropy_quantile'] == 1.0, 'top_entropy_quantile'),
        (training['fp16'] is False, 'fp16'),
        (training['optim'] in ELISION_OPTIMIZERS, 'optim'),
        (model['architecture'] == 'dense', 'architecture'),
        (launch['distributed'] in ('none', 'ddp'), 'distributed'),
    )
    for ok, name in guards:
        require(ok, unsupported('elision_guard_failed', name))
    return 'experimental_guarded', True


def fused_lm_head(entry):
    """At TRL def29c3, GRPOTrainer.__init__ applies add_fused_lm_head unconditionally: it is the native
    baseline, not an Akavion change, and it cannot be disabled."""
    path = 'strategies.fused_lm_head'
    strategy_head(entry, path, ('native_baseline',), ('unchanged',), ('evidence_obligations',), ('resolved',),
                  ('requested',))
    requested = entry.get('requested')
    if requested is not None:
        fields(requested, f'{path}.requested', {'mode': STR})
        require(requested['mode'] == 'native_trl',
                unsupported('fused_lm_head_not_disableable', 'always on at the pinned TRL def29c3'))
    fields(entry['resolved'], f'{path}.resolved', {'mode': STR, 'source': STR})
    require(entry['resolved'] == FUSED_RESOLUTION, unsupported('fused_lm_head_mode_unsupported'))
    require(entry['evidence_obligations'] == ['verify_native_present'], rejected('fused_lm_head_obligations'))


def exact_update_head(entry, path, applied_class, requested_optional):
    """The shared head of the two exact-update strategies: (requested, resolved, enabled). A disabled entry is
    fully checked here."""
    strategy_head(entry, path, ('applied', 'disabled'), (applied_class, 'unchanged'), ('evidence_obligations',),
                  ('resolved',), ('requested',))
    requested = entry.get('requested')
    if requested is not None:
        fields(requested, f'{path}.requested', {'enabled': BOOL}, requested_optional)
    resolved = entry['resolved']
    require('enabled' in resolved, invalid('missing_key', f'{path}.resolved.enabled'))
    enabled = resolved['enabled']
    require(kind_of(enabled) == BOOL, invalid('wrong_type', f'{path}.resolved.enabled must be bool'))
    name = path.rsplit('.', 1)[1]
    require(requested is None or requested['enabled'] is enabled, rejected(f'{name}_request_not_resolved'))
    if not enabled:
        fields(resolved, f'{path}.resolved', {'enabled': BOOL})
        require(entry['status'] == 'disabled' and entry['class'] == 'unchanged' and entry['evidence_obligations'] == [],
                rejected(f'{name}_disabled_inconsistent'))
    else:
        require(requested is not None, rejected(f'{name}_not_requested',
                                                'an applied strategy must echo the request that caused it'))
    return requested, resolved, enabled


def single_process(launch):
    """(ok, key) for one process, naming `launch.distributed` only when the process count is already 1, as the
    planner does."""
    if launch['world_size'] == 1:
        return launch['distributed'] == 'none', 'launch.distributed'
    return False, 'launch.world_size'


def exact_update_resolution(entry, path, resolved, rule, applied_class, obligations):
    """Exactly one rule (plus the derived `composition`), the applied status and class, and the obligations."""
    name = path.rsplit('.', 1)[1]
    keys = {k: (BOOL if k == 'enabled' else STR) for k in rule}
    fields(resolved, f'{path}.resolved', dict(keys, composition=STR))
    require({k: v for k, v in resolved.items() if k != 'composition'} == rule and
            resolved['composition'] in COMPOSITIONS,
            unsupported(f'{name}_semantics_unsupported', 'the runtime implements exactly one rule'))
    require(entry['status'] == 'applied' and entry['class'] == applied_class, rejected(f'{name}_status_or_class'))
    require(entry['evidence_obligations'] == obligations, rejected(f'{name}_obligations'))


def rescore_fusion(entry, training, model, launch, lora):
    """Class E: skip TRL's no-gradient rescoring pass when generation is aligned with the optimizer step and fuse the
    engine-mismatch ratio into the loss forward (rescore_fusion.py). Static guards, each the planner's reason."""
    path = 'strategies.rescore_fusion'
    requested, resolved, enabled = exact_update_head(entry, path, 'E', {})
    if not enabled:
        return 'unchanged', False
    exact_update_resolution(entry, path, resolved, FUSION_RESOLUTION, 'E', FUSION_OBLIGATIONS)
    guards = (
        # without vLLM the pinned trainer has no separate rescoring pass at aligned generation: nothing to fuse
        (training['use_vllm'] is True, 'training.use_vllm'),
        (training.get('vllm_importance_sampling_correction') is True, 'training.vllm_importance_sampling_correction'),
        # the hook falls back on more than one process
        single_process(launch),
        # old == new.detach() needs a deterministic training-mode forward
        (lora is None or lora['lora_dropout'] == 0.0, 'lora.lora_dropout'),
        # an MoE router may draw at random in training mode (router jitter, sampled experts); dense evidence only
        (model['architecture'] == 'dense', 'model.architecture'),
        # runtime-only: loss types that read the ratio beyond the final multiplication (vespo) are not fused
        (training['loss_type'] in RATIO_AT_LOSS_ONLY, 'training.loss_type'),
    )
    for ok, key in guards:
        require(ok, unsupported('rescore_fusion_incompatible', key))
    return 'E', True


def zero_advantage_row_packing(entry, training, model, launch, lora):
    """Experimental: pack the non-zero-advantage rows of an accumulation window into ceil(n / B) microbatches
    (row_packing.py). Exact over the reals given a finite backward of the zero rows, which is only sampled."""
    path = 'strategies.zero_advantage_row_packing'
    requested, resolved, enabled = exact_update_head(entry, path, 'experimental_guarded', {'experimental': BOOL})
    if not enabled:
        return 'unchanged', False
    require(requested.get('experimental') is True,
            rejected('experimental_opt_in_required', f'{path}.experimental: row packing is an experimental, '
                                                     'runtime-checked, unverified option'))
    exact_update_resolution(entry, path, resolved, PACKING_RESOLUTION, 'experimental_guarded', PACKING_OBLIGATIONS)
    guards = (
        # elision's static envelope: no gradient source that is not multiplied by the advantage, no GradScaler,
        # an optimizer that steps only in the Trainer's transition, no expert routing
        (training['loss_type'] == 'dr_grpo', 'training.loss_type'),
        (training['beta'] == 0.0, 'training.beta'),
        (training['entropy_coef'] == 0.0, 'training.entropy_coef'),
        (training['use_adaptive_entropy'] is False, 'training.use_adaptive_entropy'),
        (training['top_entropy_quantile'] == 1.0, 'training.top_entropy_quantile'),
        (training['fp16'] is False, 'training.fp16'),
        (training['optim'] in ELISION_OPTIMIZERS, 'training.optim'),
        (model['architecture'] == 'dense', 'model.architecture'),
        # the hook's own envelope: one process, a window of several microbatches, the scoring forward's recorded
        # old log-probabilities and ratio (vLLM with the correction), a deterministic forward
        single_process(launch),
        (training['gradient_accumulation_steps'] > 1, 'training.gradient_accumulation_steps'),
        (training['use_vllm'] is True, 'training.use_vllm'),
        (training.get('vllm_importance_sampling_correction') is True, 'training.vllm_importance_sampling_correction'),
        (lora is None or lora['lora_dropout'] == 0.0, 'lora.lora_dropout'),
    )
    for ok, key in guards:
        require(ok, unsupported('zero_advantage_row_packing_incompatible', key))
    return 'experimental_guarded', True
