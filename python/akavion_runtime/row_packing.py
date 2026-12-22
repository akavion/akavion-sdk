"""Zero-advantage row packing for TRL GRPOTrainer (def29c3) on transformers 4.56.2. A guarded SDK transformation.

Setting: one generation batch per optimizer step, split by TRL into S
micro-batches of B rows that are accumulated into one optimizer step.

Claim (class E, over the reals). Under the guards below, with dr_grpo, no KL
term and no entropy bonus, the loss of the window is

    sum over all rows r of  s_r / (B * max_completion_length * S),
    s_r = sum_t -min(c1_rt * A_r, c2_rt * A_r) * w_r * mask_rt.

A row with A_r exactly zero has s_r = 0 and, wherever its forward has a
finite Jacobian, a zero gradient. So the window's accumulated gradient is
the gradient of the same sum over the non-zero rows only.

Rule. The non-zero rows of the window are packed, in their original order,
into ceil(n / B) micro-batches of B rows. Micro-step j runs TRL's own
`_compute_loss` on pack j; a partial last pack of m rows is scaled by m / B,
which restores the nominal B * max_completion_length denominator. The
remaining micro-steps return a zero loss with no graph. TRL's generation,
shuffle, micro-step count and the Trainer's backward call, gradient
clipping, optimizer step, scheduler step and zero_grad all run unchanged.
When every row is zero the participating parameters get exact-zero
gradients, so AdamW takes the same momentum-only step as the baseline.

What is not preserved bit for bit:
- floating-point summation order: rows meet different batch neighbours and
  the window sum is grouped differently. Exact over the reals, not bitwise;
  the deviation is measured against a baseline whose row order alone is
  permuted (class N);
- the sign of an exact-zero gradient element.

Zero times non-finite. `old_per_token_logps` was computed by TRL's scoring
forward on these rows at these weights, so finite recorded values witness a
finite forward for a zero row; they are required. A finite forward is not a
finite backward. The first PROBE_FIRST packed windows and every
PROBE_EVERY-th one after that run the real forward and backward on up to B of
their zero rows with torch.autograd.grad and require a finite, exactly-zero
loss and gradient that reaches the participating parameters. A failed probe
turns packing off for the rest of the run. The probe samples; it certifies
nothing about the windows it does not see.

Diagnostics. TRL logs entropy and clip ratios per micro-batch over all rows.
They are rebuilt for the original micro-batches from per-row sums: non-zero
rows from the pack forward, zero rows from the entropy of TRL's scoring
forward (same weights; see scored_entropy_trainer_class) and from clip flags that are false
for a zero advantage whatever the ratio. They equal the baseline's over the
reals and are compared by measurement.

Any window outside the envelope runs TRL's ordinary micro-steps and is
counted by reason. Status: experimental, runtime-checked, unverified.

Verification remains runtime_checked_unverified. The zero-row finite-backward
obligation is open, and sampled probes do not certify unseen windows. Static
source/configuration compatibility and stochastic-forward checks run before
training. Multi-turn masks weight the loss while preserving whole-row finiteness
checks. Numerical, GPU and held-out outcome evidence requires separate tests
of the exact artifact and recipe. See docs/compatibility.md.
"""
from dataclasses import asdict, dataclass, field
import math
import time

from . import elision, rescore_fusion as fusion
from .rescore_fusion import stochastic_forward
from .status import require, unsupported

# Shared row-level scoring helpers.
SCORED_ENTROPY = 'akavion_scored_entropy_sum'


def zero_rows(advantages):
    """Rows the registered rule would call zero: finite and exactly zero (+0 or -0)."""
    import torch
    return torch.isfinite(advantages) & (advantages == 0)


def scored_entropy_trainer_class(base):
    """Keep the entropy of TRL's generation-time scoring forward as a per-row masked sum."""
    import torch

    class ScoredEntropyGRPOTrainer(base):
        _akavion_scored_entropy = None

        def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep,
                                               batch_size=None, compute_entropy=False, **kwargs):
            capture = not torch.is_grad_enabled() and not compute_entropy and model is self.model
            logps, entropies, aux = super()._get_per_token_logps_and_entropies(
                model, input_ids, attention_mask, logits_to_keep, batch_size=batch_size,
                compute_entropy=compute_entropy or capture, **kwargs)
            if not capture:
                return logps, entropies, aux
            self._akavion_scored_entropy = entropies
            return logps, None, aux

        def _generate_and_score_completions(self, inputs):
            self._akavion_scored_entropy = None
            output = super()._generate_and_score_completions(inputs)
            entropies = self._akavion_scored_entropy
            self._akavion_scored_entropy = None
            if entropies is not None and 'completion_mask' in output:
                if ('tool_mask' in output
                        and fusion.tool_mask_reason(output['completion_mask'], output['tool_mask']) is not None):
                    return output
                mask = fusion.effective_loss_mask(output)
                if entropies.shape == mask.shape:
                    output[SCORED_ENTROPY] = (entropies * mask).sum(-1)
            return output

    ScoredEntropyGRPOTrainer.__qualname__ = ScoredEntropyGRPOTrainer.__name__ = 'ScoredEntropyGRPOTrainer'
    return ScoredEntropyGRPOTrainer


PROBE_FIRST, PROBE_EVERY = elision.PROBE_FIRST, elision.PROBE_EVERY
VERIFICATION = 'runtime_checked_unverified'
REQUIRED_KEYS = ('prompt_ids', 'prompt_mask', 'completion_ids', 'completion_mask', 'advantages',
                 'old_per_token_logps', 'importance_sampling_ratio', SCORED_ENTROPY)
OPTIONAL_ROW_KEYS = ('sampling_per_token_logps', 'tool_mask')
ROW_KEYS = REQUIRED_KEYS + OPTIONAL_ROW_KEYS
WINDOW_KEYS = ('num_items_in_batch',)
DIAGNOSTICS = ('entropy', 'clip_ratio/low_mean', 'clip_ratio/high_mean', 'clip_ratio/region_mean',
               'clip_ratio/low_min', 'clip_ratio/high_max')


@dataclass
class Counters:
    windows: int = 0
    packed_windows: int = 0
    all_zero_windows: int = 0
    ordinary_windows: dict = field(default_factory=dict)
    microsteps: int = 0
    pack_microsteps: int = 0
    empty_microsteps: int = 0
    rows: int = 0
    rows_not_run: int = 0
    zero_filled_gradients: int = 0
    probes: int = 0
    probe_failures: int = 0
    probe_seconds: float = 0.0
    probe_entropy_max_abs: float = 0.0
    disabled: bool = False

    def probe_due(self):
        """Called once per window that is about to be packed."""
        candidates = self.packed_windows + 1
        return candidates <= PROBE_FIRST or candidates % PROBE_EVERY == 0

    def ordinary(self, reason):
        self.ordinary_windows[reason] = self.ordinary_windows.get(reason, 0) + 1

    def as_dict(self):
        return dict(asdict(self), verification=VERIFICATION, probe_policy={'first': PROBE_FIRST,
                                                                            'every': PROBE_EVERY})


def ordinary_reason(batches, steps):
    """Why this window must run TRL's ordinary micro-steps, or None when it can be packed. Pure; reads only the
    window's own tensors."""
    import torch
    if len(batches) != steps:
        return 'microbatch_count'
    first = batches[0]
    if any(key not in first for key in REQUIRED_KEYS):
        return 'missing_key'
    for batch in batches:
        if set(batch) != set(first) or any(key not in ROW_KEYS + WINDOW_KEYS for key in batch):
            return 'unknown_key'
        present_rows = tuple(key for key in ROW_KEYS if key in batch)
        if any(not isinstance(batch[key], torch.Tensor) for key in present_rows):
            return 'invalid_tool_mask' if 'tool_mask' in batch and not isinstance(batch['tool_mask'], torch.Tensor) else 'row_shape'
        if (batch['advantages'].dim() != 1
                or batch['completion_mask'].dim() != 2
                or batch['completion_mask'].shape != batch['completion_ids'].shape
                or any(batch[key].shape != first[key].shape for key in present_rows)):
            return 'row_shape'
        if 'tool_mask' in batch:
            reason = fusion.tool_mask_reason(batch['completion_mask'], batch['tool_mask'])
            if reason is not None:
                return reason
    advantages = torch.cat([batch['advantages'] for batch in batches])
    if not bool(torch.isfinite(advantages).all()):
        return 'nonfinite_advantage'
    zero = zero_rows(advantages)
    nonzero = int((~zero).sum())
    if nonzero == zero.numel():
        return 'no_zero_row'
    if math.ceil(nonzero / first['advantages'].size(0)) >= steps:
        return 'no_microstep_saved'
    for key in ('old_per_token_logps', 'importance_sampling_ratio', SCORED_ENTROPY):
        values = torch.cat([batch[key] for batch in batches])[zero]
        if not bool(torch.isfinite(values).all()):
            return f'nonfinite_{key}'
    return None


def merged_rows(batches):
    """The window as one dict: row tensors concatenated in micro-batch order, window-level values kept."""
    import torch
    return {key: torch.cat([batch[key] for batch in batches]) if key in ROW_KEYS else value
            for key, value in batches[0].items()}


def take(merged, rows):
    return {key: value[rows] if key in ROW_KEYS else value for key, value in merged.items()}


def pack_rows(zero, size):
    """Indices of the non-zero rows, in order, in packs of `size`; the last pack may be partial."""
    rows = (~zero).nonzero().squeeze(-1)
    return [rows[start:start + size] for start in range(0, rows.numel(), size)]


def row_sums(pack, logps, entropies, epsilon_low, epsilon_high):
    """Per-row sums behind TRL's diagnostics, mirroring the metric block of `_compute_loss` (token-level ratios):
    masked entropy, and masked counts of low-, high- and region-clipped tokens."""
    import torch
    mask = fusion.effective_loss_mask(pack)
    advantages = pack['advantages'].unsqueeze(1)
    ratio = torch.exp(logps - pack['old_per_token_logps'])
    low = (ratio < 1 - epsilon_low) & (advantages < 0)
    high = (ratio > 1 + epsilon_high) & (advantages > 0)
    counts = [(flags.double() * mask).sum(-1) for flags in (low, high, low | high)]
    return (entropies.double() * mask).sum(-1), torch.stack(counts)


class Window:
    """One packed window: the merged rows, the packs, and the per-row sums for the diagnostics."""

    def __init__(self, batches, size):
        import torch
        self.merged = merged_rows(batches)
        self.sizes = [batch['advantages'].size(0) for batch in batches]
        self.size = size
        self.zero = zero_rows(self.merged['advantages'])
        self.packs = pack_rows(self.zero, size)
        self.entropy = torch.where(self.zero, self.merged[SCORED_ENTROPY].double(), 0.0)
        self.clipped = torch.zeros(3, self.zero.numel(), dtype=torch.float64, device=self.zero.device)

    def observe(self, rows, entropy, clipped):
        self.entropy[rows] = entropy
        self.clipped[:, rows] = clipped

    def diagnostics(self):
        """TRL's per-micro-batch diagnostics for the original micro-batches."""
        from trl.trainer.utils import nanmax, nanmin
        tokens = fusion.effective_loss_mask(self.merged).sum(-1).double()
        values, start = [], 0
        for size in self.sizes:
            rows = slice(start, start + size)
            start += size
            count = tokens[rows].sum().clamp(min=1.0)
            low, high, region = (self.clipped[kind, rows] for kind in range(3))
            values.append({
                'entropy': (self.entropy[rows].sum() / count).item(),
                'clip_ratio/low_mean': (low.sum() / count).item(),
                'clip_ratio/high_mean': (high.sum() / count).item(),
                'clip_ratio/region_mean': (region.sum() / count).item(),
                'clip_ratio/low_min': nanmin(low / tokens[rows]).item(),
                'clip_ratio/high_max': nanmax(high / tokens[rows]).item(),
            })
        return values


def check_trainer(trainer):
    """The registered elision envelope, narrowed to one process and one generation batch per optimizer step."""
    elision.check_trainer(trainer)
    args = trainer.args
    guards = (
        (trainer.accelerator.num_processes == 1, 'single_process'),
        (trainer.num_iterations == 1, 'num_iterations'),
        (args.steps_per_generation == args.gradient_accumulation_steps, 'one_generation_per_optimizer_step'),
        (trainer.importance_sampling_level == 'token', 'importance_sampling_level'),
        (not trainer._entropy_bonus_enabled, 'entropy_bonus'),
        (args.gradient_accumulation_steps > 1, 'no_accumulation'),
    )
    for ok, name in guards:
        require(ok, unsupported('row_packing_guard_failed', name))


def static_reason(trainer):
    """Why this trainer would run every window ordinarily, or would not be exact under the rule, or None. Read
    once, from the constructed trainer, after `check_trainer`."""
    if not fusion.engine_correction_enabled(trainer):
        return 'engine_mismatch_correction'
    if not any('_akavion_scored_entropy' in vars(cls) for cls in type(trainer).__mro__):
        return 'scored_entropy_not_kept'
    if stochastic_forward(trainer.model):
        return 'stochastic_forward'
    return None


def trainer_class(base):
    """Guarded subclass of the pinned GRPOTrainer. `base` must already keep the scoring-forward entropy
    (window_census.scored_entropy_trainer_class) or replay batches that carry it."""
    import torch

    class RowPackingGRPOTrainer(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.akavion_row_packing = Counters()
            self._akavion_window = None
            self._akavion_participating = None
            self._akavion_capture = None
            self._akavion_synced = True
            check_trainer(self)
            reason = static_reason(self)
            require(reason is None, unsupported('row_packing_guard_failed', reason))

        def _get_per_token_logps_and_entropies(self, model, *args, **kwargs):
            result = super()._get_per_token_logps_and_entropies(model, *args, **kwargs)
            if self._akavion_capture is not None and torch.is_grad_enabled():
                self._akavion_capture.append((result[0].detach(), result[1].detach()))
            return result

        def _pack_loss(self, model, pack):
            """TRL's loss on a pack, with its pack-level diagnostics taken back out. Returns the loss and the
            per-row sums of the pack."""
            metrics = self._metrics['train']
            before = {key: len(values) for key, values in metrics.items()}
            self._akavion_capture = []
            try:
                loss = super().compute_loss(model, pack)
                (logps, entropies), = self._akavion_capture
            finally:
                self._akavion_capture = None
            grown = {key for key, values in metrics.items() if len(values) != before.get(key, 0)}
            if grown != set(DIAGNOSTICS) or any(len(metrics[key]) != before.get(key, 0) + 1 for key in grown):
                raise RuntimeError('row_packing_unexpected_diagnostics')
            for key in DIAGNOSTICS:
                metrics[key].pop()
            return loss, row_sums(pack, logps, entropies, self.epsilon_low, self.epsilon_high)

        def _probe(self, model, window):
            """The real forward and backward of up to one pack of zero rows: finite, exactly zero, and reaching
            the participating parameters."""
            rows = window.zero.nonzero().squeeze(-1)[:window.size]
            pack = take(window.merged, rows)
            loss, (entropy, _) = self._pack_loss(model, pack)
            trainable = [p for p in model.parameters() if p.requires_grad]
            grads = torch.autograd.grad(loss, trainable, allow_unused=True)
            reached = {id(p) for p, g in zip(trainable, grads) if g is not None}
            deviation = (entropy - pack[SCORED_ENTROPY].double()).abs().max().item()
            counters = self.akavion_row_packing
            counters.probe_entropy_max_abs = max(counters.probe_entropy_max_abs, deviation)
            return (bool(torch.isfinite(loss)) and bool(loss == 0)
                    and reached == {id(p) for p in self._akavion_participating}
                    and all(g is None or (bool(torch.isfinite(g).all()) and bool((g == 0).all())) for g in grads))

        def _open_window(self, model, inputs):
            counters = self.akavion_row_packing
            counters.windows += 1
            batches = self._buffered_inputs
            steps = self.args.steps_per_generation
            if counters.disabled:
                reason = 'disabled'
            elif self._akavion_participating is None:
                reason = 'first_window'   # its ordinary backward shows which parameters take part
            elif (not self._akavion_synced or elision.sync_step(self, model)
                  or self.current_gradient_accumulation_steps != steps):
                reason = 'accumulation_window'
            elif batches is None or len(batches) != steps or inputs is not batches[0]:
                reason = 'inputs_not_buffered'
            else:
                reason = ordinary_reason(batches, steps)
            if reason is None:
                window = Window(batches, batches[0]['advantages'].size(0))
                if counters.probe_due():
                    counters.probes += 1
                    started = time.perf_counter()
                    passed = self._probe(model, window)
                    counters.probe_seconds += time.perf_counter() - started
                    if not passed:
                        counters.probe_failures += 1
                        counters.disabled = True
                        reason = 'probe_failed'
            if reason is not None:
                counters.ordinary(reason)
                return None
            counters.packed_windows += 1
            counters.all_zero_windows += not window.packs
            counters.rows += window.zero.numel()
            counters.rows_not_run += int(window.zero.sum())
            return window

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if not model.training:
                return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                            num_items_in_batch=num_items_in_batch)
            steps = self.args.steps_per_generation
            index = self._step % steps
            if index == 0:
                self._akavion_window = self._open_window(model, inputs)
            window = self._akavion_window
            synced = elision.sync_step(self, model)
            self._akavion_synced = synced
            counters = self.akavion_row_packing
            counters.microsteps += 1
            if window is None:
                return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                            num_items_in_batch=num_items_in_batch)
            if synced != (index == steps - 1):
                # The optimizer would step on a partly packed window. Stop rather than train on it.
                raise RuntimeError('row_packing_accumulation_window_misaligned')
            if index < len(window.packs):
                rows = window.packs[index]
                loss, sums = self._pack_loss(model, take(window.merged, rows))
                window.observe(rows, *sums)
                if rows.numel() != window.size:
                    loss = loss * (rows.numel() / window.size)   # back to the nominal denominator
                counters.pack_microsteps += 1
            else:
                loss = torch.zeros((), device=window.zero.device, requires_grad=True)   # no forward, no graph
                counters.empty_microsteps += 1
            if index == steps - 1:
                for values in window.diagnostics():
                    for key in DIAGNOSTICS:
                        self._metrics['train'][key].append(values[key])
            return loss

        def training_step(self, model, inputs, num_items_in_batch):
            output = super().training_step(model, inputs, num_items_in_batch)
            if not self.accelerator.sync_gradients:
                return output
            # The window's backwards are done; clipping and the optimizer step come next, in the Trainer.
            trainable = [p for p in model.parameters() if p.requires_grad]
            if self._akavion_participating is None:
                self._akavion_participating = [p for p in trainable if p.grad is not None] or None
            elif self._akavion_window is not None:
                for parameter in self._akavion_participating:
                    if parameter.grad is None:   # the baseline's backward of zero rows leaves exact zeros here
                        parameter.grad = torch.zeros_like(parameter)
                        self.akavion_row_packing.zero_filled_gradients += 1
            self._akavion_window = None
            return output

    RowPackingGRPOTrainer.__qualname__ = RowPackingGRPOTrainer.__name__ = 'RowPackingGRPOTrainer'
    return RowPackingGRPOTrainer
