"""The composed exact plan for TRL GRPOTrainer (def29c3): rescore fusion and zero-advantage row packing together.

Setting.  One generation batch per optimizer step, split by TRL into S microbatches
of B rows that are accumulated into one optimizer step, with the vLLM
engine-mismatch correction on.

What the pinned trainer does.  Every row gets two forwards per optimizer step.
The rollout method first scores the whole batch with the training model, without
gradient ("rescoring"): old log-probabilities, from them the engine-mismatch
ratio and five logged metrics.  Only after that forward does it compute rewards
and advantages.  The update then runs every row again, with gradient.

Rule.  Per optimizer step every row gets one forward.

- A row with a non-zero advantage gets one gradient forward.  Those rows are
  packed, in their order in the window, into ceil(n / B) microbatches of B rows
  (`row_packing.pack_rows`); a partial last pack of m rows is scaled by m / B.
  The engine-mismatch ratio is computed inside the loss from that forward's
  detached log-probabilities (`fusion.engine_mismatch_ratio`), and TRL takes the
  same detached log-probabilities as the old ones.
- A row with an exactly zero advantage gets one no-gradient forward and no
  backward.  That forward is the finite-forward witness row packing requires,
  and the source of the row's ratio and entropy in the logged metrics.
- The microsteps left over return a zero loss with no graph.

The pinned rescoring pass runs before rewards exist, so it cannot tell which
rows are zero.  The plan therefore skips it inside the rollout method, as rescore
fusion does, and gives the zero rows their forward at the first microstep of the
update, when the shuffled and split window with its advantages is at hand.

A window row packing would not pack runs rescore fusion alone: each microbatch,
as TRL split it, gets one gradient forward with the ratio fused.  The reasons
are row packing's: `first_window` (its backward shows which parameters take
part), `no_zero_row` (the packs of a window without zero rows are TRL's own
microbatches) and `no_microstep_saved`.  In the last a zero row gets a gradient
forward and the pinned backward, not a no-gradient forward; the count is
reported.  Every row still gets exactly one forward.

Exactness (class E, over the reals).  Under the guard:

1. No parameter changes between the pinned rescoring pass and the update
   forwards of the same rollout batch, and the forward is a function of the
   weights and the row alone.  So `old == new.detach()` for every row, whichever
   forward produced it, and the engine-mismatch ratio w_r of a row is the same
   number.
2. With dr_grpo, no KL term and no entropy bonus the loss of the window is

       sum over rows r of  s_r / (B * max_completion_length * S),
       s_r = sum_t -min(c1_rt * A_r, c2_rt * A_r) * w_r * mask_rt.

   A row with A_r exactly zero has s_r = 0 and, where its forward and Jacobian
   are finite, a zero gradient.  The window's gradient is the gradient of the
   same sum over the non-zero rows.
3. TRL's loss on a pack of m rows divides by m * max_completion_length; the
   factor m / B restores B * max_completion_length.  Trainer and TRL divide by
   S as before.  The backward call, gradient clipping, optimizer step, scheduler
   step and zero_grad are the Trainer's own.
4. When every row is zero no pack runs.  The participating parameters get
   exact-zero gradients, so AdamW takes the momentum-only step of the baseline.

Loss, estimator, batch, learning rate and every other parameter are unchanged.

What is not preserved bit for bit (class N, measured by the two controls):

- summation order.  A row meets other batch neighbours in its pack or its
  zero-row chunk than in the rollout-order rescoring chunk or its microbatch,
  and the window sum is grouped differently;
- the policy ratio.  The pinned path has exp(new - old) from two forwards,
  equal to 1 only up to rounding; here it is exactly 1;
- the engine-mismatch ratio.  It comes from a pack forward or a zero-row
  forward, not from the rollout-order no-gradient forward.  The per-sequence
  sum is still taken in the layout of the whole rollout batch (each row at its
  rollout index).  In mask modes a ratio within rounding of a clip bound can
  fall on the other side;
- the sign of an exact-zero gradient element;
- the logged metrics.  The five `sampling/*` values are sums over this plan's
  forwards, not one float32 reduction over the batch.  Entropy and clip ratios
  are rebuilt for TRL's original microbatches from per-row sums; a zero row's
  entropy comes from its no-gradient forward; clip counts are zero because the
  policy ratio is exactly 1 (the pinned ones are zero unless rounding crosses
  1 +/- epsilon, which it cannot);
- where time is charged.  The zero rows' forward and the probe run inside
  `compute_loss`, so the shared runner books them under `update_forward` and
  shows no `rescore` span for this plan.

Guard.  The union of both parts' guards.

- Before generation (`rollout_reason`): rescore fusion's `fallback_reason` and
  source-shape check, row packing's `check_trainer` (with the registered elision
  envelope), an accumulation window that is exactly the generation batch, no
  earlier probe failure, and no active dropout (statement 1 needs a
  deterministic forward). Multi-turn tool-use batches carrying optional binary
  `tool_mask` are admitted; `attention_mask` retains full `completion_mask`
  while loss, engine-mismatch ratios, and diagnostics use
  `completion_mask * tool_mask`. Any reason sends the rollout batch down the
  pinned path untouched, rescoring pass included, counted by reason.
- After generation: a non-finite advantage, a non-finite zero-row forward or a
  failed probe.  The rescoring pass is then run late, at the same weights, rows
  in rollout order (`pinned_rescore`), and the window runs TRL's ordinary
  microsteps on its result; counted by reason.  A failed probe also sends every
  later batch down the pinned path.
- A forward at another optimizer step than the one the batch was generated at,
  a window that is not the buffered split of the batch, batch keys the plan
  does not know, a row not forwarded exactly once, or an optimizer step inside
  a window: the trainer raises instead of training.  After generation there is
  no way back to the pinned path from these.

Probe.  Row packing's sampled backward probe is kept with its policy: the first
PROBE_FIRST packed windows and every PROBE_EVERY-th after run the real forward
and backward on up to B of their zero rows and require a finite, exactly-zero
loss and gradient that reaches the participating parameters.  It is an extra
forward of those rows, counted apart (`probe_rows`).  It samples; it certifies
nothing about the windows it does not see.

Mechanism.  A subclass of the trainer class it is given; nothing in TRL is
edited.  The two parts are imported, not copied.

Status: guarded class E composition with runtime_checked_unverified status.
The finite-backward obligation remains open; sampled probes do not certify
unseen windows. Numerical, GPU and held-out outcome evidence is specific to
the tested artifact and recipe. See docs/compatibility.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time

from . import elision, row_packing
from . import rescore_fusion as fusion
from .rescore_fusion import stochastic_forward
from .row_packing import zero_rows
from .status import Refusal, unsupported

REQUIRED_ROW_KEYS = ("prompt_ids", "prompt_mask", "completion_ids", "completion_mask", "advantages",
                     "sampling_per_token_logps", fusion.ROLLOUT_ROW)
OPTIONAL_ROW_KEYS = ("tool_mask",)
ROW_KEYS = REQUIRED_ROW_KEYS + OPTIONAL_ROW_KEYS
WINDOW_KEYS = row_packing.WINDOW_KEYS
DIAGNOSTICS = row_packing.DIAGNOSTICS
PACKED, UNPACKED, PINNED = "packed", "unpacked", "pinned"


@dataclass
class Counters:
    rollout_batches: int = 0
    one_forward_batches: int = 0  # rollout batches generated without the rescoring pass
    pinned_batches: dict = field(default_factory=dict)  # by reason: pinned from generation on
    windows: int = 0  # optimizer steps opened on a one-forward batch
    packed_windows: int = 0
    all_zero_windows: int = 0
    unpacked_windows: dict = field(default_factory=dict)  # by reason: rescore fusion alone
    pinned_windows: dict = field(default_factory=dict)  # by reason: returned to the pinned path after generation
    late_rescoring_passes: int = 0
    microsteps: int = 0
    pack_microsteps: int = 0
    empty_microsteps: int = 0
    unpacked_microsteps: int = 0
    rows: int = 0  # rows of the windows that finished on the one-forward path
    gradient_rows: int = 0  # of those, forwarded once with gradient
    witness_rows: int = 0  # of those, forwarded once without gradient (zero advantage, no backward)
    metric_batches: int = 0
    zero_filled_gradients: int = 0
    probes: int = 0
    probe_failures: int = 0
    probe_rows: int = 0
    probe_seconds: float = 0.0
    probe_entropy_max_abs: float = 0.0
    disabled: bool = False

    def probe_due(self):
        """Called once per window that is about to be packed; row packing's policy."""
        candidates = self.packed_windows + 1
        return candidates <= row_packing.PROBE_FIRST or candidates % row_packing.PROBE_EVERY == 0

    def count(self, table, reason):
        table[reason] = table.get(reason, 0) + 1

    def as_dict(self):
        return dict(asdict(self), verification=row_packing.VERIFICATION,
                    probe_policy={"first": row_packing.PROBE_FIRST, "every": row_packing.PROBE_EVERY},
                    moved_metrics=list(fusion.MOVED_METRICS), rebuilt_metrics=list(DIAGNOSTICS))


def static_reason(trainer, source):
    """Why this trainer never leaves the pinned path, or None.  Read once, from the constructed trainer;
    `source` is the class whose rollout and loss source rescore fusion checks."""
    if not fusion.trainer_shape_ok(source):
        return "unrecognized_trainer_source"
    try:
        row_packing.check_trainer(trainer)
    except Refusal as refusal:
        named = refusal.detail and " " not in refusal.detail
        return f"{refusal.reason}:{refusal.detail}" if named else refusal.reason
    return fusion.static_reason(trainer, source)


def merged_rows(batches):
    """The window as one dict: row tensors concatenated in microbatch order, window-level values kept."""
    import torch

    return {key: torch.cat([batch[key] for batch in batches]) if key in ROW_KEYS else value
            for key, value in batches[0].items()}


def take(merged, rows):
    return {key: value[rows] if key in ROW_KEYS else value for key, value in merged.items()}


def unreadable_window(batches, steps, inputs):
    """Why the buffered microbatches are not the window the plan expects, or None.  Pure."""
    import torch

    if batches is None or len(batches) != steps or inputs is not batches[0]:
        return "inputs_not_buffered"
    first = batches[0]
    required = set(REQUIRED_ROW_KEYS)
    known = set(ROW_KEYS + WINDOW_KEYS)
    present_rows = tuple(key for key in ROW_KEYS if key in first)
    for batch in batches:
        if set(batch) != set(first) or not required <= set(batch) or not set(batch) <= known:
            return "unexpected_batch_keys"
        if any(not isinstance(batch[key], torch.Tensor) for key in present_rows):
            if "tool_mask" in batch and not isinstance(batch["tool_mask"], torch.Tensor):
                return "invalid_tool_mask"
            return "row_shape"
        if (batch["advantages"].dim() != 1
                or batch["completion_mask"].dim() != 2
                or batch["completion_mask"].shape != batch["completion_ids"].shape
                or batch["sampling_per_token_logps"].shape != batch["completion_mask"].shape
                or batch["completion_mask"].shape[0] != batch["advantages"].shape[0]
                or batch["prompt_ids"].shape != batch["prompt_mask"].shape
                or batch["prompt_ids"].shape[0] != batch["advantages"].shape[0]
                or batch[fusion.ROLLOUT_ROW].shape != batch["advantages"].shape
                or any(batch[key].shape != first[key].shape for key in present_rows)):
            return "row_shape"
        if "tool_mask" in batch:
            reason = fusion.tool_mask_reason(batch["completion_mask"], batch["tool_mask"])
            if reason is not None:
                return reason
    return None


def window_rule(batches, steps):
    """How the optimizer step of one readable window runs: its kind, the reason when it is not packed, and the
    zero-advantage rows of the merged window.  Row packing's rule; pure."""
    import torch

    advantages = torch.cat([batch["advantages"] for batch in batches])
    if not bool(torch.isfinite(advantages).all()):
        return PINNED, "nonfinite_advantage", None
    zero = zero_rows(advantages)
    nonzero = int((~zero).sum())
    if nonzero == zero.numel():
        return UNPACKED, "no_zero_row", zero
    if math.ceil(nonzero / batches[0]["advantages"].size(0)) >= steps:
        return UNPACKED, "no_microstep_saved", zero
    return PACKED, None, zero


def score_rows(trainer, model, rows, compute_entropy):
    """One no-gradient forward of whole rows: the pinned scoring call, with its chunk size."""
    import torch
    from trl.models.utils import disable_gradient_checkpointing

    input_ids = torch.cat([rows["prompt_ids"], rows["completion_ids"]], dim=1)
    attention_mask = torch.cat([rows["prompt_mask"], rows["completion_mask"]], dim=1)
    with torch.no_grad(), disable_gradient_checkpointing(trainer.model, trainer.args.gradient_checkpointing_kwargs):
        logps, entropies, _ = trainer._get_per_token_logps_and_entropies(
            model, input_ids, attention_mask, rows["completion_ids"].size(1),
            batch_size=trainer.args.per_device_train_batch_size, compute_entropy=compute_entropy)
    return logps, entropies


def mismatch_ratio(trainer, logps, rows, batch_rows):
    """The engine-mismatch ratio of some rows of a rollout batch, each summed at its rollout index."""
    mask = fusion.effective_loss_mask(rows)
    return fusion.engine_mismatch_ratio(
        logps, rows["sampling_per_token_logps"], mask, trainer.vllm_importance_sampling_mode,
        trainer.vllm_importance_sampling_clip_min, trainer.vllm_importance_sampling_clip_max, batch_rows,
        rows[fusion.ROLLOUT_ROW])


def pinned_rescore(trainer, model, batches):
    """The pinned rescoring pass, run after generation: old log-probabilities, the engine-mismatch ratio and its
    five logged metrics for a whole rollout batch at the current weights, rows scored in rollout order, written
    into the buffered microbatches.  Called before any optimizer step since generation, so these are the values
    the pinned rollout method would have stored."""
    import torch

    merged = merged_rows(batches)
    place = merged[fusion.ROLLOUT_ROW]
    order = torch.argsort(place)
    if not torch.equal(place[order], torch.arange(place.numel(), device=place.device)):
        raise RuntimeError("composed exact plan: the window is not one whole rollout batch")
    rows = take(merged, order)
    logps, _ = score_rows(trainer, model, rows, compute_entropy=False)
    mask = fusion.effective_loss_mask(rows)
    ratio = mismatch_ratio(trainer, logps, rows, place.numel())
    metrics = fusion.MismatchWindow(policy_step=int(trainer.state.global_step), rows=place.numel())
    metrics.add(logps, rows["sampling_per_token_logps"], mask, ratio,
                trainer.vllm_importance_sampling_mode in fusion.SEQUENCE_MODES)
    for name, value in metrics.metrics().items():
        trainer._metrics["train"][name].append(value)
    for batch in batches:
        batch["old_per_token_logps"] = logps[batch[fusion.ROLLOUT_ROW]]
        batch["importance_sampling_ratio"] = ratio[batch[fusion.ROLLOUT_ROW]]


class Window(row_packing.Window):
    """Row packing's window without a scoring-forward entropy: every row reports from its own one forward."""

    def __init__(self, batches, size, zero):
        import torch

        self.merged = merged_rows(batches)
        self.sizes = [batch["advantages"].size(0) for batch in batches]
        self.size = size
        self.zero = zero
        self.packs = row_packing.pack_rows(zero, size)
        self.entropy = torch.zeros(zero.numel(), dtype=torch.float64, device=zero.device)
        self.clipped = torch.zeros(3, zero.numel(), dtype=torch.float64, device=zero.device)


def trainer_class(base, source=None):
    """The composed exact plan over `base`, the pinned GRPOTrainer class; it is passed in so importing this module
    never imports TRL.  `source` names the pinned class when `base` wraps it."""
    import torch

    class ComposedExactGRPOTrainer(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.composed_exact = Counters()
            self._composed_static = static_reason(self, source or base)
            self._composed_batch = None  # fusion.MismatchWindow of the one-forward rollout batch in use
            self._composed_seen = None  # forwards so far, per rollout row
            self._composed_tally = [0, 0]  # rows forwarded with and without gradient in the open window
            self._composed_window = None
            self._composed_kind = None
            self._composed_pending = None
            self._composed_forward = None
            self._composed_probing = False
            self._composed_participating = None
            self._composed_synced = True
            if self._composed_static is not None:
                raise unsupported("composed_exact_guard_failed", self._composed_static)

        # Rollout: skip the rescoring pass, as rescore fusion does.

        def rollout_reason(self):
            """None when the next rollout batch may skip the rescoring pass; otherwise why it runs pinned."""
            if self._composed_static is not None:
                return self._composed_static
            reason = fusion.fallback_reason(self)
            if reason is not None:
                return reason
            if self.composed_exact.disabled:
                return "probe_failed"
            if (not self._composed_synced or elision.sync_step(self, self.model)
                    or self.current_gradient_accumulation_steps != self.args.steps_per_generation):
                return "accumulation_window"
            return None

        def begin_batch(self, rows):
            self._composed_batch = fusion.MismatchWindow(policy_step=int(self.state.global_step), rows=rows)
            self.composed_exact.one_forward_batches += 1

        def _generate_and_score_completions(self, *args, **kwargs):
            if not self.model.training:
                return super()._generate_and_score_completions(*args, **kwargs)
            counters = self.composed_exact
            counters.rollout_batches += 1
            self._composed_batch = None
            reason = self.rollout_reason()
            if reason is not None:
                counters.count(counters.pinned_batches, reason)
                return super()._generate_and_score_completions(*args, **kwargs)
            self.vllm_importance_sampling_correction = False
            try:
                output = super()._generate_and_score_completions(*args, **kwargs)
            finally:
                self.vllm_importance_sampling_correction = True
            if ("old_per_token_logps" in output or "importance_sampling_ratio" in output
                    or "sampling_per_token_logps" not in output):
                raise RuntimeError("composed exact plan: the pinned rollout path did not skip the rescoring pass")
            sampling_logps = output["sampling_per_token_logps"]
            rows = int(sampling_logps.shape[0])
            output[fusion.ROLLOUT_ROW] = torch.arange(rows, device=sampling_logps.device)
            self.begin_batch(rows)
            return output

        # The loss's single forward: the ratio is fused into it, as rescore fusion does.

        def _check_fresh(self):
            if not fusion.reused_logprob_eligible(int(self.state.global_step), self._composed_batch.policy_step, self.model.training):
                raise RuntimeError("composed exact plan: an optimizer step ran between rollout generation and "
                                   "this forward, so the old log-probabilities and the ratio would be stale")

        def _compute_loss(self, model, inputs):
            if self._composed_batch is None or not self.model.training:
                return super()._compute_loss(model, inputs)
            self._check_fresh()
            self._composed_pending = fused = dict(inputs)
            try:
                return super()._compute_loss(model, fused)
            finally:
                self._composed_pending = None

        def _get_per_token_logps_and_entropies(self, *args, **kwargs):
            result = super()._get_per_token_logps_and_entropies(*args, **kwargs)
            pending, self._composed_pending = self._composed_pending, None  # the loss runs exactly one forward
            if pending is not None:
                self._fuse(pending, result[0].detach(), result[1])
            return result

        def _fuse(self, inputs, logps, entropies):
            batch = self._composed_batch
            place = inputs[fusion.ROLLOUT_ROW]
            mask = fusion.effective_loss_mask(inputs)
            with torch.no_grad():
                ratio = mismatch_ratio(self, logps, inputs, batch.rows)
                inputs["importance_sampling_ratio"] = ratio
                self._composed_forward = (logps, None if entropies is None else entropies.detach())
                if not self._composed_probing:
                    batch.add(logps, inputs["sampling_per_token_logps"], mask, ratio,
                              self.vllm_importance_sampling_mode in fusion.SEQUENCE_MODES)
                    self._composed_seen[place] += 1
                    self._composed_tally[0] += place.numel()

        def _pack_loss(self, model, pack):
            """TRL's loss on some rows of the window, with its pack-level diagnostics taken back out.  Returns
            the loss and the per-row sums behind the diagnostics."""
            metrics = self._metrics["train"]
            before = {key: len(values) for key, values in metrics.items()}
            self._composed_forward = None
            loss = super().compute_loss(model, pack)
            forward, self._composed_forward = self._composed_forward, None
            grown = {key for key, values in metrics.items() if len(values) != before.get(key, 0)}
            if (forward is None or grown != set(DIAGNOSTICS)
                    or any(len(metrics[key]) != before.get(key, 0) + 1 for key in grown)):
                raise RuntimeError("composed exact plan: the pinned loss did not run one forward with its six "
                                   "diagnostics")
            for key in DIAGNOSTICS:
                metrics[key].pop()
            logps, entropies = forward
            sums = row_packing.row_sums(dict(pack, old_per_token_logps=logps), logps, entropies,
                                        self.epsilon_low, self.epsilon_high)
            return loss, sums

        # The window: zero rows first, then the packs.

        def _witness(self, model, window):
            """The one forward of every zero-advantage row, without gradient: finite-forward witness, ratio and
            entropy.  Returns a reason when it is not finite."""
            rows = window.zero.nonzero().squeeze(-1)
            zero = take(window.merged, rows)
            logps, entropies = score_rows(self, model, zero, compute_entropy=True)
            batch = self._composed_batch
            mask = fusion.effective_loss_mask(zero)
            ratio = mismatch_ratio(self, logps, zero, batch.rows)
            entropy = (entropies.double() * mask).sum(-1)
            if not bool(torch.isfinite(logps).all() & torch.isfinite(entropy).all() & torch.isfinite(ratio).all()):
                return "nonfinite_zero_row_forward"
            window.entropy[rows] = entropy
            batch.add(logps, zero["sampling_per_token_logps"], mask, ratio,
                      self.vllm_importance_sampling_mode in fusion.SEQUENCE_MODES)
            self._composed_seen[zero[fusion.ROLLOUT_ROW]] += 1
            self._composed_tally[1] += rows.numel()
            return None

        def _probe(self, model, window):
            """Row packing's probe: the real forward and backward of up to one pack of zero rows, finite, exactly
            zero, and reaching the participating parameters.  An extra forward; nothing of it is accounted."""
            counters = self.composed_exact
            rows = window.zero.nonzero().squeeze(-1)[:window.size]
            self._composed_probing = True
            try:
                loss, (entropy, _) = self._pack_loss(model, take(window.merged, rows))
            finally:
                self._composed_probing = False
            trainable = [p for p in model.parameters() if p.requires_grad]
            grads = torch.autograd.grad(loss, trainable, allow_unused=True)
            reached = {id(p) for p, g in zip(trainable, grads) if g is not None}
            deviation = (entropy - window.entropy[rows]).abs().max().item()
            counters.probe_entropy_max_abs = max(counters.probe_entropy_max_abs, deviation)
            counters.probe_rows += rows.numel()
            return (bool(torch.isfinite(loss)) and bool(loss == 0)
                    and reached == {id(p) for p in self._composed_participating}
                    and all(g is None or (bool(torch.isfinite(g).all()) and bool((g == 0).all())) for g in grads))

        def _open_window(self, model, inputs):
            counters = self.composed_exact
            self._check_fresh()
            batches, steps = self._buffered_inputs, self.args.steps_per_generation
            problem = unreadable_window(batches, steps, inputs)
            if problem is not None:
                raise RuntimeError(f"composed exact plan: {problem}; the pinned path cannot be restored after "
                                   "generation")
            counters.windows += 1
            self._composed_seen = torch.zeros(self._composed_batch.rows, dtype=torch.long,
                                              device=inputs["advantages"].device)
            self._composed_tally = [0, 0]
            kind, reason, zero = window_rule(batches, steps)
            if kind != PINNED and self._composed_participating is None:
                kind, reason = UNPACKED, "first_window"  # its ordinary backward shows which parameters take part
            if kind == PACKED:
                window = Window(batches, batches[0]["advantages"].size(0), zero)
                reason = self._witness(model, window)
                if reason is None and counters.probe_due():
                    counters.probes += 1
                    started = time.perf_counter()
                    passed = self._probe(model, window)
                    counters.probe_seconds += time.perf_counter() - started
                    if not passed:
                        counters.probe_failures += 1
                        counters.disabled = True
                        reason = "probe_failed"
                if reason is None:
                    self._composed_window = window
                    counters.packed_windows += 1
                    counters.all_zero_windows += not window.packs
                else:
                    kind = PINNED
            if kind == UNPACKED:
                counters.count(counters.unpacked_windows, reason)
            elif kind == PINNED:
                counters.count(counters.pinned_windows, reason)
                counters.late_rescoring_passes += 1
                pinned_rescore(self, model, batches)
                self._composed_batch = None
            self._composed_kind = kind

        def _close_batch(self):
            batch, counters = self._composed_batch, self.composed_exact
            if not bool((self._composed_seen == 1).all()):
                raise RuntimeError("composed exact plan: a row of the rollout batch was not forwarded exactly once")
            for name, value in batch.metrics().items():
                self._metrics["train"][name].append(value)
            counters.metric_batches += 1
            counters.rows += batch.rows
            counters.gradient_rows += self._composed_tally[0]
            counters.witness_rows += self._composed_tally[1]
            self._composed_batch = None

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if not model.training:
                return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                            num_items_in_batch=num_items_in_batch)
            counters = self.composed_exact
            steps = self.args.steps_per_generation
            index = self._step % steps
            if index == 0:
                self._composed_window, self._composed_kind = None, PINNED
                if self._composed_batch is not None:
                    self._open_window(model, inputs)
            synced = elision.sync_step(self, model)
            self._composed_synced = synced
            counters.microsteps += 1
            kind, window = self._composed_kind, self._composed_window
            if kind == PINNED or self._composed_batch is None:
                return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                            num_items_in_batch=num_items_in_batch)
            if synced != (index == steps - 1):
                # The optimizer would step inside the window.  Stop rather than train on it.
                raise RuntimeError("composed exact plan: the accumulation window is not the generation batch")
            if kind == UNPACKED:
                loss = super().compute_loss(model, inputs, return_outputs=return_outputs,
                                            num_items_in_batch=num_items_in_batch)
                counters.unpacked_microsteps += 1
            elif index < len(window.packs):
                rows = window.packs[index]
                loss, sums = self._pack_loss(model, take(window.merged, rows))
                window.observe(rows, *sums)
                if rows.numel() != window.size:
                    loss = loss * (rows.numel() / window.size)  # back to the nominal denominator
                counters.pack_microsteps += 1
            else:
                loss = torch.zeros((), device=window.zero.device, requires_grad=True)  # no forward, no graph
                counters.empty_microsteps += 1
            if index == steps - 1:
                if kind == PACKED:
                    for values in window.diagnostics():
                        for key in DIAGNOSTICS:
                            self._metrics["train"][key].append(values[key])
                self._close_batch()
            return loss

        def training_step(self, model, inputs, num_items_in_batch):
            output = super().training_step(model, inputs, num_items_in_batch)
            if not self.accelerator.sync_gradients:
                return output
            # The window's backwards are done; clipping and the optimizer step come next, in the Trainer.
            trainable = [p for p in model.parameters() if p.requires_grad]
            if self._composed_participating is None:
                self._composed_participating = [p for p in trainable if p.grad is not None] or None
            elif self._composed_kind == PACKED:
                for parameter in self._composed_participating:
                    if parameter.grad is None:  # the baseline's backward of zero rows leaves exact zeros here
                        parameter.grad = torch.zeros_like(parameter)
                        self.composed_exact.zero_filled_gradients += 1
            self._composed_window, self._composed_kind = None, None
            return output

    return ComposedExactGRPOTrainer
