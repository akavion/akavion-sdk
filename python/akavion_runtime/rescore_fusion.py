"""Aligned rescore fusion for TRL GRPOTrainer (def29c3) with the vLLM engine-mismatch correction.

What the pinned trainer does.  With `use_vllm` and `vllm_importance_sampling_correction`
it scores every rollout batch once more with the training model, without gradient
("rescoring"), to get the old per-token log-probabilities.  They feed the
engine-mismatch ratio `exp(old - sampling)` (mode, clip, mask, NaN handling) and
the policy ratio `exp(new - old)` of the loss.

Rule.  When generation is aligned with the optimizer step,

    gradient_accumulation_steps % (steps_per_generation * num_iterations) == 0,

no parameter changes between rescoring and the microbatch forwards that consume
the rollout batch, so over the reals `old == new.detach()`.  The fused path

- skips the no-gradient pass;
- computes the engine-mismatch ratio inside the loss, from the update forward's
  detached log-probabilities and the engine's sampling log-probabilities of the
  same rows, with TRL's own operations in TRL's order, the per-sequence sum
  taken in the layout of the whole rollout batch: its shape, and each row at
  the place it had there (`unclipped_ratio`);
- lets TRL use `per_token_logps.detach()` as the old log-probabilities, which is
  what TRL already does on its aligned path without vLLM.

Loss, estimator, batch, learning rate and every other parameter are unchanged.
Class E (exact over the reals).  Floating-point agreement is measured by the
separate numerical comparisons, not assumed.

Guard (`fallback_reason`).  Any reason sends the rollout batch down the pinned
path, untouched: correction off, evaluation, misaligned generation, a loss type
outside `RATIO_AT_LOSS_ONLY`, an unknown ratio mode, more than one process, or
a trainer source that no longer has the shape this hook relies on.  A fused
batch also records the optimizer step it was generated at; a forward at any
other step raises instead of training on stale old log-probabilities.

Mechanism.  A subclass of the trainer class it is given; nothing in TRL is
edited.  The pinned rollout method runs with the correction flag lowered, which
skips exactly the rescoring pass, the ratio, its five logged metrics and the
two batch keys.  One key is added to the rollout batch, each row's index
(`ROLLOUT_ROW`), which the trainer's shuffle and split carry with the row.  The
ratio is written into a copy of the microbatch right after the loss's single
forward, before TRL multiplies the loss by it.

Moved, not dropped.  The five `sampling/*` metrics (`MOVED_METRICS`) are logged
once per rollout batch from the update forwards, over the same rows and with
the same definitions.  They are sums over microbatches, so the last digit can
differ from the pinned whole-batch reduction.

Status: class E over real arithmetic, with runtime_checked status. Static
source/configuration compatibility and stochastic-forward checks run before
training. Multi-turn masks weight engine-mismatch ratios and moved metrics
without changing attention masks. Runtime checks establish no universal
floating-point, GPU-performance or held-out outcome claim. See docs/compatibility.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import inspect
import math

from .status import unsupported
from . import native

VERIFICATION = "runtime_checked"
SEQUENCE_MODES = ("sequence_mask", "sequence_truncate")
TRUNCATE_MODES = ("sequence_truncate", "token_truncate")
MASK_MODES = ("sequence_mask", "token_mask")
MODES = ("sequence_mask", "sequence_truncate", "token_mask", "token_truncate")
# Loss types that read the engine-mismatch ratio only in the final multiplication of the per-token loss.
RATIO_AT_LOSS_ONLY = ("grpo", "bnpo", "dr_grpo", "dapo", "luspo", "cispo", "sapo")
MOVED_METRICS = (
    "sampling/sampling_logp_difference/mean",
    "sampling/sampling_logp_difference/max",
    "sampling/importance_sampling_ratio/min",
    "sampling/importance_sampling_ratio/mean",
    "sampling/importance_sampling_ratio/max",
)
ROLLOUT_SHAPE = (
    "if self.args.gradient_accumulation_steps % generate_every != 0 or (",
    'output["importance_sampling_ratio"] = vllm_importance_sampling_ratio',
    'output["sampling_per_token_logps"] = sampling_per_token_logps',
)
ROLLOUT_ROW = "rollout_row"  # batch key: each row's index in the rollout batch before the trainer shuffles it
LOSS_FORWARD = "self._get_per_token_logps_and_entropies("
LOSS_OLD = "old_per_token_logps = per_token_logps.detach() if old_per_token_logps is None else old_per_token_logps"
LOSS_RATIO = 'per_token_loss = per_token_loss * inputs["importance_sampling_ratio"]'


def tool_mask_reason(completion_mask, tool_mask):
    """Return a closed refusal reason when `tool_mask` (or `completion_mask`) is malformed, or None."""
    import torch

    if not isinstance(completion_mask, torch.Tensor) or not isinstance(tool_mask, torch.Tensor):
        return "invalid_tool_mask"
    if completion_mask.dim() != 2 or tool_mask.dim() != 2 or tool_mask.shape != completion_mask.shape:
        return "row_shape"
    if tool_mask.device != completion_mask.device:
        return "invalid_tool_mask"
    if completion_mask.is_floating_point() and not bool(torch.isfinite(completion_mask).all()):
        return "invalid_tool_mask"
    if tool_mask.is_floating_point() and not bool(torch.isfinite(tool_mask).all()):
        return "invalid_tool_mask"
    if not bool(((tool_mask == 0) | (tool_mask == 1)).all()):
        return "invalid_tool_mask"
    return None


def effective_loss_mask(batch):
    """Active assistant token mask: `completion_mask * tool_mask` when `tool_mask` is present."""
    completion_mask = batch["completion_mask"]
    if "tool_mask" not in batch:
        return completion_mask
    tool_mask = batch["tool_mask"]
    reason = tool_mask_reason(completion_mask, tool_mask)
    if reason is not None:
        raise ValueError(f"malformed tool_mask: {reason}")
    return completion_mask * tool_mask.to(dtype=completion_mask.dtype)


def unclipped_ratio(policy_logps, sampling_logps, mask, mode, batch_rows=None, positions=None):
    """`exp((policy - sampling) * mask)` with NaN differences zeroed; summed per sequence in sequence modes.

    The pinned trainer takes that sum over the whole rollout batch at once.  A float32 reduction on the GPU
    groups a row's additions by the tensor's shape and by where the row starts in memory, so a microbatch
    summed alone, or at other rows, can differ from it in the last bit.  With `batch_rows` the microbatch is
    summed inside a zero-filled tensor of that many rows, each row at its index in `positions` (the first
    rows when not given): the layout of the pinned reduction.  Whether the last bit then agrees is measured,
    not assumed.
    """
    import torch

    if mode not in MODES:
        raise ValueError(f"unknown engine-mismatch ratio mode: {mode}")
    difference = torch.nan_to_num((policy_logps - sampling_logps) * mask, nan=0.0)
    if mode in SEQUENCE_MODES:
        rows = difference.shape[0]
        if batch_rows is None or (positions is None and batch_rows <= rows):
            difference = difference.sum(dim=-1, keepdim=True)
        else:
            place = slice(rows) if positions is None else positions
            whole = difference.new_zeros((batch_rows, *difference.shape[1:]))
            whole[place] = difference
            difference = whole.sum(dim=-1, keepdim=True)[place]
    return torch.exp(difference)


def outside_clip_range(ratio, clip_min, clip_max):
    """True where TRL's mask modes zero the ratio."""
    low = clip_min if clip_min is not None else -math.inf
    high = clip_max if clip_max is not None else math.inf
    return (ratio < low) | (ratio > high)


def engine_mismatch_ratio(policy_logps, sampling_logps, mask, mode, clip_min, clip_max, batch_rows=None,
                          positions=None):
    """TRL's vLLM importance-sampling ratio, same operations in the same order.

    Shape (B, 1) in sequence modes and (B, T) in token modes.  Truncate modes clamp;
    mask modes set a ratio outside the clip range to zero.
    """
    import torch

    ratio = unclipped_ratio(policy_logps, sampling_logps, mask, mode, batch_rows, positions)
    if mode in TRUNCATE_MODES:
        return torch.clamp(ratio, min=clip_min, max=clip_max)
    return ratio.masked_fill(outside_clip_range(ratio, clip_min, clip_max), value=0.0)


@dataclass
class MismatchWindow:
    """The moved metrics of one rollout batch, accumulated over its microbatch forwards."""

    policy_step: int
    rows: int | None = None  # rows of the whole rollout batch
    forwards: int = 0
    difference_sum: float = 0.0
    difference_count: int = 0
    difference_max: float = 0.0
    ratio_sum: float = 0.0
    ratio_count: int = 0
    ratio_min: float = math.inf
    ratio_max: float = -math.inf

    def add(self, policy_logps, sampling_logps, mask, ratio, sequence_level):
        import torch

        difference = torch.abs(policy_logps - sampling_logps)
        keep = mask.bool()
        kept = difference[keep & ~torch.isnan(difference)]  # tokens the engine could not score are excluded
        flat = ratio.flatten() if sequence_level else ratio[keep]
        values = [kept.double().sum(), flat.double().sum()]
        if kept.numel():
            values.append(kept.max().double())
        if flat.numel():
            values += [flat.min().double(), flat.max().double()]
        numbers = torch.stack(values).tolist()  # one device read per forward
        self.forwards += 1
        self.difference_sum += numbers[0]
        self.ratio_sum += numbers[1]
        self.difference_count += kept.numel()
        self.ratio_count += flat.numel()
        if kept.numel():
            self.difference_max = max(self.difference_max, numbers[2])
        if flat.numel():
            self.ratio_min = min(self.ratio_min, numbers[-2])
            self.ratio_max = max(self.ratio_max, numbers[-1])

    def metrics(self):
        """TRL's definitions over the whole rollout batch; 0.0 for an empty selection, as TRL logs it."""
        scored, ratios = self.difference_count, self.ratio_count
        values = (
            self.difference_sum / scored if scored else 0.0,
            self.difference_max if scored else 0.0,
            self.ratio_min if ratios else 0.0,
            self.ratio_sum / ratios if ratios else 0.0,
            self.ratio_max if ratios else 0.0,
        )
        return dict(zip(MOVED_METRICS, values))


@dataclass
class Counters:
    rollout_batches: int = 0
    fused_batches: int = 0
    fused_forwards: int = 0
    metric_batches: int = 0
    fallback_batches: int = 0
    fallback_reasons: dict = field(default_factory=dict)

    def fall_back(self, reason):
        self.fallback_batches += 1
        self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1

    def as_dict(self):
        return dict(asdict(self), moved_metrics=list(MOVED_METRICS))


def trainer_shape_ok(base):
    try:
        rollout = inspect.getsource(base._generate_and_score_completions)
        loss = inspect.getsource(base._compute_loss)
    except (AttributeError, OSError, TypeError):
        return False
    return native.decision('source_shape', rollout=rollout, loss=loss)


def configuration_reason(trainer):
    return native.decision('configuration', config=native.configuration(trainer))


def fallback_reason(trainer):
    return native.decision('fallback', config=native.configuration(trainer))


def random_config_values(values):
    return native.decision('random', fact=native.mapping_fact(values))


def stochastic_forward(model):
    """True when a training-mode forward is not a function of the weights and the rows alone: a dropout module
    with a positive rate, or a positive dropout rate or router/input jitter anywhere in the model's
    configuration, sub-configurations included."""
    from torch.nn.modules.dropout import _DropoutNd

    if any(isinstance(module, _DropoutNd) and module.p > 0 for module in model.modules()):
        return True
    config = getattr(model, "config", None)
    values = config.to_dict() if hasattr(config, "to_dict") else {}
    return random_config_values(values)


def static_reasons(trainer, source):
    return tuple(native.decision('static', config=native.configuration(trainer),
        shape=trainer_shape_ok(source), stochastic=stochastic_forward(trainer.model)))


def static_reason(trainer, source):
    """The first legacy static guard reason, preserving its order and behavior."""
    reasons = static_reasons(trainer, source)
    return reasons[0] if reasons else None


def trainer_class(base, source=None):
    """Subclass of the pinned GRPOTrainer that fuses the rescoring pass.  `base` is the pinned GRPOTrainer class;
    it is passed in so importing this module never imports TRL.  `source` names the pinned class when `base`
    wraps it."""

    class RescoreFusedGRPOTrainer(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rescore_fusion = Counters()
            self._fusion_shape_ok = trainer_shape_ok(source or base)
            self._fusion_window = None
            self._fusion_inputs = None
            reason = static_reason(self, source or base)
            if reason is not None:
                raise unsupported("rescore_fusion_guard_failed", reason)

        def _generate_and_score_completions(self, *args, **kwargs):
            import torch

            if not self.model.training:
                return super()._generate_and_score_completions(*args, **kwargs)
            counters = self.rescore_fusion
            counters.rollout_batches += 1
            self._fusion_window = None
            reason = fallback_reason(self) if self._fusion_shape_ok else "unrecognized_trainer_source"
            if reason is not None:
                counters.fall_back(reason)
                return super()._generate_and_score_completions(*args, **kwargs)
            self.vllm_importance_sampling_correction = False
            try:
                output = super()._generate_and_score_completions(*args, **kwargs)
            finally:
                self.vllm_importance_sampling_correction = True
            if ("old_per_token_logps" in output or "importance_sampling_ratio" in output
                    or "sampling_per_token_logps" not in output):
                raise RuntimeError("rescore fusion: the pinned rollout path did not skip the rescoring pass")
            sampling_logps = output["sampling_per_token_logps"]
            rows = int(sampling_logps.shape[0])
            output[ROLLOUT_ROW] = torch.arange(rows, device=sampling_logps.device)
            self._fusion_window = MismatchWindow(policy_step=int(self.state.global_step), rows=rows)
            counters.fused_batches += 1
            return output

        def begin_replayed_batch(self, rows):
            """Activate only update-side fusion for a source-checked recorded batch.

            Replay never exercises the live rollout hook. Coverage must establish
            every forward and moved-metric batch independently of agreement.
            """
            reason = fallback_reason(self) if self._fusion_shape_ok else "unrecognized_trainer_source"
            self.rescore_fusion.rollout_batches += 1
            self._fusion_window = None
            if reason is not None:
                self.rescore_fusion.fall_back(reason)
                return
            self._fusion_window = MismatchWindow(policy_step=int(self.state.global_step), rows=rows)
            self.rescore_fusion.fused_batches += 1

        def _compute_loss(self, model, inputs):
            window = self._fusion_window
            if window is None or not self.model.training:
                return super()._compute_loss(model, inputs)
            if not reused_logprob_eligible(int(self.state.global_step), window.policy_step, self.model.training):
                raise RuntimeError("rescore fusion: an optimizer step ran between rollout generation and this "
                                   "update forward, so the fused old log-probabilities would be stale")
            self._fusion_inputs = fused = dict(inputs)
            try:
                return super()._compute_loss(model, fused)
            finally:
                self._fusion_inputs = None

        def _get_per_token_logps_and_entropies(self, *args, **kwargs):
            result = super()._get_per_token_logps_and_entropies(*args, **kwargs)
            pending, self._fusion_inputs = self._fusion_inputs, None  # the loss runs exactly one forward
            if pending is not None:
                self._fuse(pending, result[0].detach())
            return result

        def _fuse(self, inputs, policy_logps):
            import torch

            window, counters = self._fusion_window, self.rescore_fusion
            mode = self.vllm_importance_sampling_mode
            mask = effective_loss_mask(inputs)
            sampling_logps = inputs["sampling_per_token_logps"]
            with torch.no_grad():
                ratio = engine_mismatch_ratio(policy_logps, sampling_logps, mask, mode,
                                              self.vllm_importance_sampling_clip_min,
                                              self.vllm_importance_sampling_clip_max, window.rows,
                                              inputs[ROLLOUT_ROW])
                inputs["importance_sampling_ratio"] = ratio
                counters.fused_forwards += 1
                if window.forwards < self.args.steps_per_generation:
                    window.add(policy_logps, sampling_logps, mask, ratio, mode in SEQUENCE_MODES)
                    if window.forwards == self.args.steps_per_generation:
                        for name, value in window.metrics().items():
                            self._metrics["train"][name].append(value)
                        counters.metric_batches += 1

    return RescoreFusedGRPOTrainer


def reused_logprob_eligible(current, generated, training=True):
    return native.decision('reused_logprob', current=current, generated=generated, training=bool(training))


def engine_correction_enabled(trainer):
    return native.decision('engine_correction', use_vllm=bool(trainer.use_vllm),
        correction=bool(trainer.vllm_importance_sampling_correction))
