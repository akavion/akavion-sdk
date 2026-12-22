"""Zero-advantage backward elision for TRL GRPOTrainer (def29c3) on transformers 4.56.2.

Rule (the plan's `zero_advantage_elision.resolved`, nothing else):

- every micro-step runs its forward and its loss exactly as TRL does, so RNG
  use, metrics and the logged loss are unchanged;
- a micro-step skips its backward only when every advantage it feeds to the
  loss is finite and exactly zero (+0 or -0), its loss is finite, and it is
  not the gradient-sync (final) micro-step of the accumulation window;
- the sync micro-step always runs an ordinary backward, so under DDP the
  accumulated gradients are all-reduced as usual. Its backward also gives
  every reachable parameter a gradient, so AdamW sees the same participating
  set as the full computation, even when every other micro-step was elided;
- clip_grad_norm_, optimizer.step, scheduler.step and zero_grad are untouched
  (Trainer runs them); the loss denominator is unchanged.

Mechanism: the public `Trainer.compute_loss` override point. For an elided
micro-step it returns the loss value as a fresh leaf tensor, detached from
the forward graph, so the Trainer's own `accelerator.backward(loss)` reaches
no parameter and the forward graph is freed. Nothing in TRL or transformers
is patched.

Status: EXPERIMENTAL opt-in, runtime-checked, unverified. It is not a
qualified exact (E) lowering and not production-equivalent (Opus zero-signal
native review v1). Open obligations:
- finite backward: a finite (zero) forward loss does not certify a finite
  backward; 0 * f' is NaN at a singularity of f. The finite-loss fallback is
  necessary, not sufficient; there is no finite-Jacobian argument yet;
- native A/A: the CPU result and the GPU result are operator-level
  (gpu_bench.py), not TRL's training_step; no full-trainer A/A run exists;
- outcome: no time-to-score or quality effect has been measured.
Sign of zero: an elided micro-step does not add +0, so a -0 accumulated
gradient element stays -0. AdamW state is insensitive to it.

Runtime probe (fallback/refusal policy). The finite-loss guard cannot see a
NaN that only the backward produces. So the first PROBE_FIRST elision
candidates, and every PROBE_EVERY-th candidate after that, are probed: the
real backward of the returned loss is computed with torch.autograd.grad
(retain_graph=True), which never touches `.grad`. Then:
- every gradient finite and exactly zero: the micro-step is elided (adding
  exact zeros is a no-op up to the sign of zero);
- otherwise the original loss, graph intact, goes back to the Trainer, which
  runs the ordinary backward exactly as the baseline would, NaN included.
  Elision is then DISABLED for the rest of the run and recorded.
The probe differentiates the loss as compute_loss returns it. Trainer and
Accelerate then divide it by positive finite constants, which cannot turn an
exactly-zero, finite gradient into a nonzero or nonfinite one. Unprobed elided
micro-steps stay unverified: the probe samples, it does not certify, and a
passing sample is not a finite-Jacobian proof for any other micro-step.
Cost: each probe pays one full backward (the work elision removes), holds
the forward graph until it finishes, and briefly materializes one gradient
tensor per trainable parameter (a full extra gradient set at peak for a full
fine-tune; the LoRA adapters only, with LoRA). So at most PROBE_FIRST + candidates /
PROBE_EVERY elision candidates lose their saving; `probes`, `candidates` and
`probe_seconds` report the actual overhead.
"""
from dataclasses import asdict, dataclass
import inspect
import time

from .status import require, unsupported

ELIDE, SYNC, NONFINITE, NONZERO = 'elide', 'sync_backward', 'nonfinite_fallback', 'nonzero'
INVALID_MASK = 'invalid_tool_mask'
PROBE_FAILED, DISABLED = 'probe_failed', 'disabled_backward'
# Optimizers that step only in the Trainer's transition. LOMO/AdaLomo update parameters inside backward, so an
# elided backward would skip an update.
OPTIMIZERS = ('adamw_torch', 'adamw_torch_fused')
PROBE_FIRST, PROBE_EVERY = 8, 32
VERIFICATION = 'runtime_checked_unverified'


@dataclass
class Counters:
    microsteps: int = 0
    elided: int = 0
    forced_sync_backward: int = 0
    nonfinite_fallback: int = 0
    invalid_mask_fallback: int = 0
    nonzero: int = 0
    candidates: int = 0
    probes: int = 0
    probe_failures: int = 0
    probe_seconds: float = 0.0
    disabled_backward: int = 0
    disabled: bool = False

    def probe_due(self):
        """Called once per elision candidate (an all-zero, finite, non-sync micro-step)."""
        self.candidates += 1
        return self.candidates <= PROBE_FIRST or self.candidates % PROBE_EVERY == 0

    def record(self, decision):
        """One call per micro-step, with what actually ran: only ELIDE skipped a backward."""
        self.microsteps += 1
        attribute = {ELIDE: 'elided', SYNC: 'forced_sync_backward', NONFINITE: 'nonfinite_fallback',
                     INVALID_MASK: 'invalid_mask_fallback', NONZERO: 'nonzero',
                     PROBE_FAILED: 'probe_failures', DISABLED: 'disabled_backward'}[decision]
        setattr(self, attribute, getattr(self, attribute) + 1)

    def as_dict(self):
        return dict(asdict(self), verification=VERIFICATION, probe_policy={'first': PROBE_FIRST,
                                                                            'every': PROBE_EVERY})


def decide(advantages, loss, sync_step):
    """Pure rule. `advantages` is the exact tensor TRL feeds to the loss; `loss` is the micro-step's loss."""
    import torch
    all_zero = bool(torch.isfinite(advantages).all()) and bool((advantages == 0).all())
    if not all_zero:
        return NONZERO
    if not bool(torch.isfinite(loss).all()):
        return NONFINITE
    if sync_step:
        return SYNC
    return ELIDE


def probe(loss, parameters):
    """True when the real backward of `loss` is finite and exactly zero for every trainable parameter. Keeps the
    graph, so a failing micro-step can still run the ordinary backward."""
    import torch
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return all(g is None or (bool(torch.isfinite(g).all()) and bool((g == 0).all())) for g in grads)


def check_training_step_shape():
    """The override relies on Trainer.training_step calling compute_loss and then accelerator.backward on the
    returned loss. Pinned transformers 4.56.2 does; verify the shape rather than trust the version string."""
    from transformers import Trainer
    source = inspect.getsource(Trainer.training_step)
    compute = source.find('loss = self.compute_loss(model, inputs')
    backward = source.find('self.accelerator.backward(loss')
    require(compute != -1 and backward > compute and source.count('self.accelerator.backward(') == 1,
            unsupported('elision_trainer_shape', 'Trainer.training_step no longer calls compute_loss then backward'))


def check_trainer(trainer):
    """Runtime envelope on the constructed trainer. Static plan guards are re-read from the live objects, since
    TRL normalizes some arguments in __init__."""
    from accelerate.utils import DistributedType
    args = trainer.args
    guards = (
        (trainer.loss_type == 'dr_grpo', 'loss_type'),
        (trainer.beta == 0.0, 'beta'),
        (args.entropy_coef == 0.0 and not args.use_adaptive_entropy, 'entropy_bonus'),
        (trainer.top_entropy_quantile == 1.0, 'top_entropy_quantile'),
        (not trainer.aux_loss_enabled, 'router_aux_loss'),
        (trainer.off_policy_mask_threshold is None, 'off_policy_mask'),
        (args.delta is None, 'two_sided_clip_delta'),
        (trainer.accelerator.distributed_type in (DistributedType.NO, DistributedType.MULTI_GPU,
                                                  DistributedType.MULTI_CPU), 'distributed_type'),
        (trainer.accelerator.mixed_precision in ('no', 'bf16'), 'mixed_precision'),
        (str(getattr(args.optim, 'value', args.optim)) in OPTIMIZERS, 'optim'),
        (getattr(trainer.accelerator, 'scaler', None) is None, 'grad_scaler'),
        (args.n_gpu <= 1, 'data_parallel'),
        (not getattr(trainer, 'use_apex', False), 'apex'),
        (not getattr(trainer, 'is_deepspeed_enabled', False) and not getattr(trainer, 'is_fsdp_enabled', False),
         'sharded_engine'),
        # torch.autograd.grad (the probe) is not supported under reentrant checkpointing; TRL defaults to False.
        (not args.gradient_checkpointing or (args.gradient_checkpointing_kwargs or {}).get('use_reentrant') is False,
         'reentrant_checkpointing'),
    )
    for ok, name in guards:
        require(ok, unsupported('elision_guard_failed', name))
    check_training_step_shape()


def sync_step(trainer, model):
    """The final micro-step of the window: Trainer sets sync_gradients for it, and under DDP it runs outside
    no_sync. Either signal forces an ordinary backward."""
    ddp_syncing = getattr(model, 'require_backward_grad_sync', False)
    return bool(trainer.accelerator.sync_gradients) or bool(ddp_syncing)


def trainer_class(base):
    """Subclass of the pinned GRPOTrainer whose compute_loss applies the rule. `base` is passed in so importing
    this module never imports TRL."""

    class ElidingGRPOTrainer(base):
        def __init__(self, *args, akavion_events=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.akavion_elision = Counters()
            self.akavion_events = akavion_events
            check_trainer(self)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss = super().compute_loss(model, inputs, return_outputs=return_outputs,
                                        num_items_in_batch=num_items_in_batch)
            if not model.training:
                return loss
            counters = self.akavion_elision
            decision = decide(inputs['advantages'], loss, sync_step(self, model))
            if decision == ELIDE and 'tool_mask' in inputs:
                from . import rescore_fusion as fusion
                if ('completion_mask' not in inputs
                        or fusion.tool_mask_reason(inputs['completion_mask'], inputs['tool_mask']) is not None):
                    decision = INVALID_MASK
            if decision == ELIDE and counters.disabled:
                decision = DISABLED
            elif decision == ELIDE and counters.probe_due():
                counters.probes += 1
                trainable = [p for p in model.parameters() if p.requires_grad]
                started = time.perf_counter()
                passed = probe(loss, trainable)   # its bool() reads synchronize, so wall time covers the backward
                counters.probe_seconds += time.perf_counter() - started
                if not passed:
                    decision = PROBE_FAILED
                    counters.disabled = True
            counters.record(decision)
            if decision == PROBE_FAILED and self.akavion_events is not None:
                self.akavion_events.emit('elision_disabled', reason='probe_backward_not_finite_exact_zero',
                                         global_step=self.state.global_step, counters=counters.as_dict())
            if decision != ELIDE:
                return loss   # the ordinary backward, exactly as the baseline
            # Same value, no graph: the Trainer's backward reaches no parameter.
            return loss.detach().requires_grad_(True)

    ElidingGRPOTrainer.__qualname__ = ElidingGRPOTrainer.__name__ = 'ElidingGRPOTrainer'
    return ElidingGRPOTrainer
