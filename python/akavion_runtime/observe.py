"""Exclusive host spans and bounded aggregate observation; no token batches retained.

Clock logic uses integer nanoseconds and separate measured bookkeeping.
"""
from contextlib import contextmanager
import inspect
import math
import time

from .status import require, unsupported

PHASES = ('generation', 'weight_sync', 'reward', 'no_grad_scoring', 'rollout_other',
          'update_forward', 'update_backward', 'clip', 'optimizer', 'finish', 'loop_other')
BINS = tuple(2**i for i in range(4, 14))
SITES = ('_prepare_inputs', '_generate_and_score_completions', '_generate_single_turn',
         '_generate', '_calculate_rewards', '_get_per_token_logps_and_entropies',
         'compute_loss', '_compute_loss', 'training_step')


class PhaseClock:
    """Strictly nested exclusive intervals, with observation work charged separately."""
    def __init__(self, now=time.perf_counter_ns, synchronize=None, diagnostic=False):
        self.now, self.synchronize, self.diagnostic = now, synchronize, diagnostic
        self.totals = dict.fromkeys(PHASES, 0)
        self.counts = dict.fromkeys(PHASES, 0)
        self.stack = []
        self.root = None
        self.active = False
        self.observer_ns = self.sync_ns = self.unattributed_ns = self.sync_count = 0
        self.start_ns = self.end_ns = self.cursor = 0

    def account(self, end):
        phase = self.stack[-1] if self.stack else self.root
        elapsed = end - self.cursor
        if phase is None:
            self.unattributed_ns += elapsed
        else:
            self.totals[phase] += elapsed
        self.cursor = end

    def sync(self):
        if self.synchronize:
            begin = self.now()
            self.account(begin)
            self.synchronize()
            self.cursor = self.now()
            self.sync_ns += self.cursor - begin
            self.sync_count += 1

    @contextmanager
    def bookkeeping(self):
        if not self.active:
            yield
            return
        begin = self.now()
        self.account(begin)
        try:
            yield
        finally:
            self.cursor = self.now()
            self.observer_ns += self.cursor - begin

    def start(self):
        self.active = True
        self.start_ns = self.cursor = self.now()
        self.sync()

    def push(self, phase):
        if not self.active:
            return
        if phase not in PHASES:
            raise ValueError('unknown phase')
        if self.diagnostic:
            self.sync()
        with self.bookkeeping():
            self.stack.append(phase)
            self.counts[phase] += 1

    def pop(self, phase):
        if not self.active:
            return
        if not self.stack or self.stack[-1] != phase:
            raise RuntimeError('span mismatch')
        if self.diagnostic:
            self.sync()
        with self.bookkeeping():
            self.stack.pop()

    @contextmanager
    def span(self, phase):
        enabled = self.active
        if enabled:
            self.push(phase)
        try:
            yield
        finally:
            if enabled:
                self.pop(phase)

    def transition(self, phase):
        if self.active:
            if self.diagnostic:
                self.sync()
            with self.bookkeeping():
                self.root = phase
                if phase:
                    self.counts[phase] += 1

    def finish(self, materialize=None):
        if self.stack:
            raise RuntimeError('open spans')
        self.sync()
        if materialize:
            with self.bookkeeping():
                materialize()
        self.end_ns = self.now()
        self.account(self.end_ns)
        self.active = False

    def report(self, unavailable=()):
        wall_ns = self.end_ns - self.start_ns
        buckets = [*self.totals.values(), self.unattributed_ns, self.observer_ns, self.sync_ns]
        assert sum(buckets) == wall_ns
        carry_us = wall_ns // 1000 - sum(n // 1000 for n in buckets)
        return dict(window_wall_us=wall_ns // 1000,
                    unattributed_us=self.unattributed_ns // 1000 + carry_us,
                    observer_us=self.observer_ns // 1000, window_sync_us=self.sync_ns // 1000,
                    rounding_residual_ns=carry_us * 1000, explicit_sync_count=self.sync_count,
                    phases={p: dict(coverage=('not_applicable' if p in unavailable else
                                              'observed_host_span' if self.counts[p] else 'instrumented_not_invoked'),
                                    total_us=self.totals[p] // 1000, count=self.counts[p]) for p in PHASES})


class Census:
    """A fixed 32-scalar device buffer. Exactly one materialization after the end fence."""
    def __init__(self):
        self.values = None
        self.generations = self.microsteps = 0
        self.rescore = self.reference = False
        self.result = None

    def add(self, vector):
        import torch
        with torch.no_grad():
            vector = torch.stack(vector).to(dtype=torch.int64)
            if self.values is None:
                self.values = vector
            else:
                self.values.add_(vector)

    def generation(self, output):
        import torch
        adv = output['advantages'].detach()
        require(adv.ndim == 1, unsupported('observer_advantage_shape'))
        lengths = output['completion_mask'].detach().sum(-1)
        prompts = output['prompt_mask'].detach().sum(-1)
        zero = torch.isfinite(adv) & (adv == 0)
        scalar = lambda x: torch.full((), x, dtype=torch.int64, device=adv.device)
        z = scalar(0)
        vector = [scalar(adv.numel()), zero.sum(), (~torch.isfinite(adv)).sum(),
                  lengths.sum(), (lengths * zero).sum(), prompts.sum()]
        for values in (lengths, prompts):
            lower = 0
            for upper in BINS:
                vector.append(((values <= upper) & (values > lower if lower else values >= 0)).sum())
                lower = upper
            vector.append((values > BINS[-1]).sum())
        vector += [z, z, z, z]
        self.add(vector)
        self.generations += 1
        self.rescore |= output.get('old_per_token_logps') is not None
        self.reference |= output.get('ref_per_token_logps') is not None

    def microbatch(self, inputs):
        import torch
        adv = inputs['advantages'].detach()
        require(adv.ndim == 1, unsupported('observer_advantage_shape'))
        zero = torch.isfinite(adv) & (adv == 0)
        z = torch.zeros((), dtype=torch.int64, device=adv.device)
        self.add([z] * 28 + [torch.full((), adv.numel(), dtype=torch.int64, device=adv.device), zero.sum(),
                             torch.ones((), dtype=torch.int64, device=adv.device), zero.all().to(torch.int64)])
        self.microsteps += 1

    def materialize(self):
        require(self.values is not None, unsupported('partial_window'))
        self.result = self.values.tolist()  # after the explicit end fence, once per window

    def report(self):
        v = self.result
        keys = ('generation_rows', 'finite_exact_zero_rows', 'nonfinite_rows', 'completion_tokens',
                'zero_row_completion_tokens', 'prompt_tokens')
        rows = dict(zip(keys, v[:6]), generations=self.generations)
        rows.update(zip(('row_consumptions', 'zero_row_consumptions', 'update_microbatches',
                         'all_zero_microbatches'), v[28:]))
        names = tuple(f'le_{b}' for b in BINS) + ('gt_8192',)
        return rows, dict(completion=dict(zip(names, v[6:17])), prompt=dict(zip(names, v[17:28])))


def source_shape(base):
    """Every observed site must exist on the pinned source, including non-vLLM generation."""
    try:
        sources = {name: inspect.getsource(getattr(base, name)) for name in SITES}
        return (all(f'def {name}(' in text for name, text in sources.items())
                and 'self._generate_single_turn(' in sources['_generate']
                and 'self._generate(' in sources['_generate_and_score_completions']
                and 'self._generate_and_score_completions(' in sources['_prepare_inputs']
                and 'self._calculate_rewards(' in sources['_generate_and_score_completions'])
    except (AttributeError, OSError, TypeError):
        return False


def observed_trainer_class(base):
    """Build the direct pinned subclass; all observation sites pass through unchanged."""
    require(source_shape(base), unsupported('observer_source_shape'))

    class ObservedGRPOTrainer(base):
        def __init__(self, *args, observer, **kwargs):
            self.observer = observer
            super().__init__(*args, **kwargs)
            observer.measure(self._akavion_attach_sites)

        def _akavion_attach_sites(self):
            observer = self.observer
            from accelerate import Accelerator
            original_clip = self.accelerator.clip_grad_norm_
            require(getattr(original_clip, '__func__', None) is Accelerator.clip_grad_norm_,
                    unsupported('live_backend_modified'))
            def clip(*a, **kw):
                with observer.clock.span('clip'):
                    return original_clip(*a, **kw)
            self.accelerator.clip_grad_norm_ = clip
            if self.use_vllm:
                from trl.generation.vllm_generation import VLLMGeneration
                for name in ('generate', 'sync_weights'):
                    function = getattr(VLLMGeneration, name, None)
                    require(callable(function) and f'def {name}(' in inspect.getsource(function),
                            unsupported('observer_source_shape'))
                    require(getattr(getattr(self.vllm_generation, name), '__func__', None) is function,
                            unsupported('live_backend_modified'))
                for name, phase in (('generate', 'generation'), ('sync_weights', 'weight_sync')):
                    original = getattr(self.vllm_generation, name)
                    def wrap(*a, _original=original, _phase=phase, **kw):
                        with observer.clock.span(_phase):
                            return _original(*a, **kw)
                    setattr(self.vllm_generation, name, wrap)

        def _prepare_inputs(self, *args, **kwargs):
            with self.observer.clock.span('rollout_other'):
                output = super()._prepare_inputs(*args, **kwargs)
                if self.observer.clock.active:
                    with self.observer.clock.bookkeeping():
                        self.observer.measure(self.observer.census.microbatch, output)
                return output

        def _generate_and_score_completions(self, *args, **kwargs):
            output = super()._generate_and_score_completions(*args, **kwargs)
            if self.observer.clock.active:
                with self.observer.clock.bookkeeping():
                    self.observer.measure(self.observer.census.generation, output)
            return output

        def _generate_single_turn(self, *args, **kwargs):
            if self.use_vllm:
                return super()._generate_single_turn(*args, **kwargs)
            with self.observer.clock.span('generation'):
                return super()._generate_single_turn(*args, **kwargs)

        def _calculate_rewards(self, *args, **kwargs):
            with self.observer.clock.span('reward'):
                return super()._calculate_rewards(*args, **kwargs)

        def _get_per_token_logps_and_entropies(self, *args, **kwargs):
            import torch
            if torch.is_grad_enabled():
                return super()._get_per_token_logps_and_entropies(*args, **kwargs)
            with self.observer.clock.span('no_grad_scoring'):
                return super()._get_per_token_logps_and_entropies(*args, **kwargs)

        def compute_loss(self, *args, **kwargs):
            with self.observer.clock.span('update_forward'):
                return super().compute_loss(*args, **kwargs)

        def training_step(self, *args, **kwargs):
            with self.observer.clock.span('update_backward'):
                output = super().training_step(*args, **kwargs)
            self.observer.clock.transition('loop_other')
            return output

    return ObservedGRPOTrainer


class Observation:
    def __init__(self, warmup, window, mode, now=time.perf_counter_ns, *, productive=False, on_window=None):
        self.productive, self.on_window = productive, on_window
        self.failure = None
        self.observation_wall_ns = 0
        self.warmup, self.window, self.mode = warmup, window, mode
        self.clock = PhaseClock(now=now, diagnostic=mode == 'host_synchronized_diagnostic')
        self.census = Census()
        self.steps = []
        self.completed = False
        self.original_horizon = None
        self.trainer = None
        self.train_started = self.warmup_ns = self.step_started = 0
        self.memory = dict(source='not_applicable', peak_allocated_mib=None,
                           peak_reserved_mib=None, device_wide='not_sampled')

    def measure(self, operation, *args, **kwargs):
        if self.failure is not None:
            return
        if not self.productive:
            return operation(*args, **kwargs)
        try:
            return operation(*args, **kwargs)
        except Exception as err:
            self.failure = getattr(err, 'reason', 'observer_failed')
            self.clock.active = False

    def attach(self, trainer):
        import torch
        self.trainer = trainer
        require(trainer.accelerator.num_processes == 1, unsupported('multi_process_unsupported'))
        self.cuda = trainer.accelerator.device.type == 'cuda'
        require(trainer.accelerator.device.type in ('cpu', 'cuda'), unsupported('profile_device_unsupported'))
        if self.cuda:
            device = trainer.accelerator.device
            self.clock.synchronize = lambda: torch.cuda.synchronize(device)
        a = trainer.args
        self.cycle = math.lcm(a.steps_per_generation * a.num_iterations, a.gradient_accumulation_steps) // a.gradient_accumulation_steps
        require(self.warmup % self.cycle == 0 and self.window % self.cycle == 0,
                unsupported('window_not_cycle_aligned'))

    def callback(self):
        from transformers import TrainerCallback
        observation = self

        class Lifecycle(TrainerCallback):
            def refuse_activity(self, state, control):
                if observation.productive:
                    if state.global_step < observation.warmup + observation.window and (control.should_save or control.should_evaluate):
                        raise unsupported('save_or_eval_in_profile_range')
                    return
                if state.global_step <= observation.warmup + observation.window and (control.should_save or control.should_evaluate):
                    control.should_save = control.should_evaluate = False
                    control.should_training_stop = True
                    raise unsupported('save_or_eval_in_profile_range')

            def on_train_begin(self, args, state, control, **_):
                end = observation.warmup + observation.window
                if observation.productive:
                    require(state.global_step == 0 and end <= state.max_steps, unsupported('profile_exceeds_horizon'))
                    observation.train_started = observation.clock.now()
                    return
                require(state.global_step == 0 and end < state.max_steps, unsupported('profile_exceeds_horizon'))
                observation.original_horizon = state.max_steps
                require(not args.eval_on_start, unsupported('save_or_eval_in_profile_range'))
                end = observation.warmup + observation.window
                # Trainer has already resolved ratio-valued intervals against
                # the ORIGINAL horizon into state.{save,eval}_steps.
                for strategy, interval in ((args.save_strategy, state.save_steps),
                                           (args.eval_strategy, state.eval_steps)):
                    require(strategy != 'epoch' and not (strategy == 'steps' and 0 < interval <= end),
                            unsupported('save_or_eval_in_profile_range'))
                if not observation.train_started:
                    observation.train_started = observation.clock.now()

            def on_step_begin(self, args, state, control, **_):
                if state.global_step == observation.warmup:
                    observation.warmup_ns = observation.clock.now() - observation.train_started
                    observation.clock.start()
                    if observation.cuda and not observation.productive:
                        import torch
                        with observation.clock.bookkeeping():
                            torch.cuda.reset_peak_memory_stats(observation.trainer.accelerator.device)
                observation.step_started = observation.clock.now()
                observation.clock.transition(None)

            def on_substep_end(self, args, state, control, **_):
                observation.clock.transition('loop_other')

            def on_pre_optimizer_step(self, args, state, control, **_):
                observation.clock.transition('optimizer')

            def on_optimizer_step(self, args, state, control, **_):
                observation.clock.transition('finish')

            def on_step_end(self, args, state, control, **_):
                self.refuse_activity(state, control)
                c = observation.clock
                if c.active:
                    with c.bookkeeping():
                        observation.steps.append(c.now() - observation.step_started)
                if state.global_step == observation.warmup + observation.window:
                    if c.active:
                        def materialize():
                            observation.census.materialize()
                            if observation.cuda:
                                import torch
                                device = observation.trainer.accelerator.device
                                observation.memory.update(source='torch_caching_allocator_this_process',
                                    peak_allocated_mib=torch.cuda.max_memory_allocated(device) // 2**20,
                                    peak_reserved_mib=torch.cuda.max_memory_reserved(device) // 2**20)
                        c.finish(materialize)
                        observation.completed = True
                        observation.observation_wall_ns = c.now() - observation.train_started
                        if observation.on_window is not None:
                            observation.on_window(observation)
                    if not observation.productive:
                        control.should_training_stop = True
                else:
                    c.transition('loop_other')

            def on_epoch_end(self, args, state, control, **_):
                self.refuse_activity(state, control)

        if not self.productive:
            return Lifecycle()

        class ProductiveLifecycle(TrainerCallback):
            def __init__(self):
                self.lifecycle = Lifecycle()

        def guarded(name):
            def callback(self, *args, **kwargs):
                if not observation.completed:
                    observation.measure(getattr(self.lifecycle, name), *args, **kwargs)
            return callback
        for name in ('on_train_begin', 'on_step_begin', 'on_substep_end', 'on_pre_optimizer_step',
                     'on_optimizer_step', 'on_step_end', 'on_epoch_end'):
            setattr(ProductiveLifecycle, name, guarded(name))
        return ProductiveLifecycle()

    def validate(self):
        a = self.trainer.args
        r, _ = self.census.report() if self.census.result is not None else ({}, {})
        complete_window = self.trainer.state.global_step >= self.warmup + self.window if self.productive else (
            self.trainer.state.global_step == self.warmup + self.window)
        require(self.completed and not self.failure and complete_window
                and len(self.steps) == self.window
                and self.census.generations == self.window * a.gradient_accumulation_steps // (a.steps_per_generation * a.num_iterations)
                and self.census.microsteps == self.window * a.gradient_accumulation_steps
                and r.get('row_consumptions') == r.get('generation_rows', -1) * a.num_iterations
                and r.get('zero_row_consumptions') == r.get('finite_exact_zero_rows', -1) * a.num_iterations,
                unsupported('partial_window'))
