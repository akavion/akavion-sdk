#include "akavion/runtime/runtime_session.h"

#include <limits>

#include "runtime_control_json.h"
namespace akavion::runtime {
// Positional argument order matches the corresponding R runtime API.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
State::State(std::uint64_t horizon, std::uint64_t expected, Strategy strategy,
             execution::NativeBinding native, std::string runtime_version)
    : expected_(expected),
      horizon_(horizon),
      strategy_(strategy),
      native_(std::move(native)),
      runtime_version_(std::move(runtime_version)) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
}
Result<State> State::checked(std::uint64_t horizon, std::uint64_t expected,
                             Strategy strategy, execution::NativeBinding native,
                             std::string runtime_version) {
  if (expected == 0 || expected > horizon)
    return fail("fresh_horizon_required");
  if (runtime_version != native_runtime_version)
    return fail("native_runtime_mismatch");
  return State(horizon, expected, strategy, std::move(native),
               std::move(runtime_version));
}
// Positional argument order matches the corresponding R runtime API.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
Result<void> State::begin(std::uint64_t global, std::uint64_t horizon,
                          std::uint64_t startup, std::uint64_t activation) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (phase_ != Phase::Ready || global != 0 || horizon != horizon_) {
    refuse();
    return fail("fresh_horizon_required");
  }
  startup_us_ = startup;
  if (startup > activation) {
    refuse();
    return fail("activation_cost_bound_exceeded");
  }
  phase_ = Phase::Between;
  return {};
}
Result<void> State::drift() noexcept {
  if (phase_ != Phase::Terminal) partial_ = true;
  phase_ = Phase::Terminal;
  return fail("runtime_step_drift");
}
Result<void> State::step_begin(std::uint64_t step) {
  if (phase_ != Phase::Between || step != completed_ || step >= expected_)
    return drift();
  partial_ = true;
  phase_ = Phase::Updating;
  return {};
}
Result<void> State::pre_optimizer(std::uint64_t step) {
  if (phase_ != Phase::Updating || step != completed_) return drift();
  phase_ = Phase::Optimizer;
  return {};
}
Result<void> State::step_end(std::uint64_t step) {
  if (phase_ != Phase::Optimizer ||
      completed_ == std::numeric_limits<std::uint64_t>::max() ||
      completed_ + 1 != step || step > expected_)
    return drift();
  completed_ = step;
  partial_ = false;
  phase_ = Phase::Between;
  return {};
}
void State::refuse() noexcept {
  if (phase_ != Phase::Ready && phase_ != Phase::Terminal) partial_ = true;
  phase_ = Phase::Terminal;
}
std::pair<std::uint64_t, bool> State::snapshot() const noexcept {
  return {completed_, partial_};
}
execution::TrainingRecord State::finalize(bool success,
                                          std::optional<std::string> reason,
                                          const Metadata& m) {
  if (terminal_) return *terminal_;
  using Status = execution::TrainingStatus;
  Status status{};
  if (success && phase_ == Phase::Between && completed_ == expected_ &&
      !partial_)
    status = Status::Complete;
  else {
    if (success) reason = "partial_training";
    if (reason == "backend_exception" && phase_ != Phase::Ready)
      partial_ = true;
    if (completed_ > 0 || partial_)
      status = Status::FailedPartial;
    else if (phase_ == Phase::Ready && strategy_ == Strategy::RescoreFusion &&
             reason == "rescore_fusion_guard_failed")
      status = Status::StaticFusionRefused;
    else
      status = Status::RefusedBeforeUpdate;
  }
  phase_ = Phase::Terminal;
  execution::TrainingRecord record{
      .schema = "akavion.training-local.v2",
      .runtime_version = runtime_version_,
      .status = status,
      .reason = std::move(reason),
      .last_completed_optimizer_step = completed_,
      .partial_state = partial_,
      .strategy = strategy_,
      .source = m.source.value_or(protocol::run::Source::TestScaffold),
      .native = native_,
      .native_event_count = completed_,
      .monitor_overhead_ns = m.monitor_overhead_ns,
      .startup_us = startup_us_,
      .fallback_batches = m.fallback_batches,
      .event_log_dropped_events = m.event_log_dropped_events,
      .event_log_dropped_bytes = m.event_log_dropped_bytes,
      .all_in_host_wall_us = m.all_in_host_wall_us,
      .transitive_imports = "not_bound",
      .resumable = false};
  terminal_ = record;
  return record;
}
Session::Session(State state, std::uint64_t activation)
    : state_(std::make_unique<State>(std::move(state))),
      activation_(activation) {}
Result<Session> Session::checked(std::uint64_t horizon, std::uint64_t expected,
                                 Strategy strategy,
                                 execution::NativeBinding native,
                                 std::uint64_t activation,
                                 std::string runtime_version) {
  auto state = State::checked(horizon, expected, strategy, std::move(native),
                              std::move(runtime_version));
  if (!state) return std::unexpected(state.error());
  return Session(std::move(*state), activation);
}
Result<Session> Session::checked_composed(std::uint64_t horizon,
                                          std::uint64_t expected,
                                          Composition composition,
                                          execution::NativeBinding native,
                                          std::uint64_t activation) {
  auto session = checked(horizon, expected, Strategy::Baseline,
                         std::move(native), activation);
  if (session) session->composition_ = composition;
  return session;
}
Result<Session> Session::checked_schedule(
    std::uint64_t horizon, std::uint64_t expected,
    protocol::strategy::OptimizationsV4 optimizations,
    execution::NativeBinding native, std::uint64_t activation) {
  const bool any = optimizations.rescore_fusion ||
                   optimizations.zero_advantage_row_packing ||
                   optimizations.witness_elision ||
                   optimizations.fast_weight_sync;
  if (!any) {
    return checked_composed(horizon, expected, Composition::Baseline,
                            std::move(native), activation);
  }
  if (optimizations.rescore_fusion &&
      optimizations.zero_advantage_row_packing &&
      !optimizations.witness_elision && !optimizations.fast_weight_sync) {
    return checked_composed(horizon, expected, Composition::ComposedExact,
                            std::move(native), activation);
  }
  auto session = checked(horizon, expected, Strategy::Baseline,
                         std::move(native), activation);
  if (session) {
    session->composition_ = Composition::ComposedExact;
    session->schedule_optimizations_ = optimizations;
  }
  return session;
}
Result<void> Session::enter() noexcept {
  if (!state_) return fail("runtime_step_drift");
  if (poisoned_) {
    state_->refuse();
    return fail("runtime_step_drift");
  }
  poisoned_ = true;
  return {};
}
Result<void> Session::leave(Result<void> result) noexcept {
  if (result)
    poisoned_ = false;
  else
    state_->refuse();
  return result;
}
Result<void> Session::begin_entered(const Begin& b) {
  if (composition_ && b.startup_us >= activation_)
    return fail("activation_cost_bound_exceeded");
  if (b.configured_horizon != b.horizon) return fail("fresh_horizon_required");
  if (b.prefix) {
    const auto& p = *b.prefix;
    if (p.warmup_steps >
        std::numeric_limits<std::uint64_t>::max() - p.window_steps)
      return fail("live_exceeds_horizon");
    const auto end = p.warmup_steps + p.window_steps;
    if (end >= b.horizon || p.eval_on_start)
      return fail("live_exceeds_horizon");
    for (const auto& [strategy, interval] :
         {std::pair{p.save_strategy, p.save_steps},
          std::pair{p.eval_strategy, p.eval_steps}}) {
      if (strategy == "epoch" ||
          (strategy == "steps" && interval > 0 && interval <= end))
        return fail("save_or_eval_in_live_prefix");
    }
  }
  return state_->begin(b.global_step, b.horizon, b.startup_us, activation_);
}
Result<void> Session::begin(const Begin& b) {
  auto entered = enter();
  if (!entered) return entered;
  return leave(begin_entered(b));
}
Result<void> Session::begin_json(std::string_view raw) {
  auto entered = enter();
  if (!entered) return entered;
  auto b = parse_begin(raw);
  if (!b) return leave(std::unexpected(b.error()));
  return leave(begin_entered(*b));
}
Result<void> Session::step_begin(std::uint64_t step) {
  auto e = enter();
  if (!e) return e;
  return leave(state_->step_begin(step));
}
Result<void> Session::pre_optimizer(std::uint64_t step) {
  auto e = enter();
  if (!e) return e;
  return leave(state_->pre_optimizer(step));
}
Result<void> Session::step_end(std::uint64_t step) {
  auto e = enter();
  if (!e) return e;
  return leave(state_->step_end(step));
}
std::pair<std::uint64_t, bool> Session::snapshot() noexcept {
  if (!state_) return {0, true};
  if (poisoned_) state_->refuse();
  return state_->snapshot();
}
std::string_view Session::strategy() const noexcept {
  if (!state_) return {};
  if (schedule_optimizations_) return "configured_schedule";
  return composition_ ? protocol::strategy::label(*composition_)
                      : protocol::assessment::run::label(state_->strategy());
}
Result<TerminalRecord> Session::finalize(bool success,
                                         std::optional<std::string> reason,
                                         const Metadata& m) {
  if (!state_) return fail("runtime_step_drift");
  if (poisoned_) state_->refuse();
  poisoned_ = true;
  return finalize_entered(success, std::move(reason), m);
}
Result<TerminalRecord> Session::finalize_entered(
    bool success, std::optional<std::string> reason, const Metadata& m) {
  if (!composition_)
    return TerminalRecord(state_->finalize(success, std::move(reason), m));
  if (terminal_v3_) return TerminalRecord(*terminal_v3_);
  const auto old = state_->finalize(success, reason, m);
  using Status = execution::TrainingStatusV3;
  using Reason = execution::TrainingReasonV3;
  std::optional<Reason> why;
  if (old.status != execution::TrainingStatus::Complete) {
    if (reason == "static_composed_refused")
      why = Reason::StaticComposedRefused;
    else if (reason == "composed_exact_guard_failed")
      why = Reason::ComposedExactGuardFailed;
    else if (reason == "backend_exception")
      why = Reason::BackendException;
    else if (!reason || reason == "interrupted" ||
             reason == "partial_training" || reason == "partial_stop")
      why = Reason::PartialStop;
    else
      why = Reason::RuntimeGuardDrift;
  }
  const auto status =
      old.status == execution::TrainingStatus::Complete ? Status::Complete
      : old.partial_state || old.last_completed_optimizer_step > 0
          ? Status::FailedPartial
      : *composition_ == Composition::ComposedExact &&
              (why == Reason::StaticComposedRefused ||
               why == Reason::ComposedExactGuardFailed)
          ? Status::StaticComposedRefused
          : Status::RefusedBeforeUpdate;
  execution::TrainingRecordV3 record{
      .schema = execution::TrainingSchemaV3::V3,
      .runtime_version = protocol::profile::Runtime::V080,
      .status = status,
      .reason = why,
      .last_completed_optimizer_step = old.last_completed_optimizer_step,
      .partial_state = old.partial_state || status == Status::FailedPartial,
      .composition = *composition_,
      .composed_counters_complete =
          *composition_ == Composition::ComposedExact &&
          m.composed_counters_complete,
      .source = old.source,
      .native = old.native,
      .native_event_count = old.native_event_count,
      .monitor_overhead_ns = old.monitor_overhead_ns,
      .startup_us = old.startup_us,
      .fallback_batches = old.fallback_batches,
      .event_log_dropped_events = old.event_log_dropped_events,
      .event_log_dropped_bytes = old.event_log_dropped_bytes,
      .all_in_host_wall_us = old.all_in_host_wall_us,
      .transitive_imports = execution::TransitiveImports::Unbound,
      .resumable = false};
  if (!record.validate()) return fail("native_record_failed_unknown_partial");
  terminal_v3_ = record;
  return TerminalRecord(std::move(record));
}
Result<std::string> Session::finalize_json(bool success,
                                           std::optional<std::string> reason,
                                           std::string_view raw) {
  if (!state_) return fail("runtime_step_drift");
  if (poisoned_) state_->refuse();
  poisoned_ = true;
  auto metadata = parse_metadata(raw);
  if (!metadata) {
    state_->refuse();
    return std::unexpected(metadata.error());
  }
  auto record = finalize_entered(success, std::move(reason), *metadata);
  if (!record) return std::unexpected(record.error());
  auto bytes = std::visit(
      [](const auto& r) { return execution::serialize_value(r); }, *record);
  if (!bytes) return fail("native_record_failed_unknown_partial");
  if (schedule_optimizations_) {
    if (terminal_v4_json_) return *terminal_v4_json_;
    std::string out = std::move(*bytes);
    constexpr std::string_view v3_schema =
        R"("schema":"akavion.training-local.v3")";
    constexpr std::string_view v4_schema =
        R"("schema":"akavion.training-local.v4")";
    const auto s_pos = out.find(v3_schema);
    if (s_pos == std::string::npos)
      return fail("native_record_failed_unknown_partial");
    out.replace(s_pos, v3_schema.size(), v4_schema);
    constexpr std::string_view v3_comp = R"("composition":"composed_exact")";
    const auto c_pos = out.find(v3_comp);
    if (c_pos == std::string::npos)
      return fail("native_record_failed_unknown_partial");
    const auto b_str = [](bool v) noexcept -> std::string_view {
      return v ? "true" : "false";
    };
    std::string v4_comp =
        R"("composition":"configured_schedule","optimizations":{"rescore_fusion":)";
    v4_comp += b_str(schedule_optimizations_->rescore_fusion);
    v4_comp += R"(,"zero_advantage_row_packing":)";
    v4_comp += b_str(schedule_optimizations_->zero_advantage_row_packing);
    v4_comp += R"(,"witness_elision":)";
    v4_comp += b_str(schedule_optimizations_->witness_elision);
    v4_comp += R"(,"fast_weight_sync":)";
    v4_comp += b_str(schedule_optimizations_->fast_weight_sync);
    v4_comp += '}';
    out.replace(c_pos, v3_comp.size(), v4_comp);
    terminal_v4_json_ = out;
    return out;
  }
  return std::move(*bytes);
}
bool Session::owns_record(std::string_view raw) const {
  if (!state_) return false;
  if (schedule_optimizations_) {
    return terminal_v4_json_ && raw == *terminal_v4_json_;
  }
  if (composition_) {
    auto r = execution::TrainingRecordV3::parse(raw);
    return r && terminal_v3_ && *r == *terminal_v3_;
  }
  if (raw.empty() || raw.size() > 65536) return false;
  // R write_record uses run::parse, whose reserialized Value must equal the
  // input. Unlike raw derived serde, it requires the nullable reason field.
  auto object = detail::object(raw);
  if (!object || !object->contains("reason")) return false;
  auto r = execution::decode_training_record_v2(raw);
  return r && state_->terminal() && *r == *state_->terminal();
}
Result<Begin> parse_begin(std::string_view raw) {
  auto o = detail::record(
      raw,
      {"global_step", "horizon", "configured_horizon", "startup_us", "prefix"},
      5);
  Begin b;
  if (!o ||
      !detail::fields(
          *o, {"global_step", "horizon", "configured_horizon", "startup_us"},
          {"prefix"}) ||
      !detail::get(*o, "global_step", b.global_step) ||
      !detail::get(*o, "horizon", b.horizon) ||
      !detail::get(*o, "configured_horizon", b.configured_horizon) ||
      !detail::get(*o, "startup_us", b.startup_us))
    return fail("native_facts_invalid");
  if (o->contains("prefix") && detail::trim(o->at("prefix")) != "null") {
    auto p = detail::record(
        o->at("prefix"),
        {"warmup_steps", "window_steps", "eval_on_start", "save_strategy",
         "eval_strategy", "save_steps", "eval_steps"},
        7);
    Prefix v;
    if (!p ||
        !detail::fields(*p, {"warmup_steps", "window_steps", "eval_on_start",
                             "save_strategy", "eval_strategy", "save_steps",
                             "eval_steps"}) ||
        !detail::get(*p, "warmup_steps", v.warmup_steps) ||
        !detail::get(*p, "window_steps", v.window_steps) ||
        !detail::get(*p, "eval_on_start", v.eval_on_start) ||
        !detail::get(*p, "save_strategy", v.save_strategy) ||
        !detail::get(*p, "eval_strategy", v.eval_strategy) ||
        !detail::get(*p, "save_steps", v.save_steps) ||
        !detail::get(*p, "eval_steps", v.eval_steps))
      return fail("native_facts_invalid");
    b.prefix = std::move(v);
  }
  return b;
}
Result<Metadata> parse_metadata(std::string_view raw) {
  auto o = detail::record(
      raw,
      {"source", "composed_counters_complete", "monitor_overhead_ns",
       "fallback_batches", "event_log_dropped_events",
       "event_log_dropped_bytes", "all_in_host_wall_us"},
      7);
  Metadata m;
  if (!o ||
      !detail::fields(*o,
                      {"monitor_overhead_ns", "fallback_batches",
                       "event_log_dropped_events", "event_log_dropped_bytes",
                       "all_in_host_wall_us"},
                      {"source", "composed_counters_complete"}) ||
      !detail::get(*o, "monitor_overhead_ns", m.monitor_overhead_ns) ||
      !detail::get(*o, "fallback_batches", m.fallback_batches) ||
      !detail::get(*o, "event_log_dropped_events",
                   m.event_log_dropped_events) ||
      !detail::get(*o, "event_log_dropped_bytes", m.event_log_dropped_bytes) ||
      !detail::get(*o, "all_in_host_wall_us", m.all_in_host_wall_us))
    return fail("native_facts_invalid");
  if (o->contains("composed_counters_complete") &&
      !detail::get(*o, "composed_counters_complete",
                   m.composed_counters_complete))
    return fail("native_facts_invalid");
  if (o->contains("source") && detail::trim(o->at("source")) != "null") {
    std::string source;
    if (!detail::get(*o, "source", source)) return fail("native_facts_invalid");
    if (source == "test_scaffold")
      m.source = protocol::run::Source::TestScaffold;
    else if (source == "runtime_observation")
      m.source = protocol::run::Source::RuntimeObservation;
    else
      return fail("native_facts_invalid");
  }
  return m;
}
}  // namespace akavion::runtime
