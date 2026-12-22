#pragma once
#include <memory>
#include <utility>
#include <variant>

#include "akavion/protocol/execution_records.h"
#include "akavion/protocol/execution_training.h"
#include "akavion/runtime/runtime_control.h"

namespace akavion::runtime {
namespace execution = protocol::execution;
using Strategy = protocol::assessment::run::Strategy;
using Composition = protocol::strategy::Composition;
struct Metadata {
  std::optional<protocol::run::Source> source;
  bool composed_counters_complete{};
  std::uint64_t monitor_overhead_ns{}, fallback_batches{},
      event_log_dropped_events{}, event_log_dropped_bytes{},
      all_in_host_wall_us{};
};
struct Prefix {
  std::uint64_t warmup_steps{}, window_steps{};
  bool eval_on_start{};
  std::string save_strategy, eval_strategy;
  std::uint64_t save_steps{}, eval_steps{};
};
struct Begin {
  std::uint64_t global_step{}, horizon{}, configured_horizon{}, startup_us{};
  std::optional<Prefix> prefix;
};
// Transport-free port of state.rs. No Python objects, clock, threads or I/O.
// Single owner; methods on the same instance require exclusive access.
class State {
 public:
  [[nodiscard]] static Result<State> checked(
      std::uint64_t horizon, std::uint64_t expected, Strategy strategy,
      execution::NativeBinding native, std::string runtime_version = "0.8.0");
  State(const State&) = delete;
  State& operator=(const State&) = delete;
  State(State&&) noexcept = default;
  State& operator=(State&&) noexcept = default;
  [[nodiscard]] Result<void> begin(std::uint64_t global, std::uint64_t horizon,
                                   std::uint64_t startup_us,
                                   std::uint64_t activation);
  [[nodiscard]] Result<void> step_begin(std::uint64_t step);
  [[nodiscard]] Result<void> pre_optimizer(std::uint64_t step);
  [[nodiscard]] Result<void> step_end(std::uint64_t step);
  void refuse() noexcept;
  [[nodiscard]] std::pair<std::uint64_t, bool> snapshot() const noexcept;
  [[nodiscard]] Strategy strategy() const noexcept { return strategy_; }
  [[nodiscard]] const std::optional<execution::TrainingRecord>& terminal()
      const& noexcept {
    return terminal_;
  }
  const std::optional<execution::TrainingRecord>& terminal() const&& = delete;
  [[nodiscard]] execution::TrainingRecord finalize(
      bool success, std::optional<std::string> reason,
      const Metadata& metadata);

 private:
  State(std::uint64_t horizon, std::uint64_t expected, Strategy strategy,
        execution::NativeBinding native, std::string runtime_version);
  enum class Phase : std::uint8_t {
    Ready,
    Between,
    Updating,
    Optimizer,
    Terminal
  };
  [[nodiscard]] Result<void> drift() noexcept;
  Phase phase_{Phase::Ready};
  std::uint64_t completed_{};
  bool partial_{};
  std::uint64_t expected_, horizon_;
  Strategy strategy_;
  execution::NativeBinding native_;
  std::string runtime_version_;
  std::uint64_t startup_us_{};
  std::optional<execution::TrainingRecord> terminal_;
};
using TerminalRecord =
    std::variant<execution::TrainingRecord, execution::TrainingRecordV3>;
// Session adds python.rs's poison latch, begin-prefix guards and composed
// record conversion. Exceptions leave the latch set; a caller catching an
// allocation exception cannot resume. It does not catch/translate exceptions.
class Session {
 public:
  [[nodiscard]] static Result<Session> checked(
      std::uint64_t horizon, std::uint64_t expected, Strategy strategy,
      execution::NativeBinding native, std::uint64_t activation,
      std::string runtime_version = "0.8.0");
  [[nodiscard]] static Result<Session> checked_composed(
      std::uint64_t horizon, std::uint64_t expected, Composition composition,
      execution::NativeBinding native, std::uint64_t activation);
  [[nodiscard]] static Result<Session> checked_schedule(
      std::uint64_t horizon, std::uint64_t expected,
      protocol::strategy::OptimizationsV4 optimizations,
      execution::NativeBinding native, std::uint64_t activation);
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  Session(Session&&) noexcept = default;
  Session& operator=(Session&&) noexcept = default;
  [[nodiscard]] Result<void> begin(const Begin& facts);
  [[nodiscard]] Result<void> begin_json(std::string_view facts);
  [[nodiscard]] Result<void> step_begin(std::uint64_t step);
  [[nodiscard]] Result<void> pre_optimizer(std::uint64_t step);
  [[nodiscard]] Result<void> step_end(std::uint64_t step);
  [[nodiscard]] std::pair<std::uint64_t, bool> snapshot() noexcept;
  [[nodiscard]] std::string_view strategy() const noexcept;
  [[nodiscard]] Result<TerminalRecord> finalize(
      bool success, std::optional<std::string> reason,
      const Metadata& metadata);
  [[nodiscard]] Result<std::string> finalize_json(
      bool success, std::optional<std::string> reason,
      std::string_view metadata);
  // Correspondence only; publication requires a production storage adapter.
  [[nodiscard]] bool owns_record(std::string_view record) const;

 private:
  Session(State state, std::uint64_t activation);
  [[nodiscard]] Result<TerminalRecord> finalize_entered(
      bool success, std::optional<std::string> reason,
      const Metadata& metadata);
  [[nodiscard]] Result<void> enter() noexcept;
  [[nodiscard]] Result<void> leave(Result<void> result) noexcept;
  [[nodiscard]] Result<void> begin_entered(const Begin& facts);
  std::unique_ptr<State> state_;
  std::uint64_t activation_;
  bool poisoned_{};
  std::optional<Composition> composition_;
  std::optional<protocol::strategy::OptimizationsV4> schedule_optimizations_;
  std::optional<execution::TrainingRecordV3> terminal_v3_;
  std::optional<std::string> terminal_v4_json_;
};
[[nodiscard]] Result<Begin> parse_begin(std::string_view raw);
[[nodiscard]] Result<Metadata> parse_metadata(std::string_view raw);
}  // namespace akavion::runtime
