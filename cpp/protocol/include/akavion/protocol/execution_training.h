// Passive historical local self-report; no execution authority or attestation.
#pragma once
#include "akavion/protocol/execution.h"
#include "akavion/protocol/strategy_config.h"

namespace akavion::protocol::execution {
// R execution.rs:334-341: plain derived enum, distinct from TrainingStatusV3.
enum class TrainingStatus : std::uint8_t {
  Complete,
  StaticFusionRefused,
  RefusedBeforeUpdate,
  FailedPartial
};
// Extra native wire helper. Rust has no label/TryFrom<String>/Ord/Hash here.
[[nodiscard]] std::string_view label(TrainingStatus value) noexcept;
struct TrainingRecord {
  std::string schema;
  std::string runtime_version;
  TrainingStatus status{TrainingStatus::Complete};
  std::optional<std::string> reason;
  std::uint64_t last_completed_optimizer_step{};
  bool partial_state{};
  assessment::run::Strategy strategy{assessment::run::Strategy::Baseline};
  run::Source source{run::Source::TestScaffold};
  NativeBinding native;
  std::uint64_t native_event_count{};
  std::uint64_t monitor_overhead_ns{};
  std::uint64_t startup_us{};
  std::uint64_t fallback_batches{};
  std::uint64_t event_log_dropped_events{};
  std::uint64_t event_log_dropped_bytes{};
  std::uint64_t all_in_host_wall_us{};
  std::string transitive_imports;
  bool resumable{};
  bool operator==(const TrainingRecord&) const = default;
  // Implicit owned copy/move. No Rust inherent parse/validate; none added.
};
// Explicit bounded native helper subset of derived serde, not run::parse:
// 1..65,537 bytes inclusive, object-form records and string-form enums only.
// Rust also accepts positional records and TrainingStatus unit maps,
// unsupported here. All fields except reason are required; missing/null reason
// => None. No schema/runtime/native/counter/status-transition/domain
// validation.
[[nodiscard]] std::expected<TrainingRecord, Error> decode_training_record_v2(
    std::string_view bytes);
[[nodiscard]] std::expected<TrainingStatus, Error> decode_training_status(
    std::string_view bytes);
// Compact declaration order, no LF or output cap. None writes reason:null.
// Invalid native enum values/UTF-8 refuse. May throw bad_alloc; no strong copy-
// assignment guarantee, borrow checking or moved-from value preservation.
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const TrainingRecord& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    TrainingStatus value);
}  // namespace akavion::protocol::execution
