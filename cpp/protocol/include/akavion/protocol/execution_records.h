#pragma once

#include <concepts>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>

#include "akavion/protocol/execution.h"
#include "akavion/protocol/run_v4_live.h"
#include "akavion/protocol/strategy_config.h"

namespace akavion::protocol::execution {
// These mutable owned DTOs carry self-reported local facts, not authority.
// Enum declaration order is Rust vocabulary order. No stable layout/ABI claim.
enum class TrainingSchemaV3 : std::uint8_t { V3 };
enum class LiveArmSchemaV2 : std::uint8_t { V2 };
enum class TrainingStatusV3 : std::uint8_t {
  Complete,
  StaticComposedRefused,
  RefusedBeforeUpdate,
  FailedPartial
};
enum class TrainingReasonV3 : std::uint8_t {
  StaticComposedRefused,
  ComposedExactGuardFailed,
  RuntimeGuardDrift,
  PartialStop,
  BackendException
};
enum class TransitiveImports : std::uint8_t { Unbound };
#define AKAVION_LOCAL_SCALAR(T)                                    \
  [[nodiscard]] std::string_view label(T value) noexcept;          \
  [[nodiscard]] std::expected<std::string, Error> serialize_value( \
      const T& value);
AKAVION_LOCAL_SCALAR(TrainingSchemaV3)
AKAVION_LOCAL_SCALAR(LiveArmSchemaV2)
AKAVION_LOCAL_SCALAR(TrainingStatusV3)
AKAVION_LOCAL_SCALAR(TrainingReasonV3)
AKAVION_LOCAL_SCALAR(TransitiveImports)
#undef AKAVION_LOCAL_SCALAR

struct TrainingRecordV3 {
  TrainingSchemaV3 schema{};
  profile::Runtime runtime_version{};
  TrainingStatusV3 status{};
  std::optional<TrainingReasonV3> reason{};
  std::uint64_t last_completed_optimizer_step{};
  bool partial_state{};
  strategy::Composition composition{};
  bool composed_counters_complete{};
  run::Source source{};
  NativeBinding native{};
  std::uint64_t native_event_count{};
  std::uint64_t monitor_overhead_ns{};
  std::uint64_t startup_us{};
  std::uint64_t fallback_batches{};
  std::uint64_t event_log_dropped_events{};
  std::uint64_t event_log_dropped_bytes{};
  std::uint64_t all_in_host_wall_us{};
  TransitiveImports transitive_imports{};
  bool resumable{};
  bool operator==(const TrainingRecordV3&) const = default;
  [[nodiscard]] static std::expected<TrainingRecordV3, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<void, Error> validate() const;
};

// Borrowed for the duration of check only. Caller keeps all storage alive and
// unchanged during the call. No views or references enter a returned value.
struct LiveArmBindings {
  std::string_view worker_id;
  std::string_view trial_id;
  const NativeBinding& native;
  std::string_view profile;
  std::string_view report;
};
struct LiveArmLocalV2 {
  LiveArmSchemaV2 schema{};
  profile::Runtime runtime_version{};
  std::string worker_id{};
  NativeBinding native{};
  run_v4::LiveV2 evidence{};
  bool operator==(const LiveArmLocalV2&) const = default;
  [[nodiscard]] static std::expected<LiveArmLocalV2, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<void, Error> check(LiveArmBindings input) const;
};

// Migration helpers for derived serde: bounded object-form DTOs only; these
// never call semantic validators. reason is required, accepts null, and is
// emitted as null when absent. Writers are compact, declared-order, no LF and
// no protocol output cap. Invalid UTF-8/forged enum values refuse. Ordinary
// allocation failure propagates to the caller boundary as in other slices.
[[nodiscard]] std::expected<TrainingRecordV3, Error> decode_training_record(
    std::string_view bytes);
[[nodiscard]] std::expected<LiveArmLocalV2, Error> decode_live_arm(
    std::string_view bytes);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const TrainingRecordV3& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const LiveArmLocalV2& value);

template <typename T>
concept ExecutionRecordScalar =
    std::same_as<T, TrainingSchemaV3> || std::same_as<T, LiveArmSchemaV2> ||
    std::same_as<T, TrainingStatusV3> || std::same_as<T, TrainingReasonV3> ||
    std::same_as<T, TransitiveImports>;
// Equivalent token conversion to Rust TryFrom<String>; owns no caller input.
template <ExecutionRecordScalar T>
[[nodiscard]] std::expected<T, Error> try_from(std::string_view token);
template <ExecutionRecordScalar T>
[[nodiscard]] std::expected<T, Error> decode_execution_record_scalar(
    std::string_view bytes);
#define AKAVION_LOCAL_SCALAR(T)                                              \
  extern template std::expected<T, Error> try_from<T>(std::string_view);     \
  extern template std::expected<T, Error> decode_execution_record_scalar<T>( \
      std::string_view);
AKAVION_LOCAL_SCALAR(TrainingSchemaV3)
AKAVION_LOCAL_SCALAR(LiveArmSchemaV2)
AKAVION_LOCAL_SCALAR(TrainingStatusV3)
AKAVION_LOCAL_SCALAR(TrainingReasonV3)
AKAVION_LOCAL_SCALAR(TransitiveImports)
#undef AKAVION_LOCAL_SCALAR
}  // namespace akavion::protocol::execution
