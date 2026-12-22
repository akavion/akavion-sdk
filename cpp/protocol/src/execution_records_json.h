// Sibling specializations only: shared NativeBinding and codec remain
// M2g1-owned.
#pragma once
#include "akavion/protocol/execution_records.h"
#include "execution_json.h"
namespace akavion::protocol::execution::detail {
template <>
struct Record<TrainingRecordV3> {
  using T = TrainingRecordV3;
  static constexpr auto fields = std::tuple{
      profile::detail::Field{"schema", &T::schema},
      profile::detail::Field{"runtime_version", &T::runtime_version},
      profile::detail::Field{"status", &T::status},
      profile::detail::Field{"reason", &T::reason},
      profile::detail::Field{"last_completed_optimizer_step",
                             &T::last_completed_optimizer_step},
      profile::detail::Field{"partial_state", &T::partial_state},
      profile::detail::Field{"composition", &T::composition},
      profile::detail::Field{"composed_counters_complete",
                             &T::composed_counters_complete},
      profile::detail::Field{"source", &T::source},
      profile::detail::Field{"native", &T::native},
      profile::detail::Field{"native_event_count", &T::native_event_count},
      profile::detail::Field{"monitor_overhead_ns", &T::monitor_overhead_ns},
      profile::detail::Field{"startup_us", &T::startup_us},
      profile::detail::Field{"fallback_batches", &T::fallback_batches},
      profile::detail::Field{"event_log_dropped_events",
                             &T::event_log_dropped_events},
      profile::detail::Field{"event_log_dropped_bytes",
                             &T::event_log_dropped_bytes},
      profile::detail::Field{"all_in_host_wall_us", &T::all_in_host_wall_us},
      profile::detail::Field{"transitive_imports", &T::transitive_imports},
      profile::detail::Field{"resumable", &T::resumable}};
};
template <>
struct Record<LiveArmLocalV2> {
  using T = LiveArmLocalV2;
  static constexpr auto fields =
      std::tuple{profile::detail::Field{"schema", &T::schema},
                 profile::detail::Field{"runtime_version", &T::runtime_version},
                 profile::detail::Field{"worker_id", &T::worker_id},
                 profile::detail::Field{"native", &T::native},
                 profile::detail::Field{"evidence", &T::evidence}};
};
template <>
struct Enum<TrainingSchemaV3> {
  static constexpr std::array values{TrainingSchemaV3::V3};
};
template <>
struct Enum<LiveArmSchemaV2> {
  static constexpr std::array values{LiveArmSchemaV2::V2};
};
template <>
struct Enum<TrainingStatusV3> {
  static constexpr std::array values{
      TrainingStatusV3::Complete, TrainingStatusV3::StaticComposedRefused,
      TrainingStatusV3::RefusedBeforeUpdate, TrainingStatusV3::FailedPartial};
};
template <>
struct Enum<TrainingReasonV3> {
  static constexpr std::array values{TrainingReasonV3::StaticComposedRefused,
                                     TrainingReasonV3::ComposedExactGuardFailed,
                                     TrainingReasonV3::RuntimeGuardDrift,
                                     TrainingReasonV3::PartialStop,
                                     TrainingReasonV3::BackendException};
};
template <>
struct Enum<run::Source> : m2f1::detail::Enum<run::Source> {};
template <>
struct Enum<TransitiveImports> {
  static constexpr std::array values{TransitiveImports::Unbound};
};
}  // namespace akavion::protocol::execution::detail
