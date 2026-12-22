// Private declaration-order metadata. No public Glaze dependency.
#pragma once
#include "akavion/protocol/run_intent.h"
#include "qualification_json.h"
#include "run_v4_request_json.h"
namespace akavion::protocol::m2h1::detail {
namespace base = m2f2::detail;
using profile::detail::Field;
template <typename T>
struct Record {};
template <typename T>
struct Enum {};
template <>
struct Record<run::Pair> {
  using T = run::Pair;
  static constexpr auto fields =
      std::tuple{Field{"order", &T::order},
                 Field{"baseline_ns", &T::baseline_ns},
                 Field{"candidate_ns", &T::candidate_ns},
                 Field{"baseline_observer_ns", &T::baseline_observer_ns},
                 Field{"candidate_observer_ns", &T::candidate_observer_ns},
                 Field{"work_equal", &T::work_equal},
                 Field{"trajectory_equal", &T::trajectory_equal},
                 Field{"fused_batches", &T::fused_batches},
                 Field{"fused_forwards", &T::fused_forwards},
                 Field{"fallback_batches", &T::fallback_batches}};
};
template <>
struct Record<run::Live> {
  using T = run::Live;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"trial_id", &T::trial_id},
                 Field{"profile_sha256", &T::profile_sha256},
                 Field{"report_sha256", &T::report_sha256},
                 Field{"created_at", &T::created_at},
                 Field{"source", &T::source},
                 Field{"scope", &T::scope},
                 Field{"validation", &T::validation},
                 Field{"attestation", &T::attestation},
                 Field{"runtime", &T::runtime},
                 Field{"warmup_steps", &T::warmup_steps},
                 Field{"window_steps", &T::window_steps},
                 Field{"horizon_steps", &T::horizon_steps},
                 Field{"all_in_host_wall_us", &T::all_in_host_wall_us},
                 Field{"complete", &T::complete},
                 Field{"pairs", &T::pairs}};
};
template <>
struct Record<run::Intent> {
  using T = run::Intent;
  static constexpr auto fields =
      std::tuple{Field{"start", &T::start}, Field{"forecast", &T::forecast},
                 Field{"live", &T::live}, Field{"costs", &T::costs}};
};
template <>
struct Enum<run::ForecastMode> {
  static constexpr std::array values{
      run::ForecastMode::None,
      run::ForecastMode::ConditionalEmpiricalLivePrefixAcknowledged};
};
template <>
struct Enum<run::LiveSchema> {
  static constexpr std::array values{run::LiveSchema::V1};
};
template <>
struct Enum<run::LiveScope> {
  static constexpr std::array values{
      run::LiveScope::ActualGenerationRewardsAndRuntimeFusionHookPrefix};
};
template <typename T>
constexpr auto fields_for() {
  if constexpr (std::same_as<T, run::Costs>)
    return base::Record<T>::fields;
  else
    return Record<T>::fields;
}
template <typename T>
constexpr auto enum_values() {
  if constexpr (requires { Enum<T>::values; })
    return Enum<T>::values;
  else if constexpr (std::same_as<T, run::Start> ||
                     std::same_as<T, run::CostScope>)
    return base::Enum<T>::values;
  else if constexpr (std::same_as<T, run::Source> ||
                     std::same_as<T, run::Validation>)
    return m2f1::detail::Enum<T>::values;
  else if constexpr (std::same_as<T, qualification::PairOrder>)
    return qualification::detail::Enum<T>::values;
  else
    return profile::detail::Enum<T>::values;
}
// Existing Field carries an omission flag. No new optional omission/default
// facility: every Intent member must occur even when its value is null.
static_assert(
    std::apply([](const auto&... f) { return ((!f.optional_omitted) && ...); },
               Record<run::Intent>::fields));
static_assert(std::tuple_size_v<decltype(Record<run::Intent>::fields)> == 4);
static_assert(std::tuple_size_v<decltype(Record<run::Pair>::fields)> == 10);
static_assert(std::tuple_size_v<decltype(Record<run::Live>::fields)> == 16);
}  // namespace akavion::protocol::m2h1::detail
