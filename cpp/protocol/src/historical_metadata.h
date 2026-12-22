#pragma once
#include "akavion/protocol/historical_run.h"
#include "run_intent_json.h"
#include "run_v4_admission_json.h"
namespace akavion::protocol::historical_detail {
using profile::detail::Field;
template <typename T>
struct Record {};
template <typename T>
struct Enum {};
template <>
struct Enum<assessment::measurement::Scope> {
  static constexpr std::array values{
      assessment::measurement::Scope::OneBundleFixedWorkQualificationOnly};
};
template <>
struct Enum<assessment::measurement::Authority> {
  static constexpr std::array values{
      assessment::measurement::Authority::
          MeasurementRequestOnlyNotExecutionOrSelection};
};
template <>
struct Enum<assessment::measurement::Bundle> {
  static constexpr std::array values{
      assessment::measurement::Bundle::RescoreFusion,
      assessment::measurement::Bundle::RowPacking,
      assessment::measurement::Bundle::Composed};
};
template <>
struct Enum<assessment::measurement::NoneReason> {
  static constexpr std::array values{
      assessment::measurement::NoneReason::InputRefused,
      assessment::measurement::NoneReason::NoEligibleMeasurement};
};
template <>
struct Record<assessment::measurement::Envelope> {
  using T = assessment::measurement::Envelope;
  static constexpr auto fields =
      std::tuple{Field{"scope", &T::scope},
                 Field{"rescore_fusion", &T::rescore_fusion},
                 Field{"row_packing", &T::row_packing},
                 Field{"composed", &T::composed},
                 Field{"numerics", &T::numerics},
                 Field{"warmup_steps", &T::warmup_steps},
                 Field{"window_steps", &T::window_steps},
                 Field{"timing_pairs", &T::timing_pairs},
                 Field{"retain_private_replay", &T::retain_private_replay}};
};
template <>
struct Enum<assessment::RequestSchema> {
  static constexpr std::array values{assessment::RequestSchema::V1,
                                     assessment::RequestSchema::V2,
                                     assessment::RequestSchema::V3};
};
template <>
struct Enum<run::RunSchema> {
  static constexpr std::array values{run::RunSchema::V3};
};
template <>
struct Enum<run::Reason> {
  static constexpr std::array values{run::Reason::CustomerBaseline,
                                     run::Reason::NumericalNotBitwise,
                                     run::Reason::LiveBenefitUnmeasured,
                                     run::Reason::LiveEvidenceNotAdmissible,
                                     run::Reason::ForecastNotAcknowledged,
                                     run::Reason::CostScopeIncomplete,
                                     run::Reason::LiveBenefitBelowThreshold,
                                     run::Reason::HorizonBelowForecastBreakEven,
                                     run::Reason::ConditionalEmpiricalForecast,
                                     run::Reason::PrivateConservativePolicy};
};
template <>
struct Enum<run::Semantics> {
  static constexpr std::array values{run::Semantics::BaselineOrAlignedRescore};
};
template <>
struct Record<run::Forecast> {
  using T = run::Forecast;
  static constexpr auto fields =
      std::tuple{Field{"assumption", &T::assumption},
                 Field{"scope", &T::scope},
                 Field{"horizon_steps", &T::horizon_steps},
                 Field{"window_steps", &T::window_steps},
                 Field{"worst_pair_saving_ns", &T::worst_pair_saving_ns},
                 Field{"all_in_cost_upper_us", &T::all_in_cost_upper_us}};
};
template <>
struct Record<run::Response> {
  using T = run::Response;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"request_id", &T::request_id},
                 Field{"request_sha256", &T::request_sha256},
                 Field{"issued_at", &T::issued_at},
                 Field{"expires_at", &T::expires_at},
                 Field{"strategy", &T::strategy},
                 Field{"reason", &T::reason},
                 Field{"assurance", &T::assurance},
                 Field{"semantics", &T::semantics},
                 Field{"validation", &T::validation},
                 Field{"forecast", &T::forecast}};
};
struct Wire {
  assessment::RequestSchema schema{};
  std::string request_id{};
  std::uint64_t created_at{};
  assessment::Policy policy{};
  std::string profile{};
  std::vector<std::string> reports{};
  std::vector<std::string> timings{};
  std::vector<std::string> session_exports{};
};
template <>
struct Record<Wire> {
  using T = Wire;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"request_id", &T::request_id},
                 Field{"created_at", &T::created_at},
                 Field{"policy", &T::policy},
                 Field{"profile", &T::profile},
                 Field{"reports", &T::reports},
                 Field{"timings", &T::timings},
                 Field{"session_exports", &T::session_exports}};
};
struct WireV2 {
  assessment::RequestSchema schema{};
  std::string request_id{};
  std::uint64_t created_at{};
  assessment::Policy policy{};
  std::string profile{};
  std::vector<std::string> reports{};
  std::vector<std::string> timings{};
  std::vector<std::string> session_exports{};
  assessment::measurement::Envelope measurement{};
};
template <>
struct Record<WireV2> {
  using T = WireV2;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"request_id", &T::request_id},
                 Field{"created_at", &T::created_at},
                 Field{"policy", &T::policy},
                 Field{"profile", &T::profile},
                 Field{"reports", &T::reports},
                 Field{"timings", &T::timings},
                 Field{"session_exports", &T::session_exports},
                 Field{"measurement", &T::measurement}};
};
struct WireV3 {
  assessment::RequestSchema schema{};
  std::string request_id{};
  std::uint64_t created_at{};
  assessment::Policy policy{};
  std::string profile{};
  std::vector<std::string> reports{};
  std::vector<std::string> timings{};
  std::vector<std::string> session_exports{};
  run::Intent run{};
};
template <>
struct Record<WireV3> {
  using T = WireV3;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"request_id", &T::request_id},
                 Field{"created_at", &T::created_at},
                 Field{"policy", &T::policy},
                 Field{"profile", &T::profile},
                 Field{"reports", &T::reports},
                 Field{"timings", &T::timings},
                 Field{"session_exports", &T::session_exports},
                 Field{"run", &T::run}};
};
}  // namespace akavion::protocol::historical_detail
