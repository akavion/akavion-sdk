// Private field/vocabulary metadata; exact declared serde order and
// requiredness.
#pragma once
#include <array>
#include <tuple>

#include "akavion/protocol/strategy_config.h"
namespace akavion::protocol::m2e2::detail {
template <typename T, typename M>
struct Field {
  std::string_view key;
  M T::* member;
};
template <typename T>
struct Record {};
template <typename T>
struct Enum {};
template <>
struct Record<assessment::AcceptedNumerics> {
  using T = assessment::AcceptedNumerics;
  static constexpr auto fields =
      std::tuple{Field{"bitwise", &T::bitwise},
                 Field{"deterministic_replay", &T::deterministic_replay},
                 Field{"native_floor", &T::native_floor},
                 Field{"max_floor_factor_milli", &T::max_floor_factor_milli},
                 Field{"max_allowance_ppb", &T::max_allowance_ppb}};
};
template <>
struct Record<assessment::Policy> {
  using T = assessment::Policy;
  static constexpr auto fields = std::tuple{
      Field{"schema", &T::schema},
      Field{"scope", &T::scope},
      Field{"rescore_fusion", &T::rescore_fusion},
      Field{"row_packing", &T::row_packing},
      Field{"composed", &T::composed},
      Field{"experimental", &T::experimental},
      Field{"numerics", &T::numerics},
      Field{"min_timing_pairs", &T::min_timing_pairs},
      Field{"min_worst_pair_saving_ppm", &T::min_worst_pair_saving_ppm},
      Field{"max_evidence_age_seconds", &T::max_evidence_age_seconds}};
};
template <>
struct Record<strategy::Capabilities> {
  using T = strategy::Capabilities;
  static constexpr auto fields =
      std::tuple{Field{"dense_model", &T::dense_model},
                 Field{"single_process", &T::single_process},
                 Field{"vllm", &T::vllm}, Field{"gpu_count", &T::gpu_count},
                 Field{"memory_gib_per_gpu", &T::memory_gib_per_gpu}};
};
template <>
struct Record<strategy::StrategyConfigV2> {
  using T = strategy::StrategyConfigV2;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"framework", &T::framework},
                 Field{"strategy", &T::strategy},
                 Field{"policy", &T::policy},
                 Field{"semantics", &T::semantics},
                 Field{"required_evidence", &T::required_evidence},
                 Field{"capabilities", &T::capabilities}};
};
template <>
struct Record<strategy::StrategyConfigV3> {
  using T = strategy::StrategyConfigV3;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"framework", &T::framework},
                 Field{"composition", &T::composition},
                 Field{"no_benefit_forecast_acknowledged",
                       &T::no_benefit_forecast_acknowledged},
                 Field{"methods", &T::methods},
                 Field{"policy", &T::policy},
                 Field{"semantics", &T::semantics},
                 Field{"required_evidence", &T::required_evidence},
                 Field{"capabilities", &T::capabilities}};
};
template <>
struct Record<strategy::OptimizationsV4> {
  using T = strategy::OptimizationsV4;
  static constexpr auto fields = std::tuple{
      Field{"rescore_fusion", &T::rescore_fusion},
      Field{"zero_advantage_row_packing", &T::zero_advantage_row_packing},
      Field{"witness_elision", &T::witness_elision},
      Field{"fast_weight_sync", &T::fast_weight_sync}};
};
template <>
struct Record<strategy::StrategyConfigV4> {
  using T = strategy::StrategyConfigV4;
  static constexpr auto fields = std::tuple{
      Field{"schema", &T::schema}, Field{"optimizations", &T::optimizations}};
};
template <>
struct Enum<assessment::PolicySchema> {
  static constexpr std::array values{assessment::PolicySchema::V1};
};
template <>
struct Enum<assessment::PolicyScope> {
  static constexpr std::array values{
      assessment::PolicyScope::RestrictedPermissionsAndNumericsOnly};
};
template <>
struct Enum<assessment::Permission> {
  static constexpr std::array values{assessment::Permission::NotPermitted,
                                     assessment::Permission::Permitted};
};
template <>
struct Enum<assessment::ExperimentalAck> {
  static constexpr std::array values{
      assessment::ExperimentalAck::NotAcknowledged,
      assessment::ExperimentalAck::ProbeSampledNotProvedAcknowledged};
};
template <>
struct Enum<assessment::run::Strategy> {
  static constexpr std::array values{assessment::run::Strategy::Baseline,
                                     assessment::run::Strategy::RescoreFusion};
};
template <>
struct Enum<assessment::run::Semantics> {
  static constexpr std::array values{
      assessment::run::Semantics::BaselineOrAlignedRescore};
};
template <>
struct Enum<strategy::ConfigSchema> {
  static constexpr std::array values{strategy::ConfigSchema::V2};
};
template <>
struct Enum<strategy::EvidenceKind> {
  static constexpr std::array values{strategy::EvidenceKind::Qualification,
                                     strategy::EvidenceKind::LivePrefix,
                                     strategy::EvidenceKind::CampaignCosts};
};
template <>
struct Enum<strategy::ConfigSchemaV3> {
  static constexpr std::array values{strategy::ConfigSchemaV3::V3};
};
template <>
struct Enum<strategy::ConfigSchemaV4> {
  static constexpr std::array values{strategy::ConfigSchemaV4::V4};
};
template <>
struct Enum<strategy::Composition> {
  static constexpr std::array values{strategy::Composition::Baseline,
                                     strategy::Composition::ComposedExact};
};
template <>
struct Enum<strategy::MethodV3> {
  static constexpr std::array values{
      strategy::MethodV3::RescoreFusion,
      strategy::MethodV3::ZeroAdvantageRowPacking};
};
template <>
struct Enum<strategy::EvidenceKindV3> {
  static constexpr std::array values{strategy::EvidenceKindV3::Qualification,
                                     strategy::EvidenceKindV3::LiveCoverage};
};
template <>
struct Enum<strategy::SemanticsV3> {
  static constexpr std::array values{
      strategy::SemanticsV3::DirectComposedExact,
      strategy::SemanticsV3::BaselineCustomerMethod,
      strategy::SemanticsV3::ComposedExact};
};
template <>
struct Enum<legacy::Framework> {
  static constexpr std::array values{legacy::Framework::TrlGrpo,
                                     legacy::Framework::VerlPpo};
};
}  // namespace akavion::protocol::m2e2::detail
