// Private DTO metadata, retaining Rust declaration order. Wire is never public.
#pragma once
#include "akavion/protocol/run_v4_request.h"
#include "run_v4_live_json.h"
#include "strategy_config_json.h"
namespace akavion::protocol::m2f2::detail {
using profile::detail::Field;
template <typename T>
struct Record {};
template <typename T>
struct Enum {};
struct WireV4 {
  run_v4::RequestSchemaV4 schema{};
  std::string request_id;
  std::uint64_t created_at{};
  assessment::Policy policy;
  std::string profile;
  std::vector<std::string> reports;
  std::vector<std::string> timings;
  std::vector<std::string> session_exports;
  strategy::Composition composition_requested{};
  std::string config_sha256;
  run_v4::IntentV2 intent;
};
template <>
struct Record<run_v4::IntentV2> {
  using T = run_v4::IntentV2;
  static constexpr auto fields = std::tuple{
      Field{"schema", &T::schema}, Field{"start", &T::start},
      Field{"forecast", &T::forecast},
      Field{"live_coverage", &T::live_coverage}, Field{"costs", &T::costs}};
};
template <>
struct Record<run::Costs> {
  using T = run::Costs;
  static constexpr auto fields = std::tuple{
      Field{"campaign_id", &T::campaign_id},
      Field{"scope", &T::scope},
      Field{"profile_sha256", &T::profile_sha256},
      Field{"report_sha256", &T::report_sha256},
      Field{"live_sha256", &T::live_sha256},
      Field{"opened_at", &T::opened_at},
      Field{"closed_at", &T::closed_at},
      Field{"enclosing_wall_us", &T::enclosing_wall_us},
      Field{"additional_cost_upper_us", &T::additional_cost_upper_us},
      Field{"activation_upper_us", &T::activation_upper_us},
      Field{"complete", &T::complete}};
};
template <>
struct Record<WireV4> {
  using T = WireV4;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"request_id", &T::request_id},
                 Field{"created_at", &T::created_at},
                 Field{"policy", &T::policy},
                 Field{"profile", &T::profile},
                 Field{"reports", &T::reports},
                 Field{"timings", &T::timings},
                 Field{"session_exports", &T::session_exports},
                 Field{"composition_requested", &T::composition_requested},
                 Field{"config_sha256", &T::config_sha256},
                 Field{"intent", &T::intent}};
};
template <>
struct Enum<run_v4::RequestSchemaV4> {
  static constexpr std::array values{run_v4::RequestSchemaV4::V4};
};
template <>
struct Enum<run_v4::IntentSchemaV2> {
  static constexpr std::array values{run_v4::IntentSchemaV2::V2};
};
template <>
struct Enum<run_v4::ForecastModeV4> {
  static constexpr std::array values{
      run_v4::ForecastModeV4::None,
      run_v4::ForecastModeV4::
          CustomerRequestedCompositionNoBenefitForecastAcknowledged};
};
template <>
struct Enum<run::Start> {
  static constexpr std::array values{run::Start::FreshOnlyNoResume};
};
template <>
struct Enum<run::CostScope> {
  static constexpr std::array values{run::CostScope::RegisteredCampaign};
};
}  // namespace akavion::protocol::m2f2::detail
