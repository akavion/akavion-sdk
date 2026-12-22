#include <array>

#include "akavion/protocol/run_v4_prerequisites.h"
#include "run_v4_request_json.h"
namespace akavion::protocol::m2f2::detail {
template <>
struct Enum<run_v4::ReasonV4> {
  static constexpr std::array values{
      run_v4::ReasonV4::CustomerBaseline,
      run_v4::ReasonV4::ConfigurationMismatch,
      run_v4::ReasonV4::NumericalNotWithinBound,
      run_v4::ReasonV4::QualificationMissing,
      run_v4::ReasonV4::LiveCoverageMissing,
      run_v4::ReasonV4::LiveCoverageNotAdmissible,
      run_v4::ReasonV4::ForecastNotAcknowledged,
      run_v4::ReasonV4::PrivateConservativePolicy,
      run_v4::ReasonV4::CustomerRequestedNoBenefitForecast};
};
}  // namespace akavion::protocol::m2f2::detail
namespace akavion::protocol::run_v4 {
std::string_view label(ReasonV4 value) noexcept {
  switch (value) {
    case ReasonV4::CustomerBaseline:
      return "customer_baseline";
    case ReasonV4::ConfigurationMismatch:
      return "configuration_mismatch";
    case ReasonV4::NumericalNotWithinBound:
      return "numerical_not_within_bound";
    case ReasonV4::QualificationMissing:
      return "qualification_missing";
    case ReasonV4::LiveCoverageMissing:
      return "live_coverage_missing";
    case ReasonV4::LiveCoverageNotAdmissible:
      return "live_coverage_not_admissible";
    case ReasonV4::ForecastNotAcknowledged:
      return "forecast_not_acknowledged";
    case ReasonV4::PrivateConservativePolicy:
      return "private_conservative_policy";
    case ReasonV4::CustomerRequestedNoBenefitForecast:
      return "customer_requested_no_benefit_forecast";
  }
  return {};
}
std::expected<ReasonV4, Error> reason_from_label(
    std::string_view text) noexcept {
  for (const auto value : m2f2::detail::Enum<ReasonV4>::values)
    if (text == label(value)) return value;
  return std::unexpected(Error::InvalidArtifact);
}
template <ReasonScalarEnum T>
std::expected<T, Error> decode_reason_scalar(std::string_view bytes) {
  return m2f2::detail::decode<T>(bytes, run::max_intent_bytes);
}
template <ReasonScalarEnum T>
std::expected<std::string, Error> serialize_value(T value) {
  return m2f2::detail::serialize(value);
}
template std::expected<ReasonV4, Error> decode_reason_scalar<ReasonV4>(
    std::string_view);
template std::expected<std::string, Error> serialize_value<ReasonV4>(ReasonV4);
}  // namespace akavion::protocol::run_v4
