#include "historical_json.h"
namespace akavion::protocol {
std::string_view assessment::measurement::label(Scope value) noexcept {
  switch (value) {
    case Scope::OneBundleFixedWorkQualificationOnly:
      return "one_bundle_fixed_work_qualification_only";
  }
  return {};
}
std::string_view assessment::measurement::label(Authority value) noexcept {
  switch (value) {
    case Authority::MeasurementRequestOnlyNotExecutionOrSelection:
      return "measurement_request_only_not_execution_or_selection";
  }
  return {};
}
std::string_view assessment::measurement::label(Bundle value) noexcept {
  switch (value) {
    case Bundle::RescoreFusion:
      return "rescore_fusion";
    case Bundle::RowPacking:
      return "row_packing";
    case Bundle::Composed:
      return "composed";
  }
  return {};
}
std::string_view assessment::measurement::label(NoneReason value) noexcept {
  switch (value) {
    case NoneReason::InputRefused:
      return "input_refused";
    case NoneReason::NoEligibleMeasurement:
      return "no_eligible_measurement";
  }
  return {};
}
std::string_view assessment::label(RequestSchema value) noexcept {
  switch (value) {
    case RequestSchema::V1:
      return "akavion.assessment-request.v1";
    case RequestSchema::V2:
      return "akavion.assessment-request.v2";
    case RequestSchema::V3:
      return "akavion.assessment-request.v3";
  }
  return {};
}
std::string_view run::label(RunSchema value) noexcept {
  switch (value) {
    case RunSchema::V3:
      return "akavion.run-response.v3";
  }
  return {};
}
std::string_view run::label(Reason value) noexcept {
  switch (value) {
    case Reason::CustomerBaseline:
      return "customer_baseline";
    case Reason::NumericalNotBitwise:
      return "numerical_not_bitwise";
    case Reason::LiveBenefitUnmeasured:
      return "live_benefit_unmeasured";
    case Reason::LiveEvidenceNotAdmissible:
      return "live_evidence_not_admissible";
    case Reason::ForecastNotAcknowledged:
      return "forecast_not_acknowledged";
    case Reason::CostScopeIncomplete:
      return "cost_scope_incomplete";
    case Reason::LiveBenefitBelowThreshold:
      return "live_benefit_below_threshold";
    case Reason::HorizonBelowForecastBreakEven:
      return "horizon_below_forecast_break_even";
    case Reason::ConditionalEmpiricalForecast:
      return "conditional_empirical_forecast";
    case Reason::PrivateConservativePolicy:
      return "private_conservative_policy";
  }
  return {};
}
std::string_view run::label(Semantics value) noexcept {
  switch (value) {
    case Semantics::BaselineOrAlignedRescore:
      return "baseline_customer_method_or_aligned_detached_rescore_at_update_"
             "forward_e_over_reals_n_prefix_only";
  }
  return {};
}
}  // namespace akavion::protocol

namespace akavion::protocol::historical {
template <Scalar T>
std::expected<T, Error> from_label(std::string_view text) {
  for (const auto v : historical_detail::enum_values<T>())
    if (text == label(v)) return v;
  return historical_detail::invalid;
}
template <Scalar T>
std::expected<T, Error> decode_scalar(std::string_view bytes) {
  return historical_detail::decode<T>(bytes, 131072);
}
template <Scalar T>
std::expected<std::string, Error> serialize_value(T value) {
  return historical_detail::serialize(value);
}
#define AKAVION_HISTORICAL_SCALAR(T)                                   \
  template std::expected<T, Error> from_label<T>(std::string_view);    \
  template std::expected<T, Error> decode_scalar<T>(std::string_view); \
  template std::expected<std::string, Error> serialize_value<T>(T);
AKAVION_HISTORICAL_SCALAR(assessment::RequestSchema)
AKAVION_HISTORICAL_SCALAR(assessment::measurement::Scope)
AKAVION_HISTORICAL_SCALAR(assessment::measurement::Authority)
AKAVION_HISTORICAL_SCALAR(assessment::measurement::Bundle)
AKAVION_HISTORICAL_SCALAR(assessment::measurement::NoneReason)
AKAVION_HISTORICAL_SCALAR(run::RunSchema)
AKAVION_HISTORICAL_SCALAR(run::Reason)
AKAVION_HISTORICAL_SCALAR(run::Semantics)
#undef AKAVION_HISTORICAL_SCALAR
}  // namespace akavion::protocol::historical
