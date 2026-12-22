#include "akavion/protocol/strategy_config.h"
#include "strategy_config_json.h"

namespace akavion::protocol::assessment {
std::string_view label(PolicySchema value) noexcept {
  switch (value) {
    case PolicySchema::V1:
      return "akavion.assessment-policy.v1";
  }
  return {};
}
std::string_view label(PolicyScope value) noexcept {
  switch (value) {
    case PolicyScope::RestrictedPermissionsAndNumericsOnly:
      return "restricted_permissions_and_numerics_only";
  }
  return {};
}
std::string_view label(Permission value) noexcept {
  switch (value) {
    case Permission::NotPermitted:
      return "not_permitted";
    case Permission::Permitted:
      return "permitted";
  }
  return {};
}
std::string_view label(ExperimentalAck value) noexcept {
  switch (value) {
    case ExperimentalAck::NotAcknowledged:
      return "not_acknowledged";
    case ExperimentalAck::ProbeSampledNotProvedAcknowledged:
      return "probe_sampled_not_proved_acknowledged";
  }
  return {};
}
}  // namespace akavion::protocol::assessment
namespace akavion::protocol::assessment {
namespace d = m2e2::detail;
std::expected<Policy, Error> Policy::parse(std::string_view bytes) {
  auto policy = decode_policy(bytes);
  if (!policy || !policy->validate()) return d::invalid;
  return policy;
}
std::expected<void, Error> Policy::validate() const {
  if (!d::enums_valid(*this)) return d::invalid;
  const auto permitted = Permission::Permitted;
  if (composed == permitted &&
      (rescore_fusion != permitted || row_packing != permitted))
    return d::invalid;
  const bool experimental_needed =
      row_packing == permitted || composed == permitted;
  if (experimental_needed !=
      (experimental == ExperimentalAck::ProbeSampledNotProvedAcknowledged))
    return d::invalid;
  const auto& n = numerics;
  const bool non_bitwise =
      n.deterministic_replay == permitted || n.native_floor == permitted;
  if (n.bitwise != permitted && !non_bitwise) return d::invalid;
  if (non_bitwise) {
    if (!n.max_floor_factor_milli || *n.max_floor_factor_milli < 1000 ||
        *n.max_floor_factor_milli > 10000 || !n.max_allowance_ppb ||
        *n.max_allowance_ppb > 100000000)
      return d::invalid;
  } else if (n.max_floor_factor_milli || n.max_allowance_ppb)
    return d::invalid;
  if (min_timing_pairs < 3 || min_timing_pairs > 8 ||
      min_worst_pair_saving_ppm > 1000000 || max_evidence_age_seconds < 1 ||
      max_evidence_age_seconds > 2592000)
    return d::invalid;
  return {};
}
std::expected<void, Error> Policy::validate_composed_v3() const {
  if (!validate()) return d::invalid;
  if (rescore_fusion != Permission::Permitted ||
      row_packing != Permission::Permitted ||
      composed != Permission::Permitted ||
      experimental != ExperimentalAck::ProbeSampledNotProvedAcknowledged ||
      numerics.bitwise != Permission::Permitted ||
      numerics.deterministic_replay != Permission::NotPermitted ||
      numerics.native_floor != Permission::Permitted)
    return d::invalid;
  return {};
}
std::expected<std::string, Error> Policy::canonical_bytes() const {
  if (!validate()) return d::invalid;
  return serialize_value(*this);
}
std::expected<Policy, Error> decode_policy(std::string_view bytes) {
  return d::decode<Policy>(bytes, max_policy_file_bytes);
}
std::expected<AcceptedNumerics, Error> decode_numerics(std::string_view bytes) {
  return d::decode<AcceptedNumerics>(bytes, max_policy_file_bytes);
}
std::expected<std::string, Error> serialize_value(const Policy& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> serialize_value(
    const AcceptedNumerics& value) {
  return d::serialize(value);
}
template <PolicyScalarEnum T>
std::expected<T, Error> decode_scalar(std::string_view bytes) {
  return d::decode<T>(bytes, max_policy_file_bytes);
}
template <PolicyScalarEnum T>
std::expected<std::string, Error> serialize_value(T value) {
  return d::serialize(value);
}
#define AKAVION_POLICY_SCALAR(T)                                       \
  template std::expected<T, Error> decode_scalar<T>(std::string_view); \
  template std::expected<std::string, Error> serialize_value<T>(T);
AKAVION_POLICY_SCALAR(PolicySchema)
AKAVION_POLICY_SCALAR(PolicyScope)
AKAVION_POLICY_SCALAR(Permission)
AKAVION_POLICY_SCALAR(ExperimentalAck)
#undef AKAVION_POLICY_SCALAR
}  // namespace akavion::protocol::assessment
namespace akavion::protocol::m2e2::detail {
std::expected<void, Error> validate_pilot(const assessment::Policy& value) {
  using assessment::Permission;
  if (!value.validate() || value.row_packing != Permission::NotPermitted ||
      value.composed != Permission::NotPermitted ||
      value.numerics.bitwise != Permission::Permitted ||
      value.numerics.deterministic_replay != Permission::NotPermitted ||
      value.numerics.native_floor != Permission::NotPermitted)
    return invalid;
  return {};
}
}  // namespace akavion::protocol::m2e2::detail
