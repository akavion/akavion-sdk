#pragma once
#include "akavion/protocol/assessment_response.h"
namespace akavion::protocol::assessment_check_detail {
// Internal typed short circuit; never crosses a public checker boundary.
struct Failure {
  Error error;
};
inline void require(bool fact, Error error = Error::BindingMismatch) {
  if (!fact) throw Failure{error};
}
template <class T>
T checked(std::expected<T, Error> result) {
  if (!result) throw Failure{result.error()};
  return std::move(*result);
}
template <class T, class U>
bool is(const U& v) {
  return std::holds_alternative<T>(v.value);
}
inline bool packing(assessment::ProfileContradiction c) {
  using assessment::ProfileContradiction;
  return c == ProfileContradiction::PackingLoss ||
         c == ProfileContradiction::PackingCorrectionLevel ||
         c == ProfileContradiction::PackingAccumulation ||
         c == ProfileContradiction::PackingDevices;
}
[[nodiscard]] std::optional<assessment::NumericalMismatch> numerical_mismatch(
    const assessment::Policy&, const qualification::Numerics&);
}  // namespace akavion::protocol::assessment_check_detail

namespace akavion::protocol::assessment::measurement {
[[nodiscard]] std::expected<void, Error> check(
    const Envelope&, const Measurement&,
    std::span<const qualification::Summary>, bool refused);
}
