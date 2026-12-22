#pragma once
#include <concepts>
#include <cstdint>
#include <exception>
#include <expected>
#include <string>
#include <string_view>

#include "akavion/protocol/run_v4_request.h"
namespace akavion::protocol::run_v4 {
// All nine historical/public tokens remain representable. These are reasons,
// not authorization, admission, profitability or evidence claims.
enum class ReasonV4 : std::uint8_t {
  CustomerBaseline,
  ConfigurationMismatch,
  NumericalNotWithinBound,
  QualificationMissing,
  LiveCoverageMissing,
  LiveCoverageNotAdmissible,
  ForecastNotAcknowledged,
  PrivateConservativePolicy,
  CustomerRequestedNoBenefitForecast
};
[[nodiscard]] std::string_view label(ReasonV4 value) noexcept;
// Equivalent to Rust's vocabulary TryFrom<String>, without retaining input.
[[nodiscard]] std::expected<ReasonV4, Error> reason_from_label(
    std::string_view text) noexcept;
// Only ReasonV4 has new scalar serde surface. Reuses the existing narrow codec;
// bounded 16384-byte scalar subset of Rust's unbounded derived Deserialize.
template <typename T>
concept ReasonScalarEnum = std::same_as<T, ReasonV4>;
template <ReasonScalarEnum T>
[[nodiscard]] std::expected<T, Error> decode_reason_scalar(
    std::string_view bytes);
template <ReasonScalarEnum T>
[[nodiscard]] std::expected<std::string, Error> serialize_value(T value);
extern template std::expected<ReasonV4, Error> decode_reason_scalar<ReasonV4>(
    std::string_view);
extern template std::expected<std::string, Error> serialize_value<ReasonV4>(
    ReasonV4);

// Native hash infrastructure failure has no Rust-domain ReasonV4 equivalent.
// Admission boundaries must translate this to InvalidArtifact, never interpret
// it as a reason that permits Baseline fallback. No input or library text
// leaks.
class PrerequisiteEvaluationFailure final : public std::exception {
 public:
  [[nodiscard]] const char* what() const noexcept override {
    return "prerequisite_evaluation_failed";
  }
};

// First public failure, in Rust order. Borrows request only during this call;
// caller must satisfy RequestV4's non-moved-from/lifetime preconditions.
// now is intentionally unused, including zero/u64-max. No new clock or
// qualification gate: optional negative evidence does not itself deny
// execution. Native hash/hex failure throws PrerequisiteEvaluationFailure;
// other library allocations may throw std::bad_alloc.
[[nodiscard]] std::expected<void, ReasonV4> composed_prerequisites(
    const RequestV4& request, std::uint64_t now);
}  // namespace akavion::protocol::run_v4
