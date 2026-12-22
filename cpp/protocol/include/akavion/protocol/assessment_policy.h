#pragma once
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>

#include "akavion/protocol/uuid.h"
namespace akavion::protocol::assessment {
inline constexpr std::size_t max_policy_file_bytes = 2048;
// Owned mutable DTOs carry customer terms, not numerical evidence or authority.
// All nullable members are required on input. Forged enums fail closed.
enum class PolicySchema : std::uint8_t { V1 };
[[nodiscard]] std::string_view label(PolicySchema value) noexcept;
enum class PolicyScope : std::uint8_t { RestrictedPermissionsAndNumericsOnly };
[[nodiscard]] std::string_view label(PolicyScope value) noexcept;
enum class Permission : std::uint8_t { NotPermitted, Permitted };
[[nodiscard]] std::string_view label(Permission value) noexcept;
enum class ExperimentalAck : std::uint8_t {
  NotAcknowledged,
  ProbeSampledNotProvedAcknowledged
};
[[nodiscard]] std::string_view label(ExperimentalAck value) noexcept;
struct AcceptedNumerics {
  Permission bitwise{};
  Permission deterministic_replay{};
  Permission native_floor{};
  std::optional<std::uint64_t> max_floor_factor_milli{};
  std::optional<std::uint64_t> max_allowance_ppb{};
  bool operator==(const AcceptedNumerics&) const = default;
};
struct Policy {
  PolicySchema schema{};
  PolicyScope scope{};
  Permission rescore_fusion{};
  Permission row_packing{};
  Permission composed{};
  ExperimentalAck experimental{};
  AcceptedNumerics numerics{};
  std::uint64_t min_timing_pairs{};
  std::uint64_t min_worst_pair_saving_ppm{};
  std::uint64_t max_evidence_age_seconds{};
  bool operator==(const Policy&) const = default;
  [[nodiscard]] static std::expected<Policy, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<void, Error> validate() const;
  [[nodiscard]] std::expected<void, Error> validate_composed_v3() const;
  [[nodiscard]] std::expected<std::string, Error> canonical_bytes() const;
};
// Bounded object/scalar derived-serde subset, without semantic validation.
// Positional record forms and input above 2048 bytes are outside this subset.
[[nodiscard]] std::expected<Policy, Error> decode_policy(
    std::string_view bytes);
[[nodiscard]] std::expected<AcceptedNumerics, Error> decode_numerics(
    std::string_view bytes);
// Compact declared-order writers do not validate, cap output or append LF.
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const Policy& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const AcceptedNumerics& value);
template <typename T>
concept PolicyScalarEnum =
    std::same_as<T, PolicySchema> || std::same_as<T, PolicyScope> ||
    std::same_as<T, Permission> || std::same_as<T, ExperimentalAck>;
template <PolicyScalarEnum T>
[[nodiscard]] std::expected<T, Error> decode_scalar(std::string_view bytes);
template <PolicyScalarEnum T>
[[nodiscard]] std::expected<std::string, Error> serialize_value(T value);
#define AKAVION_POLICY_SCALAR(T)                                              \
  extern template std::expected<T, Error> decode_scalar<T>(std::string_view); \
  extern template std::expected<std::string, Error> serialize_value<T>(T);
AKAVION_POLICY_SCALAR(PolicySchema)
AKAVION_POLICY_SCALAR(PolicyScope)
AKAVION_POLICY_SCALAR(Permission)
AKAVION_POLICY_SCALAR(ExperimentalAck)
#undef AKAVION_POLICY_SCALAR
}  // namespace akavion::protocol::assessment
