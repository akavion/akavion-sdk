#pragma once
#include <array>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "akavion/protocol/assessment_policy.h"
#include "akavion/protocol/qualification.h"
namespace akavion::protocol::assessment::measurement {
inline constexpr std::size_t max_envelope_bytes = 1024;
enum class Scope : std::uint8_t { OneBundleFixedWorkQualificationOnly };
[[nodiscard]] std::string_view label(Scope value) noexcept;
enum class Authority : std::uint8_t {
  MeasurementRequestOnlyNotExecutionOrSelection
};
[[nodiscard]] std::string_view label(Authority value) noexcept;
enum class Bundle : std::uint8_t { RescoreFusion, RowPacking, Composed };
[[nodiscard]] std::string_view label(Bundle value) noexcept;
enum class NoneReason : std::uint8_t { InputRefused, NoEligibleMeasurement };
[[nodiscard]] std::string_view label(NoneReason value) noexcept;
[[nodiscard]] qualification::Bundle qualification(Bundle value);
inline constexpr std::array all_bundles{Bundle::RescoreFusion,
                                        Bundle::RowPacking, Bundle::Composed};
struct Envelope {
  Scope scope{};
  Permission rescore_fusion{};
  Permission row_packing{};
  Permission composed{};
  qualification::Numerics numerics{};
  std::uint64_t warmup_steps{};
  std::uint64_t window_steps{};
  std::uint64_t timing_pairs{};
  bool retain_private_replay{};
  bool operator==(const Envelope&) const = default;
  [[nodiscard]] static std::expected<Envelope, Error> parse(std::string_view);
  [[nodiscard]] Permission permission(Bundle) const;
  [[nodiscard]] std::expected<void, Error> validate(const Policy&) const;
  [[nodiscard]] std::expected<void, Error> validate_horizon(
      std::uint64_t) const;
};
struct LocalTerms {
  std::uint64_t max_private_bytes{};
  qualification::FactoryReexecution factory_reexecution{};
  bool operator==(const LocalTerms&) const = default;
};
struct PlannedWork {
  std::uint64_t planned_workers{}, planned_factory_builds{},
      planned_optimizer_steps{};
  bool operator==(const PlannedWork&) const = default;
};
[[nodiscard]] std::expected<qualification::Contract, Error> contract(
    const Envelope&, Bundle, LocalTerms);
[[nodiscard]] std::expected<PlannedWork, Error> planned_work(
    const qualification::Contract&);
[[nodiscard]] std::expected<Envelope, Error> decode_envelope(std::string_view);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const Envelope&);
}  // namespace akavion::protocol::assessment::measurement
