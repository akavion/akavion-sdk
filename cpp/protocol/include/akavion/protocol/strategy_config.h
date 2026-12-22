#pragma once
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "akavion/protocol/assessment_policy.h"
#include "akavion/protocol/legacy_request.h"
namespace akavion::protocol::assessment::run {
enum class Strategy : std::uint8_t { Baseline, RescoreFusion };
[[nodiscard]] std::string_view label(Strategy value) noexcept;
enum class Semantics : std::uint8_t { BaselineOrAlignedRescore };
[[nodiscard]] std::string_view label(Semantics value) noexcept;
}  // namespace akavion::protocol::assessment::run
namespace akavion::protocol::run_v4 {
class RequestV4;
}
namespace akavion::protocol::strategy {
// Root Rust Framework has the same two labels as the existing legacy enum.
using Framework = legacy::Framework;
inline constexpr std::size_t max_config_bytes = 4096;
enum class ConfigSchema : std::uint8_t { V2 };
[[nodiscard]] std::string_view label(ConfigSchema value) noexcept;
enum class EvidenceKind : std::uint8_t {
  Qualification,
  LivePrefix,
  CampaignCosts
};
[[nodiscard]] std::string_view label(EvidenceKind value) noexcept;
enum class ConfigSchemaV3 : std::uint8_t { V3 };
[[nodiscard]] std::string_view label(ConfigSchemaV3 value) noexcept;
enum class ConfigSchemaV4 : std::uint8_t { V4 };
[[nodiscard]] std::string_view label(ConfigSchemaV4 value) noexcept;
enum class Composition : std::uint8_t { Baseline, ComposedExact };
[[nodiscard]] std::string_view label(Composition value) noexcept;
enum class MethodV3 : std::uint8_t { RescoreFusion, ZeroAdvantageRowPacking };
[[nodiscard]] std::string_view label(MethodV3 value) noexcept;
enum class EvidenceKindV3 : std::uint8_t { Qualification, LiveCoverage };
[[nodiscard]] std::string_view label(EvidenceKindV3 value) noexcept;
enum class SemanticsV3 : std::uint8_t {
  DirectComposedExact,
  BaselineCustomerMethod,
  ComposedExact
};
[[nodiscard]] std::string_view label(SemanticsV3 value) noexcept;
// Unlike Rust's closed enum receiver, C++ can forge an enum. Reject it.
[[nodiscard]] std::expected<SemanticsV3, Error> semantics(Composition value);
// Owned mutable DTOs. Construction and value serialization do not validate.
struct Capabilities {
  bool dense_model{};
  bool single_process{};
  bool vllm{};
  std::uint8_t gpu_count{};
  std::uint16_t memory_gib_per_gpu{};
  bool operator==(const Capabilities&) const = default;
};
struct StrategyConfigV2 {
  ConfigSchema schema{};
  Framework framework{};
  assessment::run::Strategy strategy{};
  assessment::Policy policy{};
  assessment::run::Semantics semantics{};
  std::vector<EvidenceKind> required_evidence{};
  Capabilities capabilities{};
  bool operator==(const StrategyConfigV2&) const = default;
  [[nodiscard]] static std::expected<StrategyConfigV2, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<void, Error> validate() const;
  [[nodiscard]] std::expected<std::string, Error> canonical_bytes() const;
};
struct StrategyConfigV3 {
  ConfigSchemaV3 schema{};
  Framework framework{};
  Composition composition{};
  bool no_benefit_forecast_acknowledged{};
  std::vector<MethodV3> methods{};
  assessment::Policy policy{};
  SemanticsV3 semantics{};
  std::vector<EvidenceKindV3> required_evidence{};
  Capabilities capabilities{};
  bool operator==(const StrategyConfigV3&) const = default;
  [[nodiscard]] static std::expected<StrategyConfigV3, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<void, Error> validate() const;
  [[nodiscard]] std::expected<std::string, Error> canonical_bytes() const;
  [[nodiscard]] std::expected<std::string, Error> sha256() const;
  // Supplied config is trusted registry data by caller contract; this method
  // checks correspondence only, without authenticating registry custody.
  // Native hash failure refuses InvalidArtifact; other allocations may throw.
  [[nodiscard]] std::expected<void, Error> check_request(
      const run_v4::RequestV4& request) const;
};
struct OptimizationsV4 {
  bool rescore_fusion{};
  bool zero_advantage_row_packing{};
  bool witness_elision{};
  bool fast_weight_sync{};
  bool operator==(const OptimizationsV4&) const = default;
};
struct StrategyConfigV4 {
  ConfigSchemaV4 schema{};
  OptimizationsV4 optimizations{};
  bool operator==(const StrategyConfigV4&) const = default;
  [[nodiscard]] static std::expected<StrategyConfigV4, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<void, Error> validate() const;
  [[nodiscard]] std::expected<std::string, Error> canonical_bytes() const;
  [[nodiscard]] std::expected<std::string, Error> sha256() const;
};
using StrategyConfig = std::variant<StrategyConfigV2, StrategyConfigV3>;
// Tries validated V3, then V2; retains version. There is no generic union
// decoder.
[[nodiscard]] std::expected<StrategyConfig, Error> parse_any(
    std::string_view bytes);
// Bounded 4096-byte object/scalar derived-serde subset; no semantic validation.
// Sequence values remain arbitrary-length and may contain duplicates within
// the byte cap. Only known record positions exclude positional array forms.
[[nodiscard]] std::expected<Capabilities, Error> decode_capabilities(
    std::string_view bytes);
[[nodiscard]] std::expected<StrategyConfigV2, Error> decode_config_v2(
    std::string_view bytes);
[[nodiscard]] std::expected<StrategyConfigV3, Error> decode_config_v3(
    std::string_view bytes);
[[nodiscard]] std::expected<StrategyConfigV4, Error> decode_config_v4(
    std::string_view bytes);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const Capabilities& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const StrategyConfigV2& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const StrategyConfigV3& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const StrategyConfigV4& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const StrategyConfig& value);
template <typename T>
concept ConfigScalarEnum =
    std::same_as<T, ConfigSchema> || std::same_as<T, EvidenceKind> ||
    std::same_as<T, ConfigSchemaV3> || std::same_as<T, ConfigSchemaV4> ||
    std::same_as<T, Composition> || std::same_as<T, MethodV3> ||
    std::same_as<T, EvidenceKindV3> || std::same_as<T, SemanticsV3> ||
    std::same_as<T, assessment::run::Strategy> ||
    std::same_as<T, assessment::run::Semantics>;
template <ConfigScalarEnum T>
[[nodiscard]] std::expected<T, Error> decode_config_scalar(
    std::string_view bytes);
template <ConfigScalarEnum T>
[[nodiscard]] std::expected<std::string, Error> serialize_value(T value);
#define AKAVION_CONFIG_SCALAR(T)                                   \
  extern template std::expected<T, Error> decode_config_scalar<T>( \
      std::string_view);                                           \
  extern template std::expected<std::string, Error> serialize_value<T>(T);
AKAVION_CONFIG_SCALAR(ConfigSchema)
AKAVION_CONFIG_SCALAR(EvidenceKind)
AKAVION_CONFIG_SCALAR(ConfigSchemaV3)
AKAVION_CONFIG_SCALAR(ConfigSchemaV4)
AKAVION_CONFIG_SCALAR(Composition)
AKAVION_CONFIG_SCALAR(MethodV3)
AKAVION_CONFIG_SCALAR(EvidenceKindV3)
AKAVION_CONFIG_SCALAR(SemanticsV3)
AKAVION_CONFIG_SCALAR(assessment::run::Strategy)
AKAVION_CONFIG_SCALAR(assessment::run::Semantics)
#undef AKAVION_CONFIG_SCALAR
}  // namespace akavion::protocol::strategy
