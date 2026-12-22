#include "akavion/protocol/strategy_config.h"

#include <algorithm>
#include <array>
#include <span>

#include "akavion/protocol/crypto.h"
#include "strategy_config_json.h"
#include "strategy_policy.h"

namespace akavion::protocol::assessment::run {
std::string_view label(Strategy value) noexcept {
  switch (value) {
    case Strategy::Baseline:
      return "baseline";
    case Strategy::RescoreFusion:
      return "rescore_fusion";
  }
  return {};
}
std::string_view label(Semantics value) noexcept {
  switch (value) {
    case Semantics::BaselineOrAlignedRescore:
      return "baseline_customer_method_or_aligned_detached_rescore_at_update_"
             "forward_e_over_reals_n_prefix_only";
  }
  return {};
}
}  // namespace akavion::protocol::assessment::run
namespace akavion::protocol::strategy {
std::string_view label(ConfigSchema value) noexcept {
  switch (value) {
    case ConfigSchema::V2:
      return "akavion.strategy-config.v2";
  }
  return {};
}
std::string_view label(EvidenceKind value) noexcept {
  switch (value) {
    case EvidenceKind::Qualification:
      return "qualification";
    case EvidenceKind::LivePrefix:
      return "live_prefix";
    case EvidenceKind::CampaignCosts:
      return "campaign_costs";
  }
  return {};
}
std::string_view label(ConfigSchemaV3 value) noexcept {
  switch (value) {
    case ConfigSchemaV3::V3:
      return "akavion.strategy-config.v3";
  }
  return {};
}
std::string_view label(ConfigSchemaV4 value) noexcept {
  switch (value) {
    case ConfigSchemaV4::V4:
      return "akavion.strategy-config.v4";
  }
  return {};
}
std::string_view label(Composition value) noexcept {
  switch (value) {
    case Composition::Baseline:
      return "baseline";
    case Composition::ComposedExact:
      return "composed_exact";
  }
  return {};
}
std::string_view label(MethodV3 value) noexcept {
  switch (value) {
    case MethodV3::RescoreFusion:
      return "rescore_fusion";
    case MethodV3::ZeroAdvantageRowPacking:
      return "zero_advantage_row_packing";
  }
  return {};
}
std::string_view label(EvidenceKindV3 value) noexcept {
  switch (value) {
    case EvidenceKindV3::Qualification:
      return "qualification";
    case EvidenceKindV3::LiveCoverage:
      return "live_coverage";
  }
  return {};
}
std::string_view label(SemanticsV3 value) noexcept {
  switch (value) {
    case SemanticsV3::DirectComposedExact:
      return "composed_exact_e_over_reals_configuration_guarded_no_numerical_"
             "qualification";
    case SemanticsV3::BaselineCustomerMethod:
      return "baseline_customer_method";
    case SemanticsV3::ComposedExact:
      return "composed_exact_aligned_detached_rescore_plus_zero_advantage_row_"
             "packing_e_over_reals_n_bounded_probe_sampled";
  }
  return {};
}
}  // namespace akavion::protocol::strategy
namespace akavion::protocol::strategy {
namespace d = m2e2::detail;
namespace {
bool gpu_geometry(const Capabilities& c) {
  return c.gpu_count >= 1 && c.gpu_count <= 64 && c.memory_gib_per_gpu >= 1 &&
         c.memory_gib_per_gpu <= 1024;
}
bool cpu_baseline(const Capabilities& c) {
  return !c.vllm && c.gpu_count == 0 && c.memory_gib_per_gpu == 0;
}
}  // namespace
std::expected<SemanticsV3, Error> semantics(Composition value) {
  switch (value) {
    case Composition::Baseline:
      return SemanticsV3::BaselineCustomerMethod;
    case Composition::ComposedExact:
      return SemanticsV3::ComposedExact;
  }
  return d::invalid;
}
std::expected<StrategyConfigV2, Error> StrategyConfigV2::parse(
    std::string_view bytes) {
  auto config = decode_config_v2(bytes);
  if (!config || !config->validate()) return d::invalid;
  return config;
}
std::expected<void, Error> StrategyConfigV2::validate() const {
  if (!d::enums_valid(*this)) return d::invalid;
  const bool fusion = strategy == assessment::run::Strategy::RescoreFusion;
  static constexpr std::array kFusionEvidence{EvidenceKind::Qualification,
                                              EvidenceKind::LivePrefix,
                                              EvidenceKind::CampaignCosts};
  const bool evidence_matches =
      fusion ? std::ranges::equal(required_evidence, kFusionEvidence)
             : required_evidence.empty();
  if (framework != Framework::TrlGrpo ||
      !((!fusion && cpu_baseline(capabilities)) ||
        gpu_geometry(capabilities)) ||
      !evidence_matches ||
      (policy.rescore_fusion == assessment::Permission::Permitted) != fusion)
    return d::invalid;
  // Rust intentionally has no strategy-versus-semantics comparison in V2.
  return d::validate_pilot(policy);
}
std::expected<std::string, Error> StrategyConfigV2::canonical_bytes() const {
  if (!validate()) return d::invalid;
  auto out = serialize_value(*this);
  if (!out || out->size() > max_config_bytes) return d::invalid;
  return out;
}
std::expected<StrategyConfigV3, Error> StrategyConfigV3::parse(
    std::string_view bytes) {
  auto config = decode_config_v3(bytes);
  if (!config || !config->validate()) return d::invalid;
  return config;
}
std::expected<void, Error> StrategyConfigV3::validate() const {
  if (!d::enums_valid(*this) ||
      !d::validate_composition_policy(composition, policy))
    return d::invalid;
  const bool composed = composition == Composition::ComposedExact;
  static constexpr std::array kComposedMethods{
      MethodV3::RescoreFusion, MethodV3::ZeroAdvantageRowPacking};
  static constexpr std::array kComposedEvidence{EvidenceKindV3::Qualification,
                                                EvidenceKindV3::LiveCoverage};
  const bool methods_match = composed
                                 ? std::ranges::equal(methods, kComposedMethods)
                                 : methods.empty();
  const bool evidence_matches =
      required_evidence.empty() ||
      (composed && std::ranges::equal(required_evidence, kComposedEvidence));
  const auto mapped = strategy::semantics(composition);
  const auto& c = capabilities;
  if (framework != Framework::TrlGrpo ||
      no_benefit_forecast_acknowledged != composed || !methods_match ||
      !evidence_matches || !mapped || semantics != *mapped ||
      !((!composed && cpu_baseline(c)) || gpu_geometry(c)) ||
      (composed &&
       (!c.dense_model || !c.single_process || !c.vllm || c.gpu_count != 1)))
    return d::invalid;
  return {};
}
std::expected<std::string, Error> StrategyConfigV3::canonical_bytes() const {
  if (!validate()) return d::invalid;
  auto out = serialize_value(*this);
  if (!out || out->size() > max_config_bytes) return d::invalid;
  return out;
}
std::expected<std::string, Error> StrategyConfigV3::sha256() const {
  const auto bytes = canonical_bytes();
  if (!bytes) return d::invalid;
  const auto digest = crypto::sha256(std::span<const std::uint8_t>{
      reinterpret_cast<const std::uint8_t*>(bytes->data()), bytes->size()});
  if (!digest) return d::invalid;
  const auto hex = crypto::lower_hex(*digest);
  if (!hex) return d::invalid;
  return *hex;
}
std::expected<StrategyConfigV4, Error> StrategyConfigV4::parse(
    std::string_view bytes) {
  auto config = decode_config_v4(bytes);
  if (!config || !config->validate()) return d::invalid;
  return config;
}
std::expected<void, Error> StrategyConfigV4::validate() const {
  if (!d::enums_valid(*this)) return d::invalid;
  return {};
}
std::expected<std::string, Error> StrategyConfigV4::canonical_bytes() const {
  if (!validate()) return d::invalid;
  auto out = serialize_value(*this);
  if (!out || out->size() > max_config_bytes) return d::invalid;
  return out;
}
std::expected<std::string, Error> StrategyConfigV4::sha256() const {
  const auto bytes = canonical_bytes();
  if (!bytes) return d::invalid;
  const auto digest = crypto::sha256(std::span<const std::uint8_t>{
      reinterpret_cast<const std::uint8_t*>(bytes->data()), bytes->size()});
  if (!digest) return d::invalid;
  const auto hex = crypto::lower_hex(*digest);
  if (!hex) return d::invalid;
  return *hex;
}
std::expected<StrategyConfig, Error> parse_any(std::string_view bytes) {
  if (auto v3 = StrategyConfigV3::parse(bytes))
    return StrategyConfig{std::move(*v3)};
  if (auto v2 = StrategyConfigV2::parse(bytes))
    return StrategyConfig{std::move(*v2)};
  return d::invalid;
}
std::expected<Capabilities, Error> decode_capabilities(std::string_view bytes) {
  return d::decode<Capabilities>(bytes, max_config_bytes);
}
std::expected<StrategyConfigV2, Error> decode_config_v2(
    std::string_view bytes) {
  return d::decode<StrategyConfigV2>(bytes, max_config_bytes);
}
std::expected<StrategyConfigV3, Error> decode_config_v3(
    std::string_view bytes) {
  return d::decode<StrategyConfigV3>(bytes, max_config_bytes);
}
std::expected<StrategyConfigV4, Error> decode_config_v4(
    std::string_view bytes) {
  return d::decode<StrategyConfigV4>(bytes, max_config_bytes);
}
std::expected<std::string, Error> serialize_value(const Capabilities& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> serialize_value(
    const StrategyConfigV2& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> serialize_value(
    const StrategyConfigV3& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> serialize_value(
    const StrategyConfigV4& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> serialize_value(const StrategyConfig& value) {
  return std::visit([](const auto& config) { return serialize_value(config); },
                    value);
}
template <ConfigScalarEnum T>
std::expected<T, Error> decode_config_scalar(std::string_view bytes) {
  return d::decode<T>(bytes, max_config_bytes);
}
template <ConfigScalarEnum T>
std::expected<std::string, Error> serialize_value(T value) {
  return d::serialize(value);
}
#define AKAVION_CONFIG_SCALAR(T)                                              \
  template std::expected<T, Error> decode_config_scalar<T>(std::string_view); \
  template std::expected<std::string, Error> serialize_value<T>(T);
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

namespace akavion::protocol::m2e2::detail {
std::expected<void, Error> validate_composition_policy(
    strategy::Composition composition, const assessment::Policy& policy) {
  if (strategy::label(composition).empty()) return invalid;
  if (composition == strategy::Composition::ComposedExact)
    return policy.validate_composed_v3();
  if (!validate_pilot(policy) ||
      policy.rescore_fusion != assessment::Permission::NotPermitted)
    return invalid;
  return {};
}
}  // namespace akavion::protocol::m2e2::detail
