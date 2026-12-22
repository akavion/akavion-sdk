#include "akavion/protocol/execution_readers.h"

#include "execution_readers_json.h"
namespace akavion::protocol::execution {
namespace d = detail;
namespace {
constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
}
std::string_view label(Fallback value) noexcept {
  switch (value) {
    case Fallback::None:
      return "none";
    case Fallback::AcknowledgedStaticRefusal:
      return "acknowledged_static_refusal";
  }
  return {};
}
std::string_view label(ManifestV1Schema value) noexcept {
  switch (value) {
    case ManifestV1Schema::V1:
      return "akavion.local-training-manifest.v1";
  }
  return {};
}
std::string_view label(ManifestV3Schema value) noexcept {
  switch (value) {
    case ManifestV3Schema::V3:
      return "akavion.local-training-manifest.v3";
  }
  return {};
}
std::string_view label(LocalProfileSchema value) noexcept {
  switch (value) {
    case LocalProfileSchema::V2:
      return "akavion.profile-local.v2";
  }
  return {};
}
template <HistoricalVocabulary T>
std::expected<T, Error> historical_from_label(std::string_view text) {
  for (const auto value : d::Enum<T>::values)
    if (text == label(value)) return value;
  return invalid;
}
template <HistoricalScalar T>
std::expected<T, Error> decode_historical_scalar(std::string_view bytes) {
  return d::decode<T>(bytes, max_dto_bytes, false);
}
template <HistoricalScalar T>
std::expected<std::string, Error> serialize_value(T value) {
  return d::serialize(value);
}
#define AKAVION_HISTORICAL_VOCABULARY(T) \
  template std::expected<T, Error> historical_from_label<T>(std::string_view);
AKAVION_HISTORICAL_VOCABULARY(ManifestV1Schema)
AKAVION_HISTORICAL_VOCABULARY(ManifestV3Schema)
AKAVION_HISTORICAL_VOCABULARY(LocalProfileSchema)
#undef AKAVION_HISTORICAL_VOCABULARY
#define AKAVION_HISTORICAL_SCALAR(T)                            \
  template std::expected<T, Error> decode_historical_scalar<T>( \
      std::string_view);                                        \
  template std::expected<std::string, Error> serialize_value<T>(T);
AKAVION_HISTORICAL_SCALAR(Fallback)
AKAVION_HISTORICAL_SCALAR(ManifestV1Schema)
AKAVION_HISTORICAL_SCALAR(ManifestV3Schema)
AKAVION_HISTORICAL_SCALAR(LocalProfileSchema)
#undef AKAVION_HISTORICAL_SCALAR
std::expected<assessment::run::Strategy, Error> run_strategy_from_label(
    std::string_view text) {
  for (const auto value : d::Enum<assessment::run::Strategy>::values)
    if (text == assessment::run::label(value)) return value;
  return invalid;
}
std::expected<assessment::run::Strategy, Error> decode_run_strategy(
    std::string_view bytes) {
  return d::decode<assessment::run::Strategy>(bytes, max_dto_bytes, false);
}
std::expected<HistoricalManifestV1, Error> decode_historical_v1(
    std::string_view bytes) {
  return d::decode<HistoricalManifestV1>(bytes, max_dto_bytes, false);
}
std::expected<ExecutionManifest, Error> decode_manifest_v2(
    std::string_view bytes) {
  return d::decode<ExecutionManifest>(bytes, max_dto_bytes, false);
}
std::expected<ProductiveProfileBinding, Error> decode_profile_local_v2(
    std::string_view bytes) {
  return d::decode<ProductiveProfileBinding>(bytes, max_dto_bytes, false);
}
std::expected<ExecutionManifestV3, Error> decode_manifest_v3(
    std::string_view bytes) {
  return d::decode<ExecutionManifestV3>(bytes, max_dto_bytes, false);
}
std::expected<std::string, Error> serialize_value(
    const HistoricalManifestV1& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> serialize_value(
    const ExecutionManifest& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> serialize_value(
    const ProductiveProfileBinding& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> serialize_value(
    const ExecutionManifestV3& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> serialize_value(
    const LocalTrainingManifest& value) {
  if (value.view().valueless_by_exception()) return invalid;
  return std::visit([](const auto& item) { return serialize_value(item); },
                    value.view());
}
std::expected<ExecutionManifest, Error> ExecutionManifest::parse(
    std::string_view bytes) {
  auto value = d::decode<ExecutionManifest>(bytes, max_manifest_bytes, true);
  if (!value || value->schema != "akavion.local-training-manifest.v2")
    return invalid;
  return value;
}
std::expected<ProductiveProfileBinding, Error> ProductiveProfileBinding::parse(
    std::string_view bytes) {
  auto value =
      d::decode<ProductiveProfileBinding>(bytes, max_manifest_bytes, true);
  if (!value || value->runtime_version != profile::Runtime::V070 ||
      !d::hex(value->profile_id, 32) || !d::hex(value->candidate_sha256, 64) ||
      !d::hex(value->entrypoint_sha256, 64) ||
      !d::valid_native_binding_v070(value->native))
    return invalid;
  return value;
}
std::expected<void, Error> ExecutionManifestV3::validate() const {
  if (!d::serialize(*this) || !d::hex(request_sha256, 64) ||
      !d::hex(response_sha256, 64) || !d::hex(profile_sha256, 64) ||
      !d::hex(entrypoint_sha256, 64) || !d::valid_native_binding_v070(native) ||
      horizon_steps == 0 || activation_upper_us == 0 ||
      activation_upper_us > 86400000000ULL || activation_start_uptime_us == 0 ||
      admitted_at == 0 || admitted_at > 4102444800ULL)
    return invalid;
  return {};
}
std::expected<ExecutionManifestV3, Error> ExecutionManifestV3::parse(
    std::string_view bytes) {
  auto value = d::decode<ExecutionManifestV3>(bytes, max_manifest_bytes, true);
  if (!value || !value->validate()) return invalid;
  return value;
}
std::expected<LocalTrainingManifest, Error> LocalTrainingManifest::parse(
    std::string_view bytes) {
  // Check once before any branch copies/decodes. Preserve actual trial order.
  if (bytes.empty() || bytes.size() > max_manifest_bytes) return invalid;
  if (auto value = ExecutionManifestV4::parse(bytes))
    return LocalTrainingManifest{std::move(*value)};
  if (auto value = ExecutionManifestV3::parse(bytes))
    return LocalTrainingManifest{std::move(*value)};
  if (auto value = ExecutionManifest::parse(bytes))
    return LocalTrainingManifest{std::move(*value)};
  auto historical =
      d::decode<HistoricalManifestV1>(bytes, max_manifest_bytes, true);
  if (!historical) return std::unexpected(historical.error());
  return LocalTrainingManifest{std::move(*historical)};
}
}  // namespace akavion::protocol::execution
