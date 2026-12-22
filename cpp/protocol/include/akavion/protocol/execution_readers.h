// Versioned inspection confers no execution authority.
#pragma once
#include <utility>
#include <variant>

#include "akavion/protocol/execution.h"
#include "akavion/protocol/historical_run.h"
#include "akavion/protocol/strategy_config.h"

namespace akavion::protocol::execution {
enum class Fallback : std::uint8_t { None, AcknowledgedStaticRefusal };
enum class ManifestV1Schema : std::uint8_t { V1 };
enum class ManifestV3Schema : std::uint8_t { V3 };
enum class LocalProfileSchema : std::uint8_t { V2 };
// Fallback label is a native wire helper, not a Rust vocabulary method.
[[nodiscard]] std::string_view label(Fallback value) noexcept;
[[nodiscard]] std::string_view label(ManifestV1Schema value) noexcept;
[[nodiscard]] std::string_view label(ManifestV3Schema value) noexcept;
[[nodiscard]] std::string_view label(LocalProfileSchema value) noexcept;

template <typename T>
concept HistoricalVocabulary =
    std::same_as<T, ManifestV1Schema> || std::same_as<T, ManifestV3Schema> ||
    std::same_as<T, LocalProfileSchema>;
template <typename T>
concept HistoricalScalar = HistoricalVocabulary<T> || std::same_as<T, Fallback>;
template <HistoricalVocabulary T>
[[nodiscard]] std::expected<T, Error> historical_from_label(
    std::string_view text);
template <HistoricalScalar T>
// Raw scalar helpers accept enum strings only, up to 65,537 input bytes.
[[nodiscard]] std::expected<T, Error> decode_historical_scalar(
    std::string_view bytes);
template <HistoricalScalar T>
[[nodiscard]] std::expected<std::string, Error> serialize_value(T value);
// Existing native enum exactly corresponds to R assessment::run::Strategy.
// This supplies its missing native TryFrom<String> equivalent without defining
// another Strategy or conflating it with Composition / legacy Framework.
[[nodiscard]] std::expected<assessment::run::Strategy, Error>
run_strategy_from_label(std::string_view text);
[[nodiscard]] std::expected<assessment::run::Strategy, Error>
decode_run_strategy(std::string_view bytes);

struct HistoricalManifestV1 {
  ManifestV1Schema schema{ManifestV1Schema::V1};
  assessment::run::Strategy strategy{assessment::run::Strategy::Baseline};
  std::string profile_sha256;
  std::string factory_sha256;
  std::uint64_t activation_upper_us{};
  std::uint64_t activation_start_uptime_us{};
  std::uint64_t horizon_steps{};
  bool operator==(const HistoricalManifestV1&) const = default;
  // No inherent parser/validator in Rust; none added here.
};
struct ExecutionManifest {
  std::string schema;  // Rust String; deliberately no V2 schema enum.
  assessment::run::Strategy strategy{assessment::run::Strategy::Baseline};
  std::string profile_sha256;
  std::string factory_sha256;
  std::uint64_t activation_upper_us{};
  std::uint64_t activation_start_uptime_us{};
  std::uint64_t horizon_steps{};
  std::uint64_t admitted_at{};
  std::string request_sha256;
  std::string response_sha256;
  std::uint8_t attempt{};
  Fallback fallback{Fallback::None};
  NativeBinding native;
  // Rust has Clone, Serialize, Deserialize; no PartialEq/Eq.
  [[nodiscard]] static std::expected<ExecutionManifest, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<::akavion::protocol::run::CheckedRunPlan, Error>
  check(std::string_view request, std::string_view response,
        std::string_view local_profile, std::string_view candidate) const;
};
struct ProductiveProfileBinding {
  LocalProfileSchema schema{LocalProfileSchema::V2};
  LocalProfileStatus status{LocalProfileStatus::Complete};
  profile::Runtime runtime_version{profile::Runtime::V070};
  std::string profile_id;
  std::string candidate_sha256;
  std::string entrypoint_sha256;
  NativeBinding native;
  bool operator==(const ProductiveProfileBinding&) const = default;
  [[nodiscard]] static std::expected<ProductiveProfileBinding, Error> parse(
      std::string_view bytes);
};
struct ExecutionManifestV3 {
  ManifestV3Schema schema{ManifestV3Schema::V3};
  Launch launch{Launch::InProcess};
  assessment::run::Strategy strategy{assessment::run::Strategy::Baseline};
  std::string profile_sha256;
  std::string entrypoint_sha256;
  std::uint64_t activation_upper_us{};
  std::uint64_t activation_start_uptime_us{};
  std::uint64_t horizon_steps{};
  std::uint64_t admitted_at{};
  std::string request_sha256;
  std::string response_sha256;
  NativeBinding native;
  bool operator==(const ExecutionManifestV3&) const = default;
  [[nodiscard]] static std::expected<ExecutionManifestV3, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<::akavion::protocol::run::CheckedRunPlan, Error>
  check(InProcessBindings input) const;
  [[nodiscard]] std::expected<::akavion::protocol::run::CheckedRunPlan, Error>
  check_fresh(InProcessBindings input, std::uint64_t now) const;

 private:
  [[nodiscard]] std::expected<void, Error> validate() const;
};
// Untrusted owning union. Declaration order matches Rust; parsing tries the
// versions in reverse order. No Deserialize-like raw union helper, Eq or
// default.
class LocalTrainingManifest {
 public:
  using Value = std::variant<HistoricalManifestV1, ExecutionManifest,
                             ExecutionManifestV3, ExecutionManifestV4>;
  explicit LocalTrainingManifest(Value value) : value_(std::move(value)) {}
  LocalTrainingManifest(const LocalTrainingManifest&) = default;
  LocalTrainingManifest& operator=(const LocalTrainingManifest&) = default;
  LocalTrainingManifest(LocalTrainingManifest&&) noexcept = default;
  LocalTrainingManifest& operator=(LocalTrainingManifest&&) noexcept = default;
  // Views borrow this object until assignment/move/destruction; caller must not
  // mutate concurrently. C++ cannot enforce Rust borrow lifetimes.
  [[nodiscard]] const Value& view() const& noexcept { return value_; }
  const Value& view() const&& = delete;
  [[nodiscard]] Value take() && { return std::move(value_); }
  [[nodiscard]] static std::expected<LocalTrainingManifest, Error> parse(
      std::string_view bytes);

 private:
  Value value_;
};
// Raw helpers accept object-form records with string-form enums, up to 65,537
// input bytes. Rust's positional records and Fallback unit maps are
// unsupported. No semantic validation is performed. All fields of these records
// are required (there are no Option fields).
[[nodiscard]] std::expected<HistoricalManifestV1, Error> decode_historical_v1(
    std::string_view bytes);
[[nodiscard]] std::expected<ExecutionManifest, Error> decode_manifest_v2(
    std::string_view bytes);
[[nodiscard]] std::expected<ProductiveProfileBinding, Error>
decode_profile_local_v2(std::string_view bytes);
[[nodiscard]] std::expected<ExecutionManifestV3, Error> decode_manifest_v3(
    std::string_view bytes);
// Compact declaration order, no LF, semantic validation or output cap.
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const HistoricalManifestV1& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const ExecutionManifest& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const ProductiveProfileBinding& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const ExecutionManifestV3& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const LocalTrainingManifest& value);
}  // namespace akavion::protocol::execution
