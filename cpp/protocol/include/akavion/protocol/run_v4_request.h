#pragma once
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "akavion/protocol/run_v4_live.h"
#include "akavion/protocol/strategy_config.h"

namespace akavion::protocol::assessment {
// Borrowed only for the duration of create(). No views escape into RequestV4.
struct Identity {
  std::string_view request_id;
  std::uint64_t created_at{};
};
struct Artifacts {
  std::string_view profile;
  std::span<const std::string_view> reports;
  std::span<const std::string_view> timings;
  std::span<const std::string_view> session_exports;
};
}  // namespace akavion::protocol::assessment
namespace akavion::protocol::run {
inline constexpr std::size_t max_intent_bytes = 16384;
enum class Start : std::uint8_t { FreshOnlyNoResume };
enum class CostScope : std::uint8_t { RegisteredCampaign };
[[nodiscard]] std::string_view label(Start value) noexcept;
[[nodiscard]] std::string_view label(CostScope value) noexcept;
// Raw historical leaf. Intrinsic checks and forecast consumers are defined in
// run_intent.h and historical_run.h; raw construction confers no authority.
struct Costs {
  std::string campaign_id;
  CostScope scope{};
  std::string profile_sha256;
  std::string report_sha256;
  std::string live_sha256;
  std::uint64_t opened_at{};
  std::uint64_t closed_at{};
  std::uint64_t enclosing_wall_us{};
  std::uint64_t additional_cost_upper_us{};
  std::uint64_t activation_upper_us{};
  bool complete{};
  bool operator==(const Costs&) const = default;
};
}  // namespace akavion::protocol::run
namespace akavion::protocol::run_v4 {
inline constexpr std::size_t max_request_bytes = 131072;
enum class RequestSchemaV4 : std::uint8_t { V4 };
enum class IntentSchemaV2 : std::uint8_t { V2 };
enum class ForecastModeV4 : std::uint8_t {
  None,
  CustomerRequestedCompositionNoBenefitForecastAcknowledged
};
[[nodiscard]] std::string_view label(RequestSchemaV4 value) noexcept;
[[nodiscard]] std::string_view label(IntentSchemaV2 value) noexcept;
[[nodiscard]] std::string_view label(ForecastModeV4 value) noexcept;
// Mutable raw DTO. Construction/serialization confers no request authority.
struct IntentV2 {
  IntentSchemaV2 schema{};
  run::Start start{};
  ForecastModeV4 forecast{};
  std::optional<LiveV2> live_coverage;
  std::optional<run::Costs> costs;
  bool operator==(const IntentV2&) const = default;
  [[nodiscard]] static std::expected<IntentV2, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<void, Error> validate() const;
};
// Bounded object/scalar serde DTO subset. All nullable fields are required.
// No independent embedded LiveV2 file-size cap, and no semantic validation.
[[nodiscard]] std::expected<IntentV2, Error> decode_intent(
    std::string_view bytes);
[[nodiscard]] std::expected<run::Costs, Error> decode_costs(
    std::string_view bytes);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const IntentV2& value);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const run::Costs& value);
template <typename T>
concept RequestScalarEnum =
    std::same_as<T, RequestSchemaV4> || std::same_as<T, IntentSchemaV2> ||
    std::same_as<T, ForecastModeV4> || std::same_as<T, run::Start> ||
    std::same_as<T, run::CostScope>;
template <RequestScalarEnum T>
[[nodiscard]] std::expected<T, Error> decode_request_scalar(
    std::string_view bytes);
template <RequestScalarEnum T>
[[nodiscard]] std::expected<std::string, Error> serialize_value(T value);
#define AKAVION_REQUEST_SCALAR(T)                                   \
  extern template std::expected<T, Error> decode_request_scalar<T>( \
      std::string_view);                                            \
  extern template std::expected<std::string, Error> serialize_value<T>(T);
AKAVION_REQUEST_SCALAR(RequestSchemaV4)
AKAVION_REQUEST_SCALAR(IntentSchemaV2)
AKAVION_REQUEST_SCALAR(ForecastModeV4)
AKAVION_REQUEST_SCALAR(run::Start)
AKAVION_REQUEST_SCALAR(run::CostScope)
#undef AKAVION_REQUEST_SCALAR

// Owned, intrinsically checked packet. No unchecked wire/default constructor.
// Not an authenticated registry config, admitted plan or execution capability.
// Views/references borrow *this and expire on destruction, assignment or move.
// A moved-from object supports only destruction or reassignment; do not call
// getters, semantics or to_bytes until reassigned. Copies own independent data.
class RequestV4 {
 public:
  RequestV4(const RequestV4&) = default;
  RequestV4(RequestV4&&) noexcept = default;
  RequestV4& operator=(const RequestV4& other) {
    if (this != &other) {
      RequestV4 replacement(other);
      *this = std::move(replacement);
    }
    return *this;
  }
  RequestV4& operator=(RequestV4&&) noexcept = default;
  ~RequestV4() = default;
  bool operator==(const RequestV4&) const = default;
  [[nodiscard]] static std::expected<RequestV4, Error> parse(
      std::string_view bytes, std::uint64_t now);
  [[nodiscard]] static std::expected<std::string, Error> create(
      assessment::Identity identity, const strategy::StrategyConfigV3& config,
      IntentV2 intent, assessment::Artifacts artifacts, std::uint64_t now);
  [[nodiscard]] std::expected<std::string, Error> to_bytes() const;
  [[nodiscard]] std::expected<strategy::SemanticsV3, Error> semantics(
      strategy::Composition applied_composition) const;
  [[nodiscard]] std::string_view profile() const noexcept { return profile_; }
  [[nodiscard]] const std::vector<std::string>& reports() const noexcept {
    return reports_;
  }
  [[nodiscard]] strategy::Composition composition_requested() const noexcept {
    return composition_;
  }
  [[nodiscard]] std::string_view config_sha256() const noexcept {
    return config_sha256_;
  }
  [[nodiscard]] const assessment::Policy& policy() const noexcept {
    return policy_;
  }
  [[nodiscard]] const IntentV2& intent() const noexcept { return intent_; }
  [[nodiscard]] std::string_view request_id() const noexcept {
    return request_id_;
  }
  [[nodiscard]] std::uint64_t created_at() const noexcept {
    return created_at_;
  }

 private:
  RequestV4(std::string request_id, std::uint64_t created_at,
            assessment::Policy policy, std::string profile,
            std::vector<std::string> reports, strategy::Composition composition,
            std::string config_sha256, IntentV2 intent, bool direct)
      : request_id_(std::move(request_id)),
        created_at_(created_at),
        policy_(policy),
        profile_(std::move(profile)),
        reports_(std::move(reports)),
        composition_(composition),
        config_sha256_(std::move(config_sha256)),
        intent_(std::move(intent)),
        direct_(direct) {}
  std::string request_id_;
  std::uint64_t created_at_;
  assessment::Policy policy_;
  std::string profile_;
  std::vector<std::string> reports_;
  strategy::Composition composition_;
  std::string config_sha256_;
  IntentV2 intent_;
  bool direct_;
};
}  // namespace akavion::protocol::run_v4
