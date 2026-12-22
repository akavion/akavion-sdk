#pragma once
#include <array>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "akavion/protocol/assessment_request.h"
#include "akavion/protocol/run_v4_admission.h"
namespace akavion::protocol::run {
using Strategy = assessment::run::Strategy;
enum class RunSchema : std::uint8_t { V3 };
[[nodiscard]] std::string_view label(RunSchema value) noexcept;
enum class Reason : std::uint8_t {
  CustomerBaseline,
  NumericalNotBitwise,
  LiveBenefitUnmeasured,
  LiveEvidenceNotAdmissible,
  ForecastNotAcknowledged,
  CostScopeIncomplete,
  LiveBenefitBelowThreshold,
  HorizonBelowForecastBreakEven,
  ConditionalEmpiricalForecast,
  PrivateConservativePolicy
};
[[nodiscard]] std::string_view label(Reason value) noexcept;
enum class Semantics : std::uint8_t { BaselineOrAlignedRescore };
[[nodiscard]] std::string_view label(Semantics value) noexcept;
struct Forecast {
  ForecastMode assumption{};
  Validation scope{};
  std::uint64_t horizon_steps{};
  std::uint64_t window_steps{};
  std::uint64_t worst_pair_saving_ns{};
  std::uint64_t all_in_cost_upper_us{};
  bool operator==(const Forecast&) const = default;
};
struct Response {
  RunSchema schema{};
  std::string request_id{};
  std::string request_sha256{};
  std::uint64_t issued_at{};
  std::uint64_t expires_at{};
  Strategy strategy{};
  Reason reason{};
  Assurance assurance{};
  Semantics semantics{};
  Validation validation{};
  std::optional<Forecast> forecast{};
  bool operator==(const Response&) const = default;
  [[nodiscard]] std::expected<std::string, Error> to_bytes() const;
};
// Native crypto infrastructure failure is separate from historical domain
// reasons. Never turn it into a Baseline permission. Nonallocating diagnostic.
using PrerequisiteEvaluationFailure = run_v4::PrerequisiteEvaluationFailure;
// Throws PrerequisiteEvaluationFailure on native crypto/hex failure; ordinary
// allocation failures may throw std::bad_alloc. Neither is a domain Reason.
[[nodiscard]] std::expected<Forecast, Reason> fusion_prerequisites(
    const assessment::Request&, std::uint64_t now);
[[nodiscard]] std::expected<Response, Error> decode_response(std::string_view);
[[nodiscard]] std::expected<Forecast, Error> decode_forecast(std::string_view);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const Response&);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const Forecast&);
// Passive owned audit, not authority. Exact Rust disclosure strings retained.
struct RunAudit {
  std::string schema;
  Response applied;
  std::string profile_sha256;
  profile::PublicSummary profile;
  assessment::Policy policy_permissions_and_numerics;
  Intent run_intent_and_evidence_bounds;
  std::vector<std::string> qualification_sha256;
  std::string checked;
  std::array<std::string, 5> guards;
  std::string assumptions, policy, limits;
};
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const RunAudit&);
class CheckedRunPlan;
[[nodiscard]] std::expected<CheckedRunPlan, Error> check_response(
    std::string_view request, std::string_view response, std::uint64_t now);
[[nodiscard]] std::expected<CheckedRunPlan, Error> check_admitted(
    std::string_view request, std::string_view response,
    std::uint64_t admitted_at);
// Only check_response/check_admitted construct this execution capability.
// No Clone/Deserialize/Default, no internal borrowed storage. Moves transfer
// custody; moved-from supports only destruction or reassignment. Getter views
// borrow *this until assignment/move/destruction. audit() owns its snapshot.
// C++ cannot enforce Rust borrow exclusivity or static lifetime safety.
// Even deleted rvalue getters do not protect expected-temporary operator->:
// retain the expected owner before borrowing a getter result through it.
class CheckedRunPlan {
 public:
  CheckedRunPlan(const CheckedRunPlan&) = delete;
  CheckedRunPlan& operator=(const CheckedRunPlan&) = delete;
  CheckedRunPlan(CheckedRunPlan&&) noexcept = default;
  CheckedRunPlan& operator=(CheckedRunPlan&&) noexcept = default;
  ~CheckedRunPlan() = default;
  [[nodiscard]] const Response& response() const& noexcept { return response_; }
  const Response& response() const&& = delete;
  [[nodiscard]] std::string_view profile_sha256() const& noexcept {
    return profile_sha256_;
  }
  std::string_view profile_sha256() const&& = delete;
  [[nodiscard]] RunAudit audit() const;

 private:
  friend std::expected<CheckedRunPlan, Error> check_response(std::string_view,
                                                             std::string_view,
                                                             std::uint64_t);
  CheckedRunPlan(Response response, std::string hash,
                 profile::PublicSummary profile, assessment::Policy policy,
                 Intent intent, std::vector<std::string> qualification)
      : response_(std::move(response)),
        profile_sha256_(std::move(hash)),
        profile_(std::move(profile)),
        policy_(policy),
        intent_(std::move(intent)),
        qualification_(std::move(qualification)) {}
  Response response_;
  std::string profile_sha256_;
  profile::PublicSummary profile_;
  assessment::Policy policy_;
  Intent intent_;
  std::vector<std::string> qualification_;
};
}  // namespace akavion::protocol::run

namespace akavion::protocol::historical {
// Bounded scalar-only derived-serde helpers. No semantic authority; arbitrary
// raw serde input above 131072 bytes is outside this development helper.
template <typename T>
concept Scalar =
    std::same_as<T, assessment::RequestSchema> ||
    std::same_as<T, assessment::measurement::Scope> ||
    std::same_as<T, assessment::measurement::Authority> ||
    std::same_as<T, assessment::measurement::Bundle> ||
    std::same_as<T, assessment::measurement::NoneReason> ||
    std::same_as<T, run::RunSchema> || std::same_as<T, run::Reason> ||
    std::same_as<T, run::Semantics>;
template <Scalar T>
[[nodiscard]] std::expected<T, Error> from_label(std::string_view);
template <Scalar T>
[[nodiscard]] std::expected<T, Error> decode_scalar(std::string_view);
template <Scalar T>
[[nodiscard]] std::expected<std::string, Error> serialize_value(T);
#define AKAVION_HISTORICAL_SCALAR(T)                                          \
  extern template std::expected<T, Error> from_label<T>(std::string_view);    \
  extern template std::expected<T, Error> decode_scalar<T>(std::string_view); \
  extern template std::expected<std::string, Error> serialize_value<T>(T);
AKAVION_HISTORICAL_SCALAR(assessment::RequestSchema)
AKAVION_HISTORICAL_SCALAR(assessment::measurement::Scope)
AKAVION_HISTORICAL_SCALAR(assessment::measurement::Authority)
AKAVION_HISTORICAL_SCALAR(assessment::measurement::Bundle)
AKAVION_HISTORICAL_SCALAR(assessment::measurement::NoneReason)
AKAVION_HISTORICAL_SCALAR(run::RunSchema)
AKAVION_HISTORICAL_SCALAR(run::Reason)
AKAVION_HISTORICAL_SCALAR(run::Semantics)
#undef AKAVION_HISTORICAL_SCALAR
}  // namespace akavion::protocol::historical
