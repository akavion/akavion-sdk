#pragma once
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "akavion/protocol/run_v4_prerequisites.h"

namespace akavion::protocol::run {
enum class Assurance : std::uint8_t { OrdinaryLocalGuards };
[[nodiscard]] std::string_view label(Assurance value) noexcept;
}  // namespace akavion::protocol::run
namespace akavion::protocol::run_v4 {
inline constexpr std::size_t max_response_bytes = 16384;
// Raw DTO helper limit only; neither a wire cap nor a writer output cap.
inline constexpr std::size_t max_response_dto_bytes = 65536;
inline constexpr std::uint64_t activation_upper_us = 3600000000ULL;
enum class RunSchemaV4 : std::uint8_t { V4 };
enum class BenefitV4 : std::uint8_t { NotForecast };
[[nodiscard]] std::string_view label(RunSchemaV4 value) noexcept;
[[nodiscard]] std::string_view label(BenefitV4 value) noexcept;
// Mutable untrusted DTO. No intrinsic validator/default authority. Unlike
// Rust String, native strings can contain invalid UTF-8; writers reject those.
struct ResponseV4 {
  RunSchemaV4 schema{};
  std::string request_id;
  std::string request_sha256;
  std::uint64_t issued_at{};
  std::uint64_t expires_at{};
  strategy::Composition composition{};
  ReasonV4 reason{};
  BenefitV4 benefit{};
  std::uint64_t activation_upper_us{};
  run::Assurance assurance{};
  strategy::SemanticsV3 semantics{};
  run::Validation validation{};
  bool operator==(const ResponseV4&) const = default;
  [[nodiscard]] std::expected<std::string, Error> to_bytes() const;
};
// Derived-serde subset: object records only, <=65536 input bytes, complete
// consumption/required fields/duplicates rejected, all u64 and valid UTF-8.
// Rust derived serde additionally accepts positional records/unbounded input.
// This helper performs no semantic admission, canonicalization or output cap.
[[nodiscard]] std::expected<ResponseV4, Error> decode_response(
    std::string_view bytes);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const ResponseV4& value);
template <typename T>
concept AdmissionScalarEnum =
    std::same_as<T, RunSchemaV4> || std::same_as<T, BenefitV4> ||
    std::same_as<T, run::Assurance>;
template <AdmissionScalarEnum T>
[[nodiscard]] std::expected<T, Error> admission_from_label(
    std::string_view text) noexcept;
template <AdmissionScalarEnum T>
[[nodiscard]] std::expected<T, Error> decode_admission_scalar(
    std::string_view bytes);
template <AdmissionScalarEnum T>
[[nodiscard]] std::expected<std::string, Error> serialize_value(T value);
#define AKAVION_ADMISSION_SCALAR(T)                                   \
  extern template std::expected<T, Error> admission_from_label<T>(    \
      std::string_view) noexcept;                                     \
  extern template std::expected<T, Error> decode_admission_scalar<T>( \
      std::string_view);                                              \
  extern template std::expected<std::string, Error> serialize_value<T>(T);
AKAVION_ADMISSION_SCALAR(RunSchemaV4)
AKAVION_ADMISSION_SCALAR(BenefitV4)
AKAVION_ADMISSION_SCALAR(run::Assurance)
#undef AKAVION_ADMISSION_SCALAR

// Passive owning snapshot, NOT an admission capability. Public mutable fields
// mirror Rust's passive audit DTO; only check_admitted_v4 makes checked plans.
// No parse/validate/to_bytes/authentication or independent audit byte cap.
struct RunAuditV4 {
  std::string schema;
  ResponseV4 applied;
  std::string config_sha256;
  std::string profile_sha256;
  assessment::Policy policy_permissions_and_numerics;
  IntentV2 run_intent_and_evidence_bounds;
  std::vector<std::string> qualification_sha256;
  std::string assumptions;
  std::string limits;
};
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const RunAuditV4& value);
class CheckedRunPlanV4;
[[nodiscard]] std::expected<CheckedRunPlanV4, Error> check_admitted_v4(
    std::string_view request, std::string_view response,
    std::uint64_t admitted_at);

// Only the checker constructs custody. No Clone/Deserialize/Default analogue.
// No self-references. Moves transfer custody; moved-from supports destruction
// or reassignment only. Getter references borrow *this and expire on move,
// assignment/destruction. Rvalue getters are deleted to prevent common dangling
// use, but C++ cannot reproduce Rust borrowing. No concurrent same-object use.
// audit() returns independent owned data and is safe after plan destruction.
class CheckedRunPlanV4 {
 public:
  CheckedRunPlanV4(const CheckedRunPlanV4&) = delete;
  CheckedRunPlanV4& operator=(const CheckedRunPlanV4&) = delete;
  CheckedRunPlanV4(CheckedRunPlanV4&&) noexcept = default;
  CheckedRunPlanV4& operator=(CheckedRunPlanV4&&) noexcept = default;
  ~CheckedRunPlanV4() = default;
  [[nodiscard]] const ResponseV4& response() const& noexcept {
    return response_;
  }
  const ResponseV4& response() const&& = delete;
  [[nodiscard]] const RequestV4& request() const& noexcept { return request_; }
  const RequestV4& request() const&& = delete;
  // Native SHA-256 can fail; never fabricate an empty/zero digest.
  [[nodiscard]] std::expected<std::string, Error> profile_sha256() const;
  [[nodiscard]] std::expected<RunAuditV4, Error> audit() const;

 private:
  friend std::expected<CheckedRunPlanV4, Error> check_admitted_v4(
      std::string_view, std::string_view, std::uint64_t);
  CheckedRunPlanV4(ResponseV4 response, RequestV4 request)
      : response_(std::move(response)), request_(std::move(request)) {}
  ResponseV4 response_;
  RequestV4 request_;
};
}  // namespace akavion::protocol::run_v4
