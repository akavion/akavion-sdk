#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "akavion/protocol/crypto.h"
#include "akavion/protocol/legacy_request.h"

namespace akavion::protocol::legacy {

enum class ResponseSchema : std::uint8_t { V1 };
enum class Evidence : std::uint8_t { PlannedNotExecuted };
enum class RefusalReason : std::uint8_t { UnsupportedCapabilities };
[[nodiscard]] std::string_view label(ResponseSchema value) noexcept;
[[nodiscard]] std::string_view label(Evidence value) noexcept;
[[nodiscard]] std::string_view label(RefusalReason value) noexcept;
struct Baseline {};
struct NeedsMoreMeasurement {};
struct ProposedTrial {
  Bundle bundle{Bundle::Baseline};
};
struct Refusal {
  RefusalReason reason{RefusalReason::UnsupportedCapabilities};
};
using Decision =
    std::variant<Baseline, NeedsMoreMeasurement, ProposedTrial, Refusal>;

// Owned, untrusted public DTO; serialization confers no authority.
struct ResponseInputs {
  ResponseSchema schema{ResponseSchema::V1};
  std::string request_id;
  std::string request_sha256;
  std::uint64_t issued_at{};
  std::uint64_t expires_at{};
  Evidence evidence{Evidence::PlannedNotExecuted};
  Decision decision{Baseline{}};
};
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const ResponseInputs& value);
// Hash original bytes, including whitespace and embedded NUL. No JSON decoding
// or reserialization; arbitrary binary inputs are permitted by this primitive.
[[nodiscard]] std::expected<std::string, crypto::Error> request_hash(
    std::string_view bytes);

// Checked binding/time/permission state only; ALL decisions remain
// non-runnable. Success is tied to the supplied time, not an indefinitely fresh
// capability. Fresh values enter only through checking. A move transfers the
// checked state: its source must only be destroyed or assigned a valid value,
// never queried with fields()/value_bytes(). C++ cannot statically enforce
// this.
class CheckedResponse {
 public:
  [[nodiscard]] static std::expected<CheckedResponse, Error> check(
      std::string_view request_bytes, std::string_view response_bytes,
      std::uint64_t now);
  // Borrows owned fields; invalidated by move/destruction. No raw-response
  // bytes are retained. value_bytes() is compact serde-compatible value output.
  [[nodiscard]] const ResponseInputs& fields() const noexcept { return value_; }
  [[nodiscard]] std::expected<std::string, Error> value_bytes() const;

 private:
  explicit CheckedResponse(ResponseInputs value) : value_(std::move(value)) {}
  ResponseInputs value_;
};
[[nodiscard]] std::expected<CheckedResponse, Error> check_response(
    std::string_view request_bytes, std::string_view response_bytes,
    std::uint64_t now);

}  // namespace akavion::protocol::legacy
