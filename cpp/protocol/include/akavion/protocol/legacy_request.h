#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "akavion/protocol/uuid.h"

namespace akavion::protocol::legacy {

enum class RequestSchema : std::uint8_t { V1 };
enum class Profile : std::uint8_t { SyntheticFixtureV1 };
enum class Framework : std::uint8_t { TrlGrpo, VerlPpo };
enum class Bundle : std::uint8_t {
  Baseline,
  RescoreFusion,
  RowPacking,
  Composed
};

[[nodiscard]] std::string_view label(RequestSchema value) noexcept;
[[nodiscard]] std::string_view label(Profile value) noexcept;
[[nodiscard]] std::string_view label(Framework value) noexcept;
[[nodiscard]] std::string_view label(Bundle value) noexcept;

struct Capabilities {
  Framework framework{Framework::TrlGrpo};
  bool dense_model{};
  bool single_process{};
  bool vllm{};
  std::uint8_t gpu_count{};
  std::uint16_t memory_gib_per_gpu{};
};

// Unvalidated public value, matching Rust's constructible fields. Writing a
// value does not admit it or establish freshness, canonical CLI output or
// binding.
struct RequestInputs {
  RequestSchema schema{RequestSchema::V1};
  std::string request_id;
  std::uint64_t created_at{};
  Profile profile{Profile::SyntheticFixtureV1};
  Capabilities capabilities;
  std::vector<Bundle> permitted_bundles;
};
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const RequestInputs& value);

class Request {
 public:
  [[nodiscard]] static std::expected<Request, Error> parse(
      std::string_view bytes, std::uint64_t now);
  [[nodiscard]] static std::expected<Request, Error> create(RequestInputs value,
                                                            std::uint64_t now);
  // Time remains caller supplied; a previously admitted request can expire.
  [[nodiscard]] std::expected<void, Error> validate(std::uint64_t now) const;
  [[nodiscard]] std::expected<std::string, Error> value_bytes() const;
  // These views borrow this object and are invalidated by its move/destruction.
  [[nodiscard]] const RequestInputs& fields() const noexcept { return value_; }
  [[nodiscard]] std::optional<std::string_view> original_bytes()
      const noexcept {
    if (original_) return *original_;
    return std::nullopt;
  }

 private:
  Request(RequestInputs value, std::optional<std::string> original)
      : value_(std::move(value)), original_(std::move(original)) {}
  RequestInputs value_;
  std::optional<std::string> original_;
};

}  // namespace akavion::protocol::legacy
