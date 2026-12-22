#pragma once
#include <array>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "akavion/protocol/measurement.h"
#include "akavion/protocol/run_intent.h"
namespace akavion::protocol::assessment {
inline constexpr std::size_t max_request_bytes = 131072;
enum class RequestSchema : std::uint8_t { V1, V2, V3 };
[[nodiscard]] std::string_view label(RequestSchema value) noexcept;
// Validated owned request; no raw/default construction. All getter views borrow
// *this until move, assignment or destruction. Moved-from supports reassignment
// or destruction only. Copy assignment has the strong exception guarantee.
// A getter borrowed through operator-> on a temporary expected dangles after
// that full expression. Retain the expected owner for the entire borrow.
class Request {
 public:
  Request(const Request&) = default;
  Request(Request&&) noexcept = default;
  Request& operator=(const Request& other) {
    if (this != &other) {
      Request replacement(other);
      *this = std::move(replacement);
    }
    return *this;
  }
  Request& operator=(Request&&) noexcept = default;
  ~Request() = default;
  bool operator==(const Request&) const = default;
  [[nodiscard]] static std::expected<Request, Error> parse(std::string_view,
                                                           std::uint64_t now);
  [[nodiscard]] static std::expected<std::string, Error> create(
      Identity, Policy, Artifacts, std::uint64_t now);
  [[nodiscard]] static std::expected<std::string, Error> create_measured(
      Identity, Policy, ::akavion::protocol::assessment::measurement::Envelope,
      Artifacts, std::uint64_t now);
  [[nodiscard]] static std::expected<std::string, Error> create_run(
      Identity, Policy, ::akavion::protocol::run::Intent, Artifacts,
      std::uint64_t now);
  [[nodiscard]] std::string_view request_id() const noexcept {
    return request_id_;
  }
  [[nodiscard]] RequestSchema schema() const noexcept { return schema_; }
  [[nodiscard]] std::uint64_t created_at() const noexcept {
    return created_at_;
  }
  [[nodiscard]] const Policy& policy() const noexcept { return policy_; }
  [[nodiscard]] const std::optional<
      ::akavion::protocol::assessment::measurement::Envelope>&
  measurement() const noexcept {
    return measurement_;
  }
  [[nodiscard]] const std::optional<::akavion::protocol::run::Intent>&
  run_intent() const noexcept {
    return run_;
  }
  [[nodiscard]] std::string_view profile() const noexcept { return profile_; }
  [[nodiscard]] const std::vector<std::string>& reports() const noexcept {
    return reports_;
  }
  [[nodiscard]] const std::vector<std::string>& timings() const noexcept {
    return timings_;
  }
  [[nodiscard]] const std::vector<std::string>& session_exports()
      const noexcept {
    return exports_;
  }

 private:
  Request(RequestSchema schema, std::string id, std::uint64_t created,
          Policy policy,
          std::optional<::akavion::protocol::assessment::measurement::Envelope>
              measurement,
          std::optional<::akavion::protocol::run::Intent> run,
          std::string profile, std::vector<std::string> reports,
          std::vector<std::string> timings, std::vector<std::string> exports)
      : schema_(schema),
        request_id_(std::move(id)),
        created_at_(created),
        policy_(policy),
        measurement_(measurement),
        run_(std::move(run)),
        profile_(std::move(profile)),
        reports_(std::move(reports)),
        timings_(std::move(timings)),
        exports_(std::move(exports)) {}
  RequestSchema schema_;
  std::string request_id_;
  std::uint64_t created_at_;
  Policy policy_;
  std::optional<::akavion::protocol::assessment::measurement::Envelope>
      measurement_;
  std::optional<::akavion::protocol::run::Intent> run_;
  std::string profile_;
  std::vector<std::string> reports_, timings_, exports_;
};
}  // namespace akavion::protocol::assessment
