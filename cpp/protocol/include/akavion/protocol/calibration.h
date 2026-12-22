#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>

#include "akavion/protocol/uuid.h"

namespace akavion::protocol::calibration {

inline constexpr std::size_t MAX_EXPORT_BYTES = 2048;
inline constexpr std::uint64_t MAX_REGISTERED = 4096;
inline constexpr std::uint64_t MAX_HOST_WALL_US = 1'000'000'000'000;

enum class RunKind : std::uint8_t { ProfileRun, QualifyRun };
enum class Coverage : std::uint8_t {
  AllRegisteredTerminal,
  UnknownPresent,
  DamagedPresent
};
[[nodiscard]] std::string_view label(Coverage coverage) noexcept;

// Unvalidated constructor inputs, matching the public Rust tally fields.
struct KindTally {
  std::uint64_t succeeded = 0;
  std::uint64_t failed_before_launch_attempt = 0;
  std::uint64_t failed_after_launch_attempt = 0;
  std::uint64_t interrupted = 0;
  std::uint64_t timeout = 0;
  std::uint64_t unknown_no_terminal = 0;
  std::uint64_t host_wall_out_of_range = 0;
  std::optional<std::uint64_t> measured_host_wall_us_sum;
  bool operator==(const KindTally&) const = default;
};

struct Tally {
  KindTally profile_run;
  KindTally qualify_run;
  std::uint64_t unknown_reservation_missing = 0;
  std::uint64_t damaged = 0;
  bool operator==(const Tally&) const = default;
};

// Validated snapshot. No default constructor, public fields or deserializer.
// Observations remain self-reported host lower bounds, not complete GPU cost.
class SessionExport {
 public:
  [[nodiscard]] static std::expected<SessionExport, Error> create(
      std::string_view session_id, Tally tally);
  [[nodiscard]] static std::expected<SessionExport, Error> parse(
      std::string_view bytes);
  [[nodiscard]] std::expected<std::string, Error> to_bytes() const;

  // Borrows this value's storage until destruction; tallies are returned by
  // value.
  [[nodiscard]] std::string_view session_id() const noexcept {
    return {session_id_.data(), session_id_.size()};
  }
  [[nodiscard]] KindTally kind(RunKind kind) const noexcept;
  [[nodiscard]] std::uint64_t terminal(RunKind kind) const noexcept;
  [[nodiscard]] std::uint64_t measured(RunKind kind) const noexcept;
  [[nodiscard]] std::uint64_t unknown_reservation_missing() const noexcept {
    return tally_.unknown_reservation_missing;
  }
  [[nodiscard]] std::uint64_t damaged() const noexcept {
    return tally_.damaged;
  }
  [[nodiscard]] std::uint64_t reserved() const noexcept;
  [[nodiscard]] Coverage coverage() const noexcept;
  bool operator==(const SessionExport&) const = default;

 private:
  SessionExport(std::array<char, 32> session_id, Tally tally)
      : session_id_(session_id), tally_(tally) {}
  std::array<char, 32> session_id_;
  Tally tally_;
};

}  // namespace akavion::protocol::calibration
