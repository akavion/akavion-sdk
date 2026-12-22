#include "akavion/protocol/calibration.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <glaze/glaze.hpp>

namespace akavion::protocol::calibration::detail {
// Fixed flat wire record. No DOM, containers of nested values or recursive
// types.
struct Wire {
  std::string schema{};
  std::string session_id{};
  std::string state{};
  std::string coverage{};
  std::string scope{};
  std::string attestation{};
  std::string clock{};
  std::string window{};
  std::string host_wall_sum{};
  std::string gpu_time{};
  std::string work_counts{};
  std::uint64_t profile_run_succeeded{};
  std::uint64_t profile_run_failed_before_launch_attempt{};
  std::uint64_t profile_run_failed_after_launch_attempt{};
  std::uint64_t profile_run_interrupted{};
  std::uint64_t profile_run_timeout{};
  std::uint64_t profile_run_unknown_no_terminal{};
  std::uint64_t profile_run_host_wall_out_of_range{};
  std::optional<std::uint64_t> profile_run_measured_host_wall_us_sum{};
  std::uint64_t qualify_run_succeeded{};
  std::uint64_t qualify_run_failed_before_launch_attempt{};
  std::uint64_t qualify_run_failed_after_launch_attempt{};
  std::uint64_t qualify_run_interrupted{};
  std::uint64_t qualify_run_timeout{};
  std::uint64_t qualify_run_unknown_no_terminal{};
  std::uint64_t qualify_run_host_wall_out_of_range{};
  std::optional<std::uint64_t> qualify_run_measured_host_wall_us_sum{};
  std::uint64_t unknown_reservation_missing{};
  std::uint64_t damaged{};

  [[nodiscard]] Tally tally() const {
    return Tally{
        KindTally{
            profile_run_succeeded, profile_run_failed_before_launch_attempt,
            profile_run_failed_after_launch_attempt, profile_run_interrupted,
            profile_run_timeout, profile_run_unknown_no_terminal,
            profile_run_host_wall_out_of_range,
            profile_run_measured_host_wall_us_sum},
        KindTally{
            qualify_run_succeeded, qualify_run_failed_before_launch_attempt,
            qualify_run_failed_after_launch_attempt, qualify_run_interrupted,
            qualify_run_timeout, qualify_run_unknown_no_terminal,
            qualify_run_host_wall_out_of_range,
            qualify_run_measured_host_wall_us_sum},
        unknown_reservation_missing, damaged};
  }
};

struct ReadOptions : glz::opts {
  bool validate_trailing_whitespace = true;
  bool validate_utf8 = true;
};
inline constexpr auto read_options = [] {
  ReadOptions options{};
  options.null_terminated = false;
  options.comments = false;
  options.error_on_unknown_keys = true;
  options.error_on_missing_keys = true;
  options.skip_null_members = false;  // Both nullable sums are required fields.
  options.partial_read = false;
  return options;
}();
}  // namespace akavion::protocol::calibration::detail

template <>
struct glz::meta<akavion::protocol::calibration::detail::Wire> {
  using T = akavion::protocol::calibration::detail::Wire;
  static constexpr auto value = glz::object(
      "schema", &T::schema, "session_id", &T::session_id, "state", &T::state,
      "coverage", &T::coverage, "scope", &T::scope, "attestation",
      &T::attestation, "clock", &T::clock, "window", &T::window,
      "host_wall_sum", &T::host_wall_sum, "gpu_time", &T::gpu_time,
      "work_counts", &T::work_counts, "profile_run_succeeded",
      &T::profile_run_succeeded, "profile_run_failed_before_launch_attempt",
      &T::profile_run_failed_before_launch_attempt,
      "profile_run_failed_after_launch_attempt",
      &T::profile_run_failed_after_launch_attempt, "profile_run_interrupted",
      &T::profile_run_interrupted, "profile_run_timeout",
      &T::profile_run_timeout, "profile_run_unknown_no_terminal",
      &T::profile_run_unknown_no_terminal, "profile_run_host_wall_out_of_range",
      &T::profile_run_host_wall_out_of_range,
      "profile_run_measured_host_wall_us_sum",
      &T::profile_run_measured_host_wall_us_sum, "qualify_run_succeeded",
      &T::qualify_run_succeeded, "qualify_run_failed_before_launch_attempt",
      &T::qualify_run_failed_before_launch_attempt,
      "qualify_run_failed_after_launch_attempt",
      &T::qualify_run_failed_after_launch_attempt, "qualify_run_interrupted",
      &T::qualify_run_interrupted, "qualify_run_timeout",
      &T::qualify_run_timeout, "qualify_run_unknown_no_terminal",
      &T::qualify_run_unknown_no_terminal, "qualify_run_host_wall_out_of_range",
      &T::qualify_run_host_wall_out_of_range,
      "qualify_run_measured_host_wall_us_sum",
      &T::qualify_run_measured_host_wall_us_sum, "unknown_reservation_missing",
      &T::unknown_reservation_missing, "damaged", &T::damaged);
};

namespace akavion::protocol::calibration {
namespace {

// All operands are bounded individually before these helpers are called.
std::uint64_t terminals(KindTally tally) noexcept {
  return tally.succeeded + tally.failed_before_launch_attempt +
         tally.failed_after_launch_attempt + tally.interrupted + tally.timeout;
}

bool valid(KindTally tally) noexcept {
  const std::array counts{tally.succeeded,
                          tally.failed_before_launch_attempt,
                          tally.failed_after_launch_attempt,
                          tally.interrupted,
                          tally.timeout,
                          tally.unknown_no_terminal,
                          tally.host_wall_out_of_range};
  if (std::ranges::any_of(counts, [](auto n) { return n > MAX_REGISTERED; })) {
    return false;
  }
  const auto terminal = terminals(tally);
  if (tally.host_wall_out_of_range > terminal) return false;
  const auto measured = terminal - tally.host_wall_out_of_range;
  if (measured == 0) return !tally.measured_host_wall_us_sum.has_value();
  // At most five individually bounded terminal counts: product fits u64.
  return tally.measured_host_wall_us_sum.has_value() &&
         *tally.measured_host_wall_us_sum <= measured * MAX_HOST_WALL_US;
}

struct CountField {
  std::string_view suffix;
  std::uint64_t KindTally::* member;
};
constexpr std::array count_fields{
    CountField{"succeeded", &KindTally::succeeded},
    CountField{"failed_before_launch_attempt",
               &KindTally::failed_before_launch_attempt},
    CountField{"failed_after_launch_attempt",
               &KindTally::failed_after_launch_attempt},
    CountField{"interrupted", &KindTally::interrupted},
    CountField{"timeout", &KindTally::timeout},
    CountField{"unknown_no_terminal", &KindTally::unknown_no_terminal},
    CountField{"host_wall_out_of_range", &KindTally::host_wall_out_of_range}};

struct StringField {
  std::string_view key;
  std::string_view value;
};
// Declaration order of the reference's 29-field Wire, including the two
// dynamic strings. These placeholders are replaced only during serialization.
constexpr std::array string_fields{
    StringField{"schema", "akavion.calibration-session-export.v1"},
    StringField{"session_id", ""},
    StringField{"state", "closed"},
    StringField{"coverage", ""},
    StringField{"scope", "registered_invocations_only"},
    StringField{"attestation", "self_reported_unauthenticated"},
    StringField{"clock", "host_monotonic_excludes_suspend"},
    StringField{"window", "after_reservation_before_terminal_publication"},
    StringField{"host_wall_sum", "lower_bound_measured_terminals_only"},
    StringField{"gpu_time", "not_recorded"},
    StringField{"work_counts", "not_recorded"}};

void append_key(std::string& bytes, std::string_view key) {
  bytes += '"';
  bytes += key;
  bytes += "\":";
}

void append_kind(std::string& bytes, std::string_view prefix, KindTally tally) {
  for (const auto& field : count_fields) {
    append_key(bytes, std::string(prefix) + std::string(field.suffix));
    bytes += std::to_string(tally.*(field.member));
    bytes += ',';
  }
  append_key(bytes, std::string(prefix) + "measured_host_wall_us_sum");
  bytes += tally.measured_host_wall_us_sum
               ? std::to_string(*tally.measured_host_wall_us_sum)
               : "null";
  bytes += ',';
}

}  // namespace

std::string_view label(Coverage coverage) noexcept {
  switch (coverage) {
    case Coverage::AllRegisteredTerminal:
      return "all_registered_terminal";
    case Coverage::UnknownPresent:
      return "unknown_present";
    case Coverage::DamagedPresent:
      return "damaged_present";
  }
  return "invalid_artifact";  // Invalid enum casts are not valid wire labels.
}

std::expected<SessionExport, Error> SessionExport::create(
    std::string_view session_id, Tally tally) {
  if (session_id.size() != 32 ||
      !std::ranges::all_of(session_id,
                           [](char byte) {
                             return (byte >= '0' && byte <= '9') ||
                                    (byte >= 'a' && byte <= 'f');
                           }) ||
      tally.unknown_reservation_missing > MAX_REGISTERED ||
      tally.damaged > MAX_REGISTERED || !valid(tally.profile_run) ||
      !valid(tally.qualify_run))
    return std::unexpected(Error::InvalidArtifact);
  std::array<char, 32> nonce{};
  std::ranges::copy(session_id, nonce.begin());
  const SessionExport result(nonce, tally);
  if (result.reserved() > MAX_REGISTERED)
    return std::unexpected(Error::InvalidArtifact);
  return result;
}

std::expected<SessionExport, Error> SessionExport::parse(
    std::string_view bytes) {
  if (bytes.empty() || bytes.size() > MAX_EXPORT_BYTES) {
    return std::unexpected(Error::InvalidArtifact);
  }
  detail::Wire wire{};
  if (glz::read<detail::read_options>(wire, bytes)) {
    return std::unexpected(Error::InvalidArtifact);
  }
  auto result = create(wire.session_id, wire.tally());
  if (!result) return result;
  const auto canonical = result->to_bytes();
  if (!canonical || *canonical != bytes)
    return std::unexpected(Error::InvalidArtifact);
  return result;
}

std::expected<std::string, Error> SessionExport::to_bytes() const {
  std::string bytes;
  bytes.reserve(MAX_EXPORT_BYTES);
  bytes += '{';
  for (const auto& field : string_fields) {
    append_key(bytes, field.key);
    bytes += '"';
    if (field.key == "session_id")
      bytes += session_id();
    else if (field.key == "coverage")
      bytes += label(coverage());
    else
      bytes += field.value;
    bytes += "\",";
  }
  append_kind(bytes, "profile_run_", tally_.profile_run);
  append_kind(bytes, "qualify_run_", tally_.qualify_run);
  append_key(bytes, "unknown_reservation_missing");
  bytes += std::to_string(tally_.unknown_reservation_missing);
  bytes += ',';
  append_key(bytes, "damaged");
  bytes += std::to_string(tally_.damaged);
  bytes += "}\n";
  if (bytes.size() > MAX_EXPORT_BYTES)
    return std::unexpected(Error::InvalidArtifact);
  return bytes;
}

KindTally SessionExport::kind(RunKind kind) const noexcept {
  switch (kind) {
    case RunKind::ProfileRun:
      return tally_.profile_run;
    case RunKind::QualifyRun:
      return tally_.qualify_run;
  }
  // An invalid C++ enum cast violates the API precondition. Plausible empty
  // observations would hide the defect; fail closed instead.
  std::abort();
}

std::uint64_t SessionExport::terminal(RunKind kind) const noexcept {
  return terminals(this->kind(kind));
}
std::uint64_t SessionExport::measured(RunKind kind) const noexcept {
  return terminal(kind) - this->kind(kind).host_wall_out_of_range;
}
std::uint64_t SessionExport::reserved() const noexcept {
  return terminals(tally_.profile_run) +
         tally_.profile_run.unknown_no_terminal +
         terminals(tally_.qualify_run) +
         tally_.qualify_run.unknown_no_terminal +
         tally_.unknown_reservation_missing + tally_.damaged;
}
Coverage SessionExport::coverage() const noexcept {
  if (tally_.damaged > 0) return Coverage::DamagedPresent;
  if (tally_.profile_run.unknown_no_terminal +
          tally_.qualify_run.unknown_no_terminal +
          tally_.unknown_reservation_missing >
      0)
    return Coverage::UnknownPresent;
  return Coverage::AllRegisteredTerminal;
}

}  // namespace akavion::protocol::calibration
