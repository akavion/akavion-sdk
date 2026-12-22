// Development-only differential driver. Matches m2a_oracle's bounded batch API.
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

#include "akavion/protocol/calibration.h"
#include "akavion/protocol/uuid.h"

namespace {
using akavion::protocol::Error;
using akavion::protocol::UuidV4;
using akavion::protocol::calibration::KindTally;
using akavion::protocol::calibration::RunKind;
using akavion::protocol::calibration::SessionExport;
using akavion::protocol::calibration::Tally;

std::optional<std::string> decode_hex(std::string_view text) {
  if (text.size() % 2 != 0) return std::nullopt;
  std::string bytes;
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const auto digit = [](char byte) -> int {
      if (byte >= '0' && byte <= '9') return byte - '0';
      if (byte >= 'a' && byte <= 'f') return byte - 'a' + 10;
      return -1;
    };
    const int high = digit(text[index]);
    const int low = digit(text[index + 1]);
    if (high < 0 || low < 0) return std::nullopt;
    bytes += static_cast<char>(high * 16 + low);
  }
  return bytes;
}

std::string encode_hex(std::string_view bytes) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string result;
  for (char byte : bytes) {
    const auto value = static_cast<unsigned char>(byte);
    result += digits[value >> 4];
    result += digits[value & 15];
  }
  return result;
}

bool number(std::istringstream& tokens, std::uint64_t& value) {
  std::string token;
  if (!(tokens >> token)) return false;
  const auto result =
      std::from_chars(token.data(), token.data() + token.size(), value);
  return result.ec == std::errc{} && result.ptr == token.data() + token.size();
}

bool kind(std::istringstream& tokens, KindTally& tally) {
  if (!number(tokens, tally.succeeded) ||
      !number(tokens, tally.failed_before_launch_attempt) ||
      !number(tokens, tally.failed_after_launch_attempt) ||
      !number(tokens, tally.interrupted) || !number(tokens, tally.timeout) ||
      !number(tokens, tally.unknown_no_terminal) ||
      !number(tokens, tally.host_wall_out_of_range))
    return false;
  std::string sum;
  if (!(tokens >> sum)) return false;
  if (sum == "null") return true;
  std::istringstream sum_token(sum);
  std::uint64_t value = 0;
  if (!number(sum_token, value)) return false;
  tally.measured_host_wall_us_sum = value;
  return true;
}

std::expected<SessionExport, Error> construct(std::string_view input) {
  std::istringstream tokens{std::string(input)};
  std::string nonce_token;
  if (!(tokens >> nonce_token)) return std::unexpected(Error::InvalidArtifact);
  const auto nonce = nonce_token == "-" ? std::optional<std::string>{""}
                                        : decode_hex(nonce_token);
  Tally tally;
  if (!nonce || !kind(tokens, tally.profile_run) ||
      !kind(tokens, tally.qualify_run) ||
      !number(tokens, tally.unknown_reservation_missing) ||
      !number(tokens, tally.damaged)) {
    return std::unexpected(Error::InvalidArtifact);
  }
  std::string extra;
  if (tokens >> extra) return std::unexpected(Error::InvalidArtifact);
  return SessionExport::create(*nonce, tally);
}

std::string export_reply(
    const std::expected<SessionExport, Error>& export_value) {
  if (!export_value) return "invalid_artifact";
  const auto& export_ = *export_value;
  const auto bytes = export_.to_bytes();
  if (!bytes) return "invalid_artifact";
  std::ostringstream facts;
  facts << export_.session_id() << ' ' << export_.reserved() << ' '
        << label(export_.coverage()) << ' '
        << export_.terminal(RunKind::ProfileRun) << ' '
        << export_.measured(RunKind::ProfileRun) << ' '
        << export_.terminal(RunKind::QualifyRun) << ' '
        << export_.measured(RunKind::QualifyRun) << ' '
        << export_.unknown_reservation_missing() << ' ' << export_.damaged();
  for (auto run_kind : {RunKind::ProfileRun, RunKind::QualifyRun}) {
    const auto k = export_.kind(run_kind);
    facts << ' ' << k.succeeded << ' ' << k.failed_before_launch_attempt << ' '
          << k.failed_after_launch_attempt << ' ' << k.interrupted << ' '
          << k.timeout << ' ' << k.unknown_no_terminal << ' '
          << k.host_wall_out_of_range << ' '
          << (k.measured_host_wall_us_sum
                  ? std::to_string(*k.measured_host_wall_us_sum)
                  : "null");
  }
  return "ok\t" + encode_hex(*bytes) + '\t' + facts.str();
}

std::string reply(std::string_view frame) {
  const auto delimiter = frame.find('\t');
  if (delimiter == std::string_view::npos) return "invalid_artifact";
  const auto bytes = decode_hex(frame.substr(delimiter + 1));
  if (!bytes) return "invalid_artifact";
  // A string can hide small out-of-bounds reads in spare capacity/SSO. Use an
  // exact-size allocation so sanitizer runs exercise the actual input boundary.
  const auto storage = std::make_unique_for_overwrite<char[]>(bytes->size());
  std::ranges::copy(*bytes, storage.get());
  const auto input = std::string_view(storage.get(), bytes->size());
  const auto op = frame.substr(0, delimiter);
  if (op == "uuid") {
    const auto uuid = UuidV4::parse(input);
    return uuid ? "ok\t" + encode_hex(uuid->as_str()) : "invalid_artifact";
  }
  if (op == "parse") return export_reply(SessionExport::parse(input));
  if (op == "new") return export_reply(construct(input));
  return "invalid_artifact";
}
}  // namespace

int main() {
  try {
    std::string frame;
    char byte = 0;
    while (std::cin.get(byte)) {
      if (byte == '\n') {
        std::cout << reply(frame) << '\n';
        frame.clear();
      } else {
        frame += byte;
        if (frame.size() >= 32768) {
          std::cout << "invalid_artifact\n";
          return 0;
        }
      }
    }
    if (!frame.empty()) std::cout << "invalid_artifact\n";
    return std::cout ? 0 : 1;
  } catch (...) {
    std::cerr << "m2a_driver_failure\n";
    return 1;
  }
}
