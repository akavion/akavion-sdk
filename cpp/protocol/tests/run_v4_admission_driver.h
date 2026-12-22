// Independent development driver. No frozen M2f2 driver modification.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>

#include "akavion/protocol/run_v4_admission.h"

namespace akavion::protocol::m2f4_test {
inline constexpr std::size_t max_frame = 524288;
inline constexpr std::size_t max_payload = 196608;
inline std::string hex(std::string_view bytes) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string result;
  for (const auto c : bytes) {
    const auto b = static_cast<unsigned char>(c);
    result += digits[b >> 4];
    result += digits[b & 15];
  }
  return result;
}
inline std::expected<std::string, Error> unhex(std::string_view text) {
  const auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  if (text.size() % 2 || text.size() / 2 > max_payload ||
      std::ranges::any_of(text, [&](char c) { return digit(c) < 0; }))
    return std::unexpected(Error::InvalidArtifact);
  std::string bytes;
  bytes.reserve(text.size() / 2);
  for (std::size_t i = 0; i < text.size(); i += 2)
    bytes += static_cast<char>(digit(text[i]) * 16 + digit(text[i + 1]));
  return bytes;
}
struct Cursor {
  std::string_view bytes;
  std::size_t offset{};
  bool okay{true};
  std::uint64_t number(std::size_t width) {
    if (!okay || width > 8 || width > bytes.size() - offset) {
      okay = false;
      return 0;
    }
    std::uint64_t value{};
    for (std::size_t i = 0; i < width; ++i)
      value |= static_cast<std::uint64_t>(
                   static_cast<unsigned char>(bytes[offset + i]))
               << (8 * i);
    offset += width;
    return value;
  }
  std::string_view blob(std::size_t cap) {
    const auto length = number(4);
    if (!okay || length > cap || length > bytes.size() - offset) {
      okay = false;
      return {};
    }
    const auto size = static_cast<std::size_t>(length);
    const auto result = bytes.substr(offset, size);
    offset += size;
    return result;
  }
};
inline std::size_t cap(std::string_view op) {
  return op == "admitted" || op == "audit_value" ? 8 + 4 + 131073 + 4 + 16385
                                                 : 65537;
}
inline std::expected<run_v4::CheckedRunPlanV4, Error> admission(
    std::string_view bytes) {
  Cursor cursor{bytes};
  const auto now = cursor.number(8);
  const auto request = cursor.blob(131073), response = cursor.blob(16385);
  if (!cursor.okay || cursor.offset != bytes.size())
    return std::unexpected(Error::InvalidArtifact);
  return run_v4::check_admitted_v4(request, response, now);
}
inline std::expected<std::string, Error> packet(
    const run_v4::CheckedRunPlanV4& plan) {
  const auto response = plan.response().to_bytes(),
             request = plan.request().to_bytes();
  const auto profile_hash = plan.profile_sha256();
  const auto policy = assessment::serialize_value(plan.request().policy());
  const auto intent = run_v4::serialize_value(plan.request().intent());
  const auto audit = plan.audit();
  if (!response || !request || !profile_hash || !policy || !intent || !audit)
    return std::unexpected(Error::InvalidArtifact);
  const auto audit_bytes = run_v4::serialize_value(*audit);
  if (!audit_bytes) return std::unexpected(Error::InvalidArtifact);
  std::string reports = std::to_string(plan.request().reports().size());
  for (const auto& report : plan.request().reports())
    reports += ":" + hex(report);
  return "ok\tresponse:" + hex(*response) + "\trequest:" + hex(*request) +
         "\tprofile:" + hex(plan.request().profile()) + "\treports:" + reports +
         "\tprofile_sha256:" + *profile_hash +
         "\tconfig_sha256:" + std::string(plan.request().config_sha256()) +
         "\tpolicy:" + hex(*policy) + "\tintent:" + hex(*intent) +
         "\taudit:" + hex(*audit_bytes);
}
template <typename T>
std::expected<std::string, Error> dto(const std::expected<T, Error>& value) {
  if (!value) return std::unexpected(value.error());
  const auto encoded = run_v4::serialize_value(*value);
  if (!encoded) return std::unexpected(encoded.error());
  return "ok\t" + hex(*encoded);
}
inline std::expected<std::string, Error> execute(std::string_view op,
                                                 std::string_view payload) {
  if (payload.size() > cap(op)) return std::unexpected(Error::InvalidArtifact);
  // Exact allocation, released before plan getters/snapshot serialization.
  auto storage = std::make_unique_for_overwrite<char[]>(payload.size());
  std::ranges::copy(payload, storage.get());
  const std::string_view bytes{storage.get(), payload.size()};
  if (op == "admitted" || op == "audit_value") {
    auto checked = admission(bytes);
    storage.reset();
    if (!checked) return std::unexpected(checked.error());
    auto plan = std::move(*checked);
    if (op == "admitted") return packet(plan);
    return dto(plan.audit());
  }
  if (op == "response_dto" || op == "response_bytes") {
    auto value = run_v4::decode_response(bytes);
    storage.reset();
    if (op == "response_dto") return dto(value);
    if (!value) return std::unexpected(value.error());
    auto encoded = value->to_bytes();
    if (!encoded) return std::unexpected(encoded.error());
    return "ok\t" + hex(*encoded);
  }
#define AKAVION_ADMISSION_DRIVER(NAME, TYPE) \
  if (op == (NAME)) return dto(run_v4::decode_admission_scalar<TYPE>(bytes));
  AKAVION_ADMISSION_DRIVER("RunSchemaV4", run_v4::RunSchemaV4)
  AKAVION_ADMISSION_DRIVER("BenefitV4", run_v4::BenefitV4)
  AKAVION_ADMISSION_DRIVER("Assurance", run::Assurance)
#undef AKAVION_ADMISSION_DRIVER
  if (op == "ReasonV4") {
    // Keep M2f4's 65536-byte helper domain independent of M2f3 scalar cap.
    // Whitespace trimming preserves JSON scalar semantics and bounds
    // allocation.
    const auto first = bytes.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos)
      return std::unexpected(Error::InvalidArtifact);
    const auto trimmed =
        bytes.substr(first, bytes.find_last_not_of(" \t\r\n") - first + 1);
    return dto(run_v4::decode_reason_scalar<run_v4::ReasonV4>(trimmed));
  }
  // Existing scalar helpers have narrower caps, so trim only JSON whitespace.
  const auto first = bytes.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos)
    return std::unexpected(Error::InvalidArtifact);
  const auto trimmed =
      bytes.substr(first, bytes.find_last_not_of(" \t\r\n") - first + 1);
  if (op == "Composition" || op == "SemanticsV3") {
    if (op == "Composition") {
      const auto value =
          strategy::decode_config_scalar<strategy::Composition>(trimmed);
      if (!value) return std::unexpected(value.error());
      const auto encoded = strategy::serialize_value(*value);
      if (!encoded) return std::unexpected(encoded.error());
      return "ok\t" + hex(*encoded);
    }
    const auto value =
        strategy::decode_config_scalar<strategy::SemanticsV3>(trimmed);
    if (!value) return std::unexpected(value.error());
    const auto encoded = strategy::serialize_value(*value);
    if (!encoded) return std::unexpected(encoded.error());
    return "ok\t" + hex(*encoded);
  }
  if (op == "Validation") {
    const auto value = run_v4::decode_scalar<run::Validation>(trimmed);
    if (!value) return std::unexpected(value.error());
    const auto encoded = run_v4::serialize_value(*value);
    if (!encoded) return std::unexpected(encoded.error());
    return "ok\t" + hex(*encoded);
  }
  return std::unexpected(Error::InvalidArtifact);
}
inline std::expected<std::string, Error> reply(std::string_view frame) {
  const auto tab = frame.find('\t');
  if (tab == std::string_view::npos)
    return std::unexpected(Error::InvalidArtifact);
  const auto op = frame.substr(0, tab), text = frame.substr(tab + 1);
  if (text.size() > 2 * cap(op)) return std::unexpected(Error::InvalidArtifact);
  const auto payload = unhex(text);
  if (!payload) return std::unexpected(payload.error());
  return execute(op, *payload);
}
}  // namespace akavion::protocol::m2f4_test
