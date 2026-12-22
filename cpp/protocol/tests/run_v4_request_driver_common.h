// Development-only protocol. Neither framing nor DTO helper caps are product
// rules.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "akavion/protocol/run_v4_request.h"
#include "run_v4_request_mutation.h"

namespace akavion::protocol::m2f2_test {
inline constexpr std::size_t max_frame =
    524288;  // Inclusive of terminating LF.
inline constexpr std::size_t max_payload = 196608;
inline constexpr std::array<std::string_view, 11> operations{
    "intent",         "intent_dto", "costs",           "request",
    "create",         "mutate",     "RequestSchemaV4", "IntentSchemaV2",
    "ForecastModeV4", "Start",      "CostScope"};
inline std::string hex(std::string_view bytes) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string text;
  for (const auto c : bytes) {
    const auto b = static_cast<unsigned char>(c);
    text += digits[b >> 4];
    text += digits[b & 15];
  }
  return text;
}
inline std::optional<std::string> unhex(std::string_view text) {
  if (text.size() % 2 || text.size() / 2 > max_payload) return std::nullopt;
  const auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  // Validate full lexical input before allocation.
  if (std::ranges::any_of(text, [&](char c) { return digit(c) < 0; }))
    return std::nullopt;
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
    std::uint64_t n{};
    for (std::size_t i = 0; i < width; ++i)
      n |= static_cast<std::uint64_t>(
               static_cast<unsigned char>(bytes[offset + i]))
           << (i * 8);
    offset += width;
    return n;
  }
  std::string_view blob(std::size_t cap) {
    const auto length = number(4);
    if (!okay || length > cap || length > bytes.size() - offset) {
      okay = false;
      return {};
    }
    const auto count = static_cast<std::size_t>(length);  // <= cap first.
    const auto view = bytes.substr(offset, count);
    offset += count;
    return view;
  }
  bool complete() const { return okay && offset == bytes.size(); }
};
inline std::expected<std::string, Error> create(std::string_view bytes) {
  if (bytes.size() > 65536) return std::unexpected(Error::InvalidArtifact);
  Cursor cursor{bytes};
  const auto now = cursor.number(8), created = cursor.number(8);
  const auto id = cursor.blob(33), config_bytes = cursor.blob(4097),
             intent_bytes = cursor.blob(16385), profile = cursor.blob(8193);
  const auto nr = cursor.number(1), nt = cursor.number(1),
             ne = cursor.number(1);
  if (!cursor.okay || nr > 2 || nt > 1 || ne > 1)
    return std::unexpected(Error::InvalidArtifact);
  std::array<std::string_view, 2> reports{};
  std::array<std::string_view, 1> timings{}, exports{};
  for (std::size_t i = 0; i < nr; ++i) reports[i] = cursor.blob(8193);
  for (std::size_t i = 0; i < nt; ++i) timings[i] = cursor.blob(4097);
  for (std::size_t i = 0; i < ne; ++i) exports[i] = cursor.blob(2049);
  if (!cursor.complete()) return std::unexpected(Error::InvalidArtifact);
  const auto config = strategy::decode_config_v3(config_bytes);
  auto intent = run_v4::decode_intent(intent_bytes);
  if (!config || !intent) return std::unexpected(Error::InvalidArtifact);
  return run_v4::RequestV4::create(
      {id, created}, *config, std::move(*intent),
      {profile, std::span(reports).first(static_cast<std::size_t>(nr)),
       std::span(timings).first(static_cast<std::size_t>(nt)),
       std::span(exports).first(static_cast<std::size_t>(ne))},
      now);
}
template <typename T>
std::string dto(const std::expected<T, Error>& value) {
  if (!value) return std::string(error_label(value.error()));
  const auto bytes = run_v4::serialize_value(*value);
  if (!bytes) return "invalid_artifact";
  auto out = "ok\t" + hex(*bytes);
  if constexpr (requires { value->validate(); })
    out += value->validate() ? "\tvalid" : "\tinvalid";
  return out;
}
inline std::string packet(run_v4::RequestV4 value) {
  // Copy/move after input buffers have been destroyed. Assignment is exercised
  // too, with no borrowed internals retained by the request.
  auto copy = value;
  auto moved = std::move(copy);
  value = moved;
  auto bytes = value.to_bytes();
  auto policy = assessment::serialize_value(value.policy());
  auto intent = run_v4::serialize_value(value.intent());
  auto baseline = value.semantics(strategy::Composition::Baseline);
  auto composed = value.semantics(strategy::Composition::ComposedExact);
  if (!bytes || !policy || !intent || !baseline || !composed)
    return "invalid_artifact";
  std::string report_facts;
  for (const auto& report : value.reports()) report_facts += ":" + hex(report);
  return "ok\t" + hex(*bytes) + "\t" + hex(value.profile()) + "\t" +
         std::to_string(value.reports().size()) + report_facts + "\t" +
         std::string(value.request_id()) + "\t" +
         std::to_string(value.created_at()) + "\t" +
         std::string(strategy::label(value.composition_requested())) + "\t" +
         std::string(value.config_sha256()) + "\t" + hex(*policy) + "\t" +
         hex(*intent) + "\t" + std::string(strategy::label(*baseline)) + "\t" +
         std::string(strategy::label(*composed));
}
inline std::size_t operation_cap(std::string_view op) {
  if (op == "request") return 8 + run_v4::max_request_bytes + 1;
  if (op == "create") return 65536;
  if (op == "mutate") return 9 + run::max_intent_bytes + 1;
  return run::max_intent_bytes + 1;
}
inline std::string execute(std::string_view op, std::string_view payload) {
  if (payload.size() > operation_cap(op) ||
      std::ranges::find(operations, op) == operations.end())
    return "invalid_artifact";
  // Exact-sized allocation removes std::string capacity/terminator masking
  // from parser sanitizer evidence. No pointer/view is retained after reset.
  auto storage = std::make_unique_for_overwrite<char[]>(payload.size());
  std::ranges::copy(payload, storage.get());
  std::string_view bytes{storage.get(), payload.size()};
  if (op == "intent") {
    auto value = run_v4::IntentV2::parse(bytes);
    storage.reset();
    return dto(value);
  }
  if (op == "intent_dto") {
    auto value = run_v4::decode_intent(bytes);
    storage.reset();
    return dto(value);
  }
  if (op == "costs") {
    auto value = run_v4::decode_costs(bytes);
    storage.reset();
    return dto(value);
  }
  if (op == "mutate") {
    auto value = mutate(bytes);
    storage.reset();
    return dto(value);
  }
  if (op == "request") {
    Cursor cursor{bytes};
    const auto now = cursor.number(8);
    if (!cursor.okay) return "invalid_artifact";
    auto value = run_v4::RequestV4::parse(bytes.substr(cursor.offset), now);
    storage.reset();
    return value ? packet(std::move(*value))
                 : std::string(error_label(value.error()));
  }
  if (op == "create") {
    auto encoded = create(bytes);
    storage.reset();
    return encoded ? "ok\t" + hex(*encoded)
                   : std::string(error_label(encoded.error()));
  }
#define AKAVION_DRIVER_SCALAR(NAME, TYPE)                    \
  if (op == (NAME)) {                                        \
    auto value = run_v4::decode_request_scalar<TYPE>(bytes); \
    storage.reset();                                         \
    return dto(value);                                       \
  }
  AKAVION_DRIVER_SCALAR("RequestSchemaV4", run_v4::RequestSchemaV4)
  AKAVION_DRIVER_SCALAR("IntentSchemaV2", run_v4::IntentSchemaV2)
  AKAVION_DRIVER_SCALAR("ForecastModeV4", run_v4::ForecastModeV4)
  AKAVION_DRIVER_SCALAR("Start", run::Start)
  AKAVION_DRIVER_SCALAR("CostScope", run::CostScope)
#undef AKAVION_DRIVER_SCALAR
  return "invalid_artifact";
}
inline std::string reply(std::string_view frame) {
  const auto tab = frame.find('\t');
  if (tab == std::string_view::npos) return "invalid_artifact";
  const auto op = frame.substr(0, tab), encoded = frame.substr(tab + 1);
  if (encoded.size() / 2 > operation_cap(op)) return "invalid_artifact";
  auto payload = unhex(encoded);
  return payload ? execute(op, *payload) : "invalid_artifact";
}
}  // namespace akavion::protocol::m2f2_test
