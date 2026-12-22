#pragma once
#include <charconv>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include "akavion/protocol/telemetry.h"
// Test transport uses the codec's existing UTF-8 predicate, without exposing
// Glaze or its private template metadata through this test support header.
namespace akavion::protocol::telemetry::detail {
[[nodiscard]] bool utf8(std::string_view);
}
namespace telemetry_test {
namespace t = akavion::protocol::telemetry;
using akavion::protocol::Error;
inline constexpr std::size_t max_argument = 262145, max_frame = 4194304;
inline std::string hex(std::string_view bytes) {
  constexpr std::string_view h = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (char raw : bytes) {
    const auto c = static_cast<unsigned char>(raw);
    out += h[c >> 4U];
    out += h[c & 15U];
  }
  return out;
}
inline std::optional<std::string> unhex(std::string_view bytes) {
  if (bytes.size() % 2 || bytes.size() / 2 > max_argument) return {};
  std::string out;
  auto digit = [](char c) {
    return c >= '0' && c <= '9'   ? c - '0'
           : c >= 'a' && c <= 'f' ? c - 'a' + 10
                                  : -1;
  };
  for (std::size_t i = 0; i < bytes.size(); i += 2) {
    auto a = digit(bytes[i]), b = digit(bytes[i + 1]);
    if (a < 0 || b < 0) return {};
    out += static_cast<char>(a * 16 + b);
  }
  return out;
}
inline std::string result(std::expected<std::string, Error> value) {
  return value ? "ok\t" + hex(*value)
               : std::string(akavion::protocol::error_label(value.error()));
}
template <typename T>
std::string dto(std::expected<T, Error> value) {
  if (!value) return std::string(akavion::protocol::error_label(value.error()));
  return result(t::serialize_value(*value));
}
template <typename E>
std::string unit(std::expected<void, E> value) {
  if (value) return "ok";
  if constexpr (std::same_as<E, Error>)
    return std::string(akavion::protocol::error_label(value.error()));
  else
    return std::string(t::label(value.error()));
}
inline std::optional<std::uint64_t> integer(std::string_view bytes) {
  // Rust str::parse::<u64> permits one leading plus in transport arguments.
  if (bytes.starts_with('+')) bytes.remove_prefix(1);
  if (bytes.empty()) return {};
  std::uint64_t value{};
  auto p = std::from_chars(bytes.data(), bytes.data() + bytes.size(), value);
  if (p.ec != std::errc{} || p.ptr != bytes.data() + bytes.size()) return {};
  return value;
}
inline std::expected<t::RunEvent, Error> contextual(std::string_view bytes) {
  auto b = t::EventBatch::parse(bytes);
  if (!b || b->records.empty()) return std::unexpected(Error::InvalidArtifact);
  return b->records[0];
}
}  // namespace telemetry_test
