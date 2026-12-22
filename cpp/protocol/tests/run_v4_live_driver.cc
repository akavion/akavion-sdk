// Development-only bounded M2f1 live/counter/value public API driver.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>

#include "akavion/protocol/run_v4_live.h"
#include "run_v4_live_mutation.h"

namespace {
using namespace akavion::protocol;
std::optional<std::string> decode_hex(std::string_view text) {
  if (text.size() % 2 != 0) return std::nullopt;
  const auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  std::string result;
  for (std::size_t i = 0; i < text.size(); i += 2) {
    const auto hi = digit(text[i]), lo = digit(text[i + 1]);
    if (hi < 0 || lo < 0) return std::nullopt;
    result += static_cast<char>(hi * 16 + lo);
  }
  return result;
}
std::string encode_hex(std::string_view bytes) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string result;
  for (auto c : bytes) {
    const auto b = static_cast<unsigned char>(c);
    result += digits[b >> 4];
    result += digits[b & 15];
  }
  return result;
}

template <typename T>
std::string dto(const std::expected<T, akavion::protocol::Error>& result) {
  if (!result) return "invalid_artifact";
  const auto encoded = run_v4::serialize_value(*result);
  if (!encoded) return "invalid_artifact";
  auto out = "ok\t" + encode_hex(*encoded);
  if constexpr (requires { result->validate(); })
    out += result->validate() ? "\tvalid" : "\tinvalid";
  if constexpr (std::same_as<T, run_v4::LiveV2>) {
    auto artifact = result->to_bytes();
    out += "\t" + (artifact ? encode_hex(*artifact) : "-");
  }
  return out;
}
std::string reply(std::string_view frame) {
  const auto tab = frame.find('\t');
  if (tab == std::string_view::npos) return "invalid_artifact";
  const auto op = frame.substr(0, tab);
  const auto payload = decode_hex(frame.substr(tab + 1));
  if (!payload) return "invalid_artifact";
  auto storage = std::make_unique_for_overwrite<char[]>(payload->size());
  std::ranges::copy(*payload, storage.get());
  const std::string_view bytes{storage.get(), payload->size()};
  if (op == "m2f1_live") {
    auto v = run_v4::LiveV2::parse(bytes);
    storage.reset();
    return dto(v);
  }
  if (op == "m2f1_live_dto") {
    auto v = run_v4::decode_value<run_v4::LiveV2>(bytes);
    storage.reset();
    return dto(v);
  }
  if (op == "m2f1_counters") {
    auto v = run_v4::decode_value<run_v4::ComposedCounters>(bytes);
    storage.reset();
    return dto(v);
  }
  if (op == "m2f1_counts") {
    auto v = run_v4::decode_value<run_v4::ReasonCounts>(bytes);
    storage.reset();
    return dto(v);
  }
  if (op == "m2f1_mutate") {
    auto v = m2f1_test::mutate(bytes);
    storage.reset();
    return dto(v);
  }
  if (op == "m2f1_LiveSchemaV2") {
    auto v = run_v4::decode_scalar<run_v4::LiveSchemaV2>(bytes);
    storage.reset();
    return dto(v);
  }
  if (op == "m2f1_LiveScopeV2") {
    auto v = run_v4::decode_scalar<run_v4::LiveScopeV2>(bytes);
    storage.reset();
    return dto(v);
  }
  if (op == "m2f1_CoverageReason") {
    auto v = run_v4::decode_scalar<run_v4::CoverageReason>(bytes);
    storage.reset();
    return dto(v);
  }
  if (op == "m2f1_Source") {
    auto v = run_v4::decode_scalar<run::Source>(bytes);
    storage.reset();
    return dto(v);
  }
  if (op == "m2f1_Validation") {
    auto v = run_v4::decode_scalar<run::Validation>(bytes);
    storage.reset();
    return dto(v);
  }
  return "invalid_artifact";
}
}  // namespace
int main() {
  try {
    std::string frame;
    char byte{};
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
    std::cerr << "m2f1_live_driver_failure\n";
    return 1;
  }
}
