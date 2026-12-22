// Development-only bounded M2e1 public configuration API driver.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>

#include "akavion/protocol/configuration.h"
#include "akavion/protocol/strategy_reference.h"
#include "configuration_mutation.h"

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
  const auto encoded = serialize_value(*result);
  if (!encoded) return "invalid_artifact";
  auto out = "ok\t" + encode_hex(*encoded);
  if constexpr (requires { result->validate(); })
    out += result->validate() ? "\tvalid" : "\tinvalid";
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
  if (op == "configuration_mutate") return dto(m2e1_test::mutate(bytes));
  if (op == "strategy_ref_construct") return dto(m2e1_test::reference(bytes));
  if (op == "configuration") return dto(run_v4::configuration(bytes));
  if (op == "configuration_dto") return dto(run_v4::decode_value(bytes));
  if (op == "strategy_ref") return dto(strategy::decode_reference(bytes));
  if (op == "strategy_OnUnavailable")
    return dto(strategy::decode_scalar<strategy::OnUnavailable>(bytes));
  if (op == "strategy_VersionState")
    return dto(strategy::decode_scalar<strategy::VersionState>(bytes));
  if (op == "strategy_VersionAction")
    return dto(strategy::decode_scalar<strategy::VersionAction>(bytes));
  if (op == "strategy_default")
    return dto(std::expected<strategy::OnUnavailable, Error>{
        strategy::OnUnavailable{}});
  if (op == "selector") {
    auto value = strategy::QualifiedStrategyName::parse(bytes);
    storage.reset();
    if (!value) return "invalid_artifact";
    const auto copy = *value;
    const auto moved = std::move(*value);
    if (copy != moved) return "invalid_artifact";
    return "ok\t" + encode_hex(moved.display()) + "\t" +
           std::string(moved.org()) + " " + std::string(moved.name()) + " " +
           std::to_string(moved.version());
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
    std::cerr << "m2e1_configuration_driver_failure\n";
    return 1;
  }
}
