// Development-only bounded M2d1 public profile API driver.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "akavion/protocol/profile.h"
namespace {
using namespace akavion::protocol::profile;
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
std::string summary_reply(const PublicSummary& value,
                          std::string_view original) {
  const auto out = value.value_bytes();
  if (!out) return "invalid_artifact";
  return "ok\t" + encode_hex(*out) + "\t" + encode_hex(original) + "\t" +
         std::string(value.schema()) + " " +
         std::string(label(value.framework())) + " " +
         std::string(label(value.runtime())) + " " +
         std::to_string(value.created_at()) + " " +
         (std::holds_alternative<ProfileSummary>(value.value()) ? "disposable"
                                                                : "productive");
}
std::string reply(std::string_view frame) {
  const auto tab = frame.find('\t');
  if (tab == std::string_view::npos) return "invalid_artifact";
  const auto op = frame.substr(0, tab);
  const auto payload = decode_hex(frame.substr(tab + 1));
  if (!payload) return "invalid_artifact";
  // Exact allocation puts an ASan redzone at the input boundary.
  const auto storage = std::make_unique_for_overwrite<char[]>(payload->size());
  std::ranges::copy(*payload, storage.get());
  const std::string_view bytes{storage.get(), payload->size()};
  if (op == "profile_artifact" || op == "profile_into") {
    auto artifact = ProfileArtifact::parse(bytes);
    if (!artifact) return "invalid_artifact";
    const auto original = std::string(artifact->bytes());
    if (op == "profile_into")
      return summary_reply(std::move(*artifact).into_summary(), original);
    return summary_reply(artifact->summary(), original);
  }
  if (op == "profile_v1") {
    auto value = ProfileSummary::parse(bytes);
    return value ? summary_reply(PublicSummary(std::move(*value)), {})
                 : "invalid_artifact";
  }
  if (op == "profile_v2") {
    auto value = ProfileSummaryV2::parse(bytes);
    return value ? summary_reply(PublicSummary(std::move(*value)), {})
                 : "invalid_artifact";
  }
  const auto dto = [&](const auto& value) -> std::string {
    if (!value) return "invalid_artifact";
    const auto out = serialize_value(*value);
    if (!out) return "invalid_artifact";
    return "ok\t" + encode_hex(*out) + "\t" +
           (value->validate() ? "valid" : "invalid");
  };
  if (op == "profile_dto_v1") return dto(decode_value_v1(bytes));
  if (op == "profile_dto_v2") return dto(decode_value_v2(bytes));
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
    std::cerr << "m2d_profile_driver_failure\n";
    return 1;
  }
}
