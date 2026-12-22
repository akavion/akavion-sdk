// Development-only bounded synthetic driver; never a production frontend.
#include <algorithm>
#include <iostream>
#include <memory>
#include <optional>

#include "strategy_config_operations.h"
namespace {
std::optional<std::string> unhex(std::string_view text) {
  if (text.size() % 2 != 0) return std::nullopt;
  const auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  std::string out;
  for (std::size_t i = 0; i < text.size(); i += 2) {
    const auto hi = digit(text[i]), lo = digit(text[i + 1]);
    if (hi < 0 || lo < 0) return std::nullopt;
    out += static_cast<char>(hi * 16 + lo);
  }
  return out;
}
std::string reply(std::string_view frame) {
  const auto tab = frame.find('\t');
  if (tab == std::string_view::npos) return "invalid_artifact";
  const auto bytes = unhex(frame.substr(tab + 1));
  if (!bytes) return "invalid_artifact";
  // A non-NUL-terminated exact allocation exercises input-view bounds.
  auto storage = std::make_unique_for_overwrite<char[]>(bytes->size());
  std::ranges::copy(*bytes, storage.get());
  return m2e2_test::operation(
      {frame.substr(0, tab), {storage.get(), bytes->size()}});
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
    std::cerr << "m2e2_strategy_driver_failure\n";
    return 1;
  }
}
