// Development transport only; these caps are not check_profile_link API limits.
#include <array>
#include <cstddef>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

#include "akavion/protocol/execution_profile_link.h"
namespace {
constexpr std::size_t max_input = 1048576;
constexpr std::size_t max_frame = 6 * max_input + 64;  // Includes final LF.
std::optional<std::string> unhex(std::string_view hex) {
  if (hex.size() % 2 != 0 || hex.size() / 2 > max_input) return {};
  const auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  std::string result(hex.size() / 2, '\0');
  for (std::size_t i = 0; i < result.size(); ++i) {
    const auto a = digit(hex[2 * i]), b = digit(hex[2 * i + 1]);
    if (a < 0 || b < 0) return {};
    result[i] = static_cast<char>(a * 16 + b);
  }
  return result;
}
std::string_view reply(std::string_view frame) {
  std::array<std::string, 3> inputs;
  if (!frame.starts_with("check\t")) return "transport_invalid";
  frame.remove_prefix(6);
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto tab = frame.find('\t');
    if ((i != 2 && tab == std::string_view::npos) ||
        (i == 2 && tab != std::string_view::npos))
      return "transport_invalid";
    auto bytes = unhex(frame.substr(0, tab));
    if (!bytes) return "transport_invalid";
    inputs[i] = std::move(*bytes);
    if (i != 2) frame.remove_prefix(tab + 1);
  }
  const auto result = akavion::protocol::execution::check_profile_link(
      inputs[0], inputs[1], inputs[2]);
  return result ? "ok" : akavion::protocol::error_label(result.error());
}
}  // namespace
int main() {
  try {
    for (;;) {
      std::string frame;
      bool complete = false;
      char c{};
      while (frame.size() <= max_frame && std::cin.get(c)) {
        frame += c;
        if (c == '\n') {
          complete = true;
          break;
        }
      }
      if (frame.empty()) break;
      if (!complete || frame.size() > max_frame) {
        std::cout << "transport_invalid\n";
        break;  // Never reinterpret an over-frame suffix as another request.
      }
      frame.pop_back();
      std::cout << reply(frame) << '\n';
    }
    std::cout.flush();
    if (std::cin.bad() || !std::cout) return 2;
    return 0;
  } catch (...) {
    std::cerr << "m2g5_profile_link_driver_failure\n";
    return 2;
  }
}
