// Bounded parser/ownership properties; independent Rust parity is checked by
// replaying retained inputs through the differential driver.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

#include "akavion/protocol/legacy_request.h"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data,
                                      std::size_t size) {
  try {
    if (size > 8193) return 0;
    constexpr std::uint64_t now = 1800000000;
    const auto bytes =
        size == 0 ? std::string_view{}
                  : std::string_view(reinterpret_cast<const char*>(data), size);
    const auto request = akavion::protocol::legacy::Request::parse(bytes, now);
    if (request) {
      if (request->original_bytes() != bytes) std::abort();
      const auto compact = request->value_bytes();
      if (!compact) std::abort();
      const auto copy =
          akavion::protocol::legacy::Request::parse(*compact, now);
      if (!copy || copy->value_bytes() != compact || !copy->validate(now))
        std::abort();
    }
    return 0;
  } catch (...) {
    // No exception crosses the C boundary or discloses input diagnostics.
    std::abort();
  }
}
