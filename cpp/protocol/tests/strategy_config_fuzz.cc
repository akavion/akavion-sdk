#include <cstddef>
#include <cstdint>

#include "strategy_config_operations.h"
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data,
                                      std::size_t size) {
  try {
    // Empty input performs no dispatch. A selector-only seed dispatches the
    // empty payload, which each API refuses with a sanitized result.
    if (size == 0 || size > 4106) return 0;
    const std::string_view bytes{reinterpret_cast<const char*>(data + 1),
                                 size - 1};
    const auto op =
        m2e2_test::operations[data[0] % m2e2_test::operations.size()];
    const auto first = m2e2_test::operation({op, bytes});
    m2e2_test::check(first == m2e2_test::operation({op, bytes}));
    return 0;
  } catch (...) {
    std::abort();
  }
}
