#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string_view>

#include "akavion/protocol/legacy_response.h"
#include "m2c_fixture.h"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data,
                                      std::size_t size) {
  if (size > 8193) return 0;
  try {
    const auto storage = std::make_unique_for_overwrite<char[]>(size);
    std::copy_n(reinterpret_cast<const char*>(data), size, storage.get());
    const auto result = akavion::protocol::legacy::check_response(
        m2c_test::request, {storage.get(), size}, 1800000000);
    if (result) {
      const auto bytes = result->value_bytes();
      if (!bytes) std::abort();
      const auto exact = std::make_unique_for_overwrite<char[]>(bytes->size());
      std::ranges::copy(*bytes, exact.get());
      const auto again = akavion::protocol::legacy::check_response(
          m2c_test::request, {exact.get(), bytes->size()}, 1800000000);
      if (!again || again->value_bytes() != bytes) std::abort();
    }
  } catch (...) {
    std::abort();
  }
  return 0;
}
