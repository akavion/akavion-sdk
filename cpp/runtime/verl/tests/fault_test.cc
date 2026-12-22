// Deterministic allocation-fault ABI test, proposed for the next released slot.
#include <array>
#include <cstddef>
#include <cstdlib>
#include <new>

#include "c_api.h"

namespace {
std::ptrdiff_t fail_after = -1;
}
void* operator new(std::size_t size) {
  if (fail_after == 0) throw std::bad_alloc();
  if (fail_after > 0) --fail_after;
  if (auto* allocation = std::malloc(size == 0 ? 1 : size)) return allocation;
  throw std::bad_alloc();
}
void operator delete(void* allocation) noexcept { std::free(allocation); }
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete[](void* allocation) noexcept {
  ::operator delete(allocation);
}
int main() {
  constexpr char input[] =
      R"({"schema":"sanitized-public-fixture-with-allocation","unexpected":0})";
  for (std::ptrdiff_t failure = 0; failure < 64; ++failure) {
    std::array<char, 4096> output{};
    std::size_t length{};
    fail_after = failure;
    const auto result = akavion_verl_admit_v1(
        input, sizeof(input) - 1, output.data(), output.size(), &length);
    fail_after = -1;
    if (result != 0 && result != 3) return 1;
    if (result == 3 && (length != 0 || output[0] != '\0')) return 1;
  }
}
