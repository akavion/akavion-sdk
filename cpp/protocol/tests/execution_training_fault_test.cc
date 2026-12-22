// Ordinary allocation/copy/move/cleanup tests, separate executable.
#include <array>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>

#include "akavion/protocol/execution_training.h"
// Reviewed M2g1/M2g2 test-only pattern. malloc/free replacement weakens ASan
// new/delete mismatch detection HERE. Ordinary unit/driver keep standard new.
// Not a custom production allocator; aligned allocations, malloc inside Glaze/
// libc++/crypto/provider, OS faults and allocator-internal paths aren't
// injected.
namespace allocation_failure {
thread_local std::optional<std::size_t> remaining;
thread_local bool counting{};
thread_local std::size_t attempts{};
}  // namespace allocation_failure
void* operator new(std::size_t size) {
  if (allocation_failure::counting) ++allocation_failure::attempts;
  if (allocation_failure::remaining) {
    if (*allocation_failure::remaining == 0) throw std::bad_alloc{};
    --*allocation_failure::remaining;
  }
  if (void* memory = std::malloc(size == 0 ? 1 : size)) return memory;
  throw std::bad_alloc{};
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete[](void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }
void operator delete[](void* memory, std::size_t) noexcept {
  std::free(memory);
}
namespace p = akavion::protocol;
namespace e = p::execution;
namespace {
void require(bool value) {
  if (!value) throw std::runtime_error("m2g4_training_fault_failure");
}
struct FaultScope {
  explicit FaultScope(std::size_t budget) {
    allocation_failure::remaining = budget;
  }
  ~FaultScope() { allocation_failure::remaining.reset(); }
  FaultScope(const FaultScope&) = delete;
  FaultScope& operator=(const FaultScope&) = delete;
};
template <typename Op>
std::size_t count(Op operation) {
  allocation_failure::attempts = 0;
  allocation_failure::counting = true;
  try {
    operation();
  } catch (...) {
    allocation_failure::counting = false;
    throw;
  }
  allocation_failure::counting = false;
  require(allocation_failure::attempts < 16384);
  return allocation_failure::attempts;
}
template <typename Op, typename After>
void checkpoints(Op operation, After after) {
  const auto complete = count(operation);
  require(complete > 0);
  std::size_t escaped = 0;
  for (std::size_t budget = 0; budget <= complete; ++budget) {
    try {
      const FaultScope fault(budget);
      operation();
    } catch (const std::bad_alloc&) {
      ++escaped;
    }
    after();
  }
  require(escaped > 0);
  std::cout << "checkpoints=" << complete << " bad_alloc=" << escaped << '\n';
}
}  // namespace
int main(int argc, char** argv) {
  try {
    require(argc == 2);
    std::ifstream file(
        std::string(argv[1]) +
            "/synthetic/historical-refusal.from-R-review-test.json",
        std::ios::binary);
    require(file.good());
    const std::string bytes{std::istreambuf_iterator<char>{file},
                            std::istreambuf_iterator<char>{}};
    auto decoded = e::decode_training_record_v2(bytes);
    require(decoded.has_value());
    auto source = *decoded;
    // Force ordinary string allocations; synthetic only. No campaign inputs.
    source.schema.assign(256, 's');
    source.runtime_version.assign(256, 'r');
    source.reason = std::string(256, 'x');
    source.transitive_imports.assign(256, 't');
    const auto original = e::serialize_value(source);
    require(original.has_value());
    checkpoints(
        [&] {
          auto copy = source;
          copy.schema
              .clear();  // Mutation of the copy must not affect source custody.
        },
        [&] { require(e::serialize_value(source) == original); });
    const auto complete = count([&] {
      e::TrainingRecord target;
      target = source;
    });
    require(complete > 0);
    std::size_t assignment_failures = 0;
    for (std::size_t budget = 0; budget <= complete; ++budget) {
      e::TrainingRecord target;
      try {
        const FaultScope fault(budget);
        target = source;
      } catch (const std::bad_alloc&) {
        ++assignment_failures;
      }
      // Partial field assignment allowed. Assert safety/recovery/source
      // custody, not a nonexistent Rust-like whole-object strong assignment
      // guarantee.
      require(e::serialize_value(target).has_value());
      require(e::serialize_value(source) == original);
      target = source;
      require(target == source);
    }
    require(assignment_failures > 0);
    checkpoints(
        [&] {
          const auto result = e::decode_training_record_v2(bytes);
          (void)result;
        },
        [&] { require(e::decode_training_record_v2(bytes).has_value()); });
    checkpoints(
        [&] {
          const auto result = e::serialize_value(source);
          (void)result;
        },
        [&] { require(e::serialize_value(source) == original); });
    auto copy = source;
    {
      const FaultScope fault(0);
      auto moved = std::move(copy);
      copy = std::move(moved);
    }
    require(copy == source);
    // No borrowed views are retained across move/assignment/destruction.
    std::cout << "assignment_bad_alloc=" << assignment_failures << '\n';
    std::cout << "m2g4_training_ordinary_allocation_checkpoints_ok\n";
  } catch (...) {
    allocation_failure::remaining.reset();
    allocation_failure::counting = false;
    std::cerr << "m2g4_training_fault_failure\n";
    return 2;
  }
}
