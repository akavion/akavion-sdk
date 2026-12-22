// Test-only allocation injection. Standard allocator stays in unit/driver.
// Aligned allocations and OpenSSL/provider/OS faults are outside this domain.
#include <cstdlib>
#include <fstream>
#include <new>
#include <optional>
#include <stdexcept>

#include "akavion/protocol/telemetry.h"
namespace faults {
thread_local std::optional<std::size_t> remaining;
thread_local std::size_t caught{};
}  // namespace faults
void* operator new(std::size_t n) {
  if (faults::remaining) {
    if (*faults::remaining == 0) throw std::bad_alloc{};
    --*faults::remaining;
  }
  if (void* p = std::malloc(n == 0 ? 1 : n)) return p;
  throw std::bad_alloc{};
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
namespace t = akavion::protocol::telemetry;
namespace {
void check(bool b) {
  if (!b) throw std::runtime_error("telemetry_fault_check_failed");
}
struct Scope {
  explicit Scope(std::size_t n) { faults::remaining = n; }
  ~Scope() { faults::remaining.reset(); }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
};
template <typename F>
void checkpoints(F operation) {
  bool done = false;
  for (std::size_t n = 0; n < 4096; ++n) {
    try {
      const Scope scope(n);
      done = operation();
    } catch (const std::bad_alloc&) {
      ++faults::caught;
    }
    if (done) break;
  }
  check(done);
}
std::string load(const std::string& path) {
  std::ifstream f(path);
  check(f.good());
  return {std::istreambuf_iterator<char>(f), {}};
}
}  // namespace
int main(int argc, char** argv) {
  try {
    check(argc == 2);
    const std::string dir = argv[1];
    const auto bytes = load(dir + "/batch.reordered.valid.json");
    auto batch = t::EventBatch::parse(bytes);
    check(batch.has_value());
    const auto snapshot = *batch;
    checkpoints([&] { return t::EventBatch::parse(bytes).has_value(); });
    checkpoints([&] { return batch->canonical_bytes().has_value(); });
    checkpoints([&] { return batch->records[0].digest().has_value(); });
    checkpoints([&] {
      auto copy = *batch;
      copy.records.push_back(copy.records.front());
      return copy.records.size() == snapshot.records.size() + 1 &&
             copy.records.back() == snapshot.records.front();
    });
    check(*batch == snapshot);
    check(faults::caught > 0);
    // Failed allocation must leave the validated string owner and source event
    // readable; mutable DTO assignment offers only standard-library guarantees.
    auto id = t::MetricId::parse("custom.score");
    check(id.has_value());
    checkpoints([&] {
      auto copy = *id;
      copy = *t::MetricId::parse("custom.other");
      return copy.as_str() == "custom.other" && id->as_str() == "custom.score";
    });
    check(id->as_str() == "custom.score");
    return 0;
  } catch (...) {
    return 1;
  }
}
