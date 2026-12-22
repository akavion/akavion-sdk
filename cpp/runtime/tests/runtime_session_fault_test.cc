// Deterministic allocation/effect failures, not an input campaign.
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <new>
#include <stdexcept>

#include "akavion/runtime/runtime_admission.h"

// Test-only wrapper allocator, following existing protocol fault executables.
// It weakens ASan new/delete-family mismatch checking in this executable;
// ordinary unit/differential drivers keep their normal allocator. OpenSSL
// provider allocation faults are not injected.
namespace fault {
thread_local bool allocation{};
}
void* operator new(std::size_t n) {
  if (fault::allocation) throw std::bad_alloc{};
  if (void* p = std::malloc(n == 0 ? 1 : n)) return p;
  throw std::bad_alloc{};
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
namespace r = akavion::runtime;
namespace {
void require(bool okay, const char* why) {
  if (!okay) throw std::runtime_error(why);
}
struct AllocationFailure {
  AllocationFailure() { fault::allocation = true; }
  ~AllocationFailure() { fault::allocation = false; }
  AllocationFailure(const AllocationFailure&) = delete;
  AllocationFailure& operator=(const AllocationFailure&) = delete;
};
std::string read(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  require(in.good(), "fixture read");
  return {std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
}
class Storage final : public r::AdmissionStorage {
 public:
  std::map<std::string, std::string> files;
  std::vector<std::string> calls;
  std::size_t fail_at{}, throw_at{};
  r::Result<void> tick(std::string path) {
    calls.push_back(std::move(path));
    if (calls.size() == fail_at) return r::fail("pilot_io");
    if (calls.size() == throw_at)
      throw std::runtime_error("test-only storage exception");
    return {};
  }
  r::Result<void> private_dir(std::string_view path) override {
    return tick("private:" + std::string(path));
  }
  r::Result<void> mkdir_private(std::string_view path) override {
    return tick("mkdir:" + std::string(path));
  }
  r::Result<void> create_private(std::string_view path,
                                 std::string_view bytes) override {
    auto r = tick("create:" + std::string(path));
    if (!r) return r;
    if (!files.emplace(std::string(path), bytes).second)
      return r::fail("pilot_io");
    return {};
  }
};
}  // namespace
int main(int argc, char** argv) try {
  require(argc == 2, "fixture root");
  auto state =
      r::Session::checked(8, 2, r::Strategy::Baseline,
                          {std::string(64, 'a'), "test", "abi3-py311"}, 10);
  require(state.has_value(), "session");
  r::Prefix prefix{1, 1, false, std::string(128, 's'), std::string(128, 'e'),
                   0, 0};
  const r::Begin begin{0, 8, 8, 1, std::move(prefix)};
  bool caught = false;
  try {
    const AllocationFailure inject;
    require(state->begin(begin).has_value(),
            "begin without allocation failure");
  } catch (const std::bad_alloc&) {
    caught = true;
  }
  require(caught, "begin actually allocates under poison latch");
  require(!state->step_begin(0), "caught allocation cannot resume");
  require(!state->pre_optimizer(0), "caught allocation cannot reach optimizer");
  require(state->snapshot() == std::pair<std::uint64_t, bool>{0, false},
          "ready refusal snapshot");
  const std::string root =
      std::string(argv[1]) + "/cpp/protocol/tests/fixtures/m2g1/";
  r::AdmissionInputs input{
      read(root + "assessment-request.direct-no-evidence.synthetic.v4.json"),
      read(root + "run-response.direct-no-evidence.synthetic.v4.json"),
      read(root + "profile-local.direct-no-evidence.synthetic.v3.json"),
      read(root + "configuration.direct-no-evidence.synthetic.v1.json"),
      std::string(64, 'c'),
      std::string(64, 'e'),
      "/run",
      "/profile",
      1};
  auto local =
      r::execution::ProductiveProfileBindingV3::parse(input.local_profile);
  require(local.has_value(), "profile fixture");
  const r::HostIdentity host{local->native.build_identity, "0.8.0"};
  const r::HostClock clock{1800000000};
  for (std::size_t at = 1; at <= 6; ++at) {
    Storage storage;
    storage.fail_at = at;
    auto admitted = r::admit_in_process(input, host, clock, storage);
    require(!admitted, "storage failure yields no session");
    require(storage.calls.size() == at, "stop at first storage failure");
    require(storage.files.contains("/profile/training-claims/" +
                                   std::string(32, 'a') + ".json") == (at >= 5),
            "claim custody after failure");
    require(storage.files.contains("/run/manifest.json") == (at >= 6),
            "manifest custody after failure");
    if (at >= 5) {
      storage.fail_at = 0;
      auto repeated = r::admit_in_process(input, host, clock, storage);
      require(!repeated &&
                  repeated.error().code == "run_already_claimed_or_claim_io",
              "failed publication still consumes claim");
    }
  }
  {
    Storage storage;
    storage.throw_at = 6;
    caught = false;
    try {
      require(r::admit_in_process(input, host, clock, storage).has_value(),
              "admission without storage exception");
    } catch (const std::runtime_error&) {
      caught = true;
    }
    require(caught && storage.files.size() == 2,
            "exception retains claim and manifest");
    auto repeated = r::admit_in_process(input, host, clock, storage);
    require(
        !repeated && repeated.error().code == "run_already_claimed_or_claim_io",
        "exception never releases claim");
  }
  {
    Storage storage;
    auto admitted = r::admit_in_process(input, host, clock, storage);
    require(admitted && storage.files.size() == 3,
            "all custody before session");
    require(storage.calls ==
                std::vector<std::string>{"private:/run", "private:/profile",
                                         "mkdir:/profile/training-claims",
                                         "create:/profile/training-claims/" +
                                             std::string(32, 'a') + ".json",
                                         "create:/run/manifest.json",
                                         "create:/run/checked-run-audit.json"},
            "exact effect order");
    require(admitted->session.strategy() == "composed_exact",
            "direct composition applied completely");
  }
  std::cout << "runtime exception and storage-boundary tests passed\n";
} catch (...) {
  std::cerr << "runtime test failed with a native exception\n";
  return 1;
}
