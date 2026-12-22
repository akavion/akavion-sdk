// Ordinary deterministic wrapper-allocation tests, not an input campaign.
#include <array>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "akavion/protocol/crypto.h"
#include "akavion/protocol/execution_records.h"

// Existing M2g1 test-only new/delete injection pattern; no provider edits.
// LIMIT: this malloc/free-based replacement weakens ASan new/delete mismatch
// detection in this isolated executable. Malloc-level checks remain; the
// separate ordinary differential driver retains its normal allocator. These
// sampled C++ allocation checkpoints do not inject OpenSSL malloc/provider
// faults.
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
  if (!value) throw std::runtime_error("m2g2_allocation_test_failure");
}
std::string read(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("m2g2_fixture_unavailable");
  return {std::istreambuf_iterator<char>{stream},
          std::istreambuf_iterator<char>{}};
}
struct FaultScope {
  explicit FaultScope(std::size_t budget) {
    allocation_failure::remaining = budget;
  }
  ~FaultScope() { allocation_failure::remaining.reset(); }
  FaultScope(const FaultScope&) = delete;
  FaultScope& operator=(const FaultScope&) = delete;
};
template <typename Operation>
std::size_t count_allocations(Operation operation) {
  allocation_failure::attempts = 0;
  allocation_failure::counting = true;
  try {
    operation();
  } catch (...) {
    allocation_failure::counting = false;
    throw;
  }
  allocation_failure::counting = false;
  return allocation_failure::attempts;
}
template <typename Operation>
void expect_sanitized_boundary(Operation operation) {
  int exit_code = 0;
  std::string_view diagnostic;
  try {
    const FaultScope inject(0);
    operation();
  } catch (const std::bad_alloc&) {
    // Same fixed failure label/nonzero policy as the development driver.
    exit_code = 2;
    diagnostic = "m2g2_execution_records_driver_failure";
  }
  require(exit_code == 2 &&
          diagnostic == "m2g2_execution_records_driver_failure");
}
void require_error(const std::expected<void, p::Error>& result,
                   p::Error error) {
  require(!result && result.error() == error);
}
void crypto_wrapper_refusals(std::string_view profile) {
  std::expected<p::crypto::Digest, p::crypto::Error> digest;
  {
    const FaultScope inject(0);
    digest = p::crypto::sha256(
        {reinterpret_cast<const std::uint8_t*>(profile.data()),
         profile.size()});
  }
  require(!digest && digest.error() == p::crypto::Error::AllocationFailure);
  std::expected<std::string, p::crypto::Error> encoded;
  {
    const FaultScope inject(0);
    encoded = p::crypto::lower_hex(p::crypto::Digest{});
  }
  require(!encoded && encoded.error() == p::crypto::Error::AllocationFailure);
}
void arm_faults(const e::LiveArmLocalV2& arm, e::LiveArmBindings input) {
  require(arm.check(input).has_value());
  const e::LiveArmBindings before_hash{
      {}, input.trial_id, input.native, input.profile, input.report};
  const auto prefix = count_allocations([&] {
    const auto result = arm.check(before_hash);
    require(!result && result.error() == p::Error::BindingMismatch);
  });
  const auto complete =
      count_allocations([&] { require(arm.check(input).has_value()); });
  // Verify the observed wrapper trace before assigning a fault checkpoint:
  // each of the two hashes adds one State allocation and one lower_hex string.
  // This observes only C++ allocations, never OpenSSL's internal C malloc.
  require(complete == prefix + 4);
  for (std::size_t phase = 0; phase != 4; ++phase) {
    std::expected<void, p::Error> result;
    {
      const FaultScope inject(prefix + phase);
      result = arm.check(input);
    }
    require(!result && result.error() == p::Error::InvalidArtifact);
    // A prior identity mismatch must stop before even the first hash
    // allocation.
    {
      const FaultScope inject(prefix);
      result = arm.check(before_hash);
    }
    require(!result && result.error() == p::Error::BindingMismatch);
    require(arm.check(input).has_value());
  }
  // Empty/malformed identity facts are compared only after held artifacts
  // parse.
  const e::NativeBinding malformed{"", "malformed", ""};
  require_error(
      arm.check(
          {input.worker_id, {}, input.native, input.profile, input.report}),
      p::Error::BindingMismatch);
  require_error(arm.check({input.worker_id, input.trial_id, malformed,
                           input.profile, input.report}),
                p::Error::BindingMismatch);
  require_error(arm.check({{}, input.trial_id, input.native, "", input.report}),
                p::Error::InvalidArtifact);
  require_error(arm.check({input.worker_id, input.trial_id, input.native, "{}",
                           input.report}),
                p::Error::InvalidArtifact);
  require_error(arm.check({input.worker_id, input.trial_id, input.native,
                           input.profile, ""}),
                p::Error::InvalidArtifact);
  require_error(arm.check({"malformed", input.trial_id, input.native,
                           input.profile, input.report}),
                p::Error::BindingMismatch);
  require_error(arm.check({input.worker_id, input.trial_id, input.native,
                           input.profile, "{}"}),
                p::Error::InvalidArtifact);
  expect_sanitized_boundary([&] {
    const auto result = arm.check(input);
    (void)result;
  });
  expect_sanitized_boundary([&] {
    const auto result = e::serialize_value(arm);
    (void)result;
  });
  require(arm.check(input).has_value());
}
}  // namespace
int main(int argc, char** argv) {
  try {
    require(argc == 2);
    const std::string base = argv[1];
    const auto training = read(base + "/training-local.synthetic.v3.json");
    const auto profile = read(base + "/profile.synthetic.v2.json");
    const auto report = read(base + "/qualification.synthetic.v1.json");
    const auto arm = e::LiveArmLocalV2::parse(
        read(base + "/live-arm-local.synthetic.v2.json"));
    require(arm.has_value());
    expect_sanitized_boundary([&] {
      const auto result = e::TrainingRecordV3::parse(training);
      (void)result;
    });
    require(e::TrainingRecordV3::parse(training).has_value());
    crypto_wrapper_refusals(profile);
    arm_faults(*arm, {arm->worker_id, arm->evidence.trial_id, arm->native,
                      profile, report});
  } catch (const std::exception&) {
    allocation_failure::remaining.reset();
    allocation_failure::counting = false;
    std::cerr << "m2g2_allocation_test_failure\n";
    return 1;
  }
}
