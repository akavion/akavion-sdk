#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <new>
#include <stdexcept>
#include <type_traits>

#include "execution_driver.h"
// Deterministic allocation-fault sequence around the typed checker only.
// malloc/free remain ASan-checked, but this replacement weakens new/delete
// mismatch detection in this executable. The separate driver keeps normal new.
namespace allocation_failure {
thread_local std::optional<std::size_t> remaining;
}
void* operator new(std::size_t size) {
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
namespace v = p::run_v4;
void require(bool condition) {
  if (!condition) throw std::runtime_error("m2g1_test_failure");
}
std::string read(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("m2g1_fixture_unavailable");
  return {std::istreambuf_iterator<char>{input},
          std::istreambuf_iterator<char>{}};
}
void allocation_faults(const e::ExecutionManifestV4& manifest,
                       e::InProcessBindings input) {
  bool complete = false;
  std::size_t typed_refusals = 0, boundary_exceptions = 0;
  for (std::size_t budget = 0; budget != 8192; ++budget) {
    allocation_failure::remaining = budget;
    try {
      auto result = manifest.check(input);
      allocation_failure::remaining.reset();
      require(result || result.error() == p::Error::InvalidArtifact);
      if (result) {
        complete = true;
        break;
      }
      ++typed_refusals;
    } catch (const std::bad_alloc&) {
      allocation_failure::remaining.reset();
      ++boundary_exceptions;
    }
  }
  require(complete && typed_refusals > 0 && boundary_exceptions > 0);
}
static_assert(!std::is_default_constructible_v<v::CheckedRunPlanV4>);
static_assert(!std::is_copy_constructible_v<v::CheckedRunPlanV4>);
static_assert(std::is_nothrow_move_constructible_v<v::CheckedRunPlanV4>);
static_assert(std::is_nothrow_move_assignable_v<v::CheckedRunPlanV4>);
int main(int argc, char** argv) {
  try {
    require(argc == 2);
    const std::string base = argv[1];
    for (const std::string arm : {"baseline", "composed"}) {
      const auto fixture = [&](std::string_view prefix) {
        std::string path = base;
        path.append("/").append(prefix).append(".").append(arm).append(
            ".synthetic.v4.json");
        return read(path);
      };
      auto m = e::ExecutionManifestV4::parse(fixture("manifest"));
      require(m.has_value());
      // All caller storage is released before getters, audit and subsequent
      // move.
      auto plan = [&]() {
        const auto request = fixture("assessment-request");
        const auto response = fixture("run-response");
        const auto local = read(base + "/profile-local.synthetic.v3.json");
        const auto candidate = read(base + "/profile.synthetic.v2.json");
        auto native = m->native;
        const auto entrypoint = m->entrypoint_sha256;
        if (arm == "composed")
          allocation_faults(
              *m, {request, response, local, candidate, entrypoint, native});
        auto result =
            m->check({request, response, local, candidate, entrypoint, native});
        require(result.has_value());
        return std::move(*result);
      }();
      const auto packet = p::m2f4_test::packet(plan);
      require(packet.has_value());
      auto moved = std::move(plan);
      require(p::m2f4_test::packet(moved) == packet);
      plan = std::move(moved);
      require(p::m2f4_test::packet(plan) == packet);
      auto audit = plan.audit();
      require(audit.has_value());
      auto near_max = *m;
      near_max.activation_start_uptime_us =
          std::numeric_limits<std::uint64_t>::max() - 1;
      require(
          near_max.check_activation(std::numeric_limits<std::uint64_t>::max())
              .has_value());
      require(
          near_max
              .check_activation(std::numeric_limits<std::uint64_t>::max() - 2)
              .error() == p::Error::StaleArtifact);
      near_max.activation_start_uptime_us =
          std::numeric_limits<std::uint64_t>::max() - v::activation_upper_us;
      require(
          near_max
              .check_activation(std::numeric_limits<std::uint64_t>::max() - 1)
              .has_value());
      require(
          near_max.check_activation(std::numeric_limits<std::uint64_t>::max())
              .error() == p::Error::StaleArtifact);
      // Forged enum bits and invalid UTF-8 are impossible Rust DTO states.
      auto forged = *m;
      // Intentionally forge fixed-underlying enum bits to test native refusal.
      // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
      forged.schema = static_cast<e::ManifestV4Schema>(255);
      require(!e::serialize_value(forged));
      require(forged.check_activation(0).error() == p::Error::InvalidArtifact);
      forged = *m;
      // Intentionally forge fixed-underlying enum bits to test native refusal.
      // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
      forged.launch = static_cast<e::Launch>(255);
      require(!e::serialize_value(forged));
      forged = *m;
      // Intentionally forge fixed-underlying enum bits to test native refusal.
      // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
      forged.composition = static_cast<p::strategy::Composition>(255);
      require(!e::serialize_value(forged));
      forged = *m;
      forged.native.abi = std::string(1, static_cast<char>(0xff));
      require(!e::serialize_value(forged));
      require(forged.check_activation(0).error() == p::Error::InvalidArtifact);
      auto local = e::ProductiveProfileBindingV3::parse(
          read(base + "/profile-local.synthetic.v3.json"));
      require(local.has_value());
      // Intentionally forge fixed-underlying enum bits to test native refusal.
      // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
      local->status = static_cast<e::LocalProfileStatus>(255);
      require(!e::serialize_value(*local));
      local->status = e::LocalProfileStatus::Complete;
      // Intentionally forge fixed-underlying enum bits to test native refusal.
      // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
      local->runtime_version = static_cast<p::profile::Runtime>(255);
      require(!e::serialize_value(*local));
      local->runtime_version = p::profile::Runtime::V080;
      // Intentionally forge fixed-underlying enum bits to test native refusal.
      // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
      local->schema = static_cast<e::LocalProfileSchemaV3>(255);
      require(!e::serialize_value(*local));
      // Invalid representable fields still serialize as raw DTOs.
      forged = *m;
      forged.horizon_steps = 0;
      forged.native.abi = "other";
      const auto encoded = e::serialize_value(forged);
      require(encoded.has_value() && encoded->back() != '\n');
      require(!e::ExecutionManifestV4::parse(*encoded));
      const e::NativeBinding unbounded{std::string(70000, 'x'), "", ""};
      require(e::serialize_value(unbounded)->size() > e::max_dto_bytes);
      require(e::scalar_from_label<e::Launch>("in_process") ==
              e::Launch::InProcess);
      require(!e::scalar_from_label<e::Launch>(" in_process"));
      require(p::m2g1_test::reply("Launch_label\tff") == "helper_invalid");
      require(p::m2g1_test::reply("Launch_label\t00") == "invalid_artifact");
    }
    std::cout << "m2g1 execution ownership/moves/forged-enum tests pass\n";
  } catch (const std::exception&) {
    std::cerr << "m2g1_test_failure\n";
    return 1;
  }
}
