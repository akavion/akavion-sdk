#include "akavion/protocol/legacy_request.h"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

namespace {
using akavion::protocol::Error;
using namespace akavion::protocol::legacy;
int failures{};
auto parse_exact(std::string_view bytes, std::uint64_t now) {
  const auto storage = std::make_unique_for_overwrite<char[]>(bytes.size());
  std::ranges::copy(bytes, storage.get());
  return Request::parse({storage.get(), bytes.size()}, now);
}
void check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << message << '\n';
    ++failures;
  }
}
}  // namespace
int main() try {
  RequestInputs inputs{RequestSchema::V1,
                       std::string(32, '0'),
                       0,
                       Profile::SyntheticFixtureV1,
                       {Framework::TrlGrpo, false, false, false, 1, 1},
                       {Bundle::Baseline}};
  auto request = Request::create(inputs, 0);
  check(request.has_value(), "timestamp zero and zero nonce must be admitted");
  if (!request) return 1;
  check(!request->original_bytes(), "constructed value has no parsed bytes");
  check(request->validate(299).has_value(), "age 299 remains fresh");
  check(request->validate(300) == std::unexpected(Error::StaleArtifact),
        "age 300 is stale");
  const auto bytes = request->value_bytes();
  if (!bytes) return 1;
  const std::string pretty = " \n" + *bytes + "\t";
  auto parsed = parse_exact(pretty, 0);
  check(parsed.has_value(), "JSON whitespace is allowed");
  if (!parsed) return 1;
  auto moved = std::move(*parsed);
  check(moved.original_bytes() == pretty, "moved request owns exact original");
  check(moved.value_bytes() == bytes, "value bytes exclude parsed formatting");
  inputs.capabilities.gpu_count = 0;
  check(Request::create(inputs, 300) == std::unexpected(Error::InvalidArtifact),
        "semantic invalidity takes precedence over staleness");
  inputs.capabilities.gpu_count = 1;
  // Adversarial public C++ enum cast; fixed-underlying enums allow these
  // values. NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  inputs.permitted_bundles = {static_cast<Bundle>(255)};
  check(!Request::create(inputs, 0), "invalid enum casts must fail closed");
  check(!serialize_value(inputs), "writer rejects invalid enum casts");
  check(!Request::parse(std::string_view(pretty.data(), pretty.size() - 2), 0),
        "bounded non-NUL truncated view must fail");
  std::string padded = pretty + "garbage";
  check(Request::parse(std::string_view(padded.data(), pretty.size()), 0)
            .has_value(),
        "bounded non-NUL complete view must ignore storage beyond view");
  inputs.permitted_bundles = {Bundle::Baseline};
  for (const std::string_view invalid :
       {"\xff", "\xc0\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80"}) {
    for (const auto length : {std::size_t{0}, std::size_t{64}}) {
      inputs.request_id = std::string(length, 'a') + std::string(invalid);
      check(!serialize_value(inputs), "writer refuses invalid UTF-8 bytes");
      check(!Request::create(inputs, 0), "invalid UTF-8 cannot be admitted");
    }
  }
  inputs.request_id = "\x7f";
  const auto del_bytes = serialize_value(inputs);
  check(del_bytes && del_bytes->find('\x7f') != std::string::npos,
        "DEL is valid UTF-8 and emitted literally like serde");
  check(!Request::create(inputs, 0), "DEL is not a request nonce");
  return failures == 0 ? 0 : 1;
} catch (...) {
  std::cerr << "m2b_test_failure\n";
  return 1;
}
