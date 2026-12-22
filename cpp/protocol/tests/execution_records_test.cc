#include "akavion/protocol/execution_records.h"

#include <array>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

namespace e = akavion::protocol::execution;
namespace p = akavion::protocol;
namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
std::string read(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("fixture unavailable");
  return {std::istreambuf_iterator<char>(in), {}};
}
void training(const std::string& directory) {
  auto bytes = read(directory + "/training-local.synthetic.v3.json");
  auto parsed = e::TrainingRecordV3::parse(bytes);
  require(parsed.has_value(), "original training record parses");
  require(e::serialize_value(*parsed) ==
              std::expected<std::string, p::Error>(bytes),
          "fixed compact training bytes");
  // The parsed record owns its native strings after input deallocation.
  auto value = std::move(*parsed);
  bytes.clear();
  bytes.shrink_to_fit();
  require(e::serialize_value(value).has_value(), "owned training serializes");
  value.last_completed_optimizer_step = 0;
  value.native_event_count = 0;
  value.composed_counters_complete = false;
  require(value.validate().has_value(),
          "zero-step composed complete is intrinsic valid");
  value.source = p::run::Source::TestScaffold;
  require(value.validate().has_value(),
          "test scaffold is representable intrinsically");
  value.status = e::TrainingStatusV3::FailedPartial;
  value.reason = e::TrainingReasonV3::BackendException;
  value.partial_state = true;
  value.fallback_batches = 1;
  require(value.validate().has_value(),
          "zero-step partial allows one fallback");
  value.fallback_batches = 2;
  require(!value.validate(), "fallback bound is steps plus partial");
  // Raw serialization preserves invalid semantic values without invoking
  // validate.
  require(e::serialize_value(value).has_value(),
          "raw invalid counts serialize");
  value.last_completed_optimizer_step =
      std::numeric_limits<std::uint64_t>::max();
  require(!value.validate(), "step bound must short circuit before addition");
  // Intentionally forge fixed-underlying enum bits to test native refusal.
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  value.status = static_cast<e::TrainingStatusV3>(255);
  require(!value.validate() && !e::serialize_value(value),
          "forged enums refuse");
  value.status = e::TrainingStatusV3::Complete;
  value.native.abi = std::string(1, static_cast<char>(0xff));
  require(!e::serialize_value(value), "invalid UTF8 cannot be a Rust DTO");
  require(e::try_from<e::TrainingReasonV3>("partial_stop").has_value(),
          "TryFrom label");
  require(!e::try_from<e::TrainingReasonV3>("unknown"), "closed vocabulary");
}
void arm(const std::string& directory) {
  auto bytes = read(directory + "/live-arm-local.synthetic.v2.json");
  auto value = e::LiveArmLocalV2::parse(bytes);
  require(value.has_value(), "original arm parses");
  require(
      e::serialize_value(*value) == std::expected<std::string, p::Error>(bytes),
      "fixed compact arm bytes");
  const auto profile = read(directory + "/profile.synthetic.v2.json");
  const auto report = read(directory + "/qualification.synthetic.v1.json");
  const auto worker = value->worker_id, trial = value->evidence.trial_id;
  const auto native = value->native;
  bytes.clear();
  bytes.shrink_to_fit();
  require(value->check({worker, trial, native, profile, report}).has_value(),
          "original arm check");
  const auto changed_profile = profile + "\n";
  const auto wrong_hash =
      value->check({worker, trial, native, changed_profile, report});
  require(!wrong_hash && wrong_hash.error() == p::Error::BindingMismatch,
          "hash exact held bytes");
  // Historical live-arm check has no complete-prefix or positive-verdict gate.
  value->evidence.complete = false;
  value->evidence.counters.complete = false;
  value->evidence.source = p::run::Source::TestScaffold;
  require(value->check({worker, trial, native, profile, report}).has_value(),
          "incomplete scaffold accepted");
  auto bad = value->check({"different", trial, native, "{}", "{}"});
  require(!bad && bad.error() == p::Error::InvalidArtifact,
          "held input parsing precedes worker mismatch");
  value->worker_id = std::string(20000, 'x');
  require(e::serialize_value(*value).has_value(),
          "raw invalid arm has no output cap");
  bad = value->check({worker, trial, native, profile, report});
  require(!bad && bad.error() == p::Error::InvalidArtifact,
          "self encoded shape precedes bindings");
}
}  // namespace
int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("fixture directory required");
    training(argv[1]);
    arm(argv[1]);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
