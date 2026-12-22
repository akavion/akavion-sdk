#pragma once
#include <limits>
#include <stdexcept>

#include "akavion/protocol/run_intent.h"
namespace akavion::protocol::m2h1_test {
namespace r = run;
inline void require(bool condition) {
  if (!condition) throw std::runtime_error("m2h1_run_intent_test_failure");
}
// Source-assembled synthetic values, not original historical fixtures or
// oracle outputs. R run.rs:31-74,196-267; all fields deliberately untrusted.
inline r::Pair pair() {
  return {qualification::PairOrder::BaselineFirst,
          1,
          2,
          0,
          0,
          false,
          false,
          0,
          0,
          1};
}
inline r::Live live(std::size_t count = 3) {
  r::Live value;
  value.trial_id.assign(32, 'a');
  value.profile_sha256.assign(64, 'b');
  value.report_sha256.assign(64, 'c');
  value.created_at = 1;
  value.source = r::Source::TestScaffold;
  value.runtime = profile::Runtime::V070;
  value.warmup_steps = 1;
  value.window_steps = 1;
  value.horizon_steps = 3;
  for (std::size_t i = 0; i < count; ++i) {
    auto p = pair();
    if (i % 2) p.order = qualification::PairOrder::CandidateFirst;
    value.pairs.push_back(p);
  }
  return value;
}
inline r::Costs costs() {
  r::Costs value;
  value.campaign_id.assign(32, 'a');
  value.profile_sha256.assign(64, 'b');
  value.report_sha256.assign(64, 'c');
  value.live_sha256.assign(64, 'd');
  value.opened_at = value.closed_at = 1;
  return value;
}
inline std::expected<r::Pair, Error> typed_pair(std::string_view recipe) {
  auto value = pair();
  if (recipe == "zero")
    value.baseline_ns = value.candidate_ns = 0;
  else if (recipe == "u64max") {
    value.baseline_ns = value.candidate_ns = value.baseline_observer_ns =
        value.candidate_observer_ns = value.fused_batches =
            value.fused_forwards = value.fallback_batches =
                std::numeric_limits<std::uint64_t>::max();
  } else
    return std::unexpected(Error::InvalidArtifact);
  return value;
}
inline std::expected<r::Live, Error> typed_live(std::string_view recipe) {
  if (recipe == "pairs0") return live(0);
  if (recipe == "pairs2") return live(2);
  if (recipe == "pairs3") return live(3);
  if (recipe == "pairs8") return live(8);
  if (recipe == "pairs9") return live(9);
  if (recipe == "long_trial") {
    auto value = live();
    value.trial_id.assign(65538, 'x');
    return value;
  }
  return std::unexpected(Error::InvalidArtifact);
}
inline std::expected<r::Intent, Error> typed_intent(std::string_view recipe) {
  r::Intent value;
  if (recipe == "no_evidence") return value;
  if (recipe == "costs_zero") {
    value.costs = costs();
    return value;
  }
  if (recipe == "long_costs") {
    value.costs = costs();
    value.costs->campaign_id.assign(65538, 'x');
    return value;
  }
  return std::unexpected(Error::InvalidArtifact);
}
}  // namespace akavion::protocol::m2h1_test
