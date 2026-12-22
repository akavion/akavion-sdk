#include "akavion/protocol/crypto.h"
#include "akavion/protocol/execution_profile_link.h"
#include "akavion/protocol/execution_readers.h"
#include "akavion/protocol/historical_run.h"
#include "execution_profile_link_local.h"
#include "execution_readers_json.h"
namespace akavion::protocol::execution {
namespace {
constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
constexpr auto mismatch = std::unexpected(Error::BindingMismatch);
std::expected<std::string, Error> hash(std::string_view b) {
  auto d = crypto::sha256(
      std::span{reinterpret_cast<const std::uint8_t*>(b.data()), b.size()});
  if (!d) return invalid;
  auto h = crypto::lower_hex(*d);
  if (!h) return invalid;
  return std::move(*h);
}
bool hex(std::string_view s) {
  return s.size() == 64 && std::ranges::all_of(s, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
}  // namespace
// Preserve the fixed Rust public API parameter order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<run::CheckedRunPlan, Error> ExecutionManifest::check(
    std::string_view request, std::string_view response,
    std::string_view profile, std::string_view candidate) const {
  auto plan = run::check_admitted(request, response, admitted_at);
  if (!plan) return std::unexpected(plan.error());
  auto req = assessment::Request::parse(request, admitted_at);
  if (!req) return std::unexpected(req.error());
  auto public_profile = profile::ProfileSummary::parse(req->profile());
  if (!public_profile) return std::unexpected(public_profile.error());
  auto link = check_profile_link(profile, candidate, req->profile());
  if (!link) return std::unexpected(link.error());
  auto local = profile_link_detail::parse_local(profile);
  if (!local) return invalid;
  std::string_view runtime;
  if (public_profile->stack.runtime == profile::Runtime::V060)
    runtime = "0.6.0";
  else if (public_profile->stack.runtime == profile::Runtime::V070 &&
           execution::detail::valid_native_binding_v070(native))
    runtime = "0.7.0";
  else
    return mismatch;
  // Keep hash failure distinct from ordinary correspondence mismatch, and
  // evaluate in Rust short-circuit order after schema.
  if (schema != "akavion.local-training-manifest.v2") return mismatch;
  auto request_hash = hash(request);
  if (!request_hash) return invalid;
  if (request_sha256 != *request_hash) return mismatch;
  auto response_hash = hash(response);
  if (!response_hash) return invalid;
  if (response_sha256 != *response_hash) return mismatch;
  auto local_hash = hash(profile);
  if (!local_hash) return invalid;
  if (profile_sha256 != *local_hash ||
      horizon_steps != public_profile->lifecycle.horizon_steps ||
      activation_upper_us == 0 || activation_upper_us > 86400000000ULL ||
      activation_start_uptime_us == 0 || !hex(factory_sha256) ||
      !hex(native.artifact_sha256) || native.abi != "abi3-py311" ||
      local->schema != "akavion.profile-local.v1" ||
      local->runtime_version != runtime || local->status != "COMPLETE" ||
      !local->record || local->record->factory_sha256 != factory_sha256 ||
      local->record->native != native)
    return mismatch;
  if (!((attempt == 0 && fallback == Fallback::None &&
         strategy == plan->response().strategy) ||
        (attempt == 1 && fallback == Fallback::AcknowledgedStaticRefusal &&
         strategy == assessment::run::Strategy::Baseline &&
         plan->response().strategy ==
             assessment::run::Strategy::RescoreFusion)))
    return std::unexpected(Error::UnpermittedAdvice);
  return plan;
}
// NOLINTEND(bugprone-easily-swappable-parameters)
std::expected<run::CheckedRunPlan, Error> ExecutionManifestV3::check(
    InProcessBindings input) const {
  if (!validate()) return invalid;
  auto rh = hash(input.request);
  if (!rh) return invalid;
  if (request_sha256 != *rh) return mismatch;
  auto sh = hash(input.response);
  if (!sh) return invalid;
  if (response_sha256 != *sh) return mismatch;
  auto lh = hash(input.local_profile);
  if (!lh) return invalid;
  if (profile_sha256 != *lh || entrypoint_sha256 != input.entrypoint_sha256 ||
      native != input.native)
    return mismatch;
  auto plan = run::check_admitted(input.request, input.response, admitted_at);
  if (!plan) return std::unexpected(plan.error());
  auto local = ProductiveProfileBinding::parse(input.local_profile);
  if (!local) return std::unexpected(local.error());
  auto profile = profile::ProfileSummaryV2::parse(input.candidate);
  if (!profile) return std::unexpected(profile.error());
  auto ch = hash(input.candidate);
  if (!ch) return invalid;
  if (local->candidate_sha256 != *ch ||
      local->candidate_sha256 != plan->profile_sha256() ||
      local->profile_id != profile->profile_id ||
      local->entrypoint_sha256 != entrypoint_sha256 ||
      local->native != native ||
      horizon_steps != profile->lifecycle.horizon_steps)
    return mismatch;
  if (strategy != plan->response().strategy)
    return std::unexpected(Error::UnpermittedAdvice);
  if (strategy == assessment::run::Strategy::RescoreFusion) {
    const auto audit = plan->audit();
    const auto& costs = audit.run_intent_and_evidence_bounds.costs;
    if (!costs || costs->activation_upper_us != activation_upper_us)
      return mismatch;
  }
  return plan;
}
std::expected<run::CheckedRunPlan, Error> ExecutionManifestV3::check_fresh(
    InProcessBindings input, std::uint64_t now) const {
  if (admitted_at > now) return std::unexpected(Error::StaleArtifact);
  auto plan = check(input);
  if (!plan) return std::unexpected(plan.error());
  if (now >= plan->response().expires_at)
    return std::unexpected(Error::StaleArtifact);
  return plan;
}
}  // namespace akavion::protocol::execution
