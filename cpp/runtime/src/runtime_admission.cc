#include "akavion/runtime/runtime_admission.h"

#include <array>
#include <limits>

#include "akavion/protocol/assessment_request.h"
#include "akavion/protocol/crypto.h"
#include "akavion/protocol/execution_profile_link.h"
#include "akavion/protocol/legacy_response.h"
#include "runtime_control_json.h"

namespace akavion::runtime {
namespace p = protocol;
namespace {
Result<std::string> digest(std::string_view bytes) {
  auto h = p::legacy::request_hash(bytes);
  if (!h) return fail("native_crypto_failed");
  return std::move(*h);
}
Result<std::uint64_t> now(const HostClock& clock) {
  if (!clock.unix_seconds) return fail("clock_unavailable");
  return *clock.unix_seconds;
}
bool hex(std::string_view s, std::size_t n) {
  return s.size() == n && std::ranges::all_of(s, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
Result<execution::NativeBinding> legacy_binding(std::string_view raw,
                                                const HostIdentity& host) {
  auto o = detail::value_object(raw);
  std::string schema, version, status;
  if (!o || !detail::value_get(*o, "schema", schema) ||
      schema != "akavion.profile-local.v1" ||
      !detail::value_get(*o, "runtime_version", version) ||
      version != native_runtime_version ||
      host.runtime_version != native_runtime_version ||
      !detail::value_get(*o, "status", status) || status != "COMPLETE")
    return fail("profile_binding_mismatch");
  if (!o->contains("record")) return fail("native_build_mismatch");
  auto record = detail::value_object(o->at("record"));
  if (!record || !record->contains("native"))
    return fail("native_build_mismatch");
  // Value duplicate keys/RawValue substitutions precede closed NativeBinding
  // deserialization, including its three-element positional form.
  auto resolved = detail::resolved_value(record->at("native"));
  if (!resolved) return fail("native_build_mismatch");
  const std::initializer_list<std::string_view> names{"artifact_sha256",
                                                      "build_identity", "abi"};
  auto native = detail::value_object(*resolved);
  const auto bytes = detail::trim(*resolved);
  if (bytes.starts_with('[')) {
    auto values = detail::array(bytes);
    if (!values || values->size() != names.size())
      return fail("native_build_mismatch");
    detail::Object fields;
    auto key = names.begin();
    for (const auto& v : *values) fields.emplace(std::string(*key++), v);
    native = std::move(fields);
  }
  execution::NativeBinding b;
  if (!native || !detail::fields(*native, names) ||
      !detail::value_get(*native, "artifact_sha256", b.artifact_sha256) ||
      !detail::value_get(*native, "build_identity", b.build_identity) ||
      !detail::value_get(*native, "abi", b.abi) ||
      b.build_identity != host.build_identity || b.abi != "abi3-py311" ||
      b.artifact_sha256.size() != 64)
    return fail("native_build_mismatch");
  return b;
}
struct Profile {
  execution::NativeBinding native;
  std::string candidate_sha256, entrypoint_sha256;
  std::uint64_t horizon{};
};
// Positional argument order matches the corresponding R runtime API.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
Result<Profile> binding(std::string_view local, std::string_view candidate,
                        const HostIdentity& host, bool v4) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (host.runtime_version != native_runtime_version)
    return fail("profile_binding_mismatch");
  auto hash = digest(candidate);
  if (!hash) return std::unexpected(hash.error());
  if (v4) {
    auto b = execution::ProductiveProfileBindingV3::parse(local);
    if (!b) return fail("profile_binding_mismatch");
    auto summary = p::run_v4::configuration(candidate);
    if (!summary || summary->stack.runtime != p::profile::Runtime::V080 ||
        b->profile_id != summary->profile_id || b->candidate_sha256 != *hash ||
        b->native.build_identity != host.build_identity)
      return fail("profile_binding_mismatch");
    return Profile{b->native, b->candidate_sha256, b->entrypoint_sha256,
                   summary->lifecycle.horizon_steps};
  }
  auto b = execution::ProductiveProfileBinding::parse(local);
  if (!b) return fail("profile_binding_mismatch");
  auto summary = p::profile::ProfileSummaryV2::parse(candidate);
  if (!summary || b->profile_id != summary->profile_id ||
      b->candidate_sha256 != *hash ||
      b->native.build_identity != host.build_identity)
    return fail("profile_binding_mismatch");
  return Profile{b->native, b->candidate_sha256, b->entrypoint_sha256,
                 summary->lifecycle.horizon_steps};
}
struct Contract {
  std::string schema, trial_id, worker_id, profile_sha256, report_sha256,
      acknowledgement;
  std::uint64_t warmup{}, window{}, pairs{}, max_bytes{};
};
Result<Contract> contract(std::string_view raw, int version) {
  if (raw.empty() || raw.size() > 4096) return fail("live_contract");
  auto o = detail::object(raw);
  Contract c;
  if (!o) return fail("live_contract");
  auto ack =
      version == 1 ? "factory_reward_reexecution" : "entrypoint_reexecution";
  if (version == 3) {
    if (!detail::fields(*o,
                        {"schema", "trial_id", "worker_id", "profile_sha256",
                         "report_sha256", "warmup_steps", "window_steps",
                         "entrypoint_reexecution", "max_private_bytes"}) ||
        !detail::get(*o, "worker_id", c.worker_id))
      return fail("live_contract");
  } else if (!detail::fields(
                 *o, {"schema", "trial_id", "profile_sha256", "report_sha256",
                      "warmup_steps", "window_steps", "pairs",
                      "max_private_bytes", ack}) ||
             !detail::get(*o, "pairs", c.pairs))
    return fail("live_contract");
  if (!detail::get(*o, "schema", c.schema) ||
      !detail::get(*o, "trial_id", c.trial_id) ||
      !detail::get(*o, "profile_sha256", c.profile_sha256) ||
      !detail::get(*o, "report_sha256", c.report_sha256) ||
      !detail::get(*o, "warmup_steps", c.warmup) ||
      !detail::get(*o, "window_steps", c.window) ||
      !detail::get(*o, ack, c.acknowledgement) ||
      !detail::get(*o, "max_private_bytes", c.max_bytes))
    return fail("live_contract");
  return c;
}
bool ranges(const Contract& c) {
  return c.warmup >= 1 && c.warmup <= 16 && c.window >= 1 && c.window <= 64 &&
         c.max_bytes >= 1048576 && c.max_bytes <= 268435456;
}
template <class ManifestWriter, class AuditWriter>
Result<std::pair<std::string, std::string>> publish(
    const AdmissionInputs& in, std::string_view request_id,
    ManifestWriter&& make_manifest, AuditWriter&& make_audit,
    AdmissionStorage& storage) {
  auto r = storage.private_dir(in.run_dir);
  if (!r) return fail("run_dir_not_private");
  r = storage.private_dir(in.profile_dir);
  if (!r) return fail("run_dir_not_private");
  const auto claims = in.profile_dir + "/training-claims";
  r = storage.mkdir_private(claims);
  if (!r)
    return fail(r.error().code == "run_dir_not_private" ? "run_dir_not_private"
                                                        : "pilot_io");
  auto manifest = make_manifest();
  if (!manifest) return std::unexpected(manifest.error());
  auto hash = digest(*manifest);
  if (!hash) return std::unexpected(hash.error());
  r = storage.create_private(claims + "/" + std::string(request_id) + ".json",
                             *hash);
  if (!r) return fail("run_already_claimed_or_claim_io");
  r = storage.create_private(in.run_dir + "/manifest.json", *manifest);
  if (!r) return fail("pilot_io");
  // Audit construction/serialization occurs after authority publication, as
  // in R. Failure keeps the consumed claim and already published manifest.
  auto audit = make_audit();
  if (!audit) return std::unexpected(audit.error());
  r = storage.create_private(in.run_dir + "/checked-run-audit.json", *audit);
  if (!r) return fail("pilot_io");
  return std::pair{std::move(*manifest), std::move(*audit)};
}
// serde_json::Value object fields are lexically sorted by Rust's default Map.
Result<std::string> wrap_audit(std::string_view checked) {
  auto sorted = detail::sorted_value(checked);
  if (!sorted) return fail("training_manifest");
  checked = *sorted;
  return "{\"checked\":" + std::string(checked) +
         ",\"launch\":\"in_process\",\"supervision\":\"customer_process_no_"
         "akavion_supervision\",\"terminal_on_abnormal_exit\":\"not_"
         "recorded\"}";
}
}  // namespace
Result<void> check_profile(std::string_view local, std::string_view candidate,
                           const HostIdentity& host) {
  if (!detail::object(local)) return fail("profile_binding_mismatch");
  auto b = binding(local, candidate, host,
                   detail::schema(local) == "akavion.profile-local.v3");
  if (!b) return std::unexpected(b.error());
  return {};
}
Result<std::string> pilot_request(const RequestInputs& in,
                                  const HostClock& clock) {
  auto registration = p::telemetry::Registration::parse(in.registration);
  if (!registration) return fail("invalid_registration");
  if (!registration->allows_planning()) return fail("planning_consent_missing");
  if (!detail::json_value(in.strategy)) return fail("invalid_strategy_config");
  const bool v4 = detail::schema(in.strategy) == "akavion.strategy-config.v3";
  std::vector<std::string_view> reports;
  if (in.report) reports.emplace_back(*in.report);
  p::assessment::Artifacts artifacts{in.profile, reports, {}, {}};
  if (v4) {
    if (registration->runtime_version != p::profile::Runtime::V080)
      return fail("strategy_runtime_mismatch");
    auto config = p::strategy::StrategyConfigV3::parse(in.strategy);
    if (!config) return fail("invalid_strategy_config");
    auto intent = p::run_v4::IntentV2::parse(in.intent);
    if (!intent) return fail("invalid_run_intent");
    auto time = now(clock);
    if (!time) return std::unexpected(time.error());
    auto request = p::run_v4::RequestV4::create({in.nonce, *time}, *config,
                                                *intent, artifacts, *time);
    if (!request) return fail("invalid_assessment_request");
    auto parsed = p::run_v4::RequestV4::parse(*request, *time);
    if (!parsed) return fail("invalid_assessment_request");
    if (!config->check_request(*parsed)) return fail("strategy_mismatch");
    return std::move(*request);
  }
  if (registration->runtime_version != p::profile::Runtime::V070)
    return fail("strategy_runtime_mismatch");
  auto config = p::strategy::StrategyConfigV2::parse(in.strategy);
  if (!config) return fail("invalid_strategy_config");
  auto intent = p::run::Intent::parse(in.intent);
  if (!intent) return fail("invalid_run_intent");
  auto time = now(clock);
  if (!time) return std::unexpected(time.error());
  auto request = p::assessment::Request::create_run(
      {in.nonce, *time}, config->policy, *intent, artifacts, *time);
  if (!request) return fail("invalid_assessment_request");
  auto parsed = p::assessment::Request::parse(*request, *time);
  if (!parsed) return fail("invalid_assessment_request");
  auto profile = p::profile::ProfileSummaryV2::parse(parsed->profile());
  auto supplied = parsed->policy().canonical_bytes();
  auto configured = config->policy.canonical_bytes();
  if (parsed->schema() != p::assessment::RequestSchema::V3 || !profile ||
      !supplied || !configured || *supplied != *configured)
    return fail("strategy_mismatch");
  return std::move(*request);
}
Result<Admission> admit_in_process(const AdmissionInputs& in,
                                   const HostIdentity& host,
                                   const HostClock& clock,
                                   AdmissionStorage& storage) {
  if (!detail::json_value(in.request)) return fail("authorization_invalid");
  const bool v4 = detail::schema(in.request) == "akavion.assessment-request.v4";
  auto time = now(clock);
  if (!time) return std::unexpected(time.error());
  execution::NativeBinding native{in.artifact_sha256, host.build_identity,
                                  "abi3-py311"};
  std::string request_id;
  std::variant<execution::ExecutionManifestV3, execution::ExecutionManifestV4>
      manifest_value;
  std::optional<p::run::CheckedRunPlan> held_v3;
  std::optional<p::run_v4::CheckedRunPlanV4> held_v4;
  std::uint64_t horizon{}, activation{};
  Strategy strategy = Strategy::Baseline;
  Composition composition = Composition::Baseline;
  auto local_hash = digest(in.local_profile);
  auto req_hash = digest(in.request);
  auto resp_hash = digest(in.response);
  if (!local_hash || !req_hash || !resp_hash)
    return fail("native_crypto_failed");
  if (v4) {
    auto plan = p::run_v4::check_admitted_v4(in.request, in.response, *time);
    if (!plan)
      return fail(plan.error() == p::Error::StaleArtifact
                      ? "authorization_expired"
                      : "authorization_invalid");
    auto profile = binding(in.local_profile, in.candidate, host, true);
    if (!profile) return std::unexpected(profile.error());
    if (native != profile->native) return fail("native_build_mismatch");
    composition = plan->response().composition;
    horizon = profile->horizon;
    activation = plan->response().activation_upper_us;
    execution::ExecutionManifestV4 m{
        .schema = execution::ManifestV4Schema::V4,
        .launch = execution::Launch::InProcess,
        .composition = composition,
        .config_sha256 = std::string(plan->request().config_sha256()),
        .profile_sha256 = *local_hash,
        .entrypoint_sha256 = in.entrypoint_sha256,
        .activation_upper_us = activation,
        .activation_start_uptime_us = in.activation_start_uptime_us,
        .horizon_steps = horizon,
        .admitted_at = *time,
        .request_sha256 = *req_hash,
        .response_sha256 = *resp_hash,
        .native = native};
    if (!m.check_fresh({in.request, in.response, in.local_profile, in.candidate,
                        in.entrypoint_sha256, native},
                       *time))
      return fail("training_manifest");
    manifest_value = std::move(m);
    request_id = plan->response().request_id;
    held_v4.emplace(std::move(*plan));
  } else {
    auto plan = p::run::check_admitted(in.request, in.response, *time);
    if (!plan)
      return fail(plan.error() == p::Error::StaleArtifact
                      ? "authorization_expired"
                      : "authorization_invalid");
    auto profile = binding(in.local_profile, in.candidate, host, false);
    if (!profile) return std::unexpected(profile.error());
    strategy = plan->response().strategy;
    horizon = profile->horizon;
    if (strategy == Strategy::RescoreFusion) {
      auto checked = plan->audit();
      if (!checked.run_intent_and_evidence_bounds.costs)
        return fail("authorization_invalid");
      activation =
          checked.run_intent_and_evidence_bounds.costs->activation_upper_us;
    } else
      activation = 86400000000ULL;
    execution::ExecutionManifestV3 m{
        .schema = execution::ManifestV3Schema::V3,
        .launch = execution::Launch::InProcess,
        .strategy = strategy,
        .profile_sha256 = *local_hash,
        .entrypoint_sha256 = in.entrypoint_sha256,
        .activation_upper_us = activation,
        .activation_start_uptime_us = in.activation_start_uptime_us,
        .horizon_steps = horizon,
        .admitted_at = *time,
        .request_sha256 = *req_hash,
        .response_sha256 = *resp_hash,
        .native = native};
    if (native != profile->native) return fail("native_build_mismatch");
    if (!m.check_fresh({in.request, in.response, in.local_profile, in.candidate,
                        in.entrypoint_sha256, native},
                       *time))
      return fail("training_manifest");
    manifest_value = std::move(m);
    request_id = plan->response().request_id;
    held_v3.emplace(std::move(*plan));
  }
  auto published = publish(
      in, request_id,
      [&]() -> Result<std::string> {
        auto bytes = std::visit(
            [](const auto& m) { return execution::serialize_value(m); },
            manifest_value);
        if (!bytes) return fail("training_manifest");
        return std::move(*bytes);
      },
      [&]() -> Result<std::string> {
        if (held_v4) {
          auto checked = held_v4->audit();
          if (!checked) return fail("training_manifest");
          auto bytes = p::run_v4::serialize_value(*checked);
          if (!bytes) return fail("training_manifest");
          return wrap_audit(*bytes);
        }
        auto bytes = p::run::serialize_value(held_v3->audit());
        if (!bytes) return fail("training_manifest");
        return wrap_audit(*bytes);
      },
      storage);
  if (!published) return std::unexpected(published.error());
  auto session = v4 ? Session::checked_composed(horizon, horizon, composition,
                                                native, activation)
                    : Session::checked(horizon, horizon, strategy, native,
                                       activation, host.runtime_version);
  if (!session) return std::unexpected(session.error());
  return Admission{std::move(*session), std::move(published->first),
                   std::move(published->second)};
}
// Positional argument order matches the corresponding R runtime API.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
Result<Session> admit(std::string_view manifest, std::string_view expected,
                      std::string_view request, std::string_view response,
                      std::string_view profile, std::string_view candidate,
                      const HostIdentity& host) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  auto hash = digest(manifest);
  if (!hash) return std::unexpected(hash.error());
  if (*hash != expected) return fail("training_manifest");
  auto m = execution::ExecutionManifest::parse(manifest);
  if (!m || !m->check(request, response, profile, candidate))
    return fail("training_manifest");
  auto native = legacy_binding(profile, host);
  if (!native) return std::unexpected(native.error());
  return Session::checked(m->horizon_steps, m->horizon_steps, m->strategy,
                          *native, m->activation_upper_us,
                          host.runtime_version);
}
// Positional argument order matches the corresponding R runtime API.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
Result<Session> live_session(std::string_view profile, std::string_view raw,
                             std::string_view public_profile,
                             std::string_view candidate,
                             std::string_view strategy,
                             const HostIdentity& host) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (!execution::check_profile_link(profile, candidate, public_profile))
    return fail("profile_binding_mismatch");
  auto c = contract(raw, 1);
  if (!c) return std::unexpected(c.error());
  auto summary = p::profile::ProfileSummary::parse(public_profile);
  if (!summary) return fail("live_contract");
  auto hash = digest(public_profile);
  if (!hash) return std::unexpected(hash.error());
  if (c->schema != "akavion.live-contract.v1" ||
      c->acknowledgement != "acknowledged" || c->trial_id.size() != 32 ||
      c->report_sha256.size() != 64 || c->profile_sha256 != *hash ||
      !ranges(*c) || c->pairs < 3 || c->pairs > 8 ||
      summary->stack.runtime != p::profile::Runtime::V070)
    return fail("live_contract");
  auto s = execution::run_strategy_from_label(strategy);
  if (!s) return fail("live_contract");
  auto native = legacy_binding(profile, host);
  if (!native) return std::unexpected(native.error());
  return Session::checked(summary->lifecycle.horizon_steps,
                          c->warmup + c->window, *s, *native, 86400000000ULL,
                          host.runtime_version);
}
// Positional argument order matches the corresponding R runtime API.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
Result<Session> pilot_live_session(
    std::string_view local, std::string_view candidate, std::string_view raw,
    std::string_view strategy, std::string_view entrypoint,
    std::string_view artifact, const HostIdentity& host) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const bool v4 = strategy == "composed_exact";
  auto profile = binding(local, candidate, host, v4);
  if (!profile) return std::unexpected(profile.error());
  auto c = contract(raw, v4 ? 3 : 2);
  if (!c) return std::unexpected(c.error());
  auto s = execution::run_strategy_from_label(strategy);
  if (!v4 && !s) return fail("live_contract");
  if (c->schema !=
          (v4 ? "akavion.live-contract.v3" : "akavion.live-contract.v2") ||
      c->acknowledgement != "acknowledged" || !hex(c->trial_id, 32) ||
      !hex(c->report_sha256, 64) || (v4 && !hex(c->worker_id, 32)) ||
      c->profile_sha256 != profile->candidate_sha256 ||
      profile->entrypoint_sha256 != entrypoint ||
      profile->native.artifact_sha256 != artifact || !ranges(*c) ||
      (!v4 && (c->pairs < 3 || c->pairs > 8)) ||
      c->warmup + c->window >= profile->horizon)
    return fail("live_contract");
  if (v4)
    return Session::checked_composed(
        profile->horizon, c->warmup + c->window, Composition::ComposedExact,
        profile->native, p::run_v4::activation_upper_us);
  return Session::checked(profile->horizon, c->warmup + c->window, *s,
                          profile->native, 86400000000ULL,
                          host.runtime_version);
}
// Positional argument order matches the corresponding R runtime API.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
Result<std::string> check_live_arm(std::string_view raw,
                                   std::string_view worker,
                                   std::string_view trial,
                                   std::string_view native,
                                   std::string_view profile,
                                   std::string_view report) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (native.empty() || native.size() > 4096)
    return fail("live_binding_mismatch");
  auto n = execution::decode_native_binding(native);
  if (!n) return fail("live_binding_mismatch");
  auto r = execution::LiveArmLocalV2::parse(raw);
  if (!r || !r->check({worker, trial, *n, profile, report}))
    return fail("live_binding_mismatch");
  auto bytes = r->evidence.to_bytes();
  if (!bytes) return fail("live_binding_mismatch");
  return std::move(*bytes);
}
Result<void> write_record(const Session& session, std::string_view path,
                          std::string_view record, AdmissionStorage& storage) {
  if (!session.owns_record(record))
    return fail("native_record_failed_unknown_partial");
  auto r = storage.publish_terminal(path, record);
  if (!r) return fail("native_record_failed_unknown_partial");
  return {};
}
void Counters::observe(std::uint64_t step, std::optional<std::uint64_t> tokens,
                       std::optional<std::uint64_t> samples) noexcept {
  if (step >= completed_) {
    completed_ = step;
    tokens_ = tokens;
    samples_ = samples;
  }
}
void Counters::account_phase(std::uint64_t at) {
  if (!phase_) return;
  auto& total = phase_ns_[phase_->first];
  const auto delta = at >= phase_->second ? at - phase_->second : 0;
  total = std::numeric_limits<std::uint64_t>::max() - total < delta
              ? std::numeric_limits<std::uint64_t>::max()
              : total + delta;
}
Result<void> Counters::phase(std::string_view name, std::uint64_t at) {
  constexpr std::array phases{
      p::telemetry::Phase::Setup,      p::telemetry::Phase::Generation,
      p::telemetry::Phase::Scoring,    p::telemetry::Phase::Reference,
      p::telemetry::Phase::Reward,     p::telemetry::Phase::Update,
      p::telemetry::Phase::WeightSync, p::telemetry::Phase::Eval,
      p::telemetry::Phase::Checkpoint, p::telemetry::Phase::Idle,
      p::telemetry::Phase::Teardown};
  auto i = std::ranges::find_if(
      phases, [&](auto phase) { return p::telemetry::label(phase) == name; });
  if (i == phases.end()) return fail("invalid_phase");
  account_phase(at);
  phase_ = std::pair{*i, at};
  return {};
}
std::map<std::string, std::uint64_t> Counters::take_phase_ns(std::uint64_t at) {
  account_phase(at);
  if (phase_) phase_->second = std::max(phase_->second, at);
  auto prior = std::exchange(phase_ns_, {});
  std::map<std::string, std::uint64_t> out;
  for (auto [phase, ns] : prior) out.emplace(p::telemetry::label(phase), ns);
  return out;
}
std::tuple<std::uint64_t, std::optional<std::uint64_t>,
           std::optional<std::uint64_t>>
Counters::snapshot() const noexcept {
  return {completed_, tokens_, samples_};
}
Result<std::string> gpu_key(std::span<const std::uint8_t> secret,
                            std::string_view uuid) {
  if (secret.size() != 32 || uuid.empty() || uuid.size() > 128 ||
      !std::ranges::all_of(uuid, [](unsigned char c) { return c <= 127; }))
    return fail("gpu_identity_invalid");
  const auto bytes = std::span(
      reinterpret_cast<const std::uint8_t*>(uuid.data()), uuid.size());
  auto hash = p::crypto::hmac_sha256(secret, bytes);
  if (!hash) return fail("native_crypto_failed");
  auto text = p::crypto::lower_hex(*hash);
  if (!text) return fail("native_crypto_failed");
  return text->substr(0, 32);
}
Result<std::uint64_t> interval_union(
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans) {
  if (spans.size() > 16384 ||
      std::ranges::any_of(spans, [](auto s) { return s.first > s.second; }))
    return fail("interval_invalid");
  std::ranges::sort(spans);
  std::uint64_t total = 0, covered = 0;
  for (auto [start, end] : spans) {
    const auto floor = std::max(start, covered);
    if (end > floor)
      total +=
          end - floor;  // disjoint union in [0,UINT64_MAX], cannot overflow
    covered = std::max(covered, end);
  }
  return total;
}
}  // namespace akavion::runtime
