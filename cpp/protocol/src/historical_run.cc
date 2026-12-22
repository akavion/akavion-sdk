#include "akavion/protocol/historical_run.h"

#include <algorithm>
#include <limits>

#include "akavion/protocol/crypto.h"
#include "historical_json.h"
namespace akavion::protocol::run {
namespace d = historical_detail;
namespace {
std::uint64_t sat_add(std::uint64_t a, std::uint64_t b) {
  return a > std::numeric_limits<std::uint64_t>::max() - b
             ? std::numeric_limits<std::uint64_t>::max()
             : a + b;
}
std::uint64_t sat_sub(std::uint64_t a, std::uint64_t b) {
  return a < b ? 0 : a - b;
}
std::string hash(std::string_view b) {
  auto digest = crypto::sha256(
      std::span{reinterpret_cast<const std::uint8_t*>(b.data()), b.size()});
  if (!digest) throw PrerequisiteEvaluationFailure{};
  auto h = crypto::lower_hex(*digest);
  if (!h) throw PrerequisiteEvaluationFailure{};
  return std::move(*h);
}
template <typename P>
std::expected<Forecast, Reason> prerequisites_for(
    const assessment::Request& req, std::uint64_t now, const P& p) {
  const auto horizon = p.lifecycle.horizon_steps;
  const auto observation = [&] {
    if constexpr (std::same_as<P, profile::ProfileSummary>)
      return p.lifecycle.child_wall_us;
    else
      return p.lifecycle.observation_wall_us;
  }();
  using R = Reason;
  using assessment::Permission;
  namespace q = qualification;
  if (!req.run_intent() || req.policy().rescore_fusion != Permission::Permitted)
    return std::unexpected(R::CustomerBaseline);
  const auto& intent = *req.run_intent();
  std::vector<std::pair<std::string_view, q::Summary>> reports;
  for (const auto& b : req.reports()) {
    auto r = q::Summary::parse(b);
    if (r && r->contract.bundle == q::Bundle::RescoreFusion)
      reports.emplace_back(b, std::move(*r));
  }
  if (reports.empty()) return std::unexpected(R::LiveBenefitUnmeasured);
  if (reports.size() != 1) return std::unexpected(R::NumericalNotBitwise);
  const auto& [raw, r] = reports.front();
  const auto& n = req.policy().numerics;
  const auto& numerics = r.contract.numerics;
  const bool allowed = (numerics.method == q::Method::Bitwise ? n.bitwise
                        : numerics.method == q::Method::DeterministicReplay
                            ? n.deterministic_replay
                            : n.native_floor) == Permission::Permitted;
  const bool bounds =
      numerics.method == q::Method::Bitwise ||
      (numerics.floor_factor_milli && n.max_floor_factor_milli &&
       *numerics.floor_factor_milli <= *n.max_floor_factor_milli &&
       numerics.allowance_ppb && n.max_allowance_ppb &&
       *numerics.allowance_ppb <= *n.max_allowance_ppb);
  if (!allowed || !bounds || r.profile_id != p.profile_id ||
      r.stack != p.stack ||
      r.scope.weight_sync != q::weight_sync_for_engine(p.method.weight_sync) ||
      r.device != p.device || r.created_at < p.created_at ||
      r.created_at > sat_add(now, 30) ||
      sat_sub(now, r.created_at) > req.policy().max_evidence_age_seconds ||
      !q::positive(r.verdict) || !r.candidate || !r.candidate->bitwise_a ||
      !r.candidate->bitwise_b || !r.candidate->repeatable ||
      r.candidate->coverage != q::Coverage::Observed || !r.controls ||
      !r.controls->reference_bitwise ||
      !r.controls->reference_frozen_and_buffers_equal ||
      !r.controls->repeat_bitwise)
    return std::unexpected(R::NumericalNotBitwise);
  if (!intent.live) return std::unexpected(R::LiveBenefitUnmeasured);
  const auto& l = *intent.live;
  const auto& b = p.observed.rescore_fusion_blockers;
  if ((p.stack.runtime != profile::Runtime::V050 &&
       p.stack.runtime != profile::Runtime::V060 &&
       p.stack.runtime != profile::Runtime::V070) ||
      !p.method.use_vllm || !p.method.is_correction || !p.method.beta_zero ||
      p.geometry.num_iterations != 1 ||
      p.geometry.steps_per_generation !=
          p.geometry.gradient_accumulation_steps ||
      p.model.architecture != profile::Architecture::Dense ||
      p.model.class_ != profile::ModelClass::TransformersBuiltin ||
      p.observed.custom_forward_semantics || p.method.entropy_bonus ||
      p.method.precision == profile::Precision::Fp16 ||
      p.method.loss_kernel != profile::LossKernel::TrlDefault ||
      p.model.family == profile::Family::Other ||
      (p.method.loss_type != profile::LossType::Grpo &&
       p.method.loss_type != profile::LossType::DrGrpo &&
       p.method.loss_type != profile::LossType::Dapo &&
       p.method.loss_type != profile::LossType::Luspo) ||
      b.unrecognized_trainer_source || b.stochastic_forward ||
      b.no_engine_mismatch_correction || b.misaligned_generation ||
      b.unsupported_loss_type || b.unknown_ratio_mode || b.multi_process ||
      r.contract.warmup_steps + r.contract.window_steps >= horizon)
    return std::unexpected(R::LiveEvidenceNotAdmissible);
  // Preserve short-circuit order: infrastructure hashing failures must escape
  // separately rather than become a domain reason usable by Baseline.
  if (!l.complete || l.source != Source::RuntimeObservation ||
      l.profile_sha256 != hash(req.profile()) || l.report_sha256 != hash(raw) ||
      l.runtime != p.stack.runtime || l.horizon_steps != horizon ||
      l.created_at < r.created_at || l.created_at > sat_add(now, 30) ||
      sat_sub(now, l.created_at) > req.policy().max_evidence_age_seconds ||
      l.pairs.size() < req.policy().min_timing_pairs ||
      std::ranges::any_of(l.pairs, [](const auto& v) {
        return !v.work_equal || !v.trajectory_equal || v.fused_batches == 0 ||
               v.fused_forwards == 0 || v.fallback_batches != 0;
      }))
    return std::unexpected(R::LiveEvidenceNotAdmissible);
  if (intent.forecast !=
      ForecastMode::ConditionalEmpiricalLivePrefixAcknowledged)
    return std::unexpected(R::ForecastNotAcknowledged);
  if (!intent.costs) return std::unexpected(R::CostScopeIncomplete);
  const auto& c = *intent.costs;
  if (req.reports().size() != 1 || !req.timings().empty() ||
      !req.session_exports().empty() || !c.complete ||
      c.activation_upper_us == 0 || c.profile_sha256 != l.profile_sha256 ||
      c.report_sha256 != l.report_sha256)
    return std::unexpected(R::CostScopeIncomplete);
  auto live_bytes = l.to_bytes();
  if (!live_bytes) return std::unexpected(R::CostScopeIncomplete);
  if (c.live_sha256 != hash(*live_bytes) || c.opened_at > p.created_at ||
      c.closed_at < l.created_at || c.closed_at > sat_add(now, 30) ||
      c.enclosing_wall_us < sat_add(sat_add(observation, r.cost.run_wall_us),
                                    l.all_in_host_wall_us))
    return std::unexpected(R::CostScopeIncomplete);
  auto saving = std::numeric_limits<std::uint64_t>::max();
  // Clang's unsigned 128-bit arithmetic exactly covers the Rust u128 products.
  __extension__ using U128 = unsigned __int128;
  for (const auto& pair : l.pairs) {
    if (pair.candidate_ns > pair.baseline_ns)
      return std::unexpected(R::LiveBenefitBelowThreshold);
    const auto delta = pair.baseline_ns - pair.candidate_ns;
    if (static_cast<U128>(delta) * 1000000 <
            static_cast<U128>(pair.baseline_ns) *
                req.policy().min_worst_pair_saving_ppm ||
        delta == 0)
      return std::unexpected(R::LiveBenefitBelowThreshold);
    saving = std::min(saving, delta);
  }
  const auto max = std::numeric_limits<std::uint64_t>::max();
  if (c.enclosing_wall_us > max - c.additional_cost_upper_us)
    return std::unexpected(R::CostScopeIncomplete);
  const auto subtotal = c.enclosing_wall_us + c.additional_cost_upper_us;
  if (subtotal > max - c.activation_upper_us)
    return std::unexpected(R::CostScopeIncomplete);
  const auto all = subtotal + c.activation_upper_us;
  if (static_cast<U128>(saving) * l.horizon_steps <=
      static_cast<U128>(all) * 1000 * l.window_steps)
    return std::unexpected(R::HorizonBelowForecastBreakEven);
  return Forecast{
      intent.forecast, Validation::CpuTestedOnlyCudaVllmUnvalidatedNoOutcome,
      l.horizon_steps, l.window_steps,
      saving,          all};
}
bool time(std::uint64_t v) { return v >= 1 && v <= 4102444800ULL; }
}  // namespace
std::expected<Forecast, Reason> fusion_prerequisites(
    const assessment::Request& req, std::uint64_t now) {
  const auto p = profile::ProfileArtifact::parse(req.profile());
  if (!p) return std::unexpected(Reason::LiveEvidenceNotAdmissible);
  return std::visit(
      [&](const auto& summary) -> std::expected<Forecast, Reason> {
        using P = std::decay_t<decltype(summary)>;
        if constexpr (std::same_as<P, profile::ProfileSummary>)
          return prerequisites_for(req, now, summary);
        else {
          if (summary.lifecycle.mode ==
                  profile::ProductiveMode::ProductiveObservation &&
              req.run_intent() &&
              req.policy().rescore_fusion == assessment::Permission::Permitted)
            return std::unexpected(Reason::CostScopeIncomplete);
          return prerequisites_for(req, now, summary);
        }
      },
      p->summary().value());
}
std::expected<Response, Error> decode_response(std::string_view bytes) {
  return d::decode<Response>(bytes, 131072);
}
std::expected<Forecast, Error> decode_forecast(std::string_view bytes) {
  return d::decode<Forecast>(bytes, 131072);
}
std::expected<std::string, Error> serialize_value(const Response& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> serialize_value(const Forecast& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> Response::to_bytes() const {
  auto b = d::serialize(*this);
  if (!b) return d::invalid;
  b->push_back('\n');
  if (b->size() > 16384) return d::invalid;
  return b;
}
// Preserve the fixed Rust public API parameter order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<CheckedRunPlan, Error> check_response(std::string_view request,
                                                    std::string_view response,
                                                    std::uint64_t now) {
  auto req = assessment::Request::parse(request, now);
  if (!req) return std::unexpected(req.error());
  if (!req->run_intent()) return d::invalid;
  auto r = d::decode<Response>(response, 16384);
  if (!r) return d::invalid;
  auto canonical = r->to_bytes();
  if (!canonical || *canonical != response) return d::invalid;
  try {
    if (r->request_id != req->request_id() ||
        r->request_sha256 != hash(request))
      return std::unexpected(Error::BindingMismatch);
    if (!time(r->issued_at) || r->issued_at < sat_sub(req->created_at(), 30) ||
        r->issued_at > now + 30 || r->expires_at <= r->issued_at ||
        r->expires_at > r->issued_at + 120 ||
        r->expires_at > req->created_at() + 300 || now >= r->expires_at)
      return std::unexpected(Error::StaleArtifact);
    auto p = profile::ProfileArtifact::parse(req->profile());
    if (!p) return std::unexpected(p.error());
    const auto runtime = p->summary().runtime();
    if ((runtime != profile::Runtime::V040 &&
         runtime != profile::Runtime::V050 &&
         runtime != profile::Runtime::V060 &&
         runtime != profile::Runtime::V070) ||
        p->summary().created_at() > now + 30 ||
        sat_sub(now, p->summary().created_at()) >
            req->policy().max_evidence_age_seconds)
      return std::unexpected(Error::StaleArtifact);
    if (r->strategy == Strategy::Baseline) {
      if (r->forecast || r->reason == Reason::ConditionalEmpiricalForecast)
        return d::invalid;
      auto f = fusion_prerequisites(*req, r->issued_at);
      if (r->reason != (f ? Reason::PrivateConservativePolicy : f.error()))
        return std::unexpected(Error::BindingMismatch);
    } else {
      auto f = fusion_prerequisites(*req, r->issued_at);
      if (!f) return std::unexpected(Error::UnpermittedAdvice);
      if (r->reason != Reason::ConditionalEmpiricalForecast ||
          (!r->forecast || *r->forecast != *f))
        return std::unexpected(Error::BindingMismatch);
    }
    auto profile_hash = hash(req->profile());
    std::vector<std::string> qualification;
    for (const auto& b : req->reports()) qualification.push_back(hash(b));
    return CheckedRunPlan(std::move(*r), std::move(profile_hash),
                          std::move(*p).into_summary(), req->policy(),
                          *req->run_intent(), std::move(qualification));
  } catch (const PrerequisiteEvaluationFailure&) {
    return d::invalid;
  }
}
std::expected<CheckedRunPlan, Error> check_admitted(std::string_view request,
                                                    std::string_view response,
                                                    std::uint64_t admitted) {
  auto plan = check_response(request, response, admitted);
  if (!plan) return std::unexpected(plan.error());
  if (admitted < plan->response().issued_at)
    return std::unexpected(Error::StaleArtifact);
  return plan;
}
// NOLINTEND(bugprone-easily-swappable-parameters)
RunAudit CheckedRunPlan::audit() const {
  return {"akavion.checked-run-audit.v1",
          response_,
          profile_sha256_,
          profile_,
          policy_,
          intent_,
          qualification_,
          "exact_request_response_binding_public_admission_premises",
          {"fresh_profile_native_artifact_and_abi",
           "factory_adapter_framework_pins", "realized_config_and_source",
           "activation_bound", "exact_step_order_and_partial_stop"},
          "customer_owned_process_self_reports_finite_site_observations_"
          "transitive_imports_unbound",
          "private_uncertified_selection",
          "ordinary_rust_python_os_checks_no_proof_attestation_gpu_speed_or_"
          "outcome_guarantee"};
}
std::expected<std::string, Error> serialize_value(const RunAudit& a) {
  std::string out = "{";
  bool okay = true, first = true;
  const auto item = [&](std::string_view key, const auto& v) {
    if (!first) out += ',';
    first = false;
    okay = d::base::write_string(out, key) && okay;
    out += ':';
    okay = d::write_value(out, v) && okay;
  };
  item("schema", a.schema);
  item("applied", a.applied);
  item("profile_sha256", a.profile_sha256);
  out += ",\"profile\":";
  auto profile = a.profile.value_bytes();
  if (!profile) return d::invalid;
  out += *profile;
  item("policy_permissions_and_numerics", a.policy_permissions_and_numerics);
  item("run_intent_and_evidence_bounds", a.run_intent_and_evidence_bounds);
  item("qualification_sha256", a.qualification_sha256);
  item("checked", a.checked);
  out += ",\"guards\":[";
  for (std::size_t i = 0; i < a.guards.size(); ++i) {
    if (i) out += ',';
    okay = d::write_value(out, a.guards[i]) && okay;
  }
  out += ']';
  item("assumptions", a.assumptions);
  item("policy", a.policy);
  item("limits", a.limits);
  out += '}';
  if (!okay) return d::invalid;
  return out;
}
}  // namespace akavion::protocol::run
