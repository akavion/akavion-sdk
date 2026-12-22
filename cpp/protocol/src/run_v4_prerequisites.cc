#include "akavion/protocol/run_v4_prerequisites.h"

#include "akavion/protocol/configuration.h"
#include "akavion/protocol/crypto.h"
#include "akavion/protocol/qualification.h"
namespace akavion::protocol::run_v4 {
namespace {
std::string hash(std::string_view bytes) {
  const auto digest = crypto::sha256(std::span<const std::uint8_t>{
      reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
  if (!digest) throw PrerequisiteEvaluationFailure{};
  auto hex = crypto::lower_hex(*digest);
  if (!hex) throw PrerequisiteEvaluationFailure{};
  return std::move(*hex);
}
}  // namespace
std::expected<void, ReasonV4> composed_prerequisites(
    const RequestV4& req, [[maybe_unused]] std::uint64_t now) {
  using R = ReasonV4;
  // Match Rust's projection semantics: do not revalidate a projected profile
  // as ConfigurationV1, and do not add freshness or numerical admission.
  const auto parsed = configuration(req.profile());
  if (!parsed) return std::unexpected(R::LiveCoverageNotAdmissible);
  const auto& p = *parsed;
  if (!req.reports().empty()) {
    const auto r = qualification::Summary::parse(req.reports().front());
    if (!r || r->profile_id != p.profile_id || r->stack != p.stack ||
        r->device != p.device ||
        r->scope.weight_sync !=
            qualification::weight_sync_for_engine(p.method.weight_sync))
      return std::unexpected(R::ConfigurationMismatch);
  }
  if (const auto& live = req.intent().live_coverage) {
    const auto profile_hash = hash(req.profile());
    // Infrastructure failure throws separately: a domain mismatch is also a
    // possible Baseline reason, and must never stand in for a failed hash.
    if (live->profile_sha256 != profile_hash || live->stack != p.stack ||
        live->device != p.device || live->runtime != p.stack.runtime ||
        live->gradient_checkpointing != p.method.gradient_checkpointing ||
        live->horizon_steps != p.lifecycle.horizon_steps)
      return std::unexpected(R::ConfigurationMismatch);
    if (!req.reports().empty()) {
      const auto report_hash = hash(req.reports().front());
      if (live->report_sha256 != report_hash)
        return std::unexpected(R::ConfigurationMismatch);
    }
  }
  if (req.composition_requested() == strategy::Composition::Baseline)
    return std::unexpected(R::CustomerBaseline);
  if (req.intent().forecast !=
      ForecastModeV4::CustomerRequestedCompositionNoBenefitForecastAcknowledged)
    return std::unexpected(R::ForecastNotAcknowledged);
  const auto& b = p.observed.rescore_fusion_blockers;
  const auto mode = p.method.is_mode;
  if (!p.method.use_vllm || !p.method.is_correction || !p.method.beta_zero ||
      p.method.entropy_bonus ||
      !(mode == profile::IsMode::TokenMask ||
        mode == profile::IsMode::TokenTruncate ||
        mode == profile::IsMode::SequenceMask ||
        mode == profile::IsMode::SequenceTruncate) ||
      p.method.loss_type != profile::LossType::DrGrpo ||
      p.method.precision == profile::Precision::Fp16 ||
      p.method.loss_kernel != profile::LossKernel::TrlDefault ||
      p.geometry.num_iterations != 1 ||
      p.geometry.steps_per_generation !=
          p.geometry.gradient_accumulation_steps ||
      p.model.architecture != profile::Architecture::Dense ||
      p.model.class_ != profile::ModelClass::TransformersBuiltin ||
      p.model.family == profile::Family::Other ||
      p.observed.custom_forward_semantics || b.unrecognized_trainer_source ||
      b.stochastic_forward || b.no_engine_mismatch_correction ||
      b.misaligned_generation || b.unsupported_loss_type ||
      b.unknown_ratio_mode || b.multi_process ||
      p.device.kind != profile::DeviceKind::Cuda ||
      p.device.visible_devices != 1 ||
      p.device.cuda_model == profile::CudaModel::Other)
    return std::unexpected(R::LiveCoverageNotAdmissible);
  return {};
}
}  // namespace akavion::protocol::run_v4
