#include <cstdint>

#include "akavion/protocol/configuration.h"
#include "akavion/protocol/run_v4_prerequisites.h"
#include "akavion/protocol/strategy_config.h"
namespace akavion::protocol::strategy {
std::expected<void, Error> StrategyConfigV3::check_request(
    const run_v4::RequestV4& request) const {
  const auto valid = validate();
  if (!valid) return std::unexpected(valid.error());
  const auto digest = sha256();
  if (!digest) return std::unexpected(digest.error());
  const bool acknowledged =
      request.intent().forecast ==
      run_v4::ForecastModeV4::
          CustomerRequestedCompositionNoBenefitForecastAcknowledged;
  if (request.config_sha256() != *digest ||
      request.composition_requested() != composition ||
      request.policy() != policy ||
      acknowledged != no_benefit_forecast_acknowledged)
    return std::unexpected(Error::BindingMismatch);
  const auto snapshot = run_v4::configuration(request.profile());
  if (!snapshot) return std::unexpected(snapshot.error());
  const auto& p = *snapshot;
  std::uint16_t memory{};
  if (p.device.kind == profile::DeviceKind::Cpu &&
      p.device.cuda_model == profile::CudaModel::NotApplicable) {
    memory = 0;
  } else if (p.device.kind == profile::DeviceKind::Cuda) {
    switch (p.device.cuda_model) {
      case profile::CudaModel::A100Sxm440gb:
        memory = 40;
        break;
      case profile::CudaModel::A100Sxm480gb:
      case profile::CudaModel::H100Sxm580gb:
        memory = 80;
        break;
      case profile::CudaModel::L4:
        memory = 24;
        break;
      default:
        return std::unexpected(Error::BindingMismatch);
    }
  } else {
    return std::unexpected(Error::BindingMismatch);
  }
  const auto& c = capabilities;
  if (static_cast<std::uint64_t>(c.gpu_count) != p.device.visible_devices ||
      c.memory_gib_per_gpu != memory ||
      c.dense_model != (p.model.architecture == profile::Architecture::Dense) ||
      c.single_process == p.observed.rescore_fusion_blockers.multi_process ||
      c.vllm != p.method.use_vllm)
    return std::unexpected(Error::BindingMismatch);
  try {
    const auto prerequisites =
        run_v4::composed_prerequisites(request, request.created_at());
    if (!prerequisites &&
        prerequisites.error() == run_v4::ReasonV4::ConfigurationMismatch)
      return std::unexpected(Error::BindingMismatch);
  } catch (const run_v4::PrerequisiteEvaluationFailure&) {
    return std::unexpected(Error::InvalidArtifact);
  }
  return {};
}
}  // namespace akavion::protocol::strategy
