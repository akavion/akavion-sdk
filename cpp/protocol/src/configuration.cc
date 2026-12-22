#include "akavion/protocol/configuration.h"

#include <algorithm>
#include <array>

#include "configuration_json.h"
namespace akavion::protocol::run_v4 {
namespace d = m2e1::detail;
std::string_view label(ConfigurationSchema value) noexcept {
  switch (value) {
    case ConfigurationSchema::V1:
      return "akavion.run-configuration.v1";
  }
  return {};
}
std::expected<void, Error> ConfigurationV1::validate() const {
  const auto& g = geometry;
  if (!d::enums_valid(*this) || profile_id.size() != 32 ||
      !std::ranges::all_of(profile_id,
                           [](char c) {
                             return (c >= '0' && c <= '9') ||
                                    (c >= 'a' && c <= 'f');
                           }) ||
      created_at == 0 || created_at > 4102444800ULL ||
      stack.runtime != profile::Runtime::V080 || lifecycle.horizon_steps == 0 ||
      lifecycle.horizon_steps > 10000000 || lifecycle.cycle_steps == 0)
    return d::invalid;
  const std::array counts{g.num_generations,
                          g.per_device_train_batch_size,
                          g.gradient_accumulation_steps,
                          g.steps_per_generation,
                          g.num_iterations,
                          g.generation_batch_size,
                          g.max_completion_length};
  // Both factors and divisor are gated BEFORE multiplication/modulo. The
  // maximum product is 2^40, representable in u64; cycle has no shape cap.
  if (std::ranges::any_of(counts, [](auto n) { return n == 0 || n > 1048576; }))
    return d::invalid;
  if (g.generation_batch_size !=
          g.per_device_train_batch_size * g.steps_per_generation ||
      g.generation_batch_size % g.num_generations != 0 ||
      model.params_log2 > 63 ||
      model.trainable_params_log2 > model.params_log2 ||
      (method.lora_rank_log2 && *method.lora_rank_log2 > 20) ||
      method.use_vllm != (method.vllm_mode == profile::VllmMode::Colocate) ||
      method.use_vllm != (stack.vllm == profile::VllmVersion::V0230) ||
      observed.rescore_pass_ran || observed.reference_pass_ran ||
      (device.kind == profile::DeviceKind::Cpu &&
       (device.visible_devices != 0 ||
        device.cuda_model != profile::CudaModel::NotApplicable)) ||
      (device.kind == profile::DeviceKind::Cuda &&
       (device.visible_devices == 0 || device.visible_devices > 64 ||
        device.cuda_model == profile::CudaModel::NotApplicable)))
    return d::invalid;
  return {};
}
std::expected<ConfigurationV1, Error> decode_value(std::string_view bytes) {
  return d::decode<ConfigurationV1>(bytes, false);
}
std::expected<std::string, Error> serialize_value(
    const ConfigurationV1& value) {
  return d::serialize(value);
}
std::expected<ConfigurationV1, Error> configuration(std::string_view bytes) {
  // Every Rust success branch is capped at 8192. Early refusal preserves the
  // accepted set and InvalidArtifact while bounding Rust's uncapped schema
  // probe.
  if (bytes.empty() || bytes.size() > 8192) return d::invalid;
  // Bounded schema probe: neither accepted root can exceed the profile's
  // 18 fields. Validate whole syntax/UTF-8 before decoded-key extraction.
  glz::skip skipped{};
  if (glz::read<d::strict>(skipped, bytes)) return d::invalid;
  glz::inplace_vector<std::pair<std::string, glz::raw_json>, 18> fields;
  if (glz::read<d::strict>(fields, bytes)) return d::invalid;
  std::optional<std::string> schema;
  for (const auto& [key, raw] : fields) {
    if (key != "schema") continue;
    if (schema) return d::invalid;
    std::string name;
    if (glz::read<d::strict>(name, raw.str)) return d::invalid;
    schema = std::move(name);
  }
  if (!schema) return d::invalid;
  if (*schema == label(ConfigurationSchema::V1)) {
    auto c = d::decode<ConfigurationV1>(bytes, true);
    if (!c || !c->validate()) return d::invalid;
    return c;
  }
  // The profile parser checks its own schema, observations and provenance.
  // Its successful projection deliberately skips configuration validation.
  auto p = profile::ProfileSummaryV2::parse(bytes);
  if (!p) return d::invalid;
  return ConfigurationV1{ConfigurationSchema::V1,
                         std::move(p->profile_id),
                         p->created_at,
                         p->framework,
                         p->stack,
                         p->device,
                         {p->lifecycle.horizon_steps, p->lifecycle.cycle_steps},
                         p->geometry,
                         p->method,
                         p->model,
                         p->observed};
}
}  // namespace akavion::protocol::run_v4
