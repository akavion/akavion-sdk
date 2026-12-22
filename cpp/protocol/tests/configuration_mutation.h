// Test-only construction paths, independent from semantic validation/writing.
#pragma once
#include <cstdint>
#include <string_view>

#include "akavion/protocol/configuration.h"
#include "akavion/protocol/strategy_reference.h"
namespace m2e1_test {
inline std::uint64_t little(std::string_view bytes) {
  std::uint64_t n = 0;
  for (std::size_t i = 0; i < bytes.size(); ++i)
    n |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[i]))
         << (i * 8);
  return n;
}
inline std::expected<akavion::protocol::run_v4::ConfigurationV1,
                     akavion::protocol::Error>
mutate(std::string_view bytes) {
  using namespace akavion::protocol;
  if (bytes.size() < 9) return std::unexpected(Error::InvalidArtifact);
  auto c = run_v4::decode_value(bytes.substr(9));
  if (!c) return c;
  const auto n = little(bytes.substr(1, 8));
  switch (static_cast<unsigned char>(bytes[0])) {
    case 0:
      c->created_at = n;
      break;
    case 1:
      c->lifecycle.horizon_steps = n;
      break;
    case 2:
      c->lifecycle.cycle_steps = n;
      break;
    case 3:
      c->geometry.num_generations = n;
      break;
    case 4:
      c->geometry.per_device_train_batch_size = n;
      break;
    case 5:
      c->geometry.gradient_accumulation_steps = n;
      break;
    case 6:
      c->geometry.steps_per_generation = n;
      break;
    case 7:
      c->geometry.num_iterations = n;
      break;
    case 8:
      c->geometry.generation_batch_size = n;
      break;
    case 9:
      c->geometry.max_completion_length = n;
      break;
    case 10:
      c->model.params_log2 = n;
      break;
    case 11:
      c->model.trainable_params_log2 = n;
      break;
    case 12:
      c->method.lora_rank_log2 = n;
      break;
    case 13:
      c->device.visible_devices = n;
      break;
    case 14:
      if (n > 1) return std::unexpected(Error::InvalidArtifact);
      c->observed.rescore_pass_ran = n != 0;
      break;
    case 15:
      if (n > 1) return std::unexpected(Error::InvalidArtifact);
      c->observed.reference_pass_ran = n != 0;
      break;
    default:
      return std::unexpected(Error::InvalidArtifact);
  }
  return c;
}
inline std::expected<akavion::protocol::strategy::StrategyRef,
                     akavion::protocol::Error>
reference(std::string_view bytes) {
  using namespace akavion::protocol;
  if (bytes.size() != 40) return std::unexpected(Error::InvalidArtifact);
  const auto id = UuidV4::parse(bytes.substr(4));
  if (!id) return std::unexpected(Error::InvalidArtifact);
  // Exactly four bytes establish representability before the narrowing cast.
  return strategy::StrategyRef{
      *id, static_cast<std::uint32_t>(little(bytes.substr(0, 4)))};
}
}  // namespace m2e1_test
