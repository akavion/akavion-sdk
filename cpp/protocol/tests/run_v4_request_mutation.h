// Development-only IntentV2 constructor mutations. Header: mode:u8,
// value:u64le.
#pragma once
#include "akavion/protocol/run_v4_request.h"
namespace akavion::protocol::m2f2_test {
inline std::expected<run_v4::IntentV2, Error> mutate(std::string_view bytes) {
  if (bytes.size() < 9 || bytes.size() > 9 + run::max_intent_bytes + 1)
    return std::unexpected(Error::InvalidArtifact);
  const auto mode = static_cast<unsigned char>(bytes[0]);
  std::uint64_t n{};
  for (std::size_t i = 0; i < 8; ++i)
    n |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[i + 1]))
         << (i * 8);
  auto value = run_v4::decode_intent(bytes.substr(9));
  if (!value) return value;
  switch (mode) {
    case 0:
      value->costs.reset();
      break;
    case 1:
      value->costs = run::Costs{};
      break;
    case 2:
      value->live_coverage.reset();
      break;
    case 3:
      if (!value->live_coverage) return std::unexpected(Error::InvalidArtifact);
      value->live_coverage->created_at = n;
      break;
    case 4:
      if (!value->live_coverage) return std::unexpected(Error::InvalidArtifact);
      value->live_coverage->counters.rollout_batches = n;
      break;
    case 5:
      if (!value->live_coverage) return std::unexpected(Error::InvalidArtifact);
      value->live_coverage->complete = n != 0;
      break;
    default:
      return std::unexpected(Error::InvalidArtifact);
  }
  return value;
}
}  // namespace akavion::protocol::m2f2_test
