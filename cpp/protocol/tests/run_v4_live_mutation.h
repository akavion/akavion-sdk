#pragma once
#include <cstdint>
#include <string_view>

#include "akavion/protocol/run_v4_live.h"
namespace akavion::protocol::m2f1_test {
// Ten-byte header: mode, reason index, LE u64; remainder is bounded Live DTO.
inline std::expected<run_v4::LiveV2, Error> mutate(std::string_view bytes) {
  const auto invalid = std::unexpected(Error::InvalidArtifact);
  if (bytes.size() < 10) return invalid;
  const auto mode = static_cast<unsigned char>(bytes[0]);
  const auto reason = static_cast<unsigned char>(bytes[1]);
  std::uint64_t n{};
  for (std::size_t i = 0; i < 8; ++i)
    n |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[i + 2]))
         << (i * 8);
  auto v = run_v4::decode_value<run_v4::LiveV2>(bytes.substr(10));
  if (!v) return invalid;
  switch (mode) {
    case 0:
      v->created_at = n;
      break;
    case 1:
      v->warmup_steps = n;
      break;
    case 2:
      v->window_steps = n;
      break;
    case 3:
      v->horizon_steps = n;
      break;
    case 4:
      v->all_in_host_wall_us = n;
      break;
    case 5:
      v->device.visible_devices = n;
      break;
    case 6:
      v->counters.rollout_batches = n;
      break;
    case 7:
      v->counters.one_forward_batches = n;
      break;
    case 8:
      v->counters.windows = n;
      break;
    case 9:
      v->counters.packed_windows = n;
      break;
    case 10:
      v->counters.all_zero_windows = n;
      break;
    case 11:
      v->counters.rows = n;
      break;
    case 12:
      v->counters.gradient_rows = n;
      break;
    case 13:
      v->counters.witness_rows = n;
      break;
    case 14:
      v->counters.probes = n;
      break;
    case 15:
      v->counters.probe_failures = n;
      break;
    case 16:
      v->counters.late_rescoring_passes = n;
      break;
    case 17:
      if (n > 1) return invalid;
      v->gradient_checkpointing = n != 0;
      break;
    case 18:
      if (n > 1) return invalid;
      v->complete = n != 0;
      break;
    case 19:
      if (n > 1) return invalid;
      v->counters.nonfinite_state = n != 0;
      break;
    case 20:
      if (n > 1) return invalid;
      v->counters.disabled = n != 0;
      break;
    case 21:
      if (n > 1) return invalid;
      v->counters.complete = n != 0;
      break;
    case 22:
      if (reason >= 19) return invalid;
      v->counters.pinned_batches
          .values[static_cast<run_v4::CoverageReason>(reason)] = n;
      break;
    case 23:
      if (reason >= 19) return invalid;
      v->counters.unpacked_windows
          .values[static_cast<run_v4::CoverageReason>(reason)] = n;
      break;
    case 24:
      if (reason >= 19) return invalid;
      v->counters.pinned_windows
          .values[static_cast<run_v4::CoverageReason>(reason)] = n;
      break;
    case 25:
      if (n > 16384) return invalid;
      v->trial_id = std::string(static_cast<std::size_t>(n), 'a');
      break;
    case 26:
      if (n > 16384) return invalid;
      v->profile_sha256 = std::string(static_cast<std::size_t>(n), 'a');
      break;
    case 27:
      if (n > 16384) return invalid;
      v->report_sha256 = std::string(static_cast<std::size_t>(n), 'a');
      break;
    case 28:
      if (n >= 6) return invalid;
      v->runtime = static_cast<profile::Runtime>(n);
      break;
    case 29:
      if (n >= 6) return invalid;
      v->stack.runtime = static_cast<profile::Runtime>(n);
      break;
    case 30:
      if (n >= 2) return invalid;
      v->stack.vllm = static_cast<profile::VllmVersion>(n);
      break;
    case 31:
      if (n >= 2) return invalid;
      v->source = static_cast<run::Source>(n);
      break;
    default:
      return invalid;
  }
  return v;
}
}  // namespace akavion::protocol::m2f1_test
