// Test-only operation inventory shared by the driver and coverage harness.
#pragma once
#include <array>
#include <cstdlib>
#include <string>
#include <string_view>
#include <type_traits>

#include "akavion/protocol/strategy_config.h"
namespace m2e2_test {
using namespace akavion::protocol;
inline void check(bool okay) {
  if (!okay) std::abort();
}
inline std::string hex(std::string_view bytes) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string out;
  for (const auto c : bytes) {
    const auto b = static_cast<unsigned char>(c);
    out += digits[b >> 4];
    out += digits[b & 15];
  }
  return out;
}
inline std::uint64_t little(std::string_view bytes) {
  std::uint64_t n = 0;
  for (std::size_t i = 0; i < bytes.size(); ++i)
    n |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[i]))
         << (8 * i);
  return n;
}
struct PolicyMutation {
  unsigned char mode;
  std::uint64_t value;
};
inline bool mutate_policy(assessment::Policy& p, PolicyMutation mutation) {
  const auto [mode, n] = mutation;
  switch (mode) {
    case 0:
      p.min_timing_pairs = n;
      break;
    case 1:
      p.min_worst_pair_saving_ppm = n;
      break;
    case 2:
      p.max_evidence_age_seconds = n;
      break;
    case 3:
      p.numerics.max_floor_factor_milli = n;
      break;
    case 4:
      p.numerics.max_allowance_ppb = n;
      break;
    case 5:
      p.numerics.max_floor_factor_milli.reset();
      break;
    case 6:
      p.numerics.max_allowance_ppb.reset();
      break;
    default:
      return false;
  }
  return true;
}
template <typename T>
std::expected<T, Error> mutate(std::string_view bytes) {
  if (bytes.size() < 9) return std::unexpected(Error::InvalidArtifact);
  std::expected<T, Error> value = [&] {
    if constexpr (std::same_as<T, assessment::Policy>)
      return assessment::decode_policy(bytes.substr(9));
    else if constexpr (std::same_as<T, strategy::StrategyConfigV2>)
      return strategy::decode_config_v2(bytes.substr(9));
    else
      return strategy::decode_config_v3(bytes.substr(9));
  }();
  if (!value) return value;
  const auto mode = static_cast<unsigned char>(bytes[0]);
  const auto n = little(bytes.substr(1, 8));
  if constexpr (std::same_as<T, assessment::Policy>) {
    if (!mutate_policy(*value, {mode, n}))
      return std::unexpected(Error::InvalidArtifact);
  } else {
    if (mode < 7) {
      if (!mutate_policy(value->policy, {mode, n}))
        return std::unexpected(Error::InvalidArtifact);
    } else
      switch (mode) {
        case 7:
          if (n > 255) return std::unexpected(Error::InvalidArtifact);
          value->capabilities.gpu_count = static_cast<std::uint8_t>(n);
          break;
        case 8:
          if (n > 65535) return std::unexpected(Error::InvalidArtifact);
          value->capabilities.memory_gib_per_gpu =
              static_cast<std::uint16_t>(n);
          break;
        case 9:
          if (n > 300) return std::unexpected(Error::InvalidArtifact);
          if constexpr (std::same_as<T, strategy::StrategyConfigV3>)
            value->required_evidence.assign(
                static_cast<std::size_t>(n),
                strategy::EvidenceKindV3::Qualification);
          else
            value->required_evidence.assign(
                static_cast<std::size_t>(n),
                strategy::EvidenceKind::Qualification);
          break;
        case 10:
          if constexpr (std::same_as<T, strategy::StrategyConfigV3>) {
            if (n > 300) return std::unexpected(Error::InvalidArtifact);
            value->methods.assign(static_cast<std::size_t>(n),
                                  strategy::MethodV3::RescoreFusion);
          } else
            return std::unexpected(Error::InvalidArtifact);
          break;
        case 11:
          if (n > 1) return std::unexpected(Error::InvalidArtifact);
          value->capabilities.dense_model = n != 0;
          break;
        case 12:
          if (n > 1) return std::unexpected(Error::InvalidArtifact);
          value->capabilities.single_process = n != 0;
          break;
        case 13:
          if (n > 1) return std::unexpected(Error::InvalidArtifact);
          value->capabilities.vllm = n != 0;
          break;
        default:
          return std::unexpected(Error::InvalidArtifact);
      }
  }
  return value;
}
template <typename T>
std::string dto(const std::expected<T, Error>& value) {
  if (!value) return "invalid_artifact";
  using assessment::serialize_value;
  using strategy::serialize_value;
  const auto out = serialize_value(*value);
  check(bool(out));
  std::string reply = "ok\t" + hex(*out);
  // Verify owned writer/decoder equality only inside the documented subset.
  if constexpr (std::same_as<T, assessment::Policy>) {
    if (out->size() <= assessment::max_policy_file_bytes) {
      const auto again = assessment::decode_policy(*out);
      check(again && *again == *value);
    }
  } else if constexpr (std::same_as<T, strategy::StrategyConfigV2>) {
    if (out->size() <= strategy::max_config_bytes) {
      const auto again = strategy::decode_config_v2(*out);
      check(again && *again == *value);
    }
  } else if constexpr (std::same_as<T, strategy::StrategyConfigV3>) {
    if (out->size() <= strategy::max_config_bytes) {
      const auto again = strategy::decode_config_v3(*out);
      check(again && *again == *value);
    }
  }
  if constexpr (requires { value->validate(); }) {
    const bool valid = bool(value->validate());
    reply += valid ? "\tvalid" : "\tinvalid";
    const auto canonical = value->canonical_bytes();
    check(bool(canonical) == valid);
    reply += "\t" + (canonical ? hex(*canonical) : "-");
    if (canonical) {
      check(*canonical == *out);
      const auto again = T::parse(*canonical);
      check(again && *again == *value);
    }
  }
  if constexpr (std::same_as<T, assessment::Policy>)
    reply += value->validate_composed_v3() ? "\tcomposed" : "\tnot_composed";
  if constexpr (std::same_as<T, strategy::StrategyConfigV3>) {
    const auto digest = value->sha256();
    check(bool(digest) == bool(value->validate()));
    reply += "\t" + (digest ? *digest : "-");
  }
  return reply;
}
struct Operation {
  std::string_view name;
  std::string_view payload;
};
inline std::string operation(Operation input) {
  const auto [op, bytes] = input;
  using namespace assessment;
  using namespace strategy;
  if (op == "m2e2_policy") return dto(Policy::parse(bytes));
  if (op == "m2e2_policy_dto") return dto(decode_policy(bytes));
  if (op == "m2e2_numerics") return dto(decode_numerics(bytes));
  if (op == "m2e2_caps") return dto(decode_capabilities(bytes));
  if (op == "m2e2_v2") return dto(StrategyConfigV2::parse(bytes));
  if (op == "m2e2_v2_dto") return dto(decode_config_v2(bytes));
  if (op == "m2e2_v3") return dto(StrategyConfigV3::parse(bytes));
  if (op == "m2e2_v3_dto") return dto(decode_config_v3(bytes));
  if (op == "m2e2_policy_mutate") return dto(mutate<Policy>(bytes));
  if (op == "m2e2_v2_mutate") return dto(mutate<StrategyConfigV2>(bytes));
  if (op == "m2e2_v3_mutate") return dto(mutate<StrategyConfigV3>(bytes));
  if (op == "m2e2_any") {
    const auto value = parse_any(bytes);
    if (!value) return "invalid_artifact";
    const auto out = strategy::serialize_value(*value);
    check(bool(out));
    return "ok\t" + hex(*out) +
           (std::holds_alternative<StrategyConfigV3>(*value) ? "\tv3" : "\tv2");
  }
  if (op == "m2e2_mapping") {
    const auto value = decode_config_scalar<Composition>(bytes);
    if (!value) return "invalid_artifact";
    const auto mapped = strategy::semantics(*value);
    check(bool(mapped));
    return dto(mapped);
  }
  if (op == "m2e2_PolicySchema")
    return dto(assessment::decode_scalar<PolicySchema>(bytes));
  if (op == "m2e2_PolicyScope")
    return dto(assessment::decode_scalar<PolicyScope>(bytes));
  if (op == "m2e2_Permission")
    return dto(assessment::decode_scalar<Permission>(bytes));
  if (op == "m2e2_ExperimentalAck")
    return dto(assessment::decode_scalar<ExperimentalAck>(bytes));
  if (op == "m2e2_ConfigSchema")
    return dto(decode_config_scalar<ConfigSchema>(bytes));
  if (op == "m2e2_EvidenceKind")
    return dto(decode_config_scalar<EvidenceKind>(bytes));
  if (op == "m2e2_ConfigSchemaV3")
    return dto(decode_config_scalar<ConfigSchemaV3>(bytes));
  if (op == "m2e2_Composition")
    return dto(decode_config_scalar<Composition>(bytes));
  if (op == "m2e2_MethodV3") return dto(decode_config_scalar<MethodV3>(bytes));
  if (op == "m2e2_EvidenceKindV3")
    return dto(decode_config_scalar<EvidenceKindV3>(bytes));
  if (op == "m2e2_SemanticsV3")
    return dto(decode_config_scalar<SemanticsV3>(bytes));
  if (op == "m2e2_Strategy")
    return dto(decode_config_scalar<assessment::run::Strategy>(bytes));
  if (op == "m2e2_Semantics")
    return dto(decode_config_scalar<assessment::run::Semantics>(bytes));
  return "invalid_artifact";
}
inline constexpr std::array<std::string_view, 26> operations{
    "m2e2_policy",
    "m2e2_policy_dto",
    "m2e2_numerics",
    "m2e2_caps",
    "m2e2_v2",
    "m2e2_v2_dto",
    "m2e2_v3",
    "m2e2_v3_dto",
    "m2e2_any",
    "m2e2_mapping",
    "m2e2_policy_mutate",
    "m2e2_v2_mutate",
    "m2e2_v3_mutate",
    "m2e2_PolicySchema",
    "m2e2_PolicyScope",
    "m2e2_Permission",
    "m2e2_ExperimentalAck",
    "m2e2_ConfigSchema",
    "m2e2_EvidenceKind",
    "m2e2_ConfigSchemaV3",
    "m2e2_Composition",
    "m2e2_MethodV3",
    "m2e2_EvidenceKindV3",
    "m2e2_SemanticsV3",
    "m2e2_Strategy",
    "m2e2_Semantics"};
}  // namespace m2e2_test
