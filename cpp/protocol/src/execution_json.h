// Private shared execution codec/0.8 predicate. No historical predicate change.
#pragma once
#include "akavion/protocol/execution.h"
#include "run_v4_request_json.h"

namespace akavion::protocol::execution::detail {
namespace leaf = m2f2::detail;
using profile::detail::Field;
template <typename T>
struct Record {};
template <typename T>
struct Enum {};
template <>
struct Record<NativeBinding> {
  using T = NativeBinding;
  static constexpr auto fields = std::tuple{
      Field{"artifact_sha256", &T::artifact_sha256},
      Field{"build_identity", &T::build_identity}, Field{"abi", &T::abi}};
};
template <>
struct Record<ProductiveProfileBindingV3> {
  using T = ProductiveProfileBindingV3;
  static constexpr auto fields =
      std::tuple{Field{"schema", &T::schema},
                 Field{"status", &T::status},
                 Field{"runtime_version", &T::runtime_version},
                 Field{"profile_id", &T::profile_id},
                 Field{"candidate_sha256", &T::candidate_sha256},
                 Field{"entrypoint_sha256", &T::entrypoint_sha256},
                 Field{"native", &T::native},
                 Field{"rng_snapshot_sha256", &T::rng_snapshot_sha256, true}};
};
template <>
struct Record<ExecutionManifestV4> {
  using T = ExecutionManifestV4;
  static constexpr auto fields = std::tuple{
      Field{"schema", &T::schema},
      Field{"launch", &T::launch},
      Field{"composition", &T::composition},
      Field{"config_sha256", &T::config_sha256},
      Field{"profile_sha256", &T::profile_sha256},
      Field{"entrypoint_sha256", &T::entrypoint_sha256},
      Field{"activation_upper_us", &T::activation_upper_us},
      Field{"activation_start_uptime_us", &T::activation_start_uptime_us},
      Field{"horizon_steps", &T::horizon_steps},
      Field{"admitted_at", &T::admitted_at},
      Field{"request_sha256", &T::request_sha256},
      Field{"response_sha256", &T::response_sha256},
      Field{"native", &T::native}};
};
template <>
struct Enum<Launch> {
  static constexpr std::array values{Launch::InProcess};
};
template <>
struct Enum<LocalProfileStatus> {
  static constexpr std::array values{LocalProfileStatus::Complete};
};
template <>
struct Enum<ManifestV4Schema> {
  static constexpr std::array values{ManifestV4Schema::V4};
};
template <>
struct Enum<LocalProfileSchemaV3> {
  static constexpr std::array values{LocalProfileSchemaV3::V3};
};
template <>
struct Enum<profile::Runtime> : profile::detail::Enum<profile::Runtime> {};
template <typename T>
concept IsRecord = requires { Record<T>::fields; };
template <IsRecord T>
constexpr auto record_fields = [] {
  constexpr auto fields = Record<T>::fields;
  static_assert(
      std::apply(
          [](const auto&... field) {
            return (
                (!field.optional_omitted ||
                 leaf::Optional<std::remove_cvref_t<
                     decltype(std::declval<T&>().*(field.member))>>::value) &&
                ...);
          },
          fields),
      "Only std::optional execution fields may be omitted");
  return fields;
}();
template <typename T>
bool read_value(T& value, std::string_view bytes, bool artifact) {
  bytes = leaf::trim(bytes);
  if constexpr (IsRecord<T>) {
    if (bytes.empty() || bytes.front() != '{') return false;
    constexpr auto metadata = record_fields<T>;
    constexpr auto count = std::tuple_size_v<decltype(metadata)>;
    glz::inplace_vector<std::pair<std::string, glz::raw_json>, count> fields;
    if (glz::read<leaf::strict>(fields, bytes)) return false;
    std::array<bool, count> seen{};
    for (const auto& [key, raw] : fields) {
      bool found = false, okay = true;
      std::size_t index = 0;
      std::apply(
          [&](const auto&... field) {
            (
                [&] {
                  if (key == field.key) {
                    found = true;
                    if (seen[index] || (artifact && field.optional_omitted &&
                                        leaf::trim(raw.str) == "null"))
                      okay = false;
                    else {
                      seen[index] = true;
                      okay =
                          read_value(value.*(field.member), raw.str, artifact);
                    }
                  }
                  ++index;
                }(),
                ...);
          },
          metadata);
      if (!found || !okay) return false;
    }
    bool complete = true;
    std::size_t index = 0;
    std::apply(
        [&](const auto&... field) {
          ((complete = complete && (seen[index++] || field.optional_omitted)),
           ...);
        },
        metadata);
    return complete;
  } else if constexpr (leaf::Optional<T>::value) {
    if (bytes == "null") {
      value.reset();
      return true;
    }
    typename T::value_type inner{};
    if (!read_value(inner, bytes, artifact)) return false;
    value = std::move(inner);
    return true;
  } else if constexpr (requires { Enum<T>::values; }) {
    std::string text;
    if (glz::read<leaf::strict>(text, bytes)) return false;
    for (const auto candidate : Enum<T>::values) {
      if (text == label(candidate)) {
        value = candidate;
        return true;
      }
    }
    return false;
  } else
    return leaf::read_value(value, bytes);
}
template <typename T>
std::expected<T, Error> decode(std::string_view bytes, std::size_t cap,
                               bool artifact) {
  if (bytes.empty() || bytes.size() > cap) return leaf::invalid;
  glz::skip skipped{};
  if (glz::read<leaf::strict>(skipped, bytes)) return leaf::invalid;
  T value{};
  if (!read_value(value, bytes, artifact)) return leaf::invalid;
  return value;
}
template <typename T>
bool write_value(std::string& out, const T& value) {
  if constexpr (IsRecord<T>) {
    out += '{';
    bool first = true, okay = true;
    std::apply(
        [&](const auto&... field) {
          (
              [&] {
                const auto& member = value.*(field.member);
                if constexpr (leaf::Optional<
                                  std::remove_cvref_t<decltype(member)>>::value)
                  if (field.optional_omitted && !member) return;
                if (!first) out += ',';
                first = false;
                okay = leaf::write_string(out, field.key) && okay;
                out += ':';
                okay = write_value(out, member) && okay;
              }(),
              ...);
        },
        record_fields<T>);
    out += '}';
    return okay;
  } else if constexpr (leaf::Optional<T>::value) {
    if (value) return write_value(out, *value);
    out += "null";
    return true;
  } else
    return leaf::write_value(out, value);
}
template <typename T>
std::expected<std::string, Error> serialize(const T& value) {
  std::string out;
  if (!write_value(out, value)) return leaf::invalid;
  glz::skip skipped{};
  if (glz::read<leaf::strict>(skipped, out)) return leaf::invalid;
  return out;
}
inline bool hex(std::string_view text, std::size_t length) {
  return text.size() == length && std::ranges::all_of(text, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
inline bool valid_native_binding_v080(const NativeBinding& binding) {
  constexpr std::string_view prefix = "akavion-native-0.8.0:";
  constexpr std::string_view separator = ":abi3-py311:";
  std::string_view identity = binding.build_identity;
  if (!identity.starts_with(prefix)) return false;
  identity.remove_prefix(prefix.size());
  const auto split = identity.find(separator);
  if (split == std::string_view::npos) return false;
  const auto target = identity.substr(0, split);
  const auto digest = identity.substr(split + separator.size());
  return hex(binding.artifact_sha256, 64) && !target.empty() &&
         target.size() <= 64 &&
         std::ranges::all_of(target,
                             [](unsigned char c) {
                               return (c >= 'a' && c <= 'z') ||
                                      (c >= 'A' && c <= 'Z') ||
                                      (c >= '0' && c <= '9') || c == '_' ||
                                      c == '.' || c == '-';
                             }) &&
         hex(digest, 64) && binding.abi == "abi3-py311";
}
}  // namespace akavion::protocol::execution::detail
