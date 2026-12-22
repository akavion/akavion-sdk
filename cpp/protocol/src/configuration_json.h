// Private M2e1 codec. Reuses only profile record/enum metadata, never its
// semantic validation. Bounded decode and unrestricted owned value writing.
#pragma once
#include <algorithm>
#include <array>
#include <charconv>
#include <glaze/containers/inplace_vector.hpp>
#include <glaze/glaze.hpp>
#include <type_traits>

#include "akavion/protocol/configuration.h"
#include "akavion/protocol/strategy_reference.h"
#include "profile_json.h"
namespace akavion::protocol::m2e1::detail {
using profile::detail::Field;
template <typename T>
struct Record {};
template <typename T>
struct Enum {};
struct ReferenceWire {
  std::string strategy_id;
  std::uint32_t version{};
};
template <>
struct Record<ReferenceWire> {
  using T = ReferenceWire;
  static constexpr auto fields = std::tuple{
      Field{"strategy_id", &T::strategy_id}, Field{"version", &T::version}};
};
template <>
struct Record<run_v4::ConfigurationLifecycle> {
  using T = run_v4::ConfigurationLifecycle;
  static constexpr auto fields =
      std::tuple{Field{"horizon_steps", &T::horizon_steps},
                 Field{"cycle_steps", &T::cycle_steps}};
};
template <>
struct Record<run_v4::ConfigurationV1> {
  using T = run_v4::ConfigurationV1;
  static constexpr auto fields = std::tuple{
      Field{"schema", &T::schema},         Field{"profile_id", &T::profile_id},
      Field{"created_at", &T::created_at}, Field{"framework", &T::framework},
      Field{"stack", &T::stack},           Field{"device", &T::device},
      Field{"lifecycle", &T::lifecycle},   Field{"geometry", &T::geometry},
      Field{"method", &T::method},         Field{"model", &T::model},
      Field{"observed", &T::observed}};
};
template <>
struct Enum<run_v4::ConfigurationSchema> {
  static constexpr std::array values{run_v4::ConfigurationSchema::V1};
};
template <>
struct Enum<strategy::OnUnavailable> {
  static constexpr std::array values{strategy::OnUnavailable::Refuse,
                                     strategy::OnUnavailable::Baseline};
};
template <>
struct Enum<strategy::VersionState> {
  static constexpr std::array values{strategy::VersionState::Draft,
                                     strategy::VersionState::Approved,
                                     strategy::VersionState::Revoked};
};
template <>
struct Enum<strategy::VersionAction> {
  static constexpr std::array values{
      strategy::VersionAction::Submitted, strategy::VersionAction::Approved,
      strategy::VersionAction::Acknowledged, strategy::VersionAction::Revoked};
};
constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
struct StrictOptions : glz::opts {
  bool validate_skipped = true;
  bool validate_trailing_whitespace = true;
  bool validate_utf8 = true;
  bool concatenate = true;
};
constexpr auto strict = [] {
  StrictOptions options{};
  options.null_terminated = false;
  options.comments = false;
  options.minified = false;
  options.partial_read = false;
  options.internal = 0;
  return options;
}();
struct WriteOptions : glz::opts {
  bool escape_control_characters = true;
};
constexpr WriteOptions write_options{};
inline std::string_view trim(std::string_view bytes) {
  const auto first = bytes.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return {};
  return bytes.substr(first, bytes.find_last_not_of(" \t\r\n") - first + 1);
}
template <typename T>
struct Optional : std::false_type {};
template <typename T>
struct Optional<std::optional<T>> : std::true_type {};
template <typename T>
concept IsRecord = requires { detail::Record<T>::fields; } ||
                   requires { profile::detail::Record<T>::fields; };
template <typename T>
constexpr auto fields_for() {
  if constexpr (requires { detail::Record<T>::fields; })
    return detail::Record<T>::fields;
  else
    return profile::detail::Record<T>::fields;
}
template <typename T>
constexpr auto enum_values() {
  if constexpr (requires { detail::Enum<T>::values; })
    return detail::Enum<T>::values;
  else
    return profile::detail::Enum<T>::values;
}
template <IsRecord T>
constexpr auto record_fields = [] {
  constexpr auto fields = fields_for<T>();
  static_assert(
      std::apply(
          [](const auto&... field) {
            return (
                (!field.optional_omitted ||
                 (std::is_same_v<T, profile::Method> &&
                  field.key == "weight_sync" &&
                  Optional<std::remove_cvref_t<
                      decltype(std::declval<T&>().*(field.member))>>::value)) &&
                ...);
          },
          fields),
      "Only optional Method::weight_sync may be omitted");
  return fields;
}();

// Each call owns at most its declared record's fields (max 14). The bounded
// Glaze container stays local: 9.1.0 cannot move its nontrivial pair elements.
// Nested raw_json strings own storage; no map overwrites duplicate keys, and
// keys are decoded before occurrence checks, including escaped aliases.
template <typename T>
bool read_value(T& value, std::string_view bytes, bool artifact) {
  bytes = trim(bytes);
  if constexpr (IsRecord<T>) {
    constexpr auto metadata = record_fields<T>;
    constexpr auto count = std::tuple_size_v<decltype(metadata)>;
    if (bytes.empty() || bytes.front() != '{') return false;
    glz::inplace_vector<std::pair<std::string, glz::raw_json>, count> fields;
    if (glz::read<strict>(fields, bytes)) return false;
    std::array<bool, count> seen{};
    for (const auto& [key, raw] : fields) {
      bool found = false;
      bool valid = true;
      std::size_t index = 0;
      std::apply(
          [&](const auto&... field) {
            (
                [&] {
                  if (key == field.key) {
                    found = true;
                    if (seen[index] ||
                        (artifact && std::is_same_v<T, profile::Method> &&
                         field.optional_omitted && trim(raw.str) == "null"))
                      valid = false;
                    else {
                      seen[index] = true;
                      valid =
                          read_value(value.*(field.member), raw.str, artifact);
                    }
                  }
                  ++index;
                }(),
                ...);
          },
          metadata);
      if (!found || !valid) return false;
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
  } else if constexpr (Optional<T>::value) {
    if (bytes == "null") {
      value.reset();
      return true;
    }
    typename T::value_type inner{};
    if (!read_value(inner, bytes, artifact)) return false;
    value = inner;
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    std::string text;
    if (glz::read<strict>(text, bytes)) return false;
    for (auto candidate : enum_values<T>()) {
      if (text == label(candidate)) {
        value = candidate;
        return true;
      }
    }
    return false;
  } else if constexpr ((std::is_same_v<T, std::uint64_t> ||
                        std::is_same_v<T, std::uint32_t>)) {
    // serde_json rejects integer exponent/fraction forms and negative zero.
    if (bytes.empty() || !std::ranges::all_of(bytes, [](char c) {
          return c >= '0' && c <= '9';
        }))
      return false;
    const auto parsed =
        std::from_chars(bytes.data(), bytes.data() + bytes.size(), value);
    return parsed.ec == std::errc{} &&
           parsed.ptr == bytes.data() + bytes.size();
  } else {
    return !glz::read<strict>(value, bytes);
  }
}
template <typename T>
std::expected<T, Error> decode(std::string_view bytes, bool artifact) {
  if (bytes.empty() || bytes.size() > 8192) return invalid;
  // Mandatory whole-document syntax/UTF-8 validation before pair extraction:
  // Glaze's pair reader alone accepts missing and trailing commas. This pass
  // has Glaze's fixed nesting limit; typed extraction follows a fixed tree.
  glz::skip skipped{};
  if (glz::read<strict>(skipped, bytes)) return invalid;
  T value{};
  if (!read_value(value, bytes, artifact)) return invalid;
  return value;
}

inline bool write_string(std::string& out, std::string_view text) {
  std::string encoded;
  if (glz::write<write_options>(text, encoded)) return false;
  // serde_json uses lowercase hex for control escapes, Glaze uses uppercase.
  for (std::size_t i = 0; i < encoded.size(); ++i) {
    if (encoded[i] != '\\' || i + 1 >= encoded.size()) continue;
    if (encoded[i + 1] == 'u' && encoded.size() - i >= 6) {
      for (std::size_t j = i + 2; j < i + 6; ++j)
        if (encoded[j] >= 'A' && encoded[j] <= 'F')
          encoded[j] = static_cast<char>(encoded[j] - 'A' + 'a');
      i += 5;
    } else
      ++i;
  }
  out += encoded;
  return true;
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
                if constexpr (Optional<
                                  std::remove_cvref_t<decltype(member)>>::value)
                  if (field.optional_omitted && !member) return;
                if (!first) out += ',';
                first = false;
                okay = write_string(out, field.key) && okay;
                out += ':';
                okay = write_value(out, member) && okay;
              }(),
              ...);
        },
        record_fields<T>);
    out += '}';
    return okay;
  } else if constexpr (Optional<T>::value) {
    if (value) return write_value(out, *value);
    out += "null";
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    const auto name = label(value);
    return !name.empty() && write_string(out, name);
  } else if constexpr (std::is_same_v<T, std::string>) {
    return write_string(out, value);
  } else if constexpr (std::is_same_v<T, bool>) {
    out += value ? "true" : "false";
    return true;
  } else {
    std::array<char, 20> digits{};
    const auto result =
        std::to_chars(digits.data(), digits.data() + digits.size(), value);
    if (result.ec != std::errc{}) return false;
    out.append(digits.data(),
               static_cast<std::size_t>(result.ptr - digits.data()));
    return true;
  }
}
template <typename T>
std::expected<std::string, Error> serialize(const T& value) {
  std::string out;
  if (!write_value(out, value)) return invalid;
  glz::skip skipped{};
  if (glz::read<strict>(skipped, out)) return invalid;
  return out;
}
// Reject forged C++ enum values without imposing profile-only numeric caps.
template <typename T>
bool enums_valid(const T& value) {
  if constexpr (IsRecord<T>)
    return std::apply(
        [&](const auto&... field) {
          return (enums_valid(value.*(field.member)) && ...);
        },
        record_fields<T>);
  else if constexpr (Optional<T>::value)
    return !value || enums_valid(*value);
  else if constexpr (std::is_enum_v<T>)
    return !label(value).empty();
  else
    return true;
}
}  // namespace akavion::protocol::m2e1::detail
