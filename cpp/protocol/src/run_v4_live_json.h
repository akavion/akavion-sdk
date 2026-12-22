// Private bounded object/occurrence codec; no permissive DOM or key overwrite.
#pragma once
#include <algorithm>
#include <array>
#include <charconv>
#include <glaze/containers/inplace_vector.hpp>
#include <glaze/glaze.hpp>
#include <optional>
#include <type_traits>

#include "run_v4_live_metadata.h"
namespace akavion::protocol::m2f1::detail {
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
concept IsRecord = requires { Record<T>::fields; } ||
                   requires { profile::detail::Record<T>::fields; };
template <typename T>
constexpr auto fields_for() {
  if constexpr (requires { Record<T>::fields; })
    return Record<T>::fields;
  else
    return profile::detail::Record<T>::fields;
}
template <typename T>
constexpr auto enum_values() {
  if constexpr (requires { Enum<T>::values; })
    return Enum<T>::values;
  else
    return profile::detail::Enum<T>::values;
}
template <IsRecord T>
constexpr auto record_fields = [] {
  constexpr auto fields = fields_for<T>();
  static_assert(std::apply(
                    [](const auto&... field) {
                      return ((!field.optional_omitted) && ...);
                    },
                    fields),
                "Every M2f1 record field is required");
  return fields;
}();

// Each call owns at most its declared record fields (19), or 19 map entries.
// The bounded Glaze container stays local: 9.1.0 cannot move its nontrivial
// pair elements. Nested raw_json strings own storage; no map overwrites
// duplicate keys, and keys are decoded before occurrence checks, including
// escaped aliases.
template <typename T>
bool read_value(T& value, std::string_view bytes) {
  bytes = trim(bytes);
  if constexpr (std::is_same_v<T, run_v4::ReasonCounts>) {
    if (bytes.empty() || bytes.front() != '{') return false;
    glz::inplace_vector<std::pair<std::string, glz::raw_json>, 19> entries;
    if (glz::read<strict>(entries, bytes)) return false;
    for (const auto& [key, raw] : entries) {
      std::optional<run_v4::CoverageReason> reason;
      for (auto candidate : Enum<run_v4::CoverageReason>::values)
        if (key == label(candidate)) reason = candidate;
      std::uint64_t count{};
      if (!reason || !read_value(count, raw.str) ||
          !value.values.emplace(*reason, count).second)
        return false;
    }
    return true;
  } else if constexpr (IsRecord<T>) {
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
                    if (seen[index])
                      valid = false;
                    else {
                      seen[index] = true;
                      valid = read_value(value.*(field.member), raw.str);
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
  } else if constexpr (std::is_same_v<T, std::uint64_t>) {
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
std::expected<T, Error> decode(std::string_view bytes) {
  if (bytes.empty() || bytes.size() > 8192) return invalid;
  // Mandatory whole-document syntax/UTF-8 validation before pair extraction:
  // Glaze's pair reader alone accepts missing and trailing commas. This pass
  // has Glaze's fixed nesting limit; typed extraction follows a fixed tree.
  glz::skip skipped{};
  if (glz::read<strict>(skipped, bytes)) return invalid;
  T value{};
  if (!read_value(value, bytes)) return invalid;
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
  if constexpr (std::is_same_v<T, run_v4::ReasonCounts>) {
    if (value.values.size() > 19) return false;
    out += '{';
    bool first = true;
    for (const auto& [reason, count] : value.values) {
      if (!first) out += ',';
      first = false;
      if (!write_value(out, reason)) return false;
      out += ':';
      if (!write_value(out, count)) return false;
    }
    out += '}';
    return true;
  } else if constexpr (IsRecord<T>) {
    out += '{';
    bool first = true, okay = true;
    std::apply(
        [&](const auto&... field) {
          (
              [&] {
                const auto& member = value.*(field.member);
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
  if constexpr (std::is_same_v<T, run_v4::ReasonCounts>) {
    if (value.values.size() > 19) return false;
    return std::ranges::all_of(value.values, [](const auto& entry) {
      return !label(entry.first).empty();
    });
  } else if constexpr (IsRecord<T>)
    return std::apply(
        [&](const auto&... field) {
          return (enums_valid(value.*(field.member)) && ...);
        },
        record_fields<T>);
  else if constexpr (std::is_enum_v<T>)
    return !label(value).empty();
  else
    return true;
}
}  // namespace akavion::protocol::m2f1::detail
