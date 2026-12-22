// Private owned M2e2 codec. No semantic validation or artifact-only list
// bounds.
#pragma once
#include <algorithm>
#include <charconv>
#include <glaze/containers/inplace_vector.hpp>
#include <glaze/glaze.hpp>
#include <type_traits>

#include "strategy_config_metadata.h"
namespace akavion::protocol::m2e2::detail {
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
struct Sequence : std::false_type {};
template <typename T>
struct Sequence<std::vector<T>> : std::true_type {};
template <typename T>
concept IsRecord = requires { Record<T>::fields; };
template <typename T>
bool read_value(T& value, std::string_view bytes) {
  bytes = trim(bytes);
  if constexpr (IsRecord<T>) {
    if (bytes.empty() || bytes.front() != '{') return false;
    constexpr auto metadata = Record<T>::fields;
    constexpr auto count = std::tuple_size_v<decltype(metadata)>;
    // Keep the non-movable Glaze 9.1 container local. Owning raw values retain
    // occurrences, and decoded keys catch escaped aliases before assignment.
    glz::inplace_vector<std::pair<std::string, glz::raw_json>, count> fields;
    if (glz::read<strict>(fields, bytes)) return false;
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
                    if (seen[index])
                      okay = false;
                    else {
                      seen[index] = true;
                      okay = read_value(value.*(field.member), raw.str);
                    }
                  }
                  ++index;
                }(),
                ...);
          },
          metadata);
      if (!found || !okay) return false;
    }
    return std::ranges::all_of(seen, [](bool present) { return present; });
  } else if constexpr (Optional<T>::value) {
    if (bytes == "null") {
      value.reset();
      return true;
    }
    typename T::value_type inner{};
    if (!read_value(inner, bytes)) return false;
    value = inner;
    return true;
  } else if constexpr (Sequence<T>::value) {
    if (bytes.empty() || bytes.front() != '[') return false;
    // Each element consumes input bytes. The enclosing 2048/4096 input cap
    // bounds storage/work, without limiting valid unvalidated DTO sequences.
    std::vector<glz::raw_json> elements;
    if (glz::read<strict>(elements, bytes)) return false;
    value.clear();
    value.reserve(elements.size());
    for (const auto& raw : elements) {
      typename T::value_type element{};
      if (!read_value(element, raw.str)) return false;
      value.push_back(element);
    }
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    std::string text;
    if (glz::read<strict>(text, bytes)) return false;
    for (const auto candidate : Enum<T>::values) {
      if (text == label(candidate)) {
        value = candidate;
        return true;
      }
    }
    return false;
  } else if constexpr (std::is_integral_v<T> && !std::same_as<T, bool>) {
    if (bytes.empty() || !std::ranges::all_of(bytes, [](char c) {
          return c >= '0' && c <= '9';
        }))
      return false;
    // Parse lexically straight into the unsigned destination. from_chars
    // checks u8/u16/u64 representability before narrowing or assignment.
    const auto parsed =
        std::from_chars(bytes.data(), bytes.data() + bytes.size(), value);
    return parsed.ec == std::errc{} &&
           parsed.ptr == bytes.data() + bytes.size();
  } else {
    static_assert(std::same_as<T, bool>);
    return !glz::read<strict>(value, bytes);
  }
}
template <typename T>
std::expected<T, Error> decode(std::string_view bytes, std::size_t cap) {
  if (bytes.empty() || bytes.size() > cap) return invalid;
  // Pair extraction alone is permissive about commas. Always validate the
  // entire JSON document, UTF-8 and trailing syntax before typed extraction.
  glz::skip skipped{};
  if (glz::read<strict>(skipped, bytes)) return invalid;
  T value{};
  if (!read_value(value, bytes)) return invalid;
  return value;
}
inline bool write_string(std::string& out, std::string_view text) {
  std::string encoded;
  if (glz::write<write_options>(text, encoded)) return false;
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
                if (!first) out += ',';
                first = false;
                okay = write_string(out, field.key) && okay;
                out += ':';
                okay = write_value(out, value.*(field.member)) && okay;
              }(),
              ...);
        },
        Record<T>::fields);
    out += '}';
    return okay;
  } else if constexpr (Optional<T>::value) {
    if (value) return write_value(out, *value);
    out += "null";
    return true;
  } else if constexpr (Sequence<T>::value) {
    out += '[';
    bool first = true;
    for (const auto element : value) {
      if (!first) out += ',';
      first = false;
      if (!write_value(out, element)) return false;
    }
    out += ']';
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    const auto name = label(value);
    return !name.empty() && write_string(out, name);
  } else if constexpr (std::same_as<T, bool>) {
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
  return out;
}
template <typename T>
bool enums_valid(const T& value) {
  if constexpr (IsRecord<T>)
    return std::apply(
        [&](const auto&... field) {
          return (enums_valid(value.*(field.member)) && ...);
        },
        Record<T>::fields);
  else if constexpr (Optional<T>::value)
    return !value || enums_valid(*value);
  else if constexpr (Sequence<T>::value)
    return std::ranges::all_of(
        value, [](auto element) { return enums_valid(element); });
  else if constexpr (std::is_enum_v<T>)
    return !label(value).empty();
  else
    return true;
}
// Private source helper, deliberately not a new public policy entry point.
[[nodiscard]] std::expected<void, Error> validate_pilot(
    const assessment::Policy& value);
}  // namespace akavion::protocol::m2e2::detail
