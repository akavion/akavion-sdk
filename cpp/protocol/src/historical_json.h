// Private closed-shape historical request/run codec. No generic DOM.
#pragma once
#include <utility>

#include "historical_metadata.h"
namespace akavion::protocol::historical_detail {
namespace base = m2f2::detail;
inline constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
// Reuse H1's representation and depth guards; embedded values are read
// without invoking standalone Live/Intent file caps.
using m2h1::detail::bounded_depth;
using m2h1::detail::utf8;
template <typename T>
constexpr bool record =
    requires { Record<T>::fields; } || m2h1::detail::record<T> ||
    base::IsRecord<T> || requires { qualification::detail::Record<T>::fields; };
template <typename T>
constexpr auto fields_for() {
  if constexpr (requires { Record<T>::fields; })
    return Record<T>::fields;
  else if constexpr (m2h1::detail::record<T>)
    return m2h1::detail::fields_for<T>();
  else if constexpr (base::IsRecord<T>)
    return base::fields_for<T>();
  else
    return qualification::detail::Record<T>::fields;
}
template <typename T>
constexpr auto enum_values() {
  if constexpr (requires { Enum<T>::values; })
    return Enum<T>::values;
  else if constexpr (std::same_as<T, run::Assurance>)
    return base::Enum<T>::values;
  else if constexpr (std::same_as<T, assessment::run::Strategy>)
    return m2e2::detail::Enum<T>::values;
  else if constexpr (requires { qualification::detail::Enum<T>::values; })
    return qualification::detail::Enum<T>::values;
  else if constexpr (
      requires { base::Enum<T>::values; } ||
      requires { m2e2::detail::Enum<T>::values; })
    return base::enum_values<T>();
  else
    return m2h1::detail::enum_values<T>();
}
template <typename T>
bool read_value(T& value, std::string_view bytes) {
  bytes = base::trim(bytes);
  if constexpr (record<T>) {
    if (bytes.empty() || bytes.front() != '{') return false;
    constexpr auto metadata = fields_for<T>();
    constexpr auto count = std::tuple_size_v<decltype(metadata)>;
    // Nonmovable Glaze container stays local; keys are decoded so escaped
    // duplicate aliases cannot bypass seen[]. Raw JSON owns its bytes.
    glz::inplace_vector<std::pair<std::string, glz::raw_json>, count> fields;
    if (glz::read<base::strict>(fields, bytes)) return false;
    std::array<bool, count> seen{};
    for (const auto& [key, raw] : fields) {
      bool found = false, okay = true;
      std::size_t index = 0;
      std::apply(
          [&](const auto&... f) {
            (
                [&] {
                  if (key == f.key) {
                    found = true;
                    if (seen[index])
                      okay = false;
                    else {
                      seen[index] = true;
                      okay = read_value(value.*(f.member), raw.str);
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
  } else if constexpr (base::Optional<T>::value) {
    if (bytes == "null") {
      value.reset();
      return true;
    }
    typename T::value_type inner{};
    if (!read_value(inner, bytes)) return false;
    value = std::move(inner);
    return true;
  } else if constexpr (base::Sequence<T>::value) {
    if (bytes.empty() || bytes.front() != '[') return false;
    // Arbitrary element count within the caller's byte bound. V4's one-slot
    // attachment reader and validation's eight-pair bound do not apply here.
    std::vector<glz::raw_json> elements;
    if (glz::read<base::strict>(elements, bytes)) return false;
    value.clear();
    value.reserve(elements.size());
    for (const auto& raw : elements) {
      typename T::value_type pair{};
      if (!read_value(pair, raw.str)) return false;
      value.push_back(std::move(pair));
    }
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    std::string text;
    if (glz::read<base::strict>(text, bytes)) return false;
    for (const auto candidate : enum_values<T>()) {
      if (text == label(candidate)) {
        value = candidate;
        return true;
      }
    }
    return false;
  } else if constexpr (std::same_as<T, std::uint64_t>) {
    // Complete JSON syntax was checked before this lexical unsigned parse.
    if (bytes.empty() || !std::ranges::all_of(bytes, [](char c) {
          return c >= '0' && c <= '9';
        }))
      return false;
    const auto result =
        std::from_chars(bytes.data(), bytes.data() + bytes.size(), value);
    return result.ec == std::errc{} &&
           result.ptr == bytes.data() + bytes.size();
  } else {
    static_assert(std::same_as<T, bool> || std::same_as<T, std::string>);
    return !glz::read<base::strict>(value, bytes);
  }
}
template <typename T>
std::expected<T, Error> decode(std::string_view bytes, std::size_t cap) {
  if (bytes.empty() || bytes.size() > cap || !bounded_depth(bytes))
    return invalid;
  glz::skip skipped{};
  if (glz::read<base::strict>(skipped, bytes)) return invalid;
  T value{};
  if (!read_value(value, bytes)) return invalid;
  return value;
}
// read_value<Intent/Live> deliberately has no byte cap: typed embedding
// must check its outer document, never call a standalone named parser here.
template <typename T>
bool representable(const T& value) {
  if constexpr (record<T>)
    return std::apply(
        [&](const auto&... f) {
          return (representable(value.*(f.member)) && ...);
        },
        fields_for<T>());
  else if constexpr (base::Optional<T>::value)
    return !value || representable(*value);
  else if constexpr (base::Sequence<T>::value)
    return std::ranges::all_of(value,
                               [](const auto& p) { return representable(p); });
  else if constexpr (std::is_enum_v<T>)
    return !label(value).empty();
  else if constexpr (std::same_as<T, std::string>)
    return utf8(value);
  else
    return true;
}
template <typename T>
bool write_value(std::string& out, const T& value) {
  if constexpr (record<T>) {
    out += '{';
    bool first = true, okay = true;
    std::apply(
        [&](const auto&... f) {
          (
              [&] {
                if (!first) out += ',';
                first = false;
                okay = okay && base::write_string(out, f.key);
                out += ':';
                okay = okay && write_value(out, value.*(f.member));
              }(),
              ...);
        },
        fields_for<T>());
    out += '}';
    return okay;
  } else if constexpr (base::Optional<T>::value) {
    if (value) return write_value(out, *value);
    out += "null";
    return true;
  } else if constexpr (base::Sequence<T>::value) {
    out += '[';
    bool first = true;
    for (const auto& p : value) {
      if (!first) out += ',';
      first = false;
      if (!write_value(out, p)) return false;
    }
    out += ']';
    return true;
  } else if constexpr (std::is_enum_v<T>) {
    const auto name = label(value);
    return !name.empty() && base::write_string(out, name);
  } else if constexpr (std::same_as<T, std::string>) {
    return utf8(value) && base::write_string(out, value);
  } else if constexpr (std::same_as<T, bool>) {
    out += value ? "true" : "false";
    return true;
  } else {
    static_assert(std::same_as<T, std::uint64_t>);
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
  return out;  // No output cap, validation or reparse.
}
}  // namespace akavion::protocol::historical_detail
