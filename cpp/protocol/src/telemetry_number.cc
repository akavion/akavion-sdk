#include <cmath>
#include <glaze/util/glaze_fast_float.hpp>
#include <limits>

#include "telemetry_json.h"
namespace akavion::protocol::telemetry {
namespace {
constexpr auto invalid = std::unexpected(Error::InvalidArtifact);
// The approved Glaze bundled nearest/ties-even conversion is a trusted
// dependency, checked against pinned serde_json float_roundtrip, not assumed
// from its name.
std::expected<double, Error> floating(std::string_view raw) {
  bool negative = !raw.empty() && raw[0] == '-';
  const auto e = raw.find_first_of("eE");
  const auto mantissa =
      raw.substr(negative ? 1 : 0, e == std::string_view::npos
                                       ? raw.size() - (negative ? 1 : 0)
                                       : e - (negative ? 1 : 0));
  const bool zero = std::ranges::all_of(
      mantissa, [](char c) { return c == '0' || c == '.'; });
  std::int64_t exponent = 0;
  bool exp_negative = false;
  bool exp_overflow = false;
  if (e != std::string_view::npos) {
    auto p = e + 1;
    if (raw[p] == '-' || raw[p] == '+') {
      exp_negative = raw[p] == '-';
      ++p;
    }
    for (; p < raw.size(); ++p) {
      const auto d = static_cast<std::int64_t>(raw[p] - '0');
      if (exponent > (2147483647 - d) / 10)
        exp_overflow = true;
      else if (!exp_overflow)
        exponent = exponent * 10 + d;
    }
  }
  if (exp_overflow) {
    if (!zero && !exp_negative) return invalid;
    return negative ? -0.0 : 0.0;
  }
  if (zero) return negative ? -0.0 : 0.0;
  // Make the converter's cached-power bounds explicit before the advanced
  // numeric leaf call. Outside these exponents the bundled implementation's
  // compute_float returns zero/infinity for both mantissa neighbors; no digit
  // comparison fallback can change that result. Keep its existing grammar and
  // rounding algorithm, without copying or suppressing dependency diagnostics.
  auto parsed_number =
      glz::parse_number_string<false>(raw.data(), raw.data() + raw.size());
  if (!parsed_number.valid ||
      parsed_number.lastmatch != raw.data() + raw.size())
    return invalid;
  using Binary = glz::fast_float::binary_format<double>;
  if (parsed_number.exponent < Binary::smallest_power_of_ten())
    return negative ? -0.0 : 0.0;
  if (parsed_number.exponent > Binary::largest_power_of_ten()) return invalid;
  double value{};
  auto parsed = glz::fast_float::from_chars_advanced(parsed_number, value);
  // This approved leaf assigns the rounded zero before reporting underflow.
  if (parsed.ec == std::errc::result_out_of_range && value == 0)
    return negative ? -0.0 : 0.0;
  if (parsed.ec != std::errc{} || parsed.ptr != raw.data() + raw.size() ||
      !std::isfinite(value))
    return invalid;
  return value;
}
std::expected<std::string, Error> float_json(double value) {
  if (!std::isfinite(value)) return invalid;
  if (value == 0) return std::signbit(value) ? "-0.0" : "0.0";
  // Request shortest scientific significant digits explicitly. General mode
  // can choose a longer exact integer when its fixed form has the same length.
  std::array<char, 64> buffer{};
  auto converted = std::to_chars(buffer.data(), buffer.data() + buffer.size(),
                                 value, std::chars_format::scientific);
  if (converted.ec != std::errc{}) return invalid;
  std::string_view raw(buffer.data(),
                       static_cast<std::size_t>(converted.ptr - buffer.data()));
  const auto e = raw.find('e');
  if (e == std::string_view::npos) return invalid;
  int exponent{};
  auto exp = raw.substr(e + 1);
  bool positive = !exp.empty() && exp[0] == '+';
  if (positive) exp.remove_prefix(1);
  auto p = std::from_chars(exp.data(), exp.data() + exp.size(), exponent);
  if (p.ec != std::errc{} || p.ptr != exp.data() + exp.size()) return invalid;
  std::string digits;
  const bool negative = raw[0] == '-';
  for (char c : raw.substr(negative ? 1 : 0, e - (negative ? 1 : 0)))
    if (c != '.') digits += c;
  std::string out = negative ? "-" : "";
  if (exponent >= -5 && exponent <= 15) {
    if (exponent < 0) {
      out += "0.";
      out.append(static_cast<std::size_t>(-exponent - 1), '0');
      out += digits;
    } else {
      const auto point = static_cast<std::size_t>(exponent) + 1;
      if (point >= digits.size()) {
        out += digits;
        out.append(point - digits.size(), '0');
        out += ".0";
      } else {
        out += digits.substr(0, point);
        out += '.';
        out += digits.substr(point);
      }
    }
  } else {
    out += digits[0];
    if (digits.size() > 1) {
      out += '.';
      out += digits.substr(1);
    }
    out += 'e';
    if (exponent >= 0) out += '+';
    out += std::to_string(exponent);
  }
  return out;
}
}  // namespace
std::expected<FiniteMetric, Error> FiniteMetric::parse(std::string_view bytes) {
  auto doc =
      detail::Document::parse(bytes, std::numeric_limits<std::size_t>::max());
  if (!doc || doc->nodes[0].shape != detail::Shape::Number) return invalid;
  auto raw = doc->raw(0);
  if (raw.find_first_of(".eE") == std::string_view::npos) {
    if (raw[0] != '-') {
      std::uint64_t v{};
      auto p = std::from_chars(raw.data(), raw.data() + raw.size(), v);
      if (p.ec == std::errc{}) return FiniteMetric(v);
    } else if (raw != "-0") {
      std::int64_t v{};
      auto p = std::from_chars(raw.data(), raw.data() + raw.size(), v);
      if (p.ec == std::errc{}) return FiniteMetric(v);
    }
  }
  auto v = floating(raw);
  if (!v) return invalid;
  return FiniteMetric(*v);
}
std::optional<FiniteMetric> FiniteMetric::from_f64(double value) {
  if (!std::isfinite(value)) return {};
  return FiniteMetric(value);
}
std::optional<double> FiniteMetric::as_f64() const noexcept {
  if (const auto* v = std::get_if<std::uint64_t>(&value_))
    return static_cast<double>(*v);
  if (const auto* v = std::get_if<std::int64_t>(&value_))
    return static_cast<double>(*v);
  if (const auto* v = std::get_if<double>(&value_); v && std::isfinite(*v))
    return *v;
  return {};
}
std::expected<std::string, Error> FiniteMetric::json() const {
  return std::visit(
      [](auto v) -> std::expected<std::string, Error> {
        if constexpr (std::same_as<decltype(v), double>)
          return float_json(v);
        else
          return std::to_string(v);
      },
      value_);
}
MetricValue metric_from_f64(double value) {
  if (auto f = FiniteMetric::from_f64(value)) return *f;
  return TaggedMetric{std::isnan(value)     ? Nonfinite::Nan
                      : std::signbit(value) ? Nonfinite::NegativeInfinity
                                            : Nonfinite::Infinity};
}
}  // namespace akavion::protocol::telemetry
