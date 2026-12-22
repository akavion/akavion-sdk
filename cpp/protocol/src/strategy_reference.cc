#include "akavion/protocol/strategy_reference.h"

#include <algorithm>
#include <charconv>

#include "configuration_json.h"
namespace akavion::protocol::strategy {
namespace d = m2e1::detail;
std::string_view label(OnUnavailable value) noexcept {
  switch (value) {
    case OnUnavailable::Refuse:
      return "refuse";
    case OnUnavailable::Baseline:
      return "baseline";
  }
  return {};
}
std::string_view label(VersionState value) noexcept {
  switch (value) {
    case VersionState::Draft:
      return "draft";
    case VersionState::Approved:
      return "approved";
    case VersionState::Revoked:
      return "revoked";
  }
  return {};
}
std::string_view label(VersionAction value) noexcept {
  switch (value) {
    case VersionAction::Submitted:
      return "submitted";
    case VersionAction::Approved:
      return "approved";
    case VersionAction::Acknowledged:
      return "acknowledged";
    case VersionAction::Revoked:
      return "revoked";
  }
  return {};
}
std::expected<void, Error> StrategyRef::validate() const {
  if (version == 0 || version > max_version) return d::invalid;
  return {};
}
std::expected<QualifiedStrategyName, Error> QualifiedStrategyName::parse(
    std::string_view value) {
  // Maximum valid byte length: two 63-byte slugs, two separators, ten digits.
  if (value.size() > 138) return d::invalid;
  const auto at = value.find('@');
  if (at == std::string_view::npos) return d::invalid;
  const auto path = value.substr(0, at), version = value.substr(at + 1);
  const auto slash = path.find('/');
  if (slash == std::string_view::npos) return d::invalid;
  const auto org = path.substr(0, slash), name = path.substr(slash + 1);
  const auto digit = [](char c) { return c >= '0' && c <= '9'; };
  const auto lower = [](char c) { return c >= 'a' && c <= 'z'; };
  const auto slug = [&](std::string_view s) {
    return !s.empty() && s.size() <= 63 &&
           (digit(s.front()) || lower(s.front())) &&
           std::ranges::all_of(
               s, [&](char c) { return digit(c) || lower(c) || c == '-'; });
  };
  if (!slug(org) || !slug(name) || version.empty() || version.front() == '0' ||
      !std::ranges::all_of(version, digit))
    return d::invalid;
  std::uint32_t n{};
  const auto parsed =
      std::from_chars(version.data(), version.data() + version.size(), n);
  if (parsed.ec != std::errc{} ||
      parsed.ptr != version.data() + version.size() || n == 0 ||
      n > max_version)
    return d::invalid;
  return QualifiedStrategyName(std::string(org), std::string(name), n);
}
std::string QualifiedStrategyName::display() const {
  return org_ + "/" + name_ + "@" + std::to_string(version_);
}
std::expected<StrategyRef, Error> decode_reference(std::string_view bytes) {
  const auto wire = d::decode<d::ReferenceWire>(bytes, false);
  if (!wire) return d::invalid;
  const auto id = UuidV4::parse(wire->strategy_id);
  if (!id) return d::invalid;
  return StrategyRef{*id, wire->version};
}
std::expected<std::string, Error> serialize_value(const StrategyRef& value) {
  return d::serialize(
      d::ReferenceWire{std::string(value.strategy_id.as_str()), value.version});
}
template <ScalarEnum T>
std::expected<T, Error> decode_scalar(std::string_view bytes) {
  return d::decode<T>(bytes, false);
}
template <ScalarEnum T>
std::expected<std::string, Error> serialize_value(T value) {
  return d::serialize(value);
}
#define AKAVION_STRATEGY_SCALAR(T)                                     \
  template std::expected<T, Error> decode_scalar<T>(std::string_view); \
  template std::expected<std::string, Error> serialize_value<T>(T);
AKAVION_STRATEGY_SCALAR(OnUnavailable)
AKAVION_STRATEGY_SCALAR(VersionState)
AKAVION_STRATEGY_SCALAR(VersionAction)
#undef AKAVION_STRATEGY_SCALAR
}  // namespace akavion::protocol::strategy
