#pragma once
#include <concepts>
#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <utility>

#include "akavion/protocol/uuid.h"
namespace akavion::protocol::strategy {
inline constexpr std::uint32_t max_version = 2147483647;
// Refuse is the default. Baseline records the customer's own method as
// fallback.
enum class OnUnavailable : std::uint8_t { Refuse, Baseline };
enum class VersionState : std::uint8_t { Draft, Approved, Revoked };
enum class VersionAction : std::uint8_t {
  Submitted,
  Approved,
  Acknowledged,
  Revoked
};
[[nodiscard]] std::string_view label(OnUnavailable value) noexcept;
[[nodiscard]] std::string_view label(VersionState value) noexcept;
[[nodiscard]] std::string_view label(VersionAction value) noexcept;
struct StrategyRef {
  UuidV4 strategy_id;
  std::uint32_t version;
  bool operator==(const StrategyRef&) const = default;
  [[nodiscard]] std::expected<void, Error> validate() const;
};
// Parsed owning selector, without a public unchecked constructor or default.
class QualifiedStrategyName {
 public:
  [[nodiscard]] static std::expected<QualifiedStrategyName, Error> parse(
      std::string_view value);
  // Views borrow this owner; assignment, move or destruction may invalidate
  // them. Methods other than assignment/destruction require a non-moved-from
  // owner. C++ does not statically enforce these lifetime preconditions.
  [[nodiscard]] std::string_view org() const noexcept { return org_; }
  [[nodiscard]] std::string_view name() const noexcept { return name_; }
  [[nodiscard]] std::uint32_t version() const noexcept { return version_; }
  [[nodiscard]] std::string display() const;
  bool operator==(const QualifiedStrategyName&) const = default;

 private:
  QualifiedStrategyName(std::string org, std::string name,
                        std::uint32_t version)
      : org_(std::move(org)), name_(std::move(name)), version_(version) {}
  std::string org_;
  std::string name_;
  std::uint32_t version_;
};
// Bounded 8192-byte object/scalar DTO subset, independent of semantic validate.
// UUID decoding validates before constructing StrategyRef; version is any u32.
[[nodiscard]] std::expected<StrategyRef, Error> decode_reference(
    std::string_view bytes);
[[nodiscard]] std::expected<std::string, Error> serialize_value(
    const StrategyRef& value);
template <typename T>
concept ScalarEnum =
    std::same_as<T, OnUnavailable> || std::same_as<T, VersionState> ||
    std::same_as<T, VersionAction>;
template <ScalarEnum T>
[[nodiscard]] std::expected<T, Error> decode_scalar(std::string_view bytes);
template <ScalarEnum T>
[[nodiscard]] std::expected<std::string, Error> serialize_value(T value);
#define AKAVION_STRATEGY_SCALAR(T)                                            \
  extern template std::expected<T, Error> decode_scalar<T>(std::string_view); \
  extern template std::expected<std::string, Error> serialize_value<T>(T);
AKAVION_STRATEGY_SCALAR(OnUnavailable)
AKAVION_STRATEGY_SCALAR(VersionState)
AKAVION_STRATEGY_SCALAR(VersionAction)
#undef AKAVION_STRATEGY_SCALAR
}  // namespace akavion::protocol::strategy
