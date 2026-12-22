#include "akavion/protocol/run_v4_request.h"

#include <algorithm>
#include <array>

#include "akavion/protocol/configuration.h"
#include "akavion/protocol/qualification.h"
#include "run_v4_request_json.h"
#include "strategy_policy.h"

namespace akavion::protocol::run {
std::string_view label(Start value) noexcept {
  switch (value) {
    case Start::FreshOnlyNoResume:
      return "fresh_only_no_resume";
  }
  return {};
}
std::string_view label(CostScope value) noexcept {
  switch (value) {
    case CostScope::RegisteredCampaign:
      return "self_reported_registered_campaign_enclosing_wall_plus_declared_"
             "upper_costs_not_global_history";
  }
  return {};
}
}  // namespace akavion::protocol::run
namespace akavion::protocol::run_v4 {
namespace d = m2f2::detail;
std::string_view label(RequestSchemaV4 value) noexcept {
  switch (value) {
    case RequestSchemaV4::V4:
      return "akavion.assessment-request.v4";
  }
  return {};
}
std::string_view label(IntentSchemaV2 value) noexcept {
  switch (value) {
    case IntentSchemaV2::V2:
      return "akavion.run-intent.v2";
  }
  return {};
}
std::string_view label(ForecastModeV4 value) noexcept {
  switch (value) {
    case ForecastModeV4::None:
      return "none";
    case ForecastModeV4::
        CustomerRequestedCompositionNoBenefitForecastAcknowledged:
      return "customer_requested_composition_no_benefit_forecast_acknowledged";
  }
  return {};
}
std::expected<IntentV2, Error> IntentV2::parse(std::string_view bytes) {
  auto intent = decode_intent(bytes);
  if (!intent || !intent->validate()) return d::invalid;
  return intent;
}
std::expected<void, Error> IntentV2::validate() const {
  if (!d::enums_valid(*this) || costs) return d::invalid;
  if (live_coverage) return live_coverage->validate();
  return {};
}
std::expected<IntentV2, Error> decode_intent(std::string_view bytes) {
  return d::decode<IntentV2>(bytes, run::max_intent_bytes);
}
std::expected<run::Costs, Error> decode_costs(std::string_view bytes) {
  return d::decode<run::Costs>(bytes, run::max_intent_bytes);
}
std::expected<std::string, Error> serialize_value(const IntentV2& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> serialize_value(const run::Costs& value) {
  return d::serialize(value);
}
template <RequestScalarEnum T>
std::expected<T, Error> decode_request_scalar(std::string_view bytes) {
  return d::decode<T>(bytes, run::max_intent_bytes);
}
template <RequestScalarEnum T>
std::expected<std::string, Error> serialize_value(T value) {
  return d::serialize(value);
}
#define AKAVION_REQUEST_SCALAR(T)                                              \
  template std::expected<T, Error> decode_request_scalar<T>(std::string_view); \
  template std::expected<std::string, Error> serialize_value<T>(T);
AKAVION_REQUEST_SCALAR(RequestSchemaV4)
AKAVION_REQUEST_SCALAR(IntentSchemaV2)
AKAVION_REQUEST_SCALAR(ForecastModeV4)
AKAVION_REQUEST_SCALAR(run::Start)
AKAVION_REQUEST_SCALAR(run::CostScope)
#undef AKAVION_REQUEST_SCALAR
namespace {
bool hex(std::string_view text, std::size_t length) {
  return text.size() == length && std::ranges::all_of(text, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
bool artifact_hex(std::string_view text) {
  return !text.empty() && text.size() <= std::size_t{16384} &&
         text.size() % 2 == 0 && hex(text, text.size());
}
std::string unhex(std::string_view text) {
  // Only called after artifact_hex. No unchecked caller or public bypass.
  const auto digit = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
  std::string bytes;
  bytes.reserve(text.size() / 2);
  for (std::size_t i = 0; i < text.size(); i += 2)
    bytes += static_cast<char>(digit(text[i]) * 16 + digit(text[i + 1]));
  return bytes;
}
std::string hex_bytes(std::string_view bytes) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string text;
  // Callers only provide bounded stored/checked evidence (<=8192).
  text.reserve(bytes.size() * 2);
  for (const auto c : bytes) {
    const auto b = static_cast<unsigned char>(c);
    text += digits[b >> 4];
    text += digits[b & 15];
  }
  return text;
}
std::expected<std::string, Error> encode(const d::WireV4& wire) {
  auto bytes = d::serialize(wire);
  if (!bytes) return d::invalid;
  bytes->push_back('\n');
  return bytes;
}
std::expected<bool, Error> direct_configuration(std::string_view bytes) {
  // The artifact was already parsed/validated by configuration(). At most
  // 19 top-level fields, with duplicate schema rejected by that parser.
  glz::inplace_vector<std::pair<std::string, glz::raw_json>, 19> fields;
  if (glz::read<d::strict>(fields, bytes)) return d::invalid;
  for (const auto& [key, raw] : fields) {
    if (key == "schema") {
      std::string schema;
      if (!d::read_value(schema, raw.str)) return d::invalid;
      return schema == "akavion.run-configuration.v1";
    }
  }
  // If the record grows beyond this probe, refuse rather than mislabeling
  // direct semantics as historical evidence-backed semantics.
  return d::invalid;
}
}  // namespace
std::expected<RequestV4, Error> RequestV4::parse(std::string_view bytes,
                                                 std::uint64_t now) {
  auto wire = d::decode<d::WireV4>(bytes, max_request_bytes);
  if (!wire) return d::invalid;
  const auto canonical = encode(*wire);
  if (!canonical || *canonical != bytes || !hex(wire->request_id, 32) ||
      !hex(wire->config_sha256, 64) || wire->created_at == 0 ||
      wire->created_at > 4102444800ULL || now == 0 || now > 4102444800ULL ||
      wire->reports.size() > 1 || !wire->timings.empty() ||
      !wire->session_exports.empty())
    return d::invalid;
  if (!m2e2::detail::validate_composition_policy(wire->composition_requested,
                                                 wire->policy) ||
      !wire->intent.validate() || !artifact_hex(wire->profile))
    return d::invalid;
  for (const auto& report : wire->reports)
    if (!artifact_hex(report)) return d::invalid;
  auto profile_bytes = unhex(wire->profile);
  const auto parsed = configuration(profile_bytes);
  if (!parsed || parsed->stack.runtime != profile::Runtime::V080)
    return d::invalid;
  std::vector<std::string> reports;
  reports.reserve(wire->reports.size());
  for (const auto& report_hex : wire->reports) {
    auto report = unhex(report_hex);
    const auto summary = qualification::Summary::parse(report);
    if (!summary || summary->stack.runtime != profile::Runtime::V080 ||
        summary->contract.bundle != qualification::Bundle::Composed)
      return d::invalid;
    reports.push_back(std::move(report));
  }
  // Both timestamps were bounded before arithmetic; maximum +300 fits u64.
  if (wire->created_at > now + 30 || now >= wire->created_at + 300)
    return std::unexpected(Error::StaleArtifact);
  const auto direct = direct_configuration(profile_bytes);
  if (!direct) return d::invalid;
  return RequestV4{std::move(wire->request_id),
                   wire->created_at,
                   wire->policy,
                   std::move(profile_bytes),
                   std::move(reports),
                   wire->composition_requested,
                   std::move(wire->config_sha256),
                   std::move(wire->intent),
                   *direct};
}
std::expected<std::string, Error> RequestV4::create(
    assessment::Identity identity, const strategy::StrategyConfigV3& config,
    IntentV2 intent, assessment::Artifacts artifacts, std::uint64_t now) {
  if (!config.validate()) return d::invalid;
  if (identity.request_id.size() != 32 || artifacts.profile.empty() ||
      artifacts.profile.size() > 8192 || artifacts.reports.size() > 1 ||
      !artifacts.timings.empty() || !artifacts.session_exports.empty())
    return d::invalid;
  for (const auto report : artifacts.reports)
    if (report.empty() || report.size() > 8192) return d::invalid;
  const auto hash = config.sha256();
  if (!hash) return d::invalid;
  d::WireV4 wire{RequestSchemaV4::V4,
                 std::string(identity.request_id),
                 identity.created_at,
                 config.policy,
                 hex_bytes(artifacts.profile),
                 {},
                 {},
                 {},
                 config.composition,
                 *hash,
                 std::move(intent)};
  for (const auto report : artifacts.reports)
    wire.reports.push_back(hex_bytes(report));
  auto bytes = encode(wire);
  if (!bytes) return d::invalid;
  const auto parsed = parse(*bytes, now);
  if (!parsed) return std::unexpected(parsed.error());
  return bytes;
}
std::expected<std::string, Error> RequestV4::to_bytes() const {
  d::WireV4 wire{RequestSchemaV4::V4,
                 request_id_,
                 created_at_,
                 policy_,
                 hex_bytes(profile_),
                 {},
                 {},
                 {},
                 composition_,
                 config_sha256_,
                 intent_};
  for (const auto& report : reports_) wire.reports.push_back(hex_bytes(report));
  return encode(wire);
}
std::expected<strategy::SemanticsV3, Error> RequestV4::semantics(
    strategy::Composition applied_composition) const {
  if (strategy::label(applied_composition).empty()) return d::invalid;
  if (direct_ && applied_composition == strategy::Composition::ComposedExact)
    return strategy::SemanticsV3::DirectComposedExact;
  return strategy::semantics(applied_composition);
}
}  // namespace akavion::protocol::run_v4
