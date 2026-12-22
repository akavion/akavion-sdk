#include "akavion/protocol/run_v4_admission.h"

#include <limits>
#include <span>

#include "akavion/protocol/configuration.h"
#include "akavion/protocol/crypto.h"
#include "run_v4_admission_json.h"

namespace akavion::protocol::run {
std::string_view label(Assurance value) noexcept {
  switch (value) {
    case Assurance::OrdinaryLocalGuards:
      return "ordinary_local_guards_self_reports_no_formal_gpu_or_outcome_"
             "guarantee";
  }
  return {};
}
}  // namespace akavion::protocol::run
namespace akavion::protocol::run_v4 {
namespace d = m2f2::detail;
namespace {
template <typename T>
bool read_field(T& value, std::string_view bytes) {
  if constexpr (std::same_as<T, ReasonV4>) {
    std::string text;
    if (!d::read_value(text, bytes)) return false;
    auto decoded = reason_from_label(text);
    if (!decoded) return false;
    value = *decoded;
    return true;
  } else if constexpr (std::same_as<T, run::Validation>) {
    return m2f1::detail::read_value(value, bytes);
  } else {
    return d::read_value(value, bytes);
  }
}
std::expected<std::string, Error> hash(std::string_view bytes) {
  const auto digest = crypto::sha256(std::span<const std::uint8_t>{
      reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
  if (!digest) return d::invalid;
  auto hex = crypto::lower_hex(*digest);
  if (!hex) return d::invalid;
  return std::move(*hex);
}
std::uint64_t subtract_saturating(std::uint64_t a, std::uint64_t b) {
  return a < b ? 0 : a - b;
}
bool fresh(std::uint64_t created, std::uint64_t now, std::uint64_t age) {
  const auto skewed = now > std::numeric_limits<std::uint64_t>::max() - 30
                          ? std::numeric_limits<std::uint64_t>::max()
                          : now + 30;
  return created <= skewed && subtract_saturating(now, created) <= age;
}
}  // namespace
std::string_view label(RunSchemaV4 value) noexcept {
  switch (value) {
    case RunSchemaV4::V4:
      return "akavion.run-response.v4";
  }
  return {};
}
std::string_view label(BenefitV4 value) noexcept {
  switch (value) {
    case BenefitV4::NotForecast:
      return "not_forecast";
  }
  return {};
}
std::expected<ResponseV4, Error> decode_response(std::string_view bytes) {
  if (bytes.empty() || bytes.size() > max_response_dto_bytes) return d::invalid;
  glz::skip skipped{};
  if (glz::read<d::strict>(skipped, bytes)) return d::invalid;
  bytes = d::trim(bytes);
  if (bytes.empty() || bytes.front() != '{') return d::invalid;
  glz::inplace_vector<std::pair<std::string, glz::raw_json>, 12> fields;
  if (glz::read<d::strict>(fields, bytes)) return d::invalid;
  std::array<bool, 12> seen{};
  ResponseV4 value{};
  for (const auto& [key, raw] : fields) {
    bool found = false, okay = true;
    std::size_t index = 0;
    std::apply(
        [&](const auto&... field) {
          (
              [&] {
                if (key == field.key) {
                  found = true;
                  if (seen[index]) {
                    okay = false;
                  } else {
                    seen[index] = true;
                    okay = read_field(value.*(field.member), raw.str);
                  }
                }
                ++index;
              }(),
              ...);
        },
        d::Record<ResponseV4>::fields);
    if (!found || !okay) return d::invalid;
  }
  if (!std::ranges::all_of(seen, [](bool b) { return b; })) return d::invalid;
  return value;
}
std::expected<std::string, Error> serialize_value(const ResponseV4& value) {
  return d::serialize(value);
}
std::expected<std::string, Error> ResponseV4::to_bytes() const {
  // Neither semantic string validation nor a raw DTO parser limit. If either
  // string alone exceeds the total wire cap, successful output is impossible.
  if (request_id.size() > max_response_bytes ||
      request_sha256.size() > max_response_bytes)
    return d::invalid;
  auto bytes = serialize_value(*this);
  if (!bytes || bytes->size() >= max_response_bytes) return d::invalid;
  bytes->push_back('\n');
  return bytes;
}
template <AdmissionScalarEnum T>
std::expected<T, Error> admission_from_label(std::string_view text) noexcept {
  for (const auto value : d::Enum<T>::values)
    if (text == label(value)) return value;
  return d::invalid;
}
template <AdmissionScalarEnum T>
std::expected<T, Error> decode_admission_scalar(std::string_view bytes) {
  return d::decode<T>(bytes, max_response_dto_bytes);
}
template <AdmissionScalarEnum T>
std::expected<std::string, Error> serialize_value(T value) {
  return d::serialize(value);
}
#define AKAVION_ADMISSION_SCALAR(T)                            \
  template std::expected<T, Error> admission_from_label<T>(    \
      std::string_view) noexcept;                              \
  template std::expected<T, Error> decode_admission_scalar<T>( \
      std::string_view);                                       \
  template std::expected<std::string, Error> serialize_value<T>(T);
AKAVION_ADMISSION_SCALAR(RunSchemaV4)
AKAVION_ADMISSION_SCALAR(BenefitV4)
AKAVION_ADMISSION_SCALAR(run::Assurance)
#undef AKAVION_ADMISSION_SCALAR
std::expected<std::string, Error> serialize_value(const RunAuditV4& value) {
  return d::serialize(value);  // Compact struct order, no LF; not json! order.
}
std::expected<std::string, Error> CheckedRunPlanV4::profile_sha256() const {
  return hash(request_.profile());
}
std::expected<RunAuditV4, Error> CheckedRunPlanV4::audit() const {
  auto profile_hash = profile_sha256();
  if (!profile_hash) return d::invalid;
  std::vector<std::string> reports;
  reports.reserve(request_.reports().size());
  for (const auto& report : request_.reports()) {
    auto digest = hash(report);
    if (!digest) return d::invalid;
    reports.push_back(std::move(*digest));
  }
  return RunAuditV4{
      "akavion.checked-run-audit.v2",
      response_,
      std::string(request_.config_sha256()),
      std::move(*profile_hash),
      request_.policy(),
      request_.intent(),
      std::move(reports),
      "customer_owned_process_self_reports_profile_identity_binds_environment_"
      "and_recompute_worker_counts_not_authenticated",
      "ordinary_local_checks_no_tensor_recomputation_no_formal_gpu_outcome_or_"
      "benefit_guarantee"};
}
std::expected<CheckedRunPlanV4, Error> check_admitted_v4(
    // Preserve the public Rust request/response argument order.
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    std::string_view request, std::string_view response,
    std::uint64_t admitted_at) {
  auto req = RequestV4::parse(request, admitted_at);
  if (!req) return std::unexpected(req.error());
  if (response.empty() || response.size() > max_response_bytes)
    return d::invalid;
  auto r = decode_response(response);
  if (!r) return d::invalid;
  const auto canonical = r->to_bytes();
  if (!canonical || *canonical != response) return d::invalid;
  if (r->request_id != req->request_id())
    return std::unexpected(Error::BindingMismatch);
  const auto digest = hash(request);  // Original request, never re-encoded.
  if (!digest) return d::invalid;
  if (r->request_sha256 != *digest)
    return std::unexpected(Error::BindingMismatch);
  // Bounds precede additions. Request parser bounded created_at/admitted_at.
  if (r->issued_at == 0 || r->issued_at > 4102444800ULL || r->expires_at == 0 ||
      r->expires_at > 4102444800ULL || r->issued_at > admitted_at ||
      r->issued_at < subtract_saturating(req->created_at(), 30) ||
      r->expires_at <= r->issued_at || r->expires_at > r->issued_at + 120 ||
      r->expires_at > req->created_at() + 300 || admitted_at >= r->expires_at)
    return std::unexpected(Error::StaleArtifact);
  const auto p = configuration(req->profile());
  if (!p) return std::unexpected(p.error());
  if (p->created_at > r->issued_at + 30 ||
      !fresh(p->created_at, admitted_at,
             req->policy().max_evidence_age_seconds))
    return std::unexpected(Error::StaleArtifact);
  const auto semantics = req->semantics(r->composition);
  if (r->activation_upper_us != activation_upper_us || !semantics ||
      r->semantics != *semantics)
    return std::unexpected(Error::BindingMismatch);
  // M2f3 separates infrastructure failure from domain reasons. Only
  // its fixed infrastructure exception is mapped here; ordinary bad_alloc
  // remains the documented caller/process-boundary responsibility.
  try {
    const auto prerequisites = composed_prerequisites(*req, r->issued_at);
    switch (r->composition) {
      case strategy::Composition::Baseline: {
        const auto reason = prerequisites ? ReasonV4::PrivateConservativePolicy
                                          : prerequisites.error();
        if (r->reason != reason) return std::unexpected(Error::BindingMismatch);
        break;
      }
      case strategy::Composition::ComposedExact:
        if (!prerequisites) return std::unexpected(Error::UnpermittedAdvice);
        if (r->reason != ReasonV4::CustomerRequestedNoBenefitForecast)
          return std::unexpected(Error::BindingMismatch);
        break;
      default:
        return d::invalid;
    }
    // Preserve the second public predicate invocation. Its current now argument
    // is ignored; this is not a report/live age or qualification prerequisite.
    if (r->composition == strategy::Composition::ComposedExact &&
        !composed_prerequisites(*req, admitted_at))
      return std::unexpected(Error::UnpermittedAdvice);
  } catch (const PrerequisiteEvaluationFailure&) {
    return d::invalid;
  }
  return CheckedRunPlanV4{std::move(*r), std::move(*req)};
}
}  // namespace akavion::protocol::run_v4
