#include "akavion/protocol/assessment_request.h"

#include "akavion/protocol/calibration.h"
#include "historical_json.h"
namespace akavion::protocol::assessment {
namespace d = historical_detail;
namespace {
bool hex(std::string_view s, std::size_t n) {
  return s.size() == n && std::ranges::all_of(s, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
bool valid_time(std::uint64_t t) { return t >= 1 && t <= 4102444800ULL; }
bool encoded(std::string_view s, std::size_t cap) {
  return !s.empty() && s.size() <= 2 * cap && s.size() % 2 == 0 &&
         hex(s, s.size());
}
std::string decode(std::string_view s) {
  std::string out;
  out.reserve(s.size() / 2);
  const auto nibble = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
  for (std::size_t i = 0; i < s.size(); i += 2)
    out.push_back(static_cast<char>(nibble(s[i]) * 16 + nibble(s[i + 1])));
  return out;
}
std::string encode_hex(std::string_view s) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string out;
  out.reserve(s.size() * 2);
  for (const char byte : s) {
    const auto c = static_cast<unsigned char>(byte);
    out.push_back(digits[c >> 4]);
    out.push_back(digits[c & 15]);
  }
  return out;
}
template <typename T>
std::expected<std::string, Error> encode(const T& w) {
  auto b = d::serialize(w);
  if (b) b->push_back('\n');
  return b;
}
template <typename T>
d::Wire base(T w) {
  return {w.schema,
          std::move(w.request_id),
          w.created_at,
          std::move(w.policy),
          std::move(w.profile),
          std::move(w.reports),
          std::move(w.timings),
          std::move(w.session_exports)};
}
bool pilot(const Policy& p) {
  return p.row_packing == Permission::NotPermitted &&
         p.composed == Permission::NotPermitted &&
         p.numerics.bitwise == Permission::Permitted &&
         p.numerics.deterministic_replay == Permission::NotPermitted &&
         p.numerics.native_floor == Permission::NotPermitted;
}
std::expected<std::string, Error> create_inner(
    Identity id, Policy p, std::optional<measurement::Envelope> m,
    std::optional<::akavion::protocol::run::Intent> run, Artifacts a,
    std::uint64_t now) {
  if (a.profile.empty() || a.profile.size() > 8192 || a.reports.size() > 3 ||
      a.timings.size() > 3 || a.session_exports.size() > 8)
    return d::invalid;
  const auto bounded = [](auto items, std::size_t cap) {
    return std::ranges::all_of(items, [=](std::string_view b) {
      return !b.empty() && b.size() <= cap;
    });
  };
  if (!bounded(a.reports, 8192) || !bounded(a.timings, 4096) ||
      !bounded(a.session_exports, 2048))
    return d::invalid;
  const auto list = [](const auto& items) {
    std::vector<std::string> out;
    out.reserve(items.size());
    for (auto b : items) out.push_back(encode_hex(b));
    return out;
  };
  d::Wire w{run ? RequestSchema::V3
            : m ? RequestSchema::V2
                : RequestSchema::V1,
            std::string(id.request_id),
            id.created_at,
            p,
            encode_hex(a.profile),
            list(a.reports),
            list(a.timings),
            list(a.session_exports)};
  std::expected<std::string, Error> bytes = d::invalid;
  if (m && !run)
    bytes = encode(d::WireV2{w.schema, w.request_id, w.created_at, w.policy,
                             w.profile, w.reports, w.timings, w.session_exports,
                             *m});
  else if (run && !m)
    bytes = encode(d::WireV3{w.schema, w.request_id, w.created_at, w.policy,
                             w.profile, w.reports, w.timings, w.session_exports,
                             std::move(*run)});
  else if (!run && !m)
    bytes = encode(w);
  if (!bytes) return d::invalid;
  auto checked = Request::parse(*bytes, now);
  if (!checked) return std::unexpected(checked.error());
  return bytes;
}
}  // namespace
std::expected<Request, Error> Request::parse(std::string_view bytes,
                                             std::uint64_t now) {
  if (bytes.empty() || bytes.size() > max_request_bytes) return d::invalid;
  d::Wire wire;
  std::optional<::akavion::protocol::assessment::measurement::Envelope>
      measurement;
  std::optional<::akavion::protocol::run::Intent> run;
  if (auto w = d::decode<d::Wire>(bytes, max_request_bytes)) {
    auto b = encode(*w);
    if (w->schema != RequestSchema::V1 || !b || *b != bytes) return d::invalid;
    wire = std::move(*w);
  } else if (auto w = d::decode<d::WireV3>(bytes, max_request_bytes)) {
    auto b = encode(*w);
    if (w->schema != RequestSchema::V3 || !b || *b != bytes ||
        !w->run.validate())
      return d::invalid;
    run = std::move(w->run);
    wire = base(std::move(*w));
  } else {
    auto v2 = d::decode<d::WireV2>(bytes, max_request_bytes);
    if (!v2) return d::invalid;
    auto b = encode(*v2);
    if (v2->schema != RequestSchema::V2 || !b || *b != bytes) return d::invalid;
    measurement = v2->measurement;
    wire = base(std::move(*v2));
  }
  if (!hex(wire.request_id, 32) || !valid_time(wire.created_at) ||
      !valid_time(now) || !wire.policy.validate())
    return d::invalid;
  if (measurement && !measurement->validate(wire.policy)) return d::invalid;
  if (wire.reports.size() > 3 || wire.timings.size() > 3 ||
      wire.session_exports.size() > 8)
    return d::invalid;
  // All encoded bounds are validated before any artifact hex decoding.
  if (!encoded(wire.profile, 8192)) return d::invalid;
  for (const auto& b : wire.reports)
    if (!encoded(b, 8192)) return d::invalid;
  for (const auto& b : wire.timings)
    if (!encoded(b, 4096)) return d::invalid;
  for (const auto& b : wire.session_exports)
    if (!encoded(b, 2048)) return d::invalid;
  auto profile = decode(wire.profile);
  const auto list = [](const auto& items) {
    std::vector<std::string> out;
    out.reserve(items.size());
    for (const auto& b : items) out.push_back(decode(b));
    return out;
  };
  auto reports = list(wire.reports), timings = list(wire.timings),
       exports = list(wire.session_exports);
  auto parsed = profile::ProfileArtifact::parse(profile);
  if (!parsed) return std::unexpected(parsed.error());
  const auto& summary = parsed->summary();
  const bool productive =
      std::holds_alternative<profile::ProfileSummaryV2>(summary.value());
  if (productive && (wire.schema != RequestSchema::V3 || !timings.empty() ||
                     !exports.empty() || !pilot(wire.policy)))
    return d::invalid;
  if (summary.runtime() == profile::Runtime::V080) return d::invalid;
  const bool runtime07 = summary.runtime() == profile::Runtime::V070;
  if (run && run->live &&
      ((run->live->runtime == profile::Runtime::V070) != runtime07))
    return d::invalid;
  for (const auto& b : reports) {
    auto r = qualification::Summary::parse(b);
    if (!r || r->stack.runtime == profile::Runtime::V080 ||
        ((r->stack.runtime == profile::Runtime::V070) != runtime07))
      return d::invalid;
  }
  for (const auto& t : timings)
    if (!std::ranges::any_of(reports, [&](const auto& r) {
          return qualification::parse_bound(t, r).has_value();
        }))
      return d::invalid;
  for (const auto& e : exports)
    if (!calibration::SessionExport::parse(e)) return d::invalid;
  if (measurement) {
    const auto* p = std::get_if<profile::ProfileSummary>(&summary.value());
    if (!p || !measurement->validate_horizon(p->lifecycle.horizon_steps))
      return d::invalid;
  }
  if (wire.created_at > now + 30 || now >= wire.created_at + 300)
    return std::unexpected(Error::StaleArtifact);
  return Request(wire.schema, std::move(wire.request_id), wire.created_at,
                 wire.policy, measurement, std::move(run), std::move(profile),
                 std::move(reports), std::move(timings), std::move(exports));
}
std::expected<std::string, Error> Request::create(Identity i, Policy p,
                                                  Artifacts a,
                                                  std::uint64_t now) {
  return create_inner(i, p, std::nullopt, std::nullopt, a, now);
}
std::expected<std::string, Error> Request::create_measured(
    Identity i, Policy p,
    ::akavion::protocol::assessment::measurement::Envelope m, Artifacts a,
    std::uint64_t now) {
  return create_inner(i, p, m, std::nullopt, a, now);
}
std::expected<std::string, Error> Request::create_run(
    Identity i, Policy p, ::akavion::protocol::run::Intent run, Artifacts a,
    std::uint64_t now) {
  return create_inner(i, p, std::nullopt, std::move(run), a, now);
}
}  // namespace akavion::protocol::assessment
