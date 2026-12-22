#pragma once
#include <charconv>

#include "../src/historical_json.h"
#include "akavion/protocol/execution_profile_link.h"
#include "akavion/protocol/execution_readers.h"
namespace akavion::protocol::historical_test {
namespace d = historical_detail;
inline constexpr std::size_t max_argument = 131073;
inline constexpr std::size_t max_arguments = 6;
inline constexpr std::size_t max_frame = 2 * max_argument * max_arguments + 512;
inline std::string hex(std::string_view b) {
  constexpr std::string_view h = "0123456789abcdef";
  std::string out;
  out.reserve(b.size() * 2);
  for (const char v : b) {
    const auto c = static_cast<unsigned char>(v);
    out += h[c >> 4];
    out += h[c & 15];
  }
  return out;
}
inline std::expected<std::string, Error> unhex(std::string_view b) {
  if (b.size() % 2 != 0 || b.size() / 2 > max_argument) return d::invalid;
  const auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  std::string out;
  out.reserve(b.size() / 2);
  for (std::size_t i = 0; i < b.size(); i += 2) {
    const auto a = digit(b[i]), c = digit(b[i + 1]);
    if (a < 0 || c < 0) return d::invalid;
    out += static_cast<char>(a * 16 + c);
  }
  return out;
}
inline std::string bytes(const std::expected<std::string, Error>& b) {
  return b ? "ok\t" + hex(*b) : std::string(error_label(b.error()));
}
template <typename T>
std::string dto(const std::expected<T, Error>& v) {
  if (!v) return std::string(error_label(v.error()));
  return bytes(d::serialize(*v));
}
inline std::string plan(const std::expected<run::CheckedRunPlan, Error>& p) {
  return p ? bytes(run::serialize_value(p->audit()))
           : std::string(error_label(p.error()));
}
inline std::expected<std::string, Error> reconstruct(
    const assessment::Request& req, std::uint64_t now) {
  std::vector<std::string_view> reports, timings, exports;
  for (const auto& b : req.reports()) reports.push_back(b);
  for (const auto& b : req.timings()) timings.push_back(b);
  for (const auto& b : req.session_exports()) exports.push_back(b);
  assessment::Identity identity{req.request_id(), req.created_at()};
  assessment::Artifacts a{req.profile(), reports, timings, exports};
  if (req.run_intent())
    return assessment::Request::create_run(identity, req.policy(),
                                           *req.run_intent(), a, now);
  if (req.measurement())
    return assessment::Request::create_measured(identity, req.policy(),
                                                *req.measurement(), a, now);
  return assessment::Request::create(identity, req.policy(), a, now);
}
template <typename W>
std::string create(const W& w, std::uint64_t now) {
  auto profile = unhex(w.profile);
  if (!profile) return "helper_invalid";
  const auto list =
      [](const auto& items) -> std::optional<std::vector<std::string>> {
    std::vector<std::string> out;
    for (const auto& b : items) {
      auto decoded = unhex(b);
      if (!decoded) return {};
      out.push_back(std::move(*decoded));
    }
    return out;
  };
  auto reports = list(w.reports), timings = list(w.timings),
       exports = list(w.session_exports);
  if (!reports || !timings || !exports) return "helper_invalid";
  std::vector<std::string_view> rv, tv, ev;
  for (const auto& b : *reports) rv.push_back(b);
  for (const auto& b : *timings) tv.push_back(b);
  for (const auto& b : *exports) ev.push_back(b);
  assessment::Artifacts a{*profile, rv, tv, ev};
  assessment::Identity id{w.request_id, w.created_at};
  if constexpr (std::same_as<W, d::WireV3>)
    return bytes(assessment::Request::create_run(id, w.policy, w.run, a, now));
  else if constexpr (std::same_as<W, d::WireV2>)
    return bytes(assessment::Request::create_measured(id, w.policy,
                                                      w.measurement, a, now));
  else
    return bytes(assessment::Request::create(id, w.policy, a, now));
}
template <historical::Scalar T>
std::string scalar(std::string_view op, const std::vector<std::string>& args) {
  if (args.size() != 1) return "helper_invalid";
  auto v = op.starts_with("scalar_") ? historical::decode_scalar<T>(args[0])
                                     : historical::from_label<T>(args[0]);
  return v ? bytes(historical::serialize_value(*v))
           : std::string(error_label(v.error()));
}
inline std::string execute(std::string_view op, std::uint64_t now,
                           const std::vector<std::string>& args) {
  if (op == "scalar_request_schema" || op == "label_request_schema")
    return scalar<assessment::RequestSchema>(op, args);
  if (op == "scalar_measurement_scope" || op == "label_measurement_scope")
    return scalar<assessment::measurement::Scope>(op, args);
  if (op == "scalar_measurement_authority" ||
      op == "label_measurement_authority")
    return scalar<assessment::measurement::Authority>(op, args);
  if (op == "scalar_measurement_bundle" || op == "label_measurement_bundle")
    return scalar<assessment::measurement::Bundle>(op, args);
  if (op == "scalar_measurement_none" || op == "label_measurement_none")
    return scalar<assessment::measurement::NoneReason>(op, args);
  if (op == "scalar_run_schema" || op == "label_run_schema")
    return scalar<run::RunSchema>(op, args);
  if (op == "scalar_reason" || op == "label_reason")
    return scalar<run::Reason>(op, args);
  if (op == "scalar_semantics" || op == "label_semantics")
    return scalar<run::Semantics>(op, args);
  const auto need = [&](std::size_t n) { return args.size() == n; };
  if (op == "request_parse" || op == "request_copy") {
    if (!need(1)) return "helper_invalid";
    auto req = assessment::Request::parse(args[0], now);
    if (!req) return std::string(error_label(req.error()));
    if (op == "request_copy") {
      auto copied = *req;
      auto moved = std::move(copied);
      copied = *req;
      moved = std::move(copied);
      return bytes(reconstruct(moved, now));
    }
    return bytes(reconstruct(*req, now));
  }
  if (op == "create_v1") {
    if (!need(1)) return "helper_invalid";
    auto w = d::decode<d::Wire>(args[0], max_argument);
    return w ? create(*w, now) : "helper_invalid";
  }
  if (op == "create_v2") {
    if (!need(1)) return "helper_invalid";
    auto w = d::decode<d::WireV2>(args[0], max_argument);
    return w ? create(*w, now) : "helper_invalid";
  }
  if (op == "create_v3") {
    if (!need(1)) return "helper_invalid";
    auto w = d::decode<d::WireV3>(args[0], max_argument);
    return w ? create(*w, now) : "helper_invalid";
  }
  if (op == "fusion") {
    if (!need(1)) return "helper_invalid";
    auto req = assessment::Request::parse(args[0], now);
    if (!req) return std::string(error_label(req.error()));
    auto f = run::fusion_prerequisites(*req, now);
    return f ? bytes(run::serialize_value(*f))
             : std::string(run::label(f.error()));
  }
  if (op == "check" || op == "admitted") {
    if (!need(2)) return "helper_invalid";
    return plan(op == "check" ? run::check_response(args[0], args[1], now)
                              : run::check_admitted(args[0], args[1], now));
  }
  if (op == "response_raw" || op == "response_bytes") {
    if (!need(1)) return "helper_invalid";
    auto r = run::decode_response(args[0]);
    if (!r) return std::string(error_label(r.error()));
    return op == "response_bytes" ? bytes(r->to_bytes()) : dto(r);
  }
  if (op == "forecast_raw") {
    if (!need(1)) return "helper_invalid";
    return dto(run::decode_forecast(args[0]));
  }
  if (op == "envelope_raw" || op == "envelope_parse" ||
      op == "envelope_validate" || op == "envelope_horizon" ||
      op == "contract" || op == "planned") {
    if (args.empty()) return "helper_invalid";
    auto e = op == "envelope_parse"
                 ? assessment::measurement::Envelope::parse(args[0])
                 : assessment::measurement::decode_envelope(args[0]);
    if (!e) return std::string(error_label(e.error()));
    if (op == "envelope_horizon") {
      if (!need(1)) return "helper_invalid";
      auto result = e->validate_horizon(now);
      return result ? "ok" : std::string(error_label(result.error()));
    }
    if (op == "envelope_validate") {
      if (!need(2)) return "helper_invalid";
      auto p = d::decode<assessment::Policy>(args[1], max_argument);
      if (!p) return "helper_invalid";
      auto result = e->validate(*p);
      return result ? "ok" : std::string(error_label(result.error()));
    }
    if (op == "contract" || op == "planned") {
      if (!need(1)) return "helper_invalid";
      auto c = assessment::measurement::contract(
          *e, assessment::measurement::Bundle::RescoreFusion,
          {1ULL << 20, qualification::FactoryReexecution::Acknowledged});
      if (!c) return std::string(error_label(c.error()));
      if (op == "contract") return bytes(qualification::serialize_value(*c));
      auto work = assessment::measurement::planned_work(*c);
      if (!work) return std::string(error_label(work.error()));
      return "ok\t" + std::to_string(work->planned_workers) + "\t" +
             std::to_string(work->planned_factory_builds) + "\t" +
             std::to_string(work->planned_optimizer_steps);
    }
    if (!need(1)) return "helper_invalid";
    return dto(e);
  }
  if (op == "manifest2") {
    if (!need(5)) return "helper_invalid";
    auto m = execution::decode_manifest_v2(args[0]);
    if (!m) return "helper_invalid";
    return plan(m->check(args[1], args[2], args[3], args[4]));
  }
  if (op == "manifest3" || op == "manifest3fresh") {
    if (!need(6)) return "helper_invalid";
    auto m = execution::decode_manifest_v3(args[0]);
    if (!m) return "helper_invalid";
    auto native = execution::decode_native_binding(args[5]);
    if (!native) return "helper_invalid";
    execution::InProcessBindings b{
        args[1], args[2], args[3], args[4], m->entrypoint_sha256, *native};
    return plan(op == "manifest3" ? m->check(b) : m->check_fresh(b, now));
  }
  if (op == "profile_parse") {
    if (!need(1)) return "helper_invalid";
    auto p = profile::ProfileSummary::parse(args[0]);
    return p ? "ok" : std::string(error_label(p.error()));
  }
  if (op == "profile_link") {
    if (!need(3)) return "helper_invalid";
    auto r = execution::check_profile_link(args[0], args[1], args[2]);
    return r ? "ok" : std::string(error_label(r.error()));
  }
  return "helper_invalid";
}
inline std::string reply(std::string_view line) {
  auto tab = line.find('\t');
  if (tab == std::string_view::npos || tab > 64) return "helper_invalid";
  auto op = line.substr(0, tab);
  line.remove_prefix(tab + 1);
  tab = line.find('\t');
  if (tab == std::string_view::npos) return "helper_invalid";
  std::uint64_t now{};
  auto n = line.substr(0, tab);
  auto result = std::from_chars(n.data(), n.data() + n.size(), now);
  if (result.ec != std::errc{} || result.ptr != n.data() + n.size())
    return "helper_invalid";
  line.remove_prefix(tab + 1);
  std::vector<std::string> args;
  for (;;) {
    tab = line.find('\t');
    auto v = unhex(line.substr(0, tab));
    if (!v || args.size() == max_arguments) return "helper_invalid";
    args.push_back(std::move(*v));
    if (tab == std::string_view::npos) break;
    line.remove_prefix(tab + 1);
  }
  return execute(op, now, args);
}
}  // namespace akavion::protocol::historical_test
