#include <bit>

#include "telemetry_support.h"
namespace {
using namespace telemetry_test;
std::string run(const std::string& op, const std::vector<std::string>& a) {
  if (a.empty()) return "helper_invalid";
  const auto& b = a[0];
  if (op == "raw.EventSchema") return dto(t::decode_value<t::EventSchema>(b));
  if (op == "raw.BatchSchema") return dto(t::decode_value<t::BatchSchema>(b));
  if (op == "raw.OutboxHealthSchema")
    return dto(t::decode_value<t::OutboxHealthSchema>(b));
  if (op == "raw.OutboxWriter") return dto(t::decode_value<t::OutboxWriter>(b));
  if (op == "raw.ConsentVersion")
    return dto(t::decode_value<t::ConsentVersion>(b));
  if (op == "raw.ConsentCategory")
    return dto(t::decode_value<t::ConsentCategory>(b));
  if (op == "raw.Kind") return dto(t::decode_value<t::Kind>(b));
  if (op == "raw.Mode") return dto(t::decode_value<t::Mode>(b));
  if (op == "raw.ObservedFramework")
    return dto(t::decode_value<t::ObservedFramework>(b));
  if (op == "raw.SdkVersion") return dto(t::decode_value<t::SdkVersion>(b));
  if (op == "raw.ExecutedStrategy")
    return dto(t::decode_value<t::ExecutedStrategy>(b));
  if (op == "raw.Role") return dto(t::decode_value<t::Role>(b));
  if (op == "raw.WorkerKind") return dto(t::decode_value<t::WorkerKind>(b));
  if (op == "raw.Phase") return dto(t::decode_value<t::Phase>(b));
  if (op == "raw.TimingBasis") return dto(t::decode_value<t::TimingBasis>(b));
  if (op == "raw.FailureCode") return dto(t::decode_value<t::FailureCode>(b));
  if (op == "raw.NativeReason") return dto(t::decode_value<t::NativeReason>(b));
  if (op == "raw.FallbackReason")
    return dto(t::decode_value<t::FallbackReason>(b));
  if (op == "raw.TerminalStatus")
    return dto(t::decode_value<t::TerminalStatus>(b));
  if (op == "raw.Coverage") return dto(t::decode_value<t::Coverage>(b));
  if (op == "raw.AllocationSource")
    return dto(t::decode_value<t::AllocationSource>(b));
  if (op == "raw.RateSource") return dto(t::decode_value<t::RateSource>(b));
  if (op == "raw.AccountingBasis")
    return dto(t::decode_value<t::AccountingBasis>(b));
  if (op == "raw.Nonfinite") return dto(t::decode_value<t::Nonfinite>(b));
  if (op == "raw.Rejection") return dto(t::decode_value<t::Rejection>(b));
  if (op == "raw.MetricId") return dto(t::decode_value<t::MetricId>(b));
  if (op == "raw.GpuKey") return dto(t::decode_value<t::GpuKey>(b));
  if (op == "raw.FiniteMetric") return dto(t::decode_value<t::FiniteMetric>(b));
  if (op == "raw.MetricValue") return dto(t::decode_value<t::MetricValue>(b));
  if (op == "raw.StrategyRef") return dto(t::decode_value<t::StrategyRef>(b));
  if (op == "raw.Consent") return dto(t::decode_value<t::Consent>(b));
  if (op == "raw.RunStarted") return dto(t::decode_value<t::RunStarted>(b));
  if (op == "raw.Registration") return dto(t::decode_value<t::Registration>(b));
  if (op == "raw.Metric") return dto(t::decode_value<t::Metric>(b));
  if (op == "raw.EmitterStarted")
    return dto(t::decode_value<t::EmitterStarted>(b));
  if (op == "raw.Heartbeat") return dto(t::decode_value<t::Heartbeat>(b));
  if (op == "raw.Metrics") return dto(t::decode_value<t::Metrics>(b));
  if (op == "raw.Eval") return dto(t::decode_value<t::Eval>(b));
  if (op == "raw.Failure") return dto(t::decode_value<t::Failure>(b));
  if (op == "raw.VisibleGpuGroup")
    return dto(t::decode_value<t::VisibleGpuGroup>(b));
  if (op == "raw.GpuVisibility")
    return dto(t::decode_value<t::GpuVisibility>(b));
  if (op == "raw.BoundGpu") return dto(t::decode_value<t::BoundGpu>(b));
  if (op == "raw.GpuBinding") return dto(t::decode_value<t::GpuBinding>(b));
  if (op == "raw.ProcessInterval")
    return dto(t::decode_value<t::ProcessInterval>(b));
  if (op == "raw.RunEnded") return dto(t::decode_value<t::RunEnded>(b));
  if (op == "raw.Progress") return dto(t::decode_value<t::Progress>(b));
  if (op == "raw.OutboxDrops") return dto(t::decode_value<t::OutboxDrops>(b));
  if (op == "raw.OutboxHealth") return dto(t::decode_value<t::OutboxHealth>(b));

  if (op == "consent") return dto(t::Consent::parse(b));
  if (op == "registration") {
    auto v = t::Registration::parse(b);
    return v ? result(v->canonical_bytes()) : "invalid_artifact";
  }
  if (op == "registration.validate") {
    auto v = t::decode_value<t::Registration>(b);
    return v ? unit(v->validate()) : "invalid_artifact";
  }
  if (op == "registration.start") {
    auto v = t::decode_value<t::Registration>(b);
    return v ? dto(std::expected<t::RunStarted, Error>(v->start_metadata()))
             : "invalid_artifact";
  }
  if (op == "registration.planning") {
    auto v = t::decode_value<t::Registration>(b);
    return v ? (v->allows_planning() ? "true" : "false") : "invalid_artifact";
  }
  if (op == "health") return dto(t::OutboxHealth::parse(b));
  if (op == "health.merge" && a.size() == 2) {
    auto l = t::OutboxHealth::parse(b), r = t::OutboxHealth::parse(a[1]);
    return l && r ? dto(l->merge(*r)) : "invalid_artifact";
  }
  if (op == "event") return dto(t::RunEvent::parse(b));
  if (op == "batch") return dto(t::EventBatch::parse(b));
  if (op == "batch.canonical") {
    auto v = t::EventBatch::parse(b);
    return v ? result(v->canonical_bytes()) : "invalid_artifact";
  }
  if (op == "number.f64") {
    auto f = t::FiniteMetric::parse(b);
    if (!f) return "invalid_artifact";
    const auto projection = f->as_f64();
    if (!projection) return "invalid_artifact";
    return std::to_string(std::bit_cast<std::uint64_t>(*projection));
  }
  if (op == "metric.from_bits") {
    auto bits = integer(b);
    if (!bits) return "helper_invalid";
    return result(
        t::serialize_value(t::metric_from_f64(std::bit_cast<double>(*bits))));
  }
  if (op == "metric_id.builtin") {
    auto id = t::MetricId::parse(b);
    return id ? (id->is_builtin() ? "true" : "false") : "invalid_artifact";
  }
  if (op == "category") {
    auto k = t::decode_value<t::Kind>(b);
    return k ? std::string(t::label(t::category(*k))) : "invalid_artifact";
  }
  auto e = contextual(b);
  if (!e) return "invalid_artifact";
  if (op == "event.canonical") return result(e->canonical_bytes());
  if (op == "event.local") return unit(e->validate_local());
  if (op == "event.registration") return dto(e->registration());
  if (op == "event.first") return unit(e->validate_first());
  if (op == "event.digest") return result(e->digest());
  if (op == "event.completed") {
    auto s = e->completed_steps();
    return s ? std::to_string(*s) : "null";
  }
  if (op == "event.key") {
    auto k = e->replay_key();
    return std::string(k.run_id.as_str()) + "/" +
           std::string(k.emitter_id.as_str()) + "/" + std::to_string(k.seq);
  }
  if (op == "event.follows" && a.size() == 2) {
    auto p = contextual(a[1]);
    return p ? unit(e->validate_follows(*p)) : "invalid_artifact";
  }
  if (op == "event.clock" && a.size() == 2) {
    auto receipt = integer(a[1]);
    if (!receipt) return "helper_invalid";
    auto c = e->clock_at_receipt(*receipt);
    return c ? (*c == t::ClockStatus::Suspect ? "suspect" : "within_window")
             : std::string(t::label(c.error()));
  }
  if (op == "event.replay") {
    std::optional<std::string_view> stored;
    if (a.size() > 1 && t::detail::utf8(a[1])) stored = a[1];
    auto r = e->replay_against(stored);
    return r ? (*r == t::Replay::New         ? "new"
                : *r == t::Replay::Duplicate ? "duplicate"
                                             : "conflict")
             : "invalid_artifact";
  }
  if (op == "event.upload" && a.size() == 3) {
    auto id = akavion::protocol::UuidV4::parse(a[1]);
    auto r = t::decode_value<t::Registration>(a[2]);
    return id && r ? unit(e->validate_for_upload(*id, *r)) : "invalid_artifact";
  }
  return "helper_invalid";
}
}  // namespace
int main() {
  try {
    std::string line;
    char c{};
    while (std::cin.get(c)) {
      if (c != '\n') {
        if (line.size() == telemetry_test::max_frame) {
          std::cout << "helper_invalid\n";
          return 0;
        }
        line += c;
        continue;
      }
      std::vector<std::string> parts;
      std::size_t begin = 0;
      while (true) {
        auto end = line.find('\t', begin);
        parts.push_back(
            line.substr(begin, end == std::string::npos ? end : end - begin));
        if (end == std::string::npos) break;
        begin = end + 1;
      }
      bool okay = parts.size() >= 2 && parts.size() <= 5;
      std::vector<std::string> args;
      for (std::size_t i = 1; i < parts.size() && okay; ++i) {
        auto value = telemetry_test::unhex(parts[i]);
        if (value)
          args.push_back(std::move(*value));
        else
          okay = false;
      }
      std::cout << (okay ? run(parts[0], args) : "helper_invalid") << '\n';
      line.clear();
    }
    if (!line.empty()) std::cout << "helper_invalid\n";
  } catch (const std::bad_alloc&) {
    std::cout << "native_allocation_failure\n";
    return 2;
  } catch (...) {
    std::cout << "native_internal_failure\n";
    return 2;
  }
}
