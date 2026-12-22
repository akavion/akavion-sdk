#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "telemetry_support.h"
namespace t = akavion::protocol::telemetry;
namespace {
void check(bool value) {
  if (!value) throw std::runtime_error("telemetry_check_failed");
}
std::string file(const std::string& path) {
  std::ifstream in(path);
  check(in.good());
  return {std::istreambuf_iterator<char>(in), {}};
}
}  // namespace
int main(int argc, char** argv) {
  try {
    check(argc == 2);
    const std::string dir = argv[1];
    auto bytes = file(dir + "/outbox-health.valid.json");
    auto health = t::OutboxHealth::parse(bytes);
    check(health.has_value());
    check(health->canonical_bytes() == bytes);
    check(health->merge(*health) == health);
    for (const auto* name : {"outbox-health.unknown-field.invalid.json",
                             "outbox-health.unknown-kind.invalid.json",
                             "outbox-health.zero-drop.invalid.json",
                             "outbox-health.oversize.invalid.json"})
      check(!t::OutboxHealth::parse(file(dir + "/" + name)));
    check(t::MetricId::parse("loss")->is_builtin());
    check(!t::MetricId::parse("Upper"));
    check(!t::MetricId::parse("a\xc3\xa9"));
    check(t::MetricId::parse(std::string(64, 'a')).has_value());
    check(!t::MetricId::parse(std::string(65, 'a')));
    check(t::GpuKey::parse(std::string(32, 'a')).has_value());
    check(!t::GpuKey::parse(std::string(32, 'A')));
    for (const auto* raw :
         {"0", "-0", "18446744073709551615", "-9223372036854775808",
          "18446744073709551616", "1e-4000", "2.2250738585072014e-308",
          "5e-324", "1.7976931348623157e308"}) {
      auto f = t::FiniteMetric::parse(raw);
      check(f.has_value());
      check(f->as_f64().has_value());
      check(f->json().has_value());
    }
    check(!t::FiniteMetric::parse("1e309"));
    check(!t::FiniteMetric::parse("NaN"));
    check(!t::FiniteMetric::parse("01"));
    check(!t::FiniteMetric::parse("1e"));
    check(t::FiniteMetric::parse("-0")->json() == "-0.0");
    check(t::FiniteMetric::parse("1.0")->json() == "1.0");
    check(t::FiniteMetric::parse("1e16")->json() == "1e+16");
    check(std::get<t::TaggedMetric>(
              t::metric_from_f64(std::numeric_limits<double>::quiet_NaN()))
              .nonfinite == t::Nonfinite::Nan);
    check(
        !t::Consent::parse("{\"schema\":\"akavion.telemetry-consent.v1\","
                           "\"categories\":[\"planning\",\"planning\"]}"));
    auto id = akavion::protocol::UuidV4::parse(
        "11111111-1111-4111-8111-111111111111");
    check(id.has_value());
    t::RunEvent event{t::EventSchema::V1,
                      *id,
                      *id,
                      1,
                      1,
                      0,
                      t::ConsentVersion::V1,
                      t::Heartbeat{0, t::Phase::Setup}};
    auto encoded = event.canonical_bytes();
    check(encoded.has_value());
    check(t::RunEvent::parse(*encoded) == event);
    check(event.validate_first().has_value());
    check(event.replay_against({}) == t::Replay::New);
    auto digest = event.digest();
    check(digest.has_value());
    check(event.replay_against(*digest) == t::Replay::Duplicate);
    check(event.replay_against("bad") == t::Replay::Conflict);
    auto previous = event;
    event.seq = 2;
    event.mono_ns = 1;
    check(event.validate_follows(previous).has_value());
    event.mono_ns = 0;
    std::get<t::Heartbeat>(previous.body).completed_steps = 1;
    check(!event.validate_follows(previous));
    t::EventBatch batch{t::BatchSchema::V1, {event}};
    auto batch_json = batch.canonical_bytes();
    check(batch_json.has_value());
    check(t::EventBatch::parse(*batch_json) == batch);
    // Batch parse intentionally leaves UTC receipt/local range checks to
    // callers.
    batch.records[0].utc_ns = 0;
    auto raw = t::serialize_value(batch);
    check(raw.has_value());
    auto parsed = t::EventBatch::parse(*raw);
    check(parsed.has_value());
    check(!parsed->canonical_bytes());
    check(!t::EventBatch::parse(
        "{\"schema\":\"akavion.run-event-batch.v1\",\"records\":[]}"));
    // C++ enum casts cannot forge a consent or local protocol admission.
    t::Consent forged{t::ConsentVersion::V1,
                      {std::bit_cast<t::ConsentCategory>(std::uint8_t{255})}};
    check(!forged.validate());
    auto forged_event = event;
    forged_event.schema = std::bit_cast<t::EventSchema>(std::uint8_t{255});
    check(!forged_event.validate_local());
    // Mutable DTO raw construction is separate from artifact input caps.
    auto registration = t::decode_value<t::Registration>(
        file(dir + "/registration.valid.json"));
    check(registration.has_value());
    auto skyrl = *registration;
    skyrl.framework = t::ObservedFramework::SkyrlGrpo;
    skyrl.mode = t::Mode::Profile;
    skyrl.strategy.reset();
    check(!skyrl.validate());
    skyrl.sdk_version = t::SdkVersion::V080;
    skyrl.adapter_version = skyrl.sdk_version;
    skyrl.runtime_version = t::Runtime::V080;
    auto skyrl_wire = skyrl.canonical_bytes();
    check(skyrl_wire &&
          skyrl_wire->find("\"skyrl_grpo\"") != std::string::npos);
    check(t::Registration::parse(*skyrl_wire) == skyrl);
    check(!skyrl.allows_planning());
    skyrl.strategy = registration->strategy;
    check(!skyrl.validate());
    skyrl.mode = t::Mode::Optimize;
    check(!skyrl.validate());
    for (const auto [fw, label] :
         std::array<std::pair<t::ObservedFramework, std::string_view>, 2>{
             {{t::ObservedFramework::MilesGrpo, "\"miles_grpo\""},
              {t::ObservedFramework::SlimeGrpo, "\"slime_grpo\""}}}) {
      auto reg = *registration;
      reg.framework = fw;
      reg.mode = t::Mode::Profile;
      reg.strategy.reset();
      check(!reg.validate());
      reg.sdk_version = t::SdkVersion::V080;
      reg.adapter_version = reg.sdk_version;
      reg.runtime_version = t::Runtime::V080;
      auto wire = reg.canonical_bytes();
      check(wire && wire->find(label) != std::string::npos);
      check(t::Registration::parse(*wire) == reg);
      check(!reg.allows_planning());
      reg.strategy = registration->strategy;
      check(!reg.validate());
      reg.mode = t::Mode::Optimize;
      check(!reg.validate());
    }
    registration->declared_metric_ids.clear();
    registration->declared_eval_ids.clear();
    for (std::size_t i = 0; i < 32; ++i) {
      auto id_text = "m" + std::to_string(i);
      id_text.append(64 - id_text.size(), 'a');
      auto metric = t::MetricId::parse(id_text);
      check(metric.has_value());
      registration->declared_metric_ids.push_back(*metric);
      registration->declared_eval_ids.push_back(*metric);
    }
    check(registration->validate().has_value());
    check(!registration->canonical_bytes());
    auto unbounded = t::serialize_value(*registration);
    check(unbounded.has_value());
    check(t::decode_value<t::Registration>(*unbounded) == registration);
    check(!t::Registration::parse(*unbounded));
    auto key = event.replay_key();
    check(std::hash<t::ReplayKey>{}(key) == std::hash<t::ReplayKey>{}(key));
    // Deep hostile content is rejected with bounded parser recursion and flat
    // destruction; no recursively owning DOM is ever materialized.
    std::string deep(10000, '[');
    deep += "0";
    deep.append(10000, ']');
    check(!t::decode_value<t::Consent>(deep));
    return 0;
  } catch (...) {
    return 1;
  }
}
