#include <iostream>
#include <limits>
#include <sstream>

#include "akavion/runtime/runtime_admission.h"
#include "akavion/runtime/runtime_rules.h"
#include "runtime_control_json.h"
namespace r = akavion::runtime;
namespace d = r::detail;
namespace e = akavion::protocol::execution;
namespace {
std::string text(const d::Object& o, std::string_view k,
                 const std::string& fallback = {}) {
  std::string s;
  return d::get(o, k, s) ? s : fallback;
}
std::uint64_t number(const d::Object& o, std::string_view k,
                     std::uint64_t fallback = 0) {
  std::uint64_t n{};
  return d::get(o, k, n) ? n : fallback;
}
bool boolean(const d::Object& o, std::string_view k, bool fallback = false) {
  bool b{};
  return d::get(o, k, b) ? b : fallback;
}
std::string error(std::string_view why) {
  return "{\"ok\":false,\"reason\":" + d::quote(why) + "}";
}
std::string value(const std::string& raw) {
  return "{\"ok\":true,\"value\":" + raw + "}";
}
std::string result(r::Result<void> r) {
  return r ? value("null") : error(r.error().code);
}
template <class T>
std::string string_result(const r::Result<T>& r) {
  return r ? value(d::quote(*r)) : error(r.error().code);
}
std::string pair(std::pair<std::uint64_t, bool> s) {
  return "[" + std::to_string(s.first) + "," + (s.second ? "true" : "false") +
         "]";
}
std::optional<std::string> reason(const d::Object& o) {
  if (!o.contains("reason") || d::trim(o.at("reason")) == "null") return {};
  return text(o, "reason");
}
e::NativeBinding native(const d::Object& o) {
  return {text(o, "artifact_sha256", std::string(64, 'a')),
          text(o, "build_identity", "test"), "abi3-py311"};
}
class MemoryStorage final : public r::AdmissionStorage {
 public:
  std::map<std::string, std::string> files;
  std::vector<std::string> calls;
  std::size_t fail_at{};
  r::Result<void> tick(std::string path) {
    calls.push_back(std::move(path));
    if (fail_at && calls.size() == fail_at) return r::fail("pilot_io");
    return {};
  }
  r::Result<void> private_dir(std::string_view path) override {
    return tick("private:" + std::string(path));
  }
  r::Result<void> mkdir_private(std::string_view path) override {
    return tick("mkdir:" + std::string(path));
  }
  r::Result<void> create_private(std::string_view path,
                                 std::string_view bytes) override {
    auto r = tick("create:" + std::string(path));
    if (!r) return r;
    if (!files.emplace(std::string(path), bytes).second)
      return r::fail("pilot_io");
    return {};
  }
};
std::string execute(const d::Object& o) {
  auto op = text(o, "op");
  const r::HostIdentity host{text(o, "build_identity", "test"), "0.8.0"};
  const r::HostClock clock{o.contains("now") ? std::optional(number(o, "now"))
                                             : std::nullopt};
  if (op == "decide")
    return r::decide(o.contains("facts_raw") ? text(o, "facts_raw")
                                             : o.at("facts"));
  if (op == "state" || op == "session") {
    auto strategy = text(o, "strategy") == "rescore_fusion"
                        ? r::Strategy::RescoreFusion
                        : r::Strategy::Baseline;
    auto state = r::State::checked(number(o, "horizon"), number(o, "expected"),
                                   strategy, native(o));
    auto session =
        o.contains("composition")
            ? r::Session::checked_composed(
                  number(o, "horizon"), number(o, "expected"),
                  text(o, "composition") == "composed_exact"
                      ? r::Composition::ComposedExact
                      : r::Composition::Baseline,
                  native(o), number(o, "activation"))
            : r::Session::checked(number(o, "horizon"), number(o, "expected"),
                                  strategy, native(o), number(o, "activation"));
    if (!state) return error(state.error().code);
    if (!session) return error(session.error().code);
    std::string outputs = "[";
    auto actions = d::array(o.at("actions"));
    if (!actions) return error("driver_input");
    for (const auto& raw : *actions) {
      auto action = d::object(raw);
      if (!action) return error("driver_input");
      auto a = text(*action, "op");
      std::string out;
      auto step = number(*action, "step");
      if (a == "begin")
        out = result(op == "state" ? state->begin(number(*action, "global"),
                                                  number(*action, "horizon"),
                                                  number(*action, "startup"),
                                                  number(o, "activation"))
                                   : session->begin_json(action->at("facts")));
      else if (a == "step_begin")
        out = result(op == "state" ? state->step_begin(step)
                                   : session->step_begin(step));
      else if (a == "pre_optimizer")
        out = result(op == "state" ? state->pre_optimizer(step)
                                   : session->pre_optimizer(step));
      else if (a == "step_end")
        out = result(op == "state" ? state->step_end(step)
                                   : session->step_end(step));
      else if (a == "refuse") {
        state->refuse();
        out = value("null");
      } else if (a == "snapshot")
        out = value(
            pair(op == "state" ? state->snapshot() : session->snapshot()));
      else if (a == "finalize") {
        auto metadata = action->contains("metadata")
                            ? action->at("metadata")
                            : "{\"monitor_overhead_ns\":0,\"fallback_batches\":"
                              "0,\"event_log_dropped_events\":0,\"event_log_"
                              "dropped_bytes\":0,\"all_in_host_wall_us\":0}";
        if (op == "session")
          out = string_result(session->finalize_json(
              boolean(*action, "success"), reason(*action), metadata));
        else {
          auto m = r::parse_metadata(metadata);
          if (!m) return error("driver_input");
          auto rec =
              state->finalize(boolean(*action, "success"), reason(*action), *m);
          auto bytes = e::serialize_value(rec);
          out = bytes ? value(d::quote(*bytes)) : error("serialization");
        }
      } else
        return error("driver_input");
      if (outputs.size() > 1) outputs += ',';
      outputs += out;
    }
    return value(outputs + "]");
  }
  if (op == "counters") {
    r::Counters counters;
    std::string out = "[";
    auto actions = d::array(o.at("actions"));
    if (!actions) return error("driver_input");
    for (const auto& raw : *actions) {
      auto a = d::object(raw);
      if (!a) return error("driver_input");
      auto method = text(*a, "op");
      std::string v;
      if (method == "observe") {
        auto opt = [&](const char* k) -> std::optional<std::uint64_t> {
          return a->contains(k) && d::trim(a->at(k)) != "null"
                     ? std::optional(number(*a, k))
                     : std::nullopt;
        };
        counters.observe(number(*a, "step"), opt("tokens"), opt("samples"));
        v = value("null");
      } else if (method == "phase")
        v = result(counters.phase(text(*a, "phase"), number(*a, "at")));
      else if (method == "take") {
        std::string times = "{";
        for (const auto& [phase, ns] :
             counters.take_phase_ns(number(*a, "at"))) {
          if (times.size() > 1) times += ',';
          times += d::quote(phase) + ":" + std::to_string(ns);
        }
        v = value(times + "}");
      } else if (method == "snapshot") {
        auto [completed, tokens, samples] = counters.snapshot();
        v = value("[" + std::to_string(completed) + "," +
                  (tokens ? std::to_string(*tokens) : "null") + "," +
                  (samples ? std::to_string(*samples) : "null") + "]");
      } else
        return error("driver_input");
      if (out.size() > 1) out += ',';
      out += v;
    }
    return value(out + "]");
  }
  if (op == "gpu_key") {
    std::vector<std::uint8_t> key(
        number(o, "key_length", 32),
        static_cast<std::uint8_t>(number(o, "key_byte")));
    return string_result(r::gpu_key(key, text(o, "uuid")));
  }
  if (op == "interval_union") {
    auto spans = d::array(o.at("spans"));
    if (!spans) return error("driver_input");
    std::vector<std::pair<std::uint64_t, std::uint64_t>> v;
    for (const auto& span : *spans) {
      auto pair = d::array(span);
      std::uint64_t a{}, b{};
      if (!pair || pair->size() != 2 || !d::scalar((*pair)[0], a) ||
          !d::scalar((*pair)[1], b))
        return error("driver_input");
      v.emplace_back(a, b);
    }
    auto n = r::interval_union(std::move(v));
    return n ? value(std::to_string(*n)) : error(n.error().code);
  }
  if (op == "check_live_arm")
    return string_result(r::check_live_arm(
        text(o, "record"), text(o, "worker"), text(o, "trial"),
        text(o, "native"), text(o, "profile"), text(o, "report")));
  if (op == "check_profile")
    return result(
        r::check_profile(text(o, "local"), text(o, "candidate"), host));
  if (op == "live_session" || op == "admit") {
    auto s = op == "live_session"
                 ? r::live_session(text(o, "local"), text(o, "contract"),
                                   text(o, "profile"), text(o, "candidate"),
                                   text(o, "strategy"), host)
                 : r::admit(text(o, "manifest"), text(o, "manifest_sha256"),
                            text(o, "request"), text(o, "response"),
                            text(o, "local"), text(o, "candidate"), host);
    return s ? value(d::quote(s->strategy())) : error(s.error().code);
  }
  if (op == "pilot_live_session") {
    auto s = r::pilot_live_session(
        text(o, "local"), text(o, "candidate"), text(o, "contract"),
        text(o, "strategy"), text(o, "entrypoint"), text(o, "artifact"), host);
    return s ? value(d::quote(s->strategy())) : error(s.error().code);
  }
  if (op == "pilot_request") {
    r::RequestInputs in{text(o, "nonce"),
                        text(o, "registration"),
                        text(o, "strategy"),
                        text(o, "profile"),
                        {},
                        text(o, "intent")};
    if (o.contains("report") && d::trim(o.at("report")) != "null")
      in.report = text(o, "report");
    return string_result(r::pilot_request(in, clock));
  }
  if (op == "admit_in_process") {
    r::AdmissionInputs in{text(o, "request"),
                          text(o, "response"),
                          text(o, "local"),
                          text(o, "candidate"),
                          text(o, "entrypoint"),
                          text(o, "artifact"),
                          "/run",
                          "/profile",
                          number(o, "uptime", 1)};
    MemoryStorage store;
    store.fail_at = number(o, "io_fail");
    auto admitted = r::admit_in_process(in, host, clock, store);
    if (!admitted) return error(admitted.error().code);
    if (boolean(o, "repeat")) {
      auto repeated = r::admit_in_process(in, host, clock, store);
      return repeated ? error("replay_accepted") : error(repeated.error().code);
    }
    return value("[" + d::quote(admitted->manifest) + "," +
                 d::quote(admitted->audit) + "," +
                 d::quote(admitted->session.strategy()) + "]");
  }
  return error("driver_input");
}
}  // namespace
int main() {
  std::string line;
  while (std::getline(std::cin, line)) {
    try {
      auto o = d::object(line);
      std::cout << (o ? execute(*o) : error("driver_input")) << '\n';
    } catch (const std::exception&) {
      std::cout << error("native_exception") << '\n';
    }
  }
}
