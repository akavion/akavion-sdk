#include "akavion/runtime/runtime_filesystem.h"
#include "runtime_control_json.h"
#include "runtime_outbox_test_support.h"
namespace r = akavion::runtime;
namespace d = r::detail;
namespace fs = std::filesystem;
namespace {
template <class T>
std::string encode(const T& v) {
  std::string out;
  if (glz::write<d::write_options>(v, out))
    throw std::runtime_error("driver encode");
  return out;
}
std::string text(const d::Object& o, std::string_view key) {
  std::string v;
  if (!d::get(o, key, v)) throw std::runtime_error("driver input");
  return v;
}
std::string error(std::string_view code) {
  return "{\"ok\":false,\"reason\":" + d::quote(code) + "}";
}
std::string value(const std::string& raw) {
  return "{\"ok\":true,\"value\":" + raw + "}";
}
template <class T>
std::string scalar(const r::Result<T>& v) {
  return v ? value(encode(*v)) : error(v.error().code);
}
std::string execute(const d::Object& input) {
  m5::Temp temp;
  auto opened = r::Outbox::open(temp.path, text(input, "run_id"),
                                text(input, "registration"));
  if (!opened) return error(opened.error().code);
  auto& o = *opened;
  auto parsed_actions = d::array(input.at("actions"));
  if (!parsed_actions || parsed_actions->size() > 128)
    return error("driver_input");
  const auto& actions = *parsed_actions;
  std::vector<r::AppendTicket> tickets;
  std::vector<glz::raw_json> outputs;
  for (const auto& raw : actions) {
    auto parsed = d::object(raw);
    if (!parsed) return error("driver_input");
    const auto& a = *parsed;
    const auto op = text(a, "op");
    std::string out;
    if (op == "append")
      out = scalar(o.append(text(a, "raw")));
    else if (op == "begin") {
      auto ticket = o.begin_append(text(a, "raw"));
      if (ticket) {
        out = scalar(ticket->seq());
        tickets.push_back(std::move(*ticket));
      } else
        out = error(ticket.error().code);
    } else if (op == "finish" || op == "wait") {
      std::uint64_t index{};
      if (!d::get(a, "ticket", index) || index >= tickets.size())
        return error("driver_input");
      m5::wait(tickets[static_cast<std::size_t>(index)]);
      out = op == "wait" ? value("null")
                         : scalar(o.finish_append(
                               tickets[static_cast<std::size_t>(index)]));
    } else if (op == "pending") {
      auto ticket = o.pending_ticket();
      out = !ticket    ? error(ticket.error().code)
            : !*ticket ? value("null")
                       : scalar((**ticket).seq());
    } else if (op == "next")
      out = scalar(o.next_seq());
    else if (op == "health") {
      auto h = o.health();
      out = h ? value(d::quote(*h)) : error(h.error().code);
    } else if (op == "drops")
      out = scalar(o.drops());
    else if (op == "allows")
      out = scalar(o.allows_kind(text(a, "kind")));
    else if (op == "fill" || op == "quarantine") {
      std::uint64_t bytes{};
      if (!d::get(a, "bytes", bytes) || bytes > (64ULL << 20))
        return error("driver_input");
      auto path = m5::spool(temp) / "seg-fill.jsonl";
      if (op == "quarantine") {
        auto made = r::filesystem::mkdir_private(temp.path / "quarantine");
        if (!made) return error(made.error().code);
        path = temp.path / "quarantine" /
               (std::string(m5::emitter) + "-seg-collision.reason");
      }
      {
        std::ofstream file(path);
      }
      fs::resize_file(path, bytes);
      out = value("null");
    } else if (op == "segments") {
      std::uint64_t count{};
      if (!d::get(a, "count", count) || count > 16384)
        return error("driver_input");
      for (std::uint64_t i = 0; i < count; ++i) {
        std::ofstream file(m5::spool(temp) /
                           ("seg-fill-" + std::to_string(i) + ".jsonl"));
        m5::require(bool(file), "segment quota fixture");
      }
      out = value("null");
    } else if (op == "health_merge") {
      auto raw_health = o.health();
      if (!raw_health) return error(raw_health.error().code);
      auto current =
          akavion::protocol::telemetry::OutboxHealth::parse(*raw_health);
      auto other =
          akavion::protocol::telemetry::OutboxHealth::parse(text(a, "other"));
      if (!current || !other)
        out = error("invalid_outbox_health");
      else {
        auto merged = current->merge(*other);
        if (!merged)
          out = error("invalid_outbox_health");
        else {
          auto bytes = merged->canonical_bytes();
          out =
              bytes ? value(d::quote(*bytes)) : error("invalid_outbox_health");
        }
      }
    } else if (op == "occupied") {
      m5::require(
          bool(r::filesystem::create_private(m5::sealed(temp), "canary", true)),
          "occupied slot");
      out = value("null");
    } else
      return error("driver_input");
    outputs.emplace_back(std::move(out));
  }
  // Settle before inspecting immutable files; destructor never waits for I/O.
  for (const auto& ticket : tickets) m5::wait(ticket);
  std::map<std::string, std::string> files;
  if (fs::exists(m5::spool(temp)))
    for (const auto& entry : fs::directory_iterator(m5::spool(temp))) {
      const auto name = entry.path().filename().string();
      if (name.size() == 30 && name.starts_with("seg-") &&
          name.ends_with(".jsonl"))
        files[name] = m5::read(entry.path());
    }
  return value("{\"outputs\":" + encode(outputs) +
               ",\"files\":" + encode(files) + "}");
}
}  // namespace
int main() {
  std::string line;
  while (std::getline(std::cin, line)) {
    try {
      auto input = d::object(line);
      std::cout << (input ? execute(*input) : error("driver_input")) << '\n';
    } catch (const std::exception&) {
      std::cout << error("driver_exception") << '\n';
    }
  }
}
