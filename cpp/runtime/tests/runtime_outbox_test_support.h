#pragma once
#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "akavion/runtime/runtime_outbox.h"
namespace m5 {
inline void require(bool b, std::string_view why) {
  if (!b) throw std::runtime_error(std::string(why));
}
struct Temp {
  std::filesystem::path path;
  Temp() {
    char name[] = "/tmp/akavion-m5-XXXXXX";
    auto* made = ::mkdtemp(name);
    require(made != nullptr, "mkdtemp");
    path = made;
  }
  ~Temp() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
  Temp(const Temp&) = delete;
  Temp& operator=(const Temp&) = delete;
};
inline std::string read(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  require(bool(in), "read file");
  std::ostringstream s;
  s << in.rdbuf();
  return s.str();
}
inline void wait(const akavion::runtime::AppendTicket& ticket) {
  auto fd = ticket.fileno();
  require(bool(fd), "ticket fileno");
  struct pollfd p{*fd, POLLIN, 0};
  int result;
  do {
    result = ::poll(&p, 1, 10000);
  } while (result < 0 && errno == EINTR);
  require(result == 1 && (p.revents & (POLLIN | POLLHUP)) != 0,
          "bounded append EOF");
  char c;
  require(::read(*fd, &c, 1) == 0, "notification is EOF");
}
inline std::string event(
    std::uint64_t seq, std::string_view kind = "process_interval",
    std::string_view body =
        R"({"start_utc_ns":1,"start_mono_ns":2,"end_utc_ns":null,"end_mono_ns":null})") {
  return R"({"schema":"akavion.run-event.v1","run_id":"11111111-1111-4111-8111-111111111111","emitter_id":"22222222-2222-4222-8222-222222222222","seq":)" +
         std::to_string(seq) + R"(,"kind":")" + std::string(kind) +
         R"(","utc_ns":1000,"mono_ns":1000,"consent_version":"akavion.telemetry-consent.v1","body":)" +
         std::string(body) + "}";
}
inline constexpr std::string_view run = "11111111-1111-4111-8111-111111111111";
inline constexpr std::string_view emitter =
    "22222222-2222-4222-8222-222222222222";
inline std::filesystem::path spool(const Temp& t) {
  return t.path / "outbox" / emitter;
}
inline std::filesystem::path sealed(const Temp& t, std::uint64_t seq = 1) {
  std::ostringstream s;
  s << "seg-" << std::setw(20) << std::setfill('0') << seq << ".jsonl";
  return spool(t) / s.str();
}
}  // namespace m5
