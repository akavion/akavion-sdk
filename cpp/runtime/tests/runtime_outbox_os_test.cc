#include <fcntl.h>
#include <sys/wait.h>

#include <chrono>
#include <condition_variable>
#include <future>
#include <mutex>

#include "akavion/runtime/runtime_filesystem.h"
#include "runtime_outbox_test_support.h"
#include "runtime_posix.h"
namespace r = akavion::runtime;
namespace t = akavion::protocol::telemetry;
namespace fs = std::filesystem;
using m5::require;
namespace {
struct SyncProbe {
  static inline int calls{};
  static inline int weaker_calls{};
  static inline bool fail{};
  static int perform() {
    ++calls;
    if (calls < 3) {
      errno = EINTR;
      return -1;
    }
    if (fail) {
      errno = EIO;
      return -1;
    }
    return 0;
  }
  static int sync(int) {
#ifdef __APPLE__
    ++weaker_calls;
#endif
    return perform();
  }
  static int full_sync(int) { return perform(); }
};
void sync_tests() {
  require(r::detail::sync_all<SyncProbe>(-1) == 0 && SyncProbe::calls == 3 &&
              SyncProbe::weaker_calls == 0,
          "sync_all retries EINTR with the target-correct barrier");
  SyncProbe::calls = 0;
  SyncProbe::fail = true;
  require(r::detail::sync_all<SyncProbe>(-1) == -1 && errno == EIO &&
              SyncProbe::calls == 3 && SyncProbe::weaker_calls == 0,
          "failed drive barrier cannot fall back to weaker fsync");
  int opens = 0;
  const auto opened = r::detail::retry_interrupted([&] {
    ++opens;
    if (opens == 1) {
      errno = EINTR;
      return -1;
    }
    return 7;
  });
  require(opened == 7 && opens == 2,
          "open retry preserves the successful descriptor");
}
template <class T>
void error(const r::Result<T>& x, std::string_view code) {
  require(!x && x.error().code == code, code);
}
r::Outbox open(
    const m5::Temp& dir, const std::string& registration,
    std::shared_ptr<r::OutboxIo> io = std::make_shared<r::OutboxIo>()) {
  auto o = r::Outbox::open(dir.path, m5::run, registration, std::move(io));
  require(bool(o), "open outbox");
  return std::move(*o);
}
t::OutboxHealth health(const r::Outbox& o) {
  auto raw = o.health();
  require(bool(raw), "health");
  auto parsed = t::OutboxHealth::parse(*raw);
  require(bool(parsed), "parse health");
  return *parsed;
}
struct Fault final : r::OutboxIo {
  enum class Stage : std::uint8_t {
    Before,
    Written,
    Synced,
    Cleanup,
    DirSync,
    Both,
    Unknown,
    Occupied
  } stage;
  explicit Fault(Stage s) : stage(s) {}
  r::Result<void> prepare(const fs::path& path,
                          std::string_view bytes) override {
    if (stage == Stage::Unknown) throw std::runtime_error("test unknown");
    if (stage == Stage::Before) return r::fail("pilot_io");
    if (stage == Stage::Written) {
      std::ofstream(path) << bytes;
      return r::fail("pilot_io");
    }
    auto result = OutboxIo::prepare(path, bytes);
    if (!result) return result;
    if (stage == Stage::Synced) return r::fail("pilot_io");
    if (stage == Stage::Occupied) {
      return r::filesystem::create_private(
          path.parent_path() / "seg-00000000000000000001.jsonl", "canary",
          true);
    }
    return {};
  }
  r::Result<void> cleanup(const fs::path& path) override {
    if (stage == Stage::Cleanup || stage == Stage::Both)
      return r::fail("cleanup_fault");
    return OutboxIo::cleanup(path);
  }
  r::Result<void> sync_published(const fs::path& path) override {
    synced = true;
    if (stage == Stage::DirSync || stage == Stage::Both)
      return r::fail("sync_fault");
    return OutboxIo::sync_published(path);
  }
  bool synced{};  // read only after completion acquire
};
struct Gate final : r::OutboxIo {
  std::promise<void> entered, release;
  std::shared_future<void> ready = release.get_future().share();
  r::Result<void> prepare(const fs::path& path,
                          std::string_view bytes) override {
    entered.set_value();
    ready.wait();
    return OutboxIo::prepare(path, bytes);
  }
};
void filesystem_tests() {
  m5::Temp dir;
  r::PosixAdmissionStorage s;
  require(bool(s.private_dir(dir.path.string())), "private 0700 directory");
  error(s.private_dir("relative"), "run_dir_not_private");
  require(::chmod(dir.path.c_str(), 0750) == 0, "chmod");
  error(s.private_dir(dir.path.string()), "run_dir_not_private");
  require(::chmod(dir.path.c_str(), 0700) == 0, "chmod private");
  fs::create_directory_symlink(dir.path, dir.path / "alias");
  error(s.private_dir((dir.path / "alias").string()), "run_dir_not_private");
  require(bool(s.mkdir_private((dir.path / "claims").string())),
          "claims create parent sync");
  require(bool(s.mkdir_private((dir.path / "claims").string())),
          "claims existing");
  const auto claim = (dir.path / "claims/one.json").string();
  require(bool(s.create_private(claim, "digest")),
          "exclusive admission publish");
  error(s.create_private(claim, "replace"), "pilot_io");
  require(m5::read(claim) == "digest", "one-shot bytes retained");
  struct stat st{};
  require(::lstat(claim.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600,
          "0600 claim");
  const auto terminal = (dir.path / "terminal.json").string();
  require(bool(s.publish_terminal(terminal, "terminal")),
          "terminal file-only sync");
  fs::create_symlink(claim, dir.path / "link");
  error(s.create_private((dir.path / "link").string(), "bad"), "pilot_io");
  require(::mkfifo((dir.path / "fifo").c_str(), 0600) == 0, "mkfifo");
  error(s.create_private((dir.path / "fifo").string(), "bad"), "pilot_io");
  const std::string nul = dir.path.string() + std::string("/evil\0suffix", 12);
  error(s.create_private(nul, "bad"), "pilot_io");
  require(!fs::exists(dir.path / "evil"), "NUL cannot truncate path");
}
void admission_tests(const fs::path& root) {
  const auto fixture = root / "cpp/protocol/tests/fixtures/m2g1";
  for (int blocked : {0, 1, 2}) {
    m5::Temp dir;
    const auto run = dir.path / "run";
    const auto profile = dir.path / "profile";
    require(bool(r::filesystem::mkdir_private(run)) &&
                bool(r::filesystem::mkdir_private(profile)),
            "admission dirs");
    if (blocked != 0)
      require(
          bool(r::filesystem::create_private(
              run / (blocked == 1 ? "manifest.json" : "checked-run-audit.json"),
              "canary", true)),
          "occupied publication");
    r::AdmissionInputs input{
        m5::read(fixture /
                 "assessment-request.direct-no-evidence.synthetic.v4.json"),
        m5::read(fixture / "run-response.direct-no-evidence.synthetic.v4.json"),
        m5::read(fixture /
                 "profile-local.direct-no-evidence.synthetic.v3.json"),
        m5::read(fixture /
                 "configuration.direct-no-evidence.synthetic.v1.json"),
        std::string(64, 'c'),
        std::string(64, 'e'),
        run.string(),
        profile.string(),
        1};
    const auto binding =
        r::execution::ProductiveProfileBindingV3::parse(input.local_profile);
    require(bool(binding), "admission binding");
    const r::HostIdentity host{binding->native.build_identity, "0.8.0"};
    const r::HostClock clock{1800000000};
    r::PosixAdmissionStorage storage;
    auto admitted = r::admit_in_process(input, host, clock, storage);
    require(bool(admitted) == (blocked == 0), "OS admission result");
    const auto claim =
        profile / "training-claims" / (std::string(32, 'a') + ".json");
    require(fs::exists(claim),
            "one-shot claim survives every publication failure");
    error(r::admit_in_process(input, host, clock, storage),
          "run_already_claimed_or_claim_io");
    if (blocked == 1)
      require(m5::read(run / "manifest.json") == "canary",
              "occupied manifest retained");
    if (blocked == 2)
      require(m5::read(run / "checked-run-audit.json") == "canary",
              "occupied audit retained");
    if (admitted) {
      require(m5::read(run / "manifest.json") == admitted->manifest &&
                  m5::read(run / "checked-run-audit.json") == admitted->audit,
              "owned admission bytes");
    }
  }
  m5::Temp dir;
  auto session =
      r::Session::checked(1, 1, r::Strategy::Baseline,
                          {std::string(64, 'a'), "test", "abi3-py311"}, 0);
  require(bool(session), "terminal session");
  auto record = session->finalize(false, "backend_exception", {});
  require(bool(record), "terminal finalize");
  auto bytes = r::execution::serialize_value(
      std::get<r::execution::TrainingRecord>(*record));
  require(bool(bytes), "terminal encode");
  r::PosixAdmissionStorage storage;
  const auto path = (dir.path / "record.json").string();
  error(r::write_record(*session, path, "{}", storage),
        "native_record_failed_unknown_partial");
  require(!fs::exists(path), "unowned terminal refused before OS effects");
  require(bool(r::write_record(*session, path, *bytes, storage)),
          "owned terminal publish");
  error(r::write_record(*session, path, *bytes, storage),
        "native_record_failed_unknown_partial");
  require(m5::read(path) == *bytes, "terminal exclusive bytes");
}
void publication_faults(const std::string& registration) {
  for (bool async : {false, true}) {
    for (auto stage :
         {Fault::Stage::Before, Fault::Stage::Written, Fault::Stage::Synced,
          Fault::Stage::Cleanup, Fault::Stage::DirSync, Fault::Stage::Both,
          Fault::Stage::Occupied}) {
      m5::Temp dir;
      auto io = std::make_shared<Fault>(stage);
      auto o = open(dir, registration, io);
      r::Result<bool> result;
      if (async) {
        auto ticket = o.begin_append(m5::event(1));
        require(bool(ticket), "begin fault");
        m5::wait(*ticket);
        auto done = o.finish_append(*ticket);
        if (done) {
          if (!done->has_value())
            throw std::runtime_error("completed fault outcome");
          result = r::Result<bool>(done->value());
        } else
          result = std::unexpected(done.error());
        require(o.finish_append(*ticket) == done, "idempotent error result");
      } else
        result = o.append(m5::event(1));
      require(!result, "fault refuses");
      const bool published = stage == Fault::Stage::Cleanup ||
                             stage == Fault::Stage::DirSync ||
                             stage == Fault::Stage::Both;
      require(*o.next_seq() == (published ? 2 : 1),
              "publication cursor stage=" +
                  std::to_string(static_cast<unsigned>(stage)) +
                  " async=" + std::to_string(async) +
                  " next=" + std::to_string(*o.next_seq()) +
                  " error=" + std::string(result.error().code));
      const auto h = health(o);
      require(h.append_failed == (published ? 0 : 1) &&
                  h.durability_uncertain == (published ? 1 : 0),
              "fault health accounting");
      if (published) {
        require(io->synced && fs::exists(m5::sealed(dir)),
                "sync even after cleanup error");
        require(result.error().code == ((stage == Fault::Stage::DirSync)
                                            ? "sync_fault"
                                            : "cleanup_fault"),
                "first error");
      } else {
        require(!fs::exists(m5::spool(dir) / ".seg-1.pending"),
                "failure pending cleanup");
        if (stage == Fault::Stage::Occupied)
          require(m5::read(m5::sealed(dir)) == "canary",
                  "occupied sealed slot preserved");
      }
    }
  }
}
void quota_tests(const std::string& registration) {
  m5::Temp dir;
  auto o = open(dir, registration);
  auto first = o.append(m5::event(1));
  require(first && *first, "first interval");
  const auto filler = m5::spool(dir) / "seg-fill.jsonl";
  {
    std::ofstream f(filler);
  }
  fs::resize_file(filler, (64ULL << 20) * 3 / 4);
  require(o.append(m5::event(2)) == r::Result<bool>(false),
          "refresh yields reserve");
  require(o.drops()->at("process_interval") == 1, "pending drops");
  require(o.append(m5::event(2, "outbox_drops",
                             R"({"counts":{"process_interval":1}})")) ==
              r::Result<bool>(false),
          "summary yields reserve");
  require(o.drops()->size() == 1, "summary does not drop itself");
  const auto closed = m5::event(
      2, "process_interval",
      R"({"start_utc_ns":1,"start_mono_ns":2,"end_utc_ns":9,"end_mono_ns":9})");
  require(o.append(closed) == r::Result<bool>(true),
          "terminal close spends reserve");
  fs::remove(filler);
  require(o.append(m5::event(3, "outbox_drops",
                             R"({"counts":{"process_interval":1}})")) ==
              r::Result<bool>(true),
          "summary after recovery");
  require(o.drops()->empty() && health(o).dropped.size() == 1,
          "pending drains; total persists");
  // Quarantine reason/collision entries are charged; no following symlinks.
  require(bool(r::filesystem::mkdir_private(dir.path / "quarantine")),
          "quarantine");
  const auto q = dir.path / "quarantine" /
                 (std::string(m5::emitter) + "-seg-rejected.reason");
  {
    std::ofstream f(q);
  }
  fs::resize_file(q, 64ULL << 20);
  require(o.append(m5::event(4)) == r::Result<bool>(false),
          "quarantine charged");
  fs::remove(q);
  fs::create_symlink(m5::sealed(dir), q);
  error(o.append(m5::event(4)), "outbox_dir_invalid");
  fs::remove(q);
  require(::mkfifo((m5::spool(dir) / "seg-fifo.jsonl").c_str(), 0600) == 0,
          "segment fifo");
  error(o.append(m5::event(4)), "outbox_dir_invalid");
}
void asynchronous_tests(const std::string& registration) {
  m5::Temp dir;
  auto io = std::make_shared<Gate>();
  auto entered = io->entered.get_future();
  auto o = open(dir, registration, io);
  auto ticket = o.begin_append(m5::event(1));
  require(bool(ticket), "begin gated");
  require(
      entered.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
      "helper entered");
  require(
      o.finish_append(*ticket) == r::Result<std::optional<bool>>(std::nullopt),
      "pending completion");
  error(o.append(m5::event(1)), "append_in_flight");
  error(o.begin_append(m5::event(1)), "append_in_flight");
  require(*o.next_seq() == 1 && health(o).append_failed == 2, "getter no reap");
  auto duplicate = o.pending_ticket();
  require(duplicate && *duplicate, "pending ticket");
  const auto pid = ::fork();
  require(pid >= 0, "fork");
  if (pid == 0) {
    ::alarm(5);
    bool ok = !o.next_seq() && !o.health() && !o.pending_ticket() &&
              !o.begin_append("{}") && !o.append("{}") &&
              !o.finish_append(*ticket) && !ticket->fileno() && !ticket->seq();
    // Exercise destruction while the inherited helper is blocked.
    {
      auto child_owned = std::move(o);
    }
    ::_exit(ok ? 0 : 1);
  }
  int status{};
  require(::waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
              WEXITSTATUS(status) == 0,
          "fork ownership before locks/FDs");
  io->release.set_value();
  m5::wait(*ticket);
  require(*o.next_seq() == 1, "getters don't reap ready job");
  auto done = o.finish_append(*ticket);
  require(done && *done == true, "completed");
  require(o.finish_append(*ticket) == done, "repeat finish no write");
  if (!duplicate || !duplicate->has_value())
    throw std::runtime_error("pending clone");
  const auto saved = m5::read(m5::sealed(dir));
  require(o.finish_append(duplicate->value()) == done &&
              m5::read(m5::sealed(dir)) == saved,
          "duplicate same generation");
  m5::Temp foreign_dir;
  auto foreign = open(foreign_dir, registration);
  error(foreign.finish_append(*ticket), "ticket_foreign");
  // New generation invalidates previous ticket even before its result is ready.
  auto second = o.begin_append(m5::event(2));
  require(bool(second), "second begin");
  m5::wait(*second);
  error(o.finish_append(*ticket), "ticket_stale");
  // Gate's second set_value throws, representing unknown filesystem outcome.
  error(o.finish_append(*second), "outcome_unknown");
  error(o.append(m5::event(2)), "outbox_wedged");
  require(health(o).durability_uncertain == 1, "unknown counted once");
  auto fd = second->fileno();
  require(fd && ::fcntl(*fd, F_GETFD) >= 0, "ticket retains borrowed fd");
}
void teardown_test(const std::string& registration) {
  m5::Temp dir;
  auto io = std::make_shared<Gate>();
  auto entered = io->entered.get_future();
  std::optional<r::AppendTicket> ticket;
  {
    auto o = open(dir, registration, io);
    auto started = o.begin_append(m5::event(1));
    require(bool(started), "teardown begin");
    ticket = std::move(*started);
    require(
        entered.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
        "teardown entered");
  }  // must return before releasing blocked I/O
  io->release.set_value();
  m5::wait(*ticket);
  require(fs::exists(m5::sealed(dir)),
          "detached job owns all publication data");
}
}  // namespace
int main(int argc, char** argv) {
  try {
    require(argc == 2, "repository root required");
    const auto registration = m5::read(fs::path(argv[1]) /
                                       "cpp/tests/fixtures/protocol/"
                                       "telemetry/registration.valid.json");
    sync_tests();
    filesystem_tests();
    admission_tests(argv[1]);
    publication_faults(registration);
    quota_tests(registration);
    asynchronous_tests(registration);
    teardown_test(registration);
    std::cout << "M5 real POSIX custody/publication/quota/fork/async/teardown "
                 "passed\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
