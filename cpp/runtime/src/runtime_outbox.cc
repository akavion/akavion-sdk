#include "akavion/runtime/runtime_outbox.h"

#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

#include "akavion/runtime/runtime_filesystem.h"

namespace akavion::runtime {
namespace t = protocol::telemetry;
namespace fs = std::filesystem;
namespace {
constexpr std::uint64_t kMaxBytes = 64ULL << 20;
constexpr std::size_t kMaxSegments = 16384;
std::uint64_t sat(std::uint64_t a, std::uint64_t b = 1) {
  return b > UINT64_MAX - a ? UINT64_MAX : a + b;
}
Result<void> check_owner(pid_t pid) {
  if (::getpid() != pid) return fail("outbox_forked");
  return {};
}
struct Descriptor {
  explicit Descriptor(int value) : fd(value) {}
  ~Descriptor() {
    if (fd >= 0) ::close(fd);
  }
  Descriptor(const Descriptor&) = delete;
  Descriptor& operator=(const Descriptor&) = delete;
  int fd;
};
// Rust refuses non-UTF8 directory names, including nonmatching entries.
bool utf8(std::string_view s) {
  std::size_t i = 0;
  while (i < s.size()) {
    const auto lead = static_cast<unsigned char>(s[i++]);
    if (lead < 128) continue;
    unsigned n = 0;
    std::uint32_t code = 0;
    std::uint32_t minimum = 0;
    if (lead >= 0xc2 && lead <= 0xdf) {
      n = 1;
      code = lead & 31U;
      minimum = 0x80;
    } else if (lead >= 0xe0 && lead <= 0xef) {
      n = 2;
      code = lead & 15U;
      minimum = 0x800;
    } else if (lead >= 0xf0 && lead <= 0xf4) {
      n = 3;
      code = lead & 7U;
      minimum = 0x10000;
    } else
      return false;
    while (n-- != 0) {
      if (i == s.size()) return false;
      const auto c = static_cast<unsigned char>(s[i++]);
      if ((c & 0xc0U) != 0x80U) return false;
      code = (code << 6U) | (c & 63U);
    }
    if (code < minimum || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff))
      return false;
  }
  return true;
}
struct DirectoryCloser {
  void operator()(DIR* p) const {
    if (p) ::closedir(p);
  }
};
Result<std::pair<std::uint64_t, std::size_t>> usage(
    const fs::path& path, std::optional<std::string_view> prefix) {
  std::unique_ptr<DIR, DirectoryCloser> dir(::opendir(path.c_str()));
  if (!dir) return fail("pilot_io");
  std::uint64_t used = 0;
  std::size_t count = 0;
  for (;;) {
    errno = 0;
    const auto* entry = ::readdir(dir.get());
    if (!entry) {
      if (errno != 0) return fail("pilot_io");
      break;
    }
    const std::string_view name(entry->d_name);
    if (!utf8(name)) return fail("outbox_dir_invalid");
    const bool selected =
        prefix ? name.starts_with(*prefix)
               : name.starts_with("seg-") && name.ends_with(".jsonl");
    if (!selected) continue;
    struct stat st{};
    if (::lstat((path / name).c_str(), &st) != 0) {
      if (errno == ENOENT) continue;
      return fail("pilot_io");
    }
    if (!S_ISREG(st.st_mode)) return fail("outbox_dir_invalid");
    used = sat(used, static_cast<std::uint64_t>(st.st_size));
    ++count;
    if (used >= kMaxBytes || count >= kMaxSegments) break;
  }
  return std::pair(used, count);
}
struct Outcome {
  enum class Kind : std::uint8_t { Dropped, Failed, Published, Unknown } kind;
  std::optional<Failure> error;
};
struct Job {
  std::uint64_t seq;
  std::string bytes;
  fs::path path, quarantine;
  std::string emitter;
  bool low_priority;
  std::shared_ptr<OutboxIo> io;
  Outcome run() const {
    auto occupied = usage(path, std::nullopt);
    if (!occupied) return {Outcome::Kind::Failed, occupied.error()};
    std::pair<std::uint64_t, std::size_t> quarantined{};
    struct stat st{};
    const auto qstatus = ::lstat(quarantine.c_str(), &st);
    if (!(qstatus != 0 && errno == ENOENT)) {
      auto checked = filesystem::private_dir(quarantine);
      if (!checked) return {Outcome::Kind::Failed, checked.error()};
      const auto prefix = emitter + "-seg-";
      auto q = usage(quarantine, prefix);
      if (!q) return {Outcome::Kind::Failed, q.error()};
      quarantined = *q;
    }
    const auto byte_cap = low_priority ? kMaxBytes * 3 / 4 : kMaxBytes;
    const auto count_cap = low_priority ? kMaxSegments * 3 / 4 : kMaxSegments;
    if (sat(sat(occupied->first, quarantined.first), bytes.size()) > byte_cap ||
        sat(occupied->second, quarantined.second) >= count_cap)
      return {Outcome::Kind::Dropped, std::nullopt};
    const auto pending = path / (".seg-" + std::to_string(seq) + ".pending");
    std::ostringstream name;
    name << "seg-" << std::setw(20) << std::setfill('0') << seq << ".jsonl";
    const auto target = path / name.str();
    auto prepared = io->prepare(pending, bytes);
    if (!prepared) {
      (void)::unlink(pending.c_str());
      return {Outcome::Kind::Failed, prepared.error()};
    }
    if (::link(pending.c_str(), target.c_str()) != 0) {
      (void)::unlink(pending.c_str());
      return {Outcome::Kind::Failed, Failure{"pilot_io"}};
    }
    const auto cleaned = io->cleanup(pending);
    const auto synced = io->sync_published(path);  // even after cleanup failure
    return {Outcome::Kind::Published, !cleaned  ? std::optional(cleaned.error())
                                      : !synced ? std::optional(synced.error())
                                                : std::nullopt};
  }
};
struct Plan {
  t::RunEvent event;
  std::uint64_t next;
  t::Kind kind;
  std::optional<std::pair<std::pair<std::uint64_t, std::uint64_t>, bool>>
      interval;
};
// One producer and one exclusive consumer. Outcome is written before release
// and read only after acquire; no mutex can be inherited locked across fork.
struct Completion {
  std::atomic<bool> ready{false};
  Outcome outcome{Outcome::Kind::Unknown, std::nullopt};
};
struct Pending {
  std::uint64_t generation;
  Plan plan;
  std::shared_ptr<Completion> completion;
  std::shared_ptr<Descriptor> wait;
};
}  // namespace
struct AppendTicket::Data {
  pid_t owner_pid;
  std::uint64_t instance, generation, seq;
  std::shared_ptr<Descriptor> wait;
};
AppendTicket::AppendTicket(std::shared_ptr<Data> data)
    : data_(std::move(data)) {}
Result<int> AppendTicket::fileno() const {
  if (!data_) return fail("ticket_stale");
  auto checked = check_owner(data_->owner_pid);
  if (!checked) return std::unexpected(checked.error());
  return data_->wait->fd;
}
Result<std::uint64_t> AppendTicket::seq() const {
  if (!data_) return fail("ticket_stale");
  auto checked = check_owner(data_->owner_pid);
  if (!checked) return std::unexpected(checked.error());
  return data_->seq;
}
struct Outbox::Impl {
  pid_t pid;
  std::uint64_t instance, generation{};
  t::Registration registration;
  protocol::UuidV4 run_id;
  fs::path path, quarantine;
  std::shared_ptr<OutboxIo> io;
  std::uint64_t next{1};
  std::optional<t::RunEvent> previous;
  std::optional<std::pair<std::uint64_t, std::uint64_t>> open_interval;
  std::map<t::Kind, std::uint64_t> dropped, dropped_total;
  std::uint64_t append_failed{}, durability_uncertain{};
  std::unique_ptr<Pending> pending;
  std::optional<std::pair<std::uint64_t, std::uint64_t>> wedged;
  struct Last {
    std::uint64_t generation, seq;
    Result<bool> result;
  };
  std::optional<Last> last;
  Impl(std::uint64_t id, t::Registration reg, protocol::UuidV4 run, fs::path p,
       fs::path q, std::shared_ptr<OutboxIo> effects)
      : pid(::getpid()),
        instance(id),
        registration(std::move(reg)),
        run_id(run),
        path(std::move(p)),
        quarantine(std::move(q)),
        io(std::move(effects)) {}
  void count_failed() { append_failed = sat(append_failed); }
  AppendTicket ticket() const {
    return AppendTicket(std::make_shared<AppendTicket::Data>(
        AppendTicket::Data{pid, instance, pending->generation,
                           pending->plan.event.seq, pending->wait}));
  }
  Result<std::pair<Plan, Job>> plan(std::string_view raw) {
    reap();
    if (pending) return fail("append_in_flight");
    if (wedged) return fail("outbox_wedged");
    auto event = t::RunEvent::parse(raw);
    if (!event) return fail("invalid_telemetry");
    auto valid = event->validate_for_upload(run_id, registration);
    if (!valid) return fail(t::label(valid.error()));
    if (event->emitter_id != registration.emitter_id || event->seq != next)
      return fail("monotonic_order");
    if (previous) {
      auto follows = event->validate_follows(*previous);
      if (!follows) return fail(t::label(follows.error()));
    }
    if (next == UINT64_MAX) return fail("outbox_full");
    const auto kind = t::kind(event->body);
    auto bytes = event->canonical_bytes();
    if (!bytes) return fail("invalid_telemetry");
    bytes->push_back('\n');
    std::optional<std::pair<std::pair<std::uint64_t, std::uint64_t>, bool>>
        interval;
    if (auto* body = std::get_if<t::ProcessInterval>(&event->body))
      interval = std::pair(std::pair(body->start_utc_ns, body->start_mono_ns),
                           !body->end_utc_ns);
    const bool low =
        kind == t::Kind::Progress || kind == t::Kind::Metrics ||
        kind == t::Kind::Heartbeat || kind == t::Kind::OutboxDrops ||
        (interval && interval->second && open_interval == interval->first);
    Job job{event->seq,
            std::move(*bytes),
            path,
            quarantine,
            std::string(event->emitter_id.as_str()),
            low,
            io};
    return std::pair(Plan{std::move(*event), next + 1, kind, interval},
                     std::move(job));
  }
  Result<bool> apply(Plan plan, Outcome outcome) {
    switch (outcome.kind) {
      case Outcome::Kind::Dropped:
        if (plan.kind != t::Kind::OutboxDrops) {
          dropped[plan.kind] = sat(dropped[plan.kind]);
          dropped_total[plan.kind] = sat(dropped_total[plan.kind]);
        }
        return false;
      case Outcome::Kind::Failed:
        count_failed();
        return std::unexpected(outcome.error.value_or(Failure{"pilot_io"}));
      case Outcome::Kind::Unknown:
        durability_uncertain = sat(durability_uncertain);
        return fail("outcome_unknown");
      case Outcome::Kind::Published:
        next = plan.next;
        if (plan.interval) {
          const auto& [start, open] = *plan.interval;
          if (open)
            open_interval = start;
          else if (open_interval == start)
            open_interval.reset();
        }
        if (const auto* summary =
                std::get_if<t::OutboxDrops>(&plan.event.body)) {
          for (const auto& [kind, count] : summary->counts) {
            auto it = dropped.find(kind);
            if (it == dropped.end()) continue;
            if (count >= it->second)
              dropped.erase(it);
            else
              it->second -= count;
          }
        }
        previous = std::move(plan.event);
        if (outcome.error) {
          durability_uncertain = sat(durability_uncertain);
          return std::unexpected(*outcome.error);
        }
        return true;
    }
    return fail("outcome_unknown");
  }
  void reap() {
    if (!pending || !pending->completion->ready.load(std::memory_order_acquire))
      return;
    auto completed = std::move(pending);
    const auto outcome = completed->completion->outcome;
    const auto seq = completed->plan.event.seq;
    const auto generation_value = completed->generation;
    auto report = apply(std::move(completed->plan), outcome);
    if (outcome.kind == Outcome::Kind::Unknown)
      wedged = std::pair(generation_value, seq);
    else
      last = Last{generation_value, seq, report};
  }
};
Result<void> OutboxIo::prepare(const fs::path& path, std::string_view bytes) {
  return filesystem::create_private(path, bytes, true);
}
Result<void> OutboxIo::cleanup(const fs::path& path) {
  if (::unlink(path.c_str()) != 0) return fail("pilot_io");
  return {};
}
Result<void> OutboxIo::sync_published(const fs::path& path) {
  return filesystem::sync_dir(path);
}
Outbox::Outbox(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
void Outbox::dispose() noexcept {
  if (impl_ && ::getpid() != impl_->pid) {
    // Match R's fork-child pending leak; never touch inherited helper state.
    [[maybe_unused]] auto* abandoned = impl_.release();
  } else
    impl_.reset();
}
Outbox::~Outbox() { dispose(); }
Outbox::Outbox(Outbox&&) noexcept = default;
Outbox& Outbox::operator=(Outbox&& other) noexcept {
  if (this != &other) {
    dispose();
    impl_ = std::move(other.impl_);
  }
  return *this;
}
Result<void> Outbox::owner() const {
  if (!impl_) return fail("outbox_unavailable");
  return check_owner(impl_->pid);
}
// Follows the existing R/Python constructor argument order.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
Result<Outbox> Outbox::open(const fs::path& run_dir, std::string_view run,
                            std::string_view raw,
                            std::shared_ptr<OutboxIo> io) {
  auto registration = t::Registration::parse(raw);
  if (!registration) return fail("invalid_registration");
  auto run_id = protocol::UuidV4::parse(run);
  if (!run_id) return fail("invalid_run_id");
  static std::atomic<std::uint64_t> next_instance{1};
  auto instance = next_instance.load(std::memory_order_relaxed);
  do {
    if (instance == UINT64_MAX) return fail("outbox_full");
  } while (!next_instance.compare_exchange_weak(instance, instance + 1,
                                                std::memory_order_relaxed));
  if (!io) return fail("pilot_io");
  auto checked = filesystem::private_dir(run_dir);
  if (!checked) return std::unexpected(checked.error());
  const auto base = run_dir / "outbox";
  auto made = filesystem::mkdir_private(base);
  if (!made) return std::unexpected(made.error());
  auto path = base / registration->emitter_id.as_str();
  made = filesystem::new_private(path);
  if (!made) return std::unexpected(made.error());
  auto synced = filesystem::sync_dir(base);
  if (!synced) return std::unexpected(synced.error());
  return Outbox(std::make_unique<Impl>(instance, std::move(*registration),
                                       *run_id, std::move(path),
                                       run_dir / "quarantine", std::move(io)));
}
Result<std::uint64_t> Outbox::next_seq() const {
  auto checked = owner();
  if (!checked) return std::unexpected(checked.error());
  return impl_->next;
}
Result<bool> Outbox::allows_kind(std::string_view name) const {
  auto checked = owner();
  if (!checked) return std::unexpected(checked.error());
  // Decode the closed enum through its existing public serializer API.
  std::optional<t::Kind> kind;
  for (unsigned i = 0; i <= static_cast<unsigned>(t::Kind::OutboxDrops); ++i)
    if (t::label(static_cast<t::Kind>(i)) == name)
      kind = static_cast<t::Kind>(i);
  if (!kind) return fail("invalid_telemetry");
  const t::Consent consent{t::ConsentVersion::V1,
                           impl_->registration.consent_categories};
  return consent.allows_kind(*kind);
}
Result<bool> Outbox::append(std::string_view raw) {
  auto checked = owner();
  if (!checked) return std::unexpected(checked.error());
  auto planned = impl_->plan(raw);
  if (!planned) {
    impl_->count_failed();
    return std::unexpected(planned.error());
  }
  const auto outcome = planned->second.run();
  return impl_->apply(std::move(planned->first), outcome);
}
Result<AppendTicket> Outbox::begin_append(std::string_view raw) {
  auto checked = owner();
  if (!checked) return std::unexpected(checked.error());
  auto start = [&]() -> Result<AppendTicket> {
    auto planned = impl_->plan(raw);
    if (!planned) return std::unexpected(planned.error());
    if (impl_->generation == UINT64_MAX) return fail("outbox_full");
    auto wait = std::make_shared<Descriptor>(-1);
    auto peer = std::make_shared<Descriptor>(-1);
    int fds[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0)
      return fail("pilot_io");
    wait->fd = fds[0];
    peer->fd = fds[1];
    if (::fcntl(wait->fd, F_SETFD, FD_CLOEXEC) != 0 ||
        ::fcntl(peer->fd, F_SETFD, FD_CLOEXEC) != 0)
      return fail("pilot_io");
    auto completion = std::make_shared<Completion>();
    auto pending = std::make_unique<Pending>(Pending{
        impl_->generation + 1, std::move(planned->first), completion, wait});
    auto data = std::make_shared<AppendTicket::Data>(
        AppendTicket::Data{impl_->pid, impl_->instance, pending->generation,
                           pending->plan.event.seq, wait});
    struct Worker {
      Job job;
      std::shared_ptr<Completion> completion;
      std::shared_ptr<Descriptor> peer;
      static void* run(void* raw) noexcept {
        // Ownership is transferred exactly once by successful pthread_create.
        std::unique_ptr<Worker> worker(static_cast<Worker*>(raw));
        Outcome outcome{Outcome::Kind::Unknown, std::nullopt};
        try {
          outcome = worker->job.run();
        } catch (...) {
          outcome = Outcome{Outcome::Kind::Unknown, std::nullopt};
        }
        worker->completion->outcome = outcome;
        worker->completion->ready.store(true, std::memory_order_release);
        // Closing the owned peer signals EOF; never write (SIGPIPE).
        return nullptr;
      }
    };
    struct Attributes {
      pthread_attr_t value{};
      bool initialized{};
      ~Attributes() {
        if (initialized) ::pthread_attr_destroy(&value);
      }
    } attributes;
    if (::pthread_attr_init(&attributes.value) != 0) return fail("pilot_io");
    attributes.initialized = true;
    if (::pthread_attr_setdetachstate(&attributes.value,
                                      PTHREAD_CREATE_DETACHED) != 0)
      return fail("pilot_io");
    auto worker = std::make_unique<Worker>(
        Worker{std::move(planned->second), completion, std::move(peer)});
    pthread_t thread{};
    if (::pthread_create(&thread, &attributes.value, &Worker::run,
                         worker.get()) != 0)
      return fail("pilot_io");
    // No throwing operation between thread creation and releasing ownership.
    [[maybe_unused]] auto* transferred = worker.release();
    impl_->generation = pending->generation;
    impl_->last.reset();
    impl_->pending = std::move(pending);
    return AppendTicket(std::move(data));
  };
  auto result = start();
  if (!result) impl_->count_failed();
  return result;
}
Result<std::optional<bool>> Outbox::finish_append(const AppendTicket& ticket) {
  auto checked = owner();
  if (!checked) return std::unexpected(checked.error());
  if (!ticket.data_ || ticket.data_->owner_pid != impl_->pid ||
      ticket.data_->instance != impl_->instance)
    return fail("ticket_foreign");
  if (ticket.data_->generation != impl_->generation)
    return fail("ticket_stale");
  impl_->reap();
  const auto key = std::pair(ticket.data_->generation, ticket.data_->seq);
  if (impl_->pending && std::pair(impl_->pending->generation,
                                  impl_->pending->plan.event.seq) == key)
    return std::optional<bool>{};
  if (impl_->wedged == key) return fail("outcome_unknown");
  if (impl_->last &&
      std::pair(impl_->last->generation, impl_->last->seq) == key) {
    if (!impl_->last->result)
      return std::unexpected(impl_->last->result.error());
    return std::optional(*impl_->last->result);
  }
  return fail("ticket_stale");
}
Result<std::optional<AppendTicket>> Outbox::pending_ticket() {
  auto checked = owner();
  if (!checked) return std::unexpected(checked.error());
  impl_->reap();
  if (impl_->pending) return std::optional(impl_->ticket());
  return std::optional<AppendTicket>{};
}
Result<std::map<std::string, std::uint64_t>> Outbox::drops() const {
  auto checked = owner();
  if (!checked) return std::unexpected(checked.error());
  std::map<std::string, std::uint64_t> result;
  for (auto [kind, count] : impl_->dropped)
    result.emplace(t::label(kind), count);
  return result;
}
Result<std::string> Outbox::health() const {
  auto checked = owner();
  if (!checked) return std::unexpected(checked.error());
  std::map<t::Kind, t::NonZeroCount> dropped;
  for (auto [kind, count] : impl_->dropped_total)
    dropped.emplace(kind, *t::NonZeroCount::create(count));
  t::OutboxHealth h{t::OutboxHealthSchema::V1,
                    impl_->registration.emitter_id,
                    impl_->next - 1,
                    t::OutboxWriter::Open,
                    std::move(dropped),
                    impl_->append_failed,
                    impl_->durability_uncertain,
                    0};
  auto bytes = h.canonical_bytes();
  if (!bytes) return fail("invalid_telemetry");
  return std::move(*bytes);
}
}  // namespace akavion::runtime
