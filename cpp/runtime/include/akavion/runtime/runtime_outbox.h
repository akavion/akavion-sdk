#pragma once
#include <filesystem>
#include <map>
#include <memory>
#include <optional>

#include "akavion/protocol/telemetry.h"
#include "akavion/runtime/runtime_control.h"

namespace akavion::runtime {
// Owned by the writer job. Override only for deterministic fault tests; an
// override must own everything it uses after the caller/outbox is destroyed.
class OutboxIo {
 public:
  virtual ~OutboxIo() = default;
  virtual Result<void> prepare(const std::filesystem::path&, std::string_view);
  virtual Result<void> cleanup(const std::filesystem::path&);
  virtual Result<void> sync_published(const std::filesystem::path&);
};
class AppendTicket {
 public:
  // Borrowed FD: do not close it; valid while this ticket (or its copy) lives.
  [[nodiscard]] Result<int> fileno() const;
  [[nodiscard]] Result<std::uint64_t> seq() const;

 private:
  struct Data;
  explicit AppendTicket(std::shared_ptr<Data>);
  std::shared_ptr<Data> data_;
  friend class Outbox;
};
// One exclusive caller at a time, as with the Rust/PyO3 mutable receiver.
// At most one outstanding job per writer. No network or implicit exporter.
// Destruction never joins a potentially wedged filesystem job.
class Outbox {
 public:
  [[nodiscard]] static Result<Outbox> open(
      const std::filesystem::path& run_dir, std::string_view run_id,
      std::string_view registration,
      std::shared_ptr<OutboxIo> io = std::make_shared<OutboxIo>());
  ~Outbox();
  Outbox(Outbox&&) noexcept;
  Outbox& operator=(Outbox&&) noexcept;
  Outbox(const Outbox&) = delete;
  Outbox& operator=(const Outbox&) = delete;
  [[nodiscard]] Result<bool> allows_kind(std::string_view) const;
  [[nodiscard]] Result<std::uint64_t> next_seq() const;
  [[nodiscard]] Result<bool> append(std::string_view);
  [[nodiscard]] Result<AppendTicket> begin_append(std::string_view);
  [[nodiscard]] Result<std::optional<bool>> finish_append(const AppendTicket&);
  [[nodiscard]] Result<std::optional<AppendTicket>> pending_ticket();
  [[nodiscard]] Result<std::map<std::string, std::uint64_t>> drops() const;
  [[nodiscard]] Result<std::string> health() const;

 private:
  struct Impl;
  explicit Outbox(std::unique_ptr<Impl>);
  [[nodiscard]] Result<void> owner() const;
  void dispose() noexcept;
  std::unique_ptr<Impl> impl_;
};
}  // namespace akavion::runtime
