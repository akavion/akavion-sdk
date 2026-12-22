#pragma once
#include <map>
#include <span>
#include <tuple>
#include <vector>

#include "akavion/protocol/configuration.h"
#include "akavion/protocol/execution_readers.h"
#include "akavion/protocol/telemetry.h"
#include "akavion/runtime/runtime_session.h"

namespace akavion::runtime {
struct RequestInputs {
  std::string nonce, registration, strategy, profile;
  std::optional<std::string> report;
  std::string intent;
};
struct AdmissionInputs {
  std::string request, response, local_profile, candidate;
  std::string entrypoint_sha256, artifact_sha256, run_dir, profile_dir;
  std::uint64_t activation_start_uptime_us{};
};
// Synchronous effect boundary, NOT a passing pure substitute for filesystem
// custody. A production implementation must reproduce pilot.rs: absolute
// nonsymlink private directory checks; mkdir(0700)+parent fsync; exclusive
// create(0600), write-all, file sync_all and parent sync_all (Apple drive
// barriers). Terminal records sync only the file. PosixAdmissionStorage is
// the production adapter. Never roll back a consumed claim after later failure.
// Callbacks receive ephemeral views. They may throw; no session is returned
// after any failure. Once side effects start, partial publication is possible.
// The core normalizes private_dir refusal to run_dir_not_private, create
// refusal to pilot_io (claim creation has its own fixed code), and mkdir
// refusal to run_dir_not_private or pilot_io. Adapter diagnostic views require
// static storage.
class AdmissionStorage {
 public:
  virtual ~AdmissionStorage() = default;
  virtual Result<void> private_dir(std::string_view path) = 0;
  virtual Result<void> mkdir_private(std::string_view path) = 0;
  virtual Result<void> create_private(std::string_view path,
                                      std::string_view bytes) = 0;
  // Terminal records sync only the file in R. Existing test stores retain
  // their explicit behavior through this backward-compatible default.
  virtual Result<void> publish_terminal(std::string_view path,
                                        std::string_view bytes) {
    return create_private(path, bytes);
  }
};
struct Admission {
  Session session;
  std::string manifest, audit;
};
[[nodiscard]] Result<std::string> pilot_request(const RequestInputs&,
                                                const HostClock&);
[[nodiscard]] Result<void> check_profile(std::string_view local,
                                         std::string_view candidate,
                                         const HostIdentity&);
[[nodiscard]] Result<Admission> admit_in_process(const AdmissionInputs&,
                                                 const HostIdentity&,
                                                 const HostClock&,
                                                 AdmissionStorage&);
// Historical native API, no filesystem publication in the Rust entry either.
[[nodiscard]] Result<Session> admit(
    std::string_view manifest, std::string_view expected_manifest_sha256,
    std::string_view request, std::string_view response,
    std::string_view profile, std::string_view candidate, const HostIdentity&);
[[nodiscard]] Result<Session> live_session(std::string_view profile,
                                           std::string_view contract,
                                           std::string_view public_profile,
                                           std::string_view candidate,
                                           std::string_view strategy,
                                           const HostIdentity&);
[[nodiscard]] Result<Session> pilot_live_session(
    std::string_view local, std::string_view candidate,
    std::string_view contract, std::string_view strategy,
    std::string_view entrypoint_sha256, std::string_view artifact_sha256,
    const HostIdentity&);
[[nodiscard]] Result<std::string> check_live_arm(
    std::string_view raw, std::string_view worker_id, std::string_view trial_id,
    std::string_view native, std::string_view profile, std::string_view report);
[[nodiscard]] Result<void> write_record(const Session&, std::string_view path,
                                        std::string_view record,
                                        AdmissionStorage&);

class Counters {
 public:
  void observe(std::uint64_t step, std::optional<std::uint64_t> tokens = {},
               std::optional<std::uint64_t> samples = {}) noexcept;
  [[nodiscard]] Result<void> phase(std::string_view phase, std::uint64_t at_ns);
  [[nodiscard]] std::map<std::string, std::uint64_t> take_phase_ns(
      std::uint64_t at_ns);
  [[nodiscard]] std::tuple<std::uint64_t, std::optional<std::uint64_t>,
                           std::optional<std::uint64_t>>
  snapshot() const noexcept;

 private:
  void account_phase(std::uint64_t at_ns);
  std::uint64_t completed_{};
  std::optional<std::uint64_t> tokens_, samples_;
  std::optional<std::pair<protocol::telemetry::Phase, std::uint64_t>> phase_;
  std::map<protocol::telemetry::Phase, std::uint64_t> phase_ns_;
};
[[nodiscard]] Result<std::string> gpu_key(std::span<const std::uint8_t> secret,
                                          std::string_view device_uuid);
[[nodiscard]] Result<std::uint64_t> interval_union(
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans);
}  // namespace akavion::runtime
