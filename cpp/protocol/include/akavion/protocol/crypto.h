#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>

namespace akavion::protocol::crypto {

using Digest = std::array<std::uint8_t, 32>;
enum class Error : std::uint8_t {
  LibraryFailure,
  AllocationFailure,
  InvalidState
};

// Exclusive streaming state. Updates borrow bytes only for the call. Moving
// transfers ownership; moved-from, finalized or failed states reject
// operations. No methods on the same instance may run concurrently. OpenSSL
// owns and cleans its internal buffers; caller input/key storage remains the
// caller's property.
class Sha256 {
 public:
  [[nodiscard]] static std::expected<Sha256, Error> create();
  Sha256(Sha256&&) noexcept;
  Sha256& operator=(Sha256&&) noexcept;
  ~Sha256();
  Sha256(const Sha256&) = delete;
  Sha256& operator=(const Sha256&) = delete;
  [[nodiscard]] std::expected<void, Error> update(
      std::span<const std::uint8_t> bytes);
  [[nodiscard]] std::expected<Digest, Error> finish();

 private:
  struct State;
  explicit Sha256(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

[[nodiscard]] std::expected<Digest, Error> sha256(
    std::span<const std::uint8_t> bytes);
// Key/message are borrowed for this call; neither is retained by the wrapper.
// OpenSSL frees its MAC context (and internal key material) before return.
// Keys larger than INT_MAX bytes fail closed with LibraryFailure before the
// provider can narrow their length. Message lengths retain size_t width.
[[nodiscard]] std::expected<Digest, Error> hmac_sha256(
    std::span<const std::uint8_t> key, std::span<const std::uint8_t> bytes);
[[nodiscard]] std::expected<std::string, Error> lower_hex(const Digest& digest);

}  // namespace akavion::protocol::crypto
