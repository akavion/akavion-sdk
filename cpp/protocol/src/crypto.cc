#include "akavion/protocol/crypto.h"

#include <openssl/core_names.h>
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <openssl/opensslv.h>
#include <openssl/params.h>
#include <openssl/provider.h>

#include <limits>
#include <new>
#include <utility>

static_assert(OPENSSL_VERSION_MAJOR == 3 && OPENSSL_VERSION_MINOR == 5 &&
                  OPENSSL_VERSION_PATCH == 9,
              "M2c2 requires approved OpenSSL 3.5.9 headers");

namespace akavion::protocol::crypto {
namespace {
template <typename T, auto Free>
struct Deleter {
  void operator()(T* ptr) const noexcept { (void)Free(ptr); }
};
template <typename T, auto Free>
using Owned = std::unique_ptr<T, Deleter<T, Free>>;

// Private context avoids process-global providers/properties. The approved
// package disables config autoload, DSOs, engines and external modules. Never
// load configuration or a provider name obtained from caller input.
struct Library {
  Owned<OSSL_LIB_CTX, OSSL_LIB_CTX_free> context{OSSL_LIB_CTX_new()};
  Owned<OSSL_PROVIDER, OSSL_PROVIDER_unload> provider{
      context ? OSSL_PROVIDER_load(context.get(), "default") : nullptr};
  [[nodiscard]] bool valid() const noexcept {
    return context && provider && OPENSSL_version_major() == 3 &&
           OPENSSL_version_minor() == 5 && OPENSSL_version_patch() == 9;
  }
};
constexpr auto failed = std::unexpected(Error::LibraryFailure);
}  // namespace

struct Sha256::State {
  Library library;
  Owned<EVP_MD, EVP_MD_free> algorithm{
      library.valid()
          ? EVP_MD_fetch(library.context.get(), "SHA256", "provider=default")
          : nullptr};
  Owned<EVP_MD_CTX, EVP_MD_CTX_free> context{EVP_MD_CTX_new()};
  bool active{};
};

Sha256::Sha256(std::unique_ptr<State> state) : state_(std::move(state)) {}
Sha256::Sha256(Sha256&&) noexcept = default;
Sha256& Sha256::operator=(Sha256&&) noexcept = default;
Sha256::~Sha256() = default;

std::expected<Sha256, Error> Sha256::create() {
  try {
    auto state = std::make_unique<State>();
    if (!state->library.valid() || !state->algorithm || !state->context ||
        EVP_MD_get_size(state->algorithm.get()) != 32 ||
        EVP_DigestInit_ex2(state->context.get(), state->algorithm.get(),
                           nullptr) != 1)
      return failed;
    state->active = true;
    return Sha256(std::move(state));
  } catch (const std::bad_alloc&) {
    return std::unexpected(Error::AllocationFailure);
  }
}

std::expected<void, Error> Sha256::update(std::span<const std::uint8_t> bytes) {
  if (!state_ || !state_->active) return std::unexpected(Error::InvalidState);
  // Avoid handing a null pointer to implementations even for empty spans.
  if (!bytes.empty() && EVP_DigestUpdate(state_->context.get(), bytes.data(),
                                         bytes.size()) != 1) {
    state_->active = false;
    return failed;
  }
  return {};
}

std::expected<Digest, Error> Sha256::finish() {
  if (!state_ || !state_->active) return std::unexpected(Error::InvalidState);
  state_->active = false;
  Digest result{};
  unsigned int size{};
  if (EVP_DigestFinal_ex(state_->context.get(), result.data(), &size) != 1 ||
      size != result.size())
    return failed;
  return result;
}

std::expected<Digest, Error> sha256(std::span<const std::uint8_t> bytes) {
  auto state = Sha256::create();
  if (!state) return std::unexpected(state.error());
  if (auto result = state->update(bytes); !result)
    return std::unexpected(result.error());
  return state->finish();
}

std::expected<Digest, Error> hmac_sha256(std::span<const std::uint8_t> key,
                                         std::span<const std::uint8_t> bytes) {
  // OpenSSL 3.5.9's provider narrows the key length to int in HMAC_Init_ex.
  if (key.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return failed;
  Library library;
  if (!library.valid()) return failed;
  Owned<EVP_MAC, EVP_MAC_free> algorithm{
      EVP_MAC_fetch(library.context.get(), "HMAC", "provider=default")};
  if (!algorithm) return failed;
  Owned<EVP_MAC_CTX, EVP_MAC_CTX_free> context{
      EVP_MAC_CTX_new(algorithm.get())};
  if (!context) return failed;
  char digest[] = "SHA256";
  char properties[] = "provider=default";
  const OSSL_PARAM parameters[]{
      OSSL_PARAM_construct_utf8_string(OSSL_MAC_PARAM_DIGEST, digest, 0),
      OSSL_PARAM_construct_utf8_string(OSSL_MAC_PARAM_PROPERTIES, properties,
                                       0),
      OSSL_PARAM_construct_end()};
  // A null key means reuse a prior key to EVP_MAC_init; an empty initial key
  // must instead be represented by a non-null pointer with length zero.
  constexpr std::uint8_t empty_key{};
  if (EVP_MAC_init(context.get(), key.empty() ? &empty_key : key.data(),
                   key.size(), parameters) != 1 ||
      EVP_MAC_CTX_get_mac_size(context.get()) != 32 ||
      (!bytes.empty() &&
       EVP_MAC_update(context.get(), bytes.data(), bytes.size()) != 1))
    return failed;
  Digest result{};
  std::size_t size{};
  if (EVP_MAC_final(context.get(), result.data(), &size, result.size()) != 1 ||
      size != result.size())
    return failed;
  return result;
}

std::expected<std::string, Error> lower_hex(const Digest& digest) {
  try {
    constexpr char digits[] = "0123456789abcdef";
    std::string result(64, '0');
    for (std::size_t index = 0; index < digest.size(); ++index) {
      result[index * 2] = digits[digest[index] >> 4];
      result[index * 2 + 1] = digits[digest[index] & 15];
    }
    return result;
  } catch (const std::bad_alloc&) {
    return std::unexpected(Error::AllocationFailure);
  }
}
}  // namespace akavion::protocol::crypto
