#include "akavion/protocol/legacy_response.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "akavion/protocol/crypto.h"
#include "m2c_fixture.h"
namespace {
using namespace akavion::protocol;
using namespace akavion::protocol::legacy;
std::span<const std::uint8_t> binary(std::string_view bytes) {
  return {reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()};
}
int failures{};
void require(bool condition, std::string_view name) {
  if (!condition) {
    std::cerr << "failed: " << name << '\n';
    ++failures;
  }
}
void crypto_checks() {
  for (
      const auto& [text, hex] :
      std::array<std::pair<std::string_view, std::string_view>, 3>{
          {{"",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
           {"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
           {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c"
            "1"}}}) {
    const auto digest = crypto::sha256(binary(text));
    require(digest && crypto::lower_hex(*digest) == hex,
            "standard SHA256 vector");
  }
  const std::string block(65536, 'a');
  auto state = crypto::Sha256::create();
  require(bool(state), "stream create");
  if (state) {
    require(bool(state->update(binary(block))), "64KiB streaming chunk");
    auto moved = std::move(*state);
    require(!state->update({}) && !state->finish(),
            "moved-from rejects operations");
    const auto result = moved.finish();
    require(result && crypto::lower_hex(*result) ==
                          "bf718b6f653bebc184e1479f1935b8da974d701b893afcf49e70"
                          "1f3e2f9f9c5a",
            "64KiB SHA vector");
    require(!moved.finish() && !moved.update({}),
            "finalized rejects operations");
    auto replacement = crypto::Sha256::create();
    require(bool(replacement), "move assignment destination create");
    if (replacement) {
      *replacement = std::move(moved);
      // This API expressly permits calls after move and must reject them.
      // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
      require(!replacement->finish() && !moved.finish(),
              "move assignment finalized state");
    }
  }
  const std::string key(20, '\x0b');
  const auto mac = crypto::hmac_sha256(binary(key), binary("Hi There"));
  require(mac && crypto::lower_hex(*mac) ==
                     "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2"
                     "e32cff7",
          "RFC4231 HMAC vector");
  const auto empty = crypto::hmac_sha256({}, {});
  require(empty && crypto::lower_hex(*empty) ==
                       "b613679a0814d9ec772f95d778c35fc5ff1697c493715653c6c7121"
                       "44292c5ad",
          "empty-key empty-message HMAC");
}
void response_checks() {
  static_assert(!std::is_default_constructible_v<CheckedResponse>);
  static_assert(!std::is_constructible_v<CheckedResponse, ResponseInputs>);
  const auto hash = request_hash(m2c_test::request);
  require(bool(hash), "request hash");
  if (!hash) return;
  ResponseInputs value;
  value.request_id = "0123456789abcdef0123456789abcdef";
  value.request_sha256 = *hash;
  value.issued_at = 1800000000;
  value.expires_at = 1800000120;
  const auto raw = serialize_value(value);
  require(bool(raw), "response writer");
  if (!raw) return;
  auto checked = check_response(m2c_test::request, *raw, 1800000000);
  require(checked && checked->value_bytes() == raw,
          "response binding and writer");
  if (checked) {
    auto moved = std::move(*checked);
    require(moved.fields().request_sha256 == *hash,
            "checked response owns moved fields");
  }
  const auto stale_request =
      check_response(m2c_test::request, "PRIVATE_SENTINEL", 1800000300);
  require(!stale_request && stale_request.error() == Error::StaleArtifact,
          "request-before-response precedence");
  value.request_sha256 = "wrong";
  value.expires_at = value.issued_at;
  auto mixed = serialize_value(value);
  if (mixed) {
    const auto result = check_response(m2c_test::request, *mixed, 1800000000);
    require(!result && result.error() == Error::BindingMismatch,
            "binding-before-time precedence");
  } else
    require(false, "untrusted response writer");
  value.request_sha256 = *hash;
  value.decision = ProposedTrial{Bundle::Baseline};
  mixed = serialize_value(value);
  if (mixed) {
    const auto result = check_response(m2c_test::request, *mixed, 1800000000);
    require(!result && result.error() == Error::StaleArtifact,
            "time-before-permission precedence");
  }
  value.expires_at = 1800000120;
  mixed = serialize_value(value);
  if (mixed) {
    const auto result = check_response(m2c_test::request, *mixed, 1800000000);
    require(!result && result.error() == Error::UnpermittedAdvice,
            "baseline trial refused");
  }
}
}  // namespace
int main() {
  try {
    crypto_checks();
    response_checks();
    return failures ? 1 : 0;
  } catch (...) {
    std::cerr << "m2c_test_failure\n";
    return 1;
  }
}
