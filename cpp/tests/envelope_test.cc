#include "akavion/probe/envelope.h"

#include <array>
#include <iostream>
#include <string>
#include <string_view>

int main() try {
  using akavion::probe::Envelope;
  using akavion::probe::kMaxEnvelopeBytes;
  int failures = 0;
  const auto check = [&failures](bool ok, std::string_view label) {
    if (!ok) {
      std::cerr << label << '\n';
      ++failures;
    }
  };
  std::string input = " \n{\"sequence\":42, \"schema\":1}\t";
  const auto decoded = Envelope::Decode(input);
  check(decoded.has_value(), "valid object refused");
  if (decoded) {
    check(decoded->sequence() == 42, "sequence differs");
    check(decoded->original_bytes() == input, "original bytes differ");
    // Deliberately exercise the owning value copy.
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
    const auto copy = *decoded;
    input.assign("mutated");
    check(copy.original_bytes() == decoded->original_bytes(),
          "copy lost bytes");
    check(decoded->original_bytes() != input,
          "envelope borrowed caller storage");
  }
  constexpr std::array invalid{
      "", " ", "null", "[]", "[1,2]", "{}", "{", "{\"schema\":1}",
      R"({"schema":1,"sequence":0,"unknown":0})",
      R"({"schema":1,"schema":1,"sequence":0})",
      R"({"schema":1,"sequence":0,"sequence":0})",
      R"({"schema":1,"sch\u0065ma":1,"sequence":0})",
      R"({"schema":1,"sequence":0,"sequenc\u0065":0})",
      // Known Glaze typed-key limitation: these valid JSON spellings refuse.
      R"({"sch\u0065ma":1,"sequence":0})", R"({"schema":1,"sequenc\u0065":0})",
      R"({"schema":2,"sequence":0})", R"({"schema":-1,"sequence":0})",
      R"({"schema":1,"sequence":-1})", R"({"schema":1,"sequence":true})",
      R"({"schema":1,"sequence":"1"})", R"({"schema":1,"sequence":1.5})",
      R"({"schema":1,"sequence":18446744073709551616})",
      R"({"schema":1,"sequence":0} trailing)",
      R"({"schema":1,"sequence":0}{"schema":1,"sequence":0})",
      R"({"schema":1,"sequence":0,})",
      R"({"schema":1,/*comment*/"sequence":0})",
      R"({"schema":1,"sequence":01})", R"({"schema":1,"sequence":null})"};
  for (const auto* value : invalid) {
    check(!Envelope::Decode(value), "invalid corpus member accepted");
  }
  // Observed Glaze integer-coercion gap: serde's typed unsigned fields reject
  // exponent tokens. This synthetic probe records Glaze's actual behavior.
  const auto exponent_schema =
      Envelope::Decode(R"({"schema":1e0,"sequence":0})");
  check(exponent_schema && exponent_schema->sequence() == 0,
        "Glaze schema exponent behavior changed");
  for (const auto* value :
       {R"({"schema":1,"sequence":1e2})", R"({"schema":1,"sequence":1E2})"}) {
    const auto exponent_sequence = Envelope::Decode(value);
    check(exponent_sequence && exponent_sequence->sequence() == 100,
          "Glaze sequence exponent behavior changed");
  }
  const std::string valid = R"({"schema":1,"sequence":0})";
  const auto padded =
      valid + std::string(kMaxEnvelopeBytes - valid.size(), ' ');
  check(Envelope::Decode(padded).has_value(), "exact byte cap refused");
  check(!Envelope::Decode(padded + " "), "over byte cap accepted");
  check(!Envelope::Decode(valid + std::string(1, '\0')),
        "trailing NUL accepted");
  check(Envelope::Decode(R"({"schema":1,"sequence":18446744073709551615})")
            .has_value(),
        "maximum sequence refused");
  // Exercise a non-NUL-terminated borrowed slice, including sanitizer builds.
  const std::array<char, 25> slice{'{', '"', 's', 'c', 'h', 'e', 'm', 'a', '"',
                                   ':', '1', ',', '"', 's', 'e', 'q', 'u', 'e',
                                   'n', 'c', 'e', '"', ':', '0', '}'};
  check(Envelope::Decode(std::string_view(slice.data(), slice.size()))
            .has_value(),
        "bounded slice refused");
  return failures == 0 ? 0 : 1;
} catch (...) {
  return 1;
}
