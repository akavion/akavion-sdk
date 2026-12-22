cmake_minimum_required(VERSION 3.31)
project(AkavionCppFoundation VERSION 0.1.0 LANGUAGES CXX)

# Native components and scoped development targets. Wheel assembly is explicit.
option(AKAVION_CPP_APPLE_DIAGNOSTIC "Explicit Apple Clang sanitizer diagnostic only" OFF)
if(AKAVION_CPP_APPLE_DIAGNOSTIC)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang" OR
      NOT CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL "21.0.0.21000334")
    message(FATAL_ERROR "Apple diagnostic requires the recorded Apple Clang 21.0.0 identity")
  endif()
elseif(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR
    NOT CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL "21.1.8")
  message(FATAL_ERROR "Requires pinned LLVM clang++ 21.1.8 (use mise run cpp:configure)")
endif()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
include(CTest)
include(CheckCXXSourceCompiles)
include(CheckCXXCompilerFlag)
check_cxx_source_compiles("#include <expected>
#if __cplusplus < 202302L
#error C++23 required
#endif
int main() { std::expected<int, int> v{1}; return v.transform([](int x){return x-1;}).value(); }"
  AKAVION_HAS_CXX23_EXPECTED)
if(NOT AKAVION_HAS_CXX23_EXPECTED)
  message(FATAL_ERROR "The selected compiler and standard library must support C++23 std::expected")
endif()

option(AKAVION_CPP_SANITIZERS "Enable ASan and UBSan for development probes" OFF)

add_library(akavion_cpp_options INTERFACE)
target_compile_options(akavion_cpp_options INTERFACE
  -Wall -Wextra -Wpedantic -Werror -Wconversion -Wsign-conversion)
# Probe portable compiler hardening; no ELF/glibc/x86 flags on Darwin/arm64.
foreach(flag -fstack-protector-strong -ftrivial-auto-var-init=zero)
  string(MAKE_C_IDENTIFIER "AKAVION_HAS_${flag}" supported)
  check_cxx_compiler_flag("${flag}" "${supported}")
  if(${supported})
    target_compile_options(akavion_cpp_options INTERFACE "${flag}")
  endif()
endforeach()
if(AKAVION_CPP_SANITIZERS)
  target_compile_options(akavion_cpp_options INTERFACE
    -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(akavion_cpp_options INTERFACE -fsanitize=address,undefined)
endif()

find_package(glaze 9.1.0 EXACT CONFIG REQUIRED)
find_package(OpenSSL 3.5.9 EXACT CONFIG REQUIRED COMPONENTS Crypto)
# Conda clang's reviewed .cfg prepends a bundled system include directory.
# Prioritize the audited Crypto headers over any incidental toolchain OpenSSL.
set_property(TARGET OpenSSL::Crypto PROPERTY SYSTEM FALSE)
block(SCOPE_FOR VARIABLES)
# Conan's imported properties are gated by the audited Debug configuration.
set(CMAKE_TRY_COMPILE_CONFIGURATION "${CMAKE_BUILD_TYPE}")
set(CMAKE_REQUIRED_LIBRARIES OpenSSL::Crypto)
unset(AKAVION_HAS_PINNED_OPENSSL_HEADERS CACHE)
check_cxx_source_compiles("#include <openssl/crypto.h>
#if OPENSSL_VERSION_MAJOR != 3 || OPENSSL_VERSION_MINOR != 5 || OPENSSL_VERSION_PATCH != 9
#error Requires the audited OpenSSL 3.5.9 headers
#endif
int main() { return OpenSSL_version_num() == 0; }" AKAVION_HAS_PINNED_OPENSSL_HEADERS)
if(NOT AKAVION_HAS_PINNED_OPENSSL_HEADERS)
  message(FATAL_ERROR "Requires audited OpenSSL 3.5.9 headers and Crypto symbols")
endif()
endblock()
add_subdirectory(cpp)
