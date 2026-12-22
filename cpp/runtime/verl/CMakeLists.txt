cmake_minimum_required(VERSION 3.31)
project(AkavionVerlCppExtension LANGUAGES CXX)
# Separate experimental module; no Rust, install/export, backend or wheel change.
option(AKAVION_VERL_APPLE_DIAGNOSTIC "Explicit Apple Clang sanitizer diagnostic" OFF)
if(AKAVION_VERL_APPLE_DIAGNOSTIC)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang" OR
      NOT CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL "21.0.0.21000334")
    message(FATAL_ERROR "Requires recorded Apple Clang 21.0.0 identity")
  endif()
elseif(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR
    NOT CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL "21.1.8")
  message(FATAL_ERROR "Requires pinned LLVM clang++ 21.1.8")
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
int main() { std::expected<int,int> v{1}; return v.transform([](int x){return x-1;}).value(); }"
  AKAVION_VERL_HAS_CXX23)
if(NOT AKAVION_VERL_HAS_CXX23)
  message(FATAL_ERROR "Requires supported C++23 compiler and standard library")
endif()
option(AKAVION_VERL_SANITIZERS "ASan/UBSan scoped native targets" OFF)
option(AKAVION_VERL_PYTHON "Experimental nanobind callable" ON)
find_package(glaze 9.1.0 EXACT CONFIG REQUIRED)
add_library(akavion_verl_cpp STATIC admission.cc c_api.cc packing.cc)
set_target_properties(akavion_verl_cpp PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(akavion_verl_cpp PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(akavion_verl_cpp PRIVATE glaze::glaze)
target_compile_options(akavion_verl_cpp PRIVATE
  -Wall -Wextra -Wpedantic -Werror -Wconversion -Wsign-conversion)
foreach(flag -fstack-protector-strong -ftrivial-auto-var-init=zero)
  string(MAKE_C_IDENTIFIER "AKAVION_VERL_HAS_${flag}" supported)
  check_cxx_compiler_flag("${flag}" "${supported}")
  if(${supported})
    target_compile_options(akavion_verl_cpp PRIVATE "${flag}")
  endif()
endforeach()
if(AKAVION_VERL_SANITIZERS)
  target_compile_options(akavion_verl_cpp PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(akavion_verl_cpp PUBLIC -fsanitize=address,undefined)
endif()
if(BUILD_TESTING)
  add_executable(akavion_verl_packing_test tests/packing_test.cc)
  target_link_libraries(akavion_verl_packing_test PRIVATE akavion_verl_cpp)
  target_compile_options(akavion_verl_packing_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME verl.cpp_packing COMMAND akavion_verl_packing_test)
  add_executable(akavion_verl_contract_test tests/contract_test.cc)
  target_link_libraries(akavion_verl_contract_test PRIVATE akavion_verl_cpp)
  target_compile_options(akavion_verl_contract_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME verl.cpp_contract COMMAND akavion_verl_contract_test)
  add_executable(akavion_verl_fault_test tests/fault_test.cc)
  target_link_libraries(akavion_verl_fault_test PRIVATE akavion_verl_cpp)
  target_compile_options(akavion_verl_fault_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME verl.cpp_fault COMMAND akavion_verl_fault_test)
  set_tests_properties(verl.cpp_contract verl.cpp_fault PROPERTIES TIMEOUT 30)
  if(AKAVION_VERL_SANITIZERS)
    set_property(TEST verl.cpp_contract verl.cpp_fault PROPERTY ENVIRONMENT
      "UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
  endif()
endif()
if(AKAVION_VERL_PYTHON)
  set(NB_USE_SUBMODULE_DEPS OFF)
  find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(nanobind 3.1.0 EXACT CONFIG REQUIRED)
  find_package(tsl-robin-map 1.4.0 EXACT CONFIG REQUIRED)
  set(AKAVION_VERL_BRIDGE_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/akavion_verl_bridge.py"
      CACHE FILEPATH "Exact delivered Python custody trampoline; execution backend is unchanged")
  file(SHA256 "${AKAVION_VERL_BRIDGE_SOURCE}" AKAVION_VERL_BRIDGE_SHA256)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${AKAVION_VERL_BRIDGE_SOURCE}")
  configure_file("${AKAVION_VERL_BRIDGE_SOURCE}"
                 "${CMAKE_CURRENT_BINARY_DIR}/akavion_verl_bridge.py" COPYONLY)
  configure_file(bridge_identity.h.in bridge_identity.h @ONLY)
  # Interpreter-specific experimental module, no abi3 claim.
  nanobind_add_module(_akavion_verl_cpp PROTECT_STACK NOMINSIZE NOSTRIP bindings.cc hooks.cc)
  target_link_libraries(_akavion_verl_cpp PRIVATE akavion_verl_cpp)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # The Python extension exposes no native linking ABI. Keep internal and
    # statically linked dependency names out of the customer dynamic exports.
    set(python_exports "${CMAKE_CURRENT_BINARY_DIR}/python-exports.map")
    file(GENERATE OUTPUT "${python_exports}"
      CONTENT "{ global: PyInit__akavion_verl_cpp; local: *; };\n")
    target_link_options(_akavion_verl_cpp PRIVATE
      "-Wl,--version-script=${python_exports}" "-Wl,--exclude-libs,ALL")
    set_property(TARGET _akavion_verl_cpp APPEND PROPERTY LINK_DEPENDS "${python_exports}")
  endif()
  if(AKAVION_VERL_SANITIZERS)
    # Build the approved backend source once in this separate compiler/diagnostic
    # tree. Never reuse an uninstrumented backend or rebuild the healthy native one.
    if(NOT TARGET nanobind-static-ps)
      message(FATAL_ERROR "Pinned nanobind protected static backend missing")
    endif()
    target_compile_options(nanobind-static-ps PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer)
  endif()
  target_include_directories(_akavion_verl_cpp PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_options(_akavion_verl_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror -Wconversion -Wsign-conversion)
  foreach(flag -fstack-protector-strong -ftrivial-auto-var-init=zero)
    string(MAKE_C_IDENTIFIER "AKAVION_VERL_HAS_${flag}" supported)
    if(${supported})
      target_compile_options(_akavion_verl_cpp PRIVATE "${flag}")
    endif()
  endforeach()
  if(BUILD_TESTING)
    add_test(NAME verl.python_contract
      COMMAND "${Python_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/tests/binding_test.py"
        "$<TARGET_FILE_DIR:_akavion_verl_cpp>")
    set_tests_properties(verl.python_contract PROPERTIES TIMEOUT 30)
    if(AKAVION_VERL_APPLE_DIAGNOSTIC AND AKAVION_VERL_SANITIZERS)
      set(AKAVION_VERL_ASAN_RUNTIME "" CACHE FILEPATH "Compiler-matched Apple ASan runtime for host Python")
      if(NOT EXISTS "${AKAVION_VERL_ASAN_RUNTIME}")
        message(FATAL_ERROR "Explicit compiler-matched Apple ASan runtime required")
      endif()
      set_property(TEST verl.python_contract PROPERTY ENVIRONMENT
        "DYLD_INSERT_LIBRARIES=${AKAVION_VERL_ASAN_RUNTIME}" "UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
    endif()
    set(AKAVION_VERL_SOURCE_ROOT "" CACHE PATH "Existing exact public source copy for source-shaped doubles")
    if(AKAVION_VERL_SOURCE_ROOT)
      add_test(NAME verl.hook_contract COMMAND "${Python_EXECUTABLE}" -I
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/hook_test.py" "$<TARGET_FILE_DIR:_akavion_verl_cpp>" "${AKAVION_VERL_SOURCE_ROOT}")
      add_test(NAME verl.source_contract COMMAND "${Python_EXECUTABLE}" -I
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../scripts/verl_native/source_contract.py"
        --source-root "${AKAVION_VERL_SOURCE_ROOT}" --module-dir "$<TARGET_FILE_DIR:_akavion_verl_cpp>")
      set_tests_properties(verl.hook_contract verl.source_contract PROPERTIES TIMEOUT 60)
      if(AKAVION_VERL_APPLE_DIAGNOSTIC AND AKAVION_VERL_SANITIZERS)
        set_property(TEST verl.hook_contract verl.source_contract PROPERTY ENVIRONMENT
          "DYLD_INSERT_LIBRARIES=${AKAVION_VERL_ASAN_RUNTIME}" "UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
      endif()
    endif()
  endif()
endif()

# Keep assertions enabled in test TUs, including future added assertions.
# Current contract/fault checks also use explicit require/return paths.
if(BUILD_TESTING)
  foreach(test_target akavion_verl_packing_test akavion_verl_contract_test akavion_verl_fault_test)
    if(TARGET ${test_target})
      target_compile_options(${test_target} PRIVATE -UNDEBUG)
    endif()
  endforeach()
endif()
