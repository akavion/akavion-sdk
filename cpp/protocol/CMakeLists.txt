# Included by cpp/CMakeLists.txt after the M1 foundation is frozen.
# Adds no install/export/production default and no dependency on private targets.
target_sources(akavion_cpp_protocol PRIVATE src/uuid.cc src/calibration.cc src/legacy_request.cc
  src/crypto.cc src/legacy_response.cc src/profile.cc)

if(BUILD_TESTING)
  add_executable(akavion_cpp_m2d_profile_test tests/profile_test.cc)
  target_link_libraries(akavion_cpp_m2d_profile_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2d_profile COMMAND akavion_cpp_m2d_profile_test)
  set_tests_properties(cpp.protocol.m2d_profile PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_m2d_profile_driver tests/profile_driver.cc)
  target_link_libraries(akavion_cpp_m2d_profile_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_executable(akavion_cpp_m2d_profile_fuzz EXCLUDE_FROM_ALL tests/profile_fuzz.cc src/profile.cc)
  target_include_directories(akavion_cpp_m2d_profile_fuzz PRIVATE include)
  target_link_libraries(akavion_cpp_m2d_profile_fuzz PRIVATE akavion_cpp_options glaze::glaze)
  target_compile_options(akavion_cpp_m2d_profile_fuzz PRIVATE -fsanitize=fuzzer)
  target_link_options(akavion_cpp_m2d_profile_fuzz PRIVATE -fsanitize=fuzzer)

  add_executable(akavion_cpp_m2c_test tests/legacy_response_test.cc)
  target_link_libraries(akavion_cpp_m2c_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2c COMMAND akavion_cpp_m2c_test)
  set_tests_properties(cpp.protocol.m2c PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_m2c_driver tests/legacy_response_driver.cc)
  target_link_libraries(akavion_cpp_m2c_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)

  add_executable(akavion_cpp_m2c_fuzz EXCLUDE_FROM_ALL
    tests/legacy_response_fuzz.cc src/legacy_response.cc src/legacy_request.cc src/crypto.cc)
  target_include_directories(akavion_cpp_m2c_fuzz PRIVATE include)
  target_link_libraries(akavion_cpp_m2c_fuzz PRIVATE akavion_cpp_options glaze::glaze OpenSSL::Crypto)
  target_compile_options(akavion_cpp_m2c_fuzz PRIVATE -fsanitize=fuzzer)
  target_link_options(akavion_cpp_m2c_fuzz PRIVATE -fsanitize=fuzzer)

  add_executable(akavion_cpp_m2b_test tests/legacy_request_test.cc)
  target_link_libraries(akavion_cpp_m2b_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2b COMMAND akavion_cpp_m2b_test)
  set_tests_properties(cpp.protocol.m2b PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_m2b_driver tests/legacy_request_driver.cc)
  target_link_libraries(akavion_cpp_m2b_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)

  add_executable(akavion_cpp_m2a_test tests/m2a_test.cc)
  target_link_libraries(akavion_cpp_m2a_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2a COMMAND akavion_cpp_m2a_test
    "${PROJECT_SOURCE_DIR}/cpp/tests/fixtures/protocol")
  set_tests_properties(cpp.protocol.m2a PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_test(NAME cpp.protocol.m2a_invalid_kind
    COMMAND "${CMAKE_COMMAND}" "-DDRIVER=$<TARGET_FILE:akavion_cpp_m2a_test>"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/invalid_kind_test.cmake")
  set_tests_properties(cpp.protocol.m2a_invalid_kind PROPERTIES TIMEOUT 10)

  add_executable(akavion_cpp_m2a_driver tests/m2a_driver.cc)
  target_link_libraries(akavion_cpp_m2a_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)

  # Opt-in build target, excluded from all ordinary/production builds. Compile
  # the same implementation units with coverage so feedback reaches the parser.
  add_executable(akavion_cpp_m2a_fuzz EXCLUDE_FROM_ALL
    tests/m2a_fuzz.cc src/uuid.cc src/calibration.cc)
  target_include_directories(akavion_cpp_m2a_fuzz PRIVATE include)
  target_link_libraries(akavion_cpp_m2a_fuzz PRIVATE akavion_cpp_options glaze::glaze)
  target_compile_options(akavion_cpp_m2a_fuzz PRIVATE -fsanitize=fuzzer)
  target_link_options(akavion_cpp_m2a_fuzz PRIVATE -fsanitize=fuzzer)

  add_executable(akavion_cpp_m2b_fuzz EXCLUDE_FROM_ALL
    tests/legacy_request_fuzz.cc src/legacy_request.cc)
  target_include_directories(akavion_cpp_m2b_fuzz PRIVATE include)
  target_link_libraries(akavion_cpp_m2b_fuzz PRIVATE akavion_cpp_options glaze::glaze)
  target_compile_options(akavion_cpp_m2b_fuzz PRIVATE -fsanitize=fuzzer)
  target_link_options(akavion_cpp_m2b_fuzz PRIVATE -fsanitize=fuzzer)
endif()

target_sources(akavion_cpp_protocol PRIVATE src/qualification.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_m2d_qualification_test tests/qualification_test.cc)
  target_link_libraries(akavion_cpp_m2d_qualification_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2d_qualification COMMAND akavion_cpp_m2d_qualification_test)
  set_tests_properties(cpp.protocol.m2d_qualification PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_m2d_qualification_driver tests/qualification_driver.cc)
  target_link_libraries(akavion_cpp_m2d_qualification_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_executable(akavion_cpp_m2d_qualification_fuzz EXCLUDE_FROM_ALL
    tests/qualification_fuzz.cc src/qualification.cc src/profile.cc src/crypto.cc)
  target_include_directories(akavion_cpp_m2d_qualification_fuzz PRIVATE include)
  target_link_libraries(akavion_cpp_m2d_qualification_fuzz PRIVATE akavion_cpp_options glaze::glaze OpenSSL::Crypto)
  target_compile_options(akavion_cpp_m2d_qualification_fuzz PRIVATE -fsanitize=fuzzer)
  target_link_options(akavion_cpp_m2d_qualification_fuzz PRIVATE -fsanitize=fuzzer)
endif()

target_sources(akavion_cpp_protocol PRIVATE src/configuration.cc src/strategy_reference.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_m2e1_configuration_test tests/configuration_test.cc)
  target_link_libraries(akavion_cpp_m2e1_configuration_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2e1_configuration COMMAND akavion_cpp_m2e1_configuration_test)
  set_tests_properties(cpp.protocol.m2e1_configuration PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_m2e1_configuration_driver tests/configuration_driver.cc)
  target_link_libraries(akavion_cpp_m2e1_configuration_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_executable(akavion_cpp_m2e1_configuration_fuzz EXCLUDE_FROM_ALL
    tests/configuration_fuzz.cc src/configuration.cc src/strategy_reference.cc src/profile.cc src/uuid.cc)
  target_include_directories(akavion_cpp_m2e1_configuration_fuzz PRIVATE include)
  target_link_libraries(akavion_cpp_m2e1_configuration_fuzz PRIVATE akavion_cpp_options glaze::glaze)
  target_compile_options(akavion_cpp_m2e1_configuration_fuzz PRIVATE -fsanitize=fuzzer)
  target_link_options(akavion_cpp_m2e1_configuration_fuzz PRIVATE -fsanitize=fuzzer)
endif()

target_sources(akavion_cpp_protocol PRIVATE src/assessment_policy.cc src/strategy_config.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_m2e2_strategy_test tests/strategy_config_test.cc)
  target_link_libraries(akavion_cpp_m2e2_strategy_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2e2_strategy COMMAND akavion_cpp_m2e2_strategy_test)
  set_tests_properties(cpp.protocol.m2e2_strategy PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_m2e2_strategy_driver tests/strategy_config_driver.cc)
  target_link_libraries(akavion_cpp_m2e2_strategy_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_executable(akavion_cpp_m2e2_strategy_fuzz EXCLUDE_FROM_ALL
    tests/strategy_config_fuzz.cc src/assessment_policy.cc src/strategy_config.cc src/legacy_request.cc src/crypto.cc)
  target_include_directories(akavion_cpp_m2e2_strategy_fuzz PRIVATE include)
  target_link_libraries(akavion_cpp_m2e2_strategy_fuzz PRIVATE akavion_cpp_options glaze::glaze OpenSSL::Crypto)
  target_compile_options(akavion_cpp_m2e2_strategy_fuzz PRIVATE -fsanitize=fuzzer)
  target_link_options(akavion_cpp_m2e2_strategy_fuzz PRIVATE -fsanitize=fuzzer)
endif()

target_sources(akavion_cpp_protocol PRIVATE src/run_v4_live.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_m2f1_live_test tests/run_v4_live_test.cc)
  target_link_libraries(akavion_cpp_m2f1_live_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2f1_live COMMAND akavion_cpp_m2f1_live_test)
  set_tests_properties(cpp.protocol.m2f1_live PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_m2f1_live_driver tests/run_v4_live_driver.cc)
  target_link_libraries(akavion_cpp_m2f1_live_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_executable(akavion_cpp_m2f1_live_fuzz EXCLUDE_FROM_ALL
    tests/run_v4_live_fuzz.cc src/run_v4_live.cc src/profile.cc)
  target_include_directories(akavion_cpp_m2f1_live_fuzz PRIVATE include)
  target_link_libraries(akavion_cpp_m2f1_live_fuzz PRIVATE akavion_cpp_options glaze::glaze)
  target_compile_options(akavion_cpp_m2f1_live_fuzz PRIVATE -fsanitize=fuzzer)
  target_link_options(akavion_cpp_m2f1_live_fuzz PRIVATE -fsanitize=fuzzer)
endif()

# Append after reviewed M2f1 source capture. No production/default changes.
target_sources(akavion_cpp_protocol PRIVATE src/run_v4_request.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_m2f2_request_test tests/run_v4_request_test.cc)
  target_link_libraries(akavion_cpp_m2f2_request_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2f2_request COMMAND akavion_cpp_m2f2_request_test)
  set_tests_properties(cpp.protocol.m2f2_request PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_m2f2_request_driver tests/run_v4_request_driver.cc)
  target_link_libraries(akavion_cpp_m2f2_request_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_executable(akavion_cpp_m2f2_request_fuzz EXCLUDE_FROM_ALL
    tests/run_v4_request_fuzz.cc src/run_v4_request.cc src/run_v4_live.cc
    src/assessment_policy.cc src/strategy_config.cc src/configuration.cc
    src/profile.cc src/qualification.cc src/crypto.cc src/legacy_request.cc src/uuid.cc)
  target_include_directories(akavion_cpp_m2f2_request_fuzz PRIVATE include)
  target_link_libraries(akavion_cpp_m2f2_request_fuzz PRIVATE akavion_cpp_options glaze::glaze OpenSSL::Crypto)
  target_compile_options(akavion_cpp_m2f2_request_fuzz PRIVATE -fsanitize=fuzzer)
  target_link_options(akavion_cpp_m2f2_request_fuzz PRIVATE -fsanitize=fuzzer)
endif()

# M2f3 public typed predicates / config binding. No install/default changes.
target_sources(akavion_cpp_protocol PRIVATE src/run_v4_reason.cc
  src/run_v4_prerequisites.cc src/strategy_config_request.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_m2f3_prerequisite_test tests/run_v4_prerequisite_test.cc)
  target_link_libraries(akavion_cpp_m2f3_prerequisite_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2f3_prerequisite COMMAND akavion_cpp_m2f3_prerequisite_test)
  set_tests_properties(cpp.protocol.m2f3_prerequisite PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_m2f3_prerequisite_fuzz EXCLUDE_FROM_ALL
    tests/run_v4_prerequisite_fuzz.cc src/run_v4_reason.cc
    src/run_v4_prerequisites.cc src/strategy_config_request.cc
    src/run_v4_request.cc src/run_v4_live.cc src/assessment_policy.cc
    src/strategy_config.cc src/configuration.cc src/profile.cc
    src/qualification.cc src/crypto.cc src/legacy_request.cc src/uuid.cc)
  target_include_directories(akavion_cpp_m2f3_prerequisite_fuzz PRIVATE include)
  target_link_libraries(akavion_cpp_m2f3_prerequisite_fuzz PRIVATE akavion_cpp_options glaze::glaze OpenSSL::Crypto)
  target_compile_options(akavion_cpp_m2f3_prerequisite_fuzz PRIVATE -fsanitize=fuzzer)
  target_link_options(akavion_cpp_m2f3_prerequisite_fuzz PRIVATE -fsanitize=fuzzer)
endif()

# M2f4 untrusted public response, checked admission and owning audit snapshot.
target_sources(akavion_cpp_protocol PRIVATE src/run_v4_admission.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_m2f4_admission_test tests/run_v4_admission_test.cc)
  target_link_libraries(akavion_cpp_m2f4_admission_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2f4_admission COMMAND akavion_cpp_m2f4_admission_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/m2f4")
  set_tests_properties(cpp.protocol.m2f4_admission PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_m2f4_admission_driver tests/run_v4_admission_driver.cc)
  target_link_libraries(akavion_cpp_m2f4_admission_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)

  # Excluded from all/default/sanitizer validation target selections. Apple's
  # missing libFuzzer archive and Conda ASan pre-main failure are known unsupported;
  # never build/retry this target there. A supported instrumented target needs
  # separate root inspection before a finite campaign. All SUT units instrumented.
  add_executable(akavion_cpp_m2f4_admission_fuzz EXCLUDE_FROM_ALL
    tests/run_v4_admission_fuzz.cc src/run_v4_admission.cc
    src/run_v4_reason.cc src/run_v4_prerequisites.cc
    src/run_v4_request.cc src/run_v4_live.cc src/assessment_policy.cc
    src/strategy_config.cc src/configuration.cc src/profile.cc
    src/qualification.cc src/crypto.cc src/legacy_request.cc src/uuid.cc)
  target_include_directories(akavion_cpp_m2f4_admission_fuzz PRIVATE include)
  target_link_libraries(akavion_cpp_m2f4_admission_fuzz PRIVATE
    akavion_cpp_options glaze::glaze OpenSSL::Crypto)
  target_compile_options(akavion_cpp_m2f4_admission_fuzz PRIVATE -fsanitize=fuzzer)
  target_link_options(akavion_cpp_m2f4_admission_fuzz PRIVATE -fsanitize=fuzzer)
endif()

# M2g1 current local V4 execution binding; no historical dispatch or campaign.
target_sources(akavion_cpp_protocol PRIVATE src/execution.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_m2g1_execution_test tests/execution_test.cc)
  target_link_libraries(akavion_cpp_m2g1_execution_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2g1_execution COMMAND akavion_cpp_m2g1_execution_test
    "${PROJECT_SOURCE_DIR}/cpp/tests/fixtures/planning-service/composed-v4")
  set_tests_properties(cpp.protocol.m2g1_execution PROPERTIES TIMEOUT 30
    LABELS "cpp;protocol;m2g1"
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_m2g1_execution_driver tests/execution_driver.cc)
  target_link_libraries(akavion_cpp_m2g1_execution_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)
endif()

# M2g2 current local training and historical live-arm records; ordinary checks only.
target_sources(akavion_cpp_protocol PRIVATE src/execution_records.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_m2g2_records_fault_test tests/execution_records_fault_test.cc)
  target_link_libraries(akavion_cpp_m2g2_records_fault_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2g2_records_fault COMMAND akavion_cpp_m2g2_records_fault_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/m2g2")
  set_tests_properties(cpp.protocol.m2g2_records_fault PROPERTIES TIMEOUT 30
    LABELS "cpp;protocol;m2g2"
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_m2g2_records_test tests/execution_records_test.cc)
  target_link_libraries(akavion_cpp_m2g2_records_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2g2_records COMMAND akavion_cpp_m2g2_records_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/m2g2")
  set_tests_properties(cpp.protocol.m2g2_records PROPERTIES TIMEOUT 30
    LABELS "cpp;protocol;m2g2"
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_m2g2_records_driver tests/execution_records_driver.cc)
  target_link_libraries(akavion_cpp_m2g2_records_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)
endif()

# M2g3 historical readers: versioned inspection only, ordinary checks.
# Preserve all M2g2 sources/targets. No default/install/flags/dependency changes.
target_sources(akavion_cpp_protocol PRIVATE src/execution_readers.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_m2g3_execution_readers_test tests/execution_readers_test.cc)
  target_link_libraries(akavion_cpp_m2g3_execution_readers_test PRIVATE akavion_cpp_protocol akavion_cpp_options glaze::glaze)
  add_test(NAME cpp.protocol.m2g3_execution COMMAND akavion_cpp_m2g3_execution_readers_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/m2g3")
  set_tests_properties(cpp.protocol.m2g3_execution PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_m2g3_execution_readers_driver tests/execution_readers_driver.cc)
  target_link_libraries(akavion_cpp_m2g3_execution_readers_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)
endif()
if(BUILD_TESTING)
  # Isolated allocation replacement: standard unit and driver retain normal new.
  add_executable(akavion_cpp_m2g3_execution_readers_fault_test tests/execution_readers_fault_test.cc)
  target_link_libraries(akavion_cpp_m2g3_execution_readers_fault_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2g3_execution_fault COMMAND akavion_cpp_m2g3_execution_readers_fault_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/m2g3")
  set_tests_properties(cpp.protocol.m2g3_execution_fault PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
endif()

# M2g4 historical passive training records; scoped ordinary checks only.
# No installation, public Rust ABI, dependency, flags or default changes proposed.
target_sources(akavion_cpp_protocol PRIVATE src/execution_training.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_m2g4_execution_training_test tests/execution_training_test.cc)
  target_link_libraries(akavion_cpp_m2g4_execution_training_test PRIVATE akavion_cpp_protocol akavion_cpp_options glaze::glaze)
  add_executable(akavion_cpp_m2g4_execution_training_fault_test tests/execution_training_fault_test.cc)
  target_link_libraries(akavion_cpp_m2g4_execution_training_fault_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_executable(akavion_cpp_m2g4_execution_training_driver tests/execution_training_driver.cc)
  target_link_libraries(akavion_cpp_m2g4_execution_training_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2g4_execution COMMAND akavion_cpp_m2g4_execution_training_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/m2g4")
  add_test(NAME cpp.protocol.m2g4_execution_fault COMMAND akavion_cpp_m2g4_execution_training_fault_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/m2g4")
  set_tests_properties(cpp.protocol.m2g4_execution cpp.protocol.m2g4_execution_fault PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
endif()

# M2g5 historical profile-link correspondence; ordinary checks only.
target_sources(akavion_cpp_protocol PRIVATE
  src/execution_profile_link.cc src/execution_profile_link_local.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_m2g5_execution_profile_link_test
    tests/execution_profile_link_test.cc)
  add_executable(akavion_cpp_m2g5_execution_profile_link_fault_test
    tests/execution_profile_link_fault_test.cc)
  add_executable(akavion_cpp_m2g5_execution_profile_link_driver
    tests/execution_profile_link_driver.cc)
  target_link_libraries(akavion_cpp_m2g5_execution_profile_link_test PRIVATE
    akavion_cpp_protocol akavion_cpp_options glaze::glaze)
  target_link_libraries(akavion_cpp_m2g5_execution_profile_link_fault_test PRIVATE
    akavion_cpp_protocol akavion_cpp_options glaze::glaze)
  target_link_libraries(akavion_cpp_m2g5_execution_profile_link_driver PRIVATE
    akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.m2g5_execution
    COMMAND akavion_cpp_m2g5_execution_profile_link_test)
  add_test(NAME cpp.protocol.m2g5_execution_fault
    COMMAND akavion_cpp_m2g5_execution_profile_link_fault_test)
  set_tests_properties(cpp.protocol.m2g5_execution cpp.protocol.m2g5_execution_fault
    PROPERTIES TIMEOUT 30 LABELS "cpp;protocol;m2g5"
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
endif()

# Historical Live/Intent intrinsic values; scoped ordinary checks.
# Same protocol/options/dependency graph. No default, flag, lock or install edits.
target_sources(akavion_cpp_protocol PRIVATE src/run_intent.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_m2h1_run_intent_test tests/run_intent_test.cc)
  add_executable(akavion_cpp_m2h1_run_intent_fault_test tests/run_intent_fault_test.cc)
  add_executable(akavion_cpp_m2h1_run_intent_driver tests/run_intent_driver.cc)
  target_link_libraries(akavion_cpp_m2h1_run_intent_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  target_link_libraries(akavion_cpp_m2h1_run_intent_fault_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  target_link_libraries(akavion_cpp_m2h1_run_intent_driver PRIVATE akavion_cpp_protocol akavion_cpp_options glaze::glaze)
  add_test(NAME cpp.protocol.m2h1_run_intent COMMAND akavion_cpp_m2h1_run_intent_test)
  add_test(NAME cpp.protocol.m2h1_run_intent_fault COMMAND akavion_cpp_m2h1_run_intent_fault_test)
  set_tests_properties(cpp.protocol.m2h1_run_intent cpp.protocol.m2h1_run_intent_fault
    PROPERTIES TIMEOUT 30 LABELS "cpp;protocol;m2h1"
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
endif()

# Historical request -> checked run -> local lowering correspondence.
target_sources(akavion_cpp_protocol PRIVATE src/assessment_request.cc src/measurement.cc
  src/historical_vocabulary.cc src/historical_run.cc src/historical_execution.cc)
if(BUILD_TESTING)
  foreach(kind test fault_test driver)
    add_executable(akavion_cpp_historical_run_${kind} tests/historical_run_${kind}.cc)
    target_link_libraries(akavion_cpp_historical_run_${kind} PRIVATE akavion_cpp_protocol akavion_cpp_options glaze::glaze)
  endforeach()
  add_test(NAME cpp.protocol.historical_run COMMAND akavion_cpp_historical_run_test
    "${PROJECT_SOURCE_DIR}/cpp/tests/fixtures/planning-service/assessment-request.synthetic.v1.json")
  add_test(NAME cpp.protocol.historical_run_fault COMMAND akavion_cpp_historical_run_fault_test "${PROJECT_SOURCE_DIR}")
  set_tests_properties(cpp.protocol.historical_run cpp.protocol.historical_run_fault PROPERTIES TIMEOUT 120
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
endif()

# M2h3 non-runnable historical advice; public integrity only, no private policy.
target_sources(akavion_cpp_protocol PRIVATE src/assessment_response.cc
  src/assessment_response_vocabulary.cc src/assessment_check.cc src/measurement_response.cc)
if(BUILD_TESTING)
  add_executable(akavion_cpp_assessment_response_test tests/assessment_response_test.cc)
  target_link_libraries(akavion_cpp_assessment_response_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.assessment_response COMMAND akavion_cpp_assessment_response_test "${PROJECT_SOURCE_DIR}")
  add_executable(akavion_cpp_assessment_response_fault_test tests/assessment_response_fault_test.cc)
  target_link_libraries(akavion_cpp_assessment_response_fault_test PRIVATE akavion_cpp_protocol akavion_cpp_options)
  add_test(NAME cpp.protocol.assessment_response_fault COMMAND akavion_cpp_assessment_response_fault_test "${PROJECT_SOURCE_DIR}")
  set_tests_properties(cpp.protocol.assessment_response cpp.protocol.assessment_response_fault PROPERTIES TIMEOUT 60 ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
  add_executable(akavion_cpp_assessment_response_driver tests/assessment_response_driver.cc)
  target_link_libraries(akavion_cpp_assessment_response_driver PRIVATE akavion_cpp_protocol akavion_cpp_options)
endif()

# M2i telemetry: passive public contracts only, no filesystem/network client.
target_sources(akavion_cpp_protocol PRIVATE src/telemetry.cc src/telemetry_json.cc
  src/telemetry_number.cc src/telemetry_vocabulary.cc src/telemetry_codec.cc)
if(BUILD_TESTING)
  # Scoped development dependency closure avoids rebuilding unrelated historical
  # families in an isolated checkout. Production source registration stays above.
  add_library(akavion_cpp_telemetry_slice STATIC src/telemetry.cc src/telemetry_json.cc
    src/telemetry_number.cc src/telemetry_vocabulary.cc src/telemetry_codec.cc
    src/uuid.cc src/crypto.cc src/profile.cc src/strategy_reference.cc)
  target_include_directories(akavion_cpp_telemetry_slice PUBLIC include)
  target_link_libraries(akavion_cpp_telemetry_slice PUBLIC akavion_cpp_options
    PRIVATE glaze::glaze OpenSSL::Crypto)
  set_target_properties(akavion_cpp_telemetry_slice PROPERTIES POSITION_INDEPENDENT_CODE ON)
  add_executable(akavion_cpp_telemetry_driver tests/telemetry_driver.cc)
  target_link_libraries(akavion_cpp_telemetry_driver PRIVATE akavion_cpp_telemetry_slice akavion_cpp_options)
  add_executable(akavion_cpp_telemetry_test tests/telemetry_test.cc)
  target_link_libraries(akavion_cpp_telemetry_test PRIVATE akavion_cpp_telemetry_slice akavion_cpp_options)
  add_test(NAME cpp.protocol.telemetry COMMAND akavion_cpp_telemetry_test
    "${PROJECT_SOURCE_DIR}/cpp/tests/fixtures/protocol/telemetry")
  set_tests_properties(cpp.protocol.telemetry PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
endif()

if(BUILD_TESTING)
  add_executable(akavion_cpp_telemetry_fault_test tests/telemetry_fault_test.cc)
  target_link_libraries(akavion_cpp_telemetry_fault_test PRIVATE akavion_cpp_telemetry_slice akavion_cpp_options)
  add_test(NAME cpp.protocol.telemetry_fault COMMAND akavion_cpp_telemetry_fault_test
    "${PROJECT_SOURCE_DIR}/cpp/tests/fixtures/protocol/telemetry")
  set_tests_properties(cpp.protocol.telemetry_fault PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION "UBSAN_OPTIONS=string_append::halt_on_error=1")
endif()
