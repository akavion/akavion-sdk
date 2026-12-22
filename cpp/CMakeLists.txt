add_library(akavion_cpp_protocol STATIC protocol/src/envelope.cc)
target_include_directories(akavion_cpp_protocol PUBLIC protocol/include)
target_link_libraries(akavion_cpp_protocol PUBLIC akavion_cpp_options
  PRIVATE glaze::glaze OpenSSL::Crypto)
set_target_properties(akavion_cpp_protocol PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_subdirectory(protocol)

add_library(akavion_cpp_runtime STATIC runtime/src/sequence.cc)
target_include_directories(akavion_cpp_runtime PUBLIC runtime/include)
target_link_libraries(akavion_cpp_runtime PUBLIC akavion_cpp_protocol PRIVATE glaze::glaze)
set_target_properties(akavion_cpp_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_subdirectory(runtime)

include(cmake/CustomerBoundary.cmake)
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL
  akavion_check_customer_boundary akavion_cpp_runtime)

if(BUILD_TESTING)
  add_executable(akavion_cpp_protocol_test tests/envelope_test.cc)
  target_link_libraries(akavion_cpp_protocol_test PRIVATE akavion_cpp_protocol)
  add_test(NAME cpp.protocol COMMAND akavion_cpp_protocol_test)
  add_executable(akavion_cpp_runtime_test tests/sequence_test.cc)
  target_link_libraries(akavion_cpp_runtime_test PRIVATE akavion_cpp_runtime)
  add_test(NAME cpp.runtime COMMAND akavion_cpp_runtime_test)
  add_test(NAME cpp.boundary_refuses_private
    COMMAND "${CMAKE_COMMAND}"
      "-DFIXTURE=${CMAKE_CURRENT_SOURCE_DIR}/tests/boundary"
      "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/boundary-negative"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/boundary_test.cmake")
  add_test(NAME cpp.boundary_refuses_late_private
    COMMAND "${CMAKE_COMMAND}"
      "-DFIXTURE=${CMAKE_CURRENT_SOURCE_DIR}/tests/boundary"
      "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/boundary-late-negative"
      -DLATE_PRIVATE=ON
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/boundary_test.cmake")
endif()

if(BUILD_TESTING)
  foreach(mode positive direct-private direct-ssl direct-aggregate
      crypto-private crypto-ssl crypto-aggregate archive-private archive-ssl
      archive-aggregate deps-private deps-ssl deps-aggregate unknown-expression
      link-option archive-location system-target crypto-product archive-product deps-product
      system-headers header-directory config-remap config-remap-empty config-list
      generic-location objects interface-sources link-depends)
    if(mode MATCHES "-private$")
      set(expected "Customer dependency boundary rejects: akavion_cpp_private_planning")
    elseif(mode MATCHES "-ssl$")
      set(expected "Customer dependency boundary rejects: OpenSSL::SSL")
    elseif(mode MATCHES "-aggregate$")
      set(expected "Customer dependency boundary rejects: openssl::openssl")
    elseif(mode MATCHES "-product$")
      set(expected "Customer dependency boundary rejects: akavion_cpp_runtime")
    elseif(mode STREQUAL "unknown-expression")
      set(expected "Unreviewed customer Crypto link expression")
    elseif(mode STREQUAL "system-target")
      set(expected "Customer dependency boundary rejects: dl")
    elseif(mode STREQUAL "link-option")
      set(expected "Customer dependency boundary rejects Crypto INTERFACE_LINK_OPTIONS")
    elseif(mode STREQUAL "archive-location")
      set(expected "Customer dependency boundary rejects Crypto archive:")
    elseif(mode MATCHES "^(system-headers|header-directory)$")
      set(expected "Customer dependency boundary rejects Crypto header precedence/directories")
    elseif(mode MATCHES "^config-remap")
      set(expected "Customer dependency boundary rejects Crypto configuration mapping:")
    elseif(mode STREQUAL "config-list")
      set(expected "Customer dependency boundary rejects Crypto configuration list:")
    elseif(mode STREQUAL "generic-location")
      set(expected "Customer dependency boundary rejects Crypto IMPORTED_LOCATION:")
    elseif(mode STREQUAL "objects")
      set(expected "Customer dependency boundary rejects Crypto IMPORTED_OBJECTS_DEBUG:")
    elseif(mode STREQUAL "interface-sources")
      set(expected "Customer dependency boundary rejects Crypto INTERFACE_SOURCES:")
    elseif(mode STREQUAL "link-depends")
      set(expected "Customer dependency boundary rejects Crypto INTERFACE_LINK_DEPENDS:")
    elseif(NOT mode STREQUAL "positive")
      message(FATAL_ERROR "Missing expected boundary refusal for ${mode}")
    endif()
    add_test(NAME "cpp.boundary_crypto_${mode}"
      COMMAND "${CMAKE_COMMAND}"
        "-DFIXTURE=${CMAKE_CURRENT_SOURCE_DIR}/tests/crypto_boundary"
        "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/crypto-boundary-${mode}"
        "-DOPENSSL_CONFIG_DIR=${OpenSSL_DIR}" "-DMODE=${mode}" "-DEXPECTED=${expected}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/crypto_boundary_test.cmake")
  endforeach()
endif()

