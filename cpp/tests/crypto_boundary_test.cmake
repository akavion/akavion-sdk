execute_process(COMMAND "${CMAKE_COMMAND}" -S "${FIXTURE}" -B "${OUTPUT_DIR}"
  -DCMAKE_BUILD_TYPE=Debug "-DOpenSSL_DIR=${OPENSSL_CONFIG_DIR}" "-DMODE=${MODE}"
  RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(MODE STREQUAL "positive")
  if(NOT status EQUAL 0)
    message(FATAL_ERROR "Expected audited Crypto closure acceptance: ${output}${error}")
  endif()
else()
  if(status EQUAL 0 OR NOT "${output}${error}" MATCHES "${EXPECTED}")
    message(FATAL_ERROR "Expected ${EXPECTED} refusal, got ${status}: ${output}${error}")
  endif()
endif()
