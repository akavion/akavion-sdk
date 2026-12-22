# The reviewed Conan 2 CMakeDeps Debug Crypto closure is deliberately small:
# OpenSSL::Crypto -> CONAN_LIB::openssl_OpenSSL_Crypto_crypto_DEBUG ->
# openssl_OpenSSL_Crypto_DEPS_TARGET -> Linux dl/rt/pthread, or no macOS leaves.
# Recurse through these exact imported targets; do not treat Crypto as opaque.
function(akavion_crypto_links target output)
  get_target_property(imported "${target}" IMPORTED)
  get_target_property(kind "${target}" TYPE)
  if(NOT imported OR NOT (CMAKE_BUILD_TYPE STREQUAL "Debug" OR
      (CMAKE_BUILD_TYPE STREQUAL "Release" AND AKAVION_CPP_RELEASE_DEBUG_DEPS)))
    message(FATAL_ERROR "Customer dependency boundary rejects Crypto target identity: ${target}")
  endif()
  if(CMAKE_BUILD_TYPE STREQUAL "Release")
    get_property(release_mapped TARGET "${target}" PROPERTY MAP_IMPORTED_CONFIG_RELEASE SET)
    get_target_property(release_mapping "${target}" MAP_IMPORTED_CONFIG_RELEASE)
    if(NOT release_mapped OR NOT release_mapping STREQUAL "Debug")
      message(FATAL_ERROR "Customer dependency boundary rejects Crypto Release mapping: ${target}")
    endif()
  endif()
  # Even an explicitly empty mapping selects configuration-less locations.
  # Conan 2.35 leaves IMPORTED_CONFIGURATIONS unset; also accept explicit DEBUG,
  # but never a mapping/list that redirects the pinned Debug archive.
  get_property(mapped TARGET "${target}" PROPERTY MAP_IMPORTED_CONFIG_DEBUG SET)
  if(mapped)
    message(FATAL_ERROR "Customer dependency boundary rejects Crypto configuration mapping: ${target}")
  endif()
  get_property(has_configs TARGET "${target}" PROPERTY IMPORTED_CONFIGURATIONS SET)
  get_target_property(configs "${target}" IMPORTED_CONFIGURATIONS)
  if(has_configs AND NOT configs STREQUAL "DEBUG")
    message(FATAL_ERROR "Customer dependency boundary rejects Crypto configuration list: ${target}")
  endif()
  if(target STREQUAL "OpenSSL::Crypto")
    get_target_property(system "${target}" SYSTEM)
    get_target_property(includes "${target}" INTERFACE_INCLUDE_DIRECTORIES)
    if(system OR NOT includes STREQUAL "$<$<CONFIG:Debug>:${openssl_PACKAGE_FOLDER_DEBUG}/include>")
      message(FATAL_ERROR "Customer dependency boundary rejects Crypto header precedence/directories")
    endif()
  endif()
  if(target STREQUAL "CONAN_LIB::openssl_OpenSSL_Crypto_crypto_DEBUG")
    get_target_property(location "${target}" IMPORTED_LOCATION_DEBUG)
    if(NOT kind STREQUAL "STATIC_LIBRARY" OR
        NOT location STREQUAL "${openssl_PACKAGE_FOLDER_DEBUG}/lib/libcrypto.a")
      message(FATAL_ERROR "Customer dependency boundary rejects Crypto archive: ${target}")
    endif()
  elseif(NOT kind STREQUAL "INTERFACE_LIBRARY")
    message(FATAL_ERROR "Customer dependency boundary rejects Crypto interface: ${target}")
  endif()
  # Generated link options are empty Debug conditionals. Other link-affecting
  # additions must be reviewed rather than escaping dependency traversal.
  foreach(property INTERFACE_LINK_OPTIONS INTERFACE_LINK_LIBRARIES_DIRECT
      INTERFACE_LINK_LIBRARIES_DIRECT_EXCLUDE IMPORTED_LINK_INTERFACE_LIBRARIES
      IMPORTED_LINK_INTERFACE_LIBRARIES_DEBUG IMPORTED_LINK_DEPENDENT_LIBRARIES
      IMPORTED_LINK_DEPENDENT_LIBRARIES_DEBUG IMPORTED_LOCATION
      IMPORTED_LOCATION_RELEASE IMPORTED_OBJECTS_RELEASE
      IMPORTED_LINK_INTERFACE_LIBRARIES_RELEASE IMPORTED_LINK_DEPENDENT_LIBRARIES_RELEASE
      IMPORTED_OBJECTS IMPORTED_OBJECTS_DEBUG INTERFACE_SOURCES INTERFACE_LINK_DEPENDS)
    get_target_property(value "${target}" "${property}")
    if(value AND NOT value STREQUAL "$<$<CONFIG:Debug>:>")
      message(FATAL_ERROR "Customer dependency boundary rejects Crypto ${property}: ${value}")
    endif()
  endforeach()
  get_target_property(directories "${target}" INTERFACE_LINK_DIRECTORIES)
  if(directories AND NOT (target STREQUAL "OpenSSL::Crypto" AND
      directories STREQUAL "$<$<CONFIG:Debug>:${openssl_PACKAGE_FOLDER_DEBUG}/lib>"))
    message(FATAL_ERROR "Customer dependency boundary rejects Crypto link directories")
  endif()
  set(result "")
  foreach(property LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
    get_target_property(links "${target}" "${property}")
    if(links)
      # Only the generator's simple Debug wrappers are supported. This operates
      # on the complete string so semicolon-separated Linux system leaves stay
      # within the matched wrapper. Nested/unknown expressions fail below.
      string(REGEX REPLACE "\\$<\\$<CONFIG:Debug>:([^$<>]*)>" "\\1" links "${links}")
      list(APPEND result ${links})
    endif()
  endforeach()
  set("${output}" "${result}" PARENT_SCOPE)
endfunction()

# Traverse both implementation and interface dependencies, including static
# libraries' $<LINK_ONLY:...> edges. New customer dependencies need review here.
function(akavion_check_customer_boundary root)
  set(allowed akavion_cpp_runtime akavion_cpp_protocol akavion_cpp_options glaze::glaze
    OpenSSL::Crypto CONAN_LIB::openssl_OpenSSL_Crypto_crypto_DEBUG
    openssl_OpenSSL_Crypto_DEPS_TARGET)
  set(pending "${root}")
  set(visited "")
  while(pending)
    list(POP_FRONT pending target)
    if(target IN_LIST visited)
      continue()
    endif()
    list(APPEND visited "${target}")
    if(NOT target IN_LIST allowed)
      message(FATAL_ERROR "Customer dependency boundary rejects: ${target}")
    endif()
    if(target STREQUAL "OpenSSL::Crypto" OR
        target STREQUAL "CONAN_LIB::openssl_OpenSSL_Crypto_crypto_DEBUG" OR
        target STREQUAL "openssl_OpenSSL_Crypto_DEPS_TARGET")
      akavion_crypto_links("${target}" crypto_links)
      foreach(dependency IN LISTS crypto_links)
        if(NOT TARGET "${dependency}" AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
            target STREQUAL "openssl_OpenSSL_Crypto_DEPS_TARGET" AND
            dependency MATCHES "^(dl|rt|pthread)$")
          # Bare, reviewed OS linker leaves, never product targets or packages.
          continue()
        endif()
        if(NOT TARGET "${dependency}")
          message(FATAL_ERROR "Unreviewed customer Crypto link expression: ${dependency}")
        endif()
        if(NOT ((target STREQUAL "OpenSSL::Crypto" AND
            dependency STREQUAL "CONAN_LIB::openssl_OpenSSL_Crypto_crypto_DEBUG") OR
            (target STREQUAL "CONAN_LIB::openssl_OpenSSL_Crypto_crypto_DEBUG" AND
            dependency STREQUAL "openssl_OpenSSL_Crypto_DEPS_TARGET")))
          message(FATAL_ERROR "Customer dependency boundary rejects: ${dependency}")
        endif()
        list(APPEND pending "${dependency}")
      endforeach()
      continue()
    endif()
    foreach(property LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
      get_target_property(links "${target}" "${property}")
      if(NOT links)
        continue()
      endif()
      foreach(link IN LISTS links)
        string(REGEX REPLACE "^\\$<LINK_ONLY:(.*)>$" "\\1" dependency "${link}")
        # Conan's imported Glaze target contains package-internal generated edges.
        # Its pinned library graph is separately allowlisted before installation.
        if(target STREQUAL "glaze::glaze")
          continue()
        endif()
        if(NOT TARGET "${dependency}")
          message(FATAL_ERROR "Unreviewed customer link expression: ${link}")
        endif()
        list(APPEND pending "${dependency}")
      endforeach()
    endforeach()
  endwhile()
endfunction()
