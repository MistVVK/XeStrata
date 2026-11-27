# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
# cmake/StrataDeviceLinkCache.cmake - run as a script (cmake -P) at build time around one SYCL device link
# (STRATA_DEVICE_LINK_CACHE, CMakeLists.txt): `cmake -DDIR=<cache> -DNAME=<name> -DTOOLKEY=<key> -DOUT=<output>
# -P StrataDeviceLinkCache.cmake -- <the link's command>`.  The output of a link whose inputs were all the same is
# taken from DIR instead of linked again; else the link runs and its output is kept there, in place of the name's
# earlier one (as tools/package/reuse.sh keeps intel/llvm).
#
# The key hashes what decides the output: this file's version, TOOLKEY (the toolchain's programs and device
# libraries, CUDA's and ROCm's: CMakeLists.txt) and the command in order, every argument that names a file replaced
# by the file's SHA-256 (the objects; the output's own name and the link's jobs, which do not change it, left out).
cmake_minimum_required(VERSION 3.21)
set(_version 1)   # change it to leave every kept output behind (a change to what the key takes in)
foreach(var DIR NAME TOOLKEY OUT)
  if(NOT ${var})
    message(FATAL_ERROR "StrataDeviceLinkCache.cmake: ${var} not given")
  endif()
endforeach()
set(_cmd "")
set(_after FALSE)
set(_idx 0)
while(_idx LESS CMAKE_ARGC)
  if(_after)
    list(APPEND _cmd "${CMAKE_ARGV${_idx}}")
  elseif(CMAKE_ARGV${_idx} STREQUAL "--")
    set(_after TRUE)
  endif()
  math(EXPR _idx "${_idx} + 1")
endwhile()
if(NOT _cmd)
  message(FATAL_ERROR "StrataDeviceLinkCache.cmake: no command after --")
endif()

set(_text "strata-device-link ${_version}\n${TOOLKEY}\n")
set(_prev "")
foreach(arg IN LISTS _cmd)
  if(_prev STREQUAL "-o" OR arg MATCHES "^-fsycl-max-parallel-link-jobs=")
    string(APPEND _text "<out or jobs>\n")
  elseif(NOT arg STREQUAL "-o" AND NOT IS_DIRECTORY "${arg}" AND EXISTS "${arg}")
    file(SHA256 "${arg}" _hash)
    string(APPEND _text "<file ${_hash}>\n")
  elseif(NOT arg STREQUAL "-o")
    string(APPEND _text "${arg}\n")
  endif()
  set(_prev "${arg}")
endforeach()
string(SHA256 _key "${_text}")
string(SUBSTRING "${_key}" 0 16 _key)
set(_kept "${DIR}/${NAME}.key-${_key}.o")

if(EXISTS "${_kept}")
  configure_file("${_kept}" "${OUT}" COPYONLY)
  message(STATUS "SYCL device code ${NAME}: reused (${_key})")
  return()
endif()
execute_process(COMMAND ${_cmd} RESULT_VARIABLE _rc)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "SYCL device code ${NAME}: the link failed (${_rc})")
endif()
configure_file("${OUT}" "${_kept}.part" COPYONLY)
file(GLOB _earlier "${DIR}/${NAME}.key-*.o")
if(_earlier)
  file(REMOVE ${_earlier})
endif()
file(RENAME "${_kept}.part" "${_kept}")
message(STATUS "SYCL device code ${NAME}: linked and kept (${_key})")
