# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
#
# The Debian package's data.tar.zst at zstd level 19 (CPACK_POST_BUILD_SCRIPTS, cmake/packaging.cmake).
#
# The Debian generator compresses at libarchive's zstd default, level 3, and CPack has no variable for the level: a
# CPACK_DEBIAN_COMPRESSION_LEVEL, CPACK_COMPRESSION_LEVEL or CPACK_DEBIAN_ZSTD_COMPRESSION_LEVEL leaves the frame at
# level 3's 2 MB window (checked with cmake 4.2.3, 2026-11-27).  The rpm's payload is zstd-19
# (CPACK_RPM_SPEC_MORE_DEFINE, cmake/packaging.cmake), so the deb is built again here by dpkg-deb at 19, from the
# files the generator installed (the same files, control and md5sums; dpkg-deb writes the archive and its zstd is
# threaded).
if(NOT CPACK_GENERATOR STREQUAL "DEB")
  return()
endif()
# CPACK_PACKAGE_FILES: the files the generators wrote (CPACK_OUTPUT_FILE_PATH is where CPack moves them after this)
find_program(_strata_dpkg_deb dpkg-deb)
if(NOT _strata_dpkg_deb)
  message(FATAL_ERROR "packaging.cmake: the deb's zstd level 19 needs dpkg-deb (Debian/Ubuntu's dpkg)")
endif()
foreach(strata_deb_file IN LISTS CPACK_PACKAGE_FILES)
  if(NOT strata_deb_file MATCHES "\\.deb$")
    continue()
  endif()
  get_filename_component(_strata_deb_dir "${strata_deb_file}" DIRECTORY)
  set(_strata_deb_tree "${_strata_deb_dir}/deb-zstd19-root")
  file(REMOVE_RECURSE "${_strata_deb_tree}")
  execute_process(COMMAND "${_strata_dpkg_deb}" -R "${strata_deb_file}" "${_strata_deb_tree}"
                  RESULT_VARIABLE _strata_deb_result)
  if(NOT _strata_deb_result EQUAL 0)
    message(FATAL_ERROR "packaging.cmake: dpkg-deb -R ${strata_deb_file} failed (${_strata_deb_result})")
  endif()
  set(_strata_deb_new "${strata_deb_file}.zstd19")
  execute_process(COMMAND "${_strata_dpkg_deb}" -b --root-owner-group -Zzstd -z19 "${_strata_deb_tree}"
                          "${_strata_deb_new}"
                  RESULT_VARIABLE _strata_deb_result)
  if(NOT _strata_deb_result EQUAL 0)
    message(FATAL_ERROR "packaging.cmake: dpkg-deb -b at zstd 19 failed (${_strata_deb_result})")
  endif()
  file(REMOVE_RECURSE "${_strata_deb_tree}")
  file(RENAME "${_strata_deb_new}" "${strata_deb_file}")
  message(STATUS "CPack: ${strata_deb_file} at zstd level 19")
endforeach()
