# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

# The loader resolves these data imports before any SYCL image is registered. An executable cannot start with
# a same-named device library built from different device code, even if it never opens a GPU.
function(write_device_anchor)
  file(SHA256 "${device_object}" hash)
  string(SUBSTRING "${hash}" 0 16 hash)
  string(MAKE_C_IDENTIFIER "${device_lib}_${device_target}" id)
  set(anchor "xestrata_dev_${id}_${hash}")
  configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/sycl_device_anchor.cpp.in" "${source}" @ONLY)
  file(WRITE "${symbol_file}" "${anchor}\n")
endfunction()

## Write the imports of all anchors used by one static library.
function(write_device_refs)
  set(decls "")
  set(entries "")
  foreach(path IN LISTS symbols)
    file(STRINGS "${path}" anchor LIMIT_COUNT 1)
    string(APPEND decls "extern \"C\" XESTRATA_IMPORT const char ${anchor}[];\n")
    string(APPEND entries "    ${anchor},\n")
  endforeach()
  configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/sycl_device_refs.cpp.in" "${source}" @ONLY)
endfunction()

if(DEFINED device_object)
  write_device_anchor()
else()
  write_device_refs()
endif()
