# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
cmake_minimum_required(VERSION 3.24)
project(XeStrata LANGUAGES CXX)
if(NOT CMAKE_SYSTEM_NAME MATCHES "^(Linux|Windows)$")
  message(FATAL_ERROR "XeStrata builds for Linux and Windows")
endif()
set(STRATA_UPSTREAM_VERSION "0.2.23")
set(STRATA_UPSTREAM_COMMIT "a34979fc")
# XeStrata's version follows the upstream version it has integrated, marked "xe" so it is not taken for upstream's.
# XESTRATA_REVISION counts XeStrata's releases on that upstream version from 1, as a Debian revision does, and the
# version is <upstream>-<revision> everywhere: the version name (the tag, what the engine says) xe<upstream>-<revision>
# (xe0.1.43.1-1), the packages <upstream>-<revision> (rpm: Version and Release).  Before 2026-10-13 a later release
# took a fifth number instead (xe0.1.43.1 was 0.1.43's second), which upstream's own 0.1.43.1 then collided with.
set(XESTRATA_REVISION 3)
set(XESTRATA_VERSION "${STRATA_UPSTREAM_VERSION}-${XESTRATA_REVISION}")
set(STRATA_VERSION_NAME "xe${XESTRATA_VERSION}")
# The packages' version: an upstream pre-release (0.2.0-beta) with "~" for its "-" (0.2.0~beta), which deb and rpm
# sort before the release it leads to (0.2.0), so the release's package upgrades it.  The version name keeps the "-":
# a git tag cannot hold a "~".
string(REPLACE "-" "~" XESTRATA_PACKAGE_UPSTREAM "${STRATA_UPSTREAM_VERSION}")
add_compile_definitions(STRATA_VERSION="${STRATA_VERSION_NAME}"
  STRATA_BACKEND="xe" STRATA_UPSTREAM_VERSION="${STRATA_UPSTREAM_VERSION}"
  STRATA_UPSTREAM_COMMIT="${STRATA_UPSTREAM_COMMIT}")
# -DSTRATA_GEOMETRY=<name> / -DSTRATA_GEOMETRY_FILE=<path>: the model shape the Qwen3.8 engine's kernels are compiled
# for (include/strata/core/layout.hpp's kCompiledGeometry); the default is Flash-Next's header and adds no flag.
include(cmake/StrataGeometry.cmake)
# ggml's CPU backend for any AVX2 CPU (the default), or OFF for this machine's (-march=native).  On the B70 machines
# measured the two decode equally fast, and a native build can stop running when the CPU is changed (Strata's own
# AVX-512 kernels are per-file and chosen at run time either way).
option(STRATA_PORTABLE "ggml-cpu for any AVX2 CPU; OFF: -march=native" ON)
# The build's mode (AGENTS.md, "Free and non-free builds"), after the Debian archive's areas:
# - free: free software only, free enough for Debian main.  intel/llvm's DPC++ 7 or later (clang++ with
#   -fsycl; tools/intel_llvm_build.py builds it, or a distribution's package as new), for Intel GPUs.
# - contrib (the default): free software that needs non-free parts to build or run: intel/llvm with its CUDA target,
#   for NVIDIA GPUs as well (STRATA_CUDA_ARCHS), which needs NVIDIA's CUDA toolkit to build and its driver to run, and
#   oneMKL and cuBLAS for the dense products (through oneMath).
# Intel oneAPI's icpx is not taken (the contrib-icpx mode was removed on 2026-10-15): intel/llvm reaches every maker's
# GPUs.
set(STRATA_LICENSE contrib CACHE STRING "build mode: free or contrib")
set_property(CACHE STRATA_LICENSE PROPERTY STRINGS free contrib)
if(STRATA_LICENSE STREQUAL "contrib-icpx")
  message(FATAL_ERROR "STRATA_LICENSE=contrib-icpx: the contrib-icpx mode (Intel oneAPI's icpx) was removed; use "
                      "-DSTRATA_LICENSE=contrib (contrib-llvm: intel/llvm, "
                      "-DCMAKE_CXX_COMPILER=.tools/intel-llvm-contrib/install/bin/clang++ or "
                      ".tools/intel-llvm/install/bin/clang++), or -DSTRATA_LICENSE=free")
elseif(NOT STRATA_LICENSE MATCHES "^(free|contrib)$")
  message(FATAL_ERROR "STRATA_LICENSE=${STRATA_LICENSE}: free or contrib")
endif()
# The GPUs a contrib build makes code and links libraries for; "auto" (the default) takes this PC's cards, of every
# maker it has: an Intel card (on the PCI bus, from sysfs) wants the oneMKL backend, each NVIDIA card's compute
# capability (from nvidia-smi) its architecture and the cuBLAS backend.
# - STRATA_CUDA_ARCHS: NVIDIA architectures (contrib only), e.g. sm_89 for the RTX 40 series; empty: none
# - STRATA_ONEMKL: the oneMKL backend for Intel GPUs' dense products (contrib)
# - STRATA_HIP_ARCHS: AMD architectures, RDNA2 and later, e.g. gfx1200 for the RX 9060 XT (free and contrib: ROCm is
#   free software; cmake/StrataHip.cmake); auto: this PC's, from the kernel's KFD topology; rocblas: those the
#   distribution's rocBLAS has code for (a package's); empty: none
set(STRATA_CUDA_ARCHS auto CACHE STRING "NVIDIA architectures to build for, e.g. sm_89 (contrib); auto: this PC's")
set(STRATA_ONEMKL auto CACHE STRING "the oneMKL backend for Intel GPUs (contrib): ON, OFF or auto (this PC has one)")
set(STRATA_HIP_ARCHS auto CACHE STRING
    "AMD architectures to build for, e.g. gfx1200 (free, contrib); auto: this PC's; rocblas: those rocBLAS has")
set(STRATA_CUDA_PATH auto CACHE STRING
    "the CUDA toolkit for the NVIDIA code and cuBLAS (contrib), e.g. /usr/local/cuda-13.1; auto: the best one here")
set(STRATA_CUDA_PTX auto CACHE STRING
    "the PTX version of the NVIDIA code, e.g. 78 (CUDA 11.8's); auto: the CUDA toolkit's, or the driver's if older")
set(_strata_cuda_archs "${STRATA_CUDA_ARCHS}")
if(STRATA_CUDA_ARCHS STREQUAL "auto")
  set(_strata_cuda_archs "")
  find_program(STRATA_NVIDIA_SMI nvidia-smi)
  if(STRATA_LICENSE STREQUAL "contrib" AND STRATA_NVIDIA_SMI)
    execute_process(COMMAND ${STRATA_NVIDIA_SMI} --query-gpu=compute_cap --format=csv,noheader
                    OUTPUT_VARIABLE _strata_ccs RESULT_VARIABLE _strata_r ERROR_QUIET)
    if(_strata_r EQUAL 0)
      string(REGEX MATCHALL "[0-9]+\\.[0-9]+" _strata_ccs "${_strata_ccs}")
      foreach(cc IN LISTS _strata_ccs)
        string(REPLACE "." "" cc "${cc}")
        list(APPEND _strata_cuda_archs "sm_${cc}")
      endforeach()
      list(REMOVE_DUPLICATES _strata_cuda_archs)
    endif()
  endif()
endif()
include(cmake/StrataHip.cmake)
set(_strata_hip_archs "${STRATA_HIP_ARCHS}")
if(STRATA_HIP_ARCHS STREQUAL "auto")
  set(_strata_hip_archs "")
  strata_hip_detect(_strata_hip_found)
  # this PC's AMD GPUs the engine runs on; the others (an older integrated one, say) are left out
  foreach(arch IN LISTS _strata_hip_found)
    strata_hip_supported(${arch} ok)
    if(ok)
      list(APPEND _strata_hip_archs ${arch})
    else()
      message(STATUS "AMD GPU ${arch}: not RDNA2 or later, no code for it")
    endif()
  endforeach()
elseif(STRATA_HIP_ARCHS STREQUAL "rocblas")
  strata_hip_rocblas(_strata_hip_archs)
  if(NOT _strata_hip_archs)
    message(FATAL_ERROR "STRATA_HIP_ARCHS=rocblas: no rocBLAS with code for an RDNA2 or later AMD GPU is installed "
                        "(Fedora: rocblas-devel; Ubuntu: librocblas-dev)")
  endif()
endif()
set(_strata_onemkl "${STRATA_ONEMKL}")
if(STRATA_ONEMKL STREQUAL "auto")
  set(_strata_onemkl OFF)
  file(GLOB _strata_vendors /sys/class/drm/card*/device/vendor)
  foreach(vendor_file IN LISTS _strata_vendors)
    file(READ "${vendor_file}" _v)
    if(_v MATCHES "0x8086")
      set(_strata_onemkl ON)
    endif()
  endforeach()
endif()
if(STRATA_LICENSE STREQUAL "contrib")
  message(STATUS "contrib: NVIDIA architectures '${_strata_cuda_archs}', oneMKL backend ${_strata_onemkl}")
endif()
message(STATUS "AMD architectures '${_strata_hip_archs}'")

# upstream #3202: Windows hands a program its command line in the system's ANSI code page (cp1251 on a Russian Windows,
# cp1252 on an English one), but the engine reads every path as UTF-8 (the run configs and the server write UTF-8): a
# model folder with Cyrillic letters arrived as other bytes, or as "?", and did not open.  The manifest makes the
# process's ANSI code page UTF-8 (Windows 10 1903 and newer; older Windows ignores it), so the command line, fopen and
# std::ifstream take UTF-8.  lld-link merges it into the manifest it embeds (/MANIFESTINPUT).
function(strata_utf8_manifest target)
  if(WIN32)
    # a .manifest source reaches only MSVC's link: clang's GNU driver passes the file to lld-link itself
    set(manifest_path "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cmake/strata-utf8.manifest")
    target_link_options(${target} PRIVATE "LINKER:/MANIFESTINPUT:${manifest_path}")
  endif()
endfunction()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
# Windows' C runtime marks standard C functions (getenv, fopen, sscanf) deprecated in favour of its own _s versions
if(WIN32)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

option(STRATA_ENABLE_XE "Build the Intel Xe runtime and migrated kernels" ON)
# The test suite and the micro benchmarks live in tests/ and bench/micro/, which the published source leaves out.
set(_strata_tests_default OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro)
  set(_strata_tests_default ON)
endif()
option(STRATA_BUILD_TESTS "Build the test suite" ${_strata_tests_default})
option(STRATA_WERROR "Treat compiler warnings as errors" OFF)
# The deb and rpm packages (cmake/packaging.cmake; tools/package/build.sh builds them in a clean container)
option(STRATA_PACKAGE "install rules and CPack for the deb and rpm packages" OFF)

# Warnings live on an INTERFACE target the project's own code links, NOT in add_compile_options: applied
# globally they would also hit FetchContent'd Catch2, whose warnings are not this project's to fix.
add_library(strata_warnings INTERFACE)
target_compile_options(strata_warnings INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall>
  $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
if(STRATA_WERROR)
  target_compile_options(strata_warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Werror>)
endif()
# Sanitizers for the same code (the host side only; ggml and the SYCL device code are not instrumented), in a build
# folder of its own: they slow every run several times, and Intel SDE cannot run their binaries.
set(STRATA_SANITIZE "" CACHE STRING "sanitizers for the project's own host code, e.g. address,undefined (empty: none)")
if(STRATA_SANITIZE)
  target_compile_options(strata_warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=${STRATA_SANITIZE}> $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>
    # the SYCL device pass ignores -fsanitize (host-only instrumentation); do not let -Werror fail on that notice
    $<$<COMPILE_LANGUAGE:CXX>:-Wno-error=option-ignored>)
  target_link_options(strata_warnings INTERFACE -fsanitize=${STRATA_SANITIZE})
endif()

# ---- strata_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(strata_artifact INTERFACE)
target_include_directories(strata_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_artifact INTERFACE strata_warnings)

add_executable(strata-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(strata-gguf PRIVATE strata_artifact)

add_executable(strata-dequant src/artifact/dequant.cpp)
target_link_libraries(strata-dequant PRIVATE strata_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(strata-dequant PRIVATE STRATA_DEQUANT_SELFTEST)
if(STRATA_BUILD_TESTS)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_split_test tests/core/gguf_split_test.cpp)
  target_link_libraries(gguf_split_test PRIVATE strata_artifact)
  add_test(NAME gguf_split_test COMMAND gguf_split_test)
  add_executable(gguf_reader_test src/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE strata_artifact)
  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # a model's shape from its GGUF metadata, for each architecture the engine is being taught (synthetic GGUFs)
  add_executable(model_spec_test src/artifact/model_spec_test.cpp)
  target_link_libraries(model_spec_test PRIVATE strata_artifact)
  add_test(NAME model_spec_test COMMAND model_spec_test)
endif()

# ---- strata_plan ----------------------------------------------------------
# Also header-only.  A "planner" that hides state would be one whose decision is not inspectable, and the
# whole point of P1.S9 is that the decision is arithmetic you can check by hand.
option(STRATA_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)

add_library(strata_plan INTERFACE)
target_include_directories(strata_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_plan INTERFACE strata_warnings)

add_executable(strata-plan src/plan/plan_main.cpp)
target_link_libraries(strata-plan PRIVATE strata_plan)

# ---- host-only platform and n-gram reader ----------------------------------
# These never touched the GPU runtime; they sat inside the CUDA build only because their consumers did.
add_library(strata_platform STATIC src/platform/memory.cpp src/platform/direct_file.cpp src/platform/process.cpp
                                   src/platform/downgrade.cpp src/platform/io_priority.cpp src/platform/spin_wait.cpp
                                   src/platform/thread_name.cpp)
target_include_directories(strata_platform PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
find_package(Threads REQUIRED)
target_link_libraries(strata_platform PUBLIC strata_warnings Threads::Threads)

# A video's frames in and out through the ffmpeg and ffprobe commands (host only; not linked into the engine's
# start: a machine without ffmpeg runs everything but the video tools)
add_library(strata_video STATIC src/video/video_io.cpp)
target_link_libraries(strata_video PUBLIC strata_platform)
add_executable(strata-video-probe src/video/video_probe.cpp)
target_link_libraries(strata-video-probe PRIVATE strata_video)

# `ngram.cpp` is the PLE hash and table geometry the GPU PLE block will share with the reader.
add_library(strata_ngram STATIC src/kernels/ngram.cpp src/ngram/ple_reader.cpp)
target_link_libraries(strata_ngram PUBLIC strata_platform strata_artifact)

# Plan v0.3 P0.1: working-set lock of a host region (CPU only).
if(STRATA_BUILD_TESTS)
  add_executable(direct_file_async_test tests/platform/direct_file_async.cpp)
  target_link_libraries(direct_file_async_test PRIVATE strata_platform)
  add_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  # --aux-cpus: the CPU-set derivation (pure) and the placement of live threads; header-only, no GPU
  add_executable(aux_cpus_test tests/platform/aux_cpus_test.cpp)
  target_link_libraries(aux_cpus_test PRIVATE strata_platform)
  add_test(NAME aux_cpus_test COMMAND aux_cpus_test)
  # STRATA_PREFILL_TIMING: a mark in the phase already running is not recorded (upstream #4006); header-only, no GPU
  add_executable(timer_marks_test tests/prefill/timer_marks_test.cpp)
  target_include_directories(timer_marks_test PRIVATE include)
  add_test(NAME timer_marks_test COMMAND timer_marks_test)
  # #4590 (upstream): the penalty window is the reply's own tokens (XESTRATA_PENALTY_PROMPT=1: prompt + reply);
  # header-only, no GPU
  add_executable(penalty_window_test src/kernels/penalty_window_test.cpp)
  target_include_directories(penalty_window_test PRIVATE include)
  add_test(NAME penalty_window_test COMMAND penalty_window_test)
  # --batch slots keep their request's penalties and logit bias: the per-row histories of a batch window (upstream
  # 2678c9732); header-only, no GPU
  add_executable(slot_history_test src/kernels/slot_history_test.cpp)
  target_include_directories(slot_history_test PRIVATE include)
  add_test(NAME slot_history_test COMMAND slot_history_test)
  # upstream b89bf5947: an engine started at Low disk priority goes back to Normal (Windows; else it skips)
  add_executable(io_priority_test tests/platform/io_priority_test.cpp)
  target_link_libraries(io_priority_test PRIVATE strata_platform)
  add_test(NAME io_priority_test COMMAND io_priority_test)
  set_tests_properties(io_priority_test PROPERTIES SKIP_RETURN_CODE 77)
  # when the default CPU prefill share is armed (#1595, the host's memory): header-only rules, no GPU
  add_executable(share_rules_test tests/prefill/share_rules_test.cpp)
  target_include_directories(share_rules_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME share_rules_test COMMAND share_rules_test)
  # AMD on Linux: how long the driver paused this process's GPU work (a fake KFD tree; the stall report's line)
  add_executable(gpu_pause_time_test tests/core/gpu_pause_time_test.cpp)
  target_include_directories(gpu_pause_time_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME gpu_pause_time_test COMMAND gpu_pause_time_test)
  # 3-tier NVMe streaming primitives (TwoPriorityExpertScheduler, MoeWavePlan, VramCopybackQueue, IdlePreloader,
  # RouterLookahead v2; upstream 1f6bd2d34b): header-only, no GPU
  add_executable(ssd_stream_test tests/core/ssd_stream_test.cpp)
  target_include_directories(ssd_stream_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(ssd_stream_test PRIVATE strata_warnings Threads::Threads)
  add_test(NAME ssd_stream_test COMMAND ssd_stream_test)
  # #3702 (upstream): which captured window graph to free first under VRAM pressure; header-only, no GPU
  add_executable(window_evict_test src/core/window_evict_test.cpp)
  target_include_directories(window_evict_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(window_evict_test PRIVATE strata_warnings)
  add_test(NAME window_evict_test COMMAND window_evict_test)
  # upstream 8c2afbc2bf: releasing copied-out mmap ranges drops them from RSS while keeping neighbour pages
  add_executable(mapped_pages_test tests/core/mapped_pages_test.cpp)
  target_include_directories(mapped_pages_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mapped_pages_test PRIVATE strata_warnings)
  add_test(NAME mapped_pages_test COMMAND mapped_pages_test)
  # chunk-exact VMM KV pool admission (header-only, no GPU)
  add_executable(kv_admission_test tests/core/kv_admission_test.cpp)
  target_include_directories(kv_admission_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(kv_admission_test PRIVATE strata_warnings)
  add_test(NAME kv_admission_test COMMAND kv_admission_test)
  # QSA indexer L2 query tiling and split-WG top-k planner (header-only, no GPU)
  add_executable(qsa_tiling_test tests/core/qsa_tiling_test.cpp)
  target_include_directories(qsa_tiling_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qsa_tiling_test PRIVATE strata_warnings)
  add_test(NAME qsa_tiling_test COMMAND qsa_tiling_test)
  # BF16 attention-sink buffer geometry (header-only, no GPU)
  add_executable(kv_sink_test tests/core/kv_sink_test.cpp)
  target_include_directories(kv_sink_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(kv_sink_test PRIVATE strata_warnings)
  add_test(NAME kv_sink_test COMMAND kv_sink_test)
endif()

add_executable(platform_memory_test src/platform/memory_test.cpp)
target_link_libraries(platform_memory_test PRIVATE strata_platform)
add_test(NAME platform_memory_test COMMAND platform_memory_test)
# the opt-out from the kernel's automatic NUMA balancing (upstream 87c9821bb1): header-only, no GPU
add_executable(numa_balancing_test src/platform/numa_balancing_test.cpp)
target_include_directories(numa_balancing_test PRIVATE include)
add_test(NAME numa_balancing_test COMMAND numa_balancing_test)
set_tests_properties(platform_memory_test PROPERTIES SKIP_RETURN_CODE 77)   # ulimit -l below the region

# Plan v0.3 P2: the n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
add_executable(ple_reader_test src/ngram/ple_reader_test.cpp)
target_link_libraries(ple_reader_test PRIVATE strata_ngram)
add_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)
# its keep-alive checks time a thread by sleeps, which other tests' load delays: alone under `ctest -j`
set_tests_properties(ple_reader_selftest PROPERTIES RUN_SERIAL ON)

# ---- Intel Xe foundation --------------------------------------------------
if(STRATA_ENABLE_XE)
  include(CheckCXXSourceCompiles)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(FATAL_ERROR "Intel oneAPI's icpx is not taken (the contrib-icpx mode was removed): configure with "
                        "intel/llvm's DPC++ 7 or later (tools/intel_llvm_build.py; "
                        "-DCMAKE_CXX_COMPILER=.tools/intel-llvm/install/bin/clang++, --contrib for NVIDIA GPUs)")
  else()
    # intel/llvm 7 or later, whose SYCL runtime is libsycl 9 (Ubuntu 26.04's dpclang++ 6.2 has libsycl 8 and gives the
    # Arc Pro B70 no XMX): one compiler line for every build with intel/llvm
    set(CMAKE_REQUIRED_FLAGS -fsycl)
    check_cxx_source_compiles("#include <sycl/sycl.hpp>\nint main() { return 0; }" STRATA_HAVE_SYCL)
    check_cxx_source_compiles(
      "#include <sycl/sycl.hpp>\n#if __LIBSYCL_MAJOR_VERSION < 9\n#error old\n#endif\nint main() {}" STRATA_HAVE_SYCL9)
    unset(CMAKE_REQUIRED_FLAGS)
    if(NOT STRATA_HAVE_SYCL OR NOT STRATA_HAVE_SYCL9)
      message(FATAL_ERROR "The Xe backend needs intel/llvm's DPC++ 7 or later (libsycl 9): build it with "
                          "tools/intel_llvm_build.py and configure with "
                          "-DCMAKE_CXX_COMPILER=.tools/intel-llvm/install/bin/clang++")
    endif()
  endif()
  # The device targets: SPIR-V for Intel GPUs (compiled when the program starts), and with STRATA_CUDA_ARCHS and
  # STRATA_HIP_ARCHS each NVIDIA and AMD architecture's code.  Without them no -fsycl-targets: the compiler's default,
  # SPIR-V alone.
  set(_strata_sycl_targets "")
  set(_strata_sycl_host_list spir64)
  set(_strata_cuda_targets "")
  set(_strata_cuda_opts "")
  set(_strata_hip_targets "")
  set(_strata_hip_opts "")
  set(_strata_sycl_opts "")
  if(_strata_cuda_archs)
    if(NOT STRATA_LICENSE STREQUAL "contrib")
      message(FATAL_ERROR "STRATA_CUDA_ARCHS needs NVIDIA's CUDA toolkit, which is not free software: "
                          "-DSTRATA_LICENSE=contrib")
    endif()
    # intel/llvm 7.1.1's SYCL runtime hands every NVIDIA GPU the first NVIDIA image it finds, whatever its
    # architecture; tools/intel_llvm_build.py's fix cuda-select-binary-2 (recorded in the install's XESTRATA.json) makes
    # it take the highest one the GPU runs.  A lower architecture's code runs on a newer GPU (the driver compiles its
    # PTX), so without the fix "auto" builds one architecture, the oldest of this PC's NVIDIA GPUs.
    get_filename_component(_strata_sycl_root "${CMAKE_CXX_COMPILER}" DIRECTORY)
    set(_strata_select_binary OFF)
    if(EXISTS "${_strata_sycl_root}/../XESTRATA.json")
      file(READ "${_strata_sycl_root}/../XESTRATA.json" _strata_record)
      if(_strata_record MATCHES "\"cuda-select-binary-2\"")
        set(_strata_select_binary ON)
      endif()
    endif()
    # the CUDA toolkit (of those on this PC, the one that builds code for the most GPUs: cmake/StrataCuda.cmake) and
    # the code it builds for each GPU
    include(cmake/StrataCuda.cmake)
    if(STRATA_CUDA_ARCHS STREQUAL "auto")
      strata_cuda_choose("${_strata_cuda_archs}" OFF)
      if(_strata_select_binary)
        set(_strata_cuda_archs ${_strata_cuda_built})
        message(STATUS "contrib: NVIDIA code for ${_strata_cuda_archs}, each GPU runs the highest it can")
      else()
        list(SUBLIST _strata_cuda_built 0 1 _strata_cuda_archs)
        message(STATUS "contrib: NVIDIA code for ${_strata_cuda_archs}, the oldest of this PC's NVIDIA GPUs (the SYCL "
                       "runtime lacks tools/intel_llvm_build.py's fix cuda-select-binary-2)")
      endif()
    else()
      strata_cuda_choose("${_strata_cuda_archs}" ON)
      if(_strata_cuda_archs MATCHES ";" AND NOT _strata_select_binary)
        message(WARNING "STRATA_CUDA_ARCHS=${_strata_cuda_archs}: this SYCL runtime runs the first NVIDIA image it "
                        "finds on every NVIDIA GPU (tools/intel_llvm_build.py --contrib fixes it)")
      endif()
    endif()
    set(_strata_sycl_targets spir64)
    set(_strata_generic_opts "")
    foreach(arch IN LISTS _strata_cuda_archs)
      if(arch STREQUAL _strata_cuda_generic)          # no SYCL name for it (sm_120): the generic NVIDIA target
        list(APPEND _strata_cuda_targets nvptx64-nvidia-cuda)
        set(_strata_generic_opts -Xsycl-target-backend=nvptx64-nvidia-cuda --cuda-gpu-arch=${arch})
      else()
        list(APPEND _strata_cuda_targets nvidia_gpu_${arch})
      endif()
    endforeach()
    list(APPEND _strata_sycl_targets ${_strata_cuda_targets})
    set(_strata_cuda_base_opts ${_strata_cuda_opts})  # oneMath's backend: the toolkit and PTX, its own architecture
    list(APPEND _strata_cuda_opts ${_strata_generic_opts})
    string(JOIN " " _strata_cuda_str ${_strata_cuda_opts})
    string(MD5 _strata_ckey "${_strata_sycl_targets} ${_strata_cuda_str}")
    list(JOIN _strata_sycl_targets "," _strata_sycl_targets)
    strata_try_compile_defs("${_strata_cuda_opts}" _strata_cuda_req)   # a command line: a toolkit path's space quoted
    string(JOIN " " _strata_cuda_req ${_strata_cuda_req})
    set(CMAKE_REQUIRED_FLAGS "-fsycl -fsycl-targets=${_strata_sycl_targets} ${_strata_cuda_req}")
    check_cxx_source_compiles("#include <sycl/sycl.hpp>\nint main() { sycl::queue q; q.single_task([] {}); }"
                              STRATA_HAVE_SYCL_CUDA_${_strata_ckey})
    unset(CMAKE_REQUIRED_FLAGS)
    if(NOT STRATA_HAVE_SYCL_CUDA_${_strata_ckey})
      message(FATAL_ERROR "STRATA_CUDA_ARCHS=${_strata_cuda_archs}: the SYCL compiler does not build for these NVIDIA "
                          "targets (intel/llvm built with CUDA: tools/intel_llvm_build.py --contrib; NVIDIA's CUDA "
                          "toolkit)")
    endif()
    set(_strata_sycl_opts ${_strata_cuda_opts})
  endif()
  if(_strata_hip_archs)
    strata_hip_choose("${_strata_hip_archs}" _strata_hip_targets _strata_hip_opts)
    list(APPEND _strata_sycl_host_list ${_strata_hip_targets})
    list(APPEND _strata_sycl_opts ${_strata_hip_opts})
  endif()
  # Separate host + SPIR-V/AMD compilation from NVIDIA device compilation so that SPIR-V and AMD objects (and their
  # device links) are invariant to CUDA targets/toolkit versions, and NVIDIA device compilation runs in parallel.
  set(_strata_sycl_host_compile_opts "")
  if(_strata_hip_archs)
    list(JOIN _strata_sycl_host_list "," _strata_sycl_host_csv)
    set(_strata_sycl_host_compile_opts "-fsycl-targets=${_strata_sycl_host_csv}" ${_strata_hip_opts})
  endif()
  set(_strata_sycl_nv_compile_opts "")
  if(_strata_cuda_targets)
    list(JOIN _strata_cuda_targets "," _strata_cuda_csv)
    set(_strata_sycl_nv_compile_opts "-fsycl-targets=${_strata_cuda_csv}" ${_strata_cuda_opts})
  endif()
  set(_strata_device_split "")
  if(_strata_cuda_targets OR _strata_hip_targets)
    set(_strata_device_split spir64 ${_strata_hip_targets} ${_strata_cuda_targets})
  endif()
  add_library(strata_sycl INTERFACE)
  # CUDA divides and takes square roots with IEEE rounding by default; SYCL device code does not unless asked, and
  # quantize_act_parity sees the one-ulp difference in Q8_K's 1/iscale.
  target_compile_options(strata_sycl INTERFACE -fsycl -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
  set(_strata_cond_dev "$<NOT:$<BOOL:$<TARGET_PROPERTY:STRATA_NO_SYCL_DEVICE>>>")
  set(_strata_cond_nv_prop "$<BOOL:$<TARGET_PROPERTY:STRATA_SYCL_NVIDIA_ONLY>>")
  set(_strata_cond_host "$<AND:${_strata_cond_dev},$<NOT:${_strata_cond_nv_prop}>>")
  set(_strata_cond_nv "$<AND:${_strata_cond_dev},${_strata_cond_nv_prop}>")
  foreach(opt IN LISTS _strata_sycl_host_compile_opts)
    target_compile_options(strata_sycl INTERFACE "$<${_strata_cond_host}:${opt}>")
  endforeach()
  foreach(opt IN LISTS _strata_sycl_nv_compile_opts)
    target_compile_options(strata_sycl INTERFACE "$<${_strata_cond_nv}:${opt}>")
  endforeach()
  # SPV_KHR_integer_dot_product carries CUDA's __dp4a (src/kernels/xe/cuda_intrinsics.hpp); with several targets,
  # the translator's option names the SPIR-V one.
  set(_strata_spirv_translator -Xspirv-translator)
  if(_strata_device_split)
    set(_strata_spirv_translator -Xspirv-translator=spir64)
  endif()
  # The device code is linked once for each library and program, from its own objects (-fsycl-link, at the end of
  # this file), and the programs link without -fsycl.  A -fsycl link makes every target's code (SPIR-V, each NVIDIA and
  # AMD architecture) of all the objects it takes, the libraries' among them, so each of the 130-odd programs made
  # the kernels' code again: a contrib-llvm build with the tests spent most of its 15 minutes there, and a change to
  # one kernel file linked them all again.  The parts' images are separate (no SYCL_EXTERNAL, device_global or
  # specialization constant crosses them); a kernel two parts instantiate is in both, which the runtime takes.
  # One -fsycl-link runs its targets one after another (each its own chain of llvm-link, sycl-post-link and the
  # backend; only a target's images run side by side): a contrib package's strata_kernels took 2,194 s for its 18
  # targets, NVIDIA's 126-158 s each, AMD's 102-131 s, SPIR-V's 12 s (28 threads, fedora45 cuda13.5, 2026-11-27).  So
  # with several targets each is linked on its own (sycl-device/<target>.<sycl target>.o), the links side by side in
  # the job pool strata_device_link; the runtime picks a device's image among all those the program registered, as
  # it did within one link's.
  cmake_host_system_information(RESULT _strata_link_jobs QUERY NUMBER_OF_LOGICAL_CORES)
  cmake_host_system_information(RESULT _strata_mem QUERY TOTAL_PHYSICAL_MEMORY)
  set(_strata_sycl_device_link_base -fsycl -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
  # Split SPIR-V per kernel so Intel IGC only JIT-compiles kernels a run actually launches instead of a whole TU
  # (qsa_decode_attn_part3 alone bundled 424 kernels into one 13.5 MiB module taking ~73 s on one core).
  set(_strata_spirv_link -fsycl-device-code-split=per_kernel ${_strata_spirv_translator}
      --spirv-ext=+SPV_KHR_integer_dot_product)
  list(LENGTH _strata_device_split _strata_device_n)
  set(_strata_shard_pool_arg "")
  set(_strata_shard_link_jobs 1)
  if(_strata_device_n GREATER 1)
    # Links at once: one per 5 threads, each with 5 of them for its images, and no more than one per 8 GiB of memory
    # or one per target.  The links are CPU-bound side by side: strata_kernels' 18 on a 28-thread host (123 GiB,
    # 2026-11-27) took 1,105 s with 6 at once and 5 jobs each (12.6 GiB at the peak), 1,114 s with 9 and 3, 1,121 s
    # with 18 and 2 (22.9 GiB), 1,244 s with 15 and 2 (the last ones waited for a place, then ran on 2 threads),
    # against 2,194 s in one link.
    math(EXPR _strata_link_pool "(${_strata_link_jobs} + 4) / 5")
    math(EXPR _strata_mem_pool "${_strata_mem} / 8192")
    if(_strata_link_pool GREATER _strata_mem_pool)
      set(_strata_link_pool ${_strata_mem_pool})
    endif()
    if(_strata_link_pool LESS 1)
      set(_strata_link_pool 1)
    elseif(_strata_link_pool GREATER _strata_device_n)
      set(_strata_link_pool ${_strata_device_n})
    endif()
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS strata_device_link=${_strata_link_pool})
    math(EXPR _strata_link_jobs "(${_strata_link_jobs} + ${_strata_link_pool} - 1) / ${_strata_link_pool}")
    set(_strata_shard_pool_arg JOB_POOL strata_device_link)
    set(_strata_shard_link_jobs ${_strata_link_jobs})
  else()
    # Sharded SPIR-V per-kernel links run sycl-post-link and llvm-spirv across shards using the same ~5-thread
    # budget per link that saturated the 28-thread host above, so the heaviest shard still gets multiple threads.
    math(EXPR _strata_shard_pool "(${_strata_link_jobs} + 4) / 5")
    math(EXPR _strata_shard_mem_pool "${_strata_mem} / 4096")
    if(_strata_shard_pool GREATER _strata_shard_mem_pool)
      set(_strata_shard_pool ${_strata_shard_mem_pool})
    endif()
    if(_strata_shard_pool LESS 1)
      set(_strata_shard_pool 1)
    endif()
    math(EXPR _strata_shard_link_jobs "(${_strata_link_jobs} + ${_strata_shard_pool} - 1) / ${_strata_shard_pool}")
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS strata_spirv_shard=${_strata_shard_pool})
    set(_strata_shard_pool_arg JOB_POOL strata_spirv_shard)
  endif()
  set(_strata_sycl_device_link ${_strata_sycl_device_link_base} -fsycl-max-parallel-link-jobs=${_strata_link_jobs})
  # STRATA_DEVICE_LINK_CACHE (the packages' builds, tools/package/container.sh): each device link runs through
  # cmake/StrataDeviceLinkCache.cmake, which takes its output from that folder where everything that decides it is
  # the same as an earlier build's (the objects, the command, and the target family's toolchain programs and device
  # libraries), else links and keeps it there.  Keyed per target family (spir64, amd, nvidia) so CUDA toolkit
  # differences never invalidate spir64 or AMD device links across variants sharing one cache folder.
  set(STRATA_DEVICE_LINK_CACHE "" CACHE PATH
      "A folder keeping the SYCL device links' outputs for the next build (the packages'); empty: none")
  set(_strata_tool_key_spir64 "")
  set(_strata_tool_key_amd "")
  set(_strata_tool_key_nv "")
  if(STRATA_DEVICE_LINK_CACHE)
    # Hash a sorted list of toolchain files into a single SHA-256 key.
    function(strata_hash_tool_files files out_key)
      set(sorted ${files})
      list(SORT sorted)
      set(text "")
      foreach(item IN LISTS sorted)
        file(SHA256 "${item}" digest)
        string(APPEND text "${item} ${digest}\n")
      endforeach()
      string(SHA256 key "${text}")
      set(${out_key} "${key}" PARENT_SCOPE)
    endfunction()
    get_filename_component(_strata_tool_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
    file(GLOB_RECURSE _strata_bin_files LIST_DIRECTORIES false "${_strata_tool_bin}/*")
    file(GLOB_RECURSE _strata_bc_files LIST_DIRECTORIES false "${_strata_tool_bin}/../lib/*.bc")
    # opencl-aot is unused by spir64 JIT / AMD / NVIDIA device links and varies across CUDA-version builds.
    list(FILTER _strata_bin_files EXCLUDE REGEX "/opencl-aot(\\.exe)?$")
    set(_strata_bc_common ${_strata_bc_files})
    list(FILTER _strata_bc_common EXCLUDE REGEX "(nvptx64|amdgcn)")
    set(_strata_bc_amd ${_strata_bc_files})
    list(FILTER _strata_bc_amd EXCLUDE REGEX "nvptx64")
    set(_strata_bc_nv ${_strata_bc_files})
    list(FILTER _strata_bc_nv EXCLUDE REGEX "amdgcn")
    strata_hash_tool_files("${_strata_bin_files};${_strata_bc_common}" _strata_tool_key_spir64)
    set(_strata_rocm_files "")
    foreach(opt IN LISTS _strata_hip_opts)
      if(opt MATCHES "^--rocm-device-lib-path=(.*)$")
        file(GLOB_RECURSE _f LIST_DIRECTORIES false "${CMAKE_MATCH_1}/*.bc")
        list(APPEND _strata_rocm_files ${_f})
      endif()
    endforeach()
    strata_hash_tool_files("${_strata_bin_files};${_strata_bc_amd};${_strata_rocm_files}" _strata_tool_key_amd)
    set(_strata_cuda_files "")
    foreach(opt IN LISTS _strata_cuda_opts)
      if(opt MATCHES "^--cuda-path=(.*)$")
        file(GLOB_RECURSE _f LIST_DIRECTORIES false "${CMAKE_MATCH_1}/bin/ptxas*"
             "${CMAKE_MATCH_1}/bin/fatbinary*" "${CMAKE_MATCH_1}/nvvm/libdevice/*.bc")
        list(APPEND _strata_cuda_files ${_f})
      endif()
    endforeach()
    strata_hash_tool_files("${_strata_bin_files};${_strata_bc_nv};${_strata_cuda_files}" _strata_tool_key_nv)
    message(STATUS "SYCL device links kept in ${STRATA_DEVICE_LINK_CACHE} (spir64=${_strata_tool_key_spir64}, "
                   "amd=${_strata_tool_key_amd}, nv=${_strata_tool_key_nv})")
  endif()
  if(CMAKE_CXX_COMPILER_TARGET)
    list(APPEND _strata_sycl_device_link_base --target=${CMAKE_CXX_COMPILER_TARGET})
    list(APPEND _strata_sycl_device_link --target=${CMAKE_CXX_COMPILER_TARGET})
  endif()
  # the optimization and debug information the build asks of the code, as a -fsycl link took them from its flags
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _strata_build_type)
  separate_arguments(_strata_flags NATIVE_COMMAND "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_strata_build_type}}")
  foreach(flag IN LISTS _strata_flags)
    if(flag MATCHES "^-(O|g)")
      list(APPEND _strata_sycl_device_link_base ${flag})
      list(APPEND _strata_sycl_device_link ${flag})
    endif()
  endforeach()
  # The SYCL runtime that a -fsycl link adds: libsycl and its host library.  Windows: the runtime's import libraries,
  # in STRATA_SYCL_WINDOWS/lib, on the toolchain's library path.
  get_filename_component(_strata_sycl_lib "${CMAKE_CXX_COMPILER}" DIRECTORY)
  get_filename_component(_strata_sycl_lib "${_strata_sycl_lib}/../lib" ABSOLUTE)
  if(WIN32)
    target_link_libraries(strata_sycl INTERFACE sycl9 sycl-devicelib-host)
  else()
    target_link_libraries(strata_sycl INTERFACE ${_strata_sycl_lib}/libsycl.so
                          ${_strata_sycl_lib}/libsycl-devicelib-host.a)
    # The SYCL runtime's own libraries beside libsycl, for the linker to find what libsycl's libraries need: where
    # the system's Level Zero is new enough (Fedora 44), intel/llvm v7.2.0 builds UR's loader as a library of its
    # own, and ld.bfd warned at every link that the libumf it needs was not found.
    target_link_options(strata_sycl INTERFACE "LINKER:-rpath-link,${_strata_sycl_lib}")
  endif()

  add_library(strata_core STATIC src/core/device.cpp src/core/pinned.cpp src/core/gpu.cpp src/core/graph.cpp
                                 src/core/prefix_cache.cpp
                                 src/core/hip_arena.cpp src/core/stream_memop.cpp src/core/batch_copy.cpp
                                 src/core/weights.cpp src/core/layout.cpp src/core/link_probe.cpp
                                 src/core/peer_link.cpp src/core/split_predict.cpp src/core/split_role.cpp
                                 src/core/stdin_lines.cpp
                                 src/core/watchdog.cpp src/core/vram_profile.cpp src/core/vram_budget.cpp
                                 src/core/kernel_spill.cpp)
  target_include_directories(strata_core PUBLIC include)
  target_link_libraries(strata_core PUBLIC strata_sycl strata_warnings strata_plan strata_platform)
  if(NOT WIN32)
    target_link_libraries(strata_core PRIVATE ${CMAKE_DL_LIBS})
  endif()
  if(STRATA_LICENSE STREQUAL "contrib" AND _strata_cuda_archs)
    target_compile_definitions(strata_core PRIVATE STRATA_CUDA_MEMOP=1)
  endif()
  if(STRATA_LICENSE STREQUAL "contrib" AND _strata_cuda_archs AND NOT WIN32)
    target_compile_definitions(strata_core PRIVATE STRATA_NVML=1)
  endif()

  add_executable(strata-device src/core/device_main.cpp)
  strata_utf8_manifest(strata-device)
  target_link_libraries(strata-device PRIVATE strata_core strata_kernels_cpu)   # --cpu: the engine's CPU tests
  add_executable(strata-load src/core/load_main.cpp)
  target_link_libraries(strata-load PRIVATE strata_core)

  add_library(strata_kernels STATIC src/kernels/xe/elementwise.cpp src/kernels/xe/iq_kernels.cpp
                                    src/kernels/xe/native_mmvq.cpp src/kernels/xe/native_mmvq_wide.cpp
                                    src/kernels/xe/native_mmvq_wide2.cpp
                                    src/kernels/xe/rope.cpp
                                    src/kernels/xe/router.cpp src/kernels/xe/moe_route.cpp src/kernels/xe/bf16_gemv.cpp
                                    src/kernels/xe/quantize_act.cpp src/kernels/xe/qsa.cpp
                                    src/kernels/xe/kv_q8.cpp src/kernels/xe/kv_q4.cpp src/kernels/xe/kv_tcq.cpp
                                    src/kernels/xe/kv_i4r.cpp
                                    src/kernels/xe/qsa_decode_attn.cpp src/kernels/xe/kv_stream.cpp
                                    src/kernels/xe/qsa_decode_attn_part1.cpp src/kernels/xe/qsa_decode_attn_part2.cpp
                                    src/kernels/xe/qsa_decode_attn_part3.cpp
                                    src/kernels/xe/gdn.cpp src/kernels/xe/gr.cpp src/kernels/xe/fused_gr.cpp
                                    src/kernels/xe/cvec.cpp src/kernels/xe/verify_kernels.cpp
                                    src/kernels/xe/s_gemv.cpp src/kernels/xe/s2_gemv.cpp
                                    src/kernels/xe/shared_expert.cpp src/kernels/xe/sampler.cpp
                                    src/kernels/sampler_host.cpp
                                    src/kernels/xe/native_gdn.cpp src/kernels/xe/native_moe.cpp
                                    src/kernels/xe/fused_gdn.cpp src/kernels/xe/native_gdn_preprocess.cpp
                                    src/kernels/xe/yskn.cpp src/kernels/xe/yskn_mma.cpp
                                    src/kernels/xe/iqr.cpp src/kernels/xe/iqr_mma.cpp src/kernels/xe/iqr_moe.cpp
                                    src/kernels/xe/native_ple_postops.cpp src/kernels/xe/native_qsa.cpp
                                    src/kernels/xe/native_qsa_score.cpp src/kernels/xe/native_qsa_indexer.cpp
                                    src/kernels/xe/native_flash_attn.cpp src/kernels/xe/qsa_select.cpp
                                    src/kernels/xe/twindex.cpp
                                    src/kernels/xe/dspark_ops.cpp
                                    src/kernels/xe/loop_ops.cpp
                                    src/kernels/xe/flash_loop_adapter.cpp
                                    src/kernels/xe/relpos_attn.cpp
                                    src/kernels/xe/strata_experts.cpp
                                    src/kernels/xe/latent.cpp
                                    src/kernels/xe/dequant_bf16.cpp src/kernels/xe/ple.cpp
                                    src/kernels/xe/s2_expert_grouped.cpp
                                    src/kernels/xe/xmx_gemm.cpp src/kernels/xe/dp4a_gemm.cpp
                                    src/kernels/xe/mma_gemm.cpp src/kernels/xe/iq_mmq.cpp src/kernels/xe/prompt_attn.cpp
                                    src/kernels/xe/iq_mmq_part1.cpp src/kernels/xe/iq_mmq_part2.cpp
                                    src/kernels/xe/iq_mmq_part3.cpp src/kernels/xe/iq_mmq_part4.cpp
                                    src/kernels/xe/iq_mmq_part5.cpp src/kernels/xe/iq_mmq_part6.cpp
                                    src/kernels/xe/iq_mmq_part7.cpp src/kernels/xe/iq_mmq_part8.cpp
                                    src/kernels/xe/iq_mmq_part9.cpp src/kernels/xe/iq_mmq_part10.cpp
                                    src/kernels/xe/iq_mmq_part11.cpp src/kernels/xe/iq_mmq_part12.cpp
                                    src/kernels/xe/iq_mmq_part13.cpp src/kernels/xe/iq_mmq_part14.cpp
                                    src/kernels/xe/flash_attn.cpp src/kernels/xe/flash_attn_bwd.cpp
                                    src/kernels/xe/qsa_prompt_attn_esimd.cpp
                                    src/kernels/xe/flash_attn_i8.cpp
                                    src/kernels/xe/i8_gemm.cpp src/kernels/xe/rows_i8.cpp
                                    src/kernels/xe/fp8_gemm.cpp
                                    src/kernels/xe/sdpa_aotriton.cpp
                                    src/core/tune_cache.cpp src/kernels/xe/matrix_report.cpp src/kernels/xe/glm5.cpp
                                    src/kernels/xe/mamba2.cpp
                                    src/kernels/xe/ernie5_5.cpp
                                    src/kernels/xe/suzume.cpp
                                    src/kernels/xe/draft_head.cpp src/kernels/xe/dflash2.cpp
                                    src/kernels/xe/dfly2.cpp src/kernels/xe/shead.cpp
                                    src/kernels/xe/rad_ops.cpp)
  # Shard SPIR-V per-kernel device links so sycl-post-link runs in parallel across shards and single-file edits
  # relink only one shard instead of all ~95 kernel objects.
  set_target_properties(strata_kernels PROPERTIES STRATA_SPIRV_SHARDS 32)
  # Host-only CUDA runtime/library wrappers (cublasLt, cuDNN, CUTLASS images): kept out of strata_kernels so their
  # CUDA-version-specific headers and cubins never invalidate strata_kernels' SPIR-V / AMD ccache or device links.
  add_library(strata_kernels_cuda_host STATIC src/kernels/xe/cublaslt_gemm.cpp)
  set_target_properties(strata_kernels_cuda_host PROPERTIES STRATA_NO_SYCL_DEVICE ON)
  target_link_libraries(strata_kernels_cuda_host PUBLIC strata_core)
  target_link_libraries(strata_kernels PUBLIC strata_core strata_ngram strata_kernels_cuda_host)
  # plan v0.3 P6: llama.cpp's block layouts and codebook grids for the i-quant formats (MIT, third_party/main/ggml)
  target_include_directories(strata_kernels PRIVATE third_party/main/ggml)
  # Packed embeddings require separate multiply/add rounding; parity also checks signed zero.
  target_compile_options(strata_kernels PRIVATE -fno-fast-math -ffp-contract=off)
  # NVIDIA GPUs from sm_80 on (contrib-llvm): i8_gemm's product (int8 sums scaled into BF16) through CUTLASS
  # (BSD-3-Clause, header-only, the tag pinned here; third_party/main/cutlass), src/kernels/cuda/i8_gemm_cutlass.cu.
  # The SYCL compiler builds it as CUDA, never nvcc: the device side alone into each architecture's code, embedded in
  # the program (i8_gemm_cutlass_images.cpp) and loaded through NVIDIA's driver; the host side alone into the
  # kernel's parameters, with no CUDA runtime to link.  The CUDA headers are the toolkit's (on Windows the cross
  # build's) ahead of a distribution's in /usr/include, and CUTLASS reads their version from the macros nvcc defines, as
  # its own CMake gives clang (without them its tensor-op instructions compile to nothing).
  if(_strata_cuda_archs AND STRATA_LICENSE STREQUAL "contrib")
    set(_strata_cutlass_sm "")
    foreach(arch IN LISTS _strata_cuda_archs)
      if(arch MATCHES "^sm_([0-9]+)" AND CMAKE_MATCH_1 GREATER_EQUAL 80)
        list(APPEND _strata_cutlass_sm ${CMAKE_MATCH_1})
      endif()
    endforeach()
    set(_strata_cutlass_inc "${_strata_cuda_root}/include")
    if(WIN32 AND EXISTS "${STRATA_CUDA_WINDOWS_LIBS}/include/cuda.h")
      set(_strata_cutlass_inc "${STRATA_CUDA_WINDOWS_LIBS}/include")
    endif()
    set(_strata_cutlass_ver "")
    if(EXISTS "${_strata_cutlass_inc}/cuda.h")
      file(STRINGS "${_strata_cutlass_inc}/cuda.h" _strata_cutlass_ver REGEX "^#define CUDA_VERSION [0-9]+")
    endif()
    if(_strata_cutlass_sm AND _strata_cutlass_ver MATCHES "([0-9]+)$")
      math(EXPR _strata_cutlass_major "${CMAKE_MATCH_1} / 1000")
      math(EXPR _strata_cutlass_minor "(${CMAKE_MATCH_1} % 1000) / 10")
      include(FetchContent)
      FetchContent_Populate(strata_cutlass QUIET
        URL https://github.com/NVIDIA/cutlass/archive/refs/tags/v4.9.0.tar.gz
        URL_HASH SHA256=9d64fe4f29d02b040ee43907b20710e2951c75a9e42c0353fff3428d160ed3a5
        DOWNLOAD_EXTRACT_TIMESTAMP FALSE SOURCE_DIR ${CMAKE_BINARY_DIR}/_deps/strata_cutlass-src
        SUBBUILD_DIR ${CMAKE_BINARY_DIR}/_deps/strata_cutlass-subbuild)
      list(SORT _strata_cutlass_sm COMPARE NATURAL)
      list(GET _strata_cutlass_sm 0 _strata_cutlass_oldest)
      separate_arguments(_strata_cutlass_flags NATIVE_COMMAND "${CMAKE_CXX_FLAGS}")   # a cross build's roots
      if(CMAKE_CXX_COMPILER_TARGET)
        list(APPEND _strata_cutlass_flags --target=${CMAKE_CXX_COMPILER_TARGET})
      endif()
      if(WIN32)
        # MSVC's ABI: CUTLASS's 128-bit integers as clang's own, not MSVC's intrinsics (clang lacks _udiv128); and
        # libcu++ told the objects are COFF's in the device compile too, whose nvptx target says ELF (else it asks
        # alignments COFF does not take)
        list(APPEND _strata_cutlass_flags -DCUTLASS_UINT128_NATIVE -D_LIBCUDACXX_OBJECT_FORMAT_COFF=1)
        # and the C runtime the engine's other objects take (the DLL one, /MD: CMake adds it to its own compiles
        # alone), else lld-link refuses the mix (/failifmismatch RuntimeLibrary)
        list(APPEND _strata_cutlass_flags ${CMAKE_CXX_COMPILE_OPTIONS_MSVC_RUNTIME_LIBRARY_MultiThreadedDLL})
      else()
        list(APPEND _strata_cutlass_flags -fPIC)
      endif()
      list(APPEND _strata_cutlass_flags -x cuda ${_strata_cuda_base_opts} -std=c++17 -O3 -w -DNDEBUG
           -D__CUDACC_VER_MAJOR__=${_strata_cutlass_major} -D__CUDACC_VER_MINOR__=${_strata_cutlass_minor}
           -isystem ${_strata_cutlass_inc}/cccl)
      # a distribution's toolkit has its headers in the compiler's own /usr/include: named again with -isystem it moves
      # ahead of libstdc++'s, whose <cmath> then finds no <math.h> with #include_next (Ubuntu's CUDA 12.4)
      if(NOT _strata_cutlass_inc IN_LIST CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES)
        list(APPEND _strata_cutlass_flags -isystem ${_strata_cutlass_inc})
      endif()
      list(APPEND _strata_cutlass_flags -I${strata_cutlass_SOURCE_DIR}/include -I${CMAKE_SOURCE_DIR}/src/kernels/cuda)
      set(_strata_cutlass_src ${CMAKE_SOURCE_DIR}/src/kernels/cuda/i8_gemm_cutlass.cu)
      set(_strata_cutlass_hdr ${CMAKE_SOURCE_DIR}/src/kernels/cuda/i8_gemm_cutlass.hpp)
      set(_strata_cutlass_dir ${CMAKE_BINARY_DIR}/cutlass)
      file(MAKE_DIRECTORY ${_strata_cutlass_dir})
      # each architecture's code, and the oldest one's PTX for newer GPUs (their driver compiles it), written into
      # i8_gemm_cutlass_images.cpp by cmake/StrataEmbed.cmake
      set(_strata_cutlass_images "")
      set(_strata_cutlass_sms "")
      set(_strata_cutlass_ptx "")
      foreach(sm IN LISTS _strata_cutlass_sm ITEMS ptx)
        if(sm STREQUAL "ptx")
          set(_out ${_strata_cutlass_dir}/i8_gemm_sm_${_strata_cutlass_oldest}.ptx)
          set(_mode -S --cuda-gpu-arch=sm_${_strata_cutlass_oldest})
          list(APPEND _strata_cutlass_sms ${_strata_cutlass_oldest})
          list(APPEND _strata_cutlass_ptx true)
        else()
          set(_out ${_strata_cutlass_dir}/i8_gemm_sm_${sm}.cubin)
          set(_mode -c --cuda-gpu-arch=sm_${sm})
          list(APPEND _strata_cutlass_sms ${sm})
          list(APPEND _strata_cutlass_ptx false)
        endif()
        # the headers it includes in a depfile (CUTLASS's among them: a new CUTLASS compiles it again)
        add_custom_command(OUTPUT ${_out}
          COMMAND ${CMAKE_CXX_COMPILER} ${_strata_cutlass_flags} --cuda-device-only ${_mode} ${_strata_cutlass_src}
                  -o ${_out} -MD -MF ${_out}.d
          DEPENDS ${_strata_cutlass_src} ${_strata_cutlass_hdr} DEPFILE ${_out}.d
          COMMENT "CUTLASS's int8 product for NVIDIA ${sm}" VERBATIM)
        list(APPEND _strata_cutlass_images ${_out})
      endforeach()
      list(JOIN _strata_cutlass_images "," _strata_cutlass_list)
      list(JOIN _strata_cutlass_sms "," _strata_cutlass_sms)
      list(JOIN _strata_cutlass_ptx "," _strata_cutlass_ptx)
      add_custom_command(OUTPUT ${_strata_cutlass_dir}/i8_gemm_cutlass_images.cpp
        COMMAND ${CMAKE_COMMAND} -DOUT=${_strata_cutlass_dir}/i8_gemm_cutlass_images.cpp
                -DIMAGES=${_strata_cutlass_list} -DSMS=${_strata_cutlass_sms} -DPTXS=${_strata_cutlass_ptx}
                -P ${CMAKE_SOURCE_DIR}/cmake/StrataEmbed.cmake
        DEPENDS ${_strata_cutlass_images} ${CMAKE_SOURCE_DIR}/cmake/StrataEmbed.cmake
        COMMENT "CUTLASS's int8 product: its code into the program" VERBATIM)
      set(_strata_cutlass_host ${_strata_cutlass_dir}/i8_gemm_cutlass_host${CMAKE_CXX_OUTPUT_EXTENSION})
      add_custom_command(OUTPUT ${_strata_cutlass_host}
        COMMAND ${CMAKE_CXX_COMPILER} ${_strata_cutlass_flags} --cuda-host-only
                --cuda-gpu-arch=sm_${_strata_cutlass_oldest} -c ${_strata_cutlass_src} -o ${_strata_cutlass_host}
                -MD -MF ${_strata_cutlass_host}.d
        DEPENDS ${_strata_cutlass_src} ${_strata_cutlass_hdr} DEPFILE ${_strata_cutlass_host}.d
        COMMENT "CUTLASS's int8 product: its parameters" VERBATIM)
      target_sources(strata_kernels_cuda_host PRIVATE ${_strata_cutlass_dir}/i8_gemm_cutlass_images.cpp
                     ${_strata_cutlass_host})
      set_source_files_properties(${_strata_cutlass_host} PROPERTIES EXTERNAL_OBJECT ON GENERATED ON)
      target_include_directories(strata_kernels_cuda_host PRIVATE src/kernels/cuda)
      target_include_directories(strata_kernels PRIVATE src/kernels/cuda)
      set_property(SOURCE src/kernels/xe/i8_gemm.cpp APPEND PROPERTY COMPILE_DEFINITIONS STRATA_CUTLASS=1)
      set(_strata_cutlass ON)   # its license text goes with the packages
    endif()
  endif()

  # ---- strata_engine (P2.S5): the composed layer, the session loop, the expert sources and caches, the
  # verify window and the MTP drafter.  Host code over strata_core's GPU operations (strata/core/gpu.hpp).
  add_library(strata_engine STATIC src/core/layer.cpp src/core/session.cpp src/core/expert_source.cpp
                                   src/core/gguf_expert_source.cpp src/core/elastic_kv_ssd.cpp
                                   src/core/kv_split_decode.cpp src/core/conversation_arena.cpp
                                   src/core/remote_experts.cpp src/core/expert_cache.cpp
                                   src/core/startup_staging_pool.cpp src/core/native_head.cpp
                                   src/core/native_dense.cpp src/core/mix_loader.cpp
                                   src/core/verify.cpp src/core/moe_window.cpp
                                   src/core/latent.cpp
                                   src/core/plain_model.cpp src/core/plain_glm5.cpp src/core/plain_loop.cpp
                                   src/core/plain_model_ernie.cpp src/core/plain_model_suzume.cpp
                                   src/core/pcie_split.cpp src/core/pcie_auto.cpp
                                   src/artifact/yskn.cpp
                                   src/core/mtp.cpp src/core/dflash2.cpp src/core/dfly2.cpp src/core/dspark.cpp
                                   src/core/shead.cpp src/core/bdraft2.cpp src/core/bdraft2_runner.cpp
                                   src/core/rad_dflash2_runner.cpp
                                   src/core/conversation_snapshot.cpp
                                   src/core/conversation_state.cpp
                                   src/core/state_freeze.cpp
                                   src/core/twindex.cpp
                                   src/core/twindex_capture.cpp
                                   src/core/draft_ring_log.cpp
                                   src/core/conversation_memory.cpp src/core/conversation_disk.cpp
                                   src/core/host_range_lock.cpp
                                   src/core/conversation_file.cpp src/core/control_vector.cpp
                                   src/core/vmm.cpp src/core/draft_head.cpp
                                   src/core/grammar.cpp src/core/script_guard.cpp src/core/plain_cpu.cpp
                                   src/core/auto_pick.cpp
                                   src/artifact/strata_reader.cpp)
  target_include_directories(strata_engine PUBLIC include)
  # Inkling-2-Mini's .strata files' manifests are zstd frames (libzstd, free)
  find_library(STRATA_ZSTD_LIB zstd REQUIRED)
  target_link_libraries(strata_engine PRIVATE ${STRATA_ZSTD_LIB})
  if(WIN32 AND STRATA_ZSTD_LIB)
    # the Windows cross build keeps libzstd beside the SYCL install (zstd/{include,lib}); its header is not on the
    # toolchain's system paths, so derive the include from the library's own folder
    get_filename_component(_strata_zstd_libdir "${STRATA_ZSTD_LIB}" DIRECTORY)
    target_include_directories(strata_engine PRIVATE "${_strata_zstd_libdir}/../include")
  endif()
  # the dense Qwen3.5 forward on the CPU (--device cpu): AVX2 throughout, run only after PlainModel's cpu_avx2_ok()
  set_source_files_properties(src/core/plain_cpu.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  target_link_libraries(strata_engine PUBLIC strata_core strata_kernels strata_kernels_cpu strata_spec)
  # grammar-constrained decoding (src/core/grammar.cpp, --serve's grammar=): xgrammar (Apache-2.0) at a pinned release
  # and dlpack (Apache-2.0), the one header it reads, both checked by SHA-256.  Built here from xgrammar's C++ sources
  # alone: its own CMakeLists builds Python bindings and compiles with -flto.  OFF: the engine builds without it and
  # serve checks a structured reply after it is written, as before.
  option(STRATA_GRAMMAR "grammar-constrained decoding (xgrammar)" ON)
  set(STRATA_XGRAMMAR_SOURCE "" CACHE STRING
      "XGrammar's source archive (a local file or URL) to build from (empty: fetch the pinned release)")
  set(STRATA_DLPACK_SOURCE "" CACHE STRING
      "DLPack's source archive (a local file or URL) to build from (empty: fetch the pinned commit)")
  if(STRATA_GRAMMAR)
    include(FetchContent)
    if(STRATA_XGRAMMAR_SOURCE)
      set(_strata_xgrammar_url URL ${STRATA_XGRAMMAR_SOURCE})
    else()
      set(_strata_xgrammar_url
        URL https://github.com/mlc-ai/xgrammar/archive/refs/tags/v0.2.9.tar.gz
        URL_HASH SHA256=a653eb2b372d4efe1ed6677b0f2be61b7606196052cc88f4c77ae0ca48f307fb)
    endif()
    if(STRATA_DLPACK_SOURCE)
      set(_strata_dlpack_url URL ${STRATA_DLPACK_SOURCE})
    else()
      set(_strata_dlpack_url
        URL https://github.com/dmlc/dlpack/archive/bbd2f4d32427e548797929af08cfe2a9cbb3cf12.tar.gz
        URL_HASH SHA256=f5dcb30f8a3d1a41d48b5d5b3fe1631dfce11de76f9e7e5bd22c6dc75a758885)
    endif()
    FetchContent_Populate(strata_xgrammar QUIET ${_strata_xgrammar_url}
      DOWNLOAD_EXTRACT_TIMESTAMP FALSE SOURCE_DIR ${CMAKE_BINARY_DIR}/_deps/strata_xgrammar-src
      SUBBUILD_DIR ${CMAKE_BINARY_DIR}/_deps/strata_xgrammar-subbuild)
    FetchContent_Populate(strata_dlpack QUIET ${_strata_dlpack_url}
      DOWNLOAD_EXTRACT_TIMESTAMP FALSE SOURCE_DIR ${CMAKE_BINARY_DIR}/_deps/strata_dlpack-src
      SUBBUILD_DIR ${CMAKE_BINARY_DIR}/_deps/strata_dlpack-subbuild)
    file(GLOB_RECURSE _strata_xg_src ${strata_xgrammar_SOURCE_DIR}/cpp/*.cc)
    list(FILTER _strata_xg_src EXCLUDE REGEX "/cpp/tvm_ffi/")   # its Python bindings
    add_library(strata_xgrammar STATIC ${_strata_xg_src})
    target_include_directories(strata_xgrammar SYSTEM PUBLIC ${strata_xgrammar_SOURCE_DIR}/include
                               ${strata_xgrammar_SOURCE_DIR}/3rdparty/picojson ${strata_dlpack_SOURCE_DIR}/include)
    target_compile_definitions(strata_xgrammar PUBLIC XGRAMMAR_ENABLE_CPPTRACE=0)
    set_target_properties(strata_xgrammar PROPERTIES CXX_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
    target_compile_options(strata_xgrammar PRIVATE -w)   # another project's code: its warnings are not ours
    target_link_libraries(strata_engine PRIVATE strata_xgrammar)
    target_compile_definitions(strata_engine PRIVATE STRATA_GRAMMAR=1)
  endif()
  # c-blosc2 (libblosc2-dev; free, BSD-3), optional: --conversation-save-compress stores the saved conversations'
  # floating-point parts compressed.  Without it the engine builds and runs, and refuses that option.
  find_path(STRATA_BLOSC2_INCLUDE blosc2.h)
  find_library(STRATA_BLOSC2_LIB blosc2)
  if(STRATA_BLOSC2_INCLUDE AND STRATA_BLOSC2_LIB)
    target_include_directories(strata_engine PRIVATE ${STRATA_BLOSC2_INCLUDE})
    target_compile_definitions(strata_engine PRIVATE STRATA_HAVE_BLOSC2=1)
    target_link_libraries(strata_engine PRIVATE ${STRATA_BLOSC2_LIB})
    message(STATUS "XeStrata: c-blosc2 found: --conversation-save-compress available")
  else()
    message(STATUS "XeStrata: c-blosc2 not found (libblosc2-dev): --conversation-save-compress unavailable")
  endif()
  if(STRATA_BUILD_TESTS)
    # the .strata reader refuses bytes after its last section (a synthetic file; CPU only)
    add_executable(strata_reader_test src/artifact/strata_reader_test.cpp)
    target_link_libraries(strata_reader_test PRIVATE strata_engine)
    add_test(NAME strata_reader_test COMMAND strata_reader_test)
    # #477: the learned expert profile (--expert-profile-save): its order and make_profile.py's file format (CPU only)
    add_executable(expert_profile_save_test tests/core/expert_profile_save_test.cpp)
    target_link_libraries(expert_profile_save_test PRIVATE strata_engine)
    add_test(NAME expert_profile_save_test COMMAND expert_profile_save_test)
    set_tests_properties(expert_profile_save_test PROPERTIES TIMEOUT 60)
  endif()
  # the profile header's version is enforced: a version other than 1 is refused by its number (CPU only)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/expert_profile_version_test.cpp")
    enable_testing()
    add_executable(expert_profile_version_test tests/core/expert_profile_version_test.cpp)
    target_link_libraries(expert_profile_version_test PRIVATE strata_engine)
    add_test(NAME expert_profile_version_test COMMAND expert_profile_version_test)
    set_tests_properties(expert_profile_version_test PROPERTIES TIMEOUT 60)
  endif()
  if(STRATA_BUILD_TESTS)
    add_executable(coupled_draft_test src/core/coupled_draft_test.cpp)
    target_link_libraries(coupled_draft_test PRIVATE strata_engine)
    add_test(NAME coupled_draft_test COMMAND coupled_draft_test)
    # the DFlash2 drafter's kernels against CPU references (GPU; skipped without one)
    add_executable(dflash2_parity src/core/dflash2_parity.cpp)
    target_link_libraries(dflash2_parity PRIVATE strata_engine)
    add_test(NAME dflash2_parity COMMAND dflash2_parity)
    set_tests_properties(dflash2_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    # the ring log's rebuild against the original update (GPU, the real pack: dflash2_ring_test PACK)
    add_executable(dflash2_ring_test src/core/dflash2_ring_test.cpp)
    target_link_libraries(dflash2_ring_test PRIVATE strata_engine)
    add_executable(pinned_shared_test src/core/pinned_shared_test.cpp)
    target_link_libraries(pinned_shared_test PRIVATE strata_engine)
    add_test(NAME pinned_shared_test COMMAND pinned_shared_test)
    # #4677: the accepted rows a request commits are bounded to what it can emit (header-only, CPU)
    add_executable(serve_stop_bound_test tests/core/serve_stop_bound_test.cpp)
    target_include_directories(serve_stop_bound_test PRIVATE include)
    target_compile_features(serve_stop_bound_test PRIVATE cxx_std_17)
    add_test(NAME serve_stop_bound_test COMMAND serve_stop_bound_test)
    # the one rule every VRAM margin is sized by: the device's memory, its share, the caller's bounds (CPU only)
    add_executable(vram_room_test tests/core/vram_room_test.cpp)
    target_link_libraries(vram_room_test PRIVATE strata_engine)
    add_test(NAME vram_room_test COMMAND vram_room_test)
    set_tests_properties(vram_room_test PROPERTIES TIMEOUT 60)
    # the VRAM tier's plan every engine shares (expert_tier.hpp): the room, the layers' slots, the slots that fit the
    # memory read again, against the rule as PlainModel had it written out (CPU only)
    add_executable(expert_tier_plan_test tests/core/expert_tier_plan_test.cpp)
    target_link_libraries(expert_tier_plan_test PRIVATE strata_engine)
    add_test(NAME expert_tier_plan_test COMMAND expert_tier_plan_test)
    set_tests_properties(expert_tier_plan_test PROPERTIES TIMEOUT 60)
    add_executable(expert_tier_lecar_test tests/core/expert_tier_lecar_test.cpp)
    target_link_libraries(expert_tier_lecar_test PRIVATE strata_engine)
    add_test(NAME expert_tier_lecar_test COMMAND expert_tier_lecar_test)
    set_tests_properties(expert_tier_lecar_test PROPERTIES TIMEOUT 60)
    # the kernel releases whose drm/pagemap the SVM workaround catches: Ubuntu's 7.0.0 ABI 40 and later, nothing
    # else (CPU only)
    add_executable(svm_kernel_test tests/core/svm_kernel_test.cpp)
    target_link_libraries(svm_kernel_test PRIVATE strata_engine)
    add_test(NAME svm_kernel_test COMMAND svm_kernel_test)
    set_tests_properties(svm_kernel_test PROPERTIES TIMEOUT 60)
    # CUDA_CACHE_MAXSIZE default (4 GiB when unset, user value preserved; CPU only)
    add_executable(cuda_cache_test tests/core/cuda_cache_test.cpp)
    target_link_libraries(cuda_cache_test PRIVATE strata_engine)
    add_test(NAME cuda_cache_test COMMAND cuda_cache_test)
    set_tests_properties(cuda_cache_test PROPERTIES TIMEOUT 60)
    foreach(core_gpu_test expert_cache_per_layer_test expert_cache_pieces_test native_dense_ple_key_test
                          stream_memop_test vmm_test)
      add_executable(${core_gpu_test} tests/core/${core_gpu_test}.cpp)
      target_link_libraries(${core_gpu_test} PRIVATE strata_engine)
      add_test(NAME ${core_gpu_test} COMMAND ${core_gpu_test})
      set_tests_properties(${core_gpu_test} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endforeach()
    add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
    target_link_libraries(file_expert_source_test PRIVATE strata_engine)
    add_test(NAME file_expert_source_test COMMAND file_expert_source_test)
    # STRATA_EXCHANGE_ROTATE's ownership table (CPU) and its integration with the source (a GPU)
    add_executable(exchange_storage_test tests/core/exchange_storage_test.cpp)
    target_include_directories(exchange_storage_test PRIVATE include)
    target_link_libraries(exchange_storage_test PRIVATE Threads::Threads)
    add_test(NAME exchange_storage_test COMMAND exchange_storage_test)
    add_test(NAME file_expert_source_rotation_test COMMAND file_expert_source_test --rotation-gpu)
    if(STRATA_NATIVE_EXPERTS)
      add_executable(expert_layout_test tests/core/expert_layout_test.cpp)
      target_link_libraries(expert_layout_test PRIVATE strata_engine)
      add_test(NAME expert_layout_test COMMAND expert_layout_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/native_experts)
      # a helper GPU's expert tier on a mixed (R1Q2) pack against the CPU's rows: needs a second GPU (77 without one)
      add_executable(remote_experts_test tests/core/remote_experts_test.cpp)
      target_link_libraries(remote_experts_test PRIVATE strata_engine)
      add_test(NAME remote_experts_test COMMAND remote_experts_test)
      set_tests_properties(remote_experts_test PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
    # a parked conversation's K/V and running state saved and restored byte for byte in every KV format and
    # residency mode (on the GPU), and invalid images refused before any write (host only)
    add_executable(conversation_snapshot_test src/core/conversation_snapshot_test.cpp)
    target_link_libraries(conversation_snapshot_test PRIVATE strata_engine)
    add_test(NAME conversation_snapshot_test COMMAND conversation_snapshot_test)
    set_tests_properties(conversation_snapshot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    add_executable(conversation_validation_test src/core/conversation_validation_test.cpp)
    target_link_libraries(conversation_validation_test PRIVATE strata_engine)
    add_test(NAME conversation_validation_test COMMAND conversation_validation_test)
  endif()

  # The dense products (src/prefill/gemm.cpp): oneMath (Apache-2.0, third_party/main/oneMath; XeStrata's fork) with its
  # oneMKL backend for Intel GPUs (STRATA_ONEMKL) and its cuBLAS backend for NVIDIA GPUs (STRATA_CUDA_ARCHS) in the
  # contrib modes, and its rocBLAS backend for AMD GPUs (STRATA_HIP_ARCHS; rocBLAS and hipBLASLt are free software) in
  # the free and contrib modes; a GPU without a backend takes XeStrata's own kernels.  oneMath opens the backends at run
  # time, so the engine starts without the library of a GPU it does not use.
  set(STRATA_ONEMATH_SOURCE "" CACHE STRING
      "oneMath's source archive (a local file or URL) to build from (empty: fetch the pinned one of XeStrata's fork)")
  if(NOT STRATA_LICENSE STREQUAL "contrib")
    set(_strata_onemkl OFF)   # oneMKL is not free software
  endif()
  # Windows: oneMKL's backend, which runs where oneMKL is installed, and cuBLAS's where the build has Windows' import
  # libraries for cuBLAS and the CUDA runtime (STRATA_CUDA_WINDOWS_LIBS: those of NVIDIA's redistributable archives) and
  # the CUDA headers in its include/ (tools/package/windows.sh; a Linux toolkit's can sit among the build machine's C
  # library's, as Ubuntu's do), which runs where cuBLAS is installed (the engine adds both's folders to the DLL search,
  # src/prefill/gemm.cpp); and rocBLAS's where the build has rocBLAS's and hipBLASLt's headers and Windows'
  # import libraries (STRATA_ROCM_WINDOWS_LIBS: tools/package/win_rocm.sh) and the Windows HIP's (beside the SYCL
  # runtime for Windows, tools/intel_llvm_build.py), which runs where AMD's Python packages put rocBLAS and hipBLASLt
  set(STRATA_CUDA_WINDOWS_LIBS "" CACHE PATH
      "Windows: the folder of cuBLAS's, the CUDA runtime's and the CUDA driver's import libraries (oneMath's cuBLAS)")
  set(STRATA_ROCM_WINDOWS_LIBS "" CACHE PATH
      "Windows: rocBLAS's and hipBLASLt's headers (include/) and import libraries (lib/) (oneMath's rocBLAS)")
  set(_strata_math_cuda "${_strata_cuda_archs}")
  set(_strata_math_hip "${_strata_hip_archs}")
  if(WIN32)
    set(_strata_rocm_win_hip "${STRATA_SYCL_WINDOWS}/../hip")
    if(_strata_math_hip AND EXISTS "${STRATA_ROCM_WINDOWS_LIBS}/lib/rocblas.lib"
       AND EXISTS "${_strata_rocm_win_hip}/lib/amdhip64.lib")
      # the fork's rocBLAS backend takes these in a cross build for Windows
      set(ROCM_WINDOWS_INCLUDE "${STRATA_ROCM_WINDOWS_LIBS}/include;${_strata_rocm_win_hip}/include")
      set(HIP_WINDOWS_LIBRARY "${_strata_rocm_win_hip}/lib/amdhip64.lib")
      set(ROCBLAS_WINDOWS_LIBRARY "${STRATA_ROCM_WINDOWS_LIBS}/lib/rocblas.lib")
      set(HIPBLASLT_WINDOWS_LIBRARY "${STRATA_ROCM_WINDOWS_LIBS}/lib/hipblaslt.lib")
    else()
      set(_strata_math_hip "")
    endif()
    if(_strata_math_cuda AND EXISTS "${STRATA_CUDA_WINDOWS_LIBS}/cublas.lib"
       AND EXISTS "${STRATA_CUDA_WINDOWS_LIBS}/include/cublas_v2.h")
      set(_strata_cuda_cublas ON)
      set(CUDA_TOOLKIT_INCLUDE "${STRATA_CUDA_WINDOWS_LIBS}/include" CACHE PATH "the CUDA headers (oneMath's cuBLAS)"
          FORCE)
      foreach(lib cublas CUDART CUDA)
        string(TOLOWER ${lib} file)
        set(CUDA_${lib}_LIBRARY "${STRATA_CUDA_WINDOWS_LIBS}/${file}.lib" CACHE FILEPATH "an import library" FORCE)
      endforeach()
    else()
      set(_strata_math_cuda "")
    endif()
  endif()
  if(_strata_onemkl OR _strata_math_cuda OR _strata_math_hip)
    if(_strata_onemkl AND NOT MKL_ROOT)
      if(DEFINED ENV{MKLROOT})
        set(MKL_ROOT $ENV{MKLROOT})
      elseif(EXISTS /opt/intel/oneapi/mkl/latest)
        set(MKL_ROOT /opt/intel/oneapi/mkl/latest)
      endif()
    endif()
    if(_strata_onemkl AND CMAKE_CROSSCOMPILING AND MKL_ROOT)
      # a Windows cross build searches only under its roots (cmake/toolchain-windows-msvc.cmake): oneMKL's for Windows
      list(APPEND CMAKE_FIND_ROOT_PATH "${MKL_ROOT}")
    endif()
    # oneMath's options as plain variables (its policy CMP0077 takes them); shared libraries for this folder only, as
    # ggml is static
    set(BUILD_SHARED_LIBS ON)
    set(TARGET_DOMAINS blas)
    set(ENABLE_MKLCPU_BACKEND OFF)
    set(ENABLE_MKLGPU_BACKEND ${_strata_onemkl})
    if(_strata_math_hip)
      # the backend's own GPU code takes one architecture (the products themselves run inside rocBLAS and hipBLASLt)
      set(ENABLE_ROCBLAS_BACKEND ON)
      list(GET _strata_hip_archs 0 HIP_TARGETS)
    endif()
    if(_strata_math_hip AND NOT WIN32)
      strata_hip_cxx(HIP_CXX_COMPILER)
      strata_hip_prefixes(_strata_rocm_prefixes)        # after what is given: AMD's trees, for find_package(hip)
      list(APPEND CMAKE_PREFIX_PATH ${_strata_rocm_prefixes})
      # hipBLASLt, which the fork's rocBLAS backend hands the 16-bit GEMMs to where it has kernels for the GPU: without
      # it they run in rocBLAS, whose kernels for some GPUs are generic ones (gfx12 in ROCm 7.1: a fifteenth of the
      # speed).  A package must have it.
      find_package(hipblaslt QUIET)
      if(NOT hipblaslt_FOUND)
        set(_strata_level WARNING)
        if(STRATA_PACKAGE)
          set(_strata_level FATAL_ERROR)
        endif()
        message(${_strata_level} "hipBLASLt is not installed, or its CMake package lacks hipblas-common (Fedora: "
                                 "hipblaslt-devel hipblas-common-devel; Ubuntu: libhipblaslt-dev "
                                 "libhipblas-common-dev): the AMD GPUs' dense products run in rocBLAS alone, much "
                                 "slower on some GPUs")
      endif()
    endif()
    if(_strata_math_cuda AND _strata_cuda_cublas)
      set(ENABLE_CUBLAS_BACKEND ON)
      # the backend's own GPU code for the oldest architecture, which every NVIDIA GPU here runs (its default, sm_75's
      # PTX, does not run on an sm_70 GPU)
      set(_strata_oldest ${_strata_cuda_archs})
      list(SORT _strata_oldest COMPARE NATURAL)
      list(GET _strata_oldest 0 CUDA_TARGETS)
      # oneMath's FindcuBLAS requires libcuda, which comes with NVIDIA's driver: on a machine without it (a package's
      # container) the toolkit's link stub, which names the same libcuda.so.1 the driver gives at run time.  It goes on
      # the library path while oneMath is added: FindCUDA clears CUDA_CUDA_LIBRARY on its first run and searches again.
      find_library(_strata_libcuda cuda NO_CACHE HINTS "${_strata_cuda_root}/lib64" "${_strata_cuda_root}/lib")
      if(NOT _strata_libcuda AND NOT WIN32)
        find_path(_strata_libcuda_stubs libcuda.so NO_CACHE NO_DEFAULT_PATH
                  PATHS "${_strata_cuda_root}/lib64/stubs" "${_strata_cuda_root}/lib/stubs"
                        "${_strata_cuda_root}/targets/${CMAKE_SYSTEM_PROCESSOR}-linux/lib/stubs"
                        "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/stubs")
        if(_strata_libcuda_stubs)
          list(APPEND CMAKE_LIBRARY_PATH "${_strata_libcuda_stubs}")
        endif()
      endif()
    endif()
    set(BUILD_FUNCTIONAL_TESTS OFF)
    set(BUILD_EXAMPLES OFF)
    # oneMath declares CUDA_TARGETS and HIP_TARGETS as cache entries, which under its CMake 3.13 policies drop the
    # values set above on a first configure (the rocBLAS backend then got an empty --offload-arch= and the compiler
    # failed; the cuBLAS backend got its default architecture): CMP0126 keeps them
    set(CMAKE_POLICY_DEFAULT_CMP0126 NEW)
    if(_strata_cuda_base_opts)
      set(CUDA_TOOLKIT_ROOT_DIR "${_strata_cuda_root}" CACHE PATH "the CUDA toolkit (cmake/StrataCuda.cmake)" FORCE)
    endif()
    # oneMath is not in the repository: XeStrata's fork (https://github.com/MistVVK/oneMath, branch xestrata: oneMath's
    # 6ff3a43 with XeStrata's changes as commits, and oneMath's develop merged up to 73f3e46) at the tag pinned here
    if(STRATA_ONEMATH_SOURCE)
      set(_strata_onemath_url URL ${STRATA_ONEMATH_SOURCE})
    else()
      set(_strata_onemath_url
        URL https://github.com/MistVVK/oneMath/archive/refs/tags/xestrata-14.tar.gz
        URL_HASH SHA256=fe00ca285439cc17d2dd44c8bb0469269d546f90877da8de76ae7a4c01b92abb)
    endif()
    # another archive is another tree: start from it again
    if(NOT "${_strata_onemath_url}" STREQUAL "${_STRATA_ONEMATH_KEY}")
      file(REMOVE_RECURSE ${CMAKE_BINARY_DIR}/_deps/strata_onemath-src
                          ${CMAKE_BINARY_DIR}/_deps/strata_onemath-subbuild)
    endif()
    include(FetchContent)
    FetchContent_Populate(strata_onemath QUIET ${_strata_onemath_url} DOWNLOAD_EXTRACT_TIMESTAMP FALSE
      SOURCE_DIR ${CMAKE_BINARY_DIR}/_deps/strata_onemath-src
      SUBBUILD_DIR ${CMAKE_BINARY_DIR}/_deps/strata_onemath-subbuild)
    set(_STRATA_ONEMATH_KEY "${_strata_onemath_url}" CACHE INTERNAL "the archive the oneMath tree came from")
    add_subdirectory(${strata_onemath_SOURCE_DIR} ${CMAKE_BINARY_DIR}/onemath EXCLUDE_FROM_ALL)
    unset(CMAKE_POLICY_DEFAULT_CMP0126)
    # ROCm's device libraries for the rocBLAS backend's own GPU code, and the CUDA toolkit and PTX version for the
    # cuBLAS backend's: on those backends only, as the others (oneMKL's, the loader) build no AMD or NVIDIA code and
    # the compiler warns of the unused arguments
    if(_strata_hip_opts AND TARGET onemath_blas_rocblas)
      target_compile_options(onemath_blas_rocblas_obj PRIVATE ${_strata_hip_opts})
      target_link_options(onemath_blas_rocblas PRIVATE ${_strata_hip_opts})
    endif()
    if(_strata_cuda_base_opts AND TARGET onemath_blas_cublas)
      target_compile_options(onemath_blas_cublas_obj PRIVATE ${_strata_cuda_base_opts})
      target_link_options(onemath_blas_cublas PRIVATE ${_strata_cuda_base_opts})
    endif()
    # oneMKL 2026.2 deprecates its SYCL buffer API and gemmt, which oneMath's specification still offers and its
    # oneMKL backend forwards; XeStrata calls only the USM gemm.  The warnings are in oneMath's sources, so they are
    # turned off for that backend alone.  Drop this when oneMath moves off the deprecated calls, or when oneMKL removes
    # them (then the backend no longer builds and needs oneMath's change instead).
    if(TARGET onemath_blas_mklgpu_obj)
      target_compile_options(onemath_blas_mklgpu_obj PRIVATE -Wno-deprecated-declarations)
    endif()
    unset(BUILD_SHARED_LIBS)
    if(_strata_libcuda_stubs)
      list(REMOVE_ITEM CMAKE_LIBRARY_PATH "${_strata_libcuda_stubs}")
    endif()
  endif()

  # plan v0.3 P5: batched prompt processing.  The GEMMs are oneMath's in the contrib modes and on AMD GPUs (above) and
  # XeStrata's own kernels elsewhere in the free mode (src/kernels/xe/xmx_gemm.cpp; cuBLAS in the CUDA build, oneMKL in
  # the first Xe port).
  # The experts' quantized products (moe_mmq.cpp) run on the int8 matrix engines where the GPU reports the shape
  # src/kernels/xe/iq_mmq.cpp is written for, and the FP16 GEMM path elsewhere.  Upstream 0.1.38's quantized and fused
  # expert products on the decode kernels' DP4a dots ran at 0.34x and 0.25x of it on the B70 and were dropped.
  add_library(strata_prefill STATIC src/prefill/gemm.cpp src/prefill/kernels.cpp src/prefill/gdn_chunk.cpp
                                    src/prefill/gdn_chunk_esimd.cpp
                                    src/prefill/prefill.cpp src/prefill/moe_mmq.cpp src/prefill/plain_prompt.cpp
                                    src/prefill/plain_prompt_glm5.cpp src/prefill/plain_prompt_ernie.cpp)
  target_include_directories(strata_prefill PUBLIC include)
  target_link_libraries(strata_prefill PUBLIC strata_engine)
  # mmq::swiglu_quantize writes the bytes kernels::iq_mmq_quantize writes, and swiglu feeds both: the same
  # floating-point rules as strata_kernels, or the two paths round differently (an AMD build parted the greedy text)
  set_source_files_properties(src/prefill/moe_mmq.cpp PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
  if(TARGET onemath)
    # the library and its headers without its usage requirements: oneMath's cuBLAS backend puts
    # -fsycl-targets=nvptx64-nvidia-cuda on them, which would replace the engine's own targets
    add_dependencies(strata_prefill onemath)
    target_include_directories(strata_prefill SYSTEM PRIVATE $<TARGET_PROPERTY:onemath,INTERFACE_INCLUDE_DIRECTORIES>)
    target_link_libraries(strata_prefill PRIVATE $<TARGET_LINKER_FILE:onemath>)   # Windows: its import library
    target_compile_definitions(strata_prefill PRIVATE STRATA_ONEMATH=1)
    # C4b: cuBLASLt heuristic + workspace + FP16/FP8 compute mode (contrib-llvm + CUDA only; never in free builds)
    if(STRATA_LICENSE STREQUAL "contrib" AND _strata_math_cuda AND _strata_cuda_cublas)
      set(_strata_cublaslt_inc "")
      if(WIN32 AND EXISTS "${STRATA_CUDA_WINDOWS_LIBS}/include/cublasLt.h")
        set(_strata_cublaslt_inc "${STRATA_CUDA_WINDOWS_LIBS}/include")
      elseif(NOT WIN32 AND EXISTS "${_strata_cuda_root}/include/cublasLt.h")
        set(_strata_cublaslt_inc "${_strata_cuda_root}/include")
      elseif(NOT WIN32 AND EXISTS "/usr/include/cublasLt.h")
        set(_strata_cublaslt_inc "/usr/include")
      endif()
      if(_strata_cublaslt_inc)
        set_property(SOURCE src/kernels/xe/cublaslt_gemm.cpp src/core/vram_budget.cpp src/prefill/gemm.cpp
                     APPEND PROPERTY COMPILE_DEFINITIONS STRATA_CUDA_CUBLASLT=1)
        target_include_directories(strata_kernels_cuda_host SYSTEM PRIVATE "${_strata_cublaslt_inc}")
        if(NOT WIN32)
          target_link_libraries(strata_kernels_cuda_host PRIVATE ${CMAKE_DL_LIBS})
        endif()
      endif()
    endif()
    # the series of the oneMKL the build links ("2026.2", from its mkl_version.h): the Windows engine looks for that
    # series's DLLs first (src/prefill/gemm.cpp), as another's SYCL library may not load on the engine's runtime
    if(_strata_onemkl AND MKL_ROOT AND EXISTS "${MKL_ROOT}/include/mkl_version.h")
      file(STRINGS "${MKL_ROOT}/include/mkl_version.h" _strata_mkl_v REGEX "#define[ \t]+INTEL_MKL_VERSION[ \t]")
      string(REGEX MATCH "[0-9]+$" _strata_mkl_v "${_strata_mkl_v}")
      math(EXPR _strata_mkl_year "${_strata_mkl_v} / 10000")
      math(EXPR _strata_mkl_update "${_strata_mkl_v} / 100 % 100")
      target_compile_definitions(strata_prefill PRIVATE
                                 STRATA_ONEMKL_SERIES="${_strata_mkl_year}.${_strata_mkl_update}")
    endif()
  endif()

  # the vision encoder the chat's picture reader, the in-engine dynamic vision loan, and the image engine share
  # (Qwen3-VL's ViT, src/core/vision.cpp), with the attention, row kernels, and host image decode/resize helpers
  # (src/kernels/xe/image_attn.cpp, image_sdpa.cpp, vision_rows.cpp, src/image/qi_image_io.cpp, img_crop.cpp,
  # img_color.cpp), and strata-vision, the standalone picture reader on GPU or CPU.
  add_library(strata_vision STATIC src/core/vision.cpp src/kernels/xe/image_attn.cpp src/kernels/xe/image_sdpa.cpp
                           src/kernels/xe/vision_rows.cpp src/image/qi_image_io.cpp src/image/img_crop.cpp
                           src/image/img_color.cpp)
  target_include_directories(strata_vision PUBLIC include)
  target_include_directories(strata_vision SYSTEM PRIVATE third_party/main/stb)
  set_source_files_properties(src/image/qi_image_io.cpp PROPERTIES COMPILE_OPTIONS "-w")
  target_link_libraries(strata_vision PUBLIC strata_prefill strata_kernels strata_kernels_cpu)

  # `strata generate` (P2.S6): the program that composes the components into tokens
  add_executable(strata src/program/generate.cpp src/program/plain_generate.cpp src/program/option_scope.cpp)
  strata_utf8_manifest(strata)
  target_link_libraries(strata PRIVATE strata_engine strata_prefill strata_spec strata_vision)

  # the image engine (Qwen-Image-2.1's DiT, src/image/): its kernels and the DiT; strata-image-probe, one block of the
  # DiT against tools/image/qi21_ref.py's NumPy reference, and strata-image-dit-probe, the whole DiT and its sampler
  # against stable-diffusion.cpp's values, timed
  add_library(strata_image STATIC src/image/qi_kernels.cpp src/image/qi_attn_train.cpp
                           src/image/qi_dit.cpp src/image/dit_file.cpp src/image/dit_product.cpp
                           src/image/dit_loras.cpp src/image/image_lora.cpp
                           src/image/w8_choice.cpp
                           src/image/qi_vae.cpp src/image/qi_pipeline.cpp
                           src/image/img_start.cpp
                           src/image/tile_sides.cpp src/image/img_out.cpp
                           src/upscale/upscale.cpp src/upscale/esrgan.cpp src/upscale/seedvr2_dit.cpp
                           src/upscale/seedvr2.cpp src/image/yolo_detect.cpp
                           src/image/cnet_prep.cpp src/image/qi_control.cpp src/image/cnet_depth.cpp
                           src/image/cnet_edges.cpp src/image/cnet_pose.cpp src/image/cnet_normal.cpp
                           src/image/cnet_segmentation.cpp
                           src/image/mf_vae.cpp src/image/mf_dit.cpp
                           src/image/mf_train.cpp src/image/train_ops.cpp src/image/train_adapter.cpp
                           src/image/mf_train_block.cpp src/image/qi_train_block.cpp
                           src/image/moss_train_block.cpp src/image/moss_trainer.cpp
                           src/image/anima_train_block.cpp src/image/anima_trainer.cpp src/image/flow_weighting.cpp
                           src/image/p_h3_image_dit.cpp src/image/p_h3_image_vae.cpp
                           src/image/p_h3_image_text.cpp src/image/p_h3_image_upsampler.cpp
                           src/image/p_h3_image_pipeline.cpp
                           src/image/p_h3_image_train_block.cpp src/image/p_h3_image_trainer.cpp
                           src/image/train_loop.cpp src/image/train_trainer.cpp src/image/train_control.cpp
                           src/image/qi_trainer.cpp
                           src/image/mf_pipeline.cpp src/image/text_encoder.cpp src/image/moss_dit.cpp
                           src/image/moss_pipeline.cpp
                           src/image/anima_dit.cpp src/image/anima_pipeline.cpp src/image/flow_sampler.cpp
                           src/image/guidance.cpp
                           src/image/qi_stream.cpp
                           src/image/comfy_quant_file.cpp src/image/comfy_quant_kernels.cpp
                           src/image/image_preprocess.cpp src/image/image_vit.cpp
                           src/image/hunyuanimage3_file.cpp
                           src/image/hunyuanimage3_host.cpp src/image/hunyuanimage3_kernels.cpp
                           src/image/hunyuanimage3_gpu.cpp src/image/hunyuanimage3_dit.cpp
                           src/image/hunyuanimage3_vae.cpp src/image/hunyuanimage3_entry_exit.cpp
                           src/image/hunyuanimage3_pipeline.cpp src/image/hunyuanimage3_refs.cpp
                           src/image/hunyuanimage3_vision.cpp
                           src/image/nemotron_labs_image_decoder.cpp
                           src/image/nemotron_labs_image_pipeline.cpp
                           src/image/unlimited_svg_encoder.cpp
                           src/image/unlimited_svg_pipeline.cpp
                           src/image/qi_sdpa_ex.cpp src/image/aux_kernels.cpp src/image/image_depthwise.cpp
                           src/image/aux_attn.cpp src/image/aux_net.cpp
                           src/image/sam3.cpp src/image/sam3_track.cpp src/image/sam3_video.cpp
                           src/image/birefnet.cpp src/image/florence2.cpp)
  set_target_properties(strata_image PROPERTIES STRATA_SPIRV_SHARDS 8)
  target_include_directories(strata_image PUBLIC include)
  # The image attention's vendors' kernels (src/kernels/xe/image_sdpa.cpp), the engine's own kernel where none
  # takes it.
  # Intel GPUs: oneDNN's SDPA and the VAEs' convolutions (Apache-2.0, https://github.com/uxlfoundation/oneDNN at the
  # tag pinned here; Ubuntu's libdnnl-sycl is built for another SYCL runtime than intel/llvm's), built with the engine's
  # compiler for Intel GPUs only (its SYCL GPU runtime, no CPU runtime) beside the build, and linked to the image engine
  # and the kernels (the plain models' prompt attention, the int8 products).  Windows: cross-built as the engine is,
  # without its VTune hooks (their assembly is MASM's).
  option(STRATA_ONEDNN "the image attention and the VAEs' convolutions through oneDNN on Intel GPUs" ON)
  set(STRATA_ONEDNN_SOURCE "" CACHE STRING
      "oneDNN's source archive (a local file or URL) to build from (empty: fetch the pinned one)")
  # the projects built beside the engine for Windows (oneDNN, aotriton): cross-built as the engine is
  if(WIN32)
    set(_strata_win_ep -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE} -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        -DSTRATA_XWIN=${STRATA_XWIN} -DSTRATA_SYCL_WINDOWS=${STRATA_SYCL_WINDOWS} -DCMAKE_BUILD_TYPE=Release)
    if(CMAKE_CXX_COMPILER_LAUNCHER)
      list(APPEND _strata_win_ep -DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}
                                 -DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER})
    endif()
  endif()
  if(STRATA_ONEDNN)
    include(ExternalProject)
    if(STRATA_ONEDNN_SOURCE)
      set(_strata_onednn_url URL ${STRATA_ONEDNN_SOURCE})
    else()
      set(_strata_onednn_url
        URL https://github.com/uxlfoundation/oneDNN/archive/f8e18a62567d2999d8b2233b3a5638bd79a8ebd4.tar.gz
        URL_HASH SHA256=2b87bfe3b8e8226df46122f1c6efa349c77cc0f7e808de25583446de794bdc08)
    endif()
    set(_strata_onednn_dir ${CMAKE_BINARY_DIR}/onednn)
    set(_strata_onednn_args -DCMAKE_INSTALL_PREFIX=${_strata_onednn_dir} -DCMAKE_INSTALL_LIBDIR=lib
        -DDNNL_CPU_RUNTIME=NONE -DDNNL_GPU_RUNTIME=SYCL -DDNNL_GPU_VENDOR=INTEL -DDNNL_LIBRARY_TYPE=SHARED
        -DDNNL_BUILD_TESTS=OFF -DDNNL_BUILD_EXAMPLES=OFF -DDNNL_BUILD_DOC=OFF
        # a build folder configured with v3.12 keeps OFF here, which v3.14 refuses (NONE or GCOV)
        -DONEDNN_CODE_COVERAGE=NONE)
    if(WIN32)
      list(APPEND _strata_onednn_args ${_strata_win_ep} -DDNNL_ENABLE_JIT_PROFILING=OFF -DDNNL_ENABLE_ITT_TASKS=OFF)
      set(_strata_dnnl_lib ${_strata_onednn_dir}/lib/dnnl.lib)
    else()
      list(APPEND _strata_onednn_args -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
                                      -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER})
      if(CMAKE_CXX_COMPILER_LAUNCHER)
        list(APPEND _strata_onednn_args -DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}
                                        -DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER})
      endif()
      set(_strata_dnnl_lib ${_strata_onednn_dir}/lib/libdnnl.so)
    endif()
    # XeStrata's patches (third_party/main/oneDNN/patches/, oneDNN's pull requests backported to the tag) by git apply
    # (a build container may lack patch), kept from the build folder's own repository as comfy-kitchen's is
    find_package(Git REQUIRED)
    set(_strata_onednn_patches ${CMAKE_SOURCE_DIR}/third_party/main/oneDNN/patches)
    ExternalProject_Add(strata_onednn ${_strata_onednn_url} DOWNLOAD_EXTRACT_TIMESTAMP FALSE
      PREFIX ${CMAKE_BINARY_DIR}/_deps/onednn CMAKE_ARGS ${_strata_onednn_args}
      PATCH_COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=${CMAKE_BINARY_DIR}/_deps ${GIT_EXECUTABLE} apply
                    ${_strata_onednn_patches}/0001-sdpa-bwd-pack-strides.patch
            COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=${CMAKE_BINARY_DIR}/_deps ${GIT_EXECUTABLE} apply
                    ${_strata_onednn_patches}/0002-sdpa-bwd-xe-hpg.patch
      BUILD_BYPRODUCTS ${_strata_dnnl_lib})
    file(MAKE_DIRECTORY ${_strata_onednn_dir}/include)
    add_library(strata_dnnl SHARED IMPORTED)
    set_target_properties(strata_dnnl PROPERTIES INTERFACE_INCLUDE_DIRECTORIES ${_strata_onednn_dir}/include)
    if(WIN32)
      set_target_properties(strata_dnnl PROPERTIES IMPORTED_IMPLIB ${_strata_dnnl_lib}
                            IMPORTED_LOCATION ${_strata_onednn_dir}/bin/dnnl.dll)
    else()
      set_target_properties(strata_dnnl PROPERTIES IMPORTED_LOCATION ${_strata_dnnl_lib})
    endif()
    add_dependencies(strata_image strata_onednn)
    target_sources(strata_image PRIVATE src/image/qi_conv_onednn.cpp)
    target_link_libraries(strata_image PRIVATE strata_dnnl)
    # and the int8 products with scaled BF16 out on Intel GPUs (kernels::i8_gemm_bf16), the SDPA the image attention
    # and the plain models' prompt share (kernels::onednn_sdpa)
    add_dependencies(strata_kernels strata_onednn)
    target_sources(strata_kernels PRIVATE src/kernels/xe/sdpa_onednn.cpp)
    target_link_libraries(strata_kernels PRIVATE strata_dnnl)
    set_property(SOURCE src/kernels/xe/i8_gemm.cpp src/kernels/xe/fp8_gemm.cpp
                 APPEND PROPERTY COMPILE_DEFINITIONS STRATA_ONEDNN_I8=1)
    set_property(SOURCE src/kernels/xe/image_sdpa.cpp src/kernels/xe/prompt_attn.cpp src/image/qi_vae.cpp
                 src/image/mf_vae.cpp src/image/yolo_detect.cpp src/image/hunyuanimage3_vae.cpp
                 src/upscale/esrgan.cpp src/image/aux_net.cpp
                 src/image/florence2.cpp src/image/qi_attn_train.cpp
                 APPEND PROPERTY COMPILE_DEFINITIONS STRATA_ONEDNN=1)
  endif()
  # AMD GPUs: aotriton's flash attention (MIT, https://github.com/ROCm/aotriton, release 0.15b): its library for the
  # build's ROCm (hip's version) and its kernels' images for the build's AMD architectures, fetched (their SHA-256
  # checked) and unpacked beside the build, or STRATA_AOTRITON_ROOT, a folder of its own; the packages carry both.  A
  # ROCm without its build, or an architecture without images, takes XeStrata's own kernel.
  # Windows: AOTriton has no Windows release, and builds the library alone there (its NOIMAGE mode; the images are the
  # same as Linux's), from its source (the tag's archive, its SHA-256 checked), with a patch of XeStrata's
  # (third_party/main/aotriton/patches: HIP's headers and import library given, the build machine's Python) and xz's
  # liblzma (0BSD) linked in, both cross-built with this build's toolchain; HIP's are the Windows HIP adapter's
  # (tools/intel_llvm_build.py --windows, beside STRATA_SYCL_WINDOWS).
  set(STRATA_AOTRITON_ROOT "" CACHE PATH "aotriton's folder (include/, lib/ with its images) for the image attention")
  set(_strata_aot_hip_win "${STRATA_SYCL_WINDOWS}/../hip")
  if(_strata_hip_archs AND (NOT WIN32 OR EXISTS "${_strata_aot_hip_win}/lib/amdhip64.lib"))
    if(NOT WIN32)
      strata_hip_prefixes(_strata_aot_prefixes)
      find_package(hip QUIET PATHS ${_strata_aot_prefixes})
    endif()
    set(_strata_aot_dir "${STRATA_AOTRITON_ROOT}")
    if(NOT _strata_aot_dir AND (hip_FOUND OR WIN32))
      set(_strata_aot_base https://github.com/ROCm/aotriton/releases/download/0.15b/aotriton-0.15b)
      set(_strata_aot_rocm6.4 e40882633181319f50ed713bd23831e884216c007ea55043c5875d47986273f9)
      set(_strata_aot_rocm7.0 3588920badfa69dcdcf89c1f056e39764c2dbc96d75ab31a7bccc0efd9b66844)
      set(_strata_aot_rocm7.1 73188eb425d5e1e519a0236aae269d2aec4c0cebb4726832c6581c01dd31b0e6)
      set(_strata_aot_rocm7.2 6b70339be879ca7ba03c145f54ec213503ea97b955df3c96755e7f0b3235b6c3)
      set(_strata_aot_rocm7.14 e5ee9522a7ae0aa43bb92752a8e87edaacde00c4bf357f0423f0ca406389de9e)
      set(_strata_aot_rocm7.15 4faffe8dd7dcc59c0db16c0a9eb1d88d0cd423df10bc88264dca74ad93870c96)
      set(_strata_aot_rocm7.16 dce419812204cc11ba4d470c736395efd20dbdd7f509ee89333c70d316131d6e)
      set(_strata_aot_rocm7.17 5fb6869c5cea979ec512d29949b7a513e9544d377082360f151ec07ca4a6e9af)
      set(_strata_aot_rocm7.18 5cfeec9dae4b37c8152c0ad75f8c54b94faa517fa6dc9818f348ebeac38a429c)
      set(_strata_aot_gfx110x 9b1bb0f3bfef08845d2b955a006890f287c46b537c07da497e5e084d90d7be35)
      set(_strata_aot_gfx115x 352e9e5b99c230d7da854f86bac6d14930ab8a811275d39899eae030c6d161ab)
      set(_strata_aot_gfx117x bd00d282c743a97d1e94b1593bd9aef81293a381cc0d0c0f4e7bb2382c52f283)
      set(_strata_aot_gfx120x 4605621b2422e4a3b28b3357d70e60c55ca57de6179df0a9788ef0b487eda64b)
      set(_strata_aot_gfx1250 230d10fc13aee49aaeb7227bed879bae41a082457fabecfc0a5c97f047875122)
      set(_strata_aot_gfx90a 42189997e3f44bbcde9d2ce6ebedbeaf373c280299d03ec7933be73e0c6243d3)
      set(_strata_aot_gfx942 11f5c0fa8c4b13efcd466261adf1fd6b5bdbe00c03ad35bcf3d53e075dd18846)
      set(_strata_aot_gfx950 5030077f0388bbbf4d68841a7465d91cfa7b652a3134a73e73f5639c45b6df93)
      set(_strata_aot_rocm "rocm${hip_VERSION_MAJOR}.${hip_VERSION_MINOR}")
      if(WIN32 OR DEFINED _strata_aot_${_strata_aot_rocm})
        set(_strata_aot_files "")
        if(NOT WIN32)
          set(_strata_aot_files "manylinux_2_28_x86_64-${_strata_aot_rocm}-shared")
        endif()
        foreach(strata_arch IN LISTS _strata_hip_archs)
          # the images' families: gfx1200 and gfx1201 are gfx120x's, gfx1100 to gfx1103 gfx110x's, and so on
          string(REGEX REPLACE "^(gfx1[012][0-9])[0-9a-f]$" "\\1x" _strata_family "${strata_arch}")
          if(DEFINED _strata_aot_${_strata_family})
            list(APPEND _strata_aot_files "images-amd-${_strata_family}")
          elseif(DEFINED _strata_aot_${strata_arch})
            list(APPEND _strata_aot_files "images-amd-${strata_arch}")
          endif()
        endforeach()
        list(REMOVE_DUPLICATES _strata_aot_files)
        set(_strata_aot_dir ${CMAKE_BINARY_DIR}/_deps/aotriton/aotriton)
        foreach(strata_f IN LISTS _strata_aot_files)
          string(REGEX REPLACE "^manylinux_2_28_x86_64-(rocm[0-9.]+)-shared$" "\\1" _strata_key "${strata_f}")
          string(REGEX REPLACE "^images-amd-" "" _strata_key "${_strata_key}")
          set(_strata_tar ${CMAKE_BINARY_DIR}/_deps/aotriton/${strata_f}.tar.gz)
          if(NOT EXISTS ${_strata_tar}.done)
            file(DOWNLOAD ${_strata_aot_base}-${strata_f}.tar.gz ${_strata_tar}
                 EXPECTED_HASH SHA256=${_strata_aot_${_strata_key}} STATUS _strata_st)
            list(GET _strata_st 0 _strata_code)
            if(NOT _strata_code EQUAL 0)
              message(FATAL_ERROR "aotriton: ${strata_f}: ${_strata_st}")
            endif()
            execute_process(COMMAND ${CMAKE_COMMAND} -E tar xzf ${_strata_tar}
                            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/_deps/aotriton COMMAND_ERROR_IS_FATAL ANY)
            file(TOUCH ${_strata_tar}.done)
            file(REMOVE ${_strata_tar})
          endif()
        endforeach()
        if(WIN32)
          include(ExternalProject)
          set(_strata_xz_dir ${CMAKE_BINARY_DIR}/_deps/aotriton/xz)
          ExternalProject_Add(strata_xz
            URL https://github.com/tukaani-project/xz/releases/download/v5.8.5/xz-5.8.5.tar.gz
            URL_HASH SHA256=7393bd41ebac79c9817547f27b599a55db5574978f5902453f5a9e6665fec789
            DOWNLOAD_EXTRACT_TIMESTAMP FALSE PREFIX ${CMAKE_BINARY_DIR}/_deps/aotriton/xz-build
            CMAKE_ARGS ${_strata_win_ep} -DCMAKE_INSTALL_PREFIX=${_strata_xz_dir} -DBUILD_SHARED_LIBS=OFF
              -DBUILD_TESTING=OFF -DXZ_TOOL_XZ=OFF -DXZ_TOOL_XZDEC=OFF -DXZ_TOOL_LZMADEC=OFF -DXZ_TOOL_LZMAINFO=OFF
              -DXZ_TOOL_SCRIPTS=OFF -DXZ_DOC=OFF -DXZ_NLS=OFF -DXZ_THREADS=vista)
          # the release's commit and tree, which its images' signatures carry (the source is its archive, no clone)
          ExternalProject_Add(strata_aotriton_win
            URL https://github.com/ROCm/aotriton/archive/refs/tags/0.15b.tar.gz
            URL_HASH SHA256=ab7f20c2ede75b68a5cca3c6228765018be16a32859f7a9a53abe2e82ac07b44
            DOWNLOAD_EXTRACT_TIMESTAMP FALSE PREFIX ${CMAKE_BINARY_DIR}/_deps/aotriton/win-build
            PATCH_COMMAND patch -p1 -i
              ${CMAKE_SOURCE_DIR}/third_party/main/aotriton/patches/0001-windows-cross-build.patch
            CONFIGURE_COMMAND ${CMAKE_COMMAND} -E env AOTRITON_CI_SUPPLIED_SHA1=ebcd732348ed216d98e71a18c0ae341c7742a935
              AOTRITON_GIT_TREESHA1=162eacc0555cea7afd748764d51d474b84797f61
              ${CMAKE_COMMAND} -G Ninja -S <SOURCE_DIR> -B <BINARY_DIR> ${_strata_win_ep}
              -DCMAKE_INSTALL_PREFIX=${_strata_aot_dir} -DAOTRITON_NOIMAGE_MODE=ON -DAOTRITON_NO_PYTHON=ON
              -DAOTRITON_HIP_WINDOWS=${_strata_aot_hip_win} -Dliblzma_DIR=${_strata_xz_dir}/lib/cmake/liblzma
              -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH
            BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR>
            INSTALL_COMMAND ${CMAKE_COMMAND} --install <BINARY_DIR>
            DEPENDS strata_xz
            BUILD_BYPRODUCTS ${_strata_aot_dir}/lib/aotriton_v2.lib)
        endif()
      else()
        message(STATUS "aotriton has no build for ROCm ${hip_VERSION}: the image attention on AMD GPUs takes "
                       "XeStrata's own kernel")
      endif()
    endif()
    set(_strata_aot_libs "")
    if(WIN32 AND TARGET strata_aotriton_win)
      set(_strata_aot_libs ${_strata_aot_dir}/lib/aotriton_v2.lib ${_strata_aot_hip_win}/lib/amdhip64.lib)
      set(_strata_hip_inc ${_strata_aot_hip_win}/include)
    elseif(NOT WIN32 AND _strata_aot_dir AND EXISTS ${_strata_aot_dir}/lib/libaotriton_v2.so AND TARGET hip::amdhip64)
      # hip's headers for its file only (its stream type), not hip::host's options for the SYCL sources; a system
      # folder (Fedora's /usr/include) stays out of -I, which would break the C++ headers' #include_next
      get_target_property(_strata_hip_inc hip::amdhip64 INTERFACE_INCLUDE_DIRECTORIES)
      list(REMOVE_ITEM _strata_hip_inc ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES} /usr/include)
      set(_strata_aot_libs ${_strata_aot_dir}/lib/libaotriton_v2.so hip::amdhip64)
    endif()
    if(_strata_aot_libs)
      # a module of its own, which the image engine opens on an AMD GPU only (it needs AMD's HIP runtime, which a
      # machine with other makers' GPUs need not have), beside the engine, the same on Linux and Windows
      add_library(strata_sdpa_aotriton SHARED src/kernels/xe/sdpa_aotriton_module.cpp)
      # aotriton's headers as a system folder: on Windows they put dllimport on its enums, which clang ignores
      target_include_directories(strata_sdpa_aotriton SYSTEM PRIVATE ${_strata_aot_dir}/include)
      target_include_directories(strata_sdpa_aotriton PRIVATE ${_strata_hip_inc})
      target_compile_definitions(strata_sdpa_aotriton PRIVATE __HIP_PLATFORM_AMD__)
      target_link_libraries(strata_sdpa_aotriton PRIVATE strata_sycl ${_strata_aot_libs})
      if(TARGET strata_aotriton_win)
        add_dependencies(strata_sdpa_aotriton strata_aotriton_win)
      endif()
      add_dependencies(strata_kernels strata_sdpa_aotriton)
      set_property(SOURCE src/kernels/xe/sdpa_aotriton.cpp APPEND PROPERTY COMPILE_DEFINITIONS STRATA_AOTRITON=1)
      target_link_libraries(strata_kernels PRIVATE ${CMAKE_DL_LIBS})
      set(_strata_aotriton_lib ${_strata_aot_dir}/lib)   # for the packages
    endif()
  endif()
  # AMD GPUs with WMMA (RDNA3 and RDNA4), in both modes: i8_gemm's product and flash_attn_i8's attention through
  # comfy-kitchen's HIP kernels
  # (Apache-2.0, the tag pinned here; third_party/main/comfy-kitchen), in a module of their own
  # (src/kernels/hip/kitchen_module.cpp) that i8_gemm.cpp opens on an AMD GPU only, as the image attention's aotriton:
  # they need AMD's HIP runtime.  The SYCL compiler builds them as HIP, with XeStrata's patch (the bf16 WMMA builtins'
  # operands as it declares them) and the ROCm device library functions HIP's headers call that it no longer declares
  # (src/kernels/hip/ocml_f16_declares.hpp).  Linux only for now.  After oneMath: hip's package found before it gave
  # hip::host this compiler's compiler-rt, which intel/llvm's install lacks, and oneMath's rocBLAS backend failed to
  # link.
  set(_strata_kitchen_archs "")
  foreach(arch IN LISTS _strata_hip_archs)
    if(arch MATCHES "^gfx1[12][0-9a-f][0-9a-f]$")
      list(APPEND _strata_kitchen_archs ${arch})
    endif()
  endforeach()
  if(_strata_kitchen_archs AND NOT WIN32)
    strata_hip_prefixes(_strata_kitchen_prefixes)
    find_package(hip QUIET PATHS ${_strata_kitchen_prefixes})
  endif()
  set(STRATA_KITCHEN_SOURCE "" CACHE STRING
      "comfy-kitchen's source archive (a local file or URL) to build from (empty: fetch the pinned tag)")
  if(_strata_kitchen_archs AND NOT WIN32 AND TARGET hip::amdhip64)
    include(FetchContent)
    # the patch by git apply (a build container may lack patch), kept from the build folder's own repository (a build
    # inside a checkout), in which git apply would skip the paths outside its folder without a word
    find_package(Git REQUIRED)
    if(STRATA_KITCHEN_SOURCE)
      set(_strata_kitchen_url URL ${STRATA_KITCHEN_SOURCE})
    else()
      set(_strata_kitchen_url
        URL https://github.com/Comfy-Org/comfy-kitchen/archive/refs/tags/v0.2.43.tar.gz
        URL_HASH SHA256=3de7db6065988e0fd90a076ec66afe90cae4a8b910e07aea82f5d3c5ce042ef2)
    endif()
    FetchContent_Populate(strata_kitchen QUIET ${_strata_kitchen_url}
      PATCH_COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=${CMAKE_BINARY_DIR}/_deps ${GIT_EXECUTABLE} apply
                    ${CMAKE_SOURCE_DIR}/third_party/main/comfy-kitchen/patches/0001-wmma-bf16-operands.patch
                    ${CMAKE_SOURCE_DIR}/third_party/main/comfy-kitchen/patches/0002-big-tiled-long-k.patch
      DOWNLOAD_EXTRACT_TIMESTAMP FALSE SOURCE_DIR ${CMAKE_BINARY_DIR}/_deps/strata_kitchen-src
      SUBBUILD_DIR ${CMAKE_BINARY_DIR}/_deps/strata_kitchen-subbuild)
    set(_strata_kitchen_hip ${strata_kitchen_SOURCE_DIR}/comfy_kitchen/backends/hip)
    set(_strata_kitchen_dir ${CMAKE_BINARY_DIR}/kitchen)
    # its architecture_config.h, as its CMake makes it: the WMMA generation by the device compile's target
    set(_strata_kitchen_gfx11 "")
    set(_strata_kitchen_gfx12 "")
    foreach(arch IN LISTS _strata_kitchen_archs)
      if(arch MATCHES "^gfx12")
        list(APPEND _strata_kitchen_gfx12 "defined(__${arch}__)")
      else()
        list(APPEND _strata_kitchen_gfx11 "defined(__${arch}__)")
      endif()
    endforeach()
    list(JOIN _strata_kitchen_gfx11 " || " COMFY_HIP_GFX11_CONDITION)
    list(JOIN _strata_kitchen_gfx12 " || " COMFY_HIP_GFX12_CONDITION)
    if(NOT COMFY_HIP_GFX11_CONDITION)
      set(COMFY_HIP_GFX11_CONDITION 0)
    endif()
    if(NOT COMFY_HIP_GFX12_CONDITION)
      set(COMFY_HIP_GFX12_CONDITION 0)
    endif()
    configure_file(${_strata_kitchen_hip}/architecture_config.h.in ${_strata_kitchen_dir}/architecture_config.h @ONLY)
    list(GET _strata_kitchen_archs 0 _strata_kitchen_first)
    strata_hip_device_libs(${_strata_kitchen_first} _strata_kitchen_libs)
    # HIP's headers: hip's package's, a system folder (Fedora's /usr/include) left to the compiler's own search
    get_target_property(_strata_kitchen_inc hip::amdhip64 INTERFACE_INCLUDE_DIRECTORIES)
    list(REMOVE_ITEM _strata_kitchen_inc ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES} /usr/include)
    get_filename_component(_strata_kitchen_rocm "${hip_DIR}/../../.." ABSOLUTE)
    set(_strata_kitchen_flags -x hip -std=c++20 -O3 -fPIC -DNDEBUG -w --rocm-path=${_strata_kitchen_rocm}
        --rocm-device-lib-path=${_strata_kitchen_libs}
        -include ${CMAKE_SOURCE_DIR}/src/kernels/hip/ocml_f16_declares.hpp -I${_strata_kitchen_dir})
    foreach(dir IN LISTS _strata_kitchen_inc)
      list(APPEND _strata_kitchen_flags -isystem ${dir})
    endforeach()
    foreach(arch IN LISTS _strata_kitchen_archs)
      list(APPEND _strata_kitchen_flags --offload-arch=${arch})
    endforeach()
    set(_strata_kitchen_objs "")
    foreach(src ops/gemm_int8 sage_attention/quant_qk_int8 sage_attention/quant_v_int8 sage_attention/int8_attn)
      string(REPLACE "/" "_" _name ${src})
      set(_obj ${_strata_kitchen_dir}/${_name}${CMAKE_CXX_OUTPUT_EXTENSION})
      add_custom_command(OUTPUT ${_obj}
        COMMAND ${CMAKE_CXX_COMPILER} ${_strata_kitchen_flags} -c ${_strata_kitchen_hip}/${src}.hip -o ${_obj}
                -MD -MF ${_obj}.d
        DEPENDS ${_strata_kitchen_hip}/${src}.hip ${CMAKE_SOURCE_DIR}/src/kernels/hip/ocml_f16_declares.hpp
        DEPFILE ${_obj}.d
        COMMENT "comfy-kitchen's ${src} for AMD ${_strata_kitchen_archs}" VERBATIM)
      list(APPEND _strata_kitchen_objs ${_obj})
    endforeach()
    add_library(strata_hip_kitchen SHARED src/kernels/hip/kitchen_module.cpp ${_strata_kitchen_objs})
    set_source_files_properties(${_strata_kitchen_objs} PROPERTIES EXTERNAL_OBJECT ON GENERATED ON)
    target_include_directories(strata_hip_kitchen PRIVATE ${_strata_kitchen_inc})
    target_compile_definitions(strata_hip_kitchen PRIVATE __HIP_PLATFORM_AMD__)
    target_link_libraries(strata_hip_kitchen PRIVATE hip::amdhip64 strata_warnings)
    add_dependencies(strata_kernels strata_hip_kitchen)
    set_property(SOURCE src/kernels/xe/i8_gemm.cpp src/kernels/xe/flash_attn_i8.cpp APPEND PROPERTY
                 COMPILE_DEFINITIONS STRATA_HIP_KITCHEN=1)
    target_link_libraries(strata_kernels PRIVATE ${CMAKE_DL_LIBS})
    set(_strata_kitchen ON)   # its license text goes with the packages
  endif()
  # NVIDIA GPUs (contrib-llvm): cuDNN's SDPA and the VAEs' convolutions through cudnn-frontend (Apache-2.0,
  # header-only, the tag pinned here), which opens cuDNN at run time (libcudnn.so.9, cudnn64_9.dll: the user's
  # installation, not free software; without it the engine's own kernel).  cuDNN's headers (cudnn.h, the same for
  # Linux and Windows) are found under STRATA_CUDNN_ROOT, CUDNN_PATH or the CUDA toolkit's folder, outside a cross
  # build's roots too; the build goes on without them.
  set(STRATA_CUDNN_ROOT "" CACHE PATH "cuDNN's folder (its include/cudnn.h), for the image attention on NVIDIA GPUs")
  if(_strata_cuda_archs AND STRATA_LICENSE STREQUAL "contrib")
    find_path(_strata_cudnn_inc cudnn.h NO_CACHE NO_CMAKE_FIND_ROOT_PATH
              HINTS "${STRATA_CUDNN_ROOT}/include" "$ENV{CUDNN_PATH}/include" "${_strata_cuda_root}/include")
    if(_strata_cudnn_inc)
      include(FetchContent)
      FetchContent_Populate(strata_cudnn_fe QUIET
        URL https://github.com/NVIDIA/cudnn-frontend/archive/refs/tags/v1.35.0.tar.gz
        URL_HASH SHA256=45074c3c1c12c9c6efaba5de9c1716a35f99bf5ab36a2786f2d9b420fbcc3b44
        DOWNLOAD_EXTRACT_TIMESTAMP FALSE SOURCE_DIR ${CMAKE_BINARY_DIR}/_deps/strata_cudnn_fe-src
        SUBBUILD_DIR ${CMAKE_BINARY_DIR}/_deps/strata_cudnn_fe-subbuild)
      # built into strata_kernels_cuda_host (linked publicly by strata_kernels): plain models share kernels::cudnn_sdpa
      target_sources(strata_kernels_cuda_host PRIVATE src/kernels/xe/sdpa_cudnn.cpp)
      # the CUDA runtime's headers cudnn.h includes: on Windows the cross build's (above, oneMath's cuBLAS), as the
      # toolkit's can sit among the build machine's C library's
      set(_strata_cudnn_cuda_inc ${_strata_cuda_root}/include)
      if(WIN32 AND EXISTS "${STRATA_CUDA_WINDOWS_LIBS}/include/cuda_runtime_api.h")
        set(_strata_cudnn_cuda_inc ${STRATA_CUDA_WINDOWS_LIBS}/include)
      endif()
      # cudnn-frontend and cuDNN's headers are third-party: system includes keep clang-tidy's analyzer from
      # reporting their own fields (cudnn-frontend's uninitialized INode::tag) as findings in this source.
      target_include_directories(strata_kernels_cuda_host SYSTEM PRIVATE
                   ${strata_cudnn_fe_SOURCE_DIR}/include ${_strata_cudnn_inc})
      # -isystem (not -I): intel/llvm's -fsycl --cuda-path adds the toolkit's include as a late -internal-isystem
      # after /usr/include, so a plain -I gets deduplicated there and picks up /usr/include/cuda_runtime_api.h
      # (e.g. CUDA 12.4) on the host pass instead of the chosen toolkit's, compiling the wrong CUDART_VERSION.
      # Skip /usr/include itself: passing -isystem/usr/include breaks libstdc++'s #include_next <stdlib.h>.
      if(NOT _strata_cudnn_cuda_inc STREQUAL "/usr/include")
        set_property(SOURCE src/kernels/xe/sdpa_cudnn.cpp APPEND PROPERTY COMPILE_OPTIONS
                     "-isystem${_strata_cudnn_cuda_inc}")
      endif()
      set_property(SOURCE src/kernels/xe/sdpa_cudnn.cpp APPEND PROPERTY COMPILE_DEFINITIONS
                   CUDNN_FRONTEND_SKIP_JSON_LIB)
      if(WIN32)
        # cudnn-frontend's own loading takes only CUDA 13's runtime on Windows (v1.35.0's cudnn_frontend_shim.h stops
        # the build before it), so on Windows cuDNN and the CUDA runtime are linked by their import libraries
        # (cuDNN's lib/x64, STRATA_CUDA_WINDOWS_LIBS) and loaded when cuDNN is first used (/DELAYLOAD): the engine
        # starts without them, and open_cudnn loads them first, from where the user installed them.
        find_library(_strata_cudnn_lib cudnn NO_CACHE NO_CMAKE_FIND_ROOT_PATH REQUIRED
                     HINTS "${_strata_cudnn_inc}/../lib/x64" "${_strata_cudnn_inc}/../lib")
        # the runtime's DLL is named by its major version (cudart64_12.dll), the one of the headers it is built with
        file(STRINGS "${_strata_cudnn_cuda_inc}/cuda_runtime_api.h" _strata_cudart_ver
             REGEX "^#define CUDART_VERSION +[0-9]+")
        string(REGEX REPLACE ".* ([0-9]+)$" "\\1" _strata_cudart_ver "${_strata_cudart_ver}")
        math(EXPR _strata_cudart_major "${_strata_cudart_ver} / 1000")
        # and NVRTC, which only cudnn-frontend's experimental engines call (Sm100RmsNormSiluEngine: no graph of the
        # engine's), so its DLL (nvrtc64_120_0.dll) is never loaded
        target_link_libraries(strata_kernels_cuda_host PRIVATE ${_strata_cudnn_lib}
                              "${STRATA_CUDA_WINDOWS_LIBS}/cudart.lib"
                              "${STRATA_CUDA_WINDOWS_LIBS}/nvrtc.lib" delayimp)
        target_link_options(strata_kernels_cuda_host INTERFACE "LINKER:/DELAYLOAD:cudnn64_9.dll"
                            "LINKER:/DELAYLOAD:cudart64_${_strata_cudart_major}.dll"
                            "LINKER:/DELAYLOAD:nvrtc64_${_strata_cudart_major}0_0.dll")
      else()
        set_property(SOURCE src/kernels/xe/sdpa_cudnn.cpp APPEND PROPERTY COMPILE_DEFINITIONS
                     NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING)
      endif()
      set_property(SOURCE src/kernels/xe/sdpa_cudnn.cpp APPEND PROPERTY COMPILE_OPTIONS -w)   # its headers' warnings
      set_property(SOURCE src/kernels/xe/image_sdpa.cpp src/image/qi_vae.cpp src/image/mf_vae.cpp
                   src/image/yolo_detect.cpp src/image/hunyuanimage3_vae.cpp src/upscale/esrgan.cpp
                   src/image/aux_net.cpp src/image/qi_attn_train.cpp src/kernels/xe/prompt_attn.cpp
                   APPEND PROPERTY COMPILE_DEFINITIONS STRATA_CUDNN=1)
      target_link_libraries(strata_kernels_cuda_host PRIVATE ${CMAKE_DL_LIBS})
      set(_strata_cudnn_frontend ON)   # its license text goes with the packages
    else()
      message(STATUS "cuDNN's headers (cudnn.h) not found: the image attention on NVIDIA GPUs takes XeStrata's own "
                     "kernel (STRATA_CUDNN_ROOT gives cuDNN's folder)")
    endif()
  endif()
  if(STRATA_LICENSE STREQUAL "free")
    set(_strata_tune_build free)
  else()
    set(_strata_tune_build contrib-llvm)
  endif()
  set(_strata_tune_cuda 0)
  if(_strata_cuda_archs)
    set(_strata_tune_cuda 1)
  endif()
  set_property(SOURCE src/core/tune_cache.cpp APPEND PROPERTY COMPILE_DEFINITIONS
               STRATA_TUNE_BUILD_MODE="${_strata_tune_build}" STRATA_TUNE_ONEMATH=$<BOOL:$<TARGET_EXISTS:onemath>>
               STRATA_TUNE_ONEDNN=$<BOOL:${STRATA_ONEDNN}> STRATA_TUNE_CUDNN=$<BOOL:${_strata_cudnn_frontend}>
               STRATA_TUNE_AOTRITON=$<BOOL:$<TARGET_EXISTS:strata_sdpa_aotriton>>
               STRATA_TUNE_CUDA=${_strata_tune_cuda})
  target_link_libraries(strata_kernels PRIVATE ${CMAKE_DL_LIBS})
  # stb_image (third_party/main/stb, MIT or the Unlicense) for an edit's reference image: its implementation in
  # qi_image_io.cpp alone, its own warnings not the build's
  target_include_directories(strata_image SYSTEM PRIVATE third_party/main/stb)
  set_source_files_properties(src/image/qi_image_io.cpp PROPERTIES COMPILE_OPTIONS "-w")
  target_link_libraries(strata_image PUBLIC strata_prefill strata_video strata_vision)
  # the picture reader (xestrata-vision, on the GPU or the CPU): the engine's own vision encoder, and the image engine's
  # own reading and resizing of a picture (img_start's planes, img_crop's Pillow resize, qi_image_io's stb), so its
  # preprocessing is an edit's.
  add_executable(strata-vision tools/vision/strata_vision.cpp)
  target_link_libraries(strata-vision PRIVATE strata_image)
  strata_utf8_manifest(strata-vision)
  add_executable(strata-image-lora-probe src/image/lora_probe.cpp)
  target_link_libraries(strata-image-lora-probe PRIVATE strata_image)
  # the adapter's delta (y += scale (x A^T) B^T) against an FP64 reference: the plain form, a fused weight's rows, a
  # rank the matrix engines' accumulating product takes (fill the selftest's shapes with xmx_gemm's)
  add_test(NAME image_lora_selftest COMMAND strata-image-lora-probe selftest)
  add_executable(strata-image-probe src/image/qi_block_probe.cpp)
  target_link_libraries(strata-image-probe PRIVATE strata_image)
  add_executable(strata-image-dit-probe src/image/qi_dit_probe.cpp)
  target_link_libraries(strata-image-dit-probe PRIVATE strata_image)
  add_executable(strata-image-vae-probe src/image/qi_vae_probe.cpp)
  target_link_libraries(strata-image-vae-probe PRIVATE strata_image)
  # SAM 3's, BiRefNet's and Florence-2's parts against a reference's dumps (tools' scripts in the records), and
  # qi_sdpa_ex's shapes against FP64
  add_executable(strata-image-aux-probe src/image/aux_probe.cpp)
  target_link_libraries(strata-image-aux-probe PRIVATE strata_image)
  add_executable(strata-image-svg-probe src/image/unlimited_svg_probe.cpp)
  target_link_libraries(strata-image-svg-probe PRIVATE strata_image)
  add_executable(strata-image-text-probe src/image/qi_text_probe.cpp)
  target_link_libraries(strata-image-text-probe PRIVATE strata_image)
  # img_start's shared parts: a picture as each model's encoder reads its planar floats, the seed's noise as its DiT's
  # tokens take it (the host's work only: no GPU, no model)
  add_executable(img_start_test src/image/img_start_test.cpp)
  target_link_libraries(img_start_test PRIVATE strata_image)
  add_test(NAME img_start_test COMMAND img_start_test)
  # img_crop's host resize of a picture's planar floats, against PIL's own Image.resize of the same pictures (the
  # host's work only: no GPU, no model)
  add_executable(img_crop_test src/image/img_crop_test.cpp)
  target_link_libraries(img_crop_test PRIVATE strata_image)
  add_test(NAME img_crop_test COMMAND img_crop_test)
  # the VAE tiles' shared corners, sides and blend weights, against the formulas Qwen-Image's VAE, the Flux2 VAE and
  # a video's tiles read with before these parts were shared (the host's work only: no GPU, no model)
  add_executable(tile_sides_test src/image/tile_sides_test.cpp)
  target_link_libraries(tile_sides_test PRIVATE strata_image)
  add_test(NAME tile_sides_test COMMAND tile_sides_test)
  # the image attention (its 16-bit path and the int8 kernel) against FP64 (synthetic; --bench: a benchmark too)
  add_executable(qi_attn_parity src/image/qi_attn_parity.cpp)
  target_link_libraries(qi_attn_parity PRIVATE strata_image)
  add_test(NAME qi_attn_parity COMMAND qi_attn_parity)
  set_tests_properties(qi_attn_parity PROPERTIES LABELS slow)   # half a minute or more: ctest -LE slow skips it
  add_executable(w8_roundtrip_parity src/image/w8_roundtrip_parity.cpp)
  target_link_libraries(w8_roundtrip_parity PRIVATE strata_image)
  add_test(NAME w8_roundtrip_parity COMMAND w8_roundtrip_parity)
  set_tests_properties(w8_roundtrip_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  # the int8 attention's kept K means (I8Means): a slot's statistics, the kept-context cap and the reset (host only)
  add_executable(i8_means_test src/image/i8_means_test.cpp)
  target_link_libraries(i8_means_test PRIVATE strata_image)
  add_test(NAME i8_means_test COMMAND i8_means_test)
  set_tests_properties(i8_means_test PROPERTIES TIMEOUT 60)
  # the W8A8 inputs' rows at widths 1, 4 and 8 (rows_i8_width's choices): the same bits (synthetic)
  add_executable(rows_i8_width_parity src/image/rows_i8_width_parity.cpp)
  target_link_libraries(rows_i8_width_parity PRIVATE strata_image)
  add_test(NAME rows_i8_width_parity COMMAND rows_i8_width_parity)
  set_tests_properties(rows_i8_width_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  # the image engine's one unfold (qi_im2col16) against a host loop: the 8-channel form, the one-value form a 3-channel
  # patch embedding is left with, a dilated convolution's taps, a row wider than the layer and the 3D VAEs' frames
  add_executable(im2col_parity src/image/im2col_parity.cpp)
  target_link_libraries(im2col_parity PRIVATE strata_image)
  add_test(NAME im2col_parity COMMAND im2col_parity)
  set_tests_properties(im2col_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(seedvr2_convrot_parity src/image/seedvr2_convrot_parity.cpp)
  target_link_libraries(seedvr2_convrot_parity PRIVATE strata_image)
  add_test(NAME seedvr2_convrot_parity COMMAND seedvr2_convrot_parity)
  set_tests_properties(seedvr2_convrot_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  # kernels::i8_gemm_bf16 (CUTLASS's kernels on NVIDIA GPUs, comfy-kitchen's on AMD ones) against the library's int8
  # product, every value of the image models' product shapes (skipped where the GPU takes no such kernel)
  add_executable(i8_gemm_parity src/kernels/xe/i8_gemm_parity.cpp)
  target_link_libraries(i8_gemm_parity PRIVATE strata_image)
  add_test(NAME i8_gemm_parity COMMAND i8_gemm_parity)
  set_tests_properties(i8_gemm_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(gemm_w8a8_llm_parity src/prefill/gemm_w8a8_llm_parity.cpp)
  target_link_libraries(gemm_w8a8_llm_parity PRIVATE strata_prefill)
  add_test(NAME gemm_w8a8_llm_parity COMMAND gemm_w8a8_llm_parity)
  set_tests_properties(gemm_w8a8_llm_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the chunked DeltaNet scan (src/prefill/gdn_chunk.cpp) against an FP64 recurrence (skipped where the GPU takes none)
  add_executable(gdn_chunk_parity src/prefill/gdn_chunk_parity.cpp)
  target_link_libraries(gdn_chunk_parity PRIVATE strata_prefill)
  add_test(NAME gdn_chunk_parity COMMAND gdn_chunk_parity)
  set_tests_properties(gdn_chunk_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(strata-image-mf-probe src/image/mf_probe.cpp)
  target_link_libraries(strata-image-mf-probe PRIVATE strata_image)
  add_executable(strata-image-seedvr2-probe src/upscale/seedvr2_probe.cpp)
  target_link_libraries(strata-image-seedvr2-probe PRIVATE strata_image)
  add_executable(strata-image-sam3-track-probe src/image/sam3_track_probe.cpp)
  target_link_libraries(strata-image-sam3-track-probe PRIVATE strata_image)
  # the learning side's ops (src/image/mf_train.cpp), one at a time on the GPU, against
  # tools/image/mf_train_ref.py's NumPy gradients
  add_executable(strata-image-mf-train-probe src/image/mf_train_probe.cpp)
  target_link_libraries(strata-image-mf-train-probe PRIVATE strata_image)
  # the smallest training loop (card 5): the model, one step, and the safetensors file it writes
  add_executable(strata-image-mf-train src/image/mf_trainer.cpp src/image/train_sample.cpp
                 src/image/mf_train_main.cpp)
  strata_utf8_manifest(strata-image-mf-train)
  target_link_libraries(strata-image-mf-train PRIVATE strata_image)
  # a LoRA on Qwen-Image-2.1 as ai-toolkit trains one: its caches, its loop and one step for the reference to check
  add_executable(strata-image-qi-train src/image/qi_train_main.cpp src/image/train_sample.cpp)
  strata_utf8_manifest(strata-image-qi-train)
  target_link_libraries(strata-image-qi-train PRIVATE strata_image)
  # a LoRA on MOSS-Image as ai-toolkit trains one, from tools/image/mf_pre.py's caches (--cache ms; the samples read
  # by train_sample.cpp's mf_trainer_sample, as the Mage-Flow trainer's are)
  add_executable(strata-image-moss-train src/image/export_train_main.cpp src/image/train_sample.cpp)
  strata_utf8_manifest(strata-image-moss-train)
  target_compile_definitions(strata-image-moss-train PRIVATE STRATA_TRAIN_MODEL="moss-image")
  target_link_libraries(strata-image-moss-train PRIVATE strata_image)
  # a LoRA on Anima as ai-toolkit trains one, from tools/image/mf_pre.py's caches (--cache an): the same loop
  add_executable(strata-image-anima-train src/image/export_train_main.cpp src/image/train_sample.cpp)
  strata_utf8_manifest(strata-image-anima-train)
  target_compile_definitions(strata-image-anima-train PRIVATE STRATA_TRAIN_MODEL="anima")
  target_link_libraries(strata-image-anima-train PRIVATE strata_image)
  # a LoRA on P-H3-Image from tools/image/mf_pre.py's caches (--cache p_h3_image): the same loop
  add_executable(strata-image-p-h3-image-train src/image/export_train_main.cpp src/image/train_sample.cpp)
  strata_utf8_manifest(strata-image-p-h3-image-train)
  target_compile_definitions(strata-image-p-h3-image-train PRIVATE STRATA_TRAIN_MODEL="p-h3-image")
  target_link_libraries(strata-image-p-h3-image-train PRIVATE strata_image)
  # the learning preprocessing's own tool (docs/LORA_TRAIN.md "The latent and text-embedding disk caches"):
  # Mage-VAE's encoder and the text states on the inference's path, one image at a time, for tools/image/mf_pre.py
  add_executable(strata-image-mf-pre src/image/mf_pre.cpp)
  strata_utf8_manifest(strata-image-mf-pre)
  target_link_libraries(strata-image-mf-pre PRIVATE strata_image)
  add_executable(strata-image-moss-text-probe src/image/moss_text_probe.cpp)
  target_link_libraries(strata-image-moss-text-probe PRIVATE strata_image)
  add_executable(strata-image-moss-dit-probe src/image/moss_dit_probe.cpp)
  target_link_libraries(strata-image-moss-dit-probe PRIVATE strata_image)
  add_executable(moss_text_parity src/image/moss_text_parity.cpp)
  target_link_libraries(moss_text_parity PRIVATE strata_image)
  add_test(NAME moss_text_parity COMMAND moss_text_parity)
  set_tests_properties(moss_text_parity PROPERTIES LABELS slow)   # half a minute or more: ctest -LE slow skips it
  # the image models' text encoder on a synthetic Qwen3-VL: the M-RoPE's sections and DeepStack against the host's FP64
  add_executable(qwen3vl_text_parity src/image/qwen3vl_text_parity.cpp)
  target_link_libraries(qwen3vl_text_parity PRIVATE strata_image)
  add_test(NAME qwen3vl_text_parity COMMAND qwen3vl_text_parity)
  add_executable(moss_dit_parity src/image/moss_dit_parity.cpp)
  target_link_libraries(moss_dit_parity PRIVATE strata_image)
  add_test(NAME moss_dit_parity COMMAND moss_dit_parity)
  if(TARGET strata-image-mf-train-probe)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      add_test(NAME mf_train_parity
               COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/image/mf_train_ref.py
               --probe $<TARGET_FILE:strata-image-mf-train-probe>
               --dir ${CMAKE_CURRENT_BINARY_DIR}/mf-train --attn own)
      set_tests_properties(mf_train_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
      # the attention through the GPU maker's library (its FP16 gradients, a tolerance of their own; the engine's own
      # kernels where the GPU has no library)
      add_test(NAME mf_train_parity_library
               COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/image/mf_train_ref.py
               --probe $<TARGET_FILE:strata-image-mf-train-probe>
               --dir ${CMAKE_CURRENT_BINARY_DIR}/mf-train-library --attn library --op attn --op attnreal)
      set_tests_properties(mf_train_parity_library PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
      # one block against torch autograd: the same interpreter as the case above, and the script exits 77 where it
      # has no torch, so the test is always registered and skips by itself (an env-var condition here was dropped by
      # every reconfigure that ninja ran without it, and the suite quietly lost the test)
      add_test(NAME mf_block_parity
               COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/image/mf_train_torch_ref.py
               --probe $<TARGET_FILE:strata-image-mf-train-probe>
               --dir ${CMAKE_CURRENT_BINARY_DIR}/mf-block)
      set_tests_properties(mf_block_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
      # the same block with a norm's modulation pushed past FP16's reach (Mage-Flow's own at a high sigma), one norm a
      # test: the first's makes q, k and v read rows whose power of two is above 1 and v pass 65504 (v_scale 4), the
      # second's the MLP's rows.  The default cut keeps every row under kRowLim, so a scale an adapter drops (or v's)
      # passes it unseen.  Both at once put the GELU's inputs near 5.5e4, where FP16's rounding of one value (about
      # 27) moves the GELU's slope at the values near 0 and the gradients behind it by 1 to 4% in the engine and the
      # reference alike: that is FP16's reach, not a scale's, so the two run apart (2026-11-09, B70)
      add_test(NAME mf_block_parity_rows
               COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/image/mf_train_torch_ref.py
               --probe $<TARGET_FILE:strata-image-mf-train-probe>
               --dir ${CMAKE_CURRENT_BINARY_DIR}/mf-block-rows --big-norm1 1e5 --grad-tol 1e-2
               --adapter-grad-tol 1e-2)
      set_tests_properties(mf_block_parity_rows PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
      add_test(NAME mf_block_parity_rows_mlp
               COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/image/mf_train_torch_ref.py
               --probe $<TARGET_FILE:strata-image-mf-train-probe>
               --dir ${CMAKE_CURRENT_BINARY_DIR}/mf-block-rows-mlp --big-norm2 1e5 --grad-tol 1e-2
               --adapter-grad-tol 1e-2)
      set_tests_properties(mf_block_parity_rows_mlp PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
      # the preprocessing's host side and the cache shape, no GPU and no models: the bucket rule against SPEC's three
      # worked sizes, the cover and crop bookkeeping, and the two .npz files read back through the stub tool.  The
      # engine's own values are AMD's (tools/image/mf_pre.py --golden against the inference goldens, records' §)
      add_test(NAME mf_pre_cache
               COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/image/mf_pre.py --selftest)
      set_tests_properties(mf_pre_cache PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()
  endif()
  add_executable(strata-image-hunyuanimage3-probe src/image/hunyuanimage3_probe.cpp)
  target_link_libraries(strata-image-hunyuanimage3-probe PRIVATE strata_image)
  add_executable(strata-image-vision-probe src/image/qi_vision_probe.cpp)
  target_link_libraries(strata-image-vision-probe PRIVATE strata_image)
  add_executable(strata-image src/image/strata_image.cpp)
  strata_utf8_manifest(strata-image)
  target_link_libraries(strata-image PRIVATE strata_image)

  if(STRATA_BUILD_TESTS)
    add_executable(elementwise_parity src/kernels/elementwise_parity.cpp)
    target_link_libraries(elementwise_parity PRIVATE strata_kernels)
    target_compile_options(elementwise_parity PRIVATE -fno-fast-math -ffp-contract=off)
    add_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)
    # plan v0.3 P6: the i-quant kernels against gguf-py on real rows; needs logs/iq_fixture (tools/iq_fixture.py), so
    # it is built but not registered, as in the CUDA build.
    add_executable(iq_parity src/kernels/iq_parity.cpp)
    target_link_libraries(iq_parity PRIVATE strata_kernels)
    # native_mmvq, the decode's one quantized GEMV entry: every type it takes against ggml's to_float, and the types
    # it does not take throw (synthetic)
    add_executable(mmvq_parity src/kernels/mmvq_parity.cpp)
    target_include_directories(mmvq_parity PRIVATE third_party/main/ggml)
    target_link_libraries(mmvq_parity PRIVATE strata_kernels strata_kernels_cpu)
    add_test(NAME mmvq_parity COMMAND mmvq_parity)
    # the prompt's int8 expert products, in the form the GPU takes (Intel's XMX, NVIDIA's and AMD's matrix engines,
    # dp4a), against ggml's dequantizers on synthetic weights (.strata's rows against quant/sk_codecs.cpp's)
    add_executable(iq_mmq_parity src/kernels/iq_mmq_parity.cpp)
    target_include_directories(iq_mmq_parity PRIVATE third_party/main/ggml)
    target_link_libraries(iq_mmq_parity PRIVATE strata_kernels strata_kernels_cpu)
    add_test(NAME iq_mmq_parity COMMAND iq_mmq_parity --selftest)
    set_tests_properties(iq_mmq_parity PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(rope_parity src/kernels/rope_parity.cpp)
    target_link_libraries(rope_parity PRIVATE strata_kernels)
    add_test(NAME rope_parity COMMAND rope_parity --selftest)
    add_executable(router_top10_parity src/kernels/router_top10_parity.cpp)
    target_link_libraries(router_top10_parity PRIVATE strata_kernels)
    add_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)
    add_executable(glm5_parity src/kernels/glm5_parity.cpp)
    target_link_libraries(glm5_parity PRIVATE strata_kernels)
    target_include_directories(glm5_parity PRIVATE third_party/main/ggml)   # IQ1_S's block and grid (ggml-common.h)
    add_test(NAME glm5_parity COMMAND glm5_parity --selftest)
    add_executable(ernie5_5_parity src/kernels/ernie5_5_parity.cpp)
    target_link_libraries(ernie5_5_parity PRIVATE strata_kernels)
    add_test(NAME ernie5_5_parity COMMAND ernie5_5_parity)
    add_executable(suzume_parity src/kernels/suzume_parity.cpp)
    target_link_libraries(suzume_parity PRIVATE strata_kernels)
    add_test(NAME suzume_parity COMMAND suzume_parity)
    # the reads IGC 2.27 to 2.30 miscompile for Xe2 GPUs, through the runtime's workaround (AGENTS.md)
    add_executable(igc_gep_probe src/kernels/igc_gep_probe.cpp)
    target_link_libraries(igc_gep_probe PRIVATE strata_kernels)
    add_test(NAME igc_gep_probe COMMAND igc_gep_probe)
    add_executable(bf16_gemv_parity src/kernels/bf16_gemv_parity.cpp)
    target_link_libraries(bf16_gemv_parity PRIVATE strata_kernels)
    add_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)
    add_executable(quantize_act_parity src/kernels/quantize_act_parity.cpp)
    target_link_libraries(quantize_act_parity PRIVATE strata_kernels)
    target_compile_options(quantize_act_parity PRIVATE -fno-fast-math -ffp-contract=off)
    add_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)
    add_executable(qsa_parity src/kernels/qsa_parity.cpp)
    target_link_libraries(qsa_parity PRIVATE strata_kernels)
    add_test(NAME qsa_parity COMMAND qsa_parity --selftest)
    add_executable(qsa_scan_bench src/kernels/qsa_scan_bench.cpp)
    target_link_libraries(qsa_scan_bench PRIVATE strata_kernels)
    add_test(NAME twindex_selftest COMMAND qsa_scan_bench --selftest)
    # QSA selection against the 14 recorded reference fixtures (64 sampled positions each = 896).  The five
    # accepted deviations are listed by visit, position and block size in qsa_parity; any other deviation fails.
    # The fixtures live outside the tree: XESTRATA_QSA_896_FIXTURES names their directory, and the test skips
    # when it is absent.
    add_test(NAME qsa_selection_896_fixture COMMAND qsa_parity --qsa-896-fixture)
    set_tests_properties(qsa_selection_896_fixture PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
    # perf-review D-1: the prompt attention against the FP32 kernel and FP64 (a benchmark too: not a CTest case,
    # as in the CUDA build)
    add_executable(qsa_prompt_attn_parity src/kernels/qsa_prompt_attn_parity.cpp)
    target_link_libraries(qsa_prompt_attn_parity PRIVATE strata_kernels)
    # Four-query selected attention: exact union and FP64 output (portable matrix devices only).
    add_executable(qsa_gqa4_attn_parity src/kernels/qsa_gqa4_attn_parity.cpp)
    target_link_libraries(qsa_gqa4_attn_parity PRIVATE strata_kernels)
    add_test(NAME qsa_gqa4_attn_parity COMMAND qsa_gqa4_attn_parity)
    set_tests_properties(qsa_gqa4_attn_parity PROPERTIES SKIP_RETURN_CODE 77)
    # Stage 3a B9+A4 standalone probe (visit schedule + parameterized relpos/sink/gate GQA attention)
    add_executable(stage3_b9_a4_probe tests/core/stage3_b9_a4_probe.cpp)
    target_link_libraries(stage3_b9_a4_probe PRIVATE strata_kernels)
    add_test(NAME stage3_b9_a4_probe COMMAND stage3_b9_a4_probe)
    set_tests_properties(stage3_b9_a4_probe PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(stage3_3c_kernels_test tests/core/stage3_3c_kernels_test.cpp)
    target_link_libraries(stage3_3c_kernels_test PRIVATE strata_kernels)
    add_test(NAME stage3_3c_kernels_test COMMAND stage3_3c_kernels_test)
    set_tests_properties(stage3_3c_kernels_test PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(stage3_3d_drafter_test tests/core/stage3_3d_drafter_test.cpp)
    target_link_libraries(stage3_3d_drafter_test PRIVATE strata_engine strata_prefill strata_vision strata_spec)
    add_test(NAME stage3_3d_drafter_test COMMAND stage3_3d_drafter_test)
    set_tests_properties(stage3_3d_drafter_test PROPERTIES SKIP_RETURN_CODE 77)
    # the decode attention over every cell (Ornith-1.5's, Qwen3.5-9B's and llm-jp-4.1's full attention) against FP64
    # (synthetic)
    add_executable(qsa_dense_attn_parity src/kernels/qsa_dense_attn_parity.cpp)
    target_link_libraries(qsa_dense_attn_parity PRIVATE strata_kernels)
    add_test(NAME qsa_dense_attn_parity COMMAND qsa_dense_attn_parity)
    # the plain models' prompt attention (Qwen3.5-9B's 16/4 heads of 256) against FP64 (synthetic): the device's kernel
    # (WMMA on RDNA3 and RDNA4), and the FMA one
    add_executable(prompt_attn_parity src/kernels/prompt_attn_parity.cpp)
    target_link_libraries(prompt_attn_parity PRIVATE strata_kernels)
    add_test(NAME prompt_attn_parity COMMAND prompt_attn_parity)
    add_test(NAME prompt_attn_parity_fma COMMAND prompt_attn_parity)
    set_tests_properties(prompt_attn_parity_fma PROPERTIES ENVIRONMENT "XESTRATA_PROMPT_ATTN_MMA=0")
    # Plan v0.3 P7 / PR #21: INT8 and Q4_0 KV storage against host references (synthetic, no model).
    add_executable(kv_q8_parity src/kernels/kv_q8_parity.cpp)
    target_link_libraries(kv_q8_parity PRIVATE strata_kernels)
    add_test(NAME kv_q8_parity COMMAND kv_q8_parity)
    add_executable(kv_q4_parity src/kernels/kv_q4_parity.cpp)
    target_link_libraries(kv_q4_parity PRIVATE strata_kernels)
    add_test(NAME kv_q4_parity COMMAND kv_q4_parity)
    add_executable(kv_tcq_parity src/kernels/kv_tcq_parity.cpp)
    target_link_libraries(kv_tcq_parity PRIVATE strata_kernels)
    add_test(NAME kv_tcq_parity COMMAND kv_tcq_parity)
    # #783 PR-d: the batched K/V append (INT8, Q4_0, the hybrid fold) against the per-cell appends, memcmp
    add_executable(kv_steps_parity src/kernels/kv_steps_parity.cpp)
    target_link_libraries(kv_steps_parity PRIVATE strata_kernels)
    add_test(NAME kv_steps_parity COMMAND kv_steps_parity)
    # #783 PR-c: the multi-token router against the single one, the combine against its contract's host replay
    add_executable(native_multi_parity src/kernels/native_multi_parity.cpp)
    target_link_libraries(native_multi_parity PRIVATE strata_kernels)
    add_test(NAME native_multi_parity COMMAND native_multi_parity)
    # #783 PR-g: the multi-token hyper-connection write against the per-token one, memcmp
    add_executable(gr_multi_parity src/kernels/gr_multi_parity.cpp)
    target_link_libraries(gr_multi_parity PRIVATE strata_kernels)
    add_test(NAME gr_multi_parity COMMAND gr_multi_parity)
    # #783 PR-e: the verify window's device-built expert plan against a host replay of its contract
    add_executable(resident_plan_parity src/kernels/resident_plan_parity.cpp)
    target_link_libraries(resident_plan_parity PRIVATE strata_kernels)
    add_test(NAME resident_plan_parity COMMAND resident_plan_parity)
    # KV streaming: streamed vs resident attention, bitwise (synthetic, no model).
    add_executable(kv_stream_parity src/kernels/kv_stream_parity.cpp)
    target_link_libraries(kv_stream_parity PRIVATE strata_kernels)
    add_test(NAME kv_stream_parity COMMAND kv_stream_parity)
    set_tests_properties(kv_stream_parity PROPERTIES LABELS slow)   # half a minute or more: ctest -LE slow skips it
    add_executable(gdn_parity src/kernels/gdn_parity.cpp)
    target_link_libraries(gdn_parity PRIVATE strata_kernels)
    add_test(NAME gdn_parity COMMAND gdn_parity --selftest)
    add_executable(gr_parity src/kernels/gr_parity.cpp)
    target_link_libraries(gr_parity PRIVATE strata_kernels)
    add_test(NAME gr_parity COMMAND gr_parity --selftest)
    add_executable(cvec_parity src/kernels/cvec_parity.cpp)
    target_link_libraries(cvec_parity PRIVATE strata_kernels)
    add_test(NAME cvec_parity COMMAND cvec_parity)
    add_executable(s_gemv_parity src/kernels/s_gemv_parity.cpp)
    target_link_libraries(s_gemv_parity PRIVATE strata_kernels)
    add_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)
    add_executable(s_gemv_q8k_parity src/kernels/s_gemv_q8k_parity.cpp)
    target_link_libraries(s_gemv_q8k_parity PRIVATE strata_kernels)
    add_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)
    add_executable(dequant_s2_parity src/kernels/dequant_s2_parity.cpp)
    target_link_libraries(dequant_s2_parity PRIVATE strata_kernels)
    add_test(NAME dequant_s2_parity COMMAND dequant_s2_parity --selftest)
    add_executable(s2_gemv_parity src/kernels/s2_gemv_parity.cpp)
    target_link_libraries(s2_gemv_parity PRIVATE strata_kernels)
    add_test(NAME s2_gemv_parity COMMAND s2_gemv_parity --selftest)
    add_executable(s2_gemv_q8_parity src/kernels/s2_gemv_q8_parity.cpp)
    target_link_libraries(s2_gemv_q8_parity PRIVATE strata_kernels)
    add_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)
    add_executable(shared_expert_parity src/kernels/shared_expert_parity.cpp)
    target_link_libraries(shared_expert_parity PRIVATE strata_kernels)
    add_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)
    add_executable(sampler_parity src/kernels/sampler_parity.cpp)
    target_link_libraries(sampler_parity PRIVATE strata_kernels)
    add_test(NAME sampler_parity COMMAND sampler_parity --selftest)
    if(TARGET strata_xgrammar)
      # the .yskn products on the GPU (decode, the prompt's FP16 rows and rotations) against the CPU reference, on a
      # synthetic container; the reader compiles in (picojson through strata_xgrammar's include)
      add_executable(yskn_parity src/kernels/yskn_parity.cpp src/artifact/yskn.cpp)
      target_link_libraries(yskn_parity PRIVATE strata_kernels strata_kernels_cpu strata_xgrammar)
      add_test(NAME yskn_parity COMMAND yskn_parity --selftest)
    endif()
    add_test(NAME device_selftest COMMAND strata-device --selftest)
    set_tests_properties(elementwise_parity device_selftest PROPERTIES TIMEOUT 60)
  endif()
  configure_file(cmake/BUILD.json.in BUILD.json @ONLY)
endif()

# ---- strata_kernels_cpu (P2.S3) ----
#
# A SEPARATE LIBRARY from `strata_kernels`, and AVX-512 options are set on the SOURCE rather than on the target
# so that the flag applies only to the TU that needs it.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI); without the flag the compiler reports undeclared intrinsics;
#   * a TU compiled with AVX-512 enabled may use those instructions anywhere, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests, exactly as P2.S3 specifies.
# Plan v0.3 P6: speculation components that need no GPU.
add_library(strata_spec STATIC src/spec/suffix_drafter.cpp src/spec/ngram_chain.cpp src/spec/controller.cpp
                             src/spec/draft_policy.cpp
                             src/spec/drafter_policy.cpp src/spec/draft_probe.cpp src/spec/static_drafter.cpp
            src/spec/draft_source.cpp src/spec/guess_gate.cpp
            src/spec/copy_edit.cpp src/spec/wide_copy.cpp src/spec/spec_tree.cpp)
target_include_directories(strata_spec PUBLIC include)
if(STRATA_BUILD_TESTS)
  add_executable(suffix_drafter_test src/spec/suffix_drafter_test.cpp)
  target_link_libraries(suffix_drafter_test PRIVATE strata_spec)
  add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
  add_executable(controller_test src/spec/controller_test.cpp)
  target_link_libraries(controller_test PRIVATE strata_spec)
  add_test(NAME controller_test COMMAND controller_test)
  add_executable(draft_policy_test src/spec/draft_policy_test.cpp)
  target_link_libraries(draft_policy_test PRIVATE strata_spec)
  add_test(NAME draft_policy_test COMMAND draft_policy_test)
  add_executable(drafter_policy_test src/spec/drafter_policy_test.cpp)
  target_link_libraries(drafter_policy_test PRIVATE strata_spec)
  add_test(NAME drafter_policy_test COMMAND drafter_policy_test)
  add_executable(draft_probe_test src/spec/draft_probe_test.cpp)
  target_link_libraries(draft_probe_test PRIVATE strata_spec)
  add_test(NAME draft_probe_test COMMAND draft_probe_test)
  add_executable(window_rule_test src/spec/window_rule_test.cpp)
  target_link_libraries(window_rule_test PRIVATE strata_spec)
  add_test(NAME window_rule_test COMMAND window_rule_test)
  add_executable(spec_start_test src/spec/spec_start_test.cpp)
  target_include_directories(spec_start_test PRIVATE include)
  add_test(NAME spec_start_test COMMAND spec_start_test)
  add_executable(message_boundary_test src/program/message_boundary_test.cpp)
  target_include_directories(message_boundary_test PRIVATE include)
  add_test(NAME message_boundary_test COMMAND message_boundary_test)
  add_executable(vision_loan_test src/core/vision_loan_test.cpp)
  target_include_directories(vision_loan_test PRIVATE include)
  add_test(NAME vision_loan_test COMMAND vision_loan_test)
  # the serve loop's conversation-cache retention policy (header-only, no library to link)
  add_executable(conv_cache_test src/program/conv_cache_test.cpp)
  target_include_directories(conv_cache_test PRIVATE include)
  add_test(NAME conv_cache_test COMMAND conv_cache_test)
  # the layer split's pure rules (header-only, no GPU; upstream 1c6c82ef, cb6c549c, a22a0e8c): the automatic split's
  # minimum stage size, the --batch-groups resolution and which path builds the draft layer's prompt K/V
  foreach(rule_test split_rules_test batch_groups_test draft_kv_plan_test)
    add_executable(${rule_test} src/program/${rule_test}.cpp)
    target_include_directories(${rule_test} PRIVATE include)
    add_test(NAME ${rule_test} COMMAND ${rule_test})
  endforeach()
  # --serve's parked conversations (upstream ccc660b-cecf697): the cache's ownership and matching, and the RAM
  # admission's MemAvailable parsing (host only)
  add_executable(conversation_cache_test src/core/conversation_cache_test.cpp)
  target_include_directories(conversation_cache_test PRIVATE include)
  add_test(NAME conversation_cache_test COMMAND conversation_cache_test)
  add_executable(watchdog_limits_test src/core/watchdog_limits_test.cpp)
  target_include_directories(watchdog_limits_test PRIVATE include)
  add_test(NAME watchdog_limits_test COMMAND watchdog_limits_test)
  if(STRATA_ZSTD_LIB)
    add_executable(strata_reader_layout_test tests/quant/strata_reader_layout_test.cpp src/artifact/strata_reader.cpp)
    target_include_directories(strata_reader_layout_test PRIVATE include tests/quant)
    if(WIN32)
      get_filename_component(_strata_zstd_libdir "${STRATA_ZSTD_LIB}" DIRECTORY)
      target_include_directories(strata_reader_layout_test PRIVATE "${_strata_zstd_libdir}/../include")
    endif()
    target_link_libraries(strata_reader_layout_test PRIVATE ${STRATA_ZSTD_LIB})
    add_test(NAME strata_reader_layout_test COMMAND strata_reader_layout_test)
  endif()
  add_executable(ink_draft_rule_test tests/core/ink_draft_rule_test.cpp)
  target_include_directories(ink_draft_rule_test PRIVATE include)
  add_test(NAME ink_draft_rule_test COMMAND ink_draft_rule_test)
  add_executable(ink_vision_policy_test tests/core/ink_vision_policy_test.cpp)
  target_include_directories(ink_vision_policy_test PRIVATE include)
  add_test(NAME ink_vision_policy_test COMMAND ink_vision_policy_test)
  # a speed switch's three settings and the choice its first windows make (header-only, no GPU)
  add_executable(auto_pick_test src/core/auto_pick_test.cpp)
  target_include_directories(auto_pick_test PRIVATE include)
  add_test(NAME auto_pick_test COMMAND auto_pick_test)
  # the second GPU's role in --layer-split auto: the helper window prediction and the choice (header-only, no GPU)
  add_executable(split_role_test src/core/split_role_test.cpp)
  target_include_directories(split_role_test PRIVATE include)
  add_test(NAME split_role_test COMMAND split_role_test)
  add_executable(conversation_memory_test src/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  add_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  # the session files of SAVE / RESTORE (upstream aa17fe86): format, identity and the refusals (host only)
  add_executable(conversation_file_test src/core/conversation_file_test.cpp src/core/conversation_file.cpp)
  target_include_directories(conversation_file_test PRIVATE include)
  add_test(NAME conversation_file_test COMMAND conversation_file_test)
  # --conversation-save async disk queue (host only): enqueue, flush, zero-I/O pending hit, supersede drop, limits
  add_executable(conversation_disk_test src/core/conversation_disk_test.cpp src/core/conversation_disk.cpp
                                        src/core/prefix_cache.cpp)
  target_include_directories(conversation_disk_test PRIVATE include)
  target_link_libraries(conversation_disk_test PRIVATE strata_platform)
  if(STRATA_BLOSC2_INCLUDE AND STRATA_BLOSC2_LIB)
    target_include_directories(conversation_disk_test PRIVATE ${STRATA_BLOSC2_INCLUDE})
    target_compile_definitions(conversation_disk_test PRIVATE STRATA_HAVE_BLOSC2=1)
    target_link_libraries(conversation_disk_test PRIVATE ${STRATA_BLOSC2_LIB})
  endif()
  add_test(NAME conversation_disk_test COMMAND conversation_disk_test)
  # SAVE's opt-in reclaim (--session-save-reclaim, upstream 73ed39ae): which host caches go, in which order, and that
  # the RAM check runs again after each step
  add_executable(session_save_reclaim_test src/core/session_save_reclaim_test.cpp src/core/conversation_file.cpp)
  target_include_directories(session_save_reclaim_test PRIVATE include)
  add_test(NAME session_save_reclaim_test COMMAND session_save_reclaim_test)
  # available_host_bytes(): MemAvailable, the cgroup limits and the operator's --memory-limit-mib cap on fixture
  # directories (upstream daa76552) - no GPU
  add_executable(memory_guard_test tests/core/memory_guard_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(memory_guard_test PRIVATE include)
  add_test(NAME memory_guard_test COMMAND memory_guard_test)
  # a request's logit_bias line (upstream dcc6f756): the parser, no GPU
  add_executable(logit_bias_test src/core/logit_bias_test.cpp)
  target_include_directories(logit_bias_test PRIVATE include)
  add_test(NAME logit_bias_test COMMAND logit_bias_test)
  # upstream 711a7e937: the stall report's list of GPU streams a host may wait on, and its lines (faked queries, no GPU)
  add_executable(stream_watch_test tests/core/stream_watch_test.cpp)
  target_include_directories(stream_watch_test PRIVATE include)
  add_test(NAME stream_watch_test COMMAND stream_watch_test)
  # upstream 89f4fa18: the run manifest (XESTRATA_MANIFEST), off by default, the same text in any order - no GPU
  add_executable(run_manifest_test tests/core/run_manifest_test.cpp)
  target_include_directories(run_manifest_test PRIVATE include)
  target_link_libraries(run_manifest_test PRIVATE strata_platform)
  add_test(NAME run_manifest_test COMMAND run_manifest_test)
  set_tests_properties(memory_guard_test PROPERTIES TIMEOUT 60)
endif()

add_library(strata_kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
            src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/hadamard.cpp
            src/kernels/cpu/kq_avx2.cpp src/kernels/cpu/bf16_gemm.cpp src/kernels/cpu/bf16_gemm_avx2.cpp
            src/kernels/cpu/bf16_gemm_avx512.cpp
            src/kernels/cpu/i8_gemm.cpp src/kernels/cpu/i8_gemm_vnni.cpp src/kernels/cpu/i8_gemm_avx512.cpp
            src/kernels/cpu/cpu_ops.cpp src/kernels/cpu/vision_cpu.cpp src/kernels/cpu/vision_cpu_avx2.cpp
            src/kernels/cpu/vision_cpu_avx512.cpp src/kernels/cpu/resize_rows.cpp src/kernels/cpu/resize_rows_avx2.cpp
            src/kernels/cpu/latent_rows.cpp src/kernels/cpu/pinned_copy.cpp
            src/quant/sk_codecs.cpp src/quant/sk_codecs_avx512.cpp
            src/artifact/rad_reader.cpp src/kernels/cpu/iqr_cpu.cpp src/kernels/cpu/iqr_moe_cpu.cpp)
target_include_directories(strata_kernels_cpu PUBLIC include)
# Plan v0.3 P6: only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
# `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
set(STRATA_AVX512_FLAGS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
set_source_files_properties(src/kernels/cpu/expert.cpp
                            PROPERTIES COMPILE_OPTIONS "${STRATA_AVX512_FLAGS}")
# .strata S_K / SF4 / MX8 AVX-512 VNNI kernels use F+BW+VL+VNNI+F16C+FMA (no VBMI or DQ),
# matching cpu_avx512_latent_ok() so Cascade Lake servers also take the AVX-512 VNNI path.
set_source_files_properties(src/quant/sk_codecs_avx512.cpp
                            PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-mf16c;-mfma")
set_source_files_properties(src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/kq_avx2.cpp
                            PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
# The CPU forwards' matrix products (EmbeddingGemma 2, the plain dense model on the CPU): the BF16 x FP32 one
# (bf16_gemm.hpp) and the int8 x int8 one (i8_gemm.hpp).  Each keeps its packing, scalar reference and dispatch on the
# baseline x86-64 and its vector copies in a file of their own with the AVX2 flags.  -mavxvnni is NOT put on a file:
# the VNNI intrinsics are used only inside functions marked target("avxvnni"), the rule below.
set_source_files_properties(src/kernels/cpu/bf16_gemm_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
set_source_files_properties(src/kernels/cpu/bf16_gemm_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx2;-mfma")
# the CPU vision encoder's rows (vision_cpu.hpp): the LayerNorm, the GELU, the softmax and the RoPE, eight floats wide
# where cpu_avx2_ok() and sixteen where the BF16 product takes its AVX-512 kernel; each copy its own file and flags
set_source_files_properties(src/kernels/cpu/vision_cpu_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
set_source_files_properties(src/kernels/cpu/vision_cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx2;-mfma")
# the rows' pass of the image engine's host resize (resize_rows.hpp): the AVX2 copy, and the VNNI ones in functions
# marked target("avxvnni") / target("avx512f,avx512vl,avx512vnni"), as i8_gemm_vnni.cpp's
set_source_files_properties(src/kernels/cpu/resize_rows_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
# The AVX-512 VNNI copy is compiled the same way: its functions alone are target("avx512f,avx512vnni").
set_source_files_properties(src/kernels/cpu/i8_gemm_vnni.cpp src/kernels/cpu/i8_gemm_avx512.cpp
                            PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
# the latent MoE's CPU U rows (latent_rows.hpp): the AVX2 / AVX-VNNI / AVX-512 VNNI copies are target-attribute
# functions in the anonymous namespace, chosen by latent_u_row's cpu reports.  The file gets NO wide flags: its
# dispatcher and scalar form stay on the baseline x86-64 (a non-AVX2 CPU takes the scalar), so it is a wide-ISA
# object for check_isa_guard.py without a file-level -mavx2/-mavx512.
# AVX-VNNI (Alder Lake, Sapphire Rapids and later; upstream b211ba17): the AVX-2 expert kernels' vpdpwssd / vpdpbusd
# copies (q2_avx2.cpp, iq_avx2.cpp; *_rows.inl), taken at run time where cpu_avxvnni_ok().  Only those functions are
# compiled with target("avxvnni") - never -mavxvnni on a file, which would let the compiler use it anywhere.  A compiler
# without the intrinsics builds the files without the copies.
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
check_cxx_source_compiles([=[
#include <immintrin.h>
__attribute__((target("avxvnni")))
static __m256i dots(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_dpwssd_avx_epi32(a, a, b), a, b); }
int main() {
    volatile int x = 1;
    return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] STRATA_HAVE_AVXVNNI_INTRINSICS)
unset(CMAKE_REQUIRED_FLAGS)
if(STRATA_HAVE_AVXVNNI_INTRINSICS)
  set(_strata_avxvnni STRATA_AVXVNNI=1)
  target_compile_definitions(strata_kernels_cpu PRIVATE STRATA_HAVE_AVXVNNI=1)
else()
  set(_strata_avxvnni STRATA_AVXVNNI=0)
endif()
set_property(SOURCE src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/canon_expert.cpp APPEND PROPERTY COMPILE_DEFINITIONS
             ${_strata_avxvnni})
# the int8 product needs the same answer twice: the kernel file to know whether to define the VNNI copy, the
# dispatch file to know whether the VNNI copy exists to be reached.
set_property(SOURCE src/kernels/cpu/i8_gemm.cpp src/kernels/cpu/i8_gemm_vnni.cpp src/kernels/cpu/i8_gemm_avx512.cpp
             src/kernels/cpu/resize_rows.cpp src/kernels/cpu/resize_rows_avx2.cpp src/quant/sk_codecs.cpp
             src/kernels/cpu/iqr_cpu.cpp
             APPEND PROPERTY
             COMPILE_DEFINITIONS ${_strata_avxvnni})
# AVX-VNNI-INT8 (Arrow Lake, Lunar Lake and later): the int8 product's vpdpbssd copy (i8_gemm_rows.inl), in functions
# with target("avxvnniint8") only.  A compiler without the intrinsics builds no such copy, and the others run.
set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma")
check_cxx_source_compiles([=[
#include <immintrin.h>
__attribute__((target("avxvnniint8")))
static __m256i dots(__m256i a, __m256i b) { return _mm256_dpbssd_epi32(a, a, b); }
int main() {
    volatile int x = 1;
    return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] STRATA_HAVE_AVXVNNIINT8_INTRINSICS)
unset(CMAKE_REQUIRED_FLAGS)
if(STRATA_HAVE_AVXVNNIINT8_INTRINSICS)
  set_property(SOURCE src/kernels/cpu/i8_gemm.cpp src/kernels/cpu/i8_gemm_vnni.cpp src/kernels/cpu/iqr_cpu.cpp
               APPEND PROPERTY
               COMPILE_DEFINITIONS STRATA_AVXVNNIINT8=1)
endif()
find_package(Threads REQUIRED)
target_link_libraries(strata_kernels_cpu PUBLIC Threads::Threads strata_platform)

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp.  ggml is built static from a llama.cpp checkout: a local one
# with -DSTRATA_GGML_DIR=..., otherwise the pinned upstream commit (third_party/main/ggml/VERSION.txt).
set(STRATA_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the pinned commit)")
if(STRATA_NATIVE_EXPERTS)
  enable_language(C)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  if(STRATA_PORTABLE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    foreach(ggml_isa GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
      set(${ggml_isa} ON CACHE BOOL "" FORCE)
    endforeach()
  else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
  endif()
  if(STRATA_GGML_DIR)
    add_subdirectory(${STRATA_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  else()
    include(FetchContent)
    FetchContent_Declare(strata_llamacpp
      GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
      GIT_TAG 3cf03257f219afbe7334045ff7c6a06ac68c627d
      GIT_SHALLOW FALSE)
    FetchContent_GetProperties(strata_llamacpp)
    if(NOT strata_llamacpp_POPULATED)
      FetchContent_Populate(strata_llamacpp)
    endif()
    add_subdirectory(${strata_llamacpp_SOURCE_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  endif()
  # ggml's own C sources, built by clang for the MSVC ABI, redefine static_assert as a macro and use anonymous
  # structs in unions on purpose (ggml-common.h, ggml-impl.h); clang warns of both there and nowhere else.  ggml's
  # targets alone, on Windows alone, so XeStrata's files keep the warnings
  if(WIN32)
    foreach(ggml_target ggml-base ggml-cpu ggml)
      if(TARGET ${ggml_target})
        target_compile_options(${ggml_target} PRIVATE -Wno-keyword-macro -Wno-gnu-anonymous-struct
                               -Wno-nested-anon-types)
      endif()
    endforeach()
  endif()
  # part of strata_kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
  # one-pass static linking has no cycle to resolve)
  target_sources(strata_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
                                           src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/canon_expert.cpp
                                           src/kernels/cpu/tq_cpu.cpp src/kernels/cpu/tq_avx2.cpp
                                           src/kernels/cpu/tq_avx512.cpp src/kernels/cpu/nvfp4_avx2.cpp
                                           src/kernels/cpu/nvfp4_avx512.cpp)
  # NVFP4's CPU rows (Edge0's latent experts): an AVX2 and an AVX-512 VNNI copy, chosen at run time (native_expert.cpp)
  set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS "${STRATA_AVX512_FLAGS}")
  # the trellis types' CPU rows (Gyro, tq_cpu.hpp): AVX2 and AVX-512 copies of the scalar kernel, chosen at run time
  set_source_files_properties(src/kernels/cpu/tq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(src/kernels/cpu/tq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${STRATA_AVX512_FLAGS}")
  target_include_directories(strata_kernels_cpu PRIVATE third_party/main/ggml)
  set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${STRATA_AVX512_FLAGS}")
  set_source_files_properties(src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/canon_expert.cpp
                              PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_property(SOURCE src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/tq_avx2.cpp
               APPEND PROPERTY COMPILE_DEFINITIONS ${_strata_avxvnni})
  target_link_libraries(strata_kernels_cpu PUBLIC ggml-cpu ggml-base)
  target_compile_definitions(strata_kernels_cpu PUBLIC STRATA_NATIVE_EXPERTS=1)
  if(STRATA_BUILD_TESTS)
    # the Q5_1 block dequantizer (a Q5_1 PLE table, upstream #651) against ggml's, synthetic blocks: no model, no GPU
    add_executable(dequant_q5_1_test tests/core/dequant_q5_1_test.cpp)
    target_link_libraries(dequant_q5_1_test PRIVATE strata_artifact ggml-base)
    add_test(NAME dequant_q5_1_test COMMAND dequant_q5_1_test)
    # the latent MoE pack's readers (Edge0's D/U, A, labels, v6 manifest, column scales): synthetic packs and the
    # real Edge0 manifests, the layouts against ggml's own.  No model, no GPU, no engine (the reader compiles in)
    add_executable(latent_pack_test tests/core/latent_pack_test.cpp src/core/latent.cpp)
    target_link_libraries(latent_pack_test PRIVATE strata_artifact ggml-base)
    add_test(NAME latent_pack_test COMMAND latent_pack_test)
    # the latent MoE layer's references against each other (float vs the scalar integer chains), both widths and
    # both D/U formats: no model, no GPU.  The GPU parity is latent_parity
    add_executable(latent_ref_test tests/kernels/latent_ref_test.cpp)
    target_include_directories(latent_ref_test PRIVATE src/kernels)
    target_link_libraries(latent_ref_test PRIVATE strata_artifact ggml-cpu ggml-base)
    add_test(NAME latent_ref_test COMMAND latent_ref_test)
    set_tests_properties(latent_ref_test PROPERTIES TIMEOUT 600)
    # the AVX-2 expert kernels' variants (iq_avx2.cpp, q2_avx2.cpp: gathered, AVX-VNNI) bit for bit against each other
    # at 1..8 tokens and against ggml-cpu's dot, on random blocks (upstream a7336175, b211ba17); --bench: ms per expert
    add_executable(iq_avx2_parity src/kernels/cpu/iq_avx2_parity.cpp)
    target_link_libraries(iq_avx2_parity PRIVATE strata_kernels_cpu)
    add_test(NAME iq_avx2_parity COMMAND iq_avx2_parity)
    # the AVX-2 Q8_K activation quantizer against ggml's, byte for byte (upstream 5208b320; --bench: its time)
    add_executable(q8k_quant_parity src/kernels/cpu/q8k_quant_parity.cpp)
    target_link_libraries(q8k_quant_parity PRIVATE strata_kernels_cpu)
    add_test(NAME q8k_quant_parity COMMAND q8k_quant_parity)
    # the AVX-2 Q2_0 bit-plane kernel (the default; upstream 2467bb68: opt-in) against the plain one
    add_executable(q2_bitplane_parity src/kernels/cpu/q2_bitplane_parity.cpp)
    target_link_libraries(q2_bitplane_parity PRIVATE strata_kernels_cpu)
    add_test(NAME q2_bitplane_parity COMMAND q2_bitplane_parity)
    # --pool-tasks: the batched expert phases cut into any task count, bitwise the default cut (upstream 6b1e303f)
    add_executable(pool_tasks_test src/kernels/cpu/pool_tasks_test.cpp)
    target_link_libraries(pool_tasks_test PRIVATE strata_kernels_cpu)
    add_test(NAME pool_tasks_test COMMAND pool_tasks_test)
    set_tests_properties(pool_tasks_test PROPERTIES TIMEOUT 180)
  endif()
  if(STRATA_ENABLE_XE AND STRATA_BUILD_TESTS)
    # one native expert three ways on real GGUF rows (float reference, CPU, GPU): needs shard 1, not in CTest
    add_executable(native_expert_parity src/kernels/native_expert_parity.cpp)
    target_include_directories(native_expert_parity PRIVATE third_party/main/ggml)
    target_link_libraries(native_expert_parity PRIVATE strata_kernels strata_kernels_cpu strata_artifact)
    # the latent MoE layer (Edge0's D -> A -> U -> combine) on the engine's kernels at both published widths and
    # both D/U formats, against latent_ref.hpp's references (no GPU: skipped; the references alone: latent_ref_test)
    add_executable(latent_parity src/kernels/latent_parity.cpp)
    target_include_directories(latent_parity PRIVATE third_party/main/ggml)
    target_link_libraries(latent_parity PRIVATE strata_kernels strata_kernels_cpu strata_artifact)
    add_test(NAME latent_parity COMMAND latent_parity)
    set_tests_properties(latent_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    # the BF16 token embedding (--embd-gguf) gathered and dequantized bit for bit: synthetic, so in CTest
    add_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
    # bih3 R1Q2 matrix rows, K=2..14, against the scalar CPU reference
    add_test(NAME native_expert_parity_bih3_mmvq COMMAND native_expert_parity --bih3-mmvq)
    set_tests_properties(native_expert_parity_bih3_mmvq PROPERTIES TIMEOUT 120)
    add_test(NAME native_expert_parity_bih3_grouped COMMAND native_expert_parity --bih3-grouped)
    set_tests_properties(native_expert_parity_bih3_grouped PROPERTIES TIMEOUT 120)
    # UD-Q4_K_XL's expert pairs (and Q8_0 alone) and OrcaRouter Q4_K_S's q4_K/q5_0 on synthetic ggml-quantized
    # weights at 2560/640 (upstream efeffd8, d652cd6): GPU and CPU experts against the float reference, GPU
    # dequantizers against to_float
    # q5_0/q8_0 (Q5_0 gate/up, a llama-quantize "_M" file), q4_0/q4_0 and q4_0/q4_1 (a plain llama-quantize Q4_0 file:
    # gate/up Q4_0, down Q4_0 on 42 layers and Q4_1 on 6; upstream 16bdc707)
    # q6_K/q8_0: Unsloth's UD-Q6_K_XL experts (upstream 87659162)
    # at Ornith-1.5's shape (2048/512): its official files' experts (Q6_K, Q4_K and Q5_K down, Q8_0, BF16) and its
    # GSQ-RCO files' (Q2_K and Q3_K both ways); at llm-jp-4.1's (2560/960): Q4_K with its Q8_0 and Q5_0 down; at
    # Edge0's latent widths (1792/640, 1280/640): its Q3_K packs' and its NVFP4 packs' experts (the tail's scales)
    foreach(pair q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q8_0/q8_0 q4_K/q5_0 iq3_xxs/iq4_nl q5_0/q8_0 q4_0/q4_0 q4_0/q4_1
                 q6_K/q8_0 q6_K/q6_K@2048x512 q4_K/q4_K@2048x512 q5_K/q5_K@2048x512 q8_0/q8_0@2048x512
                 bf16/bf16@2048x512 q2_K/q3_K@2048x512 q3_K/q2_K@2048x512 q4_K/q8_0@2560x960 q4_K/q5_0@2560x960
                 q3_K/iq4_nl@1792x640 q3_K/iq4_nl@1280x640 nvfp4/nvfp4@1792x640 nvfp4/nvfp4@1280x640)
      string(REPLACE "/" "_" pair_name "${pair}")
      string(REPLACE "@" "_" pair_name "${pair_name}")
      add_test(NAME native_expert_parity_${pair_name} COMMAND native_expert_parity --synthetic ${pair})
      set_tests_properties(native_expert_parity_${pair_name} PROPERTIES TIMEOUT 120)
    endforeach()
    # upstream 5d56ff8c0, c1d5e4d5e: the Unsloth v3.1 Qwen3.8-Flash-Next mixes - IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
    # IQ3_XXS and IQ4_XS gate/up with Q2_0, IQ4_NL, Q5_0 and Q8_0 down, at hidden 2560 / FF 640
    foreach(gu iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq4_xs)
      foreach(down q2_0 iq4_nl q5_0 q8_0)
        if(gu STREQUAL "iq3_xxs" AND down STREQUAL "iq4_nl")
          continue()   # in the list above already
        endif()
        add_test(NAME native_expert_parity_${gu}_${down} COMMAND native_expert_parity --synthetic ${gu}/${down})
        set_tests_properties(native_expert_parity_${gu}_${down} PROPERTIES TIMEOUT 120)
      endforeach()
    endforeach()
    # the canonical rows in the fixed-point sums (XESTRATA_EXACT=1, include/strata/kernels/exact.hpp): the CPU's and the
    # GPU decode's bits alike, on Qwen3.8's gate/up and down types
    foreach(pair iq2_xxs/q2_0 iq2_xs/iq4_nl iq3_xxs/iq4_nl iq3_s/q2_0 iq2_s/iq4_nl)
      string(REPLACE "/" "_" pair_name "${pair}")
      add_test(NAME native_expert_parity_exact_${pair_name} COMMAND native_expert_parity --synthetic ${pair})
      set_tests_properties(native_expert_parity_exact_${pair_name} PROPERTIES TIMEOUT 120 ENVIRONMENT XESTRATA_EXACT=1)
    endforeach()
    # APR (prism.hadamard, upstream fbf045eb6): a Hadamard-folded expert, the GPU rotation (float and the prompt path's
    # FP16) against the CPU's, and the folded expert on the GPU and the CPU against the float reference
    foreach(pair q4_K/q8_0 iq3_xxs/iq4_nl)
      string(REPLACE "/" "_" pair_name "${pair}")
      add_test(NAME native_expert_parity_hadamard_${pair_name}
               COMMAND native_expert_parity --synthetic-hadamard ${pair})
      set_tests_properties(native_expert_parity_hadamard_${pair_name} PROPERTIES TIMEOUT 120)
    endforeach()
    # a pair native_expert_supported refuses on purpose (IQ4_NL gate/up) is refused, not run
    add_test(NAME native_expert_parity_refuses_iq4_nl_gate COMMAND native_expert_parity --synthetic iq4_nl/q8_0)
    set_tests_properties(native_expert_parity_refuses_iq4_nl_gate PROPERTIES WILL_FAIL TRUE)
    # the device dequantizers on one real tensor of each type: needs the model's shards, so not in CTest
    add_executable(dequant_bf16_test src/kernels/dequant_bf16_test.cpp)
    target_link_libraries(dequant_bf16_test PRIVATE strata_kernels strata_artifact)
  endif()
endif()

if(STRATA_BUILD_TESTS)
  # Plan v0.3 P6: one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).

  add_executable(expert_multi_test src/kernels/cpu/expert_multi_test.cpp)
  target_link_libraries(expert_multi_test PRIVATE strata_kernels_cpu)
  add_test(NAME expert_multi_test COMMAND expert_multi_test)
  set_tests_properties(expert_multi_test PROPERTIES SKIP_RETURN_CODE 77)   # a CPU without the AVX-512 kernel
  if(STRATA_NATIVE_EXPERTS)
    # the CPU trellis kernels (tq_cpu.hpp, Gyro; upstream d0a02fe42): AVX2 / AVX-512 vs the scalar kernel bit for bit,
    # plain and with the Hadamard rotation; against ggml-cpu's vec_dot and to_float only on a ggml with the trellis
    # types (agention's fork); `tq_cpu_parity --bench` is the micro-benchmark
    add_executable(tq_cpu_parity src/kernels/cpu/tq_cpu_parity.cpp)
    target_link_libraries(tq_cpu_parity PRIVATE strata_kernels_cpu)
    add_test(NAME tq_cpu_parity COMMAND tq_cpu_parity)
    add_test(NAME tq_cpu_parity_avx2 COMMAND ${CMAKE_COMMAND} -E env STRATA_FORCE_AVX2=1 $<TARGET_FILE:tq_cpu_parity>)
    set_tests_properties(tq_cpu_parity tq_cpu_parity_avx2 PROPERTIES TIMEOUT 300)
  endif()

  add_executable(expert_parity src/kernels/cpu/expert_parity.cpp)
  target_link_libraries(expert_parity PRIVATE strata_kernels_cpu)
  # The CPU forwards' BF16 x FP32 matrix product (bf16_gemm.hpp): the AVX2 kernel against the scalar reference bit for
  # bit, on the model's own shapes and on odd ones; the same answer by panel band, by thread count and for a token
  # inside a group as alone.  `--bench` is the micro-benchmark and `--numpy DIR` adds the check against a foreign
  # float64 sum (EmbeddingGemma 2's record `s2/numpy`; without the files the case exits 77).  The second run caps the
  # engine's own choice to scalar (XESTRATA_BF16_GEMM_ISA=scalar), which is the path a CPU without AVX2 takes.
  # ERNIE 5.5's checkpoint formats (kernels/mxfp4.hpp, kernels/fp8_block.hpp, artifact/safetensors_dir.hpp): every code
  # against an independent decode, each MXFP4 nibble order against its packer, the BF16 rows exact, the folder reader
  # on shards it writes.  `_model` reads the real checkpoint (XESTRATA_ERNIE_DIR, read when the test runs; unset, the
  # case exits 77) and prints the nibble-order statistic.
  add_executable(mx_formats_parity tests/kernels/mx_formats_parity.cpp)
  target_link_libraries(mx_formats_parity PRIVATE strata_kernels_cpu)
  add_test(NAME mx_formats_parity COMMAND mx_formats_parity)
  add_test(NAME mx_formats_parity_model COMMAND mx_formats_parity --model)
  set_tests_properties(mx_formats_parity_model PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
  add_test(NAME mx_formats_parity_anchor COMMAND mx_formats_parity --model --anchor)
  set_tests_properties(mx_formats_parity_anchor PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
  add_executable(ernie5_5_layout_check tests/kernels/ernie5_5_layout_check.cpp)
  target_link_libraries(ernie5_5_layout_check PRIVATE strata_kernels_cpu)
  add_test(NAME ernie5_5_layout_check COMMAND ernie5_5_layout_check)
  set_tests_properties(ernie5_5_layout_check PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
  add_executable(bf16_gemm_parity tests/kernels/bf16_gemm_parity.cpp)
  target_link_libraries(bf16_gemm_parity PRIVATE strata_kernels_cpu)
  add_test(NAME bf16_gemm_parity COMMAND bf16_gemm_parity)
  add_test(NAME bf16_gemm_parity_scalar
           COMMAND ${CMAKE_COMMAND} -E env XESTRATA_BF16_GEMM_ISA=scalar $<TARGET_FILE:bf16_gemm_parity>)
  # XESTRATA_EG2_S2 (the record's s2/) is read when the test runs: set at configure time it was fixed in the test's
  # command, and a build configured without it skipped the check whatever the run's environment said
  add_test(NAME bf16_gemm_parity_numpy COMMAND bf16_gemm_parity --numpy)
  set_tests_properties(bf16_gemm_parity bf16_gemm_parity_scalar PROPERTIES TIMEOUT 300)
  set_tests_properties(bf16_gemm_parity_numpy PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
  # The CPU forwards' int8 x int8 product (i8_gemm.hpp): each vector kernel against the scalar reference bit for bit,
  # the activation quantizers bit for bit, the same answer by panel band, by token group and by thread count, the zero
  # row's answer, how far int8 lands from the exact sum, and their speed, with a scale per row and per 32 k values.
  # The runs below cap the engine's own choice (XESTRATA_I8_GEMM_ISA) so a CPU with AVX-VNNI checks the AVX2 copy's
  # quantizer path and the scalar reference's as well.
  # `--numpy DIR` adds the check against a foreign float64 sum of the same quantization (EmbeddingGemma 2's record
  # `s2b/numpy`).
  add_executable(cpu_i8_gemm_parity tests/kernels/i8_gemm_parity.cpp)
  target_link_libraries(cpu_i8_gemm_parity PRIVATE strata_kernels_cpu)
  add_test(NAME cpu_i8_gemm_parity COMMAND cpu_i8_gemm_parity)
  add_test(NAME cpu_i8_gemm_parity_avx2
           COMMAND ${CMAKE_COMMAND} -E env XESTRATA_I8_GEMM_ISA=avx2 $<TARGET_FILE:cpu_i8_gemm_parity>)
  add_test(NAME cpu_i8_gemm_parity_scalar
           COMMAND ${CMAKE_COMMAND} -E env XESTRATA_I8_GEMM_ISA=scalar $<TARGET_FILE:cpu_i8_gemm_parity>)
  add_test(NAME cpu_i8_gemm_parity_numpy COMMAND cpu_i8_gemm_parity --numpy)   # XESTRATA_EG2_S2B at run time, as above
  set_tests_properties(cpu_i8_gemm_parity cpu_i8_gemm_parity_avx2 cpu_i8_gemm_parity_scalar PROPERTIES TIMEOUT 600)
  set_tests_properties(cpu_i8_gemm_parity_numpy PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
  # The pack is a REQUIRED input, not an optional one: this test compares against a real expert blob, and a
  # missing file would otherwise be reported as a pass by a test that skipped everything.
  add_test(NAME expert_parity COMMAND expert_parity --selftest
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(pool_test src/kernels/cpu/pool_test.cpp)
  target_link_libraries(pool_test PRIVATE strata_kernels_cpu)
  add_test(NAME pool_test COMMAND pool_test --selftest WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # --pool-cores and the start-up line about where the workers run (pool_cores.hpp; real pools, no model or GPU)
  add_executable(pool_cores_test src/kernels/cpu/pool_cores_test.cpp)
  target_link_libraries(pool_cores_test PRIVATE strata_kernels_cpu)
  add_test(NAME pool_cores_test COMMAND pool_cores_test)
  # issue #29: tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress src/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE strata_kernels_cpu)
  add_test(NAME pool_stress COMMAND pool_stress 20)

  # #795 (upstream 90dd021a): nothing an AVX2-only CPU can reach may hold AVX-512 / AVX-VNNI-class instructions.
  # (1) the kernel library is disassembled and any function with such instructions must be a kernel of a wide-ISA
  # file, not a weak / COMDAT copy and not a probe or helper that every CPU runs; (2) with -DSTRATA_SDE=<sde> (Intel
  # SDE) the CPU tests run on an emulated AVX2-only Haswell and on an Alder Lake (AVX-VNNI, no AVX-512): SDE stops at
  # the first instruction the chip does not have.
  if(TARGET iq_avx2_parity)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      # the script needs only Python's standard library: the python3 on the PATH when the test runs, so a build
      # folder run on another machine (the A380 container's checks) does not need the configuring one's venv
      add_test(NAME isa_guard_check COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_isa_guard.py
               $<TARGET_FILE:strata_kernels_cpu>)
      set_tests_properties(isa_guard_check PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
  endif()
  set(STRATA_SDE "" CACHE FILEPATH
      "Intel SDE (sde / sde64): also run the CPU tests on an emulated AVX2-only and an AVX-VNNI-only CPU")
  if(STRATA_SDE AND TARGET iq_avx2_parity)
    foreach(sde_chip hsw adl)
      foreach(sde_test iq_avx2_parity q8k_quant_parity router_dot_parity pool_tasks_test q2_bitplane_parity)
        if(TARGET ${sde_test})
          add_test(NAME sde_${sde_chip}_${sde_test} COMMAND ${STRATA_SDE} -${sde_chip} -- $<TARGET_FILE:${sde_test}>)
          set_tests_properties(sde_${sde_chip}_${sde_test} PROPERTIES TIMEOUT 900)
        endif()
      endforeach()
      if(TARGET q2_bitplane_parity)
        set_tests_properties(sde_${sde_chip}_q2_bitplane_parity PROPERTIES ENVIRONMENT "XESTRATA_Q2_BITPLANE=1")
      endif()
    endforeach()
    # the int8 product (i8_gemm.hpp): its AVX2 copy on Haswell, the AVX-VNNI one on Alder Lake, the AVX-512 VNNI one on
    # Ice Lake (no AVX-VNNI there)
    if(TARGET cpu_i8_gemm_parity)
      foreach(sde_chip hsw adl icx)
        add_test(NAME sde_${sde_chip}_cpu_i8_gemm_parity
                 COMMAND ${STRATA_SDE} -${sde_chip} -- $<TARGET_FILE:cpu_i8_gemm_parity>)
        set_tests_properties(sde_${sde_chip}_cpu_i8_gemm_parity PROPERTIES TIMEOUT 3600)
      endforeach()
    endif()
  endif()
endif()

if(STRATA_BUILD_TESTS)
  enable_testing()
  # the unit tests above build from src/; the tests/ tree (model-level checks) is not part of the published repo
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt)
    add_subdirectory(tests)
  endif()
endif()

# The programs and modules a user sees are XeStrata's: xestrata-engine (the target strata), xestrata-image,
# xestrata-device and the other strata-* programs as xestrata-*, and the modules the engine opens as libxestrata_*.
# The targets keep upstream's names, so its CMake changes still apply.
get_property(strata_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(strata_target IN LISTS strata_targets)
  get_target_property(_strata_type ${strata_target} TYPE)
  if(strata_target STREQUAL "strata")
    set_target_properties(${strata_target} PROPERTIES OUTPUT_NAME xestrata-engine)
  elseif(_strata_type STREQUAL "EXECUTABLE" AND strata_target MATCHES "^strata-")
    string(REGEX REPLACE "^strata-" "xestrata-" _strata_name ${strata_target})
    set_target_properties(${strata_target} PROPERTIES OUTPUT_NAME ${_strata_name})
  elseif(strata_target STREQUAL "strata_sdpa_aotriton" OR strata_target STREQUAL "strata_hip_kitchen")
    string(REGEX REPLACE "^strata_" "xestrata_" _strata_name ${strata_target})
    set_target_properties(${strata_target} PROPERTIES OUTPUT_NAME ${_strata_name})
  endif()
endforeach()

# The parts from other projects this build carries or is compiled with, for tools/package/engine_notices.py (the
# packages' NOTICES.json) and the server's About > Licenses on a build from source
set(_strata_parts "")
# a part's name and, after it, the target that makes it or the variable set where it is built (part=target or var)
foreach(part_cond
        onemath=onemath onemath_rocblas=onemath_blas_rocblas onemath_cublas=onemath_blas_cublas
        onemkl=_strata_onemkl cuda=_strata_cuda_archs hip=_strata_hip_archs onednn=strata_dnnl
        aotriton=_strata_aotriton_lib cudnn_frontend=_strata_cudnn_frontend kitchen=_strata_kitchen
        cutlass=_strata_cutlass xgrammar=strata_xgrammar)
  string(REPLACE "=" ";" _strata_part_cond "${part_cond}")
  list(GET _strata_part_cond 0 _strata_part_name)
  list(GET _strata_part_cond 1 _strata_part_what)
  set(_strata_part_val "${${_strata_part_what}}")
  if(TARGET ${_strata_part_what} OR (_strata_part_val AND NOT _strata_part_val MATCHES "^(OFF|FALSE|NO|0|N|NOTFOUND)$"))
    list(APPEND _strata_parts "\"${_strata_part_name}\"")
  endif()
endforeach()
list(JOIN _strata_parts ", " _strata_parts)
set(_strata_llama_dir "${STRATA_GGML_DIR}")
if(NOT _strata_llama_dir)
  set(_strata_llama_dir "${strata_llamacpp_SOURCE_DIR}")
endif()
file(STRINGS third_party/main/ggml/VERSION.txt _strata_llama_ver LIMIT_COUNT 1)
string(REGEX MATCH "^[0-9a-f]+" _strata_llama_ver "${_strata_llama_ver}")
if(STRATA_GGML_DIR)
  execute_process(COMMAND git -C ${STRATA_GGML_DIR} rev-parse HEAD OUTPUT_VARIABLE _strata_llama_ver
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
string(REGEX MATCH "tags/([A-Za-z0-9_.-]+)\\.tar\\.gz" _strata_onemath_tag "${_strata_onemath_url}")
set(_strata_onemath_tag "${CMAKE_MATCH_1}")
get_filename_component(_strata_llvm_rec "${CMAKE_CXX_COMPILER}" DIRECTORY)
set(_strata_llvm_tag "")
if(EXISTS "${_strata_llvm_rec}/../XESTRATA.json")
  file(READ "${_strata_llvm_rec}/../XESTRATA.json" _strata_llvm_rec)
  string(JSON _strata_llvm_tag ERROR_VARIABLE _strata_llvm_err GET "${_strata_llvm_rec}" tag)
endif()
file(WRITE ${CMAKE_BINARY_DIR}/PARTS.json
"{
 \"license\": \"${STRATA_LICENSE}\",
 \"parts\": [${_strata_parts}],
 \"llama_cpp\": \"${_strata_llama_ver}\",
 \"llama_cpp_dir\": \"${_strata_llama_dir}\",
 \"onemath\": \"${_strata_onemath_tag}\",
 \"onemath_dir\": \"${strata_onemath_SOURCE_DIR}\",
 \"intel_llvm\": \"${_strata_llvm_tag}\"
}
")

if(STRATA_PACKAGE)
  include(cmake/packaging.cmake)
endif()

# Each library's and program's device code, made once from its own objects (see strata_sycl): every target that
# compiles with strata_sycl, in this directory and below. Static libraries put their device code in shared
# libraries so programs that take them share the same images. A program's own device code stays in the program.
if(STRATA_ENABLE_XE)
  # whether target compiles with strata_sycl, through what it links
  function(strata_uses_sycl target out)
    get_property(known GLOBAL PROPERTY STRATA_SYCL_USER_${target} SET)
    if(known)
      get_property(uses GLOBAL PROPERTY STRATA_SYCL_USER_${target})
      set(${out} ${uses} PARENT_SCOPE)
      return()
    endif()
    set_property(GLOBAL PROPERTY STRATA_SYCL_USER_${target} FALSE)   # a cycle reads as no
    set(uses FALSE)
    if(target STREQUAL "strata_sycl")
      set(uses TRUE)
    else()
      get_target_property(no_dev ${target} STRATA_NO_SYCL_DEVICE)
      if(no_dev)
        set_property(GLOBAL PROPERTY STRATA_SYCL_USER_${target} FALSE)
        set(${out} FALSE PARENT_SCOPE)
        return()
      endif()
      get_target_property(type ${target} TYPE)
      set(libs "")
      if(NOT type STREQUAL "INTERFACE_LIBRARY")
        get_target_property(own ${target} LINK_LIBRARIES)
        if(own)
          list(APPEND libs ${own})
        endif()
      endif()
      get_target_property(iface ${target} INTERFACE_LINK_LIBRARIES)
      if(iface)
        list(APPEND libs ${iface})
      endif()
      foreach(lib IN LISTS libs)
        string(REGEX REPLACE "^\\$<(LINK_ONLY|BUILD_INTERFACE):(.*)>$" "\\2" lib "${lib}")
        if(TARGET ${lib})
          strata_uses_sycl(${lib} sub)
          if(sub)
            set(uses TRUE)
            break()
          endif()
        endif()
      endforeach()
    endif()
    set_property(GLOBAL PROPERTY STRATA_SYCL_USER_${target} ${uses})
    set(${out} ${uses} PARENT_SCOPE)
  endfunction()

  # One shared library per static library and SYCL target, with no host code except the wrapper and anchor.
  function(strata_sycl_device_library name part device_target device_objects out_symbol)
    set(target xestrata_dev_${name}${part})
    set(stem "${CMAKE_BINARY_DIR}/sycl-device/${target}")
    set(script "${CMAKE_SOURCE_DIR}/cmake/sycl_device_anchor.cmake")
    add_custom_command(OUTPUT "${stem}.cpp" "${stem}.symbol"
      COMMAND ${CMAKE_COMMAND} "-Ddevice_objects=${device_objects}" "-Ddevice_lib=${name}"
              "-Ddevice_target=${device_target}" "-Dsource=${stem}.cpp" "-Dsymbol_file=${stem}.symbol" -P "${script}"
      DEPENDS ${device_objects} "${script}" "${CMAKE_SOURCE_DIR}/cmake/sycl_device_anchor.cpp.in"
      COMMENT "SYCL anchor for ${target}" VERBATIM)
    set_source_files_properties(${device_objects} PROPERTIES EXTERNAL_OBJECT TRUE)
    add_library(${target} SHARED "${stem}.cpp" ${device_objects})
    if(WIN32)
      target_link_libraries(${target} PRIVATE sycl9)
    else()
      target_link_libraries(${target} PRIVATE "${_strata_sycl_lib}/libsycl.so")
      target_link_options(${target} PRIVATE "LINKER:-z,defs" "LINKER:-rpath-link,${_strata_sycl_lib}")
    endif()
    set_property(GLOBAL APPEND PROPERTY STRATA_DEVICE_LIBRARIES ${target})
    set(${out_symbol} "${stem}.symbol" PARENT_SCOPE)
  endfunction()

  # Split a target's SOURCES into C++ translation units (resolved for add_library) and everything else.
  function(strata_sycl_collect_cpp_sources tgt out_cpp out_other)
    get_target_property(srcs ${tgt} SOURCES)
    get_target_property(sdir ${tgt} SOURCE_DIR)
    set(cpp_srcs "")
    set(other_srcs "")
    if(srcs)
      foreach(src IN LISTS srcs)
        if(src MATCHES "^\\$<" OR NOT src MATCHES "\\.(cpp|cc|cxx|CPP|CC|CXX)$")
          list(APPEND other_srcs "${src}")
          continue()
        endif()
        set(full "${src}")
        if(NOT IS_ABSOLUTE "${full}")
          set(full "${sdir}/${src}")
        endif()
        get_source_file_property(ext_obj "${full}" EXTERNAL_OBJECT)
        if(ext_obj)
          list(APPEND other_srcs "${src}")
          continue()
        endif()
        if(sdir STREQUAL CMAKE_SOURCE_DIR)
          list(APPEND cpp_srcs "${src}")
        else()
          list(APPEND cpp_srcs "${full}")
        endif()
      endforeach()
    endif()
    set(${out_cpp} "${cpp_srcs}" PARENT_SCOPE)
    set(${out_other} "${other_srcs}" PARENT_SCOPE)
  endfunction()

  # Mirror compile properties and dependencies from `tgt` onto a companion/shard OBJECT library `obj_tgt`.
  function(strata_sycl_copy_object_props tgt obj_tgt)
    foreach(prop INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS POSITION_INDEPENDENT_CODE CXX_STANDARD
                 CXX_STANDARD_REQUIRED CXX_EXTENSIONS)
      get_target_property(val ${tgt} ${prop})
      if(val)
        set_target_properties(${obj_tgt} PROPERTIES ${prop} "${val}")
      endif()
    endforeach()
    get_target_property(libs ${tgt} LINK_LIBRARIES)
    if(libs)
      target_link_libraries(${obj_tgt} PRIVATE ${libs})
    endif()
    get_target_property(deps ${tgt} MANUALLY_ADDED_DEPENDENCIES)
    if(deps)
      add_dependencies(${obj_tgt} ${deps})
    endif()
  endfunction()

  # Partition a large static library's C++ sources into fixed round-robin OBJECT shards so SPIR-V per-kernel
  # device links run in parallel and single-file edits relink only one shard.
  function(strata_sycl_shard_objects tgt n_shards out_shards out_has_other)
    strata_sycl_collect_cpp_sources(${tgt} cpp_srcs other_srcs)
    list(LENGTH cpp_srcs n_cpp)
    if(n_cpp LESS 2)
      set(${out_shards} "" PARENT_SCOPE)
      set(${out_has_other} FALSE PARENT_SCOPE)
      return()
    endif()
    if(n_shards GREATER n_cpp)
      set(n_shards ${n_cpp})
    endif()
    set(idx 0)
    foreach(src IN LISTS cpp_srcs)
      math(EXPR bucket "${idx} % ${n_shards}")
      list(APPEND bucket_${bucket} "${src}")
      math(EXPR idx "${idx} + 1")
    endforeach()
    set(shards "")
    set(new_srcs ${other_srcs})
    set(shard_idx 0)
    while(shard_idx LESS n_shards)
      set(stgt "${tgt}_sycl_s${shard_idx}")
      add_library(${stgt} OBJECT ${bucket_${shard_idx}})
      strata_sycl_copy_object_props(${tgt} ${stgt})
      list(APPEND shards "${stgt}")
      list(APPEND new_srcs "$<TARGET_OBJECTS:${stgt}>")
      math(EXPR shard_idx "${shard_idx} + 1")
    endwhile()
    set_target_properties(${tgt} PROPERTIES SOURCES "${new_srcs}")
    set(${out_shards} "${shards}" PARENT_SCOPE)
    set(has_other FALSE)
    if(other_srcs)
      set(has_other TRUE)
    endif()
    set(${out_has_other} ${has_other} PARENT_SCOPE)
  endfunction()

  # Companion OBJECT library compiling only NVIDIA device code for `tgt` (runs in parallel with host + SPIR-V/AMD).
  function(strata_sycl_nvidia_objects tgt type out_target)
    strata_sycl_collect_cpp_sources(${tgt} nv_srcs _unused_other)
    if(NOT nv_srcs)
      set(${out_target} "" PARENT_SCOPE)
      return()
    endif()
    set(nv_tgt "${tgt}_sycl_nv")
    add_library(${nv_tgt} OBJECT ${nv_srcs})
    set_target_properties(${nv_tgt} PROPERTIES STRATA_SYCL_NVIDIA_ONLY ON)
    strata_sycl_copy_object_props(${tgt} ${nv_tgt})
    if(type STREQUAL "SHARED_LIBRARY" OR type STREQUAL "MODULE_LIBRARY")
      set_target_properties(${nv_tgt} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()
    set(${out_target} "${nv_tgt}" PARENT_SCOPE)
  endfunction()

  # Link one of a target's device objects (or a SPIR-V shard), with the same cache and job pool as the unsplit build.
  function(strata_sycl_device_object tgt part device_target type out)
    cmake_parse_arguments(dev "" "SHARD" "OBJECTS" ${ARGN})
    set(pic "")
    set(pic_suffix "")
    if(NOT WIN32 AND NOT type STREQUAL "EXECUTABLE")
      set(pic -fPIC)  # a wrapper puts pointers in its read-only data without PIC
      if(type STREQUAL "STATIC_LIBRARY")
        set(pic_suffix .pic)
      endif()
    endif()
    set(dev_link_flags ${_strata_sycl_device_link})
    set(flags ${_strata_spirv_link})
    set(pool "")
    set(toolkey "${_strata_tool_key_spir64}")
    if(part)
      if(device_target STREQUAL "spir64")
        set(flags -fsycl-targets=spir64 ${_strata_spirv_link})
        set(toolkey "${_strata_tool_key_spir64}")
      elseif(device_target MATCHES "^amd_gpu_")
        set(flags -fsycl-targets=${device_target} ${_strata_hip_opts})
        set(toolkey "${_strata_tool_key_amd}")
      else()
        set(flags -fsycl-targets=${device_target} ${_strata_cuda_opts})
        set(toolkey "${_strata_tool_key_nv}")
      endif()
      set(pool JOB_POOL strata_device_link)
    endif()
    if(dev_SHARD)
      set(dev_link_flags ${_strata_sycl_device_link_base} -fsycl-max-parallel-link-jobs=${_strata_shard_link_jobs})
      set(pool ${_strata_shard_pool_arg})
    endif()
    set(stem "${tgt}${part}${dev_SHARD}${pic_suffix}")
    set(one "${CMAKE_BINARY_DIR}/sycl-device/${stem}${CMAKE_CXX_OUTPUT_EXTENSION}")
    set(cache "")
    if(STRATA_DEVICE_LINK_CACHE AND toolkey)
      set(cache ${CMAKE_COMMAND} "-DDIR=${STRATA_DEVICE_LINK_CACHE}" "-DTOOLKEY=${toolkey}"
                "-DNAME=${stem}" "-DOUT=${one}" -P "${CMAKE_SOURCE_DIR}/cmake/StrataDeviceLinkCache.cmake" --)
    endif()
    add_custom_command(OUTPUT "${one}"
      COMMAND ${cache} ${CMAKE_CXX_COMPILER} ${dev_link_flags} ${flags} ${pic} -fsycl-link
              ${dev_OBJECTS} -o "${one}"
      DEPENDS ${dev_OBJECTS} ${pool}
      COMMENT "SYCL device code of ${tgt}${dev_SHARD} for ${device_target}" COMMAND_EXPAND_LISTS VERBATIM)
    set(${out} "${one}" PARENT_SCOPE)
  endfunction()

  # Link the device object(s) for one SYCL device_target of `tgt` (sharded for spir64 when STRATA_SPIRV_SHARDS is set).
  function(strata_sycl_target_device_objects tgt part device_target type out)
    cmake_parse_arguments(tdo "HAS_OTHER" "NV_TARGET" "SHARDS;ALL_HOST_OBJS" ${ARGN})
    if(device_target STREQUAL "spir64" AND tdo_SHARDS)
      set(dev_objs "")
      set(sidx 0)
      foreach(stgt IN LISTS tdo_SHARDS)
        strata_sycl_device_object(${tgt} "${part}" "${device_target}" "${type}" one
                                  OBJECTS "$<TARGET_OBJECTS:${stgt}>" SHARD ".s${sidx}")
        list(APPEND dev_objs "${one}")
        math(EXPR sidx "${sidx} + 1")
      endforeach()
      if(tdo_HAS_OTHER)
        strata_sycl_device_object(${tgt} "${part}" "${device_target}" "${type}" one
                                  OBJECTS "$<TARGET_OBJECTS:${tgt}>" SHARD ".sother")
        list(APPEND dev_objs "${one}")
      endif()
    elseif(device_target MATCHES "^(nvidia_gpu_|nvptx64)")
      strata_sycl_device_object(${tgt} "${part}" "${device_target}" "${type}" dev_objs
                                OBJECTS "$<TARGET_OBJECTS:${tdo_NV_TARGET}>")
    else()
      strata_sycl_device_object(${tgt} "${part}" "${device_target}" "${type}" dev_objs
                                OBJECTS ${tdo_ALL_HOST_OBJS})
    endif()
    set(${out} "${dev_objs}" PARENT_SCOPE)
  endfunction()

  # Keep the refs outside the archive so the consumer always imports every anchor, even under --as-needed.
  function(strata_sycl_device_refs tgt symbols links)
    string(MAKE_C_IDENTIFIER "${tgt}" library_id)
    set(refs "${CMAKE_BINARY_DIR}/sycl-device/${tgt}.refs.cpp")
    set(script "${CMAKE_SOURCE_DIR}/cmake/sycl_device_anchor.cmake")
    add_custom_command(OUTPUT "${refs}"
      COMMAND ${CMAKE_COMMAND} "-Dsymbols=${symbols}" "-Dsource=${refs}" "-Dlibrary_id=${library_id}" -P "${script}"
      DEPENDS ${symbols} "${script}" "${CMAKE_SOURCE_DIR}/cmake/sycl_device_refs.cpp.in"
      COMMENT "SYCL anchor references for ${tgt}" VERBATIM)
    add_library(${tgt}_dev_refs OBJECT "${refs}")
    target_link_libraries(${tgt} INTERFACE "$<TARGET_OBJECTS:${tgt}_dev_refs>" ${links})
    if(WIN32)
      target_link_options(${tgt} INTERFACE "LINKER:/include:xestrata_dev_refs_${library_id}")
    endif()
  endfunction()

  # Prepare optional SPIR-V shards and the combined host object expressions for `tgt`.
  function(strata_sycl_prepare_shards tgt type out_shards out_other_flag out_all_objs)
    set(shards "")
    set(has_other FALSE)
    if(type STREQUAL "STATIC_LIBRARY")
      get_target_property(n_shards ${tgt} STRATA_SPIRV_SHARDS)
      if(n_shards AND n_shards GREATER 1)
        strata_sycl_shard_objects(${tgt} ${n_shards} shards has_other)
      endif()
    endif()
    set(all_objs "$<TARGET_OBJECTS:${tgt}>")
    if(shards)
      set(all_objs "")
      foreach(stgt IN LISTS shards)
        list(APPEND all_objs "$<TARGET_OBJECTS:${stgt}>")
      endforeach()
      if(has_other)
        list(APPEND all_objs "$<TARGET_OBJECTS:${tgt}>")
      endif()
    endif()
    set(other_flag "")
    if(has_other)
      set(other_flag HAS_OTHER)
    endif()
    set(${out_shards} "${shards}" PARENT_SCOPE)
    set(${out_other_flag} "${other_flag}" PARENT_SCOPE)
    set(${out_all_objs} "${all_objs}" PARENT_SCOPE)
  endfunction()

  # Collect a target's wrappers or shared device libraries and attach them to its consumers.
  function(strata_sycl_device_target tgt type)
    string(REGEX REPLACE "^strata_" "" name "${tgt}")
    set(links "")
    set(symbols "")
    set(targets_to_build ${_strata_device_split})
    if(NOT targets_to_build)
      set(targets_to_build spir64)
    endif()
    set(nv_obj_tgt "")
    if(_strata_cuda_targets)
      strata_sycl_nvidia_objects(${tgt} ${type} nv_obj_tgt)
    endif()
    strata_sycl_prepare_shards(${tgt} "${type}" shard_targets other_flag all_host_objs)
    foreach(device_target IN LISTS targets_to_build)
      set(part "")
      if(_strata_device_n GREATER 1)
        set(part .${device_target})
      endif()
      if(device_target MATCHES "^(nvidia_gpu_|nvptx64)" AND NOT nv_obj_tgt)
        continue()
      endif()
      strata_sycl_target_device_objects(${tgt} "${part}" "${device_target}" "${type}" dev_objs
        ${other_flag} NV_TARGET "${nv_obj_tgt}" SHARDS ${shard_targets} ALL_HOST_OBJS ${all_host_objs})
      if(type STREQUAL "STATIC_LIBRARY")
        strata_sycl_device_library("${name}" "${part}" "${device_target}" "${dev_objs}" symbol)
        list(APPEND links xestrata_dev_${name}${part})
        list(APPEND symbols "${symbol}")
      else()
        list(APPEND links ${dev_objs})
      endif()
    endforeach()
    if(type STREQUAL "STATIC_LIBRARY")
      strata_sycl_device_refs(${tgt} "${symbols}" "${links}")
    else()
      add_custom_target(${tgt}_sycl_device DEPENDS ${links} COMMENT "SYCL device code of ${tgt}")
      target_link_libraries(${tgt} PRIVATE ${links})
      if(type STREQUAL "EXECUTABLE" AND NOT WIN32)
        set_property(TARGET ${tgt} APPEND PROPERTY BUILD_RPATH "$ORIGIN")
      endif()
    endif()
  endfunction()

  # Take a snapshot of each directory's targets before adding device-only libraries.
  function(strata_sycl_device_links dir)
    get_property(targets DIRECTORY ${dir} PROPERTY BUILDSYSTEM_TARGETS)
    foreach(tgt IN LISTS targets)
      get_target_property(type ${tgt} TYPE)
      get_target_property(imported ${tgt} IMPORTED)
      if(imported OR NOT type MATCHES "^(EXECUTABLE|STATIC_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY)$")
        continue()
      endif()
      strata_uses_sycl(${tgt} uses)
      if(uses)
        strata_sycl_device_target(${tgt} ${type})
      endif()
    endforeach()
    get_property(subdirs DIRECTORY ${dir} PROPERTY SUBDIRECTORIES)
    foreach(sub IN LISTS subdirs)
      strata_sycl_device_links(${sub})
    endforeach()
  endfunction()
  strata_sycl_device_links(${CMAKE_SOURCE_DIR})
  get_property(_strata_device_libraries GLOBAL PROPERTY STRATA_DEVICE_LIBRARIES)
  set(_strata_device_files "")
  foreach(device_lib IN LISTS _strata_device_libraries)
    string(APPEND _strata_device_files "$<TARGET_FILE_NAME:${device_lib}>\n")
  endforeach()
  file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/device-libraries.txt" CONTENT "${_strata_device_files}")
endif()

