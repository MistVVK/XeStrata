// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/gpu.hpp - the host-side GPU operations the engine uses, on the Xe runtime.
//
// The engine was written against the CUDA runtime: streams, device and mapped-pinned allocations, synchronous and
// stream-ordered copies, events and captured graphs, each call returning a status the caller checks.  These are the
// same operations with the same contracts on SYCL, as handles, so the engine's control flow and error handling stay
// as written:
//
//   Stream          a runtime queue (Runtime::create_stream), void* like cudaStream_t; null = the compute queue,
//                   which plays the CUDA legacy stream (the synchronous copies and memsets are ordered on it)
//   alloc_device    device USM
//   alloc_host      host USM: pinned and device-accessible at the same address, so device_pointer is the identity
//                   (cudaHostAlloc(Mapped) + cudaHostGetDevicePointer); any other pointer is refused
//   Event*          a queue position, a profiling tag: queried, waited on, waited for by another stream, timed
//   Graph*          an executable SYCL command graph; begin_capture/end_capture record what a stream is given
//                   (stream capture + instantiate), graph_launch replays it on a stream
//
// A failing call returns false (or null) and leaves its message in last_error(); SYCL's synchronous exceptions are
// caught here, asynchronous ones surface at the runtime's next wait.
#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <string>

namespace strata::gpu {

using Stream = void*;
struct Event;
struct Graph;

/// The message of the last failing call on this thread.
const char* last_error();
/// Issue #10: one line on an exception that left the engine: its text, the SYCL error code and Unified Runtime result
/// when it is a SYCL exception (error 40 is also what a kernel launch refused for device memory reports), the VRAM
/// free if it can still be read, and whether the GPU still answers (Runtime::device_status).  Issue #77: a UR
/// OUT_OF_HOST_MEMORY adds what to check (RAM, the graph's sizes, the startup reserve) and how to make room.
std::string failure_report(const std::exception& e);

/// `high_priority`: a stream the device may run ahead of the others (Runtime::create_stream).
Stream stream_create(bool high_priority = false);
/// A stream for copies and events alone (Runtime::create_copy_stream): the copy engine where the device has one.
Stream stream_create_copy();
/// True if `s` targets a hardware copy-only queue group (compute kernels must not be submitted to it).
bool stream_is_copy_only(Stream s);
void stream_destroy(Stream s);
bool stream_sync(Stream s);
/// What a poll found (stream_status, event_status).  Failed: the query itself failed, its message in last_error(); a
/// device error stays in its context, so every later query fails too and a wait that read it as Pending would spin to
/// its timeout or forever (issue #12: an illegal address on a later stage's CUDA GPU).
enum class Status { Done, Pending, Failed };
/// Done when every command submitted to `s` has completed (cudaStreamQuery == cudaSuccess).
Status stream_status(Stream s);
/// stream_status(s) == Done: a failed query reads as "not yet", for a caller that waits elsewhere.
bool stream_idle(Stream s);
bool device_sync();

void* alloc_device(size_t bytes);
/// The bytes this process holds through alloc_device on the current device.
size_t device_held();
/// The maximum live device bytes on the current device since this process started, or since device_peak_reset.
size_t device_peak_held();
/// The high-water mark of the current device set to what this process holds now (a run's own peak measured from it).
void device_peak_reset();
/// This process's device memory, including runtime allocations. `source`: fdinfo, nvml, delta, or global (the conservative
/// device-wide fallback). False only when none of them can read the device. The free-memory delta can include another
/// process's changes since this runtime's context was created.
bool process_memory(size_t* bytes, const char** source);
/// Host USM.  A refusal while the pinned memory's hard reserve is held (pin_reserve_take) gives the reserve back and
/// tries once more.
void* alloc_host(size_t bytes);
/// Pinned memory as a budget (upstream 4f74de9cd): Windows (WDDM) lets a process page-lock about half the RAM, and the
/// expert arena, pinned until the driver refuses, left nothing for the few MiB of pinned buffers allocated after it
/// ("mapped staging allocation failed").  pin_reserve_take holds two reserves before the arena pins (by default on
/// Windows, any GPU: 640 MiB and a quarter of it, at least 64 MiB; STRATA_PIN_RESERVE_MIB=N sets the first on
/// any system, 0 none), a reserve that cannot be had being halved or skipped; the soft one goes back once the arena is
/// placed, the hard one at the first refused alloc_host or once the engine is up (pin_reserve_release).
void pin_reserve_take();
void pin_reserve_release_soft();
void pin_reserve_release();
template <class T> bool alloc_device(T** p, size_t bytes) { *p = static_cast<T*>(alloc_device(bytes)); return *p; }
template <class T> bool alloc_host(T** p, size_t bytes) { *p = static_cast<T*>(alloc_host(bytes)); return *p; }
/// Frees device or host USM after draining the runtime's queues (null is a no-op).
void free(const void* p);
/// Frees a batch of USM pointers on `device` after the caller has completed checked stream_sync on all owning queues.
/// Avoids per-pointer Runtime::finish() barriers while updating device_held tracking atomically.
void free_batch_synced(int device, const void* const* ptrs, size_t count);
/// Short bounded poll for asynchronous xe-driver VRAM reclamation after free_batch_synced.
bool settle_vram_fast(int device, int max_ms = 20, int poll_ms = 2);
/// The device address of host USM (itself); false for memory that is not host USM.
bool is_host_usm(const void* p);
inline bool device_pointer(void** d, const void* h) {
    *d = is_host_usm(h) ? const_cast<void*>(h) : nullptr;
    return *d != nullptr;
}
/// Whether the current GPU's kernels can read the host memory at `p` in place, as the PCIe share reads the missed
/// experts: host USM of its own runtime.  A CUDA GPU (and a HIP runtime whose hipHostRegister gives an identity
/// device pointer, probed once per device) also reads host memory registered on it (kernels_read_registered); a Level
/// Zero GPU or a HIP runtime with non-identity registration aliases uses registrations for copies only.
bool kernels_read_host(const void* p);
bool kernels_read_registered();
/// Whether the current GPU's copies can read a mapped file's pages in place (neither USM nor registered).  Not a Level
/// Zero GPU's: the B70's copies of HunyuanImage 3.0's streamed layers from the model file's pages hung on the compute
/// queue and faulted the copy engine (bcs: Engine memory CAT error, DEVICE_LOST; compute-runtime 26.31 on Linux 7.0's
/// xe, 2026-11-05), where the same layers from page-locked memory passed.  Nor a HIP GPU's: HIP pins a pageable
/// source's pages for the DMA, and when the kernel reclaims or moves them under RAM pressure the amdgpu driver stops
/// all of the process's queues until it pins them again; the RX 9060 XT's copies of Qwen-Image's streamed blocks from
/// the file's pages waited 80 s to over 50 minutes in hipMemcpyAsync beside a text engine's 40 GiB expert arena
/// (62 GiB RAM, zram swap; the process evicted 88 and 124 s at a time, 2026-11-24).  A CUDA GPU's copies stage
/// pageable memory through the driver's own buffers.
bool copies_read_mapped_files();

/// Synchronous copy, ordered after the work already on the compute queue (the CUDA legacy stream).
bool copy(void* dst, const void* src, size_t bytes);
// `what` must outlive the call; layer is -1 when the copy has no layer number.
bool copy_async(void* dst, const void* src, size_t bytes, Stream s, const char* what = "GPU copy", int layer = -1);
/// stream_wait_event(s, after), copy_async and event_record(done, s) as one submission: the copy waits for `after`
/// (null or not recorded: for nothing) and `done` marks the copy (an event without timing; null: not kept).  Three
/// submissions a copy filled the RTX 4070's stream when the prompt path queued its ring's 384 copies, and each copy
/// held its issuer for about 160 us (the 2026-10-09-xe-event-record record).
bool copy_async_after(void* dst, const void* src, size_t bytes, Stream s, const Event* after, Event* done);
/// One independent copy in a batched async DMA submission (`copy_batch_async`).
struct CopyOp {
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
};
/// Whether the current device uses native batched DMA (CUDA 13+ cuMemcpyBatchAsync_v2 / 12.8+ cuMemcpyBatchAsync in
/// contrib-llvm; controlled by XESTRATA_CUDA_BATCH_DMA=0/1/auto, default auto). Always false in free builds and on
/// non-CUDA backends.
bool copy_batch_native_usable();
/// Submits `count` independent async copies on `s` in stream order relative to prior/later work on `s` (copies within
/// the batch must not overlap). Uses CUDA cuMemcpyBatchAsync on non-capturing CUDA streams in contrib-llvm when
/// available, otherwise submits individual `copy_async` calls.
bool copy_batch_async(const CopyOp* ops, size_t count, Stream s, const char* what = "GPU batch copy", int layer = -1);
/// `height` rows of `width` bytes between pitched buffers (cudaMemcpy2DAsync).
bool copy2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, Stream s);
bool memset(void* dst, int value, size_t bytes);
bool memset_async(void* dst, int value, size_t bytes, Stream s);

/// `short_bytes` (when given): how far the memory in use is past STRATA_VRAM_LIMIT_MIB (0 otherwise), where the free
/// memory reads 0.
bool mem_info(size_t* free_bytes, size_t* total_bytes, size_t* short_bytes = nullptr);

/// Virtual memory (sycl_ext_oneapi_virtual_mem; the Level Zero and CUDA adapters, and HIP's with the hip-virtual-mem
/// patches of third_party/main/intel-llvm: intel/llvm's own implementation and XeStrata's fixes to it): one address
/// range reserved once and backed by physical segments that can be given back to the driver and taken again, every
/// address staying the same (#533).
/// vmem_supported is the device's report; the sizes are multiples of vmem_granularity().  A range mapped again after
/// an unmap must reach its new memory from every engine, the copies' as the kernels': on AMD GPUs that is the patch
/// hip-virtual-mem-unmap's doing (Linux leaves the old translations in the GPU's TLB).  vmem_usable is the report and
/// that check, made with a small range the first time a device is asked and kept (a line on stderr says so when it
/// fails): what uses virtual memory (the expert cache's segments, the elastic K/V's ranges, the parked draft head)
/// asks it first.
struct VmemSegment;
bool vmem_supported();
/// Whether the current device uses the HIP adapter.
bool vmem_hip_backend();
/// Whether the current engine device runs on the Intel Level Zero backend.
bool backend_is_level_zero();
bool vmem_usable();
size_t vmem_granularity();
void* vmem_reserve(size_t bytes);
void vmem_free(void* va, size_t bytes);
/// A new physical segment of `bytes` mapped read-write at `va`; null when the device has no memory for it.
VmemSegment* vmem_map(void* va, size_t bytes);
/// Unmaps `seg` from `va` and gives its memory back (the device must not be using it).
bool vmem_unmap(void* va, size_t bytes, VmemSegment* seg);
/// vmem_unmap, and in `returned` whether the device has the memory again, not only this process: the device drained,
/// its free memory read before and after, half the segment more free taken for given back (false as well where the
/// free memory cannot be read).  ROCm 7.1 and 7.2 kept it until the range was freed, which hip-virtual-mem-release
/// mends; what gives VRAM up by unmapping (the expert cache's segments, the parked draft head) measures it once.
bool vmem_unmap_returns(void* va, size_t bytes, VmemSegment* seg, bool* returned);
/// The chunk form (the elastic K/V, vmm.hpp): a physical segment of `bytes` not mapped anywhere (null: no memory),
/// mapped read-write at a reserved `va`, unmapped from it (it keeps its bytes and can be mapped elsewhere), freed.
VmemSegment* vmem_new(size_t bytes);
bool vmem_attach(VmemSegment* seg, void* va, size_t bytes);
bool vmem_detach(void* va, size_t bytes);
void vmem_delete(VmemSegment* seg);
/// The device's compute units and maximum clock in kHz (cudaDevAttrMultiProcessorCount / ClockRate); device 0 only.
bool device_speed(int device, int* units, int* khz);

/// Registers pageable memory for fast device copies (cudaHostRegister).  Registered memory is a copy source or
/// destination only: kernels cannot address it (docs/XE.md, Runtime contract).
bool host_register(void* p, size_t bytes);
/// The same on engine device `device` instead of the current one.
bool host_register_on(int device, void* p, size_t bytes);
/// Whether engine device `a`'s kernels can access device `b`'s memory directly (sycl_ext_oneapi_peer_access: NVLink
/// or PCIe peer-to-peer, one backend); false for devices of different backends or without the extension.
bool peer_access(int a, int b);
/// Enables or disables peer access for directed pair `(src, dst)` with per-(pair, context generation) reference
/// counting. Requires same backend, distinct devices, and bidirectional peer_access capability.
bool enable_peer_access(int src, int dst);
bool disable_peer_access(int src, int dst);
/// Submits an async device-to-device peer copy on stream `s` (owned by `src_dev`) from `src` (on `src_dev`) to
/// `dst` (on `dst_dev`). Requires active peer access for `(src_dev, dst_dev)`.
bool copy_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, Stream s,
                     const char* what = "GPU peer copy", int layer = -1);
/// Whether engine devices `a` and `b` are run by the same backend (Level Zero, CUDA, HIP): one maker's runtime, whose
/// host USM and registrations the other device's runtime may not take.
bool same_backend(int a, int b);
/// The device's name as the runtime reports it.
std::string device_name(int device);
bool host_unregister_on(int device, void* p);
bool host_unregister(void* p);

/// Runs `fn` on a host thread after the work already on `s`; later work on `s` waits for it (cudaLaunchHostFunc).
bool launch_host(Stream s, std::function<void()> fn);

/// `timing`: the event can be measured with event_elapsed_ms (cudaEventCreate); without it only ordered and waited on,
/// which is cheaper to record (cudaEventDisableTiming).
bool event_create(Event** e, bool timing = false);
void event_destroy(Event* e);
/// Marks the current end of `s`.
bool event_record(Event* e, Stream s);
/// Whether `e` currently holds a recorded queue position.
bool event_recorded(const Event* e);
/// Clears a recorded event back to the unrecorded state (caller must ensure all waiters finished).
void event_reset(Event* e);
/// Done when the marked position has been reached. Returns Failed if `e` was not recorded.
Status event_status(const Event* e);
/// event_status(e) == Done: a failed or unrecorded query reads as false.
bool event_query(const Event* e);
/// Waits on the recording device's runtime (and checks async exceptions). Returns false if `e` was not recorded.
bool event_sync(const Event* e);
/// Makes later work on `s` wait for the marked position (cudaStreamWaitEvent).
bool stream_wait_event(Stream s, const Event* e);
/// Milliseconds between two completed events.
bool event_elapsed_ms(float* ms, const Event* from, const Event* to);

/// Starts recording the commands submitted to `s`; they are not executed.
bool begin_capture(Stream s);
/// Stops recording and finalizes the graph.  An empty recording fails.
bool end_capture(Stream s, Graph** out);
/// Stops a recording in progress and discards it (and the branches stream_fork opened on it).
void abandon_capture(Stream s);
/// A branch: what `to` is given next runs after everything `from` was given so far, beside what `from` is given
/// next.  While `from` records a graph, `to` records into the same graph until stream_join.
bool stream_fork(Stream from, Stream to);
/// The branch's end: what `into` is given next runs after everything `from` was given; `from` stops recording.
bool stream_join(Stream into, Stream from);
bool is_capturing(Stream s);
/// Launches a finalized graph on `s`.  When `done` is non-null, stores the launch's own completion event in `done`
/// (avoiding a redundant post-launch event submission on `s`).
bool graph_launch(const Graph* g, Stream s, Event* done = nullptr);
/// Whether a graph with branches may hold a kernel that waits for the host: false where the launch itself submits
/// the graph's nodes from the host and blocks once its queue is full, so a wait the host serves after the launch
/// never ends (HIP: the branched graph's nodes go through hip::Graph::RunOneNode, a kernel-argument ring).
bool graph_branches_may_wait_for_host();
size_t graph_nodes(const Graph* g);
/// Destroys a graph after draining the runtime's queues (null is a no-op).
void graph_destroy(Graph* g);

/// Host-mapped 32-bit signal memory for stream_write_u32 / stream_wait_u32_ge (and their kernel fallbacks):
/// allocates a 64-byte zeroed host-USM block (`h_ptr` on the host, `d_ptr` on the device; freed with free_signal_u32).
/// The 64-byte block also satisfies 64-bit hardware write ops (Level Zero's zexCommandListAppendWriteToMemory).
bool alloc_signal_u32(uint32_t** h_ptr, uint32_t** d_ptr);
void free_signal_u32(uint32_t* h_ptr);
/// Whether hardware stream memory operations (CUDA cuStreamWriteValue32/WaitValue32, HIP
/// hipStreamWriteValue32/WaitValue32, Level Zero zexCommandListAppendWriteToMemory/WaitOnMemory) are usable on the
/// current device (`in_graph`: inside a recorded SYCL command graph).  Probed once per device with a startup
/// self-test; controlled by XESTRATA_STREAM_MEMOP (0: off, 1: force on where the driver passes the self-test,
/// unset/auto: capability check and self-test).
bool stream_memop_usable(bool in_graph);
/// Stream-ordered 32-bit write (`*mapped_ptr = value`) through the backend's command-processor write op.  Returns
/// false (nothing submitted) when unavailable on `s`'s device or recording state; callers fall back to a kernel.
bool stream_write_u32(uint32_t* mapped_ptr, uint32_t value, Stream s = nullptr);
/// Stream-ordered 32-bit wait (`*mapped_ptr >= value`) through the backend's command-processor wait op.  Returns
/// false (nothing submitted) when unavailable on `s`'s device or recording state; callers fall back to a kernel.
bool stream_wait_u32_ge(const uint32_t* mapped_ptr, uint32_t value, Stream s = nullptr);

}  // namespace strata::gpu
