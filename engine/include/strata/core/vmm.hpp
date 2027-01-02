#pragma once
// CUDA & ROCm 6+ HIP virtual memory (the elastic K/V & expert pool): an address range reserved once, whose physical memory
// is mapped and unmapped in chunks of the device's granularity (2 MiB).  The K/V pools grow with the context by taking chunks
// the expert cache gives up, and neither moves: every captured graph and stored pointer stays valid.  The driver calls are
// reached through the runtime's entry-point query on CUDA (and hipMemMap on ROCm 6+ HIP), so nothing links libcuda directly.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "strata/core/kfd_settle.hpp"

namespace strata::core {

/// Whether HIP virtual memory (hipMemMap / hipMemUnmap) is enabled for a device and host OS.
/// Explicit STRATA_HIP_VMM=0 disables it everywhere; STRATA_HIP_VMM=1 opts in everywhere.
/// When unset/empty: disabled by default on Windows HIP (WDDM silent corruption on gfx1201) and
/// on Linux gfx103x (RX 6000 / RDNA2, ROCm hipMemUnmap->hipMemMap UTCL2 fault, #7884).
inline bool hip_vmm_enabled(const char* gcn_arch, bool linux_host, bool win_host, const char* env) noexcept {
    if (env != nullptr && env[0] != '\0') {
        if (env[0] == '0') return false;
        if (env[0] == '1') return true;
    }
    if (win_host) return false;
    if (linux_host && gcn_arch != nullptr && std::strncmp(gcn_arch, "gfx103", 6) == 0) return false;
    return true;
}

inline bool hip_vmm_enabled_for_arch(const char* gcn_arch, bool linux_host, const char* env) noexcept {
    return hip_vmm_enabled(gcn_arch, linux_host, false, env);
}

/// #7884 / #10938: on Linux HIP (ROCm 7.x), unmapping grown elastic K/V chunks and remapping them back into
/// the expert cache (`hipMemUnmap` -> `hipMemMap` into `xcache`) triggers AMDGPU UTCL2 page faults on the next
/// SDMA or shader write.  Match `q4lite`'s `STRATA_Q4_ELASTIC_KEEP` rule: keep grown K/V chunks mapped by default
/// on Linux HIP (bounded by the longest context served), with `STRATA_Q4_ELASTIC_KEEP=0` restoring hand-back.
/// gfx1013 (PS5) hands back by default: its shared memory is small (a 238K chat holds 3 GiB of K/V, more than half of the expert
/// cache), and the remap has run there without a fault; `STRATA_Q4_ELASTIC_KEEP=1` keeps the chunks mapped.
inline bool hip_kv_trim_keep_mapped(bool is_hip, bool is_windows, const char* keep_env, const char* gcn_arch = nullptr) noexcept {
    if (!is_hip || is_windows) return false;
    if (keep_env != nullptr && keep_env[0] == '0') return false;
    if (keep_env != nullptr && keep_env[0] == '1') return true;
    return gcn_arch == nullptr || std::strncmp(gcn_arch, "gfx1013", 7) != 0;
}

/// A physical chunk: the driver's allocation handle (CUmemGenericAllocationHandle); 0 = none.
using VmmChunk = unsigned long long;

/// The current device supports it and the entry points resolved.
bool vmm_available();
/// The chunk size (0 when not available).
uint64_t vmm_granularity();
/// A new physical chunk on the current device (0: out of memory), and its release.
VmmChunk vmm_chunk_new();
void vmm_chunk_free(VmmChunk h);

class VmmRange {
public:
    VmmRange() = default;
    ~VmmRange() { release(); }
    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    /// Reserves `bytes` (rounded up to whole chunks) of addresses, nothing mapped.
    bool reserve(uint64_t bytes);
    /// Unmaps and frees every chunk, then the addresses.
    void release();
    uint8_t* base() const { return (uint8_t*) (uintptr_t) base_; }
    int device() const { return dev_; }
    int64_t chunks() const { return (int64_t) h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(std::size_t) i] != 0; }
    int64_t mapped_count() const;
    uint64_t mapped_bytes() const { return (uint64_t) mapped_count() * vmm_granularity(); }
    /// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns 0, to a new chunk.
    /// Readable and writable when it returns; false: out of memory (what was mapped stays mapped).
    template <class Take> bool map_range(int64_t lo, int64_t hi, Take take);
    /// Unmaps chunk i and hands back its physical chunk (0 when it was not mapped).
    VmmChunk unmap(int64_t i);

private:
    bool map_one(int64_t i, VmmChunk h);
    bool set_access(int64_t lo, int64_t hi);
    /// Readable and writable [lo, hi) (all newly mapped); when that fails they are unmapped and freed again, so no
    /// chunk counts as mapped without access.
    bool commit_run(int64_t lo, int64_t hi);
    unsigned long long base_ = 0;
    int dev_ = -1;              // device that owns this VMM reservation (multi-GPU safe, #11669)
    std::vector<VmmChunk> h_;   // per chunk: its physical chunk, 0 = unmapped
};

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, Take take) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    int64_t run = -1;   // access is set once per run of newly mapped chunks (it costs as much as the map)
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !commit_run(run, i)) return false;
            run = -1;
            continue;
        }
        VmmChunk h = take();
        if (h == 0) h = vmm_chunk_new();
        if (h == 0 || !map_one(i, h)) {
            if (h != 0) vmm_chunk_free(h);
            if (run >= 0) commit_run(run, i);
            return false;
        }
        if (run < 0) run = i;
    }
    return run < 0 || commit_run(run, hi);
}

// ---- PS5 (STRATA_PS5_MAP_GUARD=1): chunks mapped while the AMD driver had the process's GPU queues evicted.
// An integrated AMD GPU under memory pressure: TTM swaps GPU buffers out and KFD evicts every queue of the process until
// they are back (/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms counts the time).  A chunk mapped (hipMemMap +
// hipMemSetAccess) around such an eviction could come out unmapped for the GPU: its first touch - the clearing memset of a
// K/V grow - was a GPU page fault and the engine aborted (PS5, decode-time grows of a 29K-80K token reply; a stress of one
// grow every ~100 windows faulted at grow 1 and grow 20, with only 10-220 ms of queue eviction in the request).  So the new
// chunks of a grow are not touched until the counter has been quiet for 0.3 s (0.3 s at least: 60 of 60 stress grows clean,
// none of them needed a remap); if it moved since just before the maps, each is unmapped and mapped again (its own handle)
// and the wait repeats.  Without a readable counter it waits 0.3 s.  Off: nothing changes.
inline bool vmm_map_guard_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PS5_MAP_GUARD"); return v != nullptr && v[0] == '1'; }();
    return on;
}
/// The process's KFD eviction time in ms; -1 when the guard is off or the counter cannot be read.
inline int64_t vmm_evicted_ms() {
#if defined(__linux__)
    if (!vmm_map_guard_on()) return -1;
    static const std::string dir = kfd_settle::own_proc_dir();
    const kfd_settle::Reading r = kfd_settle::read_own_evicted_ms(dir);
    return r.kind == kfd_settle::Reading::Ok ? r.ms : -1;
#else
    return -1;
#endif
}
/// `fresh`: chunks mapped since `before` (vmm_evicted_ms just before the maps) that nothing has touched yet.  false: a remap failed.
inline bool vmm_guard_fresh(const std::vector<std::pair<VmmRange*, int64_t>>& fresh, int64_t before, const char* what) {
#if defined(__linux__)
    if (!vmm_map_guard_on() || fresh.empty()) return true;
    if (before < 0) {   // no counter to watch: the settling time alone (what kept 60 of 60 stress grows clean on the PS5)
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        return true;
    }
    static const std::string dir = kfd_settle::own_proc_dir();
    const auto t_start = std::chrono::steady_clock::now();
    for (int attempt = 0; attempt < 8; ++attempt) {
        (void) kfd_settle::settle([] { return kfd_settle::read_own_evicted_ms(dir); },
                                  [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); },
                                  [](double s) { std::this_thread::sleep_for(std::chrono::duration<double>(s)); }, 0.3, 5.0, 0.02);
        const int64_t after = vmm_evicted_ms();
        if (after < 0 || after == before) {
            if (attempt > 0)
                std::fprintf(stderr, "strata PS5: %s: clean after %d remap(s), %.2f s\n", what, attempt,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
            return true;
        }
        std::fprintf(stderr, "strata PS5: %lld ms of GPU queue eviction around %s: mapping its %zu new chunks again\n",
                     (long long) (after - before), what, fresh.size());
        for (const auto& f : fresh) {
            const VmmChunk h = f.first->unmap(f.second);
            if (h == 0) return false;
            if (!f.first->map_range(f.second, f.second + 1, [h]() { return h; })) return false;
        }
        before = after;
    }
    std::fprintf(stderr, "strata PS5: %s: the evictions did not stop; going on\n", what);
#else
    (void) fresh; (void) before; (void) what;
#endif
    return true;
}

}  // namespace strata::core
