#!/usr/bin/env python3
"""PS5 stage-pool grower against a decode, without a GPU.

The grower's methods are extracted verbatim from expert_source.cpp and compiled with a minimal class scaffold and a
fake GPU runtime that has the one property that matters: unregistering page-locked memory waits for the GPU (HIP:
hipHostUnregister -> SyncAllStreams), and the GPU's verify window waits for the host, which needs stage_mu_.
Run with Python 3 and a C++17 compiler (CXX, default c++).  --source PATH tests another copy of the file.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

METHODS = [
    'static void* ps5_map_pages(size_t n) {',
    'static void ps5_unmap_pages(void* p, size_t n) {',
    'void FileExpertSource::StageBufFree::operator()(uint8_t* p) const noexcept {',
    'void FileExpertSource::ps5_prompt_end() {',
    'void FileExpertSource::ps5_prompt_begin(int64_t n_tokens) {',
    'void FileExpertSource::ps5_grow_worker() {',
    'void FileExpertSource::ps5_grow_stop() {',
    'size_t FileExpertSource::ps5_trim_stage_pool(size_t keep, bool idle_only) {',
]


def method(text, head):
    start = text.index(head)
    depth = 0
    for end in range(text.index('{', start), len(text)):
        depth += (text[end] == '{') - (text[end] == '}')
        if depth == 0:
            return text[start:end + 1]
    raise ValueError('unclosed: ' + head)


SCAFFOLD = r'''
#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

// ---- the fake GPU runtime
using cudaError_t = int; using cudaEvent_t = void*;
constexpr int cudaSuccess = 0;
constexpr unsigned cudaHostRegisterPortable = 1, cudaHostRegisterMapped = 2;
static std::atomic<bool> gpu_waits{false};          // a verify window spins on a host flag
static std::atomic<int> registered{0}, unregistered{0}, unregistered_by_grower{0}, register_ms{0};
static thread_local bool is_grower = false;
static int cudaGetLastError() { return 0; }
static int cudaHostRegister(void*, size_t, unsigned) {
    if (int ms = register_ms.load()) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    ++registered;
    return 0;
}
static int cudaHostUnregister(void*) {              // SyncAllStreams: returns when the GPU is idle
    if (is_grower) ++unregistered_by_grower;
    while (gpu_waits.load()) std::this_thread::sleep_for(std::chrono::microseconds(50));
    ++unregistered;
    return 0;
}
static int cudaFreeHost(void* p) { while (gpu_waits.load()) std::this_thread::sleep_for(std::chrono::microseconds(50)); std::free(p); return 0; }
static int cudaHostGetDevicePointer(void** d, void* p, unsigned) { *d = p; return 0; }
static int cudaEventSynchronize(cudaEvent_t) { while (gpu_waits.load()) std::this_thread::sleep_for(std::chrono::microseconds(50)); return 0; }
static int cudaEventDestroy(cudaEvent_t) { return 0; }

static std::atomic<uint64_t> avail_mib{1200};
static bool available_memory_bytes(uint64_t& b) { b = avail_mib.load() << 20; return true; }
namespace strata::platform { static void name_this_thread(const char*) { is_grower = true; } }
static std::atomic<size_t> g_ps5_grow_map_bytes{0};
static uint64_t ps5_restore_keep() { return 900ull << 20; }
static uint64_t ps5_kv_reserve() { return 2400ull << 20; }
static size_t ps5_stage_grow_n() { return 32; }
constexpr uint64_t kStageAge = 3;

class FileExpertSource {
public:
    struct StageBufFree { bool pinned = false, registered = false; void operator()(uint8_t* p) const noexcept; };
    std::mutex stage_mu_;
    std::condition_variable ps5_grow_cv_;
    std::vector<std::unique_ptr<uint8_t[], StageBufFree>> stage_buf_;
    std::vector<const uint8_t*> stage_dev_;
    std::vector<int64_t> stage_key_;
    std::vector<uint64_t> stage_epoch_, stage_used_;
    std::vector<char> stage_busy_, stage_pf_, stage_ev_live_;
    std::vector<void*> stage_ev_;
    std::unordered_map<int64_t, size_t> stage_of_;
    std::unordered_map<const uint8_t*, size_t> stage_idx_;
    int64_t stage_blob_ = 65536;
    uint64_t epoch_ = 100;
    std::vector<uint8_t*> ps5_grow_free_;
    std::vector<std::pair<uint8_t*, const uint8_t*>> ps5_grow_dev_;
    std::thread ps5_grow_th_;
    size_t ps5_stage_base_ = 0;
    bool ps5_grow_active_ = false, ps5_grow_failed_ = false, ps5_grow_quit_ = false, ps5_grow_busy_ = false;
    bool ps5_tail_released_ = false, ps5_room_held_ = false, ps5_kv_wants_ = false;
    std::atomic<int> ps5_prompts_{0};
    std::atomic<bool> ps5_trim_wanted_{false};
    std::vector<uint64_t> ps5_part_lo_;
    void ps5_restore_parts(uint64_t, size_t, const char*) {}
    void ps5_prompt_begin(int64_t);
    void ps5_prompt_end();
    void ps5_grow_worker();
    void ps5_grow_stop();
    size_t ps5_trim_stage_pool(size_t keep, bool idle_only = false);

    void pool(size_t n) {                           // n registered buffers in the pool, as a decode leaves them
        for (size_t i = 0; i < n; ++i) {
            uint8_t* p = (uint8_t*) mmap(nullptr, 65536, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            stage_idx_[p] = stage_buf_.size();
            stage_buf_.emplace_back(p, StageBufFree{true, true});
            stage_dev_.push_back(p); stage_key_.push_back(-1); stage_epoch_.push_back(0); stage_used_.push_back(0);
            stage_busy_.push_back(0); stage_pf_.push_back(0); stage_ev_.push_back(nullptr); stage_ev_live_.push_back(0);
        }
    }
    void start() { g_ps5_grow_map_bytes = 65536; ps5_grow_th_ = std::thread([this] { ps5_grow_worker(); }); }
    size_t ready() { std::lock_guard<std::mutex> lk(stage_mu_); return ps5_grow_free_.size(); }
};
'''

CASES = r'''
static int failures = 0;
static void check(bool ok, const char* what) { std::printf("%s %s\n", ok ? "PASS" : "FAIL", what); std::fflush(stdout); failures += !ok; }
using Clock = std::chrono::steady_clock;

// A decode for `ms`: every layer the GPU's window waits for the host, and the host takes stage_mu_ to claim its misses.
// false: the host could not take it for 2 s while the window waited (the engine's watchdog would abort after 60 s).
static bool decode(FileExpertSource& s, int ms) {
    const auto end = Clock::now() + std::chrono::milliseconds(ms);
    while (Clock::now() < end) {
        gpu_waits = true;
        std::this_thread::sleep_for(std::chrono::microseconds(300));
        const auto t0 = Clock::now();
        bool got;
        while (!(got = s.stage_mu_.try_lock()) && Clock::now() - t0 < std::chrono::seconds(2)) std::this_thread::yield();
        gpu_waits = false;                          // the host serves the layer (or, on a deadlock, the test lets go)
        if (!got) return false;
        s.stage_mu_.unlock();
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}
static void reset() { registered = unregistered = unregistered_by_grower = register_ms = 0; avail_mib = 1200; gpu_waits = false; }

int main() {
    {   // the crash of GitHub issue #2: a chat turn (a prompt under 1,024 tokens) keeps the full pool and switches growth
        // off; no claim switches it on again, because the pool is at its maximum
        reset();
        FileExpertSource s; s.pool(32); s.ps5_stage_base_ = 3; s.ps5_grow_active_ = true; s.start();
        s.ps5_prompt_begin(200); s.ps5_prompt_end();
        const bool ok = decode(s, 2600);
        check(ok, "a decode after a short prompt with a full pool does not deadlock");
        check(registered == 0, "growth that is off page-locks nothing");
        check(unregistered_by_grower == 0, "the grower never frees page-locked memory (full pool)");
        s.ps5_grow_stop();
    }
    {   // the pool at its maximum while growth is on: the ready buffers do not pile up ("gave back 765 ... and 27 spare")
        reset();
        FileExpertSource s; s.pool(28); s.ps5_stage_base_ = 3; s.ps5_grow_active_ = true; s.start();
        check(decode(s, 2600), "a decode with growth on does not deadlock");
        check(s.ready() == 4, "pool + ready buffers stop at STRATA_PS5_STAGE_GROW");
        s.ps5_grow_stop();
    }
    {   // growth still works: 8 ready buffers, and a new one for each that is taken
        reset();
        FileExpertSource s; s.pool(3); s.ps5_stage_base_ = 3; s.ps5_grow_active_ = true; s.start();
        check(decode(s, 300) && s.ready() == 8, "a decode that claims gets 8 buffers ready");
        { std::lock_guard<std::mutex> lk(s.stage_mu_); uint8_t* p = s.ps5_grow_free_.back(); s.ps5_grow_free_.pop_back(); munmap(p, 65536); }
        s.ps5_grow_cv_.notify_one();
        check(decode(s, 300) && s.ready() == 8, "a taken buffer is replaced");
        s.ps5_grow_stop();
    }
    {   // a prompt begins while a buffer is being page-locked: a short one, then a decode at once
        reset();
        register_ms = 60;
        FileExpertSource s; s.pool(10); s.ps5_stage_base_ = 3; s.ps5_grow_active_ = true; s.start();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        s.ps5_prompt_begin(200); s.ps5_prompt_end();
        check(decode(s, 1200), "a short prompt during a registration does not deadlock the next decode");
        check(unregistered_by_grower == 0, "the grower never frees page-locked memory (short prompt)");
        s.ps5_grow_stop();
    }
    {   // ... and a long one: its trim gives every grown buffer back, the one in flight too
        reset();
        register_ms = 60;
        FileExpertSource s; s.pool(10); s.ps5_stage_base_ = 3; s.ps5_grow_active_ = true; s.start();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        s.ps5_prompt_begin(5000);
        check(s.stage_buf_.size() == 3 && s.ready() == 0 && unregistered == 7 + registered, "a long prompt gets all the grown RAM back");
        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        check(s.ready() == 0 && unregistered == 7 + registered, "nothing grows while a prompt is read");
        s.ps5_prompt_end();
        check(unregistered_by_grower == 0, "the grower never frees page-locked memory (long prompt)");
        s.ps5_grow_stop();
    }
    {   // the valve: little RAM, also while growth is off
        reset();
        avail_mib = 400;
        FileExpertSource s; s.pool(10); s.ps5_stage_base_ = 3; s.ps5_grow_active_ = true; s.start();
        check(decode(s, 900), "a decode with little RAM does not deadlock");
        check(s.ps5_trim_wanted_ && registered == 0 && unregistered_by_grower == 0, "the valve only asks for the trim");
        s.ps5_prompt_begin(200);
        check(s.stage_buf_.size() == 3, "the next prompt trims the pool, a short one too");
        s.ps5_prompt_end();
        s.ps5_grow_stop();
    }
    std::printf(failures ? "%d check(s) failed\n" : "all checks passed\n", failures);
    std::fflush(stdout);
    std::_Exit(failures != 0);
}
'''


def main():
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default=str(here / 'engine/src/core/expert_source.cpp'))
    text = Path(ap.parse_args().source).read_text(encoding='utf-8')
    code = SCAFFOLD + '\n\n'.join(method(text, h).replace(', bool idle_only = false', ', bool idle_only') for h in METHODS) + CASES
    with tempfile.TemporaryDirectory() as d:
        src, exe = Path(d) / 'grower.cpp', Path(d) / 'grower'
        src.write_text(code, encoding='utf-8')
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O1', '-pthread', str(src), '-o', str(exe)], check=True)
        sys.exit(subprocess.run([str(exe)], timeout=120).returncode)


if __name__ == '__main__':
    main()
