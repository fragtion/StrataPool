// include/strata/core/stall_stacks_linux.hpp - the call stack of every thread, for the stall report (Linux with glibc).
//
// A stall report that names only each thread's state (R / S, wchan) cannot tell which wait is stuck (strata-ps5 issue #2).
// Each thread prints its own stack from a signal handler, one at a time, as `module(function+offset) [address]`: name a
// frame without a symbol with `addr2line -Cfie <module> <offset>`.  Called by the watchdog right before the engine stops.
// STRATA_STALL_STACKS=0 turns it off.
#pragma once

#include <cstdio>
#include <cstdlib>

#if defined(__linux__) && defined(__GLIBC__)
#include <cerrno>
#include <dirent.h>
#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <vector>

namespace strata::core::stall_stacks_linux {
inline std::atomic<int> g_fd{2};
inline std::atomic<int> g_done{0};

inline void handler(int) {
    const int saved = errno;
    const int fd = g_fd.load(std::memory_order_acquire);
    const long tid = (long) syscall(SYS_gettid);
    char name[32] = "?";
    {   // (the name of the thread itself; open / read / close are async-signal-safe)
        const int f = open("/proc/thread-self/comm", O_RDONLY | O_CLOEXEC);
        if (f >= 0) {
            const ssize_t n = read(f, name, sizeof name - 1);
            if (n > 0) name[name[n - 1] == '\n' ? n - 1 : n] = '\0';
            close(f);
        }
    }
    char head[96];
    const int len = std::snprintf(head, sizeof head, "  stack of thread %ld (%s):\n", tid, name);
    if (len > 0) { const ssize_t w = write(fd, head, (size_t) len); (void) w; }
    void* frames[32];
    const int n = backtrace(frames, 32);
    if (n > 2) backtrace_symbols_fd(frames + 2, n - 2, fd);   // (without the handler and the signal's return frame)
    g_done.fetch_add(1, std::memory_order_acq_rel);
    errno = saved;
}

/// Prints every other thread's stack to `f`; returns how many answered.  A thread that does not answer within 100 ms (in an
/// uninterruptible kernel call) is named and passed over.
inline int print(std::FILE* f) {
    if (const char* e = std::getenv("STRATA_STALL_STACKS"); e != nullptr && e[0] == '0') return 0;
    void* warm[2];
    (void) backtrace(warm, 2);   // (its first call loads libgcc: not from the handler)
    struct sigaction sa {}, old {};
    sa.sa_handler = handler;
    sa.sa_flags = SA_RESTART;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGUSR2, &sa, &old) != 0) return 0;
    std::vector<long> tids;
    if (DIR* d = opendir("/proc/self/task")) {
        while (const dirent* e = readdir(d))
            if (e->d_name[0] >= '0' && e->d_name[0] <= '9') tids.push_back(std::atol(e->d_name));
        closedir(d);
    }
    std::sort(tids.begin(), tids.end());   // the main thread first
    std::fprintf(f, "  thread stacks (STRATA_STALL_STACKS=0: off; innermost first; addr2line -Cfie MODULE OFFSET names a frame):\n");
    std::fflush(f);
    g_fd.store(fileno(f), std::memory_order_release);
    const long self = (long) syscall(SYS_gettid);
    int answered = 0;
    for (const long t : tids) {
        if (t == self) continue;
        const int before = g_done.load(std::memory_order_acquire);
        if (syscall(SYS_tgkill, (long) getpid(), t, SIGUSR2) != 0) continue;   // (it ended meanwhile)
        int ms = 0;
        while (g_done.load(std::memory_order_acquire) == before && ms < 100) { usleep(1000); ++ms; }
        if (g_done.load(std::memory_order_acquire) != before) ++answered;
        else { std::fprintf(f, "  stack of thread %ld: no answer (in the kernel)\n", t); std::fflush(f); }
    }
    // the handler stays: a late answer must not kill the process with SIGUSR2's default action (it is about to stop anyway)
    return answered;
}
}  // namespace strata::core::stall_stacks_linux
#else
namespace strata::core::stall_stacks_linux {
inline int print(std::FILE*) { return 0; }
}
#endif
