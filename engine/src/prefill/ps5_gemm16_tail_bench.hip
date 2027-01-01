// ps5_gemm16_tail_bench.hip - the grouped PS5 prompt GEMM with the 64-row tail tile (k_gemm16h_grouped_tail, ps5_gemm16.cuh)
// against k_gemm16h_grouped<128>.  8 experts, (N 1024, K 2048) and (N 2048, K 512); row counts per expert from a fixed-seed
// exponential distribution (mean 254, minimum 1), and the edge counts 1 63 64 65 127 128 129 192 193 (every expert that many
// rows, and one mixed set).  Both kernels launch on the same grid (x = N tiles, y = ceil(max rows / 128), z = experts).  Every
// output element is the same FP32 fma chain in K order in either tile, so every output must be BITWISE equal.
// Prints TFLOP/s counted on the real rows, the speed ratio (base / tail), and "BITWISE EQUAL" or the first difference.
// Exit code 1 on any difference.
//   hipcc -O3 --offload-arch=gfx1013 -I<Strata>/engine/src/prefill ps5_gemm16_tail_bench.hip -o ps5_gemm16_tail_bench
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "ps5_gemm16.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); std::exit(1); } } while (0)

namespace {

constexpr int kExperts = 8;

// The timing: a warm-up, then kReps launches between two events (the same total for both kernels).
constexpr int kWarm = 3, kReps = 20;

template <class F>
float time_ms(F f) {
    for (int i = 0; i < kWarm; ++i) f();
    CK(hipDeviceSynchronize());
    hipEvent_t a, b;
    CK(hipEventCreate(&a));
    CK(hipEventCreate(&b));
    CK(hipEventRecord(a, nullptr));
    for (int r = 0; r < kReps; ++r) f();
    CK(hipEventRecord(b, nullptr));
    CK(hipEventSynchronize(b));
    float ms = 0.0f;
    CK(hipEventElapsedTime(&ms, a, b));
    CK(hipEventDestroy(a));
    CK(hipEventDestroy(b));
    return ms / kReps;
}

std::string join(const std::vector<int>& v) {
    std::string s;
    for (int x : v) s += " " + std::to_string(x);
    return s;
}

// One case: the same inputs, the two kernels, their outputs compared bit for bit, then timed.  true: bitwise equal.
bool run_case(const std::string& label, int N, int K, const std::vector<int>& rows, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    ps5g::Grouped g_tail{}, g_base{};   // (zeroed: entries past kExperts are never read)
    std::vector<uint16_t*> xw_bufs;
    std::vector<float*> y_bufs;         // y_bufs[2e] = tail's output of expert e, [2e + 1] = base's
    int max_rows = 0;
    long long total_rows = 0;
    double flops = 0.0;                 // counted on the real rows only
    for (int e = 0; e < kExperts; ++e) {
        const int T = rows[(size_t) e];
        max_rows = std::max(max_rows, T);
        total_rows += T;
        flops += 2.0 * (double) T * (double) N * (double) K;
        std::vector<uint16_t> hx((size_t) T * K), hw((size_t) N * K);
        for (auto& v : hx) v = __half_as_ushort(__float2half(nd(rng)));
        for (auto& v : hw) v = __half_as_ushort(__float2half(nd(rng) * 0.05f));
        uint16_t *dx = nullptr, *dw = nullptr;
        float *y1 = nullptr, *y2 = nullptr;
        CK(hipMalloc(&dx, hx.size() * sizeof(uint16_t)));
        CK(hipMalloc(&dw, hw.size() * sizeof(uint16_t)));
        CK(hipMalloc(&y1, (size_t) T * N * sizeof(float)));
        CK(hipMalloc(&y2, (size_t) T * N * sizeof(float)));
        CK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CK(hipMemcpy(dw, hw.data(), hw.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        g_tail.x[e] = g_base.x[e] = dx;
        g_tail.w[e] = g_base.w[e] = dw;
        g_tail.rows[e] = g_base.rows[e] = T;
        g_tail.y[e] = y1;
        g_base.y[e] = y2;
        xw_bufs.push_back(dx);
        xw_bufs.push_back(dw);
        y_bufs.push_back(y1);
        y_bufs.push_back(y2);
    }
    // the same grid as ps5g::gemm16_grouped's 128-row dispatch
    const dim3 grid((unsigned) ((N + 127) / 128), (unsigned) ((max_rows + 127) / 128), (unsigned) kExperts);
    auto launch_tail = [&] {
        ps5g::k_gemm16h_grouped_tail<<<grid, 256, 0, nullptr>>>(g_tail, N, K, N);
        CK(hipGetLastError());
    };
    auto launch_base = [&] {
        ps5g::k_gemm16h_grouped<128><<<grid, 256, 0, nullptr>>>(g_base, N, K, N);
        CK(hipGetLastError());
    };

    // correctness: one launch of each, outputs zeroed first (a row the kernel did not write would then differ)
    for (int e = 0; e < kExperts; ++e) {
        const size_t bytes = (size_t) rows[(size_t) e] * N * sizeof(float);
        CK(hipMemset(y_bufs[2 * e], 0, bytes));
        CK(hipMemset(y_bufs[2 * e + 1], 0, bytes));
    }
    launch_tail();
    launch_base();
    CK(hipDeviceSynchronize());

    bool same = true;
    std::string first;
    for (int e = 0; e < kExperts && same; ++e) {
        const size_t n = (size_t) rows[(size_t) e] * N;
        std::vector<float> a(n), b(n);
        CK(hipMemcpy(a.data(), y_bufs[2 * e], n * sizeof(float), hipMemcpyDeviceToHost));
        CK(hipMemcpy(b.data(), y_bufs[2 * e + 1], n * sizeof(float), hipMemcpyDeviceToHost));
        if (std::memcmp(a.data(), b.data(), n * sizeof(float)) == 0) continue;
        for (size_t i = 0; i < n; ++i) {
            uint32_t ua, ub;
            std::memcpy(&ua, &a[i], sizeof ua);
            std::memcpy(&ub, &b[i], sizeof ub);
            if (ua == ub) continue;
            char buf[256];
            std::snprintf(buf, sizeof buf, "expert %d row %zu col %zu: tail %.9g (0x%08x), base %.9g (0x%08x)", e, i / (size_t) N,
                          i % (size_t) N, a[i], ua, b[i], ub);
            first = buf;
            break;
        }
        same = false;
    }

    // timing: both kernels on the same inputs; the outputs are rewritten in full on every launch
    const float t_base = time_ms(launch_base);
    const float t_tail = time_ms(launch_tail);
    const double tf_base = flops / ((double) t_base * 1e-3) / 1e12;
    const double tf_tail = flops / ((double) t_tail * 1e-3) / 1e12;
    std::printf("%-30s N %4d K %4d rows %5lld max %4d | base %8.3f ms %6.2f TF/s | tail %8.3f ms %6.2f TF/s | speed ratio base/tail %5.3f | %s\n",
                label.c_str(), N, K, total_rows, max_rows, (double) t_base, tf_base, (double) t_tail, tf_tail,
                (double) t_base / (double) t_tail, same ? "BITWISE EQUAL" : "DIFFERENT");
    if (!same) std::printf("  first difference: %s\n", first.c_str());

    for (uint16_t* p : xw_bufs) CK(hipFree(p));
    for (float* p : y_bufs) CK(hipFree(p));
    return same;
}

}  // namespace

int main() {
    std::mt19937 rng(20260101u);   // fixed seed: the same draws and inputs every run
    // expert row counts: exponential with mean 254, rounded, at least 1
    std::exponential_distribution<double> ex(1.0 / 254.0);
    std::vector<std::vector<int>> draws;
    for (int d = 0; d < 4; ++d) {
        std::vector<int> r((size_t) kExperts);
        for (auto& v : r) v = std::max<int>(1, (int) std::lround(ex(rng)));
        draws.push_back(r);
    }
    const std::vector<int> edges = {1, 63, 64, 65, 127, 128, 129, 192, 193};
    const std::vector<int> mixed = {1, 63, 64, 65, 127, 128, 129, 192};
    const int shapes[2][2] = {{1024, 2048}, {2048, 512}};   // (N, K)

    bool all_same = true;
    for (const auto& sh : shapes) {
        for (size_t d = 0; d < draws.size(); ++d)
            all_same = run_case("exp draw " + std::to_string(d) + " [" + join(draws[d]) + " ]", sh[0], sh[1], draws[d], rng) && all_same;
        for (int c : edges) {
            const std::vector<int> r((size_t) kExperts, c);
            all_same = run_case("edge all " + std::to_string(c), sh[0], sh[1], r, rng) && all_same;
        }
        all_same = run_case("edge mixed [" + join(mixed) + " ]", sh[0], sh[1], mixed, rng) && all_same;
    }
    std::printf("%s\n", all_same ? "ALL BITWISE EQUAL" : "DIFFERENCES FOUND");
    return all_same ? 0 : 1;
}
