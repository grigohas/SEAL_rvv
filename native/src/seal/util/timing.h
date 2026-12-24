#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>

namespace seal { namespace util {

// Accumulate nanoseconds: microsecond truncation can turn short calls into 0 us.
struct PathStat
{
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> ns{0};
};

struct SiteStat
{
    const char *name;
    PathStat rvv, scalar;

    explicit SiteStat(const char *site_name) : name(site_name) {}
};

// These labels describe the exact regions wrapped by SEAL_PROFILE.
inline SiteStat g_ntt_fwd{
    "NTT forward transform (lazy kernel)"};
inline SiteStat g_ntt_inv{
    "NTT inverse transform (lazy kernel)"};
inline SiteStat g_ntt_init{
    "NTTTables root-power generation"};
inline SiteStat g_scalar_mul{
    "multiply_poly_scalar_coeffmod"};
inline SiteStat g_dyadic{
    "dyadic_product_coeffmod"};
inline SiteStat g_baseconv{
    "base conversion dot-product stage (includes row pointer setup)"};

struct ScopedPath
{
    PathStat &stat;
    std::chrono::steady_clock::time_point start;

    explicit ScopedPath(PathStat &path)
        : stat(path), start(std::chrono::steady_clock::now())
    {}

    ~ScopedPath()
    {
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();

        stat.ns.fetch_add(static_cast<uint64_t>(elapsed), std::memory_order_relaxed);
        stat.calls.fetch_add(1, std::memory_order_relaxed);
    }

    ScopedPath(const ScopedPath &) = delete;
    ScopedPath &operator=(const ScopedPath &) = delete;
};

#define SEAL_PROFILE(stat) ::seal::util::ScopedPath _seal_profile_scope(stat)

inline void print_path_report()
{
    // Prevent duplicate output if the report is requested explicitly and
    // the process-exit reporter runs later.
    static std::atomic<bool> already_printed{false};
    if (already_printed.exchange(true, std::memory_order_relaxed))
    {
        return;
    }

    auto row = [](const SiteStat &site) {
        const auto rvv_calls = site.rvv.calls.load(std::memory_order_relaxed);
        const auto rvv_ns = site.rvv.ns.load(std::memory_order_relaxed);
        const auto scalar_calls = site.scalar.calls.load(std::memory_order_relaxed);
        const auto scalar_ns = site.scalar.ns.load(std::memory_order_relaxed);

        std::cout << site.name << '\n'
                  << "   RVV   : " << rvv_calls << " calls, "
                  << std::fixed << std::setprecision(3)
                  << (static_cast<double>(rvv_ns) / 1.0e6) << " ms\n"
                  << "   scalar: " << scalar_calls << " calls, "
                  << (static_cast<double>(scalar_ns) / 1.0e6) << " ms\n";
    };

    std::cout << "\n=== RVV vs scalar path report ===\n";
    row(g_ntt_fwd);
    row(g_ntt_inv);
    row(g_ntt_init);
    row(g_scalar_mul);
    row(g_dyadic);
    row(g_baseconv);
}

// Automatic report at process exit. You can also call print_path_report()
// explicitly after the benchmark if you want to control when it is printed.
inline struct PathReporter
{
    ~PathReporter() { print_path_report(); }
} g_path_reporter;

}} // namespace seal::util
