// Per-operation latency percentiles and throughput for the fast and the
// reference book on the same seeded mixed stream.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

#include "event_stream.hpp"
#include "holdingsalpha/order_book.hpp"
#include "holdingsalpha/reference_book.hpp"

using namespace holdingsalpha;
namespace common = holdingsalpha::common;
using Clock = std::chrono::steady_clock;

namespace {

constexpr std::size_t kEvents = 2000000;
constexpr std::size_t kWarmup = 100000;

template <class Book>
Book make_book() {
    if constexpr (std::is_same_v<Book, OrderBook>) {
        return OrderBook(common::kBasePrice, common::kLevels, 1 << 20);
    } else {
        return Book();
    }
}

double percentile(const std::vector<std::uint32_t>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    const auto rank = static_cast<std::size_t>(std::ceil(p * static_cast<double>(sorted.size())));
    return static_cast<double>(sorted[std::max<std::size_t>(rank, 1) - 1]);
}

const char* name_of(common::Kind kind) {
    switch (kind) {
        case common::Kind::Limit: return "limit";
        case common::Kind::Market: return "market";
        case common::Kind::Cancel: return "cancel";
        case common::Kind::Modify: return "modify";
    }
    return "?";
}

template <class Book>
void report(const char* label, const std::vector<common::Event>& stream) {
    // Throughput pass without per-event timers.
    double msgs_per_sec = 0.0;
    {
        auto book = make_book<Book>();
        const auto start = Clock::now();
        for (const auto& e : stream) common::apply(book, e);
        const std::chrono::duration<double> elapsed = Clock::now() - start;
        msgs_per_sec = static_cast<double>(stream.size()) / elapsed.count();
    }

    // Latency pass. Each sample includes the cost of reading the clock.
    std::array<std::vector<std::uint32_t>, 4> samples;
    {
        auto book = make_book<Book>();
        for (std::size_t i = 0; i < stream.size(); ++i) {
            const auto& e = stream[i];
            const auto t0 = Clock::now();
            common::apply(book, e);
            const auto t1 = Clock::now();
            if (i < kWarmup) continue;
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            samples[static_cast<std::size_t>(e.kind)].push_back(static_cast<std::uint32_t>(ns));
        }
    }

    std::printf("\n%s  (%.2f million msgs/s over %zu events)\n", label, msgs_per_sec / 1e6, stream.size());
    std::printf("  %-8s %10s %10s %10s %10s\n", "op", "count", "p50 ns", "p99 ns", "p99.9 ns");
    for (std::size_t k = 0; k < samples.size(); ++k) {
        auto& s = samples[k];
        std::sort(s.begin(), s.end());
        std::printf("  %-8s %10zu %10.0f %10.0f %10.0f\n", name_of(static_cast<common::Kind>(k)), s.size(),
                    percentile(s, 0.50), percentile(s, 0.99), percentile(s, 0.999));
    }
}

}  // namespace

int main() {
    common::StreamConfig cfg;
    cfg.events = kEvents;
    const auto stream = common::make_stream(cfg);
    std::printf("stream: seed %llu, %zu events, warmup %zu discarded\n",
                static_cast<unsigned long long>(cfg.seed), stream.size(), kWarmup);
    report<OrderBook>("OrderBook (flat levels, pooled intrusive lists)", stream);
    report<ReferenceBook>("ReferenceBook (std::map plus std::list)", stream);
    return 0;
}
