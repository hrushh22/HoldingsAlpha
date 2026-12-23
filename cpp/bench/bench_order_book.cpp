#include <benchmark/benchmark.h>

#include <algorithm>
#include <random>
#include <type_traits>
#include <vector>

#include "event_stream.hpp"
#include "holdingsalpha/order_book.hpp"
#include "holdingsalpha/reference_book.hpp"

using namespace holdingsalpha;
namespace common = holdingsalpha::common;

namespace {

constexpr std::int64_t kOrders = 100000;

template <class Book>
Book make_book() {
    if constexpr (std::is_same_v<Book, OrderBook>) {
        return OrderBook(common::kBasePrice, common::kLevels, kOrders);
    } else {
        return Book();
    }
}

Price spread_price(Side side, std::int64_t i) {
    const Price mid = common::kBasePrice + static_cast<Price>(common::kLevels / 2);
    const Price off = 1 + (i * 7919) % 200;
    return side == Side::Buy ? mid - off : mid + off;
}

template <class Book>
void fill_resting(Book& book, Side side, Qty qty) {
    for (std::int64_t i = 0; i < kOrders; ++i) {
        book.add_limit(static_cast<OrderId>(i + 1), side, spread_price(side, i), qty);
    }
}

template <class Book>
void BM_Add(benchmark::State& state) {
    for (auto _ : state) {
        state.PauseTiming();
        auto book = make_book<Book>();
        state.ResumeTiming();
        for (std::int64_t i = 0; i < kOrders; ++i) {
            const Side side = (i & 1) ? Side::Buy : Side::Sell;
            benchmark::DoNotOptimize(
                book.add_limit(static_cast<OrderId>(i + 1), side, spread_price(side, i), 10).size());
        }
    }
    state.SetItemsProcessed(state.iterations() * kOrders);
}

template <class Book>
void BM_Cancel(benchmark::State& state) {
    std::vector<OrderId> ids(kOrders);
    for (std::int64_t i = 0; i < kOrders; ++i) ids[static_cast<std::size_t>(i)] = static_cast<OrderId>(i + 1);
    std::mt19937_64 rng(5);
    std::shuffle(ids.begin(), ids.end(), rng);
    for (auto _ : state) {
        state.PauseTiming();
        auto book = make_book<Book>();
        fill_resting(book, Side::Buy, 10);
        state.ResumeTiming();
        for (OrderId id : ids) benchmark::DoNotOptimize(book.cancel(id));
    }
    state.SetItemsProcessed(state.iterations() * kOrders);
}

template <class Book>
void BM_Market(benchmark::State& state) {
    for (auto _ : state) {
        state.PauseTiming();
        auto book = make_book<Book>();
        fill_resting(book, Side::Sell, 10);
        state.ResumeTiming();
        for (std::int64_t i = 0; i < kOrders; ++i) {
            benchmark::DoNotOptimize(
                book.market(static_cast<OrderId>(kOrders + i + 1), Side::Buy, 10).size());
        }
    }
    state.SetItemsProcessed(state.iterations() * kOrders);
}

template <class Book>
void BM_Mixed(benchmark::State& state) {
    common::StreamConfig cfg;
    cfg.events = 500000;
    const auto stream = common::make_stream(cfg);
    for (auto _ : state) {
        state.PauseTiming();
        auto book = make_book<Book>();
        state.ResumeTiming();
        for (const common::Event& e : stream) benchmark::DoNotOptimize(common::apply(book, e).size());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(stream.size()));
}

}  // namespace

BENCHMARK(BM_Add<OrderBook>)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Add<ReferenceBook>)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Cancel<OrderBook>)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Cancel<ReferenceBook>)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Market<OrderBook>)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Market<ReferenceBook>)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Mixed<OrderBook>)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Mixed<ReferenceBook>)->Unit(benchmark::kMillisecond);

BENCHMARK_MAIN();
