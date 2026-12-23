#pragma once

// Seeded synthetic order flow shared by the tests and the benchmarks.

#include <algorithm>
#include <cstddef>
#include <random>
#include <vector>

#include "holdingsalpha/types.hpp"

namespace holdingsalpha::common {

constexpr Price kBasePrice = 0;
constexpr std::size_t kLevels = 20000;

enum class Kind : std::uint8_t { Limit, Market, Cancel, Modify };

struct Event {
    Kind kind;
    Side side;
    OrderId id;
    Price price;
    Qty qty;
};

struct StreamConfig {
    std::uint64_t seed = 42;
    std::size_t events = 100000;
    double aggressive = 0.10;  // share of limit orders priced across the spread
    double market = 0.05;
    double cancel = 0.30;
    double modify = 0.15;
};

inline std::vector<Event> make_stream(const StreamConfig& cfg) {
    std::mt19937_64 rng(cfg.seed);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::exponential_distribution<double> offset_dist(1.0 / 6.0);
    std::uniform_int_distribution<Qty> qty_dist(1, 100);

    struct Issued {
        OrderId id;
        Price price;
    };
    std::vector<Issued> issued;
    std::vector<Event> out;
    out.reserve(cfg.events);

    Price mid = kBasePrice + static_cast<Price>(kLevels / 2);
    OrderId next_id = 1;
    const Price lo = kBasePrice + 1;
    const Price hi = kBasePrice + static_cast<Price>(kLevels) - 2;
    auto clamp = [&](Price p) { return std::clamp(p, lo, hi); };
    auto side_of = [&] { return unit(rng) < 0.5 ? Side::Buy : Side::Sell; };
    auto priced = [&](Side side) {
        const auto off = static_cast<Price>(offset_dist(rng));
        const bool cross = unit(rng) < cfg.aggressive;
        const bool below = (side == Side::Buy) != cross;
        return clamp(below ? mid - off : mid + off + 1);
    };

    while (out.size() < cfg.events) {
        const double step = unit(rng);
        if (step < 0.1) mid = clamp(mid - 1);
        else if (step < 0.2) mid = clamp(mid + 1);

        const double r = unit(rng);
        const bool has_issued = !issued.empty();
        if (r < cfg.market) {
            out.push_back({Kind::Market, side_of(), next_id++, 0, qty_dist(rng)});
        } else if (has_issued && r < cfg.market + cfg.cancel) {
            const auto pick = std::uniform_int_distribution<std::size_t>(0, issued.size() - 1)(rng);
            out.push_back({Kind::Cancel, Side::Buy, issued[pick].id, 0, 0});
        } else if (has_issued && r < cfg.market + cfg.cancel + cfg.modify) {
            const auto pick = std::uniform_int_distribution<std::size_t>(0, issued.size() - 1)(rng);
            const Price price = unit(rng) < 0.5 ? issued[pick].price : priced(side_of());
            out.push_back({Kind::Modify, Side::Buy, issued[pick].id, price, qty_dist(rng)});
        } else {
            const Side side = side_of();
            const Price price = priced(side);
            const OrderId id = next_id++;
            out.push_back({Kind::Limit, side, id, price, qty_dist(rng)});
            issued.push_back({id, price});
        }
    }
    return out;
}

inline const std::vector<Fill>& no_fills() {
    static const std::vector<Fill> empty;
    return empty;
}

// Applies one event. Cancels and modifies of orders that already traded away
// are skipped, which the generator cannot know in advance.
template <class Book>
const std::vector<Fill>& apply(Book& book, const Event& e) {
    switch (e.kind) {
        case Kind::Limit:
            return book.add_limit(e.id, e.side, e.price, e.qty);
        case Kind::Market:
            return book.market(e.id, e.side, e.qty);
        case Kind::Cancel:
            book.cancel(e.id);
            return no_fills();
        case Kind::Modify:
            if (!book.contains(e.id)) return no_fills();
            return book.modify(e.id, e.price, e.qty);
    }
    return no_fills();
}

}  // namespace holdingsalpha::common
