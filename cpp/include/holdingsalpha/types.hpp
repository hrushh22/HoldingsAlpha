#pragma once

#include <cstdint>
#include <optional>

namespace holdingsalpha {

using Price = std::int64_t;  // integer ticks
using Qty = std::int64_t;
using OrderId = std::uint64_t;
using Sequence = std::uint64_t;

enum class Side : std::uint8_t { Buy = 0, Sell = 1 };

constexpr Side opposite(Side side) noexcept {
    return side == Side::Buy ? Side::Sell : Side::Buy;
}

// One execution. The price is always the resting (maker) order's price.
struct Fill {
    OrderId maker_id;
    OrderId taker_id;
    Price price;
    Qty qty;

    bool operator==(const Fill&) const = default;
};

struct LevelQty {
    Price price;
    Qty qty;

    bool operator==(const LevelQty&) const = default;
};

struct TopOfBook {
    std::optional<LevelQty> bid;
    std::optional<LevelQty> ask;

    bool operator==(const TopOfBook&) const = default;
};

}  // namespace holdingsalpha
