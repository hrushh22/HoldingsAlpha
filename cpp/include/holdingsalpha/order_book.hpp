#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "holdingsalpha/flat_id_map.hpp"
#include "holdingsalpha/queries.hpp"
#include "holdingsalpha/types.hpp"

namespace holdingsalpha {

// Price-time priority limit order book for one instrument.
//
// Prices are integer ticks in [base_price, base_price + num_levels). Each side
// is a contiguous array of levels and each level is an intrusive doubly linked
// list of orders held in a pool. The vectors returned by the order entry calls
// are owned by the book and stay valid until the next call that returns fills.
class OrderBook {
public:
    OrderBook(Price base_price, std::size_t num_levels, std::size_t reserve_orders = 1024);

    // Matches against the opposite side up to the limit and rests the remainder.
    const std::vector<Fill>& add_limit(OrderId id, Side side, Price price, Qty qty);

    // Immediate or cancel: whatever cannot be filled is dropped.
    const std::vector<Fill>& market(OrderId id, Side side, Qty qty);

    bool cancel(OrderId id);

    // Lowering the size at the same price keeps queue priority. Any other change
    // loses it, and a new price may cross the book. Throws if the id is unknown.
    const std::vector<Fill>& modify(OrderId id, Price new_price, Qty new_qty);

    bool contains(OrderId id) const noexcept { return index_.contains(id); }
    std::size_t order_count() const noexcept { return index_.size(); }
    Price base_price() const noexcept { return base_; }
    std::size_t num_levels() const noexcept { return num_levels_; }

    std::optional<LevelQty> best_bid() const noexcept { return best_level(Side::Buy); }
    std::optional<LevelQty> best_ask() const noexcept { return best_level(Side::Sell); }
    TopOfBook top_of_book() const noexcept { return {best_bid(), best_ask()}; }
    std::vector<LevelQty> depth(Side side, std::size_t n) const;
    Qty volume_at(Side side, Price price) const noexcept;

private:
    struct Node {
        OrderId id = 0;
        Qty qty = 0;
        std::int32_t level = 0;
        std::int32_t prev = -1;
        std::int32_t next = -1;
        Side side = Side::Buy;
    };

    struct Level {
        std::int32_t head = -1;
        std::int32_t tail = -1;
        Qty total = 0;
    };

    static std::size_t slot_of(Side side) noexcept { return static_cast<std::size_t>(side); }

    std::int32_t level_index(Price price) const;
    std::optional<LevelQty> best_level(Side side) const noexcept;
    Qty match(OrderId taker, Side side, Qty qty, Price limit);
    void rest(OrderId id, Side side, std::int32_t level, Qty qty);
    void unlink(Level& level, std::int32_t slot) noexcept;
    std::int32_t acquire();
    void release(std::int32_t slot) noexcept;
    void advance_best(Side side) noexcept;

    Price base_;
    std::size_t num_levels_;
    std::array<std::vector<Level>, 2> levels_;
    std::array<std::int32_t, 2> best_{-1, -1};
    std::vector<Node> pool_;
    std::int32_t free_head_ = -1;
    FlatIdMap index_;
    std::vector<Fill> fills_;
};

}  // namespace holdingsalpha
