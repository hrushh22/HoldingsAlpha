#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "holdingsalpha/types.hpp"

namespace holdingsalpha {

// Straightforward std::map plus std::list book with the same behaviour as
// OrderBook. It exists to cross-check the fast book and to give the benchmarks
// a baseline.
class ReferenceBook {
public:
    const std::vector<Fill>& add_limit(OrderId id, Side side, Price price, Qty qty) {
        require_positive(qty);
        if (index_.contains(id)) throw std::invalid_argument("duplicate order id");
        fills_.clear();
        const Qty remaining = side == Side::Buy ? match(asks_, id, side, qty, price)
                                                : match(bids_, id, side, qty, price);
        if (remaining > 0) rest(id, side, price, remaining);
        return fills_;
    }

    const std::vector<Fill>& market(OrderId id, Side side, Qty qty) {
        require_positive(qty);
        fills_.clear();
        if (side == Side::Buy) {
            match(asks_, id, side, qty, std::numeric_limits<Price>::max());
        } else {
            match(bids_, id, side, qty, std::numeric_limits<Price>::min());
        }
        return fills_;
    }

    bool cancel(OrderId id) {
        const auto found = index_.find(id);
        if (found == index_.end()) return false;
        const Locator loc = found->second;
        index_.erase(found);
        if (loc.side == Side::Buy) {
            erase_from(bids_, loc);
        } else {
            erase_from(asks_, loc);
        }
        return true;
    }

    const std::vector<Fill>& modify(OrderId id, Price new_price, Qty new_qty) {
        require_positive(new_qty);
        const auto found = index_.find(id);
        if (found == index_.end()) throw std::out_of_range("unknown order id");
        Locator& loc = found->second;
        if (new_price == loc.price && new_qty <= loc.it->qty) {
            loc.it->qty = new_qty;
            fills_.clear();
            return fills_;
        }
        const Side side = loc.side;
        cancel(id);
        return add_limit(id, side, new_price, new_qty);
    }

    bool contains(OrderId id) const noexcept { return index_.contains(id); }
    std::size_t order_count() const noexcept { return index_.size(); }

    std::optional<LevelQty> best_bid() const { return front(bids_); }
    std::optional<LevelQty> best_ask() const { return front(asks_); }
    TopOfBook top_of_book() const { return {best_bid(), best_ask()}; }

    std::vector<LevelQty> depth(Side side, std::size_t n) const {
        return side == Side::Buy ? top(bids_, n) : top(asks_, n);
    }

    Qty volume_at(Side side, Price price) const {
        return side == Side::Buy ? total_at(bids_, price) : total_at(asks_, price);
    }

private:
    struct Order {
        OrderId id;
        Qty qty;
    };
    using Queue = std::list<Order>;
    using BidMap = std::map<Price, Queue, std::greater<>>;
    using AskMap = std::map<Price, Queue>;

    struct Locator {
        Side side;
        Price price;
        Queue::iterator it;
    };

    static void require_positive(Qty qty) {
        if (qty <= 0) throw std::invalid_argument("quantity must be positive");
    }

    template <class Map>
    Qty match(Map& book, OrderId taker, Side side, Qty qty, Price limit) {
        while (qty > 0 && !book.empty()) {
            auto level = book.begin();
            const Price price = level->first;
            if (side == Side::Buy ? price > limit : price < limit) break;
            Queue& queue = level->second;
            while (qty > 0 && !queue.empty()) {
                Order& maker = queue.front();
                const Qty traded = std::min(qty, maker.qty);
                fills_.push_back(Fill{maker.id, taker, price, traded});
                maker.qty -= traded;
                qty -= traded;
                if (maker.qty == 0) {
                    index_.erase(maker.id);
                    queue.pop_front();
                }
            }
            if (queue.empty()) book.erase(level);
        }
        return qty;
    }

    void rest(OrderId id, Side side, Price price, Qty qty) {
        Queue& queue = side == Side::Buy ? bids_[price] : asks_[price];
        queue.push_back(Order{id, qty});
        index_.emplace(id, Locator{side, price, std::prev(queue.end())});
    }

    template <class Map>
    static void erase_from(Map& book, const Locator& loc) {
        const auto level = book.find(loc.price);
        level->second.erase(loc.it);
        if (level->second.empty()) book.erase(level);
    }

    template <class Map>
    static std::optional<LevelQty> front(const Map& book) {
        if (book.empty()) return std::nullopt;
        return LevelQty{book.begin()->first, sum(book.begin()->second)};
    }

    template <class Map>
    static std::vector<LevelQty> top(const Map& book, std::size_t n) {
        std::vector<LevelQty> out;
        for (auto it = book.begin(); it != book.end() && out.size() < n; ++it) {
            out.push_back({it->first, sum(it->second)});
        }
        return out;
    }

    template <class Map>
    static Qty total_at(const Map& book, Price price) {
        const auto it = book.find(price);
        return it == book.end() ? 0 : sum(it->second);
    }

    static Qty sum(const Queue& queue) {
        Qty total = 0;
        for (const Order& o : queue) total += o.qty;
        return total;
    }

    BidMap bids_;
    AskMap asks_;
    std::unordered_map<OrderId, Locator> index_;
    std::vector<Fill> fills_;
};

}  // namespace holdingsalpha
